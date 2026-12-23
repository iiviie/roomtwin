"""room.json -> flat arrays the score can draw and light quickly: walls and openings as quads, furniture as boxes, the person as
ellipsoids, one colour and one amount of light per surface. Works for any floor polygon. numpy only (Blender imports it).

Light is a rough preview, not the lighting engine (roomtwin/light): every surface gets the direct light of the preset's lamps at its
centre, with furniture shadows, plus one even bounce term for the whole room. It is there because "do you stand out from the wall"
and "is the window brighter than your face" cannot be answered from geometry.
"""
import math
from collections import namedtuple
import numpy as np
from .. import spec
from . import person
from ._jit import jit

FLOOR, CEILING = 0, 1                              # surface and group numbers; walls are groups 2 .. 2 + number of walls
NPART = len(person.COLORS)

# default colour per kind, the ones the Blender builders use; {part number: colour} when parts differ
WOOD, DARK = "#b08a5e", "#17181a"
KIND_COLOR = {"desk": "#a97c50", "table": WOOD, "wardrobe": "#43301f", "cabinet": "#8a6a48", "shelf": "#c9a77a", "bed": "#e8e4da", "mattress": "#e8e4da", "sofa": "#6b7684",
              "pillow": "#f3f0e8", "blanket": "#7f8a93", "rug": "#8d8577", "office_chair": "#2c2f35", "chair": "#8a6a4a", "stool": "#8a6a4a", "monitor": DARK, "laptop": "#a9abae",
              "mug": "#e8e3d8", "suitcase": "#2b3442", "purifier": "#eceae5", "plant": "#3f6b35", "fan": "#d8d5cc", "frame": "#8f8574", "note_grid": "#d9c98a", "curtain": "#c9bfae",
              "wall_plate": "#f2f2f0", "clutter": "#8c7f70", "blob": "#7d7f86", "box": WOOD, "rounded_box": WOOD, "mesh": "#8a8580",
              "tube": "#f2f2f0", "ring": "#e9e8e2", "lamp": "#e9e7e1", "pendant": "#efede7", "panel": "#e6e6e4"}
PART_COLOR = {("desk", 1): "#26282b", ("desk", 2): "#26282b", ("desk", 3): "#26282b", ("table", 1): "#26282b", ("table", 2): "#26282b", ("bed", 1): "#6b4a30", ("plant", 0): "#d8d2c6",
              ("office_chair", 2): "#1b1c1e", ("ring", 1): DARK}
MAT_COLOR = {"wood_planks": "#b58f63", "laminate": "#3a2a21", "brushed_metal": "#b9bbbf", "plastic": "#1b1c1e", "paint": "#ffffff", "fabric": "#6b7684", "plaster": "#e4dfd3",
             "fabric_check": "#c5c6c4", "sheer": "#f2efe8", "mirror": "#8f9698", "leaf": "#3f6b35", "glass": "#aebfca"}

# how much a thing steals attention per share of the frame (0..1)
RIVAL_TAG = {"text": 1., "face": 1., "screen_on": .8, "laundry": .5, "unmade_bed": .5, "open_wardrobe": .4, "mirror": .3}
# small detail a flat box hides: visible lines per metre. Judgement, not measured
DETAIL_TAG = {"books": 11., "plant": 9., "text": 9., "laundry": 7., "open_wardrobe": 9., "unmade_bed": 3.}
DETAIL_KIND = {"shelf": 8., "clutter": 9., "note_grid": 9., "plant": 9., "string_lights": 9., "frame": 2.5, "blob": 4., "curtain": 3., "wardrobe": 1.}

# what makes a background pleasant (0..1). Plants and bookshelves got the best marks on video-call stills (Cook 2023), by a small margin;
# pictures and small lamps are craft
NICE_TAG = {"books": 1., "plant": 1., "frame": .5}
NICE_KIND = {"plant": 1., "shelf": .8, "frame": .5, "lamp": .6, "string_lights": .8, "fairy": .8, "note_grid": .6, "sofa": .3, "desk": .3, "window": .3}

# Things have an outline that a viewer sees whatever its colour: a cream door on a cream wall has a casing and a shadow line, a mirror has a frame.
# The preview paints both in one flat colour, so the line where one thing meets another counts as at least this Delta-E; the corner of a room only just (view.EDGE).
OUTLINE, CORNER = 12., 8.
SOFT_OUTLINE = {"wall": CORNER, "ceiling": CORNER, "floor": CORNER, "beam": 0., "column": 0., "cable": 0., "wall_plate": 0., "rug": 0.}
# what hides your lower body or stands near the lens counts this much: a desk in front of you is normal, a lamp is not
COVER = {"desk": .5, "table": .5, "bed": .7, "mattress": .7, "sofa": .7, "rug": 0., "floor": 0.}

CALLED = {"frame": "picture", "rounded_box": "box", "office_chair": "chair", "note_grid": "notes", "wall_plate": "switch", "mesh": "thing", "blob": "heap", "tube": "tube light", "ring": "ring light"}

Arr = namedtuple("Arr", """poly height quads qnorm boxes chair0 chair_local chair_home box_light lum ca cb group rival rival_ms frame detail notice nice
    lamps lamp_id bounce member hero_box solid_c solid_w solid_col solid_cls marks clothes pose_h outline cover mirrors tripod""")


def srgb(hexa):
    c = np.array([int(hexa.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]) / 255
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def lab_parts(rgb):
    """linear rgb -> (Y, ca, cb): when the light on a colour changes by k, L = 116 cbrt(kY) - 16, a = ca cbrt(kY), b = cb cbrt(kY)."""
    X = np.array([[.4124, .3576, .1805], [.2126, .7152, .0722], [.0193, .1192, .9505]]) @ rgb / [.9505, 1, 1.089]
    f = np.cbrt(np.maximum(X, 1e-5)); return float(X[1]), float(500 * (f[0] - f[1]) / f[1]), float(200 * (f[1] - f[2]) / f[1])


@jit
def tone(y):
    """What a phone makes of a linear brightness (1 = clipped): straight up to .4, then a soft shoulder."""
    return y if y < .4 else .4 + .6 * (1 - math.exp(-(y - .4) / .6))


@jit
def to_lab(y, ca, cb):
    """Exposed linear luminance -> what the viewer sees, CIE Lab. Overexposed colours wash out."""
    t = tone(y)
    f = t ** (1 / 3)
    k = f / max(1., y)
    return (116 * f - 16 if t > .008856 else 903.3 * t), ca * k, cb * k


@jit
def hit(boxes, i, ox, oy, oz, dx, dy, dz):
    """Slab test: (enter, leave) of the ray o + t d and box i, in units of d; enter > leave = missed."""
    c, s = boxes[i, 6], boxes[i, 7]
    px, py, pz = ox - boxes[i, 0], oy - boxes[i, 1], oz - boxes[i, 2]
    lx, lz, ex, ez = c * px - s * pz, s * px + c * pz, c * dx - s * dz, s * dx + c * dz
    ix, iy, iz = 1 / (ex if abs(ex) > 1e-9 else 1e-9), 1 / (dy if abs(dy) > 1e-9 else 1e-9), 1 / (ez if abs(ez) > 1e-9 else 1e-9)
    a, b = -lx * ix, boxes[i, 3] * abs(ix)
    tn, tf = a - b, a + b
    a, b = -py * iy, boxes[i, 4] * abs(iy)
    tn, tf = max(tn, a - b), min(tf, a + b)
    a, b = -lz * iz, boxes[i, 5] * abs(iz)
    return max(tn, a - b), min(tf, a + b)


@jit
def blocked(boxes, n, skip, box_light, ax, ay, az, bx, by, bz):
    """Is there furniture between two points? n: only the first n boxes; boxes of lamp `skip` do not count."""
    for i in range(n):
        if skip >= 0 and box_light[i] == skip:
            continue
        tn, tf = hit(boxes, i, ax, ay, az, bx - ax, by - ay, bz - az)
        if tn <= tf and tf > 1e-4 and tn < .999:
            return True
    return False


@jit
def lamp_power(lamps, j, x, y, z):
    """(E, unit direction to the lamp sample): lux on a surface that faces sample j. lamps: x y z nx ny nz candela mode."""
    dx, dy, dz = lamps[j, 0] - x, lamps[j, 1] - y, lamps[j, 2] - z
    d2 = dx * dx + dy * dy + dz * dz + 1e-4
    d = math.sqrt(d2)
    dx, dy, dz = dx / d, dy / d, dz / d
    c = -(dx * lamps[j, 3] + dy * lamps[j, 4] + dz * lamps[j, 5])
    m = lamps[j, 7]                                # 0 all around, 1 even over the front half, 2 cosine (flat emitter)
    f = 1. if m == 0 else (1. if c > 0 else 0.) if m == 1 else max(c, 0.)
    return lamps[j, 6] * f / d2, dx, dy, dz


@jit
def person_light(A, nbox, x, y, z, out):
    """out[j] = (E, direction) of every lamp sample at the head, shadows of the first nbox boxes included."""
    for j in range(len(A.lamps)):
        e, dx, dy, dz = lamp_power(A.lamps, j, x, y, z)
        if e > 0 and blocked(A.boxes, nbox, A.lamp_id[j], A.box_light, x + .16 * dx, y + .16 * dy, z + .16 * dz, A.lamps[j, 0], A.lamps[j, 1], A.lamps[j, 2]):
            e = 0.
        out[j, 0], out[j, 1], out[j, 2], out[j, 3] = e, dx, dy, dz


@jit
def lit_side(A, lit, vx, vy, vz):
    """Mean lux on the side of a ball that is turned to the viewer (unit direction v): exact for a matt sphere, good enough for a head."""
    E = A.bounce
    for j in range(len(lit)):
        if lit[j, 0] > 0:
            c = min(1., max(-1., lit[j, 1] * vx + lit[j, 2] * vy + lit[j, 3] * vz)); a = math.acos(c)
            E += lit[j, 0] * (math.sin(a) + (math.pi - a) * c) * 2 / (3 * math.pi)
    return E


FACE_TARGET = (1.2, .18, .42)                      # expose skin a little brighter than it is, inside these limits
HIGHLIGHT = .08                                    # phones meter for the face; only a highlight over this share of the frame (a window, not a screen) pulls against it
WINDOW_PULL = 2.83                                 # a phone on auto darkens the picture at most 1.5 stops to save the highlights
GLARE = 93.                                        # L* above which something counts as brighter than a face can stand: a cream wall in good light (89) does not, a lamp, screen or window does
@jit
def glare(L, face_L):
    """0..1: how much a brightness L* outshines the face. A ramp, so that a whole ceiling does not turn into glare by one lumen."""
    return min(1., max(0., (L - max(face_L + 12, GLARE) + 2) / 4))


TRIPOD = .35                                       # radius of the legs of a phone tripod with the phone at head height; J["phone"]["tripod_m"] overrides it
DARK_FACE = .22                                    # what each of those stops adds to "rivals": the window wins against the face


@jit
def expose(face, albedo, high):
    """Exposure factor from the face's luminance, its reflectance, and the luminance that HIGHLIGHT of the frame reaches."""
    k = min(max(FACE_TARGET[0] * albedo, FACE_TARGET[1]), FACE_TARGET[2]) / max(face, 1e-6)
    return min(k, max(1.6 / max(high, 1e-6), k / WINDOW_PULL))


# ------------------------------------------------------------------------------------------------ the adapter

def lamp_samples(o):
    """[(x, y, z, nx, ny, nz, candela, mode)] and the glowing area in m2 of one light. Patterns: docs/research/lighting-math.md section 2."""
    lm = float(o["lumens"]); k = o["kind"]; x, y, z = o["pos"]; a = math.radians(o.get("yaw_deg", 0.))
    f, r = np.array([math.sin(a), 0, math.cos(a)]), np.array([math.cos(a), 0, -math.sin(a)]); p = np.array([x, y, z], float); up = np.array([0, 1., 0])
    size = spec.LIGHT_SIZE.get(k, (.6, .6, .02)) if "size" not in o else spec.size_of(o)
    if k == "tube":
        L = o.get("length", 1.2); return [(*(p + r * L * t + .07 * f), *f, lm / 2 / math.pi / 4, 1) for t in (-.375, -.125, .125, .375)], math.pi * .028 * L
    if k in ("window", "panel"):
        w, h = size[:2]; off = .14 if k == "window" else .02
        return [(*(p + r * w * i + up * h * j + off * f), *f, lm / math.pi / 9, 2) for i in (-.33, 0, .33) for j in (-.33, 0, .33)], w * h
    if k == "ring":
        t = math.radians(o.get("tilt_deg", 0)); n = f * math.cos(t) - up * math.sin(t)
        return [(*(p + up * (size[1] - size[0] / 2) + .05 * f), *n, lm / math.pi, 2)], math.pi * size[0] * .04
    if k == "lamp":
        return [(*(p + up * (size[1] - .06) + f * size[2] * .32), 0, -1, 0, lm / math.pi, 2)], math.pi * (size[0] / 2) ** 2
    if k == "pendant":
        return [(*(p - up * (size[1] - size[0] / 2)), 0, -1, 0, lm / 4 / math.pi, 0)], math.pi * size[0] ** 2
    q = np.array(o.get("points") or [p]); q = q[np.linspace(0, len(q) - 1, 4).round().astype(int)]           # fairy lights
    return [(*v, 0, -1, 0, lm / 4 / math.pi / 4, 0) for v in q], .02


def which_preset(J, preset=None):
    """The light preset to use: the one asked for, else the room's own first choice, None when the file has none (then every lamp is as its "on" says)."""
    P = J.get("light_presets") or {}
    if isinstance(preset, str) and preset not in P:
        raise ValueError(f"no light preset {preset!r} in this room; it has: {', '.join(P) or 'none'}")
    return preset if preset is not None else J["start_preset"] if J.get("start_preset") in P else next(iter(P), None)


def wall_quads(J):
    """Inside faces of the walls, then of the openings (4 mm in front). -> (n, 4, 3) corners, (n, 3) normals, [(kind, wall)]"""
    Q, N, what = [], [], []; W = spec.walls(J); H = J["room"]["height"]

    def quad(w, s0, s1, y0, y1, off):
        a, b = w["A"] + w["u"] * s0 + w["n"] * off, w["A"] + w["u"] * s1 + w["n"] * off
        Q.append([(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y1, b[1]), (a[0], y1, a[1])]); N.append((w["n"][0], 0, w["n"][1]))
    for w in W:
        quad(w, 0, w["L"], 0, H, 0); what.append(("wall", w["i"]))
    for op in J["room"].get("openings", []):
        quad(W[op["wall"]], op["s0"], op["s1"], op["y0"], op["y1"], .004); what.append((op.get("kind", "window"), op["wall"]))
    return np.array(Q, float), np.array(N, float), what


def open_doors(J):
    """The leaves of open doors as objects: they stand in the room, and a phone or a person cannot be there. Hinge side and angle as roomtwin/blend/shell.py reads them."""
    out = []; W = spec.walls(J)
    for i, op in enumerate(J["room"].get("openings", [])):
        a = math.radians(op.get("open_deg", 75 if op.get("open") else 0)); w = W[op["wall"]]
        if op.get("kind") != "door" or a < .1: continue
        q = op.get("hinge", "left"); at_s0 = q == ("left" if w["u"] @ [w["n"][1], -w["n"][0]] > 0 else "right") if q in ("left", "right") else q == "s0"; L = op["s1"] - op["s0"]
        d = (w["u"] if at_s0 else -w["u"]) * math.cos(a) + w["n"] * math.sin(a); p = w["A"] + w["u"] * op["s0" if at_s0 else "s1"] + d * L / 2 + .02 * w["n"]
        out.append({"id": f"{op.get('id', f'door{i}')}_leaf", "kind": "box", "name": "open door", "pos": [float(p[0]), op["y0"], float(p[1])], "yaw_deg": math.degrees(math.atan2(-d[1], d[0])), "size": [L, op["y1"] - op["y0"], .04], "mat": op.get("mat") or {"color": "#e9e5dc"}})
    return out


class Scene:
    """Everything about one room under one light preset. `A` holds the arrays, the rest is names."""

    def __init__(self, J, preset=None, session=None, tidy=True, seat=None, height=None, colors=None):
        """seat: id of the chair the person may use and carry around (default: the best one); it leaves its place when they do."""
        self.preset = which_preset(J, preset); J = self.J = spec.for_session(spec.with_preset(J, self.preset), session, tidy)
        J["objects"] += open_doors(J)
        for o in J["objects"]:                     # spec draws a laptop as one block, which looks like a crate on the desk
            if o["kind"] == "laptop" and "boxes" not in o and (h := spec.size_of(o)[1]) > .03:
                w, h, d = spec.size_of(o); o["boxes"] = [(0, 0, 0, w, .018, d), (0, .018, -d / 2, w, h - .018, .012)]
        on = [o["id"] for o in J["lights"] if o["on"]]
        # a light on a stand that this preset does not use would be put away for the shot
        self.stowed = [o for o in J["lights"] if o["kind"] in ("ring", "panel") and o["id"] not in on and o.get("movable", True)]; J["lights"] = [o for o in J["lights"] if o not in self.stowed]
        self.by_id = {o["id"]: o for o in J["objects"] + J["lights"]}
        self.walls = spec.walls(J); self.poly = np.array(J["room"]["polygon_xz"], float); H = float(J["room"]["height"]); R = J["room"]
        self.seat = seat or next((o["id"] for k in ("office_chair", "chair", "stool") for o in J["objects"] if o["kind"] == k), None)
        quads, qn, what = wall_quads(J); self.n_walls = len(self.walls)
        # furniture boxes, the chair's own boxes last
        B, owner = spec.boxes(J); order = sorted(range(len(owner)), key=lambda i: owner[i] == self.seat); B = B[order]; self.owner = owner = [owner[i] for i in order]
        part = [owner[:i].count(o) for i, o in enumerate(owner)]; self.chair0 = chair0 = owner.index(self.seat) if self.seat in owner else len(owner)
        # groups = the things a viewer sees: floor, ceiling, walls, openings, objects, lights
        self.groups = [("floor", None), ("ceiling", None)] + what + [(o["kind"], o["id"]) for o in J["objects"] + J["lights"]]
        gid = {g[1]: i for i, g in enumerate(self.groups) if isinstance(g[1], str)}; self.first_object = 2 + len(what)
        n = len(self.groups); outline = np.array([SOFT_OUTLINE.get(g[0], OUTLINE) for g in self.groups]); cover = np.array([COVER.get(g[0], 1.) for g in self.groups])
        rival, notice, detail = np.zeros(n), np.zeros(n), np.zeros(n); frame = np.zeros(n, np.int64); rival_ms, nice = np.zeros(n), np.zeros(n)
        for i in range(2 + self.n_walls, 2 + len(what)):
            frame[i], notice[i], nice[i] = 1, .5 if self.groups[i][0] != "door" else .25, NICE_KIND.get(self.groups[i][0], 0)
        for k, i in gid.items():
            o = self.by_id[k]; tags = [t for t in o.get("tags", []) if not (t == "screen_on" and not o.get("nits", 120))]; kind = o["kind"]
            rival[i] = max([RIVAL_TAG.get(t, 0) for t in tags] + [2.5 if kind == "ring" else 0])
            rival_ms[i] = .25 if rival[i] == .8 else rival[i]                   # in a desk tutorial the screen belongs to the topic
            notice[i] = o.get("interest", max([spec.KINDS.get(kind, (0, .4))[1]] + [.7 for t in tags if t in ("books", "plant")]))
            detail[i] = o.get("detail", max([DETAIL_TAG.get(t, 0) for t in tags] + [DETAIL_KIND.get(kind, 0)])); frame[i] = int("frame" in tags and "mirror" not in tags)
            nice[i] = 0. if rival[i] >= .3 else max([NICE_TAG.get(t, 0) for t in tags] + [NICE_KIND.get(kind, 0)])
        self.notice = notice
        # surfaces: floor, ceiling, quads, then 6 faces per box (+x -x +y -y +z -z in the box's own axes), then the person's clothes
        col = lambda m, d: srgb((m or {}).get("color") or MAT_COLOR.get((m or {}).get("kind"), d))
        rgb = [col(R.get("floor_mat"), "#b48c60"), col(R.get("ceiling_mat"), "#efede7")]
        for (kind, w), op in zip(what, [None] * self.n_walls + list(R.get("openings", []))):
            out = op.get("outside") if op else None; hall = kind == "door" and (op.get("open") or op.get("open_deg", 0) > 5)
            rgb.append(col(R.get("wall_mats", {}).get(str(w), R.get("wall_mat")), "#e4dfd3") if kind == "wall" else col(out.get("mat") if isinstance(out, dict) else None, "#4a4238") if hall else col(op.get("mat"), "#e9e5dc") if kind == "door" else srgb("#20242c"))
        nq = len(quads); self.box0 = 2 + nq; group = [FLOOR, CEILING] + list(range(2, 2 + nq)); centre, normal = [None, None] + [q.mean(0) for q in quads], [(0, 1, 0), (0, -1, 0)] + list(qn)
        emit = [0.] * (2 + self.n_walls) + [float((op.get("outside") or {}).get("nits", 0.)) if isinstance(op.get("outside"), dict) and op.get("kind") != "door" else 0. for op in R.get("openings", [])]; lamps, lamp_id, glow = [], [], {}; ids = [o["id"] for o in J["lights"]]
        for o in J["lights"]:
            if o["id"] in on:
                s, area = lamp_samples(o); lamps += s; lamp_id += [ids.index(o["id"])] * len(s); glow[o["id"]] = o["lumens"] / math.pi / area
                if o["kind"] == "window":          # the glass of the nearest opening glows
                    q = [i for i in range(self.n_walls, nq) if what[i][0] != "door"]
                    if q:
                        i = min(q, key=lambda i: np.linalg.norm(quads[i].mean(0) - o["pos"])); emit[2 + i] = max(emit[2 + i], glow[o["id"]])
        for b, o_id, p in zip(B, owner, part):
            o = self.by_id[o_id]; kind = o["kind"]; c, s = b[6], b[7]
            base = srgb(PART_COLOR[kind, p]) if (kind, p) in PART_COLOR and not (kind == "desk" and p == 2 and o.get("pedestal")) else col(o.get("mat"), KIND_COLOR.get(kind, "#8a8580"))
            if kind == "frame" and o.get("art"): base = np.mean([srgb(v) for v in o["art"].values() if str(v).startswith("#")] or [base], 0)
            if o.get("mirror"): base = srgb(MAT_COLOR["mirror"])
            for f, (nx, ny, nz) in enumerate(((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))):
                w = (c * nx + s * nz, ny, -s * nx + c * nz); normal.append(w); centre.append(b[:3] + np.array([w[0] * (b[3] if nx else b[5]), ny * b[4], w[2] * (b[3] if nx else b[5])]))
                e, r_ = 0., base
                if kind in ("monitor", "laptop") and f == 4 and p == (kind == "laptop"):
                    e = .6 * float(o.get("nits", 120 if "screen_on" in o.get("tags", []) else 0)); r_ = srgb("#101216")
                if o_id in glow and p == 0: e = glow[o_id]
                rgb.append(r_); group.append(gid[o_id]); emit.append(e)
        colors = {**person.COLORS, **(J.get("subject") or {}).get("colors", {}), **(colors or {})}; self.room_surfaces = len(rgb)
        rgb += [srgb(colors[k]) for k in person.COLORS]; group += [n] * NPART
        Y, ca, cb = np.array([lab_parts(c) for c in rgb]).T; self.albedo, self.emit = Y, np.array(emit + [0.] * NPART)
        lamps = np.array(lamps, float).reshape(-1, 8); lamp_id = np.array(lamp_id, np.int64); box_light = np.array([ids.index(o) if o in ids else -1 for o in owner], np.int64)
        # light: direct at the centre of each surface (several points on walls, floor and ceiling), plus one even bounce
        area = lambda i: np.linalg.norm(quads[i][1] - quads[i][0]) * np.linalg.norm(quads[i][2] - quads[i][1])
        self.area_xz = abs(np.sum(self.poly[:, 0] * np.roll(self.poly[:, 1], -1) - np.roll(self.poly[:, 0], -1) * self.poly[:, 1])) / 2
        flux = sum(self.by_id[k]["lumens"] for k in on); S = 2 * self.area_xz + sum(area(i) for i in range(self.n_walls))
        rho = (self.area_xz * (Y[0] + Y[1]) + sum(area(i) * Y[2 + i] for i in range(self.n_walls))) / S * .85                                       # furniture eats some of it
        self.bounce = flux * rho / (S * (1 - rho)) + .5
        a = spec.main_yaw(J); q = np.stack(spec.yaw_xz(-a, *self.poly.T), 1); lo, hi = q.min(0), q.max(0)      # a grid along the walls: the search turns the room, and both must see the same light
        g = np.stack(np.meshgrid(np.linspace(lo[0], hi[0], 9)[1:-1], np.linspace(lo[1], hi[1], 9)[1:-1]), -1).reshape(-1, 2); g = np.stack(spec.yaw_xz(a, *g.T), 1)
        g = g[spec.inside(J, g[:, 0], g[:, 1], .1)] if spec.inside(J, g[:, 0], g[:, 1], .1).any() else self.poly.mean(0)[None]
        pts, nor, of = [], [], []
        for i, (c, m) in enumerate(zip(centre, normal)):
            if i < 2: P = np.stack([g[:, 0], np.full(len(g), H * i), g[:, 1]], 1)
            elif i < 2 + self.n_walls: q = quads[i - 2]; P = np.array([q[0] + (q[1] - q[0]) * a + (q[3] - q[0]) * b for a in (.15, .38, .62, .85) for b in (.2, .5, .8)])
            else: P = c[None]
            pts.append(P); nor.append(np.tile(m, (len(P), 1))); of += [i] * len(P)
        E = np.bincount(of, irradiance(np.concatenate(pts), np.concatenate(nor), lamps, lamp_id, B, box_light), len(centre)) / np.bincount(of, minlength=len(centre))
        self.E = np.concatenate([E + self.bounce, np.zeros(NPART)])
        lum = Y * self.E / math.pi + self.emit
        # chair in its own frame, so that it can follow the person
        ch = self.by_id.get(self.seat); home = np.array([ch["pos"][0], ch["pos"][2], math.radians(ch.get("yaw_deg", 0.))]) if ch else np.zeros(3); loc = B[chair0:].copy()
        if len(loc):
            c, s = math.cos(home[2]), math.sin(home[2]); dx, dz = loc[:, 0] - home[0], loc[:, 2] - home[1]; loc[:, 0], loc[:, 2] = c * dx - s * dz, s * dx + c * dz
            a = np.arctan2(loc[:, 7], loc[:, 6]) - home[2]; loc[:, 6], loc[:, 7] = np.cos(a), np.sin(a)
        self.height = float(height or (J.get("subject") or {}).get("height") or 1.75); self.poses = []
        self._poses = ([], [], [], [], [], [])
        self.A = Arr(self.poly, H, quads, qn, np.ascontiguousarray(B), chair0, np.ascontiguousarray(loc), home, box_light, lum, ca, cb, np.array(group, np.int64), np.append(rival, 0.),
                     np.append(rival_ms, 0.), np.append(frame, 0), np.append(detail, 0.), np.append(notice, 0.), np.append(nice, 0.), lamps, lamp_id, float(self.bounce), *self._heroes(gid, owner), *[np.zeros(0)] * 5, Y[self.room_surfaces:].copy(), np.zeros(0),
                     np.append(outline, 0.), np.append(cover, 0.), self._mirrors(gid), float((J.get("phone") or {}).get("tripod_m", TRIPOD)))
        self.pose("standing"); self.pose("talking", .47)

    def _mirrors(self, gid):
        """Front faces of the mirrors: (centre xyz, normal x z, half width, half height, group)."""
        out = []
        for k, g in gid.items():
            o = self.by_id[k]
            if not (o.get("mirror") or "mirror" in o.get("tags", [])): continue
            w, h, d = spec.size_of(o); a = math.radians(o.get("yaw_deg", 0.)); n = math.sin(a), math.cos(a); x, y, z = o["pos"]; out.append((x + n[0] * d / 2, y + h / 2, z + n[1] * d / 2, *n, w / 2, h / 2, g))
        return np.array(out, float).reshape(-1, 8)

    def _heroes(self, gid, owner):
        """Things worth a shot of their own, each with what stands on it: member[hero, group], hero_box[hero, box]. Clutter and mirrors are not."""
        root = lambda k: root(q) if (q := spec.support(self.by_id[k])) in self.by_id else k
        self.heroes = []; M = []                   # "desk" = the desk with everything on it, "on:desk" = only the things on it
        for k, g in gid.items():
            o = self.by_id[k]; load = [q for q in gid if q != k and root(q) == k]
            if o["kind"] in spec.LIGHTS or RIVAL_TAG.keys() & (set(o.get("tags", [])) - {"screen_on"}) or root(k) != k or min(sorted(spec.size_of(o))[1:]) < .25: continue
            if len(load) >= 2: self.heroes.append("on:" + k); m = np.zeros(len(self.groups) + 1, bool); m[[gid[q] for q in load]] = True; M.append(m)
            if self.notice[g] >= .5 or len(load) >= 2:
                self.heroes.append(k); m = np.zeros(len(self.groups) + 1, bool); m[[g] + [gid[q] for q in load]] = True; M.append(m)
        M = np.array(M, bool).reshape(-1, len(self.groups) + 1); return M, np.array([[m[gid[o]] for o in owner] for m in M], bool).reshape(len(M), len(owner))

    def pose(self, name, seat_h=.47, height=None):
        """Number of a body pose in the arrays; added when new."""
        key = (name, 0. if name == "standing" else round(float(seat_h), 3), round(float(height or self.height), 3))
        if key not in self.poses:
            self.poses.append(key); c, w, col, cls, m = person.solids(key[0], key[2], key[1])
            for L, v in zip(self._poses, (c, w, col, cls, m, person.HEAD_H * key[2] / 1.75)): L.append(v)
            c, w, col, cls, m, h = (np.array(v) for v in self._poses)
            self.A = self.A._replace(solid_c=c, solid_w=w, solid_col=col[0].astype(np.int64), solid_cls=cls[0].astype(np.int64), marks=m, pose_h=h.astype(float))
        return self.poses.index(key)

    def hero_name(self, h):
        return "the things on the " + self.hero_name(h[3:])[4:] if h.startswith("on:") else "the " + self.name([g[1] for g in self.groups].index(h))

    def name(self, g):
        """What to call group g in a sentence."""
        kind, k = self.groups[g]
        if 2 + self.n_walls <= g < self.first_object: return self.J["room"]["openings"][g - 2 - self.n_walls].get("name", kind).lower()
        return self.by_id[k].get("name", CALLED.get(kind, kind.replace("_", " "))).split(",")[0].lower() if isinstance(k, str) else kind      # "Sticky notes, desk wall" -> "sticky notes"


def irradiance(P, N, lamps, lamp_id, B, box_light):
    """Direct lux at points P with normals N, furniture shadows included. Arrays in, array out."""
    E = np.zeros(len(P))
    for j, l in enumerate(lamps):
        d = l[:3] - P; r2 = (d ** 2).sum(1) + 1e-4; u = d / np.sqrt(r2)[:, None]; c = -(u @ l[3:6]); f = np.ones(len(P)) if l[7] == 0 else (c > 0) * 1. if l[7] == 1 else np.maximum(c, 0)
        e = l[6] * f * np.maximum((u * N).sum(1), 0) / r2
        if len(B):
            use = B[box_light != lamp_id[j]]; o = P + .02 * N; o = o[:, None] - use[None, :, :3]; v = np.broadcast_to((l[:3] - P)[:, None], o.shape); cs, sn = use[:, 6], use[:, 7]
            local = lambda q: np.stack([cs * q[..., 0] - sn * q[..., 2], q[..., 1], sn * q[..., 0] + cs * q[..., 2]], -1)
            a, w = local(o), local(v); w = np.where(np.abs(w) < 1e-9, 1e-9, w); m, h = -a / w, use[:, 3:6] / np.abs(w)
            tn, tf = (m - h).max(-1), (m + h).min(-1); e = e * ~((tn <= tf) & (tf > 1e-4) & (tn < .97)).any(1)
        E += e
    return E
