"""room.json ("roomtwin.scene/1"): the one file every part of roomtwin reads and writes. See docs/design.md.

Metric frame: metres, y up, floor y = 0. An object with yaw 0 faces +z; yaw turns it about +y, so its front looks along
(sin yaw, 0, cos yaw). `pos` is the centre of the footprint at the underside, except for kinds in MOUNTED (see there).
`size` is [width, height, depth] in the object's own axes: always the true outer size.

Only numpy and the standard library: Blender's Python imports this file too.
"""
import copy, json, math
import numpy as np

SCHEMA = "roomtwin.scene/1"

# kind: (default size w h d, how noticeable it is in a picture 0..1)
KINDS = {
    "box": ((.4, .4, .4), .3), "rounded_box": ((.3, .5, .3), .3), "clutter": ((.1, .12, .1), .3), "blob": ((.8, .5, .8), .4),
    "mesh": ((.6, .85, .6), .5),
    "wardrobe": ((1., 2., .5), .3), "cabinet": ((.8, .8, .4), .3), "shelf": ((.8, 1.75, .28), .6), "desk": ((1.2, .75, .6), .3),
    "table": ((.6, .5, .4), .3), "bed": ((1.05, .95, 2.), .5), "mattress": ((.95, .12, 1.95), .5), "sofa": ((1.8, .8, .85), .4),
    "pillow": ((.65, .16, .42), .3), "blanket": ((1., .25, .8), .4), "rug": ((1.6, .012, 1.1), .3),
    "office_chair": ((.62, 1.05, .62), .4), "chair": ((.55, .87, .55), .4), "stool": ((.4, .45, .4), .3),
    "monitor": ((.61, .46, .2), .6), "laptop": ((.31, .22, .22), .5), "mug": ((.085, .095, .085), .2), "cable": ((.1, .1, .1), .1),
    "suitcase": ((.7, .28, .5), .4), "purifier": ((.24, .47, .24), .3), "plant": ((.45, .9, .45), .6), "fan": ((1.1, .4, 1.1), .5),
    "frame": ((.45, .6, .025), .7), "note_grid": ((.5, .5, .003), .5), "curtain": ((1.4, 2.4, .1), .3),
    "beam": ((3., .35, .06), .1), "column": ((.3, 2.6, .3), .1), "wall_plate": ((.15, .1, .012), .15),
    "string_lights": ((1., .1, .02), .6),
}
LIGHTS = ("tube", "ring", "lamp", "pendant", "panel", "window", "fairy")
# pos is not the underside: tube = centre of the lamp on the wall; pendant and fan = the ceiling point they hang from;
# window and panel lights = centre of the glowing face. `points` (cable, string_lights, fairy) are room coordinates.
MOUNTED = {"tube": "centre", "window": "centre", "panel": "centre", "pendant": "top", "fan": "top"}
SOURCES = ("fit", "generated", "library", "prior", "user")      # "prior" = size guessed from the kind: show it as a guess


def load(path):
    J = json.load(open(path))
    bad = validate(J)
    if bad:
        raise ValueError(f"{path}: " + "; ".join(bad[:8]))
    return J


def save(J, path):
    bad = validate(J)
    if bad:
        raise ValueError("; ".join(bad[:8]))
    with open(path, "w") as f:
        f.write(json.dumps(J, indent=1) + "\n")


def size_of(o):
    if "size" in o:
        return ([float(v) for v in o["size"]] + [.02])[:3]      # flat lights (window, panel) may give only width and height
    return list(KINDS.get(o["kind"], KINDS["box"])[0])


def support(o):
    """Id of the thing this stands on, or None. In a lamp "on": true / false means switched on or off, so a lamp says "stands_on"."""
    return o.get("stands_on") or (o["on"] if isinstance(o.get("on"), str) else None)


SEATS = ("office_chair", "chair", "stool")


def is_seat(o):
    """A seat somebody can carry around: a chair by its kind, by the tag "seat", or a scanned one (kind "mesh") that says how high one sits on it."""
    return o["kind"] in SEATS or "seat" in o.get("tags", ()) or (o["kind"] == "mesh" and "seat_h" in o)


def lit(lamp):
    """Is the lamp switched on (when no light preset says otherwise)?"""
    return lamp["on"] if isinstance(lamp.get("on"), bool) else True


def validate(J):
    """List of problems in plain words; empty when the scene is usable."""
    bad = []
    if J.get("schema") != SCHEMA:
        return [f"schema is {J.get('schema')!r}, expected {SCHEMA!r}"]
    P = J.get("room", {}).get("polygon_xz") or []
    if len(P) < 3 or not J["room"].get("height", 0) > 1.5:
        return ["room needs polygon_xz with at least 3 corners and a height over 1.5 m"]
    ids = set()
    finite = lambda v: all(isinstance(x, (int, float)) and math.isfinite(x) for x in v)
    for i, op in enumerate(J["room"].get("openings", [])):
        L = math.dist(P[op["wall"]], P[(op["wall"] + 1) % len(P)]) if 0 <= op["wall"] < len(P) else -1
        if not (0 <= op["s0"] < op["s1"] <= L + .02 and 0 <= op["y0"] < op["y1"] <= J["room"]["height"] + .02):
            bad.append(f"opening {i} does not fit in wall {op['wall']}")
    for o in J.get("objects", []) + J.get("lights", []):
        n = o.get("id", "?")
        if n in ids or n == "?":
            bad.append(f"id {n!r} is missing or used twice")
        ids.add(n)
        light = "lumens" in o
        if o.get("kind") not in (LIGHTS if light else KINDS):
            bad.append(f"{n}: unknown kind {o.get('kind')!r}")
        elif len(o.get("pos", ())) != 3 or not finite(o["pos"]):
            bad.append(f"{n}: pos must be 3 finite numbers")
        elif not light and (len(size_of(o)) != 3 or not finite(size_of(o)) or min(size_of(o)) <= 0):
            bad.append(f"{n}: size must be 3 positive numbers")
        if o.get("source", "fit") not in SOURCES:
            bad.append(f"{n}: unknown source {o['source']!r}")
    for o in J.get("objects", []) + J.get("lights", []):
        if support(o) and support(o) not in ids:
            bad.append(f"{o['id']}: stands on {support(o)!r}, which does not exist")
    for name, p in J.get("light_presets", {}).items():
        new = {a.get("id") for a in p.get("add", [])}
        for k in p.get("lights", {}):
            if k not in ids and k not in new:
                bad.append(f"light preset {name!r} names unknown light {k!r}")
        for a in p.get("add", []):
            if not a.get("id") or a["id"] in ids:
                bad.append(f"light preset {name!r} adds a lamp whose id {a.get('id')!r} is missing or already taken")
            elif a.get("kind") not in LIGHTS or "lumens" not in a or len(a.get("pos", ())) != 3 or not finite(a["pos"]):
                bad.append(f"light preset {name!r} adds {a['id']!r}, which is not a complete lamp (kind, pos, lumens)")
    return bad


# ------------------------------------------------------------------------------------------------ variants of the scene

def for_session(J, session=None, tidy=False):
    """Copy with movable objects at their place in one photo session, and (tidy) without objects marked "tidy": "remove"."""
    J = copy.deepcopy(J)
    keep = []
    for o in J.get("objects", []) + J.get("lights", []):
        o.update(o.get("sessions", {}).get(session, {}) if session else {})
        if not (tidy and o.get("tidy") == "remove") and not o.get("absent"):
            keep.append(o["id"])
    for k in ("objects", "lights"):
        J[k] = [o for o in J.get(k, []) if o["id"] in keep and (support(o) is None or support(o) in keep)]
    return J


def glass(o):
    """The mirror on a thing as (x0, y0, x1, y1) in metres from the middle of its underside, None without one. A wardrobe with a mirror on its door is not a mirror as a whole."""
    m = o.get("mirror"); m = m.get("rect") if isinstance(m, dict) else m
    if isinstance(m, (list, tuple)): return tuple(float(v) for v in m)
    if not (m or "mirror" in o.get("tags", [])): return None
    w, h, _ = size_of(o); return -w / 2, 0., w / 2, h


def glass_at(o):
    """Where that mirror is in the room: (its middle [x, y, z], yaw_deg, half width, half height), None without one. A wardrobe door that stands open ("ajar": {door: degrees}) turns its mirror with it: five
    degrees move what one sees in it by ten."""
    g = glass(o)
    if not g: return None
    w, _, d = size_of(o); x, z, turn = (g[0] + g[2]) / 2, d / 2, 0.
    if o.get("ajar") and o.get("doors"):
        n = o["doors"]; k = max(0, min(n - 1, int((x + w / 2) / (w / n)))); right = k % 2 == 1 or (n % 2 == 1 and k == n - 1); turn = (1 if right else -1) * float(o["ajar"].get(str(k), 0)); hinge = -w / 2 + w / n * (k + right); dx, dz = yaw_xz(turn, x - hinge, 0.); x, z = hinge + dx, z + dz
    dx, dz = yaw_xz(o.get("yaw_deg", 0.), x, z); return [o["pos"][0] + dx, o["pos"][1] + (g[1] + g[3]) / 2, o["pos"][2] + dz], o.get("yaw_deg", 0.) + turn, (g[2] - g[0]) / 2, (g[3] - g[1]) / 2


def riders(J, i):
    """Ids of thing i and of everything that stands on it, directly or on something else."""
    out, more = [i], True
    while more:
        more = [o["id"] for o in J.get("objects", []) + J.get("lights", []) if support(o) in out and o["id"] not in out]; out += more
    return out


def shift(J, i, pos, yaw_deg=None):
    """Put thing i somewhere else (J is changed); what stands on it goes along."""
    go = set(riders(J, i)); L = [o for o in J.get("objects", []) + J.get("lights", []) if o["id"] in go]; o = next(o for o in L if o["id"] == i); (x, y, z), turn = o["pos"], 0. if yaw_deg is None else yaw_deg - o.get("yaw_deg", 0.)
    at = lambda p: (lambda q: [pos[0] + q[0], p[1] + pos[1] - y, pos[2] + q[1]])(yaw_xz(turn, p[0] - x, p[2] - z))
    for q in L:
        q["pos"] = at(q["pos"]); q["yaw_deg"] = q.get("yaw_deg", 0.) + turn
        if "points" in q: q["points"] = [at(p) for p in q["points"]]
        if "heaps" in q: q["heaps"] = [{**h, "pos": at(h["pos"])} for h in q["heaps"]]


def with_dress(J, dress):
    """Copy of J after the clearing up a shot asks for, THE meaning of a shot's "dress": [{"id", "do": "take_away"} or {"id", "do": "move", "pos", "yaw_deg"?}]. A
    thing takes along what stands on it. A shot's "moves" (the chair) means the same: {id: {"pos", "yaw_deg"} or {"absent": true}}."""
    J = copy.deepcopy(J); known = {o["id"] for o in J.get("objects", []) + J.get("lights", [])}
    if isinstance(dress, dict): dress = [{"id": i, "do": "take_away" if m.get("absent") else "move", **m} for i, m in dress.items()]
    for d in dress or ():
        if d["id"] not in known: continue
        if d["do"] == "move": shift(J, d["id"], d["pos"], d.get("yaw_deg"))
        else:
            gone = set(riders(J, d["id"]))
            for k in ("objects", "lights"): J[k] = [o for o in J.get(k, []) if o["id"] not in gone]
    return J


def by_hand(J, by="direct"):
    """Copy of J without the shots and light presets that a planner wrote into it (both carry "by")."""
    J = copy.deepcopy(J); J["shots"] = [s for s in J.get("shots", []) if s.get("by") != by]; J["light_presets"] = {n: p for n, p in J.get("light_presets", {}).items() if p.get("by") != by}
    if J.get("start_preset") not in J["light_presets"]: J.pop("start_preset", None)
    return J


def in_order(shots):
    """The shots as a list for people: the planned ones first (they are the answer), then the views somebody made by hand."""
    return sorted(shots, key=lambda s: s.get("by") != "direct")


PRESET_SETS = ("pos", "yaw_deg", "tilt_deg", "size", "lumens", "cct", "covered")   # what a light preset may change about a lamp
SCREEN_NITS = 120.                                                                # a screen that is on, when nobody gave its brightness


def lamp_in(o, state):
    """The lamp `o` in the state a preset gives it, or None when the preset carries it out of the room ("hide")."""
    if state.get("hide"):
        return None
    out = {**o, **{k: state[k] for k in PRESET_SETS if k in state}, "on": bool(state.get("on", False))}; out.pop("stands_on", None)
    if "pos" in state:                                                            # put somewhere else, a stand is upright again, and its measured outline no longer holds
        for k in ("lean_deg", "roll_deg", "boxes"): out.pop(k, None)
    if support(o) and "pos" not in state:                                         # a moved lamp no longer stands where it stood
        out["stands_on"] = support(o)
    return out


def screen_in(o, state=None):
    """Brightness (cd/m2) of a monitor or laptop in the state a preset gives it. No state: as it is today."""
    today = float(o.get("nits", SCREEN_NITS if "screen_on" in o.get("tags", ()) else 0.))
    return today if state is None else 0. if not state.get("on", True) else float(state.get("nits", today or SCREEN_NITS))


def with_preset(J, preset=None):
    """Copy of J in the state a light preset describes: THE meaning of a preset, for Blender, the viewer, the shot search and the light score.

    preset: a name, a dict, or None (every lamp as its own "on" says). A preset is {"lights": {id: state}, "add": [lamp], "wb", "exposure", ...}:
      lamp    {"on", "lumens"?, "cct"?, "pos"?, "yaw_deg"?, "tilt_deg"?, "size"?}. A lamp it does not name is off. "hide": true = carried out of the room
      window  the same, and "covered": "curtain" or "sheet" = that hangs in front of the glass now (its "lumens" are already what comes through)
      screen  id of a monitor or laptop: {"on", "nits"?}. A screen it does not name stays as it is
      add     lamps that exist in this preset only (a white sheet, a lamp nobody bought yet): never in J["lights"], so no other preset or shot shows them
    In the result every lamp has "on": true or false and its own place, hidden lamps are gone, screens have "nits" (0 = dark)."""
    p = J.get("light_presets", {})[preset] if isinstance(preset, str) else preset; K = copy.deepcopy(J)
    if p is None:
        p = {"lights": {o["id"]: {"on": lit(o)} for o in K.get("lights", [])}}
    q = p.get("lights", {}); K["lights"] = [l for l in (lamp_in(o, q.get(o["id"], {})) for o in K.get("lights", []) + copy.deepcopy(p.get("add", []))) if l]
    for o in K.get("objects", []):
        if o["id"] in q:
            o["nits"] = screen_in(o, q[o["id"]]); o["tags"] = [t for t in o.get("tags", []) if t != "screen_on"] + ["screen_on"] * (o["nits"] > 0)
    return K


# ------------------------------------------------------------------------------------------------ geometry for search and light

def yaw_xz(yaw_deg, lx, lz):
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return c * lx + s * lz, -s * lx + c * lz


def parts(o):
    """The object as a few boxes in its own frame: [(x, y0, z, w, h, d)], y0 = underside. `boxes` in the object overrides it."""
    if "boxes" in o:
        return [tuple(b) for b in o["boxes"]]
    w, h, d = size_of(o); k = o["kind"]
    if k == "desk":
        t = o.get("top", .03); p = o.get("pedestal"); b = o.get("back_panel", .3)      # height of the board under the back edge, 0 = none
        out = [(0, h - t, 0, w, t, d)] + ([(0, h - t - b, -d / 2 + .06, w - .1, b, .02)] if b else [])
        legs = [-1, 1]
        if p:                                       # {"side": "left"|"right", "w": .4, "inset": [from the side, from the front]}, as seen from the front
            sx = -1 if p.get("side", "right") == "left" else 1; ix, iz = p.get("inset", (0, .01))
            out.append((sx * ((w - p["w"]) / 2 - ix), 0, 0, p["w"], h - t, d - 2 * iz)); legs = [-sx]
        return out + [(sx * (w / 2 - .03), 0, 0, .05, h - t, d - .05) for sx in legs]
    if k == "table":
        t = o.get("top", .025); return [(0, h - t, 0, w, t, d)] + [(sx * (w / 2 - .03), 0, 0, .03, h - t, d * .8) for sx in (-1, 1)]
    if k in ("chair", "office_chair"):
        s = o.get("seat_h", .45); return [(0, s - .06, 0, w * .85, .06, d * .85), (0, s, -d * .4, w * .8, h - s, .07), (0, 0, 0, w * .6, s - .06, d * .6)]
    if k == "sofa":
        s = o.get("seat_h", .43); return [(0, 0, 0, w, s, d), (0, s, -d * .36, w, h - s, d * .28)]
    if k == "bed":
        return [(0, 0, 0, w, min(h, .52), d), (0, 0, -d / 2, w, h, .04)]
    if k == "monitor":
        sh = o.get("panel_h", w * 9 / 16); lean = sh * math.sin(math.radians(o.get("lean_deg", 0)))        # leaning back: the upright box around it
        return [(0, h - sh, -lean / 2, w, sh, .04 + abs(lean))] + ([(0, 0, -.02, .24, h - sh, min(d, .1))] if h - sh > .01 else [])
    if k == "wardrobe" and o.get("cornice"):             # the top board stands out at the sides and in front
        c = o["cornice"]; return [(0, 0, -c / 2, w - 2 * c, h - .03, d - c), (0, h - .03, 0, w, .03, d)]
    if k == "plant":
        return [(0, 0, 0, w * .54, h * .26, d * .54), (0, h * .26, 0, w * .75, h * .74, d * .75)]
    if k == "fan":
        return [(0, -h, 0, w, .06, d), (0, -h, 0, .12, h, .12)]
    if k in ("cable", "string_lights"):
        return []
    if k == "ring":
        return [(0, h - w / 2, 0, w, w, .05), (0, 0, 0, .05, h - w / 2, .05)]
    if k == "lamp":
        return [(0, h - .05, d * .32, w, .05, w), (0, 0, -d * .3, w * .5, h, .04)]
    if k == "tube":
        return [(0, -.02, 0, o.get("length", 1.2), .04, .05)]
    if k == "pendant":
        return [(0, -h, 0, w, w, d)]
    if k in ("window", "panel", "fairy"):
        return []
    return [(0, 0, 0, w, h, d)]


LIGHT_SIZE = {"ring": (.32, 1.6, .32), "lamp": (.16, .42, .3), "pendant": (.3, .9, .3), "tube": (1.2, .04, .05)}


def boxes(J):
    """All furniture and lamp bodies as oriented boxes.

    -> (B, owner): B is (n, 8) float: centre x y z, half size x y z, cos yaw, sin yaw; owner[i] = id of the object.
    World point of local (lx, ly, lz): x = cx + c*lx + s*lz, y = cy + ly, z = cz - s*lx + c*lz.
    """
    B, owner = [], []
    for o in J.get("objects", []) + J.get("lights", []):
        if "size" not in o and o["kind"] in LIGHT_SIZE:
            o = {**o, "size": LIGHT_SIZE[o["kind"]]}
        yaw = o.get("yaw_deg", 0.); c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        for x, y0, z, w, h, d in parts(o):
            dx, dz = yaw_xz(yaw, x, z)
            B.append([o["pos"][0] + dx, o["pos"][1] + y0 + h / 2, o["pos"][2] + dz, w / 2, h / 2, d / 2, c, s]); owner.append(o["id"])
    return np.array(B, float).reshape(-1, 8), owner


def walls(J):
    """One dict per wall i, from corner i to corner i + 1: A, B (x, z), u = direction along it, n = unit normal into the room, L."""
    P = np.array(J["room"]["polygon_xz"], float); Q = np.roll(P, -1, 0)
    area = np.sum(P[:, 0] * Q[:, 1] - Q[:, 0] * P[:, 1]) / 2
    out = []
    for i, (A, B) in enumerate(zip(P, Q)):
        L = float(np.linalg.norm(B - A)); u = (B - A) / L
        out.append({"i": i, "A": A, "B": B, "u": u, "n": np.array([-u[1], u[0]]) * np.sign(area), "L": L})
    return out


def on_wall(J, wall, s, y=0., off=0.):
    """Room point s metres along a wall, y up, `off` metres into the room; and the yaw that faces into the room."""
    w = walls(J)[wall]; p = w["A"] + w["u"] * s + w["n"] * off
    return [float(p[0]), float(y), float(p[1])], math.degrees(math.atan2(w["n"][0], w["n"][1]))


def inside(J, x, z, margin=0.):
    """Is (x, z) on the floor, at least `margin` from every wall? Works on arrays."""
    x, z = np.asarray(x, float), np.asarray(z, float); hit = np.zeros(np.broadcast(x, z).shape, bool); near = np.full(hit.shape, np.inf)
    for w in walls(J):
        (ax, az), (bx, bz) = w["A"], w["B"]
        if az != bz:
            hit ^= ((az > z) != (bz > z)) & (x < (bx - ax) * (z - az) / (bz - az) + ax)
        t = np.clip((x - ax) * w["u"][0] + (z - az) * w["u"][1], 0, w["L"])
        near = np.minimum(near, np.hypot(x - ax - t * w["u"][0], z - az - t * w["u"][1]))
    return hit & (near >= margin)


def main_yaw(J):
    """Angle (deg, -45..45) that turns the room frame onto the wall directions."""
    a = sum(w["L"] * np.exp(4j * math.atan2(-w["u"][1], w["u"][0])) for w in walls(J))
    return math.degrees(np.angle(a)) / 4


def aligned(J):
    """(copy turned so that walls run along x and z, back) where back(x, z) and back.yaw(deg) return to the original frame."""
    a = main_yaw(J); K = copy.deepcopy(J)
    turn = lambda x, z: yaw_xz(-a, x, z)
    K["room"]["polygon_xz"] = [list(turn(*p)) for p in J["room"]["polygon_xz"]]

    def move(q):
        for f in ("pos", "look_at"):
            if f in q:
                x, z = turn(q[f][0], q[f][2]); q[f] = [x, q[f][1], z]
        if "points" in q:
            q["points"] = [[turn(p[0], p[2])[0], p[1], turn(p[0], p[2])[1]] for p in q["points"]]
        for h in q.get("heaps", []):
            x, z = turn(h["pos"][0], h["pos"][2]); h["pos"] = [x, h["pos"][1], z]
        if "pos" in q:
            q["yaw_deg"] = q.get("yaw_deg", 0.) - a
        elif "yaw_deg" in q:
            q["yaw_deg"] -= a
        for v in q.get("sessions", {}).values():
            move(v)
    for p in (K.get("light_presets") or {}).values():          # lamps a preset puts somewhere else
        for q in list(p.get("lights", {}).values()) + p.get("add", []):
            move(q)
    for q in K.get("objects", []) + K.get("lights", []) + ([K["subject"]] if K.get("subject") else []):
        move(q)

    def back(x, z):
        return yaw_xz(a, x, z)
    back.yaw = lambda deg: deg + a
    return K, back
