"""What colour are the walls, the floor and the things themselves, without the light that falls on them? Measured in the photos.

    measure(J, views)      -> {key: Colour}, key = "wall 2", "floor", "ceiling", "door 0" or (object id, field), field = where the colour goes: "mat", "wood", ...
    paint(J, found)        writes them into room.json. What the reader is sure of stays
    colour(J, views)       both

1. look():   which pixels of a photo really show which part of which thing (boxes of room.json, checked against the depth map)
2. Light:    how much light falls where, from windows, lamps and what the walls send back (roomtwin.light), fitted to the photos
3. solve():  pixel = the thing's own colour x light x what the camera did with this photo. Solved for all photos together.
4. measure(): weighs the result against what the reader said. How good all this is: docs/capture.md, "Colours".
"""
from __future__ import annotations
from dataclasses import dataclass, field

import cv2
import numpy as np

from .. import spec

LONG = 640                       # photos are read at this size: a desk leg is still 8 pixels wide
TIGHT = ("wardrobe", "cabinet", "desk", "table", "monitor", "laptop", "suitcase", "purifier", "frame", "note_grid", "rug", "box", "rounded_box", "wall_plate", "column", "beam", "mattress")
AIRY = ("chair", "office_chair", "stool", "plant", "ring", "lamp", "fan", "table", "desk", "cable", "string_lights", "fairy", "pendant", "tube", "clutter")
# not TIGHT = looser than its box: a pixel counts when its measured point lies inside the box. AIRY = one sees through between its parts


# ------------------------------------------------------------------------------------------------ which part of a thing gives which field of room.json

def _all(q, s, o): return np.ones(len(q), bool)


def _shelf(q, s, o):                                  # the boards that are not hidden by books: sides and top
    return (np.abs(q[:, 0]) > s[0] / 2 - .021) | (q[:, 1] > s[1] - .03)


def _inside(q, s, o, m): return (np.abs(q[:, 0]) < s[0] / 2 - m) & (q[:, 1] > m) & (q[:, 1] < s[1] - m)


def _no_mirror(q, s, o):
    m = o.get("mirror")
    return ~((q[:, 2] > 0) & (q[:, 0] > m[0] - .02) & (q[:, 0] < m[2] + .02) & (q[:, 1] > m[1] - .02) & (q[:, 1] < m[3] + .02)) if isinstance(m, list) else np.ones(len(q), bool)


def _bed(what):
    def f(q, s, o):
        top, head = o.get("mattress_h", .5), q[:, 2] < -s[2] / 2 + .06; low = q[:, 1] < top - .33
        return {"wood": head & (q[:, 1] > top + .12) & (np.abs(q[:, 0]) < .4 * s[0]) | ~head & low & (q[:, 1] > .05),
                "blanket": ~head & (q[:, 2] > -s[2] / 2 + .4 * s[2]) & (q[:, 1] > top - .2),
                "mat": ~head & (q[:, 2] < -s[2] / 2 + .3 * s[2]) & (q[:, 2] > -s[2] / 2 + .08) & (q[:, 1] < top + .03) & (q[:, 1] > top - .15)}[what]
    return f


REGIONS = {                                           # kind: ((field, which points of it, local x y z from the middle of its underside), ...); not listed = all of it is "mat"
    "wardrobe": (("mat", _no_mirror),), "shelf": (("mat", _shelf),),
    "desk": (("mat", lambda q, s, o: q[:, 1] > s[1] - o.get("top", .03) - .005), ("leg_mat", lambda q, s, o: (q[:, 1] < s[1] - .36) & (np.abs(q[:, 0]) > s[0] / 2 - .08))),
    "table": (("mat", lambda q, s, o: q[:, 1] > s[1] - o.get("top", .025) - .005),),
    "bed": tuple((k, _bed(k)) for k in ("wood", "blanket", "mat")),
    "chair": (("mat", lambda q, s, o: q[:, 1] > o.get("seat_h", .45) + .1), ("seat_mat", lambda q, s, o: (np.abs(q[:, 1] - o.get("seat_h", .45)) < .05) & (np.abs(q[:, 0]) < .42 * s[0]))),
    "office_chair": (("mat", lambda q, s, o: (q[:, 1] > o.get("seat_h", .47) + .12) & (np.abs(q[:, 0]) < .3 * s[0]) & (q[:, 2] < -.15 * s[2]) | (np.abs(q[:, 1] - o.get("seat_h", .47)) < .05) & (np.abs(q[:, 0]) < .38 * s[0])),),
    "stool": (("mat", lambda q, s, o: q[:, 1] > s[1] - .04),),
    "plant": (("pot_mat", lambda q, s, o: (q[:, 1] < .2 * s[1]) & (q[:, 1] > .02) & (np.hypot(q[:, 0], q[:, 2]) < .33 * s[0])), ("mat", lambda q, s, o: q[:, 1] > .4 * s[1])),
    "frame": (("art", lambda q, s, o: _inside(q, s, o, .065)), ("mat", lambda q, s, o: ~_inside(q, s, o, .018))),
    "laptop": (("mat", lambda q, s, o: q[:, 1] < .03),),
    "monitor": (), "note_grid": (), "cable": (), "string_lights": (), "wall_plate": (), "beam": (), "column": (), "mesh": (("mat", _all),),
}


def regions(o):
    if o["kind"] == "frame" and (o.get("mirror") or "mirror" in o.get("tags", ())):
        return REGIONS["frame"][1:]
    return REGIONS.get(o["kind"], (("mat", _all),))


# ------------------------------------------------------------------------------------------------ pixels

@dataclass
class Pixels:
    """Everything that was picked, one row per pixel."""
    keys: list                    # key[i] = what row k == i shows
    photos: list
    k: np.ndarray; i: np.ndarray  # number of the key, of the photo
    rgb: np.ndarray               # 0..1 as in the file
    X: np.ndarray; N: np.ndarray  # place and normal in the room
    d: np.ndarray                 # distance to the camera
    at: np.ndarray                # pixel in the photo read at LONG (x, y)
    C: np.ndarray                 # places of the cameras
    rough: list                   # per key: how rough its surface usually is
    what: list                    # per key: "wall", "floor", ... or the kind of thing
    visit: np.ndarray             # per photo: which visit (session) it is from. Every visit has its own light


def rays(v, w, h):
    """Directions of the pixel centres in the room, one unit deep: C + z * d is the point at depth z."""
    x, y = np.meshgrid(np.arange(w) + .5, np.arange(h) + .5); return (np.stack([x, y, np.ones_like(x)], -1) @ np.linalg.inv(v.K_at(w, h)).T) @ v.R


def _slabs(b, C, d):
    """Depth at which rays enter a box of spec.boxes (inf: miss), and the outward normal there."""
    X = np.array([[b[6], 0, -b[7]], [0, 1, 0], [b[7], 0, b[6]]]); a, e = X @ (C - b[:3]), d @ X.T; e = np.where(np.abs(e) < 1e-9, 1e-9, e)
    mid, half = -a / e, b[3:6] / np.abs(e); lo = mid - half; near = lo.max(-1); ax = lo.argmax(-1); hit = (near < (mid + half).min(-1)) & (near > .05)
    return np.where(hit, near, np.inf), -np.sign(np.take_along_axis(e, ax[..., None], -1)) * X[ax]


def _window(b, v, w, h, pad=3):
    """The part of a w x h picture a box can appear in, as slices, or None."""
    q = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * b[3:6]
    P = np.c_[b[0] + b[6] * q[:, 0] + b[7] * q[:, 2], b[1] + q[:, 1], b[2] - b[7] * q[:, 0] + b[6] * q[:, 2]]; px, z = v.project(P)
    if (z <= .1).all(): return None
    if (z <= .1).any(): return np.s_[0:h, 0:w]
    px = px * [w / v.width, h / v.height]; x0, y0 = np.maximum(np.floor(px.min(0)) - pad, 0).astype(int); x1, y1 = np.minimum(np.ceil(px.max(0)) + pad, [w, h]).astype(int)
    return np.s_[y0:y1, x0:x1] if x1 > x0 and y1 > y0 else None


def _shell(J, C, d):
    """Depth, normal and number (0.. walls, then floor, ceiling) of the empty room behind every pixel; and openings: which one, -1 = none."""
    t = np.full(d.shape[:2], np.inf); n = np.zeros(d.shape); k = np.full(d.shape[:2], -1); op = np.full(d.shape[:2], -1); W = spec.walls(J); div = lambda a, b: a / np.where(np.abs(b) < 1e-9, 1e-9, b)

    def put(m, tt, nn, i): t[m] = tt[m]; n[m] = nn; k[m] = i; op[m] = -1
    for w in W:
        u = np.array([w["u"][0], 0, w["u"][1]]); nn = np.array([w["n"][0], 0, w["n"][1]]); A = np.array([w["A"][0], 0, w["A"][1]]); den = d @ nn; tt = div((A - C) @ nn, den); s = (C - A) @ u + tt * (d @ u); m = (den < 0) & (tt > .05) & (tt < t) & (s > -.01) & (s < w["L"] + .01); put(m, tt, nn, w["i"])
        for j, o in enumerate(J["room"].get("openings", [])):
            if o["wall"] == w["i"]:
                y = C[1] + tt * d[..., 1]; op[m & (s > o["s0"] - .09) & (s < o["s1"] + .09) & (y < o["y1"] + .09) & (y > o["y0"] - .09)] = 1000 + j; op[m & (s > o["s0"] + .05) & (s < o["s1"] - .05) & (y < o["y1"] - .05) & (y > o["y0"] + .03)] = j      # 1000 = its frame
    for j, (y, s) in enumerate(((0., 1), (J["room"]["height"], -1))):
        tt = div(y - C[1], d[..., 1]); put((d[..., 1] * s < 0) & (tt > .05) & (tt < t), tt, (0, s, 0), len(W) + j)
    return t, n, k, op


def _unsure(o):
    """How far off the thing may stand (m), as the fit says."""
    s = o.get("sigma", {}); return max(float(s.get("pos", 0.)), .5 * max(s.get("size", [0.])))


def look(J, v, keys, rng, per_key=1200):
    """Rows for Pixels from one photo. keys: list that is filled with what was found."""
    try: im = v.rgb(LONG)
    except (OSError, AttributeError): return [], None          # deleted or broken: the others know enough
    h, w = im.shape[:2]; d = rays(v, w, h); C = v.C; t, n, k, op = _shell(J, C, d); nw = len(J["room"]["polygon_xz"]); objs = {o["id"]: o for o in J.get("objects", []) + J.get("lights", [])}; ids = list(objs)
    who = np.full((h, w), -1); off = np.zeros((h, w)); D = None; solid = np.zeros((h, w), bool); loose = np.full((h, w), -1); vol = np.full((h, w), np.inf)
    if v.depth_path is not None and v.depth_path.exists():
        dm = v.depth(); a, b = dm.size; x, y = ((np.arange(w) + .5) * a / w).astype(int), ((np.arange(h) + .5) * b / h).astype(int); D = np.where(dm.mask, dm.depth_m, 0)[np.ix_(y, x)]; ND = dm.normal_world[np.ix_(y, x)]; P = C + D[..., None] * d
    for b, i in zip(*spec.boxes(J)):
        s = _window(b, v, w, h); far = _unsure(objs[i])
        if s is None or far > .3: continue
        if D is None or objs[i]["kind"] in TIGHT:
            tt, nn = _slabs(b, C, d[s]); m = tt < t[s]; e = 0.
            if far > .02 and D is not None:              # its place is only roughly known: the depth map says how far off it is here
                q = (D[s] - tt)[m & (D[s] > 0) & (np.abs(D[s] - np.where(m, tt, 0)) < 2 * far + .05)]; e = float(np.median(q)) if len(q) > 200 and v.name.replace("IMG_", "") in objs[i].get("evidence", {}).get("photos", ()) else 0.
            t[s][m], n[s][m], who[s][m], off[s][m] = tt[m], nn[m], ids.index(i), e
        else:                                          # measured point inside the box, a little enlarged
            q = P[s] - b[:3]; x, z = b[6] * q[..., 0] - b[7] * q[..., 2], b[7] * q[..., 0] + b[6] * q[..., 2]; g = .03
            if objs[i]["kind"] not in AIRY: solid[s] |= _slabs(b, C, d[s])[0] < np.inf
            m = (np.abs(x) < b[3] + g) & (np.abs(q[..., 1]) < b[4] + g) & (np.abs(z) < b[5] + g) & (D[s] > 0) & (np.prod(b[3:6]) < vol[s]); loose[s][m] = ids.index(i); vol[s][m] = np.prod(b[3:6])
    lab = np.where(who >= 0, who + nw + 2, np.where(op >= 0, -2 - op, k)); X = C + t[..., None] * d            # -2 - j = opening j
    if D is not None:
        tol = .03 + .012 * t; ok = (np.abs(D - t - np.where(who >= 0, off, 0)) < tol) & (D > 0); m = (loose >= 0) & (D < t - .025) & (P[..., 1] > .025); lab = np.where(m, loose + nw + 2, np.where(ok, lab, -1)); n = np.where(m[..., None], ND, n); X = np.where(m[..., None], P, X)
        lab[solid & (lab >= 0) & (lab < nw + 2)] = -1          # the back of a shelf is as deep as the wall behind it
    lab[(lab >= 0) & (lab < nw) & (X[..., 1] < J["room"].get("skirting", .07) + .04)] = -1
    # what the camera could not record: burnt out or black, and the soft edge of it
    v8 = im.astype(np.uint8); bad = ((v8.max(-1) > 249) | (v8.max(-1) < 5)).astype(np.uint8); bad = cv2.dilate(bad, np.ones((3, 3), np.uint8)) > 0
    # edges: a pixel counts when everything around it shows the same thing
    L = lab.astype(np.float32); r = np.ones((5, 5), np.uint8); same = cv2.erode(L, r) == cv2.dilate(L, r); same[:3] = same[-3:] = False; same[:, :3] = same[:, -3:] = False; good = same & ~bad & (lab != -1)
    rows = []

    def add(key, m):
        yx = np.argwhere(m)
        if len(yx) < 12: return
        if len(yx) > per_key: yx = yx[rng.choice(len(yx), per_key, replace=False)]
        if key not in keys: keys.append(key)
        y, x = yx.T; rows.append((np.full(len(yx), keys.index(key)), im[y, x] / 255., X[y, x], n[y, x], np.linalg.norm(X[y, x] - C, axis=1), np.c_[x, y]))
    for c in np.unique(lab[good]):
        m = good & (lab == c)
        if c <= -2:
            o = J["room"]["openings"][-2 - c] if -2 - c < 1000 else None
            if o and o["kind"] == "door" and not o.get("open") and abs(o.get("open_deg", 0)) < 5: add(f"door {-2 - c}", m)
        elif c < nw + 2: add(f"wall {c}" if c < nw else ("floor", "ceiling")[c - nw], m)
        elif c - nw - 2 < len(J.get("objects", [])):          # lamps hide what is behind them, their own colour is not asked
            o = objs[ids[c - nw - 2]]
            s = spec.size_of(o); yaw = np.radians(o.get("yaw_deg", 0.)); yx = np.argwhere(m); q = X[yx[:, 0], yx[:, 1]] - o["pos"]; q = np.c_[np.cos(yaw) * q[:, 0] - np.sin(yaw) * q[:, 2], q[:, 1], np.sin(yaw) * q[:, 0] + np.cos(yaw) * q[:, 2]]
            for field_, f in regions(o):
                e = np.zeros_like(m); g = yx[f(q, s, o)]; e[g[:, 0], g[:, 1]] = True; add((o["id"], field_), e)
    return rows, lab


def pick(J, views, seed=0):
    """All photos -> Pixels."""
    keys, rows, rng = [], [], np.random.default_rng(seed)
    for i, v in enumerate(views.values()):
        many = len({q.session for q in views.values()}) > 1; got, _ = look(spec.for_session(J, "ABCDEFGH"[v.session] if many else None), v, keys, rng); rows += [(r[0], np.full(len(r[0]), i), *r[1:]) for r in got]
    k, i, rgb, X, N, d, at = (np.concatenate(c) for c in zip(*rows)) if rows else (np.zeros(0, int), np.zeros(0, int), *[np.zeros((0, 3))] * 3, np.zeros(0), np.zeros((0, 2)))
    kind = {o["id"]: o["kind"] for o in J.get("objects", [])}; what = [q.split()[0] if isinstance(q, str) else kind[q[0]] for q in keys]
    return Pixels(keys, list(views), k, i, rgb, X, N, d, at, np.array([v.C for v in views.values()]), [.95 if isinstance(q, tuple) and q[1] in ("blanket", "seat_mat", "art") or q[0:1] == ("bed",) and q[1] == "mat" else SHINY.get(w, .9) for q, w in zip(keys, what)], what, np.array([v.session for v in views.values()], int))


# ------------------------------------------------------------------------------------------------ light

CELL = .2                        # m: pixels of one surface closer than this share one light value


def _direct(lights, X, N, own, room):
    """(lights, points) lux that comes straight from every lamp, with the shadows of the furniture. own = the thing each point lies on: it does not shade itself."""
    from ..light.engine import _flatten
    pos, idx, beam = _flatten(lights); d = X[None] - pos[:, None]; r2 = (d ** 2).sum(-1); d /= np.sqrt(r2)[..., None]; e = beam(d) * np.clip(-(d * N[None]).sum(-1), 0, None) / np.maximum(r2, .01); s, p = np.nonzero(e > 0); see = np.zeros(len(s), bool)
    for o in set(own):
        m = np.array([q == o for q in own])[p]; see[m] = ~room.crosses(X[p[m]] + .02 * N[p[m]], pos[s[m]], o)
    s, p = s[see], p[see]; return np.bincount(idx[s] * len(X) + p, e[s, p], len(lights) * len(X)).reshape(len(lights), -1)




ALL_AROUND = {"pendant": ("globe", "shade"), "lamp": ("shade", "disc")}


def sources(J, room):
    """Everything that may light the room: windows, the lamps that are on, and, because lamps get forgotten and sun comes in, a few invented lamps under the ceiling."""
    from ..light import lamps
    S = []; have = [l for l in J.get("lights", []) if spec.lit(l)]
    for j, o in enumerate(J["room"].get("openings", [])):
        if o["kind"] == "window" and not any(l["kind"] == "window" for l in have):
            p, yaw = spec.on_wall(J, o["wall"], (o["s0"] + o["s1"]) / 2, (o["y0"] + o["y1"]) / 2, .03); S.append(lamps.make(dict(id=f"window {j}", kind="window", pos=p, yaw_deg=yaw, size=[.9 * (o["s1"] - o["s0"]), .9 * (o["y1"] - o["y0"])], lumens=1000), room))
    # does it shine all around or only down? The reader is not asked, and it decides how much of the light gets to the ceiling: both, the photos choose
    S += [lamps.make({**l, "lumens": 1000, **st}, room) for l in have for st in ([{"style": q} for q in ALL_AROUND[l["kind"]]] if l["kind"] in ALL_AROUND and "style" not in l else [{}])]; P = np.array(J["room"]["polygon_xz"]); lo, hi = P.min(0), P.max(0); n = np.clip(np.round((hi - lo) / 1.3), 1, 3).astype(int)
    grid = [(x, z) for x in lo[0] + (np.arange(n[0]) + .5) / n[0] * (hi - lo)[0] for z in lo[1] + (np.arange(n[1]) + .5) / n[1] * (hi - lo)[1]]
    for x, z in [q for q in grid if spec.inside(J, *q, .3)] or [q for q in grid if spec.inside(J, *q, .02)][:1] or [P.mean(0)]:          # at least one, also in a corridor
        S += [lamps.make(dict(id="spot", kind="pendant", style="bulb", pos=[float(x), J["room"]["height"], float(z)], size=[.1, .3, .1], lumens=1000), room)]
    return S


SHINY = {"desk": .4, "table": .4, "shelf": .4, "cabinet": .4, "wardrobe": .38, "suitcase": .4, "purifier": .42, "floor": .36, "door": .38, "mug": .25, "frame": .4, "laptop": .4, "box": .5, "chair": .42, "stool": .42, "fan": .4}      # how rough; not listed = matt


class Light:
    """What every source would do at 1000 lumens. E: (places, sources) light on the places, bounces included. The last source is light that is everywhere the same."""

    def __init__(self, J, X, N, own):
        from ..light.engine import Room
        self.room = room = Room.from_spec(J, step=.3); self.S = S = sources(J, room); self.B = B = room.respond(S); E = _direct(S, X, N, own, room); tag = np.array([str(t) for t in room.tag]); q = np.array([str(o) for o in own])
        near = np.concatenate([(((X[k:k + 200, None] - room.C[None]) ** 2).sum(-1) + 50 * ((N[k:k + 200] @ room.N.T) < .8) + 4 * (q[k:k + 200, None] != tag[None]) + 12 * room.buried[None]).argmin(1) for k in range(0, len(X), 200)])
        self.names = [s.id for s in S] + ["everywhere"]; self.E = np.c_[(E + (room.F[near] @ B.T).T).T, np.full(len(X), 100.)]

    def mirrored(self, X, N, C, rough):
        """(rows, sources) what a surface at X shows of its surroundings to a camera at C, on top of its own colour: 4 % of what lies in the mirror direction, more at a flat angle."""
        R, S = self.room, self.S; P, A, NP = R.C, R.A, R.N; B = self.B.copy()
        for k, s in enumerate(S):                             # windows glow themselves, lamps are added as small glowing patches
            if s.surface: B[k] += s.lm / s.area * np.array([np.abs(p - s.pos.mean(0)).max() < 1.2 * s.size and str(t).startswith("opening") for p, t in zip(P, R.tag)])
        lamp = [k for k, s in enumerate(S) if not s.surface]; P = np.r_[P, [S[k].pos.mean(0) for k in lamp]].reshape(-1, 3); A = np.r_[A, [S[k].area for k in lamp]]; glow = np.zeros((len(S), len(lamp))); glow[lamp, range(len(lamp))] = [S[k].lm / S[k].area / 4 for k in lamp]; B = np.c_[B, glow]; out = np.zeros((len(X), len(S) + 1))
        for i in range(0, len(X), 400):
            x, n = X[i:i + 400], N[i:i + 400]; v = C[i:i + 400] - x; v /= np.linalg.norm(v, axis=1, keepdims=True); c = np.clip((v * n).sum(1), .08, 1); r = 2 * (v * n).sum(1, keepdims=True) * n - v; d = P[None] - x[:, None]; r2 = (d ** 2).sum(-1) + .02; d /= np.sqrt(r2)[..., None]
            w = np.clip(np.einsum("ijk,ik->ij", d, n), 0, None) * A / r2; w[:, :len(NP)] *= np.clip(-(d[:, :len(NP)] * NP[None]).sum(-1), 0, None); ro = rough[i:i + 400]; w *= np.clip(np.einsum("ijk,ik->ij", d, r), 1e-3, 1) ** (.5 / ro ** 4 + .5)[:, None]
            F = .04 + np.clip(.96 - ro, 0, 1) * (1 - c) ** 5; out[i:i + 400] = np.c_[F[:, None] * (w @ B.T) / np.maximum(w.sum(1), 1e-9)[:, None], F * 100.]
        return out


# ------------------------------------------------------------------------------------------------ colour numbers

LUMA = np.array([.2126, .7152, .0722])


def linear(v):
    v = np.asarray(v, float); return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)


def encoded(x):
    x = np.clip(x, 0, 1); return np.where(x <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)


def hexed(x): return "#%02x%02x%02x" % tuple(int(round(255 * float(v))) for v in encoded(x))


def unhex(s): return linear([int(s.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def lab(x):
    """CIELAB (D65) of linear sRGB."""
    q = np.asarray(x, float) @ np.array([[.4124, .3576, .1805], [.2126, .7152, .0722], [.0193, .1192, .9505]]).T / [.9505, 1., 1.089]; f = np.where(q > .008856, np.cbrt(np.maximum(q, 1e-9)), 7.787 * q + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def developed(v, film=1.):
    """Light in the scene from the values in the file. film: how much of a phone's contrast curve to take back (0 = the file is plain sRGB)."""
    a = np.log(np.maximum(linear(v), 1e-5)); return np.exp(a if not film else (1 - film) * a + film * np.interp(v, FILM[1], np.log(FILM[0])))


# what a phone does with light: scene -> file, both 0..1 and more. Measured on Blender's "Filmic, Medium High Contrast", of seven curves the closest to this project's phone photos
FILM = np.array([[.001, .009], [.003, .026], [.01, .074], [.03, .173], [.06, .278], [.1, .375], [.18, .5], [.3, .616], [.5, .721], [.7, .779], [1, .836], [1.5, .886], [2, .914], [3, .945], [4, .962], [8, .988], [16, 1.]]).T


# ------------------------------------------------------------------------------------------------ all photos together

@dataclass
class Colour:
    rgb: np.ndarray               # own colour, linear 0..1: what one sees on average, grain and weave included
    sure: float                   # chance that it is within 10 CIELAB steps of the truth
    photos: int
    pixels: int
    more: list                    # other clear colours of the same thing: [(rgb, share of the pixels)], the biggest first
    share: float                  # of the first colour
    raw: np.ndarray               # as the photos alone say, without the reader
    weave: dict | None = None     # of cloth in two colours: {"check_m": m} or {"unit_m": m, "along": "u" / "v"} = stripes, as docs/objects.md has it


USUAL = {"ceiling": (.82, .10, .03, .01, -.03), "wall": (.72, .18, .06, .02, -.06), "door": (.75, .4, .10, .02, -.04), "floor": (.2, .7, .3, .25, -.4), "": (.15, 1., .4, 0., 0.)}
# what a colour is before anybody looks: brightness 0..1, how unsure (log), tint unsure, tint (log r/g, b/g). Nothing in a photo tells a white room in dim light from a grey one in bright light;
# this does. Paint is a little warm. A wall far from it is believed after all (cauchy): one blue wall does not make the light yellow.
DYE = 1.                         # a coloured wall is darker than a white one: by this much (log) per unit of tint (log)
PALER, DEEPER = .9, 1.15          # pictures exaggerate: phones add colour, and who reads a colour off a photo adds it too (log tints times this). They also lift what is dark (log distance from white times that;
# readers allow for it). Fitted to photo sets of six invented rooms, then checked on a seventh: docs/capture.md. Less than .9 fits the average a little better, but dulls a wall that really is deep blue
LONE = .8                        # doubt of what a single photo says, half of it with two: where a camera or a box is a few cm off it shows the neighbour, and no other photo objects
DULL = .9, .35, .35              # how much more wrong a measured colour is (log of brightness, r/g, b/g) the more a thing mirrors
SAME = (.06, .03)                # how much walls of one paint seem to differ (log): brightness, tint
TRUST = (.30, .10)               # how far a measured colour is off when all goes well (log): brightness, tint. From the invented rooms
T3 = np.array([LUMA, [1, -1, 0], [0, -1, 1]]); T3i = np.linalg.inv(T3)      # log rgb <-> brightness, r/g, b/g


def calm(x, dark=1.):
    """A colour as pictures show it (linear rgb) -> as it is: log (brightness, r/g, b/g)."""
    b = T3 @ np.log(np.maximum(x, .003)); return np.r_[np.log(.8) + dark * (b[0] - np.log(.8)), PALER * b[1:]]


def bounded(x):
    """Nothing sends back more light than white paint: too bright a colour gets darker and keeps its tint."""
    return np.maximum(x * min(1, .9 / max(float(np.max(x)), 1e-6)), .003)


def spread(b, white, dark, plain, vivid):
    """How far off a colour is (log): white things are hard to get wrong, black ones in brightness and colourful ones in tint are easy to. b = its log (brightness, r/g, b/g)."""
    t = plain + vivid * min(np.hypot(b[1], b[2]), 1.1); return np.array([white + dark * np.clip(np.log(.8) - b[0], 0, 2.7), t, t])


def expected(key, guess=None):
    """(mean, sigma), each (brightness, r/g, b/g) in logs. guess: (linear rgb, sigma of brightness, sigma of tint) from the reader."""
    if guess is not None: return T3 @ np.log(np.maximum(guess[0], .004)), np.array([guess[1], guess[2], guess[2]])
    a = USUAL.get(key.split()[0] if isinstance(key, str) else "", USUAL[""]); return np.array([np.log(a[0]), a[3], a[4]]), np.array([a[1], a[2], a[2]])


def ls(rows, prior, n, sign=1.):
    """Weighted least squares: rows = (columns (m, 2), values, weights): unknown a + sign * unknown b = value; prior = (value, sigma) per unknown."""
    (cols, y, w), (m, s) = rows, prior; A = np.zeros((n, n)); b = np.zeros(n); f = np.ones(len(y)), sign * np.ones(len(y))
    for a in (0, 1):
        np.add.at(b, cols[:, a], w * y * f[a])
        for c in (0, 1): np.add.at(A, (cols[:, a], cols[:, c]), w * f[a] * f[c])
    return np.linalg.solve(A + np.diag(1 / s ** 2 + 1e-9), b + m / s ** 2)


def solve(P, light=None, guess=None, film=.75, rounds=8, glare=1., log=None):
    """-> own colour per key (log of linear rgb), camera factor per photo (log), and per pixel the light on it and what it mirrors. light: function (X, N, own) -> Light, None = the same light everywhere."""
    from scipy.optimize import nnls
    y = np.log(np.maximum(developed(P.rgb, film), 1e-5)); K, I = len(P.keys), len(P.photos); cell = np.floor(P.X / CELL).astype(int); face = np.round(P.N * 2).astype(int); of = [k if isinstance(k, str) else k[0] for k in P.keys]
    g, G, n = _groups(np.c_[P.k, cell, face]); mean = lambda a, g, n: np.stack([np.bincount(g, a[:, j]) / n for j in range(a.shape[1])], 1)
    X, N = mean(P.X, g, n), mean(P.N, g, n); N /= np.linalg.norm(N, axis=1, keepdims=True); gk = np.zeros(G, int); gk[g] = P.k
    o, O, m = _groups(np.c_[P.i, g]); oi, og = np.zeros(O, int), np.zeros(O, int); oi[o], og[o] = P.i, g; Y = mean(y, o, m); ok = gk[og]; w0 = np.minimum(m, 40.) / 40 * (m >= 6)
    if light is None: R, M, names = np.ones((G, 1)), np.zeros((O, 1)), ["everywhere"]
    else:
        U = light(X, N, [of[k] for k in gk]); R, names = U.E, U.names; M = glare * U.mirrored(X[og], N[og], P.C[oi], np.array([P.rough[k] for k in ok]))
    s = R.mean(); R, M = R / s, M / s; q = [expected(k, (guess or {}).get(k)) for k in P.keys]; pm, ps = np.array([a[0] for a in q]), np.array([a[1] for a in q]); hist = []; S = np.zeros((I + K, 3)); wp = np.ones((K, 3))
    visit = np.unique(P.visit, return_inverse=True)[1]; vo = visit[oi]; phi = np.ones((visit.max() + 1, R.shape[1])); at = lambda A, g, v: (A[g] * phi[v]).sum(1)[:, None]      # light per row: every visit has its own lamps on. Lamps of one tint each fitted no better than white ones
    walls = np.array([j for j, k in enumerate(P.keys) if str(k).startswith("wall")], int); paint = {}; [paint.setdefault(tuple((guess or {}).get(P.keys[j], ("",))[0]), []).append(j) for j in walls]; paint = list(paint.values()); T = len(paint); firm = np.array([k == "ceiling" for k in P.keys])
    # walls that nobody told apart share one paint, an unknown of its own; each wall is that or, now and then, something quite different (cauchy)
    tie = np.array([(I + j, I + K + t) for t, w in enumerate(paint) for j in w], int).reshape(-1, 2); wt = np.ones((len(tie), 3)); wq = np.ones((T, 3)); pt, st = np.array([pm[w[0]] for w in paint]).reshape(-1, 3), np.array([ps[w[0]] for w in paint]).reshape(-1, 3); ps[walls] = 5.; S = np.zeros((I + K + T, 3)); row = np.r_[np.c_[oi, I + ok], tie]; own = np.array([P.keys[w[0]] not in (guess or {}) for w in paint], bool)
    for r in range(rounds):
        L = np.maximum(at(R, og, vo), 1e-6); share = np.clip(1 - at(M, np.arange(O), vo) / np.maximum(np.exp(Y - S[oi]), 1e-6), .15, 1) if r else np.ones((O, 3))      # share of a pixel that is the thing's own colour, not a reflection
        Z = (Y + np.log(share) - np.log(L)) @ T3.T; w1 = w0 * share.min(1) ** 2; sure = np.minimum(1, np.bincount(ok, w1, K) / 6)[ok] / np.maximum(np.bincount(ok, w1, K), 1e-6)[ok] * w1; new = np.zeros_like(S); e = Z - (S @ T3.T)[oi] - (S @ T3.T)[I + ok] if r else 0 * Z
        if r: pt[own, 0] = np.log(USUAL["wall"][0]) - DYE * np.hypot(*(S[I + K:] @ T3.T)[own, 1:].T)
        for c in range(3):                                              # camera and own colours, given the light: brightness and the two tints each on their own. All pixels of one surface share the errors of the light on it: together they count as one opinion
            t, d1 = TRUST[min(c, 1)], SAME[min(c, 1)]; one = np.r_[np.ones(O), -np.ones(len(tie))]
            for _ in range(4 if r else 6):
                new[:, c] = ls((row, np.r_[Z[:, c], np.zeros(len(tie))], np.r_[sure / t ** 2 * huber(e[:, c], .6 * t), wt[:, c] / d1 ** 2]), (np.r_[np.zeros(I), pm[:, c], pt[:, c]], np.r_[np.full(I, 3. if c == 0 else 1.), ps[:, c] / np.sqrt(wp[:, c]), st[:, c] / np.sqrt(wq[:, c])]), I + K + T, one)
                e[:, c] = Z[:, c] - new[oi, c] - new[I + ok, c]; d = (new[I:I + K, c] - pm[:, c]) / ps[:, c]; wp[:, c] = np.where(firm, 1, 1 / (1 + (d / 1.5) ** 2)); wt[:, c] = 1 / (1 + ((new[tie[:, 0], c] - new[tie[:, 1], c]) / (1.5 * d1)) ** 2); wq[:, c] = 1 / (1 + ((new[I + K:, c] - pt[:, c]) / st[:, c] / 1.5) ** 2)
                if c == 0: hot = new[I:I + K, 0] > np.log(.88); pm[hot, 0], ps[hot, 0], wp[hot, 0] = np.log(.85), .05, 1.                    # nothing sends back more than white paint does
        S = new @ T3i.T; e = Y + np.log(share) - np.log(L) - S[oi] - S[I + ok]; hist.append(float(np.sqrt(np.average(e.mean(1) ** 2 * huber(e.mean(1), .3), weights=w1))))
        if light is not None and r < rounds - 1:
            rho = np.exp(S[I + ok]); F = np.exp(Y - S[oi]); A = R[og][:, :, None] * rho[:, None, :] + M[:, :, None]; W = np.sqrt(w0[:, None] * huber(e, .2)) / np.maximum(np.sqrt(F * rho * L), 1e-6)
            for u in range(len(phi)):
                m = vo == u; lam = np.sqrt(m.sum()) * R.mean(0); a, f, w = A[m], F[m], W[m]
                phi[u] = nnls(np.r_[np.concatenate([a[:, :, c] * w[:, c:c + 1] for c in range(3)]), np.diag(.026 * lam)], np.r_[(f * w).T.ravel(), 0 * lam])[0]      # how bright each lamp is, given camera and own colours
                phi[u] /= max(float((R[og[m]] @ phi[u]).mean()), 1e-9)
    if log is not None: log.update(hist=hist, phi=[dict(zip(names, p.round(2).tolist())) for p in phi], cam=S[:I])
    return S[I:I + K], S[:I], np.maximum(at(R, og, vo), 1e-6)[o], at(M, np.arange(O), vo)[o]


def _groups(a):
    _, g, n = np.unique(a, axis=0, return_inverse=True, return_counts=True); return g.ravel(), len(n), n


def huber(e, s): return 1 / np.maximum(1, np.abs(e) / s)


# ------------------------------------------------------------------------------------------------ what the reader says

WORDS = {"white": "#efede8", "cream": "#e9e0c9", "ivory": "#ebe4d2", "beige": "#cdbfa6", "grey": "#8c8c8c", "gray": "#8c8c8c", "black": "#1d1d1e", "brown": "#6b4a33", "wood": "#a97c50", "oak": "#b98f5f", "pine": "#cfa671", "birch": "#d6b98a", "walnut": "#6b4730", "mahogany": "#6a3524",
         "red": "#a5302a", "maroon": "#5e1d22", "orange": "#cf6a2c", "yellow": "#dfbf4a", "green": "#4c7a48", "olive": "#6d6c3a", "teal": "#1f7278", "turquoise": "#2f9a9a", "blue": "#33567f", "navy": "#1f2c4a", "purple": "#6a4684", "violet": "#6a4684", "pink": "#d99aa6", "silver": "#a9abae",
         "aluminium": "#a9abae", "steel": "#a9abae", "brass": "#b08d4c", "gold": "#b08d4c"}
STUFF = ("wood", "oak", "pine", "birch", "walnut", "mahogany", "silver", "aluminium", "steel", "brass", "gold")
PLACES = {"leg": "leg_mat", "legs": "leg_mat", "pot": "pot_mat", "blanket": "blanket", "cover": "blanket", "duvet": "blanket", "cushion": "seat_mat", "seat": "seat_mat", "sheet": "mat"}
MAIN = {"bed": "wood", "plant": "none"}


def words(desc, kind):
    """{field: linear rgb} from "light wood top, black metal legs". A rough first idea, better than none."""
    out = {}
    for part in str(desc or "").lower().replace(" with ", ",").replace(";", ",").split(","):
        w = [q.strip(".()").removesuffix("ish") for q in part.replace("-", " ").split()]; c = [WORDS[q] for q in w if q in WORDS and q not in STUFF] or [WORDS[q] for q in w if q in WORDS]      # "black wood" is black
        if not c: continue
        x = np.mean([unhex(q) for q in c], 0) if "and" not in w or "check" in part else unhex(c[0]); x = x * (.45 if {"dark", "deep"} & set(w) else 1); x = x + (.9 - x) * .35 if {"light", "pale", "off"} & set(w) else x
        f = next((PLACES[q] for q in w if q in PLACES), MAIN.get(kind, "mat")); out.setdefault(f, x)
    return out


def readable(c):
    """Linear rgb of "#rrggbb", "#rgb" or a colour word; None for anything else. One slip of the pen must not cost the whole room its colours."""
    c = str(c or "").strip().lower(); h = c.lstrip("#"); h = "".join(q * 2 for q in h) if len(h) == 3 and c[0] == "#" else h
    if len(h) == 6 and set(h) <= set("0123456789abcdef"): return unhex(h)
    return next((unhex(WORDS[q]) for q in reversed(c.split()) if q in WORDS), None)


STOCK = ("#e6e1d6", "#efede7", "#b08a62")                       # what `roomtwin new` paints an empty room with: nobody's opinion


EYE, LENS, WORD = (.15, .17, .05, .28), (.2, .2, .06, .3), (.25, .2, .06, .7)          # spread() of a guess by eye, of a measurement, of a colour word. From the invented rooms, two readers


def said(mat, stock=()):
    """What is known about a material before measuring: (linear rgb or None, may it be changed?)."""
    m = {"color": mat} if isinstance(mat, str) else mat or {}; c = m.get("reader") if m.get("source") == "photo" else m.get("color") if m.get("color") not in stock else None
    return readable(c), not (m.get("sure") is True or m.get("source") == "user")


def unmeasured(J):
    """The room as it was before colours were measured: the light in it is worked out from that, so a second run gives the same answer as the first."""
    def back(d):
        for k, m in list(d.items()):
            if isinstance(m, str) and k.endswith("mat"): m = {"color": m}      # the light model knows only the long form
            if not isinstance(m, dict) or not {"color", "source"} & set(m): continue
            photo = m.get("source") == "photo"; c = readable(m.get("reader" if photo else "color")); m = {a: b for a, b in m.items() if a not in ("color", "reader", "source", "confidence")}
            if c is not None: d[k] = {**m, "color": hexed(c)}
            elif photo: del d[k]
            else: d[k] = m
        return d
    R = J["room"]; R = back({**R, "openings": [back(dict(o)) for o in R.get("openings", [])], "wall_mats": back({k: {"color": m} if isinstance(m, str) else m for k, m in (R.get("wall_mats") or {}).items()})}); return {**J, "room": R, "objects": [back(dict(o)) for o in J.get("objects", [])]}


def slot(J, key):
    """(dict that holds it, name in there) for a key."""
    R = J["room"]
    if not isinstance(key, str): return next(o for o in J["objects"] if o["id"] == key[0]), key[1]
    k, *n = key.split(); return (R["openings"][int(n[0])], "mat") if k == "door" else (R, k + "_mat")


def opinions(J, keys):
    """{key: (rgb, sigma brightness, sigma tint)} for expected()."""
    out = {}
    for k in keys:
        d, f = slot(J, k); mat = d.get("wall_mats", {}).get(k.split()[1], d.get(f)) if str(k).startswith("wall") else d.get(f); c, free = said(mat, STOCK if isinstance(k, str) else ())
        if c is not None and free: b = calm(c); s = spread(b, *EYE); out[k] = (np.exp(T3i @ b), min(s[0], USUAL["ceiling"][1]) if k == "ceiling" and b[0] > np.log(.6) else s[0], s[1])          # a ceiling that looks white is white
        elif c is not None: out[k] = (c, .03, .02)
        elif not isinstance(k, str) and (w := words(d.get("desc"), d["kind"]).get(f)) is not None: out[k] = (w, *spread(T3 @ np.log(w), *WORD)[:2])
        elif not isinstance(k, str) and (d["kind"], f) == ("plant", "mat"): out[k] = (unhex("#4a6b35"), *spread(T3 @ np.log(unhex("#4a6b35")), *EYE)[:2])          # leaves
        elif str(k).startswith("door") and (w := words(d.get("desc"), "door").get("mat")) is not None: out[k] = (w, *spread(T3 @ np.log(w), *WORD)[:2])
    return out


# ------------------------------------------------------------------------------------------------ the answer

def _clusters(q, w, k):
    """k-means of colours in CIELAB -> number of the cluster per row, biggest first."""
    c = q - np.average(q, 0, w); _, v = np.linalg.eigh((c * w[:, None]).T @ c); t = c @ v[:, -1]; M = np.array([q[np.argsort(t)[int(f * (len(t) - 1))]] for f in np.linspace(.05, .95, k)])
    for _ in range(12):
        n = ((q[:, None] - M[None]) ** 2).sum(-1).argmin(1); M = np.array([np.average(q[n == j], 0, w[n == j]) if (n == j).any() else M[j] for j in range(k)])
    o = np.argsort([-w[n == j].sum() for j in range(k)]); return np.argsort(o)[n]


def _median(x, w):
    o = np.argsort(x, 0); return np.array([x[o[:, j], j][np.searchsorted(np.cumsum(w[o[:, j]]), .5 * w.sum())] for j in range(x.shape[1])])


def _weave(o, X, N, n):
    """Check or stripes, and how wide? Where the light (0) and the dark (1) colour lie on top of a cloth: a row of stripes that fits only in one direction is stripes, in both a check."""
    X = X - np.array(o["pos"]); y = np.radians(o.get("yaw_deg", 0.)); c, s = np.cos(y), np.sin(y); m = (N[:, 1] > .8) & (n < 2)
    if m.sum() < 300 or n[m].std() < .1: return None                          # hardly any of it seen from above, or only one of its tones
    v = n[m] - n[m].mean(); W = np.arange(.02, .25, .004); fit = [np.abs(np.exp(1j * np.pi * q[m][:, None] / W).T @ v) / m.sum() / v.std() for q in (c * X[:, 0] - s * X[:, 2], s * X[:, 0] + c * X[:, 2])]; (a, i), (b, j) = ((f.max(), int(f.argmax())) for f in fit)
    if max(a, b) < .25: return None
    return {"check_m": round(float(W[i if a > b else j]), 3)} if min(a, b) > .5 * max(a, b) else {"unit_m": round(float(W[i if a > b else j]), 3), "along": "v" if a > b else "u"}


TWO = ("blanket", "mattress", "rug", "curtain", "sofa", "pillow", "blob", "mesh", "chair", "office_chair", "clutter")      # things that often have two; on others a second "colour" is nearly always a shine or a shadow


def _two(q, w, i):
    """Two clear colours? Then the cluster per pixel, else None: far apart, each in one piece, and both seen in most photos (else it is only the light)."""
    q = q.copy(); mid = np.average(q, 0, w)
    for p in np.unique(i): q[i == p] += mid - np.average(q[i == p], 0, w[i == p])      # photos differ in light, not in pattern
    n = _clusters(q, w, 2); s = [w[n == j].sum() / w.sum() for j in (0, 1)]
    if min(s) < .15: return None
    m = [np.average(q[n == j], 0, w[n == j]) for j in (0, 1)]; r = [np.sqrt(np.average(((q[n == j] - m[j]) ** 2).sum(1), weights=w[n == j])) for j in (0, 1)]; d = np.linalg.norm(m[0] - m[1])
    both = [min(np.mean(n[i == p] == 0), np.mean(n[i == p] == 1)) > .08 for p in np.unique(i) if (i == p).sum() > 60]; return n if d > 28 and d > 1.1 * sum(r) and np.mean(both or [0]) >= .6 else None      # folds of a plain curtain: up to 26


def _patches(key, kind, q, w, i):
    """Which pixels have which of its colours: None = one colour, else number per pixel, 0 = the main one. A check is three tones: light, dark (1) and where they cross (2)."""
    f = key[1] if isinstance(key, tuple) else ""
    if f == "art": return _clusters(q, w, 3)
    if f != "blanket" and not (f == "mat" and kind in TWO) or (n := _two(q, w, i)) is None: return None
    if f == "blanket" or kind == "mattress":
        n = _clusters(q, w, 3); L = [np.average(q[n == j, 0], weights=w[n == j]) if (n == j).any() else 50. for j in range(3)]; o = np.argsort(L); n = np.select([n == o[2], n == o[0]], [0, 1], 2)
    return n


def _doubt(key, o, kind, raw, dull, apart, photos):
    """How wrong a measured colour may be: sigma of log brightness, r/g, b/g."""
    f = key[1] if isinstance(key, tuple) else ""; thin = .5 if f == "art" or f == "mat" and kind in ("frame", "plant") else 0.
    if o is not None: thin = np.hypot(thin, 3 * (.02 + min(_unsure(o), .1)) / max(sorted(spec.size_of(o))[1], .02))      # cameras and places are a few cm off: a can on the desk may be missed altogether
    return np.sqrt(spread(calm(raw, DEEPER), *LENS) ** 2 + (dull * np.array(DULL)) ** 2 + (.6 * apart) ** 2 + (thin * np.array([1., .4, .4])) ** 2 + (LONE / photos * np.array([1., .5, .5])) ** 2)


def measure(J, views, log=None, pixels=None, light=True, **kw):
    """{key: Colour} for everything the photos show."""
    P = pixels or pick(J, views)
    if not P.keys: return {}
    say = opinions(J, P.keys); J0 = unmeasured(J); _, cam, L, G = solve(P, (lambda X, N, own: Light(J0, X, N, own)) if light else None, guess=say, log=log, **kw)
    # every pixel: what the camera saw, minus what is mirrored, divided by the light that falls there
    v = developed(P.rgb, kw.get("film", .75)) * np.exp(-cam[P.i]); own = np.clip(1 - G / v, .3, 1); r = np.clip(v * own / L, .003, 1.); share = own.min(1); bright = L.mean(1); out = {}
    # how little it can be spoilt by reflections: from where it lies, not from how bright it is (else dark things come out bright)
    see = (.04 / (.04 + (G / L).mean(1))) ** 2 * (bright > .12 * np.median(bright)) + 1e-6
    for k, key in enumerate(P.keys):
        m = P.k == k; x, w, i = r[m], see[m], P.i[m]; n = _patches(key, P.what[k], lab(x), w, i); first = np.ones(len(x), bool) if n is None else n == 0
        check = n is not None and (key[1] == "blanket" or P.what[k] == "mattress"); main = np.ones(len(x), bool) if check else first; raw = _median(x[main], w[main])
        each = [_median(x[u], w[u]) for p in np.unique(i) if (u := main & (i == p)).sum() > 40]; apart = np.std(np.log(each) @ T3.T, 0) if len(each) > 1 else np.array([.3, .1, .1])
        s = _doubt(key, slot(J, key)[0] if isinstance(key, tuple) else None, P.what[k], raw, 1 - float(np.average(share[m])), apart, max(len(each), 1))
        # weighed mean of the photos and the reader (not for a check: does he mean one of its colours or the mixture?). Without a reader the ceiling leans on "white", a wall on "bright, unless it is colourful" (the same for things made them worse)
        a = calm(raw, DEEPER); mean, sig = expected(key, say.get(key)) if key in say and not check or key == "ceiling" else (a, s * 9)
        if P.what[k] == "wall" and key not in say: q = USUAL["wall"]; mean = np.r_[np.log(q[0]) - DYE * np.hypot(*a[1:]), a[1:]]; sig[0] = q[1] * np.hypot(1, (a[0] - mean[0]) / np.hypot(q[1], s[0]) / 1.5)
        g = sig ** 2 / (sig ** 2 + s ** 2); b = mean + g * (a - mean); s = np.sqrt(g) * s; rgb = np.exp(T3i @ b)
        off = np.sqrt(sum(((lab(np.exp(T3i @ (b + s * e))) - lab(rgb)) ** 2).sum() for e in np.eye(3))); part = lambda u: bounded(np.exp(T3i @ (calm(_median(x[u], w[u]), DEEPER) + b - a)))
        sure = float(1 - np.exp(-(10 / np.hypot(off, 6.)) ** 2))          # never quite certain: a dark red curtain in a dark corner looks black
        sure = min(sure, .7) if key == "ceiling" and key not in say else sure          # that it is white was assumed, not seen
        out[key] = Colour(part(first), sure, len(np.unique(i)), int(m.sum()), [(part(n == j), float(w[n == j].sum() / w.sum())) for j in range(1, 3) if (n == j).any()] if n is not None else [], float(w[first].sum() / w.sum()), raw, _weave(slot(J, key)[0], P.X[m], P.N[m], n) if check else None)
    return out


# ------------------------------------------------------------------------------------------------ into room.json

# The builders draw dark grain into the colour, so what one sees is darker than "color". Usual contrast, and how much darker (r, g, b) per unit of it, measured on renders
GRAIN = {"laminate": (.42, (.55, .55, .55)), "wood_planks": (.56, (.52, .60, .65))}
BOARDS = ("wardrobe.mat", "cabinet.mat", "shelf.mat", "desk.mat", "table.mat", "stool.mat", "chair.mat", "frame.mat", "bed.wood")      # drawn as laminate when room.json names no material
ONE_PAINT = 18.                  # walls closer than this in CIELAB (brightness counts .6) get one paint, unless the reader told them apart. Less keeps pale accent walls, but makes a patchwork of a real room lit by window and lamps
VOID = .03                       # less sure than this and nobody said anything: the builder's usual colour is better


def _woody(rgb):
    """Could it be wood? White, black, grey and blue boards get no grain."""
    _, a, b = lab(rgb); return np.hypot(a, b) > 6 and 25 < np.degrees(np.arctan2(b, a)) < 100


def material(rgb, old, usual):
    """room.json material that looks like rgb on average. old = what stands there now; usual = the kind the builder takes by itself."""
    m = {k: v for k, v in old.items() if k not in ("reader", "confidence", "source", "second", "share")} if isinstance(old, dict) else {}
    if (g := GRAIN.get(m.get("kind", usual))) is not None:
        if m.get("kind", usual) == "laminate" and "contrast" not in m and not _woody(rgb): m["contrast"] = 0
        rgb = np.minimum(rgb / (1 - m.get("contrast", g[0]) * np.array(g[1])), .95)
    return {**m, "color": hexed(rgb)}


def _paints(found, walls, told={}, same=ONE_PAINT):
    """Walls that look alike got the same paint, and all of them together know its colour better than each alone. -> [(Colour, walls)], the most common first."""
    left, out = sorted(walls, key=lambda k: -found[k].pixels * found[k].sure), []
    while left:
        a = lab(found[left[0]].rgb); mine = [k for k in left if told.get(k) == told.get(left[0]) and np.linalg.norm((lab(found[k].rgb) - a) * [.6, 1, 1]) < same]; w = np.array([found[k].pixels * found[k].sure for k in mine]); c = [found[k] for k in mine]; left = [k for k in left if k not in mine]
        out.append((Colour(np.exp(np.average([np.log(q.rgb) for q in c], 0, w)), float(np.average([q.sure for q in c], 0, w)), max(q.photos for q in c), sum(q.pixels for q in c), [], 1., c[0].raw), mine))
    return sorted(out, key=lambda q: -q[0].pixels)


def paint(J, found):
    """Write measured colours into J (changed in place) -> {key: "measured" | "kept"}. What the reader is sure of stays; how much a guess counts against a poor or a good
    measurement was weighed in measure(). The guess is kept as "reader": the next run starts from it again, not from its own answer."""
    R, done = J["room"], {}

    def put(d, f, c, usual, stock=()):
        old = d.get(f); was, free = said(old, stock)
        if not free or was is None and c.sure < VOID: return "kept"
        d[f] = {**material(c.rgb, old, usual), "source": "photo", "confidence": round(c.sure, 2), **({"reader": hexed(was)} if was is not None else {})}; return "measured"
    for key, c in found.items():
        if str(key).startswith("wall "): continue
        d, f = slot(J, key)
        if isinstance(key, str):
            usual = {"floor": "wood_planks", "ceiling": "plaster"}.get(key, "paint"); done[key] = put(d, f, c, usual, STOCK)
            if done[key] != "kept": d[f].setdefault("kind", usual)
        elif f == "art":
            old = d.get("art"); done[key] = "kept"
            if c.sure >= VOID and (old is None or old.get("source") == "photo"): d["art"] = {**{n: hexed(x) for n, x in zip("abc", [c.rgb] + [q[0] for q in c.more])}, "source": "photo", "confidence": round(c.sure, 2)}; done[key] = "measured"
        elif f == "seat_mat" and f not in d and ((b := found.get((key[0], "mat"))) is None or np.linalg.norm(lab(c.rgb) - lab(b.rgb)) < 20): done[key] = "kept"      # naming a seat_mat adds a cushion: only when the seat clearly has another colour
        else:
            done[key] = put(d, f, c, "laminate" if f"{d['kind']}.{f}" in BOARDS and d.get("style") != "shell" else ""); m = d[f] if done[key] != "kept" else None
            if m and (f == "blanket" or d["kind"] == "mattress"):              # these builders draw a check when nobody says otherwise
                # not measured (too little of it seen): as the reader or an earlier run has it, stripes if a word says so, else a check
                w = c.weave or {k: m[k] for k in ("unit_m", "along", "check_m") if k in m}; stripes = "along" in w if c.weave else m.get("kind") == "stripes" or m.get("kind") != "fabric_check" and "strip" in str(d.get("desc", "")).lower()
                if not c.more: m.setdefault("kind", "fabric")
                elif m.get("kind", "fabric") in ("fabric", "fabric_check", "stripes"):
                    m = d[f] = {k: v for k, v in m.items() if k not in ("bands", "stripe", "unit_m", "along", "check_m", "cloth")}; other = hexed(c.more[0][0])
                    m.update({"kind": "stripes", "bands": [[m["color"], 1], [other, 1]], "unit_m": .05, "along": "u", **w} if stripes else {"kind": "fabric_check", "stripe": other, **w})
            elif m and c.more: m.update(second=hexed(c.more[0][0]), share=round(c.share, 2))
    own = dict(R.get("wall_mats") or {})
    walls = [k for k in found if str(k).startswith("wall ")]
    for i, (c, walls) in enumerate(_paints(found, walls, {k: hexed(v[0]) for k, v in opinions(J, walls).items()})):
        for k in walls:
            n = k.split()[1]
            if i == 0 and said(own.get(n))[0] is None and said(own.get(n))[1]: own.pop(n, None); continue      # has the colour of the most walls
            done[k] = put(own, n, c, "plaster", STOCK)
            if done[k] != "kept": own[n].setdefault("kind", "plaster")
        if i == 0:
            how = put(R, "wall_mat", c, "plaster", STOCK); done.update({k: how for k in walls if k not in done})
            if how != "kept": R["wall_mat"].setdefault("kind", "plaster")
    R.pop("wall_mats", None)
    if own: R["wall_mats"] = own
    return done


def colour(J, views, log=None):
    """measure() and paint() in one: what `roomtwin objects` calls. -> ({key: Colour}, {key: what was done})"""
    found = measure(J, views, log=log); return found, paint(J, found)
