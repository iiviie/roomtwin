"""How much light reaches a face, and every surface of the room, from each lamp of a room.json (numpy only, also runs in Blender).
Units: metres, lumen, candela, lux, cd/m2, y up. The maths and its checks: docs/research/lighting-math.md.

Light adds up, so every lamp is evaluated ONCE, alone, at full power. Switching, dimming and mixing colours are then a
weighted sum of those numbers. Nothing is re-rendered.
"""
import copy, functools, math
import numpy as np
from .. import spec
from . import head as headmodel
from .rays import hit_boxes

HEAD = headmodel.load()
REG = [str(n) for n in HEAD["names"]]
UP = np.array([0, 1., 0])


# ------------------------------------------------------------------------------------------------ what surfaces reflect

# share of light a surface sends back when room.json gives no colour: from the default colours of the Blender builders
RHO_KIND = {"wardrobe": .05, "cabinet": .3, "shelf": .25, "desk": .25, "table": .25, "bed": .45, "mattress": .5, "sofa": .25, "pillow": .7,
            "blanket": .35, "rug": .27, "monitor": .03, "laptop": .3, "suitcase": .15, "purifier": .7, "plant": .12, "frame": .35,
            "note_grid": .6, "curtain": .5, "clutter": .3, "blob": .3, "mesh": .25, "column": .7, "beam": .7, "fan": .6}
RHO_MAT = {"plaster": .72, "wood_planks": .3, "laminate": .25, "fabric": .3, "paint": .7, "plastic": .1, "brushed_metal": .55, "glass": .08,
           "mirror": .8, "leaf": .12, "sheer": .6}


def reflectance(mat, default=.3):
    """0..1 from a material's sRGB colour (its luminance in linear light), else from its kind."""
    mat = mat or {}
    if "color" in mat:
        c = mat["color"]; c = [int(c.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)] if isinstance(c, str) else c
        lin = [x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in c[:3]]
        return float(np.clip(np.dot(lin, [.2126, .7152, .0722]), .03, .9))
    return RHO_MAT.get(mat.get("kind"), default)


# ------------------------------------------------------------------------------------------------ the room

def albedo(q):
    """Share of the light a thing sends back; a mirror on its door counts for the part of the front it covers."""
    g = spec.glass(q); r = reflectance(q.get("mat"), RHO_KIND.get(q["kind"], .3)); part = min(1., (g[2] - g[0]) * (g[3] - g[1]) / max(spec.size_of(q)[0] * spec.size_of(q)[1], 1e-6)) if g else 0.
    return .8 * part + r * (1 - part)


class Room:
    """Walls, floor, ceiling and furniture cut into patches. How light bounces between them is solved once, so that a lamp
    only needs its direct light on the patches.  boxes: (n, 8) as in spec.boxes; tag[i] = who patch i belongs to."""

    def __init__(self, polygon, height, boxes=(), rho_box=(), owner=None, rho_wall=.7, rho_floor=.3, rho_ceil=.75, openings=(), step=.25, gap=1e-3):
        self.J = {"room": {"polygon_xz": [[float(x), float(z)] for x, z in polygon], "height": float(height)}}
        self.H, self.walls = float(height), spec.walls(self.J)
        self.boxes = np.asarray(boxes, float).reshape(-1, 8); n = len(self.boxes)
        self.owner = list(owner) if owner is not None else ["box %d" % i for i in range(n)]
        self.rho_box, self.openings = [float(v) for v in rho_box], list(openings)
        P = np.array(self.J["room"]["polygon_xz"]); e = np.roll(P, -1, 0) - P; f = np.roll(e, -1, 0); t = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
        self.convex = bool(np.all(t >= -1e-9) or np.all(t <= 1e-9))            # only a room with an inner corner can hide one wall from another
        parts = [self._flat(step, rho_floor, rho_ceil)]
        for w in self.walls:
            c, a = _grid(np.array([w["A"][0], 0, w["A"][1]]), np.array([w["u"][0], 0, w["u"][1]]) * w["L"], UP * self.H, step)
            nn = np.array([w["n"][0], 0, w["n"][1]]); r = np.full(len(c), rho_wall[w["i"]] if np.ndim(rho_wall) else float(rho_wall)); tag = np.full(len(c), "wall %d" % w["i"], object)
            s = (c - [w["A"][0], 0, w["A"][1]]) @ [w["u"][0], 0, w["u"][1]]
            for i, op in enumerate(openings):
                if op["wall"] == w["i"]:
                    m = (s > op["s0"]) & (s < op["s1"]) & (c[:, 1] > op["y0"]) & (c[:, 1] < op["y1"]); r[m] = op["rho"]; tag[m] = "opening %d" % i
            parts.append((c, np.tile(nn, (len(c), 1)), a, r, tag))
        for b, rho, o in zip(self.boxes, rho_box, self.owner):
            X = np.array([[b[6], 0, -b[7]], [0, 1, 0], [b[7], 0, b[6]]]); h = b[3:6]      # rows: the box's own axes in the room
            for ax in range(3):
                i, j = [k for k in range(3) if k != ax]
                for side in (-1, 1):
                    c, a = _grid(b[:3] + side * h[ax] * X[ax] - h[i] * X[i] - h[j] * X[j], 2 * h[i] * X[i], 2 * h[j] * X[j], step)
                    parts.append((c, np.tile(side * X[ax], (len(c), 1)), a, np.full(len(c), float(rho)), np.full(len(c), o, object)))
        C, N, A, R, T = (np.concatenate(q) for q in zip(*parts))
        q = C + gap * N; keep = (q[:, 1] > 0) & (q[:, 1] < self.H) & ~self.in_box(q)
        keep[keep] = spec.inside(self.J, q[keep, 0], q[keep, 2])
        self.C, self.N, self.A, self.rho, self.tag = (C + 1e-3 * N)[keep], N[keep], A[keep], R[keep], T[keep]
        self._exchange(); self.solve()

    @classmethod
    def from_spec(cls, J, step=.25, skip=("chair", "office_chair", "stool")):
        """Furniture from spec.boxes. Left out: lamp bodies (their light is separate), seats (they move with the person and are
        dark) and things too small to matter for light, which would only cost time."""
        J = {**J, "objects": [_open_laptop(o) for o in J.get("objects", [])]}
        kind = {o["id"]: o for o in J["objects"]}; B, own, rho = [], [], []; seat = {i for o in J["objects"] if spec.is_seat(o) for i in spec.riders(J, o["id"])}
        for b, o in zip(*spec.boxes(J)):
            d = np.sort(2 * b[3:6])
            if o not in kind or kind[o]["kind"] in skip or o in seat or d[2] < .22 or d[1] < .08:
                continue
            B.append(b); own.append(o); rho.append(albedo(kind[o]))
        R = J["room"]; wm = R.get("wall_mats", {})
        ops = [{**op, "rho": .08 if op["kind"] == "window" or not op.get("closed", True) else reflectance(op.get("mat"), .7)} for op in R.get("openings", [])]
        return cls(R["polygon_xz"], R["height"], B, rho, own, [reflectance(wm.get(str(i), R.get("wall_mat")), .7) for i in range(len(R["polygon_xz"]))],
                   reflectance(R.get("floor_mat"), .3), reflectance(R.get("ceiling_mat"), .75), ops, step, gap=.03)

    def _flat(self, step, rho_floor, rho_ceil):
        """Floor and ceiling patches along the main wall direction; a patch cut by a slanted wall keeps only its inside part."""
        a = spec.main_yaw(self.J); P = np.array([spec.yaw_xz(-a, x, z) for x, z in self.J["room"]["polygon_xz"]]); lo, hi = P.min(0), P.max(0); k = 5
        nx, nz = [max(1, round(v / step)) for v in hi - lo]
        x, z = np.meshgrid(lo[0] + (np.arange(nx * k) + .5) / (nx * k) * (hi - lo)[0], lo[1] + (np.arange(nz * k) + .5) / (nz * k) * (hi - lo)[1], indexing="ij")
        wx, wz = spec.yaw_xz(a, x, z); ok = spec.inside(self.J, wx, wz).astype(float)
        cell = lambda v: v.reshape(nx, k, nz, k).sum((1, 3)).ravel()
        n = cell(ok); m = n > 0; cx, cz = cell(wx * ok)[m] / n[m], cell(wz * ok)[m] / n[m]; area = np.prod(hi - lo) / (nx * nz) * n[m] / k ** 2; o = np.ones(m.sum())
        return (np.concatenate([np.c_[cx, 0 * o, cz], np.c_[cx, self.H * o, cz]]), np.concatenate([np.outer(o, UP), -np.outer(o, UP)]), np.tile(area, 2),
                np.r_[rho_floor * o, rho_ceil * o], np.array(["floor"] * len(o) + ["ceiling"] * len(o), object))

    @functools.cached_property
    def buried(self):
        """bool per patch: no light can reach it (inside a desktop made of several boxes, under a laptop)."""
        return self.in_box(self.C + .004 * self.N)

    def in_box(self, q, pad=0., skip=()):
        """bool per point: inside a piece of furniture (grown by pad)?"""
        out = np.zeros(len(q), bool)
        for b, o in zip(self.boxes, self.owner):
            if o not in skip:
                x, z = q[:, 0] - b[0], q[:, 2] - b[2]
                out |= (np.abs(b[6] * x - b[7] * z) < b[3] + pad) & (np.abs(q[:, 1] - b[1]) < b[4] + pad) & (np.abs(b[7] * x + b[6] * z) < b[5] + pad)
        return out

    def crosses(self, p, q, skip=None, eps=1e-3):
        """bool per pair: does the straight line p[i] -> q[i] hit furniture, or a wall of a room with inner corners?"""
        p = np.asarray(p, np.float32); d = np.asarray(q, np.float32) - p; hit = np.zeros(len(p), bool); B = self.boxes.astype(np.float32)
        if skip is not None:
            B = B[[o != skip for o in self.owner]]
        if len(B) and len(p) and (fast := hit_boxes(p, d, B, eps)) is not None:
            hit, B = fast, B[:0]
        cx, cy, cz, hx, hy, hz, c, s = B.T; n = max(1, 60000 // max(len(B), 1))
        for k in range(0, len(p) if len(B) else 0, n):                          # all boxes at once, in pieces that fit the processor's cache
            x, y, z = p[k:k + n, 0, None] - cx, p[k:k + n, 1, None] - cy, p[k:k + n, 2, None] - cz; dx, dy, dz = d[k:k + n, 0, None], d[k:k + n, 1, None], d[k:k + n, 2, None]; t0, t1 = 0., 1.
            for a, v, h in ((c * x - s * z, c * dx - s * dz, hx), (y, dy, hy), (s * x + c * z, s * dx + c * dz, hz)):
                v = 1 / np.where(np.abs(v) < 1e-9, np.float32(1e-9), v); m = -a * v; r = (h - eps) * np.abs(v); t0, t1 = np.maximum(t0, m - r), np.minimum(t1, m + r)
            hit[k:k + n] = (t0 < t1).any(1)
        if not self.convex:
            p, d = p.astype(float), d.astype(float)                            # inner corner: 2D crossing with every wall
            for w in self.walls:
                n, u = w["n"], w["u"]; a = (p[:, 0] - w["A"][0]) * n[0] + (p[:, 2] - w["A"][1]) * n[1]; v = d[:, 0] * n[0] + d[:, 2] * n[1]
                t = -a / np.where(np.abs(v) < 1e-9, 1e-9, v); s = (p[:, 0] + t * d[:, 0] - w["A"][0]) * u[0] + (p[:, 2] + t * d[:, 2] - w["A"][1]) * u[1]
                hit |= (t > 1e-4) & (t < 1 - 1e-4) & (s > 0) & (s < w["L"])
        return hit

    def blocked(self, P, Q, skip=None):
        """bool (len(P), len(Q)): is the line from P[i] to Q[j] interrupted?"""
        P, Q = np.atleast_2d(P), np.atleast_2d(Q)
        return self.crosses(np.repeat(P, len(Q), 0), np.tile(Q, (len(P), 1)), skip).reshape(len(P), len(Q))

    def _exchange(self):
        """F[i, j]: share of the light leaving patch i that lands on patch j."""
        i, j = np.triu_indices(len(self.C), 1); C, N = self.C.astype(np.float32), self.N.astype(np.float32)
        d = C[j] - C[i]; ci, cj = (d * N[i]).sum(1), -(d * N[j]).sum(1); m = (ci > 0) & (cj > 0)
        i, j, ci, cj, r2 = i[m], j[m], ci[m], cj[m], (d[m] ** 2).sum(1); m = ~self.crosses(C[i], C[j]); i, j = i[m], j[m]
        g = (ci * cj)[m] / r2[m]; r2 = np.pi * r2[m]; A = self.A.astype(np.float32); F = np.zeros((len(C), len(C)), np.float32)
        F[i, j], F[j, i] = g * A[j] / (r2 + A[j]), g * A[i] / (r2 + A[i])      # disk approximation, finite when patches touch
        self.F = F / np.maximum(F.sum(1, keepdims=True), 1e-6)                 # closed room: every row sums to 1

    def solve(self):
        """Call again after changing rho."""
        self.G = np.linalg.inv(np.eye(len(self.C)) - self.rho[:, None] * self.F)

    def bounce(self, E0):
        """Radiosity (lm/m2 leaving each patch) from the direct light E0 (lux, patches last) on the patches."""
        return (self.rho * E0) @ self.G.T

    def direct(self, lights, coarse=1):
        """(lights, patches): direct lux, rescaled so that exactly the lamp's flux lands (patches close to a lamp are coarse).
        coarse = 4 uses every fourth sample of a lamp: enough for the walls when hundreds of positions are tried."""
        out = np.zeros((len(lights), len(self.C)))
        for own in {L.body for L in lights}:
            pick = [i for i, L in enumerate(lights) if L.body == own]
            for k in range(0, len(pick), 60):
                ii = pick[k:k + 60]; pos, idx, beam = _flatten([lights[i] for i in ii], coarse)
                d = self.C[None] - pos[:, None]; r2 = (d ** 2).sum(-1); d /= np.sqrt(r2)[..., None]
                e = beam(d) * np.clip(-(d * self.N[None]).sum(-1), 0, None) / r2
                s, p = np.nonzero(e > 0); m = ~self.crosses(self.C[p], pos[s], own); s, p = s[m], p[m]
                out[ii] = np.bincount(idx[s] * len(self.C) + p, e[s, p], len(ii) * len(self.C)).reshape(len(ii), -1)
        landed = out @ self.A / [L.lm for L in lights]
        for L, v in zip(lights, landed):
            L.landed = float(v)
        return out / np.maximum(landed, 1e-6)[:, None]

    def respond(self, lights, coarse=1):
        """Fills L.B, what every patch sends back when only lamp L is on. It does not depend on the person, so it is kept."""
        todo = [L for L in lights if L.B is None or L.room is not self]
        if todo:
            for L, B in zip(todo, self.bounce(self.direct(todo, coarse))):
                L.B, L.room = B, self
        return np.array([L.B for L in lights]).reshape(-1, len(self.C))


def _open_laptop(o):
    """spec draws a laptop as one block, which would shade the desk like a crate: keyboard and lid instead."""
    if o["kind"] != "laptop" or "boxes" in o:
        return o
    w, h, d = spec.size_of(o); return {**o, "boxes": [(0, 0, 0, w, .018, d), (0, .018, -d / 2, w, h - .018, .012)]}


def _grid(o, u, v, step):
    """Centres and areas of the patches of the rectangle o + s*u + t*v."""
    lu, lv = np.linalg.norm(u), np.linalg.norm(v); a, b = max(1, round(lu / step)), max(1, round(lv / step))
    s, t = np.meshgrid((np.arange(a) + .5) / a, (np.arange(b) + .5) / b, indexing="ij")
    return o + s.reshape(-1, 1) * u + t.reshape(-1, 1) * v, np.full(a * b, lu * lv / (a * b))


# ------------------------------------------------------------------------------------------------ lamps: sample points with a beam shape

class Light:
    """pos (S, 3) sample points, axis (3,) or None. lobe: 'cos' (flat glowing face), 'half' (even over a half space: a tube on a
    wall), 'iso', or a number k (cos^k, a beam). size = what the eye calls its width, area = its glowing area (m2)."""

    def __init__(self, id, pos, lm, cct, axis=None, lobe="cos", size=.1, area=None, body=None, surface=False, entry=None):
        self.id, self.pos, self.lm, self.cct, self.lobe, self.size = id, np.atleast_2d(np.array(pos, float)), float(lm), float(cct), lobe, size
        self.axis = None if axis is None else np.array(axis, float) / np.linalg.norm(axis)
        self.area = area or np.pi / 4 * size ** 2; self.body = body              # body: the furniture this light is built into (a screen)
        self.surface = surface                                                    # a window or screen is part of the background, a lamp is a spot in it
        self.entry = entry; self.B = self.room = self.key = None                  # key: set when the lamp is kept for reuse (lamps.Lab)

    def tinted(self, cct):
        L = copy.copy(self); L.cct = float(cct); return L


def _flatten(lights, coarse=1):
    """All samples of all lamps in one list: positions, index of the lamp, and beam(directions away from each sample) in candela."""
    P = [L.pos[::coarse] if len(L.pos) >= 2 * coarse else L.pos for L in lights]; n = [len(p) for p in P]; idx = np.repeat(np.arange(len(lights)), n)
    k = np.array([{"cos": 1, "half": -1, "iso": 0}.get(L.lobe, L.lobe) if L.axis is not None else 0 for L in lights], float)[idx]
    ax = np.array([UP if L.axis is None else L.axis for L in lights])[idx]; I0 = np.array([L.lm / m for L, m in zip(lights, n)])[idx] / (2 * np.pi)

    def beam(d):                                                                  # d: (..., samples, receivers, 3)
        c = (d * ax[:, None]).sum(-1); K, I = k[:, None], I0[:, None]
        return np.where(K > 0, I * (K + 1) * np.clip(c, 0, None) ** np.maximum(K, 1), np.where(K < 0, I * (c > 0), I / 2))
    return np.concatenate(P), idx, beam


def line(a, b, n=12):
    t = (np.arange(n) + .5) / n
    return np.array(a) + t[:, None] * (np.array(b) - np.array(a))


def _frame(axis):
    a = np.array(axis, float) / np.linalg.norm(axis)
    u = np.cross(a, UP) if abs(a[1]) < .95 else np.cross(a, [1., 0, 0])
    u /= np.linalg.norm(u)
    return a, u, np.cross(a, u)


def ring(c, axis, R, n=16):
    _, u, v = _frame(axis); t = 2 * np.pi * np.arange(n) / n
    return np.array(c) + R * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v)


def disk(c, axis, R, n=24):
    _, u, v = _frame(axis); i = np.arange(n) + .5; r, t = R * np.sqrt(i / n), i * np.pi * (3 - 5 ** .5)
    return np.array(c) + (r * np.cos(t))[:, None] * u + (r * np.sin(t))[:, None] * v


def rect(c, axis, w, h, n=6):
    _, u, v = _frame(axis); s = (np.arange(n) + .5) / n - .5; a, b = np.meshgrid(s * w, s * h, indexing="ij")
    return np.array(c) + a.reshape(-1, 1) * u + b.reshape(-1, 1) * v


def rect_irradiance(corners, L, p, n):
    """Closed form (Lambert), the check on the sampling: lux at p (normal n) from a polygon of constant luminance L, all of it above the horizon.
    E = L/2 * | sum_i angle(v_i, v_i+1) * n . (v_i x v_i+1)/|v_i x v_i+1| |"""
    v = np.array(corners) - p; v /= np.linalg.norm(v, axis=1, keepdims=True); w = np.roll(v, -1, 0)
    c = np.cross(v, w); s = np.linalg.norm(c, axis=1)
    return L / 2 * abs(((np.arctan2(s, (v * w).sum(1)) / s)[:, None] * c).sum(0) @ n)


# ------------------------------------------------------------------------------------------------ colour

def planck_rgb(T):
    """Linear Rec.709 RGB of a black body / daylight-ish source, scaled to luminance 1 (Kim et al. cubic fit of x, y)."""
    t = 1e3 / T
    x = (-.2661239 * t**3 - .2343589 * t**2 + .8776956 * t + .179910) if T <= 4000 else (-3.0258469 * t**3 + 2.1070379 * t**2 + .2226347 * t + .240390)
    y = (-1.1063814 * x**3 - 1.34811020 * x**2 + 2.18555832 * x - .20219683) if T <= 2222 else \
        (-.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - .16748867) if T <= 4000 else (3.0817580 * x**3 - 5.87338670 * x**2 + 3.75112997 * x - .37001483)
    X = np.array([x / y, 1, (1 - x - y) / y])
    return np.array([[3.2406, -1.5372, -.4986], [-.9689, 1.8758, .0415], [.0557, -.2040, 1.0570]]) @ X


# ------------------------------------------------------------------------------------------------ the head as a light receiver

def _cell(l):
    """Number of the 2 x 2 degree cell of the globe a direction falls into."""
    a = (np.arccos(np.clip(l[..., 1], -1, 1)) * (90 / np.pi)).astype(int); b = ((np.arctan2(l[..., 0], l[..., 2]) / (2 * np.pi) + .5) * 180).astype(int); return np.minimum(a, 89) * 180 + b % 180


def _tables():
    D = HEAD["dirs"]; a, b = np.meshgrid((np.arange(90) + .5) * np.pi / 90, ((np.arange(180) + .5) / 180 - .5) * 2 * np.pi, indexing="ij")
    return np.argpartition(-(D @ D.T), 7, 1)[:, :7][np.argmax(np.stack([np.sin(a) * np.sin(b), np.cos(a), np.sin(a) * np.cos(b)], -1).reshape(-1, 3).astype(np.float32) @ D.T, 1)]


NEAR = _tables()                                                    # per cell: the closest table direction and its 6 neighbours (0.1 s, once)


def nearest_dir(l):
    """Index of the head table direction closest to each unit vector: look up the cell, then compare 7 candidates instead of 2562."""
    l = np.asarray(l, np.float32); c = NEAR[_cell(l)]; return np.take_along_axis(c, np.argmax(np.einsum("...kj,...j->...k", HEAD["dirs"][c], l), -1)[..., None], -1)[..., 0]


class Head:
    """pos = between the ears at eye height. facing = a direction in the room."""

    def __init__(self, pos, facing, room, near=None):
        self.pos, self.room = np.array(pos, float), room
        f = np.array(facing, float); f[1] = 0; self.f = f / np.linalg.norm(f)
        self.M = np.stack([np.cross(UP, self.f), UP, self.f])                # room -> head: x = the person's left, z = nose
        self.c = self.pos + HEAD["centroid"] @ self.M                         # region centres in the room
        self.near = near or self.surroundings(self.pos, room); l, om = self.near
        self.gather = HEAD["T"][:, nearest_dir(l @ self.M.T)] * om / np.pi    # (regions, patches): region lux per unit patch radiosity
        self.gvec = (om / np.pi)[:, None] * l; self.gsc = om / np.pi / 4      # irradiance vector, scalar illuminance, per unit radiosity
        self.known = {}                                                       # features of lamps already seen from here

    @staticmethod
    def surroundings(pos, room):
        """Direction and solid angle of every patch seen from the head. The same for every way the person turns."""
        d = room.C - pos; r = np.linalg.norm(d, axis=1); l = d / r[:, None]
        om = np.clip(-(l * room.N).sum(1), 0, None) * room.A / r ** 2 * ~room.blocked(pos, room.C)[0]
        return l, om * (4 * np.pi / max(om.sum(), 1e-9) if om.sum() > 2 * np.pi else 1)     # patches fill the full sphere

    def direct(self, lights):
        """(lights, regions) lux, (lights, 3) irradiance vector, (lights,) scalar illuminance: direct light only"""
        pos, idx, beam = _flatten(lights); start = np.unique(idx, return_index=True)[1]
        d = self.c[None] - pos[:, None]; r = np.sqrt((d ** 2).sum(-1)); l = d / r[..., None]
        vis = np.concatenate([~self.room.blocked(self.pos, L.pos, L.body)[0] for L in lights]) if len({L.body for L in lights}) > 1 else ~self.room.blocked(self.pos, pos, lights[0].body)[0]
        t = HEAD["T"][np.arange(len(REG))[None], nearest_dir(-l @ self.M.T)]
        reg = np.add.reduceat(beam(l) / r ** 2 * t * vis[:, None], start)
        d0 = self.pos - pos; r0 = np.linalg.norm(d0, axis=1); l0 = d0 / r0[:, None]; e = beam(l0[:, None])[:, 0] / r0 ** 2 * vis
        return reg, np.add.reduceat(-l0 * e[:, None], start), np.add.reduceat(e, start) / 4


def features(lights, head, room, coarse=1):
    """One row per lamp at full power (luminance only; colour = multiply by planck_rgb)."""
    if not lights:
        return dict(direct=np.zeros((0, len(REG))), face=np.zeros((0, len(REG))), vec=np.zeros((0, 3)), sca=np.zeros(0), patch=np.zeros((0, len(room.C))))
    keep = coarse == 1 and all(L.key for L in lights); new = [L for L in lights if not keep or L.key not in head.known]; rows = []        # tried positions (coarse) are not worth keeping
    if new:
        B = room.respond(new, coarse); reg, vec, sc = head.direct(new); rows = list(zip(reg, reg + B @ head.gather.T, vec + B @ head.gvec, sc + B @ head.gsc, B))
    if keep:
        head.known.update(zip([L.key for L in new], rows)); rows = [head.known[L.key] for L in lights]
    direct, face, vec, sca, B = map(np.array, zip(*rows)); return dict(direct=direct, face=face, vec=vec, sca=sca, patch=B / np.pi)


def lux_on(L, P, n, room, bounced=False):
    """(len(P),) lux on points P of a sheet that faces n, from lamp L at full power. bounced: also what walls and furniture send back."""
    P, n = np.atleast_2d(P), np.asarray(n, float); pos, _, beam = _flatten([L]); d = P[None] - pos[:, None]; r = np.sqrt((d ** 2).sum(-1)); d /= r[..., None]
    E = (beam(d) * np.clip(-(d @ n), 0, None) / r ** 2 * ~room.blocked(pos, P, L.body)).sum(0)
    if bounced:
        B = room.respond([L])[0]; d = room.C[None] - P[:, None]; r2 = (d ** 2).sum(-1); d /= np.sqrt(r2)[..., None]
        E = E + (B * np.clip(d @ n, 0, None) * np.clip(-(d * room.N).sum(-1), 0, None) * room.A / (np.pi * r2 + room.A) * ~room.blocked(P, room.C)).sum(1)
    return E
