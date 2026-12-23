"""Fast light evaluation for a person in a boxy room (numpy only). Units: metres, lumen, candela, lux, cd/m2, y up.

Everything a score needs is a LINEAR feature of each light at full power ("one light at a time"):
  face regions (lux), irradiance vector and scalar illuminance at the head, radiance of every room patch.
Switching, dimming, mixing colours = a weighted sum of the lights' feature vectors. Nothing is re-rendered.
"""
from __future__ import annotations
import numpy as np
import headproxy

HEAD = headproxy.load()
REG = [str(n) for n in HEAD["names"]]


# ------------------------------------------------------------------ geometry
class Box:
    def __init__(self, lo, hi, rho=0.3, name=""):
        self.lo, self.hi, self.rho, self.name = np.array(lo, float), np.array(hi, float), rho, name


def blocked(P, Q, boxes, eps=1e-3):
    """bool (len(P), len(Q)): does the segment P->Q pass through a box? (slab test)"""
    d = Q[None] - P[:, None]
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    out = np.zeros(d.shape[:2], bool)
    for b in boxes:
        t0, t1 = (b.lo + eps - P[:, None]) / d, (b.hi - eps - P[:, None]) / d
        out |= np.maximum(np.minimum(t0, t1).max(-1), 0) < np.minimum(np.maximum(t0, t1).min(-1), 1)
    return out


def quad_patches(o, u, v, n, step):
    lu, lv = np.linalg.norm(u), np.linalg.norm(v)
    a, b = max(1, round(lu / step)), max(1, round(lv / step))
    s, t = np.meshgrid((np.arange(a) + .5) / a, (np.arange(b) + .5) / b, indexing="ij")
    c = np.array(o) + s.reshape(-1, 1) * np.array(u) + t.reshape(-1, 1) * np.array(v)
    return c, np.tile(n, (len(c), 1)), np.full(len(c), lu * lv / (a * b))


class Room:
    """Bounding box minus solid boxes (notches, furniture). Surfaces are cut into patches and inter-reflection is
    solved once: B = (I - rho F)^-1 rho E0. After that every light needs only its direct light E0 on the patches."""

    def __init__(self, lo, hi, rho_wall, rho_floor, rho_ceil, boxes, step=0.25, rho_over=None):
        self.lo, self.hi, self.boxes = np.array(lo, float), np.array(hi, float), boxes
        C, N, A, R, tag = [], [], [], [], []

        def add(o, u, v, n, rho, name):
            c, nn, a = quad_patches(o, u, v, np.array(n, float), step)
            c = c + 1e-3 * nn
            keep = np.all((c > self.lo) & (c < self.hi), 1)
            for b in boxes:
                keep &= ~np.all((c > b.lo) & (c < b.hi), 1)
            C.append(c[keep]); N.append(nn[keep]); A.append(a[keep]); R.append(np.full(keep.sum(), rho)); tag.extend([name] * keep.sum())

        x0, y0, z0 = self.lo; x1, y1, z1 = self.hi; X, Y, Z = x1 - x0, y1 - y0, z1 - z0
        add((x0, y0, z0), (X, 0, 0), (0, 0, Z), (0, 1, 0), rho_floor, "floor")
        add((x0, y1, z0), (X, 0, 0), (0, 0, Z), (0, -1, 0), rho_ceil, "ceiling")
        add((x0, y0, z0), (X, 0, 0), (0, Y, 0), (0, 0, 1), rho_wall, "wall_-z")
        add((x0, y0, z1), (X, 0, 0), (0, Y, 0), (0, 0, -1), rho_wall, "wall_+z")
        add((x0, y0, z0), (0, 0, Z), (0, Y, 0), (1, 0, 0), rho_wall, "wall_-x")
        add((x1, y0, z0), (0, 0, Z), (0, Y, 0), (-1, 0, 0), rho_wall, "wall_+x")
        for b in boxes:
            for ax in range(3):
                for side in (0, 1):
                    n = np.zeros(3); n[ax] = 2 * side - 1
                    o = b.lo.copy(); o[ax] = (b.lo, b.hi)[side][ax]
                    u, v = np.zeros(3), np.zeros(3)
                    i, j = [k for k in range(3) if k != ax]
                    u[i], v[j] = b.hi[i] - b.lo[i], b.hi[j] - b.lo[j]
                    add(o, u, v, n, b.rho, b.name)
        self.C, self.N, self.A, self.rho = map(np.concatenate, (C, N, A, R))
        self.tag = np.array(tag)
        if rho_over is not None:
            self.rho = rho_over(self)
        d = self.C[None] - self.C[:, None]
        r2 = (d ** 2).sum(-1) + np.eye(len(self.C))
        r = np.sqrt(r2)
        ci = np.clip((d * self.N[:, None]).sum(-1) / r, 0, None)
        cj = np.clip(-(d * self.N[None]).sum(-1) / r, 0, None)
        F = ci * cj * self.A[None] / (np.pi * r2 + self.A[None])      # disk approximation, finite when patches touch
        F *= ~blocked(self.C, self.C, boxes)
        F /= np.maximum(F.sum(1, keepdims=True), 1e-6)                 # closed room: every row sums to 1
        self.G = np.linalg.inv(np.eye(len(self.C)) - self.rho[:, None] * F)

    def bounce(self, E0):
        """Radiosity (lm/m2 leaving each patch) from the direct illuminance E0 on the patches."""
        return self.G @ (self.rho * E0)


# ------------------------------------------------------------------ lights: samples + a lobe
class Light:
    """pos (S,3), axis (3,) or None; lobe 'cos' (Lambertian), 'half' (even over a half space), 'iso', ('cosk', k)."""

    def __init__(self, name, pos, lm, cct, axis=None, lobe="cos", size=None, **kw):
        self.name, self.pos, self.lm, self.cct, self.lobe = name, np.atleast_2d(np.array(pos, float)), lm, cct, lobe
        self.axis = None if axis is None else np.array(axis, float) / np.linalg.norm(axis)
        self.size = size
        self.__dict__.update(kw)

    def intensity(self, l):
        """cd per sample towards unit directions l (light -> receiver)"""
        S = len(self.pos)
        if self.lobe == "iso" or self.axis is None:
            return np.full(l.shape[:-1], self.lm / (4 * np.pi * S))
        c = l @ self.axis
        if self.lobe == "half":
            return np.where(c > 0, self.lm / (2 * np.pi * S), 0)
        k = 1 if self.lobe == "cos" else self.lobe[1]
        return self.lm * (k + 1) / (2 * np.pi * S) * np.clip(c, 0, None) ** k

    def E(self, P, N, room):
        """lux on points P with normals N (direct, boxes occlude)"""
        d = self.pos[None] - P[:, None]
        r = np.sqrt((d ** 2).sum(-1)); l = d / r[..., None]
        e = self.intensity(-l) * np.clip((l * N[:, None]).sum(-1), 0, None) / r ** 2
        return (e * ~blocked(P, self.pos, room.boxes)).sum(1)


def line(a, b, n=12):
    t = (np.arange(n) + .5) / n
    return np.array(a) + t[:, None] * (np.array(b) - np.array(a))


def _frame(axis):
    a = np.array(axis, float) / np.linalg.norm(axis)
    u = np.cross(a, [0, 1.0, 0]) if abs(a[1]) < .95 else np.cross(a, [1.0, 0, 0])
    u /= np.linalg.norm(u)
    return a, u, np.cross(a, u)


def ring(c, axis, R, n=16):
    _, u, v = _frame(axis); t = 2 * np.pi * np.arange(n) / n
    return np.array(c) + R * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v)


def disk(c, axis, R, n=24):
    _, u, v = _frame(axis); i = np.arange(n) + .5; r, t = R * np.sqrt(i / n), i * np.pi * (3 - 5 ** .5)
    return np.array(c) + (r * np.cos(t))[:, None] * u + (r * np.sin(t))[:, None] * v


def rect(c, axis, w, h, n=6):
    _, u, v = _frame(axis); s = (np.arange(n) + .5) / n - .5
    a, b = np.meshgrid(s * w, s * h, indexing="ij")
    return np.array(c) + a.reshape(-1, 1) * u + b.reshape(-1, 1) * v


def rect_irradiance(corners, L, p, n):
    """Closed form (Lambert): lux at p (normal n) from a rectangle/polygon of constant luminance L, fully above the horizon.
    E = L/2 * | sum_i angle(v_i, v_i+1) * n . (v_i x v_i+1)/|v_i x v_i+1| |"""
    v = np.array(corners) - p; v /= np.linalg.norm(v, axis=1, keepdims=True); w = np.roll(v, -1, 0)
    c = np.cross(v, w); s = np.linalg.norm(c, axis=1)
    return L / 2 * abs(((np.arctan2(s, (v * w).sum(1)) / s)[:, None] * c).sum(0) @ n)


# ------------------------------------------------------------------ colour
def planck_rgb(T):
    """Linear Rec.709 RGB of a black body / daylight-ish source, scaled to luminance 1 (Kim et al. cubic fit of x, y)."""
    t = 1e3 / T
    x = (-.2661239 * t**3 - .2343589 * t**2 + .8776956 * t + .179910) if T <= 4000 else (-3.0258469 * t**3 + 2.1070379 * t**2 + .2226347 * t + .240390)
    y = (-1.1063814 * x**3 - 1.34811020 * x**2 + 2.18555832 * x - .20219683) if T <= 2222 else \
        (-.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - .16748867) if T <= 4000 else (3.0817580 * x**3 - 5.87338670 * x**2 + 3.75112997 * x - .37001483)
    X = np.array([x / y, 1, (1 - x - y) / y])
    return np.array([[3.2406, -1.5372, -.4986], [-.9689, 1.8758, .0415], [.0557, -.2040, 1.0570]]) @ X


# ------------------------------------------------------------------ the head as a light receiver
class Head:
    def __init__(self, pos, facing, room):
        self.pos, self.room = np.array(pos, float), room
        f = np.array(facing, float); f[1] = 0; f /= np.linalg.norm(f)
        up = np.array([0, 1.0, 0]); left = np.cross(up, f)
        self.M = np.stack([left, up, f])                               # world -> head
        self.f = f
        self.c = self.pos + HEAD["centroid"] @ self.M                 # region centres in the world
        T, D = HEAD["T"], HEAD["dirs"]
        d = room.C - self.pos; r = np.linalg.norm(d, axis=1); l = d / r[:, None]
        om = np.clip(-(l * room.N).sum(1), 0, None) * room.A / r ** 2 * ~blocked(self.pos[None], room.C, room.boxes)[0]
        om *= 4 * np.pi / max(om.sum(), 1e-9) if om.sum() > 2 * np.pi else 1   # patches see the full sphere
        self.gather = T[:, self._bin(l @ self.M.T)] * om / np.pi        # (R, P): region lux per unit patch radiosity
        self.gvec = (om / np.pi)[:, None] * l                           # irradiance vector per unit radiosity
        self.gsc = om / np.pi / 4

    @staticmethod
    def _bin(l):
        return np.argmax(l @ HEAD["dirs"].T, axis=-1)

    def direct(self, L):
        """region lux, irradiance vector, scalar illuminance of the direct light"""
        d = L.pos[None] - self.c[:, None]
        r = np.sqrt((d ** 2).sum(-1)); l = d / r[..., None]
        vis = ~blocked(self.pos[None], L.pos, self.room.boxes)[0]
        t = np.take_along_axis(HEAD["T"], self._bin(l @ self.M.T), 1)
        reg = (L.intensity(-l) / r ** 2 * t * vis).sum(1)
        d0 = L.pos - self.pos; r0 = np.linalg.norm(d0, axis=1); l0 = d0 / r0[:, None]
        e = L.intensity(-l0) / r0 ** 2 * vis
        return reg, (e[:, None] * l0).sum(0), e.sum() / 4


def room_E0(L, room):
    """Direct lux on every room patch, rescaled so that exactly the lamp's flux lands (patches close to a lamp are coarse)."""
    E0 = L.E(room.C, room.N, room)
    L.landed = (E0 * room.A).sum() / L.lm
    return E0 / L.landed


def features(L, head, room):
    """One light at a time -> dict of linear features at full power (luminance only; colour = multiply by planck_rgb)."""
    if getattr(L, "_B", None) is None or L._room is not room:             # the room's response does not depend on the person: do it once
        L._B, L._room = room.bounce(room_E0(L, room)), room
    B = L._B
    reg, vec, sc = head.direct(L)
    return dict(direct=reg, face=reg + head.gather @ B, vec=vec + B @ head.gvec, sca=sc + B @ head.gsc, patch=B / np.pi)
