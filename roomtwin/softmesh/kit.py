"""Mesh building blocks and the file format of kind "mesh" (numpy only). Local frame: metres, y up, front +z, origin at the centre of
the footprint on the floor. Faces are counter-clockwise seen from outside.

The .npz:  v (N,3) float32, f (M,3) int32, g (M,) int32 = index into groups, uv (M,3,2) float32 in metres, one per face corner,
           groups = JSON [{"name": "body", "mat": {"kind": "plastic", "color": "#2f2420", ...}}]   mat as in roomtwin/blend/materials.py
"""
import json
import numpy as np


class Mesh:
    def __init__(self): self.v, self.f, self.g, self.uv, self.groups = [], [], [], [], []

    def add(self, V, F, group, mat, uv=None):
        """Append triangles or quads under a group name; the same name twice joins the group."""
        V, F = np.asarray(V, float), np.asarray(F, int)
        if F.shape[1] == 4: F = np.r_[F[:, [0, 1, 2]], F[:, [0, 2, 3]]]; uv = None if uv is None else np.r_[uv[:, [0, 1, 2]], uv[:, [0, 2, 3]]]
        names = [g["name"] for g in self.groups]
        if group not in names: self.groups.append({"name": group, "mat": mat}); names.append(group)
        self.uv.append(box_uv(V, F) if uv is None else uv); self.f.append(F + sum(map(len, self.v))); self.v.append(V); self.g.append(np.full(len(F), names.index(group)))
        return self

    def arrays(self): return np.concatenate(self.v), np.concatenate(self.f), np.concatenate(self.g), np.concatenate(self.uv), self.groups


def save(path, V, F, g, groups, uv=None):
    V, F = np.asarray(V, np.float32), np.asarray(F, np.int32); uv = box_uv(V, F) if uv is None else uv
    np.savez_compressed(path, v=V, f=F, g=np.asarray(g, np.int32), uv=np.asarray(uv, np.float32), groups=json.dumps(groups))


def load(path):
    with np.load(path) as z: return z["v"].astype(float), z["f"].astype(int), z["g"].astype(int), z["uv"], json.loads(str(z["groups"]))


def box_uv(V, F):
    """UV in metres from the axis each face looks along most: the weave and grain of procedural materials keep their true size."""
    P = np.asarray(V)[F]; n = np.abs(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])); k = n.argmax(1)
    return np.take_along_axis(P, np.array([[2, 1], [0, 2], [0, 1]])[k][:, None, :].repeat(3, 1), 2)


def srgb(c):
    c = np.array([int(c.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]); return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def face_colors(g, groups): return np.array([srgb(q["mat"].get("color", "#888888")) for q in groups])[g]


# ------------------------------------------------------------------------------------------------ shapes from curves

def spline(P, n, k=3):
    """n points of a smooth curve through the rows of P (any number of columns), evenly spaced in the first three columns."""
    from scipy.interpolate import CubicSpline, PchipInterpolator
    P = np.asarray(P, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1))]; c = (CubicSpline if k == 3 else PchipInterpolator)(s, P, axis=0)
    u = np.linspace(0, s[-1], 40 * len(P)); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c(u)[:, :3], axis=0), axis=1))]
    return c(np.interp(np.linspace(0, L[-1], n), L, u))


def loft(R, caps=True):
    """Rings (n, m, 3) -> closed surface, quads as triangles. Rings run counter-clockwise seen from the end of the sweep."""
    n, m = R.shape[:2]; i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing="ij"); a, b = i * m + j, i * m + (j + 1) % m
    F = np.stack([a, b, b + m, a + m], -1).reshape(-1, 4); F = np.r_[F[:, [0, 1, 2]], F[:, [0, 2, 3]]]; V = R.reshape(-1, 3)
    if caps:
        V = np.r_[V, R[0].mean(0)[None], R[-1].mean(0)[None]]; k = np.arange(m); l = (k + 1) % m
        F = np.r_[F, np.c_[l, k, np.full(m, n * m)], np.c_[(n - 1) * m + k, (n - 1) * m + l, np.full(m, n * m + 1)]]
    return outward(V, F)


def outward(V, F):
    """Flip all faces when the closed surface is inside out."""
    P = V[F] - V.mean(0); return V, F if np.einsum("ij,ij->", P[:, 0], np.cross(P[:, 1], P[:, 2])) >= 0 else F[:, ::-1]


def rounded(poly, r, k=3):
    """2D polygon with every corner replaced by an arc-like curve of k + 1 points; r = one radius or one per corner."""
    P = np.asarray(poly, float); r = np.broadcast_to(r, len(P)); out = []
    for i, p in enumerate(P):
        a, b = P[i - 1] - p, P[(i + 1) % len(P)] - p; la, lb = np.linalg.norm(a), np.linalg.norm(b); q = min(r[i], .48 * la, .48 * lb); A, B = p + a / la * q, p + b / lb * q
        for t in np.linspace(0, 1, k + 1): out.append((1 - t) ** 2 * A + 2 * t * (1 - t) * p + t * t * B)
    return np.array(out)


def shell(P, thick):
    """Grid of points (n, m, 3) -> thin plate with both faces and rims. thick = metres, scalar or (n, m)."""
    n, m = P.shape[:2]; N = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)); N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-12)
    d = np.broadcast_to(np.asarray(thick, float), (n, m))[..., None] / 2; V = np.r_[(P + N * d).reshape(-1, 3), (P - N * d).reshape(-1, 3)]
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij"); a = (i * m + j).ravel(); q = np.c_[a, a + m, a + m + 1, a + 1]; o = n * m
    e = np.r_[np.arange(m - 1), np.arange(n - 1) * m + m - 1, (n - 1) * m + np.arange(m - 1, 0, -1), np.arange(n - 1, 0, -1) * m]; l = np.r_[e[1:], e[0]]
    Q = np.r_[q, q[:, ::-1] + o, np.c_[e, l, l + o, e + o]]; return outward(V, np.r_[Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])


def dumps(o):
    """JSON with one line per setting: lists of plain values stay on one line."""
    import json, re
    t = json.dumps(o, indent=1); p = None
    while p != t: p = t; t = re.sub(r"\[([^\[\]{}]*?)\n\s*([^\[\]{}]*?)\]", lambda m: "[" + " ".join((m[1] + " " + m[2]).split()) + "]", t)
    return re.sub(r"\[\s*(\[[^{}]*?\])\s*\]", lambda m: "[" + " ".join(m[1].split()) + "]", t)
