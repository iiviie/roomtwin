"""Sculpting with formulas: a body is a sum of round shapes that melt into each other, given as "how far is this point from the skin" (a signed distance
function, negative inside). Rounded, organic things with soft creases come out of a few lines, always the same, at any fineness. numpy, plus the OpenVDB that ships with Blender.

    f = lambda X: smin(ball(X, (0, 0, 0), .1), tube(X, [(0, 0, 0), (0, 0, .3)], [.05, .03]), .02)
    V, Q = mesh(f, (-.2, -.2, -.2), (.2, .2, .4), .002)          # vertices, quads
X is an array of points (n, 3); every shape returns n distances in metres."""
import numpy as np


def smin(a, b, k):
    """Union whose seam is rounded over a width of about k."""
    h = np.maximum(k - np.abs(a - b), 0) / k; return np.minimum(a, b) - h * h * h * k / 6


def smax(a, b, k): return -smin(-a, -b, k)
def cut(a, b, k): return smax(a, -b, k)      # a without b


def turned(X, at, R=None):
    """Points in the frame of a shape that stands at `at`, turned by the 3x3 matrix R."""
    P = X - np.asarray(at, np.float32); return P if R is None else P @ np.asarray(R, np.float32)


def ball(X, at, r, R=None):
    """Ellipsoid; r = one radius or three."""
    P = turned(X, at, R); r = np.broadcast_to(np.asarray(r, np.float32), 3); q = P / r; a = np.sqrt((q * q).sum(-1)); b = np.sqrt(((q / r) ** 2).sum(-1)); return a * (a - 1) / np.maximum(b, 1e-6)


def tube(X, P, r, k=0.0):
    """Round bar along the points P with one radius per point. k > 0 softens the inside of the bends."""
    P = np.asarray(P, np.float32); r = np.broadcast_to(np.asarray(r, np.float32), len(P)); out = None
    for a, b, ra, rb in zip(P, P[1:], r, r[1:]):
        d = b - a; t = np.clip((X - a) @ d / max(float(d @ d), 1e-12), 0, 1); q = X - a - t[:, None] * d; e = np.sqrt((q * q).sum(-1)) - (ra + (rb - ra) * t); out = e if out is None else smin(out, e, k) if k else np.minimum(out, e)
    return out


def box(X, at, half, r, R=None):
    q = np.abs(turned(X, at, R)) - (np.asarray(half, np.float32) - r); return np.sqrt((np.maximum(q, 0) ** 2).sum(-1)) + np.minimum(q.max(-1), 0) - r


def both(X): return np.stack([np.abs(X[:, 0]), X[:, 1], X[:, 2]], -1)      # one side described, the other is its mirror image


def curve(P, n=6):
    """Smooth line through the points (Catmull-Rom), n steps between two of them."""
    P = np.asarray(P, float); Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); out = []
    for i in range(len(P) - 1):
        a, b, c, d = Q[i:i + 4]
        for t in np.arange(n) / n: out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out + [P[-1]], np.float32)


def noise(X, size, seed=0):
    """Smooth random values, about -1 .. 1, changing over `size` metres (value noise with a fixed random table)."""
    q = X / np.asarray(size, np.float32) + 1000.; i = np.floor(q).astype(np.int64); f = q - i; f = f * f * (3 - 2 * f); T = np.random.default_rng(seed).uniform(-1, 1, 4096).astype(np.float32); out = 0
    for c in range(8):
        o = np.array([c & 1, c >> 1 & 1, c >> 2 & 1]); j = i + o; h = (j[:, 0] * 73856093 ^ j[:, 1] * 19349663 ^ j[:, 2] * 83492791) & 4095; w = np.where(o, f, 1 - f).prod(-1); out = out + w * T[h]
    return out


def grad(f, V, at, e=3e-4):
    """Direction in which the distance grows, and how fast; at = f(V)."""
    D = np.stack([f(V + np.eye(3, dtype=np.float32)[i] * e) - at for i in range(3)], -1); n = np.sqrt((D * D).sum(-1, keepdims=True)); return D / np.maximum(n, 1e-12), n[:, 0] / e


def mesh(f, lo, hi, h, coarse=4, polish=1):
    """The surface f = 0 inside the box lo .. hi as (vertices, quads), about h metres fine. Only the neighbourhood of the surface is computed finely."""
    import openvdb
    lo, hi = (np.asarray(v, np.float32) for v in (lo, hi)); H = h * coarse; n = np.ceil((hi - lo) / H).astype(int); at = lambda idx, s: (idx * np.float32(s) + lo).astype(np.float32)
    C = np.stack(np.meshgrid(*(np.arange(k) for k in n), indexing="ij"), -1).reshape(-1, 3); d = f(at(C + .5, H)); near = np.abs(d) < H * 1.6
    out = np.repeat(np.repeat(np.repeat(np.where(d < 0, -3 * h, 3 * h).astype(np.float32).reshape(n), coarse, 0), coarse, 1), coarse, 2)
    s = np.stack(np.meshgrid(*(np.arange(coarse),) * 3, indexing="ij"), -1).reshape(-1, 3); I = (C[near][:, None] * coarse + s).reshape(-1, 3)
    out[tuple(I.T)] = np.concatenate([f(at(I[i:i + 400000], h)) for i in range(0, len(I), 400000)]); g = openvdb.FloatGrid(); g.background = 3 * h; g.copyFromArray(np.clip(out, -3 * h, 3 * h)); V, Q = g.convertToQuads(0.0); V = at(V, h)
    for _ in range(polish):      # onto the exact surface: takes the steps of the grid out
        d = f(V); N, L = grad(f, V, d); V = V - N * np.clip(d / np.maximum(L, .3), -h, h)[:, None]
    return V, np.asarray(Q)[:, ::-1]
