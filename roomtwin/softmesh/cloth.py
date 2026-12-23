"""Sewing patterns and the finished look of a cloth (numpy only, so the same code runs in Blender and in .venv): outline -> even triangles,
two layers sewn at the sides, thickness with a rolled rim, hems, piping. The falling itself is done by drape.py."""
import math
import numpy as np


def trousers(w, h, leg=.42, rise=.27):
    """w = width at the hems, both legs together; waist at the top (v = 0). Waist and hems stay open."""
    a, L = .11 * w, leg * w; P = [(a, 0), (w - a, 0), (w * .97, rise * h * .8), (w, h), (w - L, h), (w * .515, rise * h), (w * .485, rise * h), (L, h), (0, h), (w * .03, rise * h * .8)]
    return P, {0, 3, 7}


def shirt(w, h, sleeve=.26, cuff=.15):
    """Body with short or long sleeves (sleeve = their length as a share of w, each side); neck at the top. Neck, cuffs and hem stay open."""
    s = sleeve * w; x0, x1 = s, w - s; b = x1 - x0; P = [(x0 + b * .32, 0), (x1 - b * .32, 0), (x1, h * .05), (w, h * .24), (w - .03, h * .24 + cuff), (x1, h * .30), (x1, h), (x0, h), (x0, h * .30), (.03, h * .24 + cuff), (0, h * .24), (x0, h * .05)]
    return P, {0, 3, 6, 9}


PATTERNS = {"rect": lambda w, h: ([(0, 0), (w, 0), (w, h), (0, h)], {0, 1, 2, 3}), "trousers": trousers, "shirt": shirt, "pillow": lambda w, h: ([(0, 0), (w, 0), (w, h), (0, h)], set())}


def inside(P, poly):
    """Even-odd test for many points."""
    x, y = P.T; q = np.asarray(poly, float); r = np.roll(q, -1, 0); c = np.zeros(len(P), bool)
    for (x0, y0), (x1, y1) in zip(q, r):
        if y0 != y1: c ^= ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
    return c


def triangles(poly, step, open_edges=()):
    """Outline -> points about `step` apart, triangles, and per point: index of the outline side it lies on (-1 inside). Corners belong to a sewn side when one of theirs is sewn."""
    from scipy.spatial import Delaunay
    q = np.asarray(poly, float); B, S = [], []
    for i, (a, b) in enumerate(zip(q, np.roll(q, -1, 0))): n = max(1, round(np.linalg.norm(b - a) / step)); B += [a + (b - a) * k / n for k in range(n)]; S += [i if k or i not in open_edges or (i - 1) % len(q) in open_edges else (i - 1) % len(q) for k in range(n)]
    B = np.array(B); lo, hi = q.min(0), q.max(0); dy = step * math.sqrt(3) / 2; ny, nx = int((hi[1] - lo[1]) / dy) + 2, int((hi[0] - lo[0]) / step) + 2
    G = np.array([(lo[0] + step * (i + .5 * (j % 2)), lo[1] + dy * j) for j in range(ny) for i in range(nx)]); G = G[inside(G, q)]; G = G[np.min(np.linalg.norm(G[:, None] - B[None], axis=2), axis=1) > .62 * step]
    P = np.r_[B, G]; T = Delaunay(P).simplices; c = P[T].mean(1); T = T[inside(c, q)]; a, b, d = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]; A = (b[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (d[:, 0] - a[:, 0]); T = T[np.abs(A) > step * step * .02]; A = A[np.abs(A) > step * step * .02]
    return P, np.where(A[:, None] > 0, T, T[:, ::-1]), np.r_[S, np.full(len(G), -1)].astype(int)


def two_layers(P, T, side, open_edges):
    """Front and back sheet sewn along every side that is not open -> pattern points, triangles, layer 0 or 1 per point (sewn points are shared)."""
    n = len(P); sewn = (side >= 0) & ~np.isin(side, list(open_edges)); to = np.arange(n); to[~sewn] = n + np.arange((~sewn).sum()); return np.r_[P, P[~sewn]], np.r_[T, to[T[:, ::-1]]], np.r_[np.zeros(n), np.ones((~sewn).sum())], sewn


def rims(F):
    """Open edges as ordered loops of vertex numbers, running the way their triangles do."""
    e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; key = {(a, b) for a, b in e.tolist()}; nxt = {a: b for a, b in e.tolist() if (b, a) not in key}; out = []
    while nxt:
        a = next(iter(nxt)); L = [a]; b = nxt.pop(a)
        while b != a and b in nxt: L.append(b); b = nxt.pop(b)
        out.append(L)
    return out


def normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.stack([np.bincount(F.ravel(), np.repeat(n[:, k], 3), len(V)) for k in range(3)], 1); return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)


def tube(P, r, seg=6, closed=True):
    """Thin round piping along points -> vertices, triangles, uv."""
    P = np.asarray(P, float); n = len(P); t = np.roll(P, -1, 0) - np.roll(P, 1, 0) if closed else np.gradient(P, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12); ref = np.tile([.31, .93, .2], (n, 1)); u = np.cross(t, ref); u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9); w = np.cross(t, u)
    a = 2 * np.pi * np.arange(seg) / seg; V = (P[:, None] + r * (np.cos(a)[None, :, None] * u[:, None] + np.sin(a)[None, :, None] * w[:, None])).reshape(-1, 3); m = n if closed else n - 1; i, j = np.meshgrid(np.arange(m), np.arange(seg), indexing="ij"); i, j = i.ravel(), j.ravel(); k, l = (i + 1) % n, (j + 1) % seg
    A, B, C, D = i * seg + j, i * seg + l, k * seg + l, k * seg + j; F = np.r_[np.c_[A, B, C], np.c_[A, C, D]]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; uv = np.stack([s[F // seg % n], 2 * np.pi * r * (F % seg) / seg], -1); return V, F, uv


def finish(V, F, uv, thick=.002, hem=0, hem_thick=1.6):
    """One simulated sheet -> cloth with thickness: both faces and a rounded rim, no cap where two layers are sewn. hem = width of a doubled edge along open rims.
    -> vertices, triangles, uv per corner, 1 for every triangle of a hem."""
    N = normals(V, F); L = rims(F); d = np.full(len(V), np.inf)
    if hem and L:      # distance to the nearest open rim along the cloth's own pattern
        R = np.concatenate(L); d = np.min(np.linalg.norm(uv[:, None] - uv[R][None], axis=2), axis=1)
    t = thick / 2 * np.where(d < hem, hem_thick, 1); W = np.r_[V + N * t[:, None], V - N * t[:, None]]; n = len(V); G = [F, F[:, ::-1] + n]; U = [uv[F], uv[F[:, ::-1]]]; m = d < hem * .999 if hem else np.zeros(n, bool); H = [np.where(m[F].all(1), 1, 0)] * 2
    for q in L:
        q = np.array(q); r = np.roll(q, -1); G.append(np.r_[np.c_[r, q, q + n], np.c_[r, q + n, r + n]]); e = np.zeros((2 * len(q), 3, 2)); e[:] = np.r_[uv[q], uv[q]][:, None]; U.append(e); H.append(np.full(2 * len(q), int(bool(hem))))
    return W, np.concatenate(G), np.concatenate(U), np.concatenate(H)
