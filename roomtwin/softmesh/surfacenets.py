"""Closed surface of a signed grid (negative inside): one corner per cell that the surface crosses, quads between them (surface nets)."""
import numpy as np


def surface_nets(f):
    """f (nx, ny, nz) -> corners in grid units, triangles (outward). Evener triangles than marching cubes, numpy only."""
    s = f < 0; C = np.zeros([k - 1 for k in f.shape], np.int8); S = np.zeros((*C.shape, 3)); n = np.zeros(C.shape)
    o = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]; sl = lambda p: tuple(slice(k, k + m) for k, m in zip(p, C.shape))
    for i, p in enumerate(o):
        for q in o[i + 1:]:
            if sum(abs(a - b) for a, b in zip(p, q)) != 1: continue
            A, B = f[sl(p)], f[sl(q)]; x = (A < 0) != (B < 0); t = np.where(x, A / np.where(x, A - B, 1), 0); n += x
            for k in range(3): S[..., k] += np.where(x, p[k] + t * (q[k] - p[k]), 0)
    m = n > 0; I = np.full(C.shape, -1); I[m] = np.arange(m.sum()); V = np.argwhere(m) + S[m] / n[m][:, None]; Q = []
    for k in range(3):       # every grid edge with a sign change becomes one quad around it
        a, b = [j for j in range(3) if j != k]; c = [slice(1, -1)] * 3; c[k] = slice(0, -1); d = list(c); d[k] = slice(1, None); lo, hi = s[tuple(c)], s[tuple(d)]; e = np.argwhere(lo != hi); u = lo[lo != hi]; e = e + [0 if j == k else 1 for j in range(3)]
        def at(da, db): g = e.copy(); g[:, a] -= da; g[:, b] -= db; return I[tuple(g.T)]
        q = np.stack([at(1, 1), at(0, 1), at(0, 0), at(1, 0)], 1); flip = u if k != 1 else ~u; Q.append(np.where(flip[:, None], q, q[:, ::-1]))
    Q = np.concatenate(Q); p = V[Q]; s1 = ((p[:, 0] - p[:, 2]) ** 2).sum(1) <= ((p[:, 1] - p[:, 3]) ** 2).sum(1)       # split along the shorter diagonal
    return V, np.r_[Q[s1][:, [0, 1, 2]], Q[s1][:, [0, 2, 3]], Q[~s1][:, [0, 1, 3]], Q[~s1][:, [1, 2, 3]]]
