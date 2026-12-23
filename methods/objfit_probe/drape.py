"""Research probe: lay cloth sheets one after another on a heightfield (position-based dynamics, numpy only, deterministic).

Each finished sheet is rasterised into the heightfield, so the next one rests on it: no cloth-cloth collision, nothing falls through.
    python drape.py out.npz   ->  bean-bag clothes pile of room1 (z up, metres)
"""
import sys, time
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter


class Field:
    def __init__(s, x0, y0, w, h, cell=.01): s.o = np.array([x0, y0]); s.c = cell; s.H = np.zeros((round(h / cell), round(w / cell)))
    def grid(s): ny, nx = s.H.shape; return np.meshgrid(s.o[0] + (np.arange(nx) + .5) * s.c, s.o[1] + (np.arange(ny) + .5) * s.c)
    def at(s, xy, A): q = (xy - s.o) / s.c - .5; return map_coordinates(A, [q[:, 1], q[:, 0]], order=1, mode="nearest")
    def add(s, P, t):
        ij = np.clip(((P[:, :2] - s.o) / s.c).astype(int), 0, np.array(s.H.shape)[::-1] - 1); L = np.zeros_like(s.H); np.maximum.at(L, (ij[:, 1], ij[:, 0]), P[:, 2] + t)
        L = maximum_filter(L, 3); s.H = np.maximum(s.H, gaussian_filter(L, .7) * (L > 0))


def drape(F, size, centre, angle, rng, spacing=.015, gather=.72, thick=.006, steps=260, bounds=None):
    nx, ny = (max(6, round(v / spacing) + 1) for v in size); U, V = np.meshgrid((np.arange(nx) - (nx - 1) / 2) * spacing, (np.arange(ny) - (ny - 1) / 2) * spacing)
    ph = rng.uniform(0, 6.28, 6); k = rng.uniform(9, 20, 3); u = U * gather; v = V * (gather + .1)          # gathered start: the extra length becomes folds
    z = .035 * np.sin(k[0] * U + ph[0] + 2 * np.sin(k[1] * .5 * V + ph[1])) + .02 * np.sin(k[2] * (U + V) + ph[2]); c, s = np.cos(angle), np.sin(angle)
    P = np.stack([centre[0] + c * u - s * v, centre[1] + s * u + c * v, z], -1).reshape(-1, 3); P[:, 2] += (F.at(P[:, :2], F.H) - P[:, 2]).max() * .5 + F.at(P[:, :2], F.H) * .5 + .05
    I = np.arange(nx * ny).reshape(ny, nx); pr = lambda a, b, w: (a.ravel(), b.ravel(), w)
    E = [pr(I[:, :-1], I[:, 1:], 1.), pr(I[:-1], I[1:], 1.), pr(I[:-1, :-1], I[1:, 1:], .5), pr(I[:-1, 1:], I[1:, :-1], .5), pr(I[:, :-2], I[:, 2:], .12), pr(I[:-2], I[2:], .12)]
    A = np.concatenate([e[0] for e in E]); B = np.concatenate([e[1] for e in E]); W = np.concatenate([np.full(len(e[0]), e[2]) for e in E]); R = np.stack([U, V], -1).reshape(-1, 2); L = np.linalg.norm(R[A] - R[B], axis=1)
    n = np.bincount(A, W, nx * ny) + np.bincount(B, W, nx * ny); gy, gx = np.gradient(gaussian_filter(F.H, 1), F.c); vel = np.zeros_like(P); dt = .012
    for it in range(steps):
        Q = P + vel * dt; Q[:, 2] -= 9.8 * dt * dt
        for _ in range(10):
            d = Q[A] - Q[B]; l = np.linalg.norm(d, axis=1) + 1e-9; m = (W * np.where(l > L, 1., .35) * (l - L) / l * .5)[:, None] * d     # stiff against stretch, soft against compression
            for a in range(3): Q[:, a] += 1.3 * (np.bincount(B, m[:, a], len(Q)) - np.bincount(A, m[:, a], len(Q))) / n
        h = F.at(Q[:, :2], F.H) + thick; pen = h - Q[:, 2]; hit = pen > 0; g = np.stack([-F.at(Q[:, :2], gx), -F.at(Q[:, :2], gy), np.ones(len(Q))], -1); g /= np.linalg.norm(g, axis=1, keepdims=True)
        Q[hit] += (pen * g[:, 2])[hit, None] * g[hit]; Q[hit, :2] = P[hit, :2] + .15 * (Q[hit, :2] - P[hit, :2])          # friction
        if bounds: Q[:, 0] = np.clip(Q[:, 0], bounds[0] + .01, bounds[1] - .01); Q[:, 1] = np.clip(Q[:, 1], bounds[2] + .01, bounds[3] - .01)
        Q[:, 2] = np.maximum(Q[:, 2], thick); vel = (Q - P) / dt * .97; P = Q
    fc = np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 4); st = np.linalg.norm(P[A] - P[B], axis=1)[W == 1.] / L[W == 1.]
    F.add(np.concatenate([P, P[fc].mean(1)]), thick); return P, fc, float(np.percentile(st, 95))


def bean(F, c, r, h, dent=.05):
    X, Y = F.grid(); q = ((X - c[0]) / r[0]) ** 2 + ((Y - c[1]) / r[1]) ** 2; z = h * np.sqrt(np.clip(1 - q ** 1.25, 0, 1)) - dent * np.exp(-q * 5); F.H = np.maximum(F.H, z)


if __name__ == "__main__":
    t = time.time(); rng = np.random.default_rng(4); F = Field(-2.2, -1.26, 1.8, 1.3); bean(F, (-1.36, -.80), (.56, .45), .50); out = {"H0": F.H.copy(), "origin": F.o, "cell": F.c}
    S = [("denim", (.62, .5), (-1.62, -.86)), ("royal_blue", (.6, .5), (-1.50, -.74)), ("teal_cloth", (.55, .5), (-1.32, -.86)), ("grey_tee", (.62, .52), (-1.02, -.86)), ("black_tee", (.66, .52), (-1.16, -.98)), ("cream_cloth", (.4, .3), (-1.45, -1.0)), ("yellow_cloth", (.4, .3), (-1.38, -.60)), ("orange_cloth", (.32, .26), (-1.10, -.56))]
    for i, (n, s, c) in enumerate(S): P, fc, st = drape(F, s, c, rng.uniform(0, 3.1), rng, bounds=(-2.2, -.4, -1.25, .04)); out[f"P{i}"], out[f"F{i}"] = P, fc; print(n, "z %.2f..%.2f" % (P[:, 2].min(), P[:, 2].max()), "stretch p95 %.2f" % st)
    out["names"] = np.array([x[0] for x in S]); np.savez_compressed(sys.argv[1], **out); print("total %.1f s" % (time.time() - t))
