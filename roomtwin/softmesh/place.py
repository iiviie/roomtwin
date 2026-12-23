"""Put a mesh into the metric room: silhouettes in the photos, measured depth, floor and walls. Runs in .venv (numpy, scipy, numba).

A pose is [x, z, yaw, sx, sy, sz]: feet on `ground` (0, or the top of what it lies on), yaw in radians, one stretch per axis.
Error = 1 - mean outline overlap + depth difference + metres through a wall + a pull towards even stretch.
"""
import json
import numpy as np, cv2
from scipy.optimize import minimize
from .raster import render


class Target:
    """What the photos say about one object: per view a mask, the camera at that size and the measured depth under the mask."""

    def __init__(self, views, masks, px=288, ignore=None):
        self.v = {}
        for n, M in masks.items():
            c = views[n]; s = px / max(M.shape); h, w = round(M.shape[0] * s), round(M.shape[1] * s); r = lambda a: cv2.resize(a.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > .5
            q = {"m": r(M), "K": c.K_at(w, h), "R": c.R, "t": c.t, "w": w, "h": h, "skip": r(ignore[n]) if ignore and n in ignore else np.zeros((h, w), bool)}      # skip: something else may hide it here
            try: d = c.depth(); z = cv2.resize(np.where(d.mask, d.depth_m, 0).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST); q["z"] = np.where(cv2.erode(q["m"].astype(np.uint8), np.ones((3, 3))) > 0, z, 0); q["all"] = np.where(q["m"], 0, z)
            except FileNotFoundError: q["z"] = q["all"] = np.zeros((h, w), np.float32)
            self.v[n] = q

    def compare(self, V, F):
        """Pixels where something measured stands in front of the mesh do not count.
        {view: (outline overlap 0..1, mean depth difference in metres, signed median: + = mesh behind the photo)}"""
        out = {}
        for n, q in self.v.items():
            D, _ = render(V, F, q["K"], q["R"], q["t"], q["w"], q["h"]); s = np.isfinite(D); hid = q["skip"] | ((q["all"] > 0) & (q["all"] < D - .03)); a = s & ~hid; b = q["m"] & ~hid; ok = s & (q["z"] > 0); e = D[ok] - q["z"][ok]
            out[n] = (float((a & b).sum() / max(1, (a | b).sum())), float(np.minimum(np.abs(e), .2).mean()) if ok.any() else .2, float(np.median(e)) if ok.any() else .2)
        return out


def walls_of(shell_json):
    """[(n, d)] with n.x + d >= 0 inside the room. Walls that meet at an inward corner are left out: a plane cannot describe them."""
    W = json.load(open(shell_json))["walls"]; P = np.array([w["A3"] for w in W])[:, [0, 2]]; n = len(P); a = np.roll(P, 1, 0); b = np.roll(P, -1, 0)
    c = np.cross(np.c_[P - a, np.zeros(n)], np.c_[b - P, np.zeros(n)])[:, 2]; reflex = c * np.sign(np.sum(c)) < 0; bad = {i for i in range(n) if reflex[i]} | {(i - 1) % n for i in range(n) if reflex[i]}
    return [(np.array(w["plane"]["n"]), w["plane"]["d"]) for i, w in enumerate(W) if i not in bad]


def move(V, p, ground=0.):
    """Local frame -> room."""
    x, z, yaw, sx, sy, sz = p; c, s = np.cos(yaw), np.sin(yaw); X, Y, Z = V[:, 0] * sx, V[:, 1] * sy, V[:, 2] * sz
    return np.c_[x + c * X + s * Z, ground + Y, z - s * X + c * Z]


def through(V, walls): return sum(max(0., float(-(V @ n + d).min())) for n, d in walls)


def fit(V, F, target, at, size=1., walls=(), ground=0., starts=16, even=.15, depth_w=2.5, yaw=None, spread=.15, uniform=False):
    """Best pose. `at` = rough (x, z), size = rough factor. Tries `starts` headings (or the one given) and polishes the best four."""
    def pose(q): return np.r_[at[0] + q[0] * spread, at[1] + q[1] * spread, q[2] * .4, size * np.exp(np.r_[q[3], q[3], q[3]] * .15 if uniform else q[3:6] * .15)]

    def cost(q):
        p = pose(q); W = move(V, p, ground); c = target.compare(W, F).values(); s = np.log(p[3:] / size)
        return 1 - np.mean([a for a, _, _ in c]) + depth_w * np.mean([b for _, b, _ in c]) + 2 * through(W, walls) + .02 * np.sum(((s - s.mean()) / even) ** 2) + .004 * np.sum((s / .5) ** 2)
    n = 4 if uniform else 6; Y = [yaw] if yaw is not None else np.arange(starts) * 2 * np.pi / starts; Q = sorted(((cost(np.r_[0, 0, y / .4, np.zeros(n - 3)]), y) for y in Y))[:4]; best = None
    for _, y in Q:
        q = np.r_[0, 0, y / .4, np.zeros(n - 3)]
        for step in (.8, .3):      # restarting Nelder-Mead with a fresh simplex gets it out of flat corners
            q = minimize(cost, q, method="Nelder-Mead", options={"initial_simplex": np.r_[q[None], q + np.eye(n) * step], "maxfev": 260, "xatol": 1e-3, "fatol": 1e-4}).x
        c = cost(q)
        if best is None or c < best[0]: best = (c, q)
    return pose(best[1]), best[0]
