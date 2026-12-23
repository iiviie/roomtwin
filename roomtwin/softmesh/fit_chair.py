"""Sizes and place of the plastic armchair from clicked corners and its outline.

    .venv/bin/python -m roomtwin.softmesh.fit_chair rooms/room1/soft_tasks.json chair        # 4 minutes on one core

Reads "clicks" of the task: {session: {view: {corner name: [x, y]}}} (names: `chair.keypoints`; pixels at 1536 px on the long side; four corners in
two photos are enough to start), the masks that `python -m roomtwin.softmesh` made, and "poses" as a first guess [x, z, yaw in degrees] per session.
Writes "params" and "poses" back into the task file. The chair has one shape in all sessions, so photos of every session help.
"""
import json, sys, time
from pathlib import Path
import numpy as np, cv2
from scipy.optimize import least_squares
from ..views import load_views
from . import chair, kit, place, raster

STEP = dict(h=.015, arm_h=.015, back_w=.015, front_x=.015, front_z=.02, foot_x=.015, foot_z=.02, rear_x=.015, rear_z=.02, top_z=.02, hip_z=.02, pad_front=.03, pad_back=.02, pad_w=.015, pad_t=.006,
            apron=.02, rear_wx=.15, rear_wz=.15, rear_mx=.01, rear_mz=.01, seat_h=.012)      # what may change, and by how much before it costs something
POSE = np.array([.03, .03, .04])
CORNERS = 11      # the first so many of STEP move the clickable corners


def cma(f, x, sigma, rounds, seed=0, say=print):
    """Plain CMA-ES: minimise f by sampling around the best guesses so far and learning which directions go together."""
    r = np.random.default_rng(seed); n = len(x); lam = 4 + int(3 * np.log(n)) + 2; mu = lam // 2; w = np.log(mu + .5) - np.log(np.arange(1, mu + 1)); w /= w.sum(); me = 1 / (w ** 2).sum(); cs = (me + 2) / (n + me + 5); cc = (4 + me / n) / (n + 4 + 2 * me / n)
    c1 = 2 / ((n + 1.3) ** 2 + me); cm = min(1 - c1, 2 * (me - 2 + 1 / me) / ((n + 2) ** 2 + me)); C = np.eye(n); ps = pc = np.zeros(n); chi = n ** .5 * (1 - 1 / (4 * n)); m = x; best = (f(x), x)
    for g in range(rounds):
        L = np.linalg.cholesky(C + 1e-12 * np.eye(n)); Y = r.normal(size=(lam, n)) @ L.T; c = np.array([f(m + sigma * y) for y in Y]); o = np.argsort(c)
        if c[o[0]] < best[0]: best = c[o[0]], m + sigma * Y[o[0]]
        y = w @ Y[o[:mu]]; m = m + sigma * y; ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * me) * np.linalg.solve(L, y); h = np.linalg.norm(ps) < (1.4 + 2 / (n + 1)) * chi * np.sqrt(1 - (1 - cs) ** (2 * (g + 1)))
        pc = (1 - cc) * pc + h * np.sqrt(cc * (2 - cc) * me) * y; C = (1 - c1 - cm) * C + c1 * np.outer(pc, pc) + cm * (Y[o[:mu]].T * w) @ Y[o[:mu]]; sigma *= np.exp(cs / (1 + cs) * (np.linalg.norm(ps) / chi - 1))
        if g % 40 == 0: say(f"round {g}: {best[0]:.4f}")
    return best


def fit(t, views, masks, rounds=260):
    """t = the chair's task, masks = {view: mask of the main session}. -> params, poses, overlaps, click errors in pixels"""
    base = {**chair.P0, **t.get("params", {})}; names = list(STEP); sc = np.array(list(STEP.values())); p0 = np.array([base[k] for k in names]); S = list(t["clicks"]); main = t["session"]; n = len(names)
    P0 = np.array([[a, b, np.radians(c)] for a, b, c in (t["poses"][s] for s in S)]); T = {}; px = {v: 1536 / max(views[v].size) for s in S for v in t["clicks"][s]}
    half = lambda a: cv2.resize(a.astype(np.float32), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) > .5
    for v, m in masks.items():
        dark = np.zeros(m.shape, np.uint8)      # a part the mask misses, outlined by hand: counts neither way
        if v in t.get("skip", {}): cv2.fillPoly(dark, [np.array(t["skip"][v], np.int32)], 1)
        a = half(m); T[v] = a, half(dark), views[v].K_at(a.shape[1], a.shape[0])

    def split(q): return {**base, **dict(zip(names, p0 + q[:n] * sc))}, P0 + q[n:].reshape(-1, 3) * POSE

    def clicks(q):
        p, W = split(q); K = chair.keypoints(p); return [np.linalg.norm(views[v].project(place.move(np.array([K[k] for k in d]), np.r_[w, 1, 1, 1]))[0] * px[v] - np.array(list(d.values()), float), axis=1) for s, w in zip(S, W) for v, d in t["clicks"][s].items()]

    def overlaps(q):
        p, W = split(q); V, F, k = [], [], 0
        for M in chair.build(**{**p, "pad_n": 20}): X, G = M.arrays()[:2]; V.append(X); F.append(G + k); k += len(X)
        V = place.move(np.concatenate(V), np.r_[W[S.index(main)], 1, 1, 1]); F = np.concatenate(F); out = []
        for v, (m, skip, K) in T.items(): D, _ = raster.render(V, F, K, views[v].R, views[v].t, m.shape[1], m.shape[0]); s, g = np.isfinite(D) & ~skip, m & ~skip; out.append((s & g).sum() / max(1, (s | g).sum()))
        return np.array(out)

    def cost(q):
        p, _ = split(q)
        if p["seat_h"] > p["arm_h"] - .15 or p["front_z"] < p["hip_z"] + .15: return 99.
        wt = np.concatenate([np.full(len(d), 1. if s == main else .5) for s in S for d in t["clicks"][s].values()]); return 2 * (1 - overlaps(q)).sum() + .15 * np.mean(np.sqrt(1 + (np.concatenate(clicks(q)) * wt / 3) ** 2) - 1) + .004 * np.sum(q[:n] ** 2)

    free = np.r_[np.arange(CORNERS), np.arange(n, n + 3 * len(S))]; full = lambda z: np.bincount(free, z, n + 3 * len(S)); q = full(least_squares(lambda z: np.r_[np.concatenate(clicks(full(z))) / 3, z[:CORNERS] * .3], np.zeros(len(free)), loss="soft_l1").x)      # corners first: fast, and it finds the pose
    print("corners only: overlap", overlaps(q).round(3)); _, q = cma(cost, q, .3, rounds) if rounds else (0, q); p, W = split(q)
    return {k: round(float(p[k]), 4) for k in names}, {s: [round(float(w[0]), 4), round(float(w[1]), 4), round(float(np.degrees(w[2])), 2)] for s, w in zip(S, W)}, overlaps(q), np.concatenate(clicks(q))


def main():
    path, name = sys.argv[1:3]; T = json.load(open(path)); t = next(o for o in T["objects"] if o["id"] == name); d = Path(T["meshes"]) / "masks"; b = time.time(); masks = {v: cv2.imread(str(d / f"{name}.all.{v}.png"), 0) > 127 for v in t["views"]}
    t["params"], t["poses"], I, e = fit(t, load_views(Path(T["photos"]).parent.name), masks); Path(path).write_text(kit.dumps(T) + "\n"); print(f"outline overlap {I.round(3)}, clicked corners off by {np.median(e):.1f} px (median), {np.percentile(e, 90):.1f} px (90 %), {time.time() - b:.0f} s")


if __name__ == "__main__":
    main()
