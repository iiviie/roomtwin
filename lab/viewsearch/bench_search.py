"""(2) the pipeline against dense brute force and other searchers, over several random rooms.
    python bench_search.py [--rooms 0 1 2] [--threads 6] [--out results/search.json]"""
import argparse, json, os, time
import numpy as np, numba as nb
from rooms import make_room
from search import *

DENSE = dict(step_s=.25, step_c=.20, heights=(.5, .7, .9, 1.1, 1.3, 1.5, 1.7, 1.9), U=(-1 / 3, -1 / 6, 0., 1 / 6, 1 / 3), FA=(-.5, -.25, 0., .25, .5))


def cells(a):
    """fine cell of every shot, much finer than what counts as a different picture"""
    P = a.P
    az = np.arctan2(P[:, 3] - P[:, 0], P[:, 5] - P[:, 1])
    c = np.round(az / .17).astype(np.int64) + 40
    for v, m in ((np.round(a.x[:, 0] / .3) + 20, 40), (np.round(P[:, 6] * 6) + 5, 11), (P[:, 10], 2), (P[:, 2], 2)):
        c = c * m + v.astype(np.int64)
    return c


def elites(a):
    """best shot per cell"""
    o = np.argsort(-a.score, kind="stable")
    _, i = np.unique(cells(a)[o], return_index=True)
    i = o[i]
    return a[i[a.score[i] > 0]]


def brute(room, g=DENSE, npx=96, chunk=100000):
    """render everything feasible on a grid"""
    t = time.perf_counter()
    ctx = Ctx(room)
    S, C, U, FA, LN, AS = candidates(room, g)
    keep, n, hist = [], 0, np.zeros(1000, np.int64)
    ta = 0.
    for i in range(len(S)):
        t1 = time.perf_counter()
        A = enumerate_all(S[i:i + 1], C, U, FA, LN, AS, room.boxes, room.lights, TANS, EYE, WA_T)
        idx = np.flatnonzero(A.ravel() > 0)
        ta += time.perf_counter() - t1
        for k in range(0, len(idx), chunk):
            a = ctx.score(decode(idx[k:k + chunk], A.shape, S[i:i + 1], C, U, FA, LN, AS), npx)
            hist += np.histogram(a.score, 1000, (0, 1))[0]
            keep.append(elites(a))
        n += len(idx)
    a = Shots.cat(keep)
    p = pick(a)
    dt = time.perf_counter() - t
    best = a[p]
    # reference = polish the brute-force survivors with a budget no interactive tool would spend
    r, nr = polish(room, ctx, a, npx, REF)
    return dict(grid=int(len(S) * len(C) * len(U) * len(FA) * len(LN) * len(AS)), feasible=n, sec=dt, us_per_view=dt / n * 1e6,
                scores=best.score.tolist(), polish_renders=nr, refined=np.sort(r.score)[::-1].tolist(), hist=hist.tolist()), a


def naive_random(room, n, rng, ctx):
    """n random (person, posture, facing, camera position, pan, tilt, lens, aspect): no closed form, no aim. A view without the face is a wasted render."""
    S = subject_spots(room, .1)
    sp = S[rng.integers(0, len(S), n)]
    q = room.rects[rng.integers(0, len(room.rects), n)]
    C = np.stack([rng.uniform(q[:, 0], q[:, 2]), rng.uniform(.3, 2.1, n), rng.uniform(q[:, 1], q[:, 3])], 1)
    yaw, pitch = rng.uniform(-np.pi, np.pi, n), rng.uniform(-.6, .6, n)
    ln, asp = rng.integers(0, 4, n), rng.integers(0, 2, n)
    tu, tv = TANS[ln, asp].T
    d = np.stack([sp[:, 0], EYE[sp[:, 2].astype(int)], sp[:, 1]], 1) - C
    cy, sy, cp, spp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    z = d[:, 0] * sy * cp + d[:, 1] * spp + d[:, 2] * cy * cp
    u = (-cy * d[:, 0] + sy * d[:, 2]) / z / tu
    v = (-sy * spp * d[:, 0] + cp * d[:, 1] - cy * spp * d[:, 2]) / z / tv
    P = np.stack([sp[:, 0], sp[:, 1], sp[:, 2], C[:, 0], C[:, 1], C[:, 2], u, v, rng.uniform(-np.pi, np.pi, n), ln, asp], 1)
    m = (z > .3) & (np.abs(u) < .9) & (np.abs(v) < .9)
    Q = P[m]
    ok = np.array([clear(room.boxes, p[3], p[5], .22, .02, p[4] + .05) for p in Q], bool)
    return ctx.score(Q[ok]), float(m.mean())


def random_closed(room, n, rng):
    """feasible continuous random candidates with closed-form aim"""
    out, k = [], 0
    S = subject_spots(room, .1)
    while k < n:
        m = 4 * n
        sp = S[rng.integers(0, len(S), m)]
        q = room.rects[rng.integers(0, len(room.rects), m)]
        P = np.stack([sp[:, 0], sp[:, 1], sp[:, 2], rng.uniform(q[:, 0], q[:, 2]), rng.uniform(.4, 2., m), rng.uniform(q[:, 1], q[:, 3]),
                      rng.uniform(-.45, .45, m), rng.uniform(.2, .45, m), rng.uniform(-.7, .7, m), rng.integers(0, 4, m), rng.integers(0, 2, m)], 1)
        P = P[feasible_many(P, room.boxes, room.rects)]
        out.append(P); k += len(P)
    return np.concatenate(out)[:n]


LO = np.array([0, 0, 0, 0, .3, 0, -.6, -.1, -1.2, 0, 0.]); HI = np.array([1, 1, 2, 1, 2.1, 1, .6, .7, 1.2, 4, 2.])


def run_cma(room, n, rng, ctx):
    """multi-start CMA-ES in the closed-form space, lens / aspect / posture as rounded continuous variables"""
    import cma
    lo, hi = LO.copy(), HI.copy()
    hi[[0, 3]], hi[[1, 5]] = room.rects[:, 2].max(), room.rects[:, 3].max()
    seen_, used = [], 0
    while used < n:
        x0 = random_closed(room, 1, rng)[0]
        x0 = (x0 - lo) / (hi - lo); x0[[2, 9, 10]] = rng.uniform(.1, .9, 3)
        es = cma.CMAEvolutionStrategy(x0, .2, dict(popsize=32, bounds=[0, 1], verbose=-9, seed=int(rng.integers(1, 2 ** 31)), maxiter=60))
        while not es.stop() and used < n:
            X = es.ask()
            Y = lo + np.array(X) * (hi - lo)
            Y[:, [2, 9, 10]] = np.floor(np.minimum(Y[:, [2, 9, 10]], hi[[2, 9, 10]] - 1e-6))
            ok = feasible_many(Y, room.boxes, room.rects)
            f = np.full(len(Y), 1.)
            if ok.any():
                a = ctx.score(Y[ok]); f[ok] = -np.maximum(a.score, -.2); seen_.append(a[a.score > 0])
            used += len(Y)
            es.tell(X, f)
    return Shots.cat(seen_)


def run_mapelites(room, n, rng, ctx, batch=1024):
    """MAP-Elites: archive = best shot per cell, mutate random elites"""
    a = elites(ctx.score(random_closed(room, min(4096, n // 4), rng)))
    used = min(4096, n // 4)
    while used < n:
        P = a.P[rng.integers(0, len(a.P), batch)] + SIG * rng.standard_normal((batch, NP))
        flip = rng.random(batch) < .1; P[flip, 9] = rng.integers(0, 4, flip.sum())
        used += batch
        P = P[feasible_many(P, room.boxes, room.rects)]
        if len(P): a = elites(Shots.cat([a, ctx.score(P)]))
    return a


def summarise(room, a, ctx, refined=False):
    if not refined:
        b = a[pick(a)]
    if refined:
        b, _ = polish(room, ctx, a)
    return np.sort(b.score)[::-1]


REF = ((1024, .3, 8, 48), (512, .4, 8, 48), (128, .5, 12, 48)), (15, 96)
VARIANTS = (("ours_quick", 3000, QUICK), ("ours", 100000, PLAN), ("ours_slow", None, SLOW))     # name, renders on the grid, polishing plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rooms", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5]); ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default="results/search.json"); ap.add_argument("--no-brute", action="store_true")
    a = ap.parse_args()
    nb.set_num_threads(a.threads)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    search(make_room(99)); search(make_room(99), robust=True)                       # compile
    f = lambda s: np.round(np.asarray(s, float), 4).tolist()
    for s in a.rooms:
        room, row = make_room(s), res.get(str(s), {})
        row.update(n_boxes=room.n, area=float(sum((q[2] - q[0]) * (q[3] - q[1]) for q in room.rects)), load=os.getloadavg()[0], threads=a.threads)
        for name, b, k in VARIANTS:
            ts = []
            for _ in range(3):
                r = search(room, budget=b, plan=k); ts.append(r["T"]["total"])
            row[name] = dict(info=r["info"], sec=float(np.median(ts)), T=r["T"], grid=f(r["grid_score"]), scores=f(r["shots"].score))
        r = search(room, budget=None)
        row["exact"] = dict(info=r["info"], sec=r["T"]["total"], grid=f(r["grid_score"]), scores=f(r["shots"].score))
        ts = []
        for _ in range(3):
            r = search(room, robust=True); ts.append(r["T"]["total"])
        ctx = Ctx(room); plain = search(room)["shots"]
        row["forgiving"] = dict(info=r["info"], sec=float(np.median(ts)), grid=f(r["grid_score"]), scores=f(np.sort(ctx.score(r["shots"].P).score)[::-1]),
                                mean=float(sloppy(ctx, r["shots"].P, 256, seed=7)[0].mean()), p10=float(sloppy(ctx, r["shots"].P, 256, seed=7)[1].mean()),
                                plain_mean=float(sloppy(ctx, plain.P, 256, seed=7)[0].mean()), plain_p10=float(sloppy(ctx, plain.P, 256, seed=7)[1].mean()))
        n = row["ours"]["info"]["rendered"] + row["ours"]["info"]["refine_renders"]
        reps = {k: [] for k in ("naive_random", "random", "random_refined", "cma", "mapelites")}
        for rep in range(3):
            rng = np.random.default_rng(100 + rep); ctx = Ctx(room)
            t = time.perf_counter(); x, hit = naive_random(room, n, rng, ctx); reps["naive_random"].append((summarise(room, x, ctx), time.perf_counter() - t)); row["naive_face_in_frame"] = hit
            t = time.perf_counter(); x = ctx.score(random_closed(room, n, rng)); reps["random"].append((summarise(room, x, ctx), time.perf_counter() - t))
            t = time.perf_counter(); x = ctx.score(random_closed(room, row["ours"]["info"]["rendered"], rng)); x = x[x.score > 0]; reps["random_refined"].append((summarise(room, x, ctx, True), time.perf_counter() - t))
            t = time.perf_counter(); x = run_cma(room, n, rng, ctx); reps["cma"].append((summarise(room, x, ctx), time.perf_counter() - t))
            t = time.perf_counter(); x = run_mapelites(room, n, rng, ctx); reps["mapelites"].append((summarise(room, x, ctx), time.perf_counter() - t))
        for k, v in reps.items():
            m = [np.pad(q[0], (0, 6 - len(q[0]))) for q in v]
            row[k] = dict(scores=f(np.mean(m, 0)), sec=float(np.median([q[1] for q in v])), renders=n)
        if not a.no_brute:
            row["brute"], _ = brute(room)
            row["brute"]["scores"], row["brute"]["refined"] = f(row["brute"]["scores"]), f(row["brute"]["refined"])
        res[str(s)] = row
        json.dump(res, open(a.out, "w"))
        B = row.get("brute")
        print(f"\nroom {s}: {room.n} boxes, {row['area']:.1f} m2, load {row['load']:.0f}")
        if B: print(f"  brute    {B['feasible'] / 1e6:.1f} M renders {B['sec']:.0f} s ({B['us_per_view']:.1f} us each)  best {B['scores'][0]:.4f} mean6 {np.mean(B['scores']):.4f} | refined {B['refined'][0]:.4f} {np.mean(B['refined']):.4f}")
        for k in ("ours_quick", "ours", "ours_slow", "forgiving", "exact", "random_refined", "random", "mapelites", "cma", "naive_random"):
            q = row[k]
            print(f"  {k:14s} {q['sec']:6.2f} s  best {q['scores'][0]:.4f} mean6 {np.mean(q['scores']):.4f}" + (f"  grid-only {q['grid'][0]:.4f} {np.mean(q['grid']):.4f}  rendered {q['info']['rendered']}" if "grid" in q else ""), flush=True)


if __name__ == "__main__":
    main()
