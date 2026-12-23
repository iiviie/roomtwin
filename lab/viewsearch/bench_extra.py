"""Side experiments.  python bench_extra.py [resolution|weights|anchors|scaling|stages|gp|tau ...] -> results/extra.json"""
import json, os, sys, time
import numpy as np, numba as nb
from rooms import make_room, Room
import score as sc
from search import *
from render import batch, GLAtlas
from framing import two_anchor_spots
from bench_search import random_closed


def med(f, k=5):
    ts = []
    for _ in range(k):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def rank(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r


def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def top_analytic(room, m, weights=None):
    X = candidates(room, GRID)
    A = enumerate_all(*X, room.boxes, room.lights, TANS, EYE, WA_T).ravel()
    i = np.argsort(-A)[:m]
    return decode(i[A[i] > 0], tuple(len(x) for x in (X[0], X[1], X[4], X[5], X[2], X[3])), *X)


def resolution():
    """how small may the picture be? reference = 640 px long side"""
    out = {}
    for s in range(4):
        room = make_room(s); ctx = Ctx(room)
        P = top_analytic(room, 4000)
        ref = ctx.score(P, 640)
        for n in (32, 48, 64, 96, 128, 160, 256):
            a = ctx.score(P, n)
            t = med(lambda: ctx.score(P, n), 3) / len(P)
            p = pick(a)
            full = pick(ref)
            out.setdefault(n, []).append(dict(spearman=spearman(a.score, ref.score), mae=float(np.abs(a.score - ref.score).mean()), p95=float(np.percentile(np.abs(a.score - ref.score), 95)),
                                              regret_best=float(ref.score[full[0]] - ref.score[p[0]]), regret_mean6=float(ref.score[full].mean() - ref.score[p].mean()), us=t * 1e6))
    for n, v in out.items():
        print(n, {k: round(float(np.mean([q[k] for q in v])), 5) for k in v[0]})
    return out


def weights():
    """does it still work when the rendered terms matter more, or the weights are something else entirely?"""
    out, rng = [], np.random.default_rng(0)
    wa0, wr0 = sc.WA_T.copy(), sc.WR_T.copy()
    import search as se
    for share in (.42, .6, .75, .9):
        for rep in range(4):
            a = wa0 * rng.uniform(.3, 2., len(wa0)); a *= (1 - share) / a.sum()
            r = wr0 * rng.uniform(.3, 2., len(wr0)); r *= share / r.sum()
            se.WA_T, se.WR_T, se.WR = a, r, share
            room = make_room(rep)
            ex = search(room, mode="exact", do_refine=False)
            row = dict(share=share, room=rep, feasible=ex["info"]["feasible"], exact_rendered=ex["info"]["rendered"], exact_sec=ex["T"]["render"], exact=ex["grid_score"].tolist())
            for b in (1000, 5000, 20000, 50000, 100000):
                g = search(room, budget=b, do_refine=False)
                row[f"b{b}"] = dict(sec=g["T"]["total"], regret_best=float(ex["grid_score"][0] - g["grid_score"][0]), regret_mean6=float(ex["grid_score"].mean() - g["grid_score"].mean()), n=len(g["grid_score"]))
            out.append(row)
    se.WA_T, se.WR_T, se.WR = wa0, wr0, float(wr0.sum())
    for share in (.42, .6, .75, .9):
        q = [o for o in out if o["share"] == share]
        print(f"rendered share {share}: exact renders {np.mean([o['exact_rendered'] / o['feasible'] for o in q]):.2f} of grid, {np.mean([o['exact_sec'] for o in q]):.2f} s;",
              {b: (round(max(o[b]['regret_best'] for o in q), 4), round(float(np.mean([o[b]['regret_mean6'] for o in q])), 4), round(max(o[b]['regret_mean6'] for o in q), 4)) for b in ("b1000", "b5000", "b20000", "b50000", "b100000")}, "(max best, mean mean6, max mean6)")
    return out


def anchor_seeds(room, step_s=.4, heads=((.13, .18, .25), (.10, .14, .20))):
    """Camera spots solved, not searched: person on one third, an interesting object on the opposite side, at a wanted head size."""
    S, out = subject_spots(room, step_s), []
    O = [k for k in range(2, room.n) if room.flag[k] > 0 and room.interest[k] >= .4]
    for (x, z, post) in S:
        for k in O:
            for ln in range(4):
                for asp in (0, 1):
                    tu, tv = TANS[ln, asp]
                    for us, uo in ((-1 / 3, .4), (1 / 3, -.4)) if asp == 0 else ((-.12, .55), (.12, -.55)):
                        for hf in heads[asp]:
                            D = 2 * HEAD_R / (2 * tv * hf) * np.hypot(1, us * tu)
                            for C in two_anchor_spots((x, z), (room.boxes[k, 0], room.boxes[k, 2]), D, us, uo, tu):
                                for dy in (-.05, .1):
                                    out.append([x, z, post, C[0], EYE[int(post)] + dy, C[1], us, 1 / 3, -.4 * np.sign(us), ln, asp])
    P = np.array(out)
    return P[feasible_many(P, room.boxes, room.rects)], len(P)


def anchors():
    out = []
    for s in range(6):
        room, ctx = make_room(s), Ctx(make_room(s))
        P, raw = anchor_seeds(room)
        a = ctx.score(P); a = a[a.score > 0]
        rng = np.random.default_rng(0)
        b = ctx.score(random_closed(room, len(P), rng))
        b = b[b.score > 0]
        g = ctx.score(top_analytic(room, 20000))
        g1 = ctx.score(top_analytic(room, len(P)))
        f = lambda x: (float(x.score[pick(x)][0]), float(x.score[pick(x)].mean()))
        both = Shots.cat([g, a])
        row = dict(room=s, solved=raw, feasible=len(P), seeds=f(a), random_same_n=f(b), grid20k=f(g), grid_same_n=f(g1), both=f(both), seeds_in_picks=int(sum(i >= len(g.P) for i in pick(both))), median_seed=float(np.median(a.score)), median_random=float(np.median(b.score)))
        rr, _ = refine(room, ctx, both[pick(both)], 96); gr, _ = refine(room, ctx, g[pick(g)], 96); ar, _ = refine(room, ctx, a[pick(a)], 96)
        row.update(both_ref=float(rr.score.mean()), grid_ref=float(gr.score.mean()), seeds_ref=float(ar.score.mean()))
        print({k: (np.round(v, 4).tolist() if not isinstance(v, int) else v) for k, v in row.items()}); out.append(row)
    return out


def scaling():
    """render + score cost against the number of boxes; 1 and 6 threads"""
    out = []
    base = make_room(0)
    P = top_analytic(base, 4000)
    rng = np.random.default_rng(0)
    for n in (25, 50, 100, 200):
        extra = n - base.n
        b = np.concatenate([base.boxes] + [np.stack([rng.uniform(0, 4, extra), rng.uniform(0, 2.3, extra), rng.uniform(0, 3.3, extra), *rng.uniform(.02, .12, (3, extra)), np.ones(extra), np.zeros(extra)], 1).astype(np.float32)] if extra > 0 else [base.boxes])
        room = Room(b, base.names + ["x"] * extra, np.r_[base.interest, np.full(extra, .2)], np.r_[base.flag, np.ones(extra, int)], base.lights, base.rects, base.H, 0)
        ctx = Ctx(room)
        row = dict(n=n)
        for th in (1, 6):
            nb.set_num_threads(th)
            ctx.score(P[:64])
            row[f"us_thr{th}"] = med(lambda: ctx.score(P)) / len(P) * 1e6
        nb.set_num_threads(6)
        out.append(row); print(row)
    return out


def stages():
    """where the time goes, single thread, per item"""
    room = make_room(0); ctx = Ctx(room)
    P = top_analytic(room, 4000); a = ctx.score(P)
    cams = np.concatenate([P[:, 3:6], a.o[:, 13:15], TANS[P[:, 9].astype(int), P[:, 10].astype(int)]], 1).astype(np.float32)

    @nb.njit
    def vis(P):
        s = 0.
        for i in range(len(P)): s += visibility(room_b, P[i, 0], 1.6, P[i, 1], P[i, 3], P[i, 4], P[i, 5])
        return s

    room_b = room.boxes

    @nb.njit
    def ana(P, lv, tans, eye, wa, lights):
        s, cam = 0., np.empty(7, np.float32)
        for i in range(len(P)): s += analytic(P[i], tans, eye, wa, lights, lv, 1.3, cam)[0]
        return s
    lv = np.ones(len(room.lights))
    vis(P[:2]); ana(P[:2], lv, TANS, EYE, WA_T, room.lights)
    nb.set_num_threads(1)
    batch(room.boxes, cams[:64], 96, 54, 2)
    land = P[:, 10] == 0
    r = dict(visibility_9rays_us=med(lambda: vis(P)) / len(P) * 1e6, analytic_ns=med(lambda: ana(P, lv, TANS, EYE, WA_T, room.lights)) / len(P) * 1e9,
             raster_96x54_us=med(lambda: batch(room.boxes, cams[land], 96, 54, 2)) / land.sum() * 1e6, raster_plus_score_us=med(lambda: ctx.score(P)) / len(P) * 1e6,
             objects_in_view_median=float(np.median((a.sig > 0).sum(1))))
    X = candidates(room, GRID)
    r["enumerate_1thread_s"] = med(lambda: enumerate_all(*X, room.boxes, room.lights, TANS, EYE, WA_T))
    nb.set_num_threads(6)
    r["enumerate_6thread_s"] = med(lambda: enumerate_all(*X, room.boxes, room.lights, TANS, EYE, WA_T))
    r["raster_plus_score_6thr_us"] = med(lambda: ctx.score(P)) / len(P) * 1e6
    print(r); return r


def gp():
    """what one Bayesian-optimisation step costs next to simply rendering"""
    out = []
    rng = np.random.default_rng(0)
    for n in (100, 300, 1000, 2000):
        X, y, Z = rng.random((n, 9)), rng.random(n), rng.random((5000, 9))
        def step():
            K = np.exp(-.5 * ((X[:, None] - X[None]) ** 2).sum(-1) / .09) + 1e-4 * np.eye(n)
            L = np.linalg.cholesky(K); al = np.linalg.solve(L.T, np.linalg.solve(L, y))
            k = np.exp(-.5 * ((X * X).sum(1)[:, None] + (Z * Z).sum(1) - 2 * X @ Z.T) / .09)
            m = k.T @ al; v = np.linalg.solve(L, k); return m + np.sqrt(np.maximum(1 - (v * v).sum(0), 0))
        out.append(dict(n=n, ms_per_step=med(step, 3) * 1e3)); print(out[-1])
    return out


def tau():
    """price of asking for more variety"""
    out = []
    for t in (0., .5, .8, 1., 1.25, 1.5):
        r = [search(make_room(s), tau=t) for s in range(6)]
        mean = np.mean([np.pad(x["shots"].score, (0, 6 - len(x["shots"].score))).mean() for x in r])
        mind, ov = [], []
        for x in r:
            a = x["shots"]
            D = np.array([dist(a, a.sig[i], a.x[i]) for i in range(len(a.P))]); np.fill_diagonal(D, 9); mind.append(D.min())
        out.append(dict(tau=t, mean6=float(mean), min_pair=float(np.mean(mind)), n=[len(x["shots"].P) for x in r])); print(out[-1])
    return out


JIT = np.array([.06, .06, 0, .04, .03, .04, .05, .05, .12, 0, 0])      # how badly a person follows the instructions (1 sigma)


def jitter_score(ctx, P, m=48, seed=0):
    """score of each shot when person and phone end up slightly off: mean and 10th percentile"""
    rng = np.random.default_rng(seed)
    X = (P[:, None] + JIT * rng.standard_normal((len(P), m, NP))).reshape(-1, NP)
    s = np.maximum(ctx.score(X).score, 0).reshape(len(P), m)
    return s.mean(1), np.percentile(s, 10, axis=1)


def robust():
    """do the polished picks survive a sloppy tripod, and is it better to pick by the score under sloppiness?"""
    out = []
    for s in range(6):
        room = make_room(s); ctx = Ctx(room)
        P = top_analytic(room, 20000)
        a = ctx.score(P); a = a[a.score > 0]; bag = [a]
        n0 = ctx.renders
        for i, (k, t, r, l) in enumerate(PLAN[0]):
            refine(room, ctx, a[pick(a, k, t, top=30000)], 96, r, l, 0., i, bag); a = Shots.cat(bag); bag = [a]
        plain = a[pick(a)]
        t0 = time.perf_counter()
        # re-rank: the 400 best loosely different shots by their mean score under placement error
        c = a[pick(a, 400, .3, top=30000)]
        m, _ = jitter_score(ctx, c.P)
        c.o[:, 0] = m; c.score = c.o[:, 0]
        rob = c[pick(c)]
        dt = time.perf_counter() - t0
        pm, p10 = jitter_score(ctx, plain.P, 256, 7); rm, r10 = jitter_score(ctx, rob.P, 256, 7)
        row = dict(room=s, plain_nominal=float(plain.score.mean()), plain_mean=float(pm.mean()), plain_p10=float(p10.mean()), robust_nominal=float(ctx.score(rob.P).score.mean()), robust_mean=float(rm.mean()), robust_p10=float(r10.mean()), extra_sec=dt)
        print({k: round(v, 4) for k, v in row.items()}); out.append(row)
    return out


if __name__ == "__main__":
    nb.set_num_threads(6)
    f = "results/extra.json"
    res = json.load(open(f)) if os.path.exists(f) else {}
    search(make_room(99))
    for name in sys.argv[1:] or ["resolution", "weights", "anchors", "scaling", "stages", "gp", "tau", "robust"]:
        print("==", name, "load", [round(x, 1) for x in os.getloadavg()], flush=True)
        res[name] = globals()[name]()
        json.dump(res, open(f, "w"))
