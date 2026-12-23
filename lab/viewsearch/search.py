"""Find a handful of clearly different good shots in a box room, fast.

  1 spots      where can the person be, where can a tripod / shelf-standing phone be            (free space, clearance)
  2 enumerate  every (person, camera spot, lens, aspect, third, face turn) with closed-form aim  (arithmetic only, all of it)
  3 render     only candidates whose upper bound can still matter, best bound first              (tiny ID+depth buffers)
  4 refine     continuous polish of the picked shots                                             (cross-entropy steps)
  5 select     greedy, each new shot must differ clearly from the ones already picked
"""
import math, time
import numpy as np
import numba as nb
from score import *


# ---------------------------------------------------------------- 1. free space
@nb.njit(cache=True)
def clear(boxes, x, z, rad, y0, y1):
    """no box that overlaps heights [y0, y1] within rad of (x, z)"""
    for k in range(2, len(boxes)):
        b = boxes[k]
        if b[1] - b[4] > y1 or b[1] + b[4] < y0:
            continue
        dx, dz = x - b[0], z - b[2]
        lx, lz = abs(b[6] * dx - b[7] * dz) - b[3], abs(b[7] * dx + b[6] * dz) - b[5]
        lx, lz = max(lx, 0.), max(lz, 0.)
        if lx * lx + lz * lz < rad * rad:
            return False
    return True


def grid(room, step):
    pts = set()
    for (x0, z0, x1, z1) in room.rects:
        for x in np.arange(x0 + step / 2, x1, step):
            for z in np.arange(z0 + step / 2, z1, step):
                pts.add((round(float(x), 3), round(float(z), 3)))
    return sorted(pts)


def subject_spots(room, step):
    """(x, z, posture). Sitting assumes a movable chair, so it needs the same free floor."""
    return np.array([(x, z, k) for (x, z) in grid(room, step) for k in (0, 1) if clear(room.boxes, x, z, .30, .1, 1.7)], np.float64).reshape(-1, 3)


def camera_spots(room, step, heights):
    """tripod positions on free floor, plus a phone standing on desk/drawers/shelf-height furniture"""
    C = [(x, h, z) for (x, z) in grid(room, step) for h in heights if clear(room.boxes, x, z, .22, .02, h + .05)]
    for k in range(2, room.n):
        b = room.boxes[k]
        top = b[1] + b[4]
        if room.flag[k] == 0 or not .55 < top < 1.4 or min(b[3], b[5]) < .1:
            continue
        nx, nz = max(1, int(2 * b[3] / step)), max(1, int(2 * b[5] / step))
        for i in range(nx):
            for j in range(nz):
                lx, lz = ((i + .5) / nx * 2 - 1) * (b[3] - .04), ((j + .5) / nz * 2 - 1) * (b[5] - .04)
                x, z = b[0] + b[6] * lx + b[7] * lz, b[2] - b[7] * lx + b[6] * lz
                if clear(room.boxes, x, z, .06, top + .02, top + .2):
                    C.append((x, top + .12, z))
    return np.array(C, np.float64).reshape(-1, 3)


@nb.njit(cache=True)
def feasible(p, boxes, rects):
    """continuous version of the spot rules, for refinement"""
    def inside(x, z):
        for q in rects:
            if q[0] < x < q[2] and q[1] < z < q[3]:
                return True
        return False
    if not inside(p[0], p[1]) or not inside(p[3], p[5]) or not .3 < p[4] < 2.1 or abs(p[6]) > .6 or not -.1 < p[7] < .7 or abs(p[8]) > 1.2:
        return False
    if (p[0] - p[3]) ** 2 + (p[1] - p[5]) ** 2 < .36:
        return False
    if not clear(boxes, p[0], p[1], .30, .1, 1.7):
        return False
    if clear(boxes, p[3], p[5], .22, .02, p[4] + .05):
        return True
    # standing on a piece of furniture: something solid 12 cm below and nothing around the phone
    t, k = nearest(boxes, p[3], p[4], p[5], 0., -1., 0.)
    return k > 1 and t < .2 and clear(boxes, p[3], p[5], .06, p[4] - .1, p[4] + .08)


# ---------------------------------------------------------------- 2. all analytic candidates
@nb.njit(cache=True, parallel=True)
def enumerate_all(S, C, U, FA, LN, AS, boxes, lights, tans, eye, wa):
    """A[s, c, lens, aspect, u, face], -1 = infeasible. Visibility, background ray and light rays are shared by everything inside a pair."""
    ns, nc = len(S), len(C)
    A = np.full((ns, nc, len(LN), len(AS), len(U), len(FA)), F(-1), np.float32)
    for i in nb.prange(ns):
        cam, lv, p = np.empty(7, np.float32), np.empty(len(lights)), np.empty(NP)
        ey = eye[int(S[i, 2])]
        face_lights(boxes, lights, S[i, 0], ey, S[i, 1], lv)
        p[0], p[1], p[2], p[7] = S[i, 0], S[i, 1], S[i, 2], 1 / 3
        for j in range(nc):
            dx, dy, dz = S[i, 0] - C[j, 0], ey - C[j, 1], S[i, 1] - C[j, 2]
            d2 = dx * dx + dz * dz
            if d2 < .36 or dy * dy > .5 * d2:                       # closer than 60 cm, or tilted more than ~35 deg
                continue
            if visibility(boxes, S[i, 0], ey, S[i, 1], C[j, 0], C[j, 1], C[j, 2]) < .5:
                continue
            t, _ = nearest(boxes, C[j, 0], C[j, 1], C[j, 2], dx, dy, dz, 1.)
            bg = (t - 1) * math.sqrt(d2 + dy * dy)
            p[3], p[4], p[5] = C[j, 0], C[j, 1], C[j, 2]
            for l in range(len(LN)):
                p[9] = LN[l]
                for a in range(len(AS)):
                    p[10] = AS[a]
                    for u in range(len(U)):
                        p[6] = U[u]
                        for f in range(len(FA)):
                            p[8] = FA[f]
                            A[i, j, l, a, u, f], hf = analytic(p, tans, eye, wa, lights, lv, bg, cam)
                            if hf < .05 or hf > .55:
                                break
    return A


def decode(idx, shape, S, C, U, FA, LN, AS):
    s, c, l, a, u, f = np.unravel_index(idx, shape)
    P = np.empty((len(idx), NP))
    P[:, 0:3] = S[s]
    P[:, 3:6] = C[c]
    P[:, 6], P[:, 7], P[:, 8], P[:, 9], P[:, 10] = U[u], 1 / 3, FA[f], LN[l], AS[a]
    return P


# ---------------------------------------------------------------- 5. diversity, measured on the picture and not in the room
class Shots:
    """scored candidates with what is needed to tell pictures apart"""
    def __init__(self, P, o, sig):
        self.P, self.o, self.sig = P, o, sig
        self.score = o[:, 0]
        # extra coordinates: shot size (1 octave = different), screen side, posture, aspect
        self.x = np.stack([np.log2(np.maximum(o[:, 4], 1e-3)), .75 * P[:, 6], .4 * P[:, 2], .4 * P[:, 10]], 1).astype(np.float32)

    def __getitem__(self, i):
        return Shots(self.P[i], self.o[i], self.sig[i])

    @staticmethod
    def cat(L):
        return Shots(np.concatenate([a.P for a in L]), np.concatenate([a.o for a in L]), np.concatenate([a.sig for a in L]))


def dist(a, sig, x):
    """distance of every shot in a to one shot; >= 1 means clearly different. Background part: weighted Jaccard distance of the
    signatures (60 % different background is enough by itself)."""
    return _dist(a.sig, a.x, sig, x)


@nb.njit(cache=True, fastmath=FM)
def _dist(S, X, s, x):
    n, m = S.shape
    out = np.empty(n, np.float32)
    for i in range(n):
        lo, hi = F(0), F(1e-9)
        for k in range(m):
            lo += min(S[i, k], s[k]); hi += max(S[i, k], s[k])
        d = ((F(1) - lo / hi) / F(.6)) ** 2
        for k in range(X.shape[1]):
            d += (X[i, k] - x[k]) ** 2
        out[i] = math.sqrt(d)
    return out


def pick(a, k=6, tau=1., top=None):
    """greedy: best first, skip anything closer than tau to a pick (MMR with an infinite penalty inside tau). top: look only at the best `top`"""
    order = np.argsort(-a.score, kind="stable")[:top]
    b = a[order]
    free, out = b.score > 0, []
    while len(out) < k:
        j = int(np.argmax(free))
        if not free[j]:
            break
        out.append(int(order[j]))
        free &= dist(b, b.sig[j], b.x[j]) >= tau
    return out


# ---------------------------------------------------------------- 4. refine
SIG = np.array([.12, .12, 0, .12, .10, .12, .05, .04, .12, 0, 0])


def refine(room, ctx, best, npx, rounds=10, lam=48, tau=1., seed=0, bag=None):
    """cross-entropy polish of all shots at once (best: Shots). tau > 0: a shot may only move to a picture that stays different from
    the others. tau = 0: independent polish. bag: a list that collects everything scored on the way."""
    rng = np.random.default_rng(seed)
    K = len(best.P)
    mean, sig, n = best.P.copy(), np.tile(SIG, (K, 1)), 0
    for _ in range(rounds):
        X = (mean[:, None] + sig[:, None] * rng.standard_normal((K, lam, NP))).reshape(-1, NP)
        own = np.repeat(np.arange(K), lam)
        ok = feasible_many(X, room.boxes, room.rects)
        X, own = X[ok], own[ok]
        if len(X) == 0:
            sig *= .7; continue
        a = ctx.score(X, npx); n += len(X)
        if bag is not None: bag.append(a[a.score > 0])
        for i in range(K):
            m = np.flatnonzero(own == i)
            s = a.score[m].copy()
            for q in range(K if tau > 0 else 0):
                if q != i: s[dist(a[m], best.sig[q], best.x[q]) < tau] = -1
            e = np.argsort(-s)[:8]
            e = e[s[e] > 0]
            if len(e) == 0:
                sig[i] *= .7; continue
            if s[e[0]] > best.score[i]:
                j = m[e[0]]
                best.P[i], best.o[i], best.sig[i], best.x[i] = a.P[j], a.o[j], a.sig[j], a.x[j]
            E = np.vstack([a.P[m[e]], best.P[i]])
            mean[i] = E.mean(0)
            sig[i] = np.maximum(E.std(0), .15 * SIG) * .9
    return best, n


@nb.njit(cache=True)
def feasible_many(X, boxes, rects):
    return np.array([feasible(X[i], boxes, rects) for i in range(len(X))])


# (seeds, how different they must be, rounds, samples per round): many seeds briefly, the survivors longer
QUICK = ((64, .4, 4, 24), (32, .5, 4, 24)), (6, 32)
PLAN = ((512, .35, 5, 24), (256, .4, 5, 24), (64, .5, 8, 32)), (10, 48)
SLOW = ((1024, .3, 5, 32), (512, .4, 5, 32), (128, .5, 10, 48)), (15, 64)


def polish(room, ctx, a, npx=96, plan=PLAN, k=6, tau=1., seed=0, robust=False):
    """funnel of independent polishes, everything scored on the way stays in the pool; then the k picks, kept apart while they settle"""
    n, bag = 0, [a]
    for i, (seeds, t, rounds, lam) in enumerate(plan[0]):
        n += refine(room, ctx, a[pick(a, seeds, t, top=30000)], npx, rounds, lam, 0., seed * 10 + i, bag)[1]
        a = Shots.cat(bag); bag = [a]
    if robust:
        return forgiving(ctx, a, k, tau, npx), n
    r, m = refine(room, ctx, a[pick(a, k, tau)], npx, *plan[1], tau, seed * 10 + 9)
    return r[np.argsort(-r.score)], n + m


JIT = np.array([.06, .06, 0, .04, .03, .04, .05, .05, .12, 0, 0])      # how loosely a person follows the instructions (1 sigma, units of the candidate)


def sloppy(ctx, P, m=48, npx=96, seed=0):
    """score of each shot when person and phone end up slightly off: mean and 10th percentile (same errors for every shot)"""
    d = JIT * np.random.default_rng(seed).standard_normal((1, m, NP))
    s = np.maximum(ctx.score((P[:, None] + d).reshape(-1, NP), npx).score, 0).reshape(len(P), m)
    return s.mean(1), np.percentile(s, 10, axis=1)


def forgiving(ctx, a, k=6, tau=1., npx=96, n=400):
    """re-rank the best n loosely different shots by their mean score under placement errors, then pick. a.score becomes that mean."""
    c = a[pick(a, n, .3, top=30000)]
    c.score = c.o[:, 0] = sloppy(ctx, c.P, npx=npx)[0].astype(np.float32)
    return c[pick(c, k, tau)]


class Ctx:
    def __init__(self, room):
        self.room = room
        self.a = (room.boxes, room.interest, room.flag, room.lights, TANS, EYE, WA_T, WR_T)
        self.renders = 0

    def score(self, P, npx=96):
        self.renders += len(P)
        P = np.ascontiguousarray(P, np.float64)
        return Shots(P, *evaluate(P, *self.a, npx, True))


GRID = dict(step_s=.40, step_c=.30, heights=(.6, .9, 1.2, 1.5, 1.8), U=(-1 / 3, 0., 1 / 3), FA=(-.4, 0., .4))
DENSE = dict(step_s=.25, step_c=.20, heights=(.5, .7, .9, 1.1, 1.3, 1.5, 1.7, 1.9), U=(-.4, -1 / 3, -.2, 0., .2, 1 / 3, .4), FA=(-.6, -.4, -.2, 0., .2, .4, .6))


def candidates(room, g, lenses=(0, 1, 2, 3), aspects=(0, 1)):
    S, C = subject_spots(room, g["step_s"]), camera_spots(room, g["step_c"], g["heights"])
    return S, C, np.array(g["U"], float), np.array(g["FA"], float), np.array(lenses, float), np.array(aspects, float)


def search(room, k=6, budget=100000, npx=96, g=GRID, tau=1., aspects=(0, 1), do_refine=True, batch=4096, plan=PLAN, robust=False):
    """Render grid candidates in order of their upper bound until the k picks are proven to be the grid's picks, or `budget` renders are spent
    (budget=None: always until proven). Then polish."""
    t0 = time.perf_counter()
    ctx, T = Ctx(room), {}
    X = candidates(room, g, aspects=aspects)
    A = enumerate_all(*X, room.boxes, room.lights, TANS, EYE, WA_T)
    flat = A.ravel()
    T["enumerate"] = time.perf_counter() - t0
    nf = int((flat > 0).sum())
    info = dict(subjects=len(X[0]), cameras=len(X[1]), grid=int(flat.size), feasible=nf)
    m = nf if budget is None else min(nf, budget)
    if m == 0:
        return dict(shots=None, info=info, T=T)
    n1 = min(m + 1, flat.size)                               # one more than we may render: it carries the bound of all the rest
    idx = np.argpartition(-flat, n1 - 1)[:n1] if n1 < flat.size else np.arange(flat.size)
    idx = idx[np.argsort(-flat[idx])]
    done, cert, parts, b = 0, False, [], batch
    while done < m and not cert:
        parts.append(ctx.score(decode(idx[done:min(m, done + b)], A.shape, *X), npx))
        done += len(parts[-1].P)
        b = max(b, done // 3)
        a = Shots.cat(parts)
        picks = pick(a, k, tau)
        rest = flat[idx[done]] + WR if done < nf else 0.
        cert = len(picks) == k and a.score[picks[-1]] >= rest
    T["render"] = time.perf_counter() - t0
    info.update(rendered=done, certified=bool(cert or done == nf))
    R = dict(shots=a[picks], grid_score=a.score[picks].copy(), info=info, T=T)
    if do_refine:                                             # robust: return the shots that forgive sloppy placement; .score is then the mean under it
        # the best grid point is often not in the best basin, hence many seeds
        R["shots"], n = polish(room, ctx, a, npx, plan, k, tau, robust=robust)
        info["refine_renders"] = n
    T["total"] = time.perf_counter() - t0
    info["renders"] = ctx.renders
    return R
