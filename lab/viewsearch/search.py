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


# ---------------------------------------------------------------- 5. diversity
def describe(P, hf):
    """Coordinates in which distance >= 1 means 'clearly a different shot'. az = direction the camera looks at the person from."""
    az = np.arctan2(P[:, 3] - P[:, 0], P[:, 5] - P[:, 1])
    return np.stack([P[:, 0] / .9, P[:, 1] / .9, np.sin(az) / .6, np.cos(az) / .6, np.log2(np.maximum(hf, 1e-3)) / 1.2,
                     P[:, 4] / .7, .5 * P[:, 2], .6 * P[:, 10]], 1)


def pick(score, D, k=6, tau=1., order=None):
    """greedy: best first, skip anything closer than tau to a pick. Same as MMR with an infinite penalty inside tau."""
    order = np.argsort(-score) if order is None else order
    free = np.ones(len(order), bool)
    sc, De, out = score[order], D[order], []
    while len(out) < k:
        j = int(np.argmax(free))
        if not free[j] or sc[j] <= 0:
            break
        out.append(int(order[j]))
        free &= ((De - De[j]) ** 2).sum(1) >= tau * tau
    return out


# ---------------------------------------------------------------- 4. refine
SIG = np.array([.12, .12, 0, .12, .10, .12, .05, .04, .12, 0, 0])


def refine(room, ctx, P0, npx, rounds=10, lam=48, tau=1., seed=0, keep_apart=True):
    """cross-entropy polish of all picks at once; each pick must stay clearly different from the better ones"""
    rng = np.random.default_rng(seed)
    mean, sig = P0.copy(), np.tile(SIG, (len(P0), 1))
    best = P0.copy()
    bs = ctx.score(P0, npx)
    bscore, bhf = bs[:, 0].copy(), bs[:, 4].copy()
    n = 0
    for _ in range(rounds):
        X = (mean[:, None] + sig[:, None] * rng.standard_normal((len(P0), lam, NP))).reshape(-1, NP)
        ok = np.array([feasible(x, room.boxes, room.rects) for x in X])
        s = np.full(len(X), -1.); hf = np.zeros(len(X))
        if ok.any():
            o = ctx.score(X[ok], npx); n += int(ok.sum())
            s[ok], hf[ok] = o[:, 0], o[:, 4]
        D = describe(X, hf)
        for i in range(len(P0)):
            sl = slice(i * lam, (i + 1) * lam)
            si = s[sl].copy()
            if keep_apart:
                B = describe(best, bhf)
                for q in range(len(P0)):
                    if q != i: si[((D[sl] - B[q]) ** 2).sum(1) < tau * tau] = -1
            e = np.argsort(-si)[:8]
            e = e[si[e] > 0]
            if len(e) == 0:
                sig[i] *= .7; continue
            if si[e[0]] > bscore[i]:
                bscore[i], bhf[i], best[i] = si[e[0]], hf[sl][e[0]], X[sl][e[0]]
            E = np.vstack([X[sl][e], best[i]])
            mean[i] = E.mean(0)
            sig[i] = np.maximum(E.std(0), .15 * SIG) * .9
    return best, bscore, n


class Ctx:
    def __init__(self, room):
        self.room = room
        self.a = (room.boxes, room.interest, room.flag, room.lights, TANS, EYE, WA_T, WR_T)
        self.renders = 0

    def score(self, P, npx=96):
        self.renders += len(P)
        return evaluate(np.ascontiguousarray(P, np.float64), *self.a, npx, True)


GRID = dict(step_s=.40, step_c=.30, heights=(.6, .9, 1.2, 1.5, 1.8), U=(-1 / 3, 0., 1 / 3), FA=(-.4, 0., .4))
DENSE = dict(step_s=.25, step_c=.20, heights=(.5, .7, .9, 1.1, 1.3, 1.5, 1.7, 1.9), U=(-.4, -1 / 3, -.2, 0., .2, 1 / 3, .4), FA=(-.6, -.4, -.2, 0., .2, .4, .6))


def candidates(room, g, lenses=(0, 1, 2, 3), aspects=(0, 1)):
    S, C = subject_spots(room, g["step_s"]), camera_spots(room, g["step_c"], g["heights"])
    return S, C, np.array(g["U"], float), np.array(g["FA"], float), np.array(lenses, float), np.array(aspects, float)


def search(room, k=6, mode="budget", budget=20000, npx=96, g=GRID, tau=1., aspects=(0, 1), do_refine=True, batch=4096, stage=True):
    """mode 'exact': render in order of the bound until the picks are proven to be the grid's picks; 'budget': stop after `budget` renders."""
    t0 = time.perf_counter()
    ctx, T = Ctx(room), {}
    X = candidates(room, g, aspects=aspects)
    T["spots"] = time.perf_counter() - t0
    A = enumerate_all(*X, room.boxes, room.lights, TANS, EYE, WA_T)
    flat = A.ravel()
    T["enumerate"] = time.perf_counter() - t0
    info = dict(subjects=len(X[0]), cameras=len(X[1]), grid=int(flat.size), feasible=int((flat > 0).sum()))
    m = min(info["feasible"], budget if mode == "budget" else info["feasible"])
    if m == 0:
        return dict(P=np.empty((0, NP)), score=np.empty(0), info=info, T=T)
    if m < flat.size:
        idx = np.argpartition(-flat, m - 1)[:m]
        idx = idx[np.argsort(-flat[idx])]
    else:
        idx = np.argsort(-flat)
    P, S_, HF = np.empty((0, NP)), np.empty(0), np.empty(0)
    done, picks, cert = 0, [], False
    b = batch if mode == "exact" else m
    Ps, Ss, Hs = [], [], []
    while done < m and not cert:
        q = decode(idx[done:done + b], A.shape, *X)
        o = ctx.score(q, npx)
        Ps.append(q); Ss.append(o[:, 0]); Hs.append(o[:, 4])
        done += len(q)
        b = max(b, done // 4)
        P, S_, HF = np.concatenate(Ps), np.concatenate(Ss), np.concatenate(Hs)
        picks = pick(S_, describe(P, HF), k, tau)
        nxt = flat[idx[done]] + WR if done < m else (flat[idx[-1]] + WR if m < info["feasible"] else 0.)   # best bound among the unrendered
        cert = len(picks) == k and S_[picks[-1]] >= nxt
    T["render"] = time.perf_counter() - t0
    info.update(rendered=done, certified=bool(cert))
    R = dict(P=P[picks], score=S_[picks], grid_score=S_[picks].copy(), info=info, T=T)
    if do_refine:
        R["P"], R["score"], n = refine(room, ctx, P[picks], npx, tau=tau)
        o = np.argsort(-R["score"]); R["P"], R["score"] = R["P"][o], R["score"][o]
        info["refine_renders"] = n
    T["total"] = time.perf_counter() - t0
    info["renders"] = ctx.renders
    return R
