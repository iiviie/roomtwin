"""find_shots: a handful of clearly different good shots of a room, in seconds. docs/research/fast-view-search.md has the why.

  1 places     where a person can be, where a phone can be                                    (spots.py)
  2 solve      for every place, direction, lens and size the camera follows by formula        (arithmetic only)
  3 look       draw the promising ones as 96 x 54 pictures, best upper limit first
  4 polish     many different starts at once, shaken a little and kept when better
  5 choose     rank by the average score under small placement errors, on 320 x 180 pictures; keep pictures that differ
  6 explain    view.score_view gives the final number and the words: the same terms as in 3 to 5
"""
import json, math, pathlib, subprocess, sys, time
import numpy as np
import numba as nb
from .. import spec
from . import _jit, framing, spots, terms, view, words
from ._jit import compiled, jit
from .fast import OUT_EXT, OUT_T, evaluate
from .scene import Scene
from .spots import NQ, QCX, QCY, QCZ, QLENS, QT, QTURN, QU, QV, QX, QZ, Limits
from .terms import ARITH, BROLL, IDEA0, NT, SHOTS
from .view import HERO, NV, NX, POSE

SMALL = 54                                         # rows of the pictures the search looks at; view.HEIGHT decides
AZ = 36                                            # directions round a person
# how far the body may turn away from the phone: someone who talks to the camera faces it; at the desk, or in a wide shot, they may be busy
TURNS = {"CU": (0.,), "MCU": (0.,), "MS": (-.7, -.35, 0., .35, .7), "WS": (-.6, -.3, 0., .3, .6)}
FIXED_TURNS = tuple(np.linspace(-1.25, 1.25, 11))  # the user says where they look: then the phone may be anywhere from in front to beside them
WISHED = .04                                       # share of the picture a wished background must fill (for a thing as noticeable as a shelf)
MAX_TURN = {"CU": .2, "MCU": .2, "MS": .2, "WS": .8, "BROLL": 1.}
ABOVE = {"wide": (-3., 2.), "normal": (2., 2.)}    # degrees the camera looks down on the eyes; a wide lens a little lower keeps walls upright
LOW = (-9., -3., 2.)                               # wide shots: feet in the picture and walls upright takes a phone at chest or belly height


@compiled(parallel=True)
def solve_all(A, G, L, stands, tans, S, C, col, allowed, sizes, U, turns, above, head_v):
    """Upper limit of the score for every place x direction x turn x lens x size x height x sideways place, camera by formula, and for every phone
    place on furniture. -> (bound, Q) of the best variant per (place, direction or furniture spot, turn, lens)"""
    ns, nl, nt, nc = len(S), len(tans), len(turns), len(C); nd = AZ + nc
    best, Q = np.zeros((ns, nd, nt, nl), np.float32), np.zeros((ns, nd, nt, nl, NQ), np.float32); tall = tans[0, 0] < tans[0, 1]
    for i in nb.prange(ns):
        q, V, raw, ext, T = np.empty(NQ), np.empty(NV), np.empty(NT), np.zeros(NX), np.empty(NT); t = int(S[i, 2]); q[QX], q[QZ], q[QT], q[QV] = S[i, 0], S[i, 1], t, head_v
        e = A.marks[G.pose[t], 1]; n = A.chair0 if G.chair[t] else len(A.boxes); hh = A.pose_h[G.pose[t]]
        for d in range(nd):
            az = 2 * math.pi * d / AZ if d < AZ else math.atan2(C[d - AZ, 0] - S[i, 0], C[d - AZ, 2] - S[i, 1])
            for k in range(nt):
                yaw = az + turns[k]
                if not spots.turn_ok(G, L, t, turns[k]) or not spots.face_ok(G, L, t, S[i, 0], S[i, 1], yaw): continue
                ex, ey, ez = S[i, 0] + math.sin(yaw) * e[2], e[1], S[i, 1] + math.cos(yaw) * e[2]
                for l in range(nl):
                    q[QLENS] = l; seen = -1
                    for m in range(len(sizes) * above.shape[1] if d < AZ else 1):
                        if d < AZ:
                            el = math.radians(above[l, m % above.shape[1]]); D = hh / (2 * tans[l, 1]) / sizes[m // above.shape[1]]
                            q[QCX], q[QCY], q[QCZ] = ex + D * math.cos(el) * math.sin(az), ey + D * math.sin(el), ez + D * math.cos(el) * math.cos(az); seen = -1
                            if spots.phone_fits(A, stands, n, q[QCX], q[QCY], q[QCZ]) != 1: continue
                        else:
                            q[QCX], q[QCY], q[QCZ] = C[d - AZ, 0], C[d - AZ, 1], C[d - AZ, 2]; dist = math.hypot(q[QCX] - ex, q[QCZ] - ez)
                            if dist < .5 or not terms.SHOT[col, 0] < hh / (2 * tans[l, 1]) / dist / (terms.TALL if tall else 1.) < terms.SHOT[col, 3]: continue
                            if n < len(A.boxes) and not spots.clear(A.boxes, n, q[QCX], q[QCZ], .05, q[QCY] - .07, q[QCY] + .07): continue
                        q[QTURN] = math.atan2(math.sin(yaw - math.atan2(q[QCX] - q[QX], q[QCZ] - q[QZ])), math.cos(yaw - math.atan2(q[QCX] - q[QX], q[QCZ] - q[QZ])))
                        for u in range(len(U)):
                            q[QU] = U[u]
                            if not spots.to_view(A, G, tans, q, V): continue
                            if seen < 0: seen = 1 if spots.sees_face(A, V) else 0
                            if seen == 0: break
                            c, bits = view.arithmetic(A, V, allowed, raw, ext)
                            if c != col or bits: continue
                            terms.grade(raw, col, tall, T, ARITH); b = terms.total(T, raw, col, True) + 1e-3 * ((d * 7 + u * 3 + m) % 11)      # ties: spread over the variants
                            if b > best[i, d, k, l]:
                                best[i, d, k, l] = b
                                for j in range(NQ): Q[i, d, k, l, j] = q[j]
    return best, Q


def solve_heroes(A, h, tans, C):
    """Shots of thing h: directions round it, four sizes, three heights, three sideways places."""
    out = []; c, r = spots.hero_centre(A, h); big = max(r[1], .6 * max(r[0], r[2])) * 2
    for l, (tu, tv) in enumerate(tans):
        for a in range(AZ):
            for f in (.34, .46, .6, .8):
                for el in (0., 12., 26.):
                    D = big / (2 * tv) / f + max(r[0], r[2]) * .7; az, e = 2 * math.pi * a / AZ, math.radians(el)
                    out += [[0, 0, -1 - h, c[0] + D * math.cos(e) * math.sin(az), c[1] + D * math.sin(e), c[2] + D * math.cos(e) * math.cos(az), u, .52, 0, l] for u in (.38, .5, .62)]
        out += [[0, 0, -1 - h, *p, u, .52, 0, l] for p in C if .5 < math.dist(p, c) < 4 for u in (.38, .5, .62)]
    Q = np.array(out, float).reshape(-1, NQ); b = A.boxes[A.hero_box[h]]
    if len(b) == 1 and min(b[0, 3], b[0, 5]) < .04:                            # a picture on the wall: from the front, not along the wall
        n = (b[0, 7], b[0, 6]) if b[0, 5] < b[0, 3] else (b[0, 6], -b[0, 7]); d = Q[:, [QCX, QCZ]] - c[[0, 2]]; Q = Q[np.abs(d @ n) > .77 * np.linalg.norm(d, axis=1)]
    return Q


# ------------------------------------------------------------------------------------------------ scored candidates

class Pool:
    """Scored candidates with what is needed to tell pictures apart."""

    def __init__(self, Q, P, out, sig, wall):
        self.Q, self.P, self.out, self.sig, self.wall, self.score = Q, P, out, sig, wall, out[:, 0].copy(); self.col = out[:, 1].astype(int)
        # besides the background: shot size (twice as big = different), side of the frame, sitting or standing
        self.x = np.stack([np.log2(np.maximum(out[:, OUT_EXT + view.HH], 1e-3)), Q[:, QU], .25 * (P[:, POSE] > 0), 1. * (P[:, HERO] >= 0)], 1).astype(np.float32)

    def __len__(self): return len(self.Q)

    def __getitem__(self, i):
        p = Pool(self.Q[i], self.P[i], self.out[i], self.sig[i], self.wall[i]); p.score = self.score[i].copy(); return p

    @staticmethod
    def cat(L):
        p = Pool(*(np.concatenate([getattr(a, k) for a in L]) for k in ("Q", "P", "out", "sig", "wall"))); p.score = np.concatenate([a.score for a in L]); return p


@jit
def distance(S, X, s, x):
    """How different every picture is from one picture; 1 = clearly. Background: 1 - shared content / all content, 60 % different is enough by itself."""
    n, m = S.shape; out = np.empty(n, np.float32)
    for i in range(n):
        lo, hi = 0., 1e-9
        for k in range(m): lo += min(S[i, k], s[k]); hi += max(S[i, k], s[k])
        d = ((1 - lo / hi) / .6) ** 2
        for k in range(X.shape[1]): d += (X[i, k] - x[k]) ** 2
        out[i] = math.sqrt(d)
    return out


def pick(a, k, tau, top=None, per_wall=None, start=()):
    """Indices of the best shots that differ by at least tau from each other (and from `start`), at most per_wall with one wall behind them."""
    if not len(a): return []
    order = np.argsort(-a.score, kind="stable")[:top]; b = a[order]; free = b.score > 0; out = []; n = {}

    def take(sig, x, w):
        n[w] = n.get(w, 0) + 1; free[distance(b.sig, b.x, sig, x) < tau] = False
        if per_wall and n[w] >= per_wall: free[b.wall == w] = False
    for s in start: take(*s)
    while len(out) < k:
        j = int(np.argmax(free))
        if not free[j]: break
        out.append(int(order[j])); take(b.sig[j], b.x[j], b.wall[j])
    return out


STEP = np.array([.12, .12, 0, .12, .10, .12, .025, .02, .12, 0])     # size of a shake while polishing
SLOPPY = np.array([.06, .06, 0, .06, .04, .06, .02, .02, .12, 0])    # how loosely people follow directions: 6 cm, 4 cm in height, 2 % of the frame, 7 degrees


WISHES = {"background": None, "side": ("left", "right", "middle", "centre"), "seat": None, "window": ("front", "beside", "behind"), "lens": None, "look": ("away",), "preset": None}
SEATS = ("chair", "desk", "bed", "mattress", "sofa", "standing", "stand", "floor", "edge", "stool")


def checked(J, shots, aspect, wish, subject):
    """A misspelt request must not come back as an ordinary answer. -> shots as a tuple"""
    def one_of(what, v, L):
        if v not in L: raise ValueError(f"{what} {v!r} is not known; possible: {', '.join(map(str, L))}")
    shots = (shots,) if isinstance(shots, str) else tuple(shots)
    for s in shots or ("none",): one_of("shot", s, SHOTS)
    if isinstance(aspect, str): one_of("aspect", aspect, framing.ASPECTS)
    for k, v in (wish or {}).items():
        one_of("wish", k, WISHES)
        if WISHES[k] and v is not None: one_of(f"wish {k}", v, WISHES[k])
    for v in np.atleast_1d((wish or {}).get("lens") or []): one_of("lens", str(v), framing.lenses(J)[0])
    seat = str((wish or {}).get("seat") or "chair").lower()
    if seat not in SEATS and not any(seat in str(o[k]).lower() for o in J["objects"] for k in ("id", "kind")): one_of("seat", seat, SEATS)
    if (subject or {}).get("pose"): one_of("pose", subject["pose"], ("standing", "talking", "seated"))
    return shots


class Search:
    """One room, one format. Everything runs in the room frame turned so that walls follow the grid."""

    def __init__(self, J, aspect="16:9", subject=None, wish=None, preset=None, threads=4, dress=None, key=None, gone=()):
        nb.set_num_threads(min(threads, nb.config.NUMBA_NUM_THREADS)); self.wish = wish = dict(wish or {}); self.J, self.aspect = J, aspect; self.renders = 0
        K, self.back = spec.aligned({**J, "subject": {**(J.get("subject") or {"pos": [0, 0, 0]}), **(subject or {})}}); own = K.pop("subject"); self.turned = spec.main_yaw(J)
        fixed = {**own, **{k: v for k, v in (subject or {}).items() if k not in ("pos", "yaw_deg")}} if subject and "pos" in subject else {}
        if subject and "yaw_deg" not in subject: fixed.pop("yaw_deg", None)
        self.S = S = Scene({**K, "subject": {k: v for k, v in own.items() if k in ("height", "colors")}}, preset or wish.get("preset"), height=own.get("height"), dress=dress, key=key)
        if gone: S.hide(gone)                                                                        # things that would be cleared away; the arrays keep them (Scene.without)
        lens, self.crop = framing.lenses(J); want = wish.get("lens"); self.lens = [k for k in lens if want is None or k in np.atleast_1d(want)] or list(lens)
        self.tans = np.array([framing.half_tans(lens[k], aspect, self.crop) for k in self.lens]); self.mm = np.array([lens[k] for k in self.lens])
        self.places = spots.Spots(S, fixed, wish.get("seat"), away=wish.get("look") == "away"); self.looks_at = bool(fixed) and "yaw_deg" in fixed
        self.A, self.G, self.stands = S.A, self.places.G, self.places.stands; self.L = self._limits(wish)
        self.must, self.must_wall = self._background(wish.get("background")); self.desk_only = wish.get("seat") == "desk"
        W, H = view.frame_size(*self.tans[0], SMALL); self.small, self.big = (W, H), view.frame_size(*self.tans[0], view.HEIGHT)

    def warm(self):
        """Compile (first run after installing, about half a minute) or load the compiled code before the clock starts: how much is searched must not depend on that."""
        other = None
        if _jit.FRESH:
            _jit.FRESH = False; print("First run on this computer: preparing the shot search takes about half a minute. From the next time on it starts at once.", file=sys.stderr, flush=True)
            other = subprocess.Popen([sys.executable, "-c", "import json, sys; from roomtwin.compose import search; search.Search(json.load(sys.stdin)).draw_one()"], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=pathlib.Path(__file__).parents[2]); other.stdin.write(json.dumps({**self.J, "shots": []})); other.stdin.close()        # half of the work in a second process
        self.allowed = np.ones(4, bool); q = np.zeros((1, NQ)); q[0, [QCX, QCZ, QU, QV]] = .5, 1.5, .5, .35; q[0, QCY] = 1.5
        if len(self.places.S_): q[0, :3] = self.places.S_[0]; solve_all(self.A, self.G, self.L._replace(turn=-1.), self.stands, self.tans, self.places.S_[:1], self.places.C, 1, self.allowed, np.array([.3]), np.array([.5]), np.zeros(1), np.zeros((len(self.tans), 1)), .34)
        else: q[0, QT] = -1
        if len(self.places.S_) or len(self.A.member):
            spots.feasible_many(self.A, self.G, self.L, self.stands, q); spots.to_views(self.A, self.G, self.tans, q)
            if other: other.wait()
            p = self.score(q); distance(p.sig, p.x, p.sig[0], p.x[0])
        self.renders = 0

    def draw_one(self): evaluate(self.A, np.zeros((1, NV)), np.ones(4, bool), *self.small)

    def _limits(self, wish):
        u = {"left": (.24, .46), "right": (.54, .76), "middle": (.44, .56), "centre": (.44, .56)}.get(wish.get("side"), (.2, .8)); w = wish.get("window"); lo = hi = x = z = 0.
        if w:
            ps = [(np.linalg.norm(q[1] - q[0]) * (q[2, 1] - q[1, 1]), q[:, 0].mean(), q[:, 2].mean()) for q, g in zip(self.S.A.quads[self.S.n_walls:], self.S.groups[2 + self.S.n_walls:]) if g[0] != "door"]
            ps += [(math.prod(spec.size_of(o)[:2]), o["pos"][0], o["pos"][2]) for o in self.S.J["lights"] if o["kind"] == "window"]       # a glazed door lets in light as well
            if not ps: raise ValueError(f"wish window {w!r}: this room has no window")
            _, x, z = max(ps); lo, hi = {"front": (0, .9), "beside": (.75, 2.0), "behind": (2.2, math.pi)}[w]
        return Limits(*u, x, z, lo, hi, 0., 0)

    def _background(self, name):
        """What a wish such as "shelf", an object id or "wall 2" means: (groups of which one must be seen, wall that must be behind the head)."""
        if name is None: return None, None
        name = str(name).lower().strip(); S = self.S; wall = name.removeprefix("wall ")
        if name.startswith("wall ") and wall.isdigit() and int(wall) < S.n_walls: return None, int(wall)
        g = [i for i, (kind, k) in enumerate(S.groups) if i >= 2 + S.n_walls and (name in kind or name == str(k).lower() or name in S.name(i))]
        if not g: raise ValueError(f"no {name!r} in this room; it has: wall 0 to wall {S.n_walls - 1}, " + ", ".join(sorted({S.name(i) for i in range(2 + S.n_walls, len(S.groups))})))
        return g, None

    def at_desk(self, Q):
        """Sitting at a desk?"""
        sits = np.array([l["what"] in ("chair", "desk", "fixed") for l in self.places.labels] + [False]); t = Q[:, QT].astype(int); near = np.zeros(len(Q), bool)
        for o in self.S.J["objects"]:
            if spots.worktop(o): near |= spots.at_front(o, Q[:, QX], Q[:, QZ])
        return near & (t >= 0) & sits[np.maximum(t, -1)]

    def score(self, Q, size=None, wished=True):
        Q = np.ascontiguousarray(Q, np.float64); P, ok = spots.to_views(self.A, self.G, self.tans, Q); W, H = size or self.small
        out, sig = evaluate(self.A, P, self.allowed, W, H); out[~ok, 0] = 0; self.renders += len(Q)
        if wished and self.must is not None: out[(sig[:, self.must].sum(1) < .3 * WISHED) & (Q[:, QT] >= 0), 0] = 0        # the wished thing must be visible
        if wished and self.desk_only: out[~self.at_desk(Q), 0] = 0                                    # the polish may roll the chair away from it
        wall = spots.walls_behind(self.A.poly, P, Q)
        if wished and self.must_wall is not None: out[wall != self.must_wall, 0] = 0
        return Pool(Q, P, out, sig, wall)

    def first_look(self, col, budget, rng, hero=0):
        """Best variant of every place and direction, drawn in order of the upper limit until the budget is spent or the rest cannot win."""
        self.allowed = np.array([k == col for k in range(4)]); self.L = self.L._replace(turn=1.2 if self.wish.get("look") == "away" else MAX_TURN[SHOTS[col]], busy=int(col in (2, 3))); s = terms.SHOT[col] if col < 5 else None
        if col == BROLL:
            Q = solve_heroes(self.A, hero, self.tans, self.places.C); Q = Q[spots.feasible_many(self.A, self.G, self.L, self.stands, Q)]; bound = np.full(len(Q), 100.)
        else:
            sizes = (np.array([s[1], (s[1] * s[2]) ** .5, s[2]]) if col < 3 else np.array([s[1], .095, s[2], .15])) * (terms.TALL if self.tans[0, 0] < self.tans[0, 1] else 1); U = np.array([u for u in ((.42, .5, .58) if self.tans[0, 0] < self.tans[0, 1] else (.36, .43, .5, .57, .64)) if self.L.u0 <= u <= self.L.u1])
            above = np.array([LOW if col == 3 else ABOVE["wide"] if m < 20 else ABOVE["normal"] for m in self.mm]); v = float(terms.EYES[col, 1:3].mean())
            if not len(self.places.S_): return None
            bound, Q = solve_all(self.A, self.G, self.L, self.stands, self.tans, self.places.S_, self.places.C, col, self.allowed, sizes, U, np.array(FIXED_TURNS if self.looks_at or self.L.turn > 1 else TURNS[SHOTS[col]]), above, v + (.02 if self.tans[0, 0] < self.tans[0, 1] else 0))
            ok = bound > 0; bound, Q = bound[ok], np.ascontiguousarray(Q[ok], np.float64)
            if self.desk_only and len(Q): ok = self.at_desk(Q); bound, Q = bound[ok], Q[ok]
            if self.must_wall is not None and len(Q): ok = spots.walls_behind(self.A.poly, spots.to_views(self.A, self.G, self.tans, Q)[0], Q) == self.must_wall; bound, Q = bound[ok], Q[ok]
        if not len(Q): return None
        o = rng.permutation(len(Q)); o = o[np.argsort(-np.round(bound[o] / 2), kind="stable")][:budget]; bag = []; n = 0
        while n < len(o):
            i = o[n:n + 4096]; bag.append(self.score(Q[i])); n += len(i); best = np.sort(np.concatenate([b.score for b in bag]))[::-1]
            if n < len(o) and len(best) > 200 and best[60] >= bound[o[n]] + 2: break
        a = Pool.cat(bag); return a[a.score > 0]

    def polish(self, a, seeds, tau, rounds, lam, rng, bag, size=None):
        """Shake every seed at once; the centre moves to the mean of its best shakes (a small relative of CMA-ES)."""
        b = a[pick(a, seeds, tau, 20000)]
        if not len(b): return
        K, mean, sig = len(b), b.Q.copy(), np.tile(STEP, (len(b), 1))
        for _ in range(rounds):
            X = (mean[:, None] + sig[:, None] * rng.standard_normal((K, lam, NQ))).reshape(-1, NQ); own = np.repeat(np.arange(K), lam); X[:, [QT, QLENS]] = b.Q[own][:, [QT, QLENS]]
            ok = spots.feasible_many(self.A, self.G, self.L, self.stands, X); X, own = X[ok], own[ok]
            if not len(X): sig *= .7; continue
            c = self.score(X, size); bag.append(c[c.score > 0]); o = np.lexsort((-c.score, own)); own = own[o]; first = np.searchsorted(own, np.arange(K)); last = np.searchsorted(own, np.arange(K), "right")
            for i in range(K):
                e = o[first[i]:min(last[i], first[i] + 6)]; e = e[c.score[e] > 0]
                if not len(e): sig[i] *= .7; continue
                if c.score[e[0]] > b.score[i]: b.score[i] = c.score[e[0]]; b.Q[i] = c.Q[e[0]]
                E = np.vstack([c.Q[e], b.Q[i]]); mean[i] = E.mean(0); sig[i] = np.maximum(E.std(0), .15 * STEP) * .9

    def steady(self, a, n, size=None, seed=0):
        """Average score when phone and person end up slightly off (the same errors for every shot)."""
        d = SLOPPY * np.random.default_rng(seed).standard_normal((1, n, NQ)); Q = (a.Q[:, None] + d).reshape(-1, NQ); Q[:, [QT, QLENS]] = np.repeat(a.Q[:, [QT, QLENS]], n, 0)
        return self.score(Q, size, False).score.reshape(len(a), n).mean(1)


#            first look per kind, polish (seeds, difference, rounds, shakes), then candidates for the last two rankings
PLANS = {"quick": (4000, ((64, .4, 4, 16), (24, .5, 5, 24)), 100, 30), "normal": (12000, ((300, .35, 4, 16), (120, .45, 5, 24), (45, .6, 7, 32)), 400, 210),
         "slow": (40000, ((512, .35, 5, 24), (256, .4, 5, 24), (64, .5, 8, 48)), 800, 300)}


def candidates(F, shots, plan, seed=0, clock=None):
    """Steps 2 to 4. -> Pool of everything good that was seen, ranked by small pictures."""
    rng = np.random.default_rng(seed); pools = []; cols = [SHOTS.index(s) for s in shots]; T0 = time.perf_counter()
    todo = [(c, 0, False) for c in cols if c < BROLL] + [(BROLL, h, False) for h in range(len(F.S.heroes)) if BROLL in cols and F.A.hero_box[h].any()]
    if 2 in cols and not F.wish.get("seat") and any(l["what"] == "desk" for l in F.places.labels): todo.append((2, 0, True))      # three seats at the desk among a hundred places to stand would hardly be looked at
    for col, hero, desk in todo:
        F.desk_only = desk or F.wish.get("seat") == "desk"; a = F.first_look(col, plan[0] if col < BROLL else plan[0] // 6, rng, hero)
        if a is None or not len(a): continue
        for seeds, tau, rounds, lam in plan[1]:
            if clock and time.perf_counter() - T0 > clock * .75: break         # a slow or busy machine: better fewer polish steps than late
            bag = [a]; F.polish(a, max(8, seeds // len(todo)), tau, rounds, lam, rng, bag); a = Pool.cat(bag)
        pools.append(a)
    F.desk_only = F.wish.get("seat") == "desk"
    return Pool.cat(pools) if pools else None


def choose(F, a, k, shots, plan, per_wall=2):
    """Step 5: best average under placement errors, all requested kinds of shot where the room allows it, different pictures."""
    F.allowed = np.array([s in shots for s in SHOTS[:4]])

    def shortlist(a, n, tau):
        """The best n of every kind that differ a little; people at the desk and every single thing get their own places on the list."""
        desk = F.at_desk(a.Q); keep = set(); lots = [(np.flatnonzero(a.col == SHOTS.index(s)), n // len(shots)) for s in shots if s != "BROLL"]
        lots += [(i[desk[i]], m // 3) for i, m in lots] + [(np.flatnonzero(a.Q[:, QT] == -1 - h), n // len(shots) // len(F.S.heroes)) for h in range(len(F.S.heroes)) if "BROLL" in shots]
        for i, m in lots:
            if len(i): keep |= set(i[pick(a[i], max(8, m), tau, 20000)])
        return a[np.array(sorted(keep), int)]
    a = shortlist(a, plan[2], .3); a.score = .3 * a.score + .7 * F.steady(a, 24); a = shortlist(a, plan[3], .5)
    b = F.score(a.Q, F.big); s = F.steady(b, 16, F.big, 1); b.score = np.where(b.score > 0, .3 * b.score + .7 * s, 0); b.steady = s
    chosen, start = [], []; plain = (b.out[:, OUT_T + IDEA0:OUT_T + NT - 1].max(1) < .4) & (b.col < BROLL)      # no idea but a calm wall
    if shots == ("BROLL",): return broll(F, b, k)
    for s in shots:                                # one of each kind first, unless it is clearly worse than what the room can do
        i = np.flatnonzero(b.col == SHOTS.index(s))
        if s == "MS" and not F.wish.get("seat"):   # a waist-up shot is for desk tutorials: show the desk when that works at all
            d = i[F.at_desk(b.Q[i])]; i = d if len(d) and b.score[d].max() > b.score[i].max() - 15 else i
        p = pick(b[i], 1, 1., None, per_wall, start)
        if p and len(chosen) < k and b.score[i[p[0]]] > b.score.max() - 25: j = i[p[0]]; chosen.append(j); start.append((b.sig[j], b.x[j], b.wall[j]))
    cap = math.ceil(k / max(len(shots), 1)) + 1
    while len(chosen) < k:
        c = b[np.arange(len(b))]; full = [SHOTS.index(s) for s in shots if sum(b.col[j] == SHOTS.index(s) for j in chosen) >= cap]; c.score = np.maximum(0, c.score - 12 * np.isin(c.col, full) - 8 * plain * plain[chosen].any())      # variety is worth 12 points, a second picture of plain wall costs 8
        p = pick(c, 1, 1., None, per_wall, start)
        if not p: break
        chosen.append(p[0]); start.append((b.sig[p[0]], b.x[p[0]], b.wall[p[0]]))
    return settle(F, b[np.array(chosen, int)])


def settle(F, b, n=24):
    """Move each chosen shot by a few centimetres where that is better: the search looked at small pictures, in which a line that just touches the head is easily missed.
    A shot that is still poor gets a few rounds of bigger steps first: in a tight corner the good spot is small and the search only found its neighbourhood."""
    poor = np.flatnonzero(b.score < 80) if len(b) else ()
    if len(poor):
        q = b[poor]
        for far in (4., 2.5, 1.2): q = nudge(F, q, 4 * n, far)[0]
        Q = b.Q.copy(); Q[poor] = q.Q; score = F.score(Q, F.big); b = score
    return nudge(F, b, n)


def nudge(F, b, n, far=.5):
    if not len(b): return b, np.zeros(0)
    K = len(b); d = far * SLOPPY * np.random.default_rng(2).standard_normal((K, n, NQ)); d[:, 0] = 0; d[:, :, QTURN] = 0; Q = (b.Q[:, None] + d).reshape(-1, NQ); Q[:, [QT, QLENS]] = np.repeat(b.Q[:, [QT, QLENS]], n, 0)
    ok = spots.feasible_many(F.A, F.G, F.L._replace(turn=1.3, busy=1), F.stands, Q); ok[::n] = True; c = F.score(Q, F.big); c.score[~ok | (c.col != np.repeat(b.col, n)) | (c.wall != np.repeat(b.wall, n))] = 0
    i = np.concatenate([k * n + np.unique(np.append(np.argsort(-c.score[k * n:(k + 1) * n], kind="stable")[:4], 0)) for k in range(K)]); s = F.steady(c[i], 16, F.big, 3); v = np.where(c.score[i] > 0, .3 * c.score[i] + .7 * s, 0)
    best = [np.flatnonzero(i // n == k)[np.argmax(v[i // n == k])] for k in range(K)]; return c[i[best]], s[best]


def broll(F, b, k):
    """One picture per thing before a second one of the same thing; pictures on the wall come last."""
    hero = -1 - b.Q[:, QT].astype(int); rank = lambda h: F.S.by_id[F.S.heroes[h].replace("on:", "")]["kind"] == "frame"; out = []
    for turn in range(2):
        for h in sorted(set(hero), key=lambda h: (rank(h), -b.score[hero == h].max())):
            c = b[np.arange(len(b))]; c.score[hero != h] = 0; p = pick(c, 1, 1., None, None, [(b.sig[j], b.x[j], b.wall[j]) for j in out])
            if p and len(out) < k and b.score[p[0]] > 55: out.append(p[0])
    return settle(F, b[np.array(out, int)])


def find_shots(J, k=6, shots=("MCU", "MS", "WS"), aspect="16:9", subject=None, wish=None, budget_s=10, preset=None, threads=4, seed=0, info=None):
    """The k best clearly different shots of a room, ready for J["shots"] (docs/design.md), best first.

    shots: which of CU, MCU, MS (desk tutorial), WS, BROLL (a thing, nobody in the picture).
    subject: {"height": 1.8} for another person; with "pos" (and "yaw_deg", "pose", "seat_h") the person stays there and only the phone moves.
    wish: {"background": "shelf" | id | "wall 2", "side": "left" | "right" | "middle", "seat": "chair" | "bed" | "desk" | "standing", "window": "front" | "beside" | "behind",
           "lens": "1x", "look": "away", "preset": name of a light preset}.
    info: a dict that receives timings and counts."""
    t0 = time.perf_counter(); shots = checked(J, shots, aspect, wish, subject); plan = PLANS["quick" if budget_s < 3 else "normal" if budget_s < 15 else "slow"]
    F = Search(J, aspect, subject, wish, preset, threads); F.warm(); t1 = time.perf_counter(); a = candidates(F, shots, plan, seed, budget_s); t2 = time.perf_counter()
    b, steady = choose(F, a, k, shots, plan) if a is not None and len(a) else ((), ())
    if not len(b):
        if info is not None: info["note"] = "nothing works" + (f" with {wish}: ask for less" if wish else ": there is no free place for both you and the phone")
        return []
    t3 = time.perf_counter(); out = words.shots(F, [(b.Q[i], b.P[i], SHOTS[b.col[i]], float(steady[i])) for i in range(len(b))])
    names = {}
    for s in out: n = names[s["name"]] = names.get(s["name"], 0) + 1; s["name"] += f" ({n})" if n > 1 else ""
    if info is not None: info.update(setup=t1 - t0, search=t2 - t1, choose=t3 - t2, explain=time.perf_counter() - t3, total=time.perf_counter() - t0, renders=F.renders, pool=len(a), F=F)
    return out
