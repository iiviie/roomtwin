"""Light on a thing, for pictures without a face to judge: desk tutorials, b-roll, the phone behind the person.

The picture is drawn small: a grid of rays from the lens, each with the surface it meets. Every lamp is evaluated on those points once (direct light with
shadows, what the walls send back, its mirror-like shine), then a mix of lamps is a weighted sum, as for the face. What counts and why: docs/light.md, part 3."""
import math
import numpy as np
from .. import spec
from . import words
from .engine import RHO_KIND, UP, _flatten, _open_laptop, reflectance

WEIGHTS = dict(level=.22, even=.16, glare=.14, clipping=.12, background=.1, colour=.1, softness=.08, direction=.08)
ROUGH = {"plaster": .9, "wood_planks": .34, "laminate": .38, "plastic": .42, "paint": .45, "brushed_metal": .3, "glass": .1, "mirror": .1, "leatherette": .42, "tiles": .22}      # as the Blender materials; not listed = cloth, no shine
ROUGH_KIND = {"desk": .38, "table": .38, "shelf": .4, "cabinet": .42, "wardrobe": .4, "mug": .3, "plastic": .42, "purifier": .42, "suitcase": .42, "frame": .15}
SCREEN_ROUGH = .15
N_LONG = 22                                                           # rays along the long side of the picture
ip = lambda x, pts: np.interp(x, *zip(*pts))


class Thing:
    """Stands in for engine.Head when no face is in the picture. pos = the lit point lamps are aimed at, f = level direction from there to the phone
    (straight-down shots: to the lower edge of the picture), M = (its left, up, f) as rows. name = what it is called in a sentence."""

    def __init__(self, J, room, cam, hero=None, who=None, firmly=True):
        self.room, self.cam, self.who = room, cam, who; k = max(1, round(N_LONG * min(cam.ty / cam.tx, 1))), max(1, round(N_LONG * min(1, cam.tx / cam.ty)))
        v, u = np.meshgrid(1 - 2 * (np.arange(k[0]) + .5) / k[0], 2 * (np.arange(k[1]) + .5) / k[1] - 1, indexing="ij"); u, v = u.ravel(), v.ravel()
        d = np.stack([u * cam.tx, v * cam.ty, np.ones(len(u))], 1) @ cam.R; self.d = d / np.linalg.norm(d, axis=1, keepdims=True); self.mid = np.exp(-(u ** 2 + v ** 2) / .4)
        self._look(J); self._choose(J, hero, firmly)
        flat = -cam.R[2] * [1, 0, 1]; self.down = bool(np.linalg.norm(flat) < .35); flat = -cam.R[1] * [1, 0, 1] if self.down else flat; self.f = flat / np.linalg.norm(flat); self.M = np.stack([np.cross(UP, self.f), UP, self.f])
        code = {t: i for i, t in enumerate(dict.fromkeys(room.tag))}; mine, theirs = np.array([code.get(t, -1) for t in self.tag]), np.array([code[t] for t in room.tag]); P, C = self.P.astype(np.float32), room.C.astype(np.float32)
        self.patch = ((C ** 2).sum(1) - 2 * P @ C.T + 50 * ((self.N @ room.N.T) < .8) + 4 * (mine[:, None] != theirs) + 12 * room.buried).argmin(1)          # nearest patch of the same surface that faces the same way: where the bounced light is read

    def _look(self, J):
        """What each ray meets: point, normal, surface, reflectance, roughness (0 = no shine)."""
        o, d, R = self.cam.pos, self.d, self.room; n = len(d); t = np.full(n, 9e9); self.N = np.zeros((n, 3)); self.tag = np.full(n, "", object); self.rho = np.full(n, .3); self.rough = np.zeros(n)

        def put(m, tt, nn, tag, rho, rough):
            t[m] = tt[m]; self.N[m] = nn[m] if np.ndim(nn) > 1 else nn; self.tag[m] = tag; self.rho[m] = rho[m] if np.ndim(rho) else rho; self.rough[m] = rough
        RM = J["room"]; gloss = lambda m, default=0.: (m or {}).get("rough", ROUGH.get((m or {}).get("kind"), default))
        for y, s, nm in ((0., 1, "floor"), (R.H, -1, "ceiling")):
            tt = np.where(d[:, 1] * s < -1e-6, (y - o[1]) / np.where(np.abs(d[:, 1]) < 1e-6, 1, d[:, 1]), 9e9); put(tt < t, tt, UP * s, nm, float(R.rho[R.tag == nm][0]), gloss(RM.get(nm + "_mat")))
        for w in R.walls:
            v = d[:, 0] * w["n"][0] + d[:, 2] * w["n"][1]; tt = np.where(v < -1e-6, -((o[[0, 2]] - w["A"]) @ w["n"]) / np.where(np.abs(v) < 1e-6, 1, v), 9e9); p = o + tt[:, None] * d; s = (p[:, [0, 2]] - w["A"]) @ w["u"]
            m = (tt > 1e-3) & (tt < t) & (s > 0) & (s < w["L"]); q = R.rho[R.tag == "wall %d" % w["i"]]; put(m, tt, np.array([w["n"][0], 0, w["n"][1]]), "wall %d" % w["i"], float(q[0]) if len(q) else .7, 0.)
            for i, op in enumerate(R.openings):
                if op["wall"] == w["i"]:
                    k = m & (s > op["s0"]) & (s < op["s1"]) & (p[:, 1] > op["y0"]) & (p[:, 1] < op["y1"]); self.tag[k] = "opening %d" % i; self.rho[k] = op["rho"]; self.rough[k] = .1 if op["kind"] == "window" else 0.
        K = {q["id"]: q for q in J.get("objects", [])}; B, own = spec.boxes({**J, "objects": [_open_laptop(q) for q in K.values()], "lights": []})
        for b, i in zip(B, own):                                      # every object, also the small ones the room itself leaves out
            X = np.array([[b[6], 0, -b[7]], [0, 1, 0], [b[7], 0, b[6]]]); a, e = X @ (o - b[:3]), d @ X.T
            if (np.abs(a) < b[3:6]).all():
                continue                                              # the lens is inside it: watch_out says so
            e = np.where(np.abs(e) < 1e-9, 1e-9, e); mid, half = -a / e, b[3:6] / np.abs(e); near = (mid - half).max(1); m = (near < (mid + half).min(1)) & (near > 1e-3) & (near < t)
            ax = (mid - half).argmax(1); q = K[i]; r = gloss(q.get("mat"), ROUGH_KIND.get(q["kind"], 0.))
            put(m, near, -np.sign(e[np.arange(n), ax])[:, None] * X[ax], i, .8 if "mirror" in q.get("tags", ()) or q.get("mirror") else reflectance(q.get("mat"), RHO_KIND.get(q["kind"], .3)), SCREEN_ROUGH if q["kind"] in ("monitor", "laptop") else r)
        self.t, self.P = t, o + t[:, None] * d + 1e-3 * self.N

    def _choose(self, J, hero, firmly):
        """The subject: the thing the shot is about (view["hero"], as roomtwin.compose writes it), else what fills the middle of the picture, with what stands on it."""
        K = {q["id"]: q for q in J.get("objects", [])}

        def root(i):
            for _ in range(6):
                up = spec.support(K[i]) if i in K else None
                if up not in K or up == hero:
                    return up if up == hero and hero is not None else i
                i = up
            return i
        of = np.array([root(i) for i in self.tag], object); self.hero = None
        if hero:
            h = hero.replace("on:", ""); m = (of == root(h)) & (self.tag != h) if hero.startswith("on:") else (of == h) | (self.tag == h); self.hero = h if m.sum() >= (3 if firmly else .06 * len(m)) and h in K else None      # a guess has to be well visible
        if self.hero is None:
            g = {i: self.mid[of == i].sum() for i in set(of) if i in K and K[i]["kind"] not in ("rug", "curtain", "cable", "beam", "column")}; best = max(g, key=g.get, default=None)
            if best is not None and g[best] > .15 * self.mid.sum():
                self.hero, m = best, of == best
            else:
                m = np.ones(len(of), bool)
        self.sub = self.mid * m / (self.mid * m).sum(); self.rest = ~m if self.hero else np.zeros(len(m), bool)
        self.names = {i: words.the({"name": q["kind"].replace("_", " "), **q}) for i, q in K.items()}; self.name = self.names[self.hero] if self.hero else "the middle of the picture"
        self.hands = bool(self.hero) and K[self.hero]["kind"] in ("desk", "table"); self.shiny = float(self.sub @ (self.rough > 0)) > .3
        c = self.sub @ self.P; self.pos = self.P[np.argmin(((self.P - c) ** 2).sum(1) + 9 * ~m)] + .02 * self.N[np.argmin(((self.P - c) ** 2).sum(1) + 9 * ~m)]; self.c = self.pos

    def score(self, W, S):
        return score(W, S)

    # ---- one lamp

    def stack(self, lights, coarse=1):
        """Everything the score needs, one row per lamp at full power."""
        R, P, N, n = self.room, self.P, self.N, len(self.P); m = len(lights); E, shine = np.zeros((m, n)), np.zeros((m, n)); vec = np.zeros((m, 3)); glow = np.zeros((m, n)); at = np.zeros((m, n))
        B = R.respond(lights, coarse); far = (R.F[self.patch] @ B.T.astype(np.float32)).T.astype(float) if m else np.zeros((0, n)); a2 = np.maximum(self.rough, .23) ** 4; nv = np.clip(-(self.d * N).sum(1), .05, 1)
        for body in {L.body for L in lights}:                          # a screen does not shade its own light
            ii = [i for i, L in enumerate(lights) if L.body == body]; pos, idx, beam = _flatten([lights[i] for i in ii], coarse)
            v = P[None] - pos[:, None]; r2 = (v ** 2).sum(-1); v /= np.sqrt(r2)[..., None]; nl = -(v * N[None]).sum(-1); e = beam(v) / r2 * (nl > 0); s, p = np.nonzero(e > 0); k = ~R.crosses(P[p], pos[s], body); s, p = s[k], p[k]
            add = lambda w: np.bincount(idx[s] * n + p, w, len(ii) * n).reshape(-1, n); E[ii] = add(e[s, p] * nl[s, p])
            h = -v[s, p] - self.d[p]; h /= np.linalg.norm(h, axis=1, keepdims=True); c = np.clip((h * N[p]).sum(1), 0, 1); D = a2[p] / (np.pi * (c * c * (a2[p] - 1) + 1) ** 2)                            # GGX: how much of the surface is tilted to mirror this lamp into the lens
            F = .04 + .96 * (1 - np.clip(-(h * self.d[p]).sum(1), 0, 1)) ** 5; shine[ii] = add(np.where(self.rough[p] > 0, F * D / (4 * nv[p]) * e[s, p], 0)); q = e[s, p] * self.sub[p]; g = -v[s, p] * q[:, None]; vec[ii] = np.stack([np.bincount(idx[s], g[:, j], len(ii)) for j in range(3)], 1)
        for i, L in enumerate(lights):
            if L.surface and L.axis is not None:                      # a screen or window in the picture: its own brightness
                den = self.d @ L.axis; tt = ((L.pos.mean(0) - self.cam.pos) @ L.axis) / np.where(np.abs(den) < 1e-6, 1, den); q = self.cam.pos + tt[:, None] * self.d; far_ = np.abs(q - L.pos.mean(0)) <= np.ptp(L.pos, 0) / 2 * 1.2 + .03
                glow[i] = (den < 0) & (tt > 0) & far_.all(1) & (tt < self.t + .15)
        E_all = E + far; vec += (far @ (self.sub[:, None] * N)); direct = E @ self.sub; d = np.array([np.linalg.norm(L.pos.mean(0) - self.pos) for L in lights]); area = np.array([L.area for L in lights])
        see = []
        for L in lights:                                              # share of the picture that is glowing lamp (screens and windows are counted per ray)
            k = self.cam.sees(L.pos); k[k] = ~R.blocked(self.cam.pos, L.pos[k], L.body)[0]; q = self.cam.pos - L.pos.mean(0); face = max(0, float(q @ L.axis) / np.linalg.norm(q)) if L.axis is not None and L.lobe == "cos" else 1.
            see.append(0. if L.surface else min(1, k.mean() * face * L.area / (4 * self.cam.tx * self.cam.ty * (q @ q))))
        return dict(E=E_all, shine=shine, glow=glow, vec=vec, main=E_all @ self.sub, direct=direct, mired=np.array([1e6 / L.cct for L in lights]), delta=np.degrees(2 * np.arctan(np.array([L.size for L in lights]) / 2 / np.maximum(d, .05))),
                    Lsrc=np.array([L.lm / np.pi for L in lights]) / area if m else np.zeros(0), inframe=np.array(see), surface=np.array([float(L.surface) for L in lights]), names=[L.id for L in lights], cam=self.cam, thing=self, skin=0.)


# ------------------------------------------------------------------------------------------------ many mixes

def _quantiles(X, w, qs):
    """Weighted quantiles along the last axis of X (N, n)."""
    o = np.argsort(X, 1); c = np.cumsum(w[o], 1); return [np.take_along_axis(X, np.take_along_axis(o, (c < q * c[:, -1:]).sum(1)[:, None].clip(0, X.shape[1] - 1), 1), 1)[:, 0] for q in qs]


def measure(W, S):
    T = S["thing"]; W = np.atleast_2d(np.array(W, float)); E = W @ S["E"] + 1e-6; k = T.sub > 0; w = T.sub[k]; m = {}
    m["lux"] = E[:, k] @ w; m["iso"] = 250 * S["cam"].N ** 2 / S["cam"].t / m["lux"]; white = m["lux"] / np.pi * 1.6
    lo, hi = _quantiles(E[:, k], w, (.12, .88)); m["even_ev"] = np.log2(hi / lo)
    shine = W @ S["shine"]; m["glare"] = np.clip((shine / (m["lux"] / np.pi)[:, None] - .1) / .4, 0, 1)[:, k] @ w                          # share of the thing under a visible shine: 0 = none, full from half the brightness of white paper
    own = (W * S["Lsrc"]) @ S["glow"]; L = E * T.rho / np.pi + shine + own; over = np.clip(2 * np.log2(np.maximum(L, 1e-9) / white[:, None]), 0, 1); m["clip"] = over.mean(1) + np.clip(2 * np.log2(np.maximum(W * S["Lsrc"], 1e-9) / white[:, None]), 0, 1) @ S["inframe"]
    m["face_nits"] = L[:, k] @ w; m["back_nits"] = L[:, T.rest].mean(1) if T.rest.any() else m["face_nits"]
    m["bg_ev"] = np.log2(np.mean(E[:, T.rest] + np.pi * own[:, T.rest] / .7, 1) / m["lux"]) if T.rest.any() else 0 * m["lux"]                      # by light, not by brightness: a dark shelf before a white wall is not badly lit
    v = W @ S["vec"]; nv = np.linalg.norm(v, axis=1) + 1e-9; to = S["cam"].pos - T.pos; m["turn"] = np.degrees(np.arccos(np.clip(v @ to / nv / np.linalg.norm(to), -1, 1))); q = v @ T.M.T; m["az"], m["el"] = np.degrees(np.arctan2(q[:, 0], q[:, 2])), np.degrees(np.arcsin(np.clip(q[:, 1] / nv, -1, 1)))
    mir = (W * S["mired"]) @ S["E"] / E; a, b = _quantiles(mir[:, k], w, (.12, .88)); m["dmired"], m["face_mired"] = b - a, mir[:, k] @ w
    d = W * S["direct"]; m["delta"] = (d * S["delta"]).sum(1) / (d.sum(1) + 1e-9); m["direct_share"] = np.minimum(1, d.sum(1) / m["lux"]); return m


def score(W, S):
    """-> total 0..100, terms, measures, as score.score() gives them for a face."""
    m = measure(W, S); s = {}
    s["level"] = ip(np.log2(m["lux"]), [(np.log2(25), .05), (np.log2(75), .45), (np.log2(150), .75), (np.log2(300), 1)])
    s["even"] = ip(m["even_ev"], [(0, 1), (1, 1), (1.6, .8), (2.5, .45), (4, .12)])
    s["glare"] = np.exp(-m["glare"] / .12); s["clipping"] = np.exp(-m["clip"] / .03)
    s["background"] = ip(m["bg_ev"], [(-5, .5), (-3, 1), (.4, 1), (1.2, .7), (2.2, .35), (3.5, .1)])
    s["colour"] = ip(m["dmired"], [(0, 1), (20, 1), (60, .6), (120, .2)])
    s["softness"] = 1 - m["direct_share"] * (1 - ip(m["delta"], [(1, .3), (5, .6), (15, .95), (25, 1)]))
    s["direction"] = ip(m["turn"], [(0, .7), (18, .9), (30, 1), (100, 1), (130, .6), (170, .25)])
    w = np.array(list(WEIGHTS.values())); w = 2 * w / w.sum(); return 100 * np.exp(sum(wi * np.log(np.maximum(s[k], .02)) for wi, k in zip(w, WEIGHTS))) * np.minimum(1, m["lux"] / 3), s, m


# ------------------------------------------------------------------------------------------------ words

def side(az):
    """Which side of the picture a light comes from (az as seen from the thing: > 0 = its left = right in the picture)."""
    a = abs(az); s = "right" if az > 0 else "left"; return "from where the phone is" if a < 20 else f"from the front {s} of the picture" if a < 65 else f"from the {s} of the picture" if a < 115 else f"from the back {s} of the picture" if a < 160 else "from behind"


def beyond(az):
    """Where a window is, as seen in the picture."""
    a = abs(az); return "behind the phone" if a < 50 else "in the back of the picture" if a > 130 else f"on the {'right' if az > 0 else 'left'} of the picture"


def place(az, down=False):
    """Where to put a lamp: 'to the right, 60 degrees round from the phone'. down: the phone looks straight down, so the lower edge of the picture takes its place."""
    a = round(abs(az)); s = "right" if az > 0 else "left"
    if down:
        return "straight below the lower edge of the picture" if a < 6 else f"to the {s} in the picture, {a} degrees round from its lower edge"
    return "on the same side as the phone" if a < 6 else f"to the {s}, {a} degrees round from the phone (left and right as you see them from behind the phone)"


def _culprits(S, w, entries):
    """(lamp that shines most, surface it shines on)"""
    T = S["thing"]; x = (np.atleast_2d(w)[0][:, None] * S["shine"] * T.sub).clip(0); i, p = np.unravel_index(x.argmax(), x.shape); return entries[i], str(T.tag[p])


def faults(s, m, S, w, entries, below=.75):
    g = {k: float(v[0]) for k, v in m.items()}; q = {k: float(v[0]) for k, v in s.items()}; T = S["thing"]; t = T.name; w = np.atleast_2d(w)[0]
    if g["lux"] < 1:
        return [f"It is dark: no lamp lights {t}."]
    L = w * S["main"]; lit = sorted((i for i in range(len(L)) if L[i] > .08 * L.sum()), key=lambda i: -L[i]); warm, cool = max(lit, key=lambda i: S["mired"][i]), min(lit, key=lambda i: S["mired"][i])
    white = 1.6 * g["lux"] / math.pi; burnt = [words.the(e) for i, e in enumerate(entries) if w[i] * S["Lsrc"][i] > white and (S["inframe"][i] > 5e-4 or S["glow"][i].mean() > .003)]
    who, on = _culprits(S, w, entries); on = f"the {on}" if on in ("floor", "ceiling") else "the wall" if on.startswith(("wall", "opening")) else T.names.get(on, 'it')
    say = {"level": f"{words.cap(t)} gets {'only ' if g['lux'] < 100 else ''}{words.num(g['lux'])} lux. The phone goes to {words.iso(g['iso'])} and the picture gets {words.grain(g['iso'])}.",
           "even": f"The light on {t} is uneven: the bright parts get {words.times(g['even_ev'])} times more than the dark parts.",
           "glare": f"{words.cap(words.the(who))} mirrors in {on}: a white shine lies over {words.num(100 * g['glare'])}% of {t}.",
           "clipping": f"{words.cap(words.both(burnt)) if burnt else 'A bright patch'} {'are' if len(burnt) > 1 else 'is'} in the picture and pure white: {words.num(100 * g['clip'])}% of it is burnt out.",
           "background": f"What is around {t} gets {words.times(g['bg_ev'])} times more light than {t}, so eyes go there first." if g["bg_ev"] > 0 else f"What is around {t} gets {words.times(g['bg_ev'])} times less light and turns black.",
           "colour": f"Two colours of light mix on {t}: {words.the(entries[warm])} is {words.hue(1e6 / S['mired'][warm])}, {words.the(entries[cool])} is {words.hue(1e6 / S['mired'][cool])}." if warm != cool else f"The colour of the light changes across {t}.",
           "softness": f"{words.cap(words.the(entries[lit[0]]))} looks small from {t}, so {'hands and things throw' if T.hands else 'it gets'} hard-edged shadows.",
           "direction": f"The light comes from right next to the phone, so {t} looks flat." if g["turn"] < 60 else f"Most of the light comes from behind {t}, so you see its dark side."}
    return [say[k] for k in sorted(q, key=lambda k: q[k] ** WEIGHTS[k]) if q[k] < below][:4]


def strengths(s, m, S, top=3):
    g = {k: float(v[0]) for k, v in m.items()}; q = {k: float(v[0]) for k, v in s.items()}; t = S["thing"].name
    if q["level"] < .4:
        return []
    say = {"level": f"Enough light on {t}: {words.num(g['lux'])} lux, {words.iso(g['iso'])}, so a clean picture.", "even": f"The light on {t} is even: nothing on it gets lost in the dark.", "glare": f"No lamp mirrors in {t}." if S["thing"].shiny else None,
           "softness": f"The light is soft: {'hands throw ' if S['thing'].hands else ''}no hard shadows.", "direction": f"The light comes {side(g['az'])}. That shows the shape of things."}
    return [say[k] for k in sorted(say, key=lambda k: -WEIGHTS[k]) if q[k] >= .93 and say[k]][:top]


def gains(a, b, S, top=3):
    """Why mix b beats mix a: (reasons, price or None). a, b = (terms, measures) as numbers."""
    (s0, m0), (s1, m1) = a, b; t = S["thing"].name; w = {k: WEIGHTS[k] * (math.log(max(s1[k], .02)) - math.log(max(s0[k], .02))) for k in WEIGHTS}; up = sum(v for v in w.values() if v > 0); n = words.num
    if m0["lux"] < 1:
        return [f"Before, {t} was in the dark. Now it gets {n(m1['lux'])} lux and the phone can work at {words.iso(m1['iso'])}."], None
    say = {"level": f"{words.cap(t)} gets {n(m1['lux'] / m0['lux'])} times more light: {n(m0['lux'])} → {n(m1['lux'])} lux. The phone goes from {words.iso(m0['iso'])} to {words.iso(m1['iso'])}: less grain." if m1["lux"] > 1.15 * m0["lux"] else None,
           "even": f"The light on {t} is more even: bright parts get {words.times(m1['even_ev'])} times more than dark parts, instead of {words.times(m0['even_ev'])}.",
           "glare": f"Nothing shines white on {t} any more." if m1["glare"] < .005 else f"The white shine on {t} shrinks from {n(100 * m0['glare'])}% to {n(100 * m1['glare'])}% of it.",
           "clipping": "Nothing in the picture is burnt out any more." if m1["clip"] < .001 else f"The burnt-out part of the picture shrinks from {n(100 * m0['clip'])}% to {n(100 * m1['clip'])}%.",
           "background": f"What is around {t} no longer outshines it." if m1["bg_ev"] < .5 < m0["bg_ev"] else None, "colour": f"One colour of light on {t} again." if m1["dmired"] <= 25 else f"The colours of light on {t} are closer together.",
           "softness": f"Shadows {'of hands and things ' if S['thing'].hands else ''}get softer.", "direction": f"The light now comes {side(m1['az'])}, which shows the shape of things." if side(m0["az"]) != side(m1["az"]) else None}
    worst = min(w, key=w.get); bad = {"level": f"there is less light on {t}", "even": f"the bright parts of {t} get {words.times(m1['even_ev'])} times more light than the dark ones", "glare": f"a shine lies over {n(100 * m1['glare'])}% of {t}", "clipping": f"{n(100 * m1['clip'])}% of the picture is burnt out",
                                     "background": f"what is around {t} is {'brighter' if m1['bg_ev'] > 0 else 'darker'}", "colour": "the light mixes two colours a little more", "softness": "shadows have harder edges", "direction": f"the light comes {side(m1['az'])}"}[worst]
    return [say[k] for k in sorted(w, key=lambda k: -w[k]) if w[k] > .1 * up and say[k]][:top], f"The price: {bad}." if s0[worst] - s1[worst] > .12 else None
