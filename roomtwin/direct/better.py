"""A camera somebody placed: what it is worth, and the few changes that help it most. The picture stays theirs: the same kind of shot, the phone and the person within a step of where they are."""
import math
import numpy as np
from .. import spec
from ..compose import framing, search as cs, terms, view as cv
from ..compose.fast import OUT_T
from ..compose.spots import QCX, QCY, QCZ, QLENS, QT, QTURN, QU, QV, QX, QZ
from ..compose.view import PYAW
from . import clear, words
from .search import KEY, MOOD, Director, worth

STEP = 2.                                          # points a change must bring to be worth telling
NOW = "as it is now"
#          metres sideways, metres up, picture place, radians the body turns: a small and a larger step
REACH = {"phone": ((.12, .08, .03, 0.), (.4, .25, .06, 0.)), "aim": ((0., 0., .03, 0.), (0., 0., .10, 0.)), "you": ((.10, 0., .02, .15), (.35, 0., .04, .5))}


class Better:
    def __init__(self, J, view, when="night", threads=3, leave=()):
        self.leave = set(leave)
        self.view = view = {"aspect": "16:9", "lens": "1x", **view}; hero = view.get("hero"); me = None if hero else view["subject"] if "subject" in view else J.get("subject"); view["subject"] = me = {k: v for k, v in me.items() if k != "hidden"} if me else None; J = spec.with_dress(J, view.get("dress") or [])
        P = J.get("light_presets") or {}; now = P.get(view.get("preset")); self.preset = NOW if now else None; J = {**J, "light_presets": {**P, **({NOW: {k: v for k, v in now.items() if k != "by"}} if now else {})}}
        if not me and not hero: raise ValueError("put a person or a thing in the shot first")
        self.D = D = Director(J, when, view["aspect"], None, threads, subject=me); F, S = D.F, D.S; F.warm(); turn = lambda p: (lambda x, z: np.array([x, p[1], z]))(*spec.yaw_xz(-F.turned, p[0], p[2]))
        S.relight(self.preset); F.A = D.without([]); F.allowed = np.ones(4, bool); aim = view["look_at"] if "look_at" in view else framing.look_at(view["pos"], math.radians(view["yaw_deg"]), math.radians(view["pitch_deg"]), 2.); q = np.zeros(cs.NQ); q[[QCX, QCY, QCZ]] = c = turn(view["pos"]); yaw, pitch = framing.look(c, turn(aim))
        q[QLENS] = F.lens.index(view["lens"]) if view["lens"] in F.lens else int(np.argmin(np.abs(np.log(F.mm / float(view["lens"]))))) if not isinstance(view["lens"], str) else 0; tu, tv = F.tans[int(q[QLENS])]
        if hero: q[QT] = -1 - S.heroes.index(hero); at = cs.spots.hero_centre(F.A, -1 - int(q[QT]))[0]
        else:
            q[QX], q[QZ], _ = F.places.S_[0]; g = F.G; a = math.radians(me.get("yaw_deg", 0.)) - math.radians(F.turned); q[QTURN] = math.remainder(a - math.atan2(c[0] - q[QX], c[2] - q[QZ]), math.tau); e = F.A.marks[g.pose[0], 1]; at = np.array([q[QX] + math.sin(a) * e[2], e[1], q[QZ] + math.cos(a) * e[2]])
            sits = me.get("pose", "standing") != "standing"; chair = g.chair[0] == 1; self.free = (sits and chair) or not sits      # who sits on a bed stays there
            if self.free: F.places.labels[0].update(what="chair" if sits else "standing", id=S.seat if sits else None)
            self.fixed, self.loose = g, g._replace(rule=np.where(np.arange(len(g.rule)) == 0, int(sits), g.rule), turn=np.full_like(g.turn, 9.), edge=np.full_like(g.edge, np.nan)) if self.free else g
        u, v, d = framing.project(*c, yaw, pitch, tu, tv, *at); q[QU], q[QV] = u, v; self.q0, self.hero, self.rng = q, hero, np.random.default_rng(0); self.inside = d > .1 and -.2 < u < 1.2 and -.2 < v < 1.2

    def pool(self, Q):
        b = self.D.F.score(np.atleast_2d(Q), self.D.F.big); return b

    def lamps(self, shot, best):
        """(light search, Setup) for a shot: as the lamps are now, or at their best."""
        q = self.D.lights.ask(shot, self.preset)
        if best is None: return q, q.now
        L = self.D.lights; s, setup, work = L.best(q, best == "full"); k = self.mix if best == "quick" else int(np.argmax(worth(self.frames[0], s) - work + MOOD * self.frames[1])); b = setup(k); b.mix = k; return q, b

    def mixes(self, q, do):
        """Frame score and glow of the small lamps for every mix of the lamps, as in the plan."""
        D, F = self.D, self.D.F; b = self.pool(q); A = F.A; out = []
        for c in D.lights.combos: D.S.relight(D.lights.preset(c), KEY); o = cs.evaluate(D.without(do), b.P, F.allowed, *F.small)[0][0]; out.append((o[0], o[OUT_T + terms.LAMPS]))
        F.A = A; self.frames = np.array(out).T

    def about(self, q, do, best):
        """What a candidate is worth, nearly: compiled frame score and its light."""
        D = self.D; b = self.pool(q); L = self.lamps(D.shot(b, 0)[0], best)[1]; return float(worth(b.score[0], L.total - D.lights.mirrored(L)))

    def state(self, q, do, best):
        """Exact numbers for one candidate."""
        D = self.D; b = self.pool(q); shot = D.shot(b, 0)[0]; s, setup = self.lamps(shot, best); D.S.relight(self.preset if best is None else {"lights": {i: v for i, v in setup.preset()["lights"].items() if "pos" not in v}}, None if best is None else KEY); D.F.A = D.without(do); b = self.pool(q)
        f = D.exact(b, float(D.F.steady(b, 16, D.F.big)[0]), do, s, setup, self.preset if best is None else None)
        if f: f.update(q=s, at=np.array(q, float), best=best)
        return f

    def around(self, f, what, n=220):
        """Places near the present one for the phone, its direction only, or the person; the best few by the frame alone."""
        F = self.D.F; q = f["at"]; Q = []
        for m, up, uv, turn in REACH[what]:
            X = np.tile(q, (n, 1)); r = self.rng.standard_normal((n, 7))
            if what == "you": X[:, [QX, QZ]] += m * r[:, :2]; X[:, QTURN] += turn * r[:, 2]
            else:
                if what == "phone" and m > .2 and len(F.tans) > 1:                          # another lens from another distance: the same size of head, another background
                    j = self.rng.integers(0, len(F.tans), n); z = F.tans[int(q[QLENS]), 1] / F.tans[j, 1]; X[:, QLENS] = j; at = q[[QX, QZ]] if not self.hero else cs.spots.hero_centre(F.A, -1 - int(q[QT]))[0][[0, 2]]; X[:, [QCX, QCZ]] = at + (q[[QCX, QCZ]] - at) * z[:, None]
                X[:, [QCX, QCZ]] += m * r[:, :2]; X[:, QCY] += up * r[:, 2]
            X[:, [QU, QV]] += uv * r[:, 3:5]
            if not self.hero and what == "phone": was = q[QTURN] + math.atan2(q[QCX] - q[QX], q[QCZ] - q[QZ]); X[:, QTURN] = np.remainder(was - np.arctan2(X[:, QCX] - X[:, QX], X[:, QCZ] - X[:, QZ]) + np.pi, 2 * np.pi) - np.pi
            Q.append(X)
        Q = np.ascontiguousarray(np.concatenate(Q)); far = np.hypot(Q[:, QCX] - q[QCX], Q[:, QCZ] - q[QCZ]); Q = Q[(far < .9) | (Q[:, QLENS] != q[QLENS])]
        if what == "phone": Q = Q[cs.spots.feasible_many(F.A, F.G, F.L if self.hero else F.L._replace(turn=1.6, busy=1, u0=0., u1=1.), F.stands, Q)]
        if what == "you": Q = Q[[cs.spots.person_fits(F.A, self.loose, x, 0) and abs(x[QTURN]) < 1.4 for x in Q]]              # the phone stays where they have put it, even where a tripod hardly fits
        if not len(Q): return []
        b = self.pool(Q); b.score[b.col != f["b"].col[0]] = 0; i = np.argsort(-b.score, kind="stable")[:12]; i = i[b.score[i] > 0]
        if not len(i): return []
        s = .3 * b.score[i] + .7 * F.steady(b[i], 12, F.big, 1); return [Q[j] for j in i[np.argsort(-s, kind="stable")[:4]]]

    def options(self, f, taken):
        """Every change that is still possible, tried out: [(gain, kind, new state)]"""
        D = self.D; out = []; t = f["total"]
        def tell(kind, g, cost=0.):
            if g and g["total"] - t - cost > STEP: out.append((g["total"] - t - cost, kind, g))
        if "light" not in taken: self.mixes(f["at"], f["do"]); tell("light", self.state(f["at"], f["do"], "full"))
        if D.chores and "clear" not in taken:
            D.S.relight(self.preset if f["best"] is None else {"lights": {i: v for i, v in f["setup"].preset()["lights"].items() if "pos" not in v}}, None if f["best"] is None else KEY); r = D.tidy(f["b"], 0, max(f["light"], 40.))
            if r and r[0]: tell("clear", self.state(f["at"], r[0], f["best"]), clear.GAIN * sum(D.chores[j]["work"] for j in r[0]))
        for what in ("aim", "phone") + (("you",) if not self.hero and self.free else ()):
            if what in taken or (what == "aim" and "phone" in taken): continue
            D.F.A = D.without(f["do"]); Q = self.around(f, what); g = [self.about(q, f["do"], f["best"] and "quick") for q in Q]
            for i in np.argsort(g)[::-1][:2] if g else ():
                x = self.state(Q[i], f["do"], f["best"] and "quick")
                if x: tell(what, x, 0. if what != "you" else 1.); break
        return out

    def start(self):
        """The frame as it is now, scored from the room and not from the search's numbers: it may be one the search would never look at."""
        return cv.score_view(self.D.J, {**self.view, "preset": self.preset, "dress": []}, parts=True)

    def run(self, most=3):
        R = self.start(); f = None if R["rejected"] or not self.inside else self.state(self.q0, [], None); first = f; q = self.q0; log = []
        if f is None:                              # no picture yet: the nearest one that is
            b = self.pool(q); g = []
            for what in ("aim", "phone") + (("you",) if not self.hero and self.free else ()):
                for m in (1, 2):
                    self.rng = np.random.default_rng(m); g += [(what, x) for q_ in self.around(dict(at=np.clip(q, *self.bounds(q)), b=b), what, 600) if (x := self.state(q_, [], None))]
                if g: break
            if not g: return R, None, None, []
            what, f = max(g, key=lambda x: x[1]["total"]); log.append(("phone" if what == "aim" and not self.inside else what, f["total"], dict(at=q, total=0., do=[], best=None), f))
        while len(log) < most:
            o = self.options(f, {k for k, *_ in log} | self.leave)
            if not o: break
            gain, kind, g = max(o, key=lambda x: x[0]); a = next((x for x in o if x[1] == "aim"), None)
            if kind == "phone" and a and a[0] > .75 * gain: gain, kind, g = a                # turning it is less work than carrying it
            if kind == "light": self.mix = g["setup"].mix
            if kind == "phone" and log and log[-1][0] == "aim": _, more, f, _ = log.pop(); log.append((kind, g["total"] - f["total"], f, g))        # carried and turned: one change
            else: log.append((kind, g["total"] - f["total"], f, g))
            f = g
        if f["best"] == "quick":
            self.mixes(f["at"], f["do"]); g = self.state(f["at"], f["do"], "full")
            if g and g["total"] > f["total"] - 1: log[-1] = (*log[-1][:1], log[-1][1] + g["total"] - f["total"], log[-1][2], g); f = g
        return R, first, f, log

    def bounds(self, q):
        lo, hi = q - 1e6, q + 1e6; lo[[QU, QV]], hi[[QU, QV]] = (.3, .25), (.7, .5); return lo, hi

    # ---- words

    def say(self, kind, a, b):
        """One change as a sentence: from state a to state b."""
        D, F = self.D, self.D.F; p, q = a["at"], b["at"]; tu, tv = F.tans[int(p[QLENS])]; cm = lambda v: f"{5 * max(1, round(abs(v) / .05))} cm"
        if kind == "light": return " ".join(words.lamp_steps(b["q"].now, b["setup"]))
        if kind == "clear": return " ".join(dict.fromkeys(D.chores[j]["say"].rstrip(".") + (" out of the picture." if D.chores[j]["do"] == "move" else ".") for j in b["do"]))
        def moved(x, z, yaw):                       # left and right for somebody who looks along yaw
            r, f_ = -x * math.cos(yaw) + z * math.sin(yaw), x * math.sin(yaw) + z * math.cos(yaw); return [f"{cm(v)} {w[int(v < 0)]}" for v, w in ((r, ("to the right", "to the left")), (f_, ("forward", "back"))) if abs(v) > .04]
        Vb = b["b"].P[0]; old = self.angles(p); new = self.angles(q); yaw = old[0]
        if kind == "you":
            pa = p[QTURN] + math.atan2(p[QCX] - p[QX], p[QCZ] - p[QZ]); m = moved(q[QX] - p[QX], q[QZ] - p[QZ], pa); t = math.degrees(math.remainder(Vb[PYAW] - pa, math.tau)); who = "Move your chair" if b["lab"]["pose"] != "standing" and b["lab"]["what"] == "chair" else "Step"
            return (f"{who} {' and '.join(m)}" if m else "Stay where you are") + (f"{', and' if m else ' and'} turn your body {5 * max(1, round(abs(t) / 5))} degrees to your {'left' if t > 0 else 'right'}" if abs(t) > 6 else "") + "." + self.aim(new, yaw, new, "")
        m = moved(q[QCX] - p[QCX], q[QCZ] - p[QCZ], yaw); up = q[QCY] - p[QCY]; m += [f"{cm(up)} {'higher' if up > 0 else 'lower'}"] * int(abs(up) > .03); lens = f" and use the {F.lens[int(q[QLENS])]} lens" if q[QLENS] != p[QLENS] else ""
        t = f"Move the phone {', '.join(m[:-1])}{' and ' if len(m) > 1 else ''}{m[-1]}{lens}." if m else ""; return (t + self.aim(old, yaw, new, t)).strip()

    def angles(self, q):
        F = self.D.F; P, _ = cs.spots.to_views(F.A, F.G, F.tans, np.ascontiguousarray(q)[None]); return P[0, cv.YAW], P[0, cv.PITCH]

    def aim(self, old, yaw, new, t):
        d, e = math.degrees(math.remainder(new[0] - old[0], math.tau)), math.degrees(new[1] - old[1]); least = 1.5 if t or max(abs(d), abs(e)) > 1.5 else .2; w = [f"{max(1, round(abs(v)))} degree{'s' * (abs(v) >= 1.5)} {s[int(v < 0)]}" for v, s in ((d, ("to the left", "to the right")), (e, ("up", "down"))) if abs(v) > least]
        return (" Turn " + ("it" if t else "the phone") + " " + " and ".join(w) + ".") if w else ""


def improve(J, view, when="night", threads=3, leave=()):
    """view: a shot of room.json, or a camera somebody placed: {"pos", "look_at" | "yaw_deg" + "pitch_deg", "lens", "aspect", "subject" | "hero", "preset"?, "moves"?, "dress"?}. Its preset is the light as it is now (none: every lamp as it is in the room).
    leave: kinds of change that are not wanted, for example ("light", "clear") where neither lamps nor things can be moved.
    -> {"now": {"score", "scores", "good": [...], "bad": [...]}, "changes": [{"kind": "phone" | "aim" | "you" | "light" | "clear", "say", "gain", "score"}] (3 at most, in the order to try them; "score" = what the shot is worth after it),
        "shots": [the improved shot], "light_presets": {...}, "note", "when", "aspect", "group"}: write(J, answer) puts the improved shot into J, as with a plan."""
    from . import entry
    B = Better(J, view, when, threads, leave); D = B.D; R, first, f, log = B.run(); num = lambda f: {"score": round(f["total"]), "scores": {"frame": round(f["frame"]), "light": round(f["light"])}}
    if first: good, but = words.reasons(D, first); now = {**num(first), "good": good if first["total"] >= 40 else good[-1:] if first["light"] > 60 else [], "bad": worst(first, but)}
    else: L = D.lights.ask(B.view, B.preset).now; now = {"score": 0, "scores": {"frame": 0, "light": round(L.total)}, "good": [], "bad": [words.cap(R["rejected"] or "you are not in the picture") + "."]}
    out = {"now": now, "changes": [], "shots": [], "light_presets": {}, "when": when, "aspect": B.view["aspect"], "group": None}
    if f is None: return {**out, "note": "No good picture within a step of here: choose one of the planned shots."}
    if not log: return {**out, "note": "Nothing within a step of here makes it clearly better."}
    at = now["score"]
    for kind, _, a, b in log: to = round(b["total"]); out["changes"].append({"kind": kind, "say": B.say(kind, a, f if kind == "light" else b), "gain": to - at, "score": to}); at = to      # the lamps are set last, for the place where you and the phone end up
    f["q"] = D.lights.ask(f["shot"]); kind = terms.SHOTS[f["b"].col[0]]; f["group"] = {"BROLL": "detail", "WS": "wide"}.get(kind, "desk" if kind == "MS" and D.F.at_desk(f["b"].Q)[0] else "talk"); s, p = entry(D, f, set()); name = f"{B.view['name']}, better" if B.view.get("name") else s["name"]; s.update(name=name, preset=name); p["name"] = name
    if B.view.get("dress"): s["dress"] = B.view["dress"] + s["dress"]
    if (m := B.view.get("moves")) and "moves" not in s and s.get("subject"): s["moves"] = m
    return {**out, "shots": [s], "light_presets": {name: p}, "note": f"From {now['score']} to {round(f['total'])} points."}


def worst(f, but):
    """What spoils it most, frame and light, in plain words."""
    out = [words.cap(t.split(":")[0].rstrip(".")) + "." for t in f["setup"].faults()[:2] if f["light"] < 85] + ([words.cap(f["R"]["fix"][0].split(":")[0].rstrip(".")) + "."] if f["R"]["fix"] and f["frame"] < 90 else []); return list(dict.fromkeys(([but] if but else []) + out))[:3]
