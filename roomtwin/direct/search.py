"""Finds shots by what they are worth in the end: frame and light together, after the few chores that are worth it. docs/direct.md has the reasons.

  1 frames   the shot search (compose) in a room whose clutter is gone and with a good light beside the phone taken for granted
  2 light    for the best few hundred frames: every mix of the lamps x every place of the movable light, frame and light weighed together
  3 chores   the room as it is comes back; a chore is asked for only when it brings enough, three at most
  4 exact    the finalists: moved a little to where they are best, light searched again in full, then both scores from the finished room.json
"""
import time
import numpy as np
from .. import light, spec
from ..compose import search as cs, terms, view, words as cw
from ..compose.fast import OUT_T, evaluate
from ..compose.spots import QT
from . import GROUPS, clear, words
from .lights import Lights
from .rate import light_of

SHARE = {"talk": 3, "desk": 1, "wide": 1, "detail": 1}                 # of six shots, when no group is asked for
KEY = 220., 50.                                    # lux on the face and in the room of the good light the first step takes for granted
LOOK = {"talk": 100, "desk": 50, "wide": 70, "detail": 24}            # frames per group that go to step 2
LAST = {"talk": 7, "desk": 3, "wide": 5, "detail": 3}                 # finalists; wide pictures more, because in many of them no place is left for the ring light, and only the exact search sees that
MOOD = 15.                                         # points a glowing small lamp may cost when mixes of lamps are compared: nobody knows the lamps better than to a few points, and side by side the darker room with the lamp glowing looked better every time (docs/direct.md)
IDEAS = 10.                                        # points between a picture that an idea carries and one with none, when faultless frames compete for a place in the plan; the score itself may not say it so loudly (compose/terms.py: STAKE)
AGAIN = 5.                                         # points a second picture of the same kind (standing or sitting, before the same wall) must be better by
POOR = 60                                          # nobody is sent to set up a shot below this


def worth(frame, lit):
    """What a shot is worth: both have to be good, so a fine frame in bad light is a bad shot."""
    return np.sqrt(np.maximum(frame, 0) * np.maximum(lit, 0))


def lead(L, group):
    """The list opens with a picture of you; one of things is an extra, however good it is."""
    i = next((i for i, f in enumerate(L) if group(f) != "detail"), 0); return L[i:i + 1] + L[:i] + L[i + 1:]


#            first look per kind, polish (seeds, difference, rounds, shakes), last two numbers unused: compose/search.py
PLAN = 8000, ((140, .4, 4, 16), (60, .45, 6, 24)), 0, 0


class Director:
    def __init__(self, J, when="night", aspect="16:9", wish=None, threads=3, group=None, seed=0, subject=None):
        self.J = {**spec.by_hand(J), "shots": []}
        self.group, self.aspect, self.seed = group, aspect, seed; self.lights = Lights(light.prepare(self.J), when); self.when = when; self.chores = clear.chores(self.J); wish = {**({"seat": "desk"} if group == "desk" else {}), **(wish or {})}
        glow = {i: float(self.lights.lab.by_id[i]["kind"] in ("lamp", "fairy", "pendant")) for i in self.lights.fixed}; every = [i for c in self.chores for i in c["ids"]]
        self.F = cs.Search(self.J, aspect, subject, wish, self.lights.preset(glow), threads, key=KEY, gone=every); self.S = self.F.S; self.wish = wish; self.masks = [clear.boxes_of(self.S, c) for c in self.chores]

    # ---- 1

    def frames(self, plan=PLAN):
        """Good frames of two rooms: the one where every chore is done, which shows what is possible, and the one as it is now, which costs nobody any work."""
        F = self.F; F.warm(); kinds = tuple(dict.fromkeys(s for g in ([self.group] if self.group else GROUPS) for s in GROUPS[g])); pools = [cs.candidates(F, kinds, plan, self.seed)]; spots, C, gone = F.places.S_, F.places.C, self.S.hidden
        if self.chores:
            F.A = self.S.hide(()).A; q = np.zeros(cs.NQ); ok = []
            for x, z, t in spots: q[[cs.QX, cs.QZ, QT]] = x, z, t; ok.append(cs.spots.person_fits(F.A, F.G, q, int(t)))
            F.places.S_ = np.ascontiguousarray(spots[np.array(ok, bool)]); F.places.C = np.ascontiguousarray(C[[cs.spots.phone_fits(F.A, F.stands, F.A.chair0, *p) > 0 for p in C]]) if len(C) else C
            if len(F.places.S_): pools.append(cs.candidates(F, kinds, plan, self.seed + 1))
            F.places.S_, F.places.C, F.A = spots, C, self.S.hide(gone).A
        F.allowed = np.ones(4, bool); out, self.groups = [], []
        for a in pools:
            if a is None or not len(a): continue
            mine = np.where(a.col == terms.BROLL, "detail", np.where(a.col == 3, "wide", np.where((a.col == 2) & F.at_desk(a.Q), "desk", "talk")))
            for g in ([self.group] if self.group else GROUPS):
                i = np.flatnonzero(mine == g)
                if len(i): i = i[cs.pick(a[i], LOOK[g] * (2 if self.group else 1) // len(pools), .3, 20000)]; out.append(a[i]); self.groups += [g] * len(i)
        self.groups = np.array(self.groups); return cs.Pool.cat(out) if out else None

    # ---- 2

    def shot(self, b, i):
        """Candidate i as camera and person of room.json, without words."""
        return cw.bare(self.F, b.Q[i], b.P[i], terms.SHOTS[b.col[i]])

    def lit(self, a):
        """For every frame the best mix of lamps. -> frame scores, light scores (frames,), number of the mix"""
        F, L = self.F, self.lights; frame = np.zeros((len(L.combos), len(a))); lit, work, glow = np.zeros_like(frame), np.zeros_like(frame), np.zeros_like(frame)
        for k, c in enumerate(L.combos): F.A = self.S.relight(L.preset(c), KEY).A; o = evaluate(F.A, a.P, F.allowed, *F.small)[0]; frame[k], glow[k] = o[:, 0], o[:, OUT_T + terms.LAMPS]
        for i in range(len(a)): lit[:, i], _, work[:, i] = L.best(L.ask(self.shot(a, i)[0]))
        work -= MOOD * glow; t = worth(frame, lit) - work; k = t.argmax(0); i = np.arange(len(a)); self.table = frame, lit, MOOD * glow; return frame[k, i], lit[k, i], k

    # ---- 3

    def without(self, gone):
        """The arrays with chores `gone` done and everything else as it is now."""
        S = self.S; out = np.any([self.masks[j] for j in gone], axis=0) if len(gone) else np.zeros(len(S.owner), bool); B = S._all.copy(); B[out, 1] = -50.; B[out, 3:6] = 1e-3; return S.A._replace(boxes=B, hero_box=np.ascontiguousarray(S.hero_box0 & ~out))

    def tidy(self, a, i, lit):
        """Which chores this frame needs, and which are worth it. -> (chores, frame score with them done), None when it needs too many"""
        F, C = self.F, self.chores; q = a.Q[i]; rate = lambda gone: float(self.look(gone, a.P[i])[0]); every = list(range(len(C))); do = [] if not C else self.blocked(q)
        if do is None or len(do) > clear.MOST: return None
        now, best = rate(do), rate(every)
        while len(do) < clear.MOST and worth(best, lit) - worth(now, lit) > clear.GAIN:
            s = [(worth(v := rate(do + [j]), lit) - worth(now, lit) - clear.GAIN * C[j]["work"], j, v) for j in every if j not in do]
            if not s or max(s)[0] < 0:
                two = max(((worth(v := rate(do + [j, l]), lit) - worth(now, lit) - clear.GAIN * (C[j]["work"] + C[l]["work"]), (j, l), v) for n, (_, j, _) in enumerate(sorted(s)[-4:]) for _, l, _ in sorted(s)[-4:][n + 1:]), default=(-1,)) if len(do) < clear.MOST - 1 else (-1,)
                if two[0] < 0: break               # two things that only help together: the clothes on the bean bag, and the bean bag
                do, now = do + list(two[1]), two[2]; continue
            _, j, now = max(s); do = do + [j]
        return do, now, terms.interest(self.look(do, a.P[i])[OUT_T:OUT_T + terms.NT].astype(float), int(a.col[i]))

    def look(self, gone, P): return evaluate(self.without(gone), P[None].copy(), self.F.allowed, *self.F.big)[0][0]

    def blocked(self, q):
        ok = lambda gone: bool(cs.spots.feasible_many(self.without(gone), self.F.G, self.F.L._replace(turn=1.6, busy=1, u0=0., u1=1.), self.F.stands, q[None].copy())[0]); every = range(len(self.chores))
        return [] if ok([]) else None if not ok(list(every)) else [j for j in every if not ok([l for l in every if l != j])]

    # ---- 4

    def finish(self, a, i, k, do):
        """One finalist: moved to where it is best, the light searched again in full. -> as `exact`, or None when it does not hold"""
        F, L = self.F, self.lights; self.S.relight(L.preset(L.combos[k]), KEY); F.A = self.without(do); b, steady = cs.settle(F, a[np.array([i])], 24); q = L.ask(self.shot(b, 0)[0]); s, setup, work = L.best(q, True)
        k = int(np.argmax(worth(self.table[0][:, i], s) - work + self.table[2][:, i])); f = self.exact(b, float(steady[0]), do, q, setup(k))
        if f: f.update(k=k, rank=f["total"] - .5 * max(0., f["frame"] - f["steady"] - 4) - clear.GAIN * sum(self.chores[j]["work"] for j in do) / 2 - float(work[k]) + IDEAS * f["interest"])
        return f

    def exact(self, b, steady, do, q, setup, preset=None):
        """Both scores from the finished room.json. b: one candidate, q: the light search for it, setup: its light (preset: how it is called when room.json has it) -> dict(shot, setup, R = score_view with parts, frame, light, total, ...)"""
        shot, lab, dist = self.shot(b, 0); shot.update(preset=preset or "this", dress=self.dress(shot, b.P[0], do, setup)); J = {**self.J, "light_presets": {**self.J["light_presets"], **({} if preset else {"this": setup.preset()})}}; R = view.score_view(J, shot, parts=True)
        if R["rejected"]: return None
        T = np.array([R["terms"].get(n, 0.) for n in terms.NAMES]); lit = max(setup.total - self.lights.mirrored(setup), 0.); return dict(shot=shot, setup=setup, q=q, R=R, J=J, frame=R["total"], light=lit, total=float(worth(R["total"], lit)), steady=steady, b=b, lab=lab, dist=dist, do=do, A=self.F.A, interest=terms.interest(T, int(b.col[0])))

    def dress(self, shot, V, do, setup):
        """The chores as entries of the shot: only what the picture shows or what is in the way."""
        if not do: return []
        out = []; J = self.J; A = self.without([]); ids, *_ = view.render(A, V, *view.frame_size(V[view.TU], V[view.TV])); seen = set(np.unique(A.group[ids])); cam = setup.cam; place = {o["id"]: np.array(o.get("points") or [o["pos"]], float) for o in J["objects"]}; me = shot.get("subject")
        for j in do:
            c = self.chores[j]
            if c["do"] == "take_away":
                show = [i for i in c["ids"] if self.S.gid.get(i) in seen or cam.sees(place[i], 1.1).any() or any(self.S.gid.get(r) in seen for r in spec.riders(J, i))]; out += [{"id": i, "do": "take_away", "why": c["say"]} for i in (show or c["ids"])]
            else:
                o = next(o for o in J["objects"] if o["id"] == c["ids"][0]); K = spec.with_dress({**J, "lights": []}, [d for d in out] + [{"id": i, "do": "take_away"} for i in c["ids"][1:]]); away = [(shot["pos"][0], shot["pos"][2], .45)] + ([(me["pos"][0], me["pos"][2], .5)] if me else []) + [(e["pos"][0], e["pos"][2], .4) for e, w in zip(setup.entries, setup.w) if w > 0 and e["kind"] == "ring"]
                at = clear.free_spot(K, o, away, lambda p: cam.sees(p, 1.05)); out.append({"id": o["id"], "do": "move", "pos": [round(at[0], 2), o["pos"][1], round(at[1], 2)], "why": c["say"]} if at else {"id": o["id"], "do": "take_away", "why": c["say"]})
                for i in c["ids"][1:]:
                    h = next(o for o in J["objects"] if o["id"] == i); out.append({"id": i, "do": "move", "pos": [round(at[0] + h["pos"][0] - o["pos"][0], 2), h["pos"][1], round(at[1] + h["pos"][2] - o["pos"][2], 2)], "why": c["say"]} if at else {"id": i, "do": "take_away", "why": c["say"]})
        return out

    # ---- all of it

    def run(self, k=6, say=None):
        clock = [time.time()]; tick = lambda t: say and say(f"{t}: {time.time() - clock[0]:.1f} s") or clock.__setitem__(0, time.time())
        a = self.frames(); tick(f"{0 if a is None else len(a)} frames")
        if a is None: return []
        F_, L_, K = self.lit(a); t = worth(F_, L_); tick("light"); share = {self.group: k} if self.group else {g: max(1, round(n * k / 6)) for g, n in SHARE.items()}; rest, rows = {}, []
        for g in dict.fromkeys(self.groups):       # the best of each group, clearly different, go on to the chores
            i = np.flatnonzero(self.groups == g); b = a[i]; b.score = t[i].copy(); i = i[cs.pick(b, 14 * share.get(g, 1) + 10, .4)]
            for j in sorted(i, key=lambda j: K[j]):
                if rest.get("k") != K[j]: self.S.relight(self.lights.preset(self.lights.combos[K[j]]), KEY); rest["k"] = K[j]
                r = self.tidy(a, j, L_[j])
                if r: rows.append((worth(r[1], L_[j]) - clear.GAIN * sum(self.chores[c]["work"] for c in r[0]) / 2 + IDEAS * r[2], j, r[0], g))
        tick("chores"); done = []
        for g in share:
            R = [r for r in rows if r[3] == g]
            if not R: continue
            b = a[np.array([r[1] for r in R])]; b.score = np.array([r[0] for r in R]); order = cs.pick(b, LAST[g] if not self.group else 2 * k + 1, .7, None, None if g == "detail" else 2 + share[g])
            for n in order:
                _, j, do, _ = R[n]; f = self.finish(a, j, K[j], do)
                if f and f["total"] > POOR: f["group"] = g; done.append(f)
        tick("exact"); chosen = []; self.found = rows, done
        for g in share:                            # different pictures again, now with the exact numbers
            D = sorted((f for f in done if f["group"] == g), key=lambda f: -f["rank"]); chosen += self.differ(D, share[g], chosen)
        left = sorted((f for f in done if not any(f is c for c in chosen)), key=lambda f: -f["rank"]); chosen += self.differ(left, k - len(chosen), chosen)
        for f in chosen:                           # the light was searched in the room as it is; its number is that of the room as it will be, with the chores done
            if f["shot"]["dress"]: was = f["total"]; f["light"] = light_of(f["J"], f["shot"])[0]; f["total"] = float(worth(f["frame"], f["light"])); f["rank"] += f["total"] - was
        return lead(sorted(chosen, key=lambda f: -f["rank"]), lambda f: f["group"])      # as they were chosen: a picture with an idea before a correct but empty one with two points more

    def differ(self, D, n, have):
        """The n best of the finalists D that are different pictures from each other and from `have`. One more person standing before the same wall has to be better by a few points than somebody on a chair or before another wall."""
        out, D = [], list(D); person = lambda f: f["lab"] and (f["lab"]["pose"] == "standing", int(f["b"].wall[0]))
        while D and len(out) < n:
            f = max(D, key=lambda f: f["rank"] - AGAIN * sum(person(h) == person(f) for h in have + out if h["group"] == f["group"])); D = [d for d in D if d is not f]; b = f["b"]; f.setdefault("title", words.title(self, f))
            same = any(cs.distance(b.sig, b.x, h["b"].sig[0], h["b"].x[0])[0] < 1. or h["title"] == f["title"] for h in have + out); idea = [h for h in have + out if h["group"] == f["group"] and h["b"].wall[0] == b.wall[0] and words.idea(h)[0] == words.idea(f)[0]]
            if not same and len(idea) < 2 and not any(h["shot"]["shot"] == f["shot"]["shot"] and h["lab"]["pose"] == f["lab"]["pose"] for h in idea if h["lab"] and f["lab"]): out.append(f)
        return out
