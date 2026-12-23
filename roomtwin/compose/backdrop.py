"""Which wall or corner of this room is the best background, and why? For every wall and corner: the best chest-up and waist-up shot that has it
behind the head, judged by the same score as everything else, plus what is on it, how far away from it one can sit, and where the light comes from.

    python -m roomtwin.compose.backdrop rooms/demo/room.json [--aspect 9:16] [--preset NAME] [--sheet out.png]
"""
import math
import numpy as np
from . import search, terms, view, words
from .scene import person_light
from .spots import QX, QZ
from .view import CHAIR, CX, CY, CZ, POSE, PX, PYAW, PZ, YAW

CORNER = math.radians(11)                          # a corner this close behind the head is a corner shot, not a wall shot


def behind(F, a):
    """Per candidate: (wall, -1) or (wall, next wall) when a corner is right behind the head."""
    poly = F.A.poly; out = []
    for p, q, w in zip(a.P, a.Q, a.wall):
        b = math.atan2(p[PX] - p[CX], p[PZ] - p[CZ]); n = len(poly); hit = (int(w), -1)
        for c, pair in ((int(w), ((int(w) - 1) % n, int(w))), ((int(w) + 1) % n, (int(w), (int(w) + 1) % n))):
            if abs(math.remainder(math.atan2(poly[c, 0] - p[CX], poly[c, 1] - p[CZ]) - b, math.tau)) < CORNER: hit = tuple(sorted(pair))
        out.append(hit)
    return out


def light_words(F, V):
    """Where the strongest light on the face comes from."""
    A = F.A; h = A.marks[int(V[POSE]), 4]; x, y, z = V[PX] + math.sin(V[PYAW]) * h[2], h[1], V[PZ] + math.cos(V[PYAW]) * h[2]; lit = np.empty((len(A.lamps), 4)); person_light(A, A.chair0 if V[CHAIR] > 0 else len(A.boxes), x, y, z, lit); ids = [o["id"] for o in F.S.J["lights"]]; per = {}
    for j, l in enumerate(lit):
        e = per.setdefault(ids[A.lamp_id[j]], np.zeros(4)); e[0] += l[0]; e[1:] += l[0] * l[1:]
    if not per or max(v[0] for v in per.values()) < .3 * F.S.bounce: return None, "no lamp shines at you there directly"
    k = max(per, key=lambda k: per[k][0]); d = per[k][1:]; a = abs(math.degrees(math.remainder(math.atan2(d[0], d[2]) - V[PYAW], math.tau))); n = F.S.by_id[k].get("name", k).lower().removesuffix(" light")
    return a < 110, f"light from the {n} reaches your face from the front" if a < 35 else f"light from the {n} reaches your face from the side" if a < 80 else f"light from the {n} only grazes your face from the side" if a < 110 else f"the {n} is behind you, so your face stays dark"


def backdrops(J, aspect="16:9", preset=None, subject=None, threads=4):
    """-> [{"name", "walls": [i] or [i, j], "score", "why": [...], "against": [...], "shot": the best shot there}], best first."""
    F = search.Search(J, aspect, subject, None, preset, threads); F.warm(); kinds = ("MCU", "MS"); a = search.candidates(F, kinds, search.PLANS["normal"]); F.allowed = np.array([s in kinds for s in terms.SHOTS[:4]]); S = F.S
    if a is None: return []
    a = search.Pool.cat([c[search.pick(c, 700, .08)] for w in range(S.n_walls) if len(c := a[a.wall == w])]); key = behind(F, a); out = []
    for k in sorted(set(key)):
        i = np.array([j for j, q in enumerate(key) if q == k]); c = a[i]; best = []
        for col in (1, 2):
            m = np.flatnonzero(c.col == col)
            if len(m): d = c[m[search.pick(c[m], 24, .15)]]; e = F.score(d.Q, F.big); s = np.where(e.score > 0, .3 * e.score + .7 * F.steady(e, 10, F.big), 0); best.append((float(s.max()), e[[int(s.argmax())]]))
        if not best: continue
        top = max(best, key=lambda t: t[0]); V = top[1].P[0]; shot = words.shot(F, top[1].Q[0], V, terms.SHOTS[int(top[1].col[0])], top[0])
        walls = [w for w in k if w >= 0]; things = [words.on_wall(S, w) for w in walls]; own = [[t for t in a if t not in b] or a for a, b in zip(things, things[::-1])]; score = float(np.mean([b[0] for b in best])) if len(best) == 2 else best[0][0] - 5
        name = words.wall_name(S, walls[0]) if len(walls) == 1 else "the corner between " + " and ".join(f"the {t[0]}" if t else f"bare wall {w}" for t, w in zip(own, walls)); why, against = [], []
        nice = [S.name(g) for g, (kind, i_) in enumerate(S.groups) if S.A.nice[g] >= .5 and S.name(g) in sum(things, [])]; bad = [S.name(g) for g in range(len(S.groups)) if S.A.rival[g] >= .3 and S.name(g) in sum(things, [])]
        if nice: why.append(f"{' and '.join(dict.fromkeys(nice[:2]))} give{'s' if len(set(nice[:2])) == 1 else ''} it character")
        elif not sum(things, []): against.append("nothing on it: calm, but bare")
        gap = max(float((np.array([q[QX], q[QZ]]) - S.walls[walls[0]]["A"]) @ S.walls[walls[0]]["n"]) for q, s in zip(c.Q, c.score) if s > c.score.max() - 8)
        (why if gap > 1.3 else against).append(f"you can be up to {gap:.1f} m in front of it" if gap > 1.3 else f"you can only get {gap:.1f} m away from it, so the picture stays flat")
        if len(walls) == 2: why.append("two walls running away behind you give depth")
        ok, t = light_words(F, V); (why if ok else against).append(t)
        if bad: against.append(f"{' and '.join(dict.fromkeys(bad))} on it draw{'s' if len(set(bad)) == 1 else ''} the eye away from you")
        out.append(dict(name=name, walls=walls, score=round(score, 1), why=why, against=against + [f for f in shot["fix"] if len(against) < 2], shot=shot))
    for w in range(S.n_walls):
        if S.walls[w]["L"] > .8 and not any(w in r["walls"] for r in out): out.append(dict(name=words.wall_name(S, w), walls=[w], score=0., why=[], against=["no place for you and the phone with this wall behind you"], shot=None))
    return sorted(out, key=lambda r: -r["score"])


def main():
    import argparse
    from .. import spec
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0]); ap.add_argument("room"); ap.add_argument("--aspect", default="16:9"); ap.add_argument("--preset"); ap.add_argument("--sheet"); a = ap.parse_args(); J = spec.load(a.room); R = backdrops(J, a.aspect, a.preset)
    for i, r in enumerate(R): print(f"{i + 1}. {r['name']}  ({r['score']:.0f})\n     + " + "\n     + ".join(r["why"]) + "".join(f"\n     - {t}" for t in r["against"]) + (f"\n     best shot: {r['shot']['name']}" if r["shot"] else ""))
    if a.sheet: from .sheet import sheet; sheet(J, [dict(r["shot"], name=r["name"]) for r in R[:6] if r["shot"]], a.sheet, title="best shot in front of each background")


if __name__ == "__main__":
    main()
