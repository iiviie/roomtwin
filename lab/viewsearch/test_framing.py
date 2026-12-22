"""pytest: closed-form framing puts things where it says, and all renderers agree."""
import math
import numpy as np
from framing import *


def test_aim_exact():
    r = np.random.default_rng(0)
    worst = 0
    for _ in range(5000):
        tu, tv = half_tans(r.choice(LENSES), r.choice(ASPECTS))
        C, P = r.uniform([0, .3, 0], [4, 2.2, 4]), r.uniform([0, .9, 0], [4, 1.8, 4])
        if math.hypot(*(C - P)[[0, 2]]) < .5: continue
        u, v = r.uniform(-.8, .8, 2)
        yaw, pitch, z, ok = aim(*C, *P, u, v, tu, tv)
        if not ok:                                   # only possible for near-vertical views
            assert abs(P[1] - C[1]) > .6 * np.linalg.norm(P - C); continue
        uu, vv, zz = project(C, yaw, pitch, tu, tv, P)
        worst = max(worst, abs(uu - u), abs(vv - v), abs(zz - z))
    assert worst < 1e-9, worst


def test_distance_two_heights():
    r = np.random.default_rng(1)
    e0 = e1 = 0; off = []
    for _ in range(2000):
        tu, tv = half_tans(r.choice(LENSES), r.choice(ASPECTS))
        top, bot = 1.72, r.uniform(.8, 1.35)
        cy = r.uniform(.8, 1.9)
        for u in (0., 1 / 3):
            D = distance_two_heights(top - bot, (top + bot) / 2, cy, .75, -1., tv, u, tu)
            if D is None or D < .5: continue
            yaw, pitch, _, _ = aim(0, cy, 0, 0, top, D, u, .75, tu, tv)
            _, v2, _ = project((0, cy, 0), yaw, pitch, tu, tv, (0, bot, D))
            if u == 0: e0 = max(e0, abs(v2 + 1))
            else:
                off.append(abs(v2 + 1))
                D = distance_exact(top, bot, cy, .75, -1., tu, tv, u)
                yaw, pitch, _, _ = aim(0, cy, 0, 0, top, D, u, .75, tu, tv)
                e1 = max(e1, abs(project((0, cy, 0), yaw, pitch, tu, tv, (0, bot, D))[1] + 1))
    assert e0 < 1e-9 and e1 < 1e-6, (e0, e1)
    print("off-centre closed-form v error (half-heights): median", np.median(off), "max", max(off))


def test_two_anchor():
    r = np.random.default_rng(2)
    n = 0
    for _ in range(3000):
        tu, tv = half_tans(r.choice(LENSES), 16 / 9)
        S, O = r.uniform(0, 4, 2), r.uniform(0, 4, 2)
        us, uo = r.choice([(-1 / 3, .4), (1 / 3, -.4)])
        for C in two_anchor_spots(S, O, r.uniform(.7, 3), us, uo, tu):
            yaw, pitch, _, _ = aim(C[0], 1.5, C[1], S[0], 1.5, S[1], us, 0., tu, tv)
            u2, _, z2 = project((C[0], 1.5, C[1]), yaw, pitch, tu, tv, (O[0], 1.5, O[1]))
            assert z2 > 0 and abs(u2 - uo) < 1e-6
            n += 1
    assert n > 500
