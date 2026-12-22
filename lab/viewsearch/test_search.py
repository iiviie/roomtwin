"""pytest: look-room sign, bound validity, and exact mode == rendering the whole grid."""
import math
import numpy as np
import numba as nb
from rooms import make_room
from framing import project, aim
from search import *


def test_face_sign():
    """face > 0 turns the nose towards screen right"""
    S, C = np.array([1., 1.6, 1.]), np.array([2.2, 1.5, 2.9])
    yaw, pitch, _, _ = aim(*C, *S, 0., 0., .5, .3)
    faz = math.atan2(C[0] - S[0], C[2] - S[2]) + .4
    nose = S + .1 * np.array([math.sin(faz), 0, math.cos(faz)])
    assert project(C, yaw, pitch, .5, .3, nose)[0] > 0


def test_look_room_prefers_open_side():
    room = make_room(1)
    g = dict(GRID, U=(-1 / 3,), FA=(-.4, .4))
    A = enumerate_all(*candidates(room, g, aspects=(0,)), room.boxes, room.lights * [1, 1, 1, 0, 1], TANS, EYE, WA_T)
    ok = (A > 0).all(-1)
    assert (A[..., 1][ok] > A[..., 0][ok]).all()              # person on the left, nose to the right


def test_exact_equals_full_grid():
    for seed in range(4):
        room = make_room(seed)
        X = candidates(room, GRID)
        A = enumerate_all(*X, room.boxes, room.lights, TANS, EYE, WA_T)
        idx = np.flatnonzero(A.ravel() > 0)
        P = decode(idx, A.shape, *X)
        o = Ctx(room).score(P)
        assert np.abs(o[:, 1] - A.ravel()[idx]).max() < 1e-5
        assert o[:, 2].max() <= WR + 1e-6 and (o[:, 0] <= o[:, 1] + WR + 1e-6).all()
        full = pick(o[:, 0], describe(P, o[:, 4]))
        r = search(room, mode="exact", do_refine=False)
        assert r["info"]["certified"]
        a = np.sort(A.ravel())[::-1]
        print(seed, "feasible", len(idx), "rendered", r["info"]["rendered"], "A at 1/20k/60k", a[0], a[min(20000, len(idx) - 1)], a[min(60000, len(idx) - 1)],
              "full", o[full, 0].round(4), "exact", r["score"].round(4))
        assert np.allclose(r["score"], o[full, 0], atol=1e-6)
