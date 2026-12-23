"""Closed-form framing puts things exactly where it says, and has one definition of the angle of view."""
import math
import numpy as np
from roomtwin.compose import framing as f

LENSES, ASPECTS = (14., 26., 52.), ("16:9", "9:16")


def test_angle_of_view_is_the_phones():
    assert np.isclose(f.half_tans(26, "4:3")[0], 34.614 / 2 / 26, atol=1e-4)                       # EXIF of a real photo: 26 mm on the 4:3 diagonal
    tu, tv = f.half_tans(26, "16:9", 1.1); assert np.isclose(math.degrees(2 * math.atan(tu)), 62, atol=.5) and np.isclose(tu / tv, 16 / 9)     # blender-workflow.md section 4
    assert f.half_tans(26, "9:16", 1.1) == (tv, tu)                                                # the same camera turned upright
    assert np.isclose(f.half_tans(26, "1:1")[0], 34.614 * .75 / 2 / 26, atol=1e-4)                 # squarer than 4:3: the short side is the limit


def test_aim_is_exact():
    r = np.random.default_rng(0); worst = 0
    for _ in range(4000):
        tu, tv = f.half_tans(r.choice(LENSES), r.choice(ASPECTS)); C, P = r.uniform([0, .3, 0], [4, 2.2, 4]), r.uniform([0, .9, 0], [4, 1.8, 4])
        if math.hypot(*(C - P)[[0, 2]]) < .5: continue
        u, v = r.uniform(.1, .9, 2); yaw, pitch, z, ok = f.aim(*C, *P, u, v, tu, tv)
        if not ok: assert abs(P[1] - C[1]) > .6 * np.linalg.norm(P - C); continue                  # only possible for nearly vertical views
        worst = max(worst, *np.abs(np.array(f.project(*C, yaw, pitch, tu, tv, *P)) - [u, v, z]))
    assert worst < 1e-9


def test_screen_directions():
    """u grows to the right, v downwards: a point to the camera's right and above."""
    C, yaw = (0, 1.5, 0), 0.                                                                       # looks along +z, so its right is -x
    u, v, z = f.project(*C, yaw, 0., .6, .34, -.3, 1.8, 2.); assert u > .5 and v < .5 and z == 2


def test_distance_for_a_given_size():
    r = np.random.default_rng(1)
    for _ in range(1500):
        tu, tv = f.half_tans(r.choice(LENSES), r.choice(ASPECTS)); top, bot, cy, u = 1.72, r.uniform(.8, 1.35), r.uniform(.8, 1.9), r.choice([.5, 1 / 3])
        D = f.distance_two_heights(top, bot, cy, .12, 1., tu, tv, u)
        if D is None or D < .5: continue
        yaw, pitch, _, _ = f.aim(0, cy, 0, 0, top, D, u, .12, tu, tv); assert abs(f.project(0, cy, 0, yaw, pitch, tu, tv, 0, bot, D)[1] - 1) < 1e-6


def test_two_anchors():
    r = np.random.default_rng(2); n = 0
    for _ in range(2000):
        tu, tv = f.half_tans(r.choice(LENSES), "16:9"); S, O = r.uniform(0, 4, 2), r.uniform(0, 4, 2); us, uo = [(1 / 3, .7), (2 / 3, .3)][r.integers(2)]
        for C in f.two_anchors(S, O, r.uniform(.7, 3), us, uo, tu):
            yaw, pitch, _, _ = f.aim(C[0], 1.5, C[1], S[0], 1.5, S[1], us, .5, tu, tv); u, _, z = f.project(C[0], 1.5, C[1], yaw, pitch, tu, tv, O[0], 1.5, O[1]); assert z > 0 and abs(u - uo) < 1e-6; n += 1
    assert n > 300


def test_solver_delivers_what_it_was_asked_for():
    for az in (0, 70, -130):
        for t in (0, 30, -30):
            s = f.solve([1, 1.3, 2], az, .31, 26, "16:9", 1.1, turned_deg=t); tu, tv = f.half_tans(26, "16:9", 1.1); eyes = f.project(*s["pos"], s["yaw"], s["pitch"], tu, tv, 1, 1.3, 2)
            crown, chin = f.project(*s["pos"], s["yaw"], s["pitch"], tu, tv, 1, 1.41, 2), f.project(*s["pos"], s["yaw"], s["pitch"], tu, tv, 1, 1.19, 2)
            assert np.isclose(eyes[1], .34) and np.isclose(chin[1] - crown[1], .31, atol=.01) and (eyes[0] < .5 if t > 0 else eyes[0] > .5 if t < 0 else np.isclose(eyes[0], .5))      # a turned person gets space in front
            a = np.array(f.look(s["pos"], s["look_at"])) - (s["yaw"], s["pitch"]); assert np.allclose([math.sin(a[0]), math.cos(a[0]), a[1]], [0, 1, 0])
