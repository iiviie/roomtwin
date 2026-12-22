import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "methods", "research_lighting"))
from lightlab import Box, Head, Light, REG, Room, features, rect, rect_irradiance  # noqa: E402


def setup():
    room = Room((0, 0, 0), (4, 2.8, 3), .7, .3, .7, [Box((3.5, 0, 0), (4, 1, 1), .3, "b")], .5)
    return room, Head((2, 1.2, 1.5), (0, 0, 1), room)


def test_closed_form_matches_samples_and_light_adds_up():
    room, head = setup()
    a = Light("a", rect((2, 1.5, 2.9), (0, 0, -1), .6, .4), 500, 5000, axis=(0, 0, -1))
    c = np.array([[1.7, 1.3, 2.9], [2.3, 1.3, 2.9], [2.3, 1.7, 2.9], [1.7, 1.7, 2.9]])
    p, n = np.array([2, 1.2, 1.5]), np.array([0, 0, 1.0])
    L = 500 / np.pi / .24
    assert abs(rect_irradiance(c, L, p, n) / a.E(p[None], n[None], room)[0] - 1) < .01
    f1 = features(a, head, room)["face"]; a.lm, a._B = 1000, None
    assert np.allclose(features(a, head, room)["face"], 2 * f1, rtol=1e-6)


def test_ceiling_light_leaves_eyes_dark_and_room_conserves_light():
    room, head = setup()
    top = Light("t", [[2, 2.7, 1.55]], 1000, 4000, axis=(0, -1, 0)); F = features(top, head, room)
    d = dict(zip(REG, F["direct"])); assert d["eye_left"] < .05 * d["forehead"]
    B = room.bounce(np.ones(len(room.C)) * 1000 / room.A.sum())           # leaving = absorbed + ... : sum((1-rho)/rho * B * A) = lamp flux
    assert abs(((1 - room.rho) / room.rho * B * room.A).sum() / 1000 - 1) < .05
