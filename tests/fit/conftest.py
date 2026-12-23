"""An invented room seen by the real cameras' poses: every kind of object is placed somewhere, its points are projected, and the fit has to find it again."""
import math
import numpy as np
import pytest

from roomtwin import spec
from roomtwin.capture import tasks as T
from roomtwin.fit.models import MODELS, Circle, Rim, Side
from roomtwin.fit.solve import Problem
from roomtwin.views import View

W, H = 3000, 4000


def camera(name, C, at, session=0, f=2900.):
    C, at = np.array(C, float), np.array(at, float); z = at - C; z /= np.linalg.norm(z); x = np.cross(z, [0, 1, 0]); x /= np.linalg.norm(x); y = np.cross(z, x)
    R = np.stack([x, y, z]); return View(name, None, np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.]]), R, -R @ C, W, H, session, __import__("pathlib").Path("/nowhere"))


@pytest.fixture(scope="session")
def J():
    return {"schema": spec.SCHEMA, "room": {"polygon_xz": [[-2, -1.5], [2, -1.5], [2, 1.5], [-2, 1.5]], "height": 2.7}, "objects": [], "lights": []}


@pytest.fixture(scope="session")
def views():
    at = (0, .7, -.9)
    v = [camera("A1", (1.4, 1.6, 1.3), at), camera("A2", (-1.3, 1.5, 1.2), at), camera("A3", (.2, 1.9, 1.4), at),
         camera("B1", (1.2, 1.5, 1.35), at, 1), camera("B2", (-1.1, 1.8, 1.0), at, 1)]
    return {q.name: q for q in v}


def read(kind, p, poses, views, J, rng, noise=.7, names=None, photos=None, on="floor", **answer):
    """An answers entry as a careful reader would give it: poses = {session: (x, y, z, yaw_deg)}."""
    a = {"id": "it", "kind": kind, "on": on, "boxes": {}, "points": {}, **answer}
    for n, v in views.items():
        if photos and n not in photos:
            continue
        g = "ABCDEFGH"[v.session]; x, y, z, yaw = poses.get(g, poses.get("*")) if isinstance(poses, dict) else poses
        t = (np.array([x, y, z]), math.cos(math.radians(yaw)), math.sin(math.radians(yaw))); out = {}
        pose = t
        for m, L in MODELS[kind].points(p).items():
            t = pose
            if (names and m not in names) or m not in T.KINDS[kind].points:
                continue
            if isinstance(L, Circle):
                i = int(m[-1]); L = (L.r * math.sin(2.1 * i), L.y, L.r * math.cos(2.1 * i))
            elif isinstance(L, (Rim, Side)):                       # drawn, not taken from the code under test: the outermost of many surface points
                b = np.linspace(0, 2 * np.pi, 721); ring = [Problem._world((L.rx * math.cos(w), (1. if isinstance(L, Rim) else .5) * L.h, L.rz * math.sin(w)), *t) for w in b]; px, _ = v.project(ring)
                L = ring[int(np.argmin(px[:, 1]) if isinstance(L, Rim) else np.argmin(px[:, 0]) if L.sign < 0 else np.argmax(px[:, 0]))]; t = (np.zeros(3), 1., 0.)
            px, d = v.project(Problem._world(L, *t))
            if v.in_frame(px, d)[0]:
                out[m] = [float(c) for c in px[0] / T.unit(v) + rng.normal(0, noise, 2)]
        if out:
            a["points"][n] = out; a["boxes"][n] = [0, 0, 1, 1]
    return a


@pytest.fixture
def rng():
    return np.random.default_rng(4)
