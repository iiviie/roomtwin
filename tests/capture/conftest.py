"""The invented demo room with 14 known cameras (render_demo.py), and corner readings computed from both: ground truth."""
import json
from pathlib import Path

import numpy as np
import pytest

from roomtwin import spec
from roomtwin.capture import tasks as T
from roomtwin.views import ROOT, View

HERE = Path(__file__).parent


def demo_views(session=lambda i: 0):
    return {c["name"]: View(c["name"], Path("none"), np.array(c["K"]), np.array(c["R"]), np.array(c["t"]), c["width"], c["height"], session(i), Path("none"))
            for i, c in enumerate(json.loads((HERE / "demo_cams.json").read_text()))}


def true_point(o, at):
    """Room position of a point given as fractions of the object's size."""
    w, h, d = spec.size_of(o)
    dx, dz = spec.yaw_xz(o.get("yaw_deg", 0), at[0] * w, at[2] * d)
    return np.array(o["pos"]) + [dx, at[1] * h, dz]


def true_at(kind, name):
    """`at` of a point, with the free coordinates filled in for the two kinds whose real shape we know (legs 3 % inside, plinth 4 %)."""
    at = T.KINDS[kind].points[name].at
    if kind == "desk" and name.startswith("foot_"):
        return (-.47 if name.endswith("left") else .47, 0, .47 if "front" in name else -.47)
    if kind == "wardrobe" and name.startswith("bottom_"):
        return (at[0], .04, at[2])
    return None if at is None or None in at else at


def perfect_answers(J, views, noise=0.0, seed=0):
    """What a reader with perfect eyes (plus noise, sheet units) would write. Covered corners are given too."""
    rng, out = np.random.default_rng(seed), []
    for o in J["objects"]:
        if o["kind"] in ("cable", "mug"):
            continue
        K, boxes, points = T.KINDS[o["kind"]], {}, {}
        for n, v in views.items():
            named = {}
            for name, p in K.points.items():
                if (at := true_at(o["kind"], name)) is None:
                    continue
                px, z = v.project(true_point(o, at))
                if z[0] > .1 and v.in_frame(px, z)[0]:
                    named[name] = [round(float(q), 1) for q in px[0] / T.unit(v) + rng.normal(0, noise, 2)]
            if len(named) >= 3:
                xy = np.array(list(named.values()))
                w, h = (s / T.unit(v) for s in v.size)
                boxes[n] = [float(max(0, xy[:, 0].min() - 10)), float(max(0, xy[:, 1].min() - 10)), float(min(w, xy[:, 0].max() + 10)), float(min(h, xy[:, 1].max() + 10))]
                points[n] = named
        if boxes:
            out.append(dict(id=o["id"], kind=o["kind"], name=o["name"], on=o.get("on") or "floor", movable=False, tags=[], attrs={}, boxes=boxes, points=points))
    ids = {o["id"] for o in out}
    for o in out:
        o["on"] = o["on"] if o["on"] in ids | {"floor"} else "floor"
    return {"schema": T.SCHEMA, "read_by": "test", "objects": out}


@pytest.fixture(scope="session")
def demo():
    return spec.load(ROOT / "rooms/demo/room.json")


@pytest.fixture
def views():
    return demo_views()
