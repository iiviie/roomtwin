"""The whole step on the invented demo room: its photos were read by eye from the task sheets (tests/capture/demo_answers.json), the truth is known."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from roomtwin import spec
from roomtwin.fit import fit
from roomtwin.views import ROOT

from capture.conftest import demo_views          # tests/capture: the true cameras

SAME = {"poster_1": "poster", "poster_2": "poster2", "curtain_left": "curtain_l", "curtain_right": "curtain_r"}


@pytest.fixture(scope="module")
def rooms():
    D = spec.load(ROOT / "rooms/demo/room.json"); A = json.loads((Path(__file__).parents[1] / "capture/demo_answers.json").read_text())
    return fit({"schema": spec.SCHEMA, "room": {k: v for k, v in D["room"].items() if k != "openings"}}, A, demo_views()), D


def test_places_and_sizes_against_the_truth(rooms):
    J, D = rooms; T = {o["id"]: o for o in D["objects"] + D["lights"]}; pos, size, seen = [], [], 0
    for o in J["objects"] + J["lights"]:
        t = T[SAME.get(o["id"], o["id"])]; far = 100 * np.linalg.norm(np.subtract(o["pos"], t["pos"])); pos.append(far)
        assert far < (7 if o["kind"] == "plant" else 4), (o["id"], far)
        if o["kind"] not in ("mug", "plant"):
            assert abs(math.remainder(o.get("yaw_deg", 0) - t.get("yaw_deg", 0), 360)) < 3, o["id"]
        if o["kind"] in ("desk", "shelf", "wardrobe", "monitor", "laptop", "frame", "curtain"):
            size += list(np.abs(100 * np.subtract(o["size"], spec.size_of(t)))[:2]); seen += 1
    assert seen == 10 and np.median(pos) < .8 and np.median(size) < .5 and np.percentile(size, 90) < 2      # cm
    assert spec.validate(J) == []


def test_openings_against_the_truth(rooms):
    for a, b in zip(sorted(rooms[0]["room"]["openings"], key=lambda o: o["kind"]), sorted(rooms[1]["room"]["openings"], key=lambda o: o["kind"])):
        assert a["wall"] == b["wall"] and np.allclose([a[k] for k in ("s0", "s1", "y0", "y1")], [b[k] for k in ("s0", "s1", "y0", "y1")], atol=.03)
