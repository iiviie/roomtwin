"""The fit finds known objects again, from clicks with the noise of a careful reader (0.7 sheet units)."""
import math
import numpy as np
import pytest

from roomtwin import spec
from roomtwin.fit.models import MODELS
from roomtwin.fit.solve import fit_object, flip, top_of

from .conftest import read

BOXY = dict(w=.8, h=.7, d=.45)
START = lambda k, **kw: {**{n: q[0] for n, q in MODELS[k].unknown.items()}, **BOXY, **kw}


def near(e, pos, yaw=None, size=None, cm=1., deg=1.):
    assert np.linalg.norm(np.subtract(e["pos"], pos)) < cm / 100, (e["pos"], pos, e["evidence"])
    if yaw is not None:
        assert abs(math.remainder(e["yaw_deg"] - yaw, 360)) < deg, e["yaw_deg"]
    if size is not None:
        assert np.abs(np.subtract(e["size"], size)).max() < cm / 100, (e["size"], size)


@pytest.mark.parametrize("kind,kw", [("cabinet", {}), ("shelf", {}), ("suitcase", {}), ("box", {}), ("rounded_box", {}), ("purifier", {}), ("mattress", dict(h=.12)), ("column", {}),
                                     ("table", {}), ("desk", dict(side=1, ped=.3, w=1.2)), ("wardrobe", dict(ml=-.2, mr=.1, mb=.2, mt=.6, over=.02, foot=.03)),
                                     ("bed", dict(lie_h=.4)), ("sofa", {}), ("chair", {}), ("office_chair", {}), ("laptop", dict(w=.31, d=.22, h=.22 * math.cos(math.radians(15))))])
def test_furniture_on_the_floor(kind, kw, J, views, rng):
    p = START(kind, **kw); pos = (.2, 0., -.7); a = read(kind, p, (*pos, 24.), views, J, rng, attrs={"pedestal": {"side": "right"}} if kind == "desk" else {})
    e, P = fit_object(a, J, views, {})
    near(e, pos, 24., (p["w"], p["h"], p["d"]), cm=1.5 if kind not in ("chair", "office_chair") else 4, deg=1.5)
    assert e["evidence"]["px"] < 1.5 and P.leave_one_out() < 4
    if kind == "desk":
        assert e["pedestal"]["side"] == "right" and abs(e["pedestal"]["w"] - .3) < .01
    if kind == "wardrobe":
        assert np.allclose(e["mirror"], [-.2, .2, .1, .6], atol=.01)


@pytest.mark.parametrize("kind", ["clutter", "mug", "stool", "plant", "blob"])
def test_round_things_from_their_outline(kind, J, views, rng):
    p = START(kind, w=.2, d=.2, h=.3); e, _ = fit_object(read(kind, p, (.1, 0., -.8, 0.), views, J, rng), J, views, {})
    near(e, (.1, 0., -.8), None, (.2, .3, .2), cm=1.5 if kind in ("clutter", "mug", "stool") else 7)


def test_one_photo_is_enough_when_the_support_is_known(J, views, rng):
    desk = {"id": "desk", "kind": "desk", "pos": [0, 0, -1.], "size": [1.4, .74, .7]}
    p = START("clutter", w=.07, d=.07, h=.2); a = read("clutter", p, (.3, .74, -.9, 0.), views, J, rng, photos=["A1"], on="desk")
    e, _ = fit_object(a, J, views, {"desk": desk})
    near(e, (.3, .74, -.9), None, (.07, .2, .07), cm=1.2); assert e["on"] == "desk"


@pytest.mark.parametrize("kind", ["frame", "wall_plate", "note_grid", "panel", "curtain"])
def test_on_a_wall(kind, J, views, rng):
    p = START(kind, w=.5, h=.4, d=.02); pos, yaw = spec.on_wall(J, 0, 1.3, 1.1, .01 + MODELS[kind].off[0]); a = read(kind, p, (*pos, yaw), views, J, rng, on="wall")
    e, _ = fit_object(a, J, views, {}); near(e, pos, yaw, cm=2 if kind != "curtain" else 3); assert abs(e["size"][0] - .5) < .01 and abs(e["size"][1] - .4) < .01
    e1, _ = fit_object({**a, "points": {"A1": a["points"]["A1"]}, "boxes": {"A1": [0, 0, 1, 1]}}, J, views, {}); near(e1, pos, yaw, cm=3 if kind != "curtain" else 6)


def test_door_and_window_become_openings(J, views, rng):
    pos, yaw = spec.on_wall(J, 0, 1.5, 0.); a = read("door", dict(w=.8, h=2., d=.001), (*pos, yaw), views, J, rng, on="wall")
    e, _ = fit_object(a, J, views, {}); assert e["wall"] == 0 and np.allclose([e["s0"], e["s1"], e["y1"]], [1.1, 1.9, 2.], atol=.01) and e["y0"] == 0


def test_lamps(J, views, rng):
    p = dict(w=.3, h=1.5, d=.3, tilt=30., head_z=.02, hub_h=.4, leg_r=.33); e, _ = fit_object(read("ring", p, (.5, 0., -.6, 200.), views, J, rng), J, views, {})
    near(e, (.5, 0., -.6), 200., cm=2.5, deg=4); assert abs(e["tilt_deg"] - 30) < 4 and abs(e["size"][1] - 1.5) < .01 and "lumens" not in e
    p = dict(w=.16, h=.42, d=.3, neck=-.1); e, _ = fit_object(read("lamp", p, (.1, 0., -.6, 70.), views, J, rng), J, views, {}); near(e, (.1, 0., -.6), 70., cm=2, deg=4)
    pos, yaw = spec.on_wall(J, 0, 2., 1.2, .03); e, _ = fit_object(read("tube", dict(w=1.1, h=.04, d=.0), (*pos, yaw), views, J, rng, on="wall"), J, views, {}); near(e, pos, yaw, cm=3); assert abs(e["length"] - 1.1) < .01


def test_monitor_and_what_stands_on_it(J, views, rng):
    desk = {"id": "desk", "kind": "desk", "pos": [0, 0, -1.], "size": [1.4, .74, .7]}
    p = dict(w=.7, h=.46, d=.2, panel=.4, foot_z=0.); e, _ = fit_object(read("monitor", p, (0., .74, -1.2, 3.), views, J, rng, on="desk", names=[f"panel_{v}_{s}" for v in ("top", "bottom") for s in ("left", "right")]), J, views, {"desk": desk})
    near(e, (0., .74, -1.2), 3., cm=1.5); assert abs(e["panel_h"] - .4) < .01 and top_of(e) == pytest.approx(1.2, abs=.01)


def test_fan_under_the_ceiling(J, views, rng):
    up = {k: v for k, v in views.items()}; at = (0, 2.4, 0)
    from .conftest import camera
    up = {n: camera(n, v.C, at, v.session) for n, v in up.items()}
    p = dict(w=1.1, h=.35, d=1.1, blades=3, up=0.); e, _ = fit_object(read("fan", p, (.1, 2.7, .2, 40.), up, J, rng, on="ceiling"), J, up, {})
    assert np.allclose(e["pos"], [.1, 2.7, .2], atol=.02) and abs(e["size"][0] - 1.1) < .02 and min(abs(math.remainder(e["yaw_deg"] - 40, 120)), 9) < 2


def test_movable_things_get_one_pose_per_session(J, views, rng):
    p = START("rounded_box", w=.25, h=.5, d=.2); a = read("rounded_box", p, {"A": (.2, 0, -.7, 10.), "B": (-.5, 0, -.4, 80.)}, views, J, rng, movable=True)
    e, _ = fit_object(a, J, views, {})
    near({**e, **e["sessions"]["A"]}, (.2, 0, -.7), 10., (.25, .5, .2)); near({**e, **e["sessions"]["B"]}, (-.5, 0, -.4), 80.)
    a = read("rounded_box", p, (.2, 0, -.7, 10.), views, J, rng, movable=True); e, _ = fit_object(a, J, views, {}); assert "sessions" not in e, "it did not move"
    a["points"] = {k: v for k, v in a["points"].items() if k[0] == "A"}; e, _ = fit_object(a, J, views, {}); assert e["sessions"]["B"] == {"absent": True}


def test_left_and_right_exchanged_everywhere_is_noticed(J, views, rng):
    a = read("cabinet", START("cabinet"), (.2, 0., -.7, 20.), views, J, rng); good, _ = fit_object(a, J, views, {})
    a["points"] = {v: {flip(n): q for n, q in pts.items()} for v, pts in a["points"].items()}; e, _ = fit_object(a, J, views, {})
    near(e, good["pos"], good["yaw_deg"], good["size"], cm=.5); assert "exchanged" in e["evidence"]["notes"][0]


def test_unseen_sizes_are_marked_as_guesses(J, views, rng):
    a = read("cabinet", START("cabinet"), (.0, 0., -1.2, 0.), views, J, rng, names=["top_front_left", "top_front_right", "bottom_front_left", "bottom_front_right"])
    e, _ = fit_object(a, J, views, {}); assert e["evidence"]["guessed"] == ["depth"] and abs(e["size"][0] - .8) < .01
    e, _ = fit_object({**a, "against_wall": True}, J, views, {}); back = e["pos"][2] - e["size"][2] / 2; assert abs(back + 1.48) < .04      # the wall tells the depth


def test_wire(J, views, rng):
    X = [[-.5, .02, -.6], [0, .02, -.8], [.4, .3, -.9]]
    a = {"id": "w", "kind": "string_lights", "on": "floor", "points": {n: {f"p{i + 1}": list(v.project(q)[0][0] / (4000 / 1536)) for i, q in enumerate(X)} for n, v in views.items()}}
    e, _ = fit_object(a, J, views, {}); assert np.allclose(e["points"], X, atol=.002)
    a["points"] = {"A1": {k: v for k, v in a["points"]["A1"].items() if k != "p3"}}; e, _ = fit_object(a, J, views, {}); assert np.allclose(e["points"], [[-.5, 0, -.6], [0, 0, -.8]], atol=.05)
