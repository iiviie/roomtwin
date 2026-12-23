"""Putting a room together from several people's files, and the clean-up of the layout."""
import copy
import json

import numpy as np
import pytest

from roomtwin import spec
from roomtwin.fit import assemble as A, draw, fit, layout
from roomtwin.fit.checks import face_distances

from .conftest import read
from .test_solve import START

FIT = {"source": "fit", "sigma": {"pos": .01, "yaw_deg": .3}}


def scene(J, *objects):
    K = copy.deepcopy(J); K["objects"] = [{**FIT, **o} for o in objects]; return K


def test_supports_are_fitted_before_what_stands_on_them(J, views, rng):
    desk = read("desk", START("desk", side=1, w=1.2, h=.75), (0., 0., -1.1, 0.), views, J, rng); mug = read("mug", START("mug", w=.08, h=.1, d=.08), (.3, .75, -1., 0.), views, J, rng, on="desk")
    K = fit(copy.deepcopy(J), {"objects": [{**mug, "id": "mug"}, {**desk, "id": "desk"}]}, views); by = {o["id"]: o for o in K["objects"]}
    assert [o["id"] for o in K["objects"]] == ["desk", "mug"] and by["mug"]["pos"][1] == by["desk"]["size"][1] and spec.validate(K) == []
    with pytest.raises(SystemExit, match="does not exist"):
        A.order([{"id": "a", "on": "nothing"}])


def test_things_leave_walls_and_each_other(J):
    K = scene(J, {"id": "a", "kind": "cabinet", "pos": [0, 0, -1.28], "size": [.8, .7, .5], "yaw_deg": .3}, {"id": "cup", "kind": "mug", "pos": [0, .7, -1.3], "on": "a"},
              {"id": "b", "kind": "box", "pos": [.63, 0, -1.2], "size": [.5, .5, .4], "sigma": {"pos": .05}})
    assert layout.settle(K) == []; a, cup, b = K["objects"]
    assert a["yaw_deg"] == 0 and a["pos"][2] - .25 == pytest.approx(-1.497, abs=.002) and a["evidence"]["moved_cm"] == pytest.approx(3.3, abs=.2)
    assert cup["pos"][2] == pytest.approx(-1.3 + .033, abs=.002), "what stands on it moves along"
    assert a["pos"][0] == 0 and b["pos"][0] == pytest.approx(.645, abs=.002), "the less certain one gives way, 5 mm may stay"


def test_large_overlaps_and_soft_things_are_only_reported(J):
    K = scene(J, {"id": "a", "kind": "box", "pos": [0, 0, 0], "size": [.5, .5, .5]}, {"id": "b", "kind": "box", "pos": [.2, 0, .1], "size": [.5, .5, .5]}, {"id": "bag", "kind": "blob", "pos": [0, 0, .1]})
    before = copy.deepcopy(K["objects"]); notes = layout.settle(K); assert len(notes) == 1 and "a" in notes[0] and "overlap" in notes[0] and [o["pos"] for o in before] == [o["pos"] for o in K["objects"]]


def test_each_session_is_cleaned_up_on_its_own(J):
    K = scene(J, {"id": "a", "kind": "box", "pos": [0, 0, 0], "size": [.5, .5, .5], "movable": True, "sessions": {"A": {"pos": [0, 0, 0]}, "B": {"pos": [1.77, 0, 0]}}}); layout.settle(K, "AB")
    assert K["objects"][0]["pos"] == [0, 0, 0] and K["objects"][0]["sessions"]["B"]["pos"][0] == pytest.approx(1.747, abs=.002) and K["objects"][0]["sessions"]["A"]["pos"] == [0, 0, 0]


def test_penetration_of_turned_boxes():
    b = lambda x, z, yaw, w=1., d=1., y=.5, h=1.: spec.boxes({"objects": [{"id": "q", "kind": "box", "pos": [x, y - h / 2, z], "size": [w, h, d], "yaw_deg": yaw}]})[0][0]
    assert layout.penetration(b(0, 0, 0), b(1.1, 0, 0)) == (0., None); g, n = layout.penetration(b(0, 0, 0), b(.9, 0, 0)); assert g == pytest.approx(.1) and np.allclose(n, [-1, 0])
    assert layout.penetration(b(0, 0, 0), b(1.15, 0, 45))[0] == pytest.approx(.5 + .7071 - 1.15, abs=1e-3); assert layout.penetration(b(0, 0, 0), b(1.25, 0, 45))[0] == 0
    assert layout.penetration(b(0, 0, 0), b(0, 0, 0, y=1.49))[1] is None, "only touching in height"


def test_parts_add_fields_and_replace_openings(J):
    K = scene(J, {"id": "a", "kind": "box", "pos": [0, 0, 0], "size": [.5, .5, .5]}); K["room"]["openings"] = [{"wall": 0, "kind": "door", "s0": 1., "s1": 1.8, "y0": 0, "y1": 2.}]; K["lights"] = [{"id": "ring", "kind": "ring", "pos": [0, 0, 0], "lumens": 700}]
    assert A.merge(K, {"objects": [{"id": "a", "mat": {"kind": "plastic"}}, {"id": "b", "kind": "mug", "pos": [0, .5, 0], "on": "a"}], "room": {"wall_mats": {"1": {"kind": "paint"}}, "openings": [{"wall": 0, "kind": "door", "s0": 1.1, "s1": 1.9, "y0": 0, "y1": 2.}]}}, "x.json") == []
    assert K["objects"][0]["mat"] == {"kind": "plastic"} and K["objects"][0]["source"] == "fit" and len(K["objects"]) == 2 and [o["s0"] for o in K["room"]["openings"]] == [1.1]
    assert "keeps the place" in A.merge(K, {"objects": [{"id": "a", "pos": [1, 0, 0]}]}, "y.json")[0] and K["objects"][0]["source"] == "user"
    A.add_fitted(K, {"kind": "ring"}, {"id": "ring", "kind": "ring", "pos": [1, 0, 0], "on": True}); assert K["lights"][0]["lumens"] == 700 and "on" not in K["lights"][0] and K["lights"][0]["pos"] == [1, 0, 0]
    A.add_fitted(K, {"kind": "lamp"}, {"id": "lamp", "kind": "lamp", "pos": [1, 0, 0], "on": True}); assert K["lights"][1]["lumens"] and spec.validate(K) == []


def test_the_default_session_is_what_you_get_without_asking(J):
    """Two people may write their default pose for different sessions; afterwards both mean the same one."""
    from roomtwin.fit.assemble import use_session
    J["objects"] = [{"id": "a", "kind": "box", "pos": [0, 0, 0], "sessions": {"A": {"pos": [1, 0, 0]}}}, {"id": "b", "kind": "box", "pos": [0, 0, 0], "sessions": {"B": {"pos": [2, 0, 0]}}},
                    {"id": "c", "kind": "box", "pos": [0, 0, 0], "absent": True, "sessions": {"A": {"absent": False}}}, {"id": "d", "kind": "box", "pos": [0, 0, 0], "sessions": {"A": {"absent": True}}}]; J["lights"] = []
    before = {g: {o["id"]: o["pos"] for o in spec.for_session(J, g)["objects"]} for g in "AB"}; use_session(J, "A")
    after = {g: {o["id"]: o["pos"] for o in spec.for_session(J, g)["objects"]} for g in ("A", "B", None)}
    assert after["A"] == after[None] == before["A"] == {"a": [1, 0, 0], "b": [0, 0, 0], "c": [0, 0, 0]} and after["B"] == before["B"] == {"a": [0, 0, 0], "b": [2, 0, 0], "d": [0, 0, 0]}


def test_one_id_in_two_files_is_refused(tmp_path):
    (tmp_path / "answers").mkdir()
    for n in "ab": (tmp_path / f"answers/{n}.json").write_text(json.dumps({"objects": [{"id": "desk", "kind": "desk"}]}))
    with pytest.raises(SystemExit, match="one object, one file"):
        A.read_answers(tmp_path)


def test_depth_check_measures_the_gap(J, views, tmp_path, rng):
    """Depth maps of a wall 2 cm in front of a fitted picture: the check has to say +2."""
    e = {"id": "p", "kind": "frame", "pos": [0, .8, -1.2], "size": [.8, .6, .02]}; v = views["A1"]; w, h = 300, 400; K = v.K_at(w, h)
    x, y = np.meshgrid(np.arange(w) + .5, np.arange(h) + .5); ray = np.c_[x.ravel(), y.ravel(), np.ones(w * h)] @ np.linalg.inv(K).T @ v.R; z = ((-1.17 - v.C[2]) / ray[:, 2]).reshape(h, w)
    n = np.broadcast_to(np.array([0, 0, 1.]) @ v.R.T, (h, w, 3)); o = np.ones((h, w), bool); np.savez(tmp_path / "d.npz", depth_m=z, normal_cam=n, mask=o, agree=o, violate=o, K=K, R=v.R, t=v.t)
    q = copy.copy(v); q.depth_path = tmp_path / "d.npz"; r = face_distances(e, {"A1": q}); assert [a["face"] for a in r] == ["front"] and r[0]["cm"] == pytest.approx(2., abs=.05)


def test_wall_view_and_palette(J, views):
    assert not draw._seen_from_left(J, 0) and draw._seen_from_left({"room": {**J["room"], "polygon_xz": J["room"]["polygon_xz"][::-1]}}, 2)
    K = scene(J, *({"id": f"o{k}", "kind": "mug", "pos": [0, 0, 0]} for k in range(12))); c = draw.palette(K); assert len(set(c.values())) == 12
