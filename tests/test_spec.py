import copy, json, math, pathlib
import numpy as np, pytest
from roomtwin import spec

J0 = {"schema": spec.SCHEMA, "room": {"polygon_xz": [[-2, -1], [-1, -1], [-1, -2], [2, -2], [2, 2], [-2, 2]], "height": 2.6,
                                      "openings": [{"wall": 4, "kind": "door", "s0": .3, "s1": 1.1, "y0": 0, "y1": 2.}]},
      "objects": [{"id": "desk", "kind": "desk", "pos": [0, 0, -1.6], "size": [1.2, .75, .6]},
                  {"id": "screen", "kind": "monitor", "pos": [0, .75, -1.7], "on": "desk"},
                  {"id": "bag", "kind": "blob", "pos": [1, 0, 1], "yaw_deg": 90, "size": [.8, .5, .4], "tidy": "remove",
                   "sessions": {"B": {"pos": [1.2, 0, 1]}}}],
      "lights": [{"id": "ring", "kind": "ring", "pos": [1, 0, 0], "lumens": 700, "cct": 5500}],
      "light_presets": {"Evening": {"lights": {"ring": {"on": True}}}}}


def turned(J, a):
    K = copy.deepcopy(J); K["room"]["polygon_xz"] = [list(spec.yaw_xz(a, *p)) for p in J["room"]["polygon_xz"]]
    for o in K["objects"] + K["lights"]:
        x, z = spec.yaw_xz(a, o["pos"][0], o["pos"][2]); o["pos"] = [x, o["pos"][1], z]; o["yaw_deg"] = o.get("yaw_deg", 0) + a
    return K


def test_validate_finds_each_mistake():
    assert spec.validate(J0) == []
    for change, word in [(lambda J: J["objects"][1].update(on="nope"), "does not exist"), (lambda J: J["objects"][0].update(kind="dragon"), "unknown kind"),
                         (lambda J: J["objects"][0].update(size=[1, -1, 1]), "positive"), (lambda J: J["objects"][0].update(id="bag"), "twice"),
                         (lambda J: J["room"]["openings"][0].update(s1=9), "does not fit"), (lambda J: J.update(schema="x"), "schema"),
                         (lambda J: J["light_presets"]["Evening"]["lights"].update(sun={}), "unknown light")]:
        J = copy.deepcopy(J0); change(J); assert any(word in b for b in spec.validate(J)), word


def test_inside_and_walls_point_into_the_room():
    assert spec.inside(J0, 0, 0) and not spec.inside(J0, -1.5, -1.5) and not spec.inside(J0, 3, 0)
    assert spec.inside(J0, 1.8, 0, .1) and not spec.inside(J0, 1.8, 0, .3)
    for w in spec.walls(J0):
        p = (w["A"] + w["B"]) / 2 + .05 * w["n"]; assert spec.inside(J0, *p)
        q, yaw = spec.on_wall(J0, w["i"], w["L"] / 2, 1., .05); assert np.allclose([q[0], q[2]], p)
        assert np.allclose([math.sin(math.radians(yaw)), math.cos(math.radians(yaw))], w["n"])


def test_boxes_turn_with_the_object():
    B, owner = spec.boxes(J0); b = B[owner.index("bag")]
    # turned 90 deg: the 0.8 m side runs along z
    corners = [(b[0] + b[6] * x + b[7] * z, b[2] - b[7] * x + b[6] * z) for x in (-b[3], b[3]) for z in (-b[5], b[5])]
    assert np.allclose(np.ptp(corners, 0), [.4, .8]) and np.isclose(b[1] - b[4], 0) and np.isclose(b[1] + b[4], .5)


def test_sessions_and_tidy():
    assert spec.for_session(J0, "B")["objects"][2]["pos"][0] == 1.2 and J0["objects"][2]["pos"][0] == 1
    assert [o["id"] for o in spec.for_session(J0, tidy=True)["objects"]] == ["desk", "screen"]
    J = copy.deepcopy(J0); J["objects"][0]["tidy"] = "remove"
    assert "screen" not in [o["id"] for o in spec.for_session(J, tidy=True)["objects"]]


@pytest.mark.parametrize("a", [0, 1.85, -20, 44])
def test_aligned_makes_walls_straight_and_comes_back(a):
    J = turned(J0, a); K, back = spec.aligned(J); P = np.array(K["room"]["polygon_xz"]); E = np.roll(P, -1, 0) - P
    assert np.allclose(np.min(np.abs(E), 1), 0, atol=1e-9)
    for o, q in zip(J["objects"], K["objects"]):
        assert np.allclose(back(q["pos"][0], q["pos"][2]), (o["pos"][0], o["pos"][2])) and np.isclose(back.yaw(q["yaw_deg"]), o.get("yaw_deg", 0))
    B0, _ = spec.boxes(J); B1, _ = spec.boxes(K); assert np.allclose(np.stack(back(B1[:, 0], B1[:, 2])), B0[:, [0, 2]].T)


def test_a_lamp_can_be_off_and_can_stand_on_something():
    J = copy.deepcopy(J0); J["lights"] += [{"id": "lamp", "kind": "lamp", "pos": [0, .75, -1.6], "lumens": 300, "on": False, "stands_on": "desk"}]
    assert spec.validate(J) == [] and spec.support(J["lights"][1]) == "desk" and spec.support(J["objects"][1]) == "desk" and spec.support(J["lights"][0]) is None
    assert not spec.lit(J["lights"][1]) and spec.lit(J["lights"][0])
    assert [q["id"] for q in spec.for_session(J)["lights"]] == ["ring", "lamp"]
    J["objects"][0]["tidy"] = "remove"; assert [q["id"] for q in spec.for_session(J, tidy=True)["lights"]] == ["ring"]      # it goes with the desk


def test_a_lamp_on_a_missing_thing_is_reported():
    J = {"schema": spec.SCHEMA, "room": {"polygon_xz": [[0, 0], [2, 0], [2, 2], [0, 2]], "height": 2.5}, "objects": [], "lights": [{"id": "l", "kind": "lamp", "pos": [1, 0, 1], "lumens": 100, "cct": 2700, "stands_on": "desk"}]}
    assert any("'desk'" in b for b in spec.validate(J))
