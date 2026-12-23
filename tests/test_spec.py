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


def test_a_preset_says_everything_about_lamps_and_screens():
    J = copy.deepcopy(J0); J["objects"][1].update(nits=150., tags=["screen_on", "text"])
    J["lights"] = [{"id": "ring", "kind": "ring", "pos": [0, 0, 0], "size": [.3, 1.4, .3], "lumens": 900}, {"id": "lamp", "kind": "lamp", "pos": [0, .75, -1.6], "lumens": 300, "on": "desk"}, {"id": "tube", "kind": "tube", "pos": [0, 2, -1.9], "lumens": 1500}]
    J["light_presets"] = {"plain": {"lights": {"tube": {"on": True, "lumens": 1000}}},
                          "moved": {"lights": {"ring": {"on": True, "pos": [1, 0, 1], "size": [.3, 1.2, .3], "tilt_deg": 10}, "tube": {"on": False, "hide": True}, "screen": {"on": False}, "sheet": {"on": True}}, "add": [{"id": "sheet", "kind": "panel", "pos": [0, 1, 0], "lumens": 50}]}}
    assert spec.validate(J) == []; by = lambda K: {o["id"]: o for o in K["lights"] + K["objects"]}
    a, b, c = (by(spec.with_preset(J, n)) for n in ("plain", "moved", None))
    assert "sheet" not in a and a["tube"]["lumens"] == 1000 and a["tube"]["on"] and not a["ring"]["on"] and a["screen"]["nits"] == 150 and a["lamp"]["stands_on"] == "desk" and a["lamp"]["on"] is False
    assert b["ring"]["pos"] == [1, 0, 1] and b["ring"]["size"][1] == 1.2 and b["ring"]["tilt_deg"] == 10 and "tube" not in b and b["sheet"]["on"] and b["screen"]["nits"] == 0 and b["screen"]["tags"] == ["text"]
    assert c["ring"]["on"] and c["screen"]["nits"] == 150 and "sheet" not in c and spec.validate(spec.with_preset(J, "plain")) == [] and J["lights"][0]["pos"] == [0, 0, 0]
    J["light_presets"]["moved"]["add"][0]["id"] = "ring"; assert any("already taken" in t for t in spec.validate(J))
    J["light_presets"]["moved"]["add"] = [{"id": "sheet", "kind": "panel"}]; assert any("not a complete lamp" in t for t in spec.validate(J))
def test_a_lamp_that_is_switched_off_or_on_is_not_standing_on_something():
    J = copy.deepcopy(J0); J["lights"][0]["on"] = False; assert spec.validate(J) == [] and spec.for_session(J)["lights"]
    J["lights"][0]["on"] = True; assert spec.validate(J) == [] and spec.for_session(J)["lights"]


def test_details_of_furniture_stay_inside_its_outer_size():
    """Options that the fit writes: where they put the boxes that everybody searches, lights and checks with."""
    b = np.array(spec.parts({"kind": "desk", "size": [1.2, .75, .6], "pedestal": {"side": "right", "w": .4, "inset": [.03, .02]}, "back_panel": 0}))
    assert len(b) == 3 and np.isclose(b[1][0] + b[1][3] / 2, .57) and np.isclose(b[1][5], .56)
    assert len(spec.parts({"kind": "desk", "size": [1.2, .75, .6]})) == 4 and len(spec.parts({"kind": "wardrobe", "size": [1, 2, .5]})) == 1
    body, board = spec.parts({"kind": "wardrobe", "size": [1, 2, .5], "cornice": .02}); assert np.isclose(body[3], .96) and np.isclose(body[2] + body[5] / 2, .23) and np.isclose(body[2] - body[5] / 2, -.25) and board[3] == 1
    up, back = (spec.parts({"kind": "monitor", "size": [.7, .45, .2], "panel_h": .4, "lean_deg": a})[0] for a in (0, 10)); assert up[2] == 0 and up[5] == .04 and np.isclose(back[2], -.4 * math.sin(math.radians(10)) / 2)


def test_seats_are_known_by_kind_tag_or_height():
    assert spec.is_seat({"kind": "stool"}) and spec.is_seat({"kind": "mesh", "seat_h": .5}) and spec.is_seat({"kind": "box", "tags": ["seat"]})
    assert not spec.is_seat({"kind": "mesh"}) and not spec.is_seat({"kind": "sofa", "seat_h": .43})


def test_clearing_up_takes_along_what_stands_on_a_thing():
    J = {"objects": [{"id": "case", "kind": "suitcase", "pos": [1, 0, 0], "yaw_deg": 0}, {"id": "book", "kind": "clutter", "pos": [1, .3, .2], "on": "case"}, {"id": "cup", "kind": "mug", "pos": [1, .34, .2], "on": "book"}, {"id": "desk", "kind": "desk", "pos": [0, 0, 0]}],
         "lights": [{"id": "lamp", "kind": "lamp", "pos": [0, .75, 0], "stands_on": "desk", "lumens": 1}]}
    A = spec.with_dress(J, [{"id": "case", "do": "take_away"}, {"id": "nothing", "do": "take_away"}]); assert [o["id"] for o in A["objects"]] == ["desk"] and len(A["lights"]) == 1 and len(J["objects"]) == 4
    B = {o["id"]: o for o in spec.with_dress(J, [{"id": "case", "do": "move", "pos": [2, 0, 1], "yaw_deg": 90}])["objects"]}; assert np.allclose(B["cup"]["pos"], [2.2, .34, 1]) and B["cup"]["yaw_deg"] == 90 and np.allclose(B["desk"]["pos"], 0)
    assert np.allclose(spec.with_dress(J, {"desk": {"pos": [0, 0, 3], "yaw_deg": 0}})["lights"][0]["pos"], [0, .75, 3]) and "desk" not in [o["id"] for o in spec.with_dress(J, {"desk": {"absent": True}})["objects"]]


def test_a_moved_lamp_stands_upright():
    o = {"id": "ring", "kind": "ring", "pos": [0, 0, 0], "size": [.3, 1.5, .3], "lumens": 900, "lean_deg": 4, "roll_deg": 2, "boxes": [[0, 1.4, .1, .3, .3, .1]]}
    assert spec.lamp_in(o, {"on": True})["lean_deg"] == 4 and "boxes" in spec.lamp_in(o, {"on": True}); m = spec.lamp_in(o, {"on": True, "pos": [1, 0, 1]}); assert not {"lean_deg", "roll_deg", "boxes"} & set(m) and "lean_deg" in o


def test_the_mirror_turns_with_its_door():
    o = {"id": "w", "kind": "wardrobe", "pos": [1, 0, 2], "yaw_deg": 0, "size": [1., 2., .5], "doors": 2, "mirror": [-.4, .5, -.1, 1.5]}; c, yaw, hw, hh = spec.glass_at(o); assert np.allclose(c, [.75, 1., 2.25]) and yaw == 0 and np.allclose((hw, hh), (.15, .5))
    c, yaw, *_ = spec.glass_at({**o, "ajar": {"0": 10}}); assert yaw == -10 and c[2] > 2.28 and c[0] < .75                 # hinge on the left, the free edge comes forward and the glass looks a little to the left
    c, yaw, *_ = spec.glass_at({**o, "mirror": [.1, .5, .4, 1.5], "ajar": {"1": 10}}); assert yaw == 10 and c[2] > 2.28 and c[0] > 1.25; assert spec.glass_at({**o, "mirror": None}) is None


def test_what_people_made_by_hand():
    J = {"shots": [{"name": "a"}, {"name": "b", "by": "direct"}], "light_presets": {"x": {}, "b": {"by": "direct"}, "l": {"by": "light"}}, "start_preset": "b"}; K = spec.by_hand(J); assert [s["name"] for s in K["shots"]] == ["a"] and set(K["light_presets"]) == {"x", "l"} and "start_preset" not in K and len(J["shots"]) == 2
