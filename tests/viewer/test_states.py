"""Which light gets baked for which shot, and that adding layers gives the light the preset describes."""
import copy, json, math, pathlib, sys
import pytest
REPO = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(REPO), str(REPO / "viewer")]
import states
from roomtwin import spec


@pytest.fixture
def J(): return spec.by_hand(spec.load(REPO / "rooms/demo/room.json"))


def test_every_lamp_is_baked_once(J):
    S, L, of, B = states.plan(J, J["shots"])
    assert of == [f"preset:{s['preset']}" for s in J["shots"]] and set(S) == {f"preset:{p}" for p in J["light_presets"]}
    assert sorted(q["lamp"]["id"] for q in L.values() if "lamp" in q) == ["lamp", "ring", "tube", "window"]
    ring = next(l for l in S["preset:Warm key + cool back"]["layers"] if l["id"] == "ring"); assert ring["lm"] == .7 and ring["cct"] == 4000      # 700 of the 1000 lumens it was baked with
    assert len(B) == 4


def test_a_moved_lamp_needs_one_more_layer_and_the_same_body(J):
    n = len(states.plan(J, [])[1]); P = copy.deepcopy(J["light_presets"]["Warm key + cool back"]); P["lights"]["ring"].update(pos=[.5, 0, .9], yaw_deg=200); J["light_presets"]["moved"] = P; S, L, _, B = states.plan(J, [])
    assert len(L) == n + 1 and len(B) == 4; P["lights"]["ring"]["tilt_deg"] = 30; assert len(states.plan(J, [])[3]) == 5      # tilted = another model


def test_unused_stand_is_put_away(J):
    lamps = {l["id"]: l for l in states.state(J, "Daylight")[0]["lamps"]}; assert lamps["ring"]["stowed"] and not lamps["lamp"]["stowed"] and lamps["window"]["on"]


def test_things_on_a_moved_thing_come_along(J):
    desk = next(o for o in J["objects"] if o["id"] == "desk"); m = states.moves(J, {"dress": [{"id": "desk", "do": "move", "pos": [desk["pos"][0] + 1, 0, desk["pos"][2]], "yaw_deg": desk.get("yaw_deg", 0) + 90}]})
    kids = states.carried(J, "desk"); assert kids and set(kids) <= set(m)
    for k in kids:
        o = next(q for q in J["objects"] + J["lights"] if q["id"] == k); d0, d1 = math.dist(o["pos"], desk["pos"]), math.dist(m[k]["pos"], m["desk"]["pos"]); assert abs(d0 - d1) < 1e-3
    gone = states.moves(J, {"dress": [{"id": "desk", "do": "take_away"}]}); assert all(gone[k] == {"absent": True} for k in kids)
    if hasattr(spec, "with_dress"):      # the shared meaning of "dress", when this checkout has it
        K = {o["id"]: o for o in spec.with_dress(J, [{"id": "desk", "do": "move", "pos": m["desk"]["pos"], "yaw_deg": m["desk"]["yaw_deg"]}])["objects"]}; assert all(math.dist(K[k]["pos"], m[k]["pos"]) < 1e-3 for k in m if k in K)


def test_a_shot_with_moved_furniture_gets_a_light_of_its_own(J):
    away = {**J["shots"][0], "dress": [{"id": "rug", "do": "take_away"}]}; S, L, of, _ = states.plan(J, [J["shots"][0], away]); assert of[0] != of[1]; own = L[S[of[1]]["layers"][0]["layer"]]
    assert own["moves"] == {"rug": {"absent": True}} and {l["id"] for l in own["lamps"]} == {"window"} and own["lamps"][0]["lumens"] == 9000 and len(S[of[1]]["layers"]) == 1


def test_the_chair_follows_who_sits_on_it(J):
    c = next(o for o in J["objects"] if o["kind"] == "office_chair"); sit = lambda x: {"subject": {"pos": [x, 0, 0], "yaw_deg": 40, "pose": "talking", "seat_h": .47}}
    assert states.moves(J, sit(.9))[c["id"]] == {"pos": [.9, c["pos"][1], 0], "yaw_deg": 40}; assert states.moves(J, {"subject": {"pos": [.9, 0, 0], "pose": "standing"}}) == {}; assert c["id"] not in states.moves(J, {"subject": {"pos": [.9, 0, 0], "pose": "talking", "seat_h": .12}})


def test_people(J):
    P = states.persons(J, [{"subject": {"pose": "seated", "seat_h": .301, "height": 1.8}}]); assert "seated_0.3_1.8" in P and any(k.startswith("standing") for k in P)


def test_a_plan_of_the_director_bakes_one_layer_per_shot(J):
    n = len(states.plan(J, [])[1]); a, b = "a talk", "a talk, desk cleared"
    for p in (a, b): J["light_presets"][p] = {**copy.deepcopy(J["light_presets"]["Warm key + cool back"]), "by": "direct"}; J["light_presets"][p]["lights"]["ring"]["pos"] = [.4, 0, .8 if p == a else .9]
    S, L, of, _ = states.plan(J, [{**J["shots"][0], "preset": a}, {**J["shots"][0], "preset": b, "dress": [{"id": "rug", "do": "take_away"}]}])
    assert f"preset:{a}" in S and f"preset:{b}" not in S and of[1] in S and len(L) == n + 2 and "preset:Daylight" in S
