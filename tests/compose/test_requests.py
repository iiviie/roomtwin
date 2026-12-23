"""What the user asks for is either done or refused in plain words, never quietly ignored; and a room.json with lamps, mirrors and open doors as the other parts write them works."""
import copy, json, math, pathlib, sys
import numpy as np, pytest
from roomtwin import spec
from roomtwin.compose import find_shots, score_view, spots, terms, view
from roomtwin.compose.scene import Scene, open_doors
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from random_rooms import make_room

ROOT = pathlib.Path(__file__).resolve().parents[2]
search = pytest.importorskip("roomtwin.compose.search")
demo = lambda: spec.load(ROOT / "rooms/demo/room.json")
thing = lambda J, i: next(o for o in J["objects"] + J["lights"] if o["id"] == i)


def wall_of(J, s):
    e = s["subject"]["pos"]; d = e[0] - s["pos"][0], e[2] - s["pos"][2]; r = math.hypot(*d); return int(spots.wall_behind(np.array(J["room"]["polygon_xz"], float), s["pos"][0], s["pos"][2], d[0] / r, d[1] / r))


@pytest.mark.parametrize("wall", range(4))
def test_every_wall_can_be_the_background(wall):
    J = demo(); S = find_shots(J, 3, wish={"background": f"wall {wall}"}, budget_s=2); assert S
    for s in S:                                    # at the height of the head on screen: the hips may be a few degrees off, across a corner
        assert wall_of(J, s) == wall or any(wall_of(J, {**s, "subject": {"pos": [s["subject"]["pos"][0] + a, 0, s["subject"]["pos"][2] + b]}}) == wall for a, b in ((.15, 0), (-.15, 0), (0, .15), (0, -.15))), s["name"]


@pytest.mark.parametrize("wrong,says", [
    (dict(preset="Evning"), "Evening"), (dict(wish={"preset": "Evning"}), "Evening"), (dict(wish={"backgrund": "shelf"}), "background"), (dict(wish={"side": "centre-left"}), "middle"), (dict(wish={"lens": "3x"}), "2x"),
    (dict(wish={"window": "left"}), "beside"), (dict(wish={"seat": "chiar"}), "chair"), (dict(wish={"look": "down"}), "away"), (dict(shots=("MCU", "XL")), "BROLL"), (dict(aspect="16x9"), "16:9"), (dict(wish={"background": "wall 9"}), "wall 3"),
    (dict(subject={"pose": "lying"}), "seated")])
def test_misspelt_requests_are_refused_with_the_choices(wrong, says):
    with pytest.raises(ValueError, match=says): find_shots(demo(), budget_s=2, **wrong)


def test_a_room_without_a_window_says_so():
    J = demo(); J["room"]["openings"] = [o for o in J["room"]["openings"] if o["kind"] != "window"]; J["lights"] = [o for o in J["lights"] if o["kind"] != "window"]
    for p in J["light_presets"].values(): p["lights"].pop("window", None)
    with pytest.raises(ValueError, match="no window"): find_shots(J, wish={"window": "behind"}, budget_s=2)


def test_one_kind_of_shot_as_a_plain_word():
    assert {s["shot"] for s in find_shots(demo(), 2, shots="MCU", budget_s=2)} == {"MCU"}


@pytest.mark.parametrize("pos,yaw", [((-.25, -.6), 180), ((-.25, -.55), 180), ((-.25, -.42), 180), ((-.35, -.65), 170), ((.1, -.6), 200)])
def test_somebody_who_sits_at_the_desk_and_faces_it(pos, yaw):
    """The desk tutorial. Every kind of shot, also when only one of them is possible; the person is not turned."""
    J = demo()
    for shots in (("MCU", "MS", "WS"), ("CU", "MCU", "MS", "WS"), ("MS",)):
        S = find_shots(J, subject={"pos": [pos[0], 0, pos[1]], "yaw_deg": yaw, "pose": "talking", "seat_h": .47}, shots=shots, budget_s=2)
        assert S and max(s["score"] for s in S) > 60 * (1 - terms.STAKE)          # 60 was measured before a picture without an idea lost STAKE; in this corner there is none
        for s in S: assert math.dist(s["subject"]["pos"], [pos[0], 0, pos[1]]) < .02 and abs(math.remainder(s["subject"]["yaw_deg"] - yaw, 360)) < 9


def test_looking_away_is_fine_when_it_is_wanted():
    J = demo(); S = find_shots(J, 3, wish={"look": "away"}, budget_s=2); assert S and all(s["look"] == "away" for s in S)
    s = copy.deepcopy(S[0]); s["subject"]["yaw_deg"] += 180; a = score_view(J, s); b = score_view(J, {k: v for k, v in s.items() if k != "look"})
    assert a["rejected"] is None or "back of your head" not in a["rejected"]; assert b["total"] == 0 and "back of your head" in b["rejected"]


# ------------------------------------------------------------------------------------------------ rooms as the other parts write them

def test_lamps_that_are_on_or_off():
    """"on" of a lamp is a switch, not a place to stand on."""
    for on in (True, False):
        J = demo(); lamp = thing(J, "lamp"); lamp["stands_on"], lamp["on"] = spec.support(lamp), on; assert not spec.validate(J)
        assert find_shots(J, 2, preset="Evening, existing lights", budget_s=2)
    J["light_presets"] = {}; J.pop("start_preset", None); assert not any(np.array(Scene(J).A.lamp_id) == [o["id"] for o in Scene(J).J["lights"]].index("lamp"))       # off, and no preset says otherwise


def test_a_preset_may_hide_move_and_add_lamps_and_switch_screens_off():
    J = demo(); J["light_presets"]["try"] = {"lights": {"lamp": {"on": False, "hide": True}, "window": {"on": True}, "monitor": {"on": False}, "new": {"on": True}}, "add": [{"id": "new", "kind": "panel", "pos": [1., 1.5, 1.], "yaw_deg": 200, "size": [.6, .6], "lumens": 900}]}
    A, B = Scene(J, "Daylight"), Scene(J, "try"); ids = [o["id"] for o in B.J["lights"]]; assert "lamp" not in ids and "new" in ids and ids.index("new") in B.A.lamp_id and "new" not in [o["id"] for o in A.J["lights"]]
    screen = lambda S: S.A.rival[[g[1] for g in S.groups].index("monitor")]; assert screen(A) > 0 == screen(B)
    s = find_shots(J, 1, preset="try", budget_s=2)[0]; assert s["preset"] == "try" and score_view(J, s)["total"] == s["score"]


def test_the_leaf_of_an_open_door_stands_in_the_room():
    J = demo(); op = next(o for o in J["room"]["openings"] if o["kind"] == "door"); assert not open_doors(J); op.update(open=True, open_deg=90, hinge="s0"); leaf, = open_doors(J); w = spec.walls(J)[op["wall"]]; b, _ = spec.boxes({**J, "objects": [leaf], "lights": []}); p = b[0, [0, 2]] - w["A"]
    assert np.isclose(p @ w["n"], (op["s1"] - op["s0"]) / 2 + .02) and np.isclose(p @ w["u"], op["s0"]) and np.isclose(leaf["size"][0], op["s1"] - op["s0"])      # at right angles to the wall, on the hinge
    r = score_view(J, {"pos": [float(b[0, 0]), 1.4, float(b[0, 2])], "look_at": [0, 1.2, 0], "lens": "1x", "aspect": "16:9", "subject": {"pos": [0, 0, 0], "yaw_deg": 0, "pose": "standing"}}); assert "open door" in r["rejected"]


def test_the_phone_in_the_mirror():
    """Straight in front of the mirror the phone sees itself; half a metre further to the side it does not. The person in between hides it."""
    J = demo(); m = thing(J, "mirror"); a = math.radians(m["yaw_deg"]); n, side = np.array([math.sin(a), 0, math.cos(a)]), np.array([math.cos(a), 0, -math.sin(a)]); at = np.array([m["pos"][0], 1.4, m["pos"][2]])

    def look(off, p): c = at + 1.9 * n + off * side; q = at + 1. * n + p * side; return score_view(J, {"pos": [float(v) for v in c], "look_at": [float(v) for v in at + .3 * side], "lens": "1x", "aspect": "16:9", "shot": "MS", "subject": {"pos": [float(q[0]), 0, float(q[2])], "yaw_deg": m["yaw_deg"], "pose": "standing"}}, parts=True)
    seen, beside, hidden = look(0, .45), look(.6, .75), look(0, 0); assert "mirror" in seen["buffers"]["said"] and "shows in the mirror" in terms.BAD["rivals"](seen["buffers"]["said"]) and seen["terms"]["rivals"] < .6
    assert "mirror" not in beside["buffers"]["said"] and "mirror" not in hidden["buffers"]["said"]


def test_a_seated_wide_shot_shows_the_shoes_or_ends_at_the_lap():
    for J in (demo(), make_room(1)):
        for s in find_shots(J, 4, shots=("WS",), wish={"seat": "chair"}):
            b = score_view(J, s, parts=True)["buffers"]; S, V = b["scene"], b["V"]; P = S.A.marks[int(V[view.POSE])]; c, q = math.cos(V[view.PYAW]), math.sin(V[view.PYAW]); knee, shoe = view._low(V, P[8], c, q), view._low(V, P[7], c, q)
            assert shoe < 1.01 or knee > 1.03 or s["fix"], (s["name"], knee, shoe)


def test_reasons_differ_and_every_shot_has_an_honest_but():
    S = find_shots(demo()); why = [t for s in S for t in s["why"]]; assert all(s["fix"] or s["why"][-1].startswith("but ") for s in S)
    assert max(why.count(t) for t in set(why)) <= len(S) - 2 and len({tuple(s["why"]) for s in S}) == len(S)


def test_tripod_legs_stand_wider_the_higher_the_phone():
    J = make_room(3); J["objects"], J["lights"], J["light_presets"] = [], [], {}; A = Scene(J).A; x, z = A.poly.mean(0); lo = A.poly.min(0)
    fits = lambda y, gap: spots.phone_fits(A, np.zeros(0, bool), 0, float(lo[0] + gap), y, float(z)) == 1; assert fits(.8, .22) and not fits(1.6, .22) and fits(1.6, .37)
    J["phone"]["tripod_m"] = .5; A = Scene(J).A; assert not fits(1.6, .37)


def test_all_rooms_run_the_same_compiled_code():
    """An array of another type makes numba compile everything again: a minute instead of seconds. An empty room once did."""
    def types(J): S = Scene(J); P = spots.Spots(S); return {k: (v.dtype.str, v.ndim, v.flags.c_contiguous) if hasattr(v, "dtype") else type(v) for k, v in {**S.A._asdict(), **P.G._asdict(), "stands": P.stands, "C": P.C, "S": P.S_}.items()}
    J = make_room(3); J["objects"], J["lights"], J["light_presets"] = [], [], {}; assert types(J) == types(demo()) == types(make_room(2, 13))
