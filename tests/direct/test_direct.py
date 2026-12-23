"""The planner on the invented room: what every plan must keep to, whatever the scores are."""
import copy, json, pathlib, re, time
import numpy as np
import pytest
from roomtwin import direct, light, spec
from roomtwin.compose import score_view
from roomtwin.direct import clear
from roomtwin.light.score import Camera

ROOT = pathlib.Path(__file__).resolve().parents[2]; DEMO = spec.by_hand(spec.load(ROOT / "rooms/demo/room.json")); _P = {}


def planned(when="night", aspect="16:9", J=DEMO):
    if (when, aspect) not in _P: _P[when, aspect] = direct.plan(J, None, when, aspect)
    return _P[when, aspect]


def every(): return [(p, s) for w, a in (("night", "16:9"), ("day", "9:16")) for p in [planned(w, a)] for s in p["shots"]]


def test_a_plan_has_different_good_shots_of_every_group():
    """In the order of the plan: a picture of you, then best first, where an idea may outweigh up to 10 points."""
    for p in (planned(), planned("day", "9:16")):
        S = p["shots"]; assert len(S) >= 4 and S[0]["group"] != "detail" and all(a["score"] >= b["score"] - 11 for i, a in enumerate(S) for b in S[i:]) and S[0]["score"] >= 85 and {"talk", "desk", "wide", "detail"} <= {s["group"] for s in S} and len({s["name"] for s in S}) == len(S)
        for i, a in enumerate(S):
            for b in S[:i]: assert np.linalg.norm(np.subtract(a["pos"], b["pos"])) > .15 or np.linalg.norm(np.subtract(a["look_at"], b["look_at"])) > .3


def test_the_written_shot_is_what_was_scored():
    """Score, preset, chores and chair come from room.json alone: whoever renders it gets the shot that was judged."""
    J = direct.write(copy.deepcopy(DEMO), planned()); assert not spec.validate(J)
    for s in planned()["shots"]:
        R = score_view(J, s); assert not R["rejected"] and abs(R["total"] - s["scores"]["frame"]) < 1.5, (s["name"], R["total"], s["scores"]); assert abs(s["score"] - (s["scores"]["frame"] * s["scores"]["light"]) ** .5) < 1.5; L = light.score_light(J, s)["total"]; assert -16 < s["scores"]["light"] - L < 6, (s["name"], L, s["scores"])          # up to 15 less: the ring light shows in a mirror


def test_the_format_is_the_agreed_one():
    for p, s in every():
        assert s["preset"] in p["light_presets"] and p["light_presets"][s["preset"]]["by"] == "direct" and isinstance(s["exposure"], float) and "exposure" not in p["light_presets"][s["preset"]] and "wb" in p["light_presets"][s["preset"]]
        assert s["group"] in direct.GROUPS and 1 <= len(s["why"]) <= 3 and isinstance(s["but"], str) and s["by"] == "direct" and s["idea"]["name"] and s["idea"]["why"]
        for d in s["dress"]: assert d["do"] in ("take_away", "move") and (d["do"] == "take_away" or len(d["pos"]) == 3) and d["why"]
        for g in s["idea"]["guides"]: assert g["kind"] in ("line", "rect", "point") and all(-.01 <= v <= 1.01 for q in g["xy"] for v in q) and len(g["xy"]) == {"line": 2, "rect": 4, "point": 1}[g["kind"]]
        assert ("subject" in s and bool(s["subject"])) != (s["group"] == "detail")


def test_one_list_of_steps_without_contradictions():
    for p, s in every():
        text = " ".join(s["steps"]); L = p["light_presets"][s["preset"]]["lights"]; ring = next(o["id"] for o in DEMO["lights"] if o["kind"] == "ring")
        assert text.count("ring light") == sum(t.count("ring light") for t in s["steps"] if "ring light" in t) and sum("ring light" in t for t in s["steps"]) <= 1, s["steps"]        # touched once
        for t in s["steps"]:
            if "ring light" in t: assert ("Put the ring light" in t or "Turn the ring light" in t) and ("away" in t or "off" in t) != L[ring]["on"], t
        assert sum(t.startswith(("Put the tripod", "Stand the phone")) for t in s["steps"]) == 1 and sum("lens, phone" in t for t in s["steps"]) == 1 and s["steps"][-1].startswith("Tap and hold")
        i = [k for k, t in enumerate(s["steps"]) if t.startswith(("Put the tripod", "Stand the phone"))][0]; assert all(not t.startswith(("Clear", "Move the", "Take", "Fold", "Pick")) for t in s["steps"][i:])          # clearing up comes first


def test_no_internal_words_on_the_screen():
    ids = {o["id"] for o in DEMO["objects"] + DEMO["lights"]}; ids = {i for i in ids if re.search(r"[_\d]", i)} | {"MCU", "MS", "WS", "BROLL", "preset", "hero"}; names = {(o.get("name") or "").lower() for o in DEMO["objects"] + DEMO["lights"]}
    for p, s in every():
        for t in [s["name"], *s["steps"], *s["why"], s["but"], s["idea"]["name"], s["idea"]["why"], *[g.get("label", "") for g in s["idea"]["guides"]], p["note"]]:
            assert not [i for i in ids if i.lower() not in names and re.search(rf"\b{re.escape(i)}\b", t)] and "None" not in t and "nan" not in t.split() and "  " not in t and not re.search(r"\bthe the\b|\.\.|\{|\}", t), t


def test_a_few_chores_at_most_and_only_things_that_can_be_moved():
    J = copy.deepcopy(DEMO); by = {o["id"]: o for o in J["objects"]}
    for p, s in every(): assert all(by[d["id"]].get("movable") or by[d["id"]].get("tidy") == "remove" for d in s["dress"])
    C = clear.chores(J)
    for p, s in every(): assert sum(any(i in {d["id"] for d in s["dress"]} for i in c["ids"]) for c in C) <= clear.MOST


def floor_seen(J, s):
    """A free place on the floor that shot s shows, nearest to the person, or None."""
    b = np.array(s["subject"]["pos"]); cam = Camera.from_view(s, J["phone"]); L = [np.array([x, 0, z]) for x in np.arange(-1.8, 1.8, .2) for z in np.arange(-1.8, 1.8, .2) if spec.inside(J, x, z, .3) and np.hypot(x - b[0], z - b[2]) > .5 and cam.sees(np.array([[x, .05, z], [x, .3, z]]), .9).all()]
    return min(L, key=lambda q: np.linalg.norm(q - b), default=None)


def test_washing_on_the_floor_is_put_away_when_it_would_be_seen():
    J = direct.write(copy.deepcopy(DEMO), planned("day", "9:16")); s, at = next((s, at) for s in planned("day", "9:16")["shots"] if s["group"] != "detail" and (at := floor_seen(J, s)) is not None)
    J["objects"].append({"id": "heap_1", "kind": "clutter", "name": "Pile of washing", "pos": [round(at[0], 2), 0, round(at[2], 2)], "size": [.5, .3, .5], "tags": ["laundry"], "tidy": "remove", "movable": True}); assert not spec.validate(J)
    dirty = score_view(J, {**s, "dress": []}); clean = score_view(J, {**s, "dress": [{"id": "heap_1", "do": "take_away"}]}); assert dirty["total"] < clean["total"] - 3
    p = direct.plan(J, "wide", aspect="9:16", k=2); direct.write(J, p); assert p["shots"]
    for q in p["shots"]: assert score_view(J, q)["terms"]["tidy"] > .85


def test_hand_made_things_stay_and_old_plans_make_room():
    J = copy.deepcopy(DEMO); mine = copy.deepcopy((J["shots"], J["light_presets"])); p = planned(); direct.write(J, p); direct.write(J, planned("day", "9:16")); n = len(J["shots"]); direct.write(J, p); assert len(J["shots"]) == n == len(mine[0]) + len(p["shots"]) + len(planned("day", "9:16")["shots"])
    assert J["shots"][:len(mine[0])] == mine[0] and all(J["light_presets"][k] == v for k, v in mine[1].items()) and {s["preset"] for s in J["shots"] if s.get("by") == "direct"} == {k for k, v in J["light_presets"].items() if v.get("by") == "direct"}
    J["shots"].append({**mine[0][0], "name": p["shots"][0]["name"]}); direct.write(J, p); assert len({s["name"] for s in J["shots"]}) == len(J["shots"]) and J["shots"][-len(p["shots"]) - 1]["name"] == p["shots"][0]["name"]            # a name that is taken


def test_saved_plans_survive_building_the_room_again(tmp_path):
    (tmp_path / "parts").mkdir(); f = tmp_path / "room.json"; f.write_text(json.dumps(DEMO)); direct.save(f, [planned()]); part = json.loads((tmp_path / "parts/zz_direct.json").read_text()); assert len(part["shots"]) == len(planned()["shots"]) and len(json.loads(f.read_text())["shots"]) == len(DEMO["shots"]) + len(part["shots"])


@pytest.mark.parametrize("name", ["demo", "room1"])
def test_the_plans_in_the_rooms_are_up_to_date(name):
    """What is written in rooms/x/room.json was planned with the rules of today: another score means that somebody has to run python -m roomtwin.direct rooms/x/room.json --write again."""
    J = json.loads((ROOT / f"rooms/{name}/room.json").read_text()); S = [s for s in J["shots"] if s.get("by") == "direct"]; assert not spec.validate(J) and {(s["when"], s["aspect"]) for s in S} == {(w, a) for w in ("night", "day") for a in ("16:9", "9:16")}
    for s in S[::3]: assert abs(score_view(J, s)["total"] - s["scores"]["frame"]) < 2, s["name"]


def test_same_question_same_answer(): assert [s["name"] for s in direct.plan(DEMO, "desk", k=2)["shots"]] == [s["name"] for s in direct.plan(DEMO, "desk", k=2)["shots"]]


def test_wrong_words_are_explained():
    with pytest.raises(ValueError, match="talk"): direct.plan(DEMO, "selfie")
    with pytest.raises(ValueError, match="day"): direct.plan(DEMO, when="noon")
    with pytest.raises(ValueError, match="person or a thing"): direct.improve(DEMO, {"pos": [0, 1.4, 1.2], "look_at": [0, 1.2, 0], "subject": None})


@pytest.mark.parametrize("n", [0, 1, 2])
def test_a_placed_camera_is_improved_step_by_step(n):
    v = DEMO["shots"][n]; r = direct.improve(DEMO, v); now, to = r["now"]["score"], r["shots"][0]["score"]; assert 1 <= len(r["changes"]) <= 3 and to > now + 15 and r["changes"][-1]["score"] == to and sum(c["gain"] for c in r["changes"]) == to - now and all(c["gain"] >= 1 and len(c["say"]) > 15 for c in r["changes"]) and r["now"]["bad"]
    s = r["shots"][0]; J = direct.write(copy.deepcopy(DEMO), r); assert not spec.validate(J) and any(q["name"] == v["name"] for q in J["shots"]) and abs(score_view(J, s)["total"] - s["scores"]["frame"]) < 1.5
    assert np.linalg.norm(np.subtract(s["pos"], v["pos"])) < 2.6 and np.linalg.norm(np.subtract(s["subject"]["pos"], DEMO["subject"]["pos"])) < 1.5            # still their picture


def test_a_planned_shot_leaves_little_to_improve():
    J = direct.write(copy.deepcopy(DEMO), planned()); s = next(q for q in J["shots"] if q.get("by") == "direct" and q["group"] == "talk"); r = direct.improve(J, s); assert abs(r["now"]["score"] - s["score"]) <= 3 and (not r["shots"] or r["shots"][0]["score"] - r["now"]["score"] < 12), r


def test_a_camera_that_sees_nobody_is_turned_to_them():
    v = {**DEMO["shots"][0], "look_at": [1.2, 1.2, 3.]}; r = direct.improve(DEMO, v); assert r["now"]["score"] == 0 and r["now"]["bad"] and r["shots"] and r["shots"][0]["score"] > 50 and "Turn" in " ".join(c["say"] for c in r["changes"])
