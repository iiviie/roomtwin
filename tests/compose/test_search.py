"""find_shots and backdrops: enough shots, clearly different, possible in the room, scored by the one score, and explained."""
import copy, json, math, pathlib, sys
import numpy as np, pytest
from roomtwin import spec
from roomtwin.compose import backdrops, find_shots, framing, score_view, spots, view
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from random_rooms import make_room, turned

ROOT = pathlib.Path(__file__).resolve().parents[2]
pytest.importorskip("numba")
demo = lambda: spec.load(ROOT / "rooms/demo/room.json")


@pytest.fixture(scope="module")
def found():
    info = {}; J = demo(); return J, find_shots(J, info=info), info


def test_shots_are_ready_for_room_json(found):
    J, S, _ = found; assert len(S) == 6 and [s["score"] for s in S] == sorted((s["score"] for s in S), reverse=True) and min(s["score"] for s in S) > 80
    assert not spec.validate({**J, "shots": S}); json.dumps(S); assert len({s["name"] for s in S}) == 6 and {s["shot"] for s in S} == {"MCU", "MS", "WS"}
    for s in S: assert s["why"] and len(s["how"]) >= 3 and s["phone"]["height_cm"] == round(100 * s["pos"][1]) and spec.inside(J, s["pos"][0], s["pos"][2])


def test_score_is_the_score_that_explains(found):
    J, S, _ = found
    for s in S: r = score_view(J, s); assert abs(r["total"] - s["score"]) < .11 and r["fix"] == s["fix"]


def test_pictures_differ(found):
    """At most two with the same wall behind the head, and no two that show the same things in the same amounts."""
    J, S, info = found; F = info["F"]; walls = []; sigs = []
    for s in S:
        ids = score_view(J, s, parts=True)["buffers"]["ids"]; n = np.bincount(F.A.group[ids].ravel(), minlength=len(F.S.groups) + 1); sigs.append(n / n.sum())
        d = np.array(s["subject"]["pos"]) - s["pos"]; r = math.hypot(d[0], d[2]); walls.append(int(spots.wall_behind(F.A.poly, s["pos"][0], s["pos"][2], d[0] / r, d[2] / r)))
    assert max(walls.count(w) for w in walls) <= 2, walls
    assert min(np.abs(a - b).sum() / 2 for i, a in enumerate(sigs) for b in sigs[:i]) > .05


def test_same_answer_twice(found):
    J, S, _ = found; assert [(s["pos"], s["name"]) for s in find_shots(J)] == [(s["pos"], s["name"]) for s in S]


def test_nobody_stands_in_furniture(found):
    J, S, info = found; A = info["F"].A
    for s in S:
        x, _, z = s["subject"]["pos"]
        for b in A.boxes[:A.chair0]:
            if s["subject"]["pose"] != "standing" or b[1] - b[4] > 1.7 or b[1] + b[4] < .1: continue
            lx, lz = spec.yaw_xz(-math.degrees(b[6]) if len(b) == 7 else -math.degrees(math.atan2(b[6], b[7])), x - b[0], z - b[2]); assert not (abs(lx) < b[3] and abs(lz) < b[5]), s["name"]


@pytest.mark.parametrize("wish,check", [
    ({"background": "shelf"}, lambda s: "shelf behind" in s["name"]), ({"side": "left"}, lambda s: s["_u"] < .5), ({"seat": "chair"}, lambda s: s["subject"].get("seat") == "chair"),
    ({"seat": "desk"}, lambda s: "at the desk" in s["name"]), ({"lens": "1x"}, lambda s: s["lens"] == "1x"), ({"seat": "standing"}, lambda s: s["subject"]["pose"] == "standing")])
def test_wishes_are_kept(wish, check):
    J = demo(); S = find_shots(J, 4, wish=wish, budget_s=2); assert len(S) >= 2; lens, crop = framing.lenses(J)
    for s in S:
        Q = view.scene_for(J, s["preset"], view.chair_at(J, s["subject"])); V = view.to_numbers(Q, s); e = Q.A.marks[int(V[view.POSE]), 1]; y = V[view.PYAW]
        s["_u"] = framing.project(*s["pos"], V[view.YAW], V[view.PITCH], V[view.TU], V[view.TV], V[view.PX] + math.sin(y) * e[2], e[1], V[view.PZ] + math.cos(y) * e[2])[0]; assert check(s), (wish, s["name"], s["_u"])


def test_impossible_wishes_say_so():
    with pytest.raises(ValueError, match="bookshelf"): find_shots(demo(), wish={"background": "piano"})
    J = demo(); J["objects"] = [o for o in J["objects"] if o["kind"] != "bed"]; info = {}; assert find_shots(J, wish={"seat": "bed"}, budget_s=2, info=info) == [] and "ask for less" in info["note"]


def test_a_person_who_stays_put():
    J = demo(); me = {"pos": [1.6, 0, 2.0], "yaw_deg": 200, "pose": "standing", "height": 1.8}
    for s in find_shots(J, 3, subject=me, budget_s=2): assert math.dist(s["subject"]["pos"], me["pos"]) < .02 and s["subject"]["height"] == 1.8


def test_things_without_a_person():
    J = demo(); S = find_shots(J, shots=("BROLL",), budget_s=2); assert not spec.validate({**J, "shots": S})
    assert len(S) >= 3 and all(s["subject"] is None and s["hero"] for s in S) and len({s["hero"] for s in S}) >= 3


@pytest.mark.parametrize("aspect", ["16:9", "9:16"])
def test_any_room(aspect):
    """Concave, turned by 13 degrees, empty, and without a chair."""
    for J in (make_room(2, 13), make_room(5)): assert len(find_shots(J, 4, aspect=aspect, budget_s=2)) >= 3
    J = make_room(3); J["objects"], J["lights"], J["light_presets"] = [], [], {}; assert len(find_shots(J, 3, aspect=aspect, budget_s=2)) >= 1


def test_turning_the_room_does_not_change_the_best_score():
    a, b = make_room(1), turned(make_room(1), 31); A, B = (max(s["score"] for s in find_shots(J, 4)) for J in (a, b)); assert abs(A - B) < 4


def test_backdrops():
    R = backdrops(demo()); assert R[0]["score"] >= R[-1]["score"] and R[0]["why"] and R[0]["shot"] and {w for r in R for w in r["walls"]} == {0, 1, 2, 3}
    window = [r for r in R if "window" in r["name"]]; assert window and all(any("behind you" in t or "dark" in t for t in r["against"]) or r["score"] < R[0]["score"] for r in window)
