"""The answer format and its checks, on the invented room where every corner is known."""
import copy
import json

import numpy as np
import pytest

from roomtwin.capture import objects as O, size, tasks as T
from tests.capture.conftest import HERE, demo_views, invented, perfect_answers, true_at, true_point


def test_good_answers_pass_and_triangulate_to_the_true_corners(demo, views):
    A = perfect_answers(demo, views, noise=0.7)                 # what zoomed crops gave in the research
    err, _ = T.check(A, views)
    assert not err, err[:5]
    truth = {o["id"]: o for o in demo["objects"]}
    d = [np.linalg.norm(r["xyz"] - true_point(truth[i], true_at(truth[i]["kind"], n)))
         for i, pts in T.triangulated(A, views).items() for n, r in pts.items() if r["angle_deg"] > 10]
    assert len(d) > 40 and np.median(d) < 0.006 and np.percentile(d, 95) < 0.02


def obj(A, i):
    return next(o for o in A["objects"] if o["id"] == i)


def swap(named):
    f = lambda n: n.replace("left", "#").replace("right", "left").replace("#", "right")
    return {f(n): v for n, v in named.items()}


def test_swapped_left_and_right_is_found_in_the_right_photo(demo, views):
    A = perfect_answers(demo, views, noise=0.7)
    shelf = obj(A, "shelf"); photo = list(shelf["points"])[1]
    shelf["points"][photo] = swap(shelf["points"][photo])
    err, _ = T.check(A, views)
    assert [e for e in err if e["object"] == "shelf" and e.get("photo") == photo and "swapped" in e["text"]], err
    assert not [e for e in err if e["object"] != "shelf"]


def test_mirrored_table_top_is_found_even_in_a_single_photo(demo, views):
    A = perfect_answers(demo, views)
    desk = obj(A, "desk"); photo = max(desk["points"], key=lambda n: len(desk["points"][n]))
    desk["points"][photo] = swap(desk["points"][photo])
    err, _ = T.check({"schema": T.SCHEMA, "objects": [desk]}, views)
    assert any("mixed up" in e["text"] and e["photo"] == photo for e in err)


def test_one_wrong_reading_is_blamed_on_its_photo(demo, views):
    A = perfect_answers(demo, views, noise=0.7)
    pts = obj(A, "wardrobe")["points"]
    photo = next(n for n in pts if "top_front_left" in pts[n])
    pts[photo]["top_front_left"][0] += 45
    err, _ = T.check(A, views)
    assert [(e["object"], e["photo"], e["point"]) for e in err] == [("wardrobe", photo, "top_front_left")]


@pytest.mark.parametrize("change, says", [
    (lambda o: o.update(kind="spaceship"), "unknown kind"), (lambda o: o.update(on="moon"), "\"on\" is"), (lambda o: o.update(id="My Desk"), "short lower-case"),
    (lambda o: o["boxes"].update(IMG_9999=[0, 0, 9, 9]), "does not exist"), (lambda o: o["points"]["IMG_4102"].update(nose=[5, 5]), "no point"),
    (lambda o: o["points"]["IMG_4102"].update(top_front_left=[5, 1500]), "far outside"), (lambda o: o["points"]["IMG_4102"].update(top_front_left=[5]), "give [x, y]"),
    (lambda o: o.update(tags=["ugly"]), "unknown tag")])
def test_mistakes_get_a_clear_sentence(demo, views, change, says):
    A = perfect_answers(demo, views)
    change(obj(A, "desk"))
    err, _ = T.check(A, views)
    assert any(says in e["text"] for e in err), err


def test_movable_objects_are_not_mixed_between_sessions(demo):
    views = demo_views(lambda i: int(i >= 7))
    A = perfect_answers(demo, views)
    moved = copy.deepcopy(demo)
    o = next(o for o in moved["objects"] if o["id"] == "desk"); o["pos"][0] += .4
    B = perfect_answers(moved, views)
    desk = obj(A, "desk"); desk["movable"] = True
    for n, v in views.items():
        if v.session == 1 and n in obj(B, "desk")["points"]:
            desk["points"][n] = obj(B, "desk")["points"][n]; desk["boxes"][n] = obj(B, "desk")["boxes"][n]
    err, _ = T.check(A, views)
    assert not err, err[:3]
    desk["movable"] = False
    assert T.check(A, views)[0]


def test_sizes_from_corners(demo, views):
    A = perfect_answers(demo, views, noise=0.7)
    assert size.measured(A, views, "desk width") == pytest.approx(1.5, abs=.01)
    assert size.measured(A, views, "bookshelf height") == pytest.approx(1.75, abs=.02)
    assert size.measured(A, views, "unicorn width") is None and size.measured(A, views, "desk colour") is None


def renamed(o, *pairs):
    """The object with names exchanged the same way in every photo. What is fixed to one end (a lid, a headboard) only changes sides."""
    def new(n):
        for a, b in pairs:
            if a in n and not (a == "front" and n.replace("front", "back") not in T.KINDS[o["kind"]].points) or b in n and not (a == "front" and n.replace("back", "front") not in T.KINDS[o["kind"]].points):
                n = n.replace(a, "#").replace(b, a).replace("#", b)
        return n
    return {**o, "points": {p: {new(n): q for n, q in named.items()} for p, named in o["points"].items()}}


LR, FB = ("left", "right"), ("front", "back")


def readings(demo):
    """The reading by eye of the demo room, and what a careful reader would give in the two other rooms."""
    yield "demo", demo, demo_views(), json.loads((HERE / "demo_answers.json").read_text())
    for name in ("altbau", "tiny"):
        J, V = invented(name); A = perfect_answers(J, V, noise=1.0)
        for o in A["objects"]:
            o["against_wall"] = o["kind"] in ("shelf", "wardrobe", "cabinet", "frame")
        yield name, J, V, A


def test_corners_named_wrongly_in_the_same_way_in_every_photo_are_noticed(demo):
    """Every corner fits in space then, but the thing would stand mirrored or turned round."""
    missed, tried = [], 0
    for name, J, V, A in readings(demo):
        err, _ = T.check(A, V, scene=J)
        assert not err, (name, err[:3])                          # and nobody is accused who named them well
        for o in A["objects"]:
            if o["kind"] not in {*T.FRONT_FREE, "chair", "office_chair"}:
                continue
            turned = [(LR,)] + [(LR, FB)] * (o["kind"] in ("desk", "laptop", "shelf", "wardrobe", "sofa", "cabinet") and any("back" in n for p in o["points"].values() for n in p))
            for pairs in turned:
                tried += 1
                err, _ = T.check({**A, "objects": [renamed(q, *pairs) if q is o else q for q in A["objects"]]}, V, scene=J)
                if not [e for e in err if e["object"] == o["id"] and ("mixed up" in e["text"] or "exchanged" in e["text"])]:
                    missed.append((name, o["id"], len(pairs)))
    assert not missed and tried > 30


def test_unlikely_but_true_can_be_confirmed(demo, views):
    A = json.loads((HERE / "demo_answers.json").read_text())
    k = next(i for i, o in enumerate(A["objects"]) if o["kind"] == "monitor"); A["objects"][k] = renamed(A["objects"][k], LR)
    err, _ = T.check(A, views, scene=demo); assert len(err) == 1 and "sure" in err[0]["text"]
    A["objects"][k]["sure"] = True
    err, notes = T.check(A, views, scene=demo)
    assert not err and any("look at a wall" in n["text"] for n in notes)


def test_a_picture_does_not_stand_on_the_floor(demo, views):
    A = perfect_answers(demo, views); assert not T.check(A, views)[0]
    obj(A, "poster")["on"] = "floor"; err, _ = T.check(A, views)
    assert [e["object"] for e in err] == ["poster"] and "1.45 m above the floor" in err[0]["text"]


def test_a_size_no_such_thing_has_is_questioned(demo, views):
    A = perfect_answers(demo, views); obj(A, "wardrobe")["kind"] = "purifier"            # 1.5 x 2.1 m
    assert any("comes out 1.50 m wide" in e["text"] for e in T.check(A, views, scene=demo)[0])


@pytest.mark.parametrize("change, says", [
    (lambda o: o.update(tags=None), "\"tags\" is null"), (lambda o: o.update(attrs=None), "\"attrs\" is null"), (lambda o: o["boxes"].update(IMG_4101=None), "its box is null"),
    (lambda o: o["points"].update(IMG_4101=[[1, 2]]), "name each corner"), (lambda o: o["points"]["IMG_4101"].update(top_front_left=None), "leave the point out"), (lambda o: o.update(points=3), "\"points\" is 3")])
def test_slips_in_the_file_name_object_photo_and_corner(demo, views, change, says):
    A = perfect_answers(demo, views); change(obj(A, "desk")); err, _ = T.check(A, views)
    assert len(err) == 1 and err[0]["object"] == "desk" and says in err[0]["text"]
    assert "IMG_4101" in O._line(err[0]) or not any(w in says for w in ("box", "corner", "point out"))
    A["objects"].append("lamp"); assert T.stage(A) == "points" and "every object is" in T.check(A, views)[0][-1]["text"]


def test_a_thing_without_readable_corner_is_listed_not_asked_for_again(demo, views):
    A = perfect_answers(demo, views); obj(A, "poster")["points"] = {}
    assert T.stage(A) == "done" and not T.check(A, views)[0]
    obj(A, "desk")["points"] = {}
    assert any("has no readable corner" in e["text"] and e["object"] == "laptop" for e in T.check(A, views)[0])        # nothing can stand on it then
    for o in A["objects"]:
        o["points"] = {}
    assert T.stage(A) == "points"                                                       # an empty template is not a reading


def test_stage():
    assert T.stage(None) == "inventory"
    assert T.stage({"objects": [{"id": "a", "points": {"x": {}}}, {"id": "b"}]}) == "points"
    assert T.stage({"objects": [{"id": "a", "points": {"x": {"top": [1, 2]}}}]}) == "done"


def test_a_real_reading_of_the_demo_photos(views, demo):
    """demo_answers.json was read by eye from the task sheets (nobody looked at the truth): how good is that way of working?"""
    A = json.loads((HERE / "demo_answers.json").read_text())
    err, _ = T.check(A, views)
    assert not err, err
    t = T.triangulated(A, views)
    assert np.median([r["worst_px"] for q in t.values() for r in q.values()]) < 1.5
    for what, true in (("desk width", 1.5), ("desk height", .74), ("bookshelf height", 1.75), ("laptop width", .31)):
        assert size.measured(A, views, what) == pytest.approx(true, abs=.03), what
    truth = {o["id"]: o for o in demo["objects"]} | {"poster_1": next(o for o in demo["objects"] if o["id"] == "poster")}
    d = {(i, n): np.linalg.norm(r["xyz"] - true_point(truth[i], true_at(truth[i]["kind"], n))) for i in ("desk", "shelf", "wardrobe", "laptop", "poster_1")
         for n, r in t[i].items() if not n.startswith("foot_") and true_at(truth[i]["kind"], n)}
    assert len(d) > 15 and np.median(list(d.values())) < .012 and np.percentile(list(d.values()), 90) < .03, d      # stiff things: about 1 cm
    door = next(o for o in A["objects"] if o["kind"] == "door")
    assert O._door_height(door, A, views) == pytest.approx(2.03, abs=.02)
    wrong = json.loads(json.dumps(A)); bed = obj(wrong, "bed")["points"]["IMG_4109"]
    bed["mattress_front_left"] = bed.pop("mattress_front_right")                   # the mistake that was made at first
    assert any("looks like mattress_front_right" in e["text"] for e in T.check(wrong, views)[0])
