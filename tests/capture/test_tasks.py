"""The answer format and its checks, on the invented room where every corner is known."""
import copy
import json

import numpy as np
import pytest

from roomtwin.capture import objects as O, size, tasks as T
from tests.capture.conftest import HERE, demo_views, perfect_answers, true_at, true_point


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
