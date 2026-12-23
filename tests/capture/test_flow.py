"""The steps around the measuring: walls nobody photographed, sheets, the automatic reader, the command line's messages."""
import json

import numpy as np
import pytest

from roomtwin import cli, shell, shell_planes as sp, spec
from roomtwin.capture import auto, new as N, objects as O, sheets, tasks as T
from roomtwin.capture.rooms import Room
from tests.capture.conftest import demo_views, perfect_answers

W, D, H = 4.2, 3.4, 2.6                                               # an empty box room, centre at 0


def looking(pos, yaw, pitch, f=300, w=384, h=512):
    """A camera with the exact depth map of the box room."""
    y, p = np.radians([yaw, pitch])
    fwd = np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)]); right = np.cross(fwd, [0, 1., 0]); right /= np.linalg.norm(right)
    R = np.array([right, -np.cross(right, fwd), fwd]); pos = np.array(pos, float); K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.]])
    yy, xx = np.mgrid[0:h, 0:w] + .5
    ray = np.c_[(xx.ravel() - w / 2) / f, (yy.ravel() - h / 2) / f, np.ones(w * h)] @ R
    with np.errstate(divide="ignore"):
        z = np.min([np.where(ray[:, a] * s > 1e-9, (lim - pos[a]) / ray[:, a], np.inf) for a, s, lim in ((0, 1, W / 2), (0, -1, -W / 2), (1, 1, H), (1, -1, 0), (2, 1, D / 2), (2, -1, -D / 2))], axis=0)
    rng = np.random.default_rng(int(yaw) + 7)
    v = sp.View(f"v{yaw}", K, R, -R @ pos, w, h, (z + rng.normal(0, .004, z.shape)).reshape(h, w))
    v.image = lambda max_side=0: (np.full((h, w, 3), 200, np.uint8), K)
    return v


def scene(cams):
    s = sp.Scene.__new__(sp.Scene)
    s.method_dir, s.s, s.views = ".", 1.0, cams
    s._collect(); s.P = s.DP[::3]; s.col = np.zeros_like(s.P)
    return s


ALL = [looking((x, 1.5, z), yaw, pitch) for x, z, yaw, pitch in ((1.2, 1, 215, -8), (-1.2, 1, 145, -8), (1.2, -1, 325, -8), (-1.2, -1, 35, -8), (0, 0, 90, 12), (0, 0, 270, 12))]
LOW = [looking((x, 1.5, z), yaw, -38) for x, z, yaw in ((1.2, 1, 215), (-1.2, 1, 145), (.2, 1.2, 180), (-.3, -.8, 95), (.3, -.8, 265))]      # never the ceiling nor the wall at +z


def test_walls_and_ceiling_of_a_box_room():
    g = shell.detect_structure(scene(ALL), photo_refine=False, assume_height=2.6)
    assert not g["assumed"] and len(g["walls"]) == 4 and g["H"] == pytest.approx(H, abs=.01)
    assert g["floor_area_m2"] == pytest.approx(W * D, rel=.01)


def test_a_room_with_no_photo_of_ceiling_and_one_wall_is_completed_and_says_so():
    with pytest.raises(SystemExit):
        shell.detect_structure(scene(LOW), photo_refine=False)
    g = shell.detect_structure(scene(LOW), photo_refine=False, assume_height=2.6)
    assert g["H"] == pytest.approx(2.6, abs=.1) and len(g["walls"]) == 4
    assert "ceiling" in g["assumed"] and sum(a.startswith("wall at") for a in g["assumed"]) == 1
    P = np.array(g["polygon_xz"]); assert np.ptp(P[:, 0]) == pytest.approx(W, abs=.03) and .5 * D < np.ptp(P[:, 1]) < D + .1


# --------------------------------------------------------------------------------------------------- a room on disk

@pytest.fixture
def room(tmp_path, demo, monkeypatch):
    """rooms/x with the demo cameras and grey photos."""
    import cv2
    from tests.capture.conftest import HERE
    (tmp_path / "x/private/photos").mkdir(parents=True)
    cams = json.loads((HERE / "demo_cams.json").read_text()); cams = cams["cams"] if isinstance(cams, dict) else cams
    for c in cams:
        cv2.imwrite(str(tmp_path / f"x/private/photos/{c['name']}.jpg"), np.full((c["height"], c["width"], 3), 180, np.uint8))
    (tmp_path / "x/cams.json").write_text(json.dumps(cams))
    return Room(tmp_path / "x")


def names(d):
    return sorted(p.name for p in d.iterdir())


def test_object_step_from_nothing_to_checked(room, demo, views, capsys):
    assert O.objects(room.root, tasks_only=True) == O.WAITING                       # 1: what is there?
    assert len([n for n in names(room.tasks / "1_inventory") if n.endswith(".jpg")]) == len(views)
    full = perfect_answers(demo, views, noise=.7)
    room.answers_path.write_text(json.dumps({**full, "objects": [{k: v for k, v in o.items() if k != "points"} for o in full["objects"]]}))
    assert O.objects(room.root, tasks_only=True) == O.WAITING                       # 2: where are its corners?
    task = json.loads((room.tasks / "2_points/task.json").read_text())
    assert {o["id"] for o in task["objects"]} == {o["id"] for o in full["objects"]}
    for o in task["objects"]:
        assert 1 <= len(o["sheets"]) <= 4 and all((room.tasks / "2_points" / f).exists() for f in o["sheets"].values())
    wrong = json.loads(json.dumps(full)); desk = next(o for o in wrong["objects"] if o["id"] == "desk")
    photo = next(n for n, p in desk["points"].items() if "top_front_right" in p); desk["points"][photo]["top_front_right"][1] -= 60
    room.answers_path.write_text(json.dumps(wrong)); capsys.readouterr()
    assert O.objects(room.root, tasks_only=True) == O.WAITING                       # 3: this one does not fit
    said = capsys.readouterr().out
    assert "desk" in said and photo in said and "top_front_right" in said and any(photo in n for n in names(room.tasks / "3_recheck"))
    room.answers_path.write_text(json.dumps(full))
    assert O.objects(room.root, tasks_only=True) == 0 and "agree to" in capsys.readouterr().out
    assert (room.overlays / "all_answers.jpg").exists()


def test_broken_json_is_named(room):
    room.answers_path.write_text("{ not json")
    with pytest.raises(SystemExit, match="not valid JSON"):
        O.objects(room.root)


def test_best_photos_are_different_and_whole(demo, views):
    A = perfect_answers(demo, views)
    for o in A["objects"]:
        got = sheets.best_photos(o, views)
        assert 1 <= len(got) <= 4 and set(got) <= set(o["boxes"]) and len(got) == min(4, len(o["boxes"]))


def test_pages_keep_every_picture_and_stay_small():
    ims = [(f"p{i}", np.full((h, w, 3), 0, np.uint8)) for i, (h, w) in enumerate(((1500, 900), (700, 600), (700, 700), (400, 700), (300, 1500), (1540, 1540)))]
    P = sheets._pages(ims)
    assert sorted(n for p in P for n in p["names"]) == [n for n, _ in ims]
    assert all(max(p["image"].shape[:2]) <= 1580 for p in P) and sum((p["image"] == 0).all(2).sum() for p in P) == sum(i.shape[0] * i.shape[1] for _, i in ims)


def test_automatic_reader_with_a_fake_claude(room, demo, views, monkeypatch):
    """Nothing leaves this machine here: the function that calls `claude` is replaced."""
    full = perfect_answers(demo, views, noise=.7); asked = []

    def fake(prompt, folder, model, timeout=0):
        asked.append(folder.name)
        if folder.name == "1_inventory":
            return [{k: v for k, v in o.items() if k != "points"} for o in full["objects"]]
        return [{"id": o["id"], "points": o["points"]} for o in full["objects"] if f'"{o["id"]}"' in prompt]
    monkeypatch.setattr(auto, "claude", fake)
    assert O.objects(room.root, tasks_only=True, auto=True) == 0
    assert asked.count("1_inventory") == 1 and asked.count("2_points") == len(full["objects"]) and T.stage(room.answers()) == "done"


# --------------------------------------------------------------------------------------------------- command line

def test_missing_parts_and_files_give_one_clear_sentence(tmp_path):
    with pytest.raises(SystemExit, match="not part of this version yet"):
        cli.part("no_such_part", "The test part")
    with pytest.raises(SystemExit, match="First run:  roomtwin new"):
        O.objects(tmp_path / "nothing")


def test_doors_become_openings_and_the_empty_room_is_valid(room):
    room.shell_path.write_text(json.dumps(dict(H=2.61, polygon_xz=[[0, 0], [0, 3], [4, 3], [4, 0]], walls=[dict(index=i, length_m=l) for i, l in enumerate((3, 4, 3, 4))],
                                               openings=[dict(wall=1, kind="door", s0=-.02, s1=.8, y0=.03, y1_model=2.04, top_bounded=True)])))
    N.write_empty_room(room)
    J = spec.load(room.room_json)
    assert J["room"]["openings"][0] | {"source": 0} == dict(wall=1, kind="door", s0=0, s1=.8, y0=0, y1=2.04, source=0) and J["objects"] == []
    J["objects"] = [dict(id="desk", kind="desk", name="Desk", pos=[1, 0, 1], yaw_deg=0, size=[1.2, .74, .6], mat={"kind": "wood"})]; spec.save(J, room.room_json)
    N.write_empty_room(room)
    assert [o["id"] for o in spec.load(room.room_json)["objects"]] == ["desk"]       # finding the walls again keeps the furniture


def test_a_step_that_queues_says_so_and_a_failing_step_shows_its_log(tmp_path, capsys):
    import sys
    log = tmp_path / "log/x.txt"
    N.run([sys.executable, "-c", "import time; print('[gpulock] waiting for: pid 1', flush=True); time.sleep(3.6); print('[gpulock] acquired', flush=True)"], log)
    assert "waiting for it" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="exit 4(.|\n)*this is why"):
        N.run([sys.executable, "-c", "print('this is why'); raise SystemExit(4)"], log)
