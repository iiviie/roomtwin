"""The steps around the measuring: walls nobody photographed, sheets, the automatic reader, the command line's messages."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from roomtwin import cli, shell, shell_planes as sp, spec
from roomtwin.capture import auto, new as N, objects as O, overlay, scale as sc, sheets, tasks as T
from roomtwin.capture.rooms import Room
from tests.capture.conftest import SEEN, demo_views, hints_for, perfect_answers
from tests.capture.test_measure import phone_photo

W, D, H = 4.2, 3.4, 2.6                                               # an empty box room, centre at 0


def looking(pos, yaw, pitch, f=300, w=384, h=512, box=None):
    """A camera with the exact depth map of the box room; box = (low corner, high corner) of a thing in it."""
    y, p = np.radians([yaw, pitch])
    fwd = np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)]); right = np.cross(fwd, [0, 1., 0]); right /= np.linalg.norm(right)
    R = np.array([right, -np.cross(right, fwd), fwd]); pos = np.array(pos, float); K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.]])
    yy, xx = np.mgrid[0:h, 0:w] + .5
    ray = np.c_[(xx.ravel() - w / 2) / f, (yy.ravel() - h / 2) / f, np.ones(w * h)] @ R
    with np.errstate(divide="ignore"):
        z = np.min([np.where(ray[:, a] * s > 1e-9, (lim - pos[a]) / ray[:, a], np.inf) for a, s, lim in ((0, 1, W / 2), (0, -1, -W / 2), (1, 1, H), (1, -1, 0), (2, 1, D / 2), (2, -1, -D / 2))], axis=0)
        if box:
            t = np.array([(np.array(c, float) - pos) / ray for c in box]); near, far = t.min(0).max(1), t.max(0).min(1)
            z = np.where((near < far) & (near > 0), near, z)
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


def test_a_wardrobe_in_the_corner_is_no_alcove():
    """In "flat" one photo showed the wardrobe and nothing of the walls beside it, so its front and side became walls. The room goes on over its top: that decides."""
    cams = [looking(p, yaw, pitch, box=((-2.1, 0, .5), (-1.4, 2.0, 1.7))) for p, yaw, pitch in (((1.2, 1.5, 1), 215, -8), ((1.2, 1.5, -1), 325, -8), ((0, 1.5, 0), 90, 12), ((.2, 1.5, -.9), 180, 5), ((1, 1.5, .9), 275, -8))]
    g = shell.detect_structure(scene(cams), photo_refine=False, assume_height=2.6); assert len(g["walls"]) == 4 and g["floor_area_m2"] == pytest.approx(W * D, rel=.02)
    front = min(g["wall_candidates"], key=lambda c: abs(c["coord"] + 1.4) + c["axis"]); assert abs(front["coord"] + 1.4) < .02 and front["seen_over_m"] == pytest.approx(1.2, abs=.11)
    assert all(c["seen_over_m"] < .2 for c in g["wall_candidates"] if c["structural"])
    seen = lambda covered, reach, empty, over: sp.is_structural(dict(covered_m=covered, ceiling_reach_m=reach, exterior_empty_m=empty, seen_over_m=over, outermost=True), 2.9)
    assert not seen(1.2, 0, 0, 1.2) and not seen(.9, 0, .6, .9)                    # front and side of that wardrobe
    assert seen(2.5, 0, 2.0, 1.0) and seen(4.8, 4.0, 2.8, 1.1)                      # true walls of room1 and "studio": stray points behind them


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


# --------------------------------------------------------------------------------------------------- roomtwin new, with the slow steps replaced

@pytest.fixture
def quick(monkeypatch):
    """`new` whose cameras, depth and walls come at once. -> list of the steps that ran; raise in `stop` to interrupt one."""
    ran, stop = [], set()

    def fake(name, fn):
        def g(*a, **k):
            ran.append(name)
            if name in stop:
                raise KeyboardInterrupt
            return fn(*a, **k)
        monkeypatch.setattr(N, name, g)
    fake("_photos", N._photos)
    fake("_cameras", lambda r: (r.recon.mkdir(parents=True, exist_ok=True), (r.recon / "recon.npz").write_text("x")))
    fake("_mono", lambda r: (r.mono.mkdir(parents=True, exist_ok=True), (r.mono / "depths.npz").write_text("x")))

    def measure(r, ask=True):
        n = [i["name"] for i in json.loads((r.images / "photos.json").read_text())]
        r.cams.write_text(json.dumps([dict(name=m, K=np.eye(3).tolist(), R=np.eye(3).tolist(), t=[1, 1, 1], width=4, height=4, session=0) for m in n]))
        r.transform.write_text(json.dumps(dict(scale=1.0, R=np.eye(3).tolist(), t=[0, 0, 0]))); r.note(scale=sc.combine(hints_for(SEEN["demo"])), ceiling_m=None)
    fake("measure", measure)
    fake("run", lambda cmd, log: (cmd[-1] / "work/depth").mkdir(parents=True, exist_ok=True) or (cmd[-1] / "work/depth/stats.json").write_text("{}"))

    def walls(r):
        g = dict(H=2.5, polygon_xz=[[0, 0], [0, 3], [4, 3], [4, 0]], openings=[], assumed=[]); g["walls"] = [dict(index=i, length_m=l) for i, l in enumerate((3, 4, 3, 4))]; r.shell_path.write_text(json.dumps(g))
    fake("find_walls", walls)
    monkeypatch.setattr(overlay, "shell_overlays", lambda r: ((r.root / "private/checks").mkdir(parents=True, exist_ok=True), (r.root / "private/checks/walls_all.jpg").write_text("x")))
    return ran, stop


ALL_STEPS = ["_photos", "_cameras", "_mono", "measure", "run", "find_walls"]


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "in"; d.mkdir()
    for i in range(4):
        phone_photo(d / f"p{i}.jpg", size=(400 + i, 300))
    return d


def test_new_never_ignores_what_it_is_given(quick, folder, tmp_path, capsys):
    ran, _ = quick; out = tmp_path / "x"
    N.new(folder, out); assert ran == ALL_STEPS
    ran.clear(); N.new(folder, out); assert ran == [] and "6/6 Walls, ceiling and openings: already there" in capsys.readouterr().out
    N.new(folder, out, known=["ceiling=2.60"])                                       # on a finished room: applied, nothing repeated
    assert ran == [] and Room(out).scene()["room"]["height"] == pytest.approx(2.60) and "Size corrected by +4.0 %" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="Did you mean"):
        N.new(folder, out, known=["celing=2.60"])
    with pytest.raises(SystemExit, match="not a folder"):
        N.new(tmp_path / "nope", out)
    with pytest.raises(SystemExit, match="--redo photos"):
        N.new(folder, out, gap_min=5)
    other = tmp_path / "other"; other.mkdir(); [phone_photo(other / f"q{i}.jpg") for i in range(4)]
    with pytest.raises(SystemExit, match="made from other photos"):
        N.new(other, out)
    assert ran == []
    phone_photo(folder / "p9.jpg", size=(500, 300)); capsys.readouterr()              # "a photo towards it makes it real"
    N.new(folder, out); said = capsys.readouterr().out
    assert ran == ALL_STEPS and "1 new (p9.jpg)" in said and len(Room(out).views()) == 5
    assert Room(out).scene()["room"]["height"] == pytest.approx(2.60)                 # the length given earlier still counts
    (folder / "p0.jpg").unlink(); ran.clear(); N.new(folder, out)
    assert ran == ALL_STEPS and not (out / "private/photos/p0.jpg").exists() and "p0" not in Room(out).views()
    ran.clear(); N.new(other, out, redo="photos"); assert ran == ALL_STEPS and list(Room(out).views()) == ["q0", "q1", "q2", "q3"]


def test_an_interrupted_run_goes_on_and_an_interrupted_redo_too(quick, folder, tmp_path):
    ran, stop = quick; out = tmp_path / "x"
    for i, s in enumerate(ALL_STEPS):                                               # stopped in every step, one after the other
        ran.clear(); stop.add(s)
        with pytest.raises(KeyboardInterrupt):
            N.new(folder, out)
        assert ran[-1] == s and ran[0] == ALL_STEPS[max(0, i - 1)]
        stop.clear()
    ran.clear(); N.new(folder, out); assert ran == ["find_walls"]
    J = spec.load(out / "room.json"); J["objects"] = [dict(id="desk", kind="desk", pos=[1, 0, 1])]; spec.save(J, out / "room.json")
    ran.clear(); stop.add("measure")
    with pytest.raises(KeyboardInterrupt):
        N.new(folder, out, redo="cameras")
    stop.clear(); ran.clear(); N.new(folder, out)                                     # without --redo: the old cams.json must not count
    assert ran == ["measure", "run", "find_walls"] and spec.load(out / "room.json")["objects"] == []       # new walls: the old places mean nothing
    assert json.loads((out / "work/room_before_redo.json").read_text())["objects"][0]["id"] == "desk"
    r = Room(out); (out / "room.json").unlink(); ran.clear(); N.new(folder, out)
    assert ran == ["find_walls"] and r.room_json.exists()


def test_a_step_that_queues_says_so_and_a_failing_step_shows_its_log(tmp_path, capsys):
    log = tmp_path / "log/x.txt"
    N.run([sys.executable, "-c", "import time; print('[gpulock] waiting for: pid 1', flush=True); time.sleep(3.6); print('[gpulock] acquired', flush=True)"], log)
    assert "waiting for it" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="exit 4(.|\n)*this is why"):
        N.run([sys.executable, "-c", "print('this is why'); raise SystemExit(4)"], log)


def test_wall_pictures_follow_the_room_and_the_overview_holds_each_photo_once(room, demo):
    import cv2
    room.recon.mkdir(parents=True); np.savez(room.recon / "points.npz", xyz=np.random.default_rng(0).uniform(-1, 1, (500, 3)), rgb=np.zeros((500, 3), np.uint8))
    spec.save({"schema": spec.SCHEMA, "room": demo["room"]}, room.room_json); out = room.root / "private/checks"
    overlay.shell_overlays(room); first = cv2.imread(str(out / "walls_all.jpg")).shape; plan = (out / "plan.png").read_bytes()
    (out / "walls_IMG_gone.jpg").write_bytes(b"x")
    cli.main(["wall", str(room.root), "1", "--move", "0.4"])
    assert cv2.imread(str(out / "walls_all.jpg")).shape == first and (out / "plan.png").read_bytes() != plan and not (out / "walls_IMG_gone.jpg").exists()


def test_the_pictures_to_check_are_drawn_again_after_the_furniture_step(room, demo, monkeypatch):
    drawn = []; monkeypatch.setitem(sys.modules, "roomtwin.fit", SimpleNamespace(fit=lambda J, A, V: {**J, "objects": [], "lights": []}))
    monkeypatch.setattr(overlay, "object_overlays", lambda r, J: drawn.append("objects")); monkeypatch.setattr(overlay, "contact", lambda *a: None)
    monkeypatch.setattr(overlay, "shell_overlays", lambda r: drawn.append("walls"))
    spec.save({"schema": spec.SCHEMA, "room": demo["room"]}, room.room_json)
    assert O.fit(room, {"objects": []}) == 0 and drawn == ["objects", "walls"]
