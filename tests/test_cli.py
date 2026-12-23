"""The command line from a finished room to shots, light, Blender file and page: what it does, and what it says when something is wrong. The way from photos to the room: tests/capture."""
import copy, json, os, pathlib, shutil
import pytest
from roomtwin import cli, direct, spec
from roomtwin.capture.rooms import Room

REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture
def room(tmp_path):
    d = tmp_path / "x"; d.mkdir(); shutil.copy(REPO / "rooms/demo/room.json", d); return d


def said(capsys, *args): cli.main([str(a) for a in args]); return capsys.readouterr().out


def stops(match, *args):
    with pytest.raises(SystemExit, match=match): cli.main([str(a) for a in args])


def test_wrong_input_gives_one_sentence_that_helps(room, tmp_path):
    stops("First run:  roomtwin new", "light", tmp_path / "nothing"); stops("Start with:  roomtwin new", "status", tmp_path / "nothing"); stops("from 1 to", "light", room, "--shot", 999); stops('has "moon"', "light", room, "--shot", "moon"); stops("First run:  roomtwin blend", "pictures", room)
    stops("write it as background=shelf", "shots", room, "--wish", "shelf"); stops("no 'moon' in this room", "shots", room, "--when", "night", "--aspect", "16:9", "--wish", "background=moon")
    J = spec.load(room / "room.json"); J.update(objects=[], shots=[], lights=[], light_presets={}); spec.save(J, room / "room.json")
    for c in ("shots", "blend", "view"): stops("First run:  roomtwin objects", c, room)
    stops("No shots yet", "shots", room, "--list"); stops("First run:  roomtwin shots", "light", room)


def test_the_list_and_the_light_mean_the_same_numbers(room, capsys):
    t = said(capsys, "shots", room, "--list"); J = spec.load(room / "room.json"); L = spec.in_order(J["shots"]); assert all(f"{i:3d}. " in t and s["name"] in t for i, s in enumerate(L, 1)); assert t.index("In the evening") < t.index("By day") < t.index("Looking around")
    n = next(i for i, s in enumerate(L, 1) if s["group"] == "desk"); before = (room / "room.json").read_text(); t = said(capsys, "light", room, "--shot", n); assert L[n - 1]["name"] in t and "lamps as they are in the room today" in t and all(s in t for s in L[n - 1]["steps"]); assert (room / "room.json").read_text() == before      # explaining changes nothing


def test_shots_are_planned_and_saved_and_what_was_made_by_hand_stays(room, capsys):
    was = spec.load(room / "room.json"); hand = [s["name"] for s in was["shots"] if s.get("by") != "direct"]; t = said(capsys, "shots", room, "--when", "night", "--aspect", "16:9", "--kind", "detail", "--count", 1); J = spec.load(room / "room.json")
    new = [s for s in J["shots"] if s.get("group") == "detail" and s.get("when") == "night" and s.get("aspect") == "16:9"]; assert len(new) == 1 and new[0]["name"] in t and new[0]["preset"] in J["light_presets"]; assert [s["name"] for s in J["shots"] if s.get("by") != "direct"] == hand; assert "roomtwin blend" in said(capsys, "status", room)


def test_frames_kept_in_blender_go_into_the_room_and_deleted_ones_leave(room):
    f = room / "room.json"; (room / "parts").mkdir(); J = spec.load(f); s = {**copy.deepcopy(J["shots"][0]), "name": "My frame", "by": "me", "preset": "My frame"}; P = {"My frame": {**J["light_presets"][J["shots"][0]["preset"]], "by": "me"}}
    K = direct.keep(f, [s], P); assert K["shots"][-1]["name"] == "My frame" and spec.load(f)["light_presets"]["My frame"]["by"] == "me" and json.loads((room / "parts/zz_mine.json").read_text())["shots"][0]["name"] == "My frame"
    t = f.stat().st_mtime_ns; direct.keep(f, [s], P); assert f.stat().st_mtime_ns == t; K = direct.keep(f, [], {}); assert "My frame" not in [q["name"] for q in K["shots"]] and "My frame" not in K["light_presets"] and len(K["shots"]) == len(J["shots"])


def test_room1_keeps_its_heavy_files_where_they_always_were():
    p = cli.places(Room(REPO / "rooms/room1"))
    if Room(REPO / "rooms/room1").legacy: assert p["blend"] == REPO / "work/room1/room.blend"
    assert cli.places(Room("rooms/demo"))["blend"] == (REPO / "rooms/demo/work/room.blend")


@pytest.mark.skipif(not cli.BLENDER, reason="no Blender")
def test_blend_builds_a_file_and_takes_kept_frames_along(room, capsys, monkeypatch):
    monkeypatch.setattr("roomtwin.capture.new.LOCK", []); t = said(capsys, "blend", room, "--quick"); f = room / "work/room.blend"; assert f.exists() and (room / "work/room.glb").exists() and "open_room.sh" in t and "up to date" in said(capsys, "status", room)
    import subprocess
    add = "import bpy, json; o = bpy.data.collections['Shots'].objects[0]; s = json.loads(o['rt_shot']); P = json.loads(bpy.context.scene['rt_presets']); P['Mine'] = {**P[s['preset']], 'by': 'me'}; bpy.context.scene['rt_presets'] = json.dumps(P); s.update(by='me', preset='Mine'); o['rt_shot'] = json.dumps(s); o.name = 'Mine'; bpy.ops.wm.save_mainfile()"
    subprocess.run([cli.BLENDER, "-b", "--factory-startup", f, "--python-exit-code", "3", "--python-expr", add], check=True, capture_output=True); (room / "work/room_before.blend").write_text("older"); t = said(capsys, "blend", room, "--quick"); assert "kept 1 frame of yours: Mine" in t and "kept the file you worked in" in t; os.utime(room / "room.json"); assert "up to date" in said(capsys, "status", room); J = json.loads((room / "room.json").read_text()); (room / "room.json").write_text(json.dumps({**J, "changed": 1})); assert "Next:  roomtwin blend" in said(capsys, "status", room); (room / "room.json").write_text(json.dumps(J, indent=1)); K = sorted((room / "work").glob("room_before*")); assert len(K) == 2 and "older" in [k.read_bytes()[:5].decode("latin1") for k in K]; J = spec.load(room / "room.json"); assert [s["name"] for s in J["shots"] if s.get("by") == "me"] == ["Mine"] and "Mine" in J["light_presets"] and (room / "work/room_before.blend").exists()
