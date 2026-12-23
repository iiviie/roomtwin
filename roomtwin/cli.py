"""roomtwin: photos of a room -> a clean 3D room -> good camera angles and light.

  roomtwin new photos/ --out rooms/x     cameras, scale, walls (about 20 minutes, mostly waiting)
  roomtwin objects rooms/x --tasks       what is in the room: writes task sheets, checks the answers
  roomtwin blend rooms/x                 room.blend and room.glb
  roomtwin shots rooms/x                 the best camera angles, with reasons
  roomtwin light rooms/x                 what to do with the lamps
  roomtwin build photos/ --out rooms/x   all of it; stops where answers are needed and goes on when called again
  roomtwin scale rooms/x --known "desk width=1.22"     correct the size with a measured length
  roomtwin wall rooms/x 2 --move 0.12    move a wall that was found in the wrong place
  roomtwin status rooms/x                what is done, what comes next
  roomtwin doctor                        is everything installed?

Without installing: python -m roomtwin.cli ... from the repository folder. Private things (photos, crops, renders) stay in
rooms/x/private and rooms/x/work, which git ignores.
"""
from __future__ import annotations
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .capture.rooms import say
from .views import ROOT

BLENDER = next((p for p in (os.environ.get("BLENDER"), "/Applications/Blender.app/Contents/MacOS/Blender", shutil.which("blender")) if p and Path(p).exists()), None)


def part(name, what):
    """Import another part of roomtwin, or stop with a clear sentence when it is not in this version."""
    import importlib
    try:
        m = importlib.import_module(f"roomtwin.{name}")
    except ModuleNotFoundError as e:
        if e.name and not e.name.startswith("roomtwin"):
            raise SystemExit(f"{what} needs the Python package {e.name}:  uv pip install --python .venv {e.name}")
        raise SystemExit(f"{what} (roomtwin/{name}) is not part of this version yet.")
    if not getattr(m, "__file__", None):
        raise SystemExit(f"{what} (roomtwin/{name}) is not part of this version yet.")
    return m


def load_room(path):
    from .capture.rooms import Room
    from . import spec
    r = Room(path); r.need("room_json")
    return r, spec.load(r.room_json)


# ------------------------------------------------------------------------------------------------ commands

def cmd_new(a):
    from .capture.new import new
    new(a.photos, a.out, a.known or (), a.known_file, a.session_gap, a.redo, a.sure)


def cmd_objects(a):
    from .capture.objects import objects
    if a.auto:
        say(f"--auto sends the task sheets (photos of the room) to Anthropic through the claude command, model {a.model}.")
    return objects(a.room, a.tasks, a.auto, a.model, a.accept)


def new_room(a, what):
    from .capture.rooms import Room
    r = Room(a.room); r.need("cams", "room_json")
    if r.legacy:
        raise SystemExit(f"{what} is for rooms made by `roomtwin new`. room1's scale comes from its annotated MacBook (roomtwin/scale.py).")
    return r


def cmd_scale(a):
    from .capture import new as N, objects as O, scale as sc, size
    r = new_room(a, "This command")
    A = r.answers()
    if a.forget:
        size.forget(r, sc.SAME_NAME.get(a.forget.lower(), a.forget.lower()))
    if a.known or a.known_file:
        known = [sc.parse_known(k) for k in a.known or ()]
        for what, _ in known:
            size.check_name(what, A)
        N.correct(r, known, a.known_file, a.sure)
    elif not a.forget:
        say(sc.describe(r.report()["scale"])); return
    if A and O.T.stage(A) == "done" and not sc.is_known(r.report()["scale"]):
        O.refine_scale(r, A)
    if r.scene().get("objects"):
        say("The furniture was scaled along. Run `roomtwin blend` and `roomtwin shots` again.")


def cmd_wall(a):
    from .capture import overlay, size
    r = new_room(a, "This command")
    J = size.move_wall(r.scene(), a.wall, a.move)
    from . import spec
    spec.save(J, r.room_json); r.note(walls_by_hand=[*r.report().get("walls_by_hand", []), [a.wall, a.move]])
    overlay.shell_overlays(r)
    say(f"Wall {a.wall} moved {abs(100 * a.move):.0f} cm {'outwards' if a.move > 0 else 'into the room'}. Look at {r.root / 'private/checks/walls_all.jpg'}; the opposite number undoes it.")
    if J.get("objects"):
        say(f"Furniture that stands against this wall:  roomtwin objects {r.root}  places it again.")


def cmd_blend(a):
    r, J = load_room(a.room)
    part("blend", "Building the Blender file")
    if not BLENDER:
        raise SystemExit("Blender was not found. Install it from https://www.blender.org/download/ or set BLENDER=/path/to/blender")
    from .capture.new import LOCK, run
    log = r.work / "log/blend.txt"
    log.unlink(missing_ok=True)
    say(f"Building {r.work / 'room.blend'} with {len(J.get('objects', []))} objects (a few seconds, plus waiting when other heavy jobs run) ...")
    run([*LOCK, BLENDER, "-b", "--factory-startup", "--python-exit-code", "3", "--python", ROOT / "roomtwin/capture/blend_job.py", "--", r.room_json, r.work, *([r.cams] if r.cams.exists() else [])], log)
    say(f"Done. Open it:  open {r.work / 'room.blend'}   (walk through the shots in the \"Room\" tab of the sidebar, key N)\nNext:  roomtwin shots {r.root}")


def cmd_shots(a):
    r, J = load_room(a.room)
    from . import spec
    C = part("compose", "The shot finder")
    shots = [a.shot] if a.shot else ("MCU", "MS", "WS")
    if bad := [w for w in a.wish if "=" not in w]:
        raise SystemExit(f"--wish {bad[0]}: write it as background=shelf")
    found, more, info = [], {"wish": dict(w.split("=", 1) for w in a.wish)} if a.wish else {}, {}
    for aspect in a.aspect:
        say(f"Looking for good {aspect} frames (about half a minute) ...")
        found += C.find_shots(J, k=a.count, shots=tuple(shots), aspect=aspect, info=info, **more)
    if not found:
        raise SystemExit(f"No frame was good enough: {info.get('note', 'the search gave no reason')}. Is the furniture in room.json? (roomtwin objects)")
    J["shots"] = found; spec.save(J, r.room_json)
    for i, s in enumerate(found, 1):
        say(f"\n{i}. {s['name']}   {s.get('score', 0):.0f}/100   {s['aspect']}, {s['lens']} lens")
        x, y, z = s["pos"]; say(f"   phone at x {x:.2f}, z {z:.2f}, {100 * y:.0f} cm high")
        for w in s.get("why", []):
            say(f"   + {w}")
        for w in s.get("fix", []):
            say(f"   > better if: {w}")
        for w in s.get("how", []):
            say(f"   - {w}")
    say(f"\nSaved in {r.room_json}. `roomtwin blend {r.root}` puts them into the Blender file. Next:  roomtwin light {r.root}")


def cmd_light(a):
    r, J = load_room(a.room)
    from . import spec
    L = part("light", "The light advice")
    if not J.get("shots"):
        raise SystemExit(f"The light is judged through a camera. First run:  roomtwin shots {r.root}")
    if not J.get("lights"):
        raise SystemExit("room.json lists no lamps or windows. They come from `roomtwin objects`.")
    v = J["shots"][a.shot - 1]
    v = {**v, "subject": v.get("subject") or J.get("subject")}
    out = L.advise(J, v, when=a.when)
    say(f"For shot {a.shot}, {v['name']}. {out.get('verdict', '')}")
    for w in out["now"].get("why", []):
        say(f"   now: {w}")
    for i, s in enumerate(out["ladder"], 1):
        say(f"\n{i}. {s.get('title', s['step'])}   {s['score']:.0f}/100   {s.get('lux', 0):.0f} lux on the face")
        for w in s.get("what_to_do", []):
            say(f"   > {w}")
        for w in s.get("why", []):
            say(f"   + {w}")
    if out["ladder"]:
        spec.save(L.apply(J, out), r.room_json)
        say(f"\nThe light settings are saved in {r.room_json}; `roomtwin blend {r.root}` puts them into the Blender file.")


def cmd_build(a):
    cmd_new(a)
    a.room, a.tasks, a.accept = a.out, False, False
    rc = cmd_objects(a)
    if rc:
        if rc == 2:
            say("(`roomtwin build` goes on from here when it is called again.)")
        return rc
    a.aspect, a.count, a.shot, a.wish = ["16:9", "9:16"], 4, None, []
    cmd_shots(a); a.shot, a.when = 1, None; cmd_light(a); cmd_blend(a)


def cmd_status(a):
    from .capture import tasks as T
    from .capture.new import summary
    from .capture.rooms import Room
    r = Room(a.room)
    if left := r.report().get("unfinished"):
        say(f"Not finished: {', '.join(left)}. Repeat the `roomtwin new` command, it goes on there."); return
    if not r.cams.exists():
        raise SystemExit(f"Nothing in {r.root} yet. Start with:  roomtwin new <photos> --out {r.root}")
    if not r.legacy and r.room_json.exists():
        say(summary(r))
    A = r.answers(); J = json.loads(r.room_json.read_text()) if r.room_json.exists() else {}
    say(f"\nObjects: {({'inventory': 'not listed yet', 'points': 'listed, corners missing', 'done': 'read off the photos'})[T.stage(A)]}; "
        f"{len(J.get('objects', []))} objects, {len(J.get('lights', []))} lamps, {len(J.get('shots', []))} shots, {len(J.get('light_presets', {}))} light settings in room.json")
    nxt = "objects" if T.stage(A) != "done" or not J.get("objects") else "shots" if not J.get("shots") else "light" if not J.get("light_presets") else "blend"
    say(f"Next:  roomtwin {nxt} {r.root}")


def cmd_doctor(a):
    """Every line: is it there, what is it for, how to get it."""
    bad = 0

    def line(ok, name, detail, fix="", needed=True):
        nonlocal bad
        bad += (not ok) and needed
        say(f"  {'ok     ' if ok else 'MISSING' if needed else 'none   '} {name:<22} {detail if ok else fix}")
    say("Program")
    line(sys.version_info >= (3, 11), "Python", sys.version.split()[0], "3.11 or 3.12 is needed:  uv venv --python 3.12 .venv")
    missing = []
    for m, pkg in (("numpy", "numpy"), ("scipy", "scipy"), ("cv2", "opencv-python"), ("PIL", "pillow"), ("exifread", "exifread")):
        try:
            __import__(m)
        except ImportError:
            missing.append(pkg)
    line(not missing, "Python packages", "all there", f"uv pip install --python .venv {' '.join(missing)}")
    line(bool(BLENDER), "Blender", _blender_version(), "for `roomtwin blend`: https://www.blender.org/download/ (5.x), or set BLENDER=/path/to/blender")
    heic = shutil.which("sips")
    if not heic:
        try:
            import pillow_heif; heic = pillow_heif.__version__        # noqa: E702
        except ImportError:
            pass
    line(bool(heic), "HEIC photos", "can be read", "uv pip install --python .venv pillow-heif", needed=False)
    say("Networks for `roomtwin new`")
    py = ROOT / "envs/mast3r/bin/python"
    line(py.exists(), "model environment", str(py), "see docs/rebuild.md, block \"environment\" (about 1 GB)")
    for d, url in (("mast3r", "https://github.com/naver/mast3r (clone with --recursive)"), ("MoGe", "https://github.com/microsoft/MoGe")):
        line((ROOT / "third_party" / d).exists(), f"third_party/{d}", "there", f"git clone {url} into third_party/{d}")
    if py.exists():
        r = subprocess.run([str(py), "-c", "import torch;print(torch.__version__, 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu only: slow')"],
                           capture_output=True, text=True)
        line(r.returncode == 0, "torch", r.stdout.strip(), f"broken: {r.stderr.strip()[-120:]}")
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    for repo, gb in (("naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric", 2.6), ("microsoft/moge-2-vitl-normal", 1.3)):
        there = any((hub / ("models--" + repo.replace("/", "--"))).glob("snapshots/*/*"))
        line(there, repo.split("/")[1][:22], "downloaded (non-commercial licence)", f"downloads itself on the first run ({gb} GB, non-commercial licence)", needed=False)
    say("Machine")
    free = shutil.disk_usage(ROOT).free / 1e9
    line(free > 15, "disk", f"{free:.0f} GB free", f"only {free:.0f} GB free; a new room needs about 3 GB while it is computed, the queue stops under 12 GB")
    try:
        lv = int(subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True))
        line(lv < 4, "memory", {1: "fine", 2: "tight: expect it to be slow"}.get(lv, "?"), "critically low, close other programs", needed=False)
    except Exception:
        pass
    say("Parts of roomtwin")
    import importlib.util as iu
    for m, what in (("fit", "corners to furniture"), ("blend", "Blender file"), ("compose", "shot finder"), ("light", "light advice")):
        s = iu.find_spec(f"roomtwin.{m}")
        line(bool(s and s.origin), f"roomtwin/{m}", what, f"{what}: not merged into this version yet", needed=False)
    line(bool(shutil.which("claude")), "claude command", "only for `objects --auto`", "only for `objects --auto`", needed=False)
    say("\nEverything needed is there." if not bad else f"\n{bad} thing{'s' * (bad > 1)} to fix, see MISSING above.")
    return int(bad > 0)


def _blender_version():
    if not BLENDER:
        return ""
    r = subprocess.run([BLENDER, "--version"], capture_output=True, text=True)
    return f"{(r.stdout.splitlines() or ['?'])[0]} at {BLENDER}"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="roomtwin", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", metavar="command", required=True)

    def add(name, fn, help, *args):
        p = sub.add_parser(name, help=help); p.set_defaults(fn=fn)
        for flags, kw in args:
            p.add_argument(*flags, **kw)
    room = (("room",), dict(help="rooms/<name>")); SURE = dict(action="store_true", help="the measured length is right although it contradicts everything else")
    photos = [(("photos",), dict(help="folder with the photos (JPEG or HEIC, straight from the phone)")), (("--out",), dict(required=True, help="rooms/<name>")),
              (("--known",), dict(action="append", metavar='"ceiling=2.60"', help="a length you measured; also \"room length=4.2\", \"wall 1=3.4\", \"desk width=1.22\"")),
              (("--known-file",), dict(help="lengths marked in the photos (format: roomtwin/capture/known.py)")),
              (("--sure",), SURE), (("--session-gap",), dict(type=float, metavar="MIN", help="a pause this long starts a new session (default 20)")),
              (("--redo",), dict(metavar="STEP", help="repeat from this step: photos, cameras, mono, frame, depth, shell"))]
    ai = [(("--auto",), dict(action="store_true", help="let the claude command read the photos (sends them to Anthropic; off by default)")),
          (("--model",), dict(default="opus", help="model for --auto"))]
    add("new", cmd_new, "photos -> cameras, scale, walls", *photos)
    add("objects", cmd_objects, "task sheets -> answers -> furniture", room,
        (("--tasks",), dict(action="store_true", help="only write the next task sheet and check answers")), *ai,
        (("--accept",), dict(action="store_true", help="go on although some points do not fit")))
    add("blend", cmd_blend, "room.json -> room.blend, room.glb", room)
    add("shots", cmd_shots, "find camera angles", room, (("--aspect",), dict(nargs="*", default=["16:9"])), (("--count",), dict(type=int, default=6)),
        (("--shot",), dict(choices=["CU", "MCU", "MS", "WS", "BROLL"], help="only this shot size; BROLL = a thing, nobody in the picture")),
        (("--wish",), dict(nargs="*", default=[], metavar="WHAT=HOW", help="e.g. background=shelf side=left seat=desk (all of them: roomtwin/compose, find_shots)")))
    add("light", cmd_light, "light advice", room, (("--shot",), dict(type=int, default=1, help="number of the shot (default 1)")),
        (("--when",), dict(choices=["day", "night"], help="default: as the light is now")))
    add("build", cmd_build, "everything", *photos, *ai)
    add("scale", cmd_scale, "correct the size of the room", room, (("--known",), dict(action="append", metavar='"desk width=1.22"', help="a length you measured; several are averaged")),
        (("--known-file",), dict(help="lengths marked in the photos (format: roomtwin/capture/known.py)")), (("--sure",), SURE), (("--forget",), dict(metavar='"desk width"', help="take a known length back")))
    add("wall", cmd_wall, "move a wall by hand", room, (("wall",), dict(type=int, help="its number, see private/checks/plan.png")),
        (("--move",), dict(type=float, required=True, metavar="METRES", help="outwards; negative = into the room")))
    add("status", cmd_status, "what is done, what is next", room)
    add("doctor", cmd_doctor, "check the installation")
    a = ap.parse_args(argv)
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
