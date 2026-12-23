"""roomtwin: photos of a room -> a clean 3D room -> good camera angles and light.

  roomtwin new photos/ --out rooms/x     cameras, scale, walls (about 20 minutes, mostly waiting)
  roomtwin objects rooms/x --tasks       what is in the room: writes task sheets, checks the answers
  roomtwin shots rooms/x                 plans the best shots: phone, you and lamps together, for evening and day
  roomtwin blend rooms/x                 room.blend with all of it in; open that in Blender
  roomtwin pictures rooms/x              every shot as a finished picture, and one sheet with all
  roomtwin view rooms/x                  the room in the browser, also on the phone
  roomtwin light rooms/x --shot 1        why the light of a shot is as it is, and what else would work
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
import hashlib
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


def places(r):
    """Where the heavy and private results of a room are. room1 is older than this command and has them in work/room1."""
    d = ROOT / "work" / r.name if r.legacy else r.work
    return dict(dir=d, blend=d / "room.blend", glb=d / "room.glb", shots=d / "shots", photos=d / "photos" if r.legacy else r.images)


def ask(f, *args, **kw):
    """Call a part of roomtwin; what it has to complain about becomes one sentence instead of a page of code."""
    try:
        return f(*args, **kw)
    except ValueError as e:
        if os.environ.get("ROOMTWIN_DEBUG"):
            raise
        raise SystemExit(f"That does not work: {e}")


def furnished(r, J):
    if not J.get("objects"):
        raise SystemExit(f"There is no furniture in {r.room_json} yet. First run:  roomtwin objects {r.root}")


def cmd_blend(a):
    r, J = load_room(a.room)
    furnished(r, J); part("blend", "Building the Blender file")
    if not BLENDER:
        raise SystemExit("Blender was not found. Install it from https://www.blender.org/download/ or set BLENDER=/path/to/blender")
    from .capture.new import LOCK, run
    p = places(r); log = p["dir"] / "log/blend.txt"; log.unlink(missing_ok=True); n = len(J.get("shots", []))
    say(f"Building {p['blend']}: {len(J['objects'])} things, {n} shots ({'about 15 seconds' if a.quick else 'two to four minutes, most of it for measuring the light'}, plus waiting when other heavy jobs run) ...")
    if p["blend"].exists():
        say("If you worked in the file that is there, it is kept as room_before.blend. Frames you kept in it come along; furniture you moved in it does not (move it in room.json).")
    run([*LOCK, BLENDER, "-b", "--factory-startup", "--python-exit-code", "3", "--python", ROOT / "roomtwin/capture/blend_job.py", "--", r.room_json, p["dir"],
         *(["--cams", r.cams] if r.cams.exists() else []), *(["--photos", p["photos"]] if p["photos"].is_dir() else []), *(["--quick"] if a.quick else [])], log)
    for t in log.read_text().splitlines():
        if t.startswith("ROOMTWIN kept"):
            say(t[9:])
    say(f"Done. Open it:  addon/open_room.sh {p['blend']}   (the \"Room\" tab of the sidebar, key N, has everything)"
        + (f"\nNext:  roomtwin pictures {r.root}   or   roomtwin view {r.root}" if n else f"\nNo shots in it yet:  roomtwin shots {r.root}"))


KINDS = dict(talk="you talk to the camera", desk="you work at the desk", wide="you are small in the room", detail="things, nobody in the picture")


def listed(J):
    """Shots in the order in which everything shows them: this is what the numbers for --shot mean."""
    from . import spec
    return spec.in_order(J.get("shots", []))


def print_shots(J, long=False):
    head = None
    for i, s in enumerate(listed(J), 1):
        h = f"{'By day' if s['when'] == 'day' else 'In the evening'}, {'upright' if s.get('aspect') == '9:16' else 'sideways'}" if s.get("by") == "direct" else "Kept by you" if s.get("by") == "me" else "Looking around"
        if h != head:
            say(f"\n{h}"); head = h
        q = s.get("scores") or {}; pts = f"{s['score']:.0f}" if s.get("score") is not None else ""
        say(f"{i:3d}. {pts:>3}  {s['name']}" + (f"   (frame {q['frame']:.0f}, light {q['light']:.0f})" if {"frame", "light"} <= set(q) and None not in q.values() else ""))
        for w in (s.get("steps") or []) if long else []:
            say(f"          - {w}")


def cmd_shots(a):
    r, J = load_room(a.room)
    if a.list:
        if not J.get("shots"):
            raise SystemExit(f"No shots yet. Find some:  roomtwin shots {r.root}")
        return print_shots(J, a.steps)
    furnished(r, J); D = part("direct", "The shot planner")
    if bad := [w for w in a.wish if "=" not in w]:
        raise SystemExit(f"--wish {bad[0]}: write it as background=shelf")
    if not J.get("lights"):
        say("room.json lists no lamps and no window, so the light cannot be judged well. They come from `roomtwin objects`.")
    wish = dict(w.split("=", 1) for w in a.wish) or None; plans = []
    for when in a.when:
        for aspect in a.aspect:
            say(f"Looking for shots {'by day' if when == 'day' else 'in the evening'}, phone {'upright' if aspect == '9:16' else 'sideways'} (half a minute to a minute) ...")
            p = ask(D.plan, J, a.kind, when, aspect, a.count, wish); plans.append(p)
            if not p["shots"]:
                say(f"   {p['note']}")
    if not any(p["shots"] for p in plans):
        raise SystemExit("No shot was good enough, nothing was changed.")
    print_shots(D.save(r.room_json, [p for p in plans if p["shots"]]))
    say(f"\nSaved in {r.room_json}. What to do for each one:  roomtwin shots {r.root} --list --steps\nNext:  roomtwin blend {r.root}   puts them into the Blender file")


def cmd_light(a):
    r, J = load_room(a.room)
    D = part("direct", "The light advice"); S = listed(J)
    if not S:
        raise SystemExit(f"The light is judged through a camera. First run:  roomtwin shots {r.root}")
    if not J.get("lights"):
        raise SystemExit("room.json lists no lamps or windows. They come from `roomtwin objects`.")
    if a.shot.isdigit():
        if not 1 <= int(a.shot) <= len(S):
            raise SystemExit(f"There are {len(S)} shots, so --shot goes from 1 to {len(S)}. The list:  roomtwin shots {r.root} --list")
        v = S[int(a.shot) - 1]
    elif not (v := next((s for s in S if a.shot.lower() in s["name"].lower()), None)):
        raise SystemExit(f"No shot has \"{a.shot}\" in its name. The list:  roomtwin shots {r.root} --list")
    if not v.get("hero"):
        v = {**v, "subject": v.get("subject") or J.get("subject")}
    say(f"{v['name']}" + (f": light {v['scores']['light']:.0f} of 100 as planned" if (v.get("scores") or {}).get("light") is not None else ""))
    for w in v.get("steps", []):
        say(f"   - {w}")
    today = {k: q for k, q in v.items() if k != "preset"} if v.get("by") == "direct" else v
    out = ask(D.advise, J, today, when=a.when or v.get("when"))
    say(f"\nWith the lamps as they are in the room today: light {out['now']['score']:.0f} of 100, the whole picture {out['now']['points']:.0f}.")
    for w in out["now"].get("why", []):
        say(f"   {w}")
    say("\nWhat would help, from no work to some:")
    for i, s in enumerate(out["ladder"], 1):
        say(f"\n{i}. {s.get('title', s['step'])}: light {s['score']:.0f} of 100, {s.get('lux', 0):.0f} lux on {'the thing' if v.get('hero') else 'the face'}; the whole picture {s['points']:.0f}")
        for w in s.get("what_to_do", []):
            say(f"   - {w}")
        for w in s.get("why", [])[:3]:
            say(f"   + {w}")
    if not out["ladder"]:
        say("   nothing that is better as a picture.")


def outdated(r, p):
    """Has room.json changed since the Blender file was built from it? Told by its content: git gives every file a new date when it is fetched."""
    f = p["blend"].parent / "log/room.sha1"
    return f.read_text() != hashlib.sha1(r.room_json.read_bytes()).hexdigest() if f.exists() else p["blend"].stat().st_mtime < r.room_json.stat().st_mtime


def built(r):
    p = places(r)
    if not p["blend"].exists():
        raise SystemExit(f"There is no Blender file yet. First run:  roomtwin blend {r.root}")
    if outdated(r, p):
        say(f"room.json has changed since the Blender file was built. To take that along:  roomtwin blend {r.root}")
    return p


def cmd_pictures(a):
    r, J = load_room(a.room); p = built(r); F = part("blend.finals", "The pictures")
    say(f"One picture takes 20 to 60 seconds. They go to {p['shots']}. Stop any time with Ctrl-C: pictures that are there are not made again.")
    F.main([str(p["blend"]), str(p["shots"]), *(["--only", a.only] if a.only else []), *(["--again"] if a.again else []), "--samples", str(a.samples)])
    say(f"All of them on one sheet:  {p['shots'] / 'sheet.jpg'}")


def cmd_view(a):
    r, J = load_room(a.room); furnished(r, J); sys.path.insert(0, str(ROOT / "viewer"))
    import prepare
    import serve
    f = ROOT / "viewer/scenes" / r.root.resolve().name / "scene.json"
    if a.again or not f.exists() or f.stat().st_mtime < r.room_json.stat().st_mtime:
        say("Getting the room ready for the browser: the first time a few minutes, later only what is new ...")
        prepare.main([str(r.root)])
    if not a.prepare:
        serve.main([*(["--phone"] if a.phone else []), "--port", str(a.port)], None if a.no_open else r.root.resolve().name)


def cmd_build(a):
    cmd_new(a)
    a.room, a.tasks, a.accept = a.out, False, False
    rc = cmd_objects(a)
    if rc:
        if rc == 2:
            say("(`roomtwin build` goes on from here when it is called again.)")
        return rc
    a.list, a.aspect, a.when, a.count, a.kind, a.wish, a.quick = False, ["16:9", "9:16"], ["night", "day"], 6, None, [], False
    cmd_shots(a); cmd_blend(a)


def cmd_status(a):
    from .capture import tasks as T
    from .capture.new import summary
    from .capture.rooms import Room
    r = Room(a.room)
    if left := r.report().get("unfinished"):
        say(f"Not finished: {', '.join(left)}. Repeat the `roomtwin new` command, it goes on there."); return
    if not r.cams.exists() and not r.room_json.exists():
        raise SystemExit(f"Nothing in {r.root} yet. Start with:  roomtwin new <photos> --out {r.root}")
    if not r.legacy and r.capture_json.exists() and r.room_json.exists():
        say(summary(r))
    A = r.answers(); J = json.loads(r.room_json.read_text()) if r.room_json.exists() else {}
    how = {"inventory": "not listed yet", "points": "listed, corners missing", "done": "read off the photos"}[T.stage(A)] if T.stage(A) == "done" or not J.get("objects") or A else "in room.json already"      # a room from before this command has no answers
    say(f"\nObjects: {how}; "
        f"{len(J.get('objects', []))} objects, {len(J.get('lights', []))} lamps, {len(J.get('shots', []))} shots, {len(J.get('light_presets', {}))} light settings in room.json")
    p = places(r); step = "objects" if T.stage(A) != "done" and not J.get("objects") else "shots" if not J.get("shots") else "blend" if not p["blend"].exists() or outdated(r, p) else None
    if step:
        say(f"Next:  roomtwin {step} {r.root}"); return
    say(f"The Blender file is up to date:  addon/open_room.sh {p['blend']}\nAlso:  roomtwin pictures {r.root}   roomtwin view {r.root}")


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
    for m, pkg in (("numpy", "numpy"), ("scipy", "scipy"), ("cv2", "opencv-python"), ("PIL", "pillow"), ("exifread", "exifread"), ("numba", "numba")):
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
    for m, what in (("fit", "corners to furniture"), ("blend", "Blender file"), ("compose", "judges a frame"), ("light", "judges the light"), ("direct", "plans the shots")):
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
    add("shots", cmd_shots, "plan the best shots", room,
        (("--when",), dict(nargs="+", choices=["night", "day"], default=["night", "day"], help="default: both")), (("--aspect",), dict(nargs="+", choices=["16:9", "9:16"], default=["16:9", "9:16"], help="sideways, upright; default: both")),
        (("--kind",), dict(choices=list(KINDS), help="; ".join(f"{k}: {v}" for k, v in KINDS.items()) + "; default: a mix")), (("--count",), dict(type=int, default=6, help="how many per time of day and shape (default 6)")),
        (("--wish",), dict(nargs="*", default=[], metavar="WHAT=HOW", help="e.g. background=shelf side=left seat=desk (all of them: roomtwin/compose, find_shots)")),
        (("--list",), dict(action="store_true", help="only print the shots that are there")), (("--steps",), dict(action="store_true", help="with --list: also what to do for each")))
    add("blend", cmd_blend, "room.json -> room.blend, room.glb", room, (("--quick",), dict(action="store_true", help="leave the light measurements out: 15 seconds, brightness only roughly right")))
    add("pictures", cmd_pictures, "all shots as finished pictures", room, (("--only",), dict(metavar="WORDS", help="only shots with this in their name")), (("--again",), dict(action="store_true", help="make all of them new")),
        (("--samples",), dict(type=int, default=64, help="quality (default 64)")))
    add("view", cmd_view, "the room in the browser", room, (("--phone",), dict(action="store_true", help="also for phones in the same Wi-Fi: everybody in it can see the room while this runs")), (("--port",), dict(type=int, default=8770)),
        (("--prepare",), dict(action="store_true", help="only get it ready, do not start the page")), (("--again",), dict(action="store_true", help="get it ready again")), (("--no-open",), dict(action="store_true", help="do not open the browser")))
    add("light", cmd_light, "the light of a shot, explained", room, (("--shot",), dict(default="1", help="its number in `roomtwin shots --list`, or a part of its name (default 1)")),
        (("--when",), dict(choices=["day", "night"], help="default: the time the shot is planned for")))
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
