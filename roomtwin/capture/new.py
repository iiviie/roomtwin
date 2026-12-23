"""`roomtwin new`: a folder of photos -> cameras, floor, scale, walls, metric depth, and a first, empty room.json.

Every step leaves files in rooms/<name>/ and is skipped when they are there; capture.json lists the unfinished ones, so an interrupted run
goes on where it stopped. `redo` names the first step to repeat; other photos in the folder repeat everything. The two networks run in their own Python (envs/mast3r) behind the queue of
roomtwin/gpulock.py, in pieces of at most ~8 minutes.
"""
from __future__ import annotations
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .. import spec
from ..align import apply_sim3, transform_cameras
from ..geometry import find_ceiling, subsample
from ..recon_format import load_recon
from ..views import ROOT
from . import photos as ph, scale as sc, size
from .frame import find_frame, to_metric, turned_photos, without
from .rooms import Room, say

STEPS = ("photos", "cameras", "mono", "frame", "depth", "shell")
MODEL_PY = ROOT / "envs/mast3r/bin/python"
LOCK = [sys.executable, str(ROOT / "roomtwin/gpulock.py"), "--"]
SEC_PER_PAIR, SEC_PER_PHOTO = 6, 10             # measured on a busy M1 Pro


def run(cmd, log, ok=(0,)):
    """Run a command quietly; on failure show the end of its log. Says so when it has to queue behind another heavy job."""
    log.parent.mkdir(parents=True, exist_ok=True)
    start, t0, told = log.stat().st_size if log.exists() else 0, time.time(), False
    with open(log, "a") as f:
        r = subprocess.Popen([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
        while r.poll() is None:
            time.sleep(.3)
            new_text = "" if told or time.time() - t0 < 3 else _tail(log, start)
            if "[gpulock] waiting for" in new_text and "[gpulock] acquired" not in new_text:
                say("      another heavy job is running on this machine: waiting for it (roomtwin/gpulock.py)")
            told = told or bool(new_text)
    ran = re.search(r"\[gpulock\] done in (\d+) s", _tail(log, start))
    if ran and time.time() - t0 - int(ran[1]) > 60:
        say(f"      waited {_minutes(time.time() - t0 - int(ran[1]))}, ran {_minutes(int(ran[1]))}")
    if r.returncode not in ok:
        raise SystemExit(f"This step failed (exit {r.returncode}). The end of {log}:\n    " + "\n    ".join(_tail(log, start).strip().splitlines()[-12:]))
    return r.returncode


def _tail(log, start):
    with open(log, errors="replace") as f:
        f.seek(start)
        return f.read()


def new(folder, out, known=(), known_file=None, gap_min=None, redo=None, sure=False):
    room = Room(out)
    if room.legacy:
        raise SystemExit(f"{room.name} is the old room with its own folders. Choose another name for --out.")
    if redo and redo not in STEPS:
        raise SystemExit(f"--redo: choose one of {', '.join(STEPS)}")
    known = [sc.parse_known(k) for k in known]
    for what, _ in known:
        size.check_name(what, room.answers())
    if known_file and not Path(known_file).exists():
        raise SystemExit(f"{known_file} does not exist")
    t0, took = time.time(), {}
    todo = _todo(room, folder, gap_min, redo)
    room.note(unfinished=todo)

    def step(name, title, fn):
        n = STEPS.index(name) + 1
        if name not in todo:
            say(f"{n}/{len(STEPS)} {title.split(' (')[0]}: already there")
            return
        say(f"{n}/{len(STEPS)} {title}")
        t = time.time(); fn(); took[name] = round(time.time() - t)
        room.note(unfinished=list(STEPS[n:]))
        say(f"      done in {_minutes(took[name])}")
    step("photos", "Reading the photos", lambda: _photos(room, folder, gap_min or ph.GAP_MIN))
    n = len(json.loads((room.images / "photos.json").read_text())); pairs = n * (n - 1) // 2
    step("cameras", f"Where each photo was taken (MASt3R, {pairs} photo pairs, about {_minutes(pairs * SEC_PER_PAIR + 60)} when nothing else runs)", lambda: _cameras(room))
    step("mono", f"Depth of each photo (MoGe-2, about {_minutes(n * SEC_PER_PHOTO + 20)})", lambda: _mono(room))
    step("frame", "Floor, up and size", lambda: measure(room, ask=not (known or known_file)))
    step("depth", f"Depth in metres (about {_minutes(10 * n + 10)})",
         lambda: run([*LOCK, sys.executable, "-m", "roomtwin.metric_depth", "--scene", room.root], room.work / "log/depth.txt"))
    step("shell", "Walls, ceiling and openings", lambda: _shell(room))
    room.note(seconds={**room.report().get("seconds", {}), **took})
    if "frame" in todo:                                      # lengths given in an earlier run count again
        given = room.report().get("given", {})
        known = [*((n, m) for n, m in given.items() if n not in dict(known)), *known]; known_file = known_file or room.report().get("given_file")
    if known or known_file:
        say("Your measured lengths" if len(known) != 1 or known_file else "Your measured length")
        try:
            correct(room, known, known_file, sure)
        except size.Doubtful as e:                           # a slip here must not cost the quarter of an hour before it
            say(f"      WARNING: {e}\n      The room is kept as it was guessed. Correct it with:  roomtwin scale {room.root} --known \"{known[0][0] if known else 'ceiling'}=...\"")
    say(summary(room))
    say(f"\n{_minutes(time.time() - t0)} in all. Look at {room.root / 'private/checks'}: plan.png, and the green wall lines on the photos.\n"
        f"Next, the furniture:  roomtwin objects {room.root} --tasks")
    return room


def _todo(room, folder, gap_min, redo):
    """The steps to run: from the first one that is missing, was interrupted, was asked for, or whose photos have changed."""
    there = dict(photos=room.images / "photos.json", cameras=room.recon / "recon.npz", mono=room.mono / "depths.npz", frame=room.cams, depth=room.depth / "stats.json", shell=room.shell_path)
    start = next((i for i, s in enumerate(STEPS) if not there[s].exists()), len(STEPS))
    if start == len(STEPS) and not (room.room_json.exists() and (room.root / "private/checks/walls_all.jpg").exists()):
        start -= 1                                           # stopped between the walls and the empty room
    left = room.report().get("unfinished") or []
    start = min(start, *(STEPS.index(s) for s in [*left[:1], *([redo] if redo else [])]), len(STEPS))
    if start > 0:
        items = json.loads(there["photos"].read_text())
        new_, gone, other = ph.changes(folder, items, room.images)
        if len(gone) + len(other) > len(items) / 2:
            raise SystemExit(f"{room.root} was made from other photos ({items[0]['source']} ... {items[-1]['source']}), most of which are not in {folder}. "
                             "For another room choose another --out. To replace this one, repeat the command with --redo photos.")
        if new_ or gone or other:
            say("The folder has changed since: " + "; ".join(f"{len(q)} {w} ({', '.join(q[:4])}{' ...' if len(q) > 4 else ''})" for q, w in ((new_, "new"), (gone, "gone"), (other, "changed")) if q)
                + ". All steps are repeated with the photos as they are now.")
            start = 0
        elif gap_min is not None and gap_min != room.report().get("gap_min", ph.GAP_MIN):
            raise SystemExit("--session-gap counts when the photos are read. Repeat the command with --redo photos.")
    return list(STEPS[start:])


def correct(room, known, known_file=None, sure=False):
    """Known lengths, by name and marked in photos, in one go; then the pictures with the new numbers."""
    from . import overlay
    from .known import marked_lengths
    s, A = room.report()["scale"]["metres_per_unit"], room.answers()
    if known_file:
        room.note(given_file=str(Path(known_file).resolve()))
    marks = [(n, m, sig, u * s) for n, u, m, sig in marked_lengths(load_recon(room.recon), known_file)] if known_file else []
    views = room.views() if A else None
    k = size.apply_known(room, [*known, *marks], (lambda w: size.measured(A, views, w)) if A and A.get("objects") else None, sure)
    if k != 1:
        overlay.shell_overlays(room)
    return k


def _minutes(s):
    return f"{s:.0f} s" if s < 90 else f"{s / 60:.0f} min"


def _photos(room, folder, gap_min):
    old = json.loads((room.images / "photos.json").read_text()) if (room.images / "photos.json").exists() else []
    shutil.rmtree(room.work / "mast3r_cache", ignore_errors=True)          # pairs of an earlier, interrupted run: maybe of other photos
    items = ph.ingest(folder, room.images, gap_min, log=lambda m: say("    " + m))
    for n in {i["name"] for i in old} - {i["name"] for i in items}:
        (room.images / f"{n}.jpg").unlink(missing_ok=True)                 # our copy of a photo that is no longer in the folder
    room.note(gap_min=gap_min)
    s = ph.session_names(items)
    say(f"      {len(items)} photos" + (f" in {len(s)} sessions (a pause of over {gap_min} min; furniture may have moved in between): "
                                       + "; ".join(f"{v[0]} to {v[-1]}" for v in s.values()) if len(s) > 1 else ", one session"))
    if len(items) < 8:
        say("      That is few. 12 or more, from every corner and with the furniture's feet visible, give a better room.")
    if len(items) > 25:
        say("      That is many: every photo is compared with every other. 12 to 20, spread over the room, are enough and much faster.")
    sharp = {i["name"]: ph.sharpness(room.images / f"{i['name']}.jpg") for i in items}
    blurred = sorted((n for n, v in sharp.items() if v < ph.BLURRED), key=sharp.get)
    if blurred:
        say(f"      Blurred, the worst first: {', '.join(blurred)}. Look at them; retake or remove what you would not want to measure in.")
    room.note(sharpness={n: round(v, 2) if np.isfinite(v) else None for n, v in sharp.items()})


def _cameras(room):
    cache = room.work / "mast3r_cache"
    cmd = [*LOCK, MODEL_PY, "methods/mast3r/run.py", "--images", room.images, "--out", room.recon, "--cache", cache,
           "--variants", "exif", "--max-minutes", 8]
    if not MODEL_PY.exists():
        raise SystemExit("The model environment envs/mast3r is missing. `roomtwin doctor` says how to install it.")
    while run(cmd, room.work / "log/cameras.txt", ok=(0, 3)) == 3:        # 3 = time is up, more pairs to do
        done = [l for l in (room.work / "log/cameras.txt").read_text(errors="replace").splitlines() if l.startswith(">>")]
        say(f"      {done[-1][3:] if done else 'going on'}")
    shutil.rmtree(cache, ignore_errors=True)                               # ~1 GB for 13 photos, made by this step


def _mono(room):
    run([*LOCK, MODEL_PY, "methods/monodepth/run.py", "--model", "moge2", "--num-tokens", 6400, "--images", room.images, "--out", room.mono],
        room.work / "log/mono.txt")


# ------------------------------------------------------------------------------------------------------------ frame and scale

def measure(room, ask=True):
    """Floor, up, wall directions and a guess of the size -> cams.json and work/recon/metric_transform.json."""
    rec, meta = load_recon(room.recon), json.loads((room.recon / "meta.json").read_text())
    hints = sc.network_hints(rec, meta, room.mono / "depths.npz")
    rough = hints[0].metres_per_unit
    f = find_frame(rec, 1 / rough)
    with np.load(room.mono / "depths.npz") as z:
        normals = {str(n): np.where(z[f"mask_{n}"][..., None], z[f"normal_{n}"], 0) for n in rec["names"]}
    turned, good = turned_photos(rec, f["R"], normals), rec
    if 0 < len(turned) < len(normals) / 2:                    # they also bend the floor (3 deg in the test room): once more without them
        good = without(rec, {n for n, _ in turned}, meta.get("min_conf_thr", 1.5)); f = find_frame(good, 1 / rough); turned = turned_photos(rec, f["R"], normals)
        hints = sc.network_hints(good, meta, room.mono / "depths.npz")
    if f["tilt_from_phones_deg"] > 15:
        say(f"      Warning: the floor found is {f['tilt_from_phones_deg']:.0f} deg off how the phone was held. Check the overlays.")
    ceiling = _ceiling_units(good, f, rough)
    if ceiling:
        hints.append(sc.height_hint("ceiling", ceiling, sc.CEILING_M, sc.SIGMA["ceiling"], "most rooms are 2.5 to 3.0 m high"))
    c = sc.combine(hints)
    write_frame(room, rec, f, c["metres_per_unit"])
    room.note(misplaced=turned, scale=c, frame={k: v for k, v in f.items() if k not in ("R", "origin", "floor_n", "floor_d")}, ceiling_m=None)
    say(sc.describe(c, ask))
    if turned:
        say("  WARNING: " + misplaced(turned))


def misplaced(turned):
    return (f"{len(turned)} photo{'s' if len(turned) > 1 else ''} probably got a wrong place: {', '.join(f'{n} ({abs(d):.0f} deg turned)' for n, d in turned)}. They are left out of "
            "the wall search, but things read in them would come out wrong. They share too little with the others. Take one or two photos that show the same things and something of the rest of the room, "
            "put them into the folder (or take these out of it) and run the same command again.")


def _ceiling_units(rec, f, rough):
    """Floor to ceiling in reconstruction units, or None when no photo shows the ceiling."""
    P = rec["points"][np.isfinite(rec["points"]).all(1)].astype(float)
    P = apply_sim3(rough, *to_metric(f, rough), subsample(P, 600_000))
    c = find_ceiling(P, np.array([0, 1.0, 0]), 0.0)
    return c["height_m"] / rough if c["found"] else None


def write_frame(room, rec, f, s):
    R, t = to_metric(f, s)
    Rc, tc = transform_cameras(s, R, t, rec["R"], rec["t"])
    session = {i["name"]: i["session"] for i in json.loads((room.images / "photos.json").read_text())}
    cams = [dict(name=str(n), K=rec["K"][i].tolist(), width=int(rec["width"][i]), height=int(rec["height"][i]), R=Rc[i].tolist(),
                 t=tc[i].tolist(), session=session[str(n)]) for i, n in enumerate(rec["names"])]
    room.root.mkdir(parents=True, exist_ok=True)
    room.cams.write_text(json.dumps(cams, indent=1))
    room.transform.write_text(json.dumps(dict(scale=s, R=np.asarray(R).tolist(), t=np.asarray(t).tolist(),
                                              convention="x_metric = scale * R @ x_recon + t"), indent=1))


# ------------------------------------------------------------------------------------------------------------ walls

def find_walls(room):
    """shell.json from the metric depth maps (roomtwin/shell.py), in its own process because it talks a lot."""
    run([sys.executable, "-m", "roomtwin.shell", "--room", room.root], room.work / "log/shell.txt")
    say(_assumed(room.shell()))


def _assumed(shell):
    a = shell.get("assumed", []); sides = sum(x.startswith("wall") for x in a)
    return "\n".join(["      The ceiling is in no photo: its height is assumed."] * ("ceiling" in a)
                     + [f"      {sides} side{'s' if sides > 1 else ''} of the room {'are' if sides > 1 else 'is'} in no photo: closed where the photographed things end (see plan.png). "
                        "A photo towards it makes it real."] * (sides > 0)) or "      every wall and the ceiling were seen"


def _shell(room):
    from . import overlay
    find_walls(room)
    if room.room_json.exists():
        keep = room.work / "room_before_redo.json"; shutil.copyfile(room.room_json, keep)
        if room.scene().get("objects") or room.report().get("walls_by_hand"):
            say(f"      The walls are new, so room.json starts empty again (the old one: {keep}). `roomtwin objects {room.root}` puts the furniture back from answers.json.")
    write_empty_room(room); room.note(walls_by_hand=[])
    overlay.shell_overlays(room)


def write_empty_room(room):
    """room.json with walls and openings only. From here on room.json is what counts: corrections by hand and fitted openings live there."""
    g, old = room.shell(), room.scene() or {}
    ops = []
    for o in g["openings"]:
        L = g["walls"][o["wall"]]["length_m"]
        ops.append(dict(wall=o["wall"], kind=o["kind"], s0=round(max(o["s0"], 0), 3), s1=round(min(o["s1"], L), 3), y0=0 if o["kind"] == "door" else round(o["y0"], 3),
                        y1=round(min(o["y1_model"], g["H"]), 3), source="fit" if o["kind"] != "door" or o["top_bounded"] else "prior"))
    spec.save({"schema": spec.SCHEMA, "units": "m", "up": "y",
               "room": {"polygon_xz": [[round(v, 4) for v in p] for p in g["polygon_xz"]], "height": round(g["H"], 4),
                        "openings": ops, "wall_mat": {"kind": "plaster", "color": "#e6e1d6"}, "ceiling_mat": {"kind": "plaster", "color": "#efede7"},
                        "floor_mat": {"kind": "wood_planks", "color": "#b08a62"}},
               "objects": [], "lights": [], "phone": old.get("phone", {"lenses": {"0.5x": 14, "1x": 26, "2x": 52}, "video_crop": 1.1})}, room.room_json)


def summary(room):
    """What is known about the room. Walls and openings come from room.json: it also has the answers and corrections by hand."""
    from . import overlay
    J, g, rep = room.scene(), room.shell() or {}, room.report()
    dist = ", ".join(f"wall {i} to wall {j} {d:.2f} m" for d, i, j in size.facing(J)[:3])
    ops = [f"{o['kind']} {o['s1'] - o['s0']:.2f} m wide in wall {o['wall']}" for o in J["room"].get("openings", [])]
    kinds = {o["kind"] for o in J["room"].get("openings", [])}
    if not J.get("objects") and {"door", "window"} - kinds:
        ops.append("no " + " or ".join(k for k in ("open door", "window") if k.split()[-1] not in kinds) + " was recognised. That does not mean there is none: "
                   "windows and closed doors come with the furniture step")
    out = (f"\nThe room{' (partly assumed)' if g.get('assumed') else ''}: {overlay.area(J):.1f} m2, {len(J['room']['polygon_xz'])} walls, ceiling {J['room']['height']:.2f} m; {dist}.\nOpenings: {'; '.join(ops) or 'none'}.")
    if c := rep.get("scale"):
        out += f"\nSize: {c['source']}; {sc.expected(c)}."
        if c.get("warning"):
            out += f"\nWARNING: {c['warning']}"
        for what, m in rep.get("known_later", []):
            out += f"\nNoted, not used yet: {what} = {m:.2f} m (its corners are not read yet)."
    if rep.get("misplaced"):
        out += "\nWARNING: " + misplaced(rep["misplaced"])
    if rep.get("walls_by_hand"):
        out += "\nCorrected by hand: " + ", ".join(f"wall {i} {100 * d:+.0f} cm" for i, d in rep["walls_by_hand"]) + "."
    return out
