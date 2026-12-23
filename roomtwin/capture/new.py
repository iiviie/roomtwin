"""`roomtwin new`: a folder of photos -> cameras, floor, scale, walls, metric depth, and a first, empty room.json.

Every step leaves files in rooms/<name>/ and is skipped when they are there, so an interrupted run goes on where it
stopped; `redo` names the first step to repeat. The two networks run in their own Python (envs/mast3r) behind the queue of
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
from . import photos as ph, scale as sc
from .frame import find_frame, to_metric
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


def new(folder, out, known=(), known_file=None, gap_min=ph.GAP_MIN, redo=None):
    room = Room(out)
    if room.legacy:
        raise SystemExit(f"{room.name} is the old room with its own folders. Choose another name for --out.")
    if redo and redo not in STEPS:
        raise SystemExit(f"--redo: choose one of {', '.join(STEPS)}")
    todo = STEPS[STEPS.index(redo):] if redo else ()
    t0, took = time.time(), {}
    known = [sc.parse_known(k) for k in known]

    def step(name, done, title, fn):
        n = STEPS.index(name) + 1
        if name not in todo and done():
            say(f"{n}/{len(STEPS)} {title}: already there")
            return
        say(f"{n}/{len(STEPS)} {title}")
        t = time.time(); fn(); took[name] = round(time.time() - t)
        say(f"      done in {_minutes(took[name])}")
    listed = room.images / "photos.json"
    step("photos", listed.exists, "Reading the photos", lambda: _photos(room, folder, gap_min))
    items = json.loads(listed.read_text())
    n = len(items); pairs = n * (n - 1) // 2
    step("cameras", (room.recon / "recon.npz").exists,
         f"Where each photo was taken (MASt3R, {pairs} photo pairs, about {_minutes(pairs * SEC_PER_PAIR + 60)} when nothing else runs)",
         lambda: _cameras(room))
    step("mono", (room.mono / "depths.npz").exists, f"Depth of each photo (MoGe-2, about {_minutes(n * SEC_PER_PHOTO + 20)})", lambda: _mono(room))
    step("frame", room.cams.exists, "Floor, up and scale", lambda: measure(room, known, known_file))
    step("depth", (room.depth / "stats.json").exists, f"Depth in metres (about {_minutes(10 * n + 10)})",
         lambda: run([*LOCK, sys.executable, "-m", "roomtwin.metric_depth", "--scene", room.root], room.work / "log/depth.txt"))
    step("shell", room.shell_path.exists, "Walls, ceiling and openings", lambda: _shell(room, known))
    room.note(seconds={**room.report().get("seconds", {}), **took})
    say(summary(room))
    say(f"\n{_minutes(time.time() - t0)} in all. Look at {room.root / 'private/checks'}: plan.png, and the green wall lines on the photos.\n"
        f"Next, the furniture:  roomtwin objects {room.root} --tasks")
    return room


def _minutes(s):
    return f"{s:.0f} s" if s < 90 else f"{s / 60:.0f} min"


def _photos(room, folder, gap_min):
    items = ph.ingest(folder, room.images, gap_min, log=lambda m: say("    " + m))
    s = ph.session_names(items)
    say(f"      {len(items)} photos" + (f" in {len(s)} sessions (a pause of over {gap_min} min; furniture may have moved in between): "
                                       + "; ".join(f"{v[0]} to {v[-1]}" for v in s.values()) if len(s) > 1 else ", one session"))
    if len(items) < 8:
        say("      That is few. 12 or more, from every corner and with the furniture's feet visible, give a better room.")
    if len(items) > 25:
        say("      That is many: every photo is compared with every other. 12 to 20, spread over the room, are enough and much faster.")
    sharp = {i["name"]: ph.sharpness(room.images / f"{i['name']}.jpg") for i in items}
    blurred = [n for n, v in sharp.items() if v < 0.15 * np.median(list(sharp.values()))]
    if blurred:
        say(f"      Probably blurred: {', '.join(blurred)}. Retake or remove them if the result is poor.")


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

def measure(room, known=(), known_file=None):
    """Floor, up, wall directions and scale -> cams.json and work/recon/metric_transform.json."""
    rec, meta = load_recon(room.recon), json.loads((room.recon / "meta.json").read_text())
    hints = sc.network_hints(rec, meta, room.mono / "depths.npz")
    rough = hints[0].metres_per_unit
    f = find_frame(rec, 1 / rough)
    if f["tilt_from_phones_deg"] > 15:
        say(f"      Warning: the floor found is {f['tilt_from_phones_deg']:.0f} deg off how the phone was held. Check the overlays.")
    ceiling = _ceiling_units(rec, f, rough)
    if ceiling:
        hints.append(sc.height_hint("ceiling", ceiling, sc.CEILING_M, sc.SIGMA["ceiling"], "rooms are 2.4 to 3.0 m high"))
    later = []
    for what, m in known:
        if what in ("ceiling", "ceiling height", "room height"):
            if not ceiling:
                raise SystemExit("--known ceiling: the photos do not show the ceiling. Give another length.")
            hints.append(sc.height_hint("known ceiling", ceiling, m, sc.known_sigma(m)))
        else:
            later.append([what, m])              # walls are known after the shell step, furniture after `objects`
    if known_file:
        from .known import marked_lengths
        hints += [sc.height_hint(f"known {n}", u, m, s) for n, u, m, s in marked_lengths(rec, known_file)]
    c = sc.combine(hints)
    write_frame(room, rec, f, c["metres_per_unit"])
    room.note(scale=c, known_later=later, frame={k: v for k, v in f.items() if k not in ("R", "origin", "floor_n", "floor_d")})
    say(sc.describe(c))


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


def rescale(room, k):
    """Everything metric times k. Cameras, depth and room.json are multiplied, the shell is found again (30 s)."""
    for c in (cams := json.loads(room.cams.read_text())):
        c["t"] = (np.array(c["t"]) * k).tolist()
    room.cams.write_text(json.dumps(cams, indent=1))
    T = json.loads(room.transform.read_text())
    T.update(scale=T["scale"] * k, t=(np.array(T["t"]) * k).tolist())
    room.transform.write_text(json.dumps(T, indent=1))
    for p in [*room.depth.glob("*.npz"), room.recon / "points.npz"]:
        if not p.exists():
            continue
        with np.load(p) as z:
            d = {n: z[n] for n in z.files}
        for n in ("depth_m", "t", "xyz"):
            if n in d:
                d[n] = (d[n] * k).astype(d[n].dtype)
        np.savez_compressed(p, **d)
    if room.room_json.exists():
        spec.save(scale_scene(json.loads(room.room_json.read_text()), k), room.room_json)


def scale_scene(J, k):
    """A room.json times k: positions, sizes, points, openings. Light output and angles stay."""
    LEN = {"pos", "size", "points", "boxes", "look_at", "height", "seat_h", "s0", "s1", "y0", "y1", "length", "top", "w", "panel_h",
           "polygon_xz", "skirting", "r"}
    mul = lambda v: [mul(x) for x in v] if isinstance(v, list) else v * k if isinstance(v, (int, float)) and not isinstance(v, bool) else v

    def walk(q):
        if isinstance(q, list):
            return [walk(x) for x in q]
        if isinstance(q, dict):
            return {n: mul(v) if n in LEN and isinstance(v, (int, float, list)) else walk(v) for n, v in q.items()}
        return q
    return {n: v if n == "subject" else walk(v) for n, v in J.items()}         # the person in the room does not grow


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


def _shell(room, known=()):
    from . import overlay
    find_walls(room)
    walls = [(w, m) for w, m in (known or room.report().get("known_later", [])) if _wall_length(room.shell(), w)]
    if walls and room.report()["scale"]["source"] != "known length":
        apply_known(room, walls)
    write_empty_room(room)
    overlay.shell_overlays(room)


def _wall_length(shell, what):
    """"wall 2", "room length", "room width", "door width", "ceiling" -> metres in the present scale, or None."""
    if what.startswith("wall ") and what[5:].isdigit():
        return next((w["length_m"] for w in shell["walls"] if w["index"] == int(what[5:])), None)
    d = sorted((p["distance_m"] for p in shell["measures"]["parallel_distances"]), reverse=True)
    if what in ("room length", "longest wall") and d:
        return d[0]
    if what == "room width" and len(d) > 1:
        return next((x for p in shell["measures"]["parallel_distances"] for x in [p["distance_m"]] if not _parallel(shell, p, d[0])), d[-1])
    if what in ("ceiling", "ceiling height", "room height"):
        return shell["H"]
    if what == "door width":
        return next((o["width_m"] for o in shell["openings"] if o["kind"] == "door"), None)
    return None


def _parallel(shell, p, longest):
    n = {w["index"]: np.array(w["n3"]) for w in shell["walls"]}
    q = next(x for x in shell["measures"]["parallel_distances"] if x["distance_m"] == longest)
    return abs(n[p["walls"][0]] @ n[q["walls"][0]]) > 0.7


def apply_known(room, known, sizes=None):
    """Correct the scale with measured lengths: [(what, metres[, sigma])]. `sizes(what)` looks up furniture in the present scale."""
    c, used = room.report()["scale"], []
    old = c["metres_per_unit"]
    hints = [sc.Hint(**h) for h in c["hints"] if not h["name"].startswith("known")]
    for what, m, *s in known:
        now = _wall_length(room.shell(), what) or (sizes(what) if sizes else None)
        if now is None:
            raise SystemExit(f"--known {what!r}: I cannot find that. Known here: ceiling, room length, room width, wall 0..{len(room.shell()['walls']) - 1}, "
                             "door width, and after `roomtwin objects` every object, e.g. \"desk width\".")
        hints.append(sc.Hint(f"known {what}", old * m / now, s[0] if s else sc.known_sigma(m), f"was {now:.3f} m, is {m:.3f} m"))
        used.append(what)
    c = sc.combine(hints)
    k = c["metres_per_unit"] / old
    rescale(room, k)
    room.note(scale=c, known_later=[q for q in room.report().get("known_later", []) if q[0] not in used])
    say(f"      Scale corrected by {100 * (k - 1):+.1f} %"); say(sc.describe(c))
    find_walls(room)
    return k


def write_empty_room(room):
    """room.json with the shell only; keeps the objects of an earlier one."""
    g, old = room.shell(), json.loads(room.room_json.read_text()) if room.room_json.exists() else {}
    ops = []
    for o in g["openings"]:
        L = g["walls"][o["wall"]]["length_m"]
        ops.append(dict(wall=o["wall"], kind=o["kind"], s0=round(max(o["s0"], 0), 3), s1=round(min(o["s1"], L), 3), y0=0 if o["kind"] == "door" else round(o["y0"], 3),
                        y1=round(min(o["y1_model"], g["H"]), 3), source="fit" if o["kind"] != "door" or o["top_bounded"] else "prior"))
    kept = {k: v for k, v in old.get("room", {}).items() if k not in ("polygon_xz", "height", "openings")}
    J = {**old, "schema": spec.SCHEMA, "units": "m", "up": "y",
         "room": {"polygon_xz": [[round(v, 4) for v in p] for p in g["polygon_xz"]], "height": round(g["H"], 4),
                  "openings": ops, "wall_mat": {"kind": "plaster", "color": "#e6e1d6"}, "ceiling_mat": {"kind": "plaster", "color": "#efede7"},
                  "floor_mat": {"kind": "wood_planks", "color": "#b08a62"}, **kept},
         "objects": old.get("objects", []), "lights": old.get("lights", []),
         "phone": old.get("phone", {"lenses": {"0.5x": 14, "1x": 26, "2x": 52}, "video_crop": 1.1})}
    spec.save(J, room.room_json)


def summary(room):
    g, c = room.shell(), room.report()["scale"]
    d = sorted(g["measures"]["parallel_distances"], key=lambda p: -p["distance_m"])
    dist = ", ".join(f"wall {p['walls'][0]} to wall {p['walls'][1]} {p['distance_m']:.2f} m" for p in d[:3])
    J = json.loads(room.room_json.read_text())                          # its openings also know the answers
    ops = ", ".join(f"{o['kind']} {o['s1'] - o['s0']:.2f} m wide in wall {o['wall']}" for o in J["room"]["openings"]) or "none seen from here (closed doors come with the furniture step)"
    return (f"\nThe room{' (partly assumed)' if g.get('assumed') else ''}: {g['floor_area_m2']:.1f} m2, {len(g['walls'])} walls, ceiling {g['H']:.2f} m; {dist}.\nOpenings: {ops}.\n"
            f"Scale: {c['source']}, expected error about {sc.percent(c['sigma'])}.")
