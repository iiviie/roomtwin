"""`roomtwin objects`: ask for what only eyes can tell, check the answers, hand them to the fit. Safe to run again and again:
each call looks at answers.json, does what is possible, and says what is needed next."""
from __future__ import annotations
import importlib
import json

import numpy as np

from .. import spec
from . import scale as sc, sheets, tasks as T
from .new import apply_known
from .rooms import Room, say

WAITING = 2              # exit code: a task sheet waits for answers


def objects(scene, tasks_only=False, auto=False, model="opus", accept=False, redo_points=()):
    room = Room(scene)
    room.need("cams")
    views = room.views()
    for turn in range(6 if auto else 1):
        try:
            answers = room.answers()
        except json.JSONDecodeError as e:
            raise SystemExit(f"{room.answers_path} is not valid JSON: {e}")
        stage = T.stage(answers)
        if stage == "inventory":
            d = sheets.inventory(room, views)
            if not auto:
                return _wait(d, f"{len(views)} gridded photos", room)
            _ask(room, d, model, "inventory"); continue
        errors, warnings = T.check(answers, views, need_points=False)
        if errors:
            return _problems(room, errors, warnings, "The list of objects has mistakes. Correct them in")
        if stage == "points":
            missing = [o["id"] for o in answers["objects"] if not o.get("points")]
            d = sheets.points(room, views, answers)
            if not auto:
                say(f"{len(answers['objects'])} objects listed, {len(missing)} still without points: {', '.join(missing)}")
                return _wait(d, f"zoomed crops of {len(missing)} objects", room)
            _ask(room, d, model, "points"); continue
        errors, warnings = T.check(answers, views)
        sheets.answers_overlay(room, views, answers)
        if errors and not accept:
            d = sheets.recheck(room, views, answers, errors)
            if auto and turn < 5:
                _ask(room, d, model, "recheck"); continue
            _problems(room, errors, warnings, "Some points do not fit. Correct them in")
            return _wait(d, "close-ups of those points", room)
        break
    else:
        raise SystemExit("The automatic reader gave no usable answers after 6 rounds. Do the task sheets in a Claude Code session instead.")
    for w in warnings:
        say(f"  note: {_line(w)}")
    say(quality(answers, views))
    say(f"  Look at {room.overlays / 'all_answers.jpg'} once: every outline must sit on its object.")
    refine_scale(room, answers)
    if tasks_only:
        return 0
    return fit(room, answers)


def quality(answers, views):
    T3 = T.triangulated(answers, views)
    r = np.array([q["worst_px"] for t in T3.values() for q in t.values()])
    if not len(r):
        return "  No point is given in two photos, nothing could be checked."
    return (f"  {len(answers['objects'])} objects, {len(r)} corners seen in two or more photos. They agree to {np.median(r):.1f} grid units "
            f"(median of the worst photo per corner), 9 of 10 within {np.percentile(r, 90):.1f}.")


def _line(p):
    where = " ".join(str(p[k]) for k in ("object", "photo", "point") if p.get(k))
    return f"{where}: {p['text']}" if where else p["text"]


def _problems(room, errors, warnings, title):
    say(f"{title} {room.answers_path}:")
    for e in errors[:40]:
        say(f"  - {_line(e)}")
    if len(errors) > 40:
        say(f"  ... and {len(errors) - 40} more")
    return WAITING


def _wait(folder, what, room):
    say(f"\nNow somebody with eyes is needed ({what}).\n  1. Open {folder / 'README.md'} and follow it.\n  2. The answers go into {room.answers_path}.\n"
        f"  3. Run the same command again.\nIn Claude Code just say: \"do the roomtwin task in {folder}\".")
    return WAITING


# ------------------------------------------------------------------------------------------------ sizes that help the scale

def measured(answers, views, what):
    """"desk width" -> metres in the present scale from the corner points, or None. Names: id or name + width, height or depth."""
    who, _, dim = what.rpartition(" ")
    axis = dict(width=0, wide=0, height=1, depth=2, length=2).get(dim)
    o = next((o for o in answers["objects"] if who in (o["id"], o["id"].replace("_", " "), o.get("name", "").lower())), None)
    if axis is None or o is None:
        return None
    pts = T.triangulated(answers, views, {o["id"]}).get(o["id"], {})
    at = {n: T.KINDS[o["kind"]].points[n].at for n in pts if T.KINDS[o["kind"]].points[n].at}
    full = [n for n in at if None not in at[n]]
    d = [np.linalg.norm(pts[a]["xyz"] - pts[b]["xyz"]) for a in full for b in full
         if at[b][axis] - at[a][axis] == 1 and all(at[a][k] == at[b][k] for k in range(3) if k != axis)]
    if not d and axis == 1 and o.get("on") == "floor":
        d = [pts[n]["xyz"][1] for n in at if at[n][1] == 1]
    return float(np.median(d)) if d else None


def refine_scale(room, answers):
    """Doors, desks and objects of known size sharpen a guessed scale; lengths written into answers.json replace it."""
    rep, views = room.report(), room.views()
    if "scale" not in rep:
        return                                          # room1: its scale comes from the annotated MacBook
    if answers.get("lengths"):
        from ..recon_format import load_recon
        from .known import marked_lengths
        rec = load_recon(room.recon); s = rep["scale"]["metres_per_unit"]
        known = [(n, m, u * s, sig) for n, u, m, sig in marked_lengths(rec, {"units": "sheet", "lengths": answers["lengths"]})]
        if any(abs(m / now - 1) > .003 for _, m, now, _ in known):
            now = {n: v for n, _, v, _ in known}
            apply_known(room, [(n, m, sig) for n, m, _, sig in known], now.get)
        return
    later = [(w, m) for w, m in rep.get("known_later", []) if measured(answers, views, w)]
    if later:
        apply_known(room, later, lambda w: measured(answers, views, w))
        return
    if rep["scale"]["source"] == "known length":
        return
    s = rep["scale"]["metres_per_unit"]
    hints = [sc.Hint(**h) for h in rep["scale"]["hints"] if h["name"] not in ("door", "desk") and not h["name"].startswith("size of")]
    n = len(hints)
    for o in answers["objects"]:
        if o["kind"] == "door" and (h := _door_height(o, answers, views)):
            hints.append(sc.height_hint("door", h / s, sc.DOOR_M, sc.SIGMA["door"], f"measured {h:.2f} m before the correction"))
        if o["kind"] == "desk" and (h := measured(answers, views, f"{o['id']} height")):
            hints.append(sc.height_hint("desk", h / s, sc.DESK_M, sc.SIGMA["desk"], f"measured {h:.2f} m before the correction"))
        model = o.get("attrs", {}).get("model")
        from ..references import KNOWN_OBJECTS
        if o["kind"] == "laptop" and model in KNOWN_OBJECTS:
            w, d = (measured(answers, views, f"{o['id']} {k}") for k in ("width", "depth"))
            if w and d:
                q = KNOWN_OBJECTS[model]
                hints.append(sc.height_hint(f"size of {o['id']}", (w + d) / s, q["width_m"] + q["depth_m"], .02, model))
    if len(hints) == n:
        return
    c = sc.combine(hints)
    k = c["metres_per_unit"] / s
    if abs(k - 1) > .003:
        from .new import find_walls, rescale, write_empty_room
        say(f"  What was read off the photos ({', '.join(h.name for h in hints[n:])}) corrects the scale by {100 * (k - 1):+.1f} %.")
        rescale(room, k); find_walls(room); write_empty_room(room)
    room.note(scale=c)
    say(sc.describe(c))


def _door_height(o, answers, views):
    t = T.triangulated(answers, views, {o["id"]}).get(o["id"], {})
    y = [t[n]["xyz"][1] for n in ("top_left", "top_right") if n in t and t[n]["angle_deg"] > 4 and t[n]["worst_px"] < 12]
    return float(np.mean(y)) if y else None


# ------------------------------------------------------------------------------------------------ to the fit part

def fit(room, answers):
    """roomtwin.fit.fit(J, answers, views) -> J with objects, lights and openings. Built by another part."""
    try:
        run = importlib.import_module("roomtwin.fit").fit
    except (ImportError, AttributeError):
        say(f"\nThe answers are complete and checked. The step that turns them into furniture (roomtwin/fit) is not part of this version yet, "
            f"so {room.room_json} still holds the empty room.")
        return 3
    J = spec.load(room.room_json) if room.room_json.exists() else {"schema": spec.SCHEMA}
    J = run(J, answers, room.views())
    spec.save(J, room.room_json)
    from .overlay import contact, object_overlays
    object_overlays(room, J)
    contact(sorted(room.overlays.glob("objects_*.jpg")), room.overlays / "all_objects.jpg")
    say(f"\n{len(J['objects'])} objects and {len(J['lights'])} lamps are in {room.room_json}.\nLook at {room.overlays / 'all_objects.jpg'}. Next:  roomtwin blend {room.root}")
    return 0


def _ask(room, folder, model, round_):
    from . import auto
    auto.answer(room, folder, model, round_)
