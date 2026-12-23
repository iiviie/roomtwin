"""`roomtwin objects`: ask for what only eyes can tell, check the answers, hand them to the fit. Safe to run again and again:
each call looks at answers.json, does what is possible, and says what is needed next."""
from __future__ import annotations
import importlib
import json

import numpy as np

from .. import spec
from . import scale as sc, sheets, size, tasks as T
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
        if errors:                                          # also when the points are given: this part has nothing to look at in a photo
            return _problems(room, errors, warnings, "The list of objects has mistakes. Correct them in")
        if stage == "points":
            missing = [o["id"] for o in T.unread(answers)]
            d = sheets.points(room, views, answers)
            if not auto:
                say(f"{len(answers['objects'])} objects listed, {len(missing)} still without points: {', '.join(missing)}")
                return _wait(d, f"zoomed crops of {len(missing)} objects", room)
            _ask(room, d, model, "points"); continue
        errors, warnings = T.check(answers, views, scene=room.scene())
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
    if lost := [o["id"] for o in answers["objects"] if not o["points"]]:
        say(f"  Not placed, because no photo shows a readable corner of it: {', '.join(lost)}.")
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

def refine_scale(room, answers):
    """Doors, desks and objects of known size sharpen a guessed size; lengths written into answers.json replace the guess."""
    rep, views = room.report(), room.views()
    if "scale" not in rep:
        return                                          # room1: its scale comes from the annotated MacBook
    s, look = rep["scale"]["metres_per_unit"], lambda w: size.measured(answers, views, w)
    known = [(w, m) for w, m in rep.get("known_later", []) if look(w)]
    if answers.get("lengths"):
        from ..recon_format import load_recon
        from .known import marked_lengths
        have = {h["name"]: h["metres_per_unit"] for h in rep["scale"]["hints"]}
        known += [(n, m, sig, u * s) for n, u, m, sig in marked_lengths(load_recon(room.recon), {"units": "sheet", "lengths": answers["lengths"]})
                  if abs(have.get(f"known {n}", 0) / (m / u) - 1) > 1e-4]
    if known:
        try:
            size.apply_known(room, known, look)
        except size.Doubtful as e:
            say(f"  WARNING: {e}")
    c = room.report()["scale"]; s = c["metres_per_unit"]
    if sc.is_known(c):
        return
    hints = [sc.Hint(**h) for h in c["hints"] if h["name"] not in ("door", "desk") and not h["name"].startswith("size of")]
    n = len(hints)
    for o in answers["objects"]:
        if o["kind"] == "door" and (h := _door_height(o, answers, views)):
            hints.append(sc.height_hint("door", h / s, sc.DOOR_M, sc.SIGMA["door"], f"it was {h:.2f} m high before this correction"))
        if o["kind"] == "desk" and (h := look(f"{o['id']} height")):
            hints.append(sc.height_hint("desk", h / s, sc.DESK_M, sc.SIGMA["desk"], f"it was {h:.2f} m high before this correction"))
        model = o.get("attrs", {}).get("model")
        from ..references import KNOWN_OBJECTS
        if o["kind"] == "laptop" and model in KNOWN_OBJECTS:
            w, d = (look(f"{o['id']} {k}") for k in ("width", "depth"))
            if w and d:
                q = KNOWN_OBJECTS[model]
                hints.append(sc.height_hint(f"size of {o['id']}", (w + d) / s, q["width_m"] + q["depth_m"], .02, model))
    if len(hints) == n:
        return
    c = sc.combine(hints)
    k = c["metres_per_unit"] / s
    say(f"  What was read off the photos ({', '.join(h.name for h in hints[n:])}) corrects the size by {100 * (k - 1):+.1f} %.")
    if abs(k - 1) > 1e-4:
        size.rescale(room, k, scale=c)
    else:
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
    gone = set(room.report().get("fitted", [])) - {o["id"] for o in answers["objects"]}          # taken out of the answers since the last fit
    for k in ("objects", "lights"):
        J[k] = [o for o in J.get(k, []) if o["id"] not in gone]
    views = room.views(); J = run(J, answers, views)
    colours(room, J, views)
    spec.save(J, room.room_json); room.note(fitted=[o["id"] for o in answers["objects"]])
    from .overlay import contact, object_overlays, shell_overlays
    object_overlays(room, J); shell_overlays(room)          # the second: size, doors and windows may be new
    contact(sorted(room.overlays.glob("objects_*.jpg")), room.overlays / "all_objects.jpg")
    say(f"\n{len(J['objects'])} objects and {len(J['lights'])} lamps are in {room.room_json}.\nLook at {room.overlays / 'all_objects.jpg'}. Next:  roomtwin blend {room.root}")
    return 0


def colours(room, J, views):
    """Own colours of everything, measured in the photos, into J. Never a reason to stop: without them the room keeps the colours it has."""
    before = json.loads(json.dumps(J))
    try:
        from ..fit import colours as K
        found, done = K.colour(J, views)
    except Exception as e:
        J.clear(); J.update(before); say(f"  Colours could not be measured ({type(e).__name__}: {e}); they stay as they were."); return
    kept = [" ".join(k) if isinstance(k, tuple) else k for k in done if done[k] == "kept"]
    room.note(colours={" ".join(k) if isinstance(k, tuple) else k: {"color": K.hexed(c.rgb), "confidence": round(c.sure, 2), "photos": c.photos, "used": done.get(k, "kept")} for k, c in found.items()})
    say(f"  Colours measured in the photos: {len(done) - len(kept)} surfaces" + (f"; left as they were: {', '.join(kept)}" if kept else "") + ". A colour you know: add \"sure\": true to its material.")
    if doubtful := sorted((c.sure, " ".join(k) if isinstance(k, tuple) else k) for k, c in found.items() if done.get(k) == "measured" and c.sure < .2):
        say(f"  Doubtful, look at them or name their colour in answers.json (\"mat\": {{\"color\": \"#rrggbb\"}}): {', '.join(k for _, k in doubtful[:12])}" + (f" and {len(doubtful) - 12} more" if len(doubtful) > 12 else "") + ".")


def _ask(room, folder, model, round_):
    from . import auto
    auto.answer(room, folder, model, round_)
