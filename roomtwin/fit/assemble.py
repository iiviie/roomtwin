"""rooms/<name>/: base.json + answers + parts/*.json -> room.json.

    base.json            the empty room: walls, height, openings, beams, lights, defaults, phone, subject. Written once, by hand or by `roomtwin new`.
    answers.json, answers/*.json    what was read off the photos (roomtwin.capture.tasks). Each object is fitted here.
    parts/*.json         finished pieces: {"objects": [...], "lights": [...], "room": {...}, "light_presets": {...}, ...}

One person, one file: files never repeat each other's ids, except that a part may ADD fields to an object that was fitted or that the base has:
{"id": "wardrobe", "mat": {...}} gives the fitted wardrobe a material. A pose or size given in a part wins over the fitted one.
Order: base, then the fits, then the parts by file name, then the photo session named in base.json ("session": "A") becomes the default pose, then
the layout clean-up (layout.py), then validation.
"""
from __future__ import annotations
import copy
import json
import math
from pathlib import Path

import numpy as np

from .. import spec
from ..capture import tasks as T
from . import layout
from .solve import fit_object, session_name

LUMENS = {"tube": (1800, 5500), "ring": (1000, 4800), "lamp": (300, 2700), "pendant": (800, 3000), "panel": (900, 5000), "fairy": (40, 2700)}      # usual ones, when nobody measured


def _json(f):
    try:
        return json.loads(f.read_text())
    except json.JSONDecodeError as e:
        raise SystemExit(f"{f} is not valid JSON: {e}")


def read_answers(root):
    """All answer files as one, and which file every object came from."""
    root = Path(root); out, src = {"schema": T.SCHEMA, "objects": []}, {}
    for f in [root / "answers.json", *sorted((root / "answers").glob("*.json"))]:
        if not f.exists():
            continue
        A = _json(f)
        for o in A.get("objects", []):
            if o["id"] in src:
                raise SystemExit(f"{o['id']!r} is in {src[o['id']]} and in {f.name}: one object, one file")
            src[o["id"]] = f.name; out["objects"].append(o)
    return out, src


def order(objects, known=()):
    """Supports before the things on them."""
    out, left, have = [], list(objects), set(known) | {"floor", "wall", "ceiling", None}
    while left:
        need = lambda o: {o.get("on"), *(q.get("on") for q in o.get("sessions", {}).values())}
        go = [o for o in left if need(o) <= have]
        if not go:
            raise SystemExit("these stand on something that does not exist: " + ", ".join(f"{o['id']} on {sorted(map(str, need(o) - have))}" for o in left))
        out += go; have |= {o["id"] for o in go}; left = [o for o in left if o not in go]
    return out


def merge(J, part, name=""):
    """Add a fragment to the scene: new ids are added, known ids get the part's fields on top. -> notes"""
    notes = []
    for k, v in part.items():
        if k in ("objects", "lights"):
            by = {o["id"]: o for o in J.setdefault(k, [])}
            for o in v:
                if o["id"] in by:
                    old = by[o["id"]]
                    if "source" in old and {"pos", "size", "points"} & set(o):
                        notes.append(f"{name}: {o['id']} keeps the place or size written there, not the fitted one"); old["source"] = o.get("source", "user")
                    old.update({**copy.deepcopy(o), **({"kind": old["kind"]} if o.get("kind") == "mesh" else {})})      # a measured shape changes how a mattress looks, not what it is
                else:
                    J[k].append(copy.deepcopy(o)); by[o["id"]] = J[k][-1]
        elif k == "room":
            R = J.setdefault("room", {})
            for f, q in v.items():
                if f == "openings":
                    for op in q: add_opening(R, op)
                elif isinstance(q, dict) and isinstance(R.get(f), dict) and f == "wall_mats":
                    R[f].update(q)
                else:
                    R[f] = copy.deepcopy(q)
        elif isinstance(v, dict) and isinstance(J.get(k), dict):
            J[k].update(copy.deepcopy(v))
        elif k == "shots":
            J.setdefault(k, []).extend(copy.deepcopy(v))
        elif k not in ("schema", "note", "read_by"):
            J[k] = copy.deepcopy(v)
    return notes


def use_session(J, g):
    """Make session g the way the room looks when nobody asks for a session. What stood elsewhere before becomes the pose of the other session."""
    names = {s for o in J["objects"] + J["lights"] for s in o.get("sessions", {})} | {g}
    for o in J["objects"] + J["lights"]:
        now = o.get("sessions", {}).get(g)
        if not now: continue
        for s in names - {g}:
            o["sessions"][s] = {**{k: copy.deepcopy(o.get(k, False)) for k in now if k in o or k == "absent"}, **o["sessions"].get(s, {})}
        o.update(copy.deepcopy(now)); o["sessions"].pop(g)
        if not o.get("absent"): o.pop("absent", None)


def add_opening(R, op):
    """An opening replaces one of the same kind that it overlaps in the same wall."""
    ops = R.setdefault("openings", [])
    R["openings"] = [q for q in ops if not (q["wall"] == op["wall"] and q["kind"] == op["kind"] and q["s0"] < op["s1"] and op["s0"] < q["s1"])] + [op]


def add_fitted(J, a, e):
    """Put a fitted entry into the scene. A lamp the base already knows keeps its measured light."""
    if a["kind"] in T.OPENINGS:
        return add_opening(J["room"], e)
    k = "lights" if a["kind"] in spec.LIGHTS else "objects"; old = next((o for o in J[k] if o["id"] == e["id"]), None)
    if k == "lights" and old is None:
        lm, cct = LUMENS[a["kind"]]; e = {**e, "lumens": lm, "cct": cct, "owned": True}
    if old is not None:
        old.update({q: v for q, v in e.items() if not (k == "lights" and q == "on")})
    else:
        J[k].append(e)


def fit(J, answers, views, use_depth=False):
    """Fit every object of the answers into scene J and clean up the layout (the interface roomtwin.capture.objects calls). -> J, changed in place."""
    return settle(J, fit_all(J, answers, views, use_depth), views)


def fit_all(J, answers, views, use_depth=False, known=()):
    """-> {id: solved problem}; the entries are added to J. known: objects from elsewhere that things may stand on."""
    J.setdefault("objects", []); J.setdefault("lights", []); J.setdefault("schema", spec.SCHEMA); problems = {}
    todo = [a for a in answers["objects"] if a.get("points")]
    done = {o["id"]: o for o in [*J["objects"], *known] if o["id"] not in {a["id"] for a in todo} and "pos" in o}
    for a in order(todo, done):
        e, P = fit_object(a, J, views, done, use_depth); done[a["id"]] = e; problems[a["id"]] = P; add_fitted(J, a, e)
    return problems


def settle(J, problems, views):
    """Layout clean-up; the evidence of whatever moved is measured again at its new place."""
    notes = layout.settle(J, sorted({session_name(v) for v in views.values()}) if len({v.session for v in views.values()}) > 1 else ())
    by = {o["id"]: o for o in J["objects"] + J["lights"]}
    for i, P in problems.items():
        if P is not None and i in by and "moved_cm" in by[i].get("evidence", {}):
            px = P.px_of(by[i]); by[i]["evidence"].update(px=round(float(np.median(px)), 1), px_max=round(float(px.max()), 1))
    if notes:
        J["layout_notes"] = notes
    else:
        J.pop("layout_notes", None)
    return J


def assemble(root, only=(), use_depth=False, log=print):
    """-> J, answers, problems. Writes rooms/<name>/room.json."""
    from ..capture.rooms import Room
    from .checks import face_distances, summary
    room = Room(root); root = Path(room.root); views = room.views()
    base = root / "base.json"
    if not base.exists():
        raise SystemExit(f"{base} is missing: it holds the empty room (walls, openings, lights). See roomtwin/fit/README.md")
    J = json.loads(base.read_text()); answers, src = read_answers(root); notes = []
    if answers["objects"]:
        errors, warnings = T.check(answers, views)
        for q, w in [("ERROR", e) for e in errors] + [("note", w) for w in warnings if w["object"] in only]:
            log(f"{q} {src.get(w['object'], '')} " + " ".join(str(w[k]) for k in ("object", "photo", "point") if w.get(k)) + f": {w['text']}")
    parts = {f.name: _json(f) for f in sorted((root / "parts").glob("*.json"))}
    problems = fit_all(J, answers, views, use_depth, [o for p in parts.values() for o in p.get("objects", [])])
    for name, p in parts.items():
        notes += merge(J, p, name)
    if J.get("session"):
        use_session(J, J["session"])
    settle(J, problems, views); by = {o["id"]: o for o in J["objects"] + J["lights"]}
    for i, P in problems.items():
        if P is not None and i in by:
            ev = by[i]["evidence"]; q = P.leave_one_out()
            if q is not None:
                ev["px_without"] = round(q, 1)
            faces = summary([r for g in P.groups for r in face_distances(by[i], {k: v for k, v in views.items() if g == "*" or session_name(v) == g}, None if g == "*" else g)])[0]
            if faces:
                ev["depth_cm"] = faces
    if notes:
        J["merge_notes"] = notes
    bad = spec.validate(J)
    if bad:
        raise SystemExit("room.json would not be valid:\n  " + "\n  ".join(bad))
    spec.save(J, root / "room.json"); log(report(J, only)); log(f"\n{root / 'room.json'}: {len(J['objects'])} objects, {len(J['lights'])} lights, {len(J['room'].get('openings', []))} openings")
    return J, answers, views


def verdict(e):
    """Why an entry should be looked at again, or an empty string."""
    v = e.get("evidence", {}); out = []
    if v.get("px", 0) > 6: out.append(f"points {v['px']:.0f} off")
    elif v.get("px_max", 0) > 15: out.append(f"check {v['worst']} ({v['px_max']:.0f} off)")
    if v.get("px_without", 0) > 12: out.append("one photo disagrees")
    if any(abs(c) > 4 for c in v.get("depth_cm", {}).values()): out.append("depth disagrees")
    if v.get("moved_cm", 0) > 2: out.append("moved a lot by the layout step")
    return "; ".join(out)


def report(J, only=()):
    """Table for people: what was measured, how well it fits, what to look at."""
    L = [f"{'':18s}{'kind':12s}{'size w h d (m)':>20s}  {'x      y      z':>20s} {'yaw':>6s}  px  max without  depth cm (front top side ...)   look at"]
    for o in J["objects"] + J["lights"] + J["room"].get("openings", []):
        v = o.get("evidence")
        if not v or only and o.get("id") not in only:
            continue
        name = o.get("id", o["kind"]); size = o.get("size") or ([o["s1"] - o["s0"], o["y1"] - o["y0"]] if "s0" in o else [o["length"]] if "length" in o else [])
        pos = o.get("pos", [o.get("s0", math.nan), o.get("y0", math.nan), math.nan]) if "points" not in o else [math.nan] * 3
        guess = "".join(f" {g} guessed." for g in v.get("guessed", [])); L.append(
            f"{name:18s}{o['kind']:12s}{' '.join(f'{s:.3f}' for s in size):>20s}  {' '.join(f'{c:6.3f}' for c in pos)} {o.get('yaw_deg', math.nan):6.1f} {v.get('px', math.nan):3.1f} {v.get('px_max', math.nan):4.1f} {v.get('px_without', math.nan):6.1f}   "
            f"{' '.join(f'{f} {c:+.1f}' for f, c in v.get('depth_cm', {}).items()):32s} {verdict(o)}{guess}{' ' + '; '.join(v['notes']) if v.get('notes') else ''}")
    return "\n".join(L + [f"  note: {n}" for n in J.get("layout_notes", []) + J.get("merge_notes", [])])
