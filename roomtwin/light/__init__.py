"""Light for a person in a known room: how good is it, and what is the smallest change that makes it good? docs/light.md

    advise(J, view, when=None)          the ladder of recommendations
    score_light(J, view, preset)        one set-up: total, terms, why, fix
    luminance(J, views, preset)         face and background brightness for many views, fast
    surfaces(J, preset)                 brightness of every object, wall, floor and ceiling
    joint(J, shots)                     best (shot, light) pairs
    apply(J, advice)                    room.json with the recommended set-ups in it, as presets and shots
    lumens_from_sheet(...)              measure a lamp with a photo of a white sheet
J is a loaded room.json, view a dict as in docs/design.md: {pos, look_at | yaw_deg / pitch_deg, lens, aspect, subject, hero, preset}.
A view that shows no face (nobody in it, the phone behind the person, a "hero" thing) is judged by the thing it shows.
"""
import copy, json
import numpy as np
from .. import spec
from . import advise as _advise
from .advise import Search, Setup, full_view, pick, recipe, report
from .calibrate import lumens_from_sheet, nits_from_photo, nits_from_pixels
from .engine import Room
from .lamps import Lab
from .score import Camera, measure, score, stack

_rooms, _labs = {}, {}


def _kept(store, key, make, n=4):
    key = json.dumps(key, sort_keys=True); v = store.pop(key, None); store[key] = v = make() if v is None else v
    while len(store) > n:
        store.pop(next(iter(store)))
    return v


def prepare(J):
    """The room solved for light (about a second), kept until walls or furniture change. Moving a lamp costs milliseconds, and so does a chair that comes along with the person: seats are left out of the light."""
    seats = {i for o in J.get("objects", []) if spec.is_seat(o) for i in spec.riders(J, o["id"])}; R = [J["room"], [o for o in J.get("objects", []) if o["id"] not in seats]]; L = _kept(_labs, [J["room"], J.get("objects"), J.get("lights")], lambda: Lab(copy.deepcopy(J), _kept(_rooms, R, lambda: Room.from_spec(J))))
    L.J["light_presets"], L.J["subject"], L.J["start_preset"], L.J["phone"] = J.get("light_presets", {}), J.get("subject"), J.get("start_preset"), J.get("phone", {}); return L


def staged(J, view):
    """The room while this shot is filmed: what it clears away first ("dress") is gone and its chair has moved ("moves")."""
    return spec.with_dress(spec.with_dress(J, view.get("dress")), view.get("moves")) if view.get("dress") or view.get("moves") else J


def score_light(J, view, preset=None, style="natural"):
    """preset: a name, a dict, or None for the one the view (or the file) uses now. "why" explains the score, "fix" says which switch helps."""
    lab = prepare(staged(J, view)); q = Search(lab, {**view, "preset": preset} if preset is not None else view, style=style); r = report(q.now); return {"total": r["score"], **{k: r[k] for k in ("terms", "why", "lux", "iso", "facts")}, "fix": _advise.fixes(q)}


def advise(J, view, when=None, style="natural", buy=True):
    """when: "day", "night" or None (whatever the preset in use now implies)."""
    return _advise.advise(prepare(staged(J, view)), view, when, style, buy)


def _views(J, views, preset):
    lab = prepare(J); E = {}
    for v in views:
        v = full_view(J, v); p = preset if preset is not None else lab.current(v)[0]; k = json.dumps(p, sort_keys=True, default=str)
        if k not in E:
            e, w = lab.applied(p); E[k] = (lab.lamps(e), w)
        L, w = E[k]; at, cam = lab.target(v); yield v, w, stack(L, at, cam, skin=_advise.skin_of(v)) if L else None, at


def luminance(J, views, preset=None):
    """For each view: face_nits, back_nits (cd/m2 of the skin, and of what is seen around the person), lux, iso, bg_ev (stops, > 0: background brighter
    than the face), clip (share of the picture burnt out), light (0..100), about ("face", or the id of the thing that is judged instead: then face_nits is
    its brightness). About 2 ms per view of a face, 3 ms when every view has another seat, 20 ms for a thing."""
    out = []
    for v, w, S, at in _views(J, views, preset):
        a = getattr(at, "hero", "face") or "picture"
        if S is None:
            out.append(dict(about=a, face_nits=0., back_nits=0., lux=0., iso=float("inf"), bg_ev=0., clip=0., light=0.)); continue
        t, _, m = score(w, S); out.append({**{k: float(m[k][0]) for k in ("face_nits", "back_nits", "lux", "iso", "bg_ev", "clip")}, "light": float(t[0]), "about": a})
    return out


def surfaces(J, preset=None):
    """{object id, "wall 0".., "opening 0".., "floor", "ceiling": mean brightness in cd/m2}: paints the picture of a fast preview."""
    lab = prepare(J); E, w = lab.applied(preset if preset is not None else lab.current({})[0]); R = lab.room; B = w @ lab.room.respond(lab.lamps(E)) / np.pi if E else np.zeros(len(R.C))
    out = {str(t): float(np.average(B[R.tag == t], weights=R.A[R.tag == t])) for t in np.unique(R.tag.astype(str))}
    out.update({e["id"]: float(v * e["lumens"] / np.pi / (e["size"][0] * e["size"][1])) for e, v in zip(E, w) if e["kind"] in ("screen", "window", "panel")}); return out


def joint(J, shots, when=None, k=6, move=False):
    """Best (shot, light) pairs. Each shot gets its best switch setting (move: also its best place for a lamp they own); pairs are ranked by
    sqrt(frame score * light score) when the shots carry a frame "score", else by light alone."""
    lab, out = prepare(J), []
    for sh in shots:
        q = Search(lab, sh, when); b = q.switches(); b = b if b.total >= q.now.total + _advise.GAIN else q.now; f = sh.get("score"); out.append([f, q, b])
    rank = lambda r: (r[0] * r[2].total) ** .5 if r[0] is not None else r[2].total
    out.sort(key=lambda r: -rank(r)); out = out[:max(k, 1) * (2 if move else 1)]
    if move:
        for r in out:
            m = r[1].move(r[1].now); b = m[pick([s.total for s in m], [s.effort for s in m])] if m else None
            r[2] = b if b and b.total >= r[2].total + _advise.GAIN else r[2]
        out.sort(key=lambda r: -rank(r))
    res = []
    for f, q, b in out[:k]:
        r = report(b); res.append({"shot": {**q.view}, "score": round(rank([f, q, b]), 1), "frame": f, "light": r["score"], "lux": r["lux"], "iso": r["iso"], "why": r["why"], "about": r["about"], "what_to_do": [x[1] for x in recipe(q.now, b)], "preset": b.preset(why=r["why"]), "new_lights": b.new_lights()})
    return res


def apply(J, advice, prefix=None):
    """Copy of J with every step of the ladder as a light preset, named after the shot: "1 Desk talk, night: Move a lamp you own". A step that turns or moves
    the person also becomes a shot of that name, because its light only fits that picture. Nothing that was in J changes: a lamp nobody owns yet (white
    sheet, purchase) lives inside its preset ("add"). Steps of an older advice for the same shot and time of day are replaced."""
    J = copy.deepcopy(J); head = f"{prefix or advice['shot'] or 'Light'}, {advice['when']}: "; P = J.setdefault("light_presets", {}); old = {n for n, p in P.items() if n.startswith(head) and p.get("by") == "light"}
    for n in old:
        del P[n]
    J["shots"] = [s for s in J.get("shots", []) if not (s.get("by") == "light" and s.get("preset") in old)]
    for r in advice["ladder"]:
        P[head + r["title"]] = {**copy.deepcopy(r["preset"]), "what_to_do": r["what_to_do"]}
        if "view" in r:
            J["shots"].append({**{k: v for k, v in r["view"].items() if k not in ("score", "why", "fix", "terms", "steady", "how", "note")}, "name": head + r["title"], "preset": head + r["title"], "by": "light"})
    bad = spec.validate(J); assert not bad, bad
    return J
