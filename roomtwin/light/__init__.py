"""Light for a person in a known room: how good is it, and what is the smallest change that makes it good? docs/light.md

    advise(J, view, when=None)          the ladder of recommendations
    score_light(J, view, preset)        one set-up: total, terms, why, fix
    luminance(J, views, preset)         face and background brightness for many views, fast
    surfaces(J, preset)                 brightness of every object, wall, floor and ceiling
    joint(J, shots)                     best (shot, light) pairs
    apply(J, advice)                    room.json with the recommended set-ups in it
    lumens_from_sheet(...)              measure a lamp with a photo of a white sheet
J is a loaded room.json, view a dict as in docs/design.md: {pos, look_at | yaw / pitch, lens, aspect, subject, preset}.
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
    """The room solved for light (about a second), kept until walls or furniture change. Moving a lamp costs milliseconds."""
    R = [J["room"], J.get("objects")]; L = _kept(_labs, [R, J.get("lights")], lambda: Lab(copy.deepcopy(J), _kept(_rooms, R, lambda: Room.from_spec(J))))
    L.J["light_presets"], L.J["subject"], L.J["start_preset"], L.J["phone"] = J.get("light_presets", {}), J.get("subject"), J.get("start_preset"), J.get("phone", {}); return L


def score_light(J, view, preset=None, style="natural"):
    """preset: a name, a dict, or None for the one the view (or the file) uses now. "why" explains the score, "fix" says which switch helps."""
    lab = prepare(J); q = Search(lab, {**view, "preset": preset} if preset is not None else view, style=style); r = report(q.now); return {"total": r["score"], **{k: r[k] for k in ("terms", "why", "lux", "iso", "facts")}, "fix": _advise.fixes(q)}


def advise(J, view, when=None, style="natural", buy=True):
    """when: "day", "night" or None (whatever the preset in use now implies)."""
    return _advise.advise(prepare(J), view, when, style, buy)


def _views(J, views, preset):
    lab = prepare(J); E = {}
    for v in views:
        v = full_view(J, v); p = preset if preset is not None else lab.current(v)[0]; k = json.dumps(p, sort_keys=True, default=str)
        if k not in E:
            e, w = lab.applied(p); E[k] = (lab.lamps(e), w)
        L, w = E[k]; yield v, w, stack(L, lab.head(v["subject"]), Camera.from_view(v, J.get("phone")), skin=v["subject"].get("skin", .25)) if L else None


def luminance(J, views, preset=None):
    """For each view: face_nits, back_nits (cd/m2 of the skin, and of what is seen around the person), lux, iso, bg_ev (stops, > 0: background brighter
    than the face), clip (share of the picture burnt out), light (0..100). About 3 ms per view with one seat, 10 ms when every view has another seat."""
    out = []
    for v, w, S in _views(J, views, preset):
        if S is None:
            out.append(dict(face_nits=0., back_nits=0., lux=0., iso=float("inf"), bg_ev=0., clip=0., light=0.)); continue
        t, _, m = score(w, S); out.append({**{k: float(m[k][0]) for k in ("face_nits", "back_nits", "lux", "iso", "bg_ev", "clip")}, "light": float(t[0])})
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
        r = report(b); res.append({"shot": {**q.view}, "score": round(rank([f, q, b]), 1), "frame": f, "light": r["score"], "lux": r["lux"], "iso": r["iso"], "why": r["why"], "what_to_do": recipe(q.now, b), "preset": b.preset(why=r["why"]), "new_lights": b.new_lights()})
    return res


def apply(J, advice, prefix="Light"):
    """Copy of J with every step of the ladder as a light preset ("Light 1: Switches only"), and the sheet or lamp a step needs in "lights" (off, not owned)."""
    J = copy.deepcopy(J); have = {o["id"] for o in J.get("lights", [])}; P = J.setdefault("light_presets", {})
    for i, r in enumerate(advice["ladder"]):
        ren = {}
        for o in r["new_lights"]:
            n = o["id"]
            while n in have:
                n += "_"
            have.add(n); ren[o["id"]] = n; J.setdefault("lights", []).append({**o, "id": n})
        p = copy.deepcopy(r["preset"]); p["lights"] = {ren.get(a, a): b for a, b in p["lights"].items()}; P[f"{prefix} {i + 1} ({advice['when']}): {r['title']}"] = p
    bad = spec.validate(J); assert not bad, bad
    return J
