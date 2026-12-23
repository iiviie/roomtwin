"""The open scene, read back as room.json: what the scorers have to know when somebody moves the camera, a lamp or a chair by hand.

  room(sc)    the room at rest: everything where it stands when no shot has moved or carried it out. Changes only when somebody moves furniture, deletes it or tidies up
  view(sc)    the camera, the person and what the present shot has moved, as a shot of room.json. Its light set-up is called NOW
  light(sc)   the lamps and screens as they are this moment, as a light set-up
  key(sc)     a cheap fingerprint of all of it (under a millisecond): did anything change since last time?"""
import copy, json, math
from mathutils import Euler, Matrix, Vector
from . import phone, scene as S
from .. import spec

NOW = "now"


def base(o, rest):
    """(location, rotation) in its own numbers; rest: before the shot moved it."""
    h = o.get("rt_home") if rest else None; return (Vector(h[:3]), h[3:]) if h else (o.location.copy(), list(o.rotation_euler))


def world(o, rest=True, own=None):
    """Where it stands (at rest, or as shown), for an object that Blender may not have updated yet. own: other numbers for the thing itself."""
    p, r = own or base(o, rest); M = Matrix.LocRotScale(p, Euler(r), None); return world(o.parent, rest) @ o.matrix_parent_inverse @ M if o.parent else M


def things(sc): return [o for o in sc.objects if o.get("rt_role") in ("object", "fixture") and "rt_id" in o]


def depth(o): return 0 if not o.parent else 1 + depth(o.parent)


def room(sc):
    """room.json without shots and light set-ups."""
    J = json.loads(sc["rt_json"]); have = {o["rt_id"]: o for o in things(sc)}; J["objects"] = [o for o in J["objects"] if o["id"] in have]; J["lights"] = [o for o in J["lights"] if o["id"] in have]
    if sc.get("rt_tidy"): J = spec.for_session(J, None, tidy=True)
    if S.person(): J["subject"] = {**(J.get("subject") or {"pos": [0, 0, 0]}), "height": round(S.person().data["rt_height"], 3)}
    known = {o["id"] for o in J["objects"] + J["lights"]}
    for o in sorted(have.values(), key=depth):
        s = o.get("rt_set"); (p, r) = base(o, True)
        if o["rt_id"] not in known or s is None or (p - Vector(s[:3])).length < .001 and abs(math.remainder(r[2] - s[5], math.tau)) < .002: continue
        a, b = world(o, True, (Vector(s[:3]), s[3:])), world(o); d = S.p_y(b.translation - a.translation); q = next(q for q in J["objects"] + J["lights"] if q["id"] == o["rt_id"]); at = q.get("pos") or q["points"][0]
        if "pos" in q: spec.shift(J, q["id"], [round(x + y, 4) for x, y in zip(at, d)], round(q.get("yaw_deg", 0.) + math.degrees(math.remainder(b.to_euler().z - a.to_euler().z, math.tau)), 2))
    return J


def light(sc):
    P = copy.deepcopy(json.loads(sc.get("rt_presets", "{}")).get(sc.get("rt_preset")) or {"lights": {}}); L = P.setdefault("lights", {}); more = {a["id"]: a for a in P.get("add", [])}
    for o in S.fixtures(sc).values():
        i = o["rt_id"]; hand = {"on": bool(o["rt_on"]), "lumens": round(o["rt_lumens"], 1), "cct": round(o["rt_cct"])}
        if i in more: more[i].update(hand); continue
        if S.gone(o) or L.get(i, {}).get("hide"): L[i] = {"hide": True}; continue
        if o.hide_render and i not in {q["id"] for q in json.loads(sc["rt_lights"])}: continue      # belongs to another light set-up
        q = L[i] = {**{k: v for k, v in L.get(i, {}).items() if k != "hide"}, **hand}
        if "rt_home" in o: M = world(o, False); q["pos"] = S.p_y(M.translation); q["yaw_deg"] = round(math.degrees(M.to_euler().z), 1)
    v = sc.view_settings; P["wb"] = round(v.white_balance_temperature); P.pop("exposure", None); return P


def under(sc, p):
    """The chair somebody sits on, where they sit now."""
    if p.data.get("rt_pose") == "standing": return None
    at = S.world(p).translation; L = [o for o in sc.objects if o.get("rt_seat") and not o.hide_render and (world(o, False).translation - at).to_2d().length < .35]; return L[0] if L else None


def view(sc):
    """None when the camera is no phone (one of the measured photos)."""
    cam = sc.camera
    if not cam or cam.type != "CAMERA" or "rt_lens" not in cam.data: return None
    M = world(cam, False); f = M.to_3x3() @ Vector((0, 0, -1)); r = M.to_3x3() @ Vector((1, 0, 0)); L = phone.LENSES.get(cam.data["rt_lens"]); shot = json.loads(cam.get("rt_shot", "{}")); mm = cam.data.lens
    q = {"pos": S.p_y(M.translation), "look_at": S.p_y(M.translation + 2 * f), "roll_deg": round(math.degrees(math.asin(max(-1, min(1, r.z)))), 2), "lens": cam.data["rt_lens"] if L and abs(mm - L["mm"]) < .1 and cam.data["rt_lens"] != "front" else round(mm, 2), "aspect": cam.data.get("rt_aspect", "16:9"), "preset": NOW}
    p = S.person(); chair = None
    if p and not p.hide_render:
        W = S.world(p); q["subject"] = {"pos": S.p_y(W.translation), "yaw_deg": round(math.degrees(W.to_euler().z), 2), "pose": p.data["rt_pose"], "height": round(p.data["rt_height"], 3), "seat_h": round(p.data["rt_seat_h"], 3)}; chair = under(sc, p)
        if chair: q["subject"]["seat"] = chair["rt_id"]
        if shot.get("look"): q["look"] = shot["look"]
    elif shot.get("hero"): q["hero"] = shot["hero"]; q["subject"] = None
    else: q["subject"] = None
    why = {d["id"]: d["why"] for d in shot.get("dress") or [] if d.get("why")}; dress, moves = [], {}
    for o in things(sc):
        if o["rt_role"] == "fixture": continue
        seat = o.get("rt_seat"); i = o["rt_id"]; say = {"why": why[i]} if i in why else {}
        if o.get("rt_gone"):
            if seat: moves[i] = {"absent": True}
            else: dress.append({"id": i, "do": "take_away", **say})
        elif "rt_home" in o:
            W = world(o, False); at = {"pos": S.p_y(W.translation), "yaw_deg": round(math.degrees(W.to_euler().z), 1)}
            if seat: moves[i] = at
            else: dress.append({"id": i, "do": "move", **at, **say})
    return {**q, "dress": dress, "moves": moves}


def room_key(sc):
    """The same for the room at rest alone."""
    return hash(tuple([sc.get("rt_tidy")] + [v for o in sc.objects if "rt_set" in o for h in [o.get("rt_home")] for v in ((o.name, *h[:3], h[5]) if h else (o.name, *o.location, o.rotation_euler.z))]))


def key(sc):      # -> (places, lamps)
    c, p = sc.camera, S.person(); out = [sc.get("rt_tidy")]; L = [o for o in sc.objects if "rt_id" in o]
    if c: out += [c.name, *c.location, *c.rotation_euler, c.data.lens, c.data.get("rt_aspect")]
    if p: out += [*p.location, p.rotation_euler.z, p.data.name, p.hide_render]
    where = lambda role: [v for o in L if o.get("rt_role") == role for v in (*o.location, o.rotation_euler.z, o.hide_render, o.get("rt_on"), o.get("rt_lumens"), o.get("rt_cct"))]; return hash(tuple(out + where("object"))), hash(tuple([sc.get("rt_preset")] + where("fixture")))
