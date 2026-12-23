"""Which light has to be baked for which shot. Plain Python: no Blender, no numpy.

Light adds up: a room lit by the tube and the desk lamp is the room lit by the tube plus the room lit by the lamp. So every lamp is baked once, at 1000 lumens of
white light, and a light set-up is a list of (layer, colour) that the browser adds together. Only what changes the shadows needs a layer of its own:
  - a lamp that stands somewhere else in a set-up: one more layer for that lamp,
  - a shot for which furniture moves or goes away: one layer with all its lamps, baked in the room as it is for that shot.
"""
import copy, hashlib, json, math
from roomtwin import spec

BAKE = 3                                        # raise it when bake.py computes light differently: the old layers are then made again
REF_LM, REF_NITS = 1000., 100.
SEATS = ("office_chair", "chair", "stool")
CHANGES = ("lumens", "cct", "on", "name", "owned", "note", "desc", "sigma", "sigma_lumens", "evidence", "source", "movable", "stands_on", "covered", "height_range", "cct_range", "beam", "sessions", "tidy", "tags")      # says nothing about the shadows


def key(*what):
    return hashlib.sha1(json.dumps(what, sort_keys=True).encode()).hexdigest()[:10]


def rnd(v):
    return [rnd(x) for x in v] if isinstance(v, (list, tuple)) else round(float(v), 4)


def shape(lamp):
    """The lamp without its brightness: what decides where its light falls."""
    q = {k: v for k, v in lamp.items() if k not in CHANGES}; q["pos"] = rnd(q["pos"]); q["yaw_deg"] = round(float(q.get("yaw_deg", 0)), 2); q["tilt_deg"] = round(float(q.get("tilt_deg", 0)), 1); return q


def body(lamp):
    """The lamp's visible body, wherever it stands: a ring that is tilted or raised is another model."""
    q = shape(lamp); [q.pop(k) for k in ("pos", "yaw_deg")]; return key(q, lamp["pos"] if "points" in lamp or lamp["kind"] in ("window", "fairy") else round(lamp["pos"][1], 3) if lamp.get("stand") else 0)


def carried(J, root):
    """Everything that stands on `root`, and on that, and so on."""
    out, todo = [], [root]
    while todo:
        k = todo.pop(); kids = [o["id"] for o in J.get("objects", []) + J.get("lights", []) if spec.support(o) == k]; out += kids; todo += kids
    return out


def moves(J, shot):
    """{object id: {"pos", "yaw_deg"} | {"absent": True}} for everything that is not at home in this shot: its "dress", its "moves", the chair somebody sits on, and what stands on those."""
    by = {o["id"]: o for o in J["objects"] + J.get("lights", [])}; want = {}
    for d in shot.get("dress") or []:
        want[d["id"]] = {"absent": True} if d["do"] == "take_away" else {"pos": d.get("pos", by.get(d["id"], {}).get("pos")), "yaw_deg": d.get("yaw_deg", by.get(d["id"], {}).get("yaw_deg", 0))}
    want.update(shot.get("moves") or {}); s = shot.get("subject")
    if s and s.get("pose", "standing") != "standing" and s.get("seat_h", .47) > .36 and not s.get("hidden") and not any(k in by and "kind" in by[k] and is_seat(by[k]) or k == s.get("seat") for k in want):
        chairs = [o for o in J["objects"] if is_seat(o)]; c = by.get(s.get("seat")) or next(iter(chairs), None)
        if c and (c in chairs) and math.dist(c["pos"][::2], s["pos"][::2]) > .03: want[c["id"]] = {"pos": [s["pos"][0], c["pos"][1], s["pos"][2]], "yaw_deg": s.get("yaw_deg", 0)}
    out = {}
    for k, m in want.items():
        if k not in by: continue
        o = by[k]; m = {"absent": True} if m.get("absent") else {"pos": rnd(m.get("pos", o["pos"])), "yaw_deg": round(float(m.get("yaw_deg", o.get("yaw_deg", 0))), 2)}
        if not m.get("absent") and math.dist(m["pos"], o["pos"]) < .005 and abs(math.remainder(m["yaw_deg"] - o.get("yaw_deg", 0), 360)) < .5: continue
        out[k] = m
        for c in carried(J, k):
            if c in want or c not in by: continue
            if m.get("absent"): out[c] = m; continue
            a = m["yaw_deg"] - o.get("yaw_deg", 0); x, z = spec.yaw_xz(a, by[c]["pos"][0] - o["pos"][0], by[c]["pos"][2] - o["pos"][2]); out[c] = {"pos": rnd([m["pos"][0] + x, by[c]["pos"][1] + m["pos"][1] - o["pos"][1], m["pos"][2] + z]), "yaw_deg": round(by[c].get("yaw_deg", 0) + a, 2)}
    return out


def screens(K):
    return {o["id"]: spec.screen_in(o) for o in K["objects"] if o["kind"] in ("monitor", "laptop") and spec.screen_in(o) > 0}


def start(J):
    P = J.get("light_presets") or {}; return J["start_preset"] if J.get("start_preset") in P else next(iter(P), None)


def state(J, preset, gone=None):
    """One light set-up in one arrangement of the furniture -> (what the browser needs, {layer key: what to bake})."""
    gone = gone or {}; J0 = J if not gone else {**J, "lights": [{**l, **{k: v for k, v in gone.get(l["id"], {}).items() if k != "absent"}} for l in J["lights"] if not gone.get(l["id"], {}).get("absent")]}      # a desk lamp goes where its desk goes
    K = spec.with_preset(J0, preset); P = (J.get("light_presets") or {}).get(preset, {}); L, use, lamps = {}, [], []
    for l in K["lights"]:
        lit = l["on"] and l["lumens"] > 0; stowed = not lit and l["kind"] in ("ring", "panel") and l.get("movable", True)      # an unused light on a stand is put away: compose counts on it
        lamps.append({"id": l["id"], "name": l.get("name", l["id"]), "kind": l["kind"], "body": body(l), "on": bool(lit), "stowed": stowed, "pos": rnd(l["pos"]), "yaw_deg": round(float(l.get("yaw_deg", 0)), 2), "tilt_deg": l.get("tilt_deg", 90 if l["kind"] == "lamp" else 0), "size": rnd(spec.size_of(l) if "size" in l else spec.LIGHT_SIZE.get(l["kind"], (.3, .3, .3))), "length": l.get("length", 1.2), "to_wall": l.get("to_wall", .28), "style": l.get("style"), "lumens": round(float(l["lumens"]), 1) if lit else 0, "cct": l.get("cct", 5000), "owned": l.get("owned", True), "movable": l.get("movable", l["kind"] in ("ring", "lamp", "panel"))})
        if lit and not gone:
            k = key("lamp", shape(l)); L[k] = {"lamp": {**shape(l), "lumens": REF_LM, "on": True}}; use.append({"layer": k, "lm": l["lumens"] / REF_LM, "cct": l.get("cct", 5000), "id": l["id"]})
    S = screens(K)
    if gone:
        what = {"moves": gone, "lamps": [{**shape(l), "lumens": l["lumens"], "cct": l.get("cct", 5000), "on": True} for l in K["lights"] if l["on"] and l["lumens"] > 0], "screens": S}; k = key("all", what); L[k] = what; use = [{"layer": k, "lm": 1, "cct": 0, "id": None}]
    else:
        for i, n in S.items(): k = key("screen", i); L[k] = {"screens": {i: REF_NITS}}; use.append({"layer": k, "lm": n / REF_NITS, "cct": 0, "id": i})
    return {"preset": preset, "wb": P.get("wb"), "exposure": P.get("exposure"), "layers": use, "lamps": lamps, "screens": S, "moves": gone}, L


def is_seat(o):
    """Something one can sit on and carry around, also when it is a scanned object that only its name or its seat height gives away."""
    return o["kind"] in SEATS or "chair" in o["id"] or "seat" in o.get("tags", []) or o["kind"] == "mesh" and "seat_h" in o


def plan(J, shots):
    """-> (states {name: state}, layers {key: job}, [name of the state each shot uses], bodies {key: lamp}). States "preset:<name>" show the room at home; dressed shots get their own.
    A set-up made for dressed shots only (the director writes one per shot) is not baked for the untouched room, where nobody would ask for it."""
    S, L, of = {}, {}, []; own = [(s.get("preset"), bool(moves(J, s))) for s in shots]; only = {p for p, m in own if m} - {p for p, m in own if not m} - {start(J)}; hand = lambda p: (J["light_presets"][p] or {}).get("by") != "direct" if p else True
    for p in [p for p in J.get("light_presets") or {} if hand(p) or p not in only] or [None]:
        S[f"preset:{p}"], q = state(J, p); L.update(q)
    for s in shots:
        p = s.get("preset") if s.get("preset") in (J.get("light_presets") or {}) else start(J); m = moves(J, s); n = f"preset:{p}"
        if m:
            n += ":" + key(m)
            if n not in S: S[n], q = state(J, p, m); L.update(q)
        of.append(n)
    B = {}
    for p in list(J.get("light_presets") or {}) or [None]:
        for l in spec.with_preset(J, p)["lights"]: B.setdefault(body(l), {**shape(l), "lumens": l["lumens"], "cct": l.get("cct", 5000)})
    return S, L, of, B


def person_key(s):
    """Which model of the person: pose, how high they sit, how tall they are."""
    pose = s.get("pose", "standing"); return f"{pose}_{0 if pose == 'standing' else round(float(s.get('seat_h', .47)), 2)}_{round(float(s.get('height', 1.75)), 2)}"


def persons(J, shots):
    """{key: {"pose", "seat_h", "height"}} of everybody who appears in a shot, plus one standing and one talking on the usual seat for looking around freely."""
    base = J.get("subject") or {}; h, sh = base.get("height", 1.75), base.get("seat_h", .47); out = {}
    for s in [q["subject"] for q in shots if q.get("subject")] + [{"pose": "standing", "height": h}, {"pose": "talking", "height": h, "seat_h": sh}]:
        q = {"pose": s.get("pose", "standing"), "seat_h": round(float(s.get("seat_h", .47)), 2), "height": s.get("height", h)}; out[person_key(q)] = q
    return out
