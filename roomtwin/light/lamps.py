"""From room.json to lamps the engine can evaluate: the lights by kind, screens that shine, and what a light preset does to them."""
import json, math
import numpy as np
from .. import spec
from .engine import UP, Head, Light, Room, disk, line, rect, ring
from .score import Camera, sees_face
from .things import Thing

# How wrong the lumens in room.json can be when nobody measured them: the true value lies between lumens / f and lumens * f
# in 9 cases out of 10. My judgement: LED labels are fairly honest, ring lights are not, daylight changes with the weather.
UNSURE = {"tube": 1.6, "ring": 2., "lamp": 1.6, "pendant": 1.6, "panel": 1.6, "window": 4., "fairy": 2., "screen": 1.6}
WHITE_NITS = 250.                                                   # a monitor showing an empty white page, unless room.json says "white_nits"
SCREENS = ("monitor", "laptop")
MOVABLE = ("ring", "lamp", "panel")
FOOT = .33                                                          # how far the feet of a floor stand reach
DAYLIGHT = 4000.                                                     # lumens per m2 of glass when room.json has a window but nobody gave its light: a grey day
GEO = ("pos", "yaw_deg", "tilt_deg", "size", "length", "points")    # what a preset may change about a lamp's place


def spread(o):
    """The factor f above for one light: from sigma_lumens when it is known (one sigma), else from its kind."""
    return float((1 + o["sigma_lumens"] / max(o["lumens"], 1)) ** 1.645) if o.get("sigma_lumens") else o.get("unsure", UNSURE.get(o["kind"], 1.6))


def direction(yaw_deg, tilt_deg):
    """Beam direction. tilt_deg = how far below the horizon it points: ring, panel, window 0, desk lamp 90 (straight down) unless given."""
    y, t = math.radians(yaw_deg), math.radians(tilt_deg); return np.array([math.sin(y) * math.cos(t), -math.sin(t), math.cos(y) * math.cos(t)])


def tilt_of(o):
    return o.get("tilt_deg", 90. if o["kind"] == "lamp" else 0.)


def lamp_head(o):
    """Where the light of a table lamp comes from, by style, as in roomtwin/blend/lamps.py: a head that reaches forward ("disc", "arm"), or the middle."""
    w, h, d = _size(o); st = o.get("style", "disc"); up, fwd = {"mushroom": (.87 * h, 0), "shade": (.77 * h, 0)}.get(st, (h - .05, d * .32))
    x, z = spec.yaw_xz(o.get("yaw_deg", 0.), 0, fwd); return np.array([o["pos"][0] + x, o["pos"][1] + up, o["pos"][2] + z])


def centre(o):
    """Where the light of a lamp comes from: the middle of the ring, the head of the desk lamp, else pos."""
    return lamp_head(o) if o["kind"] == "lamp" else np.array(o["pos"], float) + [0, _size(o)[1] if o["kind"] == "ring" else 0, 0]


def tabletop(o):
    """Does this ring light or panel stand on furniture (so it cannot stand on the floor, and its height is what it is)?"""
    return o["kind"] in ("ring", "panel") and bool(spec.support(o) or o["kind"] == "ring" and (_size(o)[1] < .8 or o["pos"][1] > .3))


def body(o):
    """Points on a ring light or panel with its whole stand, lit or not: glowing face, pole, feet. To ask whether it is in the picture."""
    p, L = np.array(o["pos"], float), _size(o)[0]; c = centre(o); foot = p[1] if o["kind"] == "ring" else o.get("base_y", 0.)
    pole = np.c_[np.full(25, p[0]), np.linspace(foot + .05, c[1] + .16, 25), np.full(25, p[2])]
    ax = direction(o.get("yaw_deg", 0.), tilt_of(o)); face = np.vstack([ring(c, ax, L / 2 + .02, 32), ring(c, ax, L / 2 - .03, 16)]) if o["kind"] == "ring" or o.get("round") else rect(c, ax, 1.25 * L, 1.25 * _size(o)[1], 5)      # 5 cell centres of 1.25 L reach the edge
    if o.get("stand") is False:                                      # a sheet that hangs
        return face
    return np.vstack([pole, face, ring(np.array([p[0], foot + .05, p[2]]), UP, min(FOOT, .4 * (c[1] - foot)), 8)])


def turns(o):
    """Can its light be aimed? A cloth shade or a mushroom lamp cannot."""
    return o["kind"] in ("ring", "panel") or o["kind"] == "lamp" and o.get("style", "disc") in ("disc", "arm")


def _size(o):
    return [float(v) for v in o.get("size", spec.LIGHT_SIZE.get(o["kind"], (.5, .5, .02)))]


def make(o, room=None):
    """Light from an entry of room.json "lights" (or of screens())."""
    k, p, ax = o["kind"], np.array(o["pos"], float), direction(o.get("yaw_deg", 0.), tilt_of(o)); s = _size(o); a = dict(id=o["id"], lm=max(o["lumens"], 1.), cct=o.get("cct", 5000), entry=o)
    if k == "tube":                                                  # on a wall: even over the half space, as fitted on real photos; "beam": "cos" for a flat batten
        L = o.get("length", 1.2); u = np.array(spec.yaw_xz(o.get("yaw_deg", 0.), L / 2, 0)); u = np.array([u[0], 0, u[1]])
        return Light(pos=line(p - u, p + u) + .01 * ax, axis=ax, lobe=o.get("beam", "half"), size=(L * .03) ** .5, area=L * .03, **a)
    if k == "ring":                                                  # size[1] = height of the ring centre
        return Light(pos=ring(p + [0, s[1], 0] + .03 * ax, ax, .44 * s[0]), axis=ax, size=.94 * s[0], area=np.pi * .88 * s[0] * .034, **a)
    if k == "lamp" and o.get("style") == "shade":                    # a cloth shade glows all around
        return Light(pos=lamp_head(o), lobe="iso", size=.8 * s[0], **a)
    if k == "lamp":
        return Light(pos=ring(lamp_head(o), ax, .4 * s[0], 8), axis=ax, size=.88 * s[0], **a)
    if k == "pendant":                                               # paper globe or bare bulb: all around; metal shade: down
        st = o.get("style", "globe"); at = p - [0, s[1] - {"globe": s[0] / 2, "shade": 0}.get(st, .045), 0]
        return Light(pos=ring(at, -UP, .3 * s[0], 8), axis=-UP, size=.8 * s[0], **a) if st == "shade" else Light(pos=at, lobe="iso", size=s[0] if st == "globe" else .07, **a)
    if k == "fairy":                                                 # the wire, and "heaps" of it lying somewhere; every bulb gives the same
        q = np.array(o.get("points") or np.zeros((0, 3)), float).reshape(-1, 3); step = np.linalg.norm(np.diff(q, axis=0), axis=1); wire = step.sum() / o.get("spacing", .09); heaps = o.get("heaps", []); n = wire + sum(h.get("bulbs", 45) for h in heaps)
        run = np.r_[0, np.cumsum(step)]; m = int(np.ceil(24 * wire / n)) if wire else 0; at = (np.arange(m) + .5) / max(m, 1) * run[-1]; P = [np.stack([np.interp(at, run, q[:, i]) for i in range(3)], 1)] if m else []
        for h in heaps:
            w, _, d = h.get("size", (.5, .06, .4)); j = max(1, round(24 * h.get("bulbs", 45) / n)); t = np.arange(j) * 2.4; P.append(np.array(h["pos"]) + np.stack([w * .3 * np.cos(t), 0 * t, d * .3 * np.sin(t)], 1))
        P = np.concatenate(P) if P else p[None]; return Light(pos=P + [0, .03, 0], lobe="iso", size=float(np.linalg.norm(np.ptp(P, 0))) or .1, area=max(n, 1) * np.pi * .005 ** 2, **a)
    if k == "screen":
        return Light(pos=rect(p, ax, s[0], s[1]), axis=ax, size=(s[0] * s[1]) ** .5, area=s[0] * s[1], body=o["body"], surface=True, **a)
    if k == "window" and room is not None:                          # room.json may put the pane inside the wall: light starts 2 cm inside the room
        w = min(room.walls, key=lambda w: abs((p[0] - w["A"][0]) * w["n"][0] + (p[2] - w["A"][1]) * w["n"][1]) + (0 if w["n"] @ ax[[0, 2]] > .7 else 9))
        p = p + max(0, .02 - ((p[0] - w["A"][0]) * w["n"][0] + (p[2] - w["A"][1]) * w["n"][1])) * np.array([w["n"][0], 0, w["n"][1]])
    if min(s[:2]) >= .3 * max(s[:2]) and o.get("round"):
        return Light(pos=disk(p, ax, s[0] / 2), axis=ax, size=s[0], **a)
    return Light(pos=rect(p, ax, s[0], s[1], 8 if k == "window" else 6), axis=ax, size=(s[0] * s[1]) ** .5, area=s[0] * s[1], surface=k == "window", **a)


def screens(J):
    """Monitors and laptops as lights. lumens = an empty white page at full brightness; "now" = the share of that it gives today."""
    out = []
    for o in J.get("objects", []):
        if o["kind"] not in SCREENS or o.get("open_deg", 105) == 0:
            continue
        w, h, d = spec.size_of(o); nits = spec.screen_in(o); white = float(o.get("white_nits", max(WHITE_NITS, nits)))
        if o["kind"] == "monitor":
            ph, lean = o.get("panel_h", w * 9 / 16), o.get("lean_deg", 0.); size, at, tilt = [w - .014, ph - .018], (0, h - ph / 2, .026 - ph / 2 * math.sin(math.radians(lean))), -lean
        else:
            lean = o.get("open_deg", 105) - 90; c, s = math.cos(math.radians(lean)), math.sin(math.radians(lean)); size, at, tilt = [w - .01, d - .015], (0, .01 + d / 2 * c, -d / 2 - d / 2 * s), -lean
        yaw = o.get("yaw_deg", 0.); x, z = spec.yaw_xz(yaw, at[0], at[2])
        out.append({"id": o["id"], "name": o.get("name", o["kind"]), "kind": "screen", "pos": [o["pos"][0] + x, o["pos"][1] + at[1], o["pos"][2] + z], "yaw_deg": yaw, "tilt_deg": tilt,
                    "size": size, "lumens": math.pi * white * size[0] * size[1], "cct": o.get("cct", 6500), "now": nits / white, "white_nits": white, "body": o["id"], "owned": True})
    return out


def head_of(subject):
    """Point between the ears at eye height and the way the person faces (deg), from room.json's subject. Proportions of the Blender figure."""
    H = subject.get("height", 1.75) / 1.75; p = subject["pos"]; yaw = subject.get("yaw_deg", 0.)
    y, z = (1.64 * H, .018) if subject.get("pose", "talking") == "standing" else (subject.get("seat_h", .47) + .81 * H, -.06)
    dx, dz = spec.yaw_xz(yaw, 0, z); return np.array([p[0] + dx, p[1] + y, p[2] + dz]), yaw


def facing(yaw_deg):
    return np.array([math.sin(math.radians(yaw_deg)), 0, math.cos(math.radians(yaw_deg))])


def daylight(J):
    """A lamp for every window in the walls that room.json has no light for. It is no entry of J["lights"], so presets carry it in "add"."""
    out = []; have = [np.array(o["pos"]) for o in J.get("lights", []) if o["kind"] == "window"]; ids = {o["id"] for o in J.get("lights", []) + J.get("objects", [])}
    for i, op in enumerate(J["room"].get("openings", [])):
        w, h = op["s1"] - op["s0"], op["y1"] - op["y0"]
        if op["kind"] == "window" and w * h > .1:
            p, yaw = spec.on_wall(J, op["wall"], (op["s0"] + op["s1"]) / 2, (op["y0"] + op["y1"]) / 2, .02); n = "daylight" if "daylight" not in ids else f"daylight_{i}"
            if all(np.linalg.norm(q - p) > .5 + w / 2 for q in have):
                ids.add(n); out.append({"id": n, "name": op.get("name", "Window"), "kind": "window", "pos": [round(v, 3) for v in p], "yaw_deg": round(yaw, 2), "size": [round(w, 3), round(h, 3)], "lumens": round(DAYLIGHT * w * h), "cct": 6500, "owned": True})
    return out


class Lab:
    """One room, ready for questions. Building it takes about a second, every question after that milliseconds."""

    def __init__(self, J, room=None):
        self.J, self.room = J, room or Room.from_spec(J); self.entries = [{**o, "size": _size(o), "yaw_deg": o.get("yaw_deg", 0.), "cct": o.get("cct", 5000)} for o in J.get("lights", []) + daylight(J)] + screens(J)      # defaults go in here, once
        self.by_id = {o["id"]: o for o in self.entries}; self.known = {o["id"] for o in J.get("lights", [])} | {o["id"] for o in J.get("objects", [])}; self._things = {}; self._lamps, self._heads = self.room.__dict__.setdefault("met", ({}, {}))      # what a lamp or a head finds in a room stays true for as long as the room does

    def lamps(self, entries, coarse=1):
        """Lights for entries, each evaluated on the walls once and then kept."""
        out = []
        for o in entries:
            key = json.dumps([o["id"], o["kind"], o["lumens"], coarse] + [o.get(k) for k in GEO]); L = self._lamps.get(key)
            if L is None:
                if len(self._lamps) > 3000:
                    self._lamps.clear()
                L = self._lamps[key] = make(o, self.room); L.key = key
            out.append(L)
        if out:
            self.room.respond(out, coarse)
        return [L.tinted(o.get("cct", 5000)) for L, o in zip(out, entries)]

    def head(self, subject):
        """The person as a light receiver. The last hundred are kept: many shots share a seat."""
        p, yaw = head_of(subject); k = (*np.round(p, 3), round(yaw, 1)); h = self._heads.pop(k, None)
        if h is None:
            near = next((q.near for i, q in self._heads.items() if i[:3] == k[:3]), None); h = Head(p, facing(yaw), self.room, near)
        self._heads[k] = h
        if len(self._heads) > 100:
            self._heads.pop(next(iter(self._heads)))
        return h

    def work(self, s):
        """The desk or table the person sits at, if any: what a picture from the side or from behind is about."""
        x, z = np.array(s["pos"])[[0, 2]] + .55 * facing(s.get("yaw_deg", 0.))[[0, 2]]; near = []
        for o in self.J.get("objects", []):
            if o["kind"] in ("desk", "table"):
                lx, lz = spec.yaw_xz(-o.get("yaw_deg", 0.), x - o["pos"][0], z - o["pos"][2]); w, _, d = spec.size_of(o); near.append((math.hypot(max(abs(lx) - w / 2, 0), max(abs(lz) - d / 2, 0)), o["id"]))
        return min(near)[1] if near and min(near)[0] < .5 else None

    def target(self, view, cam=None):
        """(what is judged, camera): the head when the picture shows a face, else the thing in the picture (things.Thing)."""
        cam = cam or Camera.from_view(view, self.J.get("phone")); s, hero, who = view.get("subject"), view.get("hero"), "nobody"
        if s and not hero:
            h = self.head(s); ok, _, who = sees_face(h, cam)
            if ok:
                return h, cam
            hero = self.work(s) if who in ("side", "away") else None
        key = json.dumps([hero, who, *np.round(np.r_[cam.pos, cam.R.ravel(), cam.tx, cam.ty], 4).tolist()]); t = self._things.pop(key, None) or Thing(self.J, self.room, cam, hero, who, firmly=bool(view.get("hero"))); self._things[key] = t
        if len(self._things) > 30:
            self._things.pop(next(iter(self._things)))
        return t, cam

    # ---- presets

    def preset(self, p):
        """A preset by name, as a dict, or None (every lamp as its own "on" says)."""
        if isinstance(p, str):
            if p not in self.J.get("light_presets", {}):
                raise KeyError(f"no light preset called {p!r}; there are: " + ", ".join(self.J.get("light_presets", {})))
            p = self.J["light_presets"][p]
        return p if p is not None else {"lights": {o["id"]: {"on": spec.lit(o)} for o in self.J.get("lights", [])}}

    def applied(self, preset, everything=False):
        """-> (entries, weights): the lamps as the preset places them and the share of `lumens` each gives.
        A lamp the preset does not name is off (as in Blender); a screen it does not name stays as it is.
        everything: also return lamps that are off (weight 0)."""
        p = self.preset(preset); q, add = p.get("lights", {}), {o["id"]: o for o in p.get("add", [])}; E, w = [], []; obj = {o["id"]: o for o in self.J.get("objects", [])}
        for o in [o for o in self.entries if o["id"] not in add] + [{**o, "size": _size(o)} for o in add.values()]:
            if o["kind"] == "screen":
                e, v = o, spec.screen_in(obj[o["id"]], q.get(o["id"])) / o["white_nits"]
            else:
                e = spec.lamp_in(o, q.get(o["id"], {})); v = e["lumens"] / max(o["lumens"], 1.) * e["on"] if e else 0.
                e = {**e, "lumens": o["lumens"], "on": o.get("on")} if e else {**o, "hidden": True}          # lumens = at full power, the weight says how far it is dimmed
            if v > 0 or everything:
                E.append(e); w.append(v)
        return E, np.array(w, float)

    def current(self, view, when=None):
        """(preset in use now, "day" or "night"). The view's own preset counts, if it fits the time of day that is asked for;
        else the first set-up in the file that does; else the lamps' own "on"."""
        win = [o["id"] for o in self.entries if o["kind"] == "window"]; P = self.J.get("light_presets", {})
        lit = lambda p: any(self.preset(p).get("lights", {}).get(i, {}).get("on") for i in win)
        p = view.get("preset") if view.get("preset") is not None else self.J.get("start_preset")
        when = when or ("day" if win and lit(p) else "night")
        if when == "day" and not win:
            raise ValueError("this room has no window, so there is no 'day' set-up")
        if lit(p) != (when == "day") or (p is None and P):
            p = next((q for q in P.values() if q.get("by") != "light" and lit(q) == (when == "day")), None)
        if isinstance(p, str) and p not in P:
            self.preset(p)                                           # says which presets there are
        p = self.preset(p); L = {k: dict(v) for k, v in p.get("lights", {}).items()}
        for i in win:                                                # nothing in the file fits: lamps as they are, window by the clock
            L[i] = {**L.get(i, {}), "on": when == "day"}
        return {**p, "lights": L}, when
