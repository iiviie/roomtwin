"""What we ask an assistant with eyes (or a person) to read off the photos, and the file they fill in.

Division of labour (docs/research/clean-objects.md): the reader names, counts, describes and points. Nobody guesses metres:
those come from the points and the calibrated cameras (roomtwin/fit). Two rounds:

  inventory   every photo with a grid        -> which objects, of which kind, and a box around each in every photo
  points      a zoomed crop per object+photo -> named corners ("top_front_left"), about 0.7 px accurate instead of 2-7 px
  recheck     only the points that do not fit together

THE ANSWER FILE rooms/<name>/answers.json ("roomtwin.answers/1")

    {"schema": "roomtwin.answers/1", "read_by": "claude session",
     "objects": [
       {"id": "desk", "kind": "desk", "name": "Desk", "on": "floor", "against_wall": true, "movable": false,
        "look": "oak top, black metal legs", "tags": [], "attrs": {"drawers": 0},
        "boxes":  {"IMG_4101": [410, 770, 905, 1180]},                                    # round 1: x0, y0, x1, y1
        "points": {"IMG_4101": {"top_front_left": [452, 803], "top_back_left": [470, 790, "hidden"]}}}],   # round 2
     "lengths": [{"name": "desk width", "metres": 1.5, "points": {"IMG_4101": [[452, 803], [890, 838]], ...}}]}       # optional

  * All coordinates are SHEET UNITS: the numbers printed on the grid. The photo's long side is 1536 of them, x to the right, y down,
    whatever the zoom of the crop, so nobody ever converts anything. `observations()` turns them into full-photo pixels.
  * "hidden" = covered, but its place is certain from straight edges that are visible. Unsure points are left out.
  * on: "floor", "wall", "ceiling" or the id of the object it stands on.
  * "points": {} = looked for, but no corner of it is readable in any photo: the thing is listed, not placed. Without "points" it is still to do.
  * "sure": true = yes, it really stands or measures like that (front to the wall, 4 m wide): what only looks unlikely is then no error.
  * left / right / front: ONE rule for everything, chairs too. Stand in front of the object and look at its front; left is on
    your left. In the object's own axes (roomtwin.spec) that makes left = -x, right = +x, front = +z.

FOR THE FIT: `KINDS[kind].points[name].at` is the point's place as fractions of size [w, h, d]: (-0.5, 1, 0.5) is the top front left corner.
None inside it is an unknown the fit has to solve for (seat height, pedestal width); `at` = None means the text is the only definition.
`observations(answers, views)` gives clean input: {object id: {point: [Obs(photo, session, u, v, sigma)]}}.
"""
from __future__ import annotations
import json
import math
import re
from collections import namedtuple
from dataclasses import dataclass, field

import numpy as np

from .. import spec
from ..geometry import projection_matrix, triangulate_refine

SCHEMA = "roomtwin.answers/1"
SHEET_LONG = 1536                       # sheet units along the long side of every photo
SIGMA = {"seen": 1.5, "hidden": 5.0}    # sheet units, for points read on zoomed crops
SOFT = ("office_chair", "chair", "sofa", "pillow", "blob", "clutter", "plant", "bed", "mattress")      # round corners: read less exactly
OPENINGS = ("door", "window")           # holes in a wall: they become room.openings (a window also becomes a light)
FACING = {"side": "the side you would call its front"}

P = namedtuple("P", "at text")
Obs = namedtuple("Obs", "photo session u v sigma")


@dataclass
class Kind:
    front: str                                     # what counts as the front
    points: dict                                   # name -> P(at, text)
    need: tuple                                    # the ones that matter most
    attrs: dict = field(default_factory=dict)      # name -> meaning; copied into room.json for the builders
    what: str = ""                                 # when to use this kind


def _corners(levels=("top", "bottom"), what="outer corner"):
    y = {"top": 1.0, "bottom": 0.0}
    return {f"{l}_{f}_{s}": P((-.5 if s == "left" else .5, y[l], .5 if f == "front" else -.5), f"{l} {f} {s} {what}")
            for l in levels for f in ("front", "back") for s in ("left", "right")}


def _face(z=.5, what="corner"):
    return {f"{v}_{s}": P((-.5 if s == "left" else .5, 1.0 if v == "top" else 0.0, z), f"{v} {s} {what}, seen from the front")
            for v in ("top", "bottom") for s in ("left", "right")}


def _feet(n, text):
    return {f"foot_{i}": P(None, f"{text} {i} (count them left to right in the photo you start with, then keep the numbers)") for i in range(1, n + 1)}


TOP4 = ("top_front_left", "top_front_right", "top_back_left", "top_back_right")
FRONT4 = ("top_front_left", "top_front_right", "bottom_front_left", "bottom_front_right")
RECT4 = ("top_left", "top_right", "bottom_left", "bottom_right")
BLOB = {"base_center": P((0, 0, 0), "middle of where it touches the floor (or what it stands on)"), "top": P((None, 1, None), "highest point (of something round and flat on top, a mug, a box: the middle of the top)"),
        "left_most": P(None, "outermost point on the left side of the picture"), "right_most": P(None, "outermost point on the right side of the picture")}
BOXY = Kind("the most important face (doors, grille); if all sides are alike, any side, the same one in every photo", _corners(), TOP4 + FRONT4[2:])

KINDS = {
    "wardrobe": Kind("the doors", {**_corners(("top",), "corner at the very top (with a top board or cornice: its outermost upper corner)"),
                                   **{f"bottom_{f}_{s}": P((-.5 if s == "left" else .5, None, .5 if f == "front" else -.5), f"lowest {f} {s} corner of the body (above the plinth, if that is set back)") for f in ("front", "back") for s in ("left", "right")},
                                   **{f"mirror_{v}_{s}": P((None, None, .5), f"{v} {s} corner of the mirror glass, if a door has one") for v in ("top", "bottom") for s in ("left", "right")}},
                     TOP4[:2] + FRONT4[2:], {"doors": "number of doors", "drawers": "number of drawers under the doors", "sliding": "true for sliding doors"}, "tall cupboard for clothes"),
    "cabinet": Kind("the doors or drawers", _corners(), FRONT4, {"doors": "number", "drawers": "number"}, "low cupboard, chest of drawers, bedside table"),
    "shelf": Kind("the open side", _corners(), FRONT4, {"shelves": "number of openings above each other", "books": "true if it holds books"}, "bookshelf, open rack"),
    "desk": Kind("the side you sit at", {**_corners(("top",), "corner of the table top (upper surface)"),
                                         **{f"foot_{f}_{s}": P((None, 0.0, None), f"{f} {s} leg where it meets the floor, outer edge (legs often stand a little inside the top)") for f in ("front", "back") for s in ("left", "right")},
                                         **{f"pedestal_{s}": P((None, 0.0, .5), f"drawer block: its {s} front corner at the floor") for s in ("left", "right")}},
                 TOP4 + ("foot_front_left", "foot_front_right"), {"top": "thickness of the top in metres, if clearly unusual", "pedestal": "{\"side\": \"left\" or \"right\"} if a drawer block stands under one end", "drawers": "number", "back_panel": "0 if you can look under the desk through to the wall, else the height of the board there in metres"}),
    "table": Kind("a long side, the same one in every photo", {**_corners(("top",), "corner of the table top (upper surface)"), **{f"foot_{f}_{s}": P((None, 0.0, None), f"{f} {s} leg at the floor") for f in ("front", "back") for s in ("left", "right")}},
                  TOP4, {"legs": "\"4\", \"X\", \"U\" or \"pedestal\"", "round": "true for a round top"}, "side table, folding table, coffee table"),
    "bed": Kind("the foot end", {**{f"mattress_{f}_{s}": P((-.5 if s == "left" else .5, None, .5 if f == "front" else -.5), f"{f} {s} corner of the lying surface") for f in ("front", "back") for s in ("left", "right")},
                                 **{f"headboard_{s}": P((-.5 if s == "left" else .5, 1.0, -.5), f"top {s} corner of the headboard") for s in ("left", "right")},
                                 **{f"bottom_front_{s}": P((-.5 if s == "left" else .5, 0.0, .5), f"{s} corner of the foot end at the floor") for s in ("left", "right")}},
                ("mattress_front_left", "mattress_front_right", "mattress_back_left", "headboard_left", "headboard_right", "bottom_front_left"), {"pillows": "number"}, "bed with a frame. The head end is the back. "
                "Left is on your left when you stand at the foot end and look at the pillow"),
    "mattress": Kind("the foot end", _corners(), TOP4 + ("bottom_front_left", "bottom_front_right"), {}, "mattress lying on the floor"),
    "sofa": Kind("the side you sit down from", {**_corners(), "seat_front_left": P((None, None, .5), "left end of the seat's front edge"), "seat_front_right": P((None, None, .5), "right end of the seat's front edge")}, FRONT4 + ("seat_front_left",), {"seats": "number"}),
    "office_chair": Kind("the side you sit down from (the backrest is at the back)", {
        "seat_front_left": P(None, "left end of the seat's front edge"), "seat_front_right": P(None, "right end of the seat's front edge"), "seat_center": P((0, None, None), "middle of the seat's upper surface"),
        "back_top_left": P((None, 1.0, None), "upper left corner of the backrest"), "back_top_right": P((None, 1.0, None), "upper right corner of the backrest"),
        "base_center": P((0, 0.0, 0), "the point on the floor straight under the column"), "hub": P((0, None, 0), "where the column enters the star foot"),
        **_feet(5, "castor")}, ("seat_front_left", "seat_front_right", "back_top_left", "back_top_right", "base_center"), {"arms": "true or false"}, "swivel chair on a star foot"),
    "chair": Kind("the side you sit down from (the backrest is at the back)", {
        "seat_front_left": P((-.5, None, .5), "left front corner of the seat"), "seat_front_right": P((.5, None, .5), "right front corner of the seat"),
        "back_top_left": P((-.5, 1.0, None), "upper left corner of the backrest"), "back_top_right": P((.5, 1.0, None), "upper right corner of the backrest"),
        **{f"foot_{f}_{s}": P((None, 0.0, None), f"{f} {s} leg at the floor") for f in ("front", "back") for s in ("left", "right")}},
        ("seat_front_left", "seat_front_right", "back_top_left", "back_top_right", "foot_front_left", "foot_front_right"), {"arms": "true or false"}, "chair on four legs"),
    "stool": Kind("any side", dict(BLOB), ("base_center", "top"), {"round": "true for a round seat"}),
    "monitor": Kind("the screen", {**{f"panel_{v}_{s}": P((-.5 if s == "left" else .5, 1.0 if v == "top" else None, None), f"{v} {s} corner of the panel (outer edge of the frame)") for v in ("top", "bottom") for s in ("left", "right")},
                                   "foot_center": P((0, 0.0, None), "middle of the stand where it touches the desk")},
                    ("panel_top_left", "panel_top_right", "panel_bottom_left", "panel_bottom_right"), {"screen": "\"on\" or \"off\""}, "monitor or TV"),
    "laptop": Kind("the edge towards the person typing", {**{f"base_{f}_{s}": P((-.5 if s == "left" else .5, 0.0, .5 if f == "front" else -.5), f"{f} {s} corner of the keyboard half (back = the hinge)") for f in ("front", "back") for s in ("left", "right")},
                                                          "lid_top_left": P((-.5, 1.0, None), "upper left corner of the open lid"), "lid_top_right": P((.5, 1.0, None), "upper right corner of the open lid")},
                   ("base_front_left", "base_front_right", "base_back_left", "base_back_right"), {"open": "true or false", "model": "e.g. macbook_pro_14_2021 if you are sure: then its size is known"}),
    "plant": Kind("any side", {**BLOB, "pot_left": P(None, "left end of the pot's upper rim in the picture"), "pot_right": P(None, "right end of the pot's upper rim in the picture")}, ("base_center", "top", "left_most", "right_most")),
    "suitcase": Kind("a long side, the same one in every photo", _corners(), TOP4 + ("bottom_front_left",), {"lying": "true if it lies flat"}),
    "curtain": Kind("the side towards the room", _face(0, "corner of the cloth"), RECT4, {"rod": "true if a rod is visible"}, "one curtain panel; two panels are two objects"),
    "frame": Kind("the picture side", _face(0, "outer corner"), RECT4, {"mirror": "true for a mirror"}, "picture, poster, mirror on a wall"),
    "note_grid": Kind("the written side", _face(0, "corner of the whole group"), RECT4, {"rows": "number", "cols": "number"}, "sticky notes, photo wall"),
    "rug": Kind("a long side, the same one in every photo", {f"{f}_{s}": P((-.5 if s == "left" else .5, 1.0, .5 if f == "front" else -.5), f"{f} {s} corner") for f in ("front", "back") for s in ("left", "right")}, ("front_left", "front_right", "back_left", "back_right")),
    "fan": Kind("any side", {"canopy": P((0, 0.0, 0), "where it hangs from the ceiling"), "hub": P((0, -1.0, 0), "bottom of the motor"), **{f"blade_{i}": P(None, f"tip of blade {i} (keep the numbers between photos)") for i in (1, 2, 3, 4, 5)}}, ("canopy", "hub", "blade_1", "blade_2", "blade_3"), {"blades": "number"}, "ceiling fan"),
    "beam": Kind("the side towards the room", {"edge_left": P(None, "left end of its lower front edge"), "edge_right": P(None, "right end of its lower front edge"), "inner_left": P(None, "left end of its lower edge at the wall")}, ("edge_left", "edge_right"), {}, "ceiling beam along a wall"),
    "column": Kind("any side, the same one in every photo", _corners(), FRONT4[2:]),
    "wall_plate": Kind("the side towards the room", _face(0), RECT4, {"type": "switch, socket, thermostat, ..."}, "switches, sockets, small boxes on the wall"),
    "cable": Kind("any side", {f"p{i}": P(None, "points along it in order, start to end; the same number is the same place in every photo") for i in range(1, 13)}, ("p1", "p2", "p3")),
    "string_lights": Kind("any side", {f"p{i}": P(None, "points along the wire in order; the same number is the same place in every photo") for i in range(1, 16)}, ("p1", "p2", "p3"), {"on": "true or false"}),
    "purifier": Kind("the grille or display", _corners(), TOP4 + ("bottom_front_left",)),
    "box": BOXY, "rounded_box": BOXY,
    "clutter": Kind("any side", dict(BLOB), ("base_center", "top"), {"shape": "cylinder, box, book, bottle, ..."}, "small things over 4 cm: bottles, boxes, headphones. At most 12 for one surface"),
    "mug": Kind("any side", dict(BLOB), ("base_center", "top")),
    "pillow": Kind("any side", dict(BLOB), ("base_center",)), "blanket": Kind("any side", dict(BLOB), ("base_center", "top")),
    "blob": Kind("any side", dict(BLOB), ("base_center", "top", "left_most", "right_most"), {}, "soft shapeless things: bean bag, sack, heap of clothes"),
    "mesh": Kind("the side a person faces", dict(BLOB), ("base_center", "top", "left_most", "right_most"), {}, "an irregular single thing worth a model of its own"),
    # lamps
    "tube": Kind("the side towards the room", {"end_left": P(None, "left end of the tube"), "end_right": P(None, "right end of the tube")}, ("end_left", "end_right"), {"on": "true or false"}, "tube light or LED bar on a wall"),
    "ring": Kind("the glowing side", {"ring_center": P(None, "centre of the ring"), "ring_top": P((0, 1.0, None), "highest point of the ring's outer edge"), "ring_bottom": P(None, "lowest point of the ring's outer edge"),
                                      "ring_left": P(None, "left end of the ring, seen from its front"), "ring_right": P(None, "right end of the ring, seen from its front"),
                                      "hub": P(None, "where the tripod legs meet"), **_feet(3, "leg tip")}, ("ring_center", "ring_top", "ring_bottom", "ring_left", "ring_right", "foot_1", "foot_2", "foot_3"), {"on": "true or false"}, "ring light on a stand"),
    "lamp": Kind("the side the light falls on", {"base_center": P(None, "middle of the foot"), "neck_top": P(None, "highest point of the arm"), "head_center": P(None, "middle of the lamp head")}, ("base_center", "head_center"), {"on": "true or false", "warm": "true for yellowish light"}, "desk, table or floor lamp"),
    "pendant": Kind("any side", {"ceiling_point": P((0, 0.0, 0), "where it hangs from the ceiling"), "shade_center": P(None, "middle of the shade"), "shade_bottom": P((0, -1.0, 0), "lowest point")}, ("ceiling_point", "shade_center"), {"on": "true or false"}, "lamp hanging from or fixed to the ceiling"),
    "panel": Kind("the glowing side", _face(0), RECT4, {"on": "true or false"}, "flat LED panel"),
    "fairy": Kind("any side", {f"p{i}": P(None, "points along the wire in order; the same number is the same place in every photo") for i in range(1, 16)}, ("p1", "p2", "p3"), {"on": "true or false"}, "fairy lights"),
    # holes in the wall
    "door": Kind("the side towards the room", _face(0, "corner of the opening (inner edge of the frame) in the wall"), RECT4, {"open": "true or false", "hinge": "\"left\" or \"right\", seen from inside the room", "open_deg": "how far it stands open, 90 = straight into the room"}, "door in a wall, open or closed"),
    "window": Kind("the side towards the room", _face(0, "corner of the opening in the wall (outer edge of the window frame)"), RECT4, {"panes": "number side by side"}, "window or glass door"),
}
assert set(spec.KINDS) | set(spec.LIGHTS) | set(OPENINGS) == set(KINDS), "tasks.KINDS and spec.KINDS must list the same kinds"

# what the frame score must know about (roomtwin.spec, "tags")
TAGS = {"text": "readable writing", "screen_on": "a glowing screen", "face": "a face on a picture", "laundry": "clothes lying around", "unmade_bed": "bed not made", "open_wardrobe": "open wardrobe",
        "plant": "plant", "books": "books", "mirror": "mirror", "frame": "door, window, alcove or picture that frames things"}

# kinds whose front has to be free, and how far (m): nobody puts a wardrobe with its doors to the wall
FRONT_FREE = {"desk": .45, "bed": .15, "wardrobe": .3, "cabinet": .3, "shelf": .3, "sofa": .3, "monitor": .3, "laptop": .25} | dict.fromkeys(
    ("frame", "note_grid", "curtain", "wall_plate", "tube", "panel", "door", "window", "beam"), .15)
# and those whose front corners are only visible from the front
OPAQUE = ("wardrobe", "cabinet", "shelf", "frame", "note_grid", "curtain", "wall_plate", "tube", "panel", "door", "window")

RULES = [
    "Coordinates are the numbers printed on the grid, on every sheet, zoomed or not. Read between the lines: 437, not 440.",
    "Left and right: stand in front of the object and look at its front. Left is on your left. The same corner has the same name in every photo, "
    "also in photos taken from behind or from the side. This is the most common mistake: decide first which face is the front, then name the corners.",
    "Front means what is written for each kind. If all sides look alike, choose one and keep it for every photo.",
    "Rounded corners: give the point where the two straight edges would meet.",
    "A covered corner may be given when straight visible edges leave no doubt; add \"hidden\". Leave out what you would have to guess.",
    "Every object needs its points in at least two photos taken from clearly different places.",
    "A corner you cannot see is left out, not null. If no corner of a thing is readable in any photo, write \"points\": {}: it is then listed as not placed.",
    "Names and descriptions stay general (\"poster\", \"desk\"). Do not write down readable text, names or anything personal from the photos.",
]


# ------------------------------------------------------------------------------------------------ answers -> observations

def unit(view):
    """Full-photo pixels per sheet unit."""
    return max(view.width, view.height) / SHEET_LONG


def observations(answers, views, ids=None):
    """{object id: {point: [Obs]}} in full-photo pixels, only what `check` accepts as readable."""
    out = {}
    for o in answers["objects"]:
        if ids and o["id"] not in ids:
            continue
        pts = out.setdefault(o["id"], {})
        for photo, named in (o.get("points") or {}).items():
            if photo not in views:
                continue
            k = unit(views[photo])
            for name, q in named.items():
                s = SIGMA["hidden" if len(q) > 2 and q[2] == "hidden" else "seen"]
                pts.setdefault(name, []).append(Obs(photo, views[photo].session, q[0] * k, q[1] * k, s * k))
    return out


def triangulated(answers, views, ids=None):
    """{object id: {point: dict(xyz, worst_px, worst_photo, angle_deg, photos, session)}} for points seen in two or more photos.
    Movable objects are done per session (the one with most photos wins). Pixels are sheet units."""
    movable = {o["id"]: o.get("movable", False) for o in answers["objects"]}
    out = {}
    for i, pts in observations(answers, views, ids).items():
        for name, obs in pts.items():
            groups = {}
            for ob in obs:
                groups.setdefault(ob.session if movable[i] else 0, []).append(ob)
            for s, g in sorted(groups.items(), key=lambda q: -len(q[1])):
                if len(g) < 2:
                    continue
                r = _fit_point(g, views)
                if len(g) > 2:                      # which photo is to blame: the one whose removal helps most
                    rest = [_fit_point(g[:k] + g[k + 1:], views)["worst_px"] for k in range(len(g))]
                    r["worst_photo"] = g[int(np.argmin(rest))].photo
                    r["without_it_px"] = float(min(rest))
                r["session"] = s
                out.setdefault(i, {}).setdefault(name, r)
    return out


def _fit_point(obs, views):
    vs = [views[o.photo] for o in obs]
    X, err = triangulate_refine([projection_matrix(v.K, v.R, v.t) for v in vs], [(o.u, o.v) for o in obs])
    err = err / [unit(v) for v in vs]
    rays = np.array([(X - v.C) / np.linalg.norm(X - v.C) for v in vs])
    return dict(xyz=X, worst_px=float(err.max()), worst_photo=obs[int(np.argmax(err))].photo, photos=[o.photo for o in obs],
                angle_deg=float(np.degrees(np.arccos(np.clip((rays @ rays.T).min(), -1, 1)))))


# ------------------------------------------------------------------------------------------------ checks

def _types(answers):
    """Slips in the shape of the file (null, a list where names belong), before anything looks inside. -> errors"""
    err, bad = [], lambda text, o=None, **kw: err.append(dict(object=o, text=text, **kw))
    for n, o in enumerate(answers["objects"], 1):
        if not isinstance(o, dict):
            bad(f"entry {n} of \"objects\" is {json.dumps(o)}: every object is {{\"id\": ..., \"kind\": ..., ...}}"); continue
        i = o.get("id") if isinstance(o.get("id"), str) else f"entry {n}"
        for k, want, say_ in (("tags", list, "a list, [] for none"), ("attrs", dict, "{\"name\": value}, {} for none"), ("boxes", dict, "{\"photo\": [left, top, right, bottom]}"),
                              ("points", dict, "{\"photo\": {\"corner\": [x, y]}}, {} if no corner is readable; leave it out while it is still to do")):
            if k in o and not isinstance(o[k], want):
                bad(f"\"{k}\" is {json.dumps(o[k])[:60]}, it must be {say_}", i)
        for photo, b in o["boxes"].items() if isinstance(o.get("boxes"), dict) else ():
            if not isinstance(b, list):
                bad(f"its box is {json.dumps(b)}: leave the photo out instead, or give [left, top, right, bottom]", i, photo=photo)
        for photo, named in o["points"].items() if isinstance(o.get("points"), dict) else ():
            if not isinstance(named, dict):
                bad(f"its points are {json.dumps(named)[:60]}: name each corner, {{\"top_front_left\": [452, 803]}}, or leave the photo out", i, photo=photo); continue
            for name, q in named.items():
                if not isinstance(q, list):
                    bad(f"{json.dumps(q)}: give [x, y], or leave the point out when it is not visible", i, photo=photo, point=name)
    return err


def check(answers, views, need_points=True, scene=None):
    """-> (errors, warnings), lists of dict(object, photo?, point?, text). Errors must be fixed; warnings are worth a look.
    scene: a room.json with the walls. With it, things that face a wall are found too.

    The geometric part needs no 3D knowledge from the reader: a corner named the same in two photos must be one point in space."""
    err, warn = [], []
    bad = lambda text, o=None, **kw: err.append(dict(object=o, text=text, **kw))
    note = lambda text, o=None, **kw: warn.append(dict(object=o, text=text, **kw))
    if answers.get("schema") != SCHEMA:
        return [dict(object=None, text=f"\"schema\" must be \"{SCHEMA}\"")], []
    if not isinstance(answers.get("objects"), list) or not answers["objects"]:
        return [dict(object=None, text="\"objects\" is empty")], []
    if wrong := _types(answers):
        return wrong, []
    ids = [o.get("id") for o in answers["objects"]]
    for o in answers["objects"]:
        i = o.get("id")
        if not isinstance(i, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,30}", i):
            bad(f"id {i!r}: use a short lower-case word such as \"desk\" or \"chair_2\"", i); continue
        if ids.count(i) > 1:
            bad("this id is used twice", i)
        if o.get("kind") not in KINDS:
            bad(f"unknown kind {o.get('kind')!r}. Allowed: {', '.join(KINDS)}. Nothing fits: \"rounded_box\"", i); continue
        K = KINDS[o["kind"]]
        if o.get("on") not in ("floor", "wall", "ceiling") and o.get("on") not in ids:
            bad(f"\"on\" is {o.get('on')!r}: use floor, wall, ceiling or the id of another object", i)
        if o.get("on") == i:
            bad("it cannot stand on itself", i)
        for t in o.get("tags", []):
            if t not in TAGS:
                bad(f"unknown tag {t!r}. Allowed: {', '.join(TAGS)}", i)
        for a in o.get("attrs", {}):
            if a not in K.attrs:
                note(f"attribute {a!r} is not one of {', '.join(K.attrs) or 'none'} for a {o['kind']}: it is kept but probably unused", i)
        boxes = o.get("boxes") or {}
        if not boxes:
            bad("no box in any photo", i)
        for photo, b in boxes.items():
            if photo not in views:
                bad(f"photo {photo!r} does not exist", i); continue
            w, h = (s / unit(views[photo]) for s in views[photo].size)
            if len(b) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in b) or b[2] - b[0] < 4 or b[3] - b[1] < 4:
                bad(f"box {b}: give [left, top, right, bottom]", i, photo=photo)
            elif b[0] < -20 or b[1] < -20 or b[2] > w + 20 or b[3] > h + 20:
                bad(f"box {b} reaches outside the photo ({w:.0f} x {h:.0f})", i, photo=photo)
        if len(boxes) == 1 and o["kind"] not in ("wall_plate", "clutter", "mug"):
            note("boxed in only one photo. Is it really in no other one?", i)
        for photo, named in (o.get("points") or {}).items():
            if photo not in boxes:
                bad("points given in a photo without a box", i, photo=photo); continue
            if photo not in views or len(boxes[photo]) != 4:
                continue
            x0, y0, x1, y1 = boxes[photo]; mx, my = .3 * (x1 - x0) + 40, .3 * (y1 - y0) + 40
            for name, q in named.items():
                if name not in K.points:
                    bad(f"a {o['kind']} has no point {name!r}. Allowed: {', '.join(K.points)}", i, photo=photo, point=name)
                elif len(q) not in (2, 3) or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in q[:2]) or (len(q) == 3 and q[2] != "hidden"):
                    bad(f"{q}: give [x, y] or [x, y, \"hidden\"]", i, photo=photo, point=name)
                elif not (x0 - mx <= q[0] <= x1 + mx and y0 - my <= q[1] <= y1 + my):
                    bad(f"[{q[0]:.0f}, {q[1]:.0f}] is far outside the object's box {boxes[photo]}. Use the numbers printed on the grid, not picture pixels", i, photo=photo, point=name)
        if need_points and o.get("points") is None:
            bad("no points yet", i)
        if need_points and o.get("points") and any(q["id"] == o.get("on") and q.get("points") == {} for q in answers["objects"]):
            bad(f"it stands on {o['on']!r}, which has no readable corner and gets no place. Put \"on\" to what is under that, or read one corner of {o['on']!r}", i)
    if err or not need_points:
        return err, warn
    for o in answers["objects"]:
        _check_sides(o, views, bad, note)
    T = triangulated(answers, views)
    for o in answers["objects"]:
        i, t = o["id"], T.get(o["id"], {})
        if not o["points"]:
            continue
        off = {n: r for n, r in t.items() if r["worst_px"] > (20 if o["kind"] in SOFT else 12) and r["angle_deg"] > 2}
        if len(off) >= 2 and (m := _swapped(o, answers, views)):
            bad(f"left and right look swapped in {m}: the points fit together when they are exchanged there", i, photo=m)
            continue
        for n, r in off.items():
            maybe = _looks_like(o, n, r["worst_photo"], t, views)
            bad(f"does not fit between the photos: {r['worst_px']:.0f} units off, most likely in {r['worst_photo']}" + (f", where it looks like {maybe}" if maybe else ""),
                i, photo=r["worst_photo"], point=n)
        for text in _unlikely(o, t, views, scene, T, answers):
            (note if o.get("sure") else bad)(text, i)
        if not any(r["angle_deg"] > 5 for r in t.values()):
            if o.get("on") in ("floor", "wall", "ceiling"):
                note(f"no point is seen from two clearly different places: its place comes from the {o['on']} alone", i)
            else:
                note("no point is seen from two clearly different places: its position will be a guess", i)
        missing = [n for n in KINDS[o["kind"]].need if n not in t]
        if missing and o["kind"] not in ("cable", "string_lights", "fairy"):
            note("only in one photo or not at all: " + ", ".join(missing), i)
    return err, warn


# turning order of corners as seen in a picture: (points in order, seen from) ; +1 = clockwise on screen
_TOP = ("{}front_left", "{}front_right", "{}back_right", "{}back_left")


def _area(q):
    q = np.asarray(q, float); x, y = q.T
    return float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) / 2)


def _check_sides(o, views, bad, note):
    """Mirrored names show in a single photo already: seen from above, front left -> front right -> back right -> back left runs
    counter-clockwise on the screen from every side; the front of something you cannot look through runs clockwise from top left.
    The front only counts when it is wrong in every photo: hidden corners given from behind look mirrored too, and those fit in space."""
    tops, fronts = {}, {}                                 # photo -> mirrored?
    for photo, named in (o.get("points") or {}).items():
        for prefix in ("top_", "mattress_", "base_", ""):
            q = [named[n][:2] for n in (s.format(prefix) for s in _TOP) if n in named]
            if len(q) < 3 or o["kind"] in ("wardrobe", "column") or (o["kind"] in ("shelf", "cabinet") and prefix == "top_"):
                continue                                  # those may be higher than the camera: the top would be seen from below
            tops[photo] = tops.get(photo, False) or _area(q) > 0.0005 * SHEET_LONG ** 2 * .1
        for f in ("{}_{}", "{}_front_{}") if o["kind"] in OPAQUE else ():
            q = np.array([named[n][:2] for n in (f.format(*c) for c in (("top", "left"), ("top", "right"), ("bottom", "right"), ("bottom", "left"))) if n in named and len(named[n]) == 2], float)
            if len(q) > 2 and abs(a := _area(q)) > max(120, .03 * np.sum(np.ptp(q, axis=0) ** 2)):
                fronts[photo] = a < 0
    for seen, text in ((tops, "seen from above, front_left, front_right, back_right, back_left must run counter-clockwise"),
                       (fronts, "seen from the front, top_left, top_right, bottom_right, bottom_left must run clockwise")):
        wrong = [p for p, w in seen.items() if w]
        if wrong and len(wrong) == len(seen) and len(seen) > 1:
            bad(f"left and right (or front and back) are mixed up in every photo: {text}. Stand in front of it in your mind: left is on your left", o["id"]); return
        for p in wrong if seen is tops or len(seen) == 1 else ():
            bad(f"left and right (or front and back) are mixed up here: {text}", o["id"], photo=p)


# ---- mistakes made the same way in every photo: every corner fits, but the thing stands mirrored or turned round

def _axes(o, tri):
    """Which way the object's right and front point in the room, by the names of its corners: (x, z, z by its upright back), unit or None."""
    X = {n: r["xyz"] * (1, 0, 1) for n, r in tri.items() if n not in ("left_most", "right_most", "pot_left", "pot_right")}      # those are left in the picture

    def towards(a, b):
        d = [X[m] - X[n] for n in X if a in n and (m := n.replace(a, b)) in X]
        v = np.sum(d, 0) if d else np.zeros(3); L = np.linalg.norm(v)
        return v / L if L > .02 else None

    def middle(names):
        q = [X[n] for n in names if n in X]
        return np.mean(q, 0) if len(q) == 2 else None
    front, upright = {"laptop": ("base_front_{}", "lid_top_{}"), "bed": ("mattress_front_{}", "headboard_{}")}.get(o["kind"], ("seat_front_{}", "back_top_{}"))
    f, u = (middle([q.format(s) for s in ("left", "right")]) for q in (front, upright))
    v = None if f is None or u is None or np.linalg.norm(f - u) < .1 else (f - u) / np.linalg.norm(f - u)
    return towards("left", "right"), towards("back", "front"), v


def _gaps(scene, X, f):
    """Free way from the front-most of the points X to the wall the front f looks at, and from the rearmost to the wall behind."""
    front = back = np.inf; f = f[[0, 2]]; P = X[:, [0, 2]]; c = P.mean(0); lo, hi = np.min((P - c) @ f), np.max((P - c) @ f)
    for w in spec.walls(scene):
        turn, d = f @ w["n"], (c - w["A"]) @ w["n"]                       # d = how far into the room the thing is, seen from this wall
        if abs(turn) < .5 or not -.1 <= (c - f * d / turn - w["A"]) @ w["u"] <= w["L"] + .1 or d < -.15:
            continue
        gap = max(0, d / abs(turn) - (hi if turn < 0 else -lo))
        front, back = (min(front, gap), back) if turn < 0 else (front, min(back, gap))
    return front, back


def _unlikely(o, tri, views, scene, T, answers):
    """What cannot, or can hardly, be: mirrored corners, a front that looks at a wall, sizes no such thing has. -> texts"""
    low = [r["xyz"][1] for n, r in tri.items() if (KINDS[o["kind"]].points[n].at or (0, 9, 0))[1] == 0 and r["angle_deg"] > 3]
    if o.get("on") == "floor" and low and np.median(low) > .25:
        return [f"\"on\" is \"floor\", but its underside is {np.median(low):.2f} m above the floor. Does it hang on a wall (\"wall\") or stand on another object (its id)?"]
    kind, (x, z, up) = o["kind"], _axes(o, tri); side = None if x is None else np.cross(x, [0, 1., 0]); out = []
    again = "Stand in front of it in your mind, look at " + KINDS[kind].front.split(" (")[0].split(",")[0] + ": left is on your left"
    if side is not None and any(v is not None and side @ v < -.5 for v in (z, up)):
        return [f"left and right are exchanged in every photo: with these names it would be its own mirror image. {again}"]
    if z is not None and up is not None and z @ up < -.5:
        return ["front and back are exchanged in every photo: " + dict(laptop="the open lid rises from the back edge", bed="the headboard is at the back").get(kind, "the backrest is at the back")]
    f = z if z is not None else side
    if f is not None and kind in FRONT_FREE:
        X = np.array([r["xyz"] for r in tri.values()]); turned = "left and right" if z is None else "front and back (and with them left and right)"
        cams = [views[p].C for p in {p for r in tri.values() for p in r["photos"]}]
        if kind in OPAQUE and not any((C - X.mean(0)) @ f > 0 for C in cams):
            return [f"{turned} are exchanged in every photo: with these names its front looks away from every photo that shows it. {again}"]
        if scene:
            front, back = _gaps(scene, X, f); need = .8 if o.get("against_wall") else FRONT_FREE[kind]
            if front < need and back > front + .3:
                return [f"its front would look at a wall only {100 * front:.0f} cm away. Most likely {turned} are exchanged in every photo. {again}. If it really stands like that, add \"sure\": true"]
        table = next((q for q in answers["objects"] if q["id"] == o.get("on") and q["kind"] == "desk"), None)
        if kind in ("laptop", "monitor") and table and (g := _axes(table, T.get(table["id"], {}))[1]) is not None and g @ f < -.7:
            return [f"it would turn its back to the person at the {table['id']}. Most likely {turned} are exchanged in every photo, here or at the {table['id']}. {again}. If it really stands like that, add \"sure\": true"]
    if kind in spec.KINDS and kind not in ("box", "rounded_box", "clutter", "blob", "mesh", "rug", "curtain", "beam", "column", "frame", "note_grid", "string_lights", "cable"):
        ends = {0: ("left", "right"), 1: ("bottom", "top"), 2: ("back", "front")}
        for a, what in enumerate(("wide", "high", "deep")):
            d = [np.linalg.norm(tri[m]["xyz"] - tri[n]["xyz"]) for n in tri if ends[a][0] in n and (m := n.replace(*ends[a])) in tri and KINDS[kind].points[n].at]
            usual = spec.KINDS[kind][0][a]
            if d and not usual / 5 < np.median(d) < usual * 5:
                out.append(f"it comes out {np.median(d):.2f} m {what}; a {kind.replace('_', ' ')} is about {usual:.1f} m. Is it the right thing in every photo? If so, add \"sure\": true")
    return out


def _swapped(o, answers, views):
    """The photo in which exchanging left and right makes the object's points fit, or None."""
    flip = lambda n: n.replace("left", "\0").replace("right", "left").replace("\0", "right")
    cost = lambda A: np.median([r["worst_px"] for r in triangulated(A, views, {o["id"]}).get(o["id"], {}).values()] or [np.inf])
    now, best = cost({"objects": [o]}), (None, np.inf)
    if len(o["points"]) < 3:
        return None                                   # with two photos nobody can say which of them is swapped
    for photo in o["points"]:
        q = {**o, "points": {**o["points"], photo: {flip(n): v for n, v in o["points"][photo].items()}}}
        c = cost({"objects": [q]})
        if c < best[1]:
            best = photo, c
    return best[0] if best[1] < min(8, now / 3) else None


def _looks_like(o, name, photo, tri, views):
    """The other point of the object that lies where `name` was put in this photo: the usual way to be wrong."""
    q = np.array(o["points"][photo][name][:2], float)
    for n, r in tri.items():
        if n != name and n not in o["points"][photo] and r["worst_px"] < 12:
            px, z = views[photo].project(r["xyz"])
            if z[0] > 0 and np.hypot(*(px[0] / unit(views[photo]) - q)) < 15:
                return n
    return None


def unread(answers):
    """The objects whose corners nobody has looked for yet."""
    A = answers["objects"]
    if not any(isinstance(o, dict) and o.get("points") for o in A):          # empty everywhere: a template that was copied, not a reading
        return A
    return [o for o in A if not isinstance(o, dict) or o.get("points") is None]


def stage(answers):
    """What is still missing: "inventory", "points" or "done"."""
    if not answers or not answers.get("objects"):
        return "inventory"
    return "points" if unread(answers) else "done"
