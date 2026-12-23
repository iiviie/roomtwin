"""What each kind of object looks like to the fit: where its named points are, given its size and a few unknowns.

A model is a function p -> {point name: place}. `p` holds w, h, d and the kind's own unknowns; places are metres in the object's own axes
(x right, y up from the underside, z to the front; roomtwin.spec). The point names are those of roomtwin.capture.tasks.KINDS.
Most places are fixed corners. Some depend on where the camera stands:

    Side(-1, ..)   the outline of an upright rounded thing, left (-1) or right (+1) in the picture
    Rim(..)        the highest visible point of its top
    Circle(r, y)   somewhere on a circle around the axis: castors, tripod feet (nobody can number those reliably)
"""
from __future__ import annotations
import math
from collections import namedtuple
from dataclasses import dataclass, field
from typing import Callable

from ..capture import tasks as T

Side = namedtuple("Side", "sign rx rz h")
Rim = namedtuple("Rim", "rx rz h")
Circle = namedtuple("Circle", "r y")


@dataclass
class Model:
    points: Callable                                  # p -> {name: (x, y, z) | Side | Rim | Circle}
    unknown: dict = field(default_factory=dict)       # name -> (start, sigma of the guess, lowest, highest)
    options: Callable = lambda p, seen: {}            # p, names of the points that were read -> fields for the builder
    soft: float = .005                                # metres: how far the real thing strays from the model at a point
    off: tuple = (0., .01)                            # on a wall: extra distance of the back from the wall, and how sure that is


def corners(kind):
    """Points that are plain fractions of the size (tasks.KINDS "at")."""
    at = {n: q.at for n, q in T.KINDS[kind].points.items() if q.at is not None and None not in q.at}
    return lambda p: {n: (x * p["w"], y * p["h"], z * p["d"]) for n, (x, y, z) in at.items()}


def _lr(name, x, y, z):
    """name_left / name_right, mirrored."""
    return {f"{name}_left": (-x, y, z), f"{name}_right": (x, y, z)}


def _fb(name, x, y, zf, zb):
    return {**_lr(f"{name}_front", x, y, zf), **_lr(f"{name}_back", x, y, zb)}


def wardrobe(p):
    x, z = p["w"] / 2, p["d"] / 2; o = p["over"]
    return {**_fb("top", x, p["h"], z, -z), **_fb("bottom", x - o, p["foot"], z - o, -z),
            **{f"mirror_{v}_{s}": (p[f"m{s[0]}"], p[f"m{v[0]}"], z - o) for v in ("top", "bottom") for s in ("left", "right")}}


def _wardrobe_options(p, seen):
    q = {"foot": p["foot"], "cornice": p["over"]}
    return {**q, "mirror": [p["ml"], p["mb"], p["mr"], p["mt"]]} if any(n.startswith("mirror") for n in seen) else q


def desk(p):
    x, z, s = p["w"] / 2, p["d"] / 2, p["side"]; out, inn = s * (x - p["in_x"]), s * (x - p["in_x"] - p["ped"]); front = z - p["in_z"]
    return {**_fb("top", x, p["h"], z, -z), **_fb("foot", x - p["in_x"], 0., front, -front),
            "pedestal_left": (min(out, inn), 0., front), "pedestal_right": (max(out, inn), 0., front)}


def _desk_options(p, seen):
    return {"pedestal": {"side": "left" if p["side"] < 0 else "right", "w": p["ped"], "inset": [p["in_x"], p["in_z"]]}} if any(n.startswith("pedestal") for n in seen) else {}


def table(p):
    x, z = p["w"] / 2, p["d"] / 2
    return {**_fb("top", x, p["h"], z, -z), **_fb("foot", x - p["in_x"], 0., z - p["in_z"], -z + p["in_z"])}


def bed(p):
    x, z = p["w"] / 2, p["d"] / 2
    return {**_fb("mattress", x, p["lie_h"], z, -z), **_lr("headboard", x, p["h"], -z), **_lr("bottom_front", x, 0., z)}


def sofa(p):
    return {**corners("sofa")(p), **_lr("seat_front", p["w"] * p["seat_x"], p["seat_h"], p["d"] / 2)}


def chair(p):
    w, h, d = p["w"], p["h"], p["d"]
    return {**_lr("seat_front", w * p["seat_x"], p["seat_h"], d * p["seat_z"]), **_lr("back_top", w * p["back_x"], h, d * p["back_z"]),
            **_lr("foot_front", w * p["foot_x"], 0., d * p["foot_f"]), **_lr("foot_back", w * p["foot_x"], 0., d * p["foot_b"]),
            "seat_center": (0., p["seat_h"], 0.), "base_center": (0., 0., 0.), "hub": (0., p["hub_h"], 0.),
            **{f"foot_{i}": Circle(w / 2 - .02, .02) for i in range(1, 6)}}


CHAIR = {"seat_h": (.45, .05, .3, .65), "seat_x": (.42, .06, .25, .5), "seat_z": (.42, .06, .2, .5), "back_x": (.36, .06, .15, .5), "back_z": (-.45, .06, -.5, 0.),
         "foot_x": (.42, .05, .2, .5), "foot_f": (.42, .06, .2, .5), "foot_b": (-.42, .06, -.5, -.1), "hub_h": (.12, .04, .03, .3)}


def monitor(p):
    x = p["w"] / 2; lo = p["h"] - p["panel"]; z = .015                # front of the glass, half way between spec.parts and the builder
    return {**_lr("panel_top", x, p["h"], z), **_lr("panel_bottom", x, lo, z), "foot_center": (0., 0., p["foot_z"])}


def laptop(p):
    x, z = p["w"] / 2, p["d"] / 2; a = math.radians(p["lid"] - 90)
    lid = (p["d"] * math.cos(a), -z - p["d"] * math.sin(a)) if p["lid"] > 1 else (p["h"], z)
    return {**_fb("base", x, p["h"] if p["lid"] <= 1 else 0., z, -z), **_lr("lid_top", x, *lid)}


def rounded(p):
    """Bottle, bag, plant, heap: an upright elliptic cylinder is all that a few points can tell."""
    a, b, h = p["w"] / 2, p["d"] / 2, p["h"]
    return {"base_center": (0., 0., 0.), "top": Rim(a, b, h), "left_most": Side(-1, a, b, h), "right_most": Side(1, a, b, h)}


def heap(p):
    """Like `rounded`, but its highest point is somewhere near the middle."""
    return {**rounded(p), "top": Rim(p["w"] * .15, p["d"] * .15, p["h"])}


def plant(p):
    a = p["pot"] * p["w"] / 2; h = p["pot_h"] * p["h"]
    return {**heap(p), "pot_left": Side(-1, a, a, h), "pot_right": Side(1, a, a, h)}


def flat(p):
    """A rectangle whose back lies on a wall: picture, plate, notes, curtain, opening. Points are read on its front."""
    x, z = p["w"] / 2, p["d"] / 2
    return {"top_left": (-x, p["h"], z), "top_right": (x, p["h"], z), "bottom_left": (-x, 0., z), "bottom_right": (x, 0., z)}


def curtain(p):
    return {n: (x, y, 0.) for n, (x, y, _) in flat(p).items()}


def fan(p):
    n = p["blades"]; R = p["w"] / 2; at = lambda i: math.radians(360 / n * (i - 1))
    return {"canopy": (0., 0., 0.), "hub": (0., -p["h"], 0.), **{f"blade_{i}": (R * math.sin(at(i)), -p["h"] + p["up"], R * math.cos(at(i))) for i in range(1, 6)}}


def beam(p):
    return {"edge_left": (-p["w"] / 2, 0., p["d"] / 2), "edge_right": (p["w"] / 2, 0., p["d"] / 2), "inner_left": (-p["w"] / 2, 0., -p["d"] / 2)}


def tube(p):
    return {"end_left": (-p["w"] / 2, 0., 0.), "end_right": (p["w"] / 2, 0., 0.)}


def ring(p):
    """size[1] is the height of the ring's centre (as in the builder); tilt = how far below the horizon it shines."""
    R, h, t = p["w"] / 2, p["h"], math.radians(p["tilt"]); c, s = math.cos(t), math.sin(t); y, z = h, p["head_z"]
    return {"ring_center": (0., y, z), "ring_top": (0., y + R * c, z + R * s), "ring_bottom": (0., y - R * c, z - R * s), "ring_left": (-R, y, z), "ring_right": (R, y, z),
            "hub": (0., p["hub_h"], 0.), **{f"foot_{i}": Circle(p["leg_r"], .01) for i in range(1, 4)}}


def lamp(p):
    """pos is the middle of the footprint: the foot stands behind it, the head hangs in front (spec.parts)."""
    return {"base_center": (0., 0., -.3 * p["d"]), "neck_top": (0., p["h"], p["neck"] * p["d"]), "head_center": (0., p["h"] - .04, .32 * p["d"])}


def pendant(p):
    return {"ceiling_point": (0., 0., 0.), "shade_center": (0., -p["h"] + p["w"] / 2, 0.), "shade_bottom": (0., -p["h"], 0.)}


INSET = {"in_x": (.02, .03, -.02, .3), "in_z": (.02, .03, -.02, .3)}
_plain = lambda k, **kw: Model(corners(k), **kw)
MODELS = {
    "wardrobe": Model(wardrobe, {"over": (.01, .015, 0., .06), "foot": (.02, .03, 0., .2), "ml": (-.2, .3, -2, 2), "mr": (.1, .3, -2, 2), "mb": (.6, .5, 0, 3), "mt": (1.7, .5, 0, 3)}, _wardrobe_options),
    "desk": Model(desk, {**INSET, "ped": (.42, .08, .15, .8)}, _desk_options), "table": Model(table, INSET),
    "bed": Model(bed, {"lie_h": (.5, .1, .1, .9)}, lambda p, s: {"mattress_h": p["lie_h"]}, soft=.01),
    "sofa": Model(sofa, {"seat_h": (.43, .05, .2, .6), "seat_x": (.4, .08, .2, .5)}, lambda p, s: {"seat_h": p["seat_h"]}, soft=.02),
    "chair": Model(chair, CHAIR, lambda p, s: {"seat_h": p["seat_h"]}, soft=.01), "office_chair": Model(chair, CHAIR, lambda p, s: {"seat_h": p["seat_h"]}, soft=.01),
    "monitor": Model(monitor, {"panel": (.35, .15, .1, 1.5), "foot_z": (0., .04, -.3, .3), "lean": (0., 8., -20., 45.)}, lambda p, s: {"panel_h": p["panel"]}),
    "laptop": Model(laptop, {"lid": (105., 10., 0., 180.)}, lambda p, s: {"open_deg": round(p["lid"])}, soft=.003),
    "plant": Model(plant, {"pot": (.5, .15, .1, 1.), "pot_h": (.26, .1, .05, .8)}, soft=.03),
    "stool": Model(rounded, soft=.01), "clutter": Model(rounded), "mug": Model(rounded), "pillow": Model(heap, soft=.03), "blanket": Model(heap, soft=.05), "blob": Model(heap, soft=.05), "mesh": Model(heap, soft=.03),
    "frame": Model(flat), "note_grid": Model(flat), "wall_plate": Model(flat), "panel": Model(flat), "door": Model(flat), "window": Model(flat),
    "curtain": Model(curtain, off=(.05, .05), soft=.02), "fan": Model(fan, {"up": (.0, .03, -.1, .15)}, soft=.01),
    "beam": Model(beam), "tube": Model(tube, off=(.005, .02)),
    "ring": Model(ring, {"tilt": (20., 60., -90., 90.), "head_z": (0., .06, -.3, .3), "hub_h": (.35, .15, .05, .9), "leg_r": (.35, .1, .1, .8)}, lambda p, s: {"tilt_deg": p["tilt"]}, soft=.01),
    "lamp": Model(lamp, {"neck": (-.1, .15, -.4, .4)}, soft=.01), "pendant": Model(pendant, soft=.01),
    **{k: _plain(k) for k in ("cabinet", "shelf", "column", "suitcase", "purifier", "box", "rounded_box", "rug")}, "mattress": _plain("mattress", soft=.02),
}
LINES = ("cable", "string_lights", "fairy")           # only points in space, no box
assert set(MODELS) | set(LINES) == set(T.KINDS), "a kind has no model"
for _k, _m in MODELS.items():                         # a point without a place here would be read for nothing
    _p = {"w": 1., "h": 1., "d": 1., "side": 1, "blades": 3, **{n: q[0] for n, q in _m.unknown.items()}}
    assert set(T.KINDS[_k].points) <= set(_m.points(_p)), f"{_k}: no place for {set(T.KINDS[_k].points) - set(_m.points(_p))}"
