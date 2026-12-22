"""Room 1 as boxes, from outputs/room1/best/{shell/shell.json, lighting/lights.json} (furniture boxes are rough, read off docs)."""
import json, os
import numpy as np
from lightlab import Box, Room, Light, line, ring, disk, rect

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "outputs", "room1", "best")
LJ = json.load(open(os.path.join(ROOT, "lighting", "lights.json")))
SRC = {s["id"]: s for s in LJ["sources"]}
YAW = np.radians(1.8502)                                               # shell.json manhattan yaw
R = np.array([[np.cos(YAW), 0, np.sin(YAW)], [0, 1, 0], [-np.sin(YAW), 0, np.cos(YAW)]])
ab = lambda p: np.array(p) @ R.T                                       # metric frame -> wall-aligned frame (used everywhere here)
LO, HI = (-2.791, 0, -1.793), (2.189, 2.858, 1.333)


def make_room(step=0.25):
    boxes = [
        Box((-2.80, 0, -1.80), (-1.658, 2.86, -0.032), .75, "notch"),        # solid corner of the L-shaped plan
        Box((-1.658, 0, -0.98), (-1.22, 1.90, -0.06), .05, "wardrobe"),
        Box((-1.15, .74, -1.793), (0.25, .78, -1.17), .15, "desk"),
        Box((-.45, .85, -1.78), (.15, 1.20, -1.75), .05, "monitor"),
        Box((1.25, 0, -1.0), (2.189, .15, 1.0), .30, "mattress"),
    ]

    def over(rm):                                                      # window + dark curtain at the alcove end wall
        r = rm.rho.copy()
        w = (rm.tag == "wall_-x") & (rm.C[:, 1] < 2.48) & (rm.C[:, 2] > .08)
        r[w] = .12
        return r
    return Room(LO, HI, .75, .25, .75, boxes, step, over)


TUBE_LM, LAMP_LM = 1700., 300.                                          # tube: calibrated by check.py; lamp: typical (not measured)


def lights():
    t, l = SRC["tube_light"]["geometry"], SRC["desk_lamp"]
    out = {
        "tube": Light("tube", line(ab(t["p0_m"]), ab(t["p1_m"]), 12) + [0, 0, .01], TUBE_LM, 5500, axis=(0, 0, 1), lobe="half", size=1.08),
        "lamp": Light("lamp", ring(ab(l["position_m"]), (0, -1, 0), .065, 8), LAMP_LM, 2700, axis=(0, -1, 0), size=.13),
        "fairy": Light("fairy", ab(SRC["fairy_lights"]["geometry"]["points_m"]) + [0, .03, 0], 18 * 2., 2700, lobe="iso", size=.7),
        "monitor": Light("monitor", rect((-.15, 1.02, -1.74), (0, 0, 1), .60, .34, 6), np.pi * 250 * .60 * .34, 6500, axis=(0, 0, 1), size=.45),
    }
    return out


def ring_light(pos, aim, lux1m=225., cct=5500, name="ring"):
    """30 cm ring; lux1m = lux on axis at 1 m (published for 10-12 inch rings: 225-450). Lambertian -> lm = pi * cd."""
    ax = np.array(aim, float) - np.array(pos, float)
    return Light(name, ring(pos, ax, .14, 16), np.pi * lux1m, cct, axis=ax, size=.30)
