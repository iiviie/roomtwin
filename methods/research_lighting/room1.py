"""Room 1 as boxes, from outputs/room1/best/{shell/shell.json, lighting/lights.json} (furniture boxes are rough, read off docs)."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from roomtwin.light.engine import Light, Room, line, rect, ring  # noqa: E402

ROOT = os.path.join(HERE, "..", "..", "outputs", "room1", "best")
LJ = json.load(open(os.path.join(ROOT, "lighting", "lights.json")))
SRC = {s["id"]: s for s in LJ["sources"]}
YAW = np.radians(1.8502)                                               # shell.json manhattan yaw
R = np.array([[np.cos(YAW), 0, np.sin(YAW)], [0, 1, 0], [-np.sin(YAW), 0, np.cos(YAW)]])
ab = lambda p: np.array(p) @ R.T                                       # metric frame -> wall-aligned frame (used everywhere here)
LO, HI = np.array([-2.791, 0, -1.793]), np.array([2.189, 2.858, 1.333])
PLAN = [(LO[0], LO[2]), (HI[0], LO[2]), (HI[0], HI[2]), (LO[0], HI[2])]
BOXES = {                                                              # name: low corner, high corner, reflectance
    "notch": ((-2.80, 0, -1.80), (-1.658, 2.86, -0.032), .75),           # solid corner of the L-shaped plan
    "wardrobe": ((-1.658, 0, -0.98), (-1.22, 1.90, -0.06), .05),
    "desk": ((-1.15, .74, -1.793), (0.25, .78, -1.17), .15),
    "monitor": ((-.45, .85, -1.78), (.15, 1.20, -1.75), .05),
    "mattress": ((1.25, 0, -1.0), (2.189, .15, 1.0), .30)}
B8 = np.array([[*(np.add(a, b) / 2), *(np.subtract(b, a) / 2), 1, 0] for a, b, _ in BOXES.values()])


def make_room(step=0.25, dark_window=True):
    rm = Room(PLAN, HI[1], B8, [b[2] for b in BOXES.values()], list(BOXES), .75, .25, .75, step=step)
    if dark_window:                                                    # window + dark curtain at the alcove end wall
        rm.rho[(np.abs(rm.C[:, 0] - LO[0]) < .01) & (rm.C[:, 1] < 2.48) & (rm.C[:, 2] > .08)] = .12; rm.solve()
    return rm


TUBE_LM, LAMP_LM = 1390., 300.                                          # tube: calibrated by check.py; lamp: typical (not measured)


def lights():
    t, l = SRC["tube_light"]["geometry"], SRC["desk_lamp"]
    return {
        "tube": Light("tube", line(ab(t["p0_m"]), ab(t["p1_m"]), 12) + [0, 0, .01], TUBE_LM, 5500, axis=(0, 0, 1), lobe="half", size=(1.08 * .03) ** .5, area=1.08 * .03),
        "lamp": Light("lamp", ring(ab(l["position_m"]), (0, -1, 0), .065, 8), LAMP_LM, 2700, axis=(0, -1, 0), size=.13),
        "fairy": Light("fairy", ab(SRC["fairy_lights"]["geometry"]["points_m"]) + [0, .03, 0], 18 * 2., 2700, lobe="iso", size=.7),
        "monitor": Light("monitor", rect((-.15, 1.02, -1.74), (0, 0, 1), .60, .34, 6), np.pi * 250 * .60 * .34, 6500, axis=(0, 0, 1), size=.45, area=.204),
    }


def ring_light(pos, aim, lux1m=225., cct=5500, name="ring"):
    """30 cm ring; lux1m = lux on axis at 1 m (published for 10-12 inch rings: 225-450). Lambertian -> lm = pi * cd."""
    ax = np.array(aim, float) - np.array(pos, float)
    return Light(name, ring(pos, ax, .14, 16), np.pi * lux1m, cct, axis=ax, size=.30)
