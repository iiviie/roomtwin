"""How many lumens does a lamp really give? One photo of a white sheet answers it.

Hang white paper or cloth where the sheet's place is known, switch every other lamp off, close the curtain, take one photo with the lamp on.
brightness of the sheet -> lux on the sheet (white paper sends back about 80%) -> lumens, because the engine knows how many lux one lumen
of this lamp puts there, walls included. Exposure data in the photo is good to about +-0.3 stop between shots, hence `sigma`."""
import math
import numpy as np
from .engine import lux_on, rect
from .lamps import direction

K_METER = 12.5                                                       # ISO 2720: a surface of 12.5 N^2 / (t ISO) cd/m2 is rendered as 18% grey


def nits_from_pixels(Y, N, t, iso):
    """Luminance (cd/m2) of a patch whose linear value is Y (0..1; sRGB 8 bit value v -> ((v/255 + .055)/1.055)^2.4), from the exposure."""
    return K_METER / .18 * N ** 2 / (t * iso) * np.mean(Y)


def nits_from_photo(path, box):
    """Same, from a phone JPEG and the sheet's pixel box (x0, y0, x1, y1). Needs the .venv, not Blender. Refuses a burnt-out sheet."""
    from .. import lighting_photometry as ph
    lin, burnt, (w, h) = ph.load_linear(path); e = ph.read_exposure(path); k = lin.shape[1] / w; x0, y0, x1, y1 = [int(round(v * k)) for v in box]
    if burnt[y0:y1, x0:x1].mean() > .02:
        raise ValueError("the sheet is burnt out in this photo: tap on it to expose for it, or take the picture darker")
    return float(nits_from_pixels(ph.luminance_Y(lin[y0:y1, x0:x1]), e.N, e.t, e.S))


def lumens_from_sheet(J, light, sheet, nits, nits_off=0., rho=.8):
    """light: id in J["lights"] (or of a screen); sheet: {pos: its centre, yaw_deg: the way its white side faces, tilt_deg: how far it looks down (0), size: [w, h] (0.3)};
    nits: brightness of the sheet with the lamp on, nits_off: with it off (daylight, other lamps). -> {"lumens", "sigma_lumens", "lux"}; put the first two into the light."""
    from . import prepare
    lab = prepare(J); L = lab.lamps([lab.by_id[light]])[0]; n = direction(sheet.get("yaw_deg", 0.), sheet.get("tilt_deg", 0.)); w, h = sheet.get("size", (.3, .3)); P = rect(np.array(sheet["pos"], float) + .005 * n, n, w, h, 4)
    lux = math.pi * (nits - nits_off) / rho; all_ = lux_on(L, P, n, lab.room, True).mean(); per_lm = all_ / L.lm
    if lux_on(L, P, n, lab.room).mean() < .3 * all_ or lux <= 0:           # light that only comes back from the walls says more about the walls
        raise ValueError("this lamp does not light the sheet: move the sheet in front of the lamp, white side towards it")
    lm = lux / per_lm; return {"lumens": round(float(lm), 1), "sigma_lumens": round(float(.25 * lm), 1), "lux": round(float(lux), 1)}
