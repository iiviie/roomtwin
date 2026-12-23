"""Rough base colours: median linear RGB of an object patch / a nearby white-wall patch * assumed wall albedo. Phone tone mapping makes this +-30 %."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
ROOT = Path(__file__).resolve().parents[2]; WALL = .72
def load(n):
    im = ImageOps.exif_transpose(Image.open(ROOT / f"data/room1/images/IMG_{n}.JPG")).convert("RGB"); im.thumbnail((1536, 1536)); x = np.asarray(im, float) / 255
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)
# name: [(view, object patch x0 y0 x1 y1, wall patch)]
P = {
 "floor_laminate": [("7280", (640, 1120, 860, 1240), (700, 330, 860, 480)), ("7282", (560, 1040, 660, 1090), (590, 600, 640, 720)), ("7283", (300, 640, 560, 760), (60, 200, 280, 420))],
 "wardrobe_panel": [("7282", (680, 250, 700, 700), (590, 300, 645, 600)), ("7280", (110, 500, 160, 800), (150, 60, 400, 200))],
 "wardrobe_textured_door": [("7282", (900, 400, 1080, 800), (590, 300, 645, 600))],
 "desk_top": [("7287", (760, 780, 960, 880), (1000, 60, 1250, 180)), ("7291", (720, 640, 900, 670), (1000, 20, 1200, 120))],
 "desk_pedestal": [("7285", (830, 900, 940, 1000), (850, 200, 1000, 320)), ("7280", (820, 860, 890, 980), (700, 330, 860, 480))],
 "suitcase": [("7281", (220, 1180, 380, 1330), (820, 700, 1000, 850)), ("7283", (780, 660, 950, 760), (850, 300, 1080, 480))],
 "mattress_check_mean": [("7284", (850, 830, 1040, 920), (700, 200, 1000, 450)), ("7283", (80, 640, 230, 780), (60, 200, 280, 420))],
 "blanket_red": [("7284", (860, 740, 960, 800), (700, 200, 1000, 450))],
 "beanbag_leatherette": [("7282", (430, 1020, 500, 1090), (60, 300, 200, 600))],
 "curtain_maroon": [("7282", (330, 300, 360, 600), (590, 300, 645, 600))], "curtain_dark": [("7282", (390, 300, 440, 600), (590, 300, 645, 600))],
 "door_cream": [("7283", (380, 280, 520, 450), (60, 200, 280, 420))], "window_frame_cream": [("7282", (572, 250, 588, 700), (590, 300, 645, 600))],
 "chair_plastic": [("7285", (600, 940, 660, 980), (850, 200, 1000, 320)), ("7293", (1100, 260, 1300, 290), (550, 20, 640, 60))],
 "cushion": [("7285", (640, 890, 720, 930), (850, 200, 1000, 320))], "purifier_white": [("7283", (410, 1060, 440, 1200), (850, 300, 1080, 480)), ("7282", (720, 1290, 860, 1400), (590, 600, 640, 720))],
}
im = {}; out = {}
for k, L in P.items():
    r = []
    for n, o, w in L:
        x = im.setdefault(n, load(n)); f = lambda b: np.median(x[b[1]:b[3], b[0]:b[2]].reshape(-1, 3), 0)
        r.append(f(o) / f(w) * WALL)
    m = np.exp(np.mean(np.log(np.maximum(r, 1e-4)), 0)); s = (np.max(r, 0) / np.maximum(np.min(r, 0), 1e-4)).max() if len(r) > 1 else None
    out[k] = [round(float(v), 3) for v in m]; print(f"{k:24s} linear RGB {out[k]}  views {len(r)}  max/min between views {'' if s is None else round(float(s), 2)}")
json.dump({"note": "linear RGB relative to a wall albedo of 0.72; rough (+-30 %)", "base_color": out}, open(Path(__file__).with_name("albedo_result.json"), "w"), indent=1)
