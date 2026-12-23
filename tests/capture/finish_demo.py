"""Turn the demo renders into the files a phone would have written: sensor noise, JPEG, EXIF, an orientation flag on the
upright ones (phones store them lying down), two of them as HEIC.

    .venv/bin/python tests/capture/finish_demo.py work/capture/demo        # raw/*.png -> photos/*.JPG, *.HEIC
    .venv/bin/python tests/capture/finish_demo.py work/x/flat --bend 0.01  # and what renders lack: a lens that bends (1 % at the corners), hand shake
                                                                           # of 1 to 5 px, exposure and white balance that jump. Lens from cams.json
"""
import argparse
import datetime as dt
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

HEIC = {"IMG_4106", "IMG_4112"}


def worn(a, k, rng):
    """A picture as a real, hand-held phone would have it."""
    import cv2
    h, w = a.shape[:2]; y, x = np.mgrid[0:h, 0:w].astype(np.float32); X, Y = x + .5 - w / 2, y + .5 - h / 2; q = 1 - k * (X * X + Y * Y) / (w * w + h * h) * 4
    a = cv2.remap(a.astype(np.float32), (X * q + w / 2 - .5).astype(np.float32), (Y * q + h / 2 - .5).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    shake, way, K = rng.uniform(1, 5), rng.uniform(0, np.pi), np.zeros((15, 15), np.float32)
    for s in np.linspace(-shake / 2, shake / 2, 60):
        K[round(7 + s * np.sin(way)), round(7 + s * np.cos(way))] += 1
    a = cv2.GaussianBlur(cv2.filter2D(a, -1, K / K.sum()), (0, 0), .7)
    return a * 2 ** rng.normal(0, .25) * (1 + rng.normal(0, .03, 3)) + rng.normal(0, 3, a.shape)


def main(root, bend):
    root = Path(root); out = root / "photos"; out.mkdir(exist_ok=True)
    rng = np.random.default_rng(7); when = dt.datetime(2026, 12, 20, 11, 4, 10)
    mm = {c["name"]: int(c["mm"]) for c in json.loads((root / "cams.json").read_text())} if (root / "cams.json").exists() else {}
    for p in sorted((root / "raw").glob("*.png")):
        a = np.asarray(Image.open(p).convert("RGB")).astype(float)
        if bend is not None:
            a = worn(a, bend, rng)
        a = np.clip(a * 2 ** rng.normal(0, .06) + rng.normal(0, 2.0, a.shape), 0, 255).astype(np.uint8)
        im = Image.fromarray(a)
        ex = Image.Exif(); w, h = im.size
        if h > w:
            im = im.transpose(Image.ROTATE_90); ex[274] = 6            # "turn 90 degrees clockwise to view"
        when += dt.timedelta(seconds=float(rng.uniform(5, 16)))
        s = when.strftime("%Y:%m:%d %H:%M:%S")
        ex[271], ex[272], ex[306] = "Synthetic", "Phone 1", s
        sub = ex.get_ifd(0x8769)
        sub[36867], sub[41989], sub[37386], sub[33437], sub[34855], sub[33434] = s, mm.get(p.stem, 26), 5.96, 1.6, 200, 1 / 60
        sub[42036] = "Phone 1 back camera 5.96mm f/1.6"
        f = out / f"{p.stem}.JPG"
        im.save(f, quality=92, exif=ex)
        if p.stem in HEIC:
            subprocess.run(["sips", "-s", "format", "heic", str(f), "--out", str(f.with_suffix(".HEIC"))], check=True, capture_output=True)
            f.unlink()
    print(len(list(out.iterdir())), "photos in", out)


ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("--bend", type=float)
main(**vars(ap.parse_args()))
