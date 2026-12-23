"""Turn the demo renders into the files a phone would have written: sensor noise, JPEG, EXIF, an orientation flag on the
upright ones (phones store them lying down), two of them as HEIC.

    .venv/bin/python tests/capture/finish_demo.py work/capture/demo        # raw/*.png -> photos/*.JPG, *.HEIC
"""
import datetime as dt
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HEIC = {"IMG_4106", "IMG_4112"}


def main(root):
    root = Path(root); out = root / "photos"; out.mkdir(exist_ok=True)
    rng = np.random.default_rng(7); when = dt.datetime(2026, 12, 20, 11, 4, 10)
    for i, p in enumerate(sorted((root / "raw").glob("*.png"))):
        a = np.asarray(Image.open(p).convert("RGB")).astype(float)
        a = np.clip(a * 2 ** rng.normal(0, .06) + rng.normal(0, 2.0, a.shape), 0, 255).astype(np.uint8)
        im = Image.fromarray(a)
        ex = Image.Exif(); w, h = im.size
        if h > w:
            im = im.transpose(Image.ROTATE_90); ex[274] = 6            # "turn 90 degrees clockwise to view"
        when += dt.timedelta(seconds=float(rng.uniform(5, 16)))
        s = when.strftime("%Y:%m:%d %H:%M:%S")
        ex[271], ex[272], ex[306] = "Synthetic", "Phone 1", s
        sub = ex.get_ifd(0x8769)
        sub[36867], sub[41989], sub[37386], sub[33437], sub[34855], sub[33434] = s, 26, 5.96, 1.6, 200, 1 / 60
        sub[42036] = "Phone 1 back camera 5.96mm f/1.6"
        f = out / f"{p.stem}.JPG"
        im.save(f, quality=92, exif=ex)
        if p.stem in HEIC:
            subprocess.run(["sips", "-s", "format", "heic", str(f), "--out", str(f.with_suffix(".HEIC"))], check=True, capture_output=True)
            f.unlink()
    print(len(list(out.iterdir())), "photos in", out)


main(sys.argv[1])
