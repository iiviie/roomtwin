"""Training masks for objects that moved between photo sessions (Brush convention: white = train, black = ignore).

python methods/splat/make_masks.py outputs/room1/best --out outputs/room1/best/splat/masks

room1: session A (IMG_7280-7285) is the canonical state (MacBook on the air purifier). Session B (IMG_7287-7293,
~1.5 h later) moved the MacBook onto the desk and the purifier next to the suitcase. In B views we ignore
 - (only with --macbook) the desk MacBook: its lid quad (metric_transform.json rulers.desk.corners_metric) extruded 2.5 cm down,
   padded 2 cm, projected with the metric cameras;
 - IMG_7293's far band (y < 30 % of the frame: suitcase / tripod / purifier at its session-B spot); the rest of the
   room is covered by session A, B views are only there to sharpen the desk.
A/B (docs/splats.md): masking the desk MacBook is NOT recommended - session A photos also show a closed laptop at
that spot, so the masked splat lost it (held-out IMG_7285 render showed a grey smear instead of the laptop).
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull

SESSION_B = [f"IMG_{i}" for i in range(7287, 7294)]
FAR_BANDS = {"IMG_7293": 0.30}   # fraction of image height (from the top) to ignore


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pad", type=float, default=0.02)
    ap.add_argument("--macbook", action="store_true", help="also mask the desk MacBook in session-B views")
    a = ap.parse_args(argv)
    md, out = Path(a.method_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    T = json.loads((md / "metric_transform.json").read_text())
    C = np.array(T["rulers"]["desk"]["corners_metric"])
    ctr = C.mean(0)
    Cp = ctr + (C - ctr) * (1 + 2 * a.pad / np.linalg.norm(C - ctr, axis=1, keepdims=True))
    box = np.concatenate([Cp + [0, 0.01, 0], Cp - [0, 0.025, 0]])  # lid top + 1 cm .. base - 2.5 cm
    cams = {c["name"]: c for c in json.loads((md / "cams.json").read_text())}
    for name in SESSION_B:
        if name not in cams or not (a.macbook or name in FAR_BANDS):
            continue
        c = cams[name]
        W, H = c["width"], c["height"]
        m = Image.new("L", (W, H), 255)
        d = ImageDraw.Draw(m)
        pc = box @ np.array(c["R"]).T + np.array(c["t"])
        if a.macbook and (pc[:, 2] > 0.05).all():
            uv = (pc @ np.array(c["K"]).T)[:, :2] / pc[:, 2:3]
            hull = uv[ConvexHull(uv).vertices]
            d.polygon([tuple(p) for p in hull], fill=0)
        if name in FAR_BANDS:
            d.rectangle([0, 0, W, int(FAR_BANDS[name] * H)], fill=0)
        m.save(out / f"{name}.png")
        print(name, f"ignored {100 * (1 - np.asarray(m).mean() / 255):.1f} %")


if __name__ == "__main__":
    main()
