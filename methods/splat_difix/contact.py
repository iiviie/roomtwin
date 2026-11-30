"""Side-by-side contact sheets of novel views (and the held-out photo) for several splat evaluations.

envs/difix/bin/python methods/splat_difix/contact.py --out outputs/room1/compare/difix \
    base=outputs/room1/best/splat_difix_work/h7285/eval/base  difix=.../eval/r2  [--holdout IMG_7285]

Writes <out>/<view>.jpg (one column per run, labelled) and <out>/sheet_*.jpg (all views, downscaled).
"""
from __future__ import annotations
import argparse
from pathlib import Path
from PIL import Image, ImageDraw

VIEWS = ["centre_to_desk", "centre_to_wardrobe", "desk_to_room", "door_overview",
         "wardrobe_side_to_desk", "mattress_to_wardrobe", "low_centre_to_desk", "high_corner_to_window"]


def label(im, text):
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 9 * len(text) + 12, 26], fill=(0, 0, 0))
    d.text((6, 6), text, fill=(255, 255, 0))
    return im


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="label=eval_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--holdout", default="IMG_7285")
    ap.add_argument("--scale", type=float, default=0.5)
    a = ap.parse_args(argv)
    runs = [r.split("=", 1) for r in a.runs]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for v in VIEWS + ["holdout"]:
        ims = []
        for lab, d in runs:
            p = Path(d) / (f"novel_{v}.png" if v != "holdout" else f"holdout_{a.holdout}.jpg")
            if not p.exists():
                continue
            im = Image.open(p).convert("RGB")
            if v == "holdout":  # evaluate.py saves render | photo
                w = im.width // 2
                if not ims:
                    ims.append(label(im.crop((w, 0, im.width, im.height)), "photo (held out)"))
                im = im.crop((0, 0, w, im.height))
            ims.append(label(im, f"{lab}: {v}"))
        if not ims:
            continue
        W = sum(i.width for i in ims); H = max(i.height for i in ims)
        sheet = Image.new("RGB", (W + 8 * (len(ims) - 1), H), (40, 40, 40))
        x = 0
        for i in ims:
            sheet.paste(i, (x, 0)); x += i.width + 8
        sheet.save(out / f"{v}.jpg", quality=90)
        rows.append(sheet.resize((round(sheet.width * a.scale), round(sheet.height * a.scale)), Image.LANCZOS))
    for k in range(0, len(rows), 4):
        part = rows[k:k + 4]
        W = max(r.width for r in part); H = sum(r.height for r in part) + 8 * (len(part) - 1)
        s = Image.new("RGB", (W, H), (40, 40, 40)); y = 0
        for r in part:
            s.paste(r, (0, y)); y += r.height + 8
        s.save(out / f"sheet_{k // 4 + 1}.jpg", quality=88)
    print(out, len(rows), "rows")


if __name__ == "__main__":
    main()
