"""Export a method's cameras (+ downscaled photos) in the viewer's metric frame.

python -m roomtwin.export_viewer outputs/room1/<method> [--images data/room1/images] [--max-side 1600]
Writes <method_dir>/cams.json and <method_dir>/viewer_imgs/*.jpg next to metric.ply.

metric_transform.json: x_metric = s * Rm @ x_recon + tm. A recon camera x_cam = Rc x_recon + tc becomes
x_cam' = Rc Rm^T x_metric + (s tc - Rc Rm^T tm)  (camera coords scaled by s; projection unchanged).
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from roomtwin.recon_format import load_recon


def export(method_dir, images="data/room1/images", max_side=1600):
    md = Path(method_dir)
    rec = load_recon(md)
    T = json.loads((md / "metric_transform.json").read_text())
    s, Rm, tm = float(T["scale"]), np.array(T["R"]), np.array(T["t"])
    (md / "viewer_imgs").mkdir(exist_ok=True)
    cams = []
    for i, name in enumerate(rec["names"]):
        name = str(name)
        Rc, tc = rec["R"][i], rec["t"][i]
        R = Rc @ Rm.T
        t = s * tc - R @ tm
        src = next(Path(images).glob(f"{name}.*"))
        im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
        im.thumbnail((max_side, max_side), Image.LANCZOS)
        im.save(md / "viewer_imgs" / f"{name}.jpg", quality=85)
        cams.append(dict(name=name, image_url=f"viewer_imgs/{name}.jpg", K=rec["K"][i].tolist(),
                         width=int(rec["width"][i]), height=int(rec["height"][i]), R=R.tolist(), t=t.tolist()))
    (md / "cams.json").write_text(json.dumps(cams, indent=1))
    return md / "cams.json"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("method_dirs", nargs="+")
    ap.add_argument("--images", default="data/room1/images")
    ap.add_argument("--max-side", type=int, default=1600)
    a = ap.parse_args(argv)
    for d in a.method_dirs:
        print(export(d, a.images, a.max_side))


if __name__ == "__main__":
    main()
