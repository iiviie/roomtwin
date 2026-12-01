"""Apples-to-apples comparison of 3DGS PLYs: held-out / train PSNR, SSIM, LPIPS + 8 novel views + contact sheet.

python methods/splat_geomreg/compare.py --data <colmap export dir> --out <dir> name1=a.ply name2=b.ply ...
       [--device cpu|mps] [--scale 0.5] [--no-novel] [--lpips-train]

Every model is rendered with the same independent rasteriser (methods/splat/gsrender.py, the one evaluate.py uses)
from the export's cameras at --scale (0.5 -> 600x800, as docs/splats.md), full frame, black background.
PSNR/SSIM exactly as evaluate.py; LPIPS (AlexNet, lpips 0.1.4 from envs/lpips) on the same images.
Novel views: evaluate.py's 4 planning viewpoints + 4 "room centre -> wall" views, 1280x720, 26 mm-equiv lens.
Writes <out>/metrics.json, <out>/<name>/<view>.png and <out>/contact_*.jpg (first model vs each other model).
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "methods/splat")); sys.path.insert(0, str(ROOT / "envs/lpips"))
from gsrender import Renderer, load_ply, psnr, ssim, look_at  # noqa: E402
from evaluate import NOVEL, lens_K, to_u8, splat_scale_check  # noqa: E402

# room1, metric frame: eye near the room centre (purifier at the origin), looking at each of the 4 main walls
EXTRA = {
    "centre_to_desk_wall": dict(eye=(0.20, 1.40, -0.10), target=(0.20, 1.10, -1.75)),
    "centre_to_door_wall": dict(eye=(0.20, 1.55, -0.10), target=(2.20, 1.10, -0.10)),
    "centre_to_bed_wall":  dict(eye=(0.20, 1.25, -0.10), target=(0.20, 1.00, 1.35)),
    "centre_to_window_wall": dict(eye=(0.20, 1.60, -0.10), target=(-2.80, 1.10, 0.55)),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--no-novel", action="store_true")
    ap.add_argument("--lpips-train", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((Path(a.data) / "cameras.json").read_text())
    import lpips
    lp = lpips.LPIPS(net="alex", verbose=False)
    res = json.loads((out / "metrics.json").read_text()) if (out / "metrics.json").exists() else {}
    names = []
    for spec in a.models:
        name, ply = spec.split("=", 1)
        names.append(name)
        t0 = time.time()
        g = load_ply(ply)
        r = Renderer(g, a.device)
        d = (out / name); d.mkdir(exist_ok=True)
        R = dict(ply=ply, n_splats=int(len(g["means"])), splat_scale=splat_scale_check(g), views={})
        for c in meta["views"]:
            W, H = round(c["width"] * a.scale), round(c["height"] * a.scale)
            K = np.array(c["K"]); K[0] *= W / c["width"]; K[1] *= H / c["height"]
            o = r.render(K, c["R"], c["t"], W, H)
            gt = np.asarray(Image.open(Path(a.data) / c["image"]).convert("RGB").resize((W, H), Image.LANCZOS)) / 255.0
            v = dict(split=c["split"], psnr=psnr(o["rgb"], gt), ssim=ssim(o["rgb"], gt),
                     psnr_covered=psnr(o["rgb"], gt, o["alpha"] > 0.5), coverage=float((o["alpha"] > 0.5).mean()))
            if c["split"] == "holdout" or a.lpips_train:
                with torch.no_grad():
                    tt = lambda x: torch.tensor(np.clip(x, 0, 1), dtype=torch.float32).permute(2, 0, 1)[None] * 2 - 1
                    v["lpips"] = float(lp(tt(o["rgb"]), tt(gt)))
            if c["split"] == "holdout":
                Image.fromarray(to_u8(o["rgb"])).save(d / f"holdout_{c['name']}.png")
                Image.fromarray(to_u8(gt)).save(out / f"photo_{c['name']}.png")
            R["views"][c["name"]] = v
        for split in ("train", "holdout"):
            vs = [v for v in R["views"].values() if v["split"] == split]
            if vs:
                R[split] = {k: float(np.mean([v[k] for v in vs if k in v])) for k in
                            ("psnr", "ssim", "psnr_covered", "coverage", "lpips") if any(k in v for v in vs)}
        if not a.no_novel:
            Wn, Hn = 1280, 720
            Kn = lens_K(Wn, Hn)
            R["novel"] = {}
            for vn, cam in {**NOVEL, **EXTRA}.items():
                Rm, t = look_at(cam["eye"], cam["target"])
                o = r.render(Kn, Rm, t, Wn, Hn)
                Image.fromarray(to_u8(o["rgb"])).save(d / f"novel_{vn}.png")
                R["novel"][vn] = dict(coverage=float((o["alpha"] > 0.5).mean()))
        R["eval_s"] = round(time.time() - t0, 1)
        res[name] = R
        print(name, {k: R.get(k) for k in ("train", "holdout", "n_splats")}, R["splat_scale"], flush=True)
        (out / "metrics.json").write_text(json.dumps(res, indent=1))
        del r
    if not a.no_novel and len(names) > 1:
        base = names[0]
        views = list({**NOVEL, **EXTRA})
        for other in names[1:]:
            tiles = []
            for vn in views:
                row = []
                for n in (base, other):
                    im = Image.open(out / n / f"novel_{vn}.png").resize((640, 360), Image.LANCZOS)
                    dr = ImageDraw.Draw(im); dr.rectangle([0, 0, 640, 18], fill=(0, 0, 0))
                    dr.text((4, 3), f"{n} | {vn}", fill=(255, 255, 0))
                    row.append(np.asarray(im))
                tiles.append(np.concatenate(row, 1))
            Image.fromarray(np.concatenate(tiles, 0)).save(out / f"contact_{base}_vs_{other}.jpg", quality=88)


if __name__ == "__main__":
    main()
