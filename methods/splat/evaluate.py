"""Evaluate a 3DGS scene.ply against the exported (metric) cameras + render novel viewpoints.

python methods/splat/evaluate.py <scene.ply> <colmap_export_dir> [--out DIR] [--scale 0.5] [--device mps|cpu] [--novel]

- every view in <export>/cameras.json (train + holdout) is rendered at its exported resolution x --scale and
  compared with the photo: PSNR / SSIM (full frame, black background) + PSNR on covered pixels (alpha > 0.5).
- --novel renders room1 planning viewpoints (metric frame: floor y=0, +y up) at a 1x (26 mm-equiv) 16:9 lens.
- scale check: rendered depth at the MacBook-lid centre in every view, unprojected -> height above floor
  (truth ~0.49 m from metric_transform.json lid height).
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gsrender import Renderer, load_ply, psnr, ssim, look_at  # noqa: E402

# 26 mm-equivalent on the iPhone 4:3 frame cropped to 16:9 (same convention as viewer/main.js): long side 34.62 mm
LONG_SIDE_MM = float(np.hypot(36, 24) * 0.8)

# room1 planning viewpoints in the metric frame (desk/monitor ~(-0.27, 1.1, -1.75), wardrobe ~(-2.4, 1.1, -0.3),
# purifier+MacBook at the origin, door ~(1.9, *, 0.9), mattress ~(2.3, *, -1.0)).
NOVEL = {
    "centre_to_desk":     dict(eye=(0.10, 1.40, 0.30), target=(-0.27, 1.00, -1.75)),
    "centre_to_wardrobe": dict(eye=(0.60, 1.40, 0.10), target=(-2.40, 1.10, -0.30)),
    "desk_to_room":       dict(eye=(-0.30, 1.25, -1.20), target=(1.60, 0.80, 0.90)),
    "door_overview":      dict(eye=(1.70, 1.80, 1.10), target=(-0.80, 0.70, -1.00)),
}


def lens_K(W, H, f35=26.0):
    f = W * f35 / LONG_SIDE_MM if W >= H else H * f35 / LONG_SIDE_MM
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])


def to_u8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def splat_scale_check(g, lid=(0.0, 0.485, 0.0), r=0.08):
    """Metric-frame sanity from the splat centres themselves: MacBook-lid top (opaque splats within r of the lid
    centre, 0.3-0.7 m high -> 90th percentile height) and floor (opaque splats below 0.1 m -> median height)."""
    m = g["means"]; op = 1 / (1 + np.exp(-g["opacity"]))
    near = (np.hypot(m[:, 0] - lid[0], m[:, 2] - lid[2]) < r) & (m[:, 1] > 0.3) & (m[:, 1] < 0.7) & (op > 0.3)
    flo = (np.abs(m[:, 1]) < 0.1) & (op > 0.3)
    return dict(lid_top_m=float(np.percentile(m[near, 1], 90)) if near.sum() > 20 else None, lid_n=int(near.sum()),
                floor_median_y_m=float(np.median(m[flo, 1])) if flo.any() else None,
                bbox_p1_p99=np.percentile(m, [1, 99], 0).round(3).tolist())


def evaluate(ply, export_dir, out=None, scale=0.5, device=None, novel=False, lid_xyz=(0.0, 0.49, 0.0), save_imgs=True,
             lid_views=None):
    """lid_views: views in which the MacBook sits at lid_xyz (room1: session A only; it moved in session B)."""
    export_dir = Path(export_dir)
    meta = json.loads((export_dir / "cameras.json").read_text())
    g = load_ply(ply)
    r = Renderer(g, device)
    out = Path(out) if out else Path(ply).parent / "eval"
    out.mkdir(parents=True, exist_ok=True)
    res = dict(ply=str(ply), n_splats=int(len(g["means"])), scale=scale, views={}, splat_scale=splat_scale_check(g))
    lid = np.asarray(lid_xyz, float)
    for c in meta["views"]:
        W, H = round(c["width"] * scale), round(c["height"] * scale)
        K = np.array(c["K"]); K[0] *= W / c["width"]; K[1] *= H / c["height"]
        t0 = time.time()
        o = r.render(K, c["R"], c["t"], W, H)
        gt = np.asarray(Image.open(export_dir / c["image"]).convert("RGB").resize((W, H), Image.LANCZOS)) / 255.0
        cov = o["alpha"] > 0.5
        # scale check: depth at the lid centre pixel -> 3D -> height
        R, t = np.array(c["R"]), np.array(c["t"])
        pc = R @ lid + t
        uv = (K @ pc)[:2] / pc[2]
        lid_h = None
        if (lid_views is None or c["name"] in lid_views) and pc[2] > 0 and 0 <= uv[0] < W and 0 <= uv[1] < H:
            ui, vi = int(uv[0]), int(uv[1])
            d = float(np.median(o["depth"][max(vi - 2, 0):vi + 3, max(ui - 2, 0):ui + 3]))
            X = R.T @ (np.linalg.inv(K) @ np.array([uv[0], uv[1], 1.0]) * d - t)
            lid_h = float(X[1])
        res["views"][c["name"]] = dict(split=c["split"], psnr=psnr(o["rgb"], gt), ssim=ssim(o["rgb"], gt),
                                       psnr_covered=psnr(o["rgb"], gt, cov), coverage=float(cov.mean()),
                                       lid_height_m=lid_h, render_s=round(time.time() - t0, 2))
        if save_imgs:
            Image.fromarray(np.concatenate([to_u8(o["rgb"]), to_u8(gt)], 1)).save(out / f"{c['split']}_{c['name']}.jpg", quality=90)
    for split in ("train", "holdout"):
        vs = [v for v in res["views"].values() if v["split"] == split]
        if vs:
            res[split] = {k: float(np.mean([v[k] for v in vs])) for k in ("psnr", "ssim", "psnr_covered", "coverage")}
    lh = [v["lid_height_m"] for v in res["views"].values() if v["lid_height_m"] is not None]
    res["lid_height_m_median"] = float(np.median(lh)) if lh else None
    if novel:
        res["novel"] = {}
        W, H = 1280, 720
        K = lens_K(W, H)
        for name, cam in NOVEL.items():
            R, t = look_at(cam["eye"], cam["target"])
            o = r.render(K, R, t, W, H)
            Image.fromarray(to_u8(o["rgb"])).save(out / f"novel_{name}.png")
            res["novel"][name] = dict(eye=cam["eye"], target=cam["target"], coverage=float((o["alpha"] > 0.5).mean()))
    (out / "eval.json").write_text(json.dumps(res, indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply")
    ap.add_argument("export_dir")
    ap.add_argument("--out")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--device")
    ap.add_argument("--novel", action="store_true")
    a = ap.parse_args(argv)
    res = evaluate(a.ply, a.export_dir, a.out, a.scale, a.device, a.novel)
    for n, v in res["views"].items():
        print(f"{n:10s} {v['split']:8s} PSNR {v['psnr']:.2f} SSIM {v['ssim']:.3f} PSNRcov {v['psnr_covered']:.2f} "
              f"cov {v['coverage']:.2f} lid_h {v['lid_height_m']}")
    print({k: res.get(k) for k in ("train", "holdout", "lid_height_m_median", "n_splats")})


if __name__ == "__main__":
    main()
