"""Self-check for monodepth outputs: depth visualisations + per-view depth ratio vs a multi-view metric recon.

  envs/monodepth/bin/python methods/monodepth/check.py --model depthpro [--ref outputs/room1/mapanything]

Writes outputs/<scene>/monodepth_<model>/check_depths.png and check_stats.json.
Ratio = median(mono depth / ref depth) over pixels valid in both (ref depth maps are MapAnything's model-res maps,
mapped to full-res via meta.json preprocessing then to mono-res).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from roomtwin.images import load_photos  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="room1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", nargs="*", default=None)
    a = ap.parse_args()
    d = ROOT / "outputs" / a.scene / f"monodepth_{a.model}"
    z = np.load(d / "depths.npz")
    photos = load_photos(ROOT / "data" / a.scene / "images")
    refs = a.ref or [str(ROOT / "outputs" / a.scene / m) for m in ("mapanything", "mapanything_K")
                     if (ROOT / "outputs" / a.scene / m / "recon.npz").exists()]
    stats = {}
    fig, ax = plt.subplots(2, len(photos), figsize=(3.2 * len(photos), 9))
    for j, p in enumerate(photos):
        n = p.name
        dep = z[f"depth_{n}"]; s = float(z[f"scale_{n}"])
        ax[0, j].imshow(p.load_rgb(max_side=600)); ax[0, j].set_title(n); ax[0, j].axis("off")
        v = dep[dep > 0]
        im = ax[1, j].imshow(np.where(dep > 0, dep, np.nan), cmap="turbo", vmin=np.percentile(v, 2), vmax=np.percentile(v, 98))
        ax[1, j].set_title(f"f {float(z[f'focal_{n}']):.0f} / exif {float(z[f'focal_exif_{n}']):.0f}", fontsize=9)
        ax[1, j].axis("off"); plt.colorbar(im, ax=ax[1, j], fraction=0.04)
        st = dict(focal_pred=float(z[f"focal_{n}"]), focal_exif=float(z[f"focal_exif_{n}"]),
                  depth_p5_p50_p95=[float(x) for x in np.percentile(v, [5, 50, 95])])
        for ref in refs:
            rr = np.load(Path(ref) / "recon.npz"); meta = json.loads((Path(ref) / "meta.json").read_text())
            names = [str(x) for x in rr["names"]]; i = names.index(n)
            pre = meta["preprocessing"][i]
            rd = rr[f"depth_{n}"]
            Ht, Wt = rd.shape
            vv, uu = np.mgrid[0:Ht, 0:Wt]
            xf = (uu + 0.5 + pre["ox"]) / pre["sx"]; yf = (vv + 0.5 + pre["oy"]) / pre["sy"]
            um = np.clip((xf / s).astype(int), 0, dep.shape[1] - 1); vm = np.clip((yf / s).astype(int), 0, dep.shape[0] - 1)
            md = dep[vm, um]; mde = z[f"depth_exif_{n}"][vm, um]
            ok = (rd > 0) & (md > 0) & np.isfinite(md)
            oke = (rd > 0) & (mde > 0) & np.isfinite(mde)
            st[f"ratio_vs_{Path(ref).name}"] = float(np.median(md[ok] / rd[ok]))
            st[f"ratio_exif_vs_{Path(ref).name}"] = float(np.median(mde[oke] / rd[oke]))
        stats[n] = st
    plt.tight_layout(); plt.savefig(d / "check_depths.png", dpi=70); plt.close()
    (d / "check_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
