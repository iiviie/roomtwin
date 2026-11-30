"""Depth-based floater carving for sparse-view splats (post-process, trainer-agnostic).

python methods/splat/carve.py <in.ply> <colmap_export_dir> <out.ply> [--min-viol 2] [--rel 0.10] [--abs 0.08]

Brush has no depth supervision, so we use the reconstruction's per-view metric depth maps (exported by
roomtwin.export_colmap into <export>/depth/, TRAIN views only) as free-space evidence: a Gaussian whose centre
lies clearly IN FRONT of the surface a training camera sees at that pixel (z < d_min - max(rel*d_min, abs), with
d_min = 7x7 min-filtered depth so object edges never count) occupies space that camera looked through ->
floater. Pruned if that happens in >= --min-viol views, or in >= half of the views that see it (when >= 1).
--needles additionally removes elongated ray-aligned splats (see needle_mask).
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from scipy.ndimage import minimum_filter

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gsrender import load_ply, save_ply, subset  # noqa: E402


def carve_mask(means, export_dir, rel=0.10, abs_m=0.08, min_viol=2, conf_thr=1.5, opacity=None):
    export_dir = Path(export_dir)
    meta = json.loads((export_dir / "cameras.json").read_text())
    N = len(means)
    viol = np.zeros(N, np.int32)
    seen = np.zeros(N, np.int32)
    for c in meta["views"]:
        if c["split"] != "train":
            continue
        dp = export_dir / "depth" / f"{c['name']}.npy"
        if not dp.exists():
            continue
        d = np.load(dp).astype(np.float32)
        cf = np.load(export_dir / "depth" / f"{c['name']}_conf.npy").astype(np.float32) if \
            (export_dir / "depth" / f"{c['name']}_conf.npy").exists() else np.full_like(d, 10)
        h, w = d.shape
        d = np.where(cf >= conf_thr, d, np.inf)
        dmin = minimum_filter(np.where(np.isfinite(d), d, 1e9), size=7)
        K = np.array(c["K"]); K[0] *= w / c["width"]; K[1] *= h / c["height"]
        pc = means @ np.array(c["R"]).T + np.array(c["t"])
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = K[0, 0] * pc[:, 0] / z + K[0, 2]
            v = K[1, 1] * pc[:, 1] / z + K[1, 2]
        inside = (z > 0.05) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        ii = np.nonzero(inside)[0]
        dm = dmin[v[ii].astype(int), u[ii].astype(int)]
        valid = dm < 1e8
        ii, dm = ii[valid], dm[valid]
        seen[ii] += 1
        bad = z[ii] < dm - np.maximum(rel * dm, abs_m)
        viol[ii[bad]] += 1
    prune = (viol >= min_viol) | ((viol >= 1) & (2 * viol >= seen))
    return ~prune, dict(n=int(N), pruned=int(prune.sum()), unseen=int((seen == 0).sum()))


def needle_mask(g, ratio=6.0, min_len=0.04):
    """Keep-mask that drops 'needles': splats whose longest axis is > min_len (m) and > ratio x the middle axis.
    Sparse-view training grows these along viewing rays (light streaks in the mirror / window in novel views);
    flat discs (thin third axis) are normal surface splats and are kept."""
    s = np.sort(np.exp(g["scales"]), 1)
    bad = (s[:, 2] > min_len) & (s[:, 2] > ratio * s[:, 1])
    return ~bad, dict(n=int(len(s)), pruned=int(bad.sum()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply"); ap.add_argument("export_dir"); ap.add_argument("out")
    ap.add_argument("--rel", type=float, default=0.10)
    ap.add_argument("--abs", type=float, default=0.08)
    ap.add_argument("--min-viol", type=int, default=2)
    ap.add_argument("--needles", action="store_true", help="also drop needle splats (needle_mask)")
    a = ap.parse_args(argv)
    g = load_ply(a.ply)
    keep, info = carve_mask(g["means"], a.export_dir, a.rel, a.abs, a.min_viol)
    if a.needles:
        k2, i2 = needle_mask(g)
        keep &= k2
        info["needles"] = i2["pruned"]
    save_ply(a.out, subset(g, keep))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
