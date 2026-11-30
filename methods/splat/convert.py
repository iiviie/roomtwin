"""Convert a standard 3DGS PLY to the compact antimatter15 `.splat` format (32 B/splat, SH degree 0).

python methods/splat/convert.py scene.ply scene.splat [--min-opacity 0.02]

Layout per splat (little endian): position f32x3, scale f32x3 (linear, metres), RGBA u8x4
(colour = 0.5 + SH_C0 * f_dc, alpha = sigmoid(opacity)), rotation u8x4 (normalised quaternion w,x,y,z * 128 + 128).
Sorted by descending opacity * volume, as the reference converter does. Loads in @mkkellogg/gaussian-splats-3d,
Spark, antimatter15/splat, SuperSplat. Coordinates are copied verbatim -> stays in the roomtwin metric frame
(metres, floor y=0, +y up). View-dependent colour (SH 1-3) is dropped; use scene.ply for full quality.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gsrender import load_ply, SH_C0  # noqa: E402


def to_splat(g, min_opacity=0.0):
    op = 1 / (1 + np.exp(-g["opacity"]))
    sc = np.exp(g["scales"])
    keep = op >= min_opacity
    order = np.argsort(-(op * sc.prod(1))[keep])
    idx = np.nonzero(keep)[0][order]
    n = len(idx)
    buf = np.zeros(n, dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])
    buf["p"] = g["means"][idx]
    buf["s"] = sc[idx]
    rgb = np.clip((0.5 + SH_C0 * g["sh0"][idx]) * 255, 0, 255)
    buf["c"] = np.concatenate([rgb, np.clip(op[idx] * 255, 0, 255)[:, None]], 1).round().astype(np.uint8)
    q = g["quats"][idx]
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    buf["r"] = np.clip(q * 128 + 128, 0, 255).astype(np.uint8)
    return buf.tobytes(), n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply"); ap.add_argument("out")
    ap.add_argument("--min-opacity", type=float, default=0.02)
    a = ap.parse_args(argv)
    data, n = to_splat(load_ply(a.ply), a.min_opacity)
    Path(a.out).write_bytes(data)
    print(f"{a.out}: {n} splats, {len(data) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
