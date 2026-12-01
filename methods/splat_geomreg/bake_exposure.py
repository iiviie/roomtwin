"""Bake the training photos' MEAN per-photo exposure (learned with train.py --exposure) into a PLY's colours.

python methods/splat_geomreg/bake_exposure.py <run_dir> [--out <run_dir>/scene_baked.ply]

With --exposure every photo gets its own colour gain g and bias b (render * (1 + g) + b) and the splat colours are
free to settle at any common "canonical" exposure; on room1 that ended ~6-9 % darker (and yellower) than the photos'
average. Applying the mean (g, b) of the training photos makes the exported model render at the average photo
exposure. SH is linear, so: DC' = ((1 + g)(C0 DC + 0.5) + b - 0.5) / C0, higher bands' = (1 + g) * band.
Uses only training-photo parameters (the held-out photo has none), so hold-out evaluation stays fair.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "methods/splat"))
from gsrender import load_ply, save_ply, SH_C0  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    run = Path(a.run)
    e = np.array(json.loads((run / "train.json").read_text())["exposure"], np.float32)
    g, b = e[:, :3].mean(0), e[:, 3:].mean(0)
    gs = load_ply(run / "scene.ply")
    gs["sh0"] = (((1 + g) * (SH_C0 * gs["sh0"] + 0.5) + b - 0.5) / SH_C0).astype(np.float32)
    gs["shN"] = (gs["shN"] * (1 + g)).astype(np.float32)
    out = Path(a.out) if a.out else run / "scene_baked.ply"
    save_ply(out, gs)
    print(out, "gain", g.round(3), "bias", b.round(3))


if __name__ == "__main__":
    main()
