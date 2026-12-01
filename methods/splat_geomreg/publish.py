"""Publish a methods/splat_geomreg run in the same layout as <method>/splat/ (scene.ply, scene.splat, stats.json,
preview_*.png).

python methods/splat_geomreg/publish.py <run_dir> --compare <compare out dir> --name <model name in it>
       [--holdout-metrics <compare dir of the hold-out A/B>] [--holdout-name <variant>] [--out outputs/room1/best/splat_geomreg]

The compare dir must hold compare.py's renders + metrics.json for the run's scene.ply (train views + novel views).
"""
from __future__ import annotations
import argparse, json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "methods/splat"))
from convert import to_splat  # noqa: E402
from gsrender import load_ply  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--compare", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--holdout-metrics")
    ap.add_argument("--holdout-name")
    ap.add_argument("--out", default=str(ROOT / "outputs/room1/best/splat_geomreg"))
    a = ap.parse_args(argv)
    run, out, cmp_ = Path(a.run), Path(a.out), Path(a.compare)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(run / "scene.ply", out / "scene.ply")
    data, n = to_splat(load_ply(out / "scene.ply"), 0.02)
    (out / "scene.splat").write_bytes(data)
    tr = json.loads((run / "train.json").read_text())
    m = json.loads((cmp_ / "metrics.json").read_text())[a.name]
    for p in sorted((cmp_ / a.name).glob("novel_*.png")):
        shutil.copyfile(p, out / f"preview_{p.stem[6:]}.png")
    st = dict(
        source_run=str(run), trainer="metalsplat (PyTorch MPS + Metal kernels) via methods/splat_geomreg/train.py",
        frame="metric: metres, floor y=0, +y up (same as metric.ply / cams.json)",
        format=dict(ply="standard 3DGS PLY (INRIA layout: f_dc, f_rest SH3, opacity logit, log scales, rot wxyz)",
                    splat=f"antimatter15 .splat, SH0, {n} splats with opacity >= 0.02"),
        files={f: (out / f).stat().st_size for f in ("scene.ply", "scene.splat")},
        n_splats=m["n_splats"], args=tr["args"], init=tr.get("shell_fill") and {"shell_fill": tr["shell_fill"]},
        init_points=tr.get("init_points"), shell_points=tr.get("shell_points"), train_s=tr.get("train_s"),
        metrics=dict(train=m.get("train"), per_view={k: dict(split=v["split"], psnr=v["psnr"], ssim=v["ssim"])
                                                    for k, v in m["views"].items()}),
        splat_scale=m["splat_scale"], novel_views=m.get("novel"))
    if a.holdout_metrics:
        h = json.loads((Path(a.holdout_metrics) / "metrics.json").read_text())
        st["holdout_experiment"] = {k: dict(holdout=v.get("holdout"), n_splats=v["n_splats"])
                                    for k, v in h.items() if k in (a.holdout_name, "brush_b13_band")}
    (out / "stats.json").write_text(json.dumps(st, indent=1, default=float))
    print(out, n, "splats in .splat;", st["files"])


if __name__ == "__main__":
    main()
