"""Collect methods/splat/train.py runs into a markdown A/B table, and publish one run as the method's splat.

python methods/splat/report.py outputs/room1/mast3r outputs/room1/best            # print the A/B table
python methods/splat/report.py outputs/room1/best --publish <run> [--post needles]  # -> <method>/splat/scene.ply ...

--publish writes <method_dir>/splat/:
  scene.ply        standard 3DGS PLY (SH3, metric frame: metres, floor y=0, +y up), post-processed variant if --post
  scene_raw.ply    the unprocessed Brush export (if --post given)
  scene.splat      antimatter15 .splat (SH0, 32 B/splat) of scene.ply
  stats.json       the run's stats + provenance
  preview_*.png    novel-view renders of scene.ply
"""
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))


def fmt(e, split, k, nd):
    v = (e or {}).get(split, {}).get(k)
    return "–" if v is None else f"{v:.{nd}f}"


def rows(method_dir):
    out = []
    for sp in sorted(Path(method_dir).glob("splat/runs/*/stats.json"), key=lambda p: p.stat().st_mtime):
        s = json.loads(sp.read_text())
        variants = [("", s["eval"], None)] + [(f"+{k}", v["eval"], v["pruned"]) for k, v in s.get("post", {}).items()]
        for suffix, e, pr in variants:
            out.append("| " + " | ".join([
                f"{Path(method_dir).name}/{s['name']}{suffix}", str(s["n_train_views"]), ",".join(s.get("holdout", [])) or "–",
                s.get("cloud", "metric") + f" ({s['init_points'] // 1000}k)", s.get("brush_args") or "default",
                str(s.get("steps")) if s.get("train_s") else "0", f"{s.get('train_s', 0) / 60:.1f}",
                f"{e['n_splats'] // 1000}k", fmt(e, "train", "psnr", 2), fmt(e, "train", "ssim", 3),
                fmt(e, "holdout", "psnr", 2), fmt(e, "holdout", "ssim", 3), fmt(e, "holdout", "psnr_covered", 2),
                f"{e['lid_height_m_median']:.3f}" if e.get("lid_height_m_median") else "–"]) + " |")
    return out


HEADER = ("| run | train views | held out | init cloud | brush args | steps | train min | splats | train PSNR | train SSIM "
          "| held-out PSNR | held-out SSIM | held-out PSNR (covered px) | lid height m (true 0.485–0.49) |\n"
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")


def publish(method_dir, run, post=None):
    from gsrender import load_ply
    from convert import to_splat
    from evaluate import evaluate
    md = Path(method_dir)
    rd = md / "splat" / "runs" / run
    st = json.loads((rd / "stats.json").read_text())
    dst = md / "splat"
    raw = (rd / "scene.ply").resolve()
    src = rd / f"scene_{post.replace('+', '_')}.ply" if post else raw
    shutil.copyfile(src, dst / "scene.ply")
    if post:
        shutil.copyfile(raw, dst / "scene_raw.ply")
    data, n = to_splat(load_ply(dst / "scene.ply"), min_opacity=0.02)
    (dst / "scene.splat").write_bytes(data)
    ev = evaluate(dst / "scene.ply", rd / "data", dst / "eval", device="cpu", novel=True, save_imgs=False,
                  lid_views={f"IMG_{i}" for i in range(7280, 7286)})
    for p in (dst / "eval").glob("novel_*.png"):
        shutil.copyfile(p, dst / f"preview_{p.stem[6:]}.png")
    stats = dict(
        source_run=run, post=post, trainer=st["trainer"], frame="metric: metres, floor y=0, +y up (same as metric.ply / cams.json)",
        format=dict(ply="standard 3DGS PLY (INRIA layout: f_dc, f_rest SH3, opacity logit, log scales, rot wxyz)",
                    splat=f"antimatter15 .splat, SH0, {n} splats with opacity >= 0.02"),
        files={f.name: f.stat().st_size for f in sorted(dst.glob("scene*"))},
        n_splats=ev["n_splats"], train_views=st["n_train_views"], holdout=st.get("holdout"),
        brush_args=st.get("brush_args"), steps=st.get("steps"), train_s=st.get("train_s"), init_points=st.get("init_points"),
        metrics=dict(train=ev.get("train"), holdout=ev.get("holdout"),
                     per_view={k: {kk: v[kk] for kk in ("split", "psnr", "ssim")} for k, v in ev["views"].items()}),
        lid_height_m=ev["lid_height_m_median"], splat_scale=ev.get("splat_scale"), novel_views=ev.get("novel"))
    (dst / "stats.json").write_text(json.dumps(stats, indent=1))
    return dst, stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method_dirs", nargs="+")
    ap.add_argument("--publish")
    ap.add_argument("--post")
    a = ap.parse_args(argv)
    if a.publish:
        dst, st = publish(a.method_dirs[0], a.publish, a.post)
        print(dst, json.dumps({k: st[k] for k in ("n_splats", "lid_height_m", "files")}))
        return
    print(HEADER)
    for md in a.method_dirs:
        print("\n".join(rows(md)))


if __name__ == "__main__":
    main()
