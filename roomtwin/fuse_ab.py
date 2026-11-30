"""A/B runner for roomtwin.fuse variants: python -m roomtwin.fuse_ab <method_dir> [variant ...]
-> <method_dir>/fused_ab/<variant>/ (full outputs + stats.json) and fused_ab/summary.md (one table row per variant).
Wrap in roomtwin/gpulock.py (TSDF + ray casting are memory-heavy on 13 views)."""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

from .fuse import run, VARIANTS


def _g(d, *ks):
    for k in ks:
        if d is None:
            return None
        d = d.get(k) if isinstance(d, dict) else (d[k] if isinstance(d, list) and isinstance(k, int) and k < len(d) else None)
    return d


def row(name, ev, geom):
    r = _g(ev, f"render_{geom}", "mean_holdout" if _g(ev, "holdout") else "mean") or {}
    m = _g(ev, f"metric_{'mesh' if geom == 'textured' else geom}") or {}
    walls = [w for w in (m.get("walls") or []) if w]
    hs = m.get("heights") or {}
    lid = m.get("lid") or {}
    return dict(
        variant=name, geom=geom, hole=r.get("hole_pct"), L1=r.get("L1"), L1g=r.get("L1g"), gradNCC=r.get("gradNCC"), edgeF=r.get("edgeF"),
        floor_sigma=_g(m, "floor", "sigma_cm"), floor_p5_95=_g(m, "floor", "p05_p95_cm"), floor_med=_g(m, "floor", "median_cm"),
        wall_sigma=float(np.mean([w["sigma_cm"] for w in walls])) if walls else None,
        wall_p5_95=float(np.mean([w["p05_p95_cm"] for w in walls])) if walls else None,
        wall_own_sigma=float(np.mean([w.get("own_sigma_cm", np.nan) for w in walls])) if walls else None,
        wall_off_max=float(np.max([abs(w.get("offset_vs_ref_cm", np.nan)) for w in walls])) if walls else None,
        lid_h=lid.get("surface_height_cm"), lid_sigma=_g(lid, "offset_from_triangulated_plane", "sigma_cm"),
        lid_w=lid.get("width_cm"), lid_d=lid.get("depth_cm"),
        desk_br=_g(hs, "desk_top_height_back_right", "median_cm"), desk_fr=_g(hs, "desk_top_height_front_right", "median_cm"),
        ceiling=m.get("ceiling_m"))


COLS = ["variant", "geom", "hole", "L1", "L1g", "gradNCC", "edgeF", "floor_sigma", "floor_p5_95", "wall_sigma", "wall_own_sigma", "wall_off_max",
        "lid_h", "lid_sigma", "lid_w", "lid_d", "desk_fr", "desk_br", "ceiling"]


def fmt(v):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 1 else f"{v:.1f}"
    return str(v)


def table(rows):
    s = "| " + " | ".join(COLS) + " |\n|" + "---|" * len(COLS) + "\n"
    for r in rows:
        s += "| " + " | ".join(fmt(r.get(c)) for c in COLS) + " |\n"
    return s


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    md = Path(argv[0])
    names = argv[1:] or [v for v in VARIANTS if v != "default"]
    base = md / "fused_ab"
    base.mkdir(exist_ok=True)
    summ_p = base / "summary.json"
    rows = json.loads(summ_p.read_text()) if summ_p.exists() else []
    have_raw = any(r["geom"] == "raw" for r in rows)
    for n in names:
        try:
            info = run(md, base / n, variant=n, evaluate=True, raw_baseline=not have_raw)
        except Exception as e:  # keep going
            print(f"[fuse_ab] {n} FAILED: {type(e).__name__}: {e}", flush=True)
            continue
        ev = info.get("eval") or {}
        rows = [r for r in rows if r["variant"] != n]
        if "render_raw" in ev:
            if ev.get("holdout"):
                tag = f"raw union (input, without {','.join(ev['holdout'])})"
                rows = [r for r in rows if r["variant"] != tag]
                rows.append(row(tag, ev, "raw"))
            else:
                rows = [r for r in rows if r["variant"] != "raw union (input)"]
                rows.insert(0, row("raw union (input)", ev, "raw"))
                have_raw = True
        rows.append(row(n, ev, "mesh"))
        if "render_textured" in ev:
            rows.append(row(n, ev, "textured"))
        rows.append(row(n, ev, "points"))
        summ_p.write_text(json.dumps(rows, indent=1, default=float))
        (base / "summary.md").write_text(table(rows))
        print(table(rows), flush=True)


if __name__ == "__main__":
    main()
