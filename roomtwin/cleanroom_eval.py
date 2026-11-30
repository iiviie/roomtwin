"""Render GLB scenes from the 13 photo poses + 12 novel poses and compare (clean-room A/B).

python -m roomtwin.cleanroom_eval outputs/room1/best --model current=outputs/room1/best/shell/scene.glb \
    --model clean=outputs/room1/best/cleanroom/scene.glb --out outputs/room1/compare/cleanroom [--tag name]

Per photo pose: PSNR / SSIM (grey) on the pixels the model covers, coverage hole % (no surface hit), and
`filled %` = pixels whose texture was not observed in any photo (only for models that ship *_mask textures, see
--mask-model). Contact sheets: photo | model A | model B ... (photo poses) and model A | model B (novel poses).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from skimage.metrics import structural_similarity

from roomtwin.cleanroom_common import GLBRenderer, load_cams, look_at, lens_K, novel_poses


def label(img, text):
    img = img.copy()
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1, cv2.LINE_AA)
    return img


def scores(render, hit, photo):
    m = hit
    if m.sum() < 100:
        return dict(psnr=None, ssim=None, hole_pct=100.0)
    d = (render.astype(np.float32) - photo.astype(np.float32))[m]
    mse = float((d ** 2).mean())
    g1 = cv2.cvtColor(render, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY).astype(np.float32)
    _, S = structural_similarity(g1, g2, data_range=255, full=True, gaussian_weights=True, sigma=1.5)
    return dict(psnr=round(float(10 * np.log10(255 ** 2 / max(mse, 1e-6))), 3), ssim=round(float(S[m].mean()), 4),
                hole_pct=round(100 * float(1 - m.mean()), 3))


def _mode(y, bin_m=0.004):
    if len(y) < 10:
        return None
    h, e = np.histogram(y, bins=np.arange(y.min(), y.max() + bin_m, bin_m))
    k = int(np.argmax(gaussian_filter1d(h.astype(float), 1.0)))
    return round(float((e[k] + e[k + 1]) / 2), 4)


def metric_checks(glb, method_dir):
    """Same measurements on any GLB (metric frame): ceiling / floor height of the shell planes, top surface of
    the MacBook on the purifier (session A spot, origin), MacBook lid on the desk, desk top around it."""
    import trimesh
    T = json.loads((Path(method_dir) / "metric_transform.json").read_text())
    sc = trimesh.load(glb, force="scene")
    out = {}
    furn_c, furn_n = [], []
    for node in sc.graph.nodes_geometry:
        Tm, g = sc.graph[node]
        m = sc.geometry[g]
        V = trimesh.transform_points(np.asarray(m.vertices), Tm)
        F = np.asarray(m.faces)
        name = str(node).lower()
        if name == "ceiling":
            out["ceiling_height_m"] = round(float(np.median(V[:, 1])), 4)
        elif name == "floor":
            out["floor_y_m"] = round(float(np.median(V[:, 1])), 4)
        elif name.startswith(("wall", "backdrop", "floor", "ceiling")):
            continue
        else:
            n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
            a = np.linalg.norm(n, axis=1)
            ok = a > 1e-12
            furn_c.append(V[F[ok]].mean(1))
            furn_n.append(n[ok] / a[ok, None])
    if not furn_c:
        return out
    C = np.concatenate(furn_c)
    N = np.concatenate(furn_n)
    up = np.abs(N[:, 1]) > 0.9                  # either orientation (double-sided meshes)
    L = np.array(T["rulers"]["purifier"]["corners_metric"])
    ctr = L.mean(0)
    r = np.hypot(C[:, 0] - ctr[0], C[:, 2] - ctr[2])
    sel = up & (r < 0.10) & (C[:, 1] > 0.3) & (C[:, 1] < 0.7)
    out["purifier_lid_top_m"] = dict(value=_mode(C[sel, 1]), n=int(sel.sum()), ref=round(float(ctr[1]), 4),
                                     ref_note="triangulated lid corners (metric_transform.json); spec 0.4855")
    D = np.array(T["rulers"]["desk"]["corners_metric"])
    dc = D.mean(0)
    ex, ez = np.ptp(D[:, 0]) / 2, np.ptp(D[:, 2]) / 2
    inl = up & (np.abs(C[:, 0] - dc[0]) < ex - 0.03) & (np.abs(C[:, 2] - dc[2]) < ez - 0.03) & (C[:, 1] > 0.6) & (C[:, 1] < 1.0)
    out["desk_macbook_lid_top_m"] = dict(value=_mode(C[inl, 1]), n=int(inl.sum()), ref=round(float(dc[1]), 4))
    ring = up & (np.abs(C[:, 0] - dc[0]) < ex + 0.30) & (np.abs(C[:, 2] - dc[2]) < ez + 0.30) & \
        ~((np.abs(C[:, 0] - dc[0]) < ex + 0.04) & (np.abs(C[:, 2] - dc[2]) < ez + 0.04)) & (C[:, 1] > 0.6) & (C[:, 1] < 0.95)
    out["desk_top_m"] = dict(value=_mode(C[ring, 1]), n=int(ring.sum()),
                             note="mode of up-facing surface 4-30 cm around the desk MacBook (clutter included)")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method_dir")
    ap.add_argument("--model", action="append", required=True, help="label=path.glb (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=480, help="photo-pose render width (portrait 480x640)")
    ap.add_argument("--novel-width", type=int, default=640)
    ap.add_argument("--ss", type=int, default=2)
    ap.add_argument("--tag", default="eval")
    ap.add_argument("--only", default="", help="comma list of photo/novel names to render")
    ap.add_argument("--metric-only", action="store_true", help="only the metric checks of every --model")
    ap.add_argument("--previews", default=None, help="also save the first model's novel renders here, one jpg each")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "views").mkdir(exist_ok=True)
    metric = {spec.split("=", 1)[0]: metric_checks(spec.split("=", 1)[1], a.method_dir) for spec in a.model}
    print(json.dumps(metric, indent=1), flush=True)
    if a.metric_only:
        (out / f"{a.tag}_metric.json").write_text(json.dumps(metric, indent=1))
        return
    cams = load_cams(a.method_dir)
    models = []
    for spec in a.model:
        lab, path = spec.split("=", 1)
        t0 = time.time()
        models.append((lab, GLBRenderer(path)))
        print(f"[eval] loaded {lab}: {path} ({models[-1][1].n_tris} tris, {time.time() - t0:.1f} s)", flush=True)
    only = set(x for x in a.only.split(",") if x)
    res = dict(models={lab: dict(tris=r.n_tris) for lab, r in models}, metric=metric, photo={}, novel={})
    for c in cams:
        if only and c.name not in only:
            continue
        w = a.width if c.width < c.height else int(a.width * 4 / 3)
        h = int(round(w * c.height / c.width))
        photo, _ = c.image(1600)
        photo = cv2.resize(photo, (w, h), interpolation=cv2.INTER_AREA)
        K = c.K_at(w, h)
        row = [label(photo, c.name)]
        res["photo"][c.name] = {}
        for lab, r in models:
            rgb, z, hit, _ = r.render(K, c.R, c.t, w, h, ss=a.ss, bg=(255, 0, 255))
            sc = scores(rgb, hit, photo)
            sn = r.last_seen
            sc["synth_pct"] = round(100 * float((sn == 0).sum() / max((sn >= 0).sum(), 1)), 2) if (sn >= 0).any() else None
            res["photo"][c.name][lab] = sc
            row.append(label(rgb, f"{lab} psnr {sc['psnr']} ssim {sc['ssim']}"))
        sheet = np.concatenate(row, 1)
        cv2.imwrite(str(out / "views" / f"{a.tag}_{c.name}.jpg"), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"[eval] {c.name}: " + "  ".join(f"{k} {v}" for k, v in res["photo"][c.name].items()), flush=True)
    W, H = a.novel_width, a.novel_width * 9 // 16
    K = lens_K(W, H)
    for name, p in novel_poses().items():
        if only and name not in only:
            continue
        R, t = look_at(p["eye"], p["target"])
        row = []
        res["novel"][name] = {}
        for lab, r in models:
            rgb, z, hit, _ = r.render(K, R, t, W, H, ss=a.ss, bg=(255, 0, 255))
            sn = r.last_seen
            res["novel"][name][lab] = dict(hole_pct=round(100 * float(1 - hit.mean()), 3),
                                           synth_pct=round(100 * float((sn == 0).sum() / max((sn >= 0).sum(), 1)), 2)
                                           if (sn >= 0).any() else None)
            if a.previews and lab == models[0][0]:
                Path(a.previews).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(Path(a.previews) / f"{name}.jpg"), rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            row.append(label(rgb, f"{lab}: {name}"))
        sheet = np.concatenate(row, 1)
        cv2.imwrite(str(out / "views" / f"{a.tag}_novel_{name}.jpg"), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    # means
    summ = {}
    for lab, _ in models:
        ps = [v[lab] for v in res["photo"].values()]
        if ps:
            summ[lab] = dict(psnr=round(float(np.mean([p["psnr"] for p in ps if p["psnr"] is not None])), 3),
                             ssim=round(float(np.mean([p["ssim"] for p in ps if p["ssim"] is not None])), 4),
                             hole_pct=round(float(np.mean([p["hole_pct"] for p in ps])), 3))
        nv = [v[lab]["hole_pct"] for v in res["novel"].values()]
        if nv:
            summ.setdefault(lab, {})["novel_hole_pct"] = round(float(np.mean(nv)), 3)
        for kind in ("photo", "novel"):
            sp = [v[lab].get("synth_pct") for v in res[kind].values() if v[lab].get("synth_pct") is not None]
            if sp:
                summ.setdefault(lab, {})[f"{kind}_synth_pct"] = round(float(np.mean(sp)), 2)
    res["mean"] = summ
    (out / f"{a.tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(summ, indent=1))
    # one overview sheet per kind (downscaled)
    for kind, pat in (("photo", f"{a.tag}_IMG_*.jpg"), ("novel", f"{a.tag}_novel_*.jpg")):
        fs = sorted((out / "views").glob(pat))
        if not fs:
            continue
        ims = [cv2.imread(str(f)) for f in fs]
        tw = 1500
        ims = [cv2.resize(i, (tw, int(i.shape[0] * tw / i.shape[1])), interpolation=cv2.INTER_AREA) for i in ims]
        cv2.imwrite(str(out / f"{a.tag}_sheet_{kind}.jpg"), np.concatenate(ims, 0), [cv2.IMWRITE_JPEG_QUALITY, 80])


if __name__ == "__main__":
    main()
