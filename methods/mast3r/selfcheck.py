"""Self-check for any recon.npz: reprojection overlays + top-down scatter.

  envs/mast3r/bin/python methods/mast3r/selfcheck.py outputs/room1/mast3r IMG_7280 IMG_7281
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from roomtwin.recon_format import load_recon, camera_centers
from roomtwin.images import load_photos


def reproj_overlay(rec, name, photos, out_png, max_pts=400_000, ds=6):
    i = list(rec["names"]).index(name)
    K, R, t = rec["K"][i], rec["R"][i], rec["t"][i]
    P = rec["points"]; C = rec["colors"]
    if len(P) > max_pts:
        sel = np.random.default_rng(0).choice(len(P), max_pts, replace=False)
        P, C = P[sel], C[sel]
    Xc = P @ R.T + t
    z = Xc[:, 2]
    uv = Xc[:, :2] / np.clip(z[:, None], 1e-9, None) @ K[:2, :2].T + K[:2, 2]
    w, h = int(rec["width"][i]), int(rec["height"][i])
    ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    img = photos[name].load_rgb(max_side=max(w, h) // ds)
    s = img.shape[1] / w
    fig, ax = plt.subplots(1, 3, figsize=(18, 8.5))
    ax[0].imshow(img); ax[0].set_title(f"{name} photo")
    ax[1].imshow(img); ax[1].scatter(uv[ok, 0] * s, uv[ok, 1] * s, c=z[ok], s=(0.3 if ok.sum() > 20000 else 12), cmap="turbo", alpha=(0.35 if ok.sum() > 20000 else 0.9),
                                     vmin=np.percentile(z[ok], 2), vmax=np.percentile(z[ok], 98))
    ax[1].set_title(f"points projected (colour=depth), {ok.sum()} in view")
    # z-buffered render of point colours to compare against the photo
    canvas = np.zeros_like(img); zb = np.full(img.shape[:2], np.inf)
    u = (uv[ok, 0] * s).astype(int).clip(0, img.shape[1] - 1); v = (uv[ok, 1] * s).astype(int).clip(0, img.shape[0] - 1)
    order = np.argsort(-z[ok])
    r = 0 if ok.sum() > 20000 else 2  # splat sparse clouds so they are visible
    for dv in range(-r, r + 1):
        for du in range(-r, r + 1):
            vv = (v[order] + dv).clip(0, img.shape[0] - 1); uu = (u[order] + du).clip(0, img.shape[1] - 1)
            canvas[vv, uu] = C[ok][order]
    ax[2].imshow(canvas); ax[2].set_title("points rendered with their own colours")
    for a in ax: a.set_xlim(0, img.shape[1]); a.set_ylim(img.shape[0], 0); a.axis("off")
    fig.tight_layout(); fig.savefig(out_png, dpi=80); plt.close(fig)
    return int(ok.sum())


def topdown(rec, out_png):
    P = rec["points"].astype(np.float64)
    Ccam = camera_centers(rec["R"], rec["t"])
    # up ~ -(camera y axis) averaged over upright phone shots; camera y axis in world = R[1,:]
    up = -rec["R"][:, 1, :].mean(0); up /= np.linalg.norm(up)
    # refine "up" with the dominant horizontal plane normal? keep simple; then pick horizontal basis by PCA
    a = np.cross(up, [1, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1, 0]); a /= np.linalg.norm(a)
    b = np.cross(up, a)
    lo, hi = np.percentile(P, 1, 0), np.percentile(P, 99, 0)
    keep = np.all((P >= lo) & (P <= hi), 1)
    P = P[keep]; cols = rec["colors"][keep]
    xy = np.stack([P @ a, P @ b], 1); hgt = P @ up
    # rotate horizontal basis so walls align with axes: dominant orientation of xy point gradients via 2D PCA
    ev, evec = np.linalg.eigh(np.cov((xy - xy.mean(0)).T)); xy = (xy - xy.mean(0)) @ evec
    cxy = np.stack([Ccam @ a, Ccam @ b], 1); cxy = (cxy - (np.stack([P @ a, P @ b], 1)).mean(0)) @ evec
    fwd = rec["R"][:, 2, :]; fxy = np.stack([fwd @ a, fwd @ b], 1) @ evec  # camera viewing dirs
    h_lo, h_hi = np.percentile(hgt, [5, 95])
    band = (hgt > h_lo + 0.3 * (h_hi - h_lo)) & (hgt < h_lo + 0.7 * (h_hi - h_lo))
    sub = np.random.default_rng(0).choice(len(xy), min(len(xy), 300_000), replace=False)
    fig, ax = plt.subplots(1, 3, figsize=(21, 7))
    ms = 0.2 if len(sub) > 20000 else 4
    ax[0].scatter(xy[sub, 0], xy[sub, 1], c=cols[sub] / 255, s=ms)
    ax[0].set_title("top-down, all points (true colour)")
    sb = sub[band[sub]]
    ax[1].scatter(xy[sb, 0], xy[sb, 1], c="k", s=ms, alpha=0.3 if ms < 1 else 0.8)
    ax[1].set_title("top-down, mid-height slice (30-70% of height) — walls should be straight lines")
    hb = np.histogram2d(xy[:, 0], xy[:, 1], bins=300)[0]
    ax[2].imshow(np.log1p(hb.T), origin="lower", cmap="magma"); ax[2].set_title("top-down density (log)")
    for k in (0, 1):
        ax[k].scatter(cxy[:, 0], cxy[:, 1], c="r", s=40, marker="o")
        L = 0.15 * np.ptp(xy[:, 0])
        ax[k].quiver(cxy[:, 0], cxy[:, 1], fxy[:, 0] * L, fxy[:, 1] * L, color="r", angles="xy", scale_units="xy", scale=1)
        for n, (x, y) in zip(rec["names"], cxy): ax[k].annotate(str(n)[-4:], (x, y), color="r")
        ax[k].set_aspect("equal")
    fig.tight_layout(); fig.savefig(out_png, dpi=80); plt.close(fig)
    ext = np.percentile(xy, 98, 0) - np.percentile(xy, 2, 0)
    return ext.tolist(), float(h_hi - h_lo)


if __name__ == "__main__":
    d = Path(sys.argv[1]); views = sys.argv[2:] or ["IMG_7280", "IMG_7281"]
    rec = load_recon(d)
    photos = {p.name: p for p in load_photos(ROOT / "data" / "room1" / "images")}
    print("keys:", sorted(rec), "points:", rec["points"].shape, "metric:", rec["metric"])
    for v in views:
        if v in list(rec["names"]):
            print(v, "in-view pts:", reproj_overlay(rec, v, photos, d / f"check_reproj_{v}.png"))
        else:
            print(v, "not registered")
    print("top-down extent (2-98%), height range (5-95%):", topdown(rec, d / "check_topdown.png"))
