"""Self-check for a recon.npz: reprojection overlays, top-down scatter, metric sanity numbers.

  envs/mapanything/bin/python methods/mapanything/check.py outputs/room1/mapanything [--views IMG_7280 IMG_7283]

Overlay: points from the OTHER views are projected into view i with its K,R,t (full res) and drawn with their own
colours next to the photo; if poses/intrinsics are right the projected cloud looks like the photo.
Gravity: 'up' = -mean camera y-axis (phone held roughly upright), refined by the dominant horizontal plane normal.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from roomtwin.recon_format import load_recon, camera_centers  # noqa: E402
from roomtwin.images import load_photos  # noqa: E402


def up_vector(R, P):
    up = -R[:, 1, :].mean(0); up /= np.linalg.norm(up)
    # refine: histogram of heights; floor/ceiling are big planes orthogonal to up -> pick normal maximising peakiness
    best, best_score = up, -1
    rng = np.random.default_rng(0)
    Q = P[rng.choice(len(P), min(len(P), 200_000), replace=False)]
    for _ in range(400):
        d = up + rng.normal(scale=0.12, size=3); d /= np.linalg.norm(d)
        if d @ up < 0.95:
            continue
        h = Q @ d
        hist, _ = np.histogram(h, bins=300)
        score = np.sort(hist)[-3:].sum()
        if score > best_score:
            best, best_score = d, score
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recon_dir")
    ap.add_argument("--views", nargs="*", default=None)
    ap.add_argument("--scene", default="room1")
    a = ap.parse_args()
    d = Path(a.recon_dir)
    r = load_recon(d)
    names = [str(n) for n in r["names"]]
    P, Cc = r["points"].astype(np.float64), r["colors"]
    K, R, t = r["K"], r["R"], r["t"]
    centers = camera_centers(R, t)
    photos = {p.name: p for p in load_photos(ROOT / "data" / a.scene / "images")}
    views = a.views or [names[0], names[len(names) // 2]]

    # reprojection overlays
    for vn in views:
        i = names.index(vn)
        W, H = int(r["width"][i]), int(r["height"][i])
        img = photos[vn].load_rgb(max_side=1024)
        s = img.shape[1] / W
        Xc = P @ R[i].T + t[i]
        z = Xc[:, 2]
        front = z > 0.05
        uv = (Xc[front] @ K[i].T)
        uv = uv[:, :2] / uv[:, 2:3] * s
        col = Cc[front]
        inb = (uv[:, 0] >= 0) & (uv[:, 0] < img.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < img.shape[0])
        uv, col, zz = uv[inb], col[inb], z[front][inb]
        # painter splat (far first)
        canvas = np.zeros_like(img)
        ui, vi = uv[:, 0].astype(int), uv[:, 1].astype(int)
        order = np.argsort(-zz)
        canvas[vi[order], ui[order]] = col[order]
        # stricter: points ONLY from other views (unprojected from their depth maps), coloured by depth error proxy
        other = None
        if all(f"depth_{n}" in r and f"depthK_{n}" in r for n in names):
            canvas2 = np.zeros_like(img); cnt = 0
            for j, nj in enumerate(names):
                if j == i:
                    continue
                dj = r[f"depth_{nj}"]; Kj = r[f"depthK_{nj}"]
                vv, uu = np.nonzero(dj > 0)
                zj = dj[vv, uu]
                Xcj = np.stack([(uu - Kj[0, 2]) / Kj[0, 0] * zj, (vv - Kj[1, 2]) / Kj[1, 1] * zj, zj], 1)
                Xw = (Xcj - t[j]) @ R[j]  # R^T (x - t)
                Xi = Xw @ R[i].T + t[i]
                f = Xi[:, 2] > 0.05
                q = Xi[f] @ K[i].T; q = q[:, :2] / q[:, 2:3] * s
                ib = (q[:, 0] >= 0) & (q[:, 0] < img.shape[1]) & (q[:, 1] >= 0) & (q[:, 1] < img.shape[0])
                photo_j = photos[nj].load_rgb(max_side=600)
                hj, wj = dj.shape
                cj = np.asarray(Image.fromarray(photo_j).resize((wj, hj)))[vv, uu][f][ib]  # approx colour (ignores crop)
                o = np.argsort(-Xi[f][ib][:, 2])
                canvas2[q[ib][o, 1].astype(int), q[ib][o, 0].astype(int)] = cj[o]; cnt += ib.sum()
            other = (canvas2, cnt)
        fig, ax = plt.subplots(1, 4 if other else 3, figsize=(20 if other else 15, 6.5))
        if other:
            ax[3].imshow(other[0]); ax[3].contour(np.hypot(*np.gradient(np.asarray(Image.fromarray(img).convert("L"), np.float32))) > 40,
                                                levels=[0.5], colors="red", linewidths=0.3)
            ax[3].set_title(f"OTHER views only ({other[1]} pts) + photo edges")
        ax[0].imshow(img); ax[0].set_title(f"{vn} photo")
        ax[1].imshow(canvas); ax[1].set_title(f"all points projected ({inb.sum()} in frame)")
        blend = (0.5 * img + 0.5 * np.where(canvas.sum(-1, keepdims=True) > 0, canvas, img)).astype(np.uint8)
        ax[2].imshow(blend)
        # edge overlay of photo onto projection for alignment check
        g = np.asarray(Image.fromarray(img).convert("L"), np.float32)
        gy, gx = np.gradient(g); e = np.hypot(gx, gy) > 40
        ax[2].imshow(np.ma.masked_where(~e, e), cmap="autumn", alpha=0.8)
        ax[2].set_title("blend + photo edges (red)")
        for x in ax:
            x.axis("off")
        plt.tight_layout(); plt.savefig(d / f"check_reproj_{vn}.png", dpi=80); plt.close()

    # gravity + extents
    up = up_vector(R, P)
    h = P @ up
    lo, hi = np.percentile(h, [1, 99]); lo05, hi995 = np.percentile(h, [0.5, 99.5])
    hist, edges = np.histogram(h, bins=200)
    # floor/ceiling peaks: biggest bins in lower/upper 25% of range
    mid = (edges[:-1] + edges[1:]) / 2
    rng_ = hi - lo
    lowmask = mid < lo + 0.25 * rng_; highmask = mid > hi - 0.25 * rng_
    floor_pk = mid[lowmask][np.argmax(hist[lowmask])] if lowmask.any() else lo
    ceil_pk = mid[highmask][np.argmax(hist[highmask])] if highmask.any() else hi
    e1 = np.cross(up, [1, 0, 0]); e1 = e1 if np.linalg.norm(e1) > 0.1 else np.cross(up, [0, 1, 0])
    e1 /= np.linalg.norm(e1); e2 = np.cross(up, e1)
    xy = np.stack([P @ e1, P @ e2], 1)
    cxy = np.stack([centers @ e1, centers @ e2], 1)
    ext = np.percentile(xy, [1, 99], axis=0)
    D = np.linalg.norm(centers[:, None] - centers[None], axis=-1)
    iu = np.triu_indices(len(names), 1)

    fig, ax = plt.subplots(1, 2, figsize=(15, 7))
    sub = np.random.default_rng(0).choice(len(P), min(len(P), 150_000), replace=False)
    hsel = (h[sub] > lo + 0.1) & (h[sub] < hi - 0.1)  # drop floor/ceiling for a clearer plan
    ax[0].scatter(xy[sub][hsel, 0], xy[sub][hsel, 1], s=0.2, c=Cc[sub][hsel] / 255.0)
    ax[0].scatter(cxy[:, 0], cxy[:, 1], c="r", s=30)
    for i, n in enumerate(names):
        fwd = R[i, 2]; f2 = np.array([fwd @ e1, fwd @ e2]); f2 /= np.linalg.norm(f2) + 1e-9
        ax[0].arrow(cxy[i, 0], cxy[i, 1], 0.4 * f2[0], 0.4 * f2[1], color="r", head_width=0.08)
        ax[0].annotate(n[-4:], cxy[i], color="r")
    ax[0].set_aspect("equal"); ax[0].set_title("top-down (floor/ceiling removed), metres"); ax[0].grid(alpha=.3)
    ax[1].hist(h, bins=200); ax[1].axvline(floor_pk, c="g"); ax[1].axvline(ceil_pk, c="g")
    ax[1].set_title(f"height histogram along up; floor->ceiling peaks {ceil_pk - floor_pk:.2f}, p1-p99 {hi - lo:.2f}")
    plt.tight_layout(); plt.savefig(d / "check_topdown.png", dpi=80); plt.close()

    stats = dict(n_points=int(len(P)), metric=bool(r["metric"]),
                 cam_dist_min=float(D[iu].min()), cam_dist_max=float(D[iu].max()), cam_dist_median=float(np.median(D[iu])),
                 height_p1_p99=float(hi - lo), height_p05_p995=float(hi995 - lo05),
                 floor_to_ceiling_peaks=float(ceil_pk - floor_pk),
                 cam_height_above_floor=[float(c @ up - floor_pk) for c in centers],
                 plan_extent_p1_p99=[float(ext[1, 0] - ext[0, 0]), float(ext[1, 1] - ext[0, 1])],
                 fx_full=[float(k[0, 0]) for k in K])
    (d / "check_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
