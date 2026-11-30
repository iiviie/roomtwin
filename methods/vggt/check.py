"""Self-checks for outputs/<scene>/vggt: reload, reprojection overlays, bird's-eye view."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from roomtwin.images import load_photos  # noqa: E402
from roomtwin.recon_format import load_recon, camera_centers  # noqa: E402


def render(points, colors, K, R, t, W, H, scale):
    w, h = int(W * scale), int(H * scale)
    Xc = points @ R.T + t
    z = Xc[:, 2]
    ok = z > 1e-6
    uv = (Xc[ok] @ K.T)
    u = (uv[:, 0] / uv[:, 2] + 0.5) * scale - 0.5
    v = (uv[:, 1] / uv[:, 2] + 0.5) * scale - 0.5
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    inb = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    ui, vi, zz, cc = ui[inb], vi[inb], z[ok][inb], colors[ok][inb]
    order = np.argsort(-zz)  # far first, near overwrite
    img = np.zeros((h, w, 3), np.uint8)
    img[vi[order], ui[order]] = cc[order]
    # 2x2 splat to fill holes
    for dy, dx in ((0, 1), (1, 0), (1, 1)):
        y2, x2 = np.clip(vi[order] + dy, 0, h - 1), np.clip(ui[order] + dx, 0, w - 1)
        hole = img[y2, x2].sum(1) == 0
        img[y2[hole], x2[hole]] = cc[order][hole]
    return img, inb.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "outputs/room1/vggt"))
    ap.add_argument("--images", default=str(REPO / "data/room1/images"))
    ap.add_argument("--views", nargs="+", default=["IMG_7280", "IMG_7281"])
    a = ap.parse_args()
    out = Path(a.out)
    r = load_recon(out)
    names = list(r["names"])
    print({k: v.shape for k, v in r.items() if not k.startswith(("depth_", "conf_"))}, "metric", r["metric"])
    photos = {p.name: p for p in load_photos(a.images)}
    P, Cc = r["points"], r["colors"]

    for n in a.views:
        i = names.index(n)
        p = photos[n]
        sc = 800 / p.height
        rend, cnt = render(P, Cc, r["K"][i], r["R"][i], r["t"][i], int(r["width"][i]), int(r["height"][i]), sc)
        img = p.load_rgb(max_side=800)
        img = img[:rend.shape[0], :rend.shape[1]]
        blend = (0.5 * img + 0.5 * rend).astype(np.uint8)
        # edges of the image drawn on top of the render to judge alignment
        g = img.mean(2)
        e = (np.abs(np.diff(g, axis=0, prepend=g[:1])) + np.abs(np.diff(g, axis=1, prepend=g[:, :1]))) > 40
        edge = rend.copy()
        edge[e] = (255, 0, 255)
        fig, ax = plt.subplots(1, 4, figsize=(20, 7))
        for a_, im, tt in zip(ax, [img, rend, blend, edge],
                              ["photo", f"all points reprojected ({cnt})", "50/50 blend", "photo edges on render"]):
            a_.imshow(im)
            a_.set_title(f"{n}: {tt}")
            a_.axis("off")
        plt.tight_layout()
        fig.savefig(out / f"check_reproj_{n}.png", dpi=80)
        plt.close(fig)

    # bird's-eye: up = -mean camera y axis (phones held upright)
    R = r["R"]
    down = np.mean([Ri.T @ np.array([0, 1.0, 0]) for Ri in R], 0)
    up = -down / np.linalg.norm(down)
    fwd = R[0].T @ np.array([0, 0, 1.0])
    fwd -= up * (fwd @ up)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    B = np.stack([right, fwd, up], 1)
    Q = P @ B
    C = camera_centers(R, r["t"]) @ B
    hgt = Q[:, 2]
    lo, hi = np.percentile(hgt, [2, 98])
    rng = np.random.default_rng(0)
    sel = rng.choice(len(Q), min(300000, len(Q)), replace=False)
    fig, ax = plt.subplots(1, 3, figsize=(24, 8))
    ax[0].scatter(Q[sel, 0], Q[sel, 1], s=0.2, c=Cc[sel] / 255.0)
    ax[0].set_title("top-down, RGB (all points)")
    ax[1].hist2d(Q[:, 0], Q[:, 1], bins=400, cmap="magma", norm=matplotlib.colors.LogNorm())
    ax[1].set_title("top-down density (log): walls = dense lines")
    band = (hgt > lo + 0.3 * (hi - lo)) & (hgt < lo + 0.8 * (hi - lo))
    ax[2].hist2d(Q[band, 0], Q[band, 1], bins=400, cmap="viridis", norm=matplotlib.colors.LogNorm())
    ax[2].set_title("top-down density, mid-height band only (no floor/ceiling)")
    for a_ in ax:
        a_.plot(C[:, 0], C[:, 1], "c^", ms=10)
        for j, n in enumerate(names):
            a_.annotate(n[-4:], C[j, :2], color="cyan", fontsize=9)
        a_.set_aspect("equal")
    plt.tight_layout()
    fig.savefig(out / "check_topdown.png", dpi=70)
    plt.close(fig)

    # side view (to see that the floor is flat / up axis is right)
    fig, ax = plt.subplots(1, 1, figsize=(12, 5))
    ax.scatter(Q[sel, 0], Q[sel, 2], s=0.2, c=Cc[sel] / 255.0)
    ax.plot(C[:, 0], C[:, 2], "c^")
    ax.set_aspect("equal")
    ax.set_title("side view (x vs up)")
    fig.savefig(out / "check_side.png", dpi=70)
    plt.close(fig)
    print("wrote checks to", out)


if __name__ == "__main__":
    main()
