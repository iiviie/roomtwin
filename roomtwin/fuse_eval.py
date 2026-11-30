"""Self-checks for fused geometry (roomtwin.fuse): render-vs-photo scores and metric-drift checks.

python -m roomtwin.fuse_eval <method_dir> [--fused <method_dir>/fused] [--raw]

Render-vs-photo, per input camera (at 480x640):
  hole%   pixels with no geometry
  L1      mean |render - photo| RGB (0-255) over covered pixels
  gradNCC correlation of gradient magnitudes (render vs photo) over covered pixels: sharpness + alignment
  edgeF   F-score of Canny edges matched within 2 px (render vs photo, covered pixels only)
Geometry: mesh -> Open3D ray casting with barycentric vertex colours; point clouds -> z-buffer splats.

Metric checks (same reference planes / pixels for every geometry, so before vs after is comparable):
  floor        points with |y| < 5 cm: median y (drift), robust sigma, p5-p95 thickness
  walls        main walls found on the RAW union; per wall: band +-8 cm, median offset, robust sigma, p5-p95
  lid          surface inside the triangulated lid rectangle: height (= purifier+lid, truth 48.55 cm),
               offset from the triangulated lid plane, flatness; lid width/depth from the top-surface extent
  desk heights measurements.yaml pixels lifted onto the geometry from each listed view (median over views)
  ceiling      roomtwin.geometry.find_ceiling on surface samples
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import yaml

from .fuse_common import load_views, project, ROOT, scene_of
from .recon_format import load_recon
from .align import apply_sim3
from .geometry import find_walls, find_ceiling, subsample

EVAL_WH = (480, 640)


def _K_eval(v, w, h):
    K = v.K.copy()
    K[0, 0] *= w / v.w; K[1, 1] *= h / v.h
    K[0, 2] = (v.K[0, 2] + 0.5) * w / v.w - 0.5
    K[1, 2] = (v.K[1, 2] + 0.5) * h / v.h - 0.5
    return K


class MeshGeom:
    kind = "mesh"

    def __init__(self, mesh):
        self.mesh = mesh
        self.V = np.asarray(mesh.vertices)
        self.F = np.asarray(mesh.triangles)
        self.C = np.asarray(mesh.vertex_colors) * 255 if mesh.has_vertex_colors() else np.full((len(self.V), 3), 160.)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    def samples(self, n=1_500_000):
        area = self.mesh.get_surface_area()
        k = int(min(n, max(200_000, area * 1e4)))
        rng = np.random.default_rng(0)
        A = self.V[self.F]
        ar = 0.5 * np.linalg.norm(np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]), axis=1)
        f = rng.choice(len(self.F), k, p=ar / ar.sum())
        r1, r2 = rng.random(k), rng.random(k)
        s = np.sqrt(r1)
        return (1 - s)[:, None] * A[f, 0] + (s * (1 - r2))[:, None] * A[f, 1] + (s * r2)[:, None] * A[f, 2]

    def render(self, v, w, h):
        K = _K_eval(v, w, h)
        E = np.eye(4); E[:3, :3] = v.R; E[:3, 3] = v.t
        rays = self.scene.create_rays_pinhole(o3d.core.Tensor(K), o3d.core.Tensor(E), w, h)
        ans = self.scene.cast_rays(rays)
        t = ans["t_hit"].numpy(); r = rays.numpy()
        hit = np.isfinite(t)
        X = r[..., :3] + np.where(hit, t, 0)[..., None] * r[..., 3:]
        z = np.where(hit, (X @ v.R.T + v.t)[..., 2], 0)
        pid = ans["primitive_ids"].numpy(); uv = ans["primitive_uvs"].numpy()
        img = np.zeros((h, w, 3), np.float32)
        f = self.F[pid[hit]]
        b1, b2 = uv[hit][:, 0:1], uv[hit][:, 1:2]
        img[hit] = (1 - b1 - b2) * self.C[f[:, 0]] + b1 * self.C[f[:, 1]] + b2 * self.C[f[:, 2]]
        return z, img, hit

    def lift(self, v, uv_full):
        """3D point on the geometry along the ray through a full-res pixel."""
        K = v.K_full
        d = v.R.T @ np.linalg.solve(K, np.array([uv_full[0], uv_full[1], 1.0]))
        d /= np.linalg.norm(d)
        ray = o3d.core.Tensor(np.r_[v.C, d][None].astype(np.float32))
        t = float(self.scene.cast_rays(ray)["t_hit"].numpy()[0])
        return v.C + t * d if np.isfinite(t) else None


class TexturedMeshGeom(MeshGeom):
    """Mesh rendered the way mesh.glb looks: each face sampled from its assigned photo (fuse_texture labels)."""
    kind = "textured"

    def __init__(self, mesh, labels, gains, label_names, views, tex_long=2048):
        super().__init__(mesh)
        self.labels = labels
        byname = {v.name: v for v in views}
        self.src = [byname.get(str(n)) for n in label_names]
        self.gains = gains
        self.imgs = [v.photo.load_rgb(max_side=tex_long) if v is not None else None for v in self.src]

    def render(self, v, w, h):
        z, img, hit = super().render(v, w, h)
        K = _K_eval(v, w, h)
        E = np.eye(4); E[:3, :3] = v.R; E[:3, 3] = v.t
        rays = self.scene.create_rays_pinhole(o3d.core.Tensor(K), o3d.core.Tensor(E), w, h)
        ans = self.scene.cast_rays(rays)
        t = ans["t_hit"].numpy(); r = rays.numpy(); pid = ans["primitive_ids"].numpy()
        for k, src in enumerate(self.src):
            if src is None:
                continue
            m = hit & (self.labels[np.where(hit, pid, 0)] == k)
            if not m.any():
                continue
            X = r[m][:, :3] + t[m][:, None] * r[m][:, 3:]
            u, vv, _ = project(X, src.K_full, src.R, src.t)
            im = self.imgs[k]
            s = im.shape[1] / src.W_full
            from .fuse_common import bilinear
            img[m] = np.clip(bilinear(im, u * s - 0.5, vv * s - 0.5) * self.gains[k][None], 0, 255)
        return z, img, hit


class PointGeom:
    kind = "points"

    def __init__(self, P, C, radius):
        self.P = np.asarray(P, np.float64); self.C = np.asarray(C, np.float32); self.radius = radius

    def samples(self, n=1_500_000):
        return subsample(self.P, n, np.random.default_rng(0))

    def render(self, v, w, h, rmax=3):
        K = _K_eval(v, w, h)
        u, vv, z = project(self.P, K, v.R, v.t)
        ok = (z > 0.05) & (u > -0.5) & (u < w - 0.5) & (vv > -0.5) & (vv < h - 0.5)
        u, vv, z, C = np.round(u[ok]).astype(np.int64), np.round(vv[ok]).astype(np.int64), z[ok], self.C[ok]
        r = np.clip(np.round(K[0, 0] * self.radius / z - 0.5), 0, rmax).astype(np.int64)
        groups = [(rr, np.flatnonzero(r == rr)) for rr in range(rmax + 1)]
        zb = np.full(h * w, np.inf)
        img = np.zeros((h * w, 3), np.float32)
        for pass_ in (0, 1):   # 0: z-buffer, 1: colour of the front-most splat
            for rr, g in groups:
                if not len(g):
                    continue
                ug, vg, zg = u[g], vv[g], z[g]
                for dy in range(-rr, rr + 1):
                    for dx in range(-rr, rr + 1):
                        uu, vy = ug + dx, vg + dy
                        ok2 = (uu >= 0) & (uu < w) & (vy >= 0) & (vy < h)
                        pix = vy[ok2] * w + uu[ok2]
                        if pass_ == 0:
                            np.minimum.at(zb, pix, zg[ok2])
                        else:
                            win = zg[ok2] <= zb[pix] + 1e-9
                            img[pix[win]] = C[g][ok2][win]
        hit = np.isfinite(zb)
        zb[~hit] = 0
        return zb.reshape(h, w), img.reshape(h, w, 3), hit.reshape(h, w)

    def lift(self, v, uv_full):
        w, h = v.w, v.h
        if not hasattr(self, "_cache"):
            self._cache = {}
        if v.name not in self._cache:
            self._cache[v.name] = self.render(v, w, h)[0]
        z = self._cache[v.name]
        x = uv_full[0] * w / v.W_full - 0.5; y = uv_full[1] * h / v.H_full - 0.5
        xi, yi = int(round(x)), int(round(y))
        win = z[max(yi - 2, 0):yi + 3, max(xi - 2, 0):xi + 3]
        win = win[win > 0]
        if not len(win):
            return None
        zz = float(np.median(win))
        Xc = zz * np.linalg.solve(v.K, np.array([x, y, 1.0]))
        return v.R.T @ (Xc - v.t)


# ----------------------------------------------------------------------------- render scores
def _gray(img):
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)


def render_scores(render, hit, photo):
    cov = hit
    if cov.sum() < 100:
        return dict(hole_pct=100.0)
    hole = 100 * (1 - cov.mean())
    l1 = float(np.abs(render[cov] - photo[cov].astype(np.float32)).mean())
    # exposure-compensated L1: per-channel gain render->photo fitted on the covered pixels (exposure
    # normalisation across views deliberately changes absolute colours, which plain L1 would punish)
    rc, pc = render[cov].astype(np.float32), photo[cov].astype(np.float32)
    g = np.array([np.median(pc[:, c] + 1) / np.median(rc[:, c] + 1) for c in range(3)])
    l1g = float(np.abs(np.clip(rc * g, 0, 255) - pc).mean())
    gr, gp = _gray(render).astype(np.float32), _gray(photo).astype(np.float32)
    def gm(g):
        g = cv2.GaussianBlur(g, (3, 3), 0)
        return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    inner = cv2.erode(cov.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    a, b = gm(gr)[inner], gm(gp)[inner]
    ncc = float(np.corrcoef(a, b)[0, 1]) if len(a) > 100 else None
    er = cv2.Canny(cv2.GaussianBlur(gr.astype(np.uint8), (5, 5), 0), 40, 100) > 0
    ep = cv2.Canny(cv2.GaussianBlur(gp.astype(np.uint8), (5, 5), 0), 40, 100) > 0
    er &= inner; ep &= inner
    dr = cv2.distanceTransform((~er).astype(np.uint8), cv2.DIST_L2, 3)
    dp = cv2.distanceTransform((~ep).astype(np.uint8), cv2.DIST_L2, 3)
    P = float((dp[er] <= 2).mean()) if er.any() else 0.0
    R = float((dr[ep] <= 2).mean()) if ep.any() else 0.0
    F = 2 * P * R / (P + R) if P + R > 0 else 0.0
    return dict(hole_pct=float(hole), L1=l1, L1g=l1g, gradNCC=ncc, edgeP=P, edgeR=R, edgeF=F)


def render_all(geom, views, holdout=()):
    w, h = EVAL_WH
    res, imgs = {}, {}
    for v in views:
        z, img, hit = geom.render(v, w, h)
        photo = cv2.resize(v.rgb, (w, h), interpolation=cv2.INTER_AREA)
        res[v.name] = render_scores(img, hit, photo)
        imgs[v.name] = np.where(hit[..., None], img, np.array([255, 0, 255], np.float32)).astype(np.uint8)  # holes magenta
    keys = ["hole_pct", "L1", "L1g", "gradNCC", "edgeF"]
    def mean(names):
        rr = [res[n] for n in names]
        return {k: float(np.mean([r[k] for r in rr if r.get(k) is not None])) for k in keys} if rr else None
    res["mean"] = mean([v.name for v in views if v.name not in holdout])
    if holdout:
        res["mean_holdout"] = mean([v.name for v in views if v.name in holdout])
    return res, imgs


# ----------------------------------------------------------------------------- metric checks
def _band_stats(r):
    if len(r) < 50:
        return None
    med = float(np.median(r))
    return dict(n=int(len(r)), median_cm=med * 100, sigma_cm=float(np.median(np.abs(r - med)) * 1.4826 * 100),
                p05_p95_cm=float((np.percentile(r, 95) - np.percentile(r, 5)) * 100),
                rms_cm=float(np.sqrt(np.mean((r - med) ** 2)) * 100))


def reference_walls(P_raw):
    h = P_raw[:, 1]
    ceil = find_ceiling(P_raw, np.array([0, 1.0, 0]), 0.0)
    hmax = (ceil["height_m"] - 0.25) if ceil.get("found") else None
    walls = find_walls(P_raw, np.array([0, 1.0, 0]), h, hmin=0.3, hmax=hmax)
    return [w for w in walls if w["is_wall_like"] and w["extent_h_m"] > 1.5][:4]


def metric_checks(geom, views, T, walls, meas):
    P = geom.samples()
    out = {}
    y = P[:, 1]
    out["floor"] = _band_stats(y[np.abs(y) < 0.05])
    ws = []
    for wl in walls:
        r = P @ wl["n"] + wl["d"]
        m = (np.abs(r) < 0.08) & (y > 0.3) & (y < 2.3)
        st = _band_stats(r[m])
        if st is not None:
            # refit this geometry's own wall plane (vertical, robust) -> thickness about its own plane + tilt
            Q = P[m]; rr = r[m]
            n0 = np.asarray(wl["n"], float)
            for _ in range(4):
                inl = np.abs(rr - np.median(rr)) < 0.03
                c = Q[inl].mean(0)
                A = Q[inl][:, [0, 2]] - c[[0, 2]]
                _, _, Vt = np.linalg.svd(A, full_matrices=False)
                n = np.array([Vt[-1][0], 0.0, Vt[-1][1]])
                n = n if n @ n0 > 0 else -n
                rr = (Q - c) @ n
            own = rr
            st["own_sigma_cm"] = float(np.median(np.abs(own - np.median(own))) * 1.4826 * 100)
            st["own_p05_p95_cm"] = float((np.percentile(own, 95) - np.percentile(own, 5)) * 100)
            st["tilt_vs_ref_deg"] = float(np.degrees(np.arccos(np.clip(abs(n @ n0), -1, 1))))
            st["offset_vs_ref_cm"] = float(((c @ n0) + wl["d"]) * 100)
        ws.append(st)
    out["walls"] = ws
    # lid(s): the frame's lid, plus every MacBook placement ("rulers") of a multi-session reconstruction
    out["lid"] = lid_check(P, np.array(T["lid"]["corners_metric"]))
    if isinstance(T.get("rulers"), dict):
        out["lids"] = {k: lid_check(P, np.array(r["corners_metric"])) for k, r in T["rulers"].items()
                       if "corners_metric" in r}
    # pixel-lifted heights
    idx = {v.name: v for v in views}
    hs = {}
    for m in meas or []:
        spec = m.get("height_of")
        if not isinstance(spec, dict) or not isinstance(spec.get("px"), dict):
            continue
        vals = {}
        for name, px in spec["px"].items():
            if name in idx:
                X = geom.lift(idx[name], px)
                if X is not None:
                    vals[name] = float(X[1] * 100)
        hs[m["name"]] = dict(per_view_cm=vals, median_cm=float(np.median(list(vals.values()))) if vals else None,
                             true_cm=m.get("true_m", 0) * 100)
    out["heights"] = hs
    ceil = find_ceiling(P, np.array([0, 1.0, 0]), 0.0)
    out["ceiling_m"] = ceil.get("height_m") if ceil.get("found") else None
    return out


def lid_check(P, L):
    c0 = L[0]; ex = L[1] - L[0]; ey = L[3] - L[0]
    W, Dd = np.linalg.norm(ex), np.linalg.norm(ey)
    ex /= W; ey /= Dd
    n = np.cross(ex, ey); n /= np.linalg.norm(n)
    if n[1] < 0:
        n = -n
    q = P - c0
    a, b, dn = q @ ex, q @ ey, q @ n
    inside = (a > 0.02) & (a < W - 0.02) & (b > 0.02) & (b < Dd - 0.02) & (np.abs(dn) < 0.05)
    lid = {}
    if inside.sum() > 30:
        lid["surface_height_cm"] = float(np.median(P[inside, 1]) * 100)
        lid["offset_from_triangulated_plane"] = _band_stats(dn[inside])
        near = (a > -0.08) & (a < W + 0.08) & (b > -0.08) & (b < Dd + 0.08) & (np.abs(dn - np.median(dn[inside])) < 0.01)
        if near.sum() > 50:
            lid["width_cm"] = float((np.percentile(a[near], 99) - np.percentile(a[near], 1)) * 100)
            lid["depth_cm"] = float((np.percentile(b[near], 99) - np.percentile(b[near], 1)) * 100)
    else:
        lid["note"] = "no surface at this lid placement (e.g. object moved away in a later session)"
    lid["true_cm"] = [31.26, 22.12]
    lid["triangulated_height_cm"] = float(L[:, 1].mean() * 100)
    return lid


def raw_union(md, T):
    rec = load_recon(md)
    P = rec["points"].astype(np.float64)
    ok = np.all(np.isfinite(P), 1)
    P = apply_sim3(float(T["scale"]), np.array(T["R"]), np.array(T["t"]), P[ok])
    return P, rec["colors"][ok]


def _montage(rows, labels, path, scale=0.5):
    tiles = []
    for row in rows:
        tiles.append(np.hstack(row))
    im = np.vstack(tiles)
    im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for i, lab in enumerate(labels):
        cv2.putText(im, lab, (int(i * EVAL_WH[0] * scale) + 6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    cv2.imwrite(str(path), cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


def evaluate_dir(md, fused_dir, views=None, T=None, raw_baseline=True, write_pngs=True, raw_points=None, holdout=()):
    md, fd = Path(md), Path(fused_dir)
    if views is None:
        views, T, _ = load_views(md, 1024, with_mv=False)
    meas = yaml.safe_load((ROOT / "data" / scene_of(md) / "measurements.yaml").read_text()).get("measurements")
    P_raw, C_raw = raw_union(md, T)
    walls_src = P_raw
    if raw_points is not None:
        P_raw, C_raw = raw_points
    walls = reference_walls(walls_src)
    geoms = {}
    mesh = o3d.io.read_triangle_mesh(str(fd / "mesh.ply"))
    geoms["mesh"] = MeshGeom(mesh)
    tl = fd / "mesh_texlabels.npz"
    if tl.exists():
        z = np.load(tl)
        if len(z["labels"]) == len(mesh.triangles):
            geoms["textured"] = TexturedMeshGeom(mesh, z["labels"], z["gains"], z["names"], views)
    pc = o3d.io.read_point_cloud(str(fd / "points.ply"))
    geoms["points"] = PointGeom(np.asarray(pc.points), np.asarray(pc.colors) * 255, 0.004)
    if raw_baseline:
        geoms["raw"] = PointGeom(P_raw, C_raw, 0.006)
    res = dict(eval_wh=EVAL_WH, holdout=list(holdout))
    imgs = {}
    for k, g in geoms.items():
        r, im = render_all(g, views, holdout)
        res[f"render_{k}"] = r
        imgs[k] = im
        if k != "textured":  # same geometry as "mesh"
            res[f"metric_{k}"] = metric_checks(g, views, T, walls, meas)
        print(f"[fuse_eval] {k}: render mean {json.dumps({a: round(b, 3) for a, b in r['mean'].items()})}"
              + (f" holdout {json.dumps({a: round(b, 3) for a, b in r['mean_holdout'].items()})}" if holdout else ""),
              flush=True)
    if write_pngs:
        rd = fd / "renders"; rd.mkdir(exist_ok=True)
        order = [k for k in ("raw", "mesh", "textured", "points") if k in imgs]
        for v in views:
            photo = cv2.resize(v.rgb, EVAL_WH, interpolation=cv2.INTER_AREA)
            _montage([[photo] + [imgs[k][v.name] for k in order]], ["photo"] + order, rd / f"{v.name}.jpg", 0.75)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("method_dir")
    ap.add_argument("--fused", default=None)
    a = ap.parse_args(argv)
    fd = Path(a.fused) if a.fused else Path(a.method_dir) / "fused"
    res = evaluate_dir(a.method_dir, fd)
    (fd / "eval.json").write_text(json.dumps(res, indent=1, default=float))
    sp = fd / "stats.json"
    if sp.exists():   # refresh the eval block of the fusion stats
        from .fuse import _clean
        st = json.loads(sp.read_text()); st["eval"] = res
        sp.write_text(json.dumps(_clean(st), indent=1))


if __name__ == "__main__":
    main()
