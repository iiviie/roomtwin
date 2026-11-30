"""Geometry helpers for roomtwin.lighting: metric cameras, registering extra photos (session B) into the metric frame,
a triangle mesh of the room for ray casting, triangulation.

Metric frame (same as metric_transform.json / cams.json / metric.ply): metres, floor y=0, +y up.
Cameras: x_cam = R @ x_world + t, OpenCV axes; K at the FULL EXIF-oriented resolution.
"""
from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import cv2

from roomtwin.recon_format import load_recon
from roomtwin.images import load_photos


@dataclass
class Cam:
    name: str
    K: np.ndarray   # full-res
    R: np.ndarray
    t: np.ndarray
    width: int
    height: int
    source: str = "recon"   # "recon" | "pnp-registered"
    info: dict | None = None

    @property
    def C(self):
        return -self.R.T @ self.t

    def K_at(self, w, h):
        K = self.K.copy()
        K[0] *= w / self.width
        K[1] *= h / self.height
        return K

    def project(self, X, w=None, h=None):
        K = self.K if w is None else self.K_at(w, h)
        Xc = X @ self.R.T + self.t
        z = Xc[:, 2]
        uv = (Xc[:, :2] / np.maximum(z[:, None], 1e-9)) @ K[:2, :2].T + K[:2, 2]
        return uv, z

    def rays(self, w, h):
        """World-space ray origins/directions for every pixel centre of a w x h image."""
        K = self.K_at(w, h)
        u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
        d = d @ self.R  # R^T d (row-vector form)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        o = np.broadcast_to(self.C, d.shape)
        return o.astype(np.float32), d.astype(np.float32)

    def as_dict(self):
        return dict(name=self.name, K=self.K.tolist(), R=self.R.tolist(), t=self.t.tolist(), width=self.width,
                    height=self.height, source=self.source, info=self.info)


def load_metric(method_dir):
    """Metric cameras + metric per-view depth maps (working res) of a recon."""
    md = Path(method_dir)
    rec = load_recon(md)
    T = json.loads((md / "metric_transform.json").read_text())
    s, Rm, tm = float(T["scale"]), np.array(T["R"]), np.array(T["t"])
    cams, depths, confs = {}, {}, {}
    for i, name in enumerate(rec["names"]):
        name = str(name)
        Rc, tc = rec["R"][i], rec["t"][i]
        R = Rc @ Rm.T
        t = s * tc - R @ tm
        cams[name] = Cam(name, rec["K"][i].astype(float), R, t, int(rec["width"][i]), int(rec["height"][i]))
        if f"depth_{name}" in rec:
            depths[name] = rec[f"depth_{name}"].astype(np.float32) * s
            confs[name] = rec.get(f"conf_{name}")
    pts = rec["points"] @ (s * Rm).T + tm
    return cams, depths, confs, pts.astype(np.float32), rec["colors"]


def _gray(path, max_side):
    from PIL import Image, ImageOps
    im = Image.open(path)
    full = ImageOps.exif_transpose(Image.open(path)).size
    red = max(1, int(max(im.size) / max_side))
    red = 1 << int(np.floor(np.log2(red))) if red > 1 else 1
    if red > 1:
        im.draft("L", (im.width // red, im.height // red))
    im = ImageOps.exif_transpose(im).convert("L")
    return np.asarray(im), full


def register_photos(names_new, image_dir, cams, depths, confs=None, max_side=1600, min_inliers=40, log=print):
    """Register photos that are not in the recon (e.g. session B) by SIFT matching against the recon views,
    lifting matched recon-view keypoints to 3D with the recon's metric depth maps, and PnP-RANSAC with the EXIF
    intrinsics. Objects that moved between sessions are rejected as RANSAC outliers.
    Returns {name: Cam} (only successfully registered ones)."""
    photos = {p.name: p for p in load_photos(image_dir)}
    sift = cv2.SIFT_create(nfeatures=8000)
    ref = {}
    for n, cam in cams.items():
        if n not in depths:
            continue
        g, (W, H) = _gray(photos[n].path, max_side)
        kp, des = sift.detectAndCompute(g, None)
        uv = np.array([k.pt for k in kp], np.float32)
        D = depths[n]
        dh, dw = D.shape
        # pixel (in g) -> depth map pixel
        du = (uv[:, 0] + 0.5) * dw / g.shape[1] - 0.5
        dv = (uv[:, 1] + 0.5) * dh / g.shape[0] - 0.5
        z = cv2.remap(D, du.reshape(-1, 1), dv.reshape(-1, 1), cv2.INTER_LINEAR).ravel()
        # reject depth discontinuities: compare against 3x3 min/max
        zmin = cv2.erode(D, np.ones((3, 3)))[np.clip(np.round(dv).astype(int), 0, dh - 1), np.clip(np.round(du).astype(int), 0, dw - 1)]
        zmax = cv2.dilate(D, np.ones((3, 3)))[np.clip(np.round(dv).astype(int), 0, dh - 1), np.clip(np.round(du).astype(int), 0, dw - 1)]
        ok = (z > 0.1) & ((zmax - zmin) < 0.05 * z)
        if confs is not None and confs.get(n) is not None:
            C = confs[n]
            c = C[np.clip(np.round(dv).astype(int), 0, dh - 1), np.clip(np.round(du).astype(int), 0, dw - 1)]
            ok &= c > np.percentile(C, 20)
        K = cam.K_at(g.shape[1], g.shape[0])
        rays = np.stack([(uv[:, 0] + 0.5 - K[0, 2]) / K[0, 0], (uv[:, 1] + 0.5 - K[1, 2]) / K[1, 1], np.ones(len(uv))], 1)
        Xc = rays * z[:, None]
        Xw = (Xc - cam.t) @ cam.R  # R^T (Xc - t)
        ref[n] = (des[ok], Xw[ok].astype(np.float32))
    out = {}
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    for n in names_new:
        p = photos[n]
        g, (W, H) = _gray(p.path, max_side)
        kp, des = sift.detectAndCompute(g, None)
        uv = np.array([k.pt for k in kp], np.float32)
        P2, P3, src = [], [], []
        for rn, (rdes, rX) in ref.items():
            m = matcher.knnMatch(des, rdes, k=2)
            good = [a for a, b in (mm for mm in m if len(mm) == 2) if a.distance < 0.75 * b.distance]
            P2 += [uv[a.queryIdx] for a in good]
            P3 += [rX[a.trainIdx] for a in good]
            src += [rn] * len(good)
        if len(P2) < min_inliers:
            log(f"[register] {n}: only {len(P2)} matches, skipped")
            continue
        P2, P3 = np.array(P2, np.float64), np.array(P3, np.float64)
        K = p.K.copy()
        K[0] *= g.shape[1] / p.width
        K[1] *= g.shape[0] / p.height
        ok, rvec, tvec, inl = cv2.solvePnPRansac(P3, P2 + 0.5, K, None, iterationsCount=5000, reprojectionError=4.0,
                                                 confidence=0.9999, flags=cv2.SOLVEPNP_SQPNP)
        if not ok or inl is None or len(inl) < min_inliers:
            log(f"[register] {n}: PnP failed ({0 if inl is None else len(inl)} inliers of {len(P2)})")
            continue
        inl = inl.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(P3[inl], P2[inl] + 0.5, K, None, rvec, tvec)
        proj, _ = cv2.projectPoints(P3[inl], rvec, tvec, K, None)
        err = np.linalg.norm(proj.reshape(-1, 2) - (P2[inl] + 0.5), axis=1)
        R = cv2.Rodrigues(rvec)[0]
        srcs = {}
        for i in inl:
            srcs[src[i]] = srcs.get(src[i], 0) + 1
        info = dict(n_matches=int(len(P2)), n_inliers=int(len(inl)), reproj_med_px_at_full=float(np.median(err) * p.width / g.shape[1]),
                    inliers_per_ref_view=srcs, working_px=list(g.shape[::-1]))
        out[n] = Cam(n, p.K, R, tvec.ravel(), p.width, p.height, source="pnp-registered", info=info)
        log(f"[register] {n}: {len(inl)}/{len(P2)} inliers, median reproj {info['reproj_med_px_at_full']:.1f} full-res px, "
            f"C={np.round(out[n].C, 3).tolist()} refs={srcs}")
    return out


def build_mesh(points, colors=None, voxel=0.02, depth=9, density_q=0.04, log=print):
    """Poisson surface of the metric point cloud (open3d), low-density (hallucinated) faces trimmed."""
    import open3d as o3d
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points.astype(np.float64)))
    if colors is not None:
        pc.colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)
    pc = pc.voxel_down_sample(voxel)
    pc, _ = pc.remove_statistical_outlier(20, 2.5)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4 * voxel, max_nn=40))
    # orient normals towards the room interior (approx. bbox centre at mid height)
    ctr = np.median(np.asarray(pc.points), axis=0)
    pc.orient_normals_towards_camera_location(ctr)
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=depth, linear_fit=False, n_threads=1)
    dens = np.asarray(dens)
    mesh.remove_vertices_by_mask(dens < np.quantile(dens, density_q))
    bb = pc.get_axis_aligned_bounding_box()
    mesh = mesh.crop(bb.scale(1.05, bb.get_center()))
    mesh.remove_degenerate_triangles()
    mesh.compute_vertex_normals()
    log(f"[mesh] {len(pc.points)} pts -> {len(mesh.vertices)} verts, {len(mesh.triangles)} tris")
    return mesh


class Tracer:
    """Ray casting against the room mesh (open3d RaycastingScene)."""

    def __init__(self, mesh):
        import open3d as o3d
        self.o3d = o3d
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        self.tri_normals = np.asarray(mesh.triangle_normals) if mesh.has_triangle_normals() else None

    def cast(self, o, d, prim=False):
        r = np.concatenate([o.reshape(-1, 3), d.reshape(-1, 3)], 1).astype(np.float32)
        ans = self.scene.cast_rays(self.o3d.core.Tensor(r))
        t = ans["t_hit"].numpy()
        n = ans["primitive_normals"].numpy()
        if prim:
            return t, n, ans["primitive_ids"].numpy()
        return t, n

    def visible(self, a, b, eps=0.02):
        """Segment a->b unoccluded? (a, b: (M,3)); eps metres trimmed at both ends."""
        d = b - a
        L = np.linalg.norm(d, axis=1)
        d = d / np.maximum(L[:, None], 1e-9)
        o = a + d * eps
        t, _ = self.cast(o.astype(np.float32), d.astype(np.float32))
        return t >= (L - 2 * eps)


def triangulate(cams, uvs):
    """Linear (DLT) triangulation of one point from >=2 views. uvs: {name: (u, v) full-res px}.
    Returns X (3,), per-view reprojection error px, and ray-ray closest distances (m)."""
    A = []
    for n, (u, v) in uvs.items():
        c = cams[n]
        P = c.K @ np.hstack([c.R, c.t[:, None]])
        A.append(u * P[2] - P[0])
        A.append(v * P[2] - P[1])
    _, _, Vt = np.linalg.svd(np.array(A))
    X = Vt[-1, :3] / Vt[-1, 3]
    err = {n: float(np.linalg.norm(cams[n].project(X[None])[0][0] - np.array(uv))) for n, uv in uvs.items()}
    return X, err
