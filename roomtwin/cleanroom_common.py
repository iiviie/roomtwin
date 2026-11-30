"""Shared bits for the clean-room model (roomtwin/cleanroom*.py): metric cameras, photos, a generic ray-cast
renderer for textured / vertex-coloured GLB scenes, and the evaluation viewpoints.

Cameras come from <method_dir>/cams.json (metric frame: metres, floor y = 0, +y up; OpenCV world->camera R, t).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parents[1]

# room1 capture sessions (EXIF gap ~1.5 h). Session A (overview, MacBook on the purifier at the origin) is the
# canonical state of the moved objects here, as in methods/splat (see docs/cleanroom.md).
SESSION_B = {f"IMG_{i}" for i in range(7287, 7294)}
# IMG_7293: its camera is a few cm off in `best` (docs/fusion.md: every geometry renders shifted against it) and
# its top band shows the session-B purifier spot -> top 30 % ignored, the rest strongly down-weighted.
VIEW_PRIOR = {"IMG_7293": 0.15}
FAR_BANDS = {"IMG_7293": 0.30}


@dataclass
class Cam:
    name: str
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    width: int
    height: int
    image_path: Path | None = None
    _img: dict = field(default_factory=dict, repr=False)

    @property
    def C(self):
        return -self.R.T @ self.t

    def K_at(self, w, h):
        K = self.K.copy()
        K[0] *= w / self.width
        K[1] *= h / self.height
        return K

    def image(self, max_side=3072):
        if max_side not in self._img:
            im = ImageOps.exif_transpose(Image.open(self.image_path)).convert("RGB")
            assert im.size == (self.width, self.height), (self.name, im.size)
            s = min(1.0, max_side / max(im.size))
            if s < 1:
                im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
            a = np.asarray(im)
            self._img[max_side] = (a, self.K_at(a.shape[1], a.shape[0]))
        return self._img[max_side]

    def project(self, X, K):
        Xc = X @ self.R.T + self.t
        z = Xc[..., 2]
        p = Xc @ K.T
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = p[..., :2] / p[..., 2:3]
        return uv, z

    def valid_mask(self, h, w):
        """Pixels usable for texturing (False = ignore band)."""
        m = np.ones((h, w), bool)
        if self.name in FAR_BANDS:
            m[: int(FAR_BANDS[self.name] * h)] = False
        return m


def load_cams(method_dir, image_dir=None):
    md = Path(method_dir)
    if image_dir is None:
        parts = md.resolve().parts
        scene = parts[parts.index("outputs") + 1] if "outputs" in parts else md.parent.name
        image_dir = REPO / "data" / scene / "images"
    cams = []
    for c in json.loads((md / "cams.json").read_text()):
        p = next(iter(sorted(Path(image_dir).glob(c["name"] + ".*"))), None)
        cams.append(Cam(c["name"], np.array(c["K"], float), np.array(c["R"], float), np.array(c["t"], float),
                        int(c["width"]), int(c["height"]), p))
    return cams


def look_at(eye, target, up=(0, 1, 0)):
    """World->camera R, t (OpenCV) for a camera at eye looking at target (Y-up world)."""
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    zc = target - eye
    zc /= np.linalg.norm(zc)
    xc = np.cross(zc, up)
    xc /= np.linalg.norm(xc)
    yc = np.cross(zc, xc)
    R = np.stack([xc, yc, zc])
    return R, -R @ eye


LONG_SIDE_MM = float(np.hypot(36, 24) * 0.8)   # same lens convention as methods/splat/evaluate.py + viewer


def lens_K(W, H, f35=26.0):
    f = (W if W >= H else H) * f35 / LONG_SIDE_MM
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])


# 8 generic poses from the room centre (main room x in [-1.6, 2.2], z in [-1.8, 1.4]) at 1.2-1.6 m, looking at each
# wall and each corner, + the 4 named planning previews of methods/splat/evaluate.py
_CTR = (0.35, 0.0, -0.15)


def novel_poses():
    cx, _, cz = _CTR
    P = {
        "c_wall_desk":      dict(eye=(cx, 1.40, cz + 0.6), target=(cx - 0.3, 1.20, -1.80)),
        "c_wall_mattress":  dict(eye=(cx - 0.6, 1.50, cz), target=(2.25, 1.10, cz)),
        "c_wall_door":      dict(eye=(cx - 0.3, 1.40, cz - 0.6), target=(cx + 0.5, 1.10, 1.40)),
        "c_wall_wardrobe":  dict(eye=(cx + 0.8, 1.30, cz), target=(-1.70, 1.20, cz - 0.3)),
        "c_corner_ne":      dict(eye=(cx, 1.60, cz), target=(2.20, 0.90, -1.75)),
        "c_corner_se":      dict(eye=(cx, 1.20, cz), target=(2.15, 1.20, 1.40)),
        "c_corner_sw":      dict(eye=(cx, 1.50, cz), target=(-2.80, 1.00, 1.25)),
        "c_corner_nw":      dict(eye=(cx, 1.30, cz), target=(-1.60, 1.00, -1.85)),
        "centre_to_desk":     dict(eye=(0.10, 1.40, 0.30), target=(-0.27, 1.00, -1.75)),
        "centre_to_wardrobe": dict(eye=(0.60, 1.40, 0.10), target=(-2.40, 1.10, -0.30)),
        "desk_to_room":       dict(eye=(-0.30, 1.25, -1.20), target=(1.60, 0.80, 0.90)),
        "door_overview":      dict(eye=(1.70, 1.80, 1.10), target=(-0.80, 0.70, -1.00)),
    }
    return P


# ----------------------------------------------------------------------------- GLB ray-cast renderer
class GLBRenderer:
    """Exact ray caster (Open3D/Embree) for a glTF scene with base-colour textures or vertex colours, unlit -
    i.e. what the viewer shows in its default (as photographed) mode. Single-sided shell surfaces are culled when
    seen from behind (the viewer's x-ray mode does the same for walls)."""

    def __init__(self, path_or_scene, cull_names=("floor", "ceiling", "wall")):
        import open3d as o3d
        import trimesh
        sc = trimesh.load(path_or_scene, force="scene") if not isinstance(path_or_scene, trimesh.Scene) else path_or_scene
        self.parts = []
        self.rs = o3d.t.geometry.RaycastingScene()
        for node in sc.graph.nodes_geometry:
            T, gname = sc.graph[node]
            g = sc.geometry[gname]
            V = trimesh.transform_points(np.asarray(g.vertices, np.float64), T)
            F = np.asarray(g.faces, np.int64)
            part = dict(name=str(node), V=V, F=F, tex=None, uv=None, col=None,
                        cull=str(node).lower().startswith(cull_names))
            vis = g.visual
            if isinstance(vis, trimesh.visual.TextureVisuals) and vis.uv is not None:
                mat = vis.material
                img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
                if img is not None:
                    part["tex"] = np.asarray(img.convert("RGB"))          # uint8, sampled as float on the fly
                    part["uv"] = np.asarray(vis.uv, np.float64)
                else:
                    part["col"] = np.tile(np.asarray(getattr(mat, "baseColorFactor", [200, 200, 200, 255])[:3], np.float32), (len(V), 1))
            else:
                c = np.asarray(vis.vertex_colors)[:, :3].astype(np.float32) if hasattr(vis, "vertex_colors") else None
                part["col"] = c if c is not None and len(c) == len(V) else np.full((len(V), 3), 180, np.float32)
            gid = self.rs.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
            part["gid"] = int(gid)
            n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
            part["fn"] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            self.parts.append(part)
        self.n_tris = int(sum(len(p["F"]) for p in self.parts))
        # optional "was this texel photographed" masks next to the GLB: textures/<part>_seen.png (clean room),
        # textures/<part>_mask.png (shell), textures/furniture_atlas_seen.png (clean-room furniture)
        if not isinstance(path_or_scene, trimesh.Scene):
            tdir = Path(path_or_scene).parent / "textures"
            for p in self.parts:
                for cand in (f"{p['name']}_seen.png", f"{p['name']}_mask.png",
                             "furniture_atlas_seen.png" if p["name"] == "furniture" else None):
                    if cand and (tdir / cand).exists() and p["tex"] is not None:
                        m = np.asarray(Image.open(tdir / cand).convert("L"))
                        if m.shape[:2] == p["tex"].shape[:2]:
                            p["seen"] = m
                            break

    def cast(self, K, R, t, w, h):
        import open3d as o3d
        ys, xs = np.mgrid[0:h, 0:w]
        pix = np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5, np.ones(w * h)], 1)
        d = np.linalg.solve(K, pix.T).T @ R             # world dirs with camera z = 1
        C = -R.T @ t
        rays = np.concatenate([np.broadcast_to(C, d.shape), d], 1).astype(np.float32)
        r = self.rs.cast_rays(o3d.core.Tensor(rays))
        return {k: r[k].numpy() for k in ("t_hit", "geometry_ids", "primitive_ids", "primitive_uvs")}, d

    def render(self, K, R, t, w, h, ss=2, bg=(0, 0, 0)):
        """rgb (h,w,3) uint8, z-depth (0 = no hit), hit mask, part index per pixel (-1 none). ss = supersampling."""
        Ks = K.copy()
        Ks[:2] *= ss
        W, H = w * ss, h * ss
        r, d = self.cast(Ks, R, t, W, H)
        tt = r["t_hit"]
        gid = r["geometry_ids"].astype(np.int64)
        prim = r["primitive_ids"].astype(np.int64)
        bu, bv = r["primitive_uvs"][:, 0], r["primitive_uvs"][:, 1]
        hit = np.isfinite(tt)
        rgb = np.zeros((W * H, 3), np.float32)
        rgb[:] = bg
        pidx = np.full(W * H, -1, np.int64)
        seen = np.full(W * H, -1.0, np.float32)     # 1 photographed, 0 synthesised, -1 unknown / no hit
        gid_to_part = {p["gid"]: k for k, p in enumerate(self.parts)}
        for g in np.unique(gid[hit]):
            k = gid_to_part[int(g)]
            p = self.parts[k]
            m = hit & (gid == g)
            f = prim[m]
            if p["cull"]:
                back = (np.einsum("ij,ij->i", d[m], p["fn"][f]) > 0)
                if back.any():   # seen from behind: treat as miss (simple: no second hit)
                    mm = np.where(m)[0]
                    hit[mm[back]] = False
                    m = hit & (gid == g)
                    f = prim[m]
            tri = p["F"][f]
            w0 = (1 - bu[m] - bv[m])[:, None]
            w1 = bu[m][:, None]
            w2 = bv[m][:, None]
            if p["tex"] is not None:
                uv = p["uv"][tri[:, 0]] * w0 + p["uv"][tri[:, 1]] * w1 + p["uv"][tri[:, 2]] * w2
                th, tw = p["tex"].shape[:2]
                x = (uv[:, 0] % 1.0) * tw - 0.5
                y = (1 - (uv[:, 1] % 1.0)) * th - 0.5
                rgb[m] = sample_bilinear(p["tex"], x, y)
                if p.get("seen") is not None:
                    xi = np.clip(np.round(x).astype(np.int64), 0, tw - 1)
                    yi = np.clip(np.round(y).astype(np.int64), 0, th - 1)
                    seen[m] = (p["seen"][yi, xi] > 127).astype(np.float32)
            else:
                c = p["col"]
                rgb[m] = c[tri[:, 0]] * w0 + c[tri[:, 1]] * w1 + c[tri[:, 2]] * w2
            pidx[m] = k
        z = np.where(hit, tt, 0.0)
        rgb = rgb.reshape(H, W, 3)
        hitm = hit.reshape(H, W).astype(np.float32)
        self.last_seen = seen.reshape(H, W)[::ss, ::ss] if ss > 1 else seen.reshape(H, W)
        if ss > 1:
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
            hitm = cv2.resize(hitm, (w, h), interpolation=cv2.INTER_AREA)
            z = cv2.resize(z.reshape(H, W).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
            pidx = cv2.resize(pidx.reshape(H, W).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int64)
        else:
            z, pidx = z.reshape(H, W), pidx.reshape(H, W)
        return np.clip(rgb + 0.5, 0, 255).astype(np.uint8), z, hitm > 0.5, pidx


def sample_bilinear(img, x, y):
    """Bilinear lookup of img (H,W,C float) at float pixel coords (edge clamped)."""
    H, W = img.shape[:2]
    x = np.clip(x, 0, W - 1.001)
    y = np.clip(y, 0, H - 1.001)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = (x - x0)[:, None]
    fy = (y - y0)[:, None]
    a = img[y0, x0].astype(np.float32) * (1 - fx) + img[y0, x0 + 1].astype(np.float32) * fx
    b = img[y0 + 1, x0].astype(np.float32) * (1 - fx) + img[y0 + 1, x0 + 1].astype(np.float32) * fx
    return a * (1 - fy) + b * fy
