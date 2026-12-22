"""The photos of a scene as calibrated metric cameras. Start here when you need pixels <-> metres.

    from roomtwin.views import load_views
    views = load_views("room1")                      # {"IMG_7280": View, ...}
    v = views["IMG_7280"]
    px, z = v.project(points)                        # world metres (N,3) -> full-res pixels (N,2), z-depth (N,)
    X = v.backproject(px, z)                         # and back; z is z-depth (along the optical axis), not ray length
    d = v.depth()                                    # DepthMap (~1024 px): depth_m, normal_cam, mask, K, ... (cached)
    X, n, ok = v.lift([[2100, 3000]])                # surface point + normal under full-res pixels

World frame: metres, floor y = 0, +y up, right-handed, origin on the floor below the MacBook lid of session A.
Camera frame: OpenCV (x right, y down, z forward), x_cam = R @ x_world + t, camera centre C = -R.T @ t.
Pixels: continuous coordinates of the EXIF-oriented full-resolution photo, x right, y down; the centre of the top-left
pixel is (0.5, 0.5), so K for a resized photo is just K scaled (`v.K_at(w, h)`), and image[int(y), int(x)] is the
pixel under (x, y). The depth maps follow the same convention.
Blender / three.js cameras look along -z with y up: use `v.cam_to_world_gl()`.

Objects were moved between the two capture sessions, so never mix sessions when measuring a movable object:
session 0 = IMG_7280-7285 (MacBook on the purifier, mid-room), session 1 = IMG_7287-7293 (~1.5 h later, MacBook on the
desk, purifier beside the suitcase).
"""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = (".JPG", ".jpg", ".jpeg", ".JPEG", ".png", ".PNG", ".heic", ".HEIC")


def project(points, K, R, t):
    """World points (N,3) -> pixels (N,2), z-depth (N,). Points with z <= 0 are behind the camera (pixels = nan)."""
    Xc = np.atleast_2d(np.asarray(points, float)) @ np.asarray(R).T + np.asarray(t)
    z = Xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = Xc[:, :2] / z[:, None]
    uv[z <= 0] = np.nan
    return uv @ np.asarray(K)[:2, :2].T + np.asarray(K)[:2, 2], z


def backproject(px, depth, K, R, t):
    """Pixels (N,2) + z-depth (N,) or scalar -> world points (N,3)."""
    px = np.atleast_2d(np.asarray(px, float))
    z = np.broadcast_to(np.asarray(depth, float), len(px))
    rays = np.c_[px, np.ones(len(px))] @ np.linalg.inv(K).T
    return (rays * z[:, None] - np.asarray(t)) @ np.asarray(R)


@dataclass
class DepthMap:
    """One photo's metric depth at ~1024 px. All (h,w) maps; `mask` = trustworthy pixels (use it)."""
    depth_m: np.ndarray       # z-depth in metres, 0 where the model gave nothing
    normal_cam: np.ndarray    # (h,w,3) unit surface normal in the camera frame, facing the camera (z < 0)
    mask: np.ndarray          # bool: valid and not a depth-edge ("flying") pixel
    agree: np.ndarray         # how many other photos of the same session see the same surface there
    violate: np.ndarray       # how many see through it (suspicious where > agree)
    K: np.ndarray             # intrinsics at this resolution (same continuous pixel convention)
    R: np.ndarray
    t: np.ndarray

    @property
    def size(self):
        return self.depth_m.shape[1], self.depth_m.shape[0]

    @cached_property
    def points(self):
        """(h,w,3) world points of every pixel centre (meaningless where depth_m == 0)."""
        w, h = self.size
        u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        return backproject(np.c_[u.ravel(), v.ravel()], self.depth_m.ravel(), self.K, self.R, self.t).reshape(h, w, 3)

    @cached_property
    def normal_world(self):
        return self.normal_cam @ self.R


@dataclass
class View:
    name: str
    path: Path                # the photo (private: never commit it or crops of it)
    K: np.ndarray             # 3x3 at full resolution
    R: np.ndarray             # world -> camera
    t: np.ndarray
    width: int                # EXIF-oriented full resolution
    height: int
    session: int
    depth_path: Path
    _depth: DepthMap | None = field(default=None, repr=False)

    @property
    def C(self):
        return -self.R.T @ self.t

    @property
    def size(self):
        return self.width, self.height

    def K_at(self, width, height):
        return np.diag([width / self.width, height / self.height, 1.0]) @ self.K

    def project(self, points):
        return project(points, self.K, self.R, self.t)

    def backproject(self, px, depth):
        return backproject(px, depth, self.K, self.R, self.t)

    def in_frame(self, px, z, margin=0):
        """Which projected points are in front of the camera and inside the photo (occlusion is not checked)."""
        x, y = np.asarray(px).T
        return (z > 0) & (x >= margin) & (y >= margin) & (x < self.width - margin) & (y < self.height - margin)

    def rgb(self, long_side=None):
        """EXIF-oriented uint8 RGB, optionally area-resized to `long_side` (1024 matches the depth maps)."""
        from PIL import Image, ImageOps
        im = np.asarray(ImageOps.exif_transpose(Image.open(self.path)).convert("RGB"))
        if long_side and long_side < max(im.shape[:2]):
            s = long_side / max(self.size)
            im = cv2.resize(im, (round(self.width * s), round(self.height * s)), interpolation=cv2.INTER_AREA)
        return im

    def depth(self) -> DepthMap:
        if self._depth is None:
            if not self.depth_path.exists():
                raise FileNotFoundError(f"{self.depth_path} missing: run  python -m roomtwin.metric_depth  (docs/rebuild.md)")
            with np.load(self.depth_path) as z:
                self._depth = DepthMap(**{k: z[k].astype(np.float32) if z[k].dtype == np.float16 else z[k]
                                          for k in ("depth_m", "normal_cam", "mask", "agree", "violate", "K", "R", "t")})
        return self._depth

    def lift(self, px):
        """Full-res pixels (N,2) -> world point (N,3), world normal (N,3), ok (N,) of the surface under each pixel."""
        d = self.depth()
        px = np.atleast_2d(np.asarray(px, float))
        w, h = d.size
        q = px * [w / self.width, h / self.height]
        ij = np.floor(q).astype(int)
        inside = ((ij >= 0) & (ij < [w, h])).all(1)
        x, y = np.clip(ij, 0, [w - 1, h - 1]).T
        return self.backproject(px, d.depth_m[y, x]), d.normal_world[y, x], inside & d.mask[y, x]

    def cam_to_world_gl(self):
        """4x4 camera-to-world for viewers whose cameras look along -z with y up (three.js, Blender objects).
        Still the y-up world: for a z-up Blender scene multiply on the left by YUP_TO_ZUP."""
        M = np.eye(4)
        M[:3, :3] = self.R.T @ np.diag([1.0, -1.0, -1.0])
        M[:3, 3] = self.C
        return M


# (x, y, z) in our y-up world -> (x, -z, y) in Blender's z-up world; what Blender's glTF importer applies too
YUP_TO_ZUP = np.array([[1.0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])


def _orthonormal(R):
    """Nearest rotation: the stored ones are float32 (orthonormal to ~1e-6 only), which costs ~0.002 px round trip."""
    U, _, Vt = np.linalg.svd(np.array(R, float))
    return U @ Vt


def _find_image(folder, name):
    for s in IMAGE_SUFFIXES:
        if (folder / f"{name}{s}").exists():
            return folder / f"{name}{s}"
    return folder / f"{name}.JPG"      # photos are not in git; cameras still work without them


def load_views(scene="room1", names=None, cams=None, depth_dir=None) -> dict[str, View]:
    """All photos of a scene, in capture order. cams.json (outputs/<scene>/best) defines THE metric frame."""
    cams = json.loads(Path(cams or ROOT / "outputs" / scene / "best" / "cams.json").read_text())
    T = json.loads((ROOT / "outputs" / scene / "best" / "metric_transform.json").read_text())
    session = {n: i for i, r in enumerate(T["rulers"].values()) for n in r["reproj_px"]}
    depth_dir = Path(depth_dir or ROOT / "work" / "depth" / scene)
    images = ROOT / "data" / scene / "images"
    return {c["name"]: View(name=c["name"], path=_find_image(images, c["name"]), K=np.array(c["K"], float),
                            R=_orthonormal(c["R"]), t=np.array(c["t"], float), width=c["width"], height=c["height"],
                            session=session.get(c["name"], 0), depth_path=depth_dir / f"{c['name']}.npz")
            for c in cams if names is None or c["name"] in names}
