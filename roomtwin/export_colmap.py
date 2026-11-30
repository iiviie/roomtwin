"""Export a method's metric cameras + an initial point cloud as a COLMAP text model (for 3DGS trainers).

python -m roomtwin.export_colmap outputs/room1/<method> [--out DIR] [--max-side 1600] [--holdout IMG_7282]
                                 [--views IMG_7280,IMG_7281,...] [--voxel 0.01] [--max-points 400000] [--masks DIR]

Writes (default DIR = <method_dir>/colmap_export):
  images/<name>.jpg            EXIF-oriented, resized to --max-side, no EXIF (PINHOLE: phone JPEGs are already
                               lens-corrected, incl. the 0.5x ultrawide)
  sparse/0/cameras.txt         one PINHOLE camera per image (fx fy cx cy at the exported resolution)
  sparse/0/images.txt          world->camera quaternion (qw qx qy qz) + t, in METRES, metric frame
                               (floor y=0, +y up, origin on the floor below the MacBook lid centre)
  sparse/0/points3D.txt        initial cloud (--cloud): fused/points.ply if present, else metric.ply; voxel-downsampled
  masks/<name>.png             only with --masks (white = train on it, black = ignore; Brush convention)
  holdout/<name>.jpg           views held out of training (not referenced by images.txt)
  cameras.json                 every exported view (train + holdout): name, split, K at exported res, R, t, w, h
  depth/<name>.npy             metric z-depth per view (float16, recon working res) if recon.npz has depth_<name>
                               + depth/<name>_conf.npy; K for that res = K * (w_depth / w)

Cameras come from <method_dir>/cams.json (written by `python -m roomtwin.export_viewer`) when present, else from
recon.npz + metric_transform.json:  x_metric = s*Rm@x_recon + tm  =>  R' = Rc Rm^T,  t' = s tc - R' tm.
"""
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

from roomtwin.recon_format import load_recon

PLY_TYPES = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8", "uchar": "u1", "uint8": "u1",
             "char": "i1", "int8": "i1", "ushort": "u2", "uint16": "u2", "short": "i2", "int16": "i2",
             "uint": "u4", "uint32": "u4", "int": "i4", "int32": "i4"}


def read_ply_vertices(path):
    """Minimal binary-little-endian PLY vertex reader -> structured numpy array."""
    with open(path, "rb") as f:
        assert f.readline().strip() == b"ply", path
        fmt, n, props, in_vertex = None, 0, [], False
        while True:
            line = f.readline().decode("ascii").strip()
            if line == "end_header":
                break
            tok = line.split()
            if tok[0] == "format":
                fmt = tok[1]
            elif tok[0] == "element":
                in_vertex = tok[1] == "vertex"
                if in_vertex:
                    n = int(tok[2])
                elif props:
                    break  # vertex element must come first for this reader
            elif tok[0] == "property" and in_vertex:
                props.append((tok[2], "<" + PLY_TYPES[tok[1]]))
        assert fmt == "binary_little_endian", f"{path}: only binary_little_endian supported, got {fmt}"
        return np.frombuffer(f.read(n * np.dtype(props).itemsize), dtype=np.dtype(props), count=n)


def load_cloud(method_dir, cloud="auto"):
    """cloud: 'auto' (fused/points.ply if present, else metric.ply), 'fused', 'metric' or a .ply path."""
    md = Path(method_dir)
    if cloud == "auto":
        src = md / "fused" / "points.ply"
        if not src.exists():
            src = md / "metric.ply"
    else:
        src = {"fused": md / "fused" / "points.ply", "metric": md / "metric.ply"}.get(cloud, Path(cloud))
    v = read_ply_vertices(src)
    P = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    names = v.dtype.names
    if "red" in names:
        C = np.stack([v["red"], v["green"], v["blue"]], 1)
    elif "r" in names:
        C = np.stack([v["r"], v["g"], v["b"]], 1)
    else:
        C = np.full((len(P), 3), 128, np.uint8)
    ok = np.all(np.isfinite(P), 1)
    return P[ok], C[ok].astype(np.uint8), src


def voxel_downsample(P, C, voxel, max_points, rng):
    if voxel and voxel > 0:
        q = np.floor(P / voxel).astype(np.int64)
        q -= q.min(0)
        key = (q[:, 0] * (q[:, 1].max() + 1) + q[:, 1]) * (q[:, 2].max() + 1) + q[:, 2]
        order = np.argsort(key, kind="stable")
        uk, start, cnt = np.unique(key[order], return_index=True, return_counts=True)
        # mean position / colour per voxel
        idx = np.repeat(np.arange(len(uk)), cnt)
        Ps = np.zeros((len(uk), 3)); np.add.at(Ps, idx, P[order])
        Cs = np.zeros((len(uk), 3)); np.add.at(Cs, idx, C[order].astype(np.float64))
        P, C = Ps / cnt[:, None], (Cs / cnt[:, None]).round().astype(np.uint8)
    if max_points and len(P) > max_points:
        sel = rng.choice(len(P), max_points, replace=False)
        P, C = P[sel], C[sel]
    return P, C


def rotmat_to_qvec(R):
    """COLMAP convention (qw, qx, qy, qz), world->camera."""
    R = np.asarray(R, np.float64)
    K = np.array([
        [R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0],
        [R[1, 0] + R[0, 1], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
        [R[2, 0] + R[0, 2], R[2, 1] + R[1, 2], R[2, 2] - R[0, 0] - R[1, 1], 0],
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], R[0, 0] + R[1, 1] + R[2, 2]]]) / 3.0
    w, V = np.linalg.eigh(K)
    q = V[[3, 0, 1, 2], np.argmax(w)]
    return q if q[0] >= 0 else -q


def metric_cameras(method_dir):
    md = Path(method_dir)
    if (md / "cams.json").exists():
        return [dict(name=c["name"], K=np.array(c["K"], float), R=np.array(c["R"], float), t=np.array(c["t"], float),
                     width=int(c["width"]), height=int(c["height"])) for c in json.loads((md / "cams.json").read_text())]
    rec = load_recon(md)
    T = json.loads((md / "metric_transform.json").read_text())
    s, Rm, tm = float(T["scale"]), np.array(T["R"]), np.array(T["t"])
    cams = []
    for i, name in enumerate(rec["names"]):
        R = rec["R"][i] @ Rm.T
        cams.append(dict(name=str(name), K=rec["K"][i].astype(float), R=R, t=s * rec["t"][i] - R @ tm,
                         width=int(rec["width"][i]), height=int(rec["height"][i])))
    return cams


def export(method_dir, out=None, images="data/room1/images", max_side=1600, holdout=(), views=None,
           voxel=0.01, max_points=400_000, masks=None, seed=0, cloud="auto"):
    md = Path(method_dir)
    out = Path(out) if out else md / "colmap_export"
    if out.exists():
        shutil.rmtree(out)
    for d in ("images", "sparse/0"):
        (out / d).mkdir(parents=True, exist_ok=True)
    cams = metric_cameras(md)
    if views:
        cams = [c for c in cams if c["name"] in set(views)]
    holdout = set(holdout or ())
    missing = holdout - {c["name"] for c in cams}
    assert not missing, f"holdout views not in export: {missing}"

    s_metric = None
    rec = None
    if (md / "recon.npz").exists():
        rec = load_recon(md)
        s_metric = float(json.loads((md / "metric_transform.json").read_text())["scale"])

    cam_lines, img_lines, meta = [], [], []
    train_i = 0
    for c in cams:
        name = c["name"]
        split = "holdout" if name in holdout else "train"
        src = next(Path(images).glob(f"{name}.*"))
        im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
        assert im.size == (c["width"], c["height"]), (name, im.size, c["width"], c["height"])
        sc = min(1.0, max_side / max(im.size))
        W, H = round(im.width * sc), round(im.height * sc)
        if sc < 1:
            im = im.resize((W, H), Image.LANCZOS)
        K = c["K"].copy()
        K[0] *= W / c["width"]
        K[1] *= H / c["height"]
        sub = "images" if split == "train" else "holdout"
        (out / sub).mkdir(exist_ok=True)
        im.save(out / sub / f"{name}.jpg", quality=95)
        if masks and split == "train":
            mp = next(Path(masks).glob(f"{name}.*"), None)
            if mp is not None:
                (out / "masks").mkdir(exist_ok=True)
                Image.open(mp).convert("L").resize((W, H), Image.NEAREST).save(out / "masks" / f"{name}.png")
        if split == "train":
            train_i += 1
            q = rotmat_to_qvec(c["R"])
            cam_lines.append(f"{train_i} PINHOLE {W} {H} {K[0,0]:.6f} {K[1,1]:.6f} {K[0,2]:.6f} {K[1,2]:.6f}")
            img_lines.append(f"{train_i} {' '.join(f'{x:.12f}' for x in q)} "
                             f"{' '.join(f'{x:.12f}' for x in c['t'])} {train_i} {name}.jpg")
            img_lines.append("")
        if rec is not None and f"depth_{name}" in rec:
            (out / "depth").mkdir(exist_ok=True)
            np.save(out / "depth" / f"{name}.npy", (s_metric * rec[f"depth_{name}"]).astype(np.float16))
            if f"conf_{name}" in rec:
                np.save(out / "depth" / f"{name}_conf.npy", rec[f"conf_{name}"].astype(np.float16))
        meta.append(dict(name=name, split=split, image=f"{sub}/{name}.jpg", width=W, height=H,
                         K=K.tolist(), R=c["R"].tolist(), t=c["t"].tolist()))

    P, C, cloud_src = load_cloud(md, cloud)
    n_raw = len(P)
    P, C = voxel_downsample(P, C, voxel, max_points, np.random.default_rng(seed))
    with open(out / "sparse/0/points3D.txt", "w") as f:
        f.write(f"# 3D point list with one line of data per point:\n# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]\n"
                f"# Number of points: {len(P)}\n")
        f.writelines(f"{i+1} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {c[0]} {c[1]} {c[2]} 0\n" for i, (p, c) in enumerate(zip(P, C)))
    (out / "sparse/0/cameras.txt").write_text(
        f"# Camera list\n# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n# Number of cameras: {len(cam_lines)}\n"
        + "\n".join(cam_lines) + "\n")
    (out / "sparse/0/images.txt").write_text(
        f"# Image list\n# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n# POINTS2D[] (empty)\n"
        f"# Number of images: {train_i}\n" + "\n".join(img_lines) + "\n")
    (out / "cameras.json").write_text(json.dumps(dict(
        frame="metric: metres, floor y=0, +y up; x_cam = R x_world + t (OpenCV axes)",
        method_dir=str(md), cloud=str(cloud_src), cloud_points_raw=n_raw, cloud_points=len(P), voxel_m=voxel,
        views=meta), indent=1))
    return out, len(P), train_i, len(holdout)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method_dir")
    ap.add_argument("--out")
    ap.add_argument("--images", default="data/room1/images")
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--holdout", default="", help="comma-separated view names kept out of training")
    ap.add_argument("--views", default="", help="comma-separated subset of views to export (default all)")
    ap.add_argument("--voxel", type=float, default=0.01, help="voxel size (m) for init cloud; 0 = none")
    ap.add_argument("--max-points", type=int, default=400_000)
    ap.add_argument("--masks", help="dir with <name>.png training masks (white = keep)")
    ap.add_argument("--cloud", default="auto", help="auto | fused | metric | path/to.ply")
    a = ap.parse_args(argv)
    split = lambda s: [x for x in s.split(",") if x]
    out, n, nt, nh = export(a.method_dir, a.out, a.images, a.max_side, split(a.holdout), split(a.views) or None,
                            a.voxel, a.max_points, a.masks, cloud=a.cloud)
    print(f"{out}: {nt} train views, {nh} held out, {n} init points")


if __name__ == "__main__":
    main()
