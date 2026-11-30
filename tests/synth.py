"""Synthetic room + lid + camera rig with known ground truth, for testing pnp / triangulation / Sim3 / scale."""
from __future__ import annotations
import json
from pathlib import Path

import cv2
import numpy as np

from roomtwin.pnp import lid_object_points
from roomtwin.align import transform_cameras, apply_sim3
from roomtwin.recon_format import save_recon

ROOM = dict(x=(-2.6, 2.4), y=(-1.9, 2.1), ceiling=2.9)  # z-up world, metres
LID_HEIGHT = 0.62


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def look_at(C, target, up=np.array([0, 0, 1.0]), roll=0.0):
    f = target - C
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    d = np.cross(f, r)  # camera y (down)
    R = np.stack([r, d, f])  # world->cam rows
    if roll:
        c, s = np.cos(roll), np.sin(roll)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R
    return R, -R @ C


def make_scene(seed=0, n_cams=6, n_pts=60000, W=4284, H=5712, f=4290.6, lid_tilt_deg=1.0, lid_xy=(0.3, -0.2),
               lid_yaw_deg=35.0, lid_height=None, prefix="SYN"):
    rng = np.random.default_rng(seed)
    # lid pose in world: yaw + small tilt, centre at height LID_HEIGHT
    R_lid = rot_z(np.radians(lid_yaw_deg)) @ rot_x(np.radians(lid_tilt_deg))
    c_lid = np.array([lid_xy[0], lid_xy[1], LID_HEIGHT if lid_height is None else lid_height])
    lid_w = lid_object_points() @ R_lid.T + c_lid
    # room points
    pts = []
    m = n_pts // 7
    x0, x1 = ROOM["x"]
    y0, y1 = ROOM["y"]
    zc = ROOM["ceiling"]
    pts.append(np.c_[rng.uniform(x0, x1, 2 * m), rng.uniform(y0, y1, 2 * m), rng.normal(0, 0.002, 2 * m)])  # floor
    pts.append(np.c_[rng.uniform(x0, x1, m), rng.uniform(y0, y1, m), zc + rng.normal(0, 0.002, m)])  # ceiling
    for wall in range(4):
        u = rng.uniform(0, 1, m)
        z = rng.uniform(0, zc, m)
        if wall == 0:
            p = np.c_[np.full(m, x0), y0 + u * (y1 - y0), z]
        elif wall == 1:
            p = np.c_[np.full(m, x1), y0 + u * (y1 - y0), z]
        elif wall == 2:
            p = np.c_[x0 + u * (x1 - x0), np.full(m, y0), z]
        else:
            p = np.c_[x0 + u * (x1 - x0), np.full(m, y1), z]
        pts.append(p + rng.normal(0, 0.002, p.shape))
    # purifier box under the lid
    box = np.c_[rng.uniform(-0.15, 0.15, m // 2), rng.uniform(-0.12, 0.12, m // 2), rng.uniform(0, LID_HEIGHT - 0.02, m // 2)]
    pts.append(box @ rot_z(np.radians(35)).T + np.r_[c_lid[:2], 0])
    # wardrobe against the -x wall: top at 2.0 m (a decoy horizontal plane under the ceiling) + front face
    wt = np.c_[rng.uniform(x0, x0 + 0.6, m // 2), rng.uniform(0.0, 1.2, m // 2), np.full(m // 2, 2.0)]
    wf = np.c_[np.full(m // 2, x0 + 0.6), rng.uniform(0.0, 1.2, m // 2), rng.uniform(0, 2.0, m // 2)]
    pts += [wt + rng.normal(0, 0.002, wt.shape), wf + rng.normal(0, 0.002, wf.shape)]
    P = np.concatenate(pts)
    cols = rng.integers(0, 255, (len(P), 3)).astype(np.uint8)
    # cameras around the lid, looking at it
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    Rs, ts, Cs = [], [], []
    for i in range(n_cams):
        az = 2 * np.pi * i / n_cams + rng.uniform(-0.3, 0.3)
        r = rng.uniform(1.1, 2.4)
        h = rng.uniform(1.3, 2.2)
        C = c_lid + np.array([r * np.cos(az), r * np.sin(az), h - LID_HEIGHT])
        tgt = c_lid + rng.normal(0, 0.15, 3) * np.array([1, 1, 0.3])
        R, t = look_at(C, tgt, roll=rng.uniform(-0.1, 0.1))
        Rs.append(R)
        ts.append(t)
        Cs.append(C)
    return dict(P=P, colors=cols, K=K, R=np.array(Rs), t=np.array(ts), C=np.array(Cs), lid=lid_w,
                R_lid=R_lid, c_lid=c_lid, W=W, H=H, names=[f"{prefix}_{i:02d}" for i in range(n_cams)])


def two_placement_scene(seed_a=0, seed_b=7, drift_b=1.0):
    """Session A = make_scene (lid on the 'purifier'); session B = different cameras looking at the lid MOVED to
    another spot (on a 'desk', 0.75 m high). Returns (combined scene for write_recon, corners_A, corners_B).
    drift_b != 1 simulates a recon whose B part is scaled by drift_b about the B lid (scale drift)."""
    a = make_scene(seed=seed_a)
    b = make_scene(seed=seed_b, lid_xy=(-1.0, 1.2), lid_yaw_deg=-70.0, lid_height=0.75, prefix="SYB")
    ca, cb = project_corners(a, 0.3), project_corners(b, 0.3)
    Rb, tb = b["R"].copy(), b["t"].copy()
    if drift_b != 1.0:  # world->cam of B cameras in a world dilated by drift_b about the B lid centre
        c = b["c_lid"]
        # x_cam = R (x - C); dilated world x' = c + k (x - c): camera centre C' = c + k (C - c), same R
        Cb = c + drift_b * (b["C"] - c)
        tb = -np.einsum("vij,vj->vi", Rb, Cb)
        # the recon's B cameras see the TRUE corners, so the triangulated B lid is dilated by drift_b
    comb = dict(a)
    comb.update(R=np.concatenate([a["R"], Rb]), t=np.concatenate([a["t"], tb]), C=np.concatenate([a["C"], b["C"]]),
                names=a["names"] + b["names"])
    return comb, a, b, ca, cb


def write_placement_annotations(path, placements, K, primary):
    """placements: {name: {image: corners}} -> multi-placement macbook.json (legacy 'images' = primary)."""
    ent = {p: {n: dict(corners=c.tolist(), K=K.tolist()) for n, c in cs.items()} for p, cs in placements.items()}
    d = dict(object="macbook_pro_14_2021", primary_placement=primary, images=ent[primary],
             placements={p: dict(images=v) for p, v in ent.items()})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(d))


def project_corners(scene, noise_px=0.0, rng=None, K=None):
    rng = np.random.default_rng(1) if rng is None else rng
    K = scene["K"] if K is None else K
    out = {}
    for n, R, t in zip(scene["names"], scene["R"], scene["t"]):
        x = scene["lid"] @ R.T + t
        uv = x @ K.T
        uv = uv[:, :2] / uv[:, 2:3]
        out[n] = uv + rng.normal(0, noise_px, uv.shape)
    return out


def world_to_lid(scene):
    """Ground-truth camera poses in the lid frame (x_lid = R_lid^T (x_w - c))."""
    Rl, c = scene["R_lid"], scene["c_lid"]
    # x_w = Rl x_lid + c ; x_cam = R x_w + t = R Rl x_lid + (R c + t)
    R = np.einsum("vij,jk->vik", scene["R"], Rl)
    t = scene["t"] + np.einsum("vij,j->vi", scene["R"], c)
    return R, t


def random_sim3(seed=3):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    R, _ = cv2.Rodrigues(rng.normal(size=3))
    s = 0.37
    t = rng.normal(size=3) * 2
    return s, R, t


def write_recon(scene, out_dir, sim3, metric=False, with_depth=True):
    s, R, t = sim3
    Pr = apply_sim3(s, R, t, scene["P"])
    Rr, tr = transform_cameras(s, R, t, scene["R"], scene["t"])
    extras = {}
    if with_depth:
        # analytic depth of the lid plane (only lid pixels matter for the depth-scale check), low-res
        h, w = 96, 72
        for n, Rc, tc in zip(scene["names"], scene["R"], scene["t"]):
            Kd = scene["K"].copy()
            Kd[0] *= w / scene["W"]
            Kd[1] *= h / scene["H"]
            uu, vv = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
            rays = np.linalg.solve(Kd, np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)]))
            nrm = Rc @ (scene["R_lid"] @ np.array([0, 0, 1.0]))
            p0 = Rc @ scene["c_lid"] + tc
            lam = (nrm @ p0) / (nrm @ rays)
            z = (lam * rays[2]).reshape(h, w)
            extras[f"depth_{n}"] = (z * s).astype(np.float32)  # same scale as the recon
    save_recon(out_dir, points=Pr, colors=scene["colors"], names=scene["names"],
               K=np.repeat(scene["K"][None], len(scene["names"]), 0), R=Rr, t=tr,
               width=[scene["W"]] * len(scene["names"]), height=[scene["H"]] * len(scene["names"]),
               metric=metric, extras=extras, meta=dict(method="synthetic"))


def write_annotations(scene, path, corners, K=None):
    K = scene["K"] if K is None else K
    d = dict(object="macbook_pro_14_2021", images={n: dict(corners=c.tolist(), K=K.tolist()) for n, c in corners.items()})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(d))
