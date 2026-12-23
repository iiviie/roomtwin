"""Similarity (Sim3) alignment utilities.

Convention: y ≈ s * R @ x + t for corresponding rows of X (source) and Y (target).
"""
from __future__ import annotations
import numpy as np


def umeyama(X, Y, with_scale=True, weights=None):
    """Least-squares similarity transform mapping X -> Y (Umeyama 1991). Returns s, R, t."""
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    w = np.ones(len(X)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    mx = (w[:, None] * X).sum(0)
    my = (w[:, None] * Y).sum(0)
    Xc, Yc = X - mx, Y - my
    S = (w[:, None] * Yc).T @ Xc
    U, D, Vt = np.linalg.svd(S)
    E = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        E[2, 2] = -1
    R = U @ E @ Vt
    if with_scale:
        var_x = (w * (Xc ** 2).sum(1)).sum()
        s = float(np.trace(np.diag(D) @ E) / var_x)
    else:
        s = 1.0
    t = my - s * R @ mx
    return s, R, t


def apply_sim3(s, R, t, X):
    return s * (np.asarray(X) @ R.T) + t


def rot_angle_deg(Ra, Rb):
    """Angle between two rotations. From |Ra - Rb| = 2 sqrt(2) sin(angle / 2): the usual arccos of the trace turns the
    1e-7 rounding of float32 matrices into a 0.03 deg floor."""
    return float(np.degrees(2 * np.arcsin(min(1.0, np.linalg.norm(np.asarray(Ra) - np.asarray(Rb)) / 8 ** 0.5))))


def transform_cameras(s, R, t, Rc, tc):
    """Cameras (world->cam) given in frame A; return them in frame B where x_B = s R x_A + t.
    x_cam = Rc x_A + tc = Rc R^T (x_B - t)/s + tc  ->  scale the camera translation to B's units."""
    Rc = np.asarray(Rc)
    tc = np.asarray(tc)
    Rn = Rc @ R.T
    # metric camera translation: x_cam_B = s * x_cam_A  (camera frame scaled with the world)
    tn = s * tc - np.einsum("vij,j->vi", Rn, t)
    return Rn, tn


def align_cameras(R_src, C_src, R_dst, C_dst, with_scale=True):
    """Sim3 from source camera centres to destination centres (Umeyama), then per-camera errors.
    R_*: (V,3,3) world->cam rotations; C_*: (V,3) centres. Returns dict."""
    s, R, t = umeyama(C_src, C_dst, with_scale)
    C_al = apply_sim3(s, R, t, C_src)
    pos_err = np.linalg.norm(C_al - C_dst, axis=1)
    rot_err = np.array([rot_angle_deg(Rs @ R.T, Rd) for Rs, Rd in zip(R_src, R_dst)])
    return dict(s=s, R=R, t=t, pos_err=pos_err, rot_err_deg=rot_err)


def align_cameras_rot_first(R_src, C_src, R_dst, C_dst):
    """Alternative alignment driven by camera ORIENTATIONS (chordal L2 mean of R_dst^T R_src),
    then scale+translation from centres. Less sensitive when centres are nearly collinear."""
    M = sum(Rd.T @ Rs for Rs, Rd in zip(R_src, R_dst))
    U, _, Vt = np.linalg.svd(M)
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt  # R maps src world -> dst world
    Xs = C_src @ R.T
    ms, md = Xs.mean(0), C_dst.mean(0)
    s = float(((Xs - ms) * (C_dst - md)).sum() / ((Xs - ms) ** 2).sum())
    t = md - s * ms
    C_al = s * Xs + t
    return dict(s=s, R=R, t=t, pos_err=np.linalg.norm(C_al - C_dst, axis=1),
                rot_err_deg=np.array([rot_angle_deg(Rs @ R.T, Rd) for Rs, Rd in zip(R_src, R_dst)]))
