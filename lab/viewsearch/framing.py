"""Closed-form framing: solve the camera from what should be where on screen, instead of searching over pan/tilt/distance.

Frame: metres, y up. yaw psi, pitch th (up positive), roll = 0:
  forward = (sin psi cos th, sin th, cos psi cos th), right = (-cos psi, 0, sin psi).
Screen: u in [-1, 1] left->right, v in [-1, 1] bottom->top; tu, tv = tan(half fov) horizontal / vertical.
"""
import math
import numpy as np
import numba as nb

LENSES = np.array([13., 24., 48., 77.])           # full-frame-equivalent mm: iPhone 0.5x 1x 2x 3x
ASPECTS = np.array([16 / 9, 9 / 16])


def half_tans(f_mm, aspect):
    """35mm-equivalent is defined on the 43.27 mm diagonal of the 4:3 photo sensor; 16:9 video keeps the long side."""
    diag = 43.267
    long_ = diag * 4 / 5                          # long side of a 4:3 frame with that diagonal
    tl = long_ / 2 / f_mm
    return (tl, tl / aspect) if aspect >= 1 else (tl * aspect, tl)


@nb.njit(cache=True, inline="always")
def aim(cx, cy, cz, px, py, pz, u, v, tu, tv):
    """Pan and tilt (roll 0) that put point P exactly at screen (u, v) from C. Returns yaw, pitch, z-depth of P, ok."""
    dx, dy, dz = px - cx, py - cy, pz - cz
    a, b = u * tu, v * tv
    z = math.sqrt((dx * dx + dy * dy + dz * dz) / (1 + a * a + b * b))
    s = dy / (z * math.sqrt(1 + b * b))
    if abs(s) > 1:
        return 0., 0., 0., False
    th = math.asin(s) - math.atan(b)
    h = z * (math.cos(th) - b * math.sin(th))      # forward-horizontal component of P-C
    return math.atan2(dx, dz) + math.atan2(a * z, h), th, z, True


def distance_two_heights(L, mid_y, cam_y, v_top, v_bot, tv, u=0., tu=1.):
    """Horizontal distance at which a vertical segment (length L, middle at mid_y) spans exactly v_bot..v_top.
    Inscribed angle: the camera lies on a circle through both ends (the vertical slice of the Toric surface)."""
    al = math.atan(v_top * tv) - math.atan(v_bot * tv)
    R, e = L / 2 / math.sin(al), cam_y - mid_y
    if abs(e) > R:
        return None
    return (L / 2 / math.tan(al) + math.sqrt(R * R - e * e)) * math.sqrt(1 + (u * tu) ** 2)


def distance_exact(y_top, y_bot, cam_y, v_top, v_bot, tu, tv, u, iters=6):
    """Same, exact for any u: closed-form start, then secant steps on the bottom point's screen height."""
    def err(D):
        yaw, pitch, _, _ = aim(0., cam_y, 0., 0., y_top, D, u, v_top, tu, tv)
        return project((0, cam_y, 0), yaw, pitch, tu, tv, (0, y_bot, D))[1] - v_bot
    D0 = distance_two_heights(y_top - y_bot, (y_top + y_bot) / 2, cam_y, v_top, v_bot, tv, u, tu)
    if D0 is None:
        return None
    D1, e0 = D0 * 1.02, err(D0)
    for _ in range(iters):
        e1 = err(D1)
        if abs(e1 - e0) < 1e-12:
            break
        D0, D1, e0 = D1, max(.05, D1 - e1 * (D1 - D0) / (e1 - e0)), e1
    return D1


def two_anchor_spots(S, O, D, u_s, u_o, tu):
    """Plan positions of the camera (0..2) at horizontal distance D from subject S that show S at u_s and object O at u_o
    (exact for zero tilt; the horizontal slice of the Toric surface). S, O = (x, z)."""
    lx, lz = O[0] - S[0], O[1] - S[1]
    L = math.hypot(lx, lz)
    gam = math.atan(u_o * tu) - math.atan(u_s * tu)     # signed angle from S to O seen by the camera, right positive
    disc = L * L - (D * math.sin(gam)) ** 2
    if disc < 0 or L < 1e-6:
        return []
    out, base = [], math.atan2(lx, lz)
    for sg in (1, -1):
        X = D * math.cos(gam) + sg * math.sqrt(disc)     # camera-object distance
        if X <= 0.05:
            continue
        c = (L * L + D * D - X * X) / (2 * L * D)
        if abs(c) > 1:
            continue
        # O to the right of S (gam>0): going S->camera, the bearing is base -/+ sigma
        sig = math.acos(c) * (1 if gam > 0 else -1)
        for b in (base - sig, base + sig):
            C = (S[0] + D * math.sin(b), S[1] + D * math.cos(b))
            az_s, az_o = math.atan2(S[0] - C[0], S[1] - C[1]), math.atan2(O[0] - C[0], O[1] - C[1])
            g = -((az_o - az_s + math.pi) % (2 * math.pi) - math.pi)
            if abs(g - gam) < 1e-6:
                out.append(C)
    return out


def project(C, yaw, pitch, tu, tv, P):
    d = np.asarray(P, float) - np.asarray(C, float)
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    z = d @ [sy * cp, sp, cy * cp]
    return (d @ [-cy, 0, sy]) / z / tu, (d @ [-sy * sp, cp, -cy * sp]) / z / tv, z
