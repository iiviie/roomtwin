"""Closed-form framing: solve the camera from what should be where on screen, instead of searching pan, tilt and distance.

Room frame: metres, y up. The camera has no roll:
    forward = (sin yaw cos pitch, sin pitch, cos yaw cos pitch),  right = (-cos yaw, 0, sin yaw).
Screen: u, v = fractions of the frame's width and height, v measured DOWN (eyes a third from the top: v = .33).
tu, tv = tan of half the horizontal / vertical angle of view. Only numpy and math: Blender imports this file too.

One definition of the angle of view, the same as the Blender camera (sensor_fit AUTO, sensor_width = 34.61 / crop):
phones print the 35 mm equivalent for the DIAGONAL of the 4:3 photo, whose long side is then 34.61 mm; 16:9 video keeps the
long side and loses the stabilisation margin (`crop`).
"""
import math
from ._jit import jit

LONG43 = math.hypot(36, 24) * 4 / 5
ASPECTS = {"16:9": 16 / 9, "9:16": 9 / 16, "4:3": 4 / 3, "3:4": 3 / 4, "1:1": 1., "4:5": 4 / 5}
PHONE = {"lenses": {"0.5x": 14, "1x": 26, "2x": 52}, "video_crop": 1.1}


def half_tans(mm, aspect="16:9", crop=1.):
    """(tu, tv) of a lens of `mm` equivalent; aspect = name or width / height."""
    a = ASPECTS[aspect] if isinstance(aspect, str) else aspect
    r = max(a, 1 / a)
    tl = LONG43 * (1 if r >= 4 / 3 - 1e-9 else .75 * r) / crop / 2 / mm      # squarer than 4:3: the short side is the limit
    return (tl, tl / a) if a >= 1 else (tl * a, tl)


def lenses(J):
    """{"1x": mm}, video crop. Defaults: an iPhone 16 (26 mm main) and an ASSUMED 10 % stabilisation crop."""
    p = {**PHONE, **(J.get("phone") or {})}
    return {k: float(v) for k, v in p["lenses"].items()}, float(p["video_crop"])


@jit
def aim(cx, cy, cz, px, py, pz, u, v, tu, tv):
    """Pan and tilt that put point P exactly at screen (u, v) seen from C. -> yaw, pitch, depth of P along the axis, possible?"""
    dx, dy, dz = px - cx, py - cy, pz - cz
    a, b = (2 * u - 1) * tu, (1 - 2 * v) * tv
    z = math.sqrt((dx * dx + dy * dy + dz * dz) / (1 + a * a + b * b))
    s = dy / (z * math.sqrt(1 + b * b)) if z > 1e-6 else 2.
    if abs(s) > 1:
        return 0., 0., 0., False
    pitch = math.asin(s) - math.atan(b)
    h = z * (math.cos(pitch) - b * math.sin(pitch))                          # part of P - C along the horizontal heading
    return math.atan2(dx, dz) + math.atan2(a * z, h), pitch, z, True


@jit
def project(cx, cy, cz, yaw, pitch, tu, tv, px, py, pz):
    """Screen u, v and depth of a point. Depth <= 0: behind the camera, u and v mean nothing."""
    dx, dy, dz = px - cx, py - cy, pz - cz
    c, s, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    z = dx * s * cp + dy * sp + dz * c * cp
    q = z if abs(z) > 1e-9 else 1e-9
    return .5 + .5 * (-c * dx + s * dz) / q / tu, .5 - .5 * (-s * sp * dx + cp * dy - c * sp * dz) / q / tv, z


def look(pos, look_at):
    """yaw, pitch (radians) of a camera at pos looking at a point."""
    d = [look_at[i] - pos[i] for i in range(3)]
    return math.atan2(d[0], d[2]), math.atan2(d[1], math.hypot(d[0], d[2]))


def look_at(pos, yaw, pitch, dist=1.):
    return [pos[0] + dist * math.sin(yaw) * math.cos(pitch), pos[1] + dist * math.sin(pitch), pos[2] + dist * math.cos(yaw) * math.cos(pitch)]


def distance_two_heights(y_top, y_bot, cam_y, v_top, v_bot, tu, tv, u=.5):
    """Horizontal distance at which a vertical line from y_bot to y_top spans exactly v_top..v_bot of the frame, or None.
    Closed form at u = .5 (inscribed angle: the camera sits on a circle through both ends), secant steps otherwise."""
    al = math.atan((1 - 2 * v_top) * tv) - math.atan((1 - 2 * v_bot) * tv)
    L = y_top - y_bot
    R, e = L / 2 / math.sin(al), cam_y - (y_top + y_bot) / 2
    if abs(e) > R:
        return None
    D0 = (L / 2 / math.tan(al) + math.sqrt(R * R - e * e)) * math.sqrt(1 + ((2 * u - 1) * tu) ** 2)
    if abs(u - .5) < 1e-9:
        return D0

    def err(D):
        yaw, pitch, _, _ = aim(0., cam_y, 0., 0., y_top, D, u, v_top, tu, tv)
        return project(0., cam_y, 0., yaw, pitch, tu, tv, 0., y_bot, D)[1] - v_bot
    D1, e0 = D0 * 1.02, err(D0)
    for _ in range(8):
        e1 = err(D1)
        if abs(e1 - e0) < 1e-13:
            break
        D0, D1, e0 = D1, max(.05, D1 - e1 * (D1 - D0) / (e1 - e0)), e1
    return D1 if abs(err(D1)) < 1e-6 else None                               # closer than about 30 cm with a very wide lens it does not settle


def two_anchors(S, O, D, u_s, u_o, tu):
    """Plan positions of the camera (0 to 2) at horizontal distance D from the person S that show S at u_s and the object O at
    u_o. S, O = (x, z). Exact for a level camera. For wishes such as "me on the left, the lamp on the right"."""
    lx, lz = O[0] - S[0], O[1] - S[1]
    L = math.hypot(lx, lz)
    g = math.atan((2 * u_o - 1) * tu) - math.atan((2 * u_s - 1) * tu)         # angle from S to O as seen by the camera, right positive
    disc = L * L - (D * math.sin(g)) ** 2
    if disc < 0 or L < 1e-6:
        return []
    out, base = [], math.atan2(lx, lz)
    for sg in (1, -1):
        X = D * math.cos(g) + sg * math.sqrt(disc)                            # camera to object
        c = (L * L + D * D - X * X) / (2 * L * D)
        if X <= .05 or abs(c) > 1:
            continue
        for b in (base - math.acos(c), base + math.acos(c)):
            C = (S[0] + D * math.sin(b), S[1] + D * math.cos(b))
            seen = math.atan2(O[0] - C[0], O[1] - C[1]) - math.atan2(S[0] - C[0], S[1] - C[1])
            if abs(-((seen + math.pi) % (2 * math.pi) - math.pi) - g) < 1e-6 and not any(math.dist(C, q) < 1e-6 for q in out):
                out.append(C)
    return out


def solve(eyes, azimuth_deg, head_frac, mm, aspect="16:9", crop=1., head_h=.22, u=None, v=.34, above_deg=2., turned_deg=0.):
    """The framing of docs/research/composition-math.md section 6: no search needed once these are chosen.

    eyes = [x, y, z]; azimuth_deg = direction from the person to the camera (0 = +z, 90 = +x); head_frac = head height / frame
    height; turned_deg = where the person faces, + = towards frame right (leaves space on that side); above_deg = how high the
    camera looks down on the eyes. -> dict(pos, look_at, yaw, pitch, dist)"""
    tu, tv = half_tans(mm, aspect, crop)
    D = head_h / (2 * tv) / head_frac
    if u is None:
        u = .5 - (.08 if turned_deg > 12 else -.08 if turned_deg < -12 else 0)
    a, e = math.radians(azimuth_deg), math.radians(above_deg)
    pos = [eyes[0] + D * math.cos(e) * math.sin(a), eyes[1] + D * math.sin(e), eyes[2] + D * math.cos(e) * math.cos(a)]
    yaw, pitch, _, _ = aim(*pos, *eyes, u, v, tu, tv)
    return dict(pos=pos, look_at=look_at(pos, yaw, pitch, D), yaw=yaw, pitch=pitch, dist=D)
