"""Stand-in composition score, split into tiers so that the search can bound what it has not computed yet.

candidate p (float64, 11): 0 sx 1 sz (subject on the floor) 2 posture (0 stand, 1 sit) 3 cx 4 cy 5 cz (camera)
                           6 u 7 v (where the eyes go on screen) 8 face (rad, facing minus direction to the camera) 9 lens 10 aspect
score = V * (A + R):  A = analytic terms, weights sum to WA;  R = terms read off the ID/depth buffer, weights sum to WR = 1 - WA;
V = visibility gate in [0, 1].  So  A + WR  is an upper bound on the score of anything not rendered yet.
The weights and shapes are placeholders: the real ones come from docs/research/composition (other branch). Only the structure matters here.
"""
import math
import numpy as np
import numba as nb
from render import F, FM, raster_into, _draw
from framing import aim, LENSES, ASPECTS, half_tans
from rooms import HEAD, TORSO, LEGS

NP = 11
EYE = np.array([1.60, 1.18])                 # eye / head-centre height, standing and sitting
HEAD_R = 0.12
TANS = np.array([[half_tans(f, a) for a in ASPECTS] for f in LENSES])       # [lens, aspect] -> tu, tv

#            size  height pitch persp  bgdist face  place light
WA_T = np.array([.10, .07, .05, .09, .09, .05, .05, .08])
#            clean clutter balance edge layers floorceil frame
WR_T = np.array([.10, .06, .08, .05, .05, .03, .05])
WA, WR = float(WA_T.sum()), float(WR_T.sum())
assert abs(WA + WR - 1) < 1e-9


@nb.njit(cache=True, fastmath=FM, error_model="numpy")
def nearest(boxes, ox, oy, oz, dx, dy, dz, skip_t=0.):
    """distance (in units of d) to the first box hit after skip_t, and its id"""
    best, bid = 1e9, 255
    for k in range(len(boxes)):
        c, s = boxes[k, 6], boxes[k, 7]
        px, py, pz = ox - boxes[k, 0], oy - boxes[k, 1], oz - boxes[k, 2]
        lx, lz = c * px - s * pz, s * px + c * pz
        ex, ez = c * dx - s * dz, s * dx + c * dz
        ix, iy, iz = 1 / (ex if abs(ex) > 1e-9 else 1e-9), 1 / (dy if abs(dy) > 1e-9 else 1e-9), 1 / (ez if abs(ez) > 1e-9 else 1e-9)
        a, b = -lx * ix, boxes[k, 3] * abs(ix)
        tn, tf = a - b, a + b
        a, b = -py * iy, boxes[k, 4] * abs(iy)
        tn, tf = max(tn, a - b), min(tf, a + b)
        a, b = -lz * iz, boxes[k, 5] * abs(iz)
        tn, tf = max(tn, a - b), min(tf, a + b)
        if tn <= tf and tn > skip_t and tn < best:
            best, bid = tn, k
    return best, bid


@nb.njit(cache=True)
def seen(boxes, ax, ay, az, bx, by, bz):
    t, _ = nearest(boxes, ax, ay, az, bx - ax, by - ay, bz - az)
    return t >= 1.


@nb.njit(cache=True)
def visibility(boxes, sx, ey, sz, cx, cy, cz):
    """share of 9 points on the head and shoulders that the camera position sees (does not depend on pan, tilt or lens)"""
    dx, dz = cx - sx, cz - sz
    n = math.sqrt(dx * dx + dz * dz) + 1e-9
    rx, rz = -dz / n, dx / n
    ok = 0
    for (a, h) in ((0., 0.), (-.1, 0.), (.1, 0.), (0., .11), (0., -.12), (-.2, -.28), (.2, -.28), (0., -.3), (0., -.5)):
        ok += seen(boxes, sx + a * rx, ey + h, sz + a * rz, cx, cy, cz)
    return ok / 9


@nb.njit(cache=True)
def face_lights(boxes, lights, sx, ey, sz, out):
    """out[m] = 1 if light m reaches the head"""
    for m in range(len(lights)):
        out[m] = 1. if seen(boxes, sx, ey, sz, lights[m, 0], lights[m, 1], lights[m, 2]) else 0.


@nb.njit(cache=True, inline="always")
def plateau(x, lo, hi, soft):
    """1 inside [lo, hi], falling off as a gaussian of width soft outside"""
    d = lo - x if x < lo else (x - hi if x > hi else 0.)
    return math.exp(-(d / soft) ** 2)


@nb.njit(cache=True)
def analytic(p, tans, eye, wa, lights, lvis, bgdist, cam):
    """Fills cam (x y z yaw pitch tu tv) and returns (A, head-height fraction); A = -1 when the framing is impossible."""
    ey = eye[int(p[2])]
    asp = int(p[10])
    tu, tv = tans[int(p[9]), asp, 0], tans[int(p[9]), asp, 1]
    yaw, pitch, z, ok = aim(p[3], p[4], p[5], p[0], ey, p[1], p[6], p[7], tu, tv)
    if not ok or abs(pitch) > .6:
        return -1., 0.
    cam[0], cam[1], cam[2], cam[3], cam[4], cam[5], cam[6] = p[3], p[4], p[5], yaw, pitch, tu, tv
    hf = 2 * HEAD_R / (2 * tv * z)
    if hf < .05 or hf > .55:
        return -1., hf
    dx, dz = p[3] - p[0], p[5] - p[1]
    dist = math.sqrt(dx * dx + dz * dz)
    q_size = plateau(math.log(hf), math.log(.17), math.log(.30), .45) if asp == 0 else plateau(math.log(hf), math.log(.11), math.log(.20), .45)
    q_height = plateau(p[4] - ey, -.10, .08, .22)
    q_pitch = plateau(abs(pitch), 0., .05, .16)
    q_persp = 1 / (1 + math.exp(-(dist - .95) / .12))
    q_bg = 1 - math.exp(-bgdist / .8)
    q_face = plateau(abs(p[8]), .25, .55, .35)
    if asp == 0:                                              # thirds, with look room in the direction the person faces
        q_place = plateau(abs(p[6]), .28, .38, .22)
        # face > 0 turns the nose to screen right, so the open side is on the right when u < 0
        q_place *= 1. if abs(p[6]) < .1 or p[8] * p[6] <= 0 else .55
    else:
        q_place = plateau(abs(p[6]), 0., .12, .25)
    q_place *= plateau(p[7], .28, .42, .2)
    # light: key 20-60 deg off the nose, little light from behind in frame
    faz = math.atan2(dx, dz) + p[8]
    fx, fz = math.sin(faz), math.cos(faz)
    Ef, Ek, kc, back = 1e-6, 0., 1., 0.
    for m in range(len(lights)):
        lx, ly, lz = lights[m, 0] - p[0], lights[m, 1] - ey, lights[m, 2] - p[1]
        r2 = lx * lx + ly * ly + lz * lz + .04
        c = (lx * fx + lz * fz) / math.sqrt(r2)
        e = lights[m, 3] / r2 * lvis[m]
        if c > 0:
            Ef += e * c
            if e * c > Ek: Ek, kc = e * c, c
        else:
            back += e * -c
    q_light = (1 - math.exp(-Ef / 60)) * plateau(math.acos(min(1., kc)), .35, 1.05, .4) * (1 - .6 * back / (back + Ef + 20))
    A = (wa[0] * q_size + wa[1] * q_height + wa[2] * q_pitch + wa[3] * q_persp + wa[4] * q_bg + wa[5] * q_face + wa[6] * q_place + wa[7] * q_light)
    return A, hf


@nb.njit(cache=True, fastmath=FM, error_model="numpy")
def draw_subject(p, eye, cam, ids, iz, V):
    """boxes for torso and legs, a sphere for the head. Returns visible and total head pixels, head centre and radius in pixels."""
    H, W = ids.shape
    ey = eye[int(p[2])]
    x, y, z, yaw, pitch, tu, tv = cam[0], cam[1], cam[2], cam[3], cam[4], cam[5], cam[6]
    cy, sy, cp, sp = F(math.cos(yaw)), F(math.sin(yaw)), F(math.cos(pitch)), F(math.sin(pitch))
    faz = math.atan2(p[3] - p[0], p[5] - p[1]) + p[8]
    c, s = math.cos(faz), math.sin(faz)
    b = np.empty(8, np.float32)
    b[0], b[2], b[6], b[7] = p[0], p[1], c, s
    b[1], b[3], b[4], b[5] = ey - .42, .22, .27, .11
    _draw(b, TORSO, x, y, z, cy, sy, cp, sp, tu, tv, ids, iz, V)
    if p[2] < .5:
        hip = ey - .69
        b[1], b[3], b[4], b[5] = hip / 2, .17, hip / 2, .10
    else:
        b[1], b[3], b[4], b[5] = .27, .20, .27, .28
        b[0], b[2] = p[0] + .2 * s, p[1] + .2 * c
    _draw(b, LEGS, x, y, z, cy, sy, cp, sp, tu, tv, ids, iz, V)
    # head
    ox, oy, oz = F(p[0]) - x, F(ey) - y, F(p[1]) - z
    X, Y, Z = -cy * ox + sy * oz, -sy * sp * ox + cp * oy - cy * sp * oz, sy * cp * ox + sp * oy + cy * cp * oz
    R = F(HEAD_R)
    sx, syy = F(2) * tu / F(W), F(2) * tv / F(H)
    hx, hy, hr = (X / Z + tu) / sx, (tv - Y / Z) / syy, R / Z / syy
    r0, r1 = max(0, int(hy - 1.3 * hr - 1)), min(H, int(hy + 1.3 * hr + 2))
    c0, c1 = max(0, int(hx - 1.3 * hr - 1)), min(W, int(hx + 1.3 * hr + 2))
    C = X * X + Y * Y + Z * Z - R * R
    nv, nt = 0, 0
    for r in range(r0, r1):
        gy = tv - (F(r) + F(.5)) * syy
        for q in range(c0, c1):
            gx = (F(q) + F(.5)) * sx - tu
            A, B = gx * gx + gy * gy + F(1), gx * X + gy * Y + Z
            D = B * B - A * C
            if D > 0:
                nt += 1
                w = A / (B - math.sqrt(D))
                if w > iz[r, q]:
                    iz[r, q] = w; ids[r, q] = HEAD; nv += 1
    return nv, nt, hx, hy, hr


@nb.njit(cache=True, fastmath=FM, error_model="numpy")
def rendered(p, interest, flag, wr, ids, iz, head, qs, sig):
    """R (and the individual qualities in qs) from the finished ID/depth buffer; also returns the visibility gate V."""
    H, W = ids.shape
    nv, nt, hx, hy, hr = head
    n = len(interest)
    area = np.zeros(256, np.float32); sumx = np.zeros(256, np.float32); border = np.zeros(256, np.float32)
    x0 = np.full(256, 9999, np.int32); x1 = np.full(256, -1, np.int32); y0 = np.full(256, 9999, np.int32); y1 = np.full(256, -1, np.int32)
    edges, ring_e, ring_n, fg, near_bg = 0, 0, 0, 0, 0
    zh = iz[min(H - 1, max(0, int(hy))), min(W - 1, max(0, int(hx)))]
    rr0, rr1 = F((1.15 * hr) ** 2), F((1.9 * hr) ** 2)
    rmax = 1.9 * hr
    for r in range(H):
        prev = ids[r, 0]
        inrow = abs(r + .5 - hy) < rmax
        start = 0
        for q in range(1, W + 1):                      # run-length over the row: objects are wide, so this is much cheaper than per pixel
            cur = ids[r, q] if q < W else -1
            if cur != prev:
                L = q - start
                area[prev] += L; sumx[prev] += F(.5) * (start + q) * L
                x0[prev] = min(x0[prev], start); x1[prev] = max(x1[prev], q - 1)
                y0[prev] = min(y0[prev], r); y1[prev] = max(y1[prev], r)
                if q < W and prev < 200 and cur < 200: edges += 1
                prev, start = cur, q
        border[ids[r, 0]] += 1; border[ids[r, W - 1]] += 1
        if inrow:
            for q in range(max(0, int(hx - rmax)), min(W - 1, int(hx + rmax) + 1)):
                d2 = (q + F(.5) - hx) ** 2 + (r + F(.5) - hy) ** 2
                if rr0 < d2 < rr1 and ids[r, q] < 200:
                    ring_n += 1
                    if ids[r, q + 1] < 200 and ids[r, q + 1] != ids[r, q]: ring_e += 1
                    if r + 1 < H and ids[r + 1, q] < 200 and ids[r + 1, q] != ids[r, q]: ring_e += 1
    for r in range(H - 1):
        e = 0
        for q in range(W):
            e += (ids[r, q] != ids[r + 1, q]) & (ids[r, q] < 200) & (ids[r + 1, q] < 200)
        edges += e
    for q in range(W):
        border[ids[0, q]] += 1; border[ids[H - 1, q]] += .3         # things leaving at the bottom are normal
    for r in range(0, H, 2):
        for q in range(0, W, 2):
            fg += (iz[r, q] > 1.25 * zh) & (ids[r, q] < 200)
            near_bg += (iz[r, q] > .6 * zh) & (iz[r, q] <= 1.25 * zh) & (ids[r, q] < 200)
    # furniture in front of the chest: foreground is only nice next to the person
    cov, cn = 0, 0
    for r in range(max(0, int(hy + 1.1 * hr)), min(H, int(hy + 4.2 * hr))):
        for q in range(max(0, int(hx - 1.6 * hr)), min(W, int(hx + 1.6 * hr) + 1)):
            cn += 1
            cov += (ids[r, q] < 200) & (iz[r, q] > zh)
    N = F(W * H)
    # what the picture consists of: area share per object, weighted by how much one notices it; all bare walls count as one thing
    sig[:] = F(0)
    for k in range(n):
        if flag[k] == 0: sig[min(k, 2)] += F(.15) * area[k] / N
        else: sig[k] = (F(.3) + interest[k]) * area[k] / N
    # 1 clean outline around the head
    qs[0] = math.exp(-ring_e / (1.2 * hr + 1))
    # 2 background busyness: some structure, not a mess
    e = edges / F(W + H)
    qs[1] = plateau(e, .8, 2.2, 1.2)
    # 3 balance: interesting things opposite the subject; 4 interesting things cut by the frame edge
    ms, mx, cut, best = 0., 0., 0., 0.
    su = p[6]
    for k in range(2, n):
        if area[k] > 0:
            w = interest[k] * min(area[k] / N / .04, 1.)
            uc = (sumx[k] / area[k]) / W * 2 - 1
            ms += w; mx += w * uc
            cut += interest[k] * border[k]
            tgt = -.4 if su > .1 else (.4 if su < -.1 else (.55 if uc > 0 else -.55))
            best = max(best, w * math.exp(-((uc - tgt) / .3) ** 2))
    cen = (1.6 * su + mx) / (1.6 + ms)
    qs[2] = .5 * plateau(abs(cen), 0., .06, .22) + .5 * min(1., best / .5)
    qs[3] = 1 - min(1., cut / (.35 * (W + H)))
    # 5 depth layers: a bit of foreground and a background that is clearly further than the subject
    N4 = N / 4
    qs[4] = .4 * plateau(fg / N4, .03, .18, .06) + .6 * (1 - min(1., near_bg / N4 / .35))
    # 6 not much ceiling
    qs[5] = plateau(area[1] / N, 0., .08, .12)
    # 7 frame in frame
    qf = 0.
    for k in range(2, n):
        if flag[k] == 2 and area[k] > 0:
            m = min(min(hx - x0[k], x1[k] + 1 - hx), min(hy - y0[k], y1[k] + 1 - hy)) / hr
            cutsides = (x0[k] == 0) + (x1[k] == W - 1) + (y0[k] == 0)
            if m > 1. and cutsides <= 1:
                qf = max(qf, min(1., (m - 1) / .5 + .5))
    qs[6] = qf
    R = 0.
    for i in range(7):
        R += wr[i] * qs[i]
    vis = nv / nt if nt > 0 else 0.
    # share of the sphere that is inside the frame at all
    full = math.pi * hr * hr
    vis *= min(1., nt / (.8 * full + 1e-6)) if nt > 0 else 0.
    t = min(1., max(0., (vis - .6) / .35))
    g = max(0., 1 - 2.5 * cov / max(cn, 1))
    return R, t * t * (3 - 2 * t) * g


@nb.njit(cache=True)
def size_for(npx, asp, tu, tv):
    if asp == 0:
        return npx, int(round(npx * 9 / 16))
    return int(round(npx * 9 / 16)), npx


@nb.njit(cache=True, parallel=True)
def evaluate(P, boxes, interest, flag, lights, tans, eye, wa, wr, npx, do_render):
    """Full score of candidates P. out: score, A, R, V, head fraction, table visibility, 7 rendered qualities, yaw, pitch.
    sig: per-object picture signature, for telling shots apart"""
    n = len(P)
    out = np.zeros((n, 15), np.float32)
    sig = np.zeros((n, len(boxes)), np.float32)
    chunk = 16
    for j in nb.prange((n + chunk - 1) // chunk):
        s = int(round(npx * 9 / 16))
        bufs = (np.empty((s, npx), np.int32), np.empty((npx, s), np.int32))
        zb = (np.empty((s, npx), np.float32), np.empty((npx, s), np.float32))
        cam, V, qs, lv = np.empty(7, np.float32), np.empty((8, 3), np.float32), np.zeros(7), np.empty(len(lights))
        for i in range(j * chunk, min(n, (j + 1) * chunk)):
            p = P[i]
            ey = eye[int(p[2])]
            face_lights(boxes, lights, p[0], ey, p[1], lv)
            d, _ = nearest(boxes, p[3], p[4], p[5], p[0] - p[3], ey - p[4], p[1] - p[5], 1.)
            L = math.sqrt((p[0] - p[3]) ** 2 + (ey - p[4]) ** 2 + (p[1] - p[5]) ** 2)
            A, hf = analytic(p, tans, eye, wa, lights, lv, (d - 1) * L, cam)
            vt = visibility(boxes, p[0], ey, p[1], p[3], p[4], p[5])
            out[i, 1], out[i, 4], out[i, 5], out[i, 13], out[i, 14] = A, hf, vt, cam[3], cam[4]
            if A < 0 or vt < .5:
                out[i, 0] = -1.
                continue
            if do_render:
                k = int(p[10])
                ids, iz = (bufs[0], zb[0]) if k == 0 else (bufs[1], zb[1])
                raster_into(boxes, cam, ids, iz)
                h = draw_subject(p, eye, cam, ids, iz, V)
                R, vg = rendered(p, interest, flag, wr, ids, iz, h, qs, sig[i])
                out[i, 0], out[i, 2], out[i, 3] = vg * (A + R), R, vg
                for m in range(7): out[i, 6 + m] = qs[m]
            else:
                out[i, 0] = A
    return out, sig
