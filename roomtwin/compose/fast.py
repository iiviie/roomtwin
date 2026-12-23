"""The compiled twin of view.py: draws, measures and scores a small picture in about 0.05 ms on one core. Same formulas (terms.py,
scene.py and view.arithmetic are shared code), different drawing: only the faces turned to the camera, by homogeneous edge functions,
so that boxes partly behind the camera need no clipping (Olano & Greer 1997). tests/compose/test_same_score.py compares the two."""
import math
import numpy as np
import numba as nb
from . import framing, terms
from ._jit import compiled
from .person import CHEST, HEAD
from .scene import DARK_FACE, HIGHLIGHT, NPART, expose, glare, lit_side, person_light, to_lab
from .terms import (BALANCE, BROLL, CLEAR, CLUTTER, CLUTTER_RING, FRAME_IN, FRONT, GAP, IDEA, IDEA0, LAMPS, LAYERS, LIGHT, LINES, MERGER, NT, PLACE_X, RIVALS, SEPARATION, SETTING, THIRD, TIDY)
from .view import (CHAIR, CX, CY, CZ, EDGE, HERO, HH, HX, HY, NV, NX, PITCH, POSE, PX, PYAW, PZ, TU, TV, MESSY, VCHIN, VCROWN, VE, VNECK, YAW, ZE, arithmetic, around, ends, mirror_seen,
                   picture_bits)

F = np.float32
FM = {"contract", "arcp", "nsz", "reassoc"}        # fast maths, but infinities and NaN keep their meaning
fast = compiled(fastmath=FM, error_model="numpy")
inline = compiled(fastmath=FM, error_model="numpy", inline="always")


@inline
def _quad(ids, iz, V, a, b, c, d, k, W, H, tu, tv, r0, r1):
    """Convex quad V[a..d] in camera space (right, up, forward) into the buffers, nearest wins."""
    sx, sy = F(2) * tu / F(W), F(2) * tv / F(H); x0, y0 = -tu + F(.5) * sx, tv - F(.5) * sy
    e1x, e1y, e1z = V[b, 0] - V[a, 0], V[b, 1] - V[a, 1], V[b, 2] - V[a, 2]; e2x, e2y, e2z = V[d, 0] - V[a, 0], V[d, 1] - V[a, 1], V[d, 2] - V[a, 2]
    nx, ny, nz = e1y * e2z - e1z * e2y, e1z * e2x - e1x * e2z, e1x * e2y - e1y * e2x; q = nx * V[a, 0] + ny * V[a, 1] + nz * V[a, 2]
    if abs(q) < F(1e-9): return
    iq = F(1) / q; nx, ny, nz = nx * iq, ny * iq, nz * iq; sg = F(1) if q > 0 else F(-1)               # plane n . p = 1, so 1 / z = n . (x, y, 1)
    kx = np.empty(4, np.float32); kc = np.empty(4, np.float32); side = np.empty(4, np.int8); idx = (a, b, c, d)
    for i in range(4):
        p, s = idx[i], idx[(i + 1) & 3]
        ex = (V[p, 1] * V[s, 2] - V[p, 2] * V[s, 1]) * sg; ey = (V[p, 2] * V[s, 0] - V[p, 0] * V[s, 2]) * sg; ez = (V[p, 0] * V[s, 1] - V[p, 1] * V[s, 0]) * sg
        if abs(ex) > F(1e-9): side[i] = 1 if ex > 0 else -1; kx[i], kc[i] = -ey / ex, -ez / ex         # x >= or <= kx y + kc
        else: side[i] = 0; kx[i], kc[i] = ey, ez
    ix = F(1) / sx
    for r in range(r0, r1):
        y = y0 - F(r) * sy; lo, hi, ok = -F(1e6), F(1e6), True
        for i in range(4):
            v = kx[i] * y + kc[i]
            if side[i] > 0: lo = max(lo, v)
            elif side[i] < 0: hi = min(hi, v)
            elif v < 0: ok = False
        if not ok or lo > hi: continue
        c0, c1 = int(max(math.ceil((lo - x0) * ix), F(0))), int(min(math.floor((hi - x0) * ix) + F(1), F(W))); w0, dw = nx * x0 + ny * y + nz, nx * sx
        for p in range(c0, c1):
            w = w0 + F(p) * dw; hit = w > iz[r, p]; iz[r, p] = w if hit else iz[r, p]; ids[r, p] = k if hit else ids[r, p]


@inline
def _rows(V, n, tv, H):
    """Rows a set of camera-space corners can touch; (0, 0) = none."""
    lo, hi, near, front = F(1e9), F(-1e9), False, False
    for i in range(n):
        if V[i, 2] < F(.02): near = True
        else: v = V[i, 1] / V[i, 2]; lo, hi, front = min(lo, v), max(hi, v), True
    if not front: return 0, 0
    if near: return 0, H
    if lo > tv or hi < -tv: return 0, 0
    s = F(2) * tv / F(H); return max(0, int((tv - min(hi, tv)) / s - F(.5))), min(H, int((tv - max(lo, -tv)) / s + F(1.5)))


FACE = np.array([(1, 3, 7, 5), (0, 2, 6, 4), (2, 3, 7, 6), (0, 1, 5, 4), (4, 5, 7, 6), (0, 1, 3, 2)])       # corners of the faces +x -x +y -y +z -z; bit 0, 1, 2 of a corner = its x, y, z side


@inline
def _box(b, k, C, W, H, ids, iz, V):
    """The at most three visible faces of a box; ids k .. k + 5 = +x -x +y -y +z -z. C: x y z cos sin(yaw) cos sin(pitch) tu tv."""
    cy, sy, cp, sp, tu, tv = C[3], C[4], C[5], C[6], C[7], C[8]; c, s, hx, hy, hz = b[6], b[7], b[3], b[4], b[5]; ox, oy, oz = C[0] - b[0], C[1] - b[1], C[2] - b[2]
    zc, uc, vc, R = -(ox * sy * cp + oy * sp + oz * cy * cp), cy * ox - sy * oz, sy * sp * ox - cp * oy + cy * sp * oz, math.sqrt(hx * hx + hy * hy + hz * hz)
    if zc < -R or abs(uc) - zc * tu > R * math.sqrt(F(1) + tu * tu) or abs(vc) - zc * tv > R * math.sqrt(F(1) + tv * tv): return
    for i in range(8):
        lx, ly, lz = (hx if i & 1 else -hx), (hy if i & 2 else -hy), (hz if i & 4 else -hz); wx, wy, wz = c * lx + s * lz - ox, ly - oy, -s * lx + c * lz - oz
        V[i, 0], V[i, 1], V[i, 2] = -cy * wx + sy * wz, -sy * sp * wx + cp * wy - cy * sp * wz, sy * cp * wx + sp * wy + cy * cp * wz
    r0, r1 = _rows(V, 8, tv, H)
    if r1 <= r0: return
    lx, lz = c * ox - s * oz, s * ox + c * oz
    for a in range(3):                             # one call in a loop: six calls would be compiled six times, which once took half of the minute a first run needs
        v, h = (lx, hx) if a == 0 else (oy, hy) if a == 1 else (lz, hz)
        if abs(v) > h: q = FACE[2 * a + (v < 0)]; _quad(ids, iz, V, q[0], q[1], q[2], q[3], k + 2 * a + (v < 0), W, H, tu, tv, r0, r1)


@fast
def _person(A, P, C, W, H, first, own, near, cls):
    """Ellipsoids of the body: exact outline rectangle from the projected quadric, then ray against unit sphere."""
    k = int(P[POSE]); cc, ss = math.cos(P[PYAW]), math.sin(P[PYAW]); cy, sy, cp, sp, tu, tv = C[3], C[4], C[5], C[6], C[7], C[8]
    fw, rt, up = (sy * cp, sp, cy * cp), (-cy, 0., sy), (-sy * sp, cp, -cy * sp); sx, syy = 2 * tu / W, 2 * tv / H
    M = np.empty((3, 3)); m = np.empty((3, 4), np.float32)
    for i in range(A.solid_c.shape[1]):
        a = A.solid_c[k, i]; ox, oy, oz = C[0] - (P[PX] + cc * a[0] + ss * a[2]), C[1] - a[1], C[2] - (P[PZ] - ss * a[0] + cc * a[2])
        w = A.solid_w[k, i]
        for r in range(3):                         # w . (rotation room -> person)
            M[r, 0], M[r, 1], M[r, 2] = w[r, 0] * cc + w[r, 2] * ss, w[r, 1], -w[r, 0] * ss + w[r, 2] * cc
        X, Y, Z = -(ox * rt[0] + oz * rt[2]), -(ox * up[0] + oy * up[1] + oz * up[2]), -(ox * fw[0] + oy * fw[1] + oz * fw[2]); sxx = sxz = szz = syy_ = syz = 0.
        for r in range(3):                         # rows of w are axis / radius: axis * radius = row / |row|^2
            n2 = M[r, 0] ** 2 + M[r, 1] ** 2 + M[r, 2] ** 2
            u, v, t = (M[r, 0] * rt[0] + M[r, 2] * rt[2]) / n2, (M[r, 0] * up[0] + M[r, 1] * up[1] + M[r, 2] * up[2]) / n2, (M[r, 0] * fw[0] + M[r, 1] * fw[1] + M[r, 2] * fw[2]) / n2
            sxx += u * u; sxz += u * t; szz += t * t; syy_ += v * v; syz += v * t
        q = Z * Z - szz
        if Z <= 0 or q <= 1e-6: continue
        bx, by = X * Z - sxz, Y * Z - syz; dx, dy = math.sqrt(max(bx * bx - q * (X * X - sxx), 0.)), math.sqrt(max(by * by - q * (Y * Y - syy_), 0.))
        c0, c1 = max(0, int(((bx - dx) / q + tu) / sx - .5)), min(W, int(((bx + dx) / q + tu) / sx + 1.5)); r0, r1 = max(0, int((tv - (by + dy) / q) / syy - .5)), min(H, int((tv - (by - dy) / q) / syy + 1.5))
        if c0 >= c1 or r0 >= r1: continue
        for r in range(3):
            m[r, 0] = M[r, 0] * fw[0] + M[r, 1] * fw[1] + M[r, 2] * fw[2]; m[r, 1] = M[r, 0] * rt[0] + M[r, 2] * rt[2]; m[r, 2] = M[r, 0] * up[0] + M[r, 1] * up[1] + M[r, 2] * up[2]
            m[r, 3] = M[r, 0] * ox + M[r, 1] * oy + M[r, 2] * oz
        e = m[0, 3] ** 2 + m[1, 3] ** 2 + m[2, 3] ** 2 - F(1); col, kind = first + A.solid_col[i], A.solid_cls[i]
        if e <= F(1e-4): continue
        for r in range(r0, r1):
            gy = F(tv - (r + .5) * syy); d0, d1, d2 = m[0, 0] + gy * m[0, 2], m[1, 0] + gy * m[1, 2], m[2, 0] + gy * m[2, 2]
            for c in range(c0, c1):
                gx = F((c + .5) * sx - tu); x, y, z = d0 + gx * m[0, 1], d1 + gx * m[1, 1], d2 + gx * m[2, 1]
                qa, qb = x * x + y * y + z * z, x * m[0, 3] + y * m[1, 3] + z * m[2, 3]; disc = qb * qb - qa * e
                if disc > 0 and qb < 0:
                    w1 = (-qb + math.sqrt(disc)) / e
                    if w1 > near[r, c]: near[r, c] = w1; own[r, c] = col; cls[r, c] = kind


@fast
def draw(A, P, C, ids, iz, own, near, cls, V):
    """Fill ids and iz with the room and the person (or hero). -> hidden share of (head or hero, chest, rest of the body), as view.render."""
    H, W = ids.shape; tu, tv = C[7], C[8]; nq = 2 + len(A.quads); nb_ = len(A.boxes); hero = int(P[HERO])
    for r in range(H):
        dy = C[6] + C[5] * (tv - (F(r) + F(.5)) * F(2) * tv / F(H)); f = dy < 0; w = -dy / C[1] if f else dy / (F(A.height) - C[1]); ids[r] = 0 if f else 1; iz[r] = w
    for i in range(len(A.quads)):
        q = A.quads[i]
        if (P[CX] - q[0, 0]) * A.qnorm[i, 0] + (P[CZ] - q[0, 2]) * A.qnorm[i, 2] <= 0: continue
        for j in range(4):
            x, y, z = F(q[j, 0]) - C[0], F(q[j, 1]) - C[1], F(q[j, 2]) - C[2]
            V[j, 0], V[j, 1], V[j, 2] = -C[3] * x + C[4] * z, -C[4] * C[6] * x + C[5] * y - C[3] * C[6] * z, C[4] * C[5] * x + C[6] * y + C[3] * C[5] * z
        r0, r1 = _rows(V, 4, tv, H)
        if r1 > r0: _quad(ids, iz, V, 0, 1, 2, 3, 2 + i, W, H, tu, tv, r0, r1)
    b = np.empty(8, np.float32); near[:] = F(0); cls[:] = 0; chair = P[CHAIR]
    for i in range(nb_):
        if chair == 2 and i >= A.chair0: break
        if chair == 1 and i >= A.chair0:
            L = A.chair_local[i - A.chair0]; c, s = math.cos(P[PYAW]), math.sin(P[PYAW]); b[0], b[1], b[2] = P[PX] + c * L[0] + s * L[2], L[1], P[PZ] - s * L[0] + c * L[2]
            b[3], b[4], b[5], b[6], b[7] = L[3], L[4], L[5], L[6] * c - L[7] * s, L[7] * c + L[6] * s
        else:
            for j in range(8): b[j] = A.boxes[i, j]
        mine = hero >= 0 and A.hero_box[hero, i]; _box(b, nq + 6 * i, C, W, H, own if mine else ids, near if mine else iz, V)
    if hero < 0 and P[POSE] >= 0: _person(A, P, C, W, H, nq + 6 * nb_, own, near, cls)
    n0 = n1 = n2 = h0 = h1 = 0; h2 = 0.; own0, own1 = nq + 6 * A.chair0, nq + 6 * nb_ if chair == 1 else -1
    for r in range(H):
        for c in range(W):
            if near[r, c] > 0:
                k = HEAD if hero >= 0 else cls[r, c]; front = near[r, c] > iz[r, c]; s = ids[r, c]
                if front: ids[r, c] = own[r, c]; iz[r, c] = near[r, c]
                if k == HEAD: n0 += 1; h0 += not front
                elif k == CHEST: n1 += 1; h1 += not front
                else:
                    n2 += 1
                    if not front and not own0 <= s < own1: h2 += A.cover[A.group[s]]
    return h0 / max(n0, 1), h1 / max(n1, 1), h2 / max(n2, n0, 1)


@fast
def _dilate(m, out, tmp, r, y0, y1, x0, x1):
    """out = pixels within r rows and columns of m, only inside the window; two passes of a running count."""
    H, W = m.shape
    for y in range(max(0, y0 - r), min(H, y1 + r)):
        n = 0
        for x in range(max(0, x0 - r), min(W, x0 + r)): n += m[y, x]
        for x in range(x0, x1):
            if x + r < W: n += m[y, x + r]
            if x - r - 1 >= max(0, x0 - r): n -= m[y, x - r - 1]
            tmp[y, x] = n > 0
    for x in range(x0, x1):
        n = 0
        for y in range(max(0, y0 - r), min(H, y0 + r)): n += tmp[y, x]
        for y in range(y0, y1):
            if y + r < H: n += tmp[y + r, x]
            if y - r - 1 >= max(0, y0 - r): n -= tmp[y - r - 1, x]
            out[y, x] = n > 0


@fast
def shade(A, P, C, cnt, lab, lit, order, lum):
    """Lab per visible surface, see view.shade. -> number of visible surfaces, stops, lux on the face"""
    ns = len(A.lum); room = ns - NPART; face, albedo, N = 0., .22, 0
    for i in range(room): lum[i] = A.lum[i]
    if P[POSE] >= 0:
        h = A.marks[int(P[POSE]), 4]; c, s = math.cos(P[PYAW]), math.sin(P[PYAW]); x, y, z = P[PX] + c * h[0] + s * h[2], h[1], P[PZ] - s * h[0] + c * h[2]
        vx, vy, vz = P[CX] - x, P[CY] - y, P[CZ] - z; n = math.sqrt(vx * vx + vy * vy + vz * vz); E = lit_side(A, lit, vx / n, vy / n, vz / n)
        for i in range(NPART): lum[room + i] = E * A.clothes[i] / math.pi
        face, albedo = lum[room], A.clothes[0]
    k = 0
    for i in range(ns):
        if cnt[i] > 0:                             # insertion sort: at most a few dozen surfaces are visible
            N += cnt[i]; j = k
            while j > 0 and lum[order[j - 1]] < lum[i]: order[j] = order[j - 1]; j -= 1
            order[j] = i; k += 1
    skip, high, med = int(HIGHLIGHT * N), 0., 0.; run = 0
    for j in range(k):
        a = run; run += cnt[order[j]]
        if a <= skip < run: high = lum[order[j]]
        if a <= N - 1 - N // 2 < run: med = lum[order[j]]
    if P[POSE] < 0:
        t = 0.
        for j in range(k): t += cnt[order[j]] * min(lum[order[j]], 8 * med)
        face = max(t / N, 1e-6)
    f = expose(face, albedo, high)
    for j in range(k): i = order[j]; lab[i, 0], lab[i, 1], lab[i, 2] = to_lab(f * lum[i], A.ca[i], A.cb[i])
    return k, max(0., math.log2(expose(face, albedo, 0.) / f)) if P[POSE] >= 0 else 0., face * math.pi / (albedo if P[POSE] >= 0 else .3)


@fast
def _lamps(A, P, ids, iz, subj, hero, right, ext, raw):
    """Small lamps that are on, see view.measure."""
    H, W = ids.shape; got, worth = np.zeros(16), np.zeros(16); hh = ext[HH]; hw = .72 * hh; asp = P[TU] / P[TV]
    for i in range(len(A.prac)):
        q = A.prac[i]; u, v, z = framing.project(P[CX], P[CY], P[CZ], P[YAW], P[PITCH], P[TU], P[TV], q[0], q[1], q[2])
        if z < (.4 if hero else .85) * ext[ZE] or z < .1 or not (0 <= u < 1 and 0 <= v < 1): continue
        x = u * asp; r, c = int(v * H), int(math.floor(x * H))
        if c >= W or (subj[ids[r, c]] and not hero) or iz[r, c] * (z - .13) > 1: continue
        k = int(q[4]) % 16; worth[k] = max(worth[k], q[5]); got[k] += q[3] * (1. if hero else terms.trap(math.hypot((x - ext[HX]) / (hw / 2), (v - ext[HY]) / (hh / 2)), 1.25, 1.9, 98., 99.))
        if (x * H > .5 * W) == right: raw[THIRD] = max(raw[THIRD], q[5] * min(1., got[k]))
    t = 1.
    for k in range(16): t *= 1 - worth[k] * min(1., got[k])
    raw[LAMPS] = 1 - t


@fast
def _tone(a, na, b, nb_): return terms.trap(abs(a / na - b / nb_), 4., 15., 998., 999.) if na > 0 and nb_ > 0 else 0.


@fast
def _side(A, ids, iz, lab, subj, ze, c0, step, all_L, all_n):
    """view.side_mass from column c0 on."""
    H, W = ids.shape; n = tot = near = 0; own = 0.; lim = F(1 / (ze + .3))
    for r in range(H):
        c = c0; w = 0
        while w < W and A.tall[A.group[ids[r, c]]] and not subj[ids[r, c]]: own += lab[ids[r, c], 0]; w += 1; c += step
        if w: n += 1; tot += w; near += iz[r, c0] > lim
    return terms.trap(n / H, .55, .85, 98., 99.) * terms.trap(tot / n / W, .03, .07, .24, .36) * (1. if 2 * near >= n else .5) * _tone(own, tot, all_L - own, all_n - tot) if n else 0.


@fast
def measure(A, P, ids, iz, lab, cnt, order, k, stops, lux, hidden, ext, col, raw, B, sig):
    """view.measure on surface numbers. B: scratch pictures (bool). sig: what the picture is made of, per group. -> foreground share"""
    H, W = ids.shape; ns = len(A.lum); room = ns - NPART; ng = len(A.notice); N = H * W; hero = col == BROLL; hi = int(P[HERO])
    hh, cx, cy, ze = ext[HH], ext[HX], ext[HY], ext[ZE]; hw = .72 * hh; px = 1. / H
    rival = A.rival_ms if col == 2 else A.rival; area = np.zeros(ng); subj = np.zeros(ns, np.bool_); off = np.zeros(ns, np.bool_); c0 = 2 + len(A.quads) + 6 * A.chair0
    for i in range(k): s = order[i]; g = A.group[s]; area[g] += cnt[s]; subj[s] = A.member[hi, g] if hero else s >= room; off[s] = subj[s] or (P[CHAIR] == 1 and c0 <= s < room)     # off: makes no background edges
    S, UP, R1, R2, IN, TMP = B[0], B[1], B[2], B[3], B[4], B[5]; nS = 0
    # visible brightness: median, rivals
    Lm, run = 0., 0; ord2 = np.empty(k, np.int64)
    for i in range(k):                             # by L, which follows brightness but is clipped at the top: sort again by L to match a pixel median
        s = order[i]; j = i
        while j > 0 and lab[ord2[j - 1], 0] > lab[s, 0]: ord2[j] = ord2[j - 1]; j -= 1
        ord2[j] = s
    for i in range(k):
        a = run; run += cnt[ord2[i]]
        if a <= N // 2 < run: Lm = lab[ord2[i], 0]
    face_L, bright, tagged = lab[room, 0] if P[POSE] >= 0 else 60., 0., 0.; seen = np.zeros(ng)
    for i in range(k):
        s = order[i]
        if hero or not subj[s]: seen[A.group[s]] += cnt[s]
        if subj[s]: nS += cnt[s]; continue
        bright += cnt[s] * glare(lab[s, 0], face_L)
        tagged += rival[A.group[s]] * cnt[s]
    mirror = 0.
    for j in range(len(A.mirrors)):
        ms, mu, mv, _ = mirror_seen(A, P, j)
        if ms > 0 and A.group[ids[int(mv * H), int(mu * W)]] == A.mirrors[j, 7]: mirror = max(mirror, ms)
    raw[RIVALS] = 3 * bright / N + 2 * tagged / N + DARK_FACE * stops + .35 * mirror; n_bg = max(N - nS, 1)
    # one pass: edges between background pixels, depth layers, balance, small detail
    e_scale, m_per_px = H / 180., 2 * P[TV] / 180; dens = 0.; fg = mid = far = near = 0; bal = tot = 0.
    want_lines = IDEA[col, LINES - IDEA0] > 0; n_line = n_hit = 0; z75, z100, z80 = F(1 / (.75 * ze)), F(1 / (ze + 1)), F(1 / (.8 * ze))
    ring_d, ring_n = 0., 0; weight = np.empty(ns); lines_pm = np.empty(ns)
    for i in range(k): s = order[i]; weight[s] = abs(lab[s, 0] - Lm) + (25. if subj[s] else 0.); lines_pm[s] = A.detail[A.group[s]] * m_per_px
    behind, other = np.zeros(ng), np.zeros(ng); right = raw[PLACE_X] < .5; z_nice, front_, touch = F(1 / (ze + .1)), 0., np.zeros(24)
    top_rows = 0; vert_rows = 0.; n_side = np.zeros(H); n_horz = np.zeros(H); r0f, r1f = 9999, -1
    for r in range(H):
        Y = (r + .5) * px; in_top = False; in_vert = 0.; dy2 = ((Y - cy) / (hh / 2)) ** 2; near_head = not hero and abs(Y - cy) < 1.3 * hh; high = .35 + .65 * min(1., max(0., (.95 - Y) / .35))
        for c in range(W):
            s = ids[r, c]; own = subj[s]; S[r, c] = own; m = weight[s]; bal += m * (c + .5); tot += m
            if own: continue
            w = iz[r, c]; d = 0.
            if w > z75: fg += A.fore[A.group[s]]      # floor, bare wall and litter are no foreground
            elif w > z100: mid += 1
            else: far += 1
            near += w > z80
            if w < z_nice: behind[A.group[s]] += 1; other[A.group[s]] += (c + .5 > .5 * W) == right
            elif w > z75: front_ += min(1., (.75 - 1 / (w * ze)) / .35) * high * A.cover[A.group[s]]
            if lines_pm[s] > 0: d = min(.10, lines_pm[s] / max(w, F(1e-6)))
            gx = gy = 0.; colour = False
            if c + 1 < W:
                t = ids[r, c + 1]
                if t != s and not off[t] and not off[s]: gx = math.sqrt((lab[s, 0] - lab[t, 0]) ** 2 + (lab[s, 1] - lab[t, 1]) ** 2 + (lab[s, 2] - lab[t, 2]) ** 2); colour = gx >= EDGE; gx = max(gx, _outline(A, s, t))
            if r + 1 < H:
                t = ids[r + 1, c]
                if t != s and not off[t] and not off[s]: gy = math.sqrt((lab[s, 0] - lab[t, 0]) ** 2 + (lab[s, 1] - lab[t, 1]) ** 2 + (lab[s, 2] - lab[t, 2]) ** 2); colour = colour or gy >= EDGE; gy = max(gy, _outline(A, s, t))
            edge = gx >= EDGE or gy >= EDGE
            if edge: d += e_scale
            dens += d; X = (c + .5) * px
            if near_head and abs(X - cx) < 1.3 * hw:  # everything about the head's surroundings happens within q < 2.6
                q = math.sqrt(((X - cx) / (hw / 2)) ** 2 + dy2)
                if 1.1 < q < 2.6: ring_d += d; ring_n += 1
                if 1.08 < q < 1.7 and Y < ext[VE] and abs(X - cx) < .8 * hw:
                    if abs(X - cx) < .62 * hw: in_top = True
                    if edge and gx > 1.5 * gy: in_vert = max(in_vert, min(1., (.8 - abs(X - cx) / hw) / .35))
                if edge and 1.04 < q < 1.6 and Y < ext[VCHIN]:
                    j = int((math.atan2((Y - cy) / hh, (X - cx) / hw) + math.pi) / (2 * math.pi) * 24) % 24; touch[j] = max(touch[j], min(1., (1.6 - q) / .4))
                if ext[VE] - .1 * hh < Y < ext[VNECK] + .1 * hh:
                    n_side[r] += 1
                    if edge and gy > 1.5 * gx: n_horz[r] += 1
            if want_lines and colour and 2 <= r < H - 2 and 2 <= c < W - 2 and (X - cx) ** 2 + (Y - cy) ** 2 > (1.2 * hh) ** 2:
                sx = sy = 0.
                for j in range(-2, 3):
                    sx += lab[ids[r + j, c + 1], 0] + lab[ids[r + j, c + 2], 0] - lab[ids[r + j, c - 1], 0] - lab[ids[r + j, c - 2], 0]
                    sy += lab[ids[r + 1, c + j], 0] + lab[ids[r + 2, c + j], 0] - lab[ids[r - 1, c + j], 0] - lab[ids[r - 2, c + j], 0]
                m = math.sqrt(sx * sx + sy * sy); n_line += 1
                if m > 1 and abs(sx * (X - cx) + sy * (Y - cy)) < .5 * hh * m: n_hit += 1
        top_rows += in_top; vert_rows += in_vert * in_top
    raw[CLUTTER] = dens / n_bg; raw[CLUTTER_RING] = ring_d / ring_n if ring_n else 0.; raw[LINES] = n_hit / n_line if n_line > 20 else 0.; raw[BALANCE] = bal / max(tot, 1e-9) / W - .5
    raw[LAYERS] = (terms.trap(fg / n_bg, 0., .04, .22, .4) + terms.trap(mid / n_bg, .02, .10, 98., 99.) + terms.trap(far / n_bg, .05, .2, 98., 99.)) / 3
    raw[CLEAR] = max(hidden[0], ext[VNECK]) if hero else max(hidden[1], (.7 if col == 3 else .8) * hidden[2]); raw[FRONT] = front_ / N; raw[LIGHT] = lux; t = 0.
    for g in range(ng): t += A.nice[g] * min(1., behind[g] / N / .06)
    raw[SETTING] = min(1., t); t = u = 0.
    for g in range(ng): t += A.nice[g] * min(1., other[g] / N / .05); u += A.mess[g] * min(1., seen[g] / N / MESSY)
    raw[THIRD] = min(1., t); raw[TIDY] = min(1., u); _lamps(A, P, ids, iz, subj, hero, right, ext, raw)
    raw[MERGER] = 0.
    if not hero:
        w3 = max(1, int(H / 60 + .5)); m_h = 0.
        for r in range(H - w3 + 1):
            t = 0.
            for j in range(w3): y = (r + j + .5) * px; t += n_horz[r + j] / max(n_side[r + j], 1.) * min(1., max(0., min(y - ext[VE] + .1 * hh, ext[VNECK] + .1 * hh - y) / (.1 * hh)))
            m_h = max(m_h, t)
        raw[MERGER] = max(min(1., 1.2 * (vert_rows / top_rows if top_rows else 0.)), .8 * min(1., 1.3 * m_h), min(.8, ends(touch) / 4))
    # ring around the outline
    r1, r2 = max(1, int(.02 * H + .5)), max(2, int(.05 * H + .5)); y_up = 9. if hero else ext[VCHIN] + .9 * hh; y_lim = 9. if hero else ext[VCHIN] + .7 * hh
    x0, x1, y0, y1 = W, 0, H, 0
    for r in range(H):
        ok = (r + .5) * px < y_up
        for c in range(W):
            u = ok and S[r, c]; UP[r, c] = u
            if u: x0, x1, y0, y1 = min(x0, c), max(x1, c + 1), min(y0, r), max(y1, r + 1)
    raw[SEPARATION], raw[GAP] = .5, 0.
    if x1 > x0:
        x0, x1, y0, y1 = max(0, x0 - r2), min(W, x1 + r2), max(0, y0 - r2), min(H, y1 + r2)
        _dilate(UP, R1, TMP, r1, y0, y1, x0, x1); _dilate(UP, R2, TMP, r2, y0, y1, x0, x1)
        for r in range(max(0, y0 - r1), min(H, y1 + r1)):
            for c in range(max(0, x0 - r1), min(W, x1 + r1)): S[r, c] = not S[r, c]
        _dilate(S, IN, TMP, r1, y0, y1, x0, x1)     # S now means background, inside the window
        body = np.zeros((24, 4)); n = 0; zi = got = 0.; m = 0
        for r in range(y0, y1):
            for c in range(x0, x1):
                if UP[r, c] and IN[r, c]:
                    q = int((math.atan2((r + .5) * px - cy, (c + .5) * px - cx) + math.pi) / (2 * math.pi) * 24) % 24; s = ids[r, c]
                    body[q, 0] += lab[s, 0]; body[q, 1] += lab[s, 1]; body[q, 2] += lab[s, 2]; body[q, 3] += 1
        for r in range(y0, y1):
            if (r + .5) * px >= y_lim: break
            for c in range(x0, x1):
                if R2[r, c] and not R1[r, c] and S[r, c]:
                    zi += iz[r, c]; m += 1; q = int((math.atan2((r + .5) * px - cy, (c + .5) * px - cx) + math.pi) / (2 * math.pi) * 24) % 24; b = body[q]
                    if b[3] > 0: s = ids[r, c]; got += min(1., math.sqrt((lab[s, 0] - b[0] / b[3]) ** 2 + (lab[s, 1] - b[1] / b[3]) ** 2 + (lab[s, 2] - b[2] / b[3]) ** 2) / 18); n += 1
        if n: raw[SEPARATION] = got / n
        if m: raw[GAP] = 1 / max(zi / m, 1e-3) - ze
    raw[FRAME_IN] = 0.
    if not hero:
        all_L = 0.; all_n = 0
        for i in range(k):
            if not subj[order[i]]: all_L += cnt[order[i]] * lab[order[i], 0]; all_n += cnt[order[i]]
        for g in range(ng):
            if A.frame[g] and area[g] >= .015 * N:
                a0, a1, b0, b1 = W, 0, H, 0
                for r in range(H):
                    for c in range(W):
                        if A.group[ids[r, c]] == g: a0, a1, b0, b1 = min(a0, c), max(a1, c + 1), min(b0, r), max(b1, r + 1)
                f = around(a0 * px, a1 * px, b0 * px, b1 * px, cx, hw, ext[VCROWN], hh, W / H)
                if f <= raw[FRAME_IN]: continue
                own = out = 0.; n = m = 0; d = max(2, int(.06 * H))
                for i in range(k):
                    if A.group[order[i]] == g: own += cnt[order[i]] * lab[order[i], 0]; n += cnt[order[i]]
                own /= max(n, 1)
                for r in range(max(0, b0 - d), min(H, b1 + d)):
                    for c in range(max(0, a0 - d), min(W, a1 + d)):
                        if not (b0 <= r < b1 and a0 <= c < a1) and not subj[ids[r, c]]: out += min(1., max(0., (abs(lab[ids[r, c], 0] - own) - 4) / 10)); m += 1
                raw[FRAME_IN] = max(raw[FRAME_IN], f * terms.trap(out / max(m, 1), .2, .7, 998., 999.))
        a, b = _side(A, ids, iz, lab, subj, ze, 0, 1, all_L, all_n), _side(A, ids, iz, lab, subj, ze, W - 1, -1, all_L, all_n); raw[FRAME_IN] = max(raw[FRAME_IN], .45 * max(a, b) + .55 * min(a, b))
    # what the picture is made of: area per group, weighted by how much one notices it; all bare walls count as one thing
    for g in range(ng): sig[g] = 0.
    for g in range(ng - 1):
        if g < 2 + _walls(A): sig[min(g, 2)] += .15 * area[g] / N
        else: sig[g] = (.3 + A.notice[g]) * area[g] / N
    return near / N


@inline
def _outline(A, s, t):
    a, b = A.group[s], A.group[t]; return max(A.outline[a], A.outline[b]) if a != b else 0.


@inline
def _walls(A):
    return len(A.poly)


SCORE, COL, BITS = 0, 1, 2                         # columns of `out`, followed by the arithmetic extras and the terms
OUT_EXT, OUT_T = 3, 3 + NX
NOUT = OUT_T + NT


@fast
def score_one(A, P, allowed, H, ids, iz, own, near, cls, V, B, cnt, lab, order, lum, lit, lit_ready, out, sig):
    raw, ext, T = np.empty(NT), np.zeros(NX), np.empty(NT); W = ids.shape[1]; H = ids.shape[0]; col, bits = arithmetic(A, P, allowed, raw, ext)
    out[SCORE], out[COL], out[BITS] = 0., col, bits
    for i in range(NX): out[OUT_EXT + i] = ext[i]
    if col < 0 or bits: return
    C = np.empty(9, np.float32); C[0], C[1], C[2], C[3], C[4], C[5], C[6], C[7], C[8] = P[CX], P[CY], P[CZ], math.cos(P[YAW]), math.sin(P[YAW]), math.cos(P[PITCH]), math.sin(P[PITCH]), P[TU], P[TV]
    hidden = draw(A, P, C, ids, iz, own, near, cls, V); cnt[:] = 0
    for r in range(H):
        for c in range(W): cnt[ids[r, c]] += 1
    if P[POSE] >= 0 and not lit_ready:
        h = A.marks[int(P[POSE]), 4]; c, s = math.cos(P[PYAW]), math.sin(P[PYAW])
        person_light(A, A.chair0 if P[CHAIR] > 0 else len(A.boxes), P[PX] + c * h[0] + s * h[2], h[1], P[PZ] - s * h[0] + c * h[2], lit)
    k, stops, lux = shade(A, P, C, cnt, lab, lit, order, lum); fg = measure(A, P, ids, iz, lab, cnt, order, k, stops, lux, hidden, ext, col, raw, B, sig); bits |= picture_bits(hidden[0], fg, col)
    terms.grade(raw, col, W < H, T, NT); out[BITS] = bits; out[SCORE] = 0. if bits else terms.total(T, raw, col, False)
    for i in range(NT): out[OUT_T + i] = T[i]


@compiled(parallel=True)
def evaluate(A, P, allowed, W, H):
    """Score candidates P (n, NV) on H x W pictures. -> out (n, NOUT), sig (n, groups)"""
    n = len(P); out = np.zeros((n, NOUT), np.float32); sig = np.zeros((n, len(A.notice)), np.float32); chunk = 16; ns = len(A.lum)
    for j in nb.prange((n + chunk - 1) // chunk):
        ids, iz, own, near, cls = np.empty((H, W), np.int32), np.empty((H, W), np.float32), np.empty((H, W), np.int32), np.empty((H, W), np.float32), np.empty((H, W), np.int32)
        V, B, cnt, lab, order, lum, lit = np.empty((8, 3), np.float32), np.empty((6, H, W), np.bool_), np.empty(ns, np.int64), np.zeros((ns, 3)), np.empty(ns, np.int64), np.empty(ns), np.empty((len(A.lamps), 4))
        for i in range(j * chunk, min(n, (j + 1) * chunk)):
            score_one(A, P[i], allowed, H, ids, iz, own, near, cls, V, B, cnt, lab, order, lum, lit, False, out[i], sig[i])
    return out, sig
