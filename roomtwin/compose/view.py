"""score_view: draw one view small, measure it, score it, say why. The clear numpy version; fast.py is the same thing compiled for the
search and tests/compose/test_same_score.py holds them together. numpy only, so it also runs inside Blender.

Buffers of a view (H rows, row 0 = top): ids = surface number, iz = 1 / depth along the axis, lab = what the viewer sees.
All lengths are fractions of the frame HEIGHT, so one set of numbers serves 16:9 and 9:16.
"""
import json, math
import numpy as np
from .. import spec
from . import framing, person, terms
from ._jit import jit
from .scene import DARK_FACE, GLARE, HIGHLIGHT, NPART, Scene, expose, lit_side, person_light, to_lab
from .terms import (BALANCE, BROLL, CLEAR, CLUTTER, CLUTTER_RING, CROP, DISTANCE, ELEVATION, EYELINE, FACING, FRAME_IN, FRONT, GAP, IDEA, IDEA0, LAMPS, LAYERS, LIGHT, LINES, LOOKROOM, MERGER, NT,
                    PLACE_X, RIVALS, SEPARATION, SETTING, SIZE, STRETCH, THIRD, TIDY, VERTICALS)

HEIGHT = 180                                       # rows of the picture that decides. The search looks at smaller ones first
MESSY = .012                                       # share of the picture from which on something untidy is fully noticed
EDGE = 8.                                          # Delta-E between neighbours that a viewer sees as an edge
# one view as numbers: person x z yaw pose, chair, camera x y z yaw pitch tu tv, hero, look. pose -1 = nobody, hero -1 = none, look 1 = looking away from the phone is wanted
# chair: 0 it stands at home, 1 the person sits on it, 2 it is rolled out of the picture
PX, PZ, PYAW, POSE, CHAIR, CX, CY, CZ, YAW, PITCH, TU, TV, HERO, LOOK = range(14)
NV = 14
# what the arithmetic also finds out: head height, head centre, eye / crown / chin / neck rows, depth of the eyes, where the person looks, rise of the camera
HH, HX, HY, VE, VCROWN, VCHIN, VNECK, ZE, LOOKS, RISE, HU0, HU1 = range(12)
NX = 12


@jit
def arithmetic(A, V, allowed, raw, ext):
    """The terms that need no picture, from projected points of the person or the hero. -> (shot column or -1, reject bits)"""
    asp = V[TU] / V[TV]; tall = asp < 1
    raw[VERTICALS] = math.degrees(math.atan(V[TU] * math.tan(abs(V[PITCH]))))
    raw[LOOKROOM] = -1.; raw[CROP] = 9.; raw[FACING] = -1.
    if V[HERO] >= 0:                               # a thing: its outline is the "head"
        h = int(V[HERO]); u0 = v0 = 9.; u1 = v1 = -9.; mx = my = mz = n = 0.
        for i in range(len(A.boxes)):
            if not A.hero_box[h, i]: continue
            b = A.boxes[i]; mx += b[0]; my += b[1]; mz += b[2]; n += 1
            for k in range(8):
                lx, ly, lz = b[3] * (1 if k & 1 else -1), b[4] * (1 if k & 2 else -1), b[5] * (1 if k & 4 else -1)
                u, v, z = framing.project(V[CX], V[CY], V[CZ], V[YAW], V[PITCH], V[TU], V[TV], b[0] + b[6] * lx + b[7] * lz, b[1] + ly, b[2] - b[7] * lx + b[6] * lz)
                if z < .1: return -1, terms.STEEP
                u0, u1, v0, v1 = min(u0, u), max(u1, u), min(v0, v), max(v1, v)
        _, _, z = framing.project(V[CX], V[CY], V[CZ], V[YAW], V[PITCH], V[TU], V[TV], mx / n, my / n, mz / n)
        d = math.sqrt((mx / n - V[CX]) ** 2 + (my / n - V[CY]) ** 2 + (mz / n - V[CZ]) ** 2)
        raw[SIZE] = max(v1 - v0, u1 - u0); raw[EYELINE], raw[PLACE_X], raw[DISTANCE] = (v0 + v1) / 2, (u0 + u1) / 2, d
        raw[ELEVATION] = math.degrees(math.asin(min(1., max(-1., (V[CY] - my / n) / max(d, 1e-6))))); raw[STRETCH] = d / max(z, 1e-3) - 1
        ext[HH], ext[HX], ext[HY], ext[ZE] = max(v1 - v0, .1), raw[PLACE_X] * asp, raw[EYELINE], z
        inside = max(0., min(u1, 1.) - max(u0, 0.)) * max(0., min(v1, 1.) - max(v0, 0.)) / max((u1 - u0) * (v1 - v0), 1e-9)
        ext[VCROWN], ext[VCHIN], ext[LOOKS], ext[RISE], ext[HU0], ext[HU1], ext[VE], ext[VNECK] = v0, v1, 0., V[CY] - my / n, u0, u1, raw[EYELINE], 1 - inside
        bad = terms.arithmetic(raw, BROLL, tall, v0, .5, .5, .5) & ~terms.EDGE_TOP
        return BROLL, bad if inside > .6 else bad | terms.EDGE_SIDE
    P = A.marks[int(V[POSE])]; c, s = math.cos(V[PYAW]), math.sin(V[PYAW])
    uv = np.empty((5, 3))
    for i in range(5):
        q = P[i]
        uv[i, 0], uv[i, 1], uv[i, 2] = framing.project(V[CX], V[CY], V[CZ], V[YAW], V[PITCH], V[TU], V[TV], V[PX] + c * q[0] + s * q[2], q[1], V[PZ] - s * q[0] + c * q[2])
        if uv[i, 2] < .1: return -1, terms.TOO_CLOSE
    e = P[1]; ex, ey, ez = V[PX] + s * e[2], e[1], V[PZ] + c * e[2]
    dx, dy, dz = V[CX] - ex, V[CY] - ey, V[CZ] - ez; flat = math.sqrt(dx * dx + dz * dz); d = math.sqrt(flat * flat + dy * dy)
    hh = uv[2, 1] - uv[0, 1]; hw = .72 * hh; u = uv[1, 0]
    turn = math.degrees(math.atan2(math.sin(V[PYAW] - math.atan2(dx, dz)), math.cos(V[PYAW] - math.atan2(dx, dz))))      # + = the nose points to frame right
    raw[SIZE], raw[EYELINE], raw[PLACE_X], raw[DISTANCE], raw[ELEVATION] = hh / (terms.TALL if tall else 1.), uv[1, 1], u, d, math.degrees(math.atan2(dy, max(flat, 1e-6)))
    if V[LOOK] <= 0: raw[FACING] = abs(turn)
    if abs(turn) > 12: raw[LOOKROOM] = 1 - u if turn > 0 else u
    raw[STRETCH] = d / uv[1, 2] - 1
    k = A.pose_h[int(V[POSE])] / .22
    if P[3, 1] < 1.25 * k:                         # sitting: where do knees and shoes land on screen? Good cuts are at the lap or below the shoes
        vk, vf = _low(V, P[8], c, s), _low(V, P[7], c, s); shin = (1 - vk) / max(vf - vk, .8 * hh)            # 0: the frame ends at the knees, 1: at the soles
        raw[CROP] = .5 - (.5 * shin if shin > 0 else shin)
    else:
        low = V[PITCH] - math.atan(V[TV]); shoe = P[7, 2]                    # the ray along the lower edge of the frame, where it passes the body
        raw[CROP] = (V[CY] + math.tan(low) * math.sqrt((V[CX] - V[PX] - s * shoe) ** 2 + (V[CZ] - V[PZ] - c * shoe) ** 2)) / k if low > -1.5 else 9.
    ext[HH], ext[HX], ext[HY], ext[VE], ext[VCROWN], ext[VCHIN], ext[VNECK], ext[ZE], ext[LOOKS], ext[RISE] = \
        hh, uv[4, 0] * asp, (uv[0, 1] + uv[2, 1]) / 2, uv[1, 1], uv[0, 1], uv[2, 1], uv[3, 1], uv[1, 2], turn, dy
    ext[HU0], ext[HU1] = uv[4, 0] - hw / 2 / asp, uv[4, 0] + hw / 2 / asp
    col = terms.kind_of(raw[SIZE], allowed)
    if col < 0: return col, terms.WRONG_SIZE
    return col, terms.arithmetic(raw, col, tall, uv[0, 1], uv[2, 1], ext[HU0], ext[HU1])


@jit
def _low(V, p, c, s):
    """How far down the picture a point of the body is; far below it when it is beside or behind the phone."""
    _, v, z = framing.project(V[CX], V[CY], V[CZ], V[YAW], V[PITCH], V[TU], V[TV], V[PX] + c * p[0] + s * p[2], p[1], V[PZ] - s * p[0] + c * p[2]); return v if z > .05 else 9.


@jit
def mirror_seen(A, V, j):
    """Does the phone see itself in mirror j? It does where its line of sight meets the glass at a right angle. -> (0..1, u, v, metres to move sideways until it does not)"""
    m = A.mirrors[j]; d = (V[CX] - m[0]) * m[3] + (V[CZ] - m[2]) * m[4]
    if d <= .05: return 0., 0., 0., 0.
    a, b = (V[CX] - m[0]) * m[4] - (V[CZ] - m[2]) * m[3], V[CY] - m[1]; s = min(m[5] - abs(a), m[6] - abs(b))         # how far inside the glass; just outside, half a phone and the tripod still show
    if s < -.10: return 0., 0., 0., 0.
    a_, b_ = min(max(a, .02 - m[5]), m[5] - .02), min(max(b, .02 - m[6]), m[6] - .02); u, v, z = framing.project(V[CX], V[CY], V[CZ], V[YAW], V[PITCH], V[TU], V[TV], m[0] + a_ * m[4], m[1] + b_, m[2] - a_ * m[3])
    return (min(1., (s + .10) / .15) if z > 0 and 0 < u < 1 and 0 < v < 1 else 0.), u, v, m[5] - abs(a) + .15


def frame_size(tu, tv, H=HEIGHT):
    """(W, H) of the small picture: H rows for a wide frame, H columns for a tall one, so both cost the same."""
    a = tu / tv
    return (round(H * a), H) if a >= 1 else (H, round(H / a))


def placed_boxes(A, V):
    """All boxes, with the chair where the person has taken it."""
    B = A.boxes.copy()
    if V[CHAIR] == 2: return B[:A.chair0]
    if V[CHAIR] == 1 and len(A.chair_local):
        L = A.chair_local; c, s = math.cos(V[PYAW]), math.sin(V[PYAW]); a = np.arctan2(L[:, 7], L[:, 6]) + V[PYAW]
        B[A.chair0:] = np.stack([V[PX] + c * L[:, 0] + s * L[:, 2], L[:, 1], V[PZ] - s * L[:, 0] + c * L[:, 2], L[:, 3], L[:, 4], L[:, 5], np.cos(a), np.sin(a)], 1)
    return B


def render(A, V, W, H):
    """-> ids, iz, hidden = share of (head or hero, chest, rest of the body) that something else covers, and the group that covers most of each."""
    C = V[[CX, CY, CZ]]; cy, sy, cp, sp = math.cos(V[YAW]), math.sin(V[YAW]), math.cos(V[PITCH]), math.sin(V[PITCH]); tu, tv = V[TU], V[TV]
    fw, rt, up = np.array([sy * cp, sp, cy * cp]), np.array([-cy, 0, sy]), np.array([-sy * sp, cp, -cy * sp])
    gx, gy = ((np.arange(W) + .5) / W * 2 - 1) * tu, (1 - (np.arange(H) + .5) / H * 2) * tv
    D = fw + gx[None, :, None] * rt + gy[:, None, None] * up                  # not normalised: t along it = depth along the axis
    ids, iz = np.zeros((H, W), np.int64), np.zeros((H, W)); own, near = np.full((H, W), -1), np.zeros((H, W)); cls = np.zeros((H, W), np.int64)
    dy = D[:, 0, 1]                                                          # no roll: constant along a row
    row = np.where(dy < 0, -dy / C[1], dy / (A.height - C[1])); iz[:] = row[:, None]; ids[:] = (dy >= 0)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        for i, (q, n) in enumerate(zip(A.quads, A.qnorm)):
            if (C - q[0]) @ n <= 0: continue                                 # seen from behind
            w = (D @ n) / ((q[0] - C) @ n); p = C + D / w[..., None] - q[0]; a, b = q[1] - q[0], q[3] - q[0]
            ok = (w > iz) & (p @ a >= 0) & (p @ a <= a @ a) & (p @ b >= 0) & (p @ b <= b @ b); iz[ok] = w[ok]; ids[ok] = 2 + i
        nq, hero = 2 + len(A.quads), int(V[HERO])
        for i, b in enumerate(placed_boxes(A, V)):
            r = corners_rect(b, C, fw, rt, up, tu, tv, W, H)
            if r is None: continue
            r0, r1, c0, c1 = r; d = D[r0:r1, c0:c1]; o = C - b[:3]; c, s = b[6], b[7]
            o = np.array([c * o[0] - s * o[2], o[1], s * o[0] + c * o[2]]); d = np.stack([c * d[..., 0] - s * d[..., 2], d[..., 1], s * d[..., 0] + c * d[..., 2]], -1)
            d = np.where(np.abs(d) < 1e-9, 1e-9, d); m, h = -o / d, b[3:6] / np.abs(d); tn, tf = (m - h), (m + h).min(-1); ax = tn.argmax(-1); t = tn.max(-1)
            w = np.where((t <= tf) & (t > 1e-3), 1 / t, 0.); face = nq + 6 * i + 2 * ax + (np.take(o, ax) < 0)
            if hero >= 0 and A.hero_box[hero, i]: z, k = near[r0:r1, c0:c1], own[r0:r1, c0:c1]
            else: z, k = iz[r0:r1, c0:c1], ids[r0:r1, c0:c1]
            ok = w > z; z[ok] = w[ok]; k[ok] = face[ok]
        if hero >= 0: cls[own >= 0] = person.HEAD
        elif V[POSE] >= 0:
            c, s = math.cos(V[PYAW]), math.sin(V[PYAW]); Rt = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]); k = int(V[POSE])      # room -> the person's own axes
            for at, w3, col, kind in zip(A.solid_c[k], A.solid_w[k], A.solid_col, A.solid_cls):
                M = w3 @ Rt; o = M @ (C - person.place(at, V[PX], V[PZ], V[PYAW])); d = D @ M.T; a = (d * d).sum(-1); b = d @ o; e = o @ o - 1; q = b * b - a * e
                w = np.where((q > 0) & (b < 0), (-b + np.sqrt(np.maximum(q, 0))) / e, 0.); ok = w > near; near[ok] = w[ok]; own[ok] = nq + 6 * len(A.boxes) + col; cls[ok] = kind
    front = near > iz; got = own >= 0; n_head = (got & (cls == person.HEAD)).sum(); hidden, by = [], []
    for k in (person.HEAD, person.CHEST, person.OTHER):
        n, g = (got & (cls == k)).sum(), A.group[ids[~front & got & (cls == k)]]; w = np.bincount(g, minlength=len(A.cover)) * 1.
        if k == person.OTHER:                      # a desk before the lap is normal and the own chair belongs there; and a sliver of arm in a close shot does not count much
            w *= A.cover; n = max(n, n_head)
            if V[CHAIR] == 1 and len(A.chair_local): w[A.group[nq + 6 * A.chair0]] = 0
        hidden.append(w.sum() / max(n, 1)); by.append(int(w.argmax()))
    ids[front], iz[front] = own[front], near[front]
    return ids, iz, hidden, by


def corners_rect(b, C, fw, rt, up, tu, tv, W, H):
    """Rows and columns a box can touch, None when it is out of sight."""
    k = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * b[3:6]
    q = np.stack([b[6] * k[:, 0] + b[7] * k[:, 2], k[:, 1], -b[7] * k[:, 0] + b[6] * k[:, 2]], 1) + b[:3] - C; z = q @ fw
    if (z < .02).all(): return None
    if (z < .02).any(): return 0, H, 0, W
    u, v = (q @ rt) / z / tu, (q @ up) / z / tv
    c0, c1, r0, r1 = math.floor((u.min() + 1) * W / 2 - 1), math.ceil((u.max() + 1) * W / 2 + 1), math.floor((1 - v.max()) * H / 2 - 1), math.ceil((1 - v.min()) * H / 2 + 1)
    c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, W), min(r1, H)
    return (r0, r1, c0, c1) if r0 < r1 and c0 < c1 else None


def shade(A, V, ids, notes=None):
    """Colour every surface for this view: exposure for the face (or for the whole picture when nobody is in it). -> Lab per surface (n, 3)"""
    room = len(A.lum) - NPART; lum = A.lum.copy(); counts = np.bincount(ids.ravel(), minlength=len(lum)); face, albedo = 0., .22
    if V[POSE] >= 0:
        h = person.place(A.marks[int(V[POSE]), 4], V[PX], V[PZ], V[PYAW]); lit = np.empty((len(A.lamps), 4)); person_light(A, A.chair0 if V[CHAIR] > 0 else len(A.boxes), *h, lit)
        v = V[[CX, CY, CZ]] - h; E = lit_side(A, lit, *(v / np.linalg.norm(v))); lum[room:] = E * A.clothes / math.pi; face, albedo = lum[room], A.clothes[0]
    seen = lum[ids.ravel()]; n = len(seen); high = np.partition(seen, n - 1 - int(HIGHLIGHT * n))[n - 1 - int(HIGHLIGHT * n)]
    if V[POSE] < 0: face = max(float(np.minimum(seen, 8 * np.partition(seen, n // 2)[n // 2]).mean()), 1e-6)
    k = expose(face, albedo, high)
    if notes is not None: notes.update(stops=max(0., math.log2(expose(face, albedo, 0.) / k)) if V[POSE] >= 0 else 0., exposure=k, lux=lum[room] * math.pi / A.clothes[0] if V[POSE] >= 0 else face * math.pi / .3, pulled=k * face < .7 * expose(face, albedo, 0.) * face)
    return np.array([to_lab(k * l, a, b) if c else (0., 0., 0.) for l, a, b, c in zip(lum, A.ca, A.cb, counts)])


def dilate(m, r):
    """Every pixel within r rows and columns of m, by an integral image."""
    H, W = m.shape; I = np.pad(np.cumsum(np.cumsum(m.astype(np.int32), 0), 1), ((1, 0), (1, 0))); y, x = np.arange(H), np.arange(W)
    y0, y1, x0, x1 = np.maximum(y - r, 0), np.minimum(y + r + 1, H), np.maximum(x - r, 0), np.minimum(x + r + 1, W)
    return (I[y1][:, x1] - I[y0][:, x1] - I[y1][:, x0] + I[y0][:, x0]) > 0


def measure(buf, ext, col, raw):
    """The picture terms. buf: lab (H, W, 3), subj (H, W) bool, z (H, W) depth, group (H, W) int, detail (H, W) edge share of flat-looking things,
    rival[group], frame[group], nice[group], outline[group], cover[group] (see scene.py), face_L, hidden (head, chest, rest), quiet (H, W) bool: the chair the person sits on,
    stops: how much a bright window made the phone darken the face, lux on the face, mirrors [(0..1, group, metres)] in which the phone shows; optional: mess[group], tall[group], lamps
    [(x, y in picture heights, depth, share, number, worth)] = small lamps that are on. Fills raw; returns extras for the sentences. Works on real render passes too."""
    lab, S, Z, group = buf["lab"], buf["subj"], buf["z"], buf["group"]; H, W = S.shape; bg = ~S; n_bg = max(bg.sum(), 1); X_ = {}
    y, x = np.mgrid[:H, :W]; X, Y = (x + .5) / H, (y + .5) / H; hh, cx, cy, ze = ext[HH], ext[HX], ext[HY], ext[ZE]; hw = .72 * hh; hero = col == BROLL; L = lab[..., 0]
    q = np.hypot((X - cx) / (hw / 2), (Y - cy) / (hh / 2))                   # 1 = outline of the head
    # edges that a viewer sees between two background pixels
    bk = bg & ~buf["quiet"]; gx, gy = np.zeros((H, W)), np.zeros((H, W)); de = lambda a, b: np.sqrt(((a - b) ** 2).sum(-1))
    ol = buf["outline"][group]; ox, oy = (group[:, 1:] != group[:, :-1]) * np.maximum(ol[:, 1:], ol[:, :-1]), (group[1:] != group[:-1]) * np.maximum(ol[1:], ol[:-1])      # outlines of things, whatever their colour
    cx_, cy_ = de(lab[:, 1:], lab[:, :-1]) * (bk[:, 1:] & bk[:, :-1]), de(lab[1:], lab[:-1]) * (bk[1:] & bk[:-1]); gx[:, :-1], gy[:-1] = cx_, cy_; colour = np.maximum(gx, gy) >= EDGE
    gx[:, :-1], gy[:-1] = np.maximum(cx_, ox * (bk[:, 1:] & bk[:, :-1])), np.maximum(cy_, oy * (bk[1:] & bk[:-1])); E = np.maximum(gx, gy) >= EDGE
    dens = (E * (H / 180) + buf["detail"]) * bg
    raw[CLUTTER] = dens.sum() / n_bg
    raw[CLEAR] = max(buf["hidden"][0], ext[VNECK]) if hero else max(buf["hidden"][1], (.7 if col == 3 else .8) * buf["hidden"][2])       # belly, hands and, in a wide shot, legs matter too
    # large things near the lens: more the nearer they are and the higher they reach into the picture; along the lower edge they are a normal foreground
    near_ = np.clip((.75 - Z / ze) / .35, 0, 1) * (.35 + .65 * np.clip((.95 - Y) / .35, 0, 1)) * buf["cover"][group] * bg; raw[FRONT] = near_.sum() / S.size; raw[LIGHT] = buf["lux"]
    if raw[FRONT] > 0: X_["near_group"] = int(np.bincount(group.ravel(), near_.ravel()).argmax())
    # a ring just outside head and shoulders against the body just inside, in 24 directions
    up = S if hero else S & (Y < ext[VCHIN] + .9 * hh); r1, r2 = max(1, int(.02 * H + .5)), max(2, int(.05 * H + .5)); lim = 9. if hero else ext[VCHIN] + .7 * hh
    ring = dilate(up, r2) & ~dilate(up, r1) & bg & (Y < lim); inner = up & dilate(bg, r1); sec = ((np.arctan2(Y - cy, X - cx) + math.pi) / (2 * math.pi) * 24).astype(int) % 24
    got = n = 0
    for i in range(24):
        a, b = ring & (sec == i), inner & (sec == i)
        if a.any() and b.any(): got += np.minimum(1, de(lab[a], lab[b].mean(0)) / 18).sum(); n += a.sum()
    raw[SEPARATION] = got / n if n else .5
    raw[GAP] = 1 / max((1 / np.maximum(Z[ring], 1e-3)).mean(), 1e-3) - ze if ring.any() else 0.
    if not hero:
        # lines that grow out of the head, run through the neck, or end at the outline of the head from any direction (24 of them; 4 lines at once = nearly as bad as it gets)
        top = (q > 1.08) & (q < 1.7) & bg & (Y < ext[VE]) & (np.abs(X - cx) < .8 * hw); vert, horz = E & (gx > 1.5 * gy), E & (gy > 1.5 * gx); rows = (top & (np.abs(X - cx) < .62 * hw)).any(1)
        m_v = (np.clip((.8 - np.abs(X - cx) / hw) / .35, 0, 1) * (top & vert)).max(1)[rows].sum() / rows.sum() if rows.any() else 0.             # fades out to the side: an edge must not count in full on one side of a line and not at all a centimetre further
        side = bg & (np.abs(X - cx) < 1.3 * hw) & (Y > ext[VE] - .1 * hh) & (Y < ext[VNECK] + .1 * hh); share = (horz & side).sum(1) / np.maximum(side.sum(1), 1) * np.clip(np.minimum(Y[:, 0] - ext[VE] + .1 * hh, ext[VNECK] + .1 * hh - Y[:, 0]) / (.1 * hh), 0, 1)
        m_h = max(np.convolve(share, np.ones(max(1, int(H / 60 + .5))), "valid").max(), 0.)
        touch = np.clip((1.6 - q) / .4, 0, 1) * (E & (q > 1.04) & (Y < ext[VCHIN]) & (np.abs(X - cx) < 1.3 * hw)); from_ = np.zeros(24); np.maximum.at(from_, sector(X - cx, Y - cy, hw, hh), touch)
        m = {"top": min(1, 1.2 * m_v), "side": .8 * min(1, 1.3 * m_h), "touch": min(.8, ends(from_) / 4)}; raw[MERGER] = max(m.values()); how = next(k for k in m if m[k] >= .6 * raw[MERGER]); X_["merge"] = how        # say the more telling one
        hit_ = {"top": top & vert, "side": horz & side, "touch": touch > .3}[how]
        if hit_.any():                                                       # an edge belongs to the nearer of its two sides
            yy, xx = np.nonzero(hit_); right = (gx >= gy)[yy, xx]; y2, x2 = np.where(right, yy, np.minimum(yy + 1, H - 1)), np.where(right, np.minimum(xx + 1, W - 1), xx); near = Z[yy, xx] <= Z[y2, x2]; X_["behind_groups"] = np.where(near, group[yy, xx], group[y2, x2])
            if how == "touch" and len(np.unique(X_["behind_groups"])) > 3: X_["merge"] = "many"
        near_head = (q > 1.1) & (q < 2.6) & bg; raw[CLUTTER_RING] = dens[near_head].mean() if near_head.any() else 0.
    else:
        raw[MERGER] = raw[CLUTTER_RING] = 0.
    # rivals: bright patches and tagged things
    lit = bg * np.clip((L - max(buf["face_L"] + 12, GLARE) + 2) / 4, 0, 1); tag = np.bincount(group[bg], minlength=len(buf["rival"])) * buf["rival"] / S.size; mirror = max([(.35 * m[0], *m[1:]) for m in buf.get("mirrors", ())], default=(0., 0, 0.))
    raw[RIVALS] = 3 * lit.mean() + 2 * tag.sum() + DARK_FACE * buf.get("stops", 0.) + mirror[0]
    if mirror[0] > .5 * raw[RIVALS]: X_["mirror_group"], X_["mirror_move"] = int(mirror[1]), float(mirror[2])
    if raw[RIVALS] > 0:
        hot = np.bincount(group.ravel(), lit.ravel(), len(buf["rival"])) * 3 / S.size; X_["rival_group"], X_["rival_bright"] = int((hot + 2 * tag).argmax()), bool(hot.max() > 2 * tag.max())
    seen = np.bincount(group[bg & (Z > ze + .1)], minlength=len(buf["nice"])) / S.size; good = buf["nice"] * np.minimum(1, seen / .06); raw[SETTING] = min(1., good.sum())
    if good.max() > .2: X_["nice_group"] = int(good.argmax())
    # the side of the picture you are not on: is something worth looking at there?
    right = raw[PLACE_X] < .5; other = np.bincount(group[bg & (Z > ze + .1) & ((x + .5 > W / 2) == right)], minlength=len(buf["nice"])) / S.size; raw[THIRD] = min(1., (buf["nice"] * np.minimum(1, other / .05)).sum())
    mess = np.bincount(group.ravel() if hero else group[bg], minlength=len(buf["rival"])) / S.size / MESSY; mess = np.minimum(1, mess) * buf.get("mess", np.zeros(len(mess))); raw[TIDY] = min(1., mess.sum()); X_["mess_groups"] = [int(i) for i in np.argsort(-mess) if mess[i] > .08][:4]
    # small lamps that are on: seen, behind and clear of the head
    got = {}
    for lx, ly, lz, w, k, v in buf.get("lamps", ()):
        r, c = int(ly * H), int(math.floor(lx * H))
        if lz < (.4 if hero else .85) * ze or not (0 <= r < H and 0 <= c < W) or (S[r, c] and not hero) or Z[r, c] < lz - .13: continue
        got[k] = got.get(k, 0.) + w * (1. if hero else terms.trap(math.hypot((lx - cx) / (hw / 2), (ly - cy) / (hh / 2)), 1.25, 1.9, 98., 99.)); X_.setdefault("lamps_at", []).append((float(lx * H / W), float(ly), int(k)))
        if k not in X_.setdefault("lamps", []): X_["lamps"].append(int(k))
        raw[THIRD] = max(raw[THIRD], v * min(1., got[k]) * ((lx * H > W / 2) == right))
    q_ = 1.
    for k, w in got.items(): q_ *= 1 - max(v for *_, i, v in buf["lamps"] if i == k) * min(1., w)
    raw[LAMPS] = 1 - q_
    # near, middle, far
    zb = Z[bg]; fg, mid = ((zb < .75 * ze) * buf.get("near_ok", np.ones(int(group.max()) + 1))[group[bg]]).sum() / n_bg, ((zb >= .75 * ze) & (zb < ze + 1)).sum() / n_bg; far = (zb >= ze + 1).sum() / n_bg
    raw[LAYERS] = (terms.trap(fg, 0, .04, .22, .4) + terms.trap(mid, .02, .10, 98, 99) + terms.trap(far, .05, .2, 98, 99)) / 3
    raw[LINES] = 0.
    if IDEA[col, LINES - IDEA0] > 0:                                     # which edges point at the person? slope from a 5 x 5 patch
        e = colour.copy(); e[:2] = e[-2:] = False; e[:, :2] = e[:, -2:] = False; yy, xx = np.nonzero(e & (np.hypot(X - cx, Y - cy) > 1.2 * hh))
        if len(yy) > 20:
            k = np.arange(-2, 3); sx = sum((L[yy + j, xx + 1] + L[yy + j, xx + 2] - L[yy + j, xx - 1] - L[yy + j, xx - 2]) for j in k); sy = sum((L[yy + 1, xx + j] + L[yy + 2, xx + j] - L[yy - 1, xx + j] - L[yy - 2, xx + j]) for j in k)
            m = np.hypot(sx, sy); off = np.abs(sx * (X[yy, xx] - cx) + sy * (Y[yy, xx] - cy)) / np.maximum(m, 1e-9); raw[LINES] = ((off < .5 * hh) & (m > 1)).mean()
    raw[FRAME_IN] = 0.
    for g in np.flatnonzero(buf["frame"]) if not hero else ():
        m = (group == g) & bg
        if m.sum() < .015 * S.size: continue
        r, c = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0)); x0, x1, y0, y1 = c[0] / H, (c[-1] + 1) / H, r[0] / H, (r[-1] + 1) / H
        f = around(x0, x1, y0, y1, cx, hw, ext[VCROWN], hh, W / H); d = max(2, int(.06 * H)); near = np.zeros_like(bg); near[max(0, r[0] - d):r[-1] + 1 + d, max(0, c[0] - d):c[-1] + 1 + d] = True; near[r[0]:r[-1] + 1, c[0]:c[-1] + 1] = False; o = L[near & bg]; f *= terms.trap(np.clip((np.abs(o - L[m].mean()) - 4) / 10, 0, 1).mean() if o.size else 0., .2, .7, 998., 999.)      # a white door in a white wall is no frame: most of what is round it has to look different
        if f > raw[FRAME_IN]: raw[FRAME_IN] = f; X_["frame_group"] = int(g)
    if not hero and "tall" in buf:                                           # or upright masses at the sides of the picture, near or beside you: the edge of a wardrobe, a door, a curtain
        t = buf["tall"][group].astype(bool) & bg; sides = [side_mass(t[:, ::s], Z[:, ::s], ze, L[:, ::s], bg[:, ::s]) for s in (1, -1)]
        if .45 * max(sides) + .55 * min(sides) > raw[FRAME_IN]: raw[FRAME_IN] = .45 * max(sides) + .55 * min(sides); X_.pop("frame_group", None); X_["frame_sides"] = [int(group[H // 2, c]) if v > .3 else None for v, c in zip(sides, (0, W - 1))]
    M = np.abs(L - np.partition(L.ravel(), L.size // 2)[L.size // 2]) + 25. * S; raw[BALANCE] = (M * (x + .5)).sum() / max(M.sum(), 1e-9) / W - .5
    X_["foreground"] = (zb < .8 * ze).sum() / S.size
    return X_


@jit
def ends(t):
    """How many separate lines end at the head? t: per direction how close the nearest one comes, 0 to 1. A line that falls between two of the directions is still one line; a run of three or more counts by its length."""
    n = 0.
    for j in range(len(t)): n += max(0., t[j] - t[j - 1]) + min(t[j], t[j - 1], t[j - 2])
    return n


@jit
def around(x0, x1, y0, y1, cx, hw, crown, hh, asp):
    """How well a door, window or picture with this outline stands round the head: air on both sides and above, all of it in the picture, neither tiny nor everything."""
    t = terms.trap; return t((cx - x0) / hw, .55, .95, 98., 99.) * t((x1 - cx) / hw, .55, .95, 98., 99.) * t((crown - y0) / hh, .0, .25, 98., 99.) * t(x0, .0, .04, 98., 99.) * t(asp - x1, .0, .04, 98., 99.) * t((x1 - x0) * (y1 - y0) / asp, .05, .14, .6, .85)


def tone(a, b):
    """Does something stand out from the rest by its brightness (L*)?"""
    return terms.trap(abs(a.mean() - b.mean()), 4., 15., 998., 999.) if a.size and b.size else 0.


def side_mass(t, Z, ze, L, bg):
    """How well the marked surfaces that start at the left edge of the picture stand there like the side of a frame: high, not too thin, not too wide."""
    H, W = t.shape; w = np.where(t.all(1), W, t.argmin(1)); on = w > 0; n = on.sum()
    if not n: return 0.
    return terms.trap(n / H, .55, .85, 98., 99.) * terms.trap(w[on].mean() / W, .03, .07, .24, .36) * (1. if np.median(Z[on, 0]) < ze + .3 else .5) * tone(L[m := np.arange(W) < w[:, None]], L[bg & ~m])


def sector(dx, dy, hw, hh):
    """Direction from the middle of the head, 0..23, on the ellipse of its outline."""
    return ((np.arctan2(dy / hh, dx / hw) + math.pi) / (2 * math.pi) * 24).astype(int) % 24


@jit
def picture_bits(hidden_head, foreground, col):
    return (terms.HIDDEN if hidden_head > (.03 if col < BROLL else .35) else 0) | (terms.FOREGROUND if foreground > .30 else 0)


# ------------------------------------------------------------------------------------------------ from room.json

_SCENES = {}


def scene_for(J, preset=None, seat=None, dress=None):
    """Scene of a room, kept while room.json does not change (building one takes 30 to 80 ms)."""
    if isinstance(J, Scene): return J
    key = json.dumps([{k: v for k, v in J.items() if k not in ("shots", "light_presets")}, preset, (J.get("light_presets") or {}).get(preset) if isinstance(preset, str) else [J.get("start_preset"), next(iter((J.get("light_presets") or {}).items()), None)], seat, dress], sort_keys=True)
    if key not in _SCENES:
        if len(_SCENES) > 15: _SCENES.clear()
        _SCENES[key] = Scene(J, preset, seat=seat, dress=dress)
    return _SCENES[key]


def chair_at(J, subject, reach=.35):
    """The chair a seated person sits on: the one named in subject["seat"], else the one that stands there."""
    if subject.get("pose", "standing") == "standing": return None
    if subject.get("seat"): return subject["seat"] if any(o["id"] == subject["seat"] and spec.is_seat(o) for o in J["objects"]) else None
    near = [(math.dist([o["pos"][0], o["pos"][2]], [subject["pos"][0], subject["pos"][2]]), o["id"]) for o in J["objects"] if spec.is_seat(o)]
    return min(near)[1] if near and min(near)[0] < reach else None


def to_numbers(S, view):
    """view dict -> the row of numbers both scorers take."""
    V = np.full(NV, -1.); lens, crop = framing.lenses(S.J); mm = lens[view.get("lens", "1x")] if isinstance(view.get("lens", "1x"), str) else float(view["lens"])
    V[TU], V[TV] = framing.half_tans(mm, view.get("aspect", "16:9"), crop); V[[CX, CY, CZ]] = view["pos"]
    V[YAW], V[PITCH] = framing.look(view["pos"], view["look_at"]) if "look_at" in view else (math.radians(view["yaw_deg"]), math.radians(view["pitch_deg"]))
    p = view.get("subject"); V[CHAIR] = 0; V[LOOK] = view.get("look") == "away"
    if view.get("hero"): V[HERO] = S.heroes.index(view["hero"])
    elif p:
        V[PX], V[PZ], V[PYAW] = p["pos"][0], p["pos"][2], math.radians(p.get("yaw_deg", 0.)); V[POSE] = S.pose(p.get("pose", "standing"), p.get("seat_h", .47), p.get("height"))
        V[CHAIR] = chair_at(S.J, p) == S.seat and S.seat is not None
    if V[CHAIR] == 0 and S.seat and (view.get("moves") or {}).get(S.seat, {}).get("absent"): V[CHAIR] = 2
    return V


def holding(S, V):
    """The ring light in whose middle the phone sits (it has a clamp for that): it is round the lens, not before it."""
    return {o["id"] for o in S.J["lights"] if o["kind"] == "ring" and math.hypot(o["pos"][0] - V[CX], o["pos"][2] - V[CZ]) < .05}


def physical(S, V):
    """Why nobody could put the phone or the person there; None when it is possible."""
    x, y, z = V[[CX, CY, CZ]]; A = S.A; B = placed_boxes(A, V)
    if not spec.inside(S.J, x, z) or not 0 < y < A.height: return "the phone is outside the room"
    if not spec.inside(S.J, x, z, .05): return "the phone is in a wall"
    out = lambda b, x, y, z, up=0.: (max(abs(b[6] * (x - b[0]) - b[7] * (z - b[2])) - b[3], 0), max(b[1] - b[4] - y, y - b[1] - b[4], 0), max(abs(b[7] * (x - b[0]) + b[6] * (z - b[2])) - b[5], 0))
    held = holding(S, V)
    for b, o in zip(B, S.owner):
        if o not in held and math.hypot(*out(b, x, y, z)) < .03: return f"the phone is inside the {S.name([g[1] for g in S.groups].index(o))}"
    if V[POSE] >= 0:
        if not spec.inside(S.J, V[PX], V[PZ], .1): return "the person stands in a wall"
        k = int(V[POSE]); mid = S.A.marks[k, 3, 1] - .25                      # a point in the middle of the chest
        for b, o in zip(B[:A.chair0 if V[CHAIR] > 0 else None], S.owner):
            if math.hypot(*out(b, V[PX], mid, V[PZ])) < .08: return f"the person stands inside the {S.name([g[1] for g in S.groups].index(o))}"
    return None


def score_view(J, view, height=HEIGHT, parts=False):
    """How good is this frame, and why? view = {pos, look_at | yaw_deg + pitch_deg, lens, aspect, subject | hero, preset, shot, roll_deg}.
    -> {"total": 0..100, "terms": {name: 0..1}, "why": [...], "fix": [...], "rejected": str | None, "shot": ...}. J may be a Scene (then its preset counts).
    What the view clears away first ("dress") is gone. parts=True adds the buffers under "buffers"."""
    p = view.get("subject"); S = scene_for(J, view.get("preset"), chair_at(J if isinstance(J, dict) else J.J, p) if p and not view.get("hero") else None, view.get("dress"))
    V = to_numbers(S, view); held = holding(S, V); A = S.without(held) if held else S.A; raw, ext, T = np.zeros(NT), np.zeros(NX), np.zeros(NT)
    if V[POSE] < 0 and V[HERO] < 0: return dict(total=0., terms={}, why=[], fix=["put a person or a thing in the shot"], rejected="nobody and nothing to look at", shot=None)
    want = view.get("shot"); allowed = np.array([want in (None, "BROLL", s) for s in terms.SHOTS[:4]]); col, bits = arithmetic(A, V, allowed, raw, ext)
    if col < 0 and want: col, bits = terms.SHOTS.index(want), bits | arithmetic(A, V, np.ones(4, bool), raw, ext)[1] | terms.WRONG_SIZE
    if col < 0: col = int(np.argmin([abs(math.log(max(raw[SIZE], 1e-3) / m)) for m in terms.SHOT[:4, 1:3].mean(1)]))
    if abs(view.get("roll_deg", 0)) > 1.5: bits |= terms.ROLLED
    W, H = frame_size(V[TU], V[TV], height); ids, iz, hidden, by = render(A, V, W, H); notes = {}; lab = shade(A, V, ids, notes); buf = buffers(A, ids, iz, lab, hidden, col, V, notes)
    words = measure(buf, ext, col, raw); low = hidden[1] < raw[CLEAR]; words.update(cover_group=by[2 if low else 1], covered=hidden[2 if low else 1], covers="you" if low and col == 3 else "your lower body" if low else "your chest", blocker=by[0], sits=V[POSE] >= 0 and S.poses[int(V[POSE])][0] != "standing", looks=ext[LOOKS]); bits |= picture_bits(hidden[0], words["foreground"], col); terms.grade(raw, col, W < H, T, NT)
    impossible = physical(S, V); r = dict(result(T, raw, words, bits, col, impossible, S.name, ext), shot=terms.SHOTS[col]); said = r.pop("said")
    if notes["pulled"] and V[POSE] >= 0 and "rival_group" in words: r["fix"] = [f"the {S.name(words['rival_group'])} in the picture makes the phone darken your face: turn away from it or cover it"] + r["fix"][:2]
    if parts: r["buffers"] = dict(ids=ids, iz=iz, lab=lab[ids], V=V, scene=S, raw=raw, ext=ext, words=words, notes=notes, bits=bits, said=said)
    return r


def buffers(A, ids, iz, lab, hidden, col, V, notes):
    """Per-pixel pictures from surface numbers and the colour table."""
    H = ids.shape[0]; room = len(A.lum) - NPART; group = A.group[ids]; z = 1 / np.maximum(iz, 1e-6)
    mirrors = []
    for j in range(len(A.mirrors)):
        s, u, v, move = mirror_seen(A, V, j)
        if s > 0 and group[int(v * H), int(u * ids.shape[1])] == A.mirrors[j, 7]: mirrors.append((s, int(A.mirrors[j, 7]), move))
    lamps = []
    for q in A.prac:
        u, v, d = framing.project(V[CX], V[CY], V[CZ], V[YAW], V[PITCH], V[TU], V[TV], q[0], q[1], q[2])
        if d > .1 and 0 <= u < 1 and 0 <= v < 1: lamps.append((u * V[TU] / V[TV], v, d, q[3], int(q[4]), q[5]))
    return dict(stops=notes["stops"], lux=notes["lux"], mirrors=mirrors, mess=A.mess, tall=A.tall, near_ok=A.fore, lamps=lamps, outline=A.outline, cover=A.cover, lab=lab[ids], subj=A.member[int(V[HERO])][group] if V[HERO] >= 0 else ids >= room, z=z, group=group, hidden=hidden, rival=A.rival_ms if col == 2 else A.rival, frame=A.frame, nice=A.nice, quiet=(group == A.group[2 + len(A.quads) + 6 * A.chair0]) if V[CHAIR] == 1 else np.zeros(ids.shape, bool),
                face_L=lab[room, 0] if V[POSE] >= 0 else 60., detail=np.minimum(.10, A.detail[group] * z * 2 * V[TV] / 180))


def result(T, raw, words, bits, col, impossible, name, ext):
    """Terms -> the answer in words. name = Scene.name."""
    hero = col == BROLL; r = {n: float(v) for n, v in zip(terms.NAMES, raw)}; r.update(words, small=raw[SIZE] < terms.SHOT[col, 1], rise=ext[RISE])
    if "behind_groups" in words:                                             # name the thing whose edge it is; bare walls only when nothing else is there
        g = words["behind_groups"]; things = [name(i) for i in g[g < len(name.__self__.groups)]]; own = [t for t in things if t not in ("wall", "floor", "ceiling")]
        r["behind"] = f"the {max(own, key=own.count)}" if own else "the line where wall and ceiling or floor meet" if {"ceiling", "floor"} & set(things) else "a corner of the walls"
    if "rival_group" in words: g = name(words["rival_group"]); r["rival"] = f"the {'bright ' if words.get('rival_bright') else ''}{g}"; r["rival_fix"] = "put less light on it or turn a little" if g in ("wall", "floor", "ceiling", "door") else "turn it off, remove it or keep it out of the frame"
    for a, b in (("cover_group", "in_front"), ("near_group", "near_lens"), ("mirror_group", "mirror")):
        if a in words and words[a] < len(name.__self__.groups): r[b] = ("" if b == "mirror" else "the ") + name(words[a])
    if "nice_group" in words: r["nice"] = name(words["nice_group"])
    Q = getattr(name, "__self__", None)
    if words.get("lamps") and hasattr(Q, "prac_ids"): r["lamp_names"] = " and the ".join(dict.fromkeys(name(Q.gid[Q.prac_ids[k]]) if Q.prac_ids[k] in Q.gid else "small lamp" for k in words["lamps"]))
    if words.get("mess_groups"):
        g = [i for i in words["mess_groups"] if i < len(Q.groups)]; n = list(dict.fromkeys(name(i) for i in g)); r["mess"] = " and ".join("the " + t for t in n[:2]) or "the clutter"
        if n == ["door"] or (n and "door" in n[0]): r["mess"], r["mess_fix"] = f"the open {n[0].removeprefix('open ')} with the dark room behind it", "close it or turn the phone"
    if "frame_group" in words: r["frame_name"] = name(words["frame_group"])
    elif words.get("frame_sides"): r["frame_name"] = " and the ".join(dict.fromkeys(name(g) for g in words["frame_sides"] if g is not None and g < len(Q.groups))) or "edge"; r["frame_side"] = True
    why, fix = terms.explain(T, raw, r, col); reasons = [t.format(**({"the face": "it", "the head": "it"} if hero else {"the face": "your face", "the head": "your head"})) for b, t in terms.REASONS.items() if bits & b]
    if not hero:                                                             # these two can say what to do
        for b, k in ((terms.STEEP, "elevation"), (terms.WRONG_SIZE, "size"), (terms.BACK, "facing")):
            if bits & b: reasons.remove(terms.REASONS[b].format(**{"the head": "your head"})); reasons.insert(0 if b == terms.STEEP else len(reasons), terms.BAD[k](r))
        fix = [f for f in fix if f not in reasons]
    if bits & terms.HIDDEN and "blocker" in words: reasons = [t.replace("something", f"the {name(words['blocker'])}") if t.startswith("something blocks") else t for t in reasons]
    if impossible: reasons.insert(0, impossible)
    used = [i for i in range(NT) if (terms.WEIGHTS[col, i] > 0 if i < IDEA0 else IDEA[col, i - IDEA0] > 0) and not (i == LOOKROOM and raw[LOOKROOM] < 0)]
    return dict(said=r, total=0. if reasons else round(float(terms.total(T, raw, col, False)), 1), terms={terms.NAMES[i]: round(float(T[i]), 3) for i in used}, why=why, fix=reasons + fix[:3 - min(2, len(reasons))], rejected=reasons[0] if reasons else None)
