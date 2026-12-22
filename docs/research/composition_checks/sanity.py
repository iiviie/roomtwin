"""Deliberately bad frames must score below the good one. A tiny numpy ray caster renders a GENERIC made-up room
(not anyone's real room) into id / depth / Lab buffers, then score_ref.score() is run on them.   python sanity.py [--png dir]"""
import sys, time, numpy as np
from score_ref import score, SHOTS

EYE = 1.18  # seated eye height, m


class Room:
    """x right, y away from the camera side, z up. Boxes (lo, hi, Lab colour, meta) and subject ellipsoids (centre, radii, Lab, part)."""

    def __init__(s, sx=1.9, sy=2.2, yaw=0, shirt=(35, 5, -25), wall=(72, 2, 8), **k):
        s.boxes = [((0, 0, -.1), (4, 4.2, 0), (45, 8, 18), dict(cls="floor")), ((0, 4.2, 0), (4, 4.3, 2.7), wall, dict(cls="wall")),
                   ((-.1, 0, 0), (0, 4.2, 2.7), wall, dict(cls="wall")), ((4, 0, 0), (4.1, 4.2, 2.7), wall, dict(cls="wall")),
                   ((0, 0, 2.7), (4, 4.2, 2.8), (90, 0, 2), dict(cls="ceiling")),
                   ((.05, 3.85, 0), (.95, 4.2, 1.9), (40, 14, 26), dict(cls="shelf", books=True)), ((3.1, 3.6, 0), (3.5, 4.0, .9), (42, -28, 24), dict(cls="plant"))]
        s.sub = [((sx, sy, EYE), (.078, .095, .112), (68, 14, 18), "head"), ((sx, sy + .01, EYE + .035), (.085, .10, .102), (18, 3, 5), "hair"),
                 ((sx, sy, EYE - .20), (.055, .055, .10), (62, 14, 18), "neck"), ((sx, sy + .03, EYE - .58), (.23, .13, .36), shirt, "torso")]
        s.hair_front = sy - .055; s.sx, s.sy, s.yaw = sx, sy, yaw; s.light = np.array([sx - 1.1, sy - 1.3, 1.9]); s.key, s.amb, s.window = 1., .35, None

    def add(s, lo, hi, lab, **m): s.boxes.append((lo, hi, lab, m)); return s


def lab_to_y(L): return np.where(L > 8, ((L + 16) / 116) ** 3, L / 903.3)
def y_to_lab(y): y = np.clip(y, 0, 1); return np.where(y > .008856, 116 * np.cbrt(y) - 16, 903.3 * y)


def render(room, cam, tgt=None, f35=52, vertical=False, h=180, pitch=None, yaw=None, roll=0.):
    asp = 9 / 16 if vertical else 16 / 9; w = round(h * asp); F = f35 / (36 if vertical else 20.25); f = F * h; C = np.array(cam, float)
    if tgt is not None:
        d = np.array(tgt, float) - C; yaw = np.arctan2(d[0], d[1]) if yaw is None else yaw; pitch = np.arctan2(d[2], np.hypot(d[0], d[1])) if pitch is None else pitch
    fw = np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), np.sin(pitch)]); rt = np.array([np.cos(yaw), -np.sin(yaw), 0]); up = np.cross(rt, fw)
    c, s_ = np.cos(np.radians(roll)), np.sin(np.radians(roll)); rt, up = c * rt + s_ * up, -s_ * rt + c * up
    y, x = np.mgrid[:h, :w]; D = ((x + .5 - w / 2) / f)[..., None] * rt - ((y + .5 - h / 2) / f)[..., None] * up + fw
    Z = np.full((h, w), 1e9); I = np.zeros((h, w), int); N = np.zeros((h, w, 3)); A = np.zeros((h, w, 3)); meta = {}; headfull = None
    for i, (lo, hi, lab, m) in enumerate(room.boxes, 1):
        meta[i] = m; lo, hi = np.array(lo, float), np.array(hi, float)
        with np.errstate(divide="ignore", invalid="ignore"): t0, t1 = (lo - C) / D, (hi - C) / D
        a, b = np.minimum(t0, t1), np.maximum(t0, t1); tn = np.nanmax(a, -1); tf = np.nanmin(b, -1); hit = (tn < tf) & (tn > .02) & (tn < Z); ax = np.nanargmax(a, -1)
        Z = np.where(hit, tn, Z); I[hit] = i; n = np.zeros((h, w, 3)); np.put_along_axis(n, ax[..., None], 1., -1); N[hit] = (-np.sign(D) * n)[hit]
        col = np.broadcast_to(np.array(lab, float), (h, w, 3)).copy()
        if m.get("books"):  # shelves of coloured spines
            p = C + D * np.where(hit, tn, 0)[..., None]; k = (np.floor(p[..., 0] / .045) * 7 + np.floor(p[..., 2] / .32) * 13).astype(int); g = (p[..., 2] % .32) > .27
            col[..., 0] = 25 + (k * 37 % 50); col[..., 1] = (k * 53 % 60) - 30; col[..., 2] = (k * 29 % 60) - 20; col[g] = lab
        A[hit] = col[hit]
    for j, (c0, r, lab, part) in enumerate(room.sub):
        i = 100 + j; meta[i] = dict(cls=part, subject=True); c0, r = np.array(c0), np.array(r); o, d = (C - c0) / r, D / r
        a, b, q = (d * d).sum(-1), (o * d).sum(-1), (o * o).sum() - 1; disc = b * b - a * q; t = np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0))) / a, 1e9)
        if part == "hair":  # hair covers the upper / back part only
            p = C + D * t[..., None]; t = np.where((p[..., 1] > room.hair_front) | (p[..., 2] > c0[2] + .04), t, 1e9)
        if part in ("head", "hair"): headfull = (t < 1e8) if headfull is None else headfull | (t < 1e8)
        hit = t < Z; Z = np.where(hit, t, Z); I[hit] = i; p = C + D * np.minimum(t, 50)[..., None]; n = (p - c0) / r ** 2; N[hit] = (n / np.linalg.norm(n, axis=-1, keepdims=True))[hit]; A[hit] = lab
    P = C + D * np.minimum(Z, 50)[..., None]; l = room.light - P; dl = np.linalg.norm(l, axis=-1); E = room.amb + room.key * np.maximum((l * N).sum(-1), 0) / dl ** 3 * 1.6
    lum = lab_to_y(A[..., 0]) * E
    for i, m in meta.items():
        if m.get("emit"): lum = np.where(I == i, m["emit"], lum)
    face = I == 100; expo = .36 / max(np.median(lum[face]), 1e-6) if face.any() else 1.
    if room.window: expo = min(expo, 1.6 / max(np.percentile(lum, 97), 1e-6))   # a camera on auto protects the highlights
    lum = np.clip(lum * expo, 0, 1); lab = A.copy(); lab[..., 0] = y_to_lab(lum)
    pr = lambda p: (lambda v: (.5 + f * (v @ rt) / (v @ fw) / w, .5 - f * (v @ up) / (v @ fw) / h))(np.array(p, float) - C)
    hd = np.array([room.sx, room.sy, EYE]); v = hd - C; Dz = float(v @ fw); th = np.degrees(np.arccos(Dz / np.linalg.norm(v)))
    subj = dict(crown=pr(hd + [0, 0, .137]), eyes=pr(hd + [0, -.09, .02]), chin=pr(hd + [0, -.05, -.107]), neck=pr(hd + [0, 0, -.2]), shoulder_l=pr(hd + [-.2, 0, -.3]), shoulder_r=pr(hd + [.2, 0, -.3]),
                D=float(np.linalg.norm(v)), elev=float(np.degrees(np.arctan2(C[2] - EYE, np.hypot(v[0], v[1])))), yaw=room.yaw, theta=float(th),
                vis=float(np.isin(I, [100, 101])[headfull].mean()) if headfull.any() else 0.)
    return dict(ids=I, depth=np.where(Z < 1e8, Z, 0), lum=lum, lab=lab, subj=subj, cam=dict(pitch=float(np.degrees(pitch)), roll=roll, fx=f, fy=f), meta=meta, vertical=vertical)


def frame(room, dist=2.0, f35=52, shot="MCU", az=0., cz=EYE + .04, u=.5, v=.36, hh=None, vertical=False, **k):
    """Aim the camera so the eyes land at (u, v). az = camera azimuth around the subject in degrees."""
    a = np.radians(az); C = np.array([room.sx - dist * np.sin(a), room.sy - dist * np.cos(a), cz]); F = f35 / (36 if vertical else 20.25); asp = 9 / 16 if vertical else 16 / 9
    dv = np.array([room.sx, room.sy - .09, EYE + .02]) - C; yaw = np.arctan2(dv[0], dv[1]) - np.arctan((u - .5) * asp / F); pitch = np.arctan2(dv[2], np.hypot(dv[0], dv[1])) + np.arctan((v - .5) / F)
    return render(room, C, None, f35, vertical, pitch=pitch, yaw=yaw, **k), shot


def cases():
    R = Room; yield "GOOD  chest-up, 2.0 m, 2x lens, 2 m from wall", *frame(R())
    yield "GOOD  same, 9:16", *frame(R(), f35=52, dist=1.9, vertical=True, v=.38, shot="MS")
    yield "GOOD  turned 30 deg, on the third, facing in", *frame(R(yaw=30), u=1 / 3)
    yield "bad   turned 30 deg, facing out of frame", *frame(R(yaw=30), u=2 / 3)
    yield "bad   0.75 m on the 1x lens, same head size", *frame(R(), dist=.75, f35=20)
    yield "bad   eyes at 58% (too much headroom)", *frame(R(), v=.58)
    yield "bad   head cut off", *frame(R(), v=.13)
    yield "bad   off at the edge, u = .16", *frame(R(), u=.16)
    yield "bad   camera low, looking up 20 deg", *frame(R(), cz=EYE - .72)
    yield "bad   camera high, looking down 22 deg", *frame(R(), cz=EYE + .80)
    yield "bad   camera rolled 5 deg", *frame(R(), roll=5)
    yield "bad   lamp pole behind the head", *frame(R().add((1.88, 3.2, 0), (1.93, 3.25, 2.0), (15, 0, 0), cls="lamp stand"))
    yield "bad   shelf edge through the neck", *frame(R().add((.96, 3.9, 0), (3.0, 4.2, 1.08), (25, 8, 14), cls="sideboard"))
    yield "bad   back against the wall", *frame(R(sy=4.03))
    yield "bad   dark shirt and hair on a dark wall", *frame(R(shirt=(16, 2, 3), wall=(15, 2, 4)))
    r = R(wall=(66, 14, 17), shirt=(66, 12, 16)); yield "bad   wall and shirt the colour of the skin", *frame(r)
    r = R(); rng = np.random.default_rng(1)
    for _ in range(60):
        x, z, a, b = rng.uniform(.6, 3.2), rng.uniform(.5, 2.0), *rng.uniform(.04, .16, 2); r.add((x, 4.05, z), (x + a, 4.2, z + b), (rng.uniform(10, 95), *rng.uniform(-50, 50, 2)), cls="clutter")
    yield "bad   60 small things on the wall behind", *frame(r)
    r = R().add((1.2, 4.1, .9), (2.6, 4.2, 2.1), (95, 0, 0), cls="window", emit=9.); r.window = True; r.key = .25; yield "bad   bright window right behind", *frame(r)
    yield "bad   monitor in front of the chin", *frame(R().add((1.6, 1.3, .8), (2.2, 1.34, 1.15), (10, 0, 0), cls="monitor"))


if __name__ == "__main__":
    out = sys.argv[sys.argv.index("--png") + 1] if "--png" in sys.argv else None; res = []; t = 0
    for i, (name, v, shot) in enumerate(cases()):
        t0 = time.perf_counter(); r = score(v["ids"], v["depth"], v["lum"], v["subj"], v["cam"], v["meta"], shot, v["lab"], v["vertical"]); t += time.perf_counter() - t0
        res.append((name, r["total"])); print(f"{r['total']:5.1f}  {name}" + (f"   REJECT: {'; '.join(r['rejects'])}" if r["rejects"] else ""))
        if "-v" in sys.argv: print("       " + "  ".join(f"{k}={s:.2f}({float(x):.2f})" for k, (s, x) in r["terms"].items()))
        for w in r["why"]: print("        " + w)
        if out:
            import cv2; cv2.imwrite(f"{out}/{i:02d}.png", cv2.cvtColor(v["lab"].astype(np.float32), cv2.COLOR_LAB2BGR) * 255)
    good = [s for n, s in res if n.startswith("GOOD")]; bad = [s for n, s in res if n.startswith("bad")]
    print(f"\nlowest good {min(good):.1f}, highest bad {max(bad):.1f}, scoring time {1000 * t / len(res):.1f} ms per 320x180 view"); assert min(good) > max(bad), "a bad frame beat a good one"
