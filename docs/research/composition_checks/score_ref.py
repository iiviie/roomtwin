"""Reference implementation of the frame score specified in docs/research/composition-math.md (numpy only).

Everything is computed from per-pixel buffers of ONE candidate view plus a few projected subject landmarks:
  ids    HxW int    object id per pixel (0 = nothing); `meta[id]` = dict(cls=..., subject=bool, opening=bool)
  depth  HxW float  metres along the optical axis;  lum HxW float  linear luminance (display-referred, face target 0.18-0.45)
  lab    HxWx3      CIE Lab of the previewed (exposed) image; if absent it is derived from lum (grey)
  subj   dict       crown, eyes, chin, neck, shoulder_l/r as (u, v) in 0..1 (v down), D (m), elev (deg, camera above eyes > 0),
                    yaw (deg, + = person looks towards frame right), theta (deg, head centre off the optical axis), vis (0..1)
  cam    dict       pitch, roll (deg), fx, fy in pixels
Lengths are fractions of the frame HEIGHT, so 16:9 and 9:16 share one set of numbers.
"""
import numpy as np

SHOTS = {  # head height / frame height: low edge, plateau start, plateau end, high edge
    "CU": (.36, .42, .58, .72), "MCU": (.21, .26, .36, .44), "MS": (.13, .165, .235, .29), "WS": (.05, .075, .125, .17)}
WEIGHTS = {  # soft terms, per shot; renormalised over the terms that apply
    #            CU   MCU  MS   WS
    "size":     (.08, .08, .08, .08), "eyeline":   (.12, .12, .10, .05), "place_x":  (.10, .10, .08, .06),
    "lookroom": (.05, .05, .04, .03), "distance":  (.12, .10, .04, .00), "elevation": (.09, .08, .05, .02),
    "stretch":  (.03, .03, .03, .02), "verticals": (.01, .03, .05, .08), "separation": (.12, .11, .10, .10),
    "gap":      (.03, .06, .07, .05), "merger":    (.10, .09, .07, .05), "clutter_ring": (.08, .07, .05, .03),
    "clutter":  (.02, .04, .07, .09), "rivals":    (.03, .04, .06, .06), "layers":   (.00, .01, .04, .10),
    "lines":    (.00, .01, .03, .08), "frame_in":  (.00, .01, .03, .06), "balance":  (.02, .02, .03, .05)}
CRITICAL = ("eyeline", "distance", "separation", "merger", "rivals", "clutter_ring", "size", "elevation", "place_x", "lookroom", "gap")


def trap(x, a, b, c, d):
    """0 below a, 1 on [b, c], 0 above d, smooth in between."""
    s = lambda t: (lambda t: t * t * (3 - 2 * t))(np.clip(t, 0, 1))
    lo = 1. if x >= b else s((x - a) / max(b - a, 1e-9)) if b > a else 0.
    hi = 1. if x <= c else s((d - x) / max(d - c, 1e-9)) if d > c else 0.
    return float(min(lo, hi))


def gauss(x, mu, sig):
    return float(np.exp(-.5 * ((x - mu) / sig) ** 2))


def dilate(m, r):
    """Binary dilation by a (2r+1) square, via an integral image."""
    H, W = m.shape
    I = np.pad(np.cumsum(np.cumsum(m.astype(np.int32), 0), 1), ((1, 0), (1, 0)))
    y, x = np.arange(H), np.arange(W)
    y0, y1, x0, x1 = np.maximum(y - r, 0), np.minimum(y + r + 1, H), np.maximum(x - r, 0), np.minimum(x + r + 1, W)
    return (I[y1][:, x1] - I[y0][:, x1] - I[y1][:, x0] + I[y0][:, x0]) > 0


def lum_to_lab(lum):
    y = np.clip(lum, 0, 1)
    L = np.where(y > .008856, 116 * np.cbrt(y) - 16, 903.3 * y)
    return np.stack([L, 0 * L, 0 * L], -1)


def edges(lab, ids, depth):
    """Boolean edge map: visible contrast (>= 8 dE per pixel step) and the local gradient orientation."""
    gx = np.zeros(ids.shape); gy = np.zeros(ids.shape)
    dx = np.linalg.norm(np.diff(lab, axis=1), axis=-1); dy = np.linalg.norm(np.diff(lab, axis=0), axis=-1)
    gx[:, :-1] = dx; gy[:-1] = dy
    return np.maximum(gx, gy) >= 8, gx, gy


def score(ids, depth, lum, subj, cam, meta, shot="MCU", lab=None, vertical=False, offcentre_ok=False):
    """-> dict(total, rejects=[...], terms={name: (score, raw value)}, why=[...])."""
    H, W = ids.shape; asp = W / H; lab = lum_to_lab(lum) if lab is None else lab
    col = ("CU", "MCU", "MS", "WS").index(shot); T = {}; rej = []
    P = {k: np.array(subj[k], float) for k in ("crown", "eyes", "chin", "neck", "shoulder_l", "shoulder_r")}
    hh = P["chin"][1] - P["crown"][1]; hw = .72 * hh                       # head height / width in frame heights
    u, v = P["eyes"]; yaw = subj["yaw"]
    sub_ids = [i for i, m in meta.items() if m.get("subject")]; S = np.isin(ids, sub_ids); Zs = subj["D"]
    yy, xx = np.mgrid[:H, :W]; X = (xx + .5) / H; Y = (yy + .5) / H       # both in frame heights
    cx, cy = u * asp, (P["crown"][1] + P["chin"][1]) / 2
    q = np.hypot((X - cx) / (hw / 2), (Y - cy) / (hh / 2))                # 1 on the head outline

    # ---- hard constraints
    a, b, c, d = SHOTS[shot]
    if subj["vis"] < .97: rej.append("something blocks the face")
    if not .02 * asp < cx - hw / 2 or not cx + hw / 2 < .98 * asp or P["chin"][1] > .97: rej.append("head leaves the frame")
    if P["crown"][1] < (-.12 * hh if shot == "CU" else .015): rej.append("top of the head is cut off")
    if not a <= hh <= d: rej.append("wrong shot size")
    if Zs < .55: rej.append("camera closer than 55 cm: nose and forehead balloon")
    if abs(cam["roll"]) > 1.5: rej.append("camera is not level")
    if abs(subj["elev"]) > 25: rej.append("extreme high / low angle")
    near = (~S) & (depth < .8 * Zs) & (depth > 0)
    if near.mean() > .30: rej.append("foreground object covers the frame")

    # ---- the person in the frame
    T["size"] = (trap(hh, a, b, c, d), hh)
    e0 = {"CU": (.24, .32, .44, .54), "MCU": (.20, .29, .42, .52), "MS": (.16, .24, .40, .50), "WS": (.14, .22, .48, .62)}[shot]
    if vertical: e0 = tuple(t + s for t, s in zip(e0, (.02, .02, .02, .02)))  # room for the top UI bar
    T["eyeline"] = (trap(v, *e0), v)
    k = np.clip(abs(yaw) / 30, 0, 1); star = .5 - np.sign(yaw) * k * (.06 if vertical else 1 / 6)
    sx = gauss(u, star, .055 if vertical else .075)
    if not vertical: sx = max(sx, (.9 if offcentre_ok else .7) * max(gauss(u, 1 / 3, .06), gauss(u, 2 / 3, .06)))
    T["place_x"] = (sx, u)
    if abs(yaw) > 12: T["lookroom"] = (trap((1 - u) if yaw > 0 else u, .38, .54, .74, .90), (1 - u) if yaw > 0 else u)
    T["distance"] = (trap(Zs, .45, 1.15, 9, 99), Zs)
    T["elevation"] = (1. if -4 <= subj["elev"] <= 10 else gauss(subj["elev"], -4 if subj["elev"] < -4 else 10, 9), subj["elev"])
    st = 1 / np.cos(np.radians(subj["theta"])) - 1; T["stretch"] = (trap(st, -1, -1, .05, .17), st)

    # ---- picture geometry
    E, gx, gy = edges(lab, ids, depth); bgE = E & ~S
    psi = np.degrees(np.arctan(W / 2 / cam["fx"] * np.tan(np.radians(abs(cam["pitch"])))))
    T["verticals"] = (trap(psi, -1, -1, 2., 9.), psi)

    # ---- separation of head + shoulders from what is behind
    up = S & (Y < P["chin"][1] + .9 * hh); r1 = max(1, round(.02 * H)); r2 = max(2, round(.05 * H))
    ring = dilate(up, r2) & ~dilate(up, r1) & ~S & (Y < P["chin"][1] + .7 * hh); inner = up & dilate(~S, r2)
    if ring.any() and inner.any():
        # each ring pixel against the nearest-by-angle inner pixels: 24 sectors around the head centre
        ang = np.arctan2(Y - cy, X - cx); sec = ((ang + np.pi) / (2 * np.pi) * 24).astype(int) % 24; ds = []
        for i in range(24):
            A, B = ring & (sec == i), inner & (sec == i)
            if A.sum() >= 2 and B.sum() >= 2:
                ds.append((np.linalg.norm(np.median(lab[A], 0) - np.median(lab[B], 0)), A.sum()))
        ds = np.array(ds) if ds else np.array([[0., 1.]])
        f = (np.clip(ds[:, 0] / 18, 0, 1) * ds[:, 1]).sum() / ds[:, 1].sum(); T["separation"] = (float(f), float(np.median(ds[:, 0])))
        gap = float(np.median(depth[ring])) - Zs; T["gap"] = (.15 + .85 * trap(gap, .15, 1.3, 99, 100), gap)

    # ---- mergers: contrasty near-vertical edges growing out of the crown; near-horizontal ones through eyes..neck
    band = (q > 1.08) & (q < 1.7) & ~S; top = band & (Y < P["eyes"][1]) & (np.abs(X - cx) < .62 * hw)
    vert = bgE & (gx > 1.5 * gy); horz = bgE & (gy > 1.5 * gx)
    rows = max(1, len(np.unique(yy[top]))); m_v = len(np.unique(yy[top & vert])) / rows if top.any() else 0.
    side = (~S) & (np.abs(X - cx) < 1.3 * hw) & (Y > P["eyes"][1] - .1 * hh) & (Y < P["neck"][1] + .1 * hh)
    m_h = 0.
    if side.any():
        cnt = (horz & side).sum(1) / np.maximum(side.sum(1), 1); m_h = float(np.convolve(cnt, np.ones(3), "same").max())
    m = max(min(1, m_v * 1.2), .8 * min(1, m_h * 1.3)); T["merger"] = (1 - m, m)

    # ---- background
    T["clutter_ring"] = (trap(float(E[(q > 1.1) & (q < 2.6) & ~S].mean()) if ((q > 1.1) & (q < 2.6) & ~S).any() else 0., -1, -1, .05, .20),
                         float(E[(q > 1.1) & (q < 2.6) & ~S].mean()) if ((q > 1.1) & (q < 2.6) & ~S).any() else 0.)
    cl = float(bgE.sum() / max((~S).sum(), 1)); T["clutter"] = (.7 + .3 * trap(cl, .0, .012, 1, 2) if cl < .012 else trap(cl, -1, -1, .06, .16), cl)
    # attention rivals: bright patches, readable text / faces / screens (meta 'rival' 0..1), away from the head
    L = lab[..., 0]; face = S & (q < .8); Lf = float(np.median(L[face])) if face.any() else 60.
    hot = (~S) & (L > max(Lf + 12, 88)); riv = float(hot.mean()) * 3
    for i, mt in meta.items():
        if mt.get("rival"): riv += mt["rival"] * float((ids == i).mean()) * 2
    T["rivals"] = (trap(riv, -1, -1, .06, .60), riv)

    # ---- structure (bonuses: absent = neutral-ish .5, not 0)
    dz = depth[~S & (depth > 0)]; fg = float((dz < .75 * Zs).mean()); mid = float(((dz > .75 * Zs) & (dz < Zs + 1)).mean()); far = float((dz > Zs + 1).mean())
    T["layers"] = (.4 + .2 * trap(fg, 0, .04, .22, .4) + .2 * trap(mid, .02, .10, 1, 2) + .2 * trap(far, .05, .2, 1, 2), fg)
    if bgE.sum() > 20:  # share of straight-edge pixels whose tangent line passes through the head
        yb, xb = np.nonzero(bgE & (Y > 0)); g = np.stack([gx[yb, xb], gy[yb, xb]], 1); T0 = np.stack([X[yb, xb] - cx, Y[yb, xb] - cy], 1)
        sgx = np.sign(np.diff(L, axis=1, append=L[:, -1:]))[yb, xb]; sgy = np.sign(np.diff(L, axis=0, append=L[-1:]))[yb, xb]
        n = g * np.stack([sgx, sgy], 1); n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        far_ = np.linalg.norm(T0, axis=1) > 1.2 * hh; ll = float((np.abs((n * T0).sum(1))[far_] < .5 * hh).mean()) if far_.any() else 0.
        T["lines"] = (.45 + .55 * trap(ll, .10, .35, 1, 2), ll)
    fr = 0.
    for i, mt in meta.items():
        if mt.get("opening"):
            m_ = ids == i
            if m_.sum() < .02 * H * W: continue
            x0, x1, y0 = X[m_].min(), X[m_].max(), Y[m_].min(); area = float((x1 - x0) * (Y[m_].max() - y0) / asp)
            if x0 < cx - .75 * hw and x1 > cx + .75 * hw and y0 < P["crown"][1] - .12 * hh and x0 > .02 and x1 < asp - .02: fr = max(fr, trap(area, .06, .14, .6, .85))
    T["frame_in"] = (.5 + .5 * fr, fr)
    M = np.abs(L - np.median(L)) + 25. * S; dcx = float((M * (xx + .5)).sum() / M.sum() / W) - .5; T["balance"] = (gauss(dcx, 0, .12), dcx)

    w = {k: WEIGHTS[k][col] for k in T}; sw = sum(w.values()); mean = sum(w[k] * T[k][0] for k in T) / sw
    worst = min((T[k][0] for k in CRITICAL if k in T and w[k] >= .03), default=1.)
    total = 0. if rej else 100 * (.7 * mean + .3 * worst)
    return dict(total=total, rejects=rej, terms=T, why=explain(T, w, shot, u, vertical))


GOOD = {"eyeline": "eyes sit {0:.0%} down the frame, so the head has natural room above it", "place_x": "you are placed where a viewer expects you (x = {0:.0%})",
        "distance": "camera is {0:.2f} m away, far enough that your face keeps its real proportions", "elevation": "camera is close to your eye level ({0:+.0f} deg)",
        "separation": "you stand out clearly from what is behind you (dE {0:.0f})", "gap": "{0:.1f} m of air behind you gives depth", "merger": "nothing grows out of your head",
        "clutter_ring": "the area around your face is calm", "clutter": "background has some life without being busy", "lines": "{0:.0%} of the lines in the room point at you",
        "frame_in": "the opening behind you works as a frame", "layers": "there is something near, middle and far", "size": "your head is the right size for this shot",
        "lookroom": "there is space in the direction you are facing", "stretch": "face is not stretched by the lens edge", "verticals": "walls and doors stand upright",
        "rivals": "nothing brighter or more readable competes with your face", "balance": "left and right feel evenly weighted"}
BAD = {"eyeline": "eyes sit {0:.0%} down the frame: tilt or move the camera so they land around 29-42%", "place_x": "you sit at x = {0:.0%}, neither centred nor on a third",
       "distance": "camera is only {0:.2f} m away: step back to 1.2 m or more and use the 2x lens", "elevation": "camera is {0:+.0f} deg from eye level: bring it to eye height",
       "separation": "you blend into the background (dE {0:.0f}): light yourself or change what is behind you", "gap": "only {0:.1f} m between you and the background: move away from the wall",
       "merger": "an edge runs into your head or neck: shift the camera sideways 10-20 cm", "clutter_ring": "busy detail right around your face", "clutter": "background is busy ({0:.0%} edges)",
       "lines": "room lines lead away from you", "frame_in": "no framing element", "layers": "flat: everything is at one distance", "size": "head size is off for this shot",
       "lookroom": "you face the near edge: leave more space in front of you", "stretch": "head is near the edge of a wide lens and gets stretched", "verticals": "walls lean by {0:.0f} deg: level the camera",
       "rivals": "a bright, readable or lit thing competes with your face", "balance": "weight is all on one side"}


def explain(T, w, shot, u, vertical, n=3):
    gain = sorted(((w[k] * (T[k][0] - .5), k) for k in T), reverse=True); loss = sorted(((w[k] * (1 - T[k][0]), k) for k in T), reverse=True)
    return ["+ " + GOOD[k].format(T[k][1]) for g, k in gain[:n] if T[k][0] > .8] + ["- " + BAD[k].format(T[k][1]) for g, k in loss[:n] if T[k][0] < .6]
