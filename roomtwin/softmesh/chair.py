"""A moulded plastic armchair ("monobloc") with a high tufted back and tied seat pads, built from curves: numpy only, no downloads.

It is the chair of room1, but every size is a parameter, so any chair of this very common type can be fitted (place.py) to photos.
Frame: x = width, y up, front +z, origin on the floor in the middle between the feet. Sizes in metres.
Why by hand: the generated mesh had the right design but wavy plastic, spikes where the ribbons are, and a lumpy leg.
"""
import numpy as np
from .kit import Mesh, loft, outward, rounded, shell, spline

P0 = dict(h=.873, seat_h=.405, arm_h=.637, back_w=.400, arm_w=.057, front_x=.249, front_z=.246, rear_x=.217, rear_z=-.188,
          top_z=-.284, hip_z=-.130, bulge=.034, cols=8, rows=10, pads=2, pad_t=.050, pad_front=.292)
PLASTIC = {"kind": "plastic", "color": "#33251f", "rough": .36, "texture": False}
FABRIC = {"kind": "fabric", "color": "#46555c", "thread_mm": .7, "bump_mm": .12, "rough": .9}


def smooth(x, a, b): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def back_edge(p, y):
    """(half width, z) of the back plate's side edge at height y."""
    H = [.36, p["seat_h"] + .055, .66, .74, p["h"]]; w = p["back_w"] / 2
    return np.interp(y, H, [w * .92, w * .95, w * 1.0, w * 1.0, w]), np.interp(y, H, [p["hip_z"] + .005, p["hip_z"] - .006, p["hip_z"] - .052, p["hip_z"] - .089, p["top_z"]])


def back_plate(p):
    """Front and back face of the back: rails, corner blocks and a recessed tufted panel, all as displacement of one grid."""
    nc, nr = p["cols"], p["rows"]; cell = np.array([0, .07, .15, .32, .5, .68, .85, .93]); e = .02
    s = np.r_[-1.5, -1.42, -1.25, -1.06, -1 - e, (np.add.outer(np.arange(nc), cell).ravel() / nc * 2 - 1), 1, 1 + e, 1.06, 1.25, 1.42, 1.5]
    y0, y1 = p["seat_h"] + .055, p["h"] - .083; t = np.r_[-.29, -.2, -.1, -.03, -.012, np.add.outer(np.arange(nr), cell).ravel() / nr, 1, 1.012, 1.03, 1.1, 1.17, 1.225, 1.244]
    S, T = np.meshgrid(s, t); arch = .012 * smooth(T, .5, 1.)
    y = np.where(T <= 1, y0 + T * (y1 - y0), y1 + (T - 1) / .244 * (p["h"] - y1)) + arch * (1 - np.minimum(np.abs(S), 1.) ** 2) * (1 - .75 * smooth(T, 1.02, 1.24))
    y = np.maximum(y, .365); W, z = back_edge(p, y); q = np.minimum(np.abs(S), 1.); pw = np.interp(T, [0, 1], [.118, .134]) * p["back_w"] / .4      # half width of the panel
    x = np.sign(S) * np.where(np.abs(S) <= 1, q * pw, pw + (np.abs(S) - 1) / .5 * (W - pw)); z = z - p["bulge"] * np.interp(y, [.36, .6, .87], [.7, 1, 1]) * (1 - (x / W) ** 2)
    inside = (np.abs(S) < 1) & (T > 0) & (T < 1); u, v = (S + 1) / 2 * nc, T * nr; cu, cv = np.abs(np.sin(np.pi * u)), np.abs(np.sin(np.pi * v))
    du, dv = (np.abs(u - np.round(u)) / nc * 2 * pw), np.abs(v - np.round(v)) / nr * (y1 - y0); knot = (np.round(u) % nc > 0) & (np.round(v) % nr > 0); r = np.hypot(du, dv)
    d = np.where(inside, -.0062 + .0058 * (cu * cv) ** .42 - .0012 * np.exp(-(r / .006) ** 2) + np.where(knot, .0022 * np.exp(-(r / .0028) ** 4), 0), 0.)
    d -= .0022 * (np.isclose(np.abs(S), 1) & (T > 1)) + .0022 * (np.isclose(T, 1) & (np.abs(S) > 1)) + .002 * (np.isclose(T, 0) & (np.abs(S) > 1)) + .004 * (np.isclose(np.abs(S), 1) & (T <= 1) & (T >= 0))
    P = np.stack([x, y, z], -1); N = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)); N /= np.linalg.norm(N, axis=-1, keepdims=True); N *= np.sign(N[..., 2:3])
    return shell(P + N * d[..., None], .0062)


def band(p, side):
    """The flange of the back that turns into the arm and folds down in front: one ribbon that twists by 90 degrees."""
    A, w = p["arm_h"], p["arm_w"]; xi = p["front_x"] - .003 - w; zf = p["front_z"]; e = lambda y: back_edge(p, y)
    S = [(e(p["h"])[0], p["h"] - .002, p["top_z"], 0, .024, .012), (e(.80)[0], .80, e(.80)[1], 0, .025, .012), (e(.735)[0], .735, e(.735)[1] + .001, 10, .025, .013),
         (e(.69)[0] + .001, .688, e(.69)[1] + .005, 30, .028, .015), (e(.66)[0] + .001, A + .016, e(.66)[1] + .030, 60, .038, .019), (xi + .004, A - .010, p["hip_z"] + .010, 80, .050, .022), (xi + .002, A - .022, p["hip_z"] + .064, 90, w, .023),
         (xi, A - .021, 0, 90, w, .023), (xi, A - .012, .09, 90, w, .023), (xi, A - .002, .17, 90, w, .023), (xi, A, zf - .034, 90, w, .023), (xi, A - .0008, zf - .013, 90, w, .022), (xi, A - .005, zf - .004, 90, w, .02),
         (xi, A - .016, zf - .0003, 90, w, .017), (xi, A - .036, zf + .0004, 90, w, .013), (xi, A - .075, zf - .003, 90, w - .002, .008)]
    C = spline(S, 74, 1); X = C[:, :3]; t = np.gradient(X, axis=0); t[:, 0] = 0; t /= np.linalg.norm(t, axis=1, keepdims=True); n = np.c_[np.zeros(len(t)), -t[:, 2], t[:, 1]]; ex = np.array([1., 0, 0]); R = []
    for c, q, k in zip(C, X, range(len(C))):
        a = np.radians(c[3]); wd = np.cos(a) * n[k] + np.sin(a) * ex; nb = np.cos(a) * ex - np.sin(a) * n[k]; W, th = c[4:6]
        sec = rounded([(0, 0), (W, -.0015), (W, -th), (0, -th)], [.0045, min(.011, .45 * th), .003, .003], 4); R.append(q + sec[:, :1] * wd + sec[:, 1:] * nb)
    R = np.array(R); R[..., 0] *= side; return loft(R)


def rim(p):
    """Rolled edge along the top of the back, and down its sides below the arms."""
    w = p["back_w"] / 2; x = np.r_[np.linspace(-w + .001, -.140, 6), -.134, np.linspace(-.128, .128, 24), .134, np.linspace(.140, w - .001, 6)]
    y = p["h"] - .0015 + np.where(np.abs(x) < .131, -.0035 + .0035 * (1 - (x / .131) ** 2), 0); z = p["top_z"] - p["bulge"] * (1 - (x / w) ** 2)
    n = np.array([0, -.31, -.95]); up = np.array([0, .95, -.31]); sec = rounded([(-.0035, 0), (.024, 0), (.024, -.013), (-.0035, -.013)], .0045, 4)
    out = [loft(np.stack([np.array([a, b, c]) + sec[:, :1] * n + sec[:, 1:] * up for a, b, c in zip(x, y, z)]))]
    for side in (-1, 1):
        ys = np.linspace(.70, .372, 16); W, z = back_edge(p, ys); sec = rounded([(-.0032, 0), (.015, 0), (.015, -.009), (-.0032, -.009)], .003, 3)
        R = np.stack([np.array([a, b, c]) + sec[:, :1] * n + sec[:, 1:] * np.array([1., 0, 0]) for a, b, c in zip(W, ys, z)]); R[..., 0] *= side; out.append(loft(R))
    return out


def leg(stations, sx, sz):
    """Angle-shaped leg, open towards the inside. Stations from the top: (y, outer corner x, z, plate widths along x and z)."""
    R = []; th = .0065
    for y, x, z, a, b in spline(np.array(stations)[:, [0, 1, 2, 3, 4]], 12, 1):
        s = rounded([(0, 0), (-a, 0), (-a, -th), (-th, -th), (-th, -b), (0, -b)], [.006, .0025, .0025, .004, .0025, .0025], 3); R.append(np.c_[sx * (x + s[:, 0]), np.full(len(s), y), z + sz * s[:, 1]])
    R = np.array(R); foot = R[-1].copy(); foot[:, 1] = 0; R[-1, :, 1] = .004; return loft(np.r_[R, foot[None]])


def seat(p):
    """Seat plate with a rolled front edge and an apron that is deeper next to the legs."""
    a = np.linspace(0, 2 * np.pi, 97)[:-1]; e = 4.6; cx, cz = np.cos(a), np.sin(a); zc, dz = (p["front_z"] - .006 + p["hip_z"] + .012) / 2, (p["front_z"] - .006 - p["hip_z"] - .012) / 2
    ux, uz = np.sign(cx) * np.abs(cx) ** (2 / e), np.sign(cz) * np.abs(cz) ** (2 / e); hw = np.interp(uz, [-1, 1], [p["back_w"] / 2 * .9, p["front_x"] - .012]); H = p["seat_h"]
    apron = .030 + .055 * np.abs(ux * uz) ** 1.5; ring = lambda k, y: np.c_[ux * hw * k, np.broadcast_to(y, len(a)), zc + uz * dz * k]
    dip = lambda k: H - .008 + .010 * k ** 2
    R = [ring(k, dip(k)) for k in (.02, .3, .6, .85)] + [ring(.955, H + .001), ring(.985, H - .003), ring(.998, H - .012), ring(1., H - .02), ring(1.004, H - apron), ring(.99, H - apron), ring(.985, H - .02), ring(.95, H - .009)] + [ring(k, dip(k) - .007) for k in (.85, .5, .02)]
    return loft(np.array(R))


def pad(p, y, seed, front, tuft=True, n=60):
    """Stitched seat pad: flat pillow with 3 x 3 tufts, pulled seams and small folds. Different seeds give different pads."""
    rng = np.random.default_rng(seed); hw, z0, z1 = .187, p["hip_z"] - .012, front; t = p["pad_t"]
    g = np.sin(np.linspace(-1, 1, n) * np.pi / 2) * .35 + np.linspace(-1, 1, n) * .65; U, V = np.meshgrid(g, g); k = np.maximum(np.abs(U), np.abs(V)); ph = np.arctan2(V, U)
    X = U * hw * (1 - .10 * smooth(-V, .2, 1) - .025 * V ** 2 * U ** 2) ; Z = (z0 + z1) / 2 + V * (z1 - z0) / 2 * (1 - .03 * U ** 2)
    edge = (1 - np.abs(U) ** 7) * (1 - np.abs(V) ** 7); f = np.clip(edge, 0, 1) ** .3
    w = sum(rng.uniform(.3, 1) * np.sin(q * ph + rng.uniform(0, 6.28)) for q in (9, 14, 21, 29, 38)) / 2.2; top = t * .56 * f * (1 + .10 * w * smooth(k, .55, .95))
    for i in range(2):      # large soft unevenness
        a, b = rng.uniform(1.5, 3.2, 2); top *= 1 + .06 * np.sin(a * U * 2 + b * V * 2 + rng.uniform(0, 6))
    bot = -t * .44 * f * (1 + .07 * w * smooth(k, .5, .95))
    if tuft:
        for a in (-.5, 0, .5):
            for b in (-.5, 0, .5):
                r = np.hypot((U - a) * hw, (V - b) * (z1 - z0) / 2); top -= .0135 * np.exp(-(r / .016) ** 1.3) * (1 - .2 * rng.random())
        for a in (-.5, 0, .5):      # folds that run from tuft to tuft
            d = np.abs(U - a - .02 * np.sin(5 * V + a * 9)) * hw; top -= .0048 * np.exp(-(d / .006) ** 1.2) * smooth(1 - np.abs(V), .06, .3)
            d = np.abs(V - a - .025 * np.sin(4 * U + a * 7)) * (z1 - z0) / 2; top -= .0036 * np.exp(-(d / .006) ** 1.2) * smooth(1 - np.abs(U), .06, .3)
    N = n * n; i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij"); a = (i * n + j).ravel(); q = np.c_[a, a + n, a + n + 1, a + 1]
    sag = lambda Z: -.012 * smooth(Z, p["front_z"] - .02, p["front_z"] + .09)      # the front hangs over the edge of the seat a little
    A, B = np.stack([X, y + t * .44 + top + sag(Z), Z], -1).reshape(-1, 3), np.stack([X, y + t * .44 + bot + sag(Z), Z], -1).reshape(-1, 3)
    b = np.r_[np.arange(n - 1), np.arange(n - 1) * n + n - 1, (n - 1) * n + np.arange(n - 1, 0, -1), np.arange(n - 1, 0, -1) * n]; O = np.arange(N) + N; O[b] = b      # both faces share the seam
    F = np.r_[q, O[q[:, ::-1]]]; F = np.r_[F[:, [0, 1, 2]], F[:, [0, 2, 3]]]; V3, F = outward(np.r_[A, B], F)
    s = A[b]; c = A.mean(0); tan = np.roll(s, -1, 0) - np.roll(s, 1, 0); tan /= np.linalg.norm(tan, axis=1, keepdims=True); o = np.cross(tan, [0, 1., 0]); o *= np.sign(((s - c) * o).sum(1))[:, None]
    th = np.linspace(0, 2 * np.pi, 7)[:-1]; R = np.stack([s + .0035 * np.cos(q) * o + .0035 * np.sin(q) * np.array([0, 1., 0]) for q in th], 1); m, k2 = R.shape[:2]      # piping along the seam
    i, j = np.meshgrid(np.arange(m), np.arange(k2), indexing="ij"); G = np.stack([i * k2 + j, i * k2 + (j + 1) % k2, (i + 1) % m * k2 + (j + 1) % k2, (i + 1) % m * k2 + j], -1).reshape(-1, 4)
    return [(V3, F), outward(R.reshape(-1, 3), np.r_[G[:, [0, 1, 2]], G[:, [0, 2, 3]]])]


def ribbon(path, w=.011, th=.0016, up=(0, 1, 0), n=40):
    X = spline(path, n); t = np.gradient(X, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); a = np.cross(t, up); a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-6); b = np.cross(a, t)
    s = rounded([(-w / 2, -th / 2), (w / 2, -th / 2), (w / 2, th / 2), (-w / 2, th / 2)], .0006, 1); return loft(X[:, None] + s[None, :, :1] * b[:, None] + s[None, :, 1:] * a[:, None])


def ties(p, side):
    """The tape that holds the pad: once around the front post, with a loose bow on the outside."""
    x0, x1, z0, z1, y = p["front_x"] - p["arm_w"] - .006, p["front_x"] + .004, p["front_z"] - .064, p["front_z"] + .005, p["seat_h"] + .022
    L = [ribbon([(x0, y, z0), (x0 + .02, y, z0 - .004), (x1 - .008, y - .001, z0 - .002), (x1 + .001, y - .002, z0 + .02), (x1 + .001, y - .003, z1 - .015), (x1 - .008, y - .002, z1), (x0 + .02, y, z1 + .002), (x0, y, z1)], n=44)]
    k = np.array([x1 + .004, y - .003, z0 + .018])
    for d in ([(0, 0, 0), (.010, .006, .022), (.012, -.004, .042), (.004, -.012, .030), (0, -.002, .002)], [(0, 0, 0), (.010, .004, -.018), (.012, -.008, -.032), (.004, -.012, -.02), (0, -.002, 0)],
              [(0, 0, 0), (.008, -.012, .012), (.007, -.030, .020), (.004, -.052, .026)], [(0, 0, 0), (.009, -.014, -.006), (.007, -.034, -.013), (.005, -.047, -.012)]): L.append(ribbon(k + np.array(d), .009, n=22))
    u = np.linspace(0, np.pi, 7)[1:-1]; a = np.linspace(0, 2 * np.pi, 9)[:-1]; L.append(loft(np.stack([k + np.c_[.006 * np.sin(q) * np.cos(a), .006 * np.sin(q) * np.sin(a), np.full(8, .008 * np.cos(q))] for q in u])))
    out = []
    for V, F in L: V = V.copy(); V[:, 0] *= side; out.append(outward(V, F))
    return out


def keypoints(p):
    """Named points for clicks in photos. "right" is the side of the sitter's right hand (-x). back_top = front edge, rim_top = rear edge."""
    w, K = p["back_w"] / 2, {}
    for n, s in (("right", -1), ("left", 1)):
        K |= {f"back_top_{n}": (s * w, p["h"], p["top_z"]), f"rim_top_{n}": (s * w, p["h"] - .009, p["top_z"] - .023), f"arm_front_{n}": (s * (p["front_x"] - .004), p["arm_h"] - .002, p["front_z"] - .006),
              f"foot_back_{n}": (s * p["rear_x"], 0, p["rear_z"]), f"foot_front_{n}": (s * (p["front_x"] + .011), 0, p["front_z"] + .006)}
    return K


def build(plastic=PLASTIC, fabric=FABRIC, **kw):
    """-> (body, pads): two Mesh objects in the same frame, so that the pads can be taken off."""
    p = {**P0, **kw}; b, c = Mesh(), Mesh(); H, A = p["seat_h"], p["arm_h"]; fx, fz, rx, rz = p["front_x"], p["front_z"], p["rear_x"], p["rear_z"]
    b.add(*back_plate(p), "plastic", plastic); b.add(*seat(p), "plastic", plastic)
    for V, F in rim(p): b.add(V, F, "plastic", plastic)
    for s in (-1, 1):
        b.add(*band(p, s), "plastic", plastic)
        b.add(*leg([(A - .021, fx - .002, fz, .055, .050), (H + .06, fx, fz, .056, .057), (H - .01, fx + .001, fz + .001, .062, .070), (H - .07, fx + .003, fz + .002, .055, .062), (.16, fx + .007, fz + .004, .043, .048), (0, fx + .011, fz + .006, .034, .038)], s, 1), "plastic", plastic)
        zr = p["hip_z"] - .012; xr = back_edge(p, .38)[0] + .002
        b.add(*leg([(H + .02, xr, zr, .055, .050), (H - .03, xr + .001, zr - .003, .078, .074), (H - .09, xr + .005, zr - .010, .068, .066), (.16, (xr + rx) / 2 + .006, (zr + rz) / 2 - .012, .052, .052), (0, rx, rz, .042, .042)], s, -1), "plastic", plastic)
    y = H + .001
    for i in range(p["pads"]):
        top = i == p["pads"] - 1
        for V, F in pad(p, y, 3 + i, p["pad_front"] - (0 if top else .012), tuft=True): c.add(V, F, "cushion", fabric)
        y += p["pad_t"] * .93
    for s in (-1, 1):
        for V, F in ties(p, s): c.add(V, F, "cushion", fabric)
    return b, c
