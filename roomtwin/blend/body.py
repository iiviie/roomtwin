"""The figure below the chin: T-shirt, trousers, arms with hands, shoes, sculpted with formulas (sdf.py) around the joints of a pose. A few seconds per pose; the result is kept as a mesh.

Everything here is in the figure's own frame: metres, the front looks along -y, z up, the floor is z = 0. Joints come from subject.pose_points."""
import math
import numpy as np
from .sdf import ball, box, curve, cut, mesh, noise, smax, smin, tube

A = lambda *p: np.array(p, np.float32)
unit = lambda v: np.asarray(v, np.float32) / max(1e-9, float(np.linalg.norm(v)))


def frame(d, up):
    """Rotation whose z axis is d and whose y axis leans towards up."""
    z = unit(d); y = unit(np.asarray(up) - z * float(np.dot(up, z))); return np.stack([np.cross(y, z), y, z], 1)


def ridge(X, size, seed, sharp=2.0):
    """Cloth: wide soft valleys with narrow ridges between them, 0 .. 1."""
    return np.clip(1 - np.abs(noise(X, size, seed)) * 1.6, 0, 1) ** sharp


def torso(X, J, k, sit):
    """The upper body without clothes."""
    c = J["chest"]
    d = ball(X, c + A(0, .012, -.030) * k, np.array((.148, .104, .175)) * k); d = smin(d, ball(X, J["waist"] + A(0, .008, -.02) * k, np.array((.136, .092, .150)) * k), .06 * k)
    d = smin(d, ball(X, J["hips"] + A(0, .014, .045 if sit else .010) * k, np.array((.164 if sit else .172, .118 if sit else .114, .125 if sit else .300)) * k), .06 * k); d = smin(d, ball(X, J["neck"] + A(0, .004, -.088) * k, np.array((.085, .058, .042)) * k), .035 * k); nb = J["neck"] + A(0, .018, -.070) * k
    d = smin(d, ball(X, c + A(0, -.046, .036) * k, np.array((.128, .050, .088)) * k), .07 * k)      # one flat chest: two muscles showed through the shirt as bulges
    for s, n in ((-1, "l"), (1, "r")):
        sh = J["shoulder_" + n]; d = smin(d, tube(X, [nb, sh + A(-s * .040, .004, -.006) * k, sh + A(-s * .004, 0, -.022) * k], np.array((.050, .043, .044)) * k), .05 * k)      # shoulder girdle
        d = smin(d, tube(X, [J["neck"] + A(s * .016, .018, .000) * k, nb + A(s * .055, .006, .022) * k, sh + A(-s * .03, .006, .004) * k], np.array((.034, .031, .024)) * k), .045 * k)      # trapezius: the slope from neck to shoulder
    return d


def shirt(J, k, sit):
    side = [(s, n, J["shoulder_" + n], J["elbow_" + n]) for s, n in ((-1, "l"), (1, "r"))]; hem = J["hips"][2] + (.010 if sit else -.085) * k

    def f(X):
        z = (J["chest"][2] - X[:, 2]) / k; loose = (.007 + (.014 if sit else .009) * np.clip((z + .02) / .22, 0, 1)) * k; d = torso(X, J, k, sit) - loose
        pull = np.zeros(len(X), np.float32)
        for s, n, a, e in side:      # sleeves: a wide open tube down to two thirds of the upper arm
            ax = unit(e - a); L = float(np.linalg.norm(e - a)); t = (X - a) @ ax; a = a + A(-s * .004, 0, -.014) * k; w = tube(X, [a, a + ax * L * .72], np.array((.0465, .0625)) * k); w = smax(w, t - L * .60, .004 * k); R = frame(ax, (0, -1, 0)); q = (X - a) @ R
            w = w - .0030 * k * ridge(np.stack([q[:, 0], q[:, 1], q[:, 2] + .6 * q[:, 1]], -1), A(.075, .075, .028) * k, 21 + s) * np.clip(t / (.10 * k), 0, 1); d = smin(d, w, .030 * k)
            hole = tube(X, [a + ax * L * .50, a + ax * L * .9], np.array((.043, .0525)) * k); d = cut(d, hole, .003 * k)
            p = a + A(-s * .035, -.055, -.095) * k; v = X - p; r = np.sqrt((v * v).sum(-1)) / k; ang = np.arctan2(v[:, 2], -s * v[:, 0]) * .10 * k; pull += .0013 * k * np.exp(-((r - .07) / .065) ** 2) * ridge(np.stack([ang, r * .06 * k, v[:, 1] * .3], -1), A(.021, .05, .05) * k, 5 + s)      # creases that run out from the armpit
        low = np.exp(-((X[:, 2] - J["waist"][2] + (.055 if sit else .10) * k) / (.075 * k)) ** 2); squeeze = ridge(np.stack([X[:, 0] + .4 * X[:, 2], X[:, 1] * .6, X[:, 2] + .35 * np.abs(X[:, 0])], -1), A(.16, .16, .034 if sit else .060) * k, 9)
        soft = ridge(np.stack([X[:, 0] + .25 * X[:, 2], X[:, 1], X[:, 2] * .45], -1), A(.075, .075, .11) * k, 14, 1.5); d = d - pull - (.0060 if sit else .0035) * k * low * squeeze - .0032 * k * soft * np.clip((z + .06) / .15, 0, 1); d = smax(d, hem - X[:, 2] + .003 * k * noise(X, .07 * k, 4), .006 * k)
        c = J["neck"] + A(0, -.003, -.028) * k; R = frame((0, -.32, 1), (0, -1, 0)); q = (X - c) @ R; rr = np.sqrt((q[:, 0] / 1.03) ** 2 + (q[:, 1] / 1.0) ** 2); d = smax(d, np.where(q[:, 2] > -.022 * k, .0622 * k - rr, -1), .004 * k); d = smax(d, q[:, 2] - .010 * k, .004 * k)      # neck hole
        d = smin(d, np.maximum(np.abs(rr - .0648 * k) - .0032 * k, np.abs(q[:, 2] + .020 * k) - .020 * k), .016 * k)      # the stand of the collar
        return d
    lo = np.min([J["shoulder_l"], J["elbow_l"], J["elbow_r"], J["hips"], J["chest"]], 0) - .22 * k; hi = np.max([J["shoulder_r"], J["elbow_l"], J["elbow_r"], J["hips"], J["neck"]], 0) + .20 * k; lo[2] = hem - .02; return f, lo, hi


def loop(c, R, r, thick, n=72, m=10):
    """A round seam: a ring of radii r = (x, y) and thickness `thick` around c in the plane of R's first two axes. -> points, quads"""
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, n, endpoint=False), np.linspace(0, 2 * np.pi, m, endpoint=False), indexing="ij"); w = thick * np.cos(b); q = np.stack([(r[0] + w) * np.cos(a), (r[1] + w) * np.sin(a), thick * 1.5 * np.sin(b)], -1).reshape(-1, 3)
    i, j = (v.ravel() for v in np.meshgrid(np.arange(n), np.arange(m), indexing="ij")); at = lambda i, j: (i % n) * m + j % m; return (c + q @ np.asarray(R).T).astype(np.float32), np.stack([at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)], 1)


def seams(J, k):
    """Collar and the hems of the sleeves: too fine for the grid the shirt is worked out on."""
    out = [loop(J["neck"] + A(0, -.003, -.028) * k + frame((0, -.32, 1), (0, -1, 0)) @ A(0, 0, -.001) * k, frame((0, -.32, 1), (0, -1, 0)), (.0668 * k, .0650 * k), .0046 * k)]
    for s, n in ((-1, "l"), (1, "r")): a, e = J["shoulder_" + n], J["elbow_" + n]; ax = unit(e - a); L = float(np.linalg.norm(e - a)); out.append(loop(a + A(-s * .004, 0, -.014) * k + ax * (L * .60 - .0035 * k), frame(ax, (0, -1, 0)), (.0572 * k,) * 2, .0042 * k))
    return out


def trousers(J, k, sit):
    legs = [(s, n, J["hip_" + n], J["knee_" + n], J["ankle_" + n]) for s, n in ((-1, "l"), (1, "r"))]

    def f(X):
        d = ball(X, J["hips"] + A(0, .014, .035) * k, np.array((.150, .112 if sit else .100, .110)) * k); fold = np.zeros(len(X), np.float32)
        for s, n, h, q, a in legs:
            d = smin(d, tube(X, [h, h * .5 + q * .5 + A(0, -.004, 0) * k, q], np.array((.088 if sit else .078, .080 if sit else .076, .064)) * k, .02), .045 * k); d = smin(d, tube(X, [q, q * .62 + a * .38 + A(0, .012, 0) * k, a + A(0, .004, .010) * k], np.array((.063, .064, .060)) * k, .02), .030 * k)
            r = np.sqrt(((X - q - A(0, .03, -.01) * k) ** 2).sum(-1)) / k; fold += .0070 * k * np.exp(-(r / .11) ** 2) * ridge(np.stack([X[:, 0] * .5, X[:, 1] + X[:, 2], X[:, 1] - X[:, 2]], -1), A(.09, .035, .06) * k, 31)
            r = np.sqrt(((X - h - A(0, -.08, .03) * k) ** 2).sum(-1)) / k; fold += (.0090 if sit else .003) * k * np.exp(-(r / .11) ** 2) * ridge(X @ frame((s * .5, .4, 1), (0, 1, 0)), A(.10, .10, .030) * k, 33)
            r = np.abs(X[:, 2] - a[2] - .03 * k) / k; fold += .0055 * k * np.exp(-(r / .06) ** 2) * np.exp(-(((X[:, :2] - a[:2]) ** 2).sum(-1)) / (.09 * k) ** 2) * ridge(X, A(.10, .10, .026) * k, 35)
        d = d - fold - .0035 * k * ridge(X, A(.09, .09, .16) * k, 37, 1.5); d = np.maximum(d, X[:, 2] - J["hips"][2] - .055 * k); return np.maximum(d, min(l[4][2] for l in legs) - .012 * k - X[:, 2])      # ends under the shirt
    P = np.array([p for l in legs for p in l[2:]] + [J["hips"]]); return f, P.min(0) - .19 * k, P.max(0) + .19 * k


def hand_joints(h, d, palm, s, k, open_):
    """Finger lines from the wrist: d = direction of the fingers, palm = where the palm faces, s = -1 left, 1 right. -> palm frame, [(points, radii)], tips with nails"""
    d = unit(d); palm = unit(np.asarray(palm) - d * float(np.dot(palm, d))); side = np.cross(d, palm); th = 1 if side[0] * s < 0 else -1; at = lambda x, y, z: h + (side * x + palm * y + d * z) * k; F = []
    for i, (L, r) in enumerate(((.074, .0086), (.082, .0088), (.076, .0084), (.060, .0074))):
        bend = (.10, .20, .16) if open_ else (.16 + .05 * i, .30 + .05 * i, .24); a = 0; p = A(th * (.0285 - .0190 * i), .0, .086 - .005 * abs(i - 1.2)); fan = th * (.020 - .012 * i) * (1.9 if open_ else 1.0); P = [p - A(0, .001, .030), p]
        for q, b in zip((.44, .31, .25), bend): a += b; p = p + A(fan * q, math.sin(a) * L * q, math.cos(a) * L * q); P.append(p)
        F.append(([at(*q) for q in P], np.array((r * 1.05, r * 1.10, r * 1.03, r * .97, r * .84)) * k))
    F.append(([at(th * .022, .004, .012), at(th * .040, .010, .038), at(th * (.055 if open_ else .049), .017, .066), at(th * (.061 if open_ else .048), .024, .089)], np.array((.0160, .0135, .0108, .0092)) * k)); return np.stack([side, palm, d], 1), F, th


def arm(J, n, s, k, hand):
    """Upper arm (from under the sleeve), forearm and hand of one side in one skin. hand = (direction, palm, open)."""
    a, e, h = (J[q + n] for q in ("shoulder_", "elbow_", "hand_")); d = unit(h - e); R, F, th = hand_joints(h, *hand[:2], s, k, hand[2]); at = lambda x, y, z: h + R @ (A(x, y, z) * k); inner = unit(np.cross(d, R[:, 0])) if abs(float(np.dot(d, R[:, 0]))) < .9 else R[:, 1]

    def f(X):
        g = tube(X, [a * .45 + e * .55, a * .2 + e * .8, e], np.array((.044, .041, .036)) * k, .01); g = smin(g, tube(X, [e, e * .78 + h * .22 - inner * .004 * k, e * .45 + h * .55, h - d * .012 * k], np.array((.0365, .0430, .0345, .0255)) * k, .01), .02 * k)
        g = smin(g, ball(X, e * .72 + h * .28 + inner * .010 * k, np.array((.030, .036, .070)) * k, frame(d, inner)), .02 * k); g = smin(g, box(X, h - d * .004 * k, np.array((.0275, .0185, .030)) * k, .017 * k, R), .016 * k)      # forearm muscle, flat wrist
        p = box(X, at(0, .000, .048), np.array((.0405, .0135, .046)) * k, .0130 * k, R); p = smin(p, ball(X, at(th * .024, .008, .034), np.array((.0180, .0140, .0330)) * k, R), .010 * k); p = smin(p, ball(X, at(-th * .026, .006, .034), np.array((.0130, .0125, .0330)) * k, R), .010 * k)
        for P, r in F[:4]: p = smin(p, tube(X, P, r, .002), .0055 * k)
        return smin(g, smin(p, tube(X, F[4][0], F[4][1], .003), .0105 * k), .014 * k)
    P = np.array([a * .45 + e * .55, e, h] + [q for L, _ in F for q in L]); return f, P.min(0) - .06 * k, P.max(0) + .06 * k, [(L[-1], L[-1] - L[-2], r[-1], R[:, 1]) for L, r in F]


def shoe(J, n, s, k):
    a = J["ankle_" + n]; c, z = math.cos(math.radians(s * 7)), math.sin(math.radians(s * 7)); R = np.array([[c, -z, 0], [z, c, 0], [0, 0, 1]]); at = lambda x, y, h: A(a[0], a[1], a[2] - .08 * k) + R @ (A(x, y, h) * k)

    def f(X):
        d = ball(X, at(0, .010, .052), np.array((.042, .058, .046)) * k, R); d = smin(d, ball(X, at(0, -.055, .034), np.array((.046, .122, .034)) * k, R), .03 * k); d = smin(d, tube(X, [at(0, .006, .060), at(0, .008, .098)], np.array((.047, .043)) * k), .02 * k)
        d = d - .0022 * k * ridge(X @ R, A(.2, .016, .2) * k, 3) * np.exp(-(((X - at(0, -.035, .075)) ** 2).sum(-1)) / (.045 * k) ** 2); return np.maximum(d, at(0, 0, .020)[2] - X[:, 2])

    def sole(X): q = (X - at(0, -.050, .012)) @ R; w = (.044 - .010 * np.clip(q[:, 1] / (.13 * k), 0, 1)) * k; e = np.sqrt(np.maximum(np.abs(q[:, 1]) - .085 * k, 0) ** 2 + q[:, 0] ** 2) - w; return smax(e, np.abs(q[:, 2]) - .012 * k, .004 * k)
    lo, hi = at(0, -.05, 0) - A(.12, .22, .02) * k, at(0, -.05, 0) + A(.12, .22, .16) * k; return (f, lo, hi), (sole, lo, hi)
