"""A calm adult face, sculpted with formulas (sdf.py): what tells you whether a light works is the shadow of a brow, a nose and a cheekbone.

Frame: metres for a person of 1.75 m, x = the person's left is -x (as seen from the front the face looks along -y), z up, z = 0 at the underside of the chin, the crown is at .231.
Measures are those of an average adult: head 23 cm high, 15 cm wide, 19.5 cm deep, eyes half way up, 63 mm apart. Nobody was copied."""
import math
import numpy as np
if not __package__: __package__ = "roomtwin.blend"; import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))      # run as a script
from .sdf import ball, both, box, curve, cut, noise, smax, smin, tube

EYE = np.array((.0315, -.0690, .1125), np.float32); R_EYE = .0120
PIVOT = (0, .012, .035)      # the head turns about the top of the spine
LIP_UP = [(0, -.0950, .0526), (.0045, -.0954, .0535), (.0130, -.0928, .0526), (.0215, -.0864, .0522), (.0285, -.0788, .0526)]
LIP_LOW = [(0, -.0942, .0440), (.0090, -.0930, .0442), (.0185, -.0874, .0470), (.0275, -.0796, .0514)]
MOUTH = [(0, -.0978, .0488), (.006, -.0970, .0490), (.0150, -.0922, .0490), (.0230, -.0852, .0502), (.0290, -.0780, .0521)]


def rot(ax=0, ay=0, az=0):
    c = [(math.cos(math.radians(a)), math.sin(math.radians(a))) for a in (ax, ay, az)]; (cx, sx), (cy, sy), (cz, sz) = c
    return np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])


def ear(X):
    R = rot(-8, 0, 28); at = lambda y, z, x=0.: np.array((.0725, .006, .108)) + R @ np.array((x, y, z)); d = ball(X, at(.006, .002, .004), (.0055, .0155, .0285), R)
    helix = curve([at(-.004, .006, .003), at(-.006, .020, .006), at(.004, .0300, .010), at(.016, .0245, .013), at(.0185, .010, .013), at(.0135, -.008, .010), at(.006, -.020, .007), at(.000, -.026, .005)], 5)
    d = smin(d, tube(X, helix, .0031), .004); d = cut(d, ball(X, at(.0025, .000, .0105), (.0068, .0088, .0125), R), .004); d = cut(d, tube(X, curve([at(.004, .021, .0115), at(.0115, .016, .013), at(.0130, .004, .013)], 4), .0016), .004)
    d = smin(d, ball(X, at(-.0060, -.003, .0060), (.0030, .0030, .0050), R), .004); return smin(d, ball(X, at(.0005, -.0245, .0055), (.0038, .0070, .0075), R), .006)


def skull(X):
    """Everything big: cranium, face, jaw, neck, without eyes, nose and mouth."""
    d = ball(X, (0, .010, .1430), (.0748, .0935, .0880)); d = smin(d, ball(X, (0, -.032, .1530), (.0600, .0600, .0560)), .030)
    d = smin(d, ball(X, (0, -.036, .0880), (.0590, .0510, .0560)), .030); d = smin(d, ball(X, (0, -.036, .0450), (.0460, .0480, .0430)), .030)      # middle and lower face
    d = smin(d, tube(X, [(.0490, .004, .050), (.0450, -.008, .0280), (.0290, -.046, .0140), (.0110, -.0705, .0105)], [.0080, .0085, .0090, .0095], .01), .026)      # jaw bone
    d = smin(d, ball(X, (.0425, -.020, .0480), (.0125, .0250, .0330), rot(0, 0, 12)), .030); d = smin(d, ball(X, (0, -.0775, .0135), (.0170, .0140, .0125)), .018)      # chewing muscle, chin
    d = smin(d, ball(X, (.0330, -.0600, .0720), (.0180, .0190, .0230)), .026)      # cheek
    d = smin(d, tube(X, [(.0640, -.010, .1000), (.0590, -.040, .0965), (.0480, -.0600, .0925), (.0360, -.0690, .0890)], [.0060, .0075, .0095, .0100], .01), .030)      # cheek bone
    d = smin(d, tube(X, [(0, -.0835, .1370), (.0200, -.0825, .1375), (.0400, -.0735, .1365), (.0560, -.0540, .1300)], [.0060, .0070, .0070, .0055], .01), .024)      # brow
    neck = tube(X, [(0, .018, .030), (0, .018, -.040), (0, .026, -.140)], [.0460, .0450, .0500], .03); neck = smin(neck, tube(X, [(.0480, .024, .070), (.0370, .004, .000), (.0190, -.0150, -.0750), (.0100, -.0080, -.1100), (.0080, .0100, -.1500)], [.0110, .0100, .0072, .006, .006], .02), .026)      # neck with the muscle from behind the ear to the breastbone
    neck = smin(neck, ball(X, (0, -.0215, -.0420), (.0100, .0110, .0180)), .020); return smin(d, neck, .028)


def face(X):
    X = both(X); d = skull(X)
    d = cut(d, ball(X, (.0330, -.0950, .1125), (.0185, .0155, .0105), rot(0, -4, 0)), .018); d = cut(d, ball(X, (.0155, -.0935, .1160), (.0060, .0060, .0080)), .014)      # eye sockets, deepest at the nose
    # nose: bridge, tip, wings, holes
    d = smin(d, tube(X, [(0, -.0800, .1230), (0, -.0895, .1060), (0, -.0990, .0900), (0, -.1040, .0835)], [.0066, .0068, .0076, .0084], .008), .014)
    d = smin(d, ball(X, (0, -.0900, .0840), (.0125, .0160, .0140)), .010); d = smin(d, ball(X, (.0115, -.0935, .0798), (.0060, .0100, .0072), rot(18, 0, 14)), .0050); d = smin(d, ball(X, (0, -.0990, .0748), (.0036, .0080, .0045)), .005)
    d = cut(d, ball(X, (.0064, -.0980, .0722), (.0030, .0066, .0042), rot(-20, 0, 18)), .0025)
    # mouth: lips rolled out of a soft barrel, a dip over the lip and one under it
    d = smin(d, ball(X, (0, -.0575, .0500), (.0370, .0345, .0260)), .024); d = smin(d, tube(X, curve(LIP_UP, 4), np.interp(np.linspace(0, 1, 17), [0, .3, .7, 1], [.0025, .0027, .0025, .0018])), .0045); d = smin(d, tube(X, curve(LIP_LOW, 4), np.interp(np.linspace(0, 1, 13), [0, .5, 1], [.0034, .0034, .0022])), .0050)
    d = cut(d, tube(X, curve(MOUTH, 4), np.interp(np.linspace(0, 1, 17), [0, .7, 1], [.0009, .0008, .0002])), .0026); d = cut(d, tube(X, [(0, -.1040, .0690), (0, -.1030, .0580)], [.0022, .0030]), .0055); d = cut(d, ball(X, (0, -.1030, .0315), (.0190, .0092, .0044)), .012)
    # eyes: the lids are a skin over the eyeball with an almond opening
    e = X - EYE; r = np.sqrt((e * e).sum(-1)); d = smin(d, r - .0141, .0045); u = e[:, 0] / .0148; w = np.clip(1 - np.abs(u) ** 2.1, 0, None)
    up = .0008 * u + .0037 * w ** .75; low = .0008 * u - .0044 * w ** .9; gap = np.maximum(e[:, 2] - up, low - e[:, 2]); gap = np.where(np.abs(u) < 1, gap, np.maximum(gap, (np.abs(u) - 1) * .0146)); d = smax(d, -np.maximum(gap, e[:, 1] + .001), .0010)
    d = np.maximum(d, .0121 - r); t = np.linspace(-1, 1, 11); lid = np.stack([t * .0150, -np.sqrt(np.maximum(.0143 ** 2 - (t * .0125) ** 2 - (.0072 * (1 - .75 * t * t)) ** 2, 1e-6)), .0008 * t + .0074 - .0060 * t * t], -1) + EYE; d = cut(d, tube(X, lid, .0004), .0030)      # crease over the upper lid
    return smin(d, ear(X), .0045)


def hairline(X):
    """How far (metres, about) a point of the head lies inside the hair: forehead, temples, in front of the ear, around it, nape."""
    a = np.degrees(np.arctan2(np.abs(X[:, 0]), -(X[:, 1] - .005))); z = np.interp(a, [0, 14, 30, 42, 52, 62, 70, 76, 84, 96, 108, 122, 140, 180], [.1880, .1885, .1900, .1830, .1680, .1560, .1360, .1080, .1240, .1330, .1080, .0560, .0420, .0380]); return X[:, 2] - z


def hair(X):
    """Short hair as a solid cap: close at the sides, longer and brushed forward and to one side on top. Strands on it (strands) take the edge off."""
    H = both(X); d = ball(H, (0, .010, .1430), (.0748, .0935, .0880)); d = smin(d, ball(H, (0, -.032, .1530), (.0600, .0600, .0560)), .030); d = smin(d, tube(H, [(.0480, .024, .070), (0, .045, .060)], [.0110, .030]), .03)
    top = np.clip((X[:, 2] - .160) / .050, 0, 1); front = np.clip((-X[:, 1] + .02) / .09, 0, 1); inside = hairline(X) + .0022 * noise(X, .005, 3); F = flow(X); u = X[:, 0] * F[:, 1] - X[:, 1] * F[:, 0]
    lock = noise(np.stack([u, X[:, 2], u * 0], -1), (.0070, .045, 1), 5) + .5 * noise(np.stack([u, X[:, 2], u * 0], -1), (.0030, .03, 1), 6)
    thick = .0030 + top * (.0105 + .0060 * front + .0030 * front * np.sin(X[:, 0] * 30 + .8)) + top * .0020 * lock; edge = np.clip(inside / .022, -1, 1); return d - np.where(edge > 0, thick * np.maximum(edge, 0) ** .7, 0) + np.where(edge < 0, -edge * .02, 0)


def flow(X):
    """The way the hair is combed at each point: down at the sides and the back, forward and to one side on top."""
    top = np.clip((X[:, 2] - .175) / .030, 0, 1)[:, None]; side = np.stack([np.sign(X[:, 0]) * .1, np.full(len(X), .25), np.full(len(X), -1.)], -1); over = np.stack([.75 + 0 * X[:, 0], np.full(len(X), -.75), np.full(len(X), .05)], -1); F = side * (1 - top) + over * top; return F / np.linalg.norm(F, axis=-1, keepdims=True)


def strands(V, F, n=14000, seed=2):
    """Hairs that stand on the cap (its points and triangles). -> points (n, 5, 3)"""
    g = np.random.default_rng(seed); A = V[F]; N = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]); area = np.linalg.norm(N, axis=1); N /= np.maximum(area, 1e-12)[:, None]; i = g.choice(len(F), n, p=area / area.sum()); a, b = np.sqrt(g.random((n, 1))), g.random((n, 1)); P = A[i, 0] * (1 - a) + (A[i, 1] * (1 - b) + A[i, 2] * b) * a; N = N[i]
    keep = hairline(P) > .001; P, N = P[keep], N[keep]; F = flow(P); F = F - N * (F * N).sum(-1, keepdims=True); F = F / np.maximum(np.linalg.norm(F, axis=-1, keepdims=True), 1e-6) + g.normal(0, .15, F.shape); top = np.clip((P[:, 2:] - .170) / .045, 0, 1); L = (.007 + .015 * top) * g.uniform(.6, 1.15, (len(P), 1)); lift = .20 + .20 * top
    return np.stack([P - N * .0015 + F * L * t + N * L * lift * t * (1 - .62 * t) for t in np.linspace(0, 1, 5)], 1)


def brows(f, n=190, seed=4):
    """Eyebrows, hair by hair, on the skin f. -> points (n, 4, 3)"""
    g = np.random.default_rng(seed); t = g.random(n); x = np.interp(t, [0, .5, 1], [.0135, .034, .0545]); z = np.interp(t, [0, .3, .65, 1], [.1310, .1345, .1362, .1295]) + g.normal(0, 1, n) * np.interp(t, [0, .5, 1], [.0022, .0017, .0007]); P = np.stack([x, np.full(n, -.115), z], -1).astype(np.float32)
    for _ in range(14): P[:, 1] += f(P) * .8
    a = np.interp(t, [0, .25, .7, 1], [70, 35, 5, -25]) + g.normal(0, 9, n); D = np.stack([np.cos(np.radians(a)), np.interp(t, [0, 1], [-.05, .55]), np.sin(np.radians(a))], -1); L = np.interp(t, [0, .5, 1], [.0060, .0075, .0050])[:, None]; out = np.stack([P + D * L * k + np.array((0, -.0012, 0)) * np.sin(math.pi * min(k + .2, 1)) for k in np.linspace(0, 1, 4)], 1); return np.concatenate([out, out * (-1, 1, 1)])


def tint(X):
    """Colour of the skin against its base, as factors for red, green, blue: lips, warm nose, cheeks and ears, darker lids."""
    H = both(X); g = lambda at, s: np.exp(-.5 * (((H - np.asarray(at, np.float32)) / np.asarray(s, np.float32)) ** 2).sum(-1))
    lip = np.minimum(tube(H, curve(LIP_UP, 4), np.interp(np.linspace(0, 1, 17), [0, .7, 1], [.0050, .0046, .0028])), tube(H, curve(LIP_LOW, 4), np.interp(np.linspace(0, 1, 13), [0, .5, 1], [.0064, .0058, .0032]))); lip = 1 / (1 + np.exp(np.clip(lip / .0005, -30, 30)))
    warm = .55 * g((0, -.106, .083), (.012, .012, .010)) + .45 * g((.042, -.070, .080), (.016, .02, .014)) + .6 * g((.078, .012, .108), (.012, .02, .03)) + .3 * g((0, -.09, .016), (.014, .014, .01)); dark = .75 * g((.0315, -.080, .1195), (.015, .012, .0045)) + .5 * g((.030, -.080, .1025), (.012, .01, .004)) + .28 * g((0, -.08, .02), (.05, .05, .022))
    c = np.ones((len(X), 3), np.float32) * (1 + .05 * noise(X, .012, 11) + .03 * noise(X, .004, 12))[:, None]; c *= 1 - warm[:, None] * np.array((-.03, .10, .13)); c *= 1 - dark[:, None] * np.array((.16, .20, .20)); return c * (1 - lip[:, None] * np.array((.10, .36, .32)))
def lashes(n=26, seed=8):
    """Upper eyelashes: from a little in front they are one dark line, which is what makes an eye read as an eye. -> points (2 n, 4, 3)"""
    g = np.random.default_rng(seed); u = np.linspace(-.93, .95, n); w = np.clip(1 - np.abs(u) ** 2.1, 0, None); r = .0142; x = u * .0148; z = .0008 * u + .0037 * w ** .75 + .0002; P = np.stack([x, -np.sqrt(np.maximum(r * r - x * x - z * z, 1e-7)), z], -1); D = np.stack([u * .55 + .12, -1 + .25 * np.abs(u), .35 + 0 * u], -1) + g.normal(0, .10, (n, 3))
    L = (.0040 + .0016 * u)[:, None] * g.uniform(.8, 1.1, (n, 1)); out = np.stack([P + D * L * t + np.array((0, 0, .0035)) * t * t for t in np.linspace(0, 1, 4)], 1) + EYE; return np.concatenate([out, out * (-1, 1, 1)])


# ------------------------------------------------------------------------------------------------ the finished head

FILE = __file__.replace("head.py", "head.npz")      # sculpting takes half a minute, so the result is kept: Blender -b --factory-startup --python roomtwin/blend/head.py


def sculpt(path=FILE):
    """Work the formulas out finely, thin the mesh where it is flat, save. Runs inside Blender."""
    import bpy
    from .sdf import mesh
    out = {}
    for name, f, lo, hi, h, keep in (("face", face, (-.1, -.13, -.13), (.1, .12, .25), .0012, .20), ("cap", hair, (-.11, -.13, .02), (.11, .13, .27), .0020, .35)):
        V, Q = mesh(f, lo, hi, h); me = bpy.data.meshes.new(name); me.from_pydata(V.tolist(), [], Q.tolist()); o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); m = o.modifiers.new("d", "DECIMATE"); m.ratio = keep; m.use_collapse_triangulate = True
        d = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); V = np.empty(len(d.vertices) * 3, np.float32); d.vertices.foreach_get("co", V); F = np.empty(len(d.polygons) * 3, np.int32); d.polygons.foreach_get("vertices", F); out[name + "_v"] = np.round(V.reshape(-1, 3) / 8e-6).astype(np.int16); out[name + "_f"] = F.reshape(-1, 3).astype(np.uint16 if len(V) // 3 < 65536 else np.int32); print(name, len(V) // 3, "points", len(F) // 3, "triangles")
    np.savez_compressed(path, **out)


def load(path=FILE):
    """-> {"face": (points, triangles), "cap": (...)} in metres."""
    D = np.load(path); return {n: (D[n + "_v"].astype(np.float32) * 8e-6, D[n + "_f"].astype(np.int32)) for n in ("face", "cap")}


if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from roomtwin.blend import head; head.sculpt()
