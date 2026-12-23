"""More small things for desks and shelves, the ones that make a used table look used: cables with their plugs, a ribbon on a hook, crumpled paper, a wire-bound notebook,
flowers, bottles with a printed label nobody can read. Same call as in things.py: p(m, w, h, d, c, c2, R) builds into the Mesh m, standing on z = 0, front = -y;
c = main material, c2 = second one, R = seeded random numbers with R.label (colour of the paper label or None), R.ink and R.band (colours printed on it), R.opt (all other options of the object)."""
import math
from mathutils import Matrix, Vector
from .mesh import Mesh, curve, fbm, rounded_rect, rx, ry, rz

CLEAR = {"kind": "glass", "tint": "#eef4f1"}; CHROME = {"kind": "metal", "color": "#c9cacc", "rough": .22}; INK = "#33343a"
P = lambda c, r=.35: {"kind": "plastic", "color": c, "rough": r}


def label(m, r, z0, z1, R, turn=0.0, span=150):
    """Paper label round the front of a bottle of radius r (a number or a function of the height)."""
    if not R.label: return
    a0, h = math.radians(span) / 2, z1 - z0; rr = r if callable(r) else (lambda z: r); w = 2 * a0 * rr((z0 + z1) / 2)

    def fn(s, t): a = math.radians(-90 + turn) + (2 * s - 1) * a0; z = z0 + h * t; q = rr(z) * 1.004 + .0002; return (q * math.cos(a), q * math.sin(a), z)
    g = Mesh("_"); g.grid(fn, 24, 6, {"kind": "label", "color": R.label, "ink": R.ink or INK, "band": R.band, "w": round(w, 4), "h": round(h, 4), "seed": R.seed}, size_uv=(w, h)); m.join(g, Matrix())


def face(m, w, h, T, R, color=None):
    """Printed flat side: centred on x, standing on z = 0, facing the front, then moved by T."""
    g = Mesh("_"); g.grid(lambda s, t: ((s - .5) * w, 0, t * h), 1, 1, {"kind": "label", "color": color or R.label or "#eeeae2", "ink": R.ink or INK, "band": R.band, "w": round(w, 4), "h": round(h, 4), "seed": R.seed}, size_uv=(w, h)); m.join(g, T)


def _soda(m, w, h, d, c, c2, R):
    """Half-litre to two-litre plastic bottle: petal foot, waist, narrow neck, screw cap; `fill` 0..1 of the drink that is left."""
    r = min(w, d) / 2; prof = [(r * .55, .004), (r * .86, .002), (r * .98, h * .05), (r, h * .12), (r * .93, h * .20), (r * .90, h * .27), (r * .97, h * .34), (r * .97, h * .56), (r * .99, h * .60), (r * .86, h * .70), (r * .55, h * .82), (r * .34, h * .89), (r * .33, h * .93)]
    R3 = lambda z: next((a[0] + (b[0] - a[0]) * (z - a[1]) / max(1e-6, b[1] - a[1]) for a, b in zip(prof, prof[1:]) if a[1] <= z <= b[1]), r * .97)
    m.lathe([(0, .010), *prof], mat=c if c.get("kind") == "glass" else CLEAR, seg=48); m.lathe([(0, h * .925), (r * .40, h * .925), (r * .40, h * .995), (r * .37, h), (0, h)], mat=c2, seg=28); m.lathe([(r * .33, h * .895), (r * .43, h * .90), (r * .43, h * .912), (r * .33, h * .917)], mat=c2, seg=28)
    f = R.opt.get("fill", 0)
    if f: k = [(q * .96, z) for q, z in prof if z < h * .85 * f]; zt = h * .85 * f; m.lathe([(0, .012), *k, (R3(zt) * .96, zt), (0, zt)], mat={"kind": "glass", "tint": R.opt.get("drink", "#3a1a10")}, seg=40)
    if R.label: m.lathe([(r * .985, h * .345), (r * .985, h * .565)], mat={"kind": "plastic", "color": R.label, "rough": .3}, seg=48); label(m, r * .985, h * .36, h * .55, R, span=170)


def _can(m, w, h, d, c, c2, R):
    """Drinks can: rolled rims, sunk lid with its tab, printed body."""
    r = min(w, d) / 2; m.lathe([(0, .004), (r * .72, .003), (r * .78, 0), (r * .84, .003), (r * .985, h * .055), (r, h * .075), (r, h * .90), (r * .97, h * .925)], mat=c, seg=44); m.lathe([(r * .97, h * .925), (r * .86, h * .975), (r * .875, h * .99), (r * .86, h), (r * .82, h * .995), (r * .80, h * .955), (0, h * .955)], mat=c2, seg=44)
    m.box((r * .30, r * .62, .0012), (0, -r * .12, h * .957), c2, bevel=.0004); label(m, r, h * .16, h * .80, R, span=130)


def _dropper(m, w, h, d, c, c2, R):
    """Small glass bottle with a dropper cap."""
    r = min(w, d) / 2; m.lathe([(0, 0), (r * .92, 0), (r, r * .1), (r, h * .46), (r * .9, h * .52), (r * .42, h * .57), (r * .40, h * .62), (0, h * .62)], mat=c, seg=36); m.lathe([(r * .5, h * .60), (r * .52, h * .61), (r * .52, h * .76), (r * .46, h * .78), (r * .30, h * .79), (r * .31, h * .90), (r * .26, h * .97), (r * .14, h), (0, h)], mat=c2, seg=28); label(m, r, h * .06, h * .43, R)


def _spray(m, w, h, d, c, c2, R):
    """Slim pump bottle with a spout to the front."""
    r = min(w, d) / 2; m.lathe([(0, 0), (r * .94, 0), (r, .002), (r, h * .60), (r * .85, h * .645), (r * .62, h * .66), (r * .62, h * .74), (0, h * .74)], mat=c, seg=36); m.lathe([(0, h * .72), (r * .42, h * .72), (r * .42, h * .84), (r * .58, h * .85), (r * .58, h * .955), (r * .5, h * .985), (0, h)], mat=c2, seg=28); m.tube([(0, -r * .3, h * .91), (0, -r * 1.38, h * .895)], r * .18, c2, seg=12); label(m, r, h * .08, h * .56, R)


def _flatbottle(m, w, h, d, c, c2, R):
    """Flat see-through bottle with a flip cap: hand gel, lotion."""
    m.loft(lambda i: rounded_rect(w * (1 - i), d * (1 - i * .6), d * .42 * (1 - i), 8), [(.10, 0), (0, h * .05), (0, h * .55), (.12, h * .68), (.42, h * .78), (.55, h * .80)], mat=c if c.get("kind") == "glass" else CLEAR); m.loft(lambda i: rounded_rect(w * .85 * (1 - i), d * .55 * (1 - i), d * .2, 6), [(.1, h * .03), (0, h * .08), (0, h * .42)], mat={"kind": "glass", "tint": R.opt.get("drink", "#dff3e6")})
    m.cyl(min(w, d) * .36, h * .21, (0, 0, h * .79), c2, seg=28)
    if R.label: face(m, w * .72, h * .42, Matrix.Translation((0, -d / 2 - .0004, h * .10)), R)


def _budsjar(m, w, h, d, c, c2, R):
    """See-through jar with a coloured lid and a handful of cotton buds."""
    r = min(w, d) / 2; m.lathe([(0, .001), (r * .9, 0), (r * .97, .004), (r * .97, h * .70), (r * .90, h * .76)], mat=CLEAR, seg=44); m.lathe([(0, h * .74), (r * .98, h * .74), (r, h * .76), (r, h * .95), (r * .95, h), (0, h)], mat=c2, seg=52)
    for k in range(34): a = k * 1.02; m.box((.0011, .0022, h * .15), (r * 1.002 * math.cos(a * 0 + 2 * math.pi * k / 34), r * 1.002 * math.sin(2 * math.pi * k / 34), h * .78), c2, bevel=.0004, segments=1, rot=rz(360 * k / 34))
    for k in range(R.opt.get("count", 22)):
        a, b, z = R.uniform(0, 6.28), R.uniform(.1, .85), .004 + h * .20 * R.random() ** 1.4; L = r * 1.35; u = Vector((math.cos(a), math.sin(a), R.uniform(-.05, .55))).normalized(); q = Vector((math.cos(a + 1.6), math.sin(a + 1.6), 0)) * r * .55 * R.uniform(-1, 1) + Vector((0, 0, z + .012)); A, B = q - u * L / 2, q + u * L / 2
        for p in (A, B): p.z = max(.005, p.z); k2 = math.hypot(p.x, p.y) / (r * .86); p.x, p.y = (p.x / k2, p.y / k2) if k2 > 1 else (p.x, p.y)
        m.tube([A, B], .0011, P("#f3f1ec"), seg=6); [m.blob((.0026, .0026, .0055), A.lerp(B, t), {"kind": "fabric", "color": "#f8f7f3"}, seg=8, rot=u.to_track_quat("Z", "Y").to_matrix()) for t in (.06, .94)]


def _pot(m, w, h, d, c, c2, R):
    """Ribbed plant pot; `soil` false leaves it empty."""
    r = min(w, d) / 2; n = R.opt.get("ribs", 14); prof = [(r * .78, 0), (r * .82, .002)]
    for k in range(n): z0, z1 = h * (.03 + .94 * k / n), h * (.03 + .94 * (k + 1) / n); q = r * (.83 + .17 * (k + .5) / n); prof += [(q - r * .025, z0), (q, z0 + (z1 - z0) * .25), (q, z0 + (z1 - z0) * .75), (q - r * .025, z1 - .0002)]
    m.lathe([(0, 0), *prof, (r * .97, h), (r * .92, h), (r * .88, h * .8), (0, h * .8)], mat=c, seg=52)
    if R.opt.get("soil", True): m.grid(lambda s, t: ((s * r * .885) * math.cos(6.2832 * t), (s * r * .885) * math.sin(6.2832 * t), h * .84 + .010 * fbm((s * 4 * math.cos(6.2832 * t), s * 4 * math.sin(6.2832 * t), 1.7)) - .006 * s), 10, 32, {"kind": "speckle", "color": "#2a2019", "spot": "#5a4636", "amount": .5, "scale": 160, "rough": .95})


def spiral(m, a, b, r, turns, wire, mat=CHROME):
    """Wire binding from a to b: rings round the edge of a notebook."""
    a, b = Vector(a), Vector(b); u = (b - a).normalized(); s = Vector((0, 0, 1)); v = u.cross(s); N = turns * 12; m.tube([a.lerp(b, i / N) + v * r * math.cos(2 * math.pi * i / 12) + s * r * math.sin(2 * math.pi * i / 12) for i in range(N + 1)], wire, mat, seg=5)


def _notebook(m, w, h, d, c, c2, R):
    """Wire-bound notebook lying flat, binding on its left; the pages are a little uneven. `art` {"a", "b", "c"} = colours of an abstract cover print, `bind` "left" | "back"."""
    n = max(2, min(7, int(h / .0022))); t = (h - .0016) / n; pp = {"kind": "paper", "color": "#efeadd"}; bind = R.opt.get("bind", "left"); W, D, rot = (w, d, None) if bind == "left" else (d, w, rz(-90)); q = Mesh("_")
    for k in range(n): q.box((W - .009, D - .005, t * .94), (.0045 + R.uniform(-.0008, .0008), R.uniform(-.0009, .0009), .0008 + k * t), pp, bevel=0)
    q.slab(W - .006, D, .0008, (.003, 0, 0), c2, r=.006, edge=.0002)
    q.slab(W - .006, D, .0008, (.003, 0, h - .0008), c, r=.006, edge=.0002)
    if R.opt.get("art"): g = Mesh("_"); g.grid(lambda s, u: (.004 + (s - .5) * (W - .016), (u - .5) * (D - .008), h + .0002), 1, 1, {"kind": "art", "w": W - .016, "h": D - .008, "rough": .3, **R.opt["art"]}, size_uv=(1, 1)); q.join(g, Matrix()); [setattr(l[q.uv], "uv", ((l.vert.co.x - .004), l.vert.co.y)) for f in q.bm.faces if f.material_index == len(q.mats) - 1 for l in f.loops]
    spiral(q, (-W / 2 + .005, -D / 2 + .012, h * .5), (-W / 2 + .005, D / 2 - .012, h * .5), h * .5 + .0022, int(D / .0085), .0006); m.join(q, rot.to_4x4() if rot else Matrix())


def _pen(m, w, h, d, c, c2, R):
    """One ballpoint pen lying down, tip to the front."""
    r = min(w, h) / 2; q = Mesh("_"); q.lathe([(0, 0), (.0006, .001), (r * .5, .010), (r * .92, .020), (r, .030), (r, d * .60), (r * 1.06, d * .61), (r * 1.06, d * .97), (r * .8, d), (0, d)], mat=c, seg=16); q.box((r * .5, r * .5, d * .24), (0, -r * 1.35, d * .70), c2, bevel=.0004); m.join(q, Matrix.Translation((0, -d / 2, r)) @ Matrix.Rotation(-math.pi / 2, 4, "X"))


def _planner(m, w, h, d, c, c2, R):
    """Thick bound diary: soft cover with rounded corners, page block, ribbon, elastic tab at the right."""
    m.slab(w, d, .0022, (0, 0, 0), c, r=.008, edge=.0006); m.slab(w, d, .0022, (0, 0, h - .0022), c, r=.008, edge=.0008); m.box((.003, d - .012, h - .001), (-w / 2 + .0015, 0, .0005), c, bevel=.001); z = .0022
    while z < h - .0026: t = min(R.uniform(.0025, .0050), h - .0022 - z); m.box((w - .010 + R.uniform(-.0006, .0006), d - .010, t * .96), (-.002, R.uniform(-.0005, .0005), z), {"kind": "paper", "color": "#ebe6da"}, bevel=0); z += t
    m.box((.004, .024, h + .001), (w / 2 + .001, -d * .12, 0), c2, bevel=.0008); m.box((.018, .024, .0012), (w / 2 - .007, -d * .12, h - .0002), c2, bevel=.0004)


def petal(m, T, L, W, bulge, mat, tip=.55):
    """One petal of a closed flower, standing on its foot."""
    g = Mesh("_"); g.grid(lambda s, t: ((s - .5) * W * math.sin(math.pi * (.10 + .84 * t) ** .85) * (1 if t < .97 else .4), -bulge * math.sin(math.pi * min(1, t * tip + .28)) + 1.5 * bulge * (2 * s - 1) ** 2 * math.sin(math.pi * (.15 + .7 * t)), L * t), 6, 9, mat, size_uv=(W, L)); m.join(g, T)


def _tulips(m, w, h, d, c, c2, R):
    """A bunch of closed tulips lying down, heads to the right; `count` flowers. w = length of the bunch."""
    n = R.opt.get("count", 6); L = w - .03; tie = Vector((-w * .12, 0, .012))
    for k in range(n):
        q = (k / max(1, n - 1) - .5); y1 = q * d * .74; z1 = .017 + .016 * (k % 2) * (h > .04); head = Vector((w / 2 - .055 + R.uniform(-.012, .008), y1, z1)); foot = Vector((-w / 2 + R.uniform(0, .03), -q * d * .35, .004 + .006 * R.random())); P1 = curve([foot, tie + Vector((0, q * .02, .003 * (k % 3))), Vector((w * .16, y1 * .62, z1 * .8 + .004)), head], 8); m.tube(P1, .0027, c2, seg=8)
        u = (head - P1[-3]).normalized(); T = Matrix.Translation(head) @ u.to_track_quat("Z", "Y").to_matrix().to_4x4() @ Matrix.Rotation(R.uniform(0, 6), 4, "Z"); r = .0125 * R.uniform(.92, 1.1)
        for ring, (nn, k2, lf) in enumerate(((3, .8, .046), (3, 1.0, .049))):
            for j in range(nn): petal(m, T @ Matrix.Rotation(2 * math.pi * (j + .5 * ring) / nn, 4, "Z") @ Matrix.Translation((0, -.001 * ring, 0)), lf, .030, r * k2, c)
    for k in range(max(3, n // 2)):      # long narrow leaves that lie along the stems
        q = (k / max(1, n // 2 - 1) - .5) * .9; a = tie + Vector((-w * R.uniform(.02, .16), q * .016, .006)); b = Vector((w * R.uniform(.16, .30), q * d * .62, .010 + .012 * R.random())); u = b - a; side = Vector((-u.y, u.x, 0)).normalized(); lift = R.uniform(.004, .010); wide = R.uniform(.010, .015)
        m.grid(lambda s, t, a=a, u=u, side=side, lift=lift, wide=wide: a + u * t + side * (s - .5) * wide * math.sin(math.pi * (.12 + .86 * t) ** .7) + Vector((0, 0, lift * math.sin(math.pi * t) + .005 * abs(2 * s - 1) * math.sin(math.pi * t))), 4, 12, {"kind": "leaf", "color": c2.get("color", "#4f7a35")}, size_uv=(.02, u.length))
    m.tube([tie + Vector((0, .016 * math.cos(a), .010 + .012 * math.sin(a))) for a in (2 * math.pi * k / 16 for k in range(16))], .0012, P("#dfe6da"), seg=6, closed=True)


def _card(m, w, h, d, c, c2, R):
    """Folded greeting card or folder standing open: two leaves meeting in an upright fold at the back. `open_deg` between them."""
    a = math.radians(R.opt.get("open_deg", 70)) / 2; L = min(w / 2 / max(.2, math.sin(a)), d / max(.2, math.cos(a)))
    for s in (-1, 1): g = Mesh("_"); g.grid(lambda u, t: (u * L, .006 * math.sin(math.pi * u) * s, t * h), 6, 2, c if s < 0 else c2, thickness=.0007, size_uv=(L, h)); m.join(g, Matrix.Translation((0, d / 2, 0)) @ Matrix.Rotation(-math.pi / 2 + s * a, 4, "Z"))


def ribbon(m, pts, wide, mat, flat=.9, seed=0.0, thick=.0009):
    """Flat strap along points: lies on its face where flat is near 1, stands on its edge in between."""
    C = curve(pts, 10); n = len(C)

    def fn(s, t):
        i = min(n - 2, int(t * (n - 1))); f = t * (n - 1) - i; u = (C[min(n - 1, i + 2)] - C[max(0, i - 1)]).normalized(); side = Vector((-u.y, u.x, 0)).normalized() if abs(u.z) < .95 else Vector((1, 0, 0)); a = (1 - flat) * 1.5 * math.sin(t * n * .35 + seed); p = C[i].lerp(C[i + 1], f); return p + (side * math.cos(a) + Vector((0, 0, 1)) * math.sin(a)) * (s - .5) * wide + Vector((0, 0, abs(math.sin(a)) * wide / 2))
    m.grid(fn, 2, n * 2, mat, thickness=thick, size_uv=(wide, sum((b - a).length for a, b in zip(C, C[1:]))))


def loops(R, w, d, h, n, turn=.62, inner=.45):
    """Points of a cord dropped in loose loops inside w x d x h."""
    out = []; ph = R.uniform(0, 6)
    for k in range(n): a = ph + k * turn; q = inner + (1 - inner) * R.random(); out.append(Vector((math.cos(a) * w / 2 * q + .06 * w * math.sin(k * .23), math.sin(a) * d / 2 * q, .0012 + h * (.15 + .85 * R.random()) * k / n)))
    return out


def plug(m, at, u, kind="usb", mat=None):
    """The end of a charging cable: sleeve and metal tongue, pointing along u."""
    T = Matrix.Translation(at) @ Vector(u).to_track_quat("Z", "Y").to_matrix().to_4x4(); q = Mesh("_"); q.slab(.0105, .0062, .021, (0, 0, 0), mat or P("#f0eeea"), r=.0028, edge=.0008); q.tube([(0, 0, -.012), (0, 0, .001)], .0023, mat or P("#f0eeea"), seg=10); q.slab(*((.0085, .0028, .0065) if kind == "usb" else (.012, .0045, .011)), (0, 0, .021), CHROME, r=.0012, edge=.0003); m.join(q, T)


def _bundle(m, w, h, d, c, c2, R):
    """A cable folded up and wrapped round its middle, both plugs sticking out."""
    r = R.opt.get("r_mm", 1.7) / 1000; n = 6; pts = []
    for k in range(n): q = (k / (n - 1) - .5); y = q * d * .75; z = .002 + (k % 3) * h * .22; s = 1 if k % 2 else -1; pts += [Vector((-s * w * .36, y, z)), Vector((0, y * .35, z + h * .1)), Vector((s * w * .36, y, z)), Vector((s * w * .47, y + d * .06, z + .001))]
    tail = Vector((w * .5, -d * .9, r)); pts += [Vector((w * .30, -d * .55, r)), tail]; C = curve(pts, 7); m.tube(C, r, c, seg=8); plug(m, tail, tail - C[-3], mat=c)
    m.tube([Vector((-w * .06 + w * .12 * i / 48, d * .20 * math.cos(i * math.pi / 6), h * .36 + h * .42 * math.sin(i * math.pi / 6))) for i in range(49)], r, c, seg=7); a = Vector((-w * .42, d * .5, r)); m.tube(curve([pts[0], Vector((-w * .5, d * .15, .002)), a], 7), r, c, seg=8); plug(m, a, (-.2, 1, 0), mat=c)


def _spring(m, w, h, d, c, c2, R):
    """Coiled spring cord (key cord, old phone cord) lying in a bow; w = how wide the bow is."""
    r = h / 2; ends = [Vector((-w / 2, d * .2, r)), Vector((-w * .30, -d * .30, r)), Vector((w * .06, -d * .42, r)), Vector((w * .36, -d * .10, r)), Vector((w / 2, d * .45, r))]; C = curve(ends, 60); n = len(C); s = 0; out = []; pitch = R.opt.get("pitch", .0048)
    for i in range(n - 1):
        u = (C[i + 1] - C[i]); L = u.length; u.normalize(); side = Vector((-u.y, u.x, 0)).normalized(); k = max(2, int(L / pitch * 12))
        for j in range(k): a = 2 * math.pi * s / pitch; s += L / k; out.append(C[i] + u * L * j / k + side * (r - .001) * math.cos(a) + Vector((0, 0, (r - .001) * math.sin(a))))
    m.tube(out, .0008, c, seg=5)


def _lanyard(m, w, h, d, c, c2, R):
    """Printed ribbon with a hook, dropped in loops over its badge."""
    m.slab(.055, .086, .0011, (w * .16, -d * .10, .0004), {"kind": "paint", "color": "#edece8", "rough": .25}, r=.004, edge=.0003, rot=rz(-34)); ribbon(m, loops(R, w * .92, d * .9, h * .7, 11, 1.12, .55), .0145, c, .93, R.seed); e = Vector((w * .30, d * .12, .004)); m.tube(curve([e, e + Vector((.012, .003, .001)), e + Vector((.020, -.004, 0)), e + Vector((.014, -.010, 0)), e + Vector((.004, -.006, 0))], 6), .0011, CHROME, seg=8)


def _strap(m, w, h, d, c, c2, R): ribbon(m, [Vector(p) for p in ((-w / 2, -d * .3, .002), (-w * .2, d * .3, .004), (w * .12, d * .1, h * .6), (w * .3, -d * .35, .003), (w / 2, d * .2, .002))], .011, c, .97, R.seed)


def _crumple(m, w, h, d, c, c2, R):
    """Crumpled paper or foil: sharp facets, no two alike. Flat ones (h small) read as a used wrapper."""
    import bmesh
    b = bmesh.new(); bmesh.ops.create_icosphere(b, subdivisions=4, radius=1.0); s = R.seed * 3.1; flat = h < .45 * min(w, d)
    for v in b.verts:
        q = v.co.normalized(); f = sum(a * abs(fbm(q * k + Vector((s, a, k)), 2)) for a, k in ((1.1, 1.6), (.62, 3.4), (.34, 7.5))); e = 1.05 - f * (1.0 if not flat else .7); v.co = Vector((q.x * e * w / 2, q.y * e * d / 2, max(0, (q.z * e + 1) / 2 * h)))
    m._add(b, c, None, smooth=False); m.fit(w, h, d)


def _clipper(m, w, h, d, c, c2, R):
    """Nail clipper: two sprung blades, a lever with a coloured grip, a pin."""
    q = Mesh("_"); q.box((w, d, .0016), (0, 0, .0004), CHROME, bevel=.0004); q.box((w, d * .98, .0014), (0, 0, h * .42), CHROME, bevel=.0004, rot=rx(-2.6)); q.box((w * .8, d * .82, .0018), (0, -d * .06, h * .78), CHROME, bevel=.0005, rot=rx(3.5)); q.slab(w * .98, d * .62, .003, (0, -d * .13, h * .84), c, r=w * .4, edge=.0008, rot=rx(3.5)); q.cyl(.0022, h * .98, (0, d * .36, 0), CHROME, seg=12); m.join(q, Matrix())


def _cutter(m, w, h, d, c, c2, R):
    """Snap-off knife: flat body with a slot, slider, blade tip."""
    m.slab(w, d, h, mat=c, r=w * .3, edge=h * .22); m.box((w * .34, d * .66, .0008), (0, d * .06, h - .0003), P("#1d1e21"), bevel=0); m.slab(w * .52, d * .13, h * .30, (0, d * .12, h - .001), P("#15161a"), r=.002, edge=.001)
    for k in range(4): m.box((w * .5, .0011, .001), (0, d * (.075 + .03 * k), h * 1.29), P("#2a2c31"), bevel=0)
    m.box((w * .42, d * .06, .0007), (0, d / 2 + d * .012, h * .5), CHROME, bevel=0)


def _remote(m, w, h, d, c, c2, R):
    m.slab(w, d, h, mat=c, r=w * .28, edge=h * .35); m.cyl(w * .27, .0012, (0, d * .27, h - .0006), c2, seg=28)
    for i in range(3):
        for j in range(5): m.cyl(w * .075, .0014, ((i - 1) * w * .26, d * (.09 - .105 * j), h - .0006), c2 if (i + j) % 4 else P("#a9443a"), seg=14)


def _disc(m, w, h, d, c, c2, R):
    """Lens cap, compact, coaster: a low disc with a raised rim."""
    r = min(w, d) / 2; m.lathe([(0, 0), (r * .96, 0), (r, .001), (r, h - .001), (r * .97, h), (r * .90, h), (r * .87, h - .0012), (0, h - .0012)], mat=c, seg=48)


def _blackjar(m, w, h, d, c, c2, R):
    """Wide jar with a ribbed screw lid."""
    r = min(w, d) / 2; m.lathe([(0, 0), (r * .93, 0), (r * .98, .004), (r * .98, h * .62), (r * .92, h * .66), (0, h * .66)], mat=c, seg=52); m.lathe([(0, h * .65), (r * .985, h * .65), (r, h * .665), (r, h * .95), (r * .96, h * .985), (r * .90, h), (r * .86, h * .992), (0, h * .992)], mat=c2, seg=52); n = 60
    for k in range(n): a = 2 * math.pi * k / n; m.box((.0011, .0016, h * .24), (r * math.cos(a), r * math.sin(a), h * .69), c2, bevel=.0003, segments=1, rot=rz(math.degrees(a)))
    label(m, r * .98, h * .06, h * .58, R, R.opt.get("label_turn", 0), 190)


def _tray(m, w, h, d, c, c2, R):
    """Round tray with a straight rim and a few crumbs."""
    r = min(w, d) / 2; t = .003; m.lathe([(0, 0), (r - .004, 0), (r, .003), (r, h - .001), (r - .001, h), (r - t + .001, h), (r - t, h - .001), (r - t - .001, .006), (r - t - .005, .004), (0, .004)], mat=c, seg=72)
    for k in range(R.opt.get("crumbs", 26)): a, q = R.uniform(0, 6.28), r * .82 * R.random() ** .6; e = R.uniform(.0006, .0018); m.blob((e, e * R.uniform(.6, 1.6), e * .6), (q * math.cos(a) - r * .1, q * math.sin(a), .0045), {"kind": "paint", "color": R.choice(["#6b4a2e", "#8f6a43", "#3f2c1e"]), "rough": .9}, seg=6)


def _tablet(m, w, h, d, c, c2, R):
    """Tablet in a folding case, leaning on its own stand: h = height as it stands, `tilt_deg` from upright."""
    a = math.radians(R.opt.get("tilt_deg", 28)); L = h / math.cos(a) - .004; q = Mesh("_"); q.slab(w, L, .011, (0, 0, 0), c, r=.014, edge=.003); q.slab(w - .016, L - .016, .0006, (0, 0, .0108), {"kind": "screen", "rough": .16}, r=.008, edge=.0002); m.join(q, Matrix.Translation((0, -d / 2 + .012 + L / 2 * math.sin(a), h / 2)) @ Matrix.Rotation(math.pi / 2 - a, 4, "X") )
    g = Mesh("_"); g.box((w * .96, .003, h * .86), (0, 0, 0), c, bevel=.001); m.join(g, Matrix.Translation((0, d / 2 - .012, 0)) @ Matrix.Rotation(math.radians(16), 4, "X")); m.box((w * .96, d * .7, .003), (0, .004, 0), c, bevel=.001); [setattr(v.co, "z", max(0, v.co.z)) for v in m.bm.verts]


def _grip(m, w, h, d, c, c2, R):
    """Hand trainer: two bent handles joined by a coil spring, lying on its side."""
    for s in (-1, 1): m.tube(curve([(-w * .30, s * d * .10, h * .5), (-w * .10, s * d * .34, h * .5), (w * .16, s * d * .42, h * .5), (w * .46, s * d * .30, h * .5)], 8), [h * .28] * 6 + [h * .46] * 19, c, seg=16)
    m.tube([Vector((-w * .36 + h * .30 * math.cos(i * math.pi / 5), -d * .12 + d * .24 * i / 60, h * .5 + h * .30 * math.sin(i * math.pi / 5))) for i in range(61)], .0017, CHROME, seg=7)


def _mesh_pens(m, w, h, d, c, c2, R):
    """Wire-mesh pencil cup with a handful of pens at different angles."""
    r = min(w, d) / 2; H = h * .64; m.lathe([(r * .92, .004), (r * .97, H)], mat={"kind": "wiremesh", "color": c.get("color", "#1a1b1d"), "cell_mm": 3.4}, seg=36); m.cyl(r * .93, .003, (0, 0, 0), c, seg=36)
    for z, q in ((H, .975), (.004, .93)): m.tube([(r * q * math.cos(a), r * q * math.sin(a), z) for a in (2 * math.pi * k / 40 for k in range(40))], .0017, c, seg=8, closed=True)
    for k in range(R.opt.get("count", 10)):
        a = k * 2.399 + R.uniform(-.3, .3); b = Vector((math.cos(a + 2.7) * r * .55 * R.random(), math.sin(a + 2.7) * r * .55 * R.random(), .005)); L = h * R.uniform(.86, 1.02); t = Vector((math.cos(a) * r * .82, math.sin(a) * r * .82, L)); col = P(R.choice(["#1c2f6b", "#1d3a86", "#17181b", "#25272c", "#d9d9d6", "#ecebe7", "#2f6d55", "#b3282d"]), .3); e = b.lerp(t, .80); m.tube([b, e], .0038, P(R.choice(["#e4e3df", "#1c2f6b", "#17181b"]), .3), seg=10); m.tube([e, t], .0046, col, seg=10); m.box((.0016, .0026, .030), e.lerp(t, .15) + Vector((.0050, 0, 0)), col, bevel=.0004)


def _carton(m, w, h, d, c, c2, R):
    """Printed cardboard box with folded edges; print on the front, the top and the right side."""
    m.box((w, d, h), mat=c, bevel=min(.0012, h * .1)); face(m, w * .9, h * .84, Matrix.Translation((0, -d / 2 - .0003, h * .08)), R, c.get("color")); face(m, w * .9, d * .84, Matrix.Translation((0, -d * .42, h + .0003)) @ Matrix.Rotation(math.radians(-90), 4, "X"), R, R.opt.get("top") or c.get("color"))
    m.box((w * .985, .0004, .0004), (0, -d * .36, h - .0001), {"kind": "paint", "color": "#6d675c"}, bevel=0)


def _shoesheet(m, w, h, d, c, c2, R):
    """One loose sheet: corners lift, a fold runs across it."""
    f = R.uniform(.3, .7); m.grid(lambda s, t: ((s - .5) * w, (t - .5) * d, .0006 + h * (.55 * max(0, s + t - 1.35) ** 2 * 4 + .35 * max(0, .5 - s) * max(0, .6 - t) * 6 + .18 * math.exp(-((t - f) / .05) ** 2) + .25 * abs(fbm((s * 3, t * 3, R.seed))))), 16, 16, c, size_uv=(w, d))


SMALL = {k[1:]: v for k, v in list(globals().items()) if k.startswith("_") and callable(v)}; SMALL["sheet"] = SMALL.pop("shoesheet"); SMALL["screwjar"] = SMALL.pop("blackjar"); SMALL["pencup"] = SMALL.pop("mesh_pens")
FIT = {"spray", "tablet", "notebook", "tulips", "card", "bundle", "lanyard", "spring", "strap", "cutter", "grip"}      # loosely laid things: scaled to the asked size at the end
LOOK = {                                                            # default colours: (main, second)
    "pen": (P("#ecebe6", .3), P("#c9cacc", .3)),     "soda": (CLEAR, P("#141416")), "can": ({"kind": "metal", "color": "#c9a24a", "rough": .3}, CHROME), "dropper": (P("#dfe3e4", .15), P("#17181a")), "spray": (P("#f2f1ed", .3), P("#f6f5f2", .3)), "flatbottle": (CLEAR, P("#4fb35a")), "budsjar": (CLEAR, P("#2453b5", .3)), "pot": ({"kind": "paint", "color": "#e9e6dd", "rough": .5}, P("#222222")),
    "notebook": (P("#2f4d9a", .3), P("#26282c", .4)), "planner": ({"kind": "leatherette", "color": "#7d807e", "wrinkle_mm": .3, "rough": .55}, P("#2a2b2d")), "tulips": ({"kind": "leaf", "color": "#efe9d2"}, {"kind": "leaf", "color": "#5f8a3a"}), "card": ({"kind": "paint", "color": "#2c2a78", "rough": .35}, {"kind": "paint", "color": "#c98fb2", "rough": .3}),
    "bundle": (P("#eceae4"), P("#eceae4")), "spring": (P("#121214"), P("#121214")), "lanyard": ({"kind": "fabric", "color": "#1c2f8a", "sheen": .1}, P("#c9cacc")), "strap": ({"kind": "fabric", "color": "#58b5cf", "sheen": .1}, P("#c9cacc")), "crumple": ({"kind": "paper", "color": "#eeece7"}, P("#eeeeee")), "clipper": (P("#2fae92", .3), CHROME), "cutter": (P("#2563c4", .3), P("#15161a")),
    "remote": (P("#17181a", .4), P("#35373b")), "disc": (P("#141416", .35), P("#141416")), "screwjar": (P("#17181a", .3), P("#1b1c1e", .4)), "tray": ({"kind": "paint", "color": "#e9e2cf", "rough": .45}, P("#e9e2cf")), "tablet": (P("#1c1d20", .5), P("#1c1d20")), "grip": (P("#2f74c0", .35), CHROME), "pencup": ({"kind": "metal", "color": "#1c1d1f", "rough": .45}, P("#1c1d1f")), "carton": ({"kind": "paint", "color": "#efece5", "rough": .55}, P("#2453b5")), "sheet": ({"kind": "paper", "color": "#f2efe8"}, P("#f2efe8"))}
