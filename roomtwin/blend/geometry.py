"""Parametric room objects as clean meshes. Blender axes inside this file: metres, z up, front of every object = -y,
origin on the floor in the middle of its footprint. One real object = ONE mesh object with several materials, so the
owner can click a chair and move the whole chair, and an object-index pass gives one id per real object.

UVs are metric (1 UV unit = 1 m) from a per-face box projection, which is what materials.py expects.
"""
import math, random
import bpy, bmesh
from mathutils import Matrix, Vector, noise
from . import materials


class Mesh:
    """Accumulates parts (each with a material) into one bmesh, then finish() makes the object."""

    def __init__(self, name):
        self.name = name; self.bm = bmesh.new(); self.mats = []; self.uv = self.bm.loops.layers.uv.new("UVMap")

    def _mat(self, spec):
        m = materials.make(spec)
        if m not in self.mats: self.mats.append(m)
        return self.mats.index(m)

    def _add(self, bm2, mat, M, uv="box", smooth=True, uv_rot=False):
        """uv: 'box' projects in local metres; 'keep' uses bm2's own UV layer."""
        idx = self._mat(mat); lay = bm2.loops.layers.uv.active
        if uv == "box":
            lay = lay or bm2.loops.layers.uv.new("UVMap"); bm2.normal_update()
            for f in bm2.faces:
                n = f.normal; a = max(range(3), key=lambda i: abs(n[i]))
                for l in f.loops:
                    c = l.vert.co
                    u, v = ((c.y, c.z), (c.x, c.z), (c.x, c.y))[a]
                    l[lay].uv = (v, u) if uv_rot else (u, v)
        if M is not None: bm2.transform(M)
        base = {v: self.bm.verts.new(v.co) for v in bm2.verts}
        for f in bm2.faces:
            try: g = self.bm.faces.new([base[v] for v in f.verts])
            except ValueError: continue
            g.material_index = idx; g.smooth = smooth
            for l0, l1 in zip(f.loops, g.loops): l1[self.uv].uv = l0[lay].uv
        bm2.free()

    # ---------------------------------------------------------------- primitives
    def box(self, size, at=(0, 0, 0), mat=None, bevel=0.003, rot=None, uv_rot=False, segments=2):
        """size (x, y, z); `at` = centre of the bottom face."""
        b = bmesh.new(); bmesh.ops.create_cube(b, size=1.0)
        for v in b.verts: v.co = Vector((v.co.x * size[0], v.co.y * size[1], (v.co.z + .5) * size[2]))
        if bevel:
            bmesh.ops.bevel(b, geom=b.edges[:], offset=min(bevel, .45 * min(size)), segments=segments, profile=.5, affect="EDGES", clamp_overlap=True)
        self._add(b, mat, Matrix.Translation(at) @ (rot.to_4x4() if rot else Matrix()), uv_rot=uv_rot)

    def lathe(self, profile, at=(0, 0, 0), mat=None, seg=40, rot=None):
        """profile: [(radius, z)...] turned around z. Closed at the axis when radius is 0."""
        b = bmesh.new(); lay = b.loops.layers.uv.new("UVMap"); rings = []; s = 0.0; ss = [0.0]
        for (r0, z0), (r1, z1) in zip(profile, profile[1:]): s += math.hypot(r1 - r0, z1 - z0); ss.append(s)
        for r, z in profile:
            rings.append([b.verts.new((0, 0, z))] * seg if r < 1e-6 else
                         [b.verts.new((r * math.cos(2 * math.pi * k / seg), r * math.sin(2 * math.pi * k / seg), z)) for k in range(seg)])
        rm = max(r for r, _ in profile)
        for i in range(len(rings) - 1):
            for k in range(seg):
                q = [(rings[i][k], k, i), (rings[i][(k + 1) % seg], k + 1, i), (rings[i + 1][(k + 1) % seg], k + 1, i + 1), (rings[i + 1][k], k, i + 1)]
                u = []; seen = set()
                for t in q:
                    if t[0] not in seen: seen.add(t[0]); u.append(t)
                if len(u) < 3: continue
                f = b.faces.new([t[0] for t in u])
                for l, t in zip(f.loops, u): l[lay].uv = (2 * math.pi * rm * t[1] / seg, ss[t[2]])
        bmesh.ops.recalc_face_normals(b, faces=b.faces[:])
        self._add(b, mat, Matrix.Translation(at) @ (rot.to_4x4() if rot else Matrix()), uv="keep")

    def cyl(self, r, h, at=(0, 0, 0), mat=None, seg=32, bevel=0.002, rot=None, r2=None):
        r2 = r if r2 is None else r2; e = min(bevel, r * .4, r2 * .4, h * .4)
        self.lathe([(0, 0), (r - e, 0), (r - e * .3, e * .3), (r, e), (r2, h - e), (r2 - e * .3, h - e * .3), (r2 - e, h), (0, h)], at, mat, seg, rot)

    def tube(self, pts, r, mat=None, seg=12, closed=False, cap=True):
        """Round bar / cable along a polyline (use curve() first for smooth paths)."""
        pts = [Vector(p) for p in pts]; n = len(pts); b = bmesh.new(); lay = b.loops.layers.uv.new("UVMap"); rings = []; s = 0; ss = []
        T = [((pts[(i + 1) % n] if closed or i < n - 1 else pts[i]) - (pts[i - 1] if closed or i else pts[i])).normalized() for i in range(n)]
        up = Vector((0, 0, 1)) if abs(T[0].z) < .9 else Vector((1, 0, 0)); N = (up - T[0] * up.dot(T[0])).normalized()
        for i in range(n):
            N = (N - T[i] * N.dot(T[i])).normalized(); B = T[i].cross(N); rr = r[i] if isinstance(r, (list, tuple)) else r
            rings.append([b.verts.new(pts[i] + rr * (math.cos(2 * math.pi * k / seg) * N + math.sin(2 * math.pi * k / seg) * B)) for k in range(seg)])
            ss.append(s); s += (pts[(i + 1) % n] - pts[i]).length
        ss.append(s); R = r[0] if isinstance(r, (list, tuple)) else r
        for i in range(n if closed else n - 1):
            for k in range(seg):
                q = [(rings[i][k], ss[i], k), (rings[i][(k + 1) % seg], ss[i], k + 1), (rings[(i + 1) % n][(k + 1) % seg], ss[i + 1], k + 1), (rings[(i + 1) % n][k], ss[i + 1], k)]
                f = b.faces.new([t[0] for t in q])
                for l, t in zip(f.loops, q): l[lay].uv = (t[1], 2 * math.pi * R * t[2] / seg)
        if cap and not closed: b.faces.new(rings[0][::-1]); b.faces.new(rings[-1])
        bmesh.ops.recalc_face_normals(b, faces=b.faces[:])
        self._add(b, mat, None, uv="keep")

    def grid(self, fn, nu, nv, mat=None, M=None, thickness=0.0, size_uv=(1, 1)):
        """Surface fn(s, t) -> (x, y, z), s/t in 0..1; the UVs are s/t times size_uv metres. Optional cloth thickness."""
        b = bmesh.new(); lay = b.loops.layers.uv.new("UVMap")
        V = [[b.verts.new(fn(i / nu, j / nv)) for j in range(nv + 1)] for i in range(nu + 1)]
        for i in range(nu):
            for j in range(nv):
                f = b.faces.new((V[i][j], V[i + 1][j], V[i + 1][j + 1], V[i][j + 1]))
                for l, (a, c) in zip(f.loops, ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))): l[lay].uv = (a / nu * size_uv[0], c / nv * size_uv[1])
        if thickness: bmesh.ops.solidify(b, geom=b.faces[:], thickness=thickness)
        self._add(b, mat, M, uv="keep")

    def blob(self, r, at=(0, 0, 0), mat=None, rot=None, seg=32, power=2.0, wrinkle=0.0, seed=0.0):
        """Superellipsoid with half-sizes r: power 2 = ellipsoid, 4 = pillow / cushion."""
        b = bmesh.new(); bmesh.ops.create_uvsphere(b, u_segments=seg, v_segments=seg // 2, radius=1.0)
        for v in b.verts:
            d = v.co.normalized(); k = sum(abs(c) ** power for c in d) ** (-1 / power); p = Vector((d.x * k * r[0], d.y * k * r[1], d.z * k * r[2]))
            if wrinkle: p += d * wrinkle * noise.fractal(p * 9 + Vector((seed, 0, 0)), 1.0, 2.0, 4)
            v.co = p
        self._add(b, mat, Matrix.Translation(at) @ (rot.to_4x4() if rot else Matrix()))

    def pillow(self, w, d, h, at=(0, 0, 0), mat=None, rot=None, seed=0.0, n=30):
        """Two sheets meeting at a seam, puffed in the middle, corners pulled in a little."""
        M = Matrix.Translation(at) @ (rot.to_4x4() if rot else Matrix())
        for sgn in (1, -1):
            def fn(s, t):
                x, y = 2 * s - 1, 2 * t - 1
                puff = max(0.0, (1 - abs(x) ** 2.6) * (1 - abs(y) ** 2.6)) ** .55
                pull = 1 - .07 * (abs(x) * abs(y)) ** 2 - .05 * ((abs(x) ** 2) * (1 - y * y) + (abs(y) ** 2) * (1 - x * x)) * 0.6
                z = sgn * h / 2 * puff * (1 + .18 * noise.fractal(Vector((x * 1.6 + seed, y * 1.6, sgn)), 1.0, 2.0, 3))
                return (x * w / 2 * pull, y * d / 2 * pull, z)
            self.grid(fn, n, n, mat, M, size_uv=(w, d))

    def finish(self, collection=None, weighted=True, sharp_deg=42):
        me = bpy.data.meshes.new(self.name)
        bmesh.ops.remove_doubles(self.bm, verts=self.bm.verts[:], dist=1e-6)
        for e in self.bm.edges:
            if len(e.link_faces) == 2 and e.calc_face_angle(0) > math.radians(sharp_deg): e.smooth = False
        self.bm.to_mesh(me); self.bm.free()
        for m in self.mats: me.materials.append(m)
        o = bpy.data.objects.new(self.name, me)
        (collection or bpy.context.scene.collection).objects.link(o)
        if weighted:
            w = o.modifiers.new("Weighted normals", "WEIGHTED_NORMAL"); w.keep_sharp = True; w.weight = 80
        return o


def curve(pts, n=12, closed=False):
    """Catmull-Rom through pts."""
    P = [Vector(p) for p in pts]; m = len(P); out = []
    for i in range(m if closed else m - 1):
        g = lambda k: P[k % m] if closed else P[max(0, min(m - 1, k))]
        a, b, c, d = g(i - 1), g(i), g(i + 1), g(i + 2)
        for k in range(n):
            t = k / n
            out.append(.5 * ((2 * b) + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    if not closed: out.append(P[-1])
    return out


def rx(deg): return Matrix.Rotation(math.radians(deg), 3, "X")
def ry(deg): return Matrix.Rotation(math.radians(deg), 3, "Y")
def rz(deg): return Matrix.Rotation(math.radians(deg), 3, "Z")


# ------------------------------------------------------------------------------------------------ objects
# each builder: fn(name, size=(w, h, d) in metres, **options) -> object

DARK = {"kind": "plastic", "color": "#17181a", "rough": .45}
STEEL = {"kind": "brushed_metal", "color": "#b9bbbf"}


def box(name, size, mat=None, bevel=.004, **_):
    m = Mesh(name); m.box((size[0], size[2], size[1]), mat=mat or DARK, bevel=bevel); return m.finish()


def desk(name, size, mat=None, leg_mat=None, top=.03, **_):
    w, h, d = size; m = Mesh(name); wood = mat or {"kind": "laminate", "color": "#a97c50", "grain": "u"}; leg = leg_mat or {"kind": "paint", "color": "#26282b", "rough": .4}
    m.box((w, d, top), (0, 0, h - top), wood, bevel=.003)
    for sx in (-1, 1):
        for sy in (-1, 1): m.box((.045, .045, h - top), (sx * (w / 2 - .05), sy * (d / 2 - .05), 0), leg, bevel=.002)
        m.box((.03, d - .145, .04), (sx * (w / 2 - .05), 0, h - top - .06), leg, bevel=.002)
    m.box((w - .145, .02, .3), (0, d / 2 - .06, h - top - .34), wood, bevel=.002)
    return m.finish()


def wardrobe(name, size, mat=None, doors=3, handle_mat=None, drawers=0, **_):
    w, h, d = size; m = Mesh(name); lam = mat or {"kind": "laminate", "color": "#43301f", "grain": "v"}; hm = handle_mat or STEEL
    m.box((w, d - .02, h - .06), (0, .01, .06), lam, bevel=.002)
    m.box((w - .04, d - .07, .06), (0, .02, 0), {"kind": "plastic", "color": "#141210"}, bevel=0)
    m.box((w + .02, d + .01, .022), (0, 0, h - .022), lam, bevel=.002, uv_rot=True)
    dw = w / doors; dz = .08; dh = h - .11
    for i in range(doors):
        x = -w / 2 + dw * (i + .5)
        spec = dict(lam); spec["seed"] = 1.7 + 3.1 * i
        m.box((dw - .004, .019, dh), (x, -d / 2 + .0095, dz), spec, bevel=.0015)
        side = -1 if i % 2 else 1
        if doors % 2 and i == doors - 1: side = -1
        hx = x + side * (dw / 2 - .045)
        m.tube(curve([(hx, -d / 2, 1.0), (hx, -d / 2 - .03, 1.0), (hx, -d / 2 - .034, 1.02), (hx, -d / 2 - .034, 1.18), (hx, -d / 2 - .03, 1.2), (hx, -d / 2, 1.2)], 4), .006, hm)
    return m.finish()


def shelf(name, size, mat=None, shelves=4, books=True, seed=3, **_):
    w, h, d = size; m = Mesh(name); wd = mat or {"kind": "laminate", "color": "#c9a77a", "grain": "v"}; t = .02; R = random.Random(seed)
    for sx in (-1, 1): m.box((t, d, h), (sx * (w / 2 - t / 2), 0, 0), wd, bevel=.0015)
    m.box((w - 2 * t, .006, h), (0, d / 2 - .003, 0), wd, bevel=0)
    zs = [k * (h - t) / shelves for k in range(shelves + 1)]
    for z in zs: m.box((w - 2 * t, d - .01, t), (0, -.004, z), wd, bevel=.0015, uv_rot=True)
    cols = ["#7d2e2a", "#26445c", "#d8cdb4", "#3f5a41", "#c08a3e", "#2b2b2f", "#8a5a6b", "#e5e2da", "#4a6d7c", "#a34b2f"]
    if books:
        for k, z in enumerate(zs[:-1]):
            x = -w / 2 + t + .01; z += t; room = (h - t) / shelves - t
            end = w / 2 - t - .02 - (R.uniform(.05, .3) if k % 2 else R.uniform(.0, .12))
            while x < end - .015:
                bw = R.uniform(.014, .042); bh = min(room - .02, R.uniform(.17, .26)); bd = R.uniform(.13, min(.2, d - .05))
                c = R.choice(cols)
                m.box((bw, bd, bh), (x + bw / 2, d / 2 - .02 - bd / 2 - R.uniform(0, .02), z), {"kind": "paint", "color": c, "rough": .6}, bevel=.0012)
                x += bw + .0012
            if w / 2 - t - x > .12:
                cx = (x + w / 2 - t) / 2
                m.lathe([(0, 0), (.03, 0), (.042, .03), (.045, .06), (.03, .1), (.016, .12), (.02, .14), (.017, .14), (.012, .12), (0, .118)], (cx, 0, z), {"kind": "paint", "color": R.choice(["#d9d4c8", "#31555a", "#b86f4a"]), "rough": .3})
    return m.finish()


def bed(name, size, mat=None, blanket=None, wood=None, pillows=2, **_):
    """size = outer frame; y+ is the headboard end, the foot faces the front (-y)."""
    w, h, d = size; m = Mesh(name); wd = wood or {"kind": "laminate", "color": "#6b4a30", "grain": "u"}
    base = .3; mh = .2; sheet = mat or {"kind": "fabric", "color": "#e8e4da", "sheen": .15}
    m.box((w, d, .24), (0, 0, base - .24 + .02), wd, bevel=.006)
    for sx in (-1, 1):
        for sy in (-1, 1): m.box((.06, .06, .1), (sx * (w / 2 - .06), sy * (d / 2 - .06), 0), wd, bevel=.003)
    m.box((w + .02, .04, h), (0, d / 2 + .0, 0), wd, bevel=.008, uv_rot=False)
    m.box((w - .05, d - .08, mh), (0, -.01, base), sheet, bevel=.05, segments=5)
    top = base + mh; bl = blanket or {"kind": "fabric_check"}; W, D = w + .06, d * .68
    drop = .30

    def cover(s, t):
        u = (s - .5) * (W + 2 * drop); v = t * (D + drop) - drop   # v < 0 hangs over the foot end
        hx, ox = min(abs(u), W / 2), max(0, abs(u) - W / 2); oy = max(0, -v)
        puff = .022 + .018 * noise.fractal(Vector((u * 2.3, v * 2.3, 1.3)), 1.0, 2.0, 4) + .012 * math.sin(u * 5 + 3 * noise.noise(Vector((u * 2, v * 2, 0))))
        fold = .018 * math.sin(v * 21 + 4 * noise.noise(Vector((v * 3, 0, 4)))) * min(1, ox / .12)
        foldy = .018 * math.sin(u * 19 + 4 * noise.noise(Vector((u * 3, 5, 0)))) * min(1, oy / .12)
        r = .05
        x = math.copysign(hx + (r * (1 - math.exp(-ox / r)) * .5) + fold, u) if ox else u
        y = -d / 2 + max(v, 0) - (r * (1 - math.exp(-oy / r)) * .5 + foldy if oy else 0)
        z = top + max(puff, .006) - (ox - r * .4 * (1 - math.exp(-ox / r))) - (oy - r * .4 * (1 - math.exp(-oy / r)))
        return (x, y, max(z, .06))
    m.grid(cover, 110, 110, bl, size_uv=(W + 2 * drop, D + drop), thickness=.012)
    for i in range(pillows):
        x = (i - (pillows - 1) / 2) * (w / pillows)
        m.pillow(min(.68, w / pillows - .06), .44, .17, (x, d / 2 - .3, top + .085), {**sheet, "color": "#f3f0e8"} if i % 2 == 0 else bl, rot=rx(14) @ rz(4 - 8 * i), seed=i * 3.7)
    return m.finish()


def office_chair(name, size=(.62, 1.05, .62), mat=None, seat_h=.47, **_):
    w, h, d = size; m = Mesh(name); fab = mat or {"kind": "fabric", "color": "#2c2f35", "thread_mm": 2.2}
    for k in range(5):
        a = math.radians(90 + 72 * k); R = w * .5; p = (R * math.cos(a), R * math.sin(a), .075)
        m.tube(curve([(0, 0, .11), (p[0] * .55, p[1] * .55, .1), p], 4), [.022] * 4 + [.018] * 4 + [.013], DARK, seg=10)
        for s in (-1, 1): m.cyl(.027, .02, (p[0] - s * .013 * math.sin(a), p[1] + s * .013 * math.cos(a), .027), DARK, seg=20, rot=Matrix.Rotation(a, 3, "Z") @ rx(90 * s))
        m.cyl(.008, .05, (p[0], p[1], .03), STEEL, seg=12)
    m.cyl(.03, .1, (0, 0, .09), DARK); m.cyl(.018, seat_h - .25, (0, 0, .18), STEEL); m.box((.18, .22, .04), (0, 0, seat_h - .1), DARK, bevel=.008)
    m.blob((w * .41, d * .40, .05), (0, 0, seat_h - .03), fab, power=4.5, seg=48, wrinkle=.003)
    m.blob((w * .37, .035, (h - seat_h - .12) / 2), (0, d * .37, (h + seat_h + .12) / 2 - .02), fab, rot=rx(-9), power=4.0, seg=48, wrinkle=.003)
    m.tube(curve([(0, .05, seat_h - .07), (0, d * .42, seat_h - .05), (0, d * .47, seat_h + .1), (0, d * .43, seat_h + .3)], 6), .017, DARK)
    for s in (-1, 1):
        x = s * w * .45
        m.tube(curve([(s * .1, 0, seat_h - .07), (x, .0, seat_h - .05), (x, .02, seat_h + .08), (x, .02, seat_h + .19)], 6), .013, DARK)
        m.box((.06, .26, .025), (x, -.02, seat_h + .19), DARK, bevel=.01, segments=3)
    return m.finish()


def monitor(name, size=(.61, .46, .2), nits=0.0, look="desktop", **_):
    w, h, d = size; m = Mesh(name); sh = w * 9 / 16; z0 = h - sh
    m.box((w, .02, sh), (0, 0, z0), DARK, bevel=.004)
    m.box((w * .55, .035, sh * .6), (0, .022, z0 + sh * .2), DARK, bevel=.012)
    b = bmesh.new(); lay = b.loops.layers.uv.new("UVMap"); a, c = w / 2 - .007, sh / 2 - .009
    f = b.faces.new([b.verts.new(p) for p in ((-a, -.0103, z0 + .011), (a, -.0103, z0 + .011), (a, -.0103, z0 + .011 + 2 * c), (-a, -.0103, z0 + .011 + 2 * c))])
    for l, uv in zip(f.loops, ((-a, -c), (a, -c), (a, c), (-a, c))): l[lay].uv = uv
    m._add(b, {"kind": "screen", "nits": nits, "w": 2 * a, "h": 2 * c, "look": look}, None, uv="keep", smooth=False)
    m.box((.05, .02, z0 + .12), (0, .045, 0), STEEL, bevel=.004); m.box((.24, d, .008), (0, .03, 0), STEEL, bevel=.003)
    return m.finish()


def laptop(name, size=(.31, .22, .22), nits=0.0, open_deg=105, **_):
    w, h, d = size; m = Mesh(name); al = {"kind": "brushed_metal", "color": "#a9abae", "rough": .38}
    m.box((w, d, .011), (0, 0, 0), al, bevel=.004); m.box((w * .86, d * .42, .001), (0, d * .16, .0107), DARK, bevel=.0004); m.box((w * .42, d * .3, .0006), (0, -d * .28, .0107), al, bevel=.0002)
    if open_deg:
        R = rx(-(open_deg - 90)); M = Matrix.Translation((0, d / 2 - .004, .009)) @ R.to_4x4()
        b = bmesh.new(); bmesh.ops.create_cube(b, size=1.0)
        for v in b.verts: v.co = Vector((v.co.x * w, v.co.y * .005, (v.co.z + .5) * d))
        bmesh.ops.bevel(b, geom=b.edges[:], offset=.002, segments=2, profile=.5, affect="EDGES")
        m._add(b, al, M)
        b = bmesh.new(); lay = b.loops.layers.uv.new("UVMap"); a, c = w / 2 - .005, d / 2 - .007
        f = b.faces.new([b.verts.new(p) for p in ((-a, -.0028, .008), (a, -.0028, .008), (a, -.0028, d - .006), (-a, -.0028, d - .006))])
        for l, uv in zip(f.loops, ((-a, -c), (a, -c), (a, c), (-a, c))): l[lay].uv = uv
        m._add(b, {"kind": "screen", "nits": nits, "w": 2 * a, "h": 2 * c}, M, uv="keep", smooth=False)
    return m.finish()


def frame(name, size=(.45, .6, .025), mat=None, art=None, mirror=False, **_):
    """Picture or mirror. Origin at the bottom centre, back against the wall at y = +d/2."""
    w, h, d = size; m = Mesh(name); fr = mat or {"kind": "laminate", "color": "#1f1a17", "grain": "v"}; t = .022 if not mirror else .03
    for sx in (-1, 1): m.box((t, d, h), (sx * (w - t) / 2, 0, 0), fr, bevel=.002)
    for z in (0, h - t): m.box((w - 2 * t, d, t), (0, 0, z), fr, bevel=.002, uv_rot=True)
    if mirror: m.box((w - 2 * t + .004, .004, h - 2 * t + .004), (0, .002, t - .002), {"kind": "mirror"}, bevel=0)
    else:
        mt = .05; m.box((w - 2 * t, .004, h - 2 * t), (0, .006, t), {"kind": "paint", "color": "#f4f1ea", "rough": .8}, bevel=0)
        b = bmesh.new(); lay = b.loops.layers.uv.new("UVMap"); a, c = w / 2 - t - mt, h / 2 - t - mt
        f = b.faces.new([b.verts.new(p) for p in ((-a, .0035, h / 2 - c), (a, .0035, h / 2 - c), (a, .0035, h / 2 + c), (-a, .0035, h / 2 + c))])
        for l, uv in zip(f.loops, ((-a, -c), (a, -c), (a, c), (-a, c))): l[lay].uv = uv
        m._add(b, {"kind": "art", "w": 2 * a, "h": 2 * c, **(art or {})}, None, uv="keep", smooth=False)
    return m.finish()


def curtain(name, size=(1.4, 2.4, .1), mat=None, folds_per_m=13, gather=1.0, seed=0.0, rod=True, **_):
    w, h, d = size; m = Mesh(name); n = max(2, int(w * folds_per_m))

    def fn(s, t):
        z = (1 - t) * h; a = d * .30 * (.75 + .5 * t * .6); ph = 2 * math.pi * n * (s + .012 * noise.noise(Vector((s * 6, t * 1.5, seed))) * (.4 + t))
        y = a * math.sin(ph) * (1 + .35 * noise.noise(Vector((s * n * .7, t * .8, seed + 3)))) + .02 * t * noise.noise(Vector((s * 3, t * 2, seed)))
        return ((s - .5) * w * (1 + .03 * t) + .014 * math.sin(2 * ph), y, z + .008)
    m.grid(fn, n * 18, 40, mat or {"kind": "fabric", "color": "#c9bfae"}, size_uv=(w * 1.9, h))
    if rod: m.tube([(-w / 2 - .12, 0, h + .02), (w / 2 + .12, 0, h + .02)], .011, STEEL, seg=16)
    return m.finish(weighted=False, sharp_deg=100)


def rug(name, size=(1.6, .012, 1.1), mat=None, **_):
    w, h, d = size; m = Mesh(name)
    m.grid(lambda s, t: ((s - .5) * w, (t - .5) * d, h + .003 * noise.noise(Vector((s * 5, t * 5, 0)))), 40, 30, mat or {"kind": "fabric", "color": "#8d8577", "thread_mm": 5}, size_uv=(w, d), thickness=h)
    return m.finish()


def plant(name, size=(.45, .9, .45), seed=5, leaves=26, **_):
    w, h, d = size; m = Mesh(name); R = random.Random(seed); ph = h * .26; pr = w * .27
    m.lathe([(0, 0), (pr * .75, 0), (pr * .8, .01), (pr, ph - .01), (pr, ph), (pr - .012, ph), (pr - .016, ph - .03), (0, ph - .035)], mat={"kind": "paint", "color": "#d8d2c6", "rough": .55})
    m.lathe([(0, ph - .03), (pr - .014, ph - .032)], mat={"kind": "fabric", "color": "#2c2119"})
    for i in range(leaves):
        a = i * 2.399 + R.uniform(-.3, .3); H = ph + (h - ph) * (.35 + .65 * (i + 1) / leaves) * R.uniform(.88, 1); out = w * .5 * R.uniform(.55, 1.0) * (1.15 - .6 * i / leaves)
        dirv = Vector((math.cos(a), math.sin(a), 0)); base = Vector((.02 * math.cos(a), .02 * math.sin(a), ph - .03)); tip = dirv * out + Vector((0, 0, H)); mid = base.lerp(tip, .55) - dirv * out * .28 + Vector((0, 0, .06))
        m.tube(curve([base, mid, tip], 6), .0035, {"kind": "leaf", "color": "#5d7a3f"}, seg=6)
        L = R.uniform(.13, .2); side = Vector((-dirv.y, dirv.x, 0)); droop = R.uniform(.25, .8)

        def fn(s, t, tip=tip, dirv=dirv, side=side, L=L, droop=droop):
            wd = L * .36 * math.sin(math.pi * min(1, .06 + .94 * s) ** .75) * (2 * t - 1)
            return tip + dirv * (L * s * math.cos(droop * s)) + Vector((0, 0, L * .35 * s - L * droop * s * s)) + side * wd + Vector((0, 0, .22 * abs(wd)))
        m.grid(fn, 10, 6, {"kind": "leaf"}, size_uv=(L, L * .5))
    return m.finish()


def mug(name, size=(.085, .095, .085), mat=None, **_):
    r = size[0] / 2; h = size[1]; m = Mesh(name); c = mat or {"kind": "paint", "color": "#e8e3d8", "rough": .2}
    m.lathe([(0, 0), (r - .006, 0), (r, .006), (r, h - .002), (r - .0015, h), (r - .004, h - .002), (r - .004, .008), (0, .006)], mat=c)
    m.tube(curve([(r - .002, 0, h * .78), (r + .025, 0, h * .74), (r + .027, 0, h * .32), (r - .002, 0, h * .24)], 7), .0055, c, seg=10); return m.finish()


def cable(name, points, r=.003, mat=None, **_):
    m = Mesh(name); m.tube(curve(points, 10), r, mat or DARK, seg=8); return m.finish(weighted=False)


# ---- light fixtures: only the visible lamp body; scene.py adds the actual light next to the diffuser

def tube_light(name, length=1.2, nits=6000, kelvin=5500, **_):
    """Wall batten: back at y = +.03, tube on the -y side, along x, origin in the middle."""
    m = Mesh(name); m.box((length + .04, .025, .04), (0, .017, -.02), {"kind": "paint", "color": "#f2f2f0"}, bevel=.004)
    m.tube([(-length / 2, -.012, 0), (length / 2, -.012, 0)], .014, {"kind": "emitter", "nits": nits, "kelvin": kelvin}, seg=20)
    for s in (-1, 1): m.box((.02, .04, .036), (s * (length / 2 + .01), -.006, -.018), {"kind": "paint", "color": "#e6e6e4"}, bevel=.003)
    return m.finish()


def ring_light(name, size=(.32, 1.6, .32), nits=0.0, kelvin=5000, tilt=0, **_):
    """Tripod ring light; size[1] = height of the ring centre."""
    D, H, _d = size; R = D / 2 - .025; m = Mesh(name); c = Vector((0, 0, H)); T = rx(tilt)
    ring = lambda r, y, n=64: [c + T @ Vector((r * math.cos(2 * math.pi * k / n), y, r * math.sin(2 * math.pi * k / n))) for k in range(n)]
    m.tube(ring(R, .006), .021, DARK, seg=16, closed=True)
    m.tube(ring(R, -.008), .017, {"kind": "emitter", "nits": nits, "kelvin": kelvin} if nits else {"kind": "paint", "color": "#e9e8e2", "rough": .35}, seg=16, closed=True)
    m.tube([(0, .03, .25), (0, .03, H - D / 2 - .02)], .011, DARK); m.tube([(0, .03, .25), (0, .03, H * .62)], .015, DARK)
    m.tube(curve([(0, .03, H - D / 2 - .03), (0, .03, H - D / 2), c + T @ Vector((0, .012, -R))], 5), .008, DARK)
    for k in range(3):
        a = math.radians(90 + 120 * k); f = Vector((math.cos(a) * .36, math.sin(a) * .36 + .03, .012))
        m.tube([(0, .03, .58), tuple(f)], .008, DARK, seg=10); m.tube([(0, .03, .26), tuple(Vector((0, .03, .58)).lerp(f, .6))], .005, STEEL, seg=8); m.blob((.014, .014, .012), f, DARK, seg=12)
    return m.finish()


def desk_lamp(name, size=(.16, .42, .3), nits=8000, kelvin=2700, **_):
    """Weighted base, bent arm, disc head facing down over -y. lamp_point(size) is where the light goes."""
    w, h, d = size; m = Mesh(name); c = {"kind": "paint", "color": "#e9e7e1", "rough": .35}
    m.lathe([(0, 0), (w * .5, 0), (w * .5, .012), (w * .47, .018), (0, .02)], (0, d * .3, 0), c)
    p = curve([(0, d * .3, .015), (0, d * .34, h * .6), (0, d * .22, h * .97), (0, -d * .1, h), (0, -d * .32, h * .97)], 8); m.tube(p, .007, c)
    m.lathe([(0, .028), (.03, .026), (w * .5, .008), (w * .5, 0), (w * .46, 0), (0, .002)], (0, -d * .32, h * .97 - .03), c)
    m.lathe([(0, 0), (w * .44, 0)], (0, -d * .32, h * .97 - .032), {"kind": "emitter", "nits": nits, "kelvin": kelvin}); return m.finish()


def pendant(name, size=(.3, .9, .3), nits=3000, kelvin=3000, **_):
    """Paper globe hanging from the ceiling: origin at the ceiling, hangs down size[1]."""
    w, h, d = size; m = Mesh(name); m.tube([(0, 0, 0), (0, 0, -h + w)], .003, DARK, seg=8); m.cyl(.045, .02, (0, 0, -.02), {"kind": "paint", "color": "#f0efec"})
    m.blob((w / 2, d / 2, w / 2), (0, 0, -h + w / 2), {"kind": "emitter", "nits": nits, "kelvin": kelvin}, seg=48); return m.finish()


def fairy_lights(name, pts, spacing=.09, nits=20000, kelvin=2400, **_):
    m = Mesh(name); c = curve(pts, 16); m.tube(c, .0012, {"kind": "plastic", "color": "#3a4a34"}, seg=5); acc = spacing
    for a, b in zip(c, c[1:]):
        acc += (b - a).length
        if acc >= spacing: acc = 0; m.blob((.0045, .0045, .006), b, {"kind": "emitter", "nits": nits, "kelvin": kelvin}, seg=8)
    return m.finish(weighted=False)


BUILDERS = {f.__name__: f for f in (box, desk, wardrobe, shelf, bed, office_chair, monitor, laptop, frame, curtain, rug, plant, mug, cable,
                                    tube_light, ring_light, desk_lamp, pendant, fairy_lights)}
