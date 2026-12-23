"""Tools for building one clean mesh per real object. Blender axes: metres, z up, front of every object = -y, origin on the
floor in the middle of its footprint. One real object = ONE mesh object with several materials, so the owner can click a
chair and move the whole chair, and an object-index pass gives one id per real object.

UVs are metric (1 UV unit = 1 m), which is what materials.py expects.
"""
import math
import bpy, bmesh
from mathutils import Matrix, Vector, noise
from . import materials


def mat(given, default):
    """What room.json gives for a material -> full spec. "#rrggbb" or {"color": ..} keeps the builder's default kind."""
    if given is None: return default
    if isinstance(given, str): return {**default, "color": given}
    return given if "kind" in given else {**default, **given}


def fbm(p, octaves=3):
    """Smooth noise around 0, about -0.5 .. 0.5."""
    return noise.fractal(Vector(p), 1.0, 2.0, octaves)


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

    def slab(self, w, d, h, at=(0, 0, 0), mat=None, r=.03, edge=.002, rot=None, seg=8, taper=0.0, uv_rot=False, edge_seg=3, bottom_edge=None):
        """Upright block with rounded vertical corners (radius r) and softly rounded top and bottom edges: table tops, shells, plugs.
        taper = how much smaller the top is on every side."""
        be = edge if bottom_edge is None else bottom_edge
        q = [(1 - math.sin(a), 1 - math.cos(a)) for a in (math.pi / 2 * k / edge_seg for k in range(edge_seg + 1))]      # quarter round: (inset, drop)
        prof = sorted({(round(be * i, 6), round(be * j, 6)) for i, j in q}, key=lambda p: p[1]) if be else [(0, 0)]
        prof += sorted({(round(edge * i, 6), round(h - edge * j, 6)) for i, j in q}, key=lambda p: p[1]) if edge else [(0, h)]
        self.loft(lambda inset: rounded_rect(w - 2 * inset, d - 2 * inset, max(1e-4, r - inset), seg), [(i + taper * z / h, z) for i, z in prof], at, mat, rot, uv_rot)

    def loft(self, outline, profile, at=(0, 0, 0), mat=None, rot=None, uv_rot=False, caps=(True, True)):
        """outline(inset) -> closed list of (x, y); profile = [(inset, z) ...] from bottom to top."""
        b = bmesh.new(); rings = [[b.verts.new((x, y, z)) for x, y in outline(i)] for i, z in profile]; n = len(rings[0])
        for a, c in zip(rings, rings[1:]):
            for k in range(n): b.faces.new((a[k], a[(k + 1) % n], c[(k + 1) % n], c[k]))
        if caps[0]: b.faces.new(rings[0][::-1])
        if caps[1]: b.faces.new(rings[-1])
        bmesh.ops.recalc_face_normals(b, faces=b.faces[:])
        self._add(b, mat, Matrix.Translation(at) @ (rot.to_4x4() if rot else Matrix()), uv_rot=uv_rot)

    def cushion(self, w, d, h, at=(0, 0, 0), mat=None, r=.05, crown=.015, rot=None, wrinkle=0.0, seed=0.0, n=14):
        """Upholstered block: rounded edges, every face slightly puffed. at = centre of the bottom."""
        b = bmesh.new(); bmesh.ops.create_cube(b, size=2.0); bmesh.ops.subdivide_edges(b, edges=b.edges[:], cuts=n, use_grid_fill=True); r = min(r, .48 * min(w, d, h)); H = Vector((w / 2, d / 2, h / 2))
        for v in b.verts:
            c = v.co.copy(); q = Vector([math.copysign(abs(t) ** .8, t) for t in c])               # vertices closer to the edges, where the curve is
            p = Vector([q[i] * H[i] for i in range(3)]); k = Vector([max(-(H[i] - r), min(H[i] - r, p[i])) for i in range(3)]); o = p - k
            if o.length > 1e-9: p = k + o.normalized() * r
            puff = Vector([math.copysign(1, c[i]) * crown * (1 - q[(i + 1) % 3] ** 2) * (1 - q[(i + 2) % 3] ** 2) if abs(c[i]) > .999 else 0 for i in range(3)])
            if wrinkle: p += p.normalized() * wrinkle * fbm(p * 8 + Vector((seed, 0, 0)))
            v.co = p + puff + Vector((0, 0, h / 2))
        self._add(b, mat, Matrix.Translation(at) @ (rot.to_4x4() if rot else Matrix()))

    def cushion_at(self, w, d, h, at, R, mat, r):
        """A small cushion whose centre is at `at` and whose axes are the columns of R (used for palms)."""
        q = Mesh("_"); q.cushion(w, d, h, (0, 0, -h / 2), mat, r=r, crown=0, n=8); self.join(q, Matrix.Translation(at) @ R.to_4x4())

    def sheet_over(self, w, d, h, r, at=(0, 0, 0), mat=None, wrinkle=0.0, seed=0.0, n=70):
        """A fitted sheet pulled over a mattress: one cloth whose pattern runs over the edges and tucks in underneath."""
        E = math.pi / 2 * r + max(0, h - 2 * r) + math.pi / 2 * r + .02; side = max(0, h - 2 * r)

        def fold(L):      # distance along the cloth beyond the flat top -> (outwards, down)
            a = L / r
            if a < math.pi / 2: return r * math.sin(a), r * (1 - math.cos(a))
            L -= math.pi / 2 * r
            if L < side: return r, r + L
            a = min(math.pi / 2, (L - side) / r); return r * math.cos(a), h - r + r * math.sin(a)

        def fn(s, t):
            u, v = (s - .5) * (w - 2 * r + 2 * E), (t - .5) * (d - 2 * r + 2 * E); cx, cy = max(-w / 2 + r, min(w / 2 - r, u)), max(-d / 2 + r, min(d / 2 - r, v))
            o = Vector((u - cx, v - cy)); L = min(o.length, E); q = o.normalized() if L > 1e-9 else o; out, down = fold(L); f = fbm((u * 3.1 + seed, v * 3.1, 0), 4) * wrinkle * (1 if L < r else .5)
            f += wrinkle * .5 * math.sin((u - v) * 24 + 5 * fbm((u * 2, v * 2, seed + 4))) * max(0, 1 - abs(L - r) / (1.6 * r)) if L > 0 else 0        # small pulls towards the edges
            return (cx + q.x * (out + (f if L > r else 0)), cy + q.y * (out + (f if L > r else 0)), max(.002, h - down + (f if L <= r else 0)))
        self.grid(fn, n, round(n * max(1, d / w)), mat, Matrix.Translation(at), size_uv=(w - 2 * r + 2 * E, d - 2 * r + 2 * E))

    def join(self, other, T):
        """Add another Mesh builder's parts, moved by the 4x4 matrix T. Its UVs come along."""
        for i, mt in enumerate(other.mats):
            if mt not in self.mats: self.mats.append(mt)
        to = [self.mats.index(mt) for mt in other.mats]; base = {v: self.bm.verts.new(T @ v.co) for v in other.bm.verts}; flip = T.to_3x3().determinant() < 0
        for f in other.bm.faces:
            g = self.bm.faces.new([base[v] for v in (reversed(f.verts) if flip else f.verts)]); g.material_index = to[f.material_index]; g.smooth = f.smooth
            for l0, l1 in zip(reversed(f.loops) if flip else f.loops, g.loops): l1[self.uv].uv = l0[other.uv].uv
        other.bm.free()

    def turn(self, T): self.bm.transform(T)

    def fit(self, w, h, d):
        """Scale what is there to the outer size, standing on z = 0 and centred."""
        lo = [min(v.co[i] for v in self.bm.verts) for i in range(3)]; hi = [max(v.co[i] for v in self.bm.verts) for i in range(3)]
        for v in self.bm.verts: v.co = Vector(((v.co.x - (lo[0] + hi[0]) / 2) * w / (hi[0] - lo[0]), (v.co.y - (lo[1] + hi[1]) / 2) * d / (hi[1] - lo[1]), (v.co.z - lo[2]) * h / (hi[2] - lo[2])))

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


def curve(pts, n=12, closed=False, tight=False):
    """Catmull-Rom through pts. tight = never swing out beyond two neighbouring points: a wire along a wall must not dive into it."""
    P = [Vector(p) for p in pts]; m = len(P); out = []
    for i in range(m if closed else m - 1):
        g = lambda k: P[k % m] if closed else P[max(0, min(m - 1, k))]
        a, b, c, d = g(i - 1), g(i), g(i + 1), g(i + 2)
        for k in range(n):
            t = k / n
            q = .5 * ((2 * b) + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3); out.append(Vector([min(max(x, min(u, v)), max(u, v)) for x, u, v in zip(q, b, c)]) if tight else q)
    if not closed: out.append(P[-1])
    return out


def rx(deg): return Matrix.Rotation(math.radians(deg), 3, "X")
def ry(deg): return Matrix.Rotation(math.radians(deg), 3, "Y")
def rz(deg): return Matrix.Rotation(math.radians(deg), 3, "Z")


def rounded_rect(w, d, r, seg=6):
    """Closed outline, counter-clockwise, seen from above."""
    r = min(r, w / 2 - 1e-5, d / 2 - 1e-5); out = []
    for cx, cy, a0 in ((w / 2 - r, d / 2 - r, 0), (-w / 2 + r, d / 2 - r, 90), (-w / 2 + r, -d / 2 + r, 180), (w / 2 - r, -d / 2 + r, 270)):
        out += [(cx + r * math.cos(math.radians(a0 + 90 * k / seg)), cy + r * math.sin(math.radians(a0 + 90 * k / seg))) for k in range(seg + 1)]
    return out
