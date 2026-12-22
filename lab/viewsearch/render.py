"""ID + depth buffers of a box room, several ways. Buffers: ids uint8-valued int32 (H, W), iz = 1/z-depth float32 (row 0 = top).

A camera is a float32 row: x y z yaw pitch tu tv.  A box is: cx cy cz hx hy hz cos(yaw) sin(yaw).
"""
import math
import numpy as np
import numba as nb

F = np.float32
FM = {"contract", "arcp", "nsz", "reassoc"}          # fast-math without the "no inf / no nan" promises


# ---------------------------------------------------------------- 1. numpy, all rays x all boxes
def numpy_slab(boxes, cam, W, H):
    x, y, z, yaw, pitch, tu, tv = [F(v) for v in cam]
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    px = ((np.arange(W, dtype=F) + F(.5)) * F(2 / W) - 1) * tu
    py = (1 - (np.arange(H, dtype=F) + F(.5)) * F(2 / H)) * tv
    gx, gy = np.meshgrid(px, py)
    dx = sy * cp - cy * gx - sy * sp * gy
    dy = sp + cp * gy
    dz = cy * cp + sy * gx - cy * sp * gy
    c, s = boxes[:, 6], boxes[:, 7]
    ox, oy, oz = x - boxes[:, 0], y - boxes[:, 1], z - boxes[:, 2]
    olx, olz = c * ox - s * oz, s * ox + c * oz
    dx, dy, dz = dx.ravel()[:, None], dy.ravel()[:, None], dz.ravel()[:, None]
    dlx, dlz = dx * c - dz * s, dx * s + dz * c
    tn, tf = None, None
    for o, d, h in ((olx, dlx, boxes[:, 3]), (oy, dy, boxes[:, 4]), (olz, dlz, boxes[:, 5])):
        inv = 1 / np.where(np.abs(d) < 1e-9, F(1e-9), d)
        a, b = -o * inv, h * np.abs(inv)
        lo, hi = a - b, a + b
        tn = lo if tn is None else np.maximum(tn, lo)
        tf = hi if tf is None else np.minimum(tf, hi)
    t = np.where((tn <= tf) & (tn > 0), tn, np.inf)
    k = t.argmin(1)
    tb = t[np.arange(len(k)), k]
    ids = np.where(np.isfinite(tb), k, 255).astype(np.int32)
    return ids.reshape(H, W), (1 / tb).astype(F).reshape(H, W)


# ---------------------------------------------------------------- 2/3. numba slab test, optionally only inside the box's screen rectangle
@nb.njit(cache=True, fastmath=FM, error_model="numpy")
def slab_into(boxes, cam, ids, iz, cull):
    H, W = ids.shape
    x, y, z, yaw, pitch, tu, tv = cam[0], cam[1], cam[2], cam[3], cam[4], cam[5], cam[6]
    cy, sy, cp, sp = F(math.cos(yaw)), F(math.sin(yaw)), F(math.cos(pitch)), F(math.sin(pitch))
    ids[:] = 255
    iz[:] = F(0)
    sx, syy = F(2) * tu / F(W), F(2) * tv / F(H)
    x0f, y0f = -tu + F(.5) * sx, tv - F(.5) * syy
    for k in range(boxes.shape[0]):
        c, s = boxes[k, 6], boxes[k, 7]
        hx, hy, hz = boxes[k, 3], boxes[k, 4], boxes[k, 5]
        ox, oy, oz = x - boxes[k, 0], y - boxes[k, 1], z - boxes[k, 2]
        r0, r1, c0, c1 = 0, H, 0, W
        if cull:
            umin, umax, vmin, vmax, near = F(1e9), F(-1e9), F(1e9), F(-1e9), False
            allbehind = True
            for i in range(8):
                lx = hx if i & 1 else -hx
                ly = hy if i & 2 else -hy
                lz = hz if i & 4 else -hz
                wx, wy, wz = c * lx + s * lz - ox, ly - oy, -s * lx + c * lz - oz
                zc = wx * sy * cp + wy * sp + wz * cy * cp
                if zc < F(.02):
                    near = True
                    continue
                allbehind = False
                u = (-cy * wx + sy * wz) / zc
                v = (-sy * sp * wx + cp * wy - cy * sp * wz) / zc
                umin, umax, vmin, vmax = min(umin, u), max(umax, u), min(vmin, v), max(vmax, v)
            if allbehind:
                continue
            if not near:
                if umin > tu or umax < -tu or vmin > tv or vmax < -tv:
                    continue
                c0 = max(0, int((max(umin, -tu) + tu) / sx - F(.5)))
                c1 = min(W, int((min(umax, tu) + tu) / sx + F(1.5)))
                r0 = max(0, int((tv - min(vmax, tv)) / syy - F(.5)))
                r1 = min(H, int((tv - max(vmin, -tv)) / syy + F(1.5)))
        olx, olz = c * ox - s * oz, s * ox + c * oz
        # ray direction in the box frame is affine in the pixel; the y component is constant along a row because roll = 0
        ddx = (-cy * c - sy * s) * sx
        ddz = (-cy * s + sy * c) * sx
        for r in range(r0, r1):
            gy = y0f - F(r) * syy
            dy = sp + cp * gy
            if abs(dy) < F(1e-7): dy = F(1e-7)
            inv = F(1) / dy
            a, b = -oy * inv, hy * abs(inv)
            ylo, yhi = max(a - b, F(1e-4)), a + b
            if ylo > yhi:
                continue
            wx = sy * cp - cy * x0f - sy * sp * gy
            wz = cy * cp + sy * x0f - cy * sp * gy
            bx, bz = wx * c - wz * s, wx * s + wz * c
            for q in range(c0, c1):
                dx, dz = bx + F(q) * ddx, bz + F(q) * ddz
                ix, iiz = F(1) / dx, F(1) / dz
                ax, bbx = -olx * ix, hx * abs(ix)
                az, bbz = -olz * iiz, hz * abs(iiz)
                tn = max(max(ax - bbx, az - bbz), ylo)
                tf = min(min(ax + bbx, az + bbz), yhi)
                w = F(1) / tn if (tn <= tf and tn > F(1e-4)) else F(0)
                hit = w > iz[r, q]
                iz[r, q] = w if hit else iz[r, q]
                ids[r, q] = k if hit else ids[r, q]


# ---------------------------------------------------------------- 4. span rasteriser of the (at most 3) faces turned to the camera
@nb.njit(cache=True, fastmath=FM, error_model="numpy", inline="always")
def _quad(ids, iz, V, a, b, c, d, k, sx, syy, x0f, y0f, r0, r1):
    """Convex quad V[a..d] (camera space). Homogeneous edge functions, so corners behind the camera need no clipping."""
    H, W = ids.shape
    e1x, e1y, e1z = V[b, 0] - V[a, 0], V[b, 1] - V[a, 1], V[b, 2] - V[a, 2]
    e2x, e2y, e2z = V[d, 0] - V[a, 0], V[d, 1] - V[a, 1], V[d, 2] - V[a, 2]
    nx, ny, nz = e1y * e2z - e1z * e2y, e1z * e2x - e1x * e2z, e1x * e2y - e1y * e2x
    q = nx * V[a, 0] + ny * V[a, 1] + nz * V[a, 2]          # plane: n . p = q; 1/z at pixel (x, y) = (n . (x, y, 1)) / q
    if abs(q) < F(1e-9):
        return
    iq = F(1) / q
    nx, ny, nz = nx * iq, ny * iq, nz * iq
    sg = F(1) if q > 0 else F(-1)
    kx = np.empty(4, np.float32); kc = np.empty(4, np.float32); side = np.empty(4, np.int8)
    idx = (a, b, c, d)
    for i in range(4):
        p, s = idx[i], idx[(i + 1) & 3]
        ex = (V[p, 1] * V[s, 2] - V[p, 2] * V[s, 1]) * sg
        ey = (V[p, 2] * V[s, 0] - V[p, 0] * V[s, 2]) * sg
        ez = (V[p, 0] * V[s, 1] - V[p, 1] * V[s, 0]) * sg
        if abs(ex) > F(1e-9):
            side[i] = 1 if ex > 0 else -1
            kx[i], kc[i] = -ey / ex, -ez / ex                # x >= / <= kx y + kc
        else:
            side[i] = 0
            kx[i], kc[i] = ey, ez
    ix = F(1) / sx
    for r in range(r0, r1):
        y = y0f - F(r) * syy
        lo, hi = -F(1e6), F(1e6)
        ok = True
        for i in range(4):
            v = kx[i] * y + kc[i]
            if side[i] > 0: lo = max(lo, v)
            elif side[i] < 0: hi = min(hi, v)
            elif v < 0: ok = False
        if not ok or lo > hi:
            continue
        c0 = int(max(math.ceil((lo - x0f) * ix), F(0)))
        c1 = int(min(math.floor((hi - x0f) * ix) + F(1), F(W)))
        w0 = nx * x0f + ny * y + nz
        dw = nx * sx
        for p in range(c0, c1):
            w = w0 + F(p) * dw
            hit = w > iz[r, p]
            iz[r, p] = w if hit else iz[r, p]
            ids[r, p] = k if hit else ids[r, p]


@nb.njit(cache=True, fastmath=FM, error_model="numpy")
def draw_box(bx, k, cam, ids, iz):
    """bx: one box row. Draws into existing buffers."""
    H, W = ids.shape
    x, y, z, yaw, pitch, tu, tv = cam[0], cam[1], cam[2], cam[3], cam[4], cam[5], cam[6]
    cy, sy, cp, sp = F(math.cos(yaw)), F(math.sin(yaw)), F(math.cos(pitch)), F(math.sin(pitch))
    _draw(bx, k, x, y, z, cy, sy, cp, sp, tu, tv, ids, iz, np.empty((8, 3), np.float32))


@nb.njit(cache=True, fastmath=FM, error_model="numpy", inline="always")
def _draw(b, k, x, y, z, cy, sy, cp, sp, tu, tv, ids, iz, V):
    H, W = ids.shape
    c, s, hx, hy, hz = b[6], b[7], b[3], b[4], b[5]
    ox, oy, oz = x - b[0], y - b[1], z - b[2]
    # bounding-sphere frustum rejection
    zc = -(ox * sy * cp + oy * sp + oz * cy * cp)
    uc = cy * ox - sy * oz
    vc = sy * sp * ox - cp * oy + cy * sp * oz
    R = math.sqrt(hx * hx + hy * hy + hz * hz)
    if zc < -R or abs(uc) - zc * tu > R * math.sqrt(F(1) + tu * tu) or abs(vc) - zc * tv > R * math.sqrt(F(1) + tv * tv):
        return
    sx, syy = F(2) * tu / F(W), F(2) * tv / F(H)
    x0f, y0f = -tu + F(.5) * sx, tv - F(.5) * syy
    vmin, vmax, near = F(1e9), F(-1e9), False
    for i in range(8):
        lx = hx if i & 1 else -hx
        ly = hy if i & 2 else -hy
        lz = hz if i & 4 else -hz
        wx, wy, wz = c * lx + s * lz - ox, ly - oy, -s * lx + c * lz - oz
        a = -cy * wx + sy * wz
        e = -sy * sp * wx + cp * wy - cy * sp * wz
        g = sy * cp * wx + sp * wy + cy * cp * wz
        V[i, 0], V[i, 1], V[i, 2] = a, e, g
        if g < F(.02): near = True
        else:
            v = e / g
            vmin, vmax = min(vmin, v), max(vmax, v)
    r0, r1 = 0, H
    if not near:
        if vmin > tv or vmax < -tv: return
        r0 = max(0, int((tv - min(vmax, tv)) / syy - F(.5)))
        r1 = min(H, int((tv - max(vmin, -tv)) / syy + F(1.5)))
    olx, olz = c * ox - s * oz, s * ox + c * oz
    if olx > hx: _quad(ids, iz, V, 1, 3, 7, 5, k, sx, syy, x0f, y0f, r0, r1)
    elif olx < -hx: _quad(ids, iz, V, 0, 2, 6, 4, k, sx, syy, x0f, y0f, r0, r1)
    if oy > hy: _quad(ids, iz, V, 2, 3, 7, 6, k, sx, syy, x0f, y0f, r0, r1)
    elif oy < -hy: _quad(ids, iz, V, 0, 1, 5, 4, k, sx, syy, x0f, y0f, r0, r1)
    if olz > hz: _quad(ids, iz, V, 4, 5, 7, 6, k, sx, syy, x0f, y0f, r0, r1)
    elif olz < -hz: _quad(ids, iz, V, 0, 1, 3, 2, k, sx, syy, x0f, y0f, r0, r1)


@nb.njit(cache=True, fastmath=FM, error_model="numpy")
def raster_into(boxes, cam, ids, iz):
    x, y, z, yaw, pitch, tu, tv = cam[0], cam[1], cam[2], cam[3], cam[4], cam[5], cam[6]
    cy, sy, cp, sp = F(math.cos(yaw)), F(math.sin(yaw)), F(math.cos(pitch)), F(math.sin(pitch))
    ids[:] = 255
    iz[:] = F(0)
    V = np.empty((8, 3), np.float32)
    for k in range(boxes.shape[0]):
        _draw(boxes[k], k, x, y, z, cy, sy, cp, sp, tu, tv, ids, iz, V)


@nb.njit(cache=True, parallel=True)
def batch(boxes, cams, W, H, method):
    """Time a batch: returns a checksum per view so nothing is optimised away."""
    n = len(cams)
    out = np.zeros(n, np.float64)
    nt = nb.get_num_threads()
    chunk = 32
    for j in nb.prange((n + chunk - 1) // chunk):
        ids, iz = np.empty((H, W), np.int32), np.empty((H, W), np.float32)
        for i in range(j * chunk, min(n, (j + 1) * chunk)):
            if method == 0: slab_into(boxes, cams[i], ids, iz, False)
            elif method == 1: slab_into(boxes, cams[i], ids, iz, True)
            else: raster_into(boxes, cams[i], ids, iz)
            out[i] = ids[H // 2, W // 2] + ids[1, 1]
    return out


# ---------------------------------------------------------------- 5. embree (embreex wheel)
class Embree:
    def __init__(self, boxes, subdiv=0):
        import embreex.rtcore_scene as rs
        from embreex.mesh_construction import TriangleMesh
        tri, self.owner = box_triangles(boxes, subdiv)
        self.scene = rs.EmbreeScene()
        TriangleMesh(self.scene, tri.astype(F))
        self.ntri = len(tri)

    def render(self, cam, W, H):
        o, d = rays(cam, W, H)
        r = self.scene.run(o, d, query="INTERSECT", output=True)
        ids = np.where(r["primID"] >= 0, self.owner[r["primID"]], 255).astype(np.int32)
        return ids.reshape(H, W), (1 / r["tfar"]).reshape(H, W)


def rays(cam, W, H):
    x, y, z, yaw, pitch, tu, tv = cam
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    gx, gy = np.meshgrid(((np.arange(W) + .5) * 2 / W - 1) * tu, (1 - (np.arange(H) + .5) * 2 / H) * tv)
    d = np.stack([sy * cp - cy * gx - sy * sp * gy, sp + cp * gy, cy * cp + sy * gx - cy * sp * gy], -1).reshape(-1, 3)
    return np.tile(np.array([x, y, z], F), (len(d), 1)), d.astype(F)       # not normalised: tfar = z-depth


def box_triangles(boxes, subdiv=0):
    import trimesh
    T, own = [], []
    for k, b in enumerate(boxes):
        m = trimesh.creation.box(extents=2 * b[3:6])
        for _ in range(subdiv):
            m = m.subdivide()
        v = m.vertices.copy()
        c, s = b[6], b[7]
        v = np.stack([c * v[:, 0] + s * v[:, 2], v[:, 1], -s * v[:, 0] + c * v[:, 2]], 1) + b[:3]
        T.append(v[m.faces]); own += [k] * len(m.faces)
    return np.concatenate(T), np.array(own, np.int32)


# ---------------------------------------------------------------- 6. GPU: one atlas of many small views, instanced boxes
class GLAtlas:
    VS = """#version 410
    uniform sampler2D cams; uniform sampler2D boxes; uniform int nbox; uniform ivec2 tiles;
    flat out int id; out float vz; out float gl_ClipDistance[4];
    const int IDX[36] = int[36](0,1,3,0,3,2, 4,6,7,4,7,5, 0,4,5,0,5,1, 2,3,7,2,7,6, 0,2,6,0,6,4, 1,5,7,1,7,3);
    void main(){
      int view = gl_InstanceID / nbox, b = gl_InstanceID % nbox, i = IDX[gl_VertexID];
      vec4 c0 = texelFetch(cams, ivec2(0,view),0), c1 = texelFetch(cams, ivec2(1,view),0);
      vec4 b0 = texelFetch(boxes, ivec2(0,b),0), b1 = texelFetch(boxes, ivec2(1,b),0);
      vec3 h = vec3(b0.w, b1.xy), l = vec3((i&1)!=0?h.x:-h.x, (i&2)!=0?h.y:-h.y, (i&4)!=0?h.z:-h.z);
      vec3 w = vec3(b1.z*l.x + b1.w*l.z, l.y, -b1.w*l.x + b1.z*l.z) + b0.xyz - c0.xyz;
      float cy=cos(c0.w), sy=sin(c0.w), cp=cos(c1.x), sp=sin(c1.x);
      vec3 p = vec3(-cy*w.x+sy*w.z, -sy*sp*w.x+cp*w.y-cy*sp*w.z, sy*cp*w.x+sp*w.y+cy*cp*w.z);
      vec4 q = vec4(p.x/c1.y, p.y/c1.z, p.z*(10.02/9.98) - 0.4/9.98, p.z);      // near 2 cm, far 10 m
      gl_ClipDistance[0]=q.w-q.x; gl_ClipDistance[1]=q.w+q.x; gl_ClipDistance[2]=q.w-q.y; gl_ClipDistance[3]=q.w+q.y;
      vec2 t = vec2(view % tiles.x, view / tiles.x);
      q.xy = (q.xy + q.w*(2.0*t+1.0)) / vec2(tiles) - q.w;
      gl_Position = q; id = b; vz = p.z;
    }"""
    FS = """#version 410
    flat in int id; in float vz; out vec2 o; void main(){ o = vec2(float(id), 1.0/vz); }"""

    def __init__(self, W, H, tiles=(16, 24)):
        import moderngl
        self.ctx = c = moderngl.create_standalone_context()
        self.W, self.H, self.tiles, self.nv = W, H, tiles, tiles[0] * tiles[1]
        self.prog = c.program(vertex_shader=self.VS, fragment_shader=self.FS)
        size = (W * tiles[0], H * tiles[1])
        self.tex = c.texture(size, 2, dtype="f2")
        self.fbo = c.framebuffer([self.tex], c.depth_renderbuffer(size))
        self.cam_tex = c.texture((2, self.nv), 4, dtype="f4")
        self.vao = c.vertex_array(self.prog, [])

    def set_boxes(self, boxes):
        self.nbox = len(boxes)
        b = np.zeros((self.nbox, 8), F)
        b[:] = boxes
        self.box_tex = self.ctx.texture((2, self.nbox), 4, b.tobytes(), dtype="f4")

    def render(self, cams):
        """cams (<= nv, 7) -> ids, iz float16 arrays (n, H, W)"""
        import moderngl
        c, n = self.ctx, len(cams)
        a = np.zeros((self.nv, 8), F); a[:n, :7] = cams
        self.cam_tex.write(a.tobytes())
        self.fbo.use(); c.viewport = (0, 0, *self.tex.size)
        c.enable(moderngl.DEPTH_TEST)
        for i in range(4): c.enable_direct(0x3000 + i)
        self.fbo.clear(255, 0, 0, 0, depth=1.0)
        self.cam_tex.use(0); self.box_tex.use(1)
        self.prog["cams"].value = 0; self.prog["boxes"].value = 1
        self.prog["nbox"].value = self.nbox; self.prog["tiles"].value = self.tiles
        self.vao.render(moderngl.TRIANGLES, vertices=36, instances=n * self.nbox)
        d = np.frombuffer(self.fbo.read(components=2, dtype="f2", alignment=1), np.float16)
        d = d.reshape(self.tiles[1], self.H, self.tiles[0], self.W, 2)[:, ::-1].transpose(0, 2, 1, 3, 4)
        d = d.reshape(self.nv, self.H, self.W, 2)[:n]
        return d[..., 0], d[..., 1]
