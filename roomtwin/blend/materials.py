"""Procedural PBR materials (no downloads, no image files). Every texture is in METRES via the 'UVMap' that geometry.py
writes, so a 19 cm plank is 19 cm on any object. Colours are sRGB hex or 0..1 sRGB triples; they are linearised here.

    mat = make({"kind": "wood_planks", "color": "#b08a5e"})     # cached by its spec
"""
import inspect, json, math, random
import bpy
import numpy as np
from . import units

_cache = {}


def srgb(c):
    if isinstance(c, str):
        c = c.lstrip("#"); c = [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c[:3])


def cct(kelvin):
    """Linear RGB of a black body with luminance 1: the same colour Blender gives a light with that temperature."""
    L = bpy.data.lights.new("_cct", "POINT"); L.use_temperature = True; L.temperature = kelvin
    c = tuple(L.temperature_color); bpy.data.lights.remove(L)
    return c


class Graph:
    """Tiny node-graph helper: g("TexNoise", Scale=3)(out="Fac"); sockets can be numbers, colours or other outputs."""

    def __init__(self, name):
        self.mat = bpy.data.materials.new(name)
        self.nt = self.mat.node_tree; self.nt.nodes.clear(); self.x = 0
        self.out = self.node("OutputMaterial")
        self.uv = self.node("TexCoord").outputs["UV"]

    def node(self, kind, _in=None, **props):
        n = self.nt.nodes.new("ShaderNode" + kind); self.x += 40; n.location = (self.x, -self.x % 400)
        for k, v in props.items(): setattr(n, k, v)
        for k, v in (_in or {}).items(): self.set(n.inputs[k], v)
        return n

    def set(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket): self.nt.links.new(v, sock)
        elif sock.type == "RGBA": sock.default_value = (*v[:3], 1)
        else: sock.default_value = v

    # -- maths shorthands
    def math(self, op, a, b=0.0, c=0.0, clamp=False):
        return self.node("Math", {0: a, 1: b, 2: c}, operation=op, use_clamp=clamp).outputs[0]

    def mix(self, f, a, b, blend="MIX"):
        n = self.node("Mix", data_type="RGBA", blend_type=blend, clamp_factor=True)
        self.set(n.inputs[0], f); self.set(n.inputs[6], a); self.set(n.inputs[7], b)
        return n.outputs[2]

    def range(self, v, lo, hi, a, b):
        return self.node("MapRange", {"Value": v, "From Min": lo, "From Max": hi, "To Min": a, "To Max": b}).outputs[0]

    def xyz(self, v):
        n = self.node("SeparateXYZ", {0: v}); return n.outputs

    def vec(self, x=0.0, y=0.0, z=0.0):
        return self.node("CombineXYZ", {0: x, 1: y, 2: z}).outputs[0]

    def scale(self, v, s):
        return self.node("VectorMath", {0: v, 1: s}, operation="MULTIPLY").outputs[0]

    def shift(self, v, by):
        return self.node("VectorMath", {0: v, 1: by}, operation="ADD").outputs[0]

    def noise(self, v, scale, detail=3.0, rough=0.5, distortion=0.0, w=None):
        i = {"Vector": v, "Scale": scale, "Detail": detail, "Roughness": rough, "Distortion": distortion}
        n = self.node("TexNoise", noise_dimensions="3D" if w is None else "4D")
        for k, x in i.items(): self.set(n.inputs[k], x)
        if w is not None: self.set(n.inputs["W"], w)
        return n.outputs[0]

    def bump(self, height, distance, strength=1.0, normal=None):
        i = {"Height": height, "Distance": distance, "Strength": strength}
        if normal is not None: i["Normal"] = normal
        return self.node("Bump", i).outputs[0]

    def principled(self, **kw):
        names = dict(color="Base Color", rough="Roughness", metal="Metallic", normal="Normal", spec="Specular IOR Level",
                     coat="Coat Weight", coat_rough="Coat Roughness", sheen="Sheen Weight", sheen_rough="Sheen Roughness",
                     sheen_tint="Sheen Tint", aniso="Anisotropic", sss="Subsurface Weight", sss_scale="Subsurface Scale",
                     emit="Emission Color", emit_strength="Emission Strength", trans="Transmission Weight", ior="IOR",
                     diffuse_rough="Diffuse Roughness", aniso_rot="Anisotropic Rotation", tangent="Tangent")
        n = self.node("BsdfPrincipled", {names[k]: v for k, v in kw.items()})
        self.surface(n.outputs[0]); return n

    def dust(self, col, amount=.06, scale=2.2):
        """Large, faint light patches: nothing in a lived-in room has one perfectly even colour."""
        return self.mix(self.range(self.noise(self.uv, scale, 4, .6), .45, .75, 0, amount), col, (.55, .52, .48))

    def image(self, name, rgb, tile):
        """A generated (never photographed) data picture that repeats every `tile` metres (one number, or width and height) -> its R, G, B outputs."""
        im = bpy.data.images.get(name)
        if not im: h, w = rgb.shape[:2]; im = bpy.data.images.new(name, w, h, float_buffer=True); im.colorspace_settings.name = "Non-Color"; im.use_half_precision = True; px = np.ones((h, w, 4), np.float32); px[..., :3] = rgb; im.pixels.foreach_set(px.ravel()); im.pack()
        tx, ty = tile if isinstance(tile, (tuple, list)) else (tile, tile); n = self.node("TexImage", {"Vector": self.scale(self.uv, (1 / tx, 1 / ty, 1))}, image=im)
        return self.node("SeparateColor", {0: n.outputs[0]}).outputs

    def surface(self, sh):
        self.nt.links.new(sh, self.out.inputs[0])


# ------------------------------------------------------------------------------------------------ materials

def _times(c, k): return tuple(a * b for a, b in zip(c, k))


def _wander(g, v, by, scale, seed=0.0, detail=4):
    """v pushed sideways by noise, `by` metres at most: straight lines become the wandering lines of cracks and stains."""
    n = g.node("TexNoise", noise_dimensions="3D"); [g.set(n.inputs[k], x) for k, x in {"Vector": g.shift(v, (seed, seed * .37, 0)), "Scale": scale, "Detail": detail, "Roughness": .62}.items()]
    d = g.node("VectorMath", {0: n.outputs["Color"], 1: (.5, .5, .5)}, operation="SUBTRACT").outputs[0]; return g.node("VectorMath", {0: v, 1: g.scale(d, (2 * by, 2 * by, 0))}, operation="ADD").outputs[0]


def _marks(g, col, marks, seed=0.0):
    """Soft-edged dirty patches at given places: [u, v, radius, "#colour", strength] or [u, v, [radius u, radius v], ..] in metres on the surface's own UV (for a wall: along it, height)."""
    if not marks: return col
    P = _wander(g, g.uv, .035, 11, seed + 3.1, 4); x, y, _z = g.xyz(P); fine = g.range(g.noise(g.uv, 30, 4, .6), .3, .66, .6, 1)
    for u, v, r, c, k in marks:
        rx, ry = r if isinstance(r, (list, tuple)) else (r, r); dx, dy = g.math("DIVIDE", g.math("SUBTRACT", x, u), rx), g.math("DIVIDE", g.math("SUBTRACT", y, v), ry)
        d = g.math("ADD", g.math("MULTIPLY", dx, dx), g.math("MULTIPLY", dy, dy)); col = g.mix(g.math("MULTIPLY", g.math("MULTIPLY", g.range(d, .05, 1, 1, 0), k), fine), col, srgb(c))
    return col


def _lines(g, lines, px=.0012):
    """Hairline cracks with a known course, drawn as a picture of the whole wall: [{"at": [[u, v], ..], "w": width in mm, "k": strength}, ..] -> 0..1. Between the points the line wanders a little, thins out and comes back."""
    P = np.vstack([q["at"] for q in lines]); W, H = P.max(0) + .05
    w, h = int(W / px), int(H / px); a = np.zeros((h, w), np.float32); R = np.random.default_rng(len(P))
    for q in lines:
        p = np.asarray(q["at"], float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; n = max(8, int(d[-1] / (px * .4))); t = np.linspace(0, d[-1], n); wob = lambda step, amp: np.interp(t, k := np.arange(0, d[-1] + 2 * step, step), R.normal(0, amp, len(k)))
        x = np.interp(t, d, p[:, 0]) + wob(.05, .0035) + wob(.012, .0011); y = np.interp(t, d, p[:, 1]) + wob(.05, .002); k = q.get("k", 1) * np.clip(.75 + wob(.06, .35), .12, 1) * np.clip(np.minimum(t, d[-1] - t) / .03, 0, 1); r = q.get("w", 1) / 1000 / px * np.clip(1 + wob(.03, .3), .5, 1.8) / 2
        for i in range(-2, 3):
            for j in range(-2, 3):
                X, Y = (x / px + i).astype(int), (y / px + j).astype(int); ok = (X >= 0) & (Y >= 0) & (X < w) & (Y < h); v = k * np.clip(r + .5 - np.hypot(X + .5 - x / px, Y + .5 - y / px), 0, 1); np.maximum.at(a, (Y[ok], X[ok]), v[ok])
    im = bpy.data.images.new("cracks", w, h, alpha=False); im.colorspace_settings.name = "Non-Color"; b = np.ones((h, w, 4), np.float32); b[..., :3] = a[..., None]; im.pixels.foreach_set(b.ravel()); im.pack()
    return g.node("RGBToBW", {0: g.node("TexImage", {"Vector": g.scale(g.uv, (1 / (w * px), 1 / (h * px), 1))}, image=im, extension="CLIP").outputs[0]}).outputs[0]


def plaster(g, color="#e4dfd3", rough=0.85, mottling=0.025, bump_mm=0.25, waves_mm=2.5, trowel_mm=0, stains=0, grime=0, cracks=0, scuffs=0, marks=(), lines=(), seed=0, **_):
    """Painted wall: roller stipple (~6 mm), trowel waviness (~30 cm, visible in raking light), +-2.5 % patchy tone, slight sheen spread.
    A wall somebody lives with, all 0 = new, 1 = badly kept: stains (yellowish clouds and faint runs), grime (grey just above the skirting), cracks (hairlines), scuffs (short grey strokes, nail holes);
    trowel_mm = height of hard-edged smears of filler, visible only when light grazes the wall; marks = dirt at known places, see _marks; lines = cracks with a known course, see _lines."""
    c = srgb(color); uv = g.shift(g.uv, (seed * 3.7, seed * 1.9, 0)) if seed else g.uv
    big = g.noise(uv, 1.7, 4, 0.55); mid = g.noise(uv, 9, 3, 0.6)
    tone = g.math("ADD", g.range(big, .3, .7, -mottling, mottling), g.range(mid, .3, .7, -mottling / 2, mottling / 2))
    col = g.node("HueSaturation", {"Color": c, "Value": g.math("ADD", 1.0, tone)}).outputs[0]
    n = g.bump(g.noise(uv, 3.0, 2, 0.5), waves_mm / 1000)
    if trowel_mm: t = g.noise(g.scale(_wander(g, uv, .05, 5, 1.3, 2), (1.5, 3.4, 1)), 1.0, 5, .58); n = g.bump(g.math("ADD", g.range(t, .44, .50, 0, .6), g.range(t, .56, .585, 0, .4)), trowel_mm / 1000, normal=n)
    if stains:
        cloud = g.range(g.noise(g.shift(uv, (4.1, 2.2, 0)), 1.35, 5, .62), .50, .74, 0, 1); runs = g.math("MULTIPLY", g.range(g.noise(g.scale(uv, (16, .9, 1)), 1.0, 3, .55), .58, .74, 0, 1), g.range(big, .42, .6, 0, 1))
        col = g.mix(g.math("MULTIPLY", g.math("MAXIMUM", cloud, g.math("MULTIPLY", runs, .7)), .55 * stains), col, _times(c, (.80, .68, .50)))
    if grime: v = g.xyz(g.uv)[1]; col = g.mix(g.math("MULTIPLY", g.math("POWER", g.range(v, .06, .62, 1, 0), 2.2), g.range(mid, .34, .66, .15, .75 * grime)), col, _times(c, (.42, .34, .26)))
    if scuffs:
        st = g.math("MAXIMUM", g.range(g.noise(g.scale(_wander(g, uv, .03, 4, 5.5, 2), (4.5, 95, 1)), 1.0, 2, .5), .69, .74, 0, 1), g.range(g.noise(g.scale(_wander(g, uv, .03, 4, 8.5, 2), (70, 6, 1)), 1.0, 2, .5), .71, .76, 0, 1)); st = g.math("MULTIPLY", st, g.range(g.noise(uv, 1.9, 3, .6), .52, .64, 0, 1))
        vo = g.node("TexVoronoi", {"Vector": uv, "Scale": 3.2, "Randomness": 1.0}); dot = g.math("MULTIPLY", g.range(vo.outputs["Distance"], .008, .014, 1, 0), g.math("GREATER_THAN", g.xyz(vo.outputs["Color"])[0], .62))
        col = g.mix(g.math("MULTIPLY", g.math("MAXIMUM", g.math("MULTIPLY", st, .5), dot), min(1, .8 * scuffs)), col, _times(c, (.22, .19, .17))); n = g.bump(g.math("SUBTRACT", 1.0, dot), .0012, normal=n)
    if cracks:
        w = _wander(g, _wander(g, uv, .055, 3.2, 2.7, 6), .006, 30, 6.1, 2); e = g.node("TexVoronoi", {"Vector": g.scale(w, (1.15, .55, 1)), "Scale": 1.0, "Randomness": .9}, feature="DISTANCE_TO_EDGE").outputs["Distance"]
        line = g.math("MULTIPLY", g.range(e, .0002, .0011, 1, 0), g.range(g.noise(g.shift(uv, (7.7, 3.3, 0)), 1.25, 3, .55), .60 - .16 * min(1, cracks), .66 - .16 * min(1, cracks), 0, 1)); col = g.mix(g.math("MULTIPLY", line, .62), col, _times(c, (.30, .24, .19))); n = g.bump(g.math("SUBTRACT", 1.0, line), .0008, normal=n)
    if lines: line = _lines(g, lines); col = g.mix(g.math("MULTIPLY", line, .72), col, _times(c, (.26, .21, .17))); n = g.bump(g.math("SUBTRACT", 1.0, line), .0008, normal=n)
    n = g.bump(g.noise(uv, 160, 4, 0.65), bump_mm / 1000, normal=n)
    g.principled(color=_marks(g, col, marks), rough=g.range(big, .3, .7, rough - .05, rough + .05), normal=n, spec=0.35)


def _grain(g, v, seed, light, dark, figure=1.0, punch=1.0):
    """Wood figure for a board whose grain runs along v.x (metres): long streaks + a few cathedral lines + pores."""
    p = g.scale(v, (1.0, 9.0, 1.0))
    warp = g.noise(p, 0.9, 3, 0.55, 0.4, w=seed)
    rings = g.math("PINGPONG", g.math("MULTIPLY", warp, 9.0), 0.5)
    streak = g.noise(g.scale(v, (1.3, 42.0, 1.0)), 1.0, 6, 0.6, 0.6, w=seed)
    pores = g.noise(g.scale(v, (9.0, 520.0, 1.0)), 1.0, 2, 0.5, w=seed)
    f = g.math("ADD", g.math("MULTIPLY", g.range(rings, 0, .5, 0, 1), 0.38 * figure), g.math("MULTIPLY", g.range(streak, .25, .75, 0, 1), 0.55))
    if punch > 1: f = g.math("ADD", g.math("MULTIPLY", f, .72), g.math("MULTIPLY", g.range(g.noise(g.scale(v, (2.4, 130.0, 1.0)), 1.0, 3, .6, w=seed), .3, .7, 0, 1), .26)); f = g.range(f, .46 - .5 / punch, .46 + .5 / punch, 0, 1)      # pushes the values apart: clear dark streaks on a pale ground
    col = g.mix(f, light, dark)
    col = g.mix(g.math("MULTIPLY", g.range(pores, .56, .72, 0, 1), 0.35), col, tuple(x * 0.45 for x in dark))
    return col, f, pores


def _wavy(g, v, seed, light, contrast=1.0):
    """Lively grain of acacia, walnut or mango boards, along v.x: growth rings that bend into arches, dark soft streaks, fibres and pores.
    Tuned on straight-down views of a real laminate floor. light = average colour -> colour, darkness 0..1."""
    x, y, _z = g.xyz(v); add, mul = (lambda a, b: g.math("ADD", a, b)), (lambda a, b: g.math("MULTIPLY", a, b)); off = lambda n, k: mul(g.math("SUBTRACT", n, .5), k)
    at = lambda a, b, dz=0, w=None: g.vec(mul(x, a), add(mul(y, b), w) if w is not None else mul(y, b), add(seed, dz) if dz else seed)
    big, small = g.noise(at(1.8, 6.5), 1.0, 2), g.noise(at(6.5, 23, 3), 1.0, 2)            # shared swing of all lines
    f = g.math("FRACT", add(mul(y, 70), add(off(big, 16), off(small, 2.2)))); ring = g.math("MINIMUM", g.math("DIVIDE", f, .72), g.math("DIVIDE", g.math("SUBTRACT", 1.0, f), .28))      # contour lines of a slowly changing height field: slow rise, quick fall
    broad, some = g.noise(at(1.0, 12, 9), 1.0, 2), g.range(g.noise(at(1.6, 13, 7), 1.0, 2), .38, .62, .25, 1)      # rings are strong in some streaks only
    mid = g.noise(at(3, 42, 4, add(off(big, 3.2), off(small, .8))), 1.0, 3, .6); fibre, pore = g.noise(at(9, 330), 1.0, 2, .6), g.noise(at(22, 600, 2), 1.0, 1)
    t = add(.53, mul(contrast, add(add(off(broad, .95), off(mid, .95)), add(mul(g.math("SUBTRACT", .42, ring), mul(some, .2)), add(off(fibre, .85), off(pore, .6))))))
    r = g.node("ValToRGB", {0: t}); e = r.color_ramp
    for i, (p, k) in enumerate(((.14, (.30, .23, .19)), (.36, (.68, .60, .55)), (.56, (1.02, 1.0, .96)), (.82, (1.24, 1.25, 1.22)))): q = e.elements[i] if i < 2 else e.elements.new(p); q.position = p; q.color = (*(min(1, a * b) for a, b in zip(light, k)), 1)
    return r.outputs[0], g.math("SUBTRACT", 1.0, t)


def wood_planks(g, color="#b58f63", dark=None, plank_w=0.19, plank_l=1.28, rough=0.34, gap_mm=1.0, variation=0.09, contrast=0.56, figure=1.0, grain="straight", joints=None, end_gap_mm=1.6, wear=0, chips=(), swirl=0, **_):
    """Laminate / parquet floor. u runs along the planks. Every plank gets its own tone and its own piece of grain.
    contrast = how much darker the grain lines are, variation = difference between planks, figure = strength of the arches.
    grain "wavy" = acacia, walnut or mango with wandering dark streaks (contrast 1 = as strong as in the floor it was tuned on).
    joints {"y0": edge of the first row, "x": [where a plank ends, one per row]} in metres on the floor's own axes = the real boards instead of random ones.
    wear 0..1 = years of use: dull paths and shinier islands, fine scratches, dirt along the joints. chips [[u, v, length, width], ..] = places where the printed layer broke off at a board's edge. swirl 0..1 = the grain wanders and carries short pale flecks (acacia)."""
    li = srgb(color); da = srgb(dark) if dark else tuple(x * (1 - k * contrast) for x, k in zip(li, (1.0, 1.2, 1.4)))
    x, y, _z = g.xyz(g.uv)       # every row starts at a random place, so the end joints never line up
    if joints:
        X = joints["x"]; y = g.math("SUBTRACT", y, joints["y0"]); r = g.node("ValToRGB", {0: g.math("DIVIDE", g.math("ADD", g.math("FLOOR", g.math("DIVIDE", y, plank_w)), .5), len(X))}); e = r.color_ramp; e.interpolation = "CONSTANT"
        for i, q in enumerate(X): c = e.elements[i] if i < 2 else e.elements.new(i / len(X)); c.position = i / len(X); c.color = (*[(-q % plank_l) / plank_l] * 3, 1)
        x = g.math("ADD", g.math("ADD", x, 10 * plank_l), g.math("MULTIPLY", r.outputs[0], plank_l)); uv = g.vec(x, y, 0.0)
    else:
        row = g.math("FLOOR", g.math("DIVIDE", y, plank_w)); wn = g.node("TexWhiteNoise", noise_dimensions="1D"); g.set(wn.inputs["W"], row)
        uv = g.vec(g.math("ADD", x, g.math("MULTIPLY", wn.outputs[0], plank_l)), y, 0.0)
    b = g.node("TexBrick", {"Vector": uv, "Color1": (0, 0, 0), "Color2": (1, 1, 1), "Mortar": (.5, .5, .5), "Scale": 1.0,
                            "Mortar Size": gap_mm / 1000, "Mortar Smooth": 0.3, "Bias": 0.0, "Brick Width": plank_l,
                            "Row Height": plank_w}, offset=0.0, offset_frequency=1, squash=1.0)
    rnd = g.node("RGBToBW", {0: b.outputs["Color"]}).outputs[0]; gap = b.outputs[1]
    v = g.vec(g.math("ADD", x, g.math("MULTIPLY", rnd, 37.0)), g.math("ADD", y, g.math("MULTIPLY", rnd, 5.3)), 0.0)
    if swirl: v = _wander(g, _wander(g, v, .011 * swirl, 5.5, 2.0, 2), .0022 * swirl, 34, 5.0, 2)
    col, f = _wavy(g, v, g.math("MULTIPLY", rnd, 11.0), li, contrast) if grain == "wavy" else _grain(g, v, g.math("MULTIPLY", rnd, 11.0), li, da, figure, 2.0)[:2]
    col = g.node("HueSaturation", {"Color": col, "Value": g.range(rnd, 0, 1, 1 - variation, 1 + variation),
                                   "Saturation": g.range(rnd, 0, 1, 1.03, .96)}).outputs[0]
    if swirl:      # short pale flecks where fibres catch the light, and short dark pores beside them, both in patches
        some = g.range(g.noise(g.scale(v, (2.5, 11, 1)), 1.0, 2), .40, .60, .15, 1); fl = g.math("MULTIPLY", g.range(g.noise(g.scale(v, (11, 135, 1)), 1.0, 4, .68), .50, .63, 0, 1), some); col = g.mix(g.math("MULTIPLY", fl, .85 * swirl), col, tuple(min(1, a * b) for a, b in zip(li, (1.9, 1.75, 1.45))))
        po = g.math("MULTIPLY", g.range(g.noise(g.shift(g.scale(v, (13, 260, 1)), (3.7, 9.1, 0)), 1.0, 4, .7), .54, .64, 0, 1), g.math("SUBTRACT", 1.1, some)); col = g.mix(g.math("MULTIPLY", po, .55 * swirl), col, tuple(x * k for x, k in zip(li, (.30, .25, .22))))
    end = g.math("PINGPONG", x, plank_l / 2) if joints else None; end = g.range(end, end_gap_mm / 2000, end_gap_mm / 2000 + .0008, 1, 0) if joints else gap      # board ends open up more than their sides
    col = g.mix(g.math("MAXIMUM", g.math("MULTIPLY", gap, .3 if joints else .75), g.math("MULTIPLY", end, .9)), g.dust(col, .05), tuple(x * .18 for x in da)); gap = g.math("MAXIMUM", gap, end)
    n = g.bump(g.math("SUBTRACT", 1.0, gap), 0.0008)
    n = g.bump(g.math("SUBTRACT", 1.0, f), 0.00004, normal=n)
    n = g.bump(g.noise(g.uv, 1.4, 2, .5), .0006, normal=n)       # boards are never one flat mirror
    smudge = g.noise(g.uv, 2.3, 4, 0.6); ro = g.math("ADD", g.range(smudge, .3, .7, rough - .07, rough + .07), g.math("MULTIPLY", f, .06))
    if wear:
        path = g.range(g.noise(g.uv, .95, 5, .65), .36, .66, 0, 1); fine = g.noise(g.uv, 24, 4, .7); col = g.mix(g.math("MULTIPLY", g.range(fine, .42, .7, 0, 1), g.math("MULTIPLY", path, .13 * wear)), col, (.42, .36, .29))      # a thin grey film where people walk
        cut = g.math("MAXIMUM", g.range(g.noise(g.scale(_wander(g, g.uv, .02, 3, 1.7, 2), (1.6, 210, 1)), 1.0, 1, .5), .735, .755, 0, 1), g.range(g.noise(g.scale(g.node("VectorRotate", {"Vector": g.uv, "Angle": .9}, rotation_type="Z_AXIS").outputs[0], (2.2, 190, 1)), 1.0, 1, .5), .75, .77, 0, 1)); cut = g.math("MULTIPLY", cut, g.range(smudge, .45, .6, 0, 1)); col = g.mix(g.math("MULTIPLY", cut, .30 * wear), col, (.55, .45, .33))
        side = g.math("PINGPONG", g.math("SUBTRACT", y, 0.0), plank_w / 2); col = g.mix(g.math("MULTIPLY", g.range(side, .0006, .007, 1, 0), g.range(fine, .3, .65, 0, .5 * wear)), col, tuple(x * .22 for x in da)); ro = g.math("ADD", ro, g.math("ADD", g.math("MULTIPLY", g.math("SUBTRACT", path, .45), .30 * wear), g.math("MULTIPLY", g.range(fine, .3, .7, -.05, .07), wear)))
    if chips:
        P = _wander(g, g.uv, .012, 26, 4.4, 4); px, py, _z = g.xyz(P)
        for u, v, L, W in chips: d = g.math("MAXIMUM", g.math("DIVIDE", g.math("ABSOLUTE", g.math("SUBTRACT", px, u)), L / 2), g.math("DIVIDE", g.math("ABSOLUTE", g.math("SUBTRACT", py, v)), W / 2)); on = g.range(d, .9, 1, 1, 0); col = g.mix(g.math("MULTIPLY", on, .9), col, (.30, .25, .20)); n = g.bump(g.math("SUBTRACT", 1.0, on), .0012, normal=n); ro = g.math("ADD", ro, g.math("MULTIPLY", on, .3))
    g.principled(color=col, rough=ro, normal=n, spec=0.45)


def laminate(g, color="#3a2a21", dark=None, rough=0.38, grain="v", figure=1.0, seed=1.7, contrast=0.42, spec=0.45, style="plain", scale=1.0, wear=0, **_):
    """One continuous wood-look sheet (wardrobe door, desk top). grain 'u' or 'v' = which UV axis the grain follows.
    figure 0 = straight stripes only, 1 = with arches; contrast 0 = plain colour. style "wavy" = the lively walnut of _wavy
    (then contrast 1 is strong, and scale > 1 makes the figure finer). wear 0..1 = a used table top: dull film with rings of cups and wiped paths, fine scratches in all directions."""
    li = srgb(color); da = srgb(dark) if dark else tuple(x * (1 - contrast) for x in li)
    x, y, _z = g.xyz(g.uv)
    v = g.vec(y, x, 0.0) if grain == "v" else g.uv
    if style == "wavy": col, f = _wavy(g, g.scale(v, (scale, scale, 1)), seed, li, contrast); pores = f
    else: col, f, pores = _grain(g, v, seed, li, da, figure, 2.0)
    n = g.bump(g.math("SUBTRACT", 1.0, pores), 0.00004); ro = g.math("ADD", rough, g.math("MULTIPLY", f, .1))
    if wear:
        film = g.range(g.noise(g.shift(g.uv, (seed, 0, 0)), 4.5, 5, .62), .38, .66, 0, 1); fine = g.noise(g.uv, 60, 4, .7); vo = g.node("TexVoronoi", {"Vector": _wander(g, g.uv, .003, 20, seed, 2), "Scale": 3.4}); r = vo.outputs["Distance"]      # Distance is in units of the pattern: / 3.4 = metres
        ring = g.math("MULTIPLY", g.math("MULTIPLY", g.range(g.math("ABSOLUTE", g.math("SUBTRACT", r, .125)), .003, .012, 1, 0), g.math("GREATER_THAN", g.xyz(vo.outputs["Color"])[1], .45)), g.range(g.noise(g.uv, 14, 3, .6), .42, .62, 0, 1))
        cut = 0
        for i, a in enumerate((.35, 1.25, 2.3)): u = g.node("VectorRotate", {"Vector": g.shift(g.uv, (i * 1.7 + seed, 0, 0)), "Angle": a}, rotation_type="Z_AXIS").outputs[0]; q = g.range(g.noise(g.scale(_wander(g, u, .02, 4, i + .5, 2), (5, 420, 1)), 1.0, 1, .5), .745, .765, 0, 1); cut = g.math("MAXIMUM", cut, q)
        cut = g.math("MULTIPLY", cut, g.range(film, .2, .8, .2, 1)); dust = g.math("MULTIPLY", film, g.range(fine, .35, .65, .4, 1))
        col = g.mix(g.math("MULTIPLY", dust, .10 * wear), col, (.50, .45, .39)); col = g.mix(g.math("MULTIPLY", cut, .38 * wear), col, (.55, .46, .36)); col = g.mix(g.math("MULTIPLY", ring, .30 * wear), col, (.42, .36, .30)); ro = g.math("ADD", ro, g.math("MULTIPLY", g.math("SUBTRACT", dust, .3), .28 * wear))
    g.principled(color=col, rough=ro, normal=n, spec=spec)


def brushed_metal(g, color="#c8c9cc", rough=0.28, grain="u", **_):
    s = (3.0, 900.0, 1.0) if grain == "u" else (900.0, 3.0, 1.0)
    streak = g.noise(g.scale(g.uv, s), 1.0, 3, 0.6)
    g.principled(color=srgb(color), metal=1.0, rough=g.range(streak, .3, .7, rough - .08, rough + .12), aniso=0.4, tangent=g.node("Tangent", direction_type="UV_MAP", uv_map="UVMap").outputs[0],
                 aniso_rot=0.0 if grain == "u" else .25, normal=g.bump(streak, 0.00002))      # without the UV tangent every flat sheet shows a cone of light like a CD


def plastic(g, color="#1b1c1e", rough=0.42, texture=True, coat=0.0, spec=0.5, worn=0, **_):
    """worn 0..1 = years of use: pale scratches and rubbed patches, most on edges and on top, dust in what faces up."""
    kw = {}; col = srgb(color)
    if texture: kw["normal"] = g.bump(g.noise(g.uv, 900, 2, 0.5), 0.00003)
    if worn:
        v = g.node("TexCoord").outputs["Object"]; geo = g.node("NewGeometry"); up = g.range(g.xyz(geo.outputs["Normal"])[2], -.1, .9, .25, 1); edge = g.range(geo.outputs["Pointiness"], .505, .56, 0, 1); big = g.noise(v, 9, 5, .62); fine = g.noise(v, 70, 4, .7)
        cut = 0
        for i, a in enumerate(((1, 14, 3), (11, 2, 5), (4, 5, 16))): q = g.range(g.noise(g.scale(g.shift(v, (i * 3.1, 0, 0)), tuple(14 * k for k in a)), 1.0, 2, .5), .69, .73, 0, 1); cut = g.math("MAXIMUM", cut, q)
        rub = g.math("MAXIMUM", g.math("MULTIPLY", cut, g.range(big, .42, .6, 0, .8)), g.math("MULTIPLY", edge, g.range(fine, .35, .62, 0, .9))); film = g.math("MULTIPLY", up, g.range(big, .38, .66, .05, .5)); pale = tuple(min(1, x * 2.6 + .07) for x in col)
        col = g.mix(g.math("MULTIPLY", g.math("MULTIPLY", rub, up), .75 * worn), g.mix(g.math("MULTIPLY", film, .22 * worn), col, (.34, .29, .24)), pale); rough = g.math("ADD", rough, g.math("MULTIPLY", g.math("SUBTRACT", film, .15), .35 * worn))
    g.principled(color=col, rough=rough, spec=spec, coat=coat, coat_rough=0.08, **kw)


def metal(g, color="#8a8a8d", rough=0.34, **_):
    """Smooth satin metal without brush lines: laptop lids, taps, blasted steel."""
    g.principled(color=srgb(color), metal=1.0, rough=g.range(g.noise(g.uv, 4, 3, .5), .3, .7, rough - .02, rough + .02), normal=g.bump(g.noise(g.uv, 1400, 2, .5), .000008))


def paint(g, color="#ffffff", rough=0.45, spec=0.5, worn=0, under="#6b5b47", marks=(), **_):
    """worn 0..1 = an old door or frame: dull clouds, brown hand dirt towards the edges, runs in the paint, chips along the edges that show `under`. marks = dirt at known places, see _marks."""
    n = g.bump(g.noise(g.uv, 60, 3, 0.5), 0.00008); col = c = srgb(color); ro = rough
    if worn:
        q = g.xyz(g.node("TexCoord").outputs["Generated"]); big = g.noise(g.uv, 3.1, 5, .62); fine = g.noise(g.uv, 38, 4, .7)
        col = g.mix(g.range(big, .42, .72, 0, .42 * worn), col, _times(c, (.80, .70, .55)))
        low = g.math("MULTIPLY", g.math("POWER", g.range(q[2], 0, .17, 1, 0), 2.0), g.range(fine, .3, .6, .2, 1)); col = g.mix(g.math("MULTIPLY", low, .7 * worn), col, _times(c, (.30, .22, .15)))
        side = g.math("MINIMUM", g.math("PINGPONG", q[0], .5), .5); hand = g.math("MULTIPLY", g.range(side, 0, .10, 1, 0), g.range(g.noise(g.uv, 6, 4, .6), .42, .66, 0, .5 * worn)); col = g.mix(hand, col, _times(c, (.45, .34, .24)))
        chip = g.math("MULTIPLY", g.range(fine, .60, .63, 0, 1), g.math("MAXIMUM", g.range(side, .004, .035, 1, 0), g.range(q[2], .002, .03, 1, 0))); col = g.mix(g.math("MULTIPLY", chip, min(1, 1.1 * worn)), col, srgb(under)); n = g.bump(g.math("SUBTRACT", 1.0, chip), .0004, normal=n)
        run = g.range(g.noise(g.scale(g.uv, (42, 6.5, 1)), 1.0, 2, .4), .66, .76, 0, 1); n = g.bump(run, .0011 * worn, normal=n); ro = g.math("ADD", g.range(big, .3, .7, rough - .06, rough + .12 * worn), g.math("MULTIPLY", chip, .3))
    g.principled(color=_marks(g, col, marks), rough=ro, spec=spec, normal=n)


def _weave(g, thread_mm):
    """Plain weave height field: over-under threads."""
    k = 3.14159 / (thread_mm / 1000)
    x, y, _z = g.xyz(g.uv)
    a = g.math("MULTIPLY", g.math("SINE", g.math("MULTIPLY", x, k)), g.math("SINE", g.math("MULTIPLY", y, k)))
    return g.range(a, -1, 1, 0, 1)


def _creases(g, n, mm):
    """Sharp winding creases `mm` high, on top of the bump n."""
    for k, s in ((1.0, 6), (.4, 17)): n = g.bump(g.math("ABSOLUTE", g.math("SUBTRACT", g.noise(g.scale(g.uv, (1, 1.7, 1)), s, 2, .45), .5)), 6 * k * mm / 1000, normal=n)
    return n


def fabric(g, color="#6b7684", rough=0.95, thread_mm=1.6, sheen=0.25, mottling=0.06, bump_mm=0.35, wrinkle_mm=0, print=None, print_m=.025, print_size=.3, flowers=0, **_):
    """flowers 1 = the patches of `print` become five-petalled blossoms with a heart, on thin stems of the last colour. print = colour or colours of small irregular patches scattered over the cloth (dots, flowers), one per print_m metres, print_size = their size as a share of that.
    wrinkle_mm = height of sharp creases (worn clothes), on top of the folds of the mesh."""
    c = srgb(color); w = _weave(g, thread_mm)
    n = g.bump(w, bump_mm / 1000); n = g.bump(g.noise(g.uv, 7, 3, .5), 0.003, normal=n)
    if wrinkle_mm: n = _creases(g, n, wrinkle_mm)
    v = g.range(g.noise(g.uv, 14, 4, .6), .3, .7, 1 - mottling, 1 + mottling)
    for k, q in enumerate([print] if isinstance(print, str) else print or []):
        P = g.node("VectorMath", {0: g.uv, 1: (k * .37, k * .61, 0)}, operation="ADD").outputs[0]; vo = g.node("TexVoronoi", {"Vector": g.scale(P, (1 / print_m, 1 / print_m, 1)), "Scale": 1.0, "Randomness": .75})
        if flowers:
            r = g.node("VectorMath", {0: g.scale(P, (1 / print_m, 1 / print_m, 1)), 1: vo.outputs["Position"]}, operation="SUBTRACT").outputs[0]; dx, dy, _z = g.xyz(_wander(g, r, .05, 3.0, k, 2)); a = g.math("ADD", g.math("ARCTAN2", dy, dx), g.math("MULTIPLY", g.xyz(vo.outputs["Color"])[0], 6.0)); d = vo.outputs["Distance"]
            if k == len(print) - 1: stem = g.node("TexWave", {"Vector": _wander(g, P, .05, 6, k, 2), "Scale": .11 / print_m, "Distortion": 0}, wave_type="BANDS", bands_direction="DIAGONAL").outputs[1]; c = g.mix(g.range(stem, .982, .992, 0, .85), c, _times(srgb(q), (.8, 1.0, .8)))
            edge = g.math("MULTIPLY", print_size, g.math("ADD", .72, g.math("MULTIPLY", g.math("ABSOLUTE", g.math("SINE", g.math("MULTIPLY", a, 2.5))), .42))); on = g.range(g.math("SUBTRACT", d, edge), -.012, .012, 1, 0); shade = g.mix(g.range(d, 0, print_size, .55, 0), srgb(q), _times(srgb(q), (.62, .42, .5))); c = g.mix(on, c, g.mix(g.range(d, print_size * .16, print_size * .20, 1, 0), shade, (.62, .42, .10))); continue
        c = g.mix(g.range(g.math("ADD", vo.outputs["Distance"], g.range(g.noise(P, 1.2 / print_m, 2), .3, .7, -.12, .12)), print_size - .02, print_size + .02, 1, 0), c, srgb(q))
    col = g.node("HueSaturation", {"Color": c, "Value": g.math("MULTIPLY", v, g.range(w, 0, 1, .82, 1.08))}).outputs[0]
    g.principled(color=col, rough=rough, sheen=sheen, sheen_rough=0.5, normal=n, spec=0.2)


def _bands(g, t, bands, unit):
    """Colour of a repeating row of stripes at position t (metres). bands = [["#hex", width], ...], unit = metres per width 1."""
    total = sum(w for _, w in bands); r = g.node("ValToRGB", {0: g.math("FRACT", g.math("DIVIDE", t, total * unit))}); e = r.color_ramp; e.interpolation = "CONSTANT"; at = 0.0
    for i, (c, w) in enumerate(bands):
        q = e.elements[i] if i < 2 else e.elements.new(at / total); q.position = at / total; q.color = (*srgb(c), 1); at += w
    return r.outputs[0]


def fabric_check(g, color="#e9e4da", stripe="#33485f", check_m=0.055, bands=None, rough=0.95, thread_mm=1.4, wrinkle_mm=4.0, crease_mm=0, quilt_m=0, **_):
    """quilt_m = distance of quilting stitches that pull dimples into it (0 = not quilted). Woven check: warp and weft carry the same row of stripes and mix where they cross, so two colours give three tones.
    bands [["#hex", width], ...] with check_m = metres per width 1; without bands: `color` and `stripe` in equal squares."""
    bands = bands or [[color, 1], [stripe, 1]]; x, y, _z = g.xyz(g.uv); w = _weave(g, thread_mm)
    root = lambda c, p: g.node("Gamma", {"Color": c, "Gamma": p}).outputs[0]      # crossing threads: the dark one wins, black on white looks dark grey, not half way
    col = root(g.mix(0.5, root(_bands(g, x, bands, check_m), .25), root(_bands(g, y, bands, check_m), .25)), 4.0)
    col = g.node("HueSaturation", {"Color": g.dust(col, .05), "Value": g.range(w, 0, 1, .84, 1.06)}).outputs[0]
    n = g.bump(w, 0.0003); n = g.bump(g.noise(g.uv, 6, 3, .5), wrinkle_mm / 1000, normal=n); n = _creases(g, n, crease_mm) if crease_mm else n
    if quilt_m: q = g.node("TexVoronoi", {"Vector": g.uv, "Scale": 1 / quilt_m, "Randomness": .25}).outputs["Distance"]; n = g.bump(g.range(q, 0, .5, 0, 1), .16 * quilt_m, normal=n)
    g.principled(color=col, rough=rough, sheen=0.2, sheen_rough=0.5, normal=n, spec=0.2)


def stripes(g, bands=(("#3b3c40", 3), ("#77787c", 1), ("#2c2d30", 2), ("#8e8f92", .6)), unit_m=.004, along="u", rough=.9, cloth=True, jitter=0.0, **_):
    """Parallel stripes. along 'u' = the lines run along the width (x) of a top or front, 'v' = along its depth / height.
    cloth false = printed laminate. jitter 0..1 = irregular streaks instead of a clean repeat (printed "zebra" boards)."""
    x, y, _z = g.xyz(g.uv); t = y if along == "u" else x; q = x if along == "u" else y
    if jitter: t = g.math("ADD", t, g.math("MULTIPLY", g.math("SUBTRACT", g.noise(g.vec(g.math("MULTIPLY", t, 40.0), g.math("MULTIPLY", q, .5)), 1.0, 3, .6), .5), jitter * .06))
    col = _bands(g, t, [list(b) for b in bands], unit_m)
    if cloth: w = _weave(g, 1.8); col = g.node("HueSaturation", {"Color": col, "Value": g.range(w, 0, 1, .82, 1.08)}).outputs[0]; g.principled(color=col, rough=rough, sheen=.2, sheen_rough=.5, normal=g.bump(w, .0005), spec=.2)
    else: g.principled(color=g.dust(col, .05), rough=rough, normal=g.bump(g.noise(g.uv, 60, 3, .5), .00006), spec=.45)


def quilt(g, color="#8e1c1a", motif="#e9dcd2", motif_m=.0, stitch_m=.07, sheen=.6, **_):
    """Plush blanket with quilting dimples; motif_m > 0 scatters small star-ish patches of the second colour, one per that many metres."""
    c = srgb(color); v = g.noise(g.uv, 9, 4, .6); col = g.node("HueSaturation", {"Color": c, "Value": g.range(v, .3, .7, .78, 1.18)}).outputs[0]
    if motif_m:
        vo = g.node("TexVoronoi", {"Vector": g.uv, "Scale": 1 / motif_m, "Randomness": .7}); d = g.math("MULTIPLY", vo.outputs["Distance"], motif_m)
        p = g.xyz(g.node("VectorMath", {0: g.uv, 1: vo.outputs["Position"]}, operation="SUBTRACT").outputs[0]); a = g.math("ARCTAN2", p[1], p[0])
        star = g.math("LESS_THAN", d, g.range(g.math("ABSOLUTE", g.math("SINE", g.math("MULTIPLY", a, 2.5))), 0, 1, motif_m * .17, motif_m * .07)); col = g.mix(star, col, srgb(motif))
    h = g.node("TexVoronoi", {"Vector": g.uv, "Scale": 1 / stitch_m, "Randomness": .3}).outputs["Distance"]
    n = g.bump(h, .012); n = g.bump(g.noise(g.uv, 320, 3, .6), .0009, normal=n)
    g.principled(color=col, rough=.95, sheen=sheen, sheen_rough=.35, sheen_tint=tuple(min(1, x * 2 + .1) for x in c), normal=n, spec=.15)


def leatherette(g, color="#141416", rough=.42, wrinkle_mm=3.0, dusty=0, crease_mm=0, **_):
    """Artificial leather: fine pebble grain, soft creases, a dull shine. crease_mm = sharper folds, as in a slack cover. dusty 0..1 = grey dust that settled on what faces up."""
    p = g.node("TexVoronoi", {"Vector": g.uv, "Scale": 620, "Randomness": 1.0}).outputs["Distance"]
    n = g.bump(g.noise(g.uv, 7, 4, .55, .8), wrinkle_mm / 1000); n = _creases(g, n, crease_mm) if crease_mm else n; n = g.bump(p, .00018, normal=n)
    col = g.dust(srgb(color), .035); ro = g.range(g.noise(g.uv, 5, 3, .5), .3, .7, rough - .08, rough + .08)
    if dusty: up = g.math("MULTIPLY", g.range(g.xyz(g.node("NewGeometry").outputs["Normal"])[2], .05, .95, 0, dusty), g.range(g.noise(g.uv, 9, 4, .65), .32, .6, .35, 1)); col = g.mix(up, col, (.24, .215, .185)); ro = g.math("ADD", ro, g.math("MULTIPLY", up, .35))
    g.principled(color=col, rough=ro, spec=.5, normal=n)


def paper(g, color="#f5e27a", rough=.8, ink=None, line_mm=8.5, **_):
    """Sticky note or sheet. ink = colour of pretend handwriting: wavy lines of uneven length, nothing to read."""
    col = srgb(color)
    if ink:
        x, y, _z = g.xyz(g.uv); row = g.math("DIVIDE", y, line_mm / 1000); no = g.math("FLOOR", row); v = g.math("SUBTRACT", g.math("FRACT", row), .5); obj = g.node("ObjectInfo").outputs["Random"]
        wave = g.noise(g.vec(g.math("MULTIPLY", x, 420.0), g.math("MULTIPLY", no, 7.3), obj), 1.0, 2, .6); gaps = g.noise(g.vec(g.math("MULTIPLY", x, 95.0), g.math("MULTIPLY", no, 3.1), 4.0), 1.0, 0)
        end = g.node("TexWhiteNoise", noise_dimensions="1D"); g.set(end.inputs["W"], g.math("ADD", no, 3.7)); on = g.math("MULTIPLY", g.math("MULTIPLY", g.math("GREATER_THAN", x, .008), g.math("LESS_THAN", x, g.range(end.outputs[0], 0, 1, .035, .070))), g.math("GREATER_THAN", gaps, .40))
        d = g.math("ABSOLUTE", g.math("SUBTRACT", v, g.range(wave, .3, .7, -.3, .3))); col = g.mix(g.math("MULTIPLY", g.math("MULTIPLY", g.range(d, .05, .12, 1, 0), on), .75), col, srgb(ink))
    g.principled(color=col, rough=rough, spec=.25, normal=g.bump(g.noise(g.uv, 180, 3, .6), .00004), sss=.0)


def label(g, color="#eeeae2", ink="#33343a", band=None, w=.08, h=.05, seed=1, rough=.4, **_):
    """Printed label or box side: a coloured band, one or two big words and rows of small ones. Only blocks the size of words, nothing to read. UV: metres from its lower left corner, w x h = its size."""
    x, y, _z = g.xyz(g.uv); col = srgb(color); mul, sub = (lambda a, b: g.math("MULTIPLY", a, b)), (lambda a, b: g.math("SUBTRACT", a, b)); X = sub(x, w / 2)

    def rows(y0, y1, step, size, half, share, thick):
        t = g.math("DIVIDE", sub(y, y0), step); no = g.math("FLOOR", t); a = g.node("TexWhiteNoise", noise_dimensions="1D"); g.set(a.inputs["W"], g.math("ADD", no, seed * 3.7 + step * 999)); reach = g.range(a.outputs[0], 0, 1, half * .45, half); q = g.math("ADD", g.math("DIVIDE", X, size), mul(a.outputs[0], 7.0)); b = g.node("TexWhiteNoise", noise_dimensions="2D"); g.set(b.inputs["Vector"], g.vec(g.math("FLOOR", q), no))
        on = mul(mul(g.math("LESS_THAN", g.math("ABSOLUTE", X), reach), g.math("LESS_THAN", b.outputs[0], share)), mul(g.math("LESS_THAN", g.math("ABSOLUTE", sub(g.math("FRACT", t), .5)), thick / 2), g.math("LESS_THAN", g.math("FRACT", q), .84))); return mul(on, mul(g.math("GREATER_THAN", y, y0), g.math("LESS_THAN", y, y1)))
    if band: col = g.mix(g.math("GREATER_THAN", y, h * .70), col, srgb(band)) if seed % 3 else g.mix(g.math("LESS_THAN", y, h * .26), col, srgb(band))
    s = min(w, h); col = g.mix(mul(rows(h * .48, h * .66, h * .09, s * .13, w * .38, .85, .62), .9), col, srgb(ink)); col = g.mix(mul(rows(h * .10, h * .42, max(.0021, h * .05), max(.0024, s * .035), w * .40, .8, .45), .65), col, srgb(ink)); g.principled(color=col, rough=rough, spec=.4)


def wiremesh(g, color="#1a1b1d", cell_mm=3.4, wire=.24, rough=.45, **_):
    """Woven steel mesh one can look through."""
    x, y, _z = g.xyz(g.uv); k = 1000 / cell_mm; a = [g.math("LESS_THAN", g.math("FRACT", g.math("MULTIPLY", t, k)), wire) for t in (g.math("ADD", x, y), g.math("SUBTRACT", x, y))]; b = g.node("BsdfPrincipled", {"Base Color": srgb(color), "Roughness": rough, "Metallic": .6}).outputs[0]
    g.surface(g.node("MixShader", {0: g.math("MAXIMUM", *a), 1: g.node("BsdfTransparent").outputs[0], 2: b}).outputs[0])


def wicker(g, color="#7fa05a", hole="#1c2416", cell_mm=9.0, rough=.45, **_):
    """Basket weave / punched plastic basket: rows of dark openings with a rounded rim."""
    x, y, _z = g.xyz(g.uv); k = 1000 / cell_mm; row = g.math("FLOOR", g.math("MULTIPLY", y, k)); u = g.math("FRACT", g.math("ADD", g.math("MULTIPLY", x, k * .8), g.math("MULTIPLY", row, .5))); v = g.math("FRACT", g.math("MULTIPLY", y, k))
    d = g.math("MAXIMUM", g.math("ABSOLUTE", g.math("SUBTRACT", u, .5)), g.math("ABSOLUTE", g.math("SUBTRACT", v, .5))); f = g.range(d, .24, .32, 0, 1)
    g.principled(color=g.mix(f, srgb(hole), srgb(color)), rough=rough, normal=g.bump(f, .002))


def perforated(g, color="#ecebe7", hole="#2a2a2c", pitch_mm=7.0, y0=0.0, y1=.3, rough=.42, **_):
    """White plastic with rows of drilled dots that thin out between the heights y0 (all holes) and y1 (none), like an air purifier's grille."""
    x, y, _z = g.xyz(g.uv); k = 1000 / pitch_mm; row = g.math("FLOOR", g.math("MULTIPLY", y, k)); sx = g.math("ADD", g.math("MULTIPLY", x, k), g.math("MULTIPLY", g.math("MODULO", row, 2.0), .5)); col = g.math("FLOOR", sx)
    u = g.math("SUBTRACT", g.math("FRACT", sx), .5); v = g.math("SUBTRACT", g.math("FRACT", g.math("MULTIPLY", y, k)), .5); d = g.math("SQRT", g.math("ADD", g.math("MULTIPLY", u, u), g.math("MULTIPLY", v, v)))
    wn = g.node("TexWhiteNoise", noise_dimensions="2D"); g.set(wn.inputs["Vector"], g.vec(col, row)); keep = g.math("GREATER_THAN", g.range(y, y0, y1, 1.05, -.05), wn.outputs[0])
    f = g.math("MULTIPLY", g.range(d, .26, .33, 1, 0), keep)
    g.principled(color=g.mix(f, g.dust(srgb(color), .05), srgb(hole)), rough=rough, normal=g.bump(g.math("SUBTRACT", 1.0, f), .0015))


def speckle(g, color="#2b2a29", spot="#d8d3c8", amount=.45, scale=120, rough=.4, **_):
    """Dark paint with pale speckles (folding-table legs), or a terrazzo / granite top with scale 60."""
    f = g.range(g.noise(g.uv, scale, 3, .55, .6), .62 - amount * .25, .64 - amount * .25, 0, 1)
    g.principled(color=g.mix(f, srgb(color), srgb(spot)), rough=rough, normal=g.bump(f, .00006))


def tiles(g, color="#cfcac0", tile_m=.6, gap_mm=3, rough=.22, **_):
    """Polished floor tiles."""
    b = g.node("TexBrick", {"Vector": g.uv, "Color1": (0, 0, 0), "Color2": (1, 1, 1), "Mortar": (.5, .5, .5), "Scale": 1.0, "Mortar Size": gap_mm / 1000, "Mortar Smooth": .2, "Brick Width": tile_m, "Row Height": tile_m}, offset=0.0)
    c = srgb(color); col = g.node("HueSaturation", {"Color": c, "Value": g.range(g.noise(g.uv, 2.2, 5, .6), .3, .7, .93, 1.05)}).outputs[0]
    g.principled(color=g.mix(b.outputs[1], col, tuple(x * .4 for x in c)), rough=g.math("ADD", rough, g.math("MULTIPLY", b.outputs[1], .5)), normal=g.bump(g.math("SUBTRACT", 1.0, b.outputs[1]), .001))


def _patch_tile(px, seed, lean):
    """R tone (2 = groove), G gloss, B height of an embossed patchwork: a square cut again and again into rectangles, each with its own finish.
    Every piece also leans a tiny bit its own way, so that each one mirrors another part of the room: that is what makes such doors sparkle."""
    R = random.Random(seed); A = np.zeros((px, px, 3), np.float32); A[..., 0] = 2; T = np.zeros((px, px), np.float32); yy, xx = np.mgrid[0:px, 0:px]; rng = np.random.default_rng(seed); grain = rng.random((px, px)).astype(np.float32); gap = max(2, px // 340)

    def leaf(x0, y0, x1, y1):
        w, h = x1 - x0, y1 - y0; s = np.s_[y0 + gap:y1, x0 + gap:x1]; kind = R.random(); tone, gloss = R.uniform(.1, .9), R.uniform(.05, 1); A[s] = (tone, gloss, .8); T[s] = (R.uniform(-1, 1) * (xx[s] - x0) + R.uniform(-1, 1) * (yy[s] - y0))
        if min(w, h) > px * .085 and kind < .42:           # mosaic of small bricks
            bw, bh = max(6, px // 42), max(4, px // 85); r = (yy[s] - y0) // bh; c = (xx[s] - x0 + (r % 2) * bw // 2) // bw; v = rng.random((r.max() + 1, c.max() + 1)).astype(np.float32)[r, c]; e = ((yy[s] - y0) % bh > 0) & ((xx[s] - x0 + (r % 2) * bw // 2) % bw > 0)
            A[s] = np.stack([.15 + .7 * v, .1 + .8 * v, np.where(e, .55 + .4 * v, .3)], -1); T[s] = ((rng.random(v.shape) - .5)[0, 0] + (v - .5) * 3) * ((yy[s] - y0) % bh)
        elif kind < .66:                                   # diagonal hatching
            k = ((xx[s] + yy[s]) % 8 < 3).astype(np.float32); A[s] = np.stack([tone - .1 * k, gloss - .3 * k + .1, .8 - .5 * k], -1)
        elif kind < .86: A[s] = np.stack([tone + .2 * (grain[s] - .5), np.full_like(grain[s], gloss * .6), .55 + .45 * grain[s]], -1)      # sandblasted

    def cut(x0, y0, x1, y1, depth):
        w, h = x1 - x0, y1 - y0; big = max(w, h) / px
        if depth > 7 or big < .07 or (big < .22 and R.random() < .35 and min(w, h) > .35 * max(w, h)): return leaf(x0, y0, x1, y1)
        f = R.choice([.33, .4, .5, .5, .62, .7])
        if w > h * R.uniform(.8, 1.25): c = x0 + int(w * f); cut(x0, y0, c, y1, depth + 1); cut(c, y0, x1, y1, depth + 1)
        else: c = y0 + int(h * f); cut(x0, y0, x1, c, depth + 1); cut(x0, c, x1, y1, depth + 1)
    cut(0, 0, px, px, 0); A[..., 1:] = A[..., 1:].clip(0, 1); A[..., 2] += T * lean; return A


# A common embossed wardrobe laminate, one repeat: [x, y, w, h (mm, y down from the top left corner), finish].
MOSAIC = (210, 150), [[0, 0, 16, 56, "plain"], [0, 56, 52, 29, "plain"], [16, 0, 36, 18, "sand"], [16, 18, 36, 38, "sand-"], [52, 0, 15, 57, "pale"], [52, 57, 15, 28, "deep"], [67, 0, 37, 30, "sand"], [67, 30, 37, 12, "hatch"],
    [67, 42, 37, 43, "plain"], [104, 0, 61, 30, "sand"], [165, 0, 45, 30, "plain"], [104, 30, 51, 43, "pale"], [155, 30, 10, 43, "sand-"], [165, 30, 45, 12, "bricks"], [165, 42, 45, 31, "hatch"], [104, 73, 29, 12, "hatch"], [133, 73, 77, 24, "sand"],
    [0, 85, 33, 34, "pale"], [0, 119, 33, 31, "hatch"], [33, 85, 71, 65, "bricks"], [104, 85, 29, 32, "sand-"], [104, 117, 29, 33, "plain"], [133, 97, 77, 53, "deep"]]


def _piece_tile(tile, pieces, seed, lean, k=4):
    """The same three channels as _patch_tile (R how much the piece shines, 2 = groove; G roughness; B height) for a laminate whose pieces were measured. k = pixels per mm."""
    W, H = round(tile[0] * k), round(tile[1] * k); A = np.zeros((H, W, 3), np.float32); A[..., 0] = 2; rng = np.random.default_rng(seed); yy, xx = np.mgrid[0:H, 0:W]
    grain = rng.random((H, W)).astype(np.float32); grain = sum(np.roll(grain, (i, j), (0, 1)) for i in range(5) for j in range(5)) / 25; grain = ((grain - .5) * 5).clip(-1, 1)      # specks of about 1 mm
    for x, y, w, h, f in pieces:
        s = np.s_[round(y * k) + 2:round((y + h) * k) - 2, round(x * k) + 2:round((x + w) * k) - 2]; X, Y, n = xx[s] - x * k, yy[s] - y * k, grain[s]; one = np.ones_like(n)
        if f == "bricks": r = (Y // (4.2 * k)).astype(int); c = ((X + (r % 3) * 4 * k) // (11 * k)).astype(int); v = rng.random((r.max() + 1, c.max() + 1))[r, c].astype(np.float32); A[s] = np.stack([v ** 1.5, .2 + .5 * v, .55 + .4 * v], -1)
        elif f == "hatch": q = (((X - Y) / k) % 2.2 < 1.1).astype(np.float32); A[s] = np.stack([.12 + .28 * q, .5 * one, .6 + .3 * q], -1)
        else: tone, rough, rub = {"pale": (.85, .55, .03), "plain": (.42, .5, .04), "deep": (.10, .35, .02), "sand": (.48, .7, .22), "sand-": (.25, .7, .22)}[f]; A[s] = np.stack([tone + rub * n, rough + .3 * rub * n, .8 + 1.2 * rub * n], -1)
        A[s][..., 2] += lean * 250 * (rng.uniform(-1, 1) * X / k + rng.uniform(-1, 1) * Y / k) / 100
    return A[::-1]


def patchwork(g, color="#1d1819", rough=.36, tile_m=.38, contrast=.42, gloss=.22, bump_mm=.35, seed=4, lean=.014, pieces=None, spec=.5, groove=1, **_):
    """Embossed wardrobe laminate: small rectangles that differ in shine and texture more than in colour. gloss = spread of the roughness,
    groove = how pale the lines between them are, lean = how much the pieces are tilted against each other (radians). pieces = "mosaic" (a measured pattern) or your own
    {"tile": [w, h], "pieces": [[x, y, w, h, finish], ..]} in millimetres with the finishes pale, plain, deep, sand, sand-, hatch, bricks."""
    if pieces:
        t, L = MOSAIC if pieces == "mosaic" else (pieces["tile"], pieces["pieces"]); r = g.image(f"mosaic {seed} {lean} {t} {len(L)}", _piece_tile(t, L, seed, lean), (t[0] / 1000, t[1] / 1000)); c = srgb(color); shine = g.range(r[0], 0, 1, 0, 1); cut = g.range(r[0], 1.2, 2, 0, groove)
        col = g.node("HueSaturation", {"Color": c, "Value": g.range(shine, 0, 1, 1 - contrast, 1 + contrast)}).outputs[0]; col = g.mix(g.math("MULTIPLY", cut, .45), col, tuple(min(1, x * 1.9 + .008) for x in c))
        return g.principled(color=col, rough=g.range(r[1], 0, 1, max(.08, rough - gloss), rough + gloss), normal=g.bump(r[2], bump_mm / 1000), spec=g.math("MULTIPLY", spec * 2, g.math("ADD", g.range(shine, 0, 1, .12, 1.0), g.math("MULTIPLY", cut, .3))))
    r = g.image(f"patchwork {seed} {lean} {tile_m} {bump_mm}", _patch_tile(768, seed, lean * tile_m / 768 / (bump_mm / 1000)), tile_m); c = srgb(color)
    col = g.node("HueSaturation", {"Color": c, "Value": g.range(r[0], 0, 1, 1 - contrast, 1 + contrast)}).outputs[0]
    col = g.mix(g.range(r[0], 1.2, 2, 0, .5), col, tuple(min(1, x * 2.2 + .012) for x in c))          # the grooves are a touch paler
    g.principled(color=col, rough=g.range(r[1], 0, 1, rough + gloss * .6, max(.08, rough - gloss * .5)), normal=g.bump(r[2], bump_mm / 1000), spec=spec)


def outside(g, look="dusk", nits=6.0, horizon_deg=0.0, seed=1, side_deg=None, side="#8d857b", **_):
    """The view behind a window: invented, slightly blurred, glowing by itself. It is painted on the glass by viewing direction, so it behaves like
    something far away when the camera moves. look: dusk, night, day, white. side_deg: from that direction on to the right a plain wall (the side of a balcony) stands in the way. The object's local y axis must point into the room."""
    inc = g.node("NewGeometry").outputs["Incoming"]; d = g.xyz(g.node("VectorTransform", {0: inc}, vector_type="VECTOR", convert_from="WORLD", convert_to="OBJECT").outputs[0])
    x = g.math("MULTIPLY", g.math("ARCTAN2", g.math("MULTIPLY", d[0], -1.0), d[1]), 2.4); y = g.math("SUBTRACT", g.math("MULTIPLY", g.math("ARCSINE", g.math("MULTIPLY", d[2], -1.0)), 2.4), math.radians(horizon_deg) * 2.4)      # 1 unit = 24 degrees
    sky = {"dusk": (("#8a7672", 0.0), ("#a08a88", .12), ("#8c7880", .45), ("#6a5a68", 1.0)), "night": (("#20222f", 0.0), ("#171923", .3), ("#0d0f18", 1.0)), "day": (("#e4e9ec", 0.0), ("#cfdde8", .3), ("#8fb3d6", 1.0)), "white": (("#ffffff", 0.0), ("#ffffff", 1.0))}[look]
    r = g.node("ValToRGB", {0: g.range(y, 0.0, 1.8, 0, 1)}); e = r.color_ramp
    for i, (c, p) in enumerate(sky): q = e.elements[i] if i < 2 else e.elements.new(p); q.position = p; q.color = (*srgb(c), 1)
    col = r.outputs[0]; uv = g.vec(x, y, 0.0)
    if look != "white":
        dark, lit = {"dusk": ("#4a4040", "#ffc983"), "night": ("#0b0c11", "#ffbe70"), "day": ("#98a4aa", "#98a4aa")}[look]
        for k, (step, low, high, shade, win) in enumerate(((.17, .02, .34, .55, .011), (.30, -.12, .20, 1.0, .017))):      # two rows of blocks, the far one paler
            cell = g.math("FLOOR", g.math("DIVIDE", x, step)); wn = g.node("TexWhiteNoise", noise_dimensions="1D"); g.set(wn.inputs["W"], g.math("ADD", cell, 13.0 * k + seed)); top = g.range(g.math("POWER", wn.outputs[0], 2.0), 0, 1, low, high)
            body = g.mix(shade, col, srgb(dark)); cx, cy = g.math("DIVIDE", x, win), g.math("DIVIDE", y, win * .8); wn = g.node("TexWhiteNoise", noise_dimensions="2D"); g.set(wn.inputs["Vector"], g.vec(g.math("FLOOR", cx), g.math("FLOOR", cy)))
            dx, dy = (g.math("ABSOLUTE", g.math("SUBTRACT", g.math("FRACT", t), .5)) for t in (cx, cy)); on = g.math("GREATER_THAN", wn.outputs[0], .955)
            glow = g.math("MULTIPLY", g.math("MULTIPLY", on, g.range(g.math("SQRT", g.math("ADD", g.math("MULTIPLY", dx, dx), g.math("MULTIPLY", dy, dy))), .08, .5, 1, 0)), 0.0 if look == "day" else 1.0)
            body = g.mix(glow, body, tuple(1.6 * t for t in srgb(lit))); col = g.mix(g.range(g.math("SUBTRACT", top, y), -.008, .008, 0, 1), col, body)
        trees = g.math("ADD", -.30, g.math("MULTIPLY", g.noise(g.vec(g.math("MULTIPLY", x, 3.0), 0.0, 3.0 + seed), 1.0, 5, .62), .45)); col = g.mix(g.range(g.math("SUBTRACT", trees, y), -.03, .03, 0, .93), col, srgb({"day": "#66745a"}.get(look, "#17140f")))
    if side_deg is not None:                                        # its front edge catches more light than the rest
        for k, off in ((.62, 0), (.36, 4.5)): col = g.mix(g.range(g.math("SUBTRACT", x, math.radians(side_deg + off) * 2.4), -.01, .01, 0, 1), col, tuple(t * k for t in srgb(side)))
    g.principled(color=(0, 0, 0), rough=1.0, spec=0.0, emit=col, emit_strength=units.radiance(nits))


def sheer(g, color="#f2efe8", opacity=0.55, thread_mm=1.0, **_):
    """Voile curtain: part of the light passes straight through, part is scattered through the cloth."""
    c = srgb(color); w = _weave(g, thread_mm)
    d = g.node("BsdfDiffuse", {"Color": c, "Normal": g.bump(w, 0.0002)}).outputs[0]
    t = g.node("BsdfTranslucent", {"Color": c}).outputs[0]
    cloth = g.node("MixShader", {0: 0.5, 1: d, 2: t}).outputs[0]
    g.surface(g.node("MixShader", {0: opacity, 1: g.node("BsdfTransparent").outputs[0], 2: cloth}).outputs[0])


def glass(g, tint="#f4faf8", rough=0.0, **_):
    """Window pane / picture glass. Transparent + Fresnel reflection: lets lights shine through without caustic noise."""
    f = g.node("Fresnel", {"IOR": g.range(g.node("NewGeometry").outputs["Backfacing"], 0, 1, 1.5, 1 / 1.5)}).outputs[0]      # the far wall of a jar must not turn into a mirror (Blender flips the index there)
    g.surface(g.node("MixShader", {0: f, 1: g.node("BsdfTransparent", {"Color": srgb(tint)}).outputs[0],
                                   2: g.node("BsdfAnisotropic", {"Color": (1, 1, 1), "Roughness": rough}).outputs[0]}).outputs[0])


def mirror(g, color="#eef0ef", rough=0.01, **_):
    g.principled(color=srgb(color), metal=1.0, rough=rough)


def screen(g, nits=0.0, w=0.6, h=0.35, look="desktop", color="#1a2a4a", rough=.12, dust=0, wiped=(), **_):
    """Display panel: glossy black glass; if nits > 0 it glows with a soft wallpaper gradient and a window-ish block.
    dust 0..1 = grey film with specks; wiped = strokes where a finger took it off: [[x0, y0, x1, y1, width], ..] in metres from the middle of the panel."""
    x, y, _z = g.xyz(g.uv)
    kw = dict(color=(0.006, 0.006, 0.007), rough=rough, spec=0.5)
    if dust:
        film = g.math("MULTIPLY", g.range(g.noise(g.uv, 7, 5, .6), .3, .7, .55, 1.15), g.range(y, -h / 2, h / 2, 1.25, .8)); vo = g.node("TexVoronoi", {"Vector": g.uv, "Scale": 95}); speck = g.math("MULTIPLY", g.range(vo.outputs["Distance"], .05, .12, 1, 0), g.math("GREATER_THAN", g.xyz(vo.outputs["Color"])[0], .8)); px, py, _z = g.xyz(_wander(g, g.uv, .004, 28, 2.2, 3))
        for x0, y0, x1, y1, wd in wiped:      # distance to each stroke
            dx, dy = x1 - x0, y1 - y0; L = dx * dx + dy * dy or 1e-9; ax, ay = g.math("SUBTRACT", px, x0), g.math("SUBTRACT", py, y0); t = g.range(g.math("ADD", g.math("MULTIPLY", ax, dx / L), g.math("MULTIPLY", ay, dy / L)), 0, 1, 0, 1); d = g.math("SQRT", g.math("ADD", g.math("POWER", g.math("SUBTRACT", ax, g.math("MULTIPLY", t, dx)), 2.0), g.math("POWER", g.math("SUBTRACT", ay, g.math("MULTIPLY", t, dy)), 2.0)))
            film = g.math("MULTIPLY", film, g.range(d, wd * .35, wd * .62, .12, 1))
        kw.update(color=g.mix(g.math("MULTIPLY", g.math("ADD", film, g.math("MULTIPLY", speck, 1.2)), .055 * dust), kw["color"], (.55, .50, .44)), rough=g.math("ADD", rough, g.math("MULTIPLY", film, .16 * dust)))
    if nits > 0:
        t = g.math("ADD", g.math("DIVIDE", x, w), g.math("MULTIPLY", g.noise(g.uv, 3.0, 2, .5), .6))
        col = g.mix(g.range(t, 0, 1.6, 0, 1), srgb(color), srgb("#d98a5b"))
        if look == "desktop":
            inx = g.math("LESS_THAN", g.math("ABSOLUTE", g.math("ADD", x, w * .12)), w * .28)
            iny = g.math("LESS_THAN", g.math("ABSOLUTE", g.math("SUBTRACT", y, h * .04)), h * .32)
            row = g.math("DIVIDE", y, h / 34); no = g.math("FLOOR", row); rnd = []      # lines of "code": each with its own indent, length and colour, broken into words; nothing to read
            for k in (3.1, 8.7, 5.9): wn = g.node("TexWhiteNoise", noise_dimensions="1D"); g.set(wn.inputs["W"], g.math("ADD", no, k)); rnd.append(wn.outputs[0])
            a = g.math("ADD", -w * .38, g.math("MULTIPLY", g.math("FLOOR", g.math("MULTIPLY", rnd[0], 4)), w * .025)); b = g.math("ADD", a, g.math("MULTIPLY", g.math("POWER", rnd[1], 1.6), w * .42))
            text = g.math("MULTIPLY", g.math("LESS_THAN", g.math("FRACT", row), .36), g.math("MULTIPLY", g.math("GREATER_THAN", x, a), g.math("LESS_THAN", x, b))); words = g.node("TexWhiteNoise", noise_dimensions="2D"); g.set(words.inputs["Vector"], g.vec(g.math("FLOOR", g.math("DIVIDE", x, w * .016)), no)); text = g.math("MULTIPLY", text, g.math("GREATER_THAN", words.outputs[0], .2))
            ink = g.mix(g.math("GREATER_THAN", rnd[2], .62), g.mix(g.math("GREATER_THAN", rnd[2], .3), srgb("#8fa3bd"), srgb("#7fae86")), srgb("#c79a6b")); col = g.mix(g.math("MULTIPLY", inx, iny), col, g.mix(text, srgb("#1d1f24"), ink))
        kw.update(emit=col, emit_strength=units.radiance(nits))
    g.principled(**kw)


def emitter(g, nits=2000.0, kelvin=5000, base=.8, **_):
    """A lamp's visible diffuser: white plastic when off. The light itself comes from a Blender light next to it (see scene.py)."""
    g.principled(color=(base, base, base * .98), rough=.4, emit=cct(kelvin), emit_strength=units.radiance(nits))


def skin(g, color="#a9785a", **_):
    v = g.range(g.noise(g.uv, 18, 4, .6), .3, .7, .95, 1.05)
    col = g.node("HueSaturation", {"Color": srgb(color), "Value": v}).outputs[0]
    g.principled(color=col, rough=0.5, spec=0.4, sss=0.12, sss_scale=0.006, normal=g.bump(g.noise(g.uv, 420, 3, .6), 0.00006))


def hair(g, color="#17120f", **_):
    s = g.noise(g.scale(g.uv, (240, 12, 1)), 1.0, 4, .6)
    g.principled(color=srgb(color), rough=g.range(s, .3, .7, .55, .8), normal=g.bump(s, 0.002), spec=.2)


def leaf(g, color="#3f6b35", **_):
    v = g.noise(g.uv, 30, 3, .5)
    g.principled(color=g.mix(g.range(v, .3, .7, 0, 1), srgb(color), tuple(x * .55 for x in srgb(color))), rough=.45, spec=.45)


def art(g, w=0.4, h=0.55, a="#d9c7a8", b="#b1512f", c="#27424c", rough=.6, blocks=0, **_):
    """Abstract poster: a few flat shapes, so frames read as pictures without using any real image."""
    x, y, _z = g.xyz(g.uv)
    r = g.math("SQRT", g.math("ADD", g.math("POWER", g.math("SUBTRACT", x, w * .08), 2.0), g.math("POWER", g.math("SUBTRACT", y, h * .13), 2.0)))
    col = g.mix(g.math("LESS_THAN", r, w * .24), srgb(a), srgb(b))
    hill = g.math("ADD", g.math("MULTIPLY", g.math("SINE", g.math("MULTIPLY", x, 11.0)), h * .06), -h * .14)
    col = g.mix(g.math("LESS_THAN", y, hill), col, srgb(c))
    if blocks:                                                      # flat coloured rectangles and a disc instead of a landscape: the cover of a school notebook
        col = srgb(a); box = lambda x0, y0, x1, y1: g.math("MULTIPLY", g.math("LESS_THAN", g.math("ABSOLUTE", g.math("SUBTRACT", x, w * (x0 + x1) / 2)), w * (x1 - x0) / 2), g.math("LESS_THAN", g.math("ABSOLUTE", g.math("SUBTRACT", y, h * (y0 + y1) / 2)), h * (y1 - y0) / 2))
        for k, q in ((g.math("GREATER_THAN", g.math("ADD", y, g.math("MULTIPLY", x, .8)), h * .10), srgb(b)), (box(-.5, -.5, .5, -.40), srgb(c)), (box(-.28, -.34, .30, -.02), (.02, .22, .62)), (box(-.22, -.34, .10, -.20), (.75, .52, .03)), (box(-.04, .10, .34, .40), (.75, .50, .03)), (box(.06, .24, .24, .40), (.03, .16, .20)), (g.math("LESS_THAN", g.math("SQRT", g.math("ADD", g.math("POWER", g.math("SUBTRACT", x, w * .04), 2.0), g.math("POWER", y, 2.0))), w * .16), (.62, .06, .03))): col = g.mix(k, col, q)
    g.principled(color=col, rough=rough)


KINDS = {f.__name__: f for f in (plaster, wood_planks, laminate, brushed_metal, metal, plastic, paint, fabric, fabric_check, stripes, quilt, leatherette, paper, label, wiremesh,
                                 wicker, perforated, speckle, tiles, patchwork, outside, sheer, glass, mirror, screen, emitter, skin, hair, leaf, art)}
PREVIEW = {"glass": (0.8, .9, .9, .25), "sheer": (.95, .95, .92, .6), "emitter": (1, .95, .8, 1), "mirror": (.8, .85, .9, 1)}


def make(spec, name=None):
    key = json.dumps(spec, sort_keys=True)
    if key in _cache:
        try:
            _cache[key].name; return _cache[key]
        except ReferenceError: pass
    kind = spec["kind"]
    g = Graph(name or spec.get("name") or kind)
    KINDS[kind](g, **{k: v for k, v in spec.items() if k not in ("kind", "name")})
    m = g.mat
    m["rt_spec"] = key
    if kind == "glass": m.surface_render_method = "BLENDED"      # EEVEE: the default dithers, a window pane then looks like static
    m.use_transparent_shadow = kind in ("sheer", "wiremesh")      # on by default and 10x slower in EEVEE (352 -> 38 ms per sample, measured)
    dflt = inspect.signature(KINDS[kind]).parameters; bands = spec.get("bands"); c = spec.get("color") or (bands[0][0] if bands else dflt["color"].default if "color" in dflt else "#888888")
    m.diffuse_color = PREVIEW.get(kind) or (*srgb(c), 1)   # solid-mode viewport colour
    m.roughness = float(spec.get("rough", .5)); m.metallic = 1.0 if kind in ("brushed_metal", "metal", "mirror") else 0.0
    _cache[key] = m
    return m
