"""Procedural PBR materials (no downloads, no image files). Every texture is in METRES via the 'UVMap' that geometry.py
writes, so a 19 cm plank is 19 cm on any object. Colours are sRGB hex or 0..1 sRGB triples; they are linearised here.

    mat = make({"kind": "wood_planks", "color": "#b08a5e"})     # cached by its spec
"""
import json
import bpy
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
                     diffuse_rough="Diffuse Roughness", aniso_rot="Anisotropic Rotation")
        n = self.node("BsdfPrincipled", {names[k]: v for k, v in kw.items()})
        self.surface(n.outputs[0]); return n

    def surface(self, sh):
        self.nt.links.new(sh, self.out.inputs[0])


# ------------------------------------------------------------------------------------------------ materials

def plaster(g, color="#e4dfd3", rough=0.85, mottling=0.025, bump_mm=0.25, **_):
    """Painted wall: roller stipple (~6 mm), faint trowel waviness (~25 cm), +-2.5 % patchy tone, slight sheen spread."""
    c = srgb(color)
    big = g.noise(g.uv, 1.7, 4, 0.55); mid = g.noise(g.uv, 9, 3, 0.6)
    tone = g.math("ADD", g.range(big, .3, .7, -mottling, mottling), g.range(mid, .3, .7, -mottling / 2, mottling / 2))
    col = g.node("HueSaturation", {"Color": c, "Value": g.math("ADD", 1.0, tone)}).outputs[0]
    n = g.bump(g.noise(g.uv, 3.5, 2, 0.5), 0.0015)
    n = g.bump(g.noise(g.uv, 160, 4, 0.65), bump_mm / 1000, normal=n)
    g.principled(color=col, rough=g.range(big, .3, .7, rough - .05, rough + .05), normal=n, spec=0.35)


def _grain(g, v, seed, light, dark, figure=1.0):
    """Wood figure for a board whose grain runs along v.x (metres): long streaks + a few cathedral lines + pores."""
    p = g.scale(v, (1.0, 9.0, 1.0))
    warp = g.noise(p, 0.9, 3, 0.55, 0.4, w=seed)
    rings = g.math("PINGPONG", g.math("MULTIPLY", warp, 9.0), 0.5)
    streak = g.noise(g.scale(v, (1.3, 42.0, 1.0)), 1.0, 6, 0.6, 0.6, w=seed)
    pores = g.noise(g.scale(v, (9.0, 520.0, 1.0)), 1.0, 2, 0.5, w=seed)
    f = g.math("ADD", g.math("MULTIPLY", g.range(rings, 0, .5, 0, 1), 0.38 * figure), g.math("MULTIPLY", g.range(streak, .25, .75, 0, 1), 0.55))
    col = g.mix(f, light, dark)
    col = g.mix(g.math("MULTIPLY", g.range(pores, .56, .72, 0, 1), 0.35), col, tuple(x * 0.45 for x in dark))
    return col, f, pores


def wood_planks(g, color="#b58f63", dark=None, plank_w=0.19, plank_l=1.28, rough=0.42, gap_mm=1.6, variation=0.32, **_):
    """Laminate / parquet floor. u runs along the planks. Every plank gets its own tone and its own piece of grain."""
    li = srgb(color); da = srgb(dark) if dark else tuple(x * k for x, k in zip(li, (.62, .54, .46)))
    x, y, _z = g.xyz(g.uv)       # every row starts at a random place, so the end joints never line up
    row = g.math("FLOOR", g.math("DIVIDE", y, plank_w)); wn = g.node("TexWhiteNoise", noise_dimensions="1D"); g.set(wn.inputs["W"], row)
    uv = g.vec(g.math("ADD", x, g.math("MULTIPLY", wn.outputs[0], plank_l)), y, 0.0)
    b = g.node("TexBrick", {"Vector": uv, "Color1": (0, 0, 0), "Color2": (1, 1, 1), "Mortar": (.5, .5, .5), "Scale": 1.0,
                            "Mortar Size": gap_mm / 1000, "Mortar Smooth": 0.3, "Bias": 0.0, "Brick Width": plank_l,
                            "Row Height": plank_w}, offset=0.0, offset_frequency=1, squash=1.0)
    rnd = g.node("RGBToBW", {0: b.outputs["Color"]}).outputs[0]; gap = b.outputs[1]
    v = g.vec(g.math("ADD", x, g.math("MULTIPLY", rnd, 37.0)), g.math("ADD", y, g.math("MULTIPLY", rnd, 5.3)), 0.0)
    col, f, pores = _grain(g, v, g.math("MULTIPLY", rnd, 11.0), li, da)
    col = g.node("HueSaturation", {"Color": col, "Value": g.range(rnd, 0, 1, 1 - variation, 1 + variation),
                                   "Saturation": g.range(rnd, 0, 1, 1.06, .92)}).outputs[0]
    col = g.mix(g.math("MULTIPLY", gap, .75), col, tuple(x * .18 for x in da))
    n = g.bump(g.math("SUBTRACT", 1.0, gap), 0.0008)
    n = g.bump(g.math("SUBTRACT", 1.0, f), 0.00006, normal=n)
    smudge = g.noise(g.uv, 2.3, 4, 0.6)
    g.principled(color=col, rough=g.math("ADD", g.range(smudge, .3, .7, rough - .07, rough + .07), g.math("MULTIPLY", f, .06)), normal=n, spec=0.45)


def laminate(g, color="#3a2a21", dark=None, rough=0.38, grain="v", figure=1.0, seed=1.7, contrast=0.42, **_):
    """One continuous wood-look sheet (wardrobe door, desk top). grain 'u' or 'v' = which UV axis the grain follows."""
    li = srgb(color); da = srgb(dark) if dark else tuple(x * (1 - contrast) for x in li)
    x, y, _z = g.xyz(g.uv)
    v = g.vec(y, x, 0.0) if grain == "v" else g.uv
    col, f, pores = _grain(g, v, seed, li, da, figure)
    n = g.bump(g.math("SUBTRACT", 1.0, pores), 0.00004)
    g.principled(color=col, rough=g.math("ADD", rough, g.math("MULTIPLY", f, .1)), normal=n, spec=0.45)


def brushed_metal(g, color="#c8c9cc", rough=0.28, grain="u", **_):
    s = (3.0, 900.0, 1.0) if grain == "u" else (900.0, 3.0, 1.0)
    streak = g.noise(g.scale(g.uv, s), 1.0, 3, 0.6)
    g.principled(color=srgb(color), metal=1.0, rough=g.range(streak, .3, .7, rough - .08, rough + .12), aniso=0.6,
                 normal=g.bump(streak, 0.00002))


def plastic(g, color="#1b1c1e", rough=0.42, texture=True, coat=0.0, **_):
    kw = {}
    if texture: kw["normal"] = g.bump(g.noise(g.uv, 900, 2, 0.5), 0.00003)
    g.principled(color=srgb(color), rough=rough, spec=0.5, coat=coat, coat_rough=0.08, **kw)


def paint(g, color="#ffffff", rough=0.45, **_):
    g.principled(color=srgb(color), rough=rough, normal=g.bump(g.noise(g.uv, 60, 3, 0.5), 0.00008))


def _weave(g, thread_mm):
    """Plain weave height field: over-under threads."""
    k = 3.14159 / (thread_mm / 1000)
    x, y, _z = g.xyz(g.uv)
    a = g.math("MULTIPLY", g.math("SINE", g.math("MULTIPLY", x, k)), g.math("SINE", g.math("MULTIPLY", y, k)))
    return g.range(a, -1, 1, 0, 1)


def fabric(g, color="#6b7684", rough=0.95, thread_mm=1.6, sheen=0.25, mottling=0.06, bump_mm=0.35, **_):
    c = srgb(color); w = _weave(g, thread_mm)
    n = g.bump(w, bump_mm / 1000); n = g.bump(g.noise(g.uv, 7, 3, .5), 0.003, normal=n)
    v = g.range(g.noise(g.uv, 14, 4, .6), .3, .7, 1 - mottling, 1 + mottling)
    col = g.node("HueSaturation", {"Color": c, "Value": g.math("MULTIPLY", v, g.range(w, 0, 1, .82, 1.08))}).outputs[0]
    g.principled(color=col, rough=rough, sheen=sheen, sheen_rough=0.5, normal=n, spec=0.2)


def fabric_check(g, color="#e9e4da", stripe="#33485f", check_m=0.055, rough=0.95, thread_mm=1.4, stripe2=None, **_):
    """Gingham / tartan: warp and weft stripes multiply where they cross, so there are three tones like the real thing."""
    a = srgb(color); b = srgb(stripe); x, y, _z = g.xyz(g.uv)

    def band(t):
        return g.math("LESS_THAN", g.math("FRACT", g.math("DIVIDE", t, check_m * 2)), 0.5)
    w = _weave(g, thread_mm)
    f = g.math("MULTIPLY", g.math("ADD", band(x), band(y)), 0.5)
    col = g.mix(f, a, b)
    if stripe2:   # thin tartan line in the middle of every other band
        def line(t): return g.math("LESS_THAN", g.math("ABSOLUTE", g.math("SUBTRACT", g.math("FRACT", g.math("DIVIDE", t, check_m * 4)), .5)), 0.02)
        col = g.mix(g.math("MULTIPLY", g.math("MAXIMUM", line(x), line(y)), .8), col, srgb(stripe2))
    col = g.node("HueSaturation", {"Color": col, "Value": g.range(w, 0, 1, .84, 1.06)}).outputs[0]
    n = g.bump(w, 0.0003); n = g.bump(g.noise(g.uv, 6, 3, .5), 0.004, normal=n)
    g.principled(color=col, rough=rough, sheen=0.2, sheen_rough=0.5, normal=n, spec=0.2)


def sheer(g, color="#f2efe8", opacity=0.55, thread_mm=1.0, **_):
    """Voile curtain: part of the light passes straight through, part is scattered through the cloth."""
    c = srgb(color); w = _weave(g, thread_mm)
    d = g.node("BsdfDiffuse", {"Color": c, "Normal": g.bump(w, 0.0002)}).outputs[0]
    t = g.node("BsdfTranslucent", {"Color": c}).outputs[0]
    cloth = g.node("MixShader", {0: 0.5, 1: d, 2: t}).outputs[0]
    g.surface(g.node("MixShader", {0: opacity, 1: g.node("BsdfTransparent").outputs[0], 2: cloth}).outputs[0])


def glass(g, tint="#f4faf8", rough=0.0, **_):
    """Window pane / picture glass. Transparent + Fresnel reflection: lets lights shine through without caustic noise."""
    f = g.node("Fresnel", {"IOR": 1.5}).outputs[0]
    g.surface(g.node("MixShader", {0: f, 1: g.node("BsdfTransparent", {"Color": srgb(tint)}).outputs[0],
                                   2: g.node("BsdfAnisotropic", {"Color": (1, 1, 1), "Roughness": rough}).outputs[0]}).outputs[0])


def mirror(g, color="#eef0ef", rough=0.01, **_):
    g.principled(color=srgb(color), metal=1.0, rough=rough)


def screen(g, nits=0.0, w=0.6, h=0.35, look="desktop", color="#1a2a4a", **_):
    """Display panel: glossy black glass; if nits > 0 it glows with a soft wallpaper gradient and a window-ish block."""
    x, y, _z = g.xyz(g.uv)
    kw = dict(color=(0.006, 0.006, 0.007), rough=0.12, spec=0.5)
    if nits > 0:
        t = g.math("ADD", g.math("DIVIDE", x, w), g.math("MULTIPLY", g.noise(g.uv, 3.0, 2, .5), .6))
        col = g.mix(g.range(t, 0, 1.6, 0, 1), srgb(color), srgb("#d98a5b"))
        if look == "desktop":
            inx = g.math("LESS_THAN", g.math("ABSOLUTE", g.math("ADD", x, w * .12)), w * .28)
            iny = g.math("LESS_THAN", g.math("ABSOLUTE", g.math("SUBTRACT", y, h * .04)), h * .32)
            rows = g.math("LESS_THAN", g.math("FRACT", g.math("DIVIDE", y, .012)), .45)
            text = g.math("MULTIPLY", rows, g.math("GREATER_THAN", g.noise(g.scale(g.uv, (60, 83, 1)), 1.0, 0, .5), .47))
            col = g.mix(g.math("MULTIPLY", inx, iny), col, g.mix(text, srgb("#1d1f24"), srgb("#aab4c4")))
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


def art(g, w=0.4, h=0.55, a="#d9c7a8", b="#b1512f", c="#27424c", **_):
    """Abstract poster: a few flat shapes, so frames read as pictures without using any real image."""
    x, y, _z = g.xyz(g.uv)
    r = g.math("SQRT", g.math("ADD", g.math("POWER", g.math("SUBTRACT", x, w * .08), 2.0), g.math("POWER", g.math("SUBTRACT", y, h * .13), 2.0)))
    col = g.mix(g.math("LESS_THAN", r, w * .24), srgb(a), srgb(b))
    hill = g.math("ADD", g.math("MULTIPLY", g.math("SINE", g.math("MULTIPLY", x, 11.0)), h * .06), -h * .14)
    col = g.mix(g.math("LESS_THAN", y, hill), col, srgb(c))
    g.principled(color=col, rough=.6)


KINDS = {f.__name__: f for f in (plaster, wood_planks, laminate, brushed_metal, plastic, paint, fabric, fabric_check, sheer,
                                 glass, mirror, screen, emitter, skin, hair, leaf, art)}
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
    m.use_transparent_shadow = kind == "sheer"      # on by default and 10x slower in EEVEE (352 -> 38 ms per sample, measured)
    m.diffuse_color = PREVIEW.get(kind) or (*srgb(spec.get("color", "#888888")), 1)   # solid-mode viewport colour
    m.roughness = float(spec.get("rough", .5)); m.metallic = 1.0 if kind in ("brushed_metal", "mirror") else 0.0
    _cache[key] = m
    return m
