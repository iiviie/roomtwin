"""Everything that is not furniture: electronics, clutter, curtains, wall fixtures, cables, loaded meshes. Same rules as furniture.py."""
import json, math, os, random
import bpy, bmesh
import numpy as np
from mathutils import Matrix, Vector
from .mesh import Mesh, curve, fbm, mat as M, rounded_rect, rx, ry, rz
from .furniture import BLACK, DARK, STEEL, WHITE, blob
from . import small


def face_quad(m, w, h, y, z0, mat, M4=None):
    """A flat picture facing the front, centred on x, UV origin in its middle (screens, art)."""
    b = bmesh.new(); lay = b.loops.layers.uv.new("UVMap"); q = ((-w / 2, 0), (w / 2, 0), (w / 2, h), (-w / 2, h)); f = b.faces.new([b.verts.new((x, y, z0 + z)) for x, z in q])
    for l, (x, z) in zip(f.loops, q): l[lay].uv = (x, z - h / 2)
    m._add(b, mat, M4, uv="keep", smooth=False)


# ------------------------------------------------------------------------------------------------ electronics

def monitor(name, size=(.61, .46, .2), nits=0.0, look="desktop", panel_h=None, stand="center", bezel=.008, lean_deg=0, feet_x=.32, dust=0, wiped=(), **_):
    """lean_deg tips the panel back, the foot stays flat. stand: "center" (foot and neck), "feet" (two splayed feet, like a TV), "none" (on the wall). panel_h defaults to 16:9. dust, wiped: see the material "screen"."""
    w, h, d = size; m = Mesh(name); sh = min(panel_h or w * 9 / 16, h - (0 if stand == "none" else .02)); z0 = h - sh; T = Matrix.Translation((0, 0, z0)) @ Matrix.Rotation(math.radians(-lean_deg), 4, "X")
    q = Mesh("_"); q.slab(w, sh, .012, (0, 0, 0), DARK, r=.005, edge=.002); q.slab(w * .82, sh * .72, .028, (0, -sh * .06, -.028), DARK, r=.03, edge=.012)      # built lying down, face up
    m.join(q, T @ Matrix.Translation((0, 0, sh / 2)) @ Matrix.Rotation(math.radians(90), 4, "X"))
    face_quad(m, w - 2 * bezel, sh - bezel * 2.6, -.0126, bezel * 1.7, {"kind": "screen", "nits": nits, "w": w - 2 * bezel, "h": sh - 2.6 * bezel, "look": look, **({"dust": dust, "wiped": [list(q) for q in wiped]} if dust else {})}, T)
    if stand == "center": m.box((.05, .02, z0 + .12), (0, .032, 0), STEEL, bevel=.004); m.slab(.24, d, .008, (0, .02, 0), STEEL, r=.02, edge=.002)
    elif stand == "feet":
        for s in (-1, 1):
            x = s * w * feet_x; m.tube(curve([(x, .006, z0 + .03), (x, .0, z0 * .75), (x + s * .012, -d * .30, .012), (x + s * .014, -d * .5, .005)], 6), [.007] * 12 + [.0055] * 7, DARK, seg=10); m.tube(curve([(x, .008, z0 + .02), (x, .012, z0 * .7), (x + s * .01, d * .3, .012), (x + s * .012, d * .5, .005)], 6), [.007] * 12 + [.0055] * 7, DARK, seg=10)
    return m.finish()


def laptop(name, size=(.31, .22, .22), nits=0.0, open_deg=105, mat=None, emblem=False, **_):
    """emblem: a small dark glossy mark in the middle of the lid. size = width, height when open, depth. open_deg 0 = closed (then it is a 16 mm slab), 105 = in use."""
    w, h, d = size; m = Mesh(name); al = M(mat, {"kind": "brushed_metal", "color": "#8d8f93", "rough": .42}); closed = open_deg < 5; b = .0105
    m.slab(w, d, b, (0, 0, .001), al, r=.012, edge=.0025, bottom_edge=.004)
    for sx in (-1, 1): m.box((w * .6, .008, .0012), (0, sx * d * .36, 0), BLACK, bevel=.0004)
    if closed and emblem: m.slab(d * .13, d * .15, .0002, (0, 0, b + .0066), {"kind": "plastic", "color": "#1b1a1a", "rough": .12}, r=d * .06, edge=0)
    if closed: m.slab(w, d, .0048, (0, 0, b + .0018), al, r=.012, edge=.0016, bottom_edge=.0006); m.slab(w - .006, d - .006, .002, (0, 0, b + .0005), BLACK, r=.010, edge=0); return m.finish()
    m.slab(w * .88, d * .44, .0007, (0, d * .15, b + .0007), BLACK, r=.004, edge=.0003)
    for r in range(5):
        for c in range(14): m.box((w * .88 / 14 - .003, d * .44 / 5 - .003, .0010), ((c - 6.5) * w * .88 / 14, d * .15 + (r - 2) * d * .44 / 5, b + .0011), DARK, bevel=.0004, segments=1)
    m.slab(w * .42, d * .30, .0004, (0, -d * .29, b + .0008), {**al, "rough": .3}, r=.006, edge=.0002)
    P = Matrix.Translation((0, d / 2 - .003, b + .001)) @ Matrix.Rotation(math.radians(-(open_deg - 90)), 4, "X"); q = Mesh("_"); q.slab(w, d, .0048, (0, 0, 0), al, r=.012, edge=.0016)      # lid stands on the hinge line
    m.join(q, P @ Matrix.Translation((0, .0048, d / 2)) @ Matrix.Rotation(math.radians(90), 4, "X"))
    face_quad(m, w - .012, d - .016, -.0003, .009, {"kind": "screen", "nits": nits, "w": w - .012, "h": d - .016}, P)
    return m.finish()


def blend_hex(a, b, k):
    """Colour between two "#rrggbb"."""
    p, q = ([int(c.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)] for c in (a, b)); return "#" + "".join(f"{round(x + (y - x) * k):02x}" for x, y in zip(p, q))


def suitcase(name, size, mat=None, open_deg=0.0, ribs="diamond", wheels="left", pose=None, lying=None, inside=None, lid_shift=(0, 0), lid_turn=0, stickers=(), **_):
    """ribs: "diamond", "dashes", "lines", "facets" (a shell pressed into shallow slanting facets with pale worn lines) or "none". stickers = [["lid" | "base" | "lid_end" | "base_end", place along that side from its middle, height on the shell, width, height, turn in degrees], ..].
    lid_shift, lid_turn: a case that was only dropped shut: how far the upper shell lies to the right and back, and how many degrees it is turned. Hard-shell case. pose "flat": lies on one shell, w = its long side, wheels at the "left" or "right" end, h = both shells;
    "upright": stands on its wheels (what is lower than wide lies), size = [short side, tall side, thickness]. open_deg lifts the upper shell, opening at the front."""
    w, h, d = size; up = pose == "upright" if pose else not (h < w if lying is None else lying); m = Mesh(name)
    if up: w, h, d = h, d, w                                     # built flat, turned at the end
    sh = M(mat, {"kind": "plastic", "color": "#1f7d86", "rough": .38}); wr = .022; L = w - .03; gap = .006; t = (h - gap) / 2; a = math.radians(open_deg); t -= (d - .02) * math.sin(a) / 2 if open_deg else 0; x0 = .015 * (1 if wheels == "left" else -1); D = d - .012
    prof = lambda t, flip: [(0, 0), (0, t * .45), (.002, t * .62), (.010, t * .82), (.024, t * .95), (.042, t)] if not flip else [(.042, 0), (.024, t * .05), (.010, t * .18), (.002, t * .38), (0, t * .55), (0, t)]
    out = lambda i: rounded_rect(L - 2 * i, D - 2 * i, max(.004, .055 - i), 8); lining = M(inside, {"kind": "fabric", "color": "#1a1a1d"})

    def ridges(top, T):                                           # embossed lines on the big face
        z = t if top else 0; s = 1 if top else -1; k = L / 2 - .07; e = D / 2 - .07; R = []
        if ribs == "diamond":
            n = max(2, round(L / .2)); xs = [-k + 2 * k * i / n for i in range(n + 1)]
            for i in range(n): R += [[(xs[i], -e, z), (xs[i + 1], e, z)], [(xs[i], e, z), (xs[i + 1], -e, z)]]
        elif ribs == "dashes":                                      # short pieces of the same zigzag
            n = max(2, round(L / .17)); xs = [-k + 2 * k * i / n for i in range(n + 1)]
            for i in range(n):
                for (ax, ay), (bx, by) in ((((xs[i], -e)), ((xs[i + 1], e))), (((xs[i], e)), ((xs[i + 1], -e)))): R += [[(ax + (bx - ax) * u, ay + (by - ay) * u, z), (ax + (bx - ax) * v, ay + (by - ay) * v, z)] for u, v in ((.04, .30), (.62, .92))]
        elif ribs == "facets":                                      # upside-down Vs in two broken strokes, over folds of the shell a few millimetres deep
            p = L * .41; X, Y = L / 2 - .045, D / 2 - .045; tri = lambda q: abs(2 * (q - math.floor(q + .5)))
            for c in (-.54 * L, -.13 * L, .28 * L):
                for q in (-1, 1): R += [[(c + q * p * .55 * a, Y * (.92 - 1.84 * a), z + s * .0035) for a in f] for f in ((.05, .20, .37), (.54, .75, .97)) if all(abs(c + q * p * .55 * a) < X for a in f)]
            if not top and not up: R = []                            # it lies on that face
            def fold(i, j, X=X, Y=Y):
                x, y = (2 * i - 1) * X, (2 * j - 1) * Y; e = min(1, min(X - abs(x), Y - abs(y)) / .03); return T @ Vector((x * s, y, z + s * (-.0006 + e * (.0014 + .0042 * tri((x + y * .62) / p) + .0016 * tri((x - y * .62) / p + .3)))))
            if top or up: m.grid(fold, 72, 50, sh)
        elif ribs == "lines": R = [[(-k, y, z), (k, y, z)] for y in (e * (2 * i / 6 - 1) for i in range(7))]
        worn = {**sh, "color": blend_hex(sh.get("color", "#1f7d86"), "#c9c6bd", .22)} if ribs == "facets" else sh
        for l in R: m.tube([T @ Vector(p) for p in l], {"dashes": .0026, "facets": .0017}.get(ribs, .0032), worn, seg=8)
        if ribs == "facets": m.tube([T @ Vector((*p, t * (.50 if top else .42))) for p in out(-.0002)], .0016, worn, seg=6, closed=True)      # the pressed line all round each shell
    I = Matrix.Translation((x0, 0, 0)); m.loft(out, prof(t, True), (x0, 0, 0), sh); ridges(False, I)
    hinge = Matrix.Translation((x0, D / 2, t + gap)) @ Matrix.Rotation(-a, 4, "X") @ Matrix.Translation((lid_shift[0], -D / 2 + lid_shift[1], 0)) @ Matrix.Rotation(math.radians(lid_turn), 4, "Z"); b = Mesh("_"); b.loft(out, prof(t, False), mat=sh); m.join(b, hinge); ridges(True, hinge)
    for T, z in ((I, t - .010), (hinge, -.001)):                    # black rim with the zip on both shells, dark lining inside
        q = Mesh("_"); q.loft(lambda i: rounded_rect(L + .004 - 2 * i, D + .004 - 2 * i, .057 - i, 8), [(0, 0), (-.001, .002), (-.001, .009), (0, .011)], (0, 0, z), BLACK); m.join(q, T)
    if open_deg: q = Mesh("_"); q.pillow(L * .9, D * .86, .05 + D * math.sin(a) * .9, (0, .02, t + .012), lining, seed=4.0); m.join(q, I)
    s = -1 if wheels == "left" else 1
    for z0 in (.03, h - D * 0 - .035 if not open_deg else 2 * t + gap - .03):
        for y in (-1, 1): c = (s * (w / 2 - wr), y * (D / 2 - .05), z0); [m.cyl(wr, .011, (c[0], c[1] + q * .008 - .0055, c[2]), BLACK, seg=24, rot=rx(-90)) for q in (-1, 1)]; m.slab(.035, .032, .04, (c[0] - s * .008, c[1], c[2] - .02), DARK, r=.008, edge=.004)
    m.tube(curve([(x0 - .08, -D / 2 + .002, t - .03), (x0 - .07, -D / 2 - .012, t - .03), (x0 + .07, -D / 2 - .012, t - .03), (x0 + .08, -D / 2 + .002, t - .03)], 5), .007, BLACK, seg=12)
    m.slab(.098, .032, .008, (x0 + L * .33 * -s, -D / 2 + .001, t - .034), DARK, r=.007, edge=.002, rot=rx(90)); [m.cyl(.0032, .009, (x0 + L * .33 * -s + q * .013, -D / 2 - .001, t - .034), {"kind": "plastic", "color": "#8c8c8e", "rough": .4}, seg=12, rot=rx(90)) for q in (0, 1, 2)]
    for k, (where, a0, z0, sw, sh_, *turn) in enumerate(stickers):
        T = (hinge if where.startswith("lid") else I) @ (Matrix.Translation((-s * (L / 2 + .0006), a0, z0)) @ Matrix.Rotation(math.radians(-90 * s if s < 0 else 90), 4, "Z") if where.endswith("end") else Matrix.Translation((a0, -D / 2 - .0006, z0))) @ Matrix.Rotation(math.radians(turn[0] if turn else 0), 4, "Y")
        m.grid(lambda i, j: T @ Vector(((i - .5) * sw, 0, (j - .5) * sh_)), 1, 1, {"kind": "label", "color": "#e9e6de", "ink": "#3a3a3c", "w": sw, "h": sh_, "seed": 5 + k}, size_uv=(sw, sh_))
    if up: q = -s; m.turn(Matrix(((0, 1, 0, 0), (0, 0, q, -q * h / 2), (q, 0, 0, w / 2), (0, 0, 0, 1))))      # wheels down, one big face to the front
    return m.finish()


def purifier(name, size, mat=None, radius=.035, grille="front", vents=True, holes_to=.78, label=False, **_):
    """label: a grey rating plate low on the back, and the seam of the removable front. Rounded tower with drilled dots that thin out towards the top. grille: "front", "back", "both", "sides", "none"."""
    w, h, d = size; m = Mesh(name); body = M(mat, {"kind": "plastic", "color": "#ecebe6", "rough": .42}); r = min(radius, w * .3, d * .3)
    m.slab(w - .008, d - .008, .012, (0, 0, 0), BLACK, r=r, edge=.002); m.slab(w, d, h - .006, (0, 0, .006), body, r=r, edge=.012, bottom_edge=.006, edge_seg=5)
    pf = {"kind": "perforated", "color": body.get("color", "#ecebe6"), "y0": h * .35, "y1": h * holes_to}
    for g, W, D, R in (("front", w, d, 0), ("back", w, d, 180), ("side_l", d, w, -90), ("side_r", d, w, 90)):
        if grille == "none" or not (grille in (g, "both") and not g.startswith("side") or grille == "sides" and g.startswith("side")): continue
        q = Mesh("_"); face_quad(q, W - 2 * r - .004, h * .8 - .03, -D / 2 - .0006, .03, pf)
        for f in q.bm.faces:                                       # UV y = height above the floor
            for l in f.loops: l[q.uv].uv = (l.vert.co.x, l.vert.co.z)
        m.join(q, Matrix.Rotation(math.radians(R), 4, "Z"))
    if label:
        m.box((.052, .0006, .046), (-w / 2 + r + .034, d / 2 + .0001, .035), {"kind": "paint", "color": "#a39a8c", "rough": .5}, bevel=0); g = {"kind": "plastic", "color": "#8d8a82", "rough": .6}
        for s in (-1, 1): m.box((.0008, .0022, h - .05), (s * (w / 2), -d * .14, .022), g, bevel=0)
    if vents == "full":                                            # one dark opening over nearly the whole top, bridged by thin ribs, with a smooth panel at the back
        g = {"kind": "plastic", "color": "#c9c7c0", "rough": .4}; W, D = w - .022, d - .022; m.slab(W, D, .0016, (0, 0, h - .0006), BLACK, r=max(.004, r - .011), edge=.0006); long = w >= d; A, B = (W, D) if long else (D, W); n = max(4, round(A * .78 / .0105))
        for k in range(n): t = -A / 2 + .008 + (A * .80 - .010) * k / (n - 1); b = B - 2 * max(0, (r - .011) - (t + A / 2)) * .8; m.box((.0036, b, .0042) if long else (b, .0036, .0042), (t, 0, h - .0012) if long else (0, t, h - .0012), g, bevel=.0012)
        q = A * .17; m.slab(*((q, B) if long else (B, q)), .0036, (A / 2 - q / 2, 0, h - .0006) if long else (0, A / 2 - q / 2, h - .0006), g, r=.010, edge=.001)
    elif vents:                                                    # slots along both short edges of the top, panel in the middle
        n = 13; long = w >= d; A = (w if long else d) / 2 - .045; B = (d if long else w)
        for s in (-1, 1):
            for k in range(n): t = (k / (n - 1) - .5) * (B - 2 * r - .02); m.box((.055, .0052, .003) if long else (.0052, .055, .003), (s * A, t, h - .0022) if long else (t, s * A, h - .0022), BLACK, bevel=.001)
        m.slab(*((w * .34, d * .5) if long else (w * .5, d * .34)), .0016, (0, 0, h - .0006), {"kind": "plastic", "color": "#d9d8d3", "rough": .3}, r=.012, edge=.0006); m.cyl(.007, .001, (0, -d * .12, h + .0008), {"kind": "plastic", "color": "#8b8c8e"}, seg=20)
    return m.finish()


def fan(name, size=(1.1, .4, 1.1), blades=3, blade_w=.135, phase_deg=0, pitch_deg=11, mat=None, blade_mat=None, **_):
    """Ceiling fan: origin at the ceiling, hangs down size[1]. Straight blades; the first one points to the front, turned by phase_deg."""
    w, h, d = size; m = Mesh(name); body = M(mat, {"kind": "paint", "color": "#3a2a24", "rough": .3}); bl = M(blade_mat, {"kind": "laminate", "color": "#4a352a", "grain": "u", "contrast": .35, "rough": .42}); R = w / 2; z = -h
    m.lathe([(.013, -.09), (.05, -.078), (.062, -.03), (.066, 0), (0, 0)][::-1], mat=body); m.cyl(.0125, h - .20, (0, 0, z + .17), body, seg=20); m.lathe([(0, z + .185), (.03, z + .185), (.044, z + .15), (.03, z + .115), (0, z + .115)], mat=body)
    m.lathe([(0, z + .12), (.05, z + .118), (.092, z + .10), (.105, z + .075), (.105, z + .055), (.112, z + .05), (.112, z + .042), (.095, z + .032), (.062, z + .012), (.03, z + .002), (0, z)], mat=body, seg=56)
    m.lathe([(0, z + .0005), (.024, z + .001), (.034, z + .006), (.034, z + .008)], mat=STEEL, seg=40)
    for k in range(blades):
        T = Matrix.Rotation(math.radians(-90 + phase_deg + 360 / blades * k), 4, "Z") @ Matrix.Translation((0, 0, z + .052)); P = T @ Matrix.Rotation(math.radians(pitch_deg), 4, "X"); q = Mesh("_")
        x0 = .19; L = R - x0; q.loft(lambda i: [(x0 + (0 if x < 0 else L) + (i if x < 0 else -i), y * (blade_w / 2 - i) * (.86 if x < 0 else 1)) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))], [(.0015, -.003), (0, -.0015), (0, .0015), (.0015, .003)], mat=bl); m.join(q, P)
        q = Mesh("_"); q.box((.15, .038, .004), (.155, 0, -.0075), body, bevel=.0015); q.box((.06, .085, .004), (.222, 0, -.0075), body, bevel=.0015); [q.blob((.005, .005, .003), (x, y, -.0085), STEEL, seg=10) for x in (.208, .238) for y in (-.028, .028)]; m.join(q, P)
    return m.finish()


# ------------------------------------------------------------------------------------------------ small things

def frame(name, size=(.45, .6, .025), mat=None, art=None, mirror=False, border=None, mount=.05, **_):
    """Picture or mirror. Origin at the bottom centre, back against the wall at y = +d/2. art = colours {"a", "b", "c"} of an abstract print."""
    w, h, d = size; m = Mesh(name); fr = M(mat, {"kind": "laminate", "color": "#1f1a17", "grain": "v"}); t = border or (.03 if mirror else .022)
    for sx in (-1, 1): m.box((t, d, h), (sx * (w - t) / 2, 0, 0), fr, bevel=.002)
    for z in (0, h - t): m.box((w - 2 * t, d, t), (0, 0, z), fr, bevel=.002, uv_rot=True)
    if mirror: m.box((w - 2 * t + .004, .004, h - 2 * t + .004), (0, .002, t - .002), {"kind": "mirror"}, bevel=0); return m.finish()
    m.box((w - 2 * t, .004, h - 2 * t), (0, .006, t), {"kind": "paint", "color": "#f4f1ea", "rough": .8}, bevel=0); a, c = w - 2 * t - 2 * mount, h - 2 * t - 2 * mount
    face_quad(m, a, c, .0035, t + mount, {"kind": "art", "w": a, "h": c, **(art or {})}); return m.finish()


def mug(name, size=(.085, .095, .085), mat=None, **_):
    r = min(size[0], size[2]) / 2; h = size[1]; m = Mesh(name); c = M(mat, {"kind": "paint", "color": "#e8e3d8", "rough": .2})
    m.lathe([(0, 0), (r - .006, 0), (r, .006), (r, h - .002), (r - .0015, h), (r - .004, h - .002), (r - .004, .008), (0, .006)], mat=c)
    m.tube(curve([(r - .002, 0, h * .78), (r + .025, 0, h * .74), (r + .027, 0, h * .32), (r - .002, 0, h * .24)], 7), .0055, c, seg=10); return m.finish()


def plant(name, size=(.45, .9, .45), seed=5, leaves=26, mat=None, pot_mat=None, **_):
    w, h, d = size; m = Mesh(name); R = random.Random(seed); ph = h * .26; pr = w * .27; lf = M(mat, {"kind": "leaf"})
    m.lathe([(0, 0), (pr * .75, 0), (pr * .8, .01), (pr, ph - .01), (pr, ph), (pr - .012, ph), (pr - .016, ph - .03), (0, ph - .035)], mat=M(pot_mat, {"kind": "paint", "color": "#d8d2c6", "rough": .55}))
    m.lathe([(0, ph - .03), (pr - .014, ph - .032)], mat={"kind": "fabric", "color": "#2c2119"})
    for i in range(leaves):
        a = i * 2.399 + R.uniform(-.3, .3); H = ph + (h - ph) * (.35 + .65 * (i + 1) / leaves) * R.uniform(.88, 1); out = w * .5 * R.uniform(.55, 1.0) * (1.15 - .6 * i / leaves)
        dirv = Vector((math.cos(a), math.sin(a), 0)); base = Vector((.02 * math.cos(a), .02 * math.sin(a), ph - .03)); tip = dirv * out + Vector((0, 0, H)); mid = base.lerp(tip, .55) - dirv * out * .28 + Vector((0, 0, .06))
        m.tube(curve([base, mid, tip], 6), .0035, {"kind": "leaf", "color": "#5d7a3f"}, seg=6); L = R.uniform(.13, .2) * min(1.3, w / .45); side = Vector((-dirv.y, dirv.x, 0)); droop = R.uniform(.25, .8)

        def fn(s, t, tip=tip, dirv=dirv, side=side, L=L, droop=droop):
            wd = L * .36 * math.sin(math.pi * min(1, .06 + .94 * s) ** .75) * (2 * t - 1)
            return tip + dirv * (L * s * math.cos(droop * s)) + Vector((0, 0, L * .35 * s - L * droop * s * s)) + side * wd + Vector((0, 0, .22 * abs(wd)))
        m.grid(fn, 10, 6, lf, size_uv=(L, L * .5))
    return m.finish()


# clutter: a small stand-in that reads as the thing. p(m, w, h, d, c, c2, R): c = main colour spec, c2 = second colour, R = random numbers

def _bottle(m, w, h, d, c, c2, R):
    r = min(w, d) / 2; n = h * .72; m.lathe([(0, 0), (r * .9, 0), (r, r * .12), (r, n * .82), (r * .85, n * .93), (r * .42, n * 1.04), (r * .38, h * .86), (0, h * .86)], mat=c); m.lathe([(0, h * .83), (r * .46, h * .83), (r * .46, h - .002), (r * .4, h), (0, h)], mat=c2, seg=28)
    if R.label: m.lathe([(r * 1.006, n * .25), (r * 1.006, n * .7)], mat={"kind": "paper", "color": R.label})


def _flask(m, w, h, d, c, c2, R):
    r = min(w, d) / 2; m.lathe([(0, 0), (r * .96, 0), (r, .004), (r, h * .74), (r * .97, h * .75), (0, h * .75)], mat=c if c.get("kind") in ("brushed_metal", "metal", "paint", "plastic") else {"kind": "brushed_metal", "color": "#b9b2ab", "grain": "v"})
    m.lathe([(0, h * .75), (r * .98, h * .75), (r, h * .76), (r * .98, h * .97), (r * .9, h), (0, h)], mat=c2); m.tube(curve([(r * .95, 0, h * .94), (r * 1.7, 0, h * .93), (r * 1.75, 0, h * .83), (r * .95, 0, h * .79)], 6), r * .16, c2, seg=12)


def _jar(m, w, h, d, c, c2, R):
    r = min(w, d) / 2; m.lathe([(0, 0), (r * .94, 0), (r, .005), (r, h * .72), (r * .93, h * .76), (0, h * .76)], mat=c); m.lathe([(0, h * .74), (r * .98, h * .74), (r * 1.0, h * .76), (r * 1.0, h * .97), (r * .95, h), (0, h)], mat=c2)
    if R.label: m.lathe([(r * 1.006, h * .12), (r * 1.006, h * .66)], mat={"kind": "paper", "color": R.label})


def _can(m, w, h, d, c, c2, R): r = min(w, d) / 2; m.lathe([(0, 0), (r * .8, 0), (r, h * .06), (r, h * .92), (r * .86, h * .985), (r * .86, h), (r * .8, h), (r * .78, h * .97), (0, h * .97)], mat=c)
def _cup(m, w, h, d, c, c2, R): r = min(w, d) / 2; m.lathe([(0, 0), (r * .72, 0), (r * .76, .003), (r, h - .001), (r - .001, h), (r - .003, h - .001), (r * .72, .006), (0, .005)], mat=c)


def _tube(m, w, h, d, c, c2, R):
    """A squeeze tube standing on its cap."""
    r = min(w, max(d, w * .5)) / 2; cap = h * .16; m.lathe([(0, 0), (r * .82, 0), (r * .85, .002), (r * .85, cap), (0, cap)], mat=c2)

    def fn(s, t): a = 2 * math.pi * s; k = t ** 1.5; return (r * math.cos(a) * (1 + .25 * k), r * math.sin(a) * (1 - .96 * k), cap + (h - cap) * t)
    m.grid(fn, 28, 12, c, size_uv=(2 * math.pi * r, h))
    if R.label: m.grid(lambda s, t: Vector(fn(.75 + (s - .5) * .34, .25 + .5 * t)) + Vector((0, -.0004, 0)), 10, 6, {"kind": "label", "color": R.label, "ink": R.ink or "#33343a", "band": R.band, "w": round(2 * r * .95, 4), "h": round((h - cap) * .5, 4), "seed": R.seed}, size_uv=(2 * r * .95, (h - cap) * .5))


def _box(m, w, h, d, c, c2, R): m.box((w, d, h), mat=c, bevel=min(.002, h * .1)); m.box((w * .5, .0006, h * .5), (0, -d / 2 - .0001, h * .25), c2, bevel=0) if h > .02 else m.box((w * .5, d * .4, .0006), (0, 0, h), c2, bevel=0)


def book_at(m, w, d, t, at, c, rot=0.0):
    """A closed book lying flat: cover, page block, spine on the left."""
    T = rz(rot); f = lambda x, y, z: Vector(at) + T @ Vector((x, y, z)); cv = min(.0025, t * .18)
    for z in (0, t - cv): m.box((w, d, cv), f(0, 0, z), c, bevel=cv * .3, rot=T)
    m.box((cv, d, t), f(-w / 2 + cv / 2, 0, 0), c, bevel=cv * .3, rot=T); m.box((w - .006, d - .008, t - 2 * cv), f(.0005, 0, cv), {"kind": "paper", "color": "#ece7da"}, bevel=0, rot=T)


def _book(m, w, h, d, c, c2, R): book_at(m, w, d, h, (0, 0, 0), c)


def _books(m, w, h, d, c, c2, R):
    z = 0; cols = [c, c2] + [{"kind": "paint", "color": k, "rough": .55} for k in ("#31506a", "#b9472f", "#dad3c2", "#3d5a45")]; i = 0
    while z < h - .006: t = min(h - z, R.uniform(.012, .03)); k = R.uniform(.82, 1); book_at(m, w * k, d * k, t, (R.uniform(-.01, .01), R.uniform(-.01, .01), z), cols[i % len(cols)], R.uniform(-9, 9)); z += t + .0002; i += 1


def _papers(m, w, h, d, c, c2, R):
    n = max(3, min(14, int(h / .0012)))
    for i in range(n):
        a, dx, dy = R.uniform(-9, 9), R.uniform(-.012, .012), R.uniform(-.012, .012); z = h * i / n; q = Mesh("_"); q.grid(lambda s, t: ((s - .5) * w * .92, (t - .5) * d * .92, .0004 + .004 * max(0, s + t - 1.5) ** 2 * R.uniform(.9, 1.1)), 6, 6, c, size_uv=(w, d)); m.join(q, Matrix.Translation((dx, dy, z)) @ Matrix.Rotation(math.radians(a), 4, "Z"))


def _pens(m, w, h, d, c, c2, R):
    r = min(w, d) / 2; H = h * .62; m.lathe([(0, 0), (r - .002, 0), (r, .003), (r, H - .001), (r - .001, H), (r - .003, H - .001), (r - .003, .004), (0, .004)], mat=c)
    for k in range(9):
        a = k * 2.4; b = Vector((math.cos(a) * r * .3, math.sin(a) * r * .3, .006)); t = Vector((math.cos(a + .4) * r * .95, math.sin(a + .4) * r * .95, h * R.uniform(.82, 1.0))); m.tube([b, t], .0042, {"kind": "plastic", "color": R.choice(["#1c2f6b", "#17181b", "#b3282d", "#d9d9d6", "#e0a92e", "#2f6d55"]), "rough": .3}, seg=10)


def _headphones(m, w, h, d, c, c2, R):
    """Lying on a table: two big ear cups on their rims, facing each other, and the padded band on its edge in an arch behind them."""
    r = min(h / 2, d * .3); y = -d / 2 + r + .002; x0 = w / 2 - .034
    for s in (-1, 1):
        q = Mesh("_"); q.lathe([(0, .0), (r * .9, .0), (r * .96, .006), (r * .93, .016), (r * .70, .026), (0, .028)], mat=c); q.tube([(r * .66 * math.cos(a), r * .70 * math.sin(a), -.010) for a in (2 * math.pi * k / 40 for k in range(40))], r * .29, c2, seg=16, closed=True); q.lathe([(0, -.0085), (r * .5, -.0085), (r * .7, -.004)], mat={"kind": "fabric", "color": "#0c0c0e", "thread_mm": 1.2})
        m.join(q, Matrix.Translation((s * x0, y, r)) @ Matrix.Rotation(math.radians(8 * s), 4, "Z") @ Matrix.Rotation(math.radians(90 * s), 4, "Y"))
        m.tube(curve([(s * (x0 + .026), y, r), (s * (x0 + .030), y + r * .6, r * .9), (s * (x0 + .024), y + r * 1.25, r * .55)], 6), .006, c, seg=10)      # fork that carries the cup
    P = curve([(-x0 - .022, y + r * .9, r * .62), (-x0 - .012, y + (d - r) * .55, .020), (-x0 * .6, d / 2 - .022, .017), (0, d / 2 - .008, .017), (x0 * .6, d / 2 - .022, .017), (x0 + .012, y + (d - r) * .55, .020), (x0 + .022, y + r * .9, r * .62)], 10); n = len(P) - 1

    def fn(a, b):
        i = min(n - 1, int(a * n)); u = P[i + 1] - P[i]; out = Vector((u.y, -u.x, 0)).normalized(); t = 2 * math.pi * b; e = min(1, 7 * min(a, 1 - a) + .3); return P[i].lerp(P[i + 1], a * n - i) + out * .0065 * math.cos(t) + Vector((0, 0, .0165 * e * math.sin(t)))
    m.grid(fn, n * 2, 20, c2, size_uv=(.4, .08))


def _vase(m, w, h, d, c, c2, R): r = min(w, d) / 2; m.lathe([(0, 0), (r * .55, 0), (r * .62, .004), (r * .95, h * .28), (r, h * .42), (r * .8, h * .62), (r * .42, h * .80), (r * .40, h * .90), (r * .58, h - .002), (r * .55, h), (r * .5, h - .003), (r * .33, h * .88), (0, h * .8)], mat=c, seg=48)


def _basket(m, w, h, d, c, c2, R):
    """Plastic or cane basket: punched sides, solid rim, open top."""
    t = .004; wk = {"kind": "wicker", "color": c.get("color", "#8fae66"), "cell_mm": max(8, h * 80)}
    for sx in (-1, 1): m.box((t, d - .01, h), (sx * (w / 2 - .004), 0, 0), wk, bevel=.001, rot=ry(sx * 5)); m.box((w - .012, t, h), (0, sx * (d / 2 - .004), 0), wk, bevel=.001, rot=rx(-sx * 5))
    m.box((w - .02, d - .02, t), (0, 0, .002), c, bevel=0); k = h * math.sin(math.radians(5)); W, D = w + k, d + k
    for sx in (-1, 1): m.tube([(sx * W / 2, -D / 2, h), (sx * W / 2, D / 2, h)], .005, c, seg=10); m.tube([(-W / 2, sx * D / 2, h), (W / 2, sx * D / 2, h)], .005, c, seg=10)
    m.fit(w, h, d)


def _bowl(m, w, h, d, c, c2, R): r = min(w, d) / 2; m.lathe([(0, 0), (r * .5, 0), (r * .56, .004), (r * .86, h * .5), (r, h - .002), (r - .002, h), (r - .006, h - .003), (r * .82, h * .52), (r * .5, .010), (0, .008)], mat=c, seg=48)
def _plate(m, w, h, d, c, c2, R): r = min(w, d) / 2; m.lathe([(0, 0), (r * .6, 0), (r * .66, .003), (r, h - .001), (r - .001, h), (r * .68, .006), (0, .005)], mat=c, seg=48)
def _mouse(m, w, h, d, c, c2, R): m.blob((w / 2, d / 2, h * .62), (0, 0, h * .38), c, power=2.6, seg=40); m.box((w * .1, d * .16, h * .1), (0, -d * .22, h * .93), c2, bevel=.002); [setattr(v.co, "z", max(0, v.co.z)) for v in m.bm.verts]
def _phone(m, w, h, d, c, c2, R): m.slab(w, d, h, mat=c, r=min(w, d) * .13, edge=h * .3); m.slab(w - .004, d - .004, .0004, (0, 0, h - .0001), {"kind": "screen"}, r=min(w, d) * .12, edge=.0002)
def _tape(m, w, h, d, c, c2, R): r = min(w, d) / 2; m.lathe([(r * .76, .001), (r, .001), (r, h - .001), (r * .76, h - .001), (r * .76, .001)], mat=c, seg=48); m.lathe([(r * .7, 0), (r * .77, 0), (r * .77, h), (r * .7, h), (r * .7, 0)], mat=c2, seg=48)


def _toy(m, w, h, d, c, c2, R):
    """Small round-headed animal figure sitting down (a panda when c is white and c2 black)."""
    k = min(w, d); b = h * .52; m.blob((k * .42, k * .38, b * .56), (0, 0, b * .5), c, seg=32); m.blob((k * .5, k * .44, h * .27), (0, -k * .02, h * .70), c, seg=40)
    for s in (-1, 1): m.blob((k * .13, k * .07, k * .13), (s * k * .34, 0, h * .93), c2, seg=20); m.blob((k * .09, k * .04, k * .11), (s * k * .18, -k * .42, h * .72), c2, seg=16); m.blob((k * .13, k * .13, h * .17), (s * k * .40, -k * .12, h * .38), c2, seg=20, rot=ry(s * 28)); m.blob((k * .14, k * .2, k * .12), (s * k * .24, -k * .28, k * .12), c2, seg=20)
    m.blob((k * .05, k * .03, k * .035), (0, -k * .45, h * .66), c2, seg=12); m.fit(w, h, d)


def _clock(m, w, h, d, c, c2, R):
    r = min(w / 2, h * .42); z = h * .16 + r; T = Matrix.Translation((0, 0, z)) @ Matrix.Rotation(math.radians(90), 4, "X"); q = Mesh("_"); q.lathe([(0, -d / 2), (r * .9, -d / 2), (r, -d * .35), (r, d * .42), (r * .94, d / 2), (r * .88, d / 2), (r * .86, d * .42), (0, d * .42)], mat=c, seg=48); q.lathe([(0, d * .43), (r * .86, d * .43)], mat={"kind": "paint", "color": "#f3f0e6"}); m.join(q, T)
    for a, L in ((50, .5), (-60, .72)): m.box((.0035, .0012, r * L), (0, -d * .44, z), c2, bevel=0, rot=ry(a))
    for s in (-1, 1): m.tube([(s * r * .55, 0, z - r * .75), (s * r * .8, 0, 0)], .004, c, seg=10); m.blob((r * .3, r * .3, r * .22), (s * r * .55, 0, z + r * 1.0), c, seg=20, rot=ry(s * 25))


def _bag(m, w, h, d, c, c2, R):
    """Backpack lying down, straps on top."""
    m.cushion(w, d, h * .85, (0, 0, 0), c, r=min(h * .4, .06), crown=.015, wrinkle=.02, seed=2.2); m.cushion(w * .7, d * .4, h * .25, (0, -d * .22, h * .74), c, r=.03, crown=.01, wrinkle=.012, seed=5.0); [setattr(v.co, "z", max(0, v.co.z)) for v in m.bm.verts]
    for s in (-1, 1): m.tube(curve([(s * w * .2, d * .42, h * .8), (s * w * .34, d * .2, h), (s * w * .36, -d * .1, h * .97), (s * w * .24, -d * .3, h * .8)], 6), .011, c2, seg=8)


def _glass(m, w, h, d, c, c2, R): r = min(w, d) / 2; m.lathe([(0, 0), (r * .8, 0), (r * .84, .003), (r, h - .001), (r - .001, h), (r - .0016, h - .001), (r * .82, .005), (0, .004)], mat={"kind": "glass", "tint": "#eef4f3"})
def _keyboard(m, w, h, d, c, c2, R): m.slab(w, d, h * .55, mat=c, r=.008, edge=.002); [m.box((w / 15 - .003, d / 5 - .003, h * .4), ((i - 6.75) * w / 14.6, (j - 2) * d / 5.3, h * .52), c2, bevel=.0015, segments=1) for i in range(14) for j in range(5)]
def _speaker(m, w, h, d, c, c2, R): m.slab(w, d, h, mat=c, r=min(w, d) * .3, edge=.006); m.join(_quad(w * .7, h * .75, -d / 2 - .0008, h * .1, {"kind": "perforated", "color": c.get("color", "#222222"), "hole": "#050505", "pitch_mm": 4, "y0": 9, "y1": 10}), Matrix())
def _strip(m, w, h, d, c, c2, R): m.slab(w, d, h, mat=c, r=.006, edge=.003); [m.cyl(min(d * .36, .02), .001, (x, 0, h - .0004), c2, seg=20) for x in (-w * .32, 0, w * .32)]


def _coil(m, w, h, d, c, c2, R):
    """A cable dropped in loose loops."""
    P = []
    for k in range(34): a = k * .82; q = .42 + .55 * R.random(); P.append((math.cos(a) * w / 2 * q + R.uniform(-.01, .01), math.sin(a) * d / 2 * q, .003 + h * .8 * R.random() * (k / 34)))
    m.tube(curve(P, 8), .0018, c, seg=7)


def _shoes(m, w, h, d, c, c2, R):
    for s in (-1, 1): m.blob((w * .21, d * .48, h * .42), (s * w * .26, R.uniform(-.01, .01), h * .42), c, power=2.7, seg=32); m.slab(w * .42, d * .97, h * .18, (s * w * .26, 0, 0), c2, r=w * .19, edge=.003)


def _quad(*a): q = Mesh("_"); face_quad(q, *a); return q


PROXIES = {k[1:]: v for k, v in list(globals().items()) if k.startswith("_") and callable(v) and k not in ("_quad",)}
PROXY_LOOK = {                                                      # default colours: (main, second)
    "bottle": ({"kind": "plastic", "color": "#e7e4dc", "rough": .3}, {"kind": "plastic", "color": "#22252b"}), "flask": (STEEL, {"kind": "plastic", "color": "#5a1f4d", "rough": .35}), "jar": ({"kind": "plastic", "color": "#efece4", "rough": .3}, {"kind": "plastic", "color": "#f7f6f2", "rough": .3}),
    "can": ({"kind": "brushed_metal", "color": "#b33f36"}, STEEL), "cup": ({"kind": "paint", "color": "#ece8de", "rough": .25}, WHITE), "tube": ({"kind": "plastic", "color": "#f2f0ea", "rough": .35}, {"kind": "plastic", "color": "#2f5fa8"}), "box": ({"kind": "paint", "color": "#d8d2c4", "rough": .6}, {"kind": "paint", "color": "#3a5f8a", "rough": .6}),
    "book": ({"kind": "paint", "color": "#8fa3b5", "rough": .55}, WHITE), "books": ({"kind": "paint", "color": "#2f4d9a", "rough": .55}, {"kind": "paint", "color": "#e2dccd", "rough": .55}), "papers": ({"kind": "paper", "color": "#f1eee6"}, WHITE), "pens": ({"kind": "plastic", "color": "#1b1c1f"}, BLACK),
    "headphones": ({"kind": "plastic", "color": "#131315", "rough": .35}, {"kind": "leatherette", "color": "#1a1a1c"}), "vase": ({"kind": "paint", "color": "#f0ede5", "rough": .3}, WHITE), "basket": ({"kind": "plastic", "color": "#8fb06a", "rough": .4}, WHITE), "bowl": ({"kind": "plastic", "color": "#151517", "rough": .35}, WHITE), "plate": ({"kind": "paint", "color": "#e9e2cf", "rough": .3}, WHITE),
    "mouse": ({"kind": "plastic", "color": "#eceae5", "rough": .35}, {"kind": "plastic", "color": "#8b8d92"}), "phone": ({"kind": "plastic", "color": "#1b1c1f", "rough": .25}, BLACK), "tape": ({"kind": "plastic", "color": "#dcc79a", "rough": .3}, {"kind": "paint", "color": "#c7a878"}), "toy": ({"kind": "plastic", "color": "#f4f3ef", "rough": .4}, BLACK), "clock": ({"kind": "brushed_metal", "color": "#a9826a"}, BLACK),
    "bag": ({"kind": "fabric", "color": "#2e3b52", "thread_mm": 1.8}, {"kind": "fabric", "color": "#252c3a"}), "glass": (WHITE, WHITE), "keyboard": ({"kind": "plastic", "color": "#26272a"}, {"kind": "plastic", "color": "#34363a"}), "speaker": ({"kind": "plastic", "color": "#232427"}, BLACK), "strip": (WHITE, {"kind": "plastic", "color": "#cfcdc7"}), "coil": ({"kind": "plastic", "color": "#e8e6e0", "rough": .4}, BLACK), "shoes": ({"kind": "fabric", "color": "#3c4048"}, {"kind": "plastic", "color": "#e4e2dc"})}
SHAPES = {"cylinder": "jar", "round": "jar", "bag": "bag", "sheet": "papers", "pen_holder": "pens"}      # plain words -> proxy
PROXIES.update(small.SMALL); PROXY_LOOK.update(small.LOOK); PROXIES["pen_holder"] = PROXIES["pens"]; PROXY_LOOK["pen_holder"] = PROXY_LOOK["pens"]


def clutter(name, size=(.1, .12, .1), proxy=None, shape="box", mat=None, mat2=None, seed=1, label="auto", ink=None, band=None, lie=False, fill=0, drink=None, count=None, ribs=14, soil=True, open_deg=70, tilt_deg=28, art=None, bind="left", crumbs=26, top=None, label_turn=0, pitch=.0048, r_mm=1.7, **_):
    """One small thing. shape = the plain word of whoever read the photo, used when there is no proxy; proxy = one of PROXIES; mat = main colour, mat2 = lid, cap, cushion or label.
    label: colour of the paper label, null = none, "auto" = only bottles have one; ink, band = colours printed on it. lie = tipped over: the top points to the front and the thing rests on its side (size stays that of the standing thing).
    The rest belongs to single proxies, see docs/objects.md."""
    m = Mesh(name); proxy = proxy if proxy in PROXIES else SHAPES.get(proxy or shape, shape if shape in PROXIES else "box"); a, b = PROXY_LOOK[proxy]; w, h, d = size; R = random.Random(seed); R.label = label if label != "auto" else "#e9e4d8" if proxy in ("bottle", "dropper", "spray") else None; R.ink, R.band, R.seed = ink, band, seed
    R.opt = {k: v for k, v in dict(fill=fill, drink=drink, count=count, ribs=ribs, soil=soil, open_deg=open_deg, tilt_deg=tilt_deg, art=art, bind=bind, crumbs=crumbs, top=top, label_turn=label_turn, pitch=pitch, r_mm=r_mm).items() if v is not None}; PROXIES[proxy](m, w, h, d, M(mat, a), M(mat2, b), R)
    if proxy in small.FIT: m.fit(w, h, d)
    if lie: m.turn(Matrix.Translation((0, h / 2, d / 2)) @ Matrix.Rotation(math.radians(90), 4, "X")); lo = min(v.co.z for v in m.bm.verts); m.turn(Matrix.Translation((0, 0, -lo)))
    return m.finish(weighted=proxy not in ("papers", "coil", "bundle", "spring", "lanyard", "crumple", "tulips", "sheet", "strap"))


# ------------------------------------------------------------------------------------------------ on the wall

NOTES = [["#f3e06c", .55], ["#eef0b4", .30], ["#ef9150", .15]]


def note_grid(name, size=(.5, .5, .003), notes=None, colors=None, note=.076, density=.75, dense="center", curl=.012, seed=1, written=(), ink="#7b6a3c", **_):
    """Sticky notes on a wall, never with real writing; notes whose colour is in `written` get illegible scribble. Either `notes` = [[x, y, "#hex", turn_deg?, size?], ...] with x, y = middle of the note in metres from
    the lower left corner (seen from the front), or a random patch: density 0..1, colors [["#hex", share], ...], dense = "center", "left", "right"
    (denser towards that side: two patches that meet in a corner look like one when each is dense on the corner side) or "even"."""
    w, h, d = size; m = Mesh(name); R = random.Random(seed); cols = colors or NOTES; tot = sum(c[1] for c in cols)
    if not notes:
        notes = []; step = note * 1.14; nx, ny = max(1, round((w - note) / step) + 1), max(1, round((h - note) / step) + 1)
        for j in range(ny):
            for i in range(nx):
                x = note / 2 + (w - note) * (i + .5 * (nx == 1)) / max(1, nx - 1); y = note / 2 + (h - note) * (j + .5 * (ny == 1)) / max(1, ny - 1); u, v = x / w, y / h
                e = {"center": 1.45 - 1.9 * math.hypot(u - .5, v - .5) ** 1.2 * 1.5, "left": 1.5 - 1.3 * u - 1.6 * abs(v - .5) ** 1.5 * 2, "right": .2 + 1.3 * u - 1.6 * abs(v - .5) ** 1.5 * 2, "even": 1}[dense]
                if R.random() > density * min(1, max(0, e)) * 1.25: continue
                k = R.random() * tot; c = cols[-1][0]
                for q, share in cols:
                    k -= share
                    if k <= 0: c = q; break
                notes.append([min(w - note / 2, max(note / 2, x + R.gauss(0, note * .13))), min(h - note / 2, max(note / 2, y + R.gauss(0, note * .16))), c])
    laid = []
    for q in notes:
        x, y, c = q[:3]; a = math.radians(q[3] if len(q) > 3 else R.gauss(0, 3.2)); s = q[4] if len(q) > 4 else note; up = R.uniform(.35, 1.1) * curl * (1.9 if R.random() < .22 else 1); tw, corner, side = R.uniform(-.5, .5), max(0, R.gauss(-.1, .55)) * curl, R.choice((-1, 1))
        base = max([b + .0008 for X, Y, S, b in laid if abs(X - x) < (S + s) / 2 and abs(Y - y) < (S + s) / 2], default=.0005); laid.append((x, y, s, base))      # a note stuck over others lies on them

        def fn(i, t, s=s, up=up, tw=tw, base=base, corner=corner, side=side):      # the glued strip at the top touches the wall, the bottom edge lifts off, one corner of some more than the other
            b = 1 - t; lift = up * max(0, b - .25) ** 1.8 * (1 + tw * (2 * i - 1)) + corner * max(0, b + side * (i - .5) - .72) ** 1.5 * 2; return ((i - .5) * s, -base - lift, (t - .5) * s + lift * .25 * b)
        g = Mesh("_"); g.grid(fn, 5, 8, {"kind": "paper", "color": c, **({"ink": ink} if c in written else {})}, size_uv=(s, s)); m.join(g, Matrix.Translation((x - w / 2, d / 2, y)) @ Matrix.Rotation(a, 4, "Y"))
    return m.finish(weighted=False)


def curtain(name, size=(1.4, 2.4, .1), mat=None, panels=None, folds_per_m=13, gather=1.0, seed=0.0, rod=True, rings=True, rod_mat=None, **_):
    """Cloth in sine folds, hem near the floor. panels = [{"w": share, "mat": ..., "folds": n}, ...] side by side from the left, default one.
    rod: false, true (12 cm longer than the cloth on both sides) or {"x0": .., "x1": .., "r": .0125} in metres from the middle, with end knobs and brackets.
    gather < 1 squeezes the cloth at the bottom (tied or swept aside), > 1 lets it flare."""
    w, h, d = size; m = Mesh(name); ps = panels or [{}]; tot = sum(p.get("w", 1) for p in ps); x = -w / 2; rr = (rod.get("r", .0125) if isinstance(rod, dict) else .0125) if rod else 0; top = h - (rr * 2.6 if rod else 0)
    for i, p in enumerate(ps):
        pw = w * p.get("w", 1) / tot; n = max(2, int(p.get("folds") or pw * folds_per_m)); sd = seed + 7.3 * i; cx = x + pw / 2; A = min(d * .42, pw / n * .8)

        def fn(s, t, pw=pw, n=n, sd=sd, cx=cx):
            z = (1 - t) * (top + (rr * 1.9 if rod else 0)); ph = 2 * math.pi * (n * s + (.30 * fbm((s * n * .45, t * .7, sd)) + .10 * fbm((s * n, t * 3, sd + 9))) * min(1, .15 + 2.2 * t)); a = A * (1 - .15 * t + (.75 * fbm((s * n * .5, t * .9, sd + 3)) + .15) * min(1, 2 * t))      # even at the rings, further down every fold goes its own way
            y = a * math.sin(ph) + .03 * t * fbm((s * 3, t * 2, sd)); wide = 1 + (gather - 1) * t + .04 * t
            return (cx + (s - .5) * pw * wide - .13 * pw / n * math.sin(2 * ph), y, max(z, 0) + .006 + .006 * math.sin(ph) * t)
        m.grid(fn, n * 20, 44, M(p.get("mat"), M(mat, {"kind": "fabric", "color": "#c9bfae", "thread_mm": 1.2})), size_uv=(pw * 1.9, h))
        if rod and rings:                                     # steel eyelets where the cloth crosses the rod
            for k in range(2 * n): q = Mesh("_"); q.tube([(0, .021 * math.cos(b), .021 * math.sin(b)) for b in (2 * math.pi * j / 20 for j in range(20))], .0028, STEEL, seg=8, closed=True); m.join(q, Matrix.Translation((cx - pw / 2 + pw * (k + .02) / (2 * n), 0, top)) @ Matrix.Rotation(math.radians(25 * (-1) ** k), 4, "Z"))
        x += pw
    if rod:
        q = rod if isinstance(rod, dict) else {}; x0, x1 = q.get("x0", -w / 2 - .12), q.get("x1", w / 2 + .12); rm = M(rod_mat or q.get("mat"), {"kind": "brushed_metal", "color": "#a9abae", "grain": "v"}); m.tube([(x0, 0, top), (x1, 0, top)], rr, rm, seg=20)
        for s, e in ((-1, x0), (1, x1)):
            K = Mesh("_"); K.lathe([(0, 0), (rr * 1.3, 0), (rr * 1.75, .004), (rr * 1.75, .010), (rr * 1.3, .013), (rr * 1.3, .017), (rr * 1.75, .020), (rr * 1.75, .034), (rr * 1.3, .040), (0, .041)], mat=DARK if q.get("dark_ends") else rm, seg=24); m.join(K, Matrix.Translation((e, 0, top)) @ Matrix.Rotation(math.radians(90 * s), 4, "Y"))
            b = e - s * .07; m.tube([(b, d * .5 + q.get("gap", .02), top), (b, 0, top)], .006, rm, seg=10); m.lathe([(0, 0), (.02, 0), (.02, .004), (0, .005)], (b, d * .5 + q.get("gap", .02), top), rm, seg=20, rot=rx(90))
    return m.finish(weighted=False, sharp_deg=100)


def beam(name, size, mat=None, bevel=.003, **_): w, h, d = size; m = Mesh(name); m.box((w, d, h), mat=M(mat, {"kind": "plaster"}), bevel=bevel); return m.finish()


def wall_plate(name, size=(.15, .1, .012), mat=None, type="switch", n=None, **_):
    """type: "switch" (n rockers), "socket" (n outlets), "blank", "detector" (round smoke detector: w = diameter, d = how far it sticks out), "hook",
    "fitting" (rest of a wall lamp: rosette with loose wires), "stub" (end of a pipe)."""
    w, h, d = size; m = Mesh(name); c = M(mat, {"kind": "plastic", "color": "#f1efe9", "rough": .3}); F = Matrix.Translation((0, d / 2, h / 2)) @ Matrix.Rotation(math.radians(90), 4, "X"); q = Mesh("_")      # q lies on its back
    if type == "detector":
        r = w / 2; q.lathe([(0, 0), (r, 0), (r, d * .3), (r * .97, d * .42), (r * .80, d * .5), (r * .78, d * .8), (r * .62, d * .95), (r * .2, d), (0, d)], mat=c, seg=56)
        for k in range(18): a = 2 * math.pi * k / 18; q.box((.003, r * .16, d * .2), (r * .79 * math.cos(a), r * .79 * math.sin(a), d * .55), BLACK, bevel=0, rot=rz(math.degrees(a)))
        q.blob((.003, .003, .002), (r * .4, 0, d), {"kind": "emitter", "nits": 40, "kelvin": 1800, "rt": "led"}, seg=10)
    elif type == "fitting":                                         # what is left of a wall lamp: a clear rosette, two wires and their terminal block
        r = w / 2; q.lathe([(r * .3, 0), (r, 0), (r, d * .12), (r * .86, d * .2), (r * .8, d * .12), (r * .62, d * .2), (r * .3, d * .16)], mat=c, seg=48); q.blob((r * .3, r * .42, d * .3), (0, 0, d * .15), BLACK, seg=16)
        for k in (-1, 1): q.tube(curve([(0, 0, d * .3), (r * (.4 + .3 * k), -r * .7, d * .9), (r * (.55 + .5 * k), -r * 1.4, d * .7), (r * .6 + k * .006, -r * 1.9, d * .4)], 6), .0016, DARK, seg=8)
        q.box((.026, .014, .013), (r * .6, -r * 1.98, d * .2), {"kind": "plastic", "color": "#c9c2b4"}, bevel=.002)
    elif type == "stub": q.lathe([(w * .34, 0), (w / 2, 0), (w / 2, d), (w * .4, d), (w * .36, d * .7), (0, d * .6)], mat=c, seg=24)      # end of a pipe
    elif type == "hook": q.slab(w, h, d * .25, mat=c, r=min(w, h) * .2, edge=.002); q.tube(curve([(0, h * .2, d * .2), (0, h * .1, d * .8), (0, -h * .2, d), (0, -h * .3, d * .7)], 5), .003, STEEL, seg=10)
    else:
        q.slab(w, h, d * .75, mat=c, r=.008, edge=.003); n = n or max(1, round(w / .05)); iw = w - .024; ih = h - .03; dark = {"kind": "plastic", "color": "#2b2c2e"}
        for k in range(n if type != "blank" else 0):
            x = -iw / 2 + iw / n * (k + .5); q.slab(iw / n - .003, ih, d * .1, (x, 0, d * .70), c, r=.002, edge=.001)
            if type == "switch": q.box((iw / n - .008, ih - .008, d * .14), (x, 0, d * .78), c, bevel=.002, rot=rx(4))
            else: [q.cyl(.0032, .0006, (x + a, b, d * .8), dark, seg=14) for a, b in ((-.0095, -.004), (.0095, -.004))]; q.cyl(.0042, .0006, (x, .011, d * .8), dark, seg=14)
    m.join(q, F); return m.finish()


# ------------------------------------------------------------------------------------------------ lines and loaded meshes

def cable(name, points, r=.003, mat=None, sag=True, flat=0, **_):
    """flat = width of a ribbon or strap instead of a round cable."""
    m = Mesh(name)
    if flat: small.ribbon(m, [Vector(p) for p in points], flat, M(mat, DARK)); return m.finish(weighted=False)
    m.tube(curve(points, 10, tight=True) if sag else points, r, M(mat, DARK), seg=16 if r > .006 else 8); return m.finish(weighted=False)


def light_wire(m, pts, spacing, bulb, wire, heaps=(), seed=1, r=.0011, heap_bulb=None):
    """Wire with a small bulb every `spacing` metres. heaps = [(centre, (w, h, d), bulbs)]: the rest of the string dropped on the floor. -> bulb positions"""
    out = []; R = random.Random(seed)

    def lay(P, gap, bulb):
        acc = gap * .5
        for a, b in zip(P, P[1:]):
            acc += (b - a).length
            if acc >= gap: acc = 0; q = Vector((R.uniform(-1, 1), R.uniform(-1, 1), R.uniform(-.2, 1))).normalized(); m.tube([b, b + q * .010], .0016, wire, seg=5); m.blob((.0026, .0026, .0042), b + q * .013, bulb, seg=8, rot=q.to_track_quat("Z", "Y").to_matrix()); out.append(b + q * .013)
    if pts:
        P = curve(pts, 16, tight=True); m.tube(P, r, wire, seg=6); m.tube([p + Vector((.0022 * math.cos(i * 1.1), .0022 * math.sin(i * 1.1), .0006)) for i, p in enumerate(P)], r, wire, seg=6); lay(P, spacing, bulb)
    for c, (w, h, d), n in heaps:
        c = Vector(c); P = []; loops = max(24, int(n * 1.1))
        for k in range(loops): a = k * 1.05 + R.uniform(-.3, .3); q = (.25 + .75 * R.random() ** .7); P.append(c + Vector((math.cos(a) * w / 2 * q, math.sin(a) * d / 2 * q, .002 + h * R.random() ** 2 * (1.05 - q))))
        P = curve(P, 9); m.tube(P, r, wire, seg=5); L = sum((b - a).length for a, b in zip(P, P[1:])); lay(P, L / n, heap_bulb or bulb)
    return out


def string_lights(name, points=(), spacing=.09, heaps=(), mat=None, seed=1, wire_r=.0011, tapes=0, tape_mat=None, **_):
    """The same string as the light kind "fairy", switched off (or too weak to matter). tapes = number of paper tape tabs that hold it to the wall, evenly spread."""
    m = Mesh(name); R = random.Random(seed)
    for k in range(tapes):
        P = curve(points, 16, tight=True); i = min(len(P) - 2, int((k + .5) / tapes * len(P))); u = P[i + 1] - P[i]; a = math.atan2(u.y, u.x); m.box((R.uniform(.018, .026), .0008, R.uniform(.045, .065)), P[i] + Vector((0, 0, -.03 + R.uniform(-.012, .012))), M(tape_mat, {"kind": "paper", "color": "#dccb84"}), bevel=0, rot=rz(math.degrees(a)) @ ry(R.uniform(-12, 12)))
    light_wire(m, points, spacing, {"kind": "plastic", "color": "#efe6cf", "rough": .2}, M(mat, {"kind": "plastic", "color": "#d9d4c6", "rough": .4}), heaps, seed, wire_r); return m.finish(weighted=False)


def load_mesh(path):
    """-> verts in Blender axes, triangles, group per triangle, uv (m, 3, 2) or None, [{"name", "mat"}] or [].
    .npz as written by roomtwin/softmesh/kit.py: v, f, g, uv, groups (JSON); only v and f are needed. .glb: one group per part."""
    if path.endswith(".npz"):
        Z = np.load(path); v, f = np.asarray(Z["v"], float), np.asarray(Z["f"], int); return v[:, [0, 2, 1]] * [1, -1, 1], f, np.asarray(Z["g"], int) if "g" in Z else np.zeros(len(f), int), np.asarray(Z["uv"], np.float32) if "uv" in Z else None, json.loads(str(Z["groups"])) if "groups" in Z else []
    old = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=path); new = [o for o in bpy.data.objects if o not in old]; V, F, G, names, n = [], [], [], [], 0
    for o in new:
        if o.type != "MESH": continue
        o.data.calc_loop_triangles(); k = len(o.data.vertices); a = np.empty(3 * k, np.float32); o.data.vertices.foreach_get("co", a); T = np.array(o.matrix_world); t = np.empty(3 * len(o.data.loop_triangles), np.int32); o.data.loop_triangles.foreach_get("vertices", t)
        V.append(a.reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]); F.append(t.reshape(-1, 3) + n); G.append(np.full(len(F[-1]), len(names))); names.append({"name": o.name}); n += k
    for o in new: bpy.data.objects.remove(o)
    return np.concatenate(V), np.concatenate(F), np.concatenate(G), None, names


def mesh(name, size, mesh=None, mat=None, parts=None, root=".", fit=False, smooth=0, seed=0.0, **_):
    """A mesh from a file (see load_mesh; metres, y up, front +z, origin at the middle of the footprint on the floor) with our own materials.
    parts = [{"group": "cushion" | 0 | [..], "mat": ..} or {"faces": [first, count], "mat": ..}] overrides the file's materials; mat = for everything else
    that has none. fit: scale it to `size` first. smooth = rounds of extra smoothing.
    When the file is missing (private meshes are not in git) a soft lump of the right size takes its place."""
    path = os.path.join(root, os.path.expanduser(mesh or "")); base = M(mat, {"kind": "fabric", "color": "#77787c"})
    if not mesh or not os.path.exists(path): print(f"BLEND {name}: mesh {mesh!r} not found, using a soft lump of the same size"); o = blob(name, size, base, seed=seed); o["rt_missing_mesh"] = str(mesh); return o
    v, f, g, uvs, groups = load_mesh(path); names = [q.get("name") for q in groups]
    if fit: lo, hi = v.min(0), v.max(0); w, h, d = size; v = (v - [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]) * (np.array([w, d, h]) / np.maximum(hi - lo, 1e-6))
    q = Mesh("_"); q._mat(base); idx = np.zeros(len(f), np.int32)
    for i, k in enumerate(groups):
        if k.get("mat"): idx[g == i] = q._mat(k["mat"])
    for p in parts or []:
        if "faces" in p: sel = slice(p["faces"][0], sum(p["faces"]))
        else: ks = p["group"] if isinstance(p["group"], list) else [p["group"]]; sel = np.isin(g, [names.index(k) if k in names else k for k in ks if k in names or isinstance(k, int)])
        idx[sel] = q._mat(M(p.get("mat"), base))
    q.bm.free(); me = bpy.data.meshes.new(name); me.from_pydata(v.tolist(), [], f.tolist()); me.update()
    for t in q.mats: me.materials.append(t)
    me.polygons.foreach_set("material_index", idx); me.polygons.foreach_set("use_smooth", np.ones(len(f), bool)); uv = me.uv_layers.new(name="UVMap")
    if uvs is None: P = v[f]; n = np.abs(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])); uvs = np.take_along_axis(P, np.array([[1, 2], [0, 2], [0, 1]])[n.argmax(1)][:, None, :].repeat(3, 1), 2)
    uv.data.foreach_set("uv", np.asarray(uvs, np.float32).ravel()); o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    if smooth: s = o.modifiers.new("Smooth", "SMOOTH"); s.factor = .5; s.iterations = int(smooth)
    return o


BUILDERS = {f.__name__: f for f in (monitor, laptop, suitcase, purifier, fan, frame, mug, plant, clutter, note_grid, curtain, beam, wall_plate, cable, string_lights, mesh)}
BUILDERS["column"] = beam
