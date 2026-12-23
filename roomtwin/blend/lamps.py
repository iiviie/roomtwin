"""Lamps: the visible body plus a description of the Blender lights that belong to it. scene.build_light puts them together.

Each builder: fn(name, spec, em) -> (object, glow_m2, lights). em(**extra) makes the lamp's own emitter material (so it can glow alone);
glow_m2 = size of the glowing surface; lights = [(suffix, location, rotation, share of the lumens, type, properties)]."""
import math
import bmesh
from mathutils import Matrix, Vector
from .mesh import Mesh, curve, mat as M, rx, ry
from .furniture import BLACK, DARK, STEEL, WHITE
from .things import light_wire

DOWN = (0, 0, 0); OUT = (-math.pi / 2, 0, 0)                      # a Blender light shines along its own -z; OUT turns that to -y, the front


def tube(name, s, em):
    """Batten on a wall: pos = centre of the lamp, back at the wall. length; to_wall = share of the light that goes up and down along the wall, each."""
    L = s.get("length", 1.2); back = s.get("to_wall", .28); m = Mesh(name); m.box((L + .04, .025, .04), (0, .017, -.02), M(s.get("mat"), {"kind": "paint", "color": "#f2f2f0"}), bevel=.004)
    m.tube([(-L / 2, -.012, 0), (L / 2, -.012, 0)], .014, em(), seg=20)
    for k in (-1, 1): m.box((.02, .04, .036), (k * (L / 2 + .01), -.006, -.018), {"kind": "paint", "color": "#e6e6e4"}, bevel=.003)
    # a bare tube lights the wall behind it too: one face into the room, one tilted up, one down
    return m.finish(), math.pi * .028 * L, [(n, (0, -.03, .012 * (a < 0) - .012 * (a > 0)), (OUT[0] + math.radians(a), 0, 0), k, "AREA", dict(shape="RECTANGLE", size=L, size_y=.026)) for k, a, n in ((1 - 2 * back, 0, "out"), (back, -72, "up"), (back, 72, "down"))]


def ring(name, s, em):
    """Ring light on a tripod: size [ring diameter, height of the ring's centre, ..]; tilt_deg > 0 looks down (90 = flat, facing the floor);
    phone: clamp in the middle; legs_r = how far the feet reach; mount "tripod" or "clamp" (short stand for a desk)."""
    D, H = (s.get("size") or [.32, 1.6, .32])[:2]; R = D / 2 - .022; m = Mesh(name); c = Vector((0, 0, H)); a = s.get("tilt_deg", 0); T = rx(a); spread = s.get("legs_r", .36); hub = min(.58, H * .42)
    loop = lambda r, y, n=72: [c + T @ Vector((r * math.cos(2 * math.pi * k / n), y, r * math.sin(2 * math.pi * k / n))) for k in range(n)]
    m.tube(loop(R, .007), .0215, M(s.get("mat"), WHITE if s.get("white") else DARK), seg=16, closed=True); m.tube(loop(R, -.006), .0175, em(base=.75), seg=16, closed=True)
    back = Vector((0, .035, 0)); top = c + T @ Vector((0, .012, -R - .012)) if abs(a) < 45 else c + T @ Vector((0, .02, -R))
    px, py = (0, .035) if abs(a) < 45 else (top.x, top.y); zt = min(top.z, H) - .03
    m.tube([(px, py, hub - .30 + .02), (px, py, H * .60)], .0125, DARK, seg=16); m.tube([(px, py, H * .58), (px, py, H * .80)], .0100, DARK, seg=16); m.tube([(px, py, H * .78), (px, py, zt)], .0075, DARK, seg=14)
    for z in (H * .60, H * .80): m.cyl(.018, .04, (px, py, z - .02), BLACK, seg=20); m.cyl(.008, .022, (px + .012, py, z), BLACK, seg=14, rot=ry(90))      # clamping collars with their knobs
    m.blob((.016,) * 3, (px, py, zt), BLACK, seg=16); m.tube(curve([(px, py, zt), (px, (py + top.y) / 2, (zt + top.z) / 2), top], 5), .007, DARK)
    for k in range(3):
        b = math.radians(90 + 120 * k + s.get("legs_deg", 0)); f = Vector((px + math.cos(b) * spread, py + math.sin(b) * spread, .012)); u = Vector((math.cos(b) * .022, math.sin(b) * .022, 0)); p = Vector((px, py, hub)) + u
        m.tube([p, f], .0085, DARK, seg=12); m.tube([Vector((px, py, hub - .27)) + u * .8, p.lerp(f, .55)], .0045, DARK, seg=8); m.blob((.013, .013, .012), f, BLACK, seg=12)
    m.cyl(.024, .05, (px, py, hub - .02), BLACK, seg=20); m.cyl(.020, .035, (px, py, hub - .29), BLACK, seg=20)
    if s.get("phone", True):                                       # gooseneck and an empty phone clamp in the middle of the ring
        n = [c + T @ Vector(p) for p in ((0, .012, -R), (0, .03, -R * .7), (0, .02, -R * .35), (0, .0, -.02))]; m.tube(curve(n, 6), .0045, BLACK, seg=10); q = Mesh("_"); q.box((.036, .010, .062), (0, 0, -.031), DARK, bevel=.002)
        for k in (-1, 1): q.box((.040, .026, .007), (0, -.008, k * .034 - .0035), DARK, bevel=.002)
        q.box((.012, .02, .02), (0, .012, -.01), BLACK, bevel=.002); m.join(q, Matrix.Translation(c + T @ Vector((0, -.004, .0))) @ (T @ ry(90 if s.get("phone") == "wide" else 0)).to_4x4())
    f = T @ Vector((0, -1, 0)); d = ("disc", tuple(c + f * .03), (OUT[0] + math.radians(a), 0, 0), 1.0, "AREA", dict(shape="DISK", size=D)); return m.finish(), math.pi * (D - .05) * .034 * 1.2, [d]


def lamp(name, s, em):
    """Table lamp. style "disc": thin bent arm, flat head (hole = 0..0.85 of its diameter cut out: a flat ring); "mushroom": metal stem with a glowing disc on top; "shade": cloth shade on a foot;
    "arm": jointed desk lamp. The head reaches forward (to -y); mat = body colour."""
    w, h, d = size = (s.get("size") or [.16, .42, .3])[:3]; m = Mesh(name); st = s.get("style", "disc")
    if st == "mushroom":
        c = M(s.get("mat"), {"kind": "brushed_metal", "color": "#c9a45c", "rough": .25}); r = w / 2; m.lathe([(0, 0), (r * .72, 0), (r * .74, .006), (r * .55, h * .06), (r * .22, h * .30), (r * .17, h * .6), (r * .24, h * .78), (0, h * .78)], mat=c, seg=48)
        m.lathe([(0, h * .925), (r * .98, h * .925), (r, h * .935), (r, h * .985), (r * .95, h), (0, h)], mat=c, seg=56)      # metal cap on a white drum that glows
        m.lathe([(0, h * .78), (r * .90, h * .78), (r * .95, h * .79), (r * .95, h * .925)], (0, 0, 0), em(), seg=56)
        return m.finish(), math.pi * r * r * .9 + 2 * math.pi * r * .95 * h * .145, [("head", (0, 0, h * .77), DOWN, 1.0, "AREA", dict(shape="DISK", size=w * .8))]
    if st == "shade":
        c = M(s.get("mat"), {"kind": "paint", "color": "#8a7a66", "rough": .35}); r = w / 2; hs = h * .42; m.lathe([(0, 0), (r * .62, 0), (r * .62, .012), (r * .3, .022), (r * .16, h * .16), (r * .26, h * .3), (r * .10, h * .5), (.006, h * .56), (.006, h - hs * .5), (0, h - hs * .5)], mat=c, seg=48)
        m.lathe([(r, h - hs), (r * .72, h), (r * .71, h), (r * .99, h - hs)], mat={"kind": "sheer", "color": s.get("shade_color", "#e9dcc0"), "opacity": .92}, seg=56); m.blob((.028, .028, .034), (0, 0, h - hs * .55), em(), seg=24)
        return m.finish(), 4 * math.pi * .03 ** 2, [("bulb", (0, 0, h - hs * .55), DOWN, 1.0, "POINT", dict(shadow_soft_size=.03))]
    c = M(s.get("mat"), {"kind": "paint", "color": "#e9e7e1", "rough": .35}); y = -.32 * d; yb = .3 * d; z = h - .03; m.lathe([(0, 0), (w * .5, 0), (w * .5, .012), (w * .47, .018), (0, .02)], (0, yb, 0), c)      # same places as in fit/models.py
    if st == "arm":
        p = [Vector((0, yb, .02)), Vector((0, d / 2 - .02, h * .55)), Vector((0, (yb + y) / 2, h - .01)), Vector((0, y, z + .03))]
        for a, b in zip(p, p[1:]): [m.tube([a + Vector((k * .008, 0, 0)), b + Vector((k * .008, 0, 0))], .0035, c, seg=10) for k in (-1, 1)]
        for q in p[1:3]: m.cyl(.011, .03, q + Vector((-.015, 0, 0)), BLACK, seg=18, rot=ry(90))
        m.lathe([(.012, .06), (.022, .055), (w * .38, .0), (w * .5, -.03), (w * .49, -.03), (.02, .045), (0, .045)], (0, y, z), c, seg=40); m.blob((.022, .022, .028), (0, y, z - .002), em(), seg=20)
        return m.finish(), math.pi * .03 ** 2 * 3, [("head", (0, y, z - .032), DOWN, 1.0, "AREA", dict(shape="DISK", size=w * .8))]
    m.tube(curve([(0, yb, .015), (0, yb + .008, h * .55), (0, yb - .01, h * .88), (0, yb - .06, h - .012), (0, (yb + y) / 2, h - .008), (0, y, z + .012)] if not s.get("hole") else [(0, yb, .015), (0, yb + .008, h * .55), (0, yb - .004, h * .86), (0, (yb + y + w * .5) / 2, h - .014), (0, y + w * .49, z + .006)], 8), .007, c)
    ri = w * .5 * min(.85, s.get("hole", 0))
    if ri: m.tube([(0, y + w * .5, z + .006), (0, y + ri, z + .006)], .006, c); m.lathe([(ri, .001), (ri + .003, .009), (w * .49, .009), (w * .5, .004), (w * .49, -.002), (ri + .003, -.002), (ri, .001)], (0, y, z), c, seg=64); m.lathe([(ri + .006, 0), (w * .47, 0)], (0, y, z - .0035), em(), seg=64)      # the arm ends at the rim, not in the middle
    else: m.lathe([(0, .016), (.03, .015), (w * .49, .006), (w * .5, .002), (w * .47, -.002), (0, .001)], (0, y, z), c, seg=48); m.lathe([(0, 0), (w * .45, 0)], (0, y, z - .003), em())
    return m.finish(), math.pi * ((w * .46) ** 2 - ri ** 2), [("head", (0, y, z - .008), DOWN, 1.0, "AREA", dict(shape="DISK", size=w * .88))]


def pendant(name, s, em):
    """Hangs from the ceiling: pos = ceiling point, size [w, drop, d]. style "globe" (paper ball), "shade" (metal cone), "bulb"."""
    w, h, d = (s.get("size") or [.3, .9, .3])[:3]; m = Mesh(name); st = s.get("style", "globe"); m.tube([(0, 0, 0), (0, 0, -h + (w if st == "globe" else .1))], .003, DARK, seg=8); m.cyl(.045, .02, (0, 0, -.02), {"kind": "paint", "color": "#f0efec"})
    if st == "globe": m.blob((w / 2, d / 2, w / 2), (0, 0, -h + w / 2), em(), seg=48); o = m.finish(); o.visible_shadow = False; return o, math.pi * w * w, [("bulb", (0, 0, -h + w / 2), DOWN, 1.0, "POINT", dict(shadow_soft_size=w / 2))]
    if st == "shade": c = M(s.get("mat"), {"kind": "paint", "color": "#2f3338", "rough": .4}); m.lathe([(.02, .16), (.03, .15), (w * .3, .09), (w * .5, 0), (w * .495, 0), (w * .29, .085), (.02, .145), (0, .145)], (0, 0, -h), c, seg=56)
    else: m.cyl(.018, .05, (0, 0, -h + .09), BLACK, seg=20)
    z = -h + (.05 if st == "shade" else .045); m.blob((.03, .03, .04), (0, 0, z), em(), seg=28); return m.finish(), 4 * math.pi * .034 ** 2, [("bulb", (0, 0, z - (.05 if st == "shade" else 0)), DOWN, 1.0, "AREA" if st == "shade" else "POINT", dict(shape="DISK", size=w * .8) if st == "shade" else dict(shadow_soft_size=.035))]


def panel(name, s, em):
    """LED panel or softbox: pos = middle of the glowing face, size [w, h]; tilt_deg > 0 looks down. stand: tripod below it (needs pos y above 0.5)."""
    w, h = s["size"][:2]; m = Mesh(name); a = s.get("tilt_deg", 0); T = Matrix.Rotation(math.radians(a), 4, "X"); q = Mesh("_"); q.box((w + .02, .025, h + .02), (0, .0145, -h / 2 - .01), DARK, bevel=.004)
    b = bmesh.new(); lay = b.loops.layers.uv.new("UVMap"); f = b.faces.new([b.verts.new((x, 0, z)) for x, z in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))]); [setattr(l[lay], "uv", (l.vert.co.x, l.vert.co.z)) for l in f.loops]; q._add(b, em(), None, uv="keep", smooth=False); m.join(q, T)
    if s.get("stand"):
        H = s["pos"][1]; m.tube([(0, .05, -H + .2), (0, .05, -h * .3)], .011, DARK, seg=14); m.tube([(0, .05, -h * .3), (0, .02, 0)], .009, DARK, seg=12)
        for k in range(3): b = math.radians(90 + 120 * k); m.tube([(0, .05, -H + .5), (.38 * math.cos(b), .05 + .38 * math.sin(b), -H + .01)], .008, DARK, seg=10)
    n = T.to_3x3() @ Vector((0, -.012, 0)); return m.finish(), w * h, [("light", tuple(n), (OUT[0] + math.radians(a), 0, 0), 1.0, "AREA", dict(shape="RECTANGLE", size=w, size_y=h))]


def window(name, s, em):
    """Daylight through an opening: pos = centre of the glass, size [w, h]. The view outside is part of the room shell; without a matching opening a plain
    white surface glows behind the frame. The light sits on the ROOM side of the frame: EEVEE draws its shadow map from the centre of a lamp, so a bar right in front would black it out."""
    w, h = s["size"][:2]; m = Mesh(name)
    if not s.get("_outside"):
        b = bmesh.new(); lay = b.loops.layers.uv.new("UVMap"); f = b.faces.new([b.verts.new((x * 3, .9, z * 3)) for x, z in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))]); [setattr(l[lay], "uv", (l.vert.co.x, l.vert.co.z)) for l in f.loops]; m._add(b, em(base=.02), None, uv="keep", smooth=False)
    else: m.box((.002, .002, .002), (0, .3, 0), BLACK, bevel=0)      # something to select in the outliner; hidden behind the wall
    return m.finish(weighted=False), w * h, [("light", (0, -.10, 0), OUT, 1.0, "AREA", dict(shape="RECTANGLE", size=w, size_y=h))]


def fairy(name, s, em):
    """points = the wire in room coordinates (may be empty), spacing between bulbs; heaps = [{"pos": [x, y, z], "size": [w, h, d], "bulbs": n}]
    = the rest of the string dropped in a pile. run_dim = how bright the bulbs along the wire look compared with those in the piles (seen from the side they are dimmer)."""
    m = Mesh(name); H = [(q["_at"], (q.get("size") or [.5, .06, .4]), q.get("bulbs", 45)) for q in s.get("heaps", [])]; pts = s["_pts"]
    B = light_wire(m, pts, s.get("spacing", .09), em(base=.7, dim=s.get("run_dim", 1)), M(s.get("mat"), {"kind": "plastic", "color": "#d9d2be", "rough": .4}), [(c, (w, h, d), n) for c, (w, h, d), n in H], s.get("seed", 1), s.get("wire_r", .0011), em(base=.7)); n = max(1, len(B)); L = []; nh = sum(q[2] for q in H)
    line = max(0, n - nh); k = min(6, max(1, line // 8)) if line and len(pts) > 1 else 0
    for i in range(k): p = B[int((i + .5) / k * line)]; q = Vector(s["_middle"]) - Vector(p); q.z = -.03; L.append((f"wire {i}", tuple(Vector(p) + q.normalized() * min(.16, q.length)), DOWN, line / n / k, "POINT", dict(shadow_soft_size=.09)))      # off the wall towards the room: no hot spot
    for i, (c, (w, h, d), q) in enumerate(H): L += [(f"heap {i}.{j}", (c[0] + x * w * .25, c[1] + y * d * .25, c[2] + h * .5 + .03), DOWN, q / n / 3, "POINT", dict(shadow_soft_size=.05)) for j, (x, y) in enumerate(((-1, -.5), (.2, 1), (.9, -.7)))]
    return m.finish(weighted=False), 4 * math.pi * .0032 ** 2 * n, L


BUILDERS = {f.__name__: f for f in (tube, ring, lamp, pendant, panel, window, fairy)}
