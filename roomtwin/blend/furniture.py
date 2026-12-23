"""Furniture. Each builder: fn(name, size=(w, h, d) in metres, **options of the kind) -> Blender object; see mesh.py for the axes and
docs/objects.md for the options in words. size is the true outer size. "Left" is always the left you see when you face the front."""
import math, random
from mathutils import Matrix, Vector
from .mesh import Mesh, curve, fbm, mat as M, rx, ry, rz

DARK = {"kind": "plastic", "color": "#17181a", "rough": .45}
BLACK = {"kind": "plastic", "color": "#0c0c0d", "rough": .6}
STEEL = {"kind": "brushed_metal", "color": "#b9bbbf"}
WHITE = {"kind": "paint", "color": "#efede8", "rough": .4}
WALNUT = {"kind": "laminate", "color": "#7a5238", "grain": "u", "contrast": .5}


def grained(m, along):
    """The same sheet with the grain running along 'u' (width) or 'v' (height)."""
    return {**m, "grain": along} if m["kind"] == "laminate" else m


def bar_handle(m, x, y, z, length=.16, mat=None, along="z", out=.03, r=.0055):
    """Bar on two posts, centred at (x, z) on a front whose face is at y."""
    mt = mat or STEEL; e = length / 2; at = (lambda t, q: (x, y - q, z + t)) if along == "z" else (lambda t, q: (x + t, y - q, z))
    m.tube([at(-e, out), at(e, out)], r, mt, seg=14)
    for s in (-1, 1): m.tube([at(s * e * .72, 0), at(s * e * .72, out)], r * .75, mt, seg=10); m.blob((r,) * 3, at(s * e, out), mt, seg=12)


def bow_handle(m, x, y, z, length=.11, mat=None, along="x"):
    """Old-fashioned bow handle: two flat feet and a bridge."""
    mt = mat or STEEL; e = length / 2; at = (lambda t, q: (x + t, y - q, z)) if along == "x" else (lambda t, q: (x, y - q, z + t))
    m.tube(curve([at(-e, .003), at(-e * .75, .006), at(-e * .6, .024), at(-e * .3, .029), at(e * .3, .029), at(e * .6, .024), at(e * .75, .006), at(e, .003)], 5), .0045, mt, seg=10)
    for s in (-1, 1): m.box((.018, .003, .014) if along == "x" else (.014, .003, .018), (at(s * e, 0)[0], y - .0015, at(s * e, 0)[2] - (.007 if along == "x" else .009)), mt, bevel=.0012)


def lock(m, x, y, z, mat=None):
    """Round furniture lock without its key: a ring and a dark slot."""
    m.cyl(.0105, .003, (x, y, z), mat or STEEL, seg=24, rot=rx(90)); m.cyl(.0065, .0042, (x, y, z), {"kind": "brushed_metal", "color": "#8d8b86"}, seg=20, rot=rx(90)); m.box((.0014, .0006, .007), (x, y - .0044, z - .0035), BLACK, bevel=0)


def lock_and_key(m, x, y, z, mat=None):
    mt = mat or STEEL; m.cyl(.008, .004, (x, y, z), mt, seg=20, rot=rx(90)); m.box((.003, .022, .009), (x, y - .013, z - .0045), mt, bevel=.001)
    m.tube([(x, y - .026 - .009 * math.cos(a), z - .006 + .009 * math.sin(a) - .009) for a in (2 * math.pi * k / 16 for k in range(16))], .0012, mt, seg=6, closed=True)
    m.box((.002, .007, .03), (x + .002, y - .022, z - .055), mt, bevel=.0008); m.blob((.0015, .010, .011), (x + .002, y - .022, z - .022), mt, seg=12)


def box(name, size, mat=None, bevel=.004, open=False, lid=False, wall=.006, handles=False, **_):
    """Plain box. open: a crate you can look into; lid: a slightly wider lid on top; handles: two grip slots."""
    w, h, d = size; m = Mesh(name); mt = M(mat, DARK); lh = min(.05, h * .2) if lid else 0; o = .006 if lid else 0
    if open:
        for s in (-1, 1): m.box((wall, d, h), (s * (w - wall) / 2, 0, 0), mt, bevel=bevel * .5); m.box((w - 2 * wall, wall, h), (0, s * (d - wall) / 2, 0), mt, bevel=bevel * .5)
        m.box((w - wall, d - wall, wall), (0, 0, .001), mt, bevel=0)
    else: m.box((w - 2 * o, d - 2 * o, h - lh), (0, 0, 0), mt, bevel=bevel)
    if lid: m.box((w, d, lh), (0, 0, h - lh), mt, bevel=bevel)
    if handles:
        for s in (-1, 1): m.slab(.1, .03, .004, (s * (w / 2 - o + .0005), 0, h * .68), BLACK, r=.014, edge=.001, rot=ry(90 * s) @ rz(90))
    return m.finish()


def rounded_box(name, size, mat=None, radius=.05, edge=.02, **_):
    w, h, d = size; m = Mesh(name); m.slab(w, d, h, mat=M(mat, WHITE), r=min(radius, w * .49, d * .49), edge=min(edge, h * .4), bottom_edge=min(edge, .01), edge_seg=5); return m.finish()


def blob(name, size, mat=None, wrinkle=.02, seed=0.0, power=2.4, flat=.35, **_):
    """A soft lump that rests on the floor: sack, bean bag, pile. flat = how far the underside is squashed; mesh is better when there is one."""
    w, h, d = size; r = h / (2 - flat); b = Mesh(name); b.blob((w / 2, d / 2, r), (0, 0, h - r), M(mat, {"kind": "leatherette"}), seg=72, power=power, wrinkle=wrinkle, seed=seed)
    for v in b.bm.verts:
        z = v.co.z; v.co.z = max(0, z) if z > r * .25 else r * .25 * max(0, (z + r * flat) / (r * (.25 + flat))) ** .8; k = 1 + .06 * (1 - min(1, v.co.z / (h * .5))); v.co.x *= k; v.co.y *= k
    lo = [max(abs(v.co[i]) for v in b.bm.verts) for i in (0, 1)]
    hi = max(v.co.z for v in b.bm.verts)
    for v in b.bm.verts: v.co.x *= w / 2 / lo[0]; v.co.y *= d / 2 / lo[1]; v.co.z *= h / hi
    return b.finish(weighted=False)


# ------------------------------------------------------------------------------------------------ cupboards

def wardrobe(name, size, mat=None, doors=3, drawers=0, drawer_h=.16, foot=.05, cornice=.012, cornice_h=.03, frieze=0.0, door_mat=None, door_mats=None, drawer_mat=None,
             frieze_mat=None, mirror=None, handle="bar", handle_len=.17, handle_y=None, handle_mat=None, key=False, ajar=None, **_):
    """Hinged doors in front of a carcass, optional full-width drawers below, a frieze strip above, a top board that sticks out by `cornice`.
    foot = height of the body's underside: over 3 cm a set-back plinth, less = four small feet.
    mirror = [x0, y0, x1, y1], the glass on the front, in metres from the middle of the underside (as the fit writes it), or
    {"rect": [..], "door": k, "frame": .018, "mat": ..}; ajar = {"0": 5} degrees a door stands open. With "door" the rectangle counts from that door's lower left corner. door_mats = {"1": mat}, 0 = left door."""
    w, h, d = size; m = Mesh(name); lam = M(mat, {"kind": "laminate", "color": "#43301f", "grain": "v"}); hm = M(handle_mat, STEEL); W = w - 2 * cornice; yf = -d / 2 + cornice; t = .019; wood = lam["kind"] == "laminate"
    m.box((W, d - cornice - t, h - foot - cornice_h), (0, (cornice + t) / 2, foot), lam, bevel=.0015)
    if foot > .03: m.box((W - .012, d - cornice - .02, foot), (0, (cornice + .008) / 2, 0), {**lam, "contrast": 0.0} if wood else lam, bevel=.0015)
    elif foot > .002:
        for sx in (-1, 1):
            for sy in (-1, 1): m.slab(.035, .035, foot, (sx * (W / 2 - .03), sy * (d / 2 - .04), 0), BLACK, r=.008, edge=.001)
    m.box((w, d, cornice_h), (0, 0, h - cornice_h), lam, bevel=.003, uv_rot=True)
    if cornice > .005: m.box((W - .002, d - cornice - .002, .010), (0, cornice / 2, h - cornice_h - .010), lam, bevel=.002, uv_rot=True)
    z = foot + .003; g = .002; seed = lambda q, k: {**q, "seed": k} if q["kind"] == "laminate" else q                     # g = half a gap between fronts
    for i in range(drawers):
        m.box((W - 2 * g, t, drawer_h - 2 * g), (0, yf + t / 2, z + g), M(drawer_mat, seed(grained(lam, "u"), 9.3 + i)), bevel=.002)
        if handle != "none": bar_handle(m, 0, yf, z + drawer_h * .55, .11, hm, along="x", out=.025)
        z += drawer_h
    top = h - cornice_h - .010 - frieze; dh = top - z; dw = W / doors
    if frieze: m.box((W - 2 * g, t, frieze - 2 * g), (0, yf + t / 2, top + g), M(frieze_mat, M(door_mat, lam)), bevel=.002)
    D = []; side = lambda i: (-1 if i % 2 else 1) if not (doors % 2 and i == doors - 1) else -1      # where the handle is; the hinge is on the other side
    for i in range(doors):
        x = -W / 2 + dw * (i + .5); D.append(q := Mesh("_")); q.box((dw - 2 * g, t, dh - 2 * g), (x, yf + t / 2, z + g), seed(M((door_mats or {}).get(str(i)), M(door_mat, lam)), 1.7 + 3.1 * i), bevel=.0018)
        hx = x + side(i) * (dw / 2 - .04); hz = handle_y or z + dh * .5
        if handle == "bar": bar_handle(q, hx, yf, hz, handle_len, hm)
        elif handle == "knob": q.lathe([(0, 0), (.006, 0), (.006, .014), (.014, .02), (.014, .027), (0, .03)], (hx, yf, hz), hm, seg=20, rot=rx(90))
        if key and i == doors - 1: lock_and_key(q, hx + side(i) * .006, yf, hz - handle_len / 2 - .05, hm)
    if mirror:
        q = mirror if isinstance(mirror, dict) else {"rect": mirror}; k = q.get("door"); x0, z0, x1, z1 = q.get("rect") or (dw * .22, dh * .16, dw * .72, dh * .92); k = 0 if k is None and "rect" not in q else k
        if k is not None: x0, x1, z0, z1 = x0 - W / 2 + dw * k, x1 - W / 2 + dw * k, z0 + z, z1 + z
        mw, mh, cx, fr = x1 - x0, z1 - z0, (x0 + x1) / 2, q.get("frame", .018); n = D[max(0, min(doors - 1, int((cx + W / 2) / dw)))]; n.box((mw, .004, mh), (cx, yf - .001, z0), {"kind": "mirror"}, bevel=0)
        for s in (-1, 1) if fr else (): n.box((fr, .007, mh + 2 * fr), (cx + s * (mw + fr) / 2, yf - .0025, z0 - fr), M(q.get("mat"), lam), bevel=.0025); n.box((mw, .007, fr), (cx, yf - .0025, z1 if s > 0 else z0 - fr), M(q.get("mat"), lam), bevel=.0025, uv_rot=True)
    for i, q in enumerate(D): h0 = Vector((-W / 2 + dw * (i + (side(i) < 0)), yf + t, 0)); m.join(q, Matrix.Translation(h0) @ Matrix.Rotation(math.radians(-side(i) * (ajar or {}).get(str(i), 0)), 4, "Z") @ Matrix.Translation(-h0))      # turned about the back edge at the hinge
    return m.finish()


def cabinet(name, size, mat=None, doors=2, drawers=0, drawer_h=.16, legs=.0, open=False, handle="bar", handle_mat=None, door_mat=None, top=.025, **_):
    """Low cupboard or chest of drawers. legs > 0: stands on feet of that height; drawers sit above the doors; doors 0 = drawers only."""
    w, h, d = size; m = Mesh(name); lam = M(mat, {"kind": "laminate", "color": "#c9a77a", "grain": "v"}); fm = M(door_mat, lam); hm = M(handle_mat, STEEL); b = legs or .05; t = .018; yf = -d / 2
    m.box((w, d, top), (0, 0, h - top), grained(lam, "u"), bevel=.003); H = h - top - b
    if legs:
        for sx in (-1, 1):
            for sy in (-1, 1): m.tube([(sx * (w / 2 - .05), sy * (d / 2 - .05), b + .001), (sx * (w / 2 - .035), sy * (d / 2 - .035), 0)], [.016, .011], M(None, {"kind": "laminate", "color": "#8a6242"}), seg=16)
    else: m.box((w - .02, d - .05, b), (0, .02, 0), BLACK, bevel=.001)
    if open:
        for s in (-1, 1): m.box((t, d - .004, H), (s * (w - t) / 2, .002, b), lam, bevel=.0015)
        m.box((w - 2 * t, .006, H), (0, d / 2 - .004, b), lam, bevel=0)
        for z in (b, b + H / 2): m.box((w - 2 * t, d - .012, t), (0, .002, z), grained(lam, "u"), bevel=.0015)
        return m.finish()
    m.box((w - .004, d - t - .003, H), (0, (t + .003) / 2, b), lam, bevel=.001); dr = drawer_h if doors else H / max(1, drawers); z = b + H
    for i in range(drawers):
        z -= dr; m.box((w - .006, t, dr - .004), (0, yf + t / 2, z + .002), {**grained(fm, "u"), **({"seed": 5.1 + i} if fm["kind"] == "laminate" else {})}, bevel=.002)
        if handle != "none": bar_handle(m, 0, yf, z + dr * .55, min(.16, w * .3), hm, along="x", out=.026)
    for i in range(doors):
        dw = w / doors; x = -w / 2 + dw * (i + .5); dh = z - b; m.box((dw - .005, t, dh - .004), (x, yf + t / 2, b + .002), {**fm, **({"seed": 2.2 + 3 * i} if fm["kind"] == "laminate" else {})}, bevel=.002)
        if handle != "none": bar_handle(m, x + (1 if i % 2 == 0 and doors > 1 else -1) * (dw / 2 - .04), yf, b + dh * .68, .13, hm, out=.026)
    return m.finish()


BOOKS = ["#7d2e2a", "#26445c", "#d8cdb4", "#3f5a41", "#c08a3e", "#2b2b2f", "#8a5a6b", "#e5e2da", "#4a6d7c", "#a34b2f"]


def shelf(name, size, mat=None, shelves=4, books=True, fill=.85, colors=None, seed=3, **_):
    """Open bookcase. books false = empty; fill = how full the rows are."""
    w, h, d = size; m = Mesh(name); wd = M(mat, {"kind": "laminate", "color": "#c9a77a", "grain": "v"}); t = .02; R = random.Random(seed); cols = colors or BOOKS
    for sx in (-1, 1): m.box((t, d, h), (sx * (w / 2 - t / 2), 0, 0), wd, bevel=.0015)
    m.box((w - 2 * t, .006, h), (0, d / 2 - .003, 0), wd, bevel=0)
    zs = [k * (h - t) / shelves for k in range(shelves + 1)]
    for z in zs: m.box((w - 2 * t, d - .01, t), (0, -.004, z), wd, bevel=.0015, uv_rot=True)
    for k, z in enumerate(zs[:-1] if books else []):
        x = -w / 2 + t + .01; z += t; room = (h - t) / shelves - t; free = (w - 2 * t) * (1 - fill); end = w / 2 - t - .02 - R.uniform(.3, 1.7) * free
        while x < end - .015:
            bw = R.uniform(.014, .042); bh = min(room - .02, R.uniform(.17, .26)); bd = R.uniform(.13, max(.14, min(.2, d - .05)))
            m.box((bw, bd, bh), (x + bw / 2, d / 2 - .02 - bd / 2 - R.uniform(0, .02), z), {"kind": "paint", "color": R.choice(cols), "rough": .6}, bevel=.0012); x += bw + .0012
        if w / 2 - t - x > .12:
            m.lathe([(0, 0), (.03, 0), (.042, .03), (.045, .06), (.03, .1), (.016, .12), (.02, .14), (.017, .14), (.012, .12), (0, .118)], ((x + w / 2 - t) / 2, 0, z), {"kind": "paint", "color": R.choice(["#d9d4c8", "#31555a", "#b86f4a"]), "rough": .3})
    return m.finish()


# ------------------------------------------------------------------------------------------------ tables

def pedestal_unit(m, x, w, d, z1, y, lam, o, hm):
    """Drawer(s) over a cupboard door, on small feet. o = the pedestal option of the desk; `locks` a round lock on each front, with a key in the drawer's; `drawer_out` how far the top drawer stands open, in metres."""
    ft = o.get("feet", .025); n = o.get("drawers", 1); dh = o.get("drawer_h", .17); t = .018; yf = y - d / 2; H = z1 - ft; fm = M(o.get("mat"), lam); door = o.get("door", True)
    m.box((w, d - t - .003, H), (x, y + (t + .003) / 2, ft), grained(lam, "v"), bevel=.0015)
    for sx in (-1, 1):
        for sy in (-1, 1): m.slab(.03, .03, ft, (x + sx * (w / 2 - .02), y + sy * (d / 2 - .025), 0), BLACK, r=.006, edge=.002)
    dh = dh if door else H / n; z = z1 - .012
    for i in range(n):
        z -= dh; out = o.get("drawer_out", 0) if i == 0 else 0; m.box((w - .004, t, dh - .004), (x, yf + t / 2 - out, z + .002), {**grained(fm, "v"), **({"seed": 4.4 + i} if fm["kind"] == "laminate" else {})}, bevel=.002)
        bow_handle(m, x, yf - out, z + dh * (.42 if o.get("locks") else .55), .11, hm)
        if out: m.box((w - .05, out + .01, dh - .05), (x, yf - out / 2 + t, z + .015), grained(lam, "u"), bevel=0)      # the drawer's own box, seen in the gap
        if o.get("locks"): lock_and_key(m, x - .005, yf - out, z + dh * .74, hm) if i == 0 else lock(m, x - .005, yf, z + dh * .74, hm)
    if door:
        m.box((w - .004, t, z - ft - .06), (x, yf + t / 2, ft + .056), {**grained(fm, "v"), **({"seed": 4.4} if fm["kind"] == "laminate" else {})}, bevel=.002)
        s = -1 if o.get("side", "right") == "right" else 1; bow_handle(m, x + s * (w / 2 - .035), yf, z - .11, .10, hm, along="z")
        if o.get("locks"): lock(m, x + s * (w / 2 - .075), yf, z - .035, hm)
        m.box((w - .004, .012, .05), (x, yf + t / 2 + .004, ft), grained(fm, "u"), bevel=.0015)


def desk(name, size, mat=None, leg_mat=None, edge_mat=None, top=.03, corner_r=.0, pedestal=None, drawers=1, legs=None, back_panel=.3, overhang=.015, handle_mat=None, **_):
    """legs: "metal" (four square tubes) or "panel" (a board as wide as the desk is deep); a pedestal replaces the legs on its side.
    pedestal = {"side": "left"|"right"|"both", "w": .42, "inset": [from the side, from the front], "drawer_h": .17, "door": true, "mat": ..} with `drawers` above
    the door. edge_mat = the band around the top; back_panel = height of the board at the back, 0 for none."""
    w, h, d = size; m = Mesh(name); wood = M(mat, {"kind": "laminate", "color": "#a97c50", "grain": "u"}); leg = M(leg_mat, {"kind": "paint", "color": "#26282b", "rough": .4}); hm = M(handle_mat, STEEL); z1 = h - top
    if corner_r or edge_mat:            # printed board with a (usually dark) edge band
        r = max(corner_r, .003); m.slab(w, d, top - .0015, (0, 0, z1), M(edge_mat, wood), r=r, edge=.0015); m.slab(w - .003, d - .003, .0022, (0, 0, h - .0022), wood, r=max(.002, r - .0015), edge=.0012)
    else: m.box((w, d, top), (0, 0, z1), wood, bevel=.003)
    ped = dict(pedestal or {}); sides = {"right": (1,), "left": (-1,), "both": (-1, 1)}[ped.get("side", "right")] if pedestal else (); pw = ped.get("w", .42); ix, iz = ped.get("inset", (overhang, overhang)); dd = d - iz - .015; yc = (iz - .015) / 2; style = legs or ("panel" if pedestal else "metal")
    for s in sides: pedestal_unit(m, s * (w / 2 - ix - pw / 2), pw, dd, z1, yc, wood, {"drawers": drawers, **ped, "side": "right" if s > 0 else "left"}, hm)
    for s in (-1, 1):
        if s in sides: continue
        if style == "panel":
            m.box((.025, dd - .02, z1 - .01), (s * (w / 2 - ix - .0125), yc + .01, .01), grained(wood, "v"), bevel=.0015)
            for sy in (-1, 1): m.slab(.03, .04, .01, (s * (w / 2 - ix - .0125), yc + sy * (dd / 2 - .05), 0), BLACK, r=.006, edge=.002)
        else:
            for sy in (-1, 1): m.box((.045, .045, z1), (s * (w / 2 - .05), sy * (d / 2 - .05), 0), leg, bevel=.002)
            m.box((.03, d - .145, .04), (s * (w / 2 - .05), 0, z1 - .06), leg, bevel=.002)
    if back_panel:
        x0 = -w / 2 + ix + (pw if -1 in sides else .03); x1 = w / 2 - ix - (pw if 1 in sides else .03); m.box((x1 - x0, .018, back_panel), ((x0 + x1) / 2, d / 2 - .06, z1 - back_panel - .001), grained(wood, "u"), bevel=.0015)
    return m.finish()


def table(name, size, mat=None, leg_mat=None, edge_mat=None, legs="4", top=.025, corner_r=.0, round=False, leg_r=.011, splay=.02, cross="front", **_):
    """legs: "4" posts, "X" crossed tubes (folding table; cross "front": you see the X from the front, "side": from the ends), "U" one tube loop at each end (bed table), "pedestal" one column. round: a round top."""
    w, h, d = size; m = Mesh(name); board = M(mat, WALNUT); corner_r = min(w, d) / 2 if round else corner_r; lm = M(leg_mat, {"kind": "paint", "color": "#26282b", "rough": .35}); z1 = h - top; r = leg_r; cr = max(corner_r, .003)
    if edge_mat: m.slab(w, d, top - .0015, (0, 0, z1), M(edge_mat, board), r=cr, edge=.0015); m.slab(w - .003, d - .003, .0022, (0, 0, h - .0022), board, r=max(.002, cr - .0015), edge=.0012)
    else: m.slab(w, d, top, (0, 0, z1), board, r=cr, edge=min(.003, top * .3))
    if legs == "X":
        top_, m = m, Mesh("_"); w0, d0 = w, d; w, d = (d, w) if cross == "side" else (w, d)
        for s in (-1, 1):
            y = s * (d / 2 - .05); e = w / 2 - .035
            for k in (-1, 1): m.tube([(k * e, y - k * r * 1.05, r), (-k * e, y - k * r * 1.05, z1 - r)], r, lm, seg=16)
            m.blob((r * .7, r * 2.4, r * .7), (0, y, z1 / 2), STEEL, seg=12)
        for k in (-1, 1):                                       # feet and top rails tie the two crosses together
            m.tube([(k * e, -d / 2 + .02, r), (k * e, d / 2 - .02, r)], r, lm, seg=16); m.tube([(-k * e, -d / 2 + .04, z1 - r), (-k * e, d / 2 - .04, z1 - r)], r * .8, lm, seg=12)
            for s in (-1, 1): m.blob((r * 1.25, r * 1.1, r * 1.25), (k * e, s * (d / 2 - .02), r * 1.25), BLACK, seg=12)
        top_.join(m, Matrix.Rotation(math.radians(90 if cross == "side" else 0), 4, "Z")); m, w, d = top_, w0, d0
    elif legs == "U":
        for s in (-1, 1):
            x0, x1 = s * (w / 2 - .06), s * (w / 2 - .06 + splay); y = d / 2 - .035; b = min(.05, z1 * .35)
            path = [(x0, -y, z1), (x0 + (x1 - x0) * .6, -y, z1 * .4), (x1, -y, r + b), (x1, -y + b * .3, r + b * .3), (x1, -y + b, r), (x1, 0, r), (x1, y - b, r), (x1, y - b * .3, r + b * .3), (x1, y, r + b), (x0 + (x1 - x0) * .6, y, z1 * .4), (x0, y, z1)]
            m.tube(curve(path, 5), r, lm, seg=16); m.box((.03, 2 * y + .04, .006), (x0, 0, z1 - .006), BLACK, bevel=.001)
            for k in (-1, 1): m.tube([(x1, k * y * .55, r), (x1, k * y * .75, r)], r * 1.12, BLACK, seg=16)
    elif legs == "pedestal":
        R = min(w, d) * .3; m.lathe([(0, 0), (R, 0), (R, .012), (R * .9, .022), (.04, .035), (.028, .06), (.028, z1 - .03), (.06, z1 - .004), (0, z1 - .002)], mat=lm)
    else:
        for sx in (-1, 1):
            for sy in (-1, 1): m.tube([(sx * (w / 2 - .035 - splay), sy * (d / 2 - .035 - splay), z1), (sx * (w / 2 - .035), sy * (d / 2 - .035), 0)], [r * 1.25, r], lm, seg=16)
    return m.finish()


# ------------------------------------------------------------------------------------------------ soft things

LINEN = {"kind": "fabric", "color": "#e8e4da", "sheen": .15}


def bed(name, size, mat=None, blanket=None, wood=None, pillows=2, mattress_h=.5, **_):
    """size = outer frame; y+ is the headboard end, the foot faces the front (-y). blanket null = bare sheet."""
    w, h, d = size; m = Mesh(name); wd = M(wood, {"kind": "laminate", "color": "#6b4a30", "grain": "u"}); mh = .2; base = mattress_h - mh; sheet = M(mat, LINEN)
    W = w - .05; m.box((W - .012, d - .06, min(.24, base)), (0, -.01, max(0, base - .22)), wd, bevel=.006)      # the blanket hangs outside the frame, so the frame is a little narrower than w
    for sx in (-1, 1):
        for sy in (-1, 1): m.box((.06, .06, max(.03, base - .2)), (sx * (w / 2 - .08), sy * (d / 2 - .07), 0), wd, bevel=.003)
    m.box((w, .04, h), (0, d / 2 - .02, 0), wd, bevel=.008); m.sheet_over(W - .03, d - .1, mh, .05, (0, -.015, base), sheet, wrinkle=.003, n=50)
    top = base + mh; bl = M(blanket, {"kind": "fabric_check"}); D = d * .68; drop = .30

    def cover(s, t):
        u = (s - .5) * (W + 2 * drop); v = t * (D + drop) - drop   # v < 0 hangs over the foot end
        hx, ox = min(abs(u), W / 2), max(0, abs(u) - W / 2); oy = max(0, -v); r = .05
        puff = .022 + .030 * fbm((u * 2.3, v * 2.3, 1.3), 4) + .012 * math.sin(u * 5 + 3 * fbm((u * 2, v * 2, 0)))
        fold = .012 * math.sin(v * 21 + 6 * fbm((v * 3, 0, 4))) * min(1, ox / .12); foldy = .012 * math.sin(u * 19 + 6 * fbm((u * 3, 5, 0))) * min(1, oy / .12)
        x = math.copysign(hx + r * (1 - math.exp(-ox / r)) * .5 + fold, u) if ox else u; y = -d / 2 + .025 + max(v, 0) - (r * (1 - math.exp(-oy / r)) * .5 + foldy if oy else 0)
        z = top + max(puff, .006) - (ox - r * .4 * (1 - math.exp(-ox / r))) - (oy - r * .4 * (1 - math.exp(-oy / r))); return (x, y, max(z, .06))
    if blanket is not False: m.grid(cover, 110, 110, bl, size_uv=(W + 2 * drop, D + drop), thickness=.012)
    for i in range(pillows):
        x = (i - (pillows - 1) / 2) * (w / pillows); m.pillow(min(.68, w / pillows - .06), .44, .17, (x, d / 2 - .3, top + .085), {**sheet, "color": "#f3f0e8"} if i % 2 == 0 else bl, rot=rx(14) @ rz(4 - 8 * i), seed=i * 3.7)
    return m.finish()


def mattress(name, size, mat=None, radius=None, wrinkle=.006, seed=0.0, **_):
    """Mattress in a fitted sheet, on the floor or on a frame. The long side is d (depth), like a bed; swap w and d for one lying crosswise."""
    w, h, d = size; m = Mesh(name); r = min(radius or .055, h * .48)
    m.sheet_over(w, d, h, r, mat=M(mat, {"kind": "fabric_check", "bands": [["#e6e4df", .8], ["#3c639c", 1], ["#e6e4df", .8], ["#1d2333", 1.2]], "check_m": .016}), wrinkle=wrinkle, seed=seed, n=80); return m.finish(weighted=False)


def pillow(name, size, mat=None, seed=1.0, stand_deg=0, **_):
    """stand_deg: 0 lies flat, 70 leans on its long edge against something behind it (size stays the size of the pillow itself)."""
    w, h, d = size; m = Mesh(name); R = rx(stand_deg)      # the top tips back, onto the wall
    m.pillow(w, d, h, (0, 0, 0), M(mat, LINEN), rot=R if stand_deg else None, seed=seed); low = min(v.co.z for v in m.bm.verts); m.turn(Matrix.Translation((0, 0, -low - min(.012, h * .08))))      # it sinks in a little
    for v in m.bm.verts: v.co.z = max(v.co.z, 0)
    return m.finish(weighted=False)


def blanket(name, size, mat=None, inside=None, seed=2.0, folds=1.0, **_):
    """A thrown quilt, folded over once: the outer side below and around the fold, `inside` = the lining showing on top, soft folds and thick edges.
    (A real heap from a photo is better served by the kind "mesh".)"""
    w, h, d = size; m = Mesh(name); top = M(mat, {"kind": "quilt"}); under = M(inside, {"kind": "fabric_check", "bands": [["#e9d9d0", 2], ["#b5463c", 1], ["#e9d9d0", 1], ["#2a2326", .4]], "check_m": .03}); th = min(.05, h * .3)

    def outline(x, y):      # square with wandering edges
        return x * (.44 + .06 * fbm((y * 1.5, seed, 1), 2)), y * (.44 + .06 * fbm((x * 1.5, seed + 4, 2), 2))

    def bed(x, y):          # height of the lower layer: folds run across the quilt, swell and die out
        n = fbm((x * 1.3 + seed, y * 1.3, 3), 2); rid = .5 + .5 * math.sin((5.5 * x + 1.6 * y) * folds + 5 * n + seed); q = max(abs(x), abs(y)); edge = max(0, 1 - q ** 5) ** .5
        return edge * (th * .8 + (h - th) * max(0, .12 + .75 * n * .8 + .55 * rid * (.45 + .55 * fbm((x * 2, y * .8, seed), 2) + .3)) * max(0, 1 - q ** 3))

    def low(s, t): x, y = 2 * s - 1, 2 * t - 1; u, v = outline(x, y); return u * w, v * d, bed(x, y)

    def flap(s, t, lift=1.0):      # from the fold at the back to the free edge in the middle
        x = 2 * s - 1; hem = -.25 + .55 * fbm((x * 1.2, seed + 7, 5), 2); y = 1 + (hem - 1) * t; u, v = outline(x * (.985 - .05 * t), min(1, y)); side = max(0, 1 - abs(x) ** 9) ** .5; p = min(1, (t / .10) ** .5 if t > 0 else 0) * min(1, ((1 - t) / .05) ** .5 if t < 1 else 0)
        crease = .5 + .5 * math.sin(9 * x + 4 * fbm((x, t * 2, seed + 2), 2) + 3 * t); return u * w, (v + .018 * math.sin(math.pi * min(1, t / .12))) * d, bed(x, min(1, y)) + (th * 1.1 + .16 * h * crease * min(1, 3 * t)) * p * side * lift + .002
    m.grid(low, 80, 80, top, size_uv=(w * 1.2, d * 1.2)); m.grid(lambda s, t: flap(s, t * .16), 80, 10, top, size_uv=(w * 1.2, d * .15)); m.grid(lambda s, t: flap(s, .16 + t * .76), 80, 50, under, size_uv=(w * 1.2, d * .8)); m.grid(lambda s, t: flap(s, .92 + t * .08), 80, 12, top, size_uv=(w * 1.2, d * .1))
    zmax = max(v.co.z for v in m.bm.verts); lo = [max(abs(v.co[i]) for v in m.bm.verts) for i in (0, 1)]
    for v in m.bm.verts: v.co.z *= h / zmax; v.co.x *= w / 2 / lo[0]; v.co.y *= d / 2 / lo[1]
    return m.finish(weighted=False, sharp_deg=179)


def rug(name, size=(1.6, .012, 1.1), mat=None, bands=None, fringe=False, **_):
    """bands = [["#hex", width], ...] across the width, scaled to the rug: broad woven stripes, like a doormat. fringe: threads at both short ends."""
    w, h, d = size; m = Mesh(name); total = sum(b[1] for b in bands) if bands else 1
    mt = {"kind": "stripes", "bands": bands, "unit_m": w / total, "along": "v"} if bands else M(mat, {"kind": "fabric", "color": "#8d8577", "thread_mm": 5}); r = min(h * .8, .012); shift = w / 2 if bands else 0

    def fn(s, t):      # thickness fades to zero at the hem, corners stay nearly square
        x, y = (s - .5) * w, (t - .5) * d; e = min(w / 2 - abs(x), d / 2 - abs(y)); return (x + .004 * fbm((0, y * 9, 1)), y + .004 * fbm((x * 9, 0, 2)), .001 + (h - .001) * math.sin(min(1, e / r) * math.pi / 2) + .0015 * fbm((x * 6, y * 6, 0)))
    nx, ny = 60, max(30, round(60 * d / w)); warp = lambda q: q if q in (0, 1) else .5 - .5 * math.copysign(abs(1 - 2 * q) ** .8, 1 - 2 * q); m.grid(lambda s, t: fn(warp(s), warp(t)), nx, ny, mt, size_uv=(w, d))
    if fringe:
        for s in (-1, 1):
            for k in range(int(d / .012)): y = -d / 2 + .006 + k * .012; m.tube(curve([(s * w / 2, y, h * .4), (s * (w / 2 + .02), y + .003 * math.sin(k * 7.1), .004), (s * (w / 2 + .04), y + .005 * math.sin(k * 3.3), .002)], 3), .0013, {"kind": "fabric", "color": "#d9cdb6"}, seg=5)
    return m.finish(weighted=False, sharp_deg=179)


# ------------------------------------------------------------------------------------------------ seats

def sofa(name, size, mat=None, seats=2, seat_h=.43, arm_w=.17, legs=.06, cushions=0, cushion_mat=None, **_):
    w, h, d = size; m = Mesh(name); fab = M(mat, {"kind": "fabric", "color": "#6d7278", "thread_mm": 2.4, "sheen": .3}); iw = w - 2 * arm_w; sd = d - .22
    m.cushion(w - .02, d - .02, seat_h - .16 - legs, (0, 0, legs), fab, r=.03, crown=.0)
    for s in (-1, 1): m.cushion(arm_w, d, max(.2, seat_h + .16 - legs), (s * (w - arm_w) / 2, 0, legs), fab, r=.05, crown=.008)
    m.cushion(iw + .02, .16, h - legs - .02, (0, d / 2 - .08, legs), fab, r=.05, crown=.005)
    for i in range(seats):
        x = -iw / 2 + iw / seats * (i + .5); cw = iw / seats - .006
        m.cushion(cw, sd, .16, (x, -d / 2 + sd / 2 + .01, seat_h - .155), fab, r=.045, crown=.018, wrinkle=.004, seed=i * 3.1); m.cushion(cw, .17, h - seat_h - .07, (x, d / 2 - .235, seat_h - .01), fab, r=.06, crown=.02, rot=rx(-9), wrinkle=.006, seed=i * 5.3)
    for sx in (-1, 1):
        for sy in (-1, 1): m.tube([(sx * (w / 2 - .08), sy * (d / 2 - .08), legs + .002), (sx * (w / 2 - .07), sy * (d / 2 - .07), 0)], [.02, .014], {"kind": "laminate", "color": "#5a3b26"}, seg=16)
    for i in range(cushions): m.pillow(.44, .44, .15, ((-1) ** i * (iw / 2 - .2), .02, seat_h + .2), M(cushion_mat, {"kind": "fabric", "color": "#b8895a"}), rot=rx(-68) @ rz(8 * (-1) ** i), seed=i * 2.7)
    return m.finish()


def chair(name, size=(.46, .87, .5), mat=None, seat_mat=None, seat_h=.45, arms=False, style="wood", **_):
    """style: "wood" (posts, slats, thin seat pad if seat_mat), "shell" (one plastic or upholstered shell on four rods)."""
    w, h, d = size; m = Mesh(name)
    if style == "shell":
        sh = M(mat, {"kind": "plastic", "color": "#e8e6e1", "rough": .4}); lm = {"kind": "laminate", "color": "#b98d5e"}

        def fn(s, t):      # seat (t < .5) bends up into the back
            q = t * 2; c = (2 * s - 1) ** 2; end = 1 - .30 * (max(0, 1 - t / .12) ** 2.2 + max(0, 1 - (1 - t) / .16) ** 2.2); x = (s - .5) * w * end * (1 - .10 * max(0, t - .5))
            if q < 1: return (x, -d / 2 + q * d * .82, seat_h - .02 * math.sin(math.pi * q) + .035 * c * min(1, q * 2))
            a = (q - 1); return (x, -d / 2 + d * .82 + d * .16 * a - .05 * c * a, seat_h + (h - seat_h) * a + .035 * c * (1 - a))
        m.grid(fn, 24, 40, sh, thickness=.008)
        for sx in (-1, 1):
            for sy in (-1, 1): m.tube([(sx * w * .22, sy * d * .18, seat_h - .025), (sx * w * .46, sy * d * .45, 0)], [.016, .010], lm, seg=16)
        return m.finish()
    wd = M(mat, {"kind": "laminate", "color": "#8a5f3d", "grain": "v"}); lean = .05
    for sx in (-1, 1):
        x = sx * (w / 2 - .02); m.tube([(x, -d / 2 + .03, seat_h - .02), (x, -d / 2 + .025, 0)], [.02, .014], wd, seg=16)
        m.tube(curve([(x, d / 2 - .02, 0), (x, d / 2 - .06, seat_h), (x, d / 2 - .055 + lean * .6, (seat_h + h) / 2), (x, d / 2 - .02, h)], 6), [.014] * 6 + [.019] * 7 + [.015] * 6, wd, seg=16)
        for y0, z in ((-d / 2 + .03, seat_h - .05), (-d / 2 + .03, .18)): m.box((.018, d - .09, .03), (x, (y0 + d / 2 - .06) / 2 + 0, z), wd, bevel=.003)
        if arms: m.tube(curve([(x, d / 2 - .055, seat_h + .22), (x, 0, seat_h + .225), (x, -d / 2 + .06, seat_h + .22), (x, -d / 2 + .04, seat_h - .01)], 6), .015, wd, seg=14)
    for y in (-d / 2 + .03, d / 2 - .06): m.box((w - .06, .02, .045), (0, y, seat_h - .055), grained(wd, "u"), bevel=.003)
    m.slab(w - .005, d - .06, .018, (0, -.025, seat_h - .018), grained(wd, "u"), r=.03, edge=.005)
    if seat_mat: m.cushion(w - .04, d - .1, .04, (0, -.03, seat_h), M(seat_mat, {"kind": "fabric", "color": "#6f7f8a"}), r=.018, crown=.008)
    for k in range(3): z = seat_h + (h - seat_h) * (.38 + .24 * k); m.box((w - .05, .014, .05), (0, d / 2 - .055 + lean * .75 * (z - seat_h) / (h - seat_h), z), grained(wd, "u"), bevel=.004)
    return m.finish()


def stool(name, size=(.36, .45, .36), mat=None, round=True, **_):
    w, h, d = size; m = Mesh(name); wd = M(mat, {"kind": "laminate", "color": "#b98d5e", "grain": "u"}); m.slab(w, d, .028, (0, 0, h - .028), wd, r=w * .5 if round else .02, edge=.006, seg=16)
    for k in range(4): a = math.radians(45 + 90 * k); c, s = math.cos(a), math.sin(a); m.tube([(c * w * .34, s * d * .34, h - .02), (c * w * .5, s * d * .5, 0)], [.017, .012], wd, seg=16)
    m.tube([(w * .43 * math.cos(a) * .98, d * .43 * math.sin(a) * .98, h * .36) for a in (2 * math.pi * k / 40 for k in range(40))], .007, STEEL, closed=True) if round else None; return m.finish()


def office_chair(name, size=(.62, 1.05, .62), mat=None, seat_h=.47, **_):
    w, h, d = size; m = Mesh(name); fab = M(mat, {"kind": "fabric", "color": "#2c2f35", "thread_mm": 2.2})
    for k in range(5):
        a = math.radians(90 + 72 * k); R = w * .5 - .025; p = (R * math.cos(a), R * math.sin(a), .075)
        m.tube(curve([(0, 0, .11), (p[0] * .55, p[1] * .55, .1), p], 4), [.022] * 4 + [.018] * 4 + [.013], DARK, seg=10)
        for s in (-1, 1): m.cyl(.027, .02, (p[0] - s * .013 * math.sin(a), p[1] + s * .013 * math.cos(a), .027), DARK, seg=20, rot=Matrix.Rotation(a, 3, "Z") @ rx(90 * s))
        m.cyl(.008, .05, (p[0], p[1], .03), STEEL, seg=12)
    m.cyl(.03, .1, (0, 0, .09), DARK); m.cyl(.018, seat_h - .25, (0, 0, .18), STEEL); m.box((.18, .22, .04), (0, 0, seat_h - .1), DARK, bevel=.008)
    m.blob((w * .41, d * .40, .05), (0, 0, seat_h - .03), fab, power=4.5, seg=48, wrinkle=.003)
    m.blob((w * .37, .035, (h - seat_h - .12) / 2), (0, d * .37, (h + seat_h + .12) / 2 - .02), fab, rot=rx(-9), power=4.0, seg=48, wrinkle=.003)
    m.tube(curve([(0, .05, seat_h - .07), (0, d * .42, seat_h - .05), (0, d * .47, seat_h + .1), (0, d * .43, seat_h + .3)], 6), .017, DARK)
    for s in (-1, 1):
        x = s * w * .45; m.tube(curve([(s * .1, 0, seat_h - .07), (x, .0, seat_h - .05), (x, .02, seat_h + .08), (x, .02, seat_h + .19)], 6), .013, DARK); m.box((.06, .26, .025), (x, -.02, seat_h + .19), DARK, bevel=.01, segments=3)
    return m.finish()


BUILDERS = {f.__name__: f for f in (box, rounded_box, blob, wardrobe, cabinet, shelf, desk, table, bed, mattress, pillow, blanket, rug, sofa, chair, stool, office_chair)}
