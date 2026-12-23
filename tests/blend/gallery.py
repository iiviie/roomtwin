"""Every kind of object and lamp with its options, in front of a plain wall, with labels. All invented.

    python3 roomtwin/gpulock.py -- Blender -b --factory-startup --python tests/blend/gallery.py -- outdir [--rows desk,soft] [--engine CYCLES|EEVEE|SKETCH] [--long 1280]

    .venv/bin/python tests/blend/gallery.py --sheet outdir docs/images/blend/gallery.jpg      # one labelled picture of all rows

Without outdir it only checks: every kind of spec.KINDS and spec.LIGHTS is here, sizes are what was asked for, nothing floats, no option is unknown."""
import argparse, contextlib, io, json, math, os, sys, time


def sheet(folder, out, w=1000, size=13):
    """Put the rendered rows below each other, every name under its thing."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size); parts = []
    for n in json.load(open(os.path.join(folder, "rows.json"))):
        im = Image.open(os.path.join(folder, n["row"] + ".jpg")); k = w / im.width; im = im.resize((w, round(im.height * k)), Image.LANCZOS); im = im.crop((0, int(im.height * n["top"]), w, im.height)); lines = max(t.count("\n") for t, _ in n["marks"]) + 1; q = Image.new("RGB", (w, im.height + 12 + lines * (size + 3)), "white"); q.paste(im, (0, 0)); d = ImageDraw.Draw(q)
        for i, (t, x) in enumerate(n["marks"]):
            d.multiline_text((min(max(x * w, 45), w - 45), im.height + 5), t, fill=(40, 40, 40), font=font, anchor="ma", align="center", spacing=2)
        parts.append(q)
    half = sum(p.height for p in parts) / 2; cols = [[], []]      # two columns of about the same height
    for p in parts: cols[sum(q.height for q in cols[0]) + p.height / 2 > half].append(p)
    S = Image.new("RGB", (2 * w + 20, max(sum(p.height for p in c) for c in cols)), "white")
    for i, c in enumerate(cols):
        y = 0
        for p in c: S.paste(p, (i * (w + 20), y)); y += p.height
    S.save(out, quality=82, optimize=True); print(out, S.size, os.path.getsize(out) // 1000, "kB")


if "--sheet" in sys.argv: i = sys.argv.index("--sheet"); sheet(*sys.argv[i + 1:i + 3]); sys.exit()
import bpy, bmesh
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))      # the repo
from roomtwin import spec
from roomtwin.blend import buffers, rendering as RR, scene as S

CREAM = {"kind": "plaster", "color": "#e9ddc6"}; PATCH = {"kind": "patchwork"}; EBONY = {"kind": "laminate", "color": "#2a2325", "contrast": .25, "rough": .4}
WAL = {"kind": "laminate", "color": "#7d5a43", "dark": "#33211a", "grain": "u"}

# row: [(label, spec without id and pos)]; "y" = height of a thing on the wall, "gap" = extra space after it
ROWS = {
    "cupboards": [
        ("wardrobe\nmirror door, patchwork,\ndrawer, key", dict(kind="wardrobe", size=[.93, 2.0, .42], doors=2, drawers=1, key=True, mat=EBONY, door_mats={"1": PATCH, "0": {**PATCH, "contrast": .2}}, mirror=[-.36, .60, -.13, 1.80], handle_y=1.02, foot=.014)),
        ("wardrobe\n3 doors", dict(kind="wardrobe", size=[1.3, 2.0, .55], doors=3, frieze=.12)),
        ("cabinet", dict(kind="cabinet", size=[.8, .8, .4], doors=2, drawers=1, legs=.12)), ("cabinet\ndrawers", dict(kind="cabinet", size=[.5, .95, .42], doors=0, drawers=4, mat={"kind": "paint", "color": "#e8e5de"})),
        ("shelf", dict(kind="shelf", size=[.8, 1.75, .28], fill=.8))],
    "desks": [
        ("desk + pedestal", dict(kind="desk", size=[1.22, .77, .6], top=.032, corner_r=.05, mat=WAL, edge_mat={"kind": "plastic", "color": "#1a1512"}, pedestal={"side": "right", "w": .42})), ("desk\nmetal legs", dict(kind="desk", size=[1.2, .74, .6])),
        ("table, X legs", dict(kind="table", size=[.6, .74, .45], legs="X", mat=WAL, edge_mat={"kind": "plastic", "color": "#1c1a1a"}, leg_mat={"kind": "speckle"})), ("table, U legs", dict(kind="table", size=[.55, .25, .36], legs="U", corner_r=.035, top=.014, mat={"kind": "stripes", "cloth": False, "rough": .4, "jitter": .5}, edge_mat={"kind": "plastic", "color": "#17171a"}, leg_mat={"kind": "paint", "color": "#cdb4c4", "rough": .3})),
        ("table\n4 legs", dict(kind="table", size=[.9, .74, .9], legs="4", leg_mat={"kind": "laminate", "color": "#8a6242"}, leg_r=.02)), ("table\npedestal", dict(kind="table", size=[.5, .55, .5], legs="pedestal", corner_r=.25))],
    "seats": [
        ("sofa", dict(kind="sofa", size=[1.8, .8, .85], cushions=2)), ("office_chair", dict(kind="office_chair", size=[.62, 1.05, .62], yaw_deg=25)), ("chair\nwood", dict(kind="chair", size=[.46, .88, .5], yaw_deg=25, seat_mat="#6f7f8a")), ("chair\narms", dict(kind="chair", size=[.54, .88, .52], yaw_deg=-20, arms=True)), ("chair\nshell", dict(kind="chair", size=[.5, .82, .54], style="shell", yaw_deg=-25)), ("stool", dict(kind="stool", size=[.36, .45, .36]))],
    "soft": [
        ("bed", dict(kind="bed", size=[1.05, .95, 2.0], pillows=1)), ("mattress\nchecked sheet, pillow, blanket", dict(kind="mattress", size=[.95, .12, 1.95])), ("rug, bands", dict(kind="rug", size=[.75, .012, .45], bands=[["#4a3024", 1], ["#8a5530", 1], ["#d9c7a4", 1], ["#8a5530", 1], ["#4a3024", 1]])), ("rug, fringe", dict(kind="rug", size=[.9, .012, .6], fringe=True)), ("blob", dict(kind="blob", size=[.8, .5, .8])), ("blanket", dict(kind="blanket", size=[.9, .28, .8]))],
    "electronics": [
        ("monitor, feet", dict(kind="monitor", size=[.73, .5, .2], stand="feet", panel_h=.433)), ("monitor", dict(kind="monitor", size=[.61, .46, .2], nits=120)), ("laptop", dict(kind="laptop", nits=150, z=.4)), ("laptop\nclosed", dict(kind="laptop", size=[.355, .016, .248], open_deg=0, yaw_deg=20)), ("purifier", dict(kind="purifier", size=[.30, .47, .24], yaw_deg=-25)), ("purifier\nother side", dict(kind="purifier", size=[.30, .47, .24], yaw_deg=60, grille="sides"))],
    "cases": [("suitcase\nflat, open", dict(kind="suitcase", size=[.7, .30, .48], open_deg=5, yaw_deg=15)), ("suitcase\nupright", dict(kind="suitcase", size=[.46, .70, .27], pose="upright", ribs="lines", mat="#8a3b32", yaw_deg=15)), ("suitcase\nfacets, stickers", dict(kind="suitcase", size=[.72, .30, .48], ribs="facets", open_deg=4, yaw_deg=20, stickers=[["lid", .2, .08, .04, .016, 10], ["base", -.2, .05, .05, .04]])), ("rounded_box", dict(kind="rounded_box", size=[.25, .4, .25])), ("box, crate", dict(kind="box", size=[.4, .3, .3], open=True, mat="#8d9094", handles=True)), ("box, lid", dict(kind="box", size=[.4, .25, .3], lid=True, mat={"kind": "paint", "color": "#b99a72", "rough": .7}))],
    "clutter": [(p, dict(kind="clutter", proxy=p, size=s, yaw_deg=10)) for p, s in (("bottle", [.065, .22, .065]), ("flask", [.075, .27, .075]), ("jar", [.08, .09, .08]), ("can", [.066, .12, .066]), ("cup", [.08, .1, .08]), ("glass", [.07, .12, .07]), ("tube", [.05, .15, .035]), ("box", [.12, .06, .08]), ("book", [.15, .02, .21]), ("books", [.17, .09, .23]), ("papers", [.21, .012, .29]), ("pens", [.075, .17, .075]), ("headphones", [.19, .075, .19]), ("vase", [.12, .22, .12]), ("basket", [.22, .12, .16]))],
    "clutter2": [(p, dict(kind="clutter", proxy=p, size=s, yaw_deg=10)) for p, s in (("bowl", [.18, .07, .18]), ("plate", [.22, .02, .22]), ("mouse", [.06, .036, .11]), ("phone", [.075, .008, .155]), ("tape", [.1, .024, .1]), ("toy", [.1, .13, .09]), ("clock", [.1, .13, .05]), ("bag", [.42, .16, .30]), ("keyboard", [.36, .025, .13]), ("speaker", [.09, .16, .09]), ("strip", [.26, .035, .05]), ("coil", [.22, .03, .16]), ("shoes", [.2, .09, .28]))] + [("mug", dict(kind="mug", yaw_deg=30)), ("plant", dict(kind="plant", size=[.3, .5, .3]))],
    "clutter3": [(p, dict(kind="clutter", proxy=p, size=s, yaw_deg=y, **k)) for p, s, y, k in (("soda", [.083, .267, .083], 0, dict(label="#c22a26", ink="#1a1a1a", fill=.2)), ("can", [.057, .14, .057], 0, dict(label="#e8c65a")), ("dropper", [.034, .1, .034], 0, {}), ("spray", [.034, .135, .034], -40, {}), ("flatbottle", [.05, .115, .028], 0, dict(label="#eef4ee", band="#4fb35a")), ("budsjar", [.074, .091, .074], 0, {}), ("screwjar", [.086, .097, .086], 0, dict(label="#d8d472")), ("pot", [.12, .127, .12], 0, {}), ("pencup", [.08, .15, .08], 0, {}),
        ("carton", [.1, .06, .08], 25, dict(band="#2d5fb0")), ("tray", [.21, .022, .21], 0, {}), ("tablet", [.24, .16, .13], 10, {}))],
    "clutter4": [(p, dict(kind="clutter", proxy=p, size=s, yaw_deg=y, **k)) for p, s, y, k in (("notebook", [.2, .016, .26], 20, dict(art={"a": "#d9502c", "b": "#5a2f86", "c": "#1b1c22", "blocks": 1})), ("planner", [.18, .028, .246], 15, {}), ("tulips", [.32, .045, .13], 0, {}), ("card", [.19, .17, .13], 20, {}), ("bundle", [.12, .024, .06], 0, {}), ("lanyard", [.15, .025, .13], 0, {}), ("spring", [.16, .014, .10], 0, {}), ("strap", [.14, .02, .05], 0, {}), ("crumple", [.05, .042, .048], 0, {}), ("crumple", [.09, .018, .06], 0, dict(mat="#8fb8d8", seed=4)),
        ("clipper", [.014, .013, .075], 40, {}), ("cutter", [.026, .013, .15], 40, {}), ("remote", [.04, .012, .14], 25, {}), ("disc", [.055, .009, .055], 0, {}), ("grip", [.13, .03, .10], 10, {}), ("sheet", [.21, .012, .29], 20, {}))],
    "wall": [
        ("note_grid, patch", dict(kind="note_grid", size=[.75, .85, .003], y=1.0, density=.85)), ("note_grid, given notes", dict(kind="note_grid", size=[.3, .25, .003], y=1.3, notes=[[.05, .20, "#f3e06c", -4], [.15, .19, "#ef9150", 3], [.24, .2, "#eef0b4", 2], [.08, .07, "#f3e06c", 6], [.2, .08, "#eef0b4", -5, .05]])), ("frame", dict(kind="frame", y=1.2)), ("frame, mirror", dict(kind="frame", mirror=True, size=[.4, 1.2, .03], y=.5)), ("wall_plate\nswitch, socket", dict(kind="wall_plate", size=[.15, .09, .014], y=1.25, n=3)), ("", dict(kind="wall_plate", type="socket", size=[.09, .09, .014], y=.3, n=1)),
        ("detector", dict(kind="wall_plate", type="detector", size=[.11, .11, .04], y=1.9))],
    "wall2": [("curtain\ntwo panels, rod", dict(kind="curtain", size=[.55, 2.3, .12], panels=[{"w": 1, "mat": "#6e1a22"}, {"w": 1.1, "mat": "#2a2222"}], rod={"x0": -.5, "x1": .75, "dark_ends": True})), ("beam", dict(kind="beam", size=[.8, .35, .12], y=2.2)), ("column", dict(kind="column", size=[.25, 3.4, .2])), ("fan", dict(kind="fan", size=[1.1, .4, 1.1], y=3.4, z=1.1, phase_deg=80))],
    "lamps": [
        ("ring, phone", dict(kind="ring", size=[.32, 1.6, .32], tilt_deg=15, lumens=300, cct=4500, yaw_deg=10)), ("ring, flat", dict(kind="ring", size=[.32, 1.5, .32], tilt_deg=75, lumens=0, on=False)), ("disc", dict(kind="lamp", size=[.14, .38, .3], lumens=120, cct=2700, yaw_deg=60, z=.5)), ("hole", dict(kind="lamp", size=[.155, .32, .28], hole=.6, lumens=100, cct=2700, yaw_deg=60, z=.5)), ("mushroom", dict(kind="lamp", style="mushroom", size=[.15, .26, .15], lumens=60, cct=2700, z=.5)), ("shade", dict(kind="lamp", style="shade", size=[.26, .45, .26], lumens=300, cct=2700, z=.5)), ("arm", dict(kind="lamp", style="arm", size=[.17, .45, .45], lumens=200, cct=3000, z=.5, mat={"kind": "paint", "color": "#31333a"}, yaw_deg=60)),
        ("panel, stand", dict(kind="panel", size=[.4, .3], y=1.45, z=.7, stand=True, tilt_deg=10, lumens=300, cct=5000)), ("globe", dict(kind="pendant", size=[.3, .7, .3], y=2.75, z=.7, lumens=300, cct=2900)), ("shade", dict(kind="pendant", style="shade", size=[.34, .8, .34], y=2.75, z=.7, lumens=300, cct=2900)), ("tube", dict(kind="tube", y=2.2, z=.035, length=1.2, lumens=500, cct=5500))],
    "wires": [
        ("fairy: wire and heap", dict(kind="fairy", lumens=30, cct=2300, spacing=.09, w=.8, points=[[-.35, 1.5, .012], [-.1, 1.42, .012], [.15, 1.5, .012], [.3, 1.2, .012], [.32, .4, .012], [.25, .01, .2]], heaps=[{"pos": [0, 0, .45], "size": [.45, .06, .3], "bulbs": 50}])), ("string_lights: off", dict(kind="string_lights", w=.6, points=[[-.25, 1.5, .012], [0, 1.4, .012], [.25, 1.5, .012]])), ("cable", dict(kind="cable", w=.5, points=[[-.2, 1.0, .006], [-.18, .4, .006], [-.1, .01, .1], [.15, .005, .3], [.2, .005, .1]], mat={"kind": "plastic", "color": "#e9e7e2"}))]}


def width(o): return o.get("w") or spec.size_of(o)[0] if o["kind"] != "tube" else o.get("length", 1.2)


def scene_of(name):
    """room.json for one row, and the camera that sees all of it."""
    x = 0; objs, lights, marks = [], [], []; small = name.startswith("clutter"); gap = .05 if small else .22
    for i, (label, q) in enumerate(ROWS[name]):
        o = {k: v for k, v in q.items() if k not in ("y", "z", "w")}; w, h, d = spec.size_of(o) if o["kind"] in spec.KINDS or len(o.get("size", ())) == 3 else (*(o.get("size") or [.2, .2])[:2], .1); W = max(width(q), d * abs(math.sin(math.radians(o.get("yaw_deg", 0))))); x += W / 2
        off = q.get("z") or (d / 2 + (.02 if "y" not in q else .0005) + (.1 if o.get("yaw_deg") else 0)); o.update(id=f"{i} {o['kind']}", name=f"{i} {o['kind']}", pos=[x, q.get("y", 0), off])
        if "points" in o: o["points"] = [[p[0] + x, p[1], p[2]] for p in o["points"]]
        if "heaps" in o: o["heaps"] = [{**h, "pos": [h["pos"][0] + x, *h["pos"][1:]]} for h in o["heaps"]]
        (lights if o["kind"] in spec.LIGHTS else objs).append(o); marks.append((label, x, off + d / 2 + .03, q)); x += W / 2 + gap
    if name == "soft": k = next(o for o in objs if o["kind"] == "mattress"); mx, _, mz = k["pos"]; objs += [dict(id="p", kind="pillow", pos=[mx - .1, .115, .32], size=[.62, .16, .4], yaw_deg=6, on=k["id"]), dict(id="p2", kind="pillow", pos=[mx + .2, .12, .16], size=[.5, .16, .36], stand_deg=70, mat={"kind": "stripes", "bands": [["#d9cfc4", 2], ["#7d5a5a", 1], ["#4a4650", .5]], "unit_m": .02}, on=k["id"]), dict(id="b", kind="blanket", pos=[mx + .1, .11, 1.25], size=[.8, .26, .8], mat={"kind": "quilt", "motif_m": .3}, on=k["id"])]
    X = x - gap; D = 3.2 if not small else 1.2; H = 3.4 if not small else 1.2; pad = .35 if not small else .12
    dim = name in ("lamps", "wires"); E = 700 if dim else 6500 if not small else 900
    lights += [dict(id="key", kind="panel", size=[1.2, 1.2] if not small else [.5, .5], pos=[-pad * .3, H - .25, D * .95], yaw_deg=145, tilt_deg=32, lumens=E, cct=5200), dict(id="fill", kind="panel", size=[2, 1.4] if not small else [.7, .5], pos=[X + pad * .3, H * .7, D * .98], yaw_deg=205, tilt_deg=12, lumens=E * .5, cct=5600)]
    J = dict(schema=spec.SCHEMA, room=dict(polygon_xz=[[-pad, 0], [X + pad, 0], [X + pad, D], [-pad, D]], height=max(H, 1.6), wall_mat=CREAM, ceiling_mat={"kind": "plaster", "color": "#f4f2ec"}, floor_mat={"kind": "wood_planks", "color": "#a58462"} if name == "seats" else {"kind": "paint", "color": "#c9c6bf", "rough": .5}, skirting=.08 if not small else 0),
             objects=objs, lights=lights, light_presets={"Studio": {"lights": {l["id"]: {"on": l.get("on", True)} for l in lights}, "wb": 5000}})
    return J, marks, X, D, H, small


def camera(X, small, long, top, front):
    """Just wide enough for the row, from a little above."""
    s = bpy.context.scene; c = bpy.data.cameras.new("c"); o = bpy.data.objects.new("c", c); s.collection.objects.link(o); s.camera = o; c.lens = 60; c.sensor_width = 36; W = X + (.5 if not small else .12); pitch = math.radians(11 if not small else 24); H = top + front * math.sin(pitch) * 1.5 + (.22 if not small else .06); H = max(H, W * .3)
    dist = W * 60 / 36 + front * .5; at = Vector((X / 2, -front * .5, H / 2 - front * math.sin(pitch) * .75 - (.08 if not small else .02))); o.location = at + dist * Vector((0, -math.cos(pitch), math.sin(pitch))); S.aim(o, at); s.render.resolution_x = long; s.render.resolution_y = int(long * min(.8, H / W))


def check(ids, J):
    """Sizes as asked, standing on what they should stand on."""
    bad = []; dg = bpy.context.evaluated_depsgraph_get()
    for q in J["objects"]:
        o = ids[q["id"]]; me = o.data; co = [v.co for v in me.vertices]; lo = [min(c[i] for c in co) for i in range(3)]; hi = [max(c[i] for c in co) for i in range(3)]
        if q["kind"] in ("cable", "string_lights"): continue
        w, h, d = spec.size_of(q); got = [hi[0] - lo[0], hi[2] - lo[2], hi[1] - lo[1]]
        want = [w, h, d]; slack = {"plant": .6, "curtain": 9, "note_grid": 9, "laptop": .3, "rug": .2, "mug": .5, "pillow": 9, "fan": .15, "wardrobe": .1, "cabinet": .1, "desk": .05, "suitcase": .06, "bed": .03, "sofa": .07, "office_chair": .09, "chair": .03, "box": .03}.get(q["kind"], .02)
        for n, g, t in zip("whd", got, want):
            if q["kind"] == "clutter" and q["proxy"] in ("flask", "papers", "coil", "headphones", "bag", "clock", "tube", "pens", "pen_holder", "shoes", "books"): slack = .25 if q["proxy"] != "flask" else .6
            if abs(g - t) > max(.006, slack * t): bad.append(f"{q['id']}: {n} is {g:.3f}, asked for {t:.3f}")
        if spec.MOUNTED.get(q["kind"]) != "top" and q["kind"] != "note_grid" and abs(lo[2]) > .006: bad.append(f"{q['id']}: underside at {lo[2] * 1000:.0f} mm")
        bm = bmesh.new(); bm.from_mesh(me); flat = sum(f.calc_area() < 1e-12 for f in bm.faces); bm.free()
        if flat > .02 * len(me.polygons): bad.append(f"{q['id']}: {flat} faces without area")
    return bad


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out", nargs="?"); ap.add_argument("--rows"); ap.add_argument("--engine", default="CYCLES"); ap.add_argument("--long", type=int, default=1280); ap.add_argument("--samples", type=int); a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    seen = {q["kind"] for r in ROWS.values() for _, q in r} | {"pillow", "window"}; missing = (set(spec.KINDS) | set(spec.LIGHTS)) - seen - {"mesh"}; bad = [f"not in the gallery: {k}" for k in sorted(missing)]
    rows = []
    for n in a.rows.split(",") if a.rows else ROWS:
        t = time.time(); J, marks, X, D, H, small = scene_of(n); log = io.StringIO()
        with contextlib.redirect_stdout(log): ids = S.build(J)
        for k in ("key", "fill"): ids[k].hide_render = ids[k].hide_viewport = True      # the studio lights shine, their bodies stay out of the picture
        bad += [l for l in log.getvalue().splitlines() if l.startswith("BLEND")] + check(ids, J); print(f"GALLERY {n}: {len(J['objects']) + len(J['lights'])} things, {sum(len(o.data.polygons) for o in bpy.data.objects if o.type == 'MESH')} faces, {time.time() - t:.1f} s", flush=True)
        if a.out:
            camera(X, small, a.long, max((q.get("y", 0) if q["kind"] not in ("fan", "pendant") else q["y"] - .05) + (spec.size_of(q)[1] if q["kind"] not in ("tube", "fan", "pendant", "fairy") else .05) if "points" not in q else max(p[1] for p in q["points"]) for _, _, _, q in marks), max(z for _, _, z, _ in marks) + .1); s = bpy.context.scene; t = time.time(); os.makedirs(a.out, exist_ok=True)
            bpy.context.view_layer.update(); y = [world_to_camera_view(s, s.camera, o.matrix_world @ Vector(c)).y for o in s.objects if o.get("rt_id") and o.type == "MESH" and o["rt_id"] not in ("key", "fill") for c in o.bound_box]
            rows.append({"row": n, "top": round(max(0, .93 - max(y)), 3), "marks": [(t, round(world_to_camera_view(s, s.camera, Vector((x, -z, 0))).x, 4)) for t, x, z, _ in marks if t]}); json.dump(rows, open(os.path.join(a.out, "rows.json"), "w"))
            if a.engine == "SKETCH": bpy.context.view_layer.update(); buffers.save(buffers.sketch(s, s.camera, a.long), os.path.join(os.path.abspath(a.out), n + "_sketch.jpg")); print(f"GALLERY {n} sketched in {time.time() - t:.1f} s", flush=True); continue
            RR.settings(s, a.engine, a.samples or (48 if a.engine == "CYCLES" else 32)); s.view_settings.exposure = RR.meter(s, engine=a.engine, samples=6, target=.36); t = time.time(); RR.still(s, os.path.join(os.path.abspath(a.out), n + ".jpg"), 90); print(f"GALLERY {n} rendered in {time.time() - t:.1f} s, exposure {s.view_settings.exposure:.2f}", flush=True)
    print("\n".join("BAD " + b for b in bad) if bad else "GALLERY ALL OK"); return 1 if bad else 0


if __name__ == "__main__": sys.exit(main())
