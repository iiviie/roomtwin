"""Blender -b --factory-startup --python roomtwin/blend/make.py -- rooms/demo/room.json out.blend [--render outdir] [--engine EEVEE|CYCLES] [--session A|B] [--tidy] [--cams cams.json [--photos dir]]
Builds the scene from JSON, packs it into one .blend, optionally renders every shot with its own light preset."""
import bpy, sys, os, time, json, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))      # the repo
from roomtwin.blend import scene as S, rendering as RR

ap = argparse.ArgumentParser(); ap.add_argument("json"); ap.add_argument("blend"); ap.add_argument("--render"); ap.add_argument("--engine", default="EEVEE")
ap.add_argument("--long", type=int, default=1280); ap.add_argument("--only"); ap.add_argument("--samples", type=int); ap.add_argument("--no-meter", action="store_true")
ap.add_argument("--session", help="movable things where they stood in this photo session"); ap.add_argument("--tidy", action="store_true", help="hide clothes and clutter"); ap.add_argument("--cams", help="cams.json: add the cameras of the photos (hidden collection)"); ap.add_argument("--photos", help="folder with upright <name>.jpg: each photo can be laid half transparent over the view of its camera (panel button; never in renders)")
a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
t = time.time(); ids = S.build(a.json, session=a.session, tidy=a.tidy, cams=a.cams); sc = bpy.context.scene
print(f"BUILD {time.time() - t:.1f} s, {len(sc.objects)} objects, {sum(len(o.data.polygons) for o in sc.objects if o.type == 'MESH')} faces, {len(bpy.data.materials)} materials")
for o in (bpy.data.collections["Photo cameras"].objects if a.photos and a.cams else ()):
    f = os.path.join(os.path.abspath(a.photos), o.name + ".jpg")
    if os.path.exists(f): b = o.data.background_images.new(); b.image = bpy.data.images.load(f, check_existing=True); b.alpha = .5; b.display_depth = "FRONT"; b.frame_method = "FIT"
if not a.no_meter: RR.meter_presets(sc)
RR.default_view(sc)
bpy.ops.file.pack_all(); os.makedirs(os.path.dirname(os.path.abspath(a.blend)), exist_ok=True); bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.blend), compress=True)
print(f"SAVED {a.blend} {os.path.getsize(a.blend) / 1e6:.1f} MB")
if a.render:
    for o in sorted(bpy.data.collections["Shots"].objects, key=lambda o: o.name):
        if a.only and a.only not in o.name: continue
        RR.goto(sc, o, a.long); RR.settings(sc, a.engine, a.samples)
        f = os.path.join(os.path.abspath(a.render), o.name.replace(" ", "_") + f"_{a.engine.lower()}.jpg"); t = time.time(); RR.still(sc, f)
        print(f"RENDER {o.name} {a.engine} {sc.render.resolution_x}x{sc.render.resolution_y} {time.time() - t:.1f} s exposure {sc.view_settings.exposure:.2f}")
