"""Blender -b --factory-startup --python roomtwin/blend/make.py -- rooms/demo/room.json out.blend [--render outdir] [--engine EEVEE|CYCLES] [--session A|B] [--tidy] [--cams cams.json [--photos dir]]
Builds the scene from JSON and packs it into one .blend that opens on shot 1. On the way it meters every shot, measures the bounced light of every light set-up for the live view, and
writes all shots into the timeline. --quick leaves the two measurements out; --write-exposure puts the exposures into the room.json. Final pictures of all shots: python -m roomtwin.blend.finals."""
import bpy, sys, os, time, json, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))      # the repo
from roomtwin.blend import bounce, scene as S, rendering as RR, timeline


def write_exposure(path, out):
    """Put the measured exposures into the shots of this room.json, and into the parts it is made of, so that building it again keeps them. The files keep their formatting."""
    d = os.path.join(os.path.dirname(os.path.abspath(path)), "parts"); n = 0
    for f in [path] + sorted(os.path.join(d, q) for q in (os.listdir(d) if os.path.isdir(d) else ()) if q.endswith(".json")):
        t = open(f, encoding="utf-8").read(); J = json.loads(t); L = [s for s in (J.get("shots") or [] if isinstance(J, dict) else []) if s["name"] in out]
        if not L: continue
        ascii_ = json.dumps(J, indent=1) == t.rstrip("\n"); n += len(L)
        for s in L: s["exposure"] = out[s["name"]]
        open(f, "w", encoding="utf-8").write(json.dumps(J, indent=1, ensure_ascii=ascii_) + "\n" * t.endswith("\n"))
    print(f"EXPOSURE written into {n} shots of {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("json"); ap.add_argument("blend"); ap.add_argument("--render"); ap.add_argument("--engine", default="EEVEE")
    ap.add_argument("--long", type=int, default=1280); ap.add_argument("--only"); ap.add_argument("--samples", type=int); ap.add_argument("--quick", "--no-meter", action="store_true", help="do not measure exposures and bounced light"); ap.add_argument("--write-exposure", action="store_true", help="write the measured exposure of every shot into the room.json")
    ap.add_argument("--session", help="movable things where they stood in this photo session"); ap.add_argument("--tidy", action="store_true", help="hide clothes and clutter"); ap.add_argument("--cams", help="cams.json: add the cameras of the photos (hidden collection)"); ap.add_argument("--photos", help="folder with upright <name>.jpg: each photo can be laid half transparent over the view of its camera (panel button; never in renders)")
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
    t = time.time(); ids = S.build(a.json, session=a.session, tidy=a.tidy, cams=a.cams); sc = bpy.context.scene
    print(f"BUILD {time.time() - t:.1f} s, {len(sc.objects)} objects, {sum(len(o.data.polygons) for o in sc.objects if o.type == 'MESH')} faces, {len(bpy.data.materials)} materials")
    for o in (bpy.data.collections["Photo cameras"].objects if a.photos and a.cams else ()):
        f = os.path.join(os.path.abspath(a.photos), o.name + ".jpg")
        if os.path.exists(f): b = o.data.background_images.new(); b.image = bpy.data.images.load(f, check_existing=True); b.alpha = .5; b.display_depth = "FRONT"; b.frame_method = "FIT"
    if not a.quick:
        bounce.bake(sc); out = RR.meter_shots(sc)
        if a.write_exposure: write_exposure(a.json, out)
    timeline.write(sc); RR.default_view(sc)
    bpy.ops.file.pack_all(); os.makedirs(os.path.dirname(os.path.abspath(a.blend)), exist_ok=True); timeline.wake(sc); bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.blend), compress=True); timeline.sleep(sc)      # in the file the keyframes are awake: they are all there is without the add-on
    print(f"SAVED {a.blend} {os.path.getsize(a.blend) / 1e6:.1f} MB, {time.time() - t:.0f} s in all")
    for o in list(bpy.data.collections["Shots"].objects) if a.render else ():
        if a.only and a.only not in o.name: continue
        t = time.time(); f = os.path.join(os.path.abspath(a.render), o.name.replace(" ", "_").replace("/", "_") + f"_{a.engine.lower()}.jpg"); RR.picture(f, o, a.engine, a.samples, a.long)
        print(f"RENDER {o.name} {a.engine} {sc.render.resolution_x}x{sc.render.resolution_y} {time.time() - t:.1f} s exposure {sc.view_settings.exposure:.2f}")
