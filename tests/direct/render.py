"""Look at planned shots: Blender -b --factory-startup --python tests/direct/render.py -- room.json plan.json outdir [--root folder of the meshes] [--samples 32] [--long 640] [--only text]
Builds the room once per shot exactly as the shot wants it (cleared up, chair moved, lamps placed, person in place), meters like a phone and renders with Cycles. plan.json: {"shots", "light_presets"}."""
import argparse, json, os, re, sys, time
import bpy
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from roomtwin import spec
from roomtwin.blend import rendering as RR, scene as S

ap = argparse.ArgumentParser(); ap.add_argument("room"); ap.add_argument("plan"); ap.add_argument("out"); ap.add_argument("--root"); ap.add_argument("--samples", type=int, default=32); ap.add_argument("--long", type=int, default=640); ap.add_argument("--only")
a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:]); J = json.load(open(a.room)); P = json.load(open(a.plan)); os.makedirs(a.out, exist_ok=True)


def staged(J, shot, preset):
    """The room as it is while this shot is filmed, with this one shot in it."""
    K = spec.with_dress(spec.with_dress(spec.with_preset(J, preset), shot.get("dress")), shot.get("moves")); p = shot.get("subject"); K["subject"] = {**(J.get("subject") or {}), **p, "hidden": False} if p else {**(J.get("subject") or {"pos": [0, 0, 0]}), "hidden": True}
    K["shots"] = [{k: v for k, v in shot.items() if k not in ("moves", "dress")} | {"preset": "now"}]; K["light_presets"] = {"now": {"lights": {o["id"]: {"on": o["on"]} for o in K["lights"]}, "wb": (preset if isinstance(preset, dict) else J["light_presets"].get(preset, {})).get("wb", 5000)}}; K["start_preset"] = "now"; return K


for n, shot in enumerate(P["shots"]):
    if a.only and a.only.lower() not in shot["name"].lower(): continue
    t = time.time(); preset = P["light_presets"].get(shot["preset"], shot["preset"]); ids = S.build(staged(J, shot, preset), root=a.root or os.path.dirname(os.path.abspath(a.room))); sc = bpy.context.scene; cam = ids["shot:" + shot["name"]]; RR.goto(sc, cam, a.long)
    sc.view_settings.exposure = RR.meter(sc, engine="CYCLES", samples=8); RR.settings(sc, "CYCLES", a.samples); f = os.path.join(a.out, f"{n + 1:02d}_" + re.sub(r"[^a-z0-9]+", "_", shot["name"].lower()).strip("_") + ".jpg"); RR.still(sc, os.path.abspath(f))
    print(f"SHOT {n + 1} {shot['name']}: exposure {sc.view_settings.exposure:.2f} (planned {shot.get('exposure')}), {time.time() - t:.1f} s -> {f}", flush=True)
