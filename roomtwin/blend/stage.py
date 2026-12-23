"""Shows a planned shot the way it was planned: camera, frame shape, light set-up, exposure, the person, and what has to be moved or carried out first.

show() only writes plain numbers on objects that are already there, takes a few milliseconds and does not ask Blender to update anything. So it can run
inside a frame change (timeline.py), and everything it does can also be written down as keyframes."""
import json, math
import bpy
from mathutils import Vector
from . import phone, scene as S, subject, timeline


def show(sc, cam, long_side=None):
    """Make `cam` (a shot, or any camera) what the scene shows. Whatever the shot before moved goes back first."""
    timeline.sleep(sc); sc.camera = cam; phone.apply_aspect(sc, cam.data.get("rt_aspect", "16:9"), long_side or max(sc.render.resolution_x, sc.render.resolution_y)); S.put_back(sc)
    name = cam.get("rt_preset") or sc.get("rt_preset")
    if name in json.loads(sc.get("rt_presets", "{}")): S.apply_preset(sc, name)
    if "rt_subject" in cam: pose(sc, json.loads(cam["rt_subject"]), cam)
    things = {o["rt_id"]: o for o in sc.objects if "rt_id" in o}
    for c in json.loads(cam.get("rt_changes", "[]")):
        o = things.get(c["id"])
        if not o: print(f"BLEND shot {cam.name}: {c['id']} is not in this file, so it cannot be moved"); continue
        S.take_away(o) if c["do"] == "take_away" else S.move(o, c.get("pos"), c.get("yaw_deg"))
    if "rt_exposure" in cam: sc.view_settings.exposure = cam["rt_exposure"]
    sc["rt_shown"] = cam.name; L = bpy.data.collections.get("Shots"); i = list(L.objects).index(cam) if L and cam.name in L.objects else None
    if i is not None: sc["rt_shot_index"] = i      # the line that is lit in the panel's list


def pose(sc, q, cam=None):
    """The person as the shot wants them: q = the shot's `subject`, or None for a picture without anybody."""
    p = S.person()
    if not p: return
    S.hide(p, not q)
    if not q: return
    p.location = S.p_z(q["pos"]); p.rotation_euler.z = math.radians(q.get("yaw_deg", 0)); subject.set_pose(p, q.get("pose"), q.get("seat_h"))
    S.bring_chair(sc, q.get("seat"))      # a shot that says where the chair goes overrules this right after
