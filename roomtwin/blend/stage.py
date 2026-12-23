"""Shows a planned shot the way it was planned: camera, frame shape, light set-up, exposure, the person, and what has to be moved or carried out first.

show() only writes plain numbers on objects that are already there, takes a few milliseconds and does not ask Blender to update anything. So it can run
inside a frame change (timeline.py), and everything it does can also be written down as keyframes."""
import json, math
import bpy
from mathutils import Vector
from . import phone, scene as S, subject, timeline


def at_home(sc):
    """The light set-up the room starts with: what a view gets that says nothing about its light."""
    P = json.loads(sc.get("rt_presets", "{}")); n = json.loads(sc.get("rt_json", "{}")).get("start_preset"); return n if n in P else next(iter(P), None)


def show(sc, cam, long_side=None):
    """Make `cam` (a shot, or any camera) what the scene shows. Whatever the shot before moved goes back first, and so does the camera of this one: a shot always comes back as it was planned or kept."""
    timeline.sleep(sc); sc.camera = cam
    if "rt_shot" in cam: S.place_shot(cam, json.loads(cam["rt_shot"]))
    phone.apply_aspect(sc, cam.data.get("rt_aspect", "16:9"), long_side or max(sc.render.resolution_x, sc.render.resolution_y)); S.put_back(sc)
    name = cam.get("rt_preset") or (at_home(sc) if cam.get("rt_role") in ("shot", "photo") else sc.get("rt_preset"))      # a camera somebody added himself keeps the light that is there
    if name in json.loads(sc.get("rt_presets", "{}")): S.apply_preset(sc, name)
    if "rt_subject" in cam: pose(sc, json.loads(cam["rt_subject"]), cam)
    things = {o["rt_id"]: o for o in sc.objects if "rt_id" in o}
    for c in json.loads(cam.get("rt_changes", "[]")):
        o = things.get(c["id"])
        if not o: print(f"BLEND shot {cam.name}: {c['id']} is not in this file, so it cannot be moved"); continue
        S.take_away(o) if c["do"] == "take_away" else S.move(o, c.get("pos"), c.get("yaw_deg"))
        if o.get("rt_kind") in ("desk", "table") and S.person() and not S.person().hide_render: settle(sc, cam=cam)      # the hands follow the table
    if "rt_exposure" in cam: sc.view_settings.exposure = cam["rt_exposure"]
    mirrors(sc, cam)
    sc["rt_shown"] = cam.name; sc["rt_shows"] = sc.get("rt_shows", 0) + 1; L = bpy.data.collections.get("Shots"); i = list(L.objects).index(cam) if L and cam.name in L.objects else None
    if i is not None: sc["rt_shot_index"] = i      # the line that is lit in the panel's list


def mirrors(sc, cam):
    """A mirror makes the live view draw the room once more, also when nobody sees it, and that takes as long as the room itself. So it only works where the shot looks into it."""
    C = S.world(cam).inverted(); f = cam.data.view_frame(scene=sc)[0]; tx, ty = 1.1 * abs(f.x / f.z), 1.1 * abs(f.y / f.z)
    for o in sc.objects:
        if o.type != "LIGHT_PROBE" or o.data.type != "PLANE": continue
        M = S.world(o); front = (M.inverted() @ S.world(cam).translation).z > 0; P = [C @ (M @ Vector((x / 4, y / 4, 0))) for x in range(-4, 5) for y in range(-4, 5)]
        o.hide_viewport = o.hide_render = not (front and any(p.z < 0 and abs(p.x) < -p.z * tx and abs(p.y) < -p.z * ty for p in P))


def pose(sc, q, cam=None):
    """The person as the shot wants them: q = the shot's `subject`, or None for a picture without anybody."""
    p = S.person()
    if not p: return
    S.hide(p, not q)
    if not q: return
    p.location = S.p_z(q["pos"]); p.rotation_euler.z = math.radians(q.get("yaw_deg", 0)); settle(sc, q.get("pose"), q.get("seat_h"), cam, away=(q.get("look") or json.loads(cam.get("rt_shot", "{}")).get("look")) == "away" if cam else False)
    S.bring_chair(sc, q.get("seat"))      # a shot that says where the chair goes overrules this right after


def settle(sc, pose=None, seat_h=None, cam=None, away=False, height=None):
    """Make the figure fit where it is now: hands on the table when it sits at one, face and eyes to the camera (away: past it). Call it after moving the person or the camera."""
    p = S.person(); cam = cam or sc.camera
    if not p: return
    subject.set_pose(p, pose, seat_h, table_ahead(sc, p) if (pose or p.data["rt_pose"]) != "standing" else None, height); M = S.world(p)
    subject.gaze(p, None if away or not cam else S.world(cam).translation, M)


def table_ahead(sc, p, reach=.50):
    """(height of the top, distance of its edge from the person's hips) of the desk or table in front of somebody who sits, None when there is none within reach."""
    M = S.world(p); best = None
    for o in sc.objects:
        if o.get("rt_kind") not in ("desk", "table") or o.hide_render: continue
        W = S.world(o); B = [Vector(q) for q in o.bound_box]; lo, hi = (Vector([f(q[i] for q in B) for i in range(3)]) for f in (min, max)); top = (W @ hi).z; I = W.inverted()
        if not .55 < top < .90: continue
        for y in [.02 * i for i in range(4, int(reach / .02) + 1)]:
            q = [I @ (M @ Vector((x, -y, top - .01))) for x in (-.13, .13)]
            if all(lo.x < v.x < hi.x and lo.y < v.y < hi.y for v in q):
                if not best or y < best[1]: best = (top, y)
                break
    return best
