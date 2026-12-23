"""The person in the room: a neutral adult, standing, seated or talking (seated, one hand up), looking at the phone.

Object "Subject" is the body; swap its mesh to change the pose. "Subject head" hangs on it and turns on its own, with the eyes on the head: gaze() turns both towards a point, so a body
that is turned away still talks to the camera. The body mesh carries keypoints (eyes, chin, head_top, neck, chest, hips, knees, hands, feet) as custom properties `kp_<name>` in local
metres, those of the head as it is turned now, so a composition score never has to detect a person. Front = -y, origin on the floor under the hips.
The shapes come from formulas: body.py (clothes, arms, hands), head.py (face, hair)."""
import json, math
import bpy
import numpy as np
from mathutils import Matrix, Vector
from . import body, head, materials
from .sdf import mesh as skin_of

SKIN = {"kind": "person_skin", "color": "#a87d64"}
SHIRT = {"kind": "fabric", "color": "#4d6a7d", "thread_mm": 1.1, "sheen": .2, "bump_mm": .15}
TROUSERS = {"kind": "fabric", "color": "#2b2f38", "thread_mm": 1.2, "sheen": .1, "bump_mm": .15}
HAIR = {"kind": "hair", "rough": .7}
SHOE = {"kind": "fabric", "color": "#3a3d44", "thread_mm": 1.5, "sheen": .1, "bump_mm": .2}
SOLE = {"kind": "plastic", "color": "#dedbd4", "rough": .6}
NAIL = {"kind": "paint", "color": "#c39a86", "rough": .35}
EYE = ({"kind": "paint", "color": "#c4bcb3", "rough": .10}, {"kind": "paint", "color": "#3a2417", "rough": .08}, {"kind": "paint", "color": "#060505", "rough": .05}, {"kind": "paint", "color": "#1d120b", "rough": .08})      # white, iris, pupil, dark rim of the iris


def person_skin(g, color="#a87d64", **_):
    """Skin: the "tint" of the mesh (lips, nose, lids) on a base colour, light that goes in a little, pores."""
    v = g.node("VertexColor", layer_name="tint").outputs[0]; r = g.noise(g.uv, 260, 3, .6)
    g.principled(color=g.mix(1.0, materials.srgb(color), v, "MULTIPLY"), rough=g.range(r, .3, .7, .54, .68), spec=.36, sss=.08, sss_scale=.004, normal=g.bump(r, .00007))


materials.KINDS["person_skin"] = person_skin


THIGH, SHANK, UPPER, FORE = .435, .425, .285, .255      # bone lengths of a 1.75 m adult, metres


def two_bones(a, c, l1, l2, pole):
    """Where the elbow or knee is, between a and c, bending towards `pole`. Pulls c closer when it is out of reach. -> (joint, c)"""
    d = c - a; L = min(d.length, .995 * (l1 + l2)); d = d.normalized(); c = a + d * L; x = (L * L + l1 * l1 - l2 * l2) / (2 * L); q = (pole - d * pole.dot(d)).normalized(); return a + d * x + q * math.sqrt(max(0, l1 * l1 - x * x)), c


def pose_points(pose, H, seat_h=.47, rest=None):
    """Joints of the figure. seat_h = height of what they sit on: chair .45, bean bag .3, edge of a floor mattress .12 (then the feet move forward and the knees come up).
    rest = (height of the table top in front, how far in front of the hips its edge is): a hand that has nothing to say lies there, not in the lap."""
    k = H / 1.75; P = {}; V = Vector
    if pose == "standing": hip = V((0, 0, .93 * k)); lean = .0
    else: hip = V((0, .05, seat_h + .095 * k)); lean = .02 + .16 * max(0, .42 - seat_h)      # on low seats people lean forward to stay in balance
    for s, n in ((-1, "l"), (1, "r")):
        P["hip_" + n] = hp = hip + V((s * .088 * k, 0, -.015 * k))
        if pose == "standing": P["knee_" + n] = V((s * (.098 + .004 * s) * k, -.018 * k, .50 * k)); P["ankle_" + n] = V((s * .118 * k, (.02 - .03 * (s > 0)) * k, .08 * k))
        else:
            reach = (.425 + .75 * max(0, .50 * k - hip.z) + .02 * s) * k; P["knee_" + n], P["ankle_" + n] = two_bones(hp, V((s * (.125 + .10 * max(0, .5 - hip.z)) * k, hp.y - reach, .08 * k)), THIGH * k, SHANK * k, V((s * .12, -.5, 1)))
    up = lambda z, y=0.0, x=0.0: hip + V((x * k, (y - lean * (z / .5) ** 1.3) * k, z * k))
    P["hips"] = hip; P["waist"] = up(.18, .005 + (.018 if pose != "standing" else 0)); P["chest"] = up(.36, .0); P["neck"] = up(.555, .012); P["head"] = up(.700, -.012); P["head_top"] = P["head"] + V((0, .004, .122)) * k
    P["chin"] = P["head"] + V((0, -.078, -.108)) * k; P["eyes"] = P["head"] + V((0, -.086, .004)) * k
    for s, n in ((-1, "l"), (1, "r")):
        P["shoulder_" + n] = sh = up(.468, .016, s * .163); th = P["hip_" + n].lerp(P["knee_" + n], .74)
        if pose == "standing": hand, pole = sh + V((s * .075, -.045, -.525)) * k, V((s * .5, 1, 0))
        elif pose == "talking" and s == 1 and not rest: hand, pole = sh + V((.02, -.27, -.20)) * k, V((.75, .35, -1))
        elif pose == "talking" and s == 1: hand, pole = V((.10 * k, min(sh.y - .28 * k, -rest[1] - .03), max(sh.z - .20 * k, rest[0] + .10))), V((.75, .35, -1))
        elif rest: hand, pole = V((s * (.150 if pose == "seated" else .125) * k, min(sh.y - .24 * k, -rest[1] - .10), rest[0] + .020 * k)), V((s * .9, .45, -.7))
        else: hand, pole = th + V((-s * .015, -.01, .092)) * k, V((s * .9, .6, -.6))
        P["elbow_" + n], P["hand_" + n] = two_bones(sh, hand, UPPER * k, FORE * k, pole)
    return P, k


# ------------------------------------------------------------------------------------------------ meshes

def _mesh(name, parts):
    """One Blender mesh from [(points, faces, material, tint or None)]; UVs in metres, projected from the side each face looks at."""
    V, L, S, M, T, mats, n = [], [], [], [], [], [], 0
    for v, f, m, t in parts:
        m = materials.make(m); mats += [m] * (m not in mats); f = np.asarray(f); V.append(v); L.append((f + n).ravel()); S.append(np.full(len(f), f.shape[1])); M.append(np.full(len(f), mats.index(m))); T.append(np.ones((len(v), 3)) if t is None else t); n += len(v)
    V, L, S, M = np.concatenate(V).astype(np.float32), np.concatenate(L).astype(np.int32), np.concatenate(S), np.concatenate(M); me = bpy.data.meshes.new(name); me.vertices.add(len(V)); me.vertices.foreach_set("co", V.ravel()); me.loops.add(len(L)); me.loops.foreach_set("vertex_index", L)
    start = np.concatenate([[0], np.cumsum(S)[:-1]]); me.polygons.add(len(S)); me.polygons.foreach_set("loop_start", start.astype(np.int32)); [me.materials.append(m) for m in mats]; me.polygons.foreach_set("material_index", M.astype(np.int32)); me.polygons.foreach_set("use_smooth", np.ones(len(S), bool)); me.update(calc_edges=True)
    N = np.empty(len(S) * 3, np.float32); me.polygons.foreach_get("normal", N); a = np.repeat(np.abs(N.reshape(-1, 3)).argmax(1), S); P = V[L]; uv = np.where((a == 0)[:, None], P[:, 1:], np.where((a == 1)[:, None], P[:, ::2], P[:, :2])); me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype(np.float32).ravel())
    c = np.ones((len(V), 4), np.float32); c[:, :3] = np.concatenate(T); me.color_attributes.new("tint", "FLOAT_COLOR", "POINT").data.foreach_set("color", c.ravel()); return me


def build_mesh(pose, H=1.75, seat_h=.47, rest=None):
    """The body in one pose, without the head."""
    P, k = pose_points(pose, H, seat_h, rest); J = {n: np.array(p, np.float32) for n, p in P.items()}; sit = pose != "standing"; parts = [(*skin_of(*body.shirt(J, k, sit), .0058 * k), SHIRT, None), (*skin_of(*body.trousers(J, k, sit), .0085 * k), TROUSERS, None)] + [(V, Q, SHIRT, None) for V, Q in body.seams(J, k)]
    for n, s in (("l", -1), ("r", 1)):
        d = J["hand_" + n] - J["elbow_" + n]
        if pose == "standing": hand = ((s * -.02, -.10, -1), (-s, .25, 0), False)
        elif pose == "talking" and s == 1: hand = ((-.10, -.80, .55), (-.62, .28, .66), True)
        elif rest: hand = ((-s * .38, -1, -.06), (0, 0, -1), False)
        else: q = J["knee_" + n] - J["hip_" + n]; q = q / np.linalg.norm(q); hand = (q + (-s * .25, 0, -.10), np.array((0, 0, -1.)) + np.array((0, -.35, 0)) * (q[2] > .1), False)
        f, lo, hi, tips = body.arm(J, n, s, k, hand); V, Q = skin_of(f, lo, hi, .0031 * k); red = np.exp(-(((V - J["hand_" + n]) ** 2).sum(-1)) / (.10 * k) ** 2)[:, None]; parts.append((V, Q, SKIN, 1 - red * (0, .05, .06)))
        for tip, along, r, palm in tips:      # finger nails
            R = body.frame(along, -palm); at = tip - palm * r * .62 + body.unit(along) * r * .10; g = lambda X, at=at, R=R, r=r: body.ball(X, at, (r * .74, r * .46, r * 1.05), R); parts.append((*skin_of(g, at - .013, at + .013, .0020), NAIL, None))
        top, sole = body.shoe(J, n, s, k); parts += [(*skin_of(*top, .0055 * k), SHOE, None), (*skin_of(*sole, .0055 * k), SOLE, None)]
    me = _mesh("Subject." + pose, parts); me["rt_pose"] = pose; me["rt_height"] = H; me["rt_seat_h"] = seat_h; me["rt_rest"] = json.dumps(rest); me.use_fake_user = True
    for n, p in P.items(): me["kp_" + n] = [round(x, 4) for x in p]
    return me


def _hairs(name, P, r0, r1):
    c = bpy.data.hair_curves.new(name); c.add_curves([P.shape[1]] * len(P)); c.attributes["position"].data.foreach_set("vector", P.astype(np.float32).ravel()); r = c.attributes.get("radius") or c.attributes.new("radius", "FLOAT", "POINT"); r.data.foreach_set("value", np.tile(np.linspace(r0, r1, P.shape[1]), len(P)).astype(np.float32)); c.materials.append(materials.make(HAIR)); return c


def build_head():
    """-> (head with hair cap, hairs, one eyeball), each around the point it turns about. Life size for 1.75 m."""
    D = head.load(); (fv, ff), (cv, cf) = D["face"], D["cap"]; o = np.array(head.PIVOT, np.float32); me = _mesh("Subject head", [(fv - o, ff, SKIN, head.tint(fv)), (cv - o, cf, HAIR, None)])
    t, a = np.meshgrid(np.radians([0, 4, 8, 11, 11.01, 15, 20, 25, 25.01, 28, 28.01, 36, 48, 62, 76, 90, 105, 120]), np.linspace(0, 2 * np.pi, 41)[:-1], indexing="ij"); r = head.R_EYE; V = np.stack([r * np.sin(t) * np.cos(a), -r * np.cos(t), r * np.sin(t) * np.sin(a)], -1).reshape(-1, 3); n, w = t.shape
    F = np.array([(i * w + j, i * w + (j + 1) % w, (i + 1) * w + (j + 1) % w, (i + 1) * w + j) for i in range(n - 1) for j in range(w)]); ring = np.repeat(np.degrees(t[:-1, 0]) + .5, w); kind = np.select([ring < 11.4, ring < 25.4, ring < 28.4], [2, 1, 3], 0)
    eye = _mesh("Subject eye", [(V, F[kind == q], EYE[q], None) for q in range(4)]); return me, _hairs("Subject hair", head.strands(cv, cf) - o, .00016, .00006), _hairs("Subject brows and lashes", np.concatenate([head.brows(head.face), head.lashes()]) - o, .00019, .00005), eye


# ------------------------------------------------------------------------------------------------ what others call

def set_pose(o, pose=None, seat_h=None, rest=None, height=None):
    """Change how the figure stands or sits. A new height, seat height or table is modelled on the spot (a few seconds) and kept in the file. The head keeps its direction."""
    now = o.data; pose = pose or now["rt_pose"]; h = now["rt_seat_h"] if seat_h is None else round(float(seat_h), 2); H = height or now["rt_height"]; rest = [round(float(rest[0]), 2), round(float(rest[1]) / .03) * .03] if rest and pose != "standing" else None
    old = next((m for m in bpy.data.meshes if m.get("rt_pose") == pose and abs(m["rt_height"] - H) < 1e-4 and (pose == "standing" or abs(m["rt_seat_h"] - h) < .011) and json.loads(m["rt_rest"]) == rest), None)
    o.data = old or build_mesh(pose, H, h, rest); q = json.loads(o.get("rt_gaze", "[0, 0, 0, 0]")); _turn(o, *q); return o


def _turn(o, yaw, pitch, eye_yaw, eye_pitch):
    """Turn head and eyes (degrees; yaw towards the figure's left, pitch up) and write down where eyes, chin and crown are now."""
    P, k = pose_points(o.data["rt_pose"], o.data["rt_height"], o.data["rt_seat_h"], json.loads(o.data["rt_rest"])); h = next((c for c in o.children if c.get("rt_part") == "head"), None); o["rt_gaze"] = json.dumps([round(v, 2) for v in (yaw, pitch, eye_yaw, eye_pitch)])
    at = P["head"] + Vector(head.PIVOT) * k - Vector((0, 0, .108)) * k; R = Matrix.Rotation(math.radians(yaw), 3, "Z") @ Matrix.Rotation(math.radians(-pitch), 3, "X")
    for n in ("head", "head_top", "chin", "eyes"): o.data["kp_" + n] = [round(x, 4) for x in at + R @ (P[n] - at)]
    if not h: return
    h.location = at; h.scale = (k,) * 3; h.rotation_euler = R.to_euler()
    for e in h.children:
        if e.get("rt_part") == "eye": e.rotation_euler = (math.radians(-eye_pitch), 0, math.radians(eye_yaw))


def gaze(o, target=None, body_at=None):
    """Look at a point in the world: the head turns most of the way, the eyes do the rest. None = straight ahead. Behind the shoulder nobody can look: then also straight ahead."""
    q = (0, 0, 0, 0)
    if target is not None:
        P, k = pose_points(o.data["rt_pose"], o.data["rt_height"], o.data["rt_seat_h"], json.loads(o.data["rt_rest"])); v = (body_at or o.matrix_world).inverted() @ Vector(target) - P["eyes"]; yaw = math.degrees(math.atan2(v.x, -v.y)); up = math.degrees(math.atan2(v.z, math.hypot(v.x, v.y)))
        if abs(yaw) <= 92: hy, hp = max(-66, min(66, yaw * .88)), max(-28, min(24, up * .7)); q = (hy, hp, max(-30, min(30, yaw - hy)), max(-20, min(20, up - hp)))
    _turn(o, *q)


def add_subject(height=1.75, pose="talking", seat_h=.47, collection=None):
    C = collection or bpy.context.scene.collection; o = bpy.data.objects.new("Subject", build_mesh(pose, height, round(float(seat_h), 2))); C.objects.link(o); o["rt_role"] = "subject"; H, hairs, brows, eye = build_head()

    def part(name, data, up, at=(0, 0, 0), what="part"): q = bpy.data.objects.new(name, data); C.objects.link(q); q.parent = up; q.location = at; q["rt_part"] = what; q.hide_select = True; return q
    h = part("Subject head", H, o, what="head"); part("Subject hair", hairs, h); part("Subject brows and lashes", brows, h)
    for s, n in ((-1, "right"), (1, "left")): part(f"Subject {n} eye", eye, h, Vector((s * float(head.EYE[0]), float(head.EYE[1]), float(head.EYE[2]))) - Vector(head.PIVOT), "eye")
    _turn(o, 0, 0, 0, 0); return o


def keypoints_world(obj):
    return {k[3:]: obj.matrix_world @ Vector(obj.data[k]) for k in obj.data.keys() if k.startswith("kp_")}
