"""A stylised mannequin the size of a person: standing, seated (hands in lap) or talking (seated, one hand up).
All poses are meshes of ONE object called "Subject": swap `obj.data` to change the pose. Every pose mesh carries its
keypoints (eyes, chin, head_top, neck, chest, hips, knees, hands, feet) as custom properties `kp_<name>` in local metres,
so a composition score never has to detect a person. Front = -y, origin on the floor under the hips."""
import math
import bpy, bmesh
from mathutils import Matrix, Vector, noise
from .geometry import Mesh, curve, rx

SKIN = {"kind": "skin", "color": "#a87b60"}
LIPS = {"kind": "skin", "color": "#8f5a4b"}
SHIRT = {"kind": "fabric", "color": "#4d6a7d", "thread_mm": 1.1, "sheen": .2, "bump_mm": .2}
TROUSERS = {"kind": "fabric", "color": "#2b2f38", "thread_mm": 1.2, "sheen": .1, "bump_mm": .2}
HAIR = {"kind": "hair"}
SHOE = {"kind": "plastic", "color": "#d9d6cf", "rough": .6}


def _soft(m, parts, mat, voxel=.011, smooth=8, factor=.5, folds=0.0):
    """Fuse overlapping parts into one smooth skin (voxel remesh + smoothing) and add it to the Mesh builder."""
    t = Mesh("_tmp")
    for kind, *a in parts:
        if kind == "tube": t.tube(a[0], a[1], mat, seg=20); [t.blob((r,) * 3, p, mat, seg=20) for p, r in ((a[0][0], a[1][0]), (a[0][-1], a[1][-1]))]
        else: t.blob(a[0], a[1], mat, rot=a[2] if len(a) > 2 else None, power=a[3] if len(a) > 3 else 2.0, seg=32)
    o = t.finish(weighted=False)
    r = o.modifiers.new("r", "REMESH"); r.mode = "VOXEL"; r.voxel_size = voxel
    s = o.modifiers.new("s", "SMOOTH"); s.factor = factor; s.iterations = smooth
    dg = bpy.context.evaluated_depsgraph_get(); ev = o.evaluated_get(dg)
    b = bmesh.new(); b.from_mesh(ev.to_mesh()); ev.to_mesh_clear()
    for l in list(b.loops.layers.uv): b.loops.layers.uv.remove(l)
    me = o.data; bpy.data.objects.remove(o); bpy.data.meshes.remove(me)
    if folds:      # soft cloth folds: ridged noise, stretched so that creases run downwards
        b.normal_update(); top = max(v.co.z for v in b.verts)
        for v, n in [(v, v.normal.copy()) for v in b.verts]:
            q = Vector((v.co.x * 11, v.co.y * 11, v.co.z * 5)); w = noise.noise(q * .6); v.co += n * folds * min(1, (top - v.co.z) / .15) * (1 - 2.2 * abs(noise.noise(q + Vector((w, w, 1.7 * w)) * 1.4)))
    m._add(b, mat, None)


def pose_points(pose, H, seat_h=.47):
    k = H / 1.75; P = {}
    if pose == "standing":
        hip = Vector((0, 0, .93 * k)); lean = 0
        for s, n in ((-1, "l"), (1, "r")):
            P["hip_" + n] = Vector((s * .085 * k, 0, .91 * k)); P["knee_" + n] = Vector((s * .1 * k, -.02 * k, .50 * k)); P["ankle_" + n] = Vector((s * .115 * k, .02 * k, .08 * k))
    else:
        hip = Vector((0, .05, seat_h + .10 * k)); lean = .02
        for s, n in ((-1, "l"), (1, "r")):
            P["hip_" + n] = hip + Vector((s * .09 * k, 0, -.01)); P["knee_" + n] = Vector((s * .13 * k, hip.y - .43 * k, max(.51 * k, seat_h + .05))); P["ankle_" + n] = Vector((s * .13 * k, hip.y - .42 * k, .08 * k))
    up = lambda z, y=0.0, x=0.0: hip + Vector((x * k, (y + lean * z / .5) * k, z * k))
    P["hips"] = hip; P["waist"] = up(.18, -.005); P["chest"] = up(.36, .0); P["neck"] = up(.565, .012); P["head"] = up(.705, -.018); P["head_top"] = up(.82, -.01)
    P["chin"] = up(.6, -.085); P["eyes"] = up(.71, -.108)
    for s, n in ((-1, "l"), (1, "r")):
        P["shoulder_" + n] = sh = up(.475, .012, s * .168)
        if pose == "standing": P["elbow_" + n] = sh + Vector((s * .06, .03, -.29)) * k; P["hand_" + n] = P["elbow_" + n] + Vector((s * .0, -.07, -.25)) * k
        elif pose == "talking" and s == 1: P["elbow_" + n] = sh + Vector((.07, -.03, -.28)) * k; P["hand_" + n] = P["elbow_" + n] + Vector((-.05, -.22, .11)) * k
        else: P["elbow_" + n] = sh + Vector((s * .05, -.03, -.29)) * k; P["hand_" + n] = P["elbow_" + n] + Vector((-s * .13, -.22, -.03)) * k
    return P, k


def build_mesh(pose, H=1.75, seat_h=.47):
    P, k = pose_points(pose, H, seat_h); m = Mesh("Subject." + pose); V = Vector
    # legs + pelvis
    parts = []
    for n in "lr":
        parts.append(("tube", curve([P["hip_" + n], P["hip_" + n].lerp(P["knee_" + n], .5) + V((0, -.008, 0)), P["knee_" + n]], 4), [x * k for x in (.092, .09, .087, .084, .08, .075, .07, .065, .061)]))
        a = P["ankle_" + n]; parts.append(("tube", curve([P["knee_" + n], P["knee_" + n].lerp(a, .4) + V((0, .012, 0)), a + V((0, 0, .02))], 4), [x * k for x in (.061, .064, .066, .065, .062, .058, .053, .049, .048)]))
    parts.append(("blob", (.155 * k, .112 * k, .11 * k), P["hips"] + V((0, .01, .03 * k)), None, 2.6))
    _soft(m, parts, TROUSERS, folds=.0035)
    # torso + sleeves
    parts = [("blob", (.152 * k, .108 * k, .16 * k), P["chest"] + V((0, .012, -.01)), None, 2.4), ("blob", (.145 * k, .1 * k, .19 * k), P["waist"], None, 2.4),
             ("blob", (.15 * k, .112 * k, .075 * k), P["hips"] + V((0, .006, .09 * k)), None, 2.5), ("tube", [P["neck"] + V((0, .002, -.085)) * k, P["neck"] + V((0, .004, -.05)) * k], [.07 * k, .058 * k])]
    for n in "lr":
        s = P["shoulder_" + n]; e = P["elbow_" + n]; c = P["chest"] + V((0, .008, .07)) * k; nb = P["neck"] + V((0, .012, -.055)) * k
        parts += [("tube", [c.lerp(s, .3), s], [.075 * k, .054 * k]), ("tube", [nb, s + V((0, 0, .008)) * k], [.046 * k, .044 * k]), ("tube", curve([s, s.lerp(e, .5), s.lerp(e, .74)], 4), [x * k for x in (.056, .056, .056, .056, .057, .057, .058, .058, .059)])]
    _soft(m, parts, SHIRT, smooth=10, folds=.0065)
    # arms, hands
    parts = []
    for n, sx in (("l", -1), ("r", 1)):
        s = P["shoulder_" + n]; e = P["elbow_" + n]; h = P["hand_" + n]; d = (h - e).normalized()
        parts += [("tube", [s.lerp(e, .6), e], [.043 * k, .038 * k]), ("tube", [e, e.lerp(h, .4), h], [.038 * k, .036 * k, .025 * k])]
        side = d.cross(V((0, 0, 1))); side = (side if side.length > .3 else V((0, 1, 0))).normalized(); palm = side.cross(d).normalized()     # palm normal, pointing down or inwards
        if palm.z > .05: palm = -palm
        R = Matrix((side, palm, d)).transposed(); at = lambda x, y, z: h + (side * x + palm * y + d * z) * k; th = -1 if side.x * sx > 0 else 1
        parts.append(("blob", (.040 * k, .0155 * k, .046 * k), at(0, 0, .045), R, 2.7))
        for i in range(4):       # relaxed, slightly curled fingers
            x = (i - 1.5) * .0195; L = (.068, .076, .072, .058)[i if th < 0 else 3 - i]; parts.append(("tube", curve([at(x * .95, 0, .075), at(x * 1.05, .004, .085 + L * .45), at(x * 1.05, .026, .085 + L * .95)], 4), [.0095 * k] * 5 + [.0085 * k] * 3 + [.0075 * k]))
        parts.append(("tube", curve([at(th * .025, .004, .02), at(th * .052, .012, .055), at(th * .056, .022, .088)], 4), [.013 * k] * 4 + [.0105 * k] * 4 + [.009 * k]))
    _soft(m, parts, SKIN, voxel=.0052, smooth=4)
    # head: a friendly shop-window figure, not a portrait. Real proportions and a real nose (nose shadows decide a lighting
    # set-up), simple dark eyes that show where he looks
    c = P["head"]; q = lambda x, y, z: c + V((x, y, z)) * k
    parts = [("blob", (.074 * k, .094 * k, .105 * k), q(0, .012, .018), None, 2.1), ("blob", (.059 * k, .07 * k, .078 * k), q(0, -.022, -.046), None, 2.3), ("blob", (.026 * k, .02 * k, .016 * k), q(0, -.074, -.1)),
             ("tube", [P["neck"] + V((0, .008, -.09)) * k, q(0, .014, -.05)], [.053 * k, .05 * k]), ("tube", [q(0, -.082, .012), q(0, -.1015, -.022)], [.008 * k, .0125 * k]), ("blob", (.0155 * k, .009 * k, .008 * k), q(0, -.0925, -.027)),
             ("blob", (.052 * k, .012 * k, .012 * k), q(0, -.0735, .026))]
    for s in (-1, 1): parts += [("blob", (.009 * k, .02 * k, .03 * k), q(s * .076, .018, -.008))]
    _soft(m, parts, SKIN, voxel=.0042, smooth=11)
    for s in (-1, 1):
        m.blob((.0058 * k, .0045 * k, .0078 * k), q(s * .0315, -.0775, -.0005), {"kind": "paint", "color": "#1d1411", "rough": .08}, seg=20)
        m.tube(curve([q(s * .0165, -.0865, .0275), q(s * .033, -.0845, .0315), q(s * .0505, -.0735, .0265)], 4), [.0018 * k] + [.0026 * k] * 7 + [.0014 * k], HAIR, seg=8)
    m.tube(curve([q(-.021, -.0835, -.0615), q(-.010, -.0905, -.063), q(0, -.0925, -.0635), q(.010, -.0905, -.063), q(.021, -.0835, -.0615)], 4), [.0012 * k, .0018 * k, .0024 * k] + [.003 * k] * 11 + [.0024 * k, .0018 * k, .0012 * k], LIPS, seg=8)
    _soft(m, [("blob", (.081 * k, .1 * k, .088 * k), q(0, .024, .046), None, 2.2), ("blob", (.079 * k, .07 * k, .075 * k), q(0, .046, -.005), None, 2.3), ("blob", (.066 * k, .045 * k, .026 * k), q(.01, -.042, .1), rx(-18))], HAIR, voxel=.006, smooth=8)
    nb = P["neck"] + V((0, .006, -.03)) * k      # t-shirt collar hides the seam
    m.tube([nb + V((.0635 * math.cos(t), .0635 * math.sin(t), .016 * math.sin(t))) * k for t in [2 * math.pi * i / 40 for i in range(40)]], .0105 * k, SHIRT, seg=12, closed=True)
    # shoes
    for n in "lr":
        a = P["ankle_" + n]; _soft(m, [("blob", (.045 * k, .13 * k, .04 * k), V((a.x, a.y - .065 * k, .04 * k)), None, 2.6), ("blob", (.043 * k, .06 * k, .05 * k), V((a.x, a.y, .055 * k)))], SHOE, voxel=.009, smooth=5)
    o = m.finish(weighted=False); me = o.data; bpy.data.objects.remove(o)
    for n, p in P.items(): me["kp_" + n] = [round(x, 4) for x in p]
    me["rt_pose"] = pose; me["rt_height"] = H; me.use_fake_user = True
    return me


def add_subject(height=1.75, pose="talking", seat_h=.47, collection=None):
    meshes = {p: build_mesh(p, height, seat_h) for p in ("standing", "seated", "talking")}
    o = bpy.data.objects.new("Subject", meshes[pose]); (collection or bpy.context.scene.collection).objects.link(o)
    o["rt_role"] = "subject"; return o


def keypoints_world(obj):
    return {k[3:]: obj.matrix_world @ Vector(obj.data[k]) for k in obj.data.keys() if k.startswith("kp_")}
