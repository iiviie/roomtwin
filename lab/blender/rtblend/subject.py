"""A stylised mannequin the size of a person: standing, seated (hands in lap) or talking (seated, one hand up).
All poses are meshes of ONE object called "Subject": swap `obj.data` to change the pose. Every pose mesh carries its
keypoints (eyes, chin, head_top, neck, chest, hips, knees, hands, feet) as custom properties `kp_<name>` in local metres,
so a composition score never has to detect a person. Front = -y, origin on the floor under the hips."""
import math
import bpy, bmesh
from mathutils import Vector, noise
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
        b.normal_update()
        for v, n in [(v, v.normal.copy()) for v in b.verts]:
            q = Vector((v.co.x * 11, v.co.y * 11, v.co.z * 5)); w = noise.noise(q * .6); v.co += n * folds * (1 - 2.2 * abs(noise.noise(q + Vector((w, w, 1.7 * w)) * 1.4)))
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
    parts = [("blob", (.152 * k, .108 * k, .16 * k), P["chest"] + V((0, .012, -.01)), None, 2.4), ("blob", (.132 * k, .095 * k, .19 * k), P["waist"], None, 2.4),
             ("blob", (.15 * k, .112 * k, .075 * k), P["hips"] + V((0, .006, .09 * k)), None, 2.5), ("tube", [P["neck"] + V((0, .0, -.075)) * k, P["neck"] + V((0, 0, -.03)) * k], [.07 * k, .056 * k])]
    for n in "lr":
        s = P["shoulder_" + n]; e = P["elbow_" + n]; c = P["chest"] + V((0, .008, .07)) * k; nb = P["neck"] + V((0, .012, -.055)) * k
        parts += [("tube", [c.lerp(s, .3), s], [.075 * k, .054 * k]), ("tube", [nb, s + V((0, 0, .008)) * k], [.046 * k, .044 * k]), ("tube", curve([s, s.lerp(e, .5), s.lerp(e, .74)], 4), [x * k for x in (.055, .054, .053, .052, .051, .051, .051, .051, .052)])]
    _soft(m, parts, SHIRT, smooth=10, folds=.004)
    # arms, hands
    parts = []
    for n, sx in (("l", -1), ("r", 1)):
        s = P["shoulder_" + n]; e = P["elbow_" + n]; h = P["hand_" + n]; d = (h - e).normalized()
        parts += [("tube", [s.lerp(e, .6), e], [.043 * k, .038 * k]), ("tube", [e, e.lerp(h, .4), h], [.038 * k, .036 * k, .025 * k]),
                  ("blob", (.021 * k, .036 * k, .045 * k), h + d * .045 * k, V((0, 0, 1)).rotation_difference(d).to_matrix(), 2.5), ("blob", (.02 * k, .03 * k, .042 * k), h + d * .1 * k, V((0, 0, 1)).rotation_difference((d + V((0, 0, -.35))).normalized()).to_matrix(), 2.4),
                  ("tube", [h + d * .03 * k, h + d * .075 * k + V((-sx * .035, -.01, .0)) * k], [.013 * k, .01 * k])]
    _soft(m, parts, SKIN, voxel=.007, smooth=4)
    # head
    c = P["head"]; parts = [("blob", (.074 * k, .094 * k, .105 * k), c + V((0, .012, .018)) * k, None, 2.15), ("blob", (.058 * k, .068 * k, .075 * k), c + V((0, -.026, -.05)) * k, None, 2.4), ("blob", (.03 * k, .022 * k, .018 * k), c + V((0, -.078, -.098)) * k),
                            ("tube", [P["neck"] + V((0, .008, -.09)) * k, c + V((0, .012, -.05)) * k], [.055 * k, .052 * k]),
                            ("tube", [c + V((0, -.09, .012)) * k, c + V((0, -.111, -.026)) * k], [.0085 * k, .0135 * k]), ("blob", (.017 * k, .01 * k, .009 * k), c + V((0, -.1, -.032)) * k),
                            ("blob", (.055 * k, .014 * k, .011 * k), c + V((0, -.078, .026)) * k), ("blob", (.024 * k, .011 * k, .0065 * k), c + V((0, -.092, -.058)) * k), ("blob", (.021 * k, .011 * k, .0075 * k), c + V((0, -.09, -.068)) * k)]
    for s in (-1, 1): parts += [("blob", (.009 * k, .02 * k, .03 * k), c + V((s * .076, .018, -.008)) * k), ("blob", (.02 * k, .02 * k, .018 * k), c + V((s * .04, -.062, -.02)) * k)]
    _soft(m, parts, SKIN, voxel=.0042, smooth=3)
    for s in (-1, 1):
        e = c + V((s * .0315, -.0725, .003)) * k
        m.blob((.0118 * k,) * 3, e, {"kind": "paint", "color": "#cfc8bf", "rough": .12}, seg=20); m.blob((.0061 * k, .003 * k, .0061 * k), e + V((0, -.0101, 0)) * k, {"kind": "paint", "color": "#22160f", "rough": .05}, seg=16)
        m.blob((.0145 * k, .0132 * k, .0098 * k), e + V((0, .0008, .0068)) * k, SKIN, rot=rx(-12), seg=20); m.blob((.0142 * k, .0126 * k, .008 * k), e + V((0, .001, -.0098)) * k, SKIN, rot=rx(10), seg=20)     # eyelids
        m.tube(curve([c + V((s * .015, -.0885, .0275)) * k, c + V((s * .033, -.087, .0325)) * k, c + V((s * .053, -.0725, .0265)) * k], 4), .0030 * k, HAIR, seg=8)
        m.tube(curve([c + V((s * .001, -.1025, -.0625)) * k, c + V((s * .012, -.0995, -.0615)) * k, c + V((s * .023, -.0905, -.0635)) * k], 4), [.0036 * k] * 6 + [.0028 * k, .0022 * k, .0015 * k], LIPS, seg=8)
    _soft(m, [("blob", (.081 * k, .1 * k, .088 * k), c + V((0, .024, .046)) * k, None, 2.2), ("blob", (.079 * k, .07 * k, .075 * k), c + V((0, .046, -.005)) * k, None, 2.3), ("blob", (.07 * k, .05 * k, .03 * k), c + V((.008, -.045, .1)) * k, rx(-18))], HAIR, voxel=.006, smooth=4)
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
