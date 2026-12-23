"""A stylised mannequin the size of a person: standing, seated (hands in lap) or talking (seated, one hand up).
All poses are meshes of ONE object called "Subject": swap `obj.data` to change the pose. Every pose mesh carries its
keypoints (eyes, chin, head_top, neck, chest, hips, knees, hands, feet) as custom properties `kp_<name>` in local metres,
so a composition score never has to detect a person. Front = -y, origin on the floor under the hips."""
import math
import bpy, bmesh
from mathutils import Matrix, Vector, noise
from .mesh import Mesh, curve, rx, ry

SKIN = {"kind": "skin", "color": "#a87d64"}
LIPS = {"kind": "skin", "color": "#955e50"}
SHIRT = {"kind": "fabric", "color": "#4d6a7d", "thread_mm": 1.1, "sheen": .2, "bump_mm": .2}
TROUSERS = {"kind": "fabric", "color": "#2b2f38", "thread_mm": 1.2, "sheen": .1, "bump_mm": .2}
HAIR = {"kind": "hair"}
SHOE = {"kind": "fabric", "color": "#3a3d44", "thread_mm": 1.5, "sheen": .1, "bump_mm": .2}
SOLE = {"kind": "plastic", "color": "#dedbd4", "rough": .6}


def _soft(m, parts, mat, voxel=.011, smooth=8, factor=.5, folds=0.0, creases=()):
    """Fuse overlapping parts into one smooth skin (voxel remesh + smoothing) and add it to the Mesh builder.
    folds = depth of soft cloth folds everywhere; creases = [(centre, radius, depth)] bunches more of them where cloth is squeezed."""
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
    if folds:      # soft cloth folds: ridged noise, stretched so that creases run downwards; in a crease they run across
        b.normal_update(); top = max(v.co.z for v in b.verts); ridge = lambda q: 1 - 2.2 * abs(noise.noise(q + Vector((1, 1, 1.7)) * noise.noise(q * .6) * 1.4))
        for v, n in [(v, v.normal.copy()) for v in b.verts]:
            h = folds * min(1, (top - v.co.z) / .15) * ridge(Vector((v.co.x * 11, v.co.y * 11, v.co.z * 5)))
            for c, r, dep in creases:
                w = math.exp(-((v.co - c).length / r) ** 2)
                if w > .02: h += dep * w * ridge(Vector((v.co.x * 9 + c.x * 40, v.co.y * 14, v.co.z * 26)))
            v.co += n * h
    m._add(b, mat, None)


THIGH, SHANK, UPPER, FORE = .435, .425, .285, .255      # bone lengths of a 1.75 m adult, metres


def two_bones(a, c, l1, l2, pole):
    """Where the elbow or knee is, between a and c, bending towards `pole`. Pulls c closer when it is out of reach. -> (joint, c)"""
    d = c - a; L = min(d.length, .995 * (l1 + l2)); d = d.normalized(); c = a + d * L; x = (L * L + l1 * l1 - l2 * l2) / (2 * L); q = (pole - d * pole.dot(d)).normalized(); return a + d * x + q * math.sqrt(max(0, l1 * l1 - x * x)), c


def pose_points(pose, H, seat_h=.47):
    """Joints of the figure. seat_h = height of what they sit on: chair .45, bean bag .3, edge of a floor mattress .12 (then the feet move forward and the knees come up)."""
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
        elif pose == "talking" and s == 1: hand, pole = sh + V((.02, -.27, -.20)) * k, V((.75, .35, -1))
        else: hand, pole = th + V((-s * .015, -.01, .092)) * k, V((s * .9, .6, -.6))
        P["elbow_" + n], P["hand_" + n] = two_bones(sh, hand, UPPER * k, FORE * k, pole)
    return P, k


# head: rows from the chin up: (height, half width, front, back) in metres around the axis through the ears; front is towards -y
HEAD = [(-.0045, .001, .054, -.052), (-.002, .016, .069, -.036), (.004, .030, .0805, -.018), (.013, .0405, .0855, .000), (.026, .049, .0865, .022), (.042, .0555, .0865, .044), (.058, .061, .0880, .062), (.076, .0655, .0885, .077), (.094, .0695, .0870, .088), (.110, .072, .0850, .0945), (.126, .0735, .0875, .098),
        (.142, .0745, .0895, .0985), (.158, .0745, .0880, .0965), (.174, .0725, .0835, .091), (.190, .0675, .0745, .081), (.205, .0585, .0600, .0655), (.218, .044, .0420, .046), (.227, .0265, .0230, .0255), (.231, .009, .0070, .0075)]


def _rows(z):
    """HEAD at any height, smooth (Catmull-Rom)."""
    i = max(0, min(len(HEAD) - 2, next((k for k, r in enumerate(HEAD) if r[0] > z), len(HEAD) - 1) - 1)); r = [HEAD[max(0, min(len(HEAD) - 1, i + k))] for k in (-1, 0, 1, 2)]; t = (z - r[1][0]) / (r[2][0] - r[1][0]); return [.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3) for a, b, c, d in zip(*r)][1:]


def head_point(z, a, out=0.0, face=True):
    """Point on the head at height z over the chin and angle a (0 = straight ahead, 90 = the figure's left). out = distance above the skin."""
    w, f, b = _rows(z); c, s = math.cos(a), math.sin(a); y0 = min(0, b - .020)      # the low rows (chin, jaw) lie in front of the axis
    e = 2.25; k = lambda q, n: math.copysign(abs(q) ** (2 / n), q); depth = (f + y0) if c > 0 else (b - y0); p = Vector((w * k(s, e), y0 - depth * k(c, 2.25), z)); n = Vector((s / w, -c / max(.01, depth), 0)).normalized()
    if face and c > .2:
        g = lambda x, zz, sx, sz: math.exp(-.5 * ((abs(p.x) - x) / sx) ** 2 - .5 * ((z - zz) / sz) ** 2); t = max(0, min(1, (z - .080) / .044)); nose = math.exp(-.5 * (p.x / (.0088 - .0030 * t)) ** 2) * (.0235 * (1 - t) ** .85 + .0035) * (1 / (1 + math.exp(-(z - .0755) / .0016))) * (1 / (1 + math.exp((z - .124) / .004)))
        q = nose + .0065 * g(.0115, .0805, .0042, .0045) - .0100 * g(.0315, .1125, .0125, .0078) + .0032 * g(.024, .1275, .016, .0050) + .0040 * g(.043, .088, .013, .011) - .0025 * g(.0, .0385, .02, .0045) + .0035 * g(0, .018, .017, .010) - .0018 * g(.027, .062, .006, .012)
        q += .0045 * g(0, .0565, .0125, .0030) + .0052 * g(0, .0485, .0120, .0036) - .0030 * g(0, .0527, .016, .0011) - .0012 * g(0, .067, .003, .005); p += Vector((0, -1, 0)) * q
    return p + n * out


def build_head(m, c, k):
    """A plain, calm face with real proportions: light on a nose, a brow and a cheek is what decides a lighting set-up."""
    M = Matrix.Translation(c + Vector((0, .0, -.108)) * k) @ Matrix.Scale(k, 4); at = lambda p: M @ Vector(p); warp = lambda t: 2 * math.pi * (t - .055 * math.sin(4 * math.pi * t) * .5)
    # more columns where the face is
    ang = lambda t: (2 * t - 1) * math.pi * (.42 + .58 * abs(2 * t - 1) ** 1.6); zz = lambda t: HEAD[0][0] + (HEAD[-1][0] - HEAD[0][0]) * t
    m.grid(lambda s, t: at(head_point(zz(t), ang(s))), 120, 110, SKIN, size_uv=(.5, .25)); m.blob((.011 * k, .009 * k, .003 * k), at((0, 0, .2305)), SKIN, seg=16)

    def hairline(a):      # height over the chin where the hair starts: forehead, temples, in front of the ear, nape
        d = abs(math.degrees(a)); pts = ((0, .186), (22, .187), (38, .182), (50, .165), (62, .150), (74, .128), (82, .100), (92, .122), (104, .118), (116, .080), (135, .045), (180, .040))
        for (d0, z0), (d1, z1) in zip(pts, pts[1:]):
            if d <= d1: t = (d - d0) / (d1 - d0); return z0 + (z1 - z0) * t * t * (3 - 2 * t)

    def hair(s, t):
        a = ang(s); z0 = hairline(a); z = z0 - .006 + (HEAD[-1][0] - z0 + .006) * t; full = min(1, max(0, (z - z0) / .022)) ** .6; d = abs(math.degrees(a)); vol = (.007 + .010 * min(1, max(0, (z - .12) / .07)) + .006 * max(0, 1 - d / 60) * min(1, max(0, (z - .185) / .02)) * min(1, max(0, (.229 - z) / .022))) * full - .0025 * (1 - full)
        p = head_point(z, a, 0, face=False); p += (p - Vector((0, 0, .105))).normalized() * vol; r = noise.fractal(Vector((p.x * 38, p.y * 30 + p.z * 14, p.z * 38)), 1.0, 2.0, 3); return at(p + (p - Vector((0, 0, .11))).normalized() * r * .0045 * full)
    m.grid(hair, 130, 50, HAIR, size_uv=(.5, .2)); m.blob((.034 * k, .034 * k, .007 * k), at((0, .0, .2405)), HAIR, seg=28)
    for s in (-1, 1):
        # eye: white, iris and pupil, an upper and a lower lid that leave a calm almond opening
        e = Vector((s * .0315, -.0665, .1125)); ep = {"kind": "paint", "color": "#bdb4aa", "rough": .15}; m.blob((.0122 * k,) * 3, at(e), ep, seg=28); look = Vector((0, -1, -.02)).normalized()
        # iris and pupil are caps of slightly larger balls, so that the white cannot show through them
        cap = lambda deg, r, mt: m.lathe([(r * k * math.sin(math.radians(deg * q / 6)), r * k * math.cos(math.radians(deg * q / 6))) for q in range(6, -1, -1)], at(e), mt, seg=28, rot=look.to_track_quat("Z", "Y").to_matrix()); cap(33, .01232, {"kind": "paint", "color": "#3a2417", "rough": .2}); cap(15, .01240, {"kind": "paint", "color": "#060505", "rough": .15})

        def lid(i, t, up):      # part of a slightly larger ball, from the brow side down to the lid's edge
            x = (i * 2 - 1); edge = math.radians(11 if up else -21) * (1 - x * x * .9) + math.radians(-3 * x * s); el = edge + (math.radians(78) - edge) * t if up else edge - (edge + math.radians(80)) * t; az = x * math.radians(76); r = .0132
            return at(e + Vector((r * math.sin(az) * math.cos(el * .9), -r * math.cos(az) * math.cos(el), r * math.sin(el))))
        for u in (True, False): m.grid(lambda i, t, u=u: lid(i, t, u), 20, 10, SKIN, size_uv=(.03, .02))
        m.tube([lid(i / 14, 0, True) for i in range(15)], .0007 * k, HAIR, seg=6)
        brow = [head_point(z, math.asin(max(-1, min(1, x / .078))) * s, .0012) for x, z in ((.013, .1285), (.022, .1318), (.034, .1335), (.045, .1310), (.054, .1262))]; m.tube([at(p) for p in curve(brow, 5)], [(.0022 + .0014 * math.sin(math.pi * min(1, i / 14))) * k for i in range(21)], HAIR, seg=8)
        q = Vector((s * .0735, .008, .098)); R = Matrix.Rotation(s * math.radians(-18), 3, "Z") @ rx(-8); m.blob((.006 * k, .0165 * k, .030 * k), at(q), SKIN, rot=R, seg=28, power=2.3); m.tube([at(q + R @ Vector((s * .0045, .0135 * math.cos(b), .003 + .0265 * math.sin(b)))) for b in [math.radians(-70 + 270 * i / 22) for i in range(23)]], .0034 * k, SKIN, seg=10); m.blob((.004 * k, .006 * k, .007 * k), at(q + R @ Vector((s * .001, -.004, -.024))), SKIN, seg=14)
    lip = lambda x, z, o: at(head_point(z, math.asin(x / .075), o)); xs = [(-.0215 + .043 * i / 16) for i in range(17)]; line = lambda x: .0527 + .0012 * (abs(x) / .0215) ** 2 - .0006 * math.exp(-(x / .004) ** 2)
    for up in (1, -1): m.grid(lambda i, t, up=up: lip((i * 2 - 1) * .0215, line((i * 2 - 1) * .0215) + up * t * ((.0052 if up > 0 else .0062) * (1 - abs(i * 2 - 1) ** 2.2) + .0002), .0005 + .0006 * math.sin(math.pi * min(1, t * 1.1))), 20, 6, LIPS, size_uv=(.04, .01))
    m.tube([lip(x, line(x), .0002) for x in xs], .0006 * k, {"kind": "skin", "color": "#5a332c"}, seg=6)


def build_hand(m, h, d, palm, sx, k, open_=False):
    """Five separate fingers with joints. h = wrist, d = direction of the fingers, palm = direction the palm faces, sx = -1 left / +1 right hand."""
    d = d.normalized(); palm = (palm - d * palm.dot(d)).normalized(); side = d.cross(palm) * 1.0; th = 1 if (side.x * sx < 0) else -1; R = Matrix((side, palm, d)).transposed(); at = lambda x, y, z: h + (side * x + palm * y + d * z) * k      # side * th points to the thumb
    m.cushion_at(.080 * k, .030 * k, .092 * k, at(0, 0, .049), R, SKIN, .0145 * k); m.blob((.030 * k, .021 * k, .030 * k), at(0, .001, .006), SKIN, rot=R, seg=24); m.blob((.020 * k, .015 * k, .034 * k), at(th * .025, .007, .036), SKIN, rot=R @ Matrix.Rotation(th * .25, 3, "Y"), seg=20)
    for i, (L, r) in enumerate(((.074, .0088), (.082, .0090), (.076, .0086), (.060, .0076))):      # index .. little finger
        x0 = th * (.0285 - .0190 * i); fan = th * (.020 - .012 * i) * (1.8 if open_ else 1.0); bend = (.10, .16, .18) if open_ else (.20 + .05 * i, .34 + .04 * i, .30); a = 0; p = Vector((x0, .0, .088 - .004 * abs(i - 1.2))); pts = [p.copy()]
        for q, b in zip((.44, .31, .25), bend): a += b; p += Vector((fan * q, math.sin(a) * L * q, math.cos(a) * L * q)); pts.append(p.copy())
        c = curve([at(*pts[0] - Vector((0, .001, .020)))] + [at(*q) for q in pts], 5); n = len(c); m.tube(c, [r * k * (1.05 - .20 * j / n + .05 * math.sin(j / n * 14)) for j in range(n)], SKIN, seg=14); m.blob((r * .85 * k,) * 3, c[-1], SKIN, seg=14)
        nail = c[-1] - palm * r * .62 * k - d * .002 * k; m.blob((r * .62 * k, .0016 * k, r * .85 * k), nail, {"kind": "skin", "color": "#c79a82"}, rot=R @ rx(math.degrees(-a)), seg=12)
    t = [at(th * .024, .006, .012), at(th * .043, .012, .040), at(th * (.056 if open_ else .050), .018, .068), at(th * (.062 if open_ else .049), .026, .092)]; c = curve(t, 6); m.tube(c, [(.0145 - .0050 * j / len(c)) * k for j in range(len(c))], SKIN, seg=14); m.blob((.0096 * k,) * 3, c[-1], SKIN, seg=14)


def build_mesh(pose, H=1.75, seat_h=.47):
    P, k = pose_points(pose, H, seat_h); m = Mesh("Subject." + pose); V = Vector; sit = pose != "standing"
    # legs and pelvis
    parts = []
    for n in "lr":
        hp, kn, a = P["hip_" + n], P["knee_" + n], P["ankle_" + n]; parts.append(("tube", curve([hp, hp.lerp(kn, .5) + V((0, -.006, 0)) * k, kn], 4), [x * k for x in (.088, .087, .085, .082, .078, .073, .068, .064, .061)]))
        parts.append(("tube", curve([kn, kn.lerp(a, .38) + V((0, .014, 0)) * k, a + V((0, 0, .015)) * k], 4), [x * k for x in (.061, .062, .063, .062, .060, .057, .054, .052, .052)]))
    parts.append(("blob", (.150 * k, .112 * k, .105 * k), P["hips"] + V((0, .012, .03)) * k, None, 2.6)); _soft(m, parts, TROUSERS, voxel=.010, folds=.0042, creases=[(P["knee_" + n], .10 * k, .0045) for n in "lr"] + ([(P["hip_" + n] + V((0, -.09, .03)) * k, .10 * k, .006) for n in "lr"] if sit else []))
    # T-shirt: chest, belly, shoulders, sleeves that hang a little loose
    parts = [("blob", (.146 * k, .104 * k, .155 * k), P["chest"] + V((0, .012, -.01)) * k, None, 2.4), ("blob", (.140 * k, .100 * k, .18 * k), P["waist"], None, 2.4), ("blob", (.150 * k, .114 * k, .085 * k), P["hips"] + V((0, .008, .075)) * k, None, 2.5), ("tube", [P["neck"] + V((0, .004, -.085)) * k, P["neck"] + V((0, .006, -.045)) * k], [.070 * k, .058 * k])]
    for n in "lr":
        s = P["shoulder_" + n]; e = P["elbow_" + n]; c = P["chest"] + V((0, .008, .07)) * k; nb = P["neck"] + V((0, .014, -.058)) * k
        parts += [("tube", [c.lerp(s, .3), s], [.075 * k, .050 * k]), ("tube", [nb, s + V((0, 0, .004)) * k], [.048 * k, .042 * k]), ("tube", curve([s, s.lerp(e, .4), s.lerp(e, .70)], 4), [x * k for x in (.052, .052, .052, .052, .053, .054, .055, .056, .057)])]
    arm = [P["shoulder_" + n] + V((s * -.05, -.05, -.075)) * k for s, n in ((-1, "l"), (1, "r"))]
    _soft(m, parts, SHIRT, voxel=.0095, smooth=8, folds=.0060, creases=[(q, .085 * k, .0075) for q in arm] + [(P["waist"] + V((0, -.09, -.07 if sit else -.13)) * k, .13 * k, .010 if sit else .006)] + [(P["elbow_" + n].lerp(P["shoulder_" + n], .42), .07 * k, .005) for n in "lr"])
    for n in "lr":      # sleeve hem
        s, e = P["shoulder_" + n], P["elbow_" + n]; ax = (e - s).normalized(); u = ax.orthogonal().normalized(); v = ax.cross(u); c = s.lerp(e, .735) + ax * .012 * k; m.tube([c + (u * math.cos(t) + v * math.sin(t)) * .0545 * k * (1 + .03 * math.sin(3 * t)) for t in [2 * math.pi * i / 40 for i in range(40)]], .0035 * k, SHIRT, seg=8, closed=True)
    # arms and hands
    for n, sx in (("l", -1), ("r", 1)):
        s, e, h = P["shoulder_" + n], P["elbow_" + n], P["hand_" + n]; d = (h - e).normalized(); gest = pose == "talking" and n == "r"
        _soft(m, [("tube", curve([s.lerp(e, .55), e.lerp(s, .12), e], 4), [x * k for x in (.043, .042, .041, .040, .039, .038, .037, .037, .037)]), ("tube", curve([e, e.lerp(h, .3), e.lerp(h, .7), h], 4), [x * k for x in (.037, .039, .040, .0395, .038, .036, .034, .031, .029, .027, .0255, .0245, .024)])], SKIN, voxel=.0065, smooth=5)
        if pose == "standing": build_hand(m, h, V((sx * -.02, -.10, -1)), V((-sx, .25, 0)), sx, k)
        elif gest: build_hand(m, h, V((-.10, -.80, .55)), V((-.62, .28, .66)), sx, k, True)
        else: kn = P["knee_" + n] - P["hip_" + n]; build_hand(m, h, kn.normalized() + V((-sx * .25, 0, -.10)), V((0, 0, -1)) + V((0, -.35, 0)) * (kn.z > .1), sx, k)
    _soft(m, [("tube", [P["neck"] + V((0, .010, -.095)) * k, P["head"] + V((0, .022, -.045)) * k], [.052 * k, .048 * k]), ("tube", [P["neck"] + V((0, .002, -.05)) * k, P["head"] + V((0, .000, -.075)) * k], [.044 * k, .038 * k])], SKIN, voxel=.007, smooth=8); build_head(m, P["head"], k)
    nb = P["neck"] + V((0, .010, -.032)) * k; m.tube([nb + V((.0590 * math.cos(t), (.0490 if math.sin(t) > 0 else .0600) * math.sin(t), .014 * math.sin(t))) * k for t in [2 * math.pi * i / 48 for i in range(48)]], .0085 * k, SHIRT, seg=12, closed=True)      # ribbed collar
    for n, s in (("l", -1), ("r", 1)):      # shoes with a pale sole
        a = P["ankle_" + n]; T = Matrix.Rotation(math.radians(s * 7), 3, "Z"); q = lambda x, y, z: V((a.x, a.y, 0)) + T @ (V((x, y, z)) * k)
        _soft(m, [("blob", (.044 * k, .062 * k, .050 * k), q(0, .008, .055), T, 2.4), ("blob", (.046 * k, .125 * k, .032 * k), q(0, -.060, .038), T, 2.7), ("tube", [q(0, .01, .06), q(0, .012, .105)], [.047 * k, .044 * k])], SHOE, voxel=.0075, smooth=6)
        m.slab(.094 * k, .262 * k, .024 * k, q(0, -.055, 0), SOLE, r=.045 * k, edge=.006 * k, rot=T)
    o = m.finish(weighted=False); me = o.data; bpy.data.objects.remove(o)
    for n, p in P.items(): me["kp_" + n] = [round(x, 4) for x in p]
    me["rt_pose"] = pose; me["rt_height"] = H; me["rt_seat_h"] = seat_h; me.use_fake_user = True
    return me


def set_pose(o, pose=None, seat_h=None):
    """Change how the figure stands or sits. A new seat height is modelled on the spot (about a second) and kept in the file."""
    now = o.data; pose = pose or now["rt_pose"]; h = now["rt_seat_h"] if seat_h is None else round(float(seat_h), 2); H = now["rt_height"]
    old = next((m for m in bpy.data.meshes if m.get("rt_pose") == pose and abs(m["rt_height"] - H) < 1e-4 and (pose == "standing" or abs(m["rt_seat_h"] - h) < .011)), None)
    o.data = old or build_mesh(pose, H, h); return o


def add_subject(height=1.75, pose="talking", seat_h=.47, collection=None):
    meshes = {p: build_mesh(p, height, round(float(seat_h), 2)) for p in ("standing", "seated", "talking")}
    o = bpy.data.objects.new("Subject", meshes[pose]); (collection or bpy.context.scene.collection).objects.link(o)
    o["rt_role"] = "subject"; return o


def keypoints_world(obj):
    return {k[3:]: obj.matrix_world @ Vector(obj.data[k]) for k in obj.data.keys() if k.startswith("kp_")}
