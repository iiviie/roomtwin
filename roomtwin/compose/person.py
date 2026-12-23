"""The person as a few ellipsoids, with the proportions of the Blender mannequin (its `pose_points`), so that a head is where the
render will show it. Local frame: origin on the floor under the hips, x = the person's left... right in the room's yaw = 0 sense,
y up, +z = where they face. Only numpy: Blender imports this file too."""
import math
import numpy as np

SKIN, HAIR, SHIRT, TROUSERS, SHOES = range(5)
COLORS = {"skin": "#a87b60", "hair": "#17120f", "shirt": "#4d6a7d", "trousers": "#2b2f38", "shoes": "#d9d6cf"}
OTHER, HEAD, CHEST = 0, 1, 2                      # what a solid counts as when we ask "is the face hidden?", "is the chest hidden?"
MARKS = ("crown", "eyes", "chin", "neck", "head", "shoulder_l", "shoulder_r", "foot", "knee")
HEAD_H = .22                                      # crown to chin at 1.75 m


def points(pose="standing", H=1.75, seat_h=.47):
    """Named joints of one pose: {name: (x, y, z)} metres."""
    k = H / 1.75; P = {}; v = lambda *a: np.array(a, float)
    if pose == "standing":
        hip, lean = v(0, .93 * k, 0), 0.
        for s, n in ((-1, "l"), (1, "r")):
            P["hip_" + n], P["knee_" + n], P["ankle_" + n] = v(s * .085, .91, 0) * k, v(s * .1, .50, .02) * k, v(s * .115, .08, -.02) * k
    else:
        hip, lean = v(0, seat_h + .10 * k, -.05), .02
        for s, n in ((-1, "l"), (1, "r")):
            P["hip_" + n] = hip + v(s * .09 * k, -.01, 0)
            P["knee_" + n], P["ankle_" + n] = v(s * .13 * k, max(.51 * k, seat_h + .05), hip[2] + .43 * k), v(s * .13 * k, .08 * k, hip[2] + .42 * k)
    up = lambda y, back=0., x=0.: hip + v(x, y, -(back + lean * y / .5)) * k
    P.update(hips=hip, waist=up(.18, -.005), chest=up(.36), neck=up(.565, .012), head=up(.705, -.018), crown=up(.82, -.01), chin=up(.6, -.085), eyes=up(.71, -.108))
    P["foot"], P["knee"] = v(0, 0, P["ankle_l"][2] + .19 * k), (P["knee_l"] + P["knee_r"]) / 2      # tip of the shoes, between the knees
    for s, n in ((-1, "l"), (1, "r")):
        sh = P["shoulder_" + n] = up(.475, .012, s * .168)
        if pose == "standing":
            P["elbow_" + n] = sh + v(s * .06, -.29, -.03) * k; P["hand_" + n] = P["elbow_" + n] + v(0, -.25, .07) * k
        elif pose == "talking" and s == 1:
            P["elbow_" + n] = sh + v(.07, -.28, .03) * k; P["hand_" + n] = P["elbow_" + n] + v(-.05, .11, .22) * k
        else:
            P["elbow_" + n] = sh + v(s * .05, -.29, .03) * k; P["hand_" + n] = P["elbow_" + n] + v(-s * .13, -.03, .22) * k
    return P, k


def solids(pose="standing", H=1.75, seat_h=.47):
    """-> centres (n, 3), W (n, 3, 3), colour (n), class (n), marks (9, 3). W maps an offset from the centre into the unit sphere."""
    P, k = points(pose, H, seat_h); out = []

    def blob(at, off, r, col, cls=OTHER):
        out.append((np.asarray(at) + np.array(off) * k, np.diag(1 / (np.array(r) * k)), col, cls))

    def limb(a, b, r, col, extra=.6):
        a, b = P[a], P[b]; d = b - a; L = np.linalg.norm(d); d = d / L
        s = np.cross(d, [0, 0, 1.] if abs(d[2]) < .9 else [1., 0, 0]); s /= np.linalg.norm(s); q = np.cross(d, s)
        out.append(((a + b) / 2, np.stack([d / (L / 2 + extra * r * k), s / (r * 1.12 * k), q / (r * 1.12 * k)]), col, OTHER))
    c = P["head"]
    blob(c, (0, .018, -.012), (.074, .105, .094), SKIN, HEAD); blob(c, (0, -.046, .022), (.059, .078, .07), SKIN, HEAD)
    blob(c, (0, .046, -.024), (.081, .088, .1), HAIR, HEAD); blob(c, (0, -.005, -.046), (.079, .075, .07), HAIR, HEAD)
    blob(P["neck"], (0, 0, 0), (.055, .1, .055), SKIN)
    blob((P["shoulder_l"] + P["shoulder_r"]) / 2, (0, -.02, 0), (.225, .085, .085), SHIRT, CHEST)
    blob(P["chest"], (0, 0, -.012), (.17, .19, .115), SHIRT, CHEST)
    blob(P["waist"], (0, -.03, 0), (.155, .2, .105), SHIRT); blob(P["hips"], (0, .02, -.01), (.16, .12, .12), TROUSERS)
    for n in "lr":
        limb("shoulder_" + n, "elbow_" + n, .05, SHIRT); limb("elbow_" + n, "hand_" + n, .036, SKIN, 1.8)
        limb("hip_" + n, "knee_" + n, .083, TROUSERS); limb("knee_" + n, "ankle_" + n, .06, TROUSERS)
        blob(P["ankle_" + n], (0, -.04, .065), (.045, .04, .13), SHOES)
    return (np.array([o[0] for o in out]), np.array([o[1] for o in out]), np.array([o[2] for o in out]), np.array([o[3] for o in out]),
            np.array([P[m] for m in MARKS]))


def place(local, x, z, yaw):
    """Local point(s) -> room."""
    q = np.asarray(local, float); c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([x + c * q[..., 0] + s * q[..., 2], q[..., 1], z - s * q[..., 0] + c * q[..., 2]], -1)
