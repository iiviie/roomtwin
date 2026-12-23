"""Where can a person be, and where can a phone be? Compiled free-space tests and the list of places the search starts from.

A search candidate Q is what the search varies; to_view turns it into the view row of view.py by solving pan and tilt:
    x z = person on the floor, t = kind of place (row of Places), camera x y z, u v = where the eyes go on screen,
    turn = where the person faces relative to the camera (radians, + = towards frame right), lens number.
t = -1 - h: nobody, the shot is about hero h.
"""
import math
from collections import namedtuple
import numpy as np
import numba as nb
from .. import spec
from . import framing
from ._jit import compiled, jit
from .scene import hit
from .view import CHAIR, CX, CY, CZ, HERO, LOOK, NV, PITCH, POSE, PX, PYAW, PZ, TU, TV, YAW

QX, QZ, QT, QCX, QCY, QCZ, QU, QV, QTURN, QLENS = range(10)
NQ = 10

# one row per kind of place: body pose, what happens to the chair (0 stays, 1 carried along, 2 out of the way), where the body may face (centre, half width, radians), the edge it must sit on
# (ax az bx bz, NaN = anywhere), rule: 0 standing, 1 chair, 2 edge of a bed or sofa, 3 fixed by the user; busy: 1 = working at the desk, need not face the phone;
# away: 1 = the user wants to look away from the phone
Places = namedtuple("Places", "pose chair face turn edge rule busy away")
Limits = namedtuple("Limits", "u0 u1 window_x window_z window_lo window_hi turn busy")      # what the wish and the kind of shot allow
STANDS = ("desk", "table", "cabinet", "shelf", "box", "rounded_box", "stool", "suitcase", "purifier", "wardrobe")      # a phone stands on these, not on a bed
NEAR = .65                                         # hips this close to the front of a desk = sitting at it
RAISE = (.10, .27, .45)                            # lens above the surface: phone on its small stand, on a few books, on a table tripod


@jit
def inside(poly, x, z, margin):
    hit_, n = False, len(poly)
    for i in range(n):
        ax, az, bx, bz = poly[i, 0], poly[i, 1], poly[(i + 1) % n, 0], poly[(i + 1) % n, 1]
        if (az > z) != (bz > z) and x < (bx - ax) * (z - az) / (bz - az) + ax: hit_ = not hit_
        dx, dz = bx - ax, bz - az; t = min(1., max(0., ((x - ax) * dx + (z - az) * dz) / (dx * dx + dz * dz)))
        if margin > 0 and math.hypot(x - ax - t * dx, z - az - t * dz) < margin: return False
    return hit_


@jit
def clear(boxes, n, x, z, rad, y0, y1):
    """Nothing among the first n boxes between heights y0 and y1 within rad of (x, z)."""
    for i in range(n):
        b = boxes[i]
        if b[1] - b[4] > y1 or b[1] + b[4] < y0: continue
        dx, dz = x - b[0], z - b[2]; lx, lz = max(abs(b[6] * dx - b[7] * dz) - b[3], 0.), max(abs(b[7] * dx + b[6] * dz) - b[5], 0.)
        if lx * lx + lz * lz < rad * rad: return False
    return True


@jit
def standing_on(A, stands, x, y, z):
    """Number of the box a phone at this height stands on (or is raised from), -1 = none."""
    best, k = 1e9, -1
    for i in range(len(A.boxes)):
        b = A.boxes[i]; gap = y - b[1] - b[4]; dx, dz = x - b[0], z - b[2]
        if stands[i] and .06 < gap < .50 and gap < best and abs(b[6] * dx - b[7] * dz) < b[3] - .04 and abs(b[7] * dx + b[6] * dz) < b[5] - .04: best, k = gap, i
    return k if k >= 0 and clear(A.boxes, A.chair0, x, z, .06, y - .08, y + .09) else -1


@jit
def tripod_fits(A, n, x, y, z):
    """Room for a tripod? The higher the phone, the wider its legs stand (A.tripod at head height), but only near the floor: they may reach under a desk."""
    r = .2 + (A.tripod - .2) * min(1., max(0., (y - .9) / .6))
    return inside(A.poly, x, z, r) and clear(A.boxes, n, x, z, r, .02, .35) and clear(A.boxes, n, x, z, .15, .35, y + .06)


@jit
def phone_fits(A, stands, n, x, y, z):
    """1 = tripod on free floor, 2 = on furniture, 0 = impossible. n: boxes in the way (without the chair when it is taken)."""
    if not inside(A.poly, x, z, .06) or not .3 < y < min(2.05, A.height - .1): return 0
    if tripod_fits(A, n, x, y, z): return 1
    return 2 if standing_on(A, stands, x, y, z) >= 0 else 0


@jit
def person_fits(A, G, q, t):
    """May the person be there? Seats on an edge are moved onto it."""
    x, z = q[QX], q[QZ]
    if G.rule[t] == 0: return inside(A.poly, x, z, .25) and clear(A.boxes, A.chair0 if G.chair[t] else len(A.boxes), x, z, .26, .04, 1.8)
    if G.rule[t] == 1:
        if math.hypot(x - A.chair_home[0], z - A.chair_home[1]) < .10: return True
        return inside(A.poly, x, z, .32) and clear(A.boxes, A.chair0, x, z, .30, .04, 1.2)
    ax, az, bx, bz = G.edge[t]
    if G.rule[t] == 2:
        dx, dz = bx - ax, bz - az; s = min(1., max(0., ((x - ax) * dx + (z - az) * dz) / (dx * dx + dz * dz))); q[QX], q[QZ] = ax + s * dx, az + s * dz
    else: q[QX], q[QZ] = ax, az
    return True


@jit
def turn_ok(G, L, t, turn):
    """Talking to the phone means facing it; only somebody who works at the desk, or is put there by the user, may look elsewhere."""
    return L.busy > 0 and abs(turn) < 1.1 if G.busy[t] else abs(turn) <= L.turn or G.rule[t] == 3


@jit
def face_ok(G, L, t, x, z, yaw):
    """Is the body turned in a way this seat, and the wish about the window, allows?"""
    d = yaw - G.face[t]
    if abs(math.atan2(math.sin(d), math.cos(d))) > G.turn[t]: return False
    if L.window_hi > 0:
        d = yaw - math.atan2(L.window_x - x, L.window_z - z); return L.window_lo <= abs(math.atan2(math.sin(d), math.cos(d))) <= L.window_hi
    return True


@jit
def hero_centre(A, h):
    lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    for i in range(len(A.boxes)):
        if A.hero_box[h, i]:
            b = A.boxes[i]; rx, rz = abs(b[6]) * b[3] + abs(b[7]) * b[5], abs(b[7]) * b[3] + abs(b[6]) * b[5]
            for k, r in ((0, rx), (1, b[4]), (2, rz)): lo[k], hi[k] = min(lo[k], b[k] - r), max(hi[k], b[k] + r)
    return (lo + hi) / 2, (hi - lo) / 2


@jit
def to_view(A, G, tans, q, V):
    """Candidate -> view row: the person turns, the camera is aimed so that the eyes (or the middle of the hero) land at (u, v)."""
    V[TU], V[TV] = tans[int(q[QLENS]), 0], tans[int(q[QLENS]), 1]; V[CX], V[CY], V[CZ] = q[QCX], q[QCY], q[QCZ]; t = int(q[QT]); V[HERO], V[POSE], V[CHAIR] = -1., -1., 0.
    if t < 0:
        V[HERO] = -1 - t; c, _ = hero_centre(A, -1 - t); x, y, z = c[0], c[1], c[2]; V[PX] = V[PZ] = V[PYAW] = -1.; V[CHAIR] = 2. if len(A.chair_local) else 0.
    else:
        V[PX], V[PZ], V[POSE], V[CHAIR] = q[QX], q[QZ], G.pose[t], G.chair[t]; V[PYAW] = math.atan2(q[QCX] - q[QX], q[QCZ] - q[QZ]) + q[QTURN]; e = A.marks[G.pose[t], 1]
        x, y, z = q[QX] + math.sin(V[PYAW]) * e[2], e[1], q[QZ] + math.cos(V[PYAW]) * e[2]
    V[LOOK] = G.away[t] if t >= 0 else 0.
    V[YAW], V[PITCH], _, ok = framing.aim(q[QCX], q[QCY], q[QCZ], x, y, z, q[QU], q[QV], V[TU], V[TV])
    return ok and abs(V[PITCH]) < .75


@compiled(parallel=True)
def to_views(A, G, tans, Q):
    P = np.empty((len(Q), NV)); ok = np.empty(len(Q), np.bool_)
    for i in nb.prange(len(Q)): ok[i] = to_view(A, G, tans, Q[i], P[i])
    return P, ok


@jit
def feasible(A, G, L, stands, q):
    """The rules above for one candidate the polish has moved. Changes q when a seat has to stay on its edge."""
    t = int(q[QT]); lo, hi = (L.u0, L.u1) if t >= 0 else (.2, .8)
    if not lo <= q[QU] <= hi or not .08 < q[QV] < .8 or (t >= 0 and not turn_ok(G, L, t, q[QTURN])): return False
    if t < 0: return phone_fits(A, stands, A.chair0, q[QCX], q[QCY], q[QCZ]) > 0
    if not person_fits(A, G, q, t): return False
    dx, dz = q[QCX] - q[QX], q[QCZ] - q[QZ]
    if dx * dx + dz * dz < .3 or not face_ok(G, L, t, q[QX], q[QZ], math.atan2(dx, dz) + q[QTURN]): return False
    return phone_fits(A, stands, A.chair0 if G.chair[t] else len(A.boxes), q[QCX], q[QCY], q[QCZ]) > 0


@compiled(parallel=True)
def feasible_many(A, G, L, stands, Q):
    ok = np.empty(len(Q), np.bool_)
    for i in nb.prange(len(Q)): ok[i] = feasible(A, G, L, stands, Q[i])
    return ok


@jit
def sees_face(A, V):
    """Quick test with 5 rays: can the phone's place see head and collar? Pan, tilt and lens do not matter for that."""
    c, s = math.cos(V[PYAW]), math.sin(V[PYAW]); h = A.marks[int(V[POSE]), 4]; n = A.chair0 if V[CHAIR] > 0 else len(A.boxes)
    x, y, z = V[PX] + s * h[2], h[1], V[PZ] + c * h[2]; dx, dz = V[CX] - x, V[CZ] - z; f = 1 / max(math.hypot(dx, dz), 1e-6); rx, rz = -dz * f * .08, dx * f * .08
    for a, b in ((0., 0.), (1., 0.), (-1., 0.), (0., .1), (0., -.12)):
        px, py, pz = x + a * rx, y + b, z + a * rz
        for i in range(n):
            tn, tf = hit(A.boxes, i, px, py, pz, V[CX] - px, V[CY] - py, V[CZ] - pz)
            if tn <= tf and tf > 0 and tn < 1: return False
    return True


@jit
def wall_behind(poly, x, z, dx, dz):
    """Which wall does the ray hit?"""
    best, k, n = 1e9, -1, len(poly)
    for i in range(n):
        ax, az = poly[i, 0], poly[i, 1]; ex, ez = poly[(i + 1) % n, 0] - ax, poly[(i + 1) % n, 1] - az; d = dx * ez - dz * ex
        if abs(d) < 1e-9: continue
        t, s = ((ax - x) * ez - (az - z) * ex) / d, ((ax - x) * dz - (az - z) * dx) / d
        if t > 1e-6 and -1e-6 <= s <= 1 + 1e-6 and t < best: best, k = t, i
    return k


@compiled(parallel=True)
def walls_behind(poly, P, Q):
    """The wall behind the head of every candidate: straight on from the phone through the place where the eyes are on screen."""
    out = np.empty(len(P), np.int64)
    for i in nb.prange(len(P)): a = P[i, YAW] + math.atan((1 - 2 * Q[i, QU]) * P[i, TU]); out[i] = wall_behind(poly, P[i, CX], P[i, CZ], math.sin(a), math.cos(a))
    return out


# ------------------------------------------------------------------------------------------------ the lists

def worktop(o):
    """A desk, or a table high and wide enough to work at; not a folding table for the floor."""
    return o["kind"] in ("desk", "table") and .55 < o["pos"][1] + spec.size_of(o)[1] < .9 and spec.size_of(o)[0] > .7


def at_front(o, x, z):
    """Are hips at (x, z), numbers or arrays, sitting at the front of this desk?"""
    lx, lz = spec.yaw_xz(-o.get("yaw_deg", 0.), x - o["pos"][0], z - o["pos"][2]); w, _, d = spec.size_of(o); return (abs(lx) < w / 2 + .2) & (lz > d / 2) & (lz < d / 2 + NEAR)


class Spots:
    """Places for the person and the phone in one Scene. S = rows (x, z, t); labels[t] = dict(what, id, seat_h, pose)."""

    def __init__(self, S, subject=None, seat_wish=None, step=.33, away=False):
        A, J = S.A, S.J; self.S = S; pose, chair, face, turn, edge, rule, busy, self.labels, spots = [], [], [], [], [], [], [], [], []; nan = (np.nan,) * 4
        lo, hi = S.poly.min(0), S.poly.max(0); axis = lambda a, b: a + (b - a - (n := max(1, round((b - a - .5) / step))) * step) / 2 + step * np.arange(n + 1)
        grid = [(x, z) for x in axis(lo[0], hi[0]) for z in axis(lo[1], hi[1])]

        def kind(what, id_, pose_, seat_h, chair_, face_=0., turn_=9., edge_=nan, rule_=0, busy_=0):
            pose.append(S.pose(pose_, seat_h)); chair.append(chair_); face.append(face_); turn.append(turn_); edge.append(edge_); rule.append(rule_); busy.append(busy_)
            self.labels.append(dict(what=what, id=id_, pose=pose_, seat_h=seat_h)); return len(pose) - 1
        wish = str(seat_wish).lower() if seat_wish else None; ok = lambda *names: wish is None or any(wish in str(n).lower() for n in names if n)
        by = S.by_id; seat = by.get(S.seat); seat_h = (float(seat.get("seat_h", .47)) + .02 * (seat["kind"] != "mesh") if seat else .47)      # a scanned chair was measured with what lies on it
        if subject and subject.get("pos"):         # the user sits where they sit: only the phone moves
            p = subject; pp = p.get("pose", "standing"); sit = pp != "standing"; ch = int(sit and seat is not None and (p.get("seat") == S.seat or math.hypot(p["pos"][0] - seat["pos"][0], p["pos"][2] - seat["pos"][2]) < .35))
            t = kind("fixed", None, pp, p.get("seat_h", .47), ch, math.radians(p.get("yaw_deg", 0)), math.radians(8) if "yaw_deg" in p else 9., (p["pos"][0], p["pos"][2], 0, 0), 3); spots.append((p["pos"][0], p["pos"][2], t))
        else:
            if ok("standing", "stand", "floor"):
                t = kind("standing", None, "standing", 0., 2 if seat and seat.get("movable", True) else 0); spots += [(x, z, t) for x, z in grid if inside(A.poly, x, z, .25) and clear(A.boxes, A.chair0 if seat and seat.get("movable", True) else len(A.boxes), x, z, .26, .04, 1.8)]
            desks = [o for o in J["objects"] if worktop(o)]
            near_desk = lambda x, z: any(at_front(o, x, z) for o in desks)
            if seat and seat.get("movable", True) and ok("chair", S.seat, seat["kind"], "desk"):
                t = kind("chair", S.seat, "talking", seat_h, 1, rule_=1); here = [(float(A.chair_home[0]), float(A.chair_home[1]))]
                here += [(x, z) for x, z in grid if inside(A.poly, x, z, .32) and clear(A.boxes, A.chair0, x, z, .30, .04, 1.2)]; spots += [(x, z, t) for x, z in here if wish is None or wish != "desk" or near_desk(x, z)]
            for o in desks if ok("desk", "chair") else []:      # working at the desk: the body faces it, the phone looks from the side
                w, h, d = spec.size_of(o); yaw = o.get("yaw_deg", 0.)
                t = kind("desk", o["id"], "talking", seat_h, int(seat is not None), math.radians(yaw + 180), math.radians(20), rule_=1 if seat else 0, busy_=1)
                for lx in (-.25, 0., .25):
                    if abs(lx) < w / 2 - .2: dx, dz = spec.yaw_xz(yaw, lx, d / 2 + .34); spots.append((o["pos"][0] + dx, o["pos"][2] + dz, t))
                if seat and near_desk(*A.chair_home[:2]): spots.append((*A.chair_home[:2], t))
            for o in J["objects"]:
                if o["kind"] not in ("bed", "mattress", "sofa") or not ok(o["kind"], o["id"], "edge"): continue
                w, h, d = spec.size_of(o); yaw = o.get("yaw_deg", 0.); top = o["pos"][1] + (min(h, .52) if o["kind"] == "bed" else o.get("seat_h", .43) if o["kind"] == "sofa" else h) - .03
                if top < .25 and wish is None: continue                            # nobody sits down on a mattress on the floor to talk to a phone, unless they ask for it
                for nx, nz, L, r in ((1, 0, d, w), (-1, 0, d, w), (0, 1, w, d)) if o["kind"] != "sofa" else ((0, 1, w, d),):
                    at = lambda s, out: (lambda q: (o["pos"][0] + q[0], o["pos"][2] + q[1]))(spec.yaw_xz(yaw, nx * out + (0 if nx else s), nz * out + (s if nx else 0)))
                    free = [s for s in np.linspace(-L / 2 + .3, L / 2 - .3, max(2, round((L - .6) / .3) + 1)) if L > .6 and inside(A.poly, *at(s, r / 2 + .3), .12) and clear(A.boxes, A.chair0, *at(s, r / 2 + .3), .14, .03, .45)
                            and clear(A.boxes, len(A.boxes), *at(s, r / 2 - .22), .2, top + .15, top + .9)]
                    if not free: continue
                    a, b = at(min(free), r / 2 - .22), at(max(free) + 1e-3, r / 2 - .22); dx, dz = spec.yaw_xz(yaw, nx, nz)
                    t = kind(o["kind"], o["id"], "talking", top, 0, math.atan2(dx, dz), math.radians(40), (*a, *b), 2); spots += [(*at(s, r / 2 - .22), t) for s in free]
        self.S_ = np.array(spots, float).reshape(-1, 3); self.G = Places(np.array(pose + [0], np.int64), np.array(chair + [0], np.int64), np.array(face + [0.]), np.array(turn + [0.]), np.array(edge + [nan], float), np.array(rule + [0], np.int64), np.array(busy + [0], np.int64), np.full(len(pose) + 1, 1. * away)); self.near_desk = near_desk if not (subject and subject.get("pos")) else lambda x, z: True
        self.stands = np.array([by[o]["kind"] in STANDS for o in S.owner], bool).reshape(-1)
        # phone standing on furniture
        C = []
        for i, b in enumerate(A.boxes):
            top = b[1] + b[4]
            if not self.stands[i] or not .35 < top < 1.6 or min(b[3], b[5]) < .1: continue
            nx, nz = max(1, round(2 * b[3] / .3)), max(1, round(2 * b[5] / .3))
            for lx in ((np.arange(nx) + .5) / nx * 2 - 1) * (b[3] - .06):
                for lz in ((np.arange(nz) + .5) / nz * 2 - 1) * (b[5] - .06):
                    x, z = b[0] + b[6] * lx + b[7] * lz, b[2] - b[7] * lx + b[6] * lz
                    C += [(x, top + r, z) for r in RAISE if inside(A.poly, x, z, .05) and standing_on(A, self.stands, x, top + r, z) >= 0]
        self.C = np.array(C, float).reshape(-1, 3)
