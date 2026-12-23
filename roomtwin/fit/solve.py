"""One object: from named points in several photos to position, turn and size.

    entry, problem = fit_object(answer, J, views, done)

`answer` is one object of an answers file (roomtwin.capture.tasks), `J` holds the room, `done` the entries fitted so far (what it may stand on).
The entry is ready for room.json: size, pos, yaw_deg, sessions, source, sigma, evidence.

How: every point of the model (models.py) must land on the pixel where it was read. Least squares over pose, size and the kind's unknowns, with
a robust loss and weak guesses for what nobody could see. What the object stands on or hangs on fixes its height or its distance from the wall:
that is why one photo can be enough. Movable things get one pose per photo session, the size is shared. Every start direction is
tried, and the names are also tried with left and right exchanged, because that is the most common reading mistake.
"""
from __future__ import annotations
import math

import numpy as np
from scipy.optimize import least_squares

from .. import spec
from ..capture import tasks as T
from ..references import KNOWN_OBJECTS
from .models import LINES, MODELS, Circle, Rim, Side

SIZE_GUESS = .35                         # one sigma of a size nobody could see, as a fraction of the kind's usual size
LEVEL = {"bed": "mattress_h", "chair": "seat_h", "office_chair": "seat_h", "sofa": "seat_h"}     # height of the surface things lie on, where it is not the top
SES = "ABCDEFGH"
ROUND = {k for k, m in MODELS.items() if "left_most" in m.points({"w": 1., "h": 1., "d": 1., "side": 1, "blades": 3, **{n: q[0] for n, q in m.unknown.items()}})}


def session_name(view):
    return SES[view.session]


def top_of(e):
    """Height of the surface that things stand on."""
    return e["pos"][1] + e.get(LEVEL.get(e["kind"], ""), spec.size_of(e)[1])


def flip(name, blades=3):
    if name.startswith("blade_"):
        i = int(name[6:]); return f"blade_{1 if i == 1 else blades + 2 - i}"
    return name.replace("left", "\0").replace("right", "left").replace("\0", "right")


def leaned(L, deg):
    """A point of something that leans back by `deg`, turned about its lower edge line through pos (as in roomtwin.blend)."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg)); return L[0], c * L[1] + s * L[2], -s * L[1] + c * L[2]


class Problem:
    """The unknowns of one object as a flat vector, and how far its points are from where they were read."""

    def __init__(self, a, J, views, done, sessions=None, flipped=False, only=None):
        self.a, self.J, self.views, self.done, self.kind = a, J, views, done, a["kind"]
        self.model = MODELS[self.kind]; self.H = J["room"]["height"]
        self.fixed = {"blades": int(a.get("attrs", {}).get("blades", 3))} if self.kind == "fan" else {}
        obs = [(flip(n, self.fixed.get("blades", 3)) if flipped else n, o) for n, q in T.observations({"objects": [a]}, views)[a["id"]].items() for o in q]
        self.obs = [(n, o) for n, o in obs if only is None or o.photo in only]
        self.photos = sorted({o.photo for _, o in self.obs}, key=list(views).index)
        self.groups = sorted({session_name(views[p]) for p in self.photos}) if sessions else ["*"]
        self.group = [self.groups.index(session_name(views[o.photo])) if sessions else 0 for _, o in self.obs]
        self._shared(); self._surface()
        self.free = [k for k in self.start if k not in self.fixed]
        self.per = [f"{k}@{g}" for g in range(len(self.groups)) for k in self.pose_names]
        v = [views[o.photo] for _, o in self.obs]
        self.P = np.array([w.K @ np.c_[w.R, w.t] for w in v]).reshape(-1, 3, 4); self.C = np.array([w.C for w in v]).reshape(-1, 3)
        self.uv = np.array([[o.u, o.v] for _, o in self.obs]).reshape(-1, 2); self.sig = np.array([o.sigma for _, o in self.obs]); self.unit = np.array([T.unit(w) for w in v])
        self.f = np.array([w.K[0, 0] for w in v]); self.ray = np.einsum("nij,nj->ni", np.array([w.R.T @ np.linalg.inv(w.K) for w in v]).reshape(-1, 3, 3), np.c_[self.uv, np.ones(len(self.uv))])
        self.targets = []                                      # faces measured in the depth maps, only with --depth (checks.depth_targets)
        self.near = np.full(len(self.obs), np.nan)             # rough distance of every point, for things seen from one spot only
        for g in range(len(self.groups)):
            mine = [i for i, q in enumerate(self.group) if q == g]
            if mine and np.ptp(self.C[mine], 0).max() < .3:    # one photo, or several from the same spot
                for n in {self.obs[i][1].photo for i in mine}:
                    self._rough_depth([i for i in mine if self.obs[i][1].photo == n])

    def _rough_depth(self, mine):
        """Distance in the depth map a little inside the object, next to each point (at the point itself is a jump to what is behind)."""
        v = self.views[self.obs[mine[0]][1].photo]
        if len(mine) > 1 and v.depth_path.exists():
            d = v.depth(); w, h = d.size; q = self.uv[mine]; q = (q + .15 * (q.mean(0) - q)) * [w / v.width, h / v.height]; x, y = np.clip(q.astype(int), 0, [w - 1, h - 1]).T
            z = d.depth_m[y, x].astype(float); z[(z <= 0) | (self.sig[mine] > 3 * self.unit[mine])] = np.nan; self.near[mine] = z      # not for hidden points

    # -- unknowns

    def _shared(self):
        """Size and the kind's own unknowns: start value, guess (mean, sigma), limits. Known values are fixed."""
        a, at = self.a, self.a.get("attrs", {}); w, h, d = spec.KINDS.get(self.kind, ((1., .1, .1), 0))[0]
        if self.kind in spec.LIGHTS:
            w, h, d = spec.LIGHT_SIZE.get(self.kind, (.6, .6, .02))
        if self.kind in T.OPENINGS:
            w, h, d = (.85, 2.03, .001) if self.kind == "door" else (1.2, 1.2, .001); self.fixed["d"] = .001
        if self.kind == "column":
            h = self.H
        self.start = {"w": w, "h": h, "d": d}; self.guess = {k: (v, SIZE_GUESS * v) for k, v in self.start.items()}
        self.limits = {k: (.002, 7.) for k in self.start}
        known = KNOWN_OBJECTS.get(at.get("model"))
        g = [known["width_m"], None, known["depth_m"]] if known else a.get("size_guess") or [None] * 3
        for k, v in zip("whd", g):
            if v:
                self.start[k] = v; self.guess[k] = (v, .02 * v if known else .1 * v)
        for k, (s, sg, lo, hi) in self.model.unknown.items():
            self.start[k], self.guess[k], self.limits[k] = s, (s, sg), (lo, hi)
        if a.get("leans"):                                          # a picture or board leaning on something: anything may
            self.start["lean"], self.guess["lean"], self.limits["lean"] = 10., (10., 15.), (-30., 60.)
        read = {n for n, _ in self.obs}
        if self.kind == "desk":
            p = at.get("pedestal"); self.fixed["side"] = -1 if isinstance(p, dict) and p.get("side") == "left" else 1
        if self.kind == "monitor" and not any(n.startswith("panel_bottom") for n in read):
            self.guess["panel"] = (w * 9 / 16, .01)
        if self.kind == "laptop" and at.get("open") is False:
            self.fixed["lid"] = 0.; self.start["h"] = .016; self.guess["h"] = (.016, .002)
        if self.kind == "column" and not any(n.startswith("top") for n in read):
            self.fixed["h"] = h
        self.round = self.kind in ("mug", "stool") or self.kind == "clutter" and at.get("shape", "cylinder") not in ("box", "book")      # as deep as wide
        self.start.update(self.fixed)

    def _surface(self):
        """What it stands or hangs on: names of the pose unknowns, and how a pose becomes x, y, z, yaw."""
        a = self.a; on = a.get("on", "floor"); self.wall = None; self.yaw_guess = None; self.back = None
        room_walls = spec.walls(self.J)
        if on == "wall" or a.get("face") or self.kind in T.OPENINGS or self.kind == "beam":
            self.pose_names = ("s", "off") if self.kind == "door" else ("s", "off", "y"); self.wall = self._which_wall(room_walls) if not a.get("face") else self._face(self.done[on], a["face"])
            m, sg = self.model.off; self.off = (a.get("off", m), .005 if "off" in a or self.kind in T.OPENINGS else sg)
            return
        self.pose_names = ("x", "z", "yaw") if a.get("height") != "free" else ("x", "z", "yaw", "y")
        self.level = []
        for g in self.groups:
            o = a.get("sessions", {}).get(g, {}).get("on", on)
            if o == "floor": y = 0.
            elif o == "ceiling": y = self.H
            elif o in self.done: y = top_of({**self.done[o], **self.done[o].get("sessions", {}).get(g, {})})
            else: raise ValueError(f"{a['id']} stands on {o!r}, which has not been fitted")
            self.level.append(y)

    def _which_wall(self, walls):
        """The wall most lines of sight hit first (walls seen from behind do not count: a camera may stand in a doorway)."""
        if "wall" in self.a:
            return walls[self.a["wall"]]
        votes = np.zeros(len(walls))
        for _, o in self.obs:
            v = self.views[o.photo]; C = v.C[[0, 2]]; d = (v.backproject([[o.u, o.v]], 1.)[0] - v.C)[[0, 2]]; best = None
            for w in walls:
                dn = d @ w["n"]
                if dn < -1e-6 and (t := ((w["A"] - C) @ w["n"]) / dn) > 0 and -.15 < (C + t * d - w["A"]) @ w["u"] < w["L"] + .15 and (best is None or t < best[0]):
                    best = t, w["i"]
            if best:
                votes[best[1]] += 1
        return walls[int(np.argmax(votes))]

    @staticmethod
    def _face(e, face):
        """An upright side of another object, described like a wall."""
        w, h, d = spec.size_of(e); yaw = e.get("yaw_deg", 0.); turn = {"front": 0, "right": 90, "back": 180, "left": -90}[face]
        L, D = (w, d) if turn in (0, 180) else (d, w); y2 = yaw + turn; n = np.array(spec.yaw_xz(y2, 0, 1)); u = np.array(spec.yaw_xz(y2, 1, 0))
        return {"i": face, "A": np.array([e["pos"][0], e["pos"][2]]) + n * D / 2 - u * L / 2, "u": u, "n": n, "L": L, "y": e["pos"][1]}

    def pose(self, q):
        """Pose unknowns of one session -> x, y, z, yaw (radians)."""
        if self.wall is not None:
            w = self.wall; p = w["A"] + w["u"] * q["s"] + w["n"] * (q["off"] + q["_d"] / 2)
            return p[0], q.get("y", 0.), p[1], math.atan2(w["n"][0], w["n"][1])
        return q["x"], q.get("y", q["_level"]), q["z"], q["yaw"]

    def split(self, x):
        """Vector -> (shared parameters, [x, y, z, yaw per session])."""
        p = {**self.start, **dict(zip(self.free, x))}; m, k = len(self.free), len(self.pose_names); poses = []
        if self.kind == "beam":
            p["h"] = max(.02, self.H - x[m + 2])
        if self.kind == "laptop" and p["lid"] > 1:
            p["h"] = p["d"] * math.cos(math.radians(p["lid"] - 90))
        for g in range(len(self.groups)):
            q = dict(zip(self.pose_names, x[m + g * k:m + (g + 1) * k])); q["_d"] = p["d"]; q["_level"] = self.level[g] if self.wall is None else 0.
            poses.append(self.pose(q))
        return p, poses

    # -- residuals

    def predict(self, x, poses=None):
        """Difference in full-photo pixels between model and reading, per observation, and depth of the point."""
        p, own = self.split(x); poses = poses or own; at = self.model.points(p); n = len(self.obs); X = np.zeros((n, 3)); special = []
        T_ = [(np.array(q[:3]), math.cos(q[3]), math.sin(q[3])) for q in poses]
        if p.get("lean"):
            at = {k: leaned(L, p["lean"]) if type(L) is tuple else L for k, L in at.items()}
        for i, (name, _) in enumerate(self.obs):
            t, c, s = T_[self.group[i]]; L = at[name]
            if isinstance(L, (Side, Rim, Circle)):
                L = self._place(L, i, t, c, s)
            if len(L) == 2:                                        # an outline: two ends of an upright line
                special.append((i, [self._world(e, t, c, s) for e in L])); L = L[0]
            X[i] = self._world(L, t, c, s)
        q = np.einsum("nij,nj->ni", self.P[:, :, :3], X) + self.P[:, :, 3]; z = np.maximum(q[:, 2], .05); r = q[:, :2] / z[:, None] - self.uv
        for i, (A, B) in special:
            a, b = ((self.P[i] @ np.r_[E, 1.]) for E in (A, B)); a, b = a[:2] / max(a[2], .05), b[:2] / max(b[2], .05)
            e = (b - a) / (np.linalg.norm(b - a) + 1e-9); nrm = np.array([-e[1], e[0]]); r[i] = nrm * (nrm @ (a - self.uv[i]))
        for i, (name, _) in enumerate(self.obs):
            if isinstance(at[name], Rim):
                r[i, 0] *= .25                                     # the highest point says little about left and right
        return r, z

    @staticmethod
    def _world(L, t, c, s):
        return t[0] + c * L[0] + s * L[2], t[1] + L[1], t[2] - s * L[0] + c * L[2]

    def _place(self, L, i, t, c, s):
        """Where a Side, Rim or Circle point is for the camera of observation i, in the object's own axes."""
        dx, dz = self.C[i, 0] - t[0], self.C[i, 2] - t[2]; cx, cz = c * dx - s * dz, s * dx + c * dz
        if isinstance(L, Circle):
            k = (t[1] + L.y - self.C[i, 1]) / (self.ray[i, 1] if abs(self.ray[i, 1]) > 1e-6 else -1e-6); gx, gz = dx + k * self.ray[i, 0], dz + k * self.ray[i, 2]
            q = np.array([c * gx - s * gz, s * gx + c * gz]); q *= L.r / (np.linalg.norm(q) + 1e-9); return q[0], L.y, q[1]
        if isinstance(L, Rim):
            n = math.hypot(cx, cz) + 1e-9; e = np.array([cx, cz]) / n * (-1 if self.C[i, 1] > t[1] + L.h else 1); k = math.hypot(L.rx * e[0], L.rz * e[1]) + 1e-9
            return L.rx ** 2 * e[0] / k, L.h, L.rz ** 2 * e[1] / k
        q = np.array([cx / L.rx, cz / L.rz]); D = max(np.linalg.norm(q), 1.001); a = math.atan2(q[1], q[0]) - L.sign * math.acos(1 / D)
        x, z = L.rx * math.cos(a), L.rz * math.sin(a); return (x, .1 * L.h, z), (x, .9 * L.h, z)

    def residual(self, x, soft=1.):
        r, z = self.predict(x); s = np.hypot(self.sig, self.model.soft * self.f / z) * soft
        out = [(r / s[:, None]).ravel()]; p, poses = self.split(x)
        out.append([(p[k] - self.guess[k][0]) / self.guess[k][1] for k in self.free])
        have = ~np.isnan(self.near)
        if have.any():
            wide = .3 * min(p["w"], p["d"]) if self.kind in ROUND else 0.
            out.append((z - self.near)[have] / (.04 + .02 * z[have] + wide))
        m, k = len(self.free), len(self.pose_names)
        if self.round:
            out.append([(p["d"] - p["w"]) / (.05 * p["w"])] + [10 * math.sin(q[3] / 2) for q in poses])
        for g, (px, py, pz, yaw) in enumerate(poses):
            if self.wall is not None:
                out.append([(x[m + g * k + 1] - self.off[0]) / self.off[1]])
            elif self.back is not None:                            # its back is near this wall
                w = self.back; b = np.array([px - math.sin(yaw) * p["d"] / 2, pz - math.cos(yaw) * p["d"] / 2])
                out.append([math.remainder(yaw - math.atan2(*w["n"]), 2 * math.pi) / math.radians(2), ((b - w["A"]) @ w["n"] - .02) / .03])
        for g, axis, side, Q, s in self.targets:                   # a face seen in the depth map
            px, py, pz, yaw = poses[g]; c, sn = math.cos(yaw), math.sin(yaw)
            L = (c * (Q[0] - px) - sn * (Q[2] - pz), Q[1] - py, sn * (Q[0] - px) + c * (Q[2] - pz)); half = (p["w"] / 2, p["h"], p["d"] / 2)[axis]
            out.append([(side * L[axis] - half) / s])
        return np.concatenate(out)

    # -- solving

    def starts(self):
        """Start vectors: every plausible direction, placed where the lines of sight cross the expected heights."""
        shared = [self.start[k] for k in self.free]; res = []
        if self.wall is not None:
            w = self.wall; pose = []
            for g in range(len(self.groups)):
                hit = []
                for i in np.flatnonzero(np.array(self.group) == g):
                    C, d = self.C[i], self.ray[i]; dn = d[0] * w["n"][0] + d[2] * w["n"][1]
                    if dn < -1e-6:
                        X = C + d * (((w["A"][0] - C[0]) * w["n"][0] + (w["A"][1] - C[2]) * w["n"][1]) / dn); hit.append([(X[0] - w["A"][0]) * w["u"][0] + (X[2] - w["A"][1]) * w["u"][1], X[1]])
                hit = np.array(hit) if hit else np.array([[w["L"] / 2, 1.]]); lo, hi = hit.min(0), hit.max(0)
                pose += [(lo[0] + hi[0]) / 2, self.off[0], lo[1]][:len(self.pose_names)]
            if "w" in self.free and len(hit) > 1:
                shared[self.free.index("w")] = max(.02, hi[0] - lo[0])
            if "h" in self.free and len(hit) > 1:
                shared[self.free.index("h")] = max(.02, hi[1] - lo[1])
            return [(None, np.r_[shared, pose])]
        walls = spec.walls(self.J)
        yaws = [(math.atan2(*w["n"]), w) for w in walls] if self.a.get("against_wall") else [(math.radians(spec.main_yaw(self.J) + 45 * k), None) for k in range(8)]
        if self.round:
            yaws = [(0., None)]
        if self.a.get("yaw_deg") is not None:
            yaws = [(math.radians(self.a["yaw_deg"]), None)]
        at = self.model.points(self.start)
        for yaw, back in yaws:
            pose = []; c, s = math.cos(yaw), math.sin(yaw)
            for g, y in enumerate(self.level):
                hit = []
                for i in np.flatnonzero(np.array(self.group) == g):
                    L = at[self.obs[i][0]]; C, d = self.C[i], self.ray[i]; off = L if type(L) is tuple else (0., getattr(L, "h", 0.) * .5, 0.)
                    k = (y + off[1] - C[1]) / d[1] if abs(d[1]) > .03 * np.linalg.norm(d) else -1
                    if k > 0 and k * np.linalg.norm(d) < 12:
                        hit.append([C[0] + k * d[0] - (c * off[0] + s * off[2]), C[2] + k * d[2] - (-s * off[0] + c * off[2])])
                pose += [*(np.median(hit, 0) if hit else (0., 0.)), yaw] + ([y] if len(self.pose_names) == 4 else [])
            res.append((back, np.r_[shared, pose]))
        return res

    def bounds(self):
        lo = [self.limits[k][0] for k in self.free]; hi = [self.limits[k][1] for k in self.free]; m = len(self.per)
        return np.r_[lo, [-50.] * m], np.r_[hi, [50.] * m]

    def refine(self, x, soft=1.):
        lo, hi = self.bounds(); x = np.clip(x, lo + 1e-6, hi - 1e-6)
        return least_squares(self.residual, x, bounds=(lo, hi), loss="soft_l1", x_scale=np.maximum(.03, .3 * np.abs(x)), args=(soft,), max_nfev=60, xtol=1e-7, ftol=1e-7)

    def solve(self):
        """Best of all starts. A first pass with very soft pixels brings each start near, then the exact one."""
        rough = []
        for back, x in self.starts():
            self.back = back; r = self.refine(x, 8.); rough.append((r.cost, back, r.x))
        rough.sort(key=lambda q: q[0]); best = None
        for _, back, x in rough[:3]:
            self.back = back; r = self.refine(x)
            if best is None or r.cost < best[0].cost:
                best = r, back
        self.sol, self.back = best; self.x = self.sol.x
        return self

    # -- what came out

    def px(self, x=None, poses=None):
        """Distance between model and reading per observation, in sheet units."""
        return np.linalg.norm(self.predict(self.x if x is None else x, poses)[0], axis=1) / self.unit

    def px_of(self, e):
        """The same for the entry as it stands in room.json now, after the layout step moved it."""
        q = [{**e, **e.get("sessions", {}).get(g, {})} for g in self.groups]
        return self.px(poses=[(*o["pos"], math.radians(o.get("yaw_deg", 0.))) for o in q])

    def sigma(self):
        """One sigma of every unknown, scaled up when the points fit worse than expected. Unseen things keep the width of their guess."""
        J = self.sol.jac; dof = max(1, 2 * len(self.obs) - len(self.x)); s2 = max(1., 2 * self.sol.cost / dof)
        return dict(zip(self.free + self.per, np.sqrt(np.maximum(np.diag(np.linalg.pinv(J.T @ J)), 0) * s2)))

    def leave_one_out(self):
        """Fit without one photo, then ask how well that photo's points are predicted. Median in sheet units, or None."""
        err = []
        for v in self.photos:
            rest = [q for q in self.photos if q != v]
            if not rest or len(self.groups) > 1 and not any(self.views[q].session == self.views[v].session for q in rest):
                continue
            q = Problem(self.a, self.J, self.views, self.done, self.groups != ["*"], self.flipped, only=rest)
            if len(q.groups) != len(self.groups) or q.free != self.free:
                continue
            q.back = self.back; q.wall = self.wall; q.sol = q.refine(self.x)
            err += list(self.px(q.sol.x)[[o.photo == v for _, o in self.obs]])
        return float(np.median(err)) if err else None

    flipped = False


# ------------------------------------------------------------------------------------------------ the whole step for one object

def fit_object(a, J, views, done, use_depth=False):
    if a["kind"] in LINES:
        return fit_line(a, J, views, done), None
    movable = bool(a.get("movable"))
    P = Problem(a, J, views, done, movable).solve(); notes = []
    if len(P.groups) > 1 and "sessions" not in a:                  # did it move at all? One pose for all photos is more certain
        Q = Problem(a, J, views, done, False).solve()
        if np.median(Q.px()) < 1.25 * np.median(P.px()) + .5 and np.max(Q.px()) < 1.25 * np.max(P.px()) + 2:
            P = Q; notes.append("stands in the same place in all sessions")
    M = Problem(a, J, views, done, P.groups != ["*"], flipped=True)
    if a["kind"] not in ROUND and np.median(P.px()) > 4 and any(n != m for (n, _), (m, _) in zip(M.obs, P.obs)):       # left and right exchanged in all photos?
        M.solve()
        if M.sol.cost < .4 * P.sol.cost and np.median(M.px()) < .5 * np.median(P.px()):
            M.flipped = True; P = M; notes.append("left and right were exchanged in the reading: corrected")
    if use_depth:
        from .checks import depth_targets
        P.targets = depth_targets(P, entry(P, notes)); P.sol = P.refine(P.x); P.x = P.sol.x
    return entry(P, notes), P


def _round(v):
    return {k: _round(q) for k, q in v.items()} if isinstance(v, dict) else [_round(q) for q in v] if isinstance(v, (list, tuple)) else round(float(v), 4) if isinstance(v, float) else v


def _keep(a):
    """Fields of the answer that room.json keeps as they are."""
    e = {"id": a["id"], "name": a.get("name", a["id"].replace("_", " ").capitalize()), "kind": a["kind"]}; at = dict(a.get("attrs", {}))
    if a["kind"] in spec.LIGHTS:
        e["on"] = bool(at.pop("on", True))
        if a.get("on") not in (None, "floor", "wall", "ceiling"):
            e["stands_on"] = a["on"]
    else:
        if a.get("on") not in (None, "floor", "wall", "ceiling"):
            e["on"] = a["on"]
        at.pop("pedestal", None)
    if a["kind"] == "monitor" and "screen" in at:
        e["nits"] = 120 if at.pop("screen") == "on" else 0
    if a["kind"] == "laptop" and at.pop("open", None) is False:
        e["open_deg"] = 0
    e.update({k: a[k] for k in ("movable", "tidy", "tags", "mat") if a.get(k)}); e.update(at)
    if a.get("look"):
        e["desc"] = a["look"]
    return e


def entry(P, notes=()):
    """room.json entry (or an opening of a wall) from a solved problem."""
    a, k = P.a, P.kind; p, poses = P.split(P.x); s = P.sigma(); e = _keep(a); px = P.px(); r = lambda v, n=4: round(float(v), n)
    worst = int(np.argmax(px)); m = len(P.free)
    ev = {"photos": [q.replace("IMG_", "") for q in P.photos], "points": len(px), "px": r(np.median(px), 1), "px_max": r(px[worst], 1), "worst": f"{P.obs[worst][1].photo} {P.obs[worst][0]}"}
    size_sigma = {q: s.get(q, 0.) for q in "whd"}
    guessed = [n for n, q in zip(("width", "height", "depth"), "whd") if q in P.free and s[q] > .5 * P.guess[q][1]]
    if guessed:
        ev["guessed"] = guessed                                    # not seen from the photos: usual size of the kind
    if notes:
        ev["notes"] = list(notes)
    if k in T.OPENINGS:
        q = dict(zip(P.pose_names, P.x[m:])); L = P.wall["L"]
        return {"wall": P.wall["i"], "kind": k, "s0": r(max(0, q["s"] - p["w"] / 2)), "s1": r(min(L, q["s"] + p["w"] / 2)), "y0": r(max(0, q.get("y", 0.))), "y1": r(min(P.H, q.get("y", 0.) + p["h"])),
                **{n: v for n, v in e.items() if n not in ("kind", "movable") and not (n == "on" and k in spec.LIGHTS)}, "source": "fit", "sigma": {"width": r(s["w"]), "height": r(s["h"])}, "evidence": ev}
    pose = lambda q: {"pos": [r(q[0]), r(q[1]), r(q[2])], "yaw_deg": r(math.degrees(math.remainder(q[3], 2 * math.pi)), 2)}
    e.update(pose(poses[0])); size = [r(p[q]) for q in "whd"]
    if k == "tube":
        e["length"] = size[0]
    else:
        e["size"] = size
    if abs(p.get("lean", 0.)) > max(1., 2 * s.get("lean", 0.)):
        e["lean_deg"] = r(p["lean"], 1)
    e.update({n: _round(v) for n, v in P.model.options(p, {n for n, _ in P.obs}).items() if not (k == "laptop" and n in e)})
    if P.groups != ["*"]:
        e["sessions"] = {g: {**pose(q), **({"on": a["sessions"][g]["on"]} if a.get("sessions", {}).get(g, {}).get("on") else {})} for g, q in zip(P.groups, poses)}
        for g in sorted({session_name(v) for v in P.views.values()} - set(P.groups)):
            e["sessions"][g] = {"absent": True}                    # movable and never read in that session: do not claim it was there
        for g, q in a.get("sessions", {}).items():
            e["sessions"][g] = {**e["sessions"].get(g, {}), **q}
    pos_sigma = [math.hypot(*(s.get(f"{n}@0", 0.) for n in q)) for q in ((("s", "off"),) if P.wall is not None else (("x", "z"),))]
    e["source"] = "fit"
    e["sigma"] = {"pos": r(pos_sigma[0]), "size": [r(size_sigma[q]) for q in "whd"], "yaw_deg": r(math.degrees(s.get("yaw@0", 0.)), 2)}
    e["evidence"] = ev
    return e


# ------------------------------------------------------------------------------------------------ cables, wires, light strings

def fit_line(a, J, views, done):
    """Points along a wire. Two or more photos: where the lines of sight meet. One photo: the surface under the pixel (depth map), or the wall,
    floor or furniture it is said to lie on."""
    pts = T.observations({"objects": [a]}, views)[a["id"]]; out, how, px = [], [], []
    for n in sorted(pts, key=lambda q: int(q[1:])):
        g = pts[n]; g = [o for o in g if o.session == g[0].session] if a.get("movable") else g; X = None
        if len(g) > 1:
            q = T._fit_point(g, views)
            if q["angle_deg"] > 5 and q["worst_px"] < 10:
                X = q["xyz"]; how.append("photos"); px.append(q["worst_px"])
        if X is None:
            X = _single(g[0], a, J, views, done); how.append("surface")
        out.append([round(float(c), 4) for c in X])
    e = _keep(a); c = np.mean(out, 0)
    e.update(pos=[0., 0., 0.] if a["kind"] != "fairy" else [round(float(q), 4) for q in c], points=out, source="fit",
             evidence={"photos": sorted({o.photo.replace("IMG_", "") for g in pts.values() for o in g}), "points": len(out), "from": {k: how.count(k) for k in dict.fromkeys(how)}, **({"px": round(float(np.median(px)), 1)} if px else {})})
    return e


def _single(o, a, J, views, done):
    v = views[o.photo]; on = a.get("on", "floor")
    if v.depth_path.exists():
        X, _, ok = v.lift([[o.u, o.v]])
        if ok[0]:
            return X[0]
    C, d = v.C, v.backproject([[o.u, o.v]], 1.)[0] - v.C
    if on == "wall":
        w = min((w for w in spec.walls(J) if d[[0, 2]] @ w["n"] < 0), key=lambda w: q if (q := ((w["A"] - C[[0, 2]]) @ w["n"]) / (d[[0, 2]] @ w["n"])) > 0 else 1e9)
        return C + d * ((w["A"] - C[[0, 2]]) @ w["n"]) / (d[[0, 2]] @ w["n"])
    y = {"floor": 0., "ceiling": J["room"]["height"]}.get(on); y = top_of(done[on]) if y is None else y
    return C + d * (y - C[1]) / d[1]
