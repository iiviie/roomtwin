"""The lighting advisor: what is the light like now, and what is the smallest change that makes it good?

The ladder: 1 what is already there (switches, a white page on the screen, turning or moving the chair), 2 moving lamps you own,
3 free tricks (bounce off a wall, a white sheet, the curtain), 4 one purchase. A step is only shown when it gains at least
GAIN points over the step before; within a step the least effort within GAIN points of the best wins. docs/light.md explains it.
"""
import itertools, math
import numpy as np
from .. import spec
from . import words
from .engine import rect, lux_on, UP
from .lamps import MOVABLE, direction, head_of, lamp_head, spread, tilt_of
from .score import Camera, REG, join, mirrored, score, stack

GAIN = 3.
SHELVES = ("desk", "table", "cabinet", "shelf", "stool", "box", "rounded_box")          # a desk lamp can stand on these
SOFT = {"id": "soft_light", "name": "Soft light", "kind": "panel", "round": True, "size": [.6, .6], "lumens": round(math.pi * 900), "cct": 5600, "cct_range": [2700, 6500],
        "movable": True, "owned": False, "on": False, "unsure": 1.15}                     # 900 lux at 1 m with its cloth on
SOFT_SPEC = ("one soft light, round or square, about 60 cm wide, at least 900 lux at 1 m with its white cloth on, dimmable to 10%, colour adjustable from about 2700 to 6500 K, "
             "colour quality CRI 95 or more, sold as flicker-free, on a stand that reaches 2 m")
wrap = lambda a: (a + 180) % 360 - 180
r2 = lambda p: [round(float(v), 2) for v in p]


class Setup:
    """One complete answer: who sits where, the camera, every lamp with its weight, and the moves that led there."""

    def __init__(self, lab, view, entries, w, effort=0., seat=None, notes=(), style="natural"):
        self.lab, self.view, self.entries, self.w, self.effort, self.seat, self.notes, self.style = lab, view, entries, np.array(w, float), effort, seat, list(notes), style
        self.head, self.cam = lab.head(view["subject"]), Camera.from_view(view, lab.J.get("phone"))
        self.S = stack(lab.lamps(entries), self.head, self.cam, skin=view["subject"].get("skin", .25)); tot, self.s, self.m = score(self.w, self.S, style); self.total = float(tot[0])

    def terms(self):
        return {k: float(v[0]) for k, v in self.s.items()}, {k: float(v[0]) for k, v in self.m.items()}

    def under(self, F):
        """Scores when the lamps really give F times what the file says. F: {id: factors (N,)}"""
        n = len(next(iter(F.values()))); return score(self.w * np.stack([np.broadcast_to(F.get(e.get("fed_by", e["id"]), 1.), n) for e in self.entries], 1), self.S, self.style)[0]

    def preset(self, name="", why=()):
        """The set-up as an entry of room.json "light_presets": one click in Blender and in the viewer."""
        L, m = {}, self.terms()[1]
        for e, w in zip(self.entries, self.w):
            if w <= 0 and (e["id"] in L or e["kind"] in ("screen", "window")) and not (e["kind"] == "screen" and e["now"] > 0):
                continue
            q = {"on": bool(w > 0)}
            if w > 0:
                q.update(lumens=float("%.3g" % (w * e["lumens"])), cct=round(e.get("cct", 5000)))
                if e["kind"] == "screen":
                    q["nits"] = round(w * e["white_nits"])
                if e.get("placed"):
                    q.update({k: e[k] for k in ("pos", "yaw_deg", "tilt_deg", "size") if k in e})
            L[e["id"]] = q
        return {**({"name": name} if name else {}), "lights": L, "wb": int(round(1e6 / m["face_mired"], -2)), "exposure": round(5 - math.log2(m["lux"] / 2.5), 2), "score": round(self.total),
                "why": list(why), "by": "light"}

    def new_lights(self):
        """Lamps of this set-up that room.json does not have yet (white sheet, purchase), ready for J["lights"]."""
        return [{k: v for k, v in e.items() if k not in ("placed", "fed_by", "unsure")} | {"on": False, "owned": False} for e, w in zip(self.entries, self.w) if w > 0 and e["id"] not in self.lab.by_id]


def full_view(J, view):
    """View with a subject and a look_at point."""
    s = view.get("subject") or J.get("subject")
    if not s:
        raise ValueError("nobody to light: give view['subject'] or J['subject'] (pos, yaw_deg, pose)")
    v = {**view, "subject": s}
    if "look_at" not in v:
        v["look_at"] = list(np.array(v["pos"]) + direction(v.get("yaw", 0), -v.get("pitch", 0)))
    return v


def pick(tot, eff):
    """Index of the least effort whose score is within GAIN points of the best."""
    tot, eff = np.asarray(tot), np.asarray(eff); ok = np.nonzero(tot >= tot.max() - GAIN)[0]; return int(ok[np.lexsort((-tot[ok], np.round(eff[ok], 2)))[0]])


class Search:
    def __init__(self, lab, view, when=None, style="natural"):
        self.lab, self.room, self.style = lab, lab.room, style; self.view = full_view(lab.J, view); P, self.when = lab.current(view, when)
        E, w = lab.applied(P, everything=True); self.now = Setup(lab, self.view, E, w, style=style)
        s = self.view["subject"]["pos"]; kinds = {o["id"]: o["kind"] for o in lab.J.get("objects", [])}
        near = {o["id"] for o in lab.J.get("objects", []) if o["kind"] in ("chair", "office_chair", "stool") and math.hypot(o["pos"][0] - s[0], o["pos"][2] - s[2]) < .6}
        B, own = spec.boxes(lab.J); keep = [i for i, o in enumerate(own) if o in kinds and o not in near and B[i, 1] + B[i, 4] > .05]
        self.solid, self.solid_kind = B[keep], [kinds[own[i]] for i in keep]        # furniture a person or a stand would bump into (not the person's own chair, not rugs)

    # ---- where things can be

    def standing_room(self, p, pad, top=9., low=0.):
        """bool per floor point p (n, 2): free of walls and of furniture between heights low and top (arrays are fine)?"""
        p = np.atleast_2d(p); ok = spec.inside(self.lab.J, p[:, 0], p[:, 1], pad); b = self.solid; x, z = p[:, :1] - b[:, 0], p[:, 1:] - b[:, 2]
        hit = (np.abs(b[:, 6] * x - b[:, 7] * z) < b[:, 3] + pad) & (np.abs(b[:, 7] * x + b[:, 6] * z) < b[:, 5] + pad) & (b[:, 1] - b[:, 4] < np.reshape(top, (-1, 1))) & (b[:, 1] + b[:, 4] > low)
        return ok & ~hit.any(1)

    def free(self, q, pad):
        """bool per point q (n, 3): in the room and not in furniture?"""
        q = np.atleast_2d(q); b = self.solid; x, y, z = (q[:, None] - b[None, :, :3]).transpose(2, 0, 1)
        hit = (np.abs(b[:, 6] * x - b[:, 7] * z) < b[:, 3] + pad) & (np.abs(y) < b[:, 4] + pad) & (np.abs(b[:, 7] * x + b[:, 6] * z) < b[:, 5] + pad)
        return spec.inside(self.lab.J, q[:, 0], q[:, 2], pad) & (q[:, 1] > pad) & (q[:, 1] < self.room.H - pad) & ~hit.any(1)

    def shown(self, cam, P):
        """Is any of the points P in the picture and not hidden behind furniture?"""
        P = P[cam.sees(P, 1.03)]; return len(P) > 0 and not self.room.blocked(cam.pos, P).all()

    def stands(self, at, o):
        """Places for a lamp on a floor stand around the face: free floor under it, nothing in the way, neither lamp nor pole in the picture."""
        h, cam, s = at.head, at.cam, o.get("size", [.32, 1.45, .32]); D, A, E = np.meshgrid((.7, .9, 1.2, 1.5), range(-90, 91, 10), (0, 12, 25, 38, 50), indexing="ij"); a, e = np.radians(A.ravel()), np.radians(E.ravel())
        q = h.pos + D.ravel()[:, None] * (np.stack([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)], 1) @ h.M); gap = cam.pos - h.pos
        inside_ring = o["kind"] == "ring" and .6 < np.linalg.norm(gap) < 2.
        if inside_ring:
            q = np.vstack([q, cam.pos])                                              # the phone in the middle of the ring
        ok = self.free(q, .12) & (q[:, 1] < 2.) & (q[:, 1] > .5) & self.standing_room(q[:, [0, 2]], .15, q[:, 1]) & (np.hypot(*(q - h.pos)[:, [0, 2]].T) > .5)
        ok &= (np.hypot(*(q - cam.pos)[:, [0, 2]].T) > .25) | (np.arange(len(q)) == len(D.ravel()))           # not where the phone stands
        ok[ok] = ~self.room.blocked(h.pos, q[ok])[0]; out = []
        for p in q[ok]:
            d = h.pos - p; yaw, tilt = round(math.degrees(math.atan2(d[0], d[2]))), round(-math.degrees(math.asin(d[1] / np.linalg.norm(d))))
            pole = np.c_[np.full(9, p[0]), np.linspace(.05, p[1] - .1, 9), np.full(9, p[2])]; L = o["size"][0] if "size" in o else .32
            if not self.shown(cam, np.vstack([pole, rect(p, d, L, L, 3)])):
                e = {**o, "yaw_deg": yaw, "tilt_deg": tilt, "placed": "stand", "in_ring": bool(np.allclose(p, cam.pos))}
                out.append({**e, "pos": r2([p[0], 0, p[2]]), "size": [s[0], round(float(p[1]), 2), s[2]]} if o["kind"] == "ring" else {**e, "pos": r2(p)})
        return out

    def perches(self, at, o):
        """Places for a desk lamp on desks, tables and low shelves within reach, its head turned to the face."""
        h, out = at.head, []; w, H, d = o.get("size", spec.LIGHT_SIZE["lamp"])
        for b, k in zip(self.solid, self.solid_kind):
            top = b[1] + b[4]
            if k not in SHELVES or not .35 < top < 1.6 or min(b[3], b[5]) < .1:
                continue
            for x, z in itertools.product(*[np.linspace(-e + .1, e - .1, max(1, int((2 * e - .2) / .2) + 1)) if e > .12 else [0.] for e in (b[3], b[5])]):
                dx, dz = b[6] * x + b[7] * z, -b[7] * x + b[6] * z; p = np.array([b[0] + dx, top, b[2] + dz]); g = h.pos - p
                if not .45 < math.hypot(g[0], g[2]) < 1.6 or not self.free(p + [[0, .08, 0], [0, H * .6, 0], [0, H - .05, 0]], .04).all():
                    continue
                e = {**o, "pos": r2(p), "yaw_deg": round(math.degrees(math.atan2(g[0], g[2]))), "placed": "perch"}; c = lamp_head(e); g = h.pos - c; e["tilt_deg"] = round(-math.degrees(math.asin(g[1] / np.linalg.norm(g))))
                if not self.shown(at.cam, np.array([c, p + [0, .05, 0], p + [0, H * .6, 0], p + [0, H - .03, 0]])) and not self.room.blocked(h.pos, c).any():
                    out.append(e)
        return out

    # ---- mixes of what is there

    def levels(self, at, freeze=(), extra=None):
        """All sensible switch positions: (N, lamps). Lamps that hardly reach the face and are not in the picture stay as they are."""
        big = at.S["face"][:, :7].mean(1) * np.where(np.array([e["kind"] for e in at.entries]) == "window", at.w, 1); strong = (big > .03 * big.sum()) | (at.S["inframe"] > 0); L = []
        for i, (e, w) in enumerate(zip(at.entries, at.w)):
            if extra and i in extra:
                L.append(extra[i])
            elif e["kind"] == "window" or i in freeze or e["id"] in freeze or not strong[i] or e.get("owned") is False:
                L.append((w,))                                                      # the sun has no switch
            else:
                L.append(sorted({0., w, 1.}))
        while np.prod([len(v) for v in L]) > 1500:                                  # too many: the weakest lamp stays as it is
            k = min((i for i in range(len(L)) if len(L[i]) > 1), key=lambda i: big[i]); L[k] = (at.w[k],)
        W = np.array(list(itertools.product(*L)), float); return W[(W > 0).any(1)] if (W > 0).any() else W

    def flips(self, W, w0):
        return .3 * (np.abs(W - w0) > .02).sum(1)

    def switches(self):
        """Step 1a: only switches and the screen."""
        n = self.now; W = self.levels(n); tot, eff = score(W, n.S, self.style)[0], self.flips(W, n.w); j = pick(tot, eff)
        return Setup(self.lab, n.view, n.entries, W[j], eff[j], style=self.style)

    def seats(self):
        """Step 1b: turn or move the chair, the phone stays or comes along."""
        n, v = self.now, self.view; s, yaw = v["subject"], v["subject"].get("yaw_deg", 0.); P, C, T = np.array(s["pos"], float), np.array(v["pos"], float), np.array(v["look_at"], float); f, l = n.head.f, n.head.M[0]
        off = wrap(math.degrees(math.atan2(*(C - n.head.pos)[[0, 2]])) - yaw); W = self.levels(n); fl = self.flips(W, n.w); best = []; lamps = self.lab.lamps(n.entries); a0 = max(40, abs(off))
        cands = [(0, 0, t, False) for t in (-45, -30, -15, 15, 30, 45) if abs(off - t) <= a0]           # turn the chair, leave the phone
        cands += [(x, y, t, True) for x, y in ((0, 0), (.3, 0), (-.3, 0), (0, .3), (0, -.3), (.6, 0), (-.6, 0), (0, .6), (0, -.6)) for t in range(-180, 180, 20) if x or y or t]
        for fwd, left, turn, along in cands:
            shift = fwd * f + left * l; y2 = yaw + turn; p = P + shift; spin = lambda q: np.array([*spec.yaw_xz(turn, q[0], q[2])]) if along else q[[0, 2]]
            c, t = (np.array([p[0] + spin(q - P)[0], q[1], p[2] + spin(q - P)[1]]) if along else q for q in (C, T)); knees = p + .35 * direction(y2, 0)
            if not self.standing_room(p[[0, 2]], .2, 1.2, .3)[0] or not self.standing_room(knees[[0, 2]], .05, .5, .1)[0] or not self.free(c, .08)[0]:
                continue
            sub = {**s, "pos": r2(p), "yaw_deg": round(y2 % 360, 1)}; view = {**v, "subject": sub, "pos": r2(c), "look_at": r2(t)}; h = self.lab.head(sub); cam = Camera.from_view(view, self.lab.J.get("phone"))
            if self.room.blocked(c, h.pos)[0, 0] or self.room.in_box(h.pos[None], .12)[0]:
                continue
            tot = score(W, stack(lamps, h, cam, skin=sub.get("skin", .25)), self.style)[0]; eff = fl + .8 * abs(fwd) + .8 * abs(left) + abs(turn) / 90 + (.5 if along else .2); j = pick(tot, eff)
            best.append((tot[j], eff[j], W[j], view, dict(fwd=fwd, left=left, turn=turn, along=along)))
        if not best:
            return None
        k = pick([b[0] for b in best], [b[1] for b in best]); _, eff, w, view, seat = best[k]; return Setup(self.lab, view, n.entries, w, eff, seat, style=self.style)

    # ---- one more lamp, or a lamp somewhere else

    def add(self, at, cands, dims, effort, freeze=(), fixed=False):
        """Best of: the lamps of set-up `at` in every mix (fixed: only as they are) plus one candidate lamp at some brightness and colour."""
        if not cands:
            return None
        X = stack(self.lab.lamps(cands, 4), at.head, at.cam, 4, at.S["skin"]); own = [i for i, e in enumerate(at.entries) if e["id"] == cands[0]["id"]]
        W = at.w[None] if fixed else self.levels(at, freeze); W = W.copy(); W[:, own] = 0; W = np.unique(W, axis=0); base = np.where([e["id"] == cands[0]["id"] for e in at.entries], 0, self.now.w[:len(at.w)] if len(self.now.w) == len(at.w) else at.w)
        G = np.concatenate([np.c_[W, np.full(len(W), d)] for d in dims]); eff = self.flips(G[:, :-1], base) + (at.effort if fixed else at.seat["effort"] if at.seat else 0.); rows = []
        for c, e in enumerate(cands):
            S = join(at.S, X, slice(c, c + 1))
            for K in [k for k in (3200, 4300, 5600) if e["cct_range"][0] <= k <= e["cct_range"][1]] if e.get("cct_range") else [None]:
                if K:
                    S = {**S, "mired": np.r_[at.S["mired"], 1e6 / K]}
                tot = score(G, S, self.style)[0]; ee = eff + effort(e)
                for j in np.argsort(-tot)[:6]:
                    rows.append((tot[j], ee[j], c, G[j], K))
        k = pick([r[0] for r in rows], [r[1] for r in rows]); _, ef, c, w, K = rows[k]; e = cands[c] if not K else {**cands[c], "cct": K}
        return Setup(self.lab, at.view, at.entries + [e], w, ef, at.seat, at.notes, self.style)

    def movable(self):
        return [e for e in self.now.entries if e.get("owned", True) and e.get("movable", e["kind"] in MOVABLE)]

    def reach(self, at, extra=0.):
        d = lambda e: np.linalg.norm((lamp_head(e) if e["kind"] == "lamp" else np.array(e["pos"]) + ([0, e["size"][1], 0] if e["kind"] == "ring" else 0)) - at.head.pos)
        return lambda e: extra + .5 + .2 * d(e) + .005 * abs(e.get("tilt_deg", 0) - 25) - (.1 if e.get("in_ring") else 0)

    def move(self, at):
        """Step 2: every lamp they own that can be moved, one at a time."""
        out = [self.add(at, self.perches(at, o) if o["kind"] == "lamp" else self.stands(at, o), (1.,) if o["kind"] == "lamp" else (.25, .5, 1.), self.reach(at)) for o in self.movable()]; return [s for s in out if s]

    def buy(self, at):
        return self.add(at, self.stands(at, SOFT), (.1, .2, .35, .5, 1.), self.reach(at, 2.))

    # ---- free tricks

    def bounce(self, at):
        """Turn a lamp to a wall or the ceiling where it stands: the lit patch becomes a big soft lamp."""
        out = []
        for o in self.movable():
            here = next((e for e, w in zip(at.entries[::-1], at.w[::-1]) if e["id"] == o["id"]), o); c = []
            for y, t in itertools.product(range(-180, 180, 30), (-60, -30, 0) if o["kind"] == "lamp" else (-30, 0)):
                e = {**here, "yaw_deg": round(wrap(here.get("yaw_deg", 0) + y)), "tilt_deg": t, "placed": "bounce"}; p = lamp_head(e) if o["kind"] == "lamp" else np.array(e["pos"]) + [0, e["size"][1] if o["kind"] == "ring" else 0, 0]; g = at.head.pos - p
                if direction(e["yaw_deg"], t) @ g / np.linalg.norm(g) < .25 and self.free(p, .04)[0]:
                    c.append(e)
            out.append(self.add(at, c, (1.,), lambda e: .4))
        return [s for s in out if s]

    def sheet(self, at):
        """A white bed sheet on the dark side of the face, just outside the picture. It sends back 70% of what falls on it."""
        dark = -float(at.m["bright_side"][0]) or 1.; c, L = [], self.lab.lamps(at.entries); on = [(l, w) for l, w in zip(L, at.w) if w > 0]; mir = np.array([1e6 / l.cct for l, _ in on])
        for az, d in itertools.product((40, 60, 80, 100), (.6, .8, 1.)):
            a = math.radians(dark * az); p = at.head.pos + d * (np.array([math.sin(a), -.1, math.cos(a)]) @ at.head.M); n = at.head.pos - p; n[1] = 0; n /= np.linalg.norm(n); P = rect(p, n, 1.2, 1.2, 4)
            if self.shown(at.cam, P) or not self.free(P, .02).all():
                continue
            E = np.array([w * lux_on(l, P, n, self.room, True).mean() for l, w in on])
            if E.sum() > 5:
                c.append({"id": "white_sheet", "name": "White sheet", "kind": "panel", "pos": r2(p), "yaw_deg": round(math.degrees(math.atan2(n[0], n[2]))), "tilt_deg": 0, "size": [1.2, 1.2], "lumens": round(.7 * E.sum() * 1.44, 1),
                          "cct": round(1e6 / (E @ mir / E.sum())), "movable": True, "placed": "sheet", "fed_by": on[int(np.argmax(E))][0].id})
        return self.add(at, c, (1.,), lambda e: .5, fixed=True)

    def diffuser(self, at):
        """The same sheet hung 40 cm in front of the strongest movable lamp: about 30% of its light gets through, from a 90 cm wide surface."""
        k = [i for i, (e, w) in enumerate(zip(at.entries, at.w)) if w > 0 and e["kind"] in ("ring", "panel", "lamp") and at.S["direct"][i] * w > .4 * (at.S["direct"] @ at.w)]
        if not k:
            return None
        k = k[0]; e = at.entries[k]; ax = direction(e.get("yaw_deg", 0), tilt_of(e)); p = (lamp_head(e) if e["kind"] == "lamp" else np.array(e["pos"]) + [0, e["size"][1] if e["kind"] == "ring" else 0, 0]) + .4 * ax; P = rect(p, ax, .9, .9, 4)
        if self.shown(at.cam, P) or not self.free(P, .02).all() or np.linalg.norm(p - at.head.pos) < .4:
            return None
        c = {"id": "white_sheet", "name": "White sheet", "kind": "panel", "pos": r2(p), "yaw_deg": e.get("yaw_deg", 0), "tilt_deg": tilt_of(e), "size": [.9, .9], "lumens": round(.3 * e["lumens"], 1), "cct": e.get("cct", 5000), "movable": True, "placed": "diffuser", "fed_by": e["id"], "lamp": e}
        w = at.w.copy(); w[k] = 0; b = Setup(self.lab, at.view, at.entries, w, at.effort, at.seat, at.notes, self.style); s = self.add(b, [c], (1.,), lambda e: .6, fixed=True); return s

    def curtain(self, at):
        """By day: the curtain closed, or a thin sheet over the glass when there is no curtain."""
        win = [i for i, e in enumerate(at.entries) if e["kind"] == "window" and at.w[i] > 0]
        if not win:
            return None
        cur = [o for o in self.lab.J.get("objects", []) if o["kind"] == "curtain" and any(math.hypot(o["pos"][0] - at.entries[i]["pos"][0], o["pos"][2] - at.entries[i]["pos"][2]) < 1.6 for i in win)]
        thin = not cur or cur[0].get("mat", {}).get("kind") == "sheer"; k = .4 if thin else .05; W = self.levels(at, extra={i: (at.w[i] * k,) for i in win})
        tot, eff = score(W, at.S, self.style)[0], self.flips(W, self.now.w[:len(at.w)]) + (at.seat["effort"] if at.seat else 0); j = pick(tot, eff)
        do = "Close the curtain." if cur else f"Hang a thin white sheet over the window. It lets about {round(100 * k)}% of the light through and makes it softer."
        return Setup(self.lab, at.view, at.entries, W[j], eff[j], at.seat, [do], self.style)


# ------------------------------------------------------------------------------------------------ what to do, in words

def recipe(now, b):
    """Every action that leads from the light now to set-up b, in the order a person would do them."""
    J, out, h = now.lab.J, [], b.head; spot = lambda p: h.M @ (np.asarray(p) - h.pos)

    def at(p):
        q = spot(p); az = math.degrees(math.atan2(q[0], q[2])); return az, float(np.linalg.norm(q)), "straight in front of you" if abs(az) < 8 else f"{round(abs(az))} degrees to your {words.side(az)}, at {words.clock(az)} if you look at 12"
    if b.seat:
        q = b.seat; move = [f"{round(abs(v) * 100)} cm {w}" for v, w in ((q["fwd"], "forward" if q["fwd"] > 0 else "back"), (q["left"], "to your left" if q["left"] > 0 else "to your right")) if v]
        do = " and ".join(["move your chair " + " and ".join(move)] * bool(move) + [("turn it " if move else "turn your chair ") + f"{abs(q['turn'])} degrees to your {words.side(q['turn'])}"] * bool(q["turn"])); c = np.array(b.view["pos"]); az, d, w = at(c)
        out.append(words.cap(do) + (f". Take the phone along: {math.hypot(*(c - h.pos)[[0, 2]]):.1f} m from you, {w}, {c[1]:.2f} m high." if q["along"] else ". Leave the phone where it is."))
    out += b.notes; n = len(now.entries); off, on = [], []
    moved = {e["id"] for e, w in zip(b.entries[n:], b.w[n:]) if w > 0} | {e["lamp"]["id"] for e in b.entries[n:] if e.get("placed") == "diffuser"}
    for e, w0, w in zip(now.entries, now.w, b.w):
        if abs(w - w0) < .02 or e["id"] in moved or e["kind"] == "window":
            continue
        if e["kind"] == "screen":
            out.append(f"Show an empty white page on {words.the(e)}, full screen, brightness all the way up." if w > w0 else f"Switch {words.the(e)} off, or show something black.")
        else:
            (off if w == 0 else on).append(words.the(e))
    if off:
        out.append(f"Turn {words.both(off)} off.")
    if on:
        out.append(f"Turn {words.both(on)} on.")
    for e, w in zip(b.entries[n:], b.w[n:]):
        if w <= 0:
            continue
        lamp = e.get("lamp", e); p = lamp_head(lamp) if lamp["kind"] == "lamp" else np.array(lamp["pos"]) + [0, lamp["size"][1] if lamp["kind"] == "ring" else 0, 0]; az, d, w_ = at(p); name = words.the(lamp); how = e["placed"]
        w = b.w[[x is lamp for x in b.entries].index(True)] if how == "diffuser" else w; power = "" if how in ("perch", "sheet", "bounce", "diffuser") else " Full power." if w > .9 else f" Dim it to about {round(100 * w)}%."
        if lamp.get("cct_range"):
            power += f" Colour {lamp['cct']} K."
        aim = f"tilted {'down' if tilt_of(lamp) > 0 else 'up'} so that it points at your face" if abs(tilt_of(lamp)) > 4 else "pointing at your face"
        if how == "sheet":
            out.append(f"Hang a white bed sheet (1.2 by 1.2 m) next to you, {d:.1f} m from your face, {w_}, just outside the picture. A door, a chair back or a helper can hold it.")
        elif how == "bounce":
            T = _hit(now.lab, p, direction(lamp["yaw_deg"], tilt_of(lamp))); a2, d2, w2 = at(T[0]); out.append(f"Leave {name} where it is, but turn its light away from you to {T[1]} ({w2}). The lit patch becomes a big soft lamp.")
        elif how == "perch":
            top = next((o for o in J["objects"] if o["kind"] in SHELVES and abs(o["pos"][1] + spec.size_of(o)[1] - lamp["pos"][1]) < .03 and math.hypot(o["pos"][0] - p[0], o["pos"][2] - p[2]) < max(spec.size_of(o))), None)
            out.append(f"Put {name} on {words.the(top) if top else 'the surface'} {d:.1f} m from your face, {w_}, and turn its head to your face.")
        else:
            start = f"Buy or borrow {SOFT_SPEC}. Put it" if e["id"] == SOFT["id"] else f"Put {name}"; mid = "Middle of the ring" if lamp["kind"] == "ring" else "Middle of the light"
            out.append((f"{start} where the phone is, so that the phone looks through the middle of the ring: {d:.1f} m from your face." if lamp.get("in_ring") else f"{start} {d:.1f} m from your face, {w_}.") + f" {mid} {p[1]:.2f} m above the floor, {aim}.{power}")
        if how == "diffuser":
            out.append(f"Hang a thin white sheet (about 90 cm wide) 40 cm in front of {name}, between it and you.")
    return out


def _hit(lab, p, d):
    """Where a beam from p along d ends: (point, 'the ceiling' / 'the wall in that direction')"""
    t = [((lab.room.H - p[1]) / d[1], "the ceiling")] if d[1] > 1e-3 else [(p[1] / -d[1], "the floor")] if d[1] < -1e-3 else []
    for w in lab.room.walls:
        v = d[0] * w["n"][0] + d[2] * w["n"][1]
        if v < -1e-3:
            t.append((((p[0] - w["A"][0]) * w["n"][0] + (p[2] - w["A"][1]) * w["n"][1]) / -v, "the wall"))
    k = min((q for q in t if q[0] > 0), default=(1., "the wall")); return p + k[0] * d, k[1]


def panes(lab, lit):
    """Things that mirror: (name, (centre, normal, half width, half height)). Mirrors always, screens that are off, windows at night."""
    out = []
    for o in lab.J.get("objects", []):
        w, h, d = spec.size_of(o); n = direction(o.get("yaw_deg", 0.), 0)
        if o.get("mirror") or "mirror" in o.get("tags", ()) and o["kind"] in ("frame", "box", "wardrobe"):
            out.append((words.the({"name": o.get("name", "mirror"), **o}), (np.array(o["pos"]) + [0, h / 2, 0] + n * d / 2, n, w / 2, h / 2)))
    out += [(words.the(e), (np.array(e["pos"]), direction(e["yaw_deg"], 0), e["size"][0] / 2, e["size"][1] / 2)) for e in lab.entries if e["kind"] == "screen" and e["id"] not in lit]
    if not any(lab.by_id[i]["kind"] == "window" for i in lit if i in lab.by_id):
        for op in lab.J["room"].get("openings", []):
            if op["kind"] == "window":
                p, yaw = spec.on_wall(lab.J, op["wall"], (op["s0"] + op["s1"]) / 2, (op["y0"] + op["y1"]) / 2, .01); out.append(("the dark window", (np.array(p), direction(yaw, 0), (op["s1"] - op["s0"]) / 2, (op["y1"] - op["y0"]) / 2)))
    return out


def reflections(b):
    """'The mirror shows the tube light in the picture.' for each lamp that is on."""
    L = b.lab.lamps(b.entries); on = [(l, e) for l, e, w in zip(L, b.entries, b.w) if w > 0 and e["kind"] != "screen" and e.get("placed") not in ("sheet",)]
    return [f"{words.cap(n)} shows {words.the(e)} in the picture. Cover it, or turn it a little." for n, p in panes(b.lab, {e["id"] for e, w in zip(b.entries, b.w) if w > 0}) for l, e in on if mirrored(b.cam, p, l, b.lab.room)]


# ------------------------------------------------------------------------------------------------ how sure

def certainty(now, prev, b, n=300, seed=0):
    """The lamps' real output is rarely known. Draw it n times and see how often set-up b still wins."""
    ids = {e.get("fed_by", e["id"]): e for s in (now, prev, b) for e, w in zip(s.entries, s.w) if w > 0}; ent = {e["id"]: e for s in (now, prev, b) for e in s.entries}
    f = {i: spread(ent.get(i, e)) for i, e in ids.items()}; r = np.random.default_rng(seed); F = {i: np.exp(r.normal(0, math.log(v) / 1.645, n)) for i, v in f.items()}
    a, p, c = now.under(F), prev.under(F), b.under(F); out = {"better_than_now": round(float((c > a + 1).mean()), 2), "better_than_previous": round(float((c > p + 1).mean()), 2), "score_range": [round(float(v)) for v in np.quantile(c, [.05, .95])], "depends_on": []}
    note = []; grid = np.exp(np.linspace(-1, 1, 41))
    for i, v in f.items():                                             # one lamp at a time: from which output on does the step stop paying off?
        q = {j: (grid ** math.log(v) if j == i else np.ones(41)) for j in f}; bad = b.under(q) - prev.under(q) < 1
        if bad.any() and not bad.all() and ent[i].get("owned", True) is not False:
            low = bad[:20].any(); e = ent[i]; k = q[i][np.nonzero(bad)[0].max() if low else np.nonzero(bad)[0].min()]; out["depends_on"].append(i); known = "sigma_lumens" in e
            what = f"{'gives less' if low else 'gives more'} than about {words.num(k * e['lumens'])} lumens" if e["kind"] not in ("window", "screen") else ("is darker" if low else "is brighter") + f" than about {words.num(100 * k)}% of what I assumed"
            note.append(f"This step pays off unless {words.the(e)} {what} ({'measured' if known else 'I assumed'} {words.num(e['lumens'])}{'' if known else ', nobody measured it'}).")
    sure = out["better_than_now"]
    out["note"] = " ".join((["Safe: it beats the light you have now whatever your lamps really give out."] if sure > .97 else [f"It beats the light you have now in {round(100 * sure)} of 100 cases, given how little is known about your lamps."]) + note[:2])
    return out


# ------------------------------------------------------------------------------------------------ the answer

def report(b, now=None, prev=None):
    s, m = b.terms(); d = {"score": round(b.total), "lux": round(m["lux"]), "iso": max(50, round(m["iso"])), "terms": {k: round(v, 2) for k, v in s.items()}, "facts": {k: round(m[k], 3) for k in ("az", "el", "ratio_ev", "eye", "eye_dark", "bg_ev", "clip", "delta", "dmired", "face_nits", "back_nits")}}
    if now is None:
        return {**d, "why": words.faults(b.s, b.m, 0, b.S, b.w, b.entries) + words.strengths(b.s, b.m), "preset": b.preset()}
    why, price = words.gains(prev.terms(), b.terms()); why += [price] if price else []
    return {**d, "why": why, "what_to_do": recipe(now, b), "watch_out": reflections(b), "sure": certainty(now, prev, b), "preset": b.preset(why=why), "new_lights": b.new_lights(),
            **({"view": b.view, "changes_shot": bool(b.seat["along"])} if b.seat else {})}


TITLES = {1: "With what is already there", 2: "Move a lamp you own", 3: "Free tricks", 4: "One purchase"}


def advise(lab, view, when=None, style="natural", buy=True):
    q = Search(lab, view, when, style); now = q.now; best = now; ladder, skipped = [], []

    def offer(step, title, cands):
        nonlocal best
        cands = [c for c in cands if c]
        if not cands:
            return None
        b = cands[pick([c.total for c in cands], [c.effort for c in cands])]; gain = b.total - best.total
        if gain < GAIN:
            skipped.append({"step": step, "title": title, "score": round(b.total), "gain": round(gain, 1)}); return b
        ladder.append({"step": step, "title": title, "gain": round(gain), "compared_with": ladder[-1]["title"] if ladder else "now", **report(b, now, best)}); best = b; return b

    a = offer(1, "Switches only", [q.switches()]); views = [now]
    if best.total < 97:
        t = offer(1, "Turn or move the chair", [q.seats()])
        if t is best and t.seat:                                       # later steps may build on the new seat, at the price of moving
            t.seat["effort"] = t.effort - q.flips(t.w[None], now.w)[0]; views.append(t)
    if best.total < 97:
        offer(2, TITLES[2], [s for v in views for s in q.move(v)])
    if best.total < 97:
        base = best; offer(3, TITLES[3], [*q.bounce(now), q.sheet(base), q.diffuser(base), q.curtain(now if base is now or not base.seat else views[-1])])
    if buy and best.total < 97:
        offer(4, TITLES[4], [q.buy(v) for v in views])
    first = {"score": round(now.total)}
    if not ladder:
        verdict = f"The light is good as it is ({first['score']} of 100). Change nothing." if now.total >= 80 else f"The light scores {first['score']} of 100 and nothing I can try here gains more than {round(GAIN)} points."
    else:
        good = next((r for r in ladder if r["score"] >= 85), ladder[-1]); verdict = f"Now {first['score']} of 100. " + (f"\"{good['title']}\" already gives {good['score']}: you can stop there." if good is not ladder[-1] else f"The best step is \"{good['title']}\": {good['score']}.")
        if buy and ladder[-1]["step"] < 4:
            verdict += " You do not need to buy a light."
    return {"when": q.when, "now": {**report(now), "fix": fixes(q), "watch_out": reflections(now)}, "ladder": ladder, "skipped": skipped, "verdict": verdict}


def fixes(q, top=2):
    """The single switches that help most, each with its gain: 'Turn the desk lamp off. (62 → 74)'"""
    n, out = q.now, []; rows = []
    for i, (e, w) in enumerate(zip(n.entries, n.w)):
        for v in {0., 1.} - {w} if e["kind"] != "window" and e.get("owned", True) else ():
            W = n.w.copy(); W[i] = v; rows.append((score(W, n.S, q.style)[0][0], W))
    for t, W in sorted(rows, key=lambda r: -r[0])[:top]:
        if t >= n.total + GAIN:
            b = Setup(q.lab, n.view, n.entries, W, style=q.style); why = words.gains(n.terms(), b.terms(), 1)[0]; out.append(" ".join(recipe(n, b) + why + [f"Score {round(n.total)} → {round(t)}."]))
    return out
