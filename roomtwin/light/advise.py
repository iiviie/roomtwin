"""The lighting advisor: what is the light like now, and what is the smallest change that makes it good?

The ladder: 1 what is already there (switches, a white page on the screen, one curtain of several, turning or moving the chair), 2 moving lamps you own,
3 free tricks (bounce off a wall, a white sheet, no daylight at all), 4 one purchase. A step is only shown when it gains at least
GAIN points over the step before; within a step the least effort within GAIN points of the best wins. docs/light.md explains it.
A picture without a face (desk tutorial, b-roll) is judged by the thing it shows: things.py. The chair stays where it is then.
"""
import itertools, math
import numpy as np
from .. import spec
from . import things, words
from .engine import rect, lux_on, UP
from .lamps import FOOT, MOVABLE, body, centre, direction, lamp_head, spread, tabletop, tilt_of, turns
from .score import Camera, catchlight, glasses_glare, join, look_at, mirrored, score, stack

GAIN = 3.
DIM = 1 / 3                                                                                  # a screen turned down
GOOD, POOR = 85, 50                                                                         # from GOOD on nobody needs to do more; a step that ends below POOR is not worth showing when another one is GOOD or twice as good
SHELVES = ("desk", "table", "cabinet", "shelf", "stool", "box", "rounded_box")          # a desk lamp can stand on these
SOFT = {"id": "soft_light", "name": "Soft light", "kind": "panel", "round": True, "size": [.6, .6], "lumens": round(math.pi * 900), "cct": 5600, "cct_range": [2700, 6500],
        "movable": True, "owned": False, "on": False, "stand": True, "height_range": [.8, 2.], "unsure": 1.15}                     # 900 lux at 1 m with its cloth on
SOFT_SPEC = ("one soft light, round or square, about 60 cm wide, at least 900 lux at 1 m with its white cloth on, dimmable to 10%, colour adjustable from about 2700 to 6500 K, "
             "colour quality CRI 95 or more, sold as flicker-free, on a stand that reaches 2 m")
wrap = lambda a: (a + 180) % 360 - 180
r2 = lambda p: [round(float(v), 2) for v in p]


class Setup:
    """One complete answer: who sits where, the camera, every lamp with its weight, and the moves that led there."""

    def __init__(self, lab, view, entries, w, effort=0., seat=None, notes=(), style="natural"):
        self.lab, self.view, self.entries, self.w, self.effort, self.seat, self.notes, self.style = lab, view, entries, np.array(w, float), effort, seat, list(notes), style
        self.head, self.cam = lab.target(view); self.face = not isinstance(self.head, things.Thing)
        self.S = stack(lab.lamps(entries), self.head, self.cam, skin=skin_of(view)); tot, self.s, self.m = score(self.w, self.S, style); self.total = float(tot[0])

    @property
    def aside(self):
        """Lamps that are off and have to leave the new picture: {id: floor point, or None = no free place}"""
        return (self.seat or {}).get("aside", {})

    def terms(self):
        return {k: float(v[0]) for k, v in self.s.items()}, {k: float(v[0]) for k, v in self.m.items()}

    def under(self, F, W=None):
        """Scores of this set-up (or of other mixes W of its lamps: one row each) when the lamps really give F times what the file says. F: {id: factors (N,)}"""
        if not F:
            return np.full((1 if W is None else len(W), 1), self.total)[0 if W is None else slice(None)]
        f = np.stack([F.get(e.get("fed_by", e["id"]), np.ones(len(next(iter(F.values()))))) for e in self.entries], 1); Q = np.atleast_2d(self.w if W is None else W)
        t = score((Q[:, None] * f[None]).reshape(-1, len(self.entries)), self.S, self.style)[0].reshape(len(Q), -1); return t[0] if W is None else t

    # words and reasons, for a face or for a thing
    def faults(self):
        return words.faults(self.s, self.m, 0, self.S, self.w, self.entries) if self.face else things.faults(self.s, self.m, self.S, self.w, self.entries)

    def strengths(self):
        return words.strengths(self.s, self.m) if self.face else things.strengths(self.s, self.m, self.S)

    def gains(self, prev):
        return words.gains(prev.terms(), self.terms()) if self.face else things.gains(prev.terms(), self.terms(), self.S)

    def preset(self, name="", why=()):
        """The set-up as an entry of room.json "light_presets": one click in Blender and in the viewer (spec.with_preset says what the fields mean).
        wb = the white balance that makes the face (or thing) neutral; exposure = Blender's View exposure (5 - EV100, see roomtwin/blend/units.py) for a
        phone that exposes for it; it stops at about ISO 12000."""
        L, m = {}, self.terms()[1]
        for e, w in zip(self.entries, self.w):
            if w <= 0 and (e["id"] in L or e["kind"] in ("screen", "window")) and not (e["kind"] == "screen" and e["now"] > 0):
                continue
            q = {"on": bool(w > 0)}
            if w <= 0 and e["id"] in self.aside:
                q.update({"pos": self.aside[e["id"]]} if self.aside[e["id"]] else {"hide": True})
            elif w <= 0 and e.get("hidden"):
                q["hide"] = True
            if w > 0:
                q.update(lumens=float("%.3g" % (w * e["lumens"])), cct=round(e.get("cct", 5000)))
                if e["kind"] == "screen":
                    q["nits"] = round(w * e["white_nits"])
                if e.get("covered"):
                    q["covered"] = e["covered"]
                if e.get("placed"):
                    q.update({k: e[k] for k in ("pos", "yaw_deg", "tilt_deg", "size") if k in e})
            L[e["id"]] = q
        return {**({"name": name} if name else {}), "lights": L, **({"add": self.new_lights()} if self.new_lights() else {}), "wb": int(round(1e6 / m["face_mired"], -2)) if m["face_mired"] > 50 else 5000, "exposure": round(5 - math.log2(max(m["lux"], 2.7) / 2.5), 2), "score": round(self.total),
                "why": list(why), "by": "light"}

    def new_lights(self):
        """Lamps of this set-up that room.json does not have (white sheet, purchase, light of a window nobody described). They live in this preset
        only ("add"), never in J["lights"]: there they would stand in every other shot."""
        return [{k: v for k, v in e.items() if k not in ("placed", "fed_by", "unsure", "lamp", "label", "in_ring", "hidden")} | {"on": False, "owned": e["kind"] == "window"} for e, w in zip(self.entries, self.w) if w > 0 and e["id"] not in self.lab.known]


def skin_of(view):
    return (view.get("subject") or {}).get("skin", .25)


def full_view(J, view):
    """View with a look_at point, and with a subject when there is one (a shot without a person has none, or says "hero")."""
    s = view["subject"] if "subject" in view else None if view.get("hero") else J.get("subject"); return {**view, "subject": s, "look_at": [float(v) for v in look_at(view)]}


def pick(tot, eff):
    """Index of the least effort whose score is within GAIN points of the best."""
    tot, eff = np.asarray(tot), np.asarray(eff); ok = np.nonzero(tot >= tot.max() - GAIN)[0]; return int(ok[np.lexsort((-tot[ok], np.round(eff[ok], 2)))[0]])


def corners(B):
    """The corners of boxes (spec.boxes rows) and the middles of their edges."""
    k = np.array(list(itertools.product((-1, 0, 1), repeat=3)))[None] * B[:, None, 3:6]; c, s = B[:, 6:7], B[:, 7:8]; return (np.stack([c * k[..., 0] + s * k[..., 2], k[..., 1], -s * k[..., 0] + c * k[..., 2]], -1) + B[:, None, :3]).reshape(-1, 3)


def shown(room, cam, P, margin=1.03):
    """Is any of the points P in the picture (made a bit larger) and not hidden behind furniture?"""
    P = P[cam.sees(P, margin)]; return len(P) > 0 and not room.blocked(cam.pos, P).all()


class Search:
    def __init__(self, lab, view, when=None, style="natural"):
        self.lab, self.room, self.style = lab, lab.room, style; self.view = full_view(lab.J, view); P, self.when = lab.current(view, when)
        E, w = lab.applied(P, everything=True); self._name_windows(E); self.now = Setup(lab, self.view, E, w, style=style); self.face = self.now.face
        s = (self.view["subject"] or {}).get("pos", [99, 0, 99]); kinds = {o["id"]: o["kind"] for o in lab.J.get("objects", [])}
        near = {i for o in lab.J.get("objects", []) if spec.is_seat(o) for i in spec.riders(lab.J, o["id"]) if math.hypot(o["pos"][0] - s[0], o["pos"][2] - s[2]) < .6}
        B, own = spec.boxes(lab.J); keep = [i for i, o in enumerate(own) if o in kinds and o not in near and B[i, 1] + B[i, 4] > .05]
        self.solid, self.solid_kind, self.solid_id = B[keep], [kinds[own[i]] for i in keep], [own[i] for i in keep]        # furniture a person or a stand would bump into (not the person's own chair, not rugs)

    def _name_windows(self, E):
        """One window is "the window". Several need names: their own if they differ, else where they are."""
        W = [e for e in E if e["kind"] == "window"]; n = [(e.get("name") or "").lower().replace(" light", "").replace("light from the ", "").strip() for e in W]; own = len(set(n)) == len(n) and not {"", "window"} & set(n)
        at = self.lab.target(self.view)[0]
        for e, name in zip(W, n) if len(W) > 1 else ():
            q = at.M @ (np.array(e["pos"]) - at.pos); az = math.degrees(math.atan2(q[0], q[2])); there = things.beyond(az) if isinstance(at, things.Thing) else "in front of you" if abs(az) < 40 else f"on your {words.side(az)}" if abs(az) < 125 else "behind you"
            e["label"] = f"{name} ({there})" if own else f"window {there}"

    # ---- where things can be

    def standing_room(self, p, pad, top=9., low=0.):
        """bool per floor point p (n, 2): free of walls and of furniture between heights low and top (arrays are fine)?"""
        p = np.atleast_2d(p); ok = spec.inside(self.lab.J, p[:, 0], p[:, 1], pad); b = self.solid; x, z = p[:, :1] - b[:, 0], p[:, 1:] - b[:, 2]
        hit = (np.abs(b[:, 6] * x - b[:, 7] * z) < b[:, 3] + pad) & (np.abs(b[:, 7] * x + b[:, 6] * z) < b[:, 5] + pad) & (b[:, 1] - b[:, 4] < np.reshape(top, (-1, 1))) & (b[:, 1] + b[:, 4] > low)
        return ok & ~hit.any(1)

    def off_legs(self, p, s):
        """bool per floor point p: do the feet of a stand there keep clear of the legs and feet of subject s?"""
        if not s:
            return np.ones(len(p), bool)
        x, z = spec.yaw_xz(-s.get("yaw_deg", 0.), p[:, 0] - s["pos"][0], p[:, 1] - s["pos"][2]); lo, hi = (-.2, .3) if s.get("pose") == "standing" else (-.25, .65)
        return np.hypot(np.maximum(np.abs(x) - .25, 0), np.maximum(np.maximum(lo - z, z - hi), 0)) > FOOT - .01

    def free(self, q, pad):
        """bool per point q (n, 3): in the room and not in furniture?"""
        q = np.atleast_2d(q); b = self.solid; x, y, z = (q[:, None] - b[None, :, :3]).transpose(2, 0, 1)
        hit = (np.abs(b[:, 6] * x - b[:, 7] * z) < b[:, 3] + pad) & (np.abs(y) < b[:, 4] + pad) & (np.abs(b[:, 7] * x + b[:, 6] * z) < b[:, 5] + pad)
        return spec.inside(self.lab.J, q[:, 0], q[:, 2], pad) & (q[:, 1] > pad) & (q[:, 1] < self.room.H - pad) & ~hit.any(1)

    def put_aside(self, o, cam, head, who=None):
        """Nearest floor point where a lamp on a stand is out of the picture and out of the way, or None."""
        P = np.array(self.lab.J["room"]["polygon_xz"]); x, z = (np.arange(P[:, i].min() + .2, P[:, i].max(), .2) for i in (0, 1)); q = np.stack(np.meshgrid(x, z), -1).reshape(-1, 2); at = np.array(o["pos"])[[0, 2]]
        q = q[self.standing_room(q, .2) & self.off_legs(q, who) & (np.linalg.norm(q - head[[0, 2]], axis=1) > .7) & (np.linalg.norm(q - cam.pos[[0, 2]], axis=1) > .45)]
        return next((r2([a, o["pos"][1], b]) for a, b in q[np.argsort(np.linalg.norm(q - at, axis=1))] if not shown(self.room, cam, body({**o, "pos": [a, o["pos"][1], b]}), 1.2)), None)

    def stands(self, at, o, every=1):
        """Places for a lamp on a floor stand around the face or the thing: free floor under it, clear of the legs, nothing in the way, neither lamp nor pole in the picture."""
        h, cam, s = at.head, at.cam, o["size"]; D, A, E = np.meshgrid((.7, .9, 1.2, 1.5, 2., 2.6), range(-90, 91, 10), (0, 12, 25, 38, 50) if self.face else (0, 15, 30, 45, 60), indexing="ij"); a, e = np.radians(A.ravel()), np.radians(E.ravel())
        q = h.pos + D.ravel()[:, None] * (np.stack([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)], 1) @ h.M); gap = cam.pos - h.pos; lo, hi = heights(o)
        q[(q[:, 1] > hi) & (q[:, 1] < hi + .6), 1] = hi                                          # somebody who stands: as high as the stand goes
        inside_ring = o["kind"] == "ring" and .6 < np.linalg.norm(gap) < 2.
        if inside_ring:
            q = np.vstack([q, cam.pos])                                              # the phone in the middle of the ring
        ok = self.free(q, .12) & (q[:, 1] <= hi + .01) & (q[:, 1] >= lo - .01) & self.standing_room(q[:, [0, 2]], .15, q[:, 1]) & self.off_legs(q[:, [0, 2]], at.view["subject"]) & (np.hypot(*(q - h.pos)[:, [0, 2]].T) > (.5 if self.face else .3))
        ok &= (np.hypot(*(q - cam.pos)[:, [0, 2]].T) > .3 + s[0] / 2) | (np.arange(len(q)) == len(D.ravel()))           # not where the phone stands
        if every > 1: ok &= (np.arange(len(q)) % every == 0) | (np.arange(len(q)) == len(D.ravel()))          # a first look: every n-th place
        ok[ok] = ~self.room.blocked(h.pos, q[ok])[0]; out = []
        for p in q[ok]:
            d = h.pos - p; yaw, tilt = round(math.degrees(math.atan2(d[0], d[2]))), round(-math.degrees(math.asin(d[1] / np.linalg.norm(d))))
            e = {**o, "yaw_deg": yaw, "tilt_deg": tilt, "placed": "stand", "in_ring": bool(np.allclose(p, cam.pos))}
            e.update({"pos": r2([p[0], 0, p[2]]), "size": [s[0], round(float(p[1]), 2), s[2] if len(s) > 2 else s[0]]} if o["kind"] == "ring" else {"pos": r2(p)})
            if e["in_ring"] and o.get("phone") is False or not e["in_ring"] and len(B := spec.boxes({"lights": [e]})[0]) and (cam.sees(corners(B), 1.08)).any(): continue
            if not shown(self.room, cam, body(e), 1.08):                              # a stand is never put down to the centimetre
                out.append(e)
        return out

    def perches(self, at, o):
        """Places for a lamp without a floor stand (desk lamp, small ring light) on desks, tables and low shelves within reach, its light turned to the face or the thing."""
        h, out = at.head, []; ring_ = o["kind"] != "lamp"; H = o["size"][1] if o["kind"] != "panel" else max(.15, float(o["pos"][1]) - self._under(o)); wide = o["size"][0] / 2 if ring_ else 0.
        for b, k, i in zip(self.solid, self.solid_kind, self.solid_id):
            top = b[1] + b[4]
            if k not in SHELVES or not .35 < top < 1.6 or min(b[3], b[5]) < .1:
                continue
            for x, z in itertools.product(*[np.linspace(-e + .1, e - .1, max(1, int((2 * e - .2) / .2) + 1)) if e > .12 else [0.] for e in (b[3], b[5])]):
                dx, dz = b[6] * x + b[7] * z, -b[7] * x + b[6] * z; p = np.array([b[0] + dx, top, b[2] + dz]); g = h.pos - p; yaw = math.degrees(math.atan2(g[0], g[2])); side = np.array([*spec.yaw_xz(yaw, wide, 0)]); side = np.array([side[0], 0, side[1]])
                if not (.45 if self.face else .25) < math.hypot(g[0], g[2]) < 1.6 or not self.free(np.vstack([p + [[0, .08, 0], [0, H * .6, 0], [0, H - .05, 0]], p + [0, H, 0] + side, p + [0, H, 0] - side]), .04).all():
                    continue
                e = {**o, "pos": r2(p if o["kind"] != "panel" else p + [0, H, 0]), "yaw_deg": round(yaw), "placed": "perch", "upon": i, **({"base_y": float(top)} if o["kind"] == "panel" else {})}; c = centre(e); g = h.pos - c
                if turns(o):
                    e["tilt_deg"] = round(-math.degrees(math.asin(g[1] / np.linalg.norm(g))))
                if not shown(self.room, at.cam, body(e) if ring_ else np.array([c, p + [0, .05, 0], p + [0, H * .6, 0], p + [0, H - .03, 0]])) and not self.room.blocked(h.pos, c).any():
                    out.append(e)
        return out

    def _under(self, o):
        """Height of the surface a tabletop panel stands on."""
        q = next((q for q in self.lab.J.get("objects", []) if q["id"] == spec.support(o)), None); return q["pos"][1] + spec.size_of(q)[1] if q else o["pos"][1] - .3

    # ---- mixes of what is there

    def levels(self, at, freeze=(), extra=None):
        """All sensible switch positions: (N, lamps). Lamps that hardly reach the face and are not in the picture stay as they are."""
        big = at.S["main"] * np.where(np.array([e["kind"] for e in at.entries]) == "window", at.w, 1); strong = (big > .03 * big.sum()) | (at.S["inframe"] > 0); L = []
        for i, (e, w) in enumerate(zip(at.entries, at.w)):
            if extra and i in extra:
                L.append(extra[i])
            elif e["kind"] == "window" or i in freeze or e["id"] in freeze or not strong[i] or e.get("owned") is False or e.get("hidden"):
                L.append((w,))                                                      # the sun has no switch
            else:
                L.append(sorted({0., w, 1.} | ({self.now.w[i] * DIM} if e["kind"] == "screen" and w > 0 else set())))        # a screen in the picture need not go black, only darker
        while np.prod([len(v) for v in L]) > (1500 if self.face else 400):                                  # too many: the weakest lamp stays as it is
            k = min((i for i in range(len(L)) if len(L[i]) > 1), key=lambda i: big[i]); L[k] = (at.w[k],)
        W = np.array(list(itertools.product(*L)), float); return W[(W > 0).any(1)] if (W > 0).any() else W

    def flips(self, W, w0):
        """Effort of going from w0 to each mix. A black screen in the picture is a bit of a loss, so it counts more than a darker one."""
        scr = np.array([e["kind"] == "screen" for e in self.now.entries] + [False] * W.shape[1])[:W.shape[1]]; return .3 * (np.abs(W - w0) > .02).sum(1) + .1 * (scr & (W == 0) & (w0 > 0)).sum(1)

    def switches(self):
        """Step 1a: only switches and the screen."""
        n = self.now; W = self.levels(n); tot, eff = score(W, n.S, self.style)[0], self.flips(W, n.w); j = pick(tot, eff)
        return Setup(self.lab, n.view, n.entries, W[j], eff[j], style=self.style)

    def seats(self):
        """Step 1: turn or move the chair. -> (best with the phone left where it is, best with the phone taken along: another background)"""
        if not self.face:
            return None, None
        n, v = self.now, self.view; s, yaw = v["subject"], v["subject"].get("yaw_deg", 0.); P, C, T = np.array(s["pos"], float), np.array(v["pos"], float), np.array(v["look_at"], float); f, l = n.head.f, n.head.M[0]
        off = wrap(math.degrees(math.atan2(*(C - n.head.pos)[[0, 2]])) - yaw); W = self.levels(n); fl = self.flips(W, n.w); best = []; lamps = self.lab.lamps(n.entries)
        most = max(12, min(abs(off), 45), 45 if v.get("shot") == "WS" else 0)                          # who talks to the phone faces it, or looks a little past it; in a wide shot they may be busy
        cands = [(0, 0, t, False) for t in {-45, -30, -15, 15, 30, 45, 5 * round(off / 5)} - {0} if abs(off - t) <= most]   # turn the chair, leave the phone
        cands += [(x, y, t, True) for x, y in ((0, 0), (.3, 0), (-.3, 0), (0, .3), (0, -.3), (.6, 0), (-.6, 0), (0, .6), (0, -.6)) for t in range(-180, 180, 20) if x or y or t]
        stand = [(i, e, shown(self.room, n.cam, body(e))) for i, e in enumerate(n.entries) if e["kind"] in ("ring", "panel") and not e.get("hidden")]
        for fwd, left, turn, along in cands:
            shift = fwd * f + left * l; y2 = yaw + turn; p = P + shift; spin = lambda q: np.array([*spec.yaw_xz(turn, q[0], q[2])]) if along else q[[0, 2]]
            c, t = (np.array([p[0] + spin(q - P)[0], q[1], p[2] + spin(q - P)[1]]) if along else q for q in (C, T)); knees = p + .35 * direction(y2, 0)
            if not self.standing_room(p[[0, 2]], .2, 1.2, .3)[0] or not self.standing_room(knees[[0, 2]], .05, .5, .1)[0] or not self.free(c, .08)[0]:
                continue
            sub = {**s, "pos": r2(p), "yaw_deg": round(y2 % 360, 1)}; view = {**v, "subject": sub, "pos": r2(c), "look_at": r2(t)}; h = self.lab.head(sub); cam = Camera.from_view(view, self.lab.J.get("phone"))
            if self.room.blocked(c, h.pos)[0, 0] or self.room.in_box(h.pos[None], .12)[0]:
                continue
            seen = [(i, e) for i, e, before in stand if (along or not before) and shown(self.room, cam, body(e))]         # no lit lamp in a new picture; one that is off can be put aside
            tot = np.where((W[:, [i for i, _ in seen]] > 0).any(1), 0, score(W, stack(lamps, h, cam, skin=skin_of(view)), self.style)[0]); eff = fl + .3 * len(seen) + .8 * abs(fwd) + .8 * abs(left) + abs(turn) / 90 + (.5 if along else .2); j = pick(tot, eff)
            best.append((tot[j], eff[j], W[j], view, dict(fwd=fwd, left=left, turn=turn, along=along, seen=[e for _, e in seen if e in self.movable()])))
        out = []
        for along in (False, True):
            b = [q for q in best if q[4]["along"] == along]
            if b:
                _, eff, w, view, seat = b[pick([q[0] for q in b], [q[1] for q in b])]; seat["effort"] = eff - self.flips(w[None], n.w)[0]; cam = Camera.from_view(view, self.lab.J.get("phone"))
                seat["aside"] = {e["id"]: self.put_aside(e, cam, self.lab.head(view["subject"]).pos, view["subject"]) for e in seat.pop("seen")}; out.append(Setup(self.lab, view, n.entries, w, eff, seat, style=self.style))
            else:
                out.append(None)
        return out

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
            for K in [k for k in (5600, 4300, 3200) if e["cct_range"][0] <= k <= e["cct_range"][1]] if e.get("cct_range") else [None]:
                if K:
                    S = {**S, "mired": np.r_[at.S["mired"], 1e6 / K]}
                tot = score(G, S, self.style)[0]; ee = eff + effort(e)
                for j in np.argsort(-tot)[:6]:
                    rows.append((tot[j], ee[j], c, G[j], K))
        k = pick([r[0] for r in rows], [r[1] for r in rows]); _, ef, c, w, K = rows[k]; e = cands[c] if not K else {**cands[c], "cct": K}
        return Setup(self.lab, at.view, at.entries + [e], w, ef, at.seat, at.notes, self.style)

    def movable(self):
        return [e for e in self.now.entries if e.get("owned", True) and e["kind"] in MOVABLE and e.get("movable", True)]                       # fairy lights hang where they hang

    def reach(self, at, extra=0.):
        d = lambda e: np.linalg.norm(centre(e) - at.head.pos)
        return lambda e: extra + .5 + .2 * d(e) + .005 * abs(e.get("tilt_deg", 0) - 25) - (.1 if e.get("in_ring") else 0)

    def move(self, at):
        """Step 2: every lamp they own that can be moved, one at a time."""
        out = [self.add(at, self.perches(at, o) if o["kind"] == "lamp" or tabletop(self.lab.by_id.get(o["id"], o)) else self.stands(at, o), (1.,) if o["kind"] == "lamp" else (.25, .5, 1.), self.reach(at)) for o in self.movable()]; return [s for s in out if s]

    def buy(self, at):
        return self.add(at, self.stands(at, SOFT), (.1, .2, .35, .5, 1.), self.reach(at, 2.))

    # ---- free tricks

    def bounce(self, at):
        """Turn a lamp to a wall or the ceiling where it stands: the lit patch becomes a big soft lamp."""
        out = []
        for o in filter(turns, self.movable()):
            here = next((e for e, w in zip(at.entries[::-1], at.w[::-1]) if e["id"] == o["id"]), o); c = []
            for y, t in itertools.product(range(-180, 180, 30), (-60, -30, 0) if o["kind"] == "lamp" else (-30, 0)):
                e = {**here, "yaw_deg": round(wrap(here.get("yaw_deg", 0) + y)), "tilt_deg": t, "placed": "bounce"}; p = centre(e); g = at.head.pos - p
                if direction(e["yaw_deg"], t) @ g / np.linalg.norm(g) < .25 and self.free(p, .04)[0]:
                    c.append(e)
            out.append(self.add(at, c, (1.,), lambda e: .4))
        return [s for s in out if s]

    def sheet(self, at):
        """A white bed sheet on the dark side of the face, just outside the picture. It sends back 70% of what falls on it."""
        if not self.face:
            return None                                                              # fill for a face; a desk is lit from above anyway
        dark = -float(at.m["bright_side"][0]) or 1.; c, L = [], self.lab.lamps(at.entries); on = [(l, w) for l, w in zip(L, at.w) if w > 0]; mir = np.array([1e6 / l.cct for l, _ in on])
        for az, d in itertools.product((40, 60, 80, 100), (.6, .8, 1., 1.3, 1.6)):
            a = math.radians(dark * az); p = at.head.pos + d * (np.array([math.sin(a), -.1, math.cos(a)]) @ at.head.M); n = at.head.pos - p; n[1] = 0; n /= np.linalg.norm(n); P = rect(p, n, 1.2, 1.2, 4)
            if shown(self.room, at.cam, rect(p, n, 1.5, 1.5, 5)) or not self.free(P, .02).all():
                continue
            E = np.array([w * lux_on(l, P, n, self.room, True).mean() for l, w in on])
            if E.sum() > 5:
                c.append({"id": "white_sheet", "name": "White sheet", "kind": "panel", "pos": r2(p), "yaw_deg": round(math.degrees(math.atan2(n[0], n[2]))), "tilt_deg": 0, "size": [1.2, 1.2], "lumens": round(.7 * E.sum() * 1.44, 1),
                          "cct": round(1e6 / (E @ mir / E.sum())), "movable": True, "stand": False, "placed": "sheet", "fed_by": on[int(np.argmax(E))][0].id})
        return self.add(at, c, (1.,), lambda e: .5, fixed=True)

    def diffuser(self, at):
        """The same sheet hung 40 cm in front of the strongest movable lamp: about 30% of its light gets through, from a 90 cm wide surface."""
        k = [i for i, (e, w) in enumerate(zip(at.entries, at.w)) if w > 0 and e["kind"] in ("ring", "panel", "lamp") and at.S["direct"][i] * w > .4 * (at.S["direct"] @ at.w)]
        if not k:
            return None
        k = k[0]; e = at.entries[k]; ax = direction(e.get("yaw_deg", 0), tilt_of(e)); p = centre(e) + .4 * ax; P = rect(p, ax, .9, .9, 4)
        if shown(self.room, at.cam, rect(p, ax, 1.125, 1.125, 5)) or not self.free(P, .02).all() or np.linalg.norm(p - at.head.pos) < .4:
            return None
        c = {"id": "white_sheet", "name": "White sheet", "kind": "panel", "pos": r2(p), "yaw_deg": e.get("yaw_deg", 0), "tilt_deg": tilt_of(e), "size": [.9, .9], "lumens": round(.3 * e["lumens"], 1), "cct": e.get("cct", 5000), "movable": True, "stand": False, "placed": "diffuser", "fed_by": e["id"], "lamp": e}
        w = at.w.copy(); w[k] = 0; b = Setup(self.lab, at.view, at.entries, w, at.effort, at.seat, at.notes, self.style); s = self.add(b, [c], (1.,), lambda e: .6, fixed=True); return s

    def curtain(self, at, keep_one=False):
        """By day: any window's curtain closed, or a thin sheet over the glass where there is no curtain. keep_one: only what a hand does in passing: a real
        curtain, and at least one other window stays open."""
        win = [i for i, e in enumerate(at.entries) if e["kind"] == "window" and at.w[i] > 0]; best = []; has = {}
        for i in win:
            p = at.entries[i]["pos"]; reach = 1. + at.entries[i]["size"][0] / 2; cur = [o for o in self.lab.J.get("objects", []) if o["kind"] == "curtain" and math.hypot(o["pos"][0] - p[0], o["pos"][2] - p[2]) < reach]
            has[i] = bool(cur) and cur[0].get("mat", {}).get("kind") != "sheer"
        for n in range(1, len(win) + (0 if keep_one else 1)):
            for some in itertools.combinations(win, n) if len(win) < 4 or n in (1, len(win)) else ():
                if keep_one and not all(has[i] for i in some):
                    continue
                k = {i: .05 if has[i] else .4 for i in some}; W = self.levels(at, extra={i: (at.w[i] * k[i],) for i in some}); W = np.unique(W, axis=0)
                tot, eff = score(W, at.S, self.style)[0], self.flips(np.where(np.isin(np.arange(W.shape[1]), some), self.now.w[:len(at.w)], W), self.now.w[:len(at.w)]) + (at.seat["effort"] if at.seat else 0) + sum(.3 if has[i] else .6 for i in some); j = pick(tot, eff); best.append((tot[j], eff[j], W[j], k))
        if not best:
            return None
        _, eff, w, k = best[pick([b[0] for b in best], [b[1] for b in best])]; the = lambda t: words.both([words.the(at.entries[i]) for i in k if has[i] == t]); every = len(k) == len(win) > 1; do = []
        if the(True):
            do.append(("close the curtain" + ("s" if every and all(has.values()) else f" of {the(True)}" if len(win) > 1 else ""), f"Close the curtain{'s' if the(True).count(' and ') else ''}" + (f" of {the(True)}." if len(win) > 1 else ".") + ("" if every or len(win) == 1 else " Leave the other window open.")))
        if the(False):
            do.append((f"hang a thin white sheet over {the(False)}", f"Hang a thin white sheet over {the(False)}. It lets about 40% of the light through and makes it softer."))
        return Setup(self.lab, at.view, [{**e, "covered": "curtain" if has[i] else "sheet"} if i in k else e for i, e in enumerate(at.entries)], w, eff, at.seat, do, self.style)

    # ---- the same result on lamps nobody measured

    def firm(self, b, n=120):
        """Nobody knows what the lamps really give. Among the mixes of set-up b that score within GAIN of it, take the one that holds best when they give more or less."""
        n0 = len(self.now.entries); moved = {e["id"] for e in b.entries[n0:]} | set(b.aside)
        if any(e["placed"] in ("sheet", "diffuser") for e in b.entries[n0:]):
            return b                                                                 # what the sheet sends back depends on the other lamps
        F = draws([b], n); t = b.under(F) if F else None
        if t is None or (t >= GOOD).mean() >= .9:
            return b
        seen = {i for i, e in enumerate(b.entries) if b.w[i] == 0 and e["kind"] in ("ring", "panel") and shown(self.room, b.cam, body(e))}                      # not a lamp that stands in the picture
        W = self.levels(b, freeze={i for i, e in enumerate(b.entries) if i >= n0 or e["id"] in moved} | seen); W = W[score(W, b.S, self.style)[0] >= b.total - GAIN]
        if len(W) < 2:
            return b
        eff = self.flips(W[:, :n0], self.now.w); k = np.argsort(eff)[:24]; W, eff = np.vstack([b.w, W[k]]), np.r_[self.flips(b.w[None, :n0], self.now.w), eff[k]]
        q = np.quantile(b.under(F, W), .1, axis=1); k = int(np.argmax(q - 25 * eff)); return Setup(self.lab, b.view, b.entries, W[k], b.effort, b.seat, b.notes, self.style) if q[k] > q[0] + 5 else b


# ------------------------------------------------------------------------------------------------ what to do, in words

def recipe(now, b):
    """Every action that leads from the light now to set-up b, in the order a person would do them: [(in a few words, the whole instruction)]."""
    J, out, h = now.lab.J, [], b.head; spot = lambda p: h.M @ (np.asarray(p) - h.pos); you = "your face" if b.face else h.name; to_you = "to your face" if b.face else f"to {h.name}"; own = {o["id"]: words.the(o) for o in J.get("objects", [])}

    def at(p):
        """(degrees to the side, metres, both in words) of a point, as seen by the person, or as seen in the picture when there is only a thing"""
        q = spot(p); az = math.degrees(math.atan2(q[0], q[2])); return az, float(np.linalg.norm(q)), words.aside(az) if b.face else things.place(az, h.down)
    if b.seat and (b.seat["fwd"] or b.seat["left"] or b.seat["turn"]):
        q = b.seat; move = [f"{round(abs(v) * 100)} cm {w}" for v, w in ((q["fwd"], "forward" if q["fwd"] > 0 else "back"), (q["left"], "to your left" if q["left"] > 0 else "to your right")) if v]
        up = b.view["subject"].get("pose") == "standing"; go, turn = ("step " if up else "move your chair "), "turn " if up else "turn it " if move else "turn your chair "
        do = " and ".join([go + " and ".join(move)] * bool(move) + [turn + f"{abs(q['turn'])} degrees to your {words.side(q['turn'])}"] * bool(q["turn"])); c = np.array(b.view["pos"]); az, d, w = at(c); a = round(abs(az)); past = f"; you then look {a} degrees past it" + (", as in an interview." if a <= 45 else ", so people see your face from the side.")
        out.append((do + (" and take the phone along" if q["along"] else ""), words.cap(do) + (f". Take the phone along: {math.hypot(*(c - h.pos)[[0, 2]]):.1f} m from you, {w}, {c[1]:.2f} m high. This changes what is behind you." if q["along"] else ". Leave the phone where it is" + (past if a > 12 else ", you then face it."))))
    out += b.notes; n = len(now.entries); off, on, change = [], [], []
    moved = {e["id"] for e, w in zip(b.entries[n:], b.w[n:]) if w > 0} | {e["lamp"]["id"] for e in b.entries[n:] if e.get("placed") == "diffuser"}
    for i, p in b.aside.items():
        if i not in moved:
            e = next(e for e in now.entries if e["id"] == i); az, d, w = at(np.array(p if p else e["pos"]) * [1, 0, 1] + [0, h.pos[1], 0]); name = words.the(e)
            out.append((f"put {name} aside", f"Put {name} aside, or it stands in the picture: for example {d:.1f} m from you, {w}.") if p else (f"take {name} out of the room", f"Take {name} out of the room, or it stands in the picture."))
    for e, w0, w in zip(now.entries, now.w, b.w):
        name = words.the(e)
        if abs(w - w0) < .02 or e["id"] in moved or e["kind"] == "window":
            continue
        if e["kind"] == "screen":
            out.append((f"show a white page on {name}", f"Show an empty white page on {name}, full screen, brightness all the way up.") if w > w0 else (f"switch {name} off", f"Switch {name} off, or show something black.") if w == 0 else
                       (f"turn {name} down", f"Turn the brightness of {name} down to about a third (or show something dark), so that it is no brighter than the rest of the picture."))
        elif w > 0 and w0 > 0:                                                          # it was on already, only dimmed differently
            change.append((f"turn {name} {'up' if w > w0 else 'down'}", f"Turn {name} {'up' if w > w0 else 'down'}, from {round(100 * w0)}% to {'full power' if w > .97 else f'about {round(100 * w)}%'}."))
        else:
            (off if w == 0 else on).append(name)
    out += [(f"turn {words.both(q)} {w}", f"Turn {words.both(q)} {w}.") for q, w in ((off, "off"), (on, "on")) if q] + change
    for e, w in zip(b.entries[n:], b.w[n:]):
        if w <= 0:
            continue
        lamp = e.get("lamp", e); p = centre(lamp); az, d, w_ = at(p); name = words.the(lamp); how = e["placed"]; had = next((x for x in now.entries if x["id"] == lamp["id"]), None)
        w = b.w[[x is lamp for x in b.entries].index(True)] if how == "diffuser" else w; power = "" if how in ("sheet", "bounce", "diffuser") or lamp["kind"] == "lamp" else " Full power." if w > .9 else f" Dim it to about {round(100 * w)}%."
        if lamp.get("cct_range"):
            power += f" Colour {lamp['cct']} K."
        aim = f"tilted {'down' if tilt_of(lamp) > 0 else 'up'} so that it points {'at ' + you}" if abs(tilt_of(lamp)) > 4 else f"pointing at {you}"
        if how == "sheet":
            out.append(("hang a white sheet next to you", f"Hang a white bed sheet (1.2 by 1.2 m) next to you, {d:.1f} m from your face, {w_}, just outside the picture. A door, a chair back or a helper can hold it."))
        elif how == "bounce":
            T = _hit(now.lab, p, direction(lamp["yaw_deg"], tilt_of(lamp))); a2, d2, w2 = at(T[0]); out.append((f"turn {name} to {T[1]}", f"Leave {name} where it is, but turn its light away from {'you' if b.face else h.name} to {T[1]} ({w2}). The lit patch becomes a big soft lamp."))
        elif how == "perch":
            top = own.get(lamp["upon"], "the surface"); mid = f" The middle of its ring is {lamp['size'][1] * 100:.0f} cm above {top}." if lamp["kind"] == "ring" else ""
            out.append((f"move {name}", f"Put {name} on {top}, {d:.1f} m from {you}, {w_}" + (f", and turn its {'head' if lamp['kind'] == 'lamp' else 'light'} {to_you}." if turns(lamp) else ".") + mid + power))
        else:
            buy = e["id"] == SOFT["id"]; start = f"Buy or borrow {SOFT_SPEC}. Put it" if buy else f"Put {name}"; mid = "Middle of the ring" if lamp["kind"] == "ring" else "Middle of the light"
            guess = f" (I assume its stand goes from {now_heights[0]:.1f} to {now_heights[1]:.1f} m.)" if not buy and had and "height_range" not in lamp and abs(p[1] - centre(had)[1]) > .05 and (now_heights := heights(had)) else ""
            out.append((f"put a soft light {'next to you' if b.face else 'beside ' + h.name}" if buy else f"move {name}", (f"{start} where the phone is, so that the phone looks through the middle of the ring: {d:.1f} m from {you}." if lamp.get("in_ring") else f"{start} {d:.1f} m from {you}, {w_}.") + f" {mid} {p[1]:.2f} m above the floor, {aim}.{power}{guess}"))
        if how == "diffuser":
            out.append((f"hang a white sheet in front of {name}", f"Hang a thin white sheet (about 90 cm wide) 40 cm in front of {name}, between it and {'you' if b.face else h.name}."))
    return out


def heights(o):
    """(lowest, highest) middle of a lamp on a floor stand. From room.json "height_range", else assumed: common stands go from 0.8 to 1.6 m."""
    if "height_range" in o:
        return tuple(o["height_range"])
    h = float(centre(o)[1]); return min(.8, h), max(1.6, h)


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
        g = spec.glass(o)
        if g:
            n = direction(o.get("yaw_deg", 0.), 0); part = (g[2] - g[0]) * (g[3] - g[1]) < .8 * spec.size_of(o)[0] * spec.size_of(o)[1]; along = np.array([n[2], 0, -n[0]])
            out.append(("the mirror on " + words.the(o) if part else words.the({"name": o.get("name", "mirror"), **o}), (np.array(o["pos"]) + [0, (g[1] + g[3]) / 2, 0] + n * spec.size_of(o)[2] / 2 + along * (g[0] + g[2]) / 2, n, (g[2] - g[0]) / 2, (g[3] - g[1]) / 2)))
    out += [(words.the(e), (np.array(e["pos"]), direction(e["yaw_deg"], e["tilt_deg"]), e["size"][0] / 2, e["size"][1] / 2)) for e in lab.entries if e["kind"] == "screen" and e["id"] not in lit]
    if not any(lab.by_id[i]["kind"] == "window" for i in lit if i in lab.by_id):
        for op in lab.J["room"].get("openings", []):
            if op["kind"] == "window":
                p, yaw = spec.on_wall(lab.J, op["wall"], (op["s0"] + op["s1"]) / 2, (op["y0"] + op["y1"]) / 2, .01); out.append(("the dark window", (np.array(p), direction(yaw, 0), (op["s1"] - op["s0"]) / 2, (op["y1"] - op["y0"]) / 2)))
    return out


def watch_out(b):
    """What to look for in the picture: lamps that stand in it, and lamps that show in a mirror, a black screen or the dark window."""
    L = b.lab.lamps(b.entries); on = [(l, e) for l, e, w in zip(L, b.entries, b.w) if w > 0 and e["kind"] != "screen" and e.get("placed") not in ("sheet",)]
    use = {e["id"]: e for e, w in zip(b.entries, b.w) if (w > 0 or not e.get("placed")) and not e.get("hidden")}                       # where each lamp stands in the end
    seen = [words.the(e) for e in use.values() if e["kind"] in ("ring", "panel") and e["id"] not in b.aside and shown(b.lab.room, b.cam, body(e))]
    out = [f"{words.cap(words.both(seen))} {'are' if len(seen) > 1 else 'is'} in the picture. Move {'them' if len(seen) > 1 else 'it'} out of the frame if you do not want to see {'them' if len(seen) > 1 else 'it'}."] if seen else []
    for name, p in panes(b.lab, {e["id"] for e, w in zip(b.entries, b.w) if w > 0}):
        lamps = [words.the(e) for l, e in on if mirrored(b.cam, p, l, b.lab.room)]
        out += [f"{words.cap(name)} shows {words.both(lamps)} in the picture. " + ("Close the curtain." if "window" in name else "Cover it, or turn it a little.")] if lamps else []
    if b.lab.room.in_box(b.cam.pos[None], .02)[0] or not spec.inside(b.lab.J, b.cam.pos[0], b.cam.pos[2]):
        out.append("The phone would be inside a piece of furniture or a wall in this view.")
    if not b.face:
        return out
    if b.lab.room.in_box(b.head.pos[None], .05)[0] or not spec.inside(b.lab.J, b.head.pos[0], b.head.pos[2]):
        out.append("Your head would be inside a piece of furniture or a wall in this view.")
    glare = [words.the(e) for l, e in on if e.get("placed") in ("stand", "perch") and glasses_glare(l, b.head, b.cam)]
    return out + ([f"If you wear glasses, {words.both(glare)} will show in them. Raise the lamp or move it further to the side until it is gone."] if glare else [])


# ------------------------------------------------------------------------------------------------ how sure

def draws(setups, n=300, seed=0):
    """{lamp id: n factors by which its real output may differ from the file} for every lamp that is on in one of the set-ups."""
    ent = {}
    for s in setups:
        for e, w in zip(s.entries, s.w):
            if w > 0:
                ent[e.get("fed_by", e["id"])] = e.get("lamp", e) if "fed_by" not in e else next((x for x in s.entries if x["id"] == e["fed_by"]), e)
    r = np.random.default_rng(seed); return {i: np.exp(r.normal(0, math.log(spread(e)) / 1.645, n)) for i, e in sorted(ent.items())}


def limits(b, test, ids):
    """One lamp at a time, over the range it may really have: from which output on does test(scores) fail? -> [(how far off, in units of its own doubt; entry; factor; too low?)], nearest first"""
    out = []; ent = {e["id"]: e for e in b.entries}; k = np.linspace(-1, 1, 41)                                     # 20 = as the file says
    for i in ids:
        e = ent.get(i)
        if e is None or e.get("owned", True) is False and e["kind"] != "window":
            continue
        f = np.exp(k * math.log(spread(e))); bad = test({j: f if j == i else np.ones(41) for j in ids}); lo, hi = np.nonzero(bad[:20])[0], np.nonzero(bad[21:])[0] + 21
        if (len(lo) or len(hi)) and not bad[20]:
            low = len(lo) > 0 and (not len(hi) or 20 - lo.max() <= hi.min() - 20); j = lo.max() if low else hi.min(); out.append((abs(j - 20), e, float(f[j]), low))
    return sorted(out, key=lambda q: q[0])


def if_it_gives(e, k, low):
    """'the ring light gives less than about 600 lumens (I counted with 1000, which nobody measured)'"""
    if e["kind"] == "window":
        return f"the daylight is weaker than about {words.num(100 * k)}% of what I counted with (a dark day)" if low else f"the daylight is more than about {words.num(k)} times what I counted with (a bright day)"
    if e["kind"] == "screen":
        return f"{words.the(e)} gives less than about {words.num(100 * k)}% of the light I counted with" if low else f"{words.the(e)} gives more than about {words.num(k)} times the light I counted with"
    return f"{words.the(e)} gives {'less' if low else 'more'} than about {words.num(k * e['lumens'])} lumens (I counted with {words.num(e['lumens'])}, {'as measured' if 'sigma_lumens' in e else 'which nobody measured'})"


def certainty(now, prev, b):
    """The lamps' real output is rarely known. Draw it 300 times: how often does set-up b still win, and how often is it good?"""
    F = draws((now, prev, b)); a, p, c = now.under(F), prev.under(F), b.under(F); lo, hi = (int(round(float(v))) for v in np.quantile(c, [.05, .95])); hi, lo = max(hi, round(b.total)), min(lo, round(b.total))
    out = {"better_than_now": round(float((c > a + 1).mean()), 2), "better_than_previous": round(float((c > p + 1).mean()), 2), "good": round(float((c >= GOOD).mean()), 2), "score_range": [lo, hi]}
    note = [f"In 9 of 10 cases the score lands between {lo} and {hi}." if hi - lo > 5 else "The score hardly depends on what your lamps really give."]; fail = limits(b, lambda q: b.under(q) < GOOD, list(F)) if b.total >= GOOD and out["good"] < .9 else []; lost = limits(b, lambda q: b.under(q) - prev.under(q) < 1, list(F))
    out["depends_on"] = list(dict.fromkeys(q[1]["id"] for q in fail[:2] + lost[:2])); out["fails_if"] = if_it_gives(*fail[0][1:]) if fail else "several of your lamps differ from what I counted with" if b.total >= GOOD and out["good"] < .9 else None; out["measure"] = bool(fail) and fail[0][1]["kind"] in ("tube", "ring", "lamp", "pendant", "panel") and "sigma_lumens" not in fail[0][1]
    if out["fails_if"]:
        note.append(f"It drops below {GOOD} if {out['fails_if']}.")
    note += [f"It gains nothing if {if_it_gives(*q[1:])}." for q in lost[:2] if not fail or q[1]["id"] != fail[0][1]["id"]]
    return {**out, "note": " ".join(note)}


# ------------------------------------------------------------------------------------------------ the answer

FACTS = ("az", "el", "ratio_ev", "eye", "eye_dark", "bg_ev", "clip", "delta", "dmired", "face_nits", "back_nits", "even_ev", "glare", "turn")


def report(b, now=None, prev=None, sure=None):
    s, m = b.terms(); d = {"score": round(b.total), "lux": round(m["lux"]), "iso": int(np.clip(m["iso"], 50, 99999)), "about": "face" if b.face else b.head.hero or "picture", "terms": {k: round(v, 2) for k, v in s.items()}, "facts": {k: round(m[k], 3) for k in FACTS if k in m}}
    if now is None:
        return {**d, "why": b.faults() + b.strengths(), "preset": b.preset()}
    why, price = b.gains(prev); why += [price] if price else []; do = recipe(now, b)
    if b.face and any(w > 0 and e.get("placed") in ("stand", "perch") and catchlight(l, b.head, b.cam) for l, e, w in zip(b.lab.lamps(b.entries), b.entries, b.w)):
        why.append("The lamp shows as a small sparkle in your eyes, which makes them look alive.")
    return {**d, "why": why, "what_to_do": [q[1] for q in do], "in_short": words.cap(words.both([q[0] for q in do])), "watch_out": watch_out(b), "sure": sure or certainty(now, prev, b), "preset": b.preset(why=why), "new_lights": b.new_lights(),
            **({"view": b.view, "changes_shot": bool(b.seat["along"])} if b.seat else {})}


def about(q):
    """The first sentence when the picture shows no face: what the advice is about instead."""
    if q.face:
        return ""
    t = q.now.head; so = f"so this is about the light on {t.name}." if t.hero else "so this is about the light on what the picture shows."
    return {"nobody": "Nobody is in this picture, ", "out": "Your face is not in this picture, ", "side": "The phone sees your head from the side, not your face, ", "away": "The phone sees you from behind, ", "hidden": "Furniture hides your face in this view, "}[t.who] + so


def enough(r):
    """Is a step enough? Only as sure as the lamps are known."""
    p, sure = r["sure"]["good"], r["sure"]
    if r["score"] < GOOD:
        return "."
    out = ", that is enough." if p >= .9 else f", {'probably enough' if p >= .6 else 'enough only if your lamps give what I counted with'}. It is not if {sure['fails_if']}."
    return out + (" One photo of a white sheet in its light tells you." if sure["measure"] and p < .9 else "")


def turn_text(r, b):
    """The road that changes the picture, in a few words: how far, towards what, what it needs."""
    q = b.seat; lit = [e for e, w in zip(b.entries, b.w) if w > 0]; key = b.entries[int(np.argmax(b.w * b.S["main"]))]; g = b.head.M @ (np.array(key["pos"]) - b.head.pos); front = key["kind"] == "window" and abs(math.degrees(math.atan2(g[0], g[2]))) < 60
    parts = [f"turn the whole set-up {abs(q['turn'])} degrees to your {words.side(q['turn'])}"] if q["turn"] else ["move the whole set-up"]; moved = any(e.get("placed") for e in lit)
    return parts[0] + (f", so that you face {words.the(key)}" if front else "") + (" and move " + words.both([words.the(e) for e in lit if e.get("placed")]) if moved else "") + f": {r['score']}" + (", no lamp needed" if all(e["kind"] in ("window", "screen") for e in lit) else "") + ", but with another background"


def advise(lab, view, when=None, style="natural", buy=True):
    q = Search(lab, view, when, style); now = q.now; found, skipped = [], []; best = now                          # found: [step, title, set-up, set-up it is measured against, side road?, certainty]

    def offer(step, title, cands, side_road=False):
        """Keep a step if it gains enough. side_road: it changes the picture itself, so it has to gain a lot, and the later steps are not measured against it."""
        nonlocal best, settled
        cands = [c for c in cands if c]
        if not cands:
            return None
        b = q.firm(cands[pick([c.total for c in cands], [c.effort for c in cands])]); gain = b.total - best.total
        if step == 3:
            title += {"bounce": ": light off the wall", "sheet": ": white sheet beside you", "diffuser": ": white sheet in front of the lamp"}.get(b.entries[-1].get("placed"), ": the curtain" if b.notes else "")
        sure = certainty(now, best, b) if gain >= (3 * GAIN if side_road else GAIN) else None
        if not sure or sure["better_than_previous"] < .6:         # a gain that hangs on a lamp nobody measured is no advice
            skipped.append({"step": step, "title": title, "score": round(b.total), "gain": round(gain, 1), "because": "too little gain" if not sure else "too uncertain. " + sure["note"]}); return None
        found.append([step, title, b, best, side_road, sure]); best = best if side_road else b; settled = settled or not side_road and b.total >= 90 and sure["good"] >= .9; return b

    settled = now.total >= 90; offer(1, "Switches only", [q.switches()]); one = offer(1, "Close one curtain", [q.curtain(now, keep_one=True)]); stay, along = q.seats() if not settled else (None, None); turned = offer(1, "Turn the chair a little", [stay]); views = [now] + [turned] * bool(turned) + [one] * bool(one)
    around = offer(1, "Turn the whole set-up", [along], side_road=True) if not settled else None
    if not settled:
        offer(2, "Move a lamp you own", [s for v in views for s in q.move(v)])
    if not settled:
        dim = q.curtain(turned or now); offer(3, "Free trick", [*q.bounce(now), q.sheet(best), q.diffuser(best), dim, *(q.move(dim) if dim else [])]); views += [dim] * bool(dim and dim is best)
    if along and best.total < GOOD and (not around or around.total < GOOD):                    # one of the two alone does not do it
        around = offer(2, "Turn the whole set-up and move a lamp", q.move(along), side_road=True) or around
    bought = offer(4, "One purchase", [q.buy(v) for v in views]) if buy and not settled else None

    # a step that leaves the picture poor is no advice when another one makes it good
    top = max([f[2].total for f in found], default=0); ladder, prev, last = [], now, "now"
    for step, title, b, _, side_road, sure in found:
        if b.total < POOR and top >= min(GOOD, 2 * b.total):
            skipped.append({"step": step, "title": title, "score": round(b.total), "gain": round(b.total - now.total, 1), "because": "still poor, another step does far more"}); continue
        ladder.append({"step": step, "title": title, "gain": round(b.total - prev.total), "compared_with": last, **report(b, now, prev, sure)})
        if not side_road:
            prev, last = b, title
    sets = {f[1]: f[2] for f in found}; return {"when": q.when, "shot": view.get("name", ""), "about": "face" if q.face else now.head.hero or "picture", "verdict": verdict(q, ladder, sets, buy), "now": {**report(now), "fix": fixes(q), "watch_out": watch_out(now)}, "ladder": ladder, "skipped": skipped}


def verdict(q, ladder, sets, buy):
    """The answer in a few sentences: what it is now, the best thing to do, the other road, whether to buy."""
    now, main = q.now, [r for r in ladder if not r.get("changes_shot")]; sides = [r for r in ladder if r.get("changes_shot")]; score0 = round(now.total); out = [x for x in watch_out(now) if "would be inside" in x] + [about(q)] * (not q.face); what = "The light" if q.face else "It"
    if not ladder:
        return " ".join(out + [f"The light is good as it is ({score0} of 100). Change nothing." if now.total >= 80 else f"{what} scores {score0} of 100 and nothing tried here gains {round(GAIN)} points."])
    out.append(f"{what} is already good: {score0} of 100." if score0 >= GOOD else f"{what} scores {score0} of 100 now."); free = [r for r in main if r["step"] < 4]; bought = next((r for r in main if r["step"] == 4), None)
    good = next((r for r in free if r["score"] >= GOOD and r["sure"]["good"] >= .8), None) or max(free, key=lambda r: (r["score"] >= GOOD) * r["sure"]["good"] + r["score"] / 1000, default=None); side_ = max(sides, key=lambda r: r["score"], default=None)
    if side_ and (side_["score"] < POOR or good and side_["score"] < min(good["score"] - 3 * GAIN, GOOD)):
        side_ = None
    first = side_ and (not good or side_["score"] >= GOOD > good["score"] or side_["score"] >= good["score"] - GAIN and "no lamp needed" in turn_text(side_, sets[side_["title"]]))                       # the only good one, or as good and needs nothing: that comes first
    if first:
        out.append(words.cap(turn_text(side_, sets[side_["title"]])) + ".")
    if good:
        out.append(("Or keep this background: " + good["in_short"][0].lower() + good["in_short"][1:] if first else good["in_short"]) + f": {good['score']}" + enough(good) if score0 < GOOD else f"{good['in_short']}: {good['score']}.")
    elif not first and score0 < GOOD:
        out.append("Nothing you have helps in this picture.")
    if side_ and not first:
        out.append("Or " + turn_text(side_, sets[side_["title"]]) + ".")
    known = max([r["sure"]["good"] for r in free + ([side_] if side_ else [])], default=0)
    if buy:
        out.append(f"To keep this background and get good light you need a soft light: {bought['score']}." if first and bought and (not good or good["score"] < GOOD) else "You do not need to buy a light." if known >= .9 or score0 >= GOOD else f"A soft light would bring {bought['score']}." if bought else "Measure that lamp before you think about buying a light." if good and good["score"] >= GOOD and good["sure"]["measure"] else "Buying a soft light would not do more in this picture." if not good or good["score"] < GOOD else "")
    return " ".join(" ".join(out).split())


def fixes(q, top=2):
    """The single switches that help most, each with its gain: 'Turn the desk lamp off. (62 → 74)'"""
    n, out = q.now, []; rows = []
    for i, (e, w) in enumerate(zip(n.entries, n.w)):
        for v in ({0., 1.} | ({w * DIM} if e["kind"] == "screen" else set())) - {w} if e["kind"] != "window" and e.get("owned", True) and not e.get("hidden") else ():
            W = n.w.copy(); W[i] = v; rows.append((score(W, n.S, q.style)[0][0], W))
    seen = set()
    for t, W in sorted(rows, key=lambda r: -round(r[0] / GAIN)):
        i = int(np.argmax(np.abs(W - n.w)))
        if i in seen or len(seen) == top:
            continue
        seen.add(i)
        if t >= n.total + GAIN:
            b = Setup(q.lab, n.view, n.entries, W, style=q.style); out.append(" ".join([x[1] for x in recipe(n, b)] + b.gains(n)[0][:1] + [f"Score {round(n.total)} → {round(t)}."]))
    return out
