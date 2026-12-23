"""The best light for one frame out of what the room has: which lamps are on, and where the ring light goes. The frame has a say too: a small lamp that glows behind somebody is worth more in
the picture than the few lux it gives, so for every mix of the fixed lamps ("combo") the best place of the movable light is found, and the search weighs frame and light together."""
import itertools
import numpy as np
from .. import spec
from ..light import prepare
from ..light.advise import DIM, Search, Setup, panes, shown
from ..light.lamps import body, tabletop
from ..light.score import join, mirrored, score, stack

DIMS = (.25, .5, 1.)
WORK = 1.                                          # points of the total that one unit of effort (light/advise.py: a switch .3, moving a lamp about .8) has to bring

MIRRORED = 30.                                     # points off the light for a ring that shows in a black screen or a mirror of the picture


def glass(lab, lit):
    """Mirror, dark screens and the windows that are dark (not in `lit`), a little larger than they are: nobody puts a stand down to the centimetre."""
    return [(c, m, w + .04, h + .04) for _, (c, m, w, h) in panes(lab, lit)]


def reflected(b, P):
    """Points off because the ring light of set-up b shows as a white circle in one of the panes P: a mirror or a black screen of the picture."""
    return MIRRORED * any(w > 0 and e["kind"] == "ring" and any(mirrored(b.cam, p, b.lab.lamps([e])[0], b.lab.room, 1.12) for p in P) for e, w in zip(b.entries, b.w))


class Lights:
    """The lamps of one room at one time of day. combos: every mix of the lamps that stay where they are."""

    def __init__(self, lab, when):
        self.lab, self.bare = lab, None; today, self.when = lab.current({}, when); E, w = lab.applied(today, everything=True); self.today = {e["id"]: v for e, v in zip(E, w)}
        self.fixed = [e["id"] for e in E if e["kind"] not in ("window", "ring", "panel", "screen") and e.get("owned", True) and not e.get("hidden")]
        self.fixed = sorted(self.fixed, key=lambda i: -lab.by_id[i]["lumens"])[:5]; self.combos = [dict(zip(self.fixed, c)) for c in itertools.product((1., 0.), repeat=len(self.fixed))]
        self.windows = {i: self.when == "day" for i in self.today if lab.by_id[i]["kind"] == "window"}

    def preset(self, combo):
        """A combo as a light preset for the frame score (the movable lights are not in it: they stay out of the picture)."""
        return {"lights": {**{i: {"on": v > 0} for i, v in combo.items()}, **{i: {"on": bool(v)} for i, v in self.windows.items()}}}

    def panes(self): return glass(self.lab, {i for i, v in self.windows.items() if v})

    def mirrored(self, b): return reflected(b, self.panes())

    def room(self, view):
        """A picture of a thing is taken with the chair out of the way: else the chair before the desk is what the light would be judged on."""
        if not view.get("hero") or not any(m.get("absent") for m in (view.get("moves") or {}).values()): return self.lab
        if self.bare is None: self.bare = prepare(spec.with_dress(self.lab.J, view["moves"]))
        return self.bare

    def ask(self, view, preset=None):
        return Search(self.room(view), {**view, "preset": preset}, self.when)

    def best(self, q, thorough=False):
        """For every combo: (score, Setup-to-be) with the best use of the movable lights and the screens. -> scores (n,), makers (n,) of functions that give the full Setup, effort (n,)"""
        n = q.now; lab = q.lab; ids = [e["id"] for e in n.entries]; W0 = np.tile(n.w, (len(self.combos), 1)); move = [k for k, e in enumerate(n.entries) if e["kind"] in ("ring", "panel") and e.get("owned", True) and not e.get("hidden")]
        for k, c in enumerate(self.combos):
            for i, v in c.items():
                if i in ids: W0[k, ids.index(i)] = v
        W0[:, move] = 0.; screens = [k for k, e in enumerate(n.entries) if e["kind"] == "screen" and (n.S["main"][k] > .05 * max(n.S["main"].max(), 1e-9) or n.S["inframe"][k] > 0)]
        states = list(itertools.product(*[sorted({n.w[k], 1.} | ({0., n.w[k] * DIM} if n.w[k] > 0 and n.S["inframe"][k] > 0 else set())) for k in screens])); V = np.repeat(W0, len(states), 0); V[:, screens] = np.tile(np.array(states, float).reshape(len(states), -1), (len(W0), 1)); own = np.repeat(np.arange(len(W0)), len(states))
        base = n.w.copy(); base[move] = n.w[move]; flips = q.flips(V, base); rows = [(score(V, n.S)[0], flips, None, 0.)]; seen = {k: shown(q.room, n.cam, body(n.entries[k])) for k in move}
        aside = {n.entries[k]["id"]: q.put_aside(n.entries[k], n.cam, n.head.pos, q.view.get("subject")) for k in move if seen[k]} if thorough else {}
        for k in move:
            o = n.entries[k]; there = q.perches(n, o) if tabletop(lab.by_id.get(o["id"], o)) else [e for e in q.stands(n, o, 1 if thorough else 5) if not e["in_ring"]]      # the phone has its own tripod; in the ring it would have the light flat in the face
            if not there: continue
            X = stack(lab.lamps(there, 4), n.head, n.cam, 4, n.S["skin"] if "skin" in n.S else .25); work = q.reach(n); glass = self.panes() if thorough else []; full = lab.lamps(there) if glass else []
            for c, e in enumerate(there):
                S = join(n.S, X, slice(c, c + 1)); shows = MIRRORED if glass and any(mirrored(n.cam, p, full[c], q.room, 1.12) for p in glass) else 0.
                for d in DIMS: rows.append((score(np.c_[V, np.full(len(V), d)], S)[0], flips + work(e) + shows / WORK, e, d))
        T = np.array([r[0] - WORK * r[1] for r in rows]); pick = [divmod(int(np.argmax(np.where(own == k, T, -1e9))), len(V)) for k in range(len(W0))]

        def setup(k):
            r, v = pick[k]; e, d = rows[r][2:]; seat = dict(aside={i: p for i, p in aside.items() if not e or i != e["id"]}, fwd=0, left=0, turn=0, along=False)
            return Setup(lab, n.view, n.entries + ([e] if e else []), np.append(V[v], d) if e else V[v], rows[r][1][v], seat)
        return np.array([rows[r][0][v] for r, v in pick]), setup, np.array([rows[r][1][v] for r, v in pick]) * WORK
