"""What the plans have to beat: python tests/direct/baselines.py rooms/x/room.json out.json [preset]
  1  the obvious set-up: the phone on a few books on the desk, you on your chair at the desk, every lamp as it is now
  2+ views taken at random among all that are possible (you are in the picture, nothing is in the way), lamps as they are now
Scored like a planned shot (frame and light) and written like a plan, so that render.py and sheet.py show them the same way."""
import json, math, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from roomtwin import spec
from roomtwin.compose import search as cs, spots, view
from roomtwin.direct.search import Director, worth
from roomtwin.direct.better import Better


def obvious(J, preset):
    """A person sits down where the chair stands and puts the phone on the desk in front of them."""
    seat = next(o for o in J["objects"] if spec.is_seat(o)); me = {**J["subject"], "pose": "talking"}; me.pop("hidden", None); x, z = me["pos"][0], me["pos"][2]; a = math.radians(me["yaw_deg"]); desk = min((o for o in J["objects"] if spots.worktop(o)), key=lambda o: math.dist((o["pos"][0], o["pos"][2]), (x, z))); a = math.atan2(desk["pos"][0] - x, desk["pos"][2] - z) if math.cos(a - math.atan2(desk["pos"][0] - x, desk["pos"][2] - z)) < .5 else a
    top = desk["pos"][1] + spec.size_of(desk)[1]; S = view.Scene(J, preset, seat=seat["id"])
    for turn in sorted(range(-90, 91, 5), key=abs):                 # straight in front of them, or beside the screen when that is in the way; they turn to it
        for far in (.75, .9, 1.05, 1.2, 1.35, .65):
            b = a + math.radians(turn); cam = [x + far * math.sin(b), top + .3, z + far * math.cos(b)]; v = {"name": "Phone on the desk, lamps as they are", "pos": [round(q, 3) for q in cam], "look_at": [x, 1.2, z], "lens": "1x", "aspect": "16:9", "preset": preset, "subject": {**me, "yaw_deg": round(math.degrees(b), 1), "seat": seat["id"]}}
            lx, lz = spec.yaw_xz(-desk.get("yaw_deg", 0.), cam[0] - desk["pos"][0], cam[2] - desk["pos"][2]); w, _, d = spec.size_of(desk)
            if abs(lx) < w / 2 and abs(lz) < d / 2 and not view.physical(S, view.to_numbers(S, v)): return v
    raise SystemExit("no place for a phone on the desk")


def chance(J, preset, n=3, seed=7):
    D = Director(J, "night"); F, S = D.F, D.S; F.warm(); S.relight(preset); F.A = D.without([]); F.allowed = np.ones(4, bool); r = np.random.default_rng(seed); lo, hi = S.poly.min(0), S.poly.max(0); m = 40000; Q = np.zeros((m, cs.NQ)); t = F.places.S_[r.integers(0, len(F.places.S_), m)]
    Q[:, :3] = t; Q[:, 3], Q[:, 5], Q[:, 4] = r.uniform(lo[0], hi[0], m), r.uniform(lo[1], hi[1], m), r.uniform(.5, 1.8, m); Q[:, 6], Q[:, 7], Q[:, 8], Q[:, 9] = r.uniform(.2, .8, m), r.uniform(.2, .55, m), r.uniform(-.9, .9, m), r.integers(0, len(F.tans), m)
    Q = Q[spots.feasible_many(F.A, F.G, F.L._replace(turn=.9, busy=1), F.stands, Q)]; b = F.score(Q, F.big); i = np.flatnonzero(b.score > 0); out = []; print(f"{len(i)} possible views at random: frame score {np.percentile(b.score[i], [10, 50, 90]).round()} (10 %, half, 90 %)")
    for j in i[:n]: s = D.shot(b, j)[0]; out.append({**s, "name": f"At random {len(out) + 1}", "preset": preset})
    return out


if __name__ == "__main__":
    J = json.load(open(sys.argv[1])); preset = sys.argv[3] if len(sys.argv) > 3 else J["start_preset"]; S = [obvious(J, preset)] + chance(J, preset)
    for s in S:
        B = Better(J, s, "night"); R = B.start(); f = B.state(B.q0, [], None) if not R["rejected"] else None; L = B.lamps(s, None)[1]; frame = R["total"]; s["score"], s["scores"] = round(float(worth(frame, L.total))), {"frame": round(frame), "light": round(L.total)}; s["but"] = R["rejected"] or (R["fix"] or [""])[0]; print(s["name"], s["score"], s["scores"], s["but"], L.faults()[:2])
    json.dump({"shots": S, "light_presets": {preset: J["light_presets"][preset]}}, open(sys.argv[2], "w"), indent=1)
