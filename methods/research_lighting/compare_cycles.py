"""roomtwin.light vs Blender Cycles on the same boxes: faces, one wall, and what three pictures without a face show (desk from above, shelf, desk over
the shoulder). Writes the scene, runs Blender through the lock, prints lux ours / Cycles.
    python methods/research_lighting/compare_cycles.py demo|room1|<room.json> [work folder] [--reuse] [--groups]"""
import os, subprocess, sys
import numpy as np
import room1
from roomtwin import spec
from roomtwin.light import head as headmodel
from roomtwin.light.engine import REG, Head, Room, features, rect
from roomtwin.light.lamps import facing, head_of, lamp_head, make, screens, tilt_of
from roomtwin.light.engine import Light
from roomtwin.light.score import Camera
from roomtwin.light.things import Thing

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", ".."); arg = [a for a in sys.argv[1:] if a[0] != "-"]; what = arg[0] if arg else "demo"
W = arg[1] if len(arg) > 1 else os.path.join(ROOT, "work", "light", "cycles_" + os.path.basename(what).replace(".json", "")); os.makedirs(W, exist_ok=True)
v, vn, area, f = headmodel.mesh(5)

if what == "room1":                                                    # the comparison in docs/research/lighting-math.md, section 8
    rm = room1.make_room(dark_window=False); seats = [((-.5, 1.2, -.77), np.array([0, 0, -1.]))]; cam = (.2, 1.3, -1.5); pos = np.array(seats[0][0])
    defs = [("tube", "RECTANGLE", (.35, 2.18, -1.74), (0, 0, 1), 1.08, .03, 1350), ("lamp", "RECTANGLE", (-.89, 1.06, -1.65), (0, -1, 0), .11, .11, 300),
            ("monitor", "RECTANGLE", (-.15, 1.02, -1.74), (0, 0, 1), .60, .34, 160), ("ring", "RECTANGLE", (.35, 1.61, -1.34), pos - [.35, 1.61, -1.34], .25, .25, 700)]
    ours = [Light(n, rect(p, ax, w, h, 6), lm, 5000, axis=ax) for n, _, p, ax, w, h, lm in defs]; wall = 2
else:                                                                  # every lamp of a room.json, as roomtwin.light reads it, plus the soft light of the shopping advice
    J = spec.load(os.path.join(ROOT, "rooms", what, "room.json") if what == "demo" else what); rm = Room.from_spec(J); s = J["subject"]; p, yaw = head_of(s); cam = p + 1.6 * facing(yaw + 25)
    seats = [(p, facing(yaw)), (p, facing(yaw + 180))]; wall = 2; E = [o for o in J["lights"] if o["kind"] in ("tube", "ring", "lamp", "window", "panel")] + [o for o in screens(J) if "laptop" not in o["id"]]        # the box of a laptop hides its own screen here
    E.append({"id": "soft", "kind": "panel", "round": True, "pos": list(p + .9 * facing(yaw - 40) + [0, .3, 0]), "yaw_deg": yaw + 140, "tilt_deg": 18, "size": [.6, .6], "lumens": 2800, "cct": 5600}); ours = [make(o, rm) for o in E]; defs = []
    for o, L in zip(E, ours):
        c = L.pos.mean(0); sz = o.get("size", spec.LIGHT_SIZE.get(o["kind"])); shape, w, h = {"tube": ("HALF", o.get("length", 1.2), .03), "ring": ("DISK", .3, .3), "lamp": ("DISK", .88 * sz[0], 0)}.get(o["kind"], ("DISK" if o.get("round") else "RECTANGLE", sz[0], sz[1]))
        defs.append((o["id"], shape, c, L.axis, w, h, L.lm))
heads = [Head(p, fc, rm) for p, fc in seats]; n, sh, p, a, w, hh, lm = zip(*defs)
wl = rm.walls[wall]; gs, gy = np.linspace(.15, wl["L"] - .15, 20), np.linspace(.15, rm.H - .15, 12); A, u, m = [np.array([q[0], 0, q[1]]) for q in (wl["A"], wl["u"], wl["n"])]
probe = np.array([A + u * s + m * .004 + [0, y, 0] for y in gy for s in gs]); quads = [(*[wq["A"][0] * np.array([1, 0, 0]) + wq["A"][1] * np.array([0, 0, 1]) + np.array([wq["u"][0], 0, wq["u"][1]]) * s + np.array([wq["n"][0], 0, wq["n"][1]]) * .002 + [0, y, 0]
          for s, y in ((o["s0"], o["y0"]), (o["s1"], o["y0"]), (o["s1"], o["y1"]), (o["s0"], o["y1"]))], [o["rho"]] * 3) for o in rm.openings for wq in [rm.walls[o["wall"]]]]
probe_f = [(j * 20 + i, j * 20 + i + 20, j * 20 + i + 21, j * 20 + i + 1)[::1 if np.cross([0, 1, 0], u) @ m > 0 else -1] for j in range(11) for i in range(19)]
VIEWS = {} if what == "room1" else {"desk from above": dict(pos=[-.35, 2., -1.3], look_at=[-.35, .74, -1.34]), "shelf": dict(pos=[.4, 1.2, -.3], look_at=[1.02, 1., -1.55]), "over the shoulder": dict(pos=[.1, 1.6, .9], look_at=[-.4, .95, -1.4])} if what == "demo" else {}
T = {k: Thing(J, rm, Camera.from_view(q)) for k, q in VIEWS.items()}; k0 = len(probe); Q = []                          # every second point of the picture becomes a white chip of 1 cm
for t in T.values():
    for q, nn in zip(t.P[::2], t.N[::2]):
        a_ = np.cross(nn, [0, 1, 0] if abs(nn[1]) < .9 else [1, 0, 0]); b_ = np.cross(nn, a_); Q += [q + .004 * nn + .005 * (x * a_ + y * b_) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
if Q:
    probe = np.vstack([probe, Q]); probe_f += [(i, i + 1, i + 2, i + 3) for i in range(k0, len(probe), 4)]
wr = [float(rm.rho[(rm.tag == "wall %d" % i)][0]) for i in range(len(rm.walls))]
np.savez(W + "/in.npz", poly=rm.J["room"]["polygon_xz"], H=rm.H, rho_wall=wr, rho_floor=rm.rho[rm.tag == "floor"][0], rho_ceil=rm.rho[rm.tag == "ceiling"][0], boxes=rm.boxes, rho_box=rm.rho_box, quads=np.array(quads).reshape(-1, 5, 3),
         probe=probe, probe_f=probe_f, heads=[h.pos + v @ h.M for h in heads], hf=f, ln=n, ls=sh, lp=p, la=a, lw=w, lh=hh, llm=lm, cam=cam)
if "--reuse" not in sys.argv:
    subprocess.run([sys.executable, os.path.join(ROOT, "roomtwin", "gpulock.py"), "--", "/Applications/Blender.app/Contents/MacOS/Blender", "-b", "--factory-startup", "-P", os.path.join(HERE, "cycles_check.py"), "--", W + "/in.npz", W + "/out.npz"]
                   + ["--groups"] * ("--groups" in sys.argv), check=True, stdout=open(W + "/blender.log", "w"))
    print("".join(l for l in open(W + "/blender.log") if l.startswith(("bake", "light group"))))
Z = np.load(W + "/out.npz"); reg = headmodel.regions(v, vn); al = []; near = np.linalg.norm(probe[:k0, None] - rm.C[None], axis=2) + 9 * (rm.tag != "wall %d" % wall); k = near.argmin(1); k = np.where(near.min(1) < .15, k, -1)
print("lux, ours / Cycles"); print("%-14s" % "", " ".join("%-11s" % r[:11] for r in REG), " wall %d" % wall)
for i, h in enumerate(heads):
    FT = features(ours, h, rm)
    for j, nm in enumerate(n):
        c = Z["head%d_%s" % (i, nm)]; cy = np.array([(c[q] * area[q]).sum() / area[q].sum() for q in reg.values()]); mine = FT["patch"][j][k[k >= 0]] * np.pi / rm.rho[k[k >= 0]]; cw = Z["probe_" + nm][:k0][k >= 0]
        print("%-14s" % ("seat %d %s" % (i + 1, nm)), " ".join("%4.0f /%4.0f " % q for q in zip(FT["face"][j], cy)), "%4.0f /%4.0f" % (np.median(mine), np.median(cw))); al += [(x, y, nm, i) for x, y in zip(FT["face"][j], cy) if y > 3]
d = np.log2([q[0] for q in al]) - np.log2([q[1] for q in al]); print("%d head regions above 3 lx: median |error| %.2f stop, 90%% %.2f, worst %.2f (%s), bias %+.2f" % (len(d), np.median(abs(d)), np.quantile(abs(d), .9), abs(d).max(), al[int(abs(d).argmax())][2:], d.mean()))
for nm in n:
    q = d[[x[2] == nm for x in al]]; print("   %-8s median %.2f  90%% %.2f  bias %+.2f" % (nm, np.median(abs(q)), np.quantile(abs(q), .9), q.mean()))
i = k0
for name, t in T.items():
    S = t.stack(ours); m = len(t.P[::2]); w = t.sub[::2] / t.sub[::2].sum(); err = []; print("picture %-18s of %s" % (name, t.name))
    for j, nm in enumerate(n):
        c = Z["probe_" + nm][i:i + 4 * m].reshape(-1, 4).mean(1); o = S["E"][j][::2]; ok = c > 3; err += list(np.log2(np.maximum(o, .5) / np.maximum(c, .5))[ok]); print("   %-8s on the thing %5.0f /%5.0f lux" % (nm, o @ w, c @ w), "  single points: median |error| %.2f stop, 90%% %.2f" % (np.median(abs(np.log2(o[ok] / c[ok]))), np.quantile(abs(np.log2(o[ok] / c[ok])), .9)) if ok.any() else "")
    i += 4 * m; print("   all lamps, %d points above 3 lux: median |error| %.2f stop, 90%% %.2f, bias %+.2f" % (len(err), np.median(np.abs(err)), np.quantile(np.abs(err), .9), np.mean(err)))
