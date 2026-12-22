"""lightlab vs Cycles on the same scene. Writes the scene, runs Blender through the lock, prints the errors per face region."""
import subprocess, sys, os
import numpy as np
from lightlab import *
import headproxy, room1
W = sys.argv[1]
rm = room1.make_room()
pos, fac = np.array([-.5, 1.2, -.77]), np.array([0, 0, -1.])
h = Head(pos, fac, rm); v, vn, area, f = headproxy.mesh(5)
defs = [("tube", (.35, 2.18, -1.74), (0, 0, 1), 1.08, .03, 1350), ("lamp", (-.89, 1.06, -1.65), (0, -1, 0), .11, .11, 300),
        ("monitor", (-.15, 1.02, -1.74), (0, 0, 1), .60, .34, 160), ("ring", (.35, 1.61, -1.34), pos - np.array([.35, 1.61, -1.34]), .25, .25, 700)]
n, p, a, w, hh, lm = zip(*defs)
np.savez(W + "/in.npz", lo=room1.LO, hi=room1.HI, rho=[.75, .25, .75], blo=[b.lo for b in rm.boxes], bhi=[b.hi for b in rm.boxes], brho=[b.rho for b in rm.boxes],
         hv=pos + v @ h.M, hf=f, ln=n, lp=p, la=a, lw=w, lh=hh, llm=lm)
if "--reuse" not in sys.argv:
    subprocess.run([sys.executable, "../../roomtwin/gpulock.py", "--", "/Applications/Blender.app/Contents/MacOS/Blender", "-b", "--factory-startup", "-P", "cycles_check.py", "--", W + "/in.npz", W + "/out.npz"], check=True)
Z = np.load(W + "/out.npz"); reg = headproxy.regions(v, vn); al = []
rm = room1.make_room(); rm.rho[(rm.tag == "wall_-x")] = .75           # the Blender scene has no dark curtain
rm = Room(room1.LO, room1.HI, .75, .25, .75, rm.boxes, .25); h = Head(pos, fac, rm)
print("lux, lightlab / Cycles"); print("%-8s" % "", " ".join("%-11s" % r[:11] for r in REG), " wall+z")
for nm, pp, aa, ww, hw, l in defs:
    L = Light(nm, rect(pp, aa, *((ww, hw) if abs(np.array(aa)[1]) > .5 or True else (hw, ww)), 6), l, 5000, axis=aa)
    F = features(L, h, rm); c = Z["head_" + nm]
    cy = np.array([(c[m] * area[m]).sum() / area[m].sum() for m in reg.values()])
    s = rm.tag == "wall_+z"; mine = np.median(F["patch"][s] * np.pi / rm.rho[s]); cyw = np.median(Z["wall_" + nm])
    print("%-8s" % nm, " ".join("%4.0f /%4.0f " % (x, y) for x, y in zip(F["face"], cy)), "%4.0f /%4.0f" % (mine, cyw))
    al += [(x, y) for x, y in zip(F["face"], cy) if y > 3]
al = np.log2(np.array(al)); e = al[:, 0] - al[:, 1]
print("regions above 3 lx: median |error| %.2f stop, 90%% %.2f, bias %+.2f" % (np.median(abs(e)), np.quantile(abs(e), .9), e.mean()))
