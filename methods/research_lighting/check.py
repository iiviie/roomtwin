"""Checks: closed form vs samples, tube flux calibrated on the photographed walls, timings."""
import time
import numpy as np
import room1
from roomtwin.light.engine import *

t = time.time(); rm = room1.make_room(); print("room solve %.2f s, %d patches, area %.1f m2, mean rho %.2f" % (time.time() - t, len(rm.C), rm.A.sum(), (rm.rho * rm.A).sum() / rm.A.sum()))
Ls = room1.lights()
# closed form vs samples (monitor rectangle at the seat)
p, n = np.array([-.5, 1.2, -.77]), np.array([0, 0, -1.])
c = np.array([[-.45, .85, -1.74], [.15, .85, -1.74], [.15, 1.19, -1.74], [-.45, 1.19, -1.74]])
m = Ls["monitor"]; d = m.pos - p; r = np.linalg.norm(d, axis=1)
print("monitor at the seat: closed form %.2f lx, 36 samples %.2f lx" % (rect_irradiance(c, 250, p, n), (m.lm / np.pi / 36 * d[:, 2] ** 2 / r ** 4).sum()))
# tube calibration on the photometric wall medians (docs/lighting.md, results.json photometric_vs_model_by_plane_heldout, session A)
import json, os
ph = json.load(open(os.path.join(room1.ROOT, "lighting", "results.json")))
def find(o, k):
    if isinstance(o, dict):
        if k in o: yield o[k]
        for v in o.values(): yield from find(v, k)
T = next(find(ph, "photometric_vs_model_by_plane_heldout"))
med = {k: T[i]["E_photometric_median_lux"] for i, k in {"0": "wall 1", "2": "wall 2", "3": "wall 0", "6": "ceiling"}.items()}
f = dict(zip(Ls, rm.respond(list(Ls.values())) / rm.rho))                     # total lux on each patch
r = []
for k, m in med.items():
    s = (rm.tag == k) & (rm.C[:, 1] > .4)
    tube, lamp = np.median(f["tube"][s]), np.median(f["lamp"][s])
    r.append(np.log((m - lamp) / tube)); print("%-8s photo %.0f lx | model tube %.0f + lamp %.0f" % (k, m, tube, lamp))
print("tube flux that fits best: %.0f lm (spread x%.2f)" % (Ls["tube"].lm * np.exp(np.mean(r)), np.exp(np.std(r))))
print("flux landed / lamp flux before rescaling:", {k: round(float(L.landed), 2) for k, L in Ls.items()})
# timings
h = Head((-.5, 1.2, -.77), (0, 0, -1), rm)
t = time.time(); [Head((-.5, 1.2, -.77), (0, 0, -1), rm) for _ in range(20)]; a = (time.time() - t) / 20
t = time.time(); [features([Ls["tube"]], h, rm) for _ in range(20)]; b = (time.time() - t) / 20
t = time.time(); [h.direct([Ls["tube"]]) for _ in range(200)]; c = (time.time() - t) / 200
print("head placement %.1f ms, all features of one light %.1f ms, direct face light only %.2f ms" % (a * 1e3, b * 1e3, c * 1e3))
for k, L in Ls.items():
    F = features([L], h, rm); print("%-8s" % k, " ".join("%s %.1f" % (n[:9], x) for n, x in zip(REG, F["face"][0])))
