"""Independent check: signed distance (cm) from MASt3R depth points inside each fitted face to that face's plane.

    .venv/bin/python methods/objfit_probe/check_depth.py work/recon/room1/recon.npz
"""
import json, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).parent)); import fit
r = np.load(sys.argv[1]); names = [str(n)[4:] for n in r["names"]]; C0 = np.array([-R.T @ t for R, t in zip(r["R"], r["t"])]); C1 = np.array([fit.centre(n) for n in names])
a, b = C0 - C0.mean(0), C1 - C1.mean(0); U, S, Vt = np.linalg.svd(b.T @ a); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); s = np.trace(np.diag(S) @ D) / (a ** 2).sum(); Rg = U @ D @ Vt
print("new recon -> cams.json: scale %.4f, camera centre rms %.2f cm" % (s, 100 * np.sqrt((((s * a @ Rg.T) - b) ** 2).sum(1).mean())))
P = json.load(open(Path(__file__).with_name("fit_result_pass2.json" if "--pass2" in sys.argv else "fit_result.json"))); FN = ["front", "back", "left", "right", "top"]
for o, v in P.items():
    faces = fit.MODELS[o][0](v["params_keypoints_only" if "--kp" in sys.argv else "params"])[1][:5]; views = sorted({x for k in fit.KP[o].values() for x in k})
    for fi, q in enumerate(faces):
        q = np.array(q); n = np.cross(q[1] - q[0], q[3] - q[0]); n /= np.linalg.norm(n); row = {}
        for w in views:
            if n @ (fit.centre(w) - q.mean(0)) < .15 * np.linalg.norm(fit.centre(w) - q.mean(0)): continue
            d = r["depth_IMG_" + w] * s; h, wd = d.shape; K, R, t = fit.cam(w, max(h, wd)); uv = fit.proj(w, q) * max(h, wd) / fit.WORK
            m = np.zeros(d.shape, np.uint8); c = uv.mean(0); cv2.fillPoly(m, [np.round(c + (uv - c) * .85).astype(np.int32)], 1); ys, xs = np.where(m > 0)
            if len(ys) < 60: continue
            z = d[ys, xs]; X = ((np.linalg.inv(K) @ np.c_[xs, ys, np.ones(len(xs))].T) * z).T; X = (X - t) @ R; e = (X - q[0]) @ n * 100
            row[w] = f"{np.median(e):+.1f} (iqr {np.subtract(*np.percentile(e, [75, 25])):.1f})"
        if row: print(f"{o:12s} {FN[fi]:6s}", row)
