"""Research probe: place a mesh of unknown scale/pose (generated or library) in the metric room by maximising silhouette IoU (CMA-ES).

    envs/objgen/bin/python methods/objfit_probe/fit_mesh.py mesh.glb out.json VIEW=mask.png [VIEW=mask.png ...] --at x,z --size 0.6 [--iso]
Parameters: x, z, yaw, sx, sy, sz (feet on the floor, y = 0). Prints IoU per view; the mesh is decimated by vertex clustering for speed.
"""
import argparse, json, sys, time
from pathlib import Path
import cma, cv2, numpy as np, trimesh
sys.path.insert(0, str(Path(__file__).parent)); ARGV, sys.argv = sys.argv, sys.argv[:1]; import fit; sys.argv = ARGV
ap = argparse.ArgumentParser(); ap.add_argument("mesh"); ap.add_argument("out"); ap.add_argument("masks", nargs="+"); ap.add_argument("--at", required=True); ap.add_argument("--size", type=float, required=True); ap.add_argument("--iso", action="store_true"); ap.add_argument("--px", type=int, default=384)
a = ap.parse_args(); t0 = time.time(); m = trimesh.load(a.mesh, force="mesh")
parts = trimesh.graph.connected_components(m.face_adjacency, min_len=1); big = max(map(len, parts))
if big > .5 * len(m.faces): m.update_faces(np.isin(np.arange(len(m.faces)), np.concatenate([p for p in parts if len(p) > .02 * big]))); m.remove_unreferenced_vertices()    # drop floaters of generated meshes
V = np.asarray(m.vertices, float); lo, hi = V.min(0), V.max(0); V = (V - [(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2]) / max(hi[0] - lo[0], hi[2] - lo[2])
k = np.unique(np.floor(V / .035).astype(int), axis=0, return_inverse=True)[1].ravel(); n = k.max() + 1; P = np.stack([np.bincount(k, V[:, i], n) for i in range(3)], 1) / np.bincount(k, minlength=n)[:, None]
F = np.unique(np.sort(k[m.faces], 1), axis=0); F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2])]; s = a.px / fit.WORK; T = {}
for x in a.masks:
    v, f = x.split("="); M = cv2.imread(f, 0) > 127; T[v] = cv2.resize(M.astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
X0 = [float(q) for q in a.at.split(",")]
def world(p): x, z, yaw, lx, ly, lz = p; c, si = np.cos(yaw), np.sin(yaw); Q = P * np.exp([lx, ly, lz]) * a.size; return np.c_[x + c * Q[:, 0] + si * Q[:, 2], Q[:, 1], z - si * Q[:, 0] + c * Q[:, 2]]
def full(q): q = np.asarray(q, float); return np.r_[X0[0] + q[0] * .1, X0[1] + q[1] * .1, q[2] * .3, (np.repeat(q[3], 3) if a.iso else q[3:6]) * .1]
def ious(p):
    W = world(p); r = {}
    for v, M in T.items():
        uv = (fit.proj(v, W) * s * 16).round().astype(np.int32); im = np.zeros(M.shape, np.uint8)
        for f in F: cv2.fillConvexPoly(im, uv[f], 1, cv2.LINE_8, 4)
        r[v] = float((im & M).sum() / max(1, (im | M).sum()))
    return r
cost = lambda q: 1 - np.mean(list(ious(full(q)).values())) + .002 * float(np.sum(np.square(q[3:])))
D = 4 if a.iso else 6; starts = sorted((cost([0, 0, y / .3] + [0] * (D - 3)), y) for y in np.arange(16) * np.pi / 8)[:4]; res = []
for c, y in starts:
    es = cma.CMAEvolutionStrategy([0, 0, y / .3] + [0] * (D - 3), .8, {"popsize": 12, "maxiter": 45, "seed": 1, "verbose": -9}); es.optimize(cost); res.append((es.result.fbest, y, es.result.xbest))
f, y, q = min(res, key=lambda r: r[0]); p = full(q); I = ious(p); size = np.ptp(P * np.exp(p[3:]) * a.size, axis=0)
print(f"{Path(a.mesh).stem}: IoU {({k: round(v, 3) for k, v in I.items()})}; x {p[0]:.3f} z {p[1]:.3f} yaw {np.degrees(p[2]) % 360:.0f} deg; size w {size[0]:.2f} h {size[1]:.2f} d {size[2]:.2f} m; axis scales {np.round(np.exp(p[3:]), 2)}; {len(F)} faces, {time.time() - t0:.0f} s; costs of starts {[round(r[0], 3) for r in res]}")
json.dump({"mesh": Path(a.mesh).name, "iou": I, "x": p[0], "z": p[1], "yaw": p[2], "scale": (np.exp(p[3:]) * a.size).tolist(), "size_m": size.tolist()}, open(a.out, "w"), indent=1)
