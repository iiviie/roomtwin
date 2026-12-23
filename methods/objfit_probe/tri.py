"""Triangulate named keypoints with the metric cameras; print residuals and 1-sigma (4 px clicks)."""
import json, sys, numpy as np
from scipy.optimize import least_squares
C = {c['name'][4:]: c for c in json.load(open(__import__('pathlib').Path(__file__).resolve().parents[2] / 'outputs/room1/best/cams.json'))}
def P(n):
    c = C[n]; s = max(c['width'], c['height']) / 1536
    K = np.array(c['K']); K = np.diag([1 / s, 1 / s, 1]) @ K
    return K, np.array(c['R']), np.array(c['t'])
def proj(n, X):
    K, R, t = P(n); q = K @ (R @ X + t); return q[:2] / q[2]
def tri(obs, sig=4.0):
    A = []
    for n, (u, v) in obs.items():
        K, R, t = P(n); M = K @ np.c_[R, t]; A += [u * M[2] - M[0], v * M[2] - M[1]]
    A = np.array(A); A /= np.linalg.norm(A[:, :3], axis=1, keepdims=True)
    X = np.linalg.lstsq(A[:, :3], -A[:, 3], rcond=None)[0]
    f = lambda X: np.concatenate([(proj(n, X) - uv) / sig for n, uv in obs.items()])
    r = least_squares(f, X, loss='soft_l1'); cov = np.linalg.inv(r.jac.T @ r.jac)
    return r.x, np.sqrt(np.diag(cov)), {n: round(float(np.hypot(*(proj(n, r.x) - uv))), 1) for n, uv in obs.items()}
if __name__ == '__main__':
    kp = json.load(open(sys.argv[1])); allr = []
    for o, ks in kp.items():
        print('==', o)
        for k, obs in ks.items():
            if len(obs) < 2: continue
            X, s, res = tri(obs); allr += list(res.values())
            print(f'  {k:28s} X {np.round(X, 3)}  sig_cm {np.round(s * 100, 1)}  resid px {res}')
    print('median resid px', np.median(allr), 'p90', np.percentile(allr, 90), 'n', len(allr))
