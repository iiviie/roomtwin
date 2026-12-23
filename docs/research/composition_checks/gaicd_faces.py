"""Do the placement rules predict which framing of the SAME scene people prefer?  GAICD v2: ~86 crops per photo, each with a mean
opinion score from 7 raters. For photos with one dominant face, correlate every rule term with that score WITHIN each photo.

  python gaicd_faces.py GAIC_dir yunet.onnx [out.npy]
"""
import glob, sys
import cv2, numpy as np
from scipy.stats import spearmanr

root, onnx = sys.argv[1:3]; det = cv2.FaceDetectorYN.create(onnx, "", (320, 320), .8, .3, 50); near = lambda x, t: np.minimum(abs(x - t), abs(x - (1 - t)))
G = lambda x, m, s: np.exp(-.5 * ((x - m) / s) ** 2); PHI = .381966; res = {}; picks = []; nimg = 0; rows = []
def trap(x, a, b, c, d): s = lambda t: (lambda t: t * t * (3 - 2 * t))(np.clip(t, 0, 1)); return np.minimum(s((x - a) / (b - a)), s((d - x) / (d - c)))

for a in sorted(glob.glob(f"{root}/annotations/*/*.txt")):
    im = cv2.imread(glob.glob(a.replace("annotations", "images")[:-4] + ".*")[0]); H, W = im.shape[:2]; k = 640 / max(H, W); sm = cv2.resize(im, (round(W * k), round(H * k)), interpolation=cv2.INTER_AREA)
    det.setInputSize(sm.shape[1::-1]); _, F = det.detect(sm)
    if F is None: continue
    F = sorted(F, key=lambda f: -f[2] * f[3]); f = F[0] / k; hh = 1.25 * f[3]
    if hh < .07 * H or (len(F) > 1 and F[1][2] * F[1][3] / k / k > .35 * f[2] * f[3]): continue
    A = np.loadtxt(a, ndmin=2); A = A[A[:, 4] > -2]; y0, x0, y1, x1, s = A.T
    if len(s) < 30 or s.std() < .15: continue
    ex, ey = (f[4] + f[6]) / 2, (f[5] + f[7]) / 2; eye = np.hypot(f[6] - f[4], f[7] - f[5]) + 1e-6; yaw = (f[8] - ex) / eye; top = f[1] - .25 * f[3]
    cw, ch = x1 - x0, y1 - y0; u, v = (ex - x0) / cw, (ey - y0) / ch; hr, h = (top - y0) / ch, hh / ch
    lab = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).astype(float)[..., 0]; g = np.hypot(cv2.Sobel(lab, cv2.CV_64F, 1, 0), cv2.Sobel(lab, cv2.CV_64F, 0, 1)); com = []
    for q in zip(x0 * k, y0 * k, x1 * k, y1 * k): i = [int(t) for t in q]; c = g[i[1]:i[3], i[0]:i[2]]; com.append((c.sum(0) * (np.arange(c.shape[1]) + .5)).sum() / c.sum() / c.shape[1])
    ahead = (1 - u) if yaw > 0 else u; star = .5 - np.clip(yaw / .45, -1, 1) / 6; third = np.minimum(np.hypot(near(u, 1 / 3), v - 1 / 3), 9)
    T = {"crop area (keep more of the scene)": cw * ch, "rule of thirds: nearest third point": -np.hypot(near(u, 1 / 3), near(v, 1 / 3)), "nearest vertical third line": -near(u, 1 / 3), "phi grid: nearest phi point": -np.hypot(near(u, PHI), near(v, PHI)),
         "centred horizontally": -abs(u - .5), "centred or on a third (max of both)": np.maximum(G(u, .5, .075), .9 * G(near(u, 1 / 3), 0, .06)), "facing-aware x (star)": G(u, star, .09),
         "eyes near 1/3 height": -abs(v - 1 / 3), "eye-line plateau .29-.42": trap(v, .15, .29, .42, .58), "headroom >= 2%": (hr > .02).astype(float), "headroom plateau .04-.20": trap(hr, -.05, .04, .20, .40),
         "gradient mass centred (balance)": -abs(np.array(com) - .5), "smaller head (wider shot)": -h}
    if abs(yaw) > .15: T["looking room (space ahead)"] = trap(ahead, .30, .52, .75, .95)
    T["RULE SCORE placement only"] = .40 * T["eye-line plateau .29-.42"] + .35 * np.maximum(T["facing-aware x (star)"], .85 * T["centred or on a third (max of both)"]) + .25 * trap(hr, -.05, .04, .25, .45)
    ar = np.log((cw * ch) / (W * H)); T["RULE SCORE + keep-the-scene"] = T["RULE SCORE placement only"] + .6 * (ar - ar.min()) / (np.ptp(ar) + 1e-9)
    left, right = (f[0] - x0) / cw, (x1 - f[0] - f[2]) / cw; rows.append(np.c_[np.full(len(s), nimg), np.full(len(s), "/test/" in a), u, v, hr, h, left, right, np.full(len(s), yaw), ar, com, cw / ch, x0 / W, y0 / H, cw / W, ch / H, np.full(len(s), ex / W), np.full(len(s), ey / H), s])
    nimg += 1; b = int(np.argmax(s)); picks.append((float(u[b]), float(v[b]), float(hr[b]), float(h[b]), float(yaw)))
    for n, t in T.items():
        t = np.asarray(t, float); r = spearmanr(t, s)[0] if np.ptp(t) > 1e-9 else 0.; i = int(np.argmax(t)); res.setdefault(n, []).append((r, s[i] >= np.sort(s)[-10], (s[i] - s.mean()) / s.std()))
print(f"{nimg} photos with one dominant face"); rng = np.random.default_rng(0)
for n, r in res.items():
    r = np.array(r, float); b = [r[rng.integers(0, len(r), len(r)), 0].mean() for _ in range(500)]
    print(f"{n:42s} n={len(r):4d} SRCC {r[:, 0].mean():+.3f} [{np.percentile(b, 2.5):+.2f},{np.percentile(b, 97.5):+.2f}]  its favourite is in the human top 10: {100 * r[:, 1].mean():.0f}%  gain {r[:, 2].mean():+.2f} sd")
p = np.array(picks); q = lambda c: " / ".join(f"{t:.2f}" for t in np.percentile(c, [10, 25, 50, 75, 90])); print("human favourite crop, percentiles 10/25/50/75/90")
print("  eye height v     ", q(p[:, 1])); print("  headroom         ", q(p[:, 2])); print("  |u - .5|         ", q(abs(p[:, 0] - .5))); print("  head height      ", q(p[:, 3])); t = abs(p[:, 4]) > .15; print("  space ahead (turned)", q(np.where(p[:, 4] > 0, 1 - p[:, 0], p[:, 0])[t]))
if len(sys.argv) > 3: np.save(sys.argv[3], np.concatenate(rows))  # columns: photo, is_test, u, v, headroom, head height, left, right, yaw, log area, com x, aspect, crop box x0 y0 w h and eyes x y in the photo (0..1), MOS
