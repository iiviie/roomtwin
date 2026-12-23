"""Where do people want the eyes to be? Uses the table saved by gaicd_faces.py, keeps only crops with the whole head inside
(so 'do not cut the head' cannot explain the result), and finds the target point that best ranks crops WITHIN each photo.

  python gaicd_targets.py table.npy
"""
import sys
import numpy as np
from scipy.stats import rankdata

T = np.load(sys.argv[1]); C = dict(zip("photo test u v hr h l r yaw ar com asp x0 y0 cw ch ex ey s".split(), T.T)); ok = (C["hr"] > .015) & (C["l"] > .03) & (C["r"] > .03) & (C["v"] < .75)
groups = [i for p in np.unique(C["photo"]) if len(i := np.flatnonzero((C["photo"] == p) & ok)) >= 15 and np.ptp(C["s"][i]) > .3]
z = lambda x: (x - x.mean()) / (x.std() + 1e-12)


def resid(x, a):  # remove the 'bigger crop' effect inside one photo
    x, a = z(rankdata(x)), z(rankdata(a)); return z(x - a * (x * a).mean())


def srcc(f, sel=None, partial=False):
    out = []
    for i in groups:
        if sel is not None and not sel(i): continue
        x = f(i); a = resid(C["s"][i], C["ar"][i]) if partial else z(rankdata(C["s"][i])); b = resid(x, C["ar"][i]) if partial else z(rankdata(x)); out.append((a * b).mean() if np.ptp(x) > 1e-9 else 0.)
    return np.array(out)


ci = lambda r: "%+.3f [%+.2f, %+.2f] n=%d" % (r.mean(), *np.percentile([np.random.default_rng(k).choice(r, len(r)).mean() for k in range(400)], [2.5, 97.5]), len(r))
near = lambda x, t: np.minimum(abs(x - t), abs(1 - x - t)); P = .381966; u, v = C["u"], C["v"]; print(len(groups), "photos,", sum(map(len, groups)), "whole-head crops")
for n, f in {"nearest third point": lambda i: -np.hypot(near(u[i], 1 / 3), near(v[i], 1 / 3)), "upper third points only": lambda i: -np.hypot(near(u[i], 1 / 3), v[i] - 1 / 3), "nearest phi point": lambda i: -np.hypot(near(u[i], P), near(v[i], P)),
             "centre of the frame": lambda i: -np.hypot(u[i] - .5, v[i] - .5), "centred x, eyes at 1/3": lambda i: -np.hypot(u[i] - .5, v[i] - 1 / 3), "vertical third lines": lambda i: -near(u[i], 1 / 3), "vertical centre line": lambda i: -abs(u[i] - .5),
             "eyes at 1/3 height": lambda i: -abs(v[i] - 1 / 3), "bigger crop": lambda i: C["ar"][i], "gradient mass centred": lambda i: -abs(C["com"][i] - .5)}.items():
    print(f"{n:28s} {ci(srcc(f))}   after removing crop size: {ci(srcc(f, partial=True))}")
tr, te = (lambda i: C["test"][i[0]] == 0), (lambda i: C["test"][i[0]] == 1); A, V = np.arange(0, .31, .03), np.arange(.20, .61, .04)
turned = lambda i: abs(C["yaw"][i[0]]) > .15; front = lambda i: not turned(i)
for name, g in {"all faces": lambda i: True, "facing the lens": front, "turned": turned, "small head (h < .18)": lambda i: np.median(C["h"][i]) < .18, "large head (h >= .18)": lambda i: np.median(C["h"][i]) >= .18}.items():
    M = np.array([[srcc(lambda i: -np.hypot(near(u[i], .5 - a), v[i] - t), g, True).mean() for t in V] for a in A]); a, t = np.unravel_index(M.argmax(), M.shape)
    print(f"\n{name}: best target |u - .5| = {A[a]:.2f}, eyes at v = {V[t]:.2f}, partial SRCC {M.max():+.3f} (thirds {M[np.abs(A - .1667).argmin(), np.abs(V - .333).argmin()]:+.3f}, centred {M[0, np.abs(V - .333).argmin()]:+.3f})"); print("   by |u-.5| (best v):", " ".join(f"{x:.2f}:{m:+.2f}" for x, m in zip(A, M.max(1)))); print("   by v (best |u-.5|):", " ".join(f"{x:.2f}:{m:+.2f}" for x, m in zip(V, M.max(0))))
sg = np.sign(C["yaw"]); print("\nturned faces: person on the side AWAY from where they look (+ = looking room) vs towards it")
for a in (-.24, -.16, -.08, 0, .08, .16, .24): print(f"   offset {a:+.2f}: {ci(srcc(lambda i: -abs((u[i] - .5) * sg[i] + a), turned, True))}")

# ---- control: pretend the eyes were where they are in ANOTHER photo. If crop geometry alone caused the result, this would look the same.
ph = np.array([C["ex"][i[0]] for i in groups]), np.array([C["ey"][i[0]] for i in groups]); r0 = []
for k in range(5):
    pm = np.random.default_rng(k).permutation(len(groups)); fake = {i[0]: (ph[0][pm[j]], ph[1][pm[j]]) for j, i in enumerate(groups)}
    fu = lambda i: (fake[i[0]][0] - C["x0"][i]) / C["cw"][i]; fv = lambda i: (fake[i[0]][1] - C["y0"][i]) / C["ch"][i]
    r0.append([srcc(lambda i: -np.hypot(near(fu(i), .5 - a), fv(i) - t), None, True).mean() for a, t in ((.09, .32), (1 / 6, 1 / 3), (0, .32), (0, .5))])
print("\ncontrol with shuffled faces, partial SRCC for targets (.09,.32) (third) (0,.32) (centre):", np.round(np.mean(r0, 0), 3), " real:", np.round([srcc(lambda i: -np.hypot(near(u[i], .5 - a), v[i] - t), None, True).mean() for a, t in ((.09, .32), (1 / 6, 1 / 3), (0, .32), (0, .5))], 3))

# ---- response curves: mean opinion, in within-photo standard deviations with the crop-size effect removed
Y = np.full(len(T), np.nan)
for i in groups: Y[i] = resid(C["s"][i], C["ar"][i])
def curve(name, x, e, m):
    print("\n" + name); r = [(a, b, Y[q]) for a, b in zip(e[:-1], e[1:]) if (q := m & np.isfinite(Y) & (x >= a) & (x < b)).sum() >= 60]
    print("  " + "  ".join(f"{(a + b) / 2:.2f}:{y.mean():+.2f}" for a, b, y in r))
gv, gu = (v > .24) & (v < .42), abs(u - .5) < .12; h = C["h"]
curve("|u - .5| when eyes are at .24-.42", abs(u - .5), np.arange(0, .4, .03), gv); curve("eye height when |u - .5| < .12, head < .18", v, np.arange(.08, .72, .04), gu & (h < .18)); curve("eye height when |u - .5| < .12, head .18-.36", v, np.arange(.08, .72, .04), gu & (h >= .18) & (h < .36))
curve("eye height when |u - .5| < .12, head >= .36", v, np.arange(.08, .72, .04), gu & (h >= .36)); curve("headroom, head >= .18", C["hr"], np.arange(0, .5, .04), gu & (h >= .18)); curve("signed offset, turned faces (+ = looking room)", -(u - .5) * sg, np.arange(-.33, .34, .06), gv & (abs(C["yaw"]) > .15))

# ---- the placement part of score_ref.py on ALL crops (cut heads included), held-out test photos only
from score_ref import EYES, SHOTS, trap
def place(i):
    out = []
    for j in i:
        k = "CU" if h[j] >= .39 else "MCU" if h[j] >= .235 else "MS" if h[j] >= .14 else "WS"
        t = [.12 * trap(v[j], *EYES[k]), .10 * trap(abs(u[j] - .5), -1, -1, .17, .31)]; w = .22
        if abs(C["yaw"][j]) > .15: a = (1 - u[j]) if C["yaw"][j] > 0 else u[j]; t.append(.05 * trap(a, .18, .52, .66, .84)); w += .05
        out.append(sum(t) / w * (C["hr"][j] > (-.12 * h[j] if k == "CU" else .015)) * (min(C["l"][j], C["r"][j]) > .02))
    return np.array(out)
everyone = [np.flatnonzero(C["photo"] == p) for p in np.unique(C["photo"])]
for nm, G_ in (("train + val", [i for i in everyone if not C["test"][i[0]]]), ("test", [i for i in everyone if C["test"][i[0]]])):
    r, t5, t10, r2 = [], [], [], []
    for i in G_:
        q = place(i); m = C["s"][i]; a = z(rankdata(m)); r.append((a * z(rankdata(q))).mean()); q2 = q + .25 * (C["ar"][i] - C["ar"][i].max()); r2.append((a * z(rankdata(q2))).mean()); b = m[int(np.argmax(q2))]; t5.append(b >= np.sort(m)[-5]); t10.append(b >= np.sort(m)[-10])
    print(f"\nplacement score, {nm}: SRCC {ci(np.array(r))}; with a mild 'keep the scene' bonus {ci(np.array(r2))}; its first choice is in the human top 5: {100 * np.mean(t5):.0f}%, top 10: {100 * np.mean(t10):.0f}% (chance {500 / 86:.0f}%, {1000 / 86:.0f}%)")

for nm, m_ in (("crops shaped like 16:9 (aspect 1.55-2.0)", (C["asp"] > 1.55) & (C["asp"] < 2)), ("tall crops (aspect < .75)", C["asp"] < .75)):
    r = [(z(rankdata(C["s"][j])) * z(rankdata(place(j)))).mean() for i in everyone if len(j := i[m_[i]]) >= 12]; print(f"placement score on {nm}: SRCC {ci(np.array(r))}")

# ---- the direct question: same photo, eyes at a good height, is a crop with the person near the third line rated above a centred one?
def paired(name, A, B, sel):
    d = np.array([Y[i][A[i]].mean() - Y[i][B[i]].mean() for i in groups if sel(i) and A[i].sum() >= 3 and B[i].sum() >= 3]); print(f"{name}: {ci(d)} photos, first wins in {100 * (d > 0).mean():.0f}%") if len(d) > 9 else print(name, "too few", len(d))
o = abs(u - .5); band = (v > .24) & (v < .44); so = -(u - .5) * sg; tn = abs(C["yaw"]) > .15
print()
for nm, sel in (("all", lambda i: True), ("facing the lens", front), ("turned", turned)):
    paired(f"{nm}: near third line (.13-.20) minus centred (< .06)", band & (o > .13) & (o < .20), band & (o < .06), sel); paired(f"{nm}: in between (.06-.13) minus centred (< .06)", band & (o > .06) & (o < .13), band & (o < .06), sel); paired(f"{nm}: outside (> .22) minus near third line", band & (o > .22), band & (o > .13) & (o < .20), sel)
paired("turned: .05-.20 with looking room minus same offset without", band & (so > .05) & (so < .20), band & (so < -.05) & (so > -.20), turned); curve("|u - .5| facing the lens", o, np.arange(0, .4, .04), band & ~tn)
paired("eyes at .28-.38 minus eyes at .44-.54", (o < .17) & (v > .28) & (v < .38), (o < .17) & (v > .44) & (v < .54), lambda i: True)
