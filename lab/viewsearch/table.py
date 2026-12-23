"""python table.py results/search_heldout.json -> markdown table of the comparison"""
import json, sys
import numpy as np
R = json.load(open(sys.argv[1]))
ks = ("naive_random", "random", "mapelites", "cma", "random_refined", "ours_quick", "ours", "ours_slow", "exact", "forgiving")
ref = {s: max(np.mean(r["brute"]["refined"]), 0) for s, r in R.items()}
refb = {s: r["brute"]["refined"][0] for s, r in R.items()}
print("rooms", list(R), "| brute renders total %.0f M" % (sum(r["brute"]["feasible"] for r in R.values()) / 1e6), "| brute sec", [round(r["brute"]["sec"]) for r in R.values()], "| load", [round(r["load"]) for r in R.values()])
print("| method | time s (median, max) | best shot: gap to reference (mean, worst) | six shots, mean score: gap (mean, worst) |\n|---|---|---|---|")
def line(n, t, b, m):
    g = [refb[s] - b[s] for s in R]; h = [ref[s] - m[s] for s in R]
    print(f"| {n} | {np.median(t):.2f}, {max(t):.2f} | {np.mean(g):+.4f}, {max(g):+.4f} | {np.mean(h):+.4f}, {max(h):+.4f} |")
line("brute grid, unpolished", [r["brute"]["sec"] for r in R.values()], {s: r["brute"]["scores"][0] for s, r in R.items()}, {s: np.mean(r["brute"]["scores"]) for s, r in R.items()})
for k in ks:
    line(k, [r[k]["sec"] for r in R.values()], {s: r[k]["scores"][0] for s, r in R.items()}, {s: np.mean(r[k]["scores"]) for s, r in R.items()})
print("reference mean6", {s: round(v, 4) for s, v in ref.items()}, "best", refb)
for s, r in R.items():
    i = r["ours"]["info"]; e = r["exact"]["info"]
    h = np.array(r["brute"]["hist"]); c = h[::-1].cumsum()[::-1]
    print(s, "grid", i["grid"], "feasible", i["feasible"], "exact rendered", e["rendered"], f"{e['rendered'] / e['feasible']:.2f}", "cert(20k)", i["certified"], "renders", i["renders"], "| brute grid", r["brute"]["grid"], "feasible", r["brute"]["feasible"],
          "| brute cands >= our worst pick", int(c[int(min(r["ours"]["scores"]) * 1000)]), "naive face-in-frame", round(r["naive_face_in_frame"], 3), "stages", {k: round(v, 2) for k, v in r["ours"]["T"].items()})
print("under placement errors (mean, 10th percentile): plain", [round(np.mean([r["forgiving"][k] for r in R.values()]), 4) for k in ("plain_mean", "plain_p10")], "forgiving", [round(np.mean([r["forgiving"][k] for r in R.values()]), 4) for k in ("mean", "p10")])
