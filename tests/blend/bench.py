"""Seconds and quality per frame on this machine.  Blender -b demo.blend --python bench.py -- outdir [eevee|cycles|passes ...]
Every timing is the 2nd render of a setting (the first one compiles shaders / kernels and is reported separately)."""
import bpy, sys, os, time, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))      # the repo
from roomtwin.blend import rendering as RR, buffers, passes
A = sys.argv[sys.argv.index("--") + 1:]; out = os.path.abspath(A[0]); what = A[1:] or ["eevee", "cycles", "passes"]; os.makedirs(out, exist_ok=True)
sc = bpy.context.scene; shots = sorted(bpy.data.collections["Shots"].objects, key=lambda o: o.name); R = {}


def shoot(tag, keep=False):
    f = os.path.join(out, tag + ".png"); t = time.time(); RR.still(sc, f); dt = time.time() - t
    i = bpy.data.images.load(f, check_existing=False); i.colorspace_settings.name = "Non-Color"; a = np.empty(len(i.pixels), np.float32); i.pixels.foreach_get(a); a = a.reshape(i.size[1], i.size[0], -1)[..., :3]; bpy.data.images.remove(i); return dt, a


def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)) * 255)
def say(k, **v): R[k] = v; print("BENCH", k, json.dumps(v), flush=True)


ref = {}
if "cycles" in what:
    for s in shots[:1] + shots[2:3]:
        RR.goto(sc, s, 1280); RR.settings(sc, "CYCLES", 32); t0, _ = shoot("warm")
        RR.settings(sc, "CYCLES", 512); sc.cycles.adaptive_threshold = .005; sc.cycles.denoising_quality = "HIGH"; t, ref[s.name] = shoot("ref_" + s.name[0]); say(f"cycles 512 spp ref | {s.name}", s=round(t, 1), first=round(t0, 1))
        for n, gpu in ((8, True), (16, True), (32, True), (64, True), (128, True), (64, False)):
            RR.settings(sc, "CYCLES", n); sc.cycles.denoising_use_gpu = gpu; t, a = shoot(f"cyc{n}_{'g' if gpu else 'c'}_{s.name[0]}"); say(f"cycles {n} spp, OIDN {'GPU' if gpu else 'CPU'} | {s.name}", s=round(t, 1), rmse_vs_ref=round(rmse(a, ref[s.name]), 2))
if "eevee" in what:
    for s in shots[:1] + shots[2:3]:
        RR.goto(sc, s, 1280)
        for tag, n, rt, gi in (("full", 32, 1, 1), ("full", 16, 1, 1), ("full", 64, 1, 1), ("no GI", 32, 1, 0), ("no raytracing", 32, 0, 0)):
            RR.settings(sc, "EEVEE", n); sc.eevee.use_raytracing = bool(rt); sc.eevee.use_fast_gi = bool(gi); t0, _ = shoot("tmp"); t, a = shoot(f"eev_{tag.replace(' ', '')}{n}_{s.name[0]}")
            say(f"eevee {tag} {n} | {s.name}", s=round(t, 1), first=round(t0, 1), **({"rmse_vs_cycles": round(rmse(a, ref[s.name]), 1)} if s.name in ref else {}))
if "match" in what:       # is the integrating-sphere ambient right? mean scene-linear light in EEVEE vs Cycles, and for each part
    for s in shots:
        RR.goto(sc, s, 1280); Y = {}
        for tag, eng, n in (("cycles", "CYCLES", 64), ("eevee", "EEVEE", 16)): px, w, h = RR.linear_pixels(sc, 160, eng, n); a = np.array(px).reshape(h, w, 4)[..., :3] @ [.2126, .7152, .0722]; Y[tag] = a
        c, e = Y["cycles"], Y["eevee"]; m = c < np.quantile(c, .97); say(f"match {s['rt_preset']}", mean_ratio=round(float(e[m].mean() / c[m].mean()), 2), median_ratio=round(float(np.median(e[m] / np.maximum(c[m], 1e-4))), 2), p10=round(float(np.quantile(e[m] / np.maximum(c[m], 1e-4), .1)), 2), p90=round(float(np.quantile(e[m] / np.maximum(c[m], 1e-4), .9)), 2), exposure_err_stops=round(float(np.log2(np.exp(np.log(np.maximum(e, 1e-4)).mean() - np.log(np.maximum(c, 1e-4)).mean()))), 2))
if "passes" in what:
    RR.goto(sc, shots[0], 1280)
    buffers.grid(sc, sc.camera, 32)       # builds the ray-casting tree once
    for w in (64, 96, 160):
        t = time.time(); g = buffers.grid(sc, sc.camera, w); say(f"ray-cast id+depth+normal {g['id'].shape[1]}x{g['id'].shape[0]}", ms=round(1000 * (time.time() - t)), ids=len(np.unique(g["id"])))
    for eng, w in (("CYCLES", 160), ("CYCLES", 320), ("EEVEE", 160), ("WORKBENCH", 160)):
        cr = eng == "EEVEE"; passes.render(sc, w, eng, cr); t = time.time(); p = passes.render(sc, w, eng, cr); dt = time.time() - t; d = {k: (list(v.shape) if hasattr(v, "shape") else len(v)) for k, v in p.items()}
        say(f"passes {eng} {w}", ms=round(1000 * dt), got=d, ids=len(np.unique(p["id"])) if "id" in p else None)
        if "id" in p and eng != "WORKBENCH":
            g = buffers.grid(sc, sc.camera, w, p["id"].shape[0]); same = (g["id"] == p["id"]).mean(); m = np.isfinite(g["depth"]) & (g["id"] == p["id"]) & (p["depth"] < 100); say(f"  agreement of ray-cast grid with {eng} {w}", same_id=round(float(same), 3), depth_err_mm=round(1000 * float(np.median(np.abs(g["depth"] - p["depth"])[m])), 1))
json.dump(R, open(os.path.join(out, "bench_" + "_".join(what) + ".json"), "w"), indent=1)
