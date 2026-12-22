"""(1) ms per candidate view for an ID+depth buffer of a ~25-box room, by method, resolution and thread count.
    python bench_render.py [--out results/render.json]"""
import argparse, json, platform, time
import numpy as np, numba as nb
from rooms import make_room
from render import *
from framing import half_tans, LENSES, ASPECTS


def random_cams(room, n, rng, landscape=True):
    """eye-level-ish cameras inside the room looking anywhere"""
    q = room.rects[0]
    out = []
    while len(out) < n:
        x, z, y = rng.uniform(q[0] + .15, q[2] - .15), rng.uniform(q[1] + .15, q[3] - .15), rng.uniform(.5, 2.)
        b = room.boxes[2:]
        dx, dz = x - b[:, 0], z - b[:, 2]
        if ((abs(b[:, 6] * dx - b[:, 7] * dz) < b[:, 3] + .05) & (abs(b[:, 7] * dx + b[:, 6] * dz) < b[:, 5] + .05) & (abs(y - b[:, 1]) < b[:, 4] + .05)).any():
            continue
        tu, tv = half_tans(rng.choice(LENSES), 16 / 9 if landscape else rng.choice(ASPECTS))
        out.append([x, y, z, rng.uniform(-np.pi, np.pi), rng.uniform(-.35, .2), tu, tv])
    return np.array(out, np.float32)


def best_of(f, k=5):
    ts = []
    for _ in range(k):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return min(ts), float(np.median(ts))


def agree(a, b):
    """share of pixels with the same id, and median relative depth error where equal"""
    same = a[0] == b[0]
    return float(same.mean()), float(np.median(np.abs(a[1][same] / np.maximum(b[1][same], 1e-6) - 1)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/render.json"); a = ap.parse_args()
    rng = np.random.default_rng(0)
    rooms = [make_room(s) for s in range(4)]
    res = dict(machine=platform.platform(), cpu_threads=nb.get_num_threads(), boxes=[r.n for r in rooms], rows=[])
    for (W, H) in ((48, 27), (96, 54), (128, 72), (160, 90)):
        cams = [random_cams(r, 256, rng) for r in rooms]
        # correctness against embree
        ag = {}
        for r, C in zip(rooms, cams):
            E = Embree(r.boxes)
            for c in C[:24]:
                ref = E.render(c, W, H)
                for name, f in (("numpy", lambda: numpy_slab(r.boxes, c, W, H)), ("slab", None), ("slab_cull", None), ("raster", None)):
                    if name == "numpy": g = f()
                    else:
                        g = (np.empty((H, W), np.int32), np.empty((H, W), np.float32))
                        if name == "raster": raster_into(r.boxes, c, *g)
                        else: slab_into(r.boxes, c, *g, name == "slab_cull")
                    ag.setdefault(name, []).append(agree(g, ref))
        print(W, H, {k: tuple(np.round([np.mean([x[0] for x in v]), np.min([x[0] for x in v]), np.max([x[1] for x in v])], 5)) for k, v in ag.items()})

        def row(method, threads, sec, med, n, note=""):
            res["rows"].append(dict(method=method, w=W, h=H, threads=threads, ms_per_view=sec / n * 1e3, ms_median=med / n * 1e3, note=note,
                                    id_agreement=float(np.mean([x[0] for x in ag[method]])) if method in ag else None))
            print(f"  {W}x{H} {method:10s} thr {threads}: {sec / n * 1e3:.4f} ms  (median {med / n * 1e3:.4f}) {note}", flush=True)

        n = 4 * 16
        row("numpy", 1, *best_of(lambda: [numpy_slab(r.boxes, c, W, H) for r, C in zip(rooms, cams) for c in C[:16]], 3), n)
        E = [Embree(r.boxes) for r in rooms]
        row("embree", 1, *best_of(lambda: [e.render(c, W, H) for e, C in zip(E, cams) for c in C[:16]], 3), n, f"{E[0].ntri} triangles, incl. building rays in numpy")
        o, d = rays(cams[0][0], W, H)
        row("embree_core", 1, *best_of(lambda: [E[0].scene.run(o, d, query="INTERSECT", output=True) for _ in range(16)], 3), 16, "scene.run only")
        big = [Embree(r.boxes, 5) for r in rooms[:1]]
        row("embree_big", 1, *best_of(lambda: [big[0].scene.run(o, d, query="INTERSECT", output=True) for _ in range(16)], 3), 16, f"scene.run only, {big[0].ntri} triangles")
        for m, name in ((0, "slab"), (1, "slab_cull"), (2, "raster")):
            for th in (1, 4, 8):
                nb.set_num_threads(th)
                batch(rooms[0].boxes, cams[0], W, H, m)
                row(name, th, *best_of(lambda: [batch(r.boxes, C, W, H, m) for r, C in zip(rooms, cams)], 7), 4 * 256)
        nb.set_num_threads(8)
        try:
            tiles = (16, 16)
            G = GLAtlas(W, H, tiles)
            G.set_boxes(rooms[0].boxes)
            idg, izg = G.render(cams[0])
            ids, iz = np.empty((H, W), np.int32), np.empty((H, W), np.float32)
            s = []
            for i in range(256):
                raster_into(rooms[0].boxes, cams[0][i], ids, iz)
                s.append(agree((idg[i].astype(int), izg[i]), (ids, iz)))
            ag["gl_atlas"] = s
            row("gl_atlas", 1, *best_of(lambda: G.render(cams[0]), 9), 256, f"GPU, {tiles[0]}x{tiles[1]} tiles incl. read-back; agreement vs raster")
        except Exception as e:
            print("GL failed:", repr(e))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
