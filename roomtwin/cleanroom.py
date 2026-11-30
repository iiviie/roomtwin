"""Clean-room model: room planes with seamless photo textures + cleaned, atlas-textured furniture, one GLB.

python3 roomtwin/gpulock.py -- envs/cleanroom/bin/python -m roomtwin.cleanroom outputs/room1/best \
    [--out outputs/room1/best/cleanroom] [--furn clean|clean_snap|raw6cm] [--blend multiband|softblend|hard] \
    [--fill lama|smooth|smooth_grain] [--texel 0.004] [--atlas 4096]

Inputs (all in the metric frame of <method_dir>, nothing is rescaled): <method_dir>/shell/shell.json (planes,
polygon, openings), the fused mesh (default <method_dir>/fused_ab/default_nosession/mesh.ply = session-A state of
the moved objects, the canonical state also used by methods/splat), cams.json + the photos.
Outputs: scene.glb (nodes floor / ceiling / wall<i> / *_door4* single-sided towards the room, furniture
double-sided), textures/<surface>.jpg + <surface>_seen.png (255 = photographed, 0 = filled) +
<surface>_filled_by.txt, furniture_atlas.jpg + furniture_atlas_seen.png, stats.json, previews/.
See docs/cleanroom.md.
"""
from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from roomtwin import shell_texture as st
from roomtwin.cleanroom_common import REPO, load_cams, SESSION_B, VIEW_PRIOR, FAR_BANDS
from roomtwin import cleanroom_mesh as cm
from roomtwin import cleanroom_tex as ct

LAMA_PATH = REPO / "third_party" / "lama" / "big-lama.pt"


def log(*a):
    print("[cleanroom]", *a, flush=True)


def load_geo(md):
    geo = json.loads((Path(md) / "shell" / "shell.json").read_text())
    for o in geo.get("openings", []):
        o.setdefault("y1_model", o["y1"])
    return geo


def backdrop_surfaces(geo, depth=1.2):
    """Short 'corridor' box behind every cut door: floor, ceiling at door height+, two side walls and an end wall,
    all facing the room-side viewer, so looking through the door shows a closed, photo-textured space instead of
    the void. Depth beyond the door is a modelling choice (not measured) and is flagged in stats.json.
    Named wall_door<i>_* / floor_door<i> / ceiling_door<i> so the viewer treats them like the shell (single-sided,
    x-ray cut-away, ceiling toggle) - otherwise their outsides block the dollhouse view."""
    out = []
    UP = np.array([0.0, 1.0, 0.0])
    for o in geo.get("openings", []):
        if o.get("kind") != "door" or not o.get("cut", True):
            continue
        w = geo["walls"][o["wall"]]
        A, B = np.array(w["A3"]), np.array(w["B3"])
        U = (B - A) / np.linalg.norm(B - A)
        n = np.array(w["n3"])            # into the room
        out_dir = -n
        s0, s1, y1 = o["s0"], o["s1"], o["y1_model"]
        P0 = A + s0 * U                   # door-left bottom (on the wall plane)
        Wd = s1 - s0
        Hc = min(geo["H"], y1 + 0.35)
        nm = f"door{o['wall']}"
        # end wall (faces the room: normal = n)
        E0 = P0 + out_dir * depth
        out.append(dict(name=f"wall_{nm}_end", kind="wall", O=E0, U=U, V=UP.copy(), Lu=Wd, Lv=Hc, n=n.copy(),
                        poly=np.array([[0, 0], [Wd, 0], [Wd, Hc], [0, Hc]]), holes=[]))
        # side walls: left one faces +U, right one faces -U
        out.append(dict(name=f"wall_{nm}_left", kind="wall", O=P0 + out_dir * depth, U=-out_dir, V=UP.copy(), Lu=depth, Lv=Hc,
                        n=U.copy(), poly=np.array([[0, 0], [depth, 0], [depth, Hc], [0, Hc]]), holes=[]))
        out.append(dict(name=f"wall_{nm}_right", kind="wall", O=P0 + Wd * U, U=out_dir, V=UP.copy(), Lu=depth, Lv=Hc,
                        n=-U.copy(), poly=np.array([[0, 0], [depth, 0], [depth, Hc], [0, Hc]]), holes=[]))
        # floor and ceiling of the box (texture frame: U along the door, V outward)
        out.append(dict(name=f"floor_{nm}", kind="floor", O=P0, U=U, V=out_dir, Lu=Wd, Lv=depth, n=UP.copy(),
                        poly=np.array([[0, 0], [Wd, 0], [Wd, depth], [0, depth]]), holes=[]))
        out.append(dict(name=f"ceiling_{nm}", kind="ceiling", O=P0 + Hc * UP, U=U, V=out_dir, Lu=Wd, Lv=depth, n=-UP,
                        poly=np.array([[0, 0], [Wd, 0], [Wd, depth], [0, depth]]), holes=[]))
    for s in out:
        s["d"] = float(-s["n"] @ s["O"])
        s["backdrop"] = True
    return out


def moved_region(md, radius=0.32, ymax=0.62):
    """Points on the objects that moved between the sessions (purifier + MacBook at the session-A spot): a
    cylinder around the triangulated lid centre. Only session-A photos may colour them."""
    T = json.loads((Path(md) / "metric_transform.json").read_text())
    c = np.array(T["rulers"]["purifier"]["center_metric"])
    return lambda X: (np.hypot(X[:, 0] - c[0], X[:, 2] - c[2]) < radius) & (X[:, 1] < ymax)


def surface_mesh(s):
    if s.get("backdrop"):
        P = s["poly"]
        V = s["O"] + P[:, :1] * s["U"] + P[:, 1:2] * s["V"]
        F = np.array([[0, 1, 2], [0, 2, 3]])
        UV = np.c_[P[:, 0] / s["Lu"], P[:, 1] / s["Lv"]]
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        flip = fn @ s["n"] < 0
        F[flip] = F[flip][:, ::-1]
        return V, F, UV
    return st.surface_mesh(s)


def in_surface(s, uv):
    if s.get("backdrop"):
        return (uv[:, 0] >= 0) & (uv[:, 0] <= s["Lu"]) & (uv[:, 1] >= 0) & (uv[:, 1] <= s["Lv"])
    return st.in_surface(s, uv)


def texel_grid(s, texel):
    W = max(int(np.ceil(s["Lu"] / texel)), 2)
    Ht = max(int(np.ceil(s["Lv"] / texel)), 2)
    u = (np.arange(W) + 0.5) * s["Lu"] / W
    v = s["Lv"] - (np.arange(Ht) + 0.5) * s["Lv"] / Ht   # row 0 = top (v = Lv)
    uu, vv = np.meshgrid(u, v)
    X = s["O"] + uu[..., None] * s["U"] + vv[..., None] * s["V"]
    inside = in_surface(s, np.c_[uu.ravel(), vv.ravel()]).reshape(uu.shape)
    return X, inside


def texture_planes(cams, zb, surfs, texel, blend, fill, gains, out_dir, cache=None, reuse=False):
    """cache: directory for the pre-fill textures (npz per surface); reuse=True loads them and only re-fills."""
    textures, seen, info = {}, {}, {}
    names = [c.name for c in cams]
    wall_med = None
    for s in sorted(surfs, key=lambda s: (s.get("backdrop", False), s["kind"] != "wall")):
        t0 = time.time()
        X, inside = texel_grid(s, texel)
        h, w = inside.shape
        cf = Path(cache) / f"{s['name']}.npz" if cache else None
        if reuse and cf is not None and cf.exists():
            z = np.load(cf)
            tex, obs, labels, nrej = z["tex"].astype(np.float32), z["obs"], z["labels"], int(z["nrej"])
            tex, obs, labels = _fill_and_store(s, tex, obs, labels, inside, fill, wall_med, out_dir, textures, seen,
                                               info, names, texel, nrej, t0)
            if s["kind"] == "wall" and not s.get("backdrop") and obs.sum() > 1000 and wall_med is None:
                wall_med = np.median(tex[obs], 0)
            continue
        Xf = X.reshape(-1, 3)
        N = np.tile(s["n"], (len(Xf), 1))
        smp = ct.sample_points(cams, zb, Xf + N * 0.003, N)
        for sm in smp:
            if sm is not None:
                sm["vis"] &= inside.ravel()
                sm["score"] = np.where(sm["vis"], sm["score"], 0)
        nrej = ct.consensus(smp, gains, thr=45.0)
        if not any(sm is not None and sm["vis"].any() for sm in smp):
            labels = np.full((h, w), -1)
            obs = np.zeros((h, w), bool)
            c = wall_med if wall_med is not None else np.array([200.0, 195, 185])
            tex = np.ones((h, w, 3), np.float32) * c
        else:
            pen = ct.specular_penalty(smp, gains, (h, w)) if s["kind"] == "floor" else None
            dev = ct.median_deviation(smp, gains, (h, w))
            labels = ct.graphcut_labels(smp, (h, w), pen, dev=dev)
            tex, obs = ct.composite_plane(smp, gains, inside, labels, texel, mode=blend)
        del smp
        if cf is not None:
            cf.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cf, tex=tex.astype(np.float16), obs=obs, labels=labels.astype(np.int16), nrej=nrej)
        tex, obs, labels = _fill_and_store(s, tex, obs, labels, inside, fill, wall_med, out_dir, textures, seen, info,
                                           names, texel, nrej, t0)
        if s["kind"] == "wall" and not s.get("backdrop") and obs.sum() > 1000 and wall_med is None:
            wall_med = np.median(tex[obs], 0)
    return textures, seen, info


def _fill_and_store(s, tex, obs, labels, inside, fill, wall_med, out_dir, textures, seen, info, names, texel, nrej, t0):
    h, w = inside.shape
    if True:
        if not obs.any():
            c = wall_med if wall_med is not None else np.array([200.0, 195, 185])
            tex = np.ones((h, w, 3), np.float32) * c
        if fill != "none" and obs.any():
            # the outermost texels of every observed region are the least reliable (furniture colour bleeding past
            # the fused silhouettes, vignetted image borders): re-synthesise a 4-texel (1.6 cm) rim as well, so the
            # fill does not extend dark fringes into the wall
            from scipy.ndimage import binary_erosion
            obs = obs & binary_erosion(obs | ~inside, iterations=4)
        hole = inside & ~obs
        method = "none"
        if hole.any():
            if fill == "lama" and obs.sum() > 0.02 * inside.sum():
                tex = ct.lama_inpaint(tex, hole, LAMA_PATH)
                method = "lama"
            elif fill == "smooth_grain":
                tex = ct.grain_like(tex, obs, hole)
                method = "smooth_fill+grain"
            else:
                method = "smooth_fill"
        # outside the polygon (L-shaped floor/ceiling texture rectangle): neutral, never rendered
        img = np.clip(tex + 0.5, 0, 255).astype(np.uint8)
        textures[s["name"]] = img
        seen[s["name"]] = np.where(obs, 255, 0).astype(np.uint8)
        Image.fromarray(img).save(out_dir / "textures" / f"{s['name']}.jpg", quality=90)
        Image.fromarray(seen[s["name"]]).save(out_dir / "textures" / f"{s['name']}_seen.png")
        used = np.unique(labels[labels >= 0])
        info[s["name"]] = dict(texels=[w, h], texel_m=texel, observed_frac=round(float(obs[inside].mean()), 4),
                               filled_frac=round(float(hole[inside].mean()), 4), fill_method=method,
                               consensus_rejected=nrej, views_used={names[k]: int((labels == k).sum()) for k in used},
                               backdrop=bool(s.get("backdrop", False)), seconds=round(time.time() - t0, 1))
        log(f"{s['name']}: {w}x{h}, observed {obs[inside].mean():.0%}, fill {method}, {time.time() - t0:.0f} s")
    return tex, obs, labels


def export_scene(surfs, textures, furn, path, quality=90):
    import trimesh
    scene = trimesh.Scene()
    for s in surfs:
        V, F, UV = surface_mesh(s)
        buf = io.BytesIO()
        Image.fromarray(textures[s["name"]]).save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        mat = trimesh.visual.material.PBRMaterial(name=s["name"], baseColorTexture=Image.open(buf), metallicFactor=0.0,
                                                  roughnessFactor=1.0, doubleSided=False)
        m = trimesh.Trimesh(V, F, process=False, visual=trimesh.visual.TextureVisuals(uv=UV, material=mat))
        scene.add_geometry(m, node_name=s["name"], geom_name=s["name"])
    if furn is not None:
        V, F, UV, tex = furn
        buf = io.BytesIO()
        Image.fromarray(tex).save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        mat = trimesh.visual.material.PBRMaterial(name="furniture", baseColorTexture=Image.open(buf), metallicFactor=0.0,
                                                  roughnessFactor=1.0, doubleSided=True)
        m = trimesh.Trimesh(V, F, process=False, visual=trimesh.visual.TextureVisuals(uv=UV, material=mat))
        scene.add_geometry(m, node_name="furniture", geom_name="furniture")
    path.write_bytes(scene.export(file_type="glb"))
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method_dir", nargs="?", default="outputs/room1/best")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fused", default=None, help="fused mesh .ply (default fused_ab/default_nosession/mesh.ply)")
    ap.add_argument("--furn", default="clean", choices=sorted(cm.VARIANTS))
    ap.add_argument("--blend", default="multiband", choices=["multiband", "softblend", "hard"])
    ap.add_argument("--fill", default="lama", choices=["lama", "smooth", "smooth_grain"])
    ap.add_argument("--texel", type=float, default=0.004)
    ap.add_argument("--atlas", type=int, default=4096)
    ap.add_argument("--no-backdrop", action="store_true")
    ap.add_argument("--reuse-furniture", action="store_true", help="reuse <out>/work/furniture_<furn>_<atlas>.npz")
    ap.add_argument("--reuse-planes", action="store_true", help="reuse the pre-fill plane textures (only re-fill)")
    ap.add_argument("--cache", default=None, help="work dir for caches (default <out>/work)")
    a = ap.parse_args(argv)
    md = Path(a.method_dir)
    out = Path(a.out) if a.out else md / "cleanroom"
    (out / "textures").mkdir(parents=True, exist_ok=True)
    work = Path(a.cache) if a.cache else out / "work"
    work.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    timing = {}
    geo = load_geo(md)
    surfs = st.build_surfaces(geo)
    if not a.no_backdrop:
        surfs += backdrop_surfaces(geo)
    cams = load_cams(md)
    names = [c.name for c in cams]
    fused = Path(a.fused) if a.fused else md / "fused_ab" / "default_nosession" / "mesh.ply"
    if not fused.exists():
        fused = md / "fused" / "mesh.ply"
    # 1. furniture geometry
    t0 = time.time()
    fcache = work / f"furniture_{a.furn}_{a.atlas}.npz"
    if a.reuse_furniture and fcache.exists():
        z = np.load(fcache, allow_pickle=True)
        FV, FF, finfo = z["V"], z["F"], json.loads(str(z["info"]))
        log(f"reusing {fcache}")
    else:
        FV, FF, finfo = cm.clean_furniture(fused, surfs[: len(st.build_surfaces(geo))], geo, cm.VARIANTS[a.furn])
    timing["furniture_geometry_s"] = round(time.time() - t0, 1)
    # 2. z-buffers of the model in every photo
    t0 = time.time()
    shell_parts = [(s["name"],) + surface_mesh(s)[:2] for s in surfs]
    zb = ct.ZBuffers(cams, shell_parts, (FV, FF))
    timing["zbuffers_s"] = round(time.time() - t0, 1)
    # 3. exposure gains from a coarse pass over the room planes
    t0 = time.time()
    coarse = []
    for s in surfs:
        if s.get("backdrop"):
            continue
        X, inside = texel_grid(s, 0.02)
        Xf = X.reshape(-1, 3)[inside.ravel()]
        N = np.tile(s["n"], (len(Xf), 1))
        coarse.append(ct.sample_points(cams, zb, Xf + N * 0.003, N, max_side=1024))
    gains, pairs = ct.solve_gains(coarse, names)
    del coarse
    timing["gains_s"] = round(time.time() - t0, 1)
    log("gains: " + ", ".join(f"{n} {np.round(g, 2).tolist()}" for n, g in zip(names, gains)))
    # 4. planes
    t0 = time.time()
    textures, seen, pinfo = texture_planes(cams, zb, surfs, a.texel, a.blend, a.fill, gains, out,
                                           cache=work / f"planes_{a.blend}_{a.texel}", reuse=a.reuse_planes)
    timing["planes_s"] = round(time.time() - t0, 1)
    # 5. furniture atlas
    t0 = time.time()
    if a.reuse_furniture and fcache.exists() and "UV" in np.load(fcache, allow_pickle=True).files:
        z = np.load(fcache, allow_pickle=True)
        V2, F2, UV, ftex = z["V2"], z["F2"], z["UV"], z["tex"]
        fbinfo = json.loads(str(z["bake"]))
    else:
        vmap, F2, UV, nch = ct.uv_atlas(FV, FF, a.atlas)
        V2 = FV[vmap]
        ftex, fobs, fused_m, fbinfo = ct.bake_furniture(cams, zb, V2, F2, UV, gains, res=a.atlas,
                                                         moved_fn=moved_region(md))
        fbinfo["charts"] = int(nch)
        Image.fromarray(np.where(fobs, 255, 0).astype(np.uint8)).save(out / "textures" / "furniture_atlas_seen.png")
        np.savez_compressed(fcache, V=FV, F=FF, info=json.dumps(finfo), V2=V2, F2=F2, UV=UV, tex=ftex,
                            bake=json.dumps(fbinfo))
    Image.fromarray(ftex).save(out / "textures" / "furniture_atlas.jpg", quality=90)
    timing["furniture_texture_s"] = round(time.time() - t0, 1)
    # 6. export
    t0 = time.time()
    path = export_scene(surfs, textures, (V2, F2, UV, ftex), out / "scene.glb")
    timing["export_s"] = round(time.time() - t0, 1)
    timing["total_s"] = round(time.time() - t_all, 1)
    stats = dict(
        method_dir=str(md), fused_mesh=str(fused), config=vars(a), frame="metric (metres), floor y=0, +y up; same as "
        "cams.json / metric.ply / shell.json; no rescaling anywhere",
        moved_objects="session A state (MacBook on the purifier at the origin); session-B views textured where they agree",
        view_prior=VIEW_PRIOR, ignored_bands=FAR_BANDS, session_b=sorted(SESSION_B),
        gains={n: np.round(g, 4).tolist() for n, g in zip(names, gains)}, gain_pairs=len(pairs),
        furniture_geometry=finfo, furniture_texture=fbinfo, surfaces=pinfo,
        filled_regions_note="texels no photo saw are synthesised (fill_method per surface) and marked 0 in "
                            "textures/<surface>_seen.png; *_door4* surfaces (behind the door) are a modelled "
                            "1.2 m corridor box, not measured",
        glb=dict(path=str(path), bytes=path.stat().st_size,
                 triangles=int(len(F2) + sum(len(surface_mesh(s)[1]) for s in surfs))),
        timing=timing)
    try:
        from roomtwin.cleanroom_eval import metric_checks
        stats["metric_checks"] = dict(
            this=metric_checks(path, md),
            reference_input_fused_mesh=metric_checks(str(fused).replace(".ply", ".glb"), md)
            if Path(str(fused).replace(".ply", ".glb")).exists() else None,
            note="same measurement code on both; shell planes (walls, floor, ceiling) are taken unchanged from "
                 "shell/shell.json")
    except Exception as e:   # pragma: no cover
        stats["metric_checks"] = dict(error=str(e)[:300])
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    log(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB), total {timing['total_s']} s")


if __name__ == "__main__":
    main()
