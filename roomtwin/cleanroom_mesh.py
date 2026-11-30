"""Clean-room furniture geometry: the fused TSDF mesh minus the room planes, cleaned for a browser viewer.

Steps (each switchable for the A/B, see VARIANTS):
 1. crop  - drop faces that ARE the room shell: near a wall/floor/ceiling plane *and* parallel to it (an object's
            side face touching a wall or the floor is kept, so furniture stays grounded - the old 6 cm isotropic
            crop left everything floating 6 cm above the floor), everything outside the room polygon / above the
            ceiling (corridor, balcony).
 2. components - drop connected pieces smaller than `min_tris` faces or `min_diag` metres (floaters).
 3. holes  - close small holes (<= `hole_edges` boundary edges) so silhouettes are not shredded.
 4. smooth - feature-preserving two-step smoothing (normals first, then positions; keeps creases).
 5. snap   - optional: large planar patches (desk top, wardrobe doors, mattress) found by RANSAC on the mesh are
            flattened onto their plane (vertices within `snap_tol` only -> the metric frame cannot move more than that).
 6. decimate - quadric edge collapse to <= `target_tris` (planar-quadric, boundary preserving).
Geometry stays in the metric frame (no rescaling / re-centring at any step).
"""
from __future__ import annotations

import time

import numpy as np

VARIANTS = {
    "raw6cm": dict(crop="iso", margin=0.06, min_tris=0, min_diag=0.0, hole_edges=0, smooth=0, snap=False, target_tris=0),
    "clean": dict(crop="aware", min_tris=400, min_diag=0.08, hole_edges=80, smooth=2, snap=False, target_tris=250_000),
    "clean_snap": dict(crop="aware", min_tris=400, min_diag=0.08, hole_edges=80, smooth=2, snap=True, target_tris=250_000),
}


def log(*a):
    print("[cleanroom.mesh]", *a, flush=True)


def shell_face_mask(V, F, surfs, geo, wall_band=0.08, wall_any=0.025, floor_band=0.035, floor_any=0.012,
                    ceil_band=0.08, par_cos=0.75):
    """True for faces that belong to the room shell (or lie outside the room)."""
    from roomtwin import shell_texture as st
    c = V[F].mean(1)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area = np.linalg.norm(n, axis=1) / 2
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    drop = np.zeros(len(F), bool)
    bands = {}
    H = geo["H"]
    for s in surfs:
        dist = c @ s["n"] + s["d"]                    # > 0 inside the room
        par = np.abs(n @ s["n"]) > par_cos
        if s["kind"] == "wall":
            u = (c - s["O"]) @ s["U"]
            inl = (u > -0.05) & (u < s["Lu"] + 0.05)
            band = wall_band
            # where does the fused mesh itself put this wall? (white walls: the shell and the fused depth can
            # disagree by up to ~10 cm, docs/shell.md) -> widen the band to the fused wall's offset + 5 cm
            cand = inl & par & (dist > -0.05) & (dist < 0.30)
            if cand.sum() > 500:
                hist, e = np.histogram(dist[cand], bins=np.arange(-0.05, 0.305, 0.01), weights=area[cand])
                pk = (e[np.argmax(hist)] + 0.005)
                band = float(np.clip(pk + 0.05, wall_band, 0.20))
            bands[s["name"]] = round(band, 3)
            drop |= inl & (((dist < band) & par) | (dist < wall_any))
        elif s["kind"] == "floor":
            drop |= ((dist < floor_band) & par) | (dist < floor_any)
        else:
            drop |= ((dist < ceil_band) & par) | (dist < 0.03)
    ea, eb = np.array(geo["frame"]["ea"]), np.array(geo["frame"]["eb"])
    inside = st.points_in_poly(np.c_[c @ ea, c @ eb], np.array(geo["polygon_ab"]))
    drop |= ~inside | (c[:, 1] > H)
    shell_face_mask.bands = bands
    return drop


def iso_crop_mask(V, F, surfs, geo, margin):
    """Same rule as shell.crop_furniture (isotropic margin), on arrays."""
    from roomtwin import shell_texture as st
    c = V[F].mean(1)
    keep = np.ones(len(F), bool)
    for s in surfs:
        dist = c @ s["n"] + s["d"]
        near = np.abs(dist) < margin
        if s["kind"] == "wall":
            u = (c - s["O"]) @ s["U"]
            near &= (u > -margin) & (u < s["Lu"] + margin)
        keep &= ~near
    ea, eb = np.array(geo["frame"]["ea"]), np.array(geo["frame"]["eb"])
    keep &= st.points_in_poly(np.c_[c @ ea, c @ eb], np.array(geo["polygon_ab"])) & (c[:, 1] > 0) & (c[:, 1] < geo["H"])
    return ~keep


def snap_planes(V, F, tol=0.015, min_verts=1200, max_planes=15, ang_deg=20, seed=0):
    """Flatten big planar patches: RANSAC planes on the vertices, keep inliers whose normal agrees, take the
    largest spatially connected cluster, project those vertices onto the plane. Returns V', info."""
    import open3d as o3d
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    m.compute_vertex_normals()
    N = np.asarray(m.vertex_normals)
    V2 = V.copy()
    free = np.ones(len(V), bool)
    info = []
    rng_state = np.random.get_state()
    np.random.seed(seed)
    o3d.utility.random.seed(seed)
    for _ in range(max_planes * 3):
        idx = np.where(free)[0]
        if len(idx) < min_verts or len(info) >= max_planes:
            break
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(V[idx]))
        (a, b, c_, d), inl = pc.segment_plane(tol * 0.6, 3, 400)
        nrm = np.array([a, b, c_])
        inl = idx[np.asarray(inl)]
        ok = inl[np.abs(N[inl] @ nrm) > np.cos(np.radians(ang_deg))]
        if len(ok) < min_verts:
            free[inl] = False
            continue
        # largest connected cluster (2.5 cm DBSCAN) so separate coplanar objects are not merged
        lab = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(V[ok])).cluster_dbscan(0.025, 8))
        if lab.max() < 0:
            free[inl] = False
            continue
        big = np.bincount(lab[lab >= 0]).argmax()
        sel = ok[lab == big]
        free[inl] = False
        if len(sel) < min_verts:
            continue
        # refit on the cluster (least squares), then project
        P = V[sel]
        ctr = P.mean(0)
        _, _, vt = np.linalg.svd(P - ctr, full_matrices=False)
        nn = vt[2]
        dist = (V[sel] - ctr) @ nn
        mv = np.abs(dist) <= tol
        V2[sel[mv]] -= dist[mv, None] * nn[None]
        ext = np.ptp((P - ctr) @ vt[:2].T, axis=0)
        info.append(dict(n_verts=int(mv.sum()), normal=np.round(nn, 3).tolist(), centre=np.round(ctr, 3).tolist(),
                         extent_m=np.round(ext, 2).tolist(), rms_before_m=round(float(np.sqrt((dist[mv] ** 2).mean())), 4)))
    np.random.set_state(rng_state)
    return V2, info


def clean_furniture(mesh_path, surfs, geo, cfg):
    import pymeshlab
    import trimesh
    t0 = time.time()
    m = trimesh.load(mesh_path, process=False)
    V = np.asarray(m.vertices, np.float64)
    F = np.asarray(m.faces, np.int64)
    info = dict(src=str(mesh_path), faces_in=int(len(F)))
    drop = iso_crop_mask(V, F, surfs, geo, cfg["margin"]) if cfg["crop"] == "iso" else shell_face_mask(V, F, surfs, geo)
    F = F[~drop]
    info["faces_after_crop"] = int(len(F))
    info["wall_bands_m"] = getattr(shell_face_mask, "bands", None) if cfg["crop"] != "iso" else cfg["margin"]
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=V, face_matrix=F.astype(np.int32)))
    ms.meshing_remove_unreferenced_vertices()
    ms.meshing_remove_duplicate_vertices()
    ms.meshing_remove_null_faces()
    if cfg["min_tris"]:
        ms.meshing_remove_connected_component_by_face_number(mincomponentsize=int(cfg["min_tris"]))
    if cfg["min_diag"]:
        ms.meshing_remove_connected_component_by_diameter(mincomponentdiag=pymeshlab.PureValue(cfg["min_diag"]))
    ms.meshing_remove_unreferenced_vertices()
    info["faces_after_components"] = int(ms.current_mesh().face_number())
    if cfg["hole_edges"]:
        ms.meshing_repair_non_manifold_edges()
        ms.meshing_repair_non_manifold_vertices()
        try:
            ms.meshing_close_holes(maxholesize=int(cfg["hole_edges"]), newfaceselected=False, selfintersection=False)
        except Exception as e:  # pymeshlab refuses on residual non-manifold configurations
            info["close_holes_error"] = str(e)[:200]
    if cfg["smooth"]:
        ms.apply_coord_two_steps_smoothing(stepsmoothnum=int(cfg["smooth"]), normalthr=60.0, stepnormalnum=20,
                                           stepfitnum=20)
    if cfg["target_tris"] and ms.current_mesh().face_number() > cfg["target_tris"]:
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(cfg["target_tris"]), qualitythr=0.4,
                                                    preserveboundary=True, boundaryweight=2.0, preservenormal=True,
                                                    optimalplacement=True, planarquadric=True, autoclean=True)
    ms.meshing_remove_unreferenced_vertices()
    ms.meshing_repair_non_manifold_edges()
    cm = ms.current_mesh()
    V2, F2 = cm.vertex_matrix().astype(np.float64), cm.face_matrix().astype(np.int64)
    if cfg["snap"]:
        V2, sinfo = snap_planes(V2, F2)
        info["snapped_planes"] = sinfo
    # drop degenerate faces left by the steps above
    a = np.linalg.norm(np.cross(V2[F2[:, 1]] - V2[F2[:, 0]], V2[F2[:, 2]] - V2[F2[:, 0]]), axis=1)
    F2 = F2[a > 1e-10]
    info.update(faces_out=int(len(F2)), verts_out=int(len(V2)), seconds=round(time.time() - t0, 1),
                bbox=[np.round(V2.min(0), 3).tolist(), np.round(V2.max(0), 3).tolist()])
    log(f"{info['faces_in']} -> crop {info['faces_after_crop']} -> components {info['faces_after_components']} "
        f"-> {info['faces_out']} faces ({info['seconds']} s)")
    return V2, F2, info
