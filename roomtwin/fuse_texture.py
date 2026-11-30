"""Photo-textured GLB for a fused mesh: view-selection texturing (one source photo per triangle).

Each triangle is assigned the input photo that sees it best (all 3 vertices visible by ray casting the fused mesh;
score = min over vertices of cos * focal / depth, i.e. projected resolution), labels are smoothed over the triangle
adjacency (Potts-style majority among near-best candidates) to avoid confetti seams, and each label becomes a glTF
primitive whose texture is the (exposure-normalised) photo and whose UVs are the vertices' projections into it.
Triangles no photo sees keep their vertex colours.  Detail = photo resolution (tex_long px), not voxel size.
"""
from __future__ import annotations
import numpy as np
from PIL import Image

from .fuse_common import project


def triangle_adjacency(F):
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    E.sort(1)
    tri = np.tile(np.arange(len(F)), 3)
    key = E[:, 0].astype(np.int64) * (F.max() + 1) + E[:, 1]
    o = np.argsort(key, kind="stable")
    k, t = key[o], tri[o]
    same = k[1:] == k[:-1]
    a, b = t[:-1][same], t[1:][same]
    return np.r_[a, b], np.r_[b, a]


def assign_labels(F, S_vert, n_iter=6, rel=0.6):
    """S_vert: (nV, nW) per-vertex view scores (0 = not visible). Returns label per face (-1 = none)."""
    Sf = S_vert[F].min(1)                      # (nF, nW)
    best = Sf.max(1)
    lab = np.where(best > 0, Sf.argmax(1), -1)
    ok_cand = Sf >= rel * best[:, None]
    ok_cand &= Sf > 0
    a, b = triangle_adjacency(F)
    nW = S_vert.shape[1]
    for _ in range(n_iter):
        votes = np.zeros((len(F), nW), np.float32)
        m = lab[b] >= 0
        np.add.at(votes, (a[m], lab[b][m]), 1.0)
        votes += 0.5 * (np.arange(nW)[None] == lab[:, None])   # inertia
        votes = np.where(ok_cand, votes + 1e-3 * Sf / np.maximum(best[:, None], 1e-9), -1)
        new = np.where(best > 0, votes.argmax(1), -1)
        if np.array_equal(new, lab):
            break
        lab = new
    return lab


def textured_glb(mesh, views, S_vert, gains, path, tex_long=3072, quality=88):
    import trimesh
    V = np.asarray(mesh.vertices); F = np.asarray(mesh.triangles)
    C = (np.asarray(mesh.vertex_colors) * 255).astype(np.uint8)
    lab = assign_labels(F, S_vert)
    scene = trimesh.Scene()
    stats = dict(faces_per_view={}, faces_untextured=int((lab < 0).sum()))
    for k, v in enumerate(views):
        fk = np.flatnonzero(lab == k)
        if not len(fk):
            continue
        sub = F[fk]
        uniq, inv = np.unique(sub, return_inverse=True)
        img = v.photo.load_rgb(max_side=tex_long).astype(np.float32)
        img = np.clip(img * np.asarray(gains[k])[None, None, :], 0, 255).astype(np.uint8)
        h, w = img.shape[:2]
        u, vv, _ = project(V[uniq], v.K_full, v.R, v.t)       # full-res continuous coords
        uv = np.c_[u / v.W_full, 1.0 - vv / v.H_full]          # trimesh: origin bottom-left
        mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(img), metallicFactor=0.0,
                                                  roughnessFactor=1.0, doubleSided=True)
        tm = trimesh.Trimesh(V[uniq], inv.reshape(-1, 3), process=False,
                             visual=trimesh.visual.TextureVisuals(uv=uv, material=mat))
        scene.add_geometry(tm, geom_name=f"tex_{v.name}")
        stats["faces_per_view"][v.name] = int(len(fk))
    fu = np.flatnonzero(lab < 0)
    if len(fu):
        sub = F[fu]
        uniq, inv = np.unique(sub, return_inverse=True)
        scene.add_geometry(trimesh.Trimesh(V[uniq], inv.reshape(-1, 3), vertex_colors=C[uniq], process=False),
                           geom_name="untextured")
    # JPEG-compress textures inside the GLB (trimesh writes PNG by default -> huge)
    _export_glb_jpeg(scene, path, quality)
    np.savez_compressed(str(path).replace(".glb", "_texlabels.npz"), labels=lab.astype(np.int16),
                        gains=np.asarray(gains, np.float32), names=np.array([v.name for v in views]))
    return stats


def _export_glb_jpeg(scene, path, quality):
    """trimesh embeds PIL images in their .format (PNG for arrays); tag them as JPEG first."""
    import io
    for g in scene.geometry.values():
        mat = getattr(g.visual, "material", None)
        img = getattr(mat, "baseColorTexture", None) if mat is not None else None
        if img is not None:
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=quality)
            buf.seek(0)
            mat.baseColorTexture = Image.open(buf)
    scene.export(str(path), file_type="glb")
