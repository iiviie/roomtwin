# Fusion: from per-view depth maps to a clean, coloured, metric room model

`python -m roomtwin.fuse <method_dir> [--out <method_dir>/fused/] [--variant default] [--set key=value ...]`

writes, in the metric Y-up frame of `<method_dir>/metric_transform.json` (metres, floor y = 0):

| file | what |
|---|---|
| `fused/mesh.glb` | **photo-textured mesh** (each triangle textured from the one photo that sees it best; ~3k px textures) — the lifelike model |
| `fused/mesh.ply` | same mesh with per-vertex colours (best-view blend) |
| `fused/points.ply` | clean point cloud: surviving depth pixels, one per 5 mm voxel (best view's colour), within 3 cm of the mesh; float32 xyz + uchar rgb (three.js `PLYLoader`) |
| `fused/stats.json` | config, per-view filtering / alignment stats, timings, and the self-check results (`eval`) |
| `fused/renders/<view>.jpg` | photo vs raw input vs mesh (vertex colours) vs textured mesh vs points, rendered from each input camera (holes = magenta) |

Modules: `roomtwin/fuse.py` (pipeline + CLI), `fuse_mono.py` (monocular completion), `fuse_texture.py`
(textured GLB), `fuse_eval.py` (render-vs-photo + metric checks, also `python -m roomtwin.fuse_eval <method_dir>`),
`fuse_ab.py` (A/B runner → `<method_dir>/fused_ab/<variant>/` + `summary.md`). Wrap runs in `roomtwin/gpulock.py`.

## The problem

The input is a raw union of per-view MASt3R point maps (`metric.ply`): MASt3R's dense depth is densified from
sparse anchors on a 16-px grid, so every surface carries block artefacts, the lid has 16-px holes (41–43 % of lid
pixels off by >10 % in IMG_7283/7284), white walls and the ceiling are low-confidence or missing, overlapping views
disagree by 1–3 cm (doubled / thick surfaces), and depth discontinuities leave flying pixels.

## Pipeline (default)

1. **Depth source = monocular depth, made metric by the multi-view depth.** MoGe-2 (run with the EXIF field of
   view, all 13 photos, `outputs/room1/monodepth_moge2`) gives smooth, complete walls and sharp object edges.
   Per view it is aligned to the method's depth in two steps:
   - global robust fit (IRLS-Huber) of a 2nd-order polynomial log-scale field `log d_mv = f(u,v) + log d_mono` on
     trusted pixels (MASt3R conf > 1.5 and consistent with ≥ 1 other view);
   - **edge-aware local correction**: the remaining log-ratio to the confident MASt3R depth is spread with a
     cross-bilateral filter (bilateral grid over log mono depth, σ = 3 % in depth; spatial σ 48 px then 12 px at
     1024 px), fading to zero where no multi-view support is near. This fixes *local* monocular biases that a
     global fit cannot (MoGe put the MacBook lid 4–5 % too far in every view → the fused lid was 3 cm too low; a
     white wall seen by IMG_7283/7284 was −5.8 / +3.6 cm off → doubled wall), while the 16-px MASt3R blocks are
     averaged away, and it also works where MASt3R has holes (the correction is carried along the surface).
   - **floor prior**: pixels that are already within 3 cm of the floor plane (y = 0, fitted on the multi-view
     reconstruction by `roomtwin.scale`) and face up get the ray/floor-plane depth as their correction target, so
     the floor from every view lands on the same plane (no stacked floor layers). (This makes the floor-flatness
     check non-independent for the fused model; it is reported anyway.)
2. **Per-pixel cleaning**: depth-discontinuity (flying pixel) removal (> 3 % jump to a neighbour), grazing-angle
   removal (cos < 0.12).
3. **Multi-view geometric consistency**: every pixel is reprojected into every other view; *agree* if
   `|z − D_j| / D_j < τ + local depth step of D_j` (τ = 3 %), *violate* if the other view sees **through** it
   (`z < D_j (1 − tol)`). A pixel is kept if `violate ≤ agree` (points no other view can judge — out of view or
   occluded everywhere — are kept: this is what completes walls seen once). **Capture sessions** (EXIF time gap
   > 20 min) are respected: a point is removed if a *later* session looks through it and no later view agrees —
   the latest state of moved objects wins (purifier / MacBook / chair moved between session A and B).
4. **TSDF fusion** at 1.5 cm voxels (truncation 6 cm) → marching cubes. Open3D 0.20 arm64's
   `ScalableTSDFVolume` and `VoxelBlockGrid` return *empty* meshes (verified on a synthetic plane), so the volume is
   tiled with `UniformTSDFVolume` blocks (160³ voxels, sharing their boundary voxel plane → seamless after vertex
   merging; empty tiles skipped). 6 views: ~10 s.
5. **Cleanup**: connected components < 2000 triangles dropped (floaters).
6. **Colour**: per vertex, the views that (a) see it by ray casting the fused mesh and (b) *themselves observed*
   that surface (their own fused-in depth agrees) are blended with weights `(cos · f / z)^4` (sharpest, most frontal
   view dominates) from 2048-px photos after per-view, per-channel exposure gains solved on shared vertices.
   Check (b) removes ghost textures at occlusion borders and of objects that moved between sessions.
   `mesh.glb`: each triangle takes the best such photo (labels smoothed over the triangle adjacency to avoid
   confetti seams), UVs = projection into that photo, textures = exposure-normalised photos (3072 px, JPEG).
7. **points.ply**: surviving pixels, voxel-deduplicated at 5 mm keeping the best-scoring view, within 3 cm of the mesh.

## How it is scored

All checks are in `roomtwin/fuse_eval.py` and land in `stats.json` → `eval`.

- **Render vs photo** from every input camera at 480×640: `hole%` (no geometry), `L1` (mean |RGB diff|, 0–255),
  `gradNCC` (correlation of gradient magnitudes: sharpness + alignment), `edgeF` (Canny edges matched within 2 px).
  The raw union is rendered as 6 mm splats, the clean cloud as 4 mm splats, the mesh by ray casting.
  Rendering into the input views flatters the raw union (its colours are exactly those pixels), so the
  **hold-out test** matters more: fuse without one photo and render into it (`--set holdout=IMG_7282`); the raw
  baseline then is the union of the other views' raw depth pixels.
- **Metric drift** (same reference planes / pixels for every geometry): floor (|y| < 5 cm: median, robust σ,
  p5–p95), 4 main walls (found on the raw union; per wall the geometry's own robust plane: σ about it and its
  offset from the reference), lid (surface inside the triangulated lid rectangle: height, offset from the triangulated
  plane, top-surface width/depth), desk-top heights (the `measurements.yaml` pixels lifted onto the geometry from each
  listed view, median), ceiling height.

RESULTS_PLACEHOLDER
