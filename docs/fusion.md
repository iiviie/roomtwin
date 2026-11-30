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

## Results

### Chosen default (`--variant default`) and before/after on the two inputs

| input | geometry | hole % | L1g | gradNCC | edgeF |
|---|---|---|---|---|---|
| `mast3r` (6 views) | raw union (input) | 13.9 | 18.4 | 0.584 | 0.657 |
| | **fused mesh** (vertex colours) | **5.6** | **12.3** | 0.705 | 0.728 |
| | **fused mesh.glb** (textured) | **5.6** | 13.2 | **0.720** | **0.771** |
| | fused points.ply | 7.5 | 13.2 | 0.710 | 0.725 |
| `best` (13 views, 2 sessions) | raw union (input) | 8.5 | 24.7 | 0.469 | 0.628 |
| | **fused mesh** | **5.2** | **18.1** | 0.553 | 0.666 |
| | **fused mesh.glb** (textured) | **5.2** | 19.4 | **0.591** | **0.722** |
| | fused points.ply | 7.2 | 22.6 | 0.482 | 0.650 |

(mean over the input views, rendered from each input camera; L1g = exposure-compensated L1 — plain L1 punishes
the deliberate cross-view exposure normalisation, e.g. IMG_7282 is rendered 22 % darker than it was shot.)
Per-view tables: `outputs/room1/<input>/fused/stats.json → eval.render_*`.
The 13-view numbers are lower across the board because session-A photos are compared with the *latest* (session-B)
state: the purifier and MacBook were moved, so in IMG_7280–7285 they are now missing / elsewhere by design
(session A views: mesh L1g 16.4, session B views: 19.5; without the session rule 14.4 / 19.7). IMG_7293's render is
visibly shifted against its photo in *every* geometry including the raw input (near-field desk at ~0.5 m) — its
camera in `best` looks off by a few cm; worth a look by whoever owns the joint reconstruction.

**Hold-out (novel view) test** on `mast3r` — fuse without one photo, render into it:

| held-out view | geometry | hole % | L1g | gradNCC | edgeF |
|---|---|---|---|---|---|
| IMG_7282 | raw union of the other 5 views | 38.1 | 31.2 | 0.493 | 0.615 |
| | fused mesh / textured | 28.3 | **27.2** / 30.1 | 0.513 / **0.525** | 0.628 / **0.662** |
| IMG_7284 | raw union of the other 5 views | 42.0 | 27.8 | 0.503 | 0.614 |
| | fused mesh / textured | 38.5 | **28.0** / 29.6 | 0.541 / **0.557** | 0.658 / **0.691** |

Large holes are regions only the held-out photo sees (e.g. the bedroom corner in IMG_7284); where geometry
exists, the fused model is sharper and better aligned from a new viewpoint than the raw cloud.

**Metric drift** (before = raw union, after = fused mesh; cm unless noted):

| check | 6-view raw | 6-view fused | 13-view raw | 13-view fused | reference |
|---|---|---|---|---|---|
| lid top above floor (purifier + lid, session-A placement) | 49.0 | 48.0 | 48.6 | — (moved in session B; removed by design) | 48.55 (spec), 48.9 / 48.5 triangulated |
| lid top offset from triangulated lid plane, flatness σ | +0.08, 0.52 | −0.93, 0.46 | +0.12, 0.43 | — | 0 |
| MacBook on desk (session B), lid top above floor | – | – | 78.90 | **78.98** (σ 0.24) | 78.86 triangulated |
| lid top-surface width × depth (session A) | 31.7 × 25.5 | 30.1 × 23.9 | 31.7 × 24.9 | — | 31.26 × 22.12 |
| desk top, front-right (lifted pixels, median of views) | 76.1 | 75.6 | 77.1 | 76.1 | 75.9 triangulated (6-view); ≈73.5 user estimate |
| desk top, back-right | 82.4 | 80.7 | 82.9 | 81.1 | 79.8 triangulated (6-view) |
| floor (|y| < 5 cm): median, robust σ, p5–p95 | 0.08, 0.59, 5.3 | 0.01, 0.16*, 5.1 | 0.01, 0.52, 4.7 | 0.02, 0.16*, 4.1 | 0 |
| walls: own-plane σ (4 main walls) | 1.8, 2.4, 1.4, 1.7 | 2.1, 2.5, 1.5, 1.5 | 0.7, 3.4, 3.9, 4.5 | 1.0, 2.9, 4.5, 3.5 | – |
| walls: offset of own plane vs raw-union plane | ≤ 0.2 | ≤ 0.9 | ≤ 0.3 | ≤ 0.4 | 0 |
| ceiling height (m) | 2.859 | 2.838 | 2.858 | 2.840 | – |

\* floor flatness is enforced by the floor prior (not an independent check for the fused model); without the prior
(`default_nofloor`) the fused floor σ is 1.4 cm / p5–p95 7.3 cm because each monocular floor keeps a slight bowl.
Wall σ includes skirting, switches and furniture within ±8 cm of the wall. No scale drift: walls stay within 1 cm of
the multi-view planes, the ceiling within 2 cm, the lid within 1 cm of its triangulation (13 views: desk lid +1 mm).
The desk back-right corner reads 1–2 cm lower than the raw input (closer to the triangulated value).

### A/B tables (6-view `mast3r`, full tables in `outputs/room1/mast3r/fused_ab/summary_round{1,2}.md`, `summary.md`)

Round 1 — depth source / alignment (no local correction, old keep rule; plain L1):

| variant | geom | hole | L1 | gradNCC | edgeF | floor σ | wall p5–95 | lid h | lid w×d | desk fr / br |
|---|---|---|---|---|---|---|---|---|---|---|
| raw union (input) | points | 13.9 | 17.0 | 0.584 | 0.657 | 0.59 | 7.3 | 49.0 | 31.7×25.5 | 76.1 / 82.4 |
| raw_mv_tsdf: MASt3R depth → TSDF, no cleaning | mesh | 29.1 | 14.7 | 0.677 | 0.701 | 1.2 | 7.9 | 47.3 | 24.1×22.4 | 75.5 / 82.1 |
| mv_tsdf: MASt3R depth, consistency-filtered | mesh | 94.3 | 25.3 | 0.480 | 0.308 | – | – | – | – | – |
| mono_scale: MoGe-2, global scale | mesh | 16.9 | 17.7 | 0.683 | 0.708 | 0.96 | 10.8 | 46.0 | 28.6×22.2 | 74.9 / 77.0 |
| mono_affine: scale + shift | mesh | 17.0 | 17.5 | 0.690 | 0.706 | 0.90 | 7.9 | 46.6 | 30.0×22.4 | 75.0 / 77.6 |
| mono_poly2: log-scale quadratic field | mesh | 15.3 | 17.5 | 0.714 | 0.713 | 1.1 | 10.1 | 45.9 | 27.9×21.4 | 75.3 / 77.8 |
| mono_poly2g: + depth exponent | mesh | 14.8 | 17.5 | 0.705 | 0.714 | 1.0 | 9.9 | 47.0 | 30.0×21.5 | 75.6 / 77.8 |
| mono_poly2_local (trusted px, σ 12) | mesh | 13.8 | 17.3 | 0.733 | 0.737 | 1.2 | 10.3 | 48.0 | 27.7×24.2 | 75.3 / 80.6 |
| depthpro_poly2 (Depth Pro instead of MoGe-2) | mesh | 15.1 | 17.3 | 0.728 | 0.715 | 0.76 | 10.7 | 48.3 | 29.0×24.1 | 75.5 / – |
| mono_poly2_local, 1 cm voxels | mesh | 13.1 | 16.9 | 0.777 | 0.761 | 1.3 | 10.5 | 48.0 | 28.6×25.1 | 75.6 / 80.6 |
| mono_poly2_local, 2 cm voxels | mesh | 15.3 | 17.5 | 0.693 | 0.709 | 1.2 | 10.1 | 48.0 | 26.7×24.6 | 75.4 / 80.5 |
| screened Poisson (depth 10) on the filtered cloud | – | ran > 12 min, then aborted inside PoissonRecon ("Failed to close loop") | | | | | | | | |

Held-out alignment residual of the global fit (MAD / p90 of |log ratio| vs trusted MASt3R pixels, mean of 6 views):
MoGe-2 scale 0.88 / 2.9 %, affine 0.78 / 2.4 %, poly1 0.67 / 2.5 %, **poly2 0.53 / 1.95 %**, poly2g 0.46 / 1.9 %;
Depth Pro scale 1.50 / 4.8 %, poly2 0.83 / 2.8 % → MoGe-2 + poly2.

Round 2 — on top of MoGe-2 + poly2 + local correction (new keep rule: occluded ≠ disagreeing; plain L1):

| variant | geom | hole | L1 | gradNCC | edgeF | floor σ | wall own σ | wall offset max | lid h | lid σ | lid w×d |
|---|---|---|---|---|---|---|---|---|---|---|---|
| conf target, σ 48→12 px | mesh | 7.7 | 17.3 | 0.730 | 0.734 | 1.3 | 1.9 | 0.87 | 48.1 | 0.43 | 29.3×23.9 |
| … edge dilation 0 | mesh | **6.2** | 17.4 | **0.735** | 0.737 | 1.4 | 1.9 | 0.90 | 48.0 | 0.48 | **30.6**×23.7 |
| … strict (≥ 1 agreeing view required) | mesh | 37.6 | 17.9 | 0.707 | 0.711 | 0.76 | 1.8 | 0.33 | 48.1 | 0.36 | 27.5×23.2 |
| … τ = 2 % | mesh | 7.8 | 17.3 | 0.730 | 0.738 | 1.3 | 1.9 | 0.86 | 48.1 | 0.49 | 29.3×24.3 |
| trusted target, σ 12 px (round-1 local) | mesh | 6.5 | 17.5 | 0.715 | 0.738 | 1.3 | 1.8 | **2.3** | 47.8 | 0.77 | 27.5×25.1 |
| no local correction | mesh | 6.6 | 17.9 | 0.709 | 0.726 | 1.2 | 1.5 | 2.7 | **45.9** | 0.19 | 27.5×21.9 |

Round 3 — final (exposure-compensated L1g added):

| variant | geom | hole | L1 | L1g | gradNCC | edgeF | floor σ | floor p5–95 | lid h | lid w×d |
|---|---|---|---|---|---|---|---|---|---|---|
| **default** (no dilation + floor prior + photo-consistent colour) | mesh | **5.6** | 17.7 | **12.3** | 0.710 | 0.731 | 0.16* | 5.1 | 48.0 | 30.1×23.9 |
| default | textured | 5.6 | 19.1 | 13.1 | 0.722 | **0.771** | | | | |
| default_nofloor | mesh | 6.2 | 17.7 | 12.2 | 0.714 | 0.731 | 1.4 | 7.3 | 48.0 | 30.6×23.7 |
| default_dil1 | mesh | 7.0 | 17.7 | 12.4 | 0.700 | 0.725 | 0.15 | 5.1 | 48.1 | 29.4×25.4 |
| default_tsdfcolor (TSDF-averaged colour, no exposure norm.) | mesh | 5.6 | 12.9 | 13.7 | 0.692 | 0.704 | | | | |
| raw_mv_tsdf | mesh | 23.7 | 14.4 | 15.9 | 0.682 | 0.705 | 1.2 | 7.0 | 47.6 | 26.4×25.7 |

What the numbers say:
- **Monocular completion is the big win** for holes (MASt3R-only TSDF: 24–29 % holes, consistency-filtered MASt3R:
  94 %; MoGe-completed: 6 %), and for sharpness (gradNCC 0.58 → 0.71–0.72, edgeF 0.66 → 0.73–0.77).
- **A global alignment is not enough for metric fidelity**: every global model left the lid 2–3 cm too low
  (MoGe places the purifier+lid ~4 % too far) and one wall doubled by 9 cm. The edge-aware local correction to
  confident MASt3R pixels brings the lid to −0.9 cm and all walls within 0.9 cm of the multi-view planes.
- **Consistency filtering**: "keep unless more views see through it" beats both "≥ 1 agreeing view" (37 % holes)
  and no filtering (lid smeared: σ 1.1 cm, w×d 26.8×26.6). Counting *occluded* as *disagreeing* (round 1) punched
  holes into walls/floors seen behind objects.
- **Colour**: best-view weighting is sharper than TSDF averaging (gradNCC 0.71 vs 0.69, L1g 12.3 vs 13.7); the
  photo-textured GLB is the sharpest (edgeF 0.77) — detail is photo resolution, not voxel size. 1 cm voxels help the
  vertex-coloured mesh but not the textured one (1.4 M triangles vs 0.68 M), so 1.5 cm stays.

### Looking at the renders

`outputs/room1/<input>/fused/renders/<view>.jpg` (photo | raw | mesh | textured | points; holes magenta). Compared
with the raw union: the white walls and ceiling are now continuous surfaces (raw: 16-px block grid with holes),
the lid is a clean flat plate (raw: block-holed, speckled), no doubled walls, no floaters, the floor is one plane.
Remaining defects, honestly:
- thin structures (ceiling fan, ring light, the plastic desk chair, cables) are mostly lost — TSDF at 1.5 cm with
  surfaces seen from both sides cancels them, and depth-edge removal eats them; they survive in `points.ply`;
- view-dependent effects are baked in (the tube light's reflection on the glossy floor, the lid's sheen), and
  texture seams between photos with different white balance show as mottling on white walls;
- regions no photo sees stay open (behind/under furniture, the corridor through the door);
- moved objects (13 views): the session-A purifier/MacBook spot shows the floor where session B saw it and a small
  unseen patch where the purifier stood.

### Reproduce

```bash
python3 roomtwin/gpulock.py -- .venv/bin/python -m roomtwin.fuse outputs/room1/best          # -> best/fused/
python3 roomtwin/gpulock.py -- .venv/bin/python -m roomtwin.fuse outputs/room1/mast3r        # 6-view
python3 roomtwin/gpulock.py -- .venv/bin/python -m roomtwin.fuse_ab outputs/room1/mast3r default default_nofloor ...
python3 roomtwin/gpulock.py -- envs/monodepth/bin/python methods/monodepth/run.py --model moge2   # 13-view mono depth
```
6 views: ~65 s fusion (+ ~2 min self-checks); 13 views: ~105 s.
