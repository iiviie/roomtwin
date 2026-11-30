# Clean-room model (`roomtwin/cleanroom*.py`)

A "clean room" version of room1 for planning camera angles in the browser viewer: the room's walls, floor and
ceiling are clean planes with seamless photo textures, the furniture is the fused mesh, cleaned and re-textured
into one atlas, and the few places no photo saw are filled so nothing is black from any camera inside the room.
Everything stays in the metric frame of `outputs/room1/best` (metres, floor y = 0, +y up), no step rescales or
moves geometry.

```bash
# build (run through the lock; ~3.5 min on the M1 Pro: 2.3 min without LaMa, + ~1.2 min of CPU LaMa)
python3 roomtwin/gpulock.py -- envs/cleanroom/bin/python -m roomtwin.cleanroom outputs/room1/best \
    --out outputs/room1/best/cleanroom          # defaults: --furn clean --blend multiband --fill lama
# A/B batch used for the tables below
python3 roomtwin/gpulock.py -- bash methods/cleanroom/ab_batch.sh
# render + score any GLBs from the 13 photo poses and 12 novel poses
envs/cleanroom/bin/python -m roomtwin.cleanroom_eval outputs/room1/best \
    --model current=outputs/room1/best/shell/scene.glb --model clean=outputs/room1/best/cleanroom/scene.glb \
    --out outputs/room1/compare/cleanroom --tag final
```

Viewer: `http://127.0.0.1:8770/viewer/?ply=outputs/room1/best/metric.ply&rep=scene&scene=outputs/room1/best/cleanroom/scene.glb`

Environment `envs/cleanroom` (uv venv, Python 3.12): numpy, scipy, opencv-python, pillow, trimesh, open3d 0.20,
torch 2.15 (MPS), xatlas, pymeshlab, PyMaxflow, scikit-image, simple-lama-inpainting (`--no-deps`; only its
model URL is used). Third-party: `third_party/lama/big-lama.pt` = LaMa big-lama TorchScript export from the
simple-lama-inpainting GitHub release v0.1.0 (sha256 `7ba7aa7a…6b4c`). Licences: LaMa (Suvorov et al., Samsung
AI) Apache-2.0; simple-lama-inpainting Apache-2.0; xatlas MIT; PyMeshLab GPL-3.0 (used as a tool, not
redistributed); PyMaxflow GPL-3.0 (same); Open3D MIT; trimesh MIT.

## Outputs (`outputs/room1/best/cleanroom/`, local only except `stats.json`)

| file | what |
|---|---|
| `scene.glb` | 9.2 MB, 243k triangles. Nodes `floor`, `ceiling`, `wall0..5` (single-sided, facing into the room, as the viewer expects), `wall_door4_end/left/right`, `floor_door4`, `ceiling_door4` (a modelled 1.2 m hallway box behind the door, named like the shell so the viewer's x-ray / ceiling toggle handle it), `furniture` (double-sided, one 4096² atlas) |
| `textures/<surface>.jpg`, `textures/<surface>_seen.png` | plane textures; `_seen` = 255 where a photo saw the texel, 0 where it was synthesised (the honest "inpainted" mask) |
| `textures/furniture_atlas.jpg`, `_seen.png` | furniture atlas and its observed mask |
| `stats.json` | config, gains, per-surface observed / filled fractions and fill method, furniture cleaning counts, metric checks, timings |
| `previews/` | renders from the novel poses |
| `ab/<variant>/` | A/B variants (same layout) |

## Method

Inputs: the shell's planes (`shell/shell.json`: 6 Manhattan walls, floor y = 0, ceiling 2.858 m, the
hallway door cut in wall 4), the fused TSDF mesh, `cams.json` and the 13 photos.

**Which state of the moved objects.** Session B moved the purifier and the MacBook. `fused/mesh.ply` keeps the
*latest* state (the purifier is gone; its spot on the floor was an unseen hole). The clean room uses
`fused_ab/default_nosession/mesh.ply` instead, i.e. the session-A state (MacBook on the purifier at the origin,
the canonical state methods/splat uses too, and the one the 0.485 m lid check refers to). Texels on the
purifier + lid (a 32 cm cylinder around the triangulated lid centre, below 62 cm) may only be coloured by
session-A photos. IMG_7293's camera is a few cm off (docs/fusion.md), so its top 30 % (the session-B purifier
spot) is ignored and the rest gets a 0.15 prior weight.

1. **Furniture geometry** (`cleanroom_mesh.py`, variant `clean`). The old scene cropped everything within 6 cm
   of any shell plane, so every object floated 6 cm above the floor and lost its bottom (the wardrobe plinth,
   desk legs, the purifier's base). Now a face is dropped only if it *is* the shell: near a plane **and parallel
   to it** (walls: within 8 cm — widened automatically if the fused mesh puts a wall further out —, floor 3.5 cm,
   ceiling 8 cm), or within 1.2–2.5 cm of it whatever its normal, or outside the room polygon / above the ceiling
   (corridor, balcony). Then: connected components < 400 faces or < 8 cm across dropped (floaters), holes ≤ 80
   boundary edges closed, two-step (normal-then-position, crease-preserving) smoothing × 2, quadric decimation to
   ≤ 250k faces (planar quadrics, boundary preserved). 698k → 247k after the crop → 243k faces, 3 s.
   Planar snapping (RANSAC patches flattened onto their plane, `clean_snap`) was tried: it found only 3 patches
   (wardrobe front, a desk side) with 2–4 mm RMS, i.e. nothing visible to fix, so it is off.
2. **Z-buffers of the model.** Each photo gets a z-buffer of (room planes + door backdrop + cleaned furniture),
   ray cast with Open3D/Embree at 1536 px. A surface point is *seen* by a photo when its depth matches the
   z-buffer (2 cm + 1 %). The z-buffer also gives each pixel's distance to the nearest depth discontinuity; a view
   seeing a point within ~14 px of an object silhouette is down-weighted (the fused silhouettes are only good to
   1–2 cm, and best-view texturing otherwise paints the edge of the desk onto the wall behind it). The old shell
   used a 5 cm voxel occupancy for this, which is why its textures had blocky shadows of the furniture.
3. **Exposure.** Per-view, per-channel gains from a coarse 2 cm pass over all planes (log-space least squares on
   pairwise median ratios; mean log gain 0). IMG_7282 ×0.74, session B desk close-ups ×1.15–1.2, IMG_7290
   (lamp-lit) R×1.49 / B×0.98.
4. **Room planes** (4 mm texels; walls 284–1246 × 715, floor/ceiling 1246 × 782). Per texel and view: colour from
   the 3072 px photo, visibility from the z-buffer, score = px-per-metre × cos × image-border feather ×
   silhouette feather × view prior. Where ≥ 3 views see a texel, views > 45 RGB units from the per-texel median
   are dropped. A label (which photo) per texel by **alpha-expansion graph cut** (PyMaxflow, Potts λ = 0.35, on a
   2 cm grid): data cost = 1 − score/best + distance to the per-texel median colour (/60, so photo-consistent
   views win — thin objects the mesh lacks appear in only some views) + on the floor a **specular penalty**
   (3 × relative brightness above the median / the darker view, beyond 12 %: the tube light's reflection is only
   in some views). The labelled photos are then combined by **Laplacian multi-band blending** (6–7 levels: below
   ~25 cm the photos are averaged over the seams, so exposure / white-balance steps disappear; fine detail comes
   from the one labelled photo, so it stays sharp).
5. **Unseen texels.** The outer 1.6 cm rim of every observed region is treated as unseen too (it carries most of
   the colour bleeding), then everything unseen is filled — A/B: `smooth` (σ 35 cm normalised-convolution colour,
   the shell's old fill), `smooth_grain` (+ wall-grain noise with the observed high-pass statistics), `lama`
   (LaMa big-lama at ≤ 1024 px on the plane's orthorectified texture, pasted back into the hole only; CPU — on
   MPS the process aborted twice under the shared-GPU memory pressure, CPU never failed). The fill is recorded
   per texel in `textures/<surface>_seen.png` and per surface in `stats.json` (`filled_frac`, `fill_method`).
6. **Door backdrop.** The door to the hallway (wall 4, 0.81 m) opened onto the void. Behind it there is now a
   modelled 1.2 m deep box (floor, end wall, two sides, ceiling at door height + 35 cm), textured from the photos
   that look through the door (IMG_7283 etc.: hallway floor tiles, the far wall) and filled for the rest. Its depth
   is an assumption, flagged in `stats.json`; nothing in the room itself depends on it.
7. **Furniture texture.** xatlas UV atlas (11.7k charts, 82 % chart utilisation, 60 % of a 4096² atlas covered
   → ~1.3 mm texels), each atlas texel → 3D point (ray cast of the UV-space mesh), the same per-view scoring
   (front or back side, whichever a view sees), consensus (> 60 RGB from the median dropped), gains, and a sharp
   best-view blend (weights (score/best)^6). Texels no photo saw (≈ 5 %) and the chart gutters get a push-pull
   fill from the neighbouring texels, so no chart edge or unseen underside renders black.
8. **Export.** One GLB: `floor`, `ceiling`, `wall<i>` (single-sided, facing the room; the viewer's x-ray/
   dollhouse mode keys on these names), `wall_door4_*` / `floor_door4` / `ceiling_door4` (first named
   `backdrop_*`: the viewer made them double-sided and their outside blocked the dollhouse view), `furniture`
   (double-sided), JPEG textures.


## A/B

Evaluation: `roomtwin/cleanroom_eval.py` ray-casts any GLB exactly as the viewer shows it (unlit base colour,
single-sided shell, 2× supersampled) from the 13 photo poses (480 × 640 / 640 × 480) and 12 novel poses at 26 mm,
16:9 (8 from the room centre at 1.2–1.6 m towards each wall and corner + the 4 named previews of
`methods/splat/evaluate.py`). PSNR / SSIM (grey) are computed against the photo on the pixels the model covers;
`hole %` = no surface hit; `synth %` = covered pixels whose texel was never photographed (from the `_seen` /
`_mask` textures; the current scene's vertex-coloured furniture has no such mask and is left out of its number,
the clean room's includes furniture). Contact sheets: `outputs/room1/compare/cleanroom/` (local only):
`final_sheet_photo.jpg`, `final_sheet_novel.jpg`, `views/final_*.jpg`, the A/B sheets `views/ab_*.jpg`.

Caveats on the photo-pose numbers: every model is compared with photos it was textured from, exposure-normalised
textures are penalised against the raw photo, and the session-A photos show the purifier spot as it was then
(all models now use session A, the current scene does not), so treat them as a sanity check; the novel views
and looking at the renders decide.

**Room planes: blending × fill** (furniture `clean` in all; means over the 13 photo poses)

| variant | PSNR | SSIM | holes photo / novel | looks (novel views) |
|---|---|---|---|---|
| current `shell/scene.glb` | 16.90 | 0.626 | 1.1 % / 4.1 % | magenta door void, blocky furniture shadows and grey blotches on walls / floor, furniture floats and is chopped |
| hard labels (graph cut, no blend) + LaMa | 18.29 | 0.676 | 0 / 0 | visible exposure steps along label seams on the walls |
| soft best-view blend (p = 6, 3 cm) + LaMa | 18.28 | 0.684 | 0 / 0 | seams softened but white-balance patches remain on the white walls |
| **multi-band + LaMa (published)** | 18.36 | 0.685 | 0 / 0 | cleanest walls; filled areas read as plain wall / hallway, no outlines |
| multi-band + smooth fill | 18.43 | 0.687 | 0 / 0 | every seen/unseen border is a visible outline; the hallway is a brown smear |
| multi-band + smooth fill + grain | 18.41 | 0.684 | 0 / 0 | same outlines, grain does not hide them |

The fills hardly move the photo-pose numbers (photos mostly see observed texels) but decide the novel views:
LaMa continues the wall's shading, the skirting line, the hallway floor tiles, and leaves no patch outlines;
the smooth fill shows a crisp outline around every photographed region. No objects were hallucinated by LaMa in
any of the 25 renders I looked at (plain walls stay plain; it does extend fairy-light wires and cracks a little).
SD-inpainting was not tried: the unseen areas are plain paint / floor / hallway, LaMa already fills them
plausibly, and a diffusion model is exactly the thing that would invent objects.

**Furniture**

| variant | faces | PSNR | SSIM | looks |
|---|---|---|---|---|
| old crop (isotropic 6 cm) + new texturing (`raw6cm`) | 237k | 18.35 | 0.680 | objects float ~6 cm (wardrobe plinth, desk legs, purifier base gone), small floaters |
| **normal-aware crop + components + holes + smoothing + decimation (`clean`)** | 243k | 18.36 | 0.685 | grounded, no floaters; silhouettes still TSDF-ragged in places |

**Per photo pose** (current → clean, PSNR / SSIM): IMG_7280 17.5/0.65 → 21.7/0.78, 7281 18.7/0.69 → 22.0/0.77,
7282 14.2/0.60 → 15.4/0.71, 7283 19.2/0.70 → 20.9/0.73, 7284 17.5/0.69 → 18.7/0.71, 7285 17.4/0.68 → 19.8/0.74,
7287 17.3/0.63 → 18.0/0.71, 7288 17.3/0.63 → 18.0/0.71, 7289 17.4/0.63 → 18.7/0.68, 7290 14.8/0.53 → 14.3/0.54,
7291 16.4/0.61 → 18.8/0.69, 7292 17.6/0.68 → 18.3/0.73, 7293 14.3/0.43 → 14.0/0.39 (7290 is lamp-lit and
gain-normalised; 7293's camera is off, as in every geometry). Synthesised pixels: photo poses 5.6 % (current
shell alone 23.7 %), novel poses 19.4 % (current 32.4 %); the door / hallway views are 60–70 % synthesised in
both models — nobody photographed that side of the room.

Runtime (fresh, `mb_lama`): furniture cleaning 3 s, z-buffers 4 s, gains 4 s, planes ~25 s (+ ~70 s CPU LaMa),
xatlas 42 s, atlas bake 60 s, export 1 s. Peak RSS 3.0 GB. Viewer: the 9.2 MB GLB is fetched in ~0.2 s from the
local server and the scene shows ~2 s after page load (`242,679 triangles · 9 walls`); frame rate could not be
measured (the browser pane was hidden, so requestAnimationFrame was throttled), but 243k triangles and
~16 textures (largest 4096²) is a light load for three.js (the current `fused/mesh.glb` is 685k triangles with
13 × 3072² textures).

## Metric checks

Same code (`cleanroom_eval.metric_checks`) on every GLB; stored in `stats.json → metric_checks`.

| check | current scene.glb | input fused mesh (session A) | **clean room** | reference |
|---|---|---|---|---|
| ceiling height | 2.8577 m | – | **2.8577 m** (same plane) | shell: 2.858 m ± 0.5 cm |
| floor | y = 0 | – | **y = 0** | metric frame |
| room size (wall planes) | 3.85 × 3.13 m | – | **identical** (taken from shell.json) | |
| MacBook lid top on the purifier | – (purifier removed in that mesh) | 0.4706 m | **0.4711 m** | 0.4851 m triangulated, 0.4855 m spec |
| MacBook lid top on the desk | 0.7884 m | 0.7885 m | **0.7895 m** | 0.7886 m triangulated |
| desk top (mode, 4–30 cm around the desk MacBook) | 0.775 m | 0.773 m | **0.779 m** | 0.735 ± 0.03 m user estimate; 0.76–0.80 triangulated corners |

Nothing is rescaled; the clean-up moves surfaces by millimetres (smoothing / decimation: +0.5 mm on the lid,
+1 mm on the desk MacBook, +5 mm on the cluttered desk-top mode). The lid on the purifier is 1.4 cm low in the
13-view session-A fused mesh already (0.4706 m in its input); the clean room inherits that, it does not cause it
(in the 6-view fusion the same lid reads 0.480 m, docs/fusion.md).

## Honest verdict and limits

Looking at all 13 photo-pose and 12 novel-pose renders side by side with the current `scene.glb`:

- **Would a person call it clean and usable?** For the room itself, yes: from every novel pose the walls, floor
  and ceiling are continuous, evenly exposed surfaces with the real wall marks, sticky notes, switch boards,
  skirting, tube light, window and wood floor where they were photographed, and plain matching paint / floor
  where they were not; no black or magenta anywhere (0 % holes in all 25 views vs 4 % before; the door is now a
  short hallway instead of a void); the wardrobe, desk, chairs, mattress, suitcase and bean bag sit on the floor
  with photo-sharp textures. The current scene, by comparison, has blocky grey "shadow" patches on every wall,
  chopped/floating furniture and the magenta door.
- **What still looks wrong (honest list):**
  - Thin objects are still missing as geometry (ring light + tripod, ceiling fan, chair legs, cables). Where every
    photo saw them in front of the same wall patch they are *painted onto* that surface: the ring light is a dark
    ring on the tube-light wall, the fan is a flat decal on the ceiling, tripod legs / chair shadows are streaks on
    the floor near the desk. From the photo positions this is invisible; from elsewhere it is a visible decal.
  - The purifier + MacBook (session-A state) are a rough white box with a grey lid: the fused geometry of that spot
    is coarse and only 6 photos see it.
  - Furniture silhouettes are still TSDF-ragged in places (desk underside, chair, bean bag, door leaf edges); the
    wardrobe mirror shows its baked reflection.
  - Filled regions are plausible but invented: behind/under furniture, the upper walls nobody photographed (the
    door wall and mattress wall are ~58 % filled), half the ceiling, and the whole hallway box beyond what was seen
    through the door. `textures/*_seen.png` marks every such texel; the hallway depth (1.2 m) is assumed.
  - White walls carry a few low-frequency tone steps where LaMa fill meets photographed texels (subtle).
  - No hallucinated objects were found in the renders.
- **Faithful to the room?** Geometry and scale are the input's (planes from the shell, furniture from the
  fusion, mm-level changes only). Appearance is photo-derived wherever a photo saw the surface; exposure is
  normalised across photos (so it will not match any single photo's brightness exactly).

Ideas not done: recover thin objects from `fused/points.ply` as small meshes (or mask them in the photos) so they
stop being painted onto walls; a per-object clean-up of the purifier from its 6 views; snapping the door leaf and
the desk top to boxes. The viewer needs no change (it already loads `&scene=`; naming the door box `wall_*` /
`floor_*` / `ceiling_*` is what makes its x-ray and ceiling toggle work).
