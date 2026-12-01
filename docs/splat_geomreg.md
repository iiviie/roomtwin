# Geometry-regularised sparse-view splatting (depth / normal / free-space priors)

Goal: novel views of room1 (13 iPhone photos, no LiDAR) that look clean and photo-like, so recording angles can be
scouted in the browser viewer. The Brush model of [splats.md](splats.md) is sharp near the photos but smears white
walls, grows dark smudges / ray-aligned streaks and is black wherever no photo looked. Sparse-view 3DGS work
(FSGS, DNGaussian, SparseGS, DN-Splatter, 2DGS/PGSR, ...) gets most of its gain from geometry priors; Brush 0.3 has
no depth supervision, so this stage trains with a PyTorch/Metal rasteriser that can take them.

## Result (room1)

**Better than the Brush model on every held-out metric and visibly cleaner in all 8 novel views**, but not
"photo-like everywhere": thin / moved objects still ghost (ring light, desk lamp, chair) and filled-in areas are
plain flat colour. Published (candidate, not the default) to `outputs/room1/best/splat_geomreg/`:

| file | what |
|---|---|
| `scene.ply` | standard 3DGS PLY (INRIA layout, SH3), 597k splats, 148 MB — metric frame (metres, floor y = 0, +y up) |
| `scene.splat` | antimatter15 `.splat` (SH0, opacity ≥ 0.02), 580k splats, 18.5 MB |
| `scene_exposure_baked.ply` | same, with the mean learned photo exposure baked into the colours (`bake_exposure.py`, ~6–9 % brighter) |
| `stats.json` | provenance, recipe, per-view metrics, scale checks, novel-view coverage, hold-out numbers (tracked in git) |
| `preview_*.png` | the 8 novel views below at 1280×720, 26 mm-equiv |

Both files load in a standard 3DGS viewer (checked: `methods/splat/viewer_check.html?src=outputs/room1/best/splat_geomreg/scene.ply`,
GaussianSplats3D, 596,529 splats; `.splat` 579,649). The roomtwin viewer (Spark) only auto-loads `<dir>/splat/scene.*`;
to view this model there, copy/symlink these files over `best/splat/` (not done here: the winner is picked separately).

Recipe (`methods/splat_geomreg/final.sh`): all 13 photos, IMG_7293 far band masked, init = prior-depth points (450k,
flat discs along the prior normal) + shell fill (82k), losses photo + depth 0.2 + normal 0.2 + free-space 1 + aniso
0.01 + flat 0.05, per-photo exposure, 7000 steps at 900×1200, cap 600k → 597k splats, **43 min** on the M1 Pro
(three ~14 min gpulock stages; Brush: 17.6 min).

| | Brush (docs/splats.md) | geomreg |
|---|---|---|
| held-out IMG_7285 PSNR / SSIM / LPIPS (same 12-view protocol) | 18.23 / 0.669 / 0.254 | **18.59 / 0.710 / 0.233** |
| held-out coverage (α > 0.5) | 0.990 | 0.995 |
| novel-view coverage, 8 views (min / mean) | 0.49 / 0.87 | **0.88 / 0.98** |
| splat lid top (truth 0.485 m) | 0.490 m | 0.484 m |
| floor (median of opaque splats < 10 cm) | +0.4 cm | −0.1 cm |
| train-view PSNR / SSIM (all 13, 600×800) | 26.54 / 0.902 | 24.58 / 0.888 |

Train-view PSNR is lower on purpose: with per-photo exposure the splat colours settle at one common exposure instead
of reproducing each photo's own brightness (Brush bakes those differences into view-dependent colour and floaters),
so every photo is off by its own gain (up to 18 %); the held-out photo is the fair test and improves.

## Trainer: metalsplat (PyTorch MPS + hand-written Metal kernels)

Options looked at (Dec 2026):

| option | verdict |
|---|---|
| Brush source build + depth loss (Rust/wgpu/Burn) | would need a new depth output + backward in the WGSL kernels and a Rust rebuild; slow dev loop |
| OpenSplat (C++/libtorch, Metal backend) | no depth / normal supervision; patching means C++ + Metal kernel work and a libtorch/OpenCV build |
| gsplat | CUDA only (its torch reference path is far too slow at 400k splats) |
| own `methods/splat/gsrender.py` made differentiable | pure-torch tile loop: fine for evaluation (~10 s/view on CPU), far too slow for 5000 training steps |
| **metalsplat** ([github.com/tchauffi/metalsplat](https://github.com/tchauffi/metalsplat), MIT, Sep 2026) | gsplat-equivalent rasteriser for PyTorch on MPS: projection, tile sort, rasterise fwd+bwd are Metal kernels compiled at runtime by `torch.mps.compile_shader` (no Xcode / native build); 3DGS **and** 2DGS (surfels with exact, differentiable depth + normals); AbsGS densification, SparseAdam, standard PLY export. Runs with the repo's `.venv` (torch 2.15) by putting `third_party/metalsplat/src` on `sys.path`. **Chosen.** |
| feed-forward (AnySplat etc.) | not tried (time went to the trainer that worked) |

Speed on the M1 Pro (400k splats, SH3, forward+backward, `methods/splat_geomreg/bench.py`): 3DGS 58 ms at 600×800,
73 ms at 900×1200; 2DGS 127 / 170 ms. A full training step (photo loss + SSIM + optimiser + densification) is
0.13 s plain, 0.25 s with all geometry losses (the 3DGS depth/normal terms need a second rasterisation pass) →
5000 steps ≈ 11–21 min at 600×800, split into two resumable `gpulock` stages.

## Priors

`methods/splat_geomreg/priors.py` reuses the fusion stage's depth preparation **unchanged**
(`roomtwin.fuse.prepare_depths` + `clean_depths`, default config, see [fusion.md](fusion.md)): MoGe-2 monocular depth,
poly2 log-scale fit + edge-aware local correction to confident MASt3R depth + floor prior → dense metric depth for
every photo (97 % of pixels valid). Normals come from that depth (central differences on a 5×5 median-filtered map,
5×5 box-smoothed at training resolution). For the hold-out experiments the held-out photo is excluded from the
alignment and consistency checks, so the prior never sees it. Each prior is per photo and comes from that photo
alone, so it agrees with what that photo shows even for objects that moved between sessions.

## Losses (`methods/splat_geomreg/train.py`)

| term | definition | weight |
|---|---|---|
| photo | 0.8 L1 + 0.2 D-SSIM (masked: IMG_7293's far band, as the Brush recipe) | 1 |
| depth | \|log D_render − log D_prior\| on prior-valid pixels with α > 0.5; 3DGS D_render from a second rasterisation with colours (z, 1, 0) → Σwz / Σw, differentiable incl. α | 0.1 |
| normal | 1 − ⟨n, n_prior⟩; 3DGS: normal of the rendered depth map, 2DGS: composited surfel normal | 0.05 |
| free | free-space carving: a gaussian whose centre projects in front of the photo's (7×7 min-filtered) prior surface by > 4 % + 3 cm pays opacity × projected area / image area | 1 |
| aniso | max(0, longest / middle axis − 6) — the needle criterion of `methods/splat/carve.py` as a penalty | 0.01 |
| flat | 3DGS: smallest / largest scale (disc-like gaussians, PGSR-style) | A/B |
| dist, nc | 2DGS depth distortion (100) and self normal consistency (0.01) | 2DGS only |

Init (A/B): `metric` = the same 400k-point MASt3R cloud Brush starts from; `prior` = all training photos' prior depth
unprojected, voxel-averaged at 8 mm (450k points, photo colours, oriented by the prior normal for surfels / flat
init); `+shell` adds 2 cm discs on the planar room shell ([shell.md](shell.md)) **only where no photo observed the
shell** (and none sees through it), coloured with that plane's median photo colour, to fill never-photographed
ceiling / wall areas instead of rendering black.

Optimiser/schedule: 3DGS reference learning rates (means 1.6e-4 × camera extent, log decay to 1 %), SH degree 0→3
(+1 / 1000 steps), AbsGS densification every 100 steps from 500 to 2500, cap 600k, no opacity reset, prune α < 0.005.
Training resolution 600×800 (Brush trained at 1200×1600).

Export: standard INRIA PLY via `methods/splat/gsrender.save_ply` (2DGS surfels → 3D gaussians with a tiny third
scale along the normal), then `methods/splat/convert.py` for `.splat`.

## Hold-out A/B (IMG_7285 held out, 12 training photos)

Same protocol as [splats.md](splats.md): the Brush run `b13_band_masks` (same export, same IMG_7293 far-band mask,
5000 steps) vs metalsplat runs (5000 steps, 600×800 training resolution). All models rendered by the same
independent rasteriser (`methods/splat/gsrender.py`) at 600×800, full frame, black background
(`methods/splat_geomreg/compare.py`); LPIPS = AlexNet (lower is better). Brush's numbers reproduce docs/splats.md
exactly. `lid` = 90th-percentile height of opaque splats on the MacBook lid (truth 0.485 m), `floor` = median height
of opaque splats below 10 cm.

| run | splats | held-out PSNR | SSIM | LPIPS | coverage | lid m | floor cm |
|---|---|---|---|---|---|---|---|
| Brush `b13_band_masks` (reference) | 426k | 18.23 | 0.669 | 0.254 | 0.990 | 0.490 | +0.4 |
| Brush + needle pruning | 416k | 18.11 | 0.663 | 0.256 | 0.987 | 0.490 | +0.4 |
| `m3_plain`: metalsplat 3DGS, Brush's init, no priors | 598k | 17.70 | 0.634 | 0.303 | 0.981 | 0.494 | +0.9 |
| `p3_plain`: prior-depth init, no prior losses | 597k | 17.89 | 0.641 | 0.284 | 0.975 | 0.506 | +0.3 |
| `p3_geo`: + depth 0.1, normal 0.05, free 1, aniso 0.01 | 597k | 17.96 | 0.682 | 0.256 | 0.975 | 0.483 | −0.1 |
| `p3_geo_n2`: depth 0.2, normal 0.2 | 595k | 18.20 | 0.687 | 0.257 | 0.978 | 0.481 | −0.4 |
| `p3_geo_flat`: + flat discs (init along prior normal, flat 0.05) | 597k | 18.03 | 0.695 | **0.236** | 0.976 | 0.486 | −0.1 |
| `p3_geo_exp`: + per-photo exposure (gain + bias) | 597k | **18.31** | 0.693 | 0.244 | 0.979 | 0.485 | −0.2 |
| `p3_geo_sh1`: SH degree 1 | 596k | 17.93 | 0.679 | 0.260 | 0.975 | 0.483 | −0.1 |
| `p3_geo_shell` / `_shell2`: + shell fill (2nd: no discs < 0.6 m from a camera) | 597k | 18.24 / 18.02 | 0.683 / 0.682 | 0.260 / 0.258 | **0.993** | 0.484 | 0.0 |
| `p3_flat_shell` | 598k | 18.11 | 0.696 | 0.237 | 0.991 | 0.488 | 0.0 |
| `p3_flat_n2_shell` | 597k | 18.25 | **0.703** | 0.242 | 0.993 | 0.484 | −0.1 |
| `p2_geo`: 2DGS surfels + depth/normal/free + distortion 100 + normal consistency 0.01 | 544k | 17.53 | 0.554 | 0.381 | 0.881 | 0.487 | +2.2 |

Run-to-run noise: `p3_geo_shell` vs `_shell2` differ only by a few discs next to cameras and score 18.24 vs 18.02 dB,
so PSNR differences below ~0.2 dB are noise; SSIM/LPIPS move less (±0.003).

`final_ho` = the published recipe trained without IMG_7285 (900×1200, 5000 steps, 30 min):

| run | splats | held-out PSNR | SSIM | LPIPS | coverage | lid m | floor cm |
|---|---|---|---|---|---|---|---|
| **`final_ho`**: prior+shell init, flat, depth 0.2, normal 0.2, free 1, aniso 0.01, exposure, 900×1200 | 597k | **18.59** | **0.710** | **0.233** | 0.995 | 0.484 | −0.1 |
| `final_ho` + mean exposure baked | 597k | 18.47 | 0.710 | 0.234 | 0.995 | 0.484 | −0.1 |

Training time per run: plain 12.7 min, with prior losses 20–25 min at 600×800 (0.25 s/step), `final_ho` 30 min.

What the A/B says:
- **My trainer alone is weaker than Brush** (`m3_plain` 17.70 / 0.634 / 0.303 vs 18.23 / 0.669 / 0.254 with the same
  init): Brush trains at 1200×1600 with a tuned MCMC densifier. Everything below is gained *on top of* that deficit.
- **Prior-depth init** (`p3_plain`) helps a little (LPIPS 0.303 → 0.284).
- **Depth + normal + free-space losses** are the big step: SSIM 0.641 → 0.682, LPIPS 0.284 → 0.256. Free-space
  carving visibly kills the near-camera floaters: IMG_7292 train PSNR 25.4 dB without it, 33.7 dB with it (a floater
  blob in front of that camera).
- **Flat discs** (`flat`, init along the prior normal) give the best LPIPS (0.236) and visibly smoother white walls.
- **Per-photo exposure** gives the best single-change PSNR (+0.35 dB) and SSIM/LPIPS gains.
- **Shell fill** raises coverage (held-out 0.975 → 0.993; novel bed-wall view 0.49 → 0.97) at no metric cost.
- **SH degree 1**: no help (same finding as Brush). Stronger depth/normal (0.2/0.2) ≈ same as 0.1/0.05.
- **2DGS surfels lost clearly** (17.53 / 0.554 / 0.381): with the distortion + normal-consistency terms they trained
  semi-transparent (median opacity 0.13, train PSNR 25 at 600×800), and the conversion to 3D gaussians for the viewer
  is not the problem (native 2DGS render and the converted PLY look the same). Flat 3D gaussians + prior normals
  give the 2DGS benefit without it.

## Novel views (what they look like)

`outputs/room1/compare/geomreg/` (local, git-ignored): `contact_final_published_vs_geomreg.jpg` (published Brush vs
this model, 8 views), `contact_holdout_brush_vs_geomreg.jpg` (same views, both trained without IMG_7285),
`heldout_IMG_7285_photo_brush_geomreg.jpg`. Honest per-view verdict (final model vs published Brush):

- **room centre → desk**: desk, monitor, sticky notes as sharp as Brush; the white wall right of the ring light is
  clean instead of dark streaks / smudges. Ring light is still a dark blob, desk lamp and chair are ghosted (both
  moved between sessions; Brush ghosts them too).
- **room centre → wardrobe**: cleaner — no dark smear under the window, curtain and window frame crisp; mirror still a
  soft reflection.
- **desk → room**: walls and ceiling filled and clean (Brush: black haze on the ceiling); the doorway / corridor
  stays black (never photographed); a dark seam along the door edge.
- **door overview**: about equal; both good.
- **room centre → desk wall**: much cleaner wall (Brush: large dark smudge).
- **room centre → door wall**: complete wall + ceiling (Brush: black corner); small dark fragment at the door edge.
- **room centre → bed wall**: was half black, now a plain wall in the shell colour with a few dark specks — plausible,
  not photo detail (no photo saw it).
- **room centre → window wall**: much cleaner (Brush: big dark curtain smear across the window).

Faithfulness: where photos exist the model reproduces them (held-out SSIM 0.71); where they don't, it shows flat
planes in the median wall/ceiling colour, which is right for framing but carries no texture.

## Limits / next

- Thin and moved objects (ring light, lamp, chair, cables) remain ghosted: the prior depth is unreliable on them and
  the two sessions disagree. Masking moved objects per session would help.
- Shell fill is a flat colour per plane; it removes black holes but invents no detail.
- The trainer is slower than Brush (0.37 s/step at 900×1200 with the depth pass) and its plain baseline is weaker;
  a depth loss inside Brush (or MCMC densification here) would likely combine both strengths.
- 2DGS in metalsplat needs tuning (opacity collapse) before it is competitive.

## Commands

```bash
# priors (CPU, ~3 min each): hold-out variant and all-13
python3 roomtwin/gpulock.py -- .venv/bin/python methods/splat_geomreg/priors.py outputs/room1/best \
    --out outputs/room1/best/splat_geomreg_work/priors_ho85 --holdout IMG_7285
python3 roomtwin/gpulock.py -- .venv/bin/python methods/splat_geomreg/priors.py outputs/room1/best \
    --out outputs/room1/best/splat_geomreg_work/priors_all
methods/splat_geomreg/ab.sh p3_geo p3_geo_flat ...       # hold-out A/B (each = two gpulock stages)
methods/splat_geomreg/eval_ab.sh p3_geo p3_geo_flat ...  # PSNR/SSIM/LPIPS -> outputs/room1/compare/geomreg/holdout
methods/splat_geomreg/final.sh                            # all 13 photos, 3 stages
python3 roomtwin/gpulock.py -- .venv/bin/python methods/splat_geomreg/compare.py \
    --data outputs/room1/best/splat/runs/final_all13/data --out outputs/room1/compare/geomreg/final \
    brush_published=outputs/room1/best/splat/scene.ply geomreg_final=outputs/room1/best/splat_geomreg_work/final_all13/scene.ply
.venv/bin/python methods/splat_geomreg/publish.py outputs/room1/best/splat_geomreg_work/final_all13 \
    --compare outputs/room1/compare/geomreg/final --name geomreg_final \
    --holdout-metrics outputs/room1/compare/geomreg/holdout --holdout-name final_ho
```
LPIPS: `uv pip install --target envs/lpips --no-deps lpips tqdm` (PyPI; AlexNet weights from download.pytorch.org).
metalsplat: `git clone https://github.com/tchauffi/metalsplat third_party/metalsplat` (commit 84e8c3a).
