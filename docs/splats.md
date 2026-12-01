# Gaussian splats: photoreal novel views for camera planning

Point clouds / meshes look rough; a 3D Gaussian Splat (3DGS) re-renders the photos' look from new viewpoints.
This page documents how roomtwin trains one **on the Apple-Silicon Mac (M1 Pro, 16 GB, no CUDA)**, keeps it in the
**metric frame** (metres, floor y = 0, +y up — same as `metric.ply` / `cams.json`), and what the A/B tests showed.

## Result (room1)

| file | what |
|---|---|
| `outputs/room1/best/splat/scene.ply` | standard 3DGS PLY (INRIA layout: `f_dc_*`, `f_rest_*` SH degree 3, `opacity` logit, `scale_*` log, `rot_*` wxyz), needle-pruned — load this for quality |
| `outputs/room1/best/splat/scene.splat` | antimatter15 `.splat` (32 B/splat, SH0, opacity ≥ 0.02) — compact web format |
| `outputs/room1/best/splat/scene_raw.ply` | unpruned Brush export |
| `outputs/room1/best/splat/stats.json` | provenance, per-view PSNR/SSIM, scale checks, file sizes (tracked in git) |
| `outputs/room1/best/splat/preview_*.png` | 1280×720 renders from planning viewpoints (26 mm-equiv lens) |
| `outputs/room1/mast3r/splat/…` | same for the older 6-view MASt3R reconstruction (A/B development) |

**Published model** (`best/splat`): Brush, all 13 photos (sessions A + B), init = 13-view MASt3R metric cloud
(400k points), IMG_7293's far band masked (purifier moved there in session B), 7000 steps, `--max-splats 600000
--growth-stop-iter 3500 --growth-grad-threshold 0.0002`, needle-pruned → 420k splats, 104 MB PLY / 13 MB `.splat`.
Training 17.6 min on the M1 Pro. Train-view PSNR 26.5 dB / SSIM 0.90 (27.1 / 0.92 before pruning); the matching
held-out experiment (same settings, IMG_7285 held out, 5000 steps) scores **18.2 dB / 0.67** on the unseen photo.
Metric frame preserved: opaque splats on the MacBook lid top at **0.490 m** (truth 0.485 m), floor at y = +0.4 cm.

Splat files, renders and the exported COLMAP datasets are git-ignored (they contain the room photos); regenerate
them with the commands below.

## Pipeline

1. **Export** (`roomtwin/export_colmap.py`): the method's metric cameras (`cams.json`, or `recon.npz` +
   `metric_transform.json`) → COLMAP text model (`PINHOLE`, one camera per photo, world→camera quaternion + t in
   metres), EXIF-oriented photos resized to 1600 px (phone JPEGs are already lens-corrected, incl. the 0.5× ultrawide),
   init cloud = `metric.ply` voxel-averaged at 1 cm, ≤ 400k points, optional held-out views and Brush masks, plus the
   per-view metric depth maps (`depth/`) for post-processing.
   `python -m roomtwin.export_colmap outputs/room1/best [--holdout IMG_7285] [--masks DIR] [--cloud metric|fused]`
2. **Train** with **Brush 0.3.0** (Rust + wgpu → Metal), the official prebuilt `brush-app-aarch64-apple-darwin`
   release (sha256 verified) in `third_party/brush/`. Brush reads COLMAP directly, uses `points3D` as the init,
   supports `masks/` (black = ignored by the loss), MCMC-style densification with a splat cap, and exports
   standard PLY. Wrapped by `methods/splat/train.py` (export → Brush under `roomtwin/gpulock.py` with a timeout →
   post-process → evaluate). Brush does not move the scene: splat centres stay in the input (metric) frame.
3. **Evaluate** (`methods/splat/evaluate.py`): an independent PyTorch 3DGS rasteriser (`methods/splat/gsrender.py`,
   reference-rasteriser maths: EWA projection, 0.3 px² low-pass, front-to-back compositing, SH3) renders every
   exported camera at half resolution → PSNR / SSIM vs the photo (black background, full frame), novel viewpoints,
   and two scale checks (rendered depth at the MacBook-lid pixel; splat centres around the lid / on the floor).
   Runs on CPU (~10 s per 600×800 view) so it never competes for the GPU.
4. **Post-process** (`methods/splat/carve.py`): *needle pruning* (longest axis > 4 cm and > 6× the middle axis) and
   optional *depth carving* (drop splats that training cameras see through, using MASt3R depth maps).
5. **Publish** (`methods/splat/report.py --publish <run> --post needles`) → `<method>/splat/scene.ply`, `.splat`,
   `stats.json`, previews. `methods/splat/viewer_check.html` loads the result in @mkkellogg/gaussian-splats-3d at a
   metric camera pose (verified: renders the same view as our rasteriser).

```bash
python3 -m roomtwin.export_viewer outputs/room1/best           # cams.json (if missing)
.venv/bin/python methods/splat/make_masks.py outputs/room1/best --out outputs/room1/best/splat/masks_band
.venv/bin/python methods/splat/train.py outputs/room1/best --name final_all13 --steps 7000 --timeout-min 20 \
    --masks outputs/room1/best/splat/masks_band \
    --brush-args "--max-splats 600000 --growth-stop-iter 3500 --growth-grad-threshold 0.0002"
.venv/bin/python methods/splat/report.py outputs/room1/best --publish final_all13 --post needles
.venv/bin/python methods/splat/report.py outputs/room1/mast3r outputs/room1/best   # A/B table
```

Runtime on the M1 Pro: ~6–7 Brush steps/s at 1200×1600 → 5000 steps ≈ 12–14 min, 7000 ≈ 17.6 min (13 views); peak
memory ~2–3 GB. Evaluation (13 views + 4 novel renders, CPU) ≈ 3–4 min.

## A/B results

PSNR/SSIM: full frame at 600×800 vs the photo, black background. "covered px" = only pixels the splat renders
(alpha > 0.5). Masked runs report train PSNR on the full frame including the ignored regions (so it is lower
by construction). Lid height = rendered depth at the lid-centre pixel in session-A views (noisy, ±3 cm);
`splat lid top` = 90th-percentile height of opaque splats within 8 cm of the lid centre (truth: lid top 0.485–0.49 m).

### 6 views (outputs/room1/mast3r, IMG_7282 held out, 5 training views, 5000 steps)

| run | init | Brush args | splats | train min | train PSNR / SSIM | held-out PSNR / SSIM | held-out PSNR covered px | lid h (render) |
|---|---|---|---|---|---|---|---|---|
| init cloud only (no training) | metric 400k | – | 400k | 0 | 14.86 / 0.520 | **15.56 / 0.526** | 17.64 | 0.500 |
| dense_default | metric 400k | default | 579k | 14.4 | 26.18 / 0.907 | 9.34 / 0.370 | 15.45 | 0.487 |
| dense_default + depth carve | | | 573k | | 25.07 / 0.899 | 9.09 / 0.357 | | |
| sparse_init (SfM-like, 10k pts) | metric /40 | `--subsample-points 40` | 65k | 9.8 | 26.82 / 0.879 | 9.28 / 0.363 | 13.82 | 0.496 |
| **dense_reg** | metric 400k | `--max-splats 600000 --growth-stop-iter 2500 --growth-grad-threshold 0.0002` | 401k | 12.4 | **27.47 / 0.922** | **9.46 / 0.382** | 15.49 | 0.483 |
| dense_reg + needles | | | 389k | | 26.65 / 0.893 | 9.34 / 0.382 | 15.21 | 0.483 |
| dense_reg + depth carve | | | 399k | | 25.88 / 0.914 | 9.04 / 0.361 | 15.26 | 0.478 |
| dense_reg + carve + needles | | | 386k | | 25.11 / 0.884 | 8.92 / 0.360 | 14.95 | 0.478 |

IMG_7282 is the only photo of the wall left of the window. Brush drops init splats that no training view sees, so
every trained splat renders that wall black (coverage 0.78) → ~9 dB, while the untrained init cloud still has it.
With 6 views the held-out number mostly measures *coverage*; the 13-view runs below hold out a covered view.

### 13 views (outputs/room1/best = MASt3R 13-view joint, IMG_7285 held out, 12 training views, 5000 steps, `dense_reg` args)

| run | init | masks | splats | train min | train PSNR / SSIM | held-out PSNR / SSIM | covered px | splat lid top m | floor y m |
|---|---|---|---|---|---|---|---|---|---|
| b13_all_masked | metric | desk MacBook (B views) + IMG_7293 far band | 425k | 13.9 | 24.33 / 0.889* | **18.37 / 0.674** | 18.46 | 0.490 | 0.004 |
| b13_band_masks | metric | IMG_7293 far band only | 426k | 12.2 | 27.06 / 0.914* | 18.23 / 0.669 | 18.28 | 0.490 | 0.004 |
| b13_all_nomask | metric | none | 426k | 12.2 | 28.08 / 0.928 | 18.08 / 0.663 | 18.15 | 0.490 | 0.004 |
| b13_fused_init | `fused/points.ply` | none | 433k | 12.0 | 28.00 / 0.922 | 18.22 / 0.660 | 18.36 | – (purifier gone) | 0.002 |
| b13_sessionA (A photos only) | metric | – | 401k | 12.4 | 27.54 / 0.920 | 17.92 / 0.627 | 18.09 | 0.490 | 0.004 |
| b13_masked_sh1 | metric | as all_masked (SH degree 1) | 423k | 12.1 | 23.88 / 0.880* | 18.06 / 0.663 | 18.12 | 0.488 | 0.004 |
| **final_all13** (published, nothing held out, 7000 steps, growth stop 3500) | metric | IMG_7293 far band | 435k → 420k | 17.6 | 27.11 / 0.916* → 26.54 / 0.902 with needles | – | – | 0.490 | 0.004 |
| + needles (any run) | | | −10k | | −0.3…−0.7 dB | −0.04…−0.3 dB | | | |

\* full-frame PSNR including masked-out pixels.

## What we learned

- **Dense init is the single most important choice.** A SfM-like sparse init (10k points) reaches similar
  train-view PSNR but its novel views are blurry and streaky (curtain, wardrobe, desk clutter smeared along rays).
  Initialising from the metric MASt3R cloud (400k points, 1 cm voxels) gives sharp, well-placed geometry.
- **Regularised densification helps:** capping splats (600k), stopping growth early (2500/5000 steps) and a 5×
  higher growth threshold gave the best train *and* held-out numbers, fewer splats and faster training than Brush's
  defaults.
- **More views beat any regulariser:** 12 training views vs the 5 session-A views of the same reconstruction:
  held-out 18.08–18.37 dB vs 17.92 dB, SSIM 0.66–0.67 vs 0.63, and visibly cleaner wardrobe / window / door views.
  The 6-view model has black holes wherever only one photo looked; the 13-view model has far fewer.
- **Moved objects:** the session-B photos (MacBook moved to the desk, purifier moved next to the suitcase) did not
  hurt — training on all 13 views beat session A only. Masking the IMG_7293 far band (where the purifier sat in
  session B) is principled and cost nothing. Masking the desk MacBook in B views looked slightly better in PSNR but
  is wrong: a closed laptop sits at that spot in session-A photos too, and the masked model rendered it as a grey
  smear in the held-out view → not used. The fused cloud as init (which keeps the *latest* state of moved objects)
  deletes the purifier + MacBook at the session-A spot, contradicting 6 photos → ghost purifier; not used.
- **SH degree 1 instead of 3** (less view-dependent overfitting) did not help (−0.3 dB).
- **Depth supervision:** Brush 0.3 has none. As a substitute, *depth carving* used MASt3R depth maps to delete
  splats that a training camera sees through. It removed only 0.5–1 % of splats, cost 0.3–1.1 dB and did not
  visibly reduce floaters (Brush's MCMC already relocates most free-space splats) → off by default.
- **Needle pruning** removes the light streaks that sparse-view training grows along camera rays (mirror, window,
  door edge) at a small PSNR cost on the training views (fine cables are also needle-shaped) → used for the
  published `scene.ply`; the raw export is kept as `scene_raw.ply`.
- **Scale is preserved:** Brush trains in the given frame; splat centres at the lid top read 0.488–0.490 m
  (MacBook lid on the purifier, truth 0.485 m), the floor sits at y = +0.2…0.4 cm, room extent matches `metric.ply`.

## How the novel views look

Rendered at 1280×720 with a 26 mm-equivalent (1×) lens from viewpoints no photo was taken from
(`preview_*.png`; eye/target in `stats.json`):

- **room centre, 1.4 m high, facing the desk** — the best view: desk clutter, monitor, lamp glow, sticky notes,
  ring light and chair are sharp and photo-like. Defects: a dark smudge on the white wall right of the monitor
  (floaters near the ring-light pole) and a soft, slightly smeared chair seat.
- **room centre facing the wardrobe** — wardrobe tiles, handles, curtain, window frame and the city view through the
  window are clean; the mirror shows a blurry reflection; a few dark streaks on the wall left of the window.
- **from the door looking back at wardrobe + desk** (≈ the 0.5× photo position, raised) — very close to a photo.
- **from the desk looking back into the room** — the door, walls and mattress are plausible but the walls are soft
  and the ceiling / corridor (never photographed) render black.

Compared with the 6-view model, the 13-view one removed most needle streaks around the wardrobe/window and filled
the window and the wall left of it. Good enough to judge framing, backgrounds and lighting direction for camera
placement in the half of the room the photos cover; not for views of unphotographed areas.

## Failure modes / limits

- Anything no photo saw is empty (black): ceiling corners, the space behind the door, the corridor, under the desk.
- Large white walls seen in only 1–2 photos have dark smudges (floaters from the ring light / monitor seen
  through them) and soft texture; the mirror is a hole into a smeared reflection.
- The `.splat` format drops view-dependent colour (SH1–3); use `scene.ply` when the viewer supports it.
- Held-out PSNR ~18 dB is typical for sparse-view 3DGS on a cluttered room; treat the model as a
  composition / framing aid, not a pixel-accurate preview, beyond ~1 m away from where the photos were taken.

## Not tried / next

- OpenSplat (MPS backend) — Brush installed cleanly from a prebuilt binary and was fast enough, so OpenSplat (needs
  a libtorch + OpenCV build) was not needed. gsplat is CUDA-only.
- Real depth supervision (needs a trainer with a depth loss, e.g. a patched Brush or a CUDA box), and more photos
  of the walls/corners seen once — the cheapest quality win by far.

**Follow-up:** generative-prior cleanup (Difix3D+-style pseudo-view finetuning on MPS) → `docs/splat_difix.md`,
published separately as `outputs/room1/best/splat_difix/` (cleaner walls / fewer floaters in novel views, scale kept).
