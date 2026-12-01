# Splat cleanup with a generative prior (Difix3D+-style) — room1

Goal: cleaner, photo-like novel views from the 13-photo Brush splat (`docs/splats.md`) by rendering it from
viewpoints no photo was taken from, cleaning those renders with a single-step diffusion "fixer" conditioned on a
nearby real photo, and finetuning the splat on the cleaned renders as extra (pseudo) training views
(NVIDIA Difix3D+, CVPR 2025). Everything runs on the M1 Pro (16 GB, MPS, no CUDA).

**Verdict: it helps.** Finetuning the splat on Difix-cleaned pseudo views removes most of the wall smudges, dark
streaks and doorway floaters in novel views, without inventing furniture, keeps the metric frame, and beats both
the current recipe and a matched "train longer" control on the held-out photo (PSNR 18.42 → 18.53, SSIM 0.666 →
0.689, LPIPS 0.257 → 0.248). It does not fix the soft chair or the blurry mirror, and it cannot fill areas no
photo saw. Published (not replacing `best/splat`) as **`outputs/room1/best/splat_difix/`**.

## Tools, versions, licences

| what | version / source | licence |
|---|---|---|
| Difix fixer (reference-conditioned) | `nvidia/difix_ref` @ `d4830559` on Hugging Face (SD-Turbo-based, 1 step, t = 199); sha256 of the unet / vae / text-encoder safetensors checked against the HF LFS hashes | **NVIDIA License — non-commercial (research / evaluation) only**, plus the Stability AI Community License for the SD-Turbo base. OK for this personal tool; not for a product. |
| Difix pipeline code | github.com/nv-tlabs/Difix3D @ `c76edc5` → `third_party/Difix3D` (`src/pipeline_difix.py`) | NVIDIA License (same) |
| diffusers / transformers / hub / peft | 0.25.1 / 4.38.0 / 0.25.1 / 0.9.0 (the versions pinned by Difix3D) + torch 2.15 (MPS) in `envs/difix` | Apache-2.0 |
| LPIPS metric | `lpips` 0.1.4 (AlexNet), CPU | BSD-2 |
| trainer | Brush 0.3.0 (Metal), as in `docs/splats.md` | Apache-2.0 |

Running Difix on Apple Silicon: it loads and runs on MPS unchanged (`trust_remote_code` model files + the repo's
`DifixPipeline`). The reference model concatenates both views' tokens in every self-attention, so memory grows with
(2·H/8·W/8)². **fp32 at 768×576 needs ~16 GB and swaps (4–5 min / image)**; attention slicing does not help (the
memory is not in the attention scores). **fp16 at 768×576: 3–6 s / image, 8.4 GB** (5 GB with `torch.mps.empty_cache()`
after every image, also at 1024×576), and the output matches fp32 to a mean absolute difference of 0.06/255 → fp16
is the default. With other jobs + an 8 GB VM resident on the 16 GB machine it swaps and drops to 10–60 s / image, so
`pipeline.py fix` runs in resumable chunks of 16 images per gpulock acquisition. Running at 512 px instead (3 s, 6 GB) cleans much less
(the model was trained at 576×1024): the chair stays smeared and floaters turn into odd objects.

## Method (`methods/splat_difix/`)

```bash
P=envs/difix/bin/python; X=methods/splat_difix/pipeline.py
$P $X h7285 export --holdout IMG_7285          # real photos -> COLMAP (metric cams, IMG_7293 band mask)
$P $X h7285 base --steps 7000                   # published recipe (docs/splats.md), Brush, locked
$P $X h7285 render --round 1 --tiers 1          # pseudo poses -> render + coverage mask + chosen reference photo (CPU)
$P $X h7285 fix --round 1                       # Difix on MPS (locked)
$P $X h7285 finetune --round 1 --steps 3000 --real-repeat 3   # init.ply = base, real x3 + pseudo views
$P $X h7285 control --round 1 --steps 3000 --real-repeat 3    # same finetune, real photos only
$P $X h7285 render --round 2 --tiers 2 && $P $X h7285 fix --round 2   # far views, rendered from the r1 splat
$P $X h7285 finetune --round 2 --steps 3000 --real-repeat 3 --rounds-used 1,2   # init = r1
$P $X h7285 control --round 2 --steps 3000 --real-repeat 3                      # init = ctrl1
$P $X h7285 eval --ply <ply> --tag <tag>        # PSNR/SSIM/LPIPS, 4 named + 4 extra novel views, scale checks
$P $X h7285 postfix --ply <ply> --tag <tag> --res 1024   # Difix as a 2D post-process on the 8 novel renders
$P $X h7285 holdfix --ply <ply> --tag <tag>     # same on the held-out view, scored against the photo
$P methods/splat_difix/contact.py --out outputs/room1/compare/difix/r2 base=<eval dir> difix_r2=<eval dir>
# publish (all 13 photos, base = the published final_all13 splat):
$P $X all13 export --holdout "" ; (copy final_all13/brush_7000.ply to all13/base/) ; rounds 1-2 as above ;
$P $X all13 publish --ply outputs/room1/best/splat_difix_work/all13/r2/brush_3000.ply
```

- **Finetuning in Brush:** Brush 0.3 uses `init.ply` in the dataset folder as the starting splat (verified: all
  426k splats, SH and scales are loaded; 50 steps move centres by < 0.1 mm). Each round therefore continues from
  the previous splat with a new image set. Brush cannot weight images or losses per image, so the **real photos
  are listed 3× (`--real-repeat 3`)** — they are sampled at least as often as all pseudo views together — and the
  real photos stay in every round.
- **Pseudo poses** (metric frame, OpenCV world→camera; `common.pseudo_poses`), progressive as in Difix3D+:
  - tier 1 (near): midpoints between photos that look at the same area (centres 0.15–1.6 m apart, view directions
    < 60° apart, roll removed), each photo shifted 0.3 m left / right, and photos taken above 1.6 m lowered to 1.4 m;
  - tier 2 (far): recording-camera heights 1.2 / 1.4 / 1.6 m at three free-floor spots near the room centre looking
    at the walls every 30°, plus the 4 named previews of `methods/splat/evaluate.py`.
  - views with < 60 % rendered coverage are skipped; pixels the splat does not cover (alpha < 0.5, eroded 3 px)
    are masked out of the loss, so the fixer's guesses about never-seen areas (ceiling, corridor) are not trained.
- **Reference photo:** the training photo that sees most of the pseudo view's rendered surface (render depth →
  3D points → projected into each photo, weighted by view-direction agreement). The held-out IMG_7285 is never used
  as a reference or for pose generation.
- **Hallucination filter** (`pipeline.score_fixed`): per pseudo view, LPIPS(render, Difix output) and the render's
  mean image gradient. Views that Difix changed a lot (LPIPS > 0.3) or whose render is featureless (gradient
  < 0.005: camera inside / against a floater blob) are dropped — these are exactly the views where Difix invents
  content (a wall covered in made-up sticky notes from a blank blurry render; a floor smudge turned into a dark
  box). Round 1: 8 / 44 dropped; round 2: 14 / 46 dropped (mostly far ring views facing the bed / door corner).
- **Pseudo-view resolution:** 768×576 / 576×768 with the iPhone main-lens focal length (4:3, same orientation as
  the reference photo).
- **Evaluation:** IMG_7285 held out (as in `docs/splats.md`). The 4 named previews are also pseudo-view poses in
  tier 2 (the brief asked for them), so they are partly "seen" after round 2; the 4 extra viewpoints in
  `common.EVAL_EXTRA` are never used for pseudo views and test whether the cleanup generalises.

## A/B on the held-out photo (IMG_7285; 12 training photos; same base for every row)

Full-frame metrics at 600×800 vs the photo, black background (as `docs/splats.md`); LPIPS = AlexNet, lower is
better. "control" = the same Brush finetune schedule with the real photos only (rules out "it just trained longer").
Lid / floor = metric-frame check from the splat centres (truth: lid top 0.485–0.49 m, floor 0).

| run | what | splats | Brush min | held-out PSNR | SSIM | LPIPS | train PSNR | lid top m | floor y m |
|---|---|---|---|---|---|---|---|---|---|
| **base** (= current best recipe) | Brush 7000 steps, published args, band mask | 436k | 17.8 | 18.42 | 0.666 | 0.257 | 27.15 | 0.490 | 0.004 |
| control r1 | + 3000 steps, real ×3 only | 451k | +7.8 | 18.27 | 0.657 | 0.265 | 27.14 | 0.490 | 0.003 |
| control r2 | + 3000 more, real only | 465k | +7.9 | 18.33 | 0.649 | 0.273 | 27.14 | 0.490 | 0.003 |
| difix r1 | + 3000 steps, real ×3 + 36 cleaned near views | 464k | +5.7 | 18.48 | 0.681 | 0.247 | 27.55 | 0.490 | 0.003 |
| **difix r2** | + 3000 steps, real ×3 + 36 near + 32 far views (re-rendered from r1) | 502k | +4.9 | **18.53** | **0.689** | **0.248** | 27.43 | 0.490 | 0.003 |
| base + 2D Difix on the render | post-process only (no 3D) | – | – | 18.58 | 0.660 | 0.272 | – | – | – |

Difix time per round: ~44–46 views × 3–6 s on an idle GPU (1–3 min); under memory pressure from the other agents
it took 3–20 min per round. Pseudo-view rendering on CPU: 3–7 min per round.

- The cleaned-view finetune beats both the base and the matched real-only control on all three held-out metrics
  (r2 vs control r2: +0.20 dB, SSIM +0.040, LPIPS −0.025). Extra training on the real photos alone slowly overfits
  (SSIM 0.666 → 0.657 → 0.649).
- The gains are modest in the numbers (held-out PSNR is dominated by the parts of IMG_7285 that are poorly
  covered either way) but consistent, and the visual change in novel views is much larger than the numbers suggest.
- **2D Difix on a render is not closer to the truth:** applied to the held-out render it raises PSNR slightly but
  lowers SSIM and worsens LPIPS (0.257 → 0.272) — the fixer replaces smears with plausible-looking but invented
  texture. As a final post-process it makes novel views *look* cleanest (see below), but it is per-frame, not 3D-
  consistent, and it is where hallucinations show up. Distilling it into the splat (r1/r2) keeps only what is
  consistent across many pseudo views + the real photos.
- Scale is unchanged: splat centres on the MacBook lid at 0.490 m, floor at +3 mm, same bounding box; Brush does not
  move the frame when finetuning from `init.ply`.

## Novel views (`outputs/room1/compare/difix/*.jpg`, local only)

Columns: base | control r2 | difix r2 | base + 2D Difix post-process. Judged by eye against the photos.

| view | difix r2 vs base | hallucination check |
|---|---|---|
| centre_to_desk (pseudo pose) | right-hand wall: the big dark streaks / smudges are gone, wall reads as a plain wall; chair seat and backrest now read as a chair (still semi-transparent); desk unchanged (already sharp) | the dark floater blob left of the ring light becomes a faint grey ring-shaped ghost (photo IMG_7285 shows bare wall there) — weaker than the base's dark smudge, but not removed |
| centre_to_wardrobe (pseudo) | dark smear left of / below the wardrobe and on the window removed; wardrobe tiles, curtain, sticky notes unchanged | none seen; the mirror is still a blurry reflection |
| desk_to_room (pseudo) | left wall smudges and the dark blob in the doorway are gone; wall right of the door cleaner | none; the never-photographed ceiling / corridor stays black (masked out of training on purpose) |
| door_overview (pseudo) | streaks on the wall right of the ring light reduced; otherwise ≈ base (already good) | none |
| wardrobe_side_to_desk (extra, never trained) | no improvement — the view is dominated by a large foreground floater cloud near the wardrobe that no pseudo view looked through | none |
| mattress_to_wardrobe (extra) | wardrobe front and right wall cleaner, fewer dark streaks | none |
| low_centre_to_desk (extra) | right wall much cleaner (same smudges as centre_to_desk), chair a little better | faint ring ghost as above |
| high_corner_to_window (extra) | wall left of the window and around the curtain cleaner | none |

The 2D post-process column looks the most photo-like (crisp chair, clean walls), but it invents: the ring-light
floater becomes a second ring light, a featureless foreground blob becomes a stack of made-up panels
(wardrobe_side_to_desk), small fixtures appear on walls. Not used for the published model.

## Published model: `outputs/room1/best/splat_difix/`

Same layout as `best/splat/` (`scene.ply` needle-pruned, `scene_raw.ply`, `scene.splat` SH0, `stats.json`,
`preview_*.png`). Recipe: all 13 photos; base = the published `final_all13` Brush splat (7000 steps); round 1 =
3000 steps with real ×3 + 44 cleaned near views (6 of 50 dropped by the filter); round 2 = 3000 steps with real ×3 +
those 44 + 34 cleaned far views rendered from round 1 (15 of 49 dropped); needle pruning as in `best/splat`.
474,627 splats, 118 MB PLY, 15 MB `.splat`. Train-view PSNR on the 13 photos 27.08 dB (base 27.11 → fidelity to the
real photos kept). Scale: opaque splats on the MacBook lid top at **0.4885 m** (truth 0.485 m), floor at **+3 mm**,
same bounding box as `best/splat`. `stats.json` also carries the held-out A/B above and the licence note.

Compared with `best/splat` (`outputs/room1/compare/difix/published/`): with IMG_7285 also in training, the ring-light
floater on the desk wall is gone completely (not even the faint ghost of the held-out run); centre_to_desk and
low_centre_to_desk show a clean right-hand wall; desk_to_room has a clean door wall and no blob in the doorway;
the dark smear left of the wardrobe and the streaks on the wardrobe's left edge (mattress_to_wardrobe) are gone;
high_corner_to_window has a cleaner wall around the window. Unchanged: the chair is still soft / semi-transparent,
the mirror reflection is blurry, never-seen areas (ceiling over the door, corridor) are black, and
wardrobe_side_to_desk is still dominated by a large floater cloud just in front of the camera.

Wall-clock (M1 Pro, shared with two other agents): base 17.8 min (reused for the published model); per round:
pseudo-view rendering 3–7 min (CPU), Difix 2–5 min of GPU when it has the lock (fp16), Brush finetune 5–6 min.
End-to-end ~1 h of compute per experiment, ~3–4 h wall-clock here because of gpulock contention.

## Limits / honest caveats

- **Licence:** Difix (`nvidia/difix_ref`) is NVIDIA-License non-commercial; the published splat is trained on its
  outputs → treat `splat_difix` as non-commercial / personal use.
- **Hallucination risk is real but controlled, not eliminated.** Difix on its own turns floaters into objects (a
  second ring light, panels, sticky notes on a blank wall). What keeps the 3D result faithful: real photos sampled
  3× in every round, coverage masks (never-seen pixels are not trained), the LPIPS-change / featureless-render
  filter, and many overlapping pseudo views (inconsistent inventions average out). In the held-out run a faint ring-
  shaped ghost survived where the base had a dark floater; check new rooms visually.
- Gains in the held-out numbers are modest (+0.1 dB, +0.02 SSIM); the visual gain is mostly on large plain walls
  and floaters, i.e. exactly where PSNR on one held-out photo is insensitive.
- Brush cannot weight losses per image, so "lower weight for pseudo views" is approximated by repeating real
  photos; a trainer with per-view weights / depth loss would allow a cleaner recipe.
- Not tried: more rounds / farther views (round 2 already drops ~30 % of far views as too hallucination-prone),
  non-reference `nvidia/difix`, Difix at 1024×576 for pseudo views (5 GB with cache clearing — feasible),
  combining with the geometry-regularised splat from the parallel experiment.
