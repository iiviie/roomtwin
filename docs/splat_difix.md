# Splat cleanup with a generative prior (Difix3D+-style) — room1

Goal: cleaner, photo-like novel views from the 13-photo Brush splat (`docs/splats.md`) by rendering it from
viewpoints no photo was taken from, cleaning those renders with a single-step diffusion "fixer" conditioned on a
nearby real photo, and finetuning the splat on the cleaned renders as extra (pseudo) training views
(NVIDIA Difix3D+, CVPR 2025). Everything runs on the M1 Pro (16 GB, MPS, no CUDA).

_Status: in progress — results below are filled in as runs finish._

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
memory is not in the attention scores). **fp16 at 768×576: 6 s / image, 8.4 GB**, and the output matches fp32 to a
mean absolute difference of 0.06/255 → fp16 is the default. Running at 512 px instead (3 s, 6 GB) cleans much less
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
$P $X h7285 eval --ply <ply> --tag <tag>        # PSNR/SSIM/LPIPS, 4 named + 4 extra novel views, scale checks
$P methods/splat_difix/contact.py --out outputs/room1/compare/difix base=<eval dir> difix=<eval dir>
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
- **Pseudo-view resolution:** 768×576 / 576×768 with the iPhone main-lens focal length (4:3, same orientation as
  the reference photo).
- **Evaluation:** IMG_7285 held out (as in `docs/splats.md`). The 4 named previews are also pseudo-view poses in
  tier 2 (the brief asked for them), so they are partly "seen" after round 2; the 4 extra viewpoints in
  `common.EVAL_EXTRA` are never used for pseudo views and test whether the cleanup generalises.
