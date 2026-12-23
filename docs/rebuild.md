# Rebuilding the metric depth (2026-12-23)

A disk clean-up removed every heavy output. This is what was restored, how, and how good it is. Everything below is in
the world frame of `outputs/room1/best/cams.json` (metres, floor y = 0, +y up). Load it with `roomtwin.views`
(`docs/research/code-map.md`).

| file (local only) | what |
|---|---|
| `work/recon/room1/recon.npz`, `metric_transform.json` | MASt3R 13-view reconstruction in its own frame + the similarity transform into the world frame |
| `work/depth/room1/<IMG>.npz` | per photo at 768×1024 / 1024×768: `depth_m` (z-depth), `normal_cam`, `mask`, `agree`, `violate`, `K`, `R`, `t` |
| `work/recon/room1/points.npz` | 2.73 M points: `xyz`, `rgb`, `normal`, `view` (index into `names`), `session` |
| `outputs/room1/depth/stats.json` (tracked) | all numbers below |

```bash
# environment (one for both models, ~0.9 GB, cloned from uv's cache)
uv venv --python 3.12 envs/mast3r && ln -s mast3r envs/monodepth
uv pip install --python envs/mast3r torch==2.15.0 torchvision numpy scipy opencv-python-headless pillow exifread einops roma \
  trimesh matplotlib tqdm huggingface-hub safetensors scikit-learn pyyaml pytest click \
  "utils3d_moge @ git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37"
echo "$PWD/third_party/MoGe" > envs/mast3r/lib/python3.12/site-packages/moge_checkout.pth
# 15 min, 3 min, 3 min on the (busy) M1 Pro
python3 roomtwin/gpulock.py -- envs/mast3r/bin/python methods/mast3r/run.py --out work/recon/room1 --variants exif
python3 roomtwin/gpulock.py -- envs/monodepth/bin/python methods/monodepth/run.py --model moge2 --num-tokens 6400 --out work/mono/room1
.venv/bin/python -m roomtwin.metric_depth      # --check-only re-runs the checks
```

Weights: `naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric` and `microsoft/moge-2-vitl-normal`. The MoGe authors moved
their weights from `Ruicheng/` to `microsoft/` on 2026-12-11 (same SHA-256 `280741fd…`, and the official GitHub README
points there) and relicensed them **CC BY-NC-SA 4.0: non-commercial only**. MASt3R's are non-commercial too.
MoGe-3 needs FlexGEMM / Triton, which has no macOS build, so it was not tried.

## Do the new cameras match the old ones?

Yes. After one similarity transform, the 13 cameras differ from `cams.json` by 0.05 mm median / 0.31 mm max in position
and 0.003° median / 0.005° max in rotation. The comparison does react to real differences (the old 6-view run differs by 1–8 mm).
This shows that the pipeline was restored, not that the cameras are independently right: same photos, same weights, same
objective. So the old `cams.json` stays the frame. (`--variants exif` skips two focal-length diagnostics that never reach
`recon.npz`; the pair cache, 1 GB, was deleted.)

## How good is the depth?

| check | result |
|---|---|
| same surface seen by two photos of a session (differences > 10 % are occlusion, left out) | 0.13–0.53 % median per photo, i.e. roughly 0.3–1 cm at 2–3 m; p90 1–5 % |
| closed MacBook on the desk vs triangulated corners (78.86 cm) | −0.05 cm median, worst photo −0.13 cm |
| MacBook on the purifier (48.51 cm) | −0.23 cm median, worst photo −0.96 cm (IMG_7281, the 0.5x photo) |
| floor | 0.0 cm, MAD 0.12 cm (not independent: the floor plane is a fitting target) |
| ceiling, desk wall, wardrobe wall, mattress wall, door wall vs `shell.json` | −1.0, −0.4, +0.3, −0.9, +1.4 cm |
| window alcove (walls 0 and 5) vs `shell.json` | **−6.8 and −4.0 cm** (behind the shell plane). Seen obliquely in 2–3 photos; neither source is reliable there |
| flying pixels at object borders | 0.004–0.2 % of pixels |
| depth borders on photo edges (4 photos, raw MoGe) | 87 % within 1.5 px (27 % by chance) |

The shell planes and the lid corners come from MASt3R cameras too, so these checks catch bad depth, not a wrong scale.
There is still no tape measurement of this room.

**What changed versus the November recipe** (`docs/fusion.md`): the old local correction copied MASt3R's 16-px blocks and
its wrong patches on white walls into the depth. The new one is a smooth field per surface, fitted robustly, plus one
round in which the photos correct each other. All variants use the same inputs; "bend" is the angle between MoGe's normals
and the depth surface's own normals (raw MoGe: 17° p90, so ~18° is the floor):

| correction | bend p90 | lid error, worst photo | photo-to-photo median / p90 | looks through a surface another photo sees |
|---|---|---|---|---|
| quadratic fit only | 17° | 7.0 cm | 1.14 / 5.2 % | 12.0 % |
| old (bilateral, 48 then 12 px) | **31°** | 3.0 cm | 0.44 / 3.7 % | 7.2 % |
| smooth surface field | 18° | 1.2 cm | 0.45 / 3.2 % | 6.3 % |
| **+ photos correct each other, tight outlier scale (used)** | 18° | 1.0 cm | **0.25 / 2.5 %** | 5.3 % |

6400 instead of 3600 ViT tokens gave crisper borders (flying pixels 1.25 → 1.01 %) at the same metric agreement.

## What to know before using it

- **Normals are for shape, not for exact orientation**: every plane leans by its own 1–7° (floor ~3°, desk wall ~5°). It is not a
  per-photo rotation, so it cannot be calibrated away. Snap furniture to `shell.json`'s `ea` / `eb` / up.
- `mask` is almost always true. For suspicious pixels use `violate > agree` (another photo looks through that point).
- Filled holes: the ring light is a disc in most photos (MoGe fills the ring). Its distance is right to a few cm.
- Mirror and black TV: the mirror came out as a flat panel, the TV as a plane. Good for modelling, but it is the network's guess.
- IMG_7293 (over the monitor's edge) needed the largest correction: raw MoGe was ~20 % off between desk and background.
  Afterwards it agrees with the others (0.53 % median).
- **`shell.json` simplifies the desk wall (wall 2)**. In the depth it is two planes: the main part 0–3 cm behind the shell
  plane, and from 3.19 m along the wall (`s` from `A3`) to the mattress corner a part that stands 7–8 cm in front of the shell plane. A ceiling beam runs along the top: underside at y = 2.51 m, front 3–5 cm in front of the shell plane.
