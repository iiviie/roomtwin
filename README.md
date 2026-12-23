# roomtwin

Turn a handful of ordinary phone photos of a room into a **metric (1:1 scale) 3D model**, using one
object of known size that appears in the photos (e.g. a closed MacBook) as the ruler. Then fly a
virtual camera around the model to find good recording angles and backdrops before moving anything.

No LiDAR, no depth sensor: just images + EXIF + a known object.

## How it works (short version)

1. **Intrinsics from EXIF** – focal length (35 mm-equivalent) gives each photo's camera matrix.
2. **Multi-view reconstruction** – several interchangeable back-ends are A/B tested
   (feed-forward multi-view models and classic SfM); all write the same `recon.npz` format.
3. **Metric scale from a known object** – the reference object's corners are located in every photo,
   triangulated, and the model is scaled so the object has its true size.
4. **Self-verification** – scale-free checks (object aspect ratio, planarity, camera-pose agreement
   with per-photo PnP on the object, Manhattan walls) plus cross-method scale agreement and,
   when available, your own tape-measure readings.
5. **Viewer** – browser viewer with phone-lens FOV presets, 16:9 / 9:16 frame overlays and a
   click-to-measure tool.

Status: work in progress. See `docs/` for the method log and A/B results.

## Your own room

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv -e . pytest
.venv/bin/roomtwin doctor                                    # what is installed, what is missing, how to get it
.venv/bin/roomtwin new ~/Desktop/photos --out rooms/x        # cameras, scale, walls: about 15 minutes for 14 photos
.venv/bin/roomtwin objects rooms/x --tasks                   # the furniture: somebody with eyes names corners, the program checks them
.venv/bin/roomtwin status rooms/x                            # what is done and what comes next
```

In Claude Code, "turn the photos in ~/Desktop/photos into my room" does the same, reading included. Without a ruler all sizes can be up to about 10 %
too large or small; one measured length (`--known "ceiling=2.60"`, also later) brings that to about 2 %. How it works and how exact it is: [docs/capture.md](docs/capture.md).
Photos, crops and renders of the room stay in `rooms/x/private` and `rooms/x/work`, which git ignores.

Room photos are not committed (see `.gitignore`); put your own in `data/<scene>/images/`.

## The first room (room1), step by step

The same room as a Blender file with separate objects, measured furniture and its real lamps: [docs/room1.md](docs/room1.md) (`rooms/room1/build.sh`).

What follows is the older, manual way with a known object as the ruler and a browser viewer.

```bash
# 1. a reconstruction back-end (each has its own env under envs/, see methods/<name>/run.py)
python3 roomtwin/gpulock.py -- envs/mast3r/bin/python methods/mast3r/run.py
# 2. annotate the reference object's lid corners once (data/<scene>/annotations/macbook.json), then
.venv/bin/python -m roomtwin.verify outputs/room1          # scale + align + verify every method -> report.md
.venv/bin/python -m roomtwin.export_viewer outputs/room1/mast3r
# 3. view
python3 -m http.server 8770   # open http://localhost:8770/viewer/?ply=outputs/room1/mast3r/metric.ply
```

## Viewer

`viewer/` is a static three.js page (no build step): serve the repo root and open
`http://127.0.0.1:8770/viewer/?ply=outputs/room1/best/metric.ply` (`python3 -m http.server 8770 --bind 127.0.0.1`).

- **Representation switcher** (Points / Mesh / Shell / Scene / Splat, key `P`, URL `&rep=`): files are found next to
  the ply — `fused/mesh.glb|ply`, `shell/shell.glb`, `shell/scene.glb`, `splat/scene.{spz,splat,ply}` (else the newest
  `splat/runs/*/scene.*`), `lighting/lights.json`; override any with `&mesh= &shell= &scene= &splat= &lights=`.
  Default: scene > splat > mesh > points > shell. Switching keeps the camera; "Rescan" picks up files that appeared later.
- **Splats** render with [Spark](https://sparkjs.dev) 2.4.0 inside the same scene and camera, so the lens/frame
  overlay, photo-snap overlay, bookmarks and mini-map all work on them; measuring on a splat picks the point cloud.
- **Measure** hits the drawn mesh (mesh / scene), the nearer of shell and cloud (shell), or the cloud (points / splat).
- **Shell / scene**: *X-ray walls* hides every wall seen from outside (dollhouse view), *Ceiling* toggles the ceiling.
- **Lights** (if `lights.json` exists): gizmos coloured by colour temperature, labels with type / CCT / on-off per
  photo session, and an **approximate** *Preview lighting* mode for mesh / shell / scene (three.js lights at the
  estimated positions in physical units, white-balanced like the photos, no shadows; *Neutral clay* shows only the
  estimated light). Fake example for the synthetic room: `viewer/test/lights.json`.
- Recording camera: 0.5× / 1× / 2× iPhone lens presets, 16:9 / 9:16 / 4:3 frames, walk / orbit, height in cm,
  saved shots, a source-photo snap view with photo overlay to check alignment.
- Screenshots: `viewer/screenshots/` (synthetic room); real-room screenshots stay local in `viewer/screenshots/room1/`.

## A/B results on room1 (6 photos, MacBook Pro 14" as the ruler)

Scale-free checks first; a method can't pass these by being re-scaled.

| method | lid aspect err | camera rot err (med) | camera pos err vs MacBook-PnP (med) | leave-one-out scale Δ | ceiling | notes |
|---|---|---|---|---|---|---|
| **MASt3R, 13 views** (2 rulers) | +0.30% | 0.49° | 0.9 cm | – | 2.86 m | **current best** — purifier ruler vs desk ruler agree to 0.5% (no scale drift); walls 0.8° from square |
| MASt3R, 6 views (sparse GA, EXIF K) | +0.46% | 0.40° | 1.3 cm | 0.23% | 2.86 m | best overall; walls 88.6–89.4° apart |
| COLMAP (DSP-SIFT) | +0.32% | 0.60° | 2.7 cm | 0.26% | – | accurate but only ~1k points |
| VGGT | −0.70% | 1.3° | 2.5 cm | 1.0% | – | fast (44 s), looser cameras; with 13 views its two rulers disagree by 3.3% (drift) |
| MapAnything (EXIF K) | −0.27% | 2.4° | 7.0 cm | – | 3.33 m | better with K, still internally stretched (camera vs lid scale −8%) |
| MapAnything (no K) | +0.36% | 3.0° | 12.7 cm | 2.1% | 3.53 m | internally distorted; native scale 10% small |

Full numbers: `outputs/room1/report.md`.

## From point cloud to a usable model (room1, 13 photos)

The raw MASt3R cloud is accurate but noisy and full of holes. Four stages turn it into something to frame shots in;
each keeps the metric frame (floor y=0, metres) and has its own A/B log in `docs/`.

| stage | what it does | result | doc |
|---|---|---|---|
| **Fusion** (`roomtwin.fuse`) | MoGe-2 monocular depth aligned to MASt3R per view (log-scale fit + local correction), floor prior, multi-view consistency (later session wins for moved objects), tiled TSDF at 1.5 cm, best-view photo textures | holes 8.5–14% → ~5% per view, edge-F 0.63 → 0.72; walls move ≤ 0.4 cm, desk MacBook 78.98 vs 78.86 cm triangulated; thin objects (fan, stand, cables) lost | [docs/fusion.md](docs/fusion.md) |
| **Room shell** (`roomtwin.shell`) | Manhattan wall / floor / ceiling planes, free-space carving, door & window openings, photo-projected textures; `scene.glb` = shell + fused furniture | L-shaped room 3.85 × 3.13 m main area (4.98 m long), 13.6 m², ceiling 2.86 m, door 0.81 m | [docs/shell.md](docs/shell.md) |
| **Gaussian splats** (`methods/splat`) | Brush 0.3.0 on Metal, init from the metric cloud, 13 views, 7k steps (~18 min on an M1 Pro), needle pruning | 420k splats, train PSNR 26.5 / SSIM 0.90, held-out view 18.4 dB; most photo-like novel views of the photographed half of the room; lid top at 49.0 cm (truth 48.6) | [docs/splats.md](docs/splats.md) |
| **Lighting** (`roomtwin.lighting`) | EXIF photometry (ISO / shutter / aperture → luminance), light sources triangulated across photos, colour temperature from the iPhone's white balance, inverse Lambertian fit | tube light ~5500 K, desk lamp ~2700 K, fairy lights on; ring light and monitor off; window on the left wall; face illuminance ~75–135 lx (approximate, ±~0.1 EV calibration spread) | [docs/lighting.md](docs/lighting.md) |

| **Clean room** (`roomtwin.cleanroom`) | Shell planes with 4 mm multi-band-blended textures (per-photo exposure gains, graph-cut seams), never-seen areas filled with LaMa (marked in `*_seen.png`), cleaned & re-textured furniture, hallway box behind the door | no holes (was 1–4%), photo-pose PSNR 16.9 → 18.4, 11/13 views better; thin objects still flat decals | [docs/cleanroom.md](docs/cleanroom.md) |
| **Splat + Difix** (`methods/splat_difix`) | Novel-view renders cleaned by NVIDIA Difix (single-step diffusion, on MPS fp16), filtered for hallucinations, fed back as pseudo views in 2 progressive Brush finetune rounds | held-out LPIPS 0.257 → 0.248, SSIM 0.666 → 0.689; wall smudges / floaters mostly gone; non-commercial licence | [docs/splat_difix.md](docs/splat_difix.md) |
| **Geometry-regularised splat** (`methods/splat_geomreg`) | metalsplat (PyTorch/Metal) with MoGe-2 depth + normal + free-space losses, flat Gaussians, per-photo exposure, shell-fill init | best held-out numbers (SSIM 0.710, LPIPS 0.233), no black walls, but flatter walls and a black doorway blob in novel views | [docs/splat_geomreg.md](docs/splat_geomreg.md) |

Which to use in the viewer (it picks these by default): **Splat** = `splat_difix`, the most photo-like; **Scene** =
`cleanroom/scene.glb`, hole-free, measurable, supports the lighting preview; **Points** is the raw, most honest geometry.
With only 13 photos every method still struggles away from the photographed viewpoints; a slow video walkthrough
(hundreds of frames) is the biggest remaining lever.

### Ground truth so far (room1)

No tape measure was available, so: purifier = Honeywell Air Touch V2 spec height (47 cm) + 1.55 cm MacBook;
desk = user estimate of 2.3–2.4 MacBook widths (71.9–75.0 cm).

| method | purifier top + lid (48.6 cm) | desk top, front-right corner (≈73.5 cm) | desk top, back-right corner (≈73.5 cm) |
|---|---|---|---|
| MASt3R | 48.9 cm (+0.7%) | 75.9 cm (+3.2%) | 79.8 cm (+8.6%) |
| VGGT | 47.6 cm (−2.0%) | 72.8 cm (−0.9%) | 76.1 cm (+3.5%) |
| COLMAP | 49.4 cm (+1.7%) | 76.9 cm (+4.6%) | 80.8 cm (+10.0%) |
| MapAnything (K) | 56.3 cm (+15.9%) | 82.2 cm (+11.9%) | 87.4 cm (+19.0%) |

**Desk height, settled by the second ruler.** In the 13-photo set the MacBook lies flat on the desk, so it measures the
desk directly: MASt3R puts the lid top at 78.9 cm above the floor, i.e. the desk top at ≈77.3 cm (≈2.47 MacBook widths).
The earlier "2.3–2.4 MacBooks" estimate was a few cm low; the desk-ruler-only scale gives the same answer (+4.8% vs the estimate), so this is not scale drift.
