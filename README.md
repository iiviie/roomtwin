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

Room photos are not committed (see `.gitignore`); put your own in `data/<scene>/images/`.

## Quick start

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv -e . pytest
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
