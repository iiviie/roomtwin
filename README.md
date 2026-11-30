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

## A/B results on room1 (6 photos, MacBook Pro 14" as the ruler)

Scale-free checks first; a method can't pass these by being re-scaled.

| method | lid aspect err | camera rot err (med) | camera pos err vs MacBook-PnP (med) | leave-one-out scale Δ | ceiling | notes |
|---|---|---|---|---|---|---|
| **MASt3R** (sparse GA, EXIF K) | +0.46% | 0.40° | 1.3 cm | 0.23% | 2.86 m | best overall; walls 88.6–89.4° apart |
| COLMAP (DSP-SIFT) | +0.32% | 0.60° | 2.7 cm | 0.26% | – | accurate but only ~1k points |
| VGGT | −0.70% | 1.3° | 2.5 cm | 1.0% | – | fast (44 s), looser cameras |
| MapAnything (EXIF K) | −0.27% | 2.4° | 7.0 cm | – | 3.33 m | better with K, still internally stretched (camera vs lid scale −8%) |
| MapAnything (no K) | +0.36% | 3.0° | 12.7 cm | 2.1% | 3.53 m | internally distorted; native scale 10% small |

Full numbers: `outputs/room1/report.md`.
