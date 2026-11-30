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
