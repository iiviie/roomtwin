# outputs/room1/best — current best metric reconstruction of room1

**method: MASt3R sparse global alignment, EXIF-frozen intrinsics, all 13 photos** (`outputs/room1/mast3r_13`,
`methods/mast3r/run.py --out outputs/room1/mast3r_13`).

- views: session A IMG_7280–7285 (MacBook on the air purifier) + session B IMG_7287–7293 (~1.5 h later,
  MacBook moved onto the desk, purifier moved next to the suitcase). Complete pair graph (156 directed pairs).
- scale: TWO independent MacBook rulers (31.26 x 22.12 cm lid), each triangulated only from its own session:
  purifier 0.8876 m/unit, desk 0.8832 m/unit (desk vs purifier −0.50 %); the metric transform uses the JOINT
  scale 0.8854 (one scale + one rigid pose per placement, pooled least squares).
- metric frame: floor y = 0, +y up, origin on the floor below the **purifier-placement** lid centre (session A),
  +x along that lid's width (same frame convention as the old 6-view result).

Why this one (see `outputs/room1/report.md`):
- cameras vs independent per-image MacBook PnP: rot 0.51° / pos 1.1 cm median (session A), 0.48° / 0.6 cm (session B);
  lid aspect +0.30 % (A) / −0.05 % (B);
- the two rulers agree to 0.5 % → no meaningful scale drift between the purifier and the desk regions;
- ground truth: purifier top + lid 48.5 cm vs 48.55 cm (−0.1 %); MacBook on the desk 78.9 cm above the floor
  (desk top ≈ 77.3 cm) vs the user's estimate 73.5 ± 3 cm (+5 %, also +4.8 % with the desk ruler alone, which lies
  on the desk itself, so this is not scale drift — the estimate is probably a few cm low; tape-measure it).
- covers the desk side of the room far better than the 6-view run; ceiling 2.86 m, walls 89.4–89.7° apart.
- runner-up VGGT on the same 13 photos (`outputs/room1/vggt_13`) fails the drift test: desk vs purifier ruler
  +3.3 %, desk-lid aspect −3.4 %, camera rot up to 3.6° — internally distorted, not used.

Caveats: moved objects are reconstructed twice (purifier at its session-A spot from A views and next to the
suitcase from B views; the MacBook on the purifier and on the desk; chair / small desk items may be doubled).
Camera poses are unaffected (errors above), but fused geometry should prefer one session per moved object.

Files (`recon.npz`, `metric.ply` are symlinks into `../mast3r_13/`):
- `recon.npz` — shared recon format (`roomtwin/recon_format.py`), arbitrary MASt3R frame, incl. per-view
  `depth_<name>` / `conf_<name>` at working res (384x512 portrait / 512x384 landscape)
- `metric_transform.json` — `x_metric = scale * R @ x_recon + t`; also per-ruler scales (`rulers`), lid corners
  of both placements in the metric frame, cameras in the metric frame
- `metric.ply` — scaled + gravity-aligned points (metres)
- `cams.json` + `viewer_imgs/` — cameras in the metric frame for the viewer (`python -m roomtwin.export_viewer`)
- `meta.json` — backend run metadata
