# outputs/room1/best — current best metric reconstruction of room1

**Status: EARLY version (6 views, session A only).** Will be replaced by a 13-view joint reconstruction
(sessions A+B, two MacBook placements) once it is verified.

- method: MASt3R sparse global alignment, EXIF-frozen intrinsics (`methods/mast3r/run.py`)
- views: IMG_7280–7285 (session A, MacBook lying on the air purifier)
- scale: MacBook lid (31.26 x 22.12 cm) triangulated from all 6 views, Sim3 fit; scale = 0.9797 m / recon unit
- why: best scale-free checks of all backends (lid aspect +0.46 %, camera rot err 0.40°, pos err 1.3 cm vs per-image PnP);
  ground truth purifier top+lid 48.9 cm vs 48.55 cm (+0.7 %); desk top reads +3..+9 % high (possible scale drift away from the ruler).

Files (`recon.npz`, `metric.ply` may be symlinks into the method directory):
- `recon.npz` — shared recon format (see `roomtwin/recon_format.py`), arbitrary MASt3R frame, incl. per-view `depth_<name>` / `conf_<name>` at working res (384x512)
- `metric_transform.json` — `x_metric = scale * R @ x_recon + t`; metric frame: floor y=0, +y up, origin on the floor below the lid centre
- `metric.ply` — scaled + gravity-aligned points (metres)
- `cams.json` + `viewer_imgs/` — cameras in the metric frame for the viewer (`python -m roomtwin.export_viewer`)
- `meta.json` — backend run metadata
