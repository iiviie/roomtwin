# objfit_probe (research code, not the product)

The product version of the fit is `roomtwin/fit/`: it replaces `fit.py`, `tri.py` and the old depth check here (now `roomtwin/fit/checks.py`).
`fit.py` and `tri.py` stay only because `sam_masks.py`, `hybrid_prep.py`, `fit_mesh.py` and `floor.py` import them.
Do not copy numbers from `fit_result*.json` into a room.

Evidence for `docs/research/clean-objects.md`. Pixels in the keypoint files are for photos resized to max side 1536.

| file | what |
|---|---|
| `keypoints_*.json` | named keypoints read from the photos (pass 1; zoomed pass 2 for the desk; zoomed chair) |
| `tri.py`, `floor.py` | triangulation with `cams.json`; single-view ray + plane contacts |
| `fit.py [--pass2]` | parametric fit; results in `fit_result*.json`. Prefer `params_keypoints_only` over `params` (edge step) |
| `albedo.py` | naive colour ratios (shown not to work) |
| `sam_masks.py`, `midi_mps.py`, `fit_mesh.py` | SAM 2.1 masks, MIDI-3D on MPS, silhouette + depth placement (run from `work/research-objects`, env `envs/objgen`) |
| `blender_probe.py` | assembles and renders the test room |
| `drape.py` | cloth drape test (shown not to look good) |
| `vlm_probe.py` | `claude -p` keypoint prompt; unverified because the CLI login had expired |
