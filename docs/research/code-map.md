# Code map (2026-12-23): what exists, what to build on, what to leave alone

Read this before writing code for the clean-room-from-objects + composition work. New code should start from
`roomtwin/views.py`; most of the rest was built for the fused mesh and the splats, which are no longer the product.

## Conventions (one set, everywhere)

- **World**: metres, floor y = 0, **+y up**, right-handed, origin on the floor below the session-A MacBook lid.
  Defined by `outputs/room1/best/cams.json`. Desk wall is at z ≈ −1.8 (looking at it means looking toward −z, +x is
  right), window wall x ≈ −2.8, mattress wall x ≈ +2.2, door wall z ≈ +1.3, ceiling 2.858 m.
- The room's walls are turned **1.85°** from the world axes (`shell.json: frame.ea / frame.eb`). Place wall-aligned
  objects with `ea`/`eb`, not with x/z.
- **Blender** is z-up: (x, y, z) → (x, −z, y), `views.YUP_TO_ZUP`. The glTF importer already does this; do it yourself
  only when you create objects from the JSON files.
- **Cameras**: OpenCV (x right, y down, z forward), `x_cam = R @ x_world + t`, `C = -R.T @ t`. `view.cam_to_world_gl()`
  gives the −z-forward matrix that Blender and three.js want.
- **Pixels**: EXIF-oriented full resolution, x right, y down, continuous (centre of the first pixel = 0.5). `K` has
  cx = W/2. The one exception is `fuse_common.View.K`, which is in pixel-index coordinates (centre of first pixel = 0).
- **Depth** is z-depth, not distance along the ray.
- **Lens**: 35 mm-equivalent focal f35 → `f_px = f35 / 43.27 * diagonal_px`. 1x = 26 mm, 0.5x = 14 mm (13 on the box).
  Phone JPEGs are treated as distortion-free, the 0.5x one (IMG_7281) too.
- **Sessions**: A = IMG_7280–7285 (MacBook on the purifier, mid-room; `view.session == 0`), B = IMG_7287–7293 (~1.5 h
  later: MacBook on the desk, purifier beside the suitcase; `session == 1`). Never average a movable object over both.
  `lights.json` calls them "A" / "B".

## Data that survived the clean-up (tracked JSON, all in the world frame)

| file | content |
|---|---|
| `outputs/room1/best/cams.json` | the 13 cameras: name, K, R, t, width, height. **The frame.** |
| `outputs/room1/best/metric_transform.json` | old MASt3R frame → world, lid corners of both MacBook placements (`rulers.*.corners_metric`). The scale / R / t in it belong to the *deleted* reconstruction, do not apply them to a new one |
| `outputs/room1/best/shell/shell.json` | room polygon `polygon_xz` (L-shape, 6 walls), per wall `A3`,`B3` (floor-line ends), `n3` (normal into the room), `d3`; ceiling height `H`; `openings` (door in wall 4, 0.81 m wide; its 2.03 m height is assumed; a window in wall 5 seen only partly) |
| `outputs/room1/best/lighting/lights.json` | tube light, desk lamp, fairy lights, ring light (off), monitor (off), window: position, size, colour temperature, lumens range, on/off per session, 30 cm illuminance grid at 1.2 m |
| `data/room1/annotations/macbook.json` | hand-annotated lid corners per photo |

Heavy, local only (`work/`, rebuilt by this branch, see `docs/rebuild.md`): `work/recon/room1/recon.npz` (MASt3R),
`work/depth/room1/<IMG>.npz` (metric depth + normals), `work/recon/room1/points.npz` (clean cloud).

## `roomtwin/` module by module

**Build on these**

| module | what it does | reuse |
|---|---|---|
| `views.py` (new) | photos as metric cameras with a depth loader; `scene` is `room1` or a new room `rooms/x` (`scene_paths(scene)` knows all places) | `load_views(scene) -> {name: View}`; `View.project(X) -> px, z`, `.backproject(px, z)`, `.lift(px) -> X, normal, ok`, `.rgb(long_side)`, `.depth() -> DepthMap(.points, .normal_world, .mask)`, `.cam_to_world_gl()` |
| `capture/` (new) | photos of a new room to cameras, scale, walls; the furniture questions and their checks (`docs/capture.md`) | `rooms.Room(scene)`, `tasks.KINDS`, `tasks.check(answers, views)`, `tasks.observations(answers, views)`, `scale.combine(hints)` |
| `metric_depth.py` (new) | MoGe-2 + MASt3R → per-photo metric depth, clean cloud, checks | `surface_correction(D, M, targets)` (bring any depth map to metric targets without denting it), `snap_edges(D, M)`, `checks(scene)` |
| `geometry.py` | planes and rays, numpy only | `ransac_plane(P, thr, normal_prior=, max_angle_deg=, vertical_to=)`, `fit_plane_lsq(P)`, `triangulate_refine(Ps, uvs) -> X, err_px`, `pixel_ray`, `ray_plane` |
| `align.py` | similarity transforms | `umeyama(X, Y) -> s, R, t`, `apply_sim3`, `transform_cameras`, `align_cameras`, `rot_angle_deg` |
| `images.py` | EXIF orientation + focal | `load_photos(dir) -> [Photo]`, `Photo.load_rgb(max_side)` |
| `references.py` | MacBook Pro 14 dimensions | `KNOWN_OBJECTS` (add furniture / phone sizes here) |
| `shell_texture.py` | shell planes as (O, U, V) rectangles with door holes; GLB export | `build_surfaces(geo)` (after `o["y1_model"]` is set, see `shell.load_shell`), `points_in_poly`, `ear_clip`, `wall_rects`. The texturing half is superseded |
| `lighting.py` | light-source inventory and Lambertian light model | `SourceModel.g(P, n, tracer)` → lux per candela at any point (use it to score faces fast), `make_sources(geo)`, `window_g`, `fibonacci_dirs`, `lobe_flux`. 1 500 lines; import single functions, don't extend it |
| `lighting_photometry.py` | EXIF exposure, P3 JPEG → linear, luminance, colour temperature | `read_exposure(path)`, `load_linear(path)`, `luminance_Y`, `planck_xy(T)`, `cct_duv(xy)`, `mired` |
| `lighting_geom.py` | `Tracer(mesh)`: occlusion rays (needs open3d) | `Tracer.cast`, `Tracer.visible(a, b)`, `triangulate(cams, {name: px})` |
| `cleanroom_common.py` | camera helpers + unlit GLB ray caster | `look_at(eye, target) -> R, t`, `lens_K(W, H, f35)`, `novel_poses()` (12 named test poses), `GLBRenderer` (quick look at a GLB without Blender; needs open3d) |
| `gpulock.py` | one heavy job at a time on this laptop | `python3 roomtwin/gpulock.py -- <cmd>` |

**Keep, but only needed when a new photo set comes in** (the metric-scale chain): `recon_format.py`
(`save_recon`, `load_recon`), `annotate.py` (sub-pixel lid corners from rough clicks), `pnp.py` (camera pose from the
lid alone), `scale.py` (metric scale + gravity frame), `verify.py` (the judge: writes `report.md`),
`export_viewer.py` (writes `cams.json`), `shell.py` + `shell_planes.py` (room polygon, walls, openings from the cloud;
needs open3d and a `metric.ply`).

**Partly alive**: `metric_depth.py` uses `fuse_mono.align` and `fuse.consistency_counts`. `fuse_mono.local_correct` and
`fuse.prepare_depths` are the old depth stage: superseded. `fuse_common.py` holds small depth-map tools (`unproject`, `depth_normals`,
`depth_edges`, `write_ply_points`).

**Dead for the new direction** (melted-looking results; kept for the record and the docs): the TSDF / meshing /
texturing part of `fuse.py`, `fuse_texture.py`, `fuse_eval.py`, `fuse_ab.py`, `cleanroom.py`, `cleanroom_mesh.py`,
`cleanroom_tex.py`, `cleanroom_eval.py`, `cleanroom_lama.py`, `export_colmap.py`. Two pieces may still be worth lifting:
`cleanroom_tex.multiband` / `graphcut_labels` (seamless wall and floor textures from several photos) and
`cleanroom_lama` (inpainting behind furniture).

## `methods/`

| folder | what | status |
|---|---|---|
| `mast3r/run.py` | 13-view cameras + depth, the reconstruction everything stands on | **used** (env `envs/mast3r`) |
| `monodepth/run.py` | MoGe-2 (depth + normals) and Depth Pro per photo | **used** (same env; `envs/monodepth` is a link) |
| `colmap/`, `vggt/`, `mapanything/` | A/B back-ends that lost to MASt3R (README table) | dead |
| `splat/`, `splat_difix/`, `splat_geomreg/` | Gaussian splats and their clean-up | dead (look melted away from the photographed viewpoints) |
| `cleanroom/` | shell script for the clean-room A/B | dead |

`viewer/main.js` (1 700 lines, three.js, no build step) is alive: lens presets, frame overlays, measuring, saved shots and
the light preview work on any GLB via `?scene=<url>`. Walls must be named `wall*` / `ceiling` / `floor` for its x-ray mode.

`tests/`: `synth.py` makes a synthetic room with ground truth (z-up, unlike the real frame), `test_views.py` runs on the
real cameras. Run with `.venv/bin/python -m pytest -q tests` from the worktree root. The package is not installed in any
env: it is found through the current directory, so each worktree tests its own code.

## Gotchas

- `.venv` has no torch and no open3d. `envs/mast3r` has torch 2.15 (MPS) but no open3d. Anything that ray casts
  (`Tracer`, `GLBRenderer`, `shell.py`) needs open3d in an env of its own; its TSDF volumes return empty meshes on arm64.
- IMG_7293 is a close-up over the monitor's edge. Earlier stages distrusted its top 30 %; with the rebuilt depth it agrees
  with the other photos.
- `shell.json` misses a 7-8 cm step in the desk wall and the ceiling beam above it, and its window alcove (walls 0 and 5)
  is 4-7 cm uncertain: numbers in `docs/rebuild.md`.
- IMG_7282 is ~0.4 stop brighter than the other session-A photos: compare colours only after exposure correction.
- The wardrobe mirror and the TV are glossy: MASt3R sees reflections there, MoGe a flat panel (used in `work/depth`).
- Never commit photos, crops, textures, renders, `.blend`, `.glb` or `.ply`. The repo is public.
