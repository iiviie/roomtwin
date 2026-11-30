# Room shell (`roomtwin/shell.py`)

A clean, watertight-ish model of the room's *structure* — floor, ceiling, walls, door — textured from the
photos, for planning camera framing. Furniture is not part of the shell; it comes from the fused mesh
(`<method_dir>/fused/mesh.ply`, `roomtwin/fuse.py`) and the two are combined into `scene.glb`.

```bash
.venv/bin/python -m roomtwin.shell                       # default: outputs/room1/best -> outputs/room1/best/shell/
.venv/bin/python -m roomtwin.shell outputs/room1/mast3r  # any method dir (recon.npz + metric_transform.json)
.venv/bin/python -m roomtwin.shell outputs/room1/best --combine-only   # rebuild scene.glb after fused/ changes
```

Outputs (`<method_dir>/shell/`): `shell.glb` (metres, Y-up, same frame as `metric.ply` / `cams.json`;
faces point *into* the room, so from outside the near walls are see-through, giving a dollhouse view),
`shell.json` (plane equations `n·x + d = 0` with n into the room, room polygon in x-z, wall lengths,
ceiling height, openings, every piece of evidence and the checks), `textures/<surface>.jpg` +
`textures/<surface>_mask.png` (255 = seen in a photo, 0 = filled), `scene.glb` + `furniture.ply` (when
`fused/mesh.ply` exists: the fused mesh minus everything within 6 cm of the shell or outside the room),
`check/plan.png`, `check/dollhouse.png`, `check/overlay_<view>.jpg`. Runtime is about 1 min on CPU (13 views).

## Method

1. **Floor / ceiling.** The metric frame already has the floor at y = 0 (`verify`). It is re-fitted as a check
   (tilt 0.01°, 0.4 cm RMS on best). The ceiling is the highest horizontal RANSAC plane with almost nothing above it
   (`geometry.find_ceiling`).
2. **Manhattan yaw.** Open3D normals of planar points: a 4θ histogram gives the dominant wall direction.
   An independent estimate comes from the photos: LSD segments are scored against the two horizontal vanishing
   points of each candidate yaw. On best these give 1.78° and 1.93°, and the mean is used.
3. **Wall candidates.** Peaks of the 1D histogram of point coordinates along each Manhattan axis (normals aligned
   with the axis). Two properties are measured for each peak:
   - **Interior side.** Which side the cameras saw it from, using the per-view depth pixels on the plane.
   - **Structural or not.** A candidate is a wall if, over at least 0.5 m of its length, there is almost nothing
     behind it, *or* if it is the outermost plane in its direction and reaches the ceiling. A window wall has the
     balcony behind it, so it never looks empty. This rejects the wardrobe front, the desk and the open door leaf,
     and keeps the alcove walls.

   Duplicates are merged: the same wall seen inconsistently by different views can appear up to ~10 cm apart.
4. **Room polygon.** The structural coordinates cut the plan into a grid of cells. A cell is inside if at least 35 %
   of it is either floor/ceiling points or free space carved by camera rays from at least 2 views (one view
   alone can be fooled by the wardrobe mirror or the window). The boundary of the largest inside component is
   traced, which gives the L-shaped room here: main room plus a window alcove.
5. **Wall positions** are fused by inverse variance from two sources:
   - **Points.** One robust vote per view: the mode of that view's depth points near the wall. The spread across
     views is the uncertainty. White walls disagree by up to 8 cm between views, so the merged cloud's
     formal error, which is a few mm, is meaningless.
   - **Photos (multi-view plane sweep).** The wall is moved ±20 cm along its normal and projected into all views.
     For each offset, the windowed ZNCC between view pairs is computed, weighted by texture. Only texels that the
     furniture occupancy grid says are visible are used. Skirting, switches, sticky notes and cracks lie exactly
     on the plane; clutter in front of it does not agree across views. The sweep is used only if at least 2 pairs
     agree and the peak stands out.

   An earlier version scanned edges along the projected wall–floor and wall–ceiling lines. It locked onto
   mattress edges and the skirting-board top line, so it was replaced.
6. **Ceiling height.** Fused the same way: points plus a plane sweep. The white ceiling has too little texture,
   so on room1 the sweep is reported but not used. A plane sweep of the floor is a frame check (−0.4 cm).
7. **Openings.** Depth rays that pass *through* a wall plane (ending more than 15 cm behind it) mark an opening,
   and wall-surface hits mark wall. This is rasterised at 5 cm and split into connected components. A component
   that reaches the floor is a door and is cut; others are windows, reported but not cut, because the curtain hides
   most of the glass. For a door, the visible floor of the threshold between the jambs sets the width: oblique
   views see the jamb faces at the inner wall face, which makes through-rays under-read by
   ~thickness·tan(angle). The door top is never visible in any photo, so the cut uses an **assumed** 2.03 m and
   `shell.json` says so.
8. **Texture.** Each plane gets a 5 mm texel grid.
   - **Visibility.** The texel must be in frame and facing the camera. The camera ray must also not be blocked by a
     5 cm voxel occupancy of all non-shell points (dilated by one voxel). The per-view depth maps were tried for
     this and rejected: they put whole white-wall regions tens of cm off, so walls were wrongly marked
     "occluded".
   - **Consensus.** Where 3 or more views see a texel, colour outliers are dropped.
   - **Weights.** Per-texel `(res·cos·border-feather / best)^6`, smoothed by 3 cm to blend seams.
   - **Exposure.** Per-view, per-channel gains solved in log space on overlaps. IMG_7282 is about 30 % brighter than
     the others.
   - **Unobserved texels** get a normalised-convolution colour, a σ ≈ 35 cm blur of what was seen that fades to
     the surface median. They are marked 0 in the mask.
9. **Verification.** An exact ray caster renders the textured shell from every input camera. For each view,
   `check/overlay_<view>.jpg` shows four panels: the photo, the render, the shell edges drawn on the photo, and a
   per-pixel comparison of the reconstruction's depth map against the shell depth. In that comparison, green is
   on the shell, blue is furniture in front, and red is *behind* the shell, which means an opening, a mirror or a
   misplaced wall.

## Results on room1 (13-view MASt3R `best`; 6-view `mast3r` for comparison)

| | best (13 views) | mast3r (6 views) | other evidence |
|---|---|---|---|
| ceiling height | **2.858 m** (±0.5 cm, points) | 2.859 m | report.md: 2.859 m (6-view) |
| wall 1 ↔ wall 3 (wardrobe/desk wall ↔ mattress wall) | **3.85 m** ±2.4 cm | 3.95 m | walls 1/2 photo-validated in both (plane sweep: 32/34 view pairs agree to ≤3 cm on wall 2, peak at +0.4 cm) |
| wall 2 ↔ wall 4 (tube-light wall ↔ door wall) | **3.13 m** ±1.9 cm | 3.21 m | report.md main-wall separation 3.21 m (6-view) |
| wall 3 ↔ window wall 5 (full length incl. alcove) | **4.98 m** | 5.09 m | |
| alcove (wall 0 ↔ wall 4) | 1.37 m | 1.46 m | alcove walls weakly observed (bean bag, curtain) |
| floor area | 13.6 m² | 14.4 m² | |
| wall angles (free fit of adjacent walls; model is exactly 90°) | 88.8–89.4° (long walls), 86–88° (short alcove walls) | 87.9–89.7° | report.md: 88.6–89.4° |
| door to hallway (wall 4) | **0.81 m** (threshold floor); 0.60 m from through-rays (parallax-narrowed) | 0.65 m (rays) | verify landmark `door_opening_width_floor` 0.759 m |
| door height | not observed (≥1.35 m); modelled 2.03 m (**assumed**) | | |
| balcony door / window (alcove end wall) | visible glass only: 0.30 m × 0.2–2.0 m, not cut | 0.40 × 0.15–0.95 m | mostly behind the curtain |
| floor plane-sweep check | −0.4 cm (17/19 pairs) | −0.4 cm | |

`report.md` lists a 3.50 m pair of planes for the 6-view run. That pair is the **wardrobe front** to the mattress wall:
`verify.find_walls` takes the four biggest vertical planes. The shell's structural test rejects the wardrobe
front because the wall behind it is visible. Its real wall behind the wardrobe is 3.95 m (6 views) or 3.85 m
(13 views) from the mattress wall.

**Open issue — walls 3 and 4 differ by ~10 / 7 cm between the 6- and 13-view reconstructions.** The cameras of
the two reconstructions agree to 0.3 % in scale and about 1 cm in position, and walls 1, 2 and the floor and
ceiling agree to 1.5 cm. So this is depth-map disagreement on two white, cluttered walls (mattress, suitcase),
where the plane sweep finds too few textured view pairs (wall 3: 2 pairs, wall 4: none). The one strong pair on
the upper part of wall 3 (IMG_7284–IMG_7292, ZNCC 0.74 against a 0.30 median) supports the 13-view position. So
the room is probably 3.85 × 3.13 m, but treat ±10 cm on those two walls as possible until a tape measure says
otherwise. A tape measurement of the room length/width (`data/room1/measurements.yaml`) would settle it.

Overlay check (best): over the parts of the depth maps that agree with the shell, the median shell−depth
difference is ≤ 1.6 cm in every view. 0–4 % of depth pixels lie *behind* the shell. The highest is IMG_7280 at
3.8 %: the wardrobe mirror and the window. The wireframes sit on the visible wall–floor/ceiling junctions and
corners in the overlays (e.g. `overlay_IMG_7280.jpg`, `overlay_IMG_7283.jpg`, `overlay_IMG_7288.jpg`).

Texture coverage: walls 15–57 %, floor 43 %, ceiling 45 % of the area is seen in some photo. The rest is
behind furniture or outside every view and carries the smooth fill (see the masks). Known artefacts:
- the black monitor and the lamp glow on the desk wall: the monitor is within the 8 cm wall margin of the
  occupancy grid;
- fairy-light wires as thin dark lines;
- blocky visibility edges (2 cm visibility grid, 5 cm voxels).

## Combining with the fused furniture mesh

`scene.glb` = `shell.glb` + `furniture` node (fused mesh cropped to the room interior, minus the 6 cm shells of
walls/floor/ceiling, keeping its vertex colours). Both are in the same metric frame, so no alignment is needed.
Run `--combine-only` after `roomtwin.fuse` updates `fused/mesh.ply`.
