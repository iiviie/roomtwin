# Clean, separate objects from posed photos

Question: how do we turn 13 posed photos of a cluttered room into clean, separate, correctly sized objects on a 16 GB
M1 Pro without CUDA, in a way that also works for other rooms? Research date: 2026-12-23. Everything marked **measured**
was run here on room1 with `methods/objfit_probe/`. Everything else is read from the linked pages.

## Decision

Build every object from a **parametric builder** whose parameters are solved from **named keypoints** (written by a
vision-language model, or clicked by the user) in **two passes, the second on zoomed crops**, using the metric cameras we
already trust. Metric depth is an extra term when it exists.

1. **Hard furniture and fixtures: parametric builders in bpy.** Sizes come from the fit, never from a guess.
2. **Shapes that are tedious to code but standard (monobloc chair, pillows): CC0 Poly Haven models** scaled to the fitted
   points, with our own material on top.
3. **Soft, messy things: a blob plus cloth sheets laid by a small numpy drape solver** (`drape.py`, 7 s). Never the
   reconstructed mesh, and not Blender's cloth simulation.
4. **Small clutter: counted, placed proxies** (cylinder, box, book, cable) from a short list. Anything under 4 cm is dropped.
5. **Image-to-3D generation: optional plug-in, off by default.** See the test below.
6. **Materials: procedural PBR.** Rectified photo crops are used only for flat printed things (sticky notes, posters, book
   covers), and they stay local.

Why this wins: it is the only option that gives straight edges, true size, separate named objects, real materials and a
small .blend, and it runs in seconds. The fitted faces agree with independent depth to about 1 cm (median), and the room
rendered from the photo's own viewpoint is recognisable at a glance.

## What the photos contain

Views are the IMG numbers. Session A is 7280-7285, session B is 7287-7293.

| object | useful views | treatment |
|---|---|---|
| wardrobe, 2 doors, drawer, mirror, patterned door | 7280 7281 7282 7285 | builder `wardrobe` |
| desk with drawer pedestal | 7280 7281 7285 7287 7288 7291 | builder `desk` |
| folding side table left of the desk | 7280 7285 7289 7290 | builder `table` (X legs) |
| screen (32" TV used as monitor) | 7280 7281 7285 7287-7291 | builder `screen` |
| plastic armchair + 2 cushions | 7280 7281 7285 7289 7291 7293 | CC0 chair + `cushion` |
| ring light on tripod | 7280 7281 7285; moved in 7293 | builder `ring_light` |
| desk lamp, table lamp | 7287-7291 | builder `lamp` |
| air purifier | A: 7280-7285; moved in 7293 | builder `rounded_box` |
| suitcase, lying flat, slightly open | 7281 7282 7283 7293 | builder `suitcase` |
| bean bag buried in clothes, second small bag | 7281 7282 7293 | `blob` + cloth simulation |
| floor mattress, blanket, pillows | 7281 7283 7284 | `mattress`, `draped_sheet`, CC0 pillows |
| folding floor table | 7280 7281 7284 | builder `table` (U legs) |
| ceiling fan | **7281 only** | builder `fan`; one view + ceiling plane |
| tube light, switch plates, smoke detector | 7280 7281 7285 | wall fixtures |
| ceiling beam, skirting | 7280 7281 7282 7284 | shell add-ons |
| curtain on rod, glazed balcony door | 7281 7282 | `curtain`, `glazed_door` |
| room door, open; door behind the wardrobe | 7283; 7280-7282 | `door` |
| sticky notes, fairy lights, wall wires | 7280 7285 7289 | `note_grid`, `string_lights` |

Two facts that shape the design:

- **Objects move between sessions.** The purifier, the MacBook and the tripod did. In 7293 the tripod stands near
  x = -0.27, z = 0.60, against x = 0.31, z = -1.55 in session A (measured). Every object therefore needs a pose per
  session, and the fit may only mix views of one session for movable things.
- **Depth is not guaranteed to exist.** `recon.npz`, the depth maps and the meshes were missing from disk when this was
  written, and only the JSON files survived. The fit must run from photos + `cams.json` + `shell.json`. Depth is a bonus.

## Measured: keypoints, triangulation and fit

The keypoints were read by me (a Claude model, in session) from gridded 1152 x 1536 copies. This stands in for the
`claude -p` step. **`claude -p` itself could not be tested: the CLI login on this machine has expired**, and the owner must
run `claude auth login`. The flags in `vlm_probe.py` were accepted, but the structured output is unverified.

| test | result |
|---|---|
| Pass 1, whole photo with grid, 30 points, 86 observations | median residual 2.2 px, p90 6.9 px (at 1536 px) |
| Pass 2, zoomed crop with grid, chair, 7 points, 20 observations | median **0.65 px**, p90 1.8 px |
| Points that must be on the floor (y = 0) | wardrobe -2.3 to -0.4 cm, desk pedestal -0.3 cm, chair feet +1.4 to +2.9 cm |
| Beam underside from two photos and the wall plane | 2.477, 2.481, 2.467 m |
| Two views from almost the same spot (7280 + 7281 only) | useless: 1-sigma up to 146 cm |

The last row matters: 7280 and 7281 are 9 cm apart. A point seen only by them needs a plane constraint.

Parametric fit (`fit.py --pass2`, 6 s for all five objects, one CPU process). Only the desk was re-read in pass 2:

| object | width | height | depth | keypoint residual | edge distance, before -> after edges |
|---|---|---|---|---|---|
| wardrobe | 0.933 | 1.998 | 0.408 | 3.4 px | 2.0 -> 1.0 px |
| desk, pass 1 | 1.227 | 0.760 | 0.592 | 6.2 px | 2.0 -> 1.0 px |
| **desk, pass 2** | 1.216 | **0.771** | 0.559 | 5.5 px | 1.0 -> 1.0 px |
| screen | 0.734 | 0.433 | (thin) | 7.1 px | 1.5 -> 1.0 px |
| suitcase | 0.694 | 0.276 | 0.492 | 7.0 px | 2.0 -> 1.0 px |
| floor table | 0.391 | 0.246 | 0.547 | 7.3 px | 2.0 -> 1.0 px |

- **Independent check:** the bezel says realme, and the 32" model is listed at 730 x 432 mm without its stand. The fit
  gives 734 x 433 mm, so **+0.5 % and +0.2 %**. The model was not known to the fit. (The exact variant is an inference.)
- **Desk height:** 0.771 m after pass 2, against 0.773 m from the MacBook lying on it. Pass 1 gave 0.760 m, because three
  clicks were off by 13-33 px. Leave-one-view-out error fell from 9.9 to 3.1 px.
- **Independent check with depth.** MASt3R was re-run by another agent during this work, so I measured how far its depth
  points inside each visible face lie from the fitted plane (`check_depth.py`, 13 faces, median over views):

  | keypoints | without edge step | with edge step |
  |---|---|---|
  | pass 1 only | 2.1 cm | 2.1 cm |
  | desk from pass 2 | **1.05 cm** | **1.05 cm** |

  Desk faces moved from +3.8 / +2.4 cm to +0.4 / +0.2 cm. Two caveats: the depth has its own errors, and the offsets are
  nearly all positive, so there may be a shared bias of about 1 cm. The suitcase end face is off by 9 cm, because the wheels
  stick out there and my corner click was poor.
- **The edge step brings nothing measurable.** It halves the distance to image edges, which is what it optimises, but it does
  not get closer to the depth, and the keypoint residual rises on four of five objects. Its formal sigmas (1-2 mm) are far
  too optimistic. Use the time for pass 2 instead.
- Overlays on the photos look right by eye on all five objects. They stay local.

Naive colours do **not** work. Object patch divided by a nearby wall patch varied between views by 3x (floor), 31x
(wardrobe side) and 36x (chair), because of gloss and local light. The material section handles this differently.

## Options compared

### (b) Image-to-3D generators

| model | licence | weights | on Apple Silicon | verdict for this Mac |
|---|---|---|---|---|
| SAM 3D Objects (Meta) | SAM License, manual approval on HF | 13.2 GB | community MLX port, 8-bit 4.6 GB; no memory or time published | best fit in principle, since it was built for occluded objects in real photos. Blocked until the owner requests access |
| TRELLIS.2-4B | MIT; DINOv3 has its own licence | 16.2 GB | MPS port: 17.5-18.5 GB peak on an M1 Max 64 GB, 5 min without texture, texture bake 66-224 min and noisy | too big for 16 GB |
| Hunyuan3D-2mini / 2.1 | Tencent community licence, not valid in EU, UK, South Korea | 3.8 GB / 14.9 GB | 2.1 port: 5.7 min shape on an M4 Pro 24 GB; textures swap about 8 GB | plausible for shape only; owner must accept the licence |
| TripoSG 1.5B | MIT | 8.0 GB | pure PyTorch; no published Mac numbers found | plausible, but over my 6 GB test limit |
| MIDI-3D | Apache-2.0 | 5.1 GB | pure PyTorch; see test | tested below |
| TripoSplat (June 2026) | MIT | 4.5 GB | community Core AI port, about 2 min | outputs splats, which is the look we are leaving |
| Pixal3D (2026) | tagged MIT, reports conflict | 46 GB | MLX port in development | too big |
| Hi3D v1.0 | own licence | 3.8 GB at 512 | MLX, 6.5 GB peak, about 2 min on an M5 | refines an existing mesh, does not create one |
| SF3D / SPAR3D | Stability licence, gated | 4.0 / 7.3 GB | not checked | older, single clean object |

All of these share one weakness here: the output has arbitrary scale and pose, invented backs, and baked or missing
materials. You still need our keypoints to place it. They only help with organic shapes.

GENERATOR_TEST_PLACEHOLDER

### (c) Retrieval

- **Poly Haven: yes.** CC0, open API, 522 models, 877 textures (queried today). It lists real dimensions in mm. Matches
  for this room: `plastic_monobloc_chair_01` (0.64 x 0.63 x 0.88 m, 3.4k polygons, 2 MB), `ceiling_fan`,
  `throw_pillows_01`, `trashbag`, `desk_lamp_arm_01`. The real chair's back is 0.87 m high (measured), so that chair fits
  with scale factors of 0.90-0.995. There is no matching wardrobe, walnut desk or flat TV, and builders do those better.
- **BlenderKit: not automatic.** Free assets are royalty-free or CC0, but I found no terms covering unattended download.
- **Objaverse subsets: no.** Mixed licences and quality per object, and it needs a retrieval index.

### (d) Scene-level methods

| method | output | why not |
|---|---|---|
| SpatialLM 1.1 | walls, doors, boxes (59 classes) | needs a point cloud and CUDA; weights CC-BY-NC; F1 0.53 at IoU 0.5 on ScanNet, against our ~1 cm fits |
| SceneScript | layout + boxes | research licence; weaker than SpatialLM on both benchmarks |
| LiteReality | .blend + .glb, retrieved objects | Linux, 24 GB RTX, 200 GB database, LiDAR scans. Good confirmation of our output format |
| Scene-SAM3D, MV-SAM3D | generated objects placed by multi-view silhouettes | H200 used in the paper; code announced only. **Its placement idea is what we use for silhouettes** |
| GenRecon, SimRecon | PBR meshes per chunk / object | CUDA class hardware |
| Digital Cousins (ACDC) | retrieved near-matches from one photo | wrong object, approximate size |

### (e) VLM-written structure

- SEIG (June 2026) rebuilds a photo as a Blender program with staged generate-verify loops, but reaches only 12.7-13.6 dB
  PSNR, and its authors say early mistakes lock in. The camera is guessed. We already have cameras.
- 3DCodeBench (June 2026): retrying with the error text raises script success from about 0.69 to 0.97, but **does not make the
  shapes more accurate**. Floating parts are a typical failure. Most failures of older models were Blender 4 to 5 API drift.
- Conclusion: the VLM should **name, count, describe and point**. It should not write geometry code or metric sizes.
  Tested builders and least squares do those.

## Pipeline

```
photos + cams.json + shell.json (+ depth if present)
  1 inventory   VLM or user: object list, category, session, attributes      -> objects.json
  2 keypoints   pass 1 whole photo, pass 2 zoomed crop                       -> keypoints.json
  3 fit         triangulate, initialise, LM on keypoints (+ depth, + mask)   -> objects.json (params, sigma)
  4 layout      snap to supports, remove overlaps, choose session
  5 build       bpy builders + CC0 + draped sheets                           -> room.blend, one collection per object
  6 look        render at photo poses, correct colour, score                 -> report, gate per object
```

### objects.json

```json
{"schema": "roomtwin.objects/1", "frame": "metric, y up, floor y=0", "session": "A",
 "objects": [{"id": "wardrobe_1", "category": "wardrobe", "builder": "wardrobe", "movable": false,
   "support": "floor", "against": "wall1", "sessions": {"A": {"x": -1.417, "z": -0.458, "yaw_deg": 89.1}},
   "params": {"w": 0.933, "h": 1.998, "d": 0.408, "n_doors": 2},
   "sigma": {"w": 0.01}, "materials": {"body": {"preset": "laminate", "rgb": [0.012, 0.011, 0.011], "rough": 0.38}},
   "evidence": {"views": ["7280", "7281", "7282", "7285"], "kp_px": 3.4}, "source": "fit", "status": "ok"}]}
```

`source` is one of `fit`, `prior` (size guessed from the category) or `user`. The viewer must show `prior` objects as guesses.

### Local frame of every builder

Origin at the centre of the footprint, on the support. Local x = width (left to right for someone facing the front), y up,
z towards the front. `yaw` rotates local z about +y, so z maps to (sin yaw, 0, cos yaw). In Blender, metric (x, y, z)
becomes (x, -z, y), and the same yaw is a rotation about +Z. `fit.py` and `blender_probe.py` both follow this.

## Taxonomy and builder parameters

Sizes in metres. The range is the clamp, and the value in brackets is the prior mean used when a parameter is unobserved.

| builder | keypoints to ask for | fitted parameters | attributes from the VLM |
|---|---|---|---|
| `wardrobe` | 8 box corners, 4 mirror corners, handle ends | x z yaw, w 0.5-3 (1.0), h 1.4-2.6 (2.0), d 0.35-0.7 (0.5), mirror rect | n_doors, hinged or sliding, plinth_h (.05), cornice (.04), drawer rows, handle type, pattern per door |
| `desk` | 4 top corners, pedestal front bottom corners | x z yaw, w 0.6-2.2, h 0.68-0.80 (.75), d 0.4-0.9, pedestal w .3-.5 | top thickness (.035), pedestal side, drawers, back panel, corner radius |
| `table` | 4 top corners, leg feet | x z yaw, w, d, h 0.2-0.8 | leg style: 4, X, U, pedestal; leg radius; edge radius |
| `cabinet`, `shelf` | 8 corners | x z yaw w h d | open or closed, n_shelves, n_drawers |
| `bed`, `mattress` | 4 top corners, 1 bottom corner | x z yaw, w 0.7-2.0, l 1.8-2.1 (1.95), h .06-.35 (.10) | frame or none, corner radius (.05), sheet pattern |
| `armchair_plastic` (CC0) | 4 feet, back top L/R, arm front L/R | x z yaw, sx sy sz 0.8-1.25 | cushions n |
| `office_chair`, `chair`, `stool` | feet or castor circle, seat front L/R, back top L/R | x z yaw, seat w d h (.45), back h (.9) | arms, base type |
| `sofa` | 8 corners, seat front edge | x z yaw w d h, seat h (.43) | n_seats, arm w |
| `screen` | 4 panel corners | x y z yaw tilt w h | bezel (.008), stand type, on/off |
| `laptop` | 4 lid corners | x y z yaw w d, lid angle | open or closed |
| `ring_light` | ring centre, 4 ring extremes, pole top, hub, 3 feet | centre xyz, ring normal, R .08-.25 (.15), pole x z, hub y (.36), leg r (.30) | tube r (.02), phone clamp, on/off |
| `lamp` | base centre, neck top, head centre | base x z, heights, head r | head shape: disk, ring, dome; colour temperature |
| `rounded_box` (purifier, speaker, bin) | 8 corners | x z yaw w h d, corner r (.05) | grille side, colour |
| `suitcase` | 4 upper corners, 1 floor corner | x z yaw w d h | flat or upright, open gap (.015), wheels, ribs |
| `curtain` | rod ends, hem corners per panel | rod line, panel s0 s1, hem y | folds per m (12), fold depth (.035), colours |
| `door`, `glazed_door` | hinge and free corners, frame corners | wall, s0 s1, height (2.03), open angle | leaf thickness (.035), handle, glass panes |
| `fan` | canopy, hub, 3 blade tips | x z from canopy + ceiling, drop (.4), blade R .4-.75, phase | n_blades (3), straight or curved blades, colour |
| `tube_light`, `switch`, `detector` | 2 ends or 4 corners | wall, s, y, length (1.2) | type, on/off, links to `lights.json` |
| `beam`, `column`, `skirting` | lower edge ends | wall, bottom y (2.475 here), depth, thickness | |
| `note_grid`, `poster` | 4 corners each, or grid + count | wall, s, y, w, h, roll | colours, use photo or flat |
| `string_lights` | 5-15 points along the wire | polyline on plane, bulb spacing (.10) | warm or cool, on/off |
| `blob` (bean bag, sack) | floor contact points, top, sides | x z yaw, rx rz h, flatten | wrinkle strength, material |
| `draped_sheet`, `cloth_pile` | outline, top | support id, footprint polygon, height | list of (colour, size, pattern) |
| `clutter` | centre of the base, height point | x z on support, w d h | proxy: cylinder, box, book, bottle, cable |

An unknown category falls back to `rounded_box` with its fitted size and mean colour. A plain box of the right size beats a
wrong object when planning a shot.

## Fitting method

**1. Keypoints.** The VLM gets one photo resized to 1536 px with a labelled 100 px grid, the object list, and the keypoint
names for each builder. It returns `{name, x, y, vis, sigma}`. Then crop 1.3x around each object, upscale so that 100 px
becomes at least 250 px, draw a 50 px grid, and ask again. Pass 2 replaces pass 1. "Left" and "front" must be defined in
the prompt as seen by someone facing the front (for chairs: by the sitter), because swapped names are the main silent error.
Test both the given and the mirrored labelling for each object and keep the lower cost.

**2. Triangulation.** Linear DLT, then robust least squares on pixels. Reject a point when its largest 1-sigma exceeds 10 cm.
With one view, or with a bad baseline (ray angle under 3 degrees), intersect the ray with the known plane: floor, wall,
ceiling, or table top. For pass-2 observations over 6 px off, drop the worst view and solve again.

**3. Initial values.** Yaw from the edge direction snapped to the nearest Manhattan axis, sizes from corner distances, else
the prior mean.

**4. Joint fit per object** with `scipy.optimize.least_squares(loss="soft_l1")`, minimising over parameters p:

```
sum_k  | proj_v(P_k(p)) - u_vk |^2 / s_k^2          keypoints, s = 4 px pass 1, 1.5 px pass 2
+ sum_v  w_s * mean( D_v(silhouette samples)^2 ) / 3^2        distance transform of the object mask, w_s = 1
+ sum_d ( depth_v(q) - z(p, q) )^2 / (0.02 m)^2               only when metric depth exists
+ sum_j ( p_j - mean_j )^2 / sigma_j^2                        priors: yaw 2 deg if against a wall, sizes 25 %
```

- Depth term: sample 200 pixels per visible face, inside the face shrunk by 15 %. Use the robust loss, since clutter sits in
  front of tops. Solve one offset per view with a 2 cm prior, because per-view depth is biased.
- Edges are for **checking**, not for fitting: draw the wireframe on the photo, and report the median distance to the nearest
  aligned gradient. If the edge step is ever switched on (`fit.py` has it), keep its result only when the median keypoint
  residual does not grow and no size moves more than 2 cm.
- Rounded corners: ask for the point where the two straight edges would meet, not for the visible rounded corner.
- Non-box shapes (chair, blob, fan): use CMA-ES (`cma`, 8-12 parameters, population 16, 60 iterations) on the mean of
  1 - IoU over views, at 256 px, starting from the keypoint fit. Masks come from SAM 2.1 (Apache-2.0) with the box as prompt.

**5. Layout.** Snap `support: floor` to y = 0 when |y| is under 4 cm. Snap a back within 6 cm of a wall to 5 mm off it.
Snap yaw to the wall when the difference is under 2 degrees. Resolve overlaps over 1 cm by moving the object with the larger
sigma. Children (screen, lamp, clutter) take their y from the support.

**6. Gate per object.** Median residual under 6 px, leave-one-view-out median under 12 px, sizes within the clamp. If it
fails: ask for pass 2 again, then ask the user to click that object, then use `prior`. Never drop an object silently.

If there is no VLM, the same keypoints come from a click tool. This room needed about 70 clicks for five objects.

## Materials

1. **Preset + colour.** The VLM picks a preset for each part: `painted_wall`, `laminate`, `wood_laminate`, `plastic`,
   `leatherette`, `fabric`, `metal`, `glass`, `mirror`, `screen`, `emitter`. Each preset fixes roughness, metallic, bump and
   grain. All are Principled BSDF with procedural nodes, so there is no download, no UV map, and nothing personal in the file.
2. **Colour by render and compare, not by sampling.** Start at the preset's mid value with the hue taken from the photo.
   Render at the photo poses at 25 % size with the lights of `lights.json`. For each object, set
   `rgb *= clip(median(photo)/median(render), 0.5, 2)^0.7` in linear light, using the darkest 40 % of its visible pixels so
   that highlights do not count. Do 3 rounds and clamp to [0.008, 0.85]. This corrects for local light, which raw ratios did not.
3. **Floor:** planks along the real direction, 0.19 x 1.2 m brick pattern over stretched noise, roughness about 0.28. The
   gloss matters, because the floor visibly mirrors the lights.
4. **Patterns from the VLM's description:** `check(period, colours)` for the mattress sheet, `stripes` for the floor table,
   `patchwork(cell sizes)` for the right wardrobe door. Measure the period on the rectified face.
5. **Photo textures only for flat print:** warp the quad by homography from the most frontal view, 2 mm per texel, divide by
   a blurred copy to remove shading, cap at 1024 px. Keep them in `work/` and out of git. By default notes are plain
   coloured squares, because handwriting is personal.
6. **Mirror and screen** are real glossy surfaces, never baked reflections. A mirror that shows the camera is a genuine
   composition problem the engine should see.

## Soft and messy things

- **Bean bag and sack:** squashed, flat-bottomed ellipsoid fitted to contact points and mask, leatherette, bump wrinkles.
- **Clothes pile:** 6-10 rectangular sheets (0.3-0.65 m) in the colours the VLM lists, laid one after another on a
  heightfield (1 cm cells) by `drape.py`. Position-based dynamics: spacing 15 mm, start gathered to 72 %, 260 steps of 12 ms,
  10 constraint passes, contact friction 0.85. Each finished sheet is added to the heightfield, so the next one rests on it.
  There is no cloth-cloth collision, nothing can fall through, the seed fixes the result, and it needs only numpy.
  Measured: 8 sheets in **7.4 s**. Known flaw: the outer threads of large sheets stretch by up to 50 % on steep sides.
- **Why not Blender's cloth simulation:** 8 joined sheets took **205 s** headless, and seven of them slid off the blob and
  ended up behind the wall. Separate cloth objects that collide with each other also gave dependency-cycle warnings.
- **Blanket:** the same solver, one 1.4 x 2.0 m sheet gathered to 60 %, on the mattress heightfield, 8 mm thick, quilt bump.
- **Curtain:** sine folds, no simulation.
- **Desk clutter:** at most 12 proxies per surface, tallest first, plus one cable curve. Heights and colours from the VLM.
- **A "tidy" switch:** put clothes, clutter and floor items in their own collection. The composition engine can then show the
  room as it is and after ten minutes of tidying. That is advice the owner can act on.

## How it looks (measured in Blender 5.2.2, Cycles on Metal)

`blender_probe.py` builds the shell, beam, balcony door, curtain, wardrobe, desk, side table, screen, suitcase, floor table,
mattress, ring light, CC0 chair and CC0 fan from the numbers above, and renders from the cameras of 7281 and 7282.
768 x 1024 at 48 samples took **9.5 s per view**. The build without cloth took under 1 s. My judgement from the renders next to the photos:

- **Good:** instantly recognisable as this room, straight and clean, every object in the right place against the photo. This is
  a different class from the melted mesh. The CC0 chair in a brown plastic material reads correctly.
- **Wrong, with the fix:** walls come out grey instead of warm cream, and the photo is brighter (colour and exposure fit). The
  CC0 fan is a modern curved-blade model, and the real one has three straight blades (write the `fan` builder). The floor grain is too
  contrasty. The patterned wardrobe door, checked sheet, sticky notes, purifier, blanket and clutter were not built in the probe, and the room
  looks empty without them. The outer shell wall blocks part of the 7281 view, because that camera stands at the doorway.
PILE_PLACEHOLDER

## Will it work for any room?

Boxes, tables, beds, screens, shelves, doors and curtains cover most of a bedroom or office. Weak points: sofas and unusual
chairs (CC0 or generator), plants (CC0), and rooms where furniture is seen from one side only. Two views at least 15 degrees
apart per object are enough; one view works only if the object touches a known plane. Capture advice to give the user:
"for each piece of furniture, take two photos from clearly different spots, with its feet visible."

## Order of work

1. `objects.json` schema, keypoint file, `fit.py` promoted to `roomtwin/objects_fit.py` with tests on synthetic boxes.
2. Builders: wardrobe, desk, table, screen, rounded_box, suitcase, mattress, ring_light, curtain, doors, fixtures.
3. Poly Haven fetcher with a pinned list, sha and licence note.
4. Materials with render and compare. Wall colour and exposure first, because they set how everything else reads.
5. Blob, `drape.py`, clutter, tidy switch.
6. `claude -p` step and click tool, both writing the same keypoint file.

## Risks

- **VLM access:** the CLI login has expired here, and the step sends private photos to a cloud service. It must stay optional.
- **Swapped or misnamed keypoints** give a confident wrong pose. Use the mirror test, the gate and the overlay.
- **Hidden backs and depths** (desk, suitcase) lean on priors. Mark them in `sigma`.
- **Walls 3 and 4** are uncertain by up to 10 cm (`docs/shell.md`), which shifts anything snapped to them.
- **The bed corner is seen by few views**, so mattress length is the weakest size.
- **My keypoints are one reader on one room.** Expect worse from a smaller or unattended model.

## Sources

Read directly unless marked (search summary).

- SAM 3D Objects: https://huggingface.co/facebook/sam-3d-objects, MLX port https://huggingface.co/appautomaton/sam-3d-objects-mlx-8bit, https://pypi.org/project/mlx-spatial/
- TRELLIS.2: https://huggingface.co/microsoft/TRELLIS.2-4B, Mac test https://lilting.ch/en/articles/trellis2-m1-max-hands-on
- Hunyuan3D: https://github.com/Tencent/Hunyuan3D-2 (licence), Mac port https://github.com/VladimirTalyzin/hunyuan3d-2.1-mac
- TripoSG, TripoSplat, MIDI-3D: https://huggingface.co/VAST-AI, https://github.com/VAST-AI-Research/MIDI-3D
- Hi3D MLX: https://huggingface.co/devin-lai/Hi3Dv1.0-mlx; Pixal3D: https://huggingface.co/TencentARC/Pixal3D (metadata)
- Scene-SAM3D: https://arxiv.org/abs/2607.16805; MV-SAM3D: https://arxiv.org/abs/2603.11633 (search summary)
- GenRecon: https://arxiv.org/abs/2605.23888 (abstract); SimRecon: https://arxiv.org/abs/2603.02133
- SEIG: https://arxiv.org/abs/2606.02580; 3DCodeBench: https://arxiv.org/abs/2606.01057; Code-as-Room: https://arxiv.org/abs/2605.18451 (skimmed)
- SpatialLM: https://github.com/manycore-research/SpatialLM; LiteReality: https://github.com/LiteReality/LiteReality
- SceneScript: https://www.projectaria.com/scenescript/ (search summary); Digital Cousins: https://arxiv.org/abs/2410.07408 (search summary)
- Poly Haven: https://polyhaven.com/license, https://api.polyhaven.com (queried); BlenderKit: https://www.blenderkit.com/docs/licenses/ (search summary)
- realme 32" dimensions: https://www.gsmarena.com/realme_smart_tv_review-news-45605.php (search summary)
