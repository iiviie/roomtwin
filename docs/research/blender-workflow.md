# Using the room in Blender 5.2: decision, recipe, measurements

Everything marked **measured** was run headless on this Mac (M1 Pro, 14-core GPU, 16 GB, other jobs running), Blender 5.2.2 LTS.
**Read** = from a web page. **Not verified** = say so, don't rely on it. Code: `roomtwin/blend/`, `addon/`, `tests/blend/` (first written as `lab/blender/`; script names below are the old ones, `test_x` is now `tests/blend/check_x`). All pictures are of an
invented test room (`demo_room.json`), never of a real one.

![three shots of the test room, Cycles](../images/blend/demo_shots.jpg)
![doll's house view, wardrobe, daylight window](../images/blend/dollhouse_and_wardrobe.jpg)

## Decision

**The owner double-clicks `room.blend`. It opens looking through shot 1, lit, in colour, with a "Room" tab in the sidebar.**
Everything they need is in that tab: next / previous shot, lens, frame shape, "walk with the camera", guides, stand here / face
the camera, light set-ups, score, take the picture. They never touch nodes, render settings or the outliner.

| question | decision | rejected, and why |
|---|---|---|
| What is in the file | clean separate objects built from one `room.json` by `roomtwin.blend.scene.build()`; one real thing = one Blender object | photo-textured fused mesh: melted, and cannot be moved or relit |
| How the panel gets there | a Blender **extension**, installed once with one command (`build_extension.sh --install`) | script saved inside the .blend: blocked by default (measured, below); asks for trust on every new file |
| Materials | 17 small procedural materials in metres (plaster, planks, laminate, check fabric ...) | downloaded texture sets: size, licences, and photos of the real room must stay out of the public repo |
| Live view | **EEVEE** with ray tracing + an ambient term computed from the lamps' lumens | EEVEE as is: shadows go black, it has no off-screen bounces |
| The honest picture | **Cycles** on Metal, 64 samples + denoiser (16 for contact sheets) | more samples: no visible gain (section 6) |
| Scoring while moving | **ray casting** a 64x36 grid in Python, 24 ms, no render | rendered id / depth passes: 3-28x slower per view; Cryptomatte: anti-aliased mattes nobody needs at this size |
| Colour | AgX, "Medium High Contrast", exposure from EV100, white balance like the phone's | Standard: closest in the mid-tones but clips lamps and windows hard; Neutral: mid-grey 0.3 stop too dark |

## 1. Install and open (developer view)

```bash
addon/build_extension.sh --install          # once: builds roomtwin_panel.zip, installs and enables it
open -a Blender room.blend                        # from then on: double-click any room
addon/open_room.sh room.blend               # or without installing anything
```

Measured with a throw-away Blender profile and auto-run scripts **off** (the default), `test_security.sh`:

| way | panel appears? |
|---|---|
| Python text saved in the .blend with "Register" | **no**, blocked until the user presses Allow Execution (works with `-y`) |
| `Blender room.blend --python roomtwin_panel/__init__.py` | yes |
| installed extension, plain open | **yes**, no question asked |
| drivers in the .blend | simple expressions like `frame*0.5` run; anything using `bpy` is blocked, so the scene uses none |

The .blend also works with **no add-on at all**: each shot is a camera bound to a timeline marker, so the left / right arrow keys
flick through the shots, and Blender's own thirds guides are already on. Everything the panel stores is a plain custom property
(`rt_*`) on cameras and lamps. Two limits: a script cannot preselect the sidebar tab (`active_panel_category` is read-only), so
the first click is on "Room"; and all of this was tested **without a window** (a fake layout object checks that every property,
operator and icon the panel draws exists, and the operators are run for real). How it looks on screen still needs one human look.

## 2. The scene format: `roomtwin.scene/1`

`room.json` stays in the roomtwin metric frame (metres, y up, floor at 0). `build()` converts once, at the edge:

```
Blender (x, y, z) = room (x, -z, y)      yaw about +y = same angle about Blender's +z      size [w, h, d] = local x, z, y
yaw 0 = the object's front looks at +z (room) = -y (Blender) = the side you see in a front view
```

```jsonc
{"schema": "roomtwin.scene/1", "up": "y", "units": "m",
 "room": {"polygon_xz": [[x, z], ...], "height": 2.6, "wall_mat": {...}, "wall_mats": {"0": {...}}, "floor_mat": {...}, "floor_dir_deg": 0,
          "openings": [{"wall": 3, "kind": "window|door", "s0": .., "s1": .., "y0": .., "y1": ..}]},      // same fields as shell.json
 "objects": [{"id": "desk", "kind": "desk", "pos": [x, 0, z], "yaw_deg": 0, "size": [w, h, d], "mat": {"kind": "laminate", "color": "#a97c50"}, "on": "parent id"}],
 "lights":  [{"id": "tube", "kind": "tube|ring|lamp|pendant|panel|window|fairy", "pos": [..], "lumens": 1800, "cct": 5500, "movable": false}],
 "light_presets": {"Evening": {"lights": {"tube": {"on": true}, "lamp": {"on": true, "lumens": 350}}, "wb": 4600}},
 "subject": {"pos": [..], "yaw_deg": 12, "pose": "standing|seated|talking", "height": 1.75},
 "shots": [{"name": "1 Desk talk", "pos": [..], "look_at": [..], "lens": "1x", "aspect": "16:9", "preset": "Daylight", "score": 81, "subject": {...}}]}
```

- 14 parametric objects and 5 lamp bodies in `geometry.py` (desk, wardrobe, bed, shelf with books, office chair, monitor, laptop, curtain, plant, ring light ...). `kind: "box"` is the fallback for anything else.
- Geometry rules that made it look clean: 2-4 mm bevels on every hard edge + a Weighted Normal modifier; UVs **in metres** on every face, so a 19 cm plank is 19 cm everywhere; cloth is an analytic drape (no simulation, builds in 0.1 s, always the same).
- Walls are single inside faces whose back is transparent **to the camera only**: fly outside and you look into the room like a doll's house, while light still stops at the wall.
- The mannequin is one object with three swappable poses; each pose mesh carries `kp_eyes`, `kp_chin`, `kp_head_top` ... so a score never has to detect a person.
- Build time **measured**: 3-12 s (machine load) for 44 objects / 100k faces; the file is about 8.5 MB, fully self-contained (nothing linked, no images).

## 3. Light in real units

**Measured** (`test_light_units.py`, 12 cases): Blender's power is radiant watts and scene-linear 1.0 = 1 W/(m² sr), to 0.1 % in Cycles and 0.5 % in EEVEE.

| light | on-axis irradiance at distance d | Blender setting for `lm` lumens |
|---|---|---|
| point, spot | P / (4π d²) | P = lm / K; for a spot × 2 / (1 - cos(angle/2)), because the cone only masks a full sphere |
| area: square, strip, disc | P / (π d²) | P = lm / K |
| visible lamp body, screen, sky | – | emission strength = cd/m² / K |

`K` (lumens per Blender watt) is a free choice as long as exposure uses the same one. **K = 22.2**, because then

```
view_settings.exposure = 5 - EV100          EV100 = log2(N²/t) - log2(ISO/100)
```

so a lamp-lit room (the real room's photos were EV100 4-7) sits near exposure 0, where EEVEE's light threshold, Cycles' clamping and the
denoiser have sensible defaults. With the textbook 683 lm/W everything would be 5 stops darker and lamps get culled.
Check: 100 lx on an 80 % wall, exposed at its own EV100, comes out at 0.180. ✔

- **Colour**: `light.use_temperature` + `light.temperature` (kelvin). **Measured**: luminance stays 1.000 from 1800 to 10000 K, so changing the colour never changes the lumens. White balance: `view_settings.use_white_balance` + `white_balance_temperature` = the phone's estimate (`apple_awb_cct_K` in `lights.json`).
- **Tube on a wall** = three strips: 44 % into the room, 28 % tilted 72° up, 28 % tilted down. One strip alone leaves the wall around the tube black.
- **Ring light** = one disc light + a glowing ring that lights nothing itself; the disc is hidden from reflections so the catch-light in the eyes is a ring.
- **Lamps bought by "lux at 1 m"**: lm = π · lux · d² (flat panel, on axis).
- Lamp bodies have `visible_diffuse = False`, otherwise Cycles counts their light twice.
- **Window panes need `visible_shadow = False`**: EEVEE treats the glass as a shutter (first try: a black room).

**The bounce trick.** EEVEE only knows bounces it can see on screen. The missing part is what a photometer sphere measures:
`E = lumens · ρ / (A · (1 - ρ))`, A = all room surfaces, ρ = average reflectance (0.48, tuned on the three set-ups below). Put into the world colour and shaded by EEVEE's fast GI, it follows
every lamp switch instantly. Result vs Cycles: (`bench.py match`, average scene-linear brightness of the frame):

| light set-up | EEVEE / Cycles | exposure error |
|---|---|---|
| window, daylight | 1.09 | 0.27 stop |
| ring light + lamp + dusk window | 0.99 | 0.11 stop |
| tube + desk lamp, evening | 0.92 | 0.04 stop |

Without it the same evening shot was close to black away from the tube. It is an average, not a simulation: a tenth of the pixels (corners, inside shelves) is 1.6-2.2x too bright or more.

![left EEVEE 1.7 s, right Cycles 20 s](../images/blend/eevee_vs_cycles.jpg)

Sanity check on the real room: with its fitted 2 083 lm and 73 m² of surface the formula (ρ = 0.48) gives 26 lx; the two photo-based estimates in `lights.json` are 22 and 41 lx.
Rejected: a baked Light Probe Volume, which must be re-baked after every light change.

**View transforms, measured** (`test_view_transform.py`), 8-bit grey for scene-linear 0.18 · 2^stop:

| | -3 | -2 | -1 | 0 | +1 | +2 | +3 | +4 |
|---|---|---|---|---|---|---|---|---|
| Standard (sRGB) | 41 | 60 | 85 | 118 | 162 | 221 | 255 | 255 |
| **AgX Medium High Contrast** | 26 | 46 | 76 | 118 | 161 | 195 | 219 | 237 |
| AgX default | 35 | 54 | 82 | 118 | 154 | 185 | 208 | 226 |
| Khronos Neutral | 11 | 30 | 64 | 105 | 154 | 215 | 247 | 252 |

AgX Medium High equals sRGB in the mid-tones, where a phone picture follows sRGB (`docs/lighting.md`), and rolls off lamps and windows instead of clipping them.
**Changed later, after a test on the real room**: the same linear renders of four photo views, developed with each curve at the exposure that gives the photo's median brightness, average difference to the photo in 8-bit steps:

| Filmic, Medium High Contrast | AgX Punchy | AgX Medium High | Filmic High | AgX High | Standard | Khronos Neutral |
|---|---|---|---|---|---|---|
| **17.7** | 18.0 | 18.3 | 18.4 | 19.5 | 20.1 | 22.5 |

The numbers are close, the colours are not: AgX shifts orange wood to salmon (floor green/red .36-.44 against .51 in the photo, Filmic .44-.52), warm lamp light to pink and yellow notes to cream. So `scene.py` now uses Filmic Medium High Contrast unless room.json has its own `look`.

For pixel comparisons against the photos use Standard. Not verified: Apple's local tone mapping (it lifts shadows; nothing here models that).

## 4. The phone as a Blender camera

The "26 mm" on a phone is measured on the **diagonal of the 4:3 photo** (**measured**: a real iPhone 16 photo's calibrated fx gives 26.0 mm). So

```python
cam.sensor_fit = "AUTO"; cam.lens = 26; cam.sensor_width = 34.61 / crop      # 34.61 mm = long side of a 4:3 frame with a 43.27 mm diagonal
```

`AUTO` puts `sensor_width` on the longer side, so one camera serves 16:9 and 9:16; only the render resolution changes.

| lens | mm eq. (EXIF) | f-number | Blender f-stop for the same blur | long-side angle, photo | video (crop 1.10) |
|---|---|---|---|---|---|
| 0.5x | 14 (Apple's page says 13) | 2.2 | 13.9 | 102° | 97° |
| 1x | 26 | 1.6 | 7.0 | 67° | 62° |
| 2x | 52 | 1.6 | 14 | 37° | 34° |
| selfie | 23 | 1.9 | 16 | 74° | 69° |

- f-stop = N · mm_equivalent / real focal length (5.96 and 2.22 mm **from the photos' EXIF**; the selfie's 2.69 mm is from memory, not verified). At f/7 equivalent a room is almost entirely sharp: background blur in phone video is Cinematic mode, not the lens.
- **The video crop is an assumption.** Apple does not publish it; forum measurements on older iPhones say 1.18-1.28 (read). Calibrate once: film a tape measure on a wall from 2.00 m, read how many metres fit across the frame, `phone.video_crop(width, 2.0)` gives the number.
- Built-in guides that exist in 5.2 (**measured**, camera data properties): `show_composition_` + `thirds`, `golden`, `center`, `center_diagonal`, `golden_tria_a/b`, `harmony_tri_a/b`, and `composition_guide_color`; `show_safe_areas` + `scene.safe_areas.*`; `passepartout_alpha`.
- Missing in Blender, so drawn by the panel: eye line at 34 %, headroom band, golden spiral (4 orientations), zones covered by app buttons in 9:16 (approximate).

![guides drawn by the panel's own code, off screen](../images/blend/guides.jpg)

## 5. The panel

Sidebar tab "Room" (`addon/roomtwin_panel/__init__.py`), 5 boxes, 13 operators:

| box | what it does |
|---|---|
| Shots | list with frame shape and score; previous / next; save this view; update; delete. A shot restores camera, lens, frame shape, light set-up **and where I sit** |
| Frame | 0.5x / 1x / 2x / selfie; 16:9, 9:16, 4:5, 1:1, 4:3; video / photo; **Walk with the camera** (WASD + mouse); me left / centre / right (aims so the eyes land on the guide, error < 0.3 % of the frame, **measured**); phone height; level; guides |
| Me | standing / seated / talking; face the camera or three-quarter; put me at the 3D cursor. Seated, the chair comes along |
| Light | set-ups as buttons; every lamp with on/off, lumens, kelvin; auto exposure (half face, half frame, like a phone) |
| Check and shoot | score with the three most useful hints in plain words; fast still; honest-light still; all shots |

The composition engine plugs in with one call; the built-in score is only a placeholder:

```python
import bl_ext.user_default.roomtwin_panel as room
room.set_scorer(fn)      # fn(scene, camera) -> {"total": 0..100, "parts": {name: 0..1}, "hints": [str]}
```

Blender's Python is 3.13 with numpy 2.3.4 and OpenImageIO inside, so a numpy-only engine runs in-process. Its search results come back as `shots` in `room.json`, or live through `room.save_shot`.

## 6. Speed and quality

1280x720, the test room (44 objects, 65 materials). "First" includes compiling shaders. The machine was shared with other jobs, so treat seconds as upper bounds.

| | seconds | difference from a 512-sample reference (RMSE, 0-255) |
|---|---|---|
| **EEVEE, 16 samples** | **0.9 - 1.1** | – |
| **EEVEE, 32 samples** (panel's "Fast still") | **1.4 - 1.9** | 12 - 27 vs Cycles, mostly in shadows |
| EEVEE, 64 samples | 2.7 - 4.6 | no visible gain |
| Cycles 8 samples + denoiser | 5 - 7 | 3.9 - 4.3 |
| **Cycles 16** (contact sheets) | 6 - 11 | 3.2 - 3.6 |
| Cycles 32 | 11 - 21 | 2.6 - 3.0 |
| **Cycles 64** (panel's "Honest light") | 15 - 41 | 2.2 - 2.5 |
| Cycles 128 | 52 - 80 | 1.8 - 2.2 |

Ranges: two shots, repeated runs, other jobs competing for the GPU. The very first Cycles render on this Mac took 131 s extra (Metal kernels, cached afterwards).
Cycles: 4 diffuse bounces, caustics off, clamp indirect 4, OpenImageDenoise on the GPU with fast prefilter (same quality as on the CPU, time within noise). 16 samples already looks finished; the denoiser does the work.

**One setting made EEVEE usable.** `profile_eevee.py`, milliseconds per sample, 1280x720:

| as Blender ships it | shadows off | **transparent shadows off** | + ray tracing and GI back on |
|---|---|---|---|
| 384 | 22 | **38** | **39** (re-measured on the final scene) |

`material.use_transparent_shadow` is on by default for every material and makes EEVEE re-shade every surface into every shadow map. `materials.py` turns it off for all but sheer cloth: 23-88 s per frame became 1.5-1.9 s.
40-50 ms per sample suggests roughly 20 frames per second while moving at that size; the real viewport was **not measured** (no window).

**What can a score look at, and how fast?**

| method | size | time | gives |
|---|---|---|---|
| **`buffers.grid()`: ray casts from Python, no render** | 64x36 | **24 ms** | object id, depth, normal |
| same | 96x54 / 160x90 | 49 / 159 ms | same |
| Workbench, flat colour per object | 160x90 | 67 ms | id only |
| EEVEE, 1 sample, multi-layer EXR | 160x90 | 244 ms | depth, normal, light, Cryptomatte. **No object-index pass** |
| Cycles, 1 sample, multi-layer EXR | 160x90 / 320x180 | 669 / 691 ms | id, depth, normal, light |

The ray-cast grid and Cycles agree on 99.8 % of the pixels, depth within 0.2 mm. It also steps through the backs of walls, like the camera does.
No compositor is needed: the view layer writes one multi-layer EXR (`image_settings.media_type = "MULTI_LAYER_IMAGE"`) and Blender's own OpenImageIO reads it into numpy (`passes.py`).

So the search for angles should go in three steps: (1) thousands of views on geometry alone, outside Blender or with `buffers.grid` (~40 views/s at 64x36); (2) the best ~50 with a 160 px EEVEE render for light (~4 views/s); (3) the best 5-10 as Cycles stills at 16 samples.

## 7. The same room on the web (glTF)

`export_web.py room.blend -> room.glb`. **Measured** with `test_glb.py`:

| thing | survives? |
|---|---|
| geometry, object names, parent links, custom properties (`extras`), positions back in y-up metres | yes, exactly |
| lights | only point / spot / sun exist in glTF (`KHR_lights_punctual`). Area lights are swapped for a 170° spot with the same on-axis candela (lm / π); 9000 lm → 2865 cd ✔. Shape, and so shadow softness, is lost |
| kelvin | converted to RGB |
| cameras | position yes; **frame shape no**: every camera gets the scene's aspect. The script stores `aspect`, `lens`, `vfov_deg` as extras; the viewer must use those |
| procedural materials | no. Without baking: flat colour + roughness (4.8 MB). With `--bake`: a repeating tile in metres per material, posters and screens as one image each (5.6 MB, 24 materials, 10 s) |
| bevels, weighted normals | yes (modifiers are applied on export) |
| mirror, glass, emission | as plain glTF values; three.js will not show room reflections without its own probe |

The baked file was re-imported and rendered: floor planks, check blanket, wood and posters are in the right place and at the right size. Not tried in the three.js viewer.

Use the web copy to browse; judge light and take final stills in Blender.

## 8. How good does it look?

Judged by eye, five rounds. Good from the first usable round: painted walls, laminate, check blanket, wardrobe doors, books, plant, metal. Fixed on the way: plank joints lined up across rows; a lamp that is off was black; curtain folds had creases (never split normals on cloth); the first mannequin looked like a villain (simple dark eyes work better than modelled ones). Still weak: the shirt is too smooth, the figure is a cartoon, there is no view behind the window but white.

## Risks

- The panel's look and the viewport frame rate were not seen: headless only.
- Video crop (1.10), app-button zones and the selfie lens' focal length are assumptions.
- The ambient trick assumes one average room: corners under a desk or inside a shelf are a bit too bright in EEVEE. Judge faces with "Honest light".
- The 10 % / 0.3 stop match of EEVEE to Cycles was tuned on one test room with three set-ups; the real room may need its own ρ (`bounce_nits(albedo=)`).
- A lamp whose centre sits right behind a bar or frame goes dark in EEVEE (its shadow map is drawn from the centre). `build_light` puts window lights on the room side of the frame for that reason.
- Extension API and node names are 5.x; `Material.use_nodes` disappears in 6.0 (not used here).

## Sources

Blender 5.2.2 itself (API introspection, `blender --command extension install-file --help`, renders). Read: [Apple iPhone 16 specs](https://www.apple.com/iphone-16/specs/),
[Blender manual, extension command line](https://docs.blender.org/manual/en/dev/advanced/command_line/extension_arguments.html) and [Scripting & Security](https://docs.blender.org/manual/en/4.5/advanced/scripting/security.html) (search excerpts; the pages refuse automated reading, so both were checked by running them),
[video crop on older iPhones](https://www.uniquephoto.com/community/qa/does-iphone-video-use-a-crop-that-changes-the-effective-focal-length-compared-with-photos) (search excerpt).
