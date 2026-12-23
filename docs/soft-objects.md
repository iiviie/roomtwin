# Soft and irregular things: from photo to clean mesh

Boxes and boards are measured and rebuilt from primitives. A bean bag, a heap of clothes, a rumpled blanket or a moulded plastic chair
cannot be. `roomtwin/softmesh/` makes one clean mesh per such thing, with real size, real place and one material per garment or part.

## Run it

```
.venv/bin/python -m roomtwin.softmesh rooms/room1/soft_tasks.json rooms/room1/parts/soft.json --look work/look
```

- It reads the task file (what is where in which photo) and writes one `.npz` per thing plus the room.json fragment with all entries.
- It needs the camera positions and depth maps of `docs/rebuild.md` (`outputs/<room>/best`, `work/depth/<room>`).
- About 75 s for five things on an M1 Pro. A thing is rebuilt only when its settings, its masks or this code changed; `--force` rebuilds, `--only id,id` limits.
- `--look DIR` draws every mesh from eight sides and over its photos. These pictures show the real room: keep them private.
- The meshes show a private home too. They stay in `work/` (git-ignored); only the task file and the fragment are in git.

The steps are: prompts -> **mask** (SAM 2.1) -> **shape** (one of four methods) -> **clean** -> **placed**, with the outline overlap and the depth
difference per photo written into the fragment as `evidence`.

## The task file

```json
{"photos": "data/room1/images", "meshes": "work/room1/meshes", "shell": "outputs/room1/best/shell/shell.json",
 "objects": [
  {"id": "sack", "name": "Grey sack", "method": "bag",
   "views": {"IMG_7283": {"box": [900, 780, 1152, 1270], "pos": [[1000, 900]], "neg": [[850, 1000]]}},
   "sew": {"pole": [-0.8, 0.54, -0.27], "seams": 0, "ring": 45}, "mat": {"kind": "leatherette", "color": "#4a4543"}}]}
```

All pixels are those of the photo scaled to **1536 px on its long side**, after turning it upright. A prompt is a box with points on the thing
(`pos`) and beside it (`neg`), or a hand-drawn `{"poly": [[x, y], ...]}` where the network cannot tell two dark things apart. A view may hold a list
of prompts: their union counts. The first view is the one the surface detail is taken from, so put the clearest photo first.

| setting | meaning |
|---|---|
| `method` | `bag`, `pile`, `chair` or `generate`, see below |
| `ground` | height it lies on (0 = floor; the mattress is 0.045) |
| `centre`, `radius` | start of the shape search; by default taken from the measured points. A flat heap wants a centre *below* its ground |
| `clear` | the photos in which nothing hides it: there its outline is a hard limit |
| `faces` | triangles to keep |
| `regions` | `{"denim": {"views": {...}, "mat": {...}}}`: the parts of a pile; later ones win where masks overlap |
| `base` | the region that belongs to the thing *under* the pile; it is cut away, so the pile can be taken off |
| `under` | (bag) the id of the pile on top of it: the bag stays below that |
| `sew` | (bag) `seams` from pole to pole, `through` = a point one seam passes, `ring` = angle of a round end panel |
| `decals` | small printed motifs laid on one region |
| `moved_views` | `{"B": {"IMG_7293": prompt}}`: where it stood in another photo session |
| `name`, `on`, `tidy`, `tags`, `movable` | copied into the room.json entry (docs/design.md) |

## The four methods

**bag**: a filled skin. The measured points give a smooth closed shape; the hidden back is filled in plump, but never outside the outline and never
through the floor, a wall or a measured neighbour. Then the skin gets its seams and the short folds that gather along them.

**pile**: cloth. The depth maps hold every fold, so they are used directly: a rough closed shape first, then a fine grid that follows the measured
points *and their directions*. Space that a photo looks through is carved away. The garment masks are projected onto the mesh, their borders are
smoothed and prefer to run along folds, the triangles are split exactly there, and each cloth gets a rolled rim. The texture coordinates run over
the folds in metres, so a check pattern bends with the blanket.

**chair**: the common moulded plastic armchair, built from curves with every size as a parameter (`roomtwin/softmesh/chair.py`), and its tied seat pads as
a second object. Its sizes and place come from clicked corners and the outline: put 4 or more corners per photo under `clicks` (names in
`chair.keypoints`, "right" is the sitter's right hand) and run `.venv/bin/python -m roomtwin.softmesh.fit_chair <tasks.json> chair`, which writes `params`
and `poses` back. Here: 29 corners in five photos of two sessions.

**generate**: a whole mesh from one photo by MIDI-3D (`methods/midi/`), or `"model": "file.glb"` from a CC0 library. It is cleaned (crumbs, spikes, waves,
too many triangles), then placed by outline, depth, walls and floor, then bent onto the measured surface. Use it for things whose hidden side matters
and that no other method describes. For this room the measured shapes were clearly better (see below).

### Measured shape or generated shape?

Tried on this room, one generation each (about 4 minutes; the measured shapes take 5 to 15 seconds). Overlap = common area of the outline in the photo
and the outline of the mesh, divided by their joint area; depth = mean difference to the depth map; first photo of each.

| thing | measured | generated by MIDI-3D, cleaned, placed and bent | what the generated one looks like |
|---|---|---|---|
| sack | 0.93, 0.6 cm | 0.86, 0.5 cm | cut open like a hood, because the photo's edge cuts the sack |
| blanket | 0.94, 1.0 cm | 0.80, 2.4 cm | thin sheets that run through each other |
| bean bag with clothes | 0.97, 0.7 cm | 0.81 to 0.90, about 7 cm (placed only, not bent) | right type of heap, other folds |
| armchair | 0.91, 4.8 cm (built from curves) | 0.92, depth not scored | right design, but wavy plastic, a lumpy leg, spikes at the ribbons |

The armchair's depth number says little: dark plastic is hard for the depth network. Its clicked corners are 3 px off in the median in the first session
(about 5 mm), 7 px in the second. The generated chair got its overlap by stretching freely along three axes, and it came out 14 cm wider than the measured chair.
The depth maps and the masks are also what the shapes were fitted to, so these numbers say "true to the photos", not "true to a tape measure".

## Cloth that falls (`roomtwin.softmesh.drape`)

Photos and depth maps give a heap its place and height, but not thin edges, hems, or the folds behind the first one: such a mesh reads as clay. So clothes, a
sheet and pillows are made the way they came about: cut from a flat pattern in true size, laid on what is already there, and left to fall in
Blender's cloth simulation. The measured heap stays underneath as a guide: it holds the new cloths up at the right height.

```
.venv/bin/python -m roomtwin.softmesh.drape rooms/room1/soft_tasks.json rooms/room1/parts/soft_cloth.json --look work/look
        --only clothes,mattress       only these        --step .02       coarse and quick, to try places
```

It reads the list `cloth` of the task file and writes meshes in the same format plus a room.json fragment. The fragment's name sorts after `soft.json`, so its
entries replace the measured ones of the same id; delete it and the measured shapes are back. Same task, same folds. Three threads, a few seconds per small
piece, about a minute for trousers of two layers; the heap of 13 pieces takes about four minutes. Pieces before the first changed one are taken over from the last run (`meshes/drape/`).

One task: `id`, `file`, `name`, `on`, `tidy`, `tags`, `movable`, then what is already there: `colliders` (ids of meshes), `blocks` (`[{"size", "r", "at", "yaw_deg"}]`,
a mattress), `walls` (`[[[x, z], [x, z]]]`), `core` (`{"id": measured heap, "shrink": m, "keep": true = also draw it, "drop": [parts not drawn], "free": [parts that do not
hold anything up either]}`), and `pieces`, dropped one after the other, each lying on all earlier ones:

| setting of a piece | meaning |
|---|---|
| `pattern`, `size`, `cut` | `rect`, `trousers`, `shirt`, `pillow` or your own `outline`; width and length laid flat; proportions of the pattern (`cloth.py`) |
| `lay` | `{"at": [x, z], "toward": [x, z], "squeeze": [across, along]}`: the middle of the pattern's top edge goes to `at`, its length runs `toward`, up and down over whatever is there. `squeeze` = how much of the width and length is left on the way; the rest starts as folds |
| `at`, `yaw_deg`, `tilt_deg`, `pressure`, `gravity` | a pillow: middle, turn, 90 = stands on its long edge, how full it is (5 slack, 10 plump), `gravity` 0 = stays exactly there |
| `over`, `loose` | a sheet pulled over a block and tucked in; `loose` `[[place 0..1 along it, share too long], ..]` = where it is rumpled |
| `fabric`, `bend`, `layers`, `waves` | `thin`, `cotton`, `knit`, `denim`, `velvet`; stiffer against folding; 2 = front and back sewn; distance of the starting folds in metres |
| `frames`, `calm` | how long it falls (24 = one second; 50 for trousers, 80 to 110 for a crumpled thing); every `calm` (12) frames it is stopped and let go again, so that it settles instead of bouncing off |
| in `lay`: `slope` (2.5), `smooth` (16), `lift` (.016) | how steeply it starts down over an edge (5 = straight down, for trouser legs), how much of the bumps below it ignores at first, how high above them it starts |
| `hold` | share of the length that stays where it was laid, because something lies on it: trousers whose legs hang over an edge |
| `hem`, `hem_mat`, `piping`, `thick` | width of the doubled edge, its colour, a cord along the edge, thickness |

What went wrong on the way, so nobody has to find it again: a cloth that starts higher or shorter than it is long crumples into paper, so it is laid along the surface
first (`lay`); one that starts stretched over every small bump snaps and flies away, so it starts over a smoothed surface and is stopped twice a second; a finished cloth must stop things from both sides, else the next one is sucked through it; the simulation is stable only with very small weights per point.

## When something is not installed

| missing | what happens |
|---|---|
| SAM (`envs/objgen`) | GrabCut from the same box and points: rougher edges, no download |
| MIDI-3D | `generate` falls back to `bag` from the measured points |
| Blender | the triangle count is not reduced |
| the mesh files themselves | the Blender side draws a soft lump of the right size and says so |

## The mesh file

`.npz`, read by `roomtwin/blend/things.py`:

| key | content |
|---|---|
| `v` | (n, 3) metres, x right, y up, z = the front; origin under the middle of the footprint |
| `f` | (m, 3) triangles, counter-clockwise seen from outside |
| `g` | (m,) material group of each triangle |
| `uv` | (m, 3, 2) texture coordinates in metres per triangle corner |
| `groups` | JSON `[{"name", "mat"}]`, repeated in the fragment as `parts` so that a colour can be changed there |

## What to check

Look at the pictures of `--look`. The usual faults and their cures: a sheet hanging where nothing is (put the photo that shows the gap into `clear`),
a ragged border (the mask is ragged: add a point or a polygon), a lump on the far side (lower `radius`), a flat heap that becomes a dome (move `centre` below its ground).
