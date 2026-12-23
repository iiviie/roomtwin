# What you can put into room.json, and every option

For whoever describes a room (a person, an assistant, the fit): this page lists all objects, lamps, openings and materials that
`roomtwin/blend` can build. Pictures of all of them: [images/blend/gallery.jpg](images/blend/gallery.jpg) (`tests/blend/gallery.py` draws it).
A wrong or misspelt option is not an error: the build prints `BLEND <id>: <kind> has no option ...` with the list of known ones.

## Rules for everything

- Two objects with the same size and place are reported (`BLEND a and b have the same size and place`): their faces would show as black or flickering spots.
- Metres. `pos` = middle of the footprint at the underside (exceptions below), `size` = `[width, height, depth]`, `yaw_deg` 0 looks to +z.
- "Left" and "front" are what you see when you stand in front of the object and look at its front.
- `size` is the outer size without handles, mug handles and wheels sticking out a little.
- Colours may be given short: `"mat": "#7a2230"` or `"mat": {"color": "#7a2230"}` keeps the usual material of that part and changes its colour.
  `"mat": {"kind": "fabric", "color": ...}` changes the material too (list at the end).
- Every object also understands `on` (id of what it stands on; it then moves along), `lean_deg` (top tips backwards), `roll_deg` (tips to its right),
  `tidy: "remove"` (goes into the collection "Clutter" that one click hides), `sessions`, `tags`.
- A lamp's `on` means switched on; what it stands on is `stands_on`.

## Furniture

| kind | options (default) |
|---|---|
| `wardrobe` | `doors` (3), `drawers` (0) rows below the doors, `drawer_h` (.16), `foot` (.05) height of the body's underside: over .03 a plinth, less = four feet, `cornice` (.012) how far the top board sticks out, `cornice_h` (.03), `frieze` (0) fixed strip above the doors, `door_mat`, `door_mats` `{"0": .., "1": ..}` per door from the left, `drawer_mat`, `frieze_mat`, `handle` ("bar", "knob", "none"), `handle_len` (.17), `handle_y` height of its middle, `handle_mat`, `key` (false), `ajar` `{"0": 5}` degrees a door stands open (a mirror on it then shows another part of the room), `mirror`: `[x0, y0, x1, y1]` the glass in metres from the middle of the underside, or `{"rect": [..], "frame": .018, "mat": ..}`, or with `"door": 0` counted from that door's lower left corner |
| `cabinet` | `doors` (2), `drawers` (0) above the doors, `doors: 0` = chest of drawers, `drawer_h` (.16), `legs` (0) height of feet, `open` (false) shelves without doors, `handle`, `handle_mat`, `door_mat`, `top` (.025) |
| `shelf` | `shelves` (4), `books` (true), `fill` (.85), `colors` [..] of the books, `seed` |
| `desk` | `top` (.03) thickness, `corner_r` (0), `edge_mat` band around the top, `drawers` (1) and `pedestal` `{"side": "left"/"right"/"both", "w": .42, "inset": [side, front], "drawer_h": .17, "door": true, "mat": ..}` (there too: `"locks": true` round locks and a key, `"drawer_out"` metres the drawer stands open), `legs` ("panel" with a pedestal, else "metal"), `leg_mat`, `back_panel` (.3) height, 0 = none, `handle_mat` |
| `table` | `legs` "4", "X" (folding, crossed tubes; `cross` "front" / "side" = from where you see the X), "U" (bed table, a loop at each end), "pedestal"; `top` (.025), `corner_r`, `round`, `leg_r` (.011), `splay` (.02) legs spread outwards, `leg_mat`, `edge_mat` |
| `bed` | size = frame, head end at the back. `pillows` (2), `blanket` material or false, `mattress_h` (.5) top of the mattress, `wood` material, `mat` = sheet |
| `mattress` | lies on the floor or a frame, long side = depth. `mat` (checked sheet), `radius` (.055), `wrinkle` (.006), `seed` |
| `pillow` | size of the pillow itself, `stand_deg` (0) = 70 leans on its long edge against the wall behind it, `seed` |
| `blanket` | a thrown quilt. `mat` ({"kind": "quilt"}), `inside` lining, `folds` (1), `seed` |
| `rug` | `bands` `[["#hex", width], ..]` broad stripes from left to right, `fringe` (false), `mat` |
| `sofa` | `seats` (2), `seat_h` (.43), `arm_w` (.17), `legs` (.06), `cushions` (0), `cushion_mat` |
| `chair` | `style` "wood" / "shell", `arms` (false), `seat_h` (.45), `seat_mat` = a cushion |
| `office_chair`, `stool` | `seat_h`; `round` (true) |
| `box` | `open` (false) crate, `lid`, `handles`, `wall` (.006), `bevel` |
| `rounded_box` | `radius` (.05), `edge` (.02) |
| `blob` | soft lump: `wrinkle` (.02), `flat` (.35), `seed`, `mat` ({"kind": "leatherette"}) |

## Things

| kind | options (default) |
|---|---|
| `monitor` | `panel_h` (16:9), `stand` "center", "feet" (TV), "none"; `feet_x` (.32) as a share of the width, `bezel` (.008), `nits` (0 = off, 120 = usual), `lean_deg` tips only the panel; `dust` (0) grey film, `wiped` `[[x0, y0, x1, y1, width], ..]` strokes where a finger took it off, metres from the middle of the panel |
| `laptop` | `open_deg` (105), 0 = closed; `nits`, `mat`, `emblem` (false) a dark mark on the closed lid |
| `suitcase` | lies when it is lower than wide, else stands (`lying` or `pose` "flat"/"upright" to force it). Lying: w = long side, `wheels` "left"/"right" end, `open_deg` (0) gap at the front. `ribs` "diamond", "dashes", "lines", "facets" (shell pressed into shallow slanting faces, worn lines), "none"; `stickers` `[["lid" / "base" / "lid_end" / "base_end", place along that side, height, width, height, turn], ..]`; `lid_shift` `[right, back]` and `lid_turn` = a lid that was only dropped shut |
| `purifier` | `grille` "front", "back", "both", "sides", "none"; `vents` (true = slots at both ends of the top, "full" = ribs over the whole top with a smooth strip at the front), `radius` (.035), `holes_to` (.78), `label` (false) rating plate and seams |
| `fan` | pos = ceiling point, size [diameter, drop, diameter]. `blades` (3), `phase_deg` (0) = turns the first blade away from the front, `blade_w` (.135), `pitch_deg`, `mat`, `blade_mat` |
| `frame` | `mirror` (false), `art` `{"a", "b", "c"}` colours of an abstract print, `border`, `mount` (.05) |
| `mug`, `plant` | plant: `leaves` (26), `pot_mat`, `seed` |
| `clutter` | `proxy`, or the plain word in `shape`: `bottle` `flask` `jar` `can` `cup` `glass` `tube` `box` `book` `books` `papers` `pens` `headphones` `vase` `basket` `bowl` `plate` `mouse` `phone` `tape` `toy` (sitting animal) `clock` `bag` `keyboard` `speaker` `strip` (sockets) `coil` (cable) `shoes`. `mat` = main colour, `mat2` = lid, cap, cushion or label, `seed`; `label` = colour of the paper round a bottle, null = none |
| `clutter`, detailed | more `proxy` words, see the next table; all of them, and `bottle`, take `label` (colour of the paper label, `null` = none), `ink`, `band` (colours printed on it: blocks the size of words, nothing to read), `lie: true` (tipped over, resting on its side; `size` stays that of the standing thing), `seed` |
| `note_grid` | sticky notes, never with writing. Exact: `notes` `[[x, y, "#hex", turn_deg, size], ..]`, middle of each note from the lower left corner (last two optional). Or random: `density` (.75), `colors` `[["#hex", share], ..]`, `dense` "center", "left", "right", "even" (two patches that meet in a room corner: each dense on the corner side), `note` (.076), `curl` (.012), `seed`; `written` [colours] = these notes get illegible scribble |
| `curtain` | `panels` `[{"w": share, "mat": .., "folds": n}, ..]` from left to right on one rod, `folds_per_m` (13), `gather` (1), `rod` true / false / `{"x0": -.5, "x1": .8, "r": .0125, "dark_ends": true}` in metres from the middle, `rings` (true), `rod_mat` |
| `beam`, `column` | take the wall's material when they have none |
| `wall_plate` | `type` "switch", "socket", "blank", "detector" (smoke detector: w = diameter, d = how far it sticks out), "hook", "fitting" (rest of a wall lamp), "stub" (pipe end); `n` number of rockers or outlets |
| `cable` | `points` (room coordinates), `r` (.003), `sag` (true) = smooth line, `flat` (0) = width of a flat strap instead |
| `string_lights` | switched-off fairy lights: `points`, `spacing` (.09), `heaps` (see `fairy`), `wire_r` (.0011), `tapes` (0) number of paper tape tabs that hold it |
| `mesh` | `mesh` = file relative to room.json (or absolute), .npz of `roomtwin/softmesh/kit.py` or .glb; `parts` `[{"group": "cushion", "mat": ..}, {"faces": [first, count], "mat": ..}]` overrides the file's materials, `mat` for the rest, `fit` (false) = scale to `size`, `smooth`. File missing: a soft lump of `size` stands in |

### Small things with detail (`clutter`)

What a desk is full of, close enough for a phone at two metres. The plain words above are simpler and lighter.

| `proxy` | what, and its own options |
|---|---|
| `soda` | big clear bottle with waist and screw cap: `fill` (0) share that is full, `drink` colour |
| `can`, `dropper`, `spray`, `flatbottle` | drink can with lid, dropper bottle, pump bottle, flat gel bottle |
| `budsjar`, `screwjar` | clear jar with cotton buds; jar with ribbed lid, `label_turn` turns the label away |
| `pot` | ribbed plant pot: `ribs` (14), `soil` (true) |
| `pencup` | wire mesh cup: `count` of pens |
| `carton`, `tray` | printed box, `top` colour of the lid; round tray, `crumbs` (26) |
| `tablet` | in a folding case that stands it up: `tilt_deg` (28) |
| `notebook`, `planner` | wire-bound with a printed cover (`art` as for `frame`, `"blocks": 1` = flat shapes; `bind` "left"); thick diary with a closing strap |
| `tulips` | a bunch lying down: `count`, `mat` heads, `mat2` leaves |
| `card` | folded card standing open: `open_deg` (70), `mat` outside, `mat2` inside |
| `sheet`, `crumple` | one curled sheet; a wrapper or paper scrunched into a ball (as high as wide) or left flat |
| `bundle`, `lanyard`, `strap`, `spring` | wrapped cable with plugs (`r_mm` 1.7), band with a card, loose strap, coiled cord (`pitch`) |
| `pen`, `clipper`, `cutter`, `remote`, `disc`, `grip` | pen, nail clipper, box cutter, remote control, lens cap, hand trainer |

## Lamps (`lights[]`: also `lumens`, `cct`, `on`, `movable`, `owned`)

| kind | options (default) |
|---|---|
| `tube` | pos = middle of the lamp on the wall, `length` (1.2), `to_wall` (.28) share of the light that runs up and down the wall, each |
| `ring` | size [diameter, height of the ring's centre, ..], `tilt_deg` (0) > 0 looks down, 90 = lies flat; `phone` (true) empty clamp, "wide" = turned; `legs_r` (.36), `legs_deg`, `white` (false) |
| `lamp` | `style` "disc" (bent arm, flat head; `hole` (0) .. .85 of the head cut out = a flat ring), "mushroom" (metal stem, glowing disc), "shade", "arm"; the head reaches to the front; `mat`, `shade_color` |
| `pendant` | pos = ceiling point, size [w, drop, d], `style` "globe", "shade", "bulb" |
| `panel` | pos = middle of the glowing face, size [w, h], `tilt_deg`, `stand` (false) |
| `window` | daylight through an opening: pos = middle of the glass, size [w, h]. When an opening lies within 60 cm, the view behind that glass brightens and darkens with this lamp |
| `fairy` | `points` = the wire, `spacing` (.09) between bulbs, `heaps` `[{"pos": [x, y, z], "size": [w, h, d], "bulbs": 45}, ..]` = string dropped in a pile, `seed`, `wire_r` (.0011), `run_dim` (1) brightness of the bulbs along the wire against those in the piles |

## The room (`room`)

`wall_mat`, `wall_mats {"2": ..}`, `floor_mat`, `floor_dir_deg` (direction of the planks: 0 = along x), `ceiling_mat`, `skirting` (.07) height, `skirting_mat`.

`openings[]`: `wall`, `s0`, `s1` (metres along the wall from its first corner), `y0`, `y1`, and

| kind | options (default) |
|---|---|
| `door` | `open_deg` (0) into the room, negative = outwards; `open: true` = 75; `hinge` "left"/"right" seen from inside; `recess` (.03) depth of a closed leaf; `style` "panels"/"flat"; `casing` (true) false = the frame sits inside a plastered reveal; `bolt` (false); `mat` leaf, `frame_mat`, `handle_mat` |
| `window` | also glazed doors (y0 = 0). `panes` (2) or `mullions` [metres from s0], `transoms` [heights above the floor], `leaves` [bay numbers with an opening sash and a handle], `frame_w` (.05), `frame_mat`, `sill` |
| `opening` | a passage; `casing` (false) |
| all | `outside`: "dusk", "night", "day", "white", "hall" (dim corridor; `{"look": "hall", "depth": 1.8, "mat": .., "floor_mat": ..}`) or null. Default: windows dusk, open doors and passages hall. The view is invented, never a photo. `{"look": "dusk", "nits": 7, "horizon_deg": 0, "seed": 1}`; `side_deg` = from this direction to the right the side wall of a balcony (`side` colour) hides the view |

## Person (`subject`)

`hidden` (false) = starts invisible and moves nothing; the "Me" panel shows them. `pose` "standing", "seated", "talking"; `height`; `seat_h` = what they sit on: chair .45, bean bag .30, edge of a floor mattress .12. A chair comes along
only above .36. Each shot may have its own `subject`.

## Materials (`{"kind": .., "color": "#hex", ..}`)

Everything is computed, in true size; no pictures, no downloads. `spec` (laminate, patchwork, plastic, paint; about .5) = how much a surface mirrors: phone
pictures show dark furniture darker than physics does, .2 to .3 gives that look.

`color` is the colour of the thing itself, not of the pixels in a photo: a photo adds the light, the exposure and the phone's own contrast. A good
estimate: take linear pixel values of the thing and of the wall next to it (same light), divide, multiply by the wall's own colour. Directly picked
colours come out too bright, dark things most of all. `python -m roomtwin.blend.compare` shows the remaining difference.

| kind | options (default) | for |
|---|---|---|
| `plaster` | `mottling` (.025), `waves_mm` (2.5), `rough`. A wall somebody lives with, 0 = new, 1 = badly kept: `stains`, `grime` (above the skirting), `cracks` (hairlines), `scuffs` (short strokes, nail holes); `trowel_mm` edges of old filler, seen when light grazes the wall; `seed` so that walls differ. At known places: `marks` `[[along, height, radius or [w, h], "#hex", strength], ..]` and `lines` `[{"at": [[along, height], ..], "w": mm, "k": strength}, ..]` for cracks | walls |
| `wood_planks` | `plank_w` (.19), `plank_l` (1.28), `grain` "straight" / "wavy" (wandering dark streaks of acacia, walnut, mango; then `contrast` 1 is a lively floor), `joints` `{"y0": .., "x": [..]}` = where the real boards end, row by row, `contrast` (.56) of the grain; laminate floors in photos need .5 to .7, `variation` (.09) between planks, `figure` (1), `rough` (.34), `gap_mm`, `dark`; `wear` (0..1) = dull paths, fine scratches, dirt in the joints; `chips` `[[u, v, length, width], ..]` broken board edges; `swirl` (0..1) = the grain wanders and shows pale flecks and dark pores (acacia) | floors |
| `laminate` | `grain` "u" (along the width) / "v" (upright), `dark` colour of the lines, `contrast` (.42), `figure` (1), `rough`, `style` "plain" / "wavy" (walnut, zebrano; then `contrast` 1 is strong), `scale`, `wear` (0..1) = a used table top: film, rings of cups, scratches | wood-look boards; `contrast: 0` = plain |
| `patchwork` | `pieces` "mosaic" (a common embossed wardrobe laminate, 21 x 15 cm repeat) or `{"tile": [w, h], "pieces": [[x, y, w, h, finish], ..]}` in mm, finishes pale, plain, deep, sand, sand-, hatch, bricks; without it random rectangles: `tile_m` (.38), `contrast` (.42) in colour, `gloss` (.22) in shine, `lean` (.014) = how much the pieces tilt against each other, which makes them sparkle, `groove` (1) how pale the lines between them are, `bump_mm`, `seed` | embossed small rectangles |
| `stripes` | `bands` `[["#hex", width], ..]`, `unit_m` (.004) metres per width 1, `along` "u"/"v", `cloth` (true), `jitter` (0) = streaky | striped cloth or boards |
| `fabric`, `fabric_check` | `thread_mm`, `sheen`; fabric: `wrinkle_mm` (0) sharp creases of worn clothes, `print` colour(s) of scattered dots or flowers, `print_m`, `print_size`, `flowers: 1` = the dots become blossoms on thin stems; check: `quilt_m` (0) distance of quilting stitches, `crease_mm` (0) the same for a rumpled sheet, `bands` as above with `check_m`, or `color` + `stripe` in equal squares | cloth, sheets |
| `quilt` | `motif` colour, `motif_m` (0 = none), `stitch_m` (.07) | plush blanket |
| `leatherette` | `wrinkle_mm`, `crease_mm` (0) sharper folds of a slack cover, `rough`, `dusty` (0) = grey dust on what faces up | bean bag, seats |
| `label` | `ink`, `band`, `w`, `h`, `seed`: printed paper with nothing to read | set by the builders |
| `wiremesh` | `cell_mm` (3.4), `wire` (.24) share that is wire | steel mesh one can look through |
| `metal` | `rough` (.34) | smooth satin metal: laptop lids, steel bottles |
| `paint` | `worn` (0..1) dull clouds, hand dirt towards the edges, chips that show `under`; `marks` as for `plaster` | doors, frames |
| `plastic` | `worn` (0..1) pale scratches, rubbed edges, dust | chairs, cases |
| `brushed_metal`, `glass` (`tint`), `mirror`, `paper`, `sheer` (`opacity`), `leaf`, `skin`, `hair` | `rough` | |
| `speckle` | `spot` colour, `amount` (.45), `scale` (120; 60 = terrazzo) | spotted paint, stone |
| `wicker` | `hole`, `cell_mm` | baskets |
| `perforated` | `pitch_mm`, `y0`, `y1` | drilled grilles |
| `tiles` | `tile_m` (.6), `gap_mm` | floor tiles |
| `screen`, `emitter`, `art`, `outside` | set by the builders | |
