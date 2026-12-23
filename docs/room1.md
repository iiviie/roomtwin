# room1: the first real room as a Blender file

A 4.9 x 3.1 m bedroom, measured from 13 phone photos and rebuilt from clean, separate objects. This page is for somebody who was not
there: what the file contains, how sure each part is, and how to build it again. The photos, pictures of the room and the `.blend` itself
are private and never in git; what is in git are numbers, colours and plain names.

## Build it

```bash
rooms/room1/build.sh              # -> rooms/room1/room.json and work/room1/room.blend (1 to 2 minutes plus the waiting line of gpulock)
rooms/room1/build.sh A --looks    # also renders every photo camera next to its photo and all free views into work/room1/looks/
rooms/room1/build.sh B            # the room as it was in the second set of photos -> work/room1/room_B.blend
```

It needs, all git-ignored: the photos (`data/room1/images`), the cameras (`outputs/room1/best/cams.json`, how: [capture.md](capture.md)) and the meshes of
the soft things (`work/room1/meshes`, made from photos and depth by `roomtwin.softmesh`, [soft-objects.md](soft-objects.md); the script makes them when they are missing; the falling cloth takes about five minutes, once).

What happens inside:

1. `python -m roomtwin.fit rooms/room1` solves the furniture from named corners (`answers/*.json`), adds `parts/*.json` and `base.json`, lets things stand on
   what they stand on and writes `room.json`. **Never edit `room.json`**, change the file a thing comes from:

   | file | holds |
   |---|---|
   | `base.json` | walls, beam, lamps, wall colours, the person |
   | `answers/desk-side.json`, `floor-side.json`, `desk_corner.json`, `openings.json` | corners read in the photos; sizes and places of big furniture are solved from them |
   | `parts/desk-side.json`, `floor-side.json` | looks and options of everything, and small things placed by hand |
   | `parts/soft.json` (written by softmesh from `soft_tasks.json`) | chair, bean bag, sack, blanket, seat pads, and the heap of clothes as measured |
   | `parts/soft_cloth.json` (written by `softmesh.drape` from the list `cloth` in `soft_tasks.json`) | clothes, sheet and pillows as cloth that fell into place; read after `soft.json`, so it replaces the measured heap |
   | `parts/lights.json`, `parts/views.json` | light set-ups, free views |

2. `roomtwin/blend/make.py` builds the `.blend`: collections per kind of thing, photo cameras with their photos, shots, metered light set-ups.
   All options of all objects: [objects.md](objects.md).

The photos were taken in two sittings. Between them the chair, bean bag, sack, clothes, purifier and small things moved. **Session A is the default**
(IMG_7280 to 7285, the whole room is visible); an object that was elsewhere in session B carries its second place in `sessions`.

## What is in the file

About 150 objects, each one separate, named and movable: things that stand on the desk move with the desk, "tidy" hides the clutter with one click.

- **Free views** open with the file: from the door, desk corner, from the balcony, from the chair (three directions), from the mattress, from the desk, to the window.
- **Photo cameras** (collection "Photo cameras"): stand where a photo was taken; the panel button "Photo over the view" lays the photo half transparent on top.
  For that, smaller copies of the photos are packed into the `.blend`: whoever gets the file gets the photos.
- **Light set-ups**: "As photographed" (tube, desk lamp, fairy lights), "Ring light on", "Lamp and fairy lights only", "Daylight". Each sets white balance and exposure.
  The exposure is one number per set-up, metered in the first view. Other views can be off with it (the bed and the door wall 1 to 1.2 stops too bright; by daylight the desk corner 2 stops too dark):
  press "Auto brightness" (part Light of the panel) after changing the view. The file opens in the quick renderer (EEVEE), whose shadows are softer and flatter than those of
  the pictures in `looks/`, which are rendered with Cycles and metered view by view.

## How sure is it

| | how it was found | how good |
|---|---|---|
| room outline, ceiling 2.86 m | planes through the multi-view depth, scale from a closed laptop of known size | 1 to 2 cm; window alcove up to 7 cm. No tape measure has checked it yet |
| wardrobe, desk, screen, folding table, purifier, suitcase, balcony door, notebooks | corners named in 2 to 7 photos, solved together | 0.5 to 1.5 cm, 1 to 3 px in the photos |
| side table (width), ceiling fan (blade tips), second laptop, room door height | same, but partly hidden | 3 to 10 cm in the hidden direction |
| bottles, jars, boxes, pillows, wall sockets, sticky notes | one or two points in two photos, size read off | about 1 cm in place; shapes are stand-ins |
| the smallest things on the desk and side table (`"source": "user"` in `parts/`) | read off a straightened view of the desk top by eye | about 2 cm |
| chair, bean bag, sack, blanket, seat pads | own meshes shaped after photos and depth | front sides follow the photos; backs that no photo shows are invented |
| clothes, sheet, pillows (`"source": "generated"`) | flat patterns laid where the photos show each piece, then simulated | right piece at the right place (judged by eye against two photos, not measured), own folds: no fold is copied from the photos |
| cracks and dirty spots on the walls, chipped floor boards | the long cracks and big stains read off straightened wall views (`lines`, `marks`), the rest random | drawn ones by eye, some centimetres |
| floor boards | width 18.3 cm, length 120 cm and the end joint of 18 rows measured on straightened photos | joints within 1 cm; the grain is drawn by formula, not copied |
| wardrobe pattern | tile of 21 x 15 cm with 23 pieces measured in the straightened front | the embossing inside the pieces is invented |
| colours | compared patch by patch in linear light, render against photo, under the same lamps | about 10 % for matt things, worse for glossy black |
| tube light 1700 lm, 5500 K | two light models against the photos | brightness 900 to 2700 lm; colour assumed from the look |
| desk lamp 70 lm / 2000 K, fairy lights 40 lm | matched to the lit wall behind them | factor of 2 |
| ring light, brass lamp, **daylight** | never on in a photo, no photo by day | brightness is typical for such lamps, not measured |
| hallway, view outside, balcony | hardly visible | invented |

Sticky notes, book covers, screens and labels are deliberately without real writing.

## Known weaknesses

Worst first, from laying renders over the photos (mean brightness difference per photo 13 to 18 of 255) and from looking at views nobody photographed:

1. **The camera's own processing is not copied.** A phone brightens far walls and tames the glow of a lamp. In the photos the wall next to the tube is about
   a fifth darker, and the walls by the bed and the door about 20 % brighter, than in the model at the same overall exposure. Part of the first number was real and is fixed:
   the tube sits closer to its wall than assumed (6 cm, not 11) and its housing keeps light off it.
2. **Clothes** have real folds but no seams, buttons, pockets or prints; from very close they look like cut cloth, which they are.
3. **The blanket** is still the measured shape with a printed star pattern: its edge is too thick and round, the lining lies too smooth.
4. **Small things are generic**: right size, colour and place, made-up labels, simplified shapes (toy panda, folders). About 100 things lie on desk, side table and
   floor; bits smaller than about 2 cm are left out.
5. **The floor pattern is drawn by formula.** Boards and joints are where they are, but the knots and arches of the real print are not copied.
6. **Session B** moves what was measured in both sittings; things that only appear there (a second tripod, crumpled paper) are missing.
7. **Daylight, hallway and balcony** are invented, see the table.

Solved since the first version: the room door's wall was 2.9 cm too close to the door edge (found with two photos together, both now agree within a pixel);
walls and floor show wear; 65 things lie on desk and side table instead of 47, and clothes, sheet and pillows are cloth.
