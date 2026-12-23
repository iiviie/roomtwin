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
the soft things (`work/room1/meshes`, made from photos and depth by `roomtwin.softmesh`, [soft-objects.md](soft-objects.md); the script makes them when they are missing).

What happens inside:

1. `python -m roomtwin.fit rooms/room1` solves the furniture from named corners (`answers/*.json`), adds `parts/*.json` and `base.json`, lets things stand on
   what they stand on and writes `room.json`. **Never edit `room.json`**, change the file a thing comes from:

   | file | holds |
   |---|---|
   | `base.json` | walls, beam, lamps, wall colours, the person |
   | `answers/desk-side.json`, `floor-side.json`, `desk_corner.json`, `openings.json` | corners read in the photos; sizes and places of big furniture are solved from them |
   | `parts/desk-side.json`, `floor-side.json` | looks and options of everything, and small things placed by hand |
   | `parts/soft.json` (written by softmesh from `soft_tasks.json`) | chair, bean bag, clothes, sack, blanket, seat pads |
   | `parts/lights.json`, `parts/views.json` | light set-ups, free views |

2. `roomtwin/blend/make.py` builds the `.blend`: collections per kind of thing, photo cameras with their photos, shots, metered light set-ups.
   All options of all objects: [objects.md](objects.md).

The photos were taken in two sittings. Between them the chair, bean bag, sack, clothes, purifier and small things moved. **Session A is the default**
(IMG_7280 to 7285, the whole room is visible); an object that was elsewhere in session B carries its second place in `sessions`.

## What is in the file

About 130 objects, each one separate, named and movable: things that stand on the desk move with the desk, "tidy" hides the clutter with one click.

- **Free views** open with the file: from the door, desk corner, from the balcony, from the chair (three directions), from the mattress, from the desk, to the window.
- **Photo cameras** (collection "Photo cameras"): stand where a photo was taken; the panel button "Photo over the view" lays the photo half transparent on top.
  For that, smaller copies of the photos are packed into the `.blend`: whoever gets the file gets the photos.
- **Light set-ups**: "As photographed" (tube, desk lamp, fairy lights), "Ring light on", "Lamp and fairy lights only", "Daylight". Each sets white balance and exposure.
  The exposure is one number per set-up, metered in the first view. Other views can be off with it (the bed and the door wall 1 to 1.2 stops too bright; by daylight the desk corner 2 stops too dark):
  press "Auto exposure" in the panel after changing the view. The file opens in the quick renderer (EEVEE), whose shadows are softer and flatter than those of
  the pictures in `looks/`, which are rendered with Cycles and metered view by view.

## How sure is it

| | how it was found | how good |
|---|---|---|
| room outline, ceiling 2.86 m | planes through the multi-view depth, scale from a closed laptop of known size | 1 to 2 cm; window alcove up to 7 cm. No tape measure has checked it yet |
| wardrobe, desk, screen, folding table, purifier, suitcase, balcony door, notebooks | corners named in 2 to 7 photos, solved together | 0.5 to 1.5 cm, 1 to 3 px in the photos |
| side table (width), ceiling fan (blade tips), second laptop, room door height | same, but partly hidden | 3 to 10 cm in the hidden direction |
| bottles, jars, boxes, pillows, wall sockets, sticky notes | one or two points in two photos, size read off | about 1 cm in place; shapes are stand-ins |
| 20 smallest things on the desk (`"source": "user"` in `parts/`) | read off a straightened view of the desk top by eye | about 2 cm |
| chair, bean bag, clothes, sack, blanket, seat pads | own meshes shaped after photos and depth | front sides follow the photos; backs that no photo shows are invented |
| floor boards | width 18.3 cm, length 120 cm and the end joint of 18 rows measured on straightened photos | joints within 1 cm; the grain is drawn by formula, not copied |
| wardrobe pattern | tile of 21 x 15 cm with 23 pieces measured in the straightened front | the embossing inside the pieces is invented |
| colours | compared patch by patch in linear light, render against photo, under the same lamps | about 10 % for matt things, worse for glossy black |
| tube light 1700 lm, 5500 K | two light models against the photos | brightness 900 to 2700 lm; colour assumed from the look |
| desk lamp 70 lm / 2000 K, fairy lights 40 lm | matched to the lit wall behind them | factor of 2 |
| ring light, brass lamp, **daylight** | never on in a photo, no photo by day | brightness is typical for such lamps, not measured |
| hallway, view outside, balcony | hardly visible | invented |

Sticky notes, book covers, screens and labels are deliberately without real writing.

## Known weaknesses

Worst first, from laying renders over the photos (mean brightness difference per photo 12 to 20 of 255):

1. **The clothes on the bean bag** have the right colours and places but read as soft clay: few sharp folds, no seams or buttons.
2. **The camera's own processing is not copied.** A phone brightens far walls and tames the glow of a lamp. In the photos the wall next to the tube is about
   30 % darker, and the walls by the bed and the door about 20 % brighter, than in the model at the same overall exposure.
3. **Everything is clean.** Stains, cracks in the plaster, scratched door edges, a chipped floor board and dust are left out on purpose or only hinted at.
4. **Bedding**: the sheet has painted creases but lies flat where the real one is rumpled, and the pillows are plain cushions with a guessed print.
5. **Small things are stand-ins**: right size, colour and place, plain labels, simplified shapes (tulips, cans, toy).
6. **Room door**: in the wide-angle photo from the doorway the door frame at the left edge covers a little more of the picture than it should: that wall or its frame is about 2 cm off.
7. **Session B** moves what was measured in both sittings; things that only appear there (a second tripod, crumpled paper) are missing.
8. **Daylight, hallway and balcony** are invented, see the table.
