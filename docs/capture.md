# From a folder of photos to a measured room (`roomtwin new`, `roomtwin objects`)

You give a folder of phone photos. You get, in `rooms/<name>/`, where every photo was taken, how big the room is, its walls, floor
and ceiling, a depth map in metres for every photo, and an empty `room.json`. Then somebody with eyes names the furniture and points at its corners, and
the program checks those points. Turning them into furniture is the next part (`roomtwin/fit/`).

```bash
.venv/bin/python -m roomtwin.cli doctor                                  # is everything installed?
.venv/bin/python -m roomtwin.cli new ~/Desktop/photos --out rooms/x      # add --known "ceiling=2.60": one length from a tape measure
.venv/bin/python -m roomtwin.cli objects rooms/x --tasks                 # writes task sheets, says what to do, checks the answers
```

In Claude Code, "turn the photos in ~/Desktop/photos into my room" does all of it (`.claude/skills/roomtwin/SKILL.md`).

## Taking the photos

12 or more, standing, from every corner and from the middle, each piece of furniture in two photos from clearly different places, with its feet on the floor
visible. Include each wall's corners, the ceiling once or twice, and the door from inside. Do not zoom or crop, and do not move things in between. HEIC and JPEG
work. Measure one length with a tape while you are there, best the ceiling or the longest wall: photos do not contain the size of a room (next but one section). The lens comes from the EXIF data; without it 26 mm is assumed and the program says so. Photos taken more than 20 minutes apart become separate sessions, because things may have moved
(`--session-gap`).

## Files of a room

| file | what | in git? |
|---|---|---|
| `cams.json` | per photo: `K`, size, `R`, `t` (metres, floor y = 0), `session` | may |
| `shell.json` | walls, ceiling, openings, with the evidence and `assumed` sides | may |
| `room.json` | the result, `roomtwin.scene/1` (`docs/design.md`). It counts for walls and openings too, once it exists: `shell.json` is only the evidence | may |
| `capture.json` | where the size comes from and how sure it is, your measured lengths, unfinished steps, floor check, sharpness of the photos, timings | may |
| `answers.json` | what was read off the photos (format: `roomtwin/capture/tasks.py`) | may |
| `private/` | upright copies of the photos, task sheets, overlays, `checks/plan.png` | never |
| `work/` | network output, depth maps, logs, `room.blend` | never |

`roomtwin.views.scene_paths("x")` and `roomtwin.capture.rooms.Room("x")` know these places. `room1` is older and keeps its own
(`data/room1`, `outputs/room1/best`, `work/`); both functions translate, so code written for one works on the other.

## The six steps

Each step is skipped when it is done, so after an interruption the same command goes on. It starts again by itself when the photos in the folder have changed (a photo
more, a blurred one less), and refuses a folder with quite different photos. `--redo cameras` (or `photos`, `mono`, `frame`, `depth`, `shell`)
repeats from there. New walls mean an empty `room.json`: the old one is kept in `work/room_before_redo.json`, and `roomtwin objects` puts the furniture back from the answers.
The networks run behind the queue (`roomtwin/gpulock.py`) in pieces of at most 8 minutes.

1. **Photos.** Upright copies, focal length from EXIF, sessions, a warning about shaken ones (how steep the strongest edges are, in the worst direction; `photos.sharpness`). Photos whose shape MASt3R's loader cannot take exactly (16:9) lose a few pixel rows.
2. **Cameras.** MASt3R with the known focal lengths, every photo against every other (`methods/mast3r/run.py`).
3. **Depth of single photos.** MoGe-2, with the lens from EXIF and with its own guess (`methods/monodepth/run.py`).
4. **Floor, up, walls, size** (`capture/frame.py`, `capture/scale.py`). "Up" starts from how people hold phones: the direction that is most square to all the photos' horizontal axes. The
   floor is the lowest large level plane below the cameras. The wall direction is the peak of the surface normals. Size: next section.
5. **Metric depth** (`roomtwin/metric_depth.py`, method in `docs/rebuild.md`).
6. **Walls** (`roomtwin/shell.py --room`, method in `docs/shell.md`), from the metric depth instead of the raw points. A ceiling or a whole side that no photo shows is assumed (2.6 m; where the seen things end)
   and listed in `shell.json: assumed` and on the screen. Closed doors look like wall here; they come with the furniture answers.

## How big is the room?

Photos never contain the size of a room. **Measure one length with a tape**; everything else is a guess, and this section says how good a guess.

`roomtwin new` collects opinions, each with an uncertainty, and takes their weighted mean:

| opinion | trusted to | why |
|---|---|---|
| MASt3R (trained on metres) | 8 % | its errors in the first four rooms below |
| MoGe-2 (depth of single photos; mean of its answers with the true lens and with its own guess of the lens) | 7 % | the same |
| ceilings are about 2.75 m high | 10 % | 2.4 m in many flats, 3.1 m and more in old houses |
| after `objects`: doors are 2.08 m high | 5 % | 2.0 to 2.2 m nearly everywhere |
| after `objects`: desks are 0.74 m high | 5 % | a raised standing desk contradicts the others and is left out |

Opinions of one kind err together: the networks learned from similar data, and a room with a high ceiling has high doors. Each kind therefore counts as correlated (0.5). The printed range is
two sigmas wide and meant to hold 9 times out of 10. Without a measured length it is never less than 5 %, however well the guesses agree, also when the reader recognises a thing of known size (`"model"` of a laptop, trusted to 2 %).

| room (size error of each opinion) | MASt3R | MoGe-2 | ceiling | door | desk | **photos only** | **door and desk read** |
|---|---|---|---|---|---|---|---|
| room1, 13 real photos, against its MacBook ruler | +2.4 | +3.0 | −4.5 | in one photo only | −4.3 | **+0.6 %** | −1.7 % (desk only) |
| invented demo room, ceiling 2.60 m | −7.4 | −3.2 | +5.6 | +2.8 | +0.9 | **−1.8 %** | −0.5 % |
| "altbau": L-shaped, ceiling 3.10 m, door 2.20 m | −11.2 | −4.4 | −10.9 | −5.6 | −2.1 | **−8.2 %** | −4.4 % |
| "tiny": 2.0 x 2.6 m, ceiling 2.35 m, half the photos ultra-wide | +2.6 | +6.6 | +16.6 | +6.9 | +3.8 | **+8.4 %** | +4.6 % |
| "studio": 5.4 x 3.7 m, ceiling 2.48 m, desk raised to 1.08 m, 24 mm lens | −8.4 | +1.2 | +9.4 | in one photo only | −32, left out | **+0.9 %** | +0.9 % |
| "flat": 3.1 x 3.8 m, ceiling 2.95 m, 12 photos | −7.0 | −2.1 | not found | −0.9 | −1.6 | **−3.9 %** | −2.1 % |
| printed range | | | | | | +-11 to 13 % | +-7 % |

Believe the range, not the lucky first two rooms: there the guesses erred in opposite directions. In the first version of this program the ceiling and door were trusted far too much (6.5 and 2 %); it printed 5 % for
"altbau" and "tiny" and was wrong by twice that. Those two rooms were made by an independent tester to break it. "Studio" and "flat" were rendered after the uncertainties in the first table were fixed, with a lens that bends straight lines by 1 %,
1 to 5 pixels of hand shake and jumping exposure: they are the blind test of the printed range, though only two rooms.

**A length you measured** replaces the guesses and is only compared with them:

```bash
roomtwin new photos --out rooms/x --known "ceiling=2.60"          # or later, at any time:
roomtwin scale rooms/x --known "room length=4.2" --known "room width=3.1"      # also "wall 2=3.4", "door width=0.8"
roomtwin scale rooms/x --known "desk width=1.22"                  # noted now, used once the desk's corners are read
roomtwin scale rooms/x --forget "desk width"                      # take one back
```

- Several lengths are averaged, a new one with the same name replaces the old one, and two that contradict each other are named.
- "Room length" and "room width" are the longest distances between facing walls, also in an L-shaped room. Wall numbers are in `private/checks/plan.png`.
- A length that contradicts all guesses by more than 20 % is refused, because it is nearly always the wrong pair of walls or a slip; `--sure` forces it.
- A ceiling or wall that no photo shows cannot set the size: a given ceiling height is then only used as the ceiling height.
- Two ends clicked in photos work too: `--known-file`, format in `capture/known.py`.

Correcting takes 10 seconds: cameras, depth maps, walls, openings and furniture are multiplied by one number, all of them or none, so it can be interrupted. Walls moved by hand
(`roomtwin wall rooms/x 2 --move 0.12`) and fitted doors stay. Shots and light advice contain distances in words: run those commands again.

## Measured on rooms whose truth is known

Invented rooms were rendered as phone photos (noise, JPEG, HEIC, plausible EXIF) with known cameras: `tests/capture/render_demo.py`, `render_room.py`, `finish_demo.py`.
`roomtwin new` got only the photos. `tests/capture/compare_demo.py` compares. Independent of the size:

| room | photos | cameras off, median (worst) | walls off | floor | found by itself |
|---|---|---|---|---|---|
| demo, 4.20 x 3.40 m | 14 | 3.5 mm (5.3), 0.09° | 0.6 to 1.5 cm | 0.07° tilted, 1 cm high (a rug covers much of it) | window, 13 cm too narrow behind its curtains |
| "altbau" | 11 | 3.3 mm (7.9), 0.11° | 0 to 5 cm | 0.22°, 0.6 cm | neither window nor closed door |
| "tiny" | 10 | 2.8 mm (9.7), 0.25° | 0.5 to 2.7 cm | 0.16°, 0.9 cm | not the closed door |
| "studio" | 12 | 7.2 mm (19), 0.25° | 0 to 3 cm | 0.42°, 0.3 cm | the window, 15 cm too narrow; not the closed door |
| "flat" with one more photo (below) | 12 | 9 mm (32), 0.7° | 0 to 5 cm | 0.11°, 0.1 cm | neither window nor closed door |
| room1, real photos, against the older hand-checked result | 13 | same method, so no test (0.2 mm) | 0 to 1.5 cm, in the alcove 5 and 7 cm | 0.05° | the open door |

Closed doors look like wall and bare windows are often burnt out: both come with the furniture answers, and the program says so.

**When photos hang together badly.** In "flat" the door is in two photos that share only the edge of a bookshelf and a picture with the rest, and the room has a second picture with the same print. Both photos were placed 18° turned, 64 and 81 cm
off, and nothing contradicted. Now every photo is asked separately where its walls are (MoGe-2's surface directions, which know nothing of the other photos). In six rooms the 69 well-placed photos saw them up to 7° off, these two 16 and 19°. More than 10° gives a
warning that names the photos; it stays in `roomtwin status` until the photos fit. Turned artificially by 15°, 97 % of the photos are noticed; a photo that is only shifted, or turned by 90°, is not.

The named photos are left out when floor, size and walls are determined (else the floor came out tilted by 3° and the walls up to 33 cm off; without them 1 to 13 cm). The real cure is one more photo, as the program says: with a single picture that shows bookshelf, picture and door
together, the same command put all 12 cameras right, 0.4 to 3 cm.

With a measured length the demo room came out like this:

| | photos only | door and desk read | `ceiling=2.60` | `room length=4.2` | `desk width=1.5` | bookshelf height, marked in photos |
|---|---|---|---|---|---|---|
| size error | −1.8 % | −0.5 % | +0.5 % | +0.7 % | +1.4 % | +1.7 % |
| printed range | +-11 % | +-7 % | +-1.8 % | +-1.4 % | +-2.8 % | +-2.4 % |

**All the way through.** `roomtwin build` made the furnished demo room, shots, light advice and Blender file from the 14 photos and the answers of the next section in one command. Apart from the size error, 16 of 18 things stand within 2.2 cm of their true place
(median 1.0 cm) and their sizes agree within 2.5 cm. The other two: the bed is 4 cm off and 10 cm too short (its corners are under the blanket), the plant is 8 cm off. The door is right to 1 cm, the window 5 cm too narrow behind
its curtains.

![Top: three of the 14 photos of the invented room. Bottom: the room rebuilt from the photos, seen from the same places](images/capture_demo.jpg)

Top: three of the 14 "photos". Bottom: what came out, built by `roomtwin/blend` and seen from the same camera places, with the light the advice for shot 1 suggests (night, ring light on). Place, size and kind of everything come from the photos. Colours
did not when this picture was made: the mug is white instead of red, the green wall is beige. Now they are measured too (see "Colours" below); books are still the builder's own. It looks so similar partly because the invented room was drawn with earlier versions of the same furniture builders.

Time for 14 photos on an M1 Pro: photos 1 s, cameras 9 min, single depth 2.5 min, size 3 s, metric depth 2.5 min, walls 0.5 min: about 15 minutes, plus waiting when other heavy jobs hold the
queue. Correcting the size: 10 s.

## The furniture answers

`roomtwin objects` alternates between the program and a reader. Round 1: a gridded copy of every photo; the reader lists the objects with a box in each photo. Round 2: zoomed crops, up to four
photos of one object on a sheet; the reader names corners by the numbers on the grid. Then the program triangulates every corner and refuses what cannot be true: rays that do not meet, left and right swapped in one photo, a picture that hangs "on the floor". It says which photo is to blame and writes close-ups (`3_recheck`). `private/overlays/all_answers.jpg` shows all outlines for a final look.

The format, the kinds, every corner's exact meaning and the left/right rule are in `roomtwin/capture/tasks.py`, in one place, and the task sheets are generated from it.

**The same mistake in every photo** fits together perfectly and used to pass: the thing then stood mirrored or with its front to the wall. Now the names are held against what must be true of a thing: its corners must not form its own mirror
image, the front of a wardrobe or picture must look towards the photos that show it, a front needs free space before it, a laptop's lid rises from its back edge, a screen looks at the person at the desk, and nothing is five times its usual size. In the
three invented rooms all 41 such exchanges tried (left for right, or turned round) are noticed, and none of the 32 things read in the real room1 is accused. What cannot be noticed: a bed read from the wrong end in mid-room without its headboard, and anything whose sides are all alike.
`"sure": true` on a thing confirms what only looks unlikely. `"points": {}` says that no corner is readable: the thing is listed as not placed.

**Tried once:** a Claude session read the 14 demo photos from the sheets (`tests/capture/demo_answers.json`). It had built this test and so knew the room file, but took every number from the grid. 20 things, about 55 pictures, two rounds. 87 corners were seen in two or
more photos and agree to 1.0 grid units (median of the worst photo per corner; 9 of 10 within 4.3; one unit is about 2 mm at 2 m). Against the true room, 20 corners of stiff things (desk top, bookshelf, wardrobe, laptop, poster) are 0.9 cm off in the median and 3 cm at worst, except one
desk corner half behind the lamp (5.6 cm). The bed, whose corners lie under a blanket, is 4 to 5 cm off.
The checker caught one real mistake (left and right of the bed in a photo taken from its side) and named the right corner. It did not catch a rug corner hidden behind a tripod foot (10 cm off) and the foot of a plant half behind
the chair (17 cm off along the line of sight): two photos from similar directions agree on a wrong point. Comparing such points with the depth maps does not help (tried: the depth agrees to 1 % with the wrong points too).

`--auto` lets the `claude` command do the reading. It is off by default because it sends the sheets, photos of a private home, to Anthropic.

## Colours

`roomtwin objects` ends by measuring the own colour of every wall, the floor, the ceiling, closed doors and all furniture (`roomtwin/fit/colours.py`, 6 to 10 s for 14 photos). "Own colour" is what `room.json` needs: the paint, not the pixel. A white
wall in lamp light is orange in the photo and still white.

How: (1) The boxes of the fitted room say which pixels show which part of which thing. A pixel counts only if the depth map agrees, everything around it shows the same thing, and it is neither burnt out nor black. (2) The light model of `roomtwin/light` says
how windows, lamps and pale walls would light every place. (3) A pixel = own colour x light x what the phone did with this photo (one gain and one white balance per photo), plus what the surface mirrors. All photos are solved together, each visit with its own lamps.
A typical phone contrast curve is taken back first. EXIF exposure is not used: the gain is solved, so missing EXIF does no harm.

**One thing no photo can tell**: a white room in dim light and a grey room in bright light give the same picture. So it is *assumed* that the ceiling is white, and that walls are bright unless they are colourful.

**What the reader says matters.** The order of trust, best first:
| in `answers.json` (or `room.json`) | what happens |
|---|---|
| `"mat": {"color": "#c9a77a", "sure": true}` | stays exactly so |
| `"mat": {"color": "#c9a77a"}`, a guess by eye of the thing's *own* colour | weighed against the measurement; if that is poor (confidence under .45) it only corrects the brightness, under .15 nothing |
| only `"look": "oak top, black metal legs"` | colour words count as a rough guess |
| nothing | the photos alone |

For walls and floor write the same into `room.json`: `"wall_mat"`, `"wall_mats": {"2": ..}`, `"floor_mat"`, `"ceiling_mat"`. The result carries `"source": "photo"`, a `"confidence"` and, if there was one, the guess as `"reader"`; a second run starts from that guess
again and gives the same answer. If you correct a measured colour by hand, add `"sure": true`, else the next run overwrites it.
A blanket with a clear check gets both colours (`color`, `stripe`); other cloth and seats with two get the other one as `second` and its `share` (a note, the builders do not draw it); a seat in clearly another colour than the chair becomes `seat_mat`. Pictures get three colours for the abstract print.

**Measured** as distance in CIELAB (about 2 = barely visible side by side, 10 = clearly another shade, 50 = another colour). Five photo sets of invented rooms, 81 surfaces: furniture and walls painted by dice, other lamps, five different contrast curves, cameras *as found* by the program.
Median / mean:
| | surfaces | program's usual colours | average of the pixels | photos alone | + colour words | reader's guess alone | reader + photos |
|---|---|---|---|---|---|---|---|
| everything | 81 | 26 / 27 | 19 / 19 | 11 / 11 | 8 / 9 | 7 / 8 | **7 / 8** |
| walls | 22 | 27 / 25 | 20 / 21 | 10 / 10 | 10 / 10 | 7 / 6 | 6 / 6 |
| ceilings | 5 | 3 / 4 | 29 / 30 | 2 / 2 | 2 / 2 | 3 / 4 | 5 / 5 |
| floors | 5 | 26 / 20 | 15 / 13 | 12 / 12 | 12 / 10 | 5 / 6 | 5 / 6 |
| doors | 5 | 44 / 36 | 15 / 18 | 14 / 13 | 16 / 14 | 6 / 8 | 5 / 7 |
| wardrobes, cabinets, shelves | 9 | 17 / 26 | 22 / 20 | 15 / 14 | 11 / 11 | 6 / 8 | 6 / 8 |
| desks, tables | 12 | 36 / 34 | 15 / 16 | 6 / 9 | 5 / 7 | 8 / 11 | 7 / 9 |
| beds: cloth | 6 | 21 / 24 | 22 / 22 | 5 / 6 | 5 / 7 | 8 / 9 | 7 / 7 |
| glossy *and* dark (all kinds) | 10 | 19 / 28 | 8 / 11 | 15 / 12 | 6 / 9 | 5 / 5 | 5 / 6 |

How to read this honestly:
- The gain is large where nobody named a colour (27 to 11), and small on top of a careful guess by eye (8.0 to 7.5; large misses over 20 fall from 4 % to 1 %). So let the reader name colours.
- The reader was a Claude session that also wrote this code; it wrote its guesses down before the true colours were opened. Colour words existed for two of the five sets only.
- Three of the five sets were looked at while the method was built. Two were scored first with a finished method: photos alone 15 / 14, with words 9 / 11, reader 7 / 9, reader + photos 7 / 8. Small changes after that made it 15 / 13, 8 / 9 and 7 / 8.
- **Dark glossy things** come out too bright from the photos alone, no better than plain pixels: they mostly show the room mirrored in them, and phones lift shadows by an unknown amount. Here the reader is needed.
- Brightness is the weaker half (7 off on average, all tints together also 7).
- `confidence` is meant as the chance to be within 10. With a reader it said .88 and .85 were; without one .51 and .60, and there it sorts good from bad only roughly.
- In five more rooms, whose things have the builders' usual colours, those usual colours are right by construction (1 / 5); measuring gives 7 / 8, with a guess 4 / 5.

In the real room1 (13 photos, two visits) there is no truth, only colours tuned by eye against renders. With those hidden, large things are 9 away in the median: wardrobe 1, side table 2, desk 9, floor 13; all walls together 10, greyer than the tuned cream (single walls came out up to 19 off, some greenish, some pink, from the mix of window and lamp light; walls that differ by less than 18 therefore get one paint).
Small things on the desk (cans, tubes, pens) are often plainly wrong, 30 to 70 away: cameras and places are a centimetre or more off, so the pixels show the neighbour. Their confidence says so (mostly under .2).

Written into `room.json` and built in Blender, the things show the measured colour: 16 of 19 plain surfaces of the demo room are within 2 (rendered without light and compared; the other three are thin frames and a bed frame whose pixels include something else). The grain that wood-look boards and planks get is allowed for; white, grey or black boards get none.

Limits: a second wall colour close to the first (pale green next to white) is taken for a trick of the light and painted over, unless the reader names it. Patterns other than checks, books and screens are not measured. A thing standing where the fit is more than 30 cm unsure is left out.

## Limits

- **One room per folder.** Photos of a second room, or of the corridor through the door, confuse the walls.
- **Walls are at right angles** to each other. A slanted wall comes out as the nearest square one. Alcoves and L-shapes work.
- **Few or similar photos.** Below 8 the result is a sketch. (Tried: 4 of the 14 photos, all towards the desk, gave the three walls they show to 4 cm and the size to 0.7 %; the fourth side was closed 1.2 m too early, and the
  program said that no photo shows it.) Two groups of photos that share no view cannot be joined.
- **A wall that is not at right angles**, photographed alone, looks like a misplaced photo and gets the same warning.
- **Tall furniture in a corner.** What does not reach the ceiling and has the room going on over its top is furniture, not wall. A wardrobe up to the ceiling is taken for the wall.
- **Mirrors and windows** put points behind walls; the wall search copes with one of each, not with a mirrored wall.
- **Furniture against a wall** hides it: the wall's place then comes from what is visible above.
- **Nothing here is automatic seeing.** The furniture step needs a reader, a person or an assistant.
- The networks' weights (MASt3R, MoGe-2) may only be used non-commercially.
