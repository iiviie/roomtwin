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

`--auto` lets the `claude` command do the reading. It is off by default because it sends the sheets, photos of a private home, to Anthropic. The same happens when you ask a Claude Code session to do the reading: the pictures it opens go to Anthropic. Only reading the sheets yourself keeps them on your computer.

## Colours

`roomtwin objects` ends by measuring the own colour of every wall, the floor, the ceiling, closed doors and all furniture (`roomtwin/fit/colours.py`, 6 to 10 s for 14 photos). "Own colour" is what `room.json` needs: the paint, not the pixel. A white
wall in lamp light is orange in the photo and still white.

How: (1) The boxes of the fitted room say which pixels show which part of which thing. A pixel counts only if the depth map agrees, everything around it shows the same thing, and it is neither burnt out nor black. (2) The light model of `roomtwin/light` says
how windows, lamps and pale walls would light every place. (3) A pixel = own colour x light x what the phone did with this photo (one gain and one white balance per photo), plus what the surface mirrors. All photos are solved together, each visit with its own lamps.
(4) A typical phone contrast curve is taken back first, and at the end the tints are made a tenth paler and dark things a little darker, because pictures exaggerate both. EXIF exposure is not used: the gain is solved, so missing EXIF does no harm.
(5) The result is averaged with what the reader said, each counted by how far off it usually is: a thing a reader calls white is nearly always white, but his reds and blacks are only roughly right, and so are the photos'. What only one photo shows counts less: if it shows the neighbour by mistake, no other photo objects.

**One thing no photo can tell**: a white room in dim light and a grey room in bright light give the same picture. So it is *assumed* that the ceiling is white, and that walls are bright unless they are colourful.

**What the reader says matters.** Best first:
| in `answers.json` (or `room.json`) | what happens |
|---|---|
| `"mat": {"color": "#c9a77a", "sure": true}` | stays exactly so |
| `"mat": {"color": "#c9a77a"}`, a guess by eye of the thing's *own* colour | averaged with the measurement as in (5) |
| only `"look": "oak top, black metal legs"` | colour words count as a rough guess |
| nothing | the photos alone; leaves are taken for green |

For walls and floor write the same into `room.json`: `"wall_mat"`, `"wall_mats": {"2": ..}`, `"floor_mat"`, `"ceiling_mat"`. The result carries `"source": "photo"`, a `"confidence"` and, if there was one, the guess as `"reader"`; a second run starts from that guess
again and gives the same answer. If you correct a measured colour by hand, add `"sure": true`, else the next run overwrites it. A new guess in `answers.json` replaces the old one; a guess or a `look` you only delete there lives on in `room.json` (`reader`, `desc`), so delete it there too. The command names the things it is least sure of. A colour it cannot read (`"#a8"`) is ignored, a photo that is gone is skipped.

Bed covers and mattresses in two clear colours come out as stripes or as a check, with the width of the stripes as measured (in the test rooms 10.8 to 11.2 cm instead of 11, 5.6 instead of 5.5) and their direction. Other cloth and seats with two colours get the other one as `second` and its `share` (a note, the builders do not draw it); a seat in clearly another colour than the chair becomes `seat_mat`. Pictures get three colours for the abstract print.

**Measured** as distance in CIELAB (about 2 = barely visible side by side, 10 = clearly another shade, 50 = another colour), between what stands in `room.json` at the end and the true colour. Ten sets of photos of seven invented rooms, painted by dice, 204 surfaces; the last two rooms, in five lightings (day, evening, one lamp at night), were made to break the first version: black and glossy furniture, a mirror, a striped bed, two other invented phones.
Median / mean:
| | surfaces | program's usual colours | average of the pixels | photos alone | + colour words | reader's guess alone | reader + photos |
|---|---|---|---|---|---|---|---|
| everything | 204 | 27 / 31 | 19 / 20 | 8 / 10 | 7 / 9 | 7 / 9 | **6 / 7** |
| walls | 42 | 13 / 25 | 19 / 20 | 9 / 10 | 9 / 10 | 6 / 7 | 5 / 6 |
| ceilings | 10 | 4 / 4 | 28 / 28 | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 |
| floors | 10 | 25 / 23 | 10 / 12 | 6 / 8 | 7 / 7 | 7 / 10 | 5 / 7 |
| doors | 10 | 46 / 40 | 16 / 19 | 14 / 15 | 15 / 17 | 13 / 13 | 12 / 10 |
| wardrobes, cabinets, shelves | 24 | 36 / 38 | 16 / 19 | 8 / 9 | 7 / 8 | 4 / 5 | 3 / 4 |
| desks, tables | 24 | 41 / 43 | 19 / 22 | 8 / 10 | 7 / 8 | 7 / 9 | 6 / 7 |
| beds: cloth | 12 | 14 / 17 | 21 / 22 | 8 / 9 | 7 / 8 | 9 / 12 | 6 / 7 |
| chairs, stools, sofas | 20 | 25 / 33 | 16 / 21 | 13 / 13 | 10 / 13 | 14 / 16 | 10 / 11 |
| glossy *and* dark (all kinds) | 30 | 30 / 33 | 14 / 16 | 8 / 9 | 8 / 7 | 6 / 7 | 5 / 6 |
| white (all kinds) | 68 | 10 / 25 | 21 / 23 | 6 / 6 | 5 / 5 | 4 / 4 | 4 / 4 |
| vivid (all kinds) | 59 | 48 / 47 | 16 / 19 | 14 / 14 | 13 / 14 | 12 / 13 | 10 / 10 |

How to read this honestly:
- The gain is large where nobody named a colour (31 to 10), and small on top of a careful guess by eye (9 to 7; things more than 10 off fall from 31 to 21 %). So let the reader name colours. The two readers were Claude sessions that wrote their guesses down before the true colours were opened.
- **Truly blind is only the last room** (48 surfaces, two lightings), scored once with the finished method: photos alone 7.2 / 9.4, reader 6.6 / 7.8, reader + photos 6.0 / 7.2. So on top of a good reader expect half a step, not two. The first version of the method had 9.9 / 12.0 and 7.2 / 8.2 there, worse than its reader.
  (Changed after that, so no longer blind: tints .9 instead of .85 times as strong, single photos count less, lamps of unknown style. With those the room has 6.9 / 9.2, 6.6 / 7.8 and 6.6 / 7.1.)
- Does it spoil anything? Compared with the reader's guess, 3 of 204 surfaces got worse by more than 5, none by more than 10: a deep blue wall the reader had exactly right became duller (2 to 9, in both lightings), and a desk. Without a reader, 3 are more than 10 worse than plain pixels: the same wall, an orange door, a stool; all three with a confidence of .15 or less.
- `confidence` is meant as the chance to be within 10, and is on the careful side: with a reader it said .56 and .79 were, without one .31 and .61. Things over .6 were right 9 times out of 10; without a reader, things under .15 1 time out of 4.
- **The whole way**, `roomtwin new` and `roomtwin objects` on photos of an invented room, with cameras, depth, walls and furniture as the program found them (25 surfaces): photos alone 8.5 / 12.6, with colour words 6.8 / 9.7, with a guess for only the main colour of each piece of furniture 8.2 / 9.4, with every colour guessed 5.7 / 8.1 (the guesses alone 5.9 / 9.3); plain pixels 23 / 25. The worst without a word: a blue basket next to a black cabinet came out black (47 off).
- **Wrong cameras.** Up to 1.5 cm and 0.5° (the program is at .4 cm and .1°) nothing changes; one photo in a quite wrong place, or a wardrobe 25 cm too wide, does not matter either. At 4 cm and 1.2° a tenth of the pixels shows the neighbour: photos alone 13 to 14 in the mean, with a reader 9. At 8 cm and 2.5° photos alone are useless for single things (mean 18, up to 75), with a reader 9 to 10, on average no better than the reader (10).
  A lens guessed 7 % wrong, as can happen without EXIF, does the same harm (photos alone 19 to 20, with a reader 8 to 9), depth maps that are missing or 4 % off a little less (12 to 14, 8 to 10). Lamps, a mirror or half of the furniture missing in the list cost up to 4, once 8.
  Single things can then get clearly worse than the reader had them: 7 of 402 by more than 10, always a small thing (a plant, a basket) whose pixels showed the wall or cabinet behind it. 64 got better by more than 5.
- **One photo** is enough where it shows the ceiling or a white wall (photos alone 8 to 17), not where a red wall fills it (29 in the brighter evening photos): then the reader is needed (9 to 13 with him).
- In a very yellow evening photo (white walls the colour of sand) photos alone get 10 / 13 instead of 43 / 41 for plain pixels.

In the real room1 (13 photos, two visits) there is no truth, only colours tuned by eye against renders. With those hidden, large things are 10.5 away in the median: wardrobe 3, side table 4, desk 6, floor 15; walls 9 to 15, greyer than the tuned cream (some greenish, some pink, from the mix of window and lamp light; walls that differ by less than 18 therefore get one paint). The changes made after the first version neither helped nor hurt here.
Small things on the desk (cans, tubes, pens) are often plainly wrong, 30 to 70 away: cameras and places are a centimetre or more off, so the pixels show the neighbour. Their confidence says so (mostly under .2). With the tuned colours given as a guess they move by 2 in the median, but seven of 59 by more than 10, the small vivid ones: say `"sure": true` for a can of a known brand.

Written into `room.json` and built in Blender, the things show the measured colour: 16 of 19 plain surfaces of the demo room are within 2 (rendered without light and compared; the other three are thin frames and a bed frame whose pixels include something else). The grain that wood-look boards and planks get is allowed for; white, grey or black boards get none.

Limits: shine is not measured: a glossy black wardrobe becomes a satin black one unless `mat` says `"rough": .15`. The three colours of a picture are right, but which of them is the background is not known. A second wall colour close to the first (pale green next to white) is taken for a trick of the light and painted over, unless the reader names it. Patterns other than stripes and checks, books and screens are not measured. A thing standing where the fit is more than 30 cm unsure is left out. All phones here are invented (seven curves, two with local contrast like a phone's); how a real phone develops its pictures is known only from room1.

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
