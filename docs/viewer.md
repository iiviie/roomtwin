# The room in the browser

Walk through the modelled room and flick through the planned shots on the laptop or on the phone, without Blender. No account, no internet, nothing to install
beside this project: the page is plain files, and a small Python program on your own computer hands them out and answers score questions.

```bash
.venv/bin/python viewer/prepare.py rooms/demo      # once per room, and again after new shots or light set-ups
.venv/bin/python viewer/serve.py                   # then open http://localhost:8770
.venv/bin/python viewer/serve.py --phone           # also for a phone in the same Wi-Fi: prints the address to type
```

`--phone` lets everybody in the same network open the page while it runs. The page shows your home, so use it at home and stop it with Ctrl-C. Without
it only this computer can connect. Prepared rooms stay in `viewer/scenes/` and are never in git.

## What you can do

- **Shots.** The strip shows every planned shot with a small picture and its points for frame and light. Click, or use the arrow keys: the camera flies there with the right lens
  and shape. What the phone would record is bright, the rest is dimmed.
- **Set it up.** The list on the right is what to do in the room, in order. Tick the lines off while you do them; the ticks stay on that device.
- **Thirds** draws the lines that divide the picture in three. **The idea** draws what carries this picture (for example the frame inside the frame) and says it in one sentence.
- **Person** takes you out of the picture and puts you back. **Light before** shows the same picture in the light as it is in the room today, with its points.
- **Your own view.** Drag the picture to look around; W A S D walk, Q and E lower and raise the phone, on a phone there is a round pad. The points follow at once, with what would
  help. Lens 0.5x, 1x, 2x and the two shapes are the buttons below the picture. **Improve this frame** moves the phone a little until the frame scores better. **Keep it** adds the view
  to the list on this device.
- **Floor plan.** Drag the yellow phone or the blue person; the small dots turn them. The phone keeps you at the same spot of the picture while you drag it.
- **From outside** shows the room like a doll's house, with the phone, its tripod and what it sees.

Keys: arrows = next shot, T thirds, I idea, P person, B light before, O outside.

## How it is made

```
room.json, shots ─► prepare.py ─► Blender: bake.py ─► viewer/scenes/<room>/   ─► serve.py ─► index.html, app.js (page), gl.js (picture)
                    states.py says which light has to be baked                     compose, light, direct answer /api/score and /api/improve
```

**Light is baked, not simulated.** Real lamps with shadows and bounced light are too much for a phone, and the simple lamps a browser can do look nothing like the room. So Blender
computes how bright every spot of every surface gets, and the browser only multiplies that with the colour of the surface. Light adds up: the room with two lamps is the
sum of the room with each. Each lamp is therefore baked once, and a light set-up is a short list "this layer, this strong, this colour". A lamp that stands elsewhere in some
set-up costs one more layer; a shot for which furniture moves or goes away gets one of its own, because the shadows change.

Large plain surfaces have their light in one big picture (2048 x 2048), finely modelled things carry one value per corner. The steps of 8-bit pictures are hidden by storing
the logarithm (13 stops) with a little noise. Exposure, white balance and film look are Blender's own: the look is a table read out of Blender, the exposure is metered the way
`roomtwin/blend/rendering.py` does it, or is the number the shot brings along.

**Computed live:** the person, lit by up to eight small lamps with shadows (five on a phone) plus the room around them; the mirror; the shine on floors and furniture.

**The score** comes from the same Python functions that searched the shots (`compose.score_view`, `light.score_light`), so the page never praises what the search would reject. Writing them again in
JavaScript would be 1500 lines that must always agree. The frame is judged on a picture 120 rows high instead of 180, which changes the points by less than one. One question is
open at a time; the newest view is asked next.

**Files.** `viewer/scenes/<room>/`: `scene.json` (what is where, light set-ups, shots), `room.bin.gz` (geometry), `light/`, `tex/`, `film.bin`, `room.json` (what the server scores with).
`export_web.py` still makes a `room.glb` for other programs; the page does not use it, because the format has no place for light layers and exact lamps.
`viewer/vendor/three.module.js` is three.js r169 (MIT), unchanged; it is the only library.

## Measured

See the table at the end of this section for the numbers of the last run (Apple M1 Pro, Chrome).

MEASURED_TABLE

## What it does not show

- **The person's shadow on the room.** Only a soft dark spot under them. A person close to a wall in front of the ring light would throw a real one.
- **Shadows of things you move yourself.** When you drag the seated person, the chair comes along, but its old shadow stays. Planned shots are baked with everything in its place.
- **Light that a mirror throws back** is in the baked light, but shine on furniture is a blurred picture of the room from its middle: right in colour and strength, not in place.
- **Everything the model itself gets wrong**: see [room1.md](room1.md).

## Check it

```bash
pytest tests/viewer                                                              # light layers, server; no Blender, no browser
node viewer/test/click.mjs http://localhost:8770 demo work/viewer/click          # clicks through both sizes in a Chrome of its own, reads the console, saves pictures
```

The viewer for the old scans (points, mesh, splats) is gone from this folder. It loaded three.js and Spark from the internet, and the scan files it needs are no longer on disk. It is in git
before December 2026: `git show 0d7e307:viewer/main.js`.
