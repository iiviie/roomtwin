# The room in the browser

Walk through the modelled room and flick through the planned shots on the laptop or on the phone, without Blender. No account, no internet, nothing to install
beside this project: the page is plain files, and a small Python program on your own computer hands them out and answers score questions.

```bash
roomtwin view rooms/demo                           # gets the room ready when needed and opens it in the browser
roomtwin view rooms/demo --phone                   # also for a phone in the same Wi-Fi: prints the address to type
.venv/bin/python viewer/prepare.py rooms/demo      # the two steps by hand: getting ready (once per room, and again after new shots or light set-ups) ...
.venv/bin/python viewer/serve.py                   # ... and the server, then open http://localhost:8770
```

`--phone` lets everybody in the same network open the page while it runs. The page shows your home, so use it at home and stop it with Ctrl-C. Without
it only this computer can connect. Prepared rooms stay in `viewer/scenes/` and are never in git.

![A planned shot on the laptop](images/viewer/laptop.jpg)

![The same page on a phone: a planned shot, its idea, your own view with live points](images/viewer/phone.jpg)

## What you can do

- **Shots.** The strip shows every planned shot with a small picture and its points for frame and light. Click, or use the arrow keys: the camera flies there with the right lens
  and shape. What the phone would record is bright, the rest is dimmed.
- **Set it up.** The list on the right is what to do in the room, in order. Tick the lines off while you do them; the ticks stay on that device.
- **Thirds** draws the lines that divide the picture in three. **The idea** draws what carries this picture (for example the frame inside the frame) and says it in one sentence.
- **Person** takes you out of the picture and puts you back. **Before** shows the same picture in the room as it is today:
  nothing cleared away, the lamps as they are, with the points of that. Only the chair is already where you sit.
- **Your own view.** Drag the picture to look around; W A S D walk, Q and E lower and raise the phone, on a phone there is a round pad. The points follow at once, with what would
  help. Lens 0.5x, 1x, 2x and the two shapes are the buttons below the picture. **Improve this frame** turns or moves the phone and you by a step at most until the picture is better, and says what it did. It leaves lamps and furniture alone, because this page
  shows only light that was worked out before; the panel in Blender changes those too. **Keep it** adds the view
  to the list on this device.
- **Floor plan.** Drag the yellow phone or the blue person; the small dots turn them. The phone keeps you at the same spot of the picture while you drag it.
- **From outside** shows the room like a doll's house, with the phone, its tripod and what it sees.

Keys: arrows = next shot, T thirds, I idea, P person, B before, O outside.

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
the logarithm (13 stops, a stop is a doubling of the light) with a fine regular pattern that the page averages away again. `patches.py` repairs edges that are thinner than a point of that picture. Exposure, white balance and film look are Blender's own: the look is a table read out of Blender, the exposure is metered the way
`roomtwin/blend/rendering.py` does it, or is the number the shot brings along.

**Computed live:** the person, lit by up to eight small lamps with shadows (five on a phone) plus the room around them; the mirror; the shine on floors and furniture.

**The score** comes from the same Python functions that searched the shots (`compose.score_view`, `light.score_light`), so the page never praises what the search would reject. Writing them again in
JavaScript would mean a second copy of about 3700 lines that must always agree. While something moves, the frame is judged on a small picture (90 rows instead of 180):
in 84 views usually within one point of the exact number, in the worst one 7 points off. A quarter of a second after everything rests, the page asks again at full size, so the number that stays is exactly the planner's.
When your head is out of the frame, the light score also waits for that moment. One question is open at a time; the newest view is asked next.

**Files.** `viewer/scenes/<room>/`: `scene.json` (what is where, light set-ups, shots), `room.bin.gz` (geometry), `light/`, `tex/`, `film.bin`, `room.json` (what the server scores with).
`export_web.py` still makes a `room.glb` for other programs; the page does not use it, because the format has no place for light layers and exact lamps.
`viewer/vendor/three.module.js` is three.js r169 (MIT), unchanged; it is the only library.

## Measured

Apple M1 Pro, Chrome without a window, other jobs running beside it. A real phone has not been measured.

| | demo room | room1 (159 things) |
|---|---|---|
| size on disk | 12.2 MB | 21.0 MB |
| of that light / geometry / textures | 9.3 / 2.5 / 0.2 MB | 12.6 / 7.6 / 0.5 MB |
| triangles in the scene file | 288 000 | 774 000 |
| page ready, from the same computer | 0.4 s | 0.5 s |
| one picture, 1440 x 900 at double resolution | 6 ms | 9 ms |
| the same with the person lit anew | 9 ms | 13 ms |
| live score while the phone moves, asked and shown (middle / worst) | 33 to 40 / 63 ms | 27 to 58 / 122 ms |
| the same while the seated person moves with the chair | 29 to 38 / 73 ms | 28 to 38 / 93 ms |
| first score after the room is rearranged | 0.6 s | 2 s |
| baking one lamp | 15 s | 35 s |
| packing again without baking | 17 s | 22 s |

Against Blender (Cycles) on the three demo shots: at the same exposure the page shows the room about 0.1 stop brighter, and the exposure it measures by itself is within 0.15 stop of
Blender's. A plan of the director for room1 (6 shots, each with its own light set-up and the chair moved, three with things cleared away) took 11 layers
and 32 MB; every further shot of that kind adds about 0.8 MB and 45 s of baking. Three of its shots and two other views of room1 were compared with Blender's pictures by eye only: same shadows, colours and brightness; what differs is in the next section.

## What it does not show

- **The person's shadow on the room.** Only a soft dark spot under them. A person close to a wall in front of the ring light would throw a real one.
- **Shadows of things you move yourself.** When you drag the seated person, or look at "Before", the chair comes along, but its old shadow stays. Planned shots are baked with everything in its place.
- **A ring light that is off.** It is put away, as the shot planner assumes. Blender shows it standing there.
- **The fine sheen of the patchwork on the wardrobe.** Its pieces are tilted by a hair in Blender; here they are flat.
- **Light that a mirror throws onto a wall.** It is left out, because it bakes as noise. What the mirror itself shows is right.
- **Exact reflections on furniture.** The shine is a blurred picture of the room seen from its middle: right in colour and strength, not in place.
- **Blur in the background.** Everything is sharp.
- **Everything the model itself gets wrong**: see [room1.md](room1.md).

## Check it

```bash
pytest tests/viewer                                                              # light layers, server; no Blender, no browser
node viewer/test/click.mjs http://localhost:8770 demo work/viewer/click          # clicks through both sizes in a Chrome of its own, reads the console, saves pictures
```

`--phone` itself was only tested through its address rules, not with a phone in the same network.

The viewer for the old scans (points, mesh, splats) is gone from this folder. It loaded three.js and Spark from the internet, and the scan files it needs are no longer on disk. It is still
in git: `git show 0d7e307:viewer/main.js`.
