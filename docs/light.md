# Light advice: `roomtwin/light/`

Answers two questions about a shot in a known room: **how good is the light on the person now**, and **what is the smallest change that makes it
good**. It starts with the lamps that are already there and only then talks about buying one. Everything is computed from `room.json`, in about
one second, with numpy alone, so it also runs inside Blender. Why these quantities and targets: [`research/lighting-math.md`](research/lighting-math.md).

## 1. What it says (invented demo room, evening, "Desk talk")

> The light scores 8 of 100 now. Move the ring light and hang a white sheet next to you: 93, probably enough. It is not if the ring light gives less than
> about 640 lumens (I counted with 1000, which nobody measured). One photo of a white sheet in its light tells you. Or turn the whole set-up 20 degrees to
> your right: 89, but with another background. A soft light would bring 97.
>
> **Now: 8.** Most of the light comes from behind you, so your face is in shadow. Your face gets only 36 lux. The phone goes to ISO 890 and the
> picture gets grainy. What is behind you is 3 times brighter than your face, so eyes go there first.
>
> **1. Switches only: 52.** Turn the brightness of the monitor down to about a third (or show something dark). Turn the tube light off. Turn the ring light on.
> *The price: one side of your face is 16 times darker than the other.*
>
> **1. Turn the whole set-up: 89.** Move your chair 30 cm back and turn it 20 degrees to your right. Take the phone along. This changes what is behind you. Turn the monitor
> down and the tube light off. Turn the ring light on. *The laptop shows the ring light in the picture. Cover it, or turn it a little.*
>
> **2. Move a lamp you own: 87.** Put the ring light 0.9 m from your face, 40 degrees to your right (between 1 and 2 o'clock if you face 12). Middle of
> the ring 1.28 m above the floor, pointing at your face. Full power. (I assume its stand goes from 0.8 to 1.6 m.)
>
> **3. Free trick: white sheet beside you: 93.** The same, and hang a white bed sheet next to you, 1.6 m from your face, 60 degrees to your left, just
> outside the picture. *The dark side of your face is now 5.4 times darker than the bright side, instead of 6.6.*

Every number in a sentence comes out of the computation. The same set-ups rendered in Blender from the presets of an earlier version (nearly the same places; exposure and white balance from the preset):

![The demo room now, after switching, with the ring light moved and a sheet, and turned by 20 degrees](img/light-demo.jpg)

## 2. The ladder

| step | what is tried |
|---|---|
| 1 what is there | every switch, screens as now / a third as bright / black / an empty white page; by day each curtain on its own; turning the chair a little with the phone left in place; turning or moving the whole set-up, phone included |
| 2 lamps you own | every movable lamp: ring and panel on their stands (570 places around the face, 3 brightnesses); a desk lamp, a small ring light or a small panel on desks, tables and shelves; the whole set-up turned *and* a lamp moved |
| 3 free tricks | a lamp turned to the wall or ceiling; a white sheet on the dark side of the face; the same sheet in front of the lamp; by day the curtain together with a lamp |
| 4 one purchase | one 60 cm soft light, described by its properties, not by a brand |

Rules:

- A step is shown only if it gains **3 points** over the step before. Within a step, the least effort within 3 points of the best wins (effort: switches flipped,
  metres moved, degrees turned). A step that stays under 50 is left out when another reaches 85 or twice as much. What was tried and left out is listed under `skipped` with the reason.
- **"Turn the whole set-up" changes the picture**, not only the light. It needs 9 points, is marked `changes_shot`, and the later steps are not measured
  against it: they improve the shot you asked for. By day, when turning makes you face the window, the verdict names that first and the way to keep the background second.
- When the whole set-up turns, no lit lamp may stand in the new picture, and a stand that is switched off is put aside at the nearest free spot (or taken out of
  the room when there is none: `"hide": true` in the preset).
- A floor stand needs free floor (15 cm around the pole, and not between the person's feet), may not stand in furniture, and neither lamp nor pole may be in the
  picture. It goes from 0.8 to 1.6 m unless `height_range` says otherwise, and the advice says that this is an assumption. A lamp less than 60 cm high that is not
  on a floor stand belongs on furniture and stays at its own height.
- **Your own shadow.** A lamp beside the phone throws your shadow onto the wall next to you. It costs points (14 at most) when it has a clear edge in the picture and falls on something light. A lamp close to the phone hides the shadow behind
  you; a step away from the wall makes it soft. It is worked out from five balls that stand for the head and the body, so its outline is rough.
- Lamps that already stand in the picture are pointed out under `watch_out`, like reflections in a mirror, a black screen, a laptop lid (which leans back) or the
  dark window, and glare in glasses.
- **How sure.** Nobody measured the lamps, so every step is scored 300 times with outputs drawn from their likely range. `sure.good` is the share of draws that
  still reach 85. The verdict says "that is enough" only from 0.9 on; below that it says "probably enough", names the lamp that decides, and at which output it
  fails. A step that fails to improve anything in more than 4 of 10 draws is not recommended.

## 3. Pictures without a face

A desk tutorial from above, b-roll of a shelf, a view over the shoulder: there is no face to light. A face counts when it is in the picture, turned less than 70
degrees away from the phone, and not hidden. Otherwise the advice is about what the picture shows, and says so first: "Your face is not in this picture, so this is
about the light on the desk." The thing is the view's `hero` (an object id, or `"on:desk"` for what lies on the desk), else what fills the middle of the picture;
the desk wins when the person's hands are on it. Left and right are then those of the picture, and nobody is told to turn a chair.

The picture is drawn small (a grid of up to 22 by 22 rays from the lens). Every lamp is evaluated on these points: direct light with shadows, what the
walls send back, and the shine of the surface, with the same roughness as the Blender materials.

| term | weight | full marks | bad |
|---|---|---|---|
| level | .22 | 300 lux on the thing | 75 lux: .45 |
| even | .16 | bright parts get at most 2 times more than dark parts | 6 times: .45 |
| glare | .14 | no lamp mirrors in the thing | a white shine over 12% of it: .37 |
| clipping | .12 | nothing burnt out | 3% of the picture: .37 |
| background | .10 | the rest gets no more than 1.3 times the light | 4.6 times: .35 |
| colour | .10 | one colour of light | orange lamp and white tube mixed: about .2 to .6 |
| softness | .08 | large or bounced light | a small bare lamp: .3 |
| direction | .08 | light 30 to 100 degrees round from the phone: it shows the shape | from behind the thing: .25 |

These weights are a judgement, as for the face. The amounts of light behind them are compared with Cycles in part 6.

## 4. Use

```python
from roomtwin import spec, light
J = spec.load("rooms/demo/room.json"); view = J["shots"][0]        # {pos, look_at | yaw_deg/pitch_deg, lens, aspect, subject, hero, preset}

light.score_light(J, view, "Daylight")     # {"total": 60, "terms": {...0..1}, "why": [...], "fix": [...], "lux", "iso", "facts"}    5 ms after the first call
A = light.advise(J, view, "night")         # "day", "night" or None = what the preset in use implies; "day" needs a window
J2 = light.apply(J, A)                     # room.json with one light preset per step, named "1 Desk talk, night: Switches only"; nothing that was there changes
light.luminance(J, views)                  # face_nits, back_nits, lux, iso, bg_ev, clip, light, about for many views: 2 to 3 ms each for a face, 20 ms for a thing
light.surfaces(J, "Daylight")              # {"desk": 41.0, "wall 0": 37.2, ...} cd/m2, to paint a fast preview
light.joint(J, shots, "night", k=6)        # best (shot, light) pairs by sqrt(frame score x light score); move=True also moves a lamp. To plan shots from nothing use roomtwin.direct (direct.md)
```

`advise` returns `{"when", "shot", "about", "verdict", "now", "ladder", "skipped"}`; `about` is `"face"` or the id of the thing. A ladder entry: `step`, `title`, `score`, `gain`, `compared_with`, `lux`, `iso`, `terms`, `facts`,
`why[]`, `what_to_do[]`, `in_short`, `watch_out[]`, `sure {good, score_range, fails_if, note, ...}`, `preset`, `new_lights[]`, and when somebody moves `view` (the new subject and camera) and `changes_shot`.

**Presets.** Each step is a complete `light_presets` entry: lamps with `on`, `lumens`, `cct`; for a moved lamp also `pos`, `yaw_deg`, `tilt_deg`, `size`; `pos` or `hide` for one that is off and
has to leave the picture; for a screen `nits`; for a window `covered`; plus `wb` (white balance that makes the face neutral), `exposure` (Blender's View exposure for a phone that exposes for the
face), `score`, `why`. A lamp the room does not have (the sheet, the purchase, daylight for a window without a lamp) is in the preset's own `add` list: it exists only while that preset is on.
`spec.with_preset(J, name)` returns the room as the preset leaves it. That function is the meaning of a preset; the score uses it, and whatever shows a preset should use it too.
To check a Blender build against it: `Blender -b --factory-startup --python-exit-code 3 --python tests/light/check_presets.py -- room.json [folder that holds roomtwin/]`.
`apply` never touches the lamps, presets and shots that were there. Advice for the same shot and time of day replaces the older one. A step that turns the person is also added as a shot.

**Fields it reads** besides the usual ones, all optional:

| field | meaning |
|---|---|
| light `tilt_deg` | how far below the horizon the lamp points: ring, panel, window 0, desk lamp 90 (straight down) unless given; negative = up |
| light `sigma_lumens` | one sigma of `lumens`. Missing: the true output lies within a factor 1.6 (tube, lamp, panel, screen), 2 (ring, fairy lights) or 4 (daylight) in 9 of 10 cases |
| light `height_range` | `[0.7, 2.0]`: how low and high the middle of the lamp can go on its stand; `[0.8, 1.6]` is assumed |
| light `cct_range` | `[2700, 6500]` for a lamp whose colour can be set |
| light `beam` | `"cos"` for a flat batten; a tube on a wall is even over the half space, as fitted on photos |
| window without a lamp | `openings[]` of kind `window` count as daylight, 4000 lumens per square metre |
| screen `nits`, `white_nits` | brightness now, and of an empty white page (250) |
| `subject.skin` | reflectance of the skin, 0.25 by default; darker skin needs more light on the face than on the wall |

## 5. Measure a lamp with one photo

The biggest unknown is what a lamp really gives. Hang a white sheet of paper where you know the place, switch everything else off, take one photo:

```python
nits = light.nits_from_photo("ring.jpg", box=(1200, 900, 1800, 1500))      # the sheet in pixels; reads the exposure from the photo
light.lumens_from_sheet(J, "ring", {"pos": [.3, 1.4, 0], "yaw_deg": 0, "size": [.21, .3]}, nits)     # {"lumens": .., "sigma_lumens": .., "lux": ..}
```

Put both numbers into the light in room.json. The advice then stops saying "nobody measured it". Tested on synthetic input only, not yet on a real photo.

## 6. How far to trust it

**Measured** (Apple M1 Pro; tests in `tests/light/`, comparison in `methods/research_lighting/compare_cycles.py`)

| check | result |
|---|---|
| against Blender Cycles, demo room, tube, desk lamp, ring, window, monitor and soft light at two seats | 114 head regions above 3 lux: median error 0.04 stop, 9 of 10 within 0.10, worst 0.76 (the eye on the dark side under the ring light, 23 lux here, 14 in Cycles), mean +0.03 |
| the same six lamps on what three pictures without a face show (desk from above, bookshelf, desk over the shoulder) | the light on the thing agrees within 11% for every lamp (window worst: 225 lux here, 202 in Cycles). 1862 single points above 3 lux: median 0.04 to 0.05 stop, 9 of 10 within 0.27 / 0.20 / 0.37. The worst points lie in the shadow edge of a monitor, a shelf or the laptop |
| the same for the room of the research | 41 regions: median 0.04, 9 of 10 within 0.18, worst 0.42 (desk lamp) |
| lamps add up | seven lamps rendered one by one and summed equal the picture with all of them on (largest difference 0.0003) |
| the port changed nothing | wall readings, tube fit and face values equal the research code to the printed digit; the whole room turned by 1.85 or 37 degrees gives the same advice |
| known-bad light loses | only light behind: under 30. Window behind: under 25, facing it: over 80. Only a ceiling light: at least 25 points below the good set-up. Two lamps of different colours: loses to the same lamps in one colour |
| more light never counts as less | a brighter, closer or larger soft light never lowers the "enough light" term |
| the presets keep their promise | 120 random seats, views and hours: scoring each preset again gives the promised score within 1.5, every time |
| the presets show what was scored | `tests/light/check_presets.py` clicks through all presets in Blender and compares every lamp and screen with `spec.with_preset`. It needs the blend part to follow that function |
| what the advice buys there | 114 of these views show a face and have the phone in free space: median score before 52, after the advice for the same shot 97 (9 of 10 at 92 or more, lowest 80), with turning the whole set-up 99 (9 of 10 at 95 or more) |
| speed | prepare a room 0.4 s (1.2 s with 109 objects); score 2 to 5 ms; `luminance` 2 to 3 ms per view of a face, 18 ms for a thing; `advise` 0.6 s typically, 2.8 s worst in the demo room, up to 4.3 s in the room with 109 objects; `joint` for 50 shots 0.3 s, 1.3 s with `move=True` |

These compare the model with another computation and with itself. **No picture of a real person has been judged with it.** The advice for the demo room was
rendered in Blender (25 pictures of the three shots, 12 of four views without a face) and looked at. The order agrees with the eye within one evening or one day:
light from behind, then one hard side, then even light; on the desk from above a glaring hot spot, then even light. The glare on the laptop is warned about in exactly the
pictures that show it. Four weak spots:

- "Evening, as it is now: 11" looks better in the render than the number says. The render exposes for the face, shows no grain, and its film curve softens burnt-out screens. A phone does neither.
- The bookshelf (41, then 95) and the mug (13, then 100) look nearly as good before as after. The gain is grain: ISO 990 becomes 93, ISO 974 becomes 72. A render shows none, and nobody rated such pictures.
- By day 60, 89 and 100 look closer than the numbers say.
- In wide shots a lamp can hardly stay out of the picture, so without turning they stop at 54 or 55.

**Assumed, not measured**

- The score's curves and weights are a judgement from the literature, not tuned on anyone's ratings.
- Reflectances come from the material colours. A mirror counts as a bright matt surface when light bounces, and only its reflections in the picture are exact.
- What a stand can do (0.8 to 1.6 m), when room.json does not say.
- The person does not shade the room. Seats are left out of the light (they are dark and move with the person).
- Daylight is an even glow from the window. No sun patches, no weather. A sheet or curtain passes a fixed share (sheet 40%, curtain 5%).
- A white sheet sends back 70% and is lit by the mean of 16 points; hung in front of a lamp it passes about 30% of the lamp's light.
- The face is a generic matt head without glasses, beard or make-up.
- What makes light on a thing good (part 3): the weights are a judgement, and no tutorial or b-roll picture was rated against them.
