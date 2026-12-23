# Light advice: `roomtwin/light/`

Answers two questions about a shot in a known room: **how good is the light on the person now**, and **what is the smallest change that makes it
good**. It starts with the lamps that are already there and only then talks about buying one. Everything is computed from `room.json`, in about
two seconds, with numpy alone, so it also runs inside Blender. Why these quantities and targets: [`research/lighting-math.md`](research/lighting-math.md).

## 1. What it says (invented demo room, evening, "Desk talk")

> The light scores 11 of 100 now. "Move a lamp you own" brings it to 99: that is enough. You do not need to buy a light.
>
> **Now: 11.** Most of the light comes from behind you, so your face is in shadow. Your face gets only 36 lux. The phone goes to ISO 890 and the
> picture gets grainy. The monitor is in the picture and pure white: 4.8% of it is burnt out.
>
> **1. Switches only: 61.** Switch the monitor off, or show something black. Turn the ring light on.
> *The price: one side of your face is 7.7 times darker than the other.*
>
> **1. Turn the whole set-up: 99.** Move your chair 30 cm to your right and turn it 20 degrees to your right. Take the phone along. *This changes
> what is behind you.*
>
> **2. Move a lamp you own: 99.** Put the ring light 0.9 m from your face, 30 degrees to your right (1 o'clock if you face 12). Middle of the ring
> 1.47 m above the floor, tilted down so that it points at your face. Full power.
> *Your face gets 1.8 times more light. The dark side of your face is now 4.1 times darker than the bright side, instead of 7.7.*

Every number in a sentence comes out of the computation.

## 2. The ladder

| step | what is tried |
|---|---|
| 1 what is there | every switch, screen black / as now / empty white page; turning or moving the chair with the phone left in place (whoever talks to the phone keeps facing it), or with the phone taken along |
| 2 lamps you own | every movable lamp: ring and panel on their stands (475 places around the face, 3 brightnesses), the desk lamp on desks, tables and shelves |
| 3 free tricks | a lamp turned to the wall or ceiling; a white sheet on the dark side of the face; the same sheet in front of the lamp; by day the curtain |
| 4 one purchase | one 60 cm soft light, described by its properties, not by a brand |

Rules:

- A step is shown only if it gains **3 points** over the step before. Within a step, the least effort within 3 points of the best wins (effort: switches flipped,
  metres moved, degrees turned). What was tried and left out is listed under `skipped` with the reason.
- **"Turn the whole set-up" changes the picture**, not only the light. It needs 9 points, is marked `changes_shot`, and the later steps are not measured
  against it: they improve the shot you asked for.
- A floor stand needs free floor (15 cm around the pole), may not stand in furniture, and neither lamp nor pole may be in the picture. Lamps that already
  stand in the picture are pointed out under `watch_out`, like reflections in a mirror, a black screen or the dark window, and glare in glasses.
- A step whose gain hangs on a lamp nobody measured, and fails in more than 4 of 10 cases, is not recommended.

## 3. Use

```python
from roomtwin import spec, light
J = spec.load("rooms/demo/room.json"); view = J["shots"][0]        # {pos, look_at | yaw/pitch, lens, aspect, subject, preset}

light.score_light(J, view, "Daylight")     # {"total": 60, "terms": {...0..1}, "why": [...], "fix": [...], "lux", "iso", "facts"}    5 ms after the first call
A = light.advise(J, view, "night")         # "day", "night" or None = what the preset in use implies; "day" needs a window
J2 = light.apply(J, A)                     # room.json with one light preset per step, ready for Blender and the viewer
light.luminance(J, views)                  # face_nits, back_nits, lux, iso, bg_ev, clip, light for many views: 3 ms each on one seat, 6 ms on changing seats
light.surfaces(J, "Daylight")              # {"desk": 41.0, "wall 0": 37.2, ...} cd/m2, to paint a fast preview
light.joint(J, shots, "night", k=6)        # best (shot, light) pairs by sqrt(frame score x light score); move=True also moves a lamp
```

`advise` returns `{"when", "verdict", "now", "ladder", "skipped"}`. A ladder entry: `step`, `title`, `score`, `gain`, `compared_with`, `lux`, `iso`, `terms`, `facts`,
`why[]`, `what_to_do[]`, `watch_out[]`, `sure`, `preset`, `new_lights[]`, and when somebody moves `view` (the new subject and camera) and `changes_shot`.

**Presets.** Each step is a complete `light_presets` entry: lamps with `on`, `lumens`, `cct`; for a moved lamp also `pos`, `yaw_deg`, `tilt_deg`, `size`; for a
screen `nits`; plus `wb` (white balance that makes the face neutral), `exposure` (Blender's View exposure for a phone that exposes for the face), `score`, `why`.
`new_lights` are lamps room.json does not have yet (the sheet, the purchase); `apply` adds them to `lights`, switched off and `"owned": false`.

**Fields it reads** besides the usual ones, all optional:

| field | meaning |
|---|---|
| light `tilt_deg` | how far below the horizon the lamp points: ring, panel, window 0, desk lamp 90 (straight down) unless given; negative = up |
| light `sigma_lumens` | one sigma of `lumens`. Missing: the true output lies within a factor 1.6 (tube, lamp, panel, screen), 2 (ring, fairy lights) or 4 (daylight) in 9 of 10 cases |
| light `cct_range` | `[2700, 6500]` for a lamp whose colour can be set |
| light `beam` | `"cos"` for a flat batten; a tube on a wall is even over the half space, as fitted on photos |
| screen `nits`, `white_nits` | brightness now, and of an empty white page (250) |
| `subject.skin` | reflectance of the skin, 0.25 by default; darker skin needs more light on the face than on the wall |

## 4. Measure a lamp with one photo

The biggest unknown is what a lamp really gives. Hang a white sheet of paper where you know the place, switch everything else off, take one photo:

```python
nits = light.nits_from_photo("ring.jpg", box=(1200, 900, 1800, 1500))      # the sheet in pixels; reads the exposure from the photo
light.lumens_from_sheet(J, "ring", {"pos": [.3, 1.4, 0], "yaw_deg": 0, "size": [.21, .3]}, nits)     # {"lumens": .., "sigma_lumens": .., "lux": ..}
```

Put both numbers into the light in room.json. The advice then stops saying "nobody measured it". Tested on synthetic input only, not yet on a real photo.

## 5. How far to trust it

@@VALIDATION@@

**Assumed, not measured**

- The score's curves and weights are a judgement from the literature, not tuned on anyone's ratings.
- Reflectances come from the material colours. A mirror counts as a bright matt surface when light bounces, and only its reflections in the picture are exact.
- The person does not shade the room. Seats are left out of the light (they are dark and move with the person).
- Daylight is an even glow from the window. No sun patches, no weather. A sheet or curtain passes a fixed share (sheet 40%, curtain 5%).
- A white sheet sends back 70% and is lit by the mean of 16 points; hung in front of a lamp it passes about 30% of the lamp's light.
- The face is a generic matt head without glasses, beard or make-up.
