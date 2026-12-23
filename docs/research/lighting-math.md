# Lighting math: judging and choosing light for a person in a known room

Answers "what sort of lighting would fit best, the existing lighting, or something else?" with numbers that are
computed in milliseconds. The working code grew into the package `roomtwin/light/`, which reads any `room.json`; how to use it and what
it says is in [`docs/light.md`](../light.md). This page is the reasoning and the evidence behind it. The checks stay in `methods/research_lighting/`:

| file | what |
|---|---|
| `roomtwin/light/head.py` | head model reduced to an 11-region × 2562-direction table (`head_table.npz`, 49 kB) |
| `roomtwin/light/engine.py` | lights, room, one-light-at-a-time features |
| `roomtwin/light/score.py` | light score, glare / mirror / catchlight tests |
| `methods/research_lighting/room1.py`, `example.py` | this room as boxes; the worked example below |
| `methods/research_lighting/check.py`, `cycles_check.py`, `compare_cycles.py` | checks, including the comparison with Blender Cycles |

## 1. Decision

**Build:** an analytic light evaluator plus a score, not a renderer in the loop.

- Light adds up. The picture with lamps A and B on is picture A plus picture B, and dimming or tinting a lamp multiplies
  its picture. So evaluate **each light once at full power**, keep about 200 numbers per light, and try every
  combination of switches, dimmers and colours by multiplying matrices. This is the light-stage idea (Debevec 2000) and
  the inverse-lighting idea (Schoeneman 1993: per-light functions, non-negative weights).
- Moving a light means one new evaluation (about 1 ms for the face, 6 ms with walls). It is not a new render.
- Use Blender only for the final preview of the 3 to 5 winners. The two agree: **median difference 0.04 stop, 90 % within
  0.18 stop** over 11 head regions and 4 lights (section 8).

**Rejected**

| option | why not |
|---|---|
| Render every candidate in Cycles | about 6 s per light per seat for baked irradiance here, against about 6 ms |
| Generic image-quality optimiser (Shacked & Lischinski 2001) | its terms (edges, mean, variance, histogram) reward showing object shape; nothing in it knows about eyes, faces or phone noise |
| Learned portrait-lighting score (Jin et al. 2010/2014) | closest match in the literature, but it scores photographs, cannot say what to move, and no usable model was found |
| Spherical-harmonics irradiance only (9 numbers, about 1 % average error, Ramamoorthi & Hanrahan 2001) | that figure is for unshadowed convex shapes; it loses the nose shadow and dark eye sockets, which is what we need to judge |

## 2. Evaluating one light

Units: metres, lumens Φ, candela I, lux E, cd/m² L.

**Any emitter = a few sample points with a beam shape.** A sample s of intensity I_s lights a point with normal n:
`E = Σ_s I_s(ω) · max(0, n·l) / d² · V`, where V = 0 if a furniture box blocks the segment (slab test), else 1.

| emitter | samples | intensity per light (divide by the number of samples) |
|---|---|---|
| tube on a wall | 12 on a line | even over the half space: `Φ/2π` (what the photo fit found); a flat LED batten: `Φ/π·cosθ` |
| free round tube | 12 on a line | `Φ/π²·sinθ` (θ from the tube axis) |
| ring light | 16 on a circle | `Φ/π·cosθ` |
| lamp head, softbox, monitor, window | 8 to 36 on a disk or rectangle | `Φ/π·cosθ`; for a surface of luminance L and area A, `Φ = π·L·A` |
| spot or beam | 1 to 8 | `Φ(k+1)/2π · cosᵏθ` |

If a spec sheet gives "x lux at 1 m" on axis, then I₀ = x candela, and Φ = π·x for a cosine emitter.

**Closed form for a flat rectangle or polygon** (Lambert), used as a check on the sampling: with unit vectors vᵢ from the point to the
corners, `E = L/2 · |Σᵢ angle(vᵢ,vᵢ₊₁) · n·(vᵢ×vᵢ₊₁)/|vᵢ×vᵢ₊₁||`. Monitor at the seat: 38.62 lx closed form, 38.66 lx with 36 samples.

**The face as a table.** The head proxy is an ellipsoid 15 × 23 × 19.6 cm with nose, brow, sockets, cheeks and chin.
For region r and direction d, `T[r,d] = mean over the region of max(0, n·d) · (1 if the head itself does not block d)`.
Building it takes 7.5 s once. After that:
`E_r = Σ_s I_s/|p_s − c_r|² · T[r, dir(p_s − c_r)]`, with c_r the region centre (this keeps close lights right).
Regions: forehead, both cheeks, both eyes, nose, mouth/chin, crown, hair left/right/back.

What the table already shows (share of a light's lux that each region gets):

| light from | forehead | near cheek | far cheek | near eye | far eye |
|---|---|---|---|---|---|
| straight ahead | .80 | .65 | .65 | .75 | .75 |
| 30° up, 40° to the side | .75 | .68 | **.07** | .76 | .24 |
| 45° up, centred | .85 | .26 | .26 | .51 | .51 |
| 60° up, centred | .76 | .14 | .14 | .24 | .24 |
| 80° up (ceiling light) | .55 | .05 | .05 | **.00** | **.00** |

The last row is the "raccoon eyes" problem: a ceiling light puts nothing into the eye sockets.

**Bounced light.** Cut room and boxes into 25 cm patches (1,263 here). Form factors `F_ij = cosᵢcosⱼA_j/(πd² + A_j)·V`, rows scaled
to sum to 1. Solve once: `G = (I − ρF)⁻¹` (0.6 to 1.3 s). Per light: patch radiosity `B = G·(ρ·E₀)`, after rescaling E₀ so that the lamp's
whole flux lands somewhere (coarse patches near a lamp were 3 to 8 % off). B/π is the brightness of each wall patch, which is
also the background in the picture. The head receives it through one precomputed matrix per seat (7 ms).
Quick hand check, with total surface A and mean reflectance ρ: `E_bounce ≈ Φ·ρ/(A(1−ρ))`; here 1390·.58/(77·.42) ≈ 25 lx.

**Features kept per light** (all linear in the dimmer): 11 region lux, irradiance vector (3), scalar illuminance (1), brightness of
the visible background patches, brightness and frame share of the lamp itself, plus its mired value and apparent size.

## 3. The quantities and their targets

Evidence: **M** measured in a study, **S** standard or report, **T** trade practice (tutorials, consistent but not
measured), **D** derived here.

| quantity | formula | target | evidence |
|---|---|---|---|
| light on the face | mean of the 7 front regions / 0.737 (what a lux meter at the face reads) | 300 lx good, 150 fine, under 75 weak | D, below |
| phone ISO | `ISO = 250·N²/(t·E)`; at f/1.6, 1/50 s: `32000/E` | under about 200 | S (incident-meter equation, C = 250) |
| direction | angles of the irradiance vector in the head frame | 15–50° to one side, 12–45° up | M + T |
| key side : shadow side | brighter cheek / darker cheek, i.e. (key+fill):fill | 1.6–4 (0.7–2 stops); up to 8 for drama | T |
| eye sockets | mean eye / forehead; darker eye / forehead | ≥ .6 and ≥ .3 | D (a 30°-high frontal light gives .71) |
| softness | apparent size `δ = 2·atan(D/2d)`; shadow-edge width `w = D·h/d` (nose h ≈ 22 mm) | δ ≥ 15–25° | D (geometry) |
| background | `log2(L_wall/L_face)`, L_face = ρ_skin·E/π | −2 to 0 stops | T ("1 to 2 stops darker") + S |
| blown-out area | share of frame above 1.6× a white card at the face | under 1–2 % | D |
| hair vs background | `|log2(L_hair/L_wall)|` | over 0.5–1.5 stops, else add a rim light | D |
| colour mix | `M = 10⁶/K` mired, averaged per region by share of light; max − min over the face | under 20; 60 is obvious | T + D |

Why these numbers:

- **Direction.** Two small studies agree with the tradition. Roelofs et al. 2022: a box light at 45° above scored highest for
  attractiveness and one at 90° overhead lowest (10 subjects, p < .001). Hernandez et al. 2021: 0–30° made no difference and 60°
  lowered attractiveness (51 faces, 27 raters). Both used still photos.
- **Named patterns**, by direction: butterfly 0° to the side and high; loop about 25–50°; Rembrandt past 45°, when the nose shadow joins
  the cheek shadow (in the table: far cheek below about .1, far eye still above about .2); split 90°. Sources disagree on exact
  angles, so classify by the table values, not by the angle.
- **Ratio.** The ASC definition is (key+fill):fill, so equal cheeks are 1:1. Interview advice is 2:1 or 3:1; 4:1 for drama; 8:1 for noir.
- **White walls are the trap in this room.** Off-white paint reflects about 75 % and lighter skin about 25 % (Rep. ITU-R BT.2408 quotes 25 % for
  Caucasian skin; darker skin is lower, so `RHO_SKIN` is a setting). Lit equally, the wall is **3× (1.6 stops) brighter than the face**. To get the
  wall below the face, light must fall on the face and not on the wall:
  `background change = 2·log2(d_light-to-wall / d_light-to-face)` stops. Sit away from the wall and bring the light close.
- **Lux.** At 300 lx the phone runs near ISO 107; at 45 lx near ISO 711. This room's own photos used ISO 400–640 on roughly 45 lx walls, which
  fits. A photon estimate (11,000 photons/µm² per lux·s, 60 % efficiency, one third per colour, about 8 mm wide sensor; the last three are
  assumptions) gives signal-to-noise per 1080p pixel of about 20 at 45 lx, 37 at 150 lx, 53 at 300 lx; per 4K pixel, half of that.
  ISO 12232 calls 40 excellent and 10 acceptable.
- **Colour.** Cinematographer J. Holben: within 500 K is acceptable for most work (about 15 mired near 5600 K). Tube 5500 K (182) against lamp 2700 K (370)
  is **188 mired**, more than a full CTO gel (+159). Mired says nothing about green tint; that needs a test shot.

## 4. The score

`Score = 100 · Π sᵢ^(2wᵢ/Σw)`, each sᵢ in 0..1 from a piecewise-linear curve (`score.py`). It is a weighted geometric mean, squared to spread the scale. A
product is used so one bad fault cannot be averaged away.

| term | weight | curve (value → score) |
|---|---|---|
| level | .17 | 25 lx .05; 75 .45; 150 .75; 300 1 (on a log scale) |
| direction | .17 | side 0° .85, 25–50° 1, 65° .7, 90° .35, 120° .05; times height −12° .5, −2° .93, 8–45° 1, 60° .55, 75° .15 |
| eyes | .15 | mean eye/forehead .15→.05, .35→.5, .6→1; times darker eye .05→.4, .3→1 |
| ratio | .13 | stops: −.2→.6, .7–2→1, 3→.5, 4.5→.1 ("dramatic" and "flat" styles shift the peak) |
| background | .13 | stops vs face: −3→.8, −2..−1→1, −.4→.97, 0→.87, +1→.65, +2→.35, +3.5→.05 (was flat from −2 to 0: rendered side by side, a wall as bright as the face looks flat); times the share of the background that outshines the face, small lamps not counted: 1 %→1, 8 %→.7, 30 %→.4; times the share on which your own shadow shows (at least .15 stops darker, an edge narrower than .3 of the picture's height, on something light): 1 %→1, 5 %→.85, 12 %→.7, 25 %→.55. Set by eye on 25 renders |
| clipping | .08 | exp(−share/2 %); a patch counts from the white limit (0) to half a stop above it (fully) |
| softness | .07 | δ 1°→.2, 5°→.5, 15°→.9, 25°→1, applied to the direct share only |
| colour | .06 | mired 20→1, 60→.6, 120→.2 |
| separation | .04 | stops 0→.3, .5→.7, 1.5→1 |

The curve shapes and weights are **my judgement** from the evidence above. They have not been tuned on anyone's ratings. The owner picking
between about 20 pairs of previews would be enough to refit the 9 weights.

**Plain words.** Every term under .75 prints one sentence, worst first (`roomtwin/light/words.py`). Real output for "back to the desk":
> Most of the light comes from behind you, so your face is in shadow. Your face gets only 34 lux. The phone goes to ISO 940 and the picture gets grainy.
> What is behind you is 3.7 times brighter than your face, so eyes go there first. A lit patch of wall is in the picture and pure white: 1.5% of it is burnt out.

**Yes/no checks next to the score** (geometry only)

- *Glasses:* half-vector `h = unit(l + v)` between light and lens directions; glare if h is within about 14° of the spectacle normal (tilted 8° down). Raising or
  moving the light sideways fixes it.
- *Mirror, black monitor, window at night:* mirror the light through the plane and see whether the segment camera → image crosses the rectangle inside the frame.
- *Eye sparkle:* h within 49° of the gaze and less than 30° up. So a light more than about 60° above the lens gives dead eyes.
- *Flicker:* lamps on 50 Hz mains pulse at 100 Hz. What is left after a shutter time t is `m·|sin(π·100t)/(π·100t)|`: zero at 1/100, 1/50, 1/33 and 1/25 s; 17 % of the ripple
  at 1/60 s. At 30 fps the bands crawl at 10 Hz (100 − 3·30); at 25 fps they stand still. **Record at 25 fps, 1/50 s.** Whether this tube ripples at all is unknown:
  film it once at 1/1000 s and look for bands.
- *Lamps in the picture:* a lamp's brightness is Φ/(πA). The tube is about 13,000 cd/m² against about 9 for the face: always clipped, so keep it out of frame. Fairy lights are
  tiny, warm and harmless: good background points.

## 5. Choosing: the search

1. Per seat, facing and camera: one head placement plus the background list. Per light: `features()`, with wall bounce cached per light position.
2. Fixed lights: all switch states × monitor {0, 30, 100 %}: 23 mixes. With seats and turns, 5,359 combinations took **3 to 5 s**.
3. Movable lights: distance {.7, .9, 1.2 m} × 19 angles × 5 heights. Drop spots inside furniture, outside the room, in the picture or blocked.
   Also drop spots where a floor stand would stand in furniture: without that rule the search happily put the ring in the middle of the desk.
   For each one, all switches × 3 dimmer levels: **59 to 213 spots, 2,800 to 10,200 mixes, 0.5 to 2 s**.
4. Two-colour lamps are two lights (all-warm, all-cool) with separate dimmers, so colour stays linear.
5. **Choose the least effort within 3 points of the best**, not the maximum. Many setups reach 95+, and the owner wants the easiest one. Effort = switches flipped, metres moved, degrees turned.
6. Optional: refine the winner's dimmers with coordinate descent. For a target picture instead of a score, solve `min ‖A·w − target‖, w ≥ 0` (`scipy.optimize.nnls`).

For the camera search, run light scoring only on the seats and cameras that survive framing; the seat part (region lux) does not depend on the camera.

## 6. Recommendation ladder

Stop at the first step that reaches the target, and always show the gain in points and what changed.

| step | what is tried | rule of thumb |
|---|---|---|
| 1. what is already on or in place | switches; white page on the monitor as a fill light; turning and moving the chair; by day, the window | face the light, never sit between the light and the camera |
| 2. move what is owned | ring light (all spots, 3 dimmer levels, 5500 K or 3200 K); lamp head | match the ring to whichever other lamp stays on |
| 3. free changes | lamp turned at the wall (becomes a soft source of ρΦ lumens); white sheet on the shadow side; sheet as diffuser (loses about half, gains size); curtain closed on a black window; close or cover the mirror door | sheet: `Φ = .7·E_sheet·area` |
| 4. one purchase | 60 cm soft light | spec below |

**Purchase spec (generic):** round or square soft light with diffuser, 55–65 cm, **at least 800–1000 lx at 1 m with the diffuser on**, dimmable to 10 % or less, colour
adjustable about 2700–6500 K (or fixed 5600 K), CRI/TLCI 95+, sold as flicker-free, on a stand reaching 1.8 m. Reason: 300 lx at 1.2 m needs 430 lx at 1 m, plus one stop in hand; 60 cm at 1 m is 33° wide.

## 7. Worked example: this room

Inputs: `lights.json` and `shell.json`; furniture as rough boxes read off the photos and docs. Tube flux re-fitted to the photographed wall brightness: **1,390 lm** (walls
disagree by ×1.22; the earlier estimate was 910–2,700). **Assumed, not measured:** desk lamp 300 lm, monitor 250 cd/m² white, ring light 225 lx at 1 m (published figures seen for 10–12 inch rings: 225–450).

The tables are as first computed. The package now counts the light on the part of the face the phone sees, so `example.py` prints up to 2 points and about 20% face lux more or less in places; the
order of the set-ups is the same.

### (a) At the desk, facing the monitor, phone just above the monitor

| step | score | face lux | ISO | light from (+left, up) | cheeks | eyes / darker eye | wall vs face | colour gap |
|---|---|---|---|---|---|---|---|---|
| today: tube, lamp, fairy lights | **76** | 109 | 293 | −30°, 43° | 1.7 | .60 / .43 | +0.1 | **65** |
| tube only | 70 | 88 | 365 | −42°, 48° | 2.8 | .54 / .31 | +0.3 | 0 |
| lamp and fairy lights only | 23 | 21 | 1494 | +29°, −19° | 2.3 | 1.08 / .76 | −1.0 | 0 |
| **1. lamp off, white page on the monitor**, chair 10 cm closer to the desk | **89** | 142 | 226 | −35°, 35° | 2.5 | .66 / .41 | −0.4 | 6 |
| **2. ring light on where it already stands** (1.1 m, right of the desk), aimed at you, 5500 K | **93** | 251 | 128 | −43°, 31° | 3.5 | .66 / .31 | −0.4 | 46 (lamp left on) |
| 2. best other floor spot for its stand: 1.2 m, 50° to your left | 93 | 236 | 135 | +16°, 38° | 1.6 | .65 / .51 | −0.4 | 24 |
| 2. ring light **clamped above the desk**, 0.7 m, 30° to your left, 25° up | **99** | 462 | 69 | +19°, 32° | 2.7 | .64 / .43 | −1.2 | 20 |
| 3a. no ring: tube off, lamp turned to the wall, warm monitor | 60 | 49 | 649 | +14°, 7° | 1.5 | .90 / .77 | −1.2 | 21 |
| 3b. ring on the left plus a white sheet on the other side | 93 | 247 | 129 | +13°, 38° | 1.5 | .66 / .54 | −0.5 | 23 |
| 4. 60 cm soft light on a stand, full power, 1.2 m, 50° to your left | 100 | 568 | 56 | +37°, 32° | 3.4 | .66 / .34 | −0.8 | 11 |

**In words:** this seat is already lit from the right direction. Switch the desk lamp off and put a white page on the monitor: that is most of the gain. The ring light where it stands doubles the light on the face (less noise)
but adds only a few points, because its stand cannot go in front of the desk; clamped above the desk it is clearly better. Nothing needs to be bought.

### (b) Back to the desk, facing the room, phone on a tripod

| step | score | face lux | ISO | light from | cheeks | eyes / darker eye | wall vs face | blown out |
|---|---|---|---|---|---|---|---|---|
| today | **13** | 34 | 944 | **behind** (144°) | 1.6 | .65 / .50 | **+1.9** | 1.5 % |
| today, white page on the monitor | 12 | 37 | 856 | behind | 1.6 | .66 / .52 | +1.9 | 4.2 % |
| **1. lamp off, chair 30 cm toward the wardrobe and turned 60° toward the mattress, so the tube lights you from the side** | **64** | 66 | 483 | +62°, 40° | 2.9 | .64 / .32 | +0.3 | 0 |
| 2a. ring light where it stands | 18 | 53 | 606 | behind | 2.0 | .64 / .51 | +1.7 | 1.5 % |
| **2. ring light moved to the camera side, 1.2 m, 20° to your right, 25° up; tube off** | **88** | 144 | 223 | −26°, 31° | 2.5 | .69 / .52 | 0.0 | 0 |
| 3a. lamp turned to the wall (no ring) | 3–8 | 4–39 | – | behind | – | – | +2.7 to +5.1 | 20–34 % |
| 3b. step 2 plus white sheet | 90 | 155 | 206 | −20°, 30° | 2.0 | .70 / .57 | 0.0 | 0 |
| 4. 60 cm soft light, full power, 1.2 m | **100** | 608 | 53 | +23°, 40° | 1.7 | .69 / .60 | 0.0 | 0 |

**In words:** with today's lights this direction cannot look good, because both real lights are behind you. Either turn the chair 60°, or bring the ring light to the camera side and switch the tube off. A bigger soft
light only pays off if this is the direction you want.

**Daytime** (glass at an **assumed** 1,500 cd/m²): facing the balcony door from 1.4 m scores 85 with about 2,000 lx, and turned 40° away from it 94. If the real glass is ten times darker, it is still about 200 lx. By day the window is probably the best light in the
room, for free. The floor there is cluttered in the photos.

**Does it survive the unknown lamp outputs?** 2,000 random draws (tube ×.65–2, lamp ×.67–1.67, monitor ×.4–1.2, ring ×.45–2): in (a), "lamp off, monitor on" beat today in 100 % of draws (median 87 vs 78). The ring on its floor stand beat both in
only 64 % (median 90), so in (a) treat it as a bonus and measure it first. In (b) the ring beat both in 100 % (median 83 vs 14); the monitor made no reliable difference (48 %).

## 8. The same in Blender 5.2 (final preview)

Checked on Blender 5.2.2 LTS, headless.

1. Units: give Blender **1 W per lumen**. Then `π × (diffuse light / albedo)` is lux and rendered radiance is cd/m². Area lights are cosine emitters, as here. A tube that is "even over a half space" is closer to an emissive half-cylinder.
2. One render, one layer per light: `view_layer.lightgroups.add(name="tube")`, then `obj.lightgroup = "tube"` (also `world.lightgroup`). Save as multilayer EXR (`image_settings.media_type = "MULTI_LAYER_IMAGE"` first, then `file_format = "OPEN_EXR_MULTILAYER"`).
   In 5.2 the file has **one EXR part per pass**, named `ViewLayer.Combined_<group>`; readers that only open part 0 miss the groups. Blender ships `OpenImageIO` to read them.
3. Sum of the 4 groups against the full picture: largest difference 2·10⁻⁵ (mean 10.5). So sliders in the viewer can mix the layers live, with `picture = Σ dimmer·rgb(K)·layer`, before tone mapping. Denoise each group or none, or the sum no longer holds.
4. Lamps also have `use_temperature` / `temperature`. For re-mixing later, render white and tint afterwards.
5. A **moved** light needs a new layer; a switched, dimmed or tinted one does not.

**Comparison with Cycles** (same boxes, same head, 256 samples, 12 bounces, lux, ours / Cycles)

| light | forehead | left cheek | right cheek | left eye | right eye | nose | crown | far wall |
|---|---|---|---|---|---|---|---|---|
| tube 1350 lm | 113/113 | 20/20 | 75/74 | 27/26 | 89/91 | 86/86 | 98/99 | 52/52 |
| lamp 300 lm | 15/15 | 21/24 | 10/10 | 20/24 | 12/12 | 17/19 | 4/3 | 3/3 |
| monitor 160 lm | 32/32 | 21/21 | 44/44 | 27/28 | 44/46 | 40/40 | 6/6 | 5/6 |
| ring 700 lm | 126/129 | 18/19 | 153/154 | 19/20 | 157/167 | 110/113 | 77/79 | 21/21 |

Median difference 0.04 stop, 90 % within 0.18, bias −0.01. Weakest: light bounced off the desk right under the lamp (25 cm patches). Bakes took about 6 s per light, the 320 × 180 light-group render 2.5 s.
Repeated with the package on the invented demo room, six lights at two seats: 113 head regions, median 0.04 stop, 90 % within 0.10, bias +0.03, worst
0.76 (the shaded eye under the ring light, 23 lx here, 14 in Cycles); the middle of the far wall within 3 lx for every light (window 144 against 141 lx).
This proves the maths on the **same boxes**. It does not prove that the boxes and lamp outputs match the real room.

## 9. Limits

- Lamp, ring and monitor outputs are guesses until measured. Best fix: one photo of a white sheet at the seat, per lamp, all else off, fixed exposure. That measures the per-light picture directly.
- Head proxy: generic, matte, no hair shape, glasses, shoulders or skin shine. The lower face of an ellipsoid tilts down more than a real one, so high lights look slightly harsher on the cheeks than in life.
- The person does not shade the room, and the wall behind is assumed matte.
- The phone's own processing (HDR, face brightening) hides part of what the score punishes.
- Curves and weights are untested on people. The two attractiveness studies are small and use stills.

## 10. Sources

Opened and read (or the abstract / data sheet read):
- Rep. ITU-R BT.2408-7, table 2 and annex 1 (skin 25 % of white; skin levels by type): https://www.itu.int/dms_pub/itu-r/opb/rep/R-REP-BT.2408-7-2023-PDF-E.pdf
- Roelofs et al. 2022, doi 10.1097/iop.0000000000002110, and Hernandez et al. 2021, doi 10.1007/s00266-021-02314-3 (abstracts, via Europe PMC)
- Shacked & Lischinski 2001: https://pages.cs.huji.ac.il/danix-lab/cglab/research/ldesign/Shacked-eg2001.pdf
- Schoeneman et al. 1993, Painting with Light: https://graphics.cs.yale.edu/sites/default/files/p143-schoeneman_0.pdf
- Lighting ratio: https://en.wikipedia.org/wiki/Lighting_ratio and https://www.studiobinder.com/blog/lighting-ratios/
- Patterns: https://www.slrlounge.com/5-primary-light-patterns-and-their-purposes/
- Interview practice: https://www.maccam.tv/blogs/lighting-guides/how-to-light-an-interview (a vendor)
- Exposure equations: https://en.wikipedia.org/wiki/Light_meter ; noise thresholds: https://en.wikipedia.org/wiki/Signal-to-noise_ratio_(imaging)
- Flicker and shutter: https://www.reddigitalcinema.com/red-101/flicker-free-video-tutorial
- Mired: https://en.wikipedia.org/wiki/Mired ; Lee 204/205/206 data sheets (+159/+109/+64): https://www.la-bs.com/Objets/FL204_dt.pdf ; tolerance: https://www.tvtechnology.com/opinions/the-art-of-the-mired-measurement
- Modelling ratio 0.3–0.6 (EN 12464-1, as reported): https://www.fagerhult.com/knowledge/light-planning/en-12464-1/cylindrical-illuminance/modelling/
- Phone low light: https://research.google/blog/night-sight-seeing-in-the-dark-on-pixel-phones/
- Lock White Balance and Auto FPS exist: https://support.apple.com/guide/iphone/change-video-recording-settings-iphc1827d32f/18.0/ios/18.0

Seen only in search results, **not opened**: Debevec et al. 2000; Ramamoorthi & Hanrahan 2001; Jin et al. 2010/2014; ring-light figures (225–450 lx at 1 m); the 25 fps "PAL" setting on iPhone; 30 fc on faces for video
conferencing (a 2004 thesis; the page was down).
Looked for and **not confirmed**: IES/AVIXA RP-38-17 face illuminance (paid); Cuttle's preferred vector/scalar range for faces (the code records the ratio but does not score it); any source for "practicals 2–3 stops over".
From general knowledge, not looked up: cornea and iris sizes, spectacle tilt, sheet and wall reflectance, sky brightness.
