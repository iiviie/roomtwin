# What makes a good frame, mathematically

For one person recording themselves in a room (talking head, tutorial, b-roll), 16:9 and 9:16. This note says what the
evidence supports, gives a formula for every rule that can be read from a rendered view, and specifies a score that can say
in plain words *why* a frame is good. A tested reference implementation is in [`composition_checks/`](composition_checks/).

Marks used throughout: **[M]** measured by us for this note, **[P]** read in the paper itself, **[A]** read in the abstract
only. The verdict "Convention" means photographers say so and we found no study.

## 1. Short answer

1. **There is no equation for beauty, but framing one given scene is surprisingly computable.** Across *different* photos,
   placement rules say almost nothing about which photo is good. Across different framings of the *same* scene, which is our
   problem, three numbers (eye height, sideways position, head not cut) rank the options like people do: rank correlation
   about **0.65-0.70** on 353 photos with one main face and about 80 human-rated framings each [M].
2. **The rule of thirds is half right.** Up and down it holds: eyes about a third of the way down beat eyes near the middle in
   85% of photos. Sideways it is a coin toss: near the third line beats centred in 53% of photos. What matters is not going
   *past* the third line, which loses in 96%.
3. **Golden ratio, diagonals, colour-wheel harmony and "visual balance" do not earn a place** in the score, or only a token one.
4. **The strongest non-placement effects are about the person:** faces and text dominate attention, a camera nearer than about
   1 m makes a face look less trustworthy, and so does a very high or low angle.
5. **Most of framing can be solved, not searched.** Head size, eye height, sideways place and camera height have known targets, so
   distance, tilt, pan and height follow by formula (section 6). What is left to search is where the person sits, which way
   the camera looks and which lens: hundreds of candidates, not millions.
6. **Trust it as a filter and a shortlister, not a judge.** Show about 5 different good frames and let the owner pick.

## 2. What the evidence says, rule by rule

"Weight" is the share of the soft score in a chest-up talking-head shot (MCU). Formulas use the notation of section 3.

| Rule | What research really says | Verdict | Weight | Where it does **not** apply |
|---|---|---|---|---|
| **Rule of thirds** | *Between photos:* liking correlated with perceived thirds-ness at only rho = 0.17 and with the computed value **not at all** (30 raters) [P: Amirshahi 2014]; in forced choice on a 3x3 grid the **centre** won for every object and direction [A: Palmer 2014 poster]; thirds-labelled people photos score +0.11 on a 1-5 scale [M]. *Within one scene:* eye height 1/3 wins clearly; the vertical third line ties with the centre and acts as an outer limit (section 7) [M]. | Half right | `eyeline` 0.12, `place_x` 0.10 | Sideways: 9:16, symmetric backgrounds |
| **Golden ratio / phi grid** | Failed in rectangles (several studies, though some older ones found it) and in triangles, where liking never peaked at 1.618 [P: Friedenberg 2012]. Golden-ratio photos score +0.13, the same as thirds [M]: the lines are only 0.05 of the width apart. Phi points rank framings a little better than third points (0.36 against 0.26) only because they lie nearer the middle; centre with eyes at 1/3 gets 0.55 [M]. | No special status | 0 | Everywhere. Do not implement a phi or spiral term |
| **Centre** | Front-facing subjects are preferred at or near the centre, falling off on both sides, also when people take the photo themselves [A: Palmer 2008]. About 4,000 selfies peak with one eye on the vertical midline [A: Bruno 2019]. Within a scene, people facing the lens did *slightly better* near the third line than centred (64% of 111 photos) [M]. So: both are fine. | **Strong** that it is safe, not that it is best | `place_x` 0.10 | b-roll with a second point of interest |
| **Symmetry** | Preferred over balance, and balance over closeness, when people rate finished pictures [A: 2025 study]. People photos labelled symmetric score +0.30 (only 50 photos) [M]. | Moderate | bonus only | Off-centre person, or camera not square to the wall |
| **Diagonals** | Labelled diagonal photos score +0.01 (n = 761 people photos) and **-0.21** indoors (n = 72) [M]. | None found | 0 | Everywhere here |
| **Leading lines, vanishing point** | Vanishing points attract fixations (10 viewers, 319 images) [A: Borji 2016]. The one eye-tracking study of leading lines (34 viewers) used only photos that *all had* leading lines, so it cannot show that lines help; what it varied was whether a subject was present [P: 2025 study]. Vanishing-point photos score +0.15 (n = 74 people photos) [M]. | Moderate for attention, weak for liking | 0.01, WS 0.08 | Tight shots, where no lines are visible |
| **Frame within a frame** | No controlled study found, only craft writing. | Unknown | 0.01, WS 0.06 | CU, MCU; when the opening is brighter than the face |
| **Looking room** | People prefer objects facing **into** the frame [A: Palmer 2008; P: Leyssen 2012 for groups]. Within a scene, a turned person with space in front beat the mirrored offset by 0.28 sd [.05, .50], in 61% of 67 photos [M]. | Moderate | 0.05, only if turned > 12 deg | Straight-to-lens |
| **Negative space** | No study found for people on camera. Bigger framings of the same scene are preferred (0.34) [M], so do not crop tighter than the shot needs. | Convention | no own term; `place_x` and `clutter` cover it | CU |
| **Headroom, eye line** | No perception study found; our crop test gives real curves: best headroom 0.12-0.20 of the frame for medium and large heads, clearly bad below 0.05 and above 0.40; eyes at 0.30-0.36 [M]. | **Strong** | `eyeline` 0.12 | Overhead desk shots |
| **Eye-level camera** | Trust was highest at eye level (5.0 of 7) against 30 deg low (4.3) and 30 deg high (4.6, p = .08); attractiveness unchanged [P: Baranowski & Hecht 2018, 1 m, 12 actors]. Nothing was tested between 0 and 30 deg. | Moderate, for extremes | 0.08 | Overhead tutorial shots |
| **Distance to the face** | Same faces at 45 cm got lower trust, competence and attractiveness ratings, and less money in a trust game, than at 135 cm [P: Bryan 2012]. 50 mm portraits rated less attractive than 85 or 105 mm, framed alike [A: Trebicky 2016]. Nose width appears 30% larger at 30 cm [secondary: Ward 2018]. | **Strong** | 0.10, CU 0.12 | Wide shots (always far enough) |
| **Edge stretch from a wide lens** | A sphere off axis by angle t is drawn 1/cos(t) too long: exact geometry. Wide phone cameras (70-120 deg) visibly stretch faces near the edge [A: Shih 2019]. | Strong (geometry) | 0.03 | Person near the centre |
| **Level horizon** | Roll errors below about 2.5 deg go unnoticed, 12 deg is almost always seen; pitch is tolerated much more [P: Hold-Geoffroy 2023, inserted objects]. | Strong | hard limit | - |
| **Upright verticals** | No liking study found; pitch tolerance above suggests a small effect. | Convention | 0.03, WS 0.08 | CU |
| **Figure-ground separation** | Portrait features for face-to-background contrast and lighting correlate with liking (sharpness contrast rho = 0.12) [P: Redi 2015]; they come after face position in Khan & Vogel [P]. Lightness contrast raises preference for colour pairs [A: Schloss & Palmer 2011]. | Moderate | 0.11 | - |
| **Background blur** | Significant only for animal and sport photos in one study [search summary]. A phone gives almost none (section 6). | Weak here | 0 | - |
| **Visual balance** | Centre of mass on an axis: 46.6% of art photos against 43.5% of random crops of them; no support in the paired tests [P: McManus 2011]. "No evidence of any preference for balance" [A: Leyssen 2012]. Croppers do keep salient mass central [A: Abeln 2016]; centred detail ranks framings at only 0.16 [M]. | Very weak | 0.02 | Anything with deliberate negative space |
| **Clutter** | Slows reading a small face, not a large one [P: Cutting & Armstrong 2016]; busy video-call backgrounds slow visual search [A: 2025]. It did **not** lower composition scores: detail around the face went *with* higher scores (rho = +0.28, n = 262) [M]. | Moderate for *attention*, none for beauty | 0.11 in two terms | CU (little background visible) |
| **Text, screens and faces behind you** | Viewers look at faces 16.6x and text 11.1x more than at matched regions, even when it costs them [A: Cerf 2009]. | **Strong** | `rivals` 0.04, critical | A screen that is the topic |
| **What is behind you** | On video-call stills, plants and bookshelves scored highest for trust and competence, an ordinary living room and novelty images lowest; blurring the living room helped [P: Cook 2023, 167 people]. The differences are small (4.6 vs 4.4 of 7); **smiling was worth far more (5.2 vs 3.8)**. | Moderate | object tags feed `rivals` | - |
| **Merger** (pole from the head, line through the neck) | Detectable by computer since 2007 [P: Banerjee & Evans], but no preference study found. | Convention | 0.09, critical | - |
| **Depth layers** | No direct study found. | Convention | 0.01, WS 0.10 | CU, MCU |
| **Colour harmony wheels** | Over 100,000 rated palettes: themes that match hue templates score **lower**, and more than 2-3 hues also score lower [P: O'Donovan 2011]. Similar hues are preferred together [A: Schloss & Palmer 2011]. | Templates contradicted | 0 | Use one advice line instead: "keep it to 2-3 colours" |

**Our own measurement on 9,497 photos.** CADB gives each photo a composition score (1-5, mean 2.70, sd 0.60) from five
trained raters, plus labels for the composition rules it uses. The raters were *taught these rules and saw a thirds grid*
while rating, so if anything the numbers below flatter the rules. Effect = mean score with the label minus without.

| Label | All photos | n | People photos | n | Indoor scenes | n |
|---|---|---|---|---|---|---|
| rule of thirds | +0.09 | 1291 | +0.11 [+0.07, +0.15] | 805 | -0.02 | 19 |
| golden ratio | +0.08 | 354 | +0.13 [+0.06, +0.21] | 211 | - | |
| centre | -0.14 | 4804 | -0.05 [-0.08, -0.01] | 2894 | 0.00 | 38 |
| symmetric | +0.07 | 359 | +0.30 [+0.11, +0.48] | 50 | - | |
| vanishing point | +0.24 | 280 | +0.15 [+0.03, +0.27] | 74 | +0.12 | 22 |
| diagonal | +0.01 | 2083 | +0.01 | 761 | **-0.21** [-0.32, -0.09] | 72 |
| fill the frame | -0.31 | 284 | -0.08 | 78 | - | |

Put plainly: knowing that a people photo follows the rule of thirds lets you guess that it is better than one that does not
55.5% of the time (50% is a coin toss), even with raters primed to look for it.

## 3. Inputs and notation

One candidate view gives four buffers (320x180 is enough; 180x320 for 9:16) and the projected points of the person.

| Symbol | Meaning |
|---|---|
| `ids`, `Z`, `N`, `L*a*b*` | object id, depth in metres, normals, previewed colour in CIE Lab after exposing for the face |
| `u, v` | eye midpoint, fractions of frame width and height, v measured **down** |
| `h` | head height (crown to chin) / frame height. Real head height `h_m` is about 0.24 m with hair |
| `D`, `Z_bg` | camera to eyes; median depth just behind the head outline |
| `e` | camera elevation seen from the eyes, + = camera above |
| `t` | angle between the optical axis and the head |
| `y` | where the person faces: 0 = into the lens, + = towards frame right |
| `F` | focal length in frame heights: `f35/20.25` for 16:9, `f35/36` for 9:16 (`f35` = 35 mm-equivalent; video modes crop a little more, so calibrate once per phone mode) |
| `q(p)` | distance from the head centre with 1 = head outline (ellipse) |
| `trap(x; a,b,c,d)` | 0 below a, 1 from b to c, 0 above d, smoothstep between |
| `gauss(x; m,s)` | exp(-(x-m)^2 / 2s^2) |

All lengths are in frame **heights**, so one set of numbers serves both aspect ratios. An **edge pixel** is one whose
neighbour differs by at least 8 Delta-E: edges nobody can see do not count, which is why Lab is used and not the id buffer.
Normals are only used to tell walls (|n_z| < 0.1) from floor and furniture when suggesting fixes.

## 4. The score

### 4.1 Hard constraints: reject, do not score

| Check | Reject when |
|---|---|
| Face visible | under 97% of the head's own pixels win the depth test |
| Head in frame | head box closer than 2% to a side, chin below 97%, or crown above 1.5% (a CU may crop up to 12% of the head) |
| Shot size | `h` outside the shot's outer limits (4.2) |
| Distance | `D` < 0.55 m |
| Level | roll over 1.5 deg. Simply always generate roll = 0 |
| Angle | elevation over 25 deg either way (not for overhead desk shots) |
| Foreground | something nearer than 0.8 D covers over 30% of the frame |
| Physical | camera inside furniture or a wall, under 15 cm from a surface, or not reachable by a tripod (0.3-2.0 m high); person's seat not on free floor or an existing chair |

### 4.2 Soft terms

| Term | Formula | Numbers |
|---|---|---|
| `size` | `trap(h; ...)` | CU .36 .42 .58 .72 / MCU .21 .26 .36 .44 / MS .13 .165 .235 .29 / WS .05 .075 .125 .17 |
| `eyeline` (this *is* headroom, once size is fixed) | `trap(v; ...)`, fitted to the human curves of section 7 | CU .22 .34 .42 .62 / MCU .13 .28 .39 .62 / MS .10 .27 .39 .62 / WS .08 .24 .38 .62; in 9:16 use v - .02 because the top bar of the app covers some |
| `place_x` | `trap(abs(u - 1/2); -, -, .17, .31)`, fitted likewise | 9:16: `.10, .22` (convention: the shoulders must fit) |
| `lookroom` (only if abs(y) > 12) | `trap(s; .18, .52, .66, .84)`, s = share of the width in front of the face | |
| `distance` | `trap(D; .45, 1.15, inf, inf)`; tell the user the nose enlargement `D/(D-0.07) - 1` | |
| `elevation` | 1 for -4 <= e <= 10, else `gauss` with s = 9 deg from the nearer end | |
| `stretch` | `x = 1/cos(t) - 1`, `trap(x; -, -, .05, .17)` | 5% is 18 deg off axis, 17% is 31 deg |
| `verticals` | lean of a wall edge at the frame side: `psi = atan( (W/2fx) * tan(abs(pitch)) )`, `trap(psi; -, -, 2, 9)` | |
| `separation` | ring of 2-5% H around head and shoulders, split into 24 angular sectors; per sector Delta-E between ring and body medians; mean of `min(1, dE/18)` weighted by ring pixels | sectors stop one bright side from hiding a lost edge |
| `gap` | `.15 + .85 * trap(Z_bg - D; .15, 1.3, inf, inf)` | |
| `merger` | `1 - max( min(1, 1.2 m_v), .8 min(1, 1.3 m_h) )`. `m_v` = share of rows between q = 1.08 and 1.7 above the eyes, within .62 head widths of centre, that contain a near-vertical edge. `m_h` = 3-row sum of the share of pixels on a near-horizontal edge, between eyes and neck, within 1.3 head widths | |
| `clutter_ring` | edge density for 1.1 < q < 2.6: `trap(; -, -, .05, .20)` | |
| `clutter` | background edge density: rises .7 to 1 up to .012 (a blank wall is a bit dull), 1 to .06, 0 at .16 | film stills average .066, sd .016 with a similar edge measure [P: Cutting & Armstrong] |
| `rivals` | `R = 3 * share(L* > max(face + 12, 88)) + 2 * sum(tag_i * area_i)`, `trap(R; -, -, .06, .60)` | tags: readable text 1, screen that is on .8, poster or photo with a face 1, unmade bed or laundry .5, open wardrobe .4; plants and bookshelves 0 |
| `layers` | `.4 + .2` each for foreground (`Z < .75 D`, 4-22% of the background pixels), middle (within 1 m behind, >= 10%), far (> 1 m behind, >= 20%) | |
| `lines` | share of edge pixels farther than 1.2 head heights whose tangent passes within half a head of the face centre; `.45 + .55 * trap(; .10, .35, 1, 2)` | |
| `frame_in` | door, window or alcove whose visible box clears the head by .25 head widths each side and .12 h above, sits fully inside the frame, area 14-60%; `.5 + .5 * that` | |
| `balance` | horizontal centre of `abs(L* - median) + 25 * person`, `gauss(; .5, .12)` | |

The three bonus terms start near .5 so that a plain good frame is not punished for having no doorway behind it.

### 4.3 Weights

The *placement* curves are fitted to people; the weights *between* terms are craft judgement guided by section 2, because no public
data set varies light, merger, distance and placement together. Renormalise over the terms that apply.

| | size | eyeline | place_x | lookroom | distance | elevation | stretch | verticals | separation | gap | merger | clutter_ring | clutter | rivals | layers | lines | frame_in | balance |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CU | .08 | .12 | .10 | .05 | .12 | .09 | .03 | .01 | .12 | .03 | .10 | .08 | .02 | .03 | 0 | 0 | 0 | .02 |
| MCU | .08 | .12 | .10 | .05 | .10 | .08 | .03 | .03 | .11 | .06 | .09 | .07 | .04 | .04 | .01 | .01 | .01 | .02 |
| MS (desk tutorial) | .08 | .10 | .08 | .04 | .04 | .05 | .03 | .05 | .10 | .07 | .07 | .05 | .07 | .06 | .04 | .03 | .03 | .03 |
| WS (b-roll) | .08 | .05 | .06 | .03 | 0 | .02 | .02 | .08 | .10 | .05 | .05 | .03 | .09 | .06 | .10 | .08 | .06 | .05 |

**Total** = `100 * (0.7 * weighted mean + 0.3 * worst critical term)`, or 0 if rejected. Critical: `size, eyeline, place_x,
lookroom, distance, elevation, separation, gap, merger, clutter_ring, rivals`. The second half matters: while
`elevation` was not on the critical list, a camera looking up 20 deg still scored 91 out of 100 in our test, because the good terms hid the one bad one.

**Light** belongs to the lighting engine. The frame score only needs its preview, and uses it through `separation` and
`rivals` (a window behind the person fails both). Suggested hand-over: reject if the face is more than 2 stops darker than the
median background; soft target 0.5-1.5 stops brighter.

### 4.4 Saying why

Each term owns two sentence templates filled with its raw value (`GOOD` and `BAD` in `score_ref.py`). Show the 3 terms with the
largest `weight * (score - .5)` that are above .8 as reasons, and the 3 with the largest `weight * (1 - score)`, score below .75 and
weight at least .03, as fixes. A missing bonus (`lines`, `layers`, `frame_in`) is never reported as a fault. Real output for a synthetic frame:

> 73: + eyes sit 36% down the frame, about a third, where people like them. + you stand out clearly from what is behind you.
> - camera is only 0.75 m away: step back to 1.2 m or more and use the 2x lens. - walls lean by 9 deg: level the camera.

Every BAD sentence says what to *do*. Terms backed only by convention (merger, verticals, layers, frame_in) should be worded
as "usually looks better", not as fact.

## 5. Sanity test: bad frames must lose

`sanity.py` ray-casts a made-up room with a mannequin and scores 3 good frames and 16 deliberately bad ones. Result [M]:
good 94-98, **highest bad 85**, 3 of the 16 rejected outright. About 24 ms per view in plain numpy at 320x180.

| Frame | Score | Frame | Score |
|---|---|---|---|
| chest-up, 2.0 m, 2x lens | 97 | shelf edge through the neck | 70 |
| turned 30 deg, on the third, facing in | 98 | back against the wall | 69 |
| 9:16, waist-up | 94 | camera 20 deg low | 67 |
| skin-coloured wall and shirt | 85 | camera 22 deg high | 65 |
| dark shirt and hair on dark wall | 83 | turned 30 deg, facing out | 79 |
| lamp pole behind the head | 82 | off at the edge (u = .16) | 61 |
| 60 small things on the wall | 78 | bright window behind | 61 |
| 0.75 m, wide lens, same head size | 73 | eyes at 58% | 63 |

Rejected (0): head cut off, 5 deg roll, monitor in front of the face. These tests prove the terms fire on the fault they are named after. In 15 of 16 the first two fixes name the planted fault;
the exception is the cluttered wall, which is reported as edges touching the head (also true). They do not prove that people agree with the ranking.

## 6. Solve the framing, search the rest

Given the person's eye position, a camera azimuth, a shot and a lens, the best framing is closed form:

```
D     = h_m * F / h*                      h* = middle of the shot's plateau, h_m = 0.24 m
z_cam = z_eye + D * sin(e*)               e* = +2 deg (use 0 to -4 deg with a wide lens, to keep walls upright)
tilt  = -e* - atan((1/2 - v*) / F)        v* = .34 (MCU); negative = camera points down
pan   = atan((u* - 1/2) * aspect / F)     turn the camera this far AWAY from the side the person should be on
u*    = 1/2 - sign(y) * .08 for a turned person, else 1/2 (or .40 / .60 when the free side shows something useful)
```

So `size`, `eyeline`, `place_x`, `lookroom`, `distance`, `elevation`, `stretch` and `verticals` need **no render**: compute them
first and drop the hopeless candidates. Only `separation`, `gap`, `merger`, `clutter*`, `rivals`, `layers`, `lines`, `frame_in` and `balance`
need the buffers. After the search, jitter azimuth by +-3 deg and the seat by +-10 cm: a lamp pole behind the head
disappears with a very small move, and a good frame should *stay* good under that jitter (report the minimum, not the peak).

**How far away does the camera have to be?** (h_m = 0.24 m)

| Lens, format | CU | MCU | MS | WS | Nose enlargement at the MCU distance |
|---|---|---|---|---|---|
| 24 mm (1x), 16:9 | 0.59 m | 0.92 m | 1.42 m | 2.84 m | 8% |
| 48 mm (2x), 16:9 | 1.19 m | 1.84 m | 2.84 m | 5.69 m | 4% |
| 13 mm (0.5x), 16:9 | 0.32 m | 0.50 m | 0.77 m | 1.54 m | 16% |
| 24 mm (1x), 9:16 | 0.33 m | **0.52 m** | 0.80 m | 1.60 m | 16% |
| 48 mm (2x), 9:16 | 0.67 m | 1.03 m | 1.60 m | 3.20 m | 7% |

Two useful consequences: **a chest-up vertical video on the 1x lens puts the phone at selfie distance**, so use 2x or frame
waist-up; and in a small room the 2x lens needs about 1.8 m for MCU, which decides where the desk can stand.
Enlargement is `D/(D - 0.07) - 1`, with 0.07 m chosen to match the published 30% at 30 cm (12 in).

**Do not count on blur.** Blur disc as a share of the image width is `f^2 / (N (D - f)) * abs(Z_bg - D) / Z_bg / sensor_width`. Person at 1 m,
wall at 3 m, in a 1920-pixel-wide frame: phone main camera (6.8 mm, f/1.78, 9.8 mm sensor; typical values, check the model) about **3 px**,
full-frame 50 mm f/1.8 about **52 px**. On a phone, separation has to come from light, colour and distance. (A software "cinematic" mode is a separate matter.)

## 7. What people prefer, measured on framings of the same scene

**Data.** GAICD v2: 3,336 photos, about 86 crops each, every crop rated by 7 people [P: Zeng 2020, which describes the smaller v1; photo count ours]. We kept the 353 photos with one dominant face and
asked, inside each photo, which rule orders the crops as people did. Crops that cut the head are excluded here, so "do
not cut the head" cannot explain the result, and the general liking for bigger crops is removed (337 photos, 24,212 crops).

| Target for the eyes | Rank correlation with people | | Target for the eyes | Rank correlation |
|---|---|---|---|---|
| **0.09 off centre, 0.32 down** (best found) | **0.58** | | nearest phi point | 0.36 [.32, .40] |
| centred, 1/3 down | 0.55 [.51, .59] | | dead centre of the frame | 0.33 [.29, .38] |
| nearest upper third point | 0.45 [.41, .48] | | nearest of all four third points | 0.26 [.22, .31] |

*Control:* giving every photo the face position of another photo drops these to 0.03-0.08, so the effect is about the face and
not about how the crops were cut.

The most direct test compares crops of the *same* photo (sd = spread of ratings inside a photo, size effect removed):

| Same photo, first against second | Difference | First wins in | Photos |
|---|---|---|---|
| eyes .28-.38 down, against .44-.54 | **+0.77 sd** [.65, .88] | 85% | 161 |
| person near the third line (.13-.20 off centre), against centred (< .06) | +0.07 [-.05, .20] | 53% | 218 |
| the same, people facing the lens only | +0.25 [.09, .39] | 64% | 111 |
| the same, turned people only | -0.12 [-.34, .07] | 42% | 107 |
| person past the third line (> .22), against near it | **-1.39** [-1.48, -1.30] | 4% | 165 |
| turned, space in front, against the same offset with space behind | +0.28 [.05, .50] | 61% | 67 |

(Centred ranks better than the third point in the table above only because a target near the cliff also rewards crops beyond it.
Aiming a little inside the third line is therefore the safe choice.)

Human response curves (mean rating in within-photo standard deviations):

| eye height v | .14 | .18 | .22 | .26 | .30 | .34 | .38 | .42 | .46 | .50 | .54 | .58 | .62 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| head < .18 of the frame | -.22 | .01 | .32 | .38 | **.49** | .30 | .37 | .21 | .18 | -.17 | -.24 | -.50 | -.74 |
| head .18-.36 | -.51 | -.28 | .01 | .34 | .54 | **.56** | .42 | .36 | .21 | -.01 | -.26 | -.41 | -.74 |
| head > .36 | | | | -.21 | .22 | **.59** | .52 | .42 | .36 | .22 | -.23 | -.69 | -.84 |

| distance from the middle, abs(u - .5) | .01 | .04 | .07 | .10 | .14 | .16 | .20 | .22 | .26 | .29 | .31 | .34 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| | .35 | .34 | .45 | .50 | **.68** | .62 | .33 | .08 | -.29 | -.52 | -.90 | -1.06 |

| headroom (head > .18) | .02 | .06 | .10 | .14 | .18 | .22 | .26 | .30 | .34 | .42 |
|---|---|---|---|---|---|---|---|---|---|---|
| | -.46 | -.08 | .29 | **.57** | .48 | .32 | .29 | .11 | -.09 | -.36 |

**The placement score as specified in 4.2**, on all crops including cut heads: rank correlation **0.68** on 312 photos and
**0.64 [.55, .71]** on the data set's 41 one-face test photos; with a mild bonus for keeping more of the scene 0.72 and 0.68. With that bonus its first choice is among the
people's top 10 of about 86 in 61-67% of photos (chance 12%). It holds for crops shaped
like 16:9 (0.70 [.67, .73], 269 photos) and for tall ones (0.63 [.56, .70], 60 photos). We set the limits by eye from curves that included the test photos, so we also
let a program fit them on a random 70% and score the other 30%, eight times: **0.70 +- 0.01**. For scale: crop size alone gets 0.38.

**Against a trained network.** The GAIC evaluator (section 8), trained on 2,636 other photos of this data set, reaches 0.87 [.81, .91] on the same 41 one-face photos
and puts its first choice in the human top 10 in 85%. Our few placement rules get 0.64-0.68 and 61%. So the rules capture a good part of what
can be learned about framing a person and can explain themselves, but a real gap remains, which is why the network is worth keeping as a second opinion.

**Between photos the same rules nearly vanish.** On 262 CADB portraits, eye height, headroom, head size and distance to (centre, 1/3) all correlate
with the trained raters' composition score at |rho| < 0.06. Weak but real: near a vertical third line (0.18), detail mass centred (0.17), head cut (-0.12),
sharp face against softer background (0.21), light differing between the two halves of the face (0.13). One result goes the other way:
turned faces with *more* space in front scored lower between photos (-0.23, n = 159), which is why looking room gets a small weight only. So never use the score
to compare one room or one person with another, only to choose among framings of one set.

## 8. Calibrate and validate without a user study

| Test | Data, size, licence | Pass bar | Status |
|---|---|---|---|
| Bad frames lose | synthetic room, 0 MB, `sanity.py` | every good > every bad; planted fault among the first two fixes in >= 90% | passes [M] |
| Same scene, many framings | GAICD v2, 322 MB (one Google Drive file linked from the authors' repo), code MIT (images are web photos, keep local), `gaicd_faces.py`, `gaicd_targets.py` | placement SRCC >= 0.60; top choice in human top 10 >= 55% | passes [M] |
| Shuffled-face control | same | SRCC < 0.10 | passes [M] |
| Honest hold-out | same, `gaicd_holdout.py` | test within 0.03 of train | passes [M] |
| Professional framing against a nudged copy | 200 single-person photos rated >= 3.6 in CADB (range requests fetch only what is needed); shift by 10, 20, 30% and zoom +-25% | original wins >= 70% at 20% shift, rising with the shift | done with the crop people liked best in 353 GAICD photos instead of CADB: 80% at 20%, rising ([compose.md](../compose.md)) |
| Fault injection in the *real* room model | the owner's scene: slide the seat to the wall, put a pole behind the head, open the curtains | score drops >= 10 points, reason names the fault | 119 of 120 named in the demo room, 235 of 240 in the real one; poles and door edges cost 8 to 14 points ([compose.md](../compose.md)) |
| Stability | jitter pose by 1 cm / 0.5 deg | score moves < 3 points for 95% of frames | passes: 97.1% ([compose.md](../compose.md)) |
| Second opinion | GAIC evaluator (below) | rule top 20 and evaluator agree on >= 60% of pairs; print disagreements for a human look | model runs and is verified; agreement on renders to do |
| Owner's picks | 20 side-by-side pairs, 5 minutes | the score agrees on >= 65%; then nudge weights with a Bradley-Terry fit, prior = section 4.3, at most +-50% | to do |

**The second opinion: GAIC evaluator, MobileNetV2 version** (Zeng et al. 2020). 2.9 M parameters, 12 MB of weights, MIT code, 0.11 s for
90 crops on two CPU threads of this laptop [M]. It scores many crops of one wide picture at once, which matches our search: render one wide
view per camera position, then rank reframings. `gaic_eval.py` is a plain PyTorch port, because the original needs compiled layers; it reproduces the published 0.849 on the 500 test photos exactly [M].
It has never seen Blender renders, so use it on textured, lit previews only, and only to flag disagreement.

Independent evidence for that choice, from a 2026 benchmark of 107,000 human preferences between crops, portrait half [P: CropReward]:

| Model | Size | Rank correlation with people |
|---|---|---|
| GAIC evaluator | 3 M | **0.45** (0.62 after fine-tuning on that benchmark) |
| FGAesQ, AesCLIP | 150 M | 0.37, 0.35 |
| Q-Align | 8.2 B | 0.34 |
| NIMA | 54 M | 0.26 |
| MUSIQ | 27 M | 0.16 |
| SAMP-Net (trained on CADB composition scores) | 46 M | **0.13** |

So the obvious picks are the wrong ones: general "aesthetic" models (NIMA, MUSIQ and, we assume, LAION-Aesthetics) judge content and quality, not framing, and the
model trained on composition scores does almost worst. Licences also differ: idealo's NIMA is Apache-2.0 (13 MB), LAION's head is Apache-2.0 but needs CLIP ViT-L/14, the `pyiqa` toolbox is
**non-commercial** (PolyForm NC), Aesthetic Predictor 2.5 is AGPL-3.0. PortraitCraft (50,000 portraits, 13 composition attributes, 2026) looks ideal for later
calibration but is CC BY-NC with extra terms the owner would have to accept, so we did not download it.

## 9. How far can a rule-based score be trusted?

- **Rejects:** high trust. They are geometry, given a correct room model. Wrong geometry gives confident wrong answers, so check the top frames against a real phone test shot.
- **Eye height, sideways place, headroom:** good trust. Measured on thousands of human ratings and it holds for wide and tall crops, but of ordinary web *photos*, not of video, and few are of someone talking into the lens.
- **Distance, camera height:** good trust in the extremes (45 cm, 30 deg), interpolated in between.
- **Merger, verticals, layers, frame-in-frame, blank-wall penalty:** convention. Sensible, unproven.
- **Weights between groups:** our judgement. A difference under about 5 points means nothing; do not show decimals.
- **Never captured:** expression, posture, clothes, what the objects say about you, novelty. In the video-call study smiling moved trust about four times as much as swapping the worst background for the best.
- **Goodhart risk:** a strong optimiser finds frames that satisfy the formulas and look odd. Counter it with diversity (return different azimuths and shots), jitter-robust scores, the second opinion, and a human pick at the end.

The best published model for this, trained on tens of thousands of preferences, reaches about 0.79 rank correlation with people and picks the single favourite crop out
of 15 only a third of the time. No score will do better than "one of these five".

## 10. Rejected

- *Learned aesthetic model as the main score:* cannot explain itself, weak on framing (0.13-0.37), unsafe on renders.
- *Phi grid, golden spiral, golden triangle, diagonal terms:* no support (section 2), and an optimiser will chase them.
- *Snapping to the third line:* no gain over staying between centre and third (53% against 47%), and it sits next to the cliff.
- *Colour-harmony templates:* contradicted by the largest data set.
- *Saliency network:* the renderer already knows where the person is.
- *Plain weighted sum, or product of terms:* the first hides one fatal flaw, the second lets one weak convention sink a good frame.

## 11. Sources

**Read in full or in the relevant parts [P]:**
[Amirshahi et al. 2014, rule of thirds](https://uniklinikum-jena.de/anatomie1_media/Inhalte/AmirshahiARTP2014-font-1.pdf) |
[Friedenberg 2012, golden ratio in triangles](https://pmc.ncbi.nlm.nih.gov/articles/PMC3485848/) |
[McManus et al. 2011, visual balance](https://pmc.ncbi.nlm.nih.gov/articles/PMC3485801/) |
[Leyssen et al. 2012, multi-object pictures](https://pmc.ncbi.nlm.nih.gov/articles/PMC3485813/) |
[Bryan, Perona, Adolphs 2012, camera distance and trust](https://pmc.ncbi.nlm.nih.gov/articles/PMC3448657/) |
[Baranowski & Hecht 2018, camera angle](https://experimental.psychologie.uni-mainz.de/files/2024/06/2018BaranowskiHecht_Camera_Angle.pdf) |
[Cook et al. 2023, video-call backgrounds](https://pmc.ncbi.nlm.nih.gov/articles/PMC10529556/) |
[Cutting & Armstrong 2016, face size and clutter](https://pmc.ncbi.nlm.nih.gov/articles/PMC4819543/) |
[Leading lines eye-tracking study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11763225/) |
[Hold-Geoffroy et al., perceiving roll and pitch errors](https://arxiv.org/abs/2208.12300) |
[Khan & Vogel 2012, portrait aesthetics](https://diglib.eg.org/items/7299e90c-7f80-4dc6-85af-fb4a696a16db) |
[Redi et al. 2015, digital portraits](https://arxiv.org/abs/1501.07304) |
[O'Donovan et al. 2011, colour compatibility](https://www.dgp.toronto.edu/~donovan/color/colorcomp.pdf) |
[Liu et al. 2010, optimizing photo composition](https://diglib.eg.org/handle/10.2312/CGF.v29i2pp469-478) |
[Banerjee & Evans 2007, mergers](https://users.ece.utexas.edu/~bevans/papers/2006/smartCamera/dscPhotoCompIEEETransIPDraft.pdf) |
[Zhang et al. 2021, CADB and SAMP-Net](https://arxiv.org/abs/2104.03133) |
[Zeng et al. 2020, GAIC](https://arxiv.org/abs/1909.08989) |
[CropReward / CropBench 2026](https://arxiv.org/abs/2610.34221) |
[PortraitCraft 2026](https://arxiv.org/abs/2604.03611) |
[Gao et al. 2024, where to look for eye contact](https://arxiv.org/abs/2404.17104): look about 2 deg *below* the lens.

**Abstract or poster only [A]:**
[Palmer lab, "How the Rule of Thirds is Wrong" and related posters](https://palmerlab.berkeley.edu/spatial.html) |
[Palmer, Gardner, Wickens 2008](https://doi.org/10.1163/156856808784532662) |
[Sammartino & Palmer 2012](https://doi.org/10.1037/a0027736) |
[Abeln et al. 2016, cropping](https://pmc.ncbi.nlm.nih.gov/articles/PMC4707557/) |
[Bruno et al. 2019, selfies](https://pmc.ncbi.nlm.nih.gov/articles/PMC6636715/) |
[Symmetry, balance, proximity 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12638637/) |
[Borji et al. 2016, vanishing points](https://doi.org/10.1167/16.14.18) |
[Cerf et al. 2009, faces and text](https://doi.org/10.1167/9.12.10) |
[Trebicky et al. 2016, focal length](https://doi.org/10.1371/journal.pone.0149313) |
[Cooper, Piazza, Banks 2012, the 50 mm rule](https://doi.org/10.1167/12.5.8) |
[Shih et al. 2019, wide-angle portraits](https://people.csail.mit.edu/yichangshih/wide_angle_portrait) |
[Schloss & Palmer 2011, colour pairs](https://doi.org/10.3758/s13414-010-0027-0) |
[Clutter in video conferencing 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12240911/) |
[Rosenholtz et al. 2007, measuring clutter](https://doi.org/10.1167/7.2.17).

**Only secondary:** [Ward et al. 2018](https://doi.org/10.1001/jamafacial.2018.0009) (the 30% nose figure is from press coverage; a published
[letter and reply](https://par.nsf.gov/servlets/purl/10081075), which we read, accept the geometry and dispute only the word "distortion");
[depth-of-field appeal, TU Eindhoven](https://research.tue.nl/en/publications/the-aesthetic-appeal-of-depth-of-field-in-photographs/) (search summary);
[Ranon & Urli 2014](https://doi.org/10.1109/TVCG.2013.2297932) and [Abdullah et al. 2011](https://hal.inria.fr/hal-00646400), virtual-camera composition with satisfaction curves
(abstracts and search summaries; the PDFs were blocked); [Cutting 2015, framing of characters in films](https://doi.org/10.1163/22134913-00002031) (abstract; the head-position data we wanted are behind a paywall).

**Prior art for the formulas.** Liu et al. use the same shape: gaussians on distance to third lines and power points (sigma 0.17), balance (sigma 0.2, weight 0.3), and size targets
0.10, 0.56 and 0.82 of the frame. We keep the idea of response curves and replace the targets with measured ones. Khan & Vogel's three hand-made placement
features came out on top for portraits, but their best classifier was right only 59-64% of the time on good-against-bad, which agrees with our finding that rules
hardly separate *different* photos.
