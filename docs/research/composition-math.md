# What makes a good frame, mathematically

For one person recording themselves in a room (talking head, tutorial, b-roll), 16:9 and 9:16. This note says what the
evidence supports, gives a formula for every rule that can be read from a rendered view, and specifies a score that can say
in plain words *why* a frame is good. A tested reference implementation is in [`composition_checks/`](composition_checks/).

Marks used throughout: **[M]** measured by us for this note, **[P]** read in the paper itself, **[A]** read in the abstract
only, **[C]** craft convention, no study found.

## 1. Short answer

1. **There is no equation for beauty, but there is one for "nothing is wrong".** The reliable part of composition is
   avoiding faults (face blocked, head cropped, camera too close, background edge through the neck, person blending into the
   wall, bright window behind). Those are geometry and can be computed exactly.
2. **The famous rules are weak.** The rule of thirds barely correlates with how good people find a photo; the golden ratio
   has no special status; colour-wheel harmony templates do not predict preference; "visual balance" is close to nothing in
   controlled tests. Use them as gentle tie-breakers.
3. **The strong effects are about the person:** faces dominate attention, a person facing the viewer is preferred near the
   **centre**, a turned person is preferred facing **into** the frame, a camera closer than about 1 m makes a face look less
   trustworthy, and extreme high or low angles do too.
4. **Most of framing can be solved, not searched.** Head size, eye height in frame, horizontal place and camera height have
   known targets, so distance, tilt, pan and height follow by formula (section 6). What is left to search is *where the person
   sits, which way the camera looks, and which lens*: a few hundred candidates, not millions.
5. **Trust it as a filter, not a judge.** It should reliably reject bad frames and shortlist about 5 different good ones.
   Which of those five is *best* is taste: show them to the owner.

## 2. What the evidence says, rule by rule

"Weight" is the share of the soft score in a chest-up talking-head shot (MCU). Formulas use the notation of section 3.

| Rule | What research really says | Verdict | Weight | Where it does **not** apply |
|---|---|---|---|---|
| **Rule of thirds** | 30 raters: liking correlated with perceived thirds-ness at only rho = 0.17 and with the computed value **not at all**; highly rated photos and paintings score as low as photos that ignore the rule [P: Amirshahi 2014]. In forced choice over a 3x3 grid the **centre** was the most preferred place for every object and direction, "strongly contradicting" the rule [A: Palmer 2014 poster]. Photos labelled thirds score +0.11 on a 1-5 scale among people photos [M]. | Weak | inside `place_x`, as an alternative to centre | A person looking into the lens; 9:16; symmetric backgrounds |
| **Golden ratio / phi grid** | Failed in rectangles (several studies) and in triangles, where liking never peaked at 1.618 [P: Friedenberg 2012, and the studies it reviews; some older studies did find it]. Labelled golden-ratio photos score +0.13, the same as thirds [M]: the lines are 0.05 of the width apart, so nobody can tell them apart in practice. | No special status | 0 | Everywhere. Do not implement a phi or spiral term |
| **Centre** | Front-facing subjects are preferred at or near the centre, falling off steadily on both sides; also when people take the photo themselves [A: Palmer 2008]. About 4,000 selfies peak with one eye on the vertical midline [A: Bruno 2019]. | **Strong** for a front-facing person | `place_x` 0.10 | A turned person; b-roll with a second point of interest |
| **Symmetry** | Preferred over balance, and balance over closeness, when people rate finished pictures [A: 2025 study]. People photos labelled symmetric score +0.30 (only 50 photos) [M]. | Moderate | bonus only | Off-centre person, or camera not square to the wall |
| **Diagonals** | Labelled diagonal photos score +0.01 (n = 761 people photos) and **-0.21** indoors (n = 72) [M]. | None found | 0 | Everywhere here |
| **Leading lines, vanishing point** | Vanishing points attract fixations (10 viewers, 319 images) [A: Borji 2016]. The one eye-tracking study of leading lines (34 viewers) used only photos that *all had* leading lines, so it cannot show that lines help; what it varied was whether a subject was present [P: 2025 study]. Vanishing-point photos score +0.15 (n = 74 people photos) [M]. | Moderate for attention, weak for liking | 0.01, WS 0.08 | Tight shots, where no lines are visible |
| **Frame within a frame** | No controlled study found, only craft writing. | Unknown | 0.01, WS 0.06 | CU, MCU; when the opening is brighter than the face |
| **Looking room** | People prefer objects facing **into** the frame [A: Palmer 2008; P: Leyssen 2012 for groups]. See section 7 for our own mixed result. | Moderate | 0.05, only if turned > 12 deg | Straight-to-lens |
| **Headroom, eyes on the upper third** | No perception study found. Everyday practice is captured by the measured percentiles in section 7. | Convention | `eyeline` 0.12 | WS; overhead desk shots |
| **Eye-level camera** | Trust was highest at eye level (5.0 of 7) against 30 deg low (4.3) and 30 deg high (4.6, p = .08); attractiveness unchanged [P: Baranowski & Hecht 2018, 1 m, 12 actors]. Nothing was tested between 0 and 30 deg. | Moderate, for extremes | 0.08 | Overhead tutorial shots |
| **Distance to the face** | Same faces at 45 cm got lower trust, competence and attractiveness ratings, and less money in a trust game, than at 135 cm [P: Bryan 2012]. 50 mm portraits rated less attractive than 85 or 105 mm, framed alike [A: Trebicky 2016]. Nose width appears 30% larger at 30 cm [secondary: Ward 2018]. | **Strong** | 0.10, CU 0.12 | Wide shots (always far enough) |
| **Edge stretch from a wide lens** | A sphere off axis by angle t is drawn 1/cos(t) too long: exact geometry. Wide phone cameras (70-120 deg) visibly stretch faces near the edge [A: Shih 2019]. | Strong (geometry) | 0.03 | Person near the centre |
| **Level horizon** | Roll errors below about 2.5 deg go unnoticed, 12 deg is almost always seen; pitch is tolerated much more [P: Hold-Geoffroy 2023, inserted objects]. | Strong | hard limit | - |
| **Upright verticals** | No liking study found; pitch tolerance above suggests a small effect. | Convention | 0.03, WS 0.08 | CU |
| **Figure-ground separation** | Portrait features for face-to-background contrast and lighting correlate with liking (sharpness contrast rho = 0.12) [P: Redi 2015]; they come after face position in Khan & Vogel [P]. Lightness contrast raises preference for colour pairs [A: Schloss & Palmer 2011]. | Moderate | 0.11 | - |
| **Background blur** | Significant only for animal and sport photos in one study [search summary]. A phone gives almost none (section 6). | Weak here | 0 | - |
| **Visual balance** | Centre of mass on an axis: 46.6% of art photos against 43.5% of random crops of them; no support in the paired tests [P: McManus 2011]. "No evidence of any preference for balance" [A: Leyssen 2012]. Croppers do keep salient mass central [A: Abeln 2016]. | Very weak | 0.02 | Anything with deliberate negative space |
| **Clutter** | Slows reading a small face, not a large one [P: Cutting & Armstrong 2016]; busy video-call backgrounds slow visual search [A: 2025]. It did **not** lower composition scores in photos [M]. | Moderate for *attention*, none for beauty | 0.11 in two terms | CU (little background visible) |
| **Text, screens and faces behind you** | Viewers look at faces 16.6x and text 11.1x more than at matched regions, even when it costs them [A: Cerf 2009]. | **Strong** | `rivals` 0.04, critical | A screen that is the topic |
| **What is behind you** | On video-call stills, plants and bookshelves scored highest for trust and competence, an ordinary living room and novelty images lowest; blurring the living room helped [P: Cook 2023, 167 people]. The differences are small (4.6 vs 4.4 of 7); **smiling was worth far more (5.2 vs 3.8)**. | Moderate | object tags feed `rivals` | - |
| **Merger** (pole from the head, line through the neck) | Detectable by computer since 2007 [P: Banerjee & Evans], but no preference study found. | Convention | 0.09, critical | - |
| **Depth layers** | No direct study found. | Convention | 0.01, WS 0.10 | CU, MCU |
| **Colour harmony wheels** | Over 100,000 rated palettes: themes that match hue templates score **lower**, and more than 2-3 hues also score lower [P: O'Donovan 2011]. Similar hues are preferred together [A: Schloss & Palmer 2011]. | Templates contradicted | 0 | Use one advice line instead: "keep it to 2-3 colours" |

**Our own measurement on 9,497 photos.** CADB gives each photo a composition score (1-5, mean 2.70, sd 0.60) from five
trained raters, plus labels for the composition rules it uses. The raters were *taught these rules and saw a thirds grid*
while rating, so the numbers below are an upper bound for the rules. Effect = mean score with the label minus without.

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
| `eyeline` (this *is* headroom, once size is fixed) | `trap(v; ...)` | CU .24 .32 .44 .54 / MCU .20 .29 .42 .52 / MS .16 .24 .40 .50 / WS .14 .22 .48 .62; add .02 for 9:16 |
| `place_x` | `max( gauss(u; u*, .075), k * max(gauss(u; 1/3, .06), gauss(u; 2/3, .06)) )` with `u* = 1/2 - sign(y) * min(abs(y)/30, 1) / 6` | k = .9 if the free side has a use (text, plant, lamp, screen), else .7. 9:16: `gauss(u; u*, .055)` only, 1/6 becomes .06 |
| `lookroom` (only if abs(y) > 12) | `trap(s; .38, .54, .74, .90)`, s = share of the width in front of the face | |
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

Craft judgement constrained by section 2, *not* fitted. Renormalise over the terms that apply.

| | size | eyeline | place_x | lookroom | distance | elevation | stretch | verticals | separation | gap | merger | clutter_ring | clutter | rivals | layers | lines | frame_in | balance |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CU | .08 | .12 | .10 | .05 | .12 | .09 | .03 | .01 | .12 | .03 | .10 | .08 | .02 | .03 | 0 | 0 | 0 | .02 |
| MCU | .08 | .12 | .10 | .05 | .10 | .08 | .03 | .03 | .11 | .06 | .09 | .07 | .04 | .04 | .01 | .01 | .01 | .02 |
| MS (desk tutorial) | .08 | .10 | .08 | .04 | .04 | .05 | .03 | .05 | .10 | .07 | .07 | .05 | .07 | .06 | .04 | .03 | .03 | .03 |
| WS (b-roll) | .08 | .05 | .06 | .03 | 0 | .02 | .02 | .08 | .10 | .05 | .05 | .03 | .09 | .06 | .10 | .08 | .06 | .05 |

**Total** = `100 * (0.7 * weighted mean + 0.3 * worst critical term)`, or 0 if rejected. Critical: `size, eyeline, place_x,
lookroom, distance, elevation, separation, gap, merger, clutter_ring, rivals`. The second half matters: with a plain
weighted mean, a camera looking up 20 deg still scored 91 out of 100 in our test, because sixteen good terms hid one bad one.

**Light** belongs to the lighting engine. The frame score only needs its preview, and uses it through `separation` and
`rivals` (a window behind the person fails both). Suggested hand-over: reject if the face is more than 2 stops darker than the
median background; soft target 0.5-1.5 stops brighter.

### 4.4 Saying why

Each term owns two sentence templates filled with its raw value (`GOOD` and `BAD` in `score_ref.py`). Show the 3 terms with the
largest `weight * (score - .5)` that are above .8 as reasons, and the 3 with the largest `weight * (1 - score)` that are below .6
as fixes. Real output for a synthetic frame:

> 73: + eyes sit 36% down the frame, so the head has natural room above it. + you stand out clearly from what is behind you.
> - camera is only 0.75 m away: step back to 1.2 m or more and use the 2x lens. - walls lean by 9 deg: level the camera.

Every BAD sentence says what to *do*. Terms backed only by convention (merger, verticals, layers, frame_in) should be worded
as "usually looks better", not as fact.

## 5. Sanity test: bad frames must lose

`sanity.py` ray-casts a made-up room with a mannequin and scores 3 good frames and 16 deliberately bad ones. Result [M]:
good 94-98, **highest bad 85**, 3 of the 16 rejected outright. About 21 ms per view in plain numpy at 320x180.

| Frame | Score | Frame | Score |
|---|---|---|---|
| chest-up, 2.0 m, 2x lens | 97 | shelf edge through the neck | 70 |
| turned 30 deg, on the third, facing in | 98 | back against the wall | 69 |
| 9:16, waist-up | 94 | camera 20 deg low | 67 |
| skin-coloured wall and shirt | 85 | camera 22 deg high | 65 |
| dark shirt and hair on dark wall | 83 | turned 30 deg, facing out | 63 |
| lamp pole behind the head | 82 | off at the edge (u = .16) | 61 |
| 60 small things on the wall | 78 | bright window behind | 61 |
| 0.75 m, wide lens, same head size | 73 | eyes at 58% | 60 |

Rejected (0): head cut off, 5 deg roll, monitor in front of the face. These tests prove the terms fire on the fault they are named after. They do not prove that people agree with the ranking.
