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
