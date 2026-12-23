# Finding good camera angles fast, without trying everything

Question from the owner: *"there are like a gazillion ways in a room to find angles, how would you determine a good angle fast and
efficiently without trying out everything?"*

**Answer.** Don't search for where to point the camera; solve it. Then do cheap arithmetic on every remaining option, draw a
thumbnail-sized picture of only the promising ones, polish many different starting points, and keep six that look different.
On synthetic rooms this returns six different shots in **about 2.4 s** (worst 2.7 s; target was 10 s) on the M1 Pro while other jobs
were running. Their average score is **0.006 below** a reference that needed 6–46 million renders per room (scores run 0–1).

**Built since:** the search now runs on any `room.json` with the real score, see [docs/compose.md](../compose.md). This note keeps the reasons and the
measurements of the prototype (its code is in git at `2de43f7`, its raw numbers in [`lab/viewsearch/`](../../lab/viewsearch)). The score in it was a **stand-in**: these numbers say how well the
search finds what a score asks for, not whether the pictures are beautiful. The real score comes from the composition research.

## 1. How big is "a gazillion"?

A 16 m² room, about 45 % of the floor free, steps a person would notice (10 cm, 2° for aim, 10° for facing):

| unknown | values |
|---|---|
| person: place / sit or stand / facing | 720 / 2 / 36 |
| phone: place on the plan / height | 1 600 / 18 |
| phone: pan / tilt (roll kept at 0) | 180 / 45 |
| lens 0.5x 1x 2x 3x / 16:9 or 9:16 | 4 / 2 |
| **product** | **≈ 10¹⁴** |

At our measured 8.5 µs per view (6 threads) that is 26 years. How each step shrinks it:

| step | what it removes | left |
|---|---|---|
| Closed-form aim: say where the eyes go on screen, compute pan and tilt | 8 100 aims become 3 screen positions | ≈ 4·10¹⁰ |
| Facing relative to the camera (towards it, or turned a little either way) | 36 → 3 | ≈ 3·10⁹ |
| Free floor for a tripod / a person, or a phone standing on furniture; coarser steps (30–40 cm), because step 5 polishes | place grids | 0.35–2.8 million (measured) |
| Arithmetic tests: face visible, at least 60 cm away, usable head size | 33–46 % of the grid | 0.2–1.9 million (measured) |
| Upper bound: skip a view if even perfect picture terms could not make it win | 79–88 % of what is left | 29 000–218 000 thumbnails to *prove* the grid's answer |
| Polish from many starting points | adds back what the coarse grid missed | + about 100 000 thumbnails |

## 2. The tricks, and what they are worth

**Closed-form framing (biggest win).** Without it only 7.5 % of random views even contain the face. With the same number of random
tries, solving the aim cuts the shortfall from 0.139 to 0.042. The idea is Lino & Christie's: the camera positions that put two targets
at given screen positions form a torus-shaped surface, which turns a 6D search into a 2D one [1–3]. For one person with a level phone we
need three slices of it; all are in `roomtwin/compose/framing.py` and tested (section 5).

**Visibility belongs to the position, not the aim.** Whether furniture hides the face depends only on where person and phone are. One
9-ray test (1.4 µs) covers all 72 lens / aspect / position / facing combinations of that pair. The same goes for "what is behind the
head" and "which lamps reach the face".

**Tiny ID + depth pictures.** Composition terms need to know *which object* covers which part of the frame, not its texture. 96×54 is enough
to search (rank correlation 0.985 with 640×360). At 48×27 it went wrong in one room of four (best shot 0.05 worse). Re-score the finalists at 160×90 or larger.

**Bounds before pictures.** score = V·(A + R), with A plain arithmetic, R read off the thumbnail, V ≤ 1. So A + max(R) is an upper bound.
Rendering in order of that bound and stopping when no unrendered view can beat the sixth pick gives exactly the grid's answer; it matched
full rendering in all four rooms tested. This is Fagin's threshold algorithm [4], in the spirit of lazy greedy selection [5]. It prunes well only
while cheap terms carry much of the score:

| share of the score that needs a picture | grid that must be rendered for a proof | loss on the best shot if stopped at 20 000 (worst of 4) |
|---|---|---|
| 42 % | 19 % | 0.000 |
| 60 % | 52 % | 0.000 |
| 75 % | 100 % | 0.040 |
| 90 % | 100 % | 0.082 |

So: render until proven, capped at 100 000 views (about 1 s). At that cap the loss was 0 for the best shot and at most 0.006 for the six,
even in the 90 % case.

**Polish many seeds, not six.** The best grid point is often not next to the best shot. "Head framed by the picture on the wall" is a small
target that a grid steps over. A funnel (512 seeds briefly → 256 → 64 → the final 6) halved the shortfall of a single pass that cost the same.
A finer grid did **not** help.

**Different means different *pictures*.** My first version measured difference in the room (person moved 90 cm = different) and returned
three near-identical pictures. Now each shot carries a signature from its ID buffer: area per object, weighted by how noticeable it is,
all bare walls counted as one. A shot at least 60 % different in content, or twice the size, or a mix, counts as different.
Demanding this costs 0.014 of average score compared with six near-duplicates. Selection is greedy, which is the hard-threshold form of MMR [6].

**Forgiving shots (not asked for, but matters more than the last 0.006).** Nobody puts a phone down to the millimetre. With errors of about
4 cm for the phone, 6 cm for the person, 7° of facing and the eyes landing 2–3 % of the frame off target, the "best" shots drop to 0.833 on average. Re-ranking the top 400 by their average score under such
errors gives 0.849 on average and lifts the bad cases (10th percentile) from 0.789 to 0.828, for about 0.3 s.

## 3. Measured: cost of one view

Room of 21–25 boxes, ID + depth, milliseconds per view, best of several runs. All methods agree with embree on more than 99.99 % of pixels.
The machine was busy (load 9–17), so treat ±30 % as noise.

| method | 48×27 | 96×54 | 128×72 | 160×90 |
|---|---|---|---|---|
| numpy, all rays × all boxes | 0.49 | 2.3 | 4.0 | 8.9 |
| embree via the `embreex` wheel (single rays from Python) | 0.18 | 1.2 | 1.2 | 2.1 |
| numba slab test, 1 thread | 0.12 | 0.50 | 0.91 | 1.3 |
| numba slab test inside each box's screen rectangle, 1 thread | 0.040 | 0.18 | 0.37 | 0.40 |
| **numba face rasteriser, 1 thread** | 0.008 | **0.016** | 0.028 | 0.032 |
| **numba face rasteriser, 4 threads** | 0.003 | **0.005** | 0.014 | 0.010 |
| GPU atlas (moderngl), 256 views per draw, incl. read-back | 0.004 | 0.017 | 0.015 | 0.028 |

- The rasteriser draws the at most 3 faces of a box that face the camera, using homogeneous edge functions [7], so boxes partly behind the
  camera need no clipping.
- Real candidates are busier than random views: drawing plus person plus full scoring is **40 µs on 1 thread, 8.5 µs on 6**.
- More boxes: 50 → 12 µs, 100 → 13 µs, 200 → 20 µs (6 threads, scoring included).
- The GPU is not faster at this size and competes with the other jobs. It is the fallback if boxes are too crude and real meshes are needed.
- Embree barely slows down on 300 000 triangles (0.8–2 ms), so it can check finalists against the true mesh.

## 4. Measured: search against brute force

Six **held-out** rooms (seeds 10–15; everything was tuned on seeds 0–5), 13.8–19.3 m². "Brute force" renders every feasible view of a grid of
20–25 cm steps: 124 million renders in total. The reference then polishes its survivors with a very large budget. The gap is reference minus
method, so lower is better.

| method | seconds (median, worst) | best shot: gap (mean, worst) | average of the six: gap (mean, worst) |
|---|---|---|---|
| dense brute force, unpolished | 160, 387 | 0.014, 0.022 | 0.017, 0.025 |
| random, aim also random | 0.1, 0.1 | 0.119, 0.145 | 0.139, 0.173 |
| random, closed-form aim | 1.6, 1.9 | 0.033, 0.063 | 0.042, 0.059 |
| MAP-Elites (basic) | 2.1, 2.9 | 0.030, 0.059 | 0.034, 0.051 |
| CMA-ES, many restarts | 12.8, 15.6 | 0.018, 0.050 | 0.026, 0.059 |
| random, closed-form aim, + our polish | 2.2, 3.1 | 0.003, 0.008 | 0.006, 0.011 |
| ours, quick (3 000 + small polish) | 0.2, 0.3 | 0.008, 0.023 | 0.014, 0.025 |
| **ours** | **2.4, 2.7** | **0.003, 0.006** | **0.006, 0.011** |
| ours, slow | 4.6, 6.6 | 0.001, 0.004 | 0.003, 0.006 |

With the forgiving re-rank it takes 2.7 s (worst 4.7 s). Even the weakest of our six would rank in the top 3–173 of the 6–46 million
brute-force views.

**Where it misses, and what not to over-claim**

- **The bounded grid does not beat random starts plus the same polish.** The quality comes from the closed-form aim, the cheap thumbnail and
  the polish. The grid is kept because it is repeatable (same room, same answer) and can prove its own part of the answer.
- That proof covers the grid only, not every possible camera.
- The first run after installing takes **33 s** (numba compiles). A new process then needs 4.5 s to the first answer, later searches 2.6 s.
  With 2 threads a search takes 5.2 s. Peak memory is 0.4–0.75 GB.
- Six different pictures can still come from one corner of the room. If that annoys, cap it at two per background wall.
- The rooms are random boxes from one generator. Nothing here has been run on the real room yet.
- My CMA-ES and MAP-Elites are straightforward versions; a tuned one could do better.

## 5. Build this

```
scene.json ─► 1 spots ─► 2 arithmetic on all ─► 3 thumbnails, best bound first ─► 4 polish funnel ─► 5 forgiving + different ─► 6 finalists
             free floor   ~1 M options, <0.1 s   ≤100 k views, ~1 s               ~100 k views, ~1.5 s  400 × 48 views, 0.3 s     Blender, slow terms
```

**Input.** Objects as boxes (centre, half size, yaw; a chair is 2–3 boxes), with `interest` 0–1 and a flag for wall / furniture / frame-like
thing (door, window, picture). Plus floor polygon, ceiling height, lights. The clean-object rebuild has all of this. Up to ~200 boxes is fine.

**Framing formulas** (y up, roll 0, `tu, tv` = tan of half the horizontal / vertical field of view, screen `u, v` in −1…1):

```
aim: put point P (eyes) at (u, v) from camera C.   d = P − C, a = u·tu, b = v·tv
  z     = |d| / sqrt(1 + a² + b²)
  pitch = asin(d.y / (z·sqrt(1 + b²))) − atan(b)
  yaw   = atan2(d.x, d.z) + atan2(a·z, z·(cos pitch − b·sin pitch))          forward = (sin yaw·cos pitch, sin pitch, cos yaw·cos pitch)

distance: a vertical stretch of length L centred at height m must span v_bot…v_top, camera at height h
  α = atan(v_top·tv) − atan(v_bot·tv),  D = L/(2 tan α) + sqrt((L/(2 sin α))² − (h − m)²)     exact at u = 0; ×sqrt(1 + (u·tu)²) + secant steps otherwise

two anchors: person at u1, object at u2, person at plan distance D
  γ = atan(u2·tu) − atan(u1·tu),  X = D·cos γ ± sqrt(|SO|² − D²·sin² γ),  camera = the ≤2 points with |CS| = D, |CO| = X on the correct side
```

The two-anchor solve is for explicit wishes ("me on the left third, lamp on the right"). As automatic seeds it beat random ones by 0.01–0.04
but never made the final six, so it is not part of the default search.

**Score plug-in.** Every term declares its tier, weight and maximum, which is all the bound needs:

| tier | sees | cost | examples |
|---|---|---|---|
| pair | person spot + phone spot | 1.5 µs, shared by 72 options | face visible, distance behind the head, lamps reaching the face |
| arithmetic | full candidate | 0.2 µs | head size, thirds, look room, camera height, tilt, wide-angle distortion, light angle |
| picture | ID + depth thumbnail | 8.5 µs | clean outline round the head, balance, objects cut by the edge, layers, frame in frame |
| slow | real render | 0.1–10 s | true light and colour, aesthetic network; **only on the last 24–50** |

Rule for new terms: if it can be computed without a picture, do so; it both speeds up and tightens the bound. All terms are 0–1 and weights sum to 1.

**Parameters.** Person grid 40 cm (30 cm clearance); phone grid 30 cm (22 cm clearance), heights 0.6 / 0.9 / 1.2 / 1.5 / 1.8 m, plus phone
standing 12 cm above furniture 0.55–1.4 m high. Screen position −⅓ / 0 / ⅓, eyes at ⅓ above centre, facing −23° / 0 / +23°. Thumbnail 96×54. Cap 100 000.
Polish (seeds, minimum difference, rounds, samples): (512, .35, 5, 24) → (256, .4, 5, 24) → (64, .5, 8, 32) → final 6 (10, 48).
Forgiving: 400 shots × 48 shared error draws. Difference threshold 1.0. Use 6 threads.

**API of the prototype** (the product has `find_shots`, docs/compose.md): `search(room, k=6, budget=100000, aspects=(0, 1), robust=True)` → `shots.P` (person x, z, posture; phone x, y, z;
u, v; facing; lens; aspect), `shots.o` (score, A, R, V, per-term values, yaw, pitch), timings, and whether the grid part was proven.

**Before wiring it in**
1. Ask for the format (16:9 or 9:16) first; mixing them spends picks on the same shot twice.
2. Take the lens list from the actual phone (EXIF). iPhones differ: 24 or 26 mm main lens, 77 / 100 / 120 mm telephoto [8]. Video stabilisation crops
   further; measure that once with the phone, I found no reliable figure.
3. Show the per-term breakdown with every shot, so a bad pick can be traced to a term.
4. Look at contact sheets (`python -m roomtwin.compose.sheet`). Both scoring mistakes I found (near-duplicates, a box in front of the chest counted as "nice
   foreground") were visible at a glance and invisible in the numbers.

**Suggesting lights** fits the same scheme: run the shot search with the existing lights, then for each finalist try extra light positions
around the face. Light adds up linearly, so render each lamp once and mix brightness and colour without re-rendering. (Reasoned, not tested here.)

## 6. Considered and rejected

| option | why not |
|---|---|
| Bayesian optimisation | Deciding where to look next costs 28 ms with 300 samples and 180 ms with 1 000 (measured, plain numpy Gaussian process). That buys 3 000–20 000 thumbnails. Right tool only when one evaluation takes a second or more, e.g. tuning light with real renders. |
| CMA-ES / particle swarm as the main search | Finds one peak at a time; slower and less varied here. PSO is the classic choice in the viewpoint literature [9]. The polish step is a small relative of CMA-ES. |
| MAP-Elites [10] | Its strength is filling a map when options can't be listed. Ours can. We keep the idea: best shot per *kind* of picture. |
| Interval branch-and-bound on camera poses [11] | Gives guarantees over the continuous space, but bounds on occlusion and balance are loose, so it would split forever. Our bound is per candidate and tight. |
| Viewpoint entropy [12] | Rewards seeing many surfaces evenly, which suits showing off an object. For a person talking to camera it rewards clutter. |
| Next-best-view and drone planners [13] | Optimise coverage or smooth flight. Useful overlap: precomputed distance / visibility maps, which boxes make unnecessary. |
| Precomputed panorama per tripod spot | One 360° ID picture could serve every aim and lens. The rasteriser is already faster than resampling should be. Worth it if real meshes replace boxes. (Reasoned, not measured.) |
| AI agent looks at renders and moves the camera | *PhotoFlow* (May 2026) averages 21 previews per shot; *Before the Shutter* (May 2026) needs 25–50 minutes per task on an RTX 4090-D, but its judge beats rule-based planning on taste [14, 15]. Best use here: re-rank our finalists, not search. |

## 7. Sources

Read = opened the text. Abstract = only abstract or search summary seen; the full text was blocked or missing.

1. Lino & Christie, *Intuitive and Efficient Camera Control with the Toric Space*, SIGGRAPH 2015: <https://hal.archives-ouvertes.fr/hal-01142876> (abstract; the formulas above are my own derivation, checked numerically)
2. Lino's Toric space page, 6D → 2D claim: <https://sites.google.com/site/christophelino/research/toric-space> (read); *Efficient Composition for Virtual Camera Control*, SCA 2012: <https://hal.archives-ouvertes.fr/hal-00790107> (abstract)
3. Galvane et al., *Directing Cinematographic Drones*: <https://arxiv.org/pdf/1712.04216>; survey, *Camera Trajectory Generation*: <https://arxiv.org/pdf/2506.00974> (read, Toric parts)
4. Fagin, Lotem & Naor, *Optimal aggregation algorithms for middleware*: <https://arxiv.org/pdf/cs/0204046.pdf> (abstract)
5. Lazy greedy (Minoux 1978; CELF, Leskovec 2007), course notes: <https://snap-stanford.github.io/cs224w-notes/network-methods/outbreak-detection> (summary)
6. Carbonell & Goldstein, MMR, SIGIR 1998: <https://www.cs.cmu.edu/~jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf> (abstract)
7. Olano & Greer, *Triangle Scan Conversion using 2D Homogeneous Coordinates*, 1997: <https://userpages.cs.umbc.edu/olano/papers/2dh-tri/> (abstract)
8. iPhone lenses: <https://www.shopmoment.com/blogs/journal/iphone-18-pro-focal-lengths-explained>, <https://www.macobserver.com/tips/round-ups/iphone-18-pro-focal-lengths-what-to-shoot-at-each-one/> (summary)
9. Ranon & Urli, *Improving the Efficiency of Viewpoint Composition*, TVCG 2014: <https://manuscript.isc.ac/Inventory/49/49203.htm> (abstract; no timings available to me)
10. Mouret & Clune, *Illuminating search spaces by mapping elites*: <https://arxiv.org/abs/1504.04909> (abstract)
11. Jardillier & Languénou, *The Virtual Cameraman*, 1998: <https://diglib.eg.org/handle/10.2312/8487>; Benhamou et al.: <https://arxiv.org/abs/cs/0007002> (abstracts)
12. Vázquez et al., *Viewpoint Selection using Viewpoint Entropy*, 2001: <https://www.cs.ubc.ca/nest/imager/tr/2001/vazquez.2001a/vazquez.2001a.pdf>; survey by Bonaventura et al. 2018: <https://doaj.org/article/b69dfdae5e604cf0a9399e652ecafb89> (abstracts)
13. *Take Your Best Shot* (2.4–5.5 ms per candidate view): <https://arxiv.org/html/2403.05477v2> (read); Bonatti et al.: <https://arxiv.org/pdf/1910.06988.pdf> (abstract)
14. *PhotoFlow*: <https://arxiv.org/html/2605.23771> (read)
15. *Before the Shutter*: <https://arxiv.org/html/2605.30318> (read, first two thirds). Also close: *3D View Optimization for Improving Image Aesthetics*, CMA-ES with an aesthetic network, about 5 min per image: <https://arxiv.org/html/2405.16443v1> (read)
