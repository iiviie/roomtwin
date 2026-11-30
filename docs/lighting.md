# Lighting of room1, estimated from the photos

`python -m roomtwin.lighting outputs/room1/best --out outputs/room1/best/lighting/`
(≈70 s on the M1 Pro, CPU only, <1.5 GB RAM). Code: `roomtwin/lighting.py` (pipeline),
`lighting_photometry.py` (EXIF, linearisation, colour), `lighting_geom.py` (cameras, mesh, ray casting),
`lighting_annotations.py` (which blob is which source).

Outputs: `lights.json` (self-describing light model: units, frame, per-session on/off, CCT, intensity,
illuminance, a 30 cm illuminance grid at 1.2 m), `results.json` (all numbers incl. A/B tables), `report.md`,
and check images that contain the photos and are therefore not committed: `sources_*.jpg` (every source
re-projected into every photo), `matte_*.jpg` (pixels used for fitting), `rerender_*.jpg` (side-by-sides),
`illuminance_map_1p2m_{A,B}.png`.

Frame: the metric frame of `outputs/room1/best` (13-view MASt3R, MacBook-scaled): metres, floor y = 0, +y up.
Facing the desk wall (z ≈ −1.8 m) means looking toward −z; +x is then to the right; the balcony door/window is
on the left wall (x ≈ −2.85 m), the room door on the right side.

**Read the numbers as ±30–50 % absolute, ±10–20 % relative.** A phone JPEG is not a light meter (see
"What limits accuracy").

## Light sources

| source | type | position (x, y, z) m | size | session A (17:44, dusk) | session B (19:03, night) | CCT |
|---|---|---|---|---|---|---|
| tube light | LED batten on the desk wall, above/right of the monitor | (−0.19…0.88, **2.18**, −1.75) | 1.08 m long | ON | ON (inferred) | ~5 500 K (4 700–6 700) |
| desk lamp | LED ring-head desk lamp, head facing down | (−0.89, **1.06**, −1.65) | ring Ø ~13 cm, 29 cm above the desk top | ON | ON, not moved | ~2 700 K (2 100–3 300) |
| fairy lights | warm-white LED string on the floor under the desk | centre (−0.96, 0.02, −0.91), spread ~0.7 × 0.8 m | 18 visible LEDs | ON | ON | warm white (by eye) |
| ring light | LED ring on a tripod, right of the monitor | (0.35, 1.61, −1.34) ±2 cm | ~30 cm ring | **OFF** | **OFF** | – |
| monitor | screen leaning on the desk wall | (−0.15, 1.02, −1.75) | – | off | off | – |
| window / balcony door | glazed door + transom, left wall | x = −2.85, z 0.08…1.33, y 0.08…2.48 | 1.18 × 2.38 m | dusk sky 1.4 cd/m², 4 300 K (purple-ish, Duv −0.010) | dark | – |
| (hallway) | light spill through the open room door | – | – | probably on (lit hallway floor in IMG_7283) | ? | not modelled |

How the positions were found (A/B):
- **Tube**: saturated blob in IMG_7280/7281/7285 → blob axis per photo. (a) Free 3D-line triangulation
  (plane intersection) is ill-conditioned here (views nearly coplanar with the tube): it tilts the tube 12 cm
  into/out of the wall. (b) End rays ∩ the reconstructed wall plane (+4 cm): left end seen in 3 photos agrees
  to 2.2 cm; right end only in IMG_7281 (cut by the frame elsewhere). (b) is used.
- **Desk lamp**: DLT triangulation of the ring-head centre from 3 session-A photos, reprojection 0.7–2.5 px. The
  alternative (lift the click onto the mesh) fails — the ray goes through the ring's hole and hits the wall
  15 cm behind. The triangulated point re-projects onto the ring head in all 5 session-B photos ⇒ the lamp
  did not move between sessions.
- **Ring light**: triangulated (reprojection 9–19 px, ±2 cm). OFF: its diffuser is unsaturated grey in every photo.
- **Window**: frame clicked in IMG_7282, plane = mode of mesh-lifted frame points (the curtain in front is a
  minority), corners = rays ∩ plane.
- Overlays (`sources_*.jpg`) were inspected: tube, lamp, ring light and window land on the right pixels in A and B.

On/off in session B: the tube is not in any B photo. It is inferred ON because (i) the B wall shading is fitted
by the same tube model with LOO-validated residuals, (ii) Apple's AWB reads ~5 070 K in the B photos facing
away from the lamp (IMG_7292/7293) — with only the 2 700 K lamp it would be far lower (it reads 3 400 K in the
lamp close-up IMG_7290).

## 1. Photometry from EXIF (calibration check)

Per photo: `t`, `N`, `ISO`, Apple `BrightnessValue`, and two Apple MakerNote values: `0x002D` (ExifTool:
ColorTemperature — the AWB illuminant, K) and AE target/average. JPEG (Display P3, sRGB curve) is linearised
and converted to CIE Y. Two pixel→cd/m² calibrations were A/B tested:
- **exif**: `L = (12.5 / 0.18) · N²/(t·S) · Y_lin` (reflected-light meter equation, 18 % = metered grey);
- **bv**: Apple's `Bv` assigned to the image mean, `L = 0.3·12.5·2^Bv · Y_lin / mean(Y_lin)`.

Check: the same 10 cm wall/ceiling cell (matte paint ⇒ view-independent) seen in different photos of the same
session (1 577 cell observations):

| calibration | median abs. deviation | p90 |
|---|---|---|
| **exif** | **0.097 EV (6.9 %)** | 0.26 EV |
| bv | 0.18 EV (13.5 %) | 0.40 EV |

So EXIF exposure is the better calibration (Apple's Bv is +0.1…+0.8 EV off the exposure-implied Bv, photo
dependent). Per-photo offsets are ≤ ±0.2 EV in A (IMG_7283 −0.21), up to ±0.26 EV in the B close-ups.
**Between sessions** the same cells read **+0.37 EV brighter in B** (p10–p90 +0.08…+0.53). No extra source is
visible in B and the window was brighter in A, so most of this is probably Apple's scene-dependent
processing (B photos are close-ups dominated by the bright lamp area). Treat absolute levels as ±0.4 EV.
JPEG headroom is small: the wall saturates at only ~2× its typical luminance (A: L_sat ≈ 21 cd/m²), so
everything around the lamp and the tube is clipped; clipped pixels are used only as lower bounds.

## 2. Intensity and illuminance — two methods

(a) **Photometric**: E = π·L/ρ on matte wall/ceiling pixels, ρ = 0.75 assumed for the off-white paint
(plausible 0.6–0.85; every absolute lux and lumen number scales with 0.75/ρ).

(b) **Inverse rendering**: Lambertian shading of a Poisson mesh of the 13-view cloud, ray-cast visibility, sources
= tube (line source, sin-lobe + half-space part), lamp (ring of 8 samples, Lambertian lobe, head tilt ≤ 30°,
grid-searched), lamp bounce (upward disk on the white lamp base/tray), window (area light), + indirect light.
Fitted by robust NNLS in luminance on ~40–50k wall/ceiling samples per session; clipped pixels enter as
censored (L ≥ L_sat) observations. Indirect light was A/B tested:
- **const**: one free constant (primary; best fit);
- **gather**: indirect *measured* from the photos — every mesh vertex gets its photographed luminance and the
  irradiance is gathered over the hemisphere by ray casting, entering with the physical coefficient ρ/π.

Fit quality (rms of log2 residual; LOO = fit on the other photos of the session, predict this one):

| | const model | gather model |
|---|---|---|
| session A fit / LOO median | 0.18 EV / 0.25 EV (IMG_7282 0.77, a window-alcove view) | 0.53 / 0.65 EV |
| session B fit / LOO median | 0.33 EV / 0.37 EV | 0.35 / 0.43 EV |
| beats "constant wall luminance" baseline in LOO | 8 of 13 photos | 5 of 13 |

With the albedo left free, the gather model wants ρ ≈ 1.3 (impossible) — the photographed surroundings are too
dark to explain the walls by inter-reflection, i.e. tone mapping compresses the bright areas and/or direct light
is under-modelled. So the const model is primary and the gather model is kept as the bracket.

Agreement of (a) and (b) on held-out photos, per wall (model/photometric, median): desk wall 0.99–1.00, ceiling
0.96, door-side wall (x = +2.2 m) 0.61–0.74 (model too dark: likely the unmodelled hallway spill or light along the
tube axis), wall opposite the desk 1.4–1.5 (model too bright). Typical: within ±25 % on the walls that matter.

### Illuminance (lux; const model → gather model)

| point | session A | session B |
|---|---|---|
| desk top under the lamp (horizontal) | 149 → 102 (lamp 87) | 119 → 139 |
| desk top 30 cm right of the lamp | 87 → 92 | 93 → 124 |
| desk top centre (in front of the monitor) | 69 → 91 | 88 → 119 |
| wall behind the desk, 1.2 m (vertical) | 42 → 27 | 50 → 38 |
| subject at 1.2 m, 0.95 m from the desk wall — face toward the desk wall | **75 → 104** | **98 → 135** |
| — face toward the room (back to the desk) | **41 → 18** | **43 → 21** |
| — face to the right (+x) / left (−x) | 66 → 80 / 41 → 18 | 83 → 105 / 44 → 21 |
| — top of head (horizontal) | 75 → 105 | 98 → 135 |
| indirect (ambient) part | 41 (const) / 22 (gather) | 43 / 33 |

Sources (absolute, scale with 0.75/ρ): tube **0.9–2.7 klm** across models and sessions (const A 0.9, const B 1.5,
gather 2.1–2.7) — consistent with an 18–20 W LED batten (~1.8–2 klm nominal). Desk lamp: the fit only sees
what reaches the walls (15–20 lm direct + a bounce of 5–60 lm); the wall next to it is clipped in every photo
(censored check: the fit sits right at the saturation lower bound) and the desk under it is glossy and cluttered,
so its downward flux is **not measured** — expect a few hundred lumens for this kind of lamp, i.e. a few
hundred lux in a small pool on the desk. Fairy lights: unmeasurable, ≈0 for faces and walls. Window at dusk:
1.4 cd/m² vs ~10 cd/m² on the lit walls ⇒ negligible at 17:44 and dark at 19:03.

## 3. Colour

iPhone AWB already neutralised the photos (Apple's estimate: 4 890–5 020 K in A; 3 400–5 080 K in B depending on
how much of the frame the lamp fills). AWB was undone per photo with a Bradford adaptation D65 → Planck(T_awb).

| estimate (AWB undone) | session A | session B |
|---|---|---|
| grey world (whole photo) | 3 580–4 120 K | 3 110–4 180 K |
| white patch (top 2 % unclipped) | 4 440–4 900 K | 3 140–4 700 K |
| matte wall mean | 4 100–4 420 K | 2 890–4 460 K |
| fit unmixing, room ambient (mixed light) | 3 910 K | 3 490 K |
| tube halo (wall 5–35 cm around the tube) | 4 720–5 080 K | not in frame |
| lamp halo (wall 10–45 cm around the head) | 3 190–3 300 K | 2 990–3 120 K |
| fit unmixing, tube / lamp | unresolved (A has too little lamp signal) | 6 680 K / 2 080 K |

Grey world is biased warm by the brown floor/desk; white patch picks the tube-lit areas; neither is "the"
room colour because the room is **mixed light**. The WB-independent number is the difference between the two
sources **inside one photo**: lamp halo − tube halo = **+91…+117 mired** (IMG_7280/7281/7285). Halos are mixtures,
so the true gap is larger (unmixing: ~330 mired). Best estimate: tube ≈ 5 500 K (4 700–6 700), lamp ≈ 2 700 K
(2 100–3 300), i.e. ≥ 1.5 stops of CTO apart. The off-white paint makes every absolute value a little warm.

## 4. Re-render check

`rerender_IMG_7280.jpg`, `rerender_IMG_7285.jpg`: photo | photo luminance | Lambertian render with per-point albedo
taken from the *other* photos | shading-only render (wall albedo) | log2 error map. Looked at.
- walls/ceiling, shading only: median |error| **0.12 EV** (7280), **0.20 EV** (7285, +0.14 bias);
- all pixels, albedo from other views: median |error| 0.20 / 0.27 EV, 76 % / 66 % of pixels within ±0.5 EV.
  Worst: glossy floor and wardrobe (view-dependent reflections), the moved purifier (reconstructed twice).
- The shading-only render is flatter than the photo: the lamp's bright patch on the wall and the light pooling
  under the tube are weaker in the model — consistent with the lamp being under-measured.
- Leave-one-view-out: numbers in the fit table above (per photo in `results.json → fits → loo`).

## Lighting for recording (practical)

- **Today the room is lit by one cool overhead-ish source and a warm practical.** The tube (2.18 m high, on the
  desk wall, above/right of the monitor) is the only real key: a person sitting at the desk facing the
  monitor gets ~75–135 lx on the face, from the front-right (~35° to the right) and ~37° above (top light, eye-socket shadows).
  The desk lamp points down: it lights the desk (a warm pool) and the wall behind it, but contributes ~0 to a
  face at 1.2 m. About half of all light is bounce (40 lx everywhere, very flat).
- **Backlight trap**: if you sit with your back to the desk wall and film from the room, the tube and the warm
  lamp glow are behind you; your face gets only the bounce (~20–45 lx) while the wall behind you gets
  27–50 lx plus the clipped lamp glow and tube in frame ⇒ face ~0.5–1 stop under the background and blown hot
  spots behind the head — a backlit look.
  Facing the desk wall (camera on the desk/monitor) is the lit direction (face 1.8–6× brighter than the back of the head).
- **Colour mismatch**: tube ~5 500 K vs lamp ~2 700 K (≥ 100 mired, probably ~300) in the same frame. On camera
  the lamp side of a face/wall goes orange when WB is set for the tube, and the tube side goes blue if WB is set
  for the lamp. Either switch the lamp off / out of frame for clean skin tones, or match them (CTO gel on the key,
  or set the lamp to its cool mode if it has one). After dusk there is no daylight to mix in (window 1.4 cd/m²
  at 17:44, dark at 19:03); in daytime the window would add a third, cool colour from the left.
- **The ring light is OFF in every photo** — it is already standing in the right place (right of the monitor,
  ring centre 1.61 m high, ~0.45 m in front of the desk wall). Turned on and set near 5 000–5 600 K it becomes a
  soft frontal key that matches the tube; then the lamp is the only warm source left (use it as a practical in
  the background, or switch it off).
- **Window**: on the left wall (x ≈ −2.85 m) in an alcove; framing toward −x (from the desk side looking at the
  balcony door) puts it in the background — at night it is a black/reflective rectangle, at dusk ~1.4 cd/m²
  (dark compared with the walls); by day it would be the brightest thing in frame and would backlight a subject
  standing in front of it.
- Expect ~40–50 lx of flat ambient anywhere in the room: at 1/50 s, f/1.6 the iPhone needs ISO 400–640 (what the
  photos used), i.e. visible noise in video. For clean footage you want ~300–500 lx on the face — the ring light
  at ~0.8–1 m would supply that.

## What limits accuracy

- iPhone JPEGs are tone-mapped (Smart HDR, local): luminance is only proportional to scene luminance up to a smooth,
  scene-dependent gain (±0.1 EV within a session measured here; +0.37 EV between sessions). Headroom is ~1 EV
  above the walls, so all emitters and the area around the lamp are clipped.
- Absolute lux/lumens need the wall albedo (assumed 0.75, 0.6–0.85).
- The light-transport model is a few analytic emitters + one indirect term on a Poisson mesh of a 13-photo
  reconstruction (moved objects appear twice, glossy floor/desk ignored). Direct vs indirect split differs by
  ~2× between the two indirect models; totals on the face differ by ~±30 %.
- Colour relies on Apple's undocumented MakerNote ColorTemperature (0x002D) for absolute CCT; within-photo
  ratios do not.
- The lamp output and the hallway spill are not measured.

## Ideas to tighten it (cheap)

Shoot one RAW/ProRAW (DNG) bracket of the desk wall with the lamp, and one photo of a white sheet of paper
(ρ ≈ 0.85–0.9) held at the subject position facing each direction; a $10 lux-meter app reading at the desk would
pin the absolute scale.
