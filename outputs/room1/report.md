# roomtwin verification report — data/room1

Generated 2026-11-30 18:57:48. Reference: MacBook Pro 14" lid 31.26 x 22.12 cm (aspect 1.4132). Plausibility numbers are reported, never tuned to.

## Lid corner annotation

Rough corners by eye, refined by straight-line fits to the 4 top-face edges (rounded corners ignored) and intersected. 'edge-def Δ' = corner shift if the strongest gradient is used instead of the first one from the lid interior (top face vs. bright rim on near edges) – a bound on edge-definition ambiguity.

| view | edge-fit RMS px (4 edges) | inlier frac | edge-def Δ px (4 corners) | notes |
|---|---|---|---|---|
| IMG_7280 | [0.253, 0.136, 0.276, 0.203] | [0.762, 1.0, 1.0, 1.0] | [0.0, 5.1, 4.9, 0.1] | leaf (blurry) points to near-left edge => front; ports (SD/TB/HDMI) on near-right edge => right side. Camera at front-right. |
| IMG_7281 | [0.399, 0.157, 0.408, 0.302] | [0.838, 0.797, 0.975, 0.956] | [0.0, 4.1, 3.8, 0.4] | ultrawide, logo unresolvable (lid ~250 px); same viewpoint family as IMG_7280 (desk behind lid), assigned identically. |
| IMG_7282 | [0.316, 0.311, 0.339, 0.441] | [0.856, 0.994, 0.775, 0.819] | [0.1, 6.6, 5.7, 0.4] | leaf points image-left => front = left edge; SD/TB/HDMI ports visible on near (bottom) edge => right side. Camera on the right side. |
| IMG_7283 | [0.223, 0.668, 0.365, 0.259] | [1.0, 0.775, 0.744, 1.0] | [5.9, 4.6, 4.3, 0.1] | leaf clearly points image-right => front = far-right edge; round headphone jack on near edge => left side. Camera at hinge-left. |
| IMG_7284 | [0.365, 0.396, 0.529, 0.293] | [0.969, 0.988, 0.594, 1.0] | [0.0, 0.0, 0.1, 0.1] | leaf clearly points down-right => front = right edge. Camera at front-left (looks at mattress = hinge-right). |
| IMG_7285 | [0.34, 0.148, 0.291, 0.233] | [0.836, 1.0, 0.863, 1.0] | [0.0, 0.0, 0.1, 0.1] | leaf clearly points down => front = bottom (near) edge. Camera at front-right, above. |

## Independent per-image PnP on the lid (no reconstruction)

| view | reproj RMS px | dist to lid m | cam height above lid m | free-focal f/EXIF | MC ±1px: pos cm / rot ° | f ±3%: pos cm | edge-definition alt: pos cm |
|---|---|---|---|---|---|---|---|
| IMG_7280 | 0.42 | 2.335 | 1.067 | 1.053 (±7.5%/px) | 0.95 / 0.23 | 6.55 | 2.07 |
| IMG_7281 | 0.27 | 2.423 | 1.111 | 1.028 (±20.1%/px) | 2.66 / 0.62 | 6.67 | 4.71 |
| IMG_7282 | 0.90 | 1.680 | 0.935 | 1.029 (±1.6%/px) | 0.48 / 0.17 | 4.05 | 1.16 |
| IMG_7283 | 1.51 | 1.176 | 0.745 | 1.006 (±1.5%/px) | 0.29 / 0.14 | 3.44 | 0.71 |
| IMG_7284 | 2.20 | 1.107 | 0.792 | 1.037 (±0.9%/px) | 0.27 / 0.14 | 2.89 | 0.01 |
| IMG_7285 | 0.34 | 2.037 | 1.596 | 0.989 (±2.1%/px) | 0.97 / 0.27 | 5.02 | 0.03 |

## Summary

| method | native metric | views | MacBook scale | s_w vs s_d | native/MacBook | lid aspect err | scale σ 1px / edge-def | planarity | corner reproj med/max px | cam rot ° med/max | cam pos cm med/max | anchored pos cm med | cam-Sim3 vs lid scale | LOO max Δscale | depth-map scale vs MacBook | lid→floor m | ceiling m | floor RMS cm | wall Manhattan dev ° | door width m | plank width m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| colmap | no | 6 | 0.3367 | -0.32% | – | +0.32% | 0.05% / -0.30% | 0.0001 | 11.2/27.6 | 0.60/1.13 | 2.7/6.9 | 3.3 | +0.06% | +0.26% | – | 0.494 | >2.25 (no plane) | 0.69 | – | 0.729 | 0.183 |
| mapanything | yes | 6 | 1.1072 | -0.36% | 0.903 | +0.36% | 0.05% / -0.30% | 0.0016 | 86.6/218.2 | 2.95/3.33 | 12.7/29.0 | 13.5 | -13.36% | +2.07% | -8.4% | 0.611 | 3.526 | 2.23 | 1.9 | 0.775 | 0.202 |
| mapanything_K | yes | 6 | 1.0494 | +0.27% | 0.953 | -0.27% | 0.05% / -0.30% | 0.0009 | 43.5/131.7 | 2.38/2.66 | 11.2/29.5 | 7.0 | -8.18% | +1.21% | -3.0% | 0.563 | 3.334 | 1.83 | 2.3 | 0.763 | 0.193 |
| mast3r | no (quasi) | 6 | 0.9797 | -0.46% | 1.021 | +0.46% | 0.05% / -0.30% | 0.0002 | 6.6/12.1 | 0.40/0.67 | 1.3/2.4 | 2.1 | -0.83% | +0.23% | -1.2% | 0.489 | 2.859 | 1.37 | 2.0 | 0.759 | 0.182 |
| vggt | no | 6 | 2.9423 | +0.71% | – | -0.70% | 0.05% / -0.29% | 0.0013 | 32.0/109.0 | 1.34/2.55 | 2.5/3.9 | 6.6 | +2.23% | +1.01% | +2.0% | 0.476 | >2.70 (no plane) | 1.64 | 3.5 | 0.778 | 0.180 |

Column notes: *MacBook scale* = metres per recon unit from a Sim3 fit of the rigid lid model to the triangulated corners; *s_w vs s_d* = width-derived vs depth-derived scale; *native/MacBook* = 1/scale for methods claiming metres (1.000 = perfect native metric); *cam rot/pos* = per-camera error after Sim3-aligning recon camera centres to PnP centres; *anchored* = recon cameras put in the triangulated-lid frame with no camera fitting; *depth-map scale* = PnP metric depth of lid pixels / method depth (after MacBook scaling should be ~0%).

### colmap

- corner reprojection px per view: IMG_7280: [5.1, 4.5, 3.7, 10.2], IMG_7281: [1.7, 1.8, 2.1, 1.5], IMG_7282: [17.3, 19.6, 26.5, 27.6], IMG_7283: [12.4, 4.1, 7.2, 17.1], IMG_7284: [16.1, 14.9, 22.0, 23.6], IMG_7285: [6.8, 12.1, 12.3, 9.1]
- lid corner angles °: [89.65, 90.37, 89.3, 90.68]; Sim3 residual mm: [0.8, 0.6, 1.1, 1.3]
- leave-one-out scale change %: IMG_7280: +0.03, IMG_7281: -0.00, IMG_7282: -0.13, IMG_7283: -0.18, IMG_7284: -0.03, IMG_7285: +0.26
- cameras vs PnP (Sim3 rot°/pos cm | anchored rot°/pos cm): IMG_7280: 0.34/3.6 | 0.62/4.2, IMG_7281: 0.17/6.9 | 0.56/7.1, IMG_7282: 0.47/2.3 | 0.98/3.9, IMG_7283: 1.13/1.4 | 0.68/1.0, IMG_7284: 1.02/1.2 | 0.82/1.8, IMG_7285: 0.73/3.1 | 0.27/2.7
- floor: RMS 0.69 cm (±5 cm band), lid tilt vs floor 0.41°
- ceiling: NOT found (no points above 1.8 m); highest reconstructed point (p99.9) 2.25 m = lower bound
- vertical planes (frac, extent h×v m, wall-like): 0.19, 0.5×1.4, n; 0.13, 2.1×1.3, MAIN
- main-wall pair angles °: 
- landmarks: door_opening_width_floor = 0.729 m (expected [0.75, 1.0]); plank_width_a = 0.183 m (expected [0.12, 0.25]); plank_width_b = 0.183 m (expected [0.12, 0.25]); plank_width_c = 0.181 m (expected [0.12, 0.25])
- **tape-measure ground truth**: purifier_top_plus_lid: pred 0.494 vs true 0.4855 (+1.7%); desk_top_height_back_right: pred 0.808 vs true 0.735 (+10.0%); desk_top_height_front_right: pred 0.769 vs true 0.735 (+4.6%)

### mapanything

- depth map vs PnP at lid pixels (PnP z / method z, per view): IMG_7280: 0.9718 (holes/outliers 0%), IMG_7281: 0.8602 (holes/outliers 0%), IMG_7282: 1.1285 (holes/outliers 0%), IMG_7283: 1.0203 (holes/outliers 0%), IMG_7284: 1.0591 (holes/outliers 0%), IMG_7285: 1.0074 (holes/outliers 0%)  -> native depth error -1.4%
- corner reprojection px per view: IMG_7280: [43.5, 47.5, 39.0, 31.1], IMG_7281: [58.7, 72.8, 90.4, 85.7], IMG_7282: [155.1, 186.2, 218.2, 192.6], IMG_7283: [83.8, 63.5, 72.4, 93.5], IMG_7284: [83.5, 86.1, 99.6, 87.1], IMG_7285: [112.5, 124.8, 115.2, 104.9]
- lid corner angles °: [88.64, 91.24, 88.39, 91.72]; Sim3 residual mm: [2.3, 2.1, 2.6, 2.9]
- leave-one-out scale change %: IMG_7280: +0.03, IMG_7281: +0.15, IMG_7282: +1.35, IMG_7283: +0.03, IMG_7284: -2.07, IMG_7285: -0.57
- cameras vs PnP (Sim3 rot°/pos cm | anchored rot°/pos cm): IMG_7280: 3.23/6.9 | 1.98/28.1, IMG_7281: 2.90/29.0 | 2.02/69.8, IMG_7282: 2.77/25.1 | 1.88/12.9, IMG_7283: 3.33/8.3 | 1.33/5.6, IMG_7284: 2.68/12.4 | 1.82/2.7, IMG_7285: 2.99/13.1 | 2.07/14.2
- floor: RMS 2.23 cm (±5 cm band), lid tilt vs floor 1.45°
- ceiling: 3.526 m (p10–p90 3.430–3.559), 25238 inliers, 15.7 m² covered, tilt vs floor 3.5°
- vertical planes (frac, extent h×v m, wall-like): 0.10, 4.9×3.0, MAIN; 0.09, 4.0×2.7, MAIN; 0.07, 4.7×1.7, MAIN; 0.07, 4.8×3.0, MAIN; 0.05, 5.9×3.0, Y
- main-wall pair angles °: 0-1: 89.3, 0-2: 88.1, 0-3: 0.2 (sep 0.05 m), 1-2: 1.2 (sep 4.11 m), 1-3: 89.5, 2-3: 88.4
- landmarks: door_opening_width_floor = 0.775 m (expected [0.75, 1.0]); plank_width_a = 0.199 m (expected [0.12, 0.25]); plank_width_b = 0.205 m (expected [0.12, 0.25]); plank_width_c = 0.202 m (expected [0.12, 0.25])
- **tape-measure ground truth**: purifier_top_plus_lid: pred 0.611 vs true 0.4855 (+26.0%); desk_top_height_back_right: pred 0.920 vs true 0.735 (+25.2%); desk_top_height_front_right: pred 0.869 vs true 0.735 (+18.2%)

### mapanything_K

- depth map vs PnP at lid pixels (PnP z / method z, per view): IMG_7280: 1.0160 (holes/outliers 0%), IMG_7281: 0.8622 (holes/outliers 0%), IMG_7282: 1.0963 (holes/outliers 0%), IMG_7283: 1.0207 (holes/outliers 0%), IMG_7284: 1.0539 (holes/outliers 0%), IMG_7285: 1.0128 (holes/outliers 0%)  -> native depth error -1.8%
- corner reprojection px per view: IMG_7280: [25.2, 39.2, 35.8, 39.1], IMG_7281: [44.7, 57.9, 70.0, 65.1], IMG_7282: [101.6, 124.0, 131.7, 121.7], IMG_7283: [31.4, 31.3, 36.6, 42.4], IMG_7284: [58.8, 71.5, 86.6, 78.1], IMG_7285: [29.5, 40.1, 27.5, 34.4]
- lid corner angles °: [88.25, 91.61, 87.94, 92.2]; Sim3 residual mm: [2.7, 2.7, 3.3, 3.5]
- leave-one-out scale change %: IMG_7280: +0.35, IMG_7281: +0.12, IMG_7282: -0.75, IMG_7283: +0.15, IMG_7284: -1.21, IMG_7285: +0.31
- cameras vs PnP (Sim3 rot°/pos cm | anchored rot°/pos cm): IMG_7280: 2.51/12.5 | 1.12/7.3, IMG_7281: 2.26/29.5 | 1.28/53.3, IMG_7282: 2.12/20.1 | 0.98/10.8, IMG_7283: 2.66/7.3 | 0.62/1.5, IMG_7284: 2.05/9.9 | 1.33/4.1, IMG_7285: 2.51/9.7 | 1.16/6.7
- floor: RMS 1.83 cm (±5 cm band), lid tilt vs floor 0.33°
- ceiling: 3.334 m (p10–p90 3.264–3.358), 24752 inliers, 13.9 m² covered, tilt vs floor 2.6°
- vertical planes (frac, extent h×v m, wall-like): 0.15, 3.9×2.8, MAIN; 0.10, 3.7×2.6, MAIN; 0.09, 3.0×1.7, MAIN; 0.08, 4.5×2.8, MAIN; 0.06, 5.6×2.6, Y
- main-wall pair angles °: 0-1: 88.6, 0-2: 89.9, 0-3: 2.1 (sep 0.00 m), 1-2: 1.6 (sep 3.90 m), 1-3: 89.3, 2-3: 87.7
- landmarks: door_opening_width_floor = 0.763 m (expected [0.75, 1.0]); plank_width_a = 0.192 m (expected [0.12, 0.25]); plank_width_b = 0.194 m (expected [0.12, 0.25]); plank_width_c = 0.192 m (expected [0.12, 0.25])
- **tape-measure ground truth**: purifier_top_plus_lid: pred 0.563 vs true 0.4855 (+15.9%); desk_top_height_back_right: pred 0.874 vs true 0.735 (+19.0%); desk_top_height_front_right: pred 0.822 vs true 0.735 (+11.9%)

### mast3r

- depth map vs PnP at lid pixels (PnP z / method z, per view): IMG_7280: 0.9696 (holes/outliers 0%), IMG_7281: 0.9523 (holes/outliers 0%), IMG_7282: 0.9761 (holes/outliers 3%), IMG_7283: 0.9661 (holes/outliers 41%), IMG_7284: 0.9682 (holes/outliers 43%), IMG_7285: 0.9669 (holes/outliers 0%)  -> native depth error +3.4%
- corner reprojection px per view: IMG_7280: [5.2, 5.5, 3.8, 6.7], IMG_7281: [4.0, 5.1, 6.8, 6.6], IMG_7282: [9.5, 2.7, 2.0, 9.6], IMG_7283: [10.2, 12.1, 9.2, 6.3], IMG_7284: [7.8, 7.5, 7.2, 10.5], IMG_7285: [4.0, 8.6, 4.9, 3.3]
- lid corner angles °: [89.84, 89.98, 89.78, 90.4]; Sim3 residual mm: [0.8, 0.3, 0.4, 0.9]
- leave-one-out scale change %: IMG_7280: +0.04, IMG_7281: +0.01, IMG_7282: -0.09, IMG_7283: -0.23, IMG_7284: +0.08, IMG_7285: +0.16
- cameras vs PnP (Sim3 rot°/pos cm | anchored rot°/pos cm): IMG_7280: 0.42/0.3 | 0.41/2.4, IMG_7281: 0.67/2.4 | 0.48/4.3, IMG_7282: 0.50/2.1 | 0.66/1.8, IMG_7283: 0.37/1.3 | 0.37/1.3, IMG_7284: 0.16/1.2 | 0.58/1.2, IMG_7285: 0.35/1.2 | 0.39/2.6
- floor: RMS 1.37 cm (±5 cm band), lid tilt vs floor 0.92°
- ceiling: 2.859 m (p10–p90 2.838–2.874), 16338 inliers, 5.8 m² covered, tilt vs floor 1.3°
- vertical planes (frac, extent h×v m, wall-like): 0.20, 4.2×2.3, MAIN; 0.11, 3.2×2.3, MAIN; 0.09, 3.4×1.5, MAIN; 0.09, 5.1×2.2, MAIN; 0.04, 4.1×2.3, Y
- main-wall pair angles °: 0-1: 89.4, 0-2: 88.7, 0-3: 2.0 (sep 3.21 m), 1-2: 0.7 (sep 3.50 m), 1-3: 88.6, 2-3: 89.3
- landmarks: door_opening_width_floor = 0.759 m (expected [0.75, 1.0]); plank_width_a = 0.183 m (expected [0.12, 0.25]); plank_width_b = 0.182 m (expected [0.12, 0.25]); plank_width_c = 0.180 m (expected [0.12, 0.25])
- **tape-measure ground truth**: purifier_top_plus_lid: pred 0.489 vs true 0.4855 (+0.7%); desk_top_height_back_right: pred 0.798 vs true 0.735 (+8.6%); desk_top_height_front_right: pred 0.759 vs true 0.735 (+3.2%)

### vggt

- depth map vs PnP at lid pixels (PnP z / method z, per view): IMG_7280: 2.9534 (holes/outliers 0%), IMG_7281: 2.9304 (holes/outliers 1%), IMG_7282: 2.9870 (holes/outliers 0%), IMG_7283: 3.1909 (holes/outliers 0%), IMG_7284: 3.0129 (holes/outliers 0%), IMG_7285: 3.0621 (holes/outliers 0%)
- corner reprojection px per view: IMG_7280: [24.3, 39.5, 32.6, 17.9], IMG_7281: [4.6, 10.8, 8.3, 3.0], IMG_7282: [16.2, 27.2, 3.4, 2.7], IMG_7283: [91.5, 109.0, 84.2, 74.7], IMG_7284: [64.7, 53.1, 45.9, 51.8], IMG_7285: [32.2, 46.4, 31.8, 20.4]
- lid corner angles °: [90.76, 89.42, 90.58, 89.25]; Sim3 residual mm: [1.5, 1.3, 1.2, 1.4]
- leave-one-out scale change %: IMG_7280: -0.25, IMG_7281: -0.03, IMG_7282: -0.45, IMG_7283: +1.01, IMG_7284: +0.60, IMG_7285: -0.39
- cameras vs PnP (Sim3 rot°/pos cm | anchored rot°/pos cm): IMG_7280: 1.38/3.9 | 0.97/6.2, IMG_7281: 0.68/2.7 | 1.76/11.3, IMG_7282: 1.94/2.1 | 0.98/5.2, IMG_7283: 1.05/2.4 | 1.86/7.0, IMG_7284: 2.55/2.4 | 0.58/0.6, IMG_7285: 1.29/2.6 | 1.24/8.2
- floor: RMS 1.64 cm (±5 cm band), lid tilt vs floor 2.26°
- ceiling: NOT found (no horizontal plane above 1.8 m with <5% points above it and >1.5 m2 coverage); highest reconstructed point (p99.9) 2.70 m = lower bound
- vertical planes (frac, extent h×v m, wall-like): 0.17, 2.3×1.4, MAIN; 0.10, 3.6×2.4, MAIN; 0.09, 3.1×1.7, MAIN; 0.08, 4.3×1.9, MAIN; 0.06, 3.0×1.6, Y
- main-wall pair angles °: 0-1: 86.5, 0-2: 2.4 (sep 3.22 m), 0-3: 89.5, 1-2: 88.9, 1-3: 3.1 (sep 3.00 m), 2-3: 88.0
- landmarks: door_opening_width_floor = 0.778 m (expected [0.75, 1.0]); plank_width_a = 0.188 m (expected [0.12, 0.25]); plank_width_b = 0.176 m (expected [0.12, 0.25]); plank_width_c = 0.174 m (expected [0.12, 0.25])
- **tape-measure ground truth**: purifier_top_plus_lid: pred 0.476 vs true 0.4855 (-2.0%); desk_top_height_back_right: pred 0.761 vs true 0.735 (+3.5%); desk_top_height_front_right: pred 0.728 vs true 0.735 (-0.9%)

## Cross-method

- MacBook-scaled ceiling heights: {'colmap': None, 'mapanything': 3.5262710619224493, 'mapanything_K': 3.3340004855814485, 'mast3r': 2.8593249837237185, 'vggt': None}
- MacBook-scaled lid heights above floor: {'colmap': 0.49369476434731596, 'mapanything': 0.611489915544688, 'mapanything_K': 0.5628980950614086, 'mast3r': 0.48902851190130064, 'vggt': 0.47596151791552277}
- camera-centre spread across methods after metric alignment (cm, per view, max pairwise): {'IMG_7280': 38.4, 'IMG_7281': 85.5, 'IMG_7282': 18.8, 'IMG_7283': 14.4, 'IMG_7284': 13.7, 'IMG_7285': 32.8}
- median distance of each method's metric cameras from the cross-method median camera (cm): {'colmap': 2.7, 'mapanything': 17.6, 'mapanything_K': 7.1, 'mast3r': 2.1, 'vggt': 7.9}
- MacBook scales (metres per recon unit): {'colmap': 0.3367080502281197, 'mapanything': 1.1072248834650453, 'mapanything_K': 1.0494452222468162, 'mast3r': 0.9796800173868898, 'vggt': 2.9422702239502274}

## Flags

- colmap: lid corner reprojection up to 27.6 full-res px with the recon's cameras (flag threshold 10 px = max(10, 2 working-res px))
- mapanything: lid corner reprojection up to 218.2 full-res px with the recon's cameras (flag threshold 22 px = max(10, 2 working-res px))
- mapanything: camera rotation disagrees with PnP by up to 3.3°
- mapanything: camera position disagrees with PnP by up to 29 cm
- mapanything: camera-Sim3 scale vs lid scale differ by -13.4%
- mapanything: depth-map scale at the lid differs from the MacBook scale by -8.4%
- mapanything: leave-one-view-out scale changes up to 2.1%
- mapanything: native metric scale off from MacBook scale by -9.7%
- mapanything_K: lid corner reprojection up to 131.7 full-res px with the recon's cameras (flag threshold 22 px = max(10, 2 working-res px))
- mapanything_K: camera position disagrees with PnP by up to 30 cm
- mapanything_K: camera-Sim3 scale vs lid scale differ by -8.2%
- mast3r: depth map on the lid has >10%-off pixels (holes / patch artefacts) in IMG_7283 41%, IMG_7284 43%
- vggt: lid corner reprojection up to 109.0 full-res px with the recon's cameras (flag threshold 22 px = max(10, 2 working-res px))
