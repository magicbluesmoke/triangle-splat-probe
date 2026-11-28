# triangle-splat-probe

[![tests](https://github.com/magicbluesmoke/triangle-splat-probe/actions/workflows/tests.yml/badge.svg)](https://github.com/magicbluesmoke/triangle-splat-probe/actions/workflows/tests.yml)

A measured probe of **shaded triangle splatting**: can a triangle-splat scene be lit by a
normal renderer's lights, and can its per-face albedo be separated from the illumination it
was captured under?

Nine experiments (F0-F9) against the Triangle Splatting authors' own exports, each with a
stated gate, a tracked JSON report in `evidence/`, and a sha256 manifest. Short answer:

- **The albedo solve relights.** F1 passes all four gate checks: 32.36 dB held-out relight
  against 32.10 dB novel-view, albedo RMSE 0.011, normal error 0.5 deg.
- **Nobody can pick the prior strength from data alone.** Every data-only selector tested is
  maximised by over-smoothing: held-out residual and half-split stability both run to the grid
  edge (F7/F8). What ships is a stated smoothing length in metres, not a selector.
- **A second lighting condition is worth 11% of the albedo error without a prior and 3-5%
  with one**, because 83% of the capture is unobserved by either rig (F9). Coverage binds, not
  light count.
- **The analytic per-frame path is 3.7-48x over a 3 ms 1080p budget** and a shadow map caps
  the penumbra at 25.6 dB against a 30 dB gate; bias, map size, tap count and PCSS all move it
  by < 0.01 (F5/F6). Static lighting wants baked or ray-traced irradiance, not per-frame
  analytic shading.

Every claim above is a number in `evidence/*.json`, hashed in `evidence/MANIFEST.json`, with
the command that produced it under `Run`. The README records the failures as carefully as the
passes, including one table that was withdrawn because it could not be reproduced.
`pytest -q` is green (142 tests; 7 of them skip on a checkout without the captures,
which is what a public clone gets) and `scripts/smoke.sh` prints `SMOKE OK`.

**Scope and its weakest point.** One capture (the Room export, 973,048 faces) plus synthetic
classes; no engine integration. The capture-scale albedo ground truth is an authored
8-cluster paint, not a measured albedo — a piecewise-constant GT favours a smoothing prior, so
the prior's share of the credit in F2/F9 is an upper bound. That is stated in `Known gaps` and
it is the first thing a reviewer should attack.

**Data.** `data/` and `out/` are gitignored: the Room and Garden exports belong to the
Triangle Splatting authors and are not redistributed here. Every number in `evidence/` is
checkable from the diff alone; re-deriving one needs those exports, Blender 4.5 LTS and (for
F6) a Vulkan GPU.

**License.** MIT for the code; CC BY 4.0 for the prose and the JSON reports. Cite with
`CITATION.cff`.

Everything else (LOD, streaming, OIT, engine plugins, animation) is deliberately out of scope.

The experiment plan behind the numbering was a private design note and is not part of this
repository; each section below states its own gate, so nothing depends on it.

## Why Blender

- Renders headless with no display server and no sudo: `blender --background --python ...`.
- Fully scriptable in Python — the whole experiment is driven from scripts, no GUI steps.
- Produces ground-truth albedo and normal passes, which is what makes the F1 probe measurable.
- Cycles handles millions of triangles and gives real shadows, so F0's facet test is honest.
- Godot was rejected: rendering requires a display context (Xvfb absent) and its headless mode
  disables rendering. It stays an option for a later frame-time pass.

## Experiments

### F0 — Lit soup (3 days)

Input: a Triangle Splatting export (`COFF`: per-face RGB, 3 indices per face) or any triangle soup.
Steps: import → per-corner colours as albedo → opaque Principled material → one key + one fill
light → renders at 1080p from 3 viewpoints plus a 10 s camera path.

Question: does the soup read as a surface, or as floating faceted shards?
Fail signature: strong faceting, cracks between triangles, silhouettes made of separate plates.

Note: F0 with an original COFF tests *geometry plausibility only*. Its colours are baked radiance,
not albedo, so it cannot test relighting.

### F1 — Fixed-topology relight probe (2-3 weeks)

Pipeline:

1. `build_synthetic.py` — Blender scene, 7 materials with known albedo/roughness, 24 camera views,
   two light rigs A (training) and B (held out), ground-truth albedo and normal renders.
2. Train per-triangle albedo + roughness (no view-dependent colour, no SH) against rig A only.
3. Render novel views under A and relit views under B; compare with ground truth.

Pass criteria:

| Metric | Threshold |
|---|---|
| relight PSNR(B) vs novel-view PSNR(A) | within 3 dB, and >= 0.9x |
| albedo RMSE vs ground truth | < 0.05 |
| median normal angular error | < 15 deg |

Fail signature: relight PSNR collapses while novel-view PSNR holds — that is baked lighting in the
albedo, and it is the failure mode that would sink the whole idea.

## Status (2026-11-28)

Scaffold is built and the pipeline is verified end to end on this host (Blender 4.5.16 LTS,
Cycles CPU, no display server). What exists and runs:

| Piece | State | Evidence |
|---|---|---|
| COFF/OFF -> npz handoff + OBJ export | working, tested | `tsp.off_io selftest`, 800 verts / 400 faces round-trip |
| F0 lit soup render (beauty/albedo/normal) | working | 2 views rendered, quantitative report generated |
| F0 quantitative analyzer | working | N·L correlation 0.71, fitted light within 24 deg of the key |
| F1 GT sets: 24 views, 2 rigs | working | canonical `data/gt24_flat` (soup, spec 0, direct-only); reference `gt24_lambert` (smooth); stress `gt24` (spec 0.5) |
| F1 CPU rasteriser (geometry pass) | working, 8 tests | 24/24 views; albedo PSNR 34.4-55.4 dB, normal error 0.5 deg median |
| Embree geometry backend (capture scale) | working, 13 tests | 24/24 views match scanline (worst 3 px); Room 973k faces 20.4 -> 1.7 s/view |
| F1 shading pass (soft shadows, face normals) | working, 20 tests | ray-sampled sun shadows on `gt24_flat`: rig A 32.10 dB median (min 29.51), rig B 31.14 held out (min 29.13) |
| F1 albedo solve + low-evidence prior | working, 14 tests | on `gt24_flat`: median face error 9.8% -> 3.2%, weak-190 92.4% -> 3.3%, held-out relight 32.36 dB (6 views), lambda_rel 1000 |
| Geometric prune + coverage metrics | working, 19 tests | `tsp.prune` CLI, `scripts/analyze_coverage.py` |
| F2 capture rigs + direct-only GT renderer | working, 5 tests | 16-view ring inside the Room capture; 32 GT views in 39 s |
| F2 albedo solve at capture scale | working, 3 tests | Room: 16.9% of faces observed; held-out rig 26.91 dB median (min 23.81) |
| F3 two-condition albedo (`tsp.two_light`) | working, 3 tests | gt24_flat: second condition cuts error 24% without the prior, 0% with it |
| F4 shading outliers (`tsp.two_light` robust) | working, 6 tests | 5% of faces corrupted in one rig: K=3 cuts their error 2.6x, K=2 cannot at all |
| F5 frame cost (`scripts/f5_frametime.py`) | measured | 973k faces: 4.9 s/frame sun at 640x480, 35.7 s two-point at 1080p |
| F6 GPU frame cost (`scripts/f6_gpu_probe.py`) | measured | Room 973k: 11.1 ms sun-only, 50.2 ms 3x3 PCF, 142.8 ms PCSS at 640x480 |
| F6 GPU channel match (`scripts/f6_validate.py`) | gate fails, named | N.L exact (corr 1.0000); penumbra MAE 0.102 puts v000/v022 at 25.6/25.8 dB, v006/v014 pass |
| F7 Garden pre-check (`scripts/build_garden_f7.py`) | blocked, measured | model 16.1 dB rig A / 7.5 dB rig B vs the Garden's own render; sun reaches 1.6% of faces |
| F7 second/third class (`--class hall|gallery`) | **solve transfers** | hall 2.50% / 30.93 dB, gallery 5.43% / 32.30 dB (room 3.18% / 32.36); lambda rule fails on all three coverages |
| F8 lambda parameterisation (`--smoothing-length`, `--class atrium`) | **replaced, bounded** | two data-only selectors fail; `L=2 m` predicts 210.5 exactly on a class it never saw, costs 30% p90 there |
| F9 two conditions at capture scale (`data/f9_twolight`) | **answered** | authored 8-cluster albedo on the Room soup: prior-free gain 11% (0.934 -> 0.828), with prior 2.7-4.5%; rig B alone reconstructs nothing |
| Metrics + verdict gate | working | `tsp.metrics.relight_verdict`, `pytest -q` green (142 tests) |
| Smoke harness with regression guards | working | `./scripts/smoke.sh` -> SMOKE OK, includes raster validation |

### Where the numbers live

`out/` is 1.8 GB of renders, caches and scratch sweeps and stays gitignored. The small
reports that the claims above cite are copied into `evidence/` by
`scripts/collect_evidence.py`, together with `evidence/MANIFEST.json` (source path, size, sha256,
commit). `evidence/` is tracked, so a checkout carries the data behind "rig A 32.10 dB"
instead of only the sentence, and a change in shading shows up as a JSON diff in the same commit.

The allowlist in the script is explicit and must stay explicit: a name is added only when a
README claim cites it and removed when the claim goes. A glob or a git hook would slowly turn
scratch reports into authoritative-looking history, which is the failure this repo has already
hit twice. `tests/test_evidence.py` verifies the manifest hashes (so an edited number cannot
survive a test run) and that the verdict, the 48-row validation table and the albedo report still
agree with each other.

Measured on the synthetic set (640x480, 64 samples, Cycles CPU):

```
rig A vs rig B         10.33 dB   -> the two lighting conditions are genuinely different
beauty vs albedo       13.39 dB   -> lighting is visible, not baked into the colour
F0 N·L correlation      0.71      -> shading follows surface orientation
F0 fitted light error   ~24 deg   -> recovered from the render alone; offset is the fill light
F0 object coverage      20-23%    -> framable, not a speck
F0 clipping             0.0       -> after fixing the 800 W key light down to 120 W
```

Three bugs the smoke run caught, now guarded by assertions in `scripts/smoke.sh`:

1. Flat-pass materials leaked into the next view's beauty render (view 2 rendered as emission).
2. The normal pass silently aliased the albedo pass because the material lookup ran on already
   renamed slots.
3. The synthetic set had a ceiling above the sun and a front wall in front of the camera, so the
   "lit" renders were unlit noise.

## External assets (authors' Triangle Splatting exports)

Public Google Drive folder: `https://drive.google.com/drive/folders/1_TMXEFTdEACpHHvsmc5UeZMM-cMgJ3xW`
(`Triangle_game_engine`). The folder listing is JS-only, so the file IDs were read out of the page's
embedded `_DRIVE_ivd` blob; no login is needed, only gdown for the large-file confirm token.

| File | Drive ID | Size | sha256 | Triangles |
|---|---|---|---|---|
| room.off | `1aYnt1fzLa_A0VCVUMj-7MB2hO50v9U5e` | 193.6 MB | `ad5ee2af13e45ff4a2e42dc51ac5b213bcf965cc9ccbc650be64da438414ec92` | 973,048 |
| garden.off | `1k5jySTQQ9iLnVhDieNqI-Z_Tqun550bY` | 328.1 MB | `ca0e03c02a2caefb8b567460ca654634fb6708161e0d73a835887ce3a82f4c3e` | 1,649,086 |

Direct download: `https://drive.google.com/uc?export=download&id=<ID>` (gdown handles the confirm
redirect). Both are `COFF` with per-face RGBA and counts on the header line.

```bash
.venv/bin/gdown 1aYnt1fzLa_A0VCVUMj-7MB2hO50v9U5e -O data/external/room.off
.venv/bin/python -m tsp.off_io convert data/external/room.off data/external/room.npz
.venv/bin/python -m tsp.off_io convert data/external/garden.off data/external/garden.npz
```

### First real-data F0 result (Room, 973k triangles, opaque, two lights)

Framed from the 2-98th percentile of the vertices: the raw AABB is 153 units wide but the room is
only ~19 units across, i.e. the export carries long-range floaters that alone would mis-frame any
naive camera fit.

```
robust centre [0.35, 2.76, -2.06]  radius 9.49   (AABB spans -64..89)
shade_gain      1.06 / 0.79       (luminance variation present)
N·L correlation 0.25 / 0.33       (weak: the exported per-face colour already carries the capture lighting)
surface         recognisable room, visibly faceted, holey at boundaries, floaters at the frame edge
```

Verdict so far: the raw COFF is **not** game-ready opaque geometry, which is exactly what the
Triangle Splatting+ paper reports. Their remedy is a `train_game_engine.py` pass that prunes
low-opacity triangles and adds an opacity loss — opacity does not survive the COFF export, so the
only prune available here is geometric. That was done next; see below.

### Geometric pruning: does debris explain the facets and holes?

No. Implemented in `src/tsp/prune.py`, measured with `scripts/analyze_coverage.py`.

**First finding: the export is an unindexed soup.** Room is 973,048 faces over 2,919,144 vertices
-- exactly 3 per face -- and **no position repeats at 1e-6, 1e-5 or 1e-4**. Index-space
connectivity therefore reports 973,048 components and 100% boundary edges for any mesh; that is an
artefact of the writer, not geometry. Connectivity has to be welded geometrically. At `--weld-tol
0.01` (12% of the 0.083 median edge) Room welds to 653,718 vertices, 257,776 components, largest
component 62.6% of faces but only 5.6% of surface area.

**Second finding: face-count and area disagree, and area is the honest one.** Measured on Room:

- faces farther than 2x the robust radius: 1.31% of faces but **78.9% of surface area** -- these
  are huge long-range triangles, not specks. Distance-based floater culling would gut the model.
- components with <2 faces: **92.1% of surface area** at tol 0.01. "Drop isolated components by
  face count" deletes the surface, not the debris.

So the only defensible geometric rules are area-weighted: drop degenerate triangles, drop the
smallest N% by area, and keep components until an area coverage target is reached.

| Variant | Faces removed | Area kept | Coverage v0/v1 | Hole frac v0/v1 | Norm median v0/v1 | Sharp edges v0/v1 | Beauty PSNR |
|---|---|---|---|---|---|---|---|
| Room raw | -- | 100% | 0.7200 / 0.6225 | 0.62% / 0.86% | 1.71 / 1.63 deg | 4.27% / 1.21% | -- |
| Room mild (1%, 99.99% area) | 15,538 (1.6%) | 99.985% | unchanged | unchanged | unchanged | unchanged | 58.1 / 58.2 dB |
| Room aggressive (5%, 99.9% area) | 71,059 (7.3%) | 99.859% | 0.7199 / 0.6224 | 0.62% / 0.87% | 1.70 / 1.62 | 4.26% / 1.22% | 44.7 / 45.7 dB |
| Garden raw | -- | 100% | 0.8148 / 0.8942 | 2.19% / 0.82% | 7.69 / 3.60 | 8.99% / 0.65% | -- |
| Garden mild | 19,781 (1.2%) | 99.975% | unchanged | unchanged | unchanged | unchanged | 51.8 / 67.8 dB |

`hole_frac` is the background enclosed by the silhouette divided by the filled silhouette, from an
RGBA coverage pass. `sharp edges` is the fraction of covered pixels whose normal jumps >30 deg to a
neighbour; that is the faceting signal.

**Conclusion:** removing 1.2-7.3% of triangles (0.02-0.14% of area) changes every facet and hole
metric by less than 0.2%, and the renders are 44-68 dB PSNR / SSIM >= 0.997. Debris is not the
cause of either failure signature. The faceting comes from the splat representation and its baked
per-face radiance; the holes are genuine coverage gaps in the captured surface plus the ragged
boundary of an open room scan. The F0 verdict stands: a raw COFF soup is not game-ready opaque
geometry, and geometric pruning does not change that.

### Rasteriser: does a CPU pass reproduce the renderer?

`src/tsp/raster.py` projects, near-plane clips, rasterises with a depth test and stores
perspective-correct face barycentrics per pixel. Validated per view against Blender's own
albedo and normal passes (`scripts/validate_raster.py` -> `out/raster_validate.json`):

```
24/24 views   albedo PSNR 34.4-55.4 dB (median 38.6)
24/24 views   face-normal error 0.5 deg median, 2.0 deg p95
raster time   0.20 s/view at 640x480, 5,582 faces
```

Two real defects were found by that validation, not by inspection:

1. **Near-plane clipping was missing.** The floor and all three walls are single quads whose
   vertices sit behind the camera; dropping any triangle with a vertex at `z <= near` deleted
   the entire set (33% coverage). Clipped at `z >= 0.05` with Sutherland-Hodgman, fan
   triangulated, original-triangle barycentrics carried through.
2. **Barycentrics were negated for clockwise winding.** Negating all three components breaks
   `w0+w1+w2 == 1`; the correct form divides by the signed determinant and never flips. This
   produced zero-pixel triangles on roughly half the faces.

And one defect in the ground truth itself: with `ROOM` 3.6 and `--dist 2.6`, cameras at
`az` 45-135 deg stood **outside** the side walls and filmed their exterior, so 13 of 24 views
were flat-wall images that matched trivially. `ROOM` is now 5.2, and `build_synthetic.py`
raises if a camera leaves the set, so this cannot recur silently.

### Geometry at capture scale: the Embree backend

The scanline pass is a per-triangle Python loop: exact, dependency-free, and 0.21 s per view at
5,582 faces. A real capture is not that size. The published Room export is 973,048 faces, where
the same loop takes 20.4 s per view — and a shaded rig A view rasterises the image plus sixteen
area-light shadow maps plus six cube faces, so the loop alone would cost ~8 minutes per view.

`src/tsp/rayraster.py` answers the same question with one ray per pixel against an Embree BVH,
built once per mesh and reused across cameras. `shade.py` dispatches on `TSP_RASTER_BACKEND`
(`scanline` default, `embree`, or `auto` = ray path above 100k faces). Equivalence is measured,
not asserted (`scripts/validate_rayraster.py` -> `out/rayraster_validate.json`):

```
gt24_flat, 24 views    face-id agreement 0.999990 (worst view: 3 px of 307,200)
gt24,      24 views    face-id agreement 0.999990 (worst view: 3 px)
                       depth max |diff| 0.0, barycentric max |diff| 3e-08 on agreeing pixels
Room, 973,048 faces    face-id agreement 0.999826 (14 px), coverage identical to the pixel
                       scanline 20.4 s/view vs ray 1.7 s/view (12x)
```

The 3-14 disagreeing pixels are samples landing exactly on a shared edge, where either face is a
correct answer; their depth gap is the depth discontinuity at that edge, so the report keeps them
out of the depth/barycentric statistics and prints them separately.

The crossover is real and goes the other way on small meshes: at 5,582 faces the ray path is
marginally slower per view (0.17 s vs 0.21 s, so no win) and much slower on rig B (5.4 s vs 2.5 s),
because the point light's sixteen samples rasterise six cube faces each — 96 casts — and ray cost
tracks rays, not triangles. That is why the default stays `scanline` and `auto` uses a face-count
threshold rather than a blanket switch.

A fully shaded capture-scale view now completes at all: `shade_view` on Room (973,048 faces,
640x360, sun rig with 8 sun-disc samples) takes 6.4 s, and 19.9 s with two soft point lights at 4
samples each. That number is cost, not quality — shading the exported colours is F2's question, and
this step only removes the reason it could not be asked.

End-to-end through the shading path, not just the geometry pass: `shade_validate.py --limit 3`
with `TSP_RASTER_BACKEND=embree` reproduces every committed PSNR exactly (v000 A/B 30.60/30.49,
v001 30.57/31.08, v002 30.45/30.72, deltas 0.00 dB), so the swap is numerically inert on the F1
gate while making capture-scale shading possible.

### Shading pass: measured against Cycles

`src/tsp/shade.py` evaluates Lambert radiance from `rigs.json` with soft shadows:
one depth map for the sun (perspective from 40 scene radii, 6 deg penumbra) and an
area-panel jitter, six cube maps for the point light, 16 light samples. Smooth
vertex normals come from a position weld with a 40 deg crease split, so spheres
and tori shade smoothly while cube edges stay hard.

Per-light unit calibration used isolated Cycles renders (`blender/render_calib.py`,
`out/calib/`), which is the only way to separate the sun from the fill:

```
area   k=0.88  PSNR 24.6 dB
sun A  k=0.78  PSNR 19.1 dB
point  k=1.86  PSNR 27.5 dB
sun B  k=0.34  PSNR 27.8 dB
```

Two-light composites (GT albedo in, 24 views):

```
rig A  median 15.5 dB  min 9.4 dB   exposure ratio 1.13
rig B  median 17.4 dB  min 13.5 dB  exposure ratio 1.01
```

Per-material means match within 1-3% on the front views (wall 0.555 pred vs 0.549 GT),
so exposure and albedo are right. Two defects dominated the remaining gap and both are fixed:

1. **The isolated-render labels were wrong.** `render_calib.py` indexed `bpy.data.objects`,
   which is alphabetical, not creation order, so key and fill were swapped in every
   "isolated" image (`A_key.png` was the area light). Selection is now by object name.
2. **~2x darkening on oblique views was a shadow-map sampling bug**, not the convention: a
   receiver was compared against the *farthest* depth in a 3x3 neighbourhood because `floor()`
   indexing put it a texel off its own depth. That dilation hid the self-shadowing but also
   punched light through thin occluders. Measured on the gold patch: 1.1-2.8x its true
   irradiance in every view, which dragged its fitted albedo 5x low. The lookup is now
   round-to-nearest with a 3x3 PCF of nine individual depth tests and a bias in world units at
   the receiver (`_pcf_lit`, six regression tests in `tests/test_shade.py`).

The two-sided convention, settled on the isolated per-light renders at v000 (16 samples),
three candidates scored per view:

```
abs        21.59 dB
one_sided  28.73 dB   <- chosen
two_sided  28.59 dB
```

One-sided fits are now all near 1.0 (SUN 1.02, AREA 0.895, POINT 0.994), so Blender's light
units map onto the analytic model directly.

### Shadow lookup: PCF replaces the max-filtered compare

Both `visibility()` and `area_irradiance()` were comparing a receiver against the farthest of
nine neighbouring shadow-map depths. That is not a filter, it is a hole punch: any texel in the
3x3 read as "far" made the receiver fully lit, so light leaked one texel past every occluder.
It was invisible on big open surfaces and fatal on thin ones. Gold patch, model irradiance over
Cycles: 1.1-2.8x in every view.

The lookup now rounds to the nearest texel, averages nine independent depth tests, and takes a
bias in world units at the receiver (`k * z / focal`), which scales with distance instead of
being a per-light-type constant. `PCF_BIAS_TEXELS = 4.0` was chosen on the isolated per-light
renders and the gate, not guessed:

```
config (canonical GT, 4 samples)      A_key   A_fill   rig A med/min   rig B med
floor + 3x3 max (previous)            19.55   21.40    23.94 / 22.85   28.19
round + 1x1, k=1..4                   18.8-19.4  29.1-29.3    --      --
round + 3x3 PCF, k=1                  19.45   29.19    24.54 / 22.10   27.61
round + 3x3 PCF, k=2                  19.88   30.35    25.09 / 22.23   27.80
round + 3x3 PCF, k=3                  19.67   30.43    25.59 / 22.30   27.78
round + 3x3 PCF, k=4                  19.43   30.44    25.64 / 22.30   27.73
round + 3x3 PCF, k=6                  18.98   30.42    25.25 / 22.28   27.64
round + 3x3 PCF, k=8                   --      --      24.84 / 22.23   27.56
```

This table was measured against the superseded smooth GT. On the canonical `gt24_flat` the
k=4 row is 29.17 / 30.39 dB median; the relative ordering of the rows is unchanged.

The isolated AREA render is the clearest evidence: **21.40 -> 30.44 dB** at unit gain, with
lum_ratio 0.893 -> 0.986. The area light was the one whose shadow map was max-filtered, and it
was 11% dark from self-shadowing even as it leaked through thin occluders.

The sun map is rendered at 2x the frame, so the same texel count is a *half-size* world bias.
Attempting to "correct" that by scaling the sun bias up to match the area light's world units
was measured and rejected:

```
sun bias scale (k=4)   rig A med/min    rig B med    lum_ratio
1.0 (kept)             25.64 / 22.30    27.73        0.974
1.5                    24.52 / 22.19    27.39        0.975
2.0                    24.23 / 21.45    27.25        0.974
3.0                    24.06 / 20.27    27.04        0.976
```

Tighter sun shadows are the ones that match Cycles, so the asymmetry stays.

Rig A median **23.94 -> 25.64 dB** (+1.70). Rig A min moves 22.85 -> 22.30 and rig B median
28.19 -> 27.73, and that loss is not noise: it is concentrated in the views where the old leak
was acting as a crude ambient term. Per view, rig A:

```
v001-v010  +0.97 .. +4.14 dB     (direct-light dominated)
v011-v015  -0.43 .. -5.39 dB     (indirect-light dominated, lum_ratio 0.93-0.94)
v016-v019  +0.06 .. +2.49 dB
v020-v023  -0.34 .. -1.58 dB
```

The GT is rendered with `max_bounces = 0` and world strength 0, so it is direct-only. A fresh
`bounces=0` render of the same soup and specular level is bit-identical; `bounces=2` is 2.8x
brighter (16.9 dB), so there is no global illumination to recover. Pixels where the analytic
model's direct irradiance is ~0 still carry 0.006-0.022 linear radiance; that is Cycles'
direct-light sampling and denoise.

The per-view pattern is a shading-class mismatch, not light. The original canonical set
(`gt24_lambert`) was rendered from the procedural room, where the sphere, cylinder and cone
carry interpolated vertex normals; `scene.npz` is an unwelded soup with one normal per face,
and the model has that same face-constant normal. On v014 the model scores 22.3 dB against
`gt24_lambert` but 32.4 dB against a matched soup render, and the two GTs differ from each
other by 23.4 dB. `GT_MANIFEST.json` therefore makes **`data/gt24_flat` canonical**: soup
geometry, specular 0, bit-reproducible. Against it the model scores **29.17 / 30.39 dB**
median (rig A/B) and v011-v015 gain 7.7-10.1 dB. `gt24_lambert` stays as a model-class
reference, `data/gt24` as the specular stress set.

### Sun visibility: per-light isolation found the last big error

The area light and the sun were scored separately against Cycles renders of the same soup with
the other light deleted (`blender/check_direct_gt.py --only sun|area`, bounces 0):

```
term      PSNR vs its own GT render   GT mean   model mean
sun  A         19.71 dB              0.1273     0.1071
area A         38.20 dB              0.3213     0.3245
```

The area term was essentially exact, so the residual was entirely the sun. Two symptoms that no
constant could explain together: on fully lit pixels the model was ~17% *bright*
(implied albedo `GT*pi/E` 0.83 of the soup albedo), while the image mean was 16% *dark* because
the transition band under-filled. Sweeping the shipped gain confirmed the split - dropping
`SUN_GAIN` 0.953 -> 0.83 fixed the shadow-heavy views (v018 30.21 -> 31.37, v020 30.76 -> 31.37)
and destroyed the sun-dominated ones (v006 28.86 -> 22.70, v011 32.36 -> 25.78):

**Cause.** `visibility()` jitters the *receiver* by `SUN_PENUMBRA_M * tan(angle/2)` in world
units, i.e. it assumes a 1 m occluder distance. Sun penumbra width is set by
occluder-receiver distance, so that offset is wrong at every other distance, and a single scalar
cannot satisfy both view families.

**Fix.** `SUN_VIS_MODE = "ray"` samples directions across the sun's disc (16 samples on a
sunflower cap of angular radius `angle/2`) and casts a real shadow ray for each, so the penumbra
falls out of the geometry. Cost is negligible here (1.3-1.4 s/view against 1.3 for the map).

```
mode              v006    v011    v022    v023
pcf (2x map)     28.86   32.36   26.25   25.60
ray disc         33.94   34.73   36.53   36.46     (+2.4 .. +10.9 dB)
```

With the shadow shape correct, the sun gain is no longer a fudge: 0.953 -> 1.0 was worth
+0.4 dB mean and 1.0 is the physical value (`sun.energy` is irradiance in W/m^2). Full set
(24 views, 2 rigs): **rig A 32.10 dB median, min 29.51; rig B 31.14, min 29.13** - the median
up 2.93 dB and the worst view up 4.53 dB. `SUN_PENUMBRA_M` is now only used by the legacy
`"pcf"` path.

### Albedo solve and the low-evidence prior

`scripts/solve_albedo.py` pools every pixel of every rig A view into per-face normal
equations and solves `a_f = pi * atb_f / (ata_f + r)` per face and channel. That ratio is
correct only where `ata_f` (summed squared irradiance) is large. Measured on the canonical GT:

```
5,582 faces   4,308 seen   1,274 never seen   8,365 face pairs share an edge
   ata quantile      faces    information share
   0                  1274     0.000
   1-10                170     0.000
   10-100              990     0.012
   100-1000           2769     0.351
   >1000               395     0.637
```

So 190 seen faces carry essentially zero information: their albedo was noise amplified by
`1/ata` and clipped. `src/tsp/albedo_prior.py` replaces the scalar ridge with a mesh graph
Laplacian prior, `min sum_f ata_f (a_f - a_obs_f)^2 + lam sum_edges (a_f - a_g)^2`, weighting
by Fisher information rather than pixel count (a shadowed face has pixels but no information).
`lam` is never hardcoded: it is swept and chosen to minimise reconstruction error on held-out
well-observed faces whose evidence was zeroed, which is the same condition as the weak band
and turns upward once the prior starts flattening real material boundaries.

| lambda (x median ata) | median face err | p90 | weak-190 | held-out faces | relight (3 views) |
|---|---|---|---|---|---|
| 0 (no prior) | 0.098 | 0.924 | 0.924 | 0.120 | 32.67 |
| 1e-4 | 0.088 | 0.435 | 0.219 | 0.043 | 32.67 |
| 1e-3 | 0.081 | 0.294 | 0.187 | 0.042 | 32.67 |
| 1e-2 | 0.073 | 0.198 | 0.152 | 0.042 | 32.67 |
| 0.1 | 0.058 | 0.136 | 0.088 | 0.042 | 32.66 |
| 1 | 0.040 | 0.094 | 0.053 | 0.040 | 32.65 |
| 10 | 0.032 | 0.071 | 0.039 | 0.038 | 32.65 |
| 100 | 0.031 | 0.056 | 0.030 | 0.036 | 32.63 |
| **1000 (chosen)** | 0.032 | **0.049** | 0.033 | 0.031 | 32.61 |
| 10000 | 0.028 | 0.067 | 0.058 | 0.028 | 32.62 |

This is `evidence/albedo_solve_flat.json`, scored against `data/gt24_flat`. An earlier table in
this slot (a 24.40 dB relight column, no-prior median 0.163) was measured against the retired
smooth-shaded `gt24_lambert` and is not reproducible from the tracked sweep; it is replaced here
rather than kept, because a table that cannot be regenerated reads as current fact.

The prior's entire effect is on faces with no evidence. Median error 0.098 -> 0.032, held-out
faces 0.120 -> 0.031, weak-190 0.924 -> 0.033. It does **not** move the relight: the 3-view
column spans 32.61-32.67 dB across all ten lambda values, a 0.06 dB spread, which is the same
finding F2 makes independently at capture scale (26.21-26.89 dB, flat).

Selection is on held-out **p90**, not the median: p90 bottoms out at 1000 (0.0514) and turns up
at 1e4 (0.0681), while the held-out median keeps falling to the grid edge (0.0253 at 1e6). That
divergence is the over-smoothing signature — the field flattens, the aggregate looks tidy, and
real material boundaries go with it, which the weak band (0.033 -> 0.058) and p90 both show.

Held-out rig B relight of the chosen solve, six views: 32.61, 33.03, 32.61, 32.10, 31.43,
30.87 dB, median **32.36** (min 30.87). It still decays with camera index, but from a floor 7-9 dB
above the pre-`gt24_flat` run: the view-angle failure the GT switch was chasing.

**What the prior did not fix.** Grouping faces by GT albedo exposes a different residual:

```
GT albedo                 faces  median ata   seen px   a_obs/gt    zero-info faces
[0.068 0.262 0.089]        3072      0.19      112      0.894          1415
[0.552 0.048 0.034]        2208      1.12      231      0.916           957
[0.604 0.371 0.048] (gold)  188      8.55      962      0.044            84
[0.871 0.871 0.839] (strip)  94      0.00     1334      0.000            52
```

The gold patch is *well observed* (962 view-pixels per face) yet the analytic model assigns it
~1/22 of the irradiance Cycles does; the pale strip gets exactly zero. Those two materials stay
at 38% and 3% error after the prior. That is a localized shading-model deficit, not missing
prior evidence — and it was the shadow lookup, see above. (Numbers in this block are from
before the PCF fix.)

#### Re-solve after the PCF shadow fix (pre-`gt24_flat` history)

Kept as a record of what the shadow fix bought under the old smooth-shaded GT, not as current
numbers — the tracked sweep above supersedes it. Same sweep, same selection rule, cache version
bumped so the old normal equations cannot leak
in. `lambda` lands on 1000 again, so the prior strength is stable across the shading change:

```
                              no prior      prior (k=1000)
median face error             0.163         0.0230
p90                           0.846         0.0855
weak-190 median               0.226         0.0108     (was 0.852 / 0.017 before the fix)
held-out relight, 6 views     22.875 dB     25.645 dB  (was 23.02 / 25.37)
```

The shadow fix did as much for the weak band as the prior did: the no-prior estimate on those
190 faces went 0.852 -> 0.226, because most of their "collapse" was light leaking onto faces
Cycles has in shadow. Per material, gold 0.382 -> 0.227, green 0.018 -> 0.0105, red
0.022 -> 0.037, pale strip 0.031 -> 0.116. Gold is still the worst material at 23%, and the
strip regressed: both sit where the direct model and Cycles disagree most on shadow edges, so
they track shadow shape, not the prior.

### Capture scale: F2 (Room, 973,048 triangles)

F1 asked whether a solved albedo relights; F2 asks whether any of it survives a real capture.
`scripts/build_room_f2.py` places a 16-view ring inside the Room export and writes two area-light
rigs (A trains, B is held out), and `blender/render_rigs.py` renders their GT with `max_bounces=0`,
world strength 0, specular 0 and the Standard view transform, i.e. the same premise the analytic
model is written against. 32 GT views take 39 s on CPU.

Three things about the capture had to be measured before any number from it means anything.

**The capture is not a mesh.** 2,919,144 vertices for 973,048 faces — three per face, every
position distinct. Face adjacency in the F1 sense therefore returns *zero* edges, and welding at
1e-5 still returns zero; a 1 cm weld finds 4,636 where a connected mesh of this size has ~1.46M.
The smoothing prior silently collapsed to a plain ridge, which reads as 0.81 median albedo error
and a held-out error of exactly 1.000 (nothing was reconstructed). `face_adjacency_knn` replaces
topology with a spatial 6-NN graph over face centroids — 3,642,276 edges in 9.3 s — and
`--adjacency welded|knn` keeps the F1 path byte-identical (gt24_flat: 8,365 edges either way) so
no committed F1 number moved.

**Half the normals point the wrong way.** Against Cycles' normal pass, 49% of pixel normals are
sign-flipped: the soup has no consistent winding. `area_irradiance` clamps `cos(N, L)` at zero, so
under `one_sided` that half of the room is black. `mode="two_sided"` flips the shading normal
toward the viewer before the cosine — the convention the sun and point paths already used — and
takes the model from "half the room missing" to tracking Cycles at a pixel correlation of ~0.8.

**The AABB is not the room.** The export's bounding sphere is radius 139.6 against a room 9.96
across (long-range floaters), and framing the shadow map on it puts a 0.4 m texel where centimetres
are needed: rig B scored 20.8 dB that way and 36.9 dB framed on the room's own extent. That is
`--shadow-fit robust`, and it is a parameter rather than a heuristic because the synthetic F1 room
needs the full AABB (its walls sit at the edge; a percentile box cuts them off).

With those three fixed, 16 rig A views observe 164,895 of 973,048 faces (16.9%), and the solve
runs on the spatial graph with AMG — 0.7 s for the three-channel solve on 973k faces, residual
1e-16, levels [2,2,2]:

| lambda (x median ata) | median albedo err | held-out albedo err | relight, 4 views |
|---|---|---|---|
| 0 (no prior) | 0.810 | 0.939 | 26.89 |
| 1 | 0.631 | 0.498 | 26.21 |
| **10 (chosen)** | 0.614 | **0.502** | 26.27 |
| 100 | 0.622 | 0.514 | 26.30 |
| 1000 | 0.651 | 0.559 | 26.30 |

The prior earns its place on the held-out faces (0.939 -> 0.502) but does not move the relight:
4-view medians 26.89, 26.21, 26.27, 26.30, 26.30 dB, all inside the model's own noise, while the
3-view sweep run on the same lambdas swings harder (26.65 at 0, 23.88 at 1) purely from which views
land in the median, so the table quotes the 4-view column,
and the choice between 1 and 10 is flat (0.498 vs 0.502), which is why the report states the
sweep rather than a clean optimum. p90 error is *large* at every lambda (652 at 1, 4,724 at 1000)
and grows with smoothing: with a fifth of the surface observed, the graph pulls a face toward
neighbours that are often unobserved themselves, so the tail is not the tidy story it was on the
synthetic room.

Held out on rig B, four views (`scripts/f2_report.py`):

```
solved albedo         26.91 dB median   (min 23.81)   luminance ratio 1.00
capture's own colours 24.65 dB median   (min 20.67)   luminance ratio 2.55
```

Shading the capture's own per-face colours *is what the capture is*: those colours are baked
radiance under the capture lighting, so re-lighting them with another rig double-counts, which is
why their luminance ratio is 2.55 and their PSNR is 2.3 dB worse. Dividing that lighting out and
solving per-face albedo recovers a representation that relights at least as well as the colours it
came from. That is the F2 result, and it is all that one lighting condition can support: the
per-face albedo itself is not identifiable from it — the median difference from the capture's
colours is 0.810, and 0.821 even after the best single scale factor (0.808) fitted on the seen
faces, because radiance
divided by an unknown irradiance is a different quantity, not a noisier estimate of the same one.
A real albedo claim still needs the same scene captured under two lighting conditions.

### F3 — what a second lighting condition actually buys

F2 ends on an unidentifiability: with one conditioning, radiance is albedo times an irradiance
known only through a model, so the estimate carries the model's error. F3 measures the obvious
next move — pool a second rig — on the synthetic room, where the authored albedo is known, so the
comparison is against truth rather than against a relight.

`src/tsp/two_light.py` stacks the per-condition normal equations and, if asked, solves one exposure
per rig per channel by alternation (`s_k` in closed form from the pooled per-face statistics, so no
pixel is revisited). The metric is the median relative error after the best single scale factor,
because with an unknown exposure the global scale is not in the data at all: `a -> t*a` with
`s_k -> s_k/t` reproduces every observation, and no number of conditions changes that. Only a
calibrated light does.

Both rigs pooled on `gt24_flat`, 24 views each, 16 samples, 4,308 seen faces:

| lambda_rel | rig A alone | rig B alone | A+B, exposure known | A+B, exposure solved |
|---|---|---|---|---|
| 0 (no prior) | 0.202 | 0.728 | 0.155 | **0.153** |
| 1000 (F1 choice) | **0.042** | 0.134 | 0.047 | 0.044 |

Two things fall out, and the second one is the surprise:

- Without the prior, a second condition is worth 24% median albedo error (0.202 -> 0.153), and
  solving the exposure rather than assuming it costs nothing (0.153 vs 0.155) — on synthetic data
  the model is nearly calibrated anyway, with the fitted scales at 0.986 and 1.009.
- With the `lambda_rel = 1000` prior in place, the second condition is worth *nothing*: 0.042 ->
  0.044, i.e. 3% worse than rig A alone. The prior and the extra lighting repair the same faces —
  the poorly observed ones — so they substitute rather than stack. Rig B is the weaker condition
  on its own (0.134), and adding a weak, differently-biased pool to a well-regularised one is not
  free.

So "capture the scene twice" is not the lever it looks like for this pipeline: the cheap prior
already covers what the second light direction would have covered, and it covers it without a
second alignment or a second exposure. What a second capture does buy — separating albedo from
shading *outliers* (specular reads, misestimated shadows), the case F2 could not test because the
capture carries baked radiance — is not what this experiment measured, and the numbers above should
not be read as evidence for it.

### F4 — how many lighting conditions it takes to outvote an outlier

F3 closed the information argument: with the prior in place a second condition adds nothing. The
one argument left for a second capture is robustness — a highlight read as albedo, or a shadow the
model calls lit, is a *per-condition* error, so a pool should be able to outvote it. It can, but
the count matters.

Corruption is injected in the pool, which is exact: an observation inflated by `(1+h)` gives
`atb -> (1+h)atb` and `atr2 -> (1+h)^2 atr2`. 5% of the 4,308 seen faces (215) are inflated by
1.5-2.5x in rig A only, `lambda_rel = 1000`:

| conditions | plain, corrupted faces | robust, corrupted faces | plain, all | robust, all |
|---|---|---|---|---|
| A + B | 0.254 | **0.254** | 0.079 | 0.079 |
| A + B + C | 0.260 | **0.100** | 0.070 | 0.050 |

The first row is not a tuning failure, it is arithmetic. A least-squares consensus equalises the
residuals of the conditions it is built from: for a face read at 2x in one condition and correctly
in the other, the residuals of both from the pooled solution are equal to 1e-16 relative, so an
outlier test at K=2 carries no information at all — `robust_gain` is exactly 1.000. A per-face
median is the estimator that does discriminate, and its breakdown point is why the extra rig is
needed: at K=2 the median *is* the mean, at K=3 one reading of three is outvoted.

With three conditions the corrupted faces drop from 0.260 to 0.100 (2.6x) and the clean faces are
untouched (0.054 -> 0.048). So the honest ordering of the three results is: the prior substitutes
for a second condition (F3), two conditions buy nothing either way, and a *third* condition is
what buys outlier rejection. A capture campaign aimed at robustness therefore needs three lighting
conditions, not two — which is a different (and more expensive) requirement than the one F2 left
open.

### F5 — the frame budget, which is the claim the project actually has to make

F1-F4 measured albedo and relight quality. None of them measured what a game needs: a frame. This
times the existing analytic model on the 973,048-face room, 973k triangles, one sample per light,
warm BVH, best of one pass:

| backend | rig | 640x480 | 1280x720 | 1920x1080 |
|---|---|---|---|---|
| embree | sun | 4.89 s | 6.12 s | 7.42 s |
| embree | two soft point lights | 6.39 s | 16.72 s | 35.66 s |
| scanline | sun | 22.47 s | - | - |
| scanline | two soft point lights | 124.67 s | - | - |
| embree | geometry only (no shading) | 0.32 s | 0.84 s | 1.77 s |

At 640x480 the sun rig needs 4.89 s per frame, which is 147x a 33 ms budget; the two-point rig at
1080p needs 35.7 s, 1070x. So the model is not interactive, and no tuning of it will make it so:
the split says where the time goes. Geometry is 6% of the sun frame at 640x480 and 1.5% of it at
1080p — the primary-ray rasteriser is not the bottleneck. Shading is, and the two rigs scale
differently for a reason worth keeping: the sun cost is nearly flat in resolution (4.89 -> 7.42 s
for 6.75x the pixels) because a 3-degree sun needs few shadow samples, while the point lights scale
almost linearly with pixels (6.39 -> 35.66 s) because each point light casts six cube faces and
every lit pixel pays a shadow ray.

The honest conclusion is about where the idea is and is not viable:

- Static scenery under static lights does not need any of this per frame. F1-F4 already solve
  per-face quantities; a baked per-face irradiance turns the frame into a multiply against a
  stored table, and the geometry row (0.32 s) is then the only cost — still not 30 fps in numpy,
  but that row is a CPU rasteriser, not a statement about a GPU.
- Moving lights are where the frame cost lives, and it is per-pixel shadow rays, not the per-face
  colour representation. Nothing measured here says a GPU could not do this; it says this CPU
  reference implementation cannot, and that the cost is proportional to lit pixels times shadow
  samples, which is ordinary shadow mapping arithmetic.

What this experiment does *not* establish, and should not be quoted as establishing: frame rate on
a GPU, or that a game engine would accept 973k triangles as one draw with per-face colours. Both
are engine questions, not capture questions.

### F6 — a GPU frame, and whether it is the same frame

F5 said the CPU reference cannot be interactive and that the cost is per-pixel
shadow rays. That is a statement about the implementation, not the
representation, so the missing experiment is the same soup drawn on the GPU.
`scripts/f6_gpu_probe.py` times that; `scripts/f6_validate.py` asks the harder
question the timing alone cannot answer — is the GPU frame the *same* frame?

The harness pins every knob the two paths read inside the process
(`SUN_VIS_MODE=ray`, `RASTER_BACKEND=scanline`, `SUN_GAIN=1.0`,
`PCF_BIAS_TEXELS=4.0`, `mode=one_sided`) and asserts the pins took effect, so
nothing can drift through the environment between the reference and the frame.
It computes the CPU reference once, uploads the same mesh, corner normals,
albedo, camera and sun, renders one GPU frame, and compares luminance, N.L and
sun visibility on the pixels both paths cover. It also runs `shade_view` on the
same inputs and fails if the harness reference differs from the shipped path
(measured max |dlum| 1.4e-8), so the comparison cannot silently become
harness-vs-harness.

Two GPU bugs the harness found that a timing run cannot:

1. **The draw fed the wrong mesh.** `gt24_flat` is indexed (2,811 verts /
   5,582 faces), but the GPU path is a non-indexed triangle list built from the
   raw vertex buffer. 52% of pixels had N.L == 0: the GPU was rendering a
   different object. Expanding by `faces` fixed it.
2. **The ortho light matrix had inverted depth.** `ortho()` scaled z by
   `+1/r`, so depth *decreased* with distance and the depth test kept the
   farthest fragment. The shadow map stored the far surface and 95% of
   receivers read as shadowed (mean visibility 0.05 against the reference's
   0.33). Scaling z by `-1/r` and translating the z centre fixed it.

After both, the geometry, normals, camera, light and albedo agree exactly:
coverage IoU 1.0000, N.L MAE 0.00000, correlation 1.00000. What is left is
visibility and therefore luminance. 640x480, rig A, 16-ray CPU reference,
front-facing pixels only (a backfacing surface multiplies visibility by
cos = 0, so its value is undefined; 20,499 of the first 21,661 "light leaks"
were on N.L == 0):

| view | N.L MAE | vis MAE | vis corr | binary agreement | penumbra MAE | lum PSNR |
|---|---|---|---|---|---|---|
| v000 | 0.00000 | 0.0447 | 0.9687 | 0.9917 | 0.1016 | 25.62 dB |
| v006 | 0.00000 | 0.0155 | 0.9940 | 1.0000 | 0.1306 | 34.19 dB |
| v014 | 0.00000 | 0.0136 | 0.9807 | 0.9957 | 0.1066 | 42.97 dB |
| v022 | 0.00000 | 0.0667 | 0.9513 | 0.9930 | 0.1079 | 25.84 dB |

Binary shadow placement is right, which is why two views pass. The failures are
the penumbra: v000 and v022 put large pale walls inside the sun's 6-degree
ramp. On v000's 17,447 penumbra pixels with face albedo above 0.6 the mean
visibility error is 0.119 and the mean luminance error 0.075 (p95 0.160), which
is a tenth of full sun on a wall that is otherwise nearly uniform. The CPU
reference's own sampling error bounds what "close" can mean: 16
rays against 64 rays on the same pixels is MAE 0.0097, correlation 0.9987,
penumbra MAE 0.0337. The GPU residual is 3x that floor, so it is a real
estimator difference, not sample noise.

The first shader version used a 3x3 PCF kernel. At 2048 over this scene one
texel is ~2 cm, while a 6-degree sun casts a 10-40 cm penumbra, so a fixed 3x3
kernel cannot represent the ramp: penumbra MAE 0.2125, luminance 24.13 dB. A
penumbra-aware PCSS pass (blocker search -> penumbra width -> 16-tap PCF disc)
halves the ramp error to 0.1016 and buys 1.5 dB. Bias (0 to 0.02), shadow map
size (2048 vs 4096) and tap count (16 vs 64) were each swept on the same
reference and move the ramp by less than 0.01: the residual is the blocker
estimate, not a knob. The harness thresholds are the project's existing 30 dB
bar plus near-exact N.L; v000 and v022 fail by naming the channel, exit 1.

Frame cost on Room (973,048 faces, RX 7700S, PCSS/PCF as labelled, 10 frames,
median):

| config | 640x480 | 1280x720 | 1920x1080 |
|---|---|---|---|
| geometry only | 4.01 ms | 1.87 ms | 2.50 ms |
| geometry + sun shading, no shadow | 11.12 ms | 24.55 ms | 50.03 ms |
| + 3x3 PCF shadow map | 50.23 ms | 94.70 ms | 175.66 ms |
| + PCSS shadow map | 142.76 ms | 327.25 ms | 680.17 ms |

Against F5's 4.89 s that is 440x for the unshadowed sun frame and 34x for the
PCSS one, so the GPU does answer F5's cost question: per-pixel shading at
1080p is 50.0 ms on the unpruned soup, and the entire shadow budget is the soft
visibility term, not geometry or N.L. The 973k-face soup had culling disabled
(capture winding is arbitrary), so this is a worst case for fill.

**Decision.** The hand-rolled shadow-map renderer matches the CPU reference on
geometry, normals, N.L and binary shadow placement, but it cannot reproduce the
ray-traced visibility term to the 30 dB gate, and the residual does not respond
to PCF tuning. The two paths differ in *estimator*, not in constants: the CPU
samples the sun disc with rays and lets the penumbra fall out of geometry,
while a shadow map reconstructs it from a depth comparison. Closing that gap
needs ray-traced sun visibility — an engine renderer with RT shadows, or a
compute-shader ray marcher over an acceleration structure — not a better
filter. For static lights the earlier baked-irradiance path (F5) sidesteps
visibility entirely and keeps the 11 ms frame.

### F7 pre-check — why the Garden cannot answer it

Every accuracy number in F1-F6 comes from one synthetic room. The design doc's
next experiment was to repeat the relight protocol on a different geometry
class, and the Garden export (`data/derived/garden_mild.npz`, 1,629,305 faces
over 620,244 components, 93.3% boundary edges) is the hardest case available:
a fragmented capture with almost no shared-edge connectivity for the graph
prior to use.

`scripts/build_garden_f7.py` builds the dataset in the Room's shapes: six
cameras on a z-up ring at 7.0 from a robust 2-98 percentile centre, two rigs
(A sun + area, B sun + point), GT rendered from the soup by
`blender/render_rigs.py`. Cameras are validated through `tsp.raster.project`
(the target must land mid-frame) so a rig that is wrong in a way that still
renders cannot silently produce a plausible dataset.

Before fitting anything, the model was asked to reproduce the renderer on the
same mesh under the capture protocol (`two_sided`, `shadow_fit=robust`,
16 samples), with the capture's own colours as albedo — the ceiling that
geometry and those rigs allow:

| dataset | view | rig | model vs Cycles |
|---|---|---|---|
| Room (control, same code) | v000 | A | 23.77 dB |
| Room (control, same code) | v004 | A | 37.01 dB |
| Garden | v000 | A | 16.09 dB, luminance ratio undefined |
| Garden | v000 | B | 26.82 dB |
| Garden | v002 | A | 19.83 dB |
| Garden | v002 | B | 7.51 dB, luminance ratio 0.00 |

The Room control lands on F2's own capture ceiling (24.6 dB when shading the
capture's true colours), so the code path is intact and the Garden is the
outlier. Two measured causes, both about visibility rather than albedo:

1. **The sun does not reach this scene.** `ray_sun_visibility` finds 1.6% of
   faces lit even with the ray-origin epsilon widened to 0.1 world units. A
   dense canopy blocks a 9 W/m^2 sun, so the sun term is not the signal.
2. **The lights that do reach it cannot be shadow-mapped at this scale.** The
   same 900 W area light, same mesh, same view: placed inside the foliage
   (3.3, 1.9, 3.1) the analytic median irradiance is 0.0002 and 40% of pixels
   are lit; moved above the canopy (1.7, 0.7, 9.1) it is 0.2265 and 86%.
   Cycles evaluates that emitter through the gaps in the leaves; a cube/ortho
   shadow map renders it almost completely occluded. The Garden's GT signal is
   made of exactly the light the model cannot represent.

That is the F6 finding again, one scale down and one light class worse.

**Decision.** The Garden cannot answer the F7 question under this renderer, and
that is not a property of the albedo solve: the model fails the pre-check
before any fitting happens. A second geometry class has to be one where the
model's assumptions hold - an enclosure with an opening, or a second synthetic
class from `blender/build_synthetic.py` - and the Garden stays in the record as
the documented limit of the shadow-mapped visibility model, not as evidence
about the per-face representation. Do not run `solve_albedo.py` on this
dataset: it would fit the model's own visibility error and report it as albedo
error.


### F7 — second and third classes: the solve transfers, the lambda rule does not

`blender/build_synthetic.py --class hall|gallery` builds the sets the transfer
question needs. Both keep the open-set convention (no ceiling, no front wall)
and the room's two rigs verbatim - same two lighting conditions, not re-anchored
per scene - then export a soup and re-render the GT from that soup, so the solver
and the renderer see byte-identical geometry.

| | room | hall | gallery |
|---|---|---|---|
| geometry | 5.2 cube | 12.0 x 5.0 x 3.6, 5 columns | 8.0 x 6.0 x 3.0, 2x4 columns |
| faces | 5,582 | 6,346 | 3,098 |
| seen by rig A | 4,308 (77%) | 2,922 (46%) | 1,948 (63%) |
| albedo median rel err | 3.18% | **2.50%** | 5.43% |
| albedo p90 rel err | 4.93% | **2.93%** | 8.04% |
| held-out relight, 6 views | 32.36 dB | 30.93 dB | **32.30 dB** |
| chosen lambda | 1e3 | 1e4 | 1e3 |

The room column is a control run in the same code before either new class is
read; it reproduces the published 3.18% / 32.36 dB exactly, and the hall's
report was re-run from a rebuilt dataset to 2.4996% vs 2.5007% and the same
30.93 dB, so all four columns are one measurement. The gallery is the best
relight of the three and the worst albedo: 63% coverage leaves more unseen
faces to smooth, and its two inner columns throw contact shadows a shadow map
only approximates, which the fit absorbs into albedo.

**The solve transfers.** Two different topology classes, one long and one
column-dense, land within 1.5 dB of the room's held-out relight with lower or
comparable face error. The hall's own ceiling (shading with the true faces, six
views) is rig A 28.88 dB / rig B 30.46, against the room's 32.10 / 31.14 - the
fitted solve reaches 30.93 on rig B, 0.5 dB above that rig's ceiling, which is
what a fit does when it can absorb part of the model's error.

**The lambda selection rule does not have an interior minimum to transfer.** The
selector (`choose_lambda`) drops lam 0, takes the best held-out median, keeps
everything within 1.25x of it, then breaks the tie on p90 and prefers the
smallest lambda. Measured on the three tracked reports:

| class | coverage | held-out median minimum | chosen | how the choice was made |
|---|---|---|---|---|
| room | 77% | grid edge 1e6 (0.0253) | 1e3 | p90 tiebreak inside a 5-point plateau |
| gallery | 63% | **lam 0** (0.0335; nonzero best 0.0517) | 1e3 | p90 tiebreak inside a 5-point plateau |
| hall | 46% | grid edge 1e6 (0.0062) | 1e4 | p90 tiebreak inside a 4-point plateau |

The held-out median never has an interior minimum in any class: it decreases to
the grid edge on the room and the hall and is already best at zero prior on the
gallery, so the boundary the optimum lands on flips with coverage (63% gives the
opposite answer to both 46% and 77%). No class was ever selected by its minimum. What actually decides the number is the p90 tiebreak
inside a plateau, and that is what differs between classes (1e3, 1e3, 1e4). The
weak-band error does turn over (1e2 on the room, 1e1 on the hall, 0 on the
gallery) but it is not the selection criterion.

On the gallery the two criteria point in opposite directions outright: albedo
error improves from 10.15% at lam 0 to 5.14% at 1e5 while held-out error gets
*worse* (0.0335 -> 0.0517). The held-out sample is well-observed by
construction, so on a partly-seen mesh it prefers the solution that flatters
itself. Three coverages spread over 30 points put the optimum at two different
boundaries and three different tiebreak winners; there is no story in which a
fourth class puts the rule right. **Replace the criterion**: choose the smoothing strength
from coverage and evidence (how much information the weak band carries) instead
of from a minimum that does not exist.

Docs and guards from this pass: the builder declares each class's obstacle
footprints and asserts the camera ring's clearance in classes that opt in (the
gallery). The hall keeps its original layout verbatim so its report stays valid,
and that layout has one frame the guard would have caught: v007 sits 0.185 m
from a column face, so its image is 96% black at 100% coverage - it contributes
equations for those faces and almost no information. The clearance check exists
because a ring of 0.92 d/2 did put cameras *inside* columns during this pass,
which renders an all-dark frame that still looks like a lighting result.

## F8 — the lambda rule, replaced, and then bounded (2026-11-23)

F7's closing instruction was to choose the smoothing strength "from coverage and
evidence instead of from a minimum that does not exist". Two data-only criteria
were built and measured on the three tracked classes; neither reproduces the
albedo-oracle argmin, and the reason is structural rather than a tuning miss.

**Criterion 1 — per-face residual on held-out views.** Train on even-indexed rig
A views, score the per-face relative radiance residual on the odd ones
(`scripts/f8_lambda_rule.py`). On the gallery the criterion minimises at
`lam_rel = 10` (p90 0.830) while the albedo-oracle minimum is `3e4` (0.074):
three orders of magnitude apart. The reason is in every class's relight column —
view-space error is flat in lambda (room 32.67 -> 32.61 dB from 1 to 1e6, hall
29.25 -> 29.24, gallery 30.62 -> 31.15). Over-smoothing produces a *plausible*
image; the view residual cannot see the error that the prior is actually
causing.

**Criterion 2 — half-split albedo stability.** Solve two disjoint view halves
independently and select the lambda on which they agree (`out/halfsplit_probe.py`).
Argmins: room `1e6`, hall `1e5`, gallery `1e4`, against albedo oracles `1e3`,
`1e3`, `1e4` — one hit in three, and the two misses run to the grid edge. This
is the same failure from the other side: two independent estimates agree best
when the prior has erased the difference between them, so *maximum
self-consistency is reached by maximum smoothing*. Nothing observational
distinguishes "the prior is reconstructing the surface" from "the prior is
replacing the data".

**The replacement is a parameterisation, not a selector.** `lambda` carries
information units, so a swept value means nothing across scenes and a change of
face size silently changes the amount of smoothing. The prior's reach is
geometric — the solution decays over `sqrt(lam*deg/w)` graph steps — so

    lam_rel = (L / spacing)^2 / median_degree

turns lambda into a stated smoothing length `L` in metres (median centroid
spacing and median graph degree come off the mesh; `tsp.albedo_prior
.smoothing_length_lambda`, 4 tests). On the three F7 classes, `L = 2.0 m`
predicts 1343 / 986 / 1579 against oracles 1e3 / 1e3 / 1e4, costing +5% / 0% /
+4% p90 albedo error: a usable starting point, and the same physical statement
on all three.

**The fourth class bounds it.** A new class was built for exactly this
(`--class atrium`: 14 m set, coarse 0.9 m primitives, 10,844 faces, median
spacing 0.0796 m — 2.5x the room's, coverage 63.0%) and the rule's prediction of
`lam_rel = 210.5` was written to `out/f8_prediction.json` before the sweep ran.
The prediction computes correctly, but the atrium's own albedo p90 minimum is at
`1e4` (0.0743): the rule's 210.5 gives 0.0964, **30% worse**, with a better
median (0.0247 vs 0.0188) and a better relight (26.98 vs 25.52 dB). The length
the atrium wants is 13.8 m, seven times the geometric one — and the atrium is
the class whose shading model fits worst (relight 25.4-26.0 dB against 29-32
elsewhere). Heavier smoothing is absorbing model error, so the optimum length is
not a function of geometry alone. `L = 2 m` is a defensible default and a
readable unit; it is not a universal optimum.

Shipped: `--smoothing-length METRES` (off by default) so a chosen lambda is
interpretable and comparable across mesh densities, the sweep unchanged as the
measurement, and no claim that any automatic rule transfers. The F7 instruction
is answered in the negative: there is no data-only criterion, so the honest
artefact is a stated tolerance plus a report that shows what it cost.

## F9 — the second condition at capture scale, scored against authored albedo (2026-11-28)

F3 answered "does a second lighting condition identify the albedo" on a 5,582-face
synthetic room where the albedo was known. F2 answered "does the per-face model
survive a real capture" but had no albedo GT — it could only score held-out PSNR
against a capture whose colours are baked radiance. F9 is the intersection: the
capture's geometry and rigs, with an albedo that is known.

**Dataset.** `scripts/build_f9_twolight.py` paints the Room soup (973,048 faces)
with a deterministic 8-cluster albedo — k-means over position and orientation,
fixed seed — and re-renders GT from that painted soup by `blender/render_rigs.py`
(`max_bounces=0`, specular 0, world 0), so solver and renderer see byte-identical
geometry. Cameras and rigs are F2's verbatim (16-view ring, A = sun + area,
B = sun + point): the same two conditions, not re-anchored per scene.

**Protocol.** F2's capture settings throughout — `--mode two_sided`,
`--shadow-fit robust`, `--adjacency knn`, `--samples 4` — because changing any of
them changes what a number means. The geometry backend is embree
(`TSP_RASTER_BACKEND=embree`, 5 s/view against the scanline loop's 20 s at this
face count, validated to 3 px in `evidence/rayraster_validate.json`), recorded in
the report as `raster_backend`.

| lambda_rel | rig A alone | rig B alone | A+B, exposure known | A+B, exposure solved | solved / best single |
|---|---|---|---|---|---|
| 0 (no prior) | 0.934 | 1.000 | 0.828 | 0.828 | **0.886** |
| 10 | 0.606 | 0.760 | 0.592 | 0.590 | 0.973 |
| 1000 | 0.582 | 0.645 | 0.550 | 0.555 | 0.954 |

Median relative albedo error over the 164,895 faces either rig observes
(`evidence/f9_twolight.json`). The single-condition column is the estimate after
the best global scale, so the unidentifiable global factor is not being counted.

**The second condition is worth a tenth of what it was worth on 5.6k faces.**
Prior-free, A+B moves 0.934 -> 0.828, an 11% cut; on the synthetic room the same
pair cut error 24%. The difference is coverage, not lighting: 16.9% of the
capture's faces are seen at all, so a second view of the same 16.9% adds evidence
mostly to faces that already had some, and the 83% nobody sees stay at the
prior's answer. The synthetic room had no such hole.

**With the prior in place the second condition is decoration.** 0.606 -> 0.590
at `lambda_rel = 10` (2.7%), 0.582 -> 0.555 at 1000 (4.5%). That is F3's finding
reproduced at 174x the face count: the prior is doing the reconstruction, and the
second light only polishes what the first one already determined. Nothing here
justifies a second capture campaign for accuracy — only for outlier rejection,
which is what F4 said (three conditions outvote a corrupted face; two cannot).

**Rig B alone is not an estimate.** At zero prior it scores exactly 1.000 —
nothing reconstructed — because it lights 48-54% of pixels, at a median radiance
1/19 of rig A's, and the smoothing prior has nothing to work with. The joint
solve is not averaging two independent estimates; it is using B to corroborate.

**Exposure ambiguity is not what limits this.** The known-exposure arm is within
0.005 of the solved one (0.592 vs 0.590; 0.550 vs 0.555), and the solved per-rig
gains land at 1.09-1.32 / 0.79-0.90, i.e. the model's own units are already
inside ~15% of truth. F3's headline — that the global scale is unidentifiable and
has to be factored out of the metric — still holds, but it is not where the error
lives.

**Convergence caveat.** The solved-exposure alternation is capped at 40
iterations and does not reach its `1e-8` delta tolerance at this scale: the last
five deltas are 1-2e-3 and slowly decreasing, so those two columns are a stopping
point, not a fixed point. The ordering is stable across all three lambda values
and the prior-free arm (which is a single exact solve) carries the conclusion.

## Known gaps

- **The solved-exposure alternation does not converge at capture scale.** F9's `joint_unknown_scale`
  columns are a 40-iteration stopping point (last deltas 1-2e-3, tolerance 1e-8), not a fixed point,
  so the 2.7-4.5% gain figure is accurate to roughly the last digit only. The prior-free arm is a
  single exact solve and carries the headline; extending the alternation needs a preconditioner
  scaled to 3.6 M graph edges, not a bigger `--joint-iters`.

- **The old canonical GT was in a different shading class (fixed 2026-11-22).** `gt24_lambert`
  came from the procedural room, so sphere/cylinder/cone carried interpolated vertex normals;
  `scene.npz` is an unwelded soup with one normal per face. On v014 the model scored 22.3 dB
  against that GT and 32.4 dB against a matched soup render, while the two GTs differed from
  each other by 23.4 dB. Scoring against a soup GT (`data/gt24_flat`, bit-reproducible) moved
  rig A 25.64 -> 29.17 dB median and lifted v011-v015 by 7.7-10.1 dB: the whole band the
  indirect item was chasing. `scripts/shadow_diagnose.py` keeps the split.
- **The GT is direct-only but not noise-free.** `max_bounces=0` with world strength 0; a
  `bounces=2` render is 2.8x brighter (16.9 dB). Pixels with analytic direct irradiance ~0
  still carry 0.006-0.022 linear radiance from Cycles' direct sampling and denoise, so PSNR
  against any GT flattens out in deep shadow. That is a reference-noise floor, not model error.
- **Gold material is the worst albedo term at 9.7%** after the prior and the sun fix; every other
  material is 1.1-3.4%. It is a colour-boundary case (lifting it drags its neighbours), not a
  strength problem: the whole sweep from 1 to 1e6 leaves it the largest residual. The pale strip
  that used to be the second-worst is now 1.1%.
- **No anti-aliasing.** Pixels are binary covered; edge pixels account for a few dB of the gap.
- **Raw COFF has no shared vertices.** Every triangle is written with its own three vertices, so
  connectivity only exists after a geometric weld; `tsp.prune` welds at a stated tolerance and the
  pruning result is insensitive to it at the area levels used here. Opacity is lost in the export,
  so the paper's opacity-based prune cannot be reproduced — only this geometric stand-in.
- **No frame timing.** Cycles is not an engine: F0 answers "does it read as a surface", not
  "what does it cost in ms". Frame budget needs the later Godot/Vulkan pass.

## Next actions

1. ~~Add a cheap indirect term~~ — **misdiagnosed; closed 2026-11-22.** The GT is direct-only
   (matched `max_bounces=0` re-renders match it to 23-28 dB; `max_bounces=2` is 2.8x brighter),
   so the shadowed-view loss is direct-model shadow/penumbra shape, not missing GI. A per-rig
   scalar ambient recovers only v011-v015 (+0.45..+1.18 dB) and costs rig B 1.4-4.4 dB; the
   visibility-aware one-bounce cache (`src/tsp/indirect.py`, embree) is 10x too strong raw,
   and its fitted ~0.1 coefficient buys at most 1.8 dB (`out/indirect_gate.json`). Next: score
   the direct model against the matched `bounces=0` renders (v006/v014/v015/v020 already
   reproduced) to isolate PCF/area-shadow error, and only keep a damped cache if that leaves a
   real residual. Do not add another ambient scalar.
   Closed 2026-11-22 (diagnosis): the residual was a shading-class mismatch, not light.
   `data/gt24_flat` (soup, specular 0) is now canonical; the model scores rig A 29.17 / rig B
   30.39 dB median, with v011-v015 up 7.7-10.1 dB. Residual weak views after the swap:
   v022/v023 (~25 dB, direct-dominant) and v000/v001 (+0.4/+0.8 dB), to be looked at after the
   albedo re-sweep.
2. ~~Re-run the albedo sweep and re-select `lambda`~~ — **done and closed 2026-11-22.**
   Grid extended to `1e6` on `gt24_flat`, and the rule now minimises held-out p90 with a 1.25x
   median guard on the held-out median (`scripts/solve_albedo.choose_lambda`, pinned by
   `tests/test_lambda_selection.py`). On the pre-fix shading that selected `1e4` (p90 0.050 vs
   0.082 at 1000, weak-190 2.78%, relight 31.14 dB). After the sun-visibility fix the same rule
   selects `1000` again (p90 0.051 vs 0.068 at 1e4) with weak-190 3.28% and relight 32.36 dB,
   and the tail degrades monotonically past it (p90 0.068 at 1e4, 0.072 at 1e6). The rule did not
   change, only the shading it is fitted against: the pre-fix optimum was absorbing shadow error.
   Open: the prior still does most of the work at this strength — the miss on the gold material
   (`[0.604 0.371 0.048]`, +9.7%) is now the largest single term, and it is a colour-boundary
   problem, not a strength problem.
3. ~~Run the F1 verdict~~ — **pass 2026-11-22, re-run after the sun fix**: novel-view rig A
   32.10 dB (min 29.51), held-out relight rig B 32.36 dB, albedo RMSE 0.011 (from the material
   aggregates; gate < 0.05), normal median error 0.5 deg (gate < 15). `relight_verdict` passes
   all four checks with relight 0.26 dB *better* than novel. That asymmetry shrank from 1.97 dB
   to 0.26 dB when the sun shadow was fixed, which is the expected direction: the earlier gap was
   the model being wrong in rig A, not rig B being easier.
4. Post-swap residuals: v022/v023 at ~25 dB and v000/v001 at +0.4/+0.8 dB. **Diagnosed
   2026-11-22, not bias-tunable.** On v022/v023 the loss sits in the partial-visibility band
   (65% of pixels, 23-24 dB there). Binning those pixels by the model's own visibility shows a
   ramp-shape error, not an exposure error: -0.004 sRGB at 0.2-0.3 vis, -0.024 at 0.4-0.6,
   +0.015 at 0.9-1.0 - dark through the transition and bright where fully lit. Rescaling the
   shipped light gains moves every view by < 0.1 dB. Sweeps on the canonical
   GT (rig A, all 24 views, full image): `PCF_BIAS_TEXELS` 1 -> 26.22, 2 -> 29.61, 3 -> 30.91,
   4 -> 30.23, 6 -> 29.78 dB, and the per-view optimum flips from 6 on v001-v010 to 2 on
   v018-v023. Slope-scaled bias (floor 0.25-0.5), a 2-3x area shadow map, and emitter sampling
   16 -> 64 all moved the weak views by < 0.2 dB. The constant stays at 4 (full-gate optimum is
   flat within 0.4 dB and the albedo solve is fitted against it).
   *Visibility lookup cleared:* `scripts/area_vis_probe.py` casts embree rays from the same
   receivers to the same emitter samples. Ray visibility is not higher than the PCF map
   (penumbra mean 0.362 vs 0.499), so the map is not over-occluding. The area light's
   irradiance/one-sided `cos_l` is therefore not the error.
   *Gain balance saturated:* a joint sun/area least-squares gain fit gives sun 0.965 (fitted on
   `gt24_flat`, close to the shipped 0.953) and area 0.99-1.05 by channel; sweeping the shipped
   gains moves every view by < 0.1 dB, so the model is not globally mis-exposed.
   *AA is worth 0.8 dB:* rendering at 2x and box-downsampling lifts v022 25.73 -> 26.51 and
   v014 35.66 -> 37.52, so part of the gap is raster aliasing that the gate does not include.
   *Fixed, the sun's penumbra scale:* `SUN_PENUMBRA_M` was 0.5, halving Blender's sun disc
   (`sun.angle` is a diameter). Setting it to 1.0 lifts v022 25.34 -> 25.80, v023 24.63 ->
   25.17 and rig A min 24.59 -> 24.98 with the median flat (29.14 -> 29.17), rig B unchanged.
   A ring of 16 sun samples fits better than a physically-shaped disk (26.25 vs 25.89 on v022),
   which says the constant also absorbs the PCF's own softening; 1.25 pushes the weak views a
   further 0.3 dB but costs 1.2 dB on the median, so 1.0 is the chosen point.
   *Closed, same day:* the ramp was integrated properly. Isolating the lights showed the area
   term at 38.2 dB against its own Cycles render and the sun at 19.7 dB; the cause was
   `visibility()` jittering the receiver by a fixed 1 m world offset, which cannot give a correct
   penumbra at other occluder distances. Directions are now sampled across the sun disc with real
   shadow rays (`SUN_VIS_MODE = "ray"`), which took v022 26.25 -> 36.53 and v023 25.60 -> 36.46
   dB, rig A median 29.17 -> 32.10 and its worst view 24.98 -> 29.51. See the section above.

5. **F1 is closed; F2 is capture scale** (next). The Embree backend removes the cost blocker:
   Room is now 1.7 s/view to rasterise and ~6 s/view fully shaded, against 20 s per cast before.
   F2's first slice is therefore a multi-view rig over the pruned Room, a per-face albedo solve on
   a training split, and a held-out-view PSNR, which measures whether the per-face model explains
   a 973k-face capture at all. What F2 cannot answer without a relight GT is whether the exported
   colours are albedo; the F0 measurement (N.L correlation 0.25) says they are baked radiance, so
   a real relight claim still needs a captured scene with two lighting conditions.

   **Answered 2026-11-28 (F9).** The capture with a known albedo — F2's Room
   geometry and rigs painted with a deterministic 8-cluster albedo — solves to
   0.934 median error from one condition with no prior, 0.828 from two (an 11%
   cut), and 0.582 -> 0.555 at the shipped prior. The unobserved 83% of the
   surface is the binding constraint, not the number of lights: a second capture
   campaign buys 3-5% accuracy, or outlier rejection (F4), and nothing more.

6. **F6 closed the shadow-map question; the next renderer decision is ray-traced visibility.**
   The GPU frame matches the CPU reference exactly on geometry, normals and N.L (corr 1.0000),
   and on binary shadow placement (0.992-1.0), but a shadow map cannot reproduce the ray-sampled
   penumbra: 25.6/25.8 dB on v000/v022 against the 30 dB gate, and bias, map size, tap count and
   PCSS all move it by < 0.01. If the next slice needs a frame that is numerically the reference,
   it has to ray-trace the sun term (engine RT shadows, or a compute ray marcher over an
   acceleration structure); otherwise use the F5 baked-irradiance path for static lights (11 ms
   at 640x480) and accept a shadow-map approximation only for moving ones. Do not spend another
   pass tuning PCF.

7. ~~**The solve transfers to two more classes; the lambda rule does not**~~ —
   **closed 2026-11-23 (F8), with a negative answer.** The rule was replaced as
   instructed and the replacement was tested on a class it never saw. Two
   data-only criteria were built and both fail: held-out view residual minimises
   three orders of magnitude from the albedo oracle (gallery 10 vs 3e4), and
   half-split albedo stability runs to the grid edge (1e6/1e5/1e4 vs
   1e3/1e3/1e4) because maximum self-consistency is reached by maximum
   smoothing. What ships instead is a parameterisation — `--smoothing-length
   METRES`, `lam_rel = (L/spacing)^2/deg` — so lambda is a stated tolerance
   rather than a swept constant. `L = 2 m` costs +5/0/+4% p90 on the three F7
   classes; on the new `atrium` class (prediction 210.5 written before the
   sweep) it costs 30%, because the optimum length also absorbs shading-model
   error. Do not re-derive a selector from held-out data; a defensible lambda
   needs either albedo GT or a stated tolerance.

## Layout

```
src/tsp/off_io.py       COFF/OFF reader, npz handoff, OBJ export, stats
src/tsp/prune.py        geometric weld, components, boundary metrics, area-weighted pruning
src/tsp/raster.py       CPU triangle rasteriser: projection, near clip, depth, barycentrics
src/tsp/rayraster.py    Embree primary-ray rasteriser, same contract, BVH cached per mesh
src/tsp/shade.py        Lambert shading, shadow maps, ray-sampled sun disc
src/tsp/albedo_prior.py mesh graph Laplacian prior for low-evidence albedo faces
src/tsp/indirect.py     single-bounce indirect gather with embree pair visibility
src/tsp/metrics.py      PSNR, SSIM, albedo RMSE, normal angular error
src/tsp/config.py       paths from env with fallbacks
blender/render_soup.py  F0: soup -> lit / albedo / normal / alpha-coverage renders
blender/build_synthetic.py  F1: ground-truth scene, rigs, views
blender/render_rigs.py  F2: render any soup from cameras.json + rigs.json (direct-only)
scripts/analyze_f0.py   F0 shading report
scripts/analyze_coverage.py  holes, silhouette parts, faceting, before/after deltas
scripts/validate_raster.py   rasteriser vs Blender albedo/normal passes, per view
scripts/validate_rayraster.py  Embree vs scanline: agreement per view, timing, Room scale
scripts/build_room_f2.py  F2: camera ring + two rigs for the Room capture, optional GT render
scripts/build_f9_twolight.py  F9: authored 8-cluster albedo on the Room soup + GT render
scripts/f3_twolight.py   two-condition albedo: one rig, the other, both with known/solved exposure
scripts/shade_validate.py    shaded GT albedo vs Cycles beauty, per view and rig
scripts/solve_albedo.py      per-face albedo solve, lambda sweep, held-out relight
scripts/ambient_const.py     scalar/occlusion/dark-fill ambient family fit, view split
scripts/indirect_gate.py     one-bounce cache gate with a fitted effective coefficient
scripts/f6_gpu_probe.py     GPU frame: geometry / sun / shadow-map timing on a soup
scripts/f6_validate.py      one-process CPU-vs-GPU channel gate: luminance, N.L, visibility
scripts/build_garden_f7.py  F7: Garden cameras/rigs + GT, and its pre-check
blender/build_synthetic.py  --class room|hall|gallery: authored-albedo sets with GT
blender/render_calib.py      one light at a time, for unit calibration
scripts/collect_evidence.py  copies the cited reports into evidence/ + sha256 manifest
scripts/smoke.sh        end-to-end check
tests/                  unit tests: IO, prune, metrics, shading, lambda rule, evidence
```

## Environment

Blender 4.5.16 LTS at `$BLENDER_BIN` (default `~/.local/share/blender/blender`).
Python venv `.venv` (3.11) with numpy, pillow, scikit-image via `uv`, plus `torch` CPU
(`uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu`).
No ROCm: the F1 scene is 5,582 triangles, so CPU is the cheap path.
The optional one-bounce cache needs `uv pip install --python .venv/bin/python trimesh embreex`
(`pip install -e .[indirect]` also works); `tsp.indirect` imports it lazily. The same two packages
back the Embree geometry backend (`TSP_RASTER_BACKEND=embree|auto`); without them the scanline
backend is the only option and remains the default. The capture-scale path also needs `pyamg`
(`pip install -e .[capture]`) for the albedo solve: a 973k-face sparse factorisation does not fit
in memory, while AMG-preconditioned CG converges to the same answer in seconds.

The GPU scripts need `moderngl` (EGL standalone context, no display server) on a machine with a
Mesa driver: `uv pip install --python .venv/bin/python moderngl`. On this host the context comes
up on the RX 7700S (`DRI_PRIME=1`); the F6 numbers are from that GPU.

## Run

```bash
./scripts/smoke.sh                       # full end-to-end check
.venv/bin/python -m tsp.off_io --help    # converter
.venv/bin/python -m tsp.prune analyze data/external/room.npz --weld-tol 0.01
.venv/bin/python -m tsp.prune prune data/external/room.npz data/derived/room_mild.npz \
  --weld-tol 0.01 --min-area-quantile 1 --component-coverage 0.9999
.venv/bin/python scripts/analyze_coverage.py --compare out/prune_raw out/prune_mild
$BLENDER_BIN --background --python blender/render_soup.py -- \
  --npz data/external/room.npz --out out/f0_room --target "0.35,2.76,-2.06" \
  --radius 9.49 --views "40,12,12.34;150,15,12.34" --res 640x360 --samples 16 --coverage
$BLENDER_BIN --background --python blender/check_direct_gt.py -- \
  --views v006,v014,v015,v020 --bounces 0 --out out/b0_check   # GT is direct-only
.venv/bin/python scripts/indirect_gate.py --rebuild              # one-bounce cache gate
DRI_PRIME=1 .venv/bin/python scripts/f6_validate.py              # GPU vs CPU channels, exit 1 on a named failure
DRI_PRIME=1 .venv/bin/python scripts/f6_gpu_probe.py \
  --scene data/external/room.npz --cams data/external/room_f2/cameras.json  # GPU frame cost
.venv/bin/python scripts/build_garden_f7.py --render                       # F7 dataset + Cycles GT
$BLENDER_BIN --background --python blender/build_synthetic.py -- \
  --class hall --out data/f7_hall --views 24 --no-specular                    # F7 second class
$BLENDER_BIN --background --python blender/build_synthetic.py -- \
  --class hall --soup data/f7_hall/scene.npz --out data/f7_hall --views 24 --no-specular
$BLENDER_BIN --background --python blender/build_synthetic.py -- \
  --class gallery --out data/f7_gallery --views 24 --no-specular                # third class
$BLENDER_BIN --background --python blender/build_synthetic.py -- \
  --class gallery --soup data/f7_gallery/scene.npz --out data/f7_gallery --views 24 --no-specular
.venv/bin/python scripts/solve_albedo.py --gt data/f7_hall --rig A \
  --relight-rig B --relight-views 6 --solver direct --out out/f7_hall_solve.json
.venv/bin/python scripts/solve_albedo.py --gt data/f7_gallery --rig A \
  --relight-rig B --relight-views 6 --solver direct --out out/f7_gallery_solve.json
TSP_RASTER_BACKEND=embree .venv/bin/python scripts/f3_twolight.py \
  --gt data/f9_twolight --adjacency knn --mode two_sided --shadow-fit robust \
  --samples 4 --lam 0,10,1000 --out out/f9_twolight.json      # F9, ~50 min of solves
```

## Handoff format

COFF is not importable by Blender or Godot, so the converter emits `.npz` with three arrays:

| key | shape | dtype | meaning |
|---|---|---|---|
| `verts` | (V,3) | float32 | vertex positions |
| `faces` | (F,3) | int32 | indices, 0-based |
| `colors` | (F,4) | uint8 | per-face sRGB RGBA |

The Blender scripts read that directly, so no external format can silently reinterpret colours.
