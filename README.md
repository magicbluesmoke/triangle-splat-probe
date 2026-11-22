# triangle-splat-probe

Minimum-viable experiment for **shaded triangle splatting**. Answers one question, cheaply:

> Can a triangle-splat scene be lit by a normal renderer's lights, and can its albedo be
> separated from the illumination it was captured under?

Everything else (LOD, streaming, OIT, engine plugins, animation) is deliberately out of scope.

Design rationale, gates and schedule: `~/Documents/06_Reference/Research/Triangle-Splatting-Game-Viability.md`.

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

## Status (2026-11-22)

Scaffold is built and the pipeline is verified end to end on this host (Blender 4.5.16 LTS,
Cycles CPU, no display server). What exists and runs:

| Piece | State | Evidence |
|---|---|---|
| COFF/OFF -> npz handoff + OBJ export | working, tested | `tsp.off_io selftest`, 800 verts / 400 faces round-trip |
| F0 lit soup render (beauty/albedo/normal) | working | 2 views rendered, quantitative report generated |
| F0 quantitative analyzer | working | N·L correlation 0.71, fitted light within 24 deg of the key |
| F1 GT set: 24 views, 2 rigs, soup geometry | working | `data/gt24` (96 renders, direct-only Cycles); `psnr(A,B)=9.32 dB` |
| F1 CPU rasteriser (geometry pass) | working, 8 tests | 24/24 views; albedo PSNR 34.4-55.4 dB, normal error 0.5 deg median |
| F1 shading pass (soft shadows, smooth normals) | WIP, 7 tests | rig A 15.5 dB / rig B 17.4 dB median vs Cycles; exposure ratio 1.01-1.13 |
| Geometric prune + coverage metrics | working, 19 tests | `tsp.prune` CLI, `scripts/analyze_coverage.py` |
| Metrics + verdict gate | working | `tsp.metrics.relight_verdict`, `pytest -q` green (34 tests) |
| Smoke harness with regression guards | working | `./scripts/smoke.sh` -> SMOKE OK, includes raster validation |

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
so exposure and albedo are right; the error is in the **shadow boundary placement**
and in views 12-19, where the camera looks at outside-facing walls and the model
over-lights them by up to 1.8x. The two-sided shading convention is the open
question: `|N.L|` beats a viewer-facing normal on the closed-box views but not on
the back views. Resolve that before trusting any albedo fitted through this pass.

The GT is now rendered with `max_bounces = 0` and world strength 0: global
illumination would otherwise be absorbed into the fitted albedo and the probe would
measure the wrong thing.

## Known gaps

- **Shading convention unresolved.** Direct Lambert with soft shadows is in place, but the
  two-sided normal convention and the area-panel shadow shape still cost 3-9 dB against Cycles.
  Fix that before fitting albedo, or the albedo will absorb the error.
- **No anti-aliasing.** Pixels are binary covered; edge pixels account for a few dB of the gap.
- **Raw COFF has no shared vertices.** Every triangle is written with its own three vertices, so
  connectivity only exists after a geometric weld; `tsp.prune` welds at a stated tolerance and the
  pruning result is insensitive to it at the area levels used here. Opacity is lost in the export,
  so the paper's opacity-based prune cannot be reproduced — only this geometric stand-in.
- **No frame timing.** Cycles is not an engine: F0 answers "does it read as a surface", not
  "what does it cost in ms". Frame budget needs the later Godot/Vulkan pass.

## Next actions

1. Settle the two-sided shading convention against the isolated per-light renders, then
   re-check rig A/B PSNR (target > 22 dB before fitting).
2. Solve per-face albedo under rig A (diffuse-only closed form first; add GGX only if albedo
   RMSE misses 0.05), then run rig B through `tsp.metrics.relight_verdict`.

## Layout

```
src/tsp/off_io.py       COFF/OFF reader, npz handoff, OBJ export, stats
src/tsp/prune.py        geometric weld, components, boundary metrics, area-weighted pruning
src/tsp/raster.py       CPU triangle rasteriser: projection, near clip, depth, barycentrics
src/tsp/shade.py        Lambert + soft-shadow shading, light parsing, cube shadow maps
src/tsp/metrics.py      PSNR, SSIM, albedo RMSE, normal angular error
src/tsp/config.py       paths from env with fallbacks
blender/render_soup.py  F0: soup -> lit / albedo / normal / alpha-coverage renders
blender/build_synthetic.py  F1: ground-truth scene, rigs, views
scripts/analyze_f0.py   F0 shading report
scripts/analyze_coverage.py  holes, silhouette parts, faceting, before/after deltas
scripts/validate_raster.py   rasteriser vs Blender albedo/normal passes, per view
scripts/shade_validate.py    shaded GT albedo vs Cycles beauty, per view and rig
blender/render_calib.py      one light at a time, for unit calibration
scripts/smoke.sh        end-to-end check
tests/                  unit tests for the IO, prune and metrics
```

## Environment

Blender 4.5.16 LTS at `$BLENDER_BIN` (default `~/.local/share/blender/blender`).
Python venv `.venv` (3.11) with numpy, pillow, scikit-image via `uv`, plus `torch` CPU
(`uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu`).
No ROCm: the F1 scene is 5,582 triangles, so CPU is the cheap path.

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
```

## Handoff format

COFF is not importable by Blender or Godot, so the converter emits `.npz` with three arrays:

| key | shape | dtype | meaning |
|---|---|---|---|
| `verts` | (V,3) | float32 | vertex positions |
| `faces` | (F,3) | int32 | indices, 0-based |
| `colors` | (F,4) | uint8 | per-face sRGB RGBA |

The Blender scripts read that directly, so no external format can silently reinterpret colours.
