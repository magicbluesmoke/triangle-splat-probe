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

1. `build_synthetic.py` — Blender scene, 6 materials with known albedo/roughness, 24 camera views,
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

## Status (2026-11-21)

Scaffold is built and the pipeline is verified end to end on this host (Blender 4.5.16 LTS,
Cycles CPU, no display server). What exists and runs:

| Piece | State | Evidence |
|---|---|---|
| COFF/OFF -> npz handoff + OBJ export | working, tested | `tsp.off_io selftest`, 800 verts / 400 faces round-trip |
| F0 lit soup render (beauty/albedo/normal) | working | 2 views rendered, quantitative report generated |
| F0 quantitative analyzer | working | N·L correlation 0.71, fitted light within 24 deg of the key |
| F1 procedural GT scene (2 rigs, cameras, A/B) | working | `psnr(A,B)=9.98 dB`, `psnr(A,albedo)=14.75 dB` |
| F1 soup-driven GT (`--soup`) | working | same triangles the probe will optimise |
| Metrics + verdict gate | working, 13 tests | `pytest -q` green |
| Smoke harness with regression guards | working | `./scripts/smoke.sh` -> SMOKE OK |

Measured on the synthetic set (480x270, 64 samples, Cycles CPU):

```
rig A vs rig B          9.98 dB   -> the two lighting conditions are genuinely different
beauty vs albedo       14.75 dB   -> lighting is visible, not baked into the colour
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
next step here is geometric pruning (small-area triangles, disconnected components) and comparison
against the published reference renders.

## Known gaps

- **No differentiable rasteriser yet.** That is the second half of F1: fit per-triangle
  albedo/roughness against rig A, then evaluate under rig B. ~400 lines of plain PyTorch
  (project, SDF window, depth sort, composite) because no CUDA path exists on this GPU.
- **Raw COFF is fragmented and needs pruning** before it is fair to judge shading quality;
  opacity is lost in the export, so pruning must be geometric.
- **No frame timing.** Cycles is not an engine: F0 answers "does it read as a surface", not
  "what does it cost in ms". Frame budget needs the later Godot/Vulkan pass.

## Next actions

1. Download the published Room `.off`, convert, run F0 — first real-data facet test.
2. Write the PyTorch SDF-window rasteriser and the rig-A fitting loop.
3. Run the rig-B evaluation, apply `tsp.metrics.relight_verdict`, record the go/no-go.

## Layout

```
src/tsp/off_io.py       COFF/OFF reader, npz handoff, OBJ export, stats
src/tsp/metrics.py      PSNR, SSIM, albedo RMSE, normal angular error
src/tsp/config.py       paths from env with fallbacks
blender/render_soup.py  F0: soup -> lit / albedo / normal renders
blender/build_synthetic.py  F1: ground-truth scene, rigs, views
scripts/smoke.sh        end-to-end check
tests/                  unit tests for the IO + metrics
```

## Environment

Blender 4.5.16 LTS at `$BLENDER_BIN` (default `~/.local/share/blender/blender`).
Python venv `.venv` (3.11) with numpy, pillow, scikit-image via `uv`.

## Run

```bash
./scripts/smoke.sh                       # full end-to-end check
.venv/bin/python -m tsp.off_io --help    # converter
$BLENDER_BIN --background --python blender/render_soup.py -- --npz ... --out out/f0
```

## Handoff format

COFF is not importable by Blender or Godot, so the converter emits `.npz` with three arrays:

| key | shape | dtype | meaning |
|---|---|---|---|
| `verts` | (V,3) | float32 | vertex positions |
| `faces` | (F,3) | int32 | indices, 0-based |
| `colors` | (F,4) | uint8 | per-face sRGB RGBA |

The Blender scripts read that directly, so no external format can silently reinterpret colours.
