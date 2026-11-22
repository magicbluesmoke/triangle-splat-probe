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
