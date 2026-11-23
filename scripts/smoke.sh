#!/usr/bin/env bash
# End-to-end smoke test: IO -> Blender lit render -> synthetic ground-truth scene -> unit tests.
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$PWD"
PY="${PY:-$ROOT/.venv/bin/python}"
BLENDER="${BLENDER_BIN:-$HOME/.local/share/blender/blender}"
RES="${RES:-320x180}"
SAMPLES="${SAMPLES:-8}"

[[ -x "$PY" ]] || { echo "FATAL: no venv python at $PY"; exit 1; }
[[ -x "$BLENDER" ]] || { echo "FATAL: no blender at $BLENDER (set BLENDER_BIN)"; exit 1; }

echo "== 1. COFF/npz selftest"
$PY -m tsp.off_io selftest --dir data/selftest --n 400

echo
echo "== 2. F0 lit soup render (one view, ${RES}, ${SAMPLES} samples)"
rm -rf out/f0
$BLENDER --background --python blender/render_soup.py -- \
  --npz data/selftest/synth.npz --out out/f0 --views "30,18,1.0;95,22,1.15" \
  --res "$RES" --samples "$SAMPLES" --flat-samples 2 --coverage 2>&1 | grep -E "TSP_STATS|Error|Traceback" || true

echo
echo "== 2b. F0 quantitative report"
$PY scripts/analyze_f0.py --dir out/f0 --out out/f0/report.json | tail -40

echo
echo "== 2c. geometric prune + coverage metrics on the same soup"
$PY -m tsp.prune prune data/selftest/synth.npz out/prune/synth.npz \
  --weld-tol 1e-3 --min-area-quantile 1 --component-coverage 0.999
$PY scripts/analyze_coverage.py --dir out/f0 > out/f0/coverage.json
head -20 out/f0/coverage.json

echo
echo "== 3. F1 synthetic ground truth (2 views)"
rm -rf data/synthetic
$BLENDER --background --python blender/build_synthetic.py -- \
  --out data/synthetic --views 2 --res "$RES" --samples "$SAMPLES" --flat-samples 2 2>&1 \
  | grep -E "TSP_STATS|TSP_VIEW|Error|Traceback" || true

echo
echo "== 3b. F1 soup-driven ground truth (same geometry the probe will optimise)"
rm -rf data/soup_gt
$BLENDER --background --python blender/build_synthetic.py -- \
  --soup data/synthetic/scene.npz --out data/soup_gt --views 2 --res "$RES" --samples "$SAMPLES" 2>&1 \
  | grep -E "TSP_STATS|Error|Traceback" || true

echo
echo "== 3c. rasteriser vs Blender geometry passes (albedo + normal)"
$PY scripts/validate_raster.py --gt data/soup_gt --out out/smoke_raster.json | tail -2
$PY - <<'PYEOF'
import json, sys
s = json.load(open("out/smoke_raster.json"))["summary"]
print("  ", s)
if not s["pass"]:
    sys.exit("rasteriser does not reproduce the GT geometry passes")
PYEOF

echo
echo "== 3d. embree backend agrees with the scanline pass"
$PY scripts/validate_rayraster.py --limit 4 --out out/smoke_rayraster.json | tail -3
$PY - <<'PYEOF'
import json, sys
rep = json.load(open("out/smoke_rayraster.json"))
for s in rep["sets"]:
    m = s["summary"]
    print("  ", s["gt"], m["worst_face_id_agreement"], m["max_disagree_px"])
    if m["worst_face_id_agreement"] < 0.9999:
        sys.exit("embree backend disagrees with the scanline rasteriser")
PYEOF

echo
echo "== 4. verify artifacts"
$PY - <<'EOF'
import json, sys
from pathlib import Path
from tsp import config, metrics

fails = []
def need(p, min_bytes=1000):
    p = Path(p)
    if not p.exists() or p.stat().st_size < min_bytes:
        fails.append(f"missing/too small: {p}")
        return
    print(f"  ok {p.name:<28} {p.stat().st_size/1024:7.1f} KB")

f0 = Path("out/f0")
for tag in ("beauty", "albedo", "normal", "alpha"):
    need(f0 / f"synth_v00_{tag}.png")
need(f0 / "render_stats.json", 200)
need(f0 / "coverage.json", 50)
need(Path("out/prune/synth.npz"), 1000)
need(Path("out/prune/synth.prune.json"), 200)

gt = Path("data/synthetic")
need(gt / "scene.npz", 2000)
need(gt / "cameras.json", 50)
need(gt / "rigs.json", 50)
for tag in ("A", "B", "albedo", "normal"):
    need(gt / "gt" / f"v000_{tag}.png")

# cross-check: albedo pass of the synthetic scene must be rig independent
a = metrics._to_float(__import__("PIL.Image", fromlist=["Image"]).open(gt/"gt"/"v000_albedo.png"))
print(f"  albedo pass mean luminance {a.mean():.3f}")

# regression guards for the three bugs this pipeline has already had:
# 1) flat-pass materials leaking into beauty, 2) normal pass silently aliasing albedo,
# 3) a rig that is identical to the albedo (i.e. no lighting at all)
from PIL import Image
import numpy as np
sg = Path("data/soup_gt/gt")
need(sg / "v000_A.png")
need(sg / "v000_normal.png")
ld = lambda p: np.asarray(Image.open(p).convert("RGB"))
A, B = ld(sg / "v000_A.png"), ld(sg / "v000_B.png")
ALB, NRM = ld(sg / "v000_albedo.png"), ld(sg / "v000_normal.png")
if np.array_equal(ALB, NRM):
    fails.append("albedo pass is byte-identical to normal pass (material swap failed)")
if np.array_equal(A, ALB):
    fails.append("beauty pass is byte-identical to albedo (lighting absent)")
p_ab = metrics.psnr(A, B)
p_al = metrics.psnr(A, ALB)
print(f"  psnr(A,B)      {p_ab:5.2f} dB  -> rigs must differ")
print(f"  psnr(A,albedo) {p_al:5.2f} dB  -> lighting must be visible")
if p_ab > 25:
    fails.append(f"rig A and rig B are nearly identical ({p_ab:.1f} dB)")
if p_al > 25:
    fails.append(f"beauty nearly equals albedo, lighting missing ({p_al:.1f} dB)")

if fails:
    print("\nFAILED:")
    for f in fails:
        print("  -", f)
    sys.exit(1)
print("\nALL ARTIFACTS PRESENT")
EOF

echo
echo "== 5. unit tests"
$PY -m pytest -q tests

echo
echo "SMOKE OK"
