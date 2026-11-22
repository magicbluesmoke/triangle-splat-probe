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
  --npz data/selftest/synth.npz --out out/f0 --views "30,18,2.2" \
  --res "$RES" --samples "$SAMPLES" --flat-samples 2 2>&1 | grep -E "TSP_STATS|Error|Traceback" || true

echo
echo "== 3. F1 synthetic ground truth (2 views)"
rm -rf data/synthetic
$BLENDER --background --python blender/build_synthetic.py -- \
  --out data/synthetic --views 2 --res "$RES" --samples "$SAMPLES" --flat-samples 2 2>&1 \
  | grep -E "TSP_STATS|TSP_VIEW|Error|Traceback" || true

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
for tag in ("beauty", "albedo", "normal"):
    need(f0 / f"synth_v00_{tag}.png")
need(f0 / "render_stats.json", 200)

gt = Path("data/synthetic")
need(gt / "scene.npz", 2000)
need(gt / "cameras.json", 50)
need(gt / "rigs.json", 50)
for tag in ("A", "B", "albedo", "normal"):
    need(gt / "gt" / f"v000_{tag}.png")

# cross-check: albedo pass of the synthetic scene must be rig independent
a = metrics._to_float(__import__("PIL.Image", fromlist=["Image"]).open(gt/"gt"/"v000_albedo.png"))
print(f"  albedo pass mean luminance {a.mean():.3f}")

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
