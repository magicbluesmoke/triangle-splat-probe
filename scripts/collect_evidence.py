"""Copy the reports a README claim cites into evidence/ and fingerprint them.

out/ stays gitignored (1.8 GB of renders and scratch sweeps), but a handful of
small JSONs are the evidence behind the shipped numbers. This script is the only
thing that writes evidence/, and it writes exactly the allowlist below: a glob
would slowly pull in scratch reports, which is how a stale artifact starts
looking authoritative.

Run it after a measurement you intend to keep, then commit code and evidence
together so the claim and its data move in the same commit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

# The evidence set. Add a name here only when a README claim cites it, and
# delete the name when the claim stops being made - an orphaned file here reads
# as current fact.
ALLOWLIST = (
    "verdict.json",  # F1 gate result
    "shade_validate.json",  # 24 views x 2 rigs PSNR table
    "albedo_solve_flat.json",  # lambda sweep + chosen lambda + relight
    "rayraster_validate.json",  # Embree backend vs the scanline pass, gate + Room
    "f2_capture.json",  # F2 capture-scale solve: sweep, held-out relight, ceiling row
    "f3_twolight.json",  # F3 two-condition albedo: known vs unknown exposure, with/without prior
    "f4_outliers.json",  # F4 outlier rejection: two conditions cannot, three can
    "f5_frametime.json",  # F5 per-frame cost of the analytic model at capture scale
    "f6_validate.json",  # F6 CPU-vs-GPU channel gate: the named failures and the per-view table
    "f6_gpu_pcf.json",  # F6 GPU frame cost, 3x3 PCF shadow map
    "f6_gpu_pcss.json",  # F6 GPU frame cost, PCSS shadow map
    "f7_hall_solve.json",  # F7 second class: sweep, chosen lambda, held-out relight
    "f7_gallery_solve.json",  # F7 third class: the held-out minimum at zero prior
    "f8_atrium_sweep.json",  # F8 fourth class: full sweep + oracle argmin
    "f8_atrium_length.json",  # F8 the smoothing-length rule on a class it never saw
    "f8_selectors.json",  # F8 the two rejected selectors, with the curves that reject them
    "f9_twolight.json",  # F9 two-condition albedo at capture scale against authored albedo
)

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_head() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def collect(out_dir: Path, evidence_dir: Path) -> list[dict]:
    evidence_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for name in ALLOWLIST:
        src = out_dir / name
        if not src.exists():
            raise SystemExit(f"missing {src} - run the measurement first")
        dst = evidence_dir / name
        shutil.copyfile(src, dst)
        records.append(
            {
                "file": name,
                "source": str(src.relative_to(ROOT)),
                "bytes": dst.stat().st_size,
                "sha256": sha256(dst),
                "source_mtime": datetime.fromtimestamp(
                    src.stat().st_mtime, tz=UTC
                ).isoformat(timespec="seconds"),
            }
        )
    return records


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="out")
    ap.add_argument("--evidence", default="evidence")
    args = ap.parse_args(argv)

    records = collect(ROOT / args.out, ROOT / args.evidence)
    manifest = {
        "commit": git_head(),
        "collected_utc": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "files": records,
    }
    (ROOT / args.evidence / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    for r in records:
        print(f"{r['file']:26s} {r['bytes']:7d} bytes  {r['sha256'][:12]}")
    print(f"commit {manifest['commit']}, {len(records)} files -> {args.evidence}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
