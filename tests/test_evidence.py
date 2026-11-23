"""The tracked evidence set must stay internally consistent and un-edited.

evidence/ exists so a checkout can reproduce the numbers the README claims
without re-running ten minutes of solves. That only holds if the files are what
the scripts produced, so the hash manifest is checked, and if they still agree
with each other - a hand-patched verdict is the failure mode worth catching.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "evidence"


def load(name):
    return json.loads((EV / name).read_text())


def test_manifest_matches_the_files_on_disk():
    manifest = load("MANIFEST.json")
    assert {r["file"] for r in manifest["files"]} == {
        "verdict.json",
        "shade_validate.json",
        "albedo_solve_flat.json",
        "rayraster_validate.json",
    }
    for rec in manifest["files"]:
        digest = hashlib.sha256((EV / rec["file"]).read_bytes()).hexdigest()
        assert digest == rec["sha256"], f"{rec['file']} changed since collection"


def test_verdict_agrees_with_the_reports_it_cites():
    verdict = load("verdict.json")
    views = load("shade_validate.json")["views"]
    solve = load("albedo_solve_flat.json")

    a = statistics.median(r["psnr_db"] for r in views if r["rig"] == "A")
    b = statistics.median(r["psnr_db"] for r in views if r["rig"] == "B")
    assert verdict["novel_a_db"] == pytest.approx(a, abs=0.01)
    assert verdict["rig_b_novel_db"] == pytest.approx(b, abs=0.01)
    assert verdict["relight_b_db"] == pytest.approx(solve["relight_median_db"], abs=0.01)
    assert verdict["lambda_rel"] == solve["chosen_lambda_rel"]

    diffs = [
        [m["solved"][i] - m["gt"][i] for i in range(3)] for m in solve["materials"]
    ]
    rmse = (sum(d * d for row in diffs for d in row) / (len(diffs) * 3)) ** 0.5
    assert verdict["albedo_rmse_material"] == pytest.approx(rmse, abs=1e-6)


def test_verdict_still_passes_every_gate():
    verdict = load("verdict.json")
    assert verdict["verdict"]["pass"] is True
    assert verdict["verdict"]["relight_within_3db"] is True
    assert verdict["verdict"]["albedo_ok"] is True
    assert verdict["verdict"]["normal_ok"] is True


def test_shade_validate_covers_every_view_and_both_rigs():
    views = load("shade_validate.json")["views"]
    keys = {(r["view"], r["rig"]) for r in views}
    assert len(keys) == 48, "expected 24 views x 2 rigs"
    assert len(views) == len(keys), "duplicate view/rig rows"
