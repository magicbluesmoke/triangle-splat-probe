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
        "f2_capture.json",
        "f3_twolight.json",
        "f4_outliers.json",
        "f5_frametime.json",
        "f6_validate.json",
        "f6_gpu_pcf.json",
        "f6_gpu_pcss.json",
        "f7_hall_solve.json",
        "f7_gallery_solve.json",
        "f8_atrium_sweep.json",
        "f8_atrium_length.json",
        "f8_selectors.json",
        "f9_twolight.json",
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


def test_f2_capture_report_backs_the_readme_claims():
    """Every F2 number in the README must be readable off the tracked JSON."""
    rep = load("f2_capture.json")
    assert rep["faces"] == 973048
    assert rep["adjacency"] == "knn"          # the capture shares no vertices
    assert rep["mode"] == "two_sided"         # 49% of normals are sign-flipped
    assert rep["shadow_fit"] == "robust"      # the AABB is 14x the room
    assert 0.15 < rep["seen_fraction"] < 0.19  # 16.9% of faces observed
    assert rep["solver_info"]["rel_residual_max"] < 1e-8
    relight = rep["relight_gain_matched"]["median_db"]
    ceiling = rep["reference_capture_colours"]["relight_gain_matched"]["median_db"]
    assert 20.0 < relight < 35.0
    # the claim that solving beats reusing the capture's baked colours
    assert relight > ceiling
    # the claim that per-face albedo is not identifiable from one lighting
    assert rep["albedo_scale"]["median_rel_err"] > 0.5


def test_f3_report_backs_the_two_condition_claims():
    """F3's claim is a comparison, so both rows must be in the file."""
    rep = load("f3_twolight.json")
    blocks = rep["by_lambda"]
    assert set(blocks) == {"0", "1000"}
    bare = blocks["0"]["albedo_scaled_median_err"]
    prior = blocks["1000"]["albedo_scaled_median_err"]
    # without the prior, pooling two conditions cuts the median error >15%
    assert blocks["0"]["joint_gain_vs_best_single"] < 0.85
    # with it, the second condition adds nothing: the two fix the same faces
    assert blocks["1000"]["joint_gain_vs_best_single"] > 0.95
    # and the unknown exposure is not what limits the estimate
    assert abs(bare["joint_unknown_scale"] - bare["joint_known_scale"]) < 0.02
    assert prior["single_A"] < bare["single_A"]


def test_f4_report_backs_the_outlier_claims():
    """Two conditions cannot outvote an outlier; three can."""
    rep = load("f4_outliers.json")
    assert rep["corrupted_faces"] > 100
    two, three = rep["results"]["k2"], rep["results"]["k3"]
    assert abs(two["robust_gain"] - 1.0) < 1e-6, "K=2 reweighting must be a no-op"
    assert three["robust_gain"] < 0.5, "K=3 must cut the corrupted-face error"
    assert three["robust"]["corrupted"] < 0.5 * three["plain"]["corrupted"]
    # the clean faces must not be harmed by the reweighting
    assert three["robust"]["clean"] <= three["plain"]["clean"] * 1.05


def test_f5_report_backs_the_frame_budget_claim():
    """The README calls the model non-interactive and blames per-pixel shading."""
    rep = load("f5_frametime.json")
    assert rep["faces"] > 900_000
    rows = {(r["backend"], r["rig"], tuple(r["res"])): r for r in rep["shade"]}
    sun = rows[("embree", "sun", (640, 480))]
    point = rows[("embree", "two_point", (1920, 1080))]
    assert sun["seconds"] > 3.0, "the model is not interactive at 640x480"
    assert point["seconds"] > sun["seconds"] * 4
    # geometry is a small fraction of the frame: the cost is shading, not raster
    geom = {tuple(g["res"]): g["seconds"] for g in rep["geometry_only"]}
    assert geom[(640, 480)] < 0.1 * sun["seconds"]


def test_f6_report_backs_the_gpu_channel_claim():
    """The GPU matches N.L exactly and fails only the penumbra, by name."""
    rep = load("f6_validate.json")
    assert rep["pins"]["SUN_VIS_MODE"] == "ray"
    assert rep["pins"]["gpu_shadow_mode"] == "pcss"
    views = {v["view"]: v for v in rep["views"]}
    assert rep["ok"] is False
    # exact on the shared quantities
    for v in views.values():
        assert v["metrics"]["coverage"]["iou"] > 0.999
        assert v["metrics"]["ndotl"]["mae"] < 1e-4
        assert v["metrics"]["ndotl"]["corr"] > 0.9999
    # binary shadow placement is right; the residual is the penumbra ramp
    for v in views.values():
        assert v["metrics"]["vis"]["binary_agreement"] >= 0.99
        assert v["metrics"]["vis"]["penumbra_mae"] > 0.05
    # the failures name a channel rather than a bare bit
    assert any(f.startswith("lum:") for f in views["v000"]["fails"])
    assert any(f.startswith("lum:") for f in views["v022"]["fails"])
    assert views["v006"]["fails"] == [] and views["v014"]["fails"] == []


def test_f6_timing_report_backs_the_shadow_cost_claim():
    """A soft shadow map is 3-13x the unshadowed frame; geometry is not the cost."""
    def rows(name):
        rep = load(name)
        assert rep["faces"] > 900_000
        return {(r["config"], tuple(r["res"])): r["ms_per_frame"] for r in rep["rows"]}

    pcf, pcss = rows("f6_gpu_pcf.json"), rows("f6_gpu_pcss.json")
    assert pcf[("sun_shadow", (640, 480))] < pcss[("sun_shadow", (640, 480))]
    for r in ((640, 480), (1920, 1080)):
        assert pcss[("sun_shadow", r)] > 3.0 * pcss[("sun_direct", r)]
        assert pcss[("geometry", r)] < 0.5 * pcss[("sun_direct", r)]
    # at 1080p the fragment work dwarfs the draw
    assert pcss[("geometry", (1920, 1080))] < 0.1 * pcss[("sun_direct", (1920, 1080))]


def test_f7_hall_report_backs_the_transfer_claim():
    """README claims the second class transfers: lower albedo error, relight within 3 dB."""
    hall = load("f7_hall_solve.json")
    room = load("albedo_solve_flat.json")

    # same protocol, so the two reports must be directly comparable
    assert hall["stats"]["faces"] > room["stats"]["faces"], "the hall is the larger class"
    assert hall["albedo_median_rel_err"] < room["albedo_median_rel_err"], "transfer claim: hall error lower"
    assert hall["relight_median_db"] > room["relight_median_db"] - 3.0, (
        "F1 gate: held-out relight within 3 dB of the room"
    )

    # the lambda caveat in the README: no interior minimum, so a future run whose
    # held-out minimum moves inside the grid contradicts the text
    sweep = [r for r in hall["sweep"] if r["heldout_faces"]["faces"]]
    holdout = [r["heldout_faces"]["median_rel_err"] for r in sweep]
    argmin = min(range(len(holdout)), key=holdout.__getitem__)
    assert argmin == len(holdout) - 1, "README says the hall's held-out minimum is at the grid edge, not inside it"
    weak = [r["weak_190"]["median_rel_err"] for r in sweep]
    assert min(range(len(weak)), key=weak.__getitem__) < argmin, "README says the weak-band minimum is interior"
    assert hall["chosen_lambda_rel"] > room["chosen_lambda_rel"], "README says the guard lands higher on the hall"
    relight = [r["relight"]["median_db"] for r in sweep]
    assert max(relight) - min(relight) < 0.2, "README says the sweep relight proxy is flat"


def test_f7_third_class_shows_the_selection_rule_is_not_about_coverage():
    """README claims three classes give three different held-out argmins.

    If a future run makes them agree, the "replace the rule" recommendation is
    not supported by the evidence any more and the text must change.
    """
    room = load("albedo_solve_flat.json")
    hall = load("f7_hall_solve.json")
    gallery = load("f7_gallery_solve.json")

    def argmin_rel(rep):
        sweep = [r for r in rep["sweep"] if r["heldout_faces"]["faces"]]
        vals = [r["heldout_faces"]["median_rel_err"] for r in sweep]
        return sweep[min(range(len(vals)), key=vals.__getitem__)]["lambda_rel"], sweep

    room_lam, _ = argmin_rel(room)
    hall_lam, hall_sweep = argmin_rel(hall)
    gal_lam, gal_sweep = argmin_rel(gallery)

    # the README's table: the held-out minimum is at a boundary on two classes
    # and at zero prior on the third - never interior, so never the selector
    assert room_lam == max(r["lambda_rel"] for r in room["sweep"]), "room: minimum at the grid edge"
    assert hall_lam == max(r["lambda_rel"] for r in hall_sweep), "hall: minimum at the grid edge"
    assert gal_lam == pytest.approx(0.0), "gallery: minimum at no prior"
    assert {room_lam, gal_lam, hall_lam} == {0.0, max(r["lambda_rel"] for r in room["sweep"])}, (
        "README says the optimum sits at two boundaries: zero prior on the gallery, the grid edge elsewhere"
    )
    assert gal_lam != room_lam, "coverage does not order the rule: 63% flips the boundary"

    # and no class is selected by its minimum: the p90 tiebreak decides
    for rep in (room, hall, gallery):
        chosen = rep["chosen_lambda_rel"]
        lo, hi = min(rep["sweep"][2]["lambda_rel"], 1e3), 1e5
        assert lo <= chosen <= hi, "README says every chosen lambda is an interior plateau value"

    # the gallery's albedo error must improve while its held-out criterion does
    # not - that is the reason the rule is being replaced
    by_lam = {r["lambda_rel"]: r for r in gal_sweep}
    assert by_lam[1e5]["all_seen"]["median_rel_err"] < by_lam[0.0]["all_seen"]["median_rel_err"]
    assert by_lam[1e5]["heldout_faces"]["median_rel_err"] > by_lam[0.0]["heldout_faces"]["median_rel_err"]

    # coverage must straddle: the claim is that coverage does not order the rule
    cov = {
        "room": room["stats"]["seen_faces"] / room["stats"]["faces"],
        "hall": hall["stats"]["seen_faces"] / hall["stats"]["faces"],
        "gallery": gallery["stats"]["seen_faces"] / gallery["stats"]["faces"],
    }
    assert cov["hall"] < cov["gallery"] < cov["room"]


def test_f8_atrium_backs_the_smoothing_length_claim():
    """F8: the rule must compute, must have been predicted first, and must cost
    what the README says on a class it never saw."""
    sweep = load("f8_atrium_sweep.json")
    rule = load("f8_atrium_length.json")
    sel = load("f8_selectors.json")

    assert sweep["stats"]["faces"] == 10844
    assert 0.60 < sweep["stats"]["seen_faces"] / sweep["stats"]["faces"] < 0.66

    # the albedo oracle: p90 minimum on the full sweep
    best = min(sweep["sweep"], key=lambda r: r["all_seen"]["p90_rel_err"])
    assert best["lambda_rel"] == pytest.approx(1e4)
    assert best["all_seen"]["p90_rel_err"] == pytest.approx(0.0743, abs=1e-3)

    # the rule's lambda is exactly the reported formula applied to this mesh
    st = rule["smoothing_length"]
    assert rule["lambda_rule"] == "smoothing_length"
    expected = (st["smoothing_length_m"] / st["spacing_m"]) ** 2 / st["median_degree"]
    assert rule["chosen_lambda_rel"] == pytest.approx(expected, rel=1e-3)
    assert rule["chosen_lambda_rel"] == pytest.approx(210.5, abs=1.0)

    # and it costs more than the oracle, by the amount the README states
    regret = rule["albedo_p90_rel_err"] - best["all_seen"]["p90_rel_err"]
    assert regret == pytest.approx(0.0221, abs=1e-3)
    assert rule["albedo_p90_rel_err"] > best["all_seen"]["p90_rel_err"]

    # the selectors report must carry the rejection evidence it is cited for
    flat = sel["criterion_1_heldout_view_residual"]["relight_flatness"]
    assert all(flat[c]["spread_db"] < 1.0 for c in flat), \
        "view residual can only be rejected if relight is flat in lambda"
    half = sel["criterion_2_half_split_stability"]["classes"]
    assert sum(c["split_argmin_lambda_rel"] == c["albedo_oracle_lambda_rel"] for c in half) < len(half), \
        "the README claims half-split stability fails on at least one class"
