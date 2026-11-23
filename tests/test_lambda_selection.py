"""The regularisation-strength decision rule (scripts/solve_albedo.choose_lambda).

The rule is the only place a hyper-parameter is chosen, so it is pinned here:
held-out p90 is primary, a median guard stops a tail win at the cost of the
typical face, and lambdas whose relight score is materially worse than the
unregularised baseline are not candidates at all.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "solve_albedo", Path(__file__).resolve().parents[1] / "scripts" / "solve_albedo.py"
)
solve_albedo = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(solve_albedo)
choose_lambda = solve_albedo.choose_lambda


def row(lam, relight, med, p90, weak=None):
    return {
        "lambda": lam,
        "lambda_rel": lam,
        "relight": {"median_db": relight},
        "heldout_faces": {"median_rel_err": med, "p90_rel_err": p90},
        "all_seen": {"median_rel_err": weak if weak is not None else med},
    }


BASE = row(0.0, 28.0, 0.30, 0.90)


def test_p90_wins_when_median_disagrees():
    # the real gt24_flat shape: 1000 has the better median, 1e4 the better tail
    sweep = [BASE, row(1e3, 30.4, 0.019, 0.082), row(1e4, 31.3, 0.022, 0.050)]
    chosen, flat = choose_lambda(sweep)
    assert chosen["lambda"] == 1e4
    assert flat is False


def test_median_guard_rejects_tail_win_at_cost_of_typical_face():
    # best p90 but the median is 2x the best: guard excludes it
    sweep = [BASE, row(1e3, 30.4, 0.019, 0.082), row(1e4, 31.3, 0.040, 0.010)]
    chosen, _ = choose_lambda(sweep)
    assert chosen["lambda"] == 1e3


def test_relight_below_the_baseline_is_not_feasible():
    # feasibility is relative to the unregularised baseline (0.1 dB slack), so a
    # prior that costs relight is never chosen however good its albedo tail
    sweep = [BASE, row(1e3, 30.4, 0.019, 0.082), row(1e6, 27.5, 0.010, 0.001)]
    chosen, _ = choose_lambda(sweep)
    assert chosen["lambda"] == 1e3


def test_unregularised_wins_when_nothing_is_feasible():
    sweep = [BASE, row(1e3, 27.0, 0.019, 0.082)]
    chosen, _ = choose_lambda(sweep)
    assert chosen["lambda"] == 0.0


def test_flat_curve_is_reported():
    sweep = [BASE, row(1e3, 30.4, 0.020, 0.08), row(1e4, 31.3, 0.0201, 0.05)]
    _, flat = choose_lambda(sweep)
    assert flat is True


def test_tie_breaks_towards_the_smaller_lambda():
    sweep = [BASE, row(1e3, 30.4, 0.020, 0.05), row(1e4, 31.3, 0.020, 0.05)]
    chosen, _ = choose_lambda(sweep)
    assert chosen["lambda"] == 1e3


@pytest.mark.parametrize("name", ["none"])
def test_no_prior_returns_baseline(name):
    sweep = [BASE, row(1e3, 30.4, 0.019, 0.082)]
    chosen, _ = choose_lambda(sweep, prior_name=name)
    assert chosen["lambda"] == 0.0


# --- F8: lambda from a smoothing length in metres ---------------------------

import numpy as np  # noqa: E402

import tsp.albedo_prior as prior  # noqa: E402


def grid_mesh(spacing: float, n: int = 4):
    """n x n triangulated plane with a known centroid spacing and degree."""
    xs = np.arange(n, dtype=np.float64) * spacing
    verts = np.array([[x, y, 0.0] for y in xs for x in xs])
    faces = []
    for r in range(n - 1):
        for c in range(n - 1):
            a = r * n + c
            faces.append([a, a + 1, a + n])
            faces.append([a + 1, a + n + 1, a + n])
    faces = np.asarray(faces, dtype=np.int64)
    return verts, faces, prior.face_adjacency_welded(verts, faces, decimals=9)


def test_smoothing_length_prediction_matches_the_formula():
    verts, faces, edges = grid_mesh(0.25)
    lam, st = prior.smoothing_length_lambda(verts, faces, edges, None,
                                            np.ones(len(faces)), 1.0)
    expected = (1.0 / st["spacing_m"]) ** 2 / st["median_degree"]
    assert lam == pytest.approx(expected, rel=1e-4)
    # centroid-to-centroid across the split quad is shorter than the quad edge
    assert 0.15 < st["spacing_m"] < 0.25


def test_smoothing_length_is_quadratic_in_the_length():
    verts, faces, edges = grid_mesh(0.25)
    seen = np.ones(len(faces))
    a, _ = prior.smoothing_length_lambda(verts, faces, edges, None, seen, 1.0)
    b, _ = prior.smoothing_length_lambda(verts, faces, edges, None, seen, 2.0)
    assert b == pytest.approx(4.0 * a, rel=1e-12)


def test_smoothing_length_has_no_edges_to_regularise():
    verts, faces, _ = grid_mesh(0.25)
    lam, st = prior.smoothing_length_lambda(verts, faces, (np.array([]), np.array([])),
                                            None, np.ones(len(faces)), 2.0)
    assert lam == 0.0 and "no adjacency" in st["note"]


def test_finer_mesh_gets_a_larger_relative_lambda():
    # same stated length, smaller faces -> more graph steps -> larger lambda
    v1, f1, e1 = grid_mesh(0.25)
    v2, f2, e2 = grid_mesh(0.10)
    coarse, _ = prior.smoothing_length_lambda(v1, f1, e1, None, np.ones(len(f1)), 2.0)
    fine, _ = prior.smoothing_length_lambda(v2, f2, e2, None, np.ones(len(f2)), 2.0)
    assert fine > coarse
