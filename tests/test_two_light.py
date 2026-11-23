"""Multi-condition albedo solve: what a second lighting condition buys.

The claims under test are algebraic, so the pools here are built analytically:
``atb_f = sigma_f * ata_f * a_true / pi`` is exactly what pooling produces when
the observation is the true albedo times the model irradiance times a per-face
error field ``sigma_f``. That isolates the question from shading noise.

The three claims:
1. Two conditions with a *known* scale recover the albedo exactly (the pool is
   the ordinary normal equations, twice).
2. With an unknown per-condition scale, the albedo is recovered up to one global
   factor - shape is identifiable, scale is not - so the metric is the error
   after the best single scale.
3. The value of the second condition is *independence*: a per-face error that is
   different in each condition averages out, one that is identical in both does
   not move at all.
"""

from __future__ import annotations

import numpy as np

from tsp import two_light as tl

K = 3


def _pools(a_true, sigmas, ata_scale=1e3):
    pools = []
    for sig in sigmas:
        ata = np.full_like(a_true, ata_scale)
        atb = sig[:, None] * ata * a_true / np.pi
        pools.append({"ata": ata, "atb": atb})
    return pools


def _edges(n, k=K):
    """A strip graph, so the solve is a real sparse system, not 1x1 blocks."""
    i = np.arange(n - k, dtype=np.int64)
    return i, i + k


def _scaled_err(estimate, truth):
    """Relative error after the best single scale factor (the identifiable part)."""
    g = float((estimate * truth).sum() / max((estimate ** 2).sum(), 1e-12))
    return float(np.median(np.abs(g * estimate - truth) / np.maximum(np.abs(truth), 1e-9)))


def _run(sigmas, unknown_scale, n=200):
    rng = np.random.default_rng(1)
    a_true = rng.uniform(0.15, 0.85, size=(n, 3))
    pools = _pools(a_true, sigmas)
    res = tl.joint_solve(pools, _edges(n), lam=0.0, unknown_scale=unknown_scale,
                         solver="direct", iters=30)
    return a_true, res["albedo"], res


def test_two_known_conditions_recover_the_albedo_exactly():
    rng = np.random.default_rng(0)
    n = 60
    a_true = rng.uniform(0.1, 0.9, size=(n, 3))
    # the model is right in both conditions, so pooling them is the ordinary
    # normal equations twice over
    pools = _pools(a_true, [np.ones(n), np.ones(n)])
    res = tl.joint_solve(pools, _edges(n), lam=0.0, unknown_scale=False, solver="direct")
    assert np.allclose(res["albedo"], a_true, atol=1e-9)


def test_unknown_scale_leaves_only_a_global_factor():
    rng = np.random.default_rng(2)
    n = 80
    a_true = rng.uniform(0.2, 0.8, size=(n, 3))
    # a pure global exposure error: the wrong condition scale is exactly what a
    # fitted s must absorb
    pools = _pools(a_true, [np.full(n, 1.7), np.full(n, 0.6)])
    res = tl.joint_solve(pools, _edges(n), lam=0.0, unknown_scale=True, solver="direct")
    assert _scaled_err(res["albedo"], a_true) < 1e-8
    # and the estimates are not on the true scale: that is the unidentifiable part
    assert not np.allclose(res["albedo"], a_true, atol=0.05)


def test_independent_errors_average_but_a_systematic_one_does_not():
    """Two conditions buy independence, not calibration."""
    n = 200
    rng = np.random.default_rng(3)
    delta = rng.uniform(-0.3, 0.3, size=n)  # per-face model error, same field

    a_true, one_only, _ = _run([1.0 + delta], unknown_scale=False)
    err_one = _scaled_err(one_only, a_true)

    _, systematic, _ = _run([1.0 + delta, 1.0 + delta], unknown_scale=True)
    err_systematic = _scaled_err(systematic, a_true)

    other = rng.uniform(-0.3, 0.3, size=n)
    _, independent, _ = _run([1.0 + delta, 1.0 + other], unknown_scale=True)
    err_independent = _scaled_err(independent, a_true)

    # identical error in both conditions: pooling cannot help
    assert abs(err_systematic - err_one) < 0.02
    # different realizations: the two errors partly cancel
    assert err_independent < 0.75 * err_one


def _pool_from_observations(a_obs, m=40.0):
    """Exact pool for m pixels per face with irradiance 1 and R = a/pi."""
    ata = np.full_like(a_obs, m)
    atb = ata * a_obs / np.pi
    atr2 = m * (a_obs / np.pi) ** 2
    return {"ata": ata, "atb": atb, "atr2": atr2}


def _outlier_case(n_cond):
    rng = np.random.default_rng(7)
    n = 80
    a_true = rng.uniform(0.2, 0.8, size=(n, 3))
    bad = 11
    hats = [a_true.copy() for _ in range(n_cond)]
    hats[0][bad] *= 2.0  # this face reads twice as bright in condition 0 only
    pools = [_pool_from_observations(h) for h in hats]
    return a_true, bad, pools


def test_two_conditions_cannot_outvote_an_outlier():
    """With K=2 the two residuals are equal by construction, so neither loses.

    This is the measured limit, not a missing feature: least squares equalises
    residual norms, and with a single comparison there is no majority to appeal
    to.
    """
    a_true, bad, pools = _outlier_case(2)
    w = tl.cross_condition_weights(pools)
    assert np.allclose(w[0], w[1], atol=1e-9)
    res = tl.joint_solve(pools, _edges(80), lam=0.0, unknown_scale=False,
                         solver="direct", robust=True)
    plain = tl.joint_solve(pools, _edges(80), lam=0.0, unknown_scale=False, solver="direct")
    # the outlier survives: the robust estimate keeps the same blended value
    assert abs(res["albedo"][bad] - plain["albedo"][bad]).max() < 1e-6
    assert np.abs(plain["albedo"][bad] - a_true[bad]).mean() > 0.10


def test_three_conditions_reject_the_outlier():
    a_true, bad, pools = _outlier_case(3)
    plain = tl.joint_solve(pools, _edges(80), lam=0.0, unknown_scale=False, solver="direct")
    robust = tl.joint_solve(pools, _edges(80), lam=0.0, unknown_scale=False,
                            solver="direct", robust=True)
    err_plain = np.abs(plain["albedo"][bad] - a_true[bad]).mean()
    err_robust = np.abs(robust["albedo"][bad] - a_true[bad]).mean()
    assert err_plain > 0.10
    assert err_robust < 0.02
    keep = np.setdiff1d(np.arange(80), [bad])
    assert np.abs(robust["albedo"][keep] - a_true[keep]).max() < 0.02


def test_weights_are_one_when_the_conditions_agree():
    a = np.full((40, 3), 0.4)
    pools = [_pool_from_observations(a) for _ in range(3)]
    for w in tl.cross_condition_weights(pools):
        assert np.allclose(w, 1.0, atol=1e-12)
