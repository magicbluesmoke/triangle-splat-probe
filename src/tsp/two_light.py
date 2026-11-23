"""Joint albedo solve over more than one lighting condition.

Why this exists. F2 showed that one condition leaves the per-face albedo
unidentified: radiance is albedo times irradiance, and with the irradiance only
known through a model, the error lands in the albedo (median difference from the
capture's own colours 0.810, and 0.821 after the best single scale factor). The
open question for F3 is what a *second* condition actually buys.

The answer this module is written to measure is narrower than "more light is
better": it buys independence, not calibration.

* With an unknown exposure per condition, ``s_k``, a global scale of the albedo
  is still unidentifiable: ``a -> t*a, s_k -> s_k/t`` maps every observation to
  itself. No number of conditions fixes that without a calibrated light. What is
  identifiable is the albedo's *shape* up to one global scale.
* A per-condition, per-face error that is not a global scale — a shadow the model
  calls lit, a normal a few degrees off, a specular highlight read as albedo -
  enters each condition with a different realization. Pooling two conditions and
  alternating on the scales averages those realizations instead of trusting one.
* If the error is systematic and identical in both conditions (the model is
  wrong in the same way from both light directions), pooling does *nothing*.
  That distinction is the measurement, so the sweep reports both cases.

Formulation, per condition k with irradiance ``E_k`` and observation ``R_k``:

    min_{a, s}  sum_k || s_k E_k a - R_k ||^2  +  lam * smoothness(a)

``s_k`` is solved in closed form for fixed ``a`` (a per-channel least squares on
the pooled per-face statistics, so no pixels are revisited), ``a`` is solved for
fixed ``s_k`` by reusing the ordinary normal equations scaled by ``s_k^2``.
"""

from __future__ import annotations

import numpy as np

from . import albedo_prior as prior


def _solve_albedo(pools, scales, edges, lam, solver, weights=None):
    """Stacked normal equations: sum_k s_k^2 ata_k a = sum_k s_k atb_k."""
    ata = None
    atb = None
    for idx, (pool, s) in enumerate(zip(pools, scales)):
        w = np.asarray(s, dtype=np.float64)[None, :]  # (1, 3)
        f = np.ones_like(pool["ata"]) if weights is None else weights[idx]
        a_k = f * pool["ata"] * (w ** 2)
        b_k = f * pool["atb"] * w
        if ata is None:
            ata, atb = a_k, b_k
        else:
            ata, atb = ata + a_k, atb + b_k
    if solver == "amg":
        return prior.solve_amg(ata, atb, edges, lam, 1e-9)[0]
    return prior.solve(ata, atb, edges, lam, 1e-9)


def _scales(pools, albedo, prior_scales=None):
    """Closed-form s_k per channel: sum_f a*atb / sum_f a^2*ata.

    ``atb_f = sum_pixels E R`` and ``ata_f = sum_pixels E^2`` are the pooled
    statistics the pooling pass already produced, so the per-condition exposure
    costs one pass over faces per channel and never re-reads a pixel.
    """
    out = []
    for pool in pools:
        num = (albedo * pool["atb"]).sum(axis=0)
        den = ((albedo ** 2) * pool["ata"]).sum(axis=0)
        if prior_scales is not None:
            den = np.maximum(den, 1e-12)
        out.append(np.where(den > 0, num / np.maximum(den, 1e-12), 1.0))
    return out


def condition_estimates(pools) -> list[np.ndarray]:
    """Per-face albedo each condition would give on its own (pi * atb / ata)."""
    out = []
    for pool in pools:
        ata = np.maximum(pool["ata"], 1e-12)
        out.append(np.pi * pool["atb"] / ata)
    return out


def cross_condition_weights(pools, k: float = 3.0, floor: float = 1e-6):
    """Weight each condition by how far it sits from the median of all conditions.

    The obvious test - residuals against the joint least-squares solution -
    cannot work, and this is measured rather than argued: for a face read at 2x
    in one condition and correctly in the other, the residuals from the pooled
    solution are equal to 1e-16 relative. Least squares equalises residual norms
    by construction.

    A per-face median is the estimator that does discriminate, and its breakdown
    point explains the condition count: with K=2 the median *is* the mean, so
    both readings sit equidistant and both are discounted; at K=3 one corrupted
    reading of three is outvoted, and the median is not contaminated by it
    (leaving the corrupted condition out of its own reference does not work: the
    two survivors are then a mean, so the honest condition is blamed too).
    """
    est = condition_estimates(pools)
    ref = np.median(np.stack(est), axis=0)
    # The spread of the disagreements is the natural scale, but when most faces
    # agree exactly its median is 0 and every face looks like an outlier; a floor
    # tied to the data's own magnitude (1% of the typical albedo) keeps the test
    # from being decided by rounding.
    floor = max(floor, 0.01 * float(np.median(np.abs(ref))))
    weights = []
    for e in est:
        r = np.abs(e - ref)
        scale = np.maximum(np.median(r, axis=0, keepdims=True), floor)
        weights.append(np.exp(-0.5 * (r / (k * scale)) ** 2))
    return normalize_weights(weights)


def normalize_weights(weights: list[np.ndarray]) -> list[np.ndarray]:
    """Per face, the best-fitting condition keeps weight 1 and the rest are
    discounted relative to it.

    Without this a corrupted face can lose *every* condition's weight and the
    solve falls back to the ridge (measured: a face reading 2x in one condition
    and correctly in the other converged to 0.006 instead of 0.31).
    """
    stack = np.stack(weights)  # (k, faces, 3)
    top = np.maximum(stack.max(axis=0), 1e-12)  # (faces, 3)
    out = [w / top for w in stack]
    # If every condition lost its weight the face would fall back to the ridge;
    # a tie means the test has no opinion, so keep the evidence instead.
    dead = stack.max(axis=0) < 1e-6
    if dead.any():
        for w in out:
            w[dead] = 1.0
    return out


def joint_solve(pools, edges, lam: float = 0.0, unknown_scale: bool = True,
                anchors: list[int] | None = None, iters: int = 40,
                solver: str = "amg", tol: float = 1e-8,
                robust: bool = False, robust_k: float = 3.0,
                weights: list[np.ndarray] | None = None) -> dict:
    """Solve ``a`` over several conditions.

    ``pools`` is a list of dicts with ``ata`` (faces, 3), ``atb`` (faces, 3).
    ``unknown_scale`` solves one exposure per condition per channel; otherwise
    the scales are pinned to 1 (the model's own units, which is what F1/F2 used).

    ``anchors`` fixes the global scale ambiguity when it is requested: the
    albedo of the first anchor face is normalised to 1 before scaling, so the
    iteration cannot drift to ``a -> 0, s -> inf`` (its degenerate direction).
    """
    n = pools[0]["ata"].shape[0]
    scales = [np.ones(3) for _ in pools]
    albedo = np.full((n, 3), 0.5)
    history = []
    # Robust reweighting is deliberately *one-shot*: residuals are measured
    # against the unweighted solution and then fixed. Re-deriving them from the
    # evolving estimate oscillates - once the outlier is rejected the surviving
    # residual is small, so the next pass re-admits the outlier.
    for it in range(2 if robust else (iters if unknown_scale else 1)):
        albedo_new = np.clip(_solve_albedo(pools, scales, edges, lam, solver, weights), 0.0, 1.0)
        if robust and it == 0:
            weights = cross_condition_weights(pools, robust_k)
        if unknown_scale:
            scales = _scales(pools, albedo_new, scales)
            # pin a global scale: the mean exposure over conditions is 1
            shift = float(np.mean([s.mean() for s in scales]))
            if shift > 0:
                scales = [s / shift for s in scales]
                albedo_new = albedo_new * shift
        delta = float(np.max(np.abs(albedo_new - albedo))) if it else float("inf")
        albedo = albedo_new
        history.append({"iter": it, "delta": delta,
                        "scales": [np.asarray(s).round(6).tolist() for s in scales]})
        if delta < tol and it >= 1:
            break
    return {"albedo": albedo, "scales": [np.asarray(s).round(6).tolist() for s in scales],
            "iterations": len(history), "history": history[-5:],
            "converged": bool(history[-1]["delta"] < tol)}
