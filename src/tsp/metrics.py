"""Image and geometry metrics for the relight probe.

Every metric is reported per channel group so a good-looking image cannot hide a wrong
decomposition: albedo error and normal error are measured separately from final-image error.
"""

from __future__ import annotations

import numpy as np


def _to_float(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img)
    if a.dtype == np.uint8:
        return a.astype(np.float32) / 255.0
    return a.astype(np.float32)


def psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    a, b = _to_float(a), _to_float(b)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    d = (a - b) ** 2
    if mask is not None:
        m = np.broadcast_to(mask[..., None], d.shape) if d.ndim == 3 else mask
        d = d[m.astype(bool)]
        mse = float(d.mean()) if d.size else 0.0
    else:
        mse = float(d.mean())
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(1.0 / mse))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity

    a, b = _to_float(a), _to_float(b)
    if a.ndim == 2:
        return float(structural_similarity(a, b, data_range=1.0))
    return float(structural_similarity(a, b, channel_axis=-1, data_range=1.0))


def albedo_rmse(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray | None = None) -> float:
    p, g = _to_float(pred), _to_float(gt)
    if p.shape != g.shape:
        raise ValueError(f"shape mismatch {p.shape} vs {g.shape}")
    d = (p - g) ** 2
    if mask is not None:
        m = np.broadcast_to(mask[..., None], d.shape) if d.ndim == 3 else mask
        d = d[m.astype(bool)]
    return float(np.sqrt(d.mean()))


def normal_angular_error(
    pred: np.ndarray, gt: np.ndarray, mask: np.ndarray | None = None
) -> dict:
    """Angles in degrees between unit normals encoded in [-1,1] or [0,1] RGB."""
    p = _encode_aware(pred)
    g = _encode_aware(gt)
    p /= np.clip(np.linalg.norm(p, axis=-1, keepdims=True), 1e-8, None)
    g /= np.clip(np.linalg.norm(g, axis=-1, keepdims=True), 1e-8, None)
    cos = np.clip((p * g).sum(axis=-1), -1.0, 1.0)
    ang = np.degrees(np.arccos(cos))
    if mask is not None:
        ang = ang[mask.astype(bool)]
    if ang.size == 0:
        return {"median": float("nan"), "mean": float("nan"), "p95": float("nan")}
    return {
        "median": float(np.median(ang)),
        "mean": float(ang.mean()),
        "p95": float(np.percentile(ang, 95)),
    }


def _encode_aware(img: np.ndarray) -> np.ndarray:
    a = _to_float(img)
    if a.min() >= 0.0 and a.max() <= 1.0001:
        a = a * 2.0 - 1.0
    return a


def silhouette_mask(img: np.ndarray, bg: float = 0.0, tol: float = 0.02) -> np.ndarray:
    a = _to_float(img)
    diff = np.abs(a - bg).max(axis=-1) if a.ndim == 3 else np.abs(a - bg)
    return diff > tol


def relight_verdict(
    psnr_novel_a: float,
    psnr_relight_b: float,
    albedo_rmse_value: float,
    normal_median_deg: float,
) -> dict:
    """Apply the F1 pass criteria from README.md."""
    checks = {
        "relight_vs_novel_db": round(psnr_novel_a - psnr_relight_b, 2),
        "relight_within_3db": (psnr_novel_a - psnr_relight_b) <= 3.0,
        "relight_ratio_ok": psnr_relight_b >= 0.9 * psnr_novel_a,
        "albedo_ok": albedo_rmse_value < 0.05,
        "normal_ok": normal_median_deg < 15.0,
    }
    checks["pass"] = all(
        checks[k] for k in ("relight_within_3db", "relight_ratio_ok", "albedo_ok", "normal_ok")
    )
    return checks
