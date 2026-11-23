"""F6 harness: the comparison and the verdict, without a GPU.

The render half needs EGL and a display driver, so it is exercised by
scripts/f6_validate.py. What is testable anywhere is the part that decides
pass/fail: the channels must be compared on the pixels both paths cover, the
undefined backfacing domain must not be counted, and a failure must name the
channel that failed.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("f6_validate", ROOT / "scripts" / "f6_validate.py")
assert SPEC and SPEC.loader
fv = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fv)

H = W = 16
N = H * W


def _channels(scale_lum=1.0, flip_vis=False, gpu_ndotl_scale=1.0):
    t = np.linspace(0.0, 1.0, N, dtype=np.float64)
    ndotl = 0.1 + 0.8 * t
    vis = np.where(t > 0.5, 1.0, 0.0) * (1.0 - t) + 0.5 * (t > 0.5)
    vis = np.clip(vis, 0.0, 1.0)
    cpu = {"mask": np.ones(N, dtype=bool),
           "ndotl": ndotl.copy(), "vis": vis.copy(),
           "lum": (0.05 + 0.2 * ndotl * vis) * 1.0}
    gpu = {"mask": cpu["mask"].copy(), "ndotl": ndotl * gpu_ndotl_scale,
           "vis": (1.0 - vis) if flip_vis else vis.copy(),
           "lum": cpu["lum"] * scale_lum}
    for name in ("ndotl", "vis", "lum"):
        cpu[name] = cpu[name].reshape(H, W)
        gpu[name] = gpu[name].reshape(H, W)
    cpu["mask"] = cpu["mask"].reshape(H, W)
    gpu["mask"] = gpu["mask"].reshape(H, W)
    return cpu, gpu


def test_identical_channels_pass():
    cpu, gpu = _channels()
    res = fv.evaluate(cpu, gpu)
    assert res["coverage"]["iou"] == 1.0
    assert fv.verdict(res) == []


def test_ndotl_failure_is_named():
    cpu, gpu = _channels(gpu_ndotl_scale=0.5)
    fails = fv.verdict(fv.evaluate(cpu, gpu))
    assert any(f.startswith("ndotl:") for f in fails), fails


def test_visibility_failure_is_named():
    cpu, gpu = _channels(flip_vis=True)
    fails = fv.verdict(fv.evaluate(cpu, gpu))
    assert any(f.startswith("vis:") for f in fails), fails


def test_luminance_failure_is_named():
    cpu, gpu = _channels(scale_lum=2.0)
    fails = fv.verdict(fv.evaluate(cpu, gpu))
    assert any(f.startswith("lum:") for f in fails), fails


def test_backfacing_pixels_are_outside_the_visibility_domain():
    cpu, gpu = _channels()
    # A backfacing surface: N.L is clamped to 0, so its visibility term is
    # multiplied by zero and any disagreement is meaningless.
    cpu["ndotl"][:4, :] = 0.0
    gpu["ndotl"][:4, :] = 0.0
    cpu["vis"][:4, :] = 0.0
    gpu["vis"][:4, :] = 1.0
    res = fv.evaluate(cpu, gpu)
    assert res["domain"]["backfacing_px"] == 4 * W
    assert fv.verdict(res) == []


def test_coverage_failure_is_named():
    cpu, gpu = _channels()
    gpu["mask"][:, :8] = False
    fails = fv.verdict(fv.evaluate(cpu, gpu))
    assert any(f.startswith("coverage:") for f in fails), fails


def test_constant_channels_do_not_hide_a_mismatch():
    cpu, gpu = _channels()
    cpu["ndotl"][:] = 0.5
    gpu["ndotl"][:] = 0.25
    assert fv.correlation(np.full(N, 0.5), np.full(N, 0.25)) == 0.0
    assert fv.correlation(np.full(N, 0.5), np.full(N, 0.5)) == 1.0
