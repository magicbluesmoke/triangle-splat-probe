"""Unit tests for the COFF/npz handoff and the probe metrics. No Blender required."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tsp import metrics
from tsp.off_io import (
    TriangleSoup,
    load_npz,
    read_coff,
    save_npz,
    synth_soup,
    write_coff,
)


def test_coff_round_trip(tmp_path: Path) -> None:
    soup = synth_soup(120)
    p = write_coff(soup, tmp_path / "s.off")
    back = read_coff(p)
    assert back.faces.shape == soup.faces.shape
    assert np.allclose(back.verts, soup.verts, atol=1e-5)
    assert (back.colors == soup.colors).all()


def test_npz_round_trip(tmp_path: Path) -> None:
    soup = synth_soup(60)
    p = save_npz(soup, tmp_path / "s.npz")
    back = load_npz(p)
    assert back.faces.dtype == np.int32
    assert back.colors.dtype == np.uint8
    assert np.allclose(back.verts, soup.verts, atol=1e-6)


def test_plain_off_without_colors(tmp_path: Path) -> None:
    p = tmp_path / "plain.off"
    p.write_text("OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n")
    soup = read_coff(p)
    assert len(soup.faces) == 1
    assert (soup.colors == 255).all()


def test_coff_counts_on_header_line(tmp_path: Path) -> None:
    p = tmp_path / "hdr.off"
    p.write_text("COFF 3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2 10 20 30 255\n")
    soup = read_coff(p)
    assert soup.colors[0].tolist() == [10, 20, 30, 255]


def test_rejects_bad_index(tmp_path: Path) -> None:
    p = tmp_path / "bad.off"
    p.write_text("COFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 9 0 0 0 255\n")
    with pytest.raises(ValueError):
        read_coff(p)


def test_soup_validates_colour_count() -> None:
    with pytest.raises(ValueError):
        TriangleSoup(np.zeros((3, 3)), np.array([[0, 1, 2]]), np.zeros((2, 4)))


def test_stats_flags_degenerate() -> None:
    soup = TriangleSoup(
        np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float32),
        np.array([[0, 1, 2]], dtype=np.int32),
        np.array([[255, 255, 255, 255]], dtype=np.uint8),
    )
    assert soup.stats()["degenerate_faces"] == 1


def test_psnr_identity_and_noise() -> None:
    a = np.full((8, 8, 3), 128, dtype=np.uint8)
    assert metrics.psnr(a, a) > 60
    b = a.copy()
    b[0, 0] = 0
    assert metrics.psnr(a, b) < 60


def test_albedo_rmse_separates_channels() -> None:
    gt = np.zeros((4, 4, 3), dtype=np.uint8)
    good = gt.copy()
    assert metrics.albedo_rmse(good, gt) < 1e-6
    bad = gt.copy()
    bad[..., 0] = 64
    # one channel off by 64/255 over three channels -> sqrt((0.251)^2/3) = 0.145
    assert 0.10 < metrics.albedo_rmse(bad, gt) < 0.20


def test_normal_angular_error_zero_for_identical() -> None:
    n = np.zeros((4, 4, 3), dtype=np.uint8)
    n[...] = (128, 128, 255)  # +Z encoded
    out = metrics.normal_angular_error(n, n)
    assert out["median"] < 2.0


def test_ssim_color_and_gray() -> None:
    rng = np.random.default_rng(0)
    color = rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)
    gray = rng.integers(0, 255, (16, 16), dtype=np.uint8)
    assert metrics.ssim(color, color) > 0.99
    assert metrics.ssim(gray, gray) > 0.99
    assert metrics.ssim(color, rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)) < 0.9


def test_verdict_fails_on_relight_collapse() -> None:
    v = metrics.relight_verdict(
        psnr_novel_a=32.0, psnr_relight_b=22.0, albedo_rmse_value=0.02, normal_median_deg=8.0
    )
    assert v["pass"] is False
    assert v["relight_vs_novel_db"] == 10.0


def test_verdict_passes_on_clean_probe() -> None:
    v = metrics.relight_verdict(
        psnr_novel_a=32.0, psnr_relight_b=30.5, albedo_rmse_value=0.03, normal_median_deg=9.0
    )
    assert v["pass"] is True
