"""Unit and regression tests for `cross_frc_coadd`."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.ndimage import shift as ndi_shift

from cross_frc_coadd import (
    cross_frc_proper_coadd,
    cross_frc_proper_coadd_2d,
    estimate_frame_noise_sigma,
    estimate_stack_noise_sigmas,
)
from cross_frc_coadd.cli import main as cli_main


def _make_otf(h: int, w: int, fwhm_maj: float, fwhm_min: float, angle_rad: float = 0.0) -> np.ndarray:
    sig_maj = fwhm_maj / 2.35482
    sig_min = fwhm_min / 2.35482
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.rfftfreq(w)[None, :]
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    k_maj = c * kx + s * ky
    k_min = -s * kx + c * ky
    return np.exp(-2.0 * (np.pi**2) * ((sig_maj * k_maj) ** 2 + (sig_min * k_min) ** 2))


def _make_scene(size: int = 192, include_stars: bool = True, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size].astype(np.float64)
    rr = np.hypot((xx - size / 2) / (size * 0.35), (yy - size / 2) / (size * 0.35))
    wn = rng.normal(0.0, 1.0, (size, size))
    F_wn = rfft2(wn)
    fr = np.hypot(np.fft.fftfreq(size)[:, None], np.fft.rfftfreq(size)[None, :])
    filt = np.where(fr > 0, np.maximum(fr * size, 1.0) ** (-1.1), 0.0) * np.exp(-((fr * 2.2) ** 4))
    turb = irfft2(F_wn * filt, s=(size, size))
    turb = (turb - np.mean(turb)) / max(np.std(turb), 1e-9)
    scene = np.maximum(0.25 * np.exp(-0.9 * rr * rr) + 0.14 * np.exp(-np.abs(turb) * 2.5) * np.exp(-0.6 * rr * rr), 0.0)
    if include_stars:
        for sx, sy, fl in zip(rng.uniform(20, size - 20, 40), rng.uniform(20, size - 20, 40), rng.uniform(0.3, 2.5, 40)):
            g = np.exp(-0.5 * ((xx - sx) ** 2 + (yy - sy) ** 2) / (0.5**2))
            scene += fl * (g / np.sum(g))
    return scene / (float(np.percentile(scene, 95)) * 2.5)


def _fine_snr(img: np.ndarray, truth: np.ndarray) -> float:
    H, W = truth.shape
    Fc = rfft2(img - np.mean(img))
    Ft = rfft2(truth - np.mean(truth))
    kr = np.hypot(np.fft.fftfreq(H)[:, None] * H, np.fft.rfftfreq(W)[None, :] * W)
    m = (kr >= 24.0) & (kr <= 56.0)
    num = float(np.sum(np.real(Fc[m] * np.conj(Ft[m]))))
    dc = float(np.sum(np.abs(Fc[m]) ** 2))
    dt = float(np.sum(np.abs(Ft[m]) ** 2))
    noise_p = max(dc - (num * num) / max(dt, 1e-30), 1e-30)
    return float(np.sqrt(max((num * num) / max(dt, 1e-30), 0.0) / noise_p))


def test_noise_estimator_finite_n_and_dither_invariance() -> None:
    rng = np.random.default_rng(11)
    scene = _make_scene(192, include_stars=True, seed=11)
    true_sig = np.array([0.015, 0.030, 0.020, 0.045, 0.018, 0.025], dtype=np.float64)
    frames = np.stack([scene + rng.normal(0.0, s, (192, 192)) for s in true_sig], axis=0)
    est = estimate_stack_noise_sigmas(frames)
    est_rel = est / np.median(est)
    true_rel = true_sig / np.median(true_sig)
    # Relative noise ratios drive inverse-variance weights; verify accuracy and rank order
    assert float(np.max(np.abs(est_rel / true_rel - 1.0))) < 0.12
    assert list(np.argsort(est)) == list(np.argsort(true_sig))

    # Sub-pixel resampling induces strong bias in 3x3 Laplacian but leaves 2x2-blocked estimator stable
    shifted = np.stack(
        [ndi_shift(rng.normal(0.0, 0.02, (160, 160)), (0.5 * (i % 2), 0.5 * (i % 2)), order=1, mode="reflect") for i in range(6)],
        axis=0,
    )
    lap_sig = np.array([estimate_frame_noise_sigma(f) for f in shifted])
    blk_sig = estimate_stack_noise_sigmas(shifted)
    lap_spread = float(np.max(lap_sig) / np.min(lap_sig))
    blk_spread = float(np.max(blk_sig) / np.min(blk_sig))
    assert blk_spread < lap_spread * 0.6


def test_mixed_seeing_extinction_and_white_noise() -> None:
    rng = np.random.default_rng(21)
    scene = _make_scene(192, include_stars=True, seed=21)
    F_sc = rfft2(scene)
    T = np.array([1.0] * 6 + [0.5] * 6 + [1.0] * 12)
    fw = np.array([2.0] * 6 + [2.1] * 6 + [4.6] * 12)
    sig = np.array([0.018] * 6 + [0.038] * 6 + [0.016] * 12)
    frames = np.stack(
        [irfft2(F_sc * T[i] * _make_otf(192, 192, fw[i], fw[i]), s=(192, 192)) + rng.normal(0.0, sig[i], (192, 192)) for i in range(len(T))],
        axis=0,
    )
    out, info = cross_frc_proper_coadd_2d(frames, n_angles=1, return_weights=True)
    eq = np.mean(frames, axis=0)
    assert _fine_snr(out, scene) > _fine_snr(eq, scene) * 1.25
    # Photometry preserves median-frame throughput (median(T) == 1.0 here)
    dc_ratio = float(np.sum(out) / np.sum(scene))
    assert abs(dc_ratio - 1.0) < 0.03
    assert info["n_frames"] == 24
    assert np.all(np.isfinite(out))


def test_directional_2d_beats_radial_on_1d_trails() -> None:
    rng = np.random.default_rng(31)
    scene = _make_scene(192, include_stars=True, seed=31)
    F_sc = rfft2(scene)
    nf = 24
    maj = np.array([2.0] * 6 + [6.5] * 18)
    ang = np.concatenate([np.zeros(6), rng.uniform(0.0, np.pi, 18)])
    frames = np.stack(
        [irfft2(F_sc * _make_otf(192, 192, maj[i], 2.0, ang[i]), s=(192, 192)) + rng.normal(0.0, 0.018, (192, 192)) for i in range(nf)],
        axis=0,
    )
    out_1d, _ = cross_frc_proper_coadd_2d(frames, n_angles=1)
    out_2d, _ = cross_frc_proper_coadd_2d(frames, n_angles=6)
    assert _fine_snr(out_2d, scene) > _fine_snr(out_1d, scene)


def test_starless_nebula_and_small_n() -> None:
    rng = np.random.default_rng(41)
    scene = _make_scene(192, include_stars=False, seed=41)
    F_sc = rfft2(scene)
    fw = np.array([2.0, 2.2, 4.0, 5.2])
    T = np.array([1.0, 0.6, 0.95, 0.9])
    sig = np.array([0.008, 0.015, 0.007, 0.007])
    frames = np.stack(
        [irfft2(F_sc * T[i] * _make_otf(192, 192, fw[i], fw[i]), s=(192, 192)) + rng.normal(0.0, sig[i], (192, 192)) for i in range(4)],
        axis=0,
    )
    out, _ = cross_frc_proper_coadd_2d(frames, n_angles=1)
    assert _fine_snr(out, scene) > _fine_snr(np.mean(frames, axis=0), scene) * 1.10


def test_rgb_cube_cli_and_input_validation() -> None:
    rng = np.random.default_rng(51)
    cube = rng.normal(1.0, 0.02, (4, 3, 96, 96)).astype(np.float32)
    out_rgb, info = cross_frc_proper_coadd(cube, n_angles=1)
    assert out_rgb.shape == (3, 96, 96)
    assert info["n_channels"] == 3

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        in_npy = tmp_path / "stack.npy"
        out_npy = tmp_path / "coadd.npy"
        np.save(in_npy, cube[:, 0])
        rc = cli_main([str(in_npy), "-o", str(out_npy), "--n-angles", "1"])
        assert rc == 0
        assert np.load(out_npy).shape == (96, 96)

    try:
        cross_frc_proper_coadd_2d(cube[:2, 0])
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for N < 3")


if __name__ == "__main__":
    for _fn in (
        test_noise_estimator_finite_n_and_dither_invariance,
        test_mixed_seeing_extinction_and_white_noise,
        test_directional_2d_beats_radial_on_1d_trails,
        test_starless_nebula_and_small_n,
        test_rgb_cube_cli_and_input_validation,
    ):
        _fn()
        print(f"PASS: {_fn.__name__}")
