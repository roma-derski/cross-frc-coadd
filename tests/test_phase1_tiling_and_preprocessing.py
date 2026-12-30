"""Phase 1 unit tests: isoplanatic tiling, FITS disk streaming, NaN/border masking,
gradient-protected outlier rejection, and 2D sky polynomial alignment.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
from scipy.fft import irfft2, rfft2

from cross_frc_coadd import (
    cross_frc_proper_coadd,
    cross_frc_proper_coadd_2d,
    cross_frc_proper_coadd_files,
    cross_frc_proper_coadd_tiled,
    detect_valid_mask,
    estimate_stack_noise_sigmas,
)
from cross_frc_coadd.cli import main as cli_main


def _make_otf(h: int, w: int, fwhm: float) -> np.ndarray:
    sig = fwhm / 2.35482
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.rfftfreq(w)[None, :]
    return np.exp(-2.0 * (np.pi**2) * (sig**2) * (kx**2 + ky**2))


def _make_scene(size: int = 256, seed: int = 77) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size].astype(np.float64)
    wn = rng.normal(0.0, 1.0, (size, size))
    F_wn = rfft2(wn)
    fr = np.hypot(np.fft.fftfreq(size)[:, None], np.fft.rfftfreq(size)[None, :])
    filt = np.where(fr > 0, np.maximum(fr * size, 1.0) ** (-1.1), 0.0) * np.exp(-((fr * 2.2) ** 4))
    turb = irfft2(F_wn * filt, s=(size, size))
    turb = (turb - np.mean(turb)) / max(np.std(turb), 1e-9)
    scene = np.maximum(0.2 + 0.14 * np.exp(-np.abs(turb) * 2.2), 0.0)
    for sy, sx, fl in zip(rng.uniform(24, size - 24, 50), rng.uniform(24, size - 24, 50), rng.uniform(0.5, 3.0, 50)):
        g = np.exp(-0.5 * ((xx - sx) ** 2 + (yy - sy) ** 2) / (0.55**2))
        scene += fl * (g / np.sum(g))
    return scene / (float(np.percentile(scene, 95)) * 2.5)


def test_nan_and_zero_border_masking_and_noise() -> None:
    rng = np.random.default_rng(101)
    nf, H, W = 6, 160, 160
    true_sig = np.array([0.015, 0.025, 0.018, 0.032, 0.020, 0.028])
    scene = _make_scene(H, seed=101)
    frames = np.stack([scene + 0.1 + rng.normal(0.0, s, (H, W)) for s in true_sig], axis=0)
    frames[0, :12, :] = np.nan
    frames[1, :, -14:] = 0.0
    frames[2, -10:, :] = 0.0
    frames[3, :, :10] = np.nan

    vm = detect_valid_mask(frames)
    assert not np.any(vm[0, :12, :])
    assert not np.any(vm[1, :, -14:])
    assert not np.any(vm[2, -10:, :])
    assert not np.any(vm[3, :, :10])
    assert np.all(vm[4])

    est = estimate_stack_noise_sigmas(frames, valid_mask=vm)
    est_rel = est / np.median(est)
    true_rel = true_sig / np.median(true_sig)
    assert float(np.max(np.abs(est_rel / true_rel - 1.0))) < 0.15

    out, info = cross_frc_proper_coadd_2d(frames, n_angles=1)
    assert np.all(np.isfinite(out))
    assert info["masked_frac"] > 0.02


def test_gradient_protected_rejection_kills_trails_and_keeps_sharp_stars() -> None:
    rng = np.random.default_rng(202)
    size, nf = 224, 16
    scene = _make_scene(size, seed=202)
    # Plant bright high-SNR stars away from the trail to verify seeing-core protection
    yy, xx = np.mgrid[:size, :size].astype(np.float64)
    bright_coords = [(50, 170), (170, 50), (165, 165), (55, 60)]
    for sy, sx in bright_coords:
        g = np.exp(-0.5 * ((xx - sx) ** 2 + (yy - sy) ** 2) / (0.55**2))
        scene = scene + 6.0 * (g / np.sum(g))
    F_sc = rfft2(scene)
    fw = np.array([2.0] * 5 + [4.5] * 11)
    sig = 0.014
    clean = np.stack(
        [irfft2(F_sc * _make_otf(size, size, fw[i]), s=(size, size)) + 0.05 + rng.normal(0.0, sig, (size, size)) for i in range(nf)],
        axis=0,
    )
    corrupt = clean.copy()
    # Add 30-sigma diagonal satellite trail to frame 1
    trail = np.zeros((size, size), dtype=bool)
    for x in range(20, size - 20):
        y = int(round(0.7 * x + 20))
        if 2 <= y < size - 2:
            corrupt[1, y - 1 : y + 2, x] += 30.0 * sig
            trail[y - 1 : y + 2, x] = True

    ref_clean, _ = cross_frc_proper_coadd_2d(clean, n_angles=1)
    out_norej, _ = cross_frc_proper_coadd_2d(corrupt, n_angles=1, reject_sigma=None)
    out_naive, _ = cross_frc_proper_coadd_2d(corrupt, n_angles=1, reject_sigma=4.5, reject_grad_scale=0.0)
    out_prot, info_prot = cross_frc_proper_coadd_2d(corrupt, n_angles=1, reject_sigma=4.5, reject_grad_scale=0.5)

    rms_norej = float(np.sqrt(np.mean((out_norej[trail] - ref_clean[trail]) ** 2)))
    rms_prot = float(np.sqrt(np.mean((out_prot[trail] - ref_clean[trail]) ** 2)))
    assert rms_prot < rms_norej * 0.25
    assert info_prot["rejected_frac"] > 0.0

    # Protected clipping preserves bright sharp-star cores while naive clipping crushes them
    prot_ratios = []
    naive_ratios = []
    for sy, sx in bright_coords:
        if np.any(trail[sy - 4 : sy + 5, sx - 4 : sx + 5]):
            continue
        p_ref = float(np.max(ref_clean[sy - 1 : sy + 2, sx - 1 : sx + 2]) - 0.05)
        prot_ratios.append((float(np.max(out_prot[sy - 1 : sy + 2, sx - 1 : sx + 2]) - 0.05)) / p_ref)
        naive_ratios.append((float(np.max(out_naive[sy - 1 : sy + 2, sx - 1 : sx + 2]) - 0.05)) / p_ref)
    assert float(np.median(prot_ratios)) > 0.97
    assert float(np.median(naive_ratios)) < 0.85


def test_2d_background_polynomial_alignment() -> None:
    rng = np.random.default_rng(303)
    size, nf = 192, 10
    scene = _make_scene(size, seed=303)
    yy, xx = np.mgrid[:size, :size].astype(np.float64)
    u = 2.0 * xx / (size - 1) - 1.0
    v = 2.0 * yy / (size - 1) - 1.0

    frames = np.empty((nf, size, size), dtype=np.float64)
    for i in range(nf):
        ang = 2.0 * np.pi * i / nf
        grad = 0.09 * (np.cos(ang) * u + np.sin(ang) * v) + 0.025 * (u * u - v * v) * (1.0 if i % 2 == 0 else -1.0)
        frames[i] = scene + grad + 0.1 + rng.normal(0.0, 0.012, (size, size))

    out_0, _ = cross_frc_proper_coadd_2d(frames, bg_order=0)
    out_2, info_2 = cross_frc_proper_coadd_2d(frames, bg_order=2)
    err_0 = float(np.std(out_0 - (scene + 0.1)))
    err_2 = float(np.std(out_2 - (scene + 0.1)))
    assert info_2["bg_order"] == 2
    assert err_2 < err_0


def test_tiled_cosine_and_hard_parity_and_rgb() -> None:
    rng = np.random.default_rng(404)
    H, W, nf = 384, 384, 8
    scene = _make_scene(H, seed=404)
    F_sc = rfft2(scene)
    fw = np.array([2.0, 2.1, 3.8, 4.2, 2.0, 4.0, 3.5, 2.2])
    sig = 0.015
    frames = np.stack(
        [irfft2(F_sc * _make_otf(H, W, fw[i]), s=(H, W)) + 0.05 + rng.normal(0.0, sig, (H, W)) for i in range(nf)],
        axis=0,
    ).astype(np.float32)

    mono, _ = cross_frc_proper_coadd_2d(frames, n_angles=1)
    cos_out, cos_info = cross_frc_proper_coadd_tiled(
        frames, tile_size=224, overlap=64, guard_px=32, blend_mode="cosine", n_angles=1
    )
    hard_out, hard_info = cross_frc_proper_coadd_tiled(
        frames, tile_size=192, overlap=0, guard_px=32, blend_mode="hard", n_angles=1
    )

    sig_coadd = sig / np.sqrt(nf)
    assert cos_info["n_tiles"] == 4
    assert hard_info["n_tiles"] == 4
    assert np.all(np.isfinite(cos_out))
    assert np.all(np.isfinite(hard_out))
    assert float(np.median(np.abs(cos_out[32:-32, 32:-32] - mono[32:-32, 32:-32])) / sig_coadd) < 0.25
    assert float(np.median(np.abs(hard_out[32:-32, 32:-32] - mono[32:-32, 32:-32])) / sig_coadd) < 0.25

    # RGB tiled path via unified cross_frc_proper_coadd(..., tile_size=...)
    rgb_cube = np.stack([frames, frames * 0.9, frames * 1.1], axis=1)
    rgb_out, rgb_info = cross_frc_proper_coadd(rgb_cube, tile_size=224, overlap=64, guard_px=32, blend_mode="cosine")
    assert rgb_out.shape == (3, H, W)
    assert rgb_info["n_channels"] == 3

    # tile_size="auto" stays monolithic on <= 1024 px inputs
    auto_out, auto_info = cross_frc_proper_coadd(frames, tile_size="auto")
    assert auto_out.shape == (H, W)
    assert auto_info["method"] == "cross_frc_proper_coadd"


def test_streaming_fits_files_and_cli_tiled() -> None:
    from astropy.io import fits

    rng = np.random.default_rng(505)
    H, W, nf = 256, 256, 5
    scene = _make_scene(H, seed=505)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        paths = []
        for i in range(nf):
            p = tmp_path / f"frame_{i:02d}.fits"
            arr = (scene + 0.05 + rng.normal(0.0, 0.015, (H, W))).astype(np.float32)
            if i == 0:
                arr[:8, :] = np.nan
            hdu = fits.PrimaryHDU(arr)
            hdu.header["OBJECT"] = "TEST_TILE"
            hdu.writeto(p, overwrite=True)
            paths.append(p)

        out_arr, info, hdr = cross_frc_proper_coadd_files(
            paths, tile_size=160, overlap=48, guard_px=24, blend_mode="cosine", bg_order=1, reject_sigma=4.5
        )
        assert out_arr.shape == (H, W)
        assert np.all(np.isfinite(out_arr))
        assert hdr is not None and hdr["OBJECT"] == "TEST_TILE"
        assert info["n_tiles"] == 4

        out_fits = tmp_path / "master.fits"
        out_json = tmp_path / "master.json"
        rc = cli_main(
            [str(p) for p in paths]
            + [
                "-o", str(out_fits),
                "--json", str(out_json),
                "--tile-size", "160",
                "--overlap", "48",
                "--guard-px", "24",
                "--blend-mode", "cosine",
                "--bg-order", "1",
                "--reject-sigma", "4.5",
            ]
        )
        assert rc == 0
        with fits.open(out_fits, memmap=False) as hdul:
            data = hdul[0].data.copy()
            obj = hdul[0].header["OBJECT"]
        assert data.shape == (H, W)
        assert obj == "TEST_TILE"
        meta = json.loads(out_json.read_text(encoding="utf-8"))
        assert meta["blend_mode"] == "cosine"
        assert meta["bg_order"] == 1


if __name__ == "__main__":
    for _fn in (
        test_nan_and_zero_border_masking_and_noise,
        test_gradient_protected_rejection_kills_trails_and_keeps_sharp_stars,
        test_2d_background_polynomial_alignment,
        test_tiled_cosine_and_hard_parity_and_rgb,
        test_streaming_fits_files_and_cli_tiled,
    ):
        _fn()
        print(f"PASS: {_fn.__name__}")
