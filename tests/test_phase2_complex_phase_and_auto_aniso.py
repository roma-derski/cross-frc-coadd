"""Phase 2 unit tests: complex cross-power sub-pixel shifts, cubic odd-phase (coma) conjugation,
`n_angles="auto"` anisotropy detection, uneven 10x multi-night stacks, and CLI integration.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.ndimage import map_coordinates

from cross_frc_coadd import (
    cross_frc_proper_coadd,
    cross_frc_proper_coadd_2d,
    cross_frc_proper_coadd_tiled,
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


def _make_scene(size: int = 224, include_stars: bool = True, seed: int = 801) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size].astype(np.float64)
    wn = rng.normal(0.0, 1.0, (size, size))
    F_wn = rfft2(wn)
    fr = np.hypot(np.fft.fftfreq(size)[:, None], np.fft.rfftfreq(size)[None, :])
    filt = np.where(fr > 0, np.maximum(fr * size, 1.0) ** (-1.1), 0.0) * np.exp(-((fr * 2.1) ** 4))
    turb = irfft2(F_wn * filt, s=(size, size))
    turb = (turb - np.mean(turb)) / max(np.std(turb), 1e-9)
    scene = np.maximum(0.20 + 0.14 * np.exp(-np.abs(turb) * 2.2), 0.0)
    if include_stars:
        for sy, sx, fl in zip(rng.uniform(20, size - 20, 45), rng.uniform(20, size - 20, 45), rng.uniform(0.5, 3.0, 45)):
            g = np.exp(-0.5 * ((xx - sx) ** 2 + (yy - sy) ** 2) / (0.55**2))
            scene += fl * (g / np.sum(g))
    return scene / (float(np.percentile(scene, 95)) * 2.5)


def _fine_snr(img: np.ndarray, truth: np.ndarray) -> float:
    H, W = truth.shape
    Fc = rfft2(img - np.mean(img))
    Ft = rfft2(truth - np.mean(truth))
    kr = np.hypot(np.fft.fftfreq(H)[:, None], np.fft.rfftfreq(W)[None, :])
    m = (kr >= 0.10) & (kr <= 0.28)
    num = float(np.sum(np.real(Fc[m] * np.conj(Ft[m]))))
    dc = float(np.sum(np.abs(Fc[m]) ** 2))
    dt = float(np.sum(np.abs(Ft[m]) ** 2))
    sig_p = max((num * num) / max(dt, 1e-30), 0.0)
    noise_p = max(dc - sig_p, 1e-30)
    return float(np.sqrt(sig_p / noise_p))


def test_subpixel_shift_recovery_starless_and_stars() -> None:
    for include_stars, seed in ((True, 811), (False, 812)):
        H = W = 224
        nf = 14
        rng = np.random.default_rng(seed)
        scene = _make_scene(H, include_stars=include_stars, seed=seed)
        F_sc = rfft2(scene)
        fy = np.fft.fftfreq(H)[:, None]
        fx = np.fft.rfftfreq(W)[None, :]
        dx_t = rng.uniform(-1.0, 1.0, nf)
        dy_t = rng.uniform(-1.0, 1.0, nf)
        dx_t -= float(np.median(dx_t))
        dy_t -= float(np.median(dy_t))
        frames = np.stack(
            [
                irfft2(F_sc * _make_otf(H, W, 2.2, 2.2) * np.exp(-2j * np.pi * (fx * dx_t[i] + fy * dy_t[i])), s=(H, W))
                + rng.normal(0.0, 0.015, (H, W))
                + 0.05
                for i in range(nf)
            ],
            axis=0,
        )
        out_none, _ = cross_frc_proper_coadd_2d(frames, n_angles=1, phase_mode="none")
        out_shift, info = cross_frc_proper_coadd_2d(frames, n_angles=1, phase_mode="shift", return_weights=True)
        sh = info["shifts_dx_dy"]
        err_x = sh[:, 0] - dx_t
        err_y = sh[:, 1] - dy_t
        err_x -= float(np.median(err_x))
        err_y -= float(np.median(err_y))
        rms_err = float(np.sqrt(np.mean(err_x**2 + err_y**2)))
        assert rms_err < 0.04
        assert _fine_snr(out_shift, scene) > _fine_snr(out_none, scene) * 1.20


def test_complex_odd_phase_beats_shift_on_coma_and_stays_neutral_on_null() -> None:
    H = W = 224
    nf = 18
    rng = np.random.default_rng(821)
    scene = _make_scene(H, include_stars=True, seed=821)
    F_sc = rfft2(scene)
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.rfftfreq(W)[None, :]
    f2 = fx * fx + fy * fy

    frames_coma = np.empty((nf, H, W), dtype=np.float64)
    for i in range(nf):
        otf_m = _make_otf(H, W, 2.3, 2.3)
        if i < 5:
            phi = np.zeros_like(otf_m)
        else:
            ang = rng.uniform(0.0, 2.0 * np.pi)
            phi = 80.0 * ((fx * np.cos(ang) + fy * np.sin(ang)) * f2)
        frames_coma[i] = irfft2(F_sc * otf_m * np.exp(1j * phi), s=(H, W)) + rng.normal(0.0, 0.015, (H, W)) + 0.05

    out_none, _ = cross_frc_proper_coadd_2d(frames_coma, n_angles=1, phase_mode="none")
    out_shift, info_sh = cross_frc_proper_coadd_2d(frames_coma, n_angles=1, phase_mode="shift")
    out_cplx, _ = cross_frc_proper_coadd_2d(frames_coma, n_angles=1, phase_mode="complex")
    assert _fine_snr(out_cplx, scene) > _fine_snr(out_shift, scene)
    assert _fine_snr(out_cplx, scene) > _fine_snr(out_none, scene) * 1.08
    # Always-on odd-phase diagnostic detects real coma
    assert info_sh["odd_phase_rms_rad_min_med_max"][2] > 0.03

    # High-noise symmetric null control: complex mode must NOT degrade SNR or inflate noise
    frames_null = np.stack(
        [irfft2(F_sc * _make_otf(H, W, 2.3, 2.3), s=(H, W)) + rng.normal(0.0, 0.05, (H, W)) + 0.05 for _ in range(nf)],
        axis=0,
    )
    n_none, _ = cross_frc_proper_coadd_2d(frames_null, n_angles=1, phase_mode="none")
    n_cplx, info_null = cross_frc_proper_coadd_2d(frames_null, n_angles=1, phase_mode="complex")
    assert _fine_snr(n_cplx, scene) >= _fine_snr(n_none, scene) * 0.98
    assert info_null["odd_phase_rms_rad_min_med_max"][1] < 0.02


def test_auto_anisotropy_selects_1_on_isotropic_and_6_on_trails() -> None:
    H = W = 256
    nf = 18
    scene = _make_scene(H, include_stars=True, seed=831)
    F_sc = rfft2(scene)
    rng = np.random.default_rng(831)

    # Strong isotropic seeing swing -> must select 1
    fw_iso = np.array([2.0] * 6 + [4.6] * 12)
    f_iso = np.stack(
        [irfft2(F_sc * _make_otf(H, W, fw_iso[i], fw_iso[i]), s=(H, W)) + rng.normal(0.0, 0.016, (H, W)) for i in range(nf)],
        axis=0,
    )
    _, info_iso = cross_frc_proper_coadd_2d(f_iso, n_angles="auto")
    assert info_iso["n_angles"] == 1

    # 1D guiding trails -> must select 6
    maj = np.array([2.0] * 5 + [6.5] * 13)
    ang = np.concatenate([np.zeros(5), rng.uniform(0.0, np.pi, 13)])
    f_tr = np.stack(
        [irfft2(F_sc * _make_otf(H, W, maj[i], 2.0, ang[i]), s=(H, W)) + rng.normal(0.0, 0.016, (H, W)) for i in range(nf)],
        axis=0,
    )
    out_auto, info_tr = cross_frc_proper_coadd_2d(f_tr, n_angles="auto")
    out_1d, _ = cross_frc_proper_coadd_2d(f_tr, n_angles=1)
    assert info_tr["n_angles"] == 6
    assert _fine_snr(out_auto, scene) > _fine_snr(out_1d, scene)

    # Low-SNR tiny frame -> must safely fall back to 1
    sc_sm = _make_scene(192, include_stars=True, seed=832)
    F_sm = rfft2(sc_sm)
    f_low = np.stack(
        [irfft2(F_sm * _make_otf(192, 192, maj[i], 2.0, ang[i]), s=(192, 192)) + rng.normal(0.0, 0.12, (192, 192)) for i in range(nf)],
        axis=0,
    )
    _, info_low = cross_frc_proper_coadd_2d(f_low, n_angles="auto")
    assert info_low["n_angles"] == 1


def test_tiled_local_shift_beats_global_on_distortion_and_cli() -> None:
    H = W = 512
    nf = 10
    rng = np.random.default_rng(841)
    scene = _make_scene(H, include_stars=True, seed=841)
    base = irfft2(rfft2(scene) * _make_otf(H, W, 2.2, 2.2), s=(H, W))
    yy, xx = np.mgrid[:H, :W].astype(np.float64)
    u = (xx - W / 2) / (W / 2)
    v = (yy - H / 2) / (H / 2)
    k_sc = rng.uniform(-0.9, 0.9, nf)
    k_sc -= float(np.median(k_sc))

    frames = np.empty((nf, H, W), dtype=np.float32)
    for i in range(nf):
        warped = map_coordinates(base, [yy - k_sc[i] * v, xx - k_sc[i] * u], order=3, mode="reflect")
        frames[i] = (warped + rng.normal(0.0, 0.015, (H, W)) + 0.05).astype(np.float32)

    out_glob, _ = cross_frc_proper_coadd_tiled(
        frames, tile_size=256, overlap=64, guard_px=32, n_angles=1, phase_mode="shift", shift_scope="global"
    )
    out_tile, info_tile = cross_frc_proper_coadd_tiled(
        frames, tile_size=256, overlap=64, guard_px=32, n_angles=1, phase_mode="shift", shift_scope="tile"
    )
    c_sl = (slice(16, 176), slice(16, 176))
    assert _fine_snr(out_tile[c_sl], scene[c_sl]) > _fine_snr(out_glob[c_sl], scene[c_sl])
    assert info_tile["tile_shift_max_px"] > 0.25

    # CLI smoke test for Phase 2 flags
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        in_npy = tmp_path / "stack.npy"
        out_npy = tmp_path / "out.npy"
        out_json = tmp_path / "meta.json"
        np.save(in_npy, frames[:5, :224, :224])
        rc = cli_main([
            str(in_npy), "-o", str(out_npy), "--json", str(out_json),
            "--n-angles", "auto", "--phase-mode", "complex", "--shift-scope", "tile",
        ])
        assert rc == 0
        meta = json.loads(out_json.read_text(encoding="utf-8"))
        assert meta["phase_mode"] == "complex"
        assert "odd_phase_rms_rad_min_med_max" in meta


def test_uneven_10x_multinight_beats_invvar() -> None:
    H = W = 256
    rng = np.random.default_rng(851)
    scene = _make_scene(H, include_stars=True, seed=851)
    F_sc = rfft2(scene)
    fw = np.array([2.0, 4.3, 4.5, 4.8])
    sig = np.array([0.028, 0.009, 0.009, 0.009])
    frames = np.stack(
        [irfft2(F_sc * _make_otf(H, W, fw[i], fw[i]), s=(H, W)) + rng.normal(0.0, sig[i], (H, W)) + 0.05 for i in range(4)],
        axis=0,
    )
    out, info = cross_frc_proper_coadd(frames, n_angles="auto")
    iv = 1.0 / (sig * sig)
    iv_img = np.tensordot(iv / np.sum(iv), frames, axes=(0, 0))
    assert _fine_snr(out, scene) > _fine_snr(iv_img, scene) * 1.15
    assert abs(float(np.sum(out - 0.05) / np.sum(scene)) - 1.0) < 0.03
    assert info["n_angles"] == 1


if __name__ == "__main__":
    for _fn in (
        test_subpixel_shift_recovery_starless_and_stars,
        test_complex_odd_phase_beats_shift_on_coma_and_stays_neutral_on_null,
        test_auto_anisotropy_selects_1_on_isotropic_and_6_on_trails,
        test_tiled_local_shift_beats_global_on_distortion_and_cli,
        test_uneven_10x_multinight_beats_invvar,
    ):
        _fn()
        print(f"PASS: {_fn.__name__}")
