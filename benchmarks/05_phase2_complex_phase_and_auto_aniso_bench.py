"""Phase 2 Ablation Benchmark (`05_phase2_complex_phase_and_auto_aniso_bench.py`):
  A. Sub-pixel registration jitter (`0.3-1.2 px`) + variable seeing (`2.0-4.6 px`) + starless nebula:
     Compares `phase_mode` in `("none", "shift", "complex")` vs. exact Aligned 2D Oracle.
  B. Asymmetric comatic PSFs (cubic odd-phase coma tails) + symmetric-PSF low-SNR null control:
     Compares `phase_mode` in `("none", "shift", "complex")` vs. Complex 2D Oracle (`P_i^*(k)`).
  C. Spatially varying distortion across wide fields (`1024x1024`, `0 px` center -> `0.9 px` corner drift):
     Compares `shift_scope="tile"` vs. `shift_scope="global"` and `phase_mode="shift"` vs. `"complex"`.
  D. Automatic directional anisotropy detection (`n_angles="auto"`):
     Audits steady isotropic, strong isotropic seeing swing, 1D guiding trails, and low-SNR small tile.
  E. Uneven 10x multi-night / multi-rig sub-masters (`N=4` and `N=6`, 10x noise-variance disparity).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
from scipy.fft import irfft2, rfft2

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR / "src"))

from cross_frc_coadd import (  # noqa: E402
    cross_frc_proper_coadd_2d,
    cross_frc_proper_coadd_tiled,
)


def _make_otf(h: int, w: int, fwhm_maj: float, fwhm_min: float, angle_rad: float = 0.0) -> np.ndarray:
    sig_maj = fwhm_maj / 2.35482
    sig_min = fwhm_min / 2.35482
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.rfftfreq(w)[None, :]
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    k_maj = c * kx + s * ky
    k_min = -s * kx + c * ky
    return np.exp(-2.0 * (np.pi**2) * ((sig_maj * k_maj) ** 2 + (sig_min * k_min) ** 2))


def _make_scene(size: int = 384, include_stars: bool = True, seed: int = 700) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size].astype(np.float64)
    wn = rng.normal(0.0, 1.0, (size, size))
    F_wn = rfft2(wn)
    fr = np.hypot(np.fft.fftfreq(size)[:, None], np.fft.rfftfreq(size)[None, :])
    filt = np.where(fr > 0, np.maximum(fr * size, 1.0) ** (-1.1), 0.0) * np.exp(-((fr * 2.1) ** 4))
    turb = irfft2(F_wn * filt, s=(size, size))
    turb = (turb - np.mean(turb)) / max(np.std(turb), 1e-9)
    scene = np.maximum(0.20 + 0.14 * np.exp(-np.abs(turb) * 2.3), 0.0)
    if include_stars:
        n_stars = max(40, int((size / 256.0) ** 2 * 60))
        for sy, sx, fl in zip(
            rng.uniform(20, size - 20, n_stars),
            rng.uniform(20, size - 20, n_stars),
            rng.uniform(0.5, 3.0, n_stars),
        ):
            y0, y1 = max(0, int(sy) - 7), min(size, int(sy) + 8)
            x0, x1 = max(0, int(sx) - 7), min(size, int(sx) + 8)
            g = np.exp(-0.5 * ((xx[y0:y1, x0:x1] - sx) ** 2 + (yy[y0:y1, x0:x1] - sy) ** 2) / (0.55**2))
            scene[y0:y1, x0:x1] += fl * (g / np.sum(g))
    return scene / (float(np.percentile(scene, 95)) * 2.5)


def _fine_snr(img: np.ndarray, truth: np.ndarray, k_lo: float = 0.10, k_hi: float = 0.28) -> float:
    H, W = truth.shape
    Fc = rfft2(img - np.mean(img))
    Ft = rfft2(truth - np.mean(truth))
    kr = np.hypot(np.fft.fftfreq(H)[:, None], np.fft.rfftfreq(W)[None, :])
    m = (kr >= k_lo) & (kr <= k_hi)
    num = float(np.sum(np.real(Fc[m] * np.conj(Ft[m]))))
    dc = float(np.sum(np.abs(Fc[m]) ** 2))
    dt = float(np.sum(np.abs(Ft[m]) ** 2))
    sig_p = max((num * num) / max(dt, 1e-30), 0.0)
    noise_p = max(dc - sig_p, 1e-30)
    return float(np.sqrt(sig_p / noise_p))


def _oracle_complex_coadd(frames: np.ndarray, Q_complex: np.ndarray, sig: np.ndarray) -> np.ndarray:
    """Exact complex Zackay & Ofek (2017b) Oracle weighting F_i by conj(Q_i) / sigma_i^2."""
    nf, H, W = frames.shape
    inv_v = 1.0 / (sig * sig)
    num = np.zeros((H, W // 2 + 1), dtype=np.complex128)
    D_k = np.zeros((H, W // 2 + 1), dtype=np.float64)
    for i in range(nf):
        Fi = rfft2(frames[i] - np.mean(frames[i]))
        Qi = Q_complex[i]
        num += (np.conj(Qi) * inv_v[i]) * Fi
        D_k += (np.abs(Qi) ** 2) * inv_v[i]
    D0 = float(D_k[0, 0])
    return irfft2(num / np.sqrt(np.maximum(D_k * D0, 1e-30)), s=(H, W))


def _ablation_a_subpixel_jitter() -> Dict[str, Any]:
    """Ablation A: Sub-pixel registration jitter (`0.3-1.2 px`) on star+nebula and starless nebula."""
    out: Dict[str, Any] = {}
    for label, has_stars, seed in (("stars_and_nebula", True, 701), ("starless_nebula", False, 702)):
        H = W = 320
        nf = 24
        rng = np.random.default_rng(seed)
        scene = _make_scene(H, include_stars=has_stars, seed=seed)
        F_sc = rfft2(scene)
        fy = np.fft.fftfreq(H)[:, None]
        fx = np.fft.rfftfreq(W)[None, :]

        fw = np.array([2.0] * 8 + [4.4] * 16, dtype=np.float64)
        T = np.array([1.0] * 8 + [0.65] * 6 + [1.0] * 10, dtype=np.float64)
        sig = np.full(nf, 0.015, dtype=np.float64)
        dx_true = rng.uniform(-1.1, 1.1, nf)
        dy_true = rng.uniform(-1.1, 1.1, nf)
        dx_true -= float(np.median(dx_true))
        dy_true -= float(np.median(dy_true))

        frames = np.empty((nf, H, W), dtype=np.float64)
        Q_cplx = np.empty((nf, H, W // 2 + 1), dtype=np.complex128)
        for i in range(nf):
            P_i = _make_otf(H, W, fw[i], fw[i]) * np.exp(-2j * np.pi * (fx * dx_true[i] + fy * dy_true[i]))
            Q_cplx[i] = T[i] * P_i
            frames[i] = irfft2(F_sc * Q_cplx[i], s=(H, W)) + rng.normal(0.0, sig[i], (H, W)) + 0.05

        orc = _oracle_complex_coadd(frames, Q_cplx, sig)
        snr_orc = _fine_snr(orc, scene)
        snr_eq = _fine_snr(np.mean(frames, axis=0), scene)

        sub: Dict[str, Any] = {"oracle_snr": round(snr_orc, 4), "equal_pct": round(100.0 * snr_eq / snr_orc, 2)}
        for pm in ("none", "shift", "complex"):
            coadd, info = cross_frc_proper_coadd_2d(frames, n_angles=1, phase_mode=pm, return_weights=True)
            snr = _fine_snr(coadd, scene)
            sh = info["shifts_dx_dy"]
            err_dx = sh[:, 0] - dx_true
            err_dy = sh[:, 1] - dy_true
            err_dx -= float(np.median(err_dx))
            err_dy -= float(np.median(err_dy))
            sh_rms = float(np.sqrt(np.mean(err_dx**2 + err_dy**2)))
            sub[f"phase_{pm}"] = {
                "fine_snr": round(snr, 4),
                "pct_of_oracle": round(100.0 * snr / snr_orc, 2),
                "shift_err_rms_px": round(sh_rms, 4) if pm != "none" else None,
                "odd_phase_med_rad": info["odd_phase_rms_rad_min_med_max"][1],
            }
        out[label] = sub
    return out


def _ablation_b_coma_and_null_control() -> Dict[str, Any]:
    """Ablation B: True cubic primary-coma phase tails + symmetric low-SNR null control."""
    H = W = 320
    nf = 24
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.rfftfreq(W)[None, :]
    f2 = fx * fx + fy * fy

    # 1. Strong variable cubic primary coma across 18/24 frames (symmetric reference in 6 frames)
    rng = np.random.default_rng(710)
    scene = _make_scene(H, include_stars=True, seed=710)
    F_sc = rfft2(scene)
    sig = np.full(nf, 0.015, dtype=np.float64)
    frames_coma = np.empty((nf, H, W), dtype=np.float64)
    Q_coma = np.empty((nf, H, W // 2 + 1), dtype=np.complex128)
    for i in range(nf):
        otf_mag = _make_otf(H, W, 2.3, 2.3)
        if i < 6:
            phi = np.zeros_like(otf_mag)
        else:
            # Primary coma phase: strong cubic phase (up to ~1.4 rad at f=0.25 cyc/px)
            ang = rng.uniform(0.0, 2.0 * np.pi)
            amp = rng.uniform(55.0, 95.0)
            # Include slight centroid shift too, as real coma shifts peak vs centroid
            phi = amp * ((fx * np.cos(ang) + fy * np.sin(ang)) * f2) - 2.0 * np.pi * (fx * rng.uniform(-0.3, 0.3) + fy * rng.uniform(-0.3, 0.3))
        Q_coma[i] = otf_mag * np.exp(1j * phi)
        frames_coma[i] = irfft2(F_sc * Q_coma[i], s=(H, W)) + rng.normal(0.0, sig[i], (H, W)) + 0.05

    orc_coma = _oracle_complex_coadd(frames_coma, Q_coma, sig)
    snr_orc = _fine_snr(orc_coma, scene)
    coma_res: Dict[str, Any] = {
        "complex_oracle_snr": round(snr_orc, 4),
        "equal_pct": round(100.0 * _fine_snr(np.mean(frames_coma, axis=0), scene) / snr_orc, 2),
    }
    for pm in ("none", "shift", "complex"):
        coadd, info = cross_frc_proper_coadd_2d(frames_coma, n_angles=1, phase_mode=pm)
        snr = _fine_snr(coadd, scene)
        coma_res[f"phase_{pm}"] = {
            "fine_snr": round(snr, 4),
            "pct_of_oracle": round(100.0 * snr / snr_orc, 2),
            "odd_phase_min_med_max_rad": info["odd_phase_rms_rad_min_med_max"],
        }

    # 2. High-noise symmetric-PSF null control (4x higher noise -> must NOT overfit noise!)
    rng2 = np.random.default_rng(711)
    sig_hi = np.full(nf, 0.055, dtype=np.float64)
    Q_sym = np.stack([_make_otf(H, W, 2.3, 2.3) for _ in range(nf)], axis=0).astype(np.complex128)
    frames_sym = np.stack(
        [irfft2(F_sc * Q_sym[i], s=(H, W)) + rng2.normal(0.0, sig_hi[i], (H, W)) + 0.05 for i in range(nf)],
        axis=0,
    )
    orc_sym = _oracle_complex_coadd(frames_sym, Q_sym, sig_hi)
    snr_orc_sym = _fine_snr(orc_sym, scene)
    null_res: Dict[str, Any] = {"oracle_snr": round(snr_orc_sym, 4)}
    for pm in ("none", "shift", "complex"):
        coadd, info = cross_frc_proper_coadd_2d(frames_sym, n_angles=1, phase_mode=pm)
        snr = _fine_snr(coadd, scene)
        # Also verify white background noise is unchanged vs phase_mode="none"
        res_noise = coadd - irfft2(F_sc * _make_otf(H, W, 2.3, 2.3), s=(H, W)) - 0.05
        null_res[f"phase_{pm}"] = {
            "fine_snr": round(snr, 4),
            "pct_of_oracle": round(100.0 * snr / snr_orc_sym, 2),
            "residual_noise_std": round(float(np.std(res_noise)), 6),
            "odd_phase_med_rad": info["odd_phase_rms_rad_min_med_max"][1],
        }
    return {"comatic_asymmetric_psfs": coma_res, "high_noise_symmetric_null": null_res}


def _ablation_c_tile_vs_global_distortion() -> Dict[str, Any]:
    """Ablation C: Spatially varying distortion (`0 px` center -> `±0.9 px` corner drift) on `1024x1024`."""
    from scipy.ndimage import map_coordinates

    H = W = 1024
    nf = 16
    rng = np.random.default_rng(720)
    scene = _make_scene(H, include_stars=True, seed=720)
    F_sc = rfft2(scene)
    base_img = irfft2(F_sc * _make_otf(H, W, 2.2, 2.2), s=(H, W))

    yy, xx = np.mgrid[:H, :W].astype(np.float64)
    u = (xx - W / 2) / (W / 2)  # [-1, 1]
    v = (yy - H / 2) / (H / 2)
    r2 = u * u + v * v

    # Frames have random thermal/chromatic radial breathing scale + slight global drift:
    # center shifts ~0.05 px, corners shift up to ±0.85 px radially!
    k_scale = rng.uniform(-0.85, 0.85, nf)
    k_scale -= float(np.median(k_scale))
    g_dx = rng.uniform(-0.25, 0.25, nf)
    g_dy = rng.uniform(-0.25, 0.25, nf)
    g_dx -= float(np.median(g_dx))
    g_dy -= float(np.median(g_dy))
    sig = 0.015

    frames = np.empty((nf, H, W), dtype=np.float32)
    for i in range(nf):
        # Local displacement: global shift + radial pincushion/breathing term
        dx_map = g_dx[i] + k_scale[i] * u * np.clip(r2, 0.0, 1.5)
        dy_map = g_dy[i] + k_scale[i] * v * np.clip(r2, 0.0, 1.5)
        warped = map_coordinates(base_img, [yy - dy_map, xx - dx_map], order=3, mode="reflect")
        frames[i] = (warped + rng.normal(0.0, sig, (H, W)) + 0.05).astype(np.float32)

    c_sl = (slice(24, 280), slice(24, 280))
    cen_sl = (slice(384, 640), slice(384, 640))

    res: Dict[str, Any] = {
        "equal": {
            "corner_snr": round(_fine_snr(np.mean(frames, axis=0)[c_sl], scene[c_sl]), 4),
            "center_snr": round(_fine_snr(np.mean(frames, axis=0)[cen_sl], scene[cen_sl]), 4),
        }
    }
    for name, pm, sc in (
        ("tiled_none", "none", "tile"),
        ("tiled_shift_global", "shift", "global"),
        ("tiled_shift_tile", "shift", "tile"),
        ("tiled_complex_tile", "complex", "tile"),
    ):
        out, info = cross_frc_proper_coadd_tiled(
            frames, tile_size=512, overlap=128, guard_px=48, blend_mode="cosine",
            n_angles=1, phase_mode=pm, shift_scope=sc,
        )
        # Seam gradient check across x=512 / y=512
        gy_s = np.abs(out[512, 64:-64] - out[511, 64:-64])
        gy_i = np.abs(out[492, 64:-64] - out[491, 64:-64])
        res[name] = {
            "corner_snr": round(_fine_snr(out[c_sl], scene[c_sl]), 4),
            "center_snr": round(_fine_snr(out[cen_sl], scene[cen_sl]), 4),
            "seam_grad_ratio": round(float(np.median(gy_s) / max(np.median(gy_i), 1e-12)), 4),
            "tile_shift_max_px": info["tile_shift_max_px"],
            "elapsed_s": info["elapsed_s"],
        }
    return res


def _ablation_d_auto_anisotropy() -> Dict[str, Any]:
    """Ablation D: Verify `n_angles="auto"` across 4 regimes."""
    res: Dict[str, Any] = {}
    H = W = 320
    nf = 20
    scene = _make_scene(H, include_stars=True, seed=730)
    F_sc = rfft2(scene)

    # 1. Steady isotropic
    rng = np.random.default_rng(731)
    f_steady = np.stack([irfft2(F_sc * _make_otf(H, W, 2.3, 2.3), s=(H, W)) + rng.normal(0.0, 0.015, (H, W)) for _ in range(nf)])
    _, inf = cross_frc_proper_coadd_2d(f_steady, n_angles="auto")
    res["steady_isotropic"] = inf["anisotropy_diag"]

    # 2. Strong isotropic seeing swing (2.0-4.8 px + extinction, zero directional anisotropy)
    rng = np.random.default_rng(732)
    fw = np.array([2.0] * 6 + [4.8] * 14)
    T = np.array([1.0] * 6 + [0.55] * 6 + [1.0] * 8)
    f_iso_var = np.stack([irfft2(F_sc * T[i] * _make_otf(H, W, fw[i], fw[i]), s=(H, W)) + rng.normal(0.0, 0.018, (H, W)) for i in range(nf)])
    _, inf = cross_frc_proper_coadd_2d(f_iso_var, n_angles="auto")
    res["strong_isotropic_seeing_swing"] = inf["anisotropy_diag"]

    # 3. 1D guiding trails (6 crisp + 14 trailed 6.5x2.0 px)
    rng = np.random.default_rng(733)
    maj = np.array([2.0] * 6 + [6.5] * 14)
    ang = np.concatenate([np.zeros(6), rng.uniform(0.0, np.pi, 14)])
    f_trails = np.stack([irfft2(F_sc * _make_otf(H, W, maj[i], 2.0, ang[i]), s=(H, W)) + rng.normal(0.0, 0.018, (H, W)) for i in range(nf)])
    out_auto, inf = cross_frc_proper_coadd_2d(f_trails, n_angles="auto")
    out_1d, _ = cross_frc_proper_coadd_2d(f_trails, n_angles=1)
    res["guiding_trails_1d"] = {
        **inf["anisotropy_diag"],
        "snr_auto": round(_fine_snr(out_auto, scene), 4),
        "snr_1d": round(_fine_snr(out_1d, scene), 4),
    }

    # 4. Low-SNR small frame (192x192, 6x noise) -> must safely choose 1
    rng = np.random.default_rng(734)
    sc_sm = _make_scene(192, include_stars=True, seed=734)
    F_sm = rfft2(sc_sm)
    f_low = np.stack([irfft2(F_sm * _make_otf(192, 192, maj[i], 2.0, ang[i]), s=(192, 192)) + rng.normal(0.0, 0.11, (192, 192)) for i in range(nf)])
    _, inf = cross_frc_proper_coadd_2d(f_low, n_angles="auto")
    res["low_snr_small_frame"] = inf["anisotropy_diag"]
    return res


def _ablation_e_uneven_10x_multinight() -> Dict[str, Any]:
    """Ablation E: Uneven 10x variance disparity multi-night sub-masters (`N=4` and `N=6`)."""
    H = W = 320
    scene = _make_scene(H, include_stars=True, seed=740)
    F_sc = rfft2(scene)
    res: Dict[str, Any] = {}
    for label, fw, T, sig, seed in (
        (
            "N4_10x_var_short_sharp_vs_deep_blur",
            np.array([2.0, 4.2, 4.5, 4.8]),
            np.array([1.0, 1.0, 0.9, 1.05]),
            np.array([0.030, 0.0095, 0.0095, 0.0095]),
            741,
        ),
        (
            "N6_10x_var_mixed_rigs",
            np.array([1.9, 2.1, 3.8, 4.2, 4.6, 5.0]),
            np.array([0.85, 1.0, 1.0, 1.1, 0.7, 1.0]),
            np.array([0.028, 0.026, 0.009, 0.0085, 0.012, 0.009]),
            742,
        ),
    ):
        rng = np.random.default_rng(seed)
        nf = len(fw)
        Q = np.stack([T[i] * _make_otf(H, W, fw[i], fw[i]) for i in range(nf)], axis=0).astype(np.complex128)
        frames = np.stack([irfft2(F_sc * Q[i], s=(H, W)) + rng.normal(0.0, sig[i], (H, W)) + 0.05 for i in range(nf)])
        orc = _oracle_complex_coadd(frames, Q, sig)
        snr_orc = _fine_snr(orc, scene)
        out, info = cross_frc_proper_coadd_2d(frames, n_angles="auto", return_weights=True)
        snr_out = _fine_snr(out, scene)
        snr_eq = _fine_snr(np.mean(frames, axis=0), scene)
        iv = 1.0 / (sig * sig)
        iv_img = np.tensordot(iv / np.sum(iv), frames, axes=(0, 0))
        snr_iv = _fine_snr(iv_img, scene)
        sig_rel_err = float(np.max(np.abs((info["sig"] / np.median(info["sig"])) / (sig / np.median(sig)) - 1.0)))
        res[label] = {
            "oracle_snr": round(snr_orc, 4),
            "xfrc_snr": round(snr_out, 4),
            "xfrc_pct_of_oracle": round(100.0 * snr_out / snr_orc, 2),
            "equal_pct_of_oracle": round(100.0 * snr_eq / snr_orc, 2),
            "invvar_pct_of_oracle": round(100.0 * snr_iv / snr_orc, 2),
            "dc_ratio": round(float(np.sum(out - 0.05) / np.sum(scene)), 4),
            "sig_rel_max_err": round(sig_rel_err, 4),
            "selected_n_angles": info["n_angles"],
        }
    return res


def main() -> None:
    results = {
        "ablation_a_subpixel_jitter": _ablation_a_subpixel_jitter(),
        "ablation_b_coma_and_null_control": _ablation_b_coma_and_null_control(),
        "ablation_c_tile_vs_global_distortion": _ablation_c_tile_vs_global_distortion(),
        "ablation_d_auto_anisotropy": _ablation_d_auto_anisotropy(),
        "ablation_e_uneven_10x_multinight": _ablation_e_uneven_10x_multinight(),
    }
    out_path = REPO_DIR / "benchmarks" / "phase2_ablation_metrics.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
