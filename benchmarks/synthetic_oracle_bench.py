"""Controlled 5-regime ground-truth Oracle benchmark for `cross_frc_coadd`.

Evaluates 8 coaddition methods against exact known ground truth across 5 regimes:
  1. Variable seeing + correlated low-altitude extinction (`N = 40`)
  2. 1D directional guiding/tracking trails (`10` crisp + `30` trailed at random PAs)
  3. Starless extended nebula / dust filaments (`0` point stars)
  4. Photon-starved low-SNR sweep (`0.5x` to `6.0x` background noise)
  5. Small-`N` multi-night coaddition (`N = 4` nights, verifying finite-`N` debiasing)
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.ndimage import gaussian_filter, gaussian_filter1d

import cross_frc_coadd as cfrc

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def make_synthetic_scene(size: int = 384, include_stars: bool = True, seed: int = 20261227) -> np.ndarray:
    """Create a positive multi-scale astrophysical ground-truth scene."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size].astype(np.float64)
    cy, cx = size / 2.0, size / 2.0
    dx, dy = (xx - cx) / (size * 0.35), (yy - cy) / (size * 0.35)
    rr = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)

    env = 0.25 * np.exp(-0.9 * rr * rr)
    spiral = 0.08 * np.exp(-1.1 * rr * rr) * (0.5 + 0.5 * np.cos(2.0 * th - 5.5 * np.log(rr + 0.18)))
    wn = rng.normal(0.0, 1.0, (size, size))
    F_wn = rfft2(wn)
    ky = np.fft.fftfreq(size)
    kx = np.fft.rfftfreq(size)
    fr = np.hypot(ky[:, None], kx[None, :])
    filt = np.where(fr > 0, np.maximum(fr * size, 1.0) ** (-1.1), 0.0) * np.exp(-((fr * 2.2) ** 4))
    turb = irfft2(F_wn * filt, s=(size, size))
    turb = (turb - np.mean(turb)) / max(np.std(turb), 1e-9)
    ridges = np.exp(-np.abs(turb) * 2.5) * (0.14 * np.exp(-0.6 * rr * rr))
    fine_knots = np.maximum(turb - 1.2, 0.0) * (0.12 * np.exp(-0.5 * rr * rr))
    scene = np.maximum(env + spiral + ridges + fine_knots, 0.0)

    if include_stars:
        n_stars = 90
        xs = rng.uniform(28, size - 28, n_stars)
        ys = rng.uniform(28, size - 28, n_stars)
        fluxes = np.clip(0.35 * (rng.pareto(1.4, n_stars) + 0.25), 0.08, 6.0)
        for sx, sy, fl in zip(xs, ys, fluxes):
            ix, iy = int(round(sx)), int(round(sy))
            y1, y2 = max(0, iy - 4), min(size, iy + 5)
            x1, x2 = max(0, ix - 4), min(size, ix + 5)
            g = np.exp(-0.5 * ((xx[y1:y2, x1:x2] - sx) ** 2 + (yy[y1:y2, x1:x2] - sy) ** 2) / (0.45**2))
            g /= max(float(np.sum(g)), 1e-12)
            scene[y1:y2, x1:x2] += fl * g

    scene /= max(float(np.percentile(scene, 95)), 1e-9) * 2.5
    return scene.astype(np.float64)


def make_anisotropic_otf_2d(h: int, w: int, fwhm_major: float, fwhm_minor: float, angle_rad: float = 0.0) -> np.ndarray:
    """Analytical 2D real positive Gaussian OTF for circular or elliptically trailed PSFs."""
    sig_maj = max(fwhm_major, 0.5) / 2.35482
    sig_min = max(fwhm_minor, 0.5) / 2.35482
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.rfftfreq(w)[None, :]
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    k_maj = c * kx + s * ky
    k_min = -s * kx + c * ky
    otf = np.exp(-2.0 * (np.pi**2) * ((sig_maj * k_maj) ** 2 + (sig_min * k_min) ** 2))
    return np.clip(otf, 0.0, 1.0).astype(np.float64)


def cross_frc_proper_coadd(
    frames: np.ndarray,
    n_angles: int = 1,
    n_iter_refine: int = 3,
    frc_floor: float = 0.03,
) -> Tuple[np.ndarray, np.ndarray]:
    out, info = cfrc.cross_frc_proper_coadd_2d(
        frames,
        sig_est=None,
        n_angles=n_angles,
        n_iter_refine=n_iter_refine,
        frc_floor=frc_floor,
        preserve_pedestal=True,
        return_weights=True,
    )
    return out.astype(np.float64), info["q_2d"]


def run_all_methods_on_cube(
    frames: np.ndarray,
    true_T: np.ndarray,
    true_otf_2d: np.ndarray,
    true_sig: np.ndarray,
    fwhm_est: np.ndarray,
    scene_truth: np.ndarray,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Any]]:
    nf, H, W = frames.shape
    sig_est = np.array([cfrc.estimate_frame_noise_sigma(frames[i]) for i in range(nf)], dtype=np.float64)
    inv_v = 1.0 / (sig_est**2)
    F_raw = np.stack([rfft2(frames[i]) for i in range(nf)], axis=0)

    ref0 = np.average(frames, axis=0, weights=inv_v)
    r_sm = gaussian_filter(ref0, 10.0)
    r_net = r_sm - np.mean(r_sm)
    den_r = max(float(np.sum(r_net * r_net)), 1e-18)
    T_est = np.array(
        [
            float(np.clip(np.sum((gaussian_filter(frames[i], 10.0) - np.mean(frames[i])) * r_net) / den_r, 0.1, 3.0))
            for i in range(nf)
        ]
    )
    T_est /= max(float(np.median(T_est)), 1e-9)

    outputs: Dict[str, np.ndarray] = {}
    outputs["equal"] = np.mean(frames, axis=0) / max(float(np.mean(T_est)), 1e-9)

    w_iv = T_est * inv_v
    outputs["invvar"] = np.tensordot(w_iv / np.sum(T_est * w_iv), frames, axes=(0, 0))

    w_psf = (T_est * inv_v) / np.maximum(fwhm_est**2, 0.5)
    outputs["scalar_psf_snr"] = np.tensordot(w_psf / np.sum(T_est * w_psf), frames, axes=(0, 0))

    mag = np.stack([gaussian_filter(np.abs(F_raw[i]), 1.5) for i in range(nf)], axis=0)
    w_fba = mag**2
    F_fba = np.sum(w_fba * (F_raw / T_est[:, None, None]), axis=0) / np.maximum(np.sum(w_fba, axis=0), 1e-30)
    outputs["fba_p2"] = irfft2(F_fba, s=(H, W))

    P_fwhm = np.stack([make_anisotropic_otf_2d(H, W, float(fw), float(fw), 0.0) for fw in fwhm_est], axis=0)
    num_fw = np.sum((P_fwhm * inv_v[:, None, None]) * F_raw, axis=0)
    D_fw = np.sum((P_fwhm**2) * inv_v[:, None, None], axis=0)
    outputs["zo_fwhm_only"] = irfft2(num_fw / np.sqrt(np.maximum(D_fw * D_fw[0, 0], 1e-30)), s=(H, W)) / max(
        float(np.mean(T_est)), 1e-9
    )

    outputs["cross_frc_radial"], _ = cross_frc_proper_coadd(frames, n_angles=1, n_iter_refine=3)
    outputs["cross_frc_2d"], q_2d = cross_frc_proper_coadd(frames, n_angles=6, n_iter_refine=3)

    inv_v_true = 1.0 / (true_sig**2)
    q_true = true_T[:, None, None] * true_otf_2d
    num_or = np.sum((q_true * inv_v_true[:, None, None]) * F_raw, axis=0)
    D_or = np.sum((q_true**2) * inv_v_true[:, None, None], axis=0)
    outputs["oracle_zo_2d"] = irfft2(num_or / np.sqrt(np.maximum(D_or * D_or[0, 0], 1e-30)), s=(H, W))

    F_tr = rfft2(scene_truth - np.mean(scene_truth))
    ky = np.fft.fftfreq(H) * H
    kx = np.fft.rfftfreq(W) * W
    kr = np.hypot(ky[:, None], kx[None, :])
    m_mid = (kr >= 16.0) & (kr <= 48.0)
    m_fine = (kr >= 48.0) & (kr <= 110.0)
    m_hf_noise = (kr >= 145.0) & (kr <= 185.0)
    m_lf_noise = (kr >= 3.0) & (kr <= 14.0)

    metrics: Dict[str, Dict[str, float]] = {}
    eq_noise_ref = None
    eq_sig_fine_ref = None
    for name, img in outputs.items():
        dc_ratio = float(np.sum(img) / max(float(np.sum(scene_truth)), 1e-12))
        Fc = rfft2(img - np.mean(img))

        def _band_frc_and_mtf(mask: np.ndarray) -> Tuple[float, float, float]:
            num = float(np.sum(np.real(Fc[mask] * np.conj(F_tr[mask]))))
            dc = float(np.sum(np.abs(Fc[mask]) ** 2))
            dt = float(np.sum(np.abs(F_tr[mask]) ** 2))
            mtf = max(num / max(dt, 1e-30), 0.0)
            frc = num / max(np.sqrt(dc * dt), 1e-30)
            noise_p = max(dc - (num * num) / max(dt, 1e-30), 0.0)
            snr = np.sqrt(max((num * num) / max(dt, 1e-30), 0.0) / max(noise_p, 1e-30))
            return frc, mtf, snr

        _, _, snr_mid = _band_frc_and_mtf(m_mid)
        frc_fine, mtf_fine, snr_fine = _band_frc_and_mtf(m_fine)
        _, _, snr_lf = _band_frc_and_mtf(m_lf_noise)

        hf_rms = float(np.sqrt(np.mean(np.abs(Fc[m_hf_noise]) ** 2)))
        if eq_noise_ref is None:
            eq_noise_ref = hf_rms
            eq_sig_fine_ref = max(mtf_fine, 1e-12)

        k_bins = np.arange(6, 150, 4)
        frcs_k = []
        for kb in k_bins:
            mk = (kr >= kb - 2) & (kr < kb + 2)
            n_k = float(np.sum(np.real(Fc[mk] * np.conj(F_tr[mk]))))
            d_k = max(np.sqrt(float(np.sum(np.abs(Fc[mk]) ** 2)) * float(np.sum(np.abs(F_tr[mk]) ** 2))), 1e-30)
            frcs_k.append(n_k / d_k)
        f_sm = gaussian_filter1d(np.array(frcs_k), 1.0)
        idx50 = np.where(f_sm < 0.50)[0]
        k50 = float(k_bins[idx50[0]]) if len(idx50) > 0 else float(k_bins[-1])
        res50_px = H / max(k50, 1.0)

        metrics[name] = {
            "Fine_SNR": round(snr_fine, 3),
            "Mid_SNR": round(snr_mid, 3),
            "LF_SNR": round(snr_lf, 2),
            "Fine_MTF_rel": round(mtf_fine / eq_sig_fine_ref, 3),
            "Truth_FRC_fine": round(frc_fine, 4),
            "Res50_px": round(res50_px, 2),
            "HF_Noise_rel": round(hf_rms / eq_noise_ref, 3),
            "DC_Flux_ratio": round(dc_ratio, 4),
        }

    curves: Dict[str, Any] = {"k_bins": np.arange(6, 150, 4).astype(np.float64), "q_2d": q_2d}
    for name, img in outputs.items():
        Fc = rfft2(img - np.mean(img))
        k_bins = curves["k_bins"]
        frcs_k = []
        for kb in k_bins:
            mk = (kr >= kb - 2) & (kr < kb + 2)
            n_k = float(np.sum(np.real(Fc[mk] * np.conj(F_tr[mk]))))
            d_k = max(np.sqrt(float(np.sum(np.abs(Fc[mk]) ** 2)) * float(np.sum(np.abs(F_tr[mk]) ** 2))), 1e-30)
            frcs_k.append(n_k / d_k)
        curves[f"tfrc_{name}"] = gaussian_filter1d(np.array(frcs_k), 1.0)

    return metrics, curves


def simulate_frames(
    scene: np.ndarray, true_T: np.ndarray, true_otf_2d: np.ndarray, true_sig: np.ndarray, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    nf, H, W = true_otf_2d.shape[0], scene.shape[0], scene.shape[1]
    F_sc = rfft2(scene)
    frames = np.empty((nf, H, W), dtype=np.float64)
    for i in range(nf):
        clean = irfft2(F_sc * (true_T[i] * true_otf_2d[i]), s=(H, W))
        frames[i] = clean + rng.normal(0.0, true_sig[i], (H, W))
    return frames


def main() -> None:
    t0 = time.perf_counter()
    H = W = 384
    nf = 40
    scene_stars = make_synthetic_scene(H, include_stars=True, seed=20261227)
    scene_starless = make_synthetic_scene(H, include_stars=False, seed=20261228)
    all_res: Dict[str, Any] = {}

    # Regime 1: Mixed seeing + low-altitude extinction
    T1 = np.array([1.0] * 10 + [0.50] * 10 + [1.0] * 20, dtype=np.float64)
    fw1 = np.array([2.0] * 10 + [2.1] * 10 + [4.6] * 20, dtype=np.float64)
    sig1 = np.array([0.020] * 10 + [0.042] * 10 + [0.018] * 20, dtype=np.float64)
    otf1 = np.stack([make_anisotropic_otf_2d(H, W, f, f, 0.0) for f in fw1], axis=0)
    m1, _ = run_all_methods_on_cube(simulate_frames(scene_stars, T1, otf1, sig1, seed=101), T1, otf1, sig1, fw1, scene_stars)
    all_res["regime1_mixed_seeing_extinction"] = m1

    # Regime 2: 1D directional guiding trails
    rng2 = np.random.default_rng(202)
    T2 = np.ones(nf, dtype=np.float64)
    sig2 = np.full(nf, 0.022, dtype=np.float64)
    maj2 = np.array([2.0] * 10 + [6.5] * 30, dtype=np.float64)
    min2 = np.full(nf, 2.0, dtype=np.float64)
    ang2 = np.concatenate([np.zeros(10), rng2.uniform(0.0, np.pi, 30)])
    ang2[10] = np.deg2rad(35.0)
    fw2_scalar = np.sqrt(maj2 * min2)
    otf2 = np.stack([make_anisotropic_otf_2d(H, W, maj2[i], min2[i], ang2[i]) for i in range(nf)], axis=0)
    m2, c2 = run_all_methods_on_cube(simulate_frames(scene_stars, T2, otf2, sig2, seed=202), T2, otf2, sig2, fw2_scalar, scene_stars)
    all_res["regime2_1d_guiding_trails"] = m2

    # Regime 3: Starless extended nebula (zero point stars)
    rng3 = np.random.default_rng(303)
    fw3 = np.concatenate([np.full(12, 2.0), np.full(14, 3.6), np.full(14, 5.2)])
    T3 = rng3.uniform(0.65, 1.05, nf)
    sig3 = rng3.uniform(0.014, 0.030, nf)
    otf3 = np.stack([make_anisotropic_otf_2d(H, W, f, f, 0.0) for f in fw3], axis=0)
    m3, c3 = run_all_methods_on_cube(
        simulate_frames(scene_starless, T3, otf3, sig3, seed=303), T3, otf3, sig3, np.full(nf, 3.6), scene_starless
    )
    all_res["regime3_starless_nebula"] = m3

    # Regime 4: Low-SNR robustness sweep (0.5x to 6.0x noise)
    snr_sweep = {}
    for mult in (0.5, 1.0, 2.0, 3.5, 6.0):
        ms, _ = run_all_methods_on_cube(
            simulate_frames(scene_stars, T1, otf1, sig1 * mult, seed=404 + int(mult * 10)),
            T1,
            otf1,
            sig1 * mult,
            fw1,
            scene_stars,
        )
        snr_sweep[f"noise_{mult:.1f}x"] = ms
    all_res["regime4_low_snr_sweep"] = snr_sweep

    # Regime 5: Small-N multi-night coaddition (N = 4)
    T5 = np.array([1.0, 0.55, 0.95, 0.90], dtype=np.float64)
    fw5 = np.array([2.0, 2.2, 3.8, 5.0], dtype=np.float64)
    sig5 = np.array([0.008, 0.015, 0.007, 0.007], dtype=np.float64)
    otf5 = np.stack([make_anisotropic_otf_2d(H, W, f, f, 0.0) for f in fw5], axis=0)
    m5, _ = run_all_methods_on_cube(simulate_frames(scene_stars, T5, otf5, sig5, seed=505), T5, otf5, sig5, fw5, scene_stars)
    all_res["regime5_small_n_4nights"] = m5

    np.savez_compressed(
        RESULTS_DIR / "synthetic_plot_arrays.npz",
        k_bins=c3["k_bins"],
        r2_true_otf_f10=otf2[10],
        r2_est_q2d_f10=c2["q_2d"][10],
        r2_angle_deg=np.float64(35.0),
        r3_tfrc_equal=c3["tfrc_equal"],
        r3_tfrc_invvar=c3["tfrc_invvar"],
        r3_tfrc_fba=c3["tfrc_fba_p2"],
        r3_tfrc_zo_fwhm=c3["tfrc_zo_fwhm_only"],
        r3_tfrc_xfrc_1d=c3["tfrc_cross_frc_radial"],
        r3_tfrc_oracle=c3["tfrc_oracle_zo_2d"],
    )

    p_out = RESULTS_DIR / "synthetic_oracle_metrics.json"
    p_out.write_text(json.dumps(all_res, indent=2) + "\n", encoding="utf-8")
    print(f"Saved synthetic oracle benchmark -> {p_out} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
