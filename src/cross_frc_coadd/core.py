"""Blind PSF-free Leave-One-Out Cross-Power / `Cross-FRC_i(k, theta)` Proper Coaddition.

Reference open-source implementation accompanying the Research Note of the AAS
on blind non-parametric Fourier proper coaddition for astronomical imaging.

Given `N >= 3` registered, sky-subtracted, outlier-cleaned exposures `I_1, ..., I_N`
with unknown per-frame throughput `T_i`, unknown (potentially anisotropic) 2D
approximately centrosymmetric optical transfer function `P_i(k)`, and measurable
background noise variance `sigma_i^2`, each frame's unbiased leave-one-out
cross-power against the remaining `N - 1` frames satisfies:

    E[Re<F_i(k) * conj(F_{ref,-i}(k))>_B] = q_i(B) * q_{ref,-i}(B) * <|S|^2>_B

where `q_i(k) = T_i * P_i(k)`. Dividing by `q_{ref,-i}(B)`, smoothing, and
normalizing by the ensemble mean recovers the optimal Zackay & Ofek (2017)
transfer weight `q_i(k)` with:
  - Zero additive noise-power bias (unlike Fourier Burst Accumulation `|F_i(k)|^p`),
  - Zero parametric PSF fitting and zero point-star requirement,
  - Optional 2D directional wedge weighting (`n_angles >= 4`) to recover sharp
    cross-axis detail from 1D guiding or tracking trails,
  - Exact finite-`N` leave-one-out shrinkage debiasing down to `N = 3`,
  - White output background noise (`Var(C_proper) = 1 / D(0)`) and median-frame
    DC photometry conservation via Zackay & Ofek (2017b).
"""
from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.ndimage import gaussian_filter, gaussian_filter1d


def estimate_frame_noise_sigma(img2d: np.ndarray) -> float:
    """Compute the unit-noise-gain Immerkaer 3x3 Laplacian single-frame noise estimate."""
    a = np.asarray(img2d, dtype=np.float64)
    lap = (
        a[:-2, :-2] - 2.0 * a[:-2, 1:-1] + a[:-2, 2:]
        - 2.0 * a[1:-1, :-2] + 4.0 * a[1:-1, 1:-1] - 2.0 * a[1:-1, 2:]
        + a[2:, :-2] - 2.0 * a[2:, 1:-1] + a[2:, 2:]
    ) / 6.0
    m = float(np.median(lap))
    return max(1.4826 * float(np.median(np.abs(lap - m))), 1e-12)


def estimate_stack_noise_sigmas(
    frames: np.ndarray,
    t_rel: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Estimate per-frame noise via dither-invariant 2x2-blocked leave-one-out residuals.

    On resampled or debayered astronomical frames, single-frame 3x3 Laplacians
    probe Nyquist frequencies (`0.5 cyc/px`) where fractional dither shifts
    attenuate noise by up to 2x, injecting spurious 4x-5x variance swings.
    Measuring the MAD of 2x2 block-averaged, high-pass-filtered leave-one-out
    residuals (`I_i - c_i * mean(I_{-i})`) on the quietest 45% of high-pass
    background pixels integrates below the resampling roll-off, removes static
    scene structure and smooth gradients, and inverts the exact finite-`N`
    residual-variance system for any `N >= 3`.
    """
    nf, H, W = frames.shape
    h2, w2 = (H // 2) * 2, (W // 2) * 2
    # 2x2 block mean scaled by 2 so unit white noise retains sigma = 1.0
    blk = 0.5 * (
        frames[:, 0:h2:2, 0:w2:2]
        + frames[:, 0:h2:2, 1:w2:2]
        + frames[:, 1:h2:2, 0:w2:2]
        + frames[:, 1:h2:2, 1:w2:2]
    )
    # Remove smooth sky gradients and PSF-difference wings (sigma = 1.8 blocked px)
    hp = np.empty_like(blk)
    for i in range(nf):
        hp[i] = blk[i] - gaussian_filter(blk[i], 1.8)

    # Select the quietest 45% of high-pass background pixels
    mean_abs = gaussian_filter(np.mean(np.abs(hp), axis=0), 1.5)
    sky_mask = mean_abs <= float(np.percentile(mean_abs, 45))
    if int(np.sum(sky_mask)) < 64:
        sky_mask = np.ones((h2 // 2, w2 // 2), dtype=bool)

    if t_rel is None:
        t = np.ones(nf, dtype=np.float64)
    else:
        t = np.maximum(np.asarray(t_rel, dtype=np.float64), 0.05)

    hp_sum = np.sum(hp, axis=0)
    t_sum = float(np.sum(t))
    v_res = np.zeros(nf, dtype=np.float64)
    a_coef = np.zeros(nf, dtype=np.float64)
    for i in range(nf):
        t_ref = max((t_sum - t[i]) / max(nf - 1, 1), 0.05)
        c_i = t[i] / t_ref
        ref_i = (hp_sum - hp[i]) / max(nf - 1, 1)
        diff_i = (hp[i] - c_i * ref_i)[sky_mask]
        med_d = float(np.median(diff_i))
        sig_d = 1.4826 * float(np.median(np.abs(diff_i - med_d)))
        v_res[i] = sig_d * sig_d
        # Clamp c_i^2 / (N - 1)^2 < 0.85 for a positive denominator even at N = 3
        a_coef[i] = min((c_i * c_i) / max((nf - 1) ** 2, 1), 0.85)

    b_coef = 1.0 - a_coef
    S_v = float(np.sum(v_res / b_coef)) / (1.0 + float(np.sum(a_coef / b_coef)))
    v_est = (v_res - a_coef * S_v) / b_coef
    v_med = max(float(np.median(v_est[v_est > 0])) if np.any(v_est > 0) else float(np.median(v_res)), 1e-24)
    v_est = np.maximum(v_est, 0.15 * v_med)
    return np.sqrt(v_est)


def cross_frc_proper_coadd_2d(
    frames_nhw: np.ndarray,
    sig_est: Optional[np.ndarray] = None,
    n_angles: int = 1,
    n_iter_refine: int = 3,
    frc_floor: float = 0.03,
    smooth_radial_sigma: float = 1.4,
    preserve_pedestal: bool = True,
    return_weights: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run blind Leave-One-Out Cross-Power Proper Coaddition on a `(N, H, W)` stack.

    Parameters
    ----------
    frames_nhw : `(N, H, W)` float32/float64
        Pre-aligned, outlier-cleaned exposures (`N >= 3`).
    sig_est : optional `(N,)` float64
        Per-frame background noise standard deviations. Estimated automatically via
        the dither-phase-invariant 2x2-blocked leave-one-out temporal-residual
        estimator (`estimate_stack_noise_sigmas`) when omitted.
    n_angles : int
        Number of periodic angular sectors on `[0, pi)` (`1` = isotropic radial
        `Cross-FRC_i(k)`; `6` = 2D directional wedge `Cross-FRC_i(k, theta)` for
        1D guiding trails or directional aberrations).
    n_iter_refine : int
        Fixed-point iterations updating the leave-one-out reference weights (`3` default).
    frc_floor : float
        Minimum median leave-one-out `Cross-FRC` defining the high-SNR signal band;
        beyond this spatial frequency, relative weights are held constant from the
        last signal bins so noise never randomizes high-`k` weights.
    smooth_radial_sigma : float
        Gaussian radial smoothing kernel width in radial bin units (`1.4` default).
    preserve_pedestal : bool
        If `True`, restore the median 25th-percentile sky pedestal to the output.
    return_weights : bool
        If `True`, include estimated `q_2d`, `t_low`, and `sig` arrays in `info`.
    """
    t0 = time.perf_counter()
    arr = np.asarray(frames_nhw, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] < 3:
        raise ValueError(f"Expected (N>=3, H, W), got {arr.shape}")
    nf, H, W = arr.shape

    # Remove per-frame sky pedestal before FFTs; restore median pedestal if requested
    peds = np.array([float(np.percentile(arr[i, ::2, ::2], 25)) for i in range(nf)], dtype=np.float64)
    ref_ped = float(np.median(peds)) if preserve_pedestal else 0.0
    frames = arr - peds[:, None, None]

    auto_sig = sig_est is None
    if auto_sig:
        sig = estimate_stack_noise_sigmas(frames, t_rel=None)
    else:
        sig = np.maximum(np.asarray(sig_est, dtype=np.float64), 1e-12)
    inv_v = 1.0 / (sig * sig)

    F_raw = np.stack([rfft2(frames[i]) for i in range(nf)], axis=0)
    win = np.outer(np.hanning(H), np.hanning(W))
    F_win = np.stack([rfft2((frames[i] - float(np.mean(frames[i]))) * win) for i in range(nf)], axis=0)

    ky = np.fft.fftfreq(H) * H
    kx = np.fft.rfftfreq(W) * W
    kr = np.hypot(ky[:, None], kx[None, :])
    ang = np.arctan2(ky[:, None], kx[None, :]) % np.pi

    k_max = min(H, W) // 2
    bin_step = max(3, min(H, W) // 64)
    bin_edges = np.arange(0, k_max + bin_step, bin_step, dtype=np.float64)
    n_r = len(bin_edges) - 1
    k_c = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    r_idx = np.clip((kr / bin_step).astype(np.int32), 0, n_r - 1)
    a_idx = np.clip((ang / np.pi * n_angles).astype(np.int32), 0, n_angles - 1)
    flat_bin = (r_idx * n_angles + a_idx).ravel()
    n_bins = n_r * n_angles
    m_low = (kr >= 1.5) & (kr <= max(10.0, min(H, W) / 38.0))

    w_ref_2d = np.broadcast_to(inv_v[:, None, None], F_win.shape).copy()
    q_2d = np.ones((nf, H, W // 2 + 1), dtype=np.float64)
    q_prev = np.ones((nf, n_r, n_angles), dtype=np.float64)
    t_prev = np.ones(nf, dtype=np.float64)
    t_low = np.ones(nf, dtype=np.float64)
    frc_scores = np.zeros(nf, dtype=np.float64)

    for _it in range(max(1, n_iter_refine)):
        F_tot = np.sum(w_ref_2d * F_win, axis=0)
        W_tot = np.maximum(np.sum(w_ref_2d, axis=0), 1e-30)

        # Exact finite-N leave-one-out reference transfer factors (`q_{ref,-i}`, `t_{ref,-i}`)
        w_t_prev = t_prev * inv_v
        wt_sum = float(np.sum(w_t_prev))
        wtq_sum = float(np.sum(w_t_prev * t_prev))
        w_tab_prev = q_prev * inv_v[:, None, None]
        w_tab_sum = np.sum(w_tab_prev, axis=0)
        wq_tab_sum = np.sum(w_tab_prev * q_prev, axis=0)

        cp_grid = np.zeros((nf, n_r, n_angles), dtype=np.float64)
        frc_grid = np.zeros((nf, n_r, n_angles), dtype=np.float64)

        for i in range(nf):
            Fi = F_win[i]
            wi = w_ref_2d[i]
            Fref = (F_tot - wi * Fi) / np.maximum(W_tot - wi, 1e-30)
            cross = np.real(Fi * np.conj(Fref))

            t_ref_minus_i = (wtq_sum - w_t_prev[i] * t_prev[i]) / max(wt_sum - w_t_prev[i], 1e-30)
            num_lo = float(np.sum(cross[m_low]))
            den_lo = max(float(np.sum(np.abs(Fref[m_low]) ** 2)), 1e-30)
            t_low[i] = max((num_lo / den_lo) * t_ref_minus_i, 0.05)

            cr_f = cross.ravel()
            p1_f = (np.abs(Fi) ** 2).ravel()
            p2_f = (np.abs(Fref) ** 2).ravel()
            num_b = np.bincount(flat_bin, weights=cr_f, minlength=n_bins)
            da_b = np.bincount(flat_bin, weights=p1_f, minlength=n_bins)
            db_b = np.bincount(flat_bin, weights=p2_f, minlength=n_bins)
            cnt_b = np.maximum(np.bincount(flat_bin, minlength=n_bins), 1)
            cp_grid[i] = np.maximum(num_b / cnt_b, 0.0).reshape(n_r, n_angles)
            frc_grid[i] = (num_b / np.maximum(np.sqrt(da_b * db_b), 1e-30)).reshape(n_r, n_angles)

        t_low /= max(float(np.median(t_low)), 1e-9)
        t_mean = float(np.mean(t_low))

        cp_sm = np.empty_like(cp_grid)
        for i in range(nf):
            q_ref_minus_i = (wq_tab_sum - w_tab_prev[i] * q_prev[i]) / np.maximum(w_tab_sum - w_tab_prev[i], 1e-30)
            tmp = cp_grid[i] / np.maximum(q_ref_minus_i, 0.05)
            tmp = gaussian_filter1d(tmp, sigma=smooth_radial_sigma, axis=0, mode="nearest")
            if n_angles > 1:
                tmp = 0.2 * np.roll(tmp, -1, axis=1) + 0.6 * tmp + 0.2 * np.roll(tmp, 1, axis=1)
            cp_sm[i] = np.maximum(tmp, 0.0)

        mean_cp = np.maximum(np.mean(cp_sm, axis=0), 1e-30)
        med_frc = np.median(frc_grid, axis=0)

        q_tab = np.empty((nf, n_r, n_angles), dtype=np.float64)
        for a in range(n_angles):
            good_r = np.where((k_c >= 4.0) & (med_frc[:, a] >= frc_floor))[0]
            r_hi = int(good_r[-1]) if len(good_r) >= 2 else min(n_r - 1, 6)
            for i in range(nf):
                rel = np.clip((cp_sm[i, :, a] / mean_cp[:, a]) * t_mean, 0.02, 5.0)
                if r_hi < n_r - 1:
                    tail = float(np.median(rel[max(1, r_hi - 2) : r_hi + 1]))
                    rel[r_hi + 1 :] = tail
                ramp = np.clip((k_c - 3.0) / 8.0, 0.0, 1.0)
                rel_a = (1.0 - ramp) * t_low[i] + ramp * rel
                q_tab[i, :, a] = gaussian_filter1d(rel_a, sigma=1.1, mode="nearest")

        q_prev = q_tab.copy()
        t_prev = t_low.copy()

        # Refine dither-phase-invariant temporal-residual noise estimate once blind t_low is known
        if auto_sig and _it == 0:
            sig = estimate_stack_noise_sigmas(frames, t_rel=t_low)
            inv_v = 1.0 / (sig * sig)

        # Diagnostic integrated Cross-FRC quality score per frame
        for i in range(nf):
            pos_f = np.maximum(np.mean(frc_grid[i, 1:, :], axis=1), 0.0)
            frc_scores[i] = float(np.sum(pos_f * pos_f * k_c[1:]) / max(float(np.sum(k_c[1:])), 1.0))

        kr_f = kr.ravel()
        if n_angles == 1:
            for i in range(nf):
                q_2d[i] = np.interp(kr_f, k_c, q_tab[i, :, 0]).reshape(H, W // 2 + 1)
        else:
            a_pos = (ang / np.pi) * n_angles - 0.5
            a0 = np.floor(a_pos).astype(np.int32) % n_angles
            a1 = (a0 + 1) % n_angles
            ta = a_pos - np.floor(a_pos)
            idx_y, idx_x = np.ogrid[:H, : W // 2 + 1]
            for i in range(nf):
                vals_a = np.empty((n_angles, H, W // 2 + 1), dtype=np.float64)
                for a in range(n_angles):
                    vals_a[a] = np.interp(kr_f, k_c, q_tab[i, :, a]).reshape(H, W // 2 + 1)
                q_2d[i] = (1.0 - ta) * vals_a[a0, idx_y, idx_x] + ta * vals_a[a1, idx_y, idx_x]

        q_2d[:, 0, 0] = t_low
        w_ref_2d = q_2d * inv_v[:, None, None]

    # Exact Zackay & Ofek (2017b) white-noise proper coaddition
    num = np.sum((q_2d * inv_v[:, None, None]) * F_raw, axis=0)
    D_k = np.sum((q_2d * q_2d) * inv_v[:, None, None], axis=0)
    D_0 = float(D_k[0, 0])
    coadd = irfft2(num / np.sqrt(np.maximum(D_k * D_0, 1e-30)), s=(H, W)) + ref_ped

    info: Dict[str, Any] = {
        "method": "cross_frc_proper_coadd",
        "n_frames": nf,
        "n_angles": n_angles,
        "n_iter_refine": n_iter_refine,
        "frc_floor": frc_floor,
        "throughput_min_med_max": [
            round(float(np.min(t_low)), 4),
            round(float(np.median(t_low)), 4),
            round(float(np.max(t_low)), 4),
        ],
        "noise_sigma_min_med_max": [
            round(float(np.min(sig)), 7),
            round(float(np.median(sig)), 7),
            round(float(np.max(sig)), 7),
        ],
        "frc_score_min_med_max": [
            round(float(np.min(frc_scores)), 4),
            round(float(np.median(frc_scores)), 4),
            round(float(np.max(frc_scores)), 4),
        ],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    if return_weights:
        info["q_2d"] = q_2d
        info["t_low"] = t_low
        info["sig"] = sig
    return coadd.astype(np.float32), info


def cross_frc_proper_coadd(
    cube: np.ndarray,
    n_angles: int = 1,
    n_iter_refine: int = 3,
    frc_floor: float = 0.03,
    preserve_pedestal: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run blind Leave-One-Out Cross-Power Proper Coaddition on `(N, H, W)` or `(N, C, H, W)` stacks."""
    arr = np.asarray(cube, dtype=np.float32)
    if arr.ndim == 3:
        return cross_frc_proper_coadd_2d(
            arr,
            n_angles=n_angles,
            n_iter_refine=n_iter_refine,
            frc_floor=frc_floor,
            preserve_pedestal=preserve_pedestal,
        )
    if arr.ndim != 4:
        raise ValueError(f"Expected (N, H, W) or (N, C, H, W), got {arr.shape}")
    n_ch = arr.shape[1]
    out_c = []
    ch_infos: Dict[str, Any] = {}
    t0 = time.perf_counter()
    for c in range(n_ch):
        c_img, c_info = cross_frc_proper_coadd_2d(
            arr[:, c],
            n_angles=n_angles,
            n_iter_refine=n_iter_refine,
            frc_floor=frc_floor,
            preserve_pedestal=preserve_pedestal,
        )
        out_c.append(c_img)
        ch_infos[f"ch{c}"] = c_info
    return np.stack(out_c, axis=0).astype(np.float32), {
        "method": "cross_frc_proper_coadd_rgb",
        "n_frames": int(arr.shape[0]),
        "n_channels": n_ch,
        "n_angles": n_angles,
        "channels": ch_infos,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
