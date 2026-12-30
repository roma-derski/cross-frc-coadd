"""Blind PSF-free Leave-One-Out Cross-Power / `Cross-FRC_i(k, theta)` Proper Coaddition.

Reference open-source implementation accompanying the Research Note of the AAS
on blind non-parametric Fourier proper coaddition for astronomical imaging.

Given `N >= 3` registered exposures `I_1, ..., I_N` with unknown per-frame
throughput `T_i`, unknown (potentially anisotropic or asymmetric) 2D optical
transfer function `P_i(k)`, and measurable background noise variance `sigma_i^2`,
each frame's unbiased leave-one-out cross-power against the remaining `N - 1`
frames satisfies:

    E[Re<F_i(k) * conj(F_{ref,-i}(k))>_B] = q_i(B) * q_{ref,-i}(B) * <|S|^2>_B

where `q_i(k) = T_i * P_i(k)`. Dividing by `q_{ref,-i}(B)`, smoothing, and
normalizing by the ensemble mean recovers the optimal Zackay & Ofek (2017)
transfer weight `q_i(k)` with:
  - Zero additive noise-power bias (unlike Fourier Burst Accumulation `|F_i(k)|^p`),
  - Zero parametric PSF fitting and zero point-star requirement,
  - Automatic directional anisotropy detection (`n_angles="auto"`, defaulting to
    `1` on isotropic or bin-starved stacks and `6` periodic wedges on 1D guiding
    trails or anisotropic aberrations),
  - Complex cross-power sub-pixel shift alignment (`phase_mode="shift"`),
    Zernike-orthogonalized cubic coma/trefoil odd-phase conjugation
    (`phase_mode="complex"`), and always-on zero-noise-bias odd-phase diagnostics,
  - Exact finite-`N` leave-one-out shrinkage debiasing down to `N = 3`,
  - Automatic non-finite/dither-border masking, opt-in 2D polynomial sky
    alignment (`bg_order` in `{0, 1, 2}`), and opt-in seeing-aware gradient-
    protected pre-FFT outlier rejection (`reject_sigma`),
  - White output background noise (`Var(C_proper) = 1 / D(0)`) and median-frame
    DC photometry conservation via Zackay & Ofek (2017b).
"""
from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from .phase import (
    apply_fourier_shifts_spatial,
    apply_fourier_shifts_spec,
    detect_anisotropy_n_angles,
    estimate_odd_phase_model,
    estimate_subpixel_shifts,
)
from .preprocessing import (
    detect_valid_mask,
    reject_and_inpaint_stack,
    subtract_stack_backgrounds,
)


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
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Estimate per-frame noise via dither-invariant 2x2-blocked leave-one-out residuals."""
    nf, H, W = frames.shape
    h2, w2 = (H // 2) * 2, (W // 2) * 2
    if h2 < 4 or w2 < 4:
        return np.array([estimate_frame_noise_sigma(frames[i]) for i in range(nf)], dtype=np.float64)

    has_mask = valid_mask is not None and not bool(np.all(valid_mask))

    if not has_mask:
        blk = 0.5 * (
            frames[:, 0:h2:2, 0:w2:2]
            + frames[:, 0:h2:2, 1:w2:2]
            + frames[:, 1:h2:2, 0:w2:2]
            + frames[:, 1:h2:2, 1:w2:2]
        )
        hp = np.empty_like(blk, dtype=np.float64)
        for i in range(nf):
            hp[i] = blk[i] - gaussian_filter(blk[i], 1.8)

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
            a_coef[i] = min((c_i * c_i) / max((nf - 1) ** 2, 1), 0.85)

        b_coef = 1.0 - a_coef
        S_v = float(np.sum(v_res / b_coef)) / (1.0 + float(np.sum(a_coef / b_coef)))
        v_est = (v_res - a_coef * S_v) / b_coef
        v_med = max(float(np.median(v_est[v_est > 0])) if np.any(v_est > 0) else float(np.median(v_res)), 1e-24)
        v_est = np.maximum(v_est, 0.15 * v_med)
        return np.sqrt(v_est)

    vm = np.asarray(valid_mask, dtype=bool)
    blk_valid = (
        vm[:, 0:h2:2, 0:w2:2]
        & vm[:, 0:h2:2, 1:w2:2]
        & vm[:, 1:h2:2, 0:w2:2]
        & vm[:, 1:h2:2, 1:w2:2]
    )
    safe_f = np.where(vm, frames, 0.0)
    blk = 0.5 * (
        safe_f[:, 0:h2:2, 0:w2:2]
        + safe_f[:, 0:h2:2, 1:w2:2]
        + safe_f[:, 1:h2:2, 0:w2:2]
        + safe_f[:, 1:h2:2, 1:w2:2]
    )
    hp = np.zeros_like(blk, dtype=np.float64)
    for i in range(nf):
        w_i = blk_valid[i].astype(np.float64)
        num_g = gaussian_filter(blk[i] * w_i, 1.8)
        den_g = gaussian_filter(w_i, 1.8)
        sm_i = np.where(den_g > 1e-6, num_g / np.maximum(den_g, 1e-6), 0.0)
        hp[i] = np.where(blk_valid[i], blk[i] - sm_i, 0.0)

    n_blk = np.sum(blk_valid, axis=0)
    cov_ok = n_blk >= min(nf, 3)
    abs_sum = np.sum(np.abs(hp) * blk_valid, axis=0)
    mean_abs_raw = np.where(n_blk > 0, abs_sum / np.maximum(n_blk, 1), 0.0)
    w_cov = cov_ok.astype(np.float64)
    den_c = gaussian_filter(w_cov, 1.5)
    mean_abs = np.where(den_c > 1e-6, gaussian_filter(mean_abs_raw * w_cov, 1.5) / np.maximum(den_c, 1e-6), np.inf)

    if int(np.sum(cov_ok)) >= 64:
        p45 = float(np.percentile(mean_abs[cov_ok], 45))
        sky_mask = cov_ok & (mean_abs <= p45)
        if int(np.sum(sky_mask)) < 64:
            sky_mask = cov_ok
    else:
        sky_mask = n_blk >= 2

    if t_rel is None:
        t = np.ones(nf, dtype=np.float64)
    else:
        t = np.maximum(np.asarray(t_rel, dtype=np.float64), 0.05)

    hp_sum = np.sum(hp * blk_valid, axis=0)
    t_map_sum = np.sum(blk_valid * t[:, None, None], axis=0)
    v_res = np.zeros(nf, dtype=np.float64)
    a_coef = np.zeros(nf, dtype=np.float64)

    for i in range(nf):
        n_other = n_blk - blk_valid[i].astype(np.int32)
        m_i = sky_mask & blk_valid[i] & (n_other >= 2)
        if int(np.sum(m_i)) < 16:
            m_i = blk_valid[i] & (n_other >= 1)
        if int(np.sum(m_i)) < 8:
            vals_i = hp[i][blk_valid[i]]
            sig_d = 1.4826 * float(np.median(np.abs(vals_i - np.median(vals_i)))) if vals_i.size > 4 else 1e-6
            v_res[i] = max(sig_d * sig_d, 1e-24)
            a_coef[i] = 0.0
            continue
        t_ref_m = np.maximum((t_map_sum[m_i] - t[i]) / n_other[m_i], 0.05)
        c_m = t[i] / t_ref_m
        ref_m = (hp_sum[m_i] - hp[i, m_i]) / n_other[m_i]
        diff_i = hp[i, m_i] - c_m * ref_m
        med_d = float(np.median(diff_i))
        sig_d = 1.4826 * float(np.median(np.abs(diff_i - med_d)))
        v_res[i] = sig_d * sig_d
        n_eff = max(float(np.median(n_other[m_i])), 1.0)
        c_med = float(np.median(c_m))
        a_coef[i] = min((c_med * c_med) / (n_eff * n_eff), 0.85)

    b_coef = 1.0 - a_coef
    S_v = float(np.sum(v_res / b_coef)) / (1.0 + float(np.sum(a_coef / b_coef)))
    v_est = (v_res - a_coef * S_v) / b_coef
    v_med = max(float(np.median(v_est[v_est > 0])) if np.any(v_est > 0) else float(np.median(v_res)), 1e-24)
    v_est = np.maximum(v_est, 0.15 * v_med)
    return np.sqrt(v_est)


def _solve_q_loop(
    F_win: np.ndarray,
    inv_v: np.ndarray,
    H: int,
    W: int,
    n_angles: int,
    n_iter_refine: int,
    frc_floor: float,
    smooth_radial_sigma: float,
    f_real_dt: Any,
    f_cplx_dt: Any,
    lock_t: bool,
    t_init: np.ndarray,
    q_prev_init: Optional[np.ndarray],
    q_2d_init: Optional[np.ndarray],
    auto_sig: bool,
    frames_for_sig: Optional[np.ndarray],
    keep_mask_for_sig: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run fixed-point Cross-FRC weight refinement; return `(q_2d, q_prev, t_low, inv_v, frc_grid, frc_scores, r_idx)`."""
    nf = F_win.shape[0]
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

    t_low = t_init.copy()
    t_prev = t_init.copy()
    if q_prev_init is not None:
        q_prev = q_prev_init.copy()
    else:
        q_prev = np.broadcast_to(t_init[:, None, None], (nf, n_r, n_angles)).copy()
    if q_2d_init is not None:
        q_2d = q_2d_init.copy()
    else:
        q_2d = np.broadcast_to(t_init[:, None, None].astype(f_real_dt), (nf, H, W // 2 + 1)).copy()

    frc_scores = np.zeros(nf, dtype=np.float64)
    frc_grid = np.zeros((nf, n_r, n_angles), dtype=np.float64)

    for _it in range(max(1, n_iter_refine)):
        F_tot = np.zeros((H, W // 2 + 1), dtype=f_cplx_dt)
        W_tot = np.zeros((H, W // 2 + 1), dtype=f_real_dt)
        for i in range(nf):
            wi = q_2d[i] * f_real_dt(inv_v[i])
            F_tot += wi * F_win[i]
            W_tot += wi
        W_tot = np.maximum(W_tot, f_real_dt(1e-30))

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
            wi = q_2d[i] * f_real_dt(inv_v[i])
            Fref = (F_tot - wi * Fi) / np.maximum(W_tot - wi, f_real_dt(1e-30))
            cross = Fi.real * Fref.real + Fi.imag * Fref.imag

            if not lock_t:
                t_ref_minus_i = (wtq_sum - w_t_prev[i] * t_prev[i]) / max(wt_sum - w_t_prev[i], 1e-30)
                num_lo = float(np.sum(cross[m_low], dtype=np.float64))
                den_lo = max(float(np.sum(Fref[m_low].real ** 2 + Fref[m_low].imag ** 2, dtype=np.float64)), 1e-30)
                t_low[i] = max((num_lo / den_lo) * t_ref_minus_i, 0.05)

            cr_f = cross.ravel()
            p1_f = (Fi.real * Fi.real + Fi.imag * Fi.imag).ravel()
            p2_f = (Fref.real * Fref.real + Fref.imag * Fref.imag).ravel()
            num_b = np.bincount(flat_bin, weights=cr_f, minlength=n_bins)
            da_b = np.bincount(flat_bin, weights=p1_f, minlength=n_bins)
            db_b = np.bincount(flat_bin, weights=p2_f, minlength=n_bins)
            cnt_b = np.maximum(np.bincount(flat_bin, minlength=n_bins), 1)
            cp_grid[i] = np.maximum(num_b / cnt_b, 0.0).reshape(n_r, n_angles)
            frc_grid[i] = (num_b / np.maximum(np.sqrt(da_b * db_b), 1e-30)).reshape(n_r, n_angles)

        if not lock_t:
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

        if auto_sig and _it == 0 and frames_for_sig is not None:
            sig_new = estimate_stack_noise_sigmas(frames_for_sig, t_rel=t_low, valid_mask=keep_mask_for_sig)
            inv_v = 1.0 / (sig_new * sig_new)

        for i in range(nf):
            pos_f = np.maximum(np.mean(frc_grid[i, 1:, :], axis=1), 0.0)
            frc_scores[i] = float(np.sum(pos_f * pos_f * k_c[1:]) / max(float(np.sum(k_c[1:])), 1.0))

        kr_f = kr.ravel()
        if n_angles == 1:
            for i in range(nf):
                q_2d[i] = np.interp(kr_f, k_c, q_tab[i, :, 0]).reshape(H, W // 2 + 1).astype(f_real_dt)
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
                q_2d[i] = ((1.0 - ta) * vals_a[a0, idx_y, idx_x] + ta * vals_a[a1, idx_y, idx_x]).astype(f_real_dt)

        q_2d[:, 0, 0] = t_low.astype(f_real_dt)

    return q_2d, q_prev, t_low, inv_v, frc_grid, frc_scores, r_idx


def cross_frc_proper_coadd_2d(
    frames_nhw: np.ndarray,
    sig_est: Optional[np.ndarray] = None,
    n_angles: Union[int, str] = "auto",
    n_iter_refine: int = 3,
    frc_floor: float = 0.03,
    smooth_radial_sigma: float = 1.4,
    preserve_pedestal: bool = True,
    return_weights: bool = False,
    bg_order: int = 0,
    reject_sigma: Optional[float] = None,
    reject_grad_scale: float = 0.5,
    valid_mask: Optional[np.ndarray] = None,
    mask_zero_borders: bool = True,
    phase_mode: str = "none",
    max_shift: float = 8.0,
    fixed_shifts: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    fixed_t_low: Optional[np.ndarray] = None,
    skip_bg_subtraction: bool = False,
    fft_dtype: str = "float64",
    return_qa: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run blind Leave-One-Out Cross-Power Proper Coaddition on a `(N, H, W)` stack.

    Parameters
    ----------
    frames_nhw : `(N, H, W)` float32/float64
        Pre-aligned exposures (`N >= 3`). May include `NaN`/non-finite or zero-padded
        dither borders (automatically masked and inpainted before FFTs).
    sig_est : optional `(N,)` float64
        Per-frame background noise standard deviations. Estimated automatically via
        `estimate_stack_noise_sigmas` when omitted.
    n_angles : int or `"auto"`
        Number of periodic angular sectors on `[0, pi)`. `"auto"` (default) tests
        directional OTF anisotropy with Fourier-bin sufficiency checks and uses `6`
        wedges only when significant anisotropy is detected, otherwise `1`.
    n_iter_refine : int
        Fixed-point iterations updating the leave-one-out reference weights (`3` default).
    frc_floor : float
        Minimum median leave-one-out `Cross-FRC` defining the high-SNR signal band (`0.03`).
    smooth_radial_sigma : float
        Gaussian radial smoothing kernel width in radial bin units (`1.4` default).
    preserve_pedestal : bool
        If `True`, restore the median sky model to the output.
    return_weights : bool
        If `True`, include `q_2d`, `t_low`, `sig`, `shifts_dx_dy`, and `odd_phase_rms_rad` in `info`.
    bg_order : int
        Per-frame sky background order (`0` scalar 25th-pct pedestal, `1` plane, `2` quadratic).
    reject_sigma : optional float
        Opt-in seeing-aware pre-FFT outlier rejection threshold in sigma units.
    reject_grad_scale : float
        Local `5x5` contrast protection scale for `reject_sigma` (`0.5` default).
    valid_mask : optional `(N, H, W)` bool
        Optional user-supplied valid-pixel mask.
    mask_zero_borders : bool
        If `True` (default), automatically mask border-connected exact-zero dither strips.
    phase_mode : str
        Complex cross-power phase correction mode:
          - `"none"` (default): real-part cross-power only (always computes odd-phase diagnostic).
          - `"shift"`: star-free sub-pixel Fourier shift alignment `(dx_i, dy_i)` anchored to median `0`.
          - `"complex"`: sub-pixel shift alignment plus FRC-tapered cubic odd-phase (coma/trefoil)
            conjugation for asymmetric PSFs.
    max_shift : float
        Maximum shift search radius in pixels for `phase_mode` in `("shift", "complex")` (`8.0`).
    fixed_shifts : optional `(dx, dy)` tuple
        Optional external per-frame shifts (used by tiled mode when `shift_scope="global"`).
    fixed_t_low : optional `(N,)` float64
        Optional external low-`k` throughput anchor (used by tiled streaming mode).
    skip_bg_subtraction : bool
        Internal flag used by tiled mode after global sky models have already been removed.
    fft_dtype : str
        `"float64"` (default) or `"float32"` (low-RAM tile mode; bin accumulators stay `float64`).
    """
    t0 = time.perf_counter()
    arr = np.asarray(frames_nhw, dtype=np.float64 if fft_dtype == "float64" else np.float32)
    if arr.ndim != 3 or arr.shape[0] < 3:
        raise ValueError(f"Expected (N>=3, H, W), got {arr.shape}")
    if fft_dtype not in ("float64", "float32"):
        raise ValueError(f"fft_dtype must be 'float64' or 'float32', got {fft_dtype}")
    if phase_mode not in ("none", "shift", "complex"):
        raise ValueError(f"phase_mode must be 'none', 'shift', or 'complex', got {phase_mode!r}")
    nf, H, W = arr.shape

    vmask = detect_valid_mask(arr, valid_mask=valid_mask, mask_zero_borders=mask_zero_borders)

    if skip_bg_subtraction:
        frames = np.asarray(arr, dtype=np.float32 if fft_dtype == "float32" else np.float64)
        ref_bg = np.zeros((H, W), dtype=np.float64)
    else:
        frames, ref_bg, _bg_coeffs = subtract_stack_backgrounds(
            arr,
            vmask,
            bg_order=bg_order,
            preserve_pedestal=preserve_pedestal,
        )

    auto_sig = sig_est is None
    if auto_sig:
        sig = estimate_stack_noise_sigmas(frames, t_rel=fixed_t_low, valid_mask=vmask)
    else:
        sig = np.maximum(np.asarray(sig_est, dtype=np.float64), 1e-12)
    inv_v = 1.0 / (sig * sig)

    use_fp32 = fft_dtype == "float32"
    f_real_dt = np.float32 if use_fp32 else np.float64
    f_cplx_dt = np.complex64 if use_fp32 else np.complex128
    win = np.outer(np.hanning(H), np.hanning(W)).astype(f_real_dt)

    # Coordinate sub-pixel shift estimation with noise estimation and outlier rejection:
    # Always align frames spatially via unit-modulus Fourier ramps BEFORE final noise
    # estimation and outlier clipping so sub-pixel shifts never inflate temporal-residual
    # variance or create star-dipole clipping artifacts.
    dx = np.zeros(nf, dtype=np.float64)
    dy = np.zeros(nf, dtype=np.float64)

    if phase_mode in ("shift", "complex"):
        if fixed_shifts is not None:
            dx = np.asarray(fixed_shifts[0], dtype=np.float64).copy()
            dy = np.asarray(fixed_shifts[1], dtype=np.float64).copy()
        else:
            f_for_shift, _, _ = reject_and_inpaint_stack(
                frames, vmask, sig=sig, t_rel=fixed_t_low, reject_sigma=None
            )
            F_sh_win = np.empty((nf, H, W // 2 + 1), dtype=f_cplx_dt)
            for i in range(nf):
                fi = f_for_shift[i].astype(f_real_dt, copy=False)
                F_sh_win[i] = rfft2((fi - f_real_dt(np.mean(fi))) * win, workers=-1)
            dx, dy = estimate_subpixel_shifts(F_sh_win, inv_v, H, W, frc_floor=frc_floor, max_shift=max_shift)
            del F_sh_win, f_for_shift

        # Only apply sub-pixel shifts when meaningful misregistration is detected
        # (max >= 0.15 px or median >= 0.08 px), avoiding extreme-value estimator jitter
        # on large already-registered stacks while catching single-frame or systematic drift.
        r_sh = np.hypot(dx, dy)
        if float(np.max(r_sh)) >= 0.15 or float(np.median(r_sh)) >= 0.08:
            frames_tmp, _, _ = reject_and_inpaint_stack(
                frames, vmask, sig=sig, t_rel=fixed_t_low, reject_sigma=None
            )
            frames = apply_fourier_shifts_spatial(frames_tmp, dx, dy, min_shift_px=0.06, pad_px=16)
            del frames_tmp
            if auto_sig:
                sig = estimate_stack_noise_sigmas(frames, t_rel=fixed_t_low, valid_mask=vmask)
                inv_v = 1.0 / (sig * sig)
        else:
            dx = np.zeros(nf, dtype=np.float64)
            dy = np.zeros(nf, dtype=np.float64)

    frames, keep_mask, prep_info = reject_and_inpaint_stack(
        frames,
        vmask,
        sig=sig,
        t_rel=fixed_t_low,
        reject_sigma=reject_sigma,
        reject_grad_scale=reject_grad_scale,
    )
    per_frame_rej = (
        [round(float(np.mean(vmask[i] & ~keep_mask[i])), 6) for i in range(nf)]
        if return_qa
        else None
    )

    if auto_sig and prep_info["rejected_frac"] > 0.0:
        sig = estimate_stack_noise_sigmas(frames, t_rel=fixed_t_low, valid_mask=keep_mask)
        inv_v = 1.0 / (sig * sig)

    fr_arr = frames.astype(f_real_dt, copy=False)
    F_raw = rfft2(fr_arr, axes=(-2, -1), workers=-1).astype(f_cplx_dt, copy=False)
    F_win = np.empty_like(F_raw)
    for i in range(nf):
        fr_i = fr_arr[i]
        F_win[i] = rfft2((fr_i - f_real_dt(np.mean(fr_i))) * win, workers=-1)
    del fr_arr

    if not auto_sig:
        frames_for_sig = None
        keep_mask_for_sig = None
        del frames, vmask, keep_mask
    else:
        frames_for_sig = frames
        keep_mask_for_sig = keep_mask

    # Resolve automatic vs. explicit directional wedge count
    aniso_diag: Optional[Dict[str, Any]] = None
    if isinstance(n_angles, str):
        if n_angles.lower() != "auto":
            raise ValueError(f"n_angles must be a positive int or 'auto', got {n_angles!r}")
        n_angles_resolved, aniso_diag = detect_anisotropy_n_angles(
            F_win, inv_v, H, W, frc_floor=frc_floor
        )
    else:
        n_angles_resolved = int(n_angles)
        if n_angles_resolved < 1:
            raise ValueError(f"n_angles must be >= 1, got {n_angles_resolved}")

    lock_t = fixed_t_low is not None
    if lock_t:
        t_init = np.maximum(np.asarray(fixed_t_low, dtype=np.float64), 0.05)
        t_init = t_init / max(float(np.median(t_init)), 1e-9)
    else:
        t_init = np.ones(nf, dtype=np.float64)

    q_2d, q_prev, t_low, inv_v, frc_grid, frc_scores, r_idx = _solve_q_loop(
        F_win=F_win,
        inv_v=inv_v,
        H=H,
        W=W,
        n_angles=n_angles_resolved,
        n_iter_refine=n_iter_refine,
        frc_floor=frc_floor,
        smooth_radial_sigma=smooth_radial_sigma,
        f_real_dt=f_real_dt,
        f_cplx_dt=f_cplx_dt,
        lock_t=lock_t,
        t_init=t_init,
        q_prev_init=None,
        q_2d_init=None,
        auto_sig=auto_sig,
        frames_for_sig=frames_for_sig,
        keep_mask_for_sig=keep_mask_for_sig,
    )
    sig = 1.0 / np.sqrt(np.maximum(inv_v, 1e-30))

    # Always-on zero-noise-biased cubic odd-phase (coma/trefoil) diagnostic;
    # in phase_mode="complex", also compute and apply the FRC-tapered odd-phase conjugate screen.
    med_frc_r = np.median(np.mean(frc_grid, axis=2), axis=0)
    odd_rms, cubic_coeffs, phase_screen = estimate_odd_phase_model(
        F_win,
        q_2d,
        inv_v,
        med_frc_r,
        r_idx,
        H,
        W,
        frc_floor=frc_floor,
        compute_screen=(phase_mode == "complex"),
    )

    if phase_mode == "complex" and phase_screen.size > 0:
        for i in range(nf):
            conj_i = np.exp(-1j * phase_screen[i].astype(np.float64)).astype(f_cplx_dt, copy=False)
            F_raw[i] *= conj_i
            F_win[i] *= conj_i
        # One fast post-conjugation refinement pass so de-comated frames receive their restored weights
        q_2d, q_prev, t_low, inv_v, frc_grid, frc_scores, r_idx = _solve_q_loop(
            F_win=F_win,
            inv_v=inv_v,
            H=H,
            W=W,
            n_angles=n_angles_resolved,
            n_iter_refine=1,
            frc_floor=frc_floor,
            smooth_radial_sigma=smooth_radial_sigma,
            f_real_dt=f_real_dt,
            f_cplx_dt=f_cplx_dt,
            lock_t=lock_t,
            t_init=t_low,
            q_prev_init=q_prev,
            q_2d_init=q_2d,
            auto_sig=False,
            frames_for_sig=None,
            keep_mask_for_sig=None,
        )

    # Exact Zackay & Ofek (2017b) white-noise proper coaddition
    num = np.zeros((H, W // 2 + 1), dtype=np.complex128)
    D_k = np.zeros((H, W // 2 + 1), dtype=np.float64)
    for i in range(nf):
        qi = q_2d[i].astype(np.float64)
        wi = qi * inv_v[i]
        num += wi * F_raw[i]
        D_k += wi * qi
    D_0 = float(D_k[0, 0])
    coadd = irfft2(num / np.sqrt(np.maximum(D_k * D_0, 1e-30)), s=(H, W), workers=-1) + ref_bg

    shift_mag = np.hypot(dx, dy)
    info: Dict[str, Any] = {
        "method": "cross_frc_proper_coadd",
        "n_frames": nf,
        "n_angles_requested": n_angles,
        "n_angles": n_angles_resolved,
        "n_iter_refine": n_iter_refine,
        "frc_floor": frc_floor,
        "bg_order": bg_order,
        "reject_sigma": reject_sigma,
        "phase_mode": phase_mode,
        "masked_frac": prep_info["masked_frac"],
        "rejected_frac": prep_info["rejected_frac"],
        "uncovered_px": prep_info["uncovered_px"],
        "shift_px_med_max": [
            round(float(np.median(shift_mag)), 4),
            round(float(np.max(shift_mag)), 4),
        ],
        "odd_phase_rms_rad_min_med_max": [
            round(float(np.min(odd_rms)), 4),
            round(float(np.median(odd_rms)), 4),
            round(float(np.max(odd_rms)), 4),
        ],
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
    if aniso_diag is not None:
        info["anisotropy_diag"] = aniso_diag
    if return_qa:
        k_max = min(H, W) // 2
        bin_step = max(3, min(H, W) // 64)
        bin_edges = np.arange(0, k_max + bin_step, bin_step, dtype=np.float64)
        k_cyc = (0.5 * (bin_edges[:-1] + bin_edges[1:])) / float(min(H, W))
        q_rad = np.mean(q_prev, axis=2) / np.maximum(t_low[:, None], 1e-6)
        qa_dict: Dict[str, Any] = {
            "t_low": [round(float(x), 4) for x in t_low],
            "sig": [round(float(x), 7) for x in sig],
            "frc_scores": [round(float(x), 4) for x in frc_scores],
            "dx_px": [round(float(x), 4) for x in dx],
            "dy_px": [round(float(x), 4) for x in dy],
            "odd_phase_rms_rad": [round(float(x), 5) for x in odd_rms],
            "rejected_frac_per_frame": per_frame_rej if per_frame_rej is not None else [0.0] * nf,
            "k_cyc_per_px": [round(float(x), 5) for x in k_cyc],
            "q_radial": [[round(float(v), 4) for v in row] for row in q_rad],
            "med_frc_radial": [round(float(x), 4) for x in med_frc_r],
        }
        if n_angles_resolved > 1:
            q_ang_std = np.std(q_prev / np.maximum(t_low[:, None, None], 1e-6), axis=2)
            qa_dict["q_angular_std_med"] = [round(float(x), 4) for x in np.median(q_ang_std, axis=0)]
        info["qa"] = qa_dict
    if return_weights:
        info["q_2d"] = q_2d.astype(np.float64)
        info["t_low"] = t_low
        info["sig"] = sig
        info["shifts_dx_dy"] = np.column_stack([dx, dy])
        info["odd_phase_rms_rad"] = odd_rms
        info["odd_cubic_coeffs"] = cubic_coeffs
    return coadd.astype(np.float32), info


def cross_frc_proper_coadd(
    cube: np.ndarray,
    n_angles: Union[int, str] = "auto",
    n_iter_refine: int = 3,
    frc_floor: float = 0.03,
    preserve_pedestal: bool = True,
    bg_order: int = 0,
    reject_sigma: Optional[float] = None,
    reject_grad_scale: float = 0.5,
    valid_mask: Optional[np.ndarray] = None,
    mask_zero_borders: bool = True,
    phase_mode: str = "none",
    shift_scope: str = "tile",
    max_shift: float = 8.0,
    tile_size: Union[int, str] = 0,
    overlap: int = 128,
    guard_px: int = 48,
    blend_mode: str = "cosine",
    return_qa: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run blind Leave-One-Out Cross-Power Proper Coaddition on `(N, H, W)` or `(N, C, H, W)` stacks."""
    arr = np.asarray(cube, dtype=np.float32)
    if arr.ndim not in (3, 4):
        raise ValueError(f"Expected (N, H, W) or (N, C, H, W), got {arr.shape}")

    H_in, W_in = arr.shape[-2], arr.shape[-1]
    if isinstance(tile_size, str):
        if tile_size.lower() != "auto":
            raise ValueError(f"tile_size must be an int or 'auto', got {tile_size!r}")
        resolved_tile = 0 if max(H_in, W_in) <= 1024 else 1024
    else:
        resolved_tile = int(tile_size)

    if resolved_tile > 0:
        from .tiling import cross_frc_proper_coadd_tiled

        return cross_frc_proper_coadd_tiled(
            arr,
            tile_size=resolved_tile,
            overlap=overlap,
            guard_px=guard_px,
            blend_mode=blend_mode,
            n_angles=n_angles,
            n_iter_refine=n_iter_refine,
            frc_floor=frc_floor,
            preserve_pedestal=preserve_pedestal,
            bg_order=bg_order,
            reject_sigma=reject_sigma,
            reject_grad_scale=reject_grad_scale,
            mask_zero_borders=mask_zero_borders,
            phase_mode=phase_mode,
            shift_scope=shift_scope,
            max_shift=max_shift,
            return_qa=return_qa,
        )

    if arr.ndim == 3:
        return cross_frc_proper_coadd_2d(
            arr,
            n_angles=n_angles,
            n_iter_refine=n_iter_refine,
            frc_floor=frc_floor,
            preserve_pedestal=preserve_pedestal,
            bg_order=bg_order,
            reject_sigma=reject_sigma,
            reject_grad_scale=reject_grad_scale,
            valid_mask=valid_mask,
            mask_zero_borders=mask_zero_borders,
            phase_mode=phase_mode,
            max_shift=max_shift,
            return_qa=return_qa,
        )

    n_ch = arr.shape[1]
    out_c = []
    ch_infos: Dict[str, Any] = {}
    t0 = time.perf_counter()
    for c in range(n_ch):
        vm_c = valid_mask[:, c] if (valid_mask is not None and valid_mask.ndim == 4) else valid_mask
        c_img, c_info = cross_frc_proper_coadd_2d(
            arr[:, c],
            n_angles=n_angles,
            n_iter_refine=n_iter_refine,
            frc_floor=frc_floor,
            preserve_pedestal=preserve_pedestal,
            bg_order=bg_order,
            reject_sigma=reject_sigma,
            reject_grad_scale=reject_grad_scale,
            valid_mask=vm_c,
            mask_zero_borders=mask_zero_borders,
            phase_mode=phase_mode,
            max_shift=max_shift,
            return_qa=return_qa,
        )
        out_c.append(c_img)
        ch_infos[f"ch{c}"] = c_info
    return np.stack(out_c, axis=0).astype(np.float32), {
        "method": "cross_frc_proper_coadd_rgb",
        "n_frames": int(arr.shape[0]),
        "n_channels": n_ch,
        "n_angles_requested": n_angles,
        "bg_order": bg_order,
        "reject_sigma": reject_sigma,
        "phase_mode": phase_mode,
        "channels": ch_infos,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
