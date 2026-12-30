"""Preprocessing utilities for blind Cross-Power Proper Coaddition.

Provides:
  - Automatic non-finite (`NaN`/`Inf`) and border-connected zero-padding mask detection.
  - Masked 2D polynomial sky-background estimation (`bg_order` in `{0, 1, 2}`).
  - Seeing-aware, gradient- and flux-conservation-protected pre-FFT outlier rejection
    and leave-one-out inpainting so cosmic rays, satellite trails, and dithered
    footprints do not inject Fourier ringing or clip sharp star cores.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import binary_propagation, maximum_filter, minimum_filter, uniform_filter


def detect_valid_mask(
    frames_nhw: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    mask_zero_borders: bool = True,
    min_zero_border_px: int = 8,
) -> np.ndarray:
    """Return boolean `(N, H, W)` valid-pixel mask rejecting non-finite and zero-padded borders.

    Border-connected exact-zero regions of at least `min_zero_border_px` pixels (and
    less than 95% of the frame area) are masked automatically when `mask_zero_borders`
    is `True`, avoiding false positives on interior zeros or uniform zero frames.
    """
    nf, H, W = frames_nhw.shape
    mask = np.isfinite(frames_nhw)
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        if vm.shape != (nf, H, W):
            raise ValueError(f"Expected valid_mask shape {(nf, H, W)}, got {vm.shape}")
        mask &= vm

    if not mask_zero_borders or H < 4 or W < 4:
        return mask

    n_total = H * W
    border_frame = np.zeros((H, W), dtype=bool)
    border_frame[0, :] = True
    border_frame[-1, :] = True
    border_frame[:, 0] = True
    border_frame[:, -1] = True

    for i in range(nf):
        img = frames_nhw[i]
        m_i = mask[i]
        # Fast path: skip if no valid border pixel equals exact 0.0
        if not (
            np.any((img[0, :] == 0.0) & m_i[0, :])
            or np.any((img[-1, :] == 0.0) & m_i[-1, :])
            or np.any((img[:, 0] == 0.0) & m_i[:, 0])
            or np.any((img[:, -1] == 0.0) & m_i[:, -1])
        ):
            continue
        exact_zero = m_i & (img == 0.0)
        seed = exact_zero & border_frame
        if not np.any(seed):
            continue
        connected = binary_propagation(seed, mask=exact_zero)
        n_conn = int(np.sum(connected))
        if min_zero_border_px <= n_conn < int(0.95 * n_total):
            mask[i] &= ~connected
    return mask


def _poly_design_matrix(u: np.ndarray, v: np.ndarray, bg_order: int) -> np.ndarray:
    """Build 2D polynomial basis columns for normalized coordinates `u, v in [-1, 1]`."""
    ones = np.ones_like(u, dtype=np.float64)
    if bg_order == 0:
        return ones[:, None]
    if bg_order == 1:
        return np.column_stack([ones, u, v])
    if bg_order == 2:
        return np.column_stack([ones, u, v, u * u, u * v, v * v])
    raise ValueError(f"Unsupported bg_order={bg_order}; expected 0, 1, or 2.")


def eval_background_poly(
    coeffs: np.ndarray,
    bg_order: int,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    full_h: int,
    full_w: int,
) -> np.ndarray:
    """Evaluate a 2D polynomial background model on slice `[y0:y1, x0:x1]` of `(full_h, full_w)`."""
    h = y1 - y0
    w = x1 - x0
    c = np.asarray(coeffs, dtype=np.float64)
    if bg_order == 0:
        return np.full((h, w), float(c[0]), dtype=np.float64)
    u = (2.0 * np.arange(x0, x1, dtype=np.float64) / max(full_w - 1, 1)) - 1.0
    v = (2.0 * np.arange(y0, y1, dtype=np.float64) / max(full_h - 1, 1)) - 1.0
    if bg_order == 1:
        return c[0] + c[1] * u[None, :] + c[2] * v[:, None]
    if bg_order == 2:
        u2 = u * u
        v2 = v * v
        return (
            c[0]
            + c[1] * u[None, :]
            + c[2] * v[:, None]
            + c[3] * u2[None, :]
            + c[4] * (v[:, None] * u[None, :])
            + c[5] * v2[:, None]
        )
    raise ValueError(f"Unsupported bg_order={bg_order}; expected 0, 1, or 2.")


def fit_background_poly_samples(
    u: np.ndarray,
    v: np.ndarray,
    vals: np.ndarray,
    bg_order: int,
    n_clip_iter: int = 3,
) -> np.ndarray:
    """Robustly fit a masked 2D sky polynomial (`bg_order` 0, 1, or 2) from scattered samples."""
    if bg_order == 0:
        if vals.size == 0:
            return np.array([0.0], dtype=np.float64)
        return np.array([float(np.percentile(vals, 25))], dtype=np.float64)

    n_terms = 3 if bg_order == 1 else 6
    if vals.size < max(n_terms * 4, 24):
        c = np.zeros(n_terms, dtype=np.float64)
        if vals.size > 0:
            c[0] = float(np.percentile(vals, 25))
        return c

    A_all = _poly_design_matrix(u, v, bg_order)
    y_all = np.asarray(vals, dtype=np.float64)
    # Initialize around lower-sky pixels (<= 65th percentile) to avoid stars/nebula cores
    keep = y_all <= float(np.percentile(y_all, 65))
    if int(np.sum(keep)) < n_terms * 2:
        keep = np.ones_like(y_all, dtype=bool)

    coeffs = np.zeros(n_terms, dtype=np.float64)
    for _ in range(max(1, n_clip_iter)):
        coeffs, _, _, _ = np.linalg.lstsq(A_all[keep], y_all[keep], rcond=None)
        res = y_all - A_all @ coeffs
        res_k = res[keep]
        med = float(np.median(res_k))
        sig = max(1.4826 * float(np.median(np.abs(res_k - med))), 1e-12)
        # Asymmetric clipping suppresses bright stars/nebulae while keeping symmetric sky noise
        new_keep = (res >= med - 3.0 * sig) & (res <= med + 2.0 * sig)
        if int(np.sum(new_keep)) < n_terms * 3:
            break
        keep = new_keep

    coeffs, _, _, _ = np.linalg.lstsq(A_all[keep], y_all[keep], rcond=None)
    return coeffs


def fit_stack_backgrounds(
    frames_nhw: np.ndarray,
    valid_mask: np.ndarray,
    bg_order: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit per-frame sky background models `(coeffs_n, ref_coeffs)` for `(N, H, W)` stack."""
    nf, H, W = frames_nhw.shape
    if bg_order not in (0, 1, 2):
        raise ValueError(f"bg_order must be 0, 1, or 2; got {bg_order}")

    n_terms = 1 if bg_order == 0 else (3 if bg_order == 1 else 6)
    coeffs = np.zeros((nf, n_terms), dtype=np.float64)

    if bg_order == 0:
        for i in range(nf):
            sub_v = frames_nhw[i, ::2, ::2]
            sub_m = valid_mask[i, ::2, ::2]
            if int(np.sum(sub_m)) >= 32:
                coeffs[i, 0] = float(np.percentile(sub_v[sub_m], 25))
            elif np.any(valid_mask[i]):
                coeffs[i, 0] = float(np.percentile(frames_nhw[i][valid_mask[i]], 25))
            else:
                coeffs[i, 0] = 0.0
        return coeffs, np.median(coeffs, axis=0)

    # Strided sampling capped around ~16k points per frame for fast 2D polynomial fits
    stride = max(1, int(np.ceil(np.sqrt((H * W) / 16384.0))))
    ys = np.arange(0, H, stride)
    xs = np.arange(0, W, stride)
    u_1d = (2.0 * xs.astype(np.float64) / max(W - 1, 1)) - 1.0
    v_1d = (2.0 * ys.astype(np.float64) / max(H - 1, 1)) - 1.0
    uu, vv = np.meshgrid(u_1d, v_1d)

    for i in range(nf):
        m_sub = valid_mask[i, ::stride, ::stride]
        v_sub = frames_nhw[i, ::stride, ::stride]
        if int(np.sum(m_sub)) < n_terms * 4:
            # Fallback to full-resolution valid pixels on heavily masked frames
            yy_all, xx_all = np.nonzero(valid_mask[i])
            if yy_all.size > 16384:
                sel = np.linspace(0, yy_all.size - 1, 16384, dtype=np.int64)
                yy_all, xx_all = yy_all[sel], xx_all[sel]
            u_s = (2.0 * xx_all.astype(np.float64) / max(W - 1, 1)) - 1.0
            v_s = (2.0 * yy_all.astype(np.float64) / max(H - 1, 1)) - 1.0
            vals_s = frames_nhw[i, yy_all, xx_all].astype(np.float64)
        else:
            u_s = uu[m_sub]
            v_s = vv[m_sub]
            vals_s = v_sub[m_sub].astype(np.float64)
        coeffs[i] = fit_background_poly_samples(u_s, v_s, vals_s, bg_order=bg_order)

    return coeffs, np.median(coeffs, axis=0)


def subtract_stack_backgrounds(
    frames_nhw: np.ndarray,
    valid_mask: np.ndarray,
    bg_order: int = 0,
    preserve_pedestal: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subtract per-frame sky models (`bg_order` 0, 1, 2) and return `(cleaned, ref_bg_2d, coeffs)`."""
    nf, H, W = frames_nhw.shape
    coeffs, ref_coeffs = fit_stack_backgrounds(frames_nhw, valid_mask, bg_order=bg_order)
    out = np.empty((nf, H, W), dtype=np.float64)
    if bg_order == 0:
        for i in range(nf):
            out[i] = frames_nhw[i] - coeffs[i, 0]
        ref_bg = np.full((H, W), float(ref_coeffs[0]) if preserve_pedestal else 0.0, dtype=np.float64)
    else:
        for i in range(nf):
            bg_i = eval_background_poly(coeffs[i], bg_order, 0, H, 0, W, H, W)
            out[i] = frames_nhw[i] - bg_i
        if preserve_pedestal:
            ref_bg = eval_background_poly(ref_coeffs, bg_order, 0, H, 0, W, H, W)
        else:
            ref_bg = np.zeros((H, W), dtype=np.float64)
    return out, ref_bg, coeffs


def _masked_median(stack: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute per-pixel median over valid entries of `(N, H, W)` without NaN warnings."""
    if np.all(mask):
        return np.median(stack, axis=0)
    tmp = np.where(mask, stack, np.nan)
    n_val = np.sum(mask, axis=0)
    med = np.zeros(stack.shape[1:], dtype=np.float64)
    has_any = n_val > 0
    if np.any(has_any):
        med[has_any] = np.nanmedian(tmp[:, has_any], axis=0)
    return med


def _rough_throughputs(
    frames: np.ndarray,
    valid_mask: np.ndarray,
    sig: np.ndarray,
) -> np.ndarray:
    """Estimate rough outlier-resistant per-frame throughputs `t_init` for rejection scaling."""
    nf = frames.shape[0]
    ref0 = _masked_median(frames, valid_mask)
    sig_med = max(float(np.median(sig)), 1e-12)
    hi = ref0 > 4.0 * sig_med
    t_init = np.ones(nf, dtype=np.float64)
    if int(np.sum(hi)) >= 64:
        for i in range(nf):
            m_i = hi & valid_mask[i]
            if int(np.sum(m_i)) >= 32:
                ratios = frames[i][m_i] / np.maximum(ref0[m_i], 1e-12)
                ratios = ratios[np.isfinite(ratios) & (ratios > 0.05) & (ratios < 20.0)]
                if ratios.size >= 16:
                    t_init[i] = float(np.clip(np.median(ratios), 0.1, 10.0))
    med_t = float(np.median(t_init))
    if med_t > 1e-9:
        t_init /= med_t
    return t_init


def reject_and_inpaint_stack(
    frames_sub: np.ndarray,
    valid_mask: np.ndarray,
    sig: np.ndarray,
    t_rel: Optional[np.ndarray] = None,
    reject_sigma: Optional[float] = None,
    reject_grad_scale: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Inpaint masked/dither-border pixels and optionally reject cosmic rays / trails.

    Uses throughput-scaled leave-one-out medians (exact for `N <= 8`, robust full median
    for `N > 8`) with two seeing-aware safeguards when `reject_sigma` is enabled:
      1. Local `5x5` spatial-contrast tolerance (`reject_grad_scale * c_i * contrast_5x5`).
      2. On real bright structure (`contrast_5x5 > 3 * sigma_med`), a `7x7` flux-conservation
         ratio test distinguishes genuine sharp-seeing star cores (positive center with
         negative halo wings -> low net box-flux ratio) from one-sided cosmic rays or
         satellite trails (net positive box-flux excess).
    """
    nf, H, W = frames_sub.shape
    has_invalid = not bool(np.all(valid_mask))
    do_reject = reject_sigma is not None and reject_sigma > 0.0

    if not has_invalid and not do_reject:
        return frames_sub, valid_mask, {
            "masked_frac": 0.0,
            "rejected_frac": 0.0,
            "uncovered_px": 0,
        }

    # Replace any non-finite input values safely before arithmetic
    clean = np.where(valid_mask, frames_sub, 0.0).astype(np.float64, copy=True)

    if t_rel is None:
        t = _rough_throughputs(clean, valid_mask, sig)
    else:
        t = np.maximum(np.asarray(t_rel, dtype=np.float64), 0.05)

    norm = clean / t[:, None, None]
    n_valid = np.sum(valid_mask, axis=0)
    uncovered_px = int(np.sum(n_valid == 0))

    # Full masked median (used for gradient contrast and fast reference when N > 8)
    ref_full = _masked_median(norm, valid_mask)
    sig_med = max(float(np.median(sig / t)), 1e-12)

    if do_reject and reject_grad_scale > 0.0:
        contrast_5x5 = maximum_filter(ref_full, size=5) - minimum_filter(ref_full, size=5)
        local_max_5x5 = maximum_filter(ref_full, size=5)
        on_structure = contrast_5x5 > (3.0 * sig_med)
    else:
        contrast_5x5 = None
        local_max_5x5 = None
        on_structure = None

    keep_mask = valid_mask.copy()
    n_rejected = 0

    for i in range(nf):
        if nf <= 8:
            # Exact leave-one-out masked median prevents self-pull at small N (N = 3..8)
            others_idx = [j for j in range(nf) if j != i]
            ref_i = _masked_median(norm[others_idx], valid_mask[others_idx])
            n_other_i = n_valid - valid_mask[i].astype(np.int32)
        else:
            ref_i = ref_full
            n_other_i = n_valid - valid_mask[i].astype(np.int32)

        pred_i = t[i] * ref_i

        if do_reject:
            res_i = np.where(valid_mask[i] & (n_other_i >= 2), clean[i] - pred_i, 0.0)
            abs_res = np.abs(res_i)
            if reject_grad_scale > 0.0:
                thresh_i = reject_sigma * sig[i] + reject_grad_scale * t[i] * contrast_5x5
            else:
                thresh_i = reject_sigma * sig[i]
            cand = valid_mask[i] & (n_other_i >= 2) & (abs_res > thresh_i)

            if reject_grad_scale > 0.0 and np.any(cand & on_structure):
                # Flux-conservation check on bright star peaks:
                # Seeing sharpening produces a zero-mean Mexican hat (positive core + negative
                # halo ring) centered on the star peak in `ref_full`, so |sum_7x7(res)| /
                # sum_7x7(|res|) is low AND the net 7x7 flux excess is modest. A satellite trail
                # or off-peak cosmic ray injects large one-sided net flux and is still rejected.
                box_signed = uniform_filter(res_i, size=7, mode="nearest") * 49.0
                box_abs = uniform_filter(abs_res, size=7, mode="nearest") * 49.0
                net_ratio = np.abs(box_signed) / np.maximum(box_abs, 1e-12)
                near_peak = ref_full >= (0.25 * local_max_5x5)
                modest_net = np.abs(box_signed) < (reject_sigma * 7.0 * sig[i] + 0.35 * t[i] * np.maximum(box_abs, 0.0))
                seeing_core = on_structure & near_peak & (net_ratio < 0.55) & modest_net
                cand &= ~seeing_core

            if np.any(cand):
                keep_mask[i] &= ~cand
                n_rejected += int(np.sum(cand))

        # Inpaint masked + rejected pixels in frame i using scaled leave-one-out median
        fill_i = (~keep_mask[i]) & (n_other_i >= 1)
        if np.any(fill_i):
            clean[i, fill_i] = pred_i[fill_i]
        # Pixels uncovered in all other frames stay 0.0 (sky-subtracted)
        uncov_i = (~keep_mask[i]) & (n_other_i == 0)
        if np.any(uncov_i):
            clean[i, uncov_i] = 0.0

    total_px = float(nf * H * W)
    masked_px = int(np.sum(~valid_mask))
    return clean, keep_mask, {
        "masked_frac": round(masked_px / max(total_px, 1.0), 6),
        "rejected_frac": round(n_rejected / max(total_px, 1.0), 6),
        "uncovered_px": uncovered_px,
    }
