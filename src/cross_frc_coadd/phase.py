"""Complex cross-power phase alignment, odd-phase coma diagnostics, and automatic anisotropy detection.

Provides:
  - `estimate_subpixel_shifts`: Star-free leave-one-out complex cross-spectrum sub-pixel
    shift estimator (`< 0.01 px` accuracy) via coarse FRC-weighted phase correlation +
    unwrapped weighted linear phase-ramp refinement, anchored to `median(dx) = median(dy) = 0`.
  - `apply_fourier_shifts`: Unit-modulus Fourier phase-ramp shift preserving exact noise
    whiteness (`|exp(+2j*pi*(fx*dx + fy*dy))| == 1`).
  - `estimate_odd_phase_model`: Zero-noise-biased 6-parameter Zernike-orthogonalized odd
    Fourier phase fit (linear shift + primary coma + trefoil) returning per-frame cubic
    coma/trefoil RMS phase diagnostics (`odd_phase_rms_rad`) and an optional FRC-tapered
    conjugate phase screen (`phase_mode="complex"`).
  - `detect_anisotropy_n_angles`: Analytical Cross-FRC directional anisotropy gate that
    selects `n_angles=6` only when angular OTF variation is both statistically significant
    and practically sizable with sufficient high-`k` wedge Fourier bin support.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from scipy.fft import irfft2, rfft2


def estimate_subpixel_shifts(
    F_win: np.ndarray,
    inv_v: np.ndarray,
    H: int,
    W: int,
    frc_floor: float = 0.03,
    max_shift: float = 8.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate per-frame sub-pixel shifts `(dx, dy)` in pixels from leave-one-out complex cross-power.

    Convention: if frame `i` is shifted by `(+dx[i], +dy[i])` relative to the median frame
    (`I_i(x, y) = S(x - dx, y - dy)`), multiplying `F_i` by `exp(+2j*pi*(fx*dx[i] + fy*dy[i]))`
    aligns frame `i` back onto the median astrometric grid (`median(dx) = median(dy) = 0`).
    """
    nf = F_win.shape[0]
    fy = np.fft.fftfreq(H)  # cyc/px
    fx = np.fft.rfftfreq(W)  # cyc/px
    kr = np.hypot((fy * H)[:, None], (fx * W)[None, :])
    k_max = min(H, W) // 2
    bin_step = max(3, min(H, W) // 64)
    n_r = max(2, int(np.ceil(k_max / bin_step)))
    r_idx = np.clip((kr / bin_step).astype(np.int32), 0, n_r - 1)
    r_flat = r_idx.ravel()

    # Build initial inverse-variance leave-one-out total spectrum
    w0 = np.maximum(inv_v.astype(np.float64), 1e-30)
    F_tot = np.zeros((H, W // 2 + 1), dtype=np.complex128)
    for i in range(nf):
        F_tot += w0[i] * F_win[i]
    W_tot = float(np.sum(w0))

    # Measure radial median |Cross-FRC| (magnitude-based so shifts do not cancel Re(C)!)
    frc_abs_r = np.zeros((nf, n_r), dtype=np.float64)
    for i in range(nf):
        Fi = F_win[i].astype(np.complex128, copy=False)
        Fref = (F_tot - w0[i] * Fi) / max(W_tot - w0[i], 1e-30)
        C = Fi * np.conj(Fref)
        # Use magnitude of cross-power in radial bins only for band selection; note |mean(C)|
        # still averages down on pure noise, while coherent shifted signal stays high when
        # evaluated after coarse alignment. Here use p1*p2 floor for clean weighting.
        re_b = np.bincount(r_flat, weights=C.real.ravel(), minlength=n_r)
        im_b = np.bincount(r_flat, weights=C.imag.ravel(), minlength=n_r)
        p1_b = np.bincount(r_flat, weights=(Fi.real**2 + Fi.imag**2).ravel(), minlength=n_r)
        p2_b = np.bincount(r_flat, weights=(Fref.real**2 + Fref.imag**2).ravel(), minlength=n_r)
        frc_abs_r[i] = np.hypot(re_b, im_b) / np.maximum(np.sqrt(p1_b * p2_b), 1e-30)

    med_frc_r = np.median(frc_abs_r, axis=0)
    frc_2d = med_frc_r[r_idx]
    # Coherence weight for coarse matched-filter correlation (suppresses DC and high-k noise)
    coh_w = np.clip(frc_2d - max(frc_floor, 0.04), 0.0, 1.0)
    coh_w[kr < 1.5] = 0.0
    if float(np.max(coh_w)) < 1e-6:
        # Fallback to low-k band when image has very low SNR
        coh_w = ((kr >= 1.5) & (kr <= max(12.0, min(H, W) / 10.0))).astype(np.float64)

    dx = np.zeros(nf, dtype=np.float64)
    dy = np.zeros(nf, dtype=np.float64)
    max_int = max(1, int(np.ceil(max_shift)))
    fx2 = fx[None, :]
    fy2 = fy[:, None]

    # Signal-band mask for unwrapped sub-pixel linear phase-ramp fit (restrict to < 0.38 cyc/px)
    f_rad = np.hypot(fy2, fx2)
    sig_mask = (kr >= 2.0) & (f_rad <= 0.38) & (frc_2d >= max(0.08, 2.0 * frc_floor))
    if int(np.sum(sig_mask)) < 32:
        sig_mask = (kr >= 2.0) & (kr <= max(16.0, min(H, W) / 8.0))

    fx_m = np.broadcast_to(fx2, (H, W // 2 + 1))[sig_mask]
    fy_m = np.broadcast_to(fy2, (H, W // 2 + 1))[sig_mask]
    frc_m = np.maximum(frc_2d[sig_mask], 0.05)

    # Iterate twice so the leave-one-out reference and signal band sharpen once coarse shifts are removed
    for _pass in range(2):
        if _pass == 1:
            F_tot = np.zeros((H, W // 2 + 1), dtype=np.complex128)
            for i in range(nf):
                ramp = np.exp(2j * np.pi * (fx2 * dx[i] + fy2 * dy[i]))
                F_tot += w0[i] * (F_win[i] * ramp)
            # Recompute radial Cross-FRC on coarsely aligned spectra so high-k signal modes enter sig_mask
            for i in range(nf):
                Fi_s = F_win[i].astype(np.complex128, copy=False) * np.exp(2j * np.pi * (fx2 * dx[i] + fy2 * dy[i]))
                Fref_s = (F_tot - w0[i] * Fi_s) / max(W_tot - w0[i], 1e-30)
                C_s = Fi_s * np.conj(Fref_s)
                re_b = np.bincount(r_flat, weights=C_s.real.ravel(), minlength=n_r)
                p1_b = np.bincount(r_flat, weights=(Fi_s.real**2 + Fi_s.imag**2).ravel(), minlength=n_r)
                p2_b = np.bincount(r_flat, weights=(Fref_s.real**2 + Fref_s.imag**2).ravel(), minlength=n_r)
                frc_abs_r[i] = np.maximum(re_b, 0.0) / np.maximum(np.sqrt(p1_b * p2_b), 1e-30)
            frc_2d = np.median(frc_abs_r, axis=0)[r_idx]
            sig_mask = (kr >= 2.0) & (f_rad <= 0.38) & (frc_2d >= max(0.08, 2.0 * frc_floor))
            if int(np.sum(sig_mask)) < 32:
                sig_mask = (kr >= 2.0) & (kr <= max(16.0, min(H, W) / 8.0))
            fx_m = np.broadcast_to(fx2, (H, W // 2 + 1))[sig_mask]
            fy_m = np.broadcast_to(fy2, (H, W // 2 + 1))[sig_mask]
            frc_m = np.maximum(frc_2d[sig_mask], 0.05)

        dx_new = np.zeros(nf, dtype=np.float64)
        dy_new = np.zeros(nf, dtype=np.float64)

        for i in range(nf):
            Fi = F_win[i].astype(np.complex128, copy=False)
            if _pass == 1:
                ramp_i = np.exp(2j * np.pi * (fx2 * dx[i] + fy2 * dy[i]))
                Fref = (F_tot - w0[i] * (Fi * ramp_i)) / max(W_tot - w0[i], 1e-30)
            else:
                Fref = (F_tot - w0[i] * Fi) / max(W_tot - w0[i], 1e-30)

            C = Fi * np.conj(Fref)

            # 1. Coarse integer shift from coherence-weighted inverse FFT inside [-max_int, +max_int]
            # Normalize lightly by radial reference power so bright low-k DC does not dominate peak width
            cc = irfft2(C * coh_w, s=(H, W), workers=-1)
            # Extract compact search box around (0, 0) using wrapped indices
            ys_idx = np.arange(-max_int, max_int + 1) % H
            xs_idx = np.arange(-max_int, max_int + 1) % W
            box = cc[np.ix_(ys_idx, xs_idx)]
            pk_flat = int(np.argmax(box))
            py, px = divmod(pk_flat, box.shape[1])
            dy_est = float(py - max_int)
            dx_est = float(px - max_int)

            # Quick parabolic refinement on the 3x3 peak neighborhood to bring residual well under 0.15 px
            if 0 < py < box.shape[0] - 1:
                denom_y = box[py - 1, px] - 2.0 * box[py, px] + box[py + 1, px]
                if abs(denom_y) > 1e-24:
                    dy_est += float(np.clip(0.5 * (box[py - 1, px] - box[py + 1, px]) / denom_y, -0.5, 0.5))
            if 0 < px < box.shape[1] - 1:
                denom_x = box[py, px - 1] - 2.0 * box[py, px] + box[py, px + 1]
                if abs(denom_x) > 1e-24:
                    dx_est += float(np.clip(0.5 * (box[py, px - 1] - box[py, px + 1]) / denom_x, -0.5, 0.5))

            # 2. Exact unwrapped weighted linear phase-ramp refinement (2 iterations -> < 0.002 px)
            C_m = C[sig_mask]
            for _sub in range(2):
                C_res = C_m * np.exp(2j * np.pi * (fx_m * dx_est + fy_m * dy_est))
                # Positive real part weights coherent modes cleanly while suppressing noisy sign flips
                w_m = np.maximum(C_res.real, 0.0) * (frc_m**2)
                w_sum = float(np.sum(w_m))
                if w_sum <= 1e-30:
                    break
                # Residual phase angle = -2*pi*(fx * ddx + fy * ddy)
                ang_res = np.arctan2(C_res.imag, C_res.real)
                ax = -2.0 * np.pi * fx_m
                ay = -2.0 * np.pi * fy_m
                h00 = float(np.sum(w_m * ax * ax))
                h01 = float(np.sum(w_m * ax * ay))
                h11 = float(np.sum(w_m * ay * ay))
                g0 = float(np.sum(w_m * ax * ang_res))
                g1 = float(np.sum(w_m * ay * ang_res))
                det = h00 * h11 - h01 * h01
                if det <= 1e-30:
                    break
                ddx = (h11 * g0 - h01 * g1) / det
                ddy = (-h01 * g0 + h00 * g1) / det
                dx_est += float(np.clip(ddx, -0.5, 0.5))
                dy_est += float(np.clip(ddy, -0.5, 0.5))

            dx_new[i] = float(np.clip(dx_est, -max_shift, max_shift))
            dy_new[i] = float(np.clip(dy_est, -max_shift, max_shift))

        # Anchor to median frame so astrometric origin never drifts across iterations or tiles
        dx = dx_new - float(np.median(dx_new))
        dy = dy_new - float(np.median(dy_new))

    return dx, dy


def apply_fourier_shifts_spatial(
    frames: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    min_shift_px: float = 0.0,
    pad_px: int = 16,
) -> np.ndarray:
    """Shift `(N, H, W)` sky-subtracted frames by `(-dx, -dy)` via reflect-padded Fourier ramps.

    Reflect padding prevents circular-FFT Gibbs ringing on non-periodic galaxy/nebula crops
    while preserving unit-modulus white noise (`|exp(+2j*pi*(fx*dx + fy*dy))| == 1`).
    """
    nf, H, W = frames.shape
    mags = np.hypot(dx, dy)
    if float(np.max(mags)) < max(min_shift_px, 1e-5):
        return frames
    p = min(max(int(pad_px), 0), min(H, W) // 4)
    hp = H + 2 * p
    wp = W + 2 * p
    fy = np.fft.fftfreq(hp)[:, None]
    fx = np.fft.rfftfreq(wp)[None, :]
    out = np.empty_like(frames)
    for i in range(nf):
        if mags[i] < max(min_shift_px, 1e-5):
            out[i] = frames[i]
            continue
        fr_p = np.pad(frames[i], ((p, p), (p, p)), mode="reflect") if p > 0 else frames[i]
        ramp = np.exp(2j * np.pi * (fx * dx[i] + fy * dy[i]))
        sh_p = irfft2(rfft2(fr_p, workers=-1) * ramp, s=(hp, wp), workers=-1)
        out[i] = sh_p[p : p + H, p : p + W] if p > 0 else sh_p
    return out


def apply_fourier_shifts_spec(
    F_spec: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    H: int,
    W: int,
) -> np.ndarray:
    """Apply unit-modulus Fourier shift ramps `exp(+2j*pi*(fx*dx + fy*dy))` to `(N, H, W//2+1)` spectra."""
    nf = F_spec.shape[0]
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.rfftfreq(W)[None, :]
    dt = F_spec.dtype
    out = np.empty_like(F_spec)
    for i in range(nf):
        if abs(dx[i]) < 1e-5 and abs(dy[i]) < 1e-5:
            out[i] = F_spec[i]
        else:
            ramp = np.exp(2j * np.pi * (fx * dx[i] + fy * dy[i])).astype(dt, copy=False)
            out[i] = F_spec[i] * ramp
    return out


def estimate_odd_phase_model(
    F_win: np.ndarray,
    q_2d: np.ndarray,
    inv_v: np.ndarray,
    med_frc_r: np.ndarray,
    r_idx: np.ndarray,
    H: int,
    W: int,
    frc_floor: float = 0.03,
    compute_screen: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit Zernike-orthogonalized odd Fourier phase (shift + primary coma + trefoil) per frame.

    Returns
    -------
    odd_phase_rms_rad : `(N,)` float64
        Zero-noise-biased RMS cubic odd phase (primary coma + trefoil, radians) across the
        high-SNR signal band for each frame. Near `0.0` for symmetric PSFs even at low SNR.
    cubic_coeffs : `(N, 4)` float64
        Median-anchored Zernike cubic coefficients `[coma_x, coma_y, trefoil_x, trefoil_y]`.
    phase_screen : `(N, H, W//2+1)` float32 or empty array
        When `compute_screen=True`, returns the FRC-tapered cubic odd-phase screen `tau(k)*phi_cubic(k)`
        (radians, clamped to `[-1.5, 1.5]`) so multiplying `F_i` by `exp(-1j * phase_screen[i])`
        conjugates asymmetric coma/trefoil phase without touching noisy high-`k` frequencies.
    """
    nf = F_win.shape[0]
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.rfftfreq(W)[None, :]
    f_rad = np.hypot(fy, fx)
    kr = np.hypot((fy * H), (fx * W))
    frc_2d = med_frc_r[r_idx]

    # Define signal disk strictly where Cross-FRC is reliable (>= 0.12)
    frc_thr = max(0.12, 3.0 * frc_floor)
    sig_mask = (kr >= 2.0) & (f_rad <= 0.40) & (frc_2d >= frc_thr)
    n_sig = int(np.sum(sig_mask))
    if n_sig < 48:
        empty_s = np.zeros((nf, H, W // 2 + 1), dtype=np.float32) if compute_screen else np.empty((0,), dtype=np.float32)
        return np.zeros(nf, dtype=np.float64), np.zeros((nf, 4), dtype=np.float64), empty_s

    f_cut = max(float(np.percentile(f_rad[sig_mask], 98)), 0.08)
    u = np.broadcast_to(fx / f_cut, (H, W // 2 + 1))
    v = np.broadcast_to(fy / f_cut, (H, W // 2 + 1))
    rho2 = u * u + v * v

    # Extract basis columns on the signal mask (6-parameter odd Zernike basis)
    um = u[sig_mask]
    vm = v[sig_mask]
    r2m = rho2[sig_mask]
    B = np.column_stack(
        [
            um,
            vm,
            (3.0 * r2m - 2.0) * um,
            (3.0 * r2m - 2.0) * vm,
            um * um * um - 3.0 * um * vm * vm,
            3.0 * um * um * vm - vm * vm * vm,
        ]
    )

    # Weighted leave-one-out reference spectrum
    F_tot = np.zeros((H, W // 2 + 1), dtype=np.complex128)
    W_tot = np.zeros((H, W // 2 + 1), dtype=np.float64)
    for i in range(nf):
        wi = q_2d[i].astype(np.float64) * inv_v[i]
        F_tot += wi * F_win[i]
        W_tot += wi
    W_tot = np.maximum(W_tot, 1e-30)

    frc_m = frc_2d[sig_mask]
    coeffs_all = np.zeros((nf, 6), dtype=np.float64)
    w_ref_avg = np.zeros(n_sig, dtype=np.float64)

    # Small ridge on cubic terms prevents overfitting when SNR is low
    reg_diag = np.array([1e-4, 1e-4, 2e-2, 2e-2, 3e-2, 3e-2], dtype=np.float64)

    for i in range(nf):
        Fi = F_win[i].astype(np.complex128, copy=False)
        wi = q_2d[i].astype(np.float64) * inv_v[i]
        Fref = (F_tot - wi * Fi) / np.maximum(W_tot - wi, 1e-30)
        C_m = Fi[sig_mask] * np.conj(Fref[sig_mask])
        w_m = np.maximum(C_m.real, 0.0) * ((frc_m - frc_thr * 0.5) ** 2)
        w_sum = float(np.sum(w_m))
        if w_sum <= 1e-30:
            continue
        w_norm = w_m / w_sum
        w_ref_avg += w_norm
        ang = np.arctan2(C_m.imag, C_m.real)
        Bw = B * w_norm[:, None]
        HtH = B.T @ Bw + np.diag(reg_diag)
        Hty = Bw.T @ ang
        try:
            coeffs_all[i] = np.linalg.solve(HtH, Hty)
        except np.linalg.LinAlgError:
            coeffs_all[i] = 0.0

    # Anchor odd phase to median frame so ensemble median PSF phase stays invariant
    coeffs_all -= np.median(coeffs_all, axis=0, keepdims=True)
    cubic_coeffs = coeffs_all[:, 2:6].copy()

    w_ref_avg /= max(float(np.sum(w_ref_avg)), 1e-30)
    odd_rms = np.zeros(nf, dtype=np.float64)
    B_cub = B[:, 2:6]
    for i in range(nf):
        phi_cub_m = B_cub @ cubic_coeffs[i]
        odd_rms[i] = float(np.sqrt(np.sum(w_ref_avg * (phi_cub_m**2))))

    if not compute_screen:
        return odd_rms, cubic_coeffs, np.empty((0,), dtype=np.float32)

    # Smooth coherence taper drops to 0.0 outside the high-Cross-FRC signal band
    taper = np.clip((frc_2d - 0.10) / 0.20, 0.0, 1.0) * (f_rad <= 0.42)
    taper[kr < 2.0] = 0.0
    # Smooth radial roll-off beyond f_cut so cubic polynomial never blows up at large rho
    taper *= np.exp(-0.5 * np.maximum(np.sqrt(rho2) - 1.0, 0.0) ** 2 / (0.25**2))

    B2_full = (3.0 * rho2 - 2.0) * u
    B3_full = (3.0 * rho2 - 2.0) * v
    B4_full = u * u * u - 3.0 * u * v * v
    B5_full = 3.0 * u * u * v - v * v * v

    screen = np.zeros((nf, H, W // 2 + 1), dtype=np.float32)
    for i in range(nf):
        # Smooth dead-zone gate: leave symmetric frames (cubic odd-phase RMS <= 0.025 rad)
        # untouched so complex mode never injects phase jitter on zero-coma stacks.
        frame_gate = float(np.clip((odd_rms[i] - 0.025) / 0.015, 0.0, 1.0))
        if frame_gate <= 0.0:
            continue
        c0, c1, c2, c3 = coeffs_all[i, 2], coeffs_all[i, 3], coeffs_all[i, 4], coeffs_all[i, 5]
        # Include linear residual (a1, a2) jointly with cubic Zernike terms so coma centroid aligns cleanly
        phi_full = (
            coeffs_all[i, 0] * u
            + coeffs_all[i, 1] * v
            + c0 * B2_full
            + c1 * B3_full
            + c2 * B4_full
            + c3 * B5_full
        )
        screen[i] = np.clip((frame_gate * taper) * phi_full, -1.5, 1.5).astype(np.float32)

    return odd_rms, cubic_coeffs, screen


def detect_anisotropy_n_angles(
    F_win: np.ndarray,
    inv_v: np.ndarray,
    H: int,
    W: int,
    frc_floor: float = 0.03,
    n_test_angles: int = 6,
    z_thresh: float = 35.0,
    chi2_thresh: float = 2.2,
    rms_ang_thresh: float = 0.22,
    min_good_bins: int = 10,
) -> Tuple[int, Dict[str, Any]]:
    """Decide automatically between `n_angles=1` (isotropic) and `n_angles=6` (directional).

    Gates directional wedges on BOTH:
      1. Fourier-bin sufficiency: enough pixels per wedge (`cnt >= 18`) and high-`k`
         wedge cutoff `median(r_hi_6) >= 0.85 * r_hi_1` (prevents bin starvation on
         small tiles or ultra-low-SNR stacks).
      2. Analytical Cross-FRC directional anisotropy significance: angular variation of
         normalized cross-power `u[i, r, a] = rel[i, r, a] / mean_a(rel[i, r, a])` must
         exceed `chi2_red >= chi2_thresh`, `z >= z_thresh`, and `rms_ang >= rms_ang_thresh`.
    """
    nf = F_win.shape[0]
    diag: Dict[str, Any] = {
        "selected_n_angles": 1,
        "reason": "isotropic_default",
        "z_aniso": 0.0,
        "chi2_red": 0.0,
        "rms_ang": 0.0,
        "n_good_bins": 0,
    }
    if min(H, W) < 160 or nf < 3:
        diag["reason"] = "small_frame"
        return 1, diag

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
    a_idx = np.clip((ang / np.pi * n_test_angles).astype(np.int32), 0, n_test_angles - 1)
    flat_1 = r_idx.ravel()
    flat_6 = (r_idx * n_test_angles + a_idx).ravel()
    n_bins_6 = n_r * n_test_angles

    w0 = np.maximum(inv_v.astype(np.float64), 1e-30)
    F_tot = np.zeros((H, W // 2 + 1), dtype=np.complex128)
    for i in range(nf):
        F_tot += w0[i] * F_win[i]
    W_tot = float(np.sum(w0))

    cnt_6 = np.bincount(flat_6, minlength=n_bins_6).reshape(n_r, n_test_angles)
    cp_6 = np.zeros((nf, n_r, n_test_angles), dtype=np.float64)
    frc_6 = np.zeros((nf, n_r, n_test_angles), dtype=np.float64)
    frc_1 = np.zeros((nf, n_r), dtype=np.float64)

    for i in range(nf):
        Fi = F_win[i].astype(np.complex128, copy=False)
        Fref = (F_tot - w0[i] * Fi) / max(W_tot - w0[i], 1e-30)
        cr = (Fi.real * Fref.real + Fi.imag * Fref.imag).ravel()
        p1 = (Fi.real**2 + Fi.imag**2).ravel()
        p2 = (Fref.real**2 + Fref.imag**2).ravel()

        n1 = np.bincount(flat_1, weights=cr, minlength=n_r)
        d1a = np.bincount(flat_1, weights=p1, minlength=n_r)
        d1b = np.bincount(flat_1, weights=p2, minlength=n_r)
        frc_1[i] = n1 / np.maximum(np.sqrt(d1a * d1b), 1e-30)

        n6 = np.bincount(flat_6, weights=cr, minlength=n_bins_6)
        d6a = np.bincount(flat_6, weights=p1, minlength=n_bins_6)
        d6b = np.bincount(flat_6, weights=p2, minlength=n_bins_6)
        cp_6[i] = np.maximum(n6 / np.maximum(cnt_6.ravel(), 1), 0.0).reshape(n_r, n_test_angles)
        frc_6[i] = (n6 / np.maximum(np.sqrt(d6a * d6b), 1e-30)).reshape(n_r, n_test_angles)

    med_frc_1 = np.median(frc_1, axis=0)
    med_frc_6 = np.median(frc_6, axis=0)

    good_1 = np.where((k_c >= 4.0) & (med_frc_1 >= frc_floor))[0]
    r_hi_1 = int(good_1[-1]) if len(good_1) >= 2 else 0
    r_hi_6_list = []
    for a in range(n_test_angles):
        ga = np.where((k_c >= 4.0) & (med_frc_6[:, a] >= frc_floor))[0]
        r_hi_6_list.append(int(ga[-1]) if len(ga) >= 2 else 0)
    r_hi_6_med = float(np.median(r_hi_6_list))

    # Gate 1: prevent high-k wedge bin starvation (Phase 1 real-sky lesson)
    if r_hi_1 < 4 or r_hi_6_med < 0.85 * r_hi_1:
        diag["reason"] = "wedge_bin_starvation"
        diag["r_hi_1"] = r_hi_1
        diag["r_hi_6_med"] = round(r_hi_6_med, 2)
        return 1, diag

    # Select high-SNR radial rings where all 6 wedges have >= 18 Fourier pixels & med_frc >= 0.10
    ring_ok = (
        (k_c >= 4.0)
        & (np.min(cnt_6, axis=1) >= 18)
        & (np.min(med_frc_6, axis=1) >= max(0.10, 3.0 * frc_floor))
    )
    good_rings = np.where(ring_ok)[0]
    diag["n_good_bins"] = int(len(good_rings))
    if len(good_rings) < min_good_bins:
        diag["reason"] = "insufficient_wedge_snr_bins"
        return 1, diag

    # Gate 2: Pure angular anisotropy test (cancels isotropic seeing via radial-mean normalization)
    cp_sub = cp_6[:, good_rings, :]  # (N, R, A)
    frc_sub = np.clip(frc_6[:, good_rings, :], 0.08, 0.999)
    cnt_sub = cnt_6[good_rings, :].astype(np.float64)  # (R, A)

    mean_cp_i = np.maximum(np.mean(cp_sub, axis=0, keepdims=True), 1e-30)
    rel = cp_sub / mean_cp_i  # cancels scene power <|S|^2>(r, theta)
    rad_mean = np.maximum(np.mean(rel, axis=2, keepdims=True), 1e-30)
    u = rel / rad_mean  # == 1.0 identically for any isotropic OTF, regardless of seeing spread!

    # Expected null variance of u from Hann-windowed finite-mode cross-power statistics
    # Effective independent modes per bin: cnt / 2.25 (2D Hann window overlap factor)
    m_eff = np.maximum(cnt_sub[None, :, :] / 2.25, 1.0)
    var_null = (1.0 + frc_sub**2) / (2.0 * m_eff * (frc_sub**2))
    # Subtracting radial mean across A wedges scales residual variance by (A - 1) / A
    var_null *= (n_test_angles - 1.0) / n_test_angles

    # Trim extreme 5% single-bin outliers for robustness against faint unrejected glitches
    z2 = ((u - 1.0) ** 2) / np.maximum(var_null, 1e-6)
    z2_cap = np.minimum(z2, float(np.percentile(z2, 95)) * 2.0 + 9.0)
    dof = float(nf * len(good_rings) * (n_test_angles - 1))
    chi2_red = float(np.sum(z2_cap) / max(dof, 1.0))
    z_aniso = float((chi2_red - 1.0) * np.sqrt(max(dof, 1.0) / 2.0))
    rms_ang = float(np.sqrt(np.mean((u - 1.0) ** 2)))

    diag["chi2_red"] = round(chi2_red, 3)
    diag["z_aniso"] = round(z_aniso, 2)
    diag["rms_ang"] = round(rms_ang, 4)

    if chi2_red >= chi2_thresh and z_aniso >= z_thresh and rms_ang >= rms_ang_thresh:
        diag["selected_n_angles"] = n_test_angles
        diag["reason"] = "anisotropic_detected"
        return n_test_angles, diag

    diag["reason"] = "isotropic_confirmed"
    return 1, diag
