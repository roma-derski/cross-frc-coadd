"""Phase 1 Ablation Benchmark (`04_phase1_tiling_and_rejection_bench.py`):
  1. Isoplanatic Tiling & Seam Ablation (`cosine` vs. `hard` vs. global):
     - Spatially varying field curvature / corner defocus (`1024x1024`, `N=20`):
       center sharp (`2.0 px`) in all frames, corners alternate sharp (`2.1 px`) vs.
       defocused (`4.8 px`) across frames + extinction.
     - Measures corner & center fine-band SNR vs. local Oracle, seam jump (`median/p90`
       in sigma units), seam noise-RMS ratio (`RMS_seam / RMS_interior`, checking for
       any noise dip or amplification at seams), and bright-star-on-seam fidelity!
  2. Seeing-Aware Outlier Rejection & Border Masking Ablation:
     - Variable-seeing (`2.0-4.6 px`) stack with `20 sigma` diagonal satellite trails,
       `35 sigma` cosmic rays, and `5%` dithered NaN/zero borders.
     - Compares No Rejection vs. Naive Clipping (`grad_scale=0.0`, no flux check) vs.
       Seeing-Aware Gradient+Flux-Protected Clipping (`reject_sigma=4.5, grad_scale=0.5`)
       on trail suppression AND sharp-star peak photometry bias!
  3. Variable Sky Gradient Ablation (`bg_order = 0` vs. `1` vs. `2`):
     - Rotating linear and quadratic sky gradients across `N=16` frames.
  4. Disk-Streaming FITS Memory & Runtime Audit:
     - Streams `N=12` `2048x2048` FITS frames from disk via `cross_frc_proper_coadd_files`
       measuring tracemalloc peak Python heap and wall time.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from scipy.fft import irfft2, rfft2

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR / "src"))

from cross_frc_coadd import (  # noqa: E402
    cross_frc_proper_coadd_2d,
    cross_frc_proper_coadd_files,
    cross_frc_proper_coadd_tiled,
)


def _make_otf(h: int, w: int, fwhm: float) -> np.ndarray:
    sig = fwhm / 2.35482
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.rfftfreq(w)[None, :]
    return np.exp(-2.0 * (np.pi**2) * (sig**2) * (kx**2 + ky**2))


def _make_rich_scene(size: int, n_stars: int = 180, seed: int = 101) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(scene, star_coords_yx)` with diffuse filaments + stars, including stars on tile seams."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size].astype(np.float64)
    wn = rng.normal(0.0, 1.0, (size, size))
    F_wn = rfft2(wn)
    fr = np.hypot(np.fft.fftfreq(size)[:, None], np.fft.rfftfreq(size)[None, :])
    filt = np.where(fr > 0, np.maximum(fr * size, 1.0) ** (-1.15), 0.0) * np.exp(-((fr * 2.1) ** 4))
    turb = irfft2(F_wn * filt, s=(size, size))
    turb = (turb - np.mean(turb)) / max(np.std(turb), 1e-9)
    # Uniformly rich filaments across both center AND corners so corner SNR is well-measured
    scene = np.maximum(0.18 + 0.14 * np.exp(-np.abs(turb) * 2.2), 0.0)

    stars = []
    # Random field stars
    for sy, sx, fl in zip(
        rng.uniform(24, size - 24, n_stars),
        rng.uniform(24, size - 24, n_stars),
        rng.uniform(0.5, 3.5, n_stars),
    ):
        stars.append((float(sy), float(sx), float(fl)))

    # Explicitly plant bright stars right on the 512 px seam line for seam stress-testing
    if size >= 1024:
        for pos in (160.0, 320.0, 512.0, 704.0, 864.0):
            stars.append((512.0, pos, 3.0))
            stars.append((pos, 512.0, 3.0))

    for sy, sx, fl in stars:
        y0 = max(0, int(sy) - 8)
        y1 = min(size, int(sy) + 9)
        x0 = max(0, int(sx) - 8)
        x1 = min(size, int(sx) + 9)
        dy = yy[y0:y1, x0:x1] - sy
        dx = xx[y0:y1, x0:x1] - sx
        g = np.exp(-0.5 * (dx * dx + dy * dy) / (0.55**2))
        scene[y0:y1, x0:x1] += fl * (g / np.sum(g))

    scale = float(np.percentile(scene, 95)) * 2.5
    return scene / scale, np.array([(s[0], s[1]) for s in stars], dtype=np.float64)


def _fine_snr(img: np.ndarray, truth: np.ndarray, k_lo_frac: float = 0.10, k_hi_frac: float = 0.28) -> float:
    H, W = truth.shape
    Fc = rfft2(img - np.mean(img))
    Ft = rfft2(truth - np.mean(truth))
    kr = np.hypot(np.fft.fftfreq(H)[:, None], np.fft.rfftfreq(W)[None, :])
    m = (kr >= k_lo_frac) & (kr <= k_hi_frac)
    num = float(np.sum(np.real(Fc[m] * np.conj(Ft[m]))))
    dc = float(np.sum(np.abs(Fc[m]) ** 2))
    dt = float(np.sum(np.abs(Ft[m]) ** 2))
    sig_p = max((num * num) / max(dt, 1e-30), 0.0)
    noise_p = max(dc - sig_p, 1e-30)
    return float(np.sqrt(sig_p / noise_p))


def _ablation_1_isoplanatic_tiling_and_seams() -> Dict[str, Any]:
    """Ablation 1: Spatially varying corner-PSF + seam fidelity (`cosine` vs. `hard` vs. global)."""
    H = W = 1024
    nf = 20
    rng = np.random.default_rng(1001)
    scene, _ = _make_rich_scene(H, n_stars=220, seed=1001)
    F_sc = rfft2(scene)

    # Spatial radial mask: 0 in center, smoothly transitions to 1 in corners (field curvature!)
    yy, xx = np.mgrid[:H, :W].astype(np.float64)
    rr = np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2))
    w_corner = np.clip((rr - 0.35) / 0.55, 0.0, 1.0)
    w_corner = w_corner * w_corner * (3.0 - 2.0 * w_corner)

    # Precompute sharp (2.0 px) and corner-defocused (5.2 px) convolved scenes
    sc_sharp = irfft2(F_sc * _make_otf(H, W, 2.0), s=(H, W))
    sc_blur = irfft2(F_sc * _make_otf(H, W, 5.2), s=(H, W))

    # Frames 0..5: crisp everywhere (2.0 px center & corners);
    # Frames 6..19: crisp center (2.0 px), defocused corners (5.2 px)!
    # A global estimator sees mostly sharp center + mixed corners and compromises;
    # isoplanatic tiling adapts corner weights aggressively to frames 0..5 while keeping
    # all 20 frames equally weighted in the crisp center!
    T_true = np.array([1.0] * 6 + [0.92] * 14, dtype=np.float64)
    sig_true = np.full(nf, 0.015, dtype=np.float64)

    frames = np.empty((nf, H, W), dtype=np.float32)
    noise_only = np.empty((nf, H, W), dtype=np.float32)
    for i in range(nf):
        n_i = rng.normal(0.0, sig_true[i], (H, W))
        noise_only[i] = n_i.astype(np.float32)
        if i < 6:
            clean_i = T_true[i] * sc_sharp
        else:
            clean_i = T_true[i] * ((1.0 - w_corner) * sc_sharp + w_corner * sc_blur)
        frames[i] = (clean_i + n_i + 0.05).astype(np.float32)

    eq = np.mean(frames, axis=0)
    out_glob, info_glob = cross_frc_proper_coadd_2d(frames, n_angles=1)
    out_cos, info_cos = cross_frc_proper_coadd_tiled(
        frames, tile_size=512, overlap=128, guard_px=48, blend_mode="cosine", n_angles=1
    )
    out_hard, info_hard = cross_frc_proper_coadd_tiled(
        frames, tile_size=512, overlap=0, guard_px=48, blend_mode="hard", n_angles=1
    )

    # Exact local Oracle on top-left corner patch [0:256, 0:256] (where w_corner ~ 0.95)
    c_sl = (slice(16, 240), slice(16, 240))
    cen_sl = (slice(384, 640), slice(384, 640))

    # Measure seam quality on the exact x=512 and y=512 tile boundaries (plus cosine overlap center)
    # Use a pure-sky+uniform-PSF control stack (constant 2.0 px PSF) so any seam diff vs monolithic is pure seam error!
    frames_ctrl = np.stack([(sc_sharp + noise_only[i] + 0.05).astype(np.float32) for i in range(nf)], axis=0)
    ctrl_mono, _ = cross_frc_proper_coadd_2d(frames_ctrl, n_angles=1)
    ctrl_cos, _ = cross_frc_proper_coadd_tiled(
        frames_ctrl, tile_size=512, overlap=128, guard_px=48, blend_mode="cosine", n_angles=1
    )
    ctrl_hard, _ = cross_frc_proper_coadd_tiled(
        frames_ctrl, tile_size=512, overlap=0, guard_px=48, blend_mode="hard", n_angles=1
    )
    sig_coadd = float(sig_true[0] / np.sqrt(nf))

    def _seam_metrics(tiled: np.ndarray, mono: np.ndarray, var_tiled: np.ndarray, seam_pos: int) -> Dict[str, float]:
        # 1. Step across the tile boundary on uniform-PSF control vs monolithic
        diff = np.abs(tiled - mono)
        band = np.zeros((H, W), dtype=bool)
        band[seam_pos - 4 : seam_pos + 4, 64:-64] = True
        band[64:-64, seam_pos - 4 : seam_pos + 4] = True
        med_sig = float(np.median(diff[band]) / sig_coadd)
        p90_sig = float(np.percentile(diff[band], 90) / sig_coadd)

        # 2. Gradient jump ratio across seam on the variable-PSF scene (row seam_pos vs interior rows)
        g_seam_y = np.abs(var_tiled[seam_pos, 64:-64] - var_tiled[seam_pos - 1, 64:-64])
        g_int_y = np.abs(var_tiled[seam_pos - 20, 64:-64] - var_tiled[seam_pos - 21, 64:-64])
        g_seam_x = np.abs(var_tiled[64:-64, seam_pos] - var_tiled[64:-64, seam_pos - 1])
        g_int_x = np.abs(var_tiled[64:-64, seam_pos - 20] - var_tiled[64:-64, seam_pos - 21])
        grad_ratio = float(
            (np.median(g_seam_y) + np.median(g_seam_x))
            / max(np.median(g_int_y) + np.median(g_int_x), 1e-12)
        )

        # 3. Noise variance ratio in the overlap/seam strip vs interior (on pure-noise residual)
        res = tiled - (sc_sharp + 0.05)
        int_mask = np.zeros((H, W), dtype=bool)
        int_mask[128:320, 128:320] = True
        ov_mask = np.zeros((H, W), dtype=bool)
        ov_mask[seam_pos - 24 : seam_pos + 24, 128:320] = True
        noise_ratio = float(np.std(res[ov_mask]) / max(np.std(res[int_mask]), 1e-12))

        # 4. Bright star planted directly at (512, 512) seam intersection: max step vs smooth profile
        star_patch_err = float(np.max(diff[504:520, 504:520]) / sig_coadd)
        return {
            "ctrl_seam_med_sigma": round(med_sig, 4),
            "ctrl_seam_p90_sigma": round(p90_sig, 4),
            "var_psf_seam_grad_ratio": round(grad_ratio, 4),
            "overlap_noise_std_ratio": round(noise_ratio, 4),
            "seam_star_max_err_sigma": round(star_patch_err, 4),
        }

    # For cosine with H=1024, tile_size=512, overlap=128 -> starts=[0, 256, 512], seams at 384 and 640 (midpoint of overlaps [256..512] and [512..768])
    # Also inspect exact x=512 boundary where tiles meet in both modes!
    return {
        "corner_fine_snr": {
            "equal": round(_fine_snr(eq[c_sl], scene[c_sl]), 4),
            "global_xfrc": round(_fine_snr(out_glob[c_sl], scene[c_sl]), 4),
            "tiled_cosine": round(_fine_snr(out_cos[c_sl], scene[c_sl]), 4),
            "tiled_hard": round(_fine_snr(out_hard[c_sl], scene[c_sl]), 4),
        },
        "center_fine_snr": {
            "equal": round(_fine_snr(eq[cen_sl], scene[cen_sl]), 4),
            "global_xfrc": round(_fine_snr(out_glob[cen_sl], scene[cen_sl]), 4),
            "tiled_cosine": round(_fine_snr(out_cos[cen_sl], scene[cen_sl]), 4),
            "tiled_hard": round(_fine_snr(out_hard[cen_sl], scene[cen_sl]), 4),
        },
        "seam_audit_at_512": {
            "tiled_cosine": _seam_metrics(ctrl_cos, ctrl_mono, out_cos, 512),
            "tiled_hard": _seam_metrics(ctrl_hard, ctrl_mono, out_hard, 512),
        },
        "seam_audit_cosine_mid_overlap_384": _seam_metrics(ctrl_cos, ctrl_mono, out_cos, 384),
        "runtimes_s": {
            "global": info_glob["elapsed_s"],
            "tiled_cosine": info_cos["elapsed_s"],
            "tiled_hard": info_hard["elapsed_s"],
        },
        "n_tiles": {"cosine": info_cos["n_tiles"], "hard": info_hard["n_tiles"]},
    }


def _ablation_2_rejection_and_borders() -> Dict[str, Any]:
    """Ablation 2: Satellite trails + cosmic rays + dither borders on variable-seeing stars."""
    size = 384
    nf = 20
    rng = np.random.default_rng(2002)
    scene, stars = _make_rich_scene(size, n_stars=60, seed=2002)
    F_sc = rfft2(scene)

    # Also inject 15 bright high-SNR (80-150 sigma) field stars to stress-test seeing-core protection!
    yy, xx = np.mgrid[:size, :size].astype(np.float64)
    bright_stars = []
    for k in range(15):
        sy = float(rng.uniform(36, size - 36))
        sx = float(rng.uniform(36, size - 36))
        fl = float(rng.uniform(4.5, 8.0))
        g = np.exp(-0.5 * ((xx - sx) ** 2 + (yy - sy) ** 2) / (0.55**2))
        scene = scene + fl * (g / np.sum(g))
        bright_stars.append((sy, sx))
    F_sc = rfft2(scene)

    # Strong seeing swing: 6 crisp frames (2.0 px) + 14 blurred frames (4.6 px)!
    fw = np.array([2.0] * 6 + [4.6] * 14, dtype=np.float64)
    T = np.array([1.0] * 6 + [0.6] * 4 + [1.0] * 10, dtype=np.float64)
    sig = np.full(nf, 0.014, dtype=np.float64)

    clean_frames = np.empty((nf, size, size), dtype=np.float64)
    for i in range(nf):
        clean_frames[i] = irfft2(F_sc * T[i] * _make_otf(size, size, fw[i]), s=(size, size)) + rng.normal(0.0, sig[i], (size, size)) + 0.05

    corrupt = clean_frames.copy()
    trail_mask = np.zeros((size, size), dtype=bool)
    # Inject 3 bright diagonal satellite trails (20-35 sigma) into frames 2, 8, 14
    for f_idx, offset, amp in ((2, 40, 25.0), (8, -60, 30.0), (14, 110, 22.0)):
        for x in range(20, size - 20):
            y = int(round(0.65 * x + offset))
            if 2 <= y < size - 2:
                corrupt[f_idx, y - 1 : y + 2, x] += amp * sig[f_idx]
                trail_mask[y - 1 : y + 2, x] = True

    # Inject 150 single-pixel cosmic rays (35 sigma) randomly across frames
    cr_mask = np.zeros((nf, size, size), dtype=bool)
    for _ in range(150):
        fi = int(rng.integers(0, nf))
        cy = int(rng.integers(24, size - 24))
        cx = int(rng.integers(24, size - 24))
        corrupt[fi, cy, cx] += 35.0 * sig[fi]
        cr_mask[fi, cy, cx] = True

    # Inject dithered NaN and zero-padded borders (up to 16 px wide) on 8 frames
    for fi in range(0, 8):
        bw = 10 + (fi % 7)
        if fi % 2 == 0:
            corrupt[fi, :bw, :] = np.nan
            corrupt[fi, :, -bw:] = np.nan
        else:
            corrupt[fi, -bw:, :] = 0.0
            corrupt[fi, :, :bw] = 0.0

    # Reference on clean frames (no trails, no CRs, no border NaNs)
    ref_clean, _ = cross_frc_proper_coadd_2d(clean_frames, n_angles=1)

    # 1. No outlier rejection (only automatic NaN/zero-border masking)
    out_norej, info_norej = cross_frc_proper_coadd_2d(corrupt, n_angles=1, reject_sigma=None)

    # 2. Naive clipping (reject_grad_scale=0.0 -> tests whether sharp bright star cores get damaged!)
    out_naive, info_naive = cross_frc_proper_coadd_2d(corrupt, n_angles=1, reject_sigma=4.5, reject_grad_scale=0.0)

    # 3. Seeing-aware gradient+flux-protected clipping (reject_sigma=4.5, reject_grad_scale=0.5)
    out_prot, info_prot = cross_frc_proper_coadd_2d(corrupt, n_angles=1, reject_sigma=4.5, reject_grad_scale=0.5)

    sig_coadd = float(sig[0] / np.sqrt(nf))
    inner = (slice(24, size - 24), slice(24, size - 24))

    def _eval(out: np.ndarray, info: Dict[str, Any]) -> Dict[str, Any]:
        trail_res_sig = float(np.sqrt(np.mean((out[trail_mask] - ref_clean[trail_mask]) ** 2)) / sig_coadd)
        trail_p99_sig = float(np.percentile(np.abs(out[trail_mask] - ref_clean[trail_mask]), 99) / sig_coadd)
        # Measure peak flux retention on bright 80-150 sigma stars away from trails
        bright_ratios = []
        for sy, sx in bright_stars:
            iy, ix = int(round(sy)), int(round(sx))
            if np.any(trail_mask[iy - 4 : iy + 5, ix - 4 : ix + 5]):
                continue
            p_ref = float(np.max(ref_clean[iy - 1 : iy + 2, ix - 1 : ix + 2]) - 0.05)
            p_out = float(np.max(out[iy - 1 : iy + 2, ix - 1 : ix + 2]) - 0.05)
            if p_ref > 40.0 * sig_coadd:
                bright_ratios.append(p_out / p_ref)
        border_rms_sig = float(np.std(out[:16, :] - ref_clean[:16, :]) / sig_coadd)
        return {
            "fine_snr": round(_fine_snr(out[inner], scene[inner]), 4),
            "trail_rms_sigma": round(trail_res_sig, 3),
            "trail_p99_sigma": round(trail_p99_sig, 3),
            "bright_star_peak_med": round(float(np.median(bright_ratios)), 4) if bright_ratios else 1.0,
            "bright_star_peak_min": round(float(np.min(bright_ratios)), 4) if bright_ratios else 1.0,
            "border_rms_sigma": round(border_rms_sig, 3),
            "masked_frac": info["masked_frac"],
            "rejected_frac": info["rejected_frac"],
        }

    return {
        "ref_clean_fine_snr": round(_fine_snr(ref_clean[inner], scene[inner]), 4),
        "no_rejection_mask_only": _eval(out_norej, info_norej),
        "naive_grad0_clip": _eval(out_naive, info_naive),
        "protected_sigma4p5_grad0p5": _eval(out_prot, info_prot),
    }


def _ablation_3_sky_gradients() -> Dict[str, Any]:
    """Ablation 3: Rotating linear & quadratic altitude sky gradients (`bg_order` 0 vs. 1 vs. 2)."""
    size = 256
    nf = 16
    rng = np.random.default_rng(3003)
    scene, _ = _make_rich_scene(size, n_stars=50, seed=3003)
    F_sc = rfft2(scene)
    yy, xx = np.mgrid[:size, :size].astype(np.float64)
    u = 2.0 * xx / (size - 1) - 1.0
    v = 2.0 * yy / (size - 1) - 1.0

    fw = np.array([2.0] * 5 + [4.5] * 11)
    T = np.array([1.0] * 5 + [0.65] * 5 + [1.0] * 6)
    sig = np.full(nf, 0.015)

    frames = np.empty((nf, size, size), dtype=np.float64)
    for i in range(nf):
        ang = 2.0 * np.pi * i / nf
        # Strong rotating linear + curved gradient (5x larger than frame noise!)
        grad = 0.08 * (np.cos(ang) * u + np.sin(ang) * v) + 0.03 * (u * u - 0.5 * v * v) * (1.0 if i % 2 == 0 else -1.0)
        frames[i] = irfft2(F_sc * T[i] * _make_otf(size, size, fw[i]), s=(size, size)) + grad + 0.1 + rng.normal(0.0, sig[i], (size, size))

    res: Dict[str, Any] = {}
    for order in (0, 1, 2):
        out, info = cross_frc_proper_coadd_2d(frames, n_angles=1, bg_order=order, return_weights=True)
        t_err = float(np.max(np.abs(info["t_low"] - T / np.median(T))))
        res[f"bg_order_{order}"] = {
            "fine_snr": round(_fine_snr(out, scene), 4),
            "throughput_max_err": round(t_err, 4),
            "sky_edge_spread": round(float(np.percentile(out, 90) - np.percentile(out, 10)), 5),
        }
    return res


def _ablation_4_streaming_fits_memory() -> Dict[str, Any]:
    """Ablation 4: Disk-streaming FITS peak Python heap and wall time (`N=12`, `2048x2048`)."""
    from astropy.io import fits

    H = W = 2048
    nf = 12
    rng = np.random.default_rng(4004)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        paths = []
        base = rng.normal(0.1, 0.02, (H, W)).astype(np.float32)
        for i in range(nf):
            p = tmp_path / f"sub_{i:02d}.fits"
            arr = (base + rng.normal(0.0, 0.015, (H, W))).astype(np.float32)
            fits.PrimaryHDU(arr).writeto(p, overwrite=True)
            paths.append(p)
        del base

        tracemalloc.start()
        t0 = time.perf_counter()
        out, info, _hdr = cross_frc_proper_coadd_files(
            paths, tile_size=1024, overlap=128, guard_px=48, blend_mode="cosine", n_angles=1
        )
        elapsed = time.perf_counter() - t0
        _cur, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        assert out.shape == (H, W)
        assert np.all(np.isfinite(out))
        return {
            "stack_shape": [nf, H, W],
            "raw_cube_mb": round((nf * H * W * 4) / (1024**2), 1),
            "peak_py_heap_mb": round(peak_bytes / (1024**2), 1),
            "n_tiles": info["n_tiles"],
            "elapsed_s": round(elapsed, 2),
        }


def main() -> None:
    results = {
        "ablation_1_isoplanatic_tiling_and_seams": _ablation_1_isoplanatic_tiling_and_seams(),
        "ablation_2_rejection_and_borders": _ablation_2_rejection_and_borders(),
        "ablation_3_sky_gradients": _ablation_3_sky_gradients(),
        "ablation_4_streaming_fits_memory": _ablation_4_streaming_fits_memory(),
    }
    out_path = REPO_DIR / "benchmarks" / "phase1_ablation_metrics.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
