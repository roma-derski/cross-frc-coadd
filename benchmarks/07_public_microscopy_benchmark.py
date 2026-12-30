"""Public cross-domain benchmark: Allen Institute confocal fluorescence microscopy (`cells3d.tif`).

Downloads the open-access Allen Institute for Cell Science spinning-disk confocal fluorescence
microscopy Z-stack (`cells3d.tif`, 11.4 MB, 60 Z-planes x 2 channels x 256x256 uint16,
distributed by scikit-image/data under CC-0) and opens it with pure Pillow (zero extra codecs).

Quantifies Cross-FRC vs. Equal, Inverse-Variance, and Fourier Burst Accumulation (`FBA`, p = 2)
outside astronomy on real biological cell-membrane fluorescence filaments across two regimes:

  1. `real_z_defocus_photon_starved` (N = 24 low-photon exposures):
     Uses real optical Z-planes around the sharp focal plane (`z = 28`) plus realistic
     photobleaching and Poisson-Gaussian detector noise (zero synthetic PSF blur!).
  2. `z_defocus_vibration_and_stage_drift` (N = 24 low-photon exposures):
     Adds real-world live-cell stage vibration (1D directional blur on 16/24 frames) and
     sub-pixel stage drift (`+/- 0.9 px`), testing `n_angles="auto"` and `phase_mode="shift"`.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image
from scipy.fft import irfft2, rfft2
from scipy.ndimage import gaussian_filter

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR / "src"))

import cross_frc_coadd as cfrc  # noqa: E402

RESULTS_DIR = REPO_DIR / "benchmarks" / "results"
CACHE_DIR = REPO_DIR / "benchmarks" / "cache" / "microscopy"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

CELLS3D_URL = "https://gitlab.com/scikit-image/data/-/raw/master/cells3d.tif"
CELLS3D_FILE = "cells3d.tif"


def _load_cells3d_membrane() -> np.ndarray:
    """Download and return the 60-plane `(60, 256, 256)` float64 membrane fluorescence Z-stack."""
    dst = CACHE_DIR / CELLS3D_FILE
    if not dst.exists() or dst.stat().st_size < 10_000_000:
        print(f"Downloading {CELLS3D_FILE} (Allen Institute CC-0, 11.4 MB)...", flush=True)
        req = urllib.request.Request(CELLS3D_URL, headers={"User-Agent": "cross-frc-coadd-benchmark/0.4"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            dst.write_bytes(resp.read())

    im = Image.open(dst)
    n_tot = int(getattr(im, "n_frames", 1))
    assert n_tot == 120, f"Expected 120 interleaved frames (60 Z x 2 ch), got {n_tot}"
    # Interleaved [z0_ch0, z0_ch1, z1_ch0, z1_ch1, ...]; ch0 is cell membrane fluorescence
    mem = np.empty((60, im.size[1], im.size[0]), dtype=np.float64)
    for z in range(60):
        im.seek(2 * z)
        mem[z] = np.asarray(im, dtype=np.float64)
    return mem


def _mad_sigma(x: np.ndarray) -> float:
    m = float(np.median(x))
    return 1.4826 * float(np.median(np.abs(x - m)))


def _run_baselines(frames: np.ndarray) -> Dict[str, np.ndarray]:
    nf, H, W = frames.shape
    sky = np.array([float(np.percentile(frames[i], 20)) for i in range(nf)], dtype=np.float64)
    ref_sky = float(np.median(sky))
    sub = frames.astype(np.float64) - sky[:, None, None]
    sig = cfrc.estimate_stack_noise_sigmas(sub)
    inv_v = 1.0 / np.maximum(sig * sig, 1e-24)

    eq = np.mean(sub, axis=0)
    iv = np.tensordot(inv_v / np.sum(inv_v), sub, axes=(0, 0))

    # Fourier Burst Accumulation (Delbracio & Sapiro 2015, p = 2)
    F = rfft2(sub, axes=(-2, -1))
    mag = np.stack([gaussian_filter(np.abs(F[i]), 2.0) for i in range(nf)], axis=0)
    w_fba = np.power(np.maximum(mag, 1e-12), 2.0)
    w_fba /= np.maximum(np.sum(w_fba, axis=0, keepdims=True), 1e-30)
    fba = irfft2(np.sum(w_fba * F, axis=0), s=(H, W))

    return {
        "equal": (eq + ref_sky).astype(np.float32),
        "invvar": (iv + ref_sky).astype(np.float32),
        "fba": (fba + ref_sky).astype(np.float32),
    }


def _evaluate(
    img: np.ndarray,
    truth: np.ndarray,
    bg_mask: np.ndarray,
    ref_hf_bg: float | None = None,
) -> Tuple[Dict[str, float], float]:
    H, W = truth.shape
    c = img.astype(np.float64) - float(np.median(img[bg_mask]))
    t = truth.astype(np.float64) - float(np.median(truth[bg_mask]))

    # Remove any rigid global sub-pixel grid-origin offset (<= 1.5 px) equally for every method
    # so median-anchored shift alignment is evaluated on fidelity rather than arbitrary origin choice.
    F_c0 = rfft2(c - np.mean(c))
    F_t0 = rfft2(t - np.mean(t))
    cc = irfft2(F_c0 * np.conj(F_t0), s=(H, W))
    py, px = np.unravel_index(int(np.argmax(cc)), (H, W))
    dy0 = py - H if py > H // 2 else py
    dx0 = px - W if px > W // 2 else px
    # Parabolic sub-pixel peak refinement
    if abs(dy0) <= 2 and abs(dx0) <= 2:
        yp, ym = (py + 1) % H, (py - 1) % H
        xp, xm = (px + 1) % W, (px - 1) % W
        denom_y = 2.0 * (cc[ym, px] - 2.0 * cc[py, px] + cc[yp, px])
        denom_x = 2.0 * (cc[py, xm] - 2.0 * cc[py, px] + cc[py, xp])
        sy = dy0 + (float(cc[ym, px] - cc[yp, px]) / denom_y if abs(denom_y) > 1e-12 else 0.0)
        sx = dx0 + (float(cc[py, xm] - cc[py, xp]) / denom_x if abs(denom_x) > 1e-12 else 0.0)
        if np.hypot(sx, sy) <= 1.5:
            ky_e = np.fft.fftfreq(H)[:, None]
            kx_e = np.fft.rfftfreq(W)[None, :]
            c = irfft2(rfft2(c) * np.exp(2j * np.pi * (kx_e * sx + ky_e * sy)), s=(H, W))

    sl = (slice(16, H - 16), slice(16, W - 16))
    ci, ti = c[sl], t[sl]

    alpha = float(np.sum(ci * ti) / max(np.sum(ci * ci), 1e-30))
    nrmse = float(np.sqrt(np.mean((ci * alpha - ti) ** 2)) / max(float(np.std(ti)), 1e-12))
    corr = float(np.corrcoef(ci.ravel(), ti.ravel())[0, 1])

    win = np.outer(np.hanning(ci.shape[0]), np.hanning(ci.shape[1]))
    Fc = rfft2((ci - np.mean(ci)) * win)
    Ft = rfft2((ti - np.mean(ti)) * win)
    kr = np.hypot(np.fft.fftfreq(ci.shape[0])[:, None], np.fft.rfftfreq(ci.shape[1])[None, :])
    m_fine = (kr >= 0.08) & (kr <= 0.28)
    num = float(np.sum(np.real(Fc[m_fine] * np.conj(Ft[m_fine]))))
    dc = float(np.sum(np.abs(Fc[m_fine]) ** 2))
    dt = float(np.sum(np.abs(Ft[m_fine]) ** 2))
    sig_p = max((num * num) / max(dt, 1e-30), 0.0)
    fine_snr = float(np.sqrt(sig_p / max(dc - sig_p, 1e-30)))

    # High-frequency background noise on cell-free pixels (normalized by fitted signal scale alpha)
    hp_bg = (c * alpha) - gaussian_filter(c * alpha, 1.2)
    hf_bg = _mad_sigma(hp_bg[bg_mask])
    if ref_hf_bg is None:
        ref_hf_bg = hf_bg

    return (
        {
            "fine_snr": round(fine_snr, 4),
            "pearson_r": round(corr, 4),
            "nrmse": round(nrmse, 4),
            "hf_bg_noise_pct": round((hf_bg / max(ref_hf_bg, 1e-12) - 1.0) * 100.0, 2),
        },
        hf_bg,
    )


def _print_and_collect(
    title: str,
    outs: Dict[str, np.ndarray],
    truth: np.ndarray,
    bg_mask: np.ndarray,
) -> Dict[str, Any]:
    _, ref_hf = _evaluate(outs["equal"], truth, bg_mask)
    hdr = f"{'Method':16s} | {'FineSNR':>7s} | {'PearsonR':>8s} | {'NRMSE':>7s} | {'HF_BG_N%':>8s}"
    print(f"\n=== {title} ===")
    print("=" * len(hdr))
    print(hdr)
    print("-" * len(hdr))
    table: Dict[str, Any] = {}
    for k, img in outs.items():
        rec, _ = _evaluate(img, truth, bg_mask, ref_hf_bg=ref_hf)
        table[k] = rec
        print(
            f"{k:16s} | {rec['fine_snr']:7.4f} | {rec['pearson_r']:8.4f} | {rec['nrmse']:7.4f} | {rec['hf_bg_noise_pct']:+8.1f}%",
            flush=True,
        )
    print("=" * len(hdr))
    return table


def main() -> None:
    t0 = time.perf_counter()
    mem_z = _load_cells3d_membrane()  # (60, 256, 256)

    # Select crispest central focal slice (max high-pass variance) as real biological ground truth
    hp_scores = [float(np.var(mem_z[z] - gaussian_filter(mem_z[z], 2.5))) for z in range(15, 45)]
    z_best = 15 + int(np.argmax(hp_scores))
    truth = mem_z[z_best].copy()
    scale_t = float(np.percentile(truth, 99.5) - np.percentile(truth, 5))
    truth_norm = np.clip((truth - float(np.percentile(truth, 5))) / max(scale_t, 1e-6), 0.0, 2.0)
    bg_mask = truth_norm <= float(np.percentile(truth_norm, 25))
    print(f"Loaded Allen Institute cells3d.tif (60x256x256); sharpest focal plane z={z_best}", flush=True)

    rng = np.random.default_rng(20261230)
    H, W = truth_norm.shape
    ky = np.fft.fftfreq(H)[:, None]
    kx = np.fft.rfftfreq(W)[None, :]

    # Regime 1: Real optical Z-defocus + photobleaching + Poisson-Gaussian low-photon noise (N = 24)
    # 7 in-focus exposures (z_best) + 17 defocused exposures drawn from real microscope Z-slices (+/- 4..10 planes)
    z_offsets = [0] * 7 + [-10, -9, -8, -7, -6, -5, -4, -3, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    nf = len(z_offsets)
    stack_r1 = np.empty((nf, H, W), dtype=np.float32)
    photon_gain = 120.0
    read_sig = 0.09
    for i, dz in enumerate(z_offsets):
        sl_z = mem_z[int(np.clip(z_best + dz, 0, 59))]
        clean = np.clip((sl_z - float(np.percentile(truth, 5))) / max(scale_t, 1e-6), 0.0, 2.0)
        bleach = 1.0 if i < 7 else float(np.linspace(0.90, 0.55, nf - 7)[i - 7])
        lam = np.maximum(bleach * clean * photon_gain, 0.0)
        noisy = rng.poisson(lam) / photon_gain + rng.normal(0.0, read_sig, (H, W)) + 0.15
        stack_r1[i] = noisy.astype(np.float32)

    outs_r1 = _run_baselines(stack_r1)
    outs_r1["xfrc_auto"], info_r1 = cfrc.cross_frc_proper_coadd(stack_r1, n_angles="auto", tile_size=0, return_qa=True)
    m_r1 = _print_and_collect(
        "Regime 1: Real Allen Institute confocal Z-defocus + Poisson-Gaussian noise (N = 24)",
        outs_r1,
        truth_norm,
        bg_mask,
    )

    # Regime 2: Real Z-defocus + 1D stage vibration (16/24 frames) + sub-pixel stage drift (+/- 0.9 px)
    stack_r2 = np.empty((nf, H, W), dtype=np.float32)
    dx_t = rng.uniform(-0.9, 0.9, nf)
    dy_t = rng.uniform(-0.9, 0.9, nf)
    dx_t -= float(np.median(dx_t))
    dy_t -= float(np.median(dy_t))
    for i, dz in enumerate(z_offsets):
        sl_z = mem_z[int(np.clip(z_best + (0 if i < 8 else dz // 2), 0, 59))]
        clean = np.clip((sl_z - float(np.percentile(truth, 5))) / max(scale_t, 1e-6), 0.0, 2.0)
        bleach = 1.0 if i < 8 else float(np.linspace(0.92, 0.60, nf - 8)[i - 8])
        F_i = rfft2(clean)
        if i >= 8:
            # 1D directional stage vibration blur (FWHM 5.5 px along random angle, 0.5 px perpendicular)
            ang = float(rng.uniform(0.0, np.pi))
            c_a, s_a = np.cos(ang), np.sin(ang)
            k_maj = c_a * kx + s_a * ky
            sig_v = 5.5 / 2.35482
            F_i = F_i * np.exp(-2.0 * (np.pi**2) * ((sig_v * k_maj) ** 2))
        F_i = F_i * np.exp(-2j * np.pi * (kx * dx_t[i] + ky * dy_t[i]))
        shifted = np.maximum(irfft2(F_i, s=(H, W)), 0.0)
        lam = np.maximum(bleach * shifted * photon_gain, 0.0)
        noisy = rng.poisson(lam) / photon_gain + rng.normal(0.0, read_sig, (H, W)) + 0.15
        stack_r2[i] = noisy.astype(np.float32)

    outs_r2 = _run_baselines(stack_r2)
    outs_r2["xfrc_1d_none"], _ = cfrc.cross_frc_proper_coadd(stack_r2, n_angles=1, tile_size=0, phase_mode="none")
    outs_r2["xfrc_auto_none"], _ = cfrc.cross_frc_proper_coadd(stack_r2, n_angles="auto", tile_size=0, phase_mode="none")
    outs_r2["xfrc_auto_shift"], info_r2 = cfrc.cross_frc_proper_coadd(
        stack_r2, n_angles="auto", tile_size=0, phase_mode="shift", return_qa=True
    )
    m_r2 = _print_and_collect(
        "Regime 2: Real confocal cells + 1D stage vibration + sub-pixel drift (N = 24)",
        outs_r2,
        truth_norm,
        bg_mask,
    )

    qa_png = RESULTS_DIR / "microscopy_cells3d_qa_report.png"
    try:
        cfrc.generate_qa_report(
            info_r2,
            qa_png,
            title="Public Confocal Fluorescence Microscopy (Allen Institute cells3d, N = 24) — QA report",
        )
        print(f"Saved QA report -> {qa_png}", flush=True)
    except ImportError as exc:
        print(f"Skipping QA PNG ({exc})", flush=True)

    summary = {
        "dataset": {
            "name": "Allen Institute for Cell Science 3D HeLa Confocal Membrane Stack (cells3d.tif)",
            "source_url": CELLS3D_URL,
            "license": "CC-0",
            "focal_plane_z": z_best,
            "image_shape": [H, W],
        },
        "regime_1_real_z_defocus_photon_starved": {
            "metrics": m_r1,
            "auto_n_angles": info_r1["n_angles"],
            "anisotropy_diag": info_r1.get("anisotropy_diag"),
        },
        "regime_2_z_defocus_vibration_and_stage_drift": {
            "metrics": m_r2,
            "auto_n_angles": info_r2["n_angles"],
            "anisotropy_diag": info_r2.get("anisotropy_diag"),
            "shift_px_med_max": info_r2["shift_px_med_max"],
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_json = RESULTS_DIR / "public_microscopy_metrics.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved metrics -> {out_json} in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
