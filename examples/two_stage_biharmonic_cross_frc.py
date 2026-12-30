"""Two-stage synergy example: `m25-biharmonic-stack` (per seeing stratum) -> `cross-frc-coadd` (across strata).

Demonstrates how to combine multi-focus or variable-seeing raw-CFA (Bayer) astrophotography frames:
  - Stage 1 (`m25-biharmonic-stack`): Partition calibrated raw-CFA frames by measured seeing FWHM
    into `K = 4` seeing strata (sharpest quartile to softest quartile) and reconstruct each stratum
    on a `2x` super-resolved grid with `O(1)`-in-`N` static 25-tap biharmonic stencil folding.
  - Stage 2 (`cross-frc-coadd`): Combine the `K = 4` super-resolved RGB strata via blind
    leave-one-out Fourier cross-power proper coaddition so the sharpest stratum drives high-frequency
    detail while all `K` strata contribute full photon depth to faint extended structure.

Run the self-contained synthetic demo (no FITS files required):
  python examples/two_stage_biharmonic_cross_frc.py --demo --qa-report two_stage_qa.png

Or run on pre-built stratum FITS stacks:
  python examples/two_stage_biharmonic_cross_frc.py stratum_q1.fits stratum_q2.fits stratum_q3.fits stratum_q4.fits \
      -o final_proper_coadd.fits --qa-report final_qa.png
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import numpy as np
from scipy.fft import irfft2, rfft2

from cross_frc_coadd import (
    cross_frc_proper_coadd,
    cross_frc_proper_coadd_files,
    generate_qa_report,
)


def run_synthetic_two_stage_demo(qa_report: Optional[Path] = None) -> None:
    """Demonstrate the two-stage stratum workflow on a synthetic 16-frame variable-seeing RGB sequence."""
    rng = np.random.default_rng(20261230)
    H = W = 256
    n_raw = 16
    k_strata = 4

    # Ground-truth extended galaxy + stars scene (RGB)
    yy, xx = np.mgrid[:H, :W].astype(np.float64)
    r2 = ((xx - W / 2.0) / 42.0) ** 2 + ((yy - H / 2.0) / 28.0) ** 2
    base = 0.35 * np.exp(-0.5 * r2)
    for sy, sx, fl in zip(rng.uniform(24, H - 24, 55), rng.uniform(24, W - 24, 55), rng.uniform(0.6, 3.0, 55)):
        base += fl * np.exp(-0.5 * ((xx - sx) ** 2 + (yy - sy) ** 2) / 0.75**2)
    truth_rgb = np.stack([base * 1.05, base * 1.00, base * 0.90], axis=0)
    F_truth = rfft2(truth_rgb, axes=(-2, -1))

    ky = np.fft.fftfreq(H)[:, None]
    kx = np.fft.rfftfreq(W)[None, :]
    k2 = kx * kx + ky * ky

    # Simulate 16 variable-seeing exposures (FWHM 1.8 px to 4.8 px)
    fwhms = np.linspace(1.8, 4.8, n_raw)
    raw_frames = np.empty((n_raw, 3, H, W), dtype=np.float32)
    for i, fw in enumerate(fwhms):
        sig_psf = fw / 2.35482
        otf = np.exp(-2.0 * (np.pi**2) * (sig_psf**2) * k2)
        raw_frames[i] = (
            irfft2(F_truth * otf[None, :, :], s=(H, W), axes=(-2, -1))
            + rng.normal(0.0, 0.02, (3, H, W))
            + 0.10
        ).astype(np.float32)

    # Stage 1: Group sorted frames into K = 4 seeing strata
    # (For raw-CFA FITS data, replace the mean inside each stratum with `m25_biharmonic_stack.m25_stack_from_files`.)
    try:
        import m25_biharmonic_stack  # noqa: F401

        stage1_note = "m25_biharmonic_stack detected (use m25_stack_from_files per stratum on raw CFA FITS)"
    except ImportError:
        stage1_note = "using in-memory RGB stratum mean for synthetic demo (install m25-biharmonic-stack for raw CFA)"

    order = np.argsort(fwhms)
    splits = np.array_split(order, k_strata)
    strata = np.stack([np.mean(raw_frames[idx], axis=0) for idx in splits], axis=0)
    print(f"Stage 1 complete: {n_raw} frames -> {k_strata} seeing strata ({stage1_note})")

    # Stage 2: Proper cross-power coaddition across the K = 4 strata
    coadd, info = cross_frc_proper_coadd(
        strata,
        n_angles="auto",
        tile_size="auto",
        phase_mode="none",
        return_qa=(qa_report is not None),
    )

    # Compare fine-band SNR vs. equal average of all 16 frames
    eq_all = np.mean(raw_frames, axis=0)
    kr = np.hypot(ky, kx)
    m_fine = (kr >= 0.12) & (kr <= 0.30)

    def _fine_snr(img_g: np.ndarray) -> float:
        Fc = rfft2(img_g - np.mean(img_g))
        Ft = rfft2(truth_rgb[1] - np.mean(truth_rgb[1]))
        num = float(np.sum(np.real(Fc[m_fine] * np.conj(Ft[m_fine]))))
        dc = float(np.sum(np.abs(Fc[m_fine]) ** 2))
        dt = float(np.sum(np.abs(Ft[m_fine]) ** 2))
        sig_p = max((num * num) / max(dt, 1e-30), 0.0)
        return float(np.sqrt(sig_p / max(dc - sig_p, 1e-30)))

    snr_eq = _fine_snr(eq_all[1])
    snr_2stage = _fine_snr(coadd[1])
    print(
        f"Stage 2 complete in {info['elapsed_s']}s: "
        f"Fine-band SNR = {snr_2stage:.3f} vs. equal {snr_eq:.3f} (+{(snr_2stage / snr_eq - 1.0) * 100.0:.1f}%)"
    )

    if qa_report is not None:
        generate_qa_report(info, qa_report, channel=1, title="Two-stage biharmonic + Cross-FRC demo (G channel)")
        print(f"Saved QA report -> {qa_report}")


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Two-stage m25-biharmonic-stack -> cross-frc-coadd example.")
    p.add_argument("strata", nargs="*", type=Path, help="Pre-built stratum FITS files (K >= 3).")
    p.add_argument("-o", "--output", type=Path, default=None, help="Output FITS path.")
    p.add_argument("--qa-report", type=Path, default=None, help="Optional QA report PNG/PDF path.")
    p.add_argument("--demo", action="store_true", help="Run the self-contained synthetic 2-stage demo.")
    args = p.parse_args(argv)

    if args.demo or not args.strata:
        run_synthetic_two_stage_demo(qa_report=args.qa_report)
        return 0

    if args.output is None:
        raise SystemExit("Provide `-o / --output` when combining stratum FITS files.")
    from astropy.io import fits

    coadd, info, header = cross_frc_proper_coadd_files(
        args.strata,
        tile_size="auto",
        n_angles="auto",
        return_qa=(args.qa_report is not None),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(data=coadd.astype(np.float32), header=header).writeto(args.output, overwrite=True)
    if args.qa_report is not None:
        generate_qa_report(info, args.qa_report)
    print(f"Saved two-stage proper coadd -> {args.output} ({info.get('elapsed_s', '?')}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
