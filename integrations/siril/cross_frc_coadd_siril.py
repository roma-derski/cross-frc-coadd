"""Siril 1.4+ Python integration script for `cross-frc-coadd`.

Runs blind PSF-free proper coaddition directly on the currently loaded registered
sequence inside Siril 1.4+ (via `sirilpy`) and pushes the white-noise proper coadd
back into Siril's active image view, optionally saving a diagnostic `--qa-report` PNG.

Also supports standalone command-line execution against any registered FITS sequence
(`python cross_frc_coadd_siril.py r_light_*.fit -o coadd.fits --qa-report qa.png`).

Requirements inside Siril 1.4+:
  pip install cross-frc-coadd
  # Optional for QA PNG plots:
  pip install cross-frc-coadd[plot]
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import numpy as np

from cross_frc_coadd import (
    cross_frc_proper_coadd,
    cross_frc_proper_coadd_files,
    generate_qa_report,
)


def _run_inside_siril(
    n_angles: str = "auto",
    tile_size: str = "auto",
    bg_order: int = 0,
    reject_sigma: Optional[float] = 4.5,
    phase_mode: str = "none",
    qa_report: Optional[Path] = None,
) -> int:
    import sirilpy as s

    siril = s.SirilInterface()
    if not siril.connect():
        raise RuntimeError("Could not connect to a running Siril 1.4+ instance.")

    siril.log("cross-frc-coadd: reading active registered sequence...", color=s.LogColor.GREEN)
    seq = siril.get_seq()
    if seq is None or getattr(seq, "number", 0) < 3:
        siril.log("cross-frc-coadd requires a loaded registered sequence with at least 3 frames.", color=s.LogColor.RED)
        return 1

    n_frames = int(seq.number)
    frames: List[np.ndarray] = []
    was_uint16 = False
    for idx in range(n_frames):
        # Skip unselected frames if Siril exposes frame selection flags
        if hasattr(seq, "imgparam") and idx < len(seq.imgparam):
            if not getattr(seq.imgparam[idx], "incl", True):
                continue
        arr = siril.get_seq_frame_pixeldata(idx)
        if arr is None:
            continue
        if arr.dtype == np.uint16:
            was_uint16 = True
            arr_f = arr.astype(np.float32) / 65535.0
        else:
            arr_f = np.asarray(arr, dtype=np.float32)
        frames.append(arr_f)

    if len(frames) < 3:
        siril.log(f"Only {len(frames)} included frames available (need >= 3).", color=s.LogColor.RED)
        return 1

    cube = np.stack(frames, axis=0)
    siril.log(
        f"Running cross-frc-coadd on {cube.shape[0]} frames (shape={cube.shape[1:]}, "
        f"n_angles={n_angles}, tile_size={tile_size}, reject_sigma={reject_sigma}, phase_mode={phase_mode})..."
    )

    n_ang_arg = "auto" if str(n_angles).lower() == "auto" else int(n_angles)
    tile_arg = "auto" if str(tile_size).lower() == "auto" else int(tile_size)
    want_qa = qa_report is not None

    coadd, info = cross_frc_proper_coadd(
        cube,
        n_angles=n_ang_arg,
        tile_size=tile_arg,
        bg_order=bg_order,
        reject_sigma=reject_sigma,
        phase_mode=phase_mode,
        return_qa=want_qa,
    )

    if qa_report is not None:
        try:
            generate_qa_report(info, qa_report, title=f"Siril sequence '{getattr(seq, 'name', 'seq')}' — QA report")
            siril.log(f"Saved QA report to {qa_report}", color=s.LogColor.GREEN)
        except ImportError as exc:
            siril.log(f"Skipped QA report ({exc})", color=s.LogColor.SALMON)

    with siril.image_lock():
        siril.undo_save_state("cross-frc-coadd proper stack")
        out_arr = np.clip(coadd * 65535.0, 0.0, 65535.0).astype(np.uint16) if was_uint16 else coadd.astype(np.float32)
        siril.set_image_pixeldata(out_arr)

    siril.log(
        f"cross-frc-coadd complete in {info.get('elapsed_s', '?')}s (n_frames={info.get('n_frames')}).",
        color=s.LogColor.GREEN,
    )
    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Siril 1.4+ integration for blind PSF-free proper coaddition (`cross-frc-coadd`)."
    )
    p.add_argument("inputs", nargs="*", type=Path, help="Optional FITS files for standalone CLI mode (omit inside Siril).")
    p.add_argument("-o", "--output", type=Path, default=None, help="Output FITS path (standalone CLI mode).")
    p.add_argument("--n-angles", type=str, default="auto", help="Angular wedges: 'auto' (default), 1, or 6.")
    p.add_argument("--tile-size", type=str, default="auto", help="Isoplanatic tile size: 'auto' (default), 0, or >= 512.")
    p.add_argument("--bg-order", type=int, choices=(0, 1, 2), default=0, help="Sky background polynomial order (default: 0).")
    p.add_argument("--reject-sigma", type=float, default=4.5, help="Seeing-aware outlier rejection sigma (use 0 to disable).")
    p.add_argument("--phase-mode", type=str, choices=("none", "shift", "complex"), default="none", help="Phase mode.")
    p.add_argument("--qa-report", type=Path, default=None, help="Optional diagnostic QA report PNG/PDF path.")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    rej = None if (args.reject_sigma is not None and args.reject_sigma <= 0.0) else args.reject_sigma

    if not args.inputs:
        return _run_inside_siril(
            n_angles=args.n_angles,
            tile_size=args.tile_size,
            bg_order=args.bg_order,
            reject_sigma=rej,
            phase_mode=args.phase_mode,
            qa_report=args.qa_report,
        )

    if args.output is None:
        raise SystemExit("Specify `-o / --output` when running standalone against FITS files.")

    from astropy.io import fits

    n_ang_arg = "auto" if args.n_angles.lower() == "auto" else int(args.n_angles)
    tile_arg = "auto" if args.tile_size.lower() == "auto" else int(args.tile_size)
    coadd, info, header = cross_frc_proper_coadd_files(
        args.inputs,
        tile_size=tile_arg,
        n_angles=n_ang_arg,
        bg_order=args.bg_order,
        reject_sigma=rej,
        phase_mode=args.phase_mode,
        return_qa=(args.qa_report is not None),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(data=coadd.astype(np.float32), header=header).writeto(args.output, overwrite=True)
    if args.qa_report is not None:
        generate_qa_report(info, args.qa_report)
    print(f"Saved proper coadd -> {args.output} ({info.get('elapsed_s', '?')}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
