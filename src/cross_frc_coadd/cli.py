"""Command-line interface for blind Cross-Power Proper Coaddition (`cross-frc-coadd`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

import numpy as np

from .tiling import cross_frc_proper_coadd_files


def _save_output(out_path: Path, data: np.ndarray, header: Optional[object]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".npy":
        np.save(out_path, data.astype(np.float32))
        return
    try:
        from astropy.io import fits
    except ImportError as exc:
        raise SystemExit("Install optional FITS support with `pip install cross-frc-coadd[fits]`.") from exc

    hdu = fits.PrimaryHDU(data=data.astype(np.float32), header=header)
    hdu.writeto(out_path, overwrite=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cross-frc-coadd",
        description="Blind PSF-free proper coaddition via leave-one-out Fourier cross-power.",
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Input aligned FITS/.npy frames (N >= 3) or a single (N, H, W)/(N, C, H, W) .npy cube.",
    )
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output FITS or .npy path.")
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON path to save diagnostic metadata.")
    parser.add_argument(
        "--n-angles",
        type=str,
        default="auto",
        help="Angular wedges on [0, pi): 'auto' [default: 6 if anisotropic + sufficient bins else 1], 1, or 6.",
    )
    parser.add_argument("--n-iter", type=int, default=3, help="Fixed-point refinement iterations (default: 3).")
    parser.add_argument(
        "--frc-floor",
        type=float,
        default=0.03,
        help="Minimum median leave-one-out Cross-FRC defining the signal band (default: 0.03).",
    )
    parser.add_argument(
        "--bg-order",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help="Per-frame sky background order: 0 = scalar 25th-pct pedestal (default), 1 = 2D plane, 2 = 2D quadratic.",
    )
    parser.add_argument(
        "--reject-sigma",
        type=float,
        default=None,
        help="Opt-in seeing-aware pre-FFT outlier rejection threshold in sigma units (for example, 4.5).",
    )
    parser.add_argument(
        "--reject-grad-scale",
        type=float,
        default=0.5,
        help="Local 5x5 contrast protection scale for --reject-sigma (default: 0.5).",
    )
    parser.add_argument(
        "--no-mask-zero-borders",
        action="store_true",
        help="Disable automatic masking of border-connected exact-zero dither strips.",
    )
    parser.add_argument(
        "--phase-mode",
        type=str,
        choices=("none", "shift", "complex"),
        default="none",
        help="Complex cross-power phase alignment: 'none' (real only), 'shift' (sub-pixel shift), or 'complex' (shift + cubic coma/trefoil).",
    )
    parser.add_argument(
        "--shift-scope",
        type=str,
        choices=("tile", "global"),
        default="tile",
        help="Sub-pixel shift estimation scope in tiled mode: 'tile' (local anchored to median=0) or 'global'.",
    )
    parser.add_argument(
        "--max-shift",
        type=float,
        default=8.0,
        help="Maximum shift search radius in pixels for --phase-mode shift/complex (default: 8.0).",
    )
    parser.add_argument(
        "--tile-size",
        type=str,
        default="auto",
        help="Isoplanatic tile core size in pixels ('auto' [default: monolithic <=1024 px, 1024 px above], 0 = monolithic, or integer >= 512).",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=128,
        help="Interior overlap width in pixels for cosine tile blending (default: 128).",
    )
    parser.add_argument(
        "--guard-px",
        type=int,
        default=48,
        help="Outer FFT discard margin per tile in pixels (default: 48).",
    )
    parser.add_argument(
        "--blend-mode",
        type=str,
        choices=("cosine", "hard"),
        default="cosine",
        help="Tile stitching mode: 'cosine' (raised-cosine w_A+w_B=1) or 'hard' (discard margin only).",
    )
    parser.add_argument(
        "--qa-report",
        type=Path,
        default=None,
        help="Optional PNG/PDF path to render a 2x2 diagnostic QA sheet (requires matplotlib).",
    )
    parser.add_argument(
        "--no-pedestal",
        action="store_true",
        help="Do not restore the median sky pedestal/background model to the coadded output.",
    )
    return parser


def _strip_qa(obj: object) -> object:
    if isinstance(obj, dict):
        return {k: _strip_qa(v) for k, v in obj.items() if k != "qa"}
    return obj


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    tile_arg = "auto" if args.tile_size.lower() == "auto" else int(args.tile_size)
    n_angles_arg = "auto" if args.n_angles.lower() == "auto" else int(args.n_angles)
    want_qa = args.qa_report is not None
    coadd, info, header = cross_frc_proper_coadd_files(
        args.inputs,
        tile_size=tile_arg,
        overlap=args.overlap,
        guard_px=args.guard_px,
        blend_mode=args.blend_mode,
        n_angles=n_angles_arg,
        n_iter_refine=args.n_iter,
        frc_floor=args.frc_floor,
        preserve_pedestal=not args.no_pedestal,
        bg_order=args.bg_order,
        reject_sigma=args.reject_sigma,
        reject_grad_scale=args.reject_grad_scale,
        mask_zero_borders=not args.no_mask_zero_borders,
        phase_mode=args.phase_mode,
        shift_scope=args.shift_scope,
        max_shift=args.max_shift,
        return_qa=want_qa,
    )
    _save_output(args.output, coadd, header)
    if args.qa_report is not None:
        from .qa import generate_qa_report

        generate_qa_report(info, args.qa_report)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(_strip_qa(info), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
