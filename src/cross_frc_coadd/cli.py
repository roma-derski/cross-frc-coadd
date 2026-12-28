"""Command-line interface for blind Cross-Power Proper Coaddition (`cross-frc-coadd`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .core import cross_frc_proper_coadd


def _load_stack(paths: List[Path]) -> Tuple[np.ndarray, Optional[object]]:
    """Load either a single `.npy` cube or a list of aligned FITS/`.npy` frames."""
    if len(paths) == 1 and paths[0].suffix.lower() == ".npy":
        return np.load(paths[0]).astype(np.float32), None

    if all(p.suffix.lower() == ".npy" for p in paths):
        frames = [np.load(p).astype(np.float32) for p in paths]
        return np.stack(frames, axis=0), None

    try:
        from astropy.io import fits
    except ImportError as exc:
        raise SystemExit("Install optional FITS support with `pip install cross-frc-coadd[fits]`.") from exc

    frames = []
    header = None
    for idx, p in enumerate(paths):
        with fits.open(p) as hdul:
            data = np.asarray(hdul[0].data, dtype=np.float32)
            if idx == 0:
                header = hdul[0].header.copy()
        frames.append(data)
    return np.stack(frames, axis=0), header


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
    parser.add_argument(
        "--n-angles",
        type=int,
        default=1,
        help="Number of periodic angular wedges on [0, pi) (1 = isotropic radial; 6 = 2D directional).",
    )
    parser.add_argument("--n-iter", type=int, default=3, help="Fixed-point refinement iterations (default: 3).")
    parser.add_argument(
        "--frc-floor",
        type=float,
        default=0.03,
        help="Minimum median leave-one-out Cross-FRC defining the signal band (default: 0.03).",
    )
    parser.add_argument(
        "--no-pedestal",
        action="store_true",
        help="Do not restore the median sky pedestal to the coadded output.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cube, header = _load_stack(args.inputs)
    coadd, info = cross_frc_proper_coadd(
        cube,
        n_angles=args.n_angles,
        n_iter_refine=args.n_iter,
        frc_floor=args.frc_floor,
        preserve_pedestal=not args.no_pedestal,
    )
    _save_output(args.output, coadd, header)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
