"""Blind PSF-free proper coaddition via leave-one-out Fourier cross-power."""
from __future__ import annotations

from .core import (
    cross_frc_proper_coadd,
    cross_frc_proper_coadd_2d,
    estimate_frame_noise_sigma,
    estimate_stack_noise_sigmas,
)
from .preprocessing import (
    detect_valid_mask,
    fit_stack_backgrounds,
    reject_and_inpaint_stack,
    subtract_stack_backgrounds,
)
from .tiling import (
    cross_frc_proper_coadd_files,
    cross_frc_proper_coadd_tiled,
)

__version__ = "0.2.0-dev"

__all__ = [
    "__version__",
    "cross_frc_proper_coadd",
    "cross_frc_proper_coadd_2d",
    "cross_frc_proper_coadd_files",
    "cross_frc_proper_coadd_tiled",
    "detect_valid_mask",
    "estimate_frame_noise_sigma",
    "estimate_stack_noise_sigmas",
    "fit_stack_backgrounds",
    "reject_and_inpaint_stack",
    "subtract_stack_backgrounds",
]
