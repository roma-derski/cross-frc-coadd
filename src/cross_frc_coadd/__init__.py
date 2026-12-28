"""Blind PSF-free proper coaddition via leave-one-out Fourier cross-power."""
from __future__ import annotations

from .core import (
    cross_frc_proper_coadd,
    cross_frc_proper_coadd_2d,
    estimate_frame_noise_sigma,
    estimate_stack_noise_sigmas,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "cross_frc_proper_coadd",
    "cross_frc_proper_coadd_2d",
    "estimate_frame_noise_sigma",
    "estimate_stack_noise_sigmas",
]
