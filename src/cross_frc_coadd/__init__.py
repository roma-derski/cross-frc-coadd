"""Blind PSF-free proper coaddition via leave-one-out Fourier cross-power."""
from __future__ import annotations

from .core import (
    cross_frc_proper_coadd,
    cross_frc_proper_coadd_2d,
    estimate_frame_noise_sigma,
    estimate_stack_noise_sigmas,
)
from .phase import (
    apply_fourier_shifts_spatial,
    apply_fourier_shifts_spec,
    detect_anisotropy_n_angles,
    estimate_odd_phase_model,
    estimate_subpixel_shifts,
)
from .preprocessing import (
    detect_valid_mask,
    fit_stack_backgrounds,
    reject_and_inpaint_stack,
    subtract_stack_backgrounds,
)
from .qa import generate_qa_report
from .tiling import (
    cross_frc_proper_coadd_files,
    cross_frc_proper_coadd_tiled,
)

__version__ = "0.4.0"

__all__ = [
    "__version__",
    "apply_fourier_shifts_spatial",
    "apply_fourier_shifts_spec",
    "cross_frc_proper_coadd",
    "cross_frc_proper_coadd_2d",
    "cross_frc_proper_coadd_files",
    "cross_frc_proper_coadd_tiled",
    "detect_anisotropy_n_angles",
    "detect_valid_mask",
    "estimate_frame_noise_sigma",
    "estimate_odd_phase_model",
    "estimate_stack_noise_sigmas",
    "estimate_subpixel_shifts",
    "fit_stack_backgrounds",
    "generate_qa_report",
    "reject_and_inpaint_stack",
    "subtract_stack_backgrounds",
]
