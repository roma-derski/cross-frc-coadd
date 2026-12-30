# cross-frc-coadd

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25722882.svg)](https://doi.org/10.5281/zenodo.25722882)

`cross-frc-coadd` implements **Blind PSF-Free Proper Coaddition via Leave-One-Out Fourier Cross-Power** for registered astronomical exposures. The frozen `v0.1.1` release on `main` accompanies the *Research Notes of the AAS* (*RNAAS*) manuscript in [`paper/ms_rnaas.tex`](paper/ms_rnaas.tex); the development line (`v0.4.0`) adds streaming isoplanatic tiling, seeing-aware outlier screening, complex cross-power phase alignment, automatic directional anisotropy selection, `--qa-report` diagnostic sheets, public NASA/IPAC ZTF and confocal fluorescence benchmarks, PyPI publishing workflows, and Siril 1.4+ integration.

## Overview

Optimal background-limited image coaddition (Zackay & Ofek 2017b) weights each frame's Fourier transform by $T_i P_i^*(\mathbf{k}) / \sigma_i^2$ and normalizes to preserve white background noise, but standard implementations require bright, isolated stars to measure per-frame zero points $T_i$ and point-spread functions (PSFs). `cross-frc-coadd` recovers the transfer weights non-parametrically directly from the image stack:

- **Zero additive noise-power bias:** Uses leave-one-out real Fourier cross-power against the remaining $N - 1$ frames instead of magnitude-squared Fourier Burst Accumulation ($|F_i|^p$).
- **Exact finite-$N$ debiasing:** Corrects $O(1/N)$ leave-one-out shrinkage down to $N = 3$ nights or strata.
- **Automatic directional anisotropy selection (`n_angles="auto"`):** Selects radial (`1`) or 6-wedge (`6`) transfer weighting automatically using an $N$-invariant Cross-FRC angular variance gate plus high-$k$ wedge-sufficiency check.
- **Dither-invariant noise estimation:** Computes $\sigma_i^2$ from $2\times2$-blocked, high-pass-filtered leave-one-out residuals on the quietest 45% of high-pass background pixels, eliminating $4\times$–$5\times$ sub-pixel dither-phase variance swings from single-frame $3\times3$ Laplacians.
- **Streaming isoplanatic tiling (`tile_size="auto"`):** Processes arbitrarily large FITS or `.npy` stacks in two streaming passes with global photometric, sky, and noise anchors, `next_fast_len` multi-threaded FFTs, and partition-of-unity raised-cosine (`w_A + w_B = 1`) tile blending.
- **Automatic masking and seeing-aware outlier screening:** Automatically masks non-finite pixels and border-connected zero strips, supports opt-in 2D sky polynomials (`--bg-order 1|2`), and provides opt-in gradient- and flux-conservation-protected pre-FFT outlier rejection (`--reject-sigma 4.5`) that removes satellite trails and cosmic rays without clipping sharp star cores under variable seeing.
- **Complex cross-power phase alignment and coma diagnostics (`--phase-mode`):** Recovers star-free sub-pixel shifts (`shift`, `0.020 px` RMS accuracy) and low-order odd Fourier coma/trefoil phase (`complex`) with smooth dead-zones so already-aligned, zero-coma stacks stay untouched. Every run reports the zero-noise-biased cubic odd-phase diagnostic `odd_phase_rms_rad_min_med_max`.

## Installation

Install the core package (NumPy and SciPy only):

```bash
pip install -e .
```

Install optional FITS I/O (`astropy`), figure plotting (`matplotlib`), benchmark dependencies (`Pillow`), and test tools (`pytest`):

```bash
pip install -e ".[dev]"
# Or install only benchmark dependencies:
pip install -e ".[benchmarks]"
```

## Quick start

### Python API

```python
import numpy as np
from cross_frc_coadd import cross_frc_proper_coadd, cross_frc_proper_coadd_files

# `cube` has shape (N, H, W) for grayscale or (N, C, H, W) for multi-channel data (N >= 3).
# Defaults: n_angles="auto", tile_size="auto", phase_mode="none".
coadd, info = cross_frc_proper_coadd(cube)

# Stream large FITS frames from disk with seeing-aware trail rejection and local sub-pixel alignment
coadd_fits, info_fits, header = cross_frc_proper_coadd_files(
    ["frame_01.fits", "frame_02.fits", "frame_03.fits", "frame_04.fits"],
    tile_size="auto",
    n_angles="auto",
    reject_sigma=4.5,
    phase_mode="shift",
    shift_scope="tile",
)
```

### Command-line interface

Combine aligned FITS frames (or a `.npy` stack):

```bash
# Default adaptive mode (auto anisotropy, auto tiling for images > 1024 px) with diagnostic QA sheet
cross-frc-coadd frame_*.fits -o coadd.fits --json coadd_meta.json --qa-report coadd_qa.png

# Seeing-aware outlier rejection + 2D linear sky alignment + sub-pixel Fourier shift alignment
cross-frc-coadd frame_*.fits -o coadd.fits --reject-sigma 4.5 --bg-order 1 --phase-mode shift

# Force classic v0.1.1 monolithic 1D or 2D behavior
cross-frc-coadd frame_*.fits -o coadd_1d.fits --tile-size 0 --n-angles 1
cross-frc-coadd frame_*.fits -o coadd_2d.fits --tile-size 0 --n-angles 6
```

| CLI option | Default | Description |
| :--- | :--- | :--- |
| `--n-angles` | `auto` | Angular wedges on $[0, \pi)$: `auto` (`6` when anisotropic with sufficient wedge bins, otherwise `1`), `1`, or `6`. |
| `--tile-size` | `auto` | Isoplanatic tile core size: `auto` (monolithic $\le 1024$ px, `1024` px above), `0` (monolithic), or integer $\ge 512$. |
| `--blend-mode` | `cosine` | Tile stitching: `cosine` (partition-of-unity $w_A + w_B = 1$) or `hard` (guard discard only). |
| `--bg-order` | `0` | Per-frame sky model: `0` (scalar 25th-percentile pedestal), `1` (2D plane), or `2` (2D quadratic). |
| `--reject-sigma` | `None` | Opt-in seeing-aware pre-FFT outlier rejection threshold in $\sigma$ units (recommended: `4.5`). |
| `--phase-mode` | `none` | Complex cross-power alignment: `none`, `shift` (star-free sub-pixel shifts), or `complex` (shift + cubic coma/trefoil). |
| `--shift-scope` | `tile` | Sub-pixel shift scope in tiled mode: `tile` (local shifts anchored to `median = 0`) or `global`. |
| `--qa-report` | `None` | Optional PNG/PDF path to render a 2×2 diagnostic QA sheet (requires `matplotlib`). |

## Reproducing the benchmarks and *RNAAS* figure

1. Run the full unit test suite (18 tests covering `v0.1.1`, Phase 1 tiling/preprocessing, Phase 2 complex phase/auto-anisotropy, and Phase 3 QA reports/integrations):
   ```bash
   pytest -v
   ```
2. Regenerate the *RNAAS* 5-regime synthetic ground-truth benchmark (`benchmarks/results/synthetic_oracle_metrics.json`):
   ```bash
   python benchmarks/synthetic_oracle_bench.py
   ```
3. Run the Phase 1 (tiling, seam fidelity, seeing-aware rejection, streaming memory) and Phase 2 (sub-pixel jitter, coma conjugation, tile distortion, auto-anisotropy, uneven $10\times$ multi-night) ablation suites:
   ```bash
   python benchmarks/04_phase1_tiling_and_rejection_bench.py
   python benchmarks/05_phase2_complex_phase_and_auto_aniso_bench.py
   ```
4. Run the public NASA/IPAC ZTF M51 archival benchmark (`40` real `zr` epochs, `20/20` split halves) and the public Allen Institute confocal fluorescence microscopy benchmark (requires `astropy` and `Pillow`):
   ```bash
   python benchmarks/06_public_ztf_m51_benchmark.py
   python benchmarks/07_public_microscopy_benchmark.py
   ```
5. Rebuild the *RNAAS* Figure 1 (`paper/fig1_cross_frc_coadd.{pdf,png}`), audit *RNAAS* compliance, or rebuild all four full-paper figures (`paper_pasp/fig1`–`fig4.{pdf,png}`):
   ```bash
   python benchmarks/build_rnaas_figure.py
   python paper/check_rnaas_wordcount.py
   python benchmarks/build_pasp_figures.py
   ```

### Summary of benchmark results

| Regime | Blind Cross-FRC result | Reference comparison |
| --- | --- | --- |
| Mixed seeing + extinction (`N = 40`) | `100.0%` of 2D Oracle Fine SNR (`2.643` vs. `2.643`) | `+43.3%` over equal; `0.9994` DC flux ratio (`+10.7%` bias for FWHM-only) |
| Low-SNR sweep (`0.5×` to `6×` noise) | `99.1%–99.9%` of 2D Oracle (1D); `97.3%–99.9%` (2D) | FBA collapses to `28.2%` (`3.8×` HF noise vs. equal) |
| 1D guiding trails (`30/40` trailed `6.5×2` px) | `97.4%` of 2D Oracle (`n_angles=6` / `auto`) | `+3.9%` Fine SNR and `+9.0%` Fine MTF over radial `n_angles=1` |
| Starless nebula (`0` stars) | `99.5%` of 2D Oracle (`Res_0.5`: `3.37 -> 2.78` px) | `+49.8%` over equal; `+33.3%` over inverse-variance |
| Small-$N$ and uneven $10\times$ multi-night (`N = 4, 6`) | `92.5%–100.7%` of Oracle (`DC = 0.987–0.988`) | Inverse-variance drops to `75.8%–76.7%` |
| Isoplanatic tiling (`1024×1024`, corner defocus) | `+33.3%` corner SNR over global (`0.038σ` seam diff) | `2.0×–2.4×` cleaner seams than hard tiling; `1.0003` overlap noise ratio |
| Sub-pixel jitter (`±1.1 px`, `phase_mode="shift"`) | `94.6%` (stars) / `95.2%` (starless) of Aligned Oracle | Lifts from `51.7%` / `73.0%` (`0.020 px` RMS shift error) |
| Comatic PSFs + $4\times$-noise null (`phase_mode="complex"`) | `95.4%` of Complex Oracle; `100.0%` on null control | Lifts from `81.6%` (`none`) and `91.8%` (`shift`) with zero noise inflation |
| Real sky: M33 `2×` CFA quartiles (`53/53`, tiled `auto`) | `CPS_6" = 1.260×`, `FRC_0.50 = 8.94″`, `FRC_0.143 = 5.81″` | Equal `9.18″ / 5.91″`; FWHM-only `9.78″`; LF noise `-0.1%` |
| Real sky: M33 `1×` per-frame (`53/53`, `auto` + `--reject-sigma 4.5`) | `CPS_8" = 1.568×`, `FRC_0.143 = 6.58″` (`-31.6%`) | Naive clipping collapses to `1.057×` / `9.61″`; FBA adds `+45.3%` HF noise |
| Real sky: M31 steady null control (`96/96`, `auto`) | Selects `n_angles=1` on R/G/B; HF noise `-2.2%`, `SNRg = 1.02` | FBA inflates HF noise by `+22.6%` |
| Public archive: NASA/IPAC ZTF M51 (`40` epochs, `20/20`) | `CPS_2.5" = 1.248×`, `W50" = 2.55″`, LF/HF `-40.8% / -41.2%` | Beats ZTF-header FWHM-ZO (`1.148×`, `2.68″`); naive clip widens stars to `2.80″`; FBA adds `+32.4%` HF noise |
| Cross-domain: Allen Institute `cells3d` confocal (`N = 24`) | `FineSNR = 5.49` (Z-defocus) / `5.90` (vibration + drift) | `3.46×` / `2.48×` equal; `2.09×` / `1.52×` FBA (`Pearson r = 0.942` / `0.959`) |

## Practitioner integrations and examples

- **Siril 1.4+ (`sirilpy`) integration:** [`integrations/siril/cross_frc_coadd_siril.py`](integrations/siril/cross_frc_coadd_siril.py) (see [`integrations/siril/README.md`](integrations/siril/README.md)).
- **Two-stage `m25-biharmonic-stack` -> `cross-frc-coadd` pipeline:** [`examples/two_stage_biharmonic_cross_frc.py`](examples/two_stage_biharmonic_cross_frc.py).

See [`ROADMAP.md`](ROADMAP.md) for Phase 4 (*PASP* manuscript and JOSS/PyPI release) plans, and [`CONTRIBUTING.md`](CONTRIBUTING.md) for bug reports, support, and development guidelines.

## Citation and Zenodo archive

Archived releases are preserved permanently on Zenodo:

- **v0.1.1 (RNAAS release):** [`10.5281/zenodo.25722882`](https://doi.org/10.5281/zenodo.25722882)
- **All versions (concept DOI):** [`10.5281/zenodo.25722881`](https://doi.org/10.5281/zenodo.25722881)

See [`CITATION.cff`](CITATION.cff) for structured citation metadata (author ORCID [`0009-0007-7127-8658`](https://orcid.org/0009-0007-7127-8658)).

## License

This project is released under the [MIT License](LICENSE).
