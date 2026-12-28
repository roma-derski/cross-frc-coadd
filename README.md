# cross-frc-coadd

`cross-frc-coadd` implements **Blind PSF-Free Proper Coaddition via Leave-One-Out Fourier Cross-Power** for registered astronomical exposures. It accompanies the *Research Notes of the AAS* (*RNAAS*) manuscript in [`paper/ms_rnaas.tex`](paper/ms_rnaas.tex).

## Overview

Optimal background-limited image coaddition (Zackay & Ofek 2017b) weights each frame's Fourier transform by $T_i P_i^*(\mathbf{k}) / \sigma_i^2$ and normalizes to preserve white background noise, but standard implementations require bright, isolated stars to measure per-frame zero points $T_i$ and point-spread functions (PSFs). `cross-frc-coadd` recovers the transfer weights non-parametrically directly from the image stack:

- **Zero additive noise-power bias:** Uses leave-one-out real Fourier cross-power against the remaining $N - 1$ frames instead of magnitude-squared Fourier Burst Accumulation ($|F_i|^p$).
- **Exact finite-$N$ debiasing:** Corrects $O(1/N)$ leave-one-out shrinkage down to $N = 3$ nights or strata.
- **Isotropic (`n_angles=1`) and directional (`n_angles=6`) modes:** Captures 2D anisotropic optical transfer functions (OTFs) to recover sharp cross-axis detail from 1D guiding trails.
- **Dither-invariant noise estimation:** Computes $\sigma_i^2$ from $2\times2$-blocked, high-pass-filtered leave-one-out residuals on the quietest 45% of high-pass background pixels, eliminating $4\times$–$5\times$ sub-pixel dither-phase variance swings from single-frame $3\times3$ Laplacians.
- **White output noise and median-frame photometry:** Applies Zackay & Ofek (2017b) normalization with low-frequency throughput anchored to unit median.

## Installation

Install the core package (NumPy and SciPy only):

```bash
pip install -e .
```

Install optional FITS I/O (`astropy`), figure plotting (`matplotlib`), and test dependencies (`pytest`):

```bash
pip install -e ".[dev]"
```

## Quick start

### Python API

```python
import numpy as np
from cross_frc_coadd import cross_frc_proper_coadd

# `cube` has shape (N, H, W) for grayscale or (N, C, H, W) for multi-channel data (N >= 3)
coadd, info = cross_frc_proper_coadd(cube, n_angles=1)

# Use 6 periodic wedges for stacks containing directional 1D guiding trails
coadd_2d, info_2d = cross_frc_proper_coadd(cube, n_angles=6)
```

### Command-line interface

Combine aligned FITS frames (or a `.npy` stack):

```bash
cross-frc-coadd frame_*.fits -o coadd.fits --n-angles 1
cross-frc-coadd frame_*.fits -o coadd_2d.fits --n-angles 6
```

## Reproducing the manuscript benchmarks and figure

The repository includes the standalone 5-regime synthetic ground-truth benchmark, the archived real-sky M33/M31 split-half metrics, the figure builder, and the *RNAAS* manuscript bundle:

1. Run the unit tests:
   ```bash
   pytest -v
   ```
2. Regenerate the 5-regime synthetic ground-truth benchmark (`benchmarks/results/synthetic_oracle_metrics.json` and `synthetic_plot_arrays.npz`):
   ```bash
   python benchmarks/synthetic_oracle_bench.py
   ```
3. Rebuild Figure 1 (`paper/fig1_cross_frc_coadd.pdf` and `paper/fig1_cross_frc_coadd.png`) from the archived synthetic and real-sky benchmark results:
   ```bash
   python benchmarks/build_rnaas_figure.py
   ```
4. Audit *RNAAS* word-count and visual-element compliance:
   ```bash
   python paper/check_rnaas_wordcount.py
   ```

| Regime | Blind Cross-FRC result | Reference comparison |
| --- | --- | --- |
| Mixed seeing + extinction (`N = 40`) | `100.0%` of 2D Oracle Fine SNR (`2.643` vs. `2.643`) | `+43.3%` over equal; `0.9994` DC flux ratio (`+10.7%` bias for FWHM-only) |
| Low-SNR sweep (`0.5×` to `6×` noise) | `99.1%–99.9%` of 2D Oracle (1D); `97.3%–99.9%` (2D) | FBA collapses to `28.2%` (`3.8×` HF noise vs. equal) |
| 1D guiding trails (`30/40` trailed `6.5×2` px) | `97.4%` of 2D Oracle (`n_angles=6`) | `+3.9%` Fine SNR and `+9.0%` Fine MTF over radial `n_angles=1` |
| Starless nebula (`0` stars) | `99.5%` of 2D Oracle (`Res_0.5`: `3.37 -> 2.78` px) | `+49.8%` over equal; `+33.3%` over inverse-variance |
| Small-$N$ multi-night (`N = 4`) | `92.6%` of 2D Oracle | `+25.3%` over equal |
| Real sky: M33 `2×` CFA quartiles (`53/53`) | `CPS_6" = 1.217×`, `FRC_0.50 = 8.94″` | `3.25×` over FWHM-only (`0.375×`, `9.78″`); equal `9.18″` |
| Real sky: M33 `1×` per-frame (`53/53`, 2D) | `CPS_8" = 1.556×`, `FRC_0.143 = 6.58″` (`-31.6%`) | LF/HF noise `+0.1% / +2.8%` vs. FBA `+45.3%` HF |
| Real sky: M31 steady null control (`96/96`) | LF `0.0%`, HF `-1.6%` | FBA inflates HF noise by `+22.6%` |

## Archiving a release on GitHub and Zenodo

To mint a permanent Zenodo DOI before *RNAAS* submission:

1. Create the public GitHub repository `https://github.com/roma-derski/cross-frc-coadd` and push this folder (`git init -b main && git add . && git commit -m "Initial v0.1.0 release" && git push -u origin main`).
2. Sign in to [Zenodo](https://zenodo.org) with your GitHub account, enable archiving for `roma-derski/cross-frc-coadd` under **GitHub** settings, and optionally link your ORCID iD in both Zenodo and `CITATION.cff`.
3. Create GitHub release `v0.1.0` (tag `v0.1.0`). Zenodo reads `.zenodo.json` and `CITATION.cff` automatically and mints a permanent DOI.
4. Add the minted Zenodo DOI to `CITATION.cff` and `paper/ms_rnaas.tex` (for example, inside `\software{...}`).

## License

This project is released under the [MIT License](LICENSE).
