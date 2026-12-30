---
title: 'cross-frc-coadd: Blind PSF-Free Proper Coaddition via Leave-One-Out Fourier Cross-Power'
tags:
  - Python
  - astronomy
  - image coaddition
  - optical transfer function
  - Fourier ring correlation
  - microscopy
authors:
  - name: Roman Malizderskyi
    orcid: 0009-0007-7127-8658
    affiliation: 1
affiliations:
  - name: Independent Researcher, Larochette, Luxembourg
    index: 1
date: 30 December 2026
bibliography: paper.bib
---

# Summary

`cross-frc-coadd` is a lightweight Python package and command-line tool for blind, star-free proper coaddition of registered astronomical and scientific image stacks. Implementing the background-noise-limited optimal coaddition theorem of @Zackay2017b without requiring bright isolated stars or parametric point-spread function (PSF) fitting, `cross-frc-coadd` estimates per-frame throughput, background noise variance, directional two-dimensional optical transfer function (OTF) weights, sub-pixel astrometric shifts, and low-order odd-phase coma diagnostics directly from leave-one-out Fourier cross-power. Its core engine requires only NumPy and SciPy, scales to multi-gigabyte wide-field FITS stacks via two-pass disk-streaming isoplanatic tiling, and ships with diagnostic quality-assurance plots (`--qa-report`) and a Siril 1.4+ integration script.

# Statement of need

Combining multi-epoch exposures taken under variable seeing, atmospheric transparency, focus drift, tracking errors, and sky brightness is a foundational step in optical astronomy and low-signal-to-noise (SNR) imaging. Unweighted or inverse-variance averages dilute sharp exposures with blurred frames, whereas frame-rejection cuts sacrifice low-frequency photon depth. Optimal Fourier proper coaddition [@Zackay2017a; @Zackay2017b] preserves both full low-frequency depth and maximal high-frequency resolution with uncorrelated white output noise, but standard pipelines depend on accurate per-frame stellar PSF models and photometric zero points. Those models fail or incur bias in starless emission nebulae, crowded galaxy cores, narrowband exposures with few bright stars, wide-field systems with spatially varying corner aberrations, and non-astronomical domains such as fluorescence microscopy.

Existing star-free frequency-domain alternatives such as Fourier Burst Accumulation [FBA; @Delbracio2015] weight exposures using single-frame Fourier magnitudes ($|\tilde{I}_i|^p$). Because auto-power spectra contain an additive noise floor, FBA systematically over-weights the noisiest exposures at low SNR, inflating high-frequency background noise by $20\%$--$380\%$ in realistic astronomical stacks. `cross-frc-coadd` solves this problem by replacing auto-power with unbiased leave-one-out real Fourier cross-power [@Saxton1982; @vanHeel2005; @Grant2015], achieving near-Oracle proper coaddition completely blindly.

# State of the field

Widely used astronomical stacking packages—including Drizzle [@Fruchter2002], SWarp [@Bertin2002], and IMCOM [@Rowe2011]—excel at geometric resampling and scalar inverse-variance or median coaddition, while survey pipelines such as the Zwicky Transient Facility [ZTF; @Masci2019] rely on per-epoch PSF photometry catalogs for seeing-weighted stacks. `cross-frc-coadd` complements these tools by providing a drop-in, post-registration proper coaddition stage that requires no external PSF catalog and no machine-learning priors.

# Software design and features

`cross-frc-coadd` is structured into five focused modules under `src/cross_frc_coadd/`:

- **Core cross-power solver (`core.py`):** Computes unbiased leave-one-out cross-power weights with exact finite-$N$ shrinkage debiasing down to $N = 3$ frames, median-anchored low-$k$ photometric zero points, and a dither-phase-invariant $2\times2$-blocked leave-one-out temporal-residual noise estimator that eliminates the $5.1\times$ sub-pixel phase variance bias of single-frame $3\times3$ Laplacians.
- **Streaming isoplanatic tiling (`tiling.py`):** Streams arbitrarily large FITS or `.npy` stacks from disk in two passes using global photometric, sky, and noise anchors, `scipy.fft.next_fast_len` multi-threaded FFTs, and partition-of-unity raised-cosine ($w_A + w_B = 1$) tile blending that preserves white noise across correlated overlaps.
- **Masking and seeing-aware preprocessing (`preprocessing.py`):** Automatically masks non-finite pixels and border-connected zero strips, supports opt-in 2D sky polynomials (`--bg-order 1|2`), and implements seeing-aware pre-FFT outlier rejection (`--reject-sigma 4.5`) combining $5\times5$ local contrast protection with $7\times7$ flux conservation so trails and cosmic rays are removed without clipping sharp star cores under variable seeing.
- **Complex phase alignment and automatic anisotropy (`phase.py`):** Provides opt-in star-free sub-pixel Fourier shift alignment (`--phase-mode shift`, $0.020\,\mathrm{px}$ RMS error), 6-parameter Zernike-orthogonalized cubic odd-phase (coma and trefoil) conjugation (`--phase-mode complex`) with smooth dead-zones, always-on coma diagnostics, and an $N$-invariant automatic anisotropy gate (`--n-angles auto`, default).
- **Diagnostics and practitioner integrations (`qa.py`, `cli.py`, `integrations/siril/`):** Generates compact $2\times2$ PNG/PDF diagnostic sheets via `--qa-report`, includes a Siril 1.4+ `sirilpy` script for interactive amateur and research workflows, and ships with a two-stage example chaining super-resolved Bayer reconstruction into `cross-frc-coadd`.

# Validation and impact

`cross-frc-coadd` ships with 18 unit tests and seven reproducible benchmark scripts covering controlled synthetic Oracle regimes, public NASA/IPAC ZTF archival imaging, wide-field multi-focus astrophotography, and confocal fluorescence microscopy:

- **Synthetic Oracle benchmarks:** Achieves $92.5\%$--$100.7\%$ of the exact 2D Oracle Zackay \& Ofek fine-band SNR across mixed seeing and extinction ($100.0\%$), low-SNR sweeps up to $6\times$ noise ($99.1\%$ vs.\ FBA $28.2\%$), 1D guiding trails ($97.4\%$), starless nebulae ($99.5\%$), uneven $10\times$ multi-night stacks ($92.5\%$--$100.7\%$), $\pm 1.1\,\mathrm{px}$ jitter ($94.6\%$--$95.2\%$), and comatic PSFs ($95.4\%$, $100.0\%$ on high-noise symmetric null controls).
- **Public NASA/IPAC ZTF M51 benchmark (`40` *zr* epochs, `20/20` split halves):** Blind `cross-frc-coadd` outperforms ZTF's own `SEEING`+`MAGZP` header-guided Zackay \& Ofek stack ($\mathrm{CPS}_{2.5''} = 1.248\times$ vs.\ $1.148\times$, star $W_{50} = 2.55''$ vs.\ $2.68''$, sky noise $-40.8\%/-41.2\%$ vs.\ FBA $+32.4\%$) while recovering zero points ($\rho = 0.865$) and seeing ($\rho = 0.841$) blindly.
- **Cross-domain fluorescence microscopy (`cells3d`, CC-0 Allen Institute):** Reaches $3.46\times$ equal ($2.09\times$ FBA) fine-band SNR under real optical $Z$-defocus and $2.48\times$ equal ($1.52\times$ FBA) under 1D stage vibration and drift [@Koho2019; @vanderWalt2014].

# AI usage disclosure

Large-language-model coding assistants were used as interactive pair-programming and editing tools during software engineering, unit-test scaffolding, benchmark scripting, and manuscript drafting. The author designed the core mathematical formulation and experimental validations, executed all tests and benchmarks locally, and audited and verified all code, equations, figures, and reported metrics.

# References
