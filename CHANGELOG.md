# Changelog

All notable changes to `cross-frc-coadd` are documented in this file.

## [0.4.0] — 2026-12-30 (Phase 3: Public archival benchmarks, QA reports, and integrations)

### Added
- **Diagnostic QA report (`qa.py`, `--qa-report`):** Added `generate_qa_report` and `return_qa=True` across `core.py`, `tiling.py`, and `cli.py` to render compact 2×2 PNG/PDF QA sheets (frame photometry/noise/sharpness, radial OTF transfer weights and Cross-FRC cutoff, astrometric shifts and odd-phase coma RMS, and outlier rejection or spatial tile grids).
- **Public NASA/IPAC ZTF M51 benchmark (`benchmarks/06_public_ztf_m51_benchmark.py`):** Reproducible 40-epoch `zr` archival benchmark (`20/20` disjoint split halves, seeing `1.41"`–`3.92"`), demonstrating that blind Cross-FRC outperforms ZTF header-guided `SEEING + MAGZP` Zackay & Ofek (`W50" = 2.55"` vs. `2.68"`, `CPS_2.5" = 1.248` vs. `1.148`, `LF/HF = -40.8% / -41.2%`) and validating seeing-aware vs. naive clipping on real survey data (`benchmarks/results/public_ztf_m51_metrics.json`).
- **Public cross-domain fluorescence microscopy benchmark (`benchmarks/07_public_microscopy_benchmark.py`):** Reproducible benchmark on the CC-0 Allen Institute `cells3d.tif` confocal Z-stack showing `3.46×` equal (`2.09×` FBA) fine-band SNR under real optical Z-defocus and `5.905` (`2.48×` equal, `1.52×` FBA) under 1D stage vibration and sub-pixel drift (`benchmarks/results/public_microscopy_metrics.json`).
- **Packaging and practitioner integrations:** Added PyPI Trusted Publishing (`.github/workflows/publish.yml`), build/twine CI validation (`.github/workflows/ci.yml`), Siril 1.4+ `sirilpy` integration (`integrations/siril/cross_frc_coadd_siril.py`), and a two-stage `m25-biharmonic-stack` -> `cross-frc-coadd` example (`examples/two_stage_biharmonic_cross_frc.py`).
- **Unit tests:** Added `tests/test_phase3_qa_and_integrations.py`.

## [0.3.0] — 2026-12-30 (Consolidated Phases 1 and 2 on `develop`)

### Added
- **Complex cross-power phase alignment and odd-phase diagnostics (`phase.py`):**
  - Star-free sub-pixel shift estimation (`estimate_subpixel_shifts`, `0.020 px` RMS accuracy) and reflect-padded unit-modulus Fourier shifting (`apply_fourier_shifts_spatial`, `pad_px=16`) via `--phase-mode shift`, with a `max >= 0.15 px` or `median >= 0.08 px` dead-zone.
  - 6-parameter Zernike-orthogonalized odd Fourier phase model (`estimate_odd_phase_model`) for primary coma and trefoil conjugation via `--phase-mode complex` with a smooth `0.025–0.040 rad` cubic dead-zone, plus always-on `odd_phase_rms_rad_min_med_max` diagnostics on every run.
  - Per-tile local shift estimation (`--shift-scope tile`, default) vs. global shift mode (`--shift-scope global`).
- **Automatic directional anisotropy selection (`detect_anisotropy_n_angles`):**
  - `--n-angles auto` is the new default, calibrated across synthetic and real CFA-correlated sky data (`chi2_thresh=2.2`, `z_thresh=35.0`, `rms_ang_thresh=0.22`, `min_good_bins=10`, and `r_hi_6 >= 0.85 * r_hi_1`).
- **Benchmarks and tests:** Added `benchmarks/05_phase2_complex_phase_and_auto_aniso_bench.py`, `benchmarks/phase2_ablation_metrics.json`, and `tests/test_phase2_complex_phase_and_auto_aniso.py`.

## [0.2.0] — 2026-12-30 (Phase 1: Isoplanatic tiling and preprocessing)

### Added
- **Streaming isoplanatic tiling (`tiling.py`):** Two-pass disk-streaming engine (`cross_frc_proper_coadd_files`, `cross_frc_proper_coadd_tiled`) with global sky, noise, and throughput anchors, `next_fast_len` multi-threaded FFTs (`workers=-1`), `tile_size="auto"` (`0` for `<= 1024 px`, `1024` above), and partition-of-unity raised-cosine (`w_A + w_B = 1`) blending locked as default.
- **Masking and opt-in preprocessing (`preprocessing.py`):** Automatic non-finite and border-connected zero-strip masking, opt-in 2D sky polynomials (`--bg-order 0|1|2`), and opt-in seeing-aware pre-FFT outlier rejection (`--reject-sigma`, `--reject-grad-scale`) with `5×5` contrast and `7×7` flux-conservation protection.
- **Benchmarks, tests, and roadmap:** Added `benchmarks/04_phase1_tiling_and_rejection_bench.py`, `benchmarks/phase1_ablation_metrics.json`, `tests/test_phase1_tiling_and_preprocessing.py`, and `ROADMAP.md`.

## [0.1.1] — 2026-12-29 (*RNAAS* release on `main`)

- Published Zenodo archive [`10.5281/zenodo.25722882`](https://doi.org/10.5281/zenodo.25722882) (concept DOI `10.5281/zenodo.25722881`).
- Finalized `aastex631` *RNAAS* manuscript (`paper/ms_rnaas.tex`), `CITATION.cff`, 5-regime synthetic ground-truth benchmark, and archived real-sky M33/M31 split-half validation.

## [0.1.0] — 2026-12-28

- Initial release of `cross-frc-coadd`: leave-one-out real Fourier cross-power proper coaddition (`n_angles=1|6`), exact finite-$N$ debiasing (`N >= 3`), dither-invariant $2\times2$-blocked leave-one-out temporal-residual noise estimator, and CLI.
