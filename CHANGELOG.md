# Changelog

All notable changes to `cross-frc-coadd` are documented in this file.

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
