# Development roadmap (`cross-frc-coadd` v0.2 -> v1.0)

This roadmap tracks post-*RNAAS* development toward a full peer-reviewed methods paper (*PASP* / *Astronomy & Computing* / *AJ*) and broad production adoption. It reflects empirical findings from Phase 1 synthetic and real-sky M31/M33 validation.

## Phase 1 (`v0.2.0`) — Complete (consolidated on `develop`)

- **Streaming isoplanatic tiling (`tiling.py`):** Two-pass disk-streaming engine (`cross_frc_proper_coadd_files`, `cross_frc_proper_coadd_tiled`) with global sky, noise, and throughput anchors, `next_fast_len` multi-threaded FFTs (`workers=-1`), `tile_size="auto"` (`0` for `<= 1024 px`, `1024` above), and partition-of-unity raised-cosine (`w_A + w_B = 1`) blending locked as default.
- **Automatic masking and opt-in preprocessing (`preprocessing.py`):** Non-finite and border-connected zero-strip masking, opt-in 2D sky polynomials (`bg_order` `0`, `1`, `2`), and opt-in seeing-aware pre-FFT outlier rejection (`reject_sigma` + `5×5` contrast + `7×7` flux-conservation protection).
- **Locked empirical findings from Phase 1:**
  1. Raised-cosine (`w_A + w_B = 1`) blending beats hard-discard tiling by `2.0×–2.4×` on synthetic seams (`0.038σ` median, `1.0003` overlap noise ratio) and `1.40×–1.45×` on real M31/M33 seams (`0.154σ` vs. `0.223σ` on M31; `0.166σ` vs. `0.233σ` on M33), while lifting real M33 `2x` `CPS_8"`/`CPS_6"` above global Cross-FRC in both 1D and 2D.
  2. Naive pixel sigma-clipping (`grad_scale=0.0`) destroys variable-seeing proper coaddition on real M33 `1x` frames (`CPS_8"` `1.556 -> 1.057`, `FRC_0.143` `6.58" -> 9.61"`), whereas seeing-aware gradient + flux-conservation screening rejects isolated glitches (`9.6×` synthetic trail suppression) while preserving `99.3%` of bright star peaks and `FRC_0.143 = 6.58"` on real M33.
  3. Keep `tile_size >= 512` (`1024` for `n_angles=6` or `>= 4K` sensors); smaller `288 px` tiles starve high-$k$ angular wedge bins.
  4. **Architecture decision:** Seam/blending math is frozen after `v0.2.0`; further tiling investment has diminishing returns.

## Phase 2 (`v0.3.0`) — Complete (consolidated on `develop`)

- **Complex cross-power phase alignment and odd-phase diagnostics (`phase.py`):**
  - `phase_mode="shift"` recovers star-free sub-pixel shifts via FRC-weighted phase correlation + unwrapped linear phase-ramp refinement (`0.020 px` RMS error; lifts `±1.1 px` jitter from `51.7% -> 94.6%` on stars+nebula and `73.0% -> 95.2%` on starless nebula), applies reflect-padded unit-modulus Fourier shifts, and uses a `max >= 0.15 px` or `median >= 0.08 px` dead-zone so already-registered stacks stay at `100.00%` parity.
  - `phase_mode="complex"` fits a 6-parameter Zernike-orthogonalized odd Fourier phase model (shift + primary coma + trefoil) anchored to the median frame with an FRC coherence taper and a smooth `0.025–0.040 rad` cubic dead-zone, lifting comatic PSFs from `81.6%` (`none`) / `91.8%` (`shift`) to `95.4%` of Complex Oracle while holding exact `100.00%` parity on `4×`-noise symmetric null controls.
  - Always-on zero-noise-biased cubic odd-phase diagnostic (`odd_phase_rms_rad_min_med_max`) is reported on every run.
- **Locked defaults from Phase 2 synthetic + real M31/M33 ablations:**
  1. `n_angles="auto"` is the new default, calibrated across synthetic and real CFA-correlated sky data (`chi2_thresh=2.2`, `z_thresh=35.0`, `rms_ang_thresh=0.22`, `min_good_bins=10`, plus `r_hi_6 >= 0.85 * r_hi_1` wedge sufficiency): selects `1` on steady isotropic, strong isotropic seeing swings, low-SNR small frames, and all three channels of real M31 (`rms_ang = 0.15–0.19`), while selecting `6` on 1D guiding trails (`chi2=27.2`) and all three channels of real M33 `2x` (tiled `CPS_6" = 1.260, FRC_0.143 = 5.81"`) and real M33 `1x` (`CPS_8" = 1.568, FRC_0.143 = 6.58"`).
  2. `phase_mode="none"` remains the default (zero astrometric modification on already-aligned stacks); `"shift"` and `"complex"` are opt-in.
  3. `shift_scope="tile"` (local per-tile shifts anchored to `median=0`) is locked as default for tiled phase alignment after beating `shift_scope="global"` on both synthetic corner distortion (`+4.8%` corner SNR) and real M33 `2x` (`CPS_6"` `1.146`/`1.198` vs. `1.053`).
  4. Uneven `10×` variance-disparity multi-night stacks (`N = 4, 6`) retain `92.5%–100.7%` of Oracle (`DC = 0.987–0.988`) while inverse-variance falls to `75.8%–76.7%`.

## Phase 3 (`v0.4.0`) — Complete (consolidated on `develop`)

1. **Public survey benchmark (reproducible from NASA/IPAC IRSA ZTF):**
   - `benchmarks/06_public_ztf_m51_benchmark.py` (`benchmarks/results/public_ztf_m51_metrics.json`): Downloads 40 public ZTF `zr` science cutouts of **M51** (`field=757, ccdid=7, qid=2`, seeing `1.40"`–`3.99"`), registers onto a common tangent WCS grid, and benchmarks 9 methods on strictly disjoint `20/20` split halves.
   - Blind Cross-FRC beats every baseline including ZTF's own `SEEING + MAGZP` header-guided Zackay & Ofek (`CPS_2.5" = 1.248` vs. `1.148`, `W50" = 2.55"` vs. `2.68"`, `LF/HF = -40.8% / -41.2%` vs. FBA `+32.4%` HF noise) while recovering `MAGZP` throughput at Spearman $\rho = 0.865$ and `-SEEING` at $\rho = 0.841$.
   - Variable-seeing rejection ablation on real ZTF frames confirms naive clipping (`grad_scale=0.0`) clips `0.648%` of pixels and bloats stars (`2.55" -> 2.80"`, peak ratio `0.964`), whereas seeing-aware rejection (`reject_sigma=4.5, grad_scale=0.5`) clips only `0.0017%` and preserves `W50" = 2.55"` and `1.000` peak photometry.
2. **Public cross-domain fluorescence microscopy benchmark:**
   - `benchmarks/07_public_microscopy_benchmark.py` (`benchmarks/results/public_microscopy_metrics.json`): Uses the CC-0 Allen Institute for Cell Science 3D HeLa confocal membrane Z-stack (`cells3d.tif`, pure Pillow readable). Cross-FRC achieves `3.46×` equal (`2.09×` FBA) fine-band SNR under real optical Z-defocus and Poisson-Gaussian noise (`5.490` vs. `1.586` / `2.632`, `NRMSE = 0.3365`), and `5.905` (`2.48×` equal, `1.52×` FBA, `Pearson r = 0.9591`) with 1D stage vibration and sub-pixel drift (`n_angles="auto"` selects `1` and `6` respectively without tuning).
3. **Diagnostic QA report (`--qa-report`):**
   - Added `qa.py` (`generate_qa_report`) and `return_qa=True` across `core.py`, `tiling.py`, and `cli.py`, rendering a 2×2 PNG/PDF sheet of per-frame photometry/noise/sharpness, radial OTF transfer curves and Cross-FRC cutoff, astrometric shifts and odd-phase coma RMS, and outlier rejection or spatial tile diagnostics.
4. **Distribution and workflow integration:**
   - Added PyPI Trusted Publishing workflow (`.github/workflows/publish.yml`) and package build/twine checks in `.github/workflows/ci.yml`.
   - Added Siril 1.4+ Python script (`integrations/siril/cross_frc_coadd_siril.py` + `README.md`) and two-stage example chaining `m25-biharmonic-stack` into `cross-frc-coadd` (`examples/two_stage_biharmonic_cross_frc.py`).

## Phase 4 (`v1.0.0`) — Draft complete on `feat/phase4-pasp-manuscript`

- **Flagship paper (*PASP*):** Full 11-page two-column AASTeX631 manuscript drafted and compiled ([`paper_pasp/ms_pasp.tex`](paper_pasp/ms_pasp.tex), [`paper_pasp/ms_pasp.pdf`](paper_pasp/ms_pasp.pdf), 17 verified references in [`paper_pasp/references.bib`](paper_pasp/references.bib)) with four 300 DPI publication figures generated reproducibly by [`benchmarks/build_pasp_figures.py`](benchmarks/build_pasp_figures.py):
  1. Leave-one-out cross-power proper coaddition + finite-$N$ debiasing + dither-invariant noise estimation (`fig1_core_synthetic_oracle`).
  2. Isoplanatic raised-cosine tiling with global photometric/noise anchors + complex cross-power shift/coma alignment + $N$-invariant auto-anisotropy (`fig2_tiling_and_phase_ablations`).
  3. Public NASA/IPAC ZTF M51 archival benchmark (`40` epochs, `20/20` halves) + seeing-aware vs. naive outlier rejection + wide-field M33/M31 (`fig3_real_sky_ztf_and_m33_m31`).
  4. Cross-domain Allen Institute confocal fluorescence microscopy validation (`cells3d.tif`, `fig4_cross_domain_microscopy`).
- **Companion JOSS paper draft:** Ready-to-submit *Journal of Open Source Software* manuscript in [`paper_joss/paper.md`](paper_joss/paper.md) and [`paper_joss/paper.bib`](paper_joss/paper.bib).
- **Release checklist (after *RNAAS* submission and manuscript review):** Merge `develop` + `feat/phase4-pasp-manuscript` to `main`, tag `v1.0.0` (triggers PyPI Trusted Publishing and Zenodo archival under concept DOI `10.5281/zenodo.25722881`), and update `CITATION.cff` with the published paper citation.
