# Development roadmap (`cross-frc-coadd` v0.2 -> v1.0)

This roadmap tracks post-*RNAAS* development toward a full peer-reviewed methods paper (*PASP* / *Astronomy & Computing* / *AJ*) and broad production adoption. It reflects empirical findings from Phase 1 synthetic and real-sky M31/M33 validation.

## Phase 1 (`v0.2.0`) — Complete on `feat/phase1-isoplanatic-tiling`

- **Streaming isoplanatic tiling (`tiling.py`):** Two-pass disk-streaming engine (`cross_frc_proper_coadd_files`, `cross_frc_proper_coadd_tiled`) with global sky, noise, and throughput anchors, `next_fast_len` multi-threaded FFTs (`workers=-1`), `tile_size="auto"` (`0` for `<= 1024 px`, `1024` above), and partition-of-unity raised-cosine (`w_A + w_B = 1`) blending locked as default.
- **Automatic masking and opt-in preprocessing (`preprocessing.py`):** Non-finite and border-connected zero-strip masking, opt-in 2D sky polynomials (`bg_order` `0`, `1`, `2`), and opt-in seeing-aware pre-FFT outlier rejection (`reject_sigma` + `5×5` contrast + `7×7` flux-conservation protection).
- **Locked empirical findings from Phase 1:**
  1. Raised-cosine (`w_A + w_B = 1`) blending beats hard-discard tiling by `2.0×–2.2×` on synthetic seams (`0.041σ` median, `1.0005` overlap noise ratio) and `1.4×–1.45×` on real M31/M33 seams, while lifting real M33 `2x` `CPS_8"`/`CPS_6"` above global Cross-FRC in both 1D and 2D.
  2. Naive pixel sigma-clipping (`grad_scale=0.0`) destroys variable-seeing proper coaddition on real M33 `1x` frames (`CPS_8"` `1.556 -> 1.057`, `FRC_0.143` `6.58" -> 9.61"`), whereas seeing-aware gradient + flux-conservation screening rejects isolated glitches (`9.6×` synthetic trail suppression) while preserving `99.3%` of bright star peaks and `FRC_0.143 = 6.58"` on real M33.
  3. Keep `tile_size >= 512` (`1024` for `n_angles=6` or `>= 4K` sensors); smaller `288 px` tiles starve high-$k$ angular wedge bins.
  4. **Architecture decision:** Seam/blending math is frozen after `v0.2.0`; further tiling investment has diminishing returns.

## Phase 2 (`v0.3.0`) — Complete on `feat/phase2-complex-phase-and-auto-aniso`

- **Complex cross-power phase alignment and odd-phase diagnostics (`phase.py`):**
  - `phase_mode="shift"` recovers star-free sub-pixel shifts via FRC-weighted phase correlation + unwrapped linear phase-ramp refinement (`0.020 px` RMS error; lifts `±1.1 px` jitter from `51.7% -> 94.6%` on stars+nebula and `73.0% -> 95.2%` on starless nebula), applies reflect-padded unit-modulus Fourier shifts, and uses a `max >= 0.15 px` or `median >= 0.08 px` dead-zone so already-registered stacks stay at `100.00%` parity.
  - `phase_mode="complex"` fits a 6-parameter Zernike-orthogonalized odd Fourier phase model (shift + primary coma + trefoil) anchored to the median frame with an FRC coherence taper and a smooth `0.025–0.040 rad` cubic dead-zone, lifting comatic PSFs from `81.6%` (`none`) / `91.8%` (`shift`) to `95.4%` of Complex Oracle while holding exact `100.00%` parity on `4×`-noise symmetric null controls.
  - Always-on zero-noise-biased cubic odd-phase diagnostic (`odd_phase_rms_rad_min_med_max`) is reported on every run.
- **Locked defaults from Phase 2 synthetic + real M31/M33 ablations:**
  1. `n_angles="auto"` is the new default, calibrated across synthetic and real CFA-correlated sky data (`chi2_thresh=2.2`, `z_thresh=35.0`, `rms_ang_thresh=0.22`, `min_good_bins=10`, plus `r_hi_6 >= 0.85 * r_hi_1` wedge sufficiency): selects `1` on steady isotropic, strong isotropic seeing swings, low-SNR small frames, and all three channels of real M31 (`rms_ang = 0.15–0.19`), while selecting `6` on 1D guiding trails (`chi2=27.2`) and all three channels of real M33 `2x` (tiled `CPS_6" = 1.260, FRC_0.143 = 5.81"`) and real M33 `1x` (`CPS_8" = 1.568, FRC_0.143 = 6.58"`).
  2. `phase_mode="none"` remains the default (zero astrometric modification on already-aligned stacks); `"shift"` and `"complex"` are opt-in.
  3. `shift_scope="tile"` (local per-tile shifts anchored to `median=0`) is locked as default for tiled phase alignment after beating `shift_scope="global"` on both synthetic corner distortion (`+4.8%` corner SNR) and real M33 `2x` (`CPS_6"` `1.146`/`1.198` vs. `1.053`).
  4. Uneven `10×` variance-disparity multi-night stacks (`N = 4, 6`) retain `92.6%–100.7%` of Oracle (`DC = 0.987–0.988`) while inverse-variance falls to `75.8%–76.7%`.

## Phase 3 (`v0.4.0`) — Public archival benchmarks, PyPI release, and practitioner tools

1. **Public survey benchmark (fully reproducible from open archives):**
   - Build a self-contained benchmark downloading public multi-epoch **ZTF** (IRSA) or **DECam / Legacy Surveys** cutouts spanning variable seeing, airmass, trails/cosmic rays, and crowded/nebular fields.
   - Include a dedicated **variable-seeing outlier-rejection ablation** (naive sigma-clipping vs. seeing-aware gradient + flux-conservation screening) alongside Equal, Inverse-Variance, FBA, Star-FWHM Zackay & Ofek, and Tiled/Complex Cross-FRC.
   - Add one public cross-domain benchmark (low-SNR fluorescence microscopy or burst photography) quantifying Cross-FRC vs. FBA outside astronomy.
2. **Diagnostic QA report (`--qa-report`):**
   - Generate a compact PNG/JSON diagnostic sheet showing per-frame $\hat{T}_i$, $\sigma_i$, radial/2D $\hat{q}_i(k, \theta)$, sub-pixel shifts `(dx_i, dy_i)`, odd-phase coma scores, and rejection maps.
3. **Distribution and workflow integration:**
   - Publish `cross-frc-coadd` on **PyPI** via GitHub Actions trusted publishing.
   - Ship a Siril 1.4+ Python integration script and a two-stage example chaining `m25-biharmonic-stack` (per seeing stratum) into `cross-frc-coadd` (across strata).

## Phase 4 (`v1.0.0`) — Full peer-reviewed publication

- **Flagship paper (*PASP* or *Astronomy & Computing*):** Structure around the four empirical pillars validated across Phases 1–3:
  1. Leave-one-out cross-power proper coaddition + finite-$N$ debiasing + dither-invariant noise estimation.
  2. Isoplanatic raised-cosine tiling with global photometric/noise anchors and quantitative tile-size bounds.
  3. Seeing-aware gradient + flux-conservation pre-FFT outlier rejection (highlighting why standard pixel sigma-clipping fails on variable-seeing proper coaddition).
  4. Complex cross-power sub-pixel phase alignment, odd-phase coma diagnostics, and public ZTF/DECam + cross-domain benchmarks.
- **Optional fast track:** Submit `v0.4.0` / `v1.0.0` to **JOSS** (*Journal of Open Source Software*) once PyPI packaging, docs, and public benchmarks are complete.
- **Zenodo continuity:** Tag `v1.0.0` under the existing concept DOI `10.5281/zenodo.25722881` and update `CITATION.cff` with the published paper citation.
