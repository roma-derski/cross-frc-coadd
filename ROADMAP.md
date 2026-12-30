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

## Phase 2 (`v0.3.0`) — Complex cross-power phase alignment and adaptive anisotropy

1. **Complex cross-power sub-pixel shift and odd-phase diagnostics:**
   - Extend `Re<F_i F_{ref,-i}^*>` to the complex cross-spectrum `C_i(k) = <F_i F_{ref,-i}^*>`.
   - Fit the weighted linear phase ramp in the high-Cross-FRC signal band to recover star-free sub-pixel shifts `(dx_i, dy_i)` (`< 0.01 px`) and apply exact Fourier phase correction before coaddition.
   - Anchor per-tile shifts to `median(dx) = median(dy) = 0` inside isoplanatic tiles so adjacent tiles stay locked to one astrometric grid while correcting spatially varying distortion and lateral chromatic shift.
   - Coordinate phase alignment with Phase 1 seeing-aware outlier rejection (shift alignment before final rejection prevents shifted star dipoles from confusing residual tests).
   - Expose an odd-phase incoherence score (`|Im(C_i)| / |C_i|`) per frame/tile to diagnose asymmetric coma or wind-gust double stars.
2. **Tile- and SNR-aware automatic anisotropy (`--n-angles auto`):**
   - Gate `n_angles=6` on **both** statistically significant angular OTF anisotropy (`> 3σ` across wedges) **and** sufficient Fourier bin counts / tile size (`>= 512 px` and adequate high-$k$ wedge Cross-FRC), automatically falling back to `n_angles=1` on symmetric nights, small tiles, or ultra-low-SNR narrowband stacks.
3. **Uneven multi-night / multi-rig sub-master stress tests (`N = 3..12`, `5×–10×` variance disparity):**
   - Verify finite-$N$ debiasing and `estimate_stack_noise_sigmas` when combining short crisp sessions with deep blurred sessions or heterogeneous telescopes.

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
