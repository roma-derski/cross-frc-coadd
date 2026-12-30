# Siril 1.4+ integration for `cross-frc-coadd`

[`cross_frc_coadd_siril.py`](cross_frc_coadd_siril.py) runs blind PSF-free proper coaddition on any registered Siril sequence using Siril 1.4's `sirilpy` interface, or standalone against exported `r_*.fit` frames.

## Setup inside Siril 1.4+

1. Install `cross-frc-coadd` into Siril's embedded Python environment (add `[plot]` if you want `--qa-report` PNG diagnostics):
   ```bash
   pip install cross-frc-coadd[fits,plot]
   ```
2. Copy [`cross_frc_coadd_siril.py`](cross_frc_coadd_siril.py) into your Siril scripts folder (check **Preferences > Scripts** in Siril).
3. Calibrate and register your sequence as usual (`pp_light_` -> `r_pp_light_`), leaving the registered sequence open.
4. Run **Scripts > Python Scripts > cross_frc_coadd_siril.py**. The script reads included sequence frames, computes the proper white-noise coadd with `n_angles="auto"`, `tile_size="auto"`, and seeing-aware outlier screening (`reject_sigma=4.5`), and pushes the result into Siril's active display view with undo history preserved.

## Standalone CLI usage on a Siril sequence

For large multi-gigabyte sequences (`4K+` sensors), stream the registered Siril `r_*.fit` files directly from disk with low peak RAM:

```bash
python cross_frc_coadd_siril.py r_pp_light_*.fit \
    -o M33_cross_frc.fit \
    --n-angles auto \
    --tile-size auto \
    --reject-sigma 4.5 \
    --qa-report M33_qa.png
```
