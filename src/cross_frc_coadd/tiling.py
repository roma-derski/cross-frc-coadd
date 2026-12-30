"""Streaming isoplanatic tiled Cross-Power Proper Coaddition.

Enables low-memory (`< 1.5 GB` RAM) coaddition of large full-frame astronomical
stacks (for example, 36-60 MP) while adapting local OTF ratios `q_tile(k, theta)`
across wide fields with spatially varying focus, field curvature, tilt, or corner
aberrations.

Architecture:
  - Pass 1 (Global anchors): Samples evenly spaced anchor patches across the full
    field to fit global sky polynomials (`bg_order` 0, 1, or 2), global dither-
    invariant per-frame noise sigmas (`sig_global`), and global low-`k` throughputs
    (`t_low_global`). Sharing these anchors across tiles guarantees uniform DC
    photometry and noise scaling across the entire mosaic.
  - Pass 2 (Tile streaming): Reads each tile plus an outer `guard_px` FFT margin
    (reflect-padded only at outer image edges), runs local `cross_frc_proper_coadd_2d`
    in low-RAM `float32` FFT mode (with `float64` bin accumulators), discards the
    guard border, and stitches via either:
      * `blend_mode="cosine"`: partition-of-unity raised-cosine (`w_A + w_B = 1`)
        blending across the interior `overlap` strip, preserving both DC photometry
        and correlated-overlap noise variance while transitioning local OTFs smoothly.
      * `blend_mode="hard"`: non-overlapping inner cores after discarding the guard
        margin (for ablation comparison).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.fft import next_fast_len, rfft2
from scipy.ndimage import gaussian_filter

from .core import cross_frc_proper_coadd_2d
from .phase import estimate_subpixel_shifts
from .preprocessing import (
    detect_valid_mask,
    eval_background_poly,
    fit_background_poly_samples,
)


class _FrameSource:
    """Unified lazy slice reader for in-memory arrays, `.npy` cubes/files, and FITS files."""

    def __init__(self, source: Union[np.ndarray, Sequence[Union[str, Path]]]) -> None:
        self._array: Optional[np.ndarray] = None
        self._paths: Optional[List[Path]] = None
        self._kind: str = ""
        self._hduls: List[Any] = []
        self._mmaps: List[np.ndarray] = []
        self.header: Optional[Any] = None
        self.n_frames: int = 0
        self.n_channels: int = 1
        self.is_multichannel: bool = False
        self.height: int = 0
        self.width: int = 0

        if isinstance(source, np.ndarray):
            self._kind = "array"
            self._array = source
            if source.ndim == 3:
                self.n_frames, self.height, self.width = source.shape
                self.is_multichannel = False
                self.n_channels = 1
            elif source.ndim == 4:
                self.n_frames, self.n_channels, self.height, self.width = source.shape
                self.is_multichannel = True
            else:
                raise ValueError(f"Expected (N, H, W) or (N, C, H, W), got {source.shape}")
            if self.n_frames < 3:
                raise ValueError(f"Expected N >= 3 frames, got {self.n_frames}")
        else:
            self._paths = [Path(p) for p in source]
            if len(self._paths) == 1 and self._paths[0].suffix.lower() == ".npy":
                self._kind = "npy_cube"
            elif all(p.suffix.lower() == ".npy" for p in self._paths):
                self._kind = "npy_list"
            else:
                self._kind = "fits_list"

    def __enter__(self) -> "_FrameSource":
        if self._kind == "array":
            return self

        if self._kind == "npy_cube":
            mm = np.load(self._paths[0], mmap_mode="r")
            self._mmaps = [mm]
            if mm.ndim == 3:
                self.n_frames, self.height, self.width = mm.shape
                self.is_multichannel = False
                self.n_channels = 1
            elif mm.ndim == 4:
                self.n_frames, self.n_channels, self.height, self.width = mm.shape
                self.is_multichannel = True
            else:
                raise ValueError(f"Expected (N, H, W) or (N, C, H, W) cube, got {mm.shape}")
            if self.n_frames < 3:
                raise ValueError(f"Expected N >= 3 frames, got {self.n_frames}")
            return self

        if self._kind == "npy_list":
            if len(self._paths) < 3:
                raise ValueError(f"Expected N >= 3 frame paths, got {len(self._paths)}")
            for idx, p in enumerate(self._paths):
                mm = np.load(p, mmap_mode="r")
                self._mmaps.append(mm)
                if idx == 0:
                    if mm.ndim == 2:
                        self.height, self.width = mm.shape
                        self.is_multichannel = False
                        self.n_channels = 1
                    elif mm.ndim == 3:
                        self.n_channels, self.height, self.width = mm.shape
                        self.is_multichannel = True
                    else:
                        raise ValueError(f"Unsupported frame shape {mm.shape} in {p}")
                else:
                    if mm.shape != self._mmaps[0].shape:
                        raise ValueError(f"Shape mismatch in {p}: {mm.shape} != {self._mmaps[0].shape}")
            self.n_frames = len(self._paths)
            return self

        if self._kind == "fits_list":
            if len(self._paths) < 3:
                raise ValueError(f"Expected N >= 3 FITS paths, got {len(self._paths)}")
            try:
                from astropy.io import fits
            except ImportError as exc:
                raise ImportError("Install optional FITS support with `pip install cross-frc-coadd[fits]`.") from exc

            ref_shape = None
            for idx, p in enumerate(self._paths):
                hdul = fits.open(p, memmap=True)
                self._hduls.append(hdul)
                hdu = hdul[0]
                shp = tuple(hdu.shape)
                if idx == 0:
                    self.header = hdu.header.copy()
                    ref_shape = shp
                    if len(shp) == 2:
                        self.height, self.width = shp
                        self.is_multichannel = False
                        self.n_channels = 1
                    elif len(shp) == 3:
                        self.n_channels, self.height, self.width = shp
                        self.is_multichannel = True
                    else:
                        raise ValueError(f"Unsupported FITS shape {shp} in {p}")
                elif shp != ref_shape:
                    raise ValueError(f"FITS shape mismatch in {p}: {shp} != {ref_shape}")
            self.n_frames = len(self._paths)
            return self

        raise RuntimeError(f"Unknown source kind: {self._kind}")

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for hdul in self._hduls:
            try:
                hdul.close()
            except Exception:
                pass
        self._hduls.clear()
        self._mmaps.clear()

    def read_slice(self, ch: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """Read `(N, y1 - y0, x1 - x0)` float32 patch for channel `ch`."""
        h = y1 - y0
        w = x1 - x0
        if self._kind == "array":
            if self.is_multichannel:
                return np.asarray(self._array[:, ch, y0:y1, x0:x1], dtype=np.float32)
            return np.asarray(self._array[:, y0:y1, x0:x1], dtype=np.float32)

        if self._kind == "npy_cube":
            mm = self._mmaps[0]
            if self.is_multichannel:
                return np.asarray(mm[:, ch, y0:y1, x0:x1], dtype=np.float32)
            return np.asarray(mm[:, y0:y1, x0:x1], dtype=np.float32)

        out = np.empty((self.n_frames, h, w), dtype=np.float32)
        if self._kind == "npy_list":
            for i, mm in enumerate(self._mmaps):
                if self.is_multichannel:
                    out[i] = mm[ch, y0:y1, x0:x1]
                else:
                    out[i] = mm[y0:y1, x0:x1]
            return out

        # FITS section reads touch only the requested tile bytes on disk
        for i, hdul in enumerate(self._hduls):
            sec = hdul[0].section
            if self.is_multichannel:
                out[i] = np.asarray(sec[ch, y0:y1, x0:x1], dtype=np.float32)
            else:
                out[i] = np.asarray(sec[y0:y1, x0:x1], dtype=np.float32)
        return out


def _detect_tile_valid_mask(
    patch: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    full_h: int,
    full_w: int,
    mask_zero_borders: bool = True,
) -> np.ndarray:
    """Detect non-finite pixels and border-connected zero strips touching true outer edges."""
    if not mask_zero_borders:
        return np.isfinite(patch)
    touches_outer = (y0 == 0) or (y1 == full_h) or (x0 == 0) or (x1 == full_w)
    if not touches_outer:
        return np.isfinite(patch)
    return detect_valid_mask(patch, valid_mask=None, mask_zero_borders=True)


def _compute_global_anchors(
    src: _FrameSource,
    ch: int,
    bg_order: int = 0,
    mask_zero_borders: bool = True,
    anchor_size: int = 256,
    compute_global_shifts: bool = False,
    max_shift: float = 8.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[Tuple[np.ndarray, np.ndarray]]]:
    """Pass 1: Estimate global `(bg_coeffs, ref_bg_coeffs, sig_global, t_low_global, global_shifts)`."""
    nf = src.n_frames
    H, W = src.height, src.width

    # Build up to a 3x3 grid of evenly spaced anchor patches across the full field
    ph = min(anchor_size, H)
    pw = min(anchor_size, W)
    ny = 1 if H <= anchor_size else (2 if H <= 2 * anchor_size else 3)
    nx = 1 if W <= anchor_size else (2 if W <= 2 * anchor_size else 3)
    ys = np.round(np.linspace(0, H - ph, ny)).astype(int)
    xs = np.round(np.linspace(0, W - pw, nx)).astype(int)

    patches: List[Tuple[int, int, int, int, np.ndarray, np.ndarray]] = []
    for y0 in ys:
        for x0 in xs:
            y1, x1 = int(y0 + ph), int(x0 + pw)
            p_arr = src.read_slice(ch, int(y0), y1, int(x0), x1)
            p_vm = _detect_tile_valid_mask(p_arr, int(y0), y1, int(x0), x1, H, W, mask_zero_borders)
            patches.append((int(y0), y1, int(x0), x1, p_arr, p_vm))

    # 1. Global sky polynomial fit per frame across all anchor patches
    n_terms = 1 if bg_order == 0 else (3 if bg_order == 1 else 6)
    bg_coeffs = np.zeros((nf, n_terms), dtype=np.float64)
    stride = max(1, int(np.ceil(np.sqrt((len(patches) * ph * pw) / 16384.0))))

    for i in range(nf):
        u_list: List[np.ndarray] = []
        v_list: List[np.ndarray] = []
        val_list: List[np.ndarray] = []
        for y0, y1, x0, x1, p_arr, p_vm in patches:
            sub_v = p_arr[i, ::stride, ::stride]
            sub_m = p_vm[i, ::stride, ::stride]
            if not np.any(sub_m):
                continue
            yy = np.arange(y0, y1, stride, dtype=np.float64)
            xx = np.arange(x0, x1, stride, dtype=np.float64)
            u_1d = (2.0 * xx / max(W - 1, 1)) - 1.0
            v_1d = (2.0 * yy / max(H - 1, 1)) - 1.0
            uu, vv = np.meshgrid(u_1d, v_1d)
            u_list.append(uu[sub_m])
            v_list.append(vv[sub_m])
            val_list.append(sub_v[sub_m].astype(np.float64))
        if val_list:
            bg_coeffs[i] = fit_background_poly_samples(
                np.concatenate(u_list),
                np.concatenate(v_list),
                np.concatenate(val_list),
                bg_order=bg_order,
            )
    ref_bg_coeffs = np.median(bg_coeffs, axis=0)

    # Subtract global sky on each anchor patch and precompute 2x2-blocked high-pass arrays
    sub_patches: List[Tuple[np.ndarray, np.ndarray]] = []
    hp_list: List[np.ndarray] = []
    bvm_list: List[np.ndarray] = []
    for y0, y1, x0, x1, p_arr, p_vm in patches:
        sub = np.empty((nf, y1 - y0, x1 - x0), dtype=np.float64)
        for i in range(nf):
            bg_i = eval_background_poly(bg_coeffs[i], bg_order, y0, y1, x0, x1, H, W)
            sub[i] = np.where(p_vm[i], p_arr[i].astype(np.float64) - bg_i, 0.0)
        sub_patches.append((sub, p_vm))

        h2, w2 = ((y1 - y0) // 2) * 2, ((x1 - x0) // 2) * 2
        if h2 >= 4 and w2 >= 4:
            bvm = (
                p_vm[:, 0:h2:2, 0:w2:2]
                & p_vm[:, 0:h2:2, 1:w2:2]
                & p_vm[:, 1:h2:2, 0:w2:2]
                & p_vm[:, 1:h2:2, 1:w2:2]
            )
            blk = 0.5 * (
                sub[:, 0:h2:2, 0:w2:2]
                + sub[:, 0:h2:2, 1:w2:2]
                + sub[:, 1:h2:2, 0:w2:2]
                + sub[:, 1:h2:2, 1:w2:2]
            )
            hp_p = np.zeros_like(blk)
            for i in range(nf):
                if np.all(bvm[i]):
                    hp_p[i] = blk[i] - gaussian_filter(blk[i], 1.8)
                else:
                    wi = bvm[i].astype(np.float64)
                    den = gaussian_filter(wi, 1.8)
                    sm = np.where(den > 1e-6, gaussian_filter(blk[i] * wi, 1.8) / np.maximum(den, 1e-6), 0.0)
                    hp_p[i] = np.where(bvm[i], blk[i] - sm, 0.0)
            # Flatten each patch independently so no smoothing crosses patch boundaries
            n_blk = np.sum(bvm, axis=0)
            cov_ok = n_blk >= min(nf, 3)
            abs_raw = np.where(n_blk > 0, np.sum(np.abs(hp_p) * bvm, axis=0) / np.maximum(n_blk, 1), 0.0)
            w_cov = cov_ok.astype(np.float64)
            den_c = gaussian_filter(w_cov, 1.5)
            mean_abs = np.where(den_c > 1e-6, gaussian_filter(abs_raw * w_cov, 1.5) / np.maximum(den_c, 1e-6), np.inf)
            if int(np.sum(cov_ok)) >= 32:
                sky_p = cov_ok & (mean_abs <= float(np.percentile(mean_abs[cov_ok], 45)))
            else:
                sky_p = n_blk >= 2
            if np.any(sky_p):
                hp_list.append(hp_p[:, sky_p])
                bvm_list.append(bvm[:, sky_p])
    patches.clear()

    def _solve_sig_from_pooled(t_vec: np.ndarray) -> np.ndarray:
        if not hp_list:
            return np.ones(nf, dtype=np.float64)
        hp_all = np.concatenate(hp_list, axis=1)
        bvm_all = np.concatenate(bvm_list, axis=1)
        t = np.maximum(t_vec, 0.05)
        n_b = np.sum(bvm_all, axis=0)
        hp_sum = np.sum(hp_all * bvm_all, axis=0)
        t_sum = np.sum(bvm_all * t[:, None], axis=0)
        v_res = np.zeros(nf, dtype=np.float64)
        a_coef = np.zeros(nf, dtype=np.float64)
        for i in range(nf):
            n_oth = n_b - bvm_all[i].astype(np.int32)
            m_i = bvm_all[i] & (n_oth >= 2)
            if int(np.sum(m_i)) < 16:
                m_i = bvm_all[i] & (n_oth >= 1)
            if int(np.sum(m_i)) < 8:
                vals = hp_all[i, bvm_all[i]]
                sd = 1.4826 * float(np.median(np.abs(vals - np.median(vals)))) if vals.size > 4 else 1e-6
                v_res[i] = max(sd * sd, 1e-24)
                a_coef[i] = 0.0
                continue
            t_ref = np.maximum((t_sum[m_i] - t[i]) / n_oth[m_i], 0.05)
            c_m = t[i] / t_ref
            ref_m = (hp_sum[m_i] - hp_all[i, m_i]) / n_oth[m_i]
            diff = hp_all[i, m_i] - c_m * ref_m
            sd = 1.4826 * float(np.median(np.abs(diff - float(np.median(diff)))))
            v_res[i] = sd * sd
            n_eff = max(float(np.median(n_oth[m_i])), 1.0)
            c_med = float(np.median(c_m))
            a_coef[i] = min((c_med * c_med) / (n_eff * n_eff), 0.85)
        b_coef = 1.0 - a_coef
        S_v = float(np.sum(v_res / b_coef)) / (1.0 + float(np.sum(a_coef / b_coef)))
        v_est = (v_res - a_coef * S_v) / b_coef
        v_med = max(float(np.median(v_est[v_est > 0])) if np.any(v_est > 0) else float(np.median(v_res)), 1e-24)
        return np.sqrt(np.maximum(v_est, 0.15 * v_med))

    sig_global = _solve_sig_from_pooled(np.ones(nf, dtype=np.float64))

    # 2. Global low-k throughput via pooled leave-one-out cross-power across anchor patches
    win_p = np.outer(np.hanning(ph), np.hanning(pw))
    ky = np.fft.fftfreq(ph) * ph
    kx = np.fft.rfftfreq(pw) * pw
    kr = np.hypot(ky[:, None], kx[None, :])
    m_low = (kr >= 1.5) & (kr <= max(10.0, min(ph, pw) / 38.0))

    F_anchors: List[np.ndarray] = []
    dx_patches: List[np.ndarray] = []
    dy_patches: List[np.ndarray] = []
    inv_v_init = 1.0 / np.maximum(sig_global * sig_global, 1e-30)
    for sub, p_vm in sub_patches:
        if sub.shape[1] != ph or sub.shape[2] != pw:
            continue
        # Inpaint masked anchor pixels with per-pixel median so border NaNs do not ring
        if not np.all(p_vm):
            tmp = np.where(p_vm, sub, np.nan)
            n_v = np.sum(p_vm, axis=0)
            med_p = np.zeros((ph, pw), dtype=np.float64)
            has_v = n_v > 0
            if np.any(has_v):
                med_p[has_v] = np.nanmedian(tmp[:, has_v], axis=0)
            sub_fill = np.where(p_vm, sub, med_p[None, :, :])
        else:
            sub_fill = sub
        Fp = np.stack([rfft2((sub_fill[i] - float(np.mean(sub_fill[i]))) * win_p, workers=-1) for i in range(nf)], axis=0)
        F_anchors.append(Fp[:, m_low])
        if compute_global_shifts:
            dx_p, dy_p = estimate_subpixel_shifts(Fp, inv_v_init, ph, pw, max_shift=max_shift)
            dx_patches.append(dx_p)
            dy_patches.append(dy_p)
    sub_patches.clear()

    global_shifts: Optional[Tuple[np.ndarray, np.ndarray]] = None
    if compute_global_shifts and dx_patches:
        dx_g = np.median(np.stack(dx_patches, axis=0), axis=0)
        dy_g = np.median(np.stack(dy_patches, axis=0), axis=0)
        dx_g -= float(np.median(dx_g))
        dy_g -= float(np.median(dy_g))
        global_shifts = (dx_g, dy_g)

    t_low = np.ones(nf, dtype=np.float64)
    if F_anchors:
        for _it in range(3):
            inv_v = 1.0 / (sig_global * sig_global)
            w = t_low * inv_v
            w_sum = float(np.sum(w))
            wt_sum = float(np.sum(w * t_low))

            num_acc = np.zeros(nf, dtype=np.float64)
            den_acc = np.zeros(nf, dtype=np.float64)
            for F_lo in F_anchors:
                F_tot = np.sum(w[:, None] * F_lo, axis=0)
                for i in range(nf):
                    w_oth = max(w_sum - w[i], 1e-30)
                    Fref = (F_tot - w[i] * F_lo[i]) / w_oth
                    num_acc[i] += float(np.sum(np.real(F_lo[i] * np.conj(Fref))))
                    den_acc[i] += float(np.sum(np.abs(Fref) ** 2))

            t_new = np.ones(nf, dtype=np.float64)
            for i in range(nf):
                t_ref_minus_i = (wt_sum - w[i] * t_low[i]) / max(w_sum - w[i], 1e-30)
                if den_acc[i] > 1e-30 and num_acc[i] > 0.0:
                    t_new[i] = max((num_acc[i] / den_acc[i]) * t_ref_minus_i, 0.05)
                else:
                    t_new[i] = t_low[i]
            t_low = t_new / max(float(np.median(t_new)), 1e-9)
            if _it == 0:
                sig_global = _solve_sig_from_pooled(t_low)

    return bg_coeffs, ref_bg_coeffs, sig_global, t_low, global_shifts


def _make_1d_tiles(length: int, tile_size: int, overlap: int) -> List[Tuple[int, int]]:
    """Return 1D `(start, end)` tile intervals covering `[0, length]`."""
    if length <= tile_size:
        return [(0, length)]
    if overlap <= 0:
        out: List[Tuple[int, int]] = []
        s = 0
        while s < length:
            e = min(s + tile_size, length)
            out.append((s, e))
            s = e
        return out

    ov = min(overlap, tile_size // 2)
    stride = max(tile_size - ov, 1)
    n_tiles = max(2, int(np.ceil((length - ov) / stride)))
    starts = np.round(np.linspace(0, length - tile_size, n_tiles)).astype(int)
    # Deduplicate in degenerate small-length cases
    uniq_starts = sorted(set(int(s) for s in starts))
    return [(s, min(s + tile_size, length)) for s in uniq_starts]


def _make_1d_cosine_weights(
    tiles: List[Tuple[int, int]],
    idx: int,
    overlap: int,
) -> np.ndarray:
    """Build smooth raised-cosine (`sin^2`/`cos^2`) 1D window for tile `idx`."""
    s, e = tiles[idx]
    w = np.ones(e - s, dtype=np.float64)
    if idx > 0:
        prev_e = tiles[idx - 1][1]
        ov_l = max(0, min(prev_e - s, e - s, overlap if overlap > 0 else prev_e - s))
        if ov_l > 0:
            ramp = 0.5 * (1.0 - np.cos(np.pi * (np.arange(ov_l, dtype=np.float64) + 0.5) / ov_l))
            w[:ov_l] *= ramp
    if idx < len(tiles) - 1:
        next_s = tiles[idx + 1][0]
        ov_r = max(0, min(e - next_s, e - s, overlap if overlap > 0 else e - next_s))
        if ov_r > 0:
            ramp = 0.5 * (1.0 + np.cos(np.pi * (np.arange(ov_r, dtype=np.float64) + 0.5) / ov_r))
            w[e - s - ov_r :] *= ramp
    return w


def _resolve_tile_size(tile_size: Union[int, str], height: int, width: int) -> int:
    """Resolve `tile_size` (`"auto"` -> `0` for `<= 1024 px`, `1024` for larger frames)."""
    if isinstance(tile_size, str):
        if tile_size.lower() != "auto":
            raise ValueError(f"tile_size must be an int or 'auto', got {tile_size!r}")
        return 0 if max(height, width) <= 1024 else 1024
    return int(tile_size)


def _read_guarded_tile(
    src: _FrameSource,
    ch: int,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    guard_px: int,
    bg_coeffs: np.ndarray,
    bg_order: int,
    mask_zero_borders: bool,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Read sky-subtracted tile + valid mask snapped to `next_fast_len` for fast FFTs.

    Returns `(sub, vm, off_y, off_x)` where `[off_y : off_y + (y1 - y0), off_x : off_x + (x1 - x0)]`
    recovers the exact inner tile `[y0:y1, x0:x1]`.
    """
    H, W = src.height, src.width
    nf = src.n_frames
    core_h = y1 - y0
    core_w = x1 - x0

    # Snap total padded dimensions up to even next_fast_len to avoid large prime factors in rfft2
    min_h = core_h + 2 * guard_px
    min_w = core_w + 2 * guard_px
    tgt_h = int(next_fast_len(min_h, real=True))
    tgt_w = int(next_fast_len(min_w, real=True))
    if tgt_h % 2 == 1:
        tgt_h = int(next_fast_len(tgt_h + 1, real=True))
    if tgt_w % 2 == 1:
        tgt_w = int(next_fast_len(tgt_w + 1, real=True))

    g_top = (tgt_h - core_h) // 2
    g_bot = tgt_h - core_h - g_top
    g_left = (tgt_w - core_w) // 2
    g_right = tgt_w - core_w - g_left

    ry0 = max(0, y0 - g_top)
    ry1 = min(H, y1 + g_bot)
    rx0 = max(0, x0 - g_left)
    rx1 = min(W, x1 + g_right)

    pad_top = ry0 - (y0 - g_top)
    pad_bot = (y1 + g_bot) - ry1
    pad_left = rx0 - (x0 - g_left)
    pad_right = (x1 + g_right) - rx1

    raw = src.read_slice(ch, ry0, ry1, rx0, rx1)
    vm = _detect_tile_valid_mask(raw, ry0, ry1, rx0, rx1, H, W, mask_zero_borders)

    sub = np.empty((nf, ry1 - ry0, rx1 - rx0), dtype=np.float32)
    for i in range(nf):
        bg_i = eval_background_poly(bg_coeffs[i], bg_order, ry0, ry1, rx0, rx1, H, W).astype(np.float32)
        sub[i] = np.where(vm[i], raw[i] - bg_i, np.nan)

    if pad_top > 0 or pad_bot > 0 or pad_left > 0 or pad_right > 0:
        pad_spec = ((0, 0), (pad_top, pad_bot), (pad_left, pad_right))
        sub = np.pad(sub, pad_spec, mode="reflect")
        vm = np.pad(vm, pad_spec, mode="reflect")

    return sub, vm, g_top, g_left


def _coadd_channel_tiled(
    src: _FrameSource,
    ch: int,
    tile_size: int,
    overlap: int,
    guard_px: int,
    blend_mode: str,
    n_angles: Union[int, str],
    n_iter_refine: int,
    frc_floor: float,
    smooth_radial_sigma: float,
    preserve_pedestal: bool,
    bg_order: int,
    reject_sigma: Optional[float],
    reject_grad_scale: float,
    mask_zero_borders: bool,
    phase_mode: str = "none",
    shift_scope: str = "tile",
    max_shift: float = 8.0,
    return_qa: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    t0 = time.perf_counter()
    H, W = src.height, src.width

    if blend_mode not in ("cosine", "hard"):
        raise ValueError(f"blend_mode must be 'cosine' or 'hard', got {blend_mode}")
    if shift_scope not in ("tile", "global"):
        raise ValueError(f"shift_scope must be 'tile' or 'global', got {shift_scope}")

    want_global_shifts = (phase_mode in ("shift", "complex")) and (shift_scope == "global")
    bg_coeffs, ref_bg_coeffs, sig_global, t_low_global, global_shifts = _compute_global_anchors(
        src,
        ch,
        bg_order=bg_order,
        mask_zero_borders=mask_zero_borders,
        compute_global_shifts=want_global_shifts,
        max_shift=max_shift,
    )

    eff_overlap = overlap if blend_mode == "cosine" else 0
    y_tiles = _make_1d_tiles(H, tile_size, eff_overlap)
    x_tiles = _make_1d_tiles(W, tile_size, eff_overlap)
    n_tiles = len(y_tiles) * len(x_tiles)

    out_num = np.zeros((H, W), dtype=np.float64)
    out_w = np.zeros((H, W), dtype=np.float64)

    masked_fracs: List[float] = []
    rejected_fracs: List[float] = []
    tile_n_angles: List[int] = []
    tile_shift_max: List[float] = []
    tile_odd_med: List[float] = []
    tile_qa_list: List[Dict[str, Any]] = []
    uncovered_total = 0

    for yi, (y0, y1) in enumerate(y_tiles):
        wy = _make_1d_cosine_weights(y_tiles, yi, eff_overlap) if blend_mode == "cosine" else np.ones(y1 - y0)
        for xi, (x0, x1) in enumerate(x_tiles):
            wx = _make_1d_cosine_weights(x_tiles, xi, eff_overlap) if blend_mode == "cosine" else np.ones(x1 - x0)

            tile_sub, tile_vm, off_y, off_x = _read_guarded_tile(
                src,
                ch,
                y0,
                y1,
                x0,
                x1,
                guard_px=guard_px,
                bg_coeffs=bg_coeffs,
                bg_order=bg_order,
                mask_zero_borders=mask_zero_borders,
            )

            tile_coadd, t_info = cross_frc_proper_coadd_2d(
                tile_sub,
                sig_est=sig_global,
                n_angles=n_angles,
                n_iter_refine=n_iter_refine,
                frc_floor=frc_floor,
                smooth_radial_sigma=smooth_radial_sigma,
                preserve_pedestal=False,
                bg_order=0,
                reject_sigma=reject_sigma,
                reject_grad_scale=reject_grad_scale,
                valid_mask=tile_vm,
                mask_zero_borders=False,
                phase_mode=phase_mode,
                max_shift=max_shift,
                fixed_shifts=global_shifts if want_global_shifts else None,
                fixed_t_low=t_low_global,
                skip_bg_subtraction=True,
                fft_dtype="float32",
                return_qa=return_qa,
            )
            masked_fracs.append(float(t_info["masked_frac"]))
            rejected_fracs.append(float(t_info["rejected_frac"]))
            tile_n_angles.append(int(t_info["n_angles"]))
            tile_shift_max.append(float(t_info["shift_px_med_max"][1]))
            tile_odd_med.append(float(t_info["odd_phase_rms_rad_min_med_max"][1]))
            if return_qa and "qa" in t_info:
                tile_qa_list.append(t_info["qa"])
            uncovered_total += int(t_info["uncovered_px"])

            core = tile_coadd[off_y : off_y + (y1 - y0), off_x : off_x + (x1 - x0)]

            if blend_mode == "hard":
                out_num[y0:y1, x0:x1] = core
                out_w[y0:y1, x0:x1] = 1.0
            else:
                w2d = wy[:, None] * wx[None, :]
                out_num[y0:y1, x0:x1] += w2d * core
                out_w[y0:y1, x0:x1] += w2d

    coadd = out_num / np.maximum(out_w, 1e-12)
    if preserve_pedestal:
        coadd += eval_background_poly(ref_bg_coeffs, bg_order, 0, H, 0, W, H, W)

    info: Dict[str, Any] = {
        "method": "cross_frc_proper_coadd_tiled",
        "n_frames": src.n_frames,
        "image_shape": [H, W],
        "tile_size": tile_size,
        "overlap": eff_overlap,
        "guard_px": guard_px,
        "blend_mode": blend_mode,
        "n_tiles": n_tiles,
        "tile_grid": [len(y_tiles), len(x_tiles)],
        "n_angles_requested": n_angles,
        "tile_n_angles": tile_n_angles,
        "n_iter_refine": n_iter_refine,
        "frc_floor": frc_floor,
        "bg_order": bg_order,
        "reject_sigma": reject_sigma,
        "phase_mode": phase_mode,
        "shift_scope": shift_scope,
        "tile_shift_max_px": round(float(np.max(tile_shift_max)) if tile_shift_max else 0.0, 4),
        "tile_odd_phase_med_rad": round(float(np.median(tile_odd_med)) if tile_odd_med else 0.0, 4),
        "masked_frac_mean": round(float(np.mean(masked_fracs)) if masked_fracs else 0.0, 6),
        "rejected_frac_mean": round(float(np.mean(rejected_fracs)) if rejected_fracs else 0.0, 6),
        "uncovered_px_sum": uncovered_total,
        "throughput_min_med_max": [
            round(float(np.min(t_low_global)), 4),
            round(float(np.median(t_low_global)), 4),
            round(float(np.max(t_low_global)), 4),
        ],
        "noise_sigma_min_med_max": [
            round(float(np.min(sig_global)), 7),
            round(float(np.median(sig_global)), 7),
            round(float(np.max(sig_global)), 7),
        ],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    if return_qa and tile_qa_list:
        ny, nx = len(y_tiles), len(x_tiles)
        min_r = min(len(q["k_cyc_per_px"]) for q in tile_qa_list)
        k_cyc = tile_qa_list[0]["k_cyc_per_px"][:min_r]
        q_rad_mean = np.mean([np.asarray(q["q_radial"], dtype=np.float64)[:, :min_r] for q in tile_qa_list], axis=0)
        med_frc_mean = np.mean([np.asarray(q["med_frc_radial"], dtype=np.float64)[:min_r] for q in tile_qa_list], axis=0)
        frc_sc_mean = np.mean([np.asarray(q["frc_scores"], dtype=np.float64) for q in tile_qa_list], axis=0)
        rej_pf_mean = np.mean([np.asarray(q["rejected_frac_per_frame"], dtype=np.float64) for q in tile_qa_list], axis=0)
        odd_med_pf = np.median([np.asarray(q["odd_phase_rms_rad"], dtype=np.float64) for q in tile_qa_list], axis=0)
        dx_med_pf = np.median([np.asarray(q["dx_px"], dtype=np.float64) for q in tile_qa_list], axis=0)
        dy_med_pf = np.median([np.asarray(q["dy_px"], dtype=np.float64) for q in tile_qa_list], axis=0)
        info["qa"] = {
            "t_low": [round(float(x), 4) for x in t_low_global],
            "sig": [round(float(x), 7) for x in sig_global],
            "frc_scores": [round(float(x), 4) for x in frc_sc_mean],
            "dx_px": [round(float(x), 4) for x in dx_med_pf],
            "dy_px": [round(float(x), 4) for x in dy_med_pf],
            "odd_phase_rms_rad": [round(float(x), 5) for x in odd_med_pf],
            "rejected_frac_per_frame": [round(float(x), 6) for x in rej_pf_mean],
            "k_cyc_per_px": [round(float(x), 5) for x in k_cyc],
            "q_radial": [[round(float(v), 4) for v in row] for row in q_rad_mean],
            "med_frc_radial": [round(float(x), 4) for x in med_frc_mean],
            "tile_grid_n_angles": np.asarray(tile_n_angles, dtype=int).reshape(ny, nx).tolist(),
            "tile_grid_shift_max_px": np.round(np.asarray(tile_shift_max, dtype=np.float64), 4).reshape(ny, nx).tolist(),
            "tile_grid_rejected_frac": np.round(np.asarray(rejected_fracs, dtype=np.float64), 6).reshape(ny, nx).tolist(),
            "tile_grid_odd_phase_rad": np.round(np.asarray(tile_odd_med, dtype=np.float64), 5).reshape(ny, nx).tolist(),
        }
    return coadd.astype(np.float32), info


def cross_frc_proper_coadd_tiled(
    cube: np.ndarray,
    tile_size: int = 1024,
    overlap: int = 128,
    guard_px: int = 48,
    blend_mode: str = "cosine",
    n_angles: Union[int, str] = "auto",
    n_iter_refine: int = 3,
    frc_floor: float = 0.03,
    smooth_radial_sigma: float = 1.4,
    preserve_pedestal: bool = True,
    bg_order: int = 0,
    reject_sigma: Optional[float] = None,
    reject_grad_scale: float = 0.5,
    mask_zero_borders: bool = True,
    phase_mode: str = "none",
    shift_scope: str = "tile",
    max_shift: float = 8.0,
    return_qa: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run isoplanatic tiled Cross-Power Proper Coaddition on an in-memory `(N, H, W)` or `(N, C, H, W)` stack."""
    with _FrameSource(np.asarray(cube, dtype=np.float32)) as src:
        return _run_source_tiled(
            src,
            tile_size=tile_size,
            overlap=overlap,
            guard_px=guard_px,
            blend_mode=blend_mode,
            n_angles=n_angles,
            n_iter_refine=n_iter_refine,
            frc_floor=frc_floor,
            smooth_radial_sigma=smooth_radial_sigma,
            preserve_pedestal=preserve_pedestal,
            bg_order=bg_order,
            reject_sigma=reject_sigma,
            reject_grad_scale=reject_grad_scale,
            mask_zero_borders=mask_zero_borders,
            phase_mode=phase_mode,
            shift_scope=shift_scope,
            max_shift=max_shift,
            return_qa=return_qa,
        )


def cross_frc_proper_coadd_files(
    paths: Sequence[Union[str, Path]],
    tile_size: Union[int, str] = "auto",
    overlap: int = 128,
    guard_px: int = 48,
    blend_mode: str = "cosine",
    n_angles: Union[int, str] = "auto",
    n_iter_refine: int = 3,
    frc_floor: float = 0.03,
    smooth_radial_sigma: float = 1.4,
    preserve_pedestal: bool = True,
    bg_order: int = 0,
    reject_sigma: Optional[float] = None,
    reject_grad_scale: float = 0.5,
    mask_zero_borders: bool = True,
    phase_mode: str = "none",
    shift_scope: str = "tile",
    max_shift: float = 8.0,
    return_qa: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any], Optional[Any]]:
    """Stream aligned FITS or `.npy` files directly from disk via isoplanatic tiling.

    Returns `(coadd, info, fits_header)` without loading the full `(N, C, H, W)` cube
    into RAM. `tile_size="auto"` (default) runs monolithic for frames `<= 1024 px` and
    switches automatically to `1024 px` isoplanatic tiling for larger sensors.
    """
    with _FrameSource(paths) as src:
        header = src.header
        resolved_tile = _resolve_tile_size(tile_size, src.height, src.width)
        if resolved_tile <= 0:
            t0 = time.perf_counter()
            if not src.is_multichannel:
                cube = src.read_slice(0, 0, src.height, 0, src.width)
                coadd, info = cross_frc_proper_coadd_2d(
                    cube,
                    n_angles=n_angles,
                    n_iter_refine=n_iter_refine,
                    frc_floor=frc_floor,
                    smooth_radial_sigma=smooth_radial_sigma,
                    preserve_pedestal=preserve_pedestal,
                    bg_order=bg_order,
                    reject_sigma=reject_sigma,
                    reject_grad_scale=reject_grad_scale,
                    mask_zero_borders=mask_zero_borders,
                    phase_mode=phase_mode,
                    max_shift=max_shift,
                    return_qa=return_qa,
                )
                return coadd, info, header
            out_c = []
            ch_infos: Dict[str, Any] = {}
            for ch in range(src.n_channels):
                cube_c = src.read_slice(ch, 0, src.height, 0, src.width)
                c_img, c_info = cross_frc_proper_coadd_2d(
                    cube_c,
                    n_angles=n_angles,
                    n_iter_refine=n_iter_refine,
                    frc_floor=frc_floor,
                    smooth_radial_sigma=smooth_radial_sigma,
                    preserve_pedestal=preserve_pedestal,
                    bg_order=bg_order,
                    reject_sigma=reject_sigma,
                    reject_grad_scale=reject_grad_scale,
                    mask_zero_borders=mask_zero_borders,
                    phase_mode=phase_mode,
                    max_shift=max_shift,
                    return_qa=return_qa,
                )
                out_c.append(c_img)
                ch_infos[f"ch{ch}"] = c_info
            return np.stack(out_c, axis=0).astype(np.float32), {
                "method": "cross_frc_proper_coadd_rgb",
                "n_frames": src.n_frames,
                "n_channels": src.n_channels,
                "n_angles_requested": n_angles,
                "bg_order": bg_order,
                "reject_sigma": reject_sigma,
                "phase_mode": phase_mode,
                "channels": ch_infos,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }, header

        coadd, info = _run_source_tiled(
            src,
            tile_size=resolved_tile,
            overlap=overlap,
            guard_px=guard_px,
            blend_mode=blend_mode,
            n_angles=n_angles,
            n_iter_refine=n_iter_refine,
            frc_floor=frc_floor,
            smooth_radial_sigma=smooth_radial_sigma,
            preserve_pedestal=preserve_pedestal,
            bg_order=bg_order,
            reject_sigma=reject_sigma,
            reject_grad_scale=reject_grad_scale,
            mask_zero_borders=mask_zero_borders,
            phase_mode=phase_mode,
            shift_scope=shift_scope,
            max_shift=max_shift,
            return_qa=return_qa,
        )
        return coadd, info, header


def _run_source_tiled(
    src: _FrameSource,
    tile_size: int,
    overlap: int,
    guard_px: int,
    blend_mode: str,
    n_angles: Union[int, str],
    n_iter_refine: int,
    frc_floor: float,
    smooth_radial_sigma: float,
    preserve_pedestal: bool,
    bg_order: int,
    reject_sigma: Optional[float],
    reject_grad_scale: float,
    mask_zero_borders: bool,
    phase_mode: str = "none",
    shift_scope: str = "tile",
    max_shift: float = 8.0,
    return_qa: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    if not src.is_multichannel:
        return _coadd_channel_tiled(
            src,
            ch=0,
            tile_size=tile_size,
            overlap=overlap,
            guard_px=guard_px,
            blend_mode=blend_mode,
            n_angles=n_angles,
            n_iter_refine=n_iter_refine,
            frc_floor=frc_floor,
            smooth_radial_sigma=smooth_radial_sigma,
            preserve_pedestal=preserve_pedestal,
            bg_order=bg_order,
            reject_sigma=reject_sigma,
            reject_grad_scale=reject_grad_scale,
            mask_zero_borders=mask_zero_borders,
            phase_mode=phase_mode,
            shift_scope=shift_scope,
            max_shift=max_shift,
            return_qa=return_qa,
        )

    t0 = time.perf_counter()
    out_c = []
    ch_infos: Dict[str, Any] = {}
    for ch in range(src.n_channels):
        c_img, c_info = _coadd_channel_tiled(
            src,
            ch=ch,
            tile_size=tile_size,
            overlap=overlap,
            guard_px=guard_px,
            blend_mode=blend_mode,
            n_angles=n_angles,
            n_iter_refine=n_iter_refine,
            frc_floor=frc_floor,
            smooth_radial_sigma=smooth_radial_sigma,
            preserve_pedestal=preserve_pedestal,
            bg_order=bg_order,
            reject_sigma=reject_sigma,
            reject_grad_scale=reject_grad_scale,
            mask_zero_borders=mask_zero_borders,
            phase_mode=phase_mode,
            shift_scope=shift_scope,
            max_shift=max_shift,
            return_qa=return_qa,
        )
        out_c.append(c_img)
        ch_infos[f"ch{ch}"] = c_info
    return np.stack(out_c, axis=0).astype(np.float32), {
        "method": "cross_frc_proper_coadd_tiled_rgb",
        "n_frames": src.n_frames,
        "n_channels": src.n_channels,
        "image_shape": [src.height, src.width],
        "tile_size": tile_size,
        "overlap": overlap if blend_mode == "cosine" else 0,
        "guard_px": guard_px,
        "blend_mode": blend_mode,
        "n_angles_requested": n_angles,
        "bg_order": bg_order,
        "reject_sigma": reject_sigma,
        "phase_mode": phase_mode,
        "shift_scope": shift_scope,
        "channels": ch_infos,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
