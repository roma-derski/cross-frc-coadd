"""Public multi-epoch NASA/IPAC ZTF archival benchmark on M51 (Whirlpool Galaxy).

Downloads 40 real public ZTF `zr`-band science cutouts (`field=757, ccdid=7, qid=2`,
512x512 px = 8.6' x 8.6' centered on M51 at RA=202.4696, Dec=47.1952) spanning wide
atmospheric seeing (`~1.4"` to `~4.2"`), resamples onto a common tangent WCS grid,
and evaluates 8 coaddition methods across strictly disjoint 20/20 split halves:

  1. `equal`             : ZP-normalized sky-subtracted mean
  2. `invvar`            : ZP-normalized inverse-variance weighted mean
  3. `fba`               : Fourier Burst Accumulation (`p = 2`)
  4. `fwhm_zo`           : Header-guided Zackay & Ofek using ZTF `SEEING` + `MAGZP`
  5. `xfrc_auto`         : Blind Cross-FRC (`n_angles="auto"`, no clipping)
  6. `xfrc_naive_clip`   : Blind Cross-FRC + naive pixel clipping (`grad_scale=0.0`)
  7. `xfrc_seeing_clip`  : Blind Cross-FRC + seeing-aware rejection (`reject_sigma=4.5, grad_scale=0.5`)
  8. `xfrc_seeing_shift` : Blind Cross-FRC + seeing-aware rejection + sub-pixel Fourier shift alignment

Reproducible with zero API keys or logins from the public IRSA ZTF IBE archive:
  https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci
"""
from __future__ import annotations

import csv
import io
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.fft import irfft2, rfft2
from scipy.ndimage import binary_dilation, gaussian_filter, map_coordinates, maximum_filter
from scipy.stats import spearmanr

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR / "src"))

import cross_frc_coadd as cfrc  # noqa: E402

RESULTS_DIR = REPO_DIR / "benchmarks" / "results"
CACHE_DIR = REPO_DIR / "benchmarks" / "cache" / "ztf_m51"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

RA_M51 = 202.4696
DEC_M51 = 47.1952
PIXEL_SCALE_ARCSEC = 1.012
GRID_SIZE = 512
N_EPOCHS = 40
FIELD_ID = "757"
CCD_ID = "7"
Q_ID = "2"


def _mad_sigma(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if x.size < 4:
        return 1e-6
    m = float(np.median(x))
    return 1.4826 * float(np.median(np.abs(x - m)))


def _fetch_ztf_catalog() -> List[Dict[str, str]]:
    cat_cache = CACHE_DIR / "ztf_m51_zr_catalog.csv"
    if cat_cache.exists():
        txt = cat_cache.read_text(encoding="utf-8")
    else:
        url = (
            "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
            f"?POS={RA_M51},{DEC_M51}&SIZE=0.02"
            "&COLUMNS=filefracday,field,filtercode,ccdid,qid,imgtypecode,seeing,airmass,maglimit"
            "&ct=csv"
        )
        print(f"Querying IRSA ZTF archive for M51 ({RA_M51}, {DEC_M51})...", flush=True)
        txt = urllib.request.urlopen(url, timeout=45).read().decode("utf-8")
        cat_cache.write_text(txt, encoding="utf-8")

    rows = []
    for r in csv.DictReader(io.StringIO(txt)):
        if (
            r.get("filtercode") == "zr"
            and r.get("imgtypecode") == "o"
            and r.get("field") == FIELD_ID
            and r.get("ccdid") == CCD_ID
            and r.get("qid") == Q_ID
        ):
            try:
                seeing = float(r["seeing"])
                maglim = float(r["maglimit"])
                airmass = float(r["airmass"])
            except (ValueError, TypeError):
                continue
            if 1.25 <= seeing <= 4.50 and maglim >= 18.0 and np.isfinite(airmass):
                rows.append(r)
    rows.sort(key=lambda r: (float(r["seeing"]), r["filefracday"]))
    return rows


def _select_stratified_epochs(rows: List[Dict[str, str]], n_epochs: int = N_EPOCHS) -> List[Dict[str, str]]:
    """Select `n_epochs` deterministically across the seeing distribution (heavy tail included)."""
    seeings = np.array([float(r["seeing"]) for r in rows], dtype=np.float64)
    # Mix uniform quantiles with a strong high-seeing tail so seeing spans ~1.4" to ~4.2" cleanly
    targets = np.concatenate(
        [
            np.linspace(np.percentile(seeings, 1), np.percentile(seeings, 50), n_epochs // 2),
            np.linspace(np.percentile(seeings, 55), min(4.3, float(np.percentile(seeings, 99.5))), n_epochs - n_epochs // 2),
        ]
    )
    chosen_idx: List[int] = []
    used = set()
    for tgt in targets:
        order = np.argsort(np.abs(seeings - tgt))
        for idx in order:
            ii = int(idx)
            if ii not in used:
                used.add(ii)
                chosen_idx.append(ii)
                break
    chosen = [rows[i] for i in chosen_idx]
    chosen.sort(key=lambda r: (float(r["seeing"]), r["filefracday"]))
    return chosen


def _download_one_cutout(row: Dict[str, str]) -> Path | None:
    ff = row["filefracday"]
    fn = f"ztf_{ff}_{int(row['field']):06d}_{row['filtercode']}_c{int(row['ccdid']):02d}_{row['imgtypecode']}_q{row['qid']}_sciimg.fits"
    dst = CACHE_DIR / fn
    if dst.exists() and dst.stat().st_size > 100_000:
        return dst
    url = (
        f"https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci/"
        f"{ff[:4]}/{ff[4:8]}/{ff[8:]}/{fn}?center={RA_M51},{DEC_M51}&size=540px&gzip=false"
    )
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "cross-frc-coadd-benchmark/0.4"})
            data = urllib.request.urlopen(req, timeout=45).read()
            if len(data) > 100_000:
                dst.write_bytes(data)
                return dst
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if attempt == 4:
                return None
            time.sleep(1.5 * (1.8**attempt))
        except Exception:
            if attempt == 4:
                return None
            time.sleep(1.5 * (1.8**attempt))
    return None


def _build_target_wcs() -> WCS:
    w = WCS(naxis=2)
    w.wcs.crpix = [GRID_SIZE / 2.0 + 0.5, GRID_SIZE / 2.0 + 0.5]
    w.wcs.crval = [RA_M51, DEC_M51]
    deg_per_px = PIXEL_SCALE_ARCSEC / 3600.0
    w.wcs.cdelt = [-deg_per_px, deg_per_px]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w


def _resample_to_wcs(fits_path: Path, target_ra: np.ndarray, target_dec: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
    with fits.open(fits_path, memmap=False) as hdul:
        img = np.asarray(hdul[0].data, dtype=np.float64)
        hdr = hdul[0].header
        wcs_in = WCS(hdr)

    H_in, W_in = img.shape
    bad = ~np.isfinite(img)
    # Fill isolated non-finite pixels with local median before cubic interpolation, then re-mask
    if np.any(bad):
        med_val = float(np.nanmedian(img))
        fill = np.where(bad, med_val, img)
    else:
        fill = img

    x_in, y_in = wcs_in.world_to_pixel_values(target_ra, target_dec)
    warped = map_coordinates(fill, [y_in, x_in], order=3, mode="constant", cval=np.nan)
    # Propagate bad-pixel and out-of-bounds mask strictly
    oob = (x_in < 2.0) | (x_in > W_in - 3.0) | (y_in < 2.0) | (y_in > H_in - 3.0)
    if np.any(bad):
        bad_dil = binary_dilation(bad, iterations=2).astype(np.float64)
        bad_w = map_coordinates(bad_dil, [y_in, x_in], order=1, mode="constant", cval=1.0) > 0.05
        oob |= bad_w
    warped[oob] = np.nan

    meta = {
        "seeing": float(hdr.get("SEEING", np.nan)),
        "magzp": float(hdr.get("MAGZP", 26.2)),
        "airmass": float(hdr.get("AIRMASS", np.nan)),
        "exptime": float(hdr.get("EXPTIME", 30.0)),
    }
    return warped.astype(np.float32), meta


def _run_reference_methods(
    raw_cube: np.ndarray,
    seeing_arcsec: np.ndarray,
    magzp: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Run Equal, Inverse-Variance, FBA (p=2), and Header-Guided Star-FWHM Zackay & Ofek."""
    nf, H, W = raw_cube.shape
    zp_med = float(np.median(magzp))
    # Flux scale: larger MAGZP means higher throughput (ADU per unit flux scales as 10^(0.4*(MAGZP - zp_med)))
    T_hdr = np.power(10.0, 0.4 * (magzp - zp_med))
    T_hdr /= max(float(np.median(T_hdr)), 1e-6)

    vmask = np.isfinite(raw_cube)
    sky = np.array([float(np.nanpercentile(raw_cube[i], 25)) for i in range(nf)], dtype=np.float64)
    ref_sky = float(np.median(sky))
    sub = raw_cube.astype(np.float64) - sky[:, None, None]

    # Measure background noise via cross-frc's dither-invariant estimator on raw frames
    sig_raw = cfrc.estimate_stack_noise_sigmas(sub, t_rel=T_hdr, valid_mask=vmask)

    # Photometrically normalized frames for Equal / InvVar / FBA
    norm = sub / T_hdr[:, None, None]
    sig_norm = sig_raw / T_hdr
    inv_v_norm = 1.0 / np.maximum(sig_norm * sig_norm, 1e-24)

    # Replace NaNs with weighted median across valid frames for FFT baselines
    w_sum = np.sum(vmask.astype(np.float64), axis=0)
    eq_num = np.sum(np.where(vmask, norm, 0.0), axis=0)
    eq_img = np.where(w_sum > 0, eq_num / np.maximum(w_sum, 1.0), 0.0)

    iv_w = np.where(vmask, inv_v_norm[:, None, None], 0.0)
    iv_img = np.sum(iv_w * np.where(vmask, norm, 0.0), axis=0) / np.maximum(np.sum(iv_w, axis=0), 1e-30)

    # Fill NaN borders with eq_img before FFTs for FBA and FWHM-ZO
    sub_fill = np.where(vmask, sub, eq_img[None, :, :] * T_hdr[:, None, None])
    norm_fill = np.where(vmask, norm, eq_img[None, :, :])

    # FBA (Delbracio & Sapiro 2015, p=2)
    F_norm = rfft2(norm_fill, axes=(-2, -1), workers=-1)
    mag_sm = np.stack([gaussian_filter(np.abs(F_norm[i]), 2.0) for i in range(nf)], axis=0)
    w_fba = np.power(np.maximum(mag_sm, 1e-12), 2.0)
    w_fba /= np.maximum(np.sum(w_fba, axis=0, keepdims=True), 1e-30)
    fba_img = irfft2(np.sum(w_fba * F_norm, axis=0), s=(H, W), workers=-1)

    # Star-FWHM Zackay & Ofek (2017b) using ZTF's pipeline SEEING + MAGZP headers
    ky = np.fft.fftfreq(H)[:, None]
    kx = np.fft.rfftfreq(W)[None, :]
    k2 = kx * kx + ky * ky
    F_raw = rfft2(sub_fill, axes=(-2, -1), workers=-1)
    num_zo = np.zeros((H, W // 2 + 1), dtype=np.complex128)
    D_zo = np.zeros((H, W // 2 + 1), dtype=np.float64)
    for i in range(nf):
        sig_psf_px = max(float(seeing_arcsec[i]) / PIXEL_SCALE_ARCSEC, 0.6) / 2.35482
        otf_i = np.exp(-2.0 * (np.pi**2) * (sig_psf_px**2) * k2)
        qi = T_hdr[i] * otf_i
        wi = qi / max(sig_raw[i] * sig_raw[i], 1e-24)
        num_zo += wi * F_raw[i]
        D_zo += wi * qi
    fwhm_zo_img = irfft2(num_zo / np.sqrt(np.maximum(D_zo * float(D_zo[0, 0]), 1e-30)), s=(H, W), workers=-1)

    return {
        "equal": (eq_img + ref_sky).astype(np.float32),
        "invvar": (iv_img + ref_sky).astype(np.float32),
        "fba": (fba_img + ref_sky).astype(np.float32),
        "fwhm_zo": (fwhm_zo_img + ref_sky).astype(np.float32),
    }


def _compute_split_half_metrics(
    img_a: np.ndarray,
    img_b: np.ndarray,
    sky_mask: np.ndarray,
    star_mask_disk: np.ndarray,
    star_coords: List[Tuple[int, int]],
    ref_cps: Dict[str, float] | None = None,
    ref_noise: Tuple[float, float] | None = None,
    ref_star_peaks: np.ndarray | None = None,
) -> Tuple[Dict[str, Any], Dict[str, float], Tuple[float, float], np.ndarray]:
    """Compute unbiased split-half CPS, star-masked disk FRC_0.50 / FRC_0.143, sky LF/HF noise, and star photometry."""
    H, W = img_a.shape
    a = img_a.astype(np.float64) - float(np.median(img_a[sky_mask]))
    b = img_b.astype(np.float64) - float(np.median(img_b[sky_mask]))

    # Smooth circular Hann window for artifact-free FRC and unbiased cross-power
    yy, xx = np.mgrid[:H, :W].astype(np.float64)
    rr = np.hypot(xx - W / 2.0, yy - H / 2.0)
    r_win = 0.46 * min(H, W)
    win = np.where(rr <= r_win, 0.5 * (1.0 + np.cos(np.pi * rr / r_win)), 0.0)

    fa = rfft2((a - np.mean(a)) * win)
    fb = rfft2((b - np.mean(b)) * win)
    ky = np.fft.fftfreq(H)[:, None] * H
    kx = np.fft.rfftfreq(W)[None, :] * W
    kr = np.hypot(ky, kx)

    # Star- and bright-core-masked disk FRC (normalized convolution fill, matching M31/M33 methodology)
    valid_w = (~star_mask_disk).astype(np.float64)
    den_nc = np.maximum(gaussian_filter(valid_w, 4.0), 1e-8)
    blend_m = np.clip(gaussian_filter(star_mask_disk.astype(np.float64), 1.8), 0.0, 1.0)

    def _prep_disk(img: np.ndarray) -> np.ndarray:
        fill = gaussian_filter(img * valid_w, 4.0) / den_nc
        clean = img * (1.0 - blend_m) + fill * blend_m
        detail = clean - gaussian_filter(clean, 24.0)
        bg_w = float(np.average(detail, weights=np.maximum(win, 1e-12)))
        return (detail - bg_w) * win

    fa_d = rfft2(_prep_disk(a))
    fb_d = rfft2(_prep_disk(b))

    k_max = int(0.46 * min(H, W))
    step = 2
    ks, frcs = [], []
    for k0 in range(step, k_max, step):
        m = (kr >= k0 - 0.5 * step) & (kr < k0 + 0.5 * step)
        if not np.any(m):
            continue
        num = float(np.sum(np.real(fa_d[m] * np.conj(fb_d[m]))))
        da = float(np.sum(np.abs(fa_d[m]) ** 2))
        db = float(np.sum(np.abs(fb_d[m]) ** 2))
        ks.append(float(k0))
        frcs.append(num / max(np.sqrt(da * db), 1e-30))
    k_arr = np.array(ks)
    f_arr = gaussian_filter(np.array(frcs), 1.0)

    def _cross_arcsec(thr: float) -> float:
        idx = np.where((k_arr >= 8.0) & (f_arr < thr))[0]
        if len(idx) == 0:
            k_c = float(k_arr[-1])
        else:
            i = int(idx[0])
            if i == 0:
                k_c = float(k_arr[0])
            else:
                t = (thr - f_arr[i - 1]) / (f_arr[i] - f_arr[i - 1]) if abs(f_arr[i] - f_arr[i - 1]) > 1e-12 else 0.5
                k_c = float(k_arr[i - 1] + np.clip(t, 0.0, 1.0) * (k_arr[i] - k_arr[i - 1]))
        return round(0.5 * (H / max(k_c, 1.0)) * PIXEL_SCALE_ARCSEC, 2)

    # Unbiased cross-power density in narrow rings centered at 8", 6", 4", and 2.5"
    raw_cps: Dict[str, float] = {}
    for label, feat_as in (("CPS_8as", 8.0), ("CPS_6as", 6.0), ("CPS_4as", 4.0), ("CPS_2p5as", 2.5)):
        kf = 0.5 * H * PIXEL_SCALE_ARCSEC / feat_as
        m = (kr >= kf * 0.85) & (kr <= kf * 1.15)
        raw_cps[label] = float(np.mean(np.real(fa[m] * np.conj(fb[m]))))

    # Sky background noise (LF and HF) + transient/cosmic-ray residual peak on off-galaxy sky
    diff = (a - b) / np.sqrt(2.0)
    lf_diff = gaussian_filter(diff, 4.0) - gaussian_filter(diff, 14.0)
    hf_diff = diff - gaussian_filter(diff, 1.2)
    lf_sig = _mad_sigma(lf_diff[sky_mask])
    hf_sig = _mad_sigma(hf_diff[sky_mask])
    cr_p999 = float(np.percentile(np.abs(diff[sky_mask]), 99.95) / max(hf_sig, 1e-12))

    # Bright star FWHM (W50") and peak photometry on average of halves
    avg = 0.5 * (a + b)
    fwhms, peaks = [], []
    for sy, sx in star_coords:
        patch = avg[sy - 7 : sy + 8, sx - 7 : sx + 8]
        bg = float(np.percentile(patch, 15))
        p_net = patch - bg
        pk = float(np.max(p_net))
        if pk > 0:
            peaks.append(pk)
            above = np.sum(p_net >= 0.5 * pk)
            fwhms.append(2.0 * np.sqrt(above / np.pi) * PIXEL_SCALE_ARCSEC)
    peaks_arr = np.array(peaks, dtype=np.float64)

    if ref_cps is None:
        ref_cps = raw_cps
    if ref_noise is None:
        ref_noise = (lf_sig, hf_sig)
    if ref_star_peaks is None:
        ref_star_peaks = peaks_arr

    rec = {
        **{k: round(raw_cps[k] / max(ref_cps[k], 1e-30), 3) for k in raw_cps},
        "frc500_arcsec": _cross_arcsec(0.500),
        "frc143_arcsec": _cross_arcsec(0.143),
        "lf_noise_pct": round((lf_sig / max(ref_noise[0], 1e-12) - 1.0) * 100.0, 2),
        "hf_noise_pct": round((hf_sig / max(ref_noise[1], 1e-12) - 1.0) * 100.0, 2),
        "sky_cr_p9995_sigma": round(cr_p999, 2),
        "star_w50_arcsec": round(float(np.median(fwhms)) if fwhms else 0.0, 2),
        "star_peak_ratio": round(float(np.median(peaks_arr / np.maximum(ref_star_peaks, 1e-12))), 4),
    }
    return rec, raw_cps, (lf_sig, hf_sig), peaks_arr


def main() -> None:
    t0 = time.perf_counter()
    rows = _fetch_ztf_catalog()
    selected = _select_stratified_epochs(rows, N_EPOCHS)
    print(
        f"Selected {len(selected)} ZTF M51 zr epochs: seeing {float(selected[0]['seeing']):.2f}\" .. "
        f"{float(selected[-1]['seeing']):.2f}\" (median {np.median([float(r['seeing']) for r in selected]):.2f}\")",
        flush=True,
    )

    # Download cutouts concurrently (cached cleanly in benchmarks/cache/ztf_m51/);
    # gracefully backfill any missing/404 IRSA archive entry with the nearest-seeing neighbor.
    used_ff = {r["filefracday"] for r in selected}
    valid_pairs: List[Tuple[Dict[str, str], Path]] = []
    missing_targets: List[float] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = {pool.submit(_download_one_cutout, r): r for r in selected}
        for fut in as_completed(futs):
            row = futs[fut]
            p = fut.result()
            if p is not None:
                valid_pairs.append((row, p))
                if len(valid_pairs) % 10 == 0 or len(valid_pairs) == len(selected):
                    print(f"  Cutouts ready: {len(valid_pairs)}/{len(selected)}", flush=True)
            else:
                missing_targets.append(float(row["seeing"]))

    if missing_targets:
        all_see = np.array([float(r["seeing"]) for r in rows], dtype=np.float64)
        for tgt in missing_targets:
            for idx_cand in np.argsort(np.abs(all_see - tgt)):
                cand = rows[int(idx_cand)]
                if cand["filefracday"] in used_ff:
                    continue
                used_ff.add(cand["filefracday"])
                p_cand = _download_one_cutout(cand)
                if p_cand is not None:
                    valid_pairs.append((cand, p_cand))
                    break

    valid_pairs.sort(key=lambda rp: (float(rp[0]["seeing"]), rp[0]["filefracday"]))
    selected = [rp[0] for rp in valid_pairs[:N_EPOCHS]]
    paths = [rp[1] for rp in valid_pairs[:N_EPOCHS]]
    assert len(paths) == N_EPOCHS, f"Expected {N_EPOCHS} cutouts, got {len(paths)}"

    # Resample all 40 cutouts onto a common 512x512 tangent WCS grid
    target_wcs = _build_target_wcs()
    yy, xx = np.mgrid[:GRID_SIZE, :GRID_SIZE].astype(np.float64)
    target_ra, target_dec = target_wcs.pixel_to_world_values(xx, yy)

    cube = np.empty((len(selected), GRID_SIZE, GRID_SIZE), dtype=np.float32)
    metas: List[Dict[str, float]] = []
    for i, p in enumerate(paths):
        cube[i], m = _resample_to_wcs(p, target_ra, target_dec)
        metas.append(m)

    seeing_arr = np.array([m["seeing"] for m in metas], dtype=np.float64)
    magzp_arr = np.array([m["magzp"] for m in metas], dtype=np.float64)
    airmass_arr = np.array([m["airmass"] for m in metas], dtype=np.float64)

    # Strictly disjoint 20/20 split halves stratified by seeing rank
    idx_a = np.arange(0, len(selected), 2)
    idx_b = np.arange(1, len(selected), 2)

    methods = [
        "equal",
        "invvar",
        "fba",
        "fwhm_zo",
        "xfrc_auto",
        "xfrc_naive_clip",
        "xfrc_seeing_clip",
        "xfrc_seeing_shift",
        "xfrc_seeing_cplx",
    ]
    halves_out: List[Dict[str, np.ndarray]] = []
    qa_info_a: Dict[str, Any] = {}

    for h_idx, ids in enumerate((idx_a, idx_b)):
        sub_cube = cube[ids]
        out_h = _run_reference_methods(sub_cube, seeing_arr[ids], magzp_arr[ids])
        out_h["xfrc_auto"], info_auto = cfrc.cross_frc_proper_coadd(
            sub_cube, n_angles="auto", tile_size=0, reject_sigma=None, phase_mode="none"
        )
        out_h["xfrc_naive_clip"], info_naive = cfrc.cross_frc_proper_coadd(
            sub_cube, n_angles="auto", tile_size=0, reject_sigma=4.5, reject_grad_scale=0.0, phase_mode="none"
        )
        out_h["xfrc_seeing_clip"], info_see = cfrc.cross_frc_proper_coadd(
            sub_cube, n_angles="auto", tile_size=0, reject_sigma=4.5, reject_grad_scale=0.5, phase_mode="none", return_qa=(h_idx == 0)
        )
        out_h["xfrc_seeing_shift"], info_sh = cfrc.cross_frc_proper_coadd(
            sub_cube, n_angles="auto", tile_size=0, reject_sigma=4.5, reject_grad_scale=0.5, phase_mode="shift", return_qa=(h_idx == 0)
        )
        out_h["xfrc_seeing_cplx"], _ = cfrc.cross_frc_proper_coadd(
            sub_cube, n_angles="auto", tile_size=0, reject_sigma=4.5, reject_grad_scale=0.5, phase_mode="complex"
        )
        if h_idx == 0:
            qa_info_a = {
                "xfrc_auto": info_auto,
                "xfrc_naive_clip": info_naive,
                "xfrc_seeing_clip": info_see,
                "xfrc_seeing_shift": info_sh,
            }
        halves_out.append(out_h)

    # Interior 448x448 crop avoiding WCS edge border NaNs
    pad = 32
    sl = (slice(pad, GRID_SIZE - pad), slice(pad, GRID_SIZE - pad))
    eq_avg = 0.5 * (halves_out[0]["equal"][sl].astype(np.float64) + halves_out[1]["equal"][sl].astype(np.float64))

    # Build off-galaxy sky mask (quietest 40% outside M51 core) and bright isolated star list
    H_c, W_c = eq_avg.shape
    yc, xc = np.mgrid[:H_c, :W_c]
    r_gal = np.hypot(xc - W_c / 2.0, yc - H_c / 2.0)
    hp_eq = eq_avg - gaussian_filter(eq_avg, 2.5)
    sig_hp = _mad_sigma(hp_eq[r_gal > 140])
    pk_mask = (hp_eq == maximum_filter(hp_eq, size=11)) & (hp_eq > 15.0 * sig_hp)
    star_dil = binary_dilation(pk_mask, iterations=7)
    # Mask foreground stars + ultra-bright M51/NGC 5195 nuclei for star-masked outer spiral-arm FRC
    pk_all = (hp_eq == maximum_filter(hp_eq, size=7)) & (hp_eq > 5.0 * sig_hp)
    star_mask_disk = binary_dilation(pk_all, iterations=6) | (eq_avg > float(np.percentile(eq_avg, 98.5)))
    sky_mask = (r_gal > 150) & (~star_dil) & (eq_avg < np.percentile(eq_avg[r_gal > 140], 65))

    # Pick isolated bright unsaturated field stars (away from borders) for peak & W50" measurement
    ys_pk, xs_pk = np.where(pk_mask)
    star_coords: List[Tuple[int, int]] = []
    for sy, sx in zip(ys_pk, xs_pk):
        if 12 <= sy < H_c - 12 and 12 <= sx < W_c - 12 and r_gal[sy, sx] > 95:
            star_coords.append((int(sy), int(sx)))
    star_coords = star_coords[:40]

    # Measure all methods cleanly (using equal as CPS/noise baseline and xfrc_auto as star-peak reference)
    _, ref_cps, ref_noise, _ = _compute_split_half_metrics(
        halves_out[0]["equal"][sl], halves_out[1]["equal"][sl], sky_mask, star_mask_disk, star_coords
    )
    _, _, _, ref_peaks_xfrc = _compute_split_half_metrics(
        halves_out[0]["xfrc_auto"][sl], halves_out[1]["xfrc_auto"][sl], sky_mask, star_mask_disk, star_coords, ref_cps=ref_cps, ref_noise=ref_noise
    )

    hdr_line = (
        f"{'Method':18s} | {'CPS8':>5s} {'CPS6':>5s} {'CPS4':>5s} {'CPS2.5':>6s} | "
        f"{'FRC50\"':>6s} {'FRC14\"':>6s} | {'LF_N%':>6s} {'HF_N%':>6s} | {'CR99.95':>7s} | {'W50\"':>5s} {'PkRat':>6s}"
    )
    print("\n=== Public NASA/IPAC ZTF M51 Benchmark (40 epochs, 20/20 disjoint split halves) ===")
    print("=" * len(hdr_line))
    print(hdr_line)
    print("-" * len(hdr_line))

    table: Dict[str, Any] = {}
    for m in methods:
        rec, _, _, _ = _compute_split_half_metrics(
            halves_out[0][m][sl],
            halves_out[1][m][sl],
            sky_mask,
            star_mask_disk,
            star_coords,
            ref_cps=ref_cps,
            ref_noise=ref_noise,
            ref_star_peaks=ref_peaks_xfrc,
        )
        table[m] = rec
        print(
            f"{m:18s} | {rec['CPS_8as']:5.3f} {rec['CPS_6as']:5.3f} {rec['CPS_4as']:5.3f} {rec['CPS_2p5as']:6.3f} | "
            f"{rec['frc500_arcsec']:6.2f} {rec['frc143_arcsec']:6.2f} | {rec['lf_noise_pct']:+6.1f} {rec['hf_noise_pct']:+6.1f} | "
            f"{rec['sky_cr_p9995_sigma']:7.2f} | {rec['star_w50_arcsec']:5.2f} {rec['star_peak_ratio']:6.3f}",
            flush=True,
        )
    print("=" * len(hdr_line))

    # Validate blind Cross-FRC telemetry vs. ZTF pipeline FITS headers (Half A)
    qa_a = qa_info_a["xfrc_seeing_clip"]["qa"]
    t_blind = np.asarray(qa_a["t_low"], dtype=np.float64)
    frc_blind = np.asarray(qa_a["frc_scores"], dtype=np.float64)
    zp_a = magzp_arr[idx_a]
    t_hdr_a = np.power(10.0, 0.4 * (zp_a - float(np.median(zp_a))))
    t_hdr_a /= float(np.median(t_hdr_a))
    see_a = seeing_arr[idx_a]
    rho_t = float(spearmanr(t_blind, t_hdr_a).statistic)
    rho_see = float(spearmanr(frc_blind, -see_a).statistic)
    print(
        f"\nBlind Cross-FRC vs. ZTF FITS headers (Half A, N=20):\n"
        f"  Throughput T_hat vs. MAGZP Spearman rho = {rho_t:.3f} (RMS rel diff = {np.sqrt(np.mean((t_blind/t_hdr_a - 1)**2))*100:.2f}%)\n"
        f"  Cross-FRC score vs. -SEEING Spearman rho = {rho_see:.3f}\n"
        f"  Rejected fraction: naive={qa_info_a['xfrc_naive_clip']['rejected_frac']*100:.4f}% vs. seeing-aware={qa_info_a['xfrc_seeing_clip']['rejected_frac']*100:.4f}%\n"
        f"  Auto n_angles={qa_info_a['xfrc_seeing_clip']['n_angles']} ({qa_info_a['xfrc_seeing_clip'].get('anisotropy_diag')})\n"
        f"  Sub-pixel shift med/max (px)={qa_info_a['xfrc_seeing_shift']['shift_px_med_max']}",
        flush=True,
    )

    # Render QA report PNG for real ZTF M51 Half A
    qa_png = RESULTS_DIR / "ztf_m51_qa_report.png"
    try:
        cfrc.generate_qa_report(
            qa_info_a["xfrc_seeing_shift"],
            qa_png,
            title="Public NASA/IPAC ZTF M51 (zr, Half A, N = 20 epochs) — QA report",
        )
        print(f"Saved QA report -> {qa_png}", flush=True)
    except ImportError as exc:
        print(f"Skipping QA PNG ({exc})", flush=True)

    summary = {
        "target": {"name": "M51", "ra": RA_M51, "dec": DEC_M51, "survey": "ZTF IRSA IBE", "filter": "zr", "field": FIELD_ID, "ccdid": CCD_ID, "qid": Q_ID},
        "n_epochs_total": len(selected),
        "n_epochs_per_half": len(idx_a),
        "seeing_arcsec_min_med_max": [round(float(np.min(seeing_arr)), 3), round(float(np.median(seeing_arr)), 3), round(float(np.max(seeing_arr)), 3)],
        "airmass_min_med_max": [round(float(np.min(airmass_arr)), 3), round(float(np.median(airmass_arr)), 3), round(float(np.max(airmass_arr)), 3)],
        "n_field_stars_measured": len(star_coords),
        "epoch_filefracdays": [r["filefracday"] for r in selected],
        "metrics": table,
        "blind_vs_ztf_headers_halfA": {
            "throughput_vs_magzp_spearman_rho": round(rho_t, 4),
            "throughput_rel_rms_pct": round(float(np.sqrt(np.mean((t_blind / t_hdr_a - 1.0) ** 2)) * 100.0), 3),
            "frc_score_vs_neg_seeing_spearman_rho": round(rho_see, 4),
            "naive_rejected_frac": qa_info_a["xfrc_naive_clip"]["rejected_frac"],
            "seeing_aware_rejected_frac": qa_info_a["xfrc_seeing_clip"]["rejected_frac"],
            "auto_n_angles": qa_info_a["xfrc_seeing_clip"]["n_angles"],
            "anisotropy_diag": qa_info_a["xfrc_seeing_clip"].get("anisotropy_diag"),
            "shift_px_med_max": qa_info_a["xfrc_seeing_shift"]["shift_px_med_max"],
            "odd_phase_rms_rad_min_med_max": qa_info_a["xfrc_seeing_shift"]["odd_phase_rms_rad_min_med_max"],
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_json = RESULTS_DIR / "public_ztf_m51_metrics.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved metrics -> {out_json} in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
