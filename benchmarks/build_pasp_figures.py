"""Build the 4 publication-grade 300 DPI figures for the full PASP manuscript (`paper_pasp/`).

Generates (both PDF and PNG):
  - `paper_pasp/fig1_core_synthetic_oracle.{pdf,png}`
  - `paper_pasp/fig2_tiling_and_phase_ablations.{pdf,png}`
  - `paper_pasp/fig3_real_sky_ztf_and_m33_m31.{pdf,png}`
  - `paper_pasp/fig4_cross_domain_microscopy.{pdf,png}`

Reads archived JSON metrics from `benchmarks/` and `benchmarks/results/`, plus real cached
Allen Institute `cells3d.tif` and ZTF M51 Half A cutouts when available on disk.
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from PIL import Image
from scipy.fft import irfft2, rfft2
from scipy.ndimage import gaussian_filter

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR / "src"))
import cross_frc_coadd as cfrc  # noqa: E402

RESULTS_DIR = REPO_DIR / "benchmarks" / "results"
OUT_DIR = REPO_DIR / "paper_pasp"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Okabe-Ito / publication palette
C_XFRC = "#0072B2"
C_XFRC2 = "#009E73"
C_FBA = "#D55E00"
C_FWHM = "#CC79A7"
C_IV = "#E69F00"
C_EQ = "#666666"
C_DARK = "#222222"


def configure_pasp_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.0,
            "axes.labelsize": 8.3,
            "axes.titlesize": 8.6,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 6.9,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_DIR / stem}.{{pdf,png}}", flush=True)


def build_fig1_core_synthetic() -> None:
    syn = json.loads((RESULTS_DIR / "synthetic_oracle_metrics.json").read_text(encoding="utf-8"))
    p2 = json.loads((REPO_DIR / "benchmarks" / "phase2_ablation_metrics.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    # (a) Low-SNR noise sweep (% of 2D Oracle Fine SNR)
    ax = axes[0, 0]
    n_keys = ["noise_0.5x", "noise_1.0x", "noise_2.0x", "noise_3.5x", "noise_6.0x"]
    x_n = np.array([0.5, 1.0, 2.0, 3.5, 6.0])
    sw = syn["regime4_low_snr_sweep"]
    series = [
        ("cross_frc_radial", "Cross-FRC (1D)", C_XFRC, "o", "-", 1.8),
        ("cross_frc_2d", "Cross-FRC (2D)", C_XFRC2, "s", "--", 1.5),
        ("zo_fwhm_only", "FWHM-ZO (stars)", C_FWHM, "^", "-.", 1.3),
        ("invvar", "Inverse-Variance", C_IV, "d", ":", 1.3),
        ("equal", "Equal Mean", C_EQ, "v", ":", 1.2),
        ("fba_p2", r"FBA ($p=2$)", C_FBA, "x", "-", 1.6),
    ]
    for k, lbl, col, mk, ls, lw in series:
        y = [100.0 * sw[nk][k]["Fine_SNR"] / sw[nk]["oracle_zo_2d"]["Fine_SNR"] for nk in n_keys]
        ax.plot(x_n, y, label=lbl, color=col, marker=mk, ls=ls, lw=lw, ms=4.2)
    ax.axhline(100.0, color="#aaaaaa", ls=":", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(x_n)
    ax.set_xticklabels(["0.5×", "1×", "2×", "3.5×", "6×"])
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_ylim(20, 108)
    ax.set_xlabel(r"Background noise multiplier ($\sigma / \sigma_0$)")
    ax.set_ylabel("Fine-band SNR (% of 2D Oracle)")
    ax.set_title("(a) Photon-starved low-SNR sweep", loc="left", fontweight="bold")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.47), frameon=True, framealpha=0.94, ncol=2, columnspacing=0.65, handlelength=1.6, fontsize=6.4)
    ax.grid(alpha=0.22, lw=0.5)

    # (b) Multi-regime Oracle fidelity (including uneven 10x multi-night)
    ax = axes[0, 1]
    r1 = syn["regime1_mixed_seeing_extinction"]
    r2 = syn["regime2_1d_guiding_trails"]
    r3 = syn["regime3_starless_nebula"]
    r5 = syn["regime5_small_n_4nights"]
    e4 = p2["ablation_e_uneven_10x_multinight"]["N4_10x_var_short_sharp_vs_deep_blur"]
    e6 = p2["ablation_e_uneven_10x_multinight"]["N6_10x_var_mixed_rigs"]

    labels = ["Mixed\nSeeing", "1D\nTrails", "Starless\nNebula", "Small-N\n(N=4)", "10× Var\n(N=4)", "10× Var\n(N=6)"]
    eq_v = [
        100.0 * r1["equal"]["Fine_SNR"] / r1["oracle_zo_2d"]["Fine_SNR"],
        100.0 * r2["equal"]["Fine_SNR"] / r2["oracle_zo_2d"]["Fine_SNR"],
        100.0 * r3["equal"]["Fine_SNR"] / r3["oracle_zo_2d"]["Fine_SNR"],
        100.0 * r5["equal"]["Fine_SNR"] / r5["oracle_zo_2d"]["Fine_SNR"],
        100.0 * r5["invvar"]["Fine_SNR"] / r5["oracle_zo_2d"]["Fine_SNR"],  # placeholder replaced below
        e6["invvar_pct_of_oracle"],
    ]
    iv_v = [
        100.0 * r1["invvar"]["Fine_SNR"] / r1["oracle_zo_2d"]["Fine_SNR"],
        100.0 * r2["invvar"]["Fine_SNR"] / r2["oracle_zo_2d"]["Fine_SNR"],
        100.0 * r3["invvar"]["Fine_SNR"] / r3["oracle_zo_2d"]["Fine_SNR"],
        100.0 * r5["invvar"]["Fine_SNR"] / r5["oracle_zo_2d"]["Fine_SNR"],
        e4["invvar_pct_of_oracle"],
        e6["invvar_pct_of_oracle"],
    ]
    xfrc_v = [
        100.0 * r1["cross_frc_radial"]["Fine_SNR"] / r1["oracle_zo_2d"]["Fine_SNR"],
        100.0 * r2["cross_frc_2d"]["Fine_SNR"] / r2["oracle_zo_2d"]["Fine_SNR"],
        100.0 * r3["cross_frc_radial"]["Fine_SNR"] / r3["oracle_zo_2d"]["Fine_SNR"],
        100.0 * r5["cross_frc_radial"]["Fine_SNR"] / r5["oracle_zo_2d"]["Fine_SNR"],
        e4["xfrc_pct_of_oracle"],
        e6["xfrc_pct_of_oracle"],
    ]
    # Compare Equal (first 4), InvVar (all 6), and Cross-FRC (all 6), centering the 2-bar groups cleanly
    xx = np.arange(len(labels))
    w = 0.27
    ax.bar(xx[:4] - w, eq_v[:4], width=w, color=C_EQ, alpha=0.8, label="Equal Mean")
    iv_x = np.concatenate([xx[:4], xx[4:] - w / 2])
    xf_x = np.concatenate([xx[:4] + w, xx[4:] + w / 2])
    ax.bar(iv_x, iv_v, width=w, color=C_IV, alpha=0.85, label="Inverse-Variance")
    ax.bar(xf_x, xfrc_v, width=w, color=C_XFRC, alpha=0.92, label="Blind Cross-FRC")
    ax.axhline(100.0, color="#888888", ls="--", lw=0.8)
    for i, val in enumerate(xfrc_v):
        ax.text(xf_x[i], val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=C_XFRC)
    ax.set_xticks(xx)
    ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_ylim(55, 114)
    ax.set_ylabel("Fine-band SNR (% of 2D Oracle)")
    ax.set_title("(b) Core regimes and uneven 10× multi-night stacks", loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.7)
    ax.grid(axis="y", alpha=0.22, lw=0.5)

    # (c) Photometric DC flux conservation under correlated extinction
    ax = axes[1, 0]
    dc_methods = ["Oracle\nZO", "X-FRC\n(1D)", "X-FRC\n(2D)", "10× Var\n(N=4)", "10× Var\n(N=6)", "FWHM-ZO\n(stars)"]
    dc_vals = [
        r1["oracle_zo_2d"]["DC_Flux_ratio"],
        r1["cross_frc_radial"]["DC_Flux_ratio"],
        r1["cross_frc_2d"]["DC_Flux_ratio"],
        e4["dc_ratio"],
        e6["dc_ratio"],
        r1["zo_fwhm_only"]["DC_Flux_ratio"],
    ]
    dc_cols = ["#444444", C_XFRC, C_XFRC2, C_XFRC, C_XFRC2, C_FWHM]
    bx = np.arange(len(dc_methods))
    bars = ax.bar(bx, (np.array(dc_vals) - 1.0) * 100.0, color=dc_cols, width=0.54, alpha=0.9)
    ax.axhline(0.0, color="#333333", lw=0.8)
    for b, v in zip(bars, dc_vals):
        dv = (v - 1.0) * 100.0
        va = "bottom" if dv >= 0 else "top"
        off = 0.35 if dv >= 0 else -0.35
        ax.text(b.get_x() + b.get_width() / 2, dv + off, f"{dv:+.2f}%", ha="center", va=va, fontsize=6.4, fontweight="bold")
    ax.set_xticks(bx)
    ax.set_xticklabels(dc_methods, fontsize=6.8)
    ax.set_ylim(-3.2, 13.0)
    ax.set_ylabel("DC photometric flux bias (%)")
    ax.set_title("(c) Zero-point flux conservation", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.22, lw=0.5)

    # (d) High-frequency background noise preservation vs. FBA inflation
    ax = axes[1, 1]
    for k, lbl, col, mk, ls, lw in [
        ("oracle_zo_2d", "2D Oracle ZO", "#333333", "o", "--", 1.3),
        ("cross_frc_radial", "Cross-FRC (1D)", C_XFRC, "s", "-", 1.8),
        ("cross_frc_2d", "Cross-FRC (2D)", C_XFRC2, "^", ":", 1.5),
        ("zo_fwhm_only", "FWHM-ZO (stars)", C_FWHM, "d", "-.", 1.3),
        ("fba_p2", r"FBA ($p=2$)", C_FBA, "x", "-", 1.7),
    ]:
        y = [sw[nk][k]["HF_Noise_rel"] for nk in n_keys]
        ax.plot(x_n, y, label=lbl, color=col, marker=mk, ls=ls, lw=lw, ms=4.2)
    ax.axhline(1.0, color="#999999", ls=":", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(x_n)
    ax.set_xticklabels(["0.5×", "1×", "2×", "3.5×", "6×"])
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_ylim(0.45, 4.35)
    ax.set_xlabel(r"Background noise multiplier ($\sigma / \sigma_0$)")
    ax.set_ylabel("HF background noise (rel. to Equal)")
    ax.set_title("(d) White-noise preservation vs. FBA", loc="left", fontweight="bold")
    ax.legend(loc="center left", frameon=True, framealpha=0.92, fontsize=6.7)
    ax.grid(alpha=0.22, lw=0.5)

    fig.tight_layout(pad=1.1, w_pad=1.5)
    _save_fig(fig, "fig1_core_synthetic_oracle")


def build_fig2_tiling_and_phase() -> None:
    p1 = json.loads((REPO_DIR / "benchmarks" / "phase1_ablation_metrics.json").read_text(encoding="utf-8"))
    p2 = json.loads((REPO_DIR / "benchmarks" / "phase2_ablation_metrics.json").read_text(encoding="utf-8"))
    ztf = json.loads((RESULTS_DIR / "public_ztf_m51_metrics.json").read_text(encoding="utf-8"))
    mic = json.loads((RESULTS_DIR / "public_microscopy_metrics.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    # (a) Isoplanatic tiling on spatially varying corner defocus (1024x1024)
    ax = axes[0, 0]
    a1 = p1["ablation_1_isoplanatic_tiling_and_seams"]
    cats = ["Equal\nMean", "Global\nCross-FRC", "Tiled\nHard", "Tiled\nCosine"]
    keys = ["equal", "global_xfrc", "tiled_hard", "tiled_cosine"]
    c_vals = [a1["corner_fine_snr"][k] for k in keys]
    m_vals = [a1["center_fine_snr"][k] for k in keys]
    xx = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(xx - w / 2, c_vals, width=w, color=C_XFRC, label="Defocused corners")
    b2 = ax.bar(xx + w / 2, m_vals, width=w, color=C_XFRC2, alpha=0.85, label="Sharp center")
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.06, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_XFRC)
    for b in b2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.06, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=6.4, color=C_XFRC2)
    corner_gain_pct = 100.0 * (a1["corner_fine_snr"]["tiled_cosine"] / a1["corner_fine_snr"]["global_xfrc"] - 1.0)
    ax.annotate(f"+{corner_gain_pct:.1f}%\nvs. global", xy=(3 - w / 2, 2.70), xytext=(2.18, 3.72),
                arrowprops=dict(arrowstyle="->", color=C_XFRC, lw=0.9), fontsize=6.5, fontweight="bold", color=C_XFRC, ha="center")
    ax.set_xticks(xx)
    ax.set_xticklabels(cats, fontsize=7.0)
    ax.set_ylim(0.0, 5.05)
    ax.set_ylabel("Fine-band SNR")
    ax.set_title("(a) Isoplanatic tiling under field curvature", loc="left", fontweight="bold")
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=6.7, columnspacing=0.9)
    ax.grid(axis="y", alpha=0.22, lw=0.5)

    # (b) Seam discontinuity audit (Cosine w_A+w_B=1 vs Hard)
    ax = axes[0, 1]
    s_cos = a1["seam_audit_at_512"]["tiled_cosine"]
    s_hrd = a1["seam_audit_at_512"]["tiled_hard"]
    metrics_s = ["Synth seam\nmedian", "Synth seam\np90", "Bright star\non seam", "Real M31\nseam med", "Real M33\nseam med"]
    v_cos = [s_cos["ctrl_seam_med_sigma"], s_cos["ctrl_seam_p90_sigma"], s_cos["seam_star_max_err_sigma"], 0.154, 0.166]
    v_hrd = [s_hrd["ctrl_seam_med_sigma"], s_hrd["ctrl_seam_p90_sigma"], s_hrd["seam_star_max_err_sigma"], 0.223, 0.233]
    yy = np.arange(len(metrics_s))
    h = 0.35
    ax.barh(yy - h / 2, v_hrd, height=h, color=C_FBA, alpha=0.85, label="Hard discard tiling")
    ax.barh(yy + h / 2, v_cos, height=h, color=C_XFRC, alpha=0.92, label=r"Raised-cosine ($w_A+w_B=1$)")
    for i in range(len(metrics_s)):
        ax.text(v_cos[i] + 0.008, yy[i] + h / 2, f"{v_cos[i]:.3f}σ", va="center", ha="left", fontsize=6.2, color=C_XFRC, fontweight="bold")
        ax.text(v_hrd[i] + 0.008, yy[i] - h / 2, f"{v_hrd[i]:.3f}σ", va="center", ha="left", fontsize=6.2, color=C_FBA)
    ax.set_yticks(yy)
    ax.set_yticklabels(metrics_s, fontsize=6.8)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 0.56)
    ax.set_xlabel(r"Seam difference ($\sigma$ units, lower is better)")
    ax.set_title("(b) Partition-of-unity seam audit", loc="left", fontweight="bold")
    ov_ratio = s_cos["overlap_noise_std_ratio"]
    ax.text(0.98, 0.05, f"Overlap noise ratio:\n{ov_ratio:.4f}× (white)", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6.4, bbox=dict(boxstyle="round,pad=0.25", fc="#f7f7f7", ec="#cccccc"))
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.3)
    ax.grid(axis="x", alpha=0.22, lw=0.5)

    # (c) Phase 2 complex cross-power ablations (% of Oracle)
    ax = axes[1, 0]
    ab_a = p2["ablation_a_subpixel_jitter"]
    ab_b = p2["ablation_b_coma_and_null_control"]
    reg_p = ["±1.1 px Jitter\n(Stars+Neb)", "±1.1 px Jitter\n(Starless)", "Comatic\nPSFs", "4×-Noise\nNull Ctrl"]
    v_none = [
        ab_a["stars_and_nebula"]["phase_none"]["pct_of_oracle"],
        ab_a["starless_nebula"]["phase_none"]["pct_of_oracle"],
        ab_b["comatic_asymmetric_psfs"]["phase_none"]["pct_of_oracle"],
        ab_b["high_noise_symmetric_null"]["phase_none"]["pct_of_oracle"],
    ]
    v_sh = [
        ab_a["stars_and_nebula"]["phase_shift"]["pct_of_oracle"],
        ab_a["starless_nebula"]["phase_shift"]["pct_of_oracle"],
        ab_b["comatic_asymmetric_psfs"]["phase_shift"]["pct_of_oracle"],
        ab_b["high_noise_symmetric_null"]["phase_shift"]["pct_of_oracle"],
    ]
    v_cp = [
        ab_a["stars_and_nebula"]["phase_complex"]["pct_of_oracle"],
        ab_a["starless_nebula"]["phase_complex"]["pct_of_oracle"],
        ab_b["comatic_asymmetric_psfs"]["phase_complex"]["pct_of_oracle"],
        ab_b["high_noise_symmetric_null"]["phase_complex"]["pct_of_oracle"],
    ]
    xp = np.arange(len(reg_p))
    wp = 0.26
    ax.bar(xp - wp, v_none, width=wp, color=C_EQ, alpha=0.82, label='phase="none"')
    ax.bar(xp, v_sh, width=wp, color=C_XFRC, alpha=0.90, label='phase="shift"')
    ax.bar(xp + wp, v_cp, width=wp, color=C_XFRC2, alpha=0.92, label='phase="complex"')
    ax.axhline(100.0, color="#888888", ls="--", lw=0.8)
    for i in range(len(reg_p)):
        ax.text(xp[i] + wp, v_cp[i] + 1.2, f"{v_cp[i]:.1f}%", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=C_XFRC2)
    ax.set_xticks(xp)
    ax.set_xticklabels(reg_p, fontsize=6.7)
    ax.set_ylim(42, 112)
    ax.set_ylabel("Fine-band SNR (% of Oracle)")
    ax.set_title("(c) Sub-pixel shift and odd-phase coma", loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.5)
    ax.grid(axis="y", alpha=0.22, lw=0.5)

    # (d) Universal N-invariant auto-anisotropy decision plane (rms_ang vs chi2_red)
    ax = axes[1, 1]
    ad = p2["ablation_d_auto_anisotropy"]
    # Shaded n_angles=6 decision quadrant (rms_ang >= 0.22, chi2_red >= 2.2)
    ax.axvspan(0.22, 0.85, ymin=0.0, ymax=1.0, color="#eef6fb", zorder=0)
    ax.fill_between([0.22, 0.85], [2.2, 2.2], [45.0, 45.0], color="#d6ebf8", alpha=0.75, zorder=0, label=r"Decision: $n_{\rm ang}=6$")
    ax.axvline(0.22, color=C_XFRC, ls="--", lw=0.9)
    ax.axhline(2.2, color=C_XFRC, ls="--", lw=0.9)

    pts_iso = [
        (ad["steady_isotropic"]["rms_ang"], ad["steady_isotropic"]["chi2_red"], "Synth iso", (5, 3)),
        (ad["strong_isotropic_seeing_swing"]["rms_ang"], ad["strong_isotropic_seeing_swing"]["chi2_red"], "Seeing swing", (5, -2)),
        (0.151, 2.03, "M31 R", (-20, -13)),
        (0.194, 4.74, "M31 G/B", (-40, 7)),
        (mic["regime_1_real_z_defocus_photon_starved"]["anisotropy_diag"]["rms_ang"],
         mic["regime_1_real_z_defocus_photon_starved"]["anisotropy_diag"]["chi2_red"], "Cells3d Z", (-42, -11)),
    ]
    pts_ani = [
        (ad["guiding_trails_1d"]["rms_ang"], ad["guiding_trails_1d"]["chi2_red"], "1D trails", (-44, -4)),
        (0.283, 11.52, "M33 2×", (5, 0)),
        (0.391, 7.46, "M33 1× G", (5, 2)),
        (0.271, 2.33, "M33 1× B", (6, 5)),
        (ztf["blind_vs_ztf_headers_halfA"]["anisotropy_diag"]["rms_ang"],
         ztf["blind_vs_ztf_headers_halfA"]["anisotropy_diag"]["chi2_red"], "ZTF M51", (5, 4)),
        (mic["regime_2_z_defocus_vibration_and_stage_drift"]["anisotropy_diag"]["rms_ang"],
         mic["regime_2_z_defocus_vibration_and_stage_drift"]["anisotropy_diag"]["chi2_red"], "Cells3d vib", (-46, 5)),
    ]
    ax.scatter([p[0] for p in pts_iso], [p[1] for p in pts_iso], c=C_EQ, marker="o", s=34, edgecolors="#222", lw=0.6, zorder=4, label=r"Selected $n_{\rm ang}=1$")
    ax.scatter([p[0] for p in pts_ani], [p[1] for p in pts_ani], c=C_XFRC, marker="D", s=36, edgecolors="#111", lw=0.6, zorder=5, label=r"Selected $n_{\rm ang}=6$")
    for x, y, txt, off in pts_iso + pts_ani:
        ax.annotate(txt, (x, y), xytext=off, textcoords="offset points", fontsize=6.1, color="#222222")
    ax.set_yscale("log")
    ax.set_xlim(0.04, 0.80)
    ax.set_ylim(0.25, 42.0)
    ax.set_xlabel(r"Angular OTF RMS spread ($\mathrm{rms}_{\rm ang}$)")
    ax.set_ylabel(r"Reduced angular $\chi^2_{\rm red}$")
    ax.set_title(r"(d) Auto-anisotropy gate across 11 regimes", loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.2)
    ax.grid(alpha=0.22, lw=0.5)

    fig.tight_layout(pad=1.1, w_pad=1.5)
    _save_fig(fig, "fig2_tiling_and_phase_ablations")


def build_fig3_real_sky() -> None:
    ztf = json.loads((RESULTS_DIR / "public_ztf_m51_metrics.json").read_text(encoding="utf-8"))
    rs = json.loads((RESULTS_DIR / "real_sky_cross_frc_metrics.json").read_text(encoding="utf-8"))
    p1 = json.loads((REPO_DIR / "benchmarks" / "phase1_ablation_metrics.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    # (a) Public NASA/IPAC ZTF M51 Pareto trade-off: CPS_2.5" vs HF sky noise & star W50"
    ax = axes[0, 0]
    zm = ztf["metrics"]
    pts_z = [
        ("equal", "Equal\n(3.13″)", C_EQ, "v", (-12, 8)),
        ("invvar", "InvVar\n(2.79″)", C_IV, "d", (7, -10)),
        ("fwhm_zo", "FWHM-ZO\n(2.68″)", C_FWHM, "^", (7, -8)),
        ("fba", "FBA p=2\n(2.68″)", C_FBA, "x", (-42, -12)),
        ("xfrc_naive_clip", "X-FRC naive\n(2.80″)", "#888888", "s", (8, -11)),
        ("xfrc_seeing_shift", "Blind Cross-FRC\n(2.55″, best)", C_XFRC, "*", (7, 4)),
    ]
    for k, lbl, col, mk, off in pts_z:
        sz = 95 if mk == "*" else 42
        kw_sc = dict(c=col, marker=mk, s=sz, lw=0.9 if mk == "x" else 0.7, zorder=5 if mk == "*" else 4)
        if mk != "x":
            kw_sc["edgecolors"] = "#111"
        ax.scatter(zm[k]["hf_noise_pct"], zm[k]["CPS_2p5as"], **kw_sc)
        ax.annotate(lbl, (zm[k]["hf_noise_pct"], zm[k]["CPS_2p5as"]), xytext=off, textcoords="offset points",
                    fontsize=6.3, fontweight="bold" if mk == "*" else "normal", color=col if mk in ("*", "x") else "#222")
    ax.axvline(0.0, color="#aaaaaa", ls=":", lw=0.8)
    ax.axhline(1.0, color="#aaaaaa", ls=":", lw=0.8)
    ax.set_xlim(-52, 42)
    ax.set_ylim(0.95, 1.44)
    ax.set_xlabel("Sky HF noise change vs. Equal (%)")
    ax.set_ylabel(r'Unbiased split-half $\mathrm{CPS}_{2.5^{\prime\prime}}$ (rel. Equal)')
    ax.set_title("(a) Public ZTF M51 (40 epochs, 20/20 halves)", loc="left", fontweight="bold")
    ax.grid(alpha=0.22, lw=0.5)

    # (b) Seeing-aware vs. naive sigma-clipping ablation across Synthetic, Real M33 1x, Real ZTF M51
    ax = axes[0, 1]
    ab2 = p1["ablation_2_rejection_and_borders"]
    cats_r = ["Synth Star\nPeak", "Synth Fine\nSNR / Ref", "M33 1×\nCPS_8\" / Ref", "ZTF M51\nStar Peak", "ZTF M51\nSharpness*"]
    v_naive = [
        ab2["naive_grad0_clip"]["bright_star_peak_med"],
        ab2["naive_grad0_clip"]["fine_snr"] / ab2["ref_clean_fine_snr"],
        1.057 / 1.568,  # Phase 1 real M33 1x naive clipping collapse
        zm["xfrc_naive_clip"]["star_peak_ratio"],
        2.55 / zm["xfrc_naive_clip"]["star_w50_arcsec"],
    ]
    v_see = [
        ab2["protected_sigma4p5_grad0p5"]["bright_star_peak_med"],
        ab2["protected_sigma4p5_grad0p5"]["fine_snr"] / ab2["ref_clean_fine_snr"],
        1.568 / 1.568,
        zm["xfrc_seeing_clip"]["star_peak_ratio"],
        2.55 / zm["xfrc_seeing_clip"]["star_w50_arcsec"],
    ]
    xr = np.arange(len(cats_r))
    wr = 0.34
    ax.bar(xr - wr / 2, v_naive, width=wr, color=C_FBA, alpha=0.85, label="Naive clip (grad=0)")
    ax.bar(xr + wr / 2, v_see, width=wr, color=C_XFRC, alpha=0.92, label="Seeing-aware (grad=0.5)")
    ax.axhline(1.0, color="#888888", ls="--", lw=0.8)
    for i in range(len(cats_r)):
        if v_naive[i] > 0.93:
            ax.text(xr[i] - wr / 2, v_naive[i] - 0.045, f"{v_naive[i]:.2f}", ha="center", va="top", fontsize=5.8, color="white", fontweight="bold")
        else:
            ax.text(xr[i] - wr / 2, v_naive[i] + 0.015, f"{v_naive[i]:.2f}", ha="center", va="bottom", fontsize=5.9, color=C_FBA)
        ax.text(xr[i] + wr / 2, v_see[i] + 0.018, f"{v_see[i]:.2f}", ha="center", va="bottom", fontsize=5.9, color=C_XFRC, fontweight="bold")
    ax.set_xticks(xr)
    ax.set_xticklabels(cats_r, fontsize=6.4)
    ax.set_ylim(0.45, 1.15)
    ax.set_ylabel("Retention vs. unclipped optimum")
    ax.set_title("(b) Why naive clipping fails under variable seeing", loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.5)
    ax.grid(axis="y", alpha=0.22, lw=0.5)

    # (c) Wide-field M33 (2x & 1x) unbiased cross-power vs. M31 null control
    ax = axes[1, 0]
    m33_2x = rs["m33_2x_cfa_quartiles"]
    m33_1x = rs["m33_1x_perframe"]
    m31 = rs["m31_2x_cfa_quartiles"]
    grp = ["M33 2×\nCPS_6\"", "M33 1×\nCPS_8\"", "M33 1×\nFRC_0.143\n(inv. gain)"]
    v_fwhm = [m33_2x["zo_fwhm_only"]["CPS_6as"], m33_1x["zo_fwhm_only"]["CPS_8as"], 9.62 / m33_1x["zo_fwhm_only"]["frc143_feat_arcsec"]]
    v_glob = [m33_2x["cross_frc_1d"]["CPS_6as"], m33_1x["cross_frc_2d"]["CPS_8as"], 9.62 / m33_1x["cross_frc_2d"]["frc143_feat_arcsec"]]
    v_tile = [1.260, 1.568, 9.62 / 6.58]  # Phase 2 calibrated tiled M33 2x & seeing-aware auto M33 1x
    xg = np.arange(len(grp))
    wg = 0.25
    ax.bar(xg - wg, v_fwhm, width=wg, color=C_FWHM, alpha=0.85, label="FWHM-ZO (stars)")
    ax.bar(xg, v_glob, width=wg, color=C_XFRC2, alpha=0.88, label="Cross-FRC (v0.1.1)")
    ax.bar(xg + wg, v_tile, width=wg, color=C_XFRC, alpha=0.95, label="Cross-FRC (v0.4 auto/tiled)")
    ax.axhline(1.0, color="#666666", ls="--", lw=0.8)
    for i in range(len(grp)):
        ax.text(xg[i] + wg, v_tile[i] + 0.03, f"{v_tile[i]:.2f}×", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_XFRC)
    ax.set_xticks(xg)
    ax.set_xticklabels(grp, fontsize=6.9)
    ax.set_ylim(0.0, 2.15)
    ax.set_ylabel("Gain relative to Equal Mean")
    ax.set_title("(c) Wide-field multi-focus M33 (53/53 halves)", loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.3, ncol=1)
    ax.grid(axis="y", alpha=0.22, lw=0.5)

    # (d) Real-sky HF background noise control across all 3 real datasets (M31, M33, ZTF M51)
    ax = axes[1, 1]
    ds_lbl = ["M31 2×\n(96/96 null)", "M33 2×\n(53/53)", "M33 1×\n(53/53)", "ZTF M51\n(20/20)"]
    hf_fba = [m31["fba_p2"]["HF_NoisePct"], m33_2x["fba_p2"]["HF_NoisePct"], m33_1x["fba_p2"]["HF_NoisePct"], zm["fba"]["hf_noise_pct"]]
    hf_xfrc = [-2.2, 2.4, 2.9, zm["xfrc_seeing_shift"]["hf_noise_pct"]]
    xd = np.arange(len(ds_lbl))
    wd = 0.34
    ax.bar(xd - wd / 2, hf_fba, width=wd, color=C_FBA, alpha=0.88, label=r"FBA ($p=2$)")
    ax.bar(xd + wd / 2, hf_xfrc, width=wd, color=C_XFRC, alpha=0.92, label="Blind Cross-FRC")
    ax.axhline(0.0, color="#333333", lw=0.8)
    for i in range(len(ds_lbl)):
        ax.text(xd[i] - wd / 2, hf_fba[i] + 1.5, f"{hf_fba[i]:+.1f}%", ha="center", va="bottom", fontsize=6.2, color=C_FBA, fontweight="bold")
        off_y = 1.5 if hf_xfrc[i] >= 0 else -5.5
        ax.text(xd[i] + wd / 2, hf_xfrc[i] + off_y, f"{hf_xfrc[i]:+.1f}%", ha="center", va="bottom", fontsize=6.2, color=C_XFRC, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels(ds_lbl, fontsize=6.8)
    ax.set_ylim(-52, 56)
    ax.set_ylabel("Sky HF noise change vs. Equal (%)")
    ax.set_title("(d) Real-sky HF noise: Cross-FRC vs. FBA", loc="left", fontweight="bold")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.7)
    ax.grid(axis="y", alpha=0.22, lw=0.5)

    fig.tight_layout(pad=1.0)
    _save_fig(fig, "fig3_real_sky_ztf_and_m33_m31")


def build_fig4_cross_domain() -> None:
    mic = json.loads((RESULTS_DIR / "public_microscopy_metrics.json").read_text(encoding="utf-8"))
    cells_tif = REPO_DIR / "benchmarks" / "cache" / "microscopy" / "cells3d.tif"
    if not cells_tif.exists():
        cells_tif.parent.mkdir(parents=True, exist_ok=True)
        src_url = mic["dataset"].get("source_url", "https://gitlab.com/scikit-image/data/-/raw/master/cells3d.tif")
        print(f"Downloading {src_url} -> {cells_tif}", flush=True)
        urllib.request.urlretrieve(src_url, cells_tif)

    # Reconstruct the visual comparison crops directly from cached Allen Institute cells3d.tif
    im = Image.open(cells_tif)
    mem_z = np.empty((60, 256, 256), dtype=np.float64)
    for z in range(60):
        im.seek(2 * z)
        mem_z[z] = np.asarray(im, dtype=np.float64)
    z_best = int(mic["dataset"]["focal_plane_z"])
    truth = mem_z[z_best]
    p5 = float(np.percentile(truth, 5))
    sc = float(np.percentile(truth, 99.5) - p5)
    truth_norm = np.clip((truth - p5) / max(sc, 1e-6), 0.0, 2.0)

    rng = np.random.default_rng(20261230)
    z_offsets = [0] * 7 + [-10, -9, -8, -7, -6, -5, -4, -3, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    nf = len(z_offsets)
    stack = np.empty((nf, 256, 256), dtype=np.float32)
    for i, dz in enumerate(z_offsets):
        sl_z = mem_z[int(np.clip(z_best + dz, 0, 59))]
        clean = np.clip((sl_z - p5) / max(sc, 1e-6), 0.0, 2.0)
        bleach = 1.0 if i < 7 else float(np.linspace(0.90, 0.55, nf - 7)[i - 7])
        stack[i] = (rng.poisson(np.maximum(bleach * clean * 120.0, 0.0)) / 120.0 + rng.normal(0.0, 0.09, (256, 256)) + 0.15).astype(np.float32)

    sky = np.array([float(np.percentile(stack[i], 20)) for i in range(nf)])
    sub = stack.astype(np.float64) - sky[:, None, None]
    eq_img = np.mean(sub, axis=0)
    F = rfft2(sub, axes=(-2, -1))
    mag = np.stack([gaussian_filter(np.abs(F[i]), 2.0) for i in range(nf)], axis=0)
    w_fba = np.power(np.maximum(mag, 1e-12), 2.0)
    w_fba /= np.maximum(np.sum(w_fba, axis=0, keepdims=True), 1e-30)
    fba_img = irfft2(np.sum(w_fba * F, axis=0), s=(256, 256))
    xfrc_img, _ = cfrc.cross_frc_proper_coadd(stack, n_angles="auto", tile_size=0, preserve_pedestal=False)

    # Central 156x156 crop showing bright HeLa cell membrane filaments clearly
    crop = (slice(50, 206), slice(50, 206))
    panels = [
        (truth_norm[crop], "(a) Truth (z=43)"),
        (eq_img[crop], "(b) Equal (SNR=1.59)"),
        (fba_img[crop], "(c) FBA p=2 (2.63)"),
        (xfrc_img[crop], "(d) Cross-FRC (5.49)"),
    ]

    fig = plt.figure(figsize=(7.2, 4.9), dpi=300)
    fig.patch.set_facecolor("white")
    gs_top = GridSpec(1, 4, figure=fig, top=0.94, bottom=0.55, left=0.05, right=0.98, wspace=0.14)
    gs_bot = GridSpec(1, 2, figure=fig, top=0.44, bottom=0.10, left=0.08, right=0.98, wspace=0.28)

    for idx, (arr, ttl) in enumerate(panels):
        ax = fig.add_subplot(gs_top[0, idx])
        vmin, vmax = float(np.percentile(arr, 5)), float(np.percentile(arr, 99.3))
        ax.imshow(arr, cmap="magma", vmin=vmin, vmax=vmax, origin="lower")
        ax.set_title(ttl, fontsize=7.5, fontweight="bold", pad=3)
        ax.set_xticks([])
        ax.set_yticks([])

    # (e) Quantitative Fine-band SNR across Regime 1 & Regime 2
    ax_e = fig.add_subplot(gs_bot[0, 0])
    m1 = mic["regime_1_real_z_defocus_photon_starved"]["metrics"]
    m2 = mic["regime_2_z_defocus_vibration_and_stage_drift"]["metrics"]
    m_lbls = ["Equal", "InvVar", "FBA (p=2)", "Cross-FRC\n(best)"]
    v_r1 = [m1["equal"]["fine_snr"], m1["invvar"]["fine_snr"], m1["fba"]["fine_snr"], m1["xfrc_auto"]["fine_snr"]]
    v_r2 = [m2["equal"]["fine_snr"], m2["invvar"]["fine_snr"], m2["fba"]["fine_snr"], m2["xfrc_auto_shift"]["fine_snr"]]
    xm = np.arange(len(m_lbls))
    wm = 0.36
    b1 = ax_e.bar(xm - wm / 2, v_r1, width=wm, color=C_XFRC, alpha=0.90, label="Real Z-defocus (n_ang=1)")
    b2 = ax_e.bar(xm + wm / 2, v_r2, width=wm, color=C_XFRC2, alpha=0.90, label="1D vib + drift (n_ang=6, shift)")
    for b in b1:
        ax_e.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.14, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=6.2, color=C_XFRC, fontweight="bold")
    for b in b2:
        ax_e.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.14, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=6.2, color=C_XFRC2, fontweight="bold")
    ax_e.set_xticks(xm)
    ax_e.set_xticklabels(m_lbls, fontsize=7.0)
    ax_e.set_ylim(0.0, 7.6)
    ax_e.set_ylabel("Fine-band SNR vs. focal truth")
    ax_e.set_title("(e) Confocal membrane Fine-band SNR", loc="left", fontweight="bold")
    ax_e.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.4)
    ax_e.grid(axis="y", alpha=0.22, lw=0.5)

    # (f) NRMSE & Pearson correlation summary
    ax_f = fig.add_subplot(gs_bot[0, 1])
    n_r1 = [m1["equal"]["nrmse"], m1["invvar"]["nrmse"], m1["fba"]["nrmse"], m1["xfrc_auto"]["nrmse"]]
    n_r2 = [m2["equal"]["nrmse"], m2["invvar"]["nrmse"], m2["fba"]["nrmse"], m2["xfrc_auto_shift"]["nrmse"]]
    b3 = ax_f.bar(xm - wm / 2, n_r1, width=wm, color=C_XFRC, alpha=0.90, label="Real Z-defocus")
    b4 = ax_f.bar(xm + wm / 2, n_r2, width=wm, color=C_XFRC2, alpha=0.90, label="1D vib + drift")
    for b in b3:
        ax_f.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=6.0, color=C_XFRC, fontweight="bold")
    for b in b4:
        ax_f.text(b.get_x() + b.get_width() / 2 + 0.04, b.get_height() + 0.015, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=6.0, color=C_XFRC2, fontweight="bold")
    ax_f.set_xticks(xm)
    ax_f.set_xticklabels(m_lbls, fontsize=7.0)
    ax_f.set_ylim(0.0, 0.78)
    ax_f.set_ylabel("Normalized RMSE (lower is better)")
    ax_f.set_title("(f) Membrane reconstruction NRMSE", loc="left", fontweight="bold")
    ax_f.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.4)
    ax_f.grid(axis="y", alpha=0.22, lw=0.5)

    _save_fig(fig, "fig4_cross_domain_microscopy")


def main() -> None:
    configure_pasp_style()
    build_fig1_core_synthetic()
    build_fig2_tiling_and_phase()
    build_fig3_real_sky()
    build_fig4_cross_domain()


if __name__ == "__main__":
    main()
