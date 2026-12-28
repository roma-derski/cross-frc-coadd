"""Build the single 2x2 publication figure (`fig1_cross_frc_coadd.pdf` and `.png`)
from archived benchmark outputs in `benchmarks/results/`.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

REPO_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_DIR / "benchmarks" / "results"
PAPER_DIR = REPO_DIR / "paper"


def configure_aas_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.2,
            "axes.labelsize": 8.4,
            "axes.titlesize": 8.8,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    configure_aas_style()
    syn = json.loads((RESULTS_DIR / "synthetic_oracle_metrics.json").read_text(encoding="utf-8"))
    real = json.loads((RESULTS_DIR / "real_sky_cross_frc_metrics.json").read_text(encoding="utf-8"))
    s_arr = np.load(RESULTS_DIR / "synthetic_plot_arrays.npz")
    r_arr = np.load(RESULTS_DIR / "real_sky_plot_arrays.npz")

    C_ORAC = "#111111"
    C_2D = "#0072B2"
    C_1D = "#009E73"
    C_ZO = "#E69F00"
    C_EQ = "#6E6E6E"
    C_IV = "#CC79A7"
    C_FBA = "#D55E00"

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.05), dpi=300)
    plt.subplots_adjust(left=0.085, right=0.98, bottom=0.085, top=0.925, wspace=0.32, hspace=0.38)

    # Panel (a): Low-SNR robustness sweep
    ax = axes[0, 0]
    mults = [0.5, 1.0, 2.0, 3.5, 6.0]
    x_idx = np.arange(len(mults))
    sweep = syn["regime4_low_snr_sweep"]

    def _pct_orac(m_key: str) -> np.ndarray:
        return np.array(
            [100.0 * sweep[f"noise_{m:.1f}x"][m_key]["Fine_SNR"] / sweep[f"noise_{m:.1f}x"]["oracle_zo_2d"]["Fine_SNR"] for m in mults]
        )

    ax.axhline(100.0, color=C_ORAC, ls="--", lw=1.1, label="2D Oracle ZO (100%)")
    y_1d = _pct_orac("cross_frc_radial")
    y_2d = _pct_orac("cross_frc_2d")
    y_eq = _pct_orac("equal")
    y_iv = _pct_orac("invvar")
    y_fba = _pct_orac("fba_p2")

    ax.plot(x_idx, y_1d, "-o", color=C_1D, lw=1.65, ms=4.2, label="Blind Cross-FRC 1D")
    ax.plot(x_idx, y_2d, "-s", color=C_2D, lw=1.25, ms=3.5, alpha=0.85, label="Blind Cross-FRC 2D")
    ax.plot(x_idx, y_iv, ":^", color=C_IV, lw=1.2, ms=3.6, label=r"Inverse-Variance ($1/\sigma_i^2$)")
    ax.plot(x_idx, y_eq, ":d", color=C_EQ, lw=1.2, ms=3.5, label="Equal Mean")
    ax.plot(x_idx, y_fba, "--v", color=C_FBA, lw=1.35, ms=4.0, label=r"FBA ($|F_i|^2$, noisy bias)")

    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"{m:g}×" for m in mults])
    ax.set_xlabel("Single-Frame Background Noise Multiplier")
    ax.set_ylabel("Fine-Band SNR (% of 2D Oracle)")
    ax.set_ylim(22, 108)
    ax.grid(True, alpha=0.22, lw=0.5)
    ax.set_title("(a) Low-SNR Robustness (Seeing + Extinction)", fontweight="bold", pad=6)
    ax.annotate(
        f"{y_1d[-1]:.1f}% of Oracle",
        xy=(x_idx[-1], y_1d[-1]),
        xytext=(x_idx[-1] - 1.75, y_1d[-1] - 12.0),
        fontsize=6.9,
        color=C_1D,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_1D, lw=0.8),
    )
    ax.annotate(
        f"FBA collapse ({y_fba[-1]:.0f}%)",
        xy=(x_idx[-1], y_fba[-1]),
        xytext=(x_idx[-1] - 1.65, y_fba[-1] + 15.5),
        fontsize=6.8,
        color=C_FBA,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_FBA, lw=0.8),
    )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.01, 0.01),
        frameon=True,
        framealpha=0.94,
        edgecolor="#CCCCCC",
        fontsize=6.3,
        handlelength=1.8,
        borderpad=0.35,
        labelspacing=0.3,
    )

    # Panel (b): 1D guiding trails + recovered 2D weight inset
    ax = axes[0, 1]
    r2 = syn["regime2_1d_guiding_trails"]
    or_f = r2["oracle_zo_2d"]["Fine_SNR"]
    methods_b = [
        ("equal", "Equal", C_EQ),
        ("fba_p2", r"FBA ($|F|^2$)", C_FBA),
        ("zo_fwhm_only", "FWHM ZO", C_ZO),
        ("cross_frc_radial", "XFRC 1D", C_1D),
        ("cross_frc_2d", "XFRC 2D", C_2D),
        ("oracle_zo_2d", "Oracle 2D", C_ORAC),
    ]
    y_pos = np.arange(len(methods_b))
    fine_pcts = [100.0 * r2[k]["Fine_SNR"] / or_f for k, _, _ in methods_b]
    cols_b = [c for _, _, c in methods_b]

    bars = ax.barh(y_pos, fine_pcts, height=0.56, color=cols_b, alpha=0.88, edgecolor="#222222", lw=0.5)
    ax.axvline(100.0, color=C_ORAC, ls="--", lw=0.9, alpha=0.7)
    for idx, (bar, pct) in enumerate(zip(bars, fine_pcts)):
        ax.text(
            pct + 0.9,
            bar.get_y() + bar.get_height() * 0.5,
            f"{pct:.1f}%",
            va="center",
            ha="left",
            fontsize=6.8,
            fontweight="bold" if idx in (4, 5) else "normal",
            color=cols_b[idx] if idx != 0 else "#333333",
            bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=0.6) if idx in (2, 3, 4) else None,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl, _ in methods_b])
    ax.set_xlim(68, 126)
    ax.set_xlabel("Fine-Band SNR (% of 2D Anisotropic Oracle)")
    ax.grid(True, axis="x", alpha=0.22, lw=0.5)
    ax.set_title("(b) 1D Guiding Trails (30/40 Trailed 6.5×2 px)", fontweight="bold", pad=6)

    q_half = s_arr["r2_est_q2d_f10"]
    H_s = q_half.shape[0]
    q_full = np.zeros((H_s, H_s), dtype=np.float64)
    q_full[:, : H_s // 2 + 1] = q_half
    q_neg = q_half[:, 1 : H_s // 2]
    q_full[1:, H_s // 2 + 1 :] = q_neg[:0:-1, ::-1]
    q_full[0, H_s // 2 + 1 :] = q_neg[0, ::-1]
    q_shift = np.fft.fftshift(q_full)
    c0, rad_in = H_s // 2, 84
    q_crop = q_shift[c0 - rad_in : c0 + rad_in, c0 - rad_in : c0 + rad_in]

    ax_in = inset_axes(ax, width="33%", height="42%", loc="lower right", borderpad=0.6)
    ax_in.imshow(q_crop, origin="lower", cmap="viridis", vmin=np.percentile(q_crop, 5), vmax=np.percentile(q_crop, 98))
    th_rad = np.deg2rad(float(s_arr["r2_angle_deg"]))
    dx_s, dy_s = 58 * np.cos(th_rad + np.pi / 2), 58 * np.sin(th_rad + np.pi / 2)
    ax_in.plot([rad_in - dx_s, rad_in + dx_s], [rad_in - dy_s, rad_in + dy_s], "--", color="#FFFFFF", lw=0.85, alpha=0.9)
    ax_in.set_xticks([])
    ax_in.set_yticks([])
    ax_in.set_title(r"Blind $\hat{q}_i(k_x,k_y)$", fontsize=6.4, pad=2, color="#111111")
    for sp in ax_in.spines.values():
        sp.set_edgecolor("#222222")
        sp.set_linewidth(0.7)

    # Panel (c): Starless extended nebula (zero point stars)
    ax = axes[1, 0]
    k_b = s_arr["k_bins"]
    ax.plot(k_b, s_arr["r3_tfrc_oracle"], "--", color=C_ORAC, lw=1.6, label="Oracle ZO (exact OTF)", zorder=5)
    ax.plot(k_b, s_arr["r3_tfrc_xfrc_1d"], "-", color=C_1D, lw=1.7, label="Blind Cross-FRC (0 stars)", zorder=4)
    ax.plot(k_b, s_arr["r3_tfrc_zo_fwhm"], "-.", color=C_ZO, lw=1.25, label="FWHM ZO (constant FWHM)")
    ax.plot(k_b, s_arr["r3_tfrc_invvar"], ":", color=C_IV, lw=1.25, label="Inverse-Variance")
    ax.plot(k_b, s_arr["r3_tfrc_equal"], ":", color=C_EQ, lw=1.2, label="Equal Mean")
    ax.plot(k_b, s_arr["r3_tfrc_fba"], "--", color=C_FBA, lw=1.15, alpha=0.9, label=r"FBA ($|F_i|^2$)")
    ax.axhline(0.5, color="#888888", ls=":", lw=0.8)

    r3 = syn["regime3_starless_nebula"]
    gain_eq = (r3["cross_frc_radial"]["Fine_SNR"] / r3["equal"]["Fine_SNR"] - 1.0) * 100.0
    gain_iv = (r3["cross_frc_radial"]["Fine_SNR"] / r3["invvar"]["Fine_SNR"] - 1.0) * 100.0
    ax.text(
        18,
        0.13,
        f"Fine SNR: +{gain_eq:.1f}% vs Equal\n+{gain_iv:.1f}% vs InvVar\nRes$_{{0.5}}$: {r3['equal']['Res50_px']:.2f}→{r3['cross_frc_radial']['Res50_px']:.2f} px",
        fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
    )

    ax.set_xlim(10, 148)
    ax.set_ylim(0.05, 1.02)
    ax.set_xlabel(r"Spatial Frequency $k$ (cycles / image)")
    ax.set_ylabel("Truth Fourier Ring Correlation")
    ax.grid(True, alpha=0.22, lw=0.5)
    ax.set_title("(c) Starless Extended Nebula (Zero Point Stars)", fontweight="bold", pad=6)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=6.6)

    # Panel (d): Real-sky validation
    ax = axes[1, 1]
    feat_as = r_arr["m33_2x_feat_as"]
    inv_as = 1.0 / feat_as
    m_plot = (feat_as >= 4.5) & (feat_as <= 35.0)

    ax.plot(inv_as[m_plot], r_arr["m33_2x_frc_cross_frc_1d"][m_plot], "-", color=C_1D, lw=1.75, label="Blind Cross-FRC 1D")
    ax.plot(inv_as[m_plot], r_arr["m33_2x_frc_cross_frc_2d"][m_plot], "-", color=C_2D, lw=1.35, alpha=0.9, label="Blind Cross-FRC 2D (6-wedge)")
    ax.plot(inv_as[m_plot], r_arr["m33_2x_frc_equal"][m_plot], ":", color=C_EQ, lw=1.3, label="Equal Mean")
    ax.plot(inv_as[m_plot], r_arr["m33_2x_frc_zo_fwhm_only"][m_plot], "-.", color=C_ZO, lw=1.45, label="FWHM-only ZO (degrades)")
    ax.plot(inv_as[m_plot], r_arr["m33_2x_frc_fba_p2"][m_plot], "--", color=C_FBA, lw=1.1, alpha=0.85, label="FBA (HF noise +24%)")
    ax.axhline(0.5, color="#888888", ls=":", lw=0.8)
    ax.axhline(0.143, color="#AAAAAA", ls=":", lw=0.7)

    m33_2x = real["m33_2x_cfa_quartiles"]
    m33_1x = real["m33_1x_perframe"]
    m31_2x = real["m31_2x_cfa_quartiles"]
    summary_txt = (
        f"M33 2×: FRC$_{{0.5}}$ {m33_2x['cross_frc_1d']['frc500_feat_arcsec']:.2f}\" (Eq {m33_2x['equal']['frc500_feat_arcsec']:.2f}\", ZO {m33_2x['zo_fwhm_only']['frc500_feat_arcsec']:.2f}\")\n"
        f"M33 1×: CPS(8\") {m33_1x['cross_frc_2d']['CPS_8as']:.2f}×, FRC$_{{.143}}$ {m33_1x['equal']['frc143_feat_arcsec']:.1f}→{m33_1x['cross_frc_2d']['frc143_feat_arcsec']:.1f}\"\n"
        f"M31 Null: HF {m31_2x['cross_frc_1d']['HF_NoisePct']:+.1f}% (FBA {m31_2x['fba_p2']['HF_NoisePct']:+.1f}%)"
    )
    ax.text(
        0.032,
        0.035,
        summary_txt,
        fontsize=6.1,
        linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#CCCCCC", alpha=0.94),
    )

    ax.set_xlim(0.028, 0.215)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(r"Inverse Angular Feature Scale ($\mathrm{arcsec}^{-1}$)")
    ax.set_ylabel("Split-Half Diffuse FRC (M33 53/53)")
    ax.grid(True, alpha=0.22, lw=0.5)
    ax.set_title("(d) Real Sky: M33 (Multi-Focus) & M31 Null Control", fontweight="bold", pad=16)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=6.4)

    ax_top = ax.twiny()
    ax_top.set_xlim(ax.get_xlim())
    tick_as = [25, 12, 8, 6, 5]
    ax_top.set_xticks([1.0 / s for s in tick_as])
    ax_top.set_xticklabels([f'{s}"' for s in tick_as], fontsize=7.0)
    ax_top.tick_params(direction="in", pad=1.5)

    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    p_pdf = PAPER_DIR / "fig1_cross_frc_coadd.pdf"
    p_png = PAPER_DIR / "fig1_cross_frc_coadd.png"
    fig.savefig(p_pdf, bbox_inches="tight")
    fig.savefig(p_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Figure 1 -> {p_pdf} ({p_pdf.stat().st_size // 1024} KB) and {p_png} ({p_png.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
