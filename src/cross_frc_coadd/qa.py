"""Diagnostic QA report generator (`--qa-report`) for `cross-frc-coadd`."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np


def _extract_channel_info(info: Dict[str, Any], channel: int = 0) -> tuple[Dict[str, Any], str]:
    if "channels" in info:
        ch_key = f"ch{channel}"
        if ch_key not in info["channels"]:
            ch_key = next(iter(info["channels"]))
        return info["channels"][ch_key], ch_key
    return info, "mono"


def generate_qa_report(
    info: Dict[str, Any],
    out_path: Union[str, Path],
    title: Optional[str] = None,
    channel: int = 0,
    dpi: int = 200,
) -> Path:
    """Render a compact 2x2 diagnostic QA report PNG or PDF from `info` (requires `return_qa=True`).

    Panels:
      (a) Per-frame relative throughput `T_hat_i` vs. normalized noise `sigma_i / median(sigma)`,
          colored by leave-one-out Cross-FRC quality score.
      (b) Normalized empirical radial OTF weights `q_i(k) / T_hat_i` (p10, median, p90, and
          individual frames) alongside the median Cross-FRC curve and `frc_floor` cutoff.
      (c) Sub-pixel astrometric shifts `(dx_i, dy_i)` and per-frame cubic odd-phase coma RMS
          (`odd_phase_rms_rad`) against the `0.025 rad` dead-zone floor.
      (d) Per-frame outlier rejection bar chart (monolithic) or spatial tile diagnostic grid
          (tiled), paired with a run-configuration summary box.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Generating QA plots requires matplotlib. Install optional plotting support with "
            "`pip install cross-frc-coadd[plot]`."
        ) from exc

    ch_info, ch_label = _extract_channel_info(info, channel=channel)
    qa = ch_info.get("qa")
    if not qa:
        raise ValueError(
            "info does not contain 'qa' diagnostics. Re-run with `return_qa=True` or `--qa-report`."
        )

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    t_low = np.asarray(qa["t_low"], dtype=np.float64)
    sig = np.asarray(qa["sig"], dtype=np.float64)
    sig_med = max(float(np.median(sig)), 1e-12)
    sig_rel = sig / sig_med
    frc_scores = np.asarray(qa["frc_scores"], dtype=np.float64)
    dx = np.asarray(qa["dx_px"], dtype=np.float64)
    dy = np.asarray(qa["dy_px"], dtype=np.float64)
    odd_rms = np.asarray(qa["odd_phase_rms_rad"], dtype=np.float64)
    rej_pf = np.asarray(qa["rejected_frac_per_frame"], dtype=np.float64) * 100.0
    k_cyc = np.asarray(qa["k_cyc_per_px"], dtype=np.float64)
    q_rad = np.asarray(qa["q_radial"], dtype=np.float64)
    med_frc = np.asarray(qa["med_frc_radial"], dtype=np.float64)
    nf = len(t_low)
    idx = np.arange(nf)

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.8), dpi=dpi)
    fig.patch.set_facecolor("white")

    # (a) Throughput vs. normalized noise colored by Cross-FRC sharpness score
    ax = axes[0, 0]
    sc = ax.scatter(
        sig_rel,
        t_low,
        c=frc_scores,
        cmap="viridis",
        s=52,
        edgecolors="#222222",
        linewidths=0.5,
        zorder=3,
    )
    ax.axvline(1.0, color="#888888", ls="--", lw=0.8, zorder=1)
    ax.axhline(1.0, color="#888888", ls="--", lw=0.8, zorder=1)
    cbar = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.048)
    cbar.set_label("Cross-FRC score", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.5)
    ax.set_xlabel(r"Relative background noise $\sigma_i / \mathrm{median}(\sigma)$", fontsize=9)
    ax.set_ylabel(r"Relative throughput $\hat{T}_i$", fontsize=9)
    ax.set_title("(a) Frame photometry, noise, and sharpness", fontsize=10, fontweight="bold", loc="left")
    ax.grid(alpha=0.25, lw=0.6)
    ax.tick_params(labelsize=8)

    # (b) Radial OTF transfer curves + Cross-FRC cutoff
    ax = axes[0, 1]
    for i in range(nf):
        ax.plot(k_cyc, q_rad[i], color="#6baed6", alpha=0.24, lw=0.8, zorder=1)
    q_p10 = np.percentile(q_rad, 10, axis=0)
    q_p50 = np.percentile(q_rad, 50, axis=0)
    q_p90 = np.percentile(q_rad, 90, axis=0)
    ax.plot(k_cyc, q_p90, color="#08519c", lw=2.0, label="Sharpest (p90)", zorder=4)
    ax.plot(k_cyc, q_p50, color="#2171b5", lw=1.6, ls="--", label="Median (p50)", zorder=4)
    ax.plot(k_cyc, q_p10, color="#9ecae1", lw=1.6, ls=":", label="Softest (p10)", zorder=4)
    ax.plot(k_cyc, med_frc, color="#d95f02", lw=1.5, label="Median Cross-FRC", zorder=5)
    frc_floor = float(ch_info.get("frc_floor", 0.03))
    ax.axhline(frc_floor, color="#d95f02", ls=":", lw=0.9, alpha=0.75)

    aniso = ch_info.get("anisotropy_diag")
    if aniso:
        badge = (
            f"n_angles={ch_info.get('n_angles')} ({aniso.get('reason', '')})\n"
            f"chi2={aniso.get('chi2_red', 0):.2f}, z={aniso.get('z_aniso', 0):.1f}, rms={aniso.get('rms_ang', 0):.3f}"
        )
    else:
        n_ang_disp = ch_info.get("n_angles", ch_info.get("tile_n_angles", "?"))
        badge = f"n_angles={n_ang_disp}"
    ax.text(
        0.98,
        0.97,
        badge,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f7f7f7", ec="#cccccc", alpha=0.92),
    )
    ax.set_xlim(0.0, float(np.max(k_cyc)) * 1.02 if len(k_cyc) else 0.5)
    ax.set_ylim(-0.04, max(1.25, float(np.percentile(q_p90, 98)) * 1.32))
    ax.set_xlabel("Spatial frequency $k$ (cycles / px)", fontsize=9)
    ax.set_ylabel(r"Normalized weight $\hat{q}_i(k)/\hat{T}_i$ & Cross-FRC", fontsize=9)
    ax.set_title("(b) Empirical radial OTF weights and Cross-FRC", fontsize=10, fontweight="bold", loc="left")
    ax.legend(loc="upper left", fontsize=7.4, frameon=True, framealpha=0.88)
    ax.grid(alpha=0.25, lw=0.6)
    ax.tick_params(labelsize=8)

    # (c) Sub-pixel shifts & cubic odd-phase coma diagnostics
    ax = axes[1, 0]
    shift_mag = np.hypot(dx, dy)
    ax.plot(idx, odd_rms, color="#7570b3", marker="o", ms=3.4, lw=1.3, label="Cubic odd-phase RMS (rad)")
    ax.axhline(0.025, color="#7570b3", ls="--", lw=0.9, alpha=0.8, label="Coma dead-zone (0.025 rad)")
    ax.set_xlabel("Frame index", fontsize=9)
    ax.set_ylabel("Odd-phase coma RMS (rad)", fontsize=9, color="#54278f")
    ax.tick_params(axis="y", labelcolor="#54278f", labelsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_ylim(0.0, max(0.045, float(np.max(odd_rms)) * 1.25))

    ax2 = ax.twinx()
    ax2.bar(idx, shift_mag, color="#1b9e77", alpha=0.35, width=0.65, label="Applied shift |dr| (px)")
    ax2.set_ylabel("Applied sub-pixel shift (px)", fontsize=9, color="#1b9e77")
    ax2.tick_params(axis="y", labelcolor="#1b9e77", labelsize=8)
    ax2.set_ylim(0.0, max(0.20, float(np.max(shift_mag)) * 1.30))

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.3, frameon=True, framealpha=0.88)
    ax.set_title("(c) Astrometric shifts and cubic odd-phase diagnostics", fontsize=10, fontweight="bold", loc="left")
    ax.grid(alpha=0.22, lw=0.6)

    # (d) Tiled spatial grid OR monolithic per-frame rejection + run summary
    ax = axes[1, 1]
    if "tile_grid_n_angles" in qa:
        grid_ang = np.asarray(qa["tile_grid_n_angles"], dtype=np.float64)
        grid_sh = np.asarray(qa["tile_grid_shift_max_px"], dtype=np.float64)
        grid_rej = np.asarray(qa["tile_grid_rejected_frac"], dtype=np.float64) * 100.0
        im = ax.imshow(grid_ang, cmap="YlGnBu", vmin=1, vmax=6, aspect="auto")
        ny, nx = grid_ang.shape
        for yi in range(ny):
            for xi in range(nx):
                txt = f"n={int(grid_ang[yi, xi])}\nsh={grid_sh[yi, xi]:.2f}px\nrej={grid_rej[yi, xi]:.3f}%"
                fg = "white" if grid_ang[yi, xi] >= 4 else "#111111"
                ax.text(xi, yi, txt, ha="center", va="center", fontsize=7.5, color=fg, fontweight="bold")
        ax.set_xticks(range(nx))
        ax.set_yticks(range(ny))
        ax.set_xlabel("Tile column", fontsize=9)
        ax.set_ylabel("Tile row", fontsize=9)
        ax.set_title(
            f"(d) Isoplanatic tile grid ({ny}x{nx}, tile={ch_info.get('tile_size')} px, {ch_info.get('blend_mode')})",
            fontsize=10,
            fontweight="bold",
            loc="left",
        )
        cbar2 = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.048)
        cbar2.set_label("Tile n_angles", fontsize=8.5)
        cbar2.ax.tick_params(labelsize=7.5)
    else:
        ax.bar(idx, rej_pf, color="#e7298a", alpha=0.75, width=0.72)
        ax.set_xlabel("Frame index", fontsize=9)
        ax.set_ylabel("Rejected pixels (%)", fontsize=9)
        ax.set_ylim(0.0, max(0.05, float(np.max(rej_pf)) * 1.48))
        ax.grid(alpha=0.25, lw=0.6)
        ax.tick_params(labelsize=8)
        ax.set_title("(d) Seeing-aware outlier rejection and run summary", fontsize=10, fontweight="bold", loc="left")

        summary_lines = [
            f"Frames: N = {nf} ({ch_label})",
            f"Mode: phase={ch_info.get('phase_mode', 'none')}, bg_order={ch_info.get('bg_order', 0)}",
            f"Reject sigma: {ch_info.get('reject_sigma', None)} (mean {float(np.mean(rej_pf)):.4f}%)",
            f"Masked border/NaN: {float(ch_info.get('masked_frac', 0.0)) * 100.0:.3f}%",
            f"Throughput range: {float(np.min(t_low)):.2f} .. {float(np.max(t_low)):.2f}",
            f"Noise ratio max/min: {float(np.max(sig) / max(np.min(sig), 1e-12)):.2f}x",
            f"Elapsed: {ch_info.get('elapsed_s', '?')} s",
        ]
        ax.text(
            0.98,
            0.96,
            "\n".join(summary_lines),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.6,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", fc="#fafafa", ec="#cccccc", alpha=0.94),
        )

    suptitle = title or f"cross-frc-coadd QA report — {ch_info.get('method', 'coadd')} ({nf} frames, {ch_label})"
    fig.suptitle(suptitle, fontsize=11.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    fig.savefig(out_p, dpi=dpi)
    plt.close(fig)
    return out_p
