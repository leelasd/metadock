#!/usr/bin/env python3
"""
Generate 300-DPI Publication Figure & Interactive Plotly Figure
for Zero-Shot Cross-Assay Translation (PAMPA -> Cellular Caco-2 & MDCK).

Outputs:
  - docs/media/manuscript_3d/fig10_cross_assay_caco2_mdck.png (300 DPI)
  - docs/media/medchem_playbook/figM7_cross_assay_caco2_mdck.png (copy)

Also exposes `build_cross_assay_plotly_html()` returning `{"f12": ...}`
for inclusion in the interactive HTML manuscript.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

ROOT = Path("/Users/leelasdodda/Codes/openmm-with-docking")
CROSS_DIR = ROOT / "scratch/cross_assay"
MEDIA_MANUSCRIPT = ROOT / "docs/media/manuscript_3d"
MEDIA_PLAYBOOK = ROOT / "docs/media/medchem_playbook"
MEDIA_MANUSCRIPT.mkdir(parents=True, exist_ok=True)
MEDIA_PLAYBOOK.mkdir(parents=True, exist_ok=True)

OUT_PNG = MEDIA_MANUSCRIPT / "fig10_cross_assay_caco2_mdck.png"
OUT_PLAYBOOK_PNG = MEDIA_PLAYBOOK / "figM7_cross_assay_caco2_mdck.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "figure.facecolor": "#ffffff",
    "savefig.facecolor": "#ffffff",
})

COHORT_SPECS = [
    ("Caco2_Ext_NonPAMPA", "Caco-2 Ext\nNon-PAMPA\n(n=165)", "Caco-2 Ext<br>Non-PAMPA<br>(n=165)"),
    ("Caco2_Ext_Charged", "Caco-2 Ext\nCharged\n(n=74)", "Caco-2 Ext<br>Charged<br>(n=74)"),
    ("Caco2_Aux_All", "Caco-2\nDiverse\n(n=242)", "Caco-2<br>Diverse<br>(n=242)"),
    ("Pooled_All_Caco2", "All Caco-2\nPooled\n(n=410)", "All Caco-2<br>Pooled<br>(n=410)"),
    ("MDCK_Aux_LogPapp", "MDCK\nLog Papp\n(n=54)", "MDCK<br>Log Papp<br>(n=54)"),
    ("MDCK_Src_US20250092063A", "MDCK Patent\nUS2025\n(n=43)", "MDCK Patent<br>US2025<br>(n=43)"),
]

MODEL_SPECS = [
    ("2D TPSA (-TPSA)", "2D TPSA", "#94a3b8", False),
    ("OBC2 (300K)", "OBC2 (300K)", "#64748b", False),
    ("IMM1-GB PMF (1 Eq, ZF)", "Ours: IMM1-GB PMF (ZF)", "#0f766e", True),
    ("PhysRes_3D_GeoGNN_v2_SWA", "Ours: PhysRes GeoGNN v2", "#1d4ed8", True),
    ("3D_Combo_Rank", "Ours: 3D_Combo_Rank", "#be123c", True),
]

ER_COLORS = {
    "passive": "#0f766e",
    "effluxed": "#dc2626",
    "no_er": "#94a3b8",
}

CACO2_OFFSET = 1.06


def load_cross_assay_data() -> tuple[dict, pd.DataFrame]:
    """Load verified cross-assay benchmark JSON metrics and per-compound CSV."""
    with open(CROSS_DIR / "cross_assay_results.json", encoding="utf-8") as fh:
        results = json.load(fh)
    preds = pd.read_csv(CROSS_DIR / "cross_assay_predictions.csv")
    return results, preds


def _split_caco2_ext(preds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return passive (ER <= 2), effluxed (ER > 2), and missing-ER subsets of caco2_passive_ext."""
    ext = preds[preds["dataset"] == "caco2_passive_ext"].copy()
    er = ext["er_median"]
    passive = ext[er.notna() & (er <= 2.0)].copy()
    effluxed = ext[er.notna() & (er > 2.0)].copy()
    no_er = ext[er.isna()].copy()
    return passive, effluxed, no_er


def make_cross_assay_figure(results: dict, preds: pd.DataFrame) -> None:
    """Render 2-panel 300-DPI PNG for zero-shot Caco-2 & MDCK cross-assay evaluation."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.0, 5.6), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.patch.set_facecolor("#ffffff")

    # -------------------------------------------------------------------------
    # Panel A: Grouped Bar Chart across 6 Key Cohorts
    # -------------------------------------------------------------------------
    ax1.set_facecolor("#ffffff")
    ax1.grid(axis="y", color="#e2e8f0", linewidth=0.8, zorder=0)
    ax1.axhline(0.0, color="#94a3b8", linewidth=0.9, zorder=1)

    n_cohorts = len(COHORT_SPECS)
    n_models = len(MODEL_SPECS)
    x_centers = np.arange(n_cohorts, dtype=float)
    bar_w = 0.155
    offsets = (np.arange(n_models) - (n_models - 1) / 2.0) * bar_w

    cohorts_json = results["cohorts"]
    for m_idx, (m_key, m_label, color, is_ours) in enumerate(MODEL_SPECS):
        rhos = [float(cohorts_json[c_key]["models"][m_key]["rho"]) for c_key, _, _ in COHORT_SPECS]
        xpos = x_centers + offsets[m_idx]
        bars = ax1.bar(
            xpos,
            rhos,
            width=bar_w * 0.92,
            color=color,
            edgecolor="#ffffff",
            linewidth=0.6,
            label=m_label,
            zorder=3,
        )
        if is_ours:
            for bar, val in zip(bars, rhos):
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + 0.013,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=7.3,
                    fontweight="bold",
                    color=color,
                    zorder=4,
                )

    ax1.set_xticks(x_centers)
    ax1.set_xticklabels([lbl for _, lbl, _ in COHORT_SPECS], fontsize=8.3, color="#1e293b")
    ax1.set_xlim(-0.55, n_cohorts - 0.45)
    ax1.set_ylim(0.0, 0.93)
    ax1.set_ylabel("Zero-Shot Spearman ρ vs. Measured Cellular Log Papp", color="#0f172a")
    ax1.set_title(
        "A. Zero-Shot Cellular Permeability across 6 Key Cohorts\n"
        "(Trained Only on PAMPA; ZERO Cellular Labels in Training)",
        pad=10,
        color="#0f172a",
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="upper center",
        ncol=2,
        fontsize=7.7,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#e2e8f0",
        framealpha=0.96,
        columnspacing=1.1,
        handletextpad=0.5,
    )

    # -------------------------------------------------------------------------
    # Panel B: Passive vs. Effluxed Caco-2 Scatter & Scale Calibration Shift
    # -------------------------------------------------------------------------
    ax2.set_facecolor("#ffffff")
    ax2.grid(color="#e2e8f0", linewidth=0.8, zorder=0)

    passive, effluxed, no_er = _split_caco2_ext(preds)
    x_col = "pred_PhysRes_3D_GeoGNN_v2_SWA"
    y_col = "y"

    ax2.scatter(
        no_er[x_col], no_er[y_col],
        s=32, color=ER_COLORS["no_er"], marker="o", alpha=0.68,
        edgecolors="#ffffff", linewidths=0.6,
        label=f"No ER Reported (n={len(no_er)})", zorder=2,
    )
    ax2.scatter(
        effluxed[x_col], effluxed[y_col],
        s=42, color=ER_COLORS["effluxed"], marker="^", alpha=0.82,
        edgecolors="#ffffff", linewidths=0.7,
        label=f"Effluxed: ER > 2.0 (n={len(effluxed)})", zorder=3,
    )
    ax2.scatter(
        passive[x_col], passive[y_col],
        s=44, color=ER_COLORS["passive"], marker="o", alpha=0.86,
        edgecolors="#ffffff", linewidths=0.7,
        label=f"Passive: ER ≤ 2.0 (n={len(passive)})", zorder=4,
    )

    xlim = (-7.25, -4.75)
    ylim = (-8.40, -3.05)
    line_x = np.linspace(xlim[0] + 0.05, xlim[1] - 0.05, 100)
    ax2.plot(
        line_x, line_x,
        color="#64748b", linestyle="--", linewidth=1.4,
        label="1:1 Parity (y = x)", zorder=2,
    )
    ax2.plot(
        line_x, line_x + CACO2_OFFSET,
        color="#0f172a", linestyle=":", linewidth=2.0,
        label="+1.06 log Caco-2 Offset", zorder=5,
    )

    # Line callouts placed in open space to the right of all scatter points (max x = -5.43)
    ax2.text(
        -4.82, -4.90, "1:1 line",
        ha="right", va="top", fontsize=7.6, color="#475569", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", fc="#ffffff", ec="none", alpha=0.85),
    )
    ax2.text(
        -4.82, -3.72, "+1.06 log\nscale shift",
        ha="right", va="bottom", fontsize=7.6, color="#0f172a", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", fc="#ffffff", ec="none", alpha=0.85),
    )

    # Bottom-right inset summary badge (open space to the right of x = -5.95)
    badge_text = (
        "Passive (ER ≤ 2): AUC = 0.882 (3D_Combo) / 0.878 (PhysRes)\n"
        "Charged ρ = 0.649 vs OBC2 0.150"
    )
    ax2.text(
        0.985, 0.025,
        badge_text,
        transform=ax2.transAxes,
        ha="right", va="bottom",
        fontsize=6.9, fontweight="bold", color="#0f172a",
        bbox=dict(
            boxstyle="round,pad=0.30",
            facecolor="#f8fafc",
            edgecolor="#0f766e",
            linewidth=1.0,
            alpha=0.96,
        ),
        zorder=6,
    )

    ax2.set_xlim(xlim)
    ax2.set_ylim(ylim)
    ax2.set_xlabel("Zero-Shot Predicted Log Peff (PhysRes_3D_GeoGNN_v2_SWA)", color="#0f172a")
    ax2.set_ylabel("Measured Cellular Caco-2 Log Papp (cm/s)", color="#0f172a")
    ax2.set_title(
        "B. Passive vs. Effluxed Caco-2 & Calibration Scale Shift\n"
        "(caco2_passive_ext, n=168; PAMPA→Caco-2 Shift = +1.06 log)",
        pad=10,
        color="#0f172a",
    )
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        loc="upper left",
        ncol=2,
        fontsize=7.5,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#e2e8f0",
        framealpha=0.96,
        columnspacing=0.9,
        handletextpad=0.4,
    )

    plt.tight_layout(w_pad=2.4)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    shutil.copy2(OUT_PNG, OUT_PLAYBOOK_PNG)


def build_cross_assay_plotly_html() -> dict[str, str]:
    """Return interactive Plotly HTML snippet `{\"f12\": ...}` for the manuscript."""
    results, preds = load_cross_assay_data()
    cohorts_json = results["cohorts"]
    passive, effluxed, no_er = _split_caco2_ext(preds)

    f12 = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.54, 0.46],
        horizontal_spacing=0.10,
        subplot_titles=(
            "A. Zero-Shot Cellular Permeability across 6 Key Cohorts<br>(ZERO Cellular Labels in Training)",
            "B. Passive vs. Effluxed Caco-2 & +1.06 Log Scale Shift<br>(caco2_passive_ext, n=168)",
        ),
    )

    x_labels = [html_lbl for _, _, html_lbl in COHORT_SPECS]
    for m_key, m_label, color, is_ours in MODEL_SPECS:
        rhos = [float(cohorts_json[c_key]["models"][m_key]["rho"]) for c_key, _, _ in COHORT_SPECS]
        ci_los = [float(cohorts_json[c_key]["models"][m_key]["ci_lo"]) for c_key, _, _ in COHORT_SPECS]
        ci_his = [float(cohorts_json[c_key]["models"][m_key]["ci_hi"]) for c_key, _, _ in COHORT_SPECS]
        aucs = [float(cohorts_json[c_key]["models"][m_key]["roc_auc"]) for c_key, _, _ in COHORT_SPECS]
        custom = np.stack([ci_los, ci_his, aucs], axis=1)
        f12.add_trace(
            go.Bar(
                x=x_labels,
                y=rhos,
                name=m_label,
                marker_color=color,
                text=[f"{v:.2f}" if is_ours else "" for v in rhos],
                textposition="outside",
                textfont=dict(size=9, color=color),
                customdata=custom,
                hovertemplate=(
                    f"<b>{m_label}</b><br>"
                    "Cohort: %{x}<br>"
                    "Spearman ρ: <b>%{y:.3f}</b> [%{customdata[0]:.3f}, %{customdata[1]:.3f}]<br>"
                    "ROC-AUC: %{customdata[2]:.3f}<extra></extra>"
                ),
                legendgroup="panelA",
            ),
            row=1,
            col=1,
        )

    x_col = "pred_PhysRes_3D_GeoGNN_v2_SWA"
    y_col = "y"
    scatter_groups = [
        (no_er, f"No ER (n={len(no_er)})", ER_COLORS["no_er"], "circle", 6.5, 0.68),
        (effluxed, f"Effluxed ER > 2 (n={len(effluxed)})", ER_COLORS["effluxed"], "triangle-up", 8.0, 0.82),
        (passive, f"Passive ER ≤ 2 (n={len(passive)})", ER_COLORS["passive"], "circle", 8.5, 0.88),
    ]
    for sub, name, col, sym, sz, opacity in scatter_groups:
        er_txt = [f"{v:.2f}" if pd.notna(v) else "N/A" for v in sub["er_median"]]
        q_txt = [f"{int(v):+d}" if pd.notna(v) else "0" for v in sub["ph74_charge"]]
        custom = np.stack([sub["id"].astype(str), er_txt, q_txt], axis=1)
        f12.add_trace(
            go.Scatter(
                x=sub[x_col],
                y=sub[y_col],
                mode="markers",
                name=name,
                marker=dict(
                    size=sz,
                    color=col,
                    symbol=sym,
                    opacity=opacity,
                    line=dict(color="#ffffff", width=0.8),
                ),
                customdata=custom,
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (" + name + ")<br>"
                    "Pred Log Peff (PhysRes): %{x:.3f}<br>"
                    "Measured Caco-2 Log Papp: %{y:.3f}<br>"
                    "Efflux Ratio: %{customdata[1]} | pH 7.4 Charge: %{customdata[2]}<extra></extra>"
                ),
                legendgroup="panelB",
            ),
            row=1,
            col=2,
        )

    line_x = [-7.20, -4.80]
    f12.add_trace(
        go.Scatter(
            x=line_x,
            y=line_x,
            mode="lines",
            name="1:1 Parity (y = x)",
            line=dict(color="#64748b", width=1.6, dash="dash"),
            hoverinfo="skip",
            legendgroup="panelB",
        ),
        row=1,
        col=2,
    )
    f12.add_trace(
        go.Scatter(
            x=line_x,
            y=[v + CACO2_OFFSET for v in line_x],
            mode="lines",
            name="+1.06 log Caco-2 Offset",
            line=dict(color="#0f172a", width=2.0, dash="dot"),
            hoverinfo="skip",
            legendgroup="panelB",
        ),
        row=1,
        col=2,
    )

    f12.add_annotation(
        xref="x2 domain",
        yref="y2 domain",
        x=0.98,
        y=0.03,
        xanchor="right",
        yanchor="bottom",
        text=(
            "<b>Passive (ER ≤ 2): AUC = 0.882 (3D_Combo) / 0.878 (PhysRes)</b><br>"
            "<b>Charged ρ = 0.649 vs OBC2 0.150</b>"
        ),
        showarrow=False,
        align="right",
        font=dict(size=10.5, color="#0f172a"),
        bgcolor="#f8fafc",
        bordercolor="#0f766e",
        borderwidth=1,
        borderpad=5,
    )

    f12.update_yaxes(title_text="Zero-Shot Spearman ρ", range=[0.0, 0.88], row=1, col=1)
    f12.update_xaxes(title_text="Predicted Log Peff (PhysRes_3D_GeoGNN_v2_SWA)", range=[-7.25, -4.75], row=1, col=2)
    f12.update_yaxes(title_text="Measured Caco-2 Log Papp (cm/s)", range=[-8.40, -3.20], row=1, col=2)
    f12.update_layout(
        height=500,
        barmode="group",
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        margin=dict(t=70, b=95, l=55, r=25),
        legend=dict(orientation="h", y=-0.25, x=0.0, font=dict(size=9.5)),
    )
    return {"f12": pio.to_html(f12, full_html=False, include_plotlyjs=False)}


def main() -> None:
    results, preds = load_cross_assay_data()
    make_cross_assay_figure(results, preds)
    divs = build_cross_assay_plotly_html()
    print(f"Wrote {OUT_PNG} ({OUT_PNG.stat().st_size / 1024:.1f} KB)")
    print(f"Copied to {OUT_PLAYBOOK_PNG} ({OUT_PLAYBOOK_PNG.stat().st_size / 1024:.1f} KB)")
    print(f"Verified build_cross_assay_plotly_html() keys={list(divs.keys())}, f12 chars={len(divs['f12'])}")


if __name__ == "__main__":
    main()
