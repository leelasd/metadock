#!/usr/bin/env python3
"""
Generate 300-DPI Publication Figure & Interactive Plotly Figure
for the Joint Hydration Thermodynamics vs. Macrocycle Permeability Pareto Study.

Outputs:
  - docs/media/manuscript_3d/fig11_hydration_vs_permeability_pareto.png (300 DPI)

Also exposes `build_hydration_plotly_html()` returning `{"f13": ...}`
for inclusion in the interactive HTML manuscript.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

ROOT = Path("/Users/leelasdodda/Codes/openmm-with-docking")
HYD_DIR = ROOT / "scratch/hydration_study"
MEDIA_MANUSCRIPT = ROOT / "docs/media/manuscript_3d"
MEDIA_MANUSCRIPT.mkdir(parents=True, exist_ok=True)

OUT_PNG = MEDIA_MANUSCRIPT / "fig11_hydration_vs_permeability_pareto.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 10.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "figure.facecolor": "#ffffff",
    "savefig.facecolor": "#ffffff",
})

# Ordered sweeps connecting the Pareto/radius trade-off trajectories
ISO_SWEEP_IDS = [
    "OBC2_100",
    "HCT_100",
    "HCT_095",
    "HCT_090",
    "HCT_085",
    "HCT_asym1",
]
ISO_EXTRA_IDS = [
    "OBC2_HydOpt_qf",
    "OBC2_HydOpt_q1",
    "HCT_HydOpt_qf",
    "HCT_HydOpt_q1",
    "HCT_105",
]

IMM1_SWEEP_IDS = [
    "OBC2_HydOpt_qf",
    "HCT_HydOpt_qf",
    "HCT_HydOpt_q1",
    "HCT_100",
    "HCT_095",
    "HCT_090",
    "HCT_085",
    "HCT_asym1",
]
IMM1_EXTRA_IDS = [
    "OBC2_HydOpt_q1",
    "HCT_105",
    "OBC2_100",
]

# Functional groups ordered from strongest polar H-bonding to nonpolar
CLASS_ORDER = [
    "Carboxylic Acids",
    "Alcohols/Phenols",
    "Nitriles/Sulfur/Nitro",
    "Ethers/Esters/Ketones",
    "Amines",
    "Amides",
    "Aromatics",
    "Alkanes",
]

BAR_MODEL_SPECS = [
    (
        "HCT (mbondi, 1.00/1.00) AIMNet2 [std]",
        "HCT (1.00/1.00) [std]",
        "#0f766e",
    ),
    (
        "OBC2 (Hydration-Opt, q-scaled)",
        "OBC2 Hyd-Opt (q=0.85, fit γ/b)",
        "#1d4ed8",
    ),
    (
        "IMM1-GB Current (HCT 0.85/0.85) AIMNet2 [std]",
        "IMM1-GB Tight (0.85/0.85) [std]",
        "#d97706",
    ),
    (
        "HCT_asym1 (0.72 H_pol/0.88 N,O) AIMNet2 [std]",
        "HCT_asym1 (0.72/0.88) [std]",
        "#dc2626",
    ),
]


def load_hydration_data() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load verified hydration vs. permeability Pareto CSV, class errors CSV, and summary JSON."""
    pareto_df = pd.read_csv(HYD_DIR / "hydration_vs_permeability_pareto.csv")
    class_df = pd.read_csv(HYD_DIR / "hydration_class_errors.csv")
    with open(HYD_DIR / "hydration_study_summary.json", encoding="utf-8") as fh:
        summary = json.load(fh)
    return pareto_df, class_df, summary


def _extract_mode_map(pareto_df: pd.DataFrame, mode: str) -> dict[str, pd.Series]:
    """Return mapping config_id -> row for a given permeability mode."""
    sub = pareto_df[pareto_df["mode"] == mode]
    return {str(row["config_id"]): row for _, row in sub.iterrows()}


def _get_opls_baselines(summary: dict) -> tuple[float, float]:
    """Extract OPLS/GB-SA CM1A-LBCC and CM5 hydration RMSEs from summary JSON."""
    baselines = {item["model"]: float(item["rmse"]) for item in summary["part_a_baselines"]}
    return (
        baselines["OPLS/GB-SA (1.14*CM1A-LBCC)"],
        baselines["OPLS/GB-SA (1.20*CM5)"],
    )


def _get_asym1_mmff_cliff(pareto_df: pd.DataFrame) -> float:
    """Return MMFF conformational cliff accuracy (%) for HCT_asym1 if available."""
    row = pareto_df[
        (pareto_df["config_id"] == "HCT_asym1") & (pareto_df["mode"] == "Iso_MMFF_kT40")
    ]
    if not row.empty:
        return float(row.iloc[0]["cliff_conf_acc"]) * 100.0
    iso_row = pareto_df[
        (pareto_df["config_id"] == "HCT_asym1") & (pareto_df["mode"] == "Iso_QM_kT40")
    ]
    return float(iso_row.iloc[0]["cliff_all_acc"]) * 100.0


def _build_class_table(class_df: pd.DataFrame) -> tuple[list[str], list[int], dict[str, list[float]]]:
    """Return ordered class labels, counts, and signed bias vectors per model."""
    models = [m for m, _, _ in BAR_MODEL_SPECS]
    sub = class_df[class_df["model"].isin(models)]
    piv = sub.pivot(index="chem_class", columns="model", values="bias")
    counts = sub.groupby("chem_class")["n"].first().to_dict()
    n_list = [int(counts[c]) for c in CLASS_ORDER]
    bias_by_model = {
        m: [float(piv.loc[c, m]) for c in CLASS_ORDER]
        for m in models
    }
    return CLASS_ORDER, n_list, bias_by_model


def make_hydration_figure(pareto_df: pd.DataFrame, class_df: pd.DataFrame, summary: dict) -> None:
    """Render 2-panel 300-DPI PNG for Hydration Thermodynamics vs. Permeability Pareto."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.2, 5.7), gridspec_kw={"width_ratios": [1.08, 1.0]}
    )
    fig.patch.set_facecolor("#ffffff")

    iso_map = _extract_mode_map(pareto_df, "Iso_QM_kT40")
    imm1_map = _extract_mode_map(pareto_df, "IMM1_PMF_QM_kT40")
    rmse_cm1a_lbcc, rmse_cm5 = _get_opls_baselines(summary)
    asym1_cliff_pct = _get_asym1_mmff_cliff(pareto_df)

    # -------------------------------------------------------------------------
    # Panel A: Joint Thermodynamic Pareto Frontier
    # -------------------------------------------------------------------------
    ax1.set_facecolor("#ffffff")
    ax1.grid(color="#e2e8f0", linewidth=0.8, zorder=0)

    # Shaded Utopia Zone: x < 1.50, y > 0.610
    utopia_rect = Rectangle(
        (1.15, 0.610),
        1.50 - 1.15,
        0.638 - 0.610,
        facecolor="#dcfce7",
        edgecolor="#16a34a",
        linewidth=1.1,
        linestyle="--",
        alpha=0.55,
        zorder=1,
    )
    ax1.add_patch(utopia_rect)
    ax1.text(
        1.165,
        0.6358,
        "Thermodynamic Utopia Zone\n(Accurate ΔG_hyd &\nPeak Permeability)",
        ha="left",
        va="top",
        fontsize=7.3,
        fontweight="bold",
        color="#15803d",
        zorder=6,
    )

    # Vertical reference lines for OPLS/GB-SA hydration RMSE baselines
    for x_ref, col in [
        (rmse_cm5, "#0284c7"),
        (rmse_cm1a_lbcc, "#6366f1"),
    ]:
        ax1.axvline(x_ref, color=col, linestyle=":", linewidth=1.35, alpha=0.85, zorder=2)

    ax1.text(
        rmse_cm5 - 0.015,
        0.537,
        f"OPLS/GB-SA\nCM5 = {rmse_cm5:.2f}",
        ha="right",
        va="bottom",
        fontsize=7.0,
        fontweight="bold",
        color="#0369a1",
        bbox=dict(boxstyle="round,pad=0.14", fc="#ffffff", ec="none", alpha=0.88),
        zorder=5,
    )
    ax1.text(
        rmse_cm1a_lbcc + 0.015,
        0.537,
        f"OPLS/GB-SA\nCM1A-LBCC = {rmse_cm1a_lbcc:.2f}",
        ha="left",
        va="bottom",
        fontsize=7.0,
        fontweight="bold",
        color="#4338ca",
        bbox=dict(boxstyle="round,pad=0.14", fc="#ffffff", ec="none", alpha=0.88),
        zorder=5,
    )

    # Curve 1: Isotropic GB (Iso_QM_kT40)
    iso_x = [float(iso_map[cid]["hyd_rmse_fit"]) for cid in ISO_SWEEP_IDS]
    iso_y = [float(iso_map[cid]["rho_all"]) for cid in ISO_SWEEP_IDS]
    ax1.plot(
        iso_x,
        iso_y,
        color="#64748b",
        linestyle="--",
        linewidth=2.0,
        marker="s",
        markersize=6.2,
        markerfacecolor="#64748b",
        markeredgecolor="#ffffff",
        markeredgewidth=0.9,
        label="Isotropic GB (Iso_QM_kT40)",
        zorder=3,
    )
    # Extra Isotropic configs (Hyd-Opt & HCT 1.05) as muted hollow squares
    iso_ex_x = [float(iso_map[cid]["hyd_rmse_fit"]) for cid in ISO_EXTRA_IDS]
    iso_ex_y = [float(iso_map[cid]["rho_all"]) for cid in ISO_EXTRA_IDS]
    ax1.scatter(
        iso_ex_x,
        iso_ex_y,
        s=34,
        marker="s",
        facecolor="#ffffff",
        edgecolor="#64748b",
        linewidths=1.2,
        alpha=0.88,
        zorder=3,
    )

    # Curve 2: 3-Zone IMM1-GB Spatial Bilayer PMF (IMM1_PMF_QM_kT40)
    imm1_x = [float(imm1_map[cid]["hyd_rmse_fit"]) for cid in IMM1_SWEEP_IDS]
    imm1_y = [float(imm1_map[cid]["rho_all"]) for cid in IMM1_SWEEP_IDS]
    ax1.plot(
        imm1_x,
        imm1_y,
        color="#0f766e",
        linestyle="-",
        linewidth=2.6,
        marker="o",
        markersize=6.8,
        markerfacecolor="#0f766e",
        markeredgecolor="#ffffff",
        markeredgewidth=0.9,
        label="3-Zone IMM1-GB Spatial Bilayer PMF",
        zorder=4,
    )
    # Extra IMM1-PMF configs (OBC2_100, OBC2_HydOpt_q1, HCT_105)
    imm1_ex_x = [float(imm1_map[cid]["hyd_rmse_fit"]) for cid in IMM1_EXTRA_IDS]
    imm1_ex_y = [float(imm1_map[cid]["rho_all"]) for cid in IMM1_EXTRA_IDS]
    ax1.scatter(
        imm1_ex_x,
        imm1_ex_y,
        s=42,
        marker="o",
        facecolor="#ffffff",
        edgecolor="#0f766e",
        linewidths=1.4,
        alpha=0.92,
        zorder=4,
    )

    # Highlight Stars / Key Points
    hct100_imm1 = imm1_map["HCT_100"]
    obc2_opt_imm1 = imm1_map["OBC2_HydOpt_qf"]
    hct085_imm1 = imm1_map["HCT_085"]
    asym1_iso = iso_map["HCT_asym1"]

    ax1.scatter(
        [float(hct100_imm1["hyd_rmse_fit"])],
        [float(hct100_imm1["rho_all"])],
        s=250,
        marker="*",
        color="#be123c",
        edgecolors="#ffffff",
        linewidths=1.1,
        label="Pareto Peak: IMM1-GB + HCT(1.00/1.00)",
        zorder=7,
    )
    ax1.scatter(
        [float(obc2_opt_imm1["hyd_rmse_fit"])],
        [float(obc2_opt_imm1["rho_all"])],
        s=95,
        marker="D",
        color="#1d4ed8",
        edgecolors="#ffffff",
        linewidths=1.0,
        zorder=6,
    )
    ax1.scatter(
        [float(hct085_imm1["hyd_rmse_fit"])],
        [float(hct085_imm1["rho_all"])],
        s=75,
        marker="o",
        color="#d97706",
        edgecolors="#ffffff",
        linewidths=1.0,
        zorder=6,
    )
    ax1.scatter(
        [float(asym1_iso["hyd_rmse_fit"])],
        [float(asym1_iso["rho_all"])],
        s=75,
        marker="s",
        color="#dc2626",
        edgecolors="#ffffff",
        linewidths=1.0,
        zorder=6,
    )

    # Subtle step labels along Isotropic GB trade-off curve
    ax1.text(
        float(iso_map["OBC2_100"]["hyd_rmse_fit"]) - 0.02,
        float(iso_map["OBC2_100"]["rho_all"]) + 0.002,
        f"OBC2 1.00\n({iso_map['OBC2_100']['hyd_rmse_fit']:.2f}, {iso_map['OBC2_100']['rho_all']:.3f})",
        ha="right",
        va="bottom",
        fontsize=6.7,
        color="#475569",
        bbox=dict(boxstyle="round,pad=0.12", fc="#ffffff", ec="none", alpha=0.85),
        zorder=5,
    )
    ax1.text(
        float(iso_map["HCT_100"]["hyd_rmse_fit"]) + 0.03,
        float(iso_map["HCT_100"]["rho_all"]) - 0.002,
        "Iso HCT 1.00",
        ha="left",
        va="top",
        fontsize=6.8,
        color="#475569",
        bbox=dict(boxstyle="round,pad=0.12", fc="#ffffff", ec="none", alpha=0.85),
        zorder=5,
    )

    # Callout 1: IMM1-GB + HCT(1.00/1.00)
    ax1.annotate(
        (
            "IMM1-GB + HCT(1.00/1.00)\n"
            f"ΔG_hyd {hct100_imm1['hyd_rmse_fit']:.2f} | ρ = {hct100_imm1['rho_all']:.3f} "
            f"(p={hct100_imm1['p_gt0_vs_HCT_mbondi']:.3f}!)"
        ),
        xy=(float(hct100_imm1["hyd_rmse_fit"]), float(hct100_imm1["rho_all"])),
        xytext=(1.76, 0.6305),
        ha="left",
        va="center",
        fontsize=7.4,
        fontweight="bold",
        color="#881337",
        bbox=dict(boxstyle="round,pad=0.28", fc="#fff1f2", ec="#be123c", lw=1.1, alpha=0.97),
        arrowprops=dict(arrowstyle="->", color="#be123c", lw=1.3, connectionstyle="arc3,rad=0.12"),
        zorder=8,
    )

    # Callout 2: IMM1-GB + OBC2 Hyd-Opt (q=0.85)
    ax1.annotate(
        (
            "IMM1-GB + OBC2 Hyd-Opt (q=0.85)\n"
            f"ΔG_hyd {obc2_opt_imm1['hyd_rmse_fit']:.2f} | ρ = {obc2_opt_imm1['rho_all']:.3f} (Best ΔG_hyd)"
        ),
        xy=(float(obc2_opt_imm1["hyd_rmse_fit"]), float(obc2_opt_imm1["rho_all"])),
        xytext=(1.55, 0.562),
        ha="left",
        va="center",
        fontsize=7.1,
        fontweight="bold",
        color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.26", fc="#eff6ff", ec="#1d4ed8", lw=1.0, alpha=0.97),
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.2, connectionstyle="arc3,rad=0.24"),
        zorder=8,
    )

    # Callout 3: IMM1-GB Current (0.85/0.85)
    ax1.annotate(
        (
            "IMM1-GB Current (0.85/0.85)\n"
            f"ΔG_hyd {hct085_imm1['hyd_rmse_fit']:.2f} | ρ = {hct085_imm1['rho_all']:.3f}\n"
            "(Double-counts polar penalty)"
        ),
        xy=(float(hct085_imm1["hyd_rmse_fit"]), float(hct085_imm1["rho_all"])),
        xytext=(2.10, 0.591),
        ha="center",
        va="top",
        fontsize=7.1,
        fontweight="bold",
        color="#92400e",
        bbox=dict(boxstyle="round,pad=0.26", fc="#fffbeb", ec="#d97706", lw=1.0, alpha=0.97),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.2, connectionstyle="arc3,rad=0.16"),
        zorder=8,
    )

    # Callout 4: Iso HCT_asym1 (0.72/0.88)
    ax1.annotate(
        (
            "Iso HCT_asym1 (0.72/0.88)\n"
            f"ΔG_hyd {asym1_iso['hyd_rmse_fit']:.2f} | ρ = {asym1_iso['rho_all']:.3f}\n"
            f"({asym1_cliff_pct:.0f}% MMFF Cliffs)"
        ),
        xy=(float(asym1_iso["hyd_rmse_fit"]), float(asym1_iso["rho_all"])),
        xytext=(2.46, 0.563),
        ha="center",
        va="center",
        fontsize=7.1,
        fontweight="bold",
        color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.26", fc="#fef2f2", ec="#dc2626", lw=1.0, alpha=0.97),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2, connectionstyle="arc3,rad=0.12"),
        zorder=8,
    )

    ax1.set_xlim(1.15, 2.75)
    ax1.set_ylim(0.535, 0.638)
    ax1.set_xlabel(
        "Experimental ΔG_hyd RMSE on N = 426 Organic Molecules (kcal/mol, fitted γ,b — Lower is Better)",
        color="#0f172a",
    )
    ax1.set_ylabel(
        "Zero-Fit Macrocycle PAMPA Spearman ρ on N = 3,444 (Higher is Better)",
        color="#0f172a",
    )
    ax1.set_title(
        "A. Joint Thermodynamic Pareto Frontier\n(Hydration Free Energy RMSE vs. Macrocycle Permeability ρ)",
        pad=10,
        color="#0f172a",
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="lower right",
        fontsize=7.4,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#cbd5e1",
        framealpha=0.96,
    )

    # -------------------------------------------------------------------------
    # Panel B: Per-Functional-Group Hydration Signed Bias (Horizontal Bars)
    # -------------------------------------------------------------------------
    ax2.set_facecolor("#ffffff")
    ax2.grid(axis="x", color="#e2e8f0", linewidth=0.8, zorder=0)
    ax2.axvline(0.0, color="#334155", linewidth=1.1, zorder=2)

    classes, n_list, bias_by_model = _build_class_table(class_df)
    n_cls = len(classes)
    n_mod = len(BAR_MODEL_SPECS)
    y_centers = np.arange(n_cls, dtype=float)
    bar_h = 0.19
    # Reverse vertical order so Carboxylic Acids appears at the top
    y_positions = y_centers[::-1]
    offsets = (np.arange(n_mod) - (n_mod - 1) / 2.0) * (-bar_h)

    for m_idx, (m_key, m_label, color) in enumerate(BAR_MODEL_SPECS):
        vals = bias_by_model[m_key]
        ypos = y_positions + offsets[m_idx]
        ax2.barh(
            ypos,
            vals,
            height=bar_h * 0.90,
            color=color,
            edgecolor="#ffffff",
            linewidth=0.6,
            label=m_label,
            zorder=3,
        )

    # Annotate key diagnostic biases directly on the bars without overlap
    hct100_key = BAR_MODEL_SPECS[0][0]
    hct085_key = BAR_MODEL_SPECS[2][0]
    asym1_key = BAR_MODEL_SPECS[3][0]

    cls_idx = {c: i for i, c in enumerate(classes)}
    # Carboxylic Acids: asym1 (-10.60) and 0.85/0.85 (-8.63)
    for m_idx, m_key, col in [
        (2, hct085_key, "#b45309"),
        (3, asym1_key, "#b91c1c"),
    ]:
        val = bias_by_model[m_key][cls_idx["Carboxylic Acids"]]
        ax2.text(
            val - 0.18,
            y_positions[cls_idx["Carboxylic Acids"]] + offsets[m_idx],
            f"{val:+.2f}",
            ha="right",
            va="center",
            fontsize=7.3,
            fontweight="bold",
            color=col,
            zorder=5,
        )

    # Alcohols/Phenols: asym1 (-5.73) and 0.85/0.85 (-4.20) and HCT 1.00 (-0.03)
    for m_idx, m_key, col in [
        (2, hct085_key, "#b45309"),
        (3, asym1_key, "#b91c1c"),
    ]:
        val = bias_by_model[m_key][cls_idx["Alcohols/Phenols"]]
        ax2.text(
            val - 0.18,
            y_positions[cls_idx["Alcohols/Phenols"]] + offsets[m_idx],
            f"{val:+.2f}",
            ha="right",
            va="center",
            fontsize=7.3,
            fontweight="bold",
            color=col,
            zorder=5,
        )

    # Amides: HCT 1.00 (+2.55) vs asym1 (-1.20 bias, MAE 2.11)
    val_am_100 = bias_by_model[hct100_key][cls_idx["Amides"]]
    ax2.text(
        val_am_100 + 0.18,
        y_positions[cls_idx["Amides"]] + offsets[0],
        f"{val_am_100:+.2f}",
        ha="left",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color="#0f766e",
        zorder=5,
    )
    val_am_asym = bias_by_model[asym1_key][cls_idx["Amides"]]
    ax2.text(
        val_am_asym - 0.18,
        y_positions[cls_idx["Amides"]] + offsets[3],
        f"{val_am_asym:+.2f}",
        ha="right",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color="#b91c1c",
        zorder=5,
    )

    # Diagnostic summary badge in the open bottom-left quadrant (below Alcohols, left of Alkanes)
    diag_text = (
        "Diagnostic Mechanism:\n"
        "• Tightening polar H (0.72×) cuts Amide MAE\n"
        "  (2.55 → 2.11) but over-solvates OH groups\n"
        "  (Alcohols −5.73, Acids −10.60 kcal/mol)!\n"
        "• HCT (1.00/1.00) & OBC2 Hyd-Opt stay\n"
        "  balanced near 0 across polar classes."
    )
    ax2.text(
        0.025,
        0.03,
        diag_text,
        transform=ax2.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.1,
        color="#0f172a",
        bbox=dict(
            boxstyle="round,pad=0.34",
            facecolor="#f8fafc",
            edgecolor="#94a3b8",
            linewidth=0.95,
            alpha=0.96,
        ),
        zorder=6,
    )

    ax2.set_yticks(y_positions)
    ax2.set_yticklabels([f"{c} ({n})" for c, n in zip(classes, n_list)], fontsize=8.3, color="#1e293b")
    ax2.set_xlim(-12.6, 5.2)
    ax2.set_ylim(-0.62, n_cls - 0.38)
    ax2.set_xlabel(
        "Mean Signed Error: ΔG_pred − ΔG_expt (kcal/mol; Negative = Over-Solvated)",
        color="#0f172a",
    )
    ax2.set_title(
        "B. Per-Functional-Group Hydration Signed Bias\n(Standard γ = 0.0054, b = 0; OBC2 Hyd-Opt w/ fitted γ, b)",
        pad=10,
        color="#0f172a",
    )
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        loc="center left",
        bbox_to_anchor=(0.015, 0.43),
        fontsize=7.2,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#cbd5e1",
        framealpha=0.96,
    )

    plt.tight_layout(w_pad=2.3)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def build_hydration_plotly_html() -> dict[str, str]:
    """Return interactive Plotly HTML snippet `{\"f13\": ...}` for the manuscript."""
    pareto_df, class_df, summary = load_hydration_data()
    iso_map = _extract_mode_map(pareto_df, "Iso_QM_kT40")
    imm1_map = _extract_mode_map(pareto_df, "IMM1_PMF_QM_kT40")
    rmse_cm1a_lbcc, rmse_cm5 = _get_opls_baselines(summary)
    asym1_cliff_pct = _get_asym1_mmff_cliff(pareto_df)
    classes, n_list, bias_by_model = _build_class_table(class_df)

    f13 = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.52, 0.48],
        horizontal_spacing=0.14,
        subplot_titles=(
            "A. Joint Thermodynamic Pareto Frontier<br>(Hydration RMSE vs. Macrocycle Permeability ρ)",
            "B. Per-Functional-Group Hydration Signed Bias<br>(kcal/mol, Standard γ = 0.0054, b = 0)",
        ),
    )

    # Shaded Utopia Zone in Panel A
    f13.add_shape(
        type="rect",
        x0=1.15,
        x1=1.50,
        y0=0.610,
        y1=0.638,
        fillcolor="rgba(220, 252, 231, 0.55)",
        line=dict(color="#16a34a", width=1.2, dash="dash"),
        layer="below",
        row=1,
        col=1,
    )
    f13.add_annotation(
        x=1.17,
        y=0.635,
        xref="x1",
        yref="y1",
        xanchor="left",
        yanchor="top",
        text="<b>Thermodynamic Utopia Zone</b><br>(Accurate ΔG_hyd & Peak ρ)",
        showarrow=False,
        align="left",
        font=dict(size=10, color="#15803d"),
    )

    # Vertical OPLS/GB-SA reference lines
    for x_ref, col, lbl in [
        (rmse_cm5, "#0284c7", f"OPLS CM5 = {rmse_cm5:.2f}"),
        (rmse_cm1a_lbcc, "#6366f1", f"OPLS CM1A-LBCC = {rmse_cm1a_lbcc:.2f}"),
    ]:
        f13.add_vline(
            x=x_ref,
            line_width=1.4,
            line_dash="dot",
            line_color=col,
            row=1,
            col=1,
        )
        f13.add_annotation(
            x=x_ref,
            y=0.538,
            xref="x1",
            yref="y1",
            xanchor="left" if x_ref > 1.5 else "right",
            yanchor="bottom",
            text=f"<b>{lbl}</b>",
            showarrow=False,
            font=dict(size=9.5, color=col),
            bgcolor="rgba(255,255,255,0.85)",
        )

    def _trace_payload(row_map: dict[str, pd.Series], ids: list[str]) -> tuple[list[float], list[float], np.ndarray]:
        xs = [float(row_map[c]["hyd_rmse_fit"]) for c in ids]
        ys = [float(row_map[c]["rho_all"]) for c in ids]
        custom = np.array([
            [
                str(row_map[c]["label"]),
                float(row_map[c]["p_gt0_vs_HCT_mbondi"]),
                float(row_map[c]["cliff_conf_acc"]) * 100.0,
                float(row_map[c]["hyd_amide_mae_std"]),
            ]
            for c in ids
        ], dtype=object)
        return xs, ys, custom

    iso_x, iso_y, iso_custom = _trace_payload(iso_map, ISO_SWEEP_IDS)
    f13.add_trace(
        go.Scatter(
            x=iso_x,
            y=iso_y,
            mode="lines+markers",
            name="Isotropic GB (Iso_QM_kT40)",
            line=dict(color="#64748b", width=2.2, dash="dash"),
            marker=dict(symbol="square", size=8, color="#64748b", line=dict(color="#ffffff", width=1)),
            customdata=iso_custom,
            hovertemplate=(
                "<b>%{customdata[0]}</b> (Isotropic GB)<br>"
                "Hydration RMSE: <b>%{x:.2f} kcal/mol</b><br>"
                "PAMPA Spearman ρ: <b>%{y:.3f}</b><br>"
                "p(>HCT_mbondi): %{customdata[1]:.3f} | QM Conf Cliff: %{customdata[2]:.1f}%<extra></extra>"
            ),
            legendgroup="panelA",
        ),
        row=1,
        col=1,
    )

    iso_ex_x, iso_ex_y, iso_ex_custom = _trace_payload(iso_map, ISO_EXTRA_IDS)
    f13.add_trace(
        go.Scatter(
            x=iso_ex_x,
            y=iso_ex_y,
            mode="markers",
            name="Isotropic GB (Other configs)",
            marker=dict(symbol="square-open", size=7, color="#64748b", line=dict(width=1.4)),
            customdata=iso_ex_custom,
            hovertemplate=(
                "<b>%{customdata[0]}</b> (Isotropic GB)<br>"
                "Hydration RMSE: <b>%{x:.2f} kcal/mol</b><br>"
                "PAMPA Spearman ρ: <b>%{y:.3f}</b><extra></extra>"
            ),
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    imm1_x, imm1_y, imm1_custom = _trace_payload(imm1_map, IMM1_SWEEP_IDS)
    f13.add_trace(
        go.Scatter(
            x=imm1_x,
            y=imm1_y,
            mode="lines+markers",
            name="3-Zone IMM1-GB Spatial Bilayer PMF",
            line=dict(color="#0f766e", width=2.8),
            marker=dict(symbol="circle", size=8.5, color="#0f766e", line=dict(color="#ffffff", width=1)),
            customdata=imm1_custom,
            hovertemplate=(
                "<b>%{customdata[0]}</b> (IMM1-GB PMF)<br>"
                "Hydration RMSE: <b>%{x:.2f} kcal/mol</b><br>"
                "PAMPA Spearman ρ: <b>%{y:.3f}</b><br>"
                "p(>HCT_mbondi): %{customdata[1]:.3f} | QM Conf Cliff: %{customdata[2]:.1f}%<extra></extra>"
            ),
            legendgroup="panelA",
        ),
        row=1,
        col=1,
    )

    imm1_ex_x, imm1_ex_y, imm1_ex_custom = _trace_payload(imm1_map, IMM1_EXTRA_IDS)
    f13.add_trace(
        go.Scatter(
            x=imm1_ex_x,
            y=imm1_ex_y,
            mode="markers",
            name="IMM1-GB PMF (Other configs)",
            marker=dict(symbol="circle-open", size=7.5, color="#0f766e", line=dict(width=1.5)),
            customdata=imm1_ex_custom,
            hovertemplate=(
                "<b>%{customdata[0]}</b> (IMM1-GB PMF)<br>"
                "Hydration RMSE: <b>%{x:.2f} kcal/mol</b><br>"
                "PAMPA Spearman ρ: <b>%{y:.3f}</b><extra></extra>"
            ),
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    hct100_imm1 = imm1_map["HCT_100"]
    obc2_opt_imm1 = imm1_map["OBC2_HydOpt_qf"]
    hct085_imm1 = imm1_map["HCT_085"]
    asym1_iso = iso_map["HCT_asym1"]

    f13.add_trace(
        go.Scatter(
            x=[float(hct100_imm1["hyd_rmse_fit"])],
            y=[float(hct100_imm1["rho_all"])],
            mode="markers",
            name="Pareto Peak: IMM1-GB + HCT(1.00/1.00)",
            marker=dict(symbol="star", size=16, color="#be123c", line=dict(color="#ffffff", width=1.2)),
            hovertemplate=(
                "<b>IMM1-GB + HCT(1.00/1.00)</b><br>"
                "Hydration RMSE: <b>%{x:.2f} kcal/mol</b><br>"
                f"PAMPA Spearman ρ: <b>%{{y:.3f}}</b> (p={hct100_imm1['p_gt0_vs_HCT_mbondi']:.3f})<extra></extra>"
            ),
            legendgroup="panelA",
        ),
        row=1,
        col=1,
    )

    # Callout annotations on Panel A
    f13.add_annotation(
        x=float(hct100_imm1["hyd_rmse_fit"]),
        y=float(hct100_imm1["rho_all"]),
        xref="x1",
        yref="y1",
        ax=65,
        ay=-18,
        text=(
            "<b>IMM1-GB + HCT(1.00/1.00)</b><br>"
            f"ΔG_hyd {hct100_imm1['hyd_rmse_fit']:.2f} | ρ = {hct100_imm1['rho_all']:.3f} "
            f"(p={hct100_imm1['p_gt0_vs_HCT_mbondi']:.3f}!)"
        ),
        showarrow=True,
        arrowhead=2,
        arrowcolor="#be123c",
        font=dict(size=9.8, color="#881337"),
        bgcolor="#fff1f2",
        bordercolor="#be123c",
        borderwidth=1,
        borderpad=4,
    )
    f13.add_annotation(
        x=float(obc2_opt_imm1["hyd_rmse_fit"]),
        y=float(obc2_opt_imm1["rho_all"]),
        xref="x1",
        yref="y1",
        ax=42,
        ay=62,
        text=(
            "<b>IMM1-GB + OBC2 Hyd-Opt (q=0.85)</b><br>"
            f"ΔG_hyd {obc2_opt_imm1['hyd_rmse_fit']:.2f} | ρ = {obc2_opt_imm1['rho_all']:.3f}"
        ),
        showarrow=True,
        arrowhead=2,
        arrowcolor="#1d4ed8",
        font=dict(size=9.5, color="#1e3a8a"),
        bgcolor="#eff6ff",
        bordercolor="#1d4ed8",
        borderwidth=1,
        borderpad=4,
    )
    f13.add_annotation(
        x=float(hct085_imm1["hyd_rmse_fit"]),
        y=float(hct085_imm1["rho_all"]),
        xref="x1",
        yref="y1",
        ax=-12,
        ay=56,
        text=(
            "<b>IMM1-GB Current (0.85/0.85)</b><br>"
            f"ΔG_hyd {hct085_imm1['hyd_rmse_fit']:.2f} | ρ = {hct085_imm1['rho_all']:.3f}"
        ),
        showarrow=True,
        arrowhead=2,
        arrowcolor="#d97706",
        font=dict(size=9.5, color="#92400e"),
        bgcolor="#fffbeb",
        bordercolor="#d97706",
        borderwidth=1,
        borderpad=4,
    )
    f13.add_annotation(
        x=float(asym1_iso["hyd_rmse_fit"]),
        y=float(asym1_iso["rho_all"]),
        xref="x1",
        yref="y1",
        ax=-48,
        ay=76,
        text=(
            "<b>Iso HCT_asym1 (0.72/0.88)</b><br>"
            f"ΔG_hyd {asym1_iso['hyd_rmse_fit']:.2f} | ρ = {asym1_iso['rho_all']:.3f} "
            f"({asym1_cliff_pct:.0f}% Cliffs)"
        ),
        showarrow=True,
        arrowhead=2,
        arrowcolor="#dc2626",
        font=dict(size=9.5, color="#991b1b"),
        bgcolor="#fef2f2",
        bordercolor="#dc2626",
        borderwidth=1,
        borderpad=4,
    )

    # Panel B: Horizontal grouped bar chart (reversed so Carboxylic Acids is at top)
    rev_classes = list(reversed(classes))
    rev_n = list(reversed(n_list))
    y_labels = [f"{c} ({n})" for c, n in zip(rev_classes, rev_n)]

    for m_key, m_label, color in reversed(BAR_MODEL_SPECS):
        vals = list(reversed(bias_by_model[m_key]))
        f13.add_trace(
            go.Bar(
                y=y_labels,
                x=vals,
                orientation="h",
                name=m_label,
                marker_color=color,
                hovertemplate=(
                    f"<b>{m_label}</b><br>"
                    "Class: %{y}<br>"
                    "Signed Bias (pred − expt): <b>%{x:+.2f} kcal/mol</b><extra></extra>"
                ),
                legendgroup="panelB",
            ),
            row=1,
            col=2,
        )

    f13.add_vline(x=0.0, line_width=1.2, line_color="#334155", row=1, col=2)

    f13.update_xaxes(
        title_text="Experimental ΔG_hyd RMSE (N = 426, kcal/mol — Lower is Better)",
        range=[1.15, 2.75],
        row=1,
        col=1,
    )
    f13.update_yaxes(
        title_text="Zero-Fit Macrocycle PAMPA Spearman ρ (N = 3,444)",
        range=[0.535, 0.638],
        row=1,
        col=1,
    )
    f13.update_xaxes(
        title_text="Mean Signed Bias: ΔG_pred − ΔG_expt (kcal/mol)",
        range=[-12.0, 4.2],
        row=1,
        col=2,
    )
    f13.update_layout(
        height=540,
        barmode="group",
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        margin=dict(t=75, b=105, l=65, r=25),
        legend=dict(orientation="h", y=-0.24, x=0.0, font=dict(size=9.5)),
    )
    return {"f13": pio.to_html(f13, full_html=False, include_plotlyjs=False)}


def main() -> None:
    pareto_df, class_df, summary = load_hydration_data()
    make_hydration_figure(pareto_df, class_df, summary)
    divs = build_hydration_plotly_html()
    print(f"Wrote {OUT_PNG} ({OUT_PNG.stat().st_size / 1024:.1f} KB)")
    print(f"Verified build_hydration_plotly_html() keys={list(divs.keys())}, f13 chars={len(divs['f13'])}")


if __name__ == "__main__":
    main()
