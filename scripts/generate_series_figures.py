#!/usr/bin/env python3
"""
Generate 300-DPI Publication Figures & Matching Interactive Plotly Figures
for the Medicinal Chemistry Series-by-Series Benchmark, Failure-Mode Forensics,
and Prospective Anchor Calibration.

Outputs (300-DPI static PNGs for print/PDF/Markdown):
  - docs/media/manuscript_3d/fig7_series_benchmark_overview.png
  - docs/media/manuscript_3d/fig8_clogp_bellcurve_and_strata.png
  - docs/media/manuscript_3d/fig9_failure_taxonomy_and_prospective.png

Also exposes `build_series_plotly_html()` imported by
`scripts/generate_3d_permeability_manuscript.py` for the interactive HTML edition.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

ROOT = Path("/Users/leelasdodda/Codes/openmm-with-docking")
BENCH_DIR = ROOT / "scratch/series_bench"
MEDIA_DIR = ROOT / "docs/media/manuscript_3d"
MEDIA_DIR.mkdir(parents=True, exist_ok=True)

PAL = {
    "bg": "#ffffff",
    "panel": "#f8fafc",
    "ink": "#0f172a",
    "muted": "#475569",
    "grid": "#e2e8f0",
    "claude": "#64748b",
    "claude_lt": "#94a3b8",
    "phys": "#0f766e",
    "phys_lt": "#14b8a6",
    "gnn": "#1d4ed8",
    "ml": "#7c3aed",
    "combo": "#be123c",
    "gold": "#d97706",
    "neg": "#dc2626",
    "ok": "#059669",
}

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


def load_series_data():
    g75 = pd.read_csv(BENCH_DIR / "seriesB_75_full_metrics.csv")
    ref = pd.read_csv(BENCH_DIR / "refcpd_73_model_comparison.csv")
    strata = pd.read_csv(BENCH_DIR / "strata_metrics.csv")
    prosp = pd.read_csv(BENCH_DIR / "prospective_anchor_calibration.csv")
    anom = json.loads((BENCH_DIR / "anomaly_forensics.json").read_text())
    tax = json.loads((BENCH_DIR / "taxonomy_and_prospective.json").read_text())
    bsum = json.loads((BENCH_DIR / "series_benchmark_summary.json").read_text())
    return g75, ref, strata, prosp, anom, tax, bsum


def _classify_series_regime(row) -> str:
    """Assign primary physical regime for scatter coloring (matches taxonomy script)."""
    is_a = (row["mean_clogp"] >= 4.0) and (row["rho_clogp"] < -0.10)
    is_b = row["frac_charged_ph74"] >= 0.80
    is_d = (row["y_mean"] <= -6.70) and ((row["mean_clogp"] < 2.5) or (row["frac_floor"] >= 0.05))
    is_c = row["y_sd"] < 0.40
    if is_a:
        return "Hyper-lipophilic turnover (cLogP >= 4, ρ_cLogP < -0.1)"
    if is_b:
        return "pH 7.4 charged basic amines (>=80% charged)"
    if is_d:
        return "Ultra-polar / assay-floor compressed (y <= -6.7)"
    if is_c:
        return "Low dynamic range (y_SD < 0.40, near noise)"
    return "Standard desolvation-limited series"


# =============================================================================
# STATIC 300-DPI MATPLOTLIB FIGURES (fig7, fig8, fig9)
# =============================================================================
def make_fig7(g75: pd.DataFrame, ref: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # --- Panel A: Within-Series Spearman rho across 75 Strategy B Series ---
    m_specs = [
        ("Claude: TPSA (2D)", "Claude:\n2D TPSA", PAL["claude_lt"]),
        ("Claude: OBC2 dG (300K)", "Claude:\nOBC2 ΔG", PAL["claude"]),
        ("Claude: 3D-GNN+AIMNet2", "Claude:\n3D-GNN+QM", "#475569"),
        ("Ours: IMM1-GB PMF (1 Eq, ZF)", "Ours:\nIMM1-GB PMF\n(Zero-Fit)", PAL["phys_lt"]),
        ("Ours: IMM1-GB+HCT+HBD (ZF)", "Ours:\nPhys Trio\n(Zero-Fit)", PAL["phys"]),
        ("Ours: PhysRes_3D_GeoGNN_v2", "Ours:\nPhysRes\nGeoGNN v2", PAL["gnn"]),
        ("Ours: 3D_Combo_Cal_RMSE", "Ours:\n3D_Combo\nCal_RMSE", PAL["combo"]),
    ]

    data_cols = [g75[f"rho|{m}"].dropna().values for m, _, _ in m_specs]
    labels = [lbl for _, lbl, _ in m_specs]
    colors = [c for _, _, c in m_specs]
    positions = np.arange(len(m_specs))

    ax1.axhline(0.0, color="#94a3b8", lw=1.0, ls="--", zorder=1)
    ax1.grid(axis="y", color=PAL["grid"], lw=0.8, zorder=0)

    bp = ax1.boxplot(
        data_cols, positions=positions, widths=0.52, patch_artist=True,
        showfliers=False, zorder=3,
        medianprops={"color": "#0f172a", "linewidth": 2.0},
        whiskerprops={"color": "#64748b", "linewidth": 1.1},
        capprops={"color": "#64748b", "linewidth": 1.1},
    )
    rng = np.random.default_rng(7)
    for i, (patch, vals, col) in enumerate(zip(bp["boxes"], data_cols, colors)):
        patch.set_facecolor(col)
        patch.set_alpha(0.32)
        patch.set_edgecolor(col)
        patch.set_linewidth(1.4)
        jitter = rng.uniform(-0.15, 0.15, size=len(vals))
        ax1.scatter(positions[i] + jitter, vals, s=14, color=col, alpha=0.55, edgecolors="none", zorder=2)
        med = float(np.median(vals))
        n_neg = int(np.sum(vals < 0))
        ax1.text(
            positions[i], 0.96, f"med {med:+.2f}\n({n_neg} neg)",
            ha="center", va="top", fontsize=7.6, fontweight="bold",
            color="#0f172a" if i >= 3 else "#475569",
            bbox=dict(boxstyle="round,pad=0.18", fc="#ffffff", ec=col, alpha=0.88, lw=0.8),
        )

    ax1.set_xticks(positions)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylim(-0.82, 1.03)
    ax1.set_ylabel("Within-Series Spearman ρ (75 Strategy B Series, n ≥ 10)")
    ax1.set_title("A. Within-Series Analog Ranking across 75 Med-Chem Series\n(Higher Median ρ & Fewer Inverted Series for Our 3D Models)", pad=10)

    # --- Panel B: Reference Compound Prediction (73 Strategy B Series) ---
    ax2.grid(color=PAL["grid"], lw=0.8, zorder=0)
    sel_models = [
        ("Claude: TPSA (2D)", "Claude: 2D TPSA", PAL["claude_lt"], "o", (-10, -14)),
        ("Claude: OBC2 dG (300K)", "Claude: OBC2 ΔG", PAL["claude"], "o", (8, -12)),
        ("Claude: 3D-GNN+AIMNet2", "Claude: 3D-GNN+QM", "#475569", "s", (8, -4)),
        ("Claude: min 3D-PSA (mem)", "Claude: min 3D-PSA", "#64748b", "D", (-12, -16)),
        ("Claude: RankAvg(GNN+QM,dGflat)", "Claude: RankAvg", "#334155", "D", (-12, 8)),
        ("Ours: IMM1-GB PMF (1 Eq, ZF)", "Ours: IMM1-GB PMF\n(1 Eq, ZF: 0.800)", PAL["phys"], "*", (-90, -24)),
        ("Ours: IMM1-GB PMF (Cal)", "Ours: IMM1-GB Cal\n(91.8% Quad!)", PAL["phys_lt"], "P", (-86, 8)),
        ("Ours: PhysRes_3D_GeoGNN_v2", "Ours: PhysRes\nGeoGNN v2 (90.4%)", PAL["gnn"], "s", (-96, 8)),
        ("Ours: 3D_Combo_Rank_All", "Ours: 3D_Combo Rank\n(0.790 / 90.4%)", PAL["combo"], "^", (-95, -26)),
        ("Ours: 3D_Combo_Cal_RMSE", "Ours: 3D_Combo RMSE", "#e11d48", "v", (7, -10)),
    ]
    ref_map = ref.set_index("model")
    for mkey, lbl, col, mk, (dx, dy) in sel_models:
        if mkey not in ref_map.index:
            continue
        r = ref_map.loc[mkey]
        x, y = float(r["rho_vs_y_ref"]), float(r["quad_acc_pct"])
        sz = 190 if mk == "*" else 95
        ax2.scatter(x, y, s=sz, color=col, marker=mk, edgecolors="#ffffff", linewidths=1.1, zorder=4)
        ax2.annotate(
            lbl, (x, y), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.6, fontweight="bold" if "Ours:" in mkey else "normal",
            color=col if "Ours:" in mkey else "#475569",
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.7) if abs(dx) > 25 else None,
        )

    ax2.axvspan(0.76, 0.818, ymin=0.58, ymax=1.0, color="#ecfdf5", alpha=0.55, zorder=1)
    ax2.text(0.763, 93.4, "Our Frontier\n(All 11 Models > Claude)", fontsize=7.8, fontweight="bold", color=PAL["phys"])
    ax2.set_xlim(0.64, 0.818)
    ax2.set_ylim(77.5, 94.5)
    ax2.set_xlabel("Reference-Compound Spearman ρ (73 Strategy B Series)")
    ax2.set_ylabel("Permeable vs. Impermeable Quadrant Accuracy (%)")
    ax2.set_title("B. Series-Baseline Reference Compound Prediction\n(73 Least-Decorated Series Anchors, Threshold Log Peff = −6.0)", pad=10)

    plt.tight_layout(w_pad=2.4)
    fig.savefig(MEDIA_DIR / "fig7_series_benchmark_overview.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig8(strata: pd.DataFrame, anom: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # --- Panel A: Global cLogP Bell Curve + IMM1-GB Interfacial Trap ---
    fine = anom["part3_clogp_bell_curve_audit"]["fine_05_profile"]
    # Parse midpoints cleanly from range strings like "[0.0, 0.5)"
    mids, ys, traps, ns, preds = [], [], [], [], []
    for item in fine:
        rng_s = item["range"].strip("[]()")
        lo, hi = [float(v) for v in rng_s.split(",")]
        if lo < -0.5 or hi > 7.5 or item["n"] < 10:
            continue
        mids.append(0.5 * (lo + hi))
        ys.append(item["mean_y"])
        traps.append(item["mean_pmf_trap"])
        ns.append(item["n"])
        preds.append(item["mean_pred_physres"])

    mids = np.array(mids)
    ys = np.array(ys)
    traps = np.array(traps)
    preds = np.array(preds)

    ax1.axvspan(1.5, 4.75, color="#ecfdf5", alpha=0.55, zorder=0)
    ax1.axvspan(5.0, 7.2, color="#fef2f2", alpha=0.65, zorder=0)
    ax1.axvline(5.0, color=PAL["neg"], ls="--", lw=1.2, zorder=2)
    ax1.grid(color=PAL["grid"], lw=0.8, zorder=0)

    l1, = ax1.plot(mids, ys, "-o", color=PAL["gnn"], lw=2.4, ms=6.2, label="Measured Mean Log Peff", zorder=4)
    l2, = ax1.plot(mids, preds, "--s", color=PAL["phys"], lw=1.8, ms=4.8, alpha=0.85, label="PhysRes GeoGNN v2 Mean Pred", zorder=3)
    ax1.set_xlabel("Calculated Lipophilicity (cLogP, 0.5-unit bins)")
    ax1.set_ylabel("Mean PAMPA Log Peff (cm/s)", color=PAL["gnn"])
    ax1.tick_params(axis="y", labelcolor=PAL["gnn"])
    ax1.set_ylim(-7.25, -5.25)
    ax1.set_xlim(-0.5, 7.1)

    ax1r = ax1.twinx()
    l3, = ax1r.plot(mids, traps, "-^", color=PAL["gold"], lw=2.2, ms=5.8, label="IMM1-GB Trap Depth (kcal/mol)", zorder=4)
    ax1r.set_ylabel("IMM1-GB Interfacial Trap Depth (kcal/mol)", color=PAL["gold"])
    ax1r.tick_params(axis="y", labelcolor=PAL["gold"])
    ax1r.set_ylim(0.0, 2.55)

    ax1.text(3.15, -5.30, "Desolvation-Limited Sweet Spot\n(cLogP 1.5–4.75: ρ = 0.50–0.58)",
             ha="center", va="top", fontsize=7.9, fontweight="bold", color=PAL["phys"])
    ax1.text(6.08, -5.30, "Membrane-Trapping\nTurnover (> 5.0)\nρ_cLogP = −0.25",
             ha="center", va="top", fontsize=7.8, fontweight="bold", color=PAL["neg"])
    ax1.annotate("Peak: −5.61\n(cLogP 4.5–5.0)", xy=(4.75, -5.607), xytext=(1.95, -5.72),
                 fontsize=7.8, fontweight="bold", color=PAL["gnn"],
                 bbox=dict(boxstyle="round,pad=0.20", fc="#ffffff", ec=PAL["gnn"], alpha=0.90, lw=0.75),
                 arrowprops=dict(arrowstyle="->", color=PAL["gnn"], lw=1.0))
    ax1r.annotate("16× Deeper Trap\n(ρ(y, −trap) = +0.21)", xy=(6.25, traps[-2]), xytext=(4.85, 0.88),
                  fontsize=7.8, fontweight="bold", color=PAL["gold"],
                  bbox=dict(boxstyle="round,pad=0.20", fc="#ffffff", ec=PAL["gold"], alpha=0.92, lw=0.75),
                  arrowprops=dict(arrowstyle="->", color=PAL["gold"], lw=1.0))

    lines = [l1, l2, l3]
    ax1.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=7.8, frameon=True, facecolor="#ffffff", framealpha=0.92)
    ax1.set_title("A. Global cLogP Bell Curve & Interfacial Trapping\n(Permeability Peaks at cLogP ~4.5–5.0, Then Turns Downward)", pad=10)

    # --- Panel B: Domain-of-Applicability Regime Heatmap ---
    smap = strata.set_index("stratum")
    bsum = json.loads((BENCH_DIR / "series_benchmark_summary.json").read_text())
    p_sum = bsum["papers_summary"]
    cliff_m = bsum["cliffs_and_stereo"]["models"]

    row_defs = [
        ("pH 7.4: Neutral (q74 = 0) [n=1,805]", "strata", "pH 7.4: Neutral (q74 = 0)"),
        ("pH 7.4: Monocation (+1) [n=1,453]", "strata", "pH 7.4: Monocation (q74 = +1)"),
        ("pH 7.4: Dication (+2) [n=163]", "strata", "pH 7.4: Dication (q74 = +2)"),
        ("pH 7.4: Polycation (>=+3) [n=16]", "strata", "pH 7.4: Polycation (q74 >= +3)"),
        ("HBD <= 2 [n=2,548]", "strata", "HBD <= 2"),
        ("HBD == 3 (Physics Win!) [n=491]", "strata", "HBD == 3"),
        ("HBD >= 4 (Universal Wall) [n=405]", "strata", "HBD >= 4 (Claude collapse)"),
        ("cLogP 2.0–4.0 Sweet Spot [n=1,701]", "strata", "cLogP 2.0 - 4.0 (Sweet spot)"),
        ("cLogP >= 6.0 Turnover [n=65]", "strata", "cLogP >= 6.0 (Hyper-lipophilic)"),
        ("Non-Rz Source-Centered [n=224]", "nrz_bc", None),
        ("Stereoisomer Cliffs (Acc) [29 pairs]", "stereo", None),
    ]
    col_defs = [
        ("Claude: TPSA (2D)", "2D\nTPSA"),
        ("Claude: OBC2 dG (300K)", "Claude\nOBC2"),
        ("Claude: 3D-GNN+AIMNet2", "Claude\nGNN+QM"),
        ("Ours: IMM1-GB PMF (1 Eq, ZF)", "Ours\nIMM1-GB\nPMF"),
        ("Ours: PhysRes_3D_GeoGNN_v2", "Ours\nPhysRes\nGeoGNN"),
        ("Ours: 3D_Combo_Cal_RMSE", "Ours\n3D_Combo\nRMSE"),
    ]

    mat = np.zeros((len(row_defs), len(col_defs)))
    for i, (_, rtype, key) in enumerate(row_defs):
        for j, (mkey, _) in enumerate(col_defs):
            if rtype == "strata":
                mat[i, j] = float(smap.loc[key, f"rho|{mkey}"])
            elif rtype == "nrz_bc":
                mat[i, j] = float(p_sum[mkey]["nrz_224_both_centered_rho"])
            elif rtype == "stereo":
                mat[i, j] = float(cliff_m[mkey]["stereo_acc_dy05"])

    im = ax2.imshow(mat, cmap="RdYlGn", vmin=-0.35, vmax=0.78, aspect="auto")
    ax2.set_xticks(np.arange(len(col_defs)))
    ax2.set_xticklabels([c[1] for c in col_defs], fontsize=8.1, fontweight="bold")
    ax2.set_yticks(np.arange(len(row_defs)))
    ax2.set_yticklabels([r[0] for r in row_defs], fontsize=8.0)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt = f"{v*100:.0f}%" if row_defs[i][1] == "stereo" else f"{v:+.2f}"
            tc = "#ffffff" if (v > 0.56 or v < -0.18) else "#0f172a"
            ax2.text(j, i, txt, ha="center", va="center", fontsize=8.0, fontweight="bold", color=tc)

    # Subtle horizontal dividers between regime blocks
    for ydiv in [3.5, 6.5, 8.5]:
        ax2.axhline(ydiv, color="#ffffff", lw=2.0)

    cbar = fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.03)
    cbar.set_label("Spearman ρ (or Cliff Acc on Last Row)", fontsize=8.5)
    ax2.set_title("B. Chemical Regime & Domain-of-Applicability Map\n(Where Physics & 3D-GeoGNN Win vs. Universal Physical Walls)", pad=10)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(MEDIA_DIR / "fig8_clogp_bellcurve_and_strata.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig9(g75: pd.DataFrame, prosp: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # --- Panel A: 75 Strategy B Series Scatter (PhysRes rho vs mean cLogP) ---
    g = g75.copy()
    g["regime"] = g.apply(_classify_series_regime, axis=1)

    reg_colors = {
        "Standard desolvation-limited series": PAL["gnn"],
        "Hyper-lipophilic turnover (cLogP >= 4, ρ_cLogP < -0.1)": PAL["neg"],
        "pH 7.4 charged basic amines (>=80% charged)": PAL["gold"],
        "Ultra-polar / assay-floor compressed (y <= -6.7)": PAL["ml"],
        "Low dynamic range (y_SD < 0.40, near noise)": PAL["claude"],
    }
    ax1.axhline(0.0, color="#64748b", ls="--", lw=1.0, zorder=1)
    ax1.axvline(4.5, color=PAL["neg"], ls=":", lw=1.1, alpha=0.75, zorder=1)
    ax1.grid(color=PAL["grid"], lw=0.8, zorder=0)

    for reg, col in reg_colors.items():
        sub = g[g["regime"] == reg]
        ax1.scatter(
            sub["mean_clogp"], sub["rho|Ours: PhysRes_3D_GeoGNN_v2"],
            s=np.clip(sub["n"] * 2.6, 28, 320), color=col, alpha=0.78,
            edgecolors="#ffffff", linewidths=0.9, label=f"{reg.split(' (')[0]} ({len(sub)})", zorder=3,
        )

    # Call out key exemplar series (wins + honest anomalies) using explicit data-space boxes (zero overlap)
    callouts = [
        ("C|C|C|C|C(LL)|C(s)|N(s)|C|C|O|c(m)|c(m)", "n=224 (cLogP turn)\nPhRes +0.13 | ClGNN +0.55", (0.85, -0.05)),
        ("C|C|C|C(ss)|C|O|c(m)|c(m)|O|c(m)|c(m)|C|N(L)", "n=73 (100% chg, cLogP 5.1)\nPhRes −0.20 | ClGNN +0.41", (2.65, -0.46)),
        ("C|C|C|C|N|C(m)|C(s)|N|C(m)|C(s)|N|C(s)|C(s)|N|C(m)|C(s)|N", "n=16 Pure Stereoisomers\nPMF +0.52 | PhRes +0.44\n(2D TPSA = NaN!)", (-0.35, 0.56)),
        ("C|C|C|C|C(LL)|C(s)|N|C(m)|C(s)|N|C(s)|C|O", "n=33 Spiro-Peptidomimetic\nPhRes +0.55 vs ClGNN −0.37", (3.65, 0.84)),
        ("C|C|C|C|C(sm)|C|C|N(s)|C(s)|c(m)|c(m)|O|C|C|N(m)", "MC-2182 (n=15)\nPhRes +0.90 (cRMSE 0.21)", (-0.35, 0.87)),
    ]
    gmap = g.set_index("group")
    for gkey, txt, (tx, ty) in callouts:
        if gkey not in gmap.index:
            continue
        r = gmap.loc[gkey]
        x, y = float(r["mean_clogp"]), float(r["rho|Ours: PhysRes_3D_GeoGNN_v2"])
        ax1.annotate(
            txt, (x, y), xytext=(tx, ty), textcoords="data",
            fontsize=7.3, fontweight="bold", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.22", fc="#ffffff", ec="#94a3b8", alpha=0.94, lw=0.8),
            arrowprops=dict(arrowstyle="->", color="#475569", lw=0.85, connectionstyle="arc3,rad=0.06"),
            zorder=5,
        )

    ax1.set_xlim(-0.5, 5.75)
    ax1.set_ylim(-0.78, 1.04)
    ax1.set_xlabel("Series Mean Lipophilicity (mean cLogP)")
    ax1.set_ylabel("PhysRes_3D_GeoGNN_v2 Within-Series Spearman ρ")
    ax1.legend(loc="lower left", fontsize=7.3, frameon=True, facecolor="#ffffff", framealpha=0.92, markerscale=0.72)
    ax1.set_title("A. Physical Failure-Mode Map across All 75 Strategy B Series\n(25/27 Anomalies Explained by 4 Physical Regimes; Size ∝ Series n)", pad=10)

    # --- Panel B: Prospective Series Anchor Calibration (m = 0..5) ---
    ax2.grid(color=PAL["grid"], lw=0.8, zorder=0)
    ms = np.array([0, 1, 2, 3, 5])

    def get_curve(model_name, method, col="pooled_rmse"):
        sub = prosp[(prosp["model"] == model_name) & (prosp["method"] == method)].set_index("m_anchors")
        return np.array([float(sub.loc[m, col]) for m in ms])

    # Naive unshrunk starts at m=0 baseline
    eb_combo = get_curve("Ours: 3D_Combo_Cal_RMSE", "EmpiricalBayes")
    eb_phys = get_curve("Ours: PhysRes_3D_GeoGNN_v2", "EmpiricalBayes")
    eb_phys_hb = get_curve("Ours: PhysRes_3D_GeoGNN_v2", "EmpiricalBayes", "high_bias_19_rmse")
    eb_pmf = get_curve("Ours: IMM1-GB PMF (Cal)", "EmpiricalBayes")
    naive_phys = np.array([eb_phys[0]] + [
        float(prosp[(prosp["model"] == "Ours: PhysRes_3D_GeoGNN_v2") &
                    (prosp["method"] == "NaiveUnshrunk") &
                    (prosp["m_anchors"] == m)]["pooled_rmse"].iloc[0])
        for m in [1, 2, 3, 5]
    ])
    claude_pub = np.array([0.637, 0.650, 0.620, 0.624, 0.607])

    ax2.plot(ms, naive_phys, ":x", color=PAL["neg"], lw=1.8, ms=6.5, label="Naive Unshrunk Shift (w=1, Hurts at m=1!)", zorder=3)
    ax2.plot(ms, claude_pub, "--s", color=PAL["claude"], lw=2.0, ms=5.8, label="Claude Published Series Model", zorder=3)
    ax2.plot(ms, eb_pmf, "-.^", color=PAL["phys_lt"], lw=1.8, ms=5.8, label="Ours: IMM1-GB PMF Cal (EB)", zorder=3)
    ax2.plot(ms, eb_phys, "-o", color=PAL["gnn"], lw=2.5, ms=6.8, label="Ours: PhysRes GeoGNN v2 (EB)", zorder=4)
    ax2.plot(ms, eb_combo, "-D", color=PAL["combo"], lw=2.5, ms=6.5, label="Ours: 3D_Combo Cal RMSE (EB)", zorder=5)
    ax2.plot(ms, eb_phys_hb, "--o", color=PAL["gold"], lw=2.0, ms=5.8, label="High-Bias 19 Series Only (PhysRes EB)", zorder=4)

    # Value labels at m=0 and m=5
    ax2.annotate(f"m=0: {eb_combo[0]:.3f}\n(Beats Claude m=5!)", xy=(0, eb_combo[0]), xytext=(0.45, 0.560),
                 fontsize=7.7, fontweight="bold", color=PAL["combo"],
                 arrowprops=dict(arrowstyle="->", color=PAL["combo"], lw=0.9))
    ax2.annotate(f"m=5: {eb_combo[-1]:.3f}", xy=(5, eb_combo[-1]), xytext=(3.85, 0.542),
                 fontsize=7.9, fontweight="bold", color=PAL["combo"],
                 arrowprops=dict(arrowstyle="->", color=PAL["combo"], lw=0.9))
    ax2.annotate(f"−0.201 drop!\n(0.757→0.556)", xy=(5, eb_phys_hb[-1]), xytext=(3.05, 0.688),
                 fontsize=7.7, fontweight="bold", color=PAL["gold"],
                 arrowprops=dict(arrowstyle="->", color=PAL["gold"], lw=0.9))
    ax2.annotate("0.754 spike\n(1-pt noise)", xy=(1, naive_phys[1]), xytext=(1.45, 0.742),
                 fontsize=7.6, fontweight="bold", color=PAL["neg"],
                 arrowprops=dict(arrowstyle="->", color=PAL["neg"], lw=0.9))

    ax2.set_xticks(ms)
    ax2.set_xticklabels(["m=0\n(Zero-Shot)", "m=1", "m=2", "m=3", "m=5\nAnchors"])
    ax2.set_ylim(0.525, 0.785)
    ax2.set_xlim(-0.25, 5.35)
    ax2.set_xlabel("Measured Anchor Compounds Revealed in New Series (m)")
    ax2.set_ylabel("Strict Held-Out RMSE (Log Peff Units, 75 Series)")
    ax2.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="#ffffff", framealpha=0.92)
    ax2.set_title("B. Prospective Series Anchor Calibration (Empirical Bayes)\n(Strict Leave-One-Series-Out Shrinkage Eliminates Vertical Bias)", pad=10)

    plt.tight_layout(w_pad=2.4)
    fig.savefig(MEDIA_DIR / "fig9_failure_taxonomy_and_prospective.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# INTERACTIVE PLOTLY FIGURES (f9, f10, f11) FOR HTML MANUSCRIPT
# =============================================================================
def build_series_plotly_html() -> dict[str, str]:
    g75, ref, strata, prosp, anom, tax, bsum = load_series_data()
    out = {}

    # --- f9: Series Overview + Reference Compounds ---
    f9 = make_subplots(
        rows=1, cols=2, column_widths=[0.54, 0.46], horizontal_spacing=0.11,
        subplot_titles=(
            "A. Within-Series Spearman ρ<br>(75 Strategy B Series, n ≥ 10)",
            "B. Reference-Compound Prediction<br>(73 Strategy B Series, Log Peff = −6.0)",
        ),
    )
    m_specs = [
        ("Claude: TPSA (2D)", "Claude<br>2D TPSA", PAL["claude_lt"]),
        ("Claude: OBC2 dG (300K)", "Claude<br>OBC2", PAL["claude"]),
        ("Claude: 3D-GNN+AIMNet2", "Claude<br>GNN+QM", "#475569"),
        ("Ours: IMM1-GB PMF (1 Eq, ZF)", "Ours<br>IMM1-GB", PAL["phys_lt"]),
        ("Ours: IMM1-GB+HCT+HBD (ZF)", "Ours<br>Phys Trio", PAL["phys"]),
        ("Ours: PhysRes_3D_GeoGNN_v2", "Ours<br>PhysRes", PAL["gnn"]),
        ("Ours: 3D_Combo_Cal_RMSE", "Ours<br>3D_Combo", PAL["combo"]),
    ]
    for mkey, lbl, col in m_specs:
        vals = g75[f"rho|{mkey}"].values
        f9.add_trace(go.Box(
            y=vals, name=lbl, marker_color=col, boxpoints="all", jitter=0.32, pointpos=0,
            marker=dict(size=4.5, opacity=0.55),
            text=[f"{g[:34]}... (n={n})" for g, n in zip(g75["group"], g75["n"])],
            hovertemplate="<b>%{x}</b><br>ρ = %{y:+.3f}<br>%{text}<extra></extra>",
            showlegend=False,
        ), row=1, col=1)
    f9.add_hline(y=0.0, line_dash="dash", line_color="#94a3b8", row=1, col=1)

    for _, r in ref.iterrows():
        is_ours = str(r["model"]).startswith("Ours:")
        col = PAL["combo"] if "Combo" in r["model"] else (
            PAL["gnn"] if "PhysRes" in r["model"] else (
                PAL["phys"] if "IMM1" in r["model"] or "HCT_asym" in r["model"] else (
                    PAL["ml"] if "Pure3D" in r["model"] else PAL["claude"]
                )
            )
        )
        f9.add_trace(go.Scatter(
            x=[r["rho_vs_y_ref"]], y=[r["quad_acc_pct"]],
            mode="markers+text" if r["model"] in {
                "Ours: IMM1-GB PMF (1 Eq, ZF)", "Ours: IMM1-GB PMF (Cal)",
                "Ours: PhysRes_3D_GeoGNN_v2", "Claude: TPSA (2D)", "Claude: 3D-GNN+AIMNet2"
            } else "markers",
            text=[r["model"].replace("Ours: ", "").replace("Claude: ", "")],
            textposition="bottom left" if "PMF (1" in r["model"] else ("top left" if is_ours else "bottom right"),
            textfont=dict(size=9.5, color=col),
            marker=dict(size=12 if is_ours else 9, color=col, symbol="star" if "PMF (1" in r["model"] else "circle",
                        line=dict(color="#ffffff", width=1.2)),
            hovertemplate=f"<b>{r['model']}</b><br>ρ(y_ref) = %{{x:+.3f}}<br>Quad Acc = %{{y:.1f}}%<br>RMSE = {r['rmse_y_ref']:.3f}<br>TP/TN/FP/FN = {int(r['TP'])}/{int(r['TN'])}/{int(r['FP'])}/{int(r['FN'])}<extra></extra>",
            showlegend=False,
        ), row=1, col=2)

    f9.update_yaxes(title_text="Within-Series Spearman ρ", range=[-0.82, 1.02], row=1, col=1)
    f9.update_xaxes(title_text="Reference-Compound Spearman ρ (73 Series)", range=[0.635, 0.82], row=1, col=2)
    f9.update_yaxes(title_text="Quadrant Accuracy at Log Peff = −6.0 (%)", range=[73.5, 94.5], row=1, col=2)
    f9.update_layout(height=470, template="plotly_white", margin=dict(t=68, b=52, l=55, r=28))
    out["f9"] = pio.to_html(f9, full_html=False, include_plotlyjs=False)

    # --- f10: cLogP Bell Curve + Regime Heatmap ---
    f10 = make_subplots(
        rows=1, cols=2, column_widths=[0.48, 0.52], horizontal_spacing=0.14,
        specs=[[{"secondary_y": True}, {"secondary_y": False}]],
        subplot_titles=(
            "A. Global cLogP Bell Curve & Interfacial Trap<br>(Peaks at cLogP ~4.5–5.0, Turns Over >5.0)",
            "B. Chemical Regime & pH 7.4 Domain Map<br>(Spearman ρ; Last Row = Stereoisomer Cliff Acc)",
        ),
    )
    fine = anom["part3_clogp_bell_curve_audit"]["fine_05_profile"]
    mids, ys, traps, ns = [], [], [], []
    for item in fine:
        lo, hi = [float(v) for v in item["range"].strip("[]()").split(",")]
        if lo < -0.5 or hi > 7.5 or item["n"] < 10:
            continue
        mids.append(0.5 * (lo + hi))
        ys.append(item["mean_y"])
        traps.append(item["mean_pmf_trap"])
        ns.append(item["n"])

    f10.add_trace(go.Scatter(
        x=mids, y=ys, mode="lines+markers", name="Mean Measured Log Peff",
        line=dict(color=PAL["gnn"], width=2.8), marker=dict(size=7),
        customdata=ns, hovertemplate="cLogP=%{x:.2f}<br>Mean Log Peff=%{y:.3f}<br>n=%{customdata}<extra></extra>",
    ), row=1, col=1, secondary_y=False)
    f10.add_trace(go.Scatter(
        x=mids, y=traps, mode="lines+markers", name="IMM1-GB Trap Depth (kcal/mol)",
        line=dict(color=PAL["gold"], width=2.4, dash="dash"), marker=dict(size=7, symbol="triangle-up"),
        hovertemplate="cLogP=%{x:.2f}<br>Trap Depth=%{y:.2f} kcal/mol<extra></extra>",
    ), row=1, col=1, secondary_y=True)
    f10.add_vline(x=5.0, line_dash="dash", line_color=PAL["neg"], row=1, col=1)

    smap = strata.set_index("stratum")
    p_sum = bsum["papers_summary"]
    cliff_m = bsum["cliffs_and_stereo"]["models"]
    row_defs = [
        ("Neutral q74=0 (1805)", "strata", "pH 7.4: Neutral (q74 = 0)"),
        ("Monocation +1 (1453)", "strata", "pH 7.4: Monocation (q74 = +1)"),
        ("Dication +2 (163)", "strata", "pH 7.4: Dication (q74 = +2)"),
        ("Polycation >=+3 (16)", "strata", "pH 7.4: Polycation (q74 >= +3)"),
        ("HBD <= 2 (2548)", "strata", "HBD <= 2"),
        ("HBD == 3 (491)", "strata", "HBD == 3"),
        ("HBD >= 4 (405)", "strata", "HBD >= 4 (Claude collapse)"),
        ("cLogP 2–4 (1701)", "strata", "cLogP 2.0 - 4.0 (Sweet spot)"),
        ("cLogP >= 6 (65)", "strata", "cLogP >= 6.0 (Hyper-lipophilic)"),
        ("Non-Rz Centered (224)", "nrz_bc", None),
        ("Stereoisomer Cliffs (29)", "stereo", None),
    ]
    col_defs = [
        ("Claude: TPSA (2D)", "TPSA"),
        ("Claude: OBC2 dG (300K)", "OBC2"),
        ("Claude: 3D-GNN+AIMNet2", "ClGNN"),
        ("Ours: IMM1-GB PMF (1 Eq, ZF)", "PMF"),
        ("Ours: PhysRes_3D_GeoGNN_v2", "PhysRes"),
        ("Ours: 3D_Combo_Cal_RMSE", "Combo"),
    ]
    zmat = []
    tmat = []
    for _, rtype, key in row_defs:
        zrow, trow = [], []
        for mkey, _ in col_defs:
            v = float(smap.loc[key, f"rho|{mkey}"]) if rtype == "strata" else (
                float(p_sum[mkey]["nrz_224_both_centered_rho"]) if rtype == "nrz_bc" else float(cliff_m[mkey]["stereo_acc_dy05"])
            )
            zrow.append(v)
            trow.append(f"{v*100:.0f}%" if rtype == "stereo" else f"{v:+.2f}")
        zmat.append(zrow)
        tmat.append(trow)

    f10.add_trace(go.Heatmap(
        z=zmat[::-1], x=[c[1] for c in col_defs], y=[r[0] for r in row_defs][::-1],
        text=tmat[::-1], texttemplate="%{text}", textfont=dict(size=10),
        colorscale="RdYlGn", zmin=-0.35, zmax=0.78, colorbar=dict(title="ρ / Acc", len=0.88),
        hovertemplate="Regime: %{y}<br>Model: %{x}<br>Score: %{text}<extra></extra>",
    ), row=1, col=2)

    f10.update_xaxes(title_text="cLogP (0.5-unit bins)", row=1, col=1)
    f10.update_yaxes(title_text="Mean PAMPA Log Peff", range=[-7.2, -5.3], row=1, col=1, secondary_y=False)
    f10.update_yaxes(title_text="IMM1-GB Trap Depth (kcal/mol)", range=[0.0, 2.5], row=1, col=1, secondary_y=True)
    f10.update_layout(height=500, template="plotly_white", margin=dict(t=68, b=52, l=55, r=30),
                      legend=dict(orientation="h", y=-0.18, x=0.0))
    out["f10"] = pio.to_html(f10, full_html=False, include_plotlyjs=False)

    # --- f11: Failure Taxonomy Scatter + Prospective EB Anchor Calibration ---
    f11 = make_subplots(
        rows=1, cols=2, column_widths=[0.52, 0.48], horizontal_spacing=0.11,
        subplot_titles=(
            "A. 75 Strategy B Series: PhysRes ρ vs. Mean cLogP<br>(Hover Any Series for Exact Chemistry & Anomaly Flags)",
            "B. Prospective Series Anchor Calibration (m = 0..5)<br>(Empirical Bayes Shrinkage vs. Naive & Claude)",
        ),
    )
    g = g75.copy()
    g["regime"] = g.apply(_classify_series_regime, axis=1)
    reg_colors = {
        "Standard desolvation-limited series": PAL["gnn"],
        "Hyper-lipophilic turnover (cLogP >= 4, ρ_cLogP < -0.1)": PAL["neg"],
        "pH 7.4 charged basic amines (>=80% charged)": PAL["gold"],
        "Ultra-polar / assay-floor compressed (y <= -6.7)": PAL["ml"],
        "Low dynamic range (y_SD < 0.40, near noise)": PAL["claude"],
    }
    for reg, col in reg_colors.items():
        sub = g[g["regime"] == reg]
        f11.add_trace(go.Scatter(
            x=sub["mean_clogp"], y=sub["rho|Ours: PhysRes_3D_GeoGNN_v2"],
            mode="markers", name=reg.split(" (")[0],
            marker=dict(size=np.clip(np.sqrt(sub["n"]) * 3.1, 7, 26), color=col, opacity=0.80,
                        line=dict(color="#ffffff", width=0.9)),
            customdata=np.stack([
                sub["group"], sub["n"], sub["rho|Claude: TPSA (2D)"], sub["rho|Claude: 3D-GNN+AIMNet2"],
                sub["rho|Ours: IMM1-GB PMF (1 Eq, ZF)"], sub["rmse|Ours: PhysRes_3D_GeoGNN_v2"],
                sub["bias|Ours: PhysRes_3D_GeoGNN_v2"], 100 * sub["frac_charged_ph74"]
            ], axis=1),
            hovertemplate=(
                "<b>%{customdata[0]}</b> (n=%{customdata[1]})<br>"
                "Mean cLogP: %{x:.2f} | Charged pH 7.4: %{customdata[7]:.0f}%<br>"
                "PhysRes ρ: <b>%{y:+.3f}</b> | RMSE: %{customdata[5]:.2f} | Bias: %{customdata[6]:+.2f}<br>"
                "PMF ρ: %{customdata[4]:+.3f} | TPSA ρ: %{customdata[2]:+.3f} | ClGNN ρ: %{customdata[3]:+.3f}<extra></extra>"
            ),
        ), row=1, col=1)
    f11.add_hline(y=0.0, line_dash="dash", line_color="#64748b", row=1, col=1)
    f11.add_vline(x=4.5, line_dash="dot", line_color=PAL["neg"], row=1, col=1)

    ms = [0, 1, 2, 3, 5]
    def get_c(mname, method, col="pooled_rmse"):
        sub = prosp[(prosp["model"] == mname) & (prosp["method"] == method)].set_index("m_anchors")
        return [float(sub.loc[m, col]) for m in ms]

    eb_combo = get_c("Ours: 3D_Combo_Cal_RMSE", "EmpiricalBayes")
    eb_phys = get_c("Ours: PhysRes_3D_GeoGNN_v2", "EmpiricalBayes")
    eb_hb = get_c("Ours: PhysRes_3D_GeoGNN_v2", "EmpiricalBayes", "high_bias_19_rmse")
    naive_phys = [eb_phys[0]] + [
        float(prosp[(prosp["model"] == "Ours: PhysRes_3D_GeoGNN_v2") &
                    (prosp["method"] == "NaiveUnshrunk") &
                    (prosp["m_anchors"] == m)]["pooled_rmse"].iloc[0])
        for m in [1, 2, 3, 5]
    ]
    claude_pub = [0.637, 0.650, 0.620, 0.624, 0.607]

    curves = [
        ("Naive Unshrunk Shift (w=1)", naive_phys, PAL["neg"], "dot", "x"),
        ("Claude Published Series Model", claude_pub, PAL["claude"], "dash", "square"),
        ("Ours: PhysRes GeoGNN v2 (EB)", eb_phys, PAL["gnn"], "solid", "circle"),
        ("Ours: 3D_Combo Cal RMSE (EB)", eb_combo, PAL["combo"], "solid", "diamond"),
        ("High-Bias 19 Series (PhysRes EB)", eb_hb, PAL["gold"], "dashdot", "circle-open"),
    ]
    for cname, vals, col, dash, sym in curves:
        f11.add_trace(go.Scatter(
            x=ms, y=vals, mode="lines+markers", name=cname,
            line=dict(color=col, width=2.4, dash=dash), marker=dict(size=8, symbol=sym),
            hovertemplate=f"<b>{cname}</b><br>m=%{{x}} anchors<br>RMSE=%{{y:.3f}}<extra></extra>",
        ), row=1, col=2)

    f11.update_xaxes(title_text="Series Mean cLogP", range=[-0.5, 5.75], row=1, col=1)
    f11.update_yaxes(title_text="PhysRes Within-Series Spearman ρ", range=[-0.78, 1.02], row=1, col=1)
    f11.update_xaxes(title_text="Measured Anchor Compounds Revealed (m)", tickvals=ms, row=1, col=2)
    f11.update_yaxes(title_text="Held-Out RMSE (Log Peff)", range=[0.53, 0.78], row=1, col=2)
    f11.update_layout(height=500, template="plotly_white", margin=dict(t=68, b=88, l=55, r=28),
                      legend=dict(orientation="h", y=-0.24, x=0.0, font=dict(size=9.5)))
    out["f11"] = pio.to_html(f11, full_html=False, include_plotlyjs=False)

    return out


def main():
    g75, ref, strata, prosp, anom, tax, bsum = load_series_data()
    print("Generating 300-DPI series benchmark figures (fig7, fig8, fig9)...")
    make_fig7(g75, ref)
    make_fig8(strata, anom)
    make_fig9(g75, prosp)
    print("Wrote:")
    for fn in ["fig7_series_benchmark_overview.png", "fig8_clogp_bellcurve_and_strata.png", "fig9_failure_taxonomy_and_prospective.png"]:
        p = MEDIA_DIR / fn
        print(f"  {p} ({p.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
