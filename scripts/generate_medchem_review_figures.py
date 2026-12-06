#!/usr/bin/env python3
"""
Generate 300-DPI publication-grade quantitative Matplotlib figures for the
J. Med. Chem. Perspective / Review on Macrocycle Membrane Permeability:
  1. docs/media/medchem_playbook/figM_S1_chemspace_heatmap_bellcurve.png
  2. docs/media/medchem_playbook/figM_S2_hydration_hbd_charge_paradox.png
  3. docs/media/medchem_playbook/figM_S3_mmp_monomer_efflux.png
  4. docs/media/medchem_playbook/figM_S4_cycpeptmpdb_independent_bench.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

ROOT = Path("/Users/leelasdodda/Codes/openmm-with-docking")
REV_DIR = ROOT / "scratch/medchem_review"
CYC_DIR = ROOT / "scratch/cycpeptmpdb_bench"
OUT_DIR = ROOT / "docs/media/medchem_playbook"
OUT_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 1.0,
    "axes.labelcolor": "#0F172A",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "savefig.dpi": 300,
})

# Harmonized J. Med. Chem. / PaperBanana color palette
TEAL = "#0F766E"
TEAL_LIGHT = "#CCFBF1"
BLUE = "#2563EB"
BLUE_LIGHT = "#DBEAFE"
PURPLE = "#7C3AED"
PURPLE_LIGHT = "#EDE9FE"
CRIMSON = "#DC2626"
CRIMSON_LIGHT = "#FEE2E2"
AMBER = "#D97706"
AMBER_LIGHT = "#FEF3C7"
TERRACOTTA = "#C2410C"
SLATE = "#475569"
SLATE_DARK = "#0F172A"
SLATE_LIGHT = "#F8FAFC"


def style_axes(ax, grid_axis: str = "y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color="#E2E8F0", ls="--", lw=0.75, zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Chemotype classifier (identical logic to analyze_medchem_review_stats.py)
# ---------------------------------------------------------------------------
_AMIDE_PAT = Chem.MolFromSmarts("[CX3](=[OX1])[NX3]")
_NME_AMIDE_PAT = Chem.MolFromSmarts("[CX3](=[OX1])[NX3]([CH3])[#6]")
_ESTER_PAT = Chem.MolFromSmarts("[CX3](=[OX1])[OX2][#6]")
_SULF_PAT = Chem.MolFromSmarts("[SX4](=[OX1])(=[OX1])[NX3]")


def classify_chemotype_short(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "Other"
    ri = mol.GetRingInfo()
    macro_atoms: set[int] = set()
    for r in ri.AtomRings():
        if len(r) >= 12:
            macro_atoms.update(r)
    if not macro_atoms and ri.AtomRings():
        macro_atoms = set(max(ri.AtomRings(), key=len))

    # Check ring sulfonamide & ring ester first (same priority order as analyze_medchem_review_stats)
    ring_sulf = any(
        (m[0] in macro_atoms and m[3] in macro_atoms)
        for m in mol.GetSubstructMatches(_SULF_PAT)
    )
    ring_ester = any(
        (m[0] in macro_atoms and m[2] in macro_atoms)
        for m in mol.GetSubstructMatches(_ESTER_PAT)
    )
    n_amide = len(mol.GetSubstructMatches(_AMIDE_PAT))
    n_nme = len(mol.GetSubstructMatches(_NME_AMIDE_PAT))

    if ring_sulf:
        return "Sulfonamide"
    if ring_ester:
        return "Depsipeptide"
    if n_amide >= 3 and n_nme >= 1:
        return "N-Me Peptide"
    if n_amide >= 3:
        return "Unmethyl. Peptide"
    if n_amide == 2:
        return "Semi-Peptidic"
    return "Non-Peptidic"


# ---------------------------------------------------------------------------
# Figure M_S1: 3-Panel Chemical Space (PMI), cLogP x HBD Heatmap, Bell Curves
# ---------------------------------------------------------------------------
def build_figM_S1():
    clean = pd.read_csv(REV_DIR / "ref_tables/clean.csv")
    p2 = pd.read_csv(ROOT / "scratch/hc/physics_v2_3444.csv")
    df3 = clean.merge(p2[["InchiKey", "npr1_mem", "npr2_mem"]], on="InchiKey", how="left")
    df3["ctype"] = [classify_chemotype_short(s) for s in df3["smiles"]]

    hm = pd.read_csv(REV_DIR / "clogp_hbd_heatmap.csv")
    bc = pd.read_csv(REV_DIR / "clogp_bellcurve_all_assays.csv")

    fig = plt.figure(figsize=(19.0, 6.8), dpi=300)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.15, 1.18], wspace=0.26, left=0.045, right=0.985, top=0.790, bottom=0.115)

    fig.text(
        0.50, 0.968,
        "Macrocycle Chemical Space, Empirical cLogP × HBD Permeability Grid & Multi-Assay Bell Curves",
        ha="center", va="top", fontsize=17.0, fontweight="bold", color=SLATE_DARK,
    )
    fig.text(
        0.50, 0.916,
        "Quantitative Analysis Across 12,114 Macrocycles (PAMPA N = 3,444  |  Cellular Caco-2/MDCK N = 757  |  Train-Disjoint CycPeptMPDB N = 7,913)",
        ha="center", va="top", fontsize=10.8, color=SLATE,
    )

    # ---- Panel A: PMI 3D Shape Triangle ----
    axA = fig.add_subplot(gs[0, 0])
    # Triangle boundary: Rod (0,1), Disk (0.5,0.5), Sphere (1,1)
    tri_x = [0.0, 0.5, 1.0, 0.0]
    tri_y = [1.0, 0.5, 1.0, 1.0]
    axA.fill(tri_x, tri_y, color="#F8FAFC", zorder=0)
    axA.plot(tri_x, tri_y, color="#475569", lw=1.6, zorder=1)
    # Subtle reference lines
    axA.plot([0.25, 0.75], [0.75, 0.75], color="#CBD5E1", lw=0.8, ls=":", zorder=1)
    axA.plot([0.5, 0.5], [0.5, 1.0], color="#CBD5E1", lw=0.8, ls=":", zorder=1)

    ctype_cfg = [
        ("Non-Peptidic", TEAL, "o"),
        ("Semi-Peptidic", BLUE, "s"),
        ("Unmethyl. Peptide", CRIMSON, "^"),
        ("N-Me Peptide", PURPLE, "D"),
        ("Depsipeptide", AMBER, "v"),
        ("Sulfonamide", SLATE, "P"),
    ]
    for name, col, mk in ctype_cfg:
        sub = df3[df3["ctype"] == name].dropna(subset=["npr1_mem", "npr2_mem"])
        if len(sub) == 0:
            continue
        axA.scatter(
            sub["npr1_mem"], sub["npr2_mem"], s=10, color=col, alpha=0.18,
            edgecolors="none", zorder=2, rasterized=True,
        )
    # Plot crisp chemotype medians on top
    for name, col, mk in ctype_cfg:
        sub = df3[df3["ctype"] == name].dropna(subset=["npr1_mem", "npr2_mem"])
        if len(sub) == 0:
            continue
        mx, my = float(sub["npr1_mem"].median()), float(sub["npr2_mem"].median())
        axA.scatter(
            [mx], [my], s=110, marker=mk, facecolor=col, edgecolor="#FFFFFF",
            linewidths=1.4, label=f"{name} ({mx:.2f}, {my:.2f})", zorder=5,
        )

    axA.text(0.01, 1.015, "Rod (0, 1)", ha="left", va="bottom", fontsize=9.2, fontweight="bold", color=SLATE_DARK)
    axA.text(0.99, 1.015, "Sphere (1, 1)", ha="right", va="bottom", fontsize=9.2, fontweight="bold", color=SLATE_DARK)
    axA.text(0.46, 0.485, "Disk (0.5, 0.5)", ha="right", va="top", fontsize=9.0, fontweight="bold", color=SLATE_DARK)
    axA.annotate(
        "Macrocycle 3D Core:\nFlattened Disk–Rod\n(NPR1 ≈ 0.42–0.47)",
        xy=(0.43, 0.85), xytext=(-0.01, 0.62),
        fontsize=8.0, fontweight="bold", color=TEAL,
        bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec=TEAL, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
        zorder=6,
    )

    axA.set_xlim(-0.04, 1.04)
    axA.set_ylim(0.43, 1.07)
    axA.set_xlabel("3D Principal Moment Ratio NPR1 (I₁ / I₃)", fontsize=10.2, fontweight="bold")
    axA.set_ylabel("3D Principal Moment Ratio NPR2 (I₂ / I₃)", fontsize=10.2, fontweight="bold")
    axA.set_title("A. 3D PMI Shape Space by Chemotype\n(Membrane-Lowest Ensemble, N = 3,444)", fontsize=11.2, fontweight="bold", pad=10)
    style_axes(axA, grid_axis="none")
    axA.legend(
        loc="lower right", fontsize=7.4, frameon=True, facecolor="#FFFFFF",
        edgecolor="#CBD5E1", framealpha=0.96, handletextpad=0.35, borderpad=0.35,
    )

    # ---- Panel B: Empirical cLogP x HBD 2D Permeability Heatmap ----
    axB = fig.add_subplot(gs[0, 1])
    hm_p = hm[hm["dataset"] == "PAMPA_3444"].copy()
    clogp_order = ["<1", "1-2", "2-3", "3-4", "4-5", "5-6", ">=6"]
    hbd_order = ["0", "1", "2", "3", "4", ">=5"]

    mat_y = np.full((len(hbd_order), len(clogp_order)), np.nan)
    mat_n = np.zeros((len(hbd_order), len(clogp_order)), dtype=int)
    for _, r in hm_p.iterrows():
        if str(r["hbd_bin"]) in hbd_order and str(r["clogp_bin"]) in clogp_order:
            ri = hbd_order.index(str(r["hbd_bin"]))
            ci = clogp_order.index(str(r["clogp_bin"]))
            mat_n[ri, ci] = int(r["n"])
            if int(r["n"]) >= 5:
                mat_y[ri, ci] = float(r["median_y"])

    cmap = LinearSegmentedColormap.from_list(
        "medchem_div", ["#B91C1C", "#F87171", "#FEF3C7", "#5EEAD4", "#0F766E"]
    )
    cmap.set_bad(color="#F1F5F9")
    im = axB.imshow(mat_y, cmap=cmap, vmin=-7.3, vmax=-5.1, aspect="auto", origin="lower")

    for ri in range(len(hbd_order)):
        for ci in range(len(clogp_order)):
            n_val = mat_n[ri, ci]
            y_val = mat_y[ri, ci]
            if n_val >= 5 and np.isfinite(y_val):
                txt_col = "#FFFFFF" if (y_val <= -6.85 or y_val >= -5.50) else "#0F172A"
                axB.text(ci, ri + 0.13, f"{y_val:.2f}", ha="center", va="center", fontsize=8.4, fontweight="bold", color=txt_col)
                axB.text(ci, ri - 0.22, f"n={n_val}", ha="center", va="center", fontsize=6.9, color=txt_col, alpha=0.9)
            else:
                axB.text(ci, ri, f"n={n_val}" if n_val > 0 else "—", ha="center", va="center", fontsize=7.0, color="#94A3B8")

    # Highlight Oral Sweet Spot (cLogP 2-5 -> cols 2..4, HBD 0-2 -> rows 0..2)
    rect_sweet = patches.Rectangle(
        (1.5, -0.5), 3.0, 3.0, fill=False, edgecolor="#065F46", linewidth=2.4, linestyle="--", zorder=5,
    )
    axB.add_patch(rect_sweet)
    axB.annotate(
        "Oral Sweet Spot\ncLogP 2–5, HBD ≤ 2",
        xy=(4.5, 2.45), xytext=(5.5, 4.1),
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec="#059669", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.3), zorder=6,
    )

    axB.set_xticks(range(len(clogp_order)))
    axB.set_xticklabels(clogp_order, fontsize=9.2, fontweight="bold")
    axB.set_yticks(range(len(hbd_order)))
    axB.set_yticklabels(hbd_order, fontsize=9.2, fontweight="bold")
    axB.set_xlabel("Lipophilicity Bin (cLogP)", fontsize=10.2, fontweight="bold")
    axB.set_ylabel("Hydrogen Bond Donors (HBD)", fontsize=10.2, fontweight="bold")
    axB.set_title("B. Empirical cLogP × HBD Permeability Grid\n(Median PAMPA Log Peff, N = 3,444)", fontsize=11.2, fontweight="bold", pad=10)
    cbar = fig.colorbar(im, ax=axB, fraction=0.044, pad=0.025)
    cbar.set_label("Median Log Peff (cm/s)", fontsize=8.8, fontweight="bold", color=SLATE_DARK)
    cbar.ax.tick_params(labelsize=8.2)

    # ---- Panel C: Multi-Assay cLogP Bell Curves ----
    axC = fig.add_subplot(gs[0, 2])
    bins = ["<0", "0-1", "1-2", "2-3", "3-4", "4-5", "5-6", ">=6"]
    x_pos = np.arange(len(bins))

    # Right-tail trap shaded region
    axC.axvspan(5.5, 7.35, color="#FEF3C7", alpha=0.55, zorder=0)
    axC.axvline(5.5, color=AMBER, ls="--", lw=1.3, zorder=1)
    axC.text(6.42, -4.45, "cLogP > 5\nLipid Core\nTrap Zone", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#92400E")

    # Left-tail artifact highlight
    axC.axvspan(-0.35, 0.5, color="#F1F5F9", alpha=0.65, zorder=0)

    series_cfg = [
        ("PAMPA_Rzepiela_3220", "Rzepiela PAMPA (3,220)", BLUE, "o", "-", 2.3),
        ("PAMPA_3444_All", "Pooled PAMPA (3,444)", SLATE, "d", "--", 1.6),
        ("Cellular_757_All", "Cellular Caco-2/MDCK (757)", TEAL, "s", "-", 2.3),
        ("CycPeptMPDB_PAMPA_Uncens", "CycPeptMPDB PAMPA (7,913)", PURPLE, "^", "-", 2.3),
    ]

    for cohort, lbl, col, mk, ls, lw in series_cfg:
        sub = bc[bc["cohort"] == cohort].set_index("clogp_bin")
        ys = [float(sub.loc[b, "median_y"]) if (b in sub.index and int(sub.loc[b, "n"]) >= 10) else np.nan for b in bins]
        axC.plot(x_pos, ys, marker=mk, color=col, ls=ls, lw=lw, ms=6.2, markeredgecolor="#FFFFFF", markeredgewidth=0.8, label=lbl, zorder=4)

    # Left-tail artifact callout
    axC.annotate(
        "cLogP < 0 artifact:\nPure Rzepiela = −7.16\n(External studies pull pooled up)",
        xy=(0.0, -6.72), xytext=(0.45, -7.42),
        fontsize=7.8, fontweight="bold", color=SLATE_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#64748B", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.1),
        zorder=6,
    )
    # CycPeptMPDB right-tail collapse callout
    axC.annotate(
        "CycPeptMPDB collapse:\n−5.48 → −7.00!",
        xy=(6.0, -6.99), xytext=(4.15, -7.28),
        fontsize=8.0, fontweight="bold", color=PURPLE,
        bbox=dict(boxstyle="round,pad=0.22", fc="#F5F3FF", ec=PURPLE, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.2),
        zorder=6,
    )

    axC.axhline(-6.0, color="#94A3B8", ls=":", lw=1.0, zorder=1)
    axC.text(7.28, -5.97, "Perm (−6.0)", ha="right", va="bottom", fontsize=7.6, color="#64748B", style="italic")

    axC.set_xticks(x_pos)
    axC.set_xticklabels(bins, fontsize=9.0, fontweight="bold")
    axC.set_xlim(-0.35, 7.35)
    axC.set_ylim(-7.70, -4.35)
    axC.set_xlabel("Lipophilicity Bin (cLogP)", fontsize=10.2, fontweight="bold")
    axC.set_ylabel("Median Permeability (Log Peff / Papp)", fontsize=10.2, fontweight="bold")
    axC.set_title("C. Multi-Assay cLogP Bell Curves\n(Left-Tail Artifact & Right-Tail Membrane Trap)", fontsize=11.2, fontweight="bold", pad=10)
    style_axes(axC, grid_axis="y")
    axC.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95)

    out_path = OUT_DIR / "figM_S1_chemspace_heatmap_bellcurve.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure M_S2: Hydration Ladder, Endo vs Exo HBD & Charge Simpson's Paradox
# ---------------------------------------------------------------------------
def build_figM_S2():
    hyd = pd.read_csv(REV_DIR / "hydration_ladder.csv")
    hbd = pd.read_csv(REV_DIR / "hbd_hierarchy.csv")
    chg = pd.read_csv(REV_DIR / "charge_simpsons_paradox.csv")
    am = pd.read_csv(REV_DIR / "amine_chemotypes.csv")
    mmp = pd.read_csv(REV_DIR / "mmp_atlas.csv")

    fig = plt.figure(figsize=(19.2, 7.5), dpi=300)
    outer = gridspec.GridSpec(1, 3, width_ratios=[1.12, 1.08, 1.15], wspace=0.28, left=0.115, right=0.985, top=0.800, bottom=0.095)

    fig.text(
        0.50, 0.972,
        "Physical Desolvation Hierarchy: Functional-Group ΔG_hyd, HBD Topology & Charge Simpson's Paradox",
        ha="center", va="top", fontsize=17.0, fontweight="bold", color=SLATE_DARK,
    )
    fig.text(
        0.50, 0.922,
        "Panel A: Experimental FreeSolv ΔG_hyd (N = 426)   |   Panel B: Endocyclic vs. Exocyclic HBD & Subtypes (N = 3,444)   |   Panel C: Charge Paradox & Amine Classes",
        ha="center", va="top", fontsize=10.6, color=SLATE,
    )

    # ---- Panel A: Experimental ΔG_hyd Functional-Group Ladder ----
    axA = fig.add_subplot(outer[0, 0])
    hf = hyd[hyd["level"] == "fine_functional_group"].copy()
    keep_groups = [
        "Amide", "Carboxylic Acid (neutral)", "Phenol OH", "Primary Amine (NH2)",
        "Pyridine / Azine (sp2 N)", "Aliphatic Alcohol OH", "Secondary Amine (NH)",
        "Nitrile", "Tertiary Amine (NR3)", "Ketone / Aldehyde", "Ester",
        "Ether", "Hydrocarbon Aromatic", "Halide", "Alkane / Alkene",
    ]
    hf = hf[hf["group"].isin(keep_groups)].sort_values("median_dG_hyd_kcal", ascending=True).reset_index(drop=True)
    short_names = {
        "Carboxylic Acid (neutral)": "Carboxylic Acid",
        "Primary Amine (NH2)": "Primary Amine (NH₂)",
        "Pyridine / Azine (sp2 N)": "Pyridine (sp² N)",
        "Aliphatic Alcohol OH": "Aliphatic OH",
        "Secondary Amine (NH)": "Secondary Amine (NH)",
        "Tertiary Amine (NR3)": "Tertiary Amine (NR₃)",
        "Ketone / Aldehyde": "Ketone / Aldehyde",
        "Hydrocarbon Aromatic": "Aromatic Ring",
        "Alkane / Alkene": "Alkane / Alkene",
    }
    labels_a = [f"{short_names.get(g, g)} (n={int(n)})" for g, n in zip(hf["group"], hf["n"])]
    y_pos = np.arange(len(hf))

    axA.axvline(0.0, color="#64748B", lw=1.1, ls="--", zorder=1)
    for i, r in hf.iterrows():
        med = float(r["median_dG_hyd_kcal"])
        q25, q75 = float(r["q25_dG_hyd_kcal"]), float(r["q75_dG_hyd_kcal"])
        has_hbd = float(r["has_hbd_pct"]) > 0
        if has_hbd:
            col = CRIMSON
        elif med < -1.5:
            col = BLUE
        else:
            col = TEAL
        axA.plot([q25, q75], [i, i], color=col, lw=2.6, alpha=0.55, zorder=2)
        axA.scatter([med], [i], s=58, color=col, edgecolor="#FFFFFF", lw=0.8, zorder=3)
        x_txt = q25 - 0.25 if med < -2.0 else q75 + 0.25
        ha = "right" if med < -2.0 else "left"
        if med < -8.5:
            x_txt, ha = q75 + 0.30, "left"
        axA.text(x_txt, i, f"{med:+.2f}", ha=ha, va="center", fontsize=8.0, fontweight="bold", color=col)

    # Legend for color coding
    axA.scatter([], [], s=48, color=CRIMSON, label="H-Bond Donor (HBD)")
    axA.scatter([], [], s=48, color=BLUE, label="Polar Acceptor (HBA)")
    axA.scatter([], [], s=48, color=TEAL, label="Hydrophobic / Weak")
    axA.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    axA.annotate(
        "~8–9 kcal/mol desolvation wall\nper naked amide N–H!",
        xy=(-8.9, 0.0), xytext=(-4.5, 2.2),
        fontsize=7.9, fontweight="bold", color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.22", fc=CRIMSON_LIGHT, ec=CRIMSON, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.2),
        zorder=6,
    )

    axA.set_yticks(y_pos)
    axA.set_yticklabels(labels_a, fontsize=8.3, fontweight="bold")
    axA.invert_yaxis()
    axA.set_xlim(-11.4, 4.0)
    axA.set_xlabel("Experimental Hydration Free Energy ΔG_hyd (kcal/mol)", fontsize=9.8, fontweight="bold")
    axA.set_title("A. Experimental Functional-Group ΔG_hyd Ladder\n(Median + IQR Across 426 Compounds)", fontsize=11.0, fontweight="bold", pad=8)
    style_axes(axA, grid_axis="x")

    # ---- Panel B: Stacked B1 (Endo vs Exo HBD) + B2 (Donor Subtypes) ----
    gsB = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 1], height_ratios=[1.12, 1.0], hspace=0.42)
    axB1 = fig.add_subplot(gsB[0, 0])
    axB2 = fig.add_subplot(gsB[1, 0])

    ee = hbd[hbd["analysis"] == "endo_vs_exo_matched_HBD"].copy()
    hbd_bins = ["HBD=1", "HBD=2", "HBD=3", "HBD=4"]
    endo_pct, exo_pct, endo_med, exo_med = [], [], [], []
    for hb in hbd_bins:
        sub_e = ee[(ee["slice"] == hb) & (ee["group"] == "Pure Endocyclic (exo=0)")]
        sub_x = ee[(ee["slice"] == hb) & (ee["group"] == "Any Exocyclic (exo>=1)")]
        endo_pct.append(float(sub_e["pct_permeable_ge_m6"].iloc[0]))
        exo_pct.append(float(sub_x["pct_permeable_ge_m6"].iloc[0]))
        endo_med.append(float(sub_e["median_y"].iloc[0]))
        exo_med.append(float(sub_x["median_y"].iloc[0]))

    xb = np.arange(len(hbd_bins))
    bw = 0.36
    b1 = axB1.bar(xb - bw / 2, endo_pct, bw, color=TEAL, edgecolor="#FFFFFF", lw=0.8, label="Pure Endocyclic (exo=0)", zorder=3)
    b2 = axB1.bar(xb + bw / 2, exo_pct, bw, color=CRIMSON, edgecolor="#FFFFFF", lw=0.8, label="Any Exocyclic (exo≥1)", zorder=3)

    for rect, val in zip(b1, endo_pct):
        axB1.text(rect.get_x() + rect.get_width() / 2, val + 2.0, f"{val:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=TEAL)
    for rect, val in zip(b2, exo_pct):
        axB1.text(rect.get_x() + rect.get_width() / 2, val + 2.0, f"{val:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=CRIMSON)

    # Significance callouts
    for xi, ptxt, y_top in [(0, "p=1e-11", 83), (2, "p=3e-7", 63), (3, "p=1e-19", 101)]:
        axB1.text(xi, y_top, ptxt, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=SLATE_DARK)

    axB1.set_xticks(xb)
    axB1.set_xticklabels(hbd_bins, fontsize=9.0, fontweight="bold")
    axB1.set_ylim(0, 128)
    axB1.set_ylabel("% Permeable (≥ −6)", fontsize=9.2, fontweight="bold")
    axB1.set_title("B1. Endocyclic vs. Exocyclic HBD at Matched Count", fontsize=10.5, fontweight="bold", pad=6)
    style_axes(axB1, grid_axis="y")
    axB1.legend(loc="upper center", ncol=2, fontsize=7.6, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    # B2: Donor-Subtype Hierarchy (All_3444)
    ds = hbd[(hbd["analysis"] == "donor_subtype_hierarchy") & (hbd["slice"] == "All_3444")].copy()
    keep_ds = [
        ("Zero HBD (HBD=0)", "Zero HBD (0)", TEAL),
        ("Amide NH (any)", "Sec. Amide NH", BLUE),
        ("Heteroaryl NH (indole/pyrazole/etc.)", "Heteroaryl NH", PURPLE),
        ("Aliphatic OH", "Aliphatic OH", AMBER),
        ("Sulfonamide NH", "Sulfonamide NH", TERRACOTTA),
        ("Primary Amide CONH2", "Primary CONH₂", CRIMSON),
        ("Phenol OH", "Phenol OH", "#991B1B"),
    ]
    ds_rows = []
    for raw_g, nice_g, col in keep_ds:
        r = ds[ds["group"] == raw_g].iloc[0]
        ds_rows.append((nice_g, float(r["median_y"]), float(r["pct_permeable_ge_m6"]), int(r["n"]), col))
    y_ds = np.arange(len(ds_rows))
    axB2.barh(y_ds, [r[2] for r in ds_rows], color=[r[4] for r in ds_rows], height=0.66, alpha=0.90, zorder=3)
    for i, (nice_g, med, pct, n, col) in enumerate(ds_rows):
        axB2.text(pct + 1.8, i, f"{pct:.0f}% (med {med:.2f})", ha="left", va="center", fontsize=7.8, fontweight="bold", color=col)
    axB2.set_yticks(y_ds)
    axB2.set_yticklabels([r[0] for r in ds_rows], fontsize=8.4, fontweight="bold")
    axB2.invert_yaxis()
    axB2.set_xlim(0, 118)
    axB2.set_xlabel("% Permeable (Log Peff ≥ −6.0)", fontsize=9.2, fontweight="bold")
    axB2.set_title("B2. Donor-Subtype Permeability Penalty (PAMPA)", fontsize=10.5, fontweight="bold", pad=6)
    style_axes(axB2, grid_axis="x")

    # ---- Panel C: Stacked C1 (Charge Simpson's Paradox) + C2 (Amine Chemotypes) ----
    gsC = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 2], height_ratios=[1.05, 1.05], hspace=0.45)
    axC1 = fig.add_subplot(gsC[0, 0])
    axC2 = fig.add_subplot(gsC[1, 0])

    # C1: Left (Global Confounded Δ vs q74=0) vs Right (Causal Matched MMP Δ)
    g0 = chg[(chg["dataset"] == "PAMPA_3444") & (chg["stratum"] == "Global_Unmatched")].set_index("q74")
    y_q0 = float(g0.loc[0, "median_y"])
    y_q1 = float(g0.loc[1, "median_y"])
    y_q2 = float(g0.loc[2, "median_y"])
    m_01 = mmp[(mmp["transform"] == "Charge Edit: q74 0 -> +1") & (mmp["regime"].str.contains("Tight Matched"))].iloc[0]
    m_12 = mmp[(mmp["transform"] == "Charge Edit: q74 +1 -> +2") & (mmp["regime"].str.contains("Adding HBD"))].iloc[0]

    bars_c1 = [
        ("Global\nq=+1 vs 0", y_q1 - y_q0, "#94A3B8", "Confounded\n(−7 Å² TPSA)"),
        ("Global\nq=+2 vs 0", y_q2 - y_q0, "#F59E0B", "Paradox!\n(−27 Å² TPSA)"),
        ("MMP 0→+1\n(n=401)", float(m_01["median_dy"]), CRIMSON, "Causal:\n3.2× slower"),
        ("MMP +1→+2\n(+HBD, n=24)", float(m_12["median_dy"]), "#991B1B", "Causal:\n4.3× slower"),
    ]
    xc1 = np.arange(len(bars_c1))
    axC1.axhline(0.0, color="#334155", lw=1.1, zorder=2)
    axC1.axvline(1.5, color="#94A3B8", ls="--", lw=1.1, zorder=1)
    for i, (lbl, val, col, note) in enumerate(bars_c1):
        axC1.bar(i, val, width=0.56, color=col, edgecolor="#FFFFFF", lw=0.8, zorder=3)
        if val >= 0:
            axC1.text(i, val + 0.03, f"{val:+.2f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=col)
            axC1.text(i, -0.06, note, ha="center", va="top", fontsize=7.1, color=SLATE)
        else:
            axC1.text(i, val - 0.035, f"{val:+.2f}", ha="center", va="top", fontsize=8.6, fontweight="bold", color=col)
            axC1.text(i, 0.04, note, ha="center", va="bottom", fontsize=7.1, fontweight="bold" if i >= 2 else "normal", color=col if i >= 2 else SLATE)

    axC1.text(0.5, 0.56, "Global (Confounded)", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#64748B")
    axC1.text(2.5, 0.56, "Matched MMPs (True)", ha="center", va="top", fontsize=8.0, fontweight="bold", color=CRIMSON)
    axC1.set_xticks(xc1)
    axC1.set_xticklabels([b[0] for b in bars_c1], fontsize=8.0, fontweight="bold")
    axC1.set_ylim(-0.85, 0.62)
    axC1.set_ylabel("Δ Log Peff", fontsize=9.2, fontweight="bold")
    axC1.set_title("C1. Charge Simpson's Paradox: Global vs. Causal MMP", fontsize=10.5, fontweight="bold", pad=6)
    style_axes(axC1, grid_axis="y")

    # C2: Amine Chemotype Hierarchy (PAMPA 3,444)
    am_p = am[am["dataset"] == "PAMPA_3444"].copy()
    keep_am = [
        ("Morpholine", "Morpholine (33% q+)", TEAL),
        ("Benzylamine", "Benzylamine", BLUE),
        ("Pyridine / Basic Azine (sp2 N)", "Pyridine (sp² N)", "#3B82F6"),
        ("Piperazine", "Piperazine (49% +2)", PURPLE),
        ("Acyclic Aliphatic Amine", "Acyclic Alkylamine", AMBER),
        ("Piperidine / Pyrrolidine", "Piperidine / Pyrr.", TERRACOTTA),
        ("Aniline / Heteroaryl-NH2", "Aniline / Het-NH₂", CRIMSON),
    ]
    am_rows = []
    for raw_g, nice_g, col in keep_am:
        r = am_p[am_p["amine_chemotype"] == raw_g].iloc[0]
        am_rows.append((nice_g, float(r["median_y"]), float(r["pct_permeable_ge_m6"]), col))
    y_am = np.arange(len(am_rows))
    axC2.barh(y_am, [r[2] for r in am_rows], color=[r[3] for r in am_rows], height=0.66, alpha=0.90, zorder=3)
    for i, (nice_g, med, pct, col) in enumerate(am_rows):
        axC2.text(pct + 1.5, i, f"{pct:.0f}% ({med:.2f})", ha="left", va="center", fontsize=7.8, fontweight="bold", color=col)

    axC2.text(
        98, 5.7, "Cellular 757:\nβ-F / α-CF₃ Amine\n= 94% perm!",
        ha="right", va="bottom", fontsize=7.6, fontweight="bold", color=TEAL,
        bbox=dict(boxstyle="round,pad=0.22", fc=TEAL_LIGHT, ec=TEAL, lw=0.9), zorder=6,
    )
    axC2.set_yticks(y_am)
    axC2.set_yticklabels([r[0] for r in am_rows], fontsize=8.2, fontweight="bold")
    axC2.invert_yaxis()
    axC2.set_xlim(0, 102)
    axC2.set_xlabel("% Permeable in PAMPA (Log Peff ≥ −6.0)", fontsize=9.2, fontweight="bold")
    axC2.set_title("C2. Amine Chemotype Permeability Hierarchy", fontsize=10.5, fontweight="bold", pad=6)
    style_axes(axC2, grid_axis="x")

    out_path = OUT_DIR / "figM_S2_hydration_hbd_charge_paradox.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure M_S3: MMP Forest Plot, Monomer Ladder & P-gp Efflux SAR Landscape
# ---------------------------------------------------------------------------
def build_figM_S3():
    mmp = pd.read_csv(REV_DIR / "mmp_atlas.csv")
    ma = pd.read_csv(REV_DIR / "monomer_atlas.csv")
    pgp_sar = pd.read_csv(REV_DIR / "pgp_efflux_sar.csv")
    ca = pd.read_csv(ROOT / "scratch/cross_assay/cross_assay_predictions.csv")

    fig = plt.figure(figsize=(19.6, 7.8), dpi=300)
    outer = gridspec.GridSpec(1, 3, width_ratios=[1.22, 1.12, 1.08], wspace=0.34, left=0.145, right=0.985, top=0.805, bottom=0.090)

    fig.text(
        0.50, 0.972,
        "Actionable Structure–Permeability & Efflux Landscapes: MMP Atlas, Monomer Ladder & P-gp SAR",
        ha="center", va="top", fontsize=17.0, fontweight="bold", color=SLATE_DARK,
    )
    fig.text(
        0.50, 0.924,
        "Panel A: Matched Molecular Pair Forest Plot (Context Inversions)   |   Panel B: CycPeptMPDB Monomer Impact (N = 7,913)   |   Panel C: P-gp Efflux Drivers (N = 138)",
        ha="center", va="top", fontsize=10.6, color=SLATE,
    )

    # ---- Panel A: MMP Transformation Forest Plot ----
    axA = fig.add_subplot(outer[0, 0])
    specs = [
        ("PAMPA_3444", "OH -> OMe", "All", "OH → OMe (PAMPA)"),
        ("PAMPA_3444", "NH2 -> H", "All", "NH₂ → H (PAMPA)"),
        ("CycPeptMPDB_PAMPA", "Lipophilic Sidechain Growth", "Low cLogP (<3.5)", "Sidechain Growth, cLogP<3.5 (Cyc)"),
        ("PAMPA_3444", "OH -> H", "All", "OH → H (PAMPA)"),
        ("CycPeptMPDB_PAMPA", "NH -> N-Me", "High HBD (>=4)", "NH → N-Me, HBD≥4 (Cyc)"),
        ("PAMPA_3444", "H -> Cl", "Low/Mod cLogP (<4.0)", "H → Cl, cLogP<4.0 (PAMPA)"),
        ("PAMPA_3444", "NH -> N-Me", "Exposed HBD (q2/B >= med)", "NH → N-Me, Exposed HBD"),
        ("PAMPA_3444", "NH -> N-Me", "Shielded HBD (q2/B < med)", "NH → N-Me, Shielded HBD"),
        ("PAMPA_3444", "Ring Expansion (+1 atom)", "All", "Ring Expansion +1 atom"),
        ("CycPeptMPDB_PAMPA", "L -> D Stereoisomer Flip", "All", "L → D Flip signed (Cyc)"),
        ("PAMPA_3444", "Lipophilic Alkyl Growth", "High cLogP (>=4.5)", "Alkyl Growth, cLogP≥4.5"),
        ("PAMPA_3444", "Ph -> Pyridine/Pyrimidine", "Low/Mod cLogP (<4.0)", "Ph → Pyr, cLogP<4.0"),
        ("PAMPA_3444", "H -> Cl", "High cLogP (>=4.5)", "H → Cl, cLogP≥4.5 (Trap!)"),
        ("PAMPA_3444", "Charge Edit: q74 0 -> +1", "Tight Matched TPSA (|dTPSA|<=5, |dHA|<=3)", "Charge 0 → +1 (Matched TPSA)"),
        ("PAMPA_3444", "Charge Edit: q74 +1 -> +2", "Adding HBD Amine (dTPSA>=0, dHBD>=1)", "Charge +1 → +2 (+HBD Amine)"),
    ]
    rows_a = []
    for ds_name, tr, reg, lbl in specs:
        sub = mmp[(mmp["dataset"] == ds_name) & (mmp["transform"] == tr) & (mmp["regime"] == reg)]
        r = sub.iloc[0]
        rows_a.append((
            lbl, float(r["median_dy"]), float(r["q25_dy"]), float(r["q75_dy"]),
            float(r["pct_improved_ge_0p3"]), int(r["n_pairs"]),
        ))

    ya = np.arange(len(rows_a))
    axA.axvline(0.0, color="#334155", lw=1.2, ls="--", zorder=1)
    axA.axvspan(0.0, 2.25, color="#F0FDFA", alpha=0.40, zorder=0)
    axA.axvspan(-1.85, 0.0, color="#FEF2F2", alpha=0.35, zorder=0)

    for i, (lbl, med, q25, q75, pct_imp, n_p) in enumerate(rows_a):
        col = TEAL if med > 0.08 else (CRIMSON if med < -0.08 else SLATE)
        axA.plot([q25, q75], [i, i], color=col, lw=2.6, alpha=0.55, zorder=2)
        axA.scatter([med], [i], s=60, marker="D", color=col, edgecolor="#FFFFFF", lw=0.8, zorder=3)
        axA.text(1.50, i, f"{med:+.2f}  ({pct_imp:.0f}%↑, n={n_p:,})", ha="left", va="center", fontsize=7.6, fontweight="bold", color=col)

    axA.set_yticks(ya)
    axA.set_yticklabels([r[0] for r in rows_a], fontsize=8.1, fontweight="bold")
    axA.invert_yaxis()
    axA.set_xlim(-1.75, 2.70)
    axA.set_xlabel("Median Δ Log Peff with IQR (q25–q75)", fontsize=9.8, fontweight="bold")
    axA.set_title("A. Systematic MMP Forest Plot\n(Median Shift, IQR & % Improved ≥ +0.3)", fontsize=11.0, fontweight="bold", pad=8)
    style_axes(axA, grid_axis="x")

    # ---- Panel B: CycPeptMPDB Monomer Impact Ladder ----
    axB = fig.add_subplot(outer[0, 1])
    mq = ma[(ma["qualified_n20"] == True) & (~ma["Symbol"].str.startswith("Mono")) & (ma["Symbol"] != "D")].copy()
    top10 = mq.sort_values("delta_vs_corpus_median", ascending=False).head(10)
    bot10 = mq.sort_values("delta_vs_corpus_median", ascending=True).head(10).sort_values("delta_vs_corpus_median", ascending=False)
    comb = pd.concat([top10, bot10], ignore_index=True)

    yb = np.arange(len(comb))
    axB.axvline(0.0, color="#334155", lw=1.2, zorder=2)
    axB.axhline(9.5, color="#94A3B8", ls=":", lw=1.1, zorder=1)

    for i, r in comb.iterrows():
        val = float(r["delta_vs_corpus_median"])
        note = str(r.get("chemistry_note", ""))
        if val >= 0:
            col = TEAL
        elif "trap" in note.lower():
            col = AMBER
        else:
            col = CRIMSON
        axB.barh(i, val, color=col, height=0.68, alpha=0.90, zorder=3)
        if val >= 0:
            axB.text(val + 0.05, i, f"{val:+.2f} ({int(r['n_peptides_disj_uncens'])})", ha="left", va="center", fontsize=7.5, fontweight="bold", color=col)
        else:
            axB.text(val - 0.05, i, f"{val:+.2f} ({int(r['n_peptides_disj_uncens'])})", ha="right", va="center", fontsize=7.5, fontweight="bold", color=col)

    axB.set_yticks(yb)
    axB.set_yticklabels([f"{s}" for s in comb["Symbol"]], fontsize=8.3, fontweight="bold")
    axB.invert_yaxis()
    axB.set_xlim(-3.20, 1.85)
    axB.set_xlabel("Δ Median PAMPA vs. Corpus (−5.66)", fontsize=9.8, fontweight="bold")
    axB.set_title("B. CycPeptMPDB Monomer Impact Ladder\n(Top 10 Boosters vs. Dual-Tail Killers, n ≥ 20)", fontsize=11.0, fontweight="bold", pad=8)
    style_axes(axB, grid_axis="x")

    leg_b = [
        patches.Patch(facecolor=TEAL, label="Booster (N-Me / Masked)"),
        patches.Patch(facecolor=CRIMSON, label="Polar Desolvation Killer"),
        patches.Patch(facecolor=AMBER, label="Lipophilic Trap Killer"),
    ]
    axB.legend(handles=leg_b, loc="lower right", fontsize=7.4, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    axB.text(-3.12, 0.35, "Note: Asp (D) excluded\n(99.9% lactam-cyclized)", ha="left", va="top", fontsize=7.2, style="italic", color=SLATE)

    # ---- Panel C: Stacked C1 (P-gp ROC-AUC) + C2 (N+O vs TPSA Efflux Landscape) ----
    gsC = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 2], height_ratios=[1.05, 1.05], hspace=0.45)
    axC1 = fig.add_subplot(gsC[0, 0])
    axC2 = fig.add_subplot(gsC[1, 0])

    # C1: Top 8 univariate ROC-AUC features (exclude measured Caco-2 y)
    pg_sub = pgp_sar[~pgp_sar["descriptor"].str.contains("Measured")].head(8).copy()
    nice_pg = {
        "IMM1-GB Barrier (v5_qm_np_bar_kT4)": "IMM1-GB Barrier (3D)",
        "N+O count": "N+O Atom Count",
        "HBA": "H-Bond Acceptors",
        "Fsp3": "Fraction sp³ (Fsp³)",
        "TPSA": "2D TPSA",
        "3D Polar SASA (sasa_pol_sr_mem)": "3D Polar SASA",
        "cLogP": "cLogP (inverted)",
        "3D Worst Donor (hbd_q2B_max_min)": "3D Worst HBD (q²/B)",
    }
    yc1 = np.arange(len(pg_sub))
    for i, (_, r) in enumerate(pg_sub.iterrows()):
        auc = float(r["roc_auc_er_gt2_best_dir"])
        lbl = nice_pg.get(r["descriptor"], r["descriptor"])
        is_3d = ("3D" in lbl or "IMM1" in lbl)
        col = TEAL if is_3d else BLUE
        axC1.barh(i, auc, color=col, height=0.65, alpha=0.90, zorder=3)
        axC1.text(auc + 0.008, i, f"{auc:.3f}", ha="left", va="center", fontsize=8.0, fontweight="bold", color=col)

    axC1.axvline(0.5, color="#94A3B8", ls="--", lw=1.0, zorder=1)
    axC1.set_yticks(yc1)
    axC1.set_yticklabels([nice_pg.get(d, d) for d in pg_sub["descriptor"]], fontsize=8.1, fontweight="bold")
    axC1.invert_yaxis()
    axC1.set_xlim(0.45, 0.85)
    axC1.set_xlabel("Univariate ROC-AUC for P-gp Efflux (ER > 2)", fontsize=9.2, fontweight="bold")
    axC1.set_title("C1. P-gp Efflux Predictors (N = 138; 3D Teal vs. 2D Blue)", fontsize=10.3, fontweight="bold", pad=6)
    style_axes(axC1, grid_axis="x")

    # C2: TPSA vs N+O Count Risk Landscape (N=138 with measured ER)
    er_df = ca.dropna(subset=["er_median"]).copy()
    mols_er = [Chem.MolFromSmiles(s) for s in er_df["smiles"]]
    er_df["tpsa_2d"] = [rdMolDescriptors.CalcTPSA(m) for m in mols_er]
    er_df["no_cnt"] = [sum(1 for a in m.GetAtoms() if a.GetAtomicNum() in (7, 8)) for m in mols_er]
    rng = np.random.default_rng(42)
    no_jit = er_df["no_cnt"].values + rng.uniform(-0.22, 0.22, size=len(er_df))

    pass_m = er_df["er_median"] <= 2.0
    eff_m = er_df["er_median"] > 2.0
    axC2.axhspan(7.5, 16.5, color="#FEF2F2", alpha=0.45, zorder=0)
    axC2.axvspan(90, 210, color="#FEF2F2", alpha=0.30, zorder=0)
    axC2.axhline(7.5, color=CRIMSON, ls="--", lw=1.1, zorder=1)
    axC2.axvline(90.0, color=CRIMSON, ls=":", lw=1.1, zorder=1)

    axC2.scatter(er_df.loc[pass_m, "tpsa_2d"], no_jit[pass_m], s=32, marker="o", facecolor=TEAL, edgecolor="#FFFFFF", lw=0.6, alpha=0.88, label=f"Passive ER ≤ 2 (n={pass_m.sum()})", zorder=3)
    axC2.scatter(er_df.loc[eff_m, "tpsa_2d"], no_jit[eff_m], s=38, marker="^", facecolor=CRIMSON, edgecolor="#FFFFFF", lw=0.6, alpha=0.90, label=f"Effluxed ER > 2 (n={eff_m.sum()})", zorder=4)

    axC2.text(
        198, 4.2, "N+O < 8:\n6.5% efflux\nN+O ≥ 8:\n55.1% (8.5×!)",
        ha="right", va="bottom", fontsize=7.6, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec=CRIMSON, lw=0.9), zorder=6,
    )
    axC2.set_xlim(35, 205)
    axC2.set_ylim(3.5, 16.0)
    axC2.set_xlabel("2D TPSA (Å²)", fontsize=9.2, fontweight="bold")
    axC2.set_ylabel("N + O Atom Count", fontsize=9.2, fontweight="bold")
    axC2.set_title("C2. P-gp Efflux Risk Landscape (N+O ≥ 8 & TPSA > 90)", fontsize=10.3, fontweight="bold", pad=6)
    style_axes(axC2, grid_axis="both")
    axC2.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    out_path = OUT_DIR / "figM_S3_mmp_monomer_efflux.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure M_S4: Zero-Leakage Independent CycPeptMPDB Benchmark (3 Panels)
# ---------------------------------------------------------------------------
def build_figM_S4():
    at = pd.read_csv(CYC_DIR / "cycpeptmpdb_assay_table.csv")
    ws = pd.read_csv(CYC_DIR / "cycpeptmpdb_within_source_summary.csv")
    st = pd.read_csv(CYC_DIR / "cycpeptmpdb_source_table.csv")
    lt = pd.read_csv(CYC_DIR / "cycpeptmpdb_length_mw_table.csv")

    fig = plt.figure(figsize=(20.2, 7.4), dpi=300)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.18, 1.18, 1.05], wspace=0.31, left=0.042, right=0.985, top=0.775, bottom=0.135)

    fig.text(
        0.50, 0.972,
        "Zero-Leakage Independent CycPeptMPDB Validation: Physics-Only vs. Pure ML vs. Physics-ML Hybrids",
        ha="center", va="top", fontsize=17.0, fontweight="bold", color=SLATE_DARK,
    )
    fig.text(
        0.50, 0.922,
        "N = 2,176 Train-Disjoint Cyclic Peptides (0 InChIKey-14 Overlap, 83.7% Strict Novel T < 0.50, Zero Retraining — PAMPA Models Only)",
        ha="center", va="top", fontsize=10.8, color=SLATE,
    )

    # ---- Panel A: Multi-Assay & Experimental EPSA Grouped Bars ----
    axA = fig.add_subplot(gs[0, 0])
    models_a = [
        ("2D TPSA", "2D TPSA", "2D TPSA", "#94A3B8"),
        ("OBC2 (300K)", "OBC2 (300K) desolvation (-dG)", "OBC2 (300K)", "#64748B"),
        ("IMM1-GB + HCT(1.00/1.00)", "IMM1-GB+HCT(1.00/1.00) barrier", "IMM1+HCT(1.00) [Phys]", TEAL),
        ("Pure3D_GeoGNN_v2_SWA", "Pure3D_GeoGNN (-pred)", "Pure3D GeoGNN [ML]", PURPLE),
        ("PhysRes_3D_GeoGNN_v2_SWA", "PhysRes_3D_GeoGNN (-pred)", "PhysRes GeoGNN [Hyb]", BLUE),
        ("3D_Combo_Cal_RMSE", "3D_Combo_Cal (-pred)", "3D_Combo_Cal [Hyb]", CRIMSON),
    ]

    cohorts_a = [
        ("EPSA\n(n=56)", "assay", "EPSA_Disjoint", True),
        ("RRCK\n(n=175)", "assay", "RRCK_Disjoint_Uncensored", False),
        ("RRCK\nT<0.50 (116)", "assay", "RRCK_Novel_T050_Uncensored", False),
        ("MDCK\nT<0.50 (49)", "assay", "MDCK_Novel_T050", False),
        ("PAMPA\n16 Labs", "within", "PAMPA", False),
        ("Caco-2\n8 Labs", "within", "Caco2", False),
    ]

    xa = np.arange(len(cohorts_a))
    n_m = len(models_a)
    bw = 0.132

    all_vals = []
    for mi, (m_std, m_epsa, lbl, col) in enumerate(models_a):
        vals = []
        for _, kind, key, is_epsa in cohorts_a:
            m_name = m_epsa if is_epsa else m_std
            if kind == "assay":
                v = float(at[(at["cohort"] == key) & (at["model"] == m_name)]["rho"].iloc[0])
            else:
                v = float(ws[(ws["assay"] == key) & (ws["model"] == m_name)]["mean_rho"].iloc[0])
            vals.append(v)
        all_vals.append(vals)

    mat_a = np.array(all_vals)
    best_per_cohort = np.argmax(mat_a, axis=0)

    for mi, (m_std, m_epsa, lbl, col) in enumerate(models_a):
        vals = mat_a[mi]
        offset = (mi - (n_m - 1) / 2.0) * bw
        bars = axA.bar(xa + offset, vals, bw * 0.92, color=col, edgecolor="#FFFFFF", lw=0.5, label=lbl, zorder=3)
        # Annotate the true winning (tallest) bar in each cohort cleanly (unbiased)
        for ci, (rect, v) in enumerate(zip(bars, vals)):
            if best_per_cohort[ci] == mi:
                txt_col = SLATE_DARK if col == "#94A3B8" else col
                axA.text(
                    rect.get_x() + rect.get_width() / 2, v + 0.015, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=txt_col,
                )

    axA.annotate(
        "#1 on EPSA: ρ = +0.799!\n(+0.555 over 2D TPSA)",
        xy=(0 - 0.5 * bw, 0.815), xytext=(-0.38, 0.925),
        ha="left", va="center", fontsize=7.5, fontweight="bold", color=TEAL,
        bbox=dict(boxstyle="round,pad=0.20", fc=TEAL_LIGHT, ec=TEAL, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
        zorder=6,
    )
    axA.set_xticks(xa)
    axA.set_xticklabels([c[0] for c in cohorts_a], fontsize=8.4, fontweight="bold")
    axA.set_ylim(0.0, 1.04)
    axA.set_ylabel("Zero-Shot Spearman ρ (Higher = Better)", fontsize=9.8, fontweight="bold")
    axA.set_title("A. Multi-Assay, Novel T<0.50 & EPSA Validation\n(Within-Lab Mean ρ for PAMPA 16 Labs & Caco-2 8 Labs)", fontsize=10.6, fontweight="bold", pad=16)
    style_axes(axA, grid_axis="y")
    axA.legend(loc="upper right", ncol=2, fontsize=6.9, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", columnspacing=0.7, handlelength=1.4)

    # ---- Panel B: Per-Source Literature & Pharma Series Heatmap ----
    axB = fig.add_subplot(gs[0, 1])
    src_meta = st.drop_duplicates("source_assay").set_index("source_assay")

    def src_lbl(key: str, nice: str, assay_tag: str, show_mw: bool = False) -> str:
        n_val = int(src_meta.loc[key, "n"])
        if show_mw:
            mw_val = float(src_meta.loc[key, "mw_median"])
            return f"{nice}\n({assay_tag}, n={n_val}, {mw_val:,.0f} Da)"
        return f"{nice}\n({assay_tag}, n={n_val})"

    src_specs = [
        ("2023_Ohta_Unique_Caco2", src_lbl("2023_Ohta_Unique_Caco2", "2023 Ohta LUNA18", "Caco-2")),
        ("2022_Bhardwaj_PAMPA", src_lbl("2022_Bhardwaj_PAMPA", "2022 Bhardwaj", "PAMPA")),
        ("2020_Townsend_PAMPA", src_lbl("2020_Townsend_PAMPA", "2020 Townsend", "PAMPA")),
        ("2021_Kelly_PAMPA", src_lbl("2021_Kelly_PAMPA", "2021 Kelly", "PAMPA")),
        ("2013_CHUGAI_PAMPA", src_lbl("2013_CHUGAI_PAMPA", "2013 CHUGAI", "PAMPA", show_mw=True)),
        ("2016_Furukawa_PAMPA", src_lbl("2016_Furukawa_PAMPA", "2016 Furukawa", "PAMPA")),
        ("2024_Faris_PAMPA", src_lbl("2024_Faris_PAMPA", "2024 Faris Isomers", "PAMPA")),
    ]
    col_specs = [
        ("2D TPSA", "2D\nTPSA"),
        ("OBC2 (300K)", "OBC2\n300K"),
        ("IMM1-GB PMF (0.85/0.85)", "IMM1\n(0.85)"),
        ("IMM1-GB + HCT(1.00/1.00)", "IMM1+\nHCT1.0"),
        ("HCT_asym1_kT40", "HCT\nasym1"),
        ("Pure3D_SVR", "Pure3D\nSVR"),
        ("Pure3D_GeoGNN_v2_SWA", "Pure3D\nGNN"),
        ("PhysRes_3D_GeoGNN_v2_SWA", "PhysRes\nGNN"),
        ("3D_Combo_Rank", "3D\nCombo"),
    ]

    mat = np.full((len(src_specs), len(col_specs)), np.nan)
    for ri, (src_key, _) in enumerate(src_specs):
        for ci, (m_key, _) in enumerate(col_specs):
            sub = st[(st["source_assay"] == src_key) & (st["model"] == m_key)]
            if len(sub) > 0 and pd.notna(sub["rho"].iloc[0]):
                mat[ri, ci] = float(sub["rho"].iloc[0])

    cmap_b = LinearSegmentedColormap.from_list(
        "bench_div", ["#B91C1C", "#FCA5A5", "#FFFBEB", "#99F6E4", "#0F766E"]
    )
    cmap_b.set_bad(color="#E2E8F0")
    im = axB.imshow(mat, cmap=cmap_b, vmin=-0.35, vmax=0.55, aspect="auto")

    for ri in range(len(src_specs)):
        row_max = np.nanmax(mat[ri])
        for ci in range(len(col_specs)):
            v = mat[ri, ci]
            if np.isnan(v):
                axB.text(ci, ri, "Tied\n(NaN)", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#64748B")
            else:
                txt_col = "#FFFFFF" if (v >= 0.42 or v <= -0.20) else "#0F172A"
                weight = "bold" if (abs(v - row_max) < 0.005 or v <= -0.20) else "normal"
                axB.text(ci, ri, f"{v:+.2f}", ha="center", va="center", fontsize=7.6, fontweight=weight, color=txt_col)
                if abs(v - row_max) < 0.005:
                    axB.add_patch(patches.Rectangle((ci - 0.48, ri - 0.48), 0.96, 0.96, fill=False, edgecolor="#064E3B", lw=1.6, zorder=4))

    # Vertical family dividers: 2D | Physics (4 cols) | Pure ML (2 cols) | Hybrids (2 cols)
    for xv in [0.5, 4.5, 6.5]:
        axB.axvline(xv, color="#334155", lw=1.3, zorder=5)

    axB.set_xticks(range(len(col_specs)))
    axB.set_xticklabels([c[1] for c in col_specs], fontsize=7.6, fontweight="bold")
    axB.set_yticks(range(len(src_specs)))
    axB.set_yticklabels([s[1] for s in src_specs], fontsize=7.9, fontweight="bold")
    axB.set_title("B. Independent Literature & Pharma Series (Spearman ρ)\n(Dark Box = Row Winner; 2D TPSA Ties on Isomer Set 2024 Faris)", fontsize=10.6, fontweight="bold", pad=22)

    # Family header strip cleanly between heatmap top edge and title
    axB.text(0.0, -0.58, "2D", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=SLATE)
    axB.text(2.5, -0.58, "Zero-Fit 3D Physics", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=TEAL)
    axB.text(5.5, -0.58, "Pure ML", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PURPLE)
    axB.text(7.5, -0.58, "Hybrids", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=BLUE)

    # ---- Panel C: Monomer-Length / MW Extrapolation Curve ----
    axC = fig.add_subplot(gs[0, 2])
    len_bins = [
        ("PAMPA_Len_6", "6-mer\n(732 Da)"),
        ("PAMPA_Len_7", "7-mer\n(811 Da)"),
        ("PAMPA_Len_8_9", "8–9-mer\n(980 Da)"),
        ("PAMPA_Len_10_11", "10–11-mer\n(1,044 Da)"),
        ("PAMPA_Len_ge12", "≥12-mer\n(1,404 Da)"),
    ]
    xc = np.arange(len(len_bins))

    # Shaded extrapolation inversion zone
    axC.axvspan(3.55, 4.35, color="#FEF2F2", alpha=0.65, zorder=0)
    axC.axvline(3.55, color=CRIMSON, ls="--", lw=1.1, zorder=1)
    axC.axhline(0.0, color="#334155", lw=1.2, ls="-", zorder=1)

    curve_cfg = [
        ("HCT_asym1_kT40", "HCT_asym1 (Physics)", "#059669", "s", "--", 2.1),
        ("IMM1-GB + HCT(1.00/1.00)", "IMM1+HCT(1.00) (Physics)", TEAL, "o", "-", 2.3),
        ("3D_Combo_Rank", "3D_Combo_Rank (Hybrid)", CRIMSON, "D", "-", 2.4),
        ("PhysRes_3D_GeoGNN_v2_SWA", "PhysRes 3D-GeoGNN (Hybrid)", BLUE, "^", "-", 2.1),
        ("Pure3D_GeoGNN_v2_SWA", "Pure3D GeoGNN (ML-Only)", PURPLE, "v", "-", 2.5),
        ("OBC2 (300K)", "OBC2 (300K)", "#64748B", "x", ":", 1.5),
    ]
    for m_key, lbl, col, mk, ls, lw in curve_cfg:
        ys = [float(lt[(lt["bin"] == bk) & (lt["model"] == m_key)]["rho"].iloc[0]) for bk, _ in len_bins]
        axC.plot(xc, ys, marker=mk, color=col, ls=ls, lw=lw, ms=6.2, markeredgecolor="#FFFFFF" if mk != "x" else col, markeredgewidth=0.7, label=lbl, zorder=4)

    # Dramatic inversion vs rescue annotations
    axC.annotate(
        "Pure ML Sign Inversion!\nPure3D GeoGNN: −0.300",
        xy=(4.0, -0.300), xytext=(2.05, -0.155),
        fontsize=7.8, fontweight="bold", color=PURPLE,
        bbox=dict(boxstyle="round,pad=0.22", fc=PURPLE_LIGHT, ec=PURPLE, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.3),
        zorder=6,
    )
    axC.annotate(
        "Physics & Hybrid Rescue:\nHCT_asym1 +0.404\n3D_Combo +0.299",
        xy=(4.0, 0.404), xytext=(1.10, 0.455),
        fontsize=7.7, fontweight="bold", color=TEAL,
        bbox=dict(boxstyle="round,pad=0.22", fc=TEAL_LIGHT, ec=TEAL, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
        zorder=6,
    )

    axC.set_xticks(xc)
    axC.set_xticklabels([b[1] for b in len_bins], fontsize=8.3, fontweight="bold")
    axC.set_xlim(-0.25, 4.35)
    axC.set_ylim(-0.42, 0.62)
    axC.set_xlabel("Cyclic Peptide Monomer Length (Median MW)", fontsize=9.8, fontweight="bold")
    axC.set_ylabel("PAMPA Spearman ρ", fontsize=9.8, fontweight="bold")
    axC.set_title("C. Ring-Size / MW Extrapolation (6-mer → ≥12-mer)\n(Training Median MW = 491 Da; Physics Rescues ML Inversion)", fontsize=10.6, fontweight="bold", pad=16)
    style_axes(axC, grid_axis="y")
    axC.legend(loc="lower left", fontsize=7.2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.96)

    out_path = OUT_DIR / "figM_S4_cycpeptmpdb_independent_bench.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None, help="Subset: s1 s2 s3 s4")
    args = parser.parse_args()
    targets = set(x.lower() for x in args.only) if args.only else {"s1", "s2", "s3", "s4"}

    generated = []
    if "s1" in targets:
        generated.append(build_figM_S1())
    if "s2" in targets:
        generated.append(build_figM_S2())
    if "s3" in targets:
        generated.append(build_figM_S3())
    if "s4" in targets:
        generated.append(build_figM_S4())

    print("Generated:")
    for p in generated:
        print(" ", p)


if __name__ == "__main__":
    main()
