#!/usr/bin/env python3
"""
Generate 3 publication-ready, 300-DPI RDKit molecular structure case-study figures
for the standalone Medicinal Chemistry Drug Discovery Playbook:
  1. docs/media/medchem_playbook/figM3_rdkit_four_archetypes.png
  2. docs/media/medchem_playbook/figM4_rdkit_matched_pairs_cliffs.png
  3. docs/media/medchem_playbook/figM5_rdkit_series_calibration_walkthrough.png
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdDepictor, rdFMCS
from rdkit.Chem.Draw import rdMolDraw2D
from scipy.stats import spearmanr

# ---------------------------------------------------------------------------
# Paths & global styling
# ---------------------------------------------------------------------------
ROOT_OM = Path("/Users/leelasdodda/Codes/openmm-with-docking")
ROOT_MC = ROOT_OM / "scratch/medchem_review/ref_tables"
OUT_DIR = ROOT_OM / "docs/media/medchem_playbook"
OUT_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 1.0,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "savefig.dpi": 300,
})

# Soft pastel highlight colors (RGB 0..1)
COL_HBD = (252 / 255, 165 / 255, 165 / 255)      # #FCA5A5 Soft Coral Red (HBD NH/OH)
COL_HBA = (191 / 255, 219 / 255, 254 / 255)      # #BFDBFE Soft Sky Blue (Polar HBA / Basic N)
COL_TRAP = (253 / 255, 230 / 255, 138 / 255)     # #FDE68A Soft Amber (Greasy Trap / Lipophilic)
COL_GOOD = (167 / 255, 243 / 255, 208 / 255)     # #A7F3D0 Soft Mint Green (Shielded / Permeable)
COL_RING = (226 / 255, 232 / 255, 240 / 255)     # #E2E8F0 Soft Slate (Macrocycle Ring)
COL_ENDO_HBD = (253 / 255, 186 / 255, 116 / 255) # #FDBA74 Soft Coral-Peach (Endocyclic HBD)
COL_EXO_HBD = (252 / 255, 165 / 255, 165 / 255)  # #FCA5A5 Soft Crimson-Rose (Exocyclic HBD)
COL_EXO_CRIM = (244 / 255, 114 / 255, 128 / 255) # #F47280 Deeper Crimson (Exocyclic HBD contrast)
COL_MINT = (167 / 255, 243 / 255, 208 / 255)     # #A7F3D0 Soft Mint (N-Me / Ester Cap)
COL_PURP = (221 / 255, 214 / 255, 254 / 255)     # #DDD6FE Soft Lavender (Sulfonamide / Basic)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_verified_data():
    clean = pd.read_csv(ROOT_MC / "clean.csv")
    sdefs = pd.read_csv(ROOT_MC / "series_defs.csv")
    ph74 = pd.read_csv(ROOT_MC / "ph74.csv")
    pmf = pd.read_csv(ROOT_OM / "scratch/hc/track_phys3d/phys3d_pmf_v5_3444.csv")
    v3 = pd.read_csv(ROOT_OM / "scratch/hc/track_phys3d/phys3d_v3_3444.csv")
    oof_physres = np.load(ROOT_OM / "scratch/hc/track_gnn3d/oof_physres_3d_gnn_v2.npy")
    sb = pd.read_csv(ROOT_OM / "scratch/series_bench/seriesB_75_full_metrics.csv")
    tax = json.loads((ROOT_OM / "scratch/series_bench/taxonomy_and_prospective.json").read_text())

    assert len(clean) == len(oof_physres), "OOF array length mismatch"
    df = clean.copy()
    df["oof_physres"] = oof_physres
    df = df.merge(
        sdefs[["InchiKey", "A_ring_skeleton", "B_ring_walk_with_substituent_sites"]],
        on="InchiKey",
        how="left",
    )
    df = df.merge(ph74, on="InchiKey", how="left")
    df = df.merge(pmf, on="InchiKey", how="left")
    df = df.merge(v3, on="InchiKey", how="left")
    return df, sb, tax


# ---------------------------------------------------------------------------
# RDKit rendering helpers
# ---------------------------------------------------------------------------
def get_motif_highlights(
    mol: Chem.Mol,
    mode: str = "polar",
    custom_smarts: list[tuple[str, tuple[float, float, float]]] | None = None,
    chiral_color: tuple[float, float, float] | None = None,
):
    """Return atom_colors and bond_colors dicts for MolDraw2DCairo."""
    atom_colors: dict[int, tuple[float, float, float]] = {}
    bond_colors: dict[int, tuple[float, float, float]] = {}

    if mode in ("polar", "polar_stereo"):
        # Highlight polar acceptors first (sky blue), then HBD overrides (coral red)
        hba_pat = Chem.MolFromSmarts("[#7,#8;!H1;!H2;!H3]")
        if hba_pat:
            for match in mol.GetSubstructMatches(hba_pat):
                for idx in match:
                    atom_colors[idx] = COL_HBA
        # Include carbonyl O and ring N/O explicitly
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() in (7, 8):
                if atom.GetTotalNumHs() > 0:
                    atom_colors[atom.GetIdx()] = COL_HBD
                elif atom.GetIdx() not in atom_colors:
                    atom_colors[atom.GetIdx()] = COL_HBA

    elif mode == "trap":
        # Highlight basic/polar N in sky blue, long alkyl chain (>=6 acyclic CH2/CH3) in amber
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() in (7, 8):
                atom_colors[atom.GetIdx()] = COL_HBA
        alkyl_pat = Chem.MolFromSmarts("[CH3][CH2][CH2][CH2][CH2][CH2]")
        if alkyl_pat:
            # Find full contiguous acyclic aliphatic chain attached
            for match in mol.GetSubstructMatches(alkyl_pat):
                visited = set(match)
                frontier = list(match)
                while frontier:
                    curr = frontier.pop()
                    for nbr in mol.GetAtomWithIdx(curr).GetNeighbors():
                        nidx = nbr.GetIdx()
                        if nidx not in visited and nbr.GetAtomicNum() == 6 and not nbr.IsInRing():
                            visited.add(nidx)
                            frontier.append(nidx)
                for idx in visited:
                    atom_colors[idx] = COL_TRAP

    elif mode == "none":
        pass

    if chiral_color is not None:
        for idx, _cip in Chem.FindMolChiralCenters(mol, includeUnassigned=False):
            atom_colors[idx] = chiral_color

    if custom_smarts:
        for sma, col in custom_smarts:
            pat = Chem.MolFromSmarts(sma)
            if pat:
                for match in mol.GetSubstructMatches(pat):
                    for idx in match:
                        atom_colors[idx] = col

    # Highlight bonds whose both endpoints share the same highlight color
    for bond in mol.GetBonds():
        a1 = bond.GetBeginAtomIdx()
        a2 = bond.GetEndAtomIdx()
        if a1 in atom_colors and a2 in atom_colors and atom_colors[a1] == atom_colors[a2]:
            bond_colors[bond.GetIdx()] = atom_colors[a1]

    return atom_colors, bond_colors


def build_mcs_template(smiles_list: list[str], any_bonds: bool = False) -> Chem.Mol | None:
    """Compute a shared 2D MCS core template for aligning analog series."""
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    bond_cmp = rdFMCS.BondCompare.CompareAny if any_bonds else rdFMCS.BondCompare.CompareOrderExact
    res = rdFMCS.FindMCS(
        mols,
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
        bondCompare=bond_cmp,
        timeout=5,
    )
    if not res or res.numAtoms < 6:
        return None
    core = Chem.MolFromSmarts(res.smartsString)
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(core)
    return core


def render_mol_pil(
    smiles: str,
    width: int = 1200,
    height: int = 760,
    mode: str = "polar",
    custom_smarts: list[tuple[str, tuple[float, float, float]]] | None = None,
    chiral_color: tuple[float, float, float] | None = None,
    add_stereo: bool = False,
    highlight_radius: float = 0.36,
    bond_width: float = 2.6,
    template_mol: Chem.Mol | None = None,
) -> Image.Image:
    """Render crisp antialiased 2D RDKit molecule with CoordGen and pastel highlights."""
    mol = Chem.MolFromSmiles(smiles)
    rdDepictor.SetPreferCoordGen(True)
    if template_mol is not None:
        try:
            rdDepictor.GenerateDepictionMatching2DStructure(mol, template_mol)
        except Exception:
            rdDepictor.Compute2DCoords(mol)
    else:
        rdDepictor.Compute2DCoords(mol)

    atom_colors, bond_colors = get_motif_highlights(
        mol, mode=mode, custom_smarts=custom_smarts, chiral_color=chiral_color,
    )
    mol_draw = rdMolDraw2D.PrepareMolForDrawing(mol, kekulize=True)

    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = True
    opts.setBackgroundColour((1.0, 1.0, 1.0, 1.0))
    opts.bondLineWidth = bond_width
    opts.highlightRadius = highlight_radius
    opts.fillHighlights = True
    opts.continuousHighlight = True
    opts.padding = 0.05
    opts.addStereoAnnotation = add_stereo
    opts.minFontSize = 18
    opts.maxFontSize = 34
    opts.annotationFontScale = 0.72

    h_atoms = list(atom_colors.keys())
    h_bonds = list(bond_colors.keys())
    drawer.DrawMolecule(
        mol_draw,
        highlightAtoms=h_atoms,
        highlightAtomColors=atom_colors,
        highlightBonds=h_bonds,
        highlightBondColors=bond_colors,
    )
    drawer.FinishDrawing()
    png_bytes = drawer.GetDrawingText()
    return Image.open(io.BytesIO(png_bytes)).convert("RGBA")


def draw_rounded_card(
    ax,
    border_color: str,
    header_bg: str,
    lw: float = 2.0,
    header_frac: float = 0.14,
    radius: float = 0.025,
):
    """Draw a clean rounded-corner card with top header tint on an axes in [0,1]x[0,1]."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Outer card background
    card = patches.FancyBboxPatch(
        (0.01, 0.01),
        0.98,
        0.98,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor="#FFFFFF",
        edgecolor=border_color,
        linewidth=lw,
        zorder=1,
    )
    ax.add_patch(card)

    # Header bar clipped inside top area
    hdr = patches.FancyBboxPatch(
        (0.014, 1.0 - header_frac - 0.012),
        0.972,
        header_frac,
        boxstyle=f"round,pad=0.0,rounding_size={radius * 0.75}",
        facecolor=header_bg,
        edgecolor="none",
        zorder=2,
    )
    ax.add_patch(hdr)
    # Separator line under header
    y_sep = 1.0 - header_frac - 0.012
    ax.plot([0.014, 0.986], [y_sep, y_sep], color=border_color, lw=1.0, alpha=0.5, zorder=3)


def place_pil_in_axes(fig, parent_ax, pil_img: Image.Image, box: tuple[float, float, float, float], zorder: int = 4):
    """Place PIL image cleanly inside parent_ax relative coordinates (x0, y0, w, h)."""
    ppos = parent_ax.get_position()
    x0, y0, w, h = box
    sub_ax = fig.add_axes([
        ppos.x0 + x0 * ppos.width,
        ppos.y0 + y0 * ppos.height,
        w * ppos.width,
        h * ppos.height,
    ], zorder=zorder)
    sub_ax.imshow(pil_img)
    sub_ax.axis("off")
    return sub_ax


# ---------------------------------------------------------------------------
# Figure M3: Four Benchmark Macrocycle Archetypes (2x2)
# ---------------------------------------------------------------------------
def build_figM3(df: pd.DataFrame):
    by_id = df.set_index("ID")

    panels = [
        {
            "id": "MC-0141",
            "title": "Chameleonic bRo5 Winner — MC-0141",
            "border": "#0D9488",
            "hdr_bg": "#CCFBF1",
            "hdr_fg": "#0F766E",
            "badge_bg": "#ECFDF5",
            "badge_fg": "#065F46",
            "badge_ec": "#10B981",
            "mode": "polar",
            "add_stereo": False,
            "badge": "FAILS 2D Lipinski, PASSES 3D IMM1-GB — Folds via IMHBs!",
            "metrics_fn": lambda r: (
                f"y = {r['y']:.2f}   |   TPSA = {r['tpsa']:.1f} Å²   |   HA = {int(r['HA'])}   |   Ring = {int(r['ring'])}",
                f"PMF Barrier = {r['v5_qm_np_bar_kT4']:.1f} kcal/mol   |   Trap = {r['v5_qm_np_trap_kT4']:.1f}   |   cLogP = {r['clogp']:.2f}",
            ),
        },
        {
            "id": "MC-3008",
            "title": "Compact High-Perm Sweet Spot — MC-3008",
            "border": "#16A34A",
            "hdr_bg": "#DCFCE7",
            "hdr_fg": "#15803D",
            "badge_bg": "#F0FDF4",
            "badge_fg": "#166534",
            "badge_ec": "#22C55E",
            "mode": "polar",
            "add_stereo": False,
            "badge": "Flat PMF Pass — Ideal cLogP & Shielded Polar Core (0 HBD)",
            "metrics_fn": lambda r: (
                f"y = {r['y']:.2f}   |   TPSA = {r['tpsa']:.1f} Å²   |   cLogP = {r['clogp']:.2f}   |   HA = {int(r['HA'])} (Ring {int(r['ring'])})",
                f"PMF Barrier = {r['v5_qm_np_bar_kT4']:.1f} kcal/mol   |   Trap = {r['v5_qm_np_trap_kT4']:.1f}   |   G(0) = +{r['v5_qm_np_core_kT4']:.2f} kcal/mol",
            ),
        },
        {
            "id": "MC-2692",
            "title": "Unshielded Polar Brick — MC-2692",
            "border": "#DC2626",
            "hdr_bg": "#FEE2E2",
            "hdr_fg": "#B91C1C",
            "badge_bg": "#FEF2F2",
            "badge_fg": "#991B1B",
            "badge_ec": "#EF4444",
            "mode": "polar",
            "add_stereo": False,
            "badge": "Polar Core Exclusion — 635× Slower Than MC-0141; Add IMHB / N-Me",
            "metrics_fn": lambda r: (
                f"y = {r['y']:.2f}   |   TPSA = {r['tpsa']:.1f} Å²   |   HBD = {int(r['hbd'])}   |   cLogP = {r['clogp']:.2f}",
                f"PMF Barrier = {r['v5_qm_np_bar_kT4']:.1f} kcal/mol   |   Trap = {r['v5_qm_np_trap_kT4']:.1f}   |   G(0) = +{r['v5_qm_np_core_kT4']:.1f} kcal/mol",
            ),
        },
        {
            "id": "MC-4998",
            "title": "Lipophilic Membrane Trap — MC-4998",
            "border": "#D97706",
            "hdr_bg": "#FEF3C7",
            "hdr_fg": "#B45309",
            "badge_bg": "#FFFBEB",
            "badge_fg": "#92400E",
            "badge_ec": "#F59E0B",
            "mode": "trap",
            "add_stereo": False,
            "badge": "322× Slower Than MC-0141 — Trapped in Lipid Core; Do NOT Cut Polarity!",
            "metrics_fn": lambda r: (
                f"y = {r['y']:.2f}   |   TPSA = {r['tpsa']:.1f} Å²   |   cLogP = {r['clogp']:.2f}   |   q74 = +{int(r['q74'])}",
                f"PMF Core G(0) = {r['v5_qm_np_core_kT4']:.1f} kcal/mol   |   Trap = {r['v5_qm_np_trap_kT4']:.1f} kcal/mol   |   Barrier = {r['v5_qm_np_bar_kT4']:.1f} kcal/mol",
            ),
        },
    ]

    fig = plt.figure(figsize=(16.0, 11.8), dpi=300)
    fig.text(
        0.50, 0.968,
        "Four Macrocycle Permeability Archetypes: 2D Rules vs. 3D IMM1-GB Physics",
        ha="center", va="top", fontsize=20, fontweight="bold", color="#0F172A",
    )
    fig.text(
        0.50, 0.935,
        "Verified RDKit 2D Structures with Motif Highlighting & Exact Benchmark Metrics (PAMPA Log Peff)",
        ha="center", va="top", fontsize=12, color="#475569",
    )

    # Color key strip below subtitle
    legend_handles = [
        patches.Patch(facecolor="#FCA5A5", edgecolor="#EF4444", lw=0.8, label="H-Bond Donors (NH / OH)"),
        patches.Patch(facecolor="#BFDBFE", edgecolor="#3B82F6", lw=0.8, label="Polar HBA / Basic Amines"),
        patches.Patch(facecolor="#FDE68A", edgecolor="#D97706", lw=0.8, label="Greasy Lipophilic Trap Chain"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.50, 0.910),
        ncol=3, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        fontsize=10.5, handlelength=1.6, columnspacing=2.2,
    )

    # Explicit card axes coordinates [left, bottom, width, height]
    coords = [
        [0.025, 0.465, 0.465, 0.395],
        [0.510, 0.465, 0.465, 0.395],
        [0.025, 0.035, 0.465, 0.395],
        [0.510, 0.035, 0.465, 0.395],
    ]

    for p, box in zip(panels, coords):
        r = by_id.loc[p["id"]]
        ax = fig.add_axes(box)
        draw_rounded_card(ax, border_color=p["border"], header_bg=p["hdr_bg"], lw=2.2, header_frac=0.135)

        ax.text(
            0.50, 0.922, p["title"],
            ha="center", va="center", fontsize=13.5, fontweight="bold", color=p["hdr_fg"], zorder=5,
        )

        pil_img = render_mol_pil(
            r["smiles"], width=1280, height=640, mode=p["mode"], add_stereo=p["add_stereo"],
            highlight_radius=0.35, bond_width=2.6,
        )
        place_pil_in_axes(fig, ax, pil_img, (0.04, 0.255, 0.92, 0.57), zorder=4)

        m1, m2 = p["metrics_fn"](r)
        ax.text(0.50, 0.215, m1, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0F172A", zorder=5)
        ax.text(0.50, 0.155, m2, ha="center", va="center", fontsize=10.2, color="#334155", zorder=5)

        # Bottom diagnosis badge
        badge = patches.FancyBboxPatch(
            (0.035, 0.032), 0.93, 0.088,
            boxstyle="round,pad=0.0,rounding_size=0.018",
            facecolor=p["badge_bg"], edgecolor=p["badge_ec"], linewidth=1.3, zorder=4,
        )
        ax.add_patch(badge)
        ax.text(
            0.50, 0.076, p["badge"],
            ha="center", va="center", fontsize=10.2, fontweight="bold", color=p["badge_fg"], zorder=5,
        )

    out_path = OUT_DIR / "figM3_rdkit_four_archetypes.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure M4: Matched Molecular Pair (MMP) Cliffs (3 rows x 2 cols + center)
# ---------------------------------------------------------------------------
def build_figM4(df: pd.DataFrame):
    by_id = df.set_index("ID")

    pairs = [
        {
            "row_title": "Row 1 — Stereoisomer Cliff (Identical 2D Formula & TPSA = 148.7 Å²)",
            "left_id": "MC-3451",
            "right_id": "MC-3443",
            "delta_big": "32× Drop",
            "delta_sub": "Δy = −1.51 log units",
            "delta_body": (
                "2D TPSA: Tie (0.0)\n"
                "Standard 3D-GNN: Inverted (−0.01)\n"
                "Our HCT_asym1: +1.78 kcal/mol\n"
                "PhysRes 3D-GNN: Correct!"
            ),
            "left_sub": lambda r: f"y = {r['y']:.2f}  |  TPSA = {r['tpsa']:.1f} Å²  |  PMF = {r['v5_qm_np_bar_kT4']:.2f}  |  PhysRes = {r['oof_physres']:.2f}",
            "right_sub": lambda r: f"y = {r['y']:.2f}  |  TPSA = {r['tpsa']:.1f} Å²  |  PMF = {r['v5_qm_np_bar_kT4']:.2f}  |  PhysRes = {r['oof_physres']:.2f}",
            "left_mode": "polar",
            "right_mode": "polar",
            "left_custom": None,
            "right_custom": None,
            "left_chiral": COL_GOOD,
            "right_chiral": COL_TRAP,
            "any_bonds": False,
            "add_stereo": True,
        },
        {
            "row_title": "Row 2 — Basic Amine / Dication Cliff (Scaffold Series, n = 20)",
            "left_id": "MC-2237",
            "right_id": "MC-3384",
            "delta_big": "125× Drop",
            "delta_sub": "Δy = −2.10 log units",
            "delta_body": (
                "Monocation (q74 = +1)\n"
                "vs. Dication (q74 = +2)\n"
                "Series Rank (n = 20):\n"
                "IMM1-GB PMF: ρ = +0.685\n"
                "Standard 3D-GNN: ρ = −0.649"
            ),
            "left_sub": lambda r: f"y = {r['y']:.2f}  |  q74 = +{int(r['q74'])}  |  TPSA = {r['tpsa']:.1f}  |  cLogP = {r['clogp']:.2f}  |  PMF = {r['v5_qm_np_bar_kT4']:.2f}",
            "right_sub": lambda r: f"y = {r['y']:.2f}  |  q74 = +{int(r['q74'])}  |  TPSA = {r['tpsa']:.1f}  |  cLogP = {r['clogp']:.2f}  |  PMF = {r['v5_qm_np_bar_kT4']:.2f}",
            "left_mode": "none",
            "right_mode": "none",
            "left_custom": [("Fc1cc(F)cc(C)c1", COL_GOOD)],
            "right_custom": [("OCCN1CCNCC1", COL_HBD)],
            "left_chiral": None,
            "right_chiral": None,
            "any_bonds": True,
            "add_stereo": False,
        },
        {
            "row_title": "Row 3 — Right-Side-of-Bell-Curve Lipophilic Trap Cliff (Scaffold Series, n = 73)",
            "left_id": "MC-2970",
            "right_id": "MC-3387",
            "delta_big": "385× Drop",
            "delta_sub": "Δy = −2.59 log units",
            "delta_body": (
                "LOWER TPSA (−12.9 Å²),\n"
                "yet 385× WORSE flux!\n"
                "Above cLogP 5.0, greasy\n"
                "halo-aryl bulk traps in core.\n"
                "Swap to polar heterocycle!"
            ),
            "left_sub": lambda r: f"y = {r['y']:.2f}  |  cLogP = {r['clogp']:.2f}  |  TPSA = {r['tpsa']:.1f}  |  Trap = {r['v5_qm_np_trap_kT4']:.2f}",
            "right_sub": lambda r: f"y = {r['y']:.2f}  |  cLogP = {r['clogp']:.2f}  |  TPSA = {r['tpsa']:.1f}  |  Trap = {r['v5_qm_np_trap_kT4']:.2f}",
            "left_mode": "none",
            "right_mode": "none",
            "left_custom": [("Cc1ccncc1", COL_HBA)],
            "right_custom": [("CCc1ccc(Cl)cc1", COL_TRAP)],
            "left_chiral": None,
            "right_chiral": None,
            "any_bonds": False,
            "add_stereo": False,
        },
    ]

    fig = plt.figure(figsize=(16.0, 14.2), dpi=300)
    fig.text(
        0.50, 0.974,
        "Matched Molecular Pair (MMP) Activity Cliffs: Where 2D Intuition Fails",
        ha="center", va="top", fontsize=20, fontweight="bold", color="#0F172A",
    )
    fig.text(
        0.50, 0.946,
        "Permeable Analog (Left, Green) vs. Cliff Partner (Right, Red) — Verified Dataset Values & Physics Diagnostics",
        ha="center", va="top", fontsize=11.8, color="#475569",
    )

    row_tops = [0.915, 0.615, 0.315]
    card_h = 0.248

    for idx, p in enumerate(pairs):
        y_top = row_tops[idx]
        y_bot = y_top - 0.032 - card_h

        # Row section banner
        fig.text(
            0.50, y_top - 0.008, p["row_title"],
            ha="center", va="top", fontsize=12.5, fontweight="bold", color="#1E293B",
        )

        rl = by_id.loc[p["left_id"]]
        rr = by_id.loc[p["right_id"]]
        core_tmpl = build_mcs_template([rl["smiles"], rr["smiles"]], any_bonds=p["any_bonds"])

        # Left (Permeable) card
        ax_l = fig.add_axes([0.025, y_bot, 0.385, card_h])
        draw_rounded_card(ax_l, border_color="#16A34A", header_bg="#DCFCE7", lw=2.2, header_frac=0.16)
        ax_l.text(
            0.50, 0.908, f"PERMEABLE  (+)  —  {p['left_id']}",
            ha="center", va="center", fontsize=12.2, fontweight="bold", color="#15803D", zorder=5,
        )
        img_l = render_mol_pil(
            rl["smiles"], width=1160, height=540, mode=p["left_mode"],
            custom_smarts=p["left_custom"], chiral_color=p["left_chiral"],
            add_stereo=p["add_stereo"], highlight_radius=0.36, bond_width=2.6,
            template_mol=core_tmpl,
        )
        place_pil_in_axes(fig, ax_l, img_l, (0.03, 0.16, 0.94, 0.65), zorder=4)
        ax_l.text(
            0.50, 0.085, p["left_sub"](rl),
            ha="center", va="center", fontsize=9.6, fontweight="bold", color="#0F172A", zorder=5,
        )

        # Center Delta card
        ax_c = fig.add_axes([0.420, y_bot + 0.015, 0.160, card_h - 0.030])
        ax_c.set_xlim(0, 1)
        ax_c.set_ylim(0, 1)
        ax_c.axis("off")

        badge_c = patches.FancyBboxPatch(
            (0.02, 0.02), 0.96, 0.96,
            boxstyle="round,pad=0.0,rounding_size=0.04",
            facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=1.4, zorder=1,
        )
        ax_c.add_patch(badge_c)

        pill = patches.FancyBboxPatch(
            (0.08, 0.72), 0.84, 0.21,
            boxstyle="round,pad=0.0,rounding_size=0.04",
            facecolor="#FEF2F2", edgecolor="#DC2626", linewidth=1.6, zorder=2,
        )
        ax_c.add_patch(pill)
        ax_c.text(0.50, 0.845, p["delta_big"], ha="center", va="center", fontsize=14.0, fontweight="bold", color="#B91C1C", zorder=3)
        ax_c.text(0.50, 0.758, p["delta_sub"], ha="center", va="center", fontsize=8.8, fontweight="bold", color="#991B1B", zorder=3)

        # Arrow pointing Left -> Right
        ax_c.annotate(
            "", xy=(0.86, 0.63), xytext=(0.14, 0.63),
            arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color="#DC2626", lw=2.2),
            zorder=3,
        )
        ax_c.text(
            0.50, 0.32, p["delta_body"],
            ha="center", va="center", fontsize=8.8, color="#1E293B", linespacing=1.35, zorder=3,
        )

        # Right (Impermeable) card
        ax_r = fig.add_axes([0.590, y_bot, 0.385, card_h])
        draw_rounded_card(ax_r, border_color="#DC2626", header_bg="#FEE2E2", lw=2.2, header_frac=0.16)
        ax_r.text(
            0.50, 0.908, f"IMPERMEABLE  (−)  —  {p['right_id']}",
            ha="center", va="center", fontsize=12.2, fontweight="bold", color="#B91C1C", zorder=5,
        )
        img_r = render_mol_pil(
            rr["smiles"], width=1160, height=540, mode=p["right_mode"],
            custom_smarts=p["right_custom"], chiral_color=p["right_chiral"],
            add_stereo=p["add_stereo"], highlight_radius=0.36, bond_width=2.6,
            template_mol=core_tmpl,
        )
        place_pil_in_axes(fig, ax_r, img_r, (0.03, 0.16, 0.94, 0.65), zorder=4)
        ax_r.text(
            0.50, 0.085, p["right_sub"](rr),
            ha="center", va="center", fontsize=9.6, fontweight="bold", color="#0F172A", zorder=5,
        )

    out_path = OUT_DIR / "figM4_rdkit_matched_pairs_cliffs.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure M5: Lead-Optimization Series Calibration Walkthrough (MC-2182)
# ---------------------------------------------------------------------------
def build_figM5(df: pd.DataFrame, sb: pd.DataFrame, tax: dict):
    group_key = "C|C|C|C|C(sm)|C|C|N(s)|C(s)|c(m)|c(m)|O|C|C|N(m)"
    sub = df[df["B_ring_walk_with_substituent_sites"] == group_key].sort_values("y").reset_index(drop=True)
    assert len(sub) == 15, f"Expected 15 analogs in MC-2182 series, got {len(sub)}"

    # Exact LOSO EB shrinkage weight at m=3 anchors from taxonomy_and_prospective.json
    w3 = float(tax["prospective_calibration"]["loso_eb_parameters"]["Ours: PhysRes_3D_GeoGNN_v2"]["weights_by_m"]["3"])

    # Pick 3 measured anchors spanning low -> mid permeability in this series
    anchor_ids = ["MC-1702", "MC-2899", "MC-3133"]
    is_anchor = sub["ID"].isin(anchor_ids).values

    y = sub["y"].values
    p_raw = sub["oof_physres"].values
    delta_anc = float(np.mean(p_raw[is_anchor] - y[is_anchor]))
    eb_shift = w3 * delta_anc
    p_eb = p_raw - eb_shift

    sub = sub.assign(p_eb=p_eb, is_anchor=is_anchor)

    rho_val = float(spearmanr(p_raw, y).correlation)
    rmse_raw = float(np.sqrt(np.mean((p_raw - y) ** 2)))
    bias_raw = float(np.mean(p_raw - y))
    crmse_raw = float(np.sqrt(np.mean(((p_raw - bias_raw) - y) ** 2)))
    rmse_eb_all = float(np.sqrt(np.mean((p_eb - y) ** 2)))
    rmse_eb_held = float(np.sqrt(np.mean((p_eb[~is_anchor] - y[~is_anchor]) ** 2)))

    fig = plt.figure(figsize=(16.5, 11.2), dpi=300)
    fig.text(
        0.50, 0.968,
        "Lead-Optimization Walkthrough: Series Calibration on MC-2182 (n = 15 Analogs)",
        ha="center", va="top", fontsize=19.5, fontweight="bold", color="#0F172A",
    )
    fig.text(
        0.50, 0.935,
        f"PhysRes_3D_GeoGNN_v2 Ranks Side Chains at ρ = +{rho_val:.3f} (cRMSE = {crmse_raw:.3f}) Yet Has +{bias_raw:.3f} Offset — Measuring 3 Anchors Fixes Bias!",
        ha="center", va="top", fontsize=11.8, color="#475569",
    )

    # Left Column: 4 stacked RDKit analog cards (Low -> High permeability)
    by_id = sub.set_index("ID")
    display_analogs = [
        {
            "id": "MC-1702",
            "tier": "1. LOW PERM  (Anchor)",
            "edit": "2-Aminothiazole amide (+NH₂ HBD)",
            "border": "#DC2626",
            "hdr_bg": "#FEE2E2",
            "hdr_fg": "#B91C1C",
            "smarts": [("Nc1nc(C=O)cs1", COL_HBD)],
        },
        {
            "id": "MC-2408",
            "tier": "2. LOW-MID  (Held-Out)",
            "edit": "Methyl-pyrazole amide (Pyrazole NH)",
            "border": "#EA580C",
            "hdr_bg": "#FFEDD5",
            "hdr_fg": "#C2410C",
            "smarts": [("Cc1cc(C=O)[nH]n1", COL_HBD)],
        },
        {
            "id": "MC-2872",
            "tier": "3. MID-HIGH  (Held-Out)",
            "edit": "Cyclobutyl amide (0 exposed HBD)",
            "border": "#2563EB",
            "hdr_bg": "#DBEAFE",
            "hdr_fg": "#1D4ED8",
            "smarts": [("O=C(N)C1CCC1", COL_HBA)],
        },
        {
            "id": "MC-2182",
            "tier": "4. HIGH PERM LEAD  (Held-Out)",
            "edit": "Methylthiazole + 3-Pyridyl ether",
            "border": "#16A34A",
            "hdr_bg": "#DCFCE7",
            "hdr_fg": "#15803D",
            "smarts": [("Cc1ncsc1C=O", COL_GOOD), ("COc1cccnc1", COL_GOOD)],
        },
    ]

    # Align all 4 displayed analogs onto their 26-atom spiro-macrocycle MCS core
    core_m5 = build_mcs_template([by_id.loc[d["id"], "smiles"] for d in display_analogs], any_bonds=False)

    left_y_tops = [0.895, 0.678, 0.461, 0.244]
    card_h_l = 0.200
    for idx, item in enumerate(display_analogs):
        r = by_id.loc[item["id"]]
        y0 = left_y_tops[idx] - card_h_l
        ax_m = fig.add_axes([0.025, y0, 0.465, card_h_l])
        draw_rounded_card(ax_m, border_color=item["border"], header_bg=item["hdr_bg"], lw=1.9, header_frac=0.19, radius=0.022)

        ax_m.text(
            0.035, 0.895, f"{item['tier']}  —  {item['id']}",
            ha="left", va="center", fontsize=10.8, fontweight="bold", color=item["hdr_fg"], zorder=5,
        )
        ax_m.text(
            0.965, 0.895, item["edit"],
            ha="right", va="center", fontsize=9.5, fontweight="bold", color="#334155", zorder=5,
        )

        # Render molecule on left 56% of card, text metrics on right 42%
        pil_m = render_mol_pil(
            r["smiles"], width=920, height=450, mode="none",
            custom_smarts=item["smarts"], add_stereo=False,
            highlight_radius=0.38, bond_width=2.6, template_mol=core_m5,
        )
        place_pil_in_axes(fig, ax_m, pil_m, (0.02, 0.04, 0.56, 0.72), zorder=4)

        # Right metrics column inside card
        x_txt = 0.605
        ax_m.text(x_txt, 0.66, f"Measured y:   {r['y']:.2f}", ha="left", va="center", fontsize=10.2, fontweight="bold", color="#0F172A", zorder=5)
        ax_m.text(x_txt, 0.50, f"Raw PhysRes:  {r['oof_physres']:.2f}", ha="left", va="center", fontsize=9.8, color="#DC2626", zorder=5)
        ax_m.text(x_txt, 0.34, f"EB (m=3):     {r['p_eb']:.2f}", ha="left", va="center", fontsize=10.2, fontweight="bold", color="#0F766E", zorder=5)
        ax_m.text(x_txt, 0.16, f"TPSA {r['tpsa']:.1f} Å²  |  cLogP {r['clogp']:.2f}", ha="left", va="center", fontsize=8.8, color="#475569", zorder=5)

    # Right Half: Parity Scatter Plot (Before m=0 vs After m=3 EB Calibration)
    ax_p = fig.add_axes([0.545, 0.185, 0.430, 0.705])
    ax_p.grid(color="#E2E8F0", lw=0.8, zorder=0)

    lo, hi = -7.65, -5.45
    xs_diag = np.linspace(lo, hi, 100)
    ax_p.fill_between(xs_diag, xs_diag - 0.30, xs_diag + 0.30, color="#E2E8F0", alpha=0.45, label="±0.30 Assay Noise Floor", zorder=1)
    ax_p.plot(xs_diag, xs_diag, color="#334155", lw=1.6, ls="--", label="1:1 Parity Diagonal (y = ŷ)", zorder=2)

    # Vertical shift arrows from Raw -> EB
    for i in range(len(sub)):
        ax_p.annotate(
            "",
            xy=(y[i], p_eb[i]),
            xytext=(y[i], p_raw[i]),
            arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.28", color="#94A3B8", lw=0.9, alpha=0.75),
            zorder=2,
        )

    # Before calibration (m=0)
    ax_p.scatter(
        y, p_raw, s=68, marker="s", facecolor="#FCA5A5", edgecolor="#DC2626", linewidths=1.3,
        label=f"Before Calibration (m=0): RMSE = {rmse_raw:.2f} (Bias +{bias_raw:.2f})", zorder=4,
    )

    # After calibration (m=3 EB shift) - held-out vs anchors
    ax_p.scatter(
        y[~is_anchor], p_eb[~is_anchor], s=84, marker="o", facecolor="#14B8A6", edgecolor="#0F766E", linewidths=1.3,
        label=f"After 3 Anchors (m=3 EB): RMSE = {rmse_eb_all:.2f} (Held-Out {rmse_eb_held:.2f})", zorder=5,
    )
    ax_p.scatter(
        y[is_anchor], p_eb[is_anchor], s=140, marker="*", facecolor="#F59E0B", edgecolor="#92400E", linewidths=1.2,
        label=f"3 Measured Anchors (MC-1702, MC-2899, MC-3133)", zorder=6,
    )

    # Non-overlapping callouts on key points
    point_labels = {
        "MC-1702": ((-7.40, -6.55), (-7.56, -6.22), "#B91C1C", "MC-1702 (Raw)"),
        "MC-2182": ((-6.23, -6.26), (-6.38, -6.66), "#0F766E", "MC-2182 (EB: −6.26 vs −6.23!)"),
        "MC-2872": ((-6.62, -6.43), (-6.38, -6.96), "#1D4ED8", "MC-2872 (EB)"),
        "MC-2408": ((-7.22, -6.94), (-7.55, -7.28), "#C2410C", "MC-2408 (EB)"),
    }
    for cid, ((px, py), (tx, ty), col, lbl) in point_labels.items():
        ax_p.annotate(
            lbl, xy=(px, py), xytext=(tx, ty),
            fontsize=8.8, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.2", fc="#FFFFFF", ec=col, alpha=0.92, lw=0.9),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.0),
            zorder=7,
        )

    ax_p.set_xlim(lo, hi)
    ax_p.set_ylim(lo, hi)
    ax_p.set_aspect("equal", adjustable="box")
    ax_p.set_xlabel("Measured PAMPA Permeability (Log Peff)", fontsize=11.5, fontweight="bold", color="#0F172A", labelpad=8)
    ax_p.set_ylabel("Predicted Log Peff (PhysRes_3D_GeoGNN_v2)", fontsize=11.5, fontweight="bold", color="#0F172A", labelpad=8)
    ax_p.set_title(
        "Parity Plot Across All 15 Series Analogs:\nEmpirical-Bayes Shift Eliminates Scaffold Offset",
        fontsize=12.5, fontweight="bold", color="#0F172A", pad=10,
    )
    ax_p.legend(
        loc="upper left", fontsize=8.8, frameon=True, facecolor="#FFFFFF",
        edgecolor="#CBD5E1", framealpha=0.96,
    )

    # Bottom takeaway box under parity plot
    ax_note = fig.add_axes([0.525, 0.044, 0.455, 0.080])
    ax_note.set_xlim(0, 1)
    ax_note.set_ylim(0, 1)
    ax_note.axis("off")
    box_n = patches.FancyBboxPatch(
        (0.01, 0.04), 0.98, 0.92,
        boxstyle="round,pad=0.0,rounding_size=0.03",
        facecolor="#F0FDFA", edgecolor="#0D9488", linewidth=1.4,
    )
    ax_note.add_patch(box_n)
    ax_note.text(
        0.50, 0.50,
        f"Empirical-Bayes Formula:  ŷ_EB = ŷ_raw − w₃ · mean(ŷ_raw,anc − y_anc)   [w₃ = {w3:.3f}, shift = −{eb_shift:.2f}]\n"
        f"Preserves ρ = +{rho_val:.3f} analog ranking while cutting RMSE {rmse_raw:.2f} → {rmse_eb_all:.2f} (Held-Out {rmse_eb_held:.2f})!",
        ha="center", va="center", fontsize=8.7, fontweight="bold", color="#115E59", linespacing=1.45,
    )

    out_path = OUT_DIR / "figM5_rdkit_series_calibration_walkthrough.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path, {
        "rho": rho_val,
        "rmse_raw": rmse_raw,
        "bias_raw": bias_raw,
        "crmse_raw": crmse_raw,
        "w3": w3,
        "eb_shift": eb_shift,
        "rmse_eb_all": rmse_eb_all,
        "rmse_eb_held": rmse_eb_held,
        "analogs": sub[sub["ID"].isin(["MC-1702", "MC-2408", "MC-2872", "MC-2182"])][
            ["ID", "y", "oof_physres", "p_eb", "tpsa", "clogp"]
        ].to_dict(orient="records"),
    }


def render_mol_custom_atoms(
    mol: Chem.Mol,
    atom_colors: dict[int, tuple[float, float, float]],
    bond_colors: dict[int, tuple[float, float, float]] | None = None,
    width: int = 1100,
    height: int = 620,
    add_stereo: bool = False,
    highlight_radius: float = 0.36,
    bond_width: float = 2.6,
    template_mol: Chem.Mol | None = None,
) -> Image.Image:
    """Render RDKit molecule with explicit per-atom/per-bond highlight maps."""
    mol_c = Chem.Mol(mol)
    rdDepictor.SetPreferCoordGen(True)
    if template_mol is not None:
        try:
            rdDepictor.GenerateDepictionMatching2DStructure(mol_c, template_mol)
        except Exception:
            rdDepictor.Compute2DCoords(mol_c)
    else:
        rdDepictor.Compute2DCoords(mol_c)

    if bond_colors is None:
        bond_colors = {}
        for bond in mol_c.GetBonds():
            a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if a1 in atom_colors and a2 in atom_colors and atom_colors[a1] == atom_colors[a2]:
                bond_colors[bond.GetIdx()] = atom_colors[a1]

    mol_draw = rdMolDraw2D.PrepareMolForDrawing(mol_c, kekulize=True)
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = True
    opts.setBackgroundColour((1.0, 1.0, 1.0, 1.0))
    opts.bondLineWidth = bond_width
    opts.highlightRadius = highlight_radius
    opts.fillHighlights = True
    opts.continuousHighlight = True
    opts.padding = 0.05
    opts.addStereoAnnotation = add_stereo
    opts.minFontSize = 18
    opts.maxFontSize = 34
    opts.annotationFontScale = 0.72

    drawer.DrawMolecule(
        mol_draw,
        highlightAtoms=list(atom_colors.keys()),
        highlightAtomColors=atom_colors,
        highlightBonds=list(bond_colors.keys()),
        highlightBondColors=bond_colors,
    )
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA")


def get_macrocycle_ring_atoms(mol: Chem.Mol) -> set[int]:
    """Return atom indices belonging to the largest macrocycle ring (>=12 atoms)."""
    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    if not atom_rings:
        return set()
    # Combine rings of size >= 12, or fallback to largest ring
    macro_rings = [set(r) for r in atom_rings if len(r) >= 12]
    if macro_rings:
        return max(macro_rings, key=len)
    return set(max(atom_rings, key=len))


def compute_pair_mcs_and_diffs(
    smi_a: str,
    smi_b: str,
    col_a: tuple[float, float, float],
    col_b: tuple[float, float, float],
    any_bonds: bool = False,
    complete_rings: bool = True,
):
    """Compute MCS template and highlight maps for the changed region of a matched pair."""
    mol_a = Chem.MolFromSmiles(smi_a)
    mol_b = Chem.MolFromSmiles(smi_b)
    bond_cmp = rdFMCS.BondCompare.CompareAny if any_bonds else rdFMCS.BondCompare.CompareOrderExact
    res = rdFMCS.FindMCS(
        [mol_a, mol_b],
        ringMatchesRingOnly=True,
        completeRingsOnly=complete_rings,
        bondCompare=bond_cmp,
        timeout=5,
    )
    if (not res or res.numAtoms < min(mol_a.GetNumAtoms(), mol_b.GetNumAtoms()) * 0.45) and complete_rings:
        res = rdFMCS.FindMCS(
            [mol_a, mol_b],
            ringMatchesRingOnly=True,
            completeRingsOnly=False,
            bondCompare=bond_cmp,
            timeout=5,
        )
    core = None
    match_a: set[int] = set()
    match_b: set[int] = set()
    if res and res.numAtoms >= 6:
        core = Chem.MolFromSmarts(res.smartsString)
        rdDepictor.SetPreferCoordGen(True)
        rdDepictor.Compute2DCoords(core)
        ma = mol_a.GetSubstructMatch(core)
        mb = mol_b.GetSubstructMatch(core)
        if ma and mb:
            match_a = set(ma)
            match_b = set(mb)

    diff_a = {i for i in range(mol_a.GetNumAtoms()) if i not in match_a}
    diff_b = {i for i in range(mol_b.GetNumAtoms()) if i not in match_b}

    is_stereo_pair = (len(diff_a) == 0 and len(diff_b) == 0)
    ac_a: dict[int, tuple[float, float, float]] = {}
    ac_b: dict[int, tuple[float, float, float]] = {}

    if is_stereo_pair:
        # Highlight changed stereocenters (or all chiral centers if mapping differs)
        ch_a = dict(Chem.FindMolChiralCenters(mol_a, includeUnassigned=False))
        ch_b = dict(Chem.FindMolChiralCenters(mol_b, includeUnassigned=False))
        # Map atoms via canonical rank or MCS match order
        ma = mol_a.GetSubstructMatch(core) if core else tuple(range(mol_a.GetNumAtoms()))
        mb = mol_b.GetSubstructMatch(core) if core else tuple(range(mol_b.GetNumAtoms()))
        changed_found = False
        for ia, ib in zip(ma, mb):
            if ia in ch_a and ib in ch_b and ch_a[ia] != ch_b[ib]:
                ac_a[ia] = col_a
                ac_b[ib] = col_b
                changed_found = True
        if not changed_found:
            for ia in ch_a:
                ac_a[ia] = col_a
            for ib in ch_b:
                ac_b[ib] = col_b
    else:
        # Include immediate attachment atom when a side differs by only 1 atom (e.g. N-Me / O-Me)
        for ia in diff_a:
            ac_a[ia] = col_a
        for ib in diff_b:
            ac_b[ib] = col_b
        if 0 < len(diff_b) <= 3:
            for ib in list(diff_b):
                for nb in mol_b.GetAtomWithIdx(ib).GetNeighbors():
                    if nb.GetAtomicNum() in (7, 8, 16):
                        ac_b[nb.GetIdx()] = col_b
                        # Highlight corresponding heteroatom on mol_a
                        if core:
                            ma = mol_a.GetSubstructMatch(core)
                            mb = mol_b.GetSubstructMatch(core)
                            if nb.GetIdx() in mb:
                                pos = mb.index(nb.GetIdx())
                                ac_a[ma[pos]] = col_a
        if len(diff_a) > 0 and len(ac_b) == 0:
            # Highlight attachment atom(s) on mol_b where mol_a's extra substituent attached
            if core:
                ma = mol_a.GetSubstructMatch(core)
                mb = mol_b.GetSubstructMatch(core)
                for ia in list(diff_a):
                    for nb in mol_a.GetAtomWithIdx(ia).GetNeighbors():
                        if nb.GetIdx() in ma:
                            pos = ma.index(nb.GetIdx())
                            ac_b[mb[pos]] = col_b
                            for nb2 in mol_b.GetAtomWithIdx(mb[pos]).GetNeighbors():
                                if nb2.GetAtomicNum() == 6 and nb2.GetDegree() == 1:
                                    ac_b[nb2.GetIdx()] = col_b

    return mol_a, mol_b, core, ac_a, ac_b, is_stereo_pair


# ---------------------------------------------------------------------------
# Figure M_R1: 2x3 RDKit Chemotype & Macrocycle Ring Gallery
# ---------------------------------------------------------------------------
def build_figM_R1():
    review_dir = ROOT_OM / "scratch/medchem_review"
    master = json.loads((review_dir / "MASTER_CHEMISTRY_FINDINGS.json").read_text())
    exemplars = master["headline_findings"]["B_taxonomy_summary"]["chemotype_exemplars"]

    card_styles = [
        ("A. Compact Non-Peptidic", "#0F766E", "#CCFBF1", "#0F766E", "≤1 amide; low TPSA & fast flux"),
        ("B. Semi-Peptidic (Rzepiela Core)", "#2563EB", "#DBEAFE", "#1D4ED8", "2 amides; balanced oral bRo5 core"),
        ("C. Unmethylated Cyclic Peptide", "#DC2626", "#FEE2E2", "#B91C1C", "≥3 amides, 0 N-Me; high HBD wall"),
        ("D. N-Methylated Cyclic Peptide", "#7C3AED", "#EDE9FE", "#6D28D9", "≥3 amides, ≥1 N-Me; dominant CycPept class"),
        ("E. Depsipeptide / Macrolactone", "#D97706", "#FEF3C7", "#B45309", "Ester O replaces amide N–H cap"),
        ("F. Sulfonamide Macrocycle", "#475569", "#F1F5F9", "#334155", "Tetrahedral SO₂ kink; 0 HBD scaffold"),
    ]

    fig = plt.figure(figsize=(18.0, 11.4), dpi=300)
    fig.text(
        0.50, 0.968,
        "Macrocycle Chemical Space: Six Representative Chemotype Archetypes (N = 12,114)",
        ha="center", va="top", fontsize=20, fontweight="bold", color="#0F172A",
    )
    fig.text(
        0.50, 0.935,
        "Verified RDKit 2D Structures Highlighting Macrocycle Ring Topology, Endocyclic vs. Exocyclic H-Bond Donors, and N-Me / Ester Caps",
        ha="center", va="top", fontsize=11.5, color="#475569",
    )

    legend_handles = [
        patches.Patch(facecolor="#E2E8F0", edgecolor="#64748B", lw=0.9, label="Macrocycle Ring Skeleton"),
        patches.Patch(facecolor="#FDBA74", edgecolor="#EA580C", lw=0.9, label="Endocyclic HBD (Ring NH/OH)"),
        patches.Patch(facecolor="#F47280", edgecolor="#BE123C", lw=0.9, label="Exocyclic HBD (Exposed NH/OH)"),
        patches.Patch(facecolor="#A7F3D0", edgecolor="#059669", lw=0.9, label="N-Me / Ester Cap"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.50, 0.908),
        ncol=4, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        fontsize=10.5, handlelength=1.6, columnspacing=1.8,
    )

    xs = [0.020, 0.345, 0.670]
    ys = [0.455, 0.030]
    w, h = 0.310, 0.405

    nme_pat = Chem.MolFromSmarts("[#6](=O)[#7]([CH3])")
    ester_pat = Chem.MolFromSmarts("[#6](=O)[O;X2][#6]")

    for idx, (ex, (label, border, hbg, hfg, tagline)) in enumerate(zip(exemplars, card_styles)):
        row, col = divmod(idx, 3)
        ax = fig.add_axes([xs[col], ys[row], w, h])
        draw_rounded_card(ax, border_color=border, header_bg=hbg, lw=2.0, header_frac=0.145, radius=0.025)
        ax.text(
            0.035, 0.920, label,
            ha="left", va="center", fontsize=11.8, fontweight="bold", color=hfg, zorder=5,
        )
        ax.text(
            0.965, 0.920, ex["id"],
            ha="right", va="center", fontsize=10.5, fontweight="bold", color="#334155", zorder=5,
        )

        mol = Chem.MolFromSmiles(ex["smiles"])
        ring_atoms = get_macrocycle_ring_atoms(mol)
        ac: dict[int, tuple[float, float, float]] = {}
        bc: dict[int, tuple[float, float, float]] = {}

        # 1. Macrocycle ring in soft slate
        for a in ring_atoms:
            ac[a] = COL_RING
        for b in mol.GetBonds():
            if b.GetBeginAtomIdx() in ring_atoms and b.GetEndAtomIdx() in ring_atoms:
                bc[b.GetIdx()] = COL_RING

        # 2. N-Me amide caps and ester O caps in mint
        for pat in (nme_pat, ester_pat):
            if pat:
                for m in mol.GetSubstructMatches(pat):
                    if pat == nme_pat:
                        # [#6](=O)[#7]([CH3]) -> m[0]=C, m[1]=O, m[2]=N, m[3]=CH3
                        ac[m[2]] = COL_MINT
                        ac[m[3]] = COL_MINT
                    else:
                        # [#6](=O)[O;X2][#6] -> m[0]=C, m[1]=O(=), m[2]=O(ester)
                        ac[m[2]] = COL_MINT

        # 3. Endocyclic vs Exocyclic HBD
        n_endo = 0
        n_exo = 0
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() in (7, 8) and atom.GetTotalNumHs() > 0:
                if atom.GetIdx() in ring_atoms:
                    ac[atom.GetIdx()] = COL_ENDO_HBD
                    n_endo += 1
                else:
                    ac[atom.GetIdx()] = COL_EXO_CRIM
                    n_exo += 1

        # Refresh bonds where endpoints match high-priority colors
        for b in mol.GetBonds():
            a1, a2 = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if a1 in ac and a2 in ac and ac[a1] == ac[a2]:
                bc[b.GetIdx()] = ac[a1]

        pil_img = render_mol_custom_atoms(
            mol, ac, bc, width=1080, height=640, highlight_radius=0.38, bond_width=2.5,
        )
        place_pil_in_axes(fig, ax, pil_img, (0.03, 0.245, 0.94, 0.585), zorder=4)

        m1 = f"MW {ex['mw']:.0f}  |  Ring {int(ex['ring'])}  |  TPSA {ex['tpsa']:.1f} Å²  |  cLogP {ex['clogp']:.2f}"
        m2 = f"PAMPA Log Peff = {ex['y']:.2f}   |   HBD = {int(ex['hbd'])} (Endo {n_endo}, Exo {n_exo})"
        ax.text(0.50, 0.205, m1, ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0F172A", zorder=5)
        ax.text(0.50, 0.145, m2, ha="center", va="center", fontsize=9.2, color="#334155", zorder=5)

        badge = patches.FancyBboxPatch(
            (0.035, 0.028), 0.93, 0.085,
            boxstyle="round,pad=0.0,rounding_size=0.018",
            facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.1, zorder=4,
        )
        ax.add_patch(badge)
        ax.text(
            0.50, 0.070, f"{tagline}  (n = {ex['n_in_12114']:,} in 12,114)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=hfg, zorder=5,
        )

    out_path = OUT_DIR / "figM_R1_chemotype_ring_gallery.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure M_R2: 4x2 MCS-Aligned RDKit MMP Atlas (Works vs Backfires)
# ---------------------------------------------------------------------------
def build_figM_R2():
    review_dir = ROOT_OM / "scratch/medchem_review"
    ex = json.loads((review_dir / "mmp_exemplars.json").read_text())
    clean_by_id = pd.read_csv(ROOT_MC / "clean.csv").set_index("ID")

    def pick_role(key: str, role: str) -> dict:
        for item in ex[key]:
            if item["role"] == role:
                return item
        raise KeyError(f"{role} not found in {key}")

    def make_exact_pair(from_id: str, to_id: str) -> dict:
        rf = clean_by_id.loc[from_id]
        rt = clean_by_id.loc[to_id]
        return {
            "from_id": from_id,
            "to_id": to_id,
            "from_smiles": rf["smiles"],
            "to_smiles": rt["smiles"],
            "y_from": float(rf["y"]),
            "y_to": float(rt["y"]),
            "dy": float(rt["y"] - rf["y"]),
            "clogp_from": float(rf["clogp"]),
            "clogp_to": float(rt["clogp"]),
            "tpsa_from": float(rf["tpsa"]),
            "tpsa_to": float(rt["tpsa"]),
        }

    rows = [
        {
            "title": "Row 1 — Exact Amide N-Methylation (N–H → N–Me, Single-Atom Edit)",
            "works": pick_role("PAMPA_3444 | NH -> N-Me | All", "works_best"),
            "works_note": "Caps exposed HBD at low cLogP (1.38 → 1.72)",
            "back": make_exact_pair("MC-0278", "MC-0816"),
            "back_note": "Exact NH→N-Me disrupts amide–diol H-bond shielding",
        },
        {
            "title": "Row 2 — Exact Phenyl → Pyridine (Single-Atom Aryl CH → N Bioisostere)",
            "works": pick_role("PAMPA_3444 | Ph -> Pyridine/Pyrimidine | High cLogP (>=4.5)", "works_best"),
            "works_note": "Escapes cLogP > 5 lipid trap (5.59 → 4.98)!",
            "back": make_exact_pair("MC-2884", "MC-2769"),
            "back_note": "Exact Ph→4-Pyr adds desolvation cost (cLogP 4.26→3.66)",
        },
        {
            "title": "Row 3 — Basic Amine Introduction (q74: 0 → +1, Tight TPSA Match)",
            "works": pick_role("PAMPA_3444 | Charge Edit: q74 0 -> +1 | Tight Matched TPSA (|dTPSA|<=5, |dHA|<=3)", "works_best"),
            "works_note": "Relieves lipophilic excess (cLogP 4.33 → 2.58)",
            "back": pick_role("PAMPA_3444 | Charge Edit: q74 0 -> +1 | Tight Matched TPSA (|dTPSA|<=5, |dHA|<=3)", "backfires_worst"),
            "back_note": "Direct pH 7.4 deprotonation penalty (TPSA 59 → 62)",
        },
        {
            "title": "Row 4 — Exact Stereo-Matched Hydroxyl Methylation (O–H → O–Me)",
            "works": pick_role("PAMPA_3444 | OH -> OMe | All", "works_best"),
            "works_note": "Caps exposed OH donor (TPSA 79 → 68; 71% win rate)",
            "back": make_exact_pair("MC-3428", "MC-3468"),
            "back_note": "Exact [S,S,S,S] Tyr OH→OMe disrupts cyclic-peptide fold",
        },
    ]

    fig = plt.figure(figsize=(18.5, 16.0), dpi=300)
    fig.text(
        0.50, 0.978,
        "Matched Molecular Pair (MMP) Atlas: When the Same Edit Works vs. When It Backfires",
        ha="center", va="top", fontsize=20, fontweight="bold", color="#0F172A",
    )
    fig.text(
        0.50, 0.952,
        "MCS-Aligned PAMPA Matched Pairs — Identical 2D Chemical Transformations Invert Sign Depending on Lipophilicity Regime & 3D H-Bond Shielding",
        ha="center", va="top", fontsize=11.5, color="#475569",
    )

    # Column banners
    for x0, txt, bg, ec, fg in [
        (0.020, "EDIT WORKS  (+Δ Log Peff)  —  Right Context", "#ECFDF5", "#059669", "#065F46"),
        (0.510, "EDIT BACKFIRES  (−Δ Log Peff)  —  Wrong Context", "#FEF2F2", "#DC2626", "#991B1B"),
    ]:
        ax_b = fig.add_axes([x0, 0.910, 0.470, 0.028])
        ax_b.set_xlim(0, 1); ax_b.set_ylim(0, 1); ax_b.axis("off")
        ax_b.add_patch(patches.Rectangle((0.005, 0.05), 0.99, 0.90, facecolor=bg, edgecolor=ec, lw=1.6))
        ax_b.text(0.50, 0.50, txt, ha="center", va="center", fontsize=11.5, fontweight="bold", color=fg)

    row_tops = [0.896, 0.676, 0.456, 0.236]
    card_h = 0.184

    for ridx, row in enumerate(rows):
        yt = row_tops[ridx]
        yb = yt - 0.026 - card_h
        fig.text(0.50, yt - 0.004, row["title"], ha="center", va="top", fontsize=12.0, fontweight="bold", color="#1E293B")

        for col_idx, (pair, note, is_works) in enumerate([
            (row["works"], row["works_note"], True),
            (row["back"], row["back_note"], False),
        ]):
            x0 = 0.020 if col_idx == 0 else 0.510
            ax = fig.add_axes([x0, yb, 0.470, card_h])
            border = "#0D9488" if is_works else "#DC2626"
            hbg = "#CCFBF1" if is_works else "#FEE2E2"
            hfg = "#0F766E" if is_works else "#B91C1C"
            draw_rounded_card(ax, border_color=border, header_bg=hbg, lw=1.9, header_frac=0.175, radius=0.022)

            dy = pair["dy"]
            fc = 10 ** abs(dy)
            sign_word = "Gain" if dy >= 0 else "Drop"
            hdr_left = f"{pair['from_id']}  →  {pair['to_id']}   ({dy:+.2f} log | {fc:.0f}× {sign_word})"
            ax.text(0.028, 0.902, hdr_left, ha="left", va="center", fontsize=10.6, fontweight="bold", color=hfg, zorder=5)
            ax.text(0.972, 0.902, note, ha="right", va="center", fontsize=8.8, fontweight="bold", color="#334155", zorder=5)

            col_b = COL_GOOD if is_works else COL_HBD
            mol_a, mol_b, core, ac_a, ac_b, is_st = compute_pair_mcs_and_diffs(
                pair["from_smiles"], pair["to_smiles"], COL_HBA, col_b, any_bonds=True,
            )
            img_a = render_mol_custom_atoms(mol_a, ac_a, width=920, height=520, add_stereo=is_st, template_mol=core, bond_width=2.6)
            img_b = render_mol_custom_atoms(mol_b, ac_b, width=920, height=520, add_stereo=is_st, template_mol=core, bond_width=2.6)

            place_pil_in_axes(fig, ax, img_a, (0.02, 0.16, 0.43, 0.64), zorder=4)
            place_pil_in_axes(fig, ax, img_b, (0.55, 0.16, 0.43, 0.64), zorder=4)

            # Center arrow + fold badge
            ax.annotate(
                "", xy=(0.545, 0.50), xytext=(0.455, 0.50),
                arrowprops=dict(arrowstyle="-|>,head_width=0.30,head_length=0.45", color=border, lw=2.2),
                zorder=6,
            )
            ax.text(
                0.50, 0.61, f"{dy:+.2f}", ha="center", va="center",
                fontsize=10.0, fontweight="bold", color=hfg,
                bbox=dict(boxstyle="round,pad=0.18", fc=hbg, ec=border, lw=1.0), zorder=6,
            )

            # Bottom metrics under each molecule
            ax.text(
                0.235, 0.080,
                f"y = {pair['y_from']:.2f}  |  cLogP {pair['clogp_from']:.2f}  |  TPSA {pair['tpsa_from']:.0f}",
                ha="center", va="center", fontsize=8.7, fontweight="bold", color="#1E293B", zorder=5,
            )
            ax.text(
                0.765, 0.080,
                f"y = {pair['y_to']:.2f}  |  cLogP {pair['clogp_to']:.2f}  |  TPSA {pair['tpsa_to']:.0f}",
                ha="center", va="center", fontsize=8.7, fontweight="bold", color=hfg, zorder=5,
            )

    out_path = OUT_DIR / "figM_R2_mmp_works_vs_backfires.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure M_R3: CycPeptMPDB Monomer Boosters/Killers + Verified Stereoisomer Cliffs
# ---------------------------------------------------------------------------
def build_figM_R3():
    review_dir = ROOT_OM / "scratch/medchem_review"
    ma = pd.read_csv(review_dir / "monomer_atlas.csv").set_index("Symbol")
    st = json.loads((review_dir / "stereo_cliffs_analysis.json").read_text())

    boosters = [
        ("meI", "N-Me-L-Ile", "N-Me aliphatic booster", "#0F766E", "#CCFBF1"),
        ("meF", "N-Me-L-Phe", "N-Me aromatic core (n=790)", "#0F766E", "#CCFBF1"),
        ("Ser(tBu)", "O-tBu-L-Ser", "Masked OH ether (96% perm)", "#0F766E", "#CCFBF1"),
        ("Pr_Gly", "N-Propyl-Gly", "Peptoid booster (+0.18 w/in)", "#0F766E", "#CCFBF1"),
    ]
    killers = [
        ("Q", "L-Glutamine", "Exposed CONH₂ (4.5% perm)", "#DC2626", "#FEE2E2"),
        ("Y", "L-Tyrosine", "Unmasked phenol OH", "#DC2626", "#FEE2E2"),
        ("Me_Phe(3-Cl)", "N-Me-3-Cl-Phe", "Lipophilic trap (−2.28 w/in!)", "#D97706", "#FEF3C7"),
        ("Nal", "2-Naphthyl-Ala", "Lipophilic trap (−1.03 w/in!)", "#D97706", "#FEF3C7"),
    ]

    # Pick 2 verified true diastereomer cliffs not used in figM4: MC-3459/3469 and MC-3716/3720
    ex_by_pair = {(e["high_id"], e["low_id"]): e for e in st["top_stereoisomer_exemplars"]}
    stereo_pairs = [
        (
            ex_by_pair[("MC-3459", "MC-3469")],
            "Cliff 1 — Single-Center Diastereomer Inversion (120× Drop; TPSA = 139.9 Å²)",
            "(S,S,S,S) vs. (S,S,S,R): 2D TPSA tied at 0.0; 3D dipole & ring fold diverge",
        ),
        (
            ex_by_pair[("MC-3716", "MC-3720")],
            "Cliff 2 — IMHB-Gating Diastereomer Switch (3.2× Drop; TPSA = 99.3 Å²)",
            "(S,S,R) vs. (R,R,R): IMHB 0.48 → 0.00  |  3D Polar SASA 83.6 → 93.4 Å²!",
        ),
    ]

    fig = plt.figure(figsize=(18.0, 14.5), dpi=300)
    fig.text(
        0.50, 0.976,
        "Building-Block & 3D Stereochemical Determinants: CycPeptMPDB Monomers & Stereoisomer Cliffs",
        ha="center", va="top", fontsize=19.5, fontweight="bold", color="#0F172A",
    )
    fig.text(
        0.50, 0.948,
        "Panel A: Top Permeability-Boosting vs. Dual-Tail Killing Monomers (Train-Disjoint CycPeptMPDB, N = 7,913)   |   Panel B: Identical-2D Stereoisomer Cliffs",
        ha="center", va="top", fontsize=11.0, color="#475569",
    )

    # Panel A header
    fig.text(
        0.025, 0.916,
        "A. CycPeptMPDB Monomer Structure-Permeability Atlas (Δ vs. Corpus Median −5.66; Dual-Tail Killers: Polar Desolvation [Red] & Lipid Trapping [Amber])",
        ha="left", va="top", fontsize=11.8, fontweight="bold", color="#0F172A",
    )

    xs_m = [0.022, 0.264, 0.506, 0.748]
    wm, hm = 0.230, 0.205

    def render_monomer_row(items, y_bot, is_booster: bool):
        for i, (sym, short_name, note, border, hbg) in enumerate(items):
            r = ma.loc[sym]
            ax = fig.add_axes([xs_m[i], y_bot, wm, hm])
            draw_rounded_card(ax, border_color=border, header_bg=hbg, lw=1.9, header_frac=0.195, radius=0.026)
            ax.text(0.04, 0.892, f"{sym} ({short_name})", ha="left", va="center", fontsize=10.3, fontweight="bold", color=border, zorder=5)
            d_raw = float(r["delta_vs_corpus_median"])
            ax.text(0.96, 0.892, f"Δ {d_raw:+.2f}", ha="right", va="center", fontsize=10.5, fontweight="bold", color=border, zorder=5)

            smi = r["replaced_SMILES"] if pd.notna(r["replaced_SMILES"]) else r["capped_SMILES"]
            mol = Chem.MolFromSmiles(smi)
            ac: dict[int, tuple[float, float, float]] = {}
            if is_booster:
                pat_map = {
                    "meI": ["[#7][CH3]"],
                    "meF": ["[#7][CH3]"],
                    "Ser(tBu)": ["COC(C)(C)C"],
                    "Pr_Gly": ["CCC[#7]"],
                }
                for pat_s in pat_map.get(sym, ["[#7][CH3]"]):
                    pat = Chem.MolFromSmarts(pat_s)
                    if pat:
                        for m in mol.GetSubstructMatches(pat):
                            for idx_a in m:
                                ac[idx_a] = COL_MINT
            else:
                if border == "#DC2626":
                    # Highlight polar sidechain HBD (amide NH2 or phenolic OH)
                    for pat_s in ["C(=O)N", "c[OH]"]:
                        pat = Chem.MolFromSmarts(pat_s)
                        if pat:
                            for m in mol.GetSubstructMatches(pat):
                                for idx_a in m:
                                    ac[idx_a] = COL_HBD
                else:
                    # Highlight lipophilic halo-aryl / naphthyl trapping ring
                    for pat_s in ["c1cccc(Cl)c1", "c1ccc2ccccc2c1"]:
                        pat = Chem.MolFromSmarts(pat_s)
                        if pat:
                            for m in mol.GetSubstructMatches(pat):
                                for idx_a in m:
                                    ac[idx_a] = COL_TRAP

            img = render_mol_custom_atoms(mol, ac, width=760, height=440, add_stereo=True, highlight_radius=0.40, bond_width=2.6)
            place_pil_in_axes(fig, ax, img, (0.04, 0.24, 0.92, 0.54), zorder=4)

            ax.text(
                0.50, 0.175,
                f"Med PAMPA {r['median_pampa']:.2f}  |  {r['pct_permeable_ge_m6']:.0f}% perm (n={int(r['n_peptides_disj_uncens'])})",
                ha="center", va="center", fontsize=8.6, fontweight="bold", color="#0F172A", zorder=5,
            )
            ax.text(
                0.50, 0.075, note,
                ha="center", va="center", fontsize=8.5, fontweight="bold", color=border, zorder=5,
            )

    render_monomer_row(boosters, 0.688, is_booster=True)
    render_monomer_row(killers, 0.466, is_booster=False)

    # Panel B header
    fig.text(
        0.025, 0.440,
        "B. Verified Stereoisomer Activity Cliffs (Identical 2D Graph, Formula & TPSA — 3D Conformational Shielding Flips Permeability)",
        ha="left", va="top", fontsize=11.8, fontweight="bold", color="#0F172A",
    )

    for pidx, (ex_s, ptitle, psub) in enumerate(stereo_pairs):
        x0 = 0.022 if pidx == 0 else 0.508
        ax = fig.add_axes([x0, 0.032, 0.470, 0.378])
        draw_rounded_card(ax, border_color="#334155", header_bg="#F1F5F9", lw=2.0, header_frac=0.145, radius=0.022)
        ax.text(0.50, 0.935, ptitle, ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0F172A", zorder=5)
        ax.text(0.50, 0.878, psub, ha="center", va="center", fontsize=8.6, color="#475569", zorder=5)

        mol_hi, mol_lo, core, ac_hi, ac_lo, _ = compute_pair_mcs_and_diffs(
            ex_s["high_smiles"], ex_s["low_smiles"], COL_GOOD, COL_HBD, any_bonds=False,
        )
        img_hi = render_mol_custom_atoms(mol_hi, ac_hi, width=900, height=620, add_stereo=True, template_mol=core, highlight_radius=0.40, bond_width=2.5)
        img_lo = render_mol_custom_atoms(mol_lo, ac_lo, width=900, height=620, add_stereo=True, template_mol=core, highlight_radius=0.40, bond_width=2.5)

        place_pil_in_axes(fig, ax, img_hi, (0.02, 0.18, 0.43, 0.61), zorder=4)
        place_pil_in_axes(fig, ax, img_lo, (0.55, 0.18, 0.43, 0.61), zorder=4)

        # Sub-headers inside card
        ax.text(0.235, 0.805, f"PERMEABLE (+)  —  {ex_s['high_id']}", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#0F766E", zorder=5)
        ax.text(0.765, 0.805, f"CLIFF (−)  —  {ex_s['low_id']}", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#B91C1C", zorder=5)

        # Center delta pill
        ax.annotate(
            "", xy=(0.545, 0.47), xytext=(0.455, 0.47),
            arrowprops=dict(arrowstyle="-|>,head_width=0.30,head_length=0.45", color="#DC2626", lw=2.2),
            zorder=6,
        )
        ax.text(
            0.50, 0.565, f"−{ex_s['dy']:.2f}\n({ex_s['fold_change']:.0f}×)",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#B91C1C",
            bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#DC2626", lw=1.2), zorder=6,
        )

        # Bottom metrics
        ax.text(
            0.235, 0.115,
            f"y = {ex_s['y_high']:.2f}  |  IMHB = {ex_s['imhb_tight_hi']:.2f}  |  3D-PSA = {ex_s['sasa_pol_hi']:.1f} Å²",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F766E", zorder=5,
        )
        ax.text(
            0.765, 0.115,
            f"y = {ex_s['y_low']:.2f}  |  IMHB = {ex_s['imhb_tight_lo']:.2f}  |  3D-PSA = {ex_s['sasa_pol_lo']:.1f} Å²",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color="#B91C1C", zorder=5,
        )
        ax.text(
            0.50, 0.042,
            f"Identical 2D: TPSA = {ex_s['tpsa']:.1f} Å²  |  HBD = {int(ex_s['hbd'])}  |  Ring = {int(ex_s['ring'])}  |  cLogP = {ex_s['clogp']:.2f}   (Highlighted = Inverted Stereocenter)",
            ha="center", va="center", fontsize=8.2, color="#475569", zorder=5,
        )

    out_path = OUT_DIR / "figM_R3_monomer_and_stereo_cliffs.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure M_R4: 2x2 MCS-Aligned Passive Winners vs. P-gp Efflux Victims
# ---------------------------------------------------------------------------
def build_figM_R4():
    review_dir = ROOT_OM / "scratch/medchem_review"
    pgp = json.loads((review_dir / "pgp_matched_pairs.json").read_text())
    by_rank = {item["pair_rank"]: item for item in pgp["matched_pairs"]}

    selected = [
        (
            by_rank[1],
            "Pair 1 — Pure 3D Stereoisomer P-gp Cliff (Tanimoto = 1.00!)",
            "17.8× ER jump from 1 stereocenter (HBD-SASA 7.9 → 13.8 Å²)",
        ),
        (
            by_rank[3],
            "Pair 2 — N-Benzyl vs. N-Methyl Amine Cliff (Tanimoto = 0.81)",
            "121× ER jump & 17× lower A→B flux at identical TPSA 65.5 & N+O = 7",
        ),
        (
            by_rank[4],
            "Pair 3 — Crossing the N+O ≥ 8 & TPSA > 90 Efflux Cliff (T = 0.75)",
            "12.5× ER jump: adding polar recognition atoms (N+O 7 → 9, TPSA 71 → 97)",
        ),
        (
            by_rank[5],
            "Pair 4 — Zero-HBD Polar Acceptor Recognition Cliff (T = 0.67)",
            "10.1× ER jump even with 0 HBD (N+O 8 → 9, TPSA 92 → 101 Å²)",
        ),
    ]

    fig = plt.figure(figsize=(18.2, 12.2), dpi=300)
    fig.text(
        0.50, 0.974,
        "Passive Permeability vs. P-gp Active Efflux: Matched Caco-2 Analog Pairs",
        ha="center", va="top", fontsize=20, fontweight="bold", color="#0F172A",
    )
    fig.text(
        0.50, 0.942,
        "All Eight Analogs Have Low Passive IMM1-GB Barriers (< 10 kcal/mol), Proving P-gp Recognition (ER > 10) Decouples From Passive Bilayer Crossing",
        ha="center", va="top", fontsize=11.3, color="#475569",
    )

    coords = [
        [0.020, 0.478, 0.470, 0.430],
        [0.510, 0.478, 0.470, 0.430],
        [0.020, 0.028, 0.470, 0.430],
        [0.510, 0.028, 0.470, 0.430],
    ]

    for (pair, title, takeaway), box in zip(selected, coords):
        pw = pair["passive_winner"]
        ev = pair["efflux_victim"]
        ax = fig.add_axes(box)
        draw_rounded_card(ax, border_color="#334155", header_bg="#F8FAFC", lw=2.0, header_frac=0.145, radius=0.022)
        ax.text(0.50, 0.935, title, ha="center", va="center", fontsize=11.0, fontweight="bold", color="#0F172A", zorder=5)
        ax.text(0.50, 0.878, takeaway, ha="center", va="center", fontsize=8.8, color="#475569", zorder=5)

        mol_a, mol_b, core, ac_a, ac_b, is_st = compute_pair_mcs_and_diffs(
            pw["smiles"], ev["smiles"], COL_GOOD, COL_HBD, any_bonds=True,
        )
        img_a = render_mol_custom_atoms(mol_a, ac_a, width=900, height=580, add_stereo=is_st, template_mol=core, highlight_radius=0.38, bond_width=2.5)
        img_b = render_mol_custom_atoms(mol_b, ac_b, width=900, height=580, add_stereo=is_st, template_mol=core, highlight_radius=0.38, bond_width=2.5)

        place_pil_in_axes(fig, ax, img_a, (0.02, 0.20, 0.43, 0.58), zorder=4)
        place_pil_in_axes(fig, ax, img_b, (0.55, 0.20, 0.43, 0.58), zorder=4)

        # Sub-headers
        ax.text(0.235, 0.805, f"PASSIVE WINNER  —  {pw['id']} (ER = {pw['er_median']:.2f})", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0F766E", zorder=5)
        ax.text(0.765, 0.805, f"P-gp TRAPPED  —  {ev['id']} (ER = {ev['er_median']:.1f})", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#B91C1C", zorder=5)

        # Center arrow & ER ratio pill
        ax.annotate(
            "", xy=(0.545, 0.48), xytext=(0.455, 0.48),
            arrowprops=dict(arrowstyle="-|>,head_width=0.30,head_length=0.45", color="#DC2626", lw=2.2),
            zorder=6,
        )
        ax.text(
            0.50, 0.58, f"{pair['er_ratio_efflux_to_passive']:.0f}× ER\nJump",
            ha="center", va="center", fontsize=9.0, fontweight="bold", color="#B91C1C",
            bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#DC2626", lw=1.2), zorder=6,
        )

        # Bottom metric lines
        ax.text(
            0.235, 0.140,
            f"Caco-2 A→B: {pw['y_caco2_ab']:.2f}  |  Bar: {pw['imm1_gb_barrier_kcal']:.1f} kcal/mol",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F766E", zorder=5,
        )
        ax.text(
            0.235, 0.082,
            f"TPSA {pw['tpsa']:.1f}  |  N+O = {int(pw['n_plus_o'])}  |  HBD = {int(pw['hbd'])}  |  cLogP {pw['clogp']:.2f}",
            ha="center", va="center", fontsize=8.1, color="#334155", zorder=5,
        )
        ax.text(
            0.765, 0.140,
            f"Caco-2 A→B: {ev['y_caco2_ab']:.2f}  |  Bar: {ev['imm1_gb_barrier_kcal']:.1f} kcal/mol",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color="#B91C1C", zorder=5,
        )
        ax.text(
            0.765, 0.082,
            f"TPSA {ev['tpsa']:.1f}  |  N+O = {int(ev['n_plus_o'])}  |  HBD = {int(ev['hbd'])}  |  cLogP {ev['clogp']:.2f}",
            ha="center", va="center", fontsize=8.1, color="#334155", zorder=5,
        )

    out_path = OUT_DIR / "figM_R4_passive_vs_pgp_efflux_pairs.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None, help="Subset of figures: m3 m4 m5 r1 r2 r3 r4")
    args = parser.parse_args()
    targets = set(x.lower() for x in args.only) if args.only else {"m3", "m4", "m5", "r1", "r2", "r3", "r4"}

    generated = []
    if targets & {"m3", "m4", "m5"}:
        df, sb, tax = load_verified_data()
        if "m3" in targets:
            generated.append(build_figM3(df))
        if "m4" in targets:
            generated.append(build_figM4(df))
        if "m5" in targets:
            p5, m5_stats = build_figM5(df, sb, tax)
            generated.append(p5)
            print("M5 stats:", json.dumps(m5_stats, indent=2))
    if "r1" in targets:
        generated.append(build_figM_R1())
    if "r2" in targets:
        generated.append(build_figM_R2())
    if "r3" in targets:
        generated.append(build_figM_R3())
    if "r4" in targets:
        generated.append(build_figM_R4())

    print("Generated:")
    for p in generated:
        print(" ", p)


if __name__ == "__main__":
    main()
