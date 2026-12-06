#!/usr/bin/env python3
"""
Generate 3 publication-ready, 300-DPI RDKit molecular structure case-study figures
for the standalone Medicinal Chemistry Drug Discovery Playbook:
  1. docs/media/medchem_playbook/figM3_rdkit_four_archetypes.png
  2. docs/media/medchem_playbook/figM4_rdkit_matched_pairs_cliffs.png
  3. docs/media/medchem_playbook/figM5_rdkit_series_calibration_walkthrough.png
"""

from __future__ import annotations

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
ROOT_MC = Path("/Users/leelasdodda/Codes/macrcycle-preds/consolidated/results_tables")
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
                "Claude GNN: Inverted (−0.01)\n"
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
            "row_title": "Row 2 — Basic Amine / Dication Cliff (Strategy B Series, n = 20)",
            "left_id": "MC-2237",
            "right_id": "MC-3384",
            "delta_big": "125× Drop",
            "delta_sub": "Δy = −2.10 log units",
            "delta_body": (
                "Monocation (q74 = +1)\n"
                "vs. Dication (q74 = +2)\n"
                "Series Rank (n = 20):\n"
                "IMM1-GB PMF: ρ = +0.685\n"
                "Claude GNN:  ρ = −0.649"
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
            "row_title": "Row 3 — Right-Side-of-Bell-Curve Lipophilic Trap Cliff (Strategy B Series, n = 73)",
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


def main():
    df, sb, tax = load_verified_data()
    p3 = build_figM3(df)
    p4 = build_figM4(df)
    p5, m5_stats = build_figM5(df, sb, tax)
    print("Generated:")
    print(" ", p3)
    print(" ", p4)
    print(" ", p5)
    print("M5 stats:", json.dumps(m5_stats, indent=2))


if __name__ == "__main__":
    main()
