#!/usr/bin/env python3
"""
Generate publication-quality visuals for the Multi-Tier Macrocycle Permeability Engine:

  1. docs/media/permeability_pareto_dashboard.png (200 dpi, 2x2 layout):
       (A) Speed-vs-Accuracy Pareto Frontier (8-core M4 Pro latency vs Test & Caco-2 rho)
       (B) Held-Out Unseen-Cluster Test Breakdown (N=101, 22 unseen Butina clusters)
       (C) Top-15 Unseen-Test Permutation Importances (tier2_pure_physics, color-coded)
       (D) Zero-Shot Living-Cell Transfer (Caco-2 Passive, N=157) scatter
  2. docs/media/macrocycle_chameleonicity_permeability.gif (900x440 px, 12 fps, < 0.9 MB):
       Real OpenMM water-relaxed <-> membrane-relaxed chameleonic morph of MC-0088
       (Azithromycin) across the 3-zone IMM1 lipid bilayer with live G(z), 3D-PSA,
       IMHB count, and AIMNet2 QM-ESP polarity Pi readouts.

Usage:
    .venv/bin/python scripts/generate_permeability_visuals.py
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Tuple

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "mpl_openmm_dock")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem
from scipy import stats

from openmm_dock.permeability.descriptors_3d import compute_conformer_3d_descriptors
from openmm_dock.permeability.membrane_slab import DEFAULT_Z_GRID_A, extract_membrane_slab_features
from openmm_dock.permeability.qm_gnn_features import AIMNet2TorchWrapper, compute_qm_esp_descriptors


REPO_ROOT = Path(__file__).resolve().parent.parent
MEDIA_DIR = REPO_ROOT / "docs" / "media"
DEFAULT_SCRATCH_BASE = Path(
    "/Users/leelasdodda/.gemini/antigravity-cli/brain/654fdf4a-4f90-4212-8edb-29278e296b11/scratch"
)
DEFAULT_DATA_DIR = DEFAULT_SCRATCH_BASE / "permeability_data"
DEFAULT_RELAXED_DIR = DEFAULT_SCRATCH_BASE / "permeability_cache_relaxed"

# High-contrast scientific palette
COL_BG = "#FFFFFF"
COL_PANEL = "#F8FAFC"
COL_TEXT = "#0F172A"
COL_MUTED = "#475569"
COL_GRID = "#CBD5E1"
COL_BLUE = "#0284C7"
COL_NAVY = "#1E3A8A"
COL_TEAL = "#0D9488"
COL_GREEN = "#059669"
COL_ORANGE = "#EA580C"
COL_RED = "#DC2626"
COL_PURPLE = "#7C3AED"
COL_SLATE = "#64748B"


def _ease(t: float) -> float:
    return 0.5 - 0.5 * float(np.cos(np.pi * np.clip(t, 0.0, 1.0)))


def _kabsch_align(mobile: np.ndarray, target: np.ndarray, indices: np.ndarray) -> np.ndarray:
    p = mobile[indices]
    q = target[indices]
    pc = p - np.mean(p, axis=0, keepdims=True)
    qc = q - np.mean(q, axis=0, keepdims=True)
    h = pc.T @ qc
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0.0:
        vt[-1, :] *= -1.0
        r = vt.T @ u.T
    mc = mobile - np.mean(p, axis=0, keepdims=True)
    return (mc @ r.T) + np.mean(q, axis=0, keepdims=True)


def _feature_source_color(feat: str) -> Tuple[str, str]:
    if feat.startswith("qm_"):
        return COL_PURPLE, "AIMNet2 QM-ESP"
    if feat.startswith("eff_barrier") or feat.startswith("slab_") or feat.startswith("ph74_"):
        return COL_TEAL, "IMM1 Slab + pH 7.4"
    if feat.startswith("rel_") or feat.startswith("tmol_") or feat.startswith("omm_"):
        return COL_BLUE, "3D Chameleonicity / SASA / IMHB"
    return COL_ORANGE, "2D Ring / Topology"


def generate_pareto_dashboard(data_dir: Path, out_png: Path) -> None:
    """Create the 2x2 200-dpi Multi-Tier Permeability Pareto & Validation Dashboard."""
    rep = json.loads((data_dir / "final_evaluation_report.json").read_text())
    caco2_df = pd.read_csv(data_dir / "final_caco2_predictions.csv")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.edgecolor": COL_GRID,
            "axes.linewidth": 0.9,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.8), dpi=200, facecolor=COL_BG)
    fig.subplots_adjust(left=0.17, right=0.975, top=0.90, bottom=0.075, wspace=0.27, hspace=0.35)
    fig.suptitle(
        "Macrocycle Passive Permeability: Speed-vs-Accuracy Pareto, Unseen-Cluster Test & Zero-Shot Caco-2",
        fontsize=13.5,
        fontweight="bold",
        color=COL_TEXT,
        y=0.965,
    )
    fig.text(
        0.54,
        0.932,
        "Strict Butina(T >= 0.4) cluster splits: Train OOF (N=399, 62 clusters) | Held-Out Test (N=101, 22 unseen clusters) | Zero-Shot Caco-2 (N=157)",
        ha="center",
        fontsize=9.5,
        color=COL_MUTED,
    )

    # --- Panel A: Speed vs Accuracy Pareto Frontier ---
    ax = axes[0, 0]
    ax.set_facecolor(COL_PANEL)
    tier_specs = [
        ("tier0_pure2d_core", "Tier 0 Pure2D", 1.2, COL_SLATE, (8, -6), "test"),
        ("tier05", "Tier 0.5 Distilled", 1.5, COL_ORANGE, (8, 4), "test"),
        ("tier0", "Tier 0 (2D+FP+Aux+CB)", 2.0, COL_NAVY, (8, -4), "caco2"),
        ("tier1", "Tier 1 (Fast 3D)", 320.0, COL_BLUE, (-95, 10), "caco2"),
        ("tier2_pure_physics", "Tier 2 Pure Physics", 1300.0, COL_TEAL, (-115, -22), "test"),
        ("tier2_flagship", "Tier 2 Flagship", 1500.0, COL_GREEN, (-105, 10), "caco2"),
        ("tier3_deep_ik", "Tier 3 Deep-IK", 2000.0, COL_PURPLE, (-55, -26), "caco2"),
    ]
    xs = [x[2] for x in tier_specs]
    ys_test = [rep["tiers"][t[0]]["heldout_test"]["overall"]["spearman_rho"] for t in tier_specs]
    ys_caco2 = [rep["tiers"][t[0]]["caco2_zeroshot"]["overall"]["spearman_rho"] for t in tier_specs]

    ax.plot(xs, ys_test, "--", color=COL_BLUE, alpha=0.45, linewidth=1.5, label="Unseen-Cluster Test ρ (N=101)")
    ax.plot(xs, ys_caco2, "-", color=COL_GREEN, alpha=0.55, linewidth=1.6, label="Zero-Shot Caco-2 ρ (N=157)")
    for key, label, lat_ms, col, offset, anchor in tier_specs:
        rt = rep["tiers"][key]["heldout_test"]["overall"]["spearman_rho"]
        rc = rep["tiers"][key]["caco2_zeroshot"]["overall"]["spearman_rho"]
        auc_c = rep["tiers"][key]["caco2_zeroshot_classification_ge_m55"]["roc_auc"]
        ax.scatter(lat_ms, rt, s=85, color=col, edgecolor="white", linewidth=1.2, zorder=5)
        ax.scatter(lat_ms, rc, s=85, marker="D", color=col, edgecolor="white", linewidth=1.2, zorder=5)
        y_anch = rt if anchor == "test" else rc
        ax.annotate(
            f"{label}\n(AUC={auc_c:.2f})",
            (lat_ms, y_anch),
            textcoords="offset points",
            xytext=offset,
            fontsize=7.3,
            color=COL_TEXT,
            fontweight="bold" if key in ("tier1", "tier2_flagship", "tier0") else "normal",
        )
    ax.set_xscale("log")
    ax.set_xlim(0.7, 6500.0)
    ax.set_ylim(0.0, 0.51)
    ax.set_xlabel("8-Core M4 Pro Latency (ms / molecule, log scale)", fontweight="bold", color=COL_TEXT)
    ax.set_ylabel("Spearman ρ", fontweight="bold", color=COL_TEXT)
    ax.set_title("A. Speed-vs-Accuracy Pareto (Circles=Test, Diamonds=Caco-2)", fontweight="bold", color=COL_TEXT, pad=8)
    ax.grid(True, linestyle=":", alpha=0.6, color=COL_GRID)
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    # --- Panel B: Unseen-Cluster Test Breakdown ---
    ax = axes[0, 1]
    ax.set_facecolor(COL_PANEL)
    slice_keys = ["overall", "non_rzepiela", "rzepiela", "bro5", "neutral_ph74", "charged_ph74"]
    slice_labels = ["Overall\n(N=101)", "Non-Rz\n(N=51)", "Rzepiela\n(N=50)", "bRo5\n(N=44)", "Neutral\n(N=42)", "Charged\n(N=59)"]
    compare_tiers = [
        ("tier0_pure2d_core", "Tier 0 Pure2D", COL_SLATE),
        ("tier0", "Tier 0 (Full+Aux+CB)", COL_NAVY),
        ("tier1", "Tier 1 (Fast 3D)", COL_BLUE),
        ("tier2_flagship", "Tier 2 Flagship", COL_GREEN),
    ]
    x_pos = np.arange(len(slice_keys))
    width = 0.20
    for idx, (tkey, tlabel, col) in enumerate(compare_tiers):
        vals = [rep["tiers"][tkey]["heldout_test"][sk]["spearman_rho"] for sk in slice_keys]
        bars = ax.bar(x_pos + (idx - 1.5) * width, vals, width=width, label=tlabel, color=col, alpha=0.92, edgecolor="white")
        for b, v in zip(bars, vals):
            if abs(v) >= 0.05:
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + (0.012 if v >= 0 else -0.025),
                    f"{v:.2f}",
                    ha="center",
                    va="bottom" if v >= 0 else "top",
                    fontsize=6.4,
                    color=COL_TEXT,
                )
    ax.axhline(0.0, color=COL_MUTED, linewidth=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(slice_labels, fontsize=8.3)
    ax.set_ylim(-0.08, 0.72)
    ax.set_ylabel("Unseen-Test Spearman ρ", fontweight="bold", color=COL_TEXT)
    ax.set_title("B. Unseen-Cluster Test Slices (p=0.045 Flagship vs Pure2D)", fontweight="bold", color=COL_TEXT, pad=8)
    ax.grid(True, axis="y", linestyle=":", alpha=0.6, color=COL_GRID)
    ax.legend(loc="upper left", fontsize=7.6, ncol=2, framealpha=0.92)

    # --- Panel C: Top-15 Unseen-Test Permutation Importances ---
    ax = axes[1, 0]
    ax.set_facecolor(COL_PANEL)
    top15 = rep["tier2_pure_physics_permutation_importance"]["test_top15"][::-1]
    f_names = [item["feature"] for item in top15]
    f_vals = [item["delta_rho_mean"] for item in top15]
    f_errs = [item["delta_rho_std"] for item in top15]
    f_cols = [_feature_source_color(n)[0] for n in f_names]

    y_pos = np.arange(len(f_names))
    ax.barh(y_pos, f_vals, xerr=f_errs, height=0.72, color=f_cols, alpha=0.90, error_kw={"ecolor": COL_MUTED, "elinewidth": 0.9, "capsize": 2})
    ax.set_yticks(y_pos)
    ax.set_yticklabels(f_names, fontsize=7.4)
    ax.set_xlabel("Unseen-Test Permutation Importance (Δ Spearman ρ)", fontweight="bold", color=COL_TEXT)
    ax.set_title("C. Top-15 Test Drivers (tier2_pure_physics: 14/15 3D/QM/Slab)", fontweight="bold", color=COL_TEXT, pad=8)
    ax.grid(True, axis="x", linestyle=":", alpha=0.6, color=COL_GRID)
    legend_handles = [
        Patch(facecolor=COL_PURPLE, label="AIMNet2 QM-ESP"),
        Patch(facecolor=COL_BLUE, label="3D Chameleonicity / SASA / IMHB"),
        Patch(facecolor=COL_TEAL, label="IMM1 Slab + pH 7.4"),
        Patch(facecolor=COL_ORANGE, label="2D Ring"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=7.5, framealpha=0.92)

    # --- Panel D: Zero-Shot Living-Cell Caco-2 Transfer ---
    ax = axes[1, 1]
    ax.set_facecolor(COL_PANEL)
    y_true_c = caco2_df["y"].to_numpy(dtype=np.float64)
    y_pred_c = caco2_df["pred_tier2_flagship"].to_numpy(dtype=np.float64)
    is_bro5_c = caco2_df["is_bro5"].to_numpy(dtype=bool)

    ax.scatter(
        y_pred_c[~is_bro5_c],
        y_true_c[~is_bro5_c],
        s=36,
        alpha=0.78,
        color=COL_BLUE,
        edgecolor="white",
        linewidth=0.6,
        label=f"Ro5 <=500 Da (n={int(np.sum(~is_bro5_c))})",
    )
    ax.scatter(
        y_pred_c[is_bro5_c],
        y_true_c[is_bro5_c],
        s=44,
        alpha=0.82,
        marker="^",
        color=COL_ORANGE,
        edgecolor="white",
        linewidth=0.6,
        label=f"bRo5 >500 Da (n={int(np.sum(is_bro5_c))})",
    )
    slope, intercept = np.polyfit(y_pred_c, y_true_c, 1)
    xs_line = np.linspace(float(np.min(y_pred_c)) - 0.1, float(np.max(y_pred_c)) + 0.1, 50)
    ax.plot(xs_line, slope * xs_line + intercept, "--", color=COL_NAVY, linewidth=1.6, label="Trend (ρ=0.400, r=0.408)")
    ax.axhline(-5.5, color=COL_GREEN, linestyle=":", linewidth=1.2, alpha=0.8)
    ax.text(
        float(np.min(y_pred_c)) - 0.02,
        -7.45,
        "High-Perm Threshold >= -5.5\nCaco-2 ROC-AUC = 0.734",
        fontsize=7.6,
        color=COL_GREEN,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": COL_GREEN, "alpha": 0.90},
    )

    ax.set_xlabel("Predicted PAMPA Log Peff (tier2_flagship, zero-shot)", fontweight="bold", color=COL_TEXT)
    ax.set_ylabel("Experimental Passive Caco-2 Log Papp", fontweight="bold", color=COL_TEXT)
    ax.set_title("D. Zero-Shot Living-Cell Transfer (Passive Caco-2, N=157)", fontweight="bold", color=COL_TEXT, pad=8)
    ax.grid(True, linestyle=":", alpha=0.6, color=COL_GRID)
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, facecolor=COL_BG)
    plt.close(fig)
    print(f"Saved dashboard PNG: {out_png} ({out_png.stat().st_size / 1024:.1f} KB)")


def generate_chameleonicity_gif(relaxed_dir: Path, out_gif: Path) -> None:
    """Create 900x440 animated GIF of MC-0088 Azithromycin morphing across the 3-zone bilayer."""
    ik = "MQTOSJVFKKJCRP-BICOPXKESA-N"  # MC-0088 (Azithromycin, 124 atoms)
    with np.load(relaxed_dir / f"{ik}.npz", allow_pickle=False) as d:
        mol = Chem.Mol(bytes(d["mol_bin"]))
        c_wat_all = np.asarray(d["coords_relaxed_water"], dtype=np.float64)
        c_mem_all = np.asarray(d["coords_relaxed_membrane"], dtype=np.float64)

    desc_w = compute_conformer_3d_descriptors(mol, c_wat_all)
    desc_m = compute_conformer_3d_descriptors(mol, c_mem_all)
    iw = int(np.argmax(desc_w["3d_psa"]))   # open aqueous state (3D-PSA=171.4, 0 IMHBs)
    im = int(np.argmin(desc_m["3d_psa"]))   # closed membrane state (3D-PSA=65.2, 3 IMHBs)

    heavy_idx = np.array([a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1], dtype=np.int64)
    c_open = c_wat_all[iw] - np.mean(c_wat_all[iw][heavy_idx], axis=0, keepdims=True)
    c_closed_raw = c_mem_all[im]
    c_closed = _kabsch_align(c_closed_raw, c_open, heavy_idx)

    # Rotate so the macrocycle plane views cleanly with z as vertical membrane normal
    # Keep z as membrane normal (vertical axis in 3D view)
    # Run AIMNet2 & IMM1 slab on both endpoints
    wrapper = AIMNet2TorchWrapper(device="cpu", auto_download=True)
    nums = [a.GetAtomicNum() for a in mol.GetAtoms()]
    _, q_both, _ = wrapper.evaluate_batch(np.stack([c_open, c_closed], axis=0), nums, charges=0.0)
    esp_open = compute_qm_esp_descriptors(c_open, q_both[0], nums, points_per_atom=16)
    esp_closed = compute_qm_esp_descriptors(c_closed, q_both[1], nums, points_per_atom=16)

    slab_open = extract_membrane_slab_features(mol, c_open[None, :, :], charges_water=q_both[0:1], n_orientations=64)
    slab_closed = extract_membrane_slab_features(mol, c_closed[None, :, :], charges_water=q_both[1:2], n_orientations=64)
    z_grid = slab_open.z_grid_A
    dg_open = slab_open.dG_profile_water_confs[0]
    dg_closed = slab_closed.dG_profile_water_confs[0]

    # Identify bonds & polar atoms & closed-state IMHBs for visualization
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    heavy_bonds = [(i, j) for i, j in bonds if nums[i] > 1 and nums[j] > 1]
    polar_h_bonds = [
        (i, j)
        for i, j in bonds
        if (nums[i] == 1 and nums[j] in (7, 8)) or (nums[j] == 1 and nums[i] in (7, 8))
    ]
    polar_heavy = np.array([i for i, z in enumerate(nums) if z in (7, 8)], dtype=np.int64)
    apolar_heavy = np.array([i for i, z in enumerate(nums) if z == 6], dtype=np.int64)
    polar_h = np.array(
        [
            a.GetIdx()
            for a in mol.GetAtoms()
            if a.GetAtomicNum() == 1 and a.GetNeighbors() and a.GetNeighbors()[0].GetAtomicNum() in (7, 8)
        ],
        dtype=np.int64,
    )

    # Detect closed-state IMHBs (H..A <= 2.6 A, >= 4 bonds apart)
    dist_mat = Chem.GetDistanceMatrix(mol)
    imhb_pairs: List[Tuple[int, int]] = []
    for h_idx in polar_h:
        for a_idx in polar_heavy:
            if dist_mat[int(h_idx), int(a_idx)] >= 4:
                d_ha = float(np.linalg.norm(c_closed[int(h_idx)] - c_closed[int(a_idx)]))
                if d_ha <= 2.65:
                    imhb_pairs.append((int(h_idx), int(a_idx)))

    # Keyframe interpolation: 56 frames total (~4.7s @ 12 fps)
    # 0..15: pause/hover in Bulk Water -> move to Interface (z=20 -> 12), open conformer
    # 16..39: chameleonic transition Interface -> Core (z=12 -> 0), open -> closed morph + IMHB formation
    # 40..49: hold inside Hydrocarbon Core (z=0) highlighting 3 closed IMHBs & -106 A^2 3D-PSA collapse
    # 50..55: gentle return toward exit
    n_frames = 38
    frames: List[Image.Image] = []
    fig = plt.figure(figsize=(9.0, 4.4), dpi=100, facecolor=COL_BG)

    for f_idx in range(n_frames):
        fig.clf()
        gs = GridSpec(2, 2, figure=fig, width_ratios=[1.12, 1.0], height_ratios=[1.22, 0.98], left=0.04, right=0.97, top=0.84, bottom=0.10, wspace=0.27, hspace=0.50)

        if f_idx < 10:
            u = _ease(f_idx / 9.0)
            z_cur = 20.0 - 8.0 * u
            morph = 0.08 * u
            stage_label = "1. Bulk Water -> Headgroup Interface (Open State)"
        elif f_idx < 28:
            u = _ease((f_idx - 10) / 17.0)
            z_cur = 12.0 * (1.0 - u)
            morph = 0.08 + 0.92 * u
            stage_label = "2. Chameleonic Insertion: IMHB Closure -> Core"
        else:
            z_cur = 0.0
            morph = 1.0
            stage_label = "3. Membrane Core Permeation (3 IMHBs Shielded)"

        coords_cur = (1.0 - morph) * c_open + morph * c_closed
        # Translate z vertically so molecule sits at z_cur inside the bilayer diagram
        coords_disp = coords_cur.copy()
        coords_disp[:, 2] += z_cur

        # Live interpolated / evaluated metrics
        psa_cur = (1.0 - morph) * float(desc_w["3d_psa"][iw]) + morph * float(desc_m["3d_psa"][im])
        imhb_cur = (1.0 - morph) * float(desc_w["n_imhb"][iw]) + morph * float(desc_m["n_imhb"][im])
        pi_cur = (1.0 - morph) * esp_open["qm_esp_pi"] + morph * esp_closed["qm_esp_pi"]
        dg_cur = float(np.interp(z_cur, z_grid, (1.0 - morph) * dg_open + morph * dg_closed))

        fig.suptitle(
            "Chameleonic Membrane Translocation: Azithromycin (MC-0088, OpenMM + AIMNet2 + IMM1)",
            fontsize=9.6,
            fontweight="bold",
            color=COL_TEXT,
            y=0.965,
        )
        fig.text(0.5, 0.902, stage_label, ha="center", fontsize=8.5, color=COL_NAVY, fontweight="bold")

        # --- Left Panel: 3D Bilayer + Macrocycle Morph ---
        ax3 = fig.add_subplot(gs[:, 0], projection="3d", facecolor=COL_BG)
        # Draw translucent bilayer zone planes at z = +15, +10, -10
        xx, yy = np.meshgrid([-11, 11], [-11, 11])
        ax3.plot_surface(xx, yy, np.full_like(xx, 15.0), alpha=0.10, color="#38BDF8", shade=False)
        ax3.plot_surface(xx, yy, np.full_like(xx, 10.0), alpha=0.14, color="#F59E0B", shade=False)
        ax3.plot_surface(xx, yy, np.full_like(xx, -10.0), alpha=0.10, color="#F59E0B", shade=False)

        # Clean 2D-projected zone annotations inside left edge of 3D panel
        ax3.text2D(0.03, 0.87, "Bulk Water (|z|>15 A)", transform=ax3.transAxes, fontsize=7.0, color=COL_BLUE, fontweight="bold")
        ax3.text2D(0.03, 0.65, "Headgroup (10-15 A)", transform=ax3.transAxes, fontsize=7.0, color="#B45309", fontweight="bold")
        ax3.text2D(0.03, 0.25, "Hydrocarbon Core (|z|<=10 A)", transform=ax3.transAxes, fontsize=7.0, color=COL_SLATE, fontweight="bold")

        # Heavy bonds + polar H bonds
        segs = [[coords_disp[i], coords_disp[j]] for i, j in heavy_bonds]
        ax3.add_collection3d(Line3DCollection(segs, colors="#334155", linewidths=1.5, alpha=0.85))
        h_segs = [[coords_disp[i], coords_disp[j]] for i, j in polar_h_bonds]
        ax3.add_collection3d(Line3DCollection(h_segs, colors=COL_SLATE, linewidths=1.0, alpha=0.65))

        # Atoms
        ax3.scatter(coords_disp[apolar_heavy, 0], coords_disp[apolar_heavy, 1], coords_disp[apolar_heavy, 2], s=18, color="#334155", alpha=0.85, depthshade=True)
        for p_idx in polar_heavy:
            c_col = COL_RED if nums[p_idx] == 8 else COL_BLUE
            ax3.scatter([coords_disp[p_idx, 0]], [coords_disp[p_idx, 1]], [coords_disp[p_idx, 2]], s=34, color=c_col, edgecolor="white", linewidth=0.5, depthshade=True)
        ax3.scatter(coords_disp[polar_h, 0], coords_disp[polar_h, 1], coords_disp[polar_h, 2], s=16, color="#F8FAFC", edgecolor=COL_RED, linewidth=0.7)

        # Highlight forming IMHBs in emerald green once morph > 0.35
        if morph > 0.35 and imhb_pairs:
            imhb_segs = [[coords_disp[h], coords_disp[a]] for h, a in imhb_pairs]
            ax3.add_collection3d(
                Line3DCollection(imhb_segs, colors=COL_GREEN, linewidths=2.4, linestyles="dashed", alpha=min(1.0, (morph - 0.35) / 0.45))
            )

        ax3.set_xlim(-11, 11)
        ax3.set_ylim(-11, 11)
        ax3.set_zlim(-11, 27)
        ax3.view_init(elev=11, azim=28 + 0.5 * f_idx)
        ax3.set_xticks([])
        ax3.set_yticks([])
        ax3.set_zticks([-10, 0, 10, 15, 25])
        ax3.tick_params(axis="z", labelsize=7)
        ax3.set_zlabel("z (A)", fontsize=7.5, labelpad=1)
        ax3.set_title(f"z = {z_cur:+.1f} A | 3D-PSA = {psa_cur:.1f} A²", fontsize=8.8, fontweight="bold", color=COL_TEXT, pad=2)

        # --- Top Right: IMM1 Membrane Slab G(z) Profile ---
        ax_g = fig.add_subplot(gs[0, 1], facecolor=COL_PANEL)
        ax_g.axvspan(0, 10, color="#E2E8F0", alpha=0.55)
        ax_g.axvspan(10, 15, color="#FEF3C7", alpha=0.70)
        ax_g.axvspan(15, 25, color="#E0F2FE", alpha=0.55)
        ax_g.plot(z_grid, dg_open, "--", color=COL_RED, linewidth=1.6, label="Open Aqueous (171 A²)")
        ax_g.plot(z_grid, dg_closed, "-", color=COL_GREEN, linewidth=2.0, label="Closed IMHB (65 A²)")
        ax_g.scatter([z_cur], [dg_cur], s=70, color=COL_NAVY, edgecolor="white", linewidth=1.2, zorder=6)
        ax_g.axhline(0.0, color=COL_MUTED, linewidth=0.7, linestyle=":")
        ax_g.set_xlim(25, 0)
        ax_g.set_ylim(min(float(np.min(dg_closed)), -6.0) - 0.8, max(float(np.max(dg_open)), 5.0) + 1.0)
        ax_g.set_xlabel("Bilayer Depth z (A): Water -> Interface -> Core", fontsize=7.8, color=COL_TEXT)
        ax_g.set_ylabel("ΔG(z) (kcal/mol)", fontsize=7.8, color=COL_TEXT)
        ax_g.set_title("3-Zone IMM1 Slab Free-Energy Profile", fontsize=8.6, fontweight="bold", color=COL_TEXT)
        ax_g.tick_params(labelsize=7.5)
        ax_g.legend(loc="upper left", fontsize=7.0, framealpha=0.92)

        # --- Bottom Right: Live Chameleonic Telemetry Bars ---
        ax_b = fig.add_subplot(gs[1, 1], facecolor=COL_PANEL)
        labels = ["3D-PSA\n(A² / 180)", "QM-ESP Π\n(kcal/mol·e / 12)", "IMHBs\n(count / 3)"]
        vals = [psa_cur / 180.0, pi_cur / 12.0, imhb_cur / 3.0]
        raw_texts = [f"{psa_cur:.1f} A²", f"{pi_cur:.2f}", f"{imhb_cur:.1f} / 3"]
        bar_cols = [COL_BLUE, COL_PURPLE, COL_GREEN]
        yp = np.arange(3)
        ax_b.barh(yp, vals, height=0.55, color=bar_cols, alpha=0.88)
        for idx, (v, txt) in enumerate(zip(vals, raw_texts)):
            ax_b.text(min(v + 0.03, 1.02), idx, txt, va="center", fontsize=8.0, fontweight="bold", color=COL_TEXT)
        ax_b.set_yticks(yp)
        ax_b.set_yticklabels(labels, fontsize=7.6)
        ax_b.set_xlim(0.0, 1.25)
        ax_b.set_xticks([0.0, 0.5, 1.0])
        ax_b.set_xticklabels(["0", "50%", "100%"], fontsize=7.2)
        ax_b.set_title("Live Chameleonic & QM-ESP State", fontsize=8.6, fontweight="bold", color=COL_TEXT)
        ax_b.grid(True, axis="x", linestyle=":", alpha=0.6, color=COL_GRID)

        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape((h, w, 4))
        frames.append(Image.fromarray(buf[:, :, :3], mode="RGB"))

    plt.close(fig)

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    # Adaptive palette quantization (64 colors) to stay cleanly under 0.9 MB
    quantized = [fr.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for fr in frames]
    durations = [int(round(1000.0 / 12.0))] * len(quantized)
    durations[-1] = 1100
    quantized[0].save(
        out_gif,
        save_all=True,
        append_images=quantized[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    size_kb = out_gif.stat().st_size / 1024.0
    print(f"Saved GIF: {out_gif} ({size_kb:.1f} KB, {len(quantized)} frames, {quantized[0].size})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate permeability dashboard PNG & chameleonicity GIF.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--relaxed-dir", type=Path, default=DEFAULT_RELAXED_DIR)
    args = parser.parse_args()

    generate_pareto_dashboard(args.data_dir, MEDIA_DIR / "permeability_pareto_dashboard.png")
    generate_chameleonicity_gif(args.relaxed_dir, MEDIA_DIR / "macrocycle_chameleonicity_permeability.gif")


if __name__ == "__main__":
    main()
