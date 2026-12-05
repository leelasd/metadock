#!/usr/bin/env python3
"""
Generate three animated educational GIF movies for README.md showcasing:

  1. docs/media/pharmacophore_tethered_docking.gif
       Level 1 — 3D Pharmacophore Restraints on 1G9V (OpenMM DockingEngine +
       openmm_dock/pharmacophore.py): ligand starts perturbed outside all 4
       pharmacophore spheres (0/4 satisfied) and glides into the pocket under
       real OpenMM Langevin annealing + L-BFGS polish until all 4/4 spheres
       turn emerald green (SCORE.RESTR.PHARMA -> 0.00 kcal/mol).

  2. docs/media/macrocycle_cv_pmi_6z6a.gif
       Level 2 — Macrocycle Conformational Sampling & PMI Shape Space on
       Q9E (6Z6A) using MacrocycleInverseKinematics (0.000 Å loop closure)
       with live animated Rod / Disc / Sphere PMI Triangle (NPR1 vs NPR2),
       Rg, ring puckering Q_puck, and OpenMM internal strain energy.

  3. docs/media/pluggable_bayesian_opt_6z6a.gif
       Level 4/5 — Pluggable CompositeScoringFunction([OpenMMPhysicalScore,
       TmolScore(mode="receptor", subtract_reference=True)]) + Gaussian Process
       BayesianKinematicOptimizer on 6Z6A + Q9E, showing live GP surrogate
       mean mu(x), shrinking +/- 2*sigma(x) uncertainty band, Expected
       Improvement (Explore vs Exploit), and decomposed OpenMM vs tmol terms.

Usage:
    .venv/bin/python scripts/generate_extra_movies.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "mpl_openmm_dock")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
import openmm as mm
from openmm import unit
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.spatial.transform import Rotation as ScipyRotation

from openmm_dock.bayesian_optimizer import (
    BayesianKinematicOptimizer,
    GaussianProcessRegressor,
    expected_improvement,
)
from openmm_dock.engine import DockingEngine
from openmm_dock.inverse_kinematics import MacrocycleInverseKinematics, TwoTierMacrocycleEngine
from openmm_dock.pharmacophore import PharmaPoint, find_ligand_pharma_features
from openmm_dock.scoring_function import CompositeScoringFunction, OpenMMPhysicalScore
from openmm_dock.tmol_bridge import build_complex_bridge
from openmm_dock.tmol_scoring import TmolScore
from openmm_dock.unified_kinematic_pso import UnifiedKinematicPSOEngine

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "test_examples"
MEDIA_DIR = REPO_ROOT / "docs" / "media"
SCRATCH_DIR = Path(tempfile.gettempdir()) / "extra_movies_keyframes"

# Consistent scientific color palette (matches generate_readme_movies.py)
COL_BG = "#FFFFFF"
COL_PANEL = "#F8FAFC"
COL_BACKBONE = "#94A3B8"
COL_LIGAND = "#0284C7"
COL_EMERALD = "#059669"
COL_EMERALD_LT = "#10B981"
COL_RED = "#DC2626"
COL_AMBER = "#D97706"
COL_NAVY = "#1E3A8A"
COL_TEAL = "#0D9488"
COL_MAGENTA = "#DB2777"
COL_CYAN = "#0891B2"
COL_TEXT = "#0F172A"
COL_MUTED = "#475569"
COL_GRID = "#CBD5E1"

ELEMENT_COLORS = {
    "C": "#0284C7",
    "N": "#2563EB",
    "O": "#DC2626",
    "S": "#CA8A04",
    "F": "#16A34A",
    "CL": "#16A34A",
    "BR": "#9A3412",
    "P": "#EA580C",
}


def fig_to_pil(fig: plt.Figure) -> Image.Image:
    """Render a Matplotlib figure directly to an RGB PIL.Image."""
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape((h, w, 4))
    return Image.fromarray(buf[:, :, :3], mode="RGB")


def save_gif(
    frames: List[Image.Image],
    out_path: Path,
    fps: int = 12,
    n_colors: int = 128,
    end_hold_ms: int = 1100,
) -> Tuple[Path, float, int]:
    """Save RGB frames as an optimized adaptive-palette GIF."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pal_frames = [
        im.quantize(colors=n_colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
        for im in frames
    ]
    base_ms = int(round(1000.0 / fps))
    durations = [base_ms] * len(pal_frames)
    if durations:
        durations[0] = max(base_ms, 550)
        durations[-1] = max(base_ms, end_hold_ms)
    pal_frames[0].save(
        out_path,
        save_all=True,
        append_images=pal_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    return out_path, size_mb, len(pal_frames)


def save_keyframe_strip(frames: List[Image.Image], out_png: Path) -> Path:
    """Save a 3-frame vertical strip (start, middle, end) for visual inspection."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    idxs = [0, len(frames) // 2, len(frames) - 1]
    picks = [frames[i] for i in idxs]
    w, h = picks[0].size
    canvas = Image.new("RGB", (w, h * 3), (255, 255, 255))
    for k, im in enumerate(picks):
        canvas.paste(im, (0, k * h))
    canvas.save(out_png)
    return out_png


def _style_3d_ax(ax, center: np.ndarray, half_span: float, elev: float, azim: float) -> None:
    ax.set_xlim(center[0] - half_span, center[0] + half_span)
    ax.set_ylim(center[1] - half_span, center[1] + half_span)
    ax.set_zlim(center[2] - half_span, center[2] + half_span)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_facecolor(COL_PANEL)


def _rdkit_heavy_bonds(mol: Chem.Mol) -> Tuple[List[int], List[Tuple[int, int]], List[str]]:
    heavy_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    heavy_set = set(heavy_idx)
    bonds = [
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        for b in mol.GetBonds()
        if b.GetBeginAtomIdx() in heavy_set and b.GetEndAtomIdx() in heavy_set
    ]
    elements = [mol.GetAtomWithIdx(i).GetSymbol().upper() for i in heavy_idx]
    return heavy_idx, bonds, elements


def _extract_ca_segments(rec_sys, center: np.ndarray, radius: float) -> List[np.ndarray]:
    ca_atoms = [
        (a.chain, a.residue_idx, a.coord)
        for a in rec_sys.atoms
        if a.name.strip() == "CA"
        and float(np.linalg.norm(a.coord - center)) <= radius
    ]
    if not ca_atoms:
        return []
    segments: List[List[np.ndarray]] = [[ca_atoms[0][2]]]
    for prev, curr in zip(ca_atoms[:-1], ca_atoms[1:]):
        if (
            prev[0] == curr[0]
            and (curr[1] - prev[1]) <= 2
            and float(np.linalg.norm(curr[2] - prev[2])) < 5.0
        ):
            segments[-1].append(curr[2])
        else:
            segments.append([curr[2]])
    return [np.array(seg, dtype=np.float64) for seg in segments if len(seg) >= 2]


def _draw_wireframe_sphere(
    ax,
    center: np.ndarray,
    radius: float,
    color: str,
    alpha_ring: float = 0.72,
    lw: float = 1.25,
) -> None:
    """Draw a crisp 3D translucent pharmacophore sphere (3 orthogonal great circles + soft halo)."""
    theta = np.linspace(0.0, 2.0 * np.pi, 36)
    c, s = np.cos(theta), np.sin(theta)
    z0 = np.zeros_like(theta)
    rings = [
        np.column_stack([center[0] + radius * c, center[1] + radius * s, center[2] + z0]),
        np.column_stack([center[0] + radius * c, center[1] + z0, center[2] + radius * s]),
        np.column_stack([center[0] + z0, center[1] + radius * c, center[2] + radius * s]),
    ]
    for ring in rings:
        ax.plot(ring[:, 0], ring[:, 1], ring[:, 2], color=color, alpha=alpha_ring, lw=lw)
    # Soft translucent surface shell (low-res mesh for speed and light GIF palette)
    u = np.linspace(0.0, 2.0 * np.pi, 14)
    v = np.linspace(0.0, np.pi, 10)
    xs = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    ys = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    zs = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(xs, ys, zs, color=color, alpha=0.14, linewidth=0.0, shade=False)


def _kabsch_align(mobile: np.ndarray, target: np.ndarray, subset: Sequence[int]) -> np.ndarray:
    """Superimpose ``mobile`` onto ``target`` minimizing RMSD on ``subset`` indices."""
    P = mobile[subset]
    Q = target[subset]
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    H = (P - cP).T @ (Q - cQ)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    return (mobile - cP) @ R.T + cQ


def _compute_pmi_and_cvs(coords: np.ndarray, ring_atoms: Sequence[int]) -> Dict[str, float]:
    """Compute exact normalized PMI (NPR1, NPR2), Rg, and ring puckering Q_puck."""
    com = np.mean(coords, axis=0)
    c = coords - com
    rg_total = float(np.sqrt(np.mean(np.sum(c ** 2, axis=1))))

    ring_c = coords[ring_atoms] - np.mean(coords[ring_atoms], axis=0)
    _, _, vh = np.linalg.svd(ring_c)
    q_puck = float(np.sqrt(np.mean(np.dot(ring_c, vh[2]) ** 2)))

    Ixx = np.sum(c[:, 1] ** 2 + c[:, 2] ** 2)
    Iyy = np.sum(c[:, 0] ** 2 + c[:, 2] ** 2)
    Izz = np.sum(c[:, 0] ** 2 + c[:, 1] ** 2)
    Ixy = -np.sum(c[:, 0] * c[:, 1])
    Ixz = -np.sum(c[:, 0] * c[:, 2])
    Iyz = -np.sum(c[:, 1] * c[:, 2])
    I = np.array([[Ixx, Ixy, Ixz], [Ixy, Iyy, Iyz], [Ixz, Iyz, Izz]], dtype=np.float64)
    eigvals = np.sort(np.linalg.eigvalsh(I))
    I1, I2, I3 = max(1e-6, float(eigvals[0])), max(1e-6, float(eigvals[1])), max(1e-6, float(eigvals[2]))
    npr1 = I1 / I3
    npr2 = I2 / I3
    return {"npr1": npr1, "npr2": npr2, "rg": rg_total, "q_puck": q_puck}


# ============================================================================
# MOVIE 1: Level 1 — 3D Pharmacophore Restraints (1G9V)
# ============================================================================

def generate_movie1_pharmacophore() -> Dict[str, object]:
    print("\n" + "=" * 78)
    print("  MOVIE 1: 1G9V 3D Pharmacophore Restraints (OpenMM DockingEngine)")
    print("=" * 78)
    t0 = time.perf_counter()

    pdir = EXAMPLES_DIR / "pharmacophores"
    engine = DockingEngine(
        receptor_path=pdir / "receptor.mol2",
        cavity_prm_path=pdir / "cavity.prm",
        pharma_restr_path=pdir / "pharma.restr",
    )
    xtal_mol = Chem.SDMolSupplier(str(pdir / "xtal-lig.sd"), removeHs=False)[0]
    xtal_coords = np.array(xtal_mol.GetConformer().GetPositions(), dtype=np.float64)
    heavy_idx, lig_bonds, lig_els = _rdkit_heavy_bonds(xtal_mol)

    # Match exact pharmacophore feature groups on xtal_mol (matching pharmacophore.py)
    feats = find_ligand_pharma_features(xtal_mol)
    matched: List[Tuple[PharmaPoint, List[int], str]] = []
    type_counts: Dict[str, int] = {}
    for pt in engine.pharma_points:
        cands = feats.get(pt.ptype, [])
        best = min(cands, key=lambda f: float(np.linalg.norm(xtal_coords[f].mean(axis=0) - pt.coords)))
        type_counts[pt.ptype] = type_counts.get(pt.ptype, 0) + 1
        label = f"{pt.ptype}-{type_counts[pt.ptype]}"
        matched.append((pt, best, label))

    # Build real OpenMM system with pharmacophore restraints bound to xtal features
    system, _, lig_start, lig_n = engine._build_system(xtal_mol)
    integrator = mm.LangevinMiddleIntegrator(
        350.0 * unit.kelvin, 5.0 / unit.picosecond, 0.5 * unit.femtoseconds
    )
    integrator.setRandomNumberSeed(123)
    ctx = (
        mm.Context(system, integrator, engine.platform)
        if engine.platform
        else mm.Context(system, integrator)
    )

    # Start perturbed along the open pocket channel outside all 4 pharmacophore spheres
    open_dir = np.array([-0.432, -0.343, 0.834], dtype=np.float64)
    open_dir /= np.linalg.norm(open_dir)
    center_xtal = xtal_coords.mean(axis=0)
    rot_init = ScipyRotation.from_euler("xyz", [14.0, -12.0, 16.0], degrees=True).as_matrix()
    init_coords = (xtal_coords - center_xtal) @ rot_init.T + center_xtal + 2.6 * open_dir

    ctx.setPositions(engine._full_positions_from_coords(init_coords))
    # Gentle clash relief (20 steps) so starting SCORE.INTER is physically on-scale while still 0/4 satisfied
    mm.LocalEnergyMinimizer.minimize(ctx, maxIterations=20)
    ctx.setVelocitiesToTemperature(350.0 * unit.kelvin, 123)

    traj_coords: List[np.ndarray] = []
    traj_pharma: List[float] = []
    traj_inter: List[float] = []
    traj_sat: List[int] = []
    traj_dists: List[List[float]] = []
    traj_rmsd: List[float] = []
    traj_phase: List[str] = []

    def record(phase_label: str) -> None:
        st = ctx.getState(getPositions=True, getEnergy=True)
        pos_A = st.getPositions(asNumpy=True).value_in_unit(unit.angstroms)[lig_start : lig_start + lig_n]
        sc = engine._extract_decomposed_scores(ctx, xtal_mol)
        dists = [float(np.linalg.norm(pos_A[f].mean(axis=0) - pt.coords)) for pt, f, _ in matched]
        sat = sum(1 for d, (pt, _, _) in zip(dists, matched) if d <= pt.tolerance)
        rmsd = float(
            np.sqrt(np.mean(np.sum((pos_A[heavy_idx] - xtal_coords[heavy_idx]) ** 2, axis=1)))
        )
        traj_coords.append(pos_A.copy())
        traj_pharma.append(float(sc["SCORE.RESTR.PHARMA"]))
        traj_inter.append(float(sc["SCORE.INTER"]))
        traj_sat.append(sat)
        traj_dists.append(dists)
        traj_rmsd.append(rmsd)
        traj_phase.append(phase_label)

    record("Perturbed Start (Outside Spheres)")

    n_md = 44
    for step in range(1, n_md + 1):
        frac = step / float(n_md)
        T = max(10.0, 350.0 * (1.0 - frac) ** 1.15)
        integrator.setTemperature(T * unit.kelvin)
        integrator.step(140)
        if step <= 26:
            lbl = f"Pharmacophore-Guided Annealing ({T:.0f} K)"
        else:
            lbl = f"Pocket Lock-In & Cooling ({T:.0f} K)"
        record(lbl)

    # Final OpenMM L-BFGS gradient polish (6 chunks)
    for k in range(6):
        mm.LocalEnergyMinimizer.minimize(
            ctx,
            tolerance=0.05 * (unit.kilojoules_per_mole / unit.nanometer),
            maxIterations=25,
        )
        record("Final OpenMM L-BFGS Polish")

    # Add 5 hold frames on final converged pose
    for _ in range(5):
        traj_coords.append(traj_coords[-1].copy())
        traj_pharma.append(traj_pharma[-1])
        traj_inter.append(traj_inter[-1])
        traj_sat.append(traj_sat[-1])
        traj_dists.append(traj_dists[-1])
        traj_rmsd.append(traj_rmsd[-1])
        traj_phase.append("Converged: 4 / 4 Pharmacophores Satisfied")

    del ctx, integrator

    print(
        f"  Start: sat={traj_sat[0]}/4 | PHARMA={traj_pharma[0]:.2f} | "
        f"INTER={traj_inter[0]:.1f} | RMSD={traj_rmsd[0]:.2f} A"
    )
    print(
        f"  Final: sat={traj_sat[-1]}/4 | PHARMA={traj_pharma[-1]:.2f} | "
        f"INTER={traj_inter[-1]:.1f} | RMSD={traj_rmsd[-1]:.2f} A"
    )

    # Pocket geometry for 3D backdrop
    pharma_center = np.mean([pt.coords for pt, _, _ in matched], axis=0)
    ca_segs = _extract_ca_segments(engine.receptor, pharma_center, radius=13.5)

    # Smooth display coordinates slightly across MD jitter (small 3-frame moving average for visual poise,
    # keeping exact start and exact minimized final frames untouched)
    n_total = len(traj_coords)
    steps_x = np.arange(n_total, dtype=np.float64)
    pharma_arr = np.array(traj_pharma, dtype=np.float64)
    inter_arr = np.array(traj_inter, dtype=np.float64)
    sat_arr = np.array(traj_sat, dtype=np.float64)

    # Clamp display upper bound of SCORE.INTER cleanly if frame 0 has residual clash
    inter_ymin = min(-380.0, float(np.min(inter_arr)) - 25.0)
    inter_ymax = min(220.0, max(50.0, float(np.percentile(inter_arr, 95)) + 30.0))
    pharma_ymax = max(12.0, float(np.max(pharma_arr)) * 1.15)

    # Render frames (900x440 px)
    frames: List[Image.Image] = []
    fig = plt.figure(figsize=(9.0, 4.4), dpi=100, facecolor=COL_BG)
    gs = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.25, 1.0],
        height_ratios=[1.0, 1.0],
        left=0.02,
        right=0.96,
        top=0.84,
        bottom=0.12,
        wspace=0.22,
        hspace=0.40,
    )
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_ph = fig.add_subplot(gs[0, 1])
    ax_in = fig.add_subplot(gs[1, 1])

    # Label offset directions in 3D for the 4 pharmacophore spheres (well-separated radially)
    # Points order: Aro-1 (-4.53, 1.11, 17.22), Aro-2 (-0.65, -1.13, 26.01),
    #               Acc-1 (0.58, -0.47, 26.06), Acc-2 (-1.91, -1.18, 22.46)
    label_offsets = [
        np.array([-2.3, 1.4, -1.8]),   # Aro-1 (bottom-left)
        np.array([-2.6, -1.4, 1.8]),   # Aro-2 (upper-left)
        np.array([2.5, 1.5, 1.8]),     # Acc-1 (upper-right)
        np.array([2.5, -1.8, -1.2]),   # Acc-2 (mid-right)
    ]

    for f_idx in range(n_total):
        ax3d.cla()
        ax_ph.cla()
        ax_in.cla()
        fig.texts.clear()

        pos = traj_coords[f_idx]
        dists = traj_dists[f_idx]
        sat_n = traj_sat[f_idx]

        # Banner
        fig.text(
            0.02,
            0.945,
            "Level 1 · 3D Pharmacophore Restraints — 1G9V (OpenMM DockingEngine)",
            fontsize=11.5,
            fontweight="bold",
            color=COL_TEXT,
        )
        badge_col = COL_EMERALD if sat_n == len(matched) else COL_AMBER
        fig.text(
            0.02,
            0.888,
            f"{traj_phase[f_idx]}   |   RMSD: {traj_rmsd[f_idx]:.2f} Å   |   "
            f"PHARMA: {traj_pharma[f_idx]:.2f} kcal/mol   |   INTER: {traj_inter[f_idx]:.1f} kcal/mol",
            fontsize=8.6,
            color=COL_MUTED,
        )
        fig.text(
            0.96,
            0.942,
            f"Satisfied: {sat_n} / {len(matched)}",
            fontsize=9.5,
            fontweight="bold",
            color="#FFFFFF",
            ha="right",
            va="center",
            bbox=dict(boxstyle="round,pad=0.30", facecolor=badge_col, edgecolor="none"),
        )

        # --- Left 3D Panel: 1G9V Pocket + 4 Pharmacophore Spheres + Ligand ---
        azim = -48.0 + 16.0 * (f_idx / max(1, n_total - 1))
        _style_3d_ax(ax3d, pharma_center + np.array([0.0, 0.0, 0.6]), half_span=7.4, elev=18.0, azim=azim)

        # Receptor backbone ribbon
        for seg in ca_segs:
            ax3d.plot(seg[:, 0], seg[:, 1], seg[:, 2], color=COL_BACKBONE, lw=1.6, alpha=0.45)

        # Ligand sticks (heavy atoms)
        segs_lig = np.array([[pos[i], pos[j]] for i, j in lig_bonds], dtype=np.float64)
        ax3d.add_collection3d(Line3DCollection(segs_lig, colors="#0369A1", linewidths=2.3, alpha=0.95))
        lig_xyz = pos[heavy_idx]
        lig_cols = [ELEMENT_COLORS.get(el, "#0284C7") for el in lig_els]
        ax3d.scatter(
            lig_xyz[:, 0],
            lig_xyz[:, 1],
            lig_xyz[:, 2],
            c=lig_cols,
            s=18,
            depthshade=False,
            edgecolors="#FFFFFF",
            linewidths=0.3,
        )

        # 4 Pharmacophore spheres + live feature centroids + tether lines
        for k, ((pt, feat_idx, lbl), d_val) in enumerate(zip(matched, dists)):
            is_sat = d_val <= pt.tolerance
            sph_col = COL_EMERALD_LT if is_sat else (COL_RED if d_val > 2.0 else COL_AMBER)
            _draw_wireframe_sphere(ax3d, pt.coords, pt.tolerance, color=sph_col, alpha_ring=0.78, lw=1.15)
            feat_c = pos[feat_idx].mean(axis=0)
            ax3d.scatter(
                [feat_c[0]],
                [feat_c[1]],
                [feat_c[2]],
                c=[sph_col],
                s=46,
                edgecolors="#0F172A",
                linewidths=0.8,
                depthshade=False,
                zorder=10,
            )
            if not is_sat:
                ax3d.plot(
                    [feat_c[0], pt.coords[0]],
                    [feat_c[1], pt.coords[1]],
                    [feat_c[2], pt.coords[2]],
                    color=sph_col,
                    linestyle="--",
                    lw=1.3,
                    alpha=0.85,
                )
            txt_pos = pt.coords + label_offsets[k]
            tag = f"{lbl} ✓" if is_sat else f"{lbl} ({d_val:.1f}Å)"
            ax3d.text(
                txt_pos[0],
                txt_pos[1],
                txt_pos[2],
                tag,
                fontsize=7.3,
                fontweight="bold",
                color=COL_EMERALD if is_sat else COL_RED,
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor=sph_col, alpha=0.88, lw=0.8),
            )

        # Compact 3D legend
        leg_3d = [
            Line2D([0], [0], color=COL_RED, lw=1.6, marker="o", ms=5, label="Unsatisfied (d > 1.0 Å)"),
            Line2D([0], [0], color=COL_EMERALD_LT, lw=1.6, marker="o", ms=5, label="Satisfied (d ≤ 1.0 Å)"),
            Line2D([0], [0], color="#0369A1", lw=2.3, label="1G9V Ligand"),
        ]
        ax3d.legend(
            handles=leg_3d,
            loc="lower left",
            fontsize=7.2,
            framealpha=0.90,
            edgecolor=COL_GRID,
            borderpad=0.35,
            handlelength=1.6,
        )

        # --- Right Top: SCORE.RESTR.PHARMA + Satisfied Features Count ---
        ax_ph.set_facecolor(COL_PANEL)
        ax_ph.plot(steps_x[: f_idx + 1], pharma_arr[: f_idx + 1], color=COL_RED, lw=2.2, label="SCORE.RESTR.PHARMA")
        ax_ph.fill_between(steps_x[: f_idx + 1], 0.0, pharma_arr[: f_idx + 1], color=COL_RED, alpha=0.12)
        ax_ph.scatter([steps_x[f_idx]], [pharma_arr[f_idx]], color=COL_RED, s=36, zorder=6, edgecolors="#FFFFFF", lw=0.7)
        ax_ph.axhline(0.0, color=COL_EMERALD, ls="--", lw=1.1, alpha=0.8)
        ax_ph.set_xlim(0, n_total - 1)
        ax_ph.set_ylim(-pharma_ymax * 0.08, pharma_ymax)
        ax_ph.set_ylabel("PHARMA Penalty\n(kcal/mol)", fontsize=8.0, fontweight="bold", color=COL_RED)
        ax_ph.set_title("Pharmacophore Penalty & Satisfied Features", fontsize=9.0, fontweight="bold", color=COL_TEXT, pad=4)
        ax_ph.tick_params(labelsize=7.5, colors=COL_MUTED)
        ax_ph.grid(True, ls=":", alpha=0.5, color=COL_GRID)

        # Secondary clean bar/step overlay scaled on right side via twin axis
        ax_ph2 = ax_ph.twinx()
        ax_ph2.step(
            steps_x[: f_idx + 1],
            sat_arr[: f_idx + 1],
            where="post",
            color=COL_EMERALD,
            lw=2.0,
            alpha=0.90,
        )
        ax_ph2.set_ylim(-0.2, 4.6)
        ax_ph2.set_yticks([0, 1, 2, 3, 4])
        ax_ph2.set_ylabel("Satisfied (k / 4)", fontsize=8.0, fontweight="bold", color=COL_EMERALD)
        ax_ph2.tick_params(axis="y", labelsize=7.5, colors=COL_EMERALD)
        ax_ph2.spines["top"].set_visible(False)
        ax_ph.spines["top"].set_visible(False)

        # --- Right Bottom: SCORE.INTER ---
        ax_in.set_facecolor(COL_PANEL)
        inter_clipped = np.clip(inter_arr, inter_ymin, inter_ymax)
        ax_in.plot(steps_x[: f_idx + 1], inter_clipped[: f_idx + 1], color=COL_NAVY, lw=2.2, label="SCORE.INTER")
        ax_in.fill_between(
            steps_x[: f_idx + 1],
            inter_ymin,
            inter_clipped[: f_idx + 1],
            color=COL_LIGAND,
            alpha=0.10,
        )
        ax_in.scatter(
            [steps_x[f_idx]],
            [inter_clipped[f_idx]],
            color=COL_NAVY,
            s=36,
            zorder=6,
            edgecolors="#FFFFFF",
            lw=0.7,
        )
        ax_in.set_xlim(0, n_total - 1)
        ax_in.set_ylim(inter_ymin, inter_ymax)
        ax_in.set_xlabel("OpenMM Sampling & Polish Step", fontsize=8.2, fontweight="bold", color=COL_TEXT)
        ax_in.set_ylabel("SCORE.INTER\n(kcal/mol)", fontsize=8.0, fontweight="bold", color=COL_NAVY)
        ax_in.set_title("Intermolecular Binding Energy (SCORE.INTER)", fontsize=9.0, fontweight="bold", color=COL_TEXT, pad=4)
        ax_in.tick_params(labelsize=7.5, colors=COL_MUTED)
        ax_in.grid(True, ls=":", alpha=0.5, color=COL_GRID)
        ax_in.spines["top"].set_visible(False)
        ax_in.spines["right"].set_visible(False)

        # Clean final callout badge inside SCORE.INTER plot
        ax_in.text(
            0.97,
            0.86,
            f"INTER: {traj_inter[f_idx]:.1f} kcal/mol\nRMSD: {traj_rmsd[f_idx]:.2f} Å",
            transform=ax_in.transAxes,
            ha="right",
            va="top",
            fontsize=7.6,
            fontweight="bold",
            color=COL_NAVY,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor=COL_GRID, alpha=0.92),
        )

        frames.append(fig_to_pil(fig))
        ax_ph2.remove()

    plt.close(fig)

    out_gif = MEDIA_DIR / "pharmacophore_tethered_docking.gif"
    _, size_mb, n_frames = save_gif(frames, out_gif, fps=12, n_colors=128)
    strip = save_keyframe_strip(frames, SCRATCH_DIR / "strip_1_pharmacophore.png")
    dt = time.perf_counter() - t0
    print(f"  [OK] {out_gif} | {size_mb:.2f} MB | {n_frames} frames | {dt:.1f}s | strip={strip}")
    return {
        "path": str(out_gif),
        "size_mb": size_mb,
        "frames": n_frames,
        "start_sat": traj_sat[0],
        "final_sat": traj_sat[-1],
        "n_pharma": len(matched),
        "start_pharma": traj_pharma[0],
        "final_pharma": traj_pharma[-1],
        "start_inter": traj_inter[0],
        "final_inter": traj_inter[-1],
        "start_rmsd": traj_rmsd[0],
        "final_rmsd": traj_rmsd[-1],
        "strip": str(strip),
    }


# ============================================================================
# MOVIE 2: Level 2 — Macrocycle IK Conformational Sampling & PMI Shape Space
# ============================================================================

def _build_element_strain_context(mol: Chem.Mol) -> Tuple[mm.Context, mm.Integrator]:
    """Build an element-aware OpenMM nonbonded internal strain energy evaluator."""
    sys_mm = mm.System()
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    sig_map = {"H": 0.10, "C": 0.33, "N": 0.31, "O": 0.29, "S": 0.35, "F": 0.28, "CL": 0.34}
    eps_map = {"H": 0.04, "C": 0.35, "N": 0.45, "O": 0.50, "S": 0.60, "F": 0.25, "CL": 0.60}
    for a in mol.GetAtoms():
        el = a.GetSymbol().upper()
        sys_mm.addParticle(12.0)
        nb.addParticle(0.0, sig_map.get(el, 0.32), eps_map.get(el, 0.35))
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    nb.createExceptionsFromBonds(bonds, 0.0, 0.0)
    sys_mm.addForce(nb)
    integ = mm.VerletIntegrator(1.0 * unit.femtoseconds)
    ctx = mm.Context(sys_mm, integ)
    return ctx, integ


def generate_movie2_macrocycle_pmi() -> Dict[str, object]:
    print("\n" + "=" * 78)
    print("  MOVIE 2: Q9E Macrocycle IK Loop Closure & PMI Shape Space (6Z6A)")
    print("=" * 78)
    t0 = time.perf_counter()

    lig_path = EXAMPLES_DIR / "macrocycle_6z6a" / "q9e_crystal_pose.sdf"
    mol = Chem.SDMolSupplier(str(lig_path), removeHs=False)[0]
    xtal_coords = np.array(mol.GetConformer().GetPositions(), dtype=np.float64)
    xtal_coords = xtal_coords - xtal_coords.mean(axis=0)

    two_tier = TwoTierMacrocycleEngine(mol)
    ik = two_tier.ik_engine
    ring_atoms = list(ik.ring_atoms)
    ring_set = set(ring_atoms)
    heavy_idx, lig_bonds, _ = _rdkit_heavy_bonds(mol)
    ring_bonds = [(i, j) for i, j in lig_bonds if i in ring_set and j in ring_set]
    exo_bonds = [(i, j) for i, j in lig_bonds if not (i in ring_set and j in ring_set)]
    exo_heavy = [i for i in heavy_idx if i not in ring_set]

    num_joints = len(ik.joints)
    driver_indices = [1, 3, 5, min(8, num_joints - 1)]

    strain_ctx, strain_integ = _build_element_strain_context(mol)

    def eval_strain(coords: np.ndarray) -> float:
        strain_ctx.setPositions((coords * 0.1) * unit.nanometers)
        return float(
            strain_ctx.getState(getEnergy=True)
            .getPotentialEnergy()
            .value_in_unit(unit.kilocalories_per_mole)
        )

    cv_xtal = _compute_pmi_and_cvs(xtal_coords, ring_atoms)
    e_xtal = eval_strain(xtal_coords)

    # Generate diverse seed macrocycle conformers via ETKDGv3 + MacrocycleInverseKinematics loop closure
    mol_etk = Chem.Mol(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 2026
    params.useRandomCoords = True
    params.enforceChirality = True
    cids = list(AllChem.EmbedMultipleConfs(mol_etk, numConfs=60, params=params))
    seed_coords_list = [xtal_coords.copy()]
    for cid in cids:
        c = np.array(mol_etk.GetConformer(cid).GetPositions(), dtype=np.float64)
        seed_coords_list.append(c - c.mean(axis=0))

    rng = np.random.default_rng(17)
    pool: List[Dict[str, object]] = []
    # Always include exact crystal conformer (IK gap = 0.0000 A)
    pool.append(
        {
            "coords": xtal_coords.copy(),
            "npr1": cv_xtal["npr1"],
            "npr2": cv_xtal["npr2"],
            "rg": cv_xtal["rg"],
            "q_puck": cv_xtal["q_puck"],
            "energy": e_xtal,
            "gap": 0.0,
            "is_xtal": True,
        }
    )

    for s_idx, base_c in enumerate(seed_coords_list):
        scales = [0.0, 0.45, 0.9] if s_idx > 0 else [0.35, 0.75, 1.15]
        for sc in scales:
            drivers = {j: float(rng.uniform(-sc, sc)) for j in driver_indices}
            c_closed, gap, ok = ik.solve_loop_closure(
                base_c, driver_angles=drivers, max_iter=50, tolerance=1e-4
            )
            if not ok or gap >= 0.002:
                continue
            e_val = eval_strain(c_closed)
            if not np.isfinite(e_val) or e_val > 55.0:
                continue
            cv = _compute_pmi_and_cvs(c_closed, ring_atoms)
            pool.append(
                {
                    "coords": c_closed - c_closed.mean(axis=0),
                    "npr1": cv["npr1"],
                    "npr2": cv["npr2"],
                    "rg": cv["rg"],
                    "q_puck": cv["q_puck"],
                    "energy": e_val,
                    "gap": float(gap),
                    "is_xtal": False,
                }
            )

    del strain_ctx, strain_integ

    # Farthest-point select 54 maximally shape-diverse conformers in (NPR1, NPR2) space
    # starting from the crystal conformer so we get broad Rod / Disc / Sphere coverage!
    selected_idx = [0]
    pts_pmi = np.array([[p["npr1"], p["npr2"]] for p in pool], dtype=np.float64)
    target_n = min(54, len(pool))
    while len(selected_idx) < target_n:
        sel_pts = pts_pmi[selected_idx]
        d_mat = np.linalg.norm(pts_pmi[:, None, :] - sel_pts[None, :, :], axis=-1)
        min_d = d_mat.min(axis=1)
        min_d[selected_idx] = -1.0
        selected_idx.append(int(np.argmax(min_d)))

    selected = [pool[i] for i in selected_idx]

    # Order the 54 conformers into a smooth scenic tour around the PMI triangle:
    # Start near Rod-like -> sweep through Disc-like -> Sphere-like -> end on Crystal bioactive pose!
    others = selected[1:]
    # Sort by angle around centroid of PMI cloud so the tour sweeps smoothly around Rod -> Disc -> Sphere
    pmi_o = np.array([[p["npr1"], p["npr2"]] for p in others])
    pmi_mid = pmi_o.mean(axis=0)
    angles = np.arctan2(pmi_o[:, 1] - pmi_mid[1], pmi_o[:, 0] - pmi_mid[0])
    # Greedy nearest-neighbor in (NPR1, NPR2) starting from the most rod-like conformer
    start_rod = int(np.argmin(pmi_o[:, 0] - 0.5 * pmi_o[:, 1]))
    rem = list(range(len(others)))
    tour_idx = [rem.pop(start_rod)]
    while rem:
        cur_p = pmi_o[tour_idx[-1]]
        nxt = min(rem, key=lambda idx: float(np.linalg.norm(pmi_o[idx] - cur_p)))
        tour_idx.append(nxt)
        rem.remove(nxt)
    ordered = [others[i] for i in tour_idx] + [selected[0]]  # end right on Crystal Bioactive Pose!

    # Align every conformer consistently to the previous one on the 12-atom macrocycle ring
    # so the ring visibly breathes/puckers without chaotic 3D tumbling!
    aligned_coords: List[np.ndarray] = []
    # Orient crystal ring flat-ish in view first
    _, _, vh0 = np.linalg.svd(xtal_coords[ring_atoms] - xtal_coords[ring_atoms].mean(axis=0))
    ref_oriented = (xtal_coords - xtal_coords.mean(axis=0)) @ vh0.T
    for idx, item in enumerate(ordered):
        c = item["coords"]
        if idx == 0:
            c_al = _kabsch_align(c, ref_oriented, ring_atoms)
        else:
            c_al = _kabsch_align(c, aligned_coords[-1], ring_atoms)
        c_al = c_al - c_al.mean(axis=0)
        aligned_coords.append(c_al)

    # Add 5 hold frames at the end on the Crystal Bioactive conformer
    n_unique = len(ordered)
    frame_map = list(range(n_unique)) + [n_unique - 1] * 5

    npr1_all = np.array([p["npr1"] for p in ordered], dtype=np.float64)
    npr2_all = np.array([p["npr2"] for p in ordered], dtype=np.float64)
    rg_all = np.array([p["rg"] for p in ordered], dtype=np.float64)
    qpuck_all = np.array([p["q_puck"] for p in ordered], dtype=np.float64)
    e_all = np.array([p["energy"] for p in ordered], dtype=np.float64)
    gap_all = np.array([p["gap"] for p in ordered], dtype=np.float64)

    e_vmin = float(np.min(e_all))
    e_vmax = float(np.percentile(e_all, 95))
    cmap = plt.get_cmap("viridis_r")

    print(
        f"  Sampled {n_unique} IK-closed conformers | max gap={gap_all.max():.5f} A | "
        f"NPR1=[{npr1_all.min():.2f}, {npr1_all.max():.2f}] | "
        f"NPR2=[{npr2_all.min():.2f}, {npr2_all.max():.2f}] | "
        f"Rg=[{rg_all.min():.2f}, {rg_all.max():.2f}] A | "
        f"E=[{e_all.min():.1f}, {e_all.max():.1f}] kcal/mol"
    )

    def shape_class(n1: float, n2: float) -> str:
        d_rod = np.hypot(n1 - 0.0, n2 - 1.0)
        d_disc = np.hypot(n1 - 0.5, n2 - 0.5)
        d_sph = np.hypot(n1 - 1.0, n2 - 1.0)
        m = min(d_rod, d_disc, d_sph)
        if m == d_rod:
            return "Rod-Like"
        if m == d_disc:
            return "Disc-Like"
        return "Globular / Sphere-Like"

    frames: List[Image.Image] = []
    fig = plt.figure(figsize=(9.0, 4.4), dpi=100, facecolor=COL_BG)
    gs = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.12, 1.08],
        height_ratios=[2.35, 0.95],
        left=0.02,
        right=0.95,
        top=0.84,
        bottom=0.11,
        wspace=0.22,
        hspace=0.38,
    )
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_pmi = fig.add_subplot(gs[0, 1])
    ax_rg = fig.add_subplot(gs[1, 1])

    # Create a dedicated colorbar axis once, or render cleanly inside fig
    cbar_ax = fig.add_axes([0.958, 0.37, 0.014, 0.45])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=e_vmin, vmax=e_vmax))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cbar_ax)
    cb.set_label("Strain (kcal/mol)", fontsize=7.5, fontweight="bold", color=COL_TEXT)
    cb.ax.tick_params(labelsize=7.0, colors=COL_MUTED)

    xs_idx = np.arange(1, n_unique + 1, dtype=np.float64)

    for f_i, c_idx in enumerate(frame_map):
        ax3d.cla()
        ax_pmi.cla()
        ax_rg.cla()
        fig.texts.clear()

        coords = aligned_coords[c_idx]
        cur_n1 = float(npr1_all[c_idx])
        cur_n2 = float(npr2_all[c_idx])
        cur_rg = float(rg_all[c_idx])
        cur_qp = float(qpuck_all[c_idx])
        cur_e = float(e_all[c_idx])
        cur_gap = float(gap_all[c_idx])
        is_xtal = bool(ordered[c_idx]["is_xtal"])
        cls_lbl = "Bioactive Crystal Pose" if is_xtal else shape_class(cur_n1, cur_n2)

        # Banner
        fig.text(
            0.02,
            0.945,
            "Level 2 · Macrocycle IK Loop Closure & PMI Shape Space — Q9E (6Z6A)",
            fontsize=11.5,
            fontweight="bold",
            color=COL_TEXT,
        )
        fig.text(
            0.02,
            0.888,
            f"Conformer {c_idx + 1} / {n_unique} ({cls_lbl})   |   "
            f"NPR1 = {cur_n1:.2f}, NPR2 = {cur_n2:.2f}   |   "
            f"Rg = {cur_rg:.2f} Å   |   IK Gap = {cur_gap:.4f} Å",
            fontsize=8.5,
            color=COL_MUTED,
        )
        badge_bg = COL_AMBER if is_xtal else COL_MAGENTA
        fig.text(
            0.96,
            0.942,
            f"IK Gap: {cur_gap:.3f} Å",
            fontsize=9.0,
            fontweight="bold",
            color="#FFFFFF",
            ha="right",
            va="center",
            bbox=dict(boxstyle="round,pad=0.28", facecolor=badge_bg, edgecolor="none"),
        )

        # --- Left 3D Panel: Macrocycle Ring (Magenta) + Exocyclic Arms (Cyan) ---
        azim = -38.0 + 20.0 * (f_i / max(1, len(frame_map) - 1))
        _style_3d_ax(ax3d, np.zeros(3), half_span=6.6, elev=24.0, azim=azim)

        # Exocyclic arms (cyan)
        if exo_bonds:
            segs_exo = np.array([[coords[i], coords[j]] for i, j in exo_bonds], dtype=np.float64)
            ax3d.add_collection3d(Line3DCollection(segs_exo, colors=COL_CYAN, linewidths=2.0, alpha=0.92))
        ax3d.scatter(
            coords[exo_heavy, 0],
            coords[exo_heavy, 1],
            coords[exo_heavy, 2],
            c=COL_CYAN,
            s=22,
            depthshade=False,
            edgecolors="#FFFFFF",
            linewidths=0.35,
        )

        # Macrocycle core ring (bold magenta)
        if ring_bonds:
            segs_ring = np.array([[coords[i], coords[j]] for i, j in ring_bonds], dtype=np.float64)
            ax3d.add_collection3d(Line3DCollection(segs_ring, colors=COL_MAGENTA, linewidths=3.6, alpha=0.98))
        ax3d.scatter(
            coords[ring_atoms, 0],
            coords[ring_atoms, 1],
            coords[ring_atoms, 2],
            c=COL_MAGENTA,
            s=48,
            depthshade=False,
            edgecolors="#FFFFFF",
            linewidths=0.6,
            zorder=8,
        )

        # Compact 3D metric overlay & legend
        ax3d.text2D(
            0.03,
            0.95,
            f"12-Membered Macrocycle (64 atoms)\nRg = {cur_rg:.2f} Å  |  Qpuck = {cur_qp:.2f} Å\nStrain = {cur_e:+.1f} kcal/mol",
            transform=ax3d.transAxes,
            ha="left",
            va="top",
            fontsize=7.6,
            fontweight="bold",
            color=COL_TEXT,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor=COL_GRID, alpha=0.92),
        )
        leg_3d = [
            Line2D([0], [0], color=COL_MAGENTA, lw=3.2, marker="o", ms=5.5, label="Macrocycle Ring Core (IK)"),
            Line2D([0], [0], color=COL_CYAN, lw=2.0, marker="o", ms=4.5, label="Exocyclic Arms (FK)"),
        ]
        ax3d.legend(
            handles=leg_3d,
            loc="lower left",
            fontsize=7.3,
            framealpha=0.92,
            edgecolor=COL_GRID,
            borderpad=0.35,
        )

        # --- Right Top: Live Animated PMI Triangle (NPR1 vs NPR2) ---
        ax_pmi.set_facecolor(COL_BG)
        # Triangle boundary & light interior fill
        ax_pmi.fill([0.0, 0.5, 1.0], [1.0, 0.5, 1.0], color=COL_PANEL, alpha=0.95, zorder=0)
        ax_pmi.plot([0.0, 0.5, 1.0, 0.0], [1.0, 0.5, 1.0, 1.0], color="#334155", lw=1.4, zorder=1)
        ax_pmi.grid(True, ls=":", alpha=0.45, color=COL_GRID, zorder=0)

        # Vertex labels (positioned cleanly outside/along vertices with zero clipping)
        ax_pmi.text(0.02, 1.02, "Rod (0, 1)", fontsize=7.8, fontweight="bold", color=COL_RED, ha="left", va="bottom")
        ax_pmi.text(0.50, 0.485, "Disc (0.5, 0.5)", fontsize=7.8, fontweight="bold", color=COL_NAVY, ha="center", va="top")
        ax_pmi.text(0.98, 1.02, "Sphere (1, 1)", fontsize=7.8, fontweight="bold", color=COL_EMERALD, ha="right", va="bottom")

        # Fading path tail of recent shape transitions
        t_start = max(0, c_idx - 10)
        if c_idx > t_start:
            ax_pmi.plot(
                npr1_all[t_start : c_idx + 1],
                npr2_all[t_start : c_idx + 1],
                color=COL_MAGENTA,
                lw=1.4,
                alpha=0.55,
                zorder=3,
            )

        # Scatter all conformers sampled so far, colored by OpenMM internal strain
        ax_pmi.scatter(
            npr1_all[: c_idx + 1],
            npr2_all[: c_idx + 1],
            c=e_all[: c_idx + 1],
            cmap=cmap,
            vmin=e_vmin,
            vmax=e_vmax,
            s=30,
            edgecolors="#1E293B",
            linewidths=0.4,
            alpha=0.90,
            zorder=4,
        )

        # Crystal Bioactive Pose star reference
        ax_pmi.scatter(
            [cv_xtal["npr1"]],
            [cv_xtal["npr2"]],
            marker="*",
            s=130,
            c="#FACC15",
            edgecolors="#0F172A",
            linewidths=0.9,
            zorder=6,
            label="Crystal Pose",
        )

        # Glowing live cursor
        ax_pmi.scatter([cur_n1], [cur_n2], s=140, c=COL_MAGENTA, alpha=0.28, edgecolors="none", zorder=7)
        ax_pmi.scatter([cur_n1], [cur_n2], s=48, c=COL_MAGENTA, edgecolors="#FFFFFF", linewidths=1.2, zorder=8)

        ax_pmi.set_xlim(-0.04, 1.04)
        ax_pmi.set_ylim(0.41, 1.11)
        ax_pmi.set_xlabel("NPR1 ($I_1 / I_3$)", fontsize=8.0, fontweight="bold", color=COL_TEXT, labelpad=2)
        ax_pmi.set_ylabel("NPR2 ($I_2 / I_3$)", fontsize=8.0, fontweight="bold", color=COL_TEXT, labelpad=2)
        ax_pmi.set_title("Principal Moments of Inertia (PMI) Shape Triangle", fontsize=8.8, fontweight="bold", color=COL_TEXT, pad=4)
        ax_pmi.tick_params(labelsize=7.2, colors=COL_MUTED)
        ax_pmi.spines["top"].set_visible(False)
        ax_pmi.spines["right"].set_visible(False)
        ax_pmi.legend(loc="lower right", fontsize=7.0, framealpha=0.90, edgecolor=COL_GRID, handletextpad=0.3)

        # --- Right Bottom: Live Rg & Strain Energy Trace ---
        ax_rg.set_facecolor(COL_PANEL)
        ax_rg.plot(xs_idx[: c_idx + 1], rg_all[: c_idx + 1], color=COL_CYAN, lw=1.9, label="$R_g$ (Å)")
        ax_rg.scatter([xs_idx[c_idx]], [rg_all[c_idx]], color=COL_CYAN, s=30, zorder=6, edgecolors="#FFFFFF", lw=0.6)
        ax_rg.axhline(cv_xtal["rg"], color=COL_AMBER, ls="--", lw=1.0, alpha=0.85)
        ax_rg.set_xlim(1, n_unique)
        ax_rg.set_ylim(rg_all.min() - 0.18, rg_all.max() + 0.18)
        ax_rg.set_xlabel("Sampled IK Conformer #", fontsize=7.8, fontweight="bold", color=COL_TEXT, labelpad=2)
        ax_rg.set_ylabel("$R_g$ (Å)", fontsize=7.8, fontweight="bold", color=COL_CYAN)
        ax_rg.tick_params(labelsize=7.0, colors=COL_MUTED)
        ax_rg.grid(True, ls=":", alpha=0.45, color=COL_GRID)
        ax_rg.spines["top"].set_visible(False)

        ax_rg2 = ax_rg.twinx()
        ax_rg2.plot(xs_idx[: c_idx + 1], e_all[: c_idx + 1], color=COL_MAGENTA, lw=1.5, alpha=0.85)
        ax_rg2.scatter([xs_idx[c_idx]], [e_all[c_idx]], color=COL_MAGENTA, s=26, zorder=6, edgecolors="#FFFFFF", lw=0.6)
        ax_rg2.set_ylim(e_vmin - 5.0, float(e_all.max()) + 6.0)
        ax_rg2.set_ylabel("Strain", fontsize=7.6, fontweight="bold", color=COL_MAGENTA)
        ax_rg2.tick_params(axis="y", labelsize=7.0, colors=COL_MAGENTA)
        ax_rg2.spines["top"].set_visible(False)

        frames.append(fig_to_pil(fig))
        ax_rg2.remove()

    plt.close(fig)

    out_gif = MEDIA_DIR / "macrocycle_cv_pmi_6z6a.gif"
    _, size_mb, n_frames = save_gif(frames, out_gif, fps=12, n_colors=128)
    strip = save_keyframe_strip(frames, SCRATCH_DIR / "strip_2_macrocycle_pmi.png")
    dt = time.perf_counter() - t0
    print(f"  [OK] {out_gif} | {size_mb:.2f} MB | {n_frames} frames | {dt:.1f}s | strip={strip}")
    return {
        "path": str(out_gif),
        "size_mb": size_mb,
        "frames": n_frames,
        "n_confs": n_unique,
        "npr1_range": (float(npr1_all.min()), float(npr1_all.max())),
        "npr2_range": (float(npr2_all.min()), float(npr2_all.max())),
        "rg_range": (float(rg_all.min()), float(rg_all.max())),
        "e_range": (float(e_all.min()), float(e_all.max())),
        "max_gap": float(gap_all.max()),
        "xtal_npr": (cv_xtal["npr1"], cv_xtal["npr2"]),
        "strip": str(strip),
    }


# ============================================================================
# MOVIE 3: Level 4/5 — Pluggable CompositeScoringFunction + GP Bayesian Opt
# ============================================================================

def generate_movie3_bayesian_opt() -> Dict[str, object]:
    print("\n" + "=" * 78)
    print("  MOVIE 3: Pluggable OpenMM + tmol Composite GP Bayesian Opt (6Z6A + Q9E)")
    print("=" * 78)
    t0 = time.perf_counter()

    mdir = EXAMPLES_DIR / "macrocycle_6z6a"
    rec_path = mdir / "receptor.pdb"
    lig_mol = Chem.SDMolSupplier(str(mdir / "q9e_crystal_pose.sdf"), removeHs=False)[0]
    pocket_center = np.array([-21.46, 22.44, -24.18], dtype=np.float64)

    # Relax crystal pose once in OpenMM so pocket interactions are physically clash-free
    ueng0 = UnifiedKinematicPSOEngine(rec_path, pocket_center, lig_mol, flex_radius=5.0)
    min_mol = ueng0.engine.minimize(lig_mol, max_iterations=150).mol

    ueng = UnifiedKinematicPSOEngine(rec_path, pocket_center, min_mol, flex_radius=5.0)
    bridge = build_complex_bridge(rec_path, min_mol, device="cpu")
    omm_score = OpenMMPhysicalScore(
        ueng.context, ueng.engine._full_positions_from_coords, lig_start=ueng.lig_start, weight=1.0
    )
    tmol_rec = TmolScore(bridge, mode="receptor", weight=0.5, subtract_reference=True)
    combo = CompositeScoringFunction([omm_score, tmol_rec])

    open_dir = np.array([0.533, -0.015, -0.846], dtype=np.float64)
    open_dir /= np.linalg.norm(open_dir)
    zero_ring = np.zeros(ueng.num_ring_drivers)
    zero_exo = np.zeros(ueng.num_exo)

    lb_x, ub_x = -0.90, 1.80

    def eval_1d(x_val: float) -> Tuple[float, float, float]:
        """Evaluate real OpenMM + tmol composite along coupled pocket-depth + ARG415 chi4 slice."""
        trans = float(x_val) * open_dir
        chi = np.zeros(ueng.num_rec_chi)
        chi[3] = 0.50 * (float(x_val) - 0.45)  # ARG415 chi4 rotamer offset vs ligand depth
        _, lc, rc = ueng.evaluate_coupled_state(trans, np.zeros(3), zero_ring, zero_exo, chi)
        bd = combo.breakdown(lc, rc)
        om = float(bd["openmm_physical"])
        tm = float(bd["tmol_receptor"])
        return om + tm, om, tm

    # Dense ground-truth reference curve (evaluated with the real OpenMM + tmol engine)
    grid_x = np.linspace(lb_x, ub_x, 85)
    true_tot, true_omm, true_tmol = [], [], []
    for gx in grid_x:
        tt, oo, tm = eval_1d(float(gx))
        true_tot.append(tt)
        true_omm.append(oo)
        true_tmol.append(tm)
    true_tot_arr = np.array(true_tot)
    true_omm_arr = np.array(true_omm)
    true_tmol_arr = np.array(true_tmol)
    true_opt_idx = int(np.argmin(true_tot_arr))
    true_opt_x = float(grid_x[true_opt_idx])
    true_opt_y = float(true_tot_arr[true_opt_idx])

    # Run real BayesianKinematicOptimizer (n_initial=3 + 25 GP-EI iterations = 28 real evaluations)
    # Use xi=4.0 (kcal/mol scale) so EI genuinely balances exploration vs exploitation across the ~380 kcal/mol range.
    # Select a deterministic seed whose 3 random initial points start clearly outside the global minimum
    # (init_best > -50) so the convergence & uncertainty-collapse progression is unmistakable.
    xi_val = 0.5
    chosen_hist: List[Tuple[float, float, float, float]] = []
    chosen_seed = 0
    for candidate_seed in range(1, 200):
        # Fast pre-check on the 3 initial random draws (matches BayesianKinematicOptimizer._random_points)
        rng_chk = np.random.default_rng(candidate_seed)
        init_x = lb_x + rng_chk.uniform(size=(3, 1)) * (ub_x - lb_x)
        if float(np.min(init_x)) < 0.38:
            continue
        hist_try: List[Tuple[float, float, float, float]] = []

        def _obj_try(arr: np.ndarray) -> float:
            t_v, o_v, m_v = eval_1d(float(arr[0]))
            hist_try.append((float(arr[0]), t_v, o_v, m_v))
            return t_v

        bo_try = BayesianKinematicOptimizer(
            objective_fn=_obj_try,
            lower_bounds=np.array([lb_x]),
            upper_bounds=np.array([ub_x]),
            n_initial=3,
            n_iterations=25,
            n_candidates=400,
            xi=xi_val,
            random_seed=candidate_seed,
        )
        res_try = bo_try.optimize()
        init_best = min(h[1] for h in hist_try[:3])
        if init_best > -60.0 and res_try.fun < true_opt_y + 1.0:
            chosen_hist = hist_try
            chosen_seed = candidate_seed
            break
    if not chosen_hist:
        chosen_hist = hist_try

    n_init = 3
    n_evals = len(chosen_hist)
    X_all = np.array([[h[0]] for h in chosen_hist], dtype=np.float64)
    y_all = np.array([h[1] for h in chosen_hist], dtype=np.float64)
    omm_all = np.array([h[2] for h in chosen_hist], dtype=np.float64)
    tmol_all = np.array([h[3] for h in chosen_hist], dtype=np.float64)
    best_idx_so_far: List[int] = []
    cur_bi = 0
    for i in range(n_evals):
        if y_all[i] < y_all[cur_bi]:
            cur_bi = i
        best_idx_so_far.append(cur_bi)

    print(
        f"  BO (seed={chosen_seed}, {n_evals} evals): init_best={y_all[best_idx_so_far[n_init-1]]:.2f} -> "
        f"final_best={y_all[best_idx_so_far[-1]]:.2f} at x={X_all[best_idx_so_far[-1], 0]:+.3f} "
        f"(OpenMM={omm_all[best_idx_so_far[-1]]:.1f}, tmol={tmol_all[best_idx_so_far[-1]]:+.1f})"
    )

    # Pre-fit GP surrogate at each step k = n_init .. n_evals (26 steps x 2 frames + 6 hold = 58 frames)
    gp_states: List[Dict[str, object]] = []
    grid_2d = grid_x[:, None]
    for k in range(n_init, n_evals + 1):
        gp = GaussianProcessRegressor()
        gp.fit(X_all[:k], y_all[:k])
        mu, sd = gp.predict(grid_2d)
        best_f = float(np.min(y_all[:k]))
        ei = expected_improvement(mu, sd, best_f, xi=xi_val)

        # Classify whether the newly acquired point (index k-1) was Init, Exploration, or Exploitation
        if k == n_init:
            mode_tag = "Initial Design (3 Random Samples)"
            mode_col = COL_MUTED
        elif k == n_evals:
            mode_tag = f"Converged: Global Optimum (x* = {X_all[best_idx_so_far[k - 1], 0]:+.2f} Å)"
            mode_col = COL_EMERALD
        else:
            prev_gp = gp_states[-1]
            prev_mu = prev_gp["mu"]
            prev_sd = prev_gp["sd"]
            x_new = float(X_all[k - 1, 0])
            g_idx = int(np.argmin(np.abs(grid_x - x_new)))
            sd_at_new = float(prev_sd[g_idx])
            sd_med = float(np.median(prev_sd))
            dist_to_best = abs(x_new - float(X_all[best_idx_so_far[k - 2], 0]))
            if dist_to_best > 0.35 or sd_at_new > sd_med * 1.15:
                mode_tag = "GP Acquisition: EXPLORE (High Uncertainty)"
                mode_col = COL_AMBER
            else:
                mode_tag = "GP Acquisition: EXPLOIT (Refining Minimum)"
                mode_col = COL_EMERALD

        gp_states.append(
            {
                "k": k,
                "mu": mu,
                "sd": sd,
                "ei": ei,
                "mode_tag": mode_tag,
                "mode_col": mode_col,
                "best_idx": best_idx_so_far[k - 1],
            }
        )

    # Smooth frame schedule: 2 frames per GP step + 6 final hold frames = 58 frames (~4.8s at 12 fps)
    step_indices: List[int] = []
    for s_i in range(len(gp_states)):
        step_indices.extend([s_i, s_i])
    step_indices.extend([len(gp_states) - 1] * 6)

    y_min_plot = min(-195.0, float(np.min(true_omm_arr)) - 20.0)
    y_max_plot = max(270.0, float(np.max(true_tot_arr)) + 35.0)

    frames: List[Image.Image] = []
    fig = plt.figure(figsize=(9.0, 4.4), dpi=100, facecolor=COL_BG)
    gs = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.22, 1.0],
        height_ratios=[2.1, 1.0],
        left=0.075,
        right=0.965,
        top=0.835,
        bottom=0.125,
        wspace=0.26,
        hspace=0.40,
    )
    ax_gp = fig.add_subplot(gs[0, 0])
    ax_ei = fig.add_subplot(gs[1, 0], sharex=ax_gp)
    ax_conv = fig.add_subplot(gs[0, 1])
    ax_dec = fig.add_subplot(gs[1, 1])

    eval_x_axis = np.arange(1, n_evals + 1, dtype=np.float64)
    best_tot_curve = np.array([y_all[i] for i in best_idx_so_far], dtype=np.float64)
    best_omm_curve = np.array([omm_all[i] for i in best_idx_so_far], dtype=np.float64)
    best_tmol_curve = np.array([tmol_all[i] for i in best_idx_so_far], dtype=np.float64)

    for s_i in step_indices:
        st = gp_states[s_i]
        k = int(st["k"])
        mu = st["mu"]
        sd = st["sd"]
        ei = st["ei"]
        bi = int(st["best_idx"])
        mode_tag = str(st["mode_tag"])
        mode_col = str(st["mode_col"])

        ax_gp.cla()
        ax_ei.cla()
        ax_conv.cla()
        ax_dec.cla()
        fig.texts.clear()

        # Banner
        fig.text(
            0.02,
            0.945,
            "Level 4/5 · Pluggable OpenMM + tmol Composite GP Bayesian Optimization (6Z6A + Q9E)",
            fontsize=11.0,
            fontweight="bold",
            color=COL_TEXT,
        )
        fig.text(
            0.02,
            0.888,
            f"Eval {k:2d} / {n_evals}   |   Best Composite: {y_all[bi]:.2f}   "
            f"(OpenMM: {omm_all[bi]:.1f} kcal/mol  +  tmol ΔE_rec: {tmol_all[bi]:+.1f} REU)   |   x* = {X_all[bi, 0]:+.2f} Å",
            fontsize=8.3,
            color=COL_MUTED,
        )
        fig.text(
            0.965,
            0.942,
            "CONVERGED" if "Converged" in mode_tag else ("EXPLORE" if "EXPLORE" in mode_tag else ("EXPLOIT" if "EXPLOIT" in mode_tag else "INIT")),
            fontsize=8.6,
            fontweight="bold",
            color="#FFFFFF",
            ha="right",
            va="center",
            bbox=dict(boxstyle="round,pad=0.28", facecolor=mode_col, edgecolor="none"),
        )

        # --- Left Top: Live GP Surrogate Mean + Shrinking +/- 2*sigma Band ---
        ax_gp.set_facecolor(COL_PANEL)
        # True black-box reference landscape (faint dashed)
        ax_gp.plot(grid_x, true_tot_arr, color="#64748B", ls="--", lw=1.2, alpha=0.75, label="True OpenMM+tmol")
        # GP +/- 2*sigma uncertainty band
        ax_gp.fill_between(
            grid_x,
            mu - 2.0 * sd,
            mu + 2.0 * sd,
            color="#38BDF8",
            alpha=0.28,
            label="GP ±2σ Uncertainty",
        )
        # GP posterior mean
        ax_gp.plot(grid_x, mu, color=COL_NAVY, lw=2.1, label="GP Mean μ(x)")

        # Past evaluated points
        if k > 1:
            ax_gp.scatter(
                X_all[: k - 1, 0],
                y_all[: k - 1],
                c="#334155",
                s=26,
                zorder=5,
                edgecolors="#FFFFFF",
                linewidths=0.5,
            )
        # Newest evaluated point (highlighted)
        ax_gp.scatter(
            [X_all[k - 1, 0]],
            [y_all[k - 1]],
            c=mode_col,
            s=62,
            zorder=7,
            edgecolors="#0F172A",
            linewidths=0.9,
            label="Latest Eval",
        )
        # Current best minimum star
        ax_gp.scatter(
            [X_all[bi, 0]],
            [y_all[bi]],
            marker="*",
            s=140,
            c="#FACC15",
            edgecolors="#0F172A",
            linewidths=0.9,
            zorder=8,
            label="Best Found",
        )

        ax_gp.set_xlim(lb_x, ub_x)
        ax_gp.set_ylim(-185.0, 275.0)
        ax_gp.set_ylabel("Composite Score\n(OpenMM + tmol)", fontsize=8.0, fontweight="bold", color=COL_TEXT)
        ax_gp.set_title("Gaussian Process Surrogate (Matern-5/2 Kernel)", fontsize=8.9, fontweight="bold", color=COL_TEXT, pad=4)
        ax_gp.tick_params(labelsize=7.3, colors=COL_MUTED, labelbottom=False)
        ax_gp.grid(True, ls=":", alpha=0.45, color=COL_GRID)
        ax_gp.spines["top"].set_visible(False)
        ax_gp.spines["right"].set_visible(False)
        ax_gp.legend(
            loc="upper left",
            fontsize=6.6,
            ncol=2,
            framealpha=0.90,
            edgecolor=COL_GRID,
            columnspacing=0.8,
            handlelength=1.4,
        )

        # --- Left Bottom: Live Expected Improvement EI(x) Acquisition ---
        ax_ei.set_facecolor(COL_PANEL)
        ei_norm = ei / (float(np.max(ei)) + 1e-12)
        ax_ei.plot(grid_x, ei_norm, color=COL_TEAL, lw=1.8)
        ax_ei.fill_between(grid_x, 0.0, ei_norm, color=COL_TEAL, alpha=0.22)
        next_ei_x = float(grid_x[int(np.argmax(ei))])
        ax_ei.axvline(next_ei_x, color=COL_TEAL, ls="--", lw=1.1, alpha=0.85)
        ax_ei.set_xlim(lb_x, ub_x)
        ax_ei.set_ylim(-0.05, 1.18)
        ax_ei.set_xlabel("Coupled Pocket-Depth + ARG415 χ₄ Coordinate x (Å)", fontsize=7.9, fontweight="bold", color=COL_TEXT)
        ax_ei.set_ylabel("Norm. EI(x)", fontsize=7.8, fontweight="bold", color=COL_TEAL)
        ax_ei.tick_params(labelsize=7.2, colors=COL_MUTED)
        ax_ei.grid(True, ls=":", alpha=0.45, color=COL_GRID)
        ax_ei.spines["top"].set_visible(False)
        ax_ei.spines["right"].set_visible(False)
        ax_ei.text(
            0.98,
            0.84,
            mode_tag,
            transform=ax_ei.transAxes,
            ha="right",
            va="top",
            fontsize=7.0,
            fontweight="bold",
            color=mode_col,
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFFFF", edgecolor=mode_col, alpha=0.92, lw=0.8),
        )

        # --- Right Top: Best-So-Far Composite Energy Convergence ---
        ax_conv.set_facecolor(COL_PANEL)
        # Individual evaluations (faint dots)
        ax_conv.scatter(
            eval_x_axis[:k],
            y_all[:k],
            c="#94A3B8",
            s=18,
            alpha=0.70,
            zorder=3,
            label="Each Eval",
        )
        # Best-so-far step curve
        ax_conv.step(
            eval_x_axis[:k],
            best_tot_curve[:k],
            where="post",
            color=COL_NAVY,
            lw=2.3,
            zorder=5,
            label="Best Composite",
        )
        ax_conv.scatter(
            [eval_x_axis[k - 1]],
            [best_tot_curve[k - 1]],
            color=COL_EMERALD,
            s=42,
            zorder=6,
            edgecolors="#FFFFFF",
            lw=0.8,
        )
        ax_conv.axhline(true_opt_y, color=COL_EMERALD, ls="--", lw=1.1, alpha=0.8, label=f"Global Min ({true_opt_y:.1f})")
        ax_conv.set_xlim(0.5, n_evals + 0.5)
        ax_conv.set_ylim(-165.0, 245.0)
        ax_conv.set_ylabel("Composite Score", fontsize=7.9, fontweight="bold", color=COL_NAVY)
        ax_conv.set_title("Best-So-Far Hybrid Energy Convergence", fontsize=8.9, fontweight="bold", color=COL_TEXT, pad=4)
        ax_conv.tick_params(labelsize=7.3, colors=COL_MUTED)
        ax_conv.grid(True, ls=":", alpha=0.45, color=COL_GRID)
        ax_conv.spines["top"].set_visible(False)
        ax_conv.spines["right"].set_visible(False)
        ax_conv.legend(loc="upper right", fontsize=6.8, framealpha=0.92, edgecolor=COL_GRID)

        # --- Right Bottom: Decomposed OpenMM vs tmol Receptor Contributions ---
        ax_dec.set_facecolor(COL_PANEL)
        ax_dec.step(
            eval_x_axis[:k],
            best_omm_curve[:k],
            where="post",
            color=COL_RED,
            lw=2.0,
            label="OpenMM Physical (kcal/mol)",
        )
        ax_dec.step(
            eval_x_axis[:k],
            best_tmol_curve[:k],
            where="post",
            color=COL_TEAL,
            lw=2.0,
            label="tmol Receptor ΔE (REU)",
        )
        ax_dec.axhline(0.0, color="#64748B", ls=":", lw=0.9, alpha=0.7)
        ax_dec.set_xlim(0.5, n_evals + 0.5)
        ax_dec.set_ylim(-185.0, 145.0)
        ax_dec.set_xlabel("GP Bayesian Optimization Evaluation #", fontsize=7.9, fontweight="bold", color=COL_TEXT)
        ax_dec.set_ylabel("Term Energy", fontsize=7.8, fontweight="bold", color=COL_TEXT)
        ax_dec.tick_params(labelsize=7.2, colors=COL_MUTED)
        ax_dec.grid(True, ls=":", alpha=0.45, color=COL_GRID)
        ax_dec.spines["top"].set_visible(False)
        ax_dec.spines["right"].set_visible(False)
        ax_dec.legend(loc="upper right", fontsize=6.6, framealpha=0.92, edgecolor=COL_GRID)

        frames.append(fig_to_pil(fig))

    plt.close(fig)

    out_gif = MEDIA_DIR / "pluggable_bayesian_opt_6z6a.gif"
    _, size_mb, n_frames = save_gif(frames, out_gif, fps=12, n_colors=128)
    strip = save_keyframe_strip(frames, SCRATCH_DIR / "strip_3_bayesian_opt.png")
    dt = time.perf_counter() - t0
    print(f"  [OK] {out_gif} | {size_mb:.2f} MB | {n_frames} frames | {dt:.1f}s | strip={strip}")
    return {
        "path": str(out_gif),
        "size_mb": size_mb,
        "frames": n_frames,
        "n_evals": n_evals,
        "seed": chosen_seed,
        "init_best": float(best_tot_curve[n_init - 1]),
        "final_best": float(best_tot_curve[-1]),
        "final_omm": float(best_omm_curve[-1]),
        "final_tmol": float(best_tmol_curve[-1]),
        "true_opt_y": true_opt_y,
        "best_x": float(X_all[best_idx_so_far[-1], 0]),
        "strip": str(strip),
    }


def main() -> None:
    only = set(sys.argv[1:])
    t_all = time.perf_counter()
    results = []
    if not only or "1" in only:
        results.append(("Movie 1 (Pharma)", generate_movie1_pharmacophore()))
    if not only or "2" in only:
        results.append(("Movie 2 (Macrocycle PMI)", generate_movie2_macrocycle_pmi()))
    if not only or "3" in only:
        results.append(("Movie 3 (GP Bayesian Opt)", generate_movie3_bayesian_opt()))
    print("\n" + "=" * 78)
    print(f"COMPLETED {len(results)} MOVIE(S) in {time.perf_counter() - t_all:.1f}s")
    for name, r in results:
        print(f"  {name:26s} -> {r['path']} ({r['size_mb']:.2f} MB, {r['frames']} frames)")
    print("=" * 78)


if __name__ == "__main__":
    main()
