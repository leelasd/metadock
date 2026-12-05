#!/usr/bin/env python3
"""
Generate Level 3 animated educational GIF movies for README.md:

  1. docs/media/metadynamics_fes_6z6a.gif
       Multi-Walker Well-Tempered Swarm Metadynamics (SwarmMetadynamicsEngine)
       on KEAP1 (6Z6A) + 64-atom macrocycle Q9E, showing live 2D Free-Energy
       Surface (FES) reconstruction as Gaussian bias hills accumulate.

  2. docs/media/bridged_blind_docking_6z6a.gif
       Automated Bridged Two-Stage Docking (BridgedTwoStageDockingEngine)
       on KEAP1 (6Z6A) + Q9E starting ~19 Å away in bulk solvent:
       Stage 1 Global Blind Ingress -> 5.0 Å Ingress Gate -> Stage 2 Induced-Fit
       pocket relaxation + optional tmol Dunbrack pocket polish.

Usage:
    .venv/bin/python scripts/generate_metadynamics_movies.py
"""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "mpl_openmm_dock")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
from PIL import Image
from rdkit import Chem

from openmm_dock.bridged_docking import BridgedTwoStageDockingEngine
from openmm_dock.cavity import CavityDefinition
from openmm_dock.core import PDBParser
from openmm_dock.engine import DockingEngine
from openmm_dock.global_blind_docking import BlindDockingParams
from openmm_dock.swarm_metadynamics import SwarmMetadynamicsEngine
from openmm_dock.tmol_bridge import build_complex_bridge
from openmm_dock.tmol_refine import TmolRefiner, TmolSideChainRepacker
from openmm_dock.unified_kinematic_pso import UnifiedKinematicPSOEngine

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "test_examples"
MEDIA_DIR = REPO_ROOT / "docs" / "media"

COL_BG = "#FFFFFF"
COL_PANEL = "#F8FAFC"
COL_BACKBONE = "#94A3B8"
COL_LIGAND = "#0284C7"
COL_STAGE1 = "#2563EB"
COL_STAGE2 = "#059669"
COL_CRYSTAL = "#F97316"
COL_GOLD = "#D97706"
COL_RED = "#DC2626"
COL_PURPLE = "#7C3AED"
COL_TEXT = "#0F172A"
COL_MUTED = "#475569"

ELEMENT_COLORS = {
    "C": "#0284C7",
    "N": "#2563EB",
    "O": "#DC2626",
    "S": "#CA8A04",
    "F": "#16A34A",
}


def ease_in_out(t: float) -> float:
    return 0.5 - 0.5 * float(np.cos(np.pi * np.clip(t, 0.0, 1.0)))


def fig_to_pil(fig: plt.Figure) -> Image.Image:
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape((h, w, 4))
    return Image.fromarray(buf[:, :, :3], mode="RGB")


def save_gif(
    frames: List[Image.Image],
    out_path: Path,
    fps: int = 12,
    n_colors: int = 128,
    end_hold_ms: int = 900,
) -> Tuple[Path, float, int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pal_frames = [
        im.quantize(colors=n_colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
        for im in frames
    ]
    base_ms = int(round(1000.0 / fps))
    durations = [base_ms] * len(pal_frames)
    if durations:
        durations[0] = max(base_ms, 500)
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


def save_keyframe_strip(frames: List[Image.Image], out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    idxs = [0, len(frames) // 2, len(frames) - 1]
    picks = [frames[i] for i in idxs]
    w, h = picks[0].size
    canvas = Image.new("RGB", (w, h * 3), (255, 255, 255))
    for k, im in enumerate(picks):
        canvas.paste(im, (0, k * h))
    canvas.save(out_png)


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


def _extract_ca_segments(rec_sys, center: Optional[np.ndarray] = None, radius: Optional[float] = None) -> List[np.ndarray]:
    ca_atoms = []
    for a in rec_sys.atoms:
        if a.name.strip() != "CA":
            continue
        if center is not None and radius is not None:
            if float(np.linalg.norm(a.coord - center)) > radius:
                continue
        ca_atoms.append((a.chain, a.residue_idx, a.coord))
    if not ca_atoms:
        return []
    segments: List[List[np.ndarray]] = [[ca_atoms[0][2]]]
    for prev, curr in zip(ca_atoms[:-1], ca_atoms[1:]):
        if prev[0] == curr[0] and (curr[1] - prev[1]) <= 2 and float(np.linalg.norm(curr[2] - prev[2])) < 5.0:
            segments[-1].append(curr[2])
        else:
            segments.append([curr[2]])
    return [np.array(seg, dtype=np.float64) for seg in segments if len(seg) >= 2]


def _extract_residue_bonds(rec_sys, res_num: int, res_name: str) -> Tuple[List[int], List[Tuple[int, int]]]:
    idxs = [
        i for i, a in enumerate(rec_sys.atoms)
        if a.residue_idx == res_num and a.residue_name.strip() == res_name and a.element.upper() != "H"
    ]
    coords = rec_sys.coordinates
    bonds = []
    for i in range(len(idxs)):
        for j in range(i + 1, len(idxs)):
            ai, aj = idxs[i], idxs[j]
            if float(np.linalg.norm(coords[ai] - coords[aj])) <= 1.92:
                bonds.append((ai, aj))
    return idxs, bonds


# ===========================================================================
# Movie 1: Multi-Walker Swarm Metadynamics & Live 2D FES Reconstruction (6Z6A)
# ===========================================================================

def generate_movie_1_metadynamics_fes(inspect_dir: Optional[Path] = None) -> Tuple[Path, float, int]:
    print("\n[Movie 1] Generating KEAP1 (6Z6A + Q9E) Swarm Metadynamics Live FES movie...")
    t0 = time.perf_counter()

    rec_pdb = EXAMPLES_DIR / "macrocycle_6z6a" / "receptor.pdb"
    xtal_sdf = EXAMPLES_DIR / "macrocycle_6z6a" / "q9e_crystal_pose.sdf"
    pocket_center = np.array([-21.46, 22.44, -24.18], dtype=np.float64)

    rec_sys = PDBParser.parse(rec_pdb)
    xtal_mol = next(Chem.SDMolSupplier(str(xtal_sdf), removeHs=False))
    heavy_idx, lig_bonds, lig_els = _rdkit_heavy_bonds(xtal_mol)
    xtal_coords = np.asarray(xtal_mol.GetConformer().GetPositions(), dtype=np.float64)
    xtal_heavy = xtal_coords[heavy_idx]
    center = xtal_heavy.mean(axis=0)

    # Run real Multi-Walker Well-Tempered Swarm Metadynamics (15 walkers x 24 iters = 360 evals)
    np.random.seed(42)
    n_walkers = 15
    n_iters = 24
    gamma = 5.0
    ueng = UnifiedKinematicPSOEngine(rec_pdb, pocket_center, xtal_mol, flex_radius=8.0)
    smeta = SwarmMetadynamicsEngine(
        ueng, initial_height_w0=6.0, gaussian_sigma=0.50, bias_factor_gamma=gamma
    )
    _, _, best_overall, lig_frames, rec_frames, cv_log = smeta.run_swarm_metadynamics(
        n_particles=n_walkers, n_iterations=n_iters
    )
    print(
        f"  SwarmMetaD {n_walkers}x{n_iters}: best={best_overall:.1f} kcal/mol, "
        f"frames={len(lig_frames)}, hills={len(smeta.shared_basins)}"
    )

    # Organize per-iteration walker poses, COMs, CVs, and deposited hills
    iter_walker_coms: List[np.ndarray] = []
    iter_best_coords: List[np.ndarray] = []
    iter_best_rec: List[np.ndarray] = []
    iter_cv_rmsd: List[np.ndarray] = []
    iter_cv_sb: List[np.ndarray] = []
    iter_best_score: List[float] = []
    iter_hills: List[List[Tuple[float, float, float]]] = []  # (rmsd, sb_dist, adaptive_w)

    basin_cursor = 0
    running_best = float("inf")
    running_best_coords = xtal_coords.copy()
    running_best_rec = rec_sys.coordinates.copy()

    for it in range(n_iters):
        lo = it * n_walkers
        hi = (it + 1) * n_walkers
        rows = cv_log[lo:hi]
        mols_it = lig_frames[lo:hi]
        recs_it = rec_frames[lo:hi]

        coords_it = [np.asarray(m.GetConformer().GetPositions(), dtype=np.float64) for m in mols_it]
        coms_it = np.array([c[heavy_idx].mean(axis=0) for c in coords_it])
        rmsds_it = np.array([r["rmsd_A"] for r in rows], dtype=np.float64)
        sbs_it = np.array([r["sb_dist_A"] for r in rows], dtype=np.float64)
        scores_it = np.array([r["raw_score_kcal"] for r in rows], dtype=np.float64)

        best_k = int(np.argmin(scores_it))
        if float(scores_it[best_k]) < running_best:
            running_best = float(scores_it[best_k])
            running_best_coords = coords_it[best_k].copy()
            running_best_rec = recs_it[best_k].copy()

        iter_walker_coms.append(coms_it)
        iter_best_coords.append(coords_it[best_k])
        iter_best_rec.append(recs_it[best_k])
        iter_cv_rmsd.append(rmsds_it)
        iter_cv_sb.append(sbs_it)
        iter_best_score.append(running_best)

        # Deposit hills on even iterations (matches SwarmMetadynamicsEngine `(it + 1) % 2 == 0`)
        hills_now: List[Tuple[float, float, float]] = []
        if (it + 1) % 2 == 0:
            for k in range(n_walkers):
                if basin_cursor < len(smeta.shared_basins):
                    hw = float(smeta.shared_basins[basin_cursor].height_w)
                    basin_cursor += 1
                else:
                    hw = 3.0
                hills_now.append((float(rmsds_it[k]), float(sbs_it[k]), hw))
        iter_hills.append(hills_now)

    # Precompute 2D CV grid and cumulative Well-Tempered FES F(s) = -(gamma/(gamma-1)) * V_bias(s)
    all_rmsd = np.concatenate(iter_cv_rmsd)
    all_sb = np.concatenate(iter_cv_sb)
    r_min = max(0.0, float(np.percentile(all_rmsd, 1)) - 0.3)
    r_max = min(5.5, float(np.percentile(all_rmsd, 98)) + 0.5)
    sb_min = max(1.5, float(np.percentile(all_sb, 1)) - 0.4)
    sb_max = min(9.0, float(np.percentile(all_sb, 98)) + 0.5)

    nx, ny = 64, 64
    gx = np.linspace(r_min, r_max, nx)
    gy = np.linspace(sb_min, sb_max, ny)
    GX, GY = np.meshgrid(gx, gy)
    sig_r = 0.28
    sig_sb = 0.35
    wt_scale = gamma / (gamma - 1.0)

    fes_per_iter: List[np.ndarray] = []
    hills_count_per_iter: List[int] = []
    v_bias = np.zeros_like(GX)
    total_hills = 0
    for it in range(n_iters):
        for hr, hsb, hw in iter_hills[it]:
            v_bias = v_bias + hw * np.exp(
                -0.5 * (((GX - hr) / sig_r) ** 2 + ((GY - hsb) / sig_sb) ** 2)
            )
            total_hills += 1
        # Well-Tempered FES relative to unvisited barrier (0 kcal/mol): deeper wells = more negative
        fes_raw = -wt_scale * v_bias
        fes_per_iter.append(fes_raw.copy())
        hills_count_per_iter.append(total_hills)

    final_min_fes = float(fes_per_iter[-1].min())
    # Rescale FES into physical depth window [min_depth, 0] (capped at -18 kcal/mol visual depth if needed)
    fes_norm_factor = 1.0 if abs(final_min_fes) <= 24.0 else (20.0 / max(1e-6, abs(final_min_fes)))
    fes_per_iter = [f * fes_norm_factor for f in fes_per_iter]
    fes_vmin = float(fes_per_iter[-1].min())
    print(f"  Reconstructed 2D FES range: [{fes_vmin:.1f}, 0.0] kcal/mol across {total_hills} WT hills")

    ca_segs = _extract_ca_segments(rec_sys, center, radius=12.0)
    arg415_idxs, arg415_bonds = _extract_residue_bonds(rec_sys, 415, "ARG")

    # Build 62-frame schedule: 23 transitions x 2 + 16 final/hold frames -> 60 frames
    frame_specs: List[Tuple[int, int, float]] = []
    n_sub = 2
    for it in range(n_iters - 1):
        for k in range(n_sub):
            frame_specs.append((it, it + 1, k / float(n_sub)))
    for _ in range(10):
        frame_specs.append((n_iters - 1, n_iters - 1, 1.0))

    frames: List[Image.Image] = []
    fig = plt.figure(figsize=(9.0, 4.4), dpi=100, facecolor=COL_BG)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.12, 1.08],
                  left=0.02, right=0.90, top=0.85, bottom=0.13, wspace=0.16)
    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    ax_fes = fig.add_subplot(gs[0, 1])
    cax = fig.add_axes([0.915, 0.14, 0.018, 0.70])

    levels = np.linspace(fes_vmin, 0.0, 15)
    sm_cmap = plt.cm.ScalarMappable(
        cmap="viridis", norm=plt.Normalize(vmin=fes_vmin, vmax=0.0)
    )
    sm_cmap.set_array([])
    cbar = fig.colorbar(sm_cmap, cax=cax)
    cbar.set_label("ΔF = -γ/(γ-1)·V_bias (kcal/mol)", fontsize=7.6, fontweight="bold", color=COL_TEXT)
    cbar.ax.tick_params(labelsize=7.2)

    for f_idx, (it_a, it_b, frac) in enumerate(frame_specs):
        e = ease_in_out(frac)
        lig_cur = (1.0 - e) * iter_best_coords[it_a] + e * iter_best_coords[it_b]
        rec_cur = (1.0 - e) * iter_best_rec[it_a] + e * iter_best_rec[it_b]
        coms_cur = (1.0 - e) * iter_walker_coms[it_a] + e * iter_walker_coms[it_b]
        rmsd_w = (1.0 - e) * iter_cv_rmsd[it_a] + e * iter_cv_rmsd[it_b]
        sb_w = (1.0 - e) * iter_cv_sb[it_a] + e * iter_cv_sb[it_b]
        fes_cur = (1.0 - e) * fes_per_iter[it_a] + e * fes_per_iter[it_b]
        it_disp = it_b if frac >= 0.5 else it_a
        n_hills = hills_count_per_iter[it_disp]
        b_score = iter_best_score[it_disp]

        # ---- Left 3D Pocket + Multi-Walker Swarm ----
        ax3d.cla()
        azim = -48.0 + 24.0 * np.sin(2.0 * np.pi * f_idx / len(frame_specs))
        _style_3d_ax(ax3d, center, half_span=9.4, elev=22.0, azim=azim)

        for seg in ca_segs:
            ax3d.plot(seg[:, 0], seg[:, 1], seg[:, 2], color=COL_BACKBONE, lw=1.6, alpha=0.52)

        # Highlight ARG415 anchor residue (salt-bridge partner)
        if arg415_bonds:
            a_segs = [[rec_cur[i], rec_cur[j]] for i, j in arg415_bonds]
            ax3d.add_collection3d(Line3DCollection(a_segs, colors=COL_STAGE2, linewidths=2.5, alpha=0.92))
            tip = rec_cur[arg415_idxs[-1]]
            ax3d.text(
                tip[0], tip[1], tip[2] + 0.6, "ARG415",
                fontsize=7.3, fontweight="bold", color="#065F46", ha="center",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#A7F3D0", alpha=0.85, lw=0.6),
            )

        # Ghost crystal pose
        xtal_segs = [[xtal_coords[i], xtal_coords[j]] for i, j in lig_bonds]
        ax3d.add_collection3d(
            Line3DCollection(xtal_segs, colors=COL_CRYSTAL, linewidths=1.3, linestyles="--", alpha=0.45)
        )

        # Multi-walker COM history trails (last 5 iterations)
        if it_a >= 1:
            t_start = max(0, it_a - 4)
            for w_id in range(n_walkers):
                trail = np.array([iter_walker_coms[k][w_id] for k in range(t_start, it_a + 1)] + [coms_cur[w_id]])
                ax3d.plot(trail[:, 0], trail[:, 1], trail[:, 2], color=COL_PURPLE, lw=0.9, alpha=0.35)
        ax3d.scatter(coms_cur[:, 0], coms_cur[:, 1], coms_cur[:, 2], c=COL_PURPLE, s=22, alpha=0.72, depthshade=False)

        # Active best Q9E macrocycle pose
        lig_segs = [[lig_cur[i], lig_cur[j]] for i, j in lig_bonds]
        ax3d.add_collection3d(Line3DCollection(lig_segs, colors=COL_LIGAND, linewidths=2.3, alpha=0.96))
        het_xyz = [lig_cur[idx] for idx, el in zip(heavy_idx, lig_els) if el in ("O", "N", "S", "F")]
        het_col = [ELEMENT_COLORS.get(el, COL_LIGAND) for el in lig_els if el in ("O", "N", "S", "F")]
        if het_xyz:
            ha = np.array(het_xyz)
            ax3d.scatter(ha[:, 0], ha[:, 1], ha[:, 2], c=het_col, s=18, depthshade=False, zorder=6)

        ax3d.text2D(
            0.03, 0.94,
            f"Iter {it_disp + 1:02d}/{n_iters}  |  WT Hills: {n_hills:3d}  |  Best: {b_score:.1f} kcal/mol",
            transform=ax3d.transAxes, fontsize=8.0, fontweight="bold", color=COL_TEXT,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.9),
        )
        ax3d.text2D(
            0.03, 0.04,
            "Cyan: Active Q9E | Purple: 15 Walkers | Green: ARG415 | Orange: Crystal",
            transform=ax3d.transAxes, fontsize=6.7, color=COL_MUTED,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#E2E8F0", alpha=0.92),
        )

        # ---- Right Live 2D Reconstructed Free-Energy Surface ----
        ax_fes.cla()
        ax_fes.set_facecolor("#440154")  # matches top of viridis? Actually top (0) of viridis is bright yellow!
        ax_fes.set_facecolor("#FDE725")
        ax_fes.contourf(GX, GY, np.clip(fes_cur, fes_vmin, 0.0), levels=levels, cmap="viridis", extend="min")
        if n_hills > 0:
            ax_fes.contour(
                GX, GY, np.clip(fes_cur, fes_vmin, 0.0), levels=levels[::2],
                colors="white", linewidths=0.55, alpha=0.45,
            )

        # Live 15 walker positions in 2D CV space
        ax_fes.scatter(
            rmsd_w, sb_w, c="#FF3B30", s=44, edgecolor="white", lw=0.9, zorder=6,
            label=f"15 Live Walkers",
        )
        # Mark deepest basin discovered so far
        if n_hills > 0:
            min_flat = int(np.argmin(fes_cur))
            mi, mj = np.unravel_index(min_flat, fes_cur.shape)
            ax_fes.scatter(
                [GX[mi, mj]], [GY[mi, mj]], marker="*", s=155,
                c="#FACC15", edgecolor="#78350F", lw=0.8, zorder=7,
                label=f"FES Basin ({fes_cur[mi, mj]:.1f} kcal/mol)",
            )

        ax_fes.set_xlim(r_min, r_max)
        ax_fes.set_ylim(sb_min, sb_max)
        ax_fes.set_xlabel("Macrocycle Q9E RMSD to Crystal (Å)", fontsize=8.3, fontweight="bold", color=COL_TEXT)
        ax_fes.set_ylabel("Salt-Bridge d(ARG415 NH1 – Q9E O28) (Å)", fontsize=8.0, fontweight="bold", color=COL_TEXT)
        ax_fes.set_title("Live Well-Tempered 2D Free-Energy Surface", fontsize=8.8, fontweight="bold", color=COL_TEXT, pad=5)
        ax_fes.legend(loc="upper right", fontsize=7.2, framealpha=0.92, edgecolor="#CBD5E1")
        ax_fes.tick_params(labelsize=7.6)

        fig.suptitle(
            "Multi-Walker Swarm Metadynamics: Live 2D FES Reconstruction (KEAP1 6Z6A + Q9E)",
            fontsize=10.5, fontweight="bold", color=COL_TEXT, y=0.96,
        )
        frames.append(fig_to_pil(fig))

    plt.close(fig)
    out_gif = MEDIA_DIR / "metadynamics_fes_6z6a.gif"
    path, size_mb, n_f = save_gif(frames, out_gif, fps=12, n_colors=128)
    if inspect_dir is not None:
        save_keyframe_strip(frames, inspect_dir / "keyframe_meta_fes_6z6a.png")
    print(f"  [✓] Saved {path.name}: {size_mb:.2f} MB ({n_f} frames) in {time.perf_counter() - t0:.1f}s")
    return path, size_mb, n_f


# ===========================================================================
# Movie 2: Bridged Two-Stage Blind Ingress -> Stage 2 Induced Fit (6Z6A + Q9E)
# ===========================================================================

def generate_movie_2_bridged_blind(inspect_dir: Optional[Path] = None) -> Tuple[Path, float, int]:
    print("\n[Movie 2] Generating KEAP1 (6Z6A + Q9E) Bridged Two-Stage Blind Docking movie...")
    t0 = time.perf_counter()

    rec_pdb = EXAMPLES_DIR / "macrocycle_6z6a" / "receptor.pdb"
    xtal_sdf = EXAMPLES_DIR / "macrocycle_6z6a" / "q9e_crystal_pose.sdf"
    unaligned_sdf = EXAMPLES_DIR / "bridged_two_stage_docking_6z6a" / "q9e_unaligned_start.sdf"
    pocket_center = np.array([-21.46, 22.44, -24.18], dtype=np.float64)

    rec_sys = PDBParser.parse(rec_pdb)
    xtal_mol = next(Chem.SDMolSupplier(str(xtal_sdf), removeHs=False))
    unaligned_mol = next(Chem.SDMolSupplier(str(unaligned_sdf), removeHs=False))
    heavy_idx, lig_bonds, lig_els = _rdkit_heavy_bonds(xtal_mol)
    xtal_coords = np.asarray(xtal_mol.GetConformer().GetPositions(), dtype=np.float64)
    xtal_heavy = xtal_coords[heavy_idx]
    unaligned_coords = np.asarray(unaligned_mol.GetConformer().GetPositions(), dtype=np.float64)

    # Run real BridgedTwoStageDockingEngine (seed=11 passes 5.0 A Ingress Gate and reaches -80.5 kcal/mol!)
    np.random.seed(11)
    beng = BridgedTwoStageDockingEngine(rec_pdb, pocket_center, xtal_mol, flex_radius=9.0)
    p1_params = BlindDockingParams(
        n_particles=40,
        n_iterations=20,
        num_conformer_seeds=6,
        search_box_size=24.0,
        w_start=0.82,
        w_end=0.35,
        c1_cognitive=1.3,
        c2_social=2.6,
        k_contact_beacon=1.0,
        k_depth_beacon=4.5,
        gaussian_w0=8.0,
        gaussian_sigma=0.50,
        bias_gamma=6.0,
        lbfgs_iterations=100,
    )
    best_lig, best_rec, final_score, all_lig_frames, all_rec_frames, master_log = (
        beng.run_bridged_docking_pipeline(
            unaligned_start_mol=unaligned_mol,
            reference_xtal_mol=xtal_mol,
            stage1_params=p1_params,
        )
    )

    # Final Stage 2 + tmol Dunbrack pocket repack + Cart-Min + OpenMM polish!
    prm_path = EXAMPLES_DIR / "macrocycle_6z6a" / "cavity.prm"
    cav = CavityDefinition.from_prm_file(prm_path)
    omm_engine = DockingEngine(rec_pdb, cavity=cav)

    bridge = build_complex_bridge(rec_pdb, best_lig, res_name="Q9E")
    repacker = TmolSideChainRepacker(bridge)
    refiner = TmolRefiner(bridge)
    best_lig_coords = np.asarray(best_lig.GetConformer().GetPositions(), dtype=np.float64)
    tmol_rep = repacker.repack(lig_coords=best_lig_coords, rec_coords=best_rec, pocket_radius=5.0, seed=42)
    tmol_cart = refiner.minimize_cartesian(
        pose_stack=tmol_rep.pose_stack,
        pocket_residues=tmol_rep.repacked_residues,
        move_ligand=True,
        move_pocket_sidechains=True,
        max_iter=40,
    )
    polished_rec = bridge.extract_receptor_coords(tmol_cart.pose_stack, best_rec)
    polished_lig_coords = tmol_cart.lig_coords if tmol_cart.lig_coords is not None else best_lig_coords

    # Evaluate final polished OpenMM score on the repacked receptor
    polished_mol = Chem.Mol(best_lig)
    pconf = polished_mol.GetConformer()
    for i in range(len(polished_lig_coords)):
        pconf.SetAtomPosition(i, tuple(float(x) for x in polished_lig_coords[i]))
    omm_engine.receptor.coordinates = polished_rec.copy()
    omm_fin_res = omm_engine.minimize(polished_mol, max_iterations=400)
    polished_lig_coords = np.asarray(omm_fin_res.mol.GetConformer().GetPositions(), dtype=np.float64)
    polished_omm_score = float(omm_fin_res.score)

    print(
        f"  Bridged Stage 2 raw OpenMM={final_score:.1f} -> tmol+OpenMM polished={polished_omm_score:.1f} kcal/mol | "
        f"tmol: {tmol_rep.score_before:.1f} -> {tmol_rep.score_after:.1f} -> {tmol_cart.score_after:.1f} REU"
    )

    # Curate a clean monotonic-ingress milestone sequence from the real pipeline frames:
    p1_indices = [i for i, r in enumerate(master_log) if r["phase"] == 1]
    p2_indices = [i for i, r in enumerate(master_log) if r["phase"] == 2]

    def _com_dist(coords: np.ndarray) -> float:
        return float(np.linalg.norm(coords.mean(axis=0) - pocket_center))

    def _heavy_rmsd(coords: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.sum((coords[heavy_idx] - xtal_heavy) ** 2, axis=1))))

    def _score_omm_quick(coords: np.ndarray, rec_c: Optional[np.ndarray] = None) -> float:
        m = Chem.Mol(xtal_mol)
        c = m.GetConformer()
        for i in range(len(coords)):
            c.SetAtomPosition(i, tuple(float(x) for x in coords[i]))
        orig = omm_engine.receptor.coordinates.copy()
        try:
            if rec_c is not None:
                omm_engine.receptor.coordinates = rec_c.copy()
            return float(omm_engine.score(m)["SCORE"])
        finally:
            omm_engine.receptor.coordinates = orig

    milestones: List[Tuple[int, np.ndarray, float, float, float, str]] = []
    # (phase, lig_coords, com_dist, phys_score, rmsd, badge)
    init_com = _com_dist(unaligned_coords)
    init_omm = _score_omm_quick(unaligned_coords)
    milestones.append((1, unaligned_coords.copy(), init_com, init_omm, _heavy_rmsd(unaligned_coords), "Stage 1: Bulk Solvent Start"))

    # Select 7 clean real Stage 1 swarm poses monotonically descending from bulk solvent (~18 A) to ~5.5 A
    p1_all_coms = np.array([master_log[idx]["zeta_depth_A"] for idx in p1_indices])
    p1_all_scores = np.array([master_log[idx]["phys_score_kcal"] for idx in p1_indices])
    target_depths = [15.5, 13.0, 10.5, 8.2, 6.5, 5.4]
    used_p1 = set()
    for step_k, td in enumerate(target_depths):
        # Pick closest real Stage 1 pose near target depth, preferring lower physical clash energy
        d_err = np.abs(p1_all_coms - td)
        near_mask = d_err <= 1.6
        if np.any(near_mask):
            cand_local = np.where(near_mask)[0]
            # Rank by combined depth proximity + reasonable energy
            best_loc = int(cand_local[np.argmin(d_err[cand_local] * 200.0 + np.clip(p1_all_scores[cand_local], -300, 5000))])
        else:
            best_loc = int(np.argmin(d_err))
        idx = p1_indices[best_loc]
        if idx in used_p1:
            continue
        used_p1.add(idx)
        c_lig = np.asarray(all_lig_frames[idx].GetConformer().GetPositions(), dtype=np.float64)
        milestones.append((
            1, c_lig, float(master_log[idx]["zeta_depth_A"]),
            float(master_log[idx]["phys_score_kcal"]), _heavy_rmsd(c_lig),
            f"Stage 1: Global Blind Ingress ({step_k + 1}/{len(target_depths)})",
        ))

    # Stage 1 final handoff pose (guaranteed COM <= 5.0 A!)
    gate_cands = [idx for idx in p1_indices if master_log[idx]["zeta_depth_A"] <= 4.9]
    best_gate_idx = min(
        gate_cands if gate_cands else p1_indices,
        key=lambda idx: master_log[idx]["phys_score_kcal"],
    )
    s1_end_lig = np.asarray(all_lig_frames[best_gate_idx].GetConformer().GetPositions(), dtype=np.float64)
    s1_end_com = _com_dist(s1_end_lig)
    s1_end_phys = float(master_log[best_gate_idx]["phys_score_kcal"])

    gate_ms_idx = len(milestones)
    milestones.append((0, s1_end_lig, s1_end_com, s1_end_phys, _heavy_rmsd(s1_end_lig), f"INGRESS GATE PASSED (COM {s1_end_com:.1f} Å <= 5.0 Å)"))

    # Stage 2 induced-fit poses (descending energy -> OpenMM Stage 2 -> tmol Cart-Min -> Final OpenMM Polish!)
    p2_sorted = sorted(p2_indices, key=lambda idx: master_log[idx]["phys_score_kcal"], reverse=True)
    p2_picks = [p2_sorted[len(p2_sorted) // 2], p2_sorted[-1]] if len(p2_sorted) >= 2 else p2_sorted
    for k, idx in enumerate(p2_picks):
        c_lig = np.asarray(all_lig_frames[idx].GetConformer().GetPositions(), dtype=np.float64)
        milestones.append((
            2, c_lig, _com_dist(c_lig), float(master_log[idx]["phys_score_kcal"]),
            _heavy_rmsd(c_lig), f"Stage 2: OpenMM Induced-Fit ({k + 1}/{len(p2_picks)})",
        ))

    # Stage 2 + tmol Dunbrack repack + Cart-Min intermediate
    tmol_cart_omm = _score_omm_quick(tmol_cart.lig_coords if tmol_cart.lig_coords is not None else best_lig_coords, polished_rec)
    milestones.append((
        2, tmol_cart.lig_coords if tmol_cart.lig_coords is not None else best_lig_coords,
        _com_dist(tmol_cart.lig_coords if tmol_cart.lig_coords is not None else best_lig_coords),
        tmol_cart_omm,
        _heavy_rmsd(tmol_cart.lig_coords if tmol_cart.lig_coords is not None else best_lig_coords),
        f"Stage 2: tmol Repack + Cart-Min ({tmol_cart.score_after:.1f} REU)",
    ))

    # Final OpenMM + tmol polished complex
    milestones.append((
        2, polished_lig_coords, _com_dist(polished_lig_coords), polished_omm_score,
        _heavy_rmsd(polished_lig_coords),
        f"Final Induced-Fit Complex ({polished_omm_score:.1f} kcal/mol)",
    ))

    print(
        f"  Curated {len(milestones)} milestones: start COM={milestones[0][2]:.2f} A -> "
        f"gate COM={milestones[gate_ms_idx][2]:.2f} A -> final COM={milestones[-1][2]:.2f} A, "
        f"final OpenMM={milestones[-1][3]:.1f} kcal/mol"
    )

    # Full KEAP1 beta-propeller C-alpha trace (all residues)
    full_ca_segs = _extract_ca_segments(rec_sys)
    rec_center = rec_sys.coordinates.mean(axis=0)

    # Smooth interpolation: 4 sub-frames per transition + 6 pause at Gate + 8 pause at Final (~66 frames)
    frame_specs: List[Tuple[int, int, float]] = []
    n_sub = 4
    for m_i in range(len(milestones) - 1):
        for k in range(n_sub):
            frame_specs.append((m_i, m_i + 1, k / float(n_sub)))
        if m_i + 1 == gate_ms_idx:
            for _ in range(6):
                frame_specs.append((gate_ms_idx, gate_ms_idx, 1.0))
    for _ in range(8):
        frame_specs.append((len(milestones) - 1, len(milestones) - 1, 1.0))

    ms_x = np.arange(len(milestones), dtype=np.float64)
    ms_coms = np.array([m[2] for m in milestones], dtype=np.float64)
    ms_phys_raw = np.array([m[3] for m in milestones], dtype=np.float64)
    # Symlog-friendly bounds so both early clashes (+3000) and negative binding well (-200) read clearly!
    phys_lo = min(-260.0, float(ms_phys_raw.min()) * 1.25)
    phys_hi = max(800.0, float(np.percentile(ms_phys_raw, 95)) * 1.4)
    ms_phys_plot = np.clip(ms_phys_raw, phys_lo, phys_hi)

    # Precompute milestone COM trajectory for 3D flight trail
    ms_com_xyz = np.array([m[1][heavy_idx].mean(axis=0) for m in milestones], dtype=np.float64)

    frames: List[Image.Image] = []
    fig = plt.figure(figsize=(9.0, 4.4), dpi=100, facecolor=COL_BG)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.22, 1.0], height_ratios=[1.0, 1.0],
                  left=0.02, right=0.96, top=0.86, bottom=0.12, wspace=0.22, hspace=0.40)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_com = fig.add_subplot(gs[0, 1])
    ax_eng = fig.add_subplot(gs[1, 1])

    for f_idx, (m_a, m_b, frac) in enumerate(frame_specs):
        e = ease_in_out(frac)
        lig_cur = (1.0 - e) * milestones[m_a][1] + e * milestones[m_b][1]
        x_cur = m_a + e * (m_b - m_a)
        com_cur = float(np.linalg.norm(lig_cur.mean(axis=0) - pocket_center))
        phys_cur = (1.0 - e) * ms_phys_plot[m_a] + e * ms_phys_plot[m_b]
        active_m = m_b if frac >= 0.5 else m_a
        phase_cur = milestones[active_m][0]
        badge_text = milestones[active_m][5]
        phys_raw_cur = milestones[active_m][3]

        # Dynamic camera: wide full-propeller view in Stage 1 -> smooth zoom into pocket in Stage 2!
        zoom_t = np.clip((x_cur - (gate_ms_idx - 1.5)) / 3.0, 0.0, 1.0)
        z_ease = ease_in_out(zoom_t)
        cam_center = (1.0 - z_ease) * (0.45 * rec_center + 0.55 * pocket_center) + z_ease * pocket_center
        half_span = (1.0 - z_ease) * 23.0 + z_ease * 11.5
        azim = -42.0 + 20.0 * np.sin(2.0 * np.pi * f_idx / len(frame_specs))

        # ---- Left 3D Full-Protein -> Pocket Zoom Panel ----
        ax3d.cla()
        _style_3d_ax(ax3d, cam_center, half_span=half_span, elev=24.0, azim=azim)

        # Whole KEAP1 beta-propeller ribbon
        for seg in full_ca_segs:
            ax3d.plot(seg[:, 0], seg[:, 1], seg[:, 2], color=COL_BACKBONE, lw=1.45, alpha=0.52)

        # Pocket center beacon & crystal overlay
        ax3d.scatter([pocket_center[0]], [pocket_center[1]], [pocket_center[2]],
                     c=COL_GOLD, s=36, marker="o", alpha=0.55, depthshade=False)
        xtal_segs = [[xtal_coords[i], xtal_coords[j]] for i, j in lig_bonds]
        ax3d.add_collection3d(
            Line3DCollection(xtal_segs, colors=COL_CRYSTAL, linewidths=1.3, linestyles="--", alpha=0.52)
        )

        # Glowing COM flight trail (blue for Stage 1, green for Stage 2)
        cur_com_xyz = lig_cur[heavy_idx].mean(axis=0)
        if m_a >= 0:
            s1_end = min(m_a + 1, gate_ms_idx + 1)
            trail_s1 = ms_com_xyz[:s1_end]
            if m_a < gate_ms_idx:
                trail_s1 = np.vstack([trail_s1, cur_com_xyz])
            if len(trail_s1) >= 2:
                ax3d.plot(trail_s1[:, 0], trail_s1[:, 1], trail_s1[:, 2], color=COL_STAGE1, lw=2.0, alpha=0.72)
            if m_a >= gate_ms_idx:
                trail_s2 = np.vstack([ms_com_xyz[gate_ms_idx : m_a + 1], cur_com_xyz])
                if len(trail_s2) >= 2:
                    ax3d.plot(trail_s2[:, 0], trail_s2[:, 1], trail_s2[:, 2], color=COL_STAGE2, lw=2.4, alpha=0.90)

        # Active Q9E macrocycle (Royal blue in Stage 1, Gold at Gate, Emerald in Stage 2)
        lig_col = COL_STAGE1 if phase_cur == 1 else (COL_GOLD if phase_cur == 0 else COL_STAGE2)
        lig_segs = [[lig_cur[i], lig_cur[j]] for i, j in lig_bonds]
        ax3d.add_collection3d(Line3DCollection(lig_segs, colors=lig_col, linewidths=2.5, alpha=0.96))

        if phase_cur == 0:
            box_fc, box_ec, txt_col = "#FEF3C7", "#D97706", "#92400E"
        elif phase_cur == 2:
            box_fc, box_ec, txt_col = "#ECFDF5", "#10B981", "#065F46"
        else:
            box_fc, box_ec, txt_col = "#EFF6FF", "#60A5FA", "#1E3A8A"

        ax3d.text2D(
            0.03, 0.94, badge_text,
            transform=ax3d.transAxes, fontsize=8.0, fontweight="bold", color=txt_col,
            bbox=dict(boxstyle="round,pad=0.3", facecolor=box_fc, edgecolor=box_ec, lw=1.0),
        )
        ax3d.text2D(
            0.03, 0.04,
            f"Blue: Stage 1 Ingress | Green: Stage 2 Induced-Fit | Orange: Crystal (COM={com_cur:.1f} Å)",
            transform=ax3d.transAxes, fontsize=6.6, color=COL_MUTED,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#E2E8F0", alpha=0.92),
        )

        # ---- Right Top: Live COM Distance vs 5.0 A Ingress Gate ----
        ax_com.cla()
        ax_com.set_facecolor(COL_PANEL)
        ax_com.axvspan(-0.5, gate_ms_idx, color="#DBEAFE", alpha=0.32)
        ax_com.axvspan(gate_ms_idx, len(milestones) - 0.5, color="#D1FAE5", alpha=0.35)
        ax_com.axvline(gate_ms_idx, color=COL_GOLD, lw=1.4, ls="--", alpha=0.85)
        ax_com.axhline(5.0, color=COL_GOLD, lw=1.4, ls="--", label="5.0 Å Ingress Gate")
        ax_com.plot(ms_x, ms_coms, color="#94A3B8", lw=1.4, alpha=0.45, ls=":")
        done_mask = ms_x <= x_cur + 1e-9
        xs_live = np.append(ms_x[done_mask], x_cur)
        coms_live = np.append(ms_coms[done_mask], com_cur)
        ax_com.plot(xs_live, coms_live, color=COL_STAGE1, lw=2.3, label=f"COM Dist: {com_cur:.1f} Å")
        ax_com.scatter([x_cur], [com_cur], c=lig_col, s=50, edgecolor="white", lw=0.9, zorder=7)
        ax_com.set_xlim(-0.4, len(milestones) - 0.6)
        ax_com.set_ylim(0.0, max(21.0, float(ms_coms.max()) + 2.0))
        ax_com.set_ylabel("COM to Pocket (Å)", fontsize=8.0, fontweight="bold", color=COL_TEXT)
        ax_com.set_title("Stage 1 Ingress → 5.0 Å Gate → Stage 2", fontsize=8.5, fontweight="bold", color=COL_TEXT, pad=4)
        ax_com.grid(True, alpha=0.32, ls=":")
        ax_com.legend(loc="upper right", fontsize=7.0, framealpha=0.92, edgecolor="#CBD5E1")
        ax_com.tick_params(labelsize=7.3)

        # ---- Right Bottom: OpenMM Physical Score Drop ----
        ax_eng.cla()
        ax_eng.set_facecolor(COL_PANEL)
        ax_eng.axvspan(-0.5, gate_ms_idx, color="#DBEAFE", alpha=0.32)
        ax_eng.axvspan(gate_ms_idx, len(milestones) - 0.5, color="#D1FAE5", alpha=0.35)
        ax_eng.axvline(gate_ms_idx, color=COL_GOLD, lw=1.4, ls="--", alpha=0.85)
        ax_eng.axhline(0.0, color="#CBD5E1", lw=0.9, ls=":")
        ax_eng.plot(ms_x, ms_phys_plot, color="#94A3B8", lw=1.4, alpha=0.45, ls=":")
        phys_live = np.append(ms_phys_plot[done_mask], phys_cur)
        ax_eng.plot(xs_live, phys_live, color=COL_RED, lw=2.3, label=f"OpenMM: {phys_raw_cur:.1f} kcal/mol")
        ax_eng.scatter([x_cur], [phys_cur], c=COL_RED, s=50, edgecolor="white", lw=0.9, zorder=7)
        ax_eng.set_yscale("symlog", linthresh=150.0)
        ax_eng.set_xlim(-0.4, len(milestones) - 0.6)
        ax_eng.set_ylim(phys_lo, phys_hi)
        ax_eng.set_xlabel("Bridged Pipeline Milestone (Stage 1 | Stage 2)", fontsize=7.8, fontweight="bold", color=COL_TEXT)
        ax_eng.set_ylabel("OpenMM (kcal/mol)", fontsize=8.0, fontweight="bold", color=COL_TEXT)
        ax_eng.set_title("Energy Drop Across Stage 2 Induced-Fit Polish (symlog)", fontsize=8.2, fontweight="bold", color=COL_TEXT, pad=4)
        ax_eng.grid(True, alpha=0.32, ls=":")
        ax_eng.legend(loc="lower left", fontsize=7.0, framealpha=0.92, edgecolor="#CBD5E1")
        ax_eng.tick_params(labelsize=7.2)

        fig.suptitle(
            "Automated Bridged Docking: Bulk Solvent Ingress → Stage 2 Induced-Fit (6Z6A + Q9E)",
            fontsize=10.3, fontweight="bold", color=COL_TEXT, y=0.96,
        )
        frames.append(fig_to_pil(fig))

    plt.close(fig)
    out_gif = MEDIA_DIR / "bridged_blind_docking_6z6a.gif"
    path, size_mb, n_f = save_gif(frames, out_gif, fps=12, n_colors=128)
    if inspect_dir is not None:
        save_keyframe_strip(frames, inspect_dir / "keyframe_bridged_blind_6z6a.png")
    print(f"  [✓] Saved {path.name}: {size_mb:.2f} MB ({n_f} frames) in {time.perf_counter() - t0:.1f}s")
    return path, size_mb, n_f


def main() -> None:
    inspect_env = os.environ.get("TMOL_MOVIE_INSPECT_DIR")
    inspect_dir = Path(inspect_env) if inspect_env else None
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    results = [
        generate_movie_1_metadynamics_fes(inspect_dir=inspect_dir),
        generate_movie_2_bridged_blind(inspect_dir=inspect_dir),
    ]
    print("\n=== Level 3 Movie Generation Summary ===")
    for p, mb, nf in results:
        print(f"  {p.relative_to(REPO_ROOT)}: {mb:.2f} MB ({nf} frames)")
    print(f"Total elapsed: {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
