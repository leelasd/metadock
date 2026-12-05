#!/usr/bin/env python3
"""
Generate two lightweight (<1.5 MB, 900x440 px, 12 fps) educational GIF movies
for README.md showcasing openmm-dock + tmol:

  1. docs/media/kinematics_macrocycle_ik_6z6a.gif
       Level 2: Macrocycle Inverse Kinematics (TwoTierMacrocycleEngine / DLS
       loop closure on 64-atom Q9E) + ReceptorSideChainKinematics (chi1-chi4 FK
       on KEAP1 6Z6A) with live OpenMM ligand scoring + tmol receptor-internal
       beta2016 energy (TmolScore(mode="receptor", subtract_reference=True)).
  2. docs/media/rna_docking_1nem.gif
       Level 1/4: RNA Aptamer Docking — hexacationic Neomycin B docking into
       the anionic major groove of the 23-nt 1NEM RNA hairpin via OpenMM
       DockingEngine, paired with tmol's native RNA na_torsion / beta2016
       receptor scoring breakdown.

Requires: matplotlib, Pillow, openmm-dock[tmol].
Usage:
    .venv/bin/python scripts/generate_kinematics_rna_movies.py
"""
from __future__ import annotations

import os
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
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
from PIL import Image
from rdkit import Chem
from rdkit.Geometry import Point3D
from scipy.spatial.transform import Rotation as ScipyRotation

from openmm_dock.cavity import CavityDefinition
from openmm_dock.core import Mol2Parser, PDBParser, SDFParser
from openmm_dock.engine import DockingEngine
from openmm_dock.inverse_kinematics import TwoTierMacrocycleEngine
from openmm_dock.receptor_kinematics import ReceptorSideChainKinematics
from openmm_dock.tether import TetherConstraint
from openmm_dock.tmol_bridge import build_complex_bridge
from openmm_dock.tmol_scoring import TmolScore

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "test_examples"
MEDIA_DIR = REPO_ROOT / "docs" / "media"

# Consistent scientific color palette matching generate_readme_movies.py
COL_BG = "#FFFFFF"
COL_PANEL = "#F8FAFC"
COL_BACKBONE = "#94A3B8"
COL_RING_IK = "#C026D3"      # Vivid magenta for macrocycle ring
COL_EXO_FK = "#0284C7"       # Crisp sky blue for exocyclic arms
COL_CLOSURE = "#F59E0B"      # Bright gold for IK closure bond
COL_SC_FLEX = "#059669"      # Emerald green for flexing sidechains
COL_SC_GHOST = "#FDBA74"     # Pale orange ghost for initial sidechains
COL_RNA_RIBBON = "#0F766E"   # Deep teal for RNA phosphate-sugar ribbon
COL_RNA_PHOS = "#7C3AED"     # Violet for anionic RNA phosphates
COL_RNA_BASE = "#94A3B8"     # Cool slate for stacked RNA bases
COL_NEO_CARBON = "#EA580C"   # Warm coral-orange for Neomycin B
COL_NEO_AMINE = "#2563EB"    # Royal blue for cationic -NH3+ amines
COL_OPENMM = "#DC2626"       # Crimson for OpenMM energy
COL_POLAR = "#2563EB"        # Blue for polar / electrostatic
COL_TMOL = "#D97706"         # Amber-orange for tmol receptor dE
COL_RMSD = "#0D9488"         # Teal for RMSD
COL_TEXT = "#0F172A"
COL_MUTED = "#475569"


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
    """Save RGB frames as an optimized adaptive-palette GIF."""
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
    """Save a 3-frame strip (start, middle, end) for visual inspection."""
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


def _style_2d_ax(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#64748B")
    ax.spines["bottom"].set_color("#64748B")
    ax.tick_params(colors=COL_TEXT, labelsize=8.0)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)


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


def _residue_heavy_bonds(coords: np.ndarray, atom_indices: Sequence[int]) -> List[Tuple[int, int]]:
    bonds: List[Tuple[int, int]] = []
    n = len(atom_indices)
    for i in range(n):
        for j in range(i + 1, n):
            ai, aj = atom_indices[i], atom_indices[j]
            if float(np.linalg.norm(coords[ai] - coords[aj])) <= 1.92:
                bonds.append((ai, aj))
    return bonds


def _mol_with_coords(template_mol: Chem.Mol, coords: np.ndarray) -> Chem.Mol:
    mol_copy = Chem.Mol(template_mol)
    conf = mol_copy.GetConformer()
    for i in range(mol_copy.GetNumAtoms()):
        p = coords[i]
        conf.SetAtomPosition(i, Point3D(float(p[0]), float(p[1]), float(p[2])))
    return mol_copy


# ===========================================================================
# Movie 1: Macrocycle IK + Sidechain FK + Hybrid OpenMM/tmol (6Z6A + Q9E)
# ===========================================================================

def generate_movie_kinematics_macrocycle_6z6a(
    inspect_dir: Optional[Path] = None,
) -> Dict[str, object]:
    print("\n[Movie 1] Generating KEAP1 (6Z6A) + Q9E Macrocycle IK & Sidechain FK movie...")
    t0 = time.perf_counter()

    rec_pdb = EXAMPLES_DIR / "macrocycle_6z6a" / "receptor.pdb"
    lig_sdf = EXAMPLES_DIR / "macrocycle_6z6a" / "q9e_crystal_pose.sdf"

    rec_sys = PDBParser.parse(rec_pdb)
    lig_mol = SDFParser.load_molecules(lig_sdf)[0]
    base_lig = np.asarray(lig_mol.GetConformer().GetPositions(), dtype=np.float64)
    pocket_center = base_lig.mean(axis=0)

    cav = CavityDefinition(
        center=pocket_center,
        radius=12.0,
        min_coords=pocket_center - 12.0,
        max_coords=pocket_center + 12.0,
        name="6Z6A_Q9E_pocket",
    )
    engine = DockingEngine(receptor_path=rec_pdb, cavity=cav)
    two_tier = TwoTierMacrocycleEngine(lig_mol)
    ik = two_tier.ik_engine
    rec_kin = ReceptorSideChainKinematics(rec_pdb, pocket_center=pocket_center, flex_radius=7.5)

    # Receptor-only tmol beta2016 scorer (zero double-counting hybrid partner!)
    rec_bridge = build_complex_bridge(rec_pdb, ligand=None)
    tmol_rec_scorer = TmolScore(rec_bridge, mode="receptor", subtract_reference=True)

    # Identify heavy bonds in Q9E split into: ring bonds, closure bond, exocyclic bonds
    ring_set = set(ik.ring_atoms)
    cut_edge = (min(ik.cut_a1, ik.cut_a2), max(ik.cut_a1, ik.cut_a2))
    ring_bonds: List[Tuple[int, int]] = []
    exo_bonds: List[Tuple[int, int]] = []
    for b in lig_mol.GetBonds():
        a1, a2 = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if lig_mol.GetAtomWithIdx(a1).GetAtomicNum() <= 1 or lig_mol.GetAtomWithIdx(a2).GetAtomicNum() <= 1:
            continue
        pair = (min(a1, a2), max(a1, a2))
        if pair == cut_edge:
            continue
        if a1 in ring_set and a2 in ring_set:
            ring_bonds.append((a1, a2))
        else:
            exo_bonds.append((a1, a2))

    # Build real 60-frame trajectory across 3 physical phases
    n_frames = 60
    n_p1, n_p2 = 22, 22
    n_p3 = n_frames - n_p1 - n_p2  # 16

    driver1 = 1
    driver2 = max(2, ik.num_joints // 2)
    n_exo = min(4, len(two_tier.exo_joints))
    flex_res_list = rec_kin.flex_residues[:8]

    lig_traj: List[np.ndarray] = []
    rec_traj: List[np.ndarray] = []
    phase_labels: List[str] = []
    closure_lens: List[float] = []
    closure_errs: List[float] = []
    omm_scores: List[float] = []
    tmol_rec_des: List[float] = []

    # OpenMM single context reused across frames for speed
    import openmm as mm
    from openmm import unit

    system, _, lig_start, lig_n = engine._build_system(lig_mol)
    integrator = mm.VerletIntegrator(1.0 * unit.femtoseconds)
    context = (
        mm.Context(system, integrator, engine.platform)
        if engine.platform
        else mm.Context(system, integrator)
    )

    try:
        for f_idx in range(n_frames):
            if f_idx < n_p1:
                # Phase 1: Macrocycle Ring IK Breathing (pocket static)
                u = f_idx / float(n_p1)
                t_ang = 2.0 * np.pi * u
                d_angles = {
                    driver1: float(np.sin(t_ang) * np.radians(15.0)),
                    driver2: float(np.sin(2.0 * t_ang) * np.radians(10.0)),
                }
                c_lig, gap_err, _ = ik.solve_loop_closure(base_lig, driver_angles=d_angles)
                c_rec = rec_kin.base_coords.copy()
                phase_labels.append("Phase 1: Ring IK Breathing")
            elif f_idx < n_p1 + n_p2:
                # Phase 2: Exocyclic Arms FK + Receptor chi1-chi4 Sidechain FK
                u = (f_idx - n_p1) / float(n_p2)
                t_ang = 2.0 * np.pi * u
                # Gentle ring flex + smooth exocyclic arm articulation
                d_angles = {
                    driver1: float(np.sin(t_ang) * np.radians(9.0)),
                    driver2: float(np.cos(t_ang) * np.radians(7.0)),
                }
                c_lig, gap_err, _ = ik.solve_loop_closure(base_lig, driver_angles=d_angles)
                for j_idx in range(n_exo):
                    ang = float(np.sin(t_ang + j_idx * 0.9) * np.radians(18.0))
                    c_lig = two_tier.apply_exocyclic_rotation(c_lig, j_idx, ang)
                # Sidechain FK wave on pocket residues (smooth chi1/chi2 breathing)
                env = float(np.sin(np.pi * u))
                chi_pert: Dict[Tuple[str, int, int], float] = {}
                for r_i, res in enumerate(flex_res_list):
                    sign = 1.0 if r_i % 2 == 0 else -1.0
                    for joint in res.chi_joints[:2]:
                        amp_deg = 12.0 if joint.chi_idx == 1 else 18.0
                        chi_pert[(res.res_name, res.res_num, joint.chi_idx)] = (
                            sign * env * np.radians(amp_deg) * float(np.sin(t_ang + 0.55 * r_i))
                        )
                c_rec = rec_kin.forward_kinematics_sidechains(chi_pert)
                phase_labels.append("Phase 2: Exocyclic + χ FK")
            else:
                # Phase 3: Coupled Damped Relaxation into Bound Minimum
                u = (f_idx - n_p1 - n_p2) / float(max(1, n_p3 - 1))
                decay = 1.0 - ease_in_out(u)
                t_ang = 2.0 * np.pi * u
                d_angles = {
                    driver1: float(np.sin(t_ang) * np.radians(11.0) * decay),
                    driver2: float(np.cos(t_ang) * np.radians(8.0) * decay),
                }
                c_lig, gap_err, _ = ik.solve_loop_closure(base_lig, driver_angles=d_angles)
                for j_idx in range(min(3, n_exo)):
                    ang = float(np.cos(t_ang + j_idx) * np.radians(12.0) * decay)
                    c_lig = two_tier.apply_exocyclic_rotation(c_lig, j_idx, ang)
                chi_pert = {}
                for r_i, res in enumerate(flex_res_list):
                    for joint in res.chi_joints[:1]:
                        chi_pert[(res.res_name, res.res_num, joint.chi_idx)] = (
                            float(np.sin(t_ang + r_i) * np.radians(9.0) * decay)
                        )
                c_rec = rec_kin.forward_kinematics_sidechains(chi_pert)
                phase_labels.append("Phase 3: Coupled Settle")

            closure_d = float(np.linalg.norm(c_lig[ik.cut_a1] - c_lig[ik.cut_a2]))
            closure_lens.append(closure_d)
            closure_errs.append(float(abs(closure_d - ik.target_bond_length)))

            # Evaluate live OpenMM energy against live flexed receptor coordinates
            all_pos = np.vstack([c_rec, c_lig]) * 0.1  # Å -> nm
            context.setPositions(all_pos * unit.nanometers)
            scores = engine._extract_decomposed_scores(context, lig_mol)
            omm_scores.append(float(scores["SCORE"]))

            # Evaluate live tmol receptor-internal ΔE (REU)
            de_rec = tmol_rec_scorer.score(rec_coords=c_rec)
            tmol_rec_des.append(float(de_rec))

            lig_traj.append(c_lig)
            rec_traj.append(c_rec)
    finally:
        del context, integrator

    # Precompute static 3D geometry helpers
    ca_segs = _extract_ca_segments(rec_sys, pocket_center, radius=13.5)
    sc_bond_lists = [
        _residue_heavy_bonds(rec_kin.base_coords, r.all_atom_indices)
        for r in flex_res_list
    ]
    # Static ghost sidechain segments
    ghost_sc_segs = [
        (rec_kin.base_coords[a], rec_kin.base_coords[b])
        for bonds in sc_bond_lists
        for (a, b) in bonds
    ]

    max_closure_err = max(closure_errs)
    omm_arr = np.array(omm_scores)
    tmol_arr = np.array(tmol_rec_des)
    omm_span = max(30.0, float(np.max(omm_arr) - np.min(omm_arr)))
    omm_ymin = float(np.min(omm_arr)) - 0.12 * omm_span
    omm_ymax = float(np.max(omm_arr)) + 0.30 * omm_span
    tmol_span = max(8.0, float(np.max(tmol_arr) - np.min(tmol_arr)))
    tmol_ymin = float(np.min(tmol_arr)) - 0.12 * tmol_span
    tmol_ymax = float(np.max(tmol_arr)) + 0.32 * tmol_span

    # Render frames at exact 900x440 px (9.0 x 4.4 in @ 100 dpi)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "figure.facecolor": COL_BG,
            "axes.facecolor": COL_BG,
        }
    )
    pil_frames: List[Image.Image] = []
    fig = plt.figure(figsize=(9.0, 4.4), dpi=100)
    gs = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.16, 1.0],
        height_ratios=[0.78, 1.22],
        left=0.02,
        right=0.91,
        top=0.86,
        bottom=0.12,
        wspace=0.22,
        hspace=0.40,
    )
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_top = fig.add_subplot(gs[0, 1])
    ax_bot = fig.add_subplot(gs[1, 1])
    ax_bot_r = ax_bot.twinx()

    fig.suptitle(
        "Macrocycle Inverse Kinematics & Receptor χ₁–χ₄ FK  (KEAP1 6Z6A + 64-Atom Q9E)",
        fontsize=11.0,
        fontweight="bold",
        color=COL_TEXT,
        y=0.96,
    )

    xs_all = np.arange(n_frames)
    target_bl = ik.target_bond_length

    for f_idx in range(n_frames):
        ax3d.cla()
        ax_top.cla()
        ax_bot.cla()
        ax_bot_r.cla()

        c_lig = lig_traj[f_idx]
        c_rec = rec_traj[f_idx]
        azim = 32.0 + 48.0 * (f_idx / float(n_frames))
        _style_3d_ax(ax3d, pocket_center, half_span=9.4, elev=22.0, azim=azim)

        # 1. Receptor pocket CA backbone trace
        for seg in ca_segs:
            ax3d.plot(seg[:, 0], seg[:, 1], seg[:, 2], color=COL_BACKBONE, lw=1.4, alpha=0.55)

        # 2. Ghost reference sidechains & live flexing sidechains
        if ghost_sc_segs:
            ax3d.add_collection3d(
                Line3DCollection(ghost_sc_segs, colors=COL_SC_GHOST, linewidths=0.9, alpha=0.40)
            )
        live_sc_segs = [
            (c_rec[a], c_rec[b])
            for bonds in sc_bond_lists
            for (a, b) in bonds
        ]
        if live_sc_segs:
            ax3d.add_collection3d(
                Line3DCollection(live_sc_segs, colors=COL_SC_FLEX, linewidths=1.7, alpha=0.88)
            )

        # 3. Q9E Macrocycle: exocyclic arms (cyan), ring backbone (magenta), IK closure bond (gold)
        exo_segs = [(c_lig[a], c_lig[b]) for (a, b) in exo_bonds]
        ring_segs = [(c_lig[a], c_lig[b]) for (a, b) in ring_bonds]
        if exo_segs:
            ax3d.add_collection3d(
                Line3DCollection(exo_segs, colors=COL_EXO_FK, linewidths=2.0, alpha=0.92)
            )
        if ring_segs:
            ax3d.add_collection3d(
                Line3DCollection(ring_segs, colors=COL_RING_IK, linewidths=3.0, alpha=0.98)
            )
        p_c1, p_c2 = c_lig[ik.cut_a1], c_lig[ik.cut_a2]
        ax3d.plot(
            [p_c1[0], p_c2[0]],
            [p_c1[1], p_c2[1]],
            [p_c1[2], p_c2[2]],
            color=COL_CLOSURE,
            lw=4.2,
            zorder=10,
        )
        ax3d.scatter(
            [p_c1[0], p_c2[0]],
            [p_c1[1], p_c2[1]],
            [p_c1[2], p_c2[2]],
            color=COL_CLOSURE,
            edgecolors=COL_TEXT,
            s=46,
            linewidths=0.8,
            zorder=11,
        )

        # 3D overlays (stage pill + color key)
        ax3d.text2D(
            0.03,
            0.95,
            f"{phase_labels[f_idx]}  (Frame {f_idx + 1}/{n_frames})",
            transform=ax3d.transAxes,
            fontsize=8.3,
            fontweight="bold",
            color=COL_TEXT,
            va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E1", alpha=0.94),
        )
        ax3d.text2D(
            0.03,
            0.03,
            f"Ring (magenta) • Exocyclic (cyan)\nClosure bond (gold: {closure_lens[f_idx]:.4f} Å) • χ FK (green)",
            transform=ax3d.transAxes,
            fontsize=7.0,
            color=COL_MUTED,
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#E2E8F0", alpha=0.92),
        )

        # --- Top-right plot: Macrocycle closure bond length ---
        ax_top.axvspan(0, n_p1 - 1, color="#FDF4FF", alpha=0.65)
        ax_top.axvspan(n_p1 - 1, n_p1 + n_p2 - 1, color="#ECFDF5", alpha=0.65)
        ax_top.axvspan(n_p1 + n_p2 - 1, n_frames - 1, color="#EFF6FF", alpha=0.65)
        ax_top.axhline(target_bl, color="#64748B", ls="--", lw=1.0, label=f"Target ({target_bl:.2f} Å)")
        ax_top.plot(
            xs_all[: f_idx + 1],
            closure_lens[: f_idx + 1],
            color=COL_CLOSURE,
            lw=2.2,
            label="IK closure bond",
        )
        ax_top.scatter(
            [f_idx], [closure_lens[f_idx]], color=COL_CLOSURE, edgecolors=COL_TEXT, s=36, zorder=6
        )
        _style_2d_ax(ax_top)
        ax_top.set_xlim(0, n_frames - 1)
        ax_top.set_ylim(target_bl - 0.12, target_bl + 0.12)
        ax_top.set_ylabel("Closure (Å)", fontsize=8.4, color=COL_TEXT)
        ax_top.set_xticklabels([])
        ax_top.set_title(
            f"DLS Ring Closure Sealed  (max |Δ| = {max_closure_err:.5f} Å)",
            fontsize=8.8,
            fontweight="bold",
            color=COL_TEXT,
            pad=5,
        )
        ax_top.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.92, ncol=2)

        # --- Bottom-right plot: Dual-axis OpenMM Ligand + tmol Receptor ΔE ---
        ax_bot.axvspan(0, n_p1 - 1, color="#FDF4FF", alpha=0.55)
        ax_bot.axvspan(n_p1 - 1, n_p1 + n_p2 - 1, color="#ECFDF5", alpha=0.55)
        ax_bot.axvspan(n_p1 + n_p2 - 1, n_frames - 1, color="#EFF6FF", alpha=0.55)

        omm_clip = np.clip(omm_arr[: f_idx + 1], omm_ymin, omm_ymax)
        tmol_clip = np.clip(tmol_arr[: f_idx + 1], tmol_ymin, tmol_ymax)

        l1 = ax_bot.plot(
            xs_all[: f_idx + 1],
            omm_clip,
            color=COL_OPENMM,
            lw=2.0,
            label="OpenMM Ligand (kcal/mol)",
        )
        ax_bot.scatter([f_idx], [omm_clip[-1]], color=COL_OPENMM, edgecolors=COL_TEXT, s=34, zorder=6)
        _style_2d_ax(ax_bot)
        ax_bot.set_xlim(0, n_frames - 1)
        ax_bot.set_ylim(omm_ymin, omm_ymax)
        ax_bot.set_xlabel("Kinematic Trajectory Frame  (P1: Ring IK | P2: Exo+χ FK | P3: Settle)", fontsize=7.6)
        ax_bot.set_ylabel("OpenMM (kcal/mol)", fontsize=8.3, color=COL_OPENMM)
        ax_bot.tick_params(axis="y", labelcolor=COL_OPENMM, labelsize=7.8)

        l2 = ax_bot_r.plot(
            xs_all[: f_idx + 1],
            tmol_clip,
            color=COL_TMOL,
            lw=1.9,
            ls="--",
            label="tmol Receptor ΔE (REU)",
        )
        ax_bot_r.scatter([f_idx], [tmol_clip[-1]], color=COL_TMOL, edgecolors=COL_TEXT, s=30, zorder=6)
        ax_bot_r.spines["top"].set_visible(False)
        ax_bot_r.spines["left"].set_visible(False)
        ax_bot_r.spines["right"].set_visible(True)
        ax_bot_r.spines["right"].set_color(COL_TMOL)
        ax_bot_r.yaxis.set_label_position("right")
        ax_bot_r.yaxis.tick_right()
        ax_bot_r.set_ylim(tmol_ymin, tmol_ymax)
        ax_bot_r.set_ylabel("tmol ΔE_rec (REU)", fontsize=8.3, color=COL_TMOL)
        ax_bot_r.tick_params(axis="y", labelcolor=COL_TMOL, labelsize=7.8)

        ax_bot.set_title(
            f"Hybrid Energy: OpenMM={omm_scores[f_idx]:.1f} kcal/mol | tmol ΔE={tmol_rec_des[f_idx]:+.1f} REU",
            fontsize=8.3,
            fontweight="bold",
            color=COL_TEXT,
            pad=5,
        )
        lines = l1 + l2
        ax_bot.legend(
            lines,
            [ln.get_label() for ln in lines],
            loc="upper left",
            fontsize=6.9,
            frameon=True,
            framealpha=0.92,
        )

        pil_frames.append(fig_to_pil(fig))

    plt.close(fig)

    out_gif = MEDIA_DIR / "kinematics_macrocycle_ik_6z6a.gif"
    path, size_mb, n_out = save_gif(pil_frames, out_gif, fps=12, n_colors=128)
    if inspect_dir is not None:
        save_keyframe_strip(pil_frames, inspect_dir / "strip_kinematics_macrocycle_ik_6z6a.png")

    dt = time.perf_counter() - t0
    print(
        f"  [✓] Saved {path.name}: {size_mb:.2f} MB ({n_out} frames, {dt:.1f}s) | "
        f"max closure err={max_closure_err:.6f} A | "
        f"OpenMM range=[{min(omm_scores):.1f}, {max(omm_scores):.1f}] | "
        f"tmol ΔE_rec range=[{min(tmol_rec_des):.1f}, {max(tmol_rec_des):.1f}] REU"
    )
    return {
        "path": str(path),
        "size_mb": round(size_mb, 3),
        "frames": n_out,
        "target_bond_length_A": round(target_bl, 4),
        "max_closure_err_A": round(max_closure_err, 6),
        "n_ring_atoms": len(ik.ring_atoms),
        "n_ring_joints": ik.num_joints,
        "n_exo_joints": len(two_tier.exo_joints),
        "n_flex_residues": len(flex_res_list),
        "openmm_min_kcal": round(float(min(omm_scores)), 2),
        "openmm_max_kcal": round(float(max(omm_scores)), 2),
        "tmol_rec_de_max_reu": round(float(max(tmol_rec_des)), 2),
    }


# ===========================================================================
# Movie 2: RNA Aptamer Docking — 1NEM RNA Hairpin + Neomycin B
# ===========================================================================

def _extract_rna_geometry(rec_sys) -> Tuple[np.ndarray, np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
    """Return (ribbon_pts[M,3], phosphorus_pts[K,3], base_bond_segs) for an RNA MolecularSystem."""
    # Group heavy atoms by residue_idx in sequence order
    by_res: Dict[int, Dict[str, np.ndarray]] = {}
    res_order: List[int] = []
    heavy_by_res: Dict[int, List[Tuple[str, np.ndarray]]] = {}

    for a in rec_sys.atoms:
        rid = int(a.residue_idx)
        if rid not in by_res:
            by_res[rid] = {}
            heavy_by_res[rid] = []
            res_order.append(rid)
        aname = a.name.strip().upper()
        el = a.element.strip().upper()
        # Infer element cleanly if Mol2Parser placed atom name in .element
        if el.startswith("H") or (aname and aname[0] == "H"):
            continue
        by_res[rid][aname] = a.coord
        heavy_by_res[rid].append((aname, a.coord))

    ribbon_pts: List[np.ndarray] = []
    p_pts: List[np.ndarray] = []
    for rid in res_order:
        amap = by_res[rid]
        if "P" in amap:
            ribbon_pts.append(amap["P"])
            p_pts.append(amap["P"])
        for anchor in ("C4'", "C4*", "C3'", "C3*"):
            if anchor in amap:
                ribbon_pts.append(amap[anchor])
                break

    # Nucleobase & sugar heavy-atom bonds (excluding phosphate oxygens for clarity)
    backbone_skip = {"P", "OP1", "OP2", "O1P", "O2P", "O5'", "O5*", "O3'", "O3*"}
    base_segs: List[Tuple[np.ndarray, np.ndarray]] = []
    for rid in res_order:
        pts = [coord for (name, coord) in heavy_by_res[rid] if name not in backbone_skip]
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                if float(np.linalg.norm(pts[i] - pts[j])) <= 1.65:
                    base_segs.append((pts[i], pts[j]))

    return (
        np.array(ribbon_pts, dtype=np.float64),
        np.array(p_pts, dtype=np.float64),
        base_segs,
    )


def generate_movie_rna_docking_1nem(
    inspect_dir: Optional[Path] = None,
) -> Dict[str, object]:
    print("\n[Movie 2] Generating 1NEM RNA Aptamer + Neomycin B docking movie...")
    t0 = time.perf_counter()

    rna_dir = EXAMPLES_DIR / "rna_docking_example" / "1nem"
    rec_mol2 = rna_dir / "1nem_rdock.mol2"
    lig_sd = rna_dir / "1nem_lig.sd"
    prm_path = rna_dir / "1nem_rdock.prm"

    rec_sys = Mol2Parser.parse(rec_mol2)
    cav = CavityDefinition.from_prm_file(prm_path)
    engine = DockingEngine(receptor_path=rec_mol2, cavity=cav)
    xtal_mol = SDFParser.load_molecules(lig_sd)[0]
    xtal_coords = np.asarray(xtal_mol.GetConformer().GetPositions(), dtype=np.float64)
    heavy_idx = [a.GetIdx() for a in xtal_mol.GetAtoms() if a.GetAtomicNum() > 1]
    amine_idx = [
        a.GetIdx()
        for a in xtal_mol.GetAtoms()
        if a.GetAtomicNum() == 7  # 6 protonated -NH3+ amines on Neomycin B
    ]
    heavy_set = set(heavy_idx)
    lig_bonds = [
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        for b in xtal_mol.GetBonds()
        if b.GetBeginAtomIdx() in heavy_set and b.GetEndAtomIdx() in heavy_set
    ]

    # Live tmol native RNA beta2016 receptor breakdown (na_torsion / na_torsion_well!)
    rna_bridge = build_complex_bridge(rec_mol2, ligand=None)
    rna_tmol_scorer = TmolScore(rna_bridge, mode="receptor", subtract_reference=False)
    rna_tmol_bd = rna_tmol_scorer.breakdown()
    print(
        f"  tmol native 1NEM RNA score: TOTAL={rna_tmol_bd['SCORE.TMOL.TOTAL']:.2f} REU | "
        f"NA_TORSION={rna_tmol_bd.get('SCORE.TMOL.NA_TORSION', 0.0):.1f} | "
        f"NA_TORSION_WELL={rna_tmol_bd.get('SCORE.TMOL.NA_TORSION_WELL', 0.0):.1f}"
    )

    # Find clash-free major-groove exit direction by maximizing clearance from RNA atoms at 7.5 A
    rc = rec_sys.coordinates
    rng = np.random.default_rng(0)
    best_d, exit_dir = -1.0, np.array([1.0, 0.0, 0.0])
    for _ in range(300):
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        c_test = xtal_coords + 7.5 * v
        dmin = float(np.min(np.linalg.norm(c_test[:, None, :] - rc[None, :, :], axis=2)))
        if dmin > best_d:
            best_d, exit_dir = dmin, v

    # Real staged OpenMM ingress minimization waypoints:
    # Start 7.2 A outside the major groove tilted 28 deg, then run real OpenMM L-BFGS
    # at guided approach waypoints along the open groove channel, ending with a completely
    # unrestrained engine.minimize(max_iterations=500) into the native binding minimum!
    c_center = xtal_coords.mean(axis=0)
    rot_axis = np.cross(exit_dir, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(rot_axis) < 1e-6:
        rot_axis = np.array([0.0, 1.0, 0.0])
    rot_axis /= np.linalg.norm(rot_axis)

    waypoint_specs = [
        (7.2, 28.0, True),
        (5.6, 22.0, True),
        (4.1, 16.0, True),
        (2.8, 10.0, True),
        (1.6, 5.0, True),
        (0.7, 2.0, True),
        (0.0, 0.0, False),  # Final completely unrestrained OpenMM minimization!
    ]
    # Anchor 4 core atoms for guided major-groove descent waypoints
    anchor_atoms = heavy_idx[:: max(1, len(heavy_idx) // 6)][:6]

    waypoint_coords: List[np.ndarray] = []
    for dist_a, tilt_deg, use_tether in waypoint_specs:
        rot_m = ScipyRotation.from_rotvec(np.radians(tilt_deg) * rot_axis).as_matrix()
        target_pose = (xtal_coords - c_center) @ rot_m.T + c_center + dist_a * exit_dir
        mol_in = _mol_with_coords(xtal_mol, target_pose)
        if use_tether:
            tethers = [
                TetherConstraint(ligand_atom_idx=ai, target_pos=target_pose[ai], k_spring=5000.0)
                for ai in anchor_atoms
            ]
            res_w = engine.minimize(mol_in, tether_constraints=tethers, max_iterations=180)
        else:
            res_w = engine.minimize(mol_in, tether_constraints=None, max_iterations=500)
        c_w = np.asarray(res_w.mol.GetConformer().GetPositions(), dtype=np.float64)
        waypoint_coords.append(c_w)

    # Interpolate smoothly into 60 animation frames and score EVERY frame live with OpenMM!
    n_frames = 60
    n_seg = len(waypoint_coords) - 1
    frame_coords: List[np.ndarray] = []
    inter_scores: List[float] = []
    polar_scores: List[float] = []
    vdw_scores: List[float] = []
    rmsds: List[float] = []

    import openmm as mm
    from openmm import unit

    system, _, _, _ = engine._build_system(xtal_mol)
    integrator = mm.VerletIntegrator(1.0 * unit.femtoseconds)
    context = (
        mm.Context(system, integrator, engine.platform)
        if engine.platform
        else mm.Context(system, integrator)
    )

    try:
        for f_idx in range(n_frames):
            # Hold final docked pose cleanly over last 6 frames
            t_prog = min(1.0, f_idx / float(n_frames - 7))
            s_scaled = t_prog * n_seg
            seg_i = min(n_seg - 1, int(np.floor(s_scaled)))
            local_u = ease_in_out(s_scaled - seg_i)
            c_f = (1.0 - local_u) * waypoint_coords[seg_i] + local_u * waypoint_coords[seg_i + 1]
            frame_coords.append(c_f)

            context.setPositions(engine._full_positions_from_coords(c_f))
            sc = engine._extract_decomposed_scores(context, xtal_mol)
            inter_scores.append(float(sc["SCORE.INTER"]))
            polar_scores.append(float(sc["SCORE.INTER.POLAR"]))
            vdw_scores.append(float(sc["SCORE.INTER.VDW"]))
            rmsd = float(np.sqrt(np.mean(np.sum((c_f[heavy_idx] - xtal_coords[heavy_idx]) ** 2, axis=1))))
            rmsds.append(rmsd)
    finally:
        del context, integrator

    ribbon_pts, phos_pts, base_segs = _extract_rna_geometry(rec_sys)
    view_center = 0.65 * c_center + 0.35 * rc.mean(axis=0)

    # Prepare tmol RNA breakdown bars (bottom-right panel)
    tmol_bar_items = [
        ("fa_ljatr", rna_tmol_bd.get("SCORE.TMOL.FA_LJATR", 0.0)),
        ("hbond", rna_tmol_bd.get("SCORE.TMOL.HBOND", 0.0)),
        ("fa_elec", rna_tmol_bd.get("SCORE.TMOL.FA_ELEC", 0.0)),
        ("fa_lk", rna_tmol_bd.get("SCORE.TMOL.FA_LK", 0.0)),
        ("na_torsion", rna_tmol_bd.get("SCORE.TMOL.NA_TORSION", 0.0)),
        ("na_tors_well", rna_tmol_bd.get("SCORE.TMOL.NA_TORSION_WELL", 0.0)),
    ]

    inter_arr = np.array(inter_scores)
    polar_arr = np.array(polar_scores)
    rmsd_arr = np.array(rmsds)
    e_ymin = min(float(inter_arr.min()), float(polar_arr.min())) - 180.0
    e_ymax = max(float(inter_arr.max()), float(polar_arr.max()), 0.0) + 220.0

    # Render frames at exact 900x440 px
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "figure.facecolor": COL_BG,
            "axes.facecolor": COL_BG,
        }
    )
    pil_frames: List[Image.Image] = []
    fig = plt.figure(figsize=(9.0, 4.4), dpi=100)
    gs = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.16, 1.0],
        height_ratios=[1.22, 0.86],
        left=0.02,
        right=0.91,
        top=0.86,
        bottom=0.11,
        wspace=0.24,
        hspace=0.44,
    )
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_top = fig.add_subplot(gs[0, 1])
    ax_top_r = ax_top.twinx()
    ax_bot = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        "RNA Aptamer Docking: 23-nt 1NEM Hairpin + Hexacationic Neomycin B (+6)",
        fontsize=11.0,
        fontweight="bold",
        color=COL_TEXT,
        y=0.96,
    )

    xs_all = np.arange(n_frames)
    ghost_lig_segs = [(xtal_coords[a], xtal_coords[b]) for (a, b) in lig_bonds]

    for f_idx in range(n_frames):
        ax3d.cla()
        ax_top.cla()
        ax_top_r.cla()
        ax_bot.cla()

        c_f = frame_coords[f_idx]
        azim = -42.0 + 46.0 * (f_idx / float(n_frames))
        _style_3d_ax(ax3d, view_center, half_span=14.2, elev=18.0, azim=azim)

        # 1. Stacked RNA nucleobases (light slate) + phosphate-sugar ribbon (teal) + P spheres (violet)
        if base_segs:
            ax3d.add_collection3d(
                Line3DCollection(base_segs, colors=COL_RNA_BASE, linewidths=0.85, alpha=0.42)
            )
        if len(ribbon_pts) >= 2:
            ax3d.plot(
                ribbon_pts[:, 0],
                ribbon_pts[:, 1],
                ribbon_pts[:, 2],
                color=COL_RNA_RIBBON,
                lw=2.8,
                alpha=0.85,
            )
        if len(phos_pts) > 0:
            ax3d.scatter(
                phos_pts[:, 0],
                phos_pts[:, 1],
                phos_pts[:, 2],
                color=COL_RNA_PHOS,
                edgecolors="white",
                s=34,
                linewidths=0.5,
                alpha=0.90,
            )

        # 2. Crystal Neomycin B reference (dashed ghost)
        ax3d.add_collection3d(
            Line3DCollection(
                ghost_lig_segs, colors="#64748B", linewidths=1.0, linestyles="dashed", alpha=0.42
            )
        )

        # 3. Live Neomycin B scaffold (coral-orange) + 6 cationic -NH3+ amines (royal blue spheres)
        live_lig_segs = [(c_f[a], c_f[b]) for (a, b) in lig_bonds]
        ax3d.add_collection3d(
            Line3DCollection(live_lig_segs, colors=COL_NEO_CARBON, linewidths=2.5, alpha=0.98)
        )
        am_xyz = c_f[amine_idx]
        ax3d.scatter(
            am_xyz[:, 0],
            am_xyz[:, 1],
            am_xyz[:, 2],
            color=COL_NEO_AMINE,
            edgecolors="white",
            s=44,
            linewidths=0.6,
            zorder=10,
        )

        # 3D overlays
        stage_txt = (
            "Major-Groove Approach"
            if f_idx < 36
            else ("Electrostatic Seating" if f_idx < 53 else "Docked in Major Groove")
        )
        ax3d.text2D(
            0.03,
            0.95,
            f"{stage_txt}  |  RMSD: {rmsds[f_idx]:.2f} Å",
            transform=ax3d.transAxes,
            fontsize=8.3,
            fontweight="bold",
            color=COL_TEXT,
            va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E1", alpha=0.94),
        )
        ax3d.text2D(
            0.03,
            0.03,
            "RNA ribbon (teal) • PO₄⁻ (purple)\nNeomycin B (coral) • -NH₃⁺ (blue) • Crystal (dashed)",
            transform=ax3d.transAxes,
            fontsize=6.9,
            color=COL_MUTED,
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#E2E8F0", alpha=0.92),
        )

        # --- Top-right plot: OpenMM SCORE.INTER & POLAR + RMSD ---
        l1 = ax_top.plot(
            xs_all[: f_idx + 1],
            inter_scores[: f_idx + 1],
            color=COL_OPENMM,
            lw=2.1,
            label="SCORE.INTER",
        )
        l2 = ax_top.plot(
            xs_all[: f_idx + 1],
            polar_scores[: f_idx + 1],
            color=COL_POLAR,
            lw=1.7,
            ls=":",
            label="INTER.POLAR",
        )
        ax_top.scatter([f_idx], [inter_scores[f_idx]], color=COL_OPENMM, edgecolors=COL_TEXT, s=34, zorder=6)
        _style_2d_ax(ax_top)
        ax_top.set_xlim(0, n_frames - 1)
        ax_top.set_ylim(e_ymin, e_ymax)
        ax_top.set_xlabel("Docking Trajectory Frame", fontsize=7.6)
        ax_top.set_ylabel("OpenMM (kcal/mol)", fontsize=8.2, color=COL_OPENMM)
        ax_top.tick_params(axis="y", labelcolor=COL_OPENMM, labelsize=7.6)

        l3 = ax_top_r.plot(
            xs_all[: f_idx + 1],
            rmsds[: f_idx + 1],
            color=COL_RMSD,
            lw=1.9,
            ls="--",
            label="RMSD (Å)",
        )
        ax_top_r.scatter([f_idx], [rmsds[f_idx]], color=COL_RMSD, edgecolors=COL_TEXT, s=30, zorder=6)
        ax_top_r.spines["top"].set_visible(False)
        ax_top_r.spines["left"].set_visible(False)
        ax_top_r.spines["right"].set_visible(True)
        ax_top_r.spines["right"].set_color(COL_RMSD)
        ax_top_r.yaxis.set_label_position("right")
        ax_top_r.yaxis.tick_right()
        ax_top_r.set_ylim(0.0, max(8.5, float(rmsd_arr.max()) + 0.8))
        ax_top_r.set_ylabel("RMSD (Å)", fontsize=8.2, color=COL_RMSD)
        ax_top_r.tick_params(axis="y", labelcolor=COL_RMSD, labelsize=7.6)

        ax_top.set_title(
            f"OpenMM INTER={inter_scores[f_idx]:.0f} kcal/mol  (Polar={polar_scores[f_idx]:.0f})",
            fontsize=8.4,
            fontweight="bold",
            color=COL_TEXT,
            pad=5,
        )
        lines = l1 + l2 + l3
        ax_top.legend(
            lines,
            [ln.get_label() for ln in lines],
            loc="lower left",
            fontsize=6.8,
            frameon=True,
            framealpha=0.92,
            ncol=3,
        )

        # --- Bottom-right plot: tmol native RNA beta2016 breakdown ---
        t_labels = [k for k, _ in tmol_bar_items]
        t_vals = [v for _, v in tmol_bar_items]
        y_b = np.arange(len(t_labels))
        bar_cols = [
            "#7C3AED" if k.startswith("na_") else ("#0284C7" if v < 0 else "#F97316")
            for k, v in tmol_bar_items
        ]
        ax_bot.barh(y_b, t_vals, height=0.66, color=bar_cols, edgecolor="#334155", linewidth=0.5)
        ax_bot.axvline(0.0, color="#334155", lw=0.8)
        _style_2d_ax(ax_bot)
        ax_bot.set_yticks(y_b)
        ax_bot.set_yticklabels(t_labels, fontsize=7.4)
        ax_bot.invert_yaxis()
        ax_bot.set_xlim(-350.0, 210.0)
        ax_bot.set_xlabel("Weighted Energy (REU)", fontsize=7.6)
        ax_bot.set_title(
            f"tmol Native 1NEM RNA Score: {rna_tmol_bd['SCORE.TMOL.TOTAL']:.1f} REU  (purple = RNA torsions)",
            fontsize=8.1,
            fontweight="bold",
            color=COL_TEXT,
            pad=4,
        )
        for yi, val in enumerate(t_vals):
            off = -6.0 if val < 0 else 6.0
            ha = "right" if val < 0 else "left"
            ax_bot.text(val + off, yi, f"{val:+.0f}", va="center", ha=ha, fontsize=6.9, color=COL_TEXT)

        pil_frames.append(fig_to_pil(fig))

    plt.close(fig)

    out_gif = MEDIA_DIR / "rna_docking_1nem.gif"
    path, size_mb, n_out = save_gif(pil_frames, out_gif, fps=12, n_colors=128)
    if inspect_dir is not None:
        save_keyframe_strip(pil_frames, inspect_dir / "strip_rna_docking_1nem.png")

    dt = time.perf_counter() - t0
    print(
        f"  [✓] Saved {path.name}: {size_mb:.2f} MB ({n_out} frames, {dt:.1f}s) | "
        f"RMSD {rmsds[0]:.2f} -> {rmsds[-1]:.2f} A | "
        f"OpenMM INTER {inter_scores[0]:.1f} -> {inter_scores[-1]:.1f} kcal/mol "
        f"(POLAR {polar_scores[-1]:.1f})"
    )
    return {
        "path": str(path),
        "size_mb": round(size_mb, 3),
        "frames": n_out,
        "rmsd_start_A": round(rmsds[0], 2),
        "rmsd_end_A": round(rmsds[-1], 2),
        "openmm_inter_start_kcal": round(inter_scores[0], 1),
        "openmm_inter_end_kcal": round(inter_scores[-1], 1),
        "openmm_polar_end_kcal": round(polar_scores[-1], 1),
        "tmol_rna_total_reu": round(rna_tmol_bd["SCORE.TMOL.TOTAL"], 2),
        "tmol_na_torsion_reu": round(rna_tmol_bd.get("SCORE.TMOL.NA_TORSION", 0.0), 2),
        "tmol_na_torsion_well_reu": round(rna_tmol_bd.get("SCORE.TMOL.NA_TORSION_WELL", 0.0), 2),
    }


def main() -> None:
    inspect_dir = Path(tempfile.gettempdir()) / "openmm_dock_movie_strips"
    m1 = generate_movie_kinematics_macrocycle_6z6a(inspect_dir=inspect_dir)
    m2 = generate_movie_rna_docking_1nem(inspect_dir=inspect_dir)
    print("\n=== Summary ===")
    print("Movie 1:", m1)
    print("Movie 2:", m2)
    print("Inspection strips saved in:", inspect_dir)


if __name__ == "__main__":
    main()
