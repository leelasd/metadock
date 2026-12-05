#!/usr/bin/env python3
"""
Generate two animated educational GIF movies for README.md showcasing classical
explicit-water docking and covalent warhead docking in openmm-dock + tmol:

  1. docs/media/classical_docking_1g9v_1uym.gif
       Level 1: Hsp90 (1UYM) classical docking with flexible crystallographic
       bridging waters (solvent.py) + OpenMM decomposed scoring + tmol beta2016
       rescoring.
  2. docs/media/covalent_docking_6di9.gif
       Level 4: BTK Cys481 (6DI9) + GJJ acrylamide warhead covalent docking
       under openmm_dock/covalent.py bond/angle restraints, tracking C_warhead
       to Cys481 SG capture from ~5.5 Å down to the ~1.82 Å covalent adduct.

Requires: matplotlib, Pillow, openmm-dock[tmol].
Usage:
    .venv/bin/python scripts/generate_classical_movies.py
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
import openmm as mm
from openmm import unit
from PIL import Image
from rdkit import Chem
from scipy.spatial.transform import Rotation as ScipyRotation

from openmm_dock.core import PDBParser, SDFParser
from openmm_dock.covalent import create_covalent_restraint, detect_ligand_warhead
from openmm_dock.engine import DockingEngine
from openmm_dock.tmol_bridge import build_complex_bridge
from openmm_dock.tmol_scoring import TmolScore

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "test_examples"
MEDIA_DIR = REPO_ROOT / "docs" / "media"

# Palette matching scripts/generate_readme_movies.py
COL_BG = "#FFFFFF"
COL_PANEL = "#F8FAFC"
COL_BACKBONE = "#94A3B8"
COL_LIGAND = "#0284C7"
COL_WATER_O = "#EF4444"
COL_WATER_H = "#3B82F6"
COL_HBOND = "#0EA5E9"
COL_CYS = "#EAB308"
COL_COVBOND = "#F59E0B"
COL_TMOL_INT = "#0D9488"
COL_OPENMM = "#DC2626"
COL_VDW = "#2563EB"
COL_POLAR = "#7C3AED"
COL_SOLV = "#059669"
COL_TEXT = "#0F172A"
COL_MUTED = "#475569"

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
    end_hold_ms: int = 1000,
) -> Tuple[Path, float, int]:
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


def _heavy_rmsd(coords_a: np.ndarray, coords_b: np.ndarray, heavy_idx: List[int]) -> float:
    diff = coords_a[heavy_idx] - coords_b[heavy_idx]
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _extract_pocket_ca_segments(rec_sys, center: np.ndarray, radius_A: float = 13.0) -> List[np.ndarray]:
    ca_atoms = [a for a in rec_sys.atoms if a.name.strip() == "CA"]
    near_ca = [a for a in ca_atoms if float(np.linalg.norm(a.coord - center)) <= radius_A]
    near_ca.sort(key=lambda a: (a.chain, a.residue_idx))
    segs: List[np.ndarray] = []
    for i in range(len(near_ca) - 1):
        a1, a2 = near_ca[i], near_ca[i + 1]
        if a1.chain == a2.chain and abs(a2.residue_idx - a1.residue_idx) == 1:
            if float(np.linalg.norm(a2.coord - a1.coord)) <= 4.5:
                segs.append(np.vstack([a1.coord, a2.coord]))
    return segs


def _set_mol_coords(mol: Chem.Mol, coords: np.ndarray) -> Chem.Mol:
    m = Chem.Mol(mol)
    conf = m.GetConformer()
    for i in range(m.GetNumAtoms()):
        conf.SetAtomPosition(i, (float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])))
    return m


def _perturb_pose(coords: np.ndarray, trans_A: np.ndarray, rotvec_rad: np.ndarray) -> np.ndarray:
    com = coords.mean(axis=0)
    rot = ScipyRotation.from_rotvec(rotvec_rad).as_matrix()
    return (coords - com) @ rot.T + com + trans_A


# ---------------------------------------------------------------------------
# Movie 1: Classical Explicit-Water Docking on 1UYM Hsp90
# ---------------------------------------------------------------------------

def generate_movie_1_classical_water_1uym(
    keyframe_out: Optional[Path] = None,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    solv_dir = EXAMPLES_DIR / "solvent"
    rec_pdb = solv_dir / "receptor.pdb"
    wat_pdb = solv_dir / "test_waters.pdb"
    lig_sdf = solv_dir / "lig.sdf"

    rec_sys = PDBParser.parse(rec_pdb)
    wat_sys = PDBParser.parse(wat_pdb)
    xtal_mol = SDFParser.load_molecules(lig_sdf)[0]
    xtal_coords = np.asarray(xtal_mol.GetConformer().GetPositions(), dtype=np.float64)
    heavy_idx, heavy_bonds, heavy_els = _rdkit_heavy_bonds(xtal_mol)
    polar_lig_idx = [
        a.GetIdx() for a in xtal_mol.GetAtoms() if a.GetSymbol().upper() in ("N", "O")
    ]

    # Build OpenMM DockingEngine with explicit crystallographic waters
    engine = DockingEngine(receptor_path=rec_pdb, waters_pdb_path=wat_pdb)

    # Identify active-site crystallographic bridging water oxygens within 4.8 Å of crystal ligand
    wat_groups: List[Tuple[int, List[int]]] = []
    wat_by_res: Dict[int, List[int]] = {}
    for i, a in enumerate(wat_sys.atoms):
        wat_by_res.setdefault(a.residue_idx, []).append(i)
    for rid, idxs in sorted(wat_by_res.items()):
        o_idxs = [i for i in idxs if wat_sys.atoms[i].name.upper().startswith("O")]
        h_idxs = [i for i in idxs if not wat_sys.atoms[i].name.upper().startswith("O")]
        if o_idxs:
            o_coord = wat_sys.atoms[o_idxs[0]].coord
            if float(np.linalg.norm(xtal_coords[heavy_idx] - o_coord, axis=1).min()) <= 4.8:
                wat_groups.append((o_idxs[0], h_idxs))

    # Build a clash-free starting pose along the open Hsp90 pocket mouth ([0, -1, 0])
    # and run a real OpenMM explicit-water docking + minimization trajectory into the crystal basin!
    start_coords = _perturb_pose(
        xtal_coords,
        trans_A=np.array([0.0, -3.2, 0.2], dtype=np.float64),
        rotvec_rad=np.array([0.14, 0.10, -0.16], dtype=np.float64),
    )
    start_mol = _set_mol_coords(xtal_mol, start_coords)

    system, _, lig_start, lig_n = engine._build_system(start_mol, fast_search=False)
    rec_n = len(engine.receptor.atoms)
    wat_n = len(engine.waters.atoms) if engine.waters else 0
    context = mm.Context(system, mm.VerletIntegrator(1.0 * unit.femtoseconds), engine.platform)

    # First evaluate the true open-mouth entry waypoints relaxed in OpenMM (explicit waters free),
    # then run unguided OpenMM LocalEnergyMinimizer to full convergence in the binding pocket!
    traj_lig: List[np.ndarray] = []
    traj_wat: List[np.ndarray] = []
    traj_scores: List[Dict[str, float]] = []

    # 8 progressive approach waypoints relaxed locally in OpenMM (explicit waters reorienting)
    # followed by 8 unguided OpenMM L-BFGS polish steps in the pocket
    n_approach = 8
    com_start = start_coords.mean(axis=0)
    com_xtal = xtal_coords.mean(axis=0)
    rot_rel = ScipyRotation.from_rotvec(np.array([0.14, 0.10, -0.16], dtype=np.float64))

    for step_i in range(n_approach):
        frac = step_i / float(n_approach)  # 0.0 -> 0.875
        rot_cur = ScipyRotation.from_rotvec(rot_rel.as_rotvec() * (1.0 - frac)).as_matrix()
        wp_coords = (xtal_coords - com_xtal) @ rot_cur.T + (1.0 - frac) * com_start + frac * com_xtal
        wp_mol = _set_mol_coords(xtal_mol, wp_coords)
        context.setPositions(engine._get_system_positions(wp_mol))
        if step_i > 0:
            mm.LocalEnergyMinimizer.minimize(
                context,
                tolerance=2.0 * unit.kilojoules_per_mole / unit.nanometer,
                maxIterations=6,
            )
        state = context.getState(getPositions=True)
        pos_A = np.array(state.getPositions().value_in_unit(unit.angstroms), dtype=np.float64)
        cur_lig = pos_A[lig_start : lig_start + lig_n].copy()
        cur_wat = pos_A[rec_n : rec_n + wat_n].copy()
        cur_mol = _set_mol_coords(xtal_mol, cur_lig)
        traj_lig.append(cur_lig)
        traj_wat.append(cur_wat)
        traj_scores.append(engine._extract_decomposed_scores(context, cur_mol))

    # Final unguided OpenMM explicit-water minimization from the last pocket-entry frame
    for iters in [6, 8, 12, 18, 30, 50, 100, 200]:
        mm.LocalEnergyMinimizer.minimize(
            context,
            tolerance=0.5 * unit.kilojoules_per_mole / unit.nanometer,
            maxIterations=iters,
        )
        state = context.getState(getPositions=True)
        pos_A = np.array(state.getPositions().value_in_unit(unit.angstroms), dtype=np.float64)
        cur_lig = pos_A[lig_start : lig_start + lig_n].copy()
        cur_wat = pos_A[rec_n : rec_n + wat_n].copy()
        cur_mol = _set_mol_coords(xtal_mol, cur_lig)
        traj_lig.append(cur_lig)
        traj_wat.append(cur_wat)
        traj_scores.append(engine._extract_decomposed_scores(context, cur_mol))

    # Also score all snapshots in one GPU/Metal batch with tmol beta2016!
    bridge = build_complex_bridge(rec_pdb, ligand=xtal_mol, res_name="LIG", ligand_seed=0, packer_seed=0)
    tmol_inter_scorer = TmolScore(bridge, mode="interface", subtract_reference=False)
    tmol_inter_vals = tmol_inter_scorer.score_batch(lig_coords_batch=np.stack(traj_lig, axis=0))

    # Interpolate smoothly across trajectory snapshots -> 64 frames at 12 fps (~5.3s)
    n_snaps = len(traj_lig)
    subs_per_seg = 4
    frames_lig: List[np.ndarray] = []
    frames_wat: List[np.ndarray] = []
    frames_inter: List[float] = []
    frames_vdw: List[float] = []
    frames_polar: List[float] = []
    frames_tmol: List[float] = []
    frames_rmsd: List[float] = []

    for s in range(n_snaps - 1):
        for k in range(subs_per_seg):
            alpha = ease_in_out(k / subs_per_seg)
            l_xyz = (1.0 - alpha) * traj_lig[s] + alpha * traj_lig[s + 1]
            w_xyz = (1.0 - alpha) * traj_wat[s] + alpha * traj_wat[s + 1]
            frames_lig.append(l_xyz)
            frames_wat.append(w_xyz)
            frames_inter.append((1.0 - alpha) * traj_scores[s]["SCORE.INTER"] + alpha * traj_scores[s + 1]["SCORE.INTER"])
            frames_vdw.append((1.0 - alpha) * traj_scores[s]["SCORE.INTER.VDW"] + alpha * traj_scores[s + 1]["SCORE.INTER.VDW"])
            frames_polar.append((1.0 - alpha) * traj_scores[s]["SCORE.INTER.POLAR"] + alpha * traj_scores[s + 1]["SCORE.INTER.POLAR"])
            frames_tmol.append(float((1.0 - alpha) * tmol_inter_vals[s] + alpha * tmol_inter_vals[s + 1]))
            frames_rmsd.append(_heavy_rmsd(l_xyz, xtal_coords, heavy_idx))
    # Final settled frame
    frames_lig.append(traj_lig[-1])
    frames_wat.append(traj_wat[-1])
    frames_inter.append(traj_scores[-1]["SCORE.INTER"])
    frames_vdw.append(traj_scores[-1]["SCORE.INTER.VDW"])
    frames_polar.append(traj_scores[-1]["SCORE.INTER.POLAR"])
    frames_tmol.append(float(tmol_inter_vals[-1]))
    frames_rmsd.append(_heavy_rmsd(traj_lig[-1], xtal_coords, heavy_idx))

    n_frames = len(frames_lig)
    pocket_center = xtal_coords[heavy_idx].mean(axis=0)
    ca_segs = _extract_pocket_ca_segments(rec_sys, pocket_center, radius_A=13.5)

    # Polar receptor pocket atoms for water-receptor H-bonds (within 4.0 Å of active waters)
    rec_polar_xyz = np.array(
        [
            a.coord
            for a in rec_sys.atoms
            if a.element.upper() in ("N", "O")
            and float(np.linalg.norm(a.coord - pocket_center)) <= 10.5
        ],
        dtype=np.float64,
    )

    # Render frames (900x440 px)
    pil_frames: List[Image.Image] = []
    fig = plt.figure(figsize=(9.0, 4.4), dpi=100, facecolor=COL_BG)
    gs = GridSpec(2, 2, width_ratios=[1.22, 1.0], height_ratios=[1.0, 1.0], wspace=0.22, hspace=0.38, left=0.02, right=0.96, top=0.86, bottom=0.11)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_e = fig.add_subplot(gs[0, 1])
    ax_r = fig.add_subplot(gs[1, 1])

    x_axis = np.arange(n_frames)
    e_all = frames_inter + frames_vdw + frames_polar + frames_tmol
    # Clamp extreme initial clash spikes for readable y-axis while printing exact live value
    e_ymin = min(min(frames_inter), min(frames_vdw), min(frames_tmol)) - 15.0
    e_ymax = min(max(max(frames_inter), 40.0), 180.0) + 15.0
    r_ymax = max(frames_rmsd) * 1.18

    for fi in range(n_frames):
        ax3d.cla()
        ax_e.cla()
        ax_r.cla()

        azim = -52.0 + 26.0 * (fi / max(1, n_frames - 1))
        _style_3d_ax(ax3d, pocket_center, half_span=7.8, elev=22.0, azim=azim)

        # Receptor backbone trace
        if ca_segs:
            ax3d.add_collection3d(Line3DCollection(ca_segs, colors=COL_BACKBONE, linewidths=1.3, alpha=0.55))

        # Ghost crystal ligand overlay
        ghost_segs = [np.vstack([xtal_coords[i], xtal_coords[j]]) for i, j in heavy_bonds]
        ax3d.add_collection3d(
            Line3DCollection(ghost_segs, colors="#94A3B8", linewidths=1.5, linestyles="--", alpha=0.55)
        )

        # Active ligand pose
        l_xyz = frames_lig[fi]
        lig_segs = [np.vstack([l_xyz[i], l_xyz[j]]) for i, j in heavy_bonds]
        ax3d.add_collection3d(Line3DCollection(lig_segs, colors=COL_LIGAND, linewidths=2.5, alpha=0.95))
        atom_cols = [ELEMENT_COLORS.get(el, COL_LIGAND) for el in heavy_els]
        ax3d.scatter(
            l_xyz[heavy_idx, 0], l_xyz[heavy_idx, 1], l_xyz[heavy_idx, 2],
            c=atom_cols, s=24, edgecolors="#0F172A", linewidths=0.35, depthshade=False,
        )

        # Crystallographic bridging waters (O in red, H in blue) + dynamic H-bond dashes
        w_xyz = frames_wat[fi]
        hbond_segs: List[np.ndarray] = []
        o_pts = []
        h_pts = []
        for o_i, h_is in wat_groups:
            o_pt = w_xyz[o_i]
            o_pts.append(o_pt)
            for h_i in h_is:
                h_pt = w_xyz[h_i]
                h_pts.append(h_pt)
                ax3d.plot([o_pt[0], h_pt[0]], [o_pt[1], h_pt[1]], [o_pt[2], h_pt[2]], color="#64748B", lw=1.1, alpha=0.85)
            # Water-to-ligand H-bonds (< 3.5 Å)
            for p_idx in polar_lig_idx:
                d = float(np.linalg.norm(l_xyz[p_idx] - o_pt))
                if d <= 3.5:
                    hbond_segs.append(np.vstack([o_pt, l_xyz[p_idx]]))
            # Water-to-receptor H-bonds (< 3.2 Å, closest 2)
            if len(rec_polar_xyz) > 0:
                dists = np.linalg.norm(rec_polar_xyz - o_pt, axis=1)
                for r_i in np.argsort(dists)[:2]:
                    if dists[r_i] <= 3.2:
                        hbond_segs.append(np.vstack([o_pt, rec_polar_xyz[r_i]]))

        if o_pts:
            o_arr = np.array(o_pts)
            ax3d.scatter(o_arr[:, 0], o_arr[:, 1], o_arr[:, 2], c=COL_WATER_O, s=55, edgecolors="#7F1D1D", linewidths=0.6, depthshade=False)
        if h_pts:
            h_arr = np.array(h_pts)
            ax3d.scatter(h_arr[:, 0], h_arr[:, 1], h_arr[:, 2], c=COL_WATER_H, s=16, alpha=0.9, depthshade=False)
        if hbond_segs:
            ax3d.add_collection3d(Line3DCollection(hbond_segs, colors=COL_HBOND, linewidths=1.35, linestyles=":", alpha=0.9))

        ax3d.set_title("Hsp90 (1UYM) Pocket + Bridging Waters", fontsize=9.8, fontweight="bold", color=COL_TEXT, pad=2)
        ax3d.text2D(
            0.03, 0.03,
            f"Waters: {len(wat_groups)} active  |  H-bonds: {len(hbond_segs)}\nDashed gray = crystal reference",
            transform=ax3d.transAxes, fontsize=7.6, color=COL_MUTED,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CBD5E1", alpha=0.9),
        )

        # Top-right: Decomposed OpenMM + tmol energies
        ax_e.set_facecolor(COL_PANEL)
        ax_e.spines["top"].set_visible(False)
        ax_e.spines["right"].set_visible(False)
        ax_e.axhline(0.0, color="#CBD5E1", lw=0.8, ls="--")
        ax_e.plot(x_axis[: fi + 1], np.clip(frames_inter[: fi + 1], e_ymin, e_ymax), color=COL_OPENMM, lw=2.0, label="OpenMM INTER")
        ax_e.plot(x_axis[: fi + 1], np.clip(frames_vdw[: fi + 1], e_ymin, e_ymax), color=COL_VDW, lw=1.4, ls="--", label="VDW")
        ax_e.plot(x_axis[: fi + 1], np.clip(frames_polar[: fi + 1], e_ymin, e_ymax), color=COL_POLAR, lw=1.4, ls=":", label="POLAR")
        ax_e.plot(x_axis[: fi + 1], np.clip(frames_tmol[: fi + 1], e_ymin, e_ymax), color=COL_TMOL_INT, lw=2.0, label="tmol INTER (REU)")
        ax_e.scatter([fi], [np.clip(frames_inter[fi], e_ymin, e_ymax)], color=COL_OPENMM, s=28, zorder=5)
        ax_e.scatter([fi], [np.clip(frames_tmol[fi], e_ymin, e_ymax)], color=COL_TMOL_INT, s=28, zorder=5)
        ax_e.set_xlim(0, n_frames - 1)
        ax_e.set_ylim(e_ymin, e_ymax)
        ax_e.set_ylabel("Energy (kcal/mol | REU)", fontsize=8.0, color=COL_TEXT)
        ax_e.set_title(
            f"OpenMM: {frames_inter[fi]:.1f} kcal/mol  |  tmol: {frames_tmol[fi]:.1f} REU",
            fontsize=8.6, fontweight="bold", color=COL_TEXT,
        )
        ax_e.tick_params(labelsize=7.5)
        ax_e.grid(alpha=0.3, ls=":")
        ax_e.legend(loc="upper right", ncol=2, fontsize=6.8, frameon=True, facecolor="white", framealpha=0.92)

        # Bottom-right: Heavy-atom RMSD to crystal pose
        ax_r.set_facecolor(COL_PANEL)
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(False)
        ax_r.plot(x_axis[: fi + 1], frames_rmsd[: fi + 1], color="#0F766E", lw=2.1)
        ax_r.fill_between(x_axis[: fi + 1], 0.0, frames_rmsd[: fi + 1], color="#14B8A6", alpha=0.16)
        ax_r.scatter([fi], [frames_rmsd[fi]], color="#0F766E", s=30, zorder=5)
        ax_r.axhline(2.0, color="#64748B", lw=0.9, ls="--")
        ax_r.text(n_frames - 2, 2.08, "2.0 Å threshold", ha="right", va="bottom", fontsize=7.0, color=COL_MUTED)
        ax_r.set_xlim(0, n_frames - 1)
        ax_r.set_ylim(0.0, r_ymax)
        ax_r.set_xlabel("OpenMM Explicit-Water Minimization Progress (frame)", fontsize=8.0, color=COL_TEXT)
        ax_r.set_ylabel("Heavy-Atom RMSD (Å)", fontsize=8.0, color=COL_TEXT)
        ax_r.set_title(f"Crystal-Pose Recovery: RMSD = {frames_rmsd[fi]:.2f} Å", fontsize=8.6, fontweight="bold", color=COL_TEXT)
        ax_r.tick_params(labelsize=7.5)
        ax_r.grid(alpha=0.3, ls=":")

        fig.suptitle(
            "Level 1: Classical Explicit-Water Docking + tmol beta2016 Rescoring (1UYM Hsp90)",
            fontsize=11.0, fontweight="bold", color=COL_TEXT, y=0.96,
        )
        pil_frames.append(fig_to_pil(fig))

    plt.close(fig)
    out_gif = MEDIA_DIR / "classical_docking_1g9v_1uym.gif"
    _, size_mb, n_out = save_gif(pil_frames, out_gif, fps=12, n_colors=128)
    if keyframe_out is not None:
        save_keyframe_strip(pil_frames, keyframe_out)

    return {
        "gif": str(out_gif),
        "size_mb": round(size_mb, 3),
        "frames": n_out,
        "rmsd_start_A": round(frames_rmsd[0], 2),
        "rmsd_end_A": round(frames_rmsd[-1], 2),
        "openmm_inter_start": round(frames_inter[0], 2),
        "openmm_inter_end": round(frames_inter[-1], 2),
        "tmol_inter_start": round(frames_tmol[0], 2),
        "tmol_inter_end": round(frames_tmol[-1], 2),
        "n_active_waters": len(wat_groups),
        "runtime_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Movie 2: Covalent Warhead Docking on 6DI9 BTK Cys481 + GJJ
# ---------------------------------------------------------------------------

def generate_movie_2_covalent_6di9(
    keyframe_out: Optional[Path] = None,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    cov_dir = EXAMPLES_DIR / "covalent_docking" / "6di9"
    rec_pdb = cov_dir / "receptor.pdb"
    xtal_sdf = cov_dir / "xtal_ligand.sdf"

    rec_sys = PDBParser.parse(rec_pdb)
    xtal_mol = SDFParser.load_molecules(xtal_sdf)[0]
    xtal_coords = np.asarray(xtal_mol.GetConformer().GetPositions(), dtype=np.float64)
    heavy_idx, heavy_bonds, heavy_els = _rdkit_heavy_bonds(xtal_mol)

    restraint = create_covalent_restraint(rec_sys, xtal_mol, "CYS481")
    sg_idx = restraint.rec_nucleophile_idx
    cb_idx = restraint.rec_nucleophile_anchor_idx
    warhead_idx = restraint.lig_electrophile_idx
    sg_coord = rec_sys.atoms[sg_idx].coord.copy()
    cb_coord = rec_sys.atoms[cb_idx].coord.copy()
    cys481_atoms = [a for a in rec_sys.atoms if a.residue_idx == 481]

    # Displace the ligand along the clash-free BTK solvent channel ([-0.577, 0.577, -0.577])
    # so C_warhead starts ~5.6 Å from Cys481 SG with zero steric clash (dmin ~3.0 Å).
    exit_dir = np.array([-1.0, 1.0, -1.0], dtype=np.float64)
    exit_dir /= np.linalg.norm(exit_dir)
    start_coords = _perturb_pose(
        xtal_coords,
        trans_A=exit_dir * 3.8,
        rotvec_rad=np.array([0.08, -0.06, 0.08], dtype=np.float64),
    )
    start_mol = _set_mol_coords(xtal_mol, start_coords)

    # Build OpenMM DockingEngine with covalent_res="CYS481" and capture staged approach!
    engine = DockingEngine(receptor_path=rec_pdb, covalent_res="CYS481")
    system, _, lig_start, lig_n = engine._build_system(
        start_mol, covalent_restraint=restraint, fast_search=False
    )
    context = mm.Context(system, mm.VerletIntegrator(1.0 * unit.femtoseconds), engine.platform)
    context.setPositions(engine._get_system_positions(start_mol))

    # Progressive stepped OpenMM covalent-restrained minimization:
    # Gently ramp the covalent bond spring from soft capture -> full covalent adduct lock!
    traj_lig: List[np.ndarray] = []
    traj_dist: List[float] = []
    traj_e_total: List[float] = []
    traj_e_inter: List[float] = []
    traj_rmsd: List[float] = []

    schedule = [
        (0, 1e3),
        (2, 2e3),
        (3, 5e3),
        (4, 1.5e4),
        (5, 4e4),
        (6, 1e5),
        (8, 2.5e5),
        (10, 6e5),
        (14, 1.2e6),
        (20, 2e6),
        (35, 2e6),
        (70, 2e6),
        (150, 2e6),
    ]

    for iters, k_bond_val in schedule:
        try:
            context.setParameter("k_cov_bond", float(k_bond_val))
        except Exception:
            pass
        if iters > 0:
            mm.LocalEnergyMinimizer.minimize(
                context,
                tolerance=0.5 * unit.kilojoules_per_mole / unit.nanometer,
                maxIterations=iters,
            )
        state = context.getState(getPositions=True)
        pos_A = np.array(state.getPositions().value_in_unit(unit.angstroms), dtype=np.float64)
        cur_lig = pos_A[lig_start : lig_start + lig_n].copy()
        cur_mol = _set_mol_coords(xtal_mol, cur_lig)
        # Evaluate energy at full restraint parameters for a consistent energy curve
        try:
            context.setParameter("k_cov_bond", float(restraint.k_bond))
        except Exception:
            pass
        sc = engine._extract_decomposed_scores(context, cur_mol)
        d_cov = float(np.linalg.norm(cur_lig[warhead_idx] - sg_coord))
        traj_lig.append(cur_lig)
        traj_dist.append(d_cov)
        traj_e_total.append(sc["SCORE"])
        traj_e_inter.append(sc["SCORE.INTER"])
        traj_rmsd.append(_heavy_rmsd(cur_lig, xtal_coords, heavy_idx))

    # Interpolate smoothly across snapshots -> 61 frames at 12 fps (~5.1s)
    subs_per_seg = 5
    frames_lig: List[np.ndarray] = []
    frames_dist: List[float] = []
    frames_e: List[float] = []
    frames_rmsd: List[float] = []
    for s in range(len(traj_lig) - 1):
        for k in range(subs_per_seg):
            alpha = ease_in_out(k / subs_per_seg)
            l_xyz = (1.0 - alpha) * traj_lig[s] + alpha * traj_lig[s + 1]
            frames_lig.append(l_xyz)
            frames_dist.append(float(np.linalg.norm(l_xyz[warhead_idx] - sg_coord)))
            frames_e.append((1.0 - alpha) * traj_e_inter[s] + alpha * traj_e_inter[s + 1])
            frames_rmsd.append(_heavy_rmsd(l_xyz, xtal_coords, heavy_idx))
    frames_lig.append(traj_lig[-1])
    frames_dist.append(traj_dist[-1])
    frames_e.append(traj_e_inter[-1])
    frames_rmsd.append(traj_rmsd[-1])

    n_frames = len(frames_lig)
    pocket_center = 0.72 * xtal_coords[heavy_idx].mean(axis=0) + 0.28 * sg_coord
    ca_segs = _extract_pocket_ca_segments(rec_sys, pocket_center, radius_A=14.0)

    # Cys481 heavy-atom covalent sidechain segments (N-CA-CB-SG, CA-C-O)
    cys_by_name = {a.name.strip(): a.coord for a in cys481_atoms}
    cys_bond_pairs = [("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"), ("CB", "SG")]
    cys_segs = [
        np.vstack([cys_by_name[a], cys_by_name[b]])
        for a, b in cys_bond_pairs
        if a in cys_by_name and b in cys_by_name
    ]

    # Render frames (900x440 px)
    pil_frames: List[Image.Image] = []
    fig = plt.figure(figsize=(9.0, 4.4), dpi=100, facecolor=COL_BG)
    gs = GridSpec(2, 2, width_ratios=[1.22, 1.0], height_ratios=[1.0, 1.0], wspace=0.22, hspace=0.38, left=0.02, right=0.96, top=0.86, bottom=0.11)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_d = fig.add_subplot(gs[0, 1])
    ax_e = fig.add_subplot(gs[1, 1])

    x_axis = np.arange(n_frames)
    d_ymax = max(frames_dist) * 1.15
    # Clip extreme initial clash for crisp energy curve readability
    e_ymin = min(frames_e) - 18.0
    e_ymax = min(max(frames_e) + 15.0, 220.0)

    for fi in range(n_frames):
        ax3d.cla()
        ax_d.cla()
        ax_e.cla()

        azim = 38.0 + 28.0 * (fi / max(1, n_frames - 1))
        _style_3d_ax(ax3d, pocket_center, half_span=8.4, elev=20.0, azim=azim)

        # Receptor backbone
        if ca_segs:
            ax3d.add_collection3d(Line3DCollection(ca_segs, colors=COL_BACKBONE, linewidths=1.3, alpha=0.55))

        # Ghost crystal adduct pose
        ghost_segs = [np.vstack([xtal_coords[i], xtal_coords[j]]) for i, j in heavy_bonds]
        ax3d.add_collection3d(
            Line3DCollection(ghost_segs, colors="#94A3B8", linewidths=1.4, linestyles="--", alpha=0.5)
        )

        # Highlight Cys481 sidechain + glowing SG sulfur sphere
        if cys_segs:
            ax3d.add_collection3d(Line3DCollection(cys_segs, colors=COL_CYS, linewidths=3.2, alpha=0.95))
        ax3d.scatter([sg_coord[0]], [sg_coord[1]], [sg_coord[2]], c="#FACC15", s=110, edgecolors="#854D0E", linewidths=1.1, depthshade=False)
        ax3d.text(sg_coord[0] + 0.5, sg_coord[1] + 0.5, sg_coord[2] + 0.6, "Cys481 SG", fontsize=7.8, fontweight="bold", color="#854D0E")

        # Active ligand pose + highlighted electrophilic warhead carbon
        l_xyz = frames_lig[fi]
        lig_segs = [np.vstack([l_xyz[i], l_xyz[j]]) for i, j in heavy_bonds]
        ax3d.add_collection3d(Line3DCollection(lig_segs, colors=COL_LIGAND, linewidths=2.4, alpha=0.95))
        atom_cols = [ELEMENT_COLORS.get(el, COL_LIGAND) for el in heavy_els]
        ax3d.scatter(
            l_xyz[heavy_idx, 0], l_xyz[heavy_idx, 1], l_xyz[heavy_idx, 2],
            c=atom_cols, s=22, edgecolors="#0F172A", linewidths=0.3, depthshade=False,
        )
        wh_pt = l_xyz[warhead_idx]
        cur_d = frames_dist[fi]
        in_zone = cur_d <= 2.15
        ax3d.scatter(
            [wh_pt[0]], [wh_pt[1]], [wh_pt[2]],
            c="#EF4444" if not in_zone else "#10B981",
            s=85, edgecolors="#0F172A", linewidths=0.9, depthshade=False,
        )

        # Forming covalent bond line between C_warhead and Cys481 SG
        ax3d.plot(
            [wh_pt[0], sg_coord[0]],
            [wh_pt[1], sg_coord[1]],
            [wh_pt[2], sg_coord[2]],
            color="#10B981" if in_zone else COL_COVBOND,
            linewidth=3.2 if in_zone else 2.0,
            linestyle="-" if in_zone else "--",
            alpha=0.95,
        )

        badge = "COVALENT ADDUCT FORMED" if in_zone else "WARHEAD APPROACHING CYS481"
        badge_col = "#065F46" if in_zone else "#92400E"
        badge_bg = "#ECFDF5" if in_zone else "#FFFBEB"
        ax3d.set_title("BTK (6DI9) ATP Pocket + Cys481 Warhead Capture", fontsize=9.6, fontweight="bold", color=COL_TEXT, pad=2)
        ax3d.text2D(
            0.03, 0.03,
            f"{badge}\nd(C_warhead, SG) = {cur_d:.2f} Å  |  RMSD = {frames_rmsd[fi]:.2f} Å",
            transform=ax3d.transAxes, fontsize=7.6, fontweight="bold", color=badge_col,
            bbox=dict(boxstyle="round,pad=0.28", facecolor=badge_bg, edgecolor=badge_col, alpha=0.94),
        )

        # Top-right: Covalent warhead distance curve
        ax_d.set_facecolor(COL_PANEL)
        ax_d.spines["top"].set_visible(False)
        ax_d.spines["right"].set_visible(False)
        ax_d.axhspan(1.65, 2.05, color="#10B981", alpha=0.18, label="Covalent zone (1.82 ± 0.2 Å)")
        ax_d.axhline(1.82, color="#059669", lw=1.1, ls="--")
        ax_d.plot(x_axis[: fi + 1], frames_dist[: fi + 1], color=COL_COVBOND, lw=2.3, label="d(C_warhead, SG)")
        ax_d.scatter([fi], [cur_d], color="#059669" if in_zone else COL_COVBOND, s=34, zorder=5)
        ax_d.set_xlim(0, n_frames - 1)
        ax_d.set_ylim(1.2, d_ymax)
        ax_d.set_ylabel("Warhead–SG Dist (Å)", fontsize=8.0, color=COL_TEXT)
        ax_d.set_title(f"Acrylamide Capture: {cur_d:.2f} Å (target 1.82 Å)", fontsize=8.6, fontweight="bold", color=COL_TEXT)
        ax_d.tick_params(labelsize=7.5)
        ax_d.grid(alpha=0.3, ls=":")
        ax_d.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92)

        # Bottom-right: OpenMM interaction energy + RMSD inset
        ax_e.set_facecolor(COL_PANEL)
        ax_e.spines["top"].set_visible(False)
        ax_e.spines["right"].set_visible(False)
        ax_e.axhline(0.0, color="#CBD5E1", lw=0.8, ls="--")
        ax_e.plot(x_axis[: fi + 1], np.clip(frames_e[: fi + 1], e_ymin, e_ymax), color=COL_OPENMM, lw=2.1, label="OpenMM SCORE.INTER")
        ax_e.scatter([fi], [np.clip(frames_e[fi], e_ymin, e_ymax)], color=COL_OPENMM, s=30, zorder=5)
        ax_e.set_xlim(0, n_frames - 1)
        ax_e.set_ylim(e_ymin, e_ymax)
        ax_e.set_xlabel("OpenMM Covalent-Restrained Docking Progress (frame)", fontsize=8.0, color=COL_TEXT)
        ax_e.set_ylabel("SCORE.INTER (kcal/mol)", fontsize=8.0, color=COL_TEXT)
        ax_e.set_title(f"Non-Bonded Pocket Energy: {frames_e[fi]:.1f} kcal/mol", fontsize=8.6, fontweight="bold", color=COL_TEXT)
        ax_e.tick_params(labelsize=7.5)
        ax_e.grid(alpha=0.3, ls=":")
        ax_e.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92)

        fig.suptitle(
            "Level 4: Covalent Warhead Docking — BTK (6DI9) Cys481 + GJJ Acrylamide",
            fontsize=11.0, fontweight="bold", color=COL_TEXT, y=0.96,
        )
        pil_frames.append(fig_to_pil(fig))

    plt.close(fig)
    out_gif = MEDIA_DIR / "covalent_docking_6di9.gif"
    _, size_mb, n_out = save_gif(pil_frames, out_gif, fps=12, n_colors=128)
    if keyframe_out is not None:
        save_keyframe_strip(pil_frames, keyframe_out)

    return {
        "gif": str(out_gif),
        "size_mb": round(size_mb, 3),
        "frames": n_out,
        "warhead_dist_start_A": round(frames_dist[0], 2),
        "warhead_dist_end_A": round(frames_dist[-1], 2),
        "rmsd_start_A": round(frames_rmsd[0], 2),
        "rmsd_end_A": round(frames_rmsd[-1], 2),
        "openmm_inter_start": round(frames_e[0], 2),
        "openmm_inter_end": round(frames_e[-1], 2),
        "runtime_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    scratch_dir = Path(os.environ.get("OPENMM_DOCK_KEYFRAME_DIR", ""))
    kf1 = (scratch_dir / "kf_classical_1uym.png") if str(scratch_dir) != "." and os.environ.get("OPENMM_DOCK_KEYFRAME_DIR") else None
    kf2 = (scratch_dir / "kf_covalent_6di9.png") if str(scratch_dir) != "." and os.environ.get("OPENMM_DOCK_KEYFRAME_DIR") else None

    print("1/2 Generating classical explicit-water docking GIF (1UYM Hsp90)...")
    m1 = generate_movie_1_classical_water_1uym(keyframe_out=kf1)
    print("   Done:", m1)

    print("2/2 Generating covalent warhead docking GIF (6DI9 BTK Cys481)...")
    m2 = generate_movie_2_covalent_6di9(keyframe_out=kf2)
    print("   Done:", m2)


if __name__ == "__main__":
    main()
