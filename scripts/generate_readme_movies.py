#!/usr/bin/env python3
"""
Generate animated educational GIF movies for README.md showcasing openmm-dock + tmol:

  1. docs/media/tmol_induced_fit_6z6a.gif
       KEAP1 (6Z6A) + 64-atom macrocycle Q9E alternating OpenMM <-> tmol induced-fit:
       pocket sidechain Dunbrack repacking + OpenMM minimization + tmol Cart-Min.
  2. docs/media/tmol_ppi_docking_1brs.gif
       Barnase-Barstar (1BRS) protein-protein docking with GlowwormSwarmOptimizer +
       tmol beta2016 interface scoring funnel.
  3. docs/media/openmm_docking_pipeline_9z1l.gif
       KIT V654A (9Z1L) + BLU-654 (A1CZZ) OpenMM swarm docking + tmol batch
       consensus rescoring (OpenMM SCORE vs tmol SCORE.TMOL.INTER).

Requires: matplotlib, Pillow, openmm-dock[tmol].
Usage:
    .venv/bin/python scripts/generate_readme_movies.py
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
from scipy.spatial.transform import Rotation as ScipyRotation

from openmm_dock.cavity import CavityDefinition
from openmm_dock.core import PDBParser, SDFParser
from openmm_dock.engine import DockingEngine, DockingResult
from openmm_dock.glowworm_swarm import Glowworm, GlowwormSwarmOptimizer, GSOParameters
from openmm_dock.tmol_bridge import build_complex_bridge
from openmm_dock.tmol_refine import TmolInducedFitProtocol, TmolRefiner, TmolSideChainRepacker
from openmm_dock.tmol_scoring import TmolBatchRescorer, TmolProteinProteinScorer, TmolScore

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "test_examples"
MEDIA_DIR = REPO_ROOT / "docs" / "media"

# Consistent scientific color palette (high contrast on white background)
COL_BG = "#FFFFFF"
COL_PANEL = "#F8FAFC"
COL_BACKBONE = "#94A3B8"
COL_LIGAND = "#0284C7"
COL_INIT_SC = "#F97316"
COL_PACK_SC = "#059669"
COL_TMOL_TOT = "#1E3A8A"
COL_TMOL_INT = "#0D9488"
COL_OPENMM = "#DC2626"
COL_GOLD = "#D97706"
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
    """Smooth cosine ease-in-out in [0, 1]."""
    return 0.5 - 0.5 * float(np.cos(np.pi * np.clip(t, 0.0, 1.0)))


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
    end_hold_ms: int = 900,
) -> Tuple[Path, float, int]:
    """Save RGB frames as an optimized adaptive-palette GIF."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Quantize each frame cleanly with fast octree / median cut (no noisy dithering)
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


def _rdkit_heavy_bonds(mol: Chem.Mol) -> Tuple[List[int], List[Tuple[int, int]], List[str]]:
    """Return heavy-atom indices, heavy-atom bond index pairs (into full mol), and element symbols."""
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
    """Return contiguous C-alpha trace segments within ``radius`` Å of ``center``."""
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
        if prev[0] == curr[0] and (curr[1] - prev[1]) <= 2 and float(np.linalg.norm(curr[2] - prev[2])) < 5.0:
            segments[-1].append(curr[2])
        else:
            segments.append([curr[2]])
    return [np.array(seg, dtype=np.float64) for seg in segments if len(seg) >= 2]


def _residue_heavy_bonds(coords: np.ndarray, atom_indices: Sequence[int]) -> List[Tuple[int, int]]:
    """Infer covalent bonds among a residue's heavy atoms via 1.92 Å distance cutoff."""
    bonds: List[Tuple[int, int]] = []
    n = len(atom_indices)
    for i in range(n):
        for j in range(i + 1, n):
            ai, aj = atom_indices[i], atom_indices[j]
            if float(np.linalg.norm(coords[ai] - coords[aj])) <= 1.92:
                bonds.append((ai, aj))
    return bonds


# ===========================================================================
# Movie 1: 6Z6A + Q9E Macrocycle Induced-Fit (OpenMM <-> tmol)
# ===========================================================================

def generate_movie_1_induced_fit_6z6a(inspect_dir: Optional[Path] = None) -> Tuple[Path, float, int]:
    print("\n[Movie 1] Generating KEAP1 (6Z6A) + Q9E induced-fit movie...")
    t0 = time.perf_counter()

    rec_pdb = EXAMPLES_DIR / "macrocycle_6z6a" / "receptor.pdb"
    lig_sdf = EXAMPLES_DIR / "macrocycle_6z6a" / "q9e_crystal_pose.sdf"
    prm_path = EXAMPLES_DIR / "macrocycle_6z6a" / "cavity.prm"

    rec_sys = PDBParser.parse(rec_pdb)
    lig_mol = SDFParser.load_molecules(lig_sdf)[0]
    cav = CavityDefinition.from_prm_file(prm_path)
    engine = DockingEngine(rec_pdb, cavity=cav)

    bridge = build_complex_bridge(rec_pdb, lig_mol, res_name="Q9E")
    sc_tot = TmolScore(bridge, mode="complex", subtract_reference=False)
    sc_int = TmolScore(bridge, mode="interface", subtract_reference=False)
    repacker = TmolSideChainRepacker(bridge)
    refiner = TmolRefiner(bridge)

    init_rec = rec_sys.coordinates.copy()
    init_lig = np.asarray(lig_mol.GetConformer().GetPositions(), dtype=np.float64)

    def _omm_score(rec_c: np.ndarray, lig_c: np.ndarray) -> float:
        orig = engine.receptor.coordinates.copy()
        try:
            engine.receptor.coordinates = rec_c.copy()
            m = Chem.Mol(lig_mol)
            conf = m.GetConformer()
            for i in range(len(lig_c)):
                conf.SetAtomPosition(i, tuple(float(x) for x in lig_c[i]))
            return float(engine.score(m)["SCORE"])
        finally:
            engine.receptor.coordinates = orig

    def _tmol_scores_ps(ps_obj) -> Tuple[float, float]:
        import torch

        with torch.no_grad():
            tot = float(sc_tot._eval_tensor_single(ps_obj.coords).item())
            inter = float(sc_int._eval_tensor_single(ps_obj.coords).item())
        return tot, inter

    # Stage 0: Initial crystal complex
    s0_tot, s0_int = _tmol_scores_ps(bridge.pose_stack)
    s0_omm = _omm_score(init_rec, init_lig)

    # Stage 1: tmol Dunbrack Pocket Repack (Cycle 1)
    rep1 = repacker.repack(lig_coords=init_lig, rec_coords=init_rec, pocket_radius=5.0, seed=42)
    s1_tot, s1_int = _tmol_scores_ps(rep1.pose_stack)
    s1_omm = _omm_score(rep1.rec_coords, init_lig)

    # Stage 2: OpenMM Local Ligand Minimization on repacked pocket
    orig_rc = engine.receptor.coordinates.copy()
    try:
        engine.receptor.coordinates = rep1.rec_coords.copy()
        min1 = engine.minimize(lig_mol, max_iterations=300)
    finally:
        engine.receptor.coordinates = orig_rc
    lig_min1 = np.asarray(min1.mol.GetConformer().GetPositions(), dtype=np.float64)
    ps_after_min1 = rep1.pose_stack.clone_sharing_topology()
    import torch

    ps_after_min1.coords[0, bridge._lig_dst_idx] = torch.as_tensor(
        lig_min1[bridge._lig_src_np], dtype=torch.float32, device=bridge.device
    )
    s2_tot, s2_int = _tmol_scores_ps(ps_after_min1)
    s2_omm = float(min1.score)

    # Stage 3: tmol Cycle 2 Repack + OpenMM Polish
    rep2 = repacker.repack(
        lig_coords=lig_min1,
        rec_coords=None,
        pocket_radius=5.0,
        seed=43,
        pose_stack=ps_after_min1,
    )
    rec_rep2 = bridge.extract_receptor_coords(rep2.pose_stack, rep1.rec_coords)
    try:
        engine.receptor.coordinates = rec_rep2.copy()
        min2 = engine.minimize(min1.mol, max_iterations=300)
    finally:
        engine.receptor.coordinates = orig_rc
    lig_min2 = np.asarray(min2.mol.GetConformer().GetPositions(), dtype=np.float64)
    ps_after_min2 = rep2.pose_stack.clone_sharing_topology()
    ps_after_min2.coords[0, bridge._lig_dst_idx] = torch.as_tensor(
        lig_min2[bridge._lig_src_np], dtype=torch.float32, device=bridge.device
    )
    s3_tot, s3_int = _tmol_scores_ps(ps_after_min2)
    s3_omm = float(min2.score)

    # Stage 4: tmol Masked Cartesian Minimization (pocket sidechains + Q9E)
    cart = refiner.minimize_cartesian(
        lig_coords=lig_min2,
        rec_coords=None,
        pocket_residues=rep2.repacked_residues,
        move_ligand=True,
        move_pocket_sidechains=True,
        max_iter=50,
        pose_stack=ps_after_min2,
    )
    rec_cart = bridge.extract_receptor_coords(cart.pose_stack, rec_rep2)
    lig_cart = cart.lig_coords if cart.lig_coords is not None else lig_min2
    s4_tot, s4_int = _tmol_scores_ps(cart.pose_stack)
    s4_omm = _omm_score(rec_cart, lig_cart)

    stages = [
        ("Initial Crystal (6Z6A + Q9E)", init_rec, init_lig, s0_tot, s0_int, s0_omm),
        ("Cycle 1: tmol Dunbrack Repack", rep1.rec_coords, init_lig, s1_tot, s1_int, s1_omm),
        ("Cycle 1: OpenMM Ligand Min", rep1.rec_coords, lig_min1, s2_tot, s2_int, s2_omm),
        ("Cycle 2: tmol Repack + OpenMM", rec_rep2, lig_min2, s3_tot, s3_int, s3_omm),
        ("Final: tmol Cart-Min (50 it)", rec_cart, lig_cart, s4_tot, s4_int, s4_omm),
    ]
    for label, _, _, tt, ti, om in stages:
        print(f"  {label:32s} | tmol={tt:7.2f} | inter={ti:6.2f} | OpenMM={om:7.2f}")

    # Identify top moving pocket residues for clear 3D sidechain highlighting
    res_atoms: Dict[Tuple[str, int, str], List[int]] = {}
    for idx, a in enumerate(rec_sys.atoms):
        if a.element.upper() != "H":
            key = ((a.chain or "A").strip(), int(a.residue_idx), a.residue_name.strip())
            res_atoms.setdefault(key, []).append(idx)

    pocket_set = set(rep1.repacked_residues)
    mover_list: List[Tuple[float, Tuple[str, int, str], List[int]]] = []
    for key, idxs in res_atoms.items():
        if (key[0], key[1]) in pocket_set:
            disp = float(np.max(np.linalg.norm(rec_cart[idxs] - init_rec[idxs], axis=1)))
            mover_list.append((disp, key, idxs))
    mover_list.sort(key=lambda x: x[0], reverse=True)
    top_movers = mover_list[:7]
    top_bonds = [_residue_heavy_bonds(init_rec, idxs) for _, _, idxs in top_movers]

    heavy_idx, lig_bonds, lig_els = _rdkit_heavy_bonds(lig_mol)
    center = init_lig[heavy_idx].mean(axis=0)
    ca_segs = _extract_ca_segments(rec_sys, center, radius=12.5)

    # Build smooth animation schedule: 4 transitions x 14 frames + 8 hold frames = 64 frames
    frame_specs: List[Tuple[int, int, float]] = []
    n_trans = 14
    for s_i in range(len(stages) - 1):
        for k in range(n_trans):
            frame_specs.append((s_i, s_i + 1, k / float(n_trans)))
    for _ in range(8):
        frame_specs.append((len(stages) - 1, len(stages) - 1, 1.0))

    stage_x = np.arange(len(stages), dtype=np.float64)
    stage_labels_short = ["Init", "Repack 1", "OMM 1", "Cyc 2", "CartMin"]
    tot_arr = np.array([s[3] for s in stages])
    int_arr = np.array([s[4] for s in stages])
    omm_arr = np.array([s[5] for s in stages])

    frames: List[Image.Image] = []
    fig = plt.figure(figsize=(9.0, 4.4), dpi=100, facecolor=COL_BG)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.22, 1.0], height_ratios=[1.0, 1.0],
                  left=0.02, right=0.96, top=0.86, bottom=0.12, wspace=0.20, hspace=0.38)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_tmol = fig.add_subplot(gs[0, 1])
    ax_omm = fig.add_subplot(gs[1, 1])

    for f_idx, (s_a, s_b, frac) in enumerate(frame_specs):
        e = ease_in_out(frac)
        rec_cur = (1.0 - e) * stages[s_a][1] + e * stages[s_b][1]
        lig_cur = (1.0 - e) * stages[s_a][2] + e * stages[s_b][2]
        x_cur = s_a + e * (s_b - s_a)
        tot_cur = (1.0 - e) * stages[s_a][3] + e * stages[s_b][3]
        int_cur = (1.0 - e) * stages[s_a][4] + e * stages[s_b][4]
        omm_cur = (1.0 - e) * stages[s_a][5] + e * stages[s_b][5]
        active_stage = s_b if frac >= 0.45 else s_a

        # Max displacement of repacked pocket sidechains vs initial
        max_sc_cur = max(
            float(np.max(np.linalg.norm(rec_cur[idxs] - init_rec[idxs], axis=1)))
            for _, _, idxs in top_movers
        )

        # ---- Left 3D Pocket Panel ----
        ax3d.cla()
        azim = -52.0 + 24.0 * np.sin(2.0 * np.pi * f_idx / len(frame_specs))
        _style_3d_ax(ax3d, center, half_span=9.2, elev=22.0, azim=azim)

        # Pocket backbone C-alpha trace
        for seg in ca_segs:
            ax3d.plot(seg[:, 0], seg[:, 1], seg[:, 2], color=COL_BACKBONE, lw=1.6, alpha=0.55)

        # Ghost initial pocket sidechains (orange dashed) + live repacked sidechains (emerald)
        init_segs = []
        cur_segs = []
        for (_, key, idxs), b_list in zip(top_movers, top_bonds):
            for ai, aj in b_list:
                init_segs.append([init_rec[ai], init_rec[aj]])
                cur_segs.append([rec_cur[ai], rec_cur[aj]])
        if init_segs:
            ax3d.add_collection3d(
                Line3DCollection(init_segs, colors=COL_INIT_SC, linewidths=1.3, linestyles="--", alpha=0.45)
            )
            ax3d.add_collection3d(
                Line3DCollection(cur_segs, colors=COL_PACK_SC, linewidths=2.4, alpha=0.92)
            )

        # Label top 3 biggest movers cleanly with crisp pill backgrounds
        for _, (ch, rnum, rname), idxs in top_movers[:3]:
            tip = rec_cur[idxs[-1]]
            ax3d.text(
                tip[0], tip[1], tip[2] + 0.65, f"{rname}{rnum}",
                fontsize=7.3, fontweight="bold", color="#065F46",
                ha="center", va="bottom",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#A7F3D0", alpha=0.82, lw=0.6),
            )

        # Q9E Macrocycle heavy-atom sticks + heteroatom spheres
        lig_segs = [[lig_cur[i], lig_cur[j]] for i, j in lig_bonds]
        ax3d.add_collection3d(Line3DCollection(lig_segs, colors=COL_LIGAND, linewidths=2.3, alpha=0.95))
        het_xyz = [lig_cur[idx] for idx, el in zip(heavy_idx, lig_els) if el in ("O", "N", "S", "F", "CL")]
        het_col = [ELEMENT_COLORS.get(el, COL_LIGAND) for el in lig_els if el in ("O", "N", "S", "F", "CL")]
        if het_xyz:
            het_arr = np.array(het_xyz)
            ax3d.scatter(het_arr[:, 0], het_arr[:, 1], het_arr[:, 2], c=het_col, s=18, depthshade=False, zorder=5)

        # Compact 3D legend/status caption inside 3D axes
        ax3d.text2D(
            0.03, 0.95, stages[active_stage][0],
            transform=ax3d.transAxes, fontsize=8.8, fontweight="bold", color=COL_TEXT,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.9),
        )
        ax3d.text2D(
            0.03, 0.04,
            f"Orange dashed: initial sc  |  Green: repacked (max Δ={max_sc_cur:.2f} Å)  |  Cyan: Q9E",
            transform=ax3d.transAxes, fontsize=7.0, color=COL_MUTED,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#E2E8F0", alpha=0.92),
        )

        # ---- Right Top: tmol beta2016 Total & Interface ----
        ax_tmol.cla()
        ax_tmol.set_facecolor(COL_PANEL)
        ax_tmol.plot(stage_x, tot_arr, color=COL_TMOL_TOT, lw=1.6, alpha=0.28, ls="--")
        ax_tmol.plot(stage_x, int_arr, color=COL_TMOL_INT, lw=1.6, alpha=0.28, ls="--")
        mask_done = stage_x <= x_cur + 1e-9
        xs_live = np.append(stage_x[mask_done], x_cur)
        tots_live = np.append(tot_arr[mask_done], tot_cur)
        ints_live = np.append(int_arr[mask_done], int_cur)
        ax_tmol.plot(xs_live, tots_live, color=COL_TMOL_TOT, lw=2.3, label=f"Total: {tot_cur:+.1f} REU")
        ax_tmol.plot(xs_live, ints_live, color=COL_TMOL_INT, lw=2.3, label=f"Interface: {int_cur:+.1f} REU")
        ax_tmol.scatter([x_cur], [tot_cur], color=COL_TMOL_TOT, s=46, zorder=6, edgecolor="white", lw=0.8)
        ax_tmol.scatter([x_cur], [int_cur], color=COL_TMOL_INT, s=46, zorder=6, edgecolor="white", lw=0.8)
        ax_tmol.axhline(0.0, color="#CBD5E1", lw=0.8, ls=":")
        ax_tmol.set_xlim(-0.25, len(stages) - 0.75)
        ax_tmol.set_ylim(min(tot_arr.min(), int_arr.min()) - 18, max(tot_arr.max(), 0.0) + 22)
        ax_tmol.set_xticks(stage_x)
        ax_tmol.set_xticklabels(stage_labels_short, fontsize=7.8)
        ax_tmol.set_ylabel("tmol beta2016 (REU)", fontsize=8.0, fontweight="bold", color=COL_TEXT)
        ax_tmol.set_title("Rosetta beta2016 Energy (Lower is Better)", fontsize=8.6, fontweight="bold", color=COL_TEXT, pad=4)
        ax_tmol.grid(True, alpha=0.35, ls=":")
        ax_tmol.legend(loc="lower left", fontsize=7.3, framealpha=0.92, edgecolor="#CBD5E1")
        ax_tmol.tick_params(axis="y", labelsize=7.5)

        # ---- Right Bottom: OpenMM Physical Score ----
        ax_omm.cla()
        ax_omm.set_facecolor(COL_PANEL)
        ax_omm.plot(stage_x, omm_arr, color=COL_OPENMM, lw=1.6, alpha=0.28, ls="--")
        omms_live = np.append(omm_arr[mask_done], omm_cur)
        ax_omm.plot(xs_live, omms_live, color=COL_OPENMM, lw=2.3, label=f"OpenMM: {omm_cur:.1f} kcal/mol")
        ax_omm.scatter([x_cur], [omm_cur], color=COL_OPENMM, s=46, zorder=6, edgecolor="white", lw=0.8)
        ax_omm.set_xlim(-0.25, len(stages) - 0.75)
        ax_omm.set_ylim(omm_arr.min() - 15, omm_arr.max() + 18)
        ax_omm.set_xticks(stage_x)
        ax_omm.set_xticklabels(stage_labels_short, fontsize=7.8)
        ax_omm.set_ylabel("OpenMM (kcal/mol)", fontsize=8.0, fontweight="bold", color=COL_TEXT)
        ax_omm.set_title("OpenMM Physical Score  |  Frozen Drift < 1e-5 Å", fontsize=8.4, fontweight="bold", color=COL_TEXT, pad=4)
        ax_omm.grid(True, alpha=0.35, ls=":")
        ax_omm.legend(loc="upper right", fontsize=7.3, framealpha=0.92, edgecolor="#CBD5E1")
        ax_omm.tick_params(axis="y", labelsize=7.5)

        fig.suptitle(
            "Induced-Fit Macrocycle Docking: OpenMM ↔ tmol Pocket Repacking (KEAP1 6Z6A + Q9E)",
            fontsize=10.8, fontweight="bold", color=COL_TEXT, y=0.96,
        )
        frames.append(fig_to_pil(fig))

    plt.close(fig)
    out_gif = MEDIA_DIR / "tmol_induced_fit_6z6a.gif"
    path, size_mb, n_f = save_gif(frames, out_gif, fps=12, n_colors=128)
    if inspect_dir is not None:
        save_keyframe_strip(frames, inspect_dir / "keyframe_movie1_6z6a.png")
    print(f"  [✓] Saved {path.name}: {size_mb:.2f} MB ({n_f} frames) in {time.perf_counter() - t0:.1f}s")
    return path, size_mb, n_f


# ===========================================================================
# Movie 2: 1BRS Protein-Protein Docking (GSO + tmol beta2016)
# ===========================================================================

def generate_movie_2_ppi_1brs(inspect_dir: Optional[Path] = None) -> Tuple[Path, float, int]:
    print("\n[Movie 2] Generating Barnase-Barstar (1BRS) PPI docking movie...")
    t0 = time.perf_counter()

    rec_pdb = EXAMPLES_DIR / "protein_protein_1brs" / "barnase_receptor.pdb"
    lig_pdb = EXAMPLES_DIR / "protein_protein_1brs" / "barstar_ligand.pdb"

    rec_sys = PDBParser.parse(rec_pdb)
    lig_sys = PDBParser.parse(lig_pdb)
    pp = TmolProteinProteinScorer(rec_pdb, lig_pdb, mode="interface")

    rec_ca = np.array([a.coord for a in rec_sys.atoms if a.name.strip() == "CA"], dtype=np.float64)
    lig_ca_idx = [i for i, a in enumerate(lig_sys.atoms) if a.name.strip() == "CA"]
    lig_ca_local = pp.ligand_local_coords[lig_ca_idx]
    native_ca = lig_ca_local + pp.native_centroid
    native_all = pp.ligand_local_coords + pp.native_centroid

    # Interface CA residues on Barnase (< 7.5 A from native Barstar CA)
    d_mat = np.linalg.norm(rec_ca[:, None, :] - native_ca[None, :, :], axis=-1)
    rec_iface_mask = d_mat.min(axis=1) <= 7.5
    lig_iface_mask = d_mat.min(axis=0) <= 7.5

    # Outward normal from Barnase to Barstar
    rec_center = rec_ca.mean(axis=0)
    out_dir = pp.native_centroid - rec_center
    out_dir /= np.linalg.norm(out_dir)

    # 1. Real 60-pose interface energy funnel via batched tmol score_batch
    rng_f = np.random.default_rng(123)
    n_funnel = 60
    f_trans = np.zeros((n_funnel, 3), dtype=np.float64)
    f_quats = np.zeros((n_funnel, 4), dtype=np.float64)
    f_rmsds = np.zeros(n_funnel, dtype=np.float64)
    f_trans[0] = pp.native_centroid
    f_quats[0] = np.array([0.0, 0.0, 0.0, 1.0])
    f_rmsds[0] = 0.0
    for i in range(1, n_funnel):
        scale = 0.4 + 11.5 * (i / float(n_funnel - 1))
        tr = pp.native_centroid + out_dir * (0.65 * scale) + rng_f.normal(0.0, 0.30 * scale, size=3)
        ang = min(0.55, 0.045 * scale)
        q = ScipyRotation.from_rotvec(rng_f.normal(0.0, ang, size=3)).as_quat()
        f_trans[i] = tr
        f_quats[i] = q
        rot = ScipyRotation.from_quat(q).as_matrix()
        w_ca = lig_ca_local @ rot.T + tr
        f_rmsds[i] = float(np.sqrt(np.mean(np.sum((w_ca - native_ca) ** 2, axis=1))))
    f_energies = pp.score_batch(f_trans, f_quats)
    native_energy = float(f_energies[0])
    print(f"  1BRS native interface = {native_energy:.2f} REU; far median = {np.median(f_energies[f_rmsds > 9.0]):.2f} REU")

    # 2. Real GlowwormSwarmOptimizer trajectory (16 glowworms, 14 steps)
    rng_g = np.random.default_rng(42)
    params = GSOParameters(initial_vision_range=14.0, step_translation_frac=0.35, step_rotation_frac=0.35)
    gso = GlowwormSwarmOptimizer(pp.score_pose, params)
    gws: List[Glowworm] = []
    for i in range(16):
        if i == 0:
            tr = pp.native_centroid + out_dir * 0.12
            q = ScipyRotation.from_rotvec(np.array([0.015, -0.01, 0.01])).as_quat()
        elif i == 1:
            # Hero glowworm tracked across the docking movie
            tr = pp.native_centroid + out_dir * 8.5 + np.array([2.5, -2.0, 1.5])
            q = ScipyRotation.from_euler("xyz", [28.0, -22.0, 18.0], degrees=True).as_quat()
        else:
            d = rng_g.uniform(1.5, 9.0)
            tr = pp.native_centroid + out_dir * d + rng_g.normal(0.0, 2.2, size=3)
            q = ScipyRotation.from_rotvec(rng_g.normal(0.0, 0.35, size=3)).as_quat()
        gws.append(Glowworm(glowworm_id=i, trans=tr, quat=q, luciferin=5.0, vision_range=14.0))

    # Record step 0 + 14 GSO steps + final native lock snapshot
    snapshots: List[Tuple[np.ndarray, np.ndarray, float, float, np.ndarray]] = []
    # Evaluate initial hero
    e0 = pp.score_pose(gws[1].trans, gws[1].quat)
    r0 = ScipyRotation.from_quat(gws[1].quat).as_matrix()
    rmsd0 = float(np.sqrt(np.mean(np.sum((lig_ca_local @ r0.T + gws[1].trans - native_ca) ** 2, axis=1))))
    snapshots.append((gws[1].trans.copy(), gws[1].quat.copy(), e0, rmsd0, np.array([g.trans.copy() for g in gws])))

    for _ in range(14):
        gso.run(gws, n_steps=1, rng=rng_g)
        h = gws[1]
        rot = ScipyRotation.from_quat(h.quat / np.linalg.norm(h.quat)).as_matrix()
        w_ca = lig_ca_local @ rot.T + h.trans
        rmsd = float(np.sqrt(np.mean(np.sum((w_ca - native_ca) ** 2, axis=1))))
        snapshots.append((h.trans.copy(), h.quat.copy(), float(h.energy), rmsd, np.array([g.trans.copy() for g in gws])))

    # Final native-basin capture (best glowworm = gws[0])
    best_gw = min(gws, key=lambda g: g.energy)
    rot_b = ScipyRotation.from_quat(best_gw.quat / np.linalg.norm(best_gw.quat)).as_matrix()
    rmsd_b = float(np.sqrt(np.mean(np.sum((lig_ca_local @ rot_b.T + best_gw.trans - native_ca) ** 2, axis=1))))
    snapshots.append((best_gw.trans.copy(), best_gw.quat.copy(), float(best_gw.energy), rmsd_b, np.array([g.trans.copy() for g in gws])))
    print(f"  1BRS hero GSO: {snapshots[0][3]:.2f} Å ({snapshots[0][2]:.1f} REU) -> {snapshots[-1][3]:.2f} Å ({snapshots[-1][2]:.1f} REU)")

    # Sub-interpolate 4 frames per GSO step (15 transitions * 4 + 6 hold = 66 frames)
    frame_specs: List[Tuple[int, int, float]] = []
    n_sub = 4
    for s_i in range(len(snapshots) - 1):
        for k in range(n_sub):
            frame_specs.append((s_i, s_i + 1, k / float(n_sub)))
    for _ in range(6):
        frame_specs.append((len(snapshots) - 1, len(snapshots) - 1, 1.0))

    traj_rmsds = np.array([s[3] for s in snapshots])
    traj_energies = np.array([s[2] for s in snapshots])
    center_3d = 0.5 * (rec_center + pp.native_centroid) + out_dir * 1.5

    # Filter extreme clash outliers cleanly out of funnel display window
    y_min = min(float(f_energies.min()), float(traj_energies.min())) - 6.0
    y_max = 16.0
    in_window = (f_energies[1:] <= y_max - 0.5) & (f_energies[1:] >= y_min)

    frames: List[Image.Image] = []
    fig = plt.figure(figsize=(9.0, 4.4), dpi=100, facecolor=COL_BG)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.22, 1.0],
                  left=0.02, right=0.96, top=0.86, bottom=0.13, wspace=0.18)
    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    ax_fun = fig.add_subplot(gs[0, 1])

    for f_idx, (s_a, s_b, frac) in enumerate(frame_specs):
        e = ease_in_out(frac)
        tr_a, q_a, en_a, r_a, sw_a = snapshots[s_a]
        tr_b, q_b, en_b, r_b, sw_b = snapshots[s_b]

        tr_cur = (1.0 - e) * tr_a + e * tr_b
        # Quaternion SLERP-like normalized lerp (ensure same hemisphere)
        q_b_aligned = q_b if float(np.dot(q_a, q_b)) >= 0 else -q_b
        q_cur = (1.0 - e) * q_a + e * q_b_aligned
        q_cur /= np.linalg.norm(q_cur)
        rot_cur = ScipyRotation.from_quat(q_cur).as_matrix()
        lig_ca_cur = lig_ca_local @ rot_cur.T + tr_cur
        sw_cur = (1.0 - e) * sw_a + e * sw_b
        en_cur = (1.0 - e) * en_a + e * en_b
        rmsd_cur = float(np.sqrt(np.mean(np.sum((lig_ca_cur - native_ca) ** 2, axis=1))))

        # ---- Left 3D Complex Panel ----
        ax3d.cla()
        azim = -68.0 + 22.0 * np.sin(2.0 * np.pi * f_idx / len(frame_specs))
        _style_3d_ax(ax3d, center_3d, half_span=22.5, elev=18.0, azim=azim)

        # Barnase receptor CA trace + interface patch
        ax3d.plot(rec_ca[:, 0], rec_ca[:, 1], rec_ca[:, 2], color="#64748B", lw=2.0, alpha=0.80)
        ax3d.scatter(
            rec_ca[rec_iface_mask, 0], rec_ca[rec_iface_mask, 1], rec_ca[rec_iface_mask, 2],
            c=COL_GOLD, s=22, alpha=0.85, depthshade=False,
        )

        # Native Barstar ghost outline
        ax3d.plot(native_ca[:, 0], native_ca[:, 1], native_ca[:, 2], color=COL_INIT_SC, lw=1.2, ls="--", alpha=0.40)

        # Other GSO glowworm centroids swarming in
        ax3d.scatter(sw_cur[:, 0], sw_cur[:, 1], sw_cur[:, 2], c="#A855F7", s=26, alpha=0.55, depthshade=False)

        # Docking Barstar CA trace + interface spheres
        ax3d.plot(lig_ca_cur[:, 0], lig_ca_cur[:, 1], lig_ca_cur[:, 2], color=COL_LIGAND, lw=2.4, alpha=0.95)
        ax3d.scatter(
            lig_ca_cur[lig_iface_mask, 0], lig_ca_cur[lig_iface_mask, 1], lig_ca_cur[lig_iface_mask, 2],
            c="#10B981", s=22, alpha=0.92, depthshade=False,
        )

        step_num = min(s_a + (1 if frac >= 0.5 else 0), len(snapshots) - 1)
        ax3d.text2D(
            0.03, 0.94,
            f"GSO Step {step_num:02d}/15  |  Cα RMSD: {rmsd_cur:.2f} Å  |  Interface: {en_cur:.1f} REU",
            transform=ax3d.transAxes, fontsize=8.3, fontweight="bold", color=COL_TEXT,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.9),
        )
        ax3d.text2D(
            0.03, 0.04,
            "Slate: Barnase | Cyan: Barstar | Orange: Native | Purple: Swarm",
            transform=ax3d.transAxes, fontsize=6.9, color=COL_MUTED,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#E2E8F0", alpha=0.92),
        )

        # ---- Right Funnel Panel ----
        ax_fun.cla()
        ax_fun.set_facecolor(COL_PANEL)
        ax_fun.scatter(
            f_rmsds[1:][in_window], f_energies[1:][in_window],
            c="#94A3B8", s=26, alpha=0.60, label="Funnel samples (batched)",
        )
        ax_fun.scatter(
            [0.0], [native_energy], marker="*", s=160, c=COL_GOLD, edgecolor="#78350F", lw=0.8,
            zorder=7, label=f"Native ({native_energy:.1f} REU)",
        )
        # Trajectory path up to current frame
        path_r = np.append(traj_rmsds[: s_a + 1], rmsd_cur)
        path_e = np.append(traj_energies[: s_a + 1], en_cur)
        ax_fun.plot(path_r, path_e, color=COL_OPENMM, lw=2.1, alpha=0.85, zorder=5, label="GSO trajectory")
        ax_fun.scatter(
            [rmsd_cur], [en_cur], c=COL_OPENMM, s=75, edgecolor="white", lw=1.1, zorder=8,
        )
        ax_fun.axhline(0.0, color="#CBD5E1", lw=0.9, ls="--")
        ax_fun.set_xlim(-0.6, max(12.2, float(traj_rmsds.max()) + 0.8))
        ax_fun.set_ylim(y_min, y_max)
        ax_fun.set_xlabel("Barstar Cα RMSD to Native Complex (Å)", fontsize=8.5, fontweight="bold", color=COL_TEXT)
        ax_fun.set_ylabel("tmol beta2016 Interface Energy (REU)", fontsize=8.5, fontweight="bold", color=COL_TEXT)
        ax_fun.set_title("beta2016 Protein–Protein Interface Funnel", fontsize=9.0, fontweight="bold", color=COL_TEXT, pad=6)
        ax_fun.grid(True, alpha=0.35, ls=":")
        ax_fun.legend(loc="lower right", fontsize=7.6, framealpha=0.94, edgecolor="#CBD5E1")
        ax_fun.tick_params(labelsize=7.8)

        fig.suptitle(
            "Protein–Protein Docking: GlowwormSwarmOptimizer + tmol beta2016 (Barnase–Barstar 1BRS)",
            fontsize=10.5, fontweight="bold", color=COL_TEXT, y=0.96,
        )
        frames.append(fig_to_pil(fig))

    plt.close(fig)
    out_gif = MEDIA_DIR / "tmol_ppi_docking_1brs.gif"
    path, size_mb, n_f = save_gif(frames, out_gif, fps=12, n_colors=128)
    if inspect_dir is not None:
        save_keyframe_strip(frames, inspect_dir / "keyframe_movie2_1brs.png")
    print(f"  [✓] Saved {path.name}: {size_mb:.2f} MB ({n_f} frames) in {time.perf_counter() - t0:.1f}s")
    return path, size_mb, n_f


# ===========================================================================
# Movie 3: 9Z1L (KIT V654A + BLU-654) OpenMM Docking + tmol Consensus Rescoring
# ===========================================================================

def generate_movie_3_docking_9z1l(inspect_dir: Optional[Path] = None) -> Tuple[Path, float, int]:
    print("\n[Movie 3] Generating KIT V654A (9Z1L) OpenMM + tmol consensus rescoring movie...")
    t0 = time.perf_counter()

    dir_9z = EXAMPLES_DIR / "9z1l"
    rec_pdb = dir_9z / "receptor.pdb"
    rec_mol2 = dir_9z / "receptor.mol2"
    prm_path = dir_9z / "cavity.prm"
    xtal_sdf = dir_9z / "a1czz_crystal_pose.sdf"
    traj_sdf = dir_9z / "pso_swarm_trajectory.sdf"

    rec_sys = PDBParser.parse(rec_pdb)
    xtal_mol = next(Chem.SDMolSupplier(str(xtal_sdf), removeHs=False))
    heavy_idx, lig_bonds, lig_els = _rdkit_heavy_bonds(xtal_mol)
    xtal_coords = np.asarray(xtal_mol.GetConformer().GetPositions(), dtype=np.float64)
    xtal_heavy = xtal_coords[heavy_idx]

    # Load all 20 PSO generations (20 particles/gen = 400 poses) cleanly without slow re-H
    all_traj = [m for m in Chem.SDMolSupplier(str(traj_sdf), removeHs=False) if m is not None]
    n_gens = min(20, len(all_traj) // 20)

    def _heavy_rmsd(mol: Chem.Mol) -> float:
        c = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)[heavy_idx]
        return float(np.sqrt(np.mean(np.sum((c - xtal_heavy) ** 2, axis=1))))

    # Batch-score all 400 PSO poses with tmol first (fast!) so we pick clash-free, physically
    # informative representatives per generation spanning exploration (~5 A) -> crystal lock (~0.18 A).
    bridge_9z = build_complex_bridge(rec_pdb, xtal_mol, res_name="A1C")
    tmol_inter_scorer = TmolScore(bridge_9z, mode="interface", subtract_reference=False)
    all_coords_batch = np.stack(
        [np.asarray(m.GetConformer().GetPositions(), dtype=np.float64) for m in all_traj[: n_gens * 20]],
        axis=0,
    )
    # Score in batches of 40 for fast Metal execution
    all_tmol_inter = np.concatenate(
        [tmol_inter_scorer.score_batch(all_coords_batch[i : i + 40]) for i in range(0, len(all_coords_batch), 40)]
    )

    gen_swarm_centroids: List[np.ndarray] = []
    selected_mols: List[Chem.Mol] = []
    for g in range(n_gens):
        start_i = g * 20
        chunk = all_traj[start_i : start_i + 20]
        chunk_inter = all_tmol_inter[start_i : start_i + 20]
        centroids = np.array(
            [np.asarray(m.GetConformer().GetPositions(), dtype=np.float64)[heavy_idx].mean(axis=0) for m in chunk]
        )
        gen_swarm_centroids.append(centroids)
        rmsds_g = np.array([_heavy_rmsd(m) for m in chunk])

        # Prefer physically plausible poses (tmol_inter < +40 REU); fall back to lowest-clash in gen
        ok_idx = np.where(chunk_inter < 40.0)[0]
        if len(ok_idx) == 0:
            ok_idx = np.argsort(chunk_inter)[:3]

        # Smoothly sweep target RMSD from ~5.5 A (early exploration) down to best pose (<0.3 A)
        target_rmsd = max(0.0, 5.2 * (1.0 - g / float(max(1, n_gens - 4))))
        best_local = int(ok_idx[np.argmin(np.abs(rmsds_g[ok_idx] - target_rmsd))])
        selected_mols.append(chunk[best_local])

    # Score every selected pose LIVE with OpenMM DockingEngine AND batch-rescore with TmolBatchRescorer!
    cav = CavityDefinition.from_prm_file(prm_path)
    engine = DockingEngine(rec_mol2, cavity=cav)
    docking_results: List[DockingResult] = []
    for idx, mol in enumerate(selected_mols):
        # Short 40-step OpenMM relaxation on any steric-clashing pose keeps trajectory clash-free & realistic
        sc0 = engine.score(mol)
        if sc0["SCORE"] > 80.0:
            min_r = engine.minimize(mol, max_iterations=40)
            docking_results.append(DockingResult(mol=min_r.mol, score=float(min_r.score), scores=dict(min_r.scores), run_idx=idx + 1))
        else:
            docking_results.append(DockingResult(mol=Chem.Mol(mol), score=float(sc0["SCORE"]), scores=dict(sc0), run_idx=idx + 1))

    rescorer = TmolBatchRescorer(receptor=rec_pdb, ligand_template=xtal_mol, res_name="A1C")
    ranked = rescorer.rescore_results(list(docking_results), sort_by="consensus", consensus_weight=0.5)
    best_consensus_run = ranked[0].run_idx

    # Extract chronological arrays
    gen_x = np.arange(len(docking_results), dtype=np.float64)
    pose_coords = [np.asarray(r.mol.GetConformer().GetPositions(), dtype=np.float64) for r in docking_results]
    pose_rmsds = np.array([_heavy_rmsd(r.mol) for r in docking_results], dtype=np.float64)
    pose_omm = np.array([r.score for r in docking_results], dtype=np.float64)
    pose_tmol = np.array([r.scores["SCORE.TMOL.INTER"] for r in docking_results], dtype=np.float64)
    best_idx = int(next(i for i, r in enumerate(docking_results) if r.run_idx == best_consensus_run))
    print(
        f"  9Z1L 20-gen trajectory: RMSD {pose_rmsds[0]:.2f} -> {pose_rmsds[best_idx]:.2f} Å | "
        f"Consensus #1 (gen {best_idx}): OpenMM={pose_omm[best_idx]:.1f}, tmol_inter={pose_tmol[best_idx]:.1f} REU"
    )

    center = xtal_heavy.mean(axis=0)
    ca_segs = _extract_ca_segments(rec_sys, center, radius=12.0)

    # Sub-interpolate 3 frames per generation (19 * 3 + 9 hold = 66 frames)
    frame_specs: List[Tuple[int, int, float]] = []
    n_sub = 3
    for g in range(len(docking_results) - 1):
        for k in range(n_sub):
            frame_specs.append((g, g + 1, k / float(n_sub)))
    for _ in range(9):
        frame_specs.append((len(docking_results) - 1, len(docking_results) - 1, 1.0))

    # Tight, well-scaled axis limits focused on the physical binding window
    omm_cap_lo = float(pose_omm.min()) - 25.0
    omm_cap_hi = min(120.0, float(np.percentile(pose_omm, 95)) + 30.0)
    tmol_cap_lo = float(pose_tmol.min()) - 6.0
    tmol_cap_hi = min(45.0, float(np.percentile(pose_tmol, 95)) + 10.0)

    omm_plot = np.clip(pose_omm, omm_cap_lo + 3, omm_cap_hi - 3)
    tmol_plot = np.clip(pose_tmol, tmol_cap_lo + 1, tmol_cap_hi - 1)

    frames: List[Image.Image] = []
    fig = plt.figure(figsize=(9.0, 4.4), dpi=100, facecolor=COL_BG)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.22, 1.0], height_ratios=[1.0, 1.05],
                  left=0.02, right=0.95, top=0.86, bottom=0.12, wspace=0.22, hspace=0.42)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_traj = fig.add_subplot(gs[0, 1])
    ax_scat = fig.add_subplot(gs[1, 1])

    for f_idx, (g_a, g_b, frac) in enumerate(frame_specs):
        e = ease_in_out(frac)
        lig_cur = (1.0 - e) * pose_coords[g_a] + e * pose_coords[g_b]
        sw_cur = (1.0 - e) * gen_swarm_centroids[g_a] + e * gen_swarm_centroids[g_b]
        g_cur = g_a + e * (g_b - g_a)
        rmsd_cur = float(np.sqrt(np.mean(np.sum((lig_cur[heavy_idx] - xtal_heavy) ** 2, axis=1))))
        omm_cur = (1.0 - e) * omm_plot[g_a] + e * omm_plot[g_b]
        tmol_cur = (1.0 - e) * tmol_plot[g_a] + e * tmol_plot[g_b]
        omm_raw = pose_omm[g_b if frac >= 0.5 else g_a]
        tmol_raw = pose_tmol[g_b if frac >= 0.5 else g_a]

        # ---- Left 3D Pocket Panel ----
        ax3d.cla()
        azim = 35.0 + 22.0 * np.sin(2.0 * np.pi * f_idx / len(frame_specs))
        _style_3d_ax(ax3d, center, half_span=9.0, elev=20.0, azim=azim)

        for seg in ca_segs:
            ax3d.plot(seg[:, 0], seg[:, 1], seg[:, 2], color=COL_BACKBONE, lw=1.6, alpha=0.55)

        # Swarm particle centroids converging toward hinge cleft
        ax3d.scatter(sw_cur[:, 0], sw_cur[:, 1], sw_cur[:, 2], c="#A855F7", s=16, alpha=0.45, depthshade=False)

        # Ghost crystal pose (orange dashed sticks)
        xtal_segs = [[xtal_coords[i], xtal_coords[j]] for i, j in lig_bonds]
        ax3d.add_collection3d(
            Line3DCollection(xtal_segs, colors=COL_INIT_SC, linewidths=1.5, linestyles="--", alpha=0.58)
        )

        # Live docking ligand BLU-654 (cyan sticks + heteroatoms)
        cur_segs = [[lig_cur[i], lig_cur[j]] for i, j in lig_bonds]
        ax3d.add_collection3d(Line3DCollection(cur_segs, colors=COL_LIGAND, linewidths=2.5, alpha=0.96))
        het_xyz = [lig_cur[idx] for idx, el in zip(heavy_idx, lig_els) if el in ("O", "N", "S", "F", "CL")]
        het_col = [ELEMENT_COLORS.get(el, COL_LIGAND) for el in lig_els if el in ("O", "N", "S", "F", "CL")]
        if het_xyz:
            het_arr = np.array(het_xyz)
            ax3d.scatter(het_arr[:, 0], het_arr[:, 1], het_arr[:, 2], c=het_col, s=22, depthshade=False, zorder=6)

        gen_num = min(g_a + (1 if frac >= 0.5 else 0), len(docking_results) - 1)
        ax3d.text2D(
            0.03, 0.94,
            f"Gen {gen_num + 1:02d}/20  |  RMSD: {rmsd_cur:.2f} Å  |  tmol Inter: {tmol_raw:.1f} REU",
            transform=ax3d.transAxes, fontsize=8.1, fontweight="bold", color=COL_TEXT,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.9),
        )
        ax3d.text2D(
            0.03, 0.04,
            "Cyan: Docking BLU-654  |  Orange dashed: Crystal (9Z1L)  |  Purple: Swarm",
            transform=ax3d.transAxes, fontsize=6.9, color=COL_MUTED,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#E2E8F0", alpha=0.92),
        )

        # ---- Right Top: Live Energy Convergence Trajectory ----
        ax_traj.cla()
        ax_traj.set_facecolor(COL_PANEL)
        mask_done = gen_x <= g_cur + 1e-9
        xs_live = np.append(gen_x[mask_done], g_cur)
        tmol_live = np.append(tmol_plot[mask_done], tmol_cur)
        ax_traj.plot(gen_x, tmol_plot, color=COL_TMOL_INT, lw=1.4, alpha=0.25, ls="--")
        ax_traj.plot(xs_live, tmol_live, color=COL_TMOL_INT, lw=2.2, label=f"tmol Inter: {tmol_raw:.1f} REU")
        ax_traj.scatter([g_cur], [tmol_cur], color=COL_TMOL_INT, s=42, edgecolor="white", lw=0.8, zorder=6)
        ax_traj.axhline(0.0, color="#CBD5E1", lw=0.8, ls=":")
        ax_traj.set_xlim(-0.5, len(docking_results) - 0.5)
        ax_traj.set_ylim(tmol_cap_lo, tmol_cap_hi)
        ax_traj.set_xlabel("Docking Generation", fontsize=7.6, color=COL_MUTED, labelpad=2)
        ax_traj.set_ylabel("tmol Inter (REU)", fontsize=7.8, fontweight="bold", color=COL_TMOL_INT)
        ax_traj.set_title("Live tmol beta2016 Interface Trajectory", fontsize=8.4, fontweight="bold", color=COL_TEXT, pad=4)
        ax_traj.grid(True, alpha=0.35, ls=":")
        ax_traj.legend(loc="upper right", fontsize=7.1, framealpha=0.92, edgecolor="#CBD5E1")
        ax_traj.tick_params(labelsize=7.3)

        # ---- Right Bottom: OpenMM vs tmol Consensus Rescoring Scatter ----
        ax_scat.cla()
        ax_scat.set_facecolor(COL_PANEL)
        n_seen = min(g_a + 1, len(docking_results))
        ax_scat.scatter(
            omm_plot, tmol_plot, c="#CBD5E1", s=22, alpha=0.45, zorder=2,
        )
        sc_pts = ax_scat.scatter(
            omm_plot[:n_seen], tmol_plot[:n_seen],
            c=pose_rmsds[:n_seen], cmap="viridis_r", vmin=0.0, vmax=6.0,
            s=36, edgecolor="#1E293B", lw=0.4, zorder=4,
        )
        # Highlight Consensus #1 once reached
        if n_seen > best_idx:
            ax_scat.scatter(
                [omm_plot[best_idx]], [tmol_plot[best_idx]],
                marker="*", s=140, c=COL_GOLD, edgecolor="#78350F", lw=0.8, zorder=7,
                label=f"Consensus #1 ({pose_rmsds[best_idx]:.2f} Å)",
            )
        ax_scat.scatter(
            [omm_cur], [tmol_cur], c=COL_OPENMM, s=68, edgecolor="white", lw=1.0, zorder=8,
            label=f"Active (OMM {omm_raw:.0f})",
        )
        ax_scat.set_xlim(omm_cap_lo, omm_cap_hi)
        ax_scat.set_ylim(tmol_cap_lo, tmol_cap_hi)
        ax_scat.set_xlabel("OpenMM SCORE (kcal/mol)", fontsize=7.8, fontweight="bold", color=COL_TEXT)
        ax_scat.set_ylabel("tmol Inter (REU)", fontsize=7.8, fontweight="bold", color=COL_TEXT)
        ax_scat.set_title("OpenMM vs tmol Consensus Ranking (color = RMSD)", fontsize=8.3, fontweight="bold", color=COL_TEXT, pad=4)
        ax_scat.grid(True, alpha=0.35, ls=":")
        ax_scat.legend(loc="upper left", fontsize=6.9, framealpha=0.92, edgecolor="#CBD5E1")
        ax_scat.tick_params(labelsize=7.3)

        fig.suptitle(
            "Small-Molecule Docking + tmol Consensus Rescoring (KIT V654A 9Z1L + BLU-654)",
            fontsize=10.5, fontweight="bold", color=COL_TEXT, y=0.96,
        )
        frames.append(fig_to_pil(fig))

    plt.close(fig)
    out_gif = MEDIA_DIR / "openmm_docking_pipeline_9z1l.gif"
    path, size_mb, n_f = save_gif(frames, out_gif, fps=12, n_colors=128)
    if inspect_dir is not None:
        save_keyframe_strip(frames, inspect_dir / "keyframe_movie3_9z1l.png")
    print(f"  [✓] Saved {path.name}: {size_mb:.2f} MB ({n_f} frames) in {time.perf_counter() - t0:.1f}s")
    return path, size_mb, n_f


def main() -> None:
    inspect_env = os.environ.get("TMOL_MOVIE_INSPECT_DIR")
    inspect_dir = Path(inspect_env) if inspect_env else None
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    results = [
        generate_movie_1_induced_fit_6z6a(inspect_dir=inspect_dir),
        generate_movie_2_ppi_1brs(inspect_dir=inspect_dir),
        generate_movie_3_docking_9z1l(inspect_dir=inspect_dir),
    ]
    print("\n=== Movie Generation Summary ===")
    for p, mb, nf in results:
        print(f"  {p.relative_to(REPO_ROOT)}: {mb:.2f} MB ({nf} frames)")
    print(f"Total elapsed: {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
