"""
End-to-end visual demonstration & benchmark suite for the ``tmol`` integration
in ``openmm-dock``.

Generates:
  - ``tmol_demo_metrics.json``: full structured benchmark metrics
  - ``6z6a_initial_receptor.pdb`` / ``6z6a_repacked_receptor.pdb`` /
    ``6z6a_refined_ligand.sdf`` / ``visualize_tmol_repack_pymol.pml``
  - ``tmol_induced_fit_dashboard.png`` (2x2 publication figure)
  - ``tmol_batch_and_rescoring.png`` (1x2 publication figure)

Run from repository root:
    .venv/bin/python test_examples/tmol_integration_demo/run_tmol_demo.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import numpy as np
from rdkit import Chem
from scipy.spatial.transform import Rotation as ScipyRotation

from openmm_dock.cavity import CavityDefinition
from openmm_dock.core import PDBParser, SDFParser
from openmm_dock.engine import DockingEngine, DockingResult
from openmm_dock.tmol_bridge import TmolPoseBridge, build_complex_bridge, require_tmol
from openmm_dock.tmol_refine import (
    TmolInducedFitProtocol,
    TmolRefiner,
    TmolSideChainRepacker,
)
from openmm_dock.tmol_scoring import (
    TmolBatchRescorer,
    TmolProteinProteinScorer,
    TmolScore,
)

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent.parent
EX_DIR = REPO_ROOT / "test_examples"

REC_6Z6A = EX_DIR / "macrocycle_6z6a" / "receptor.pdb"
LIG_6Z6A = EX_DIR / "macrocycle_6z6a" / "q9e_crystal_pose.sdf"

REC_1BRS = EX_DIR / "protein_protein_1brs" / "barnase_receptor.pdb"
LIG_1BRS = EX_DIR / "protein_protein_1brs" / "barstar_ligand.pdb"

PRM_SCORE = EX_DIR / "score" / "cavity.prm"
REC_SCORE = EX_DIR / "score" / "receptor.mol2"
LIG_SCORE = EX_DIR / "score" / "xtal-lig.sd"

_BACKBONE_HEAVY = frozenset({"N", "CA", "C", "O", "OXT"})


def _breakdown_from_pose_stack(scorer: TmolScore, ps: Any) -> Dict[str, float]:
    """Evaluate total, interface, and weighted per-term energies directly on a PoseStack."""
    _, torch = require_tmol()
    out: Dict[str, float] = {}
    with torch.no_grad():
        terms = scorer._whole_pose_mod(ps.coords, sum_terms=False, apply_weights=True)[:, 0]
        out["SCORE.TMOL.TOTAL"] = float(terms.sum().item())
        for name, val in zip(scorer._score_type_names, terms.detach().cpu().tolist()):
            if abs(val) > 1e-8:
                out[f"SCORE.TMOL.{name.upper()}"] = float(val)
        if scorer._bp_inter_mod is not None:
            bp_mat = scorer._bp_inter_mod(ps.coords)
            rec_m = scorer.bridge.receptor_block_mask
            lig_m = scorer.bridge.ligand_block_mask
            inter = float(
                (bp_mat[0][rec_m][:, lig_m].sum() + bp_mat[0][lig_m][:, rec_m].sum()).item()
            )
            out["SCORE.TMOL.INTER"] = inter
    return out


def _write_pdb_from_template(template_pdb: Path, coords: np.ndarray, out_pdb: Path) -> None:
    """Write updated receptor coordinates preserving original PDB atom/residue/chain records."""
    lines_out: List[str] = []
    atom_idx = 0
    for line in template_pdb.read_text().splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            x, y, z = coords[atom_idx]
            atom_idx += 1
            lines_out.append(f"{line[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{line[54:]}")
        elif line.startswith(("TER", "MODEL", "ENDMDL")):
            lines_out.append(line)
    if atom_idx != len(coords):
        raise ValueError(
            f"PDB atom count mismatch while writing {out_pdb.name}: "
            f"wrote {atom_idx} lines vs {len(coords)} coords."
        )
    lines_out.append("END")
    out_pdb.write_text("\n".join(lines_out) + "\n")


def _write_pymol_script(
    out_pml: Path,
    repacked_residues: List[Dict[str, Any]],
) -> None:
    """Write a clean PyMOL visualization script using relative filenames."""
    sel_parts = [f"(chain {r['chain']} and resi {r['res_id']})" for r in repacked_residues]
    pocket_sel = " or ".join(sel_parts) if sel_parts else "none"
    moved_parts = [
        f"(chain {r['chain']} and resi {r['res_id']})"
        for r in repacked_residues
        if r["max_heavy_disp_A"] >= 0.1
    ]
    moved_sel = " or ".join(moved_parts) if moved_parts else pocket_sel

    pml = f"""# PyMOL visualization of tmol pocket sidechain repacking on 6Z6A + macrocycle Q9E
# Open from test_examples/tmol_integration_demo/ via: pymol visualize_tmol_repack_pymol.pml

reinitialize
bg_color white
set ray_opaque_background, on
set antialias, 2
set cartoon_fancy_helices, 1
set stick_radius, 0.16

load 6z6a_initial_receptor.pdb, rec_initial
load 6z6a_repacked_receptor.pdb, rec_repacked
load 6z6a_refined_ligand.sdf, q9e_ligand

remove solvent
hide everything

# Receptor cartoon (light gray for reference, pale green tint for repacked)
show cartoon, rec_initial
color gray80, rec_initial
set cartoon_transparency, 0.35, rec_initial

# Highlight repacked pocket residues: orange (initial) vs forest green (repacked)
select pocket_initial, rec_initial and ({pocket_sel})
select pocket_repacked, rec_repacked and ({pocket_sel})
select pocket_moved_initial, rec_initial and ({moved_sel})
select pocket_moved_repacked, rec_repacked and ({moved_sel})

show sticks, pocket_initial and not (name N+C+O)
color tv_orange, pocket_initial and elem C
util.cnc pocket_initial

show sticks, pocket_repacked and not (name N+C+O)
color forest, pocket_repacked and elem C
util.cnc pocket_repacked

# Style macrocycle Q9E ligand in cyan sticks
show sticks, q9e_ligand
color cyan, q9e_ligand and elem C
util.cnc q9e_ligand

# Polar contacts between refined ligand and repacked pocket
distance pocket_hbonds, q9e_ligand, pocket_repacked, mode=2, cutoff=3.5
color tv_yellow, pocket_hbonds
set dash_width, 2.5
set dash_gap, 0.25
hide labels, pocket_hbonds

# Label top displaced pocket residues
label pocket_moved_repacked and name CA, "%s%s" % (resn, resi)
set label_size, 14
set label_color, black

orient q9e_ligand
zoom q9e_ligand, 6.5
"""
    out_pml.write_text(pml)


def run_6z6a_demo() -> Dict[str, Any]:
    """Benchmark 1: 6Z6A + Q9E macrocycle repacking, minimization, and induced-fit."""
    print("\n" + "=" * 72)
    print("1. 6Z6A + Q9E Macrocycle Induced-Fit & Pocket Repacking")
    print("=" * 72)

    lig_mol = SDFParser.load_molecules(LIG_6Z6A)[0]
    lig_coords = np.asarray(lig_mol.GetConformer().GetPositions(), dtype=np.float64)
    rec_sys = PDBParser.parse(REC_6Z6A)
    rec_coords_init = rec_sys.coordinates.copy()

    t0 = time.perf_counter()
    bridge = build_complex_bridge(REC_6Z6A, lig_mol)
    t_bridge = time.perf_counter() - t0
    print(f"  Built 6Z6A+Q9E bridge in {t_bridge:.2f}s ({bridge.n_receptor_atoms} rec, {bridge.n_ligand_atoms} lig atoms)")

    complex_scorer = TmolScore(bridge, mode="complex", subtract_reference=False)
    bd_initial = _breakdown_from_pose_stack(complex_scorer, bridge.pose_stack)
    print(f"  Initial tmol: total={bd_initial['SCORE.TMOL.TOTAL']:.2f} REU, inter={bd_initial['SCORE.TMOL.INTER']:.2f} REU")

    # Pocket-only Dunbrack repacking
    repacker = TmolSideChainRepacker(bridge)
    t0 = time.perf_counter()
    r_pack = repacker.repack(
        lig_coords=lig_coords,
        rec_coords=rec_coords_init,
        pocket_radius=5.0,
        seed=42,
    )
    t_repack = time.perf_counter() - t0
    bd_repack = _breakdown_from_pose_stack(complex_scorer, r_pack.pose_stack)
    print(
        f"  Repack ({len(r_pack.repacked_residues)} pocket res, {t_repack:.2f}s): "
        f"{r_pack.score_before:.2f} -> {r_pack.score_after:.2f} REU | "
        f"inter={bd_repack['SCORE.TMOL.INTER']:.2f} | "
        f"max_sc={r_pack.max_sc_displacement_A:.3f} A | max_frozen={r_pack.max_frozen_displacement_A:.6f} A"
    )

    # Per-residue heavy-atom RMSD & max displacement for every repacked pocket residue
    res_atoms_map: Dict[Tuple[str, int], Tuple[str, List[int], List[int]]] = {}
    for idx, atom in enumerate(rec_sys.atoms):
        key = ((atom.chain or "A").strip() or "A", int(atom.residue_idx))
        if key not in res_atoms_map:
            res_atoms_map[key] = (atom.residue_name.strip(), [], [])
        res_atoms_map[key][1].append(idx)
        if atom.name.strip() not in _BACKBONE_HEAVY:
            res_atoms_map[key][2].append(idx)

    per_residue_stats: List[Dict[str, Any]] = []
    for ch, rid in r_pack.repacked_residues:
        rname, all_idx, sc_idx = res_atoms_map.get((ch, rid), ("UNK", [], []))
        if all_idx:
            d_all = np.linalg.norm(r_pack.rec_coords[all_idx] - rec_coords_init[all_idx], axis=1)
            heavy_rmsd = float(np.sqrt(np.mean(d_all ** 2)))
            max_heavy = float(np.max(d_all))
        else:
            heavy_rmsd = 0.0
            max_heavy = 0.0
        if sc_idx:
            d_sc = np.linalg.norm(r_pack.rec_coords[sc_idx] - rec_coords_init[sc_idx], axis=1)
            sc_rmsd = float(np.sqrt(np.mean(d_sc ** 2)))
            max_sc = float(np.max(d_sc))
        else:
            sc_rmsd = 0.0
            max_sc = 0.0
        per_residue_stats.append(
            {
                "label": f"{ch}:{rname}{rid}",
                "chain": ch,
                "res_name": rname,
                "res_id": int(rid),
                "heavy_rmsd_A": round(heavy_rmsd, 5),
                "max_heavy_disp_A": round(max_heavy, 5),
                "sc_heavy_rmsd_A": round(sc_rmsd, 5),
                "max_sc_heavy_disp_A": round(max_sc, 5),
            }
        )

    # Kinematic torsion minimization & Cartesian minimization starting from repacked PoseStack
    refiner = TmolRefiner(bridge)
    t0 = time.perf_counter()
    r_kin = refiner.minimize_torsions(
        lig_coords=lig_coords,
        rec_coords=r_pack.rec_coords,
        pocket_residues=r_pack.repacked_residues,
        max_iter=50,
        pose_stack=r_pack.pose_stack,
    )
    t_kin = time.perf_counter() - t0
    bd_kin = _breakdown_from_pose_stack(complex_scorer, r_kin.pose_stack)
    print(
        f"  Kin-Min (50 iters, {t_kin:.2f}s): {r_kin.score_before:.2f} -> {r_kin.score_after:.2f} REU | "
        f"inter={bd_kin['SCORE.TMOL.INTER']:.2f} | max_frozen={r_kin.max_frozen_displacement_A:.6f} A"
    )

    t0 = time.perf_counter()
    r_cart = refiner.minimize_cartesian(
        lig_coords=lig_coords,
        rec_coords=r_pack.rec_coords,
        pocket_residues=r_pack.repacked_residues,
        move_ligand=True,
        move_pocket_sidechains=True,
        max_iter=50,
        pose_stack=r_pack.pose_stack,
    )
    t_cart = time.perf_counter() - t0
    bd_cart = _breakdown_from_pose_stack(complex_scorer, r_cart.pose_stack)
    print(
        f"  Cart-Min (50 iters, {t_cart:.2f}s): {r_cart.score_before:.2f} -> {r_cart.score_after:.2f} REU | "
        f"inter={bd_cart['SCORE.TMOL.INTER']:.2f} | max_frozen={r_cart.max_frozen_displacement_A:.6f} A"
    )

    # 3-Cycle TmolInducedFitProtocol
    pocket_center = lig_coords.mean(axis=0)
    cav = CavityDefinition(
        center=pocket_center,
        radius=12.0,
        min_coords=pocket_center - 12.0,
        max_coords=pocket_center + 12.0,
        name="6Z6A_Q9E_pocket",
    )
    engine = DockingEngine(receptor_path=REC_6Z6A, cavity=cav)
    init_omm_scores = engine.score(lig_mol)
    protocol = TmolInducedFitProtocol(engine=engine, bridge=bridge, pocket_radius=5.0)
    t0 = time.perf_counter()
    ifd_res = protocol.run(
        lig_mol,
        n_cycles=3,
        refine_mode="repack",
        max_min_steps=300,
        seed=42,
    )
    t_ifd = time.perf_counter() - t0
    print(f"  Induced-Fit Protocol (3 cycles, {t_ifd:.2f}s):")
    print(f"    Initial OpenMM score: {init_omm_scores['SCORE']:.2f} kcal/mol")
    for h in ifd_res.cycle_history:
        print(
            f"    Cycle {int(h['cycle'])}: OpenMM={h['openmm_score']:.2f} kcal/mol | "
            f"tmol_total={h['tmol_total']:.2f} REU | tmol_inter={h['tmol_inter']:.2f} REU"
        )

    # Write structural outputs & PyMOL script
    _write_pdb_from_template(REC_6Z6A, rec_coords_init, DEMO_DIR / "6z6a_initial_receptor.pdb")
    _write_pdb_from_template(REC_6Z6A, r_pack.rec_coords, DEMO_DIR / "6z6a_repacked_receptor.pdb")

    refined_mol = Chem.Mol(ifd_res.docking_result.mol)
    for k, v in bd_repack.items():
        if k.startswith("SCORE.TMOL.") and not refined_mol.HasProp(k):
            refined_mol.SetProp(k, f"{v:.4f}")
    refined_mol.SetProp("SCORE.TMOL.REPACK_BEFORE", f"{r_pack.score_before:.4f}")
    refined_mol.SetProp("SCORE.TMOL.REPACK_AFTER", f"{r_pack.score_after:.4f}")
    refined_mol.SetProp("SCORE.TMOL.CART_MIN_TOTAL", f"{r_cart.score_after:.4f}")
    refined_mol.SetProp("SCORE.TMOL.CART_MIN_INTER", f"{bd_cart['SCORE.TMOL.INTER']:.4f}")
    writer = Chem.SDWriter(str(DEMO_DIR / "6z6a_refined_ligand.sdf"))
    writer.write(refined_mol)
    writer.close()

    _write_pymol_script(DEMO_DIR / "visualize_tmol_repack_pymol.pml", per_residue_stats)

    return {
        "bridge_build_s": round(t_bridge, 3),
        "n_receptor_atoms": bridge.n_receptor_atoms,
        "n_ligand_atoms": bridge.n_ligand_atoms,
        "initial_openmm_score": round(float(init_omm_scores["SCORE"]), 4),
        "stages": {
            "initial": {
                "total_reu": round(bd_initial["SCORE.TMOL.TOTAL"], 4),
                "inter_reu": round(bd_initial["SCORE.TMOL.INTER"], 4),
                "breakdown": {k: round(v, 4) for k, v in bd_initial.items()},
            },
            "repack": {
                "time_s": round(t_repack, 3),
                "total_reu": round(r_pack.score_after, 4),
                "inter_reu": round(bd_repack["SCORE.TMOL.INTER"], 4),
                "max_sc_displacement_A": round(r_pack.max_sc_displacement_A, 5),
                "max_frozen_displacement_A": round(r_pack.max_frozen_displacement_A, 7),
                "breakdown": {k: round(v, 4) for k, v in bd_repack.items()},
            },
            "kin_min": {
                "time_s": round(t_kin, 3),
                "total_reu": round(r_kin.score_after, 4),
                "inter_reu": round(bd_kin["SCORE.TMOL.INTER"], 4),
                "max_sc_displacement_A": round(r_kin.max_sc_displacement_A, 5),
                "max_frozen_displacement_A": round(r_kin.max_frozen_displacement_A, 7),
                "breakdown": {k: round(v, 4) for k, v in bd_kin.items()},
            },
            "cart_min": {
                "time_s": round(t_cart, 3),
                "total_reu": round(r_cart.score_after, 4),
                "inter_reu": round(bd_cart["SCORE.TMOL.INTER"], 4),
                "max_sc_displacement_A": round(r_cart.max_sc_displacement_A, 5),
                "max_frozen_displacement_A": round(r_cart.max_frozen_displacement_A, 7),
                "breakdown": {k: round(v, 4) for k, v in bd_cart.items()},
            },
        },
        "repacked_residues": per_residue_stats,
        "induced_fit_3cycle": {
            "time_s": round(t_ifd, 3),
            "history": [
                {k: round(float(v), 4) for k, v in entry.items()}
                for entry in ifd_res.cycle_history
            ],
        },
    }


def run_1brs_demo() -> Dict[str, Any]:
    """Benchmark 2: 1BRS protein-protein interface funnel & PoseStack batch throughput."""
    print("\n" + "=" * 72)
    print("2. 1BRS (Barnase-Barstar) Interface Funnel & PoseStack Batch Scaling")
    print("=" * 72)

    scorer = TmolProteinProteinScorer(REC_1BRS, LIG_1BRS, mode="interface")
    native_t = scorer.native_centroid.copy()
    rec_center = PDBParser.parse(REC_1BRS).coordinates.mean(axis=0)
    outward_axis = native_t - rec_center
    outward_axis = outward_axis / np.linalg.norm(outward_axis)

    rng = np.random.default_rng(42)
    n_poses = 60
    translations = np.zeros((n_poses, 3), dtype=np.float64)
    quats = np.zeros((n_poses, 4), dtype=np.float64)
    displacements = np.zeros(n_poses, dtype=np.float64)
    rot_angles_deg = np.zeros(n_poses, dtype=np.float64)

    # Pose 0: exact native complex
    translations[0] = native_t
    quats[0] = np.array([0.0, 0.0, 0.0, 1.0])

    # Stratified displacements spanning 0.3 to 12.0 A, sampling primarily across an
    # outward cone around the barnase->barstar binding-interface normal (with ~10
    # tangential/inward poses that test steric clash detection) to map the full funnel.
    radii = np.concatenate(
        [
            np.linspace(0.30, 2.5, 18),
            np.linspace(2.7, 6.0, 21),
            np.linspace(6.3, 12.0, 20),
        ]
    )
    for i, r in enumerate(radii, start=1):
        # Every 6th pose samples a broader tangential/inward direction (steric clash test);
        # the rest separate within a ~55-deg cone around the outward normal.
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        if i % 6 == 0:
            if np.dot(v, outward_axis) < -0.2:
                v = -v
        else:
            # Blend outward normal with random transverse component
            perp = v - np.dot(v, outward_axis) * outward_axis
            perp_norm = np.linalg.norm(perp)
            if perp_norm > 1e-8:
                perp /= perp_norm
            cone_tan = float(rng.uniform(0.0, 0.75))
            v = outward_axis + cone_tan * perp
            v /= np.linalg.norm(v)
        translations[i] = native_t + r * v
        displacements[i] = float(r)

        angle_deg = float(rng.uniform(0.0, min(18.0, 1.8 * r + 2.0)))
        rot_axis = rng.normal(size=3)
        rot_axis /= np.linalg.norm(rot_axis)
        quats[i] = ScipyRotation.from_rotvec(np.radians(angle_deg) * rot_axis).as_quat()
        rot_angles_deg[i] = angle_deg

    energies = scorer.score_batch(translations, quats)
    print(
        f"  1BRS funnel ({n_poses} poses): native={energies[0]:.2f} REU | "
        f"min={energies.min():.2f} REU | far(>=10 A) median={np.median(energies[displacements >= 10.0]):.2f} REU"
    )

    funnel_points = [
        {
            "pose_idx": int(i),
            "is_native": bool(i == 0),
            "displacement_A": round(float(displacements[i]), 4),
            "rotation_deg": round(float(rot_angles_deg[i]), 3),
            "interface_reu": round(float(energies[i]), 4),
        }
        for i in range(n_poses)
    ]

    # Batch scaling timings (warmed up) for B = [1, 4, 8, 16, 32, 64]
    batch_sizes = [1, 4, 8, 16, 32, 64]
    batch_benchmarks: List[Dict[str, Any]] = []
    for b in batch_sizes:
        idx = np.arange(b) % n_poses
        t_b = translations[idx]
        q_b = quats[idx]
        # Warmup (builds cached PoseStack + renders module + compiles kernels)
        _ = scorer.score_batch(t_b, q_b)
        _ = scorer.score_batch(t_b, q_b)

        n_reps = 12 if b <= 16 else 8
        times_ms: List[float] = []
        for _ in range(n_reps):
            t0 = time.perf_counter()
            _ = scorer.score_batch(t_b, q_b)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        med_total_ms = float(np.median(times_ms))
        ms_per_pose = med_total_ms / b
        poses_per_sec = 1000.0 / ms_per_pose
        batch_benchmarks.append(
            {
                "batch_size": int(b),
                "total_ms": round(med_total_ms, 3),
                "ms_per_pose": round(ms_per_pose, 4),
                "poses_per_sec": round(poses_per_sec, 1),
            }
        )
        print(
            f"  Batch B={b:2d}: total={med_total_ms:6.2f} ms | "
            f"{ms_per_pose:5.2f} ms/pose | {poses_per_sec:7.1f} poses/s"
        )

    b1_ms = batch_benchmarks[0]["ms_per_pose"]
    for entry in batch_benchmarks:
        entry["speedup_vs_b1"] = round(b1_ms / entry["ms_per_pose"], 2)

    return {
        "native_interface_reu": round(float(energies[0]), 4),
        "funnel_points": funnel_points,
        "batch_scaling": batch_benchmarks,
    }


def _perturb_ligand_mol(
    template_mol: Chem.Mol,
    shift_vec: np.ndarray,
    rot_vec_rad: np.ndarray,
) -> Chem.Mol:
    """Return a rigidly translated & rotated copy of ``template_mol``."""
    mol_copy = Chem.Mol(template_mol)
    conf = mol_copy.GetConformer()
    coords = np.asarray(conf.GetPositions(), dtype=np.float64)
    center = coords.mean(axis=0)
    rot_mat = ScipyRotation.from_rotvec(rot_vec_rad).as_matrix()
    new_coords = (coords - center) @ rot_mat.T + center + shift_vec
    for i in range(mol_copy.GetNumAtoms()):
        p = new_coords[i]
        conf.SetAtomPosition(i, (float(p[0]), float(p[1]), float(p[2])))
    return mol_copy


def _heavy_atom_rmsd(mol_a: Chem.Mol, mol_b: Chem.Mol) -> float:
    heavy_idx = [a.GetIdx() for a in mol_a.GetAtoms() if a.GetAtomicNum() > 1]
    ca = np.asarray(mol_a.GetConformer().GetPositions(), dtype=np.float64)[heavy_idx]
    cb = np.asarray(mol_b.GetConformer().GetPositions(), dtype=np.float64)[heavy_idx]
    return float(np.sqrt(np.mean(np.sum((ca - cb) ** 2, axis=1))))


def run_score_mol2_demo() -> Dict[str, Any]:
    """Benchmark 3: Mol2 + SD OpenMM vs tmol consensus batch rescoring."""
    print("\n" + "=" * 72)
    print("3. score/ (1G9V receptor.mol2 + xtal-lig.sd) Consensus Batch Rescoring")
    print("=" * 72)

    cavity = CavityDefinition.from_prm_file(PRM_SCORE)
    engine = DockingEngine(receptor_path=REC_SCORE, cavity=cavity)
    xtal_mol = SDFParser.load_molecules(LIG_SCORE)[0]

    rng = np.random.default_rng(123)
    poses: List[Tuple[int, bool, Chem.Mol, float]] = [(0, True, Chem.Mol(xtal_mol), 0.0)]

    # 15 deterministic perturbed poses spanning ~0.5 to 8.0 A heavy-atom RMSD
    shift_mags = np.linspace(0.5, 7.2, 15)
    for idx, mag in enumerate(shift_mags, start=1):
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        shift_vec = direction * float(mag)
        rot_axis = rng.normal(size=3)
        rot_axis /= np.linalg.norm(rot_axis)
        angle_deg = float(rng.uniform(5.0, min(50.0, 8.0 * mag + 8.0)))
        pert_mol = _perturb_ligand_mol(
            xtal_mol, shift_vec=shift_vec, rot_vec_rad=np.radians(angle_deg) * rot_axis
        )
        rmsd = _heavy_atom_rmsd(xtal_mol, pert_mol)
        poses.append((idx, False, pert_mol, rmsd))

    docking_results: List[DockingResult] = []
    rmsd_by_run: Dict[int, float] = {}
    native_by_run: Dict[int, bool] = {}
    for pose_id, is_nat, mol, rmsd in poses:
        omm_scores = engine.score(mol)
        docking_results.append(
            DockingResult(mol=mol, score=omm_scores["SCORE"], scores=omm_scores, run_idx=pose_id)
        )
        rmsd_by_run[pose_id] = rmsd
        native_by_run[pose_id] = is_nat

    rescorer = TmolBatchRescorer(receptor=REC_SCORE, ligand_template=xtal_mol)
    ranked = rescorer.rescore_results(docking_results, sort_by="consensus")

    pose_records: List[Dict[str, Any]] = []
    for consensus_pos, res in enumerate(ranked, start=1):
        pid = int(res.run_idx)
        rec = {
            "pose_id": pid,
            "is_native": bool(native_by_run[pid]),
            "consensus_position": int(consensus_pos),
            "rmsd_A": round(float(rmsd_by_run[pid]), 4),
            "openmm_score": round(float(res.score), 4),
            "tmol_inter": round(float(res.scores["SCORE.TMOL.INTER"]), 4),
            "tmol_total": round(float(res.scores["SCORE.TMOL.TOTAL"]), 4),
            "consensus_rank_score": round(float(res.scores["SCORE.TMOL.CONSENSUS_RANK"]), 4),
        }
        pose_records.append(rec)

    native_rec = next(r for r in pose_records if r["is_native"])
    print(
        f"  Scored {len(pose_records)} poses (native + 15 decoys): "
        f"native consensus rank = #{native_rec['consensus_position']} | "
        f"OpenMM = {native_rec['openmm_score']:.2f} kcal/mol | "
        f"tmol_inter = {native_rec['tmol_inter']:.2f} REU"
    )
    return {
        "n_poses": len(pose_records),
        "native_consensus_position": native_rec["consensus_position"],
        "poses": pose_records,
    }


def _style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#444444")
    ax.spines["bottom"].set_color("#444444")
    ax.tick_params(colors="#222222", labelsize=9.5)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35, color="#888888")
    ax.set_axisbelow(True)


def plot_induced_fit_dashboard(metrics: Dict[str, Any], out_png: Path) -> None:
    """Figure 1 (2x2): 6Z6A refinement/IFD, beta2016 decomposition, pocket shifts, 1BRS funnel."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    fig = plt.figure(figsize=(16.2, 10.8), dpi=200)
    outer = GridSpec(
        2,
        2,
        figure=fig,
        left=0.06,
        right=0.97,
        top=0.915,
        bottom=0.065,
        wspace=0.40,
        hspace=0.33,
    )

    # ------------------------------------------------------------------
    # Panel (A): Split cleanly into A1 (4-stage tmol refinement) & A2 (3-cycle IFD)
    # ------------------------------------------------------------------
    gs_a = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 0], wspace=0.44)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[0, 1])

    m6 = metrics["macrocycle_6z6a"]
    stage_keys = ["initial", "repack", "kin_min", "cart_min"]
    stage_labels = ["Initial", "Repack", "Kin-Min", "Cart-Min"]
    stage_totals = [m6["stages"][k]["total_reu"] for k in stage_keys]
    bar_colors = ["#8C96A5", "#2B8CBE", "#1B9E77", "#D95F02"]

    x_st = np.arange(len(stage_labels))
    bars = ax_a1.bar(x_st, stage_totals, width=0.62, color=bar_colors, edgecolor="#222222", linewidth=0.7)
    ax_a1.axhline(0.0, color="#333333", linewidth=0.8)
    _style_axis(ax_a1)
    ax_a1.set_xticks(x_st)
    ax_a1.set_xticklabels(stage_labels, fontsize=9.0, rotation=18, ha="right")
    ax_a1.set_ylabel("beta2016 Total (REU)")
    ax_a1.set_title("(A1) 6Z6A+Q9E Refinement", pad=10)
    ymin_a1 = min(stage_totals) - 24.0
    ymax_a1 = max(stage_totals) + 22.0
    ax_a1.set_ylim(ymin_a1, ymax_a1)
    for bar, val in zip(bars, stage_totals):
        offset = 3.5 if val >= 0 else -4.5
        va = "bottom" if val >= 0 else "top"
        ax_a1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + offset,
            f"{val:.1f}",
            ha="center",
            va=va,
            fontsize=8.5,
            fontweight="bold",
            color="#111111",
        )

    # A2: 3-cycle Induced-Fit Trajectory (OpenMM score + tmol total)
    hist = m6["induced_fit_3cycle"]["history"]
    cycles = [0] + [int(h["cycle"]) for h in hist]
    omm_vals = [m6["initial_openmm_score"]] + [h["openmm_score"] for h in hist]
    tmol_vals = [m6["stages"]["initial"]["total_reu"]] + [h["tmol_total"] for h in hist]

    l1 = ax_a2.plot(
        cycles,
        omm_vals,
        marker="o",
        linewidth=2.2,
        markersize=6.5,
        color="#1F77B4",
        label="OpenMM (kcal/mol)",
    )
    _style_axis(ax_a2)
    ax_a2.set_xticks(cycles)
    ax_a2.set_xticklabels(["Init", "C1", "C2", "C3"], fontsize=9.0)
    ax_a2.set_xlabel("Induced-Fit Cycle")
    ax_a2.set_ylabel("OpenMM Score (kcal/mol)", color="#1F77B4")
    ax_a2.tick_params(axis="y", labelcolor="#1F77B4")
    omm_span = max(omm_vals) - min(omm_vals)
    ax_a2.set_ylim(min(omm_vals) - max(8.0, 0.22 * omm_span), max(omm_vals) + max(10.0, 0.35 * omm_span))

    ax_a2_r = ax_a2.twinx()
    l2 = ax_a2_r.plot(
        cycles,
        tmol_vals,
        marker="s",
        linestyle="--",
        linewidth=2.2,
        markersize=6.0,
        color="#D95F02",
        label="tmol Total (REU)",
    )
    ax_a2_r.spines["top"].set_visible(False)
    ax_a2_r.set_ylabel("tmol Total (REU)", color="#D95F02", labelpad=6)
    ax_a2_r.tick_params(axis="y", labelcolor="#D95F02", labelsize=9.2)
    t_span = max(tmol_vals) - min(tmol_vals)
    ax_a2_r.set_ylim(min(tmol_vals) - max(5.0, 0.25 * t_span), max(tmol_vals) + max(8.0, 0.42 * t_span))
    ax_a2.set_title("(A2) 3-Cycle IFD Trajectory", pad=10)
    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax_a2.legend(lines, labels, loc="upper right", fontsize=7.8, frameon=True, framealpha=0.94)

    # ------------------------------------------------------------------
    # Panel (B): beta2016 Per-Term Energy Change vs Initial (Repack / Kin-Min / Cart-Min)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(outer[0, 1])
    bd_i = m6["stages"]["initial"]["breakdown"]
    bd_r = m6["stages"]["repack"]["breakdown"]
    bd_k = m6["stages"]["kin_min"]["breakdown"]
    bd_c = m6["stages"]["cart_min"]["breakdown"]

    candidate_terms = [
        ("SCORE.TMOL.GEN_TORSIONS", "gen_torsions"),
        ("SCORE.TMOL.FA_LJREP", "fa_ljrep"),
        ("SCORE.TMOL.DUNBRACK_ROTDEV", "dunbrack_rotdev"),
        ("SCORE.TMOL.CART_HXLTORSIONS", "cart_hxltorsions"),
        ("SCORE.TMOL.FA_ELEC", "fa_elec"),
        ("SCORE.TMOL.INTER", "R↔L interface"),
        ("SCORE.TMOL.HBOND", "hbond"),
        ("SCORE.TMOL.FA_LK", "fa_lk"),
    ]
    y_pos = np.arange(len(candidate_terms))
    h = 0.26
    d_r = [bd_r.get(k, 0.0) - bd_i.get(k, 0.0) for k, _ in candidate_terms]
    d_k = [bd_k.get(k, 0.0) - bd_i.get(k, 0.0) for k, _ in candidate_terms]
    d_c = [bd_c.get(k, 0.0) - bd_i.get(k, 0.0) for k, _ in candidate_terms]

    ax_b.barh(y_pos - h, d_r, height=h, color="#2B8CBE", edgecolor="#222222", linewidth=0.5, label="Repack − Initial")
    ax_b.barh(y_pos, d_k, height=h, color="#1B9E77", edgecolor="#222222", linewidth=0.5, label="Kin-Min − Initial")
    ax_b.barh(y_pos + h, d_c, height=h, color="#D95F02", edgecolor="#222222", linewidth=0.5, label="Cart-Min − Initial")
    ax_b.axvline(0.0, color="#333333", linewidth=0.9)
    _style_axis(ax_b)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([lbl for _, lbl in candidate_terms], fontsize=9.2)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Weighted Energy Change ΔE vs Initial (REU, negative = improved)")
    ax_b.set_title("(B) 6Z6A+Q9E beta2016 Per-Term ΔE Decomposition", pad=10)
    min_d = min(min(d_r), min(d_k), min(d_c))
    max_d = max(max(d_r), max(d_k), max(d_c))
    ax_b.set_xlim(min_d - 9.0, max(8.0, max_d + 7.0))
    for i_t, val_c in enumerate(d_c):
        if abs(val_c) >= 2.0:
            x_txt = val_c - 1.0 if val_c < 0 else val_c + 1.0
            ha = "right" if val_c < 0 else "left"
            ax_b.text(x_txt, i_t + h, f"{val_c:+.1f}", va="center", ha=ha, fontsize=7.8, fontweight="bold", color="#9A3B00")
    ax_b.legend(loc="lower left", fontsize=8.6, frameon=True, framealpha=0.95)

    # ------------------------------------------------------------------
    # Panel (C): Per-Residue Pocket Sidechain Displacement (6Z6A, 5 A pocket)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(outer[1, 0])
    res_sorted = sorted(m6["repacked_residues"], key=lambda r: r["max_sc_heavy_disp_A"], reverse=True)
    # Show all repacked pocket residues cleanly sorted by max sidechain displacement
    r_labels = [r["label"] for r in res_sorted]
    r_max_sc = [r["max_sc_heavy_disp_A"] for r in res_sorted]
    r_rmsd = [r["heavy_rmsd_A"] for r in res_sorted]
    y_r = np.arange(len(r_labels))

    ax_c.barh(y_r, r_max_sc, height=0.68, color="#2B8CBE", alpha=0.88, edgecolor="#1B4F72", linewidth=0.5, label="Max sidechain heavy Δ (Å)")
    ax_c.scatter(r_rmsd, y_r, color="#D95F02", s=26, zorder=5, label="Residue heavy RMSD (Å)")
    _style_axis(ax_c)
    ax_c.set_yticks(y_r)
    ax_c.set_yticklabels(r_labels, fontsize=8.2)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("Displacement After Dunbrack Repacking (Å)")
    ax_c.set_title("(C) 6Z6A Pocket Sidechain Displacements (5.0 Å Shell)", pad=10)
    max_x_c = max(r_max_sc) if r_max_sc else 1.0
    ax_c.set_xlim(0.0, max_x_c * 1.18)
    for y_i, val in enumerate(r_max_sc):
        if val >= 0.05:
            ax_c.text(val + max_x_c * 0.015, y_i, f"{val:.2f} Å", va="center", ha="left", fontsize=7.8, color="#222222")

    frozen_max = m6["stages"]["repack"]["max_frozen_displacement_A"]
    ax_c.text(
        0.97,
        0.16,
        f"Non-pocket, backbone & ligand:\nmax frozen Δ = {frozen_max:.2e} Å",
        transform=ax_c.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F4F6F9", edgecolor="#4C6B8A", linewidth=0.9),
    )
    ax_c.legend(loc="lower right", bbox_to_anchor=(0.98, 0.34), fontsize=8.3, frameon=True, framealpha=0.95)

    # ------------------------------------------------------------------
    # Panel (D): 1BRS (Barnase-Barstar) beta2016 Interface Scoring Funnel
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(outer[1, 1])
    pts = metrics["protein_protein_1brs"]["funnel_points"]
    disp_all = np.array([p["displacement_A"] for p in pts])
    e_all = np.array([p["interface_reu"] for p in pts])
    nat_e = metrics["protein_protein_1brs"]["native_interface_reu"]

    y_cap = 35.0
    in_view = e_all <= y_cap
    n_clashes = int(np.sum(~in_view))

    ax_d.axhline(0.0, color="#666666", linestyle="--", linewidth=1.0, label="Unbound baseline (0 REU)")
    sc = ax_d.scatter(
        disp_all[in_view & (disp_all > 0)],
        e_all[in_view & (disp_all > 0)],
        c=disp_all[in_view & (disp_all > 0)],
        cmap="viridis",
        s=42,
        alpha=0.88,
        edgecolors="#222222",
        linewidths=0.45,
        zorder=4,
        label="Perturbed poses",
    )
    # Mark any severe-clash poses capped cleanly at top edge
    if n_clashes > 0:
        ax_d.scatter(
            disp_all[~in_view],
            np.full(n_clashes, y_cap - 1.2),
            marker="^",
            s=46,
            color="#C0392B",
            edgecolors="#222222",
            linewidths=0.4,
            zorder=5,
            label=f"Steric clashes (>+{y_cap:.0f} REU, n={n_clashes})",
        )

    # Highlight native crystal complex
    ax_d.scatter(
        [0.0],
        [nat_e],
        marker="*",
        s=260,
        color="#F1C40F",
        edgecolors="#111111",
        linewidths=1.0,
        zorder=6,
        label=f"Native complex ({nat_e:.1f} REU)",
    )
    ax_d.annotate(
        f"Native 1BRS\n({nat_e:.1f} REU)",
        xy=(0.0, nat_e),
        xytext=(2.3, nat_e + 6.0),
        fontsize=8.8,
        fontweight="bold",
        color="#111111",
        arrowprops=dict(arrowstyle="->", color="#222222", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF9DB", edgecolor="#B7950B", lw=0.8),
    )

    _style_axis(ax_d)
    ax_d.set_xlim(-0.6, 12.6)
    ax_d.set_ylim(nat_e - 10.0, y_cap + 4.0)
    ax_d.set_xlabel("Rigid-Body Displacement from Native Complex (Å)")
    ax_d.set_ylabel("beta2016 Interface Energy (REU)")
    ax_d.set_title("(D) 1BRS (Barnase–Barstar) Interface Scoring Funnel", pad=10)
    ax_d.legend(loc="lower right", fontsize=8.3, frameon=True, framealpha=0.95)

    fig.suptitle(
        "openmm-dock × tmol (Rosetta beta2016 / RosettaGenFF): Induced-Fit Refinement & Interface Scoring",
        fontsize=14.0,
        fontweight="bold",
        y=0.968,
        color="#111111",
    )
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def plot_batch_and_rescoring(metrics: Dict[str, Any], out_png: Path) -> None:
    """Figure 2 (1x2): 1BRS PoseStack batch scaling + score/ OpenMM vs tmol consensus."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14.0, 5.8), dpi=200)
    fig.subplots_adjust(left=0.07, right=0.94, top=0.84, bottom=0.14, wspace=0.28)

    # ------------------------------------------------------------------
    # Panel (A): 1BRS PoseStack Batched Throughput (Apple M4 Pro Metal Offload)
    # ------------------------------------------------------------------
    bs = metrics["protein_protein_1brs"]["batch_scaling"]
    b_vals = [x["batch_size"] for x in bs]
    ms_per_pose = [x["ms_per_pose"] for x in bs]
    speedups = [x["speedup_vs_b1"] for x in bs]
    x_idx = np.arange(len(b_vals))

    bars = ax_a.bar(
        x_idx,
        ms_per_pose,
        width=0.58,
        color="#2B8CBE",
        alpha=0.85,
        edgecolor="#1B4F72",
        linewidth=0.8,
        label="Latency per pose (ms)",
    )
    ax_a.plot(
        x_idx,
        ms_per_pose,
        color="#D95F02",
        marker="o",
        linewidth=2.0,
        markersize=6.0,
        zorder=5,
        label="Scaling trend",
    )
    _style_axis(ax_a)
    ax_a.set_xticks(x_idx)
    ax_a.set_xticklabels([f"B={b}" for b in b_vals], fontsize=9.5)
    ax_a.set_xlabel("PoseStack Batch Size (B)")
    ax_a.set_ylabel("Interface Scoring Time (ms / pose)")
    ax_a.set_title("(A) 1BRS PoseStack Batched Throughput (M4 Pro Metal)", pad=10)
    ymax_a = max(ms_per_pose) * 1.28
    ax_a.set_ylim(0.0, ymax_a)

    for idx_b, (bar, val, spd) in enumerate(zip(bars, ms_per_pose, speedups)):
        x_lbl = bar.get_x() + bar.get_width() / 2.0 + (0.14 if idx_b == 1 else 0.0)
        y_lbl = val + ymax_a * (0.045 if idx_b == 1 else 0.03)
        ax_a.text(
            x_lbl,
            y_lbl,
            f"{val:.2f} ms\n({spd:.1f}×)",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color="#111111",
        )

    best_entry = bs[-1]
    ax_a.text(
        0.97,
        0.74,
        f"Peak throughput (B={best_entry['batch_size']}):\n"
        f"{best_entry['poses_per_sec']:.0f} poses/s ({best_entry['speedup_vs_b1']:.1f}× vs B=1)",
        transform=ax_a.transAxes,
        ha="right",
        va="top",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F4F6F9", edgecolor="#4C6B8A", linewidth=0.9),
    )
    ax_a.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.95)

    # ------------------------------------------------------------------
    # Panel (B): score/ OpenMM SCORE vs tmol SCORE.TMOL.INTER (symlog axes)
    # ------------------------------------------------------------------
    poses = metrics["score_mol2_rescoring"]["poses"]
    omm = np.array([p["openmm_score"] for p in poses])
    tmol_i = np.array([p["tmol_inter"] for p in poses])
    rmsds = np.array([p["rmsd_A"] for p in poses])
    is_nat = np.array([p["is_native"] for p in poses])

    decoy_mask = ~is_nat
    sc = ax_b.scatter(
        omm[decoy_mask],
        tmol_i[decoy_mask],
        c=rmsds[decoy_mask],
        cmap="viridis_r",
        vmin=0.0,
        vmax=max(float(rmsds.max()), 1.0),
        s=72,
        edgecolors="#222222",
        linewidths=0.65,
        zorder=4,
        label="Perturbed decoys (n=15)",
    )

    nat_idx = int(np.nonzero(is_nat)[0][0])
    nat_pos = poses[nat_idx]["consensus_position"]
    ax_b.scatter(
        [omm[nat_idx]],
        [tmol_i[nat_idx]],
        marker="*",
        s=310,
        color="#F1C40F",
        edgecolors="#111111",
        linewidths=1.1,
        zorder=6,
        label=f"Native crystal pose (Consensus #{nat_pos})",
    )

    ax_b.set_xscale("symlog", linthresh=500.0, linscale=0.65)
    ax_b.set_yscale("symlog", linthresh=50.0, linscale=0.65)
    ax_b.set_xticks([-1000, 0, 1e3, 1e4, 1e5, 1e6, 1e7])
    ax_b.set_yticks([-100, 0, 100, 1e3, 1e4])
    ax_b.axvline(0.0, color="#777777", linestyle=":", linewidth=0.9)
    ax_b.axhline(0.0, color="#777777", linestyle=":", linewidth=0.9)
    ax_b.set_xlim(-1200.0, float(omm.max()) * 2.4)
    ax_b.set_ylim(-140.0, float(tmol_i.max()) * 2.8)

    ax_b.annotate(
        f"Native xtal (RMSD 0.0 Å)\nConsensus Rank #{nat_pos}\n"
        f"OpenMM: {omm[nat_idx]:.1f} | tmol: {tmol_i[nat_idx]:.1f}",
        xy=(omm[nat_idx], tmol_i[nat_idx]),
        xycoords="data",
        xytext=(0.48, 0.14),
        textcoords="axes fraction",
        fontsize=8.4,
        fontweight="bold",
        color="#111111",
        arrowprops=dict(arrowstyle="->", color="#222222", lw=1.15, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#FFF9DB", edgecolor="#B7950B", lw=0.9),
    )

    _style_axis(ax_b)
    cbar = fig.colorbar(sc, ax=ax_b, pad=0.025, fraction=0.048)
    cbar.set_label("Heavy-Atom RMSD to Crystal (Å)", fontsize=9.2)
    cbar.ax.tick_params(labelsize=8.8)

    ax_b.set_xlabel("OpenMM Docking Score (kcal/mol, symlog scale)")
    ax_b.set_ylabel("tmol beta2016 Interface Score (REU, symlog scale)")
    ax_b.set_title("(B) 1G9V (receptor.mol2 + xtal-lig.sd) Consensus Rescoring", pad=10)
    ax_b.legend(loc="upper left", fontsize=8.4, frameon=True, framealpha=0.95)

    fig.suptitle(
        "openmm-dock × tmol: GPU-Batched Throughput & Dual-Engine Consensus Rescoring",
        fontsize=13.5,
        fontweight="bold",
        y=0.955,
        color="#111111",
    )
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def main() -> None:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    m_6z6a = run_6z6a_demo()
    m_1brs = run_1brs_demo()
    m_score = run_score_mol2_demo()

    metrics = {
        "total_runtime_s": round(time.perf_counter() - t_start, 2),
        "macrocycle_6z6a": m_6z6a,
        "protein_protein_1brs": m_1brs,
        "score_mol2_rescoring": m_score,
    }

    metrics_path = DEMO_DIR / "tmol_demo_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"\n[✓] Saved metrics to {metrics_path}")

    fig1_path = DEMO_DIR / "tmol_induced_fit_dashboard.png"
    fig2_path = DEMO_DIR / "tmol_batch_and_rescoring.png"
    plot_induced_fit_dashboard(metrics, fig1_path)
    plot_batch_and_rescoring(metrics, fig2_path)
    print(f"[✓] Saved {fig1_path}")
    print(f"[✓] Saved {fig2_path}")
    print(f"[✓] Total runtime: {metrics['total_runtime_s']:.2f}s")


if __name__ == "__main__":
    main()
