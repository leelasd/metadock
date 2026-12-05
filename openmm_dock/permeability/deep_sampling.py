"""
Tier 3 Deep Macrocycle IK Chameleonic Sampler.

Integrates ``openmm_dock.inverse_kinematics.MacrocycleInverseKinematics`` (DLS
ring-closure perturbations), ``openmm_dock.kinematics.TorsionIslandDecomposer``
(clash-free exocyclic rotamer moves), and Tier 2 OpenMM ``eps=2.0`` OBC2
relaxation to actively uncover hidden low-3D-PSA / high-IMHB chameleonic
macrocycle conformers missed by vacuum ETKDG.
"""
from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import dataclass
import io
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Geometry import Point3D

from ..inverse_kinematics import MacrocycleInverseKinematics
from ..kinematics import LigandKinematicTree
from .openmm_solvent import OpenMMSolventEvaluator, _kabsch_rmsd

_BONDI_RADII_A: Dict[int, float] = {
    1: 1.20,
    6: 1.70,
    7: 1.55,
    8: 1.52,
    9: 1.47,
    14: 2.10,
    15: 1.80,
    16: 1.80,
    17: 1.75,
    35: 1.85,
    53: 1.98,
}


@dataclass
class DeepSamplingResult:
    """Augmented conformer ensemble and Tier 3 chameleonic discovery metrics."""

    coords_augmented_A: np.ndarray
    coords_ik_new_A: np.ndarray
    energies_membrane_augmented: np.ndarray
    energies_water_augmented: np.ndarray
    psa_3d_augmented: np.ndarray
    imhb_counts_augmented: np.ndarray
    ik_success_rate: float
    ik_n_proposals: int
    ik_n_converged: int
    ik_n_accepted: int
    ik_extra_dG_gain: float
    ik_extra_mem_energy_gain: float
    ik_extra_min_psa_gain: float
    ik_extra_imhb_gain: float
    sampling_time_s: float


def _mol_with_coords(mol: Chem.Mol, coords_A: np.ndarray) -> Chem.Mol:
    out = Chem.Mol(mol)
    if out.GetNumConformers() == 0:
        conf = Chem.Conformer(out.GetNumAtoms())
        out.AddConformer(conf, assignId=True)
    conf = out.GetConformer(0)
    for i in range(out.GetNumAtoms()):
        p = coords_A[i]
        conf.SetAtomPosition(i, Point3D(float(p[0]), float(p[1]), float(p[2])))
    return out


def _identify_polar_and_hb_topology(
    mol: Chem.Mol,
) -> Tuple[List[int], List[float], List[Tuple[int, int]], List[int]]:
    """Precompute Bondi radii, polar SASA atom indices, (donor, H) pairs, and acceptors."""
    n_atoms = mol.GetNumAtoms()
    radii: List[float] = []
    polar_indices: List[int] = []
    donor_h_pairs: List[Tuple[int, int]] = []
    acceptor_indices: List[int] = []

    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        z = atom.GetAtomicNum()
        radii.append(_BONDI_RADII_A.get(z, 1.70))

        is_polar_heavy = z in (7, 8, 15, 16)
        is_polar_h = z == 1 and any(n.GetAtomicNum() in (7, 8, 16) for n in atom.GetNeighbors())
        if is_polar_heavy or is_polar_h:
            polar_indices.append(idx)

        if z in (7, 8):
            for nbr in atom.GetNeighbors():
                if nbr.GetAtomicNum() == 1:
                    donor_h_pairs.append((idx, nbr.GetIdx()))

        if z in (7, 8, 9) and atom.GetFormalCharge() <= 0:
            acceptor_indices.append(idx)

    return polar_indices, radii, donor_h_pairs, acceptor_indices


def _compute_3d_psa(coords_A: np.ndarray, polar_indices: Sequence[int], radii: Sequence[float]) -> float:
    """Compute Bondi 3D polar surface area (Å^2) using FreeSASA (with safe fallback)."""
    if not polar_indices:
        return 0.0
    try:
        import freesasa

        flat_coords = np.asarray(coords_A, dtype=np.float64).reshape(-1).tolist()
        res = freesasa.calcCoord(flat_coords, list(radii))
        return float(sum(res.atomArea(int(i)) for i in polar_indices))
    except Exception:
        return float("nan")


def _count_imhbs(
    mol: Chem.Mol,
    coords_A: np.ndarray,
    donor_h_pairs: Sequence[Tuple[int, int]],
    acceptor_indices: Sequence[int],
    topo_dist_mat: np.ndarray,
) -> int:
    """Count directional intramolecular hydrogen bonds (d_HA<=2.6, d_DA<=3.5, angle>=120°)."""
    count = 0
    for d_idx, h_idx in donor_h_pairs:
        p_d = coords_A[d_idx]
        p_h = coords_A[h_idx]
        v_hd = p_d - p_h
        norm_hd = float(np.linalg.norm(v_hd))
        if norm_hd < 1e-6:
            continue
        matched = False
        for a_idx in acceptor_indices:
            if a_idx == d_idx or topo_dist_mat[d_idx, a_idx] < 4:
                continue
            p_a = coords_A[a_idx]
            v_ha = p_a - p_h
            d_ha = float(np.linalg.norm(v_ha))
            if d_ha > 2.6 or d_ha < 1e-6:
                continue
            d_da = float(np.linalg.norm(p_a - p_d))
            if d_da > 3.5:
                continue
            cos_ang = float(np.dot(v_hd, v_ha) / (norm_hd * d_ha))
            cos_ang = max(-1.0, min(1.0, cos_ang))
            ang_deg = math.degrees(math.acos(cos_ang))
            if ang_deg >= 120.0:
                matched = True
                break
        if matched:
            count += 1
    return count


def _select_diverse_seeds(
    coords_A: np.ndarray,
    energies_mem: np.ndarray,
    psa_3d: np.ndarray,
    imhb_counts: np.ndarray,
    heavy_indices: Sequence[int],
    max_seeds: int = 4,
) -> List[int]:
    """Select diverse low-membrane-energy and low-3D-PSA/high-IMHB seed conformers."""
    k_total = len(coords_A)
    if k_total <= max_seeds:
        return list(np.argsort(energies_mem))

    selected: List[int] = [int(np.argmin(energies_mem))]

    # Include the lowest-3D-PSA / highest-IMHB chameleonic conformer as a seed.
    finite_psa = np.where(np.isfinite(psa_3d), psa_3d, np.inf)
    chameleon_score = finite_psa - 8.0 * np.asarray(imhb_counts, dtype=np.float64)
    cham_idx = int(np.argmin(chameleon_score))
    if cham_idx not in selected and len(selected) < max_seeds:
        selected.append(cham_idx)

    order = np.argsort(energies_mem)
    pool = order[: max(max_seeds, (k_total + 1) // 2)]
    while len(selected) < max_seeds and len(selected) < len(pool):
        best_idx = -1
        best_min_rmsd = -1.0
        for cand in pool:
            cand_i = int(cand)
            if cand_i in selected:
                continue
            min_r = min(_kabsch_rmsd(coords_A[cand_i], coords_A[s], heavy_indices) for s in selected)
            if min_r > best_min_rmsd:
                best_min_rmsd = min_r
                best_idx = cand_i
        if best_idx < 0:
            break
        selected.append(best_idx)
    return selected


def _max_bond_deviation(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    bond_pairs: Sequence[Tuple[int, int]],
) -> float:
    if not bond_pairs:
        return 0.0
    max_dev = 0.0
    for i, j in bond_pairs:
        d0 = float(np.linalg.norm(coords_a[i] - coords_a[j]))
        d1 = float(np.linalg.norm(coords_b[i] - coords_b[j]))
        dev = abs(d1 - d0)
        if dev > max_dev:
            max_dev = dev
    return max_dev


def _min_nonbonded_heavy_dist(
    coords_A: np.ndarray,
    heavy_indices: Sequence[int],
    topo_dist_mat: np.ndarray,
) -> float:
    idx = np.asarray(heavy_indices, dtype=np.int64)
    if idx.size < 2:
        return 99.0
    sub = coords_A[idx]
    dmat = np.linalg.norm(sub[:, None, :] - sub[None, :, :], axis=-1)
    topo_sub = topo_dist_mat[np.ix_(idx, idx)]
    mask = topo_sub >= 3
    if not np.any(mask):
        return 99.0
    return float(np.min(dmat[mask]))


def generate_deep_chameleonic_ensemble(
    mol: Chem.Mol,
    base_coords_A: np.ndarray,
    charges: Optional[np.ndarray] = None,
    n_ik_proposals: int = 12,
    seed: int = 42,
    relax_steps: int = 50,
    eps_water: float = 78.5,
    eps_membrane: float = 2.0,
    rmsd_dedup_thresh: float = 0.25,
    evaluator: Optional[OpenMMSolventEvaluator] = None,
) -> DeepSamplingResult:
    """Propose ring-closed IK + exocyclic rotamer moves and relax in ``eps=2.0`` OBC2.

    Searches for low-3D-PSA / high-IMHB chameleonic macrocycle conformers missed
    by vacuum ETKDG, returning the augmented coordinate ensemble and discovery
    gains relative to ``base_coords_A``.
    """
    t0 = time.perf_counter()
    c_base = np.asarray(base_coords_A, dtype=np.float64)
    if c_base.ndim == 2:
        c_base = c_base[None, :, :]
    if c_base.ndim != 3 or c_base.shape[1] != mol.GetNumAtoms() or c_base.shape[2] != 3:
        raise ValueError(
            f"Expected base_coords_A shape (K, {mol.GetNumAtoms()}, 3), got {c_base.shape}."
        )

    rng = np.random.default_rng(int(seed))
    k_base = int(c_base.shape[0])
    heavy_indices = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    bond_pairs = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    topo_dist = Chem.GetDistanceMatrix(mol)
    polar_indices, radii, donor_h_pairs, acceptor_indices = _identify_polar_and_hb_topology(mol)

    if evaluator is None:
        mol_eval = _mol_with_coords(mol, c_base[0])
        evaluator = OpenMMSolventEvaluator(mol_eval, charges=charges, default_eps_water=eps_water)

    # 1. Baseline metrics on base_coords_A.
    e_mem_base = np.empty(k_base, dtype=np.float64)
    e_wat_base = np.empty(k_base, dtype=np.float64)
    psa_base = np.empty(k_base, dtype=np.float64)
    imhb_base = np.empty(k_base, dtype=np.int64)
    for k in range(k_base):
        ew, _ = evaluator.evaluate_single_point(c_base[k], eps=eps_water, sa_scale=1.0)
        em, _ = evaluator.evaluate_single_point(c_base[k], eps=eps_membrane, sa_scale=0.0)
        e_wat_base[k] = ew
        e_mem_base[k] = em
        psa_base[k] = _compute_3d_psa(c_base[k], polar_indices, radii)
        imhb_base[k] = _count_imhbs(mol, c_base[k], donor_h_pairs, acceptor_indices, topo_dist)

    dG_base = e_mem_base - e_wat_base
    min_e_mem_base = float(np.min(e_mem_base))
    seed_indices = _select_diverse_seeds(
        c_base, e_mem_base, psa_base, imhb_base, heavy_indices, max_seeds=min(4, k_base)
    )

    # 2. Initialize MacrocycleInverseKinematics + TorsionIslandDecomposer.
    rings = mol.GetRingInfo().AtomRings()
    has_macro_ring = any(len(r) >= 9 for r in rings)
    ik_engine: Optional[MacrocycleInverseKinematics] = None
    safe_ik_joints: List[int] = []
    if has_macro_ring:
        try:
            mol_seed0 = _mol_with_coords(mol, c_base[seed_indices[0]])
            with redirect_stdout(io.StringIO()):
                ik_engine = MacrocycleInverseKinematics(mol_seed0)
            safe_ik_joints = [
                j.joint_idx
                for j in ik_engine.joints
                if ik_engine.cut_a1 not in j.moving_atom_indices
                and len(j.moving_atom_indices) < (mol.GetNumAtoms() - 2)
            ]
        except Exception:
            ik_engine = None
            safe_ik_joints = []

    tree: Optional[LigandKinematicTree] = None
    exo_deltas: Optional[np.ndarray] = None
    try:
        mol_seed0 = _mol_with_coords(mol, c_base[seed_indices[0]])
        tree = LigandKinematicTree(mol_seed0)
        if tree.num_torsions > 0 and n_ik_proposals > 0:
            decomp = tree.get_island_decomposer()
            exo_deltas = decomp.sample_clash_free_dihedrals(
                num_samples=max(1, int(n_ik_proposals)), seed=int(seed)
            )
    except Exception:
        tree = None
        exo_deltas = None

    # 3. Propose IK + exocyclic perturbations and relax in eps=2.0 OBC2.
    accepted_coords: List[np.ndarray] = []
    accepted_e_mem: List[float] = []
    accepted_e_wat: List[float] = []
    accepted_psa: List[float] = []
    accepted_imhb: List[int] = []
    existing_coords: List[np.ndarray] = [c_base[k] for k in range(k_base)]

    ik_n_converged = 0
    for p_idx in range(int(n_ik_proposals)):
        s_idx = seed_indices[p_idx % len(seed_indices)]
        c_seed = c_base[s_idx]
        c_prop = c_seed.copy()
        ring_closed_ok = True

        if ik_engine is not None and len(safe_ik_joints) >= 2:
            n_drive = min(len(safe_ik_joints), int(rng.integers(2, 4)))
            chosen_joints = rng.choice(safe_ik_joints, size=n_drive, replace=False)
            driver_angles: Dict[int, float] = {}
            for j_id in chosen_joints:
                # ±15° to ±45° macrocycle ring perturbation
                mag = float(rng.uniform(math.radians(15.0), math.radians(45.0)))
                sign = 1.0 if rng.random() < 0.5 else -1.0
                driver_angles[int(j_id)] = sign * mag
            try:
                c_ik, gap_err, conv = ik_engine.solve_loop_closure(
                    c_seed, driver_angles=driver_angles, max_iter=35, damping=0.05, tolerance=1e-4
                )
                bond_dev = _max_bond_deviation(c_seed, c_ik, bond_pairs)
                if conv and gap_err < 0.05 and bond_dev < 0.20:
                    c_prop = c_ik
                    ik_n_converged += 1
                else:
                    ring_closed_ok = False
            except Exception:
                ring_closed_ok = False
        elif ik_engine is not None:
            ring_closed_ok = False

        if not ring_closed_ok:
            continue

        # Optional clash-free exocyclic torsion articulation on top of IK-closed ring.
        if tree is not None and exo_deltas is not None and tree.num_torsions > 0:
            d_vec = np.zeros(tree.num_torsions, dtype=np.float64)
            # Perturb 1-3 exocyclic torsions from TorsionIslandDecomposer sample.
            n_exo = min(tree.num_torsions, int(rng.integers(1, 4)))
            exo_ids = rng.choice(tree.num_torsions, size=n_exo, replace=False)
            d_vec[exo_ids] = exo_deltas[p_idx % len(exo_deltas), exo_ids]
            c_exo = tree.forward_kinematics(
                np.zeros(3, dtype=np.float64),
                np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
                d_vec,
                base_coords=c_prop,
            )
            if _min_nonbonded_heavy_dist(c_exo, heavy_indices, topo_dist) >= 1.2:
                c_prop = c_exo

        # Relax candidate in membrane dielectric (eps=2.0) so IMHBs can close.
        try:
            c_rel, em_rel, _ = evaluator.minimize_single(
                c_prop, eps=eps_membrane, sa_scale=0.0, max_iters=relax_steps
            )
            ew_rel, _ = evaluator.evaluate_single_point(c_rel, eps=eps_water, sa_scale=1.0)
        except Exception:
            continue

        if not (math.isfinite(em_rel) and math.isfinite(ew_rel)):
            continue
        if em_rel > min_e_mem_base + 20.0:
            continue
        if _max_bond_deviation(c_seed, c_rel, bond_pairs) > 0.25:
            continue

        min_rmsd = min(_kabsch_rmsd(c_rel, c_ex, heavy_indices) for c_ex in existing_coords)
        if min_rmsd < float(rmsd_dedup_thresh):
            continue

        psa_rel = _compute_3d_psa(c_rel, polar_indices, radii)
        imhb_rel = _count_imhbs(mol, c_rel, donor_h_pairs, acceptor_indices, topo_dist)

        accepted_coords.append(c_rel)
        accepted_e_mem.append(em_rel)
        accepted_e_wat.append(ew_rel)
        accepted_psa.append(psa_rel)
        accepted_imhb.append(imhb_rel)
        existing_coords.append(c_rel)

    if accepted_coords:
        coords_ik_new = np.stack(accepted_coords, axis=0).astype(np.float64)
        coords_aug = np.concatenate([c_base, coords_ik_new], axis=0).astype(np.float64)
        e_mem_aug = np.concatenate([e_mem_base, np.asarray(accepted_e_mem, dtype=np.float64)])
        e_wat_aug = np.concatenate([e_wat_base, np.asarray(accepted_e_wat, dtype=np.float64)])
        psa_aug = np.concatenate([psa_base, np.asarray(accepted_psa, dtype=np.float64)])
        imhb_aug = np.concatenate([imhb_base, np.asarray(accepted_imhb, dtype=np.int64)])
    else:
        coords_ik_new = np.empty((0, mol.GetNumAtoms(), 3), dtype=np.float64)
        coords_aug = c_base.copy()
        e_mem_aug = e_mem_base.copy()
        e_wat_aug = e_wat_base.copy()
        psa_aug = psa_base.copy()
        imhb_aug = imhb_base.copy()

    dG_aug = e_mem_aug - e_wat_aug
    valid_psa_base = psa_base[np.isfinite(psa_base)]
    valid_psa_aug = psa_aug[np.isfinite(psa_aug)]
    if valid_psa_base.size > 0 and valid_psa_aug.size > 0:
        min_psa_gain = max(0.0, float(np.min(valid_psa_base) - np.min(valid_psa_aug)))
    else:
        min_psa_gain = 0.0

    elapsed = time.perf_counter() - t0
    return DeepSamplingResult(
        coords_augmented_A=coords_aug,
        coords_ik_new_A=coords_ik_new,
        energies_membrane_augmented=e_mem_aug,
        energies_water_augmented=e_wat_aug,
        psa_3d_augmented=psa_aug,
        imhb_counts_augmented=imhb_aug,
        ik_success_rate=float(ik_n_converged / max(1, int(n_ik_proposals))),
        ik_n_proposals=int(n_ik_proposals),
        ik_n_converged=int(ik_n_converged),
        ik_n_accepted=len(accepted_coords),
        ik_extra_dG_gain=max(0.0, float(np.min(dG_base) - np.min(dG_aug))),
        ik_extra_mem_energy_gain=max(0.0, float(min_e_mem_base - np.min(e_mem_aug))),
        ik_extra_min_psa_gain=min_psa_gain,
        ik_extra_imhb_gain=max(0.0, float(np.max(imhb_aug) - np.max(imhb_base))),
        sampling_time_s=float(elapsed),
    )
