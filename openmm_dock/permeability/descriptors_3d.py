"""
Tier 1 Physics-Grounded 3D Permeability & Chameleonicity Descriptors.

Computes per-conformer and two-state Boltzmann-weighted (water vs CHCl3/membrane)
3D descriptors for macrocycle ensembles:
  - FreeSASA surface areas with Bondi radii (total, 3D-PSA, apolar, aromatic, HBD-exposed)
  - Strict geometric + directional intramolecular hydrogen bonds (IMHBs, >=4 bonds apart)
  - HBD shielding (IMHB-engaged or sterically buried polar-H SASA < 2.0 A^2)
  - 3D shape & flexibility (Rg, PMI NPR1/NPR2, asphericity kappa^2, ring pucker, globularity)
  - 3D electrostatics & amphiphilicity (dipole moment, amphiphilic moment, polar gyration ratio)
  - Two-state Boltzmann aggregations, chameleonic shifts (water - CHCl3), reorganization
    energies, conformational entropy, effective conformer count, and ensemble RMSD.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem


# Standard Bondi (1964) van der Waals radii in Angstroms
BONDI_RADII: Dict[int, float] = {
    1: 1.20,   # H
    5: 1.92,   # B
    6: 1.70,   # C
    7: 1.55,   # N
    8: 1.52,   # O
    9: 1.47,   # F
    14: 2.10,  # Si
    15: 1.80,  # P
    16: 1.80,  # S
    17: 1.75,  # Cl
    35: 1.85,  # Br
    53: 1.98,  # I
}

# Thermodynamic & physical constants
KB_KCAL_MOL_K: float = 0.00198720425864083
E_ANGSTROM_TO_DEBYE: float = 4.803204712570263
HBD_SHIELD_SASA_THRESH_A2: float = 2.0

_FREESASA_MOD: Any = None


def _get_freesasa() -> Any:
    """Lazy-import freesasa and silence C-level warnings/output."""
    global _FREESASA_MOD
    if _FREESASA_MOD is None:
        import freesasa  # lazy optional dependency

        freesasa.setVerbosity(freesasa.silent)
        _FREESASA_MOD = freesasa
    return _FREESASA_MOD


@dataclass(frozen=True)
class _MolTopology:
    """Precomputed molecular-graph masks and IMHB candidate indices for fast batching."""

    n_atoms: int
    radii: np.ndarray
    radii_list: List[float]
    heavy_indices: np.ndarray
    polar_mask: np.ndarray
    apolar_mask: np.ndarray
    aromatic_mask: np.ndarray
    hbd_all_mask: np.ndarray
    donor_heavy_indices: List[int]
    donor_h_lists: List[List[int]]
    n_hbd_total: int
    imhb_d: np.ndarray
    imhb_h: np.ndarray
    imhb_a: np.ndarray
    imhb_dh_pair_id: np.ndarray
    imhb_donor_group_id: np.ndarray
    n_dh_pairs: int
    ring_indices: np.ndarray


def _build_mol_topology(mol: Chem.Mol) -> _MolTopology:
    """Precompute Bondi radii, polarity masks, HBD groups, IMHB triples, and ring atoms."""
    n_atoms = mol.GetNumAtoms()
    pt = Chem.GetPeriodicTable()

    radii = np.zeros(n_atoms, dtype=np.float64)
    heavy_list: List[int] = []
    polar_mask = np.zeros(n_atoms, dtype=bool)
    aromatic_mask = np.zeros(n_atoms, dtype=bool)

    polar_atomic_nums = {7, 8, 15, 16}

    for idx, atom in enumerate(mol.GetAtoms()):
        z = atom.GetAtomicNum()
        radii[idx] = BONDI_RADII.get(z, float(pt.GetRvdw(z)))
        if z > 1:
            heavy_list.append(idx)
        if z in polar_atomic_nums:
            polar_mask[idx] = True
        if atom.GetIsAromatic():
            aromatic_mask[idx] = True

    # Mark hydrogens attached to polar or aromatic heavy atoms
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            idx = atom.GetIdx()
            nbs = atom.GetNeighbors()
            if nbs:
                nb = nbs[0]
                if nb.GetAtomicNum() in polar_atomic_nums:
                    polar_mask[idx] = True
                if nb.GetIsAromatic():
                    aromatic_mask[idx] = True

    apolar_mask = ~polar_mask

    # Identify HBD donors (N, O, S with >= 1 bonded H) and acceptors (N, O, S with lone pair)
    donor_heavy_indices: List[int] = []
    donor_h_lists: List[List[int]] = []
    hbd_all_mask = np.zeros(n_atoms, dtype=bool)
    acceptors: List[int] = []

    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        z = atom.GetAtomicNum()
        fc = atom.GetFormalCharge()

        if z in (7, 8, 16):
            bonded_hs = [nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetAtomicNum() == 1]
            if bonded_hs:
                donor_heavy_indices.append(idx)
                donor_h_lists.append(bonded_hs)
                hbd_all_mask[idx] = True
                for h_idx in bonded_hs:
                    hbd_all_mask[h_idx] = True

            # Acceptors: formal_charge <= 0, exclude pyrrole-like aromatic [nH]
            if fc <= 0:
                if z == 8:
                    acceptors.append(idx)
                elif z == 7 and not (atom.GetIsAromatic() and len(bonded_hs) > 0):
                    acceptors.append(idx)
                elif z == 16 and len(bonded_hs) == 0:
                    acceptors.append(idx)

    # Precompute all IMHB candidate triples (D, H, A) with shortest path >= 4 bonds
    imhb_d_list: List[int] = []
    imhb_h_list: List[int] = []
    imhb_a_list: List[int] = []
    imhb_dh_pair_list: List[int] = []
    imhb_donor_grp_list: List[int] = []

    dh_pair_counter = 0
    for grp_id, (d_idx, h_list) in enumerate(zip(donor_heavy_indices, donor_h_lists)):
        valid_accs = [
            a_idx
            for a_idx in acceptors
            if a_idx != d_idx and (len(Chem.rdmolops.GetShortestPath(mol, d_idx, a_idx)) - 1) >= 4
        ]
        for h_idx in h_list:
            for a_idx in valid_accs:
                imhb_d_list.append(d_idx)
                imhb_h_list.append(h_idx)
                imhb_a_list.append(a_idx)
                imhb_dh_pair_list.append(dh_pair_counter)
                imhb_donor_grp_list.append(grp_id)
            dh_pair_counter += 1

    # Macrocycle ring atoms (largest ring >= 9, fallback to largest ring or heavy atoms)
    rings = mol.GetRingInfo().AtomRings()
    macro_rings = [list(r) for r in rings if len(r) >= 9]
    if macro_rings:
        ring_atoms = max(macro_rings, key=len)
    elif rings:
        ring_atoms = max((list(r) for r in rings), key=len)
    else:
        ring_atoms = list(heavy_list)

    return _MolTopology(
        n_atoms=n_atoms,
        radii=radii,
        radii_list=radii.tolist(),
        heavy_indices=np.asarray(heavy_list, dtype=np.int64),
        polar_mask=polar_mask,
        apolar_mask=apolar_mask,
        aromatic_mask=aromatic_mask,
        hbd_all_mask=hbd_all_mask,
        donor_heavy_indices=donor_heavy_indices,
        donor_h_lists=donor_h_lists,
        n_hbd_total=len(donor_heavy_indices),
        imhb_d=np.asarray(imhb_d_list, dtype=np.int64),
        imhb_h=np.asarray(imhb_h_list, dtype=np.int64),
        imhb_a=np.asarray(imhb_a_list, dtype=np.int64),
        imhb_dh_pair_id=np.asarray(imhb_dh_pair_list, dtype=np.int64),
        imhb_donor_group_id=np.asarray(imhb_donor_grp_list, dtype=np.int64),
        n_dh_pairs=dh_pair_counter,
        ring_indices=np.asarray(ring_atoms, dtype=np.int64),
    )


def _compute_single_conformer_3d(
    coords: np.ndarray,
    topo: _MolTopology,
    charges: np.ndarray,
    fs: Any,
) -> Dict[str, float]:
    """Compute all per-conformer 3D SASA, IMHB, shape, and electrostatic descriptors."""
    n_atoms = topo.n_atoms

    # 1. FreeSASA with Bondi radii
    res = fs.calcCoord(coords.ravel().tolist(), topo.radii_list)
    areas = np.array([res.atomArea(i) for i in range(n_atoms)], dtype=np.float64)

    sasa_total = float(np.sum(areas))
    sasa_polar = float(np.sum(areas[topo.polar_mask]))
    sasa_apolar = float(np.sum(areas[topo.apolar_mask]))
    sasa_aromatic = float(np.sum(areas[topo.aromatic_mask]))
    polar_sasa_frac = sasa_polar / max(sasa_total, 1e-8)
    apolar_to_polar_sasa = sasa_apolar / max(sasa_polar, 1.0)
    sasa_hbd_exposed = float(np.sum(areas[topo.hbd_all_mask])) if topo.n_hbd_total > 0 else 0.0

    # 2. Intramolecular Hydrogen Bonds (IMHBs) & HBD shielding
    donor_in_imhb = np.zeros(topo.n_hbd_total, dtype=bool)
    n_imhb = 0.0
    imhb_strength_sum = 0.0

    if topo.imhb_d.size > 0:
        r_d = coords[topo.imhb_d]
        r_h = coords[topo.imhb_h]
        r_a = coords[topo.imhb_a]

        v_hd = r_d - r_h
        v_ha = r_a - r_h
        d_ha = np.linalg.norm(v_ha, axis=-1)
        d_hd = np.linalg.norm(v_hd, axis=-1)
        d_da = np.linalg.norm(r_a - r_d, axis=-1)

        denom = np.maximum(d_hd * d_ha, 1e-8)
        cos_theta = np.sum(v_hd * v_ha, axis=-1) / denom

        # Strict geometric + directional criteria:
        # d(H, A) <= 2.6 A, d(D, A) <= 3.5 A, angle(D-H-A) >= 120 deg (cos <= -0.5)
        valid = (d_ha <= 2.6) & (d_da <= 3.5) & (cos_theta <= -0.5)
        if np.any(valid):
            w_dist = np.clip((2.6 - d_ha) / 0.8, 0.0, 1.0)
            w_ang = np.clip((-cos_theta - 0.5) / 0.5, 0.0, 1.0)
            weights = np.where(valid, w_dist * w_ang, 0.0)

            # Best acceptor per (D, H) bond avoids double-counting weak bifurcations
            best_per_dh = np.zeros(topo.n_dh_pairs, dtype=np.float64)
            np.maximum.at(best_per_dh, topo.imhb_dh_pair_id[valid], weights[valid])
            active_dh = best_per_dh > 0.0
            n_imhb = float(np.sum(active_dh))
            imhb_strength_sum = float(np.sum(best_per_dh))
            donor_in_imhb[topo.imhb_donor_group_id[valid]] = True

    n_hbd_shielded = 0
    for grp_id, h_list in enumerate(topo.donor_h_lists):
        polar_h_sasa = float(np.sum(areas[h_list]))
        if donor_in_imhb[grp_id] or polar_h_sasa < HBD_SHIELD_SASA_THRESH_A2:
            n_hbd_shielded += 1

    n_hbd_exposed = float(topo.n_hbd_total - n_hbd_shielded)
    frac_hbd_shielded = (
        float(n_hbd_shielded) / float(topo.n_hbd_total) if topo.n_hbd_total > 0 else 1.0
    )

    # 3. 3D Shape & Flexibility (gyration tensor -> exact Rg, NPR1, NPR2, kappa^2)
    com = np.mean(coords, axis=0)
    centered = coords - com
    gyr_tensor = (centered.T @ centered) / max(n_atoms, 1)
    eigvals = np.maximum(np.linalg.eigvalsh(gyr_tensor), 1e-12)
    l1, l2, l3 = float(eigvals[0]), float(eigvals[1]), float(eigvals[2])
    rg_sq = l1 + l2 + l3
    rg = math.sqrt(max(rg_sq, 1e-12))

    # Principal moments of inertia from gyration eigenvalues
    i1 = max(1e-8, l1 + l2)
    i2 = max(1e-8, l1 + l3)
    i3 = max(1e-8, l2 + l3)
    npr1 = i1 / i3
    npr2 = i2 / i3
    globularity = npr1 + npr2 - 1.0
    asphericity = max(
        0.0,
        min(1.0, 1.0 - 3.0 * (l1 * l2 + l2 * l3 + l3 * l1) / max(rg_sq * rg_sq, 1e-12)),
    )

    # Macrocycle ring puckering (out-of-plane RMSD from SVD best-fit plane)
    if topo.ring_indices.size >= 3:
        ring_coords = coords[topo.ring_indices]
        ring_c = ring_coords - np.mean(ring_coords, axis=0)
        _, _, vh = np.linalg.svd(ring_c, full_matrices=False)
        ring_pucker = float(math.sqrt(max(0.0, float(np.mean((ring_c @ vh[2]) ** 2)))))
    else:
        ring_pucker = 0.0

    # 4. 3D Electrostatics & Amphiphilicity
    mu_vec = np.sum(charges[:, None] * centered, axis=0)
    dipole_debye = float(E_ANGSTROM_TO_DEBYE * np.linalg.norm(mu_vec))

    if np.any(topo.polar_mask) and np.any(topo.apolar_mask):
        if sasa_polar > 1e-6:
            w_p = areas[topo.polar_mask]
            c_polar = np.sum(coords[topo.polar_mask] * w_p[:, None], axis=0) / sasa_polar
        else:
            c_polar = np.mean(coords[topo.polar_mask], axis=0)

        if sasa_apolar > 1e-6:
            w_a = areas[topo.apolar_mask]
            c_apolar = np.sum(coords[topo.apolar_mask] * w_a[:, None], axis=0) / sasa_apolar
        else:
            c_apolar = np.mean(coords[topo.apolar_mask], axis=0)

        d_seg = float(np.linalg.norm(c_polar - c_apolar))
        f_p = sasa_polar / max(sasa_total, 1e-8)
        f_a = sasa_apolar / max(sasa_total, 1e-8)
        amphiphilic_moment = d_seg * (4.0 * f_p * f_a)
    else:
        amphiphilic_moment = 0.0

    if np.any(topo.polar_mask):
        polar_dist_sq = np.sum((coords[topo.polar_mask] - com) ** 2, axis=-1)
        rg_polar = math.sqrt(max(0.0, float(np.mean(polar_dist_sq))))
        polar_gyration_ratio = rg_polar / max(rg, 1e-6)
    else:
        polar_gyration_ratio = 0.0

    return {
        "3d_psa": sasa_polar,
        "sasa_total": sasa_total,
        "sasa_apolar": sasa_apolar,
        "sasa_aromatic": sasa_aromatic,
        "polar_sasa_frac": polar_sasa_frac,
        "apolar_to_polar_sasa": apolar_to_polar_sasa,
        "sasa_hbd_exposed": sasa_hbd_exposed,
        "n_imhb": n_imhb,
        "imhb_strength_sum": imhb_strength_sum,
        "n_hbd_shielded": float(n_hbd_shielded),
        "n_hbd_exposed": n_hbd_exposed,
        "frac_hbd_shielded": frac_hbd_shielded,
        "rg": rg,
        "npr1": npr1,
        "npr2": npr2,
        "asphericity": asphericity,
        "ring_pucker": ring_pucker,
        "globularity": globularity,
        "dipole_debye": dipole_debye,
        "amphiphilic_moment": amphiphilic_moment,
        "polar_gyration_ratio": polar_gyration_ratio,
    }


def _boltzmann_weights(energies: np.ndarray, temperature_k: float) -> np.ndarray:
    """Compute numerically stable Boltzmann weights exp(-(E - E_min) / kT)."""
    e = np.asarray(energies, dtype=np.float64)
    n = e.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    valid = np.isfinite(e)
    if not np.any(valid):
        return np.full(n, 1.0 / n, dtype=np.float64)
    kt = max(KB_KCAL_MOL_K * float(temperature_k), 1e-8)
    e_min = float(np.min(e[valid]))
    w = np.zeros(n, dtype=np.float64)
    scaled = -(e[valid] - e_min) / kt
    scaled = np.clip(scaled, -700.0, 0.0)
    w_valid = np.exp(scaled)
    s = float(np.sum(w_valid))
    if s <= 0.0 or not math.isfinite(s):
        w[valid] = 1.0 / float(np.sum(valid))
    else:
        w[valid] = w_valid / s
    return w


def _mean_pairwise_kabsch_rmsd(coords_A: np.ndarray, atom_indices: np.ndarray) -> float:
    """Compute mean pairwise heavy-atom Kabsch RMSD across K conformers."""
    k = coords_A.shape[0]
    if k <= 1 or atom_indices.size == 0:
        return 0.0
    sub = coords_A[:, atom_indices, :]
    sub = sub - np.mean(sub, axis=1, keepdims=True)
    n_pts = sub.shape[1]
    total_rmsd = 0.0
    count = 0
    for i in range(k):
        p = sub[i]
        p_norm2 = float(np.sum(p * p))
        for j in range(i + 1, k):
            q = sub[j]
            q_norm2 = float(np.sum(q * q))
            cov = p.T @ q
            u, s, vt = np.linalg.svd(cov)
            if np.linalg.det(vt.T @ u.T) < 0.0:
                s[-1] = -s[-1]
            msd = max(0.0, (p_norm2 + q_norm2 - 2.0 * float(np.sum(s))) / n_pts)
            total_rmsd += math.sqrt(msd)
            count += 1
    return total_rmsd / max(count, 1)


def _resolve_charges(mol: Chem.Mol, charges: Optional[Sequence[float]]) -> np.ndarray:
    """Validate partial charges or compute MMFF94s/Gasteiger fallback charges."""
    n_atoms = mol.GetNumAtoms()
    if charges is not None:
        arr = np.asarray(charges, dtype=np.float64)
        if arr.shape == (n_atoms,) and np.all(np.isfinite(arr)):
            return arr

    if AllChem.MMFFHasAllMoleculeParams(mol):
        mp = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
        if mp is not None:
            q = np.array([float(mp.GetMMFFPartialCharge(i)) for i in range(n_atoms)], dtype=np.float64)
            if np.all(np.isfinite(q)):
                return q

    m_tmp = Chem.Mol(mol)
    AllChem.ComputeGasteigerCharges(m_tmp)
    q_gast = np.zeros(n_atoms, dtype=np.float64)
    for i, atom in enumerate(m_tmp.GetAtoms()):
        val = atom.GetDoubleProp("_GasteigerCharge") if atom.HasProp("_GasteigerCharge") else 0.0
        q_gast[i] = float(val) if math.isfinite(val) else 0.0
    return q_gast


def compute_conformer_3d_descriptors(
    mol: Chem.Mol,
    coords_A: np.ndarray,
    charges: Optional[Sequence[float]] = None,
) -> Dict[str, np.ndarray]:
    """Compute per-conformer 3D physics descriptors for a ``(K, N_atoms, 3)`` array.

    Args:
        mol: RDKit ``Chem.Mol`` matching the atom ordering of ``coords_A``.
        coords_A: Coordinate array of shape ``(K, N_atoms, 3)`` or ``(N_atoms, 3)`` in Å.
        charges: Optional partial charges of shape ``(N_atoms,)``.

    Returns:
        Dictionary mapping each 3D observable name to a 1D float64 array of shape ``(K,)``.
    """
    coords = np.asarray(coords_A, dtype=np.float64)
    if coords.ndim == 2:
        coords = coords[None, :, :]
    if coords.ndim != 3 or coords.shape[1] != mol.GetNumAtoms() or coords.shape[2] != 3:
        raise ValueError(
            f"Expected coords_A shape (K, {mol.GetNumAtoms()}, 3), got {coords.shape}."
        )

    topo = _build_mol_topology(mol)
    q = _resolve_charges(mol, charges)
    fs = _get_freesasa()

    k_confs = coords.shape[0]
    per_conf: List[Dict[str, float]] = [
        _compute_single_conformer_3d(coords[k], topo, q, fs) for k in range(k_confs)
    ]

    keys = list(per_conf[0].keys())
    return {
        key: np.array([row[key] for row in per_conf], dtype=np.float64)
        for key in keys
    }


def extract_tier1_descriptors(
    ensemble_or_mol: Union[Any, Chem.Mol],
    coords_A: Optional[np.ndarray] = None,
    energies_water: Optional[np.ndarray] = None,
    energies_chcl3: Optional[np.ndarray] = None,
    charges: Optional[Sequence[float]] = None,
    coords_chcl3_A: Optional[np.ndarray] = None,
    energies_vac: Optional[np.ndarray] = None,
    temperature_k: float = 300.0,
) -> Dict[str, float]:
    """Extract Boltzmann-weighted 3D permeability & chameleonicity descriptors.

    Accepts either a ``MacrocycleConformerEnsemble`` directly (optionally overriding
    ``energies_water``, ``energies_chcl3``, ``coords_A``, or ``coords_chcl3_A`` with
    Tier 2 OpenMM OBC2 energies/coordinates), or an explicit ``Chem.Mol`` plus
    ``coords_A``, ``energies_water``, and ``energies_chcl3``.

    Args:
        ensemble_or_mol: ``MacrocycleConformerEnsemble`` or RDKit ``Chem.Mol``.
        coords_A: Conformer coordinates ``(K, N_atoms, 3)`` (water/shared state).
        energies_water: Aqueous conformer energies ``(K,)`` in kcal/mol.
        energies_chcl3: Low-dielectric / CHCl3 conformer energies ``(K,)`` in kcal/mol.
        charges: Optional atomic partial charges ``(N_atoms,)``.
        coords_chcl3_A: Optional separate CHCl3-relaxed coordinates ``(K, N_atoms, 3)``.
        energies_vac: Optional vacuum energies ``(K,)`` for vacuum reorg calculation.
        temperature_k: Temperature in Kelvin for Boltzmann weighting (default 300.0 K).

    Returns:
        Flat dictionary of finite float64 scalar descriptors ready for ML models.
    """
    if isinstance(ensemble_or_mol, Chem.Mol):
        mol = ensemble_or_mol
        if coords_A is None:
            conf_ids = [c.GetId() for c in mol.GetConformers()]
            if not conf_ids:
                raise ValueError("Chem.Mol has no conformers and coords_A was not provided.")
            coords_w = np.stack(
                [np.asarray(mol.GetConformer(cid).GetPositions(), dtype=np.float64) for cid in conf_ids],
                axis=0,
            )
        else:
            coords_w = np.asarray(coords_A, dtype=np.float64)
        e_w = np.zeros(coords_w.shape[0], dtype=np.float64) if energies_water is None else np.asarray(energies_water, dtype=np.float64)
        e_c = e_w.copy() if energies_chcl3 is None else np.asarray(energies_chcl3, dtype=np.float64)
        e_v = None if energies_vac is None else np.asarray(energies_vac, dtype=np.float64)
        q_vec = charges
        ph74_charge = int(Chem.GetFormalCharge(mol))
    else:
        ens = ensemble_or_mol
        mol = ens.mol
        coords_w = np.asarray(ens.coords_A if coords_A is None else coords_A, dtype=np.float64)
        e_w = np.asarray(ens.mmff_energies_high_eps if energies_water is None else energies_water, dtype=np.float64)
        e_c = np.asarray(ens.mmff_energies_low_eps if energies_chcl3 is None else energies_chcl3, dtype=np.float64)
        e_v = np.asarray(ens.mmff_energies_vac if energies_vac is None else energies_vac, dtype=np.float64)
        q_vec = ens.mmff_charges if charges is None else charges
        ph74_charge = int(getattr(ens, "ph74_charge", Chem.GetFormalCharge(mol)))

    if coords_w.ndim == 2:
        coords_w = coords_w[None, :, :]
    k_confs = coords_w.shape[0]
    if e_w.shape != (k_confs,) or e_c.shape != (k_confs,):
        raise ValueError(
            f"Energy lengths {e_w.shape}, {e_c.shape} must match n_confs={k_confs}."
        )

    topo = _build_mol_topology(mol)
    q = _resolve_charges(mol, q_vec)
    fs = _get_freesasa()

    desc_w_list = [_compute_single_conformer_3d(coords_w[k], topo, q, fs) for k in range(k_confs)]
    obs_names = list(desc_w_list[0].keys())
    obs_w = {
        name: np.array([row[name] for row in desc_w_list], dtype=np.float64)
        for name in obs_names
    }

    if coords_chcl3_A is not None:
        coords_c = np.asarray(coords_chcl3_A, dtype=np.float64)
        if coords_c.ndim == 2:
            coords_c = coords_c[None, :, :]
        if coords_c.shape != coords_w.shape:
            raise ValueError(
                f"coords_chcl3_A shape {coords_c.shape} must match coords_A {coords_w.shape}."
            )
        desc_c_list = [_compute_single_conformer_3d(coords_c[k], topo, q, fs) for k in range(k_confs)]
        obs_c = {
            name: np.array([row[name] for row in desc_c_list], dtype=np.float64)
            for name in obs_names
        }
    else:
        obs_c = obs_w

    w_water = _boltzmann_weights(e_w, temperature_k=temperature_k)
    w_chcl3 = _boltzmann_weights(e_c, temperature_k=temperature_k)

    out: Dict[str, float] = {}
    for name in obs_names:
        arr_w = obs_w[name]
        arr_c = obs_c[name]
        arr_all = np.concatenate([arr_w, arr_c]) if coords_chcl3_A is not None else arr_w

        boltz_w = float(np.sum(w_water * arr_w))
        boltz_c = float(np.sum(w_chcl3 * arr_c))
        out[f"{name}_boltz_water"] = boltz_w
        out[f"{name}_boltz_chcl3"] = boltz_c
        out[f"{name}_min"] = float(np.min(arr_all))
        out[f"{name}_p10"] = float(np.percentile(arr_all, 10.0))
        out[f"{name}_std"] = float(np.std(arr_all))
        out[f"delta_{name}"] = boltz_w - boltz_c

    # Convenience spec aliases matching explicit naming in Tier 1 design
    out["min_3d_psa"] = out["3d_psa_min"]
    out["min_hbd_exposed"] = out["n_hbd_exposed_min"]

    # Conformational reorganization energies
    e_w_valid = np.where(np.isfinite(e_w), e_w, np.nan)
    e_c_valid = np.where(np.isfinite(e_c), e_c, np.nan)
    if np.any(np.isfinite(e_w_valid)):
        e_w_min = float(np.nanmin(e_w_valid))
        idx_min_psa_w = int(np.argmin(obs_w["3d_psa"]))
        e_w_at_min_psa = float(e_w_valid[idx_min_psa_w])
        out["delta_e_reorg_min_psa"] = max(
            0.0, (e_w_at_min_psa - e_w_min) if math.isfinite(e_w_at_min_psa) else 0.0
        )
        out["delta_e_reorg_boltz"] = float(
            np.sum(w_chcl3 * np.nan_to_num(e_w_valid, nan=e_w_min))
            - np.sum(w_water * np.nan_to_num(e_w_valid, nan=e_w_min))
        )
    else:
        out["delta_e_reorg_min_psa"] = 0.0
        out["delta_e_reorg_boltz"] = 0.0

    if e_v is not None and np.any(np.isfinite(e_v)):
        e_v_min = float(np.nanmin(e_v))
        idx_min_psa_c = int(np.argmin(obs_c["3d_psa"]))
        e_v_at_min_psa = float(e_v[idx_min_psa_c])
        out["delta_e_reorg_min_psa_vac"] = max(
            0.0, (e_v_at_min_psa - e_v_min) if math.isfinite(e_v_at_min_psa) else 0.0
        )
    elif np.any(np.isfinite(e_c_valid)):
        e_c_min = float(np.nanmin(e_c_valid))
        idx_min_psa_c = int(np.argmin(obs_c["3d_psa"]))
        e_c_at_min_psa = float(e_c_valid[idx_min_psa_c])
        out["delta_e_reorg_min_psa_vac"] = max(
            0.0, (e_c_at_min_psa - e_c_min) if math.isfinite(e_c_at_min_psa) else 0.0
        )
    else:
        out["delta_e_reorg_min_psa_vac"] = 0.0

    if np.any(np.isfinite(e_w_valid)) and np.any(np.isfinite(e_c_valid)):
        out["delta_e_env_boltz"] = float(
            np.sum(w_chcl3 * np.nan_to_num(e_c_valid, nan=0.0))
            - np.sum(w_water * np.nan_to_num(e_w_valid, nan=0.0))
        )
    else:
        out["delta_e_env_boltz"] = 0.0

    # Conformational entropy & effective number of states
    w_w_nz = w_water[w_water > 0.0]
    w_c_nz = w_chcl3[w_chcl3 > 0.0]
    out["conf_entropy_water"] = float(-np.sum(w_w_nz * np.log(w_w_nz))) if w_w_nz.size > 0 else 0.0
    out["conf_entropy_chcl3"] = float(-np.sum(w_c_nz * np.log(w_c_nz))) if w_c_nz.size > 0 else 0.0
    out["n_eff_confs_water"] = float(1.0 / max(float(np.sum(w_water * w_water)), 1e-12))
    out["n_eff_confs_chcl3"] = float(1.0 / max(float(np.sum(w_chcl3 * w_chcl3)), 1e-12))

    # Structural flexibility & ensemble metadata
    out["ensemble_rmsd_mean"] = _mean_pairwise_kabsch_rmsd(coords_w, topo.heavy_indices)
    out["n_confs_actual"] = float(k_confs)
    out["n_hbd_total"] = float(topo.n_hbd_total)
    out["ph74_charge"] = float(ph74_charge)

    # Final safety guard against any NaN / Inf
    for key, val in list(out.items()):
        if not math.isfinite(val):
            out[key] = 0.0

    return out


__all__ = [
    "BONDI_RADII",
    "compute_conformer_3d_descriptors",
    "extract_tier1_descriptors",
]
