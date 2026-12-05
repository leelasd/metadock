"""
Anisotropic 3-Zone Implicit Lipid Bilayer (IMM1/PPM-Style) Slab Model.

Models the free-energy profile ``Delta G(z)`` of a macrocycle conformer ensemble
translocating across an anisotropic lipid bilayer along the membrane normal ``z``:
  - Hydrocarbon core: ``|z| <= 10 A`` (favorable hydrophobic transfer, strong polar desolvation)
  - Polar headgroup interface: ``10 < |z| <= 15 A`` (amphiphilic trapping zone)
  - Bulk aqueous phase: ``|z| > 15 A`` (reference ``Delta G = 0``)

For each conformer, computes per-atom SASA via FreeSASA (Bondi radii), pairs it
with Eisenberg-McLachlan / Wimley-White atomic transfer coefficients and AIMNet2
``|q_i^QM|`` desolvation penalties, and optimizes 3D rigid-body orientation over a
uniform Fibonacci sphere grid in vectorized NumPy (< 5 ms/conformer).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from .descriptors_3d import BONDI_RADII, KB_KCAL_MOL_K, _get_freesasa


# Default z-grid (Angstroms from bilayer center) spanning core -> interface -> water
DEFAULT_Z_GRID_A: Tuple[float, ...] = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 20.0, 25.0)
_Z_CORE_A: float = 10.0
_Z_HEAD_A: float = 15.0
_LAMBDA_Z_A: float = 1.0

# Atomic transfer solvation densities (kcal / (mol * A^2), water -> zone)
_SIGMA_CORE_ALIPH_C = -0.028
_SIGMA_CORE_AROM_C = -0.020
_SIGMA_CORE_HALOGEN_HEAVY = -0.022
_SIGMA_CORE_FLUORINE = -0.012
_SIGMA_CORE_POLAR_HEAVY = 0.065
_SIGMA_CORE_POLAR_H = 0.095
_SIGMA_CORE_APOLAR_S = -0.010

_SIGMA_HEAD_ALIPH_C = -0.012
_SIGMA_HEAD_AROM_C = -0.009
_SIGMA_HEAD_HALOGEN = -0.008
_SIGMA_HEAD_POLAR_HEAVY = 0.008
_SIGMA_HEAD_POLAR_H = 0.014

# Charge-dependent Born / dipole desolvation prefactors (kcal / (mol * e^2))
_KQ_CORE = 8.0
_KQ_HEAD = 1.0

_SPHERE_CACHE: Dict[int, np.ndarray] = {}


@dataclass
class MembraneSlabResult:
    """Outputs of the anisotropic 3-zone lipid bilayer translocation calculation."""

    z_grid_A: np.ndarray
    dG_profile_water_confs: np.ndarray
    dG_profile_membrane_confs: np.ndarray
    features: Dict[str, float] = field(default_factory=dict)
    eval_time_s: float = 0.0
    slab_ok: bool = True


def _fibonacci_sphere(n_orient: int) -> np.ndarray:
    """Return deterministic full-sphere Fibonacci unit normals, shape ``(M, 3)``."""
    m = max(8, int(n_orient))
    cached = _SPHERE_CACHE.get(m)
    if cached is not None:
        return cached
    idx = np.arange(m, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / float(m))
    theta = math.pi * (3.0 - math.sqrt(5.0)) * idx
    dirs = np.stack(
        [
            np.sin(phi) * np.cos(theta),
            np.sin(phi) * np.sin(theta),
            np.cos(phi),
        ],
        axis=1,
    )
    _SPHERE_CACHE[m] = dirs
    return dirs


def _boltzmann_weights(energies_kcal: Optional[np.ndarray], n_confs: int, temperature_k: float) -> np.ndarray:
    """Compute stable Boltzmann weights or uniform fallback."""
    if energies_kcal is None:
        return np.full(n_confs, 1.0 / float(max(1, n_confs)), dtype=np.float64)
    e = np.asarray(energies_kcal, dtype=np.float64).reshape(-1)
    if e.size != n_confs or not np.all(np.isfinite(e)):
        return np.full(n_confs, 1.0 / float(max(1, n_confs)), dtype=np.float64)
    kt = max(KB_KCAL_MOL_K * float(temperature_k), 1e-8)
    shifted = np.clip(e - float(np.min(e)), 0.0, 500.0)
    w = np.exp(-shifted / kt)
    s = float(np.sum(w))
    return (w / s) if (s > 0.0 and np.isfinite(s)) else np.full(n_confs, 1.0 / float(n_confs), dtype=np.float64)


def _resolve_charges(mol: Chem.Mol, charges: Optional[np.ndarray]) -> np.ndarray:
    """Resolve atomic charges `(N,)` or `(K, N)` with MMFF94/Gasteiger fallback."""
    n_atoms = mol.GetNumAtoms()
    if charges is not None:
        arr = np.asarray(charges, dtype=np.float64)
        if arr.ndim == 1 and arr.shape[0] == n_atoms and np.all(np.isfinite(arr)):
            return arr
        if arr.ndim == 2 and arr.shape[1] == n_atoms and np.all(np.isfinite(arr)):
            return arr

    mp = AllChem.MMFFGetMoleculeProperties(mol)
    if mp is not None:
        return np.array([float(mp.GetMMFFPartialCharge(i)) for i in range(n_atoms)], dtype=np.float64)

    mol_copy = Chem.Mol(mol)
    try:
        AllChem.ComputeGasteigerCharges(mol_copy)
        out = np.zeros(n_atoms, dtype=np.float64)
        for i, atom in enumerate(mol_copy.GetAtoms()):
            q = float(atom.GetProp("_GasteigerCharge")) if atom.HasProp("_GasteigerCharge") else 0.0
            out[i] = q if math.isfinite(q) else float(atom.GetFormalCharge())
        return out
    except Exception:
        return np.array([float(a.GetFormalCharge()) for a in mol_copy.GetAtoms()], dtype=np.float64)


def _atom_slab_parameters(mol: Chem.Mol) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute Bondi radii, polar masks, and per-area core/head transfer parameters."""
    n_atoms = mol.GetNumAtoms()
    pt = Chem.GetPeriodicTable()
    radii = np.zeros(n_atoms, dtype=np.float64)
    sigma_core = np.zeros(n_atoms, dtype=np.float64)
    sigma_head = np.zeros(n_atoms, dtype=np.float64)
    polar_mask = np.zeros(n_atoms, dtype=bool)
    heavy_mask = np.zeros(n_atoms, dtype=bool)

    for idx, atom in enumerate(mol.GetAtoms()):
        z = atom.GetAtomicNum()
        r = BONDI_RADII.get(z, float(pt.GetRvdw(z)))
        radii[idx] = r
        if z > 1:
            heavy_mask[idx] = True

        if z in (7, 8, 15):
            polar_mask[idx] = True
            sigma_core[idx] = _SIGMA_CORE_POLAR_HEAVY
            sigma_head[idx] = _SIGMA_HEAD_POLAR_HEAVY
        elif z == 16:
            # S with bonded O/N is polar; thioether/thiophene S is mildly apolar
            has_polar_nb = any(nb.GetAtomicNum() in (7, 8) for nb in atom.GetNeighbors())
            if has_polar_nb:
                polar_mask[idx] = True
                sigma_core[idx] = _SIGMA_CORE_POLAR_HEAVY
                sigma_head[idx] = _SIGMA_HEAD_POLAR_HEAVY
            else:
                sigma_core[idx] = _SIGMA_CORE_APOLAR_S
                sigma_head[idx] = 0.4 * _SIGMA_CORE_APOLAR_S
        elif z == 6:
            if atom.GetIsAromatic():
                sigma_core[idx] = _SIGMA_CORE_AROM_C
                sigma_head[idx] = _SIGMA_HEAD_AROM_C
            else:
                sigma_core[idx] = _SIGMA_CORE_ALIPH_C
                sigma_head[idx] = _SIGMA_HEAD_ALIPH_C
        elif z == 9:
            sigma_core[idx] = _SIGMA_CORE_FLUORINE
            sigma_head[idx] = _SIGMA_HEAD_HALOGEN
        elif z in (17, 35, 53):
            sigma_core[idx] = _SIGMA_CORE_HALOGEN_HEAVY
            sigma_head[idx] = _SIGMA_HEAD_HALOGEN
        elif z == 1:
            nbs = atom.GetNeighbors()
            if nbs and nbs[0].GetAtomicNum() in (7, 8, 16):
                polar_mask[idx] = True
                sigma_core[idx] = _SIGMA_CORE_POLAR_H
                sigma_head[idx] = _SIGMA_HEAD_POLAR_H
            elif nbs and nbs[0].GetIsAromatic():
                sigma_core[idx] = _SIGMA_CORE_AROM_C
                sigma_head[idx] = _SIGMA_HEAD_AROM_C
            else:
                sigma_core[idx] = _SIGMA_CORE_ALIPH_C
                sigma_head[idx] = _SIGMA_HEAD_ALIPH_C
        else:
            sigma_core[idx] = _SIGMA_CORE_ALIPH_C
            sigma_head[idx] = _SIGMA_HEAD_ALIPH_C

    # Reference max exposed surface area per atom for fractional charge exposure
    ref_area = np.maximum(4.0 * math.pi * ((radii + 1.4) ** 2) * 0.35, 1.0)
    return radii, sigma_core, sigma_head, polar_mask, heavy_mask, ref_area


def _compute_per_atom_sasa(coords_A: np.ndarray, radii_list: Sequence[float]) -> np.ndarray:
    """Compute per-atom SASA (A^2) via FreeSASA using precomputed Bondi radii."""
    fs = _get_freesasa()
    n_atoms = coords_A.shape[0]
    struct = fs.Structure()
    for i in range(n_atoms):
        x, y, z = float(coords_A[i, 0]), float(coords_A[i, 1]), float(coords_A[i, 2])
        struct.addAtom(f"A{i}", "LIG", 1, "A", x, y, z)
    struct.setRadii(list(radii_list))
    res = fs.calc(struct)
    return np.array([float(res.atomArea(i)) for i in range(n_atoms)], dtype=np.float64)


def _evaluate_conformer_slab(
    coords_A: np.ndarray,
    charges_i: np.ndarray,
    radii_list: Sequence[float],
    sigma_core: np.ndarray,
    sigma_head: np.ndarray,
    polar_mask: np.ndarray,
    heavy_mask: np.ndarray,
    ref_area: np.ndarray,
    z_grid: np.ndarray,
    orient_dirs: np.ndarray,
    temperature_k: float,
) -> Tuple[np.ndarray, float, float, float]:
    """Evaluate 3-zone membrane z-profile, optimal interface tilt, and center polar exposure.

    Returns:
        dG_z: shape ``(len(z_grid),)`` free energy relative to water (kcal/mol)
        opt_tilt_deg: angle (0..90 deg) between principal axis and membrane normal at z=12 A
        polar_exp_frac: fraction of polar SASA inside ``|z| <= 10 A`` at optimal z=0 orientation
        polar_sasa_in_core: polar SASA (A^2) inside ``|z| <= 10 A`` at optimal z=0 orientation
    """
    sasa = _compute_per_atom_sasa(coords_A, radii_list)
    exp_frac = np.clip(sasa / ref_area, 0.0, 1.0)
    q_sq = charges_i ** 2
    # SASA transfer + charge-dependent Born desolvation penalty
    dg_core_atom = sasa * sigma_core + _KQ_CORE * q_sq * (0.20 + 0.80 * exp_frac)
    dg_head_atom = sasa * sigma_head + _KQ_HEAD * q_sq * (0.20 + 0.80 * exp_frac)

    # Center coordinates at geometric centroid
    xyz = coords_A - np.mean(coords_A, axis=0, keepdims=True)
    # Projected z-coordinates for all M orientations: (N, M)
    z_rot = xyz @ orient_dirs.T
    # Shift by z_grid: (N, M, Z)
    abs_z = np.abs(z_rot[:, :, None] + z_grid[None, None, :])

    # Smooth sigmoidal 3-zone membrane profile
    f_core = 1.0 / (1.0 + np.exp(np.clip((abs_z - _Z_CORE_A) / _LAMBDA_Z_A, -40.0, 40.0)))
    f_water = 1.0 / (1.0 + np.exp(np.clip((_Z_HEAD_A - abs_z) / _LAMBDA_Z_A, -40.0, 40.0)))
    f_head = np.clip(1.0 - f_core - f_water, 0.0, 1.0)

    # Sum over atoms -> (M, Z)
    dg_mz = np.tensordot(dg_core_atom, f_core, axes=(0, 0)) + np.tensordot(
        dg_head_atom, f_head, axes=(0, 0)
    )

    # Orientation free energy F(z) = -kT ln(mean_m exp(-dG(m,z)/kT))
    kt = max(KB_KCAL_MOL_K * float(temperature_k), 1e-8)
    min_mz = np.min(dg_mz, axis=0, keepdims=True)
    shifted = np.clip((dg_mz - min_mz) / kt, 0.0, 500.0)
    mean_exp = np.mean(np.exp(-shifted), axis=0)
    dG_z = min_mz[0] - kt * np.log(np.maximum(mean_exp, 1e-300))

    # Optimal interface tilt at z closest to 12 A
    z_iface_idx = int(np.argmin(np.abs(z_grid - 12.0)))
    m_best_iface = int(np.argmin(dg_mz[:, z_iface_idx]))
    n_iface = orient_dirs[m_best_iface]
    xyz_heavy = xyz[heavy_mask] if np.any(heavy_mask) else xyz
    cov = (xyz_heavy.T @ xyz_heavy) / float(max(1, xyz_heavy.shape[0]))
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal_axis = eigvecs[:, -1]
    cos_tilt = abs(float(np.dot(principal_axis, n_iface)))
    opt_tilt_deg = float(math.degrees(math.acos(min(1.0, max(0.0, cos_tilt)))))

    # Polar exposure inside deep hydrocarbon core (|z| <= 5 A) at z=0, and
    # polar SASA dipping into core (|z| <= 10 A) at the optimal z=12 A interface pose
    z0_idx = int(np.argmin(np.abs(z_grid - 0.0)))
    m_best_center = int(np.argmin(dg_mz[:, z0_idx]))
    z_center_atoms = np.abs(z_rot[:, m_best_center] + z_grid[z0_idx])
    in_deep_core = z_center_atoms <= 5.0

    z_iface_atoms = np.abs(z_rot[:, m_best_iface] + z_grid[z_iface_idx])
    in_core_at_iface = z_iface_atoms <= _Z_CORE_A

    polar_sasa_tot = float(np.sum(sasa[polar_mask]))
    polar_sasa_in_core = float(np.sum(sasa[polar_mask & in_core_at_iface]))
    polar_exp_frac = (
        float(np.sum(sasa[polar_mask & in_deep_core]) / polar_sasa_tot)
        if polar_sasa_tot > 1e-8
        else 0.0
    )

    return dG_z, opt_tilt_deg, polar_exp_frac, polar_sasa_in_core


def empty_slab_feature_dict() -> Dict[str, float]:
    """Return canonical NaN-safe feature dictionary for the membrane slab module."""
    keys = [
        "slab_dG_center",
        "slab_dG_interface",
        "slab_dG_transloc_barrier",
        "slab_dG_desorption_barrier",
        "slab_dG_eff_perm_proxy",
        "slab_optimal_tilt_deg",
        "slab_polar_exposure_at_center",
        "slab_polar_sasa_in_core_A2",
        "slab_z_opt_interface",
        "slab_dG_center_min_conf",
        "slab_dG_transloc_min_conf",
        "slab_chameleonic_barrier_gain",
        "slab_chameleonic_center_gain",
        "slab_eval_time_s",
        "slab_ok",
    ]
    out = {k: float("nan") for k in keys}
    out["slab_ok"] = 0.0
    out["slab_eval_time_s"] = 0.0
    return out


def extract_membrane_slab_features(
    mol: Chem.Mol,
    coords_water_A: np.ndarray,
    coords_membrane_A: Optional[np.ndarray] = None,
    energies_water: Optional[np.ndarray] = None,
    energies_membrane: Optional[np.ndarray] = None,
    charges_water: Optional[np.ndarray] = None,
    charges_membrane: Optional[np.ndarray] = None,
    z_grid_A: Sequence[float] = DEFAULT_Z_GRID_A,
    n_orientations: int = 64,
    temperature_k: float = 300.0,
) -> MembraneSlabResult:
    """Compute anisotropic 3-zone lipid-bilayer z-profile descriptors for a conformer ensemble."""
    t0 = time.perf_counter()
    c_wat = np.asarray(coords_water_A, dtype=np.float64)
    if c_wat.ndim == 2:
        c_wat = c_wat[None, :, :]
    n_atoms = mol.GetNumAtoms()
    z_grid = np.asarray(z_grid_A, dtype=np.float64)

    if c_wat.size == 0 or c_wat.shape[1] != n_atoms:
        return MembraneSlabResult(
            z_grid_A=z_grid,
            dG_profile_water_confs=np.empty((0, z_grid.size), dtype=np.float64),
            dG_profile_membrane_confs=np.empty((0, z_grid.size), dtype=np.float64),
            features=empty_slab_feature_dict(),
            eval_time_s=float(time.perf_counter() - t0),
            slab_ok=False,
        )

    radii, sigma_core, sigma_head, polar_mask, heavy_mask, ref_area = _atom_slab_parameters(mol)
    radii_list = radii.tolist()
    orient_dirs = _fibonacci_sphere(n_orientations)

    q_wat_arr = _resolve_charges(mol, charges_water)
    if q_wat_arr.ndim == 1:
        q_wat_arr = np.broadcast_to(q_wat_arr[None, :], (c_wat.shape[0], n_atoms))

    k_w = c_wat.shape[0]
    w_wat = _boltzmann_weights(energies_water, k_w, temperature_k)

    def _run_ensemble(coords_ens: np.ndarray, q_ens: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        k_e = coords_ens.shape[0]
        prof = np.empty((k_e, z_grid.size), dtype=np.float64)
        tilts = np.empty(k_e, dtype=np.float64)
        p_exp = np.empty(k_e, dtype=np.float64)
        p_core_area = np.empty(k_e, dtype=np.float64)
        for k in range(k_e):
            dg_z, tilt_deg, pol_frac, pol_area = _evaluate_conformer_slab(
                coords_ens[k],
                q_ens[k],
                radii_list,
                sigma_core,
                sigma_head,
                polar_mask,
                heavy_mask,
                ref_area,
                z_grid,
                orient_dirs,
                temperature_k,
            )
            prof[k] = dg_z
            tilts[k] = tilt_deg
            p_exp[k] = pol_frac
            p_core_area[k] = pol_area
        return prof, tilts, p_exp, p_core_area

    prof_w, tilts_w, pexp_w, parea_w = _run_ensemble(c_wat, q_wat_arr)

    if coords_membrane_A is not None:
        c_mem = np.asarray(coords_membrane_A, dtype=np.float64)
        if c_mem.ndim == 2:
            c_mem = c_mem[None, :, :]
        q_mem_arr = _resolve_charges(mol, charges_membrane if charges_membrane is not None else charges_water)
        if q_mem_arr.ndim == 1:
            q_mem_arr = np.broadcast_to(q_mem_arr[None, :], (c_mem.shape[0], n_atoms))
        k_m = c_mem.shape[0]
        w_mem = _boltzmann_weights(energies_membrane, k_m, temperature_k)
        prof_m, tilts_m, pexp_m, parea_m = _run_ensemble(c_mem, q_mem_arr)
    else:
        w_mem = _boltzmann_weights(energies_membrane if energies_membrane is not None else energies_water, k_w, temperature_k)
        prof_m, tilts_m, pexp_m, parea_m = prof_w, tilts_w, pexp_w, parea_w

    # Reference water energy is the outermost z plane (>= 20 A)
    water_idx = int(np.argmax(z_grid))
    center_idx = int(np.argmin(np.abs(z_grid - 0.0)))
    iface_mask = (z_grid >= 8.0) & (z_grid <= 16.0)
    core_barrier_mask = (z_grid >= 0.0) & (z_grid <= 12.0)
    ext_ref_mask = z_grid >= 10.0

    # Relative to bulk water for each conformer
    rel_w = prof_w - prof_w[:, water_idx : water_idx + 1]
    rel_m = prof_m - prof_m[:, water_idx : water_idx + 1]

    def _summarize(rel_prof: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        dg_center = rel_prof[:, center_idx]
        dg_iface = np.min(rel_prof[:, iface_mask], axis=1)
        z_opt_iface = z_grid[iface_mask][np.argmin(rel_prof[:, iface_mask], axis=1)]
        dg_transloc = np.max(rel_prof[:, core_barrier_mask], axis=1) - np.min(
            rel_prof[:, ext_ref_mask], axis=1
        )
        # Trapping/desorption barrier to exit global bilayer minimum into water
        dg_desorb = -np.min(rel_prof, axis=1)
        return dg_center, dg_iface, z_opt_iface, dg_transloc, dg_desorb

    c_w, if_w, zi_w, tr_w, des_w = _summarize(rel_w)
    c_m, if_m, zi_m, tr_m, des_m = _summarize(rel_m)

    # Membrane-state averages represent bilayer partitioning; water-state averages are baseline
    dG_center = float(np.dot(w_mem, c_m))
    dG_interface = float(np.dot(w_mem, if_m))
    dG_transloc = float(np.dot(w_mem, tr_m))
    dG_desorb = float(np.dot(w_mem, des_m))
    z_opt_iface = float(np.dot(w_mem, zi_m))
    opt_tilt = float(np.dot(w_mem, tilts_m))
    polar_exp = float(np.dot(w_mem, pexp_m))
    polar_area = float(np.dot(w_mem, parea_m))

    # Effective solubility-diffusion permeability proxy across conformers:
    # F_core - F_water combining intrinsic conformational free energy + slab center transfer
    kt = max(KB_KCAL_MOL_K * float(temperature_k), 1e-8)
    e_mem_arr = (
        np.zeros(prof_m.shape[0], dtype=np.float64)
        if energies_membrane is None
        else np.asarray(energies_membrane, dtype=np.float64) - float(np.min(energies_membrane))
    )
    e_wat_arr = (
        np.zeros(prof_w.shape[0], dtype=np.float64)
        if energies_water is None
        else np.asarray(energies_water, dtype=np.float64) - float(np.min(energies_water))
    )
    e_eff_core = e_mem_arr + tr_m
    f_eff_core = float(np.min(e_eff_core) - kt * np.log(np.sum(np.exp(-np.clip(e_eff_core - np.min(e_eff_core), 0.0, 500.0) / kt))))
    f_eff_wat = float(np.min(e_wat_arr) - kt * np.log(np.sum(np.exp(-np.clip(e_wat_arr - np.min(e_wat_arr), 0.0, 500.0) / kt))))
    dG_eff_perm_proxy = float(f_eff_core - f_eff_wat)

    # Chameleonic slab gain: reduction in barrier (water-relaxed vs membrane-relaxed)
    cham_barrier_gain = float(np.dot(w_wat, tr_w) - dG_transloc)
    cham_center_gain = float(np.dot(w_wat, c_w) - dG_center)

    eval_time = float(time.perf_counter() - t0)
    feats: Dict[str, float] = {
        "slab_dG_center": dG_center,
        "slab_dG_interface": dG_interface,
        "slab_dG_transloc_barrier": dG_transloc,
        "slab_dG_desorption_barrier": dG_desorb,
        "slab_dG_eff_perm_proxy": dG_eff_perm_proxy,
        "slab_optimal_tilt_deg": opt_tilt,
        "slab_polar_exposure_at_center": polar_exp,
        "slab_polar_sasa_in_core_A2": polar_area,
        "slab_z_opt_interface": z_opt_iface,
        "slab_dG_center_min_conf": float(np.min(c_m)),
        "slab_dG_transloc_min_conf": float(np.min(tr_m)),
        "slab_chameleonic_barrier_gain": cham_barrier_gain,
        "slab_chameleonic_center_gain": cham_center_gain,
        "slab_eval_time_s": eval_time,
        "slab_ok": 1.0,
    }
    return MembraneSlabResult(
        z_grid_A=z_grid,
        dG_profile_water_confs=rel_w,
        dG_profile_membrane_confs=rel_m,
        features=feats,
        eval_time_s=eval_time,
        slab_ok=True,
    )


def extract_membrane_slab_feature_dict(
    mol: Chem.Mol,
    coords_water_A: np.ndarray,
    coords_membrane_A: Optional[np.ndarray] = None,
    energies_water: Optional[np.ndarray] = None,
    energies_membrane: Optional[np.ndarray] = None,
    charges_water: Optional[np.ndarray] = None,
    charges_membrane: Optional[np.ndarray] = None,
    z_grid_A: Sequence[float] = DEFAULT_Z_GRID_A,
    n_orientations: int = 64,
    temperature_k: float = 300.0,
) -> Dict[str, float]:
    """Convenience wrapper returning the flat membrane slab feature dictionary."""
    return extract_membrane_slab_features(
        mol=mol,
        coords_water_A=coords_water_A,
        coords_membrane_A=coords_membrane_A,
        energies_water=energies_water,
        energies_membrane=energies_membrane,
        charges_water=charges_water,
        charges_membrane=charges_membrane,
        z_grid_A=z_grid_A,
        n_orientations=n_orientations,
        temperature_k=temperature_k,
    ).features
