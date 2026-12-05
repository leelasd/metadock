"""
Tier 2 OpenMM OBC2 Dielectric-Switching & Solvent Relaxation Engine.

Builds a self-contained OpenMM CPU-platform system for an isolated macrocycle
using MMFF94-derived valence + nonbonded parameters (with harmonic/VDW fallback
if MMFF typing is unavailable for an exotic atom) paired with an exact
``CustomGBForce`` OBC2 implicit solvent model (Amber ``igb=5``) supporting
single-Context dielectric switching (``eps_water=78.5`` vs ``eps_membrane=2.0``).

Solving the vacuum-IMHB caveat:
    Evaluates both single-point energies at input geometries AND performs short
    solvent-specific L-BFGS minimization separately in membrane (``eps=2.0``)
    and water (``eps=78.5``), allowing intramolecular hydrogen bonds (IMHBs) to
    close in low-dielectric media and polar groups to re-expose in water.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import openmm as mm
from openmm import unit
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms

from ..core import VDW_PARAMS

_KJ_TO_KCAL = 1.0 / 4.184
_KCAL_TO_KJ = 4.184
_KB_KCAL = 0.00198720425864083
_OBC2_OFFSET_NM = 0.009
_MMFF_BOND_TO_KCAL_A2 = 143.9325

# mbondi2 radii (nm) matching OpenMM's GBSAOBC2Force / Amber igb=5.
_MBONDI2_RADII_NM: Dict[int, float] = {
    1: 0.120,
    6: 0.170,
    7: 0.155,
    8: 0.150,
    9: 0.150,
    14: 0.210,
    15: 0.185,
    16: 0.180,
    17: 0.170,
    35: 0.185,
    53: 0.198,
}

# OBC2 screening parameters (Amber igb=5).
_OBC2_SCREEN: Dict[int, float] = {
    1: 0.85,
    6: 0.72,
    7: 0.79,
    8: 0.85,
    9: 0.88,
    15: 0.86,
    16: 0.96,
}

# Fallback covalent radii (Å) for fallback harmonic bonds if MMFF fails.
_COVALENT_RADII_A: Dict[int, float] = {
    1: 0.31,
    6: 0.76,
    7: 0.71,
    8: 0.66,
    9: 0.57,
    15: 1.07,
    16: 1.05,
    17: 1.02,
    35: 1.20,
    53: 1.39,
}


@dataclass
class OpenMMSolventResult:
    """Thermodynamic and relaxed structural outputs from OpenMM OBC2 switching."""

    coords_water_A: np.ndarray
    coords_membrane_A: np.ndarray
    e_water_sp: np.ndarray
    e_membrane_sp: np.ndarray
    g_solv_water_sp: np.ndarray
    g_solv_membrane_sp: np.ndarray
    e_water_relaxed: np.ndarray
    e_membrane_relaxed: np.ndarray
    g_solv_water_relaxed: np.ndarray
    g_solv_membrane_relaxed: np.ndarray
    e_membrane_relaxed_in_water: np.ndarray
    e_water_relaxed_in_membrane: np.ndarray
    dG_transfer_sp: np.ndarray
    dG_transfer_relaxed: np.ndarray
    relax_rmsd_A: np.ndarray
    features: Dict[str, float] = field(default_factory=dict)
    eval_time_s: float = 0.0


def _boltzmann_weights(energies_kcal: np.ndarray, temperature_k: float = 300.0) -> np.ndarray:
    """Compute numerically stable Boltzmann weights from kcal/mol energies."""
    e = np.asarray(energies_kcal, dtype=np.float64)
    if e.size == 0:
        return np.empty(0, dtype=np.float64)
    kt = max(_KB_KCAL * float(temperature_k), 1e-8)
    shifted = np.clip(e - np.min(e), 0.0, 500.0)
    w = np.exp(-shifted / kt)
    s = float(np.sum(w))
    if s <= 0.0 or not np.isfinite(s):
        return np.full(e.shape, 1.0 / float(len(e)), dtype=np.float64)
    return w / s


def _free_energy_kcal(energies_kcal: np.ndarray, temperature_k: float = 300.0) -> float:
    """Statistical-mechanical free energy F = -kT ln sum exp(-E_i / kT)."""
    e = np.asarray(energies_kcal, dtype=np.float64)
    if e.size == 0:
        return float("nan")
    kt = max(_KB_KCAL * float(temperature_k), 1e-8)
    e_min = float(np.min(e))
    shifted = np.clip(e - e_min, 0.0, 500.0)
    return float(e_min - kt * np.log(np.sum(np.exp(-shifted / kt))))


def _kabsch_rmsd(coords_a: np.ndarray, coords_b: np.ndarray, atom_indices: Sequence[int]) -> float:
    """Compute heavy-atom Kabsch-aligned RMSD in Angstroms."""
    idx = np.asarray(atom_indices, dtype=np.int64)
    if idx.size == 0:
        idx = np.arange(coords_a.shape[0], dtype=np.int64)
    p = np.asarray(coords_a[idx], dtype=np.float64)
    q = np.asarray(coords_b[idx], dtype=np.float64)
    p_c = p - np.mean(p, axis=0, keepdims=True)
    q_c = q - np.mean(q, axis=0, keepdims=True)
    h = p_c.T @ q_c
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0.0:
        vt[-1, :] *= -1.0
        r = vt.T @ u.T
    p_aligned = p_c @ r.T
    diff = p_aligned - q_c
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _resolve_charges(mol: Chem.Mol, charges: Optional[np.ndarray], mp: Any) -> np.ndarray:
    """Return length-N partial charge array, using passed charges or MMFF/Gasteiger fallback."""
    n_atoms = mol.GetNumAtoms()
    if charges is not None:
        arr = np.asarray(charges, dtype=np.float64).reshape(-1)
        if arr.shape[0] == n_atoms and np.all(np.isfinite(arr)):
            return arr.copy()

    out = np.zeros(n_atoms, dtype=np.float64)
    if mp is not None:
        for i in range(n_atoms):
            out[i] = float(mp.GetMMFFPartialCharge(i))
        return out

    mol_copy = Chem.Mol(mol)
    try:
        AllChem.ComputeGasteigerCharges(mol_copy)
        for i, atom in enumerate(mol_copy.GetAtoms()):
            q = float(atom.GetProp("_GasteigerCharge")) if atom.HasProp("_GasteigerCharge") else 0.0
            out[i] = q if math.isfinite(q) else float(atom.GetFormalCharge())
    except Exception:
        for i, atom in enumerate(mol_copy.GetAtoms()):
            out[i] = float(atom.GetFormalCharge())
    return out


class OpenMMSolventEvaluator:
    """Single-Context OpenMM CPU OBC2 evaluator and minimizer for one molecule."""

    def __init__(
        self,
        mol: Chem.Mol,
        charges: Optional[np.ndarray] = None,
        solute_dielectric: float = 1.0,
        default_eps_water: float = 78.5,
    ) -> None:
        if mol.GetNumConformers() == 0:
            raise ValueError("OpenMMSolventEvaluator requires a Chem.Mol with at least one 3D conformer.")

        self.mol = Chem.Mol(mol)
        self.num_atoms = self.mol.GetNumAtoms()
        self.heavy_indices = [a.GetIdx() for a in self.mol.GetAtoms() if a.GetAtomicNum() > 1]
        self.solute_dielectric = float(solute_dielectric)

        mp = AllChem.MMFFGetMoleculeProperties(self.mol)
        self.charges = _resolve_charges(self.mol, charges, mp)
        self.system = self._build_system(mp, default_eps_water)

        cpu_platform = mm.Platform.getPlatformByName("CPU")
        self.integrator = mm.VerletIntegrator(0.001 * unit.picoseconds)
        self.context = mm.Context(self.system, self.integrator, cpu_platform)

    def _build_system(self, mp: Any, default_eps_water: float) -> mm.System:
        system = mm.System()
        conf = self.mol.GetConformer()

        bond_force = mm.HarmonicBondForce()
        bond_force.setForceGroup(1)
        angle_force = mm.HarmonicAngleForce()
        angle_force.setForceGroup(1)
        torsion_force = mm.PeriodicTorsionForce()
        torsion_force.setForceGroup(1)

        nb_force = mm.NonbondedForce()
        nb_force.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
        nb_force.setForceGroup(2)

        gb_force = mm.CustomGBForce()
        gb_force.addPerParticleParameter("charge")
        gb_force.addPerParticleParameter("or")
        gb_force.addPerParticleParameter("sr")
        gb_force.addGlobalParameter("solventDielectric", float(default_eps_water))
        gb_force.addGlobalParameter("soluteDielectric", float(self.solute_dielectric))
        gb_force.addGlobalParameter("saScale", 1.0)

        gb_force.addComputedValue(
            "I",
            "select(step(r+sr2-or1), "
            "0.5*(1/L-1/U+0.25*(r-sr2^2/r)*(1/(U^2)-1/(L^2))+0.5*log(L/U)/r), 0);"
            "U=r+sr2; L=max(or1, D); D=abs(r-sr2)",
            mm.CustomGBForce.ParticlePairNoExclusions,
        )
        gb_force.addComputedValue(
            "B",
            "1/(1/or-tanh(psi-0.8*psi^2+4.85*psi^3)/radius);"
            "psi=I*or; radius=or+0.009",
            mm.CustomGBForce.SingleParticle,
        )
        gb_force.addEnergyTerm(
            "-0.5*138.935485*(1/soluteDielectric-1/solventDielectric)*charge^2/B",
            mm.CustomGBForce.SingleParticle,
        )
        gb_force.addEnergyTerm(
            "saScale*28.3919551*(radius+0.14)^2*(radius/B)^6; radius=or+0.009",
            mm.CustomGBForce.SingleParticle,
        )
        gb_force.addEnergyTerm(
            "-138.935485*(1/soluteDielectric-1/solventDielectric)*charge1*charge2/f;"
            "f=sqrt(r^2+B1*B2*exp(-r^2/(4*B1*B2)))",
            mm.CustomGBForce.ParticlePairNoExclusions,
        )
        gb_force.setForceGroup(3)

        inv_2_16 = 1.0 / (2.0 ** (1.0 / 6.0))
        for i, atom in enumerate(self.mol.GetAtoms()):
            mass = max(float(atom.GetMass()), 1.008)
            system.addParticle(mass)
            q = float(self.charges[i])

            vdw = mp.GetMMFFVdWParams(i, i) if mp is not None else None
            if vdw is not None:
                r_star_a, eps_kcal = float(vdw[0]), float(vdw[1])
                sig_nm = max(0.1 * r_star_a * inv_2_16, 0.1)
                eps_kj = max(eps_kcal * _KCAL_TO_KJ, 0.0)
            else:
                sym = atom.GetSymbol().upper()
                sig_nm, eps_kj = VDW_PARAMS.get(sym, (0.34, 0.40))

            nb_force.addParticle(q, sig_nm, eps_kj)

            z = atom.GetAtomicNum()
            rad_nm = _MBONDI2_RADII_NM.get(z, 0.150)
            if z == 1 and any(n.GetAtomicNum() == 7 for n in atom.GetNeighbors()):
                rad_nm = 0.130
            scr = _OBC2_SCREEN.get(z, 0.80)
            or_nm = max(rad_nm - _OBC2_OFFSET_NM, 0.05)
            gb_force.addParticle([q, or_nm, scr * or_nm])

        bonds_list: List[Tuple[int, int]] = []
        for b in self.mol.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            bonds_list.append((i, j))
            res = mp.GetMMFFBondStretchParams(self.mol, i, j) if mp is not None else None
            if res is not None:
                _, kb, r0_a = res
                k_nm = _MMFF_BOND_TO_KCAL_A2 * _KCAL_TO_KJ * 100.0 * float(kb)
                r0_nm = float(r0_a) * 0.1
            else:
                z1 = self.mol.GetAtomWithIdx(i).GetAtomicNum()
                z2 = self.mol.GetAtomWithIdx(j).GetAtomicNum()
                r0_a = _COVALENT_RADII_A.get(z1, 0.77) + _COVALENT_RADII_A.get(z2, 0.77)
                p1 = np.array(conf.GetAtomPosition(i), dtype=np.float64)
                p2 = np.array(conf.GetAtomPosition(j), dtype=np.float64)
                d_a = float(np.linalg.norm(p1 - p2))
                r0_nm = (d_a if 0.7 < d_a < 2.5 else r0_a) * 0.1
                k_nm = 250000.0
            bond_force.addBond(i, j, r0_nm, k_nm)

        for atom in self.mol.GetAtoms():
            j = atom.GetIdx()
            nbrs = [n.GetIdx() for n in atom.GetNeighbors()]
            for u in range(len(nbrs)):
                for v in range(u + 1, len(nbrs)):
                    i, k = nbrs[u], nbrs[v]
                    res = mp.GetMMFFAngleBendParams(self.mol, i, j, k) if mp is not None else None
                    if res is not None:
                        _, ka, th0_deg = res
                        k_rad = _MMFF_BOND_TO_KCAL_A2 * _KCAL_TO_KJ * float(ka)
                        th0_rad = math.radians(float(th0_deg))
                    else:
                        th0_rad = float(rdMolTransforms.GetAngleRad(conf, i, j, k))
                        k_rad = 500.0
                    angle_force.addAngle(i, j, k, th0_rad, k_rad)

            # Maintain planarity on trivalent sp2 / aromatic centers.
            if len(nbrs) == 3 and (atom.GetIsAromatic() or atom.GetHybridization() == Chem.HybridizationType.SP2):
                i, k, l = nbrs
                phi0 = float(rdMolTransforms.GetDihedralRad(conf, i, j, k, l))
                torsion_force.addTorsion(i, j, k, l, 2, 2.0 * phi0 - math.pi, 100.0)

        seen_torsions = set()
        for b in self.mol.GetBonds():
            j, k = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            for n1 in self.mol.GetAtomWithIdx(j).GetNeighbors():
                i = n1.GetIdx()
                if i == k:
                    continue
                for n2 in self.mol.GetAtomWithIdx(k).GetNeighbors():
                    l = n2.GetIdx()
                    if l == j or l == i:
                        continue
                    key = (i, j, k, l) if i < l else (l, k, j, i)
                    if key in seen_torsions:
                        continue
                    seen_torsions.add(key)
                    res = mp.GetMMFFTorsionParams(self.mol, i, j, k, l) if mp is not None else None
                    if res is not None:
                        _, v1, v2, v3 = res
                        if abs(v1) > 1e-8:
                            torsion_force.addTorsion(
                                i, j, k, l, 1, 0.0 if v1 >= 0.0 else math.pi, 0.5 * abs(float(v1)) * _KCAL_TO_KJ
                            )
                        if abs(v2) > 1e-8:
                            torsion_force.addTorsion(
                                i, j, k, l, 2, math.pi if v2 >= 0.0 else 0.0, 0.5 * abs(float(v2)) * _KCAL_TO_KJ
                            )
                        if abs(v3) > 1e-8:
                            torsion_force.addTorsion(
                                i, j, k, l, 3, 0.0 if v3 >= 0.0 else math.pi, 0.5 * abs(float(v3)) * _KCAL_TO_KJ
                            )

        nb_force.createExceptionsFromBonds(bonds_list, 0.75, 1.0)
        system.addForce(bond_force)
        system.addForce(angle_force)
        system.addForce(torsion_force)
        system.addForce(nb_force)
        system.addForce(gb_force)
        return system

    def _set_dielectric(self, eps: float, sa_scale: float) -> None:
        self.context.setParameter("solventDielectric", float(eps))
        self.context.setParameter("saScale", float(sa_scale))

    def _get_energies_kcal(self) -> Tuple[float, float]:
        e_tot = (
            self.context.getState(getEnergy=True)
            .getPotentialEnergy()
            .value_in_unit(unit.kilojoules_per_mole)
            * _KJ_TO_KCAL
        )
        g_solv = (
            self.context.getState(getEnergy=True, groups={3})
            .getPotentialEnergy()
            .value_in_unit(unit.kilojoules_per_mole)
            * _KJ_TO_KCAL
        )
        return float(e_tot), float(g_solv)

    def evaluate_single_point(
        self,
        coords_A: np.ndarray,
        eps: float,
        sa_scale: Optional[float] = None,
    ) -> Tuple[float, float]:
        """Evaluate (E_total, G_solv) in kcal/mol at coordinates (N, 3) in Angstroms."""
        if sa_scale is None:
            sa_scale = 1.0 if eps > 10.0 else 0.0
        pos_nm = np.asarray(coords_A, dtype=np.float64) * 0.1
        self.context.setPositions(pos_nm)
        self._set_dielectric(eps, sa_scale)
        return self._get_energies_kcal()

    def minimize_single(
        self,
        coords_A: np.ndarray,
        eps: float,
        sa_scale: Optional[float] = None,
        max_iters: int = 50,
        tolerance_kj_nm: float = 1.0,
    ) -> Tuple[np.ndarray, float, float]:
        """Minimize a single conformer in the specified dielectric; returns (coords_A, E_total, G_solv)."""
        if sa_scale is None:
            sa_scale = 1.0 if eps > 10.0 else 0.0
        pos_nm = np.asarray(coords_A, dtype=np.float64) * 0.1
        self.context.setPositions(pos_nm)
        self._set_dielectric(eps, sa_scale)
        if max_iters > 0:
            mm.LocalEnergyMinimizer.minimize(
                self.context,
                float(tolerance_kj_nm) * unit.kilojoules_per_mole / unit.nanometer,
                int(max_iters),
            )
        state = self.context.getState(getPositions=True, getEnergy=True)
        min_coords_A = state.getPositions(asNumpy=True).value_in_unit(unit.angstroms).astype(np.float64)
        e_tot = float(state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole) * _KJ_TO_KCAL)
        g_solv = float(
            self.context.getState(getEnergy=True, groups={3})
            .getPotentialEnergy()
            .value_in_unit(unit.kilojoules_per_mole)
            * _KJ_TO_KCAL
        )
        return min_coords_A, e_tot, g_solv


def evaluate_and_relax_solvent_ensemble(
    mol: Chem.Mol,
    coords_A: np.ndarray,
    charges: Optional[np.ndarray] = None,
    relax_steps: int = 50,
    eps_water: float = 78.5,
    eps_membrane: float = 2.0,
    temperature_k: float = 300.0,
    ph74_mol: Optional[Chem.Mol] = None,
    ph74_coords_A: Optional[np.ndarray] = None,
    ph74_charges: Optional[np.ndarray] = None,
) -> OpenMMSolventResult:
    """Evaluate single-point and solvent-relaxed OBC2 thermodynamics for K conformers.

    Parameters
    ----------
    mol : Chem.Mol
        Explicit-hydrogen molecule with at least one 3D conformer.
    coords_A : np.ndarray
        Coordinate ensemble of shape ``(K, N_atoms, 3)`` in Angstroms (float64).
    charges : Optional[np.ndarray]
        Partial charges of shape ``(N_atoms,)``. Falls back to MMFF94/Gasteiger if None.
    relax_steps : int
        Number of OpenMM L-BFGS minimization steps separately in water and membrane.
    eps_water : float
        Aqueous solvent dielectric (default 78.5).
    eps_membrane : float
        Membrane/chloroform interior dielectric (default 2.0).
    temperature_k : float
        Temperature in Kelvin for Boltzmann weighting (default 300.0).
    ph74_mol, ph74_coords_A, ph74_charges : optional
        Protonated pH 7.4 species to compute charged-vs-neutral transfer penalties.
    """
    t0 = time.perf_counter()
    c_arr = np.asarray(coords_A, dtype=np.float64)
    if c_arr.ndim == 2:
        c_arr = c_arr[None, :, :]
    if c_arr.ndim != 3 or c_arr.shape[1] != mol.GetNumAtoms() or c_arr.shape[2] != 3:
        raise ValueError(
            f"Expected coords_A shape (K, {mol.GetNumAtoms()}, 3), got {c_arr.shape}."
        )

    k_confs, n_atoms, _ = c_arr.shape
    evaluator = OpenMMSolventEvaluator(mol, charges=charges, default_eps_water=eps_water)

    coords_water_A = np.empty((k_confs, n_atoms, 3), dtype=np.float64)
    coords_membrane_A = np.empty((k_confs, n_atoms, 3), dtype=np.float64)

    e_water_sp = np.empty(k_confs, dtype=np.float64)
    e_membrane_sp = np.empty(k_confs, dtype=np.float64)
    g_solv_water_sp = np.empty(k_confs, dtype=np.float64)
    g_solv_membrane_sp = np.empty(k_confs, dtype=np.float64)

    e_water_relaxed = np.empty(k_confs, dtype=np.float64)
    e_membrane_relaxed = np.empty(k_confs, dtype=np.float64)
    g_solv_water_relaxed = np.empty(k_confs, dtype=np.float64)
    g_solv_membrane_relaxed = np.empty(k_confs, dtype=np.float64)

    e_membrane_relaxed_in_water = np.empty(k_confs, dtype=np.float64)
    e_water_relaxed_in_membrane = np.empty(k_confs, dtype=np.float64)
    relax_rmsd_A = np.empty(k_confs, dtype=np.float64)

    for k in range(k_confs):
        c_k = c_arr[k]
        # 1. Single-point evaluation at input geometry in both dielectrics.
        ew_sp, gw_sp = evaluator.evaluate_single_point(c_k, eps=eps_water, sa_scale=1.0)
        evaluator._set_dielectric(eps=eps_membrane, sa_scale=0.0)
        em_sp, gm_sp = evaluator._get_energies_kcal()
        e_water_sp[k] = ew_sp
        g_solv_water_sp[k] = gw_sp
        e_membrane_sp[k] = em_sp
        g_solv_membrane_sp[k] = gm_sp

        # 2. Solvent-specific relaxation in water (eps=78.5).
        cw_rel, ew_rel, gw_rel = evaluator.minimize_single(
            c_k, eps=eps_water, sa_scale=1.0, max_iters=relax_steps
        )
        evaluator._set_dielectric(eps=eps_membrane, sa_scale=0.0)
        ew_in_m, _ = evaluator._get_energies_kcal()

        # 3. Solvent-specific relaxation in membrane (eps=2.0) starting from c_k.
        cm_rel, em_rel, gm_rel = evaluator.minimize_single(
            c_k, eps=eps_membrane, sa_scale=0.0, max_iters=relax_steps
        )
        evaluator._set_dielectric(eps=eps_water, sa_scale=1.0)
        em_in_w, _ = evaluator._get_energies_kcal()

        coords_water_A[k] = cw_rel
        coords_membrane_A[k] = cm_rel
        e_water_relaxed[k] = ew_rel
        g_solv_water_relaxed[k] = gw_rel
        e_membrane_relaxed[k] = em_rel
        g_solv_membrane_relaxed[k] = gm_rel
        e_water_relaxed_in_membrane[k] = ew_in_m
        e_membrane_relaxed_in_water[k] = em_in_w
        relax_rmsd_A[k] = _kabsch_rmsd(cw_rel, cm_rel, evaluator.heavy_indices)

    dG_transfer_sp = e_membrane_sp - e_water_sp
    dG_transfer_relaxed = e_membrane_relaxed - e_water_relaxed

    w_sp = _boltzmann_weights(e_water_sp, temperature_k)
    w_wat = _boltzmann_weights(e_water_relaxed, temperature_k)
    w_mem = _boltzmann_weights(e_membrane_relaxed, temperature_k)

    f_wat_rel = _free_energy_kcal(e_water_relaxed, temperature_k)
    f_mem_rel = _free_energy_kcal(e_membrane_relaxed, temperature_k)
    idx_mem_min = int(np.argmin(e_membrane_relaxed))
    e_wat_min = float(np.min(e_water_relaxed))

    features: Dict[str, float] = {
        "omm_dG_transfer_boltz": float(f_mem_rel - f_wat_rel),
        "omm_dG_transfer_min": float(np.min(e_membrane_relaxed) - e_wat_min),
        "omm_dG_transfer_sp_boltz": float(np.sum(w_sp * dG_transfer_sp)),
        "omm_dG_transfer_sp_min": float(np.min(dG_transfer_sp)),
        "omm_dG_solv_water_boltz": float(np.sum(w_wat * g_solv_water_relaxed)),
        "omm_dG_solv_membrane_boltz": float(np.sum(w_mem * g_solv_membrane_relaxed)),
        "omm_dG_solv_water_min": float(np.min(g_solv_water_relaxed)),
        "omm_dG_solv_membrane_min": float(np.min(g_solv_membrane_relaxed)),
        "omm_dE_reorg_membrane_in_water": float(e_membrane_relaxed_in_water[idx_mem_min] - e_wat_min),
        "omm_dE_relax_membrane": float(np.sum(w_mem * (e_membrane_relaxed - e_membrane_sp))),
        "omm_dE_relax_water": float(np.sum(w_wat * (e_water_relaxed - e_water_sp))),
        "omm_relax_rmsd_membrane_vs_water_mean": float(np.mean(relax_rmsd_A)),
        "omm_relax_rmsd_membrane_vs_water_max": float(np.max(relax_rmsd_A)),
        "omm_relax_rmsd_membrane_vs_water_boltz": float(np.sum(w_mem * relax_rmsd_A)),
        "omm_dG_transfer_ph74_charged": float(f_mem_rel - f_wat_rel),
        "omm_dG_deprotonation_proxy": 0.0,
    }

    if ph74_mol is not None and ph74_coords_A is not None:
        c74 = np.asarray(ph74_coords_A, dtype=np.float64)
        if c74.ndim == 2:
            c74 = c74[None, :, :]
        if c74.shape[1] == ph74_mol.GetNumAtoms():
            eval74 = OpenMMSolventEvaluator(ph74_mol, charges=ph74_charges, default_eps_water=eps_water)
            ew74 = np.empty(c74.shape[0], dtype=np.float64)
            em74 = np.empty(c74.shape[0], dtype=np.float64)
            for k in range(c74.shape[0]):
                _, ew74[k], _ = eval74.minimize_single(c74[k], eps=eps_water, sa_scale=1.0, max_iters=relax_steps)
                _, em74[k], _ = eval74.minimize_single(c74[k], eps=eps_membrane, sa_scale=0.0, max_iters=relax_steps)
            dg74 = _free_energy_kcal(em74, temperature_k) - _free_energy_kcal(ew74, temperature_k)
            features["omm_dG_transfer_ph74_charged"] = float(dg74)
            features["omm_dG_deprotonation_proxy"] = float(dg74 - features["omm_dG_transfer_boltz"])

    elapsed = time.perf_counter() - t0
    return OpenMMSolventResult(
        coords_water_A=coords_water_A,
        coords_membrane_A=coords_membrane_A,
        e_water_sp=e_water_sp,
        e_membrane_sp=e_membrane_sp,
        g_solv_water_sp=g_solv_water_sp,
        g_solv_membrane_sp=g_solv_membrane_sp,
        e_water_relaxed=e_water_relaxed,
        e_membrane_relaxed=e_membrane_relaxed,
        g_solv_water_relaxed=g_solv_water_relaxed,
        g_solv_membrane_relaxed=g_solv_membrane_relaxed,
        e_membrane_relaxed_in_water=e_membrane_relaxed_in_water,
        e_water_relaxed_in_membrane=e_water_relaxed_in_membrane,
        dG_transfer_sp=dG_transfer_sp,
        dG_transfer_relaxed=dG_transfer_relaxed,
        relax_rmsd_A=relax_rmsd_A,
        features=features,
        eval_time_s=float(elapsed),
    )


def validate_solvent_physics() -> Dict[str, Any]:
    """Run physical sanity checks on neutral vs +1 charged small test molecules."""
    cases = {
        "n_methylacetamide_neutral": "CC(=O)NC",
        "ethylamine_neutral": "CCN",
        "ethylammonium_plus1": "CC[NH3+]",
    }
    report: Dict[str, Any] = {}
    for name, smi in cases.items():
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        cids = AllChem.EmbedMultipleConfs(mol, numConfs=3, params=params)
        for cid in cids:
            AllChem.MMFFOptimizeMolecule(mol, confId=cid, maxIters=500)
        coords = np.array(
            [
                [mol.GetConformer(cid).GetAtomPosition(i) for i in range(mol.GetNumAtoms())]
                for cid in cids
            ],
            dtype=np.float64,
        )
        res = evaluate_and_relax_solvent_ensemble(mol, coords, charges=None, relax_steps=50)
        report[name] = {
            "e_membrane_gt_e_water": bool(np.all(res.e_membrane_sp > res.e_water_sp)),
            "relaxed_mem_le_sp": bool(np.all(res.e_membrane_relaxed <= res.e_membrane_sp + 1e-5)),
            "relaxed_wat_le_sp": bool(np.all(res.e_water_relaxed <= res.e_water_sp + 1e-5)),
            "dG_solv_water_boltz": res.features["omm_dG_solv_water_boltz"],
            "dG_solv_membrane_boltz": res.features["omm_dG_solv_membrane_boltz"],
            "dG_transfer_boltz": res.features["omm_dG_transfer_boltz"],
        }
    return report
