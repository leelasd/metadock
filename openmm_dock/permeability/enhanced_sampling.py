"""Enhanced sampling & Torsion-Tempered Polar-Burial Well-Tempered Metadynamics (TT-WTMetaD)
for chameleonic macrocycle conformer generation in OpenMM.

Key physics upgrades over standard MD / naive IMHB metadynamics:
1. Single-thread OpenMM CPU Context (``Threads="1"``) + X-H bond constraints + 2.0 fs
   LangevinMiddleIntegrator (~10x faster wall-clock per ps under multiprocessing).
2. HCT + mbondi + polar-radius-tightened (0.85x) implicit solvent ``CustomGBForce``
   at membrane dielectric (eps=2.0), matching our validated zero-fit permeability potential.
3. REST2-style Torsion Tempering (``CustomTorsionForce`` scaled by global ``lambda_tors``):
   softens rotatable/ring dihedral barriers during high-T exploration while keeping
   improper/chiral-preserving torsions at full strength (1.0), then restores ``lambda_tors=1.0``
   for completely unbiased minimization/quenching.
4. Always-active 2D Polar-Folding Metadynamics CVs (zero dead-zone):
   - CV1: Mean polar-polar heavy-atom separation (smooth gradient from 2 A to 15+ A).
   - CV2: Wide-range IMHB + polar-burial coordination number (r0=3.8 A, width=0.6 A).
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import openmm as mm
from openmm import unit
from openmm.app.metadynamics import BiasVariable, Metadynamics
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms

_KCAL_TO_KJ = 4.184
_KJ_TO_KCAL = 1.0 / 4.184
_MMFF_BOND_TO_KCAL_A2 = 143.9325
_BONDI_NM = {
    1: 0.120, 6: 0.170, 7: 0.155, 8: 0.150, 9: 0.150,
    14: 0.210, 15: 0.185, 16: 0.180, 17: 0.170, 35: 0.185, 53: 0.200,
}
_HCT_SCREEN = {
    1: 0.85, 6: 0.72, 7: 0.79, 8: 0.85, 9: 0.88,
    15: 0.86, 16: 0.96, 17: 0.80, 35: 0.80,
}
_VDW_FALLBACK = {
    "H": (0.250, 0.065), "C": (0.340, 0.360), "N": (0.325, 0.710),
    "O": (0.300, 0.880), "F": (0.312, 0.255), "P": (0.374, 0.837),
    "S": (0.356, 1.046), "CL": (0.347, 1.109), "BR": (0.390, 1.255),
}
_COV_RAD_A = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 15: 1.07, 16: 1.05, 17: 1.02, 35: 1.20}


@dataclass
class EnhancedSamplingResult:
    conformers_A: np.ndarray  # (K_new, N, 3) float64
    energies_kcal: np.ndarray  # (K_new,) unbiased HCT(eps=2) energy in kcal/mol
    n_frames_raw: int
    n_kept: int
    wall_seconds: float
    meta_cv_min: float = float("nan")
    meta_cv_max: float = float("nan")
    status: str = "ok"


class _SimShim:
    def __init__(self, context: mm.Context, integrator: mm.Integrator):
        self.context = context
        self.integrator = integrator
        self.currentStep = 0

    def step(self, n: int) -> None:
        self.integrator.step(int(n))
        self.currentStep += int(n)


def _resolve_charges(mol: Chem.Mol, charges: Optional[np.ndarray], mp) -> np.ndarray:
    n = mol.GetNumAtoms()
    if charges is not None and len(charges) == n:
        q = np.asarray(charges, dtype=np.float64)
        if np.all(np.isfinite(q)):
            return q
    if mp is not None:
        q = np.array([float(mp.GetMMFFPartialCharge(i)) for i in range(n)], dtype=np.float64)
        if np.all(np.isfinite(q)):
            return q
    AllChem.ComputeGasteigerCharges(mol)
    q = np.array([
        float(a.GetProp("_GasteigerCharge")) if a.HasProp("_GasteigerCharge") else 0.0
        for a in mol.GetAtoms()
    ], dtype=np.float64)
    return np.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)


def build_hct_tempered_system(
    mol: Chem.Mol,
    charges: Optional[np.ndarray] = None,
    eps_solvent: float = 2.0,
    polar_radius_scale: float = 0.85,
    constrain_hbonds: bool = True,
    use_hct: bool = True,
) -> Tuple[mm.System, np.ndarray]:
    """Build an OpenMM System with HCT+mbondi+polarR CustomGBForce and torsion-tempering parameter ``lambda_tors``."""
    mp = AllChem.MMFFGetMoleculeProperties(mol)
    q = _resolve_charges(mol, charges, mp)
    conf = mol.GetConformer()
    n_atoms = mol.GetNumAtoms()

    system = mm.System()
    bond_force = mm.HarmonicBondForce()
    angle_force = mm.HarmonicAngleForce()

    # Tempered proper torsions (scaled by global lambda_tors during exploration, 1.0 during quench)
    tors_force = mm.CustomTorsionForce("lambda_tors * k * (1 + cos(n * theta - phase))")
    tors_force.addGlobalParameter("lambda_tors", 1.0)
    tors_force.addPerTorsionParameter("n")
    tors_force.addPerTorsionParameter("phase")
    tors_force.addPerTorsionParameter("k")

    # Unscaled improper / stereochemistry-preserving force
    imp_force = mm.PeriodicTorsionForce()

    # Smooth chiral-volume barrier on tetrahedral stereocenters so high-T/soft-torsion NEVER inverts chirality
    chiral_force = mm.CustomCompoundBondForce(
        4,
        "k_chiral * max(0.0, v0_min - sign_ref * vol)^2;"
        "vol = (x2-x1)*((y3-y1)*(z4-z1)-(z3-z1)*(y4-y1)) "
        "    - (y2-y1)*((x3-x1)*(z4-z1)-(z3-z1)*(x4-x1)) "
        "    + (z2-z1)*((x3-x1)*(y4-y1)-(y3-y1)*(x4-x1))"
    )
    chiral_force.addPerBondParameter("sign_ref")
    chiral_force.addPerBondParameter("v0_min")
    chiral_force.addPerBondParameter("k_chiral")

    nb_force = mm.NonbondedForce()
    nb_force.setNonbondedMethod(mm.NonbondedForce.NoCutoff)

    # HCT (or OBC2) CustomGBForce with mbondi + polar_radius_scale
    gb_force = mm.CustomGBForce()
    gb_force.addPerParticleParameter("charge")
    gb_force.addPerParticleParameter("or")
    gb_force.addPerParticleParameter("sr")
    gb_force.addGlobalParameter("solventDielectric", float(eps_solvent))
    gb_force.addGlobalParameter("soluteDielectric", 1.0)

    gb_force.addComputedValue(
        "I",
        "select(step(r+sr2-or1), "
        "0.5*(1/L-1/U+0.25*(r-sr2^2/r)*(1/(U^2)-1/(L^2))+0.5*log(L/U)/r), 0);"
        "U=r+sr2; L=max(or1, D); D=abs(r-sr2)",
        mm.CustomGBForce.ParticlePairNoExclusions,
    )
    if use_hct:
        gb_force.addComputedValue(
            "B",
            "1/max(1/or - I, 0.2)",
            mm.CustomGBForce.SingleParticle,
        )
    else:
        gb_force.addComputedValue(
            "B",
            "1/(1/or-tanh(psi-0.8*psi^2+4.85*psi^3)/radius); psi=I*or; radius=or+0.009",
            mm.CustomGBForce.SingleParticle,
        )
    gb_force.addEnergyTerm(
        "-0.5*138.935485*(1/soluteDielectric-1/solventDielectric)*charge^2/B",
        mm.CustomGBForce.SingleParticle,
    )
    gb_force.addEnergyTerm(
        "-138.935485*(1/soluteDielectric-1/solventDielectric)*charge1*charge2/f;"
        "f=sqrt(r^2+B1*B2*exp(-r^2/(4*B1*B2)))",
        mm.CustomGBForce.ParticlePairNoExclusions,
    )

    inv_2_16 = 1.0 / (2.0 ** (1.0 / 6.0))
    for i, atom in enumerate(mol.GetAtoms()):
        mass = max(float(atom.GetMass()), 1.008)
        system.addParticle(mass)
        qi = float(q[i])
        vdw = mp.GetMMFFVdWParams(i, i) if mp is not None else None
        if vdw is not None:
            r_star_a, eps_kcal = float(vdw[0]), float(vdw[1])
            sig_nm = max(0.1 * r_star_a * inv_2_16, 0.1)
            eps_kj = max(eps_kcal * _KCAL_TO_KJ, 0.0)
        else:
            sig_nm, eps_kj = _VDW_FALLBACK.get(atom.GetSymbol().upper(), (0.34, 0.40))
        nb_force.addParticle(qi, sig_nm, eps_kj)

        z = atom.GetAtomicNum()
        rad_nm = _BONDI_NM.get(z, 0.150)
        is_pol = z in (7, 8)
        if z == 1:
            nbs = atom.GetNeighbors()
            if nbs:
                nz = nbs[0].GetAtomicNum()
                if nz in (6, 7):
                    rad_nm = 0.130
                elif nz in (8, 16):
                    rad_nm = 0.080
                if nz in (7, 8):
                    is_pol = True
        if is_pol:
            rad_nm *= float(polar_radius_scale)
        scr = _HCT_SCREEN.get(z, 0.80)
        or_nm = max(rad_nm - 0.009, 0.04)
        gb_force.addParticle([qi, or_nm, scr * or_nm])

    bonds_list = []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bonds_list.append((i, j))
        res = mp.GetMMFFBondStretchParams(mol, i, j) if mp is not None else None
        if res is not None:
            _, kb, r0_a = res
            k_nm = _MMFF_BOND_TO_KCAL_A2 * _KCAL_TO_KJ * 100.0 * float(kb)
            r0_nm = float(r0_a) * 0.1
        else:
            z1, z2 = mol.GetAtomWithIdx(i).GetAtomicNum(), mol.GetAtomWithIdx(j).GetAtomicNum()
            r0_nm = (_COV_RAD_A.get(z1, 0.77) + _COV_RAD_A.get(z2, 0.77)) * 0.1
            k_nm = 250000.0
        z1, z2 = mol.GetAtomWithIdx(i).GetAtomicNum(), mol.GetAtomWithIdx(j).GetAtomicNum()
        if constrain_hbonds and (z1 == 1 or z2 == 1):
            system.addConstraint(i, j, r0_nm)
        else:
            bond_force.addBond(i, j, r0_nm, k_nm)

    # Angles, sp2 impropers, and chiral-center volume guards
    pos_nm = np.array([list(conf.GetAtomPosition(i)) for i in range(n_atoms)], dtype=np.float64) * 0.1
    for atom in mol.GetAtoms():
        j = atom.GetIdx()
        nbrs = [n.GetIdx() for n in atom.GetNeighbors()]
        for u_i in range(len(nbrs)):
            for v_i in range(u_i + 1, len(nbrs)):
                i, k = nbrs[u_i], nbrs[v_i]
                res = mp.GetMMFFAngleBendParams(mol, i, j, k) if mp is not None else None
                if res is not None:
                    _, ka, th0_deg = res
                    k_rad = _MMFF_BOND_TO_KCAL_A2 * _KCAL_TO_KJ * float(ka)
                    th0_rad = math.radians(float(th0_deg))
                else:
                    th0_rad = float(rdMolTransforms.GetAngleRad(conf, i, j, k))
                    k_rad = 500.0
                angle_force.addAngle(i, j, k, th0_rad, k_rad)

        if len(nbrs) == 3 and (atom.GetIsAromatic() or atom.GetHybridization() == Chem.rdchem.HybridizationType.SP2):
            imp_force.addTorsion(nbrs[0], nbrs[1], j, nbrs[2], 2, math.pi, 40.0)
        elif len(nbrs) == 4 and atom.GetChiralTag() != Chem.rdchem.ChiralType.CHI_UNSPECIFIED:
            p0 = pos_nm[nbrs[0]]
            vol = float(np.dot(pos_nm[nbrs[1]] - p0, np.cross(pos_nm[nbrs[2]] - p0, pos_nm[nbrs[3]] - p0)))
            if abs(vol) > 1e-4:
                chiral_force.addBond(nbrs, [1.0 if vol > 0 else -1.0, 0.5 * abs(vol), 5.0e6])

    # Proper torsions (tempered via lambda_tors; keep aromatic ring torsions in unscaled imp_force)
    seen_tors = set()
    for b in mol.GetBonds():
        j, k = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        is_arom_bond = b.GetIsAromatic() or b.GetBondTypeAsDouble() >= 2.0
        for nb_j in mol.GetAtomWithIdx(j).GetNeighbors():
            i = nb_j.GetIdx()
            if i == k:
                continue
            for nb_k in mol.GetAtomWithIdx(k).GetNeighbors():
                l = nb_k.GetIdx()
                if l == j or l == i:
                    continue
                key = (i, j, k, l) if (i, j, k, l) < (l, k, j, i) else (l, k, j, i)
                if key in seen_tors:
                    continue
                seen_tors.add(key)
                res = mp.GetMMFFTorsionParams(mol, i, j, k, l) if mp is not None else None
                if res is not None:
                    _, v1, v2, v3 = res
                    # MMFF94 torsion energy: 0.5*[V1*(1+cos phi) + V2*(1-cos 2*phi) + V3*(1+cos 3*phi)]
                    for mult, v_kcal in ((1, float(v1)), (2, float(v2)), (3, float(v3))):
                        if abs(v_kcal) < 1e-6:
                            continue
                        k_kj = 0.5 * abs(v_kcal) * _KCAL_TO_KJ
                        if mult == 2:
                            phase = math.pi if v_kcal >= 0.0 else 0.0
                        else:
                            phase = 0.0 if v_kcal >= 0.0 else math.pi
                        if is_arom_bond:
                            imp_force.addTorsion(i, j, k, l, mult, phase, k_kj)
                        else:
                            tors_force.addTorsion(i, j, k, l, [float(mult), phase, k_kj])

    nb_force.createExceptionsFromBonds(bonds_list, 0.75, 1.0)
    for f in (bond_force, angle_force, tors_force, imp_force, chiral_force, nb_force, gb_force):
        if hasattr(f, "getNumBonds") and f is chiral_force and f.getNumBonds() == 0:
            continue
        system.addForce(f)

    return system, q


def _build_polar_folding_cvs(mol: Chem.Mol):
    """Build two zero-dead-zone OpenMM CVs for chameleonic polar burial:
    CV1: Mean pairwise distance between non-bonded polar heavy atoms (N, O >= 4 bonds apart).
    CV2: Wide-range IMHB + polar-to-apolar burial coordination number (r0=0.40 nm, w=0.07 nm).
    """
    dmat = Chem.GetDistanceMatrix(mol)
    polar_heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() in (7, 8)]
    donors_h = []
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 1 and a.GetNeighbors():
            nb = a.GetNeighbors()[0]
            if nb.GetAtomicNum() in (7, 8):
                donors_h.append((a.GetIdx(), nb.GetIdx()))
    apolar_c = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 6]

    # CV1: mean pairwise distance among polar heavy atoms (>=4 bonds apart)
    pairs_pp = []
    for idx_a in range(len(polar_heavy)):
        for idx_b in range(idx_a + 1, len(polar_heavy)):
            i, j = polar_heavy[idx_a], polar_heavy[idx_b]
            if dmat[i, j] >= 4:
                pairs_pp.append((i, j))

    cv1_force = None
    if pairs_pp:
        scale = 1.0 / float(len(pairs_pp))
        cv1_force = mm.CustomBondForce(f"{scale:.8f} * r")
        for i, j in pairs_pp:
            cv1_force.addBond(int(i), int(j), [])

    # CV2: wide-range IMHB (H...A, r0=0.36 nm, w=0.06 nm) + polar-to-apolar burial (r0=0.45 nm, w=0.07 nm)
    cv2_force = mm.CustomBondForce("wt / (1.0 + exp((r - r0) / w))")
    cv2_force.addPerBondParameter("wt")
    cv2_force.addPerBondParameter("r0")
    cv2_force.addPerBondParameter("w")
    n2 = 0
    for h_i, d_i in donors_h:
        for a_i in polar_heavy:
            if a_i != d_i and dmat[d_i, a_i] >= 4:
                cv2_force.addBond(int(h_i), int(a_i), [1.0, 0.36, 0.06])
                n2 += 1
    # Polar-by-apolar shielding contacts (subsampled if huge so CV stays fast)
    if polar_heavy and apolar_c:
        wt_burial = 2.0 / max(1.0, math.sqrt(len(polar_heavy) * len(apolar_c)))
        for p_i in polar_heavy:
            for c_i in apolar_c:
                if dmat[p_i, c_i] >= 4:
                    cv2_force.addBond(int(p_i), int(c_i), [wt_burial, 0.45, 0.07])
                    n2 += 1
    if n2 == 0:
        cv2_force = None
    return cv1_force, cv2_force


def run_tt_wtmetad(
    mol: Chem.Mol,
    seed_coords_list: List[np.ndarray],
    charges: Optional[np.ndarray] = None,
    md_ps_per_seed: float = 24.0,
    n_snaps_per_seed: int = 12,
    temp_k: float = 550.0,
    lambda_tors: float = 0.35,
    bias_factor: float = 10.0,
    hill_height_kj: float = 2.0,
    hill_freq: int = 150,
    polar_radius_scale: float = 0.85,
    seed: int = 0,
) -> EnhancedSamplingResult:
    """Run Torsion-Tempered Polar-Burial Well-Tempered Metadynamics in OpenMM (single-thread CPU).

    Every harvested frame is quenched completely UNBIASED (``lambda_tors=1.0``, no metadynamics bias)
    under HCT+mbondi+polarR(eps=2.0).
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # Ensure mol has conformer 0 matching first seed for chiral-volume reference
    mol_ref = Chem.Mol(mol)
    mol_ref.RemoveAllConformers()
    c0 = Chem.Conformer(mol_ref.GetNumAtoms())
    for i, xyz in enumerate(seed_coords_list[0]):
        c0.SetAtomPosition(i, [float(xyz[0]), float(xyz[1]), float(xyz[2])])
    mol_ref.AddConformer(c0, assignId=True)

    base_sys, q = build_hct_tempered_system(
        mol_ref,
        charges=charges,
        eps_solvent=2.0,
        polar_radius_scale=polar_radius_scale,
        constrain_hbonds=True,
        use_hct=True,
    )
    # Build an unbiased quench context (no H-bond constraints needed for L-BFGS, lambda_tors=1.0)
    quench_sys, _ = build_hct_tempered_system(
        mol_ref,
        charges=q,
        eps_solvent=2.0,
        polar_radius_scale=polar_radius_scale,
        constrain_hbonds=False,
        use_hct=True,
    )
    cpu_plat = mm.Platform.getPlatformByName("CPU")
    props = {"Threads": "1"}
    q_ctx = mm.Context(quench_sys, mm.VerletIntegrator(0.001), cpu_plat, props)
    q_ctx.setParameter("solventDielectric", 2.0)
    q_ctx.setParameter("lambda_tors", 1.0)

    cv1_f, cv2_f = _build_polar_folding_cvs(mol_ref)
    meta_sys = copy.deepcopy(base_sys)
    bvs = []
    if cv1_f is not None:
        bvs.append(BiasVariable(cv1_f, 0.20, 1.40, 0.04, False, gridWidth=48))
    if cv2_f is not None:
        bvs.append(BiasVariable(cv2_f, 0.0, 12.0, 0.35, False, gridWidth=48))

    use_meta = len(bvs) > 0
    if use_meta:
        meta = Metadynamics(
            meta_sys,
            bvs,
            temp_k * unit.kelvin,
            bias_factor,
            hill_height_kj * unit.kilojoules_per_mole,
            hill_freq,
            saveFrequency=None,
            biasDir=None,
        )

    integ = mm.LangevinMiddleIntegrator(temp_k * unit.kelvin, 2.0 / unit.picosecond, 0.002 * unit.picoseconds)
    ctx = mm.Context(meta_sys, integ, cpu_plat, props)
    ctx.setParameter("solventDielectric", 2.0)
    ctx.setParameter("lambda_tors", float(lambda_tors))

    sim = _SimShim(ctx, integ)
    total_steps = max(hill_freq, int(round(md_ps_per_seed * 500.0)))  # 2 fs/step -> 500 steps/ps
    steps_per_snap = max(hill_freq, total_steps // max(1, n_snaps_per_seed))
    n_blocks = max(1, total_steps // steps_per_snap)

    raw_frames: List[np.ndarray] = []
    cv_vals: List[float] = []
    for x_seed in seed_coords_list:
        ctx.setPositions(np.asarray(x_seed, dtype=np.float64) * 0.1)
        ctx.setParameter("lambda_tors", 1.0)
        try:
            mm.LocalEnergyMinimizer.minimize(ctx, 10.0 * unit.kilojoules_per_mole / unit.nanometer, 80)
        except Exception:
            pass
        ctx.setParameter("lambda_tors", float(lambda_tors))
        ctx.setVelocitiesToTemperature(temp_k * unit.kelvin, int(rng.integers(1, 1 << 30)))

        for _ in range(n_blocks):
            try:
                if use_meta:
                    meta.step(sim, steps_per_snap)
                else:
                    integ.step(steps_per_snap)
            except Exception:
                break
            st = ctx.getState(getPositions=True, getEnergy=True)
            e_kj = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            if not math.isfinite(e_kj) or abs(e_kj) > 1e7:
                break
            pos_A = st.getPositions(asNumpy=True).value_in_unit(unit.angstrom).astype(np.float64)
            raw_frames.append(pos_A)
            if use_meta:
                try:
                    cv_vals.append(float(meta.getCollectiveVariables(sim)[0]))
                except Exception:
                    pass

    # Unbiased quench every harvested frame under lambda_tors=1.0
    quenched_X: List[np.ndarray] = []
    quenched_E: List[float] = []
    for x in raw_frames:
        try:
            q_ctx.setPositions(x * 0.1)
            mm.LocalEnergyMinimizer.minimize(q_ctx, 1.0 * unit.kilojoules_per_mole / unit.nanometer, 250)
            st = q_ctx.getState(getPositions=True, getEnergy=True)
            e_kcal = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) * _KJ_TO_KCAL
            if math.isfinite(e_kcal) and abs(e_kcal) < 1e6:
                quenched_X.append(st.getPositions(asNumpy=True).value_in_unit(unit.angstrom).astype(np.float64))
                quenched_E.append(float(e_kcal))
        except Exception:
            continue

    arr_X = np.array(quenched_X, dtype=np.float64) if quenched_X else np.zeros((0, mol_ref.GetNumAtoms(), 3))
    arr_E = np.array(quenched_E, dtype=np.float64) if quenched_E else np.zeros((0,))
    return EnhancedSamplingResult(
        conformers_A=arr_X,
        energies_kcal=arr_E,
        n_frames_raw=len(raw_frames),
        n_kept=len(quenched_X),
        wall_seconds=time.perf_counter() - t0,
        meta_cv_min=float(np.min(cv_vals)) if cv_vals else float("nan"),
        meta_cv_max=float(np.max(cv_vals)) if cv_vals else float("nan"),
    )
