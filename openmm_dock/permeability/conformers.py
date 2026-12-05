"""
Tier 1 Fast 3D Conformer Ensemble Generator for Macrocycle Permeability.

Generates pruned ETKDGv3 macrocycle conformer ensembles with hard wall-clock
timeout protection (safe inside outer multiprocessing workers via ``numThreads=1``
and incremental batch embedding), minimizes with MMFF94s, evaluates the
MMFF94s dielectric switch (vacuum eps=1.0, chloroform/membrane eps=2.0,
aqueous eps=78.5), perceives pH 7.4 ionization state via OpenBabel (with
native RDKit fallback), and supports atomic InChIKey + config keyed disk caching.
"""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import hashlib
import math
import os
from pathlib import Path
import pickle
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem


# Coulomb constant in kcal * A / (mol * e^2) for UFF/Gasteiger fallback
_COULOMB_KCAL_A_E2: float = 332.06371329919216


@dataclass
class MacrocycleConformerEnsemble:
    """3D conformer ensemble and MMFF94s dielectric-switch energetics for a macrocycle.

    Attributes:
        smiles: Canonical isomeric SMILES of the input state.
        inchikey: Standard InChIKey of the input molecule.
        mol: RDKit ``Chem.Mol`` with explicit hydrogens and ``K`` minimized 3D conformers.
        coords_A: Conformer coordinates in Angstroms, shape ``(K, N_atoms, 3)``, float64.
        mmff_energies_vac: MMFF94s energies (kcal/mol) at ``eps=1.0``, shape ``(K,)``.
        mmff_energies_low_eps: MMFF94s energies (kcal/mol) at ``eps=2.0``, shape ``(K,)``.
        mmff_energies_high_eps: MMFF94s energies (kcal/mol) at ``eps=78.5``, shape ``(K,)``.
        mmff_charges: Atomic partial charges (``e``), shape ``(N_atoms,)``, float64.
        ph74_mol: Optional pH 7.4 protonated RDKit ``Chem.Mol`` if ``ph74_charge != 0``.
        ph74_charge: Net formal charge perceived at pH 7.4.
        embed_time_s: Wall-clock time spent on embedding + MMFF + pH 7.4 perception (s).
        timed_out: True if embedding hit ``timeout_s`` before reaching ``n_confs``.
    """

    smiles: str
    inchikey: str
    mol: Chem.Mol
    coords_A: np.ndarray
    mmff_energies_vac: np.ndarray
    mmff_energies_low_eps: np.ndarray
    mmff_energies_high_eps: np.ndarray
    mmff_charges: np.ndarray
    ph74_mol: Optional[Chem.Mol]
    ph74_charge: int
    embed_time_s: float
    timed_out: bool


def _make_etkdg_params(
    rmsd_prune_thresh: float,
    seed: int,
    clear_confs: bool,
    timeout_s: Optional[float] = None,
    use_macrocycle_torsions: bool = True,
) -> AllChem.EmbedParameters:
    """Build deterministic single-threaded ETKDGv3 parameters for macrocycles."""
    params = AllChem.ETKDGv3()
    params.useMacrocycleTorsions = bool(use_macrocycle_torsions)
    params.useRandomCoords = True
    params.pruneRmsThresh = float(rmsd_prune_thresh)
    params.randomSeed = int(seed)
    params.numThreads = 1
    params.clearConfs = bool(clear_confs)
    if timeout_s is not None and timeout_s > 0.0:
        # RDKit's EmbedParameters.timeout takes integer seconds
        params.timeout = max(1, int(math.ceil(timeout_s)))
    return params


def _embed_with_timeout(
    mol_h: Chem.Mol,
    n_confs: int,
    rmsd_prune_thresh: float,
    seed: int,
    timeout_s: float,
) -> Tuple[Chem.Mol, bool]:
    """Embed up to ``n_confs`` conformers with incremental wall-clock timeout protection.

    Uses small batches with ``clearConfs=False`` and RDKit's native ``timeout``
    so previously accepted conformers are never lost if a slow molecule (e.g.
    azithromycin) exceeds ``timeout_s`` mid-run, and remains completely safe
    inside outer ``multiprocessing`` workers.
    """
    t0 = time.perf_counter()
    work_mol = Chem.Mol(mol_h)
    work_mol.RemoveAllConformers()
    timed_out = False

    # Batch size balances pruning efficiency and fine-grained timeout checks
    batch_size = max(1, min(4, int(n_confs)))
    batch_idx = 0

    while work_mol.GetNumConformers() < n_confs:
        elapsed = time.perf_counter() - t0
        remaining_s = timeout_s - elapsed
        if remaining_s <= 0.0:
            timed_out = True
            break

        needed = n_confs - work_mol.GetNumConformers()
        cur_batch = min(batch_size, needed)
        batch_seed = (int(seed) + batch_idx * 9973) & 0x7FFFFFFF
        batch_idx += 1

        # Stage into a copy so a C++ timeout on this batch never discards prior confs
        staged = Chem.Mol(work_mol)
        params = _make_etkdg_params(
            rmsd_prune_thresh=rmsd_prune_thresh,
            seed=batch_seed,
            clear_confs=(work_mol.GetNumConformers() == 0),
            timeout_s=remaining_s,
            use_macrocycle_torsions=True,
        )
        cids = list(AllChem.EmbedMultipleConfs(staged, numConfs=cur_batch, params=params))
        new_count = staged.GetNumConformers()

        if new_count > work_mol.GetNumConformers() and all(c >= 0 for c in cids):
            work_mol = staged
        else:
            # Either timed out inside C++ or pruning/embedding stalled
            if (time.perf_counter() - t0) >= timeout_s or (-1 in cids):
                timed_out = True
                break
            # If RMSD pruning rejected the whole batch without timing out, stop gracefully
            # once we already have conformers, or relax pruning on retry if still empty.
            if work_mol.GetNumConformers() > 0:
                break
            # Retry without RMSD pruning or macrocycle torsions as a last-ditch embed
            fallback_params = _make_etkdg_params(
                rmsd_prune_thresh=-1.0,
                seed=batch_seed + 1,
                clear_confs=True,
                timeout_s=max(1.0, timeout_s - (time.perf_counter() - t0)),
                use_macrocycle_torsions=False,
            )
            fb_cids = list(AllChem.EmbedMultipleConfs(staged, numConfs=1, params=fallback_params))
            if staged.GetNumConformers() > 0 and all(c >= 0 for c in fb_cids):
                work_mol = staged
            break

        if batch_idx > max(10, 4 * n_confs):
            break

    # If still 0 conformers (e.g. tight timeout on first batch), attempt 1 minimal conformer
    if work_mol.GetNumConformers() == 0:
        staged = Chem.Mol(mol_h)
        staged.RemoveAllConformers()
        fb_params = _make_etkdg_params(
            rmsd_prune_thresh=-1.0,
            seed=int(seed) + 7919,
            clear_confs=True,
            timeout_s=max(2.0, min(10.0, timeout_s)),
            use_macrocycle_torsions=False,
        )
        fb_params.maxIterations = 500
        AllChem.EmbedMultipleConfs(staged, numConfs=1, params=fb_params)
        if staged.GetNumConformers() > 0:
            work_mol = staged

    if work_mol.GetNumConformers() == 0:
        raise RuntimeError("ETKDGv3 failed to generate any valid 3D conformer.")

    return work_mol, timed_out


def _compute_gasteiger_charges(mol: Chem.Mol) -> np.ndarray:
    """Compute Gasteiger partial charges as float64 array (NaN-safe)."""
    m_tmp = Chem.Mol(mol)
    AllChem.ComputeGasteigerCharges(m_tmp)
    charges = np.zeros(m_tmp.GetNumAtoms(), dtype=np.float64)
    for i, atom in enumerate(m_tmp.GetAtoms()):
        val = atom.GetDoubleProp("_GasteigerCharge") if atom.HasProp("_GasteigerCharge") else 0.0
        charges[i] = float(val) if math.isfinite(val) else 0.0
    return charges


def _nonbonded_coulomb_matrix_energy(
    mol: Chem.Mol,
    coords: np.ndarray,
    charges: np.ndarray,
    dielectric: float,
) -> float:
    """Fallback pairwise Coulomb energy (kcal/mol) for non-MMFF molecules."""
    n = mol.GetNumAtoms()
    # Exclude 1-2 and 1-3 bonded pairs; scale 1-4 by 0.5
    adj: List[set[int]] = [set(nb.GetIdx() for nb in a.GetNeighbors()) for a in mol.GetAtoms()]
    exclude = np.zeros((n, n), dtype=bool)
    scale_14 = np.ones((n, n), dtype=np.float64)
    for i in range(n):
        exclude[i, i] = True
        for j in adj[i]:
            exclude[i, j] = True
            for k in adj[j]:
                exclude[i, k] = True
                for l in adj[k]:
                    if not exclude[i, l]:
                        scale_14[i, l] = 0.5
    diff = coords[:, None, :] - coords[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    iu, ju = np.triu_indices(n, k=1)
    mask = ~exclude[iu, ju]
    d = np.maximum(dists[iu[mask], ju[mask]], 0.5)
    qq = charges[iu[mask]] * charges[ju[mask]] * scale_14[iu[mask], ju[mask]]
    return float(np.sum(_COULOMB_KCAL_A_E2 * qq / (float(dielectric) * d)))


def _minimize_and_eval_mmff(
    mol: Chem.Mol,
    max_mmff_iters: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Minimize conformers with MMFF94s and evaluate vac / eps=2.0 / eps=78.5 energies.

    Falls back to UFF + Gasteiger if MMFF94s parameters are unavailable for any atom.
    """
    n_confs = mol.GetNumConformers()
    n_atoms = mol.GetNumAtoms()
    e_vac = np.zeros(n_confs, dtype=np.float64)
    e_low = np.zeros(n_confs, dtype=np.float64)
    e_high = np.zeros(n_confs, dtype=np.float64)

    has_mmff = AllChem.MMFFHasAllMoleculeParams(mol)
    mp = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s") if has_mmff else None

    if mp is not None:
        # 1. Minimize in vacuum (default eps=1.0)
        if max_mmff_iters > 0:
            AllChem.MMFFOptimizeMoleculeConfs(
                mol,
                numThreads=1,
                maxIters=int(max_mmff_iters),
                mmffVariant="MMFF94s",
            )

        # 2. Extract partial charges
        charges = np.zeros(n_atoms, dtype=np.float64)
        gast_fallback: Optional[np.ndarray] = None
        for i in range(n_atoms):
            q = float(mp.GetMMFFPartialCharge(i))
            if not math.isfinite(q):
                if gast_fallback is None:
                    gast_fallback = _compute_gasteiger_charges(mol)
                q = float(gast_fallback[i])
            charges[i] = q

        # 3. Evaluate energy across dielectric constants (1.0, 2.0, 78.5)
        conf_ids = [c.GetId() for c in mol.GetConformers()]
        for idx, cid in enumerate(conf_ids):
            mp.SetMMFFDielectricConstant(1.0)
            ff_vac = AllChem.MMFFGetMoleculeForceField(mol, mp, confId=cid)
            mp.SetMMFFDielectricConstant(2.0)
            ff_low = AllChem.MMFFGetMoleculeForceField(mol, mp, confId=cid)
            mp.SetMMFFDielectricConstant(78.5)
            ff_high = AllChem.MMFFGetMoleculeForceField(mol, mp, confId=cid)

            if ff_vac is not None and ff_low is not None and ff_high is not None:
                e_vac[idx] = float(ff_vac.CalcEnergy())
                e_low[idx] = float(ff_low.CalcEnergy())
                e_high[idx] = float(ff_high.CalcEnergy())
            else:
                coords_c = np.asarray(mol.GetConformer(cid).GetPositions(), dtype=np.float64)
                base_e = _nonbonded_coulomb_matrix_energy(mol, coords_c, charges, 1.0)
                e_vac[idx] = base_e
                e_low[idx] = _nonbonded_coulomb_matrix_energy(mol, coords_c, charges, 2.0)
                e_high[idx] = _nonbonded_coulomb_matrix_energy(mol, coords_c, charges, 78.5)
    else:
        # UFF + Gasteiger fallback for rare non-MMFF elements (e.g. boron)
        charges = _compute_gasteiger_charges(mol)
        if max_mmff_iters > 0 and AllChem.UFFHasAllMoleculeParams(mol):
            AllChem.UFFOptimizeMoleculeConfs(
                mol,
                numThreads=1,
                maxIters=int(max_mmff_iters),
            )
        conf_ids = [c.GetId() for c in mol.GetConformers()]
        for idx, cid in enumerate(conf_ids):
            ff_uff = AllChem.UFFGetMoleculeForceField(mol, confId=cid)
            e_uff = float(ff_uff.CalcEnergy()) if ff_uff is not None else 0.0
            coords_c = np.asarray(mol.GetConformer(cid).GetPositions(), dtype=np.float64)
            c1 = _nonbonded_coulomb_matrix_energy(mol, coords_c, charges, 1.0)
            c2 = _nonbonded_coulomb_matrix_energy(mol, coords_c, charges, 2.0)
            c78 = _nonbonded_coulomb_matrix_energy(mol, coords_c, charges, 78.5)
            e_vac[idx] = e_uff
            e_low[idx] = e_uff + (c2 - c1)
            e_high[idx] = e_uff + (c78 - c1)

    # Guard against any non-finite energies
    for arr in (e_vac, e_low, e_high):
        bad = ~np.isfinite(arr)
        if np.any(bad):
            fill = float(np.nanmedian(arr[~bad])) if np.any(~bad) else 0.0
            arr[bad] = fill

    return e_vac, e_low, e_high, charges


def _perceive_ph74_state(
    mol_with_conf: Chem.Mol,
    target_ph: float = 7.4,
) -> Tuple[Optional[Chem.Mol], int]:
    """Perceive dominant pH 7.4 protonation state using OpenBabel CorrectForPH.

    Uses a 3D molblock from conformer 0 so carbon stereocenters and heavy-atom
    coordinates are preserved. Falls back to ``openmm_dock.protonation`` if
    OpenBabel is unavailable. Returns ``(ph74_mol_if_charged, ph74_charge)``.
    """
    prot_mol: Optional[Chem.Mol] = None

    try:
        from openbabel import openbabel as ob  # lazy optional import

        conv = ob.OBConversion()
        conv.SetInAndOutFormats("mol", "mol")
        obmol = ob.OBMol()
        mol_block = Chem.MolToMolBlock(mol_with_conf, confId=0)
        if conv.ReadString(obmol, mol_block):
            obmol.CorrectForPH(float(target_ph))
            obmol.AddHydrogens()
            out_block = conv.WriteString(obmol)
            parsed = Chem.MolFromMolBlock(out_block, removeHs=False)
            if parsed is not None:
                prot_mol = parsed
    except Exception:
        prot_mol = None

    if prot_mol is None:
        try:
            from openmm_dock.protonation import protonate_ligand_ph

            heavy = Chem.RemoveHs(mol_with_conf)
            rd_prot = protonate_ligand_ph(heavy, target_ph=float(target_ph))
            if rd_prot is not None:
                prot_mol = Chem.AddHs(rd_prot, addCoords=True)
        except Exception:
            prot_mol = None

    if prot_mol is None:
        return None, int(Chem.GetFormalCharge(mol_with_conf))

    charge = int(Chem.GetFormalCharge(prot_mol))
    if charge == 0:
        return None, 0
    return prot_mol, charge


def _cache_file_path(
    cache_dir: Path,
    inchikey: str,
    canonical_smiles: str,
    n_confs: int,
    max_mmff_iters: int,
    rmsd_prune_thresh: float,
    seed: int,
    include_ph74_state: bool,
) -> Path:
    """Build deterministic InChIKey + config keyed cache path."""
    cfg_str = (
        f"{canonical_smiles}|k={n_confs}|mmff={max_mmff_iters}|"
        f"rmsd={rmsd_prune_thresh:.4f}|seed={seed}|ph74={int(include_ph74_state)}"
    )
    cfg_hash = hashlib.sha256(cfg_str.encode("utf-8")).hexdigest()[:12]
    safe_ik = inchikey if inchikey else "NO_INCHIKEY"
    return Path(cache_dir) / f"{safe_ik}_{cfg_hash}.pkl.gz"


def _save_cache(path: Path, ens: MacrocycleConformerEnsemble) -> None:
    """Atomically write ``MacrocycleConformerEnsemble`` to compressed disk cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "smiles": ens.smiles,
        "inchikey": ens.inchikey,
        "mol_bin": ens.mol.ToBinary(),
        "coords_A": ens.coords_A,
        "mmff_energies_vac": ens.mmff_energies_vac,
        "mmff_energies_low_eps": ens.mmff_energies_low_eps,
        "mmff_energies_high_eps": ens.mmff_energies_high_eps,
        "mmff_charges": ens.mmff_charges,
        "ph74_mol_bin": ens.ph74_mol.ToBinary() if ens.ph74_mol is not None else None,
        "ph74_charge": int(ens.ph74_charge),
        "embed_time_s": float(ens.embed_time_s),
        "timed_out": bool(ens.timed_out),
    }
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_ens_", suffix=".pkl.gz", dir=str(path.parent))
    os.close(fd)
    try:
        with gzip.open(tmp_name, "wb", compresslevel=5) as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass


def _load_cache(path: Path) -> Optional[MacrocycleConformerEnsemble]:
    """Load cached ``MacrocycleConformerEnsemble`` if valid, else return None."""
    if not path.exists():
        return None
    try:
        with gzip.open(path, "rb") as fh:
            payload = pickle.load(fh)
        mol = Chem.Mol(payload["mol_bin"])
        ph74_mol = Chem.Mol(payload["ph74_mol_bin"]) if payload["ph74_mol_bin"] is not None else None
        return MacrocycleConformerEnsemble(
            smiles=str(payload["smiles"]),
            inchikey=str(payload["inchikey"]),
            mol=mol,
            coords_A=np.asarray(payload["coords_A"], dtype=np.float64),
            mmff_energies_vac=np.asarray(payload["mmff_energies_vac"], dtype=np.float64),
            mmff_energies_low_eps=np.asarray(payload["mmff_energies_low_eps"], dtype=np.float64),
            mmff_energies_high_eps=np.asarray(payload["mmff_energies_high_eps"], dtype=np.float64),
            mmff_charges=np.asarray(payload["mmff_charges"], dtype=np.float64),
            ph74_mol=ph74_mol,
            ph74_charge=int(payload["ph74_charge"]),
            embed_time_s=float(payload["embed_time_s"]),
            timed_out=bool(payload["timed_out"]),
        )
    except Exception:
        return None


def generate_macrocycle_ensemble(
    smiles: str,
    n_confs: int = 20,
    max_mmff_iters: int = 2000,
    timeout_s: float = 60.0,
    rmsd_prune_thresh: float = 0.25,
    seed: int = 42,
    include_ph74_state: bool = True,
    cache_dir: Optional[Path] = None,
) -> MacrocycleConformerEnsemble:
    """Generate a 3D macrocycle conformer ensemble with MMFF94s dielectric switch.

    Args:
        smiles: Input molecule SMILES string.
        n_confs: Target number of RMSD-pruned conformers to generate.
        max_mmff_iters: Maximum MMFF94s minimization iterations per conformer.
        timeout_s: Hard wall-clock embedding timeout in seconds. If exceeded,
            returns whatever conformers succeeded and sets ``timed_out=True``.
        rmsd_prune_thresh: Heavy-atom RMSD pruning threshold (Angstroms) for ETKDGv3.
        seed: Deterministic random seed for ETKDGv3.
        include_ph74_state: If True, perceive dominant pH 7.4 ionization state.
        cache_dir: Optional directory for InChIKey + config keyed ``.pkl.gz`` caching.

    Returns:
        ``MacrocycleConformerEnsemble`` with float64 Angstrom coordinates and MMFF94s
        energies at ``eps=1.0``, ``eps=2.0``, and ``eps=78.5``.
    """
    mol_2d = Chem.MolFromSmiles(smiles)
    if mol_2d is None:
        raise ValueError(f"Invalid SMILES string: {smiles!r}")

    canonical_smiles = Chem.MolToSmiles(mol_2d, isomericSmiles=True, canonical=True)
    inchikey = Chem.MolToInchiKey(mol_2d)

    cache_path: Optional[Path] = None
    if cache_dir is not None:
        cache_path = _cache_file_path(
            cache_dir=Path(cache_dir),
            inchikey=inchikey,
            canonical_smiles=canonical_smiles,
            n_confs=n_confs,
            max_mmff_iters=max_mmff_iters,
            rmsd_prune_thresh=rmsd_prune_thresh,
            seed=seed,
            include_ph74_state=include_ph74_state,
        )
        cached = _load_cache(cache_path)
        if cached is not None:
            return cached

    t_start = time.perf_counter()
    mol_h = Chem.AddHs(mol_2d)

    mol_emb, timed_out = _embed_with_timeout(
        mol_h=mol_h,
        n_confs=int(n_confs),
        rmsd_prune_thresh=float(rmsd_prune_thresh),
        seed=int(seed),
        timeout_s=float(timeout_s),
    )

    e_vac, e_low, e_high, charges = _minimize_and_eval_mmff(
        mol=mol_emb,
        max_mmff_iters=int(max_mmff_iters),
    )

    conf_ids = [c.GetId() for c in mol_emb.GetConformers()]
    coords_A = np.stack(
        [np.asarray(mol_emb.GetConformer(cid).GetPositions(), dtype=np.float64) for cid in conf_ids],
        axis=0,
    )

    if include_ph74_state:
        ph74_mol, ph74_charge = _perceive_ph74_state(mol_emb, target_ph=7.4)
    else:
        ph74_mol = None
        ph74_charge = int(Chem.GetFormalCharge(mol_emb))

    embed_time_s = float(time.perf_counter() - t_start)

    ens = MacrocycleConformerEnsemble(
        smiles=canonical_smiles,
        inchikey=inchikey,
        mol=mol_emb,
        coords_A=coords_A,
        mmff_energies_vac=e_vac,
        mmff_energies_low_eps=e_low,
        mmff_energies_high_eps=e_high,
        mmff_charges=charges,
        ph74_mol=ph74_mol,
        ph74_charge=ph74_charge,
        embed_time_s=embed_time_s,
        timed_out=timed_out,
    )

    if cache_path is not None:
        _save_cache(cache_path, ens)

    return ens


__all__ = [
    "MacrocycleConformerEnsemble",
    "generate_macrocycle_ensemble",
]
