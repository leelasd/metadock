"""
Dataset hygiene, annotation, Butina cluster-grouped stratified sampling,
and external validation set construction for macrocycle permeability.

Implements all cleaning rules identified in the Overall.csv audit:
- Strip whitespace-only cells and standardize missing values.
- Drop sentinel values (``<= -900``) and mislabeled ``Endpoint == "ER"`` rows.
- Drop ``<`` / ``>`` censored measurements while retaining ``exact`` and ``mean±SD``.
- Drop the Rzepiela et al. (2022) exact ``-8.000`` detection floor.
- Require zero unspecified tetrahedral stereocenters (no ``'?'``).
- Filter ``heavy_atoms <= 90`` and single-fragment molecules.
- Deduplicate by median permeability per canonical isomeric SMILES.
- Annotate chemical class, pH 7.4 ionization state (OpenBabel ``CorrectForPH(7.4)``
  with SMARTS fallback), bRo5 status, ring size, and ECFP4 Butina(T>=0.4) clusters.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import (
    Descriptors,
    FindMolChiralCenters,
    rdFingerprintGenerator,
    rdMolDescriptors,
)
from rdkit.ML.Cluster import Butina
from sklearn.model_selection import StratifiedGroupKFold

RDLogger.DisableLog("rdApp.*")

DEFAULT_OVERALL_CSV = Path("/Users/leelasdodda/Downloads/Overall.csv")
DEFAULT_OUTPUT_DIR = Path(
    "/Users/leelasdodda/.gemini/antigravity-cli/brain/654fdf4a-4f90-4212-8edb-29278e296b11/scratch/permeability_data"
)
RZEPIELA_SOURCE = "10.1021/acs.jmedchem.1c02090"

_NA_VALUES = ["", " ", "  ", "   ", "    ", "NA", "N/A", "nan", "NaN", "None", "-"]

_SMARTS: Dict[str, Chem.Mol] = {
    "amide_sec": Chem.MolFromSmarts("[NX3H1][CX3](=[OX1])"),
    "amide_tert": Chem.MolFromSmarts("[NX3H0]([#6])[CX3](=[OX1])"),
    "n_methyl_amide": Chem.MolFromSmarts("[NX3H0]([CH3])[CX3](=[OX1])"),
    "alpha_aa_nh": Chem.MolFromSmarts("[NX3H1][CH1,CH2][CX3](=[OX1])[NX3]"),
    "alpha_aa_nme": Chem.MolFromSmarts("[NX3H0]([CH3])[CH1,CH2][CX3](=[OX1])[NX3]"),
    "peptoid_unit": Chem.MolFromSmarts("[NX3H0]([#6;!CH3])[CH2][CX3](=[OX1])[NX3]"),
    "ester": Chem.MolFromSmarts("[#6][CX3](=[OX1])[OX2][#6]"),
    "aliph_amine_basic": Chem.MolFromSmarts(
        "[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*);!$(NC=N);!$(N[#7,#8])]"
    ),
    "guanidine_amidine": Chem.MolFromSmarts("[NX3,NX2]=[CX3]([NX3])[NX3,#6]"),
    "carboxylic_acid": Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]"),
    "sulfonic_phosphonic": Chem.MolFromSmarts("[SX4,PX4](=O)(=O)[OX2H1,OX1-]"),
    "tetrazole": Chem.MolFromSmarts("c1nnn[nH]1"),
    "acyl_sulfonamide": Chem.MolFromSmarts("[CX3](=O)[NX3H1][SX4](=O)(=O)"),
    "quat_ammonium": Chem.MolFromSmarts("[NX4+]"),
}

try:
    from openbabel import openbabel as _ob

    _HAS_OPENBABEL = True
except Exception:  # pragma: no cover - optional fallback path
    _ob = None
    _HAS_OPENBABEL = False


def canonicalize_smiles(smiles: str) -> Optional[str]:
    """Return RDKit canonical isomeric SMILES, or None if invalid."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)


def count_unspecified_chiral_centers(mol: Chem.Mol) -> int:
    """Count unassigned tetrahedral stereocenters (marked ``'?'``) in ``mol``."""
    centers = FindMolChiralCenters(mol, includeUnassigned=True)
    return sum(1 for _, code in centers if code == "?")


def _perceive_ph74_smarts(mol: Chem.Mol) -> Tuple[int, int, int]:
    """SMARTS fallback for pH 7.4 net charge, positive centers, negative centers."""
    pos = (
        len(mol.GetSubstructMatches(_SMARTS["aliph_amine_basic"]))
        + len(mol.GetSubstructMatches(_SMARTS["guanidine_amidine"]))
        + len(mol.GetSubstructMatches(_SMARTS["quat_ammonium"]))
    )
    neg = (
        len(mol.GetSubstructMatches(_SMARTS["carboxylic_acid"]))
        + len(mol.GetSubstructMatches(_SMARTS["sulfonic_phosphonic"]))
        + len(mol.GetSubstructMatches(_SMARTS["tetrazole"]))
        + len(mol.GetSubstructMatches(_SMARTS["acyl_sulfonamide"]))
    )
    return int(pos - neg), int(pos), int(neg)


def perceive_ph74_charge(
    mol_or_smiles: Union[str, Chem.Mol], ph: float = 7.4
) -> Tuple[int, int, int]:
    """
    Estimate dominant ionization state at physiological pH (default 7.4).

    Uses OpenBabel ``OBMol.CorrectForPH(7.4)`` as primary engine and excludes
    adjacent ``(+1, -1)`` dipolar pairs (e.g., N-oxides / nitro groups) when
    counting separate ionic centers. Falls back to RDKit SMARTS rules if
    OpenBabel is unavailable or fails on an exotic structure.

    Returns
    -------
    tuple[int, int, int]
        ``(net_charge, pos_centers, neg_centers)``.
    """
    if isinstance(mol_or_smiles, str):
        smiles = mol_or_smiles
        mol = Chem.MolFromSmiles(smiles)
    else:
        mol = mol_or_smiles
        smiles = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True) if mol is not None else ""

    if mol is None or not smiles:
        return 0, 0, 0

    if _HAS_OPENBABEL:
        try:
            conv = _ob.OBConversion()
            conv.SetInFormat("smi")
            obmol = _ob.OBMol()
            if conv.ReadString(obmol, smiles):
                obmol.CorrectForPH(ph)
                pos_atoms: Dict[int, int] = {}
                neg_atoms: Dict[int, int] = {}
                for atom in _ob.OBMolAtomIter(obmol):
                    q = int(atom.GetFormalCharge())
                    if q > 0:
                        pos_atoms[atom.GetIdx()] = q
                    elif q < 0:
                        neg_atoms[atom.GetIdx()] = -q

                # Exclude internal dipolar pairs (adjacent + and - atoms such as N-oxides)
                dipolar_pos = set()
                dipolar_neg = set()
                for pidx in pos_atoms:
                    patom = obmol.GetAtom(pidx)
                    for nbr in _ob.OBAtomAtomIter(patom):
                        nidx = nbr.GetIdx()
                        if nidx in neg_atoms and nidx not in dipolar_neg:
                            dipolar_pos.add(pidx)
                            dipolar_neg.add(nidx)
                            break

                pos_centers = sum(q for idx, q in pos_atoms.items() if idx not in dipolar_pos)
                neg_centers = sum(q for idx, q in neg_atoms.items() if idx not in dipolar_neg)
                net_q = sum(pos_atoms.values()) - sum(neg_atoms.values())
                return int(net_q), int(pos_centers), int(neg_centers)
        except Exception:
            pass

    return _perceive_ph74_smarts(mol)


def get_macrocycle_ring_size(mol: Chem.Mol, csv_ring_size: float = np.nan) -> int:
    """Return macrocycle ring size from CSV metadata when valid, else largest SSSR ring."""
    if np.isfinite(csv_ring_size) and csv_ring_size >= 12:
        return int(round(csv_ring_size))
    rings = mol.GetRingInfo().AtomRings()
    return max((len(r) for r in rings), default=0)


def classify_macrocycle(
    mol: Chem.Mol,
    mc_sub_amide: float = np.nan,
    mc_tot_amide: float = np.nan,
    amide_ratio: float = np.nan,
) -> str:
    """
    Classify macrocycle into one of six standardized structural classes:
    ``non_peptidic``, ``nme_cyclic_peptide``, ``hybrid_semipeptidic``,
    ``unmethylated_cyclic_peptide``, ``macrolide``, or ``depsipeptide``.
    """
    atom_rings = mol.GetRingInfo().AtomRings()
    mc_ring_atoms = set()
    for ring in atom_rings:
        if len(ring) >= 12:
            mc_ring_atoms.update(ring)

    n_amide_sec = len(mol.GetSubstructMatches(_SMARTS["amide_sec"]))
    n_amide_tert = len(mol.GetSubstructMatches(_SMARTS["amide_tert"]))
    n_aa_nh = len(mol.GetSubstructMatches(_SMARTS["alpha_aa_nh"]))
    n_aa_nme = len(mol.GetSubstructMatches(_SMARTS["alpha_aa_nme"]))
    n_peptoid = len(mol.GetSubstructMatches(_SMARTS["peptoid_unit"]))
    ring_ester = sum(
        1
        for m in mol.GetSubstructMatches(_SMARTS["ester"])
        if m[1] in mc_ring_atoms and m[3] in mc_ring_atoms
    )

    tot_am = mc_tot_amide if np.isfinite(mc_tot_amide) else float(n_amide_sec + n_amide_tert)
    sub_am = mc_sub_amide if np.isfinite(mc_sub_amide) else float(n_amide_tert)
    is_peptidic_ratio = (
        amide_ratio >= 0.55
        if np.isfinite(amide_ratio)
        else (n_aa_nh + n_aa_nme + n_peptoid >= 2)
    )

    if tot_am >= 3 and is_peptidic_ratio:
        if ring_ester >= 1:
            return "depsipeptide"
        if sub_am >= 1 or n_peptoid >= 2:
            return "nme_cyclic_peptide"
        return "unmethylated_cyclic_peptide"
    if tot_am >= 2 and (n_aa_nh + n_aa_nme + n_peptoid >= 1):
        return "hybrid_semipeptidic"
    if ring_ester >= 1 and tot_am == 0:
        return "macrolide"
    return "non_peptidic"


def compute_ecfp4_fingerprints(smiles_list: Sequence[str]) -> List[DataStructs.ExplicitBitVect]:
    """Compute ECFP4 (radius=2, 2048-bit) Morgan fingerprints for a list of SMILES."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES in fingerprint calculation: {smi!r}")
        fps.append(gen.GetFingerprint(mol))
    return fps


def compute_butina_clusters(
    smiles_list: Sequence[str],
    cutoff: float = 0.4,
    fps: Optional[Sequence[DataStructs.ExplicitBitVect]] = None,
) -> np.ndarray:
    """
    Cluster molecules by ECFP4 Tanimoto similarity >= ``cutoff`` using Butina.

    Returns an integer array of cluster IDs aligned with ``smiles_list``.
    """
    if fps is None:
        fps = compute_ecfp4_fingerprints(smiles_list)
    n = len(fps)
    if n == 0:
        return np.empty(0, dtype=int)
    dists: List[float] = []
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend(1.0 - s for s in sims)
    clusters = Butina.ClusterData(dists, n, 1.0 - cutoff, isDistData=True)
    cluster_ids = np.empty(n, dtype=int)
    for cid, members in enumerate(clusters):
        for idx in members:
            cluster_ids[idx] = cid
    return cluster_ids


def parse_overall_csv(csv_path: Union[str, Path] = DEFAULT_OVERALL_CSV) -> pd.DataFrame:
    """
    Load and clean ``Overall.csv`` row-level permeability measurements.

    Applies whitespace stripping, sentinel filtering (``<= -900``), mislabeled
    ``Endpoint == "ER"`` removal, and ``<``/``>`` censoring removal (retaining
    ``exact`` and ``mean±SD`` numeric entries).
    """
    df = pd.read_csv(csv_path, na_values=_NA_VALUES, keep_default_na=True)
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip()
        df.loc[df[col].isin(["", "nan", "None", "NA", "N/A"]), col] = np.nan

    df["std_val"] = pd.to_numeric(df["Standardized_Value"], errors="coerce")
    val_str = df["Value"].fillna("").astype(str).str.strip()
    df["val_type"] = "exact"
    df.loc[val_str.str.contains(r"±", regex=True), "val_type"] = "mean_pm_sd"
    df.loc[val_str.str.contains(r"<|≤", regex=True), "val_type"] = "left_censored"
    df.loc[val_str.str.contains(r">|≥", regex=True), "val_type"] = "right_censored"

    # Canonicalize unique SMILES once
    unique_raw = df["Standardise_SMILES"].dropna().unique()
    smi_map: Dict[str, Optional[str]] = {s: canonicalize_smiles(s) for s in unique_raw}
    df["can_smiles"] = df["Standardise_SMILES"].map(smi_map)

    return df


def _annotate_molecules(
    smiles_list: Sequence[str],
    meta_df: pd.DataFrame,
    butina_map: Dict[str, int],
) -> pd.DataFrame:
    """Compute molecule-level structural, ionization, and cluster annotations."""
    records: List[Dict[str, Any]] = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        meta = meta_df.loc[smi] if smi in meta_df.index else None
        mw = float(Descriptors.MolWt(mol))
        ha = int(mol.GetNumHeavyAtoms())
        n_frags = len(Chem.GetMolFrags(mol))
        n_unspec = count_unspecified_chiral_centers(mol)
        ik = Chem.MolToInchiKey(mol)
        ph74_q, ph74_pos, ph74_neg = perceive_ph74_charge(smi)

        mc_ring = float(meta["Macrocycle_Ring_Size"]) if meta is not None else np.nan
        mc_sub = float(meta["Macrocycle_Substituted_Amide_Count"]) if meta is not None else np.nan
        mc_tot = float(meta["Macrocycle_Overall_Amide_Count"]) if meta is not None else np.nan
        am_ratio = float(meta["Amide_Ratio"]) if meta is not None else np.nan

        chem_class = classify_macrocycle(
            mol, mc_sub_amide=mc_sub, mc_tot_amide=mc_tot, amide_ratio=am_ratio
        )
        ring_size = get_macrocycle_ring_size(mol, mc_ring)
        records.append(
            {
                "smiles": smi,
                "inchikey": ik,
                "heavy_atoms": ha,
                "n_frags": n_frags,
                "n_chiral_unspec": n_unspec,
                "mw": mw,
                "is_bro5": bool(mw > 500.0),
                "ring_size": int(ring_size),
                "chem_class": chem_class,
                "ph74_charge": int(ph74_q),
                "ph74_pos_centers": int(ph74_pos),
                "ph74_neg_centers": int(ph74_neg),
                "butina_cluster": int(butina_map[smi]),
            }
        )
    return pd.DataFrame(records)


def _charge_bucket(q: int) -> str:
    if q > 0:
        return "pos"
    if q < 0:
        return "neg"
    return "neut"


def _stratified_sample_from_pool(
    pool: pd.DataFrame,
    target_n: int,
    max_per_cluster: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Deterministically sample up to ``target_n`` molecules from ``pool`` with a
    per-Butina-cluster cap, stratified across permeability quintiles and pH 7.4 charge.
    """
    pool = pool.copy()
    pool["y_quintile"] = pd.qcut(pool["y"], q=5, labels=False, duplicates="drop")
    pool["q_bucket"] = pool["ph74_charge"].map(_charge_bucket)
    pool["strat_key"] = pool["y_quintile"].astype(str) + "_" + pool["q_bucket"]

    selected_parts: List[pd.DataFrame] = []
    # First pass: cap each cluster at max_per_cluster, sampling proportionally across strata
    for cid, grp in sorted(pool.groupby("butina_cluster"), key=lambda kv: kv[0]):
        if len(grp) <= max_per_cluster:
            selected_parts.append(grp)
            continue
        # Stratified draw inside large cluster
        strata_groups = {k: g.index.to_numpy().copy() for k, g in grp.groupby("strat_key")}
        for k in strata_groups:
            rng.shuffle(strata_groups[k])
        chosen: List[int] = []
        # Round-robin proportional allocation across strata
        keys = sorted(strata_groups.keys())
        ptrs = {k: 0 for k in keys}
        # Weight order by stratum size descending for balanced representation
        keys_ordered = sorted(keys, key=lambda k: (-len(strata_groups[k]), k))
        while len(chosen) < max_per_cluster:
            progressed = False
            for k in keys_ordered:
                if len(chosen) >= max_per_cluster:
                    break
                if ptrs[k] < len(strata_groups[k]):
                    chosen.append(int(strata_groups[k][ptrs[k]]))
                    ptrs[k] += 1
                    progressed = True
            if not progressed:
                break
        selected_parts.append(pool.loc[chosen])

    sampled = pd.concat(selected_parts, ignore_index=False)

    # If capped total < target_n (e.g. Non-Rzepiela 249 -> 250), top up from remaining pool
    if len(sampled) < target_n:
        need = target_n - len(sampled)
        rem = pool.drop(index=sampled.index)
        if len(rem) > 0:
            # Prefer underrepresented strata
            rem_idx = rem.index.to_numpy().copy()
            rng.shuffle(rem_idx)
            sampled = pd.concat([sampled, rem.loc[rem_idx[:need]]], ignore_index=False)
    elif len(sampled) > target_n:
        # Stratified downsample to target_n while keeping every cluster represented (>=1)
        keep_idx: List[int] = []
        extra_candidates: List[int] = []
        for cid, grp in sorted(sampled.groupby("butina_cluster"), key=lambda kv: kv[0]):
            idxs = grp.index.to_numpy().copy()
            rng.shuffle(idxs)
            keep_idx.append(int(idxs[0]))
            extra_candidates.extend(int(i) for i in idxs[1:])
        need_extra = target_n - len(keep_idx)
        if need_extra > 0:
            # Stratify extra draw across strat_key
            cand_df = sampled.loc[extra_candidates]
            strata_groups = {k: g.index.to_numpy().copy() for k, g in cand_df.groupby("strat_key")}
            for k in strata_groups:
                rng.shuffle(strata_groups[k])
            keys_ordered = sorted(strata_groups.keys(), key=lambda k: (-len(strata_groups[k]), k))
            ptrs = {k: 0 for k in keys_ordered}
            while len(keep_idx) < target_n:
                progressed = False
                for k in keys_ordered:
                    if len(keep_idx) >= target_n:
                        break
                    if ptrs[k] < len(strata_groups[k]):
                        keep_idx.append(int(strata_groups[k][ptrs[k]]))
                        ptrs[k] += 1
                        progressed = True
                if not progressed:
                    break
        sampled = sampled.loc[keep_idx[:target_n]]

    return sampled.drop(columns=["y_quintile", "q_bucket", "strat_key"]).reset_index(drop=True)


def _select_test_clusters(
    subset: pd.DataFrame,
    target_test_per_source: int = 50,
    rng: np.random.Generator | None = None,
) -> set[int]:
    """
    Hold out entire Butina clusters for the test set, balancing Rzepiela and Non-Rzepiela
    while matching permeability distribution across selected clusters.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    test_clusters: set[int] = set()
    for is_rz_flag in [False, True]:
        sub = subset[subset["is_rzepiela"] == is_rz_flag]
        cl_stats = (
            sub.groupby("butina_cluster")
            .agg(n=("y", "count"), y_med=("y", "median"))
            .reset_index()
            .sort_values("y_med")
            .reset_index(drop=True)
        )
        # Exclude single huge clusters if holding out would overshoot heavily, unless needed
        eligible = cl_stats[cl_stats["n"] <= 15].copy()
        if eligible["n"].sum() < target_test_per_source:
            eligible = cl_stats.copy()

        # Bin clusters by median permeability into 5 quantile strata and sample round-robin
        n_bins = min(5, len(eligible))
        eligible["bin"] = pd.qcut(
            eligible["y_med"].rank(method="first"), q=n_bins, labels=False
        )
        bins: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        for _, r in eligible.iterrows():
            bins[int(r["bin"])].append((int(r["butina_cluster"]), int(r["n"])))
        for b in bins:
            rng.shuffle(bins[b])

        chosen_n = 0
        # Order bins center-out / interleaved to balance low, mid, high permeability
        bin_order = list(range(n_bins))
        while chosen_n < target_test_per_source:
            progressed = False
            for b in bin_order:
                if chosen_n >= target_test_per_source:
                    break
                if not bins[b]:
                    continue
                # Pick first cluster that keeps us close to target_test_per_source
                picked_idx = None
                for idx, (cid, sz) in enumerate(bins[b]):
                    if chosen_n + sz <= target_test_per_source + 2:
                        picked_idx = idx
                        break
                if picked_idx is None and chosen_n < target_test_per_source - 4:
                    picked_idx = 0
                if picked_idx is not None:
                    cid, sz = bins[b].pop(picked_idx)
                    test_clusters.add(cid)
                    chosen_n += sz
                    progressed = True
            if not progressed:
                break

    return test_clusters


def compute_train_test_1nn_stats(
    train_smiles: Sequence[str], test_smiles: Sequence[str]
) -> Dict[str, float]:
    """Compute ECFP4 1-NN Tanimoto similarity distribution from test to train."""
    tr_fps = compute_ecfp4_fingerprints(train_smiles)
    te_fps = compute_ecfp4_fingerprints(test_smiles)
    nns = np.array(
        [max(DataStructs.BulkTanimotoSimilarity(fp, tr_fps)) for fp in te_fps],
        dtype=float,
    )
    return {
        "n_train": int(len(train_smiles)),
        "n_test": int(len(test_smiles)),
        "nn_median": float(np.median(nns)),
        "nn_mean": float(np.mean(nns)),
        "nn_p75": float(np.percentile(nns, 75)),
        "nn_p95": float(np.percentile(nns, 95)),
        "nn_max": float(np.max(nns)),
        "frac_ge_0_70": float(np.mean(nns >= 0.70)),
        "frac_ge_0_85": float(np.mean(nns >= 0.85)),
    }


def build_pampa_and_caco2_datasets(
    csv_path: Union[str, Path] = DEFAULT_OVERALL_CSV,
    output_dir: Union[str, Path] = DEFAULT_OUTPUT_DIR,
    n_subset: int = 500,
    max_per_rz_cluster: int = 14,
    max_heavy_atoms: int = 90,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Parse ``Overall.csv``, apply all data-hygiene filters, construct the
    stratified cluster-split ``pampa_subset_500.csv`` and external validation
    ``caco2_passive_ext.csv``, and write both to ``output_dir``.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    raw_df = parse_overall_csv(csv_path)

    # Global Butina(T>=0.4) clustering across all unique valid canonical SMILES
    all_unique_smis = sorted(raw_df["can_smiles"].dropna().unique())
    all_fps = compute_ecfp4_fingerprints(all_unique_smis)
    all_cids = compute_butina_clusters(all_unique_smis, cutoff=0.4, fps=all_fps)
    butina_map = {smi: int(cid) for smi, cid in zip(all_unique_smis, all_cids)}

    # Molecule-level metadata lookup (first occurrence per can_smiles)
    meta_cols = [
        "ID",
        "Source",
        "Macrocycle_Ring_Size",
        "Macrocycle_Substituted_Amide_Count",
        "Macrocycle_Overall_Amide_Count",
        "Amide_Ratio",
    ]
    meta_df = (
        raw_df.dropna(subset=["can_smiles"])
        .drop_duplicates(subset=["can_smiles"])
        .set_index("can_smiles")[meta_cols]
    )

    # Clean Log P* measurements (drop ER mislabels, <= -900 sentinels, </> censored)
    clean_logp = raw_df[
        raw_df["Standardized_Endpoint"].fillna("").str.startswith("Log P")
        & (raw_df["Endpoint"] != "ER")
        & (raw_df["std_val"].notna())
        & (raw_df["std_val"] > -900.0)
        & (~raw_df["val_type"].isin(["left_censored", "right_censored"]))
        & raw_df["can_smiles"].notna()
    ].copy()

    # 1. Clean PAMPA pool (Log Peff + Log Papp, excluding exact Rzepiela -8.000 floor)
    is_rz_row = clean_logp["Source"] == RZEPIELA_SOURCE
    pampa_rows = clean_logp[
        (clean_logp["Assay"] == "PAMPA")
        & (clean_logp["Standardized_Endpoint"].isin(["Log Peff", "Log Papp"]))
        & (~(is_rz_row & (clean_logp["std_val"] == -8.0)))
    ].copy()
    pampa_rows["is_rzepiela"] = pampa_rows["Source"] == RZEPIELA_SOURCE

    pampa_agg = (
        pampa_rows.groupby("can_smiles")
        .agg(
            y=("std_val", "median"),
            n_measurements=("std_val", "count"),
            y_spread=("std_val", lambda s: float(s.max() - s.min())),
            endpoint_type=("Standardized_Endpoint", "first"),
            is_rzepiela=("is_rzepiela", "any"),
            id=("ID", "first"),
            source=("Source", "first"),
        )
        .reset_index()
        .rename(columns={"can_smiles": "smiles"})
    )

    pampa_ann = _annotate_molecules(pampa_agg["smiles"].tolist(), meta_df, butina_map)
    pampa_full = pampa_agg.merge(pampa_ann, on="smiles", how="inner")

    # Apply 3D-defined & compute-budget filters
    n_pampa_clean_total = len(pampa_full)
    pampa_3d = pampa_full[
        (pampa_full["n_frags"] == 1)
        & (pampa_full["n_chiral_unspec"] == 0)
    ].copy()
    n_pampa_3d_total = len(pampa_3d)
    pampa_eligible = pampa_3d[pampa_3d["heavy_atoms"] <= max_heavy_atoms].reset_index(drop=True)
    n_pampa_eligible = len(pampa_eligible)

    # Stratified N=500 sample: ~250 Non-Rzepiela + ~250 Rzepiela (capped <=14/cluster)
    n_rz_target = n_subset // 2
    n_nonrz_target = n_subset - n_rz_target

    rz_pool = pampa_eligible[pampa_eligible["is_rzepiela"]].copy()
    nonrz_pool = pampa_eligible[~pampa_eligible["is_rzepiela"]].copy()

    rz_sampled = _stratified_sample_from_pool(
        rz_pool, target_n=n_rz_target, max_per_cluster=max_per_rz_cluster, rng=rng
    )
    nonrz_sampled = _stratified_sample_from_pool(
        nonrz_pool, target_n=n_nonrz_target, max_per_cluster=max_per_rz_cluster, rng=rng
    )
    subset_500 = pd.concat([nonrz_sampled, rz_sampled], ignore_index=True)
    subset_500 = subset_500.sort_values(["is_rzepiela", "butina_cluster", "smiles"]).reset_index(
        drop=True
    )

    # Held-out Butina-cluster test split (~20%, ~100 mols, balanced Rz vs Non-Rz)
    test_clusters = _select_test_clusters(subset_500, target_test_per_source=50, rng=rng)
    subset_500["split"] = np.where(
        subset_500["butina_cluster"].isin(test_clusters), "test", "train"
    )

    # Verify zero cluster overlap between train and test
    train_mask = subset_500["split"] == "train"
    test_mask = subset_500["split"] == "test"
    train_clusters = set(subset_500.loc[train_mask, "butina_cluster"])
    test_clusters_actual = set(subset_500.loc[test_mask, "butina_cluster"])
    assert len(train_clusters & test_clusters_actual) == 0, "Cluster leak between train and test!"

    # 5-fold StratifiedGroupKFold on train only (grouped strictly by butina_cluster)
    subset_500["cv_fold"] = -1
    train_df = subset_500.loc[train_mask].copy()
    y_quint = pd.qcut(train_df["y"], q=5, labels=False, duplicates="drop").astype(int)
    strat_label = train_df["is_rzepiela"].astype(int) * 5 + y_quint
    sgkf = StratifiedGroupKFold(n_splits=5)
    fold_assignments = np.full(len(train_df), -1, dtype=int)
    for fold_idx, (_, val_idx) in enumerate(
        sgkf.split(train_df, strat_label, groups=train_df["butina_cluster"])
    ):
        fold_assignments[val_idx] = fold_idx
    subset_500.loc[train_mask, "cv_fold"] = fold_assignments
    assert (subset_500.loc[train_mask, "cv_fold"] >= 0).all(), "Unassigned train CV fold!"

    # Verify zero cluster overlap across CV folds
    for f1 in range(5):
        c1 = set(subset_500.loc[subset_500["cv_fold"] == f1, "butina_cluster"])
        for f2 in range(f1 + 1, 5):
            c2 = set(subset_500.loc[subset_500["cv_fold"] == f2, "butina_cluster"])
            assert len(c1 & c2) == 0, f"Cluster leak between fold {f1} and fold {f2}!"

    # 2. External Caco-2 Passive-Enriched Validation Set:
    #    Log Papp AB+  U  (Log Papp AB where median ER <= 2.0)
    caco_er_rows = raw_df[
        (raw_df["Assay"] == "Caco-2")
        & (raw_df["Standardized_Endpoint"] == "ER")
        & (raw_df["std_val"].notna())
        & (~raw_df["val_type"].isin(["left_censored", "right_censored"]))
        & raw_df["can_smiles"].notna()
    ]
    caco_er_med = caco_er_rows.groupby("can_smiles")["std_val"].median()

    caco_abp_rows = clean_logp[
        (clean_logp["Assay"] == "Caco-2")
        & (clean_logp["Standardized_Endpoint"] == "Log Papp AB+")
    ]
    caco_ab_rows = clean_logp[
        (clean_logp["Assay"] == "Caco-2")
        & (clean_logp["Standardized_Endpoint"] == "Log Papp AB")
    ]
    caco_abp_agg = caco_abp_rows.groupby("can_smiles").agg(
        y=("std_val", "median"),
        n_measurements=("std_val", "count"),
        id=("ID", "first"),
        source=("Source", "first"),
    )
    caco_abp_agg["endpoint_type"] = "Log Papp AB+"

    caco_ab_agg = caco_ab_rows.groupby("can_smiles").agg(
        y=("std_val", "median"),
        n_measurements=("std_val", "count"),
        id=("ID", "first"),
        source=("Source", "first"),
    )
    caco_ab_agg["endpoint_type"] = "Log Papp AB"
    passive_ab_smis = caco_ab_agg.index.intersection(caco_er_med[caco_er_med <= 2.0].index)
    caco_ab_pass = caco_ab_agg.loc[passive_ab_smis].copy()
    caco_ab_pass["er_median"] = caco_er_med.loc[passive_ab_smis]

    # Prefer Log Papp AB+ when molecule has both AB+ and passive AB
    only_ab_pass = caco_ab_pass.loc[caco_ab_pass.index.difference(caco_abp_agg.index)].copy()
    caco_abp_copy = caco_abp_agg.copy()
    caco_abp_copy["er_median"] = caco_er_med.reindex(caco_abp_copy.index)

    caco_combined = (
        pd.concat([caco_abp_copy, only_ab_pass], axis=0)
        .reset_index()
        .rename(columns={"can_smiles": "smiles"})
    )
    caco_ann = _annotate_molecules(caco_combined["smiles"].tolist(), meta_df, butina_map)
    caco_full = caco_combined.merge(caco_ann, on="smiles", how="inner")
    n_caco_clean_total = len(caco_full)

    caco_ext = caco_full[
        (caco_full["n_frags"] == 1)
        & (caco_full["n_chiral_unspec"] == 0)
        & (caco_full["heavy_atoms"] <= max_heavy_atoms)
    ].sort_values(["endpoint_type", "smiles"]).reset_index(drop=True)

    pampa_train_iks = set(subset_500.loc[train_mask, "inchikey"])
    pampa_all_iks = set(subset_500["inchikey"])
    caco_ext["in_pampa_train"] = caco_ext["inchikey"].isin(pampa_train_iks)
    caco_ext["in_pampa_subset"] = caco_ext["inchikey"].isin(pampa_all_iks)
    caco_ext["is_rzepiela"] = False

    # Reorder columns cleanly
    pampa_cols = [
        "id",
        "smiles",
        "inchikey",
        "y",
        "endpoint_type",
        "is_rzepiela",
        "source",
        "n_measurements",
        "y_spread",
        "chem_class",
        "ph74_charge",
        "ph74_pos_centers",
        "ph74_neg_centers",
        "mw",
        "heavy_atoms",
        "is_bro5",
        "ring_size",
        "n_chiral_unspec",
        "butina_cluster",
        "split",
        "cv_fold",
    ]
    subset_500 = subset_500[pampa_cols]

    caco_cols = [
        "id",
        "smiles",
        "inchikey",
        "y",
        "endpoint_type",
        "er_median",
        "is_rzepiela",
        "source",
        "n_measurements",
        "chem_class",
        "ph74_charge",
        "ph74_pos_centers",
        "ph74_neg_centers",
        "mw",
        "heavy_atoms",
        "is_bro5",
        "ring_size",
        "n_chiral_unspec",
        "butina_cluster",
        "in_pampa_train",
        "in_pampa_subset",
    ]
    caco_ext = caco_ext[caco_cols]

    pampa_out_path = out_dir / "pampa_subset_500.csv"
    caco_out_path = out_dir / "caco2_passive_ext.csv"
    subset_500.to_csv(pampa_out_path, index=False)
    caco_ext.to_csv(caco_out_path, index=False)

    leakage_stats = compute_train_test_1nn_stats(
        subset_500.loc[train_mask, "smiles"].tolist(),
        subset_500.loc[test_mask, "smiles"].tolist(),
    )

    return {
        "pampa_path": str(pampa_out_path),
        "caco2_path": str(caco_out_path),
        "n_raw_rows": int(len(raw_df)),
        "n_pampa_clean_total": int(n_pampa_clean_total),
        "n_pampa_3d_total": int(n_pampa_3d_total),
        "n_pampa_eligible_ha90": int(n_pampa_eligible),
        "n_subset": int(len(subset_500)),
        "n_subset_rzepiela": int(subset_500["is_rzepiela"].sum()),
        "n_subset_non_rzepiela": int((~subset_500["is_rzepiela"]).sum()),
        "n_subset_clusters": int(subset_500["butina_cluster"].nunique()),
        "n_train": int(train_mask.sum()),
        "n_test": int(test_mask.sum()),
        "n_test_rzepiela": int(subset_500.loc[test_mask, "is_rzepiela"].sum()),
        "n_test_non_rzepiela": int((~subset_500.loc[test_mask, "is_rzepiela"]).sum()),
        "n_train_clusters": int(len(train_clusters)),
        "n_test_clusters": int(len(test_clusters_actual)),
        "cv_fold_counts": subset_500.loc[train_mask, "cv_fold"].value_counts().sort_index().to_dict(),
        "chem_class_counts": subset_500["chem_class"].value_counts().to_dict(),
        "ph74_charge_counts": subset_500["ph74_charge"].value_counts().sort_index().to_dict(),
        "n_bro5": int(subset_500["is_bro5"].sum()),
        "n_caco2_clean_total": int(n_caco_clean_total),
        "n_caco2_ext": int(len(caco_ext)),
        "n_caco2_in_pampa_train": int(caco_ext["in_pampa_train"].sum()),
        "n_caco2_zero_shot": int((~caco_ext["in_pampa_train"]).sum()),
        "train_test_1nn_tanimoto": leakage_stats,
    }


if __name__ == "__main__":
    import json

    summary = build_pampa_and_caco2_datasets()
    print(json.dumps(summary, indent=2))
