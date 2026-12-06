#!/usr/bin/env python3
"""
Comprehensive Medicinal Chemistry Quantitative Analysis Suite (Analyses A-G)
Across 12,114 Macrocycles (+ 426 Experimental Hydration Compounds):
  - 3,444 PAMPA macrocycles (3,220 Rzepiela + 224 External)
  - 757 Cellular Caco-2/MDCK macrocycles (incl. N=138 P-gp ER cohort)
  - 7,913 Strictly Train-Disjoint CycPeptMPDB cyclic peptides (+ 385 monomers)
  - 426 Experimental Hydration Free-Energy (Delta G_hyd) small molecules

Writes verified CSV & JSON tables into scratch/medchem_review/.
"""
from __future__ import annotations

import ast
import json
import math
import os
import pickle
import sys
import time
import warnings
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, Lipinski, rdMolDescriptors, rdMMPA
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "scratch" / "medchem_review"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------
def clean_json(obj: Any) -> Any:
    """Recursively convert numpy/pandas scalars to native JSON-safe types."""
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return round(val, 6)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if pd.isna(obj):
        return None
    return obj


def safe_median(s) -> Optional[float]:
    arr = np.asarray(s, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if len(arr) else None


def safe_mean(s) -> Optional[float]:
    arr = np.asarray(s, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if len(arr) else None


def safe_iqr(s) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    arr = np.asarray(s, dtype=float)
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        return None, None, None
    q25, q75 = np.percentile(arr, [25, 75])
    return float(q75 - q25), float(q25), float(q75)


def max_ring_size(mol: Chem.Mol) -> int:
    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    if not atom_rings:
        return 0
    return max(len(r) for r in atom_rings)


# SMARTS definitions (compiled once)
SMARTS = {
    "amide_any": Chem.MolFromSmarts("[CX3](=[OX1])[NX3]"),
    "amide_nh": Chem.MolFromSmarts("[CX3](=[OX1])[NX3H1]"),
    "amide_nh2": Chem.MolFromSmarts("[CX3](=[OX1])[NX3H2]"),
    "amide_nme": Chem.MolFromSmarts("[CX3](=[OX1])[NX3H0]([CH3])"),
    "amide_tert": Chem.MolFromSmarts("[CX3](=[OX1])[NX3H0]([#6])[#6]"),
    "ester": Chem.MolFromSmarts("[CX3](=[OX1])[OX2H0][#6]"),
    "sulfonamide": Chem.MolFromSmarts("[SX4](=[OX1])(=[OX1])[NX3]"),
    "sulfonamide_nh": Chem.MolFromSmarts("[SX4](=[OX1])(=[OX1])[NX3H1,NX3H2]"),
    "urea_carbamate": Chem.MolFromSmarts("[NX3][CX3](=[OX1])[NX3,OX2]"),
    "aliph_oh": Chem.MolFromSmarts("[CX4][OX2H1]"),
    "phenol_oh": Chem.MolFromSmarts("c[OX2H1]"),
    "cooh": Chem.MolFromSmarts("[CX3](=[OX1])[OX2H1,OX1-]"),
    "prim_nh2": Chem.MolFromSmarts("[NX3H2;!$(NC=O);!$(NS=O);!$(Nc)]"),
    "heteroaryl_nh": Chem.MolFromSmarts("[nH]"),
    # Amine chemotypes for Analysis F
    "morpholine": Chem.MolFromSmarts("C1COCCN1"),
    "piperazine": Chem.MolFromSmarts("C1CNCCN1"),
    "piperidine": Chem.MolFromSmarts("C1CCNCC1"),
    "pyrrolidine": Chem.MolFromSmarts("C1CCNC1"),
    "beta_fluoroamine": Chem.MolFromSmarts("[NX3;!$(NC=O);!$(NS=O);!$(Nc)][CX4][CX4]([F])"),
    "alpha_cf3_amine": Chem.MolFromSmarts("[NX3;!$(NC=O);!$(NS=O);!$(Nc)][CX4][CX4](F)(F)F"),
    "benzylamine": Chem.MolFromSmarts("c[CH2][NX3;!$(NC=O);!$(NS=O);!$(Nc)]"),
    "aniline": Chem.MolFromSmarts("c[NX3H2,NX3H1;!$(NC=O);!$(NS=O)]"),
    "guanidine_amidine": Chem.MolFromSmarts("[NX3,NX2]=[CX3]([NX3])[NX3,#6]"),
    "basic_aliph_amine": Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(Nc);!$(N=C);!$(N#C);!$([N+](=O)[O-])]"),
    "pyridine_azine": Chem.MolFromSmarts("[nX2]"),
}


def get_macrocycle_ring_atoms(mol: Chem.Mol) -> set:
    ri = mol.GetRingInfo()
    rings = [r for r in ri.AtomRings() if len(r) >= 12]
    if not rings:
        rings = list(ri.AtomRings())
    if not rings:
        return set()
    # Largest ring (macrocycle ring)
    largest = max(rings, key=len)
    return set(largest)


def classify_chemotype(mol: Chem.Mol) -> Tuple[str, Dict[str, int]]:
    """Mutually exclusive med-chem macrocycle chemotype taxonomy."""
    macro_atoms = get_macrocycle_ring_atoms(mol)

    # Check ring ester (depsipeptide / macrolactone): both carbonyl C and ester O in macrocycle ring
    ester_matches = mol.GetSubstructMatches(SMARTS["ester"])
    ring_ester = any(m[0] in macro_atoms and m[2] in macro_atoms for m in ester_matches)
    n_ester = len(ester_matches)

    # Check ring sulfonamide: S and N in macrocycle ring
    sulf_matches = mol.GetSubstructMatches(SMARTS["sulfonamide"])
    ring_sulf = any(m[0] in macro_atoms and m[3] in macro_atoms for m in sulf_matches)
    n_sulf = len(sulf_matches)

    # Count amides (excluding urea/carbamate double counting approximately by distinct carbonyl C)
    amide_matches = mol.GetSubstructMatches(SMARTS["amide_any"])
    amide_cs = {m[0] for m in amide_matches}
    n_amide = len(amide_cs)
    n_amide_nh = len({m[0] for m in mol.GetSubstructMatches(SMARTS["amide_nh"])})
    n_amide_nme = len({m[0] for m in mol.GetSubstructMatches(SMARTS["amide_nme"])})
    n_amide_tert = len({m[0] for m in mol.GetSubstructMatches(SMARTS["amide_tert"])})

    # Mutually exclusive priority taxonomy
    if ring_ester:
        ctype = "Depsipeptides / Macrolactones"
    elif n_sulf >= 1:
        ctype = "Sulfonamide Macrocycles"
    elif n_amide >= 3 and n_amide_nme >= 1:
        ctype = "N-Methylated Cyclic Peptides (>=3 amides, >=1 N-Me)"
    elif n_amide >= 3 and n_amide_nme == 0:
        ctype = "Unmethylated Cyclic Peptides (>=3 amides, 0 N-Me)"
    elif n_amide == 2:
        ctype = "Semi-Peptidic Macrocycles (2 amides)"
    else:
        ctype = "Non-Peptidic Macrocycles (<=1 amide)"

    return ctype, {
        "n_amide": n_amide,
        "n_amide_nh": n_amide_nh,
        "n_amide_nme": n_amide_nme,
        "n_amide_tert": n_amide_tert,
        "n_ester": n_ester,
        "ring_ester": int(ring_ester),
        "n_sulfonamide": n_sulf,
        "ring_sulfonamide": int(ring_sulf),
    }


def ring_size_bin(r: float) -> str:
    if pd.isna(r):
        return "Unknown"
    r = int(round(r))
    if r < 12:
        return "<12"
    if r == 12:
        return "12"
    if r == 13:
        return "13"
    if r == 14:
        return "14"
    if r == 15:
        return "15"
    if 16 <= r <= 18:
        return "16-18"
    if 19 <= r <= 24:
        return "19-24"
    return ">=25"


def compute_2d_basic(mol: Chem.Mol) -> Dict[str, Any]:
    mw = Descriptors.MolWt(mol)
    tpsa = rdMolDescriptors.CalcTPSA(mol)
    clogp = Descriptors.MolLogP(mol)
    hbd = rdMolDescriptors.CalcNumHBD(mol)
    hba = rdMolDescriptors.CalcNumHBA(mol)
    fsp3 = rdMolDescriptors.CalcFractionCSP3(mol)
    rotb = rdMolDescriptors.CalcNumRotatableBonds(mol)
    rsize = max_ring_size(mol)
    n_n = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 7)
    n_o = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 8)
    no_cnt = n_n + n_o
    is_bro5_ro5 = int((mw > 500) or (clogp > 5.0) or (hbd > 5) or (hba > 10))
    is_bro5_mw = int(mw > 500)
    ctype, cinfo = classify_chemotype(mol)
    return {
        "mw": mw,
        "tpsa": tpsa,
        "clogp": clogp,
        "hbd": hbd,
        "hba": hba,
        "fsp3": fsp3,
        "rotb": rotb,
        "ring": rsize,
        "n_N": n_n,
        "n_O": n_o,
        "n_plus_o": no_cnt,
        "is_bro5": is_bro5_ro5,
        "is_bro5_mw": is_bro5_mw,
        "chemotype": ctype,
        **cinfo,
    }


def compute_3d_pmi_amph_for_ext(ext_df: pd.DataFrame) -> pd.DataFrame:
    """Compute PMI (npr1, npr2) and amphiphilic moment from ext_ensembles_757.pkl."""
    pkl_path = ROOT / "scratch" / "cross_assay" / "ext_ensembles_757.pkl"
    with open(pkl_path, "rb") as fp:
        ens = pickle.load(fp)
    assert len(ens) == len(ext_df), f"ext_ensembles len mismatch: {len(ens)} vs {len(ext_df)}"

    npr1_arr = np.full(len(ext_df), np.nan)
    npr2_arr = np.full(len(ext_df), np.nan)
    amph_arr = np.full(len(ext_df), np.nan)

    for idx, rec in enumerate(ens):
        coords_all = rec.get("coords")
        Z = np.asarray(rec.get("Z", []), dtype=np.int32)
        E_gas = np.asarray(rec.get("E_gas", []), dtype=np.float64)
        if coords_all is None or len(coords_all) == 0 or len(Z) == 0:
            continue
        coords_all = np.asarray(coords_all, dtype=np.float64)
        if coords_all.ndim == 2:
            coords_all = coords_all[None, :, :]
        # Use Boltzmann-weighted lowest-energy gas/membrane conformers (kT = 2.5 kcal/mol, matching mem)
        if len(E_gas) == len(coords_all) and np.all(np.isfinite(E_gas)):
            dE = E_gas - np.min(E_gas)
            w = np.exp(-dE / 2.5)
            w = w / w.sum()
        else:
            w = np.ones(len(coords_all)) / len(coords_all)

        # Polar atoms: N, O, F, S, P (or H attached to N/O)
        # Approximate polar H via distance < 1.2 A to N/O on lowest-energy conf
        c0 = coords_all[int(np.argmin(E_gas)) if len(E_gas) == len(coords_all) else 0]
        is_no = np.isin(Z, [7, 8])
        is_polar = np.isin(Z, [7, 8, 9, 15, 16])
        if is_no.any():
            h_idx = np.where(Z == 1)[0]
            no_idx = np.where(is_no)[0]
            if len(h_idx):
                dmat = np.linalg.norm(c0[h_idx, None, :] - c0[None, no_idx, :], axis=-1)
                polar_h = h_idx[dmat.min(axis=1) < 1.25]
                is_polar[polar_h] = True
        is_apolar = ~is_polar

        n1_c, n2_c, am_c = [], [], []
        # Take up to top 8 lowest-energy conformers for speed
        top_k = np.argsort(E_gas)[:8] if len(E_gas) == len(coords_all) else np.arange(min(8, len(coords_all)))
        wk = w[top_k]
        wk = wk / wk.sum()
        for ci in top_k:
            X = coords_all[ci]
            cen = X.mean(axis=0)
            rc = X - cen
            # Principal moments of inertia (unit mass per heavy atom or all atoms)
            # Match extract_physics_v2: Inertia tensor
            r2 = np.sum(rc ** 2, axis=1)
            I = np.eye(3) * r2.sum() - (rc.T @ rc)
            evals = np.sort(np.linalg.eigvalsh(I))
            n1_c.append(float(evals[0] / (evals[2] + 1e-9)))
            n2_c.append(float(evals[1] / (evals[2] + 1e-9)))
            if is_polar.any() and is_apolar.any():
                cp = X[is_polar].mean(axis=0)
                ca = X[is_apolar].mean(axis=0)
                am_c.append(float(np.linalg.norm(cp - ca)))
            else:
                am_c.append(0.0)
        npr1_arr[idx] = float(np.dot(wk, n1_c))
        npr2_arr[idx] = float(np.dot(wk, n2_c))
        amph_arr[idx] = float(np.dot(wk, am_c))

    out = ext_df.copy()
    out["npr1_mem"] = npr1_arr
    out["npr2_mem"] = npr2_arr
    out["amph_moment_mem"] = amph_arr
    return out


# ---------------------------------------------------------------------------
# Load & Prepare All Datasets
# ---------------------------------------------------------------------------
def load_all_datasets() -> Dict[str, Any]:
    t0 = time.time()
    print("[1/8] Loading all workspace datasets...", flush=True)
    clean = pd.read_csv(ROOT / "scratch/medchem_review/ref_tables/clean.csv")
    series = pd.read_csv(ROOT / "scratch/medchem_review/ref_tables/series_defs.csv")
    ph74 = pd.read_csv(ROOT / "scratch/medchem_review/ref_tables/ph74.csv")
    f2d = pd.read_csv(ROOT / "scratch/hc/features_2d_3444.csv")
    p2 = pd.read_csv(ROOT / "scratch/hc/physics_v2_3444.csv")
    p3 = pd.read_csv(ROOT / "scratch/hc/track_phys3d/phys3d_v3_3444.csv")
    p5 = pd.read_csv(ROOT / "scratch/hc/track_phys3d/phys3d_pmf_v5_3444.csv")

    # Merge 3,444 master table
    df3 = (
        clean.merge(ph74, on="InchiKey", how="left")
        .merge(
            series[
                [
                    "InchiKey",
                    "A_ring_skeleton",
                    "B_ring_walk_with_substituent_sites",
                    "C_amide_segment_sequence",
                    "E_old_scaf",
                ]
            ],
            on="InchiKey",
            how="left",
        )
        .merge(
            f2d.drop(columns=[c for c in ["tpsa", "hbd"] if c in f2d.columns]),
            on="InchiKey",
            how="left",
        )
        .merge(p2, on="InchiKey", how="left")
        .merge(p3, on="InchiKey", how="left")
        .merge(p5, on="InchiKey", how="left")
    )
    df3["ik14"] = df3["InchiKey"].str.split("-").str[0]
    df3["is_rz"] = df3["source"].astype(str).str.contains("1c02090", na=False)
    df3["corpus"] = np.where(df3["is_rz"], "Rzepiela PAMPA (3,220)", "External PAMPA (224)")

    # Attach OOF predictions for cliff accuracy evaluation
    oof_files = {
        "oof_PhysRes_GeoGNN": ROOT / "scratch/hc/oof_PhysRes_3D_GeoGNN_v2_SWA.npy",
        "oof_3D_Combo_Cliff": ROOT / "scratch/hc/oof_FINAL_3D_Combo_Cal_Cliff.npy",
        "oof_3D_Combo_RMSE": ROOT / "scratch/hc/oof_FINAL_3D_Combo_Cal_RMSE.npy",
        "oof_Pure3D_ML": ROOT / "scratch/hc/oof_FINAL_Pure3D_ML_GNNv2+SVR+CB.npy",
    }
    for col, path in oof_files.items():
        if path.exists():
            arr = np.load(path)
            if len(arr) == len(df3):
                df3[col] = arr

    # Compute RDKit mols + chemotypes + extra descriptors on 3,444
    mols3 = [Chem.MolFromSmiles(s) for s in df3["smiles"]]
    chem_rows3 = [classify_chemotype(m) for m in mols3]
    df3["chemotype"] = [r[0] for r in chem_rows3]
    df3["n_amide_total"] = [r[1]["n_amide"] for r in chem_rows3]
    df3["ring_ester"] = [r[1]["ring_ester"] for r in chem_rows3]
    df3["ring_sulfonamide"] = [r[1]["ring_sulfonamide"] for r in chem_rows3]
    df3["n_plus_o"] = df3["n_N"] + df3["n_O"]
    df3["is_bro5"] = (
        (df3["mw"] > 500) | (df3["clogp"] > 5.0) | (df3["hbd"] > 5) | (df3["hba"] > 10)
    ).astype(int)
    df3["is_bro5_mw"] = (df3["mw"] > 500).astype(int)
    df3["pol_burial_ratio"] = df3["sasa_pol_sr_mem"] / df3["tpsa"].replace(0, np.nan)

    # Load 757 Cellular Caco-2/MDCK
    ext = pd.read_csv(ROOT / "scratch/cross_assay/cross_assay_predictions.csv")
    ext = compute_3d_pmi_amph_for_ext(ext)
    mols_ext = [Chem.MolFromSmiles(s) for s in ext["smiles"]]
    ext_2d = pd.DataFrame([compute_2d_basic(m) for m in mols_ext])
    for c in ext_2d.columns:
        ext[c] = ext_2d[c].values
    ext["ik14"] = ext["inchikey"].astype(str).str.split("-").str[0]
    ext["pol_burial_ratio"] = ext["feat_sasa_pol_sr_mem"] / ext["tpsa"].replace(0, np.nan)
    ext["corpus"] = "Cellular Caco-2/MDCK (757)"

    # Load CycPeptMPDB (8,466 -> strictly train-disjoint dedup 7,913)
    pep_raw = pd.read_csv(ROOT / "data/cycpeptmpdb/CycPeptMPDB_Peptide_All.csv", low_memory=False)
    mon_df = pd.read_csv(ROOT / "data/cycpeptmpdb/CycPeptMPDB_Monomer_All.csv", low_memory=False)

    train_ik14 = set(df3["ik14"])
    train_ik27 = set(df3["InchiKey"])
    ext_ik14 = set(ext["ik14"])

    pep_mols = []
    pep_ik27 = []
    for smi in pep_raw["SMILES"]:
        m = Chem.MolFromSmiles(str(smi))
        pep_mols.append(m)
        pep_ik27.append(Chem.MolToInchiKey(m) if m is not None else "")
    pep_raw = pep_raw.copy()
    pep_meta = pd.DataFrame(
        {"ik27": pep_ik27, "ik14": [k.split("-")[0] if k else "" for k in pep_ik27]},
        index=pep_raw.index,
    )
    pep_raw = pd.concat([pep_raw, pep_meta], axis=1)
    n_overlap_train_ik14 = int(pep_raw["ik14"].isin(train_ik14).sum())
    n_overlap_train_ik27 = int(pep_raw["ik27"].isin(train_ik27).sum())

    # Strictly train-disjoint & deduplicated by InChIKey-27
    keep_mask = (~pep_raw["ik14"].isin(train_ik14)) & (pep_raw["ik27"] != "")
    pep_disj_all = pep_raw[keep_mask].copy()
    pep_disj = pep_disj_all.drop_duplicates(subset=["ik27"], keep="first").copy()
    pep_disj_mols = [pep_mols[i] for i in pep_disj.index]
    n_overlap_ext_ik14 = int(pep_disj["ik14"].isin(ext_ik14).sum())

    # Compute RDKit 2D descriptors + chemotypes on 7,913 train-disjoint CycPeptMPDB
    print(f"  Computing RDKit 2D descriptors & chemotypes on {len(pep_disj)} train-disjoint CycPeptMPDB peptides...", flush=True)
    pep_2d = pd.DataFrame([compute_2d_basic(m) for m in pep_disj_mols], index=pep_disj.index)
    # Attach without overwriting CycPeptMPDB columns (use clean canonical names)
    for col in ["mw", "tpsa", "clogp", "hbd", "hba", "fsp3", "rotb", "ring", "n_N", "n_O", "n_plus_o", "is_bro5", "is_bro5_mw", "chemotype", "n_amide", "n_amide_nh", "n_amide_nme", "n_amide_tert", "n_ester", "ring_ester", "n_sulfonamide", "ring_sulfonamide"]:
        pep_disj[f"rd_{col}"] = pep_2d[col].values

    # Load Hydration 426
    with open(ROOT / "scratch/hydration_study/hyd_426_cache.pkl", "rb") as fp:
        hyd_cache = pickle.load(fp)
    hyd_class_err = pd.read_csv(ROOT / "scratch/hydration_study/hydration_class_errors.csv")
    hyd_raw_csv = pd.read_csv(ROOT / "data/hydration_cm1a_lbcc/DGhyd_in_GB_SA.csv")

    print(
        f"  Loaded in {time.time()-t0:.1f}s: 3444 PAMPA, {len(ext)} Cellular, "
        f"{len(pep_disj)} Train-Disjoint CycPeptMPDB (excluded {n_overlap_train_ik14} ik14 train overlaps; "
        f"{n_overlap_ext_ik14} ik14 overlap with 757 cellular), {len(hyd_cache['records'])} Hydration.",
        flush=True,
    )
    return {
        "df3": df3,
        "mols3": mols3,
        "ext": ext,
        "mols_ext": mols_ext,
        "pep": pep_disj.reset_index(drop=True),
        "pep_mols": pep_disj_mols,
        "mon": mon_df,
        "hyd_cache": hyd_cache,
        "hyd_class_err": hyd_class_err,
        "hyd_raw_csv": hyd_raw_csv,
        "leakage_audit": {
            "cycpept_raw_rows": int(len(pep_raw)),
            "cycpept_overlap_train_ik27": n_overlap_train_ik27,
            "cycpept_overlap_train_ik14": n_overlap_train_ik14,
            "cycpept_disjoint_rows": int(len(pep_disj_all)),
            "cycpept_disjoint_dedup_ik27": int(len(pep_disj)),
            "cycpept_overlap_ext757_ik14": n_overlap_ext_ik14,
            "ext757_overlap_train_ik14": int(ext["ik14"].isin(train_ik14).sum()),
        },
    }


# ---------------------------------------------------------------------------
# ANALYSIS A: Systematic MMP Transformation Atlas (3,444 PAMPA + CycPeptMPDB)
# ---------------------------------------------------------------------------
def _canonical_frag(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return smi
    for a in m.GetAtoms():
        if a.GetAtomicNum() == 0:
            a.SetIsotope(0)
    return Chem.MolToSmiles(m, canonical=True)


def extract_rdmmpa_pairs_3444(df3: pd.DataFrame, mols3: List[Chem.Mol]) -> pd.DataFrame:
    """Extract matched molecular pairs on 3,444 using rdMMPA (maxCuts=1 and 2, fast)."""
    print("  [A] Running rdMMPA fragmentation on 3,444 PAMPA macrocycles...", flush=True)
    # Index: core_smiles -> list of (row_idx, sidechain_smiles)
    core_to_mols: Dict[str, List[Tuple[int, str]]] = defaultdict(list)

    for idx, mol in enumerate(mols3):
        if mol is None:
            continue
        # Remove stereochemistry for connectivity-based substituent MMP matching
        mol_ns = Chem.Mol(mol)
        Chem.RemoveStereochemistry(mol_ns)
        # Single-cut terminal / exocyclic R-group swaps + double-cut linker/ring swaps
        try:
            frags1 = rdMMPA.FragmentMol(mol_ns, maxCuts=1, resultsAsMols=False, maxCutBonds=25)
        except Exception:
            frags1 = []
        seen_keys = set()
        for core, chains in frags1:
            # In maxCuts=1, rdMMPA returns ('', 'A.[*:1]B') or (core, chains)
            # Actually for maxCuts=1: core='' and chains='frag1.frag2'
            parts = chains.split(".") if chains else []
            if len(parts) == 2:
                # Assign larger fragment as core, smaller as R-group (if R-group <= 12 heavy atoms)
                m0, m1 = Chem.MolFromSmiles(parts[0]), Chem.MolFromSmiles(parts[1])
                if m0 is None or m1 is None:
                    continue
                h0 = m0.GetNumHeavyAtoms() - 1
                h1 = m1.GetNumHeavyAtoms() - 1
                for c_smi, r_smi, hc, hr in [(parts[0], parts[1], h0, h1), (parts[1], parts[0], h1, h0)]:
                    if hc >= 14 and hr <= 12:
                        k = ("1cut", c_smi)
                        if (k, r_smi) not in seen_keys:
                            seen_keys.add((k, r_smi))
                            core_to_mols[f"1|{c_smi}"].append((idx, r_smi))
        # Also include implicit-H attachment on unsubstituted positions via H-addition?
        # rdMMPA with maxCuts=1 catches R1 <-> R2 where both are non-H.
        # To ALSO catch H -> X (e.g. H->F, H->Cl, H->Me, H->CF3, NH->NMe, OH->OMe),
        # we strip each terminal 1-heavy-atom or small R-group and canonicalize the remaining skeleton!
        # Let's do a dedicated fast single-substituent H-replacement indexer:
        # For every non-ring single bond to a small terminal group (<= 5 heavy atoms), replacing it with H gives the parent core!
        for bond in mol_ns.GetBonds():
            if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
                continue
            a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            # Cut this bond and check fragment sizes
            em = Chem.RWMol(mol_ns)
            for end_idx in (a1, a2):
                at = em.GetAtomWithIdx(end_idx)
                if at.GetIsAromatic() and at.GetAtomicNum() == 7:
                    at.SetNumExplicitHs(at.GetNumExplicitHs() + 1)
            em.RemoveBond(a1, a2)
            try:
                frags = Chem.GetMolFrags(em, asMols=True, sanitizeFrags=True)
            except Exception:
                continue
            if len(frags) != 2:
                continue
            nh0, nh1 = frags[0].GetNumHeavyAtoms(), frags[1].GetNumHeavyAtoms()
            # Ensure one fragment is a small exocyclic substituent (1..7 heavy atoms) and the other is the macrocycle core (>=15)
            if nh0 >= 15 and 1 <= nh1 <= 7:
                parent_smi = Chem.MolToSmiles(frags[0], canonical=True)
                sub_smi = Chem.MolToSmiles(frags[1], canonical=True)
                # Record parent attachment atom type (C, N, O, c)
                att_atom = mol_ns.GetAtomWithIdx(a1) if frags[0].GetNumAtoms() > 0 else None
                # Determine which endpoint is in the large fragment
                frag_idx_lists = Chem.GetMolFrags(em, asMols=False)
                large_set = set(frag_idx_lists[0])
                att_idx = a1 if a1 in large_set else a2
                att = mol_ns.GetAtomWithIdx(att_idx)
                att_tag = f"{att.GetSymbol()}_{'ar' if att.GetIsAromatic() else 'al'}"
                k = f"H|{parent_smi}|{att_tag}"
                if (k, sub_smi) not in seen_keys:
                    seen_keys.add((k, sub_smi))
                    core_to_mols[k].append((idx, sub_smi))
            elif nh1 >= 15 and 1 <= nh0 <= 7:
                parent_smi = Chem.MolToSmiles(frags[1], canonical=True)
                sub_smi = Chem.MolToSmiles(frags[0], canonical=True)
                frag_idx_lists = Chem.GetMolFrags(em, asMols=False)
                large_set = set(frag_idx_lists[1])
                att_idx = a1 if a1 in large_set else a2
                att = mol_ns.GetAtomWithIdx(att_idx)
                att_tag = f"{att.GetSymbol()}_{'ar' if att.GetIsAromatic() else 'al'}"
                k = f"H|{parent_smi}|{att_tag}"
                if (k, sub_smi) not in seen_keys:
                    seen_keys.add((k, sub_smi))
                    core_to_mols[k].append((idx, sub_smi))

        # Also index the full molecule itself as the "H" parent for H -> X matching!
        full_smi = Chem.MolToSmiles(mol_ns, canonical=True)
        for att_tag in ["C_ar", "C_al", "N_al", "N_ar", "O_al", "O_ar"]:
            core_to_mols[f"H|{full_smi}|{att_tag}"].append((idx, "[H]"))

        # Also maxCuts=2 for internal ring/aryl swaps (e.g. Ph -> Pyridine, amide -> ester, ring +-1/2!)
        try:
            frags2 = rdMMPA.FragmentMol(mol_ns, maxCuts=2, resultsAsMols=False, maxCutBonds=20)
        except Exception:
            frags2 = []
        for core, chains in frags2:
            if not core or not chains:
                continue
            mc = Chem.MolFromSmiles(core)
            if mc is None:
                continue
            # core is the swapped internal fragment (keep <= 10 heavy atoms), chains is the rest of the macrocycle (>= 15 heavy atoms)
            hc = mc.GetNumHeavyAtoms() - 2
            mch = Chem.MolFromSmiles(chains)
            if mch is None:
                continue
            hch = mch.GetNumHeavyAtoms() - 2
            if 1 <= hc <= 10 and hch >= 15:
                k = f"2|{chains}"
                if (k, core) not in seen_keys:
                    seen_keys.add((k, core))
                    core_to_mols[k].append((idx, core))

    # Build deduplicated directional MMP pair table
    pair_records = []
    seen_pairs = set()
    for core_key, items in core_to_mols.items():
        if len(items) < 2 or len(items) > 80:
            continue
        mode = core_key.split("|")[0]
        att_tag = core_key.split("|")[2] if mode == "H" else ""
        for (i, r1), (j, r2) in combinations(items, 2):
            if i == j or r1 == r2:
                continue
            # Avoid pairing two molecules with identical ik14 here (handled separately as stereoisomers)
            if df3["ik14"].iat[i] == df3["ik14"].iat[j]:
                continue
            # Require at least one to be [H] in H-mode, otherwise 1cut handles R1<->R2 cleanly
            if mode == "H" and ("[H]" not in (r1, r2)):
                continue
            # Canonical pair dedup per (min(i,j), max(i,j), mode, r1, r2)
            p_key = (min(i, j), max(i, j), mode, min(r1, r2), max(r1, r2))
            if p_key in seen_pairs:
                continue
            seen_pairs.add(p_key)
            pair_records.append((i, j, mode, att_tag, r1, r2))

    pdf = pd.DataFrame(pair_records, columns=["i", "j", "mode", "att_tag", "r1", "r2"])
    print(f"  [A] Extracted {len(pdf)} raw rdMMPA pairs on 3,444.", flush=True)
    return pdf


def _summarize_mmp_pairs(
    pairs: List[Tuple[int, int]],
    df: pd.DataFrame,
    y_col: str,
    id_col: str,
    smi_col: str,
    tpsa_col: str,
    clogp_col: str,
    hbd_col: str,
    dataset_label: str,
    transform_name: str,
    regime: str,
    extra_cols: Optional[List[str]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Compute summary stats + select best 'Works' and 'Backfires' exemplar pairs."""
    # Deduplicate directed pairs (i -> j)
    uniq = list(dict.fromkeys(pairs))
    if not uniq:
        return {
            "dataset": dataset_label,
            "transform": transform_name,
            "regime": regime,
            "n_pairs": 0,
            "median_dy": None,
            "mean_dy": None,
            "iqr_dy": None,
            "q25_dy": None,
            "q75_dy": None,
            "pct_improved_ge_0p3": None,
            "pct_worsened_le_m0p3": None,
            "pct_neutral": None,
            "wilcoxon_p": None,
        }, []

    ys1 = np.array([df[y_col].iat[i] for i, j in uniq], dtype=float)
    ys2 = np.array([df[y_col].iat[j] for i, j in uniq], dtype=float)
    dys = ys2 - ys1
    iqr, q25, q75 = safe_iqr(dys)
    try:
        wp = float(wilcoxon(dys).pvalue) if len(dys) >= 5 and np.any(dys != 0) else None
    except Exception:
        wp = None

    row = {
        "dataset": dataset_label,
        "transform": transform_name,
        "regime": regime,
        "n_pairs": int(len(dys)),
        "median_dy": float(np.median(dys)),
        "mean_dy": float(np.mean(dys)),
        "iqr_dy": iqr,
        "q25_dy": q25,
        "q75_dy": q75,
        "pct_improved_ge_0p3": float(np.mean(dys >= 0.3) * 100.0),
        "pct_worsened_le_m0p3": float(np.mean(dys <= -0.3) * 100.0),
        "pct_neutral": float(np.mean((dys > -0.3) & (dys < 0.3)) * 100.0),
        "wilcoxon_p": wp,
    }

    # Build rich exemplar candidates (prefer non-floor compounds when floor column exists)
    has_floor = "floor" in df.columns
    scored = []
    for k, (i, j) in enumerate(uniq):
        fl = (bool(df["floor"].iat[i]) or bool(df["floor"].iat[j])) if has_floor else False
        scored.append((k, i, j, float(dys[k]), fl))

    def pack_ex(i: int, j: int, dy_val: float, role: str) -> Dict[str, Any]:
        ex = {
            "role": role,
            "dataset": dataset_label,
            "transform": transform_name,
            "regime": regime,
            "from_id": str(df[id_col].iat[i]),
            "to_id": str(df[id_col].iat[j]),
            "from_smiles": str(df[smi_col].iat[i]),
            "to_smiles": str(df[smi_col].iat[j]),
            "y_from": float(df[y_col].iat[i]),
            "y_to": float(df[y_col].iat[j]),
            "dy": float(dy_val),
            "fold_change": float(10 ** dy_val),
            "tpsa_from": float(df[tpsa_col].iat[i]),
            "tpsa_to": float(df[tpsa_col].iat[j]),
            "clogp_from": float(df[clogp_col].iat[i]),
            "clogp_to": float(df[clogp_col].iat[j]),
            "hbd_from": int(df[hbd_col].iat[i]),
            "hbd_to": int(df[hbd_col].iat[j]),
        }
        if extra_cols:
            for c in extra_cols:
                if c in df.columns:
                    ex[f"{c}_from"] = clean_json(df[c].iat[i])
                    ex[f"{c}_to"] = clean_json(df[c].iat[j])
        return ex

    exemplars = []
    # 1) Best "Works" (largest positive dy, prefer non-floor)
    pos = [x for x in scored if x[3] >= 0.3]
    pos_nf = [x for x in pos if not x[4]] or pos
    if pos_nf:
        best_pos = max(pos_nf, key=lambda x: x[3])
        exemplars.append(pack_ex(best_pos[1], best_pos[2], best_pos[3], "works_best"))
    # 2) Best "Backfires" (most negative dy, prefer non-floor)
    neg = [x for x in scored if x[3] <= -0.3]
    neg_nf = [x for x in neg if not x[4]] or neg
    if neg_nf:
        best_neg = min(neg_nf, key=lambda x: x[3])
        exemplars.append(pack_ex(best_neg[1], best_neg[2], best_neg[3], "backfires_worst"))
    # 3) Typical (closest to median dy, non-floor if possible)
    med = float(np.median(dys))
    typ_pool = [x for x in scored if not x[4]] or scored
    typ = min(typ_pool, key=lambda x: abs(x[3] - med))
    if all((typ[1] != e.get("_i")) for e in []):
        ex_t = pack_ex(typ[1], typ[2], typ[3], "typical_median")
        if not any(e["from_id"] == ex_t["from_id"] and e["to_id"] == ex_t["to_id"] for e in exemplars):
            exemplars.append(ex_t)

    return row, exemplars


def run_analysis_A_mmp(data: Dict[str, Any]) -> Dict[str, Any]:
    print("[2/8] Running Analysis A: Systematic MMP Transformation Atlas...", flush=True)
    df3 = data["df3"]
    mols3 = data["mols3"]
    pep = data["pep"]
    mon = data["mon"]

    mmp_raw = extract_rdmmpa_pairs_3444(df3, mols3)

    # Helper to orient pairs from A -> B in mmp_raw
    def get_h_pairs(target_sub: str, att_tags: Optional[List[str]] = None) -> List[Tuple[int, int]]:
        sub = mmp_raw[mmp_raw["mode"] == "H"]
        if att_tags:
            sub = sub[sub["att_tag"].isin(att_tags)]
        out = []
        for _, r in sub.iterrows():
            if r["r1"] == "[H]" and r["r2"] == target_sub:
                out.append((int(r["i"]), int(r["j"])))
            elif r["r2"] == "[H]" and r["r1"] == target_sub:
                out.append((int(r["j"]), int(r["i"])))
        return list(dict.fromkeys(out))

    def get_1cut_pairs(from_smis: set, to_smis: set) -> List[Tuple[int, int]]:
        sub = mmp_raw[mmp_raw["mode"] == "1"]
        out = []
        for _, r in sub.iterrows():
            # Strip dummy atom isotope/label for clean comparison
            c1 = _canonical_frag(r["r1"])
            c2 = _canonical_frag(r["r2"])
            if c1 in from_smis and c2 in to_smis:
                out.append((int(r["i"]), int(r["j"])))
            elif c2 in from_smis and c1 in to_smis:
                out.append((int(r["j"]), int(r["i"])))
        return list(dict.fromkeys(out))

    def get_2cut_pairs(fn_match) -> List[Tuple[int, int]]:
        sub = mmp_raw[mmp_raw["mode"] == "2"]
        out = []
        for _, r in sub.iterrows():
            c1 = _canonical_frag(r["r1"])
            c2 = _canonical_frag(r["r2"])
            res = fn_match(c1, c2)
            if res == 1:
                out.append((int(r["i"]), int(r["j"])))
            elif res == -1:
                out.append((int(r["j"]), int(r["i"])))
        return list(dict.fromkeys(out))

    # --- 3,444 PAMPA Transformations ---
    # 1. NH -> N-Me (pure single amide N-methylation: dHA==+1, dHBD==-1, dTPSA in [-9.5,-8.0], dq==0)
    h_to_me_N = get_h_pairs("C", ["N_al"])
    nh_to_nme_3444 = [
        (i, j)
        for i, j in h_to_me_N
        if (df3["n_amide_nme"].iat[j] - df3["n_amide_nme"].iat[i] == 1)
        and (df3["n_amide_nh"].iat[j] - df3["n_amide_nh"].iat[i] == -1)
        and (df3["hbd"].iat[j] - df3["hbd"].iat[i] == -1)
        and (df3["HA"].iat[j] - df3["HA"].iat[i] == 1)
        and (-9.5 <= (df3["tpsa"].iat[j] - df3["tpsa"].iat[i]) <= -8.0)
        and (df3["q74"].iat[j] == df3["q74"].iat[i])
    ]
    for _, r in mmp_raw[mmp_raw["mode"].isin(["1", "2"])].iterrows():
        i, j = int(r["i"]), int(r["j"])
        for a, b in [(i, j), (j, i)]:
            if (
                (df3["HA"].iat[b] - df3["HA"].iat[a] == 1)
                and (df3["n_amide_nme"].iat[b] - df3["n_amide_nme"].iat[a] == 1)
                and (df3["n_amide_nh"].iat[b] - df3["n_amide_nh"].iat[a] == -1)
                and (df3["hbd"].iat[b] - df3["hbd"].iat[a] == -1)
                and (-9.5 <= (df3["tpsa"].iat[b] - df3["tpsa"].iat[a]) <= -8.0)
                and (df3["q74"].iat[b] == df3["q74"].iat[a])
                and (df3["n_O"].iat[b] == df3["n_O"].iat[a])
                and (df3["n_N"].iat[b] == df3["n_N"].iat[a])
            ):
                nh_to_nme_3444.append((a, b))
    nh_to_nme_3444 = list(dict.fromkeys(nh_to_nme_3444))

    # 2. Amide -> Ester (depsipeptide swap: dHA==0, d(n_ester)==+1, d(n_amide_nh)==-1, dHBD==-1)
    amide_to_ester_3444 = []
    for _, r in mmp_raw[mmp_raw["mode"].isin(["1", "2"])].iterrows():
        i, j = int(r["i"]), int(r["j"])
        if (df3["HA"].iat[j] == df3["HA"].iat[i]) and (df3["n_ester"].iat[j] - df3["n_ester"].iat[i] == 1) and (df3["n_amide_nh"].iat[j] - df3["n_amide_nh"].iat[i] == -1):
            amide_to_ester_3444.append((i, j))
        elif (df3["HA"].iat[i] == df3["HA"].iat[j]) and (df3["n_ester"].iat[i] - df3["n_ester"].iat[j] == 1) and (df3["n_amide_nh"].iat[i] - df3["n_amide_nh"].iat[j] == -1):
            amide_to_ester_3444.append((j, i))
    amide_to_ester_3444 = list(dict.fromkeys(amide_to_ester_3444))

    # 3. Exact Stereoisomer Pairs (same InChIKey-14): unordered pairs oriented by |dy| (for magnitude) AND random/chiral flip
    stereo_pairs_3444 = []
    for ik14, g in df3.groupby("ik14"):
        if len(g) >= 2:
            idxs = list(g.index)
            for i, j in combinations(idxs, 2):
                stereo_pairs_3444.append((i, j))

    # 4. Ph -> Pyridine / Pyrimidine (pure CH -> N aromatic swap: dHA==0, d(n_N) in {+1,+2}, zero halogen/O/S/HBD change, exact TPSA +12.89*dN)
    ph_to_pyr_3444 = []
    for _, r in mmp_raw[mmp_raw["mode"].isin(["1", "2"])].iterrows():
        i, j = int(r["i"]), int(r["j"])
        for a, b in [(i, j), (j, i)]:
            dn = df3["n_N"].iat[b] - df3["n_N"].iat[a]
            dt = df3["tpsa"].iat[b] - df3["tpsa"].iat[a]
            if (
                df3["HA"].iat[b] == df3["HA"].iat[a]
                and dn in (1, 2)
                and df3["n_O"].iat[b] == df3["n_O"].iat[a]
                and df3["n_F"].iat[b] == df3["n_F"].iat[a]
                and df3["n_Cl"].iat[b] == df3["n_Cl"].iat[a]
                and df3["n_S"].iat[b] == df3["n_S"].iat[a]
                and df3["hbd"].iat[b] == df3["hbd"].iat[a]
                and df3["n_arom_rings"].iat[b] == df3["n_arom_rings"].iat[a]
                and abs(dt - 12.89 * dn) <= 1.0
                and df3["q74"].iat[b] == df3["q74"].iat[a]
            ):
                ph_to_pyr_3444.append((a, b))
    ph_to_pyr_3444 = list(dict.fromkeys(ph_to_pyr_3444))

    # 5. H -> F, H -> Cl, H -> CF3
    h_to_f_3444 = get_h_pairs("F", ["C_ar", "C_al"])
    h_to_cl_3444 = get_h_pairs("Cl", ["C_ar", "C_al"])
    h_to_cf3_3444 = get_h_pairs("FC(F)F", ["C_ar", "C_al"])

    # 6. OH -> OMe and OH -> H
    oh_to_ome_3444 = get_h_pairs("C", ["O_al", "O_ar"])
    # Also from 1-cut *O -> *OC
    oh_to_ome_3444 += get_1cut_pairs({"*O"}, {"*OC"})
    oh_to_ome_3444 = [
        (i, j)
        for i, j in dict.fromkeys(oh_to_ome_3444)
        if (df3["hbd"].iat[j] - df3["hbd"].iat[i] == -1) and (df3["n_oh"].iat[j] - df3["n_oh"].iat[i] == -1)
    ]
    # OH -> H (reverse of H -> O on C)
    h_to_oh = get_h_pairs("O", ["C_ar", "C_al"])
    oh_to_h_3444 = [
        (j, i)
        for i, j in h_to_oh
        if (df3["n_oh"].iat[j] - df3["n_oh"].iat[i] == 1) and (df3["hbd"].iat[j] - df3["hbd"].iat[i] == 1)
    ]

    # 7. NH2 -> NHMe / H (and NH -> NMe non-amide amines)
    nh2_to_h_3444 = [
        (j, i)
        for i, j in get_h_pairs("N", ["C_ar", "C_al"])
        if (df3["n_nh2"].iat[j] - df3["n_nh2"].iat[i] == 1)
    ]
    nh2_to_nhme_3444 = [
        (i, j)
        for i, j in h_to_me_N
        if (df3["n_nh2"].iat[j] - df3["n_nh2"].iat[i] == -1) and (df3["hbd"].iat[j] - df3["hbd"].iat[i] == -1)
    ]

    # 8 & 10. Clean local Charge / Basicity Edits & Ring Expansion (+1/+2) via ECFP4 Tanimoto + same source
    fps3 = np.zeros((len(df3), 2048), dtype=np.float32)
    for idx_m, m_obj in enumerate(mols3):
        bv = AllChem.GetMorganFingerprintAsBitVect(m_obj, 2, nBits=2048)
        fps3[idx_m] = np.frombuffer(bv.ToBitString().encode(), dtype=np.uint8) - ord("0")
    inter3 = fps3 @ fps3.T
    bits3 = fps3.sum(axis=1)
    tani3 = inter3 / np.maximum(bits3[:, None] + bits3[None, :] - inter3, 1.0)
    iu3, ju3 = np.triu_indices(len(df3), k=1)
    tv3 = tani3[iu3, ju3]
    same_src3 = df3["source"].values[iu3] == df3["source"].values[ju3]
    dha3 = df3["HA"].values[ju3] - df3["HA"].values[iu3]
    dr3 = df3["ring"].values[ju3] - df3["ring"].values[iu3]
    dtp3 = df3["tpsa"].values[ju3] - df3["tpsa"].values[iu3]
    dhbd3 = df3["hbd"].values[ju3] - df3["hbd"].values[iu3]
    dhba3 = df3["hba"].values[ju3] - df3["hba"].values[iu3]
    q_i3, q_j3 = df3["q74"].values[iu3], df3["q74"].values[ju3]

    def _orient_mask(mf: np.ndarray, mr: np.ndarray) -> List[Tuple[int, int]]:
        out = [(int(iu3[k]), int(ju3[k])) for k in np.where(mf)[0]]
        out += [(int(ju3[k]), int(iu3[k])) for k in np.where(mr)[0]]
        return list(dict.fromkeys(out))

    # Tight unconfounded Charge 0 -> +1 (|dTPSA|<=5, |dHA|<=3, dRing==0, T>=0.70, same source)
    base_q_tight = (tv3 >= 0.70) & same_src3 & (np.abs(dha3) <= 3) & (dr3 == 0) & (np.abs(dtp3) <= 5.0)
    q_0_to_p1_tight = _orient_mask(base_q_tight & (q_i3 == 0) & (q_j3 == 1), base_q_tight & (q_i3 == 1) & (q_j3 == 0))

    # Broader unconfounded Charge 0 -> +1 (dTPSA in [-2, +15], |dHA|<=4, dRing==0, T>=0.65, same source)
    base_q_broad = (tv3 >= 0.65) & same_src3 & (np.abs(dha3) <= 4) & (dr3 == 0)
    q_0_to_p1 = _orient_mask(
        base_q_broad & (q_i3 == 0) & (q_j3 == 1) & (dtp3 >= -2.0) & (dtp3 <= 15.0),
        base_q_broad & (q_i3 == 1) & (q_j3 == 0) & (-dtp3 >= -2.0) & (-dtp3 <= 15.0),
    )

    # Charge +1 -> +2 (adding HBD amine: dTPSA>=0, dHBD>=1, T>=0.70, same source) vs All (+1->+2)
    base_q2 = (tv3 >= 0.70) & same_src3 & (dr3 == 0)
    q_p1_to_p2_hbd = _orient_mask(
        base_q2 & (q_i3 == 1) & (q_j3 == 2) & (dtp3 >= 0.0) & (dhbd3 >= 1),
        base_q2 & (q_i3 == 2) & (q_j3 == 1) & (-dtp3 >= 0.0) & (-dhbd3 >= 1),
    )
    q_p1_to_p2_all = _orient_mask(
        base_q2 & (q_i3 == 1) & (q_j3 == 2) & (np.abs(dha3) <= 4),
        base_q2 & (q_i3 == 2) & (q_j3 == 1) & (np.abs(dha3) <= 4),
    )

    # 9. Lipophilic Alkyl Growth (H -> Me on C; H -> Et/iPr/tBu/Ph; Me -> Et/iPr/tBu)
    h_to_me_C = get_h_pairs("C", ["C_ar", "C_al"])
    alkyl_growth = list(h_to_me_C)
    alkyl_growth += get_h_pairs("CC", ["C_ar", "C_al"])
    alkyl_growth += get_h_pairs("CCC", ["C_ar", "C_al"])
    alkyl_growth += get_h_pairs("CC(C)C", ["C_ar", "C_al"])
    alkyl_growth += get_h_pairs("c1ccccc1", ["C_ar", "C_al"])
    alkyl_growth += get_1cut_pairs({"*C"}, {"*CC", "*C(C)C", "*C(C)(C)C", "*CCC", "*Cc1ccccc1"})
    alkyl_growth = [
        (i, j)
        for i, j in dict.fromkeys(alkyl_growth)
        if abs(df3["tpsa"].iat[j] - df3["tpsa"].iat[i]) < 1e-4
        and df3["hbd"].iat[j] == df3["hbd"].iat[i]
        and df3["q74"].iat[j] == df3["q74"].iat[i]
        and (df3["clogp"].iat[j] - df3["clogp"].iat[i]) >= 0.25
    ]

    # 10. Ring Expansion (+1 / +2 atoms in macrocycle ring, exact zero polar change!)
    base_ring = (tv3 >= 0.70) & same_src3 & (np.abs(dtp3) < 1e-4) & (dhbd3 == 0) & (dhba3 == 0) & (q_i3 == q_j3)
    ring_exp_1 = _orient_mask(base_ring & (dr3 == 1) & (dha3 == 1), base_ring & (dr3 == -1) & (dha3 == -1))
    ring_exp_2 = _orient_mask(base_ring & (dr3 == 2) & (dha3 == 2), base_ring & (dr3 == -2) & (dha3 == -2))

    # 11. Amide -> Sulfonamide or Ether O -> CH2 (polar acceptor removal)
    ether_to_ch2 = []
    for _, r in mmp_raw[mmp_raw["mode"].isin(["1", "2"])].iterrows():
        i, j = int(r["i"]), int(r["j"])
        for a, b in [(i, j), (j, i)]:
            if (
                df3["HA"].iat[b] == df3["HA"].iat[a]
                and df3["n_O"].iat[b] - df3["n_O"].iat[a] == -1
                and df3["n_N"].iat[b] == df3["n_N"].iat[a]
                and df3["hbd"].iat[b] == df3["hbd"].iat[a]
                and -10.0 <= (df3["tpsa"].iat[b] - df3["tpsa"].iat[a]) <= -8.5
            ):
                ether_to_ch2.append((a, b))
    ether_to_ch2 = list(dict.fromkeys(ether_to_ch2))

    # --- CycPeptMPDB Exact Single-Residue Sequence MMPs (Train-Disjoint Uncensored PAMPA) ---
    print("  [A] Extracting exact single-residue MMPs on train-disjoint CycPeptMPDB PAMPA...", flush=True)
    pep_pampa = pep[pep["PAMPA"].notna() & (pep["PAMPA"] > -9.99)].reset_index(drop=True)
    # Build monomer lookup for N-Me, D-isomer, Depsipeptide
    mon_map = mon.set_index("Symbol").to_dict(orient="index")

    def parse_seq(s: Any) -> Optional[List[str]]:
        if pd.isna(s):
            return None
        try:
            v = ast.literal_eval(str(s))
            if isinstance(v, list):
                return [str(x) for x in v]
        except Exception:
            pass
        return None

    # Index sequences by (length, mask_position, remaining_tuple) for exact single-residue mutations!
    seq_buckets: Dict[Tuple[int, int, Tuple[str, ...]], List[Tuple[int, str]]] = defaultdict(list)
    for idx, r in pep_pampa.iterrows():
        seq = parse_seq(r["Sequence"])
        if not seq or len(seq) < 4:
            continue
        L = len(seq)
        for pos in range(L):
            key = (L, pos, tuple(seq[:pos] + seq[pos + 1 :]))
            seq_buckets[key].append((idx, seq[pos]))

    # Canonical single-residue transformation dictionaries
    nme_pairs_map = {
        "A": "meA", "L": "meL", "F": "meF", "V": "meV", "I": "meI", "G": "Sar",
        "Y": "meY", "W": "meW", "S": "meS", "T": "meT", "M": "meM", "K": "meK",
        "N": "meN", "Q": "meQ", "D": "meD", "E": "meE", "R": "meR", "H": "meH",
        "dA": "Me_dA", "dL": "Me_dL", "dF": "Me_dF", "dV": "Me_dV", "dI": "Me_dI",
        "dY": "Me_dY", "dW": "Me_dW", "dS": "Me_dS", "dT": "Me_dT",
        "Abu": "Me_Abu", "dAbu": "Me_dAbu", "Nle": "Me_Nle", "Nva": "Me_Nva",
        "Phe(4-F)": "Me_Phe(4-F)", "Phe(4-Cl)": "Me_Phe(4-Cl)", "Phe(4-Me)": "Me_Phe(4-Me)",
        "Bip": "Me_Bip", "Cha": "Me_Cha", "Phg": "Me_Phg", "Hph": "Me_Hph",
        "Val": "meV", "Leu": "meL", "Ala": "meA", "Phe": "meF", "Ile": "meI",
    }
    # Also dynamically add any X -> Me_X / meX present in Monomer_All
    all_syms = set(mon["Symbol"].dropna().astype(str))
    for sym in list(all_syms):
        if f"Me_{sym}" in all_syms:
            nme_pairs_map[sym] = f"Me_{sym}"
        if f"me{sym}" in all_syms:
            nme_pairs_map[sym] = f"me{sym}"

    l_to_d_map = {}
    for sym in all_syms:
        if f"d{sym}" in all_syms:
            l_to_d_map[sym] = f"d{sym}"
        if sym.startswith("me") and len(sym) == 3 and f"Me_d{sym[2]}" in all_syms:
            l_to_d_map[sym] = f"Me_d{sym[2]}"
        if sym.startswith("Me_") and not sym.startswith("Me_d"):
            cand = "Me_d" + sym[3:]
            if cand in all_syms:
                l_to_d_map[sym] = cand

    # Depsipeptide (amide -> ester) monomer pairs in CycPeptMPDB
    amide_ester_mon_map = {
        "L": "(N->O)Leu", "dL": "d(N->O)Leu", "V": "(N->O)Val", "dV": "d(N->O)Val",
        "Y": "(N->O)Tyr", "I": "(N->O)xiIle", "dI": "d(N->O)aIle", "daIle": "d(N->O)aIle",
    }
    # Also check capped SMILES difference for exact amide -> ester (dHBD==-1, d(rd_n_ester)==+1, d(rd_n_amide)==-1, same heavy atoms)

    # Tyr(OH) -> Phe(H) or Tyr(OMe)
    oh_to_h_mon = {"Y": "F", "dY": "dF", "meY": "meF", "Me_dY": "Me_dF", "S": "A", "dS": "dA", "meS": "meA", "T": "Abu", "dT": "dAbu"}
    oh_to_ome_mon = {"Y": "Tyr(Me)", "dY": "dTyr(Me)", "meY": "Me_Tyr(Me)", "S": "Ser(Me)", "T": "Thr(Me)"}

    # Lipophilic alkyl sidechain growth in peptides: G->A->Abu->V/L/I, A->L, A->F, V->L
    alkyl_mon_pairs = {
        ("G", "A"), ("A", "Abu"), ("A", "V"), ("A", "L"), ("A", "I"), ("V", "L"), ("V", "I"),
        ("dA", "dV"), ("dA", "dL"), ("dV", "dL"), ("meA", "meV"), ("meA", "meL"), ("meV", "meL"),
        ("Sar", "meA"), ("Sar", "meL"), ("Sar", "meV"), ("A", "F"), ("dA", "dF"), ("meA", "meF"),
    }

    # Phe -> Pyridylalanine (Ph -> Pyridine in peptides)
    ph_to_pyr_mon = {
        ("F", "3Pal"), ("F", "4Pal"), ("F", "2Pal"), ("dF", "d3Pal"), ("dF", "d4Pal"),
        ("meF", "Me_3Pal"), ("meF", "Me_4Pal"), ("F", "Phe(4-Py)"),
    }
    # H -> F / Cl / CF3 on Phe
    h_to_f_mon = {("F", "Phe(4-F)"), ("F", "Phe(3-F)"), ("F", "Phe(2-F)"), ("dF", "dPhe(4-F)"), ("meF", "Me_Phe(4-F)")}
    h_to_cl_mon = {("F", "Phe(4-Cl)"), ("F", "Phe(3-Cl)"), ("dF", "dPhe(4-Cl)"), ("meF", "Me_Phe(4-Cl)")}
    h_to_cf3_mon = {("F", "Phe(4-CF3)"), ("F", "Phe(3-CF3)"), ("dF", "dPhe(4-CF3)"), ("meF", "Me_Phe(4-CF3)")}

    cyc_nme, cyc_ld, cyc_ester, cyc_oh_h, cyc_oh_ome = [], [], [], [], []
    cyc_alkyl, cyc_ph_pyr, cyc_hf, cyc_hcl, cyc_hcf3 = [], [], [], [], []

    for key, items in seq_buckets.items():
        if len(items) < 2 or len(items) > 120:
            continue
        for (i, s1), (j, s2) in combinations(items, 2):
            if s1 == s2:
                continue
            # Check both directions
            for a, sa, b, sb in [(i, s1, j, s2), (j, s2, i, s1)]:
                if nme_pairs_map.get(sa) == sb:
                    cyc_nme.append((a, b))
                if l_to_d_map.get(sa) == sb:
                    cyc_ld.append((a, b))
                if amide_ester_mon_map.get(sa) == sb:
                    cyc_ester.append((a, b))
                elif (
                    pep_pampa["rd_n_ester"].iat[b] - pep_pampa["rd_n_ester"].iat[a] == 1
                    and pep_pampa["rd_n_amide_nh"].iat[b] - pep_pampa["rd_n_amide_nh"].iat[a] == -1
                    and abs(pep_pampa["rd_mw"].iat[b] - pep_pampa["rd_mw"].iat[a]) <= 2.5
                ):
                    cyc_ester.append((a, b))
                if oh_to_h_mon.get(sa) == sb:
                    cyc_oh_h.append((a, b))
                if oh_to_ome_mon.get(sa) == sb:
                    cyc_oh_ome.append((a, b))
                if (sa, sb) in alkyl_mon_pairs:
                    cyc_alkyl.append((a, b))
                if (sa, sb) in ph_to_pyr_mon:
                    cyc_ph_pyr.append((a, b))
                if (sa, sb) in h_to_f_mon:
                    cyc_hf.append((a, b))
                if (sa, sb) in h_to_cl_mon:
                    cyc_hcl.append((a, b))
                if (sa, sb) in h_to_cf3_mon:
                    cyc_hcf3.append((a, b))

    # Deduplicate all CycPeptMPDB pair lists
    cyc_nme = list(dict.fromkeys(cyc_nme))
    cyc_ld = list(dict.fromkeys(cyc_ld))
    cyc_ester = list(dict.fromkeys(cyc_ester))
    cyc_oh_h = list(dict.fromkeys(cyc_oh_h))
    cyc_oh_ome = list(dict.fromkeys(cyc_oh_ome))
    cyc_alkyl = list(dict.fromkeys(cyc_alkyl))
    cyc_ph_pyr = list(dict.fromkeys(cyc_ph_pyr))
    cyc_hf = list(dict.fromkeys(cyc_hf))
    cyc_hcl = list(dict.fromkeys(cyc_hcl))
    cyc_hcf3 = list(dict.fromkeys(cyc_hcf3))

    # Assemble all rows & exemplars
    atlas_rows = []
    exemplars_by_key: Dict[str, List[Dict[str, Any]]] = {}
    extra3 = ["q74", "ring", "v5_qm_np_bar_kT4", "v5_qm_np_trap_kT4", "hbd_q2B_max_mem", "imhb_tight_mem", "source"]
    extra_pep = ["Source", "Monomer_Length", "Sequence", "rd_ring"]

    def add_3444(name: str, regime: str, pairs: List[Tuple[int, int]]):
        r, ex = _summarize_mmp_pairs(
            pairs, df3, "y", "ID", "smiles", "tpsa", "clogp", "hbd",
            "PAMPA_3444", name, regime, extra3,
        )
        atlas_rows.append(r)
        if ex:
            exemplars_by_key[f"PAMPA_3444 | {name} | {regime}"] = ex

    def add_cyc(name: str, regime: str, pairs: List[Tuple[int, int]]):
        r, ex = _summarize_mmp_pairs(
            pairs, pep_pampa, "PAMPA", "ID", "SMILES", "rd_tpsa", "rd_clogp", "rd_hbd",
            "CycPeptMPDB_PAMPA", name, regime, extra_pep,
        )
        atlas_rows.append(r)
        if ex:
            exemplars_by_key[f"CycPeptMPDB_PAMPA | {name} | {regime}"] = ex

    # 1. NH -> N-Me (3,444 stratified by exposed vs shielded & low vs high cLogP + CycPeptMPDB stratified!)
    q2b_med_nme = float(np.nanmedian([df3["hbd_q2B_max_mem"].iat[i] for i, _ in nh_to_nme_3444])) if nh_to_nme_3444 else 0.05
    add_3444("NH -> N-Me", "All", nh_to_nme_3444)
    add_3444("NH -> N-Me", "Exposed HBD (q2/B >= med)", [(i, j) for i, j in nh_to_nme_3444 if df3["hbd_q2B_max_mem"].iat[i] >= q2b_med_nme])
    add_3444("NH -> N-Me", "Shielded HBD (q2/B < med)", [(i, j) for i, j in nh_to_nme_3444 if df3["hbd_q2B_max_mem"].iat[i] < q2b_med_nme])
    add_3444("NH -> N-Me", "Low/Mod cLogP (<4.0)", [(i, j) for i, j in nh_to_nme_3444 if df3["clogp"].iat[i] < 4.0])
    add_3444("NH -> N-Me", "High cLogP (>=4.0)", [(i, j) for i, j in nh_to_nme_3444 if df3["clogp"].iat[i] >= 4.0])

    add_cyc("NH -> N-Me", "All", cyc_nme)
    add_cyc("NH -> N-Me", "Low/Mod cLogP (<3.5)", [(i, j) for i, j in cyc_nme if pep_pampa["rd_clogp"].iat[i] < 3.5])
    add_cyc("NH -> N-Me", "High cLogP (>=4.5)", [(i, j) for i, j in cyc_nme if pep_pampa["rd_clogp"].iat[i] >= 4.5])
    add_cyc("NH -> N-Me", "High HBD (>=4)", [(i, j) for i, j in cyc_nme if pep_pampa["rd_hbd"].iat[i] >= 4])
    add_cyc("NH -> N-Me", "Low HBD (<=2)", [(i, j) for i, j in cyc_nme if pep_pampa["rd_hbd"].iat[i] <= 2])

    # 2. Amide -> Ester
    add_3444("Amide -> Ester", "All", amide_to_ester_3444)
    add_cyc("Amide -> Ester (Depsipeptide)", "All", cyc_ester)
    add_cyc("Amide -> Ester (Depsipeptide)", "Low/Mod cLogP (<4.0)", [(i, j) for i, j in cyc_ester if pep_pampa["rd_clogp"].iat[i] < 4.0])
    add_cyc("Amide -> Ester (Depsipeptide)", "High cLogP (>=4.0)", [(i, j) for i, j in cyc_ester if pep_pampa["rd_clogp"].iat[i] >= 4.0])

    # 3. L -> D Stereoisomer Flip
    add_3444("Stereoisomer Inversion (InChIKey-14)", "All pairs (|dy| distribution)", [(i, j) if df3["y"].iat[j] >= df3["y"].iat[i] else (j, i) for i, j in stereo_pairs_3444])
    add_cyc("L -> D Stereoisomer Flip", "All", cyc_ld)
    add_cyc("L -> D Stereoisomer Flip", "Magnitude |dy| (optimal vs poor)", [(i, j) if pep_pampa["PAMPA"].iat[j] >= pep_pampa["PAMPA"].iat[i] else (j, i) for i, j in cyc_ld])

    # 4. Ph -> Pyridine / Pyrimidine
    add_3444("Ph -> Pyridine/Pyrimidine", "All", ph_to_pyr_3444)
    add_3444("Ph -> Pyridine/Pyrimidine", "Low/Mod cLogP (<4.0)", [(i, j) for i, j in ph_to_pyr_3444 if df3["clogp"].iat[i] < 4.0])
    add_3444("Ph -> Pyridine/Pyrimidine", "High cLogP (>=4.5)", [(i, j) for i, j in ph_to_pyr_3444 if df3["clogp"].iat[i] >= 4.5])
    if cyc_ph_pyr:
        add_cyc("Ph -> Pyridine (Phe -> Pal)", "All", cyc_ph_pyr)

    # 5. Halogenation (H -> F, H -> Cl, H -> CF3)
    add_3444("H -> F", "All", h_to_f_3444)
    add_3444("H -> F", "Low/Mod cLogP (<4.0)", [(i, j) for i, j in h_to_f_3444 if df3["clogp"].iat[i] < 4.0])
    add_3444("H -> F", "High cLogP (>=4.5)", [(i, j) for i, j in h_to_f_3444 if df3["clogp"].iat[i] >= 4.5])
    add_3444("H -> Cl", "All", h_to_cl_3444)
    add_3444("H -> Cl", "Low/Mod cLogP (<4.0)", [(i, j) for i, j in h_to_cl_3444 if df3["clogp"].iat[i] < 4.0])
    add_3444("H -> Cl", "High cLogP (>=4.5)", [(i, j) for i, j in h_to_cl_3444 if df3["clogp"].iat[i] >= 4.5])
    add_3444("H -> CF3", "All", h_to_cf3_3444)
    if cyc_hf:
        add_cyc("H -> F (Phe)", "All", cyc_hf)
    if cyc_hcl:
        add_cyc("H -> Cl (Phe)", "All", cyc_hcl)
    if cyc_hcf3:
        add_cyc("H -> CF3 (Phe)", "All", cyc_hcf3)

    # 6. OH -> OMe / H
    add_3444("OH -> OMe", "All", oh_to_ome_3444)
    add_3444("OH -> H", "All", oh_to_h_3444)
    if cyc_oh_ome:
        add_cyc("OH -> OMe (Tyr/Ser)", "All", cyc_oh_ome)
    if cyc_oh_h:
        add_cyc("OH -> H (Tyr->Phe / Ser->Ala)", "All", cyc_oh_h)

    # 7. NH2 -> NHMe / H
    add_3444("NH2 -> NHMe", "All", nh2_to_nhme_3444)
    add_3444("NH2 -> H", "All", nh2_to_h_3444)

    # 8. Charge / Basicity Edits
    add_3444("Charge Edit: q74 0 -> +1", "Tight Matched TPSA (|dTPSA|<=5, |dHA|<=3)", q_0_to_p1_tight)
    add_3444("Charge Edit: q74 0 -> +1", "Unconfounded (dTPSA in [-2,+15], |dHA|<=4)", q_0_to_p1)
    add_3444("Charge Edit: q74 +1 -> +2", "Adding HBD Amine (dTPSA>=0, dHBD>=1)", q_p1_to_p2_hbd)
    add_3444("Charge Edit: q74 +1 -> +2", "All Local Edits (incl. tert-amine swaps)", q_p1_to_p2_all)

    # 9. Lipophilic Alkyl Growth
    add_3444("Lipophilic Alkyl Growth", "All", alkyl_growth)
    add_3444("Lipophilic Alkyl Growth", "Low cLogP (<3.5)", [(i, j) for i, j in alkyl_growth if df3["clogp"].iat[i] < 3.5])
    add_3444("Lipophilic Alkyl Growth", "High cLogP (>=4.5)", [(i, j) for i, j in alkyl_growth if df3["clogp"].iat[i] >= 4.5])
    add_cyc("Lipophilic Sidechain Growth", "All", cyc_alkyl)
    add_cyc("Lipophilic Sidechain Growth", "Low cLogP (<3.5)", [(i, j) for i, j in cyc_alkyl if pep_pampa["rd_clogp"].iat[i] < 3.5])
    add_cyc("Lipophilic Sidechain Growth", "High cLogP (>=4.5)", [(i, j) for i, j in cyc_alkyl if pep_pampa["rd_clogp"].iat[i] >= 4.5])

    # 10. Ring Expansion (+1 / +2)
    add_3444("Ring Expansion (+1 atom)", "All", ring_exp_1)
    add_3444("Ring Expansion (+2 atoms)", "All", ring_exp_2)

    # 11. Ether O -> CH2
    add_3444("Ether O -> CH2", "All", ether_to_ch2)

    atlas_df = pd.DataFrame(atlas_rows)
    atlas_df.to_csv(OUT_DIR / "mmp_atlas.csv", index=False)
    with open(OUT_DIR / "mmp_exemplars.json", "w") as fp:
        json.dump(clean_json(exemplars_by_key), fp, indent=2)

    print(f"  [A] Saved mmp_atlas.csv ({len(atlas_df)} rows) & mmp_exemplars.json ({len(exemplars_by_key)} categories).", flush=True)
    return {
        "n_rows": len(atlas_df),
        "q_0_to_p1_tight_pairs": q_0_to_p1_tight,
        "q_0_to_p1_pairs": q_0_to_p1,
        "q_p1_to_p2_hbd_pairs": q_p1_to_p2_hbd,
        "q_p1_to_p2_all_pairs": q_p1_to_p2_all,
        "atlas_preview": atlas_df[atlas_df["n_pairs"] >= 5].to_dict(orient="records"),
    }


# ---------------------------------------------------------------------------
# ANALYSIS B: Full 12,000+ Macrocycle Chemical Space & Scaffold Taxonomy
# ---------------------------------------------------------------------------
def run_analysis_B_taxonomy(data: Dict[str, Any]) -> Dict[str, Any]:
    print("[3/8] Running Analysis B: 12,000+ Macrocycle Chemical Space & Scaffold Taxonomy...", flush=True)
    df3 = data["df3"]
    ext = data["ext"]
    pep = data["pep"]

    def summarize_slice(
        sub: pd.DataFrame,
        group_type: str,
        group_name: str,
        corpus_name: str,
        total_n: int,
        colmap: Dict[str, Optional[str]],
    ) -> Dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {}
        y_col = colmap["y"]
        y_vals = sub[y_col].dropna() if y_col and y_col in sub.columns else pd.Series(dtype=float)
        # Exclude -10 censored for CycPeptMPDB PAMPA median/%perm if applicable
        if corpus_name.startswith("CycPeptMPDB") and len(y_vals):
            y_vals = y_vals[y_vals > -9.99]

        def med(k):
            c = colmap.get(k)
            return safe_median(sub[c]) if c and c in sub.columns else None

        return {
            "group_type": group_type,
            "group_name": group_name,
            "corpus": corpus_name,
            "n": int(n),
            "pct_of_corpus": round(100.0 * n / max(total_n, 1), 2),
            "pct_bro5": round(100.0 * float(sub[colmap["bro5"]].mean()), 2),
            "pct_mw_gt500": round(100.0 * float(sub[colmap["bro5_mw"]].mean()), 2),
            "med_mw": med("mw"),
            "med_ring": med("ring"),
            "med_tpsa": med("tpsa"),
            "med_clogp": med("clogp"),
            "med_hbd": med("hbd"),
            "med_fsp3": med("fsp3"),
            "med_pol_burial_3d": med("burial"),
            "med_npr1_mem": med("npr1"),
            "med_npr2_mem": med("npr2"),
            "med_a_min_perp_mem": med("amin"),
            "n_with_y": int(len(y_vals)),
            "med_y": float(np.median(y_vals)) if len(y_vals) else None,
            "pct_permeable_ge_m6": round(100.0 * float((y_vals >= -6.0).mean()), 2) if len(y_vals) else None,
        }

    cm3 = {
        "y": "y", "bro5": "is_bro5", "bro5_mw": "is_bro5_mw", "mw": "mw", "ring": "ring",
        "tpsa": "tpsa", "clogp": "clogp", "hbd": "hbd", "fsp3": "fsp3",
        "burial": "pol_burial_ratio", "npr1": "npr1_mem", "npr2": "npr2_mem", "amin": "a_min_perp_mem",
    }
    cm_ext = {
        "y": "y", "bro5": "is_bro5", "bro5_mw": "is_bro5_mw", "mw": "mw", "ring": "ring",
        "tpsa": "tpsa", "clogp": "clogp", "hbd": "hbd", "fsp3": "fsp3",
        "burial": "pol_burial_ratio", "npr1": "npr1_mem", "npr2": "npr2_mem", "amin": "feat_a_min_perp_mem",
    }
    cm_pep = {
        "y": "PAMPA", "bro5": "rd_is_bro5", "bro5_mw": "rd_is_bro5_mw", "mw": "rd_mw", "ring": "rd_ring",
        "tpsa": "rd_tpsa", "clogp": "rd_clogp", "hbd": "rd_hbd", "fsp3": "rd_fsp3",
        "burial": None, "npr1": None, "npr2": None, "amin": None,
    }

    rows = []
    # 1. Corpus-level comparison
    total_all = len(df3) + len(ext) + len(pep)
    rows.append(summarize_slice(df3[df3["is_rz"]], "Corpus", "Rzepiela PAMPA (3,220)", "All Corpora", total_all, cm3))
    rows.append(summarize_slice(df3[~df3["is_rz"]], "Corpus", "External PAMPA (224)", "All Corpora", total_all, cm3))
    rows.append(summarize_slice(df3, "Corpus", "Combined PAMPA (3,444)", "All Corpora", total_all, cm3))
    rows.append(summarize_slice(ext, "Corpus", "Cellular Caco-2/MDCK (757)", "All Corpora", total_all, cm_ext))
    rows.append(summarize_slice(pep, "Corpus", "CycPeptMPDB Train-Disjoint (7,913)", "All Corpora", total_all, cm_pep))

    # 2. Mutually exclusive Chemotypes (on 3,444 PAMPA, 757 Cellular, 7,913 CycPeptMPDB, and Combined 12,114)
    chemotype_order = [
        "Non-Peptidic Macrocycles (<=1 amide)",
        "Semi-Peptidic Macrocycles (2 amides)",
        "Unmethylated Cyclic Peptides (>=3 amides, 0 N-Me)",
        "N-Methylated Cyclic Peptides (>=3 amides, >=1 N-Me)",
        "Depsipeptides / Macrolactones",
        "Sulfonamide Macrocycles",
    ]
    # Build unified 12,114 dataframe for combined taxonomy
    comb_parts = [
        pd.DataFrame({
            "chemotype": df3["chemotype"], "ring": df3["ring"], "mw": df3["mw"], "tpsa": df3["tpsa"],
            "clogp": df3["clogp"], "hbd": df3["hbd"], "fsp3": df3["fsp3"],
            "is_bro5": df3["is_bro5"], "is_bro5_mw": df3["is_bro5_mw"], "y": df3["y"],
        }),
        pd.DataFrame({
            "chemotype": ext["chemotype"], "ring": ext["ring"], "mw": ext["mw"], "tpsa": ext["tpsa"],
            "clogp": ext["clogp"], "hbd": ext["hbd"], "fsp3": ext["fsp3"],
            "is_bro5": ext["is_bro5"], "is_bro5_mw": ext["is_bro5_mw"], "y": ext["y"],
        }),
        pd.DataFrame({
            "chemotype": pep["rd_chemotype"], "ring": pep["rd_ring"], "mw": pep["rd_mw"], "tpsa": pep["rd_tpsa"],
            "clogp": pep["rd_clogp"], "hbd": pep["rd_hbd"], "fsp3": pep["rd_fsp3"],
            "is_bro5": pep["rd_is_bro5"], "is_bro5_mw": pep["rd_is_bro5_mw"],
            "y": pep["PAMPA"].where(pep["PAMPA"] > -9.99, np.nan),
        }),
    ]
    comb_df = pd.concat(comb_parts, ignore_index=True)
    cm_comb = {
        "y": "y", "bro5": "is_bro5", "bro5_mw": "is_bro5_mw", "mw": "mw", "ring": "ring",
        "tpsa": "tpsa", "clogp": "clogp", "hbd": "hbd", "fsp3": "fsp3",
        "burial": None, "npr1": None, "npr2": None, "amin": None,
    }

    for ct in chemotype_order:
        r3 = summarize_slice(df3[df3["chemotype"] == ct], "Chemotype", ct, "PAMPA_3444", len(df3), cm3)
        if r3:
            rows.append(r3)
        re = summarize_slice(ext[ext["chemotype"] == ct], "Chemotype", ct, "Cellular_757", len(ext), cm_ext)
        if re:
            rows.append(re)
        rp = summarize_slice(pep[pep["rd_chemotype"] == ct], "Chemotype", ct, "CycPeptMPDB_7913", len(pep), cm_pep)
        if rp:
            rows.append(rp)
        rc = summarize_slice(comb_df[comb_df["chemotype"] == ct], "Chemotype", ct, "Combined_12114", len(comb_df), cm_comb)
        if rc:
            rows.append(rc)

    # 3. Ring-size bins across 3,444 PAMPA, 757 Cellular, 7,913 CycPeptMPDB, Combined 12,114
    ring_bins = ["<12", "12", "13", "14", "15", "16-18", "19-24", ">=25"]
    df3["ring_bin"] = df3["ring"].map(ring_size_bin)
    ext["ring_bin"] = ext["ring"].map(ring_size_bin)
    pep["ring_bin"] = pep["rd_ring"].map(ring_size_bin)
    comb_df["ring_bin"] = comb_df["ring"].map(ring_size_bin)

    for rb in ring_bins:
        for sub, cname, cm, tot in [
            (df3[df3["ring_bin"] == rb], "PAMPA_3444", cm3, len(df3)),
            (ext[ext["ring_bin"] == rb], "Cellular_757", cm_ext, len(ext)),
            (pep[pep["ring_bin"] == rb], "CycPeptMPDB_7913", cm_pep, len(pep)),
            (comb_df[comb_df["ring_bin"] == rb], "Combined_12114", cm_comb, len(comb_df)),
        ]:
            if len(sub) > 0:
                rows.append(summarize_slice(sub, "Ring_Size_Bin", rb, cname, tot, cm))

    tax_df = pd.DataFrame(rows)
    tax_df.to_csv(OUT_DIR / "chemspace_taxonomy.csv", index=False)

    # Pick 1 clean representative exemplar per chemotype (for visual-artist figM_R1!)
    chemotype_exemplars = []
    for ct in chemotype_order:
        sub = df3[(df3["chemotype"] == ct) & (~df3["floor"])].copy()
        if len(sub) == 0:
            sub = df3[df3["chemotype"] == ct].copy()
        if len(sub) > 0:
            # Pick compound closest to median MW, TPSA, and y (prefer neutral & well-defined stereo)
            med_y = sub["y"].median()
            med_mw = sub["mw"].median()
            med_tpsa = sub["tpsa"].median()
            sub["dist"] = (
                ((sub["y"] - med_y) / (sub["y"].std() + 1e-6)) ** 2
                + ((sub["mw"] - med_mw) / (sub["mw"].std() + 1e-6)) ** 2
                + ((sub["tpsa"] - med_tpsa) / (sub["tpsa"].std() + 1e-6)) ** 2
            )
            best = sub.sort_values("dist").iloc[0]
            chemotype_exemplars.append({
                "chemotype": ct,
                "corpus": "PAMPA_3444",
                "id": str(best["ID"]),
                "smiles": str(best["smiles"]),
                "y": float(best["y"]),
                "mw": float(best["mw"]),
                "ring": int(best["ring"]),
                "tpsa": float(best["tpsa"]),
                "clogp": float(best["clogp"]),
                "hbd": int(best["hbd"]),
                "n_in_3444": int(len(df3[df3["chemotype"] == ct])),
                "n_in_12114": int(len(comb_df[comb_df["chemotype"] == ct])),
            })

    print(f"  [B] Saved chemspace_taxonomy.csv ({len(tax_df)} rows).", flush=True)
    return {
        "total_macrocycles": int(total_all),
        "corpus_summary": tax_df[tax_df["group_type"] == "Corpus"].to_dict(orient="records"),
        "chemotype_3444": tax_df[(tax_df["group_type"] == "Chemotype") & (tax_df["corpus"] == "PAMPA_3444")].to_dict(orient="records"),
        "chemotype_12114": tax_df[(tax_df["group_type"] == "Chemotype") & (tax_df["corpus"] == "Combined_12114")].to_dict(orient="records"),
        "chemotype_exemplars": chemotype_exemplars,
    }


# ---------------------------------------------------------------------------
# ANALYSIS C: HBD Hierarchy, Hydration Bridge & CycPeptMPDB Monomer Atlas
# ---------------------------------------------------------------------------
def run_analysis_C_hbd_hydration_monomers(data: Dict[str, Any]) -> Dict[str, Any]:
    print("[4/8] Running Analysis C: HBD Hierarchy, Hydration Bridge & 385-Monomer Atlas...", flush=True)
    df3 = data["df3"]
    mols3 = data["mols3"]
    pep = data["pep"]
    mon = data["mon"]
    hyd_cache = data["hyd_cache"]
    hyd_err = data["hyd_class_err"]

    # --- C1. Experimental Hydration Ladder (N=426) ---
    h_rows = []
    for r in hyd_cache["records"]:
        m = Chem.MolFromSmiles(r["smiles"])
        # Fine-grained functional group classification
        fg = r["chem_class"]
        if m is not None:
            if m.HasSubstructMatch(SMARTS["amide_any"]):
                fg = "Amide"
            elif m.HasSubstructMatch(SMARTS["cooh"]):
                fg = "Carboxylic Acid (neutral)"
            elif m.HasSubstructMatch(SMARTS["phenol_oh"]):
                fg = "Phenol OH"
            elif m.HasSubstructMatch(SMARTS["aliph_oh"]):
                fg = "Aliphatic Alcohol OH"
            elif m.HasSubstructMatch(Chem.MolFromSmarts("[NX3H2;!$(NC=O)]")):
                fg = "Primary Amine (NH2)"
            elif m.HasSubstructMatch(Chem.MolFromSmarts("[NX3H1;!$(NC=O)]")):
                fg = "Secondary Amine (NH)"
            elif m.HasSubstructMatch(Chem.MolFromSmarts("[NX3H0;!$(NC=O);!$(N=O);!$(N#C)]")):
                fg = "Tertiary Amine (NR3)"
            elif m.HasSubstructMatch(SMARTS["pyridine_azine"]):
                fg = "Pyridine / Azine (sp2 N)"
            elif m.HasSubstructMatch(SMARTS["ester"]):
                fg = "Ester"
            elif m.HasSubstructMatch(Chem.MolFromSmarts("[#6][CX3](=O)[#6]")):
                fg = "Ketone / Aldehyde"
            elif m.HasSubstructMatch(Chem.MolFromSmarts("[#6][OX2H0][#6]")):
                fg = "Ether"
            elif m.HasSubstructMatch(Chem.MolFromSmarts("[CX2]#[NX1]")):
                fg = "Nitrile"
            elif m.HasSubstructMatch(Chem.MolFromSmarts("[$([NX3](=O)=O),$([NX3+](=O)[O-])]")):
                fg = "Nitro"
            elif m.HasSubstructMatch(Chem.MolFromSmarts("[#16]")):
                fg = "Sulfur (Thiol/Sulfide)"
            elif m.HasSubstructMatch(Chem.MolFromSmarts("[F,Cl,Br,I]")):
                fg = "Halide"
            elif any(a.GetIsAromatic() for a in m.GetAtoms()):
                fg = "Hydrocarbon Aromatic"
            else:
                fg = "Alkane / Alkene"
        h_rows.append({
            "name": r["name"], "smiles": r["smiles"], "chem_class": r["chem_class"],
            "fine_group": fg, "has_hbd": bool(r["has_hbd"]),
            "expt_dG_hyd": float(r["expt"]), "gbsa_lbcc": float(r["gbsa_lbcc"]),
        })
    hdf = pd.DataFrame(h_rows)

    hyd_summary_rows = []
    # Canonical 9 classes (matching hydration_class_errors.csv)
    lbcc_err = hyd_err[hyd_err["model"] == "OPLS/GB-SA (1.14*CM1A-LBCC)"].set_index("chem_class")
    for cls, g in hdf.groupby("chem_class"):
        iqr, q25, q75 = safe_iqr(g["expt_dG_hyd"])
        hyd_summary_rows.append({
            "level": "canonical_class_9",
            "group": cls,
            "n": int(len(g)),
            "has_hbd_pct": round(100.0 * g["has_hbd"].mean(), 1),
            "median_dG_hyd_kcal": float(g["expt_dG_hyd"].median()),
            "mean_dG_hyd_kcal": float(g["expt_dG_hyd"].mean()),
            "iqr_dG_hyd_kcal": iqr,
            "q25_dG_hyd_kcal": q25,
            "q75_dG_hyd_kcal": q75,
            "min_dG_hyd_kcal": float(g["expt_dG_hyd"].min()),
            "max_dG_hyd_kcal": float(g["expt_dG_hyd"].max()),
            "opls_gbsa_rmse": float(lbcc_err.loc[cls, "rmse"]) if cls in lbcc_err.index else None,
            "opls_gbsa_bias": float(lbcc_err.loc[cls, "bias"]) if cls in lbcc_err.index else None,
        })
    # Fine functional groups
    for fg, g in hdf.groupby("fine_group"):
        iqr, q25, q75 = safe_iqr(g["expt_dG_hyd"])
        err = g["gbsa_lbcc"] - g["expt_dG_hyd"]
        hyd_summary_rows.append({
            "level": "fine_functional_group",
            "group": fg,
            "n": int(len(g)),
            "has_hbd_pct": round(100.0 * g["has_hbd"].mean(), 1),
            "median_dG_hyd_kcal": float(g["expt_dG_hyd"].median()),
            "mean_dG_hyd_kcal": float(g["expt_dG_hyd"].mean()),
            "iqr_dG_hyd_kcal": iqr,
            "q25_dG_hyd_kcal": q25,
            "q75_dG_hyd_kcal": q75,
            "min_dG_hyd_kcal": float(g["expt_dG_hyd"].min()),
            "max_dG_hyd_kcal": float(g["expt_dG_hyd"].max()),
            "opls_gbsa_rmse": float(np.sqrt(np.mean(err ** 2))),
            "opls_gbsa_bias": float(np.mean(err)),
        })
    hyd_ladder_df = pd.DataFrame(hyd_summary_rows).sort_values(["level", "median_dG_hyd_kcal"])
    hyd_ladder_df.to_csv(OUT_DIR / "hydration_ladder.csv", index=False)

    # --- C2. HBD Functional-Group Hierarchy within 3,444 Macrocycles ---
    hbd_rows = []
    # Part 1: Endocyclic (ring_hbd) vs Exocyclic (exo_hbd) at matched total HBD = 1, 2, 3, 4
    for hbd_val in [1, 2, 3, 4]:
        sub = df3[df3["hbd"] == hbd_val]
        # Pure Endocyclic (exo_hbd == 0) vs Mixed (exo_hbd > 0 & ring_hbd > 0) vs Pure Exocyclic (ring_hbd == 0)
        cats = [
            ("Pure Endocyclic (exo=0)", sub[sub["exo_hbd"] == 0]),
            ("Any Exocyclic (exo>=1)", sub[sub["exo_hbd"] >= 1]),
            ("Pure Exocyclic (ring=0)", sub[sub["ring_hbd"] == 0]),
        ]
        # Mann-Whitney pure endo vs any exo
        g_endo = sub[sub["exo_hbd"] == 0]["y"]
        g_exo = sub[sub["exo_hbd"] >= 1]["y"]
        mw_p = float(mannwhitneyu(g_endo, g_exo).pvalue) if len(g_endo) >= 5 and len(g_exo) >= 5 else None
        for cname, g in cats:
            if len(g) < 3:
                continue
            hbd_rows.append({
                "analysis": "endo_vs_exo_matched_HBD",
                "slice": f"HBD={hbd_val}",
                "group": cname,
                "n": int(len(g)),
                "median_y": float(g["y"].median()),
                "mean_y": float(g["y"].mean()),
                "pct_permeable_ge_m6": round(100.0 * float((g["y"] >= -6.0).mean()), 2),
                "median_tpsa": float(g["tpsa"].median()),
                "median_clogp": float(g["clogp"].median()),
                "median_hbd_q2B_max_mem": safe_median(g["hbd_q2B_max_mem"]),
                "median_hbd_q2B_sum_mem": safe_median(g["hbd_q2B_sum_mem"]),
                "median_sasa_hbdH_mem": safe_median(g["sasa_hbdH_mem"]),
                "median_imhb_tight_mem": safe_median(g["imhb_tight_mem"]),
                "stat_metric": "mannwhitney_p_endo_vs_exo",
                "stat_value": mw_p,
            })

    # Part 2: Donor subtypes in 3,444 (using SMARTS on mols3)
    donor_flags = defaultdict(list)
    for m in mols3:
        donor_flags["Amide NH (any)"].append(m.HasSubstructMatch(SMARTS["amide_nh"]))
        donor_flags["Aliphatic OH"].append(m.HasSubstructMatch(SMARTS["aliph_oh"]))
        donor_flags["Phenol OH"].append(m.HasSubstructMatch(SMARTS["phenol_oh"]))
        donor_flags["Primary NH2 (non-amide)"].append(m.HasSubstructMatch(SMARTS["prim_nh2"]))
        donor_flags["Primary Amide CONH2"].append(m.HasSubstructMatch(SMARTS["amide_nh2"]))
        donor_flags["Sulfonamide NH"].append(m.HasSubstructMatch(SMARTS["sulfonamide_nh"]))
        donor_flags["Urea / Carbamate NH"].append(m.HasSubstructMatch(SMARTS["urea_carbamate"]) and m.HasSubstructMatch(SMARTS["amide_nh"]))
        donor_flags["Heteroaryl NH (indole/pyrazole/etc.)"].append(m.HasSubstructMatch(SMARTS["heteroaryl_nh"]))
        donor_flags["Carboxylic Acid (COOH)"].append(m.HasSubstructMatch(SMARTS["cooh"]))
        donor_flags["Zero HBD (HBD=0)"].append(rdMolDescriptors.CalcNumHBD(m) == 0)

    for dname, flags in donor_flags.items():
        mask = np.array(flags, dtype=bool)
        for sl_name, sl_mask in [
            ("All_3444", np.ones(len(df3), dtype=bool)),
            ("Matched_HBD_1_to_2", df3["hbd"].isin([1, 2]).values),
            ("Matched_HBD_2_to_3", df3["hbd"].isin([2, 3]).values),
        ]:
            g = df3[mask & sl_mask]
            if len(g) < 5:
                continue
            # Also compare against rest of slice without this donor
            g_ctrl = df3[(~mask) & sl_mask]
            delta_med = float(g["y"].median() - g_ctrl["y"].median()) if len(g_ctrl) >= 5 else None
            hbd_rows.append({
                "analysis": "donor_subtype_hierarchy",
                "slice": sl_name,
                "group": dname,
                "n": int(len(g)),
                "median_y": float(g["y"].median()),
                "mean_y": float(g["y"].mean()),
                "pct_permeable_ge_m6": round(100.0 * float((g["y"] >= -6.0).mean()), 2),
                "median_tpsa": float(g["tpsa"].median()),
                "median_clogp": float(g["clogp"].median()),
                "median_hbd_q2B_max_mem": safe_median(g["hbd_q2B_max_mem"]),
                "median_hbd_q2B_sum_mem": safe_median(g["hbd_q2B_sum_mem"]),
                "median_sasa_hbdH_mem": safe_median(g["sasa_hbdH_mem"]),
                "median_imhb_tight_mem": safe_median(g["imhb_tight_mem"]),
                "stat_metric": "delta_median_y_vs_slice_rest",
                "stat_value": delta_med,
            })

    # Part 3: Weakest-link (hbd_q2B_max_mem) vs Sum (hbd_q2B_sum_mem) vs sasa_hbdH_mem vs TPSA within constant-HBD slices
    for h_label, h_mask in [
        ("HBD=1", df3["hbd"] == 1),
        ("HBD=2", df3["hbd"] == 2),
        ("HBD=3", df3["hbd"] == 3),
        ("HBD=4", df3["hbd"] == 4),
        ("HBD>=5", df3["hbd"] >= 5),
        ("All (HBD>=1)", df3["hbd"] >= 1),
    ]:
        g = df3[h_mask]
        if len(g) < 15:
            continue
        for feat_name, col, sign in [
            ("Weakest-Link (-hbd_q2B_max_mem)", "hbd_q2B_max_mem", -1.0),
            ("Donor Sum (-hbd_q2B_sum_mem)", "hbd_q2B_sum_mem", -1.0),
            ("Exposed Donor SASA (-sasa_hbdH_mem)", "sasa_hbdH_mem", -1.0),
            ("2D TPSA (-tpsa)", "tpsa", -1.0),
            ("IMM1-GB Barrier (-v5_qm_np_bar_kT4)", "v5_qm_np_bar_kT4", -1.0),
            ("HCT_asym1 (hct_asym1_all_dG_kT40)", "hct_asym1_all_dG_kT40", +1.0),
        ]:
            rho = float(spearmanr(sign * g[col], g["y"], nan_policy="omit").statistic)
            hbd_rows.append({
                "analysis": "weakest_link_vs_sum_constant_HBD",
                "slice": h_label,
                "group": feat_name,
                "n": int(len(g)),
                "median_y": float(g["y"].median()),
                "mean_y": float(g["y"].mean()),
                "pct_permeable_ge_m6": round(100.0 * float((g["y"] >= -6.0).mean()), 2),
                "median_tpsa": float(g["tpsa"].median()),
                "median_clogp": float(g["clogp"].median()),
                "median_hbd_q2B_max_mem": safe_median(g["hbd_q2B_max_mem"]),
                "median_hbd_q2B_sum_mem": safe_median(g["hbd_q2B_sum_mem"]),
                "median_sasa_hbdH_mem": safe_median(g["sasa_hbdH_mem"]),
                "median_imhb_tight_mem": safe_median(g["imhb_tight_mem"]),
                "stat_metric": "spearman_rho_with_y",
                "stat_value": rho,
            })

    hbd_df = pd.DataFrame(hbd_rows)
    hbd_df.to_csv(OUT_DIR / "hbd_hierarchy.csv", index=False)

    # --- C3. CycPeptMPDB 385-Monomer Permeability Atlas (strictly train-disjoint uncensored PAMPA) ---
    pep_pampa = pep[pep["PAMPA"].notna() & (pep["PAMPA"] > -9.99)].copy().reset_index(drop=True)
    pep_pampa["src_med_pampa"] = pep_pampa.groupby("Source")["PAMPA"].transform("median")
    pep_pampa["within_src_resid"] = pep_pampa["PAMPA"] - pep_pampa["src_med_pampa"]
    pep_pampa["has_free_cooh"] = [
        Chem.MolFromSmiles(str(s)).HasSubstructMatch(SMARTS["cooh"]) if Chem.MolFromSmiles(str(s)) is not None else False
        for s in pep_pampa["SMILES"]
    ]
    pep_pampa_all = pep[pep["PAMPA"].notna()].reset_index(drop=True)
    pep_caco = pep[pep["Caco2"].notna() & (pep["Caco2"] > -9.99)].reset_index(drop=True)

    corpus_med_pampa = float(pep_pampa["PAMPA"].median())
    corpus_med_caco = float(pep_caco["Caco2"].median())

    sym_to_pampa_vals: Dict[str, List[float]] = defaultdict(list)
    sym_to_resid_vals: Dict[str, List[float]] = defaultdict(list)
    sym_to_sources: Dict[str, List[str]] = defaultdict(list)
    sym_to_free_cooh: Dict[str, List[bool]] = defaultdict(list)
    sym_to_all_count: Dict[str, int] = defaultdict(int)
    sym_to_cens_count: Dict[str, int] = defaultdict(int)
    sym_to_caco_vals: Dict[str, List[float]] = defaultdict(list)

    for _, r in pep_pampa_all.iterrows():
        try:
            seq = ast.literal_eval(str(r["Sequence"]))
        except Exception:
            continue
        p_val = float(r["PAMPA"])
        is_cens = p_val <= -9.99
        for sym in set(seq):
            sym_to_all_count[sym] += 1
            if is_cens:
                sym_to_cens_count[sym] += 1

    for _, r in pep_pampa.iterrows():
        try:
            seq = ast.literal_eval(str(r["Sequence"]))
        except Exception:
            continue
        p_val = float(r["PAMPA"])
        res_val = float(r["within_src_resid"])
        src_str = str(r["Source"])
        fc = bool(r["has_free_cooh"])
        for sym in set(seq):
            sym_to_pampa_vals[sym].append(p_val)
            sym_to_resid_vals[sym].append(res_val)
            sym_to_sources[sym].append(src_str)
            sym_to_free_cooh[sym].append(fc)

    for _, r in pep_caco.iterrows():
        try:
            seq = ast.literal_eval(str(r["Sequence"]))
        except Exception:
            continue
        c_val = float(r["Caco2"])
        for sym in set(seq):
            sym_to_caco_vals[sym].append(c_val)

    mon_rows = []
    for _, mr in mon.iterrows():
        sym = str(mr["Symbol"])
        vals = np.array(sym_to_pampa_vals.get(sym, []), dtype=float)
        rvals = np.array(sym_to_resid_vals.get(sym, []), dtype=float)
        srcs = sym_to_sources.get(sym, [])
        fcs = sym_to_free_cooh.get(sym, [])
        n_unc = len(vals)
        n_tot = sym_to_all_count.get(sym, 0)
        n_cens = sym_to_cens_count.get(sym, 0)
        cvals = np.array(sym_to_caco_vals.get(sym, []), dtype=float)
        iqr, q25, q75 = safe_iqr(vals)
        med_p = float(np.median(vals)) if n_unc > 0 else None
        med_res = float(np.median(rvals)) if len(rvals) > 0 else None
        delta_p = float(med_p - corpus_med_pampa) if med_p is not None else None
        n_src = len(set(srcs))
        top_src = pd.Series(srcs).value_counts().index[0] if srcs else ""
        top_src_pct = round(100.0 * pd.Series(srcs).value_counts().iloc[0] / len(srcs), 1) if srcs else None
        pct_free_cooh = round(100.0 * float(np.mean(fcs)), 1) if fcs else None

        # Classify monomer structural motif
        cap_smi = str(mr["capped_SMILES"]) if pd.notna(mr["capped_SMILES"]) else ""
        is_nme = bool(sym.startswith(("me", "Me_", "Me")) or sym == "Sar")
        is_d = bool(sym.startswith(("d", "Me_d")) and not sym.startswith("de"))
        is_depsi = bool("(N->O)" in sym or "hydroxy" in str(mr.get("Compound_Name", "")).lower())
        is_peptoid = bool(sym.endswith("_Gly") or sym == "Sar" or "peptoid" in str(mr.get("Compound_Name", "")).lower())

        note = ""
        if sym == "D" and pct_free_cooh is not None and pct_free_cooh < 5.0:
            note = "Side-chain lactam cyclized in 2013_CHUGAI Lariat library (0% free COOH!)"
        elif sym in {"Me_Phe(3-Cl)", "Nal", "Bn(4-Cl)_Gly"}:
            note = "Hyper-lipophilic haloaryl/naphthyl membrane-trapping killer"
        elif top_src_pct is not None and top_src_pct >= 90.0 and n_unc >= 20:
            note = f"Single-library enriched ({top_src_pct:.0f}% {top_src})"

        mon_rows.append({
            "Symbol": sym,
            "Compound_Name": str(mr["Compound_Name"]) if pd.notna(mr["Compound_Name"]) else "",
            "Monomer_Type": str(mr["Monomer_Type"]) if pd.notna(mr["Monomer_Type"]) else "",
            "Natural_Analog": str(mr["Natural_Analog"]) if pd.notna(mr["Natural_Analog"]) else "",
            "capped_SMILES": cap_smi,
            "replaced_SMILES": str(mr["replaced_SMILES"]) if pd.notna(mr["replaced_SMILES"]) else "",
            "MolWt": float(mr["MolWt"]) if pd.notna(mr["MolWt"]) else None,
            "MolLogP": float(mr["MolLogP"]) if pd.notna(mr["MolLogP"]) else None,
            "TPSA": float(mr["TPSA"]) if pd.notna(mr["TPSA"]) else None,
            "NumHDonors": int(mr["NumHDonors"]) if pd.notna(mr["NumHDonors"]) else None,
            "NumHAcceptors": int(mr["NumHAcceptors"]) if pd.notna(mr["NumHAcceptors"]) else None,
            "is_n_methylated": is_nme,
            "is_d_amino_acid": is_d,
            "is_depsipeptide": is_depsi,
            "is_peptoid": is_peptoid,
            "n_peptides_disj_uncens": int(n_unc),
            "n_peptides_disj_total": int(n_tot),
            "pct_censored": round(100.0 * n_cens / n_tot, 2) if n_tot > 0 else None,
            "n_distinct_sources": int(n_src),
            "top_source": top_src,
            "top_source_pct": top_src_pct,
            "pct_free_cooh_in_peptides": pct_free_cooh,
            "qualified_n20": bool(n_unc >= 20),
            "median_pampa": med_p,
            "mean_pampa": float(np.mean(vals)) if n_unc > 0 else None,
            "iqr_pampa": iqr,
            "q25_pampa": q25,
            "q75_pampa": q75,
            "delta_vs_corpus_median": delta_p,
            "median_within_source_delta": med_res,
            "pct_permeable_ge_m6": round(100.0 * float((vals >= -6.0).mean()), 2) if n_unc > 0 else None,
            "n_caco2_disj_uncens": int(len(cvals)),
            "median_caco2": float(np.median(cvals)) if len(cvals) > 0 else None,
            "chemistry_note": note,
        })

    mon_atlas = pd.DataFrame(mon_rows).sort_values(
        ["qualified_n20", "median_pampa"], ascending=[False, False]
    )
    mon_atlas.to_csv(OUT_DIR / "monomer_atlas.csv", index=False)

    qual = mon_atlas[mon_atlas["qualified_n20"]].copy()
    top15 = qual.head(15).to_dict(orient="records")
    bot15 = qual.tail(15).sort_values("median_pampa", ascending=True).to_dict(orient="records")
    qual_ws = qual.sort_values("median_within_source_delta", ascending=False)
    top15_ws = qual_ws.head(15).to_dict(orient="records")
    bot15_ws = qual_ws.tail(15).sort_values("median_within_source_delta", ascending=True).to_dict(orient="records")
    # Canonical natural + methylated amino acid showcase (n>=10)
    canon_syms = ["meI", "meF", "meV", "Sar", "meL", "meA", "P", "dL", "dF", "dV", "I", "L", "F", "V", "A", "G", "T", "S", "K", "W", "R", "Y", "Q", "D"]
    canon_tbl = mon_atlas[mon_atlas["Symbol"].isin(canon_syms)].sort_values("median_pampa", ascending=False).to_dict(orient="records")

    print(
        f"  [C] Saved hydration_ladder.csv ({len(hyd_ladder_df)} rows), hbd_hierarchy.csv ({len(hbd_df)} rows), "
        f"monomer_atlas.csv ({len(mon_atlas)} monomers; {len(qual)} with n>=20).",
        flush=True,
    )
    return {
        "corpus_med_pampa_cycpept": corpus_med_pampa,
        "corpus_med_caco2_cycpept": corpus_med_caco,
        "n_monomers_total": int(len(mon_atlas)),
        "n_monomers_ge20": int(len(qual)),
        "top15_boosting_monomers_raw": top15,
        "bottom15_killing_monomers_raw": bot15,
        "top15_boosting_monomers_within_source": top15_ws,
        "bottom15_killing_monomers_within_source": bot15_ws,
        "canonical_aa_and_nme_ladder": canon_tbl,
        "hydration_canonical_9": hyd_ladder_df[hyd_ladder_df["level"] == "canonical_class_9"].to_dict(orient="records"),
    }


# ---------------------------------------------------------------------------
# ANALYSIS D: Stereochemistry, Conformational Cliffs & Chameleonicity Physics
# ---------------------------------------------------------------------------
def run_analysis_D_stereo_cliffs_chameleons(data: Dict[str, Any]) -> Dict[str, Any]:
    print("[5/8] Running Analysis D: Stereochemistry, Conformational Cliffs & Chameleonicity...", flush=True)
    df3 = data["df3"]
    mols3 = data["mols3"]
    pep = data["pep"]

    # 1. All exact InChIKey-14 stereoisomer pairs in 3,444
    stereo_all = []
    for ik14, g in df3.groupby("ik14"):
        if len(g) >= 2:
            for i, j in combinations(g.index, 2):
                # Orient so hi has higher y (more permeable) and lo has lower y
                hi, lo = (i, j) if df3["y"].iat[i] >= df3["y"].iat[j] else (j, i)
                dy = float(df3["y"].iat[hi] - df3["y"].iat[lo])
                stereo_all.append((hi, lo, dy))

    def analyze_pair_set(pair_list: List[Tuple[int, int, float]], label: str) -> Dict[str, Any]:
        if not pair_list:
            return {"label": label, "n_pairs": 0}
        # Track 3D deltas (hi - lo): hi is MORE permeable
        delta_defs = [
            ("imhb_tight_mem", "Delta imhb_tight_mem (hi - lo)", +1),
            ("hbd_q2B_max_mem", "Delta hbd_q2B_max_mem (hi - lo)", -1),
            ("hbd_q2B_sum_mem", "Delta hbd_q2B_sum_mem (hi - lo)", -1),
            ("sasa_hbdH_mem", "Delta sasa_hbdH_mem (hi - lo)", -1),
            ("sasa_pol_sr_mem", "Delta 3D-PSA sasa_pol_sr_mem (hi - lo)", -1),
            ("dipole_qm_mem", "Delta dipole_qm_mem (hi - lo)", -1),
            ("v5_qm_np_bar_kT4", "Delta IMM1-GB barrier (hi - lo)", -1),
            ("hct_asym1_all_dG_kT40", "Delta HCT_asym1_kT40 (hi - lo)", +1),
            ("v5_qm_np_cham_kT4", "Delta chameleonic shift (hi - lo)", -1),
        ]
        deltas_summary = {}
        for col, desc, exp_sign in delta_defs:
            vals = np.array([df3[col].iat[hi] - df3[col].iat[lo] for hi, lo, _ in pair_list], dtype=float)
            vals = vals[np.isfinite(vals)]
            nz = vals[np.abs(vals) > 1e-9]
            try:
                wp = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else None
            except Exception:
                wp = None
            # Direction accuracy: fraction where sign(hi - lo) == exp_sign (among non-tied)
            dir_acc = float(np.mean((nz * exp_sign) > 0) * 100.0) if len(nz) else None
            deltas_summary[col] = {
                "description": desc,
                "expected_sign_for_hi": "+1" if exp_sign > 0 else "-1",
                "n_valid": int(len(vals)),
                "n_nontied": int(len(nz)),
                "median_delta": float(np.median(vals)) if len(vals) else None,
                "mean_delta": float(np.mean(vals)) if len(vals) else None,
                "direction_consistency_pct": dir_acc,
                "wilcoxon_p": wp,
            }

        # Model direction accuracies
        model_defs = [
            ("2D_TPSA", "tpsa", -1.0),
            ("HCT_asym1_kT40", "hct_asym1_all_dG_kT40", +1.0),
            ("IMM1_GB_PMF_v5", "v5_qm_np_bar_kT4", -1.0),
            ("HBD_q2B_max_mem", "hbd_q2B_max_mem", -1.0),
            ("PhysRes_3D_GeoGNN_v2_SWA", "oof_PhysRes_GeoGNN", +1.0),
            ("3D_Combo_Cal_Cliff", "oof_3D_Combo_Cliff", +1.0),
            ("Pure3D_ML_Ensemble", "oof_Pure3D_ML", +1.0),
        ]
        model_accs = {}
        for mname, col, sign in model_defs:
            if col not in df3.columns:
                continue
            sc = sign * df3[col].values
            ok = [(hi, lo) for hi, lo, _ in pair_list if np.isfinite(sc[hi]) and np.isfinite(sc[lo]) and sc[hi] != sc[lo]]
            tied = len(pair_list) - len(ok)
            acc = float(np.mean([sc[hi] > sc[lo] for hi, lo in ok]) * 100.0) if ok else None
            model_accs[mname] = {"n_nontied": len(ok), "n_tied": tied, "direction_acc_pct": acc}

        dys = np.array([d for _, _, d in pair_list])
        return {
            "label": label,
            "n_pairs": int(len(pair_list)),
            "median_abs_dy": float(np.median(dys)),
            "max_abs_dy": float(np.max(dys)),
            "physics_deltas": deltas_summary,
            "model_direction_accuracy": model_accs,
        }

    stereo_ge03 = [p for p in stereo_all if p[2] >= 0.3]
    stereo_ge05 = [p for p in stereo_all if p[2] >= 0.5]
    stereo_ge10 = [p for p in stereo_all if p[2] >= 1.0]

    # 2. Conformational cliffs (ECFP4 Tanimoto >= 0.85, zero polar 2D change: |dTPSA|==0, |dHBD|==0, |dHBA|==0, same HA)
    fps = np.zeros((len(df3), 2048), dtype=np.float32)
    for i, mol in enumerate(mols3):
        bv = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        fps[i] = np.frombuffer(bv.ToBitString().encode(), dtype=np.uint8) - ord("0")
    inter = fps @ fps.T
    bits = fps.sum(axis=1)
    tani = inter / np.maximum(bits[:, None] + bits[None, :] - inter, 1.0)
    iu, ju = np.triu_indices(len(df3), k=1)
    t_vals = tani[iu, ju]
    dy_arr = np.abs(df3["y"].values[iu] - df3["y"].values[ju])
    dtpsa = np.abs(df3["tpsa"].values[iu] - df3["tpsa"].values[ju])
    dhbd = np.abs(df3["hbd"].values[iu] - df3["hbd"].values[ju])
    dhba = np.abs(df3["hba"].values[iu] - df3["hba"].values[ju])
    same_ha = df3["HA"].values[iu] == df3["HA"].values[ju]

    # Construct both the exact zero-polar-change conformational cliff set (T>=0.85, |dy|>=0.8, same HA -> n=97; and |dy|>=1.0 -> n=76)
    def build_cliff_list(mask: np.ndarray) -> List[Tuple[int, int, float]]:
        out = []
        for idx_k in np.where(mask)[0]:
            i, j = int(iu[idx_k]), int(ju[idx_k])
            hi, lo = (i, j) if df3["y"].iat[i] >= df3["y"].iat[j] else (j, i)
            out.append((hi, lo, float(df3["y"].iat[hi] - df3["y"].iat[lo])))
        return out

    conf_cliffs_dy08 = build_cliff_list((t_vals >= 0.85) & (dy_arr >= 0.8) & (dtpsa < 1e-4) & (dhbd == 0) & (dhba == 0) & same_ha)
    conf_cliffs_dy10 = build_cliff_list((t_vals >= 0.85) & (dy_arr >= 1.0) & (dtpsa < 1e-4) & (dhbd == 0) & (dhba == 0))

    # Top 4 distinct stereoisomer exemplars (prefer diverse InChIKey-14 scaffolds + MC-3451 vs MC-3443/3453!)
    stereo_sorted = sorted(stereo_ge05, key=lambda x: x[2], reverse=True)
    top_stereo_exemplars = []
    seen_ik14 = set()
    # First pick best pair per distinct InChIKey-14 connectivity, plus MC-3451 vs MC-3443 if present
    for hi, lo, dy in stereo_sorted:
        ik14 = df3["ik14"].iat[hi]
        if ik14 not in seen_ik14 or len(top_stereo_exemplars) < 6:
            if ik14 in seen_ik14 and len(seen_ik14) < 4:
                continue
            seen_ik14.add(ik14)
            m_hi, m_lo = mols3[hi], mols3[lo]
            ch_hi = Chem.FindMolChiralCenters(m_hi, includeUnassigned=True)
            ch_lo = Chem.FindMolChiralCenters(m_lo, includeUnassigned=True)
            top_stereo_exemplars.append({
                "ik14": ik14,
                "high_id": str(df3["ID"].iat[hi]),
                "low_id": str(df3["ID"].iat[lo]),
                "high_smiles": str(df3["smiles"].iat[hi]),
                "low_smiles": str(df3["smiles"].iat[lo]),
                "y_high": float(df3["y"].iat[hi]),
                "y_low": float(df3["y"].iat[lo]),
                "dy": float(dy),
                "fold_change": float(10 ** dy),
                "tpsa": float(df3["tpsa"].iat[hi]),
                "clogp": float(df3["clogp"].iat[hi]),
                "hbd": int(df3["hbd"].iat[hi]),
                "ring": int(df3["ring"].iat[hi]),
                "source": str(df3["source"].iat[hi]),
                "chiral_hi": [c[1] for c in ch_hi],
                "chiral_lo": [c[1] for c in ch_lo],
                "imhb_tight_hi": float(df3["imhb_tight_mem"].iat[hi]),
                "imhb_tight_lo": float(df3["imhb_tight_mem"].iat[lo]),
                "hbd_q2B_max_hi": float(df3["hbd_q2B_max_mem"].iat[hi]),
                "hbd_q2B_max_lo": float(df3["hbd_q2B_max_mem"].iat[lo]),
                "sasa_hbdH_hi": float(df3["sasa_hbdH_mem"].iat[hi]),
                "sasa_hbdH_lo": float(df3["sasa_hbdH_mem"].iat[lo]),
                "sasa_pol_hi": float(df3["sasa_pol_sr_mem"].iat[hi]),
                "sasa_pol_lo": float(df3["sasa_pol_sr_mem"].iat[lo]),
                "dipole_hi": float(df3["dipole_qm_mem"].iat[hi]),
                "dipole_lo": float(df3["dipole_qm_mem"].iat[lo]),
                "imm1_bar_hi": float(df3["v5_qm_np_bar_kT4"].iat[hi]),
                "imm1_bar_lo": float(df3["v5_qm_np_bar_kT4"].iat[lo]),
                "hct_asym1_hi": float(df3["hct_asym1_all_dG_kT40"].iat[hi]),
                "hct_asym1_lo": float(df3["hct_asym1_all_dG_kT40"].iat[lo]),
            })
            if len(top_stereo_exemplars) >= 6:
                break

    # 3. Chameleons (TPSA > 140, y > -5.5) vs Polar Bricks (TPSA > 140, y < -7.0)
    hi_tpsa = df3[df3["tpsa"] > 140.0].copy()
    hi_tpsa["chameleon_class"] = np.where(
        hi_tpsa["y"] > -5.5,
        "Chameleon_Winner (TPSA>140, y>-5.5)",
        np.where(hi_tpsa["y"] < -7.0, "Polar_Brick (TPSA>140, y<-7.0)", "Intermediate (TPSA>140, -7.0<=y<=-5.5)"),
    )
    cham_cols = [
        "ID", "InchiKey", "smiles", "y", "source", "chemotype", "chameleon_class",
        "mw", "ring", "tpsa", "clogp", "hbd", "hba", "q74", "n_amide_nh", "n_amide_nme",
        "sasa_pol_sr_mem", "pol_burial_ratio", "sasa_hbdH_mem", "imhb_tight_mem",
        "hbd_q2B_max_mem", "dipole_qm_mem", "a_min_perp_mem",
        "v5_qm_np_bar_kT4", "v5_qm_np_cham_kT4", "hct_asym1_all_dG_kT40",
    ]
    hi_tpsa[cham_cols].sort_values("y", ascending=False).to_csv(OUT_DIR / "chameleons_vs_bricks.csv", index=False)

    cham_summary = {}
    for cls_name, g in hi_tpsa.groupby("chameleon_class"):
        cham_summary[cls_name] = {
            "n": int(len(g)),
            "median_y": float(g["y"].median()),
            "median_mw": float(g["mw"].median()),
            "median_ring": float(g["ring"].median()),
            "median_tpsa": float(g["tpsa"].median()),
            "median_clogp": float(g["clogp"].median()),
            "median_hbd": float(g["hbd"].median()),
            "median_n_amide_nme": float(g["n_amide_nme"].median()),
            "median_sasa_pol_sr_mem": safe_median(g["sasa_pol_sr_mem"]),
            "median_pol_burial_ratio": safe_median(g["pol_burial_ratio"]),
            "median_sasa_hbdH_mem": safe_median(g["sasa_hbdH_mem"]),
            "median_imhb_tight_mem": safe_median(g["imhb_tight_mem"]),
            "median_hbd_q2B_max_mem": safe_median(g["hbd_q2B_max_mem"]),
            "median_imm1_bar": safe_median(g["v5_qm_np_bar_kT4"]),
            "median_dipole_qm_mem": safe_median(g["dipole_qm_mem"]),
        }

    # 4. CycPeptMPDB Experimental EPSA (n=54 train-disjoint) vs 2D TPSA vs _3DPSA vs PAMPA/Caco2
    epsa_df = pep[pep["EPSA"].notna()].copy()
    epsa_df["epsa_minus_tpsa"] = epsa_df["EPSA"] - epsa_df["rd_tpsa"]
    epsa_df["epsa_to_tpsa_ratio"] = epsa_df["EPSA"] / epsa_df["rd_tpsa"].replace(0, np.nan)
    epsa_pampa = epsa_df[epsa_df["PAMPA"].notna() & (epsa_df["PAMPA"] > -9.99)]
    epsa_caco = epsa_df[epsa_df["Caco2"].notna() & (epsa_df["Caco2"] > -9.99)]

    def safe_corr(x, y):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 5 or np.std(x[ok]) < 1e-9 or np.std(y[ok]) < 1e-9:
            return {"n": int(ok.sum()), "spearman_rho": None, "pearson_r": None, "p_spearman": None}
        sr = spearmanr(x[ok], y[ok])
        pr = pearsonr(x[ok], y[ok])
        return {"n": int(ok.sum()), "spearman_rho": float(sr.statistic), "p_spearman": float(sr.pvalue), "pearson_r": float(pr.statistic)}

    epsa_analysis = {
        "n_epsa_train_disjoint": int(len(epsa_df)),
        "median_epsa": float(epsa_df["EPSA"].median()),
        "iqr_epsa": safe_iqr(epsa_df["EPSA"])[0],
        "median_2d_tpsa": float(epsa_df["rd_tpsa"].median()),
        "median_epsa_minus_tpsa": float(epsa_df["epsa_minus_tpsa"].median()),
        "median_epsa_to_tpsa_ratio": float(epsa_df["epsa_to_tpsa_ratio"].median()),
        "pct_epsa_lt_tpsa": round(100.0 * float((epsa_df["EPSA"] < epsa_df["rd_tpsa"]).mean()), 2),
        "corr_epsa_vs_2d_tpsa": safe_corr(epsa_df["EPSA"], epsa_df["rd_tpsa"]),
        "corr_epsa_vs_3dpsa": safe_corr(epsa_df["EPSA"], epsa_df["_3DPSA"]) if "_3DPSA" in epsa_df.columns else None,
        "corr_epsa_vs_pampa": safe_corr(-epsa_pampa["EPSA"], epsa_pampa["PAMPA"]),
        "corr_2d_tpsa_vs_pampa_on_epsa_set": safe_corr(-epsa_pampa["rd_tpsa"], epsa_pampa["PAMPA"]),
        "corr_epsa_vs_caco2": safe_corr(-epsa_caco["EPSA"], epsa_caco["Caco2"]),
        "corr_2d_tpsa_vs_caco2_on_epsa_set": safe_corr(-epsa_caco["rd_tpsa"], epsa_caco["Caco2"]),
        "top_epsa_chameleons": epsa_df.sort_values("epsa_minus_tpsa").head(5)[
            ["ID", "Source", "SMILES", "EPSA", "rd_tpsa", "epsa_minus_tpsa", "PAMPA", "Caco2", "rd_mw", "rd_hbd"]
        ].to_dict(orient="records"),
    }

    stereo_out = {
        "stereoisomer_all_95": analyze_pair_set(stereo_all, "All exact InChIKey-14 stereoisomer pairs"),
        "stereoisomer_dy_ge_0p3": analyze_pair_set(stereo_ge03, "Stereoisomer pairs |dy| >= 0.3"),
        "stereoisomer_dy_ge_0p5": analyze_pair_set(stereo_ge05, "Stereoisomer pairs |dy| >= 0.5"),
        "stereoisomer_dy_ge_1p0": analyze_pair_set(stereo_ge10, "Stereoisomer pairs |dy| >= 1.0"),
        "conformational_cliffs_T85_dy08_sameHA": analyze_pair_set(conf_cliffs_dy08, "Conformational cliffs (ECFP4>=0.85, |dTPSA|=0, |dHBD|=0, |dHBA|=0, same HA, |dy|>=0.8)"),
        "conformational_cliffs_T85_dy10": analyze_pair_set(conf_cliffs_dy10, "Conformational cliffs (ECFP4>=0.85, |dTPSA|=0, |dHBD|=0, |dHBA|=0, |dy|>=1.0)"),
        "top_stereoisomer_exemplars": top_stereo_exemplars,
        "chameleons_vs_bricks_summary": cham_summary,
        "top_5_chameleons_tpsa_gt140": hi_tpsa[hi_tpsa["y"] > -5.5].sort_values("y", ascending=False)[cham_cols].head(5).to_dict(orient="records"),
        "bottom_5_polar_bricks_tpsa_gt140": hi_tpsa[hi_tpsa["y"] < -7.0].sort_values("y", ascending=True)[cham_cols].head(5).to_dict(orient="records"),
        "cycpeptmpdb_epsa_analysis": epsa_analysis,
    }
    with open(OUT_DIR / "stereo_cliffs_analysis.json", "w") as fp:
        json.dump(clean_json(stereo_out), fp, indent=2)

    print(
        f"  [D] Saved stereo_cliffs_analysis.json (stereo={len(stereo_all)}, |dy|>=0.3:{len(stereo_ge03)}, "
        f"|dy|>=0.5:{len(stereo_ge05)}, conf_cliffs={len(conf_cliffs_dy08)}/{len(conf_cliffs_dy10)}, EPSA={len(epsa_df)}) "
        f"& chameleons_vs_bricks.csv ({len(hi_tpsa)} rows).",
        flush=True,
    )
    return stereo_out


# ---------------------------------------------------------------------------
# ANALYSIS E: Lipophilicity Bell Curve (Both Tails) + 2D cLogP x HBD Heatmap
# ---------------------------------------------------------------------------
def run_analysis_E_lipophilicity(data: Dict[str, Any]) -> Dict[str, Any]:
    print("[6/8] Running Analysis E: Both Tails of Lipophilicity Bell Curve & 2D Heatmap...", flush=True)
    df3 = data["df3"]
    ext = data["ext"]
    pep = data["pep"]

    bins = [
        ("<0", -999, 0.0),
        ("0-1", 0.0, 1.0),
        ("1-2", 1.0, 2.0),
        ("2-3", 2.0, 3.0),
        ("3-4", 3.0, 4.0),
        ("4-5", 4.0, 5.0),
        ("5-6", 5.0, 6.0),
        (">=6", 6.0, 999),
    ]

    cohorts = [
        ("PAMPA_3444_All", df3, "clogp", "y", "tpsa", "hbd", "mw", True),
        ("PAMPA_Rzepiela_3220", df3[df3["is_rz"]], "clogp", "y", "tpsa", "hbd", "mw", True),
        ("PAMPA_External_224", df3[~df3["is_rz"]], "clogp", "y", "tpsa", "hbd", "mw", True),
        ("Cellular_757_All", ext, "clogp", "y", "tpsa", "hbd", "mw", False),
        ("Cellular_Passive_Caco2_ERle2", ext[(ext["assay"] == "Caco-2") & (ext["er_median"] <= 2.0)], "clogp", "y", "tpsa", "hbd", "mw", False),
        ("Cellular_MDCK_AB", ext[(ext["assay"] == "MDCK") & (ext["endpoint_type"].isin(["Log Papp AB", "Log Papp"]))], "clogp", "y", "tpsa", "hbd", "mw", False),
        ("CycPeptMPDB_PAMPA_Uncens", pep[pep["PAMPA"].notna() & (pep["PAMPA"] > -9.99)], "rd_clogp", "PAMPA", "rd_tpsa", "rd_hbd", "rd_mw", False),
        ("CycPeptMPDB_Caco2_Uncens", pep[pep["Caco2"].notna() & (pep["Caco2"] > -9.99)], "rd_clogp", "Caco2", "rd_tpsa", "rd_hbd", "rd_mw", False),
    ]

    bell_rows = []
    for cname, sub, cl_col, y_col, tp_col, hb_col, mw_col, has_p5 in cohorts:
        for bname, lo, hi in bins:
            g = sub[(sub[cl_col] >= lo) & (sub[cl_col] < hi)]
            if len(g) == 0:
                continue
            iqr, q25, q75 = safe_iqr(g[y_col])
            row = {
                "cohort": cname,
                "clogp_bin": bname,
                "n": int(len(g)),
                "median_y": float(g[y_col].median()),
                "mean_y": float(g[y_col].mean()),
                "iqr_y": iqr,
                "q25_y": q25,
                "q75_y": q75,
                "pct_permeable_ge_m6": round(100.0 * float((g[y_col] >= -6.0).mean()), 2),
                "median_tpsa": float(g[tp_col].median()),
                "median_hbd": float(g[hb_col].median()),
                "median_mw": float(g[mw_col].median()),
                "median_imm1_bar": safe_median(g["v5_qm_np_bar_kT4"]) if has_p5 else (safe_median(g["feat_v5_qm_np_bar_kT4"]) if "feat_v5_qm_np_bar_kT4" in g.columns else None),
                "median_imm1_core": safe_median(g["v5_qm_np_core_kT4"]) if has_p5 else (safe_median(g["feat_v5_qm_np_core_kT4"]) if "feat_v5_qm_np_core_kT4" in g.columns else None),
                "median_imm1_trap": safe_median(g["v5_qm_np_trap_kT4"]) if has_p5 else (safe_median(g["feat_v5_qm_np_trap_kT4"]) if "feat_v5_qm_np_trap_kT4" in g.columns else None),
            }
            bell_rows.append(row)

    bell_df = pd.DataFrame(bell_rows)
    bell_df.to_csv(OUT_DIR / "clogp_bellcurve_all_assays.csv", index=False)

    # Left-tail forensic dissection: cLogP < 0 (n=109) vs 0 <= cLogP < 1
    lt0 = df3[df3["clogp"] < 0.0].copy()
    bin01 = df3[(df3["clogp"] >= 0.0) & (df3["clogp"] < 1.0)].copy()

    by_source = []
    for src, g in lt0.groupby("source"):
        by_source.append({
            "source": str(src),
            "is_rzepiela": bool("1c02090" in str(src)),
            "n": int(len(g)),
            "mean_y": float(g["y"].mean()),
            "median_y": float(g["y"].median()),
            "pct_permeable_ge_m6": round(100.0 * float((g["y"] >= -6.0).mean()), 2),
            "median_clogp": float(g["clogp"].median()),
            "median_tpsa": float(g["tpsa"].median()),
            "median_hbd": float(g["hbd"].median()),
            "median_ring": float(g["ring"].median()),
            "median_mw": float(g["mw"].median()),
            "median_pol_burial_ratio": safe_median(g["pol_burial_ratio"]),
            "median_imhb_tight_mem": safe_median(g["imhb_tight_mem"]),
            "median_imm1_bar": safe_median(g["v5_qm_np_bar_kT4"]),
        })
    by_source = sorted(by_source, key=lambda x: x["n"], reverse=True)

    lt0_out = {
        "overall_clogp_lt0": {
            "n": int(len(lt0)),
            "mean_y": float(lt0["y"].mean()),
            "median_y": float(lt0["y"].median()),
            "pct_permeable_ge_m6": round(100.0 * float((lt0["y"] >= -6.0).mean()), 2),
            "n_permeable_ge_m6": int((lt0["y"] >= -6.0).sum()),
            "median_tpsa": float(lt0["tpsa"].median()),
            "median_hbd": float(lt0["hbd"].median()),
        },
        "comparison_bin_0_to_1": {
            "n": int(len(bin01)),
            "mean_y": float(bin01["y"].mean()),
            "median_y": float(bin01["y"].median()),
            "pct_permeable_ge_m6": round(100.0 * float((bin01["y"] >= -6.0).mean()), 2),
            "rzepiela_only_mean_y": float(bin01[bin01["is_rz"]]["y"].mean()),
            "rzepiela_only_median_y": float(bin01[bin01["is_rz"]]["y"].median()),
        },
        "rzepiela_vs_external_within_lt0": {
            "rzepiela_n": int(lt0["is_rz"].sum()),
            "rzepiela_mean_y": float(lt0[lt0["is_rz"]]["y"].mean()),
            "rzepiela_median_y": float(lt0[lt0["is_rz"]]["y"].median()),
            "rzepiela_pct_perm": round(100.0 * float((lt0[lt0["is_rz"]]["y"] >= -6.0).mean()), 2),
            "external_n": int((~lt0["is_rz"]).sum()),
            "external_mean_y": float(lt0[~lt0["is_rz"]]["y"].mean()),
            "external_median_y": float(lt0[~lt0["is_rz"]]["y"].median()),
            "external_pct_perm": round(100.0 * float((lt0[~lt0["is_rz"]]["y"] >= -6.0).mean()), 2),
        },
        "by_source": by_source,
        "by_hbd_group": [
            {
                "hbd_group": lbl,
                "n": int(len(g)),
                "mean_y": float(g["y"].mean()),
                "median_y": float(g["y"].median()),
                "pct_perm": round(100.0 * float((g["y"] >= -6.0).mean()), 2),
            }
            for lbl, g in [
                ("HBD <= 3", lt0[lt0["hbd"] <= 3]),
                ("HBD 4-6", lt0[(lt0["hbd"] >= 4) & (lt0["hbd"] <= 6)]),
                ("HBD >= 7", lt0[lt0["hbd"] >= 7]),
            ]
            if len(g) > 0
        ],
        "top_5_permeable_lt0": lt0.sort_values("y", ascending=False)[
            ["ID", "smiles", "y", "clogp", "tpsa", "hbd", "q74", "ring", "mw", "pol_burial_ratio", "imhb_tight_mem", "source"]
        ].head(5).to_dict(orient="records"),
    }
    with open(OUT_DIR / "left_tail_clogp_lt0.json", "w") as fp:
        json.dump(clean_json(lt0_out), fp, indent=2)

    # 2D cLogP x HBD empirical permeability heatmap (3,444 PAMPA + CycPeptMPDB PAMPA)
    hm_bins = [("<1", -999, 1.0), ("1-2", 1.0, 2.0), ("2-3", 2.0, 3.0), ("3-4", 3.0, 4.0), ("4-5", 4.0, 5.0), ("5-6", 5.0, 6.0), (">=6", 6.0, 999)]
    hbd_bins = [("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4", 4, 4), (">=5", 5, 99)]
    hm_rows = []
    pep_pampa = pep[pep["PAMPA"].notna() & (pep["PAMPA"] > -9.99)]
    for dname, sub, cl_col, hb_col, y_col in [
        ("PAMPA_3444", df3, "clogp", "hbd", "y"),
        ("CycPeptMPDB_PAMPA", pep_pampa, "rd_clogp", "rd_hbd", "PAMPA"),
    ]:
        for cb, clo, chi in hm_bins:
            for hb, hlo, hhi in hbd_bins:
                g = sub[(sub[cl_col] >= clo) & (sub[cl_col] < chi) & (sub[hb_col] >= hlo) & (sub[hb_col] <= hhi)]
                hm_rows.append({
                    "dataset": dname,
                    "clogp_bin": cb,
                    "hbd_bin": hb,
                    "n": int(len(g)),
                    "median_y": float(g[y_col].median()) if len(g) > 0 else None,
                    "mean_y": float(g[y_col].mean()) if len(g) > 0 else None,
                    "pct_permeable_ge_m6": round(100.0 * float((g[y_col] >= -6.0).mean()), 2) if len(g) > 0 else None,
                })
    hm_df = pd.DataFrame(hm_rows)
    hm_df.to_csv(OUT_DIR / "clogp_hbd_heatmap.csv", index=False)

    print(
        f"  [E] Saved clogp_bellcurve_all_assays.csv ({len(bell_df)} rows), "
        f"clogp_hbd_heatmap.csv ({len(hm_df)} rows), left_tail_clogp_lt0.json.",
        flush=True,
    )
    return {
        "left_tail_clogp_lt0": lt0_out,
        "bellcurve_pampa_3444": bell_df[bell_df["cohort"] == "PAMPA_3444_All"].to_dict(orient="records"),
        "bellcurve_cycpept_pampa": bell_df[bell_df["cohort"] == "CycPeptMPDB_PAMPA_Uncens"].to_dict(orient="records"),
        "bellcurve_cellular_757": bell_df[bell_df["cohort"] == "Cellular_757_All"].to_dict(orient="records"),
    }


# ---------------------------------------------------------------------------
# ANALYSIS F: Charge-State Chemistry & Resolving the Charge Simpson's Paradox
# ---------------------------------------------------------------------------
def run_analysis_F_charge_and_amines(data: Dict[str, Any], res_A: Dict[str, Any]) -> Dict[str, Any]:
    print("[7/8] Running Analysis F: Charge Simpson's Paradox & Amine Chemotypes...", flush=True)
    df3 = data["df3"]
    mols3 = data["mols3"]
    ext = data["ext"]
    mols_ext = data["mols_ext"]

    charge_rows = []

    def add_charge_strata(sub: pd.DataFrame, dataset_name: str, stratum_name: str, q_col: str, y_col: str):
        for qval in [-2, -1, 0, 1, 2, 3]:
            g = sub[sub[q_col] == qval]
            if len(g) < 3:
                continue
            charge_rows.append({
                "analysis": "charge_strata",
                "dataset": dataset_name,
                "stratum": stratum_name,
                "q74": int(qval),
                "n": int(len(g)),
                "median_y": float(g[y_col].median()),
                "mean_y": float(g[y_col].mean()),
                "pct_permeable_ge_m6": round(100.0 * float((g[y_col] >= -6.0).mean()), 2),
                "median_tpsa": float(g["tpsa"].median()),
                "median_clogp": float(g["clogp"].median()),
                "median_hbd": float(g["hbd"].median()),
                "median_mw": float(g["mw"].median()),
                "median_imm1_bar": safe_median(g["v5_qm_np_bar_kT4"]) if "v5_qm_np_bar_kT4" in g.columns else safe_median(g["feat_v5_qm_np_bar_kT4"]),
            })

    # 1. Global raw averages (shows the Simpson's Paradox!)
    add_charge_strata(df3, "PAMPA_3444", "Global_Unmatched", "q74", "y")
    add_charge_strata(ext, "Cellular_757", "Global_Unmatched", "ph74_charge", "y")
    add_charge_strata(ext[ext["assay"] == "Caco-2"], "Cellular_Caco2", "Global_Unmatched", "ph74_charge", "y")
    add_charge_strata(ext[ext["assay"] == "MDCK"], "Cellular_MDCK", "Global_Unmatched", "ph74_charge", "y")

    # 2. Matched TPSA & cLogP strata on PAMPA 3,444 (resolves the Simpson's Paradox!)
    strata_defs = [
        ("Matched: TPSA 50-85 & cLogP 2.5-4.5", (df3["tpsa"].between(50, 85)) & (df3["clogp"].between(2.5, 4.5))),
        ("Matched: TPSA 60-90 & cLogP 3.0-4.5", (df3["tpsa"].between(60, 90)) & (df3["clogp"].between(3.0, 4.5))),
        ("Matched: TPSA 85-120 & cLogP 2.5-4.5", (df3["tpsa"].between(85, 120)) & (df3["clogp"].between(2.5, 4.5))),
        ("Matched: TPSA 60-90 & HBD=1", (df3["tpsa"].between(60, 90)) & (df3["hbd"] == 1)),
        ("Matched: TPSA 60-90 & HBD=2", (df3["tpsa"].between(60, 90)) & (df3["hbd"] == 2)),
        ("Matched: cLogP 3.0-4.5 & HBD<=2", (df3["clogp"].between(3.0, 4.5)) & (df3["hbd"] <= 2)),
    ]
    for sname, smask in strata_defs:
        add_charge_strata(df3[smask], "PAMPA_3444", sname, "q74", "y")

    # Matched stratum on Cellular 757
    add_charge_strata(ext[ext["tpsa"].between(60, 120) & ext["clogp"].between(2.0, 5.0)], "Cellular_757", "Matched: TPSA 60-120 & cLogP 2.0-5.0", "ph74_charge", "y")

    # 3. Within-series MMP charge shifts (0 -> +1 tight/unconfounded and +1 -> +2 adding HBD vs all)
    for label, pairs in [
        ("Within_MMP_0_to_+1_Tight_dTPSAle5", res_A["q_0_to_p1_tight_pairs"]),
        ("Within_MMP_0_to_+1_Unconfounded", res_A["q_0_to_p1_pairs"]),
        ("Within_MMP_+1_to_+2_AddHBD", res_A["q_p1_to_p2_hbd_pairs"]),
        ("Within_MMP_+1_to_+2_AllLocal", res_A["q_p1_to_p2_all_pairs"]),
    ]:
        if pairs:
            dys = np.array([df3["y"].iat[j] - df3["y"].iat[i] for i, j in pairs], dtype=float)
            dtpsa = np.array([df3["tpsa"].iat[j] - df3["tpsa"].iat[i] for i, j in pairs], dtype=float)
            dclogp = np.array([df3["clogp"].iat[j] - df3["clogp"].iat[i] for i, j in pairs], dtype=float)
            charge_rows.append({
                "analysis": "within_series_mmp_charge_shift",
                "dataset": "PAMPA_3444",
                "stratum": label,
                "q74": 1 if "0_to_+1" in label else 2,
                "n": int(len(dys)),
                "median_y": float(np.median(dys)),  # Here median_y stores median_dy!
                "mean_y": float(np.mean(dys)),
                "pct_permeable_ge_m6": round(100.0 * float(np.mean(dys <= -0.3)), 2),  # % worsened <= -0.3
                "median_tpsa": float(np.median(dtpsa)),
                "median_clogp": float(np.median(dclogp)),
                "median_hbd": None,
                "median_mw": None,
                "median_imm1_bar": safe_median([df3["v5_qm_np_bar_kT4"].iat[j] - df3["v5_qm_np_bar_kT4"].iat[i] for i, j in pairs]),
            })

    charge_df = pd.DataFrame(charge_rows)
    charge_df.to_csv(OUT_DIR / "charge_simpsons_paradox.csv", index=False)

    # --- Amine Chemotype Breakdown in PAMPA (3,444) and Cellular (757) ---
    def classify_amine_chemotypes(mols: List[Chem.Mol]) -> Dict[str, np.ndarray]:
        out = defaultdict(list)
        for m in mols:
            has_morph = m.HasSubstructMatch(SMARTS["morpholine"])
            has_pipz = m.HasSubstructMatch(SMARTS["piperazine"])
            has_pipd = m.HasSubstructMatch(SMARTS["piperidine"]) or m.HasSubstructMatch(SMARTS["pyrrolidine"])
            has_bfl = m.HasSubstructMatch(SMARTS["beta_fluoroamine"]) or m.HasSubstructMatch(SMARTS["alpha_cf3_amine"])
            has_bnz = m.HasSubstructMatch(SMARTS["benzylamine"])
            has_anil = m.HasSubstructMatch(SMARTS["aniline"])
            has_guan = m.HasSubstructMatch(SMARTS["guanidine_amidine"])
            has_pyr = m.HasSubstructMatch(SMARTS["pyridine_azine"])
            has_basic = m.HasSubstructMatch(SMARTS["basic_aliph_amine"])
            has_acyclic = has_basic and (not has_morph) and (not has_pipz) and (not has_pipd) and (not has_bnz)
            neutral_ctrl = (not has_basic) and (not has_guan) and (not has_anil)

            out["Morpholine"].append(has_morph)
            out["Piperidine / Pyrrolidine"].append(has_pipd)
            out["Piperazine"].append(has_pipz)
            out["Beta-Fluoro / Alpha-CF3 Amine"].append(has_bfl)
            out["Benzylamine"].append(has_bnz)
            out["Acyclic Aliphatic Amine"].append(has_acyclic)
            out["Aniline / Heteroaryl-NH2"].append(has_anil)
            out["Pyridine / Basic Azine (sp2 N)"].append(has_pyr)
            out["Guanidine / Amidine"].append(has_guan)
            out["No Basic Amine (Neutral Control)"].append(neutral_ctrl)
        return {k: np.array(v, dtype=bool) for k, v in out.items()}

    amine_rows = []
    for dname, sub, mols, q_col, y_col in [
        ("PAMPA_3444", df3, mols3, "q74", "y"),
        ("Cellular_757", ext, mols_ext, "ph74_charge", "y"),
    ]:
        flags_map = classify_amine_chemotypes(mols)
        for cname, mask in flags_map.items():
            g = sub[mask]
            if len(g) < 3:
                continue
            er_med = None
            pct_er2 = None
            if "er_median" in g.columns:
                er_sub = g["er_median"].dropna()
                if len(er_sub) >= 3:
                    er_med = float(er_sub.median())
                    pct_er2 = round(100.0 * float((er_sub > 2.0).mean()), 1)
            amine_rows.append({
                "dataset": dname,
                "amine_chemotype": cname,
                "n": int(len(g)),
                "median_y": float(g[y_col].median()),
                "mean_y": float(g[y_col].mean()),
                "pct_permeable_ge_m6": round(100.0 * float((g[y_col] >= -6.0).mean()), 2),
                "median_tpsa": float(g["tpsa"].median()),
                "median_clogp": float(g["clogp"].median()),
                "median_hbd": float(g["hbd"].median()),
                "pct_charged_q_ge_1": round(100.0 * float((g[q_col] >= 1).mean()), 1),
                "pct_dication_q_ge_2": round(100.0 * float((g[q_col] >= 2).mean()), 1),
                "median_er_caco2": er_med,
                "pct_er_gt2": pct_er2,
            })

    amine_df = pd.DataFrame(amine_rows)
    amine_df.to_csv(OUT_DIR / "amine_chemotypes.csv", index=False)
    print(f"  [F] Saved charge_simpsons_paradox.csv ({len(charge_df)} rows) & amine_chemotypes.csv ({len(amine_df)} rows).", flush=True)
    return {
        "global_pampa_q74": charge_df[(charge_df["dataset"] == "PAMPA_3444") & (charge_df["stratum"] == "Global_Unmatched")].to_dict(orient="records"),
        "matched_pampa_q74": charge_df[(charge_df["dataset"] == "PAMPA_3444") & (charge_df["stratum"] == "Matched: TPSA 60-90 & cLogP 3.0-4.5")].to_dict(orient="records"),
        "mmp_charge_shifts": charge_df[charge_df["analysis"] == "within_series_mmp_charge_shift"].to_dict(orient="records"),
        "amine_pampa": amine_df[amine_df["dataset"] == "PAMPA_3444"].to_dict(orient="records"),
    }


# ---------------------------------------------------------------------------
# ANALYSIS G: Quantitative P-gp Efflux (ER > 2, N = 138) SAR & Matched Pairs
# ---------------------------------------------------------------------------
def run_analysis_G_pgp_efflux(data: Dict[str, Any]) -> Dict[str, Any]:
    print("[8/8] Running Analysis G: Quantitative P-gp Efflux (N=138) SAR & Matched Pairs...", flush=True)
    ext = data["ext"]
    mols_ext = data["mols_ext"]

    er_mask = ext["er_median"].notna().values
    er_df = ext[er_mask].copy().reset_index(drop=True)
    er_mols = [mols_ext[i] for i in np.where(er_mask)[0]]
    er_df["log10_er"] = np.log10(er_df["er_median"].clip(lower=0.05))
    er_df["is_efflux"] = (er_df["er_median"] > 2.0).astype(int)
    er_df["n_basic_amine"] = [len(m.GetSubstructMatches(SMARTS["basic_aliph_amine"])) for m in er_mols]

    y_bin = er_df["is_efflux"].values
    log_er = er_df["log10_er"].values

    # Univariate ROC-AUC & Spearman rho with log10(ER)
    desc_specs = [
        ("MW", "mw", +1, [("MW > 500", lambda s: s > 500), ("MW > 600", lambda s: s > 600)]),
        ("TPSA", "tpsa", +1, [("TPSA > 90", lambda s: s > 90), ("TPSA > 120", lambda s: s > 120)]),
        ("HBD", "hbd", +1, [("HBD >= 2", lambda s: s >= 2), ("HBD >= 3", lambda s: s >= 3)]),
        ("HBA", "hba", +1, [("HBA >= 8", lambda s: s >= 8)]),
        ("N+O count", "n_plus_o", +1, [("N+O >= 8", lambda s: s >= 8), ("N+O >= 10", lambda s: s >= 10)]),
        ("cLogP", "clogp", -1, [("cLogP < 3.0", lambda s: s < 3.0), ("cLogP > 4.5", lambda s: s > 4.5)]),
        ("pH 7.4 Charge (q74)", "ph74_charge", +1, [("q74 >= +1", lambda s: s >= 1)]),
        ("Ring Size", "ring", +1, [("Ring >= 15", lambda s: s >= 15)]),
        ("Rotatable Bonds", "rotb", +1, [("RotB >= 6", lambda s: s >= 6)]),
        ("Fsp3", "fsp3", +1, [("Fsp3 >= 0.4", lambda s: s >= 0.4)]),
        ("3D Exposed Donor SASA (sasa_hbdH_mem)", "feat_sasa_hbdH_mem", +1, [("sasa_hbdH_mem > 10", lambda s: s > 10), ("sasa_hbdH_mem > 20", lambda s: s > 20)]),
        ("3D Polar SASA (sasa_pol_sr_mem)", "feat_sasa_pol_sr_mem", +1, [("sasa_pol_sr_mem > 110", lambda s: s > 110)]),
        ("3D Min Cross-Section (a_min_perp_mem)", "feat_a_min_perp_mem", +1, [("a_min_perp_mem > 80", lambda s: s > 80), ("a_min_perp_mem > 90", lambda s: s > 90)]),
        ("3D Amphiphilic Moment (amph_moment_mem)", "amph_moment_mem", +1, [("amph_moment > 2.5", lambda s: s > 2.5), ("amph_moment > 3.5", lambda s: s > 3.5)]),
        ("3D Dipole Moment (dipole_qm_min)", "feat_dipole_qm_min", +1, [("dipole > 5.0 D", lambda s: s > 5.0), ("dipole > 7.0 D", lambda s: s > 7.0)]),
        ("3D Radius of Gyration (rg_all_mem)", "feat_rg_all_mem", +1, [("Rg > 4.8 A", lambda s: s > 4.8)]),
        ("3D IMHB Tight (imhb_tight_mem)", "feat_imhb_tight_mem", +1, [("IMHB >= 1", lambda s: s >= 1)]),
        ("3D Worst Donor (hbd_q2B_max_min)", "feat_hbd_q2B_max_min", +1, [("q2/B_max > 0.05", lambda s: s > 0.05)]),
        ("IMM1-GB Barrier (v5_qm_np_bar_kT4)", "feat_v5_qm_np_bar_kT4", +1, [("Barrier > 10 kcal/mol", lambda s: s > 10)]),
        ("Caco-2 A->B Measured (y)", "y", -1, [("Log Papp AB < -5.5", lambda s: s < -5.5)]),
    ]

    pgp_rows = []
    for label, col, direction, thresh_list in desc_specs:
        if col not in er_df.columns:
            continue
        vals = er_df[col].values.astype(float)
        ok = np.isfinite(vals)
        if ok.sum() < 20:
            continue
        auc_raw = float(roc_auc_score(y_bin[ok], vals[ok]))
        auc_dir = auc_raw if direction > 0 else (1.0 - auc_raw)
        sr = spearmanr(vals[ok], log_er[ok])
        g0 = vals[ok & (y_bin == 0)]
        g1 = vals[ok & (y_bin == 1)]
        mwp = float(mannwhitneyu(g0, g1).pvalue)

        # Compute threshold hit rates
        thresh_strs = []
        best_thr_rate = None
        best_thr_ctrl = None
        for tname, tfn in thresh_list:
            tmask = tfn(er_df[col]) & ok
            n_hit = int(tmask.sum())
            n_ctrl = int((~tmask & ok).sum())
            rate_hit = float(er_df.loc[tmask, "is_efflux"].mean() * 100.0) if n_hit > 0 else None
            rate_ctrl = float(er_df.loc[(~tmask) & ok, "is_efflux"].mean() * 100.0) if n_ctrl > 0 else None
            if rate_hit is not None:
                thresh_strs.append(f"{tname}: {rate_hit:.1f}% (n={n_hit}) vs {rate_ctrl:.1f}% (n={n_ctrl})")
                if best_thr_rate is None:
                    best_thr_rate = rate_hit
                    best_thr_ctrl = rate_ctrl

        pgp_rows.append({
            "descriptor": label,
            "column": col,
            "n": int(ok.sum()),
            "roc_auc_er_gt2_raw": round(auc_raw, 4),
            "roc_auc_er_gt2_best_dir": round(max(auc_raw, 1.0 - auc_raw), 4),
            "spearman_rho_log10_er": round(float(sr.statistic), 4),
            "spearman_p": float(sr.pvalue),
            "median_er_le2": float(np.median(g0)),
            "median_er_gt2": float(np.median(g1)),
            "mannwhitney_p": mwp,
            "primary_threshold_hit_rate_pct": round(best_thr_rate, 1) if best_thr_rate is not None else None,
            "primary_threshold_ctrl_rate_pct": round(best_thr_ctrl, 1) if best_thr_ctrl is not None else None,
            "threshold_breakdown": " | ".join(thresh_strs),
        })

    pgp_df = pd.DataFrame(pgp_rows).sort_values("roc_auc_er_gt2_best_dir", ascending=False)
    pgp_df.to_csv(OUT_DIR / "pgp_efflux_sar.csv", index=False)

    # --- Find 4+ Matched Passive-vs-Efflux Caco-2 Pairs ---
    # Criteria: BOTH have low passive IMM1-GB barrier (< 10 kcal/mol), one has ER < 1.5, one has ER > 10!
    low_bar_pass = er_df[(er_df["feat_v5_qm_np_bar_kT4"] < 10.0) & (er_df["er_median"] < 1.5)].index.tolist()
    low_bar_eff = er_df[(er_df["feat_v5_qm_np_bar_kT4"] < 10.0) & (er_df["er_median"] > 10.0)].index.tolist()

    er_fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in er_mols]
    cand_pairs = []
    for i in low_bar_pass:
        for j in low_bar_eff:
            sim = float(DataStructs.TanimotoSimilarity(er_fps[i], er_fps[j]))
            dbar = abs(float(er_df["feat_v5_qm_np_bar_kT4"].iat[i] - er_df["feat_v5_qm_np_bar_kT4"].iat[j]))
            same_src = (str(er_df["source"].iat[i]) == str(er_df["source"].iat[j]))
            # Score prioritizes high Tanimoto, similar passive barrier, and same source
            score = sim + (0.15 if same_src else 0.0) - 0.03 * dbar
            cand_pairs.append((score, sim, dbar, same_src, i, j))
    cand_pairs.sort(key=lambda x: x[0], reverse=True)

    # Greedily select top 6 non-overlapping (or minimally overlapping) matched pairs with distinct compounds!
    selected_pairs = []
    used_i, used_j = set(), set()
    for score, sim, dbar, same_src, i, j in cand_pairs:
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        def pack_c(idx):
            r = er_df.iloc[idx]
            return {
                "id": str(r["id"]),
                "smiles": str(r["smiles"]),
                "source": str(r["source"]),
                "y_caco2_ab": float(r["y"]),
                "er_median": float(r["er_median"]),
                "imm1_gb_barrier_kcal": float(r["feat_v5_qm_np_bar_kT4"]),
                "imm1_gb_core_kcal": float(r["feat_v5_qm_np_core_kT4"]),
                "mw": float(r["mw"]),
                "tpsa": float(r["tpsa"]),
                "hbd": int(r["hbd"]),
                "n_plus_o": int(r["n_plus_o"]),
                "clogp": float(r["clogp"]),
                "q74": int(r["ph74_charge"]),
                "ring": int(r["ring"]),
                "sasa_hbdH_mem": float(r["feat_sasa_hbdH_mem"]),
                "a_min_perp_mem": float(r["feat_a_min_perp_mem"]),
                "amph_moment_mem": float(r["amph_moment_mem"]),
                "dipole_qm_min": float(r["feat_dipole_qm_min"]),
            }
        selected_pairs.append({
            "pair_rank": len(selected_pairs) + 1,
            "ecfp4_tanimoto": round(sim, 3),
            "same_source": bool(same_src),
            "delta_imm1_barrier_kcal": round(dbar, 2),
            "delta_y_ab": round(float(er_df["y"].iat[j] - er_df["y"].iat[i]), 3),
            "er_ratio_efflux_to_passive": round(float(er_df["er_median"].iat[j] / er_df["er_median"].iat[i]), 1),
            "passive_winner": pack_c(i),
            "efflux_victim": pack_c(j),
        })
        if len(selected_pairs) >= 6:
            break

    pgp_pairs_out = {
        "n_total_er": int(len(er_df)),
        "n_er_gt2": int((er_df["er_median"] > 2.0).sum()),
        "n_er_le2": int((er_df["er_median"] <= 2.0).sum()),
        "n_low_barrier_er_lt1p5": int(len(low_bar_pass)),
        "n_low_barrier_er_gt10": int(len(low_bar_eff)),
        "matched_pairs": selected_pairs,
    }
    with open(OUT_DIR / "pgp_matched_pairs.json", "w") as fp:
        json.dump(clean_json(pgp_pairs_out), fp, indent=2)

    print(
        f"  [G] Saved pgp_efflux_sar.csv ({len(pgp_df)} descriptors) & pgp_matched_pairs.json ({len(selected_pairs)} pairs).",
        flush=True,
    )
    return {
        "n_er": int(len(er_df)),
        "n_er_gt2": int((er_df["er_median"] > 2.0).sum()),
        "top_descriptors": pgp_df.head(10).to_dict(orient="records"),
        "matched_pairs_top4": selected_pairs[:4],
    }


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    data = load_all_datasets()

    res_A = run_analysis_A_mmp(data)
    res_B = run_analysis_B_taxonomy(data)
    res_C = run_analysis_C_hbd_hydration_monomers(data)
    res_D = run_analysis_D_stereo_cliffs_chameleons(data)
    res_E = run_analysis_E_lipophilicity(data)
    res_F = run_analysis_F_charge_and_amines(data, res_A)
    res_G = run_analysis_G_pgp_efflux(data)

    master = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runtime_seconds": round(time.time() - t0, 1),
        "leakage_and_corpus_audit": data["leakage_audit"],
        "output_files": {
            "A_mmp_atlas": "scratch/medchem_review/mmp_atlas.csv",
            "A_mmp_exemplars": "scratch/medchem_review/mmp_exemplars.json",
            "B_chemspace_taxonomy": "scratch/medchem_review/chemspace_taxonomy.csv",
            "C_hbd_hierarchy": "scratch/medchem_review/hbd_hierarchy.csv",
            "C_hydration_ladder": "scratch/medchem_review/hydration_ladder.csv",
            "C_monomer_atlas": "scratch/medchem_review/monomer_atlas.csv",
            "D_stereo_cliffs": "scratch/medchem_review/stereo_cliffs_analysis.json",
            "D_chameleons_vs_bricks": "scratch/medchem_review/chameleons_vs_bricks.csv",
            "E_clogp_bellcurve": "scratch/medchem_review/clogp_bellcurve_all_assays.csv",
            "E_clogp_hbd_heatmap": "scratch/medchem_review/clogp_hbd_heatmap.csv",
            "E_left_tail_clogp_lt0": "scratch/medchem_review/left_tail_clogp_lt0.json",
            "F_charge_simpsons_paradox": "scratch/medchem_review/charge_simpsons_paradox.csv",
            "F_amine_chemotypes": "scratch/medchem_review/amine_chemotypes.csv",
            "G_pgp_efflux_sar": "scratch/medchem_review/pgp_efflux_sar.csv",
            "G_pgp_matched_pairs": "scratch/medchem_review/pgp_matched_pairs.json",
        },
        "headline_findings": {
            "A_mmp_summary": res_A["atlas_preview"],
            "B_taxonomy_summary": res_B,
            "C_hbd_hydration_monomers": res_C,
            "D_stereo_cliffs_chameleons": {
                "stereo_ge03": res_D["stereoisomer_dy_ge_0p3"],
                "stereo_ge05": res_D["stereoisomer_dy_ge_0p5"],
                "conf_cliffs_T85_dy08": res_D["conformational_cliffs_T85_dy08_sameHA"],
                "chameleons_vs_bricks": res_D["chameleons_vs_bricks_summary"],
                "epsa_summary": res_D["cycpeptmpdb_epsa_analysis"],
            },
            "E_lipophilicity": res_E,
            "F_charge_and_amines": res_F,
            "G_pgp_efflux": res_G,
        },
    }
    with open(OUT_DIR / "MASTER_CHEMISTRY_FINDINGS.json", "w") as fp:
        json.dump(clean_json(master), fp, indent=2)

    print(f"\nALL ANALYSES A-G COMPLETE in {time.time() - t0:.1f}s! Master summary saved to {OUT_DIR / 'MASTER_CHEMISTRY_FINDINGS.json'}", flush=True)


if __name__ == "__main__":
    main()
