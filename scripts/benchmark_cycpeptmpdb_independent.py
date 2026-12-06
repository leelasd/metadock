#!/usr/bin/env python3
"""Strictly Zero-Leakage Independent Validation Benchmark on CycPeptMPDB (8,466 rows).

Evaluates 2D Baselines, Zero-Fit 3D Physics (OBC2, IMM1-GB PMF 0.85/0.85,
NEW Hydration-Unified IMM1-GB + HCT 1.00/1.00, HCT_asym1_kT40, IMM1+HCT+HBD Triad),
3D ML-Only (Pure3D_SVR, Pure3D_GeoGNN_v2_SWA), and Physics+ML Combos
(PhysRes_3D_GeoGNN_v2_SWA, 3D_Combo_Cal_RMSE, 3D_Combo_Rank) trained EXCLUSIVELY
on the N=3,444 PAMPA training dataset with ZERO retraining or leakage.

Strict Leakage Controls:
  1. Canonicalize SMILES & compute InChIKey-27 and InChIKey-14 connectivity blocks
     for clean.csv (3,444) and CycPeptMPDB_Peptide_All.csv (8,466).
  2. Exclude EVERY CycPeptMPDB row whose InChIKey-14 matches ANY training compound
     (removes both exact matches and stereoisomers of training compounds).
  3. Deduplicate remaining train-disjoint rows by InChIKey-27 (~7,913 unique peptides).
  4. Audit overlap against scratch/cross_assay/cross_assay_predictions.csv (verified 0).
  5. Compute exact max_ecfp4_tanimoto_to_train (Morgan r=2, 2048 bits) to report BOTH
     Full Train-Disjoint (InChIKey-14 not in train) AND Strict Scaffold-Novel (T < 0.50).
  6. Exclude -10.0 detection-limit censored values from continuous Spearman/Pearson/RMSE,
     and evaluate censored classification ROC-AUC separately.

Outputs (all in scratch/cycpeptmpdb_bench/):
  - leakage_audit.json
  - pampa_only_models.pt
  - cycpept_cohort.csv
  - cycpept_ensembles.pkl
  - cycpept_aimnet2.pkl
  - cycpept_physics_graphs.pkl
  - cycpeptmpdb_predictions.csv
  - cycpeptmpdb_benchmark_summary.json
  - cycpeptmpdb_assay_table.csv
  - cycpeptmpdb_source_table.csv
  - cycpeptmpdb_length_mw_table.csv
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, ChemicalForceFields as CFF, Descriptors, inchi, rdFreeSASA, rdMolDescriptors
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scratch" / "hc" / "track_gnn3d"))

from openmm_dock.permeability.imm1_gb_physics import (
    _conformer_imm1_gb_profile,
    _shrake_rupley_fast,
    compute_imm1_gb_pmf_ensemble,
)
from openmm_dock.permeability.qm_gnn_features import AIMNET2_SUPPORTED_Z, AIMNet2TorchWrapper
from train_fast_mps_3dgnn import FastFactorized3DGNN, censored_rank_loss

# ---------------------------------------------------------------------------
# Paths & Constants (100% inside workspace, matching benchmark_cross_assay_zeroshot.py)
# ---------------------------------------------------------------------------
PAMPA_CSV = REPO_ROOT / "scratch" / "medchem_review" / "ref_tables" / "clean.csv"
PAMPA_GRAPHS = REPO_ROOT / "scratch" / "hc" / "track_gnn3d" / "3d_graphs_3444.pt"
PAMPA_V5_CSV = REPO_ROOT / "scratch" / "hc" / "track_phys3d" / "phys3d_pmf_v5_3444.csv"
PAMPA_V3_CSV = REPO_ROOT / "scratch" / "hc" / "track_phys3d" / "phys3d_v3_3444.csv"
PAMPA_V2_CSV = REPO_ROOT / "scratch" / "hc" / "physics_v2_3444.csv"
AIMNET2_JPT = REPO_ROOT / "scratch" / "qm_models" / "aimnet2_wb97m_0.jpt"
CYCPEPT_CSV = REPO_ROOT / "data" / "cycpeptmpdb" / "CycPeptMPDB_Peptide_All.csv"
CROSS_ASSAY_CSV = REPO_ROOT / "scratch" / "cross_assay" / "cross_assay_predictions.csv"

OUT_DIR = REPO_ROOT / "scratch" / "cycpeptmpdb_bench"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COHORT_CSV = OUT_DIR / "cycpept_cohort.csv"
LEAKAGE_JSON = OUT_DIR / "leakage_audit.json"
MODELS_PT = OUT_DIR / "pampa_only_models.pt"
CONF_PKL = OUT_DIR / "cycpept_ensembles.pkl"
QM_PKL = OUT_DIR / "cycpept_aimnet2.pkl"
FEATS_PKL = OUT_DIR / "cycpept_physics_graphs.pkl"
PRED_CSV = OUT_DIR / "cycpeptmpdb_predictions.csv"
SUMMARY_JSON = OUT_DIR / "cycpeptmpdb_benchmark_summary.json"

MAX_WORKERS = 8

KE = 332.063713
KT_298 = 0.001987204 * 298.15
FW = 1.0 - 1.0 / 78.5
FM = 1.0 - 1.0 / 2.0

BONDI = {1: 1.20, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47, 14: 2.10, 15: 1.80, 16: 1.80, 17: 1.75, 35: 1.85, 53: 1.98}
SCL = {1: 0.85, 6: 0.72, 7: 0.79, 8: 0.85, 9: 0.88, 15: 0.86, 16: 0.96, 17: 0.80, 35: 0.80}
Z_LIST = [1, 6, 7, 8, 9, 15, 16, 17, 35, 53]
Z_MAP = {z: i for i, z in enumerate(Z_LIST)}
Z_GRID = np.array([0.0, 2.5, 5.0, 7.5, 10.0, 12.0, 14.0, 16.5, 22.0], dtype=np.float64)


def _fib(n: int) -> np.ndarray:
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / float(n))
    theta = math.pi * (1.0 + math.sqrt(5.0)) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


SPHERE_64 = _fib(64)
ORIENT_24 = _fib(24)

# Exact 35 strictly-3D SVR features (identical to benchmark_cross_assay_zeroshot.py)
SVR_3D_COLS: Tuple[str, ...] = (
    "v5_qm_np_bar_kT4", "v5_qm_np_core_kT4", "v5_qm_np_trap_kT4", "v5_qm_np_cham_kT4",
    "v5_qm_hbd25_bar_kT4", "v5_qm_hbd25_core_kT4", "v5_qm_hbd25_trap_kT4", "v5_qm_hbd25_cham_kT4",
    "v5_qm_hbd50_bar_kT4", "v5_qm_hbd50_core_kT4", "v5_qm_hbd50_trap_kT4", "v5_qm_hbd50_cham_kT4",
    "v5_mm36_asym_bar_kT4", "v5_mm36_asym_core_kT4", "v5_mm36_asym_cham_kT4",
    "v5_mm36_asym_hbd25_bar_kT4", "v5_mm36_asym_hbd25_core_kT4", "v5_mm36_asym_hbd25_cham_kT4",
    "hct_asym1_all_dG_kT40", "hct_p85_all_dG_kT40", "hct_asym1_qm_dG_kT40", "hct_p85_qm_dG_kT40",
    "hbd_q2B_max_min", "hbd_q2B_l2_min", "hbd_q2B_sum_mem", "hba_q2B_max_mem",
    "sasa_hbdH_mem", "sasa_pol_sr_mem", "sasa_pol_sr_min", "sasa_apol_sr_mem",
    "a_min_perp_mem", "rg_all_mem", "rg_polar_ratio_mem", "imhb_tight_mem", "dipole_qm_min",
)

SMARTS_NME_AMIDE = Chem.MolFromSmarts("[NX3;H0]([CH3])[CX3](=[OX1])")
SMARTS_NH_AMIDE = Chem.MolFromSmarts("[NX3;H1,H2][CX3](=[OX1])")
SMARTS_ANY_AMIDE = Chem.MolFromSmarts("[NX3][CX3](=[OX1])")


# ---------------------------------------------------------------------------
# 1. Exact Physics Helpers (HCT, OBC2, SASA, IMM1-GB PMF, Geometry)
# ---------------------------------------------------------------------------
def _born_radii_from_D(D: np.ndarray, r: np.ndarray, s: np.ndarray, gb_type: str = "HCT") -> np.ndarray:
    """Compute effective Born radii B (N,) from distance matrix D (N, N) for HCT or OBC2."""
    N = len(r)
    orad = np.maximum(r - 0.09, 0.20)
    sr = s * orad
    ri = orad[:, None]
    sj = sr[None, :]
    d = np.maximum(D, 1e-6)
    L = np.maximum(ri, np.abs(d - sj))
    U = d + sj
    mask = (ri < U) & (~np.eye(N, dtype=bool))
    invL = np.where(mask, 1.0 / np.maximum(L, 1e-6), 0.0)
    invU = np.where(mask, 1.0 / np.maximum(U, 1e-6), 0.0)
    term = (
        invL - invU
        + 0.25 * (d - sj * sj / d) * (invU * invU - invL * invL)
        + (0.5 / d) * np.log(np.where(mask, np.maximum(L, 1e-6) / np.maximum(U, 1e-6), 1.0))
    )
    I = 0.5 * np.sum(np.where(mask, term, 0.0), axis=1)
    if gb_type == "HCT":
        invB = 1.0 / orad - I
    elif gb_type == "OBC2":
        psi = I * orad
        tanh_term = np.tanh(psi - 0.8 * psi * psi + 4.85 * psi * psi * psi)
        invB = 1.0 / orad - tanh_term / np.maximum(r, 0.20)
    else:
        raise ValueError(f"Unknown gb_type: {gb_type}")
    invB = np.clip(invB, 1.0 / 50.0, 1.0 / np.maximum(orad, 0.20))
    return 1.0 / invB


def _gb_atom_W(B: np.ndarray, D: np.ndarray, q: np.ndarray) -> np.ndarray:
    BB = B[:, None] * B[None, :]
    D2 = D * D
    fGB = np.sqrt(D2 + BB * np.exp(-D2 / (4.0 * BB)))
    qq = q[:, None] * q[None, :]
    return (-0.5 * KE * (qq / fGB)).sum(axis=1)


def _shrake_rupley_64(coords: np.ndarray, D: np.ndarray, radii: np.ndarray, probe: float = 1.4) -> np.ndarray:
    rad_p = radii + probe
    n = len(radii)
    cutoff = rad_p[:, None] + rad_p[None, :]
    neigh = (D < cutoff) & (~np.eye(n, dtype=bool))
    atom_sasa = np.zeros(n, dtype=np.float64)
    n_pts = len(SPHERE_64)
    for i in range(n):
        js = np.where(neigh[i])[0]
        if len(js):
            pts = coords[i] + rad_p[i] * SPHERE_64
            dd = np.linalg.norm(pts[:, None, :] - coords[js][None, :, :], axis=-1)
            n_acc = int((~(dd < rad_p[js][None, :]).any(axis=1)).sum())
        else:
            n_acc = n_pts
        if n_acc > 0:
            atom_sasa[i] = (4.0 * math.pi * (rad_p[i] ** 2) / n_pts) * n_acc
    return atom_sasa


def _conf_Gz_multi(coords: np.ndarray, e_core_mat: np.ndarray, e_head_mat: np.ndarray, z_core: float = 10.0) -> np.ndarray:
    rc = coords - coords.mean(axis=0)
    proj = ORIENT_24 @ rc.T
    z_abs = np.abs(Z_GRID[:, None, None] + proj[None, :, :])
    f_core = 1.0 / (1.0 + np.exp((z_abs - z_core) / 1.2))
    f_head = np.maximum(0.0, 1.0 / (1.0 + np.exp((z_abs - (z_core + 5.0)) / 1.2)) - f_core)
    E_zom = np.tensordot(f_core, e_core_mat, axes=([2], [0])) + np.tensordot(f_head, e_head_mat, axes=([2], [0]))
    emin = E_zom.min(axis=1)
    G_zm = emin - KT_298 * np.log(np.mean(np.exp(-(E_zom - emin[:, None, :]) / KT_298), axis=1))
    return (G_zm - G_zm[-1:, :]).T


def _pmf_stats(Ew_c: np.ndarray, Gz_c: np.ndarray, kt: float) -> Tuple[float, float, float, float]:
    E_kz = Ew_c[:, None] + Gz_c
    emin = E_kz.min(axis=0)
    G_pmf = emin - kt * np.log(np.sum(np.exp(-(E_kz - emin[None, :]) / kt), axis=0))
    G_rel = G_pmf - G_pmf[-1]
    g_core = float(G_rel[0])
    g_int = float(G_rel[4:8].min())
    g_bar = float(G_rel.max()) - min(0.0, g_int)
    trap = max(0.0, -g_int)
    ww = np.exp(-(Ew_c - Ew_c.min()) / kt)
    ww /= ww.sum()
    g_rigid_core = float(ww @ Gz_c[:, 0])
    cham_relief = max(0.0, g_rigid_core - g_core)
    return g_bar, g_core, trap, cham_relief


def _lse_fe(E: np.ndarray, kt: float) -> float:
    m = float(E.min())
    return m - kt * math.log(float(np.exp(-(E - m) / kt).sum()))


def _min_cross_section_area(coords: np.ndarray, radii: np.ndarray) -> float:
    rc = coords - coords.mean(axis=0)
    _, _, vt = np.linalg.svd(rc, full_matrices=False)
    uv = rc @ vt[1:3].T
    u_min, v_min = (uv - radii[:, None]).min(axis=0)
    u_max, v_max = (uv + radii[:, None]).max(axis=0)
    step = 0.45
    gu = np.arange(u_min, u_max + step, step)
    gv = np.arange(v_min, v_max + step, step)
    UU, VV = np.meshgrid(gu, gv, indexing="ij")
    pts = np.stack([UU.ravel(), VV.ravel()], axis=1)
    d2 = np.sum((pts[:, None, :] - uv[None, :, :]) ** 2, axis=-1)
    return float((d2 <= (radii[None, :] ** 2)).any(axis=1).sum()) * (step * step)


# ---------------------------------------------------------------------------
# 2. Stage 1: Leakage Audit, InChIKey-14 Filtering, Zero-Bias Cohort Selection
# ---------------------------------------------------------------------------
def _agg_assay(series: pd.Series, allow_censor: bool = True) -> float:
    vals = series.dropna().values.astype(np.float64)
    if len(vals) == 0:
        return np.nan
    if allow_censor:
        unc = vals[vals > -9.99]
        if len(unc) > 0:
            return float(np.median(unc))
        return float(np.median(vals))
    return float(np.median(vals))


def _stratified_sample_df(
    df_sub: pd.DataFrame,
    n_target: int,
    assay_col: str,
    seed: int = 42,
    extra_group_col: Optional[str] = None,
    n_censored_quota: int = 0,
) -> pd.DataFrame:
    """Deterministic stratified sampling by assay decile, Monomer_Length, and optional group."""
    if len(df_sub) <= n_target:
        return df_sub.copy()
    rng = np.random.default_rng(seed)

    selected_indices: List[int] = []
    if n_censored_quota > 0:
        cens_df = df_sub[df_sub[assay_col].notna() & (df_sub[assay_col] <= -9.99)]
        k_c = min(n_censored_quota, len(cens_df))
        if k_c > 0:
            pick_c = rng.choice(cens_df.index.values, size=k_c, replace=False)
            selected_indices.extend(pick_c.tolist())

    rem_target = n_target - len(selected_indices)
    pool = df_sub.drop(index=selected_indices)
    unc_pool = pool[pool[assay_col].notna() & (pool[assay_col] > -9.99)]
    if len(unc_pool) < rem_target:
        unc_pool = pool

    # Build strata key: Monomer_Length (+ optional extra_group_col) + assay decile
    vals = unc_pool[assay_col].fillna(unc_pool[assay_col].median())
    try:
        dec = pd.qcut(vals.rank(method="first"), q=min(10, max(1, len(unc_pool) // 5)), labels=False)
    except Exception:
        dec = pd.Series(0, index=unc_pool.index)

    if extra_group_col is not None:
        strata = unc_pool["Monomer_Length"].astype(str) + "_" + unc_pool[extra_group_col].astype(str) + "_" + dec.astype(str)
    else:
        strata = unc_pool["Monomer_Length"].astype(str) + "_" + dec.astype(str)

    # Proportional allocation across strata with deterministic rounding
    counts = strata.value_counts()
    alloc = (counts / counts.sum() * rem_target).astype(int)
    # Ensure at least 1 where possible if strata count <= rem_target
    remainder = rem_target - int(alloc.sum())
    fracs = (counts / counts.sum() * rem_target) - alloc
    for st in fracs.sort_values(ascending=False).index:
        if remainder <= 0:
            break
        if alloc[st] < counts[st]:
            alloc[st] += 1
            remainder -= 1

    for st, k_st in alloc.items():
        if k_st <= 0:
            continue
        idx_st = unc_pool.index[strata == st].values
        pick = rng.choice(idx_st, size=min(int(k_st), len(idx_st)), replace=False)
        selected_indices.extend(pick.tolist())

    # Top up if needed
    if len(selected_indices) < n_target:
        leftover = unc_pool.index.difference(selected_indices).values
        need = min(n_target - len(selected_indices), len(leftover))
        if need > 0:
            selected_indices.extend(rng.choice(leftover, size=need, replace=False).tolist())

    return df_sub.loc[selected_indices].copy()


def build_strict_disjoint_cohort() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    if COHORT_CSV.exists() and LEAKAGE_JSON.exists():
        print(f"[1/6] Loading cached strict train-disjoint cohort from {COHORT_CSV}...", flush=True)
        return pd.read_csv(COHORT_CSV), json.load(open(LEAKAGE_JSON))

    t0 = time.perf_counter()
    print("[1/6] Auditing strict InChIKey-14 leakage & building CycPeptMPDB independent cohort...", flush=True)

    df_train = pd.read_csv(PAMPA_CSV)
    df_ca = pd.read_csv(CROSS_ASSAY_CSV)
    df_cyc = pd.read_csv(CYCPEPT_CSV, low_memory=False)

    # Canonicalize & compute InChIKey-27 / InChIKey-14 for PAMPA 3,444 training set
    train_ik27, train_ik14 = set(), set()
    train_fps = []
    for smi in df_train["smiles"].astype(str):
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            ik = inchi.MolToInchiKey(m)
            train_ik27.add(ik)
            train_ik14.add(ik[:14])
            train_fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048))
    for ik in df_train["InchiKey"].dropna().astype(str):
        train_ik27.add(ik)
        train_ik14.add(ik[:14])

    # Cross-assay external 757 InChIKeys
    ca_ik27, ca_ik14 = set(), set()
    for smi in df_ca["smiles"].astype(str):
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            ik = inchi.MolToInchiKey(m)
            ca_ik27.add(ik)
            ca_ik14.add(ik[:14])
    for ik in df_ca["inchikey"].dropna().astype(str):
        ca_ik27.add(ik)
        ca_ik14.add(ik[:14])

    # Canonicalize & compute InChIKey-27 / InChIKey-14 for ALL 8,466 CycPeptMPDB rows
    can_smiles_l, ik27_l, ik14_l = [], [], []
    for smi in df_cyc["SMILES"].astype(str):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            can_smiles_l.append(None)
            ik27_l.append(None)
            ik14_l.append(None)
        else:
            can_smiles_l.append(Chem.MolToSmiles(m, isomericSmiles=True))
            ik = inchi.MolToInchiKey(m)
            ik27_l.append(ik)
            ik14_l.append(ik[:14])

    df_cyc = pd.concat(
        [df_cyc, pd.DataFrame({"can_smiles": can_smiles_l, "ik27": ik27_l, "ik14": ik14_l})],
        axis=1,
    )
    n_raw = len(df_cyc)
    n_invalid = int(df_cyc["ik27"].isna().sum())
    df_cyc = df_cyc[df_cyc["ik27"].notna()].copy()

    match_tr_ik27 = df_cyc["ik27"].isin(train_ik27)
    match_tr_ik14 = df_cyc["ik14"].isin(train_ik14)
    n_match_tr_ik27_rows = int(match_tr_ik27.sum())
    n_match_tr_ik14_rows = int(match_tr_ik14.sum())
    n_match_tr_ik27_uniq = int(df_cyc.loc[match_tr_ik27, "ik27"].nunique())
    n_match_tr_ik14_uniq = int(df_cyc.loc[match_tr_ik14, "ik27"].nunique())

    # STRICT EXCLUSION by InChIKey-14 connectivity
    df_disj = df_cyc[~match_tr_ik14].copy()
    n_disj_rows = len(df_disj)
    overlap_ca_ik27 = int(df_disj["ik27"].isin(ca_ik27).sum())
    overlap_ca_ik14 = int(df_disj["ik14"].isin(ca_ik14).sum())

    # Deduplicate remaining train-disjoint rows by InChIKey-27
    grp = df_disj.groupby("ik27", sort=False)
    agg = pd.DataFrame({
        "ik27": grp["ik27"].first(),
        "ik14": grp["ik14"].first(),
        "ID": grp["ID"].first(),
        "smiles": grp["can_smiles"].first(),
        "raw_smiles": grp["SMILES"].first(),
        "Source": grp["Source"].first(),
        "All_Sources": grp["Source"].apply(lambda x: "|".join(sorted(set(x.astype(str))))),
        "Year": grp["Year"].min(),
        "Monomer_Length": grp["Monomer_Length"].first().astype(int),
        "Molecule_Shape": grp["Molecule_Shape"].first().astype(str),
        "PAMPA": grp["PAMPA"].apply(lambda x: _agg_assay(x, True)),
        "Caco2": grp["Caco2"].apply(lambda x: _agg_assay(x, True)),
        "MDCK": grp["MDCK"].apply(lambda x: _agg_assay(x, True)),
        "RRCK": grp["RRCK"].apply(lambda x: _agg_assay(x, True)),
        "EPSA": grp["EPSA"].apply(lambda x: _agg_assay(x, False)),
        "n_dup_rows": grp.size().astype(int),
    }).reset_index(drop=True)

    # Assertions for ZERO leakage
    assert len(set(agg["ik14"]) & train_ik14) == 0, "LEAKAGE ERROR: IK14 overlap with train!"
    assert len(set(agg["ik27"]) & train_ik27) == 0, "LEAKAGE ERROR: IK27 overlap with train!"

    # Select Zero-Bias High-Power Independent Cohort
    big5 = {"2020_Townsend", "2021_Kelly", "2013_CHUGAI", "2016_Furukawa", "2018_CHUGAI"}
    prio_mask = (~agg["Source"].isin(big5)) | agg["MDCK"].notna() | agg["RRCK"].notna() | agg["EPSA"].notna()
    df_prio = agg[prio_mask].copy()
    df_prio["cohort_tier"] = "priority_100pct"

    sampled_parts = [df_prio]
    sampling_log: Dict[str, Any] = {"priority_100pct": int(len(df_prio))}

    # Stratified sampling from the 5 huge combinatorial libraries (fixed seed=42)
    big5_specs = [
        ("2020_Townsend", 150, "PAMPA", None, 15),
        ("2021_Kelly", 150, "PAMPA", None, 0),
        ("2013_CHUGAI", 150, "PAMPA", "has_caco2", 0),
        ("2016_Furukawa", 150, "PAMPA", None, 4),
        ("2018_CHUGAI", 150, "Caco2", None, 0),
    ]
    for src, n_tgt, assay_col, extra_col, n_cq in big5_specs:
        sub = agg[(agg["Source"] == src) & (~prio_mask)].copy()
        if extra_col == "has_caco2":
            sub["has_caco2"] = sub["Caco2"].notna().astype(int)
        picked = _stratified_sample_df(sub, n_tgt, assay_col, seed=42, extra_group_col=extra_col, n_censored_quota=n_cq)
        if "has_caco2" in picked.columns:
            picked = picked.drop(columns=["has_caco2"])
        picked["cohort_tier"] = f"stratified_{src}"
        sampled_parts.append(picked)
        sampling_log[src] = {"pool_size": int(len(sub)), "sampled": int(len(picked))}

    df_cohort = pd.concat(sampled_parts, ignore_index=True)
    assert df_cohort["ik27"].is_unique, "Duplicate IK27 in selected cohort!"

    # Compute exact max_ecfp4_tanimoto_to_train (Morgan r=2, 2048 bits) & 2D/N-Me descriptors
    print(f"  Computing ECFP4 Tanimoto (N={len(df_cohort)} x 3,444) & 2D/N-Me properties...", flush=True)
    max_tani = np.zeros(len(df_cohort), dtype=np.float64)
    mw_l, tpsa_l, clogp_l, hbd_l, hba_l, n_nme_l, n_nh_am_l, n_am_tot_l = [], [], [], [], [], [], [], []
    for i, smi in enumerate(df_cohort["smiles"].tolist()):
        m = Chem.MolFromSmiles(smi)
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        max_tani[i] = float(max(DataStructs.BulkTanimotoSimilarity(fp, train_fps)))
        mw_l.append(float(Descriptors.MolWt(m)))
        tpsa_l.append(float(rdMolDescriptors.CalcTPSA(m)))
        clogp_l.append(float(Descriptors.MolLogP(m)))
        hbd_l.append(int(rdMolDescriptors.CalcNumHBD(m)))
        hba_l.append(int(rdMolDescriptors.CalcNumHBA(m)))
        n_nme = len(m.GetSubstructMatches(SMARTS_NME_AMIDE))
        n_nh = len(m.GetSubstructMatches(SMARTS_NH_AMIDE))
        n_tot = len(m.GetSubstructMatches(SMARTS_ANY_AMIDE))
        n_nme_l.append(n_nme)
        n_nh_am_l.append(n_nh)
        n_am_tot_l.append(n_tot)

    df_cohort["max_ecfp4_tanimoto_to_train"] = max_tani
    df_cohort["is_scaffold_novel_t050"] = max_tani < 0.50
    df_cohort["MW"] = mw_l
    df_cohort["TPSA_2D"] = tpsa_l
    df_cohort["cLogP_2D"] = clogp_l
    df_cohort["HBD_2D"] = hbd_l
    df_cohort["HBA_2D"] = hba_l
    df_cohort["n_nme_amide"] = n_nme_l
    df_cohort["n_nh_amide"] = n_nh_am_l
    df_cohort["n_amide_total"] = n_am_tot_l
    df_cohort["frac_nme_amide"] = [
        float(a) / float(b) if b > 0 else 0.0 for a, b in zip(n_nme_l, n_am_tot_l)
    ]

    leakage_audit = {
        "n_train_pampa": int(len(df_train)),
        "n_train_unique_ik27": int(len(train_ik27)),
        "n_train_unique_ik14": int(len(train_ik14)),
        "n_cycpept_raw_rows": int(n_raw),
        "n_cycpept_invalid_smiles": int(n_invalid),
        "n_excluded_train_ik27_exact_rows": int(n_match_tr_ik27_rows),
        "n_excluded_train_ik14_connectivity_rows": int(n_match_tr_ik14_rows),
        "n_excluded_train_ik27_unique": int(n_match_tr_ik27_uniq),
        "n_excluded_train_ik14_unique": int(n_match_tr_ik14_uniq),
        "n_excluded_stereoisomers_only": int(n_match_tr_ik14_uniq - n_match_tr_ik27_uniq),
        "n_train_disjoint_rows": int(n_disj_rows),
        "n_train_disjoint_unique_ik27": int(len(agg)),
        "n_train_disjoint_unique_ik14": int(agg["ik14"].nunique()),
        "overlap_cross_assay_757_ik27": int(overlap_ca_ik27),
        "overlap_cross_assay_757_ik14": int(overlap_ca_ik14),
        "n_benchmarked_cohort": int(len(df_cohort)),
        "n_benchmarked_novel_t050": int(df_cohort["is_scaffold_novel_t050"].sum()),
        "frac_benchmarked_novel_t050": float(df_cohort["is_scaffold_novel_t050"].mean()),
        "median_max_tanimoto_to_train": float(np.median(max_tani)),
        "max_tanimoto_to_train_in_cohort": float(np.max(max_tani)),
        "sampling_plan": sampling_log,
        "assay_counts_in_cohort": {
            "PAMPA_total": int(df_cohort["PAMPA"].notna().sum()),
            "PAMPA_uncensored": int((df_cohort["PAMPA"] > -9.99).sum()),
            "PAMPA_censored_neg10": int((df_cohort["PAMPA"] <= -9.99).sum()),
            "Caco2_total": int(df_cohort["Caco2"].notna().sum()),
            "Caco2_uncensored": int((df_cohort["Caco2"] > -9.99).sum()),
            "Caco2_censored_neg10": int((df_cohort["Caco2"] <= -9.99).sum()),
            "MDCK_total": int(df_cohort["MDCK"].notna().sum()),
            "RRCK_total": int(df_cohort["RRCK"].notna().sum()),
            "RRCK_uncensored": int((df_cohort["RRCK"] > -9.99).sum()),
            "EPSA_total": int(df_cohort["EPSA"].notna().sum()),
        },
        "full_disjoint_pool_assay_counts": {
            "PAMPA_uncensored": int((agg["PAMPA"] > -9.99).sum()),
            "Caco2_uncensored": int((agg["Caco2"] > -9.99).sum()),
            "MDCK_total": int(agg["MDCK"].notna().sum()),
            "RRCK_uncensored": int((agg["RRCK"] > -9.99).sum()),
            "EPSA_total": int(agg["EPSA"].notna().sum()),
        },
    }

    df_cohort.to_csv(COHORT_CSV, index=False)
    with open(LEAKAGE_JSON, "w") as f:
        json.dump(leakage_audit, f, indent=2)

    print(
        f"  Leakage audit DONE ({time.perf_counter()-t0:.1f}s): "
        f"raw={n_raw} -> excluded IK14={n_match_tr_ik14_rows} ({n_match_tr_ik27_uniq} exact + {n_match_tr_ik14_uniq - n_match_tr_ik27_uniq} stereo) "
        f"-> disjoint unique IK27={len(agg)}, cross-assay overlap={overlap_ca_ik14}",
        flush=True,
    )
    print(
        f"  Benchmarked Cohort N={len(df_cohort)} (Scaffold-Novel T<0.50: {df_cohort['is_scaffold_novel_t050'].sum()}/{len(df_cohort)} "
        f"= {100*df_cohort['is_scaffold_novel_t050'].mean():.1f}%, med Tani={np.median(max_tani):.3f})",
        flush=True,
    )
    print(f"  Assays in cohort: {leakage_audit['assay_counts_in_cohort']}", flush=True)
    return df_cohort, leakage_audit


# ---------------------------------------------------------------------------
# 3. Stage 2: PAMPA-Only Pre-Trained Models (ZERO CycPeptMPDB Labels Touched!)
# ---------------------------------------------------------------------------
def _load_pampa_k4_tensors() -> Dict[str, torch.Tensor]:
    g = torch.load(str(PAMPA_GRAPHS), weights_only=False)
    ptr = g["atom_ptr"].numpy()
    pptr = g["pair_ptr"].numpy()
    n_mol = len(ptr) - 1
    n_max = int((ptr[1:] - ptr[:-1]).max())
    k_sel = torch.tensor([0, 1, 4, 5], dtype=torch.long)
    K = 4
    d_stat = g["atom_static"].shape[1]
    d_cf = g["atom_conf_feats"].shape[2]

    X_node = torch.zeros((n_mol, K, n_max, d_stat + d_cf), dtype=torch.float32)
    coords = torch.zeros((n_mol, K, n_max, 3), dtype=torch.float32)
    atom_mask = torch.zeros((n_mol, n_max), dtype=torch.bool)
    bond_mat = torch.zeros((n_mol, n_max, n_max), dtype=torch.uint8)
    top_ge4 = torch.zeros((n_mol, n_max, n_max), dtype=torch.uint8)

    stat_all = g["atom_static"]
    acf_all = g["atom_conf_feats"][:, k_sel, :]
    crd_all = g["coords"][:, k_sel, :]
    bt_all = g["bond_type_flat"]
    t4_all = g["top_ge4_flat"]

    for i in range(n_mol):
        a0, a1 = int(ptr[i]), int(ptr[i + 1])
        na = a1 - a0
        atom_mask[i, :na] = True
        coords[i, :, :na, :] = crd_all[a0:a1].permute(1, 0, 2)
        X_node[i, :, :na, :d_stat] = stat_all[a0:a1].unsqueeze(0).expand(K, na, d_stat)
        X_node[i, :, :na, d_stat:] = acf_all[a0:a1].permute(1, 0, 2)
        p0, p1 = int(pptr[i]), int(pptr[i + 1])
        bond_mat[i, :na, :na] = bt_all[p0:p1].view(na, na)
        top_ge4[i, :na, :na] = t4_all[p0:p1].view(na, na)

    X_node = torch.nan_to_num(X_node, nan=0.0, posinf=0.0, neginf=0.0)
    conf_feats = torch.nan_to_num(g["conf_feats"][:, k_sel, :].float(), nan=0.0, posinf=0.0, neginf=0.0)
    conf_mask = g["conf_mask"][:, k_sel].bool()
    return {
        "X_node": X_node,
        "coords": coords,
        "atom_mask": atom_mask,
        "bond_mat": bond_mat,
        "top_ge4": top_ge4,
        "conf_feats": conf_feats,
        "conf_mask": conf_mask,
    }


def _train_geognn_worker(cfg: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Train one PAMPA-only GeoGNN_v2_SWA bundle (2 seeds x 24 epochs) in a dedicated worker."""
    torch.set_num_threads(cfg["num_threads"])
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    df_pampa = pd.read_csv(PAMPA_CSV)
    data = _load_pampa_k4_tensors()

    n = len(df_pampa)
    y_all = df_pampa["y"].values.astype(np.float32)
    floor_all = df_pampa["floor"].values.astype(bool)
    scaf = df_pampa["scaf"].values

    X_node_raw = data["X_node"]
    coords_raw = data["coords"]
    atom_mask_raw = data["atom_mask"]
    bond_raw = data["bond_mat"]
    t4_raw = data["top_ge4"]
    cf_raw = data["conf_feats"]
    cm_raw = data["conf_mask"]
    n_atoms_all = atom_mask_raw.sum(dim=1).numpy()

    v_atoms = X_node_raw[:, 0][atom_mask_raw]
    n_mean = v_atoms.mean(dim=0, keepdim=True)
    n_std = v_atoms.std(dim=0, keepdim=True).clamp(min=1e-4)
    cf_v = cf_raw[cm_raw]
    cf_mean = cf_v.mean(dim=0, keepdim=True)
    cf_std = cf_v.std(dim=0, keepdim=True).clamp(min=1e-4)

    y_anchor = cfg["y_anchor"]
    target = (y_all - y_anchor.astype(np.float32)).astype(np.float32) if y_anchor is not None else y_all

    sc_cnt = pd.Series(scaf).value_counts().to_dict()
    sw = np.array([1.0 / (sc_cnt[s] ** cfg["bal_alpha"]) for s in scaf], dtype=np.float32)
    sw = sw / sw.mean()

    state_dicts: List[Dict[str, torch.Tensor]] = []
    t0 = time.perf_counter()

    for sd in cfg["seeds"]:
        torch.manual_seed(sd)
        np.random.seed(sd)
        model = FastFactorized3DGNN(
            d_node=X_node_raw.shape[-1],
            d_conf=cf_raw.shape[-1],
            hidden=64,
            n_rbf=6,
            n_layers=3,
            dropout=0.22,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"], eta_min=2e-5)

        rng = np.random.default_rng(sd * 100 + 7)
        swa_acc: Optional[Dict[str, torch.Tensor]] = None
        swa_cnt = 0

        for ep in range(cfg["epochs"]):
            model.train()
            noise_len = n_atoms_all + rng.uniform(-12, 12, size=n)
            order = np.argsort(noise_len)
            batches = [order[b0 : b0 + cfg["bs"]] for b0 in range(0, n, cfg["bs"])]
            rng.shuffle(batches)
            for bi in batches:
                nb = int(n_atoms_all[bi].max())
                xn = ((X_node_raw[bi][:, :, :nb, :] - n_mean) / n_std).clamp(-6.0, 6.0).to(device)
                cr = coords_raw[bi][:, :, :nb, :].to(device)
                am = atom_mask_raw[bi][:, :nb].to(device)
                bmat = bond_raw[bi][:, :nb, :nb].to(device)
                t4 = t4_raw[bi][:, :nb, :nb].to(device)
                cf = ((cf_raw[bi] - cf_mean) / cf_std).clamp(-6.0, 6.0).to(device)
                cm = cm_raw[bi].to(device)
                yb = torch.from_numpy(target[bi]).to(device)
                fb = torch.from_numpy(floor_all[bi]).to(device)
                wb = torch.from_numpy(sw[bi]).to(device)

                opt.zero_grad()
                pred = model(xn, cr, am, bmat, t4, cf, cm, coord_noise=0.05)
                loss = censored_rank_loss(
                    pred, yb, fb if y_anchor is None else torch.zeros_like(fb), wb, rank_weight=cfg["rank_w"]
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
            sched.step()

            if ep >= cfg["epochs"] - cfg["swa_last"]:
                cur_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if swa_acc is None:
                    swa_acc = cur_sd
                else:
                    for k in swa_acc:
                        swa_acc[k] += cur_sd[k]
                swa_cnt += 1

        for k in swa_acc:
            if swa_acc[k].is_floating_point():
                swa_acc[k] /= float(swa_cnt)
        state_dicts.append(swa_acc)

    print(
        f"  Trained {cfg['mode_name']} (PAMPA N={n}, seeds={cfg['seeds']}, epochs={cfg['epochs']}, "
        f"swa={cfg['swa_last']}, dev={device}) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    bundle = {
        "state_dicts": state_dicts,
        "n_mean": n_mean,
        "n_std": n_std,
        "cf_mean": cf_mean,
        "cf_std": cf_std,
        "res_scale": cfg["res_scale"],
    }
    tmp_path = OUT_DIR / f"_bundle_{cfg['mode_name']}.pt"
    torch.save(bundle, str(tmp_path))
    return cfg["mode_name"], str(tmp_path)


def load_or_train_pampa_models() -> Dict[str, Any]:
    if MODELS_PT.exists():
        print(f"[2/6] Loading cached PAMPA-only pre-trained models from {MODELS_PT}...", flush=True)
        return torch.load(str(MODELS_PT), weights_only=False)

    t0 = time.perf_counter()
    print("[2/6] Training EXACT PAMPA-only models on N=3,444 (ZERO CycPeptMPDB labels!)...", flush=True)

    df_pampa = pd.read_csv(PAMPA_CSV)
    p5 = pd.read_csv(PAMPA_V5_CSV)
    p3 = pd.read_csv(PAMPA_V3_CSV)
    p2 = pd.read_csv(PAMPA_V2_CSV)
    assert len(df_pampa) == 3444 and (df_pampa["InchiKey"].values == p5["InchiKey"].values).all()
    y_pampa = df_pampa["y"].values.astype(np.float64)

    # (a) IMM1-GB PMF (Cal): 2-param winsorized OLS (clip +/- 3.5) on -v5_qm_np_bar_kT4
    raw_pmf_pampa = -p5["v5_qm_np_bar_kT4"].values.astype(np.float64)
    pmf_mu = float(np.mean(raw_pmf_pampa))
    pmf_sd = float(np.std(raw_pmf_pampa)) + 1e-6
    z_pmf_pampa = np.clip((raw_pmf_pampa - pmf_mu) / pmf_sd, -3.5, 3.5)
    pmf_slope, pmf_intercept = [float(v) for v in np.polyfit(z_pmf_pampa, y_pampa, 1)]
    imm1_cal_pampa = pmf_slope * z_pmf_pampa + pmf_intercept

    # Trio PAMPA stats for IMM1-GB + HCT + HBD (ZF)
    trio_raw_pampa = np.column_stack([
        -p5["v5_qm_np_bar_kT4"].values,
        p3["hct_asym1_all_dG_kT40"].values,
        -p3["hbd_q2B_max_min"].values,
    ])
    trio_mu = trio_raw_pampa.mean(axis=0)
    trio_sd = trio_raw_pampa.std(axis=0) + 1e-12

    # (b) Pure3D_SVR: RBF SVR (C=1.2, epsilon=0.15) + RobustScaler on exact 35 strictly-3D features
    df_pampa_3d = pd.concat(
        [
            p5[[c for c in p5.columns if c != "InchiKey"]],
            p3[[c for c in p3.columns if c not in p5.columns and c != "InchiKey"]],
            p2[[c for c in p2.columns if c not in p5.columns and c not in p3.columns and c != "InchiKey"]],
        ],
        axis=1,
    )
    X_svr_pampa = df_pampa_3d[list(SVR_3D_COLS)].values.astype(np.float64)
    svr_scaler = RobustScaler()
    Z_svr_pampa = np.clip(svr_scaler.fit_transform(X_svr_pampa), -6.0, 6.0)
    svr_model = SVR(C=1.2, epsilon=0.15, gamma="scale")
    svr_model.fit(Z_svr_pampa, y_pampa)
    print(f"  Trained Pure3D_SVR on {X_svr_pampa.shape} strictly-3D PAMPA features.", flush=True)

    # (c) Pure3D_GeoGNN_v2_SWA & PhysRes_3D_GeoGNN_v2_SWA in 2 parallel workers (4 threads each = 8 threads)
    cfgs = [
        {
            "mode_name": "Pure3D_GeoGNN_v2_SWA",
            "y_anchor": None,
            "seeds": (0, 1),
            "epochs": 24,
            "swa_last": 6,
            "bs": 48,
            "lr": 9e-4,
            "wd": 1.2e-3,
            "bal_alpha": 0.15,
            "rank_w": 0.12,
            "res_scale": 1.0,
            "num_threads": 4,
        },
        {
            "mode_name": "PhysRes_3D_GeoGNN_v2_SWA",
            "y_anchor": imm1_cal_pampa,
            "seeds": (0, 1),
            "epochs": 24,
            "swa_last": 6,
            "bs": 48,
            "lr": 8e-4,
            "wd": 2e-3,
            "bal_alpha": 0.15,
            "rank_w": 0.08,
            "res_scale": 0.40,
            "num_threads": 4,
        },
    ]
    gnn_bundles: Dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for name, bundle_path in ex.map(_train_geognn_worker, cfgs):
            gnn_bundles[name] = torch.load(bundle_path, weights_only=False)

    pack = {
        "pmf_mu": pmf_mu,
        "pmf_sd": pmf_sd,
        "pmf_slope": pmf_slope,
        "pmf_intercept": pmf_intercept,
        "trio_mu": trio_mu,
        "trio_sd": trio_sd,
        "svr_scaler": svr_scaler,
        "svr_model": svr_model,
        "bundle_pure": gnn_bundles["Pure3D_GeoGNN_v2_SWA"],
        "bundle_physres": gnn_bundles["PhysRes_3D_GeoGNN_v2_SWA"],
    }
    torch.save(pack, str(MODELS_PT))
    print(f"  Saved PAMPA-only model pack to {MODELS_PT} ({time.perf_counter()-t0:.1f}s total)", flush=True)
    return pack


def predict_geognn_bundle(bundle: Dict[str, Any], graphs: List[Dict[str, np.ndarray]], bs: int = 32) -> np.ndarray:
    torch.set_num_threads(MAX_WORKERS)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    n_mean = bundle["n_mean"].numpy()
    n_std = bundle["n_std"].numpy()
    cf_mean = bundle["cf_mean"].numpy()
    cf_std = bundle["cf_std"].numpy()

    B = len(graphs)
    K = 4
    D = 27
    Dc = 7
    models = []
    for sd in bundle["state_dicts"]:
        m = FastFactorized3DGNN(d_node=D, d_conf=Dc, hidden=64, n_rbf=6, n_layers=3, dropout=0.22).to(device)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)

    # Sort by atom count for minimal padding during inference, then unsort
    sizes = np.array([g["X_node"].shape[1] for g in graphs], dtype=int)
    order = np.argsort(sizes)
    preds_all = np.zeros((len(models), B), dtype=np.float64)

    with torch.no_grad():
        for b0 in range(0, B, bs):
            idx_batch = order[b0 : b0 + bs]
            sub = [graphs[int(i)] for i in idx_batch]
            b_sz = len(sub)
            nb = max(g["X_node"].shape[1] for g in sub)
            xn = np.zeros((b_sz, K, nb, D), dtype=np.float32)
            cr = np.zeros((b_sz, K, nb, 3), dtype=np.float32)
            am = np.zeros((b_sz, nb), dtype=bool)
            bm = np.zeros((b_sz, nb, nb), dtype=np.uint8)
            t4 = np.zeros((b_sz, nb, nb), dtype=np.uint8)
            cf = np.zeros((b_sz, K, Dc), dtype=np.float32)
            cm = np.zeros((b_sz, K), dtype=bool)
            for i, g in enumerate(sub):
                na = g["X_node"].shape[1]
                xn[i, :, :na, :] = np.clip((g["X_node"] - n_mean[0]) / n_std[0], -6.0, 6.0)
                cr[i, :, :na, :] = g["coords"]
                am[i, :na] = True
                bm[i, :na, :na] = g["bond_mat"]
                t4[i, :na, :na] = g["top_ge4"]
                cf[i] = np.clip((g["conf_feats"] - cf_mean[0]) / cf_std[0], -6.0, 6.0)
                cm[i] = g["conf_mask"]

            t_xn = torch.from_numpy(xn).to(device)
            t_cr = torch.from_numpy(cr).to(device)
            t_am = torch.from_numpy(am).to(device)
            t_bm = torch.from_numpy(bm).to(device)
            t_t4 = torch.from_numpy(t4).to(device)
            t_cf = torch.from_numpy(cf).to(device)
            t_cm = torch.from_numpy(cm).to(device)
            for mi, m in enumerate(models):
                out_b = m(t_xn, t_cr, t_am, t_bm, t_t4, t_cf, t_cm, coord_noise=0.0).cpu().numpy()
                preds_all[mi, idx_batch] = out_b

    return bundle["res_scale"] * preds_all.mean(axis=0)


# ---------------------------------------------------------------------------
# 4. Stage 3: Conformer Ensembles (ETKDGv3 + MMFF94s)
# ---------------------------------------------------------------------------
def _embed_and_minimize_one(args: Tuple[int, str]) -> Tuple[int, Dict[str, Any]]:
    idx, smi = args
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    N = mol.GetNumAtoms()

    # Target 8 diverse conformers (2 batches of 4, RMSD prune 0.5 A, graceful fallback)
    work = Chem.Mol(mol)
    work.RemoveAllConformers()
    t0 = time.perf_counter()
    for b in range(2):
        if work.GetNumConformers() >= 8 or (time.perf_counter() - t0) > 14.0:
            break
        needed = 8 - work.GetNumConformers()
        cur = min(4, needed)
        staged = Chem.Mol(work)
        params = AllChem.ETKDGv3()
        params.useMacrocycleTorsions = True
        params.useRandomCoords = True
        params.pruneRmsThresh = 0.5
        params.randomSeed = 42 + b * 9973
        params.numThreads = 1
        params.clearConfs = (work.GetNumConformers() == 0)
        params.timeout = 6
        cids = list(AllChem.EmbedMultipleConfs(staged, numConfs=cur, params=params))
        if staged.GetNumConformers() > work.GetNumConformers() and all(c >= 0 for c in cids):
            work = staged
        elif work.GetNumConformers() > 0:
            break
        else:
            staged = Chem.Mol(mol)
            staged.RemoveAllConformers()
            fb = AllChem.ETKDGv3()
            fb.useMacrocycleTorsions = False
            fb.useRandomCoords = True
            fb.pruneRmsThresh = -1.0
            fb.randomSeed = 1042 + b
            fb.numThreads = 1
            fb.clearConfs = True
            fb.timeout = 10
            AllChem.EmbedMultipleConfs(staged, numConfs=4, params=fb)
            if staged.GetNumConformers() > 0:
                work = staged
            break

    if work.GetNumConformers() == 0:
        AllChem.Compute2DCoords(work)

    # MMFF94s minimization (graceful fallback to UFF)
    mmff_ok = True
    mp = CFF.MMFFGetMoleculeProperties(work, mmffVariant="MMFF94s")
    if mp is not None:
        try:
            res = AllChem.MMFFOptimizeMoleculeConfs(work, numThreads=1, maxIters=150, mmffVariant="MMFF94s")
            energies = np.array([float(r[1]) if (r[0] >= 0 and math.isfinite(r[1])) else 1e9 for r in res], dtype=np.float64)
            if not np.any(energies < 1e8):
                mmff_ok = False
        except Exception:
            mmff_ok = False
    else:
        mmff_ok = False

    if not mmff_ok:
        try:
            res_u = AllChem.UFFOptimizeMoleculeConfs(work, numThreads=1, maxIters=150)
            energies = np.array([float(r[1]) if (r[0] >= 0 and math.isfinite(r[1])) else 1e9 for r in res_u], dtype=np.float64)
        except Exception:
            energies = np.zeros(work.GetNumConformers(), dtype=np.float64)

    order = np.argsort(energies)[:8]
    coords_top = np.array(
        [np.array(work.GetConformer(int(cid)).GetPositions(), dtype=np.float32) for cid in order],
        dtype=np.float32,
    )
    e_gas_top = energies[order].astype(np.float64)
    if np.all(e_gas_top > 1e8):
        e_gas_top = np.zeros_like(e_gas_top)

    if mp is not None:
        q_mmff = np.array([float(mp.GetMMFFPartialCharge(i)) for i in range(N)], dtype=np.float64)
        charge_mode = "mmff"
    else:
        charge_mode = "gasteiger"
        m_g = Chem.Mol(work)
        AllChem.ComputeGasteigerCharges(m_g)
        q_mmff = np.array(
            [
                float(a.GetProp("_GasteigerCharge"))
                if (a.HasProp("_GasteigerCharge") and math.isfinite(float(a.GetProp("_GasteigerCharge"))))
                else float(a.GetFormalCharge())
                for a in m_g.GetAtoms()
            ],
            dtype=np.float64,
        )

    return idx, {
        "smiles": smi,
        "N": N,
        "coords": coords_top,
        "E_gas": e_gas_top,
        "q_mmff": q_mmff,
        "mmff_ok": mmff_ok,
        "charge_mode": charge_mode,
        "Z": np.array([a.GetAtomicNum() for a in work.GetAtoms()], dtype=np.int16),
    }


# ---------------------------------------------------------------------------
# 5. Stage 4: Parallel AIMNet2 TorchScript Scoring (4 workers x 2 threads = 8)
# ---------------------------------------------------------------------------
_AIM_WORKER: Optional[AIMNet2TorchWrapper] = None


def _init_aim_worker() -> None:
    global _AIM_WORKER
    torch.set_num_threads(2)
    _AIM_WORKER = AIMNet2TorchWrapper(model_path=AIMNET2_JPT, device="cpu", auto_download=False)


def _score_aim_chunk(chunk: List[Tuple[int, Dict[str, Any]]]) -> List[Tuple[int, Dict[str, Any]]]:
    assert _AIM_WORKER is not None
    out = []
    for idx, ens in chunk:
        zs = [int(z) for z in ens["Z"]]
        used_qm = False
        if all(z in AIMNET2_SUPPORTED_Z for z in zs):
            try:
                e_qm, q_qm, _ = _AIM_WORKER.evaluate_batch(ens["coords"], zs, charges=0.0, chunk_size=16)
                if np.all(np.isfinite(e_qm)) and np.all(np.isfinite(q_qm)):
                    out.append((idx, {"E_qm": e_qm.astype(np.float64), "q_qm": q_qm.astype(np.float64), "qm_ok": True}))
                    used_qm = True
            except Exception:
                used_qm = False
        if not used_qm:
            K_i = len(ens["coords"])
            out.append((
                idx,
                {
                    "E_qm": ens["E_gas"].astype(np.float64).copy(),
                    "q_qm": np.repeat(ens["q_mmff"][None, :].astype(np.float64), K_i, axis=0),
                    "qm_ok": False,
                },
            ))
    return out


# ---------------------------------------------------------------------------
# 6. Stage 5: Unified Physics (incl. IMM1-GB+HCT 1.00/1.00!) + 3D-GeoGNN Graphs
# ---------------------------------------------------------------------------
def _featurize_one(args: Tuple[int, Dict[str, Any], Dict[str, Any]]) -> Tuple[int, Dict[str, Any]]:
    idx, ens, qm_res = args
    smi = ens["smiles"]
    X_all = ens["coords"].astype(np.float64)
    E_gas = ens["E_gas"].astype(np.float64)
    q_mmff = ens["q_mmff"].astype(np.float64)
    E_qm = qm_res["E_qm"].astype(np.float64)
    Q_qm = qm_res["q_qm"].astype(np.float64)

    mol_2d = Chem.MolFromSmiles(smi)
    mol = Chem.AddHs(mol_2d)
    N = mol.GetNumAtoms()
    K = len(X_all)

    Z = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int16)
    is_arom = np.array([a.GetIsAromatic() for a in mol.GetAtoms()], dtype=bool)
    bonded_to = np.zeros(N, dtype=np.int32)
    donor_of_H = np.full(N, -1, dtype=np.int32)
    heavy_deg = np.zeros(N, dtype=np.float32)
    donors = []
    for a in mol.GetAtoms():
        i = a.GetIdx()
        nbs = a.GetNeighbors()
        heavy_deg[i] = float(sum(1 for nb in nbs if nb.GetAtomicNum() > 1))
        if a.GetAtomicNum() == 1 and nbs:
            nb = nbs[0]
            bonded_to[i] = nb.GetAtomicNum()
            if nb.GetAtomicNum() in (7, 8):
                donor_of_H[i] = nb.GetIdx()
                donors.append((i, nb.GetIdx()))

    is_polar_H = (Z == 1) & np.isin(bonded_to, [7, 8])
    is_HBD_heavy = np.zeros(N, dtype=bool)
    for i in range(N):
        if is_polar_H[i]:
            is_HBD_heavy[donor_of_H[i]] = True
    is_ON = np.isin(Z, [7, 8])
    is_polar = is_ON | is_polar_H
    is_apolar = ~is_polar
    is_hal = np.isin(Z, [9, 17, 35, 53])
    acceptors = [i for i in range(N) if is_ON[i]]

    # Radii sets
    r_bondi = np.array([BONDI.get(int(z), 1.70) for z in Z], dtype=np.float64)
    r_mbondi = r_bondi.copy()
    for i in range(N):
        if Z[i] == 1:
            b = bonded_to[i]
            r_mbondi[i] = 1.30 if b in (6, 7) else (0.80 if b in (8, 16) else 1.20)
    s_vec = np.array([SCL.get(int(z), 0.80) for z in Z], dtype=np.float64)
    r_p85 = r_mbondi.copy()
    r_p85[is_polar] *= 0.85
    r_asym = r_mbondi.copy()
    r_asym[is_polar_H] *= 0.72
    r_asym[is_ON] *= 0.88

    sig_core_np = np.where(is_polar_H, 0.030, np.where(is_ON, 0.015, np.where((Z == 6) & is_arom, -0.010, -0.012)))
    sig_head_np = np.where(is_polar_H, 0.005, np.where(is_ON, 0.003, -0.006))
    d_inv_core = (1.0 / 2.0) - (1.0 / 78.5)
    d_inv_head15 = (1.0 / 15.0) - (1.0 / 78.5)

    # --- Exact rdFreeSASA min 3D-PSA (matching benchmark_cross_assay_zeroshot.py) ---
    sym_list = [a.GetSymbol() for a in mol.GetAtoms()]
    polar_sasa_mask = np.zeros(N, dtype=bool)
    for a in mol.GetAtoms():
        i = a.GetIdx()
        if sym_list[i] in ("N", "O") or abs(q_mmff[i]) > 0.6:
            polar_sasa_mask[i] = True
        elif sym_list[i] == "H" and a.GetNeighbors() and sym_list[a.GetNeighbors()[0].GetIdx()] in ("N", "O"):
            polar_sasa_mask[i] = True
    radii_fs = rdFreeSASA.classifyAtoms(mol)
    m_fs = Chem.Mol(mol)
    m_fs.RemoveAllConformers()
    cid_fs = m_fs.AddConformer(Chem.Conformer(N), assignId=True)
    conf_fs = m_fs.GetConformer(cid_fs)
    psa_3d_list = []
    for k in range(K):
        conf_fs.SetPositions(X_all[k])
        rdFreeSASA.CalcSASA(m_fs, radii_fs, confIdx=cid_fs)
        areas_fs = np.array([float(at.GetProp("SASA")) for at in m_fs.GetAtoms()], dtype=np.float64)
        psa_3d_list.append(float(areas_fs[polar_sasa_mask].sum()))
    neg_psa_3d_min = -min(psa_3d_list)

    # --- Single-pass Born radii (p85, asym1, mbondi 1.00/1.00, OBC2 bondi) & SASA ---
    B85_all = np.zeros((K, N), dtype=np.float64)
    D_all = np.zeros((K, N, N), dtype=np.float64)
    W_atom_p85_qm = np.zeros((K, N), dtype=np.float64)
    W_p85_qm = np.zeros(K, dtype=np.float64)
    W_p85_mm = np.zeros(K, dtype=np.float64)
    W_asym_mm = np.zeros(K, dtype=np.float64)
    W_asym_qm = np.zeros(K, dtype=np.float64)
    W_hct_mm = np.zeros(K, dtype=np.float64)
    W_hct100_qm = np.zeros(K, dtype=np.float64)
    W_obc2_mm = np.zeros(K, dtype=np.float64)
    sasa_64_all = np.zeros((K, N), dtype=np.float64)

    # Gz_q slots: [0]=v5_qm_np (0.85/0.85), [1]=v5_qm_hbd25, [2]=v5_qm_hbd50, [3]=IMM1-GB+HCT(1.00/1.00)
    Gz_q = np.zeros((4, K, len(Z_GRID)), dtype=np.float64)
    Gz_m = np.zeros((2, K, len(Z_GRID)), dtype=np.float64)
    Ew_qm_p85 = np.zeros(K, dtype=np.float64)
    Ew_qm_hct100 = np.zeros(K, dtype=np.float64)
    Ew_mm_asym = np.zeros(K, dtype=np.float64)

    hbd_max = np.zeros(K, dtype=np.float64)
    hbd_l2 = np.zeros(K, dtype=np.float64)
    hbd_sum = np.zeros(K, dtype=np.float64)
    hba_max = np.zeros(K, dtype=np.float64)

    for k in range(K):
        coords_k = X_all[k]
        qc = Q_qm[k]
        diff_k = coords_k[:, None, :] - coords_k[None, :, :]
        D_k = np.sqrt(np.sum(diff_k * diff_k, axis=-1))

        B85 = _born_radii_from_D(D_k, r_p85, s_vec, "HCT")
        Bas = _born_radii_from_D(D_k, r_asym, s_vec, "HCT")
        Bm = _born_radii_from_D(D_k, r_mbondi, s_vec, "HCT")
        Bobc = _born_radii_from_D(D_k, r_bondi, s_vec, "OBC2")
        sasa_c = _shrake_rupley_64(coords_k, D_k, r_bondi, probe=1.4)

        wa_85_q = _gb_atom_W(B85, D_k, qc)
        wa_85_m = _gb_atom_W(B85, D_k, q_mmff)
        wa_as_m = _gb_atom_W(Bas, D_k, q_mmff)
        wa_as_q = _gb_atom_W(Bas, D_k, qc)
        wa_mb_m = _gb_atom_W(Bm, D_k, q_mmff)
        wa_mb_q = _gb_atom_W(Bm, D_k, qc)
        wa_obc_m = _gb_atom_W(Bobc, D_k, q_mmff)

        B85_all[k] = B85
        D_all[k] = D_k
        W_atom_p85_qm[k] = wa_85_q
        W_p85_qm[k] = float(wa_85_q.sum())
        W_p85_mm[k] = float(wa_85_m.sum())
        W_asym_mm[k] = float(wa_as_m.sum())
        W_asym_qm[k] = float(wa_as_q.sum())
        W_hct_mm[k] = float(wa_mb_m.sum())
        W_hct100_qm[k] = float(wa_mb_q.sum())
        W_obc2_mm[k] = float(wa_obc_m.sum())
        sasa_64_all[k] = sasa_c

        Ew_qm_p85[k] = E_qm[k] + FW * W_p85_qm[k]
        Ew_qm_hct100[k] = E_qm[k] + FW * W_hct100_qm[k]
        Ew_mm_asym[k] = E_gas[k] + FW * W_asym_mm[k]

        hbd_pen_q = np.where(is_polar_H, (qc * qc) / B85, 0.0)
        ec0_q = -d_inv_core * wa_85_q + sasa_c * sig_core_np
        eh0_q = -d_inv_head15 * wa_85_q + sasa_c * sig_head_np
        ec0_100 = -d_inv_core * wa_mb_q + sasa_c * sig_core_np
        eh0_100 = -d_inv_head15 * wa_mb_q + sasa_c * sig_head_np

        Gz_q[:, k, :] = _conf_Gz_multi(
            coords_k,
            np.column_stack([ec0_q, ec0_q + 25.0 * hbd_pen_q, ec0_q + 50.0 * hbd_pen_q, ec0_100]),
            np.column_stack([eh0_q, eh0_q + 4.0 * hbd_pen_q, eh0_q + 8.0 * hbd_pen_q, eh0_100]),
            z_core=10.0,
        )

        hbd_pen_m = np.where(is_polar_H, (q_mmff * q_mmff) / Bas, 0.0)
        ec0_m = -d_inv_core * wa_as_m + sasa_c * sig_core_np
        eh0_m = -d_inv_head15 * wa_as_m + sasa_c * sig_head_np
        Gz_m[:, k, :] = _conf_Gz_multi(
            coords_k,
            np.column_stack([ec0_m, ec0_m + 25.0 * hbd_pen_m]),
            np.column_stack([eh0_m, eh0_m + 4.0 * hbd_pen_m]),
            z_core=10.0,
        )

        if is_polar_H.any():
            q2B = (qc[is_polar_H] ** 2) / B85[is_polar_H]
            hbd_max[k] = float(q2B.max())
            hbd_sum[k] = float(q2B.sum())
            hbd_l2[k] = float(np.sqrt(np.sum(q2B * q2B)))
        if is_ON.any():
            q2Bo = (qc[is_ON] ** 2) / B85[is_ON]
            hba_max[k] = float(q2Bo.max())

    # OBC2 (300K) isotropic transfer free energy (higher = more permeable)
    obc2_300k = -(_lse_fe(E_gas + FM * W_obc2_mm, KT_298) - _lse_fe(E_gas + FW * W_obc2_mm, KT_298))

    # NEW Hydration-Unified Zero-Fit Physics: IMM1-GB + HCT(1.00/1.00) 3-zone PMF (unscaled mbondi)
    hct100_bar, hct100_core, hct100_trap, hct100_cham = _pmf_stats(Ew_qm_hct100, Gz_q[3], 4.0)
    hct100_iso_kT40 = -(_lse_fe(E_qm + FM * W_hct100_qm, 4.0) - _lse_fe(E_qm + FW * W_hct100_qm, 4.0))

    # Exact SVR 35 features (matching phys3d_pmf_v5 + phys3d_v3 + physics_v2)
    svr_feats: Dict[str, float] = {}
    for m_idx, tag in [(0, "v5_qm_np"), (1, "v5_qm_hbd25"), (2, "v5_qm_hbd50")]:
        bar, core, trap, cham = _pmf_stats(Ew_qm_p85, Gz_q[m_idx], 4.0)
        svr_feats[f"{tag}_bar_kT4"] = bar
        svr_feats[f"{tag}_core_kT4"] = core
        svr_feats[f"{tag}_trap_kT4"] = trap
        svr_feats[f"{tag}_cham_kT4"] = cham

    for m_idx, tag in [(0, "v5_mm36_asym"), (1, "v5_mm36_asym_hbd25")]:
        bar, core, _, cham = _pmf_stats(Ew_mm_asym, Gz_m[m_idx], 4.0)
        svr_feats[f"{tag}_bar_kT4"] = bar
        svr_feats[f"{tag}_core_kT4"] = core
        svr_feats[f"{tag}_cham_kT4"] = cham

    svr_feats["hct_asym1_all_dG_kT40"] = -(_lse_fe(E_gas + FM * W_asym_mm, 4.0) - _lse_fe(E_gas + FW * W_asym_mm, 4.0))
    svr_feats["hct_p85_all_dG_kT40"] = -(_lse_fe(E_gas + FM * W_p85_mm, 4.0) - _lse_fe(E_gas + FW * W_p85_mm, 4.0))
    svr_feats["hct_asym1_qm_dG_kT40"] = -(_lse_fe(E_qm + FM * W_asym_qm, 4.0) - _lse_fe(E_qm + FW * W_asym_qm, 4.0))
    svr_feats["hct_p85_qm_dG_kT40"] = -(_lse_fe(E_qm + FM * W_p85_qm, 4.0) - _lse_fe(E_qm + FW * W_p85_qm, 4.0))

    Em_q = E_gas + FM * W_p85_mm
    wm4 = np.exp(-(Em_q - Em_q.min()) / 4.0)
    wm4 /= wm4.sum()
    svr_feats["hbd_q2B_max_min"] = float(hbd_max.min())
    svr_feats["hbd_q2B_l2_min"] = float(hbd_l2.min())
    svr_feats["hbd_q2B_sum_mem"] = float(wm4 @ hbd_sum)
    svr_feats["hba_q2B_max_mem"] = float(wm4 @ hba_max)

    # Surface / geometry features matching extract_physics_v2.py (top 6 diverse confs by Em_hct/Ew_hct, kT=2.5)
    Em_hct = E_gas + FM * W_hct_mm
    Ew_hct = E_gas + FW * W_hct_mm
    sel_v2: List[int] = []
    for order in (np.argsort(Em_hct), np.argsort(Ew_hct)):
        cnt = 0
        for ci in order:
            ci = int(ci)
            if ci not in sel_v2:
                sel_v2.append(ci)
                cnt += 1
                if cnt >= 3:
                    break
    sel_v2_arr = np.array(sel_v2[:6], dtype=int)
    wm25_v2 = np.exp(-(Em_hct[sel_v2_arr] - Em_hct[sel_v2_arr].min()) / 2.5)
    wm25_v2 /= wm25_v2.sum()

    dmat_top = Chem.GetDistanceMatrix(mol)
    sasa_hbdH_l, sasa_pol_l, sasa_apol_l = [], [], []
    amin_l, rg_all_l, rg_ratio_l, imhb_l, dip_l = [], [], [], [], []
    for ci in sel_v2_arr:
        coords_c = X_all[ci]
        sa_c = sasa_64_all[ci]
        sasa_hbdH_l.append(float(sa_c[is_polar_H].sum()))
        sasa_pol_l.append(float(sa_c[is_polar].sum()))
        sasa_apol_l.append(float(sa_c[is_apolar].sum()))
        amin_l.append(_min_cross_section_area(coords_c, r_bondi))
        cen = coords_c.mean(axis=0)
        rg_all = float(np.sqrt(np.mean(np.sum((coords_c - cen) ** 2, axis=1))))
        rg_pol = float(np.sqrt(np.mean(np.sum((coords_c[is_polar] - cen) ** 2, axis=1)))) if is_polar.any() else 0.0
        rg_all_l.append(rg_all)
        rg_ratio_l.append(rg_pol / (rg_all + 1e-6))
        dip_l.append(float(np.linalg.norm((coords_c - cen).T @ Q_qm[ci]) * 4.8032))
        n_imhb = 0
        for h_i, d_i in donors:
            found = False
            for a_i in acceptors:
                if dmat_top[d_i, a_i] < 4:
                    continue
                v_ha = coords_c[a_i] - coords_c[h_i]
                r_ha = float(np.linalg.norm(v_ha))
                if not found and r_ha <= 2.5:
                    v_hd = coords_c[d_i] - coords_c[h_i]
                    cosang = float(np.dot(v_ha, v_hd) / (r_ha * np.linalg.norm(v_hd) + 1e-9))
                    if cosang <= -0.766:
                        n_imhb += 1
                        found = True
        imhb_l.append(float(n_imhb))

    svr_feats["sasa_hbdH_mem"] = float(wm25_v2 @ np.array(sasa_hbdH_l))
    svr_feats["sasa_pol_sr_mem"] = float(wm25_v2 @ np.array(sasa_pol_l))
    svr_feats["sasa_pol_sr_min"] = float(np.min(sasa_pol_l))
    svr_feats["sasa_apol_sr_mem"] = float(wm25_v2 @ np.array(sasa_apol_l))
    svr_feats["a_min_perp_mem"] = float(wm25_v2 @ np.array(amin_l))
    svr_feats["rg_all_mem"] = float(wm25_v2 @ np.array(rg_all_l))
    svr_feats["rg_polar_ratio_mem"] = float(wm25_v2 @ np.array(rg_ratio_l))
    svr_feats["imhb_tight_mem"] = float(wm25_v2 @ np.array(imhb_l))
    svr_feats["dipole_qm_min"] = float(np.min(dip_l))

    # --- Build EXACT 27-feature 3D-GeoGNN graph matching 3d_graphs_3444.pt (K=4 slice [0,1,4,5]) ---
    atom_static = np.zeros((N, 17), dtype=np.float32)
    for i in range(N):
        atom_static[i, Z_MAP.get(int(Z[i]), 10)] = 1.0
    atom_static[:, 11] = is_polar_H.astype(np.float32)
    atom_static[:, 12] = is_HBD_heavy.astype(np.float32)
    atom_static[:, 13] = is_ON.astype(np.float32)
    atom_static[:, 14] = is_arom.astype(np.float32)
    atom_static[:, 15] = is_hal.astype(np.float32)
    atom_static[:, 16] = heavy_deg / 4.0

    top_ge4 = (dmat_top >= 4.0).astype(np.uint8)
    bond_mat = np.zeros((N, N), dtype=np.uint8)
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if b.GetIsAromatic():
            bt = 4
        else:
            bt = max(1, min(int(round(b.GetBondTypeAsDouble())), 3))
        bond_mat[u, v] = bt
        bond_mat[v, u] = bt

    Em_all = E_qm + FM * W_p85_qm
    Ew_all = E_qm + FW * W_p85_qm

    sel_list: List[int] = []
    for order in (np.argsort(Em_all), np.argsort(Ew_all)):
        cnt = 0
        for ci in order:
            ci = int(ci)
            if ci not in sel_list:
                sel_list.append(ci)
                cnt += 1
                if cnt >= 4:
                    break
    if len(sel_list) < min(8, K):
        for ci in np.argsort(Em_all):
            ci = int(ci)
            if ci not in sel_list:
                sel_list.append(ci)
                if len(sel_list) >= min(8, K):
                    break
    sel_arr = np.array(sel_list, dtype=int)
    Em_sel = Em_all[sel_arr]
    Ew_sel = Ew_all[sel_arr]
    Em_rel = Em_sel - Em_sel.min()
    Ew_rel = Ew_sel - Ew_sel.min()

    def _sb(e_rel: np.ndarray, kt: float) -> np.ndarray:
        w = np.exp(-np.clip(e_rel, 0.0, 100.0) / kt)
        return w / (w.sum() + 1e-12)

    wm25_g = _sb(Em_rel, 2.5)
    wm40_g = _sb(Em_rel, 4.0)
    ww25_g = _sb(Ew_rel, 2.5)
    ww40_g = _sb(Ew_rel, 4.0)
    dG_conf = (FW - FM) * W_p85_qm[sel_arr]

    slots_4 = [0, 1, 4, 5] if len(sel_arr) >= 6 else list(range(len(sel_arr)))
    imhb_pair_mask = ((is_polar_H[:, None] & is_ON[None, :]) | (is_ON[:, None] & is_polar_H[None, :])) & (top_ge4 > 0)
    eye_N = np.eye(N, dtype=bool)

    K_MODEL = 4
    X_node = np.zeros((K_MODEL, N, 27), dtype=np.float32)
    coords_out = np.zeros((K_MODEL, N, 3), dtype=np.float32)
    conf_feats = np.zeros((K_MODEL, 7), dtype=np.float32)
    conf_mask = np.zeros((K_MODEL,), dtype=bool)

    for out_slot, s_idx in enumerate(slots_4[:K_MODEL]):
        ci = int(sel_arr[s_idx])
        conf_mask[out_slot] = True
        X_c = X_all[ci]
        X_centered = X_c - X_c.mean(axis=0, keepdims=True)
        coords_out[out_slot] = X_centered.astype(np.float32)

        q_c = Q_qm[ci]
        B_c = B85_all[ci]
        D_c = D_all[ci]
        W_atom_c = W_atom_p85_qm[ci]
        sasa_c = sasa_64_all[ci]

        inv_r = np.where(~eye_N, 1.0 / np.maximum(D_c, 0.8), 0.0)
        local_esp = (KE * inv_r) @ q_c
        r_to_cen = np.sqrt(np.sum(X_centered * X_centered, axis=1))

        apolar_cn_mat = 1.0 / (1.0 + (D_c / 4.5) ** 6)
        apolar_cn_mat[:, ~is_apolar] = 0.0
        np.fill_diagonal(apolar_cn_mat, 0.0)
        apolar_cn = apolar_cn_mat.sum(axis=1)

        imhb_cn_mat = np.where(imhb_pair_mask, 1.0 / (1.0 + (D_c / 2.6) ** 6), 0.0)
        imhb_cn = imhb_cn_mat.sum(axis=1)

        acf = np.stack([
            q_c,
            np.log(np.maximum(B_c, 0.2)),
            1.0 / np.maximum(B_c, 0.2),
            (q_c * q_c) / np.maximum(B_c, 0.2),
            W_atom_c / 20.0,
            sasa_c / 20.0,
            local_esp / 100.0,
            r_to_cen / 10.0,
            apolar_cn / 10.0,
            imhb_cn,
        ], axis=1).astype(np.float32)

        X_node[out_slot, :, :17] = atom_static
        X_node[out_slot, :, 17:] = np.nan_to_num(acf, nan=0.0, posinf=0.0, neginf=0.0)
        conf_feats[out_slot] = np.array([
            min(float(Em_rel[s_idx]), 30.0) / 10.0,
            min(float(Ew_rel[s_idx]), 30.0) / 10.0,
            float(wm25_g[s_idx]),
            float(wm40_g[s_idx]),
            float(ww25_g[s_idx]),
            float(ww40_g[s_idx]),
            float(dG_conf[s_idx]) / 20.0,
        ], dtype=np.float32)

    return idx, {
        "imm1_pmf_bar_085": float(svr_feats["v5_qm_np_bar_kT4"]),
        "imm1_pmf_bar_hct100": float(hct100_bar),
        "imm1_pmf_core_hct100": float(hct100_core),
        "imm1_pmf_trap_hct100": float(hct100_trap),
        "imm1_pmf_cham_hct100": float(hct100_cham),
        "hct100_iso_kT40": float(hct100_iso_kT40),
        "hct_asym1_kT40": float(svr_feats["hct_asym1_all_dG_kT40"]),
        "hbd_q2B_max_min": float(svr_feats["hbd_q2B_max_min"]),
        "obc2_300k": float(obc2_300k),
        "neg_psa_3d_min": float(neg_psa_3d_min),
        "svr_feats": svr_feats,
        "graph": {
            "X_node": X_node,
            "coords": coords_out,
            "bond_mat": bond_mat,
            "top_ge4": top_ge4,
            "conf_feats": conf_feats,
            "conf_mask": conf_mask,
        },
    }


# ---------------------------------------------------------------------------
# 7. Comprehensive Evaluation Harness (1,000-Bootstrap CIs, Multi-Threshold AUC)
# ---------------------------------------------------------------------------
def _safe_auc(y_bin: np.ndarray, score: np.ndarray) -> Optional[float]:
    if len(y_bin) < 5 or y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
        return None
    val = float(roc_auc_score(y_bin, score))
    return val if math.isfinite(val) else None


def eval_cohort(
    y: np.ndarray,
    preds_dict: Dict[str, Tuple[np.ndarray, bool]],
    n_boot: int = 1000,
    seed: int = 0,
    compute_rank_combo: bool = True,
    is_epsa: bool = False,
) -> Dict[str, Any]:
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    if n < 5:
        return {"n": int(n), "models": {}}

    # Recompute 3D_Combo_Rank strictly within cohort (avoids global cohort-size rank artifacts)
    local_preds = dict(preds_dict)
    if compute_rank_combo and all(
        k in local_preds
        for k in ("IMM1-GB PMF (0.85/0.85)", "HCT_asym1_kT40", "PhysRes_3D_GeoGNN_v2_SWA", "Pure3D_SVR")
    ):
        rk = 0.25 * (
            rankdata(local_preds["IMM1-GB PMF (0.85/0.85)"][0]) / n
            + rankdata(local_preds["HCT_asym1_kT40"][0]) / n
            + rankdata(local_preds["PhysRes_3D_GeoGNN_v2_SWA"][0]) / n
            + rankdata(local_preds["Pure3D_SVR"][0]) / n
        )
        local_preds["3D_Combo_Rank"] = (rk, False)

    rng = np.random.default_rng(seed)
    boot_idx = [rng.integers(0, n, n) for _ in range(n_boot)]

    out: Dict[str, Any] = {
        "n": int(n),
        "y_mean": float(np.mean(y)),
        "y_median": float(np.median(y)),
        "y_sd": float(np.std(y)),
        "n_ge_neg60": int((y >= -6.0).sum()) if not is_epsa else None,
        "n_ge_neg55": int((y >= -5.5).sum()) if not is_epsa else None,
        "models": {},
    }

    for m_name, (s, is_cal) in local_preds.items():
        s = np.asarray(s, dtype=np.float64)
        ok = np.isfinite(s) & np.isfinite(y)
        so, yo = s[ok], y[ok]
        if len(so) < 5 or np.std(so) < 1e-12 or np.std(yo) < 1e-12:
            out["models"][m_name] = {
                "rho": None, "ci_lo": None, "ci_hi": None, "pearson_r": None,
                "auc_ge_neg60": None, "auc_ge_neg55": None,
                "rmse": None, "mean_bias": None, "is_calibrated": is_cal,
            }
            continue

        rho = float(spearmanr(so, yo).statistic)
        pr = float(pearsonr(so, yo)[0])
        auc60 = None if is_epsa else _safe_auc((yo >= -6.0).astype(int), so)
        auc55 = None if is_epsa else _safe_auc((yo >= -5.5).astype(int), so)

        rhos_b = np.empty(n_boot, dtype=np.float64)
        for bi, idx_b in enumerate(boot_idx):
            sb, yb = s[idx_b], y[idx_b]
            okb = np.isfinite(sb) & np.isfinite(yb)
            if okb.sum() >= 5 and np.std(sb[okb]) > 1e-12 and np.std(yb[okb]) > 1e-12:
                rhos_b[bi] = spearmanr(sb[okb], yb[okb]).statistic
            else:
                rhos_b[bi] = np.nan
        ci_lo, ci_hi = np.nanpercentile(rhos_b, [2.5, 97.5])

        if is_cal and not is_epsa:
            err = so - yo
            rmse = float(np.sqrt(np.mean(err ** 2)))
            bias = float(np.mean(err))
        else:
            rmse = None
            bias = None

        out["models"][m_name] = {
            "rho": rho if math.isfinite(rho) else None,
            "ci_lo": float(ci_lo) if math.isfinite(ci_lo) else None,
            "ci_hi": float(ci_hi) if math.isfinite(ci_hi) else None,
            "pearson_r": pr if math.isfinite(pr) else None,
            "auc_ge_neg60": auc60,
            "auc_ge_neg55": auc55,
            "rmse": rmse if (rmse is not None and math.isfinite(rmse)) else None,
            "mean_bias": bias if (bias is not None and math.isfinite(bias)) else None,
            "is_calibrated": is_cal,
        }
    return out


def eval_censored_classification(y_all: np.ndarray, preds_dict: Dict[str, Tuple[np.ndarray, bool]]) -> Dict[str, Any]:
    """Evaluate detection-limit classification (-10.0 vs uncensored) & binary permeability on ALL rows."""
    ok = np.isfinite(y_all)
    y = y_all[ok]
    y_unc = (y > -9.99).astype(int)
    y_60 = (y >= -6.0).astype(int)
    y_55 = (y >= -5.5).astype(int)
    res: Dict[str, Any] = {
        "n_total": int(len(y)),
        "n_uncensored": int(y_unc.sum()),
        "n_censored_neg10": int((1 - y_unc).sum()),
        "models": {},
    }
    for m_name, (s_full, _) in preds_dict.items():
        s = np.asarray(s_full, dtype=np.float64)[ok]
        fin = np.isfinite(s)
        if fin.sum() < 10:
            res["models"][m_name] = {"auc_uncensored_vs_neg10": None, "auc_all_ge_neg60": None, "auc_all_ge_neg55": None}
            continue
        res["models"][m_name] = {
            "auc_uncensored_vs_neg10": _safe_auc(y_unc[fin], s[fin]),
            "auc_all_ge_neg60": _safe_auc(y_60[fin], s[fin]),
            "auc_all_ge_neg55": _safe_auc(y_55[fin], s[fin]),
        }
    return res


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    t_start = time.perf_counter()
    print("=== STRICT ZERO-LEAKAGE INDEPENDENT CYCPEPTMPDB BENCHMARK ===", flush=True)

    # Stage 1: Leakage audit + cohort selection
    df_cohort, leakage_audit = build_strict_disjoint_cohort()
    n_mol = len(df_cohort)

    # Stage 2: PAMPA-only pre-trained models (zero CycPeptMPDB labels!)
    model_pack = load_or_train_pampa_models()

    # Stage 3: ETKDGv3 + MMFF94s conformer ensembles (max_workers=8)
    if CONF_PKL.exists():
        print(f"[3/6] Loading cached conformer ensembles from {CONF_PKL}...", flush=True)
        with open(CONF_PKL, "rb") as f:
            ensembles = pickle.load(f)
    else:
        t_c0 = time.perf_counter()
        print(f"[3/6] Generating ETKDGv3 + MMFF94s conformer ensembles (target=8, prune=0.5A) for N={n_mol} on {MAX_WORKERS} workers...", flush=True)
        ensembles = [None] * n_mol
        done = 0
        tasks_c = list(enumerate(df_cohort["smiles"].tolist()))
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
            for idx, ens in ex.map(_embed_and_minimize_one, tasks_c, chunksize=4):
                ensembles[idx] = ens
                done += 1
                if done % 250 == 0 or done == n_mol:
                    el = time.perf_counter() - t_c0
                    rate = done / max(el, 1e-6)
                    eta = (n_mol - done) / max(rate, 1e-6)
                    print(f"  Conformers: {done}/{n_mol} ({el:.1f}s, {rate:.2f} mol/s, ETA {eta:.0f}s)", flush=True)
        with open(CONF_PKL, "wb") as f:
            pickle.dump(ensembles, f)

    n_mmff_ok = sum(1 for e in ensembles if e["mmff_ok"])
    conf_counts = [len(e["coords"]) for e in ensembles]
    print(
        f"  Ensembles: MMFF94s={n_mmff_ok}/{n_mol}, K_conf min/med/max={min(conf_counts)}/{int(np.median(conf_counts))}/{max(conf_counts)}",
        flush=True,
    )

    # Stage 4: AIMNet2 TorchScript QM Energies & Charges (4 workers x 2 threads = 8 threads)
    if QM_PKL.exists():
        print(f"[4/6] Loading cached AIMNet2 QM results from {QM_PKL}...", flush=True)
        with open(QM_PKL, "rb") as f:
            qm_results = pickle.load(f)
    else:
        t_q0 = time.perf_counter()
        n_aim_workers = 4
        print(f"[4/6] Scoring all {n_mol} conformer ensembles with AIMNet2 ({n_aim_workers} workers x 2 threads)...", flush=True)
        qm_results = [None] * n_mol
        # Split into 32 chunks for progress reporting
        chunk_sz = max(1, math.ceil(n_mol / 32))
        chunks = [
            [(i, ensembles[i]) for i in range(s0, min(s0 + chunk_sz, n_mol))]
            for s0 in range(0, n_mol, chunk_sz)
        ]
        done = 0
        with ProcessPoolExecutor(max_workers=n_aim_workers, initializer=_init_aim_worker) as ex:
            for chunk_out in ex.map(_score_aim_chunk, chunks):
                for idx, res in chunk_out:
                    qm_results[idx] = res
                    done += 1
                if done % 250 < chunk_sz or done == n_mol:
                    el = time.perf_counter() - t_q0
                    print(f"  AIMNet2: {done}/{n_mol} ({el:.1f}s)", flush=True)
        with open(QM_PKL, "wb") as f:
            pickle.dump(qm_results, f)

    n_qm_ok = sum(1 for r in qm_results if r["qm_ok"])
    print(f"  AIMNet2 verified QM: {n_qm_ok}/{n_mol} (fallback={n_mol - n_qm_ok})", flush=True)

    # Stage 5: Physics (OBC2, IMM1-GB 0.85/0.85, IMM1-GB+HCT 1.00/1.00, HCT_asym1, Triad) + SVR feats + 3D-GeoGNN Graphs
    if FEATS_PKL.exists():
        print(f"[5/6] Loading cached physics & graphs from {FEATS_PKL}...", flush=True)
        with open(FEATS_PKL, "rb") as f:
            feats_list = pickle.load(f)
    else:
        t_p0 = time.perf_counter()
        print(f"[5/6] Computing 3D physics (OBC2, IMM1-GB 0.85/0.85, IMM1-GB+HCT 1.00/1.00, HCT_asym1, SVR, GeoGNN graphs) on {MAX_WORKERS} workers...", flush=True)
        feats_list = [None] * n_mol
        tasks_p = [(i, ensembles[i], qm_results[i]) for i in range(n_mol)]
        done = 0
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
            for idx, res in ex.map(_featurize_one, tasks_p, chunksize=8):
                feats_list[idx] = res
                done += 1
                if done % 300 == 0 or done == n_mol:
                    print(f"  Physics+Graphs: {done}/{n_mol} ({time.perf_counter()-t_p0:.1f}s)", flush=True)
        with open(FEATS_PKL, "wb") as f:
            pickle.dump(feats_list, f)

    # Stage 6: Zero-Shot Inference & Comprehensive Multi-Assay Evaluation
    print("[6/6] Running zero-shot inference across all models & computing 1,000-bootstrap metrics...", flush=True)

    pmf_mu = model_pack["pmf_mu"]
    pmf_sd = model_pack["pmf_sd"]
    pmf_slope = model_pack["pmf_slope"]
    pmf_intercept = model_pack["pmf_intercept"]
    trio_mu = model_pack["trio_mu"]
    trio_sd = model_pack["trio_sd"]
    svr_scaler = model_pack["svr_scaler"]
    svr_model = model_pack["svr_model"]

    # Zero-Fit Physics Scores (all oriented so HIGHER = HIGHER predicted permeability!)
    pmf_bar_085 = np.array([r["imm1_pmf_bar_085"] for r in feats_list], dtype=np.float64)
    pmf_bar_hct100 = np.array([r["imm1_pmf_bar_hct100"] for r in feats_list], dtype=np.float64)
    hct100_iso = np.array([r["hct100_iso_kT40"] for r in feats_list], dtype=np.float64)
    hct_asym1 = np.array([r["hct_asym1_kT40"] for r in feats_list], dtype=np.float64)
    hbd_max = np.array([r["hbd_q2B_max_min"] for r in feats_list], dtype=np.float64)
    obc2_300k = np.array([r["obc2_300k"] for r in feats_list], dtype=np.float64)
    neg_psa3d = np.array([r["neg_psa_3d_min"] for r in feats_list], dtype=np.float64)

    pred_imm1_085 = -pmf_bar_085
    pred_imm1_hct100 = -pmf_bar_hct100
    pred_hct_asym1 = hct_asym1
    pred_hbd_max = -hbd_max
    trio_raw = np.column_stack([pred_imm1_085, pred_hct_asym1, pred_hbd_max])
    z_trio = (trio_raw - trio_mu) / trio_sd
    pred_triad_zf = 0.45 * z_trio[:, 0] + 0.35 * z_trio[:, 1] + 0.20 * z_trio[:, 2]

    # Calibrated 2-param IMM1-GB PMF (exact production winsorized OLS from PAMPA 3,444)
    z_pmf_raw = (pred_imm1_085 - pmf_mu) / pmf_sd
    frac_clipped_low = float((z_pmf_raw < -3.5).mean())
    frac_clipped_low_mw1000 = float((z_pmf_raw[df_cohort["MW"].values > 1000] < -3.5).mean())
    z_pmf = np.clip(z_pmf_raw, -3.5, 3.5)
    pred_imm1_cal = pmf_slope * z_pmf + pmf_intercept
    # Also record unclipped calibrated physics as diagnostic!
    pred_imm1_cal_unclipped = pmf_slope * z_pmf_raw + pmf_intercept

    # Pure3D_SVR
    X_svr = np.array([[r["svr_feats"][c] for c in SVR_3D_COLS] for r in feats_list], dtype=np.float64)
    X_svr = np.nan_to_num(X_svr, nan=0.0, posinf=0.0, neginf=0.0)
    Z_svr = np.clip(svr_scaler.transform(X_svr), -6.0, 6.0)
    pred_svr = svr_model.predict(Z_svr)

    # Pure3D_GeoGNN_v2_SWA & PhysRes_3D_GeoGNN_v2_SWA
    graphs = [r["graph"] for r in feats_list]
    t_inf0 = time.perf_counter()
    pred_pure_gnn = predict_geognn_bundle(model_pack["bundle_pure"], graphs, bs=32)
    res_physres = predict_geognn_bundle(model_pack["bundle_physres"], graphs, bs=32)
    pred_physres_gnn = pred_imm1_cal + res_physres
    print(f"  GeoGNN inference (N={n_mol}, 2 bundles x 2 seeds) completed in {time.perf_counter()-t_inf0:.1f}s", flush=True)

    # Physics + ML Combos
    pred_combo_cal = 0.35 * pred_imm1_cal + 0.45 * pred_physres_gnn + 0.20 * pred_svr
    pred_combo_rank_global = 0.25 * (
        rankdata(pred_imm1_085) / n_mol
        + rankdata(pred_hct_asym1) / n_mol
        + rankdata(pred_physres_gnn) / n_mol
        + rankdata(pred_svr) / n_mol
    )

    # 2D Baselines (oriented so higher = higher predicted permeability)
    pred_tpsa = -df_cohort["TPSA_2D"].values.astype(np.float64)
    pred_clogp = df_cohort["cLogP_2D"].values.astype(np.float64)
    pred_hbd = -df_cohort["HBD_2D"].values.astype(np.float64)
    pred_mw = -df_cohort["MW"].values.astype(np.float64)

    models_map: Dict[str, Tuple[np.ndarray, bool]] = {
        # 2D Baselines
        "2D TPSA": (pred_tpsa, False),
        "cLogP": (pred_clogp, False),
        "HBD": (pred_hbd, False),
        "MW": (pred_mw, False),
        "min 3D-PSA": (neg_psa3d, False),
        # Physics-Only (Zero-Fit)
        "OBC2 (300K)": (obc2_300k, False),
        "IMM1-GB PMF (0.85/0.85)": (pred_imm1_085, False),
        "IMM1-GB + HCT(1.00/1.00)": (pred_imm1_hct100, False),
        "HCT(1.00/1.00) iso kT40": (hct100_iso, False),
        "HCT_asym1_kT40": (pred_hct_asym1, False),
        "IMM1+HCT+HBD Triad": (pred_triad_zf, False),
        "IMM1-GB PMF (Cal)": (pred_imm1_cal, True),
        # ML-Only (3D, PAMPA-trained)
        "Pure3D_SVR": (pred_svr, True),
        "Pure3D_GeoGNN_v2_SWA": (pred_pure_gnn, True),
        # Physics + ML Combo (PAMPA-trained)
        "PhysRes_3D_GeoGNN_v2_SWA": (pred_physres_gnn, True),
        "3D_Combo_Cal_RMSE": (pred_combo_cal, True),
        "3D_Combo_Rank": (pred_combo_rank_global, False),
    }

    # Polarity-oriented descriptors for EPSA correlation (higher = MORE polar / HIGHER EPSA)
    sasa_pol_mem = np.array([r["svr_feats"]["sasa_pol_sr_mem"] for r in feats_list], dtype=np.float64)
    sasa_pol_min = np.array([r["svr_feats"]["sasa_pol_sr_min"] for r in feats_list], dtype=np.float64)
    sasa_hbdH_mem = np.array([r["svr_feats"]["sasa_hbdH_mem"] for r in feats_list], dtype=np.float64)
    epsa_models_map: Dict[str, Tuple[np.ndarray, bool]] = {
        "IMM1-GB PMF barrier (0.85/0.85)": (pmf_bar_085, False),
        "IMM1-GB+HCT(1.00/1.00) barrier": (pmf_bar_hct100, False),
        "HCT_asym1 desolvation (-dG)": (-pred_hct_asym1, False),
        "OBC2 (300K) desolvation (-dG)": (-obc2_300k, False),
        "3D-PSA min (rdFreeSASA)": (-neg_psa3d, False),
        "3D Polar SASA (mem-weighted)": (sasa_pol_mem, False),
        "3D Polar SASA (min-conf)": (sasa_pol_min, False),
        "3D HBD-H SASA (mem-weighted)": (sasa_hbdH_mem, False),
        "Exposed HBD (q2/B max)": (hbd_max, False),
        "2D TPSA": (df_cohort["TPSA_2D"].values.astype(np.float64), False),
        "2D HBD": (df_cohort["HBD_2D"].values.astype(np.float64), False),
        "PhysRes_3D_GeoGNN (-pred)": (-pred_physres_gnn, False),
        "Pure3D_GeoGNN (-pred)": (-pred_pure_gnn, False),
        "3D_Combo_Cal (-pred)": (-pred_combo_cal, False),
    }

    # Save full per-compound predictions table
    df_pred = df_cohort.copy()
    for m_name, (vec, _) in models_map.items():
        col_safe = (
            "pred_"
            + m_name.replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("+", "plus")
            .replace("/", "_")
            .replace(".", "")
            .replace("-", "_")
        )
        df_pred[col_safe] = vec
    df_pred["imm1_pmf_bar_085"] = pmf_bar_085
    df_pred["imm1_pmf_bar_hct100"] = pmf_bar_hct100
    df_pred["imm1_pmf_trap_hct100"] = [r["imm1_pmf_trap_hct100"] for r in feats_list]
    df_pred["imm1_pmf_cham_hct100"] = [r["imm1_pmf_cham_hct100"] for r in feats_list]
    df_pred["z_pmf_raw"] = z_pmf_raw
    df_pred["pred_imm1_cal_unclipped"] = pred_imm1_cal_unclipped
    df_pred["physres_gnn_residual"] = res_physres
    df_pred["sasa_pol_sr_mem"] = sasa_pol_mem
    df_pred["sasa_pol_sr_min"] = sasa_pol_min
    df_pred["sasa_hbdH_mem"] = sasa_hbdH_mem
    df_pred["imhb_tight_mem"] = [r["svr_feats"]["imhb_tight_mem"] for r in feats_list]
    df_pred["qm_ok"] = [bool(r["qm_ok"]) for r in qm_results]
    df_pred["mmff_ok"] = [bool(e["mmff_ok"]) for e in ensembles]
    df_pred.to_csv(PRED_CSV, index=False)

    # Helper to subset models_map
    def _sub_eval(y_col: str, mask: np.ndarray, is_epsa: bool = False, n_boot: int = 1000) -> Dict[str, Any]:
        y_vec = df_cohort[y_col].values.astype(np.float64)
        valid = mask & np.isfinite(y_vec)
        if not is_epsa:
            valid = valid & (y_vec > -9.99)
        if valid.sum() < 5:
            return {"n": int(valid.sum()), "models": {}}
        cmap = epsa_models_map if is_epsa else models_map
        sub_p = {k: (v[valid], cal) for k, (v, cal) in cmap.items()}
        res = eval_cohort(y_vec[valid], sub_p, n_boot=n_boot, seed=0, compute_rank_combo=(not is_epsa), is_epsa=is_epsa)
        res["len_min"] = int(df_cohort.loc[valid, "Monomer_Length"].min())
        res["len_max"] = int(df_cohort.loc[valid, "Monomer_Length"].max())
        res["mw_median"] = float(df_cohort.loc[valid, "MW"].median())
        res["tpsa_median"] = float(df_cohort.loc[valid, "TPSA_2D"].median())
        res["clogp_median"] = float(df_cohort.loc[valid, "cLogP_2D"].median())
        res["hbd_median"] = float(df_cohort.loc[valid, "HBD_2D"].median())
        res["frac_novel_t050"] = float(df_cohort.loc[valid, "is_scaffold_novel_t050"].mean())
        return res

    novel_mask = df_cohort["is_scaffold_novel_t050"].values
    all_mask = np.ones(n_mol, dtype=bool)
    mw_arr = df_cohort["MW"].values
    len_arr = df_cohort["Monomer_Length"].values
    shape_arr = df_cohort["Molecule_Shape"].values
    nme_arr = df_cohort["n_nme_amide"].values
    src_arr = df_cohort["Source"].values
    all_src_arr = df_cohort["All_Sources"].values

    # 1. Core Multi-Assay Evaluation (Full Disjoint + Strict Scaffold-Novel T<0.50 + Censored)
    assay_results: Dict[str, Any] = {
        "PAMPA_Disjoint_Uncensored": _sub_eval("PAMPA", all_mask),
        "PAMPA_Novel_T050_Uncensored": _sub_eval("PAMPA", novel_mask),
        "Caco2_Disjoint_Uncensored": _sub_eval("Caco2", all_mask),
        "Caco2_Novel_T050_Uncensored": _sub_eval("Caco2", novel_mask),
        "MDCK_Disjoint": _sub_eval("MDCK", all_mask),
        "MDCK_Novel_T050": _sub_eval("MDCK", novel_mask),
        "RRCK_Disjoint_Uncensored": _sub_eval("RRCK", all_mask),
        "RRCK_Novel_T050_Uncensored": _sub_eval("RRCK", novel_mask),
        "EPSA_Disjoint": _sub_eval("EPSA", all_mask, is_epsa=True),
        "EPSA_Novel_T050": _sub_eval("EPSA", novel_mask, is_epsa=True),
    }

    censored_results: Dict[str, Any] = {
        "PAMPA_Censored_Classification": eval_censored_classification(df_cohort["PAMPA"].values, models_map),
        "Caco2_Censored_Classification": eval_censored_classification(df_cohort["Caco2"].values, models_map),
    }

    # 2. Per-Source Breakdown (PAMPA, Caco2, MDCK, RRCK for major sources)
    source_specs: List[Tuple[str, str, np.ndarray]] = [
        ("2020_Townsend_PAMPA", "PAMPA", src_arr == "2020_Townsend"),
        ("2021_Kelly_PAMPA", "PAMPA", src_arr == "2021_Kelly"),
        ("2013_CHUGAI_PAMPA", "PAMPA", src_arr == "2013_CHUGAI"),
        ("2013_CHUGAI_Caco2", "Caco2", src_arr == "2013_CHUGAI"),
        ("2016_Furukawa_PAMPA", "PAMPA", src_arr == "2016_Furukawa"),
        ("2018_CHUGAI_Caco2", "Caco2", src_arr == "2018_CHUGAI"),
        ("2023_Ohta_AllMembers_Caco2", "Caco2", np.array(["2023_Ohta" in s for s in all_src_arr])),
        ("2023_Ohta_Unique_Caco2", "Caco2", src_arr == "2023_Ohta"),
        ("2024_Faris_PAMPA", "PAMPA", src_arr == "2024_Faris"),
        ("2024_Faris_MDCK", "MDCK", src_arr == "2024_Faris"),
        ("2022_Bhardwaj_PAMPA", "PAMPA", src_arr == "2022_Bhardwaj"),
        ("2022_Bhardwaj_Caco2", "Caco2", src_arr == "2022_Bhardwaj"),
        ("2018_Naylor_PAMPA", "PAMPA", src_arr == "2018_Naylor"),
        ("2018_Naylor_RRCK", "RRCK", src_arr == "2018_Naylor"),
        ("2015_Wang_PAMPA", "PAMPA", src_arr == "2015_Wang"),
        ("2015_Wang_Caco2", "Caco2", src_arr == "2015_Wang"),
        ("2022_Taechalertpaisarn_PAMPA", "PAMPA", src_arr == "2022_Taechalertpaisarn"),
        ("2021_Comeau_PAMPA", "PAMPA", src_arr == "2021_Comeau"),
        ("2021_Comeau_Caco2", "Caco2", src_arr == "2021_Comeau"),
        ("2024_Koch_PAMPA", "PAMPA", src_arr == "2024_Koch"),
        ("2023_Tanada_Caco2", "Caco2", src_arr == "2023_Tanada"),
        ("2020_Furukawa_PAMPA", "PAMPA", src_arr == "2020_Furukawa"),
        ("2024_Kage_Caco2", "Caco2", src_arr == "2024_Kage"),
        ("2023_Ghosh_PAMPA", "PAMPA", src_arr == "2023_Ghosh"),
        ("2021_Golosov_PAMPA", "PAMPA", src_arr == "2021_Golosov"),
        ("2020_Barlow_PAMPA", "PAMPA", src_arr == "2020_Barlow"),
        ("2017_Pye_PAMPA", "PAMPA", src_arr == "2017_Pye"),
        ("2017_Pye_RRCK", "RRCK", src_arr == "2017_Pye"),
    ]
    source_results: Dict[str, Any] = {}
    for label, y_col, msk in source_specs:
        r = _sub_eval(y_col, msk, n_boot=1000)
        if r["n"] >= 10:
            r["assay"] = y_col
            source_results[label] = r

    # 3. Monomer Length & Molecular Weight Extrapolation Breakdown
    length_bins = [
        ("Len_le5", len_arr <= 5),
        ("Len_6", len_arr == 6),
        ("Len_7", len_arr == 7),
        ("Len_8_9", (len_arr >= 8) & (len_arr <= 9)),
        ("Len_10_11", (len_arr >= 10) & (len_arr <= 11)),
        ("Len_ge12", len_arr >= 12),
    ]
    mw_bins = [
        ("MW_le750", mw_arr <= 750.0),
        ("MW_750_1000", (mw_arr > 750.0) & (mw_arr <= 1000.0)),
        ("MW_1000_1250", (mw_arr > 1000.0) & (mw_arr <= 1250.0)),
        ("MW_gt1250", mw_arr > 1250.0),
        ("MW_le1000", mw_arr <= 1000.0),
        ("MW_gt1000", mw_arr > 1000.0),
    ]
    shape_nme_bins = [
        ("Shape_Circle", shape_arr == "Circle"),
        ("Shape_Lariat", shape_arr == "Lariat"),
        ("NMe_0", nme_arr == 0),
        ("NMe_1_2", (nme_arr >= 1) & (nme_arr <= 2)),
        ("NMe_3_4", (nme_arr >= 3) & (nme_arr <= 4)),
        ("NMe_ge5", nme_arr >= 5),
    ]

    length_results: Dict[str, Any] = {}
    for assay in ("PAMPA", "Caco2"):
        for lbl, msk in length_bins:
            r = _sub_eval(assay, msk, n_boot=1000)
            if r["n"] >= 10:
                length_results[f"{assay}_{lbl}"] = r

    mw_results: Dict[str, Any] = {}
    for assay in ("PAMPA", "Caco2"):
        for lbl, msk in mw_bins:
            r = _sub_eval(assay, msk, n_boot=1000)
            if r["n"] >= 10:
                mw_results[f"{assay}_{lbl}"] = r

    shape_nme_results: Dict[str, Any] = {}
    for assay in ("PAMPA", "Caco2"):
        for lbl, msk in shape_nme_bins:
            r = _sub_eval(assay, msk, n_boot=1000)
            if r["n"] >= 10:
                shape_nme_results[f"{assay}_{lbl}"] = r

    summary = {
        "meta": {
            "leakage_audit": leakage_audit,
            "n_aimnet2_qm_ok": int(n_qm_ok),
            "n_aimnet2_fallback": int(n_mol - n_qm_ok),
            "n_mmff_ok": int(n_mmff_ok),
            "n_mmff_fallback": int(n_mol - n_mmff_ok),
            "pampa_imm1_cal": {
                "mu": pmf_mu, "sd": pmf_sd, "slope": pmf_slope, "intercept": pmf_intercept,
                "frac_cohort_clipped_below_neg35sd": frac_clipped_low,
                "frac_mw_gt1000_clipped_below_neg35sd": frac_clipped_low_mw1000,
            },
            "n_boot": 1000,
            "elapsed_seconds": float(time.perf_counter() - t_start),
        },
        "assays": assay_results,
        "censored_classification": censored_results,
        "by_source": source_results,
        "by_monomer_length": length_results,
        "by_mw": mw_results,
        "by_shape_and_nme": shape_nme_results,
    }
    with open(SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)

    # Export clean flat CSV summary tables for visual-artist & jmc-writer
    assay_rows = []
    for cname, cdict in assay_results.items():
        for m_name, m in cdict.get("models", {}).items():
            assay_rows.append({
                "cohort": cname,
                "n": cdict["n"],
                "mw_median": cdict.get("mw_median"),
                "frac_novel_t050": cdict.get("frac_novel_t050"),
                "model": m_name,
                **m,
            })
    pd.DataFrame(assay_rows).to_csv(OUT_DIR / "cycpeptmpdb_assay_table.csv", index=False)

    src_rows = []
    for sname, sdict in source_results.items():
        for m_name, m in sdict.get("models", {}).items():
            src_rows.append({
                "source_assay": sname,
                "assay": sdict.get("assay"),
                "n": sdict["n"],
                "len_min": sdict.get("len_min"),
                "len_max": sdict.get("len_max"),
                "mw_median": sdict.get("mw_median"),
                "tpsa_median": sdict.get("tpsa_median"),
                "clogp_median": sdict.get("clogp_median"),
                "hbd_median": sdict.get("hbd_median"),
                "frac_novel_t050": sdict.get("frac_novel_t050"),
                "model": m_name,
                **m,
            })
    pd.DataFrame(src_rows).to_csv(OUT_DIR / "cycpeptmpdb_source_table.csv", index=False)

    lm_rows = []
    for grp_name, d_map in [
        ("monomer_length", length_results),
        ("mw_bin", mw_results),
        ("shape_nme", shape_nme_results),
    ]:
        for bname, bdict in d_map.items():
            for m_name, m in bdict.get("models", {}).items():
                lm_rows.append({
                    "group_type": grp_name,
                    "bin": bname,
                    "n": bdict["n"],
                    "mw_median": bdict.get("mw_median"),
                    "frac_novel_t050": bdict.get("frac_novel_t050"),
                    "model": m_name,
                    **m,
                })
    pd.DataFrame(lm_rows).to_csv(OUT_DIR / "cycpeptmpdb_length_mw_table.csv", index=False)

    # Print Clean Headline Summary Tables
    print("\n================ HEADLINE MULTI-ASSAY RESULTS ================", flush=True)
    for cname in [
        "PAMPA_Disjoint_Uncensored", "PAMPA_Novel_T050_Uncensored",
        "Caco2_Disjoint_Uncensored", "Caco2_Novel_T050_Uncensored",
        "MDCK_Disjoint", "RRCK_Disjoint_Uncensored", "EPSA_Disjoint",
    ]:
        c = assay_results[cname]
        print(f"\n--- {cname} (n={c['n']}, med_MW={c.get('mw_median', 0):.0f}, novel={100*c.get('frac_novel_t050', 0):.1f}%) ---", flush=True)
        for m_name, m in c["models"].items():
            if m["rho"] is None:
                continue
            auc_s = f"{m['auc_ge_neg60']:.3f}" if m["auc_ge_neg60"] is not None else "  —  "
            rmse_s = f"{m['rmse']:.3f}" if m["rmse"] is not None else "  —  "
            bias_s = f"{m['mean_bias']:+.3f}" if m["mean_bias"] is not None else "  —   "
            print(
                f"  {m_name:32s} | rho={m['rho']:+.3f} [{m['ci_lo']:+.3f},{m['ci_hi']:+.3f}] "
                f"| r={m['pearson_r']:+.3f} | AUC60={auc_s} | RMSE={rmse_s} | bias={bias_s}",
                flush=True,
            )

    print("\n================ MW / MONOMER LENGTH EXTRAPOLATION (PAMPA) ================", flush=True)
    hl_models = [
        "2D TPSA", "OBC2 (300K)", "IMM1-GB PMF (0.85/0.85)", "IMM1-GB + HCT(1.00/1.00)",
        "HCT_asym1_kT40", "IMM1+HCT+HBD Triad", "Pure3D_SVR", "Pure3D_GeoGNN_v2_SWA",
        "PhysRes_3D_GeoGNN_v2_SWA", "3D_Combo_Cal_RMSE", "3D_Combo_Rank",
    ]
    for bname, bdict in list(length_results.items()) + list(mw_results.items()):
        if not bname.startswith("PAMPA_"):
            continue
        vals = " | ".join(
            f"{m[:10]}={bdict['models'][m]['rho']:+.3f}"
            for m in hl_models
            if m in bdict["models"] and bdict["models"][m]["rho"] is not None
        )
        print(f"  {bname:20s} (n={bdict['n']:4d}, MW={bdict['mw_median']:5.0f}): {vals}", flush=True)

    print(f"\nALL DONE in {time.perf_counter()-t_start:.1f}s! Outputs in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
