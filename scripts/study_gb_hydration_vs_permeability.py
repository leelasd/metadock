#!/usr/bin/env python3
"""Quantitative Pareto study: Experimental Hydration Free Energy (N=426) vs.
Macrocycle Membrane Permeability (N=3,444) under Generalized Born Continuum Solvation.

Answers:
  "How much does our GB membrane permeability model change if it is constrained
   to also do a good job at predicting experimental hydration free energies (dG_hyd)?"

Saves outputs to `scratch/hydration_study/`:
  - hyd_426_cache.pkl
  - hydration_baselines_and_grid.csv
  - hydration_class_errors.csv
  - hydration_vs_permeability_pareto.csv
  - hydration_study_summary.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, ChemicalForceFields as CFF, rdFreeSASA, rdMolAlign
from scipy.stats import pearsonr, spearmanr

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scratch" / "hc"))

from eval_harness import CLAUDE_ROOT, StrictBenchmark  # noqa: E402
from openmm_dock.permeability.imm1_gb_physics import (  # noqa: E402
    BONDI_RADII_A,
    FM_MEMBRANE,
    FW_WATER,
    HCT_SCREENS,
    KE_KCAL_A,
    KT_298,
    _conformer_imm1_gb_profile,
    _lse_free_energy,
    _shrake_rupley_fast,
)
from openmm_dock.permeability.qm_gnn_features import (  # noqa: E402
    AIMNET2_SUPPORTED_Z,
    AIMNet2TorchWrapper,
)

OUT_DIR = REPO_ROOT / "scratch" / "hydration_study"
HYD_GBSA_CSV = REPO_ROOT / "data" / "hydration_cm1a_lbcc" / "DGhyd_in_GB_SA.csv"
HYD_TIP4P_CSV = REPO_ROOT / "data" / "hydration_cm1a_lbcc" / "DGhyd_TIP4P.csv"
SERIES_REF_DATA_DIR = Path("/Users/leelasdodda/Codes/macrcycle-preds/consolidated/results_tables")
AIMNET2_JPT = REPO_ROOT / "scratch" / "qm_models" / "aimnet2_wb97m_0.jpt"
HYD_CACHE_PKL = OUT_DIR / "hyd_426_cache.pkl"

GAMMA_STD = 0.0054  # kcal/mol/A^2 standard GB/SA nonpolar coefficient


# ---------------------------------------------------------------------------
# Fast Vectorized GB Physics Helpers (HCT and OBC2)
# ---------------------------------------------------------------------------

def build_radii_and_masks(
    Z: np.ndarray,
    bonded_to: np.ndarray,
    radii_scheme: str = "mbondi",
    s_H_pol: float = 1.0,
    s_NO: float = 1.0,
    s_C_other: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return scaled intrinsic Born radii (N,) and HCT screening factors (N,)."""
    r = np.array([BONDI_RADII_A.get(int(z), 1.70) for z in Z], dtype=np.float64)
    if radii_scheme == "mbondi":
        for i, z in enumerate(Z):
            if z == 1:
                b = int(bonded_to[i])
                r[i] = 1.30 if b in (6, 7) else (0.80 if b in (8, 16) else 1.20)
    elif radii_scheme == "mbondi2":
        for i, z in enumerate(Z):
            if z == 1:
                r[i] = 1.30 if int(bonded_to[i]) == 7 else 1.20
    elif radii_scheme == "bondi":
        pass
    else:
        raise ValueError(f"Unknown radii_scheme: {radii_scheme}")

    is_polar_H = (Z == 1) & np.isin(bonded_to, [7, 8])
    is_NO = np.isin(Z, [7, 8])
    is_other = ~(is_polar_H | is_NO)

    r[is_polar_H] *= s_H_pol
    r[is_NO] *= s_NO
    r[is_other] *= s_C_other

    s_vec = np.array([HCT_SCREENS.get(int(z), 0.80) for z in Z], dtype=np.float64)
    return r, s_vec


def compute_dist_batch(X: np.ndarray) -> np.ndarray:
    """Compute pairwise distance matrices D of shape (K, N, N) from coords X (K, N, 3)."""
    diff = X[:, :, None, :] - X[:, None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))


def compute_born_radii_batch(
    D: np.ndarray,
    radii: np.ndarray,
    screens: np.ndarray,
    gb_type: str = "HCT",
    offset_A: float = 0.09,
) -> np.ndarray:
    """Vectorized Born radii B of shape (K, N) from precomputed D (K, N, N)."""
    K, N, _ = D.shape
    orad = np.maximum(radii - offset_A, 0.20)
    sr = screens * orad

    ri = orad[None, :, None]
    sj = sr[None, None, :]
    d = np.maximum(D, 1e-6)
    L = np.maximum(ri, np.abs(d - sj))
    U = d + sj
    eye = np.eye(N, dtype=bool)[None, :, :]
    mask = (ri < U) & (~eye)

    invL = np.where(mask, 1.0 / np.maximum(L, 1e-6), 0.0)
    invU = np.where(mask, 1.0 / np.maximum(U, 1e-6), 0.0)
    log_LU = np.log(np.where(mask, np.maximum(L, 1e-6) / np.maximum(U, 1e-6), 1.0))
    term = invL - invU + 0.25 * (d - (sj * sj) / d) * (invU * invU - invL * invL) + (0.5 / d) * log_LU
    I = 0.5 * np.sum(np.where(mask, term, 0.0), axis=2)  # (K, N)

    if gb_type == "HCT":
        invB = 1.0 / orad[None, :] - I
    elif gb_type == "OBC2":
        psi = I * orad[None, :]
        tanh_term = np.tanh(psi - 0.8 * psi * psi + 4.85 * psi * psi * psi)
        invB = 1.0 / orad[None, :] - tanh_term / np.maximum(radii[None, :], 0.20)
    else:
        raise ValueError(f"Unknown gb_type: {gb_type}")

    invB = np.clip(invB, 1.0 / 50.0, 1.0 / np.maximum(orad[None, :], 0.20))
    return 1.0 / invB


def compute_gb_W_batch(B: np.ndarray, D: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Compute per-conformer total W (K,) and per-atom W (K, N) given B (K, N), D (K, N, N), Q (K, N)."""
    BB = B[:, :, None] * B[:, None, :]
    D2 = D * D
    fGB = np.sqrt(D2 + BB * np.exp(-D2 / (4.0 * BB)))
    qq = Q[:, :, None] * Q[:, None, :]
    w_atom = (-0.5 * KE_KCAL_A * (qq / fGB)).sum(axis=2)  # (K, N)
    return w_atom


# ---------------------------------------------------------------------------
# Chemical Classification for Hydration Benchmark (N=426)
# ---------------------------------------------------------------------------

_SMARTS = {
    "amide": Chem.MolFromSmarts("[NX3][CX3](=[OX1])"),
    "acid": Chem.MolFromSmarts("[CX3](=[OX1])[OX2H1]"),
    "nitrile": Chem.MolFromSmarts("[NX1]#[CX2]"),
    "sulfur": Chem.MolFromSmarts("[#16]"),
    "nitro": Chem.MolFromSmarts("[N+](=O)[O-]"),
    "oh": Chem.MolFromSmarts("[OX2H1]"),
    "nitrogen": Chem.MolFromSmarts("[#7]"),
    "ester": Chem.MolFromSmarts("[CX3](=[OX1])[OX2][#6]"),
    "ketone_ald": Chem.MolFromSmarts("[CX3](=[OX1])[#6,#1]"),
    "ether": Chem.MolFromSmarts("[OX2]([#6])[#6]"),
    "halide": Chem.MolFromSmarts("[F,Cl,Br,I]"),
    "hbd_nh_oh": Chem.MolFromSmarts("[#7H1,#7H2,#7H3,#8H1]"),
}


def classify_hydration_mol(mol_no_h: Chem.Mol) -> Tuple[str, bool]:
    """Return (chemical_class, has_polar_hbd)."""
    has_hbd = mol_no_h.HasSubstructMatch(_SMARTS["hbd_nh_oh"])
    if mol_no_h.HasSubstructMatch(_SMARTS["amide"]):
        return "Amides", has_hbd
    if mol_no_h.HasSubstructMatch(_SMARTS["acid"]):
        return "Carboxylic Acids", has_hbd
    if (
        mol_no_h.HasSubstructMatch(_SMARTS["nitrile"])
        or mol_no_h.HasSubstructMatch(_SMARTS["sulfur"])
        or mol_no_h.HasSubstructMatch(_SMARTS["nitro"])
    ):
        return "Nitriles/Sulfur/Nitro", has_hbd
    if mol_no_h.HasSubstructMatch(_SMARTS["oh"]):
        return "Alcohols/Phenols", has_hbd
    if mol_no_h.HasSubstructMatch(_SMARTS["nitrogen"]):
        return "Amines", has_hbd
    if (
        mol_no_h.HasSubstructMatch(_SMARTS["ester"])
        or mol_no_h.HasSubstructMatch(_SMARTS["ketone_ald"])
        or mol_no_h.HasSubstructMatch(_SMARTS["ether"])
    ):
        return "Ethers/Esters/Ketones", has_hbd
    if mol_no_h.HasSubstructMatch(_SMARTS["halide"]):
        return "Halides", has_hbd
    if any(a.GetIsAromatic() for a in mol_no_h.GetAtoms()):
        return "Aromatics", has_hbd
    return "Alkanes", has_hbd


# ---------------------------------------------------------------------------
# Stage 1: Featurize 426 Hydration Molecules
# ---------------------------------------------------------------------------

def featurize_hydration_dataset(force_recompute: bool = False) -> Dict[str, Any]:
    if HYD_CACHE_PKL.exists() and not force_recompute:
        print(f"Loading cached 426 hydration features from {HYD_CACHE_PKL}...", flush=True)
        return pickle.load(open(HYD_CACHE_PKL, "rb"))

    t0 = time.perf_counter()
    df_gb = pd.read_csv(HYD_GBSA_CSV)
    df_tp = pd.read_csv(HYD_TIP4P_CSV)

    # Align TIP4P to GB_SA using (canonical isomeric SMILES, rounded EXPT)
    def _key(smi: str, expt: float) -> str:
        m = Chem.MolFromSmiles(str(smi))
        cs = Chem.MolToSmiles(m, isomericSmiles=True)
        return f"{cs}_{expt:.3f}"

    df_gb["match_key"] = [_key(s, e) for s, e in zip(df_gb["SMILES"], df_gb["EXPT"])]
    df_tp["match_key"] = [_key(s, e) for s, e in zip(df_tp["SMILES"], df_tp["EXPT"])]
    tp_map = df_tp.set_index("match_key")
    assert len(tp_map) == 426 and set(df_gb["match_key"]) == set(df_tp["match_key"]), "TIP4P/GB_SA alignment mismatch"

    tip4p_lbcc = tp_map.loc[df_gb["match_key"], "1.14*CM1A-LBCC"].values.astype(np.float64)
    tip4p_cm5 = tp_map.loc[df_gb["match_key"], "1.20*CM5"].values.astype(np.float64)
    gaff_tip3p = tp_map.loc[df_gb["match_key"], "AM1-BCC/GAFF"].values.astype(np.float64)

    aim = AIMNet2TorchWrapper(AIMNET2_JPT, device="cpu", auto_download=False)

    records = []
    n_aim_ok = 0
    n_mmff_ok = 0

    for idx, row in df_gb.iterrows():
        smi = str(row["SMILES"])
        mol_no_h = Chem.MolFromSmiles(smi)
        chem_class, has_hbd = classify_hydration_mol(mol_no_h)
        mol = Chem.AddHs(mol_no_h)
        N = mol.GetNumAtoms()
        Z = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int32)
        bonded_to = np.zeros(N, dtype=np.int32)
        for a in mol.GetAtoms():
            if a.GetAtomicNum() == 1 and a.GetNeighbors():
                bonded_to[a.GetIdx()] = a.GetNeighbors()[0].GetAtomicNum()

        # Generate up to 15 conformers, MMFF94s minimize, deduplicate to top 5 diverse low-energy conformers
        params = AllChem.ETKDGv3()
        params.randomSeed = 42 + int(idx)
        cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=15, params=params))
        if not cids:
            params.useRandomCoords = True
            cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=10, params=params))

        mp = CFF.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
        e_mmff = []
        if mp is not None:
            res_opt = CFF.MMFFOptimizeMoleculeConfs(mol, maxIters=500, mmffVariant="MMFF94s")
            e_mmff = [float(e) for _, e in res_opt]
            q_mmff = np.array([float(mp.GetMMFFPartialCharge(i)) for i in range(N)], dtype=np.float64)
            n_mmff_ok += 1
        else:
            AllChem.UFFOptimizeMoleculeConfs(mol, maxIters=500)
            AllChem.ComputeGasteigerCharges(mol)
            q_mmff = np.array([float(mol.GetAtomWithIdx(i).GetDoubleProp("_GasteigerCharge")) for i in range(N)], dtype=np.float64)
            e_mmff = [0.0 for _ in cids]

        order = np.argsort(e_mmff)
        kept_cids = []
        mol_no_h_copy = Chem.RemoveHs(mol)
        for ci in order:
            ci_int = int(cids[int(ci)])
            is_dup = False
            for kj in kept_cids:
                if abs(e_mmff[int(ci)] - e_mmff[cids.index(kj)]) < 0.05:
                    try:
                        rmsd = rdMolAlign.GetBestRMS(mol_no_h_copy, mol_no_h_copy, prbId=ci_int, refId=kj)
                        if rmsd < 0.25:
                            is_dup = True
                            break
                    except Exception:
                        pass
            if not is_dup:
                kept_cids.append(ci_int)
            if len(kept_cids) >= 5:
                break
        if not kept_cids:
            kept_cids = [int(cids[0])]

        K = len(kept_cids)
        X = np.empty((K, N, 3), dtype=np.float64)
        E_gas = np.empty(K, dtype=np.float64)
        sasa_tot = np.empty(K, dtype=np.float64)
        sasa_atoms = np.empty((K, N), dtype=np.float64)
        pt_radii = rdFreeSASA.classifyAtoms(mol)

        for j, cid in enumerate(kept_cids):
            conf = mol.GetConformer(cid)
            X[j] = np.array([list(conf.GetAtomPosition(a)) for a in range(N)], dtype=np.float64)
            E_gas[j] = e_mmff[cids.index(cid)]
            sasa_tot[j] = float(rdFreeSASA.CalcSASA(mol, pt_radii, confIdx=cid))
            sasa_atoms[j] = np.array([float(at.GetProp("SASA")) for at in mol.GetAtoms()], dtype=np.float64)

        aim_ok = bool(np.all(np.isin(Z, list(AIMNET2_SUPPORTED_Z))))
        if aim_ok:
            try:
                E_qm, Q_qm, _ = aim.evaluate_batch(X, Z, charges=0.0, chunk_size=16)
                n_aim_ok += 1
            except Exception:
                aim_ok = False
                E_qm = E_gas.copy()
                Q_qm = np.repeat(q_mmff[None, :], K, axis=0)
        else:
            E_qm = E_gas.copy()
            Q_qm = np.repeat(q_mmff[None, :], K, axis=0)

        D = compute_dist_batch(X)
        records.append({
            "idx": int(idx),
            "name": str(row["NAME"]),
            "smiles": smi,
            "chem_class": chem_class,
            "has_hbd": bool(has_hbd),
            "expt": float(row["EXPT"]),
            "gbsa_lbcc": float(row["1.14*CM1A-LBCC"]),
            "gbsa_cm1a": float(row["1.14*CM1A"]),
            "gbsa_cm5": float(row["1.20*CM5"]),
            "tip4p_lbcc": float(tip4p_lbcc[idx]),
            "tip4p_cm5": float(tip4p_cm5[idx]),
            "gaff_tip3p": float(gaff_tip3p[idx]),
            "Z": Z,
            "bonded_to": bonded_to,
            "X": X,
            "D": D,
            "E_gas": E_gas,
            "E_qm": E_qm.astype(np.float64),
            "q_mmff": q_mmff,
            "Q_qm": Q_qm.astype(np.float64),
            "sasa_tot": sasa_tot,
            "sasa_atoms": sasa_atoms,
            "aim_ok": aim_ok,
        })

    out = {
        "records": records,
        "n_total": len(records),
        "n_aim_ok": n_aim_ok,
        "n_mmff_ok": n_mmff_ok,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(HYD_CACHE_PKL, "wb") as f:
        pickle.dump(out, f)
    print(f"Featurized N={len(records)} (AIMNet2 exact: {n_aim_ok}/{len(records)}, MMFF: {n_mmff_ok}/{len(records)}) in {time.perf_counter()-t0:.1f}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# Hydration Evaluation & Grid Search (Part A & Part B)
# ---------------------------------------------------------------------------

def eval_hydration_config(
    records: List[Dict[str, Any]],
    gb_type: str,
    radii_scheme: str,
    s_H_pol: float,
    s_NO: float,
    s_C_other: float = 1.0,
    q_scale: float = 1.0,
    use_aim_charges: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (dG_pol_wat [N], sasa_eff [N]) via Boltzmann free energy over <=5 conformers."""
    N_mol = len(records)
    dG_pol = np.empty(N_mol, dtype=np.float64)
    sasa_eff = np.empty(N_mol, dtype=np.float64)

    for i, r in enumerate(records):
        rad, s_vec = build_radii_and_masks(
            r["Z"], r["bonded_to"],
            radii_scheme=radii_scheme,
            s_H_pol=s_H_pol,
            s_NO=s_NO,
            s_C_other=s_C_other,
        )
        B = compute_born_radii_batch(r["D"], rad, s_vec, gb_type=gb_type)
        Q = (r["Q_qm"] if use_aim_charges else np.repeat(r["q_mmff"][None, :], len(r["X"]), axis=0)) * q_scale
        w_atom = compute_gb_W_batch(B, r["D"], Q)
        W_tot = w_atom.sum(axis=1)  # (K,) < 0

        E_vac = r["E_qm"] if use_aim_charges else r["E_gas"]
        G_pol_k = FW_WATER * W_tot  # < 0
        E_wat = E_vac + G_pol_k

        # Boltzmann polar hydration free energy F_wat_pol - F_vac
        dG_pol[i] = _lse_free_energy(E_wat, KT_298) - _lse_free_energy(E_vac, KT_298)
        w_wat = np.exp(-(E_wat - E_wat.min()) / KT_298)
        w_wat /= w_wat.sum()
        sasa_eff[i] = float(w_wat @ r["sasa_tot"])

    return dG_pol, sasa_eff


def fit_nonpolar_gamma_b(dG_pol: np.ndarray, sasa: np.ndarray, expt: np.ndarray) -> Tuple[float, float, np.ndarray]:
    """Fit dG_hyd = dG_pol + gamma * SASA + b via OLS; return (gamma, b, dG_pred)."""
    res = expt - dG_pol
    A = np.column_stack([sasa, np.ones_like(sasa)])
    coef, *_ = np.linalg.lstsq(A, res, rcond=None)
    gamma, b = float(coef[0]), float(coef[1])
    pred = dG_pol + gamma * sasa + b
    return gamma, b, pred


def fit_nonpolar_5fold_cv(dG_pol: np.ndarray, sasa: np.ndarray, expt: np.ndarray, seed: int = 42) -> np.ndarray:
    """5-fold CV prediction for (gamma, b) to check out-of-fold stability."""
    n = len(expt)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    oof = np.empty(n, dtype=np.float64)
    for k in range(5):
        te = perm[k::5]
        tr = np.setdiff1d(perm, te)
        g, b, _ = fit_nonpolar_gamma_b(dG_pol[tr], sasa[tr], expt[tr])
        oof[te] = dG_pol[te] + g * sasa[te] + b
    return oof


def hydration_metrics(pred: np.ndarray, expt: np.ndarray, classes: np.ndarray, has_hbd: np.ndarray) -> Dict[str, float]:
    ok = np.isfinite(pred) & np.isfinite(expt)
    err = pred[ok] - expt[ok]
    amide_mask = (classes == "Amides") & ok
    hbd_mask = has_hbd & ok
    return {
        "n_valid": int(ok.sum()),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "pearson_r": float(pearsonr(pred[ok], expt[ok])[0]),
        "spearman_rho": float(spearmanr(pred[ok], expt[ok]).statistic),
        "amide_mae": float(np.mean(np.abs(pred[amide_mask] - expt[amide_mask]))) if amide_mask.any() else float("nan"),
        "amide_bias": float(np.mean(pred[amide_mask] - expt[amide_mask])) if amide_mask.any() else float("nan"),
        "hbd_mae": float(np.mean(np.abs(pred[hbd_mask] - expt[hbd_mask]))) if hbd_mask.any() else float("nan"),
        "hbd_bias": float(np.mean(pred[hbd_mask] - expt[hbd_mask])) if hbd_mask.any() else float("nan"),
    }


def run_part_ab(hyd_data: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    records = hyd_data["records"]
    expt = np.array([r["expt"] for r in records], dtype=np.float64)
    classes = np.array([r["chem_class"] for r in records])
    has_hbd = np.array([r["has_hbd"] for r in records], dtype=bool)
    aim_mask = np.array([r["aim_ok"] for r in records], dtype=bool)

    print("\n=== SANITY CHECK (Methane & Acetamide, HCT mbondi 1.00/1.00 AIMNet2) ===", flush=True)
    dG_pol_hct1, sasa_hct1 = eval_hydration_config(records, "HCT", "mbondi", 1.0, 1.0, 1.0, 1.0, True)
    for target in ("methane", "acetamide", "ethanol", "benzene"):
        idx = next(i for i, r in enumerate(records) if r["name"] == target)
        dg_std = dG_pol_hct1[idx] + GAMMA_STD * sasa_hct1[idx]
        print(f"  {target:10s}: expt={expt[idx]:+6.2f}, dG_pol={dG_pol_hct1[idx]:+6.2f}, SASA={sasa_hct1[idx]:6.2f}, dG_std={dg_std:+6.2f}", flush=True)

    # Part A: Existing baselines & current membrane models
    rows_a = []
    pred_store: Dict[str, np.ndarray] = {}

    csv_baselines = [
        ("OPLS/GB-SA (1.14*CM1A-LBCC)", np.array([r["gbsa_lbcc"] for r in records])),
        ("OPLS/GB-SA (1.14*CM1A)", np.array([r["gbsa_cm1a"] for r in records])),
        ("OPLS/GB-SA (1.20*CM5)", np.array([r["gbsa_cm5"] for r in records])),
        ("TIP4P Explicit (1.14*CM1A-LBCC)", np.array([r["tip4p_lbcc"] for r in records])),
        ("TIP4P Explicit (1.20*CM5)", np.array([r["tip4p_cm5"] for r in records])),
        ("GAFF/TIP3P (AM1-BCC)", np.array([r["gaff_tip3p"] for r in records])),
    ]
    for name, pred in csv_baselines:
        m = hydration_metrics(pred, expt, classes, has_hbd)
        rows_a.append({"model": name, "gamma": np.nan, "b": np.nan, "cv5_rmse": np.nan, **m})
        pred_store[name] = pred

    gb_models_a = [
        ("OBC2 (mbondi2, 1.00/1.00) AIMNet2", "OBC2", "mbondi2", 1.00, 1.00, 1.00, 1.00, True),
        ("HCT (mbondi, 1.00/1.00) AIMNet2", "HCT", "mbondi", 1.00, 1.00, 1.00, 1.00, True),
        ("IMM1-GB Current (HCT 0.85/0.85) AIMNet2", "HCT", "mbondi", 0.85, 0.85, 1.00, 1.00, True),
        ("HCT_asym1 (0.72 H_pol/0.88 N,O) AIMNet2", "HCT", "mbondi", 0.72, 0.88, 1.00, 1.00, True),
        ("HCT_asym1 (0.72 H_pol/0.88 N,O) MMFF94", "HCT", "mbondi", 0.72, 0.88, 1.00, 1.00, False),
    ]
    for name, gbt, rsch, sh, sno, sc, qs, use_aim in gb_models_a:
        dG_pol, sasa = eval_hydration_config(records, gbt, rsch, sh, sno, sc, qs, use_aim)
        # Standard gamma=0.0054, b=0
        pred_std = dG_pol + GAMMA_STD * sasa
        m_std = hydration_metrics(pred_std, expt, classes, has_hbd)
        rows_a.append({"model": f"{name} [std g=0.0054,b=0]", "gamma": GAMMA_STD, "b": 0.0, "cv5_rmse": np.nan, **m_std})
        pred_store[f"{name} [std]"] = pred_std
        # Fitted (gamma, b)
        g, b, pred_fit = fit_nonpolar_gamma_b(dG_pol, sasa, expt)
        oof_cv = fit_nonpolar_5fold_cv(dG_pol, sasa, expt)
        cv5_rmse = float(np.sqrt(np.mean((oof_cv - expt) ** 2)))
        m_fit = hydration_metrics(pred_fit, expt, classes, has_hbd)
        rows_a.append({"model": f"{name} [fit g,b]", "gamma": g, "b": b, "cv5_rmse": cv5_rmse, **m_fit})
        pred_store[f"{name} [fit]"] = pred_fit

    df_part_a = pd.DataFrame(rows_a)
    print("\n=== PART A: BENCHMARK ON EXPERIMENTAL dG_hyd (N=426) ===", flush=True)
    for _, r in df_part_a.iterrows():
        print(
            f"  {r['model']:44s} | RMSE={r['rmse']:5.2f} | MAE={r['mae']:5.2f} | bias={r['bias']:+5.2f} "
            f"| r={r['pearson_r']:5.3f} | rho={r['spearman_rho']:5.3f} | AmideMAE={r['amide_mae']:5.2f} | HBD_MAE={r['hbd_mae']:5.2f}",
            flush=True,
        )

    # Part B: Fine Hydration Grid Search
    print("\n=== PART B: FINE HYDRATION GRID SEARCH (N=426) ===", flush=True)
    t_grid = time.perf_counter()
    grid_rows = []
    s_H_grid = [0.65, 0.70, 0.75, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.25]
    s_NO_grid = [0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15]
    s_C_grid = [0.90, 0.95, 1.00, 1.05]
    q_scales = [0.85, 0.90, 0.95, 1.00, 1.05, 1.10]

    # Precompute W_tot for each (gb_type, rsch, s_H, s_NO, s_C) with q_scale=1.0?
    # Note: W_tot scales quadratically with q_scale ONLY when weights are fixed, OR wait:
    # if conformer weights depend on E_wat = E_qm + FW * q_scale^2 * W, we can store W_k (K,) and E_qm_k (K,), sasa_k (K,)!
    # Wait! Storing W_k per molecule for each geometry config makes sweeping all 6 q_scales instantaneous!
    for gb_type, rsch in [("HCT", "mbondi"), ("OBC2", "mbondi2")]:
        for sH in s_H_grid:
            for sNO in s_NO_grid:
                for sC in s_C_grid:
                    # Compute W_tot_k per molecule once for this radii config
                    W_list = []
                    for r in records:
                        rad, s_vec = build_radii_and_masks(r["Z"], r["bonded_to"], rsch, sH, sNO, sC)
                        B = compute_born_radii_batch(r["D"], rad, s_vec, gb_type=gb_type)
                        w_atom = compute_gb_W_batch(B, r["D"], r["Q_qm"])
                        W_list.append(w_atom.sum(axis=1))

                    for qs in q_scales:
                        qs2 = qs * qs
                        dG_pol = np.empty(len(records), dtype=np.float64)
                        sasa = np.empty(len(records), dtype=np.float64)
                        for i, r in enumerate(records):
                            E_vac = r["E_qm"]
                            E_wat = E_vac + FW_WATER * qs2 * W_list[i]
                            dG_pol[i] = _lse_free_energy(E_wat, KT_298) - _lse_free_energy(E_vac, KT_298)
                            w_wat = np.exp(-(E_wat - E_wat.min()) / KT_298)
                            w_wat /= w_wat.sum()
                            sasa[i] = float(w_wat @ r["sasa_tot"])

                        g, b, pred_fit = fit_nonpolar_gamma_b(dG_pol, sasa, expt)
                        err = pred_fit - expt
                        rmse = float(np.sqrt(np.mean(err ** 2)))
                        mae = float(np.mean(np.abs(err)))
                        pearson = float(pearsonr(pred_fit, expt)[0])
                        spearman = float(spearmanr(pred_fit, expt).statistic)
                        amide_mae = float(np.mean(np.abs(err[classes == "Amides"])))
                        hbd_mae = float(np.mean(np.abs(err[has_hbd])))

                        # Also record standard gamma=0.0054, b=0 RMSE
                        err_std = (dG_pol + GAMMA_STD * sasa) - expt
                        rmse_std = float(np.sqrt(np.mean(err_std ** 2)))

                        grid_rows.append({
                            "gb_type": gb_type,
                            "radii_scheme": rsch,
                            "s_H_pol": sH,
                            "s_NO": sNO,
                            "s_C": sC,
                            "q_scale": qs,
                            "gamma": g,
                            "b": b,
                            "rmse_fit": rmse,
                            "mae_fit": mae,
                            "pearson_fit": pearson,
                            "spearman_fit": spearman,
                            "amide_mae_fit": amide_mae,
                            "hbd_mae_fit": hbd_mae,
                            "rmse_std": rmse_std,
                        })

    df_grid = pd.DataFrame(grid_rows).sort_values("rmse_fit").reset_index(drop=True)
    print(f"Grid search ({len(df_grid)} configs) completed in {time.perf_counter()-t_grid:.1f}s", flush=True)

    # Report top configs
    opt_hct_q1 = df_grid[(df_grid.gb_type == "HCT") & (df_grid.q_scale == 1.0)].iloc[0].to_dict()
    opt_hct_qf = df_grid[df_grid.gb_type == "HCT"].iloc[0].to_dict()
    opt_obc2_q1 = df_grid[(df_grid.gb_type == "OBC2") & (df_grid.q_scale == 1.0)].iloc[0].to_dict()
    opt_obc2_qf = df_grid[df_grid.gb_type == "OBC2"].iloc[0].to_dict()

    for label, d in [
        ("Hydration-Opt HCT (q_scale=1.0)", opt_hct_q1),
        ("Hydration-Opt HCT (q_scale free)", opt_hct_qf),
        ("Hydration-Opt OBC2 (q_scale=1.0)", opt_obc2_q1),
        ("Hydration-Opt OBC2 (q_scale free)", opt_obc2_qf),
    ]:
        print(
            f"  {label:35s}: sH={d['s_H_pol']:.2f}, sNO={d['s_NO']:.2f}, sC={d['s_C']:.2f}, q={d['q_scale']:.2f} "
            f"| gamma={d['gamma']:.5f}, b={d['b']:+.2f} | RMSE={d['rmse_fit']:.3f}, MAE={d['mae_fit']:.3f}, "
            f"r={d['pearson_fit']:.3f}, AmideMAE={d['amide_mae_fit']:.2f}, HBD_MAE={d['hbd_mae_fit']:.2f} (stdRMSE={d['rmse_std']:.2f})",
            flush=True,
        )

    # Also compute 5-fold CV for the 4 optima and add to pred_store for class breakdown
    for label, d in [
        ("HCT (Hydration-Opt, q=1.0)", opt_hct_q1),
        ("HCT (Hydration-Opt, q-scaled)", opt_hct_qf),
        ("OBC2 (Hydration-Opt, q=1.0)", opt_obc2_q1),
        ("OBC2 (Hydration-Opt, q-scaled)", opt_obc2_qf),
    ]:
        dG_pol, sasa = eval_hydration_config(
            records, d["gb_type"], d["radii_scheme"], d["s_H_pol"], d["s_NO"], d["s_C"], d["q_scale"], True
        )
        g, b, pred_fit = fit_nonpolar_gamma_b(dG_pol, sasa, expt)
        oof_cv = fit_nonpolar_5fold_cv(dG_pol, sasa, expt)
        cv5_rmse = float(np.sqrt(np.mean((oof_cv - expt) ** 2)))
        m = hydration_metrics(pred_fit, expt, classes, has_hbd)
        rows_a.append({"model": f"{label} [fit g,b]", "gamma": g, "b": b, "cv5_rmse": cv5_rmse, **m})
        pred_store[label] = pred_fit

    # Per-chemical-class error breakdown table
    class_rows = []
    uniq_classes = [
        "Alkanes", "Aromatics", "Halides", "Alcohols/Phenols", "Amines",
        "Amides", "Ethers/Esters/Ketones", "Carboxylic Acids", "Nitriles/Sulfur/Nitro",
    ]
    for mname, pred in pred_store.items():
        ok_m = np.isfinite(pred)
        for cls in uniq_classes:
            cmask = (classes == cls) & ok_m
            if not cmask.any():
                continue
            err = pred[cmask] - expt[cmask]
            class_rows.append({
                "model": mname,
                "chem_class": cls,
                "n": int(cmask.sum()),
                "rmse": float(np.sqrt(np.mean(err ** 2))),
                "mae": float(np.mean(np.abs(err))),
                "bias": float(np.mean(err)),
            })
    df_classes = pd.DataFrame(class_rows)
    df_part_a_all = pd.DataFrame(rows_a)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_part_a_all.to_csv(OUT_DIR / "hydration_baselines.csv", index=False)
    df_grid.to_csv(OUT_DIR / "hydration_grid_search.csv", index=False)
    df_classes.to_csv(OUT_DIR / "hydration_class_errors.csv", index=False)

    optima = {
        "opt_hct_q1": opt_hct_q1,
        "opt_hct_qf": opt_hct_qf,
        "opt_obc2_q1": opt_obc2_q1,
        "opt_obc2_qf": opt_obc2_qf,
        "n_aim_ok": hyd_data["n_aim_ok"],
        "n_total": hyd_data["n_total"],
    }
    return df_part_a_all, df_classes, optima


# ---------------------------------------------------------------------------
# Part C: Full Macrocycle Permeability Evaluation (N=3,444)
# ---------------------------------------------------------------------------

_PARETO_CONFIGS: List[Dict[str, Any]] = []


def _init_worker(configs: List[Dict[str, Any]]) -> None:
    global _PARETO_CONFIGS
    _PARETO_CONFIGS = configs


def _eval_macrocycle_one(args: Tuple[int, str]) -> Tuple[int, Dict[str, float]]:
    idx, ik = args
    o = pickle.load(open(f"{CLAUDE_ROOT}/ens/{ik}.pkl", "rb"))
    X_all = o["X"].astype(np.float64)
    E_gas_all = o["E_gas"].astype(np.float64)
    qm = o["qm"]
    qm_idx = np.asarray(qm["idx"], dtype=int)
    X_qm = X_all[qm_idx]
    E_qm = np.asarray(qm["E_qm"], dtype=np.float64)
    Q_qm = np.asarray(qm["q_qm"], dtype=np.float64)

    mol = Chem.AddHs(Chem.MolFromSmiles(o["smiles"]))
    N = mol.GetNumAtoms()
    Z = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int32)
    is_arom = np.array([a.GetIsAromatic() for a in mol.GetAtoms()], dtype=bool)
    bonded_to = np.zeros(N, dtype=np.int32)
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 1 and a.GetNeighbors():
            bonded_to[a.GetIdx()] = a.GetNeighbors()[0].GetAtomicNum()

    is_polar_H = (Z == 1) & np.isin(bonded_to, [7, 8])
    is_ON = np.isin(Z, [7, 8])

    props = CFF.MMFFGetMoleculeProperties(mol)
    q_mmff = (
        np.array([float(props.GetMMFFPartialCharge(i)) for i in range(N)], dtype=np.float64)
        if props is not None
        else Q_qm[0].copy()
    )
    Q_mmff_all = np.repeat(q_mmff[None, :], len(X_all), axis=0)

    # Precompute pairwise distance matrices ONCE
    D_qm = compute_dist_batch(X_qm)

    # For IMM1-GB PMF: select K=20 union of 10 lowest E_mem + 10 lowest E_wat from qm_idx
    Em_ref = o["E_mem"][qm_idx]
    Ew_ref = o["E_wat"][qm_idx]
    sel = []
    for order in (np.argsort(Em_ref), np.argsort(Ew_ref)):
        cnt = 0
        for ci in order:
            ci = int(ci)
            if ci not in sel:
                sel.append(ci)
                cnt += 1
                if cnt >= 10:
                    break
    sel_arr = np.array(sel[:20], dtype=int)

    # Precompute SASA once for those K<=20 PMF conformers (only if any config requests PMF)
    r_bondi = np.array([BONDI_RADII_A.get(int(z), 1.70) for z in Z], dtype=np.float64)
    sig_core = np.where(is_polar_H, 0.030, np.where(is_ON, 0.015, np.where((Z == 6) & is_arom, -0.010, -0.012)))
    sig_head = np.where(is_polar_H, 0.005, np.where(is_ON, 0.003, -0.006))

    sasa_pmf = None
    if any(c.get("eval_pmf", False) for c in _PARETO_CONFIGS):
        sasa_pmf = np.array([_shrake_rupley_fast(X_qm[ci], r_bondi, probe_A=1.4) for ci in sel_arr])

    # Also compute D_all if any config requests full MMFF ensemble (for cliff-champion consistency)
    need_all_mmff = any(c.get("eval_mmff_all", False) for c in _PARETO_CONFIGS)
    D_all = compute_dist_batch(X_all) if need_all_mmff else None

    out: Dict[str, float] = {}
    for cfg in _PARETO_CONFIGS:
        tag = cfg["id"]
        rad, s_vec = build_radii_and_masks(
            Z, bonded_to,
            radii_scheme=cfg["radii_scheme"],
            s_H_pol=cfg["s_H_pol"],
            s_NO=cfg["s_NO"],
            s_C_other=cfg["s_C"],
        )
        qs = cfg["q_scale"]

        # 1. AIMNet2 QM ensemble isotropic GB transfer (kT=4.0 and T=298K)
        B_qm = compute_born_radii_batch(D_qm, rad, s_vec, gb_type=cfg["gb_type"])
        w_atom_qm = compute_gb_W_batch(B_qm, D_qm, Q_qm * qs)
        W_qm_tot = w_atom_qm.sum(axis=1)
        Em_qm = E_qm + FM_MEMBRANE * W_qm_tot
        Ew_qm = E_qm + FW_WATER * W_qm_tot
        out[f"{tag}__iso_qm_kT40"] = -(_lse_free_energy(Em_qm, 4.0) - _lse_free_energy(Ew_qm, 4.0))
        out[f"{tag}__iso_qm_T300"] = -(_lse_free_energy(Em_qm, KT_298) - _lse_free_energy(Ew_qm, KT_298))

        # 2. Full-ensemble MMFF isotropic GB transfer (at kT=4.0 and T=298K)
        if cfg.get("eval_mmff_all", False):
            B_all = compute_born_radii_batch(D_all, rad, s_vec, gb_type=cfg["gb_type"])
            W_all_tot = compute_gb_W_batch(B_all, D_all, Q_mmff_all * qs).sum(axis=1)
            Em_all = E_gas_all + FM_MEMBRANE * W_all_tot
            Ew_all = E_gas_all + FW_WATER * W_all_tot
            out[f"{tag}__iso_mm_kT40"] = -(_lse_free_energy(Em_all, 4.0) - _lse_free_energy(Ew_all, 4.0))
            out[f"{tag}__iso_mm_T300"] = -(_lse_free_energy(Em_all, KT_298) - _lse_free_energy(Ew_all, KT_298))

        # 3. 3-Zone IMM1-GB Multi-Conformer PMF (at kT=4.0)
        if cfg.get("eval_pmf", False):
            Ew_sel = Ew_qm[sel_arr]
            Gz_confs = np.zeros((len(sel_arr), 9), dtype=np.float64)
            for j, ci in enumerate(sel_arr):
                Gz_confs[j] = _conformer_imm1_gb_profile(
                    X_qm[ci], w_atom_qm[ci], sasa_pmf[j], sig_core, sig_head, eps_head=15.0
                )
            E_kz = Ew_sel[:, None] + Gz_confs
            emin = E_kz.min(axis=0)
            G_pmf = emin - 4.0 * np.log(np.sum(np.exp(-(E_kz - emin[None, :]) / 4.0), axis=0))
            G_rel = G_pmf - G_pmf[-1]
            pmf_int = float(G_rel[4:8].min())
            pmf_bar = float(G_rel.max()) - min(0.0, pmf_int)
            out[f"{tag}__pmf_qm_kT40"] = -pmf_bar

    return idx, out


def load_ref73_metadata(bm: StrictBenchmark) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    sdef = pd.read_csv(SERIES_REF_DATA_DIR / "series_defs.csv")
    assert (bm.df["InchiKey"].values == sdef["InchiKey"].values).all(), "series_defs InchiKey alignment error"
    sdef["exo"] = sdef["HA"].values - sdef["ring"].values
    y_all = bm.y
    vc = sdef["B_ring_walk_with_substituent_sites"].value_counts()
    ref_records = []
    for g, cnt in vc.items():
        if cnt < 10 or g == "NONE":
            continue
        sub = sdef[sdef["B_ring_walk_with_substituent_sites"] == g]
        min_exo = sub["exo"].min()
        ref_mask = sub["exo"] == min_exo
        if int((~ref_mask).sum()) < 5:
            continue
        ref_idx = sub[ref_mask].index.values
        ref_records.append({
            "series": g,
            "y_ref": float(np.mean(y_all[ref_idx])),
            "ref_idx": ref_idx,
        })
    return sdef, ref_records


def eval_ref73_metrics(score: np.ndarray, y_all: np.ndarray, ref_records: List[Dict[str, Any]]) -> Tuple[float, float]:
    y_ref = np.array([r["y_ref"] for r in ref_records], dtype=np.float64)
    p_ref = np.array([float(np.mean(score[r["ref_idx"]])) for r in ref_records], dtype=np.float64)
    ok = np.isfinite(p_ref) & np.isfinite(y_ref)
    rho = float(spearmanr(p_ref[ok], y_ref[ok]).statistic)
    # Quantile-map onto y_all for quadrant accuracy at Log Peff = -6.0
    ranks = pd.Series(score).rank(method="average").values
    qs = (ranks - 1.0) / max(len(ranks) - 1.0, 1.0)
    score_q = np.quantile(y_all, np.clip(qs, 0.0, 1.0))
    p_ref_q = np.array([float(np.mean(score_q[r["ref_idx"]])) for r in ref_records], dtype=np.float64)
    quad = float(np.mean((p_ref_q >= -6.0) == (y_ref >= -6.0)) * 100.0)
    return rho, quad


def run_part_c(
    hyd_data: Dict[str, Any],
    optima: Dict[str, Any],
    n_workers: int = 8,
    n_boot: int = 2000,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    records = hyd_data["records"]
    expt = np.array([r["expt"] for r in records], dtype=np.float64)
    classes = np.array([r["chem_class"] for r in records])
    has_hbd = np.array([r["has_hbd"] for r in records], dtype=bool)
    aim_mask = np.array([r["aim_ok"] for r in records], dtype=bool)

    oh1 = optima["opt_hct_q1"]
    ohf = optima["opt_hct_qf"]
    oo1 = optima["opt_obc2_q1"]
    oof = optima["opt_obc2_qf"]

    # Build 12 models spanning the Pareto frontier from Membrane-Optimal to Hydration-Optimal
    configs = [
        {"id": "OBC2_100", "label": "OBC2 (mbondi2, 1.00/1.00)", "gb_type": "OBC2", "radii_scheme": "mbondi2",
         "s_H_pol": 1.00, "s_NO": 1.00, "s_C": 1.00, "q_scale": 1.00, "eval_pmf": True, "eval_mmff_all": True},
        {"id": "OBC2_HydOpt_q1", "label": f"OBC2 Hyd-Opt q=1.0 ({oo1['s_H_pol']:.2f}/{oo1['s_NO']:.2f}/{oo1['s_C']:.2f})",
         "gb_type": "OBC2", "radii_scheme": "mbondi2", "s_H_pol": oo1["s_H_pol"], "s_NO": oo1["s_NO"], "s_C": oo1["s_C"],
         "q_scale": 1.00, "eval_pmf": True, "eval_mmff_all": True},
        {"id": "OBC2_HydOpt_qf", "label": f"OBC2 Hyd-Opt q={oof['q_scale']:.2f} ({oof['s_H_pol']:.2f}/{oof['s_NO']:.2f}/{oof['s_C']:.2f})",
         "gb_type": "OBC2", "radii_scheme": "mbondi2", "s_H_pol": oof["s_H_pol"], "s_NO": oof["s_NO"], "s_C": oof["s_C"],
         "q_scale": oof["q_scale"], "eval_pmf": True, "eval_mmff_all": True},
        {"id": "HCT_asym1", "label": "HCT_asym1 (0.72 H_pol / 0.88 N,O)", "gb_type": "HCT", "radii_scheme": "mbondi",
         "s_H_pol": 0.72, "s_NO": 0.88, "s_C": 1.00, "q_scale": 1.00, "eval_pmf": True, "eval_mmff_all": True},
        {"id": "HCT_085", "label": "IMM1-GB Current Radii (0.85/0.85)", "gb_type": "HCT", "radii_scheme": "mbondi",
         "s_H_pol": 0.85, "s_NO": 0.85, "s_C": 1.00, "q_scale": 1.00, "eval_pmf": True, "eval_mmff_all": True},
        {"id": "HCT_090", "label": "HCT (mbondi, 0.90/0.90)", "gb_type": "HCT", "radii_scheme": "mbondi",
         "s_H_pol": 0.90, "s_NO": 0.90, "s_C": 1.00, "q_scale": 1.00, "eval_pmf": True, "eval_mmff_all": True},
        {"id": "HCT_095", "label": "HCT (mbondi, 0.95/0.95)", "gb_type": "HCT", "radii_scheme": "mbondi",
         "s_H_pol": 0.95, "s_NO": 0.95, "s_C": 1.00, "q_scale": 1.00, "eval_pmf": True, "eval_mmff_all": True},
        {"id": "HCT_100", "label": "HCT (mbondi, 1.00/1.00)", "gb_type": "HCT", "radii_scheme": "mbondi",
         "s_H_pol": 1.00, "s_NO": 1.00, "s_C": 1.00, "q_scale": 1.00, "eval_pmf": True, "eval_mmff_all": True},
        {"id": "HCT_105", "label": "HCT (mbondi, 1.05/1.05)", "gb_type": "HCT", "radii_scheme": "mbondi",
         "s_H_pol": 1.05, "s_NO": 1.05, "s_C": 1.00, "q_scale": 1.00, "eval_pmf": True, "eval_mmff_all": True},
        {"id": "HCT_HydOpt_q1", "label": f"HCT Hyd-Opt q=1.0 ({oh1['s_H_pol']:.2f}/{oh1['s_NO']:.2f}/{oh1['s_C']:.2f})",
         "gb_type": "HCT", "radii_scheme": "mbondi", "s_H_pol": oh1["s_H_pol"], "s_NO": oh1["s_NO"], "s_C": oh1["s_C"],
         "q_scale": 1.00, "eval_pmf": True, "eval_mmff_all": True},
        {"id": "HCT_HydOpt_qf", "label": f"HCT Hyd-Opt q={ohf['q_scale']:.2f} ({ohf['s_H_pol']:.2f}/{ohf['s_NO']:.2f}/{ohf['s_C']:.2f})",
         "gb_type": "HCT", "radii_scheme": "mbondi", "s_H_pol": ohf["s_H_pol"], "s_NO": ohf["s_NO"], "s_C": ohf["s_C"],
         "q_scale": ohf["q_scale"], "eval_pmf": True, "eval_mmff_all": True},
    ]

    # Deduplicate configs if two optimal configs coincide
    seen_sigs = set()
    unique_configs = []
    for c in configs:
        sig = (c["gb_type"], c["radii_scheme"], round(c["s_H_pol"], 3), round(c["s_NO"], 3), round(c["s_C"], 3), round(c["q_scale"], 3))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        unique_configs.append(c)
    configs = unique_configs

    # Compute exact hydration metrics for every Pareto config first
    hyd_stats: Dict[str, Dict[str, float]] = {}
    for c in configs:
        dG_pol, sasa = eval_hydration_config(
            records, c["gb_type"], c["radii_scheme"], c["s_H_pol"], c["s_NO"], c["s_C"], c["q_scale"], True
        )
        g, b, pred_fit = fit_nonpolar_gamma_b(dG_pol, sasa, expt)
        oof_cv = fit_nonpolar_5fold_cv(dG_pol, sasa, expt)
        pred_std = dG_pol + GAMMA_STD * sasa
        m_fit = hydration_metrics(pred_fit, expt, classes, has_hbd)
        m_std = hydration_metrics(pred_std, expt, classes, has_hbd)
        hyd_stats[c["id"]] = {
            "hyd_gamma": g,
            "hyd_b": b,
            "hyd_rmse_fit": m_fit["rmse"],
            "hyd_cv5_rmse": float(np.sqrt(np.mean((oof_cv - expt) ** 2))),
            "hyd_mae_fit": m_fit["mae"],
            "hyd_pearson_fit": m_fit["pearson_r"],
            "hyd_spearman_fit": m_fit["spearman_rho"],
            "hyd_amide_mae_fit": m_fit["amide_mae"],
            "hyd_hbd_mae_fit": m_fit["hbd_mae"],
            "hyd_rmse_std": m_std["rmse"],
            "hyd_mae_std": m_std["mae"],
            "hyd_bias_std": m_std["bias"],
            "hyd_amide_mae_std": m_std["amide_mae"],
        }

    # Evaluate on N=3,444 macrocycles
    print(f"\n=== PART C: EVALUATING {len(configs)} PARETO CONFIGS ON N=3,444 MACROCYCLES ({n_workers} workers) ===", flush=True)
    bm = StrictBenchmark(n_boot=n_boot, seed=0)
    _, ref73 = load_ref73_metadata(bm)
    iks = list(bm.inchikeys)
    n_mac = len(iks)

    t0 = time.perf_counter()
    score_cols: Dict[str, np.ndarray] = {}
    done = 0
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(configs,)) as ex:
        for idx, out in ex.map(_eval_macrocycle_one, enumerate(iks), chunksize=16):
            if not score_cols:
                for k in out:
                    score_cols[k] = np.empty(n_mac, dtype=np.float64)
            for k, v in out.items():
                score_cols[k][idx] = v
            done += 1
            if done % 500 == 0 or done == n_mac:
                el = time.perf_counter() - t0
                print(f"  {done}/{n_mac} ({el:.1f}s, {el/done*1000:.1f} ms/mol)", flush=True)

    np.savez_compressed(OUT_DIR / "macrocycle_3444_scores.npz", **score_cols)

    # Evaluate all variants on StrictBenchmark + 73 ref compounds
    pareto_rows = []

    def _add_eval(cfg_id: str, label: str, mode_name: str, score_key: str, cfg: Dict[str, Any]):
        s = score_cols[score_key]
        r = bm.evaluate(f"{label} [{mode_name}]", s, is_calibrated=False)
        r73, q73 = eval_ref73_metrics(s, bm.y, ref73)
        hs = hyd_stats[cfg_id]
        pareto_rows.append({
            "config_id": cfg_id,
            "label": label,
            "mode": mode_name,
            "gb_type": cfg["gb_type"],
            "radii_scheme": cfg["radii_scheme"],
            "s_H_pol": cfg["s_H_pol"],
            "s_NO": cfg["s_NO"],
            "s_C": cfg["s_C"],
            "q_scale": cfg["q_scale"],
            "rho_all": r["rho_all"],
            "ci_all_lo": r["ci_all_lo"],
            "ci_all_hi": r["ci_all_hi"],
            "rho_fold_mean": r["rho_fold_mean"],
            "rho_nrz": r["rho_nrz"],
            "partial_all": r["partial_all"],
            "partial_nrz": r["partial_nrz"],
            "cliff_conf_acc": r["cliff_conformational_acc"],
            "cliff_all_acc": r["cliff_all_acc"],
            "ref73_rho": r73,
            "ref73_quad_pct": q73,
            "d_all_vs_HCT_mbondi": r.get("d_all_vs_HCT_mbondi", np.nan),
            "d_all_ci_lo_HCT_mbondi": r.get("d_all_ci_HCT_mbondi", [np.nan, np.nan])[0],
            "d_all_ci_hi_HCT_mbondi": r.get("d_all_ci_HCT_mbondi", [np.nan, np.nan])[1],
            "p_gt0_vs_HCT_mbondi": r.get("p_gt0_all_HCT_mbondi", np.nan),
            **hs,
        })

    for c in configs:
        cid = c["id"]
        lbl = c["label"]
        _add_eval(cid, lbl, "Iso_QM_kT40", f"{cid}__iso_qm_kT40", c)
        _add_eval(cid, lbl, "Iso_QM_T300", f"{cid}__iso_qm_T300", c)
        if c.get("eval_mmff_all", False):
            _add_eval(cid, lbl, "Iso_MMFF_kT40", f"{cid}__iso_mm_kT40", c)
            _add_eval(cid, lbl, "Iso_MMFF_T300", f"{cid}__iso_mm_T300", c)
        if c.get("eval_pmf", False):
            _add_eval(cid, lbl, "IMM1_PMF_QM_kT40", f"{cid}__pmf_qm_kT40", c)

    df_pareto = pd.DataFrame(pareto_rows)
    df_pareto.to_csv(OUT_DIR / "hydration_vs_permeability_pareto.csv", index=False)

    print("\n=== PARETO FRONTIER: ISOTROPIC QM (kT=4.0) ===", flush=True)
    sub_iso = df_pareto[df_pareto["mode"] == "Iso_QM_kT40"]
    for _, r in sub_iso.iterrows():
        print(
            f"  {r['label']:42s} | hydRMSE={r['hyd_rmse_fit']:.2f} (Amide={r['hyd_amide_mae_fit']:.2f}) "
            f"| all={r['rho_all']:.3f} | mF={r['rho_fold_mean']:.3f} | NRz={r['rho_nrz']:.3f} "
            f"| pAll={r['partial_all']:.3f} | clf={r['cliff_conf_acc']:.3f} | ref73={r['ref73_rho']:.3f}",
            flush=True,
        )

    print("\n=== PARETO FRONTIER: ISOTROPIC MMFF (kT=4.0, Full Ensemble) ===", flush=True)
    sub_mm = df_pareto[df_pareto["mode"] == "Iso_MMFF_kT40"]
    for _, r in sub_mm.iterrows():
        print(
            f"  {r['label']:42s} | hydRMSE={r['hyd_rmse_fit']:.2f} (Amide={r['hyd_amide_mae_fit']:.2f}) "
            f"| all={r['rho_all']:.3f} | mF={r['rho_fold_mean']:.3f} | NRz={r['rho_nrz']:.3f} "
            f"| pAll={r['partial_all']:.3f} | clf={r['cliff_conf_acc']:.3f} | ref73={r['ref73_rho']:.3f}",
            flush=True,
        )

    print("\n=== CRITICAL HYPOTHESIS TEST: 3-ZONE IMM1-GB PMF (QM, kT=4.0) ===", flush=True)
    sub_pmf = df_pareto[df_pareto["mode"] == "IMM1_PMF_QM_kT40"]
    for _, r in sub_pmf.iterrows():
        print(
            f"  {r['label']:42s} | hydRMSE={r['hyd_rmse_fit']:.2f} (Amide={r['hyd_amide_mae_fit']:.2f}) "
            f"| all={r['rho_all']:.3f} | mF={r['rho_fold_mean']:.3f} | NRz={r['rho_nrz']:.3f} "
            f"| pAll={r['partial_all']:.3f} | clf={r['cliff_conf_acc']:.3f} | ref73={r['ref73_rho']:.3f}",
            flush=True,
        )

    # Also evaluate Claude's reference baselines in StrictBenchmark for direct comparison
    ref_summary = {}
    for ref_key in ("baseline_OBC2", "HCT_mbondi", "strict_qmgnn"):
        rr = bm.evaluate(ref_key, bm.refs[ref_key], is_calibrated=(ref_key == "strict_qmgnn"))
        r73, q73 = eval_ref73_metrics(bm.refs[ref_key], bm.y, ref73)
        rr["ref73_rho"] = r73
        rr["ref73_quad_pct"] = q73
        ref_summary[ref_key] = rr

    return df_pareto, {"configs": configs, "ref_summary": ref_summary}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["hydration", "all"], default="all")
    parser.add_argument("--force-hyd", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hyd_data = featurize_hydration_dataset(force_recompute=args.force_hyd)
    df_part_a, df_classes, optima = run_part_ab(hyd_data)

    if args.stage == "hydration":
        return

    df_pareto, extra = run_part_c(hyd_data, optima, n_workers=args.workers, n_boot=args.n_boot)

    summary = {
        "n_hydration": hyd_data["n_total"],
        "n_aimnet2_exact": hyd_data["n_aim_ok"],
        "n_mmff_exact": hyd_data["n_mmff_ok"],
        "part_b_optima": optima,
        "claude_reference_metrics": extra["ref_summary"],
        "part_a_baselines": df_part_a.to_dict(orient="records"),
        "pareto_frontier": df_pareto.to_dict(orient="records"),
    }
    with open(OUT_DIR / "hydration_study_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved complete outputs to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
