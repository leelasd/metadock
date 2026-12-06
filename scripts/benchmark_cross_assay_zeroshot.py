#!/usr/bin/env python3
"""Zero-Shot Cross-Assay Generalization Benchmark (PAMPA N=3,444 -> Caco-2 & MDCK N=757).

Evaluates all PAMPA-only 3D permeability methods (Zero-Fit 3D Physics, Calibrated 3D Physics,
Pure 3D-ML SVR & GeoGNN, PhysRes-3D-GeoGNN-v2-SWA, and 3D Physics+ML Combos) plus 2D and
OBC2 baselines on Caco-2 and MDCK cellular permeability — with ZERO Caco-2 or MDCK training
labels ever seen by any model, scaler, or calibration parameter.

Outputs:
  - scratch/cross_assay/cross_assay_results.json
  - scratch/cross_assay/cross_assay_predictions.csv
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
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, ChemicalForceFields as CFF, Descriptors, rdFreeSASA, rdMolDescriptors
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scratch" / "hc" / "track_gnn3d"))
sys.path.insert(0, "/Users/leelasdodda/Codes/macrcycle-preds_gb")

import gbcore as G
from openmm_dock.permeability.imm1_gb_physics import compute_imm1_gb_pmf_ensemble
from openmm_dock.permeability.qm_gnn_features import AIMNET2_SUPPORTED_Z, AIMNet2TorchWrapper
from train_fast_mps_3dgnn import FastFactorized3DGNN, censored_rank_loss

# ---------------------------------------------------------------------------
# Paths & Physical Constants (matching build_graph_cache.py & v5 physics)
# ---------------------------------------------------------------------------
EXT_DATA_DIR = Path("/Users/leelasdodda/.gemini/antigravity-cli/brain/654fdf4a-4f90-4212-8edb-29278e296b11/scratch/permeability_data")
PAMPA_CSV = Path("/Users/leelasdodda/Codes/macrcycle-preds/consolidated/results_tables/clean.csv")
PAMPA_GRAPHS = REPO_ROOT / "scratch" / "hc" / "track_gnn3d" / "3d_graphs_3444.pt"
PAMPA_V5_CSV = REPO_ROOT / "scratch" / "hc" / "track_phys3d" / "phys3d_pmf_v5_3444.csv"
PAMPA_V3_CSV = REPO_ROOT / "scratch" / "hc" / "track_phys3d" / "phys3d_v3_3444.csv"
PAMPA_V2_CSV = REPO_ROOT / "scratch" / "hc" / "physics_v2_3444.csv"
AIMNET2_JPT = REPO_ROOT / "scratch" / "qm_models" / "aimnet2_wb97m_0.jpt"

OUT_DIR = REPO_ROOT / "scratch" / "cross_assay"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CONF_CACHE_PKL = OUT_DIR / "ext_ensembles_757.pkl"
QM_CACHE_PKL = OUT_DIR / "ext_aimnet2_757.pkl"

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

# Strictly-3D feature columns shared identically between PAMPA 3,444 and Caco-2/MDCK 757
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


# ---------------------------------------------------------------------------
# 1. Physics & Graph Helpers (100% matching build_graph_cache.py & v5/v3/v2)
# ---------------------------------------------------------------------------
def _hct_born(X: np.ndarray, r: np.ndarray, s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    diff = X[:, None, :] - X[None, :, :]
    D = np.sqrt(np.sum(diff * diff, axis=-1))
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
    invB = np.clip(1.0 / orad - I, 1.0 / 50.0, 1.0 / np.maximum(orad, 0.20))
    return 1.0 / invB, D


def _gb_atom_W(B: np.ndarray, D: np.ndarray, q: np.ndarray) -> np.ndarray:
    BB = B[:, None] * B[None, :]
    fGB = np.sqrt(D * D + BB * np.exp(-D * D / (4.0 * BB)))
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
# 2. Conformer Ensemble Generation for 757 External Macrocycles
# ---------------------------------------------------------------------------
def _embed_and_minimize_one(args: Tuple[int, str]) -> Tuple[int, Dict[str, Any]]:
    idx, smi = args
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    N = mol.GetNumAtoms()

    # ETKDGv3 target 14 conformers (in 12-16), RMSD prune 0.5 A, with incremental timeout
    work = Chem.Mol(mol)
    work.RemoveAllConformers()
    t0 = time.perf_counter()
    for b in range(4):
        if work.GetNumConformers() >= 14 or (time.perf_counter() - t0) > 25.0:
            break
        needed = 14 - work.GetNumConformers()
        cur = min(4, needed)
        staged = Chem.Mol(work)
        params = AllChem.ETKDGv3()
        params.useMacrocycleTorsions = True
        params.useRandomCoords = True
        params.pruneRmsThresh = 0.5
        params.randomSeed = 42 + b * 9973
        params.numThreads = 1
        params.clearConfs = (work.GetNumConformers() == 0)
        params.timeout = 10
        cids = list(AllChem.EmbedMultipleConfs(staged, numConfs=cur, params=params))
        if staged.GetNumConformers() > work.GetNumConformers() and all(c >= 0 for c in cids):
            work = staged
        elif work.GetNumConformers() > 0:
            break
        else:
            # Fallback without pruning / macrocycle torsions
            fb = AllChem.ETKDGv3()
            fb.useMacrocycleTorsions = False
            fb.useRandomCoords = True
            fb.pruneRmsThresh = -1.0
            fb.randomSeed = 1042 + b
            fb.numThreads = 1
            fb.clearConfs = True
            fb.timeout = 15
            AllChem.EmbedMultipleConfs(staged, numConfs=4, params=fb)
            if staged.GetNumConformers() > 0:
                work = staged
            break

    if work.GetNumConformers() == 0:
        # Last-resort 2D->3D coordinates
        AllChem.Compute2DCoords(work)

    # MMFF94s minimization (graceful fallback to UFF)
    mmff_ok = True
    mp = CFF.MMFFGetMoleculeProperties(work, mmffVariant="MMFF94s")
    if mp is not None:
        res = AllChem.MMFFOptimizeMoleculeConfs(work, numThreads=1, maxIters=200, mmffVariant="MMFF94s")
        energies = np.array([float(r[1]) if (r[0] >= 0 and math.isfinite(r[1])) else 1e9 for r in res], dtype=np.float64)
        if not np.any(energies < 1e8):
            mmff_ok = False
    else:
        mmff_ok = False

    if not mmff_ok:
        try:
            res_u = AllChem.UFFOptimizeMoleculeConfs(work, numThreads=1, maxIters=200)
            energies = np.array([float(r[1]) if (r[0] >= 0 and math.isfinite(r[1])) else 1e9 for r in res_u], dtype=np.float64)
        except Exception:
            energies = np.zeros(work.GetNumConformers(), dtype=np.float64)

    # Keep top 10 lowest-energy conformers
    order = np.argsort(energies)[:10]
    coords_top = np.array(
        [np.array(work.GetConformer(int(cid)).GetPositions(), dtype=np.float32) for cid in order],
        dtype=np.float32,
    )
    e_gas_top = energies[order].astype(np.float64)
    if np.all(e_gas_top > 1e8):
        e_gas_top = np.zeros_like(e_gas_top)

    # Partial charges: MMFF94s fallback to Gasteiger
    if mp is not None:
        q_mmff = np.array([float(mp.GetMMFFPartialCharge(i)) for i in range(N)], dtype=np.float64)
        charge_mode = "mmff"
    else:
        charge_mode = "gasteiger"
        m_g = Chem.Mol(work)
        AllChem.ComputeGasteigerCharges(m_g)
        q_mmff = np.array(
            [
                float(a.GetProp("_GasteigerCharge")) if (a.HasProp("_GasteigerCharge") and math.isfinite(float(a.GetProp("_GasteigerCharge")))) else float(a.GetFormalCharge())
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
# 3. Unified External Physics + 2D/OBC2 Baselines + Exact 3D-GeoGNN Graph Builder
# ---------------------------------------------------------------------------
def _featurize_ext_one(args: Tuple[int, Dict[str, Any], Dict[str, Any]]) -> Tuple[int, Dict[str, Any]]:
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
    is_O = Z == 8
    is_ON = np.isin(Z, [7, 8])
    is_polar = is_ON | is_polar_H
    is_apolar = ~is_polar
    is_hal = np.isin(Z, [9, 17, 35, 53])
    acceptors = [i for i in range(N) if is_ON[i]]

    # 2D Baselines
    tpsa_2d = float(rdMolDescriptors.CalcTPSA(mol_2d))
    clogp_2d = float(Descriptors.MolLogP(mol_2d))

    # --- Exact zero-fit 3D physics via openmm_dock/permeability/imm1_gb_physics.py ---
    imm1_res = compute_imm1_gb_pmf_ensemble(
        mol=mol,
        coords_A=X_all,
        energies_gas_kcal=E_gas,
        charges=q_mmff,
        qm_charges=Q_qm,
        qm_energies_kcal=E_qm,
        kT_eff=4.0,
        max_pmf_confs=20,
    )

    # --- Exact OBC2 (300K) & min 3D-PSA (matching macrcycle-preds_gb) ---
    rad_obc = G.radii_set(Z, bonded_to, "bondi")
    scl_obc = np.array([G.SCL.get(int(z), 0.8) for z in Z], dtype=np.float64)
    B_obc, r_obc = G.born_radii(X_all, rad_obc, scl_obc, "OBC2")
    W_obc = G.W_polar(q_mmff, B_obc, r_obc)
    obc2_300k = -(_lse_fe(E_gas + FM * W_obc, KT_298) - _lse_fe(E_gas + FW * W_obc, KT_298))

    sym_list = [a.GetSymbol() for a in mol.GetAtoms()]
    polar_sasa_mask = np.zeros(N, dtype=bool)
    for a in mol.GetAtoms():
        i = a.GetIdx()
        if sym_list[i] in ("N", "O") or abs(q_mmff[i]) > 0.6:
            polar_sasa_mask[i] = True
        elif sym_list[i] == "H" and sym_list[a.GetNeighbors()[0].GetIdx()] in ("N", "O"):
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

    # --- Shared radii & single-pass Born/SASA across K conformers (feeds BOTH v5/v3/v2 SVR features & 3D-GeoGNN!) ---
    r_bondi = np.array([BONDI.get(int(z), 1.70) for z in Z], dtype=np.float64)
    r_mbondi = r_bondi.copy()
    for i in range(N):
        if Z[i] == 1:
            b = bonded_to[i]
            r_mbondi[i] = 1.30 if b in (6, 7) else (0.80 if b in (8, 16) else 1.20)
    s_vec = np.array([SCL.get(int(z), 0.80) for z in Z], dtype=np.float64)
    r_p85 = r_mbondi.copy(); r_p85[is_polar] *= 0.85
    r_asym = r_mbondi.copy(); r_asym[is_polar_H] *= 0.72; r_asym[is_ON] *= 0.88

    sig_core_np = np.where(is_polar_H, 0.030, np.where(is_ON, 0.015, np.where((Z == 6) & is_arom, -0.010, -0.012)))
    sig_head_np = np.where(is_polar_H, 0.005, np.where(is_ON, 0.003, -0.006))
    d_inv_core = (1.0 / 2.0) - (1.0 / 78.5)
    d_inv_head15 = (1.0 / 15.0) - (1.0 / 78.5)

    B85_all = np.zeros((K, N), dtype=np.float64)
    D_all = np.zeros((K, N, N), dtype=np.float64)
    W_atom_p85_qm = np.zeros((K, N), dtype=np.float64)
    W_p85_qm = np.zeros(K, dtype=np.float64)
    W_p85_mm = np.zeros(K, dtype=np.float64)
    W_asym_mm = np.zeros(K, dtype=np.float64)
    W_asym_qm = np.zeros(K, dtype=np.float64)
    W_hct_mm = np.zeros(K, dtype=np.float64)
    sasa_64_all = np.zeros((K, N), dtype=np.float64)

    Gz_q = np.zeros((3, K, len(Z_GRID)), dtype=np.float64)  # v5_qm_np, v5_qm_hbd25, v5_qm_hbd50
    Gz_m = np.zeros((2, K, len(Z_GRID)), dtype=np.float64)  # v5_mm36_asym, v5_mm36_asym_hbd25
    Ew_qm_p85 = np.zeros(K, dtype=np.float64)
    Ew_mm_asym = np.zeros(K, dtype=np.float64)

    hbd_max = np.zeros(K, dtype=np.float64)
    hbd_l2 = np.zeros(K, dtype=np.float64)
    hbd_sum = np.zeros(K, dtype=np.float64)
    hba_max = np.zeros(K, dtype=np.float64)

    for k in range(K):
        coords_k = X_all[k]
        qc = Q_qm[k]
        B85, D_k = _hct_born(coords_k, r_p85, s_vec)
        Bas, _ = _hct_born(coords_k, r_asym, s_vec)
        Bm, _ = _hct_born(coords_k, r_mbondi, s_vec)
        sasa_c = _shrake_rupley_64(coords_k, D_k, r_bondi, probe=1.4)

        wa_85_q = _gb_atom_W(B85, D_k, qc)
        wa_85_m = _gb_atom_W(B85, D_k, q_mmff)
        wa_as_m = _gb_atom_W(Bas, D_k, q_mmff)
        wa_as_q = _gb_atom_W(Bas, D_k, qc)
        wa_mb_m = _gb_atom_W(Bm, D_k, q_mmff)

        B85_all[k] = B85
        D_all[k] = D_k
        W_atom_p85_qm[k] = wa_85_q
        W_p85_qm[k] = float(wa_85_q.sum())
        W_p85_mm[k] = float(wa_85_m.sum())
        W_asym_mm[k] = float(wa_as_m.sum())
        W_asym_qm[k] = float(wa_as_q.sum())
        W_hct_mm[k] = float(wa_mb_m.sum())
        sasa_64_all[k] = sasa_c

        Ew_qm_p85[k] = E_qm[k] + FW * W_p85_qm[k]
        Ew_mm_asym[k] = E_gas[k] + FW * W_asym_mm[k]

        hbd_pen_q = np.where(is_polar_H, (qc * qc) / B85, 0.0)
        ec0_q = -d_inv_core * wa_85_q + sasa_c * sig_core_np
        eh0_q = -d_inv_head15 * wa_85_q + sasa_c * sig_head_np
        Gz_q[:, k, :] = _conf_Gz_multi(
            coords_k,
            np.column_stack([ec0_q, ec0_q + 25.0 * hbd_pen_q, ec0_q + 50.0 * hbd_pen_q]),
            np.column_stack([eh0_q, eh0_q + 4.0 * hbd_pen_q, eh0_q + 8.0 * hbd_pen_q]),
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

    # Assemble exact SVR 35 features (matching phys3d_pmf_v5 + phys3d_v3 + physics_v2)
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
    wm4 = np.exp(-(Em_q - Em_q.min()) / 4.0); wm4 /= wm4.sum()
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
    wm25_v2 = np.exp(-(Em_hct[sel_v2_arr] - Em_hct[sel_v2_arr].min()) / 2.5); wm25_v2 /= wm25_v2.sum()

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

    # Exact K=8 selection from build_graph_cache.py, then slice [0, 1, 4, 5] (fallback cleanly if K < 8)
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

    if len(sel_arr) >= 6:
        slots_4 = [0, 1, 4, 5]
    else:
        slots_4 = list(range(len(sel_arr)))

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
        "imm1_pmf_bar": float(imm1_res.pmf_barrier_kT40),
        "imm1_hct_asym1": float(imm1_res.hct_asym1_dG_kT40),
        "imm1_hbd_max": float(imm1_res.hbd_q2B_max_min),
        "obc2_300k": float(obc2_300k),
        "neg_tpsa_2d": -tpsa_2d,
        "neg_psa_3d_min": float(neg_psa_3d_min),
        "clogp_2d": clogp_2d,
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
# 4. PAMPA-Only Full Training of GeoGNN_v2_SWA Models on MPS
# ---------------------------------------------------------------------------
def _load_pampa_k4_tensors():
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


def train_full_pampa_geognn_swa(
    data: Dict[str, torch.Tensor],
    df_pampa: pd.DataFrame,
    y_anchor: Optional[np.ndarray],
    mode_name: str,
    seeds: Tuple[int, ...] = (0, 1),
    epochs: int = 24,
    swa_last: int = 6,
    bs: int = 48,
    lr: float = 9e-4,
    wd: float = 1.2e-3,
    bal_alpha: float = 0.15,
    rank_w: float = 0.12,
    res_scale: float = 1.0,
) -> Dict[str, Any]:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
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

    # Global PAMPA-only normalization stats
    v_atoms = X_node_raw[:, 0][atom_mask_raw]
    n_mean = v_atoms.mean(dim=0, keepdim=True)
    n_std = v_atoms.std(dim=0, keepdim=True).clamp(min=1e-4)
    cf_v = cf_raw[cm_raw]
    cf_mean = cf_v.mean(dim=0, keepdim=True)
    cf_std = cf_v.std(dim=0, keepdim=True).clamp(min=1e-4)

    if y_anchor is not None:
        target = (y_all - y_anchor.astype(np.float32)).astype(np.float32)
    else:
        target = y_all

    sc_cnt = pd.Series(scaf).value_counts().to_dict()
    sw = np.array([1.0 / (sc_cnt[s] ** bal_alpha) for s in scaf], dtype=np.float32)
    sw = sw / sw.mean()

    state_dicts: List[Dict[str, torch.Tensor]] = []
    t0 = time.perf_counter()

    for sd in seeds:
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
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

        rng = np.random.default_rng(sd * 100 + 7)
        swa_acc: Optional[Dict[str, torch.Tensor]] = None
        swa_cnt = 0

        for ep in range(epochs):
            model.train()
            noise_len = n_atoms_all + rng.uniform(-12, 12, size=n)
            order = np.argsort(noise_len)
            batches = [order[b0 : b0 + bs] for b0 in range(0, n, bs)]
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
                    pred, yb, fb if y_anchor is None else torch.zeros_like(fb), wb, rank_weight=rank_w
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
            sched.step()

            if ep >= epochs - swa_last:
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
        f"  Trained {mode_name} (PAMPA N={n}, seeds={seeds}, epochs={epochs}, swa={swa_last}, dev={device}) "
        f"in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return {
        "state_dicts": state_dicts,
        "n_mean": n_mean,
        "n_std": n_std,
        "cf_mean": cf_mean,
        "cf_std": cf_std,
        "res_scale": res_scale,
        "device": device,
    }


def predict_geognn_bundle(bundle: Dict[str, Any], graphs: List[Dict[str, np.ndarray]], bs: int = 48) -> np.ndarray:
    device = bundle["device"]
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

    preds_all = np.zeros((len(models), B), dtype=np.float64)
    with torch.no_grad():
        for b0 in range(0, B, bs):
            sub = graphs[b0 : b0 + bs]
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
                preds_all[mi, b0 : b0 + b_sz] = m(t_xn, t_cr, t_am, t_bm, t_t4, t_cf, t_cm, coord_noise=0.0).cpu().numpy()

    return bundle["res_scale"] * preds_all.mean(axis=0)


# ---------------------------------------------------------------------------
# 5. Evaluation Harness (1,000-Bootstrap CIs, Pearson, ROC-AUC, RMSE, Shift)
# ---------------------------------------------------------------------------
def eval_cohort(
    y: np.ndarray,
    preds_dict: Dict[str, Tuple[np.ndarray, bool]],
    n_boot: int = 1000,
    seed: int = 0,
) -> Dict[str, Any]:
    n = len(y)
    rng = np.random.default_rng(seed)
    boot_idx = [rng.integers(0, n, n) for _ in range(n_boot)]
    y_bin = (y >= -5.5).astype(int)
    has_both_classes = (y_bin.sum() > 0) and (y_bin.sum() < n)

    out: Dict[str, Any] = {
        "n": int(n),
        "n_pos_ge_neg55": int(y_bin.sum()),
        "y_mean": float(np.mean(y)),
        "y_sd": float(np.std(y)),
        "models": {},
    }
    for m_name, (s, is_cal) in preds_dict.items():
        s = np.asarray(s, dtype=np.float64)
        ok = np.isfinite(s) & np.isfinite(y)
        so, yo = s[ok], y[ok]
        if len(so) < 5 or np.std(so) < 1e-12 or np.std(yo) < 1e-12:
            out["models"][m_name] = {
                "rho": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"),
                "pearson_r": float("nan"), "roc_auc": float("nan"),
                "rmse": float("nan"), "mean_shift": float("nan"), "is_calibrated": is_cal,
            }
            continue

        rho = float(spearmanr(so, yo).statistic)
        pr = float(pearsonr(so, yo)[0])
        yb_o = (yo >= -5.5).astype(int)
        if has_both_classes and yb_o.sum() > 0 and yb_o.sum() < len(yb_o):
            auc = float(roc_auc_score(yb_o, so))
        else:
            auc = float("nan")

        rhos_b = np.empty(n_boot, dtype=np.float64)
        for bi, idx_b in enumerate(boot_idx):
            sb, yb = s[idx_b], y[idx_b]
            okb = np.isfinite(sb) & np.isfinite(yb)
            if okb.sum() >= 5 and np.std(sb[okb]) > 1e-12 and np.std(yb[okb]) > 1e-12:
                rhos_b[bi] = spearmanr(sb[okb], yb[okb]).statistic
            else:
                rhos_b[bi] = np.nan
        ci_lo, ci_hi = np.nanpercentile(rhos_b, [2.5, 97.5])

        if is_cal:
            err = so - yo
            rmse = float(np.sqrt(np.mean(err ** 2)))
            shift = float(np.mean(err))
        else:
            rmse = None
            shift = None

        out["models"][m_name] = {
            "rho": rho if math.isfinite(rho) else None,
            "ci_lo": float(ci_lo) if math.isfinite(ci_lo) else None,
            "ci_hi": float(ci_hi) if math.isfinite(ci_hi) else None,
            "pearson_r": pr if math.isfinite(pr) else None,
            "roc_auc": auc if math.isfinite(auc) else None,
            "rmse": rmse if (rmse is not None and math.isfinite(rmse)) else None,
            "mean_shift": shift if (shift is not None and math.isfinite(shift)) else None,
            "is_calibrated": is_cal,
        }
    return out


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    t_start = time.perf_counter()
    print("=== ZERO-SHOT CROSS-ASSAY BENCHMARK (PAMPA N=3,444 -> Caco-2 & MDCK N=757) ===", flush=True)

    # 1. Load PAMPA 3,444 + External 757 datasets
    df_pampa = pd.read_csv(PAMPA_CSV)
    p5 = pd.read_csv(PAMPA_V5_CSV)
    p3 = pd.read_csv(PAMPA_V3_CSV)
    p2 = pd.read_csv(PAMPA_V2_CSV)
    assert len(df_pampa) == 3444 and (df_pampa["InchiKey"].values == p5["InchiKey"].values).all()

    df_caco = pd.read_csv(EXT_DATA_DIR / "caco2_passive_ext.csv")
    df_aux = pd.read_csv(EXT_DATA_DIR / "aux_caco2_mdck.csv")

    df_caco_norm = pd.DataFrame({
        "dataset": "caco2_passive_ext",
        "id": df_caco["id"].astype(str),
        "smiles": df_caco["smiles"].astype(str),
        "inchikey": df_caco["inchikey"].astype(str),
        "y": df_caco["y"].astype(float),
        "assay": "Caco-2",
        "endpoint_type": df_caco["endpoint_type"].astype(str),
        "er_median": df_caco["er_median"].astype(float),
        "ph74_charge": df_caco["ph74_charge"].astype(int),
        "is_bro5": df_caco["is_bro5"].astype(bool),
        "source": df_caco["source"].astype(str),
        "in_pampa_train_col": df_caco["in_pampa_train"].astype(bool),
    })
    df_aux_norm = pd.DataFrame({
        "dataset": "aux_caco2_mdck",
        "id": df_aux["id"].astype(str),
        "smiles": df_aux["smiles"].astype(str),
        "inchikey": df_aux["inchikey"].astype(str),
        "y": df_aux["y"].astype(float),
        "assay": df_aux["assay"].astype(str),
        "endpoint_type": df_aux["endpoint_type"].astype(str),
        "er_median": np.nan,
        "ph74_charge": df_aux["ph74_charge"].astype(int),
        "is_bro5": df_aux["is_bro5"].astype(bool),
        "source": df_aux["source"].astype(str),
        "in_pampa_train_col": False,
    })
    df_ext = pd.concat([df_caco_norm, df_aux_norm], ignore_index=True)
    n_ext = len(df_ext)
    pampa_ik_set = set(df_pampa["InchiKey"].astype(str))
    df_ext["in_pampa_ik"] = df_ext["inchikey"].isin(pampa_ik_set)

    # Max ECFP4 Tanimoto (radius=2, 2048 bits) of each external molecule to PAMPA 3,444
    print(f"[1/6] Computing ECFP4 Tanimoto similarity (757 x 3,444)...", flush=True)
    pampa_fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=2048) for s in df_pampa["smiles"]]
    ext_fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=2048) for s in df_ext["smiles"]]
    max_tani = np.array([max(DataStructs.BulkTanimotoSimilarity(fp, pampa_fps)) for fp in ext_fps], dtype=np.float64)
    df_ext["max_tanimoto_pampa"] = max_tani
    print(f"  Strict Novel (Tani < 0.50): {(max_tani < 0.50).sum()}/{n_ext} ({100*(max_tani<0.50).mean():.1f}%)", flush=True)

    # 2. Train ALL PAMPA-Only Models on ALL 3,444 PAMPA compounds (ZERO Caco-2/MDCK labels!)
    print("[2/6] Training PAMPA-only models on N=3,444 (ZERO Caco-2/MDCK labels)...", flush=True)
    y_pampa = df_pampa["y"].values.astype(np.float64)

    # (a) IMM1-GB PMF (Cal): winsorized OLS (clip +/- 3.5) on -v5_qm_np_bar_kT4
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

    # (b) Pure3D_SVR: RBF SVR (C=1.2, epsilon=0.15) + RobustScaler on 35 strictly-3D features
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
    print(f"  Trained Pure3D_SVR on {X_svr_pampa.shape} strictly-3D features.", flush=True)

    # (c) Pure3D_GeoGNN_v2_SWA & PhysRes_3D_GeoGNN_v2_SWA on MPS
    pampa_data = _load_pampa_k4_tensors()
    bundle_pure = train_full_pampa_geognn_swa(
        pampa_data, df_pampa, y_anchor=None, mode_name="Pure3D_GeoGNN_v2_SWA",
        seeds=(0, 1), epochs=24, swa_last=6, bs=48, lr=9e-4, wd=1.2e-3, bal_alpha=0.15, rank_w=0.12, res_scale=1.0,
    )
    bundle_physres = train_full_pampa_geognn_swa(
        pampa_data, df_pampa, y_anchor=imm1_cal_pampa, mode_name="PhysRes_3D_GeoGNN_v2_SWA",
        seeds=(0, 1), epochs=24, swa_last=6, bs=48, lr=8e-4, wd=2e-3, bal_alpha=0.15, rank_w=0.08, res_scale=0.40,
    )

    # 3. Generate ETKDGv3 + MMFF94s Conformer Ensembles for all 757 External Macrocycles
    if CONF_CACHE_PKL.exists():
        print(f"[3/6] Loading cached external conformer ensembles from {CONF_CACHE_PKL}...", flush=True)
        with open(CONF_CACHE_PKL, "rb") as f:
            ext_ensembles = pickle.load(f)
    else:
        t_c0 = time.perf_counter()
        n_workers = min(10, os.cpu_count() or 4)
        print(f"[3/6] Generating ETKDGv3 + MMFF94s conformer ensembles (target=14, prune=0.5A, top=10) for N={n_ext} on {n_workers} workers...", flush=True)
        ext_ensembles = [None] * n_ext
        done = 0
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for idx, ens in ex.map(_embed_and_minimize_one, list(enumerate(df_ext["smiles"].tolist())), chunksize=8):
                ext_ensembles[idx] = ens
                done += 1
                if done % 150 == 0 or done == n_ext:
                    print(f"  Conformers: {done}/{n_ext} ({time.perf_counter()-t_c0:.1f}s)", flush=True)
        with open(CONF_CACHE_PKL, "wb") as f:
            pickle.dump(ext_ensembles, f)

    n_mmff_ok = sum(1 for e in ext_ensembles if e["mmff_ok"])
    n_mmff_fb = n_ext - n_mmff_ok
    conf_counts = [len(e["coords"]) for e in ext_ensembles]
    print(
        f"  Ensemble summary: MMFF94s={n_mmff_ok}/{n_ext}, UFF/Gasteiger fallback={n_mmff_fb}, "
        f"K_conf min/med/max={min(conf_counts)}/{int(np.median(conf_counts))}/{max(conf_counts)}",
        flush=True,
    )

    # 4. Score Conformers with AIMNet2 TorchScript (scratch/qm_models/aimnet2_wb97m_0.jpt)
    if QM_CACHE_PKL.exists():
        print(f"[4/6] Loading cached AIMNet2 QM results from {QM_CACHE_PKL}...", flush=True)
        with open(QM_CACHE_PKL, "rb") as f:
            qm_results = pickle.load(f)
    else:
        t_q0 = time.perf_counter()
        print(f"[4/6] Scoring all {n_ext} conformer ensembles with AIMNet2 ({AIMNET2_JPT.name})...", flush=True)
        aim_wrapper = AIMNet2TorchWrapper(model_path=AIMNET2_JPT, device="cpu", auto_download=False)
        qm_results = []
        n_qm_ok, n_qm_fb = 0, 0
        for i, ens in enumerate(ext_ensembles):
            zs = [int(z) for z in ens["Z"]]
            used_qm = False
            if all(z in AIMNET2_SUPPORTED_Z for z in zs):
                try:
                    e_qm, q_qm, _ = aim_wrapper.evaluate_batch(ens["coords"], zs, charges=0.0, chunk_size=16)
                    if np.all(np.isfinite(e_qm)) and np.all(np.isfinite(q_qm)):
                        qm_results.append({"E_qm": e_qm, "q_qm": q_qm, "qm_ok": True})
                        n_qm_ok += 1
                        used_qm = True
                except Exception:
                    used_qm = False
            if not used_qm:
                n_qm_fb += 1
                K_i = len(ens["coords"])
                qm_results.append({
                    "E_qm": ens["E_gas"].copy(),
                    "q_qm": np.repeat(ens["q_mmff"][None, :], K_i, axis=0),
                    "qm_ok": False,
                })
            if (i + 1) % 200 == 0 or (i + 1) == n_ext:
                print(f"  AIMNet2: {i+1}/{n_ext} ({time.perf_counter()-t_q0:.1f}s)", flush=True)
        with open(QM_CACHE_PKL, "wb") as f:
            pickle.dump(qm_results, f)
        print(f"  AIMNet2 exact QM count: {n_qm_ok}/{n_ext}, fallback count: {n_qm_fb}", flush=True)

    n_qm_ok_fin = sum(1 for r in qm_results if r["qm_ok"])
    print(f"  Verified QM vs fallback: QM={n_qm_ok_fin}, fallback={n_ext - n_qm_ok_fin}", flush=True)

    # 5. Compute Exact Zero-Fit 3D Physics, Baselines & 27-feat 3D-GeoGNN Graphs
    t_p0 = time.perf_counter()
    n_workers = min(10, os.cpu_count() or 4)
    print(f"[5/6] Computing IMM1-GB PMF, HCT_asym1, HBD, OBC2, 3D-PSA, SVR 3D feats & 3D-GeoGNN graphs on {n_workers} workers...", flush=True)
    ext_feats = [None] * n_ext
    done = 0
    tasks = [(i, ext_ensembles[i], qm_results[i]) for i in range(n_ext)]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for idx, res in ex.map(_featurize_ext_one, tasks, chunksize=16):
            ext_feats[idx] = res
            done += 1
            if done % 200 == 0 or done == n_ext:
                print(f"  Physics+Graphs: {done}/{n_ext} ({time.perf_counter()-t_p0:.1f}s)", flush=True)

    # 6. Zero-Shot Predictions for ALL Models & Baselines
    print("[6/6] Running zero-shot inference & evaluating cohorts...", flush=True)
    pmf_bar = np.array([r["imm1_pmf_bar"] for r in ext_feats], dtype=np.float64)
    hct_asym1 = np.array([r["imm1_hct_asym1"] for r in ext_feats], dtype=np.float64)
    hbd_max = np.array([r["imm1_hbd_max"] for r in ext_feats], dtype=np.float64)

    # Zero-fit 3D physics
    pred_imm1_zf = -pmf_bar
    pred_hct_zf = hct_asym1
    pred_hbd_zf = -hbd_max
    trio_ext = np.column_stack([pred_imm1_zf, pred_hct_zf, pred_hbd_zf])
    z_trio_ext = (trio_ext - trio_mu) / trio_sd
    pred_trio_zf = 0.45 * z_trio_ext[:, 0] + 0.35 * z_trio_ext[:, 1] + 0.20 * z_trio_ext[:, 2]

    # Calibrated 2-param IMM1-GB PMF
    z_pmf_ext = np.clip((pred_imm1_zf - pmf_mu) / pmf_sd, -3.5, 3.5)
    pred_imm1_cal = pmf_slope * z_pmf_ext + pmf_intercept

    # Pure3D_SVR
    X_svr_ext = np.array([[r["svr_feats"][c] for c in SVR_3D_COLS] for r in ext_feats], dtype=np.float64)
    X_svr_ext = np.nan_to_num(X_svr_ext, nan=0.0, posinf=0.0, neginf=0.0)
    Z_svr_ext = np.clip(svr_scaler.transform(X_svr_ext), -6.0, 6.0)
    pred_svr = svr_model.predict(Z_svr_ext)

    # Pure3D_GeoGNN_v2_SWA & PhysRes_3D_GeoGNN_v2_SWA
    ext_graphs = [r["graph"] for r in ext_feats]
    pred_pure_gnn = predict_geognn_bundle(bundle_pure, ext_graphs, bs=48)
    res_physres = predict_geognn_bundle(bundle_physres, ext_graphs, bs=48)
    pred_physres_gnn = pred_imm1_cal + res_physres

    # 3D Combos
    pred_combo_cal = 0.35 * pred_imm1_cal + 0.45 * pred_physres_gnn + 0.20 * pred_svr
    pred_combo_rank = 0.25 * (
        rankdata(pred_imm1_zf) / n_ext
        + rankdata(pred_hct_zf) / n_ext
        + rankdata(pred_physres_gnn) / n_ext
        + rankdata(pred_svr) / n_ext
    )

    # Baselines
    pred_obc2 = np.array([r["obc2_300k"] for r in ext_feats], dtype=np.float64)
    pred_tpsa = np.array([r["neg_tpsa_2d"] for r in ext_feats], dtype=np.float64)
    pred_psa3d = np.array([r["neg_psa_3d_min"] for r in ext_feats], dtype=np.float64)
    pred_clogp = np.array([r["clogp_2d"] for r in ext_feats], dtype=np.float64)

    models_map: Dict[str, Tuple[np.ndarray, bool]] = {
        "IMM1-GB PMF (1 Eq, ZF)": (pred_imm1_zf, False),
        "HCT_asym1_kT40 (ZF)": (pred_hct_zf, False),
        "max_q2_invB_hbd_min (ZF)": (pred_hbd_zf, False),
        "IMM1-GB + HCT + HBD (ZF)": (pred_trio_zf, False),
        "IMM1-GB PMF (Cal)": (pred_imm1_cal, True),
        "Pure3D_SVR": (pred_svr, True),
        "Pure3D_GeoGNN_v2_SWA": (pred_pure_gnn, True),
        "PhysRes_3D_GeoGNN_v2_SWA": (pred_physres_gnn, True),
        "3D_Combo_Cal": (pred_combo_cal, True),
        "3D_Combo_Rank": (pred_combo_rank, False),
        "OBC2 (300K)": (pred_obc2, False),
        "2D TPSA (-TPSA)": (pred_tpsa, False),
        "min 3D-PSA (-psa_3d_min)": (pred_psa3d, False),
        "cLogP": (pred_clogp, False),
    }

    # Save predictions table
    df_pred = df_ext.copy()
    for m_name, (vec, _) in models_map.items():
        col_safe = "pred_" + m_name.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus").replace(",", "").replace("-", "_")
        df_pred[col_safe] = vec
    for c in SVR_3D_COLS:
        df_pred[f"feat_{c}"] = [r["svr_feats"][c] for r in ext_feats]
    pred_csv = OUT_DIR / "cross_assay_predictions.csv"
    df_pred.to_csv(pred_csv, index=False)

    # Define ALL requested evaluation cohorts & subgroups
    is_caco_ext = df_ext["dataset"].values == "caco2_passive_ext"
    is_aux = df_ext["dataset"].values == "aux_caco2_mdck"
    is_aux_caco = is_aux & (df_ext["assay"].values == "Caco-2")
    is_aux_mdck = is_aux & (df_ext["assay"].values == "MDCK")
    q74 = df_ext["ph74_charge"].values
    bro5 = df_ext["is_bro5"].values
    er = df_ext["er_median"].values
    ep = df_ext["endpoint_type"].values
    src = df_ext["source"].values
    novel = df_ext["max_tanimoto_pampa"].values < 0.50
    non_pampa_ik = ~df_ext["in_pampa_ik"].values

    cohorts: List[Tuple[str, np.ndarray]] = [
        # 1. Caco-2 External (caco2_passive_ext.csv)
        ("Caco2_Ext_All", is_caco_ext),
        ("Caco2_Ext_NonPAMPA", is_caco_ext & non_pampa_ik),
        ("Caco2_Ext_Passive_ER_le2", is_caco_ext & np.isfinite(er) & (er <= 2.0)),
        ("Caco2_Ext_Effluxed_ER_gt2", is_caco_ext & np.isfinite(er) & (er > 2.0)),
        ("Caco2_Ext_Neutral", is_caco_ext & (q74 == 0)),
        ("Caco2_Ext_Charged", is_caco_ext & (q74 != 0)),
        ("Caco2_Ext_bRo5", is_caco_ext & bro5),
        ("Caco2_Ext_Novel_Tani_lt050", is_caco_ext & novel),
        # 2. Caco-2 Diverse (aux_caco2_mdck.csv, Caco-2)
        ("Caco2_Aux_All", is_aux_caco),
        ("Caco2_Aux_LogPapp_AB", is_aux_caco & (ep == "Log Papp AB")),
        ("Caco2_Aux_LogPapp_BA", is_aux_caco & (ep == "Log Papp BA")),
        ("Caco2_Aux_Neutral", is_aux_caco & (q74 == 0)),
        ("Caco2_Aux_Charged", is_aux_caco & (q74 != 0)),
        ("Caco2_Aux_Novel_Tani_lt050", is_aux_caco & novel),
        # 3. MDCK Diverse (aux_caco2_mdck.csv, MDCK)
        ("MDCK_Aux_All", is_aux_mdck),
        ("MDCK_Aux_LogPapp_AB", is_aux_mdck & (ep == "Log Papp AB")),
        ("MDCK_Aux_LogPapp", is_aux_mdck & (ep == "Log Papp")),
        ("MDCK_Aux_Neutral", is_aux_mdck & (q74 == 0)),
        ("MDCK_Aux_Charged", is_aux_mdck & (q74 != 0)),
        ("MDCK_Aux_Novel_Tani_lt050", is_aux_mdck & novel),
        ("MDCK_Src_US20240368182A1", is_aux_mdck & (src == "US20240368182A1")),
        ("MDCK_Src_jmedchem4c01822", is_aux_mdck & (src == "10.1021/acs.jmedchem.4c01822")),
        ("MDCK_Src_US20250092063A", is_aux_mdck & (src == "US20250092063A")),
        ("MDCK_Src_WO2021108628A1", is_aux_mdck & (src == "WO2021108628A1")),
        # 4. Pooled Cohorts
        ("Pooled_All_Caco2", is_caco_ext | is_aux_caco),
        ("Pooled_All_Cellular", np.ones(n_ext, dtype=bool)),
        ("Pooled_Novel_Cellular_Tani_lt050", novel),
    ]

    y_ext = df_ext["y"].values.astype(np.float64)
    results_json: Dict[str, Any] = {
        "meta": {
            "n_pampa_train": int(len(df_pampa)),
            "n_ext_total": int(n_ext),
            "n_caco2_ext": int(is_caco_ext.sum()),
            "n_caco2_aux": int(is_aux_caco.sum()),
            "n_mdck_aux": int(is_aux_mdck.sum()),
            "n_novel_tani_lt_050": int(novel.sum()),
            "n_aimnet2_qm_ok": int(n_qm_ok_fin),
            "n_aimnet2_fallback": int(n_ext - n_qm_ok_fin),
            "n_mmff_ok": int(n_mmff_ok),
            "n_mmff_fallback": int(n_mmff_fb),
            "pampa_imm1_cal": {"mu": pmf_mu, "sd": pmf_sd, "slope": pmf_slope, "intercept": pmf_intercept},
            "svr_3d_cols": list(SVR_3D_COLS),
            "n_boot": 1000,
        },
        "cohorts": {},
    }

    for cname, mask in cohorts:
        sub_preds = {m_name: (vec[mask], is_cal) for m_name, (vec, is_cal) in models_map.items()}
        results_json["cohorts"][cname] = eval_cohort(y_ext[mask], sub_preds, n_boot=1000, seed=0)

    res_json_path = OUT_DIR / "cross_assay_results.json"
    with open(res_json_path, "w") as f:
        json.dump(results_json, f, indent=2)

    # Print Clean Summary Tables
    key_cohorts = [
        "Caco2_Ext_All", "Caco2_Ext_NonPAMPA", "Caco2_Ext_Passive_ER_le2", "Caco2_Ext_Effluxed_ER_gt2",
        "Caco2_Ext_Neutral", "Caco2_Ext_Charged", "Caco2_Ext_bRo5",
        "Caco2_Aux_All", "Caco2_Aux_LogPapp_AB", "Caco2_Aux_LogPapp_BA",
        "MDCK_Aux_All", "MDCK_Aux_LogPapp_AB", "MDCK_Aux_LogPapp",
        "Pooled_All_Caco2", "Pooled_All_Cellular", "Pooled_Novel_Cellular_Tani_lt050",
    ]
    print("\n=== SUMMARY SPEARMAN RHO (95% CI) & ROC-AUC / RMSE ACROSS KEY COHORTS ===", flush=True)
    for cname in key_cohorts:
        c = results_json["cohorts"][cname]
        print(f"\n--- {cname} (n={c['n']}, y_mean={c['y_mean']:.2f}, pos={c['n_pos_ge_neg55']}) ---", flush=True)
        for m_name, m in c["models"].items():
            rmse_s = f"{m['rmse']:.3f}" if m["rmse"] is not None else "  —  "
            sh_s = f"{m['mean_shift']:+.3f}" if m["mean_shift"] is not None else "  —   "
            print(
                f"  {m_name:26s} | rho={m['rho']:+.3f} [{m['ci_lo']:+.3f},{m['ci_hi']:+.3f}] "
                f"| r={m['pearson_r']:+.3f} | AUC={m['roc_auc']:.3f} | RMSE={rmse_s} | bias={sh_s}",
                flush=True,
            )

    print(f"\nSaved:\n  {res_json_path}\n  {pred_csv}\nTotal elapsed: {time.perf_counter()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
