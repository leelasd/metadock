"""
Leak-free auxiliary 2D PAMPA pool construction and zero-leakage OOF evaluation.

Builds ``aux_pampa_2d.csv`` from cleaned PAMPA molecules in ``Overall.csv`` not
present in ``pampa_subset_500.csv``, computes exact ECFP4 ``max_tanimoto_to_test``
and ``max_tanimoto_to_fold_k`` (k=0..4), and compares Core (N=399) vs
Aux-Expanded (strictly ``max_tanimoto_to_val_fold_k < 0.40`` and
``max_tanimoto_to_test < 0.40``) GroupKFold OOF performance with and without
source/assay-balanced sample weighting.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from .baseline_tier0 import compute_regression_metrics
from .dataset import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_OVERALL_CSV,
    RZEPIELA_SOURCE,
    classify_macrocycle,
    get_macrocycle_ring_size,
    parse_overall_csv,
    perceive_ph74_charge,
)
from .features_2d import featurize_dataframe_2d, get_tier0_feature_names

RDLogger.DisableLog("rdApp.*")


def build_aux_pampa_2d_pool(
    csv_path: Union[str, Path] = DEFAULT_OVERALL_CSV,
    data_dir: Union[str, Path] = DEFAULT_OUTPUT_DIR,
) -> pd.DataFrame:
    """
    Build and cache ``aux_pampa_2d.csv`` with all 1,270 Tier 0 features plus
    exact ECFP4 ``max_tanimoto_to_test`` and ``max_tanimoto_to_fold_{0..4}``.
    """
    out_dir = Path(data_dir)
    pampa_500 = pd.read_csv(out_dir / "pampa_subset_500.csv")
    raw_df = parse_overall_csv(csv_path)

    clean_logp = raw_df[
        raw_df["Standardized_Endpoint"].fillna("").str.startswith("Log P")
        & (raw_df["Endpoint"] != "ER")
        & (raw_df["std_val"].notna())
        & (raw_df["std_val"] > -900.0)
        & (~raw_df["val_type"].isin(["left_censored", "right_censored"]))
        & raw_df["can_smiles"].notna()
    ].copy()

    is_rz_row = clean_logp["Source"] == RZEPIELA_SOURCE
    pampa_rows = clean_logp[
        (clean_logp["Assay"] == "PAMPA")
        & (clean_logp["Standardized_Endpoint"].isin(["Log Peff", "Log Papp"]))
        & (~(is_rz_row & (clean_logp["std_val"] == -8.0)))
    ].copy()
    pampa_rows["is_rzepiela"] = pampa_rows["Source"] == RZEPIELA_SOURCE

    agg = (
        pampa_rows.groupby("can_smiles")
        .agg(
            y=("std_val", "median"),
            n_measurements=("std_val", "count"),
            endpoint_type=("Standardized_Endpoint", "first"),
            is_rzepiela=("is_rzepiela", "any"),
            id=("ID", "first"),
            source=("Source", "first"),
        )
        .reset_index()
        .rename(columns={"can_smiles": "smiles"})
    )

    meta_cols = [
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

    sub_smis = set(pampa_500["smiles"])
    sub_iks = set(pampa_500["inchikey"])

    records: List[Dict[str, Any]] = []
    mols: List[Chem.Mol] = []
    for _, row in agg.iterrows():
        smi = str(row["smiles"])
        if smi in sub_smis:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1:
            continue
        ik = Chem.MolToInchiKey(mol)
        if ik in sub_iks:
            continue
        mw = float(Descriptors.MolWt(mol))
        ha = int(mol.GetNumHeavyAtoms())
        m_meta = meta_df.loc[smi] if smi in meta_df.index else None
        mc_ring = float(m_meta["Macrocycle_Ring_Size"]) if m_meta is not None else np.nan
        mc_sub = float(m_meta["Macrocycle_Substituted_Amide_Count"]) if m_meta is not None else np.nan
        mc_tot = float(m_meta["Macrocycle_Overall_Amide_Count"]) if m_meta is not None else np.nan
        am_ratio = float(m_meta["Amide_Ratio"]) if m_meta is not None else np.nan
        ph74_q, ph74_pos, ph74_neg = perceive_ph74_charge(smi)

        records.append(
            {
                "id": row["id"],
                "smiles": smi,
                "inchikey": ik,
                "y": float(row["y"]),
                "endpoint_type": row["endpoint_type"],
                "is_rzepiela": bool(row["is_rzepiela"]),
                "source": row["source"],
                "n_measurements": int(row["n_measurements"]),
                "chem_class": classify_macrocycle(
                    mol, mc_sub_amide=mc_sub, mc_tot_amide=mc_tot, amide_ratio=am_ratio
                ),
                "ph74_charge": int(ph74_q),
                "ph74_pos_centers": int(ph74_pos),
                "ph74_neg_centers": int(ph74_neg),
                "mw": mw,
                "heavy_atoms": ha,
                "is_bro5": bool(mw > 500.0),
                "ring_size": int(get_macrocycle_ring_size(mol, mc_ring)),
            }
        )
        mols.append(mol)

    aux_df = pd.DataFrame(records)

    # Exact ECFP4 (radius=2, 2048-bit) Tanimoto gates against test and each CV fold
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    aux_fps = [gen.GetFingerprint(m) for m in mols]

    test_df = pampa_500[pampa_500["split"] == "test"]
    test_fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in test_df["smiles"]]
    aux_df["max_tanimoto_to_test"] = [
        float(max(DataStructs.BulkTanimotoSimilarity(fp, test_fps))) for fp in aux_fps
    ]

    for fold in range(5):
        val_df = pampa_500[(pampa_500["split"] == "train") & (pampa_500["cv_fold"] == fold)]
        val_fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in val_df["smiles"]]
        aux_df[f"max_tanimoto_to_fold_{fold}"] = [
            float(max(DataStructs.BulkTanimotoSimilarity(fp, val_fps))) for fp in aux_fps
        ]

    # Compute all 1,270 Tier 0 features (Pure 2D + FPs)
    aux_feats, aux_ms = featurize_dataframe_2d(
        aux_df, include_endpoint_indicator=True, include_fingerprints=True
    )
    assert np.isfinite(aux_feats.to_numpy()).all(), "NaN/Inf in aux_pampa_2d features!"

    aux_full = pd.concat([aux_df, aux_feats], axis=1)
    aux_path = out_dir / "aux_pampa_2d.csv"
    aux_full.to_csv(aux_path, index=False)
    print(f"Saved {len(aux_full)} aux molecules to {aux_path} ({aux_ms:.2f} ms/mol)")
    return aux_full


def evaluate_core_vs_aux_oof(
    data_dir: Union[str, Path] = DEFAULT_OUTPUT_DIR,
    tanimoto_gate: float = 0.40,
) -> Dict[str, Any]:
    """
    Evaluate Core (N=399) vs Aux-Expanded (strictly < 0.40 Tanimoto to val fold & test)
    with unweighted and source/assay-balanced weighting on 5-fold GroupKFold OOF.
    """
    out_dir = Path(data_dir)
    meta_df = pd.read_csv(out_dir / "pampa_subset_500.csv")
    core_feats = pd.read_csv(out_dir / "tier0_pampa_500.csv")
    core_oof_existing = pd.read_csv(out_dir / "tier0_oof_predictions.csv")
    aux_df = pd.read_csv(out_dir / "aux_pampa_2d.csv")

    # Save clean core OOF copy
    core_oof_existing.to_csv(out_dir / "oof_tier0_core.csv", index=False)

    pure_cols = get_tier0_feature_names(include_endpoint_indicator=True, include_fingerprints=False)
    full_cols = get_tier0_feature_names(include_endpoint_indicator=True, include_fingerprints=True)

    tr_mask = meta_df["split"] == "train"
    tr_meta = meta_df[tr_mask].copy().reset_index(drop=True)
    tr_feats = core_feats[core_feats["split"] == "train"].copy().reset_index(drop=True)
    assert (tr_meta["id"].values == tr_feats["id"].values).all()

    X_core_pure = tr_feats[pure_cols].to_numpy(dtype=np.float64)
    X_core_full = tr_feats[full_cols].to_numpy(dtype=np.float64)
    y_core = tr_meta["y"].to_numpy(dtype=np.float64)
    folds = tr_meta["cv_fold"].to_numpy()
    rz_core = tr_meta["is_rzepiela"].to_numpy(dtype=bool)

    X_aux_pure = aux_df[pure_cols].to_numpy(dtype=np.float64)
    X_aux_full = aux_df[full_cols].to_numpy(dtype=np.float64)
    y_aux = aux_df["y"].to_numpy(dtype=np.float64)
    rz_aux = aux_df["is_rzepiela"].to_numpy(dtype=bool)
    max_test = aux_df["max_tanimoto_to_test"].to_numpy(dtype=np.float64)

    is_rz = rz_core
    is_bro5 = tr_meta["is_bro5"].to_numpy(dtype=bool)
    is_neut = (
        (tr_meta["ph74_charge"] == 0)
        & (tr_meta["ph74_pos_centers"] == 0)
        & (tr_meta["ph74_neg_centers"] == 0)
    ).to_numpy(dtype=bool)
    slice_masks = {
        "overall": np.ones(len(tr_meta), dtype=bool),
        "non_rzepiela": ~is_rz,
        "rzepiela": is_rz,
        "bro5": is_bro5,
        "neutral_ph74": is_neut,
        "charged_ph74": ~is_neut,
    }

    fold_gate_counts: Dict[str, Dict[str, int]] = {}
    pass_masks: List[np.ndarray] = []
    for k in range(5):
        max_val_k = aux_df[f"max_tanimoto_to_fold_{k}"].to_numpy(dtype=np.float64)
        pm = (max_test < tanimoto_gate) & (max_val_k < tanimoto_gate)
        pass_masks.append(pm)
        fold_gate_counts[f"fold_{k}"] = {
            "total_passing": int(pm.sum()),
            "rzepiela_passing": int((pm & rz_aux).sum()),
            "non_rzepiela_passing": int((pm & (~rz_aux)).sum()),
        }

    def _compute_balanced_weights(pm: np.ndarray, n_core_tr: int) -> np.ndarray:
        """
        Balance auxiliary Rzepiela vs Non-Rzepiela so Rzepiela's ~2,000 rows do not
        drown out Non-Rzepiela cyclic peptides/macrolides or the core N=320 fold.
        Core train mols get weight=1.0; Non-Rz aux gets weight=0.8; Rz aux is scaled
        so total Rz aux weight equals total Non-Rz aux weight (capped <= 0.5/mol).
        """
        n_nonrz_a = int((pm & (~rz_aux)).sum())
        n_rz_a = int((pm & rz_aux).sum())
        w_core = np.ones(n_core_tr, dtype=np.float64)
        w_aux = np.empty(int(pm.sum()), dtype=np.float64)
        sub_rz = rz_aux[pm]
        w_nonrz_val = 0.8
        w_rz_val = min(0.5, (w_nonrz_val * max(n_nonrz_a, 1)) / max(n_rz_a, 1))
        w_aux[~sub_rz] = w_nonrz_val
        w_aux[sub_rz] = w_rz_val
        return np.concatenate([w_core, w_aux])

    def _eval_aux_weighted(
        X_c: np.ndarray,
        X_a: np.ndarray,
        model_fn,
        weighted: bool = True,
        supports_sample_weight: bool = True,
    ) -> np.ndarray:
        oof = np.empty(len(y_core), dtype=np.float64)
        for k in range(5):
            va = folds == k
            tr = ~va
            pm = pass_masks[k]
            if supports_sample_weight:
                X_tr = np.vstack([X_c[tr], X_a[pm]])
                y_tr = np.concatenate([y_core[tr], y_aux[pm]])
                est = model_fn()
                if weighted:
                    sw = _compute_balanced_weights(pm, int(tr.sum()))
                    if isinstance(est, Pipeline):
                        est.fit(X_tr, y_tr, model__sample_weight=sw)
                    else:
                        est.fit(X_tr, y_tr, sample_weight=sw)
                else:
                    est.fit(X_tr, y_tr)
            else:
                # For PLS (no sample_weight): when weighted=True, draw balanced Rz aux subset (<= n_nonrz_a * 2)
                if weighted:
                    rng_k = np.random.default_rng(42 + k)
                    nonrz_idx = np.where(pm & (~rz_aux))[0]
                    rz_idx = np.where(pm & rz_aux)[0]
                    cap_rz = min(len(rz_idx), max(2 * len(nonrz_idx), 150))
                    picked_rz = rng_k.choice(rz_idx, size=cap_rz, replace=False) if cap_rz > 0 else np.empty(0, dtype=int)
                    sel_idx = np.concatenate([nonrz_idx, picked_rz])
                    X_tr = np.vstack([X_c[tr], X_a[sel_idx]])
                    y_tr = np.concatenate([y_core[tr], y_aux[sel_idx]])
                else:
                    X_tr = np.vstack([X_c[tr], X_a[pm]])
                    y_tr = np.concatenate([y_core[tr], y_aux[pm]])
                est = model_fn()
                est.fit(X_tr, y_tr)
            oof[va] = np.asarray(est.predict(X_c[va])).ravel()
        return oof

    oof_aux_df = core_oof_existing[
        ["id", "smiles", "y", "chem_class", "is_rzepiela", "is_bro5", "ph74_charge", "butina_cluster", "cv_fold"]
    ].copy()

    experiments: List[Tuple[str, str, np.ndarray]] = []

    # Pure 2D aux comparisons
    for mode, weighted in [("unweighted", False), ("source_balanced", True)]:
        oof_lgb_p = _eval_aux_weighted(
            X_core_pure,
            X_aux_pure,
            lambda: LGBMRegressor(
                n_estimators=180,
                learning_rate=0.025,
                max_depth=3,
                num_leaves=7,
                min_child_samples=25,
                subsample=0.7,
                subsample_freq=1,
                colsample_bytree=0.4,
                reg_alpha=1.0,
                reg_lambda=5.0,
                random_state=42,
                n_jobs=4,
                verbose=-1,
            ),
            weighted=weighted,
            supports_sample_weight=True,
        )
        experiments.append(("tier0_pure2d_aux_" + mode, "LightGBM_reg", oof_lgb_p))

        oof_svr_p = _eval_aux_weighted(
            X_core_pure,
            X_aux_pure,
            lambda: Pipeline([("scaler", StandardScaler()), ("model", SVR(kernel="rbf", C=1.0, epsilon=0.15))]),
            weighted=weighted,
            supports_sample_weight=True,
        )
        experiments.append(("tier0_pure2d_aux_" + mode, "SVR_RBF", oof_svr_p))

        oof_pls_p = _eval_aux_weighted(
            X_core_pure,
            X_aux_pure,
            lambda: Pipeline([("scaler", StandardScaler()), ("model", PLSRegression(n_components=3))]),
            weighted=weighted,
            supports_sample_weight=False,
        )
        experiments.append(("tier0_pure2d_aux_" + mode, "PLS_3", oof_pls_p))

        oof_et_p = _eval_aux_weighted(
            X_core_pure,
            X_aux_pure,
            lambda: ExtraTreesRegressor(
                n_estimators=400, min_samples_leaf=4, max_features=0.4, random_state=42, n_jobs=4
            ),
            weighted=weighted,
            supports_sample_weight=True,
        )
        experiments.append(("tier0_pure2d_aux_" + mode, "ExtraTrees", oof_et_p))

        experiments.append(
            (
                "tier0_pure2d_aux_" + mode,
                "EqualBlend_LGB_SVR_PLS3_ET",
                0.25 * (oof_lgb_p + oof_svr_p + oof_pls_p + oof_et_p),
            )
        )

    # Full 2D+FP aux comparisons
    for mode, weighted in [("unweighted", False), ("source_balanced", True)]:
        oof_pls4_f = _eval_aux_weighted(
            X_core_full,
            X_aux_full,
            lambda: Pipeline([("scaler", StandardScaler()), ("model", PLSRegression(n_components=4))]),
            weighted=weighted,
            supports_sample_weight=False,
        )
        experiments.append(("tier0_full_2d_fp_aux_" + mode, "PLS_4", oof_pls4_f))

        oof_svr_f = _eval_aux_weighted(
            X_core_full,
            X_aux_full,
            lambda: Pipeline([("scaler", StandardScaler()), ("model", SVR(kernel="rbf", C=1.0, epsilon=0.1))]),
            weighted=weighted,
            supports_sample_weight=True,
        )
        experiments.append(("tier0_full_2d_fp_aux_" + mode, "SVR_RBF", oof_svr_f))

        oof_lgb_f = _eval_aux_weighted(
            X_core_full,
            X_aux_full,
            lambda: LGBMRegressor(
                n_estimators=200,
                learning_rate=0.025,
                max_depth=3,
                num_leaves=7,
                min_child_samples=20,
                subsample=0.7,
                subsample_freq=1,
                colsample_bytree=0.3,
                reg_alpha=1.0,
                reg_lambda=5.0,
                random_state=42,
                n_jobs=4,
                verbose=-1,
            ),
            weighted=weighted,
            supports_sample_weight=True,
        )
        experiments.append(("tier0_full_2d_fp_aux_" + mode, "LightGBM_reg", oof_lgb_f))

        oof_rdg_f = _eval_aux_weighted(
            X_core_full,
            X_aux_full,
            lambda: Pipeline([("scaler", StandardScaler()), ("model", RidgeCV(alphas=np.logspace(1, 4, 25)))]),
            weighted=weighted,
            supports_sample_weight=True,
        )
        experiments.append(("tier0_full_2d_fp_aux_" + mode, "RidgeCV", oof_rdg_f))

        experiments.append(
            (
                "tier0_full_2d_fp_aux_" + mode,
                "EqualBlend_PLS4_SVR_LGB",
                (oof_pls4_f + oof_svr_f + oof_lgb_f) / 3.0,
            )
        )

    results_list: List[Dict[str, Any]] = []
    for tier_lbl, model_lbl, pred in experiments:
        oof_aux_df[f"pred_{tier_lbl}_{model_lbl}"] = pred
        results_list.append(
            {
                "tier": tier_lbl,
                "model": model_lbl,
                "metrics": {
                    sname: compute_regression_metrics(y_core[mask], pred[mask])
                    for sname, mask in slice_masks.items()
                },
            }
        )

    results_list.sort(key=lambda r: r["metrics"]["overall"]["spearman_rho"], reverse=True)
    oof_aux_df.to_csv(out_dir / "oof_tier0_aux.csv", index=False)

    summary = {
        "n_aux_total": int(len(aux_df)),
        "n_aux_pass_test_gate": int((max_test < tanimoto_gate).sum()),
        "tanimoto_gate": tanimoto_gate,
        "fold_gate_counts": fold_gate_counts,
        "aux_results": results_list,
    }
    (out_dir / "aux_tier0_results.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    t0 = time.perf_counter()
    build_aux_pampa_2d_pool()
    res = evaluate_core_vs_aux_oof()
    elapsed = time.perf_counter() - t0
    compact = {
        "wall_s": round(elapsed, 2),
        "n_aux_total": res["n_aux_total"],
        "n_aux_pass_test_gate": res["n_aux_pass_test_gate"],
        "fold_gate_counts": res["fold_gate_counts"],
        "top_aux_models": [
            {
                "tier": r["tier"],
                "model": r["model"],
                "rho": round(r["metrics"]["overall"]["spearman_rho"], 3),
                "r": round(r["metrics"]["overall"]["pearson_r"], 3),
                "rmse": round(r["metrics"]["overall"]["rmse"], 3),
                "r2": round(r["metrics"]["overall"]["r2"], 3),
                "non_rz_rho": round(r["metrics"]["non_rzepiela"]["spearman_rho"], 3),
                "rz_rho": round(r["metrics"]["rzepiela"]["spearman_rho"], 3),
                "bro5_rho": round(r["metrics"]["bro5"]["spearman_rho"], 3),
                "neut_rho": round(r["metrics"]["neutral_ph74"]["spearman_rho"], 3),
                "chg_rho": round(r["metrics"]["charged_ph74"]["spearman_rho"], 3),
            }
            for r in res["aux_results"]
        ],
    }
    print(json.dumps(compact, indent=2))
