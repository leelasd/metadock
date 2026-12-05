"""
Tier 0 out-of-fold (OOF) GroupKFold baseline evaluation on ``pampa_subset_500.csv``.

Evaluates BOTH:
1. **Pure Physicochemical 2D Tier 0** (79 descriptors, zero fingerprints)
2. **Full Tier 0 (2D PhysChem + Fingerprints)** (1,270 descriptors: Pure 2D + ECFP4-512 + MACCS-167 + RDKitFP-512)

Strictly trains and evaluates on ``split == "train"`` using the precomputed
``butina_cluster`` 5-fold ``cv_fold`` assignments. Never touches ``split == "test"``.
Saves structured overall, stratified, and chemical-class metrics to ``leaderboard.json``.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple, Union

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy import stats
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNet, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from .dataset import DEFAULT_OUTPUT_DIR
from .features_2d import (
    TIER0_FP_FEATURES,
    featurize_dataframe_2d,
    get_tier0_feature_names,
)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute Spearman rho, Pearson r, RMSE, MAE, and R^2 for a prediction slice."""
    n = int(len(y_true))
    if n < 3 or np.std(y_pred) < 1e-12 or np.std(y_true) < 1e-12:
        return {
            "n": n,
            "spearman_rho": float("nan"),
            "pearson_r": float("nan"),
            "rmse": float(root_mean_squared_error(y_true, y_pred)) if n > 0 else float("nan"),
            "mae": float(mean_absolute_error(y_true, y_pred)) if n > 0 else float("nan"),
            "r2": float("nan"),
        }
    rho = float(stats.spearmanr(y_true, y_pred).statistic)
    r = float(stats.pearsonr(y_true, y_pred).statistic)
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "n": n,
        "spearman_rho": rho,
        "pearson_r": r,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
    }


def _make_pure2d_models() -> Dict[str, Callable[[], Any]]:
    return {
        "RidgeCV": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", RidgeCV(alphas=np.logspace(0, 3.5, 25))),
            ]
        ),
        "ElasticNet": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=5000, random_state=42),
                ),
            ]
        ),
        "SVR_RBF": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", SVR(kernel="rbf", C=1.0, epsilon=0.15, gamma="scale")),
            ]
        ),
        "PLS_3": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", PLSRegression(n_components=3)),
            ]
        ),
        "ExtraTrees": lambda: ExtraTreesRegressor(
            n_estimators=400,
            min_samples_leaf=4,
            max_features=0.4,
            random_state=42,
            n_jobs=4,
        ),
        "LightGBM_reg": lambda: LGBMRegressor(
            n_estimators=150,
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
        "HistGBR_reg": lambda: HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.025,
            max_depth=3,
            min_samples_leaf=25,
            l2_regularization=5.0,
            max_features=0.5,
            random_state=42,
        ),
    }


def _make_full_models() -> Dict[str, Callable[[], Any]]:
    return {
        "RidgeCV": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", RidgeCV(alphas=np.logspace(1, 4, 25))),
            ]
        ),
        "SVR_RBF": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale")),
            ]
        ),
        "PLS_4": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", PLSRegression(n_components=4)),
            ]
        ),
        "ExtraTrees": lambda: ExtraTreesRegressor(
            n_estimators=400,
            min_samples_leaf=3,
            max_features=0.25,
            random_state=42,
            n_jobs=4,
        ),
        "LightGBM_reg": lambda: LGBMRegressor(
            n_estimators=180,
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
    }


def _run_oof_cv(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    model_factory: Callable[[], Any],
) -> Tuple[np.ndarray, float, float]:
    """Run 5-fold GroupKFold OOF evaluation and return (oof_pred, pred_ms_per_mol, wall_s)."""
    oof_pred = np.empty(len(y), dtype=np.float64)
    t_start = time.perf_counter()
    t_pred_s = 0.0
    for fold in range(5):
        va_idx = folds == fold
        tr_idx = ~va_idx
        est = model_factory()
        est.fit(X[tr_idx], y[tr_idx])
        tp0 = time.perf_counter()
        oof_pred[va_idx] = np.asarray(est.predict(X[va_idx])).ravel()
        t_pred_s += time.perf_counter() - tp0
    wall_s = time.perf_counter() - t_start
    pred_ms_per_mol = (t_pred_s * 1000.0) / len(y)
    return oof_pred, float(pred_ms_per_mol), float(wall_s)


def _run_composite_rbf_tanimoto_svr(
    X_pure: np.ndarray,
    X_fp_bin: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    """Evaluate 50/50 RBF(2D) + Tanimoto(FP) composite-kernel SVR on 5-fold OOF."""
    oof_pred = np.empty(len(y), dtype=np.float64)
    t_start = time.perf_counter()
    t_pred_s = 0.0
    gamma = 1.0 / X_pure.shape[1]
    for fold in range(5):
        va_idx = folds == fold
        tr_idx = ~va_idx
        sc = StandardScaler().fit(X_pure[tr_idx])
        Z_tr = sc.transform(X_pure[tr_idx])
        Z_va = sc.transform(X_pure[va_idx])

        d2_tr = np.sum((Z_tr[:, None, :] - Z_tr[None, :, :]) ** 2, axis=-1)
        d2_va = np.sum((Z_va[:, None, :] - Z_tr[None, :, :]) ** 2, axis=-1)
        K_rbf_tr = np.exp(-gamma * d2_tr)
        K_rbf_va = np.exp(-gamma * d2_va)

        A, B = X_fp_bin[tr_idx], X_fp_bin[va_idx]
        na = A.sum(axis=1, keepdims=True)
        nb = B.sum(axis=1, keepdims=True)
        dot_tr = A @ A.T
        dot_va = B @ A.T
        K_tan_tr = dot_tr / np.maximum(na + na.T - dot_tr, 1e-8)
        K_tan_va = dot_va / np.maximum(nb + na.T - dot_va, 1e-8)

        est = SVR(kernel="precomputed", C=1.5, epsilon=0.1)
        est.fit(0.5 * K_rbf_tr + 0.5 * K_tan_tr, y[tr_idx])

        tp0 = time.perf_counter()
        oof_pred[va_idx] = est.predict(0.5 * K_rbf_va + 0.5 * K_tan_va)
        t_pred_s += time.perf_counter() - tp0

    wall_s = time.perf_counter() - t_start
    pred_ms_per_mol = (t_pred_s * 1000.0) / len(y)
    return oof_pred, float(pred_ms_per_mol), float(wall_s)


def run_tier0_oof_baseline(
    data_dir: Union[str, Path] = DEFAULT_OUTPUT_DIR,
    include_endpoint_indicator: bool = True,
) -> Dict[str, Any]:
    """
    Run 5-fold ``butina_cluster`` GroupKFold OOF evaluation on ``split == "train"``
    for both **Pure 2D PhysChem** and **Full Tier 0 (2D PhysChem + Fingerprints)**.
    """
    out_dir = Path(data_dir)
    meta_df = pd.read_csv(out_dir / "pampa_subset_500.csv")
    feat_cache = pd.read_csv(out_dir / "tier0_pampa_500.csv")

    pure_cols = get_tier0_feature_names(
        include_endpoint_indicator=include_endpoint_indicator,
        include_fingerprints=False,
    )
    full_cols = get_tier0_feature_names(
        include_endpoint_indicator=include_endpoint_indicator,
        include_fingerprints=True,
    )

    # Strictly filter to train split ONLY; never touch held-out test set
    train_meta = meta_df[meta_df["split"] == "train"].copy().reset_index(drop=True)
    train_feats = feat_cache[feat_cache["split"] == "train"].copy().reset_index(drop=True)
    assert (train_meta["id"].values == train_feats["id"].values).all()
    assert (train_meta["cv_fold"].values >= 0).all()
    assert set(train_meta["cv_fold"].unique()) == {0, 1, 2, 3, 4}

    folds = train_meta["cv_fold"].to_numpy()
    clusters = train_meta["butina_cluster"].to_numpy()
    for f in range(5):
        assert len(set(clusters[folds == f]) & set(clusters[folds != f])) == 0

    # Measure Tier 0 featurization latency for Pure 2D and Full 2D+FP
    _, pure_ms_per_mol = featurize_dataframe_2d(
        train_meta,
        include_endpoint_indicator=include_endpoint_indicator,
        include_fingerprints=False,
    )
    _, full_ms_per_mol = featurize_dataframe_2d(
        train_meta,
        include_endpoint_indicator=include_endpoint_indicator,
        include_fingerprints=True,
    )

    X_pure = train_feats[pure_cols].to_numpy(dtype=np.float64)
    X_full = train_feats[full_cols].to_numpy(dtype=np.float64)
    X_fp_bin = (train_feats[TIER0_FP_FEATURES].to_numpy(dtype=np.float64) > 0.0).astype(
        np.float64
    )
    y = train_meta["y"].to_numpy(dtype=np.float64)

    is_rz = train_meta["is_rzepiela"].to_numpy(dtype=bool)
    is_bro5 = train_meta["is_bro5"].to_numpy(dtype=bool)
    is_neut = (
        (train_meta["ph74_charge"] == 0)
        & (train_meta["ph74_pos_centers"] == 0)
        & (train_meta["ph74_neg_centers"] == 0)
    ).to_numpy(dtype=bool)

    slice_masks = {
        "overall": np.ones(len(train_meta), dtype=bool),
        "non_rzepiela": ~is_rz,
        "rzepiela": is_rz,
        "bro5": is_bro5,
        "neutral_ph74": is_neut,
        "charged_ph74": ~is_neut,
    }

    oof_df = train_meta[
        [
            "id",
            "smiles",
            "y",
            "chem_class",
            "is_rzepiela",
            "is_bro5",
            "ph74_charge",
            "butina_cluster",
            "cv_fold",
        ]
    ].copy()

    def _record_entry(
        tier_label: str,
        model_name: str,
        n_feats: int,
        feat_ms: float,
        pred_ms: float,
        wall_s: float,
        oof_pred: np.ndarray,
    ) -> Dict[str, Any]:
        oof_df[f"pred_{tier_label}_{model_name}"] = oof_pred
        metrics_by_slice = {
            slice_name: compute_regression_metrics(y[mask], oof_pred[mask])
            for slice_name, mask in slice_masks.items()
        }
        return {
            "tier": tier_label,
            "model": model_name,
            "n_features": n_feats,
            "cv_scheme": "5-fold StratifiedGroupKFold(butina_cluster)",
            "n_train_oof": int(len(train_meta)),
            "featurize_ms_per_mol": float(feat_ms),
            "predict_ms_per_mol": float(pred_ms),
            "total_ms_per_mol": float(feat_ms + pred_ms),
            "cv_fit_eval_wall_s": float(wall_s),
            "metrics": metrics_by_slice,
        }

    # --- Track A: Pure Physicochemical 2D Tier 0 (no fingerprints) ---
    pure_results: List[Dict[str, Any]] = []
    pure_oof_preds: Dict[str, Tuple[np.ndarray, float, float]] = {}
    for model_name, factory in _make_pure2d_models().items():
        oof_pred, pred_ms, wall_s = _run_oof_cv(X_pure, y, folds, factory)
        pure_oof_preds[model_name] = (oof_pred, pred_ms, wall_s)
        pure_results.append(
            _record_entry(
                "tier0_pure2d",
                model_name,
                len(pure_cols),
                pure_ms_per_mol,
                pred_ms,
                wall_s,
                oof_pred,
            )
        )

    # Pure 2D EqualBlend(LightGBM_reg + SVR_RBF + PLS_3 + ExtraTrees)
    p_blend_comps = ["LightGBM_reg", "SVR_RBF", "PLS_3", "ExtraTrees"]
    p_blend_pred = np.mean([pure_oof_preds[k][0] for k in p_blend_comps], axis=0)
    p_blend_pred_ms = sum(pure_oof_preds[k][1] for k in p_blend_comps)
    p_blend_wall_s = sum(pure_oof_preds[k][2] for k in p_blend_comps)
    pure_results.append(
        _record_entry(
            "tier0_pure2d",
            "EqualBlend_LGB_SVR_PLS3_ET",
            len(pure_cols),
            pure_ms_per_mol,
            p_blend_pred_ms,
            p_blend_wall_s,
            p_blend_pred,
        )
    )
    pure_results.sort(key=lambda r: r["metrics"]["overall"]["spearman_rho"], reverse=True)

    # --- Track B: Full Tier 0 (2D PhysChem + ECFP4/MACCS/RDKitFP) ---
    full_results: List[Dict[str, Any]] = []
    full_oof_preds: Dict[str, Tuple[np.ndarray, float, float]] = {}
    for model_name, factory in _make_full_models().items():
        oof_pred, pred_ms, wall_s = _run_oof_cv(X_full, y, folds, factory)
        full_oof_preds[model_name] = (oof_pred, pred_ms, wall_s)
        full_results.append(
            _record_entry(
                "tier0_full_2d_fp",
                model_name,
                len(full_cols),
                full_ms_per_mol,
                pred_ms,
                wall_s,
                oof_pred,
            )
        )

    comp_pred, comp_pred_ms, comp_wall_s = _run_composite_rbf_tanimoto_svr(
        X_pure, X_fp_bin, y, folds
    )
    full_oof_preds["Composite_RBF_Tanimoto_SVR"] = (comp_pred, comp_pred_ms, comp_wall_s)
    full_results.append(
        _record_entry(
            "tier0_full_2d_fp",
            "Composite_RBF_Tanimoto_SVR",
            len(full_cols),
            full_ms_per_mol,
            comp_pred_ms,
            comp_wall_s,
            comp_pred,
        )
    )

    f_blend_comps = ["PLS_4", "SVR_RBF", "LightGBM_reg"]
    f_blend_pred = np.mean([full_oof_preds[k][0] for k in f_blend_comps], axis=0)
    f_blend_pred_ms = sum(full_oof_preds[k][1] for k in f_blend_comps)
    f_blend_wall_s = sum(full_oof_preds[k][2] for k in f_blend_comps)
    full_results.append(
        _record_entry(
            "tier0_full_2d_fp",
            "EqualBlend_PLS4_SVR_LGB",
            len(full_cols),
            full_ms_per_mol,
            f_blend_pred_ms,
            f_blend_wall_s,
            f_blend_pred,
        )
    )
    full_results.sort(key=lambda r: r["metrics"]["overall"]["spearman_rho"], reverse=True)

    all_results = sorted(
        pure_results + full_results,
        key=lambda r: r["metrics"]["overall"]["spearman_rho"],
        reverse=True,
    )

    # Error analysis on best Pure 2D and best Full Tier 0
    best_pure_name = pure_results[0]["model"]
    best_full_name = full_results[0]["model"]
    best_full_pred = oof_df[f"pred_tier0_full_2d_fp_{best_full_name}"].to_numpy()
    best_pure_pred = oof_df[f"pred_tier0_pure2d_{best_pure_name}"].to_numpy()

    chem_class_analysis: Dict[str, Any] = {}
    for cc, grp in oof_df.groupby("chem_class"):
        idx = grp.index.to_numpy()
        chem_class_analysis[str(cc)] = {
            "n": int(len(idx)),
            "y_mean": float(y[idx].mean()),
            "y_std": float(y[idx].std()),
            "pure2d_best": compute_regression_metrics(y[idx], best_pure_pred[idx]),
            "full_best": compute_regression_metrics(y[idx], best_full_pred[idx]),
        }

    leaderboard: Dict[str, Any] = {
        "dataset": "pampa_subset_500 (train split only; test split untouched)",
        "n_train": int(len(train_meta)),
        "n_train_clusters": int(train_meta["butina_cluster"].nunique()),
        "slice_counts": {k: int(v.sum()) for k, v in slice_masks.items()},
        "n_pure2d_features": len(pure_cols),
        "n_full_2d_fp_features": len(full_cols),
        "pure2d_feature_names": pure_cols,
        "pure2d_featurize_ms_per_mol": float(pure_ms_per_mol),
        "full_2d_fp_featurize_ms_per_mol": float(full_ms_per_mol),
        "best_pure2d": pure_results[0],
        "best_full_2d_fp": full_results[0],
        "pure2d_leaderboard": pure_results,
        "full_2d_fp_leaderboard": full_results,
        "leaderboard": all_results,
        "error_analysis_by_chem_class": chem_class_analysis,
    }

    lb_path = out_dir / "leaderboard.json"
    oof_path = out_dir / "tier0_oof_predictions.csv"
    lb_path.write_text(json.dumps(leaderboard, indent=2) + "\n")
    oof_df.to_csv(oof_path, index=False)

    return leaderboard


if __name__ == "__main__":
    lb = run_tier0_oof_baseline()
    summary = {
        "pure2d_ms_per_mol": round(lb["pure2d_featurize_ms_per_mol"], 3),
        "full_2d_fp_ms_per_mol": round(lb["full_2d_fp_featurize_ms_per_mol"], 3),
        "pure2d": [
            {
                "model": r["model"],
                "ms_per_mol": round(r["total_ms_per_mol"], 2),
                **{k: round(v, 3) if isinstance(v, float) else v for k, v in r["metrics"]["overall"].items()},
                "non_rz_rho": round(r["metrics"]["non_rzepiela"]["spearman_rho"], 3),
                "rz_rho": round(r["metrics"]["rzepiela"]["spearman_rho"], 3),
                "bro5_rho": round(r["metrics"]["bro5"]["spearman_rho"], 3),
                "neut_rho": round(r["metrics"]["neutral_ph74"]["spearman_rho"], 3),
                "chg_rho": round(r["metrics"]["charged_ph74"]["spearman_rho"], 3),
            }
            for r in lb["pure2d_leaderboard"]
        ],
        "full_2d_fp": [
            {
                "model": r["model"],
                "ms_per_mol": round(r["total_ms_per_mol"], 2),
                **{k: round(v, 3) if isinstance(v, float) else v for k, v in r["metrics"]["overall"].items()},
                "non_rz_rho": round(r["metrics"]["non_rzepiela"]["spearman_rho"], 3),
                "rz_rho": round(r["metrics"]["rzepiela"]["spearman_rho"], 3),
                "bro5_rho": round(r["metrics"]["bro5"]["spearman_rho"], 3),
                "neut_rho": round(r["metrics"]["neutral_ph74"]["spearman_rho"], 3),
                "chg_rho": round(r["metrics"]["charged_ph74"]["spearman_rho"], 3),
            }
            for r in lb["full_2d_fp_leaderboard"]
        ],
        "error_analysis_by_chem_class": lb["error_analysis_by_chem_class"],
    }
    print(json.dumps(summary, indent=2))
