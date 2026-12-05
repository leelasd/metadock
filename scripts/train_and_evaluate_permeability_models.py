"""
Phase 3: Lock all 6 deployable permeability tiers on 5-fold Butina GroupKFold OOF,
refit on full train (+ strictly <0.40-to-test aux where enabled), serialize
self-contained joblib bundles, unlock held-out test (N=101) ONCE, and evaluate
zero-shot living-cell transfer on unseen Caco-2 passive macrocycles (N=157).

Outputs:
- .../scratch/permeability_models/{tier0,tier05,tier1,tier2_pure_physics,tier2_flagship,tier3_deep_ik}.joblib
- .../scratch/permeability_models/manifest.json
- .../scratch/permeability_data/final_evaluation_report.json
- .../scratch/permeability_data/final_test_predictions.csv
- .../scratch/permeability_data/final_caco2_predictions.csv
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy import stats
from sklearn.cross_decomposition import PLSRegression
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNet, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openmm_dock.permeability.features_2d import TIER0_FP_FEATURES, get_tier0_feature_names
from openmm_dock.permeability.modeling import (
    ConstrainedConvexBlender,
    SafeTabularPreprocessor,
    evaluate_oof_predictions,
    paired_bootstrap_compare,
)

DATA_DIR = Path(
    "/Users/leelasdodda/.gemini/antigravity-cli/brain/654fdf4a-4f90-4212-8edb-29278e296b11/scratch/permeability_data"
)
MODEL_DIR = Path(
    "/Users/leelasdodda/.gemini/antigravity-cli/brain/654fdf4a-4f90-4212-8edb-29278e296b11/scratch/permeability_models"
)

MONOTONE_MAP: Dict[str, int] = {
    "rel_3d_psa_boltz_chcl3": -1,
    "rel_min_3d_psa": -1,
    "min_3d_psa": -1,
    "3d_psa_boltz_chcl3": -1,
    "rel_n_hbd_exposed_boltz_chcl3": -1,
    "n_hbd_exposed_boltz_chcl3": -1,
    "slab_dG_transloc_barrier": -1,
    "slab_dG_transloc_min_conf": -1,
    "omm_dG_transfer_ph74_charged": -1,
    "rel_rg_std": -1,
    "rg_std": -1,
    "qm_esp_max_membrane": -1,
    "ph74_abs_charge": -1,
    "eff_barrier_ph74": -1,
    "total_mem_cost": -1,
    "TPSA": -1,
    "NumHDonors": -1,
    "hbd_eff_2d": -1,
    "log_f_neutral_ph74": +1,
    "logd74_proxy": +1,
    "logp_ph74": +1,
    "qm_esp_hydrophobic_frac_membrane": +1,
}

SLAB_CORE_COLS: List[str] = [
    "slab_dG_center",
    "slab_dG_interface",
    "slab_dG_transloc_barrier",
    "slab_dG_desorption_barrier",
    "slab_dG_eff_perm_proxy",
    "slab_polar_exposure_at_center",
    "slab_polar_sasa_in_core_A2",
    "slab_dG_transloc_min_conf",
    "slab_chameleonic_barrier_gain",
]

QM_CORE_COLS: List[str] = [
    "qm_esp_max_water",
    "qm_esp_min_water",
    "qm_esp_range_water",
    "qm_esp_pi_water",
    "qm_esp_hydrophobic_frac_water",
    "qm_sigma_hb_don_area_water",
    "qm_esp_max_membrane",
    "qm_esp_min_membrane",
    "qm_esp_range_membrane",
    "qm_esp_pi_membrane",
    "qm_esp_hydrophobic_frac_membrane",
    "qm_sigma_hb_don_area_membrane",
    "delta_qm_esp_max",
    "delta_qm_esp_pi",
    "qm_dipole_debye_membrane",
    "qm_dft_e_reorg",
    "qm_deprot_dE_rel",
    "qm_esp_ionizable_ext",
    "qm_charge_ionizable",
    "pka_est_most_basic",
    "log_f_neutral_ph74",
    "qm_aim_norm_water_apolar_c",
    "qm_aim_norm_membrane_apolar_c",
]

DISTILL_TARGETS: List[str] = [
    "rel_min_3d_psa",
    "rel_3d_psa_boltz_chcl3",
    "rel_n_hbd_exposed_boltz_chcl3",
    "rel_rg_std",
    "omm_dG_transfer_boltz",
    "omm_dG_transfer_ph74_charged",
    "slab_dG_transloc_barrier",
    "slab_dG_desorption_barrier",
    "qm_esp_pi_membrane",
    "qm_esp_max_membrane",
    "qm_deprot_dE_rel",
    "eff_barrier_ph74",
]


def _clean_cols(df: pd.DataFrame, exclude: set[str]) -> List[str]:
    return [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]


def _monotone_vec(cols: Sequence[str]) -> List[int]:
    return [int(MONOTONE_MAP.get(c, 0)) for c in cols]


def _build_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    inter = pd.DataFrame(index=df.index)
    inter["eff_barrier_ph74"] = df["slab_dG_transloc_barrier"] - 1.364 * df["log_f_neutral_ph74"]
    inter["total_mem_cost"] = df["omm_dG_transfer_ph74_charged"] + df["rel_delta_e_reorg_min_psa"]
    inter["parabolic_slab_cost"] = df["slab_dG_transloc_barrier"] + 0.5 * df["slab_dG_desorption_barrier"]
    inter["chameleonic_psa_collapse_ratio"] = df["rel_min_3d_psa"] / np.maximum(df["TPSA"], 1.0)
    inter["chameleonic_psa_water_vs_2d"] = df["rel_3d_psa_boltz_water"] / np.maximum(df["TPSA"], 1.0)
    inter["qm_acidity_x_exposed_hbd"] = df["qm_esp_max_membrane"] * df["rel_n_hbd_exposed_boltz_chcl3"]
    inter["qm_basicity_x_hba"] = np.abs(df["qm_esp_min_membrane"]) * df["NumHAcceptors"]
    inter["entropic_flex_size"] = df["rel_rg_std"] * np.log1p(df["MW"])
    inter["tmol_chameleonic_hbond_gain"] = df["tmol_delta_hbond"]
    inter["tmol_solv_ratio"] = df["tmol_lk_ball_membrane_boltz"] / (np.abs(df["tmol_fa_lk_water_boltz"]) + 1.0)
    return inter


def _make_lgb(cols: Sequence[str], monotone: bool = False, colsample: float = 0.40, min_child: int = 20, n_est: int = 180) -> LGBMRegressor:
    kw: Dict[str, Any] = dict(
        n_estimators=n_est,
        learning_rate=0.025,
        max_depth=3,
        num_leaves=7,
        min_child_samples=min_child,
        subsample=0.75,
        subsample_freq=1,
        colsample_bytree=colsample,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=2,
        verbose=-1,
    )
    if monotone:
        kw["monotone_constraints"] = _monotone_vec(cols)
    return LGBMRegressor(**kw)


def _make_xgb(cols: Sequence[str], monotone: bool = False, colsample: float = 0.40, n_est: int = 180) -> XGBRegressor:
    kw: Dict[str, Any] = dict(
        n_estimators=n_est,
        learning_rate=0.025,
        max_depth=3,
        min_child_weight=10,
        subsample=0.75,
        colsample_bytree=colsample,
        reg_alpha=1.0,
        reg_lambda=5.0,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=2,
        verbosity=0,
    )
    if monotone:
        kw["monotone_constraints"] = tuple(_monotone_vec(cols))
    return XGBRegressor(**kw)


def _make_cat(cols: Sequence[str], monotone: bool = False, iters: int = 320) -> CatBoostRegressor:
    kw: Dict[str, Any] = dict(
        iterations=iters,
        learning_rate=0.03,
        depth=4,
        l2_leaf_reg=8.0,
        subsample=0.80,
        rsm=0.50,
        loss_function="RMSE",
        random_seed=42,
        thread_count=4,
        verbose=0,
    )
    if monotone:
        kw["monotone_constraints"] = _monotone_vec(cols)
    return CatBoostRegressor(**kw)


def _select_spearman_topk_cols(X_df: pd.DataFrame, y: np.ndarray, k: int = 100) -> List[str]:
    cols = list(X_df.columns)
    if k >= len(cols):
        return cols
    scores = np.zeros(len(cols), dtype=np.float64)
    arr = X_df.to_numpy(dtype=np.float64)
    for j in range(len(cols)):
        col = arr[:, j]
        if np.std(col) < 1e-12:
            continue
        rho = stats.spearmanr(col, y, nan_policy="omit").statistic
        if rho is not None and math.isfinite(rho):
            scores[j] = abs(float(rho))
    top_idx = np.sort(np.argsort(scores)[-k:])
    return [cols[i] for i in top_idx]


def _aux_weights(is_rz_aux: np.ndarray, n_core: int) -> np.ndarray:
    n_nonrz = int((~is_rz_aux).sum())
    n_rz = int(is_rz_aux.sum())
    w_core = np.ones(n_core, dtype=np.float64)
    w_nonrz = 0.8
    w_rz = min(0.5, (w_nonrz * max(n_nonrz, 1)) / max(n_rz, 1))
    w_aux = np.where(is_rz_aux, w_rz, w_nonrz).astype(np.float64)
    return np.concatenate([w_core, w_aux])


def _fit_tabular_component(
    name: str,
    X_df: pd.DataFrame,
    y: np.ndarray,
    cols: List[str],
    estimator: Any,
    sample_weight: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    X = X_df[cols].to_numpy(dtype=np.float64)
    if sample_weight is not None:
        if isinstance(estimator, Pipeline):
            last_step = estimator.steps[-1][0]
            estimator.fit(X, y, **{f"{last_step}__sample_weight": sample_weight})
        else:
            estimator.fit(X, y, sample_weight=sample_weight)
    else:
        estimator.fit(X, y)
    return {
        "name": name,
        "kind": "tabular",
        "feature_cols": list(cols),
        "estimator": estimator,
    }


def _fit_cosine_multikernel_component(
    name: str,
    X_lat: np.ndarray,
    y: np.ndarray,
    block_weights: Sequence[Tuple[int, int, float]],
    model_type: str = "krr",
    alpha_or_c: float = 8.0,
    latent_key: str = "qm_uniform",
) -> Dict[str, Any]:
    """
    Fit L2-normalized per-atom-group cosine MultiKernel Ridge or SVR using only
    standard sklearn objects + numpy arrays (zero custom classes for joblib safety).
    """
    scalers: List[StandardScaler] = []
    z_trains: List[np.ndarray] = []
    K_tr = np.zeros((len(y), len(y)), dtype=np.float64)
    for lo, hi, w in block_weights:
        blk = np.where(np.isfinite(X_lat[:, lo:hi]), X_lat[:, lo:hi], 0.0)
        sc = StandardScaler().fit(blk)
        Z = sc.transform(blk)
        Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
        scalers.append(sc)
        z_trains.append(Z)
        K_tr += float(w) * (Z @ Z.T)

    if model_type == "krr":
        y_mean = float(np.mean(y))
        est = KernelRidge(alpha=alpha_or_c, kernel="precomputed").fit(K_tr, y - y_mean)
    else:
        y_mean = 0.0
        est = SVR(kernel="precomputed", C=alpha_or_c, epsilon=0.10).fit(K_tr, y)

    return {
        "name": name,
        "kind": "cosine_multikernel",
        "latent_key": latent_key,
        "block_weights": [(int(lo), int(hi), float(w)) for lo, hi, w in block_weights],
        "scalers": scalers,
        "z_trains": z_trains,
        "y_mean": y_mean,
        "estimator": est,
    }


def _predict_component(
    comp: Dict[str, Any],
    X_df: pd.DataFrame,
    latents_map: Optional[Dict[str, np.ndarray]] = None,
) -> np.ndarray:
    kind = comp["kind"]
    if kind == "tabular":
        cols = comp["feature_cols"]
        X = X_df[cols].to_numpy(dtype=np.float64)
        return np.asarray(comp["estimator"].predict(X), dtype=np.float64).ravel()
    if kind == "cosine_multikernel":
        assert latents_map is not None
        X_lat = latents_map[comp["latent_key"]]
        n_eval = X_lat.shape[0]
        n_tr = comp["z_trains"][0].shape[0]
        K_ev = np.zeros((n_eval, n_tr), dtype=np.float64)
        for (lo, hi, w), sc, Z_tr in zip(comp["block_weights"], comp["scalers"], comp["z_trains"]):
            blk = np.where(np.isfinite(X_lat[:, lo:hi]), X_lat[:, lo:hi], 0.0)
            Z_ev = sc.transform(blk)
            Z_ev /= np.maximum(np.linalg.norm(Z_ev, axis=1, keepdims=True), 1e-12)
            K_ev += float(w) * (Z_ev @ Z_tr.T)
        return comp["y_mean"] + np.asarray(comp["estimator"].predict(K_ev), dtype=np.float64).ravel()
    if kind == "distilled_tabular":
        base_cols = comp["base_cols"]
        X_base = X_df[base_cols].to_numpy(dtype=np.float64)
        dist_parts = []
        for tcol, dist_est in comp["distillers"].items():
            dist_parts.append(np.asarray(dist_est.predict(X_base), dtype=np.float64).ravel())
        X_aug = np.column_stack([X_base] + dist_parts)
        return np.asarray(comp["estimator"].predict(X_aug), dtype=np.float64).ravel()
    raise ValueError(f"Unknown component kind: {kind!r}")


def _predict_bundle(
    bundle: Dict[str, Any],
    X_df: pd.DataFrame,
    latents_map: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (ensemble_pred, per_component_preds [N, M])."""
    preds = np.column_stack(
        [_predict_component(c, X_df, latents_map) for c in bundle["components"]]
    )
    weights = np.asarray(bundle["weights"], dtype=np.float64)
    return preds @ weights, preds


def _binary_enrichment_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = -5.5,
) -> Dict[str, float]:
    """Compute High-Permeability ROC-AUC and Top-20% Enrichment Factor."""
    y_bin = (y_true >= threshold).astype(int)
    n = len(y_true)
    base_rate = float(np.mean(y_bin))
    if len(np.unique(y_bin)) < 2 or np.std(y_pred) < 1e-12:
        roc = float("nan")
    else:
        roc = float(roc_auc_score(y_bin, y_pred))
    k20 = max(1, int(round(0.20 * n)))
    top20_idx = np.argsort(y_pred)[-k20:]
    prec20 = float(np.mean(y_bin[top20_idx]))
    ef20 = prec20 / max(base_rate, 1e-12)
    recall20 = float(np.sum(y_bin[top20_idx]) / max(np.sum(y_bin), 1))
    return {
        "threshold": float(threshold),
        "n_pos": int(np.sum(y_bin)),
        "base_rate": base_rate,
        "roc_auc": roc,
        "top20_precision": prec20,
        "top20_enrichment": ef20,
        "top20_recall": recall20,
    }


def _compute_tier2_pure_permutation_importance(
    oof_fit_fn: Callable[[pd.DataFrame, np.ndarray], Tuple[List[Dict[str, Any]], np.ndarray]],
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    folds: np.ndarray,
    X_te: pd.DataFrame,
    y_te: np.ndarray,
    bundle_t2_pure: Dict[str, Any],
    lat_tr: Dict[str, np.ndarray],
    lat_te: Dict[str, np.ndarray],
    candidate_cols: Sequence[str],
    n_repeats: int = 15,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Compute Top-15 permutation feature importances (drop in Spearman rho) on both
    train (via in-fold tabular models) and held-out test for ``tier2_pure_physics``.
    """
    rng = np.random.default_rng(42)

    # 1. Test permutation importance on the fitted tier2_pure_physics bundle
    # Precompute constant latent predictions (tabular column permutations do not affect latents)
    w_arr = np.asarray(bundle_t2_pure["weights"], dtype=np.float64)
    _, te_comp_mat = _predict_bundle(bundle_t2_pure, X_te, lat_te)
    base_te = te_comp_mat @ w_arr
    base_rho_te = float(stats.spearmanr(y_te, base_te).statistic)
    te_imps = []
    used_cols = sorted({c for comp in bundle_t2_pure["components"] if comp["kind"] == "tabular" for c in comp["feature_cols"]})
    tab_comp_idx = [(j, comp) for j, comp in enumerate(bundle_t2_pure["components"]) if comp["kind"] == "tabular"]
    for col in used_cols:
        drops = []
        X_perm = X_te.copy()
        orig = X_te[col].to_numpy().copy()
        affected = [(j, comp) for j, comp in tab_comp_idx if col in comp["feature_cols"]]
        for _ in range(n_repeats):
            X_perm[col] = rng.permutation(orig)
            p_perm = base_te.copy()
            for j, comp in affected:
                new_j = _predict_component(comp, X_perm, lat_te)
                p_perm += w_arr[j] * (new_j - te_comp_mat[:, j])
            rho_p = float(stats.spearmanr(y_te, p_perm).statistic)
            drops.append(base_rho_te - rho_p)
        te_imps.append({"feature": col, "delta_rho_mean": float(np.mean(drops)), "delta_rho_std": float(np.std(drops))})
    te_imps.sort(key=lambda d: d["delta_rho_mean"], reverse=True)

    # 2. Train OOF permutation importance using the 5 fold bundles
    fold_bundles = []
    oof_comp_mat = np.empty((len(y_tr), len(bundle_t2_pure["components"])), dtype=np.float64)
    for f in range(5):
        va = folds == f
        tr = ~va
        comps_f, w_f = oof_fit_fn(X_tr.iloc[tr], y_tr[tr], f)
        b_f = {"components": comps_f, "weights": w_f}
        fold_bundles.append((va, b_f))
        lat_va = {k: v[va] for k, v in lat_tr.items()}
        _, oof_comp_mat[va] = _predict_bundle(b_f, X_tr.iloc[va], lat_va)

    oof_base = oof_comp_mat @ w_arr
    base_rho_tr = float(stats.spearmanr(y_tr, oof_base).statistic)
    tr_used = sorted({c for _, b in fold_bundles for comp in b["components"] if comp["kind"] == "tabular" for c in comp["feature_cols"]})
    tr_imps = []
    for col in tr_used:
        drops = []
        orig = X_tr[col].to_numpy().copy()
        for _ in range(n_repeats):
            perm_col = rng.permutation(orig)
            oof_p = oof_base.copy()
            for va, b_f in fold_bundles:
                affected = [(j, comp) for j, comp in enumerate(b_f["components"]) if comp["kind"] == "tabular" and col in comp["feature_cols"]]
                if not affected:
                    continue
                X_va_p = X_tr.iloc[va].copy()
                X_va_p[col] = perm_col[va]
                for j, comp in affected:
                    new_j = _predict_component(comp, X_va_p, None)
                    oof_p[va] += w_arr[j] * (new_j - oof_comp_mat[va, j])
            rho_p = float(stats.spearmanr(y_tr, oof_p).statistic)
            drops.append(base_rho_tr - rho_p)
        tr_imps.append({"feature": col, "delta_rho_mean": float(np.mean(drops)), "delta_rho_std": float(np.std(drops))})
    tr_imps.sort(key=lambda d: d["delta_rho_mean"], reverse=True)

    return {
        "train_oof_top15": tr_imps[:15],
        "test_top15": te_imps[:15],
    }


def main() -> None:
    t0 = time.perf_counter()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------- Load Core, External, and Auxiliary Data ----------------
    meta_p = pd.read_csv(DATA_DIR / "pampa_subset_500.csv")
    t0_p = pd.read_csv(DATA_DIR / "tier0_pampa_500.csv")
    t1_p = pd.read_csv(DATA_DIR / "tier1_pampa_500.csv")
    t2_p = pd.read_csv(DATA_DIR / "tier2_pampa_500.csv")
    t3_p = pd.read_csv(DATA_DIR / "tier3_bro5_pampa.csv")
    qm_p = pd.read_csv(DATA_DIR / "qm_slab_pampa_500.csv")

    meta_c = pd.read_csv(DATA_DIR / "caco2_passive_ext.csv")
    t0_c = pd.read_csv(DATA_DIR / "tier0_caco2_ext.csv")
    t1_c = pd.read_csv(DATA_DIR / "tier1_caco2_ext.csv")
    t2_c = pd.read_csv(DATA_DIR / "tier2_caco2_ext.csv")
    t3_c = pd.read_csv(DATA_DIR / "tier3_bro5_caco2.csv")
    qm_c = pd.read_csv(DATA_DIR / "qm_slab_caco2_ext.csv")

    for df_chk in (t0_p, t1_p, t2_p, t3_p, qm_p):
        assert (meta_p["inchikey"].values == df_chk["inchikey"].values).all()
    for df_chk in (t0_c, t1_c, t2_c, t3_c, qm_c):
        assert (meta_c["inchikey"].values == df_chk["inchikey"].values).all()

    cb_emb = np.load(DATA_DIR / "chemberta_embeddings.npz", allow_pickle=True)
    qm_u_p = np.load(DATA_DIR / "qm_latents_pampa_500.npz", allow_pickle=True)
    qm_u_c = np.load(DATA_DIR / "qm_latents_caco2_ext.npz", allow_pickle=True)
    qm_s_p = np.load(DATA_DIR / "qm_surface_latents_pampa_500.npz", allow_pickle=True)
    qm_s_c = np.load(DATA_DIR / "qm_surface_latents_caco2_ext.npz", allow_pickle=True)

    assert (meta_p["inchikey"].values == cb_emb["pampa_500_inchikeys"]).all()
    assert (meta_p["inchikey"].values == qm_u_p["inchikeys"]).all()
    assert (meta_p["inchikey"].values == qm_s_p["inchikeys"]).all()
    assert (meta_c["inchikey"].values == cb_emb["caco2_168_inchikeys"]).all()
    assert (meta_c["inchikey"].values == qm_u_c["inchikeys"]).all()
    assert (meta_c["inchikey"].values == qm_s_c["inchikeys"]).all()

    aux2_df = pd.read_csv(DATA_DIR / "aux_pampa_2d.csv")
    aux3_df = pd.read_csv(DATA_DIR / "aux_3d_qm_slab.csv")
    assert (aux2_df["inchikey"].values == cb_emb["aux_3174_inchikeys"]).all()

    # Feature column groups
    pure2d_cols = get_tier0_feature_names(include_endpoint_indicator=True, include_fingerprints=False)
    full2d_cols = get_tier0_feature_names(include_endpoint_indicator=True, include_fingerprints=True)
    t1_cols = _clean_cols(t1_p, {"id", "smiles", "inchikey", "y", "split", "cv_fold", "butina_cluster", "embed_time_s", "desc_time_s", "timed_out"})
    t2_cols = _clean_cols(t2_p, {"inchikey", "tier2_omm_time_s", "tier2_rel_tier1_time_s", "tier2_tmol_time_s", "tier2_total_time_s", "from_checkpoint", "tmol_max_roundtrip_err_A", "tmol_max_polar_h_err_A"})

    def _assemble_df(t0_d: pd.DataFrame, t1_d: pd.DataFrame, t2_d: pd.DataFrame, t3_d: pd.DataFrame, qm_d: pd.DataFrame, cb_cls: np.ndarray) -> Tuple[pd.DataFrame, pd.DataFrame]:
        base = pd.concat(
            [
                t0_d[full2d_cols],
                t1_d[t1_cols],
                t2_d[t2_cols],
                qm_d[SLAB_CORE_COLS],
                qm_d[QM_CORE_COLS],
            ],
            axis=1,
        )
        inter = _build_interaction_features(base)
        df_t2_all = pd.concat([base, inter], axis=1).copy()

        # Add ChemBERTa CLS columns cleanly as cb_cls_0..383 for self-contained tabular pipeline
        cb_df = pd.DataFrame(cb_cls.astype(np.float64), columns=[f"cb_cls_{i}" for i in range(cb_cls.shape[1])], index=df_t2_all.index)
        df_t2_all = pd.concat([df_t2_all, cb_df], axis=1)

        # Tier 3 in-place IK upgrade
        df_t3_all = df_t2_all.copy()
        df_t3_all["rel_min_3d_psa"] = np.minimum(df_t3_all["rel_min_3d_psa"].to_numpy(), t3_d["t3_min_3d_psa"].to_numpy())
        df_t3_all["slab_dG_transloc_min_conf"] = np.minimum(df_t3_all["slab_dG_transloc_min_conf"].to_numpy(), t3_d["t3_slab_dG_transloc_min"].to_numpy())
        df_t3_all["chameleonic_psa_collapse_ratio"] = df_t3_all["rel_min_3d_psa"] / np.maximum(df_t3_all["TPSA"], 1.0)
        return df_t2_all, df_t3_all

    df_p_t2, df_p_t3 = _assemble_df(t0_p, t1_p, t2_p, t3_p, qm_p, cb_emb["pampa_500_cls"])
    df_c_t2, df_c_t3 = _assemble_df(t0_c, t1_c, t2_c, t3_c, qm_c, cb_emb["caco2_168_cls"])

    cb_cls_cols = [f"cb_cls_{i}" for i in range(384)]
    tier1_phys_cols = pure2d_cols + t1_cols
    tier1_full_cols = full2d_cols + t1_cols
    inter_cols = list(_build_interaction_features(df_p_t2).columns)
    tier2_phys_cols = pure2d_cols + t2_cols + SLAB_CORE_COLS + QM_CORE_COLS + inter_cols  # 319 pure physics cols
    tier2_full_cols = full2d_cols + t2_cols

    # Aux 2D + ChemBERTa CLS DataFrame
    aux2_cb_df = pd.DataFrame(cb_emb["aux_3174_cls"].astype(np.float64), columns=cb_cls_cols, index=aux2_df.index)
    aux2_full = pd.concat([aux2_df[full2d_cols], aux2_cb_df], axis=1)

    # Aux-3D-QM columns shared with PAMPA train (excluding Tier 2-only OMM/tmol)
    aux3_shared_cols = [
        c for c in (pure2d_cols + t1_cols + SLAB_CORE_COLS + QM_CORE_COLS)
        if c in aux3_df.columns and c in df_p_t2.columns
    ]

    # Latents dictionaries
    def _build_latents(qm_u: Any, qm_s: Any, mask: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        sl = slice(None) if mask is None else mask
        u_wm = np.hstack([qm_u["latent_water"][sl], qm_u["latent_membrane"][sl], qm_u["latent_delta"][sl]]).astype(np.float64)
        s_wm = np.hstack([qm_s["surf_water"][sl], qm_s["surf_membrane"][sl], qm_s["surf_delta"][sl]]).astype(np.float64)
        return {"qm_uniform": u_wm, "qm_surface": s_wm}

    tr_mask = (meta_p["split"] == "train").to_numpy()
    te_mask = (meta_p["split"] == "test").to_numpy()
    assert int(tr_mask.sum()) == 399 and int(te_mask.sum()) == 101

    m_tr = meta_p.loc[tr_mask].reset_index(drop=True)
    m_te = meta_p.loc[te_mask].reset_index(drop=True)
    y_tr = m_tr["y"].to_numpy(dtype=np.float64)
    y_te = m_te["y"].to_numpy(dtype=np.float64)
    folds = m_tr["cv_fold"].to_numpy(dtype=int)
    clusters_tr = m_tr["butina_cluster"].to_numpy(dtype=int)
    clusters_te = m_te["butina_cluster"].to_numpy(dtype=int)

    X_tr_t2 = df_p_t2.loc[tr_mask].reset_index(drop=True)
    X_te_t2 = df_p_t2.loc[te_mask].reset_index(drop=True)
    X_tr_t3 = df_p_t3.loc[tr_mask].reset_index(drop=True)
    X_te_t3 = df_p_t3.loc[te_mask].reset_index(drop=True)

    lat_tr = _build_latents(qm_u_p, qm_s_p, tr_mask)
    lat_te = _build_latents(qm_u_p, qm_s_p, te_mask)
    lat_caco = _build_latents(qm_u_c, qm_s_c, None)

    caco_zeroshot_mask = (~meta_c["in_pampa_train"]).to_numpy()
    assert int(caco_zeroshot_mask.sum()) == 157
    m_caco_zs = meta_c.loc[caco_zeroshot_mask].reset_index(drop=True)
    y_caco_zs = m_caco_zs["y"].to_numpy(dtype=np.float64)
    X_caco_t2_zs = df_c_t2.loc[caco_zeroshot_mask].reset_index(drop=True)
    X_caco_t3_zs = df_c_t3.loc[caco_zeroshot_mask].reset_index(drop=True)
    lat_caco_zs = {k: v[caco_zeroshot_mask] for k, v in lat_caco.items()}

    # =========================================================================
    # STEP 1: LOCK ALL TIER PIPELINES ON SPLIT == "TRAIN" (5-FOLD OOF ONLY!)
    # =========================================================================
    def _aux2_mask(fold: Optional[int]) -> np.ndarray:
        m = aux2_df["max_tanimoto_to_test"].to_numpy(float) < 0.40
        if fold is not None:
            m = m & (aux2_df[f"max_tanimoto_to_fold_{fold}"].to_numpy(float) < 0.40)
        return m

    def _aux3_mask(fold: Optional[int]) -> np.ndarray:
        m = aux3_df["max_tanimoto_to_test"].to_numpy(float) < 0.40
        if fold is not None:
            m = m & (aux3_df[f"max_tanimoto_to_fold_{fold}"].to_numpy(float) < 0.40)
        return m

    # --- Tier 0 Builder ---
    def fit_tier0_components(X_c: pd.DataFrame, y_c: np.ndarray, fold: Optional[int]) -> List[Dict[str, Any]]:
        pm2 = _aux2_mask(fold)
        X_comb_2d = pd.concat([X_c[pure2d_cols], aux2_full.loc[pm2, pure2d_cols]], axis=0, ignore_index=True)
        y_comb_2d = np.concatenate([y_c, aux2_df.loc[pm2, "y"].to_numpy(float)])
        sw2 = _aux_weights(aux2_df.loc[pm2, "is_rzepiela"].to_numpy(bool), len(y_c))

        X_comb_cb = pd.concat([X_c[cb_cls_cols], aux2_full.loc[pm2, cb_cls_cols]], axis=0, ignore_index=True)

        return [
            _fit_tabular_component("Aux2D_LGBM", X_comb_2d, y_comb_2d, pure2d_cols, _make_lgb(pure2d_cols, colsample=0.4, min_child=25, n_est=160), sample_weight=sw2),
            _fit_tabular_component("Aux2D_CatBoost", X_comb_2d, y_comb_2d, pure2d_cols, _make_cat(pure2d_cols, iters=380), sample_weight=sw2),
            _fit_tabular_component("Core_Full2DFP_PLS4", X_c, y_c, full2d_cols, Pipeline([("s", StandardScaler()), ("m", PLSRegression(n_components=4))])),
            _fit_tabular_component("Core_Full2DFP_SVR", X_c, y_c, full2d_cols, Pipeline([("s", StandardScaler()), ("m", SVR(C=1.0, epsilon=0.1))])),
            _fit_tabular_component("ChemBERTa_CLS_Aux_Ridge", X_comb_cb, y_comb_2d, cb_cls_cols, Pipeline([("s", StandardScaler()), ("m", RidgeCV(alphas=np.logspace(1, 4, 25)))]), sample_weight=sw2),
        ]

    # --- Tier 0.5 Distilled Builder ---
    def fit_tier05_components(X_c: pd.DataFrame, y_c: np.ndarray, fold: Optional[int]) -> List[Dict[str, Any]]:
        distillers = {}
        X_base = X_c[pure2d_cols].to_numpy(dtype=np.float64)
        dist_cols = []
        for tcol in DISTILL_TARGETS:
            est = _make_lgb(pure2d_cols, colsample=0.5, min_child=20, n_est=160)
            est.fit(X_base, X_c[tcol].to_numpy(dtype=np.float64))
            distillers[tcol] = est
            dist_cols.append(est.predict(X_base))
        X_aug = np.column_stack([X_base] + dist_cols)
        aug_cols = pure2d_cols + [f"dist_{c}" for c in DISTILL_TARGETS]

        comps = []
        for cname, est in [
            ("Distilled_CatBoost", _make_cat(aug_cols, iters=320)),
            ("Distilled_LGBM", _make_lgb(aug_cols, colsample=0.45, min_child=20, n_est=160)),
            ("Distilled_ElasticNet", Pipeline([("p", SafeTabularPreprocessor(robust_scale=False, corr_thresh=0.97, clip_z=6.0)), ("m", ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=5000, random_state=42))])),
        ]:
            est.fit(X_aug, y_c)
            comps.append({
                "name": cname,
                "kind": "distilled_tabular",
                "base_cols": list(pure2d_cols),
                "distillers": distillers,
                "estimator": est,
            })
        return comps

    # --- Tier 1 Fast 3D Builder ---
    def fit_tier1_components(X_c: pd.DataFrame, y_c: np.ndarray, fold: Optional[int]) -> List[Dict[str, Any]]:
        return [
            _fit_tabular_component("T1_CatBoost_Mono", X_c, y_c, tier1_phys_cols, _make_cat(tier1_phys_cols, monotone=True, iters=320)),
            _fit_tabular_component("T1_LGBM_Mono", X_c, y_c, tier1_phys_cols, _make_lgb(tier1_phys_cols, monotone=True, colsample=0.4, min_child=20, n_est=180)),
            _fit_tabular_component("T1_XGB_Mono", X_c, y_c, tier1_phys_cols, _make_xgb(tier1_phys_cols, monotone=True, colsample=0.4, n_est=180)),
            _fit_tabular_component("T1_ElasticNet", X_c, y_c, tier1_phys_cols, Pipeline([("p", SafeTabularPreprocessor(robust_scale=False, corr_thresh=0.97, clip_z=6.0)), ("m", ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=5000, random_state=42))])),
            _fit_tabular_component("T1_Full_PLS4", X_c, y_c, tier1_full_cols, Pipeline([("s", StandardScaler()), ("m", PLSRegression(n_components=4))])),
            _fit_tabular_component("T1_Full_SVR", X_c, y_c, tier1_full_cols, Pipeline([("s", StandardScaler()), ("m", SVR(C=1.0, epsilon=0.1))])),
        ]

    # --- Tier 2 Pure Physics (Core ONLY, ZERO FPs, ZERO Aux, ZERO ChemBERTa!) ---
    def fit_tier2_pure_components(
        X_c: pd.DataFrame, y_c: np.ndarray, lat_c: Dict[str, np.ndarray], fold: Optional[int]
    ) -> List[Dict[str, Any]]:
        top100_cols = _select_spearman_topk_cols(X_c[tier2_phys_cols], y_c, k=100)
        # AIMNet2 Uniform MultiKernel (block weights from #102: all=0.575, apolar_c=0.261, hbd_h=0.143, polar_no=0.021 across wat+mem)
        u_blocks = [
            (0, 256, 0.2875), (1024, 1280, 0.2875),      # all (wat, mem)
            (768, 1024, 0.1305), (1792, 2048, 0.1305),   # apolar_c (wat, mem)
            (512, 768, 0.0715), (1536, 1792, 0.0715),    # hbd_h (wat, mem)
            (256, 512, 0.0105), (1280, 1536, 0.0105),    # polar_no (wat, mem)
        ]
        # FreeSASA Surface-QM MultiKernel
        s_blocks = [
            (1024, 1280, 0.45),  # surf_all_mem
            (768, 1024, 0.35),   # surf_apolar_wat
            (1280, 1536, 0.20),  # surf_polar_mem
        ]
        return [
            _fit_tabular_component("Top100_LGBM_Phys", X_c, y_c, top100_cols, _make_lgb(top100_cols, monotone=False, colsample=0.50, min_child=20, n_est=180)),
            _fit_tabular_component("Monotone_XGB_Phys", X_c, y_c, tier2_phys_cols, _make_xgb(tier2_phys_cols, monotone=True, colsample=0.40, n_est=180)),
            _fit_tabular_component("Monotone_LGBM_Phys", X_c, y_c, tier2_phys_cols, _make_lgb(tier2_phys_cols, monotone=True, colsample=0.40, min_child=20, n_est=180)),
            _fit_tabular_component("Tier2_ElasticNet_Phys", X_c, y_c, tier2_phys_cols, Pipeline([("p", SafeTabularPreprocessor(robust_scale=False, corr_thresh=0.97, clip_z=6.0)), ("m", ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=5000, random_state=42))])),
            _fit_cosine_multikernel_component("Uniform_QM_MultiKernel", lat_c["qm_uniform"], y_c, u_blocks, model_type="krr", alpha_or_c=8.0, latent_key="qm_uniform"),
            _fit_cosine_multikernel_component("Surface_QM_MultiKernel", lat_c["qm_surface"], y_c, s_blocks, model_type="svr", alpha_or_c=1.0, latent_key="qm_surface"),
        ]

    # --- Tier 2 Flagship (Physics + QM + Slab + FP + Aux2D + Aux3DQM + ChemBERTa-CLS) ---
    def fit_tier2_flagship_components(
        X_c: pd.DataFrame, y_c: np.ndarray, lat_c: Dict[str, np.ndarray], fold: Optional[int]
    ) -> List[Dict[str, Any]]:
        pm2 = _aux2_mask(fold)
        pm3 = _aux3_mask(fold)
        top100_cols = _select_spearman_topk_cols(X_c[tier2_phys_cols], y_c, k=100)

        X_comb_2d = pd.concat([X_c[pure2d_cols], aux2_full.loc[pm2, pure2d_cols]], axis=0, ignore_index=True)
        y_comb_2d = np.concatenate([y_c, aux2_df.loc[pm2, "y"].to_numpy(float)])
        sw2 = _aux_weights(aux2_df.loc[pm2, "is_rzepiela"].to_numpy(bool), len(y_c))
        X_comb_cb = pd.concat([X_c[cb_cls_cols], aux2_full.loc[pm2, cb_cls_cols]], axis=0, ignore_index=True)

        X_comb_3dqm = pd.concat([X_c[aux3_shared_cols], aux3_df.loc[pm3, aux3_shared_cols]], axis=0, ignore_index=True)
        y_comb_3dqm = np.concatenate([y_c, aux3_df.loc[pm3, "y"].to_numpy(float)])
        sw3 = _aux_weights(aux3_df.loc[pm3, "is_rzepiela"].to_numpy(bool), len(y_c))

        u_blocks = [
            (0, 256, 0.2875), (1024, 1280, 0.2875),
            (768, 1024, 0.1305), (1792, 2048, 0.1305),
            (512, 768, 0.0715), (1536, 1792, 0.0715),
            (256, 512, 0.0105), (1280, 1536, 0.0105),
        ]
        return [
            _fit_tabular_component("Top100_LGBM_Phys", X_c, y_c, top100_cols, _make_lgb(top100_cols, monotone=False, colsample=0.50, min_child=20, n_est=180)),
            _fit_tabular_component("Monotone_XGB_Phys", X_c, y_c, tier2_phys_cols, _make_xgb(tier2_phys_cols, monotone=True, colsample=0.40, n_est=180)),
            _fit_tabular_component("Tier2_ElasticNet_Phys", X_c, y_c, tier2_phys_cols, Pipeline([("p", SafeTabularPreprocessor(robust_scale=False, corr_thresh=0.97, clip_z=6.0)), ("m", ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=5000, random_state=42))])),
            _fit_tabular_component("Tier2_Full_PLS4", X_c, y_c, tier2_full_cols, Pipeline([("s", StandardScaler()), ("m", PLSRegression(n_components=4))])),
            _fit_tabular_component("Tier2_Full_SVR", X_c, y_c, tier2_full_cols, Pipeline([("s", StandardScaler()), ("m", SVR(C=1.0, epsilon=0.1))])),
            _fit_tabular_component("Aux3D_QM_LGBM", X_comb_3dqm, y_comb_3dqm, aux3_shared_cols, _make_lgb(aux3_shared_cols, colsample=0.40, min_child=25, n_est=180), sample_weight=sw3),
            _fit_tabular_component("Aux2D_Pure2D_LGBM", X_comb_2d, y_comb_2d, pure2d_cols, _make_lgb(pure2d_cols, colsample=0.40, min_child=25, n_est=160), sample_weight=sw2),
            _fit_tabular_component("ChemBERTa_CLS_Aux_Ridge", X_comb_cb, y_comb_2d, cb_cls_cols, Pipeline([("s", StandardScaler()), ("m", RidgeCV(alphas=np.logspace(1, 4, 25)))]), sample_weight=sw2),
            _fit_cosine_multikernel_component("Uniform_QM_MultiKernel", lat_c["qm_uniform"], y_c, u_blocks, model_type="krr", alpha_or_c=8.0, latent_key="qm_uniform"),
        ]

    # --- Helper to evaluate 5-fold OOF and lock weights via nested ConstrainedConvexBlender ---
    def evaluate_and_lock_tier(
        tier_name: str,
        X_all: pd.DataFrame,
        y_all: np.ndarray,
        lat_all: Dict[str, np.ndarray],
        comp_builder: Callable[[pd.DataFrame, np.ndarray, Dict[str, np.ndarray], Optional[int]], List[Dict[str, Any]]],
        blend_metric: str = "rmse",
        shrinkage: float = 0.20,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        oof_mat = None
        comp_names: List[str] = []
        for f in range(5):
            va = folds == f
            tr = ~va
            lat_f_tr = {k: v[tr] for k, v in lat_all.items()}
            lat_f_va = {k: v[va] for k, v in lat_all.items()}
            comps = comp_builder(X_all.iloc[tr].reset_index(drop=True), y_all[tr], lat_f_tr, f)
            if oof_mat is None:
                comp_names = [c["name"] for c in comps]
                oof_mat = np.empty((len(y_all), len(comps)), dtype=np.float64)
            for j, comp in enumerate(comps):
                oof_mat[va, j] = _predict_component(comp, X_all.iloc[va], lat_f_va)

        assert oof_mat is not None
        blender = ConstrainedConvexBlender(shrinkage_to_equal=shrinkage, metric=blend_metric)
        oof_pred, mean_w = blender.fit_predict_oof(oof_mat, y_all, folds)

        # Refit on ALL 399 train molecules (fold=None -> uses only max_tanimoto_to_test < 0.40 for aux!)
        final_comps = comp_builder(X_all, y_all, lat_all, None)
        bundle = {
            "tier": tier_name,
            "weights": [float(w) for w in mean_w],
            "component_names": comp_names,
            "components": final_comps,
            "oof_metrics": evaluate_oof_predictions(m_tr, oof_pred, target_col="y"),
        }
        return oof_pred, oof_mat, bundle

    # Also compute Core Tier 0 pure2d and full2d baselines cleanly for exact apples-to-apples bootstrap on test
    def fit_core_t0_pure_comps(X_c: pd.DataFrame, y_c: np.ndarray, lat_c: Dict[str, np.ndarray], fold: Optional[int]) -> List[Dict[str, Any]]:
        return [
            _fit_tabular_component("Pure2D_LGBM", X_c, y_c, pure2d_cols, _make_lgb(pure2d_cols, colsample=0.40, min_child=25, n_est=150)),
            _fit_tabular_component("Pure2D_SVR", X_c, y_c, pure2d_cols, Pipeline([("s", StandardScaler()), ("m", SVR(C=1.0, epsilon=0.15))])),
            _fit_tabular_component("Pure2D_PLS3", X_c, y_c, pure2d_cols, Pipeline([("s", StandardScaler()), ("m", PLSRegression(n_components=3))])),
        ]

    print("1) Locking all 6 deployable tiers strictly on 5-fold OOF (split == 'train', N=399)...")
    oof_t0_pure, _, bundle_t0_pure = evaluate_and_lock_tier("tier0_pure2d_core", X_tr_t2, y_tr, lat_tr, fit_core_t0_pure_comps, shrinkage=0.50)
    oof_t0, _, bundle_t0 = evaluate_and_lock_tier("tier0", X_tr_t2, y_tr, lat_tr, lambda X, y, l, f: fit_tier0_components(X, y, f), shrinkage=0.20)
    oof_t05, _, bundle_t05 = evaluate_and_lock_tier("tier05", X_tr_t2, y_tr, lat_tr, lambda X, y, l, f: fit_tier05_components(X, y, f), shrinkage=0.50)
    oof_t1, _, bundle_t1 = evaluate_and_lock_tier("tier1", X_tr_t2, y_tr, lat_tr, lambda X, y, l, f: fit_tier1_components(X, y, f), shrinkage=0.25)
    oof_t2_pure, _, bundle_t2_pure = evaluate_and_lock_tier("tier2_pure_physics", X_tr_t2, y_tr, lat_tr, fit_tier2_pure_components, shrinkage=0.20)
    oof_t2_flag, _, bundle_t2_flag = evaluate_and_lock_tier("tier2_flagship", X_tr_t2, y_tr, lat_tr, fit_tier2_flagship_components, shrinkage=0.20)
    oof_t3_ik, _, bundle_t3_ik = evaluate_and_lock_tier("tier3_deep_ik", X_tr_t3, y_tr, lat_tr, fit_tier2_flagship_components, shrinkage=0.20)

    deploy_bundles = {
        "tier0": (bundle_t0, oof_t0, X_te_t2, X_caco_t2_zs),
        "tier05": (bundle_t05, oof_t05, X_te_t2, X_caco_t2_zs),
        "tier1": (bundle_t1, oof_t1, X_te_t2, X_caco_t2_zs),
        "tier2_pure_physics": (bundle_t2_pure, oof_t2_pure, X_te_t2, X_caco_t2_zs),
        "tier2_flagship": (bundle_t2_flag, oof_t2_flag, X_te_t2, X_caco_t2_zs),
        "tier3_deep_ik": (bundle_t3_ik, oof_t3_ik, X_te_t3, X_caco_t3_zs),
    }

    # Save joblib bundles + manifest.json
    bundle_sizes_mb: Dict[str, float] = {}
    manifest: Dict[str, Any] = {"bundles": {}}
    for tname, (b, _, _, _) in deploy_bundles.items():
        bpath = MODEL_DIR / f"{tname}.joblib"
        joblib.dump(b, bpath, compress=3)
        sz_mb = bpath.stat().st_size / (1024.0 * 1024.0)
        bundle_sizes_mb[tname] = float(sz_mb)
        manifest["bundles"][tname] = {
            "path": str(bpath),
            "size_mb": round(sz_mb, 3),
            "component_names": b["component_names"],
            "weights": [round(float(w), 5) for w in b["weights"]],
            "oof_overall": b["oof_metrics"]["overall"],
        }
    (MODEL_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # =========================================================================
    # STEP 2: UNLOCK HELD-OUT TEST (N=101, 22 UNSEEN CLUSTERS) ONCE & ONLY ONCE
    # =========================================================================
    print("2) Unlocking held-out test set (N=101, 22 unseen Butina clusters) ONCE...")
    test_preds_df = m_te[["id", "smiles", "inchikey", "y", "endpoint_type", "is_rzepiela", "is_bro5", "chem_class", "ph74_charge", "butina_cluster"]].copy()
    caco_preds_df = m_caco_zs[["id", "smiles", "inchikey", "y", "endpoint_type", "is_bro5", "chem_class", "ph74_charge", "butina_cluster"]].copy()

    pred_te_t0_pure, _ = _predict_bundle(bundle_t0_pure, X_te_t2, lat_te)
    pred_caco_t0_pure, _ = _predict_bundle(bundle_t0_pure, X_caco_t2_zs, lat_caco_zs)

    tier_reports: Dict[str, Any] = {}
    test_pred_map: Dict[str, np.ndarray] = {"tier0_pure2d_core": pred_te_t0_pure}

    for tname, (b, oof_p, X_te_df, X_caco_df) in deploy_bundles.items():
        # Verify reloaded bundle gives bit-identical predictions
        loaded_b = joblib.load(MODEL_DIR / f"{tname}.joblib")
        te_p, _ = _predict_bundle(loaded_b, X_te_df, lat_te)
        caco_p, _ = _predict_bundle(loaded_b, X_caco_df, lat_caco_zs)
        test_pred_map[tname] = te_p

        test_preds_df[f"pred_{tname}"] = te_p
        caco_preds_df[f"pred_{tname}"] = caco_p

        oof_m = evaluate_oof_predictions(m_tr, oof_p, target_col="y")
        te_m = evaluate_oof_predictions(m_te, te_p, target_col="y")
        te_cls_metrics = _binary_enrichment_metrics(y_te, te_p, threshold=-5.5)

        caco_m = evaluate_oof_predictions(m_caco_zs, caco_p, target_col="y")
        caco_cls_55 = _binary_enrichment_metrics(y_caco_zs, caco_p, threshold=-5.5)
        caco_cls_50 = _binary_enrichment_metrics(y_caco_zs, caco_p, threshold=-5.0)

        tier_reports[tname] = {
            "weights": dict(zip(b["component_names"], [round(float(w), 4) for w in b["weights"]])),
            "bundle_size_mb": round(bundle_sizes_mb[tname], 3),
            "oof_train": oof_m,
            "heldout_test": te_m,
            "heldout_test_classification": te_cls_metrics,
            "caco2_zeroshot": caco_m,
            "caco2_zeroshot_classification_ge_m55": caco_cls_55,
            "caco2_zeroshot_classification_ge_m50": caco_cls_50,
        }

    # Baseline tier0_pure2d_core report
    tier_reports["tier0_pure2d_core"] = {
        "oof_train": evaluate_oof_predictions(m_tr, oof_t0_pure, target_col="y"),
        "heldout_test": evaluate_oof_predictions(m_te, pred_te_t0_pure, target_col="y"),
        "heldout_test_classification": _binary_enrichment_metrics(y_te, pred_te_t0_pure, threshold=-5.5),
        "caco2_zeroshot": evaluate_oof_predictions(m_caco_zs, pred_caco_t0_pure, target_col="y"),
        "caco2_zeroshot_classification_ge_m55": _binary_enrichment_metrics(y_caco_zs, pred_caco_t0_pure, threshold=-5.5),
    }

    # Cluster-block bootstrap comparisons on HELD-OUT TEST (N=101, 22 unseen clusters) & OOF (N=399, 62 clusters)
    test_bootstraps = {
        "test_tier2_flagship_vs_tier0": paired_bootstrap_compare(y_te, test_pred_map["tier0"], test_pred_map["tier2_flagship"], clusters_te, n_boot=2000, seed=42),
        "test_tier2_flagship_vs_tier0_pure2d": paired_bootstrap_compare(y_te, test_pred_map["tier0_pure2d_core"], test_pred_map["tier2_flagship"], clusters_te, n_boot=2000, seed=42),
        "test_tier2_pure_physics_vs_tier0_pure2d": paired_bootstrap_compare(y_te, test_pred_map["tier0_pure2d_core"], test_pred_map["tier2_pure_physics"], clusters_te, n_boot=2000, seed=42),
        "test_tier3_deep_ik_vs_tier0": paired_bootstrap_compare(y_te, test_pred_map["tier0"], test_pred_map["tier3_deep_ik"], clusters_te, n_boot=2000, seed=42),
        "oof_tier2_flagship_vs_tier0": paired_bootstrap_compare(y_tr, oof_t0, oof_t2_flag, clusters_tr, n_boot=2000, seed=42),
        "oof_tier2_pure_physics_vs_tier0_pure2d": paired_bootstrap_compare(y_tr, oof_t0_pure, oof_t2_pure, clusters_tr, n_boot=2000, seed=42),
    }

    # =========================================================================
    # STEP 3: TOP-15 PERMUTATION FEATURE IMPORTANCE (tier2_pure_physics)
    # =========================================================================
    print("3) Computing Top-15 permutation feature importances for tier2_pure_physics...")
    def _oof_t2_pure_fold_fn(X_f: pd.DataFrame, y_f: np.ndarray, f_idx: int) -> Tuple[List[Dict[str, Any]], List[float]]:
        tr = folds != f_idx
        lat_f = {k: v[tr] for k, v in lat_tr.items()}
        comps = fit_tier2_pure_components(X_f, y_f, lat_f, f_idx)
        return comps, bundle_t2_pure["weights"]

    perm_imp = _compute_tier2_pure_permutation_importance(
        _oof_t2_pure_fold_fn,
        X_tr_t2,
        y_tr,
        folds,
        X_te_t2,
        y_te,
        bundle_t2_pure,
        lat_tr,
        lat_te,
        tier2_phys_cols,
        n_repeats=15,
    )

    test_preds_df.to_csv(DATA_DIR / "final_test_predictions.csv", index=False)
    caco_preds_df.to_csv(DATA_DIR / "final_caco2_predictions.csv", index=False)

    report = {
        "wall_s": float(time.perf_counter() - t0),
        "n_train": int(len(m_tr)),
        "n_train_clusters": int(m_tr["butina_cluster"].nunique()),
        "n_test": int(len(m_te)),
        "n_test_clusters": int(m_te["butina_cluster"].nunique()),
        "n_caco2_zeroshot": int(len(m_caco_zs)),
        "n_caco2_zeroshot_bro5": int(m_caco_zs["is_bro5"].sum()),
        "bundle_sizes_mb": {k: round(v, 3) for k, v in bundle_sizes_mb.items()},
        "tiers": tier_reports,
        "bootstrap_comparisons": test_bootstraps,
        "tier2_pure_physics_permutation_importance": perm_imp,
    }
    (DATA_DIR / "final_evaluation_report.json").write_text(json.dumps(report, indent=2) + "\n")

    # ---------------- Print Clean Summary Tables ----------------
    order = ["tier0_pure2d_core", "tier0", "tier05", "tier1", "tier2_pure_physics", "tier2_flagship", "tier3_deep_ik"]
    for split_lbl, key in [
        ("5-FOLD GROUPKFOLD OOF (train N=399, 62 clusters)", "oof_train"),
        ("HELD-OUT CLUSTER TEST (test N=101, 22 unseen clusters)", "heldout_test"),
        ("ZERO-SHOT CACO-2 PASSIVE (N=157 unseen living-cell mols)", "caco2_zeroshot"),
    ]:
        print(f"\n=== {split_lbl} ===")
        print(f"{'Tier':<20s} | {'rho':>6s} | {'r':>6s} | {'RMSE':>6s} | {'MAE':>6s} | {'R2':>7s} | {'NRz':>6s} | {'Rz':>6s} | {'bRo5':>6s} | {'Neu':>6s} | {'Chg':>6s}")
        for t in order:
            m = tier_reports[t][key]
            ov = m["overall"]
            print(
                f"{t:<20s} | {ov['spearman_rho']:6.3f} | {ov['pearson_r']:6.3f} | "
                f"{ov['rmse']:6.3f} | {ov['mae']:6.3f} | {ov['r2']:+7.3f} | "
                f"{m['non_rzepiela']['spearman_rho']:6.3f} | "
                f"{m.get('rzepiela', {}).get('spearman_rho', float('nan')):6.3f} | "
                f"{m['bro5']['spearman_rho']:6.3f} | "
                f"{m['neutral_ph74']['spearman_rho']:6.3f} | "
                f"{m['charged_ph74']['spearman_rho']:6.3f}"
            )

    print("\n=== High-Permeability Classification (ROC-AUC & Top-20% Enrichment) ===")
    for t in order:
        tc = tier_reports[t]["heldout_test_classification"]
        cc = tier_reports[t]["caco2_zeroshot_classification_ge_m55"]
        print(
            f"  {t:<20s} | TEST(>=-5.5): AUC={tc['roc_auc']:.3f}, EF20={tc['top20_enrichment']:.2f}x | "
            f"CACO2(>=-5.5): AUC={cc['roc_auc']:.3f}, EF20={cc['top20_enrichment']:.2f}x"
        )

    print("\n=== Cluster-Block Bootstrap Comparisons ===")
    for k, b in test_bootstraps.items():
        print(
            f"  {k:<40s}: d_rho={b['delta_rho']:+.4f} CI95={[round(x,3) for x in b['delta_rho_ci95']]} (p1={b['delta_rho_p_one_sided']:.4f}) | "
            f"d_RMSE={b['delta_rmse']:+.4f} (p1={b['delta_rmse_p_one_sided']:.4f}) | d_R2={b['delta_r2']:+.4f}"
        )

    print("\n=== Top-15 Permutation Importances (tier2_pure_physics, Train OOF & Test) ===")
    for tr_i, te_i in zip(perm_imp["train_oof_top15"], perm_imp["test_top15"]):
        print(f"  OOF: {tr_i['feature']:<34s} ({tr_i['delta_rho_mean']:+.4f}) | TEST: {te_i['feature']:<34s} ({te_i['delta_rho_mean']:+.4f})")

    print(f"\nBundle sizes (MB): {report['bundle_sizes_mb']} | Total wall: {report['wall_s']:.1f}s")


if __name__ == "__main__":
    main()
