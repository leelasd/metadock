"""
Leak-free multi-tier modeling, latent compression, residual learning,
convex blending, physics distillation, and cluster-block bootstrap evaluation
for macrocycle permeability prediction.

Every transformer and estimator fits strictly on training folds and never
touches validation or held-out test splits.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import ElasticNet, HuberRegressor, Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

try:
    from lightgbm import LGBMRegressor
except Exception:  # pragma: no cover
    LGBMRegressor = None


# Curated first-principles solubility-diffusion & chameleonicity observables
CURATED_PHYSICS_COLUMNS: Tuple[str, ...] = (
    # Membrane slab (IMM1-like 3-zone)
    "slab_dG_transloc_barrier",
    "slab_dG_desorption_barrier",
    "slab_dG_center",
    "slab_dG_interface",
    "slab_dG_eff_perm_proxy",
    "slab_chameleonic_barrier_gain",
    "slab_chameleonic_center_gain",
    "slab_polar_exposure_at_center",
    # OpenMM OBC2 solvent transfer & relaxation
    "omm_dG_transfer_boltz",
    "omm_dG_transfer_min",
    "omm_dG_solv_water_boltz",
    "omm_dG_solv_membrane_boltz",
    "omm_dG_transfer_ph74_charged",
    "omm_dG_deprotonation_proxy",
    "omm_dE_reorg_membrane_in_water",
    "omm_relax_rmsd_membrane_vs_water_boltz",
    "dG_transfer_boltz",
    "dG_transfer_min",
    "dG_solv_water_boltz",
    "dG_solv_membrane_boltz",
    "dG_transfer_ph74_charged",
    "dG_deprotonation_proxy",
    "dE_reorg_membrane_in_water",
    "relax_rmsd_membrane_vs_water",
    # tmol beta2016 directional IMHB & anisotropic solvation
    "tmol_hbond_membrane_boltz",
    "tmol_hbond_water_boltz",
    "tmol_lk_ball_membrane_boltz",
    "tmol_fa_lk_membrane_boltz",
    "tmol_fa_elec_membrane_boltz",
    "tmol_fa_ljrep_water_boltz",
    "tmol_hbond_boltz_mem",
    "tmol_hbond_boltz_wat",
    "tmol_delta_hbond",
    "tmol_lk_ball_boltz_mem",
    "tmol_delta_lk_ball",
    "tmol_fa_lk_boltz_mem",
    "tmol_delta_fa_lk",
    "tmol_fa_elec_boltz_mem",
    "tmol_delta_elec",
    "tmol_delta_total",
    # AIMNet2 QM-ESP / GIPF / sigma-profile / micro-pKa
    "qm_esp_pi",
    "qm_esp_max_wat",
    "qm_esp_max_mem",
    "qm_esp_hydrophobic_frac_mem",
    "qm_sigma_hb_don_area_mem",
    "qm_dft_e_reorg",
    "qm_deprot_dE_rel",
    "log_f_neutral_ph74",
    # Tier 1 & OpenMM-relaxed Tier 1 3D chameleonicity
    "min_3d_psa",
    "rel_min_3d_psa",
    "3d_psa_boltz_chcl3",
    "rel_3d_psa_boltz_chcl3",
    "delta_3d_psa",
    "rel_delta_3d_psa",
    "n_hbd_exposed_boltz_chcl3",
    "rel_n_hbd_exposed_boltz_chcl3",
    "sasa_hbd_exposed_boltz_chcl3",
    "rel_sasa_hbd_exposed_boltz_chcl3",
    "n_imhb_boltz_chcl3",
    "rel_n_imhb_boltz_chcl3",
    "delta_e_reorg_min_psa",
    "rel_delta_e_reorg_min_psa",
    "rg_std",
    "rel_rg_std",
    "asphericity_std",
    "ensemble_rmsd_mean",
    "polar_gyration_ratio_boltz_chcl3",
    "rel_polar_gyration_ratio_boltz_chcl3",
    # Tier 0 physicochemical & ionization anchors
    "logd74_proxy",
    "logp_ph74",
    "MolLogP",
    "TPSA",
    "hbd_eff_2d",
    "ph74_abs_charge",
    "is_neutral_ph74",
    "is_pampa_papp",
)


class SafeTabularPreprocessor(BaseEstimator, TransformerMixin):
    """
    In-fold tabular preprocessing: median imputation, zero-variance pruning,
    optional collinearity pruning, robust/standard scaling, and z-score clipping.
    """

    def __init__(
        self,
        robust_scale: bool = True,
        var_thresh: float = 1e-10,
        corr_thresh: Optional[float] = None,
        clip_z: Optional[float] = 8.0,
    ) -> None:
        self.robust_scale = robust_scale
        self.var_thresh = var_thresh
        self.corr_thresh = corr_thresh
        self.clip_z = clip_z

    def fit(self, X: Union[np.ndarray, pd.DataFrame], y: Optional[np.ndarray] = None) -> "SafeTabularPreprocessor":
        arr = np.asarray(X, dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        med = np.nanmedian(arr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        self.medians_ = med

        filled = np.where(np.isnan(arr), med[None, :], arr)
        variances = np.var(filled, axis=0)
        keep = variances > self.var_thresh
        if not np.any(keep):
            keep = np.ones(arr.shape[1], dtype=bool)

        if self.corr_thresh is not None and np.sum(keep) > 1:
            kept_idx = np.where(keep)[0]
            sub = filled[:, kept_idx]
            corr = np.abs(np.corrcoef(sub, rowvar=False))
            corr = np.where(np.isfinite(corr), corr, 0.0)
            drop_local = set()
            for i in range(len(kept_idx)):
                if i in drop_local:
                    continue
                for j in range(i + 1, len(kept_idx)):
                    if corr[i, j] >= self.corr_thresh:
                        drop_local.add(j)
            final_mask = np.zeros_like(keep)
            for pos, orig_idx in enumerate(kept_idx):
                if pos not in drop_local:
                    final_mask[orig_idx] = True
            keep = final_mask

        self.keep_mask_ = keep
        sub_filled = filled[:, self.keep_mask_]
        self.scaler_ = RobustScaler() if self.robust_scale else StandardScaler()
        self.scaler_.fit(sub_filled)
        return self

    def transform(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        filled = np.where(np.isnan(arr), self.medians_[None, :], arr)
        scaled = self.scaler_.transform(filled[:, self.keep_mask_])
        scaled = np.where(np.isfinite(scaled), scaled, 0.0)
        if self.clip_z is not None:
            scaled = np.clip(scaled, -self.clip_z, self.clip_z)
        return scaled


class QMGroupLatentTransformer(BaseEstimator, TransformerMixin):
    """
    Strictly in-fold dimensionality reduction & inner-CV Ridge projection for
    1,024-dim AIMNet2 QM-GNN embeddings (e.g., ``latent_water``, ``latent_membrane``,
    ``latent_delta`` or atom-group slices).

    Fits ``StandardScaler`` + ``TruncatedSVD`` per embedding block strictly on the
    training fold, and optionally emits an inner GroupKFold OOF ``RidgeCV``
    prediction column (``qm_latent_ridge_oof``) without leaking validation labels.
    """

    def __init__(
        self,
        n_components: int = 16,
        use_ridge_oof: bool = True,
        group_slices: Optional[Dict[str, Tuple[int, int]]] = None,
        n_inner_splits: int = 4,
        ridge_alphas: Sequence[float] = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0),
        random_state: int = 42,
    ) -> None:
        self.n_components = n_components
        self.use_ridge_oof = use_ridge_oof
        self.group_slices = group_slices
        self.n_inner_splits = n_inner_splits
        self.ridge_alphas = tuple(ridge_alphas)
        self.random_state = random_state

    def _resolve_slices(self, n_cols: int) -> Dict[str, Tuple[int, int]]:
        if self.group_slices is not None:
            return dict(self.group_slices)
        if n_cols % 1024 == 0 and n_cols >= 1024:
            n_blocks = n_cols // 1024
            names = ["water", "membrane", "delta"][:n_blocks]
            if len(names) < n_blocks:
                names = [f"block_{i}" for i in range(n_blocks)]
            return {name: (i * 1024, (i + 1) * 1024) for i, name in enumerate(names)}
        return {"latent": (0, n_cols)}

    def _fit_svd_blocks(self, X: np.ndarray) -> np.ndarray:
        n_samples, n_cols = X.shape
        self.slices_ = self._resolve_slices(n_cols)
        self.scalers_: Dict[str, StandardScaler] = {}
        self.svds_: Dict[str, TruncatedSVD] = {}
        parts: List[np.ndarray] = []
        for name, (lo, hi) in self.slices_.items():
            block = np.where(np.isfinite(X[:, lo:hi]), X[:, lo:hi], 0.0)
            sc = StandardScaler().fit(block)
            z = sc.transform(block)
            k = max(1, min(self.n_components, n_samples - 1, z.shape[1] - 1))
            svd = TruncatedSVD(n_components=k, random_state=self.random_state)
            comp = svd.fit_transform(z)
            self.scalers_[name] = sc
            self.svds_[name] = svd
            parts.append(comp)
        return np.hstack(parts)

    def _transform_svd_blocks(self, X: np.ndarray) -> np.ndarray:
        parts: List[np.ndarray] = []
        for name, (lo, hi) in self.slices_.items():
            block = np.where(np.isfinite(X[:, lo:hi]), X[:, lo:hi], 0.0)
            z = self.scalers_[name].transform(block)
            parts.append(self.svds_[name].transform(z))
        return np.hstack(parts)

    def fit(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None,
    ) -> "QMGroupLatentTransformer":
        arr = np.asarray(X, dtype=np.float64)
        self._fit_svd_blocks(arr)
        self.ridge_model_ = None
        if self.use_ridge_oof and y is not None:
            y_arr = np.asarray(y, dtype=np.float64)
            z_all = np.where(np.isfinite(arr), arr, 0.0)
            self.full_scaler_ = StandardScaler().fit(z_all)
            Z_tr = self.full_scaler_.transform(z_all)
            self.ridge_model_ = RidgeCV(alphas=np.asarray(self.ridge_alphas)).fit(Z_tr, y_arr)
        return self

    def fit_transform(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        svd_feats = self._fit_svd_blocks(arr)
        self.ridge_model_ = None
        if not self.use_ridge_oof or y is None:
            return svd_feats

        y_arr = np.asarray(y, dtype=np.float64)
        z_all = np.where(np.isfinite(arr), arr, 0.0)
        self.full_scaler_ = StandardScaler().fit(z_all)
        Z_full = self.full_scaler_.transform(z_all)
        self.ridge_model_ = RidgeCV(alphas=np.asarray(self.ridge_alphas)).fit(Z_full, y_arr)

        # Strict inner GroupKFold OOF predictions for the training fold
        n = len(y_arr)
        oof_ridge = np.zeros((n, 1), dtype=np.float64)
        if groups is not None and len(np.unique(groups)) >= 2:
            n_splits = min(self.n_inner_splits, len(np.unique(groups)))
            gkf = GroupKFold(n_splits=n_splits)
            splits = list(gkf.split(z_all, y_arr, groups=groups))
        else:
            n_splits = min(self.n_inner_splits, n)
            idx = np.arange(n)
            folds = np.array_split(idx, n_splits)
            splits = [(np.setdiff1d(idx, va), va) for va in folds]

        for tr_i, va_i in splits:
            sc_in = StandardScaler().fit(z_all[tr_i])
            reg_in = RidgeCV(alphas=np.asarray(self.ridge_alphas)).fit(
                sc_in.transform(z_all[tr_i]), y_arr[tr_i]
            )
            oof_ridge[va_i, 0] = reg_in.predict(sc_in.transform(z_all[va_i]))

        return np.hstack([svd_feats, oof_ridge])

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        svd_feats = self._transform_svd_blocks(arr)
        if not self.use_ridge_oof or self.ridge_model_ is None:
            return svd_feats
        z_all = np.where(np.isfinite(arr), arr, 0.0)
        ridge_pred = self.ridge_model_.predict(self.full_scaler_.transform(z_all))[:, None]
        return np.hstack([svd_feats, ridge_pred])


class FirstPrinciplesPhysicsModel(BaseEstimator, RegressorMixin):
    """
    Strongly regularized solubility-diffusion & chameleonicity model operating
    exclusively on curated physical observables present in the input DataFrame.
    """

    def __init__(
        self,
        kind: str = "ridgecv",
        alpha: float = 30.0,
        l1_ratio: float = 0.5,
        candidate_cols: Sequence[str] = CURATED_PHYSICS_COLUMNS,
        robust_scale: bool = True,
    ) -> None:
        self.kind = kind
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.candidate_cols = tuple(candidate_cols)
        self.robust_scale = robust_scale

    def _select_columns(self, X: pd.DataFrame) -> List[str]:
        cols = [c for c in self.candidate_cols if c in X.columns]
        if not cols:
            cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
        return cols

    def _build_estimator(self) -> BaseEstimator:
        if self.kind == "ridgecv":
            return RidgeCV(alphas=np.logspace(0, 3.5, 25))
        if self.kind == "ridge":
            return Ridge(alpha=self.alpha, random_state=42)
        if self.kind == "huber":
            return HuberRegressor(alpha=self.alpha, epsilon=1.35, max_iter=1000)
        if self.kind == "elasticnet":
            return ElasticNet(
                alpha=0.05 if self.alpha > 1.0 else self.alpha,
                l1_ratio=self.l1_ratio,
                max_iter=5000,
                random_state=42,
            )
        raise ValueError(f"Unknown FirstPrinciplesPhysicsModel kind: {self.kind!r}")

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "FirstPrinciplesPhysicsModel":
        if isinstance(X, pd.DataFrame):
            self.selected_cols_ = self._select_columns(X)
            X_sub = X[self.selected_cols_].to_numpy(dtype=np.float64)
        else:
            self.selected_cols_ = None
            X_sub = np.asarray(X, dtype=np.float64)

        self.prep_ = SafeTabularPreprocessor(robust_scale=self.robust_scale, clip_z=6.0)
        Z = self.prep_.fit_transform(X_sub)
        self.estimator_ = self._build_estimator()
        if sample_weight is not None and not isinstance(self.estimator_, ElasticNet):
            self.estimator_.fit(Z, y, sample_weight=sample_weight)
        else:
            self.estimator_.fit(Z, y)
        return self

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        if isinstance(X, pd.DataFrame) and self.selected_cols_ is not None:
            X_sub = X[self.selected_cols_].to_numpy(dtype=np.float64)
        else:
            X_sub = np.asarray(X, dtype=np.float64)
        Z = self.prep_.transform(X_sub)
        return np.asarray(self.estimator_.predict(Z), dtype=np.float64).ravel()


class PhysicsResidualRegressor(BaseEstimator, RegressorMixin):
    """
    Two-stage physics-residual regressor:
    1) Fit an interpretable base model (or accept precomputed inner-OOF base predictions),
    2) Fit a regularized nonlinear residual model on ``y - y_base`` (using inner GroupKFold
       base OOF predictions when ``groups`` is provided so residuals are leak-free!),
    3) Predict ``y_base + alpha_shrink * y_resid``.
    """

    def __init__(
        self,
        base_model: Optional[BaseEstimator] = None,
        residual_model: Optional[BaseEstimator] = None,
        alpha_shrink: float = 0.8,
        n_inner_splits: int = 4,
    ) -> None:
        self.base_model = base_model
        self.residual_model = residual_model
        self.alpha_shrink = alpha_shrink
        self.n_inner_splits = n_inner_splits

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: np.ndarray,
        groups: Optional[np.ndarray] = None,
        base_pred_train: Optional[np.ndarray] = None,
    ) -> "PhysicsResidualRegressor":
        y_arr = np.asarray(y, dtype=np.float64)
        self.base_est_ = clone(
            self.base_model
            if self.base_model is not None
            else FirstPrinciplesPhysicsModel(kind="ridgecv")
        )
        self.resid_est_ = clone(
            self.residual_model
            if self.residual_model is not None
            else Pipeline(
                [
                    ("prep", SafeTabularPreprocessor(robust_scale=False, clip_z=6.0)),
                    ("reg", RidgeCV(alphas=np.logspace(1, 3.5, 20))),
                ]
            )
        )

        if base_pred_train is not None:
            y_base_oof = np.asarray(base_pred_train, dtype=np.float64).ravel()
            self.base_est_.fit(X, y_arr)
        elif groups is not None and len(np.unique(groups)) >= 2:
            n_splits = min(self.n_inner_splits, len(np.unique(groups)))
            gkf = GroupKFold(n_splits=n_splits)
            y_base_oof = np.empty(len(y_arr), dtype=np.float64)
            for tr_i, va_i in gkf.split(X, y_arr, groups=groups):
                b_fold = clone(self.base_est_)
                X_tr = X.iloc[tr_i] if isinstance(X, pd.DataFrame) else X[tr_i]
                X_va = X.iloc[va_i] if isinstance(X, pd.DataFrame) else X[va_i]
                b_fold.fit(X_tr, y_arr[tr_i])
                y_base_oof[va_i] = np.asarray(b_fold.predict(X_va)).ravel()
            self.base_est_.fit(X, y_arr)
        else:
            self.base_est_.fit(X, y_arr)
            y_base_oof = np.asarray(self.base_est_.predict(X)).ravel()

        residuals = y_arr - y_base_oof
        self.resid_est_.fit(X, residuals)
        return self

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        y_base = np.asarray(self.base_est_.predict(X), dtype=np.float64).ravel()
        y_resid = np.asarray(self.resid_est_.predict(X), dtype=np.float64).ravel()
        return y_base + float(self.alpha_shrink) * y_resid


class ConstrainedConvexBlender(BaseEstimator):
    """
    Non-negative simplex blender (``w_i >= 0, sum(w) == 1``) with shrinkage toward
    equal weights, fitted via nested inner GroupKFold CV (or directly on OOF columns)
    to prevent outer-CV overfitting.
    """

    def __init__(
        self,
        shrinkage_to_equal: float = 0.25,
        metric: str = "rmse",
        n_inner_splits: int = 4,
    ) -> None:
        self.shrinkage_to_equal = shrinkage_to_equal
        self.metric = metric
        self.n_inner_splits = n_inner_splits

    def _fit_weights_direct(self, P: np.ndarray, y: np.ndarray) -> np.ndarray:
        m = P.shape[1]
        w0 = np.full(m, 1.0 / m, dtype=np.float64)
        if m == 1:
            return w0

        if self.metric == "spearman":
            y_rank = stats.rankdata(y)
            P_rank = np.column_stack([stats.rankdata(P[:, j]) for j in range(m)])
            # Maximize rank correlation via standardized MSE on rank-space
            y_z = (y_rank - y_rank.mean()) / max(y_rank.std(), 1e-8)
            P_z = (P_rank - P_rank.mean(axis=0)) / np.maximum(P_rank.std(axis=0), 1e-8)

            def obj(w: np.ndarray) -> float:
                pred = P_z @ w
                return float(np.mean((y_z - pred) ** 2))
        else:
            def obj(w: np.ndarray) -> float:
                pred = P @ w
                return float(np.mean((y - pred) ** 2))

        res = minimize(
            obj,
            w0,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * m,
            constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
            options={"maxiter": 200, "ftol": 1e-9},
        )
        w_opt = np.clip(res.x, 0.0, 1.0) if res.success else w0.copy()
        s = float(np.sum(w_opt))
        if s <= 1e-12:
            w_opt = w0.copy()
        else:
            w_opt /= s
        lam = float(np.clip(self.shrinkage_to_equal, 0.0, 1.0))
        return (1.0 - lam) * w_opt + lam * w0

    def fit(
        self,
        P: np.ndarray,
        y: np.ndarray,
        groups: Optional[np.ndarray] = None,
    ) -> "ConstrainedConvexBlender":
        P_arr = np.asarray(P, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if groups is not None and len(np.unique(groups)) >= 2:
            n_splits = min(self.n_inner_splits, len(np.unique(groups)))
            gkf = GroupKFold(n_splits=n_splits)
            fold_ws = []
            for tr_i, _ in gkf.split(P_arr, y_arr, groups=groups):
                fold_ws.append(self._fit_weights_direct(P_arr[tr_i], y_arr[tr_i]))
            w = np.mean(fold_ws, axis=0)
            w /= np.sum(w)
            self.weights_ = w
        else:
            self.weights_ = self._fit_weights_direct(P_arr, y_arr)
        return self

    def fit_predict_oof(
        self,
        P: np.ndarray,
        y: np.ndarray,
        folds: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute strictly out-of-fold blended predictions where each outer fold's
        weights are learned exclusively on the other 4 folds.
        Returns ``(oof_pred, mean_weights)``.
        """
        P_arr = np.asarray(P, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        oof = np.empty(len(y_arr), dtype=np.float64)
        fold_ws = []
        for f in np.unique(folds):
            va = folds == f
            w_f = self._fit_weights_direct(P_arr[~va], y_arr[~va])
            fold_ws.append(w_f)
            oof[va] = P_arr[va] @ w_f
        mean_w = np.mean(fold_ws, axis=0)
        mean_w /= np.sum(mean_w)
        self.weights_ = mean_w
        return oof, mean_w

    def predict(self, P: np.ndarray) -> np.ndarray:
        return np.asarray(P, dtype=np.float64) @ self.weights_


class PhysicsDistiller:
    """
    Distills slower 3D / QM / Slab physical observables into a fast Tier 0.5
    surrogate trained strictly on Pure 2D + pH 7.4 features inside GroupKFold CV.
    """

    DEFAULT_TARGETS: Tuple[str, ...] = (
        "min_3d_psa",
        "3d_psa_boltz_chcl3",
        "n_hbd_exposed_boltz_chcl3",
        "rg_std",
        "dG_transfer_boltz",
        "slab_dG_transloc_barrier",
        "qm_esp_pi",
    )

    def __init__(
        self,
        target_cols: Optional[Sequence[str]] = None,
        estimator_factory: Optional[Callable[[], BaseEstimator]] = None,
    ) -> None:
        self.target_cols = list(target_cols) if target_cols is not None else list(self.DEFAULT_TARGETS)
        self.estimator_factory = estimator_factory

    def _default_factory(self) -> BaseEstimator:
        if LGBMRegressor is not None:
            return LGBMRegressor(
                n_estimators=150,
                learning_rate=0.03,
                max_depth=3,
                num_leaves=7,
                min_child_samples=20,
                subsample=0.7,
                subsample_freq=1,
                colsample_bytree=0.5,
                reg_alpha=1.0,
                reg_lambda=5.0,
                random_state=42,
                n_jobs=4,
                verbose=-1,
            )
        return ExtraTreesRegressor(
            n_estimators=250, min_samples_leaf=4, max_features=0.4, random_state=42, n_jobs=4
        )

    def distill_oof(
        self,
        X_2d: Union[pd.DataFrame, np.ndarray],
        physics_df: pd.DataFrame,
        folds: np.ndarray,
    ) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
        """
        Predict each available physics target strictly OOF from 2D features.

        Returns ``(distilled_df, distillation_quality_metrics)``.
        """
        X_arr = np.asarray(X_2d, dtype=np.float64)
        avail_targets = [c for c in self.target_cols if c in physics_df.columns]
        if not avail_targets:
            raise ValueError("None of the requested distillation target_cols exist in physics_df.")

        factory = self.estimator_factory or self._default_factory
        distilled: Dict[str, np.ndarray] = {}
        quality: Dict[str, Dict[str, float]] = {}

        for col in avail_targets:
            y_phys = physics_df[col].to_numpy(dtype=np.float64)
            oof_p = np.empty(len(y_phys), dtype=np.float64)
            for f in np.unique(folds):
                va = folds == f
                tr = ~va
                est = factory()
                est.fit(X_arr[tr], y_phys[tr])
                oof_p[va] = np.asarray(est.predict(X_arr[va])).ravel()
            distilled[f"distilled_{col}"] = oof_p
            quality[col] = {
                "spearman_rho": float(stats.spearmanr(y_phys, oof_p).statistic),
                "pearson_r": float(stats.pearsonr(y_phys, oof_p).statistic),
                "r2": float(r2_score(y_phys, oof_p)),
                "rmse": float(root_mean_squared_error(y_phys, oof_p)),
            }

        return pd.DataFrame(distilled, index=physics_df.index), quality


def _metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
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
    return {
        "n": n,
        "spearman_rho": float(stats.spearmanr(y_true, y_pred).statistic),
        "pearson_r": float(stats.pearsonr(y_true, y_pred).statistic),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_oof_predictions(
    df: pd.DataFrame,
    y_pred: Sequence[float],
    target_col: str = "y",
) -> Dict[str, Dict[str, float]]:
    """
    Compute overall, assay/source, bRo5, pH 7.4 charge, and per-chemical-class
    metrics for a vector of OOF predictions aligned with ``df``.
    """
    y_true = df[target_col].to_numpy(dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64).ravel()
    assert len(y_true) == len(pred), "Prediction length mismatch!"

    is_rz = df["is_rzepiela"].to_numpy(dtype=bool)
    is_bro5 = df["is_bro5"].to_numpy(dtype=bool)
    if "ph74_pos_centers" in df.columns and "ph74_neg_centers" in df.columns:
        is_neut = (
            (df["ph74_charge"] == 0)
            & (df["ph74_pos_centers"] == 0)
            & (df["ph74_neg_centers"] == 0)
        ).to_numpy(dtype=bool)
    else:
        is_neut = (df["ph74_charge"] == 0).to_numpy(dtype=bool)

    slices: Dict[str, np.ndarray] = {
        "overall": np.ones(len(df), dtype=bool),
        "non_rzepiela": ~is_rz,
        "rzepiela": is_rz,
        "bro5": is_bro5,
        "neutral_ph74": is_neut,
        "charged_ph74": ~is_neut,
    }
    if "chem_class" in df.columns:
        for cc in [
            "depsipeptide",
            "nme_cyclic_peptide",
            "macrolide",
            "hybrid_semipeptidic",
            "non_peptidic",
            "unmethylated_cyclic_peptide",
        ]:
            mask = (df["chem_class"] == cc).to_numpy(dtype=bool)
            if np.any(mask):
                slices[cc] = mask

    return {name: _metrics_dict(y_true[m], pred[m]) for name, m in slices.items()}


def paired_bootstrap_compare(
    y_true: Sequence[float],
    pred_a: Sequence[float],
    pred_b: Sequence[float],
    clusters: Sequence[int],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Cluster-level block bootstrap comparing Model B against baseline Model A
    (resampling unique Butina clusters with replacement).

    Reports point deltas (``B - A``), 95% confidence intervals, and one-sided /
    two-sided bootstrap p-values for ``Delta_rho`` (higher better),
    ``Delta_RMSE`` (negative means B improves), and ``Delta_R2``.
    """
    y = np.asarray(y_true, dtype=np.float64)
    a = np.asarray(pred_a, dtype=np.float64)
    b = np.asarray(pred_b, dtype=np.float64)
    cl = np.asarray(clusters)

    uniq_clusters = np.unique(cl)
    cl_to_idx = [np.where(cl == c)[0] for c in uniq_clusters]
    n_cl = len(uniq_clusters)

    obs_rho_a = float(stats.spearmanr(y, a).statistic)
    obs_rho_b = float(stats.spearmanr(y, b).statistic)
    obs_rmse_a = float(root_mean_squared_error(y, a))
    obs_rmse_b = float(root_mean_squared_error(y, b))
    obs_r2_a = float(r2_score(y, a))
    obs_r2_b = float(r2_score(y, b))

    rng = np.random.default_rng(seed)
    d_rho = np.empty(n_boot, dtype=np.float64)
    d_rmse = np.empty(n_boot, dtype=np.float64)
    d_r2 = np.empty(n_boot, dtype=np.float64)

    for i in range(n_boot):
        drawn = rng.integers(0, n_cl, size=n_cl)
        idx = np.concatenate([cl_to_idx[c] for c in drawn])
        yb, ab, bb = y[idx], a[idx], b[idx]
        d_rho[i] = float(stats.spearmanr(yb, bb).statistic - stats.spearmanr(yb, ab).statistic)
        d_rmse[i] = float(root_mean_squared_error(yb, bb) - root_mean_squared_error(yb, ab))
        d_r2[i] = float(r2_score(yb, bb) - r2_score(yb, ab))

    p_rho_one = float(np.mean(d_rho <= 0.0))
    p_rmse_one = float(np.mean(d_rmse >= 0.0))
    return {
        "n_molecules": int(len(y)),
        "n_clusters": int(n_cl),
        "n_boot": int(n_boot),
        "obs_rho_a": obs_rho_a,
        "obs_rho_b": obs_rho_b,
        "delta_rho": float(obs_rho_b - obs_rho_a),
        "delta_rho_ci95": [float(np.percentile(d_rho, 2.5)), float(np.percentile(d_rho, 97.5))],
        "delta_rho_p_one_sided": p_rho_one,
        "delta_rho_p_two_sided": float(min(1.0, 2.0 * min(p_rho_one, 1.0 - p_rho_one))),
        "obs_rmse_a": obs_rmse_a,
        "obs_rmse_b": obs_rmse_b,
        "delta_rmse": float(obs_rmse_b - obs_rmse_a),
        "delta_rmse_ci95": [float(np.percentile(d_rmse, 2.5)), float(np.percentile(d_rmse, 97.5))],
        "delta_rmse_p_one_sided": p_rmse_one,
        "obs_r2_a": obs_r2_a,
        "obs_r2_b": obs_r2_b,
        "delta_r2": float(obs_r2_b - obs_r2_a),
        "delta_r2_ci95": [float(np.percentile(d_r2, 2.5)), float(np.percentile(d_r2, 97.5))],
    }
