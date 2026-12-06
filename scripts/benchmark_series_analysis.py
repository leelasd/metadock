#!/usr/bin/env python3
"""
Comprehensive Medicinal Chemistry Series-by-Series Benchmark & Anomaly Audit
==========================================================================
Integrates the series typologies, ring-vs-decoration framework, reference-compound
protocol, pH 7.4 ionization audit, and chemical regime strata from
`/Users/leelasdodda/Codes/macrcycle-preds/consolidated` with all strict-split 3D
macrocycle permeability models developed in `openmm-with-docking`.

Outputs saved to `scratch/series_bench/`:
  - series_benchmark_summary.json       (complete structured report)
  - seriesB_75_full_metrics.csv         (per-series metrics for all 75 Strategy B series, n>=10)
  - seriesB_36_large_metrics.csv        (per-series metrics for 36 large Strategy B series, n>=25)
  - seriesA_32_ring_metrics.csv         (per-ring metrics for 32 Strategy A rings, n>=10)
  - scaf_40_metrics.csv                 (per-scaffold metrics for 40 ring scaffolds, n>=10)
  - paper_metrics.csv                   (per-paper metrics across all sources)
  - strata_metrics.csv                  (chemical regime, pH 7.4, cLogP, floor strata)
  - refcpd_73_model_comparison.csv      (reference compound benchmark across 73 Strategy B series)
  - unusual_series_audit.csv            (all inverted, high-RMSE, or high-bias Strategy B series)
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

warnings.filterwarnings("ignore")

ROOT = Path("/Users/leelasdodda/Codes/openmm-with-docking")
CLAUDE_CONS = Path("/Users/leelasdodda/Codes/macrcycle-preds/consolidated/results_tables")
OUT_DIR = ROOT / "scratch/series_bench"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "scratch/hc"))
from eval_harness import StrictBenchmark


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 4 or np.std(x[m]) < 1e-12 or np.std(y[m]) < 1e-12:
        return np.nan
    return float(spearmanr(x[m], y[m])[0])


def safe_rmse(pred: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(pred) & np.isfinite(y)
    if m.sum() == 0:
        return np.nan
    return float(np.sqrt(np.mean((pred[m] - y[m]) ** 2)))


def safe_r2(pred: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(pred) & np.isfinite(y)
    if m.sum() < 2 or np.var(y[m]) < 1e-12:
        return np.nan
    return float(1.0 - np.sum((pred[m] - y[m]) ** 2) / np.sum((y[m] - np.mean(y[m])) ** 2))


def cal_ols(raw: np.ndarray, bm: StrictBenchmark, clip_z: float = 3.5) -> np.ndarray:
    """Fold-internal winsorized 2-parameter OLS calibration (exact strict OOF)."""
    oof = np.zeros(len(bm.y), dtype=np.float64)
    for tr, te in bm.fold_splits:
        mu, sd = float(np.mean(raw[tr])), float(np.std(raw[tr])) + 1e-6
        ztr = np.clip((raw[tr] - mu) / sd, -clip_z, clip_z)
        zte = np.clip((raw[te] - mu) / sd, -clip_z, clip_z)
        a, b = np.polyfit(ztr, bm.y[tr], 1)
        oof[te] = a * zte + b
    return oof


def rank01(v: np.ndarray) -> np.ndarray:
    r = pd.Series(v).rank(method="average").values
    return (r - 1.0) / max(len(r) - 1.0, 1.0)


def qmap_to_y(score: np.ndarray, y_ref_dist: np.ndarray) -> np.ndarray:
    """Quantile-map a zero-fit score onto the empirical distribution of y (Claude predict_ref protocol)."""
    qs = rank01(score)
    return np.quantile(y_ref_dist, np.clip(qs, 0.0, 1.0))


def load_master_and_models():
    bm = StrictBenchmark(n_boot=1000, seed=0)

    # Load Claude consolidated tables and assert 1:1 InchiKey alignment
    sdef = pd.read_csv(CLAUDE_CONS / "series_defs.csv")
    rdeco = pd.read_csv(CLAUDE_CONS / "ring_deco_all.csv")
    ph74 = pd.read_csv(CLAUDE_CONS / "ph74.csv")
    deco = pd.read_csv(CLAUDE_CONS / "deco_desc.csv")
    all_gb = pd.read_csv(CLAUDE_CONS / "all_feats_gb.csv")

    assert (bm.df["InchiKey"].values == sdef["InchiKey"].values).all(), "series_defs InchiKey mismatch!"
    assert (bm.df["InchiKey"].values == rdeco["InchiKey"].values).all(), "ring_deco_all InchiKey mismatch!"
    assert (bm.df["InchiKey"].values == ph74["InchiKey"].values).all(), "ph74 InchiKey mismatch!"
    assert (bm.df["InchiKey"].values == deco["InchiKey"].values).all(), "deco_desc InchiKey mismatch!"

    # Note: all_feats_gb.csv is ordered by all_sorted.csv — MUST join on InchiKey!
    gb_map = all_gb.set_index("InchiKey")
    gb_aligned = gb_map.reindex(bm.df["InchiKey"].values).reset_index()
    assert (gb_aligned["InchiKey"].values == bm.df["InchiKey"].values).all(), "all_feats_gb join failed!"

    # Build unified master dataframe
    df = sdef.copy()
    for col in ["q74", "npos", "nneg"]:
        df[col] = ph74[col].values
    for col in ["dG_mem_wat", "psa_min_mem", "n_me", "r_tpsa", "e_tpsa", "r_logp", "e_logp",
                "r_hbd", "e_hbd", "r_pol", "e_pol", "e_ha", "r_size"]:
        df[col] = rdeco[col].values
    for col in ["MW", "HBA", "nAr", "heavy"]:
        df[f"exo_{col}"] = deco[col].values
    df["imhb_mean_mem"] = gb_aligned["imhb_mean_mem"].values
    df["dG_flat_obc2"] = gb_aligned["dG_flat"].values if "dG_flat" in gb_aligned.columns else rdeco["dG_mem_wat"].values
    df["burial"] = 1.0 - df["psa_min_mem"].values / np.maximum(df["tpsa"].values, 1e-6)
    df["is_rz"] = df["source"].str.contains("1c02090", na=False)
    df["exo"] = df["HA"].values - df["ring"].values

    # Load our local 3D physics & OOF arrays
    p2 = pd.read_csv(ROOT / "scratch/hc/physics_v2_3444.csv")
    p3 = pd.read_csv(ROOT / "scratch/hc/track_phys3d/phys3d_v3_3444.csv")
    p5 = pd.read_csv(ROOT / "scratch/hc/track_phys3d/phys3d_pmf_v5_3444.csv")
    assert (p3["InchiKey"].values == df["InchiKey"].values).all()
    assert (p5["InchiKey"].values == df["InchiKey"].values).all()

    z = lambda x: (x - np.mean(x)) / (np.std(x) + 1e-12)
    zf_pmf = -p5["v5_qm_np_bar_kT4"].values
    zf_hct = p3["hct_asym1_all_dG_kT40"].values
    zf_hbd = -p3["hbd_q2B_max_min"].values
    zf_phys_combo = 0.45 * z(zf_pmf) + 0.35 * z(zf_hct) + 0.20 * z(zf_hbd)
    cal_pmf = cal_ols(zf_pmf, bm)
    cal_phys_combo = cal_ols(zf_phys_combo, bm)

    gnn_pure_v2 = np.load(ROOT / "scratch/hc/track_gnn3d/oof_pure3d_gnn_v2.npy")
    gnn_res_v2 = np.load(ROOT / "scratch/hc/track_gnn3d/oof_physres_3d_gnn_v2.npy")
    pure_ml_ens = np.load(ROOT / "scratch/hc/oof_FINAL_Pure3D_ML_GNNv2+SVR+CB.npy")
    combo_cal_rmse = np.load(ROOT / "scratch/hc/oof_FINAL_3D_Combo_Cal_RMSE.npy")
    combo_cal_cliff = np.load(ROOT / "scratch/hc/oof_FINAL_3D_Combo_Cal_Cliff.npy")
    combo_cal_bal = np.load(ROOT / "scratch/hc/oof_FINAL_3D_Combo_Cal_Balanced.npy")
    combo_rank_all = np.load(ROOT / "scratch/hc/oof_FINAL_3D_Combo_Rank_All.npy")

    # Reconstruct Claude's best blend: RankAvg(strict_qmgnn, -dG_flat)
    claude_qmgnn = bm.refs["strict_qmgnn"]
    claude_obc2 = bm.refs["baseline_OBC2"]
    claude_neg_dG_flat = -df["dG_flat_obc2"].values
    claude_rankavg = 0.5 * rank01(claude_qmgnn) + 0.5 * rank01(claude_neg_dG_flat)

    # All models dictionary: name -> (array, is_calibrated, family)
    models = {
        "Claude: TPSA (2D)":              (bm.refs["ref_negTPSA"], False, "Claude 2D/3D"),
        "Claude: min 3D-PSA (mem)":       (-df["psa_min_mem"].values, False, "Claude 2D/3D"),
        "Claude: OBC2 dG (300K)":         (claude_obc2, False, "Claude 2D/3D"),
        "Claude: HCT_mbondi (300K)":      (bm.refs["HCT_mbondi"], False, "Claude 2D/3D"),
        "Claude: 3D-GNN+AIMNet2":         (claude_qmgnn, True, "Claude 2D/3D"),
        "Claude: RankAvg(GNN+QM,dGflat)": (claude_rankavg, False, "Claude 2D/3D"),
        "Ours: IMM1-GB PMF (1 Eq, ZF)":   (zf_pmf, False, "Our 3D Physics"),
        "Ours: HCT_asym1 (kT=4, ZF)":     (zf_hct, False, "Our 3D Physics"),
        "Ours: IMM1-GB+HCT+HBD (ZF)":     (zf_phys_combo, False, "Our 3D Physics"),
        "Ours: IMM1-GB PMF (Cal)":        (cal_pmf, True, "Our 3D Physics"),
        "Ours: Pure3D_GeoGNN_v2 (SWA)":   (gnn_pure_v2, True, "Our Pure 3D-ML"),
        "Ours: Pure3D_ML_Ensemble":       (pure_ml_ens, True, "Our Pure 3D-ML"),
        "Ours: PhysRes_3D_GeoGNN_v2":     (gnn_res_v2, True, "Our Phys+3D-ML"),
        "Ours: 3D_Combo_Cal_RMSE":        (combo_cal_rmse, True, "Our Phys+3D-ML"),
        "Ours: 3D_Combo_Cal_Balanced":    (combo_cal_bal, True, "Our Phys+3D-ML"),
        "Ours: 3D_Combo_Cal_Cliff":       (combo_cal_cliff, True, "Our Phys+3D-ML"),
        "Ours: 3D_Combo_Rank_All":        (combo_rank_all, False, "Our Phys+3D-ML"),
    }

    # Add key 3D descriptors for anomaly diagnosis
    df["pmf_barrier"] = p5["v5_qm_np_bar_kT4"].values
    df["hct_asym_dG"] = p3["hct_asym1_all_dG_kT40"].values
    df["hbd_q2B_max"] = p3["hbd_q2B_max_min"].values
    df["pred_physres"] = gnn_res_v2
    df["pred_combo_rmse"] = combo_cal_rmse
    df["pred_pmf_cal"] = cal_pmf
    df["pred_claude_qmgnn"] = claude_qmgnn
    df["pred_claude_rankavg"] = claude_rankavg

    return bm, df, models


def eval_by_group(df: pd.DataFrame, models: dict, group_col: str, min_n: int):
    """Compute within-group and between-group metrics for all models."""
    y = df["y"].values
    vc = df[group_col].value_counts()
    valid_groups = vc[vc >= min_n].index.tolist()
    valid_groups = [g for g in valid_groups if g != "NONE"]

    per_group_rows = []
    for g in valid_groups:
        idx = np.where(df[group_col].values == g)[0]
        yg = y[idx]
        sub = df.iloc[idx]
        row = {
            "group": g,
            "n": len(idx),
            "y_mean": float(np.mean(yg)),
            "y_sd": float(np.std(yg)),
            "y_min": float(np.min(yg)),
            "y_max": float(np.max(yg)),
            "y_range": float(np.max(yg) - np.min(yg)),
            "frac_floor": float(np.mean(sub["floor"].values)),
            "frac_rz": float(np.mean(sub["is_rz"].values)),
            "frac_charged_ph74": float(np.mean(sub["q74"].values != 0)),
            "mean_abs_q74": float(np.mean(np.abs(sub["q74"].values))),
            "mean_tpsa": float(np.mean(sub["tpsa"].values)),
            "sd_tpsa": float(np.std(sub["tpsa"].values)),
            "mean_clogp": float(np.mean(sub["clogp"].values)),
            "sd_clogp": float(np.std(sub["clogp"].values)),
            "max_clogp": float(np.max(sub["clogp"].values)),
            "mean_hbd": float(np.mean(sub["hbd"].values)),
            "mean_ha": float(np.mean(sub["HA"].values)),
            "mean_ring": float(np.mean(sub["ring"].values)),
            "rho_clogp": safe_spearman(sub["clogp"].values, yg),
            "rho_ha": safe_spearman(-sub["HA"].values, yg),
            "rho_q74": safe_spearman(-np.abs(sub["q74"].values), yg),
            "rho_hbd": safe_spearman(-sub["hbd"].values, yg),
            "top_source": str(sub["source"].mode().iloc[0]),
            "example_id": str(sub["ID"].iloc[0]),
        }
        for mname, (arr, is_cal, _) in models.items():
            pg = arr[idx]
            row[f"rho|{mname}"] = safe_spearman(pg, yg)
            if is_cal:
                row[f"rmse|{mname}"] = safe_rmse(pg, yg)
                row[f"bias|{mname}"] = float(np.mean(pg - yg))
                # Within-group mean-centered RMSE (isolates side-chain ranking + slope error)
                row[f"crmse|{mname}"] = safe_rmse(pg - np.mean(pg), yg - np.mean(yg))
        per_group_rows.append(row)

    gdf = pd.DataFrame(per_group_rows)

    # Aggregate model summary across these groups
    model_summary = {}
    weights = gdf["n"].values.astype(float)
    y_means = gdf["y_mean"].values

    for mname, (arr, is_cal, fam) in models.items():
        rhos = gdf[f"rho|{mname}"].values
        valid = np.isfinite(rhos)
        w_valid = weights[valid]
        r_valid = rhos[valid]

        # Between-group series mean prediction
        pred_means = np.array([float(np.mean(arr[df[group_col].values == g])) for g in gdf["group"].values])
        between_rho = safe_spearman(pred_means, y_means)
        between_rmse = safe_rmse(pred_means, y_means) if is_cal else np.nan
        between_r2 = safe_r2(pred_means, y_means) if is_cal else np.nan

        entry = {
            "family": fam,
            "is_calibrated": is_cal,
            "n_groups": int(valid.sum()),
            "n_compounds": int(w_valid.sum()),
            "median_within_rho": float(np.median(r_valid)),
            "weighted_within_rho": float(np.sum(w_valid * r_valid) / np.sum(w_valid)),
            "unweighted_within_rho": float(np.mean(r_valid)),
            "pct_pos_rho": float(100.0 * np.mean(r_valid > 0)),
            "pct_gt03_rho": float(100.0 * np.mean(r_valid > 0.30)),
            "pct_neg_rho": float(100.0 * np.mean(r_valid < 0)),
            "n_neg_rho": int(np.sum(r_valid < 0)),
            "between_series_rho": between_rho,
            "between_series_rmse": between_rmse,
            "between_series_r2": between_r2,
        }
        if is_cal:
            rmses = gdf[f"rmse|{mname}"].values
            crmses = gdf[f"crmse|{mname}"].values
            biases = gdf[f"bias|{mname}"].values
            entry["median_series_rmse"] = float(np.median(rmses))
            entry["weighted_series_rmse"] = float(np.sum(weights * rmses) / np.sum(weights))
            entry["median_centered_rmse"] = float(np.median(crmses))
            entry["max_series_rmse"] = float(np.max(rmses))
            entry["n_high_rmse_gt075"] = int(np.sum(rmses > 0.75))
            entry["n_high_bias_gt045"] = int(np.sum(np.abs(biases) > 0.45))
        model_summary[mname] = entry

    return gdf, model_summary


def eval_papers(df: pd.DataFrame, models: dict):
    """Paper-by-paper + Rzepiela vs Non-Rzepiela pooled vs Source-Centered Non-Rzepiela."""
    y = df["y"].values
    is_rz = df["is_rz"].values
    nrz_idx = np.where(~is_rz)[0]

    # Source-centered non-Rzepiela y (removes inter-paper assay offsets, eta^2=0.553)
    nrz_df = df.iloc[nrz_idx].copy()
    src_means = nrz_df.groupby("source")["y"].transform("mean").values
    y_nrz_centered = nrz_df["y"].values - src_means

    summary = {}
    for mname, (arr, is_cal, fam) in models.items():
        # Also center prediction by source mean? Wait — Claude only centered y by source mean
        # Let's compute BOTH: rho(pred, y - y_paper_mean) [exact Claude protocol] AND rho(pred - pred_paper_mean, y - y_paper_mean)
        p_nrz = arr[nrz_idx]
        p_nrz_centered = p_nrz - pd.Series(p_nrz).groupby(nrz_df["source"].values).transform("mean").values
        summary[mname] = {
            "family": fam,
            "is_calibrated": is_cal,
            "all_3444_rho": safe_spearman(arr, y),
            "rz_3220_rho": safe_spearman(arr[is_rz], y[is_rz]),
            "nrz_224_pooled_rho": safe_spearman(p_nrz, y[nrz_idx]),
            "nrz_224_y_centered_rho": safe_spearman(p_nrz, y_nrz_centered),
            "nrz_224_both_centered_rho": safe_spearman(p_nrz_centered, y_nrz_centered),
            "all_3444_rmse": safe_rmse(arr, y) if is_cal else np.nan,
            "rz_3220_rmse": safe_rmse(arr[is_rz], y[is_rz]) if is_cal else np.nan,
            "nrz_224_rmse": safe_rmse(p_nrz, y[nrz_idx]) if is_cal else np.nan,
        }

    # Individual papers with n >= 7
    paper_rows = []
    vc = df["source"].value_counts()
    for src, cnt in vc.items():
        if cnt < 7:
            continue
        idx = np.where(df["source"].values == src)[0]
        yg = y[idx]
        row = {
            "source": src,
            "n": int(cnt),
            "y_mean": float(np.mean(yg)),
            "y_sd": float(np.std(yg)),
            "mean_tpsa": float(np.mean(df["tpsa"].values[idx])),
            "mean_ha": float(np.mean(df["HA"].values[idx])),
            "frac_charged": float(np.mean(df["q74"].values[idx] != 0)),
        }
        for mname, (arr, is_cal, _) in models.items():
            row[f"rho|{mname}"] = safe_spearman(arr[idx], yg)
            if is_cal:
                row[f"rmse|{mname}"] = safe_rmse(arr[idx], yg)
                row[f"bias|{mname}"] = float(np.mean(arr[idx] - yg))
        paper_rows.append(row)

    return summary, pd.DataFrame(paper_rows)


def eval_refcpd(df: pd.DataFrame, models: dict):
    """Exact Claude refcpd protocol: 73 Strategy B series (n>=10 and >=5 non-ref members)."""
    y_all = df["y"].values
    series_col = "B_ring_walk_with_substituent_sites"
    vc = df[series_col].value_counts()
    ref_records = []

    for g, cnt in vc.items():
        if cnt < 10 or g == "NONE":
            continue
        sub = df[df[series_col] == g]
        min_exo = sub["exo"].min()
        ref_mask = sub["exo"] == min_exo
        n_oth = int((~ref_mask).sum())
        if n_oth < 5:
            continue
        ref_idx = sub[ref_mask].index.values
        oth_idx = sub[~ref_mask].index.values
        ref_records.append({
            "series": g,
            "n_total": int(cnt),
            "n_ref": int(len(ref_idx)),
            "n_oth": n_oth,
            "y_ref": float(np.mean(y_all[ref_idx])),
            "y_oth": float(np.mean(y_all[oth_idx])),
            "ref_idx": ref_idx,
        })

    y_ref = np.array([r["y_ref"] for r in ref_records])
    y_oth = np.array([r["y_oth"] for r in ref_records])

    rows = []
    for mname, (arr, is_cal, fam) in models.items():
        # For zero-fit models, also compute quantile-mapped prediction onto y distribution (Claude protocol)
        arr_q = arr if is_cal else qmap_to_y(arr, y_all)
        p_ref_raw = np.array([float(np.mean(arr[r["ref_idx"]])) for r in ref_records])
        p_ref_cal = np.array([float(np.mean(arr_q[r["ref_idx"]])) for r in ref_records])

        rho_ref = safe_spearman(p_ref_raw, y_ref)
        rho_oth = safe_spearman(p_ref_raw, y_oth)
        rmse_ref = safe_rmse(p_ref_cal, y_ref)
        mae_ref = float(np.mean(np.abs(p_ref_cal - y_ref)))

        # Quadrant accuracy at Log Peff = -6.0
        true_hi = y_ref >= -6.0
        pred_hi = p_ref_cal >= -6.0
        tp = int(np.sum(true_hi & pred_hi))
        tn = int(np.sum((~true_hi) & (~pred_hi)))
        fp = int(np.sum((~true_hi) & pred_hi))
        fn = int(np.sum(true_hi & (~pred_hi)))
        quad_acc = 100.0 * (tp + tn) / len(y_ref)

        rows.append({
            "model": mname,
            "family": fam,
            "is_calibrated": is_cal,
            "n_series": len(ref_records),
            "rho_vs_y_ref": rho_ref,
            "rho_vs_y_oth": rho_oth,
            "rmse_y_ref": rmse_ref,
            "mae_y_ref": mae_ref,
            "quad_acc_pct": quad_acc,
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        })

    return pd.DataFrame(rows).sort_values("rho_vs_y_ref", ascending=False)


def eval_strata(df: pd.DataFrame, models: dict):
    """Comprehensive chemical regime, pH 7.4 charge, cLogP, and floor strata."""
    y = df["y"].values
    bur_q1, bur_q2 = np.quantile(df["burial"].values, [1 / 3, 2 / 3])
    ha_q1, ha_q2 = np.quantile(df["HA"].values, [1 / 3, 2 / 3])

    strata_defs = [
        ("ALL (N=3,444)", np.ones(len(df), dtype=bool)),
        ("Source: Rzepiela 2022", df["is_rz"].values),
        ("Source: Non-Rzepiela (14 papers)", ~df["is_rz"].values),
        # HBD strata
        ("HBD <= 2", df["hbd"].values <= 2),
        ("HBD == 3", df["hbd"].values == 3),
        ("HBD >= 4 (Claude collapse)", df["hbd"].values >= 4),
        # Size / HA strata
        ("Size: Small HA (<=Q1)", df["HA"].values <= ha_q1),
        ("Size: Mid HA", (df["HA"].values > ha_q1) & (df["HA"].values <= ha_q2)),
        ("Size: Large HA (>Q2)", df["HA"].values > ha_q2),
        ("Size: Very Large HA >= 45", df["HA"].values >= 45),
        # Ring size strata
        ("Ring <= 13", df["ring"].values <= 13),
        ("Ring == 14", df["ring"].values == 14),
        ("Ring >= 15", df["ring"].values >= 15),
        # Burial tertiles
        ("Burial: Low (<Q1)", df["burial"].values <= bur_q1),
        ("Burial: Mid", (df["burial"].values > bur_q1) & (df["burial"].values <= bur_q2)),
        ("Burial: High (>Q2)", df["burial"].values > bur_q2),
        # pH 7.4 charge states
        ("pH 7.4: Neutral (q74 = 0)", df["q74"].values == 0),
        ("pH 7.4: Monocation (q74 = +1)", df["q74"].values == 1),
        ("pH 7.4: Dication (q74 = +2)", df["q74"].values == 2),
        ("pH 7.4: Polycation (q74 >= +3)", df["q74"].values >= 3),
        ("pH 7.4: Any Charged (q74 != 0)", df["q74"].values != 0),
        # Lipophilicity (cLogP) bins — check high-cLogP turnover / membrane trapping!
        ("cLogP < 2.0 (Hydrophilic)", df["clogp"].values < 2.0),
        ("cLogP 2.0 - 4.0 (Sweet spot)", (df["clogp"].values >= 2.0) & (df["clogp"].values < 4.0)),
        ("cLogP 4.0 - 6.0 (Lipophilic)", (df["clogp"].values >= 4.0) & (df["clogp"].values < 6.0)),
        ("cLogP >= 6.0 (Hyper-lipophilic)", df["clogp"].values >= 6.0),
        # Assay floor
        ("Non-Floor (y > -8.0)", ~df["floor"].values),
        ("Assay Floor (y <= -8.0)", df["floor"].values),
    ]

    rows = []
    for sname, mask in strata_defs:
        n = int(mask.sum())
        if n < 5:
            continue
        ys = y[mask]
        row = {
            "stratum": sname,
            "n": n,
            "y_mean": float(np.mean(ys)),
            "y_sd": float(np.std(ys)),
        }
        for mname, (arr, is_cal, _) in models.items():
            ps = arr[mask]
            row[f"rho|{mname}"] = safe_spearman(ps, ys)
            if is_cal:
                row[f"rmse|{mname}"] = safe_rmse(ps, ys)
                row[f"bias|{mname}"] = float(np.mean(ps - ys))
        rows.append(row)

    return pd.DataFrame(rows)


def eval_stereoisomers_and_cliffs(bm: StrictBenchmark, df: pd.DataFrame, models: dict):
    """Evaluate all 89 conformational cliffs AND exact 2D-constitutional stereoisomer pairs."""
    from rdkit import Chem
    # Find exact stereoisomer pairs: same non-isomeric canonical SMILES, different InchiKey
    flat_smi = []
    for s in df["smiles"].values:
        m = Chem.MolFromSmiles(s)
        flat_smi.append(Chem.MolToSmiles(m, isomericSmiles=False, canonical=True) if m else s)
    df_tmp = pd.DataFrame({"flat": flat_smi, "y": df["y"].values, "ID": df["ID"].values})

    stereo_pairs_all = []
    stereo_pairs_cliff = []
    for flat, grp in df_tmp.groupby("flat"):
        if len(grp) < 2:
            continue
        idxs = grp.index.values
        for a_i in range(len(idxs)):
            for b_i in range(a_i + 1, len(idxs)):
                i, j = int(idxs[a_i]), int(idxs[b_i])
                dy = abs(df["y"].values[i] - df["y"].values[j])
                if dy >= 0.3:
                    stereo_pairs_all.append((i, j, float(df["y"].values[i]), float(df["y"].values[j])))
                if dy >= 0.5:
                    stereo_pairs_cliff.append((i, j, float(df["y"].values[i]), float(df["y"].values[j])))

    def pair_acc(arr, pairs):
        if not pairs:
            return np.nan, 0, 0
        score = 0.0
        ties = 0
        for i, j, ya, yb in pairs:
            if abs(arr[i] - arr[j]) < 1e-12:
                score += 0.5
                ties += 1
            elif (arr[i] > arr[j]) == (ya > yb):
                score += 1.0
        return float(score / len(pairs)), len(pairs), ties

    out = {"n_stereo_dy03": len(stereo_pairs_all), "n_stereo_dy05": len(stereo_pairs_cliff),
           "n_conf_cliffs": len(bm.cliff_pairs["conformational"]), "models": {}}
    for mname, (arr, is_cal, fam) in models.items():
        ca, _, ct = pair_acc(arr, bm.cliff_pairs["conformational"])
        sa3, _, st3 = pair_acc(arr, stereo_pairs_all)
        sa5, _, st5 = pair_acc(arr, stereo_pairs_cliff)
        out["models"][mname] = {
            "conf_cliff_acc_89": ca,
            "conf_cliff_ties": ct,
            "stereo_acc_dy03": sa3,
            "stereo_ties_dy03": st3,
            "stereo_acc_dy05": sa5,
            "stereo_ties_dy05": st5,
        }
    return out


def head_to_head_series(gdf: pd.DataFrame, challenger: str, baselines: list[str]) -> dict:
    """Series-by-series win/loss/tie counts comparing challenger vs each baseline."""
    res = {}
    rc = gdf[f"rho|{challenger}"].values
    for b in baselines:
        rb = gdf[f"rho|{b}"].values
        m = np.isfinite(rc) & np.isfinite(rb)
        diff = rc[m] - rb[m]
        res[b] = {
            "n_series": int(m.sum()),
            "wins": int(np.sum(diff > 1e-6)),
            "losses": int(np.sum(diff < -1e-6)),
            "win_rate_pct": float(100.0 * np.mean(diff > 1e-6)),
            "median_delta_rho": float(np.median(diff)),
            "mean_delta_rho": float(np.mean(diff)),
            "wins_gt01": int(np.sum(diff > 0.10)),
            "losses_gt01": int(np.sum(diff < -0.10)),
        }
    return res


def main():
    print("Loading master dataset (N=3,444), Claude series tables, and all 17 models...")
    bm, df, models = load_master_and_models()
    print(f"Verified 1:1 InchiKey alignment across all {len(df)} compounds and {len(models)} models.\n")

    # 1. Evaluate across all 4 series typologies
    print("=== 1. SERIES TYPOLOGY BENCHMARKS ===")
    gdf_B75, sum_B75 = eval_by_group(df, models, "B_ring_walk_with_substituent_sites", min_n=10)
    gdf_B36, sum_B36 = eval_by_group(df, models, "B_ring_walk_with_substituent_sites", min_n=25)
    gdf_A32, sum_A32 = eval_by_group(df, models, "A_ring_skeleton", min_n=10)
    gdf_A28, sum_A28 = eval_by_group(df, models, "A_ring_skeleton", min_n=15)
    gdf_C47, sum_C47 = eval_by_group(df, models, "C_amide_segment_sequence", min_n=10)
    gdf_E40, sum_E40 = eval_by_group(df, models, "E_old_scaf", min_n=10)
    gdf_E20, sum_E20 = eval_by_group(df, models, "E_old_scaf", min_n=40)

    gdf_B75.to_csv(OUT_DIR / "seriesB_75_full_metrics.csv", index=False)
    gdf_B36.to_csv(OUT_DIR / "seriesB_36_large_metrics.csv", index=False)
    gdf_A32.to_csv(OUT_DIR / "seriesA_32_ring_metrics.csv", index=False)
    gdf_E40.to_csv(OUT_DIR / "scaf_40_metrics.csv", index=False)

    print("\n--- Strategy B (75 series, n>=10, 2,892 cpds) ---")
    print(f"{'Model':34s} | {'Med ρ':>6s} | {'Wtd ρ':>6s} | {'%Pos':>5s} | {'<0':>3s} | {'Btw ρ':>6s} | {'MedRMSE':>7s} | {'cRMSE':>6s}")
    print("-" * 94)
    for m, s in sum_B75.items():
        rmse_s = f"{s.get('median_series_rmse', np.nan):7.3f}" if s["is_calibrated"] else "    N/A"
        crmse_s = f"{s.get('median_centered_rmse', np.nan):6.3f}" if s["is_calibrated"] else "   N/A"
        print(f"{m:34s} | {s['median_within_rho']:+6.3f} | {s['weighted_within_rho']:+6.3f} | "
              f"{s['pct_pos_rho']:5.1f} | {s['n_neg_rho']:3d} | {s['between_series_rho']:+6.3f} | {rmse_s} | {crmse_s}")

    print("\n--- Strategy A Ring-Core vs Decoration (28 rings n>=15; across-ring 32 rings n>=10) ---")
    print(f"{'Model':34s} | {'WtdInρ':>6s} | {'MedInρ':>6s} | {'UnwInρ':>6s} | {'<0':>3s} | {'AcrRingρ':>8s} | {'AcrR2':>6s}")
    print("-" * 86)
    for m in models:
        s28 = sum_A28[m]
        s32 = sum_A32[m]
        r2s = f"{s32['between_series_r2']:+6.2f}" if s32["is_calibrated"] else "   N/A"
        print(f"{m:34s} | {s28['weighted_within_rho']:+6.3f} | {s28['median_within_rho']:+6.3f} | "
              f"{s28['unweighted_within_rho']:+6.3f} | {s28['n_neg_rho']:3d} | {s32['between_series_rho']:+8.3f} | {r2s}")

    # Head-to-head win rates on 75 Strategy B series
    h2h_physres = head_to_head_series(
        gdf_B75, "Ours: PhysRes_3D_GeoGNN_v2",
        ["Claude: TPSA (2D)", "Claude: min 3D-PSA (mem)", "Claude: OBC2 dG (300K)",
         "Claude: 3D-GNN+AIMNet2", "Claude: RankAvg(GNN+QM,dGflat)", "Ours: IMM1-GB PMF (1 Eq, ZF)"]
    )
    h2h_combo = head_to_head_series(
        gdf_B75, "Ours: 3D_Combo_Cal_RMSE",
        ["Claude: TPSA (2D)", "Claude: min 3D-PSA (mem)", "Claude: OBC2 dG (300K)",
         "Claude: 3D-GNN+AIMNet2", "Claude: RankAvg(GNN+QM,dGflat)", "Ours: PhysRes_3D_GeoGNN_v2"]
    )
    print("\n--- Head-to-Head Win Rates across 75 Strategy B Series ---")
    for champ, hdict in [("PhysRes_3D_GeoGNN_v2", h2h_physres), ("3D_Combo_Cal_RMSE", h2h_combo)]:
        print(f"\n  {champ} vs:")
        for b, st in hdict.items():
            print(f"    {b:32s}: {st['wins']:2d}W / {st['losses']:2d}L ({st['win_rate_pct']:5.1f}%), "
                  f"med Δρ={st['median_delta_rho']:+.3f}, mean Δρ={st['mean_delta_rho']:+.3f} "
                  f"(big wins>0.1: {st['wins_gt01']}, big losses<-0.1: {st['losses_gt01']})")

    # 2. Papers & Source-Centered Non-Rzepiela
    print("\n=== 2. PAPER / SOURCE ANALYSIS (POOLED vs SOURCE-CENTERED NON-RZEPIELA) ===")
    paper_sum, paper_df = eval_papers(df, models)
    paper_df.to_csv(OUT_DIR / "paper_metrics.csv", index=False)
    print(f"{'Model':34s} | {'All':>6s} | {'Rz3220':>6s} | {'NRzPool':>7s} | {'NRz(yC)':>7s} | {'NRz(bC)':>7s} | {'NRzRMSE':>7s}")
    print("-" * 92)
    for m, s in paper_sum.items():
        rm = f"{s['nrz_224_rmse']:7.3f}" if s["is_calibrated"] else "    N/A"
        print(f"{m:34s} | {s['all_3444_rho']:+6.3f} | {s['rz_3220_rho']:+6.3f} | "
              f"{s['nrz_224_pooled_rho']:+7.3f} | {s['nrz_224_y_centered_rho']:+7.3f} | "
              f"{s['nrz_224_both_centered_rho']:+7.3f} | {rm}")

    print("\n--- Individual Papers (n>=7) ---")
    key_m = ["Claude: TPSA (2D)", "Claude: OBC2 dG (300K)", "Claude: 3D-GNN+AIMNet2",
             "Ours: IMM1-GB PMF (1 Eq, ZF)", "Ours: PhysRes_3D_GeoGNN_v2", "Ours: 3D_Combo_Cal_RMSE"]
    hdr = f"{'Paper':34s} | {'n':>4s} | {'yMean':>5s} | " + " | ".join(f"{k.split(': ')[1][:10]:>10s}" for k in key_m)
    print(hdr)
    print("-" * len(hdr))
    for _, r in paper_df.iterrows():
        vals = " | ".join(f"{r[f'rho|{k}']:+10.3f}" for k in key_m)
        print(f"{r['source'][:34]:34s} | {int(r['n']):4d} | {r['y_mean']:+5.2f} | {vals}")

    # 3. Reference Compound Benchmark (73 Strategy B series)
    print("\n=== 3. REFERENCE COMPOUND PREDICTION (73 Strategy B Series) ===")
    ref_df = eval_refcpd(df, models)
    ref_df.to_csv(OUT_DIR / "refcpd_73_model_comparison.csv", index=False)
    print(f"{'Model':34s} | {'ρ(y_ref)':>8s} | {'ρ(y_oth)':>8s} | {'RMSE':>6s} | {'Quad%':>6s} | TP/TN/FP/FN")
    print("-" * 88)
    for _, r in ref_df.iterrows():
        print(f"{r['model']:34s} | {r['rho_vs_y_ref']:+8.3f} | {r['rho_vs_y_oth']:+8.3f} | "
              f"{r['rmse_y_ref']:6.3f} | {r['quad_acc_pct']:5.1f}% | {int(r['TP'])}/{int(r['TN'])}/{int(r['FP'])}/{int(r['FN'])}")

    # 4. Chemical Regime, pH 7.4 Charge, cLogP, and Floor Strata
    print("\n=== 4. CHEMICAL REGIMES, pH 7.4 IONIZATION, cLogP & FLOOR STRATA ===")
    strata_df = eval_strata(df, models)
    strata_df.to_csv(OUT_DIR / "strata_metrics.csv", index=False)
    hdr = f"{'Stratum':32s} | {'n':>4s} | {'TPSA':>6s} | {'OBC2':>6s} | {'ClGNN':>6s} | {'PMF':>6s} | {'PhRes':>6s} | {'Combo':>6s} | {'PhRMSE':>6s} | {'PhBias':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for _, r in strata_df.iterrows():
        print(f"{r['stratum'][:32]:32s} | {int(r['n']):4d} | "
              f"{r['rho|Claude: TPSA (2D)']:+6.3f} | {r['rho|Claude: OBC2 dG (300K)']:+6.3f} | "
              f"{r['rho|Claude: 3D-GNN+AIMNet2']:+6.3f} | {r['rho|Ours: IMM1-GB PMF (1 Eq, ZF)']:+6.3f} | "
              f"{r['rho|Ours: PhysRes_3D_GeoGNN_v2']:+6.3f} | {r['rho|Ours: 3D_Combo_Cal_RMSE']:+6.3f} | "
              f"{r['rmse|Ours: PhysRes_3D_GeoGNN_v2']:6.3f} | {r['bias|Ours: PhysRes_3D_GeoGNN_v2']:+6.3f}")

    # 5. Cliffs & Stereoisomers
    print("\n=== 5. CONFORMATIONAL CLIFFS (89) & STEREOISOMER PAIRS ===")
    cliff_res = eval_stereoisomers_and_cliffs(bm, df, models)
    print(f"Found {cliff_res['n_stereo_dy03']} stereoisomer pairs (|dy|>=0.3) and {cliff_res['n_stereo_dy05']} cliff stereoisomer pairs (|dy|>=0.5)")
    for m, d in cliff_res["models"].items():
        print(f"  {m:34s}: ConfCliff(89)={d['conf_cliff_acc_89']:.3f} (ties={d['conf_cliff_ties']:2d}) | "
              f"Stereo(>=0.3)={d['stereo_acc_dy03']:.3f} | Stereo(>=0.5)={d['stereo_acc_dy05']:.3f}")

    # 6. Unusual / Inverted / High-RMSE / High-Bias Strategy B Series Audit
    print("\n=== 6. UNUSUAL SERIES & FAILURE MODE AUDIT (Strategy B, n>=10) ===")
    g = gdf_B75.copy()
    flag_inv_tpsa = g["rho|Claude: TPSA (2D)"] < 0
    flag_inv_physres = g["rho|Ours: PhysRes_3D_GeoGNN_v2"] < 0.05
    flag_inv_combo = g["rho|Ours: 3D_Combo_Cal_RMSE"] < 0.05
    flag_high_rmse = g["rmse|Ours: PhysRes_3D_GeoGNN_v2"] > 0.75
    flag_high_bias = g["bias|Ours: PhysRes_3D_GeoGNN_v2"].abs() > 0.45
    unusual = g[flag_inv_tpsa | flag_inv_physres | flag_inv_combo | flag_high_rmse | flag_high_bias].copy()

    def tag_flags(row):
        tags = []
        if row["rho|Claude: TPSA (2D)"] < 0:
            tags.append("TPSA_INV")
        if row["rho|Ours: PhysRes_3D_GeoGNN_v2"] < 0:
            tags.append("PHYSRES_NEG")
        elif row["rho|Ours: PhysRes_3D_GeoGNN_v2"] < 0.05:
            tags.append("PHYSRES_FLAT")
        if row["rho|Ours: 3D_Combo_Cal_RMSE"] < 0:
            tags.append("COMBO_NEG")
        if row["rmse|Ours: PhysRes_3D_GeoGNN_v2"] > 0.75:
            tags.append("HIGH_RMSE")
        if abs(row["bias|Ours: PhysRes_3D_GeoGNN_v2"]) > 0.45:
            tags.append("HIGH_BIAS")
        return ",".join(tags)

    unusual["flags"] = unusual.apply(tag_flags, axis=1)
    unusual = unusual.sort_values(["rho|Ours: PhysRes_3D_GeoGNN_v2", "rmse|Ours: PhysRes_3D_GeoGNN_v2"])
    unusual.to_csv(OUT_DIR / "unusual_series_audit.csv", index=False)

    print(f"Flagged {len(unusual)} / {len(g)} Strategy B series (n>=10):")
    print(f"  TPSA inverted (<0):                  {int(flag_inv_tpsa.sum())} / 75")
    print(f"  Claude OBC2 inverted (<0):           {int((g['rho|Claude: OBC2 dG (300K)'] < 0).sum())} / 75")
    print(f"  Claude 3D-GNN+AIMNet2 inverted (<0): {int((g['rho|Claude: 3D-GNN+AIMNet2'] < 0).sum())} / 75")
    print(f"  Ours IMM1-GB PMF inverted (<0):      {int((g['rho|Ours: IMM1-GB PMF (1 Eq, ZF)'] < 0).sum())} / 75")
    print(f"  Ours PhysRes_3D_GeoGNN_v2 <0:        {int((g['rho|Ours: PhysRes_3D_GeoGNN_v2'] < 0).sum())} / 75")
    print(f"  Ours 3D_Combo_Cal_RMSE <0:           {int((g['rho|Ours: 3D_Combo_Cal_RMSE'] < 0).sum())} / 75")
    print(f"  Ours PhysRes RMSE > 0.75:            {int(flag_high_rmse.sum())} / 75")
    print(f"  Ours PhysRes |Bias| > 0.45:          {int(flag_high_bias.sum())} / 75")

    print("\n--- Detailed Unusual Series List (sorted by PhysRes ρ) ---")
    for _, r in unusual.iterrows():
        print(
            f"  [{r['flags']:30s}] n={int(r['n']):3d} | y={r['y_mean']:+5.2f}±{r['y_sd']:.2f} "
            f"| TPSA={r['rho|Claude: TPSA (2D)']:+5.2f} OBC2={r['rho|Claude: OBC2 dG (300K)']:+5.2f} "
            f"ClGNN={r['rho|Claude: 3D-GNN+AIMNet2']:+5.2f} PMF={r['rho|Ours: IMM1-GB PMF (1 Eq, ZF)']:+5.2f} "
            f"PhRes={r['rho|Ours: PhysRes_3D_GeoGNN_v2']:+5.2f} Combo={r['rho|Ours: 3D_Combo_Cal_RMSE']:+5.2f} "
            f"| RMSE={r['rmse|Ours: PhysRes_3D_GeoGNN_v2']:.2f} Bias={r['bias|Ours: PhysRes_3D_GeoGNN_v2']:+.2f} "
            f"| cLogP={r['mean_clogp']:.1f}(ρ={r['rho_clogp']:+.2f}) q74%={100*r['frac_charged_ph74']:4.0f}% "
            f"flr%={100*r['frac_floor']:3.0f}% | {r['group'][:42]}"
        )

    # Also locate Claude's Widest-Spread Series B (10 <= n <= 60)
    widest_cand = g[(g["n"] >= 10) & (g["n"] <= 60)].sort_values("y_range", ascending=False).iloc[0]
    print("\n--- Widest-Spread Strategy B Series (10<=n<=60) ---")
    print(f"  Series: {widest_cand['group']} (n={int(widest_cand['n'])}, y={widest_cand['y_min']:.2f}..{widest_cand['y_max']:.2f}, SD={widest_cand['y_sd']:.2f})")
    for m in ["Claude: TPSA (2D)", "Claude: min 3D-PSA (mem)", "Claude: OBC2 dG (300K)",
              "Claude: 3D-GNN+AIMNet2", "Ours: IMM1-GB PMF (1 Eq, ZF)",
              "Ours: PhysRes_3D_GeoGNN_v2", "Ours: 3D_Combo_Cal_RMSE", "Ours: 3D_Combo_Rank_All"]:
        rm_str = f" RMSE={widest_cand[f'rmse|{m}']:.3f}" if f"rmse|{m}" in widest_cand and pd.notna(widest_cand[f"rmse|{m}"]) else ""
        print(f"    {m:34s}: ρ={widest_cand[f'rho|{m}']:+.3f}{rm_str}")

    # Save complete JSON summary
    summary_payload = {
        "strategy_B_75": sum_B75,
        "strategy_B_36": sum_B36,
        "strategy_A_32": sum_A32,
        "strategy_A_28": sum_A28,
        "strategy_C_47": sum_C47,
        "scaf_E_40": sum_E40,
        "scaf_E_20": sum_E20,
        "head_to_head_B75_physres": h2h_physres,
        "head_to_head_B75_combo": h2h_combo,
        "papers_summary": paper_sum,
        "cliffs_and_stereo": cliff_res,
        "widest_series_B": {
            "group": widest_cand["group"],
            "n": int(widest_cand["n"]),
            "y_min": float(widest_cand["y_min"]),
            "y_max": float(widest_cand["y_max"]),
            "y_sd": float(widest_cand["y_sd"]),
            "metrics": {m: float(widest_cand[f"rho|{m}"]) for m in models},
        },
    }
    with open(OUT_DIR / "series_benchmark_summary.json", "w") as f:
        json.dump(summary_payload, f, indent=2)
    print(f"\nSaved all benchmark tables and JSON summary to {OUT_DIR}")


if __name__ == "__main__":
    main()
