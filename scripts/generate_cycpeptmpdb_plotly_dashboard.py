#!/usr/bin/env python3
"""
Generate a rich, interactive Plotly HTML benchmark dashboard for the
zero-leakage independent CycPeptMPDB validation (N = 2,176 unique train-disjoint
cyclic peptides across 28 series/assay cohorts, Physics-Only vs 3D-ML vs Combo).

Outputs:
  docs/CYCPEPTMPDB_INTERACTIVE_BENCHMARK.html
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
PRED_CSV = REPO_ROOT / "scratch" / "cycpeptmpdb_bench" / "cycpeptmpdb_predictions.csv"
SOURCE_CSV = REPO_ROOT / "scratch" / "cycpeptmpdb_bench" / "cycpeptmpdb_source_table.csv"
ASSAY_CSV = REPO_ROOT / "scratch" / "cycpeptmpdb_bench" / "cycpeptmpdb_assay_table.csv"
WS_CSV = REPO_ROOT / "scratch" / "cycpeptmpdb_bench" / "cycpeptmpdb_within_source_summary.csv"
LEN_CSV = REPO_ROOT / "scratch" / "cycpeptmpdb_bench" / "cycpeptmpdb_length_mw_table.csv"
LEAK_JSON = REPO_ROOT / "scratch" / "cycpeptmpdb_bench" / "leakage_audit.json"
RAW_CYC_CSV = REPO_ROOT / "data" / "cycpeptmpdb" / "CycPeptMPDB_Peptide_All.csv"
OUT_HTML = REPO_ROOT / "docs" / "CYCPEPTMPDB_INTERACTIVE_BENCHMARK.html"


MODELS = [
    {"key": "pred_IMM1_GB_plus_HCT100_100", "label": "IMM1-GB + HCT(1.00/1.00)", "short": "IMM1+HCT(1.00)", "family": "Physics-Only (Zero-Fit)", "color": "#0F766E"},
    {"key": "pred_IMM1_GB_PMF_085_085",     "label": "IMM1-GB PMF (0.85/0.85)",  "short": "IMM1-GB (0.85)", "family": "Physics-Only (Zero-Fit)", "color": "#0D9488"},
    {"key": "pred_HCT_asym1_kT40",          "label": "HCT_asym1_kT40",           "short": "HCT_asym1",      "family": "Physics-Only (Zero-Fit)", "color": "#14B8A6"},
    {"key": "pred_IMM1plusHCTplusHBD_Triad","label": "IMM1+HCT+HBD Triad",       "short": "Physics Triad",  "family": "Physics-Only (Zero-Fit)", "color": "#0284C7"},
    {"key": "pred_OBC2_300K",               "label": "OBC2 (300K)",              "short": "OBC2 (Iso)",     "family": "Physics Baseline",        "color": "#64748B"},
    {"key": "pred_Pure3D_GeoGNN_v2_SWA",    "label": "Pure3D_GeoGNN_v2_SWA",     "short": "Pure3D_GeoGNN",  "family": "3D-ML Only",              "color": "#7C3AED"},
    {"key": "pred_Pure3D_SVR",              "label": "Pure3D_SVR",               "short": "Pure3D_SVR",     "family": "3D-ML Only",              "color": "#A855F7"},
    {"key": "pred_PhysRes_3D_GeoGNN_v2_SWA","label": "PhysRes_3D_GeoGNN_v2_SWA", "short": "PhysRes_GeoGNN", "family": "Physics + 3D-ML Combo",   "color": "#EA580C"},
    {"key": "pred_3D_Combo_Cal_RMSE",       "label": "3D_Combo_Cal_RMSE",        "short": "3D_Combo_Cal",   "family": "Physics + 3D-ML Combo",   "color": "#DC2626"},
    {"key": "pred_3D_Combo_Rank",           "label": "3D_Combo_Rank",            "short": "3D_Combo_Rank",  "family": "Physics + 3D-ML Combo",   "color": "#B91C1C"},
    {"key": "pred_2D_TPSA",                 "label": "2D TPSA",                  "short": "2D TPSA",        "family": "2D Baseline",             "color": "#475569"},
    {"key": "pred_min_3D_PSA",              "label": "min 3D-PSA",               "short": "min 3D-PSA",     "family": "3D Static Baseline",      "color": "#94A3B8"},
    {"key": "pred_cLogP",                   "label": "cLogP",                    "short": "cLogP",          "family": "2D Baseline",             "color": "#D97706"},
]


def _clean_val(v, ndigits=3):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return None
    if isinstance(v, (np.floating, float)):
        return round(float(v), ndigits)
    if isinstance(v, (np.integer, int)):
        return int(v)
    return v


def build_payload():
    df = pd.read_csv(PRED_CSV, low_memory=False)
    src_df = pd.read_csv(SOURCE_CSV)
    asy_df = pd.read_csv(ASSAY_CSV)
    ws_df = pd.read_csv(WS_CSV)
    len_df = pd.read_csv(LEN_CSV)
    leak = json.loads(LEAK_JSON.read_text())

    # Join Sequence & Original_Name from raw CycPeptMPDB
    raw_meta = pd.read_csv(
        RAW_CYC_CSV,
        usecols=["ID", "Original_Name_in_Source_Literature", "Sequence"],
        low_memory=False,
    ).drop_duplicates("ID")
    df = df.merge(raw_meta, on="ID", how="left")

    # Build compact per-molecule records for fast client-side Plotly rendering
    # Store as columnar dict for compact size (~900 KB)
    cols_to_export = [
        "ID", "Source", "All_Sources", "Year", "Original_Name_in_Source_Literature",
        "Sequence", "smiles", "Molecule_Shape", "Monomer_Length",
        "PAMPA", "Caco2", "MDCK", "RRCK", "EPSA",
        "max_ecfp4_tanimoto_to_train", "is_scaffold_novel_t050",
        "MW", "TPSA_2D", "cLogP_2D", "HBD_2D", "n_nme_amide", "n_nh_amide",
        "imm1_pmf_bar_hct100", "imm1_pmf_trap_hct100", "sasa_pol_sr_mem",
        "sasa_hbdH_mem", "imhb_tight_mem",
    ] + [m["key"] for m in MODELS]

    records = {}
    for c in cols_to_export:
        s = df[c]
        if c in ("ID", "Year", "Monomer_Length", "HBD_2D", "n_nme_amide", "n_nh_amide"):
            records[c] = [None if pd.isna(x) else int(x) for x in s]
        elif c == "is_scaffold_novel_t050":
            records[c] = [bool(x) for x in s]
        elif s.dtype == object:
            records[c] = ["" if pd.isna(x) else str(x) for x in s]
        else:
            records[c] = [_clean_val(x, 3) for x in s]

    # Build list of selectable series cohorts (28 specific + 5 pooled assay views)
    # Match exact membership rules used in benchmark_cycpeptmpdb_independent.py
    cohorts = []
    # Pooled views first
    pooled_defs = [
        ("ALL_PAMPA", "PAMPA", "All Train-Disjoint PAMPA (Uncensored, 16+ Labs)"),
        ("ALL_Caco2", "Caco2", "All Train-Disjoint Caco-2 (Uncensored, 8+ Labs)"),
        ("ALL_RRCK",  "RRCK",  "All Train-Disjoint RRCK (Uncensored)"),
        ("ALL_MDCK",  "MDCK",  "All Train-Disjoint MDCK"),
        ("ALL_EPSA",  "EPSA",  "All Experimental EPSA (Chameleonic Polarity)"),
    ]
    for cid, assay, title in pooled_defs:
        vals = pd.to_numeric(df[assay], errors="coerce")
        if assay == "EPSA":
            mask = vals.notna()
        else:
            mask = vals.notna() & (vals > -9.99)
        idxs = np.where(mask.values)[0].tolist()
        cohorts.append({
            "id": cid,
            "label": f"{title} [n={len(idxs)}]",
            "short": cid.replace("ALL_", "Pooled "),
            "assay": assay,
            "is_pooled": True,
            "indices": idxs,
            "mw_median": _clean_val(df.loc[mask, "MW"].median(), 1),
            "tpsa_median": _clean_val(df.loc[mask, "TPSA_2D"].median(), 1),
            "clogp_median": _clean_val(df.loc[mask, "cLogP_2D"].median(), 2),
            "frac_novel": _clean_val(df.loc[mask, "is_scaffold_novel_t050"].mean(), 3),
        })

    # Per-source series cohorts from source_table.csv
    unique_sources = src_df[
        ["source_assay", "assay", "n", "mw_median", "tpsa_median", "clogp_median", "frac_novel_t050"]
    ].drop_duplicates()

    for _, row in unique_sources.iterrows():
        sa = str(row["source_assay"])
        assay = str(row["assay"])
        vals = pd.to_numeric(df[assay], errors="coerce")
        valid_assay = vals.notna() & (vals > -9.99)
        if sa == "2023_Ohta_AllMembers_Caco2":
            mask = valid_assay & df["All_Sources"].fillna("").str.contains("2023_Ohta", regex=False)
        elif sa == "2023_Ohta_Unique_Caco2":
            mask = valid_assay & (df["Source"] == "2023_Ohta")
        else:
            src_name = sa[: -(len(assay) + 1)]
            mask = valid_assay & (df["Source"] == src_name)
        idxs = np.where(mask.values)[0].tolist()
        cohorts.append({
            "id": sa,
            "label": f"{sa.replace('_', ' ')} [n={len(idxs)}, MW={row['mw_median']:.0f}, {row['frac_novel_t050']*100:.0f}% novel]",
            "short": sa.replace(f"_{assay}", "").replace("_", " "),
            "assay": assay,
            "is_pooled": False,
            "indices": idxs,
            "mw_median": _clean_val(row["mw_median"], 1),
            "tpsa_median": _clean_val(row["tpsa_median"], 1),
            "clogp_median": _clean_val(row["clogp_median"], 2),
            "frac_novel": _clean_val(row["frac_novel_t050"], 3),
        })

    # Export source_table for heatmap & searchable leaderboard
    heatmap_models = [
        "IMM1-GB + HCT(1.00/1.00)",
        "IMM1-GB PMF (0.85/0.85)",
        "HCT_asym1_kT40",
        "IMM1+HCT+HBD Triad",
        "OBC2 (300K)",
        "Pure3D_GeoGNN_v2_SWA",
        "Pure3D_SVR",
        "PhysRes_3D_GeoGNN_v2_SWA",
        "3D_Combo_Cal_RMSE",
        "3D_Combo_Rank",
        "2D TPSA",
        "min 3D-PSA",
        "cLogP",
    ]
    src_records = []
    for _, r in src_df.iterrows():
        if r["model"] in heatmap_models:
            src_records.append({
                "source_assay": r["source_assay"],
                "assay": r["assay"],
                "n": int(r["n"]),
                "mw": _clean_val(r["mw_median"], 1),
                "tpsa": _clean_val(r["tpsa_median"], 1),
                "clogp": _clean_val(r["clogp_median"], 2),
                "novel": _clean_val(r["frac_novel_t050"], 3),
                "model": r["model"],
                "rho": _clean_val(r["rho"], 3),
                "ci_lo": _clean_val(r["ci_lo"], 3),
                "ci_hi": _clean_val(r["ci_hi"], 3),
                "r": _clean_val(r["pearson_r"], 3),
                "auc60": _clean_val(r["auc_ge_neg60"], 3),
                "auc55": _clean_val(r["auc_ge_neg55"], 3),
                "rmse": _clean_val(r["rmse"], 3),
                "bias": _clean_val(r["mean_bias"], 3),
            })

    # Export assay table & within-source summary & length/MW extrapolation table
    assay_records = [
        {k: _clean_val(v, 3) for k, v in r.items()}
        for r in asy_df[asy_df["model"].isin(heatmap_models)].to_dict(orient="records")
    ]
    ws_records = [
        {k: _clean_val(v, 3) for k, v in r.items()}
        for r in ws_df[ws_df["model"].isin(heatmap_models)].to_dict(orient="records")
    ]
    len_records = [
        {k: _clean_val(v, 3) for k, v in r.items()}
        for r in len_df[len_df["model"].isin(heatmap_models)].to_dict(orient="records")
    ]

    return {
        "leakage": leak,
        "models": MODELS,
        "heatmap_models": heatmap_models,
        "cohorts": cohorts,
        "molecules": records,
        "source_metrics": src_records,
        "assay_metrics": assay_records,
        "within_source": ws_records,
        "length_mw": len_records,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>CycPeptMPDB Independent Benchmark — Interactive Plotly Explorer</title>
__PLOTLY_SCRIPT__
<style>
  :root {
    --bg: #f8fafc;
    --card: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --border: #e2e8f0;
    --teal: #0f766e;
    --purple: #7c3aed;
    --orange: #ea580c;
    --crimson: #dc2626;
    --slate: #334155;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.5;
  }
  header {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 65%, #0f766e 100%);
    color: #fff;
    padding: 26px 32px 22px;
    border-bottom: 3px solid #14b8a6;
  }
  header h1 { margin: 0 0 6px; font-size: 1.65rem; font-weight: 700; letter-spacing: -0.01em; }
  header p { margin: 0; color: #cbd5e1; font-size: 0.94rem; max-width: 1120px; }
  .badge-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
  .badge {
    display: inline-block; padding: 3px 10px; border-radius: 999px;
    font-size: 0.78rem; font-weight: 600; background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.22); color: #f8fafc;
  }
  .badge.green { background: rgba(20,184,166,0.22); border-color: #2dd4bf; }
  main { max-width: 1480px; margin: 0 auto; padding: 20px 24px 60px; }
  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 14px; margin-bottom: 22px;
  }
  .kpi {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 16px; border-top: 4px solid var(--teal);
    box-shadow: 0 1px 2px rgba(15,23,42,0.04);
  }
  .kpi.purple { border-top-color: var(--purple); }
  .kpi.crimson { border-top-color: var(--crimson); }
  .kpi.orange { border-top-color: var(--orange); }
  .kpi .k-label { font-size: 0.76rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }
  .kpi .k-val { font-size: 1.55rem; font-weight: 800; color: var(--ink); margin: 3px 0; }
  .kpi .k-sub { font-size: 0.82rem; color: var(--muted); }

  .section-card {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 20px 22px; margin-bottom: 24px;
    box-shadow: 0 1px 3px rgba(15,23,42,0.05);
  }
  .section-card h2 {
    margin: 0 0 4px; font-size: 1.22rem; color: var(--ink);
    display: flex; align-items: center; gap: 10px;
  }
  .section-card .sec-desc { margin: 0 0 14px; color: var(--muted); font-size: 0.88rem; }

  .controls {
    display: flex; flex-wrap: wrap; gap: 12px; align-items: flex-end;
    background: #f1f5f9; border: 1px solid var(--border); border-radius: 9px;
    padding: 12px 14px; margin-bottom: 14px;
  }
  .ctrl-group { display: flex; flex-direction: column; gap: 4px; }
  .ctrl-group label { font-size: 0.74rem; font-weight: 700; text-transform: uppercase; color: var(--slate); letter-spacing: 0.03em; }
  select, input[type="text"] {
    padding: 6px 10px; border: 1px solid #cbd5e1; border-radius: 6px;
    background: #fff; color: var(--ink); font-size: 0.86rem; min-width: 170px;
  }
  .toggle-label {
    display: inline-flex; align-items: center; gap: 6px; padding: 6px 10px;
    background: #fff; border: 1px solid #cbd5e1; border-radius: 6px;
    font-size: 0.84rem; font-weight: 600; cursor: pointer;
  }

  .tab-bar { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }
  .tab-btn {
    padding: 6px 12px; border: 1px solid #cbd5e1; border-radius: 6px;
    background: #fff; color: var(--slate); font-size: 0.82rem; font-weight: 600;
    cursor: pointer; transition: all 0.12s;
  }
  .tab-btn:hover { background: #f1f5f9; }
  .tab-btn.active { background: var(--ink); color: #fff; border-color: var(--ink); }
  .tab-btn.phys.active { background: var(--teal); border-color: var(--teal); }
  .tab-btn.ml.active { background: var(--purple); border-color: var(--purple); }
  .tab-btn.combo.active { background: var(--crimson); border-color: var(--crimson); }

  .scatter-4grid {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
  }
  @media (max-width: 980px) { .scatter-4grid { grid-template-columns: 1fr; } }
  .plot-box {
    border: 1px solid var(--border); border-radius: 8px; padding: 6px 6px 2px;
    background: #fff;
  }
  .plot-box-hdr {
    display: flex; justify-content: space-between; align-items: center;
    padding: 4px 8px; font-size: 0.82rem; font-weight: 700; border-bottom: 1px solid #f1f5f9;
  }
  .pill {
    padding: 2px 8px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; color: #fff;
  }
  .pill.phys { background: var(--teal); }
  .pill.ml { background: var(--purple); }
  .pill.combo { background: var(--crimson); }
  .pill.base { background: #64748b; }

  .small-mult-grid {
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
  }
  @media (max-width: 1200px) { .small-mult-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
  @media (max-width: 850px) { .small-mult-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .sm-cell {
    border: 1px solid var(--border); border-radius: 8px; padding: 4px; background: #fff;
    cursor: pointer; transition: border-color 0.15s;
  }
  .sm-cell:hover { border-color: var(--teal); box-shadow: 0 2px 6px rgba(15,118,110,0.12); }

  .mol-inspector {
    margin-top: 14px; padding: 14px 16px; border-radius: 9px;
    background: #f8fafc; border: 1px solid #cbd5e1;
    display: none;
  }
  .mol-inspector.show { display: block; }
  .mol-grid { display: grid; grid-template-columns: 1.4fr 1fr; gap: 16px; }
  @media (max-width: 900px) { .mol-grid { grid-template-columns: 1fr; } }
  .smiles-box {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.76rem;
    background: #fff; border: 1px solid var(--border); border-radius: 6px;
    padding: 8px; word-break: break-all; margin-top: 6px;
  }

  table {
    width: 100%; border-collapse: collapse; font-size: 0.82rem;
  }
  th, td {
    padding: 7px 9px; border-bottom: 1px solid var(--border); text-align: right;
  }
  th {
    background: #f1f5f9; font-weight: 700; color: var(--slate);
    position: sticky; top: 0; cursor: pointer; user-select: none;
  }
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
  tr:hover td { background: #f8fafc; }
  .table-wrap { max-height: 460px; overflow: auto; border: 1px solid var(--border); border-radius: 8px; }
  .best-cell { font-weight: 800; color: #0f766e; background: #f0fdfa; }
  .neg-cell { color: #b91c1c; background: #fef2f2; font-weight: 600; }
  .extrap-2grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
  @media (max-width: 980px) { .extrap-2grid { grid-template-columns: 1fr; } }
  details.glossary {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 14px 20px; margin-bottom: 22px; box-shadow: 0 1px 3px rgba(15,23,42,0.05);
  }
  details.glossary summary {
    cursor: pointer; font-size: 1.08rem; font-weight: 700; color: var(--ink);
    list-style: none; display: flex; justify-content: space-between; align-items: center;
  }
  details.glossary summary::-webkit-details-marker { display: none; }
  details.glossary summary .sum-hint {
    font-size: 0.78rem; font-weight: 600; color: var(--muted);
    background: #f1f5f9; padding: 3px 10px; border-radius: 999px;
  }
  .gloss-grid {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px; margin-top: 14px;
  }
  @media (max-width: 980px) { .gloss-grid { grid-template-columns: 1fr; } }
  .gloss-card {
    border: 1px solid var(--border); border-radius: 9px; padding: 12px 14px;
    background: #f8fafc; border-left: 4px solid var(--teal);
  }
  .gloss-card.ml { border-left-color: var(--purple); }
  .gloss-card.combo { border-left-color: var(--crimson); }
  .gloss-card.base { border-left-color: #64748b; }
  .gloss-card h3 {
    margin: 0 0 8px; font-size: 0.92rem; color: var(--ink);
    display: flex; align-items: center; gap: 8px;
  }
  .gloss-card ul { margin: 0; padding-left: 16px; font-size: 0.82rem; color: #334155; }
  .gloss-card li { margin-bottom: 6px; }
  .gloss-card li:last-child { margin-bottom: 0; }
  .gloss-card code {
    background: #fff; border: 1px solid #cbd5e1; border-radius: 4px;
    padding: 1px 5px; font-size: 0.78rem; font-weight: 700; color: #0f172a;
  }
  footer { text-align: center; color: var(--muted); font-size: 0.8rem; margin-top: 24px; }
</style>
</head>
<body>
<header>
  <h1>CycPeptMPDB Independent Benchmark — Interactive Plotly Explorer</h1>
  <p>Zero-leakage, zero-retraining external validation of <strong>Physics-Only (Zero-Fit)</strong>, <strong>3D-ML Only</strong>, and <strong>Physics + 3D-ML Combo</strong> permeability models across <strong>2,176</strong> train-disjoint unique cyclic peptides (28 literature &amp; pharma series cohorts; PAMPA, Caco-2, MDCK, RRCK &amp; experimental EPSA).</p>
  <div class="badge-row">
    <span class="badge green">0% Train Overlap (75 InChIKey-14 Excluded)</span>
    <span class="badge green">83.7% Strictly Scaffold-Novel (ECFP4 T &lt; 0.50, med 0.394)</span>
    <span class="badge">100% AIMNet2 Exact QM + MMFF94s (0 Fallbacks)</span>
    <span class="badge">0% Overlap with 757 Cellular Cohort</span>
    <span class="badge">Zero Retraining (Models Fit Strictly on N = 3,444 PAMPA)</span>
  </div>
</header>

<main>
  <!-- KPI SUMMARY -->
  <div class="kpi-grid">
    <div class="kpi crimson">
      <div class="k-label">Within-Series PAMPA Winner (16 Labs)</div>
      <div class="k-val">ρ = +0.401 <span style="font-size:0.9rem;font-weight:600;color:#64748b">(med)</span></div>
      <div class="k-sub"><strong>3D_Combo_Cal_RMSE</strong> (mean +0.395, 15/16 &gt; 0.1) vs. IMM1+HCT(1.00) +0.325 mean, 2D TPSA +0.274, OBC2 +0.133</div>
    </div>
    <div class="kpi">
      <div class="k-label">Landmark Experimental EPSA (n = 56)</div>
      <div class="k-val">ρ = +0.799 <span style="font-size:0.9rem;font-weight:600;color:#64748b">(r = 0.812)</span></div>
      <div class="k-sub"><strong>IMM1-GB + HCT(1.00/1.00)</strong> Zero-Fit #1 overall (98.2% novel) vs. IMM1(0.85) +0.647, OBC2 +0.508, 2D TPSA +0.244</div>
    </div>
    <div class="kpi purple">
      <div class="k-label">Within-Series Caco-2 Winner (8 Labs)</div>
      <div class="k-val">ρ = +0.414 <span style="font-size:0.9rem;font-weight:600;color:#64748b">(mean +0.466)</span></div>
      <div class="k-sub"><strong>Pure3D_GeoGNN</strong> (8/8 &gt; 0.1); <strong>PhysRes</strong> +0.380/+0.402; <strong>IMM1+HCT(1.00)</strong> +0.364 vs. 2D TPSA +0.237</div>
    </div>
    <div class="kpi orange">
      <div class="k-label">Zero-Shot RRCK Transfer (n = 175)</div>
      <div class="k-val">ρ = +0.631 <span style="font-size:0.9rem;font-weight:600;color:#64748b">(AUC55 0.836)</span></div>
      <div class="k-sub"><strong>3D_Combo_Rank</strong> #1 (novel +0.554) &gt; 3D_Combo_Cal +0.613 &gt; PhysRes +0.596 &gt; HCT_asym1 +0.587 &gt;&gt; OBC2 +0.418</div>
    </div>
  </div>

  <!-- METHOD GUIDE & LABEL GLOSSARY -->
  <details class="glossary" open>
    <summary>
      <span>Method Guide — What Does Each Model Label Mean?</span>
      <span class="sum-hint">Click to collapse / expand</span>
    </summary>
    <div class="gloss-grid">
      <div class="gloss-card">
        <h3><span class="pill phys">Physics-Only</span> Zero Fitted Permeability Parameters</h3>
        <ul>
          <li><code>IMM1-GB + HCT(1.00/1.00)</code> — <strong>Hydration-Unified 3-Zone Spatial Bilayer (Best Zero-Fit All-Rounder):</strong> Redesigned Lazaridis IMM1 implicit membrane (water ε=78.5 → headgroups ε≈15 → core ε=2.0) computing depth/orientation PMF + lipophilic trapping with unscaled standard Amber <code>mbondi</code> radii (<code>1.00×</code> polar-H, <code>1.00×</code> N/O). Eliminates polar double-counting so one equation nails hydration RMSE (1.39 kcal/mol), PAMPA, and experimental <strong>EPSA (ρ=+0.799)</strong>.</li>
          <li><code>IMM1-GB PMF (0.85/0.85)</code> — Same 3-zone IMM1-GB PMF bilayer model using tightened polar radii (<code>0.85×</code> polar-H / N / O).</li>
          <li><code>HCT_asym1_kT40</code> — <strong>Isotropic Asymmetric Polar-H GB (Best on Stereo Cliffs &amp; ≥12-mers):</strong> Two-state transfer (ε=78.5→2.0, no linear nonpolar SASA credit) with asymmetric radii (<code>0.72×</code> polar-H, <code>0.88×</code> N/O) Boltzmann-averaged at <code>kT=4.0 kcal/mol</code>. Penalizes naked amide N–H severely (~8–9 kcal/mol) and never lets giant greasy tails cancel exposed HBDs.</li>
          <li><code>IMM1+HCT+HBD Triad</code> (<code>Physics Triad</code>) — Equal-weight z-score average of <code>IMM1-GB PMF</code> barrier, <code>HCT_asym1_kT40</code>, and worst single exposed donor penalty (<code>max q²/B</code>).</li>
          <li><code>OBC2 (300K)</code> — Classical off-the-shelf OpenMM Onufriev–Bashford–Case isotropic GB baseline at 300 K; under-penalizes naked amide protons and misses lipophilic core trapping.</li>
        </ul>
      </div>

      <div class="gloss-card ml">
        <h3><span class="pill ml">3D-ML Only</span> Trained Strictly on 3,444 PAMPA (Zero 2D FPs, Zero Physics Anchor)</h3>
        <ul>
          <li><code>Pure3D_GeoGNN_v2_SWA</code> — <strong>Multi-Conformer 3D Geometric GNN:</strong> Passes messages across 9 spatial distance-shell channels (0.9–5.4 Å, capturing through-space IMHBs) using 3D atomic/quantum features (AIMNet2 charges, Born radii, local ESP, burial) with <strong>Stochastic Weight Averaging (SWA)</strong>. Excels on Caco-2 and MW ≤1,250 Da, but without a physics anchor can invert on &gt;1,300 Da PAMPA lariats (acting like a cLogP proxy).</li>
          <li><code>Pure3D_SVR</code> — Classical RBF-kernel Support Vector Regressor trained on summary 3D conformer descriptors (3D-PSA, Born-radius donor penalties, dipole, amphiphilic moment, cross-sectional area).</li>
        </ul>
      </div>

      <div class="gloss-card combo">
        <h3><span class="pill combo">Physics + 3D-ML Combo</span> Production Hybrid Tier (Zero CycPeptMPDB Retraining)</h3>
        <ul>
          <li><code>PhysRes_3D_GeoGNN_v2_SWA</code> — <strong>Physics-Residual 3D-GeoGNN (Single-Model Flagship):</strong> Starts from the zero-fit <code>IMM1-GB PMF</code> anchor and trains the 3D-GeoGNN strictly on the residual error (<code>y − y_phys</code>), shrunk by <code>0.40×</code> so neural refinement cannot easily overrule bilayer physics.</li>
          <li><code>3D_Combo_Cal_RMSE</code> — <strong>Calibrated 3D Ensemble (Within-Lab PAMPA Winner):</strong> Weighted combination of <code>IMM1-GB PMF</code> + <code>PhysRes_3D_GeoGNN</code> + <code>Pure3D_SVR</code> calibrated directly to absolute <code>Log Peff</code> (cm/s) for lowest RMSE.</li>
          <li><code>3D_Combo_Rank</code> — <strong>Rank-Averaged 3D Ensemble (RRCK &amp; Extrapolation Winner):</strong> Rank/z-score ensemble of physics + 3D-ML models; immune to inter-assay offset shifts and rescues giant ≥12-mer extrapolation.</li>
        </ul>
      </div>

      <div class="gloss-card base">
        <h3><span class="pill base">Baselines</span> 2D &amp; Static 3D Reference Benchmarks</h3>
        <ul>
          <li><code>2D TPSA</code> — Standard 2D Topological Polar Surface Area (negated so lower TPSA = higher predicted flux). Blind to 3D folding, IMHBs, and stereoisomers (gives <code>NaN</code> on constant-TPSA isomer sets).</li>
          <li><code>min 3D-PSA</code> — Minimum 3D polar solvent-accessible surface area across the conformer ensemble; captures coarse folding without electrostatics or bilayer energetics.</li>
          <li><code>cLogP</code> — Calculated 2D octanol–water partition coefficient (Wildman–Crippen). Helps below cLogP ~4, but fails or inverts above cLogP ~5 due to lipophilic membrane trapping.</li>
        </ul>
      </div>
    </div>
  </details>

  <!-- SECTION 1: 4-WAY PER-SERIES INTERACTIVE SCATTER -->
  <div class="section-card">
    <h2>1. Per-Series Interactive 4-Way Parity Scatter Explorer (Physics-Only vs. 3D-ML vs. Combo vs. Baseline)</h2>
    <p class="sec-desc">Pick any CycPeptMPDB series or pooled assay below to compare <strong>Physics-Only (Zero-Fit)</strong>, <strong>3D-ML Only</strong>, <strong>Physics + 3D-ML Combo</strong>, and <strong>2D/3D Baselines</strong> side-by-side. Hover any point for sequence, 3D physics barrier/trap, IMHBs, and train Tanimoto; <strong>click any point</strong> to inspect its full cross-model profile and SMILES.</p>

    <div class="controls">
      <div class="ctrl-group" style="flex: 2; min-width: 280px;">
        <label for="selCohort">Series / Assay Cohort</label>
        <select id="selCohort"></select>
      </div>
      <div class="ctrl-group">
        <label for="selPhys">Panel 1: Physics-Only</label>
        <select id="selPhys"></select>
      </div>
      <div class="ctrl-group">
        <label for="selML">Panel 2: 3D-ML Only</label>
        <select id="selML"></select>
      </div>
      <div class="ctrl-group">
        <label for="selCombo">Panel 3: Physics+ML Combo</label>
        <select id="selCombo"></select>
      </div>
      <div class="ctrl-group">
        <label for="selBase">Panel 4: Baseline</label>
        <select id="selBase"></select>
      </div>
      <div class="ctrl-group">
        <label for="selColor">Color Points By</label>
        <select id="selColor">
          <option value="cLogP_2D" selected>cLogP (2D)</option>
          <option value="Monomer_Length">Monomer Length (Residues)</option>
          <option value="MW">Molecular Weight (Da)</option>
          <option value="HBD_2D">HBD Count</option>
          <option value="n_nme_amide">N-Methyl Amide Count</option>
          <option value="max_ecfp4_tanimoto_to_train">Max ECFP4 Tanimoto to Train</option>
          <option value="imm1_pmf_bar_hct100">IMM1-GB+HCT(1.00) Barrier (kcal/mol)</option>
        </select>
      </div>
      <div class="ctrl-group">
        <label>&nbsp;</label>
        <label class="toggle-label">
          <input type="checkbox" id="chkNovel" />
          Strict Scaffold-Novel Only (T &lt; 0.50)
        </label>
      </div>
    </div>

    <div class="scatter-4grid">
      <div class="plot-box">
        <div class="plot-box-hdr"><span id="hdr1">Physics-Only</span><span class="pill phys" id="stat1">—</span></div>
        <div id="plot1" style="height:370px;"></div>
      </div>
      <div class="plot-box">
        <div class="plot-box-hdr"><span id="hdr2">3D-ML Only</span><span class="pill ml" id="stat2">—</span></div>
        <div id="plot2" style="height:370px;"></div>
      </div>
      <div class="plot-box">
        <div class="plot-box-hdr"><span id="hdr3">Physics + 3D-ML Combo</span><span class="pill combo" id="stat3">—</span></div>
        <div id="plot3" style="height:370px;"></div>
      </div>
      <div class="plot-box">
        <div class="plot-box-hdr"><span id="hdr4">2D / Static Baseline</span><span class="pill base" id="stat4">—</span></div>
        <div id="plot4" style="height:370px;"></div>
      </div>
    </div>

    <!-- Click-to-inspect molecule card -->
    <div id="molInspector" class="mol-inspector">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong id="molTitle" style="font-size:0.98rem;">Selected Cyclic Peptide</strong>
        <button class="tab-btn" onclick="document.getElementById('molInspector').classList.remove('show')">Close</button>
      </div>
      <div class="mol-grid" style="margin-top:8px;">
        <div>
          <div id="molProps" style="font-size:0.84rem;color:#334155;"></div>
          <div class="smiles-box" id="molSmiles"></div>
        </div>
        <div id="molScores" style="font-size:0.82rem;"></div>
      </div>
    </div>
  </div>

  <!-- SECTION 2: ALL-SERIES SMALL-MULTIPLES SCATTER GRID -->
  <div class="section-card">
    <h2>2. All-Series Small-Multiples Scatter Grid (Click Any Series Card to Zoom Above)</h2>
    <p class="sec-desc">Inspect scatter plots across <strong>every individual CycPeptMPDB series simultaneously</strong>. Switch between Physics-Only, 3D-ML Only, Combo, and 2D TPSA with one click. Click any card to load that series into the 4-way comparator above.</p>

    <div class="controls" style="justify-content:space-between;">
      <div>
        <div style="font-size:0.74rem;font-weight:700;text-transform:uppercase;color:#334155;margin-bottom:4px;">Select Model</div>
        <div class="tab-bar" id="smModelTabs" style="margin-bottom:0;"></div>
      </div>
      <div>
        <div style="font-size:0.74rem;font-weight:700;text-transform:uppercase;color:#334155;margin-bottom:4px;">Filter Assay</div>
        <div class="tab-bar" id="smAssayTabs" style="margin-bottom:0;">
          <button class="tab-btn active" data-assay="PAMPA">PAMPA (16 Series)</button>
          <button class="tab-btn" data-assay="Caco2">Caco-2 (8 Series)</button>
          <button class="tab-btn" data-assay="OTHER">MDCK &amp; RRCK (3 Series)</button>
          <button class="tab-btn" data-assay="ALL">All 28 Series</button>
        </div>
      </div>
    </div>

    <div id="smallMultGrid" class="small-mult-grid"></div>
  </div>

  <!-- SECTION 3: INTERACTIVE HEATMAP & SEARCHABLE METRICS TABLE -->
  <div class="section-card">
    <h2>3. Per-Series × Multi-Model Performance Heatmap &amp; Full Leaderboard Table</h2>
    <p class="sec-desc">Compare every Physics-Only, 3D-ML, Combo, and 2D baseline across all 28 CycPeptMPDB series cohorts. Toggle between Spearman ρ, Pearson r, and ROC-AUC; click column headers in the table below to sort.</p>

    <div class="tab-bar" id="hmMetricTabs">
      <button class="tab-btn active" data-metric="rho">Spearman ρ</button>
      <button class="tab-btn" data-metric="r">Pearson r</button>
      <button class="tab-btn" data-metric="auc60">ROC-AUC (≥ −6.0)</button>
      <button class="tab-btn" data-metric="auc55">ROC-AUC (≥ −5.5)</button>
    </div>
    <div id="heatmapPlot" style="height:680px;"></div>

    <div style="display:flex;justify-content:space-between;align-items:center;margin:18px 0 8px;flex-wrap:wrap;gap:10px;">
      <strong style="font-size:0.96rem;">Per-Series Quantitative Matrix (Spearman ρ across Key Models)</strong>
      <input type="text" id="tblFilter" placeholder="Filter series or assay (e.g. Ohta, CHUGAI, Caco2)..." style="min-width:280px;" />
    </div>
    <div class="table-wrap">
      <table id="seriesTable">
        <thead>
          <tr>
            <th data-col="source_assay">Series Cohort</th>
            <th data-col="assay">Assay</th>
            <th data-col="n">n</th>
            <th data-col="mw">Med MW</th>
            <th data-col="novel">Novel %</th>
            <th data-col="IMM1-GB + HCT(1.00/1.00)">IMM1+HCT(1.00)<br><span style="font-weight:400;font-size:0.7rem;">Physics-Only</span></th>
            <th data-col="IMM1-GB PMF (0.85/0.85)">IMM1-GB (0.85)<br><span style="font-weight:400;font-size:0.7rem;">Physics-Only</span></th>
            <th data-col="HCT_asym1_kT40">HCT_asym1<br><span style="font-weight:400;font-size:0.7rem;">Physics-Only</span></th>
            <th data-col="OBC2 (300K)">OBC2 (Iso)<br><span style="font-weight:400;font-size:0.7rem;">Phys Base</span></th>
            <th data-col="Pure3D_GeoGNN_v2_SWA">Pure3D_GeoGNN<br><span style="font-weight:400;font-size:0.7rem;">3D-ML Only</span></th>
            <th data-col="Pure3D_SVR">Pure3D_SVR<br><span style="font-weight:400;font-size:0.7rem;">3D-ML Only</span></th>
            <th data-col="PhysRes_3D_GeoGNN_v2_SWA">PhysRes_GeoGNN<br><span style="font-weight:400;font-size:0.7rem;">Combo</span></th>
            <th data-col="3D_Combo_Cal_RMSE">3D_Combo_Cal<br><span style="font-weight:400;font-size:0.7rem;">Combo</span></th>
            <th data-col="3D_Combo_Rank">3D_Combo_Rank<br><span style="font-weight:400;font-size:0.7rem;">Combo</span></th>
            <th data-col="2D TPSA">2D TPSA<br><span style="font-weight:400;font-size:0.7rem;">2D Base</span></th>
            <th data-col="cLogP">cLogP<br><span style="font-weight:400;font-size:0.7rem;">2D Base</span></th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <!-- SECTION 4: EXTRAPOLATION & POOLED ASSAY SUMMARY -->
  <div class="section-card">
    <h2>4. Multi-Assay Summary (PAMPA / Caco-2 / MDCK / RRCK / EPSA) &amp; Ring-Size / MW Extrapolation</h2>
    <p class="sec-desc">Left: Pooled zero-shot &amp; within-source summary across all 5 assays (including landmark EPSA ρ = +0.799 for hydration-unified <code>IMM1-GB + HCT(1.00/1.00)</code>). Right: Monomer-Length extrapolation from 6-mers to ≥12-mers showing how zero-fit physics rescues <code>Pure3D_GeoGNN</code> sign inversion on giant PAMPA libraries.</p>
    <div class="extrap-2grid">
      <div class="plot-box"><div id="assayBarPlot" style="height:430px;"></div></div>
      <div class="plot-box">
        <div class="tab-bar" id="extrapTabs" style="padding:6px 8px 0;margin-bottom:4px;">
          <button class="tab-btn active" data-mode="pampa_len">PAMPA by Ring Length</button>
          <button class="tab-btn" data-mode="caco2_len">Caco-2 by Ring Length</button>
          <button class="tab-btn" data-mode="pampa_mw">PAMPA by MW</button>
          <button class="tab-btn" data-mode="caco2_mw">Caco-2 by MW</button>
        </div>
        <div id="extrapPlot" style="height:390px;"></div>
      </div>
    </div>
  </div>

  <footer>
    Generated directly from verified zero-leakage predictions in <code>scratch/cycpeptmpdb_bench/</code> · Companion to <em>Beyond Two-Dimensional Rules: Macrocycle Permeability Perspective &amp; Playbook</em>.
  </footer>
</main>

<script>
const DATA = __PAYLOAD_JSON__;

// ---------- Math helpers (Spearman, Pearson, ROC-AUC, OLS) ----------
function rankArray(arr) {
  const indexed = arr.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
  const ranks = new Array(arr.length);
  let i = 0;
  while (i < indexed.length) {
    let j = i;
    while (j + 1 < indexed.length && indexed[j + 1].v === indexed[i].v) j++;
    const avg = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) ranks[indexed[k].i] = avg;
    i = j + 1;
  }
  return ranks;
}

function pearson(x, y) {
  const n = x.length;
  if (n < 3) return NaN;
  let sx = 0, sy = 0;
  for (let i = 0; i < n; i++) { sx += x[i]; sy += y[i]; }
  const mx = sx / n, my = sy / n;
  let num = 0, dx2 = 0, dy2 = 0;
  for (let i = 0; i < n; i++) {
    const dx = x[i] - mx, dy = y[i] - my;
    num += dx * dy; dx2 += dx * dx; dy2 += dy * dy;
  }
  if (dx2 === 0 || dy2 === 0) return NaN;
  return num / Math.sqrt(dx2 * dy2);
}

function spearman(x, y) {
  if (x.length < 3) return NaN;
  return pearson(rankArray(x), rankArray(y));
}

function rocAuc(scores, y, thresh) {
  const pos = [], neg = [];
  for (let i = 0; i < y.length; i++) {
    if (y[i] >= thresh) pos.push(scores[i]);
    else neg.push(scores[i]);
  }
  if (pos.length < 2 || neg.length < 2) return NaN;
  let wins = 0;
  for (let i = 0; i < pos.length; i++) {
    for (let j = 0; j < neg.length; j++) {
      if (pos[i] > neg[j]) wins += 1;
      else if (pos[i] === neg[j]) wins += 0.5;
    }
  }
  return wins / (pos.length * neg.length);
}

function olsLine(x, y) {
  const n = x.length;
  if (n < 3) return null;
  let sx = 0, sy = 0;
  for (let i = 0; i < n; i++) { sx += x[i]; sy += y[i]; }
  const mx = sx / n, my = sy / n;
  let num = 0, den = 0;
  for (let i = 0; i < n; i++) { num += (x[i] - mx) * (y[i] - my); den += (x[i] - mx) ** 2; }
  if (den === 0) return null;
  const slope = num / den;
  const intercept = my - slope * mx;
  const xMin = Math.min(...x), xMax = Math.max(...x);
  return { x: [xMin, xMax], y: [slope * xMin + intercept, slope * xMax + intercept] };
}

function fmt(v, d = 3) {
  return (v === null || v === undefined || Number.isNaN(v)) ? "—" : Number(v).toFixed(d);
}

// ---------- Populate dropdowns ----------
const M = DATA.molecules;
const modelByKey = Object.fromEntries(DATA.models.map(m => [m.key, m]));
const cohortById = Object.fromEntries(DATA.cohorts.map(c => [c.id, c]));

function populateSelect(el, items, defaultVal) {
  el.innerHTML = "";
  for (const it of items) {
    const opt = document.createElement("option");
    opt.value = it.val;
    opt.textContent = it.text;
    if (it.val === defaultVal) opt.selected = true;
    el.appendChild(opt);
  }
}

populateSelect(
  document.getElementById("selCohort"),
  DATA.cohorts.map(c => ({ val: c.id, text: (c.is_pooled ? "★ " : "") + c.label })),
  "2020_Townsend_PAMPA"
);
populateSelect(
  document.getElementById("selPhys"),
  DATA.models.filter(m => m.family.startsWith("Physics")).map(m => ({ val: m.key, text: m.label })),
  "pred_IMM1_GB_plus_HCT100_100"
);
populateSelect(
  document.getElementById("selML"),
  DATA.models.filter(m => m.family === "3D-ML Only").map(m => ({ val: m.key, text: m.label })),
  "pred_Pure3D_GeoGNN_v2_SWA"
);
populateSelect(
  document.getElementById("selCombo"),
  DATA.models.filter(m => m.family === "Physics + 3D-ML Combo").map(m => ({ val: m.key, text: m.label })),
  "pred_3D_Combo_Cal_RMSE"
);
populateSelect(
  document.getElementById("selBase"),
  DATA.models.filter(m => m.family.includes("Baseline")).map(m => ({ val: m.key, text: m.label })),
  "pred_2D_TPSA"
);

// ---------- Section 1: 4-way synchronized scatter ----------
function getModelX(modelKey, idx, assay) {
  // For EPSA (higher = MORE polar), negate higher-is-more-permeable scores so positive rho = better!
  // Except pred_IMM1_GB_plus_HCT100_100 on EPSA: show raw barrier (kcal/mol) for intuitive chemistry!
  const v = M[modelKey][idx];
  if (v === null || v === undefined) return null;
  if (assay === "EPSA") {
    if (modelKey === "pred_IMM1_GB_plus_HCT100_100") return M.imm1_pmf_bar_hct100[idx];
    if (modelKey === "pred_2D_TPSA") return M.TPSA_2D[idx];
    if (modelKey === "pred_min_3D_PSA") return M.sasa_pol_sr_mem[idx];
    return -v;
  }
  return v;
}

function getXLabel(modelKey, assay) {
  const m = modelByKey[modelKey];
  if (assay === "EPSA") {
    if (modelKey === "pred_IMM1_GB_plus_HCT100_100") return "IMM1-GB + HCT(1.00) Barrier (kcal/mol)";
    if (modelKey === "pred_2D_TPSA") return "2D TPSA (Å²)";
    if (modelKey === "pred_min_3D_PSA") return "3D Polar SASA (Å²)";
    return "−(" + m.short + " Score) [Higher = More Polar]";
  }
  return m.short + " Score (Higher = More Permeable)";
}

function showMoleculeInspector(molIdx, assay) {
  const box = document.getElementById("molInspector");
  box.classList.add("show");
  document.getElementById("molTitle").textContent =
    `CycPeptMPDB ID ${M.ID[molIdx]} · ${M.Source[molIdx]} (${M.Year[molIdx]}) · ${M.Original_Name_in_Source_Literature[molIdx] || "Unnamed"}`;
  document.getElementById("molProps").innerHTML = `
    <div><strong>Sequence:</strong> <code>${M.Sequence[molIdx] || "—"}</code></div>
    <div style="margin-top:4px;">
      <strong>${assay}:</strong> <b>${fmt(M[assay][molIdx], 2)}</b> &nbsp;|&nbsp;
      <strong>MW:</strong> ${fmt(M.MW[molIdx], 1)} Da &nbsp;|&nbsp;
      <strong>Len:</strong> ${M.Monomer_Length[molIdx]} (${M.Molecule_Shape[molIdx]}) &nbsp;|&nbsp;
      <strong>TPSA:</strong> ${fmt(M.TPSA_2D[molIdx], 1)} Å² &nbsp;|&nbsp;
      <strong>cLogP:</strong> ${fmt(M.cLogP_2D[molIdx], 2)} &nbsp;|&nbsp;
      <strong>HBD:</strong> ${M.HBD_2D[molIdx]} &nbsp;|&nbsp;
      <strong>N-Me:</strong> ${M.n_nme_amide[molIdx]}
    </div>
    <div style="margin-top:4px;">
      <strong>Max Train ECFP4 Tanimoto:</strong> ${fmt(M.max_ecfp4_tanimoto_to_train[molIdx], 3)} (${M.is_scaffold_novel_t050[molIdx] ? '<span style="color:#0f766e;font-weight:700;">Scaffold-Novel</span>' : 'T ≥ 0.50'}) &nbsp;|&nbsp;
      <strong>IMM1+HCT(1.00) Barrier:</strong> ${fmt(M.imm1_pmf_bar_hct100[molIdx], 2)} kcal/mol &nbsp;|&nbsp;
      <strong>Trap:</strong> ${fmt(M.imm1_pmf_trap_hct100[molIdx], 2)} &nbsp;|&nbsp;
      <strong>Tight IMHBs:</strong> ${fmt(M.imhb_tight_mem[molIdx], 2)}
    </div>`;
  document.getElementById("molSmiles").textContent = "SMILES: " + M.smiles[molIdx];

  const rows = [
    ["IMM1-GB + HCT(1.00)", M.pred_IMM1_GB_plus_HCT100_100[molIdx]],
    ["IMM1-GB PMF (0.85)", M.pred_IMM1_GB_PMF_085_085[molIdx]],
    ["HCT_asym1_kT40", M.pred_HCT_asym1_kT40[molIdx]],
    ["Pure3D_GeoGNN_v2", M.pred_Pure3D_GeoGNN_v2_SWA[molIdx]],
    ["Pure3D_SVR", M.pred_Pure3D_SVR[molIdx]],
    ["PhysRes_3D_GeoGNN", M.pred_PhysRes_3D_GeoGNN_v2_SWA[molIdx]],
    ["3D_Combo_Cal_RMSE", M.pred_3D_Combo_Cal_RMSE[molIdx]],
    ["3D_Combo_Rank", M.pred_3D_Combo_Rank[molIdx]],
  ];
  document.getElementById("molScores").innerHTML =
    `<table style="font-size:0.78rem;"><thead><tr><th>Model</th><th>Score</th></tr></thead><tbody>` +
    rows.map(([k, v]) => `<tr><td>${k}</td><td><b>${fmt(v, 3)}</b></td></tr>`).join("") +
    `</tbody></table>`;
}

function renderFourWay() {
  const cid = document.getElementById("selCohort").value;
  const cohort = cohortById[cid];
  const assay = cohort.assay;
  const novelOnly = document.getElementById("chkNovel").checked;
  const colorField = document.getElementById("selColor").value;

  const idxs = cohort.indices.filter(i => !novelOnly || M.is_scaffold_novel_t050[i]);
  const panelSpecs = [
    { div: "plot1", hdr: "hdr1", stat: "stat1", key: document.getElementById("selPhys").value },
    { div: "plot2", hdr: "hdr2", stat: "stat2", key: document.getElementById("selML").value },
    { div: "plot3", hdr: "hdr3", stat: "stat3", key: document.getElementById("selCombo").value },
    { div: "plot4", hdr: "hdr4", stat: "stat4", key: document.getElementById("selBase").value },
  ];

  const yTitle = assay === "EPSA" ? "Measured EPSA (Å²)" : `Measured ${assay} (log₁₀ cm/s)`;

  for (const p of panelSpecs) {
    const model = modelByKey[p.key];
    document.getElementById(p.hdr).textContent = `${model.label}  (n = ${idxs.length})`;

    const xs = [], ys = [], cs = [], hovers = [], ptIdx = [];
    for (const i of idxs) {
      const xv = getModelX(p.key, i, assay);
      const yv = M[assay][i];
      if (xv === null || yv === null) continue;
      xs.push(xv);
      ys.push(yv);
      cs.push(M[colorField][i]);
      ptIdx.push(i);
      const seq = M.Sequence[i] ? (M.Sequence[i].length > 48 ? M.Sequence[i].slice(0, 48) + "…" : M.Sequence[i]) : "—";
      hovers.push(
        `<b>ID ${M.ID[i]}</b> (${M.Source[i]})<br>` +
        `Seq: ${seq}<br>` +
        `Measured ${assay}: <b>${fmt(yv, 2)}</b> | Pred: <b>${fmt(xv, 3)}</b><br>` +
        `MW: ${fmt(M.MW[i], 0)} | Len: ${M.Monomer_Length[i]} | TPSA: ${fmt(M.TPSA_2D[i], 1)} | cLogP: ${fmt(M.cLogP_2D[i], 2)}<br>` +
        `HBD: ${M.HBD_2D[i]} | N-Me: ${M.n_nme_amide[i]} | Train Tanimoto: ${fmt(M.max_ecfp4_tanimoto_to_train[i], 3)}<br>` +
        `IMM1+HCT(1.00) Bar: ${fmt(M.imm1_pmf_bar_hct100[i], 1)} kcal/mol | IMHBs: ${fmt(M.imhb_tight_mem[i], 2)}`
      );
    }

    const rho = spearman(xs, ys);
    const pr = pearson(xs, ys);
    const auc = assay === "EPSA" ? NaN : rocAuc(xs, ys, -6.0);
    document.getElementById(p.stat).textContent =
      `ρ = ${fmt(rho, 3)} | r = ${fmt(pr, 3)}` + (Number.isNaN(auc) ? "" : ` | AUC = ${fmt(auc, 3)}`);

    const traces = [{
      type: "scatter",
      mode: "markers",
      x: xs, y: ys,
      text: hovers,
      customdata: ptIdx,
      hovertemplate: "%{text}<extra></extra>",
      marker: {
        size: idxs.length > 350 ? 6 : 8,
        opacity: idxs.length > 350 ? 0.65 : 0.82,
        color: cs,
        colorscale: "Viridis",
        showscale: true,
        colorbar: { thickness: 11, len: 0.85, title: { text: colorField.replace("_2D", ""), side: "right", font: { size: 10 } }, tickfont: { size: 9 } },
        line: { width: 0.5, color: "rgba(15,23,42,0.35)" },
      },
      name: "Compounds",
    }];

    const line = olsLine(xs, ys);
    if (line) {
      traces.push({
        type: "scatter",
        mode: "lines",
        x: line.x, y: line.y,
        line: { color: "#0f172a", width: 2, dash: "dash" },
        hoverinfo: "skip",
        showlegend: false,
      });
    }

    const layout = {
      margin: { l: 54, r: 16, t: 10, b: 46 },
      xaxis: { title: { text: getXLabel(p.key, assay), font: { size: 11 } }, gridcolor: "#e2e8f0", zeroline: false },
      yaxis: { title: { text: yTitle, font: { size: 11 } }, gridcolor: "#e2e8f0", zeroline: false },
      plot_bgcolor: "#ffffff",
      paper_bgcolor: "#ffffff",
      showlegend: false,
      hovermode: "closest",
    };

    const divEl = document.getElementById(p.div);
    Plotly.react(divEl, traces, layout, { responsive: true, displaylogo: false });
    divEl.removeAllListeners && divEl.removeAllListeners("plotly_click");
    divEl.on("plotly_click", ev => {
      if (ev && ev.points && ev.points[0] && ev.points[0].customdata !== undefined) {
        showMoleculeInspector(ev.points[0].customdata, assay);
      }
    });
  }
}

["selCohort", "selPhys", "selML", "selCombo", "selBase", "selColor", "chkNovel"].forEach(id => {
  document.getElementById(id).addEventListener("change", renderFourWay);
});

// ---------- Section 2: All-Series Small-Multiples Grid ----------
let smModelKey = "pred_3D_Combo_Cal_RMSE";
let smAssayFilter = "PAMPA";

const smTabsEl = document.getElementById("smModelTabs");
const smQuickModels = [
  "pred_IMM1_GB_plus_HCT100_100",
  "pred_IMM1_GB_PMF_085_085",
  "pred_HCT_asym1_kT40",
  "pred_OBC2_300K",
  "pred_Pure3D_GeoGNN_v2_SWA",
  "pred_Pure3D_SVR",
  "pred_PhysRes_3D_GeoGNN_v2_SWA",
  "pred_3D_Combo_Cal_RMSE",
  "pred_3D_Combo_Rank",
  "pred_2D_TPSA",
];
for (const mk of smQuickModels) {
  const m = modelByKey[mk];
  const btn = document.createElement("button");
  const cls = m.family.startsWith("Physics-Only") ? "phys" : (m.family === "3D-ML Only" ? "ml" : (m.family.includes("Combo") ? "combo" : ""));
  btn.className = `tab-btn ${cls}` + (mk === smModelKey ? " active" : "");
  btn.textContent = m.short;
  btn.dataset.key = mk;
  btn.onclick = () => {
    smModelKey = mk;
    smTabsEl.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.key === mk));
    renderSmallMultiples();
  };
  smTabsEl.appendChild(btn);
}

document.getElementById("smAssayTabs").querySelectorAll(".tab-btn").forEach(btn => {
  btn.onclick = () => {
    smAssayFilter = btn.dataset.assay;
    document.getElementById("smAssayTabs").querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b === btn));
    renderSmallMultiples();
  };
});

function renderSmallMultiples() {
  const grid = document.getElementById("smallMultGrid");
  grid.innerHTML = "";
  const seriesList = DATA.cohorts.filter(c => {
    if (c.is_pooled) return false;
    if (c.id === "2023_Ohta_AllMembers_Caco2") return false; // avoid duplicate Ohta card
    if (smAssayFilter === "ALL") return true;
    if (smAssayFilter === "OTHER") return c.assay === "MDCK" || c.assay === "RRCK";
    return c.assay === smAssayFilter;
  });

  const m = modelByKey[smModelKey];
  seriesList.forEach((c, idx) => {
    const cell = document.createElement("div");
    cell.className = "sm-cell";
    const xs = [], ys = [];
    for (const i of c.indices) {
      const xv = M[smModelKey][i], yv = M[c.assay][i];
      if (xv !== null && yv !== null) { xs.push(xv); ys.push(yv); }
    }
    const rho = spearman(xs, ys);
    const rhoColor = Number.isNaN(rho) ? "#64748b" : (rho >= 0.35 ? "#0f766e" : (rho >= 0.15 ? "#2563eb" : (rho < 0 ? "#dc2626" : "#d97706")));
    cell.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;padding:2px 4px;font-size:0.76rem;">
        <strong style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${c.id}">${c.short} (${c.assay})</strong>
        <span style="font-weight:800;color:${rhoColor};">ρ=${fmt(rho, 2)}</span>
      </div>
      <div style="font-size:0.69rem;color:#64748b;padding:0 4px 2px;">n=${xs.length} · MW ${fmt(c.mw_median, 0)} · ${(c.frac_novel*100).toFixed(0)}% novel</div>
      <div id="sm_plot_${idx}" style="height:175px;"></div>
    `;
    cell.onclick = () => {
      document.getElementById("selCohort").value = c.id;
      renderFourWay();
      window.scrollTo({ top: 180, behavior: "smooth" });
    };
    grid.appendChild(cell);

    const traces = [{
      type: "scatter",
      mode: "markers",
      x: xs, y: ys,
      marker: { size: 5, color: m.color, opacity: 0.72 },
      hovertemplate: "Pred: %{x:.2f}<br>Meas: %{y:.2f}<extra></extra>",
    }];
    const line = olsLine(xs, ys);
    if (line) {
      traces.push({
        type: "scatter", mode: "lines", x: line.x, y: line.y,
        line: { color: "#0f172a", width: 1.5, dash: "dot" }, hoverinfo: "skip",
      });
    }
    Plotly.newPlot(`sm_plot_${idx}`, traces, {
      margin: { l: 34, r: 8, t: 4, b: 26 },
      xaxis: { tickfont: { size: 8 }, gridcolor: "#f1f5f9", zeroline: false },
      yaxis: { tickfont: { size: 8 }, gridcolor: "#f1f5f9", zeroline: false },
      showlegend: false,
      plot_bgcolor: "#fff", paper_bgcolor: "#fff",
    }, { staticPlot: false, displayModeBar: false, responsive: true });
  });
}

// ---------- Section 3: Heatmap & Sortable Table ----------
let hmMetric = "rho";
document.getElementById("hmMetricTabs").querySelectorAll(".tab-btn").forEach(btn => {
  btn.onclick = () => {
    hmMetric = btn.dataset.metric;
    document.getElementById("hmMetricTabs").querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b === btn));
    renderHeatmap();
  };
});

function renderHeatmap() {
  const models = [
    "IMM1-GB + HCT(1.00/1.00)",
    "IMM1-GB PMF (0.85/0.85)",
    "HCT_asym1_kT40",
    "IMM1+HCT+HBD Triad",
    "OBC2 (300K)",
    "Pure3D_GeoGNN_v2_SWA",
    "Pure3D_SVR",
    "PhysRes_3D_GeoGNN_v2_SWA",
    "3D_Combo_Cal_RMSE",
    "3D_Combo_Rank",
    "2D TPSA",
    "min 3D-PSA",
    "cLogP",
  ];
  const shortM = models.map(m => (DATA.models.find(x => x.label === m) || { short: m }).short);
  const seriesOrder = [...new Set(DATA.source_metrics.map(r => r.source_assay))];
  const lookup = {};
  const meta = {};
  for (const r of DATA.source_metrics) {
    lookup[r.source_assay + "||" + r.model] = r;
    meta[r.source_assay] = r;
  }

  const yLabels = seriesOrder.map(s => `${s.replace(/_/g, " ")} (n=${meta[s].n})`);
  const z = [], text = [];
  for (const s of seriesOrder) {
    const rowZ = [], rowT = [];
    for (const m of models) {
      const rec = lookup[s + "||" + m];
      const v = rec ? rec[hmMetric] : null;
      rowZ.push(v);
      rowT.push(v === null || v === undefined ? "NaN" : v.toFixed(2));
    }
    z.push(rowZ);
    text.push(rowT);
  }

  const isAuc = hmMetric.startsWith("auc");
  Plotly.react("heatmapPlot", [{
    type: "heatmap",
    x: shortM,
    y: yLabels,
    z: z,
    text: text,
    texttemplate: "%{text}",
    textfont: { size: 10 },
    colorscale: isAuc ? "YlGnBu" : "RdBu",
    reversescale: !isAuc,
    zmin: isAuc ? 0.35 : -0.45,
    zmax: isAuc ? 0.95 : 0.85,
    zmid: isAuc ? 0.65 : 0.20,
    hovertemplate: "<b>%{y}</b><br>Model: %{x}<br>" + hmMetric + ": <b>%{z:.3f}</b><extra></extra>",
    colorbar: { title: hmMetric, thickness: 14 },
  }], {
    margin: { l: 245, r: 20, t: 18, b: 95 },
    xaxis: { tickangle: -32, tickfont: { size: 11 } },
    yaxis: { autorange: "reversed", tickfont: { size: 10.5 } },
    plot_bgcolor: "#f8fafc",
  }, { responsive: true, displaylogo: false });
}

// Pivot table rows
const tableModelCols = [
  "IMM1-GB + HCT(1.00/1.00)", "IMM1-GB PMF (0.85/0.85)", "HCT_asym1_kT40", "OBC2 (300K)",
  "Pure3D_GeoGNN_v2_SWA", "Pure3D_SVR", "PhysRes_3D_GeoGNN_v2_SWA",
  "3D_Combo_Cal_RMSE", "3D_Combo_Rank", "2D TPSA", "cLogP"
];
const pivotRows = [];
const seriesSet = [...new Set(DATA.source_metrics.map(r => r.source_assay))];
for (const s of seriesSet) {
  const sub = DATA.source_metrics.filter(r => r.source_assay === s);
  const first = sub[0];
  const obj = {
    source_assay: s, assay: first.assay, n: first.n, mw: first.mw, novel: +(first.novel * 100).toFixed(1)
  };
  for (const r of sub) obj[r.model] = r.rho;
  pivotRows.push(obj);
}

let sortCol = "n", sortAsc = false;
function renderTable() {
  const q = document.getElementById("tblFilter").value.trim().toLowerCase();
  const rows = pivotRows
    .filter(r => !q || r.source_assay.toLowerCase().includes(q) || r.assay.toLowerCase().includes(q))
    .sort((a, b) => {
      const av = a[sortCol], bv = b[sortCol];
      if (av === undefined || av === null) return 1;
      if (bv === undefined || bv === null) return -1;
      if (typeof av === "string") return sortAsc ? av.localeCompare(bv) : bv.localeCompare(av);
      return sortAsc ? av - bv : bv - av;
    });

  const tbody = document.querySelector("#seriesTable tbody");
  tbody.innerHTML = rows.map(r => {
    const vals = tableModelCols.map(c => r[c]).filter(v => v !== null && v !== undefined);
    const maxV = vals.length ? Math.max(...vals) : null;
    const cells = tableModelCols.map(c => {
      const v = r[c];
      if (v === null || v === undefined) return `<td style="color:#94a3b8;">NaN</td>`;
      const cls = (maxV !== null && Math.abs(v - maxV) < 1e-6) ? "best-cell" : (v < 0 ? "neg-cell" : "");
      return `<td class="${cls}">${v >= 0 ? "+" : ""}${v.toFixed(3)}</td>`;
    }).join("");
    return `<tr style="cursor:pointer;" onclick="document.getElementById('selCohort').value='${r.source_assay}';renderFourWay();window.scrollTo({top:180,behavior:'smooth'});">
      <td><strong>${r.source_assay.replace(/_/g, " ")}</strong></td>
      <td>${r.assay}</td><td>${r.n}</td><td>${fmt(r.mw, 0)}</td><td>${r.novel.toFixed(0)}%</td>${cells}
    </tr>`;
  }).join("");
}

document.querySelectorAll("#seriesTable th").forEach(th => {
  th.onclick = () => {
    const col = th.dataset.col;
    if (sortCol === col) sortAsc = !sortAsc;
    else { sortCol = col; sortAsc = false; }
    renderTable();
  };
});
document.getElementById("tblFilter").addEventListener("input", renderTable);

// ---------- Section 4: Multi-Assay Grouped Bar & Length Extrapolation ----------
function renderAssayAndExtrap() {
  const keyModels = [
    { label: "IMM1-GB + HCT(1.00/1.00)", name: "IMM1+HCT(1.00) [Phys]", color: "#0F766E" },
    { label: "HCT_asym1_kT40",           name: "HCT_asym1 [Phys]",      color: "#14B8A6" },
    { label: "OBC2 (300K)",              name: "OBC2 [Iso Phys]",       color: "#94A3B8" },
    { label: "Pure3D_GeoGNN_v2_SWA",     name: "Pure3D_GeoGNN [3D-ML]", color: "#7C3AED" },
    { label: "PhysRes_3D_GeoGNN_v2_SWA", name: "PhysRes_GeoGNN [Combo]",color: "#EA580C" },
    { label: "3D_Combo_Cal_RMSE",        name: "3D_Combo_Cal [Combo]",  color: "#DC2626" },
    { label: "2D TPSA",                  name: "2D TPSA [2D Base]",     color: "#475569" },
  ];

  // Build 6 headline benchmarks
  const cats = [
    "PAMPA Within-Lab\n(16 Labs Med)",
    "Caco-2 Within-Lab\n(8 Labs Med)",
    "Caco-2 Pooled\n(n=741)",
    "RRCK Zero-Shot\n(n=175)",
    "MDCK Zero-Shot\n(n=64)",
    "EPSA Chameleon\n(n=56)",
  ];
  const wsMap = Object.fromEntries(DATA.within_source.map(r => [r.assay + "||" + r.model, r.median_rho]));
  const asyMap = Object.fromEntries(DATA.assay_metrics.map(r => [r.cohort + "||" + r.model, r.rho]));

  const barTraces = keyModels.map(km => ({
    type: "bar",
    name: km.name,
    x: cats,
    y: [
      wsMap["PAMPA||" + km.label],
      wsMap["Caco2||" + km.label],
      asyMap["Caco2_Disjoint_Uncensored||" + km.label],
      asyMap["RRCK_Disjoint_Uncensored||" + km.label],
      asyMap["MDCK_Disjoint||" + km.label],
      asyMap["EPSA_Disjoint||" + km.label],
    ],
    marker: { color: km.color },
    hovertemplate: "<b>%{x}</b><br>" + km.name + ": <b>ρ = %{y:.3f}</b><extra></extra>",
  }));

  Plotly.newPlot("assayBarPlot", barTraces, {
    title: { text: "Zero-Shot Performance Across All 5 CycPeptMPDB Assays (Spearman ρ)", font: { size: 13 } },
    barmode: "group",
    margin: { l: 48, r: 12, t: 42, b: 84 },
    yaxis: { title: "Spearman ρ", range: [-0.05, 0.88], gridcolor: "#e2e8f0" },
    legend: { orientation: "h", y: -0.26, font: { size: 9.5 } },
    plot_bgcolor: "#fff",
  }, { responsive: true, displaylogo: false });

  const extrapModes = {
    pampa_len: {
      title: "PAMPA Extrapolation by Monomer Length (≤5-mer → ≥12-mer)",
      bins: ["PAMPA_Len_le5", "PAMPA_Len_6", "PAMPA_Len_7", "PAMPA_Len_8_9", "PAMPA_Len_10_11", "PAMPA_Len_ge12"],
      labels: ["≤5-mer", "6-mer", "7-mer", "8–9-mer", "10–11-mer", "≥12-mer"],
      yrange: [-0.38, 0.60],
      ann: [{
        x: "≥12-mer", y: -0.30,
        text: "Pure3D_GeoGNN inverts (−0.30)<br>Zero-Fit Physics stays +0.28 to +0.40!",
        showarrow: true, arrowhead: 2, ax: -85, ay: 30,
        font: { size: 10, color: "#b91c1c" }, bgcolor: "#fef2f2", bordercolor: "#fca5a5", borderpad: 4,
      }],
    },
    caco2_len: {
      title: "Caco-2 Extrapolation by Monomer Length (≤5-mer → ≥12-mer)",
      bins: ["Caco2_Len_le5", "Caco2_Len_6", "Caco2_Len_8_9", "Caco2_Len_10_11", "Caco2_Len_ge12"],
      labels: ["≤5-mer", "6-mer", "8–9-mer", "10–11-mer", "≥12-mer"],
      yrange: [-0.15, 0.85],
      ann: [],
    },
    pampa_mw: {
      title: "PAMPA Extrapolation by Molecular Weight (≤750 → >1,250 Da)",
      bins: ["PAMPA_MW_le750", "PAMPA_MW_750_1000", "PAMPA_MW_1000_1250", "PAMPA_MW_gt1250"],
      labels: ["≤750 Da", "750–1,000 Da", "1,000–1,250 Da", ">1,250 Da"],
      yrange: [-0.38, 0.55],
      ann: [],
    },
    caco2_mw: {
      title: "Caco-2 Extrapolation by Molecular Weight (≤750 → >1,250 Da)",
      bins: ["Caco2_MW_le750", "Caco2_MW_750_1000", "Caco2_MW_1000_1250", "Caco2_MW_gt1250"],
      labels: ["≤750 Da", "750–1,000 Da", "1,000–1,250 Da", ">1,250 Da"],
      yrange: [-0.15, 0.85],
      ann: [{
        x: ">1,250 Da", y: -0.027,
        text: "Giant N-Me lariats (n=481):<br>Continuum GB saturates; Pure3D_GeoGNN +0.41!",
        showarrow: true, arrowhead: 2, ax: -95, ay: -42,
        font: { size: 10, color: "#6d28d9" }, bgcolor: "#f5f3ff", bordercolor: "#c4b5fd", borderpad: 4,
      }],
    },
  };

  const lenMap = Object.fromEntries(DATA.length_mw.map(r => [r.bin + "||" + r.model, r.rho]));
  function renderExtrap(modeKey) {
    const cfg = extrapModes[modeKey];
    const lineTraces = keyModels.map(km => ({
      type: "scatter",
      mode: "lines+markers",
      name: km.name,
      x: cfg.labels,
      y: cfg.bins.map(b => lenMap[b + "||" + km.label]),
      line: { color: km.color, width: km.label.includes("Combo") || km.label.includes("HCT100") ? 3 : 2 },
      marker: { size: 8 },
      hovertemplate: "<b>%{x}</b><br>" + km.name + ": <b>ρ = %{y:.3f}</b><extra></extra>",
    }));
    Plotly.react("extrapPlot", lineTraces, {
      title: { text: cfg.title, font: { size: 13 } },
      margin: { l: 48, r: 12, t: 38, b: 84 },
      yaxis: { title: "Spearman ρ", range: cfg.yrange, gridcolor: "#e2e8f0", zeroline: true, zerolinecolor: "#0f172a", zerolinewidth: 1.5 },
      legend: { orientation: "h", y: -0.28, font: { size: 9.5 } },
      plot_bgcolor: "#fff",
      annotations: cfg.ann,
    }, { responsive: true, displaylogo: false });
  }
  document.getElementById("extrapTabs").querySelectorAll(".tab-btn").forEach(btn => {
    btn.onclick = () => {
      document.getElementById("extrapTabs").querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b === btn));
      renderExtrap(btn.dataset.mode);
    };
  });
  renderExtrap("pampa_len");
}

// Initial render
renderFourWay();
renderSmallMultiples();
renderHeatmap();
renderTable();
renderAssayAndExtrap();
</script>
</body>
</html>
"""


def main():
    import plotly
    payload = build_payload()
    payload_json = json.dumps(payload, separators=(",", ":"))
    plotly_js_path = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
    if plotly_js_path.exists():
        plotly_tag = f"<script>{plotly_js_path.read_text(encoding='utf-8')}</script>"
    else:
        plotly_tag = '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>'
    html = HTML_TEMPLATE.replace("__PLOTLY_SCRIPT__", plotly_tag).replace("__PAYLOAD_JSON__", payload_json)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote self-contained interactive Plotly dashboard: {OUT_HTML} ({OUT_HTML.stat().st_size / 1e6:.2f} MB)")
    print(f"  Molecules: {len(payload['molecules']['ID'])}, Cohorts: {len(payload['cohorts'])}, Models: {len(payload['models'])}")


if __name__ == "__main__":
    main()
