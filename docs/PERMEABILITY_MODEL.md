# Multi-Tier Macrocycle Passive Permeability Engine

A physics-grounded, multi-tier machine learning and quantum/statistical-mechanics pipeline for predicting macrocycle membrane permeability ($\log P_{\text{eff}}$ / $\log P_{\text{app}}$) across synthetic non-peptidic macrocycles, cyclic peptides, N-methylated cyclic peptides, depsipeptides, and macrolides.

![Macrocycle Chameleonicity Membrane Translocation](media/macrocycle_chameleonicity_permeability.gif)

---

## 1. Dataset Hygiene & Leakage-Free Validation (`openmm_dock/permeability/dataset.py`)

Trained and evaluated on a curated macrocycle permeability dataset derived from `/Users/leelasdodda/Downloads/Overall.csv` (**6,585** raw measurements across 153 literature/ChEMBL/patent sources):

1. **Strict Cleaning Funnel**:
   - Dropped `-9999.0` / `-999.0` zero-value sentinels (`79` rows), `16` mislabeled `Endpoint == "ER"` rows, `<` / `>` censored measurements, and the quantized Rzepiela (`10.1021/acs.jmedchem.1c02090`) `-8.000` detection floor.
   - Deduplicated by median canonical isomeric SMILES (**3,674** clean unique PAMPA molecules).
   - Required **0 unspecified tetrahedral stereocenters** (`Chem.FindMolChiralCenters(..., includeUnassigned=True)` has no `'?'`) and **`heavy_atoms <= 90`**, leaving **1,571** clean 3D-defined PAMPA macrocycles across **84** ECFP4 `Butina(Tanimoto >= 0.4)` clusters.
2. **Stratified Cluster-Grouped Modeling Split (`pampa_subset_500.csv`, `N = 500`)**:
   - **250** diverse Non-Rzepiela + **250** Rzepiela molecules (capped at `<= 14` molecules/cluster), covering **258 bRo5 (`MW > 500`)** and **273 pH 7.4-ionizable** macrocycles.
   - **Training Pool (`split == "train"`, `N = 399`, 62 Butina clusters)**: 5-fold `StratifiedGroupKFold(butina_cluster)` CV (`0` cross-fold cluster overlap).
   - **Held-Out Unseen-Cluster Test (`split == "test"`, `N = 101`, 22 unseen Butina clusters)**: median 1-NN train-vs-test ECFP4 Tanimoto = **0.434** (`0.0% >= 0.85`).
3. **External Living-Cell Zero-Shot Validation (`caco2_passive_ext.csv`, `N = 157` unseen)**:
   - Passive-enriched Caco-2 (`Log Papp AB+` $\cup$ `Log Papp AB` with `ER <= 2.0`, 0 unspecified stereocenters, `HA <= 90`), filtered to molecules absent from PAMPA training (`in_pampa_train == False`, `N = 157`, **83 bRo5**).
4. **Strict `< 0.40` Tanimoto Auxiliary Pools**:
   - `aux_pampa_2d.csv` (**3,174** clean PAMPA molecules disjoint from `pampa_subset_500.csv`; **2,623** pass `max_tanimoto_to_test < 0.40`).
   - `aux_3d_qm_slab.csv` (**602** clean 3D-defined molecules passing `max_tanimoto_to_test < 0.40`).

---

## 2. Seven-Tier Speed-vs-Accuracy Architecture

| Tier | Module(s) | 8-Core Latency | Physics & Representation |
| :--- | :--- | :---: | :--- |
| **`tier0`** | `features_2d.py` | **~1–2 ms/mol** | 79 Pure 2D + OpenBabel pH 7.4 (`logp_ph74`, `hbd_eff_2d`, `BCUT2D`, bRo5 nonlinearities) + 1,191 FPs + Source-Balanced Aux-2D + `ChemBERTa-77M-MTR` CLS |
| **`tier05`** | `features_2d.py`, `modeling.py` | **~1–2 ms/mol** | Pure 2D + `PhysicsDistiller` surrogates predicting `3d_psa`, `n_hbd_exposed`, `omm_dG_transfer`, `slab_dG_transloc_barrier` (zero 3D/FP/Aux needed at inference) |
| **`tier1`** | `conformers.py`, `descriptors_3d.py` | **~0.3 s/mol** | `ETKDGv3(useMacrocycleTorsions=True)` + MMFF94s dielectric switch ($\epsilon=2.0$ vs $78.5$) + Bondi FreeSASA 3D-PSA, directional IMHB ($\ge 4$ bonds), HBD shielding, PMI/Rg/pucker, Boltzmann chameleonic shifts |
| **`tier2_pure_physics`** | `openmm_solvent.py`, `tmol_features.py`, `qm_gnn_features.py`, `membrane_slab.py` | **~1.3 s/mol** | **Zero FPs / Zero Aux / Zero ChemBERTa**: OpenMM CPU OBC2 50-step solvent relaxation ($\epsilon=78.5$ vs $2.0$) + batched `tmol` `beta2016` (exact bond-graph H-mapping) + AIMNet2 ($\omega$B97M-D3/def2-TZVPP) 3D QM-ESP Politzer GIPF, 7-bin COSMO-RS $\sigma$-profile, 3D QM deprotonation, and 256-d `aim` latent kernels + 3-zone IMM1/PPM membrane slab $z$-profile |
| **`tier2_flagship`** | Full multi-modal stack | **~1.5 s/mol** | `Top100_LGBM_Phys` + `Monotone_XGB_Phys` + `QuadBlend` + `Aux3D_QM_LGBM` + `Uniform/Surface QM MultiKernel` + `Tier2_Full_PLS4` + `ChemBERTa_CLS_Aux_Ridge` |
| **`tier2_3d_flagship`** *(NEW — Strictly 3D)* | `imm1_gb_physics.py`, `geo_gnn_3d.py` | **~0.4–0.6 s/mol** | **Zero 2D / Zero FPs / Zero `tmol`**: Spatially Heterogeneous Multi-Conformer **IMM1-GB PMF $G_{\text{PMF}}(z)$** + Asymmetric Polar-Tightened **HCT** ($kT_{\text{eff}} = 4.0$) + Exposed HBD-H Bottleneck + Factorized-`bmm` SWA **`PhysRes_3D_GeoGNN_v2_SWA`** (automatic calibrated zero-fit IMM1-GB PMF fallback if no `.pt` weights are supplied) |
| **`tier3_deep_ik`** | `deep_sampling.py`, `enhanced_sampling.py` | **~1.8–2.0 s/mol** | Adaptive bRo5 (`MW > 500`) `MacrocycleInverseKinematics` + optional OpenMM **Torsion-Tempered Polar-Burial Metadynamics (`TT-WTMetaD`)** (`enhanced_sampling.py`) |

---

## 3. Benchmark Results (5-Fold OOF, Unseen-Cluster Test & Zero-Shot Caco-2)

![Multi-Tier Permeability Pareto Dashboard](media/permeability_pareto_dashboard.png)

| Tier | OOF `N=399` ($\rho$ / $r$ / RMSE / $R^2$) | **Unseen Test `N=101`** ($\rho$ / $r$ / RMSE / $R^2$) | Test AUC / EF20 ($\ge -5.5$) | **Zero-Shot Caco-2 `N=157`** ($\rho$ / $r$ / bRo5 $\rho$) | Caco-2 AUC / EF20 | Bundle Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `tier0_pure2d_core` | 0.317 / 0.335 / 0.824 / +0.109 | 0.064 / 0.071 / 0.953 / -0.071 | 0.530 / 0.96× | 0.279 / 0.202 / 0.191 | 0.669 / 1.17× | — |
| `tier0` (2D+FP+Aux+CB) | **0.413 / 0.444 / 0.784 / +0.194** | 0.218 / 0.190 / 0.911 / +0.021 | 0.571 / 1.23× | **0.428 / 0.411 / 0.383** | **0.748 / 1.26×** | 0.92 MB |
| `tier05` (Distilled) | 0.359 / 0.376 / 0.809 / +0.141 | 0.102 / 0.107 / 0.943 / -0.047 | 0.538 / 1.09× | 0.328 / 0.249 / 0.207 | 0.680 / 1.13× | 0.48 MB |
| **`tier1` (Fast 3D)** | 0.396 / 0.404 / 0.799 / +0.163 | **0.275 / 0.281 / 0.893 / +0.062** | **0.632 / 1.50×** | 0.342 / 0.343 / 0.243 | 0.707 / 1.17× | 1.35 MB |
| `tier2_pure_physics` | 0.353 / 0.413 / 0.796 / +0.170 | 0.156 / 0.168 / 0.929 / -0.018 | 0.574 / 1.09× | 0.294 / 0.302 / 0.109 | 0.706 / 1.17× | 9.27 MB |
| **`tier2_flagship`** | 0.383 / 0.436 / 0.787 / +0.187 | 0.220 / 0.222 / 0.907 / +0.031 | 0.587 / 1.23× | 0.400 / 0.408 / 0.280 | 0.734 / 1.17× | 8.45 MB |
| `tier3_deep_ik` | 0.383 / 0.435 / 0.787 / +0.187 | 0.219 / 0.222 / 0.907 / +0.031 | 0.587 / 1.23× | 0.399 / 0.408 / 0.278 | 0.733 / 1.17× | 8.45 MB |

> **Key Scientific Findings**:
> - **Cluster-Block Bootstrap (`n_boot=2000`, 22 unseen test clusters)**: On novel scaffolds, `tier0_pure2d_core` collapses to near-random (`ρ = 0.064, R² = -0.071`), whereas `tier2_flagship` delivers **`Δρ = +0.1555 [-0.028, +0.300] (p = 0.0450)`**, `ΔRMSE = -0.0466`, `ΔR² = +0.1022` over `tier0_pure2d_core`, and **`tier1` Fast 3D** leads overall unseen-scaffold ranking (**`ρ = 0.275, Non-Rz = 0.242, bRo5 = 0.301, Neutral = 0.496, AUC = 0.632, EF20 = 1.50×`**).
> - **14 / 15 Top Unseen-Test Drivers (`tier2_pure_physics` Permutation Importance)**: Led by `qm_esp_range_membrane (+0.0379)`, `qm_acidity_x_exposed_hbd (+0.0314)`, `qm_sigma_hb_don_area_water (+0.0151)`, `rel_sasa_aromatic_std (+0.0123)`, `rel_delta_npr1 (+0.0123)`, `rel_dipole_debye_std (+0.0118)`, `qm_esp_min_membrane (+0.0115)`, `eff_barrier_ph74 (+0.0080)`, and `rel_delta_imhb_strength_sum (+0.0071)`.
> - **Living-Cell Transfer (`Caco-2`, `N=157`)**: Despite a `-0.9` log-unit assay offset between artificial PAMPA and passive Caco-2, ranking transfers cleanly (`tier0 ρ = 0.428, AUC = 0.748`; `tier2_flagship ρ = 0.400, AUC = 0.734`) without retraining.

---

## 3B. Strictly-3D Large-Scale Benchmark (`N = 3,444`, Strict `T < 0.50` Pruned CV)

Full derivations, 300-DPI figures, interactive Plotly dashboards, and a WebGL 3D conformer/bilayer viewer are published in:
- **Complete Research Manuscript (Markdown):** [`docs/3D_MACROCYCLE_PERMEABILITY_MANUSCRIPT.md`](3D_MACROCYCLE_PERMEABILITY_MANUSCRIPT.md)
- **Interactive 8-Figure Plotly Manuscript (HTML):** [`docs/3D_MACROCYCLE_PERMEABILITY_MANUSCRIPT.html`](3D_MACROCYCLE_PERMEABILITY_MANUSCRIPT.html)
- **Printable Manuscript Report (PDF):** [`docs/3D_MACROCYCLE_PERMEABILITY_MANUSCRIPT.pdf`](3D_MACROCYCLE_PERMEABILITY_MANUSCRIPT.pdf)
- **Interactive 3D Conformer & Bilayer Slab Viewer (HTML):** [`docs/3D_CONFORMER_BILAYER_VIEWER.html`](3D_CONFORMER_BILAYER_VIEWER.html)

Evaluated across `N = 3,444` unique neutral PAMPA macrocycles (`3,220` Rzepiela + `224` External Non-Rzepiela) with `Tanimoto < 0.50` training pruning per fold, `2,000` paired ring-scaffold-block bootstraps, and `89` conformational cliff pairs (**zero 2D descriptors/FPs/ChemBERTa**):

| Paradigm | Strictly-3D Method | All $\rho$ [95% CI] | Mean Fold | Non-Rz (224) | Partial $\rho$ (vs 2D) | RMSE | 89 Cliffs | Paired $\Delta\rho$ vs `HCT_mbondi` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Reference* | Isotropic `HCT_mbondi` ($T=300\text{ K}$) | 0.568 [0.453, 0.616] | 0.461 | 0.435 | 0.258 | — | 84.3% | baseline |
| *Reference* | `strict_qmgnn` (3D+QM GNN) | 0.562 [0.440, 0.628] | 0.478 | 0.247 | 0.328 | 0.716 | 43.8% | −0.006 (p=0.52) |
| **3D Physics Only** | `HCT_asym1_kT40` (zero-fit) | 0.599 [0.464, 0.652] | 0.497 | 0.465 | 0.312 | — | **91.0%** | +0.031 (p=0.97) |
| **3D Physics Only** | `IMM1-GB PMF G(z)` (1 Eq., zero-fit) | **0.612** [0.473, 0.662] | 0.513 | 0.471 | 0.359 | — | 74.2% | **+0.044 (p=0.98)** |
| **3D Physics Only** | `IMM1-GB + HCT + HBD` (zero-fit) | **0.614** [0.484, 0.663] | 0.503 | **0.492** | 0.348 | — | 68.5% | **+0.046 (p=0.99)** |
| **Pure 3D-ML Only** | `Pure3D_ML_Rank` (zero physics anchor) | 0.592 [0.472, 0.646] | 0.511 | **0.535** | 0.355 | — | 58.4% | +0.024 (p=0.86) |
| **3D Phys + 3D-ML** | **`tier2_3d_flagship` (`PhysRes_3D_GeoGNN_v2_SWA`)** | **0.605** [0.485, 0.657] | **0.521** | **0.462** | **0.350** | **0.684** | **74.2%** | **+0.037 (p=0.97)** |
| **3D Phys + 3D-ML** | `3D_Combo_Cal_RMSE` | 0.613 [0.489, 0.664] | 0.531 | 0.457 | 0.360 | **0.666** | 53.9% | **+0.045 (p=0.98)** |
| **3D Phys + 3D-ML** | **`3D_Combo_Rank_All`** | **0.620** [0.485, 0.672] | **0.532** | 0.468 | **0.364** | — | 73.0% | **+0.052 (p=0.99)** |

---

## 4. Cascading Deployment & Python API (`openmm_dock.permeability`)

For virtual screening of macrocycle libraries, deploy the **4-stage progressive cascade**:

1. **`tier0`** (`~2 ms/mol`): Rapidly triage 10,000+ SMILES using 2D + pH 7.4 + FPs + Aux-2D + ChemBERTa-CLS.
2. **`tier1`** (`~0.3 s/mol` on 8 cores): Advance top ~200–500 hits to Fast 3D chameleonicity (`ETKDGv3` + MMFF dielectric switch + FreeSASA 3D-PSA/IMHB — strongest unseen-scaffold generalization).
3. **`tier2_flagship`** (`~1.5 s/mol` on 8 cores): Score top ~50 candidates with OpenMM OBC2 relaxation + `tmol` `beta2016` + AIMNet2 QM-ESP + 3-zone IMM1 slab (critical for `charged_ph74` macrocycles where `tier2_flagship` hits `ρ = 0.417`).
4. **`tier3_deep_ik`** (`+0.5 s/bRo5 mol`): Run adaptive `MacrocycleInverseKinematics` ring-pucker refinement on top bRo5 finalists (`MW > 500`) and inspect automated medicinal-chemistry `design_guidance`.

```python
from openmm_dock.permeability import MacrocyclePermeabilityPredictor, cascade_screen

# 1. Strictly-3D Flagship (IMM1-GB PMF + PhysRes_3D_GeoGNN_v2_SWA; zero-fit fallback if no .pt)
predictor_3d = MacrocyclePermeabilityPredictor(
    tier="tier2_3d_flagship",
    model_dir="path/to/permeability_models",  # loads tier2_3d_flagship.pt if present, else zero-fit IMM1-GB PMF
)
preds_3d = predictor_3d.predict(
    ["CC(C)C[C@@H]1NC(=O)[C@@H](C)NC(=O)[C@H](Cc2ccccc2)NCCCCCCN(C)C1=O"],
    n_workers=4,
    cache_dir="cache/perm_confs",
)
print(preds_3d[0].predicted_log_peff, preds_3d[0].permeability_class)
print(preds_3d[0].key_physics["imm1gb_pmf_barrier_kcal"], preds_3d[0].key_physics["hbd_max_q2_invB"])
print(preds_3d[0].design_guidance)

# 2. Multi-modal flagship prediction with physics breakdown & med-chem design guidance
predictor = MacrocyclePermeabilityPredictor.load(
    model_dir="path/to/permeability_models",
    tier="tier2_flagship",
)
preds = predictor.predict(
    ["CC(C)C[C@@H]1NC(=O)[C@@H](C)NC(=O)[C@H](Cc2ccccc2)NCCCCCCN(C)C1=O"],
    n_workers=4,
    cache_dir="cache/perm_confs",
)
print(preds[0].predicted_log_peff, preds[0].permeability_class)
print(preds[0].key_physics)
print(preds[0].design_guidance)

# 3. Multi-tier virtual screening funnel (Tier 0 -> Tier 1 -> Tier 2 -> Tier 3 bRo5 IK)
funnel = cascade_screen(
    smiles_list=candidate_smiles,
    model_dir="path/to/permeability_models",
    tier0_top_k=200,
    tier1_top_k=50,
    tier2_top_k=15,
    tier3_bro5_only=True,
    n_workers=8,
)
print(funnel.stage_counts, funnel.stage_timings_s)
```

### Reproducing Training & Visuals

```bash
# Train all 6 tiers, export joblib bundles, and run held-out test + Caco-2 evaluation
OMP_NUM_THREADS=1 .venv/bin/python scripts/train_and_evaluate_permeability_models.py

# Regenerate docs/media/permeability_pareto_dashboard.png and macrocycle_chameleonicity_permeability.gif
OMP_NUM_THREADS=1 .venv/bin/python scripts/generate_permeability_visuals.py

# Train and export tier2_3d_flagship.pt (PhysRes_3D_GeoGNN_v2_SWA + IMM1-GB PMF)
OMP_NUM_THREADS=1 .venv/bin/python scripts/train_tier2_3d_flagship.py --csv data/pampa_clean.csv --out models/tier2_3d_flagship.pt

# Regenerate the 3D permeability manuscript (5 static 300-DPI PNGs + interactive Plotly HTML + 3D viewer)
OMP_NUM_THREADS=1 .venv/bin/python scripts/generate_3d_permeability_manuscript.py
OMP_NUM_THREADS=1 .venv/bin/python scripts/generate_3d_conformer_viewer.py

# Run permeability unit + integration test suite
OMP_NUM_THREADS=1 .venv/bin/pytest -v tests/test_permeability.py
```
