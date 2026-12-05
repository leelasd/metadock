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

## 2. Six-Tier Speed-vs-Accuracy Architecture

| Tier | Module(s) | 8-Core Latency | Physics & Representation |
| :--- | :--- | :---: | :--- |
| **`tier0`** | `features_2d.py` | **~1–2 ms/mol** | 79 Pure 2D + OpenBabel pH 7.4 (`logp_ph74`, `hbd_eff_2d`, `BCUT2D`, bRo5 nonlinearities) + 1,191 FPs + Source-Balanced Aux-2D + `ChemBERTa-77M-MTR` CLS |
| **`tier05`** | `features_2d.py`, `modeling.py` | **~1–2 ms/mol** | Pure 2D + `PhysicsDistiller` surrogates predicting `3d_psa`, `n_hbd_exposed`, `omm_dG_transfer`, `slab_dG_transloc_barrier` (zero 3D/FP/Aux needed at inference) |
| **`tier1`** | `conformers.py`, `descriptors_3d.py` | **~0.3 s/mol** | `ETKDGv3(useMacrocycleTorsions=True)` + MMFF94s dielectric switch ($\epsilon=2.0$ vs $78.5$) + Bondi FreeSASA 3D-PSA, directional IMHB ($\ge 4$ bonds), HBD shielding, PMI/Rg/pucker, Boltzmann chameleonic shifts |
| **`tier2_pure_physics`** | `openmm_solvent.py`, `tmol_features.py`, `qm_gnn_features.py`, `membrane_slab.py` | **~1.3 s/mol** | **Zero FPs / Zero Aux / Zero ChemBERTa**: OpenMM CPU OBC2 50-step solvent relaxation ($\epsilon=78.5$ vs $2.0$) + batched `tmol` `beta2016` (exact bond-graph H-mapping) + AIMNet2 ($\omega$B97M-D3/def2-TZVPP) 3D QM-ESP Politzer GIPF, 7-bin COSMO-RS $\sigma$-profile, 3D QM deprotonation, and 256-d `aim` latent kernels + 3-zone IMM1/PPM membrane slab $z$-profile |
| **`tier2_flagship`** | Full multi-modal stack | **~1.5 s/mol** | `Top100_LGBM_Phys` + `Monotone_XGB_Phys` + `QuadBlend` + `Aux3D_QM_LGBM` + `Uniform/Surface QM MultiKernel` + `Tier2_Full_PLS4` + `ChemBERTa_CLS_Aux_Ridge` |
| **`tier3_deep_ik`** | `deep_sampling.py` | **~1.8–2.0 s/mol** | Adaptive bRo5 (`MW > 500`) `MacrocycleInverseKinematics` + `TorsionIslandDecomposer` in-place conformer refinement (`0 s` extra on Ro5) |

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

## 4. Cascading Deployment & Python API (`openmm_dock.permeability`)

For virtual screening of macrocycle libraries, deploy the **4-stage progressive cascade**:

1. **`tier0`** (`~2 ms/mol`): Rapidly triage 10,000+ SMILES using 2D + pH 7.4 + FPs + Aux-2D + ChemBERTa-CLS.
2. **`tier1`** (`~0.3 s/mol` on 8 cores): Advance top ~200–500 hits to Fast 3D chameleonicity (`ETKDGv3` + MMFF dielectric switch + FreeSASA 3D-PSA/IMHB — strongest unseen-scaffold generalization).
3. **`tier2_flagship`** (`~1.5 s/mol` on 8 cores): Score top ~50 candidates with OpenMM OBC2 relaxation + `tmol` `beta2016` + AIMNet2 QM-ESP + 3-zone IMM1 slab (critical for `charged_ph74` macrocycles where `tier2_flagship` hits `ρ = 0.417`).
4. **`tier3_deep_ik`** (`+0.5 s/bRo5 mol`): Run adaptive `MacrocycleInverseKinematics` ring-pucker refinement on top bRo5 finalists (`MW > 500`) and inspect automated medicinal-chemistry `design_guidance`.

```python
from openmm_dock.permeability import MacrocyclePermeabilityPredictor, cascade_screen

# 1. Single-tier prediction with physics breakdown & med-chem design guidance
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

# 2. Multi-tier virtual screening funnel (Tier 0 -> Tier 1 -> Tier 2 -> Tier 3 bRo5 IK)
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

# Run permeability unit + integration test suite
OMP_NUM_THREADS=1 .venv/bin/pytest -v tests/test_permeability.py
```
