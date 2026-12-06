"""
Unit and live physics integration tests for ``openmm_dock.permeability``.

Covers:
1. Lazy-import guard (``torch``, ``tmol``, ``transformers``, ``catboost``,
   ``xgboost``, ``lightgbm``, ``joblib`` are never eagerly loaded).
2. Pure helpers (``explain_design_guidance``, ``estimate_micro_pka_ph74``,
   ``SafeTabularPreprocessor``, ``QMGroupLatentTransformer``,
   ``paired_bootstrap_compare``, ``PhysicsDistiller``).
3. Live 3D/OpenMM/tmol/Slab/QM/IK physics integration on representative
   macrocycles (``MC-4598`` & ``MC-3732``, ``K=4``) plus end-to-end
   ``MacrocyclePermeabilityPredictor`` and ``cascade_screen``.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

REPO_ROOT = Path(__file__).resolve().parent.parent
AIMNET2_WEIGHTS = REPO_ROOT / "scratch" / "qm_models" / "aimnet2_wb97m_0.jpt"
TRAINED_MODELS_DIR = Path(
    "/Users/leelasdodda/.gemini/antigravity-cli/brain/"
    "654fdf4a-4f90-4212-8edb-29278e296b11/scratch/permeability_models"
)

SMI_MC4598 = "CC(C)C[C@@H]1NC(=O)[C@H](C)NC(=O)[C@H](Cc2ccccc2)NCc2ccc([nH]2)CNC1=O"
SMI_MC3732 = "CC(C)C[C@@H]1NC(=O)[C@@H](C)NC(=O)[C@H](Cc2ccccc2)NCCCCCCN(C)C1=O"
SMI_MC2500 = "COc1cccc(OCC(=O)N2CCCCC3(CO)CCN(CC3)C(=O)c3ccccc3OCC2)c1"


# ---------------------------------------------------------------------------
# 1. Lazy-import guard
# ---------------------------------------------------------------------------


def test_permeability_lazy_imports_subprocess():
    """Importing permeability package and wrappers must not eagerly load heavy deps."""
    code = (
        "import sys\n"
        "import openmm_dock\n"
        "import openmm_dock.permeability\n"
        "import openmm_dock.permeability.predictor\n"
        "import openmm_dock.permeability.tmol_features\n"
        "import openmm_dock.permeability.qm_gnn_features\n"
        "for mod in ('torch', 'tmol', 'transformers', 'catboost', 'xgboost', 'lightgbm', 'joblib'):\n"
        "    assert mod not in sys.modules, f'{mod} was eagerly imported'\n"
        "assert hasattr(openmm_dock.permeability, 'MacrocyclePermeabilityPredictor')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy import check failed:\n{proc.stderr}\n{proc.stdout}"


# ---------------------------------------------------------------------------
# 2. Pure unit tests & leak-free ML helpers
# ---------------------------------------------------------------------------


def test_explain_design_guidance_rules():
    from openmm_dock.permeability.predictor import explain_design_guidance

    risky = {
        "n_hbd_exposed": 3.0,
        "qm_esp_max": 26.5,
        "log_f_neutral_ph74": -2.4,
        "ph74_charge": 1.0,
        "slab_dG_interface": -9.5,
        "slab_dG_transloc_barrier": 6.2,
        "dE_reorg_min_psa": 7.1,
        "delta_3d_psa": 12.0,
    }
    msgs = explain_design_guidance(risky)
    joined = " ".join(msgs).lower()
    assert "n-methylation" in joined
    assert "pka" in joined
    assert "trapping" in joined
    assert "translocation barrier" in joined
    assert "reorganization" in joined
    assert "chameleonic" in joined

    balanced = {
        "n_hbd_exposed": 0.2,
        "qm_esp_max": 15.0,
        "log_f_neutral_ph74": 0.0,
        "ph74_charge": 0.0,
        "slab_dG_interface": -3.0,
        "slab_dG_transloc_barrier": 1.8,
        "dE_reorg_min_psa": 1.0,
        "delta_3d_psa": 2.0,
        "n_imhb": 0.0,
    }
    b_msgs = explain_design_guidance(balanced)
    assert len(b_msgs) == 1 and "balanced" in b_msgs[0].lower()


def test_estimate_micro_pka_ph74():
    from openmm_dock.permeability.qm_gnn_features import estimate_micro_pka_ph74

    neut = estimate_micro_pka_ph74(Chem.MolFromSmiles(SMI_MC2500))
    assert neut["n_ionizable_basic"] == 0
    assert neut["n_ionizable_acidic"] == 0
    assert neut["log_f_neutral_ph74"] == pytest.approx(0.0)

    basic = estimate_micro_pka_ph74(Chem.MolFromSmiles(SMI_MC3732))
    assert basic["n_ionizable_basic"] >= 1
    assert basic["pka_est_most_basic"] > 8.0
    assert basic["log_f_neutral_ph74"] < -1.0

    acid = estimate_micro_pka_ph74(Chem.MolFromSmiles("CC(=O)O"))
    assert acid["n_ionizable_acidic"] >= 1
    assert acid["pka_est_most_acidic"] < 6.0
    assert acid["log_f_neutral_ph74"] < -1.0


def test_modeling_helpers_zero_leakage_and_bootstrap():
    from sklearn.linear_model import Ridge
    from openmm_dock.permeability.modeling import (
        PhysicsDistiller,
        QMGroupLatentTransformer,
        SafeTabularPreprocessor,
        paired_bootstrap_compare,
    )

    rng = np.random.default_rng(7)
    n, d = 80, 12
    X = rng.normal(size=(n, d))
    X[0, 0] = np.nan
    X[3, 1] = np.inf
    X[:, 2] = 5.0  # zero variance column
    clusters = np.repeat(np.arange(16), 5)
    y = 0.8 * X[:, 3] - 0.5 * X[:, 4] + rng.normal(scale=0.3, size=n)
    y = np.nan_to_num(y, nan=0.0)

    tr = clusters < 12
    prep = SafeTabularPreprocessor(robust_scale=True, clip_z=6.0)
    X_tr = prep.fit_transform(X[tr], y[tr])
    X_va = prep.transform(X[~tr])
    assert X_tr.shape[1] == d - 1  # zero-variance col pruned
    assert np.all(np.isfinite(X_tr)) and np.all(np.isfinite(X_va))

    lat = rng.normal(size=(n, 64))
    qgt = QMGroupLatentTransformer(
        n_components=4,
        use_ridge_oof=True,
        group_slices={"all": (0, 32), "polar": (32, 64)},
        n_inner_splits=3,
    )
    Z_tr = qgt.fit_transform(lat[tr], y[tr], groups=clusters[tr])
    Z_va = qgt.transform(lat[~tr])
    assert Z_tr.shape == (int(np.sum(tr)), 9)  # 4*2 SVD + 1 ridge_oof
    assert Z_va.shape == (int(np.sum(~tr)), 9)
    assert np.all(np.isfinite(Z_tr)) and np.all(np.isfinite(Z_va))

    # Cluster block bootstrap: pred_b closer to y than noisy pred_a
    pred_a = y + rng.normal(scale=1.2, size=n)
    pred_b = y + rng.normal(scale=0.15, size=n)
    boot = paired_bootstrap_compare(y, pred_a, pred_b, clusters, n_boot=200, seed=42)
    assert boot["delta_rho"] > 0.1
    assert boot["delta_rmse"] < -0.5
    assert boot["delta_rho_p_one_sided"] < 0.05

    # PhysicsDistiller OOF smoke check
    folds = clusters % 4
    phys_df = pd.DataFrame({"min_3d_psa": 50.0 + 10.0 * X[:, 3] + rng.normal(scale=0.2, size=n)})
    distiller = PhysicsDistiller(target_cols=["min_3d_psa"], estimator_factory=lambda: Ridge(alpha=1.0))
    dist_df, qual = distiller.distill_oof(X_tr_all := prep.fit_transform(X), phys_df, folds)
    assert "distilled_min_3d_psa" in dist_df.columns
    assert qual["min_3d_psa"]["r2"] > 0.9


# ---------------------------------------------------------------------------
# 3. Live 3D / OpenMM / tmol / Slab / QM / IK / Predictor integration tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mc_ensembles(tmp_path_factory):
    from openmm_dock.permeability.conformers import generate_macrocycle_ensemble

    cache_dir = tmp_path_factory.mktemp("perm_cache")
    ens_4598 = generate_macrocycle_ensemble(
        SMI_MC4598, n_confs=4, max_mmff_iters=500, timeout_s=30.0, seed=42, cache_dir=cache_dir
    )
    ens_3732 = generate_macrocycle_ensemble(
        SMI_MC3732, n_confs=4, max_mmff_iters=500, timeout_s=30.0, seed=42, cache_dir=cache_dir
    )
    return cache_dir, ens_4598, ens_3732


def test_tier1_conformers_cache_and_descriptors(mc_ensembles):
    from openmm_dock.permeability.conformers import generate_macrocycle_ensemble
    from openmm_dock.permeability.descriptors_3d import extract_tier1_descriptors

    cache_dir, ens_4598, ens_3732 = mc_ensembles
    # Verify disk cache hit returns identical coords rapidly
    ens_hit = generate_macrocycle_ensemble(
        SMI_MC4598, n_confs=4, max_mmff_iters=500, timeout_s=30.0, seed=42, cache_dir=cache_dir
    )
    assert np.allclose(ens_hit.coords_A, ens_4598.coords_A)

    for ens in (ens_4598, ens_3732):
        feats = extract_tier1_descriptors(ens)
        assert len(feats) == 140
        assert all(np.isfinite(v) for v in feats.values())


def test_tier2_openmm_obc2_and_small_molecule_validation(mc_ensembles):
    from openmm_dock.permeability.openmm_solvent import (
        evaluate_and_relax_solvent_ensemble,
        validate_solvent_physics,
    )

    phys = validate_solvent_physics()
    assert phys["ethylammonium_plus1"]["dG_solv_water_boltz"] < phys["ethylamine_neutral"]["dG_solv_water_boltz"] - 20.0
    for item in phys.values():
        assert item["e_membrane_gt_e_water"]
        assert item["relaxed_mem_le_sp"] and item["relaxed_wat_le_sp"]

    _, ens_4598, ens_3732 = mc_ensembles
    for ens in (ens_4598, ens_3732):
        res = evaluate_and_relax_solvent_ensemble(
            ens.mol, ens.coords_A, charges=ens.mmff_charges, relax_steps=25
        )
        assert np.all(res.e_membrane_sp > res.e_water_sp)
        assert np.all(res.e_membrane_relaxed <= res.e_membrane_sp + 1e-4)
        assert np.all(res.e_water_relaxed <= res.e_water_sp + 1e-4)
        assert all(np.isfinite(v) for v in res.features.values())


def test_tier2_tmol_exact_bond_graph_mapping(mc_ensembles):
    pytest.importorskip("tmol")
    pytest.importorskip("torch")
    from openmm_dock.permeability.tmol_features import extract_tmol_ensemble_features

    _, ens_4598, ens_3732 = mc_ensembles
    for ens in (ens_4598, ens_3732):
        feats = extract_tmol_ensemble_features(
            ens.mol,
            ens.coords_A,
            ens.coords_A,
            ens.mmff_energies_high_eps,
            ens.mmff_energies_low_eps,
        )
        assert feats["tmol_ok"] == 1.0
        assert feats["tmol_max_roundtrip_err_A"] < 1e-3
        assert feats["tmol_max_polar_h_err_A"] < 1e-3


def test_membrane_slab_and_optional_qm_gnn(mc_ensembles):
    from openmm_dock.permeability.membrane_slab import extract_membrane_slab_features

    _, ens_4598, ens_3732 = mc_ensembles
    for ens in (ens_4598, ens_3732):
        slab_res = extract_membrane_slab_features(
            ens.mol,
            ens.coords_A,
            ens.coords_A,
            ens.mmff_energies_high_eps,
            ens.mmff_energies_low_eps,
            charges_water=ens.mmff_charges,
            charges_membrane=ens.mmff_charges,
        )
        assert slab_res.slab_ok
        assert len(slab_res.features) == 15
        assert all(np.isfinite(v) for v in slab_res.features.values())
        assert slab_res.features["slab_dG_transloc_barrier"] > 0.0

    if AIMNET2_WEIGHTS.exists():
        from openmm_dock.permeability.qm_gnn_features import extract_qm_gnn_features

        qm_res = extract_qm_gnn_features(
            ens_3732.mol,
            ens_3732.coords_A,
            ens_3732.coords_A,
            ens_3732.mmff_energies_high_eps,
            ens_3732.mmff_energies_low_eps,
            ph74_charge=ens_3732.ph74_charge,
            model_path=AIMNET2_WEIGHTS,
        )
        assert qm_res.qm_ok
        assert len(qm_res.features) == 102
        assert all(np.isfinite(v) for v in qm_res.features.values())
        assert set(qm_res.latent_water.keys()) == {"all", "polar_no", "hbd_h", "apolar_c"}


def test_tier3_deep_ik_sampling(mc_ensembles):
    from openmm_dock.permeability.deep_sampling import generate_deep_chameleonic_ensemble

    _, _, ens_3732 = mc_ensembles
    deep = generate_deep_chameleonic_ensemble(
        ens_3732.mol,
        ens_3732.coords_A,
        charges=ens_3732.mmff_charges,
        n_ik_proposals=4,
        seed=42,
        relax_steps=15,
    )
    assert deep.ik_success_rate >= 0.75
    assert deep.coords_augmented_A.shape[0] >= ens_3732.coords_A.shape[0]


def test_predictor_and_cascade_end_to_end(tmp_path):
    import joblib
    from sklearn.dummy import DummyRegressor
    from openmm_dock.permeability.predictor import (
        MacrocyclePermeabilityPredictor,
        cascade_screen,
    )

    smis = [SMI_MC4598, SMI_MC3732]

    # 1. Physics-diagnostic fallback mode (no trained bundle)
    p0 = MacrocyclePermeabilityPredictor(tier="tier0")
    preds0 = p0.predict(smis)
    assert len(preds0) == 2
    assert all(np.isfinite(p.predicted_log_peff) for p in preds0)
    assert all(p.permeability_class in {"high", "moderate", "low"} for p in preds0)
    assert len(preds0[0].design_guidance) >= 1

    # 2. Bundle-load round-trip with a synthetic joblib bundle
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    feat_df, _ = p0.featurize_smiles(smis, tier="tier0")
    num_cols = [c for c in feat_df.columns if c not in ("smiles", "inchikey")]
    dummy = DummyRegressor(strategy="constant", constant=-5.25).fit(
        feat_df[num_cols].to_numpy(dtype=np.float64), np.array([-5.25, -5.25])
    )
    joblib.dump({"models": {"dummy": dummy}, "weights": [1.0], "feature_cols": num_cols}, model_dir / "tier0.joblib")

    p0_loaded = MacrocyclePermeabilityPredictor(tier="tier0", model_dir=model_dir)
    loaded_preds = p0_loaded.predict(smis)
    assert loaded_preds[0].predicted_log_peff == pytest.approx(-5.25)
    assert loaded_preds[0].permeability_class == "high"

    # 3. Fast cascade funnel smoke test (K=4 via predictor/cache)
    try:
        has_trained_dir = TRAINED_MODELS_DIR.exists()
    except OSError:
        has_trained_dir = False

    res = cascade_screen(
        smis,
        model_dir=TRAINED_MODELS_DIR if has_trained_dir else None,
        tier0_top_k=2,
        tier1_top_k=2,
        tier2_top_k=1,
        tier3_bro5_only=True,
        n_workers=1,
        cache_dir=tmp_path / "cascade_cache",
        n_confs=4,
        max_mmff_iters=500,
        relax_steps=15,
    )
    assert res.input_count == 2
    assert len(res.final_predictions) == 1
    assert set(res.stage_counts.keys()) == {"tier0", "tier1", "tier2_flagship", "tier3_deep_ik"}
    assert np.isfinite(res.final_predictions[0].predicted_log_peff)


def test_imm1_gb_pmf_physics(mc_ensembles):
    from openmm_dock.permeability import compute_imm1_gb_pmf_ensemble

    _, ens_4598, ens_3732 = mc_ensembles
    res_high = compute_imm1_gb_pmf_ensemble(
        ens_4598.mol,
        ens_4598.coords_A,
        charges=ens_4598.mmff_charges,
        kT_eff=4.0,
        max_pmf_confs=4,
    )
    res_low = compute_imm1_gb_pmf_ensemble(
        ens_3732.mol,
        ens_3732.coords_A,
        charges=ens_3732.mmff_charges,
        kT_eff=4.0,
        max_pmf_confs=4,
    )
    assert np.isfinite(res_high.pmf_barrier_kT40)
    assert np.isfinite(res_high.hct_asym1_dG_kT40)
    assert res_high.a_min_perp_mem > 0.0
    assert res_low.pmf_barrier_kT40 > 0.0
    assert len(res_high.pmf_profile_kcal) == len(res_high.z_grid_A)


def test_enhanced_sampling_tt_wtmetad(mc_ensembles):
    from openmm_dock.permeability import run_tt_wtmetad

    _, ens_4598, _ = mc_ensembles
    res = run_tt_wtmetad(
        ens_4598.mol,
        [ens_4598.coords_A[0]],
        charges=ens_4598.mmff_charges,
        md_ps_per_seed=2.0,
        n_snaps_per_seed=2,
        temp_k=500.0,
        lambda_tors=0.35,
        seed=42,
    )
    assert res.status == "ok"
    assert res.n_kept >= 1
    assert res.conformers_A.shape[1:] == ens_4598.coords_A.shape[1:]
    assert np.all(np.isfinite(res.conformers_A))
    assert np.all(np.isfinite(res.energies_kcal))


def test_geo_gnn_3d_bundle_roundtrip(mc_ensembles, tmp_path):
    from openmm_dock.permeability import (
        PhysRes3DGeoGNNBundle,
        build_conformer_3d_graph_features,
    )
    from openmm_dock.permeability.geo_gnn_3d import _create_gnn_module

    _, ens_4598, ens_3732 = mc_ensembles
    g1 = build_conformer_3d_graph_features(
        ens_4598.mol,
        ens_4598.coords_A,
        energies_mem=ens_4598.mmff_energies_low_eps,
        energies_wat=ens_4598.mmff_energies_high_eps,
        charges_per_conf=ens_4598.mmff_charges,
        k_confs=4,
    )
    g2 = build_conformer_3d_graph_features(
        ens_3732.mol,
        ens_3732.coords_A,
        energies_mem=ens_3732.mmff_energies_low_eps,
        energies_wat=ens_3732.mmff_energies_high_eps,
        charges_per_conf=ens_3732.mmff_charges,
        k_confs=4,
    )
    assert g1["X_node"].shape == (4, ens_4598.mol.GetNumAtoms(), 27)
    assert g1["conf_feats"].shape == (4, 7)
    assert np.all(np.isfinite(g1["X_node"]))

    m0 = _create_gnn_module()
    m1 = _create_gnn_module()
    bundle = PhysRes3DGeoGNNBundle(
        state_dicts=[m0.state_dict(), m1.state_dict()],
        n_mean=np.zeros(27, dtype=np.float32),
        n_std=np.ones(27, dtype=np.float32),
        cf_mean=np.zeros(7, dtype=np.float32),
        cf_std=np.ones(7, dtype=np.float32),
        anchor_mu=-10.0,
        anchor_sd=5.0,
        anchor_slope=0.55,
        anchor_intercept=-6.0,
        res_scale=0.40,
        device="cpu",
    )
    pt_path = tmp_path / "tier2_3d_flagship.pt"
    bundle.save(pt_path)
    loaded = PhysRes3DGeoGNNBundle.load(pt_path, device="cpu")
    preds, stds = loaded.predict_batch([g1, g2], [5.0, 18.0])
    assert preds.shape == (2,)
    assert stds.shape == (2,)
    assert np.all(np.isfinite(preds))
    assert np.all(np.isfinite(stds))
    assert preds[0] > preds[1]  # lower PMF barrier should predict higher permeability


def test_tier2_3d_flagship_predictor_and_guidance(tmp_path):
    from openmm_dock.permeability import (
        MacrocyclePermeabilityPredictor,
        PhysRes3DGeoGNNBundle,
        VALID_TIERS,
        explain_design_guidance,
    )
    from openmm_dock.permeability.geo_gnn_3d import _create_gnn_module

    assert "tier2_3d_flagship" in VALID_TIERS
    smis = [SMI_MC4598, SMI_MC3732]

    # 1. Zero-fit IMM1-GB PMF fallback (no .pt file supplied)
    pred_zf = MacrocyclePermeabilityPredictor(
        tier="tier2_3d_flagship",
        n_confs=4,
        max_mmff_iters=500,
    )
    out_zf = pred_zf.predict(smis, cache_dir=tmp_path / "cache_3d")
    assert len(out_zf) == 2
    for p in out_zf:
        assert p.tier == "tier2_3d_flagship"
        assert np.isfinite(p.predicted_log_peff)
        assert p.permeability_class in {"high", "moderate", "low"}
        assert np.isfinite(p.key_physics["imm1gb_pmf_barrier_kcal"])
        assert np.isfinite(p.key_physics["hct_asym1_dG_kcal"])
        assert np.isfinite(p.key_physics["hbd_max_q2_invB"])
        assert len(p.design_guidance) >= 1

    # 2. Loaded PhysRes_3D_GeoGNN_v2_SWA .pt bundle inference
    model_dir = tmp_path / "models_3d"
    model_dir.mkdir()
    m0 = _create_gnn_module()
    bundle = PhysRes3DGeoGNNBundle(
        state_dicts=[m0.state_dict()],
        n_mean=np.zeros(27, dtype=np.float32),
        n_std=np.ones(27, dtype=np.float32),
        cf_mean=np.zeros(7, dtype=np.float32),
        cf_std=np.ones(7, dtype=np.float32),
        anchor_mu=-10.0,
        anchor_sd=5.0,
        anchor_slope=0.55,
        anchor_intercept=-6.0,
        res_scale=0.40,
        device="cpu",
    )
    pt_path = model_dir / "tier2_3d_flagship.pt"
    bundle.save(pt_path)

    pred_pt = MacrocyclePermeabilityPredictor.load(pt_path, n_confs=4, max_mmff_iters=500)
    assert pred_pt.tier == "tier2_3d_flagship"
    out_pt = pred_pt.predict(smis, cache_dir=tmp_path / "cache_3d")
    assert len(out_pt) == 2
    assert all(np.isfinite(p.predicted_log_peff) for p in out_pt)

    # 3. Verify new IMM1-GB trapping & HBD-H bottleneck guidance triggers
    advice = explain_design_guidance({
        "imm1gb_amph_trap_kcal": 4.2,
        "hbd_max_q2_invB": 0.16,
        "imm1gb_pmf_barrier_kcal": 19.5,
    })
    joined = " ".join(advice)
    assert "Lipophilic core / interface trapping" in joined
    assert "Single-donor HBD-H kinetic desolvation bottleneck" in joined
    assert "Elevated membrane translocation barrier" in joined
