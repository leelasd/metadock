"""
Macrocycle membrane permeability physics and modeling package.

Provides multi-tier macrocycle permeability featurization, quantum-mechanical
and implicit-solvent/bilayer physics, chameleonic inverse-kinematics sampling,
and deployable cascading inference pipelines inside ``openmm_dock.permeability``.

All heavy optional dependencies (``tmol``, ``torch``, ``lightgbm``, ``xgboost``,
``catboost``, ``transformers``, ``joblib``) are lazily loaded via ``__getattr__``.
"""
from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

_LAZY_SUBMODULES = {
    "dataset",
    "features_2d",
    "baseline_tier0",
    "aux_tier0",
    "conformers",
    "descriptors_3d",
    "openmm_solvent",
    "tmol_features",
    "deep_sampling",
    "qm_gnn_features",
    "membrane_slab",
    "modeling",
    "predictor",
}

_LAZY_ATTRS: Dict[str, Tuple[str, str]] = {
    # Tier 0
    "featurize_mol_2d": (".features_2d", "featurize_mol_2d"),
    "featurize_dataframe_2d": (".features_2d", "featurize_dataframe_2d"),
    "get_tier0_feature_names": (".features_2d", "get_tier0_feature_names"),
    # Tier 1
    "MacrocycleConformerEnsemble": (".conformers", "MacrocycleConformerEnsemble"),
    "generate_macrocycle_ensemble": (".conformers", "generate_macrocycle_ensemble"),
    "BONDI_RADII": (".descriptors_3d", "BONDI_RADII"),
    "compute_conformer_3d_descriptors": (".descriptors_3d", "compute_conformer_3d_descriptors"),
    "extract_tier1_descriptors": (".descriptors_3d", "extract_tier1_descriptors"),
    # Tier 2 OpenMM OBC2 + tmol
    "OpenMMSolventResult": (".openmm_solvent", "OpenMMSolventResult"),
    "OpenMMSolventEvaluator": (".openmm_solvent", "OpenMMSolventEvaluator"),
    "evaluate_and_relax_solvent_ensemble": (".openmm_solvent", "evaluate_and_relax_solvent_ensemble"),
    "validate_solvent_physics": (".openmm_solvent", "validate_solvent_physics"),
    "TmolBatchEvaluation": (".tmol_features", "TmolBatchEvaluation"),
    "TmolMacrocycleScorer": (".tmol_features", "TmolMacrocycleScorer"),
    "extract_tmol_ensemble_features": (".tmol_features", "extract_tmol_ensemble_features"),
    # Tier 2 AIMNet2 QM-GNN + IMM1 Slab
    "QMGNNFeatureResult": (".qm_gnn_features", "QMGNNFeatureResult"),
    "extract_qm_gnn_features": (".qm_gnn_features", "extract_qm_gnn_features"),
    "extract_qm_gnn_feature_dict": (".qm_gnn_features", "extract_qm_gnn_feature_dict"),
    "estimate_micro_pka_ph74": (".qm_gnn_features", "estimate_micro_pka_ph74"),
    "MembraneSlabResult": (".membrane_slab", "MembraneSlabResult"),
    "extract_membrane_slab_features": (".membrane_slab", "extract_membrane_slab_features"),
    "extract_membrane_slab_feature_dict": (".membrane_slab", "extract_membrane_slab_feature_dict"),
    # Tier 3 Deep Chameleonic IK Sampling
    "DeepSamplingResult": (".deep_sampling", "DeepSamplingResult"),
    "generate_deep_chameleonic_ensemble": (".deep_sampling", "generate_deep_chameleonic_ensemble"),
    # Modeling
    "SafeTabularPreprocessor": (".modeling", "SafeTabularPreprocessor"),
    "QMGroupLatentTransformer": (".modeling", "QMGroupLatentTransformer"),
    "FirstPrinciplesPhysicsModel": (".modeling", "FirstPrinciplesPhysicsModel"),
    "PhysicsResidualRegressor": (".modeling", "PhysicsResidualRegressor"),
    "ConstrainedConvexBlender": (".modeling", "ConstrainedConvexBlender"),
    "PhysicsDistiller": (".modeling", "PhysicsDistiller"),
    "evaluate_oof_predictions": (".modeling", "evaluate_oof_predictions"),
    "paired_bootstrap_compare": (".modeling", "paired_bootstrap_compare"),
    # Inference & Cascade
    "VALID_TIERS": (".predictor", "VALID_TIERS"),
    "PermeabilityPrediction": (".predictor", "PermeabilityPrediction"),
    "CascadeScreenResult": (".predictor", "CascadeScreenResult"),
    "explain_design_guidance": (".predictor", "explain_design_guidance"),
    "MacrocyclePermeabilityPredictor": (".predictor", "MacrocyclePermeabilityPredictor"),
    "cascade_screen": (".predictor", "cascade_screen"),
}

__all__ = sorted(_LAZY_SUBMODULES | set(_LAZY_ATTRS.keys()))


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    if name in _LAZY_ATTRS:
        mod_name, attr_name = _LAZY_ATTRS[name]
        mod = importlib.import_module(mod_name, __name__)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
