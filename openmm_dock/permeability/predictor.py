"""
Deployable Multi-Tier Macrocycle Permeability Inference API & Cascading Funnel.

Supports 7 progressive speed-vs-accuracy tiers:
  - ``"tier0"`` (< 10 ms/mol): 2D PhysChem + pH 7.4 + FPs (+ optional ChemBERTa-CLS)
  - ``"tier05"`` (< 10 ms/mol): Pure 2D + PhysicsDistiller distilled 3D/QM/Slab observables
  - ``"tier1"`` (~1.5 s/mol): Fast ETKDGv3 + MMFF dielectric switch + FreeSASA 3D-PSA/IMHB
  - ``"tier2_pure_physics"`` (~6-10 s/mol): Pure 2D + Tier 1 + OpenMM OBC2 + tmol + AIMNet2 + IMM1 Slab
  - ``"tier2_flagship"`` (~6-10 s/mol): Full Multi-Modal Physics + QM-GNN + Aux Prior + FPs
  - ``"tier2_3d_flagship"`` (~1.5-2.5 s/mol): Strictly 3D Spatially Heterogeneous IMM1-GB PMF +
    Asymmetric HCT + ``PhysRes_3D_GeoGNN_v2_SWA`` (zero 2D descriptors/FPs; automatic zero-fit
    IMM1-GB PMF fallback when no ``.pt`` weights are provided)
  - ``"tier3_deep_ik"`` (+~3.7 s/bRo5 mol): Adaptive Macrocycle IK refinement for MW > 500

All heavy optional dependencies (``tmol``, ``torch``, ``lightgbm``, ``xgboost``,
``catboost``, ``transformers``, ``joblib``) are strictly lazy-imported.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import importlib
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from rdkit import Chem

VALID_TIERS: Tuple[str, ...] = (
    "tier0",
    "tier05",
    "tier1",
    "tier2_pure_physics",
    "tier2_flagship",
    "tier2_3d_flagship",
    "tier3_deep_ik",
)

_PHYSICS_KEY_NAMES: Tuple[str, ...] = (
    "mw",
    "tpsa_2d",
    "ph74_charge",
    "log_f_neutral_ph74",
    "min_3d_psa",
    "delta_3d_psa",
    "n_imhb",
    "n_hbd_exposed",
    "omm_dG_transfer",
    "slab_dG_transloc_barrier",
    "slab_dG_interface",
    "qm_esp_max",
    "qm_esp_pi",
    "tmol_hbond",
    "tmol_lk_ball",
    "imm1gb_pmf_barrier_kcal",
    "imm1gb_amph_trap_kcal",
    "hct_asym1_dG_kcal",
    "hbd_max_q2_invB",
    "sasa_hbdH_A2",
    "a_min_perp_A2",
)


@dataclass
class PermeabilityPrediction:
    """Per-molecule permeability prediction, physics breakdown, and design guidance."""

    smiles: str
    inchikey: str
    tier: str
    predicted_log_peff: float
    ensemble_std: float
    permeability_class: str
    key_physics: Dict[str, float] = field(default_factory=dict)
    design_guidance: List[str] = field(default_factory=list)
    latency_s: float = 0.0


@dataclass
class CascadeScreenResult:
    """Multi-tier virtual screening funnel output with survival trace and timings."""

    input_count: int
    stage_counts: Dict[str, int]
    stage_timings_s: Dict[str, float]
    stage_predictions: Dict[str, List[PermeabilityPrediction]]
    final_predictions: List[PermeabilityPrediction]
    survival_trace: List[Dict[str, Any]]
    total_time_s: float


def _classify_permeability(log_peff: float) -> str:
    if not math.isfinite(log_peff):
        return "moderate"
    if log_peff >= -5.5:
        return "high"
    if log_peff >= -6.5:
        return "moderate"
    return "low"


def explain_design_guidance(physics_dict: Dict[str, float]) -> List[str]:
    """Generate deterministic medicinal-chemistry optimization advice from physics observables."""
    advice: List[str] = []

    def _get(key: str) -> Optional[float]:
        val = physics_dict.get(key)
        if val is None:
            return None
        f = float(val)
        return f if math.isfinite(f) else None

    n_hbd_exp = _get("n_hbd_exposed")
    qm_esp_max = _get("qm_esp_max")
    if (n_hbd_exp is not None and n_hbd_exp >= 2.0) or (
        qm_esp_max is not None and qm_esp_max >= 24.0
    ):
        advice.append(
            "High exposed HBD count / donor acidity: consider N-methylation, esterification, "
            "or intramolecular hydrogen-bond shielding of exposed amide NH / OH groups."
        )

    log_f_neut = _get("log_f_neutral_ph74")
    q74 = _get("ph74_charge")
    if (log_f_neut is not None and log_f_neut < -1.5) or (
        q74 is not None and abs(q74) >= 1.0
    ):
        advice.append(
            "Low neutral fraction at pH 7.4: attenuate basic/acidic pKa (e.g., beta-fluorination, "
            "N-acylation, or inductive modulation) to reduce Born desolvation penalty."
        )

    slab_iface = _get("slab_dG_interface")
    imm1_trap = _get("imm1gb_amph_trap_kcal")
    if (slab_iface is not None and slab_iface < -8.0) or (
        imm1_trap is not None and imm1_trap > 2.5
    ):
        advice.append(
            "Lipophilic core / interface trapping detected (deep negative bilayer well): reduce "
            "excess lipophilicity / apolar SASA or rebalance amphiphilic moment to avoid membrane retention."
        )

    hbd_q2b = _get("hbd_max_q2_invB")
    if hbd_q2b is not None and hbd_q2b > 0.12:
        advice.append(
            "Single-donor HBD-H kinetic desolvation bottleneck (max q^2/B > 0.12 e^2/A): shield or "
            "N-methylate the most exposed acidic NH/OH hydrogen to sharply lower core entry cost."
        )

    slab_bar = _get("slab_dG_transloc_barrier")
    imm1_bar = _get("imm1gb_pmf_barrier_kcal")
    omm_dg = _get("omm_dG_transfer")
    if (
        (slab_bar is not None and slab_bar > 5.0)
        or (imm1_bar is not None and imm1_bar > 14.0)
        or (omm_dg is not None and omm_dg > 10.0)
    ):
        advice.append(
            "Elevated membrane translocation barrier: mask polar surface area in apolar media "
            "or promote closed IMHB conformations to lower dielectric transfer penalty."
        )

    de_reorg = _get("dE_reorg_min_psa")
    if de_reorg is not None and de_reorg > 5.0:
        advice.append(
            "High conformational reorganization penalty: pre-organize the bioactive low-3D-PSA "
            "macrocycle ring pucker via alpha-methylation, D/L-stereochemistry, or rigid linkers."
        )

    delta_psa = _get("delta_3d_psa")
    n_imhb = _get("n_imhb")
    if (delta_psa is not None and delta_psa >= 10.0) or (n_imhb is not None and n_imhb >= 1.0):
        advice.append(
            "Favorable chameleonic response detected (active IMHB / 3D-PSA collapse in membrane)."
        )

    if not advice:
        advice.append(
            "Balanced passive permeability physics profile (low exposed HBD, moderate polarity, "
            "and manageable membrane translocation barrier)."
        )
    return advice


def _extract_key_physics(row: Dict[str, float]) -> Dict[str, float]:
    """Extract canonical 15 key physics observables from a combined feature row."""

    def _first(keys: Sequence[str]) -> float:
        for k in keys:
            v = row.get(k)
            if v is not None:
                f = float(v)
                if math.isfinite(f):
                    return f
        return float("nan")

    out = {
        "mw": _first(["MW"]),
        "tpsa_2d": _first(["TPSA"]),
        "ph74_charge": _first(["ph74_charge", "ph74_net_charge", "qm_ph74_charge"]),
        "log_f_neutral_ph74": _first(["log_f_neutral_ph74"]),
        "min_3d_psa": _first(["t3_min_3d_psa", "rel_min_3d_psa", "min_3d_psa"]),
        "delta_3d_psa": _first(["rel_delta_3d_psa", "delta_3d_psa"]),
        "n_imhb": _first(["rel_n_imhb_boltz_chcl3", "n_imhb_boltz_chcl3", "t3_max_imhb"]),
        "n_hbd_exposed": _first(["rel_n_hbd_exposed_boltz_chcl3", "n_hbd_exposed_boltz_chcl3"]),
        "omm_dG_transfer": _first(["omm_dG_transfer_ph74_charged", "omm_dG_transfer_boltz"]),
        "slab_dG_transloc_barrier": _first(["t3_slab_dG_transloc_barrier", "slab_dG_transloc_barrier"]),
        "slab_dG_interface": _first(["slab_dG_interface"]),
        "qm_esp_max": _first(["qm_esp_max_membrane", "qm_esp_max_water"]),
        "qm_esp_pi": _first(["qm_esp_pi_membrane", "qm_esp_pi_water"]),
        "tmol_hbond": _first(["tmol_hbond_membrane_boltz", "tmol_hbond_water_boltz"]),
        "tmol_lk_ball": _first(["tmol_lk_ball_membrane_boltz", "tmol_lk_ball_water_boltz"]),
        "dE_reorg_min_psa": _first(["rel_delta_e_reorg_min_psa", "delta_e_reorg_min_psa"]),
        "imm1gb_pmf_barrier_kcal": _first(["pmf_barrier_kT40"]),
        "imm1gb_amph_trap_kcal": _first(["pmf_amph_trap_kT40"]),
        "hct_asym1_dG_kcal": _first(["hct_asym1_dG_kT40"]),
        "hbd_max_q2_invB": _first(["hbd_q2B_max_min"]),
        "sasa_hbdH_A2": _first(["sasa_hbdH_mem"]),
        "a_min_perp_A2": _first(["a_min_perp_mem"]),
    }
    return out


def _heuristic_physics_score(row: Dict[str, float], tier: str) -> Tuple[float, float]:
    """Calibrated fallback solubility-diffusion permeability estimator (Log Peff scale)."""
    kp = _extract_key_physics(row)

    def _val(k: str, default: float) -> float:
        v = kp.get(k, float("nan"))
        return float(v) if math.isfinite(v) else default

    logd = float(row.get("logd74_proxy", row.get("MolLogP", 2.5)))
    if not math.isfinite(logd):
        logd = 2.5
    tpsa = _val("tpsa_2d", 100.0)
    abs_q = abs(_val("ph74_charge", 0.0))
    min_psa = _val("min_3d_psa", tpsa * 0.85)
    n_hbd_exp = _val("n_hbd_exposed", float(row.get("hbd_eff_2d", 1.5)))
    slab_bar = _val("slab_dG_transloc_barrier", max(0.0, 0.04 * min_psa - 0.3 * logd))
    omm_dg = _val("omm_dG_transfer", 5.0 + 4.0 * abs_q)
    qm_pi = _val("qm_esp_pi", 9.0)
    log_f = _val("log_f_neutral_ph74", -1.0 * abs_q)

    # Base linear-free-energy solubility-diffusion proxy centered on PAMPA median (-6.0)
    score = (
        -5.65
        + 0.14 * np.clip(logd, -2.0, 5.5)
        - 0.015 * np.clip(logd - 3.5, 0.0, 6.0) ** 2
        - 0.008 * max(0.0, min_psa - 70.0)
        - 0.14 * max(0.0, n_hbd_exp)
        + 0.08 * np.clip(log_f, -4.0, 0.0)
    )
    if tier in ("tier2_pure_physics", "tier2_flagship", "tier3_deep_ik"):
        score -= 0.07 * np.clip(slab_bar - 3.0, -3.0, 12.0)
        score -= 0.015 * np.clip(omm_dg - 5.0, -5.0, 40.0)
        score -= 0.04 * np.clip(qm_pi - 8.5, -3.0, 8.0)

    pred = float(np.clip(score, -8.5, -4.0))
    std_proxy = 0.45 if tier in ("tier0", "tier05") else (0.35 if tier == "tier1" else 0.28)
    return pred, std_proxy


def _single_mol_worker(task: Tuple[str, Dict[str, Any]]) -> Tuple[Dict[str, float], Dict[str, Any], float]:
    """Featurize one SMILES for Tier 1/2/3 inside worker process."""
    smi, cfg = task
    t0 = time.perf_counter()
    tier = cfg["tier"]
    mol_2d = Chem.MolFromSmiles(smi)
    if mol_2d is None:
        raise ValueError(f"Invalid SMILES: {smi!r}")

    from .conformers import generate_macrocycle_ensemble
    from .descriptors_3d import compute_conformer_3d_descriptors, extract_tier1_descriptors
    from .qm_gnn_features import estimate_micro_pka_ph74

    cache_dir = Path(cfg["cache_dir"]) if cfg.get("cache_dir") else None
    ens = generate_macrocycle_ensemble(
        smiles=smi,
        n_confs=int(cfg["n_confs"]),
        max_mmff_iters=int(cfg["max_mmff_iters"]),
        timeout_s=float(cfg["timeout_s"]),
        rmsd_prune_thresh=0.25,
        seed=42,
        include_ph74_state=True,
        cache_dir=cache_dir,
    )

    row: Dict[str, float] = {}
    lat_arrays: Dict[str, Any] = {}

    t1_feats = extract_tier1_descriptors(ens)
    row.update(t1_feats)

    pka_info = estimate_micro_pka_ph74(mol_2d)
    for k in ("pka_est_most_basic", "pka_est_most_acidic", "n_ionizable_basic", "n_ionizable_acidic", "log_f_neutral_ph74"):
        row[k] = float(pka_info[k])

    if tier == "tier1":
        return row, lat_arrays, float(time.perf_counter() - t0)

    # Strictly-3D Flagship Tier: IMM1-GB PMF + Asymmetric HCT + PhysRes_3D_GeoGNN_v2_SWA
    # Skips noisy unminimized tmol and slow 50-step OBC2 relaxation.
    if tier == "tier2_3d_flagship":
        from .geo_gnn_3d import build_conformer_3d_graph_features
        from .imm1_gb_physics import compute_imm1_gb_pmf_ensemble

        q_confs: Optional[np.ndarray] = None
        e_qm: Optional[np.ndarray] = None
        try:
            from .qm_gnn_features import AIMNET2_SUPPORTED_Z, AIMNet2TorchWrapper, resolve_aimnet2_model_path

            atomic_nums = [a.GetAtomicNum() for a in ens.mol.GetAtoms()]
            if all(z in AIMNET2_SUPPORTED_Z for z in atomic_nums):
                resolved = resolve_aimnet2_model_path(cfg.get("qm_model_path"), auto_download=False)
                if resolved is not None and Path(resolved).exists():
                    wrapper = AIMNet2TorchWrapper(model_path=resolved, device="cpu", auto_download=False)
                    e_qm_raw, q_qm, _ = wrapper.evaluate_batch(
                        ens.coords_A, atomic_nums, charges=float(Chem.GetFormalCharge(ens.mol))
                    )
                    if np.all(np.isfinite(q_qm)):
                        q_confs = np.asarray(q_qm, dtype=np.float64)
                    if np.all(np.isfinite(e_qm_raw)):
                        e_qm = np.asarray(e_qm_raw, dtype=np.float64)
        except Exception:
            q_confs = None
            e_qm = None

        imm1_res = compute_imm1_gb_pmf_ensemble(
            mol=ens.mol,
            coords_A=ens.coords_A,
            energies_gas_kcal=ens.mmff_energies_vac,
            charges=ens.mmff_charges,
            qm_charges=q_confs,
            qm_energies_kcal=e_qm,
            kT_eff=4.0,
        )
        row.update(imm1_res.features)

        geo_graph = build_conformer_3d_graph_features(
            mol=ens.mol,
            coords_A=ens.coords_A,
            energies_mem=ens.mmff_energies_low_eps,
            energies_wat=ens.mmff_energies_high_eps,
            charges_per_conf=q_confs if q_confs is not None else ens.mmff_charges,
            k_confs=4,
        )
        lat_arrays["geo_graph_3d"] = geo_graph
        return row, lat_arrays, float(time.perf_counter() - t0)

    # Tier 2+ OpenMM OBC2 + tmol + AIMNet2 QM-GNN + IMM1 Slab
    from .membrane_slab import extract_membrane_slab_features
    from .openmm_solvent import evaluate_and_relax_solvent_ensemble
    from .qm_gnn_features import empty_qm_feature_dict, extract_qm_gnn_features
    from .tmol_features import extract_tmol_ensemble_features

    ph74_mol = ens.ph74_mol if (ens.ph74_mol is not None and ens.ph74_charge != 0) else None
    ph74_coords = None
    ph74_charges = None
    if ph74_mol is not None and ph74_mol.GetNumConformers() > 0:
        from rdkit.Chem import AllChem

        ph74_mol = Chem.Mol(ph74_mol)
        mp74 = AllChem.MMFFGetMoleculeProperties(ph74_mol, mmffVariant="MMFF94s")
        if mp74 is not None:
            try:
                AllChem.MMFFOptimizeMolecule(ph74_mol, confId=0, maxIters=200)
            except Exception:
                pass
            ph74_charges = np.array(
                [float(mp74.GetMMFFPartialCharge(i)) for i in range(ph74_mol.GetNumAtoms())],
                dtype=np.float64,
            )
        ph74_coords = np.asarray(ph74_mol.GetConformer(0).GetPositions(), dtype=np.float64)[None, :, :]

    omm_res = evaluate_and_relax_solvent_ensemble(
        mol=ens.mol,
        coords_A=ens.coords_A,
        charges=ens.mmff_charges,
        relax_steps=int(cfg["relax_steps"]),
        eps_water=78.5,
        eps_membrane=2.0,
        temperature_k=300.0,
        ph74_mol=ph74_mol,
        ph74_coords_A=ph74_coords,
        ph74_charges=ph74_charges,
    )
    row.update(omm_res.features)

    rel_t1 = extract_tier1_descriptors(
        ens,
        coords_A=omm_res.coords_water_A,
        coords_chcl3_A=omm_res.coords_membrane_A,
        energies_water=omm_res.e_water_relaxed,
        energies_chcl3=omm_res.e_membrane_relaxed,
    )
    for k, v in rel_t1.items():
        row[f"rel_{k}"] = float(v)

    tmol_feats = extract_tmol_ensemble_features(
        mol=ens.mol,
        coords_water_A=omm_res.coords_water_A,
        coords_membrane_A=omm_res.coords_membrane_A,
        energies_water=omm_res.e_water_relaxed,
        energies_membrane=omm_res.e_membrane_relaxed,
        disable_mps_offload=True,
    )
    row.update(tmol_feats)

    qm_model_path = cfg.get("qm_model_path")
    q_w_for_slab: np.ndarray = ens.mmff_charges
    q_m_for_slab: np.ndarray = ens.mmff_charges

    # Graceful offline fallback if AIMNet2 weights are unavailable and auto-download fails
    try:
        qm_res = extract_qm_gnn_features(
            mol=ens.mol,
            coords_water_A=omm_res.coords_water_A,
            coords_membrane_A=omm_res.coords_membrane_A,
            energies_water=omm_res.e_water_relaxed,
            energies_membrane=omm_res.e_membrane_relaxed,
            ph74_charge=ens.ph74_charge,
            ph74_mol=ph74_mol,
            ph74_coords_A=ph74_coords,
            model_path=qm_model_path,
        )
        row.update(qm_res.features)
        if qm_res.qm_ok and qm_res.charges_water.size > 0:
            q_w_for_slab = qm_res.charges_water
            q_m_for_slab = qm_res.charges_membrane
        if qm_res.latent_water and qm_res.latent_membrane:
            lw = np.concatenate([qm_res.latent_water[p] for p in ("all", "polar_no", "hbd_h", "apolar_c")]).astype(np.float32)
            lm = np.concatenate([qm_res.latent_membrane[p] for p in ("all", "polar_no", "hbd_h", "apolar_c")]).astype(np.float32)
            lat_arrays["latent_water"] = lw
            lat_arrays["latent_membrane"] = lm
            lat_arrays["latent_delta"] = (lw - lm).astype(np.float32)

        if qm_res.qm_ok and tier == "tier2_pure_physics":
            sw, sm = _compute_surface_aim_latents(
                mol=ens.mol,
                coords_w=omm_res.coords_water_A,
                coords_m=omm_res.coords_membrane_A,
                e_w=omm_res.e_water_relaxed,
                e_m=omm_res.e_membrane_relaxed,
                model_path=qm_model_path,
            )
            lat_arrays["surf_water"] = sw
            lat_arrays["surf_membrane"] = sm
            lat_arrays["surf_delta"] = (sw - sm).astype(np.float32)
    except Exception:
        row.update(empty_qm_feature_dict(include_latent_cols=False))

    slab_res = extract_membrane_slab_features(
        mol=ens.mol,
        coords_water_A=omm_res.coords_water_A,
        coords_membrane_A=omm_res.coords_membrane_A,
        energies_water=omm_res.e_water_relaxed,
        energies_membrane=omm_res.e_membrane_relaxed,
        charges_water=q_w_for_slab,
        charges_membrane=q_m_for_slab,
    )
    row.update(slab_res.features)

    # Tier 3 adaptive bRo5 Macrocycle IK refinement
    if tier == "tier3_deep_ik":
        from rdkit.Chem import Descriptors

        mw = float(Descriptors.MolWt(mol_2d))
        if mw > 500.0:
            from .deep_sampling import generate_deep_chameleonic_ensemble

            deep_res = generate_deep_chameleonic_ensemble(
                mol=ens.mol,
                base_coords_A=omm_res.coords_membrane_A,
                charges=ens.mmff_charges,
                n_ik_proposals=12,
                seed=42,
                relax_steps=int(cfg["relax_steps"]),
            )
            desc_base = compute_conformer_3d_descriptors(ens.mol, omm_res.coords_membrane_A, charges=ens.mmff_charges)
            desc_aug = compute_conformer_3d_descriptors(ens.mol, deep_res.coords_augmented_A, charges=ens.mmff_charges)
            t3_slab = extract_membrane_slab_features(
                mol=ens.mol,
                coords_water_A=omm_res.coords_water_A,
                coords_membrane_A=deep_res.coords_augmented_A,
                energies_water=omm_res.e_water_relaxed,
                energies_membrane=deep_res.energies_membrane_augmented,
                charges_water=q_w_for_slab,
                charges_membrane=q_m_for_slab,
            )
            t3_min_psa = float(np.min(desc_aug["3d_psa"]))
            base_min_psa = float(np.min(desc_base["3d_psa"]))
            row.update(
                {
                    "t3_is_bro5": 1.0,
                    "ik_success_rate": float(deep_res.ik_success_rate),
                    "ik_n_accepted": float(deep_res.ik_n_accepted),
                    "ik_extra_mem_energy_gain": float(deep_res.ik_extra_mem_energy_gain),
                    "ik_extra_dG_gain": float(deep_res.ik_extra_dG_gain),
                    "ik_extra_min_psa_gain": max(0.0, base_min_psa - t3_min_psa),
                    "t3_min_3d_psa": t3_min_psa,
                    "t3_max_imhb": float(np.max(desc_aug["n_imhb"])),
                    "t3_min_hbd_exposed": float(np.min(desc_aug["n_hbd_exposed"])),
                    "t3_dG_transfer_min": float(
                        np.min(deep_res.energies_membrane_augmented - deep_res.energies_water_augmented)
                    ),
                    "t3_slab_dG_transloc_min": float(t3_slab.features["slab_dG_transloc_min_conf"]),
                    "t3_slab_dG_transloc_barrier": float(t3_slab.features["slab_dG_transloc_barrier"]),
                }
            )
            if cfg.get("use_in_place_ik_for_tier3", True):
                row["rel_min_3d_psa"] = min(float(row["rel_min_3d_psa"]), t3_min_psa)
                row["slab_dG_transloc_min_conf"] = min(
                    float(row["slab_dG_transloc_min_conf"]),
                    float(t3_slab.features["slab_dG_transloc_min_conf"]),
                )
        else:
            row.update(
                {
                    "t3_is_bro5": 0.0,
                    "ik_success_rate": 0.0,
                    "ik_n_accepted": 0.0,
                    "ik_extra_mem_energy_gain": 0.0,
                    "ik_extra_dG_gain": 0.0,
                    "ik_extra_min_psa_gain": 0.0,
                    "t3_min_3d_psa": float(row.get("rel_min_3d_psa", float("nan"))),
                    "t3_max_imhb": float(row.get("rel_n_imhb_boltz_chcl3", float("nan"))),
                    "t3_min_hbd_exposed": float(row.get("rel_min_hbd_exposed", float("nan"))),
                    "t3_dG_transfer_min": float(row.get("omm_dG_transfer_min", float("nan"))),
                    "t3_slab_dG_transloc_min": float(row.get("slab_dG_transloc_min_conf", float("nan"))),
                    "t3_slab_dG_transloc_barrier": float(row.get("slab_dG_transloc_barrier", float("nan"))),
                }
            )

    return row, lat_arrays, float(time.perf_counter() - t0)


def _compute_surface_aim_latents(
    mol: Chem.Mol,
    coords_w: np.ndarray,
    coords_m: np.ndarray,
    e_w: np.ndarray,
    e_m: np.ndarray,
    model_path: Optional[Union[str, Path]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute FreeSASA-weighted AIMNet2 surface embeddings (1024-d water & membrane)."""
    from .descriptors_3d import BONDI_RADII, _boltzmann_weights, _get_freesasa
    from .qm_gnn_features import AIMNet2TorchWrapper, AIMNET2_SUPPORTED_Z, resolve_aimnet2_model_path

    n_atoms = mol.GetNumAtoms()
    atomic_nums = [a.GetAtomicNum() for a in mol.GetAtoms()]
    if not all(z in AIMNET2_SUPPORTED_Z for z in atomic_nums):
        z0 = np.zeros(1024, dtype=np.float32)
        return z0, z0.copy()

    pt = Chem.GetPeriodicTable()
    radii = [float(BONDI_RADII.get(z, pt.GetRvdw(z))) for z in atomic_nums]
    m_all = np.ones(n_atoms, dtype=bool)
    m_polar = np.zeros(n_atoms, dtype=bool)
    m_hbd = np.zeros(n_atoms, dtype=bool)
    m_apolar = np.zeros(n_atoms, dtype=bool)
    for idx, atom in enumerate(mol.GetAtoms()):
        z = atom.GetAtomicNum()
        if z in (7, 8, 15, 16):
            m_polar[idx] = True
        elif z == 6:
            if sum(1 for nb in atom.GetNeighbors() if nb.GetAtomicNum() in (7, 8, 16)) <= 1:
                m_apolar[idx] = True
        elif z in (9, 17, 35, 53):
            m_apolar[idx] = True
        elif z == 1:
            nbs = atom.GetNeighbors()
            if nbs and nbs[0].GetAtomicNum() in (7, 8, 16):
                m_polar[idx] = True
                m_hbd[idx] = True
            else:
                m_apolar[idx] = True
    masks = (
        ("surf_all", m_all),
        ("surf_polar", m_polar),
        ("surf_hbd", m_hbd),
        ("surf_apolar", m_apolar),
    )

    resolved = resolve_aimnet2_model_path(model_path, auto_download=False)
    wrapper = AIMNet2TorchWrapper(model_path=resolved, device="cpu", auto_download=False)
    k_w, k_m = coords_w.shape[0], coords_m.shape[0]
    c_both = np.concatenate([coords_w, coords_m], axis=0)
    _, _, aim_both = wrapper.evaluate_batch(c_both, atomic_nums, charges=float(Chem.GetFormalCharge(mol)))
    aim_w, aim_m = aim_both[:k_w], aim_both[k_w:]

    fs = _get_freesasa()

    def _sasa_mat(coords: np.ndarray) -> np.ndarray:
        out = np.empty((coords.shape[0], n_atoms), dtype=np.float64)
        for k in range(coords.shape[0]):
            res = fs.calcCoord(np.asarray(coords[k], dtype=np.float64).reshape(-1).tolist(), radii)
            for i in range(n_atoms):
                out[k, i] = float(res.atomArea(i))
        return out

    def _pool(aim: np.ndarray, sasa: np.ndarray, w: np.ndarray) -> np.ndarray:
        w_ka = w[:, None] * sasa
        aim64 = aim.astype(np.float64)
        parts: List[np.ndarray] = []
        for _, mask in masks:
            if not np.any(mask):
                parts.append(np.zeros(256, dtype=np.float32))
                continue
            w_sub = w_ka[:, mask]
            denom = float(np.sum(w_sub))
            if denom <= 1e-8:
                parts.append(np.zeros(256, dtype=np.float32))
            else:
                num = np.tensordot(w_sub, aim64[:, mask, :], axes=([0, 1], [0, 1]))
                parts.append((num / (denom + 1e-8)).astype(np.float32))
        return np.nan_to_num(np.concatenate(parts, axis=0), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    w_wat = _boltzmann_weights(e_w, 300.0)
    w_mem = _boltzmann_weights(e_m, 300.0)
    return _pool(aim_w, _sasa_mat(coords_w), w_wat), _pool(aim_m, _sasa_mat(coords_m), w_mem)


_CHEMBERTA_CACHE: Dict[str, Any] = {}


def _compute_chemberta_cls_df(smiles_list: Sequence[str], index: pd.Index) -> pd.DataFrame:
    """Lazily compute 384-d DeepChem/ChemBERTa-77M-MTR CLS embeddings."""
    cols = [f"cb_cls_{i}" for i in range(384)]
    try:
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
        if "mod" not in _CHEMBERTA_CACHE:
            model_id = "DeepChem/ChemBERTa-77M-MTR"
            try:
                tok = transformers.AutoTokenizer.from_pretrained(model_id, local_files_only=True)
                mod = transformers.AutoModel.from_pretrained(model_id, local_files_only=True)
            except Exception:
                tok = transformers.AutoTokenizer.from_pretrained(model_id)
                mod = transformers.AutoModel.from_pretrained(model_id)
            mod.eval()
            _CHEMBERTA_CACHE["tok"] = tok
            _CHEMBERTA_CACHE["mod"] = mod
        tok = _CHEMBERTA_CACHE["tok"]
        mod = _CHEMBERTA_CACHE["mod"]
        inputs = tok(list(smiles_list), padding=True, truncation=True, max_length=512, return_tensors="pt")
        with torch.no_grad():
            outputs = mod(**inputs)
            cls_emb = outputs.last_hidden_state[:, 0, :].detach().cpu().numpy().astype(np.float64)
        return pd.DataFrame(cls_emb, columns=cols, index=index)
    except Exception:
        return pd.DataFrame(np.zeros((len(smiles_list), 384), dtype=np.float64), columns=cols, index=index)


def _add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute curated physics interaction columns when their inputs are present."""
    out = df.copy()

    def _has(*cols: str) -> bool:
        return all(c in out.columns for c in cols)

    if _has("slab_dG_transloc_barrier", "log_f_neutral_ph74"):
        out["eff_barrier_ph74"] = out["slab_dG_transloc_barrier"] - 1.364 * out["log_f_neutral_ph74"]
    if _has("omm_dG_transfer_ph74_charged", "rel_delta_e_reorg_min_psa"):
        out["total_mem_cost"] = out["omm_dG_transfer_ph74_charged"] + out["rel_delta_e_reorg_min_psa"]
    if _has("slab_dG_transloc_barrier", "slab_dG_desorption_barrier"):
        out["parabolic_slab_cost"] = out["slab_dG_transloc_barrier"] + 0.5 * out["slab_dG_desorption_barrier"]
    if _has("rel_min_3d_psa", "TPSA"):
        out["chameleonic_psa_collapse_ratio"] = out["rel_min_3d_psa"] / np.maximum(out["TPSA"], 1.0)
    if _has("rel_3d_psa_boltz_water", "TPSA"):
        out["chameleonic_psa_water_vs_2d"] = out["rel_3d_psa_boltz_water"] / np.maximum(out["TPSA"], 1.0)
    if _has("qm_esp_max_membrane", "rel_n_hbd_exposed_boltz_chcl3"):
        out["qm_acidity_x_exposed_hbd"] = out["qm_esp_max_membrane"] * out["rel_n_hbd_exposed_boltz_chcl3"]
    if _has("qm_esp_min_membrane", "NumHAcceptors"):
        out["qm_basicity_x_hba"] = np.abs(out["qm_esp_min_membrane"]) * out["NumHAcceptors"]
    if _has("rel_rg_std", "MW"):
        out["entropic_flex_size"] = out["rel_rg_std"] * np.log1p(np.maximum(out["MW"], 0.0))
    if _has("tmol_delta_hbond"):
        out["tmol_chameleonic_hbond_gain"] = out["tmol_delta_hbond"]
    if _has("tmol_lk_ball_membrane_boltz", "tmol_fa_lk_water_boltz"):
        out["tmol_solv_ratio"] = out["tmol_lk_ball_membrane_boltz"] / (
            np.abs(out["tmol_fa_lk_water_boltz"]) + 1.0
        )
    return out


class MacrocyclePermeabilityPredictor:
    """End-to-end multi-tier macrocycle permeability inference engine."""

    def __init__(
        self,
        tier: str = "tier2_flagship",
        model_dir: Optional[Union[str, Path]] = None,
        endpoint_type: str = "Log Peff",
        n_confs: int = 20,
        max_mmff_iters: int = 2000,
        timeout_s: float = 45.0,
        relax_steps: int = 50,
        qm_model_path: Optional[Union[str, Path]] = None,
        use_in_place_ik_for_tier3: bool = True,
    ) -> None:
        if tier not in VALID_TIERS:
            raise ValueError(f"Unknown tier {tier!r}; expected one of {VALID_TIERS}.")
        self.tier = tier
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.endpoint_type = endpoint_type
        self.n_confs = int(n_confs)
        self.max_mmff_iters = int(max_mmff_iters)
        self.timeout_s = float(timeout_s)
        self.relax_steps = int(relax_steps)
        self.qm_model_path = str(qm_model_path) if qm_model_path is not None else None
        self.use_in_place_ik_for_tier3 = bool(use_in_place_ik_for_tier3)
        self._bundle_cache: Dict[str, Any] = {}

    @classmethod
    def load(
        cls,
        model_dir: Union[str, Path],
        tier: Optional[str] = None,
        **kwargs: Any,
    ) -> "MacrocyclePermeabilityPredictor":
        """Load a fitted joblib or PyTorch ``.pt`` bundle from a model directory or file path."""
        p = Path(model_dir)
        if p.is_file():
            if p.suffix == ".pt":
                from .geo_gnn_3d import PhysRes3DGeoGNNBundle

                bundle = PhysRes3DGeoGNNBundle.load(p)
                inferred_tier = tier or "tier2_3d_flagship"
                obj = cls(tier=str(inferred_tier), model_dir=p.parent, **kwargs)
                obj._bundle_cache[str(inferred_tier)] = bundle
                return obj
            joblib = importlib.import_module("joblib")
            bundle = joblib.load(p)
            inferred_tier = tier or (bundle.get("tier") if isinstance(bundle, dict) else None) or p.stem
            obj = cls(tier=str(inferred_tier), model_dir=p.parent, **kwargs)
            obj._bundle_cache[str(inferred_tier)] = bundle
            return obj

        active_tier = tier or "tier2_flagship"
        obj = cls(tier=active_tier, model_dir=p, **kwargs)
        obj._load_bundle(active_tier)
        return obj

    def _load_bundle(self, tier: str) -> Optional[Any]:
        if self.model_dir is None:
            return None
        if tier in self._bundle_cache:
            return self._bundle_cache[tier]
        if tier == "tier2_3d_flagship":
            pt_path = self.model_dir / f"{tier}.pt"
            if pt_path.exists():
                from .geo_gnn_3d import PhysRes3DGeoGNNBundle

                bundle = PhysRes3DGeoGNNBundle.load(pt_path)
                self._bundle_cache[tier] = bundle
                return bundle
        bundle_path = self.model_dir / f"{tier}.joblib"
        if not bundle_path.exists():
            return None
        joblib = importlib.import_module("joblib")
        bundle = joblib.load(bundle_path)
        self._bundle_cache[tier] = bundle
        return bundle

    def featurize_smiles(
        self,
        smiles_list: Sequence[str],
        tier: Optional[str] = None,
        n_workers: int = 1,
        cache_dir: Optional[Union[str, Path]] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Compute all features required by ``tier`` for a list of SMILES."""
        active_tier = tier or self.tier
        if active_tier not in VALID_TIERS:
            raise ValueError(f"Unknown tier {active_tier!r}.")

        smis = [str(s) for s in smiles_list]
        mols = [Chem.MolFromSmiles(s) for s in smis]
        for s, m in zip(smis, mols):
            if m is None:
                raise ValueError(f"Invalid SMILES in featurize_smiles: {s!r}")

        inchikeys = [Chem.MolToInchiKey(m) for m in mols]

        # 1. Always compute Tier 0 2D + pH 7.4 (+ FPs for tiers that may use them)
        from .features_2d import featurize_dataframe_2d

        t0_start = time.perf_counter()
        include_fps = active_tier in ("tier0", "tier1", "tier2_flagship", "tier3_deep_ik")
        in_df = pd.DataFrame(
            {"smiles": smis, "endpoint_type": [self.endpoint_type] * len(smis)}
        )
        df_2d, _ = featurize_dataframe_2d(
            in_df,
            smiles_col="smiles",
            endpoint_col="endpoint_type",
            include_endpoint_indicator=True,
            include_fingerprints=include_fps,
        )
        t0_per_mol = (time.perf_counter() - t0_start) / max(1, len(smis))

        if active_tier in ("tier0", "tier05"):
            feat_df = df_2d.copy()
            feat_df.insert(0, "inchikey", inchikeys)
            feat_df.insert(0, "smiles", smis)
            aux_artifacts = {
                "smiles": smis,
                "inchikeys": inchikeys,
                "per_mol_latencies_s": [t0_per_mol] * len(smis),
            }
            return feat_df, aux_artifacts

        # 2. Compute 3D / OpenMM / tmol / QM / Slab / Tier 3 IK per molecule
        cfg: Dict[str, Any] = {
            "tier": active_tier,
            "n_confs": self.n_confs,
            "max_mmff_iters": self.max_mmff_iters,
            "timeout_s": self.timeout_s,
            "relax_steps": self.relax_steps,
            "qm_model_path": self.qm_model_path,
            "use_in_place_ik_for_tier3": self.use_in_place_ik_for_tier3,
            "cache_dir": str(cache_dir) if cache_dir is not None else None,
        }
        tasks = [(s, cfg) for s in smis]

        if int(n_workers) > 1 and len(tasks) > 1:
            with ProcessPoolExecutor(max_workers=int(n_workers)) as ex:
                worker_out = list(ex.map(_single_mol_worker, tasks))
        else:
            worker_out = [_single_mol_worker(t) for t in tasks]

        rows_3d = [w[0] for w in worker_out]
        lat_list = [w[1] for w in worker_out]
        latencies = [t0_per_mol + w[2] for w in worker_out]

        df_3d = pd.DataFrame(rows_3d)
        feat_df = pd.concat([df_2d.reset_index(drop=True), df_3d.reset_index(drop=True)], axis=1)
        feat_df = _add_interaction_features(feat_df)
        feat_df.insert(0, "inchikey", inchikeys)
        feat_df.insert(0, "smiles", smis)

        aux_artifacts: Dict[str, Any] = {
            "smiles": smis,
            "inchikeys": inchikeys,
            "per_mol_latencies_s": latencies,
        }
        if all("latent_water" in l for l in lat_list) and lat_list:
            lw = np.stack([l["latent_water"] for l in lat_list], axis=0)
            lm = np.stack([l["latent_membrane"] for l in lat_list], axis=0)
            ld = np.stack([l["latent_delta"] for l in lat_list], axis=0)
            aux_artifacts["latent_water"] = lw
            aux_artifacts["latent_membrane"] = lm
            aux_artifacts["latent_delta"] = ld
            aux_artifacts["qm_uniform"] = np.hstack([lw, lm, ld]).astype(np.float64)
        if all("surf_water" in l for l in lat_list) and lat_list:
            sw = np.stack([l["surf_water"] for l in lat_list], axis=0)
            sm = np.stack([l["surf_membrane"] for l in lat_list], axis=0)
            sd = np.stack([l["surf_delta"] for l in lat_list], axis=0)
            aux_artifacts["qm_surface"] = np.hstack([sw, sm, sd]).astype(np.float64)
        if all("geo_graph_3d" in l for l in lat_list) and lat_list:
            aux_artifacts["geo_graphs_3d"] = [l["geo_graph_3d"] for l in lat_list]
        return feat_df, aux_artifacts

    def _predict_from_bundle(
        self,
        bundle: Any,
        feat_df: pd.DataFrame,
        aux_artifacts: Dict[str, Any],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Dispatch prediction across fitted joblib or ``PhysRes3DGeoGNNBundle`` schemas."""
        if hasattr(bundle, "predict_batch") and "geo_graphs_3d" in aux_artifacts:
            pmf_bars = feat_df["pmf_barrier_kT40"].to_numpy(dtype=np.float64)
            return bundle.predict_batch(aux_artifacts["geo_graphs_3d"], pmf_bars)
        if callable(bundle) and not isinstance(bundle, dict):
            preds = np.asarray(bundle(feat_df), dtype=np.float64).ravel()
            return preds, np.full_like(preds, 0.25)

        if hasattr(bundle, "predict") and not isinstance(bundle, dict):
            cols = getattr(bundle, "feature_names_in_", None)
            X_in = feat_df.reindex(columns=list(cols), fill_value=0.0) if cols is not None else feat_df.select_dtypes(include=[np.number])
            preds = np.asarray(bundle.predict(X_in), dtype=np.float64).ravel()
            return preds, np.full_like(preds, 0.25)

        if isinstance(bundle, dict):
            if "predict_fn" in bundle and callable(bundle["predict_fn"]):
                preds = np.asarray(bundle["predict_fn"](feat_df, aux_artifacts), dtype=np.float64).ravel()
                return preds, np.full_like(preds, 0.25)

            work_df = feat_df
            # Lazily compute ChemBERTa CLS embeddings if any bundle component needs cb_cls_*
            if isinstance(bundle.get("components"), list):
                needs_cb = any(
                    any(str(c).startswith("cb_cls_") for c in comp.get("feature_cols", []))
                    for comp in bundle["components"]
                )
                if needs_cb and "cb_cls_0" not in work_df.columns:
                    cb_df = _compute_chemberta_cls_df(aux_artifacts["smiles"], work_df.index)
                    work_df = pd.concat([work_df, cb_df], axis=1)

                comp_preds: List[np.ndarray] = []
                for comp in bundle["components"]:
                    kind = comp["kind"]
                    if kind == "tabular":
                        cols = comp["feature_cols"]
                        X_c = work_df.reindex(columns=list(cols), fill_value=0.0).to_numpy(dtype=np.float64)
                        comp_preds.append(np.asarray(comp["estimator"].predict(X_c), dtype=np.float64).ravel())
                    elif kind == "distilled_tabular":
                        base_cols = comp["base_cols"]
                        X_base = work_df.reindex(columns=list(base_cols), fill_value=0.0).to_numpy(dtype=np.float64)
                        dist_parts = [
                            np.asarray(d_est.predict(X_base), dtype=np.float64).ravel()
                            for d_est in comp["distillers"].values()
                        ]
                        X_aug = np.column_stack([X_base] + dist_parts)
                        comp_preds.append(np.asarray(comp["estimator"].predict(X_aug), dtype=np.float64).ravel())
                    elif kind == "cosine_multikernel":
                        lat_key = comp["latent_key"]
                        if lat_key not in aux_artifacts:
                            raise KeyError(f"Missing {lat_key!r} latent array required by {comp.get('name')}.")
                        X_lat = aux_artifacts[lat_key]
                        n_eval = X_lat.shape[0]
                        n_tr = comp["z_trains"][0].shape[0]
                        K_ev = np.zeros((n_eval, n_tr), dtype=np.float64)
                        for (lo, hi, w), sc, Z_tr in zip(
                            comp["block_weights"], comp["scalers"], comp["z_trains"]
                        ):
                            blk = np.where(np.isfinite(X_lat[:, lo:hi]), X_lat[:, lo:hi], 0.0)
                            Z_ev = sc.transform(blk)
                            Z_ev /= np.maximum(np.linalg.norm(Z_ev, axis=1, keepdims=True), 1e-12)
                            K_ev += float(w) * (Z_ev @ Z_tr.T)
                        p_k = float(comp["y_mean"]) + np.asarray(
                            comp["estimator"].predict(K_ev), dtype=np.float64
                        ).ravel()
                        comp_preds.append(p_k)
                    else:
                        raise ValueError(f"Unknown component kind in bundle: {kind!r}")

                P = np.column_stack(comp_preds)  # (N, M)
                weights = np.asarray(bundle["weights"], dtype=np.float64)
                mean_pred = P @ weights
                std_pred = np.std(P, axis=1) if P.shape[1] > 1 else np.full_like(mean_pred, 0.25)
                return mean_pred, std_pred

            if isinstance(bundle.get("distiller_models"), dict):
                work_df = feat_df.copy()
                base_cols = bundle.get("distiller_input_cols")
                X_d = (
                    work_df.reindex(columns=list(base_cols), fill_value=0.0).to_numpy(dtype=np.float64)
                    if base_cols is not None
                    else work_df.drop(columns=[c for c in ("smiles", "inchikey") if c in work_df.columns]).to_numpy(dtype=np.float64)
                )
                for col_name, d_est in bundle["distiller_models"].items():
                    out_col = col_name if str(col_name).startswith("distilled_") else f"distilled_{col_name}"
                    work_df[out_col] = np.asarray(d_est.predict(X_d), dtype=np.float64).ravel()

            # Standard dictionary bundle with component models + optional weights
            models = bundle.get("models") or bundle.get("estimators")
            if isinstance(models, dict) and models:
                weights = bundle.get("weights")
                sub_preds: List[np.ndarray] = []
                w_list: List[float] = []
                for idx, (mname, mobj) in enumerate(models.items()):
                    mcols = None
                    if isinstance(bundle.get("feature_cols"), dict):
                        mcols = bundle["feature_cols"].get(mname)
                    elif isinstance(bundle.get("feature_cols"), (list, tuple)):
                        mcols = bundle["feature_cols"]
                    elif hasattr(mobj, "feature_names_in_"):
                        mcols = list(mobj.feature_names_in_)

                    if mcols is not None:
                        X_m = work_df.reindex(columns=list(mcols), fill_value=0.0).to_numpy(dtype=np.float64)
                    else:
                        X_m = work_df.drop(columns=[c for c in ("smiles", "inchikey") if c in work_df.columns]).to_numpy(dtype=np.float64)
                    p_m = np.asarray(mobj.predict(X_m), dtype=np.float64).ravel()
                    sub_preds.append(p_m)
                    if isinstance(weights, dict):
                        w_list.append(float(weights.get(mname, 1.0)))
                    elif isinstance(weights, (list, tuple, np.ndarray)) and idx < len(weights):
                        w_list.append(float(weights[idx]))
                    else:
                        w_list.append(1.0)
                P = np.vstack(sub_preds)
                w_arr = np.asarray(w_list, dtype=np.float64)
                w_arr = w_arr / max(float(np.sum(w_arr)), 1e-12)
                mean_pred = np.sum(P * w_arr[:, None], axis=0)
                std_pred = np.std(P, axis=0) if P.shape[0] > 1 else np.full_like(mean_pred, 0.25)
                return mean_pred, std_pred

            if "model" in bundle and hasattr(bundle["model"], "predict"):
                mobj = bundle["model"]
                mcols = bundle.get("feature_cols") or getattr(mobj, "feature_names_in_", None)
                X_m = (
                    work_df.reindex(columns=list(mcols), fill_value=0.0).to_numpy(dtype=np.float64)
                    if mcols is not None
                    else work_df.drop(columns=[c for c in ("smiles", "inchikey") if c in work_df.columns]).to_numpy(dtype=np.float64)
                )
                preds = np.asarray(mobj.predict(X_m), dtype=np.float64).ravel()
                return preds, np.full_like(preds, 0.25)

        raise TypeError(f"Unsupported joblib bundle schema for tier {self.tier!r}: {type(bundle)}")

    def predict(
        self,
        smiles_list: Sequence[str],
        n_workers: int = 1,
        cache_dir: Optional[Union[str, Path]] = None,
    ) -> List[PermeabilityPrediction]:
        """Predict membrane permeability, physics descriptors, and med-chem guidance."""
        if not smiles_list:
            return []

        feat_df, aux = self.featurize_smiles(
            smiles_list=smiles_list,
            tier=self.tier,
            n_workers=n_workers,
            cache_dir=cache_dir,
        )
        bundle = self._load_bundle(self.tier)
        if bundle is not None:
            preds, stds = self._predict_from_bundle(bundle, feat_df, aux)
        elif self.tier == "tier2_3d_flagship":
            from .geo_gnn_3d import zero_fit_imm1_gb_log_peff
            from .imm1_gb_physics import IMM1GBPhysicsResult

            preds = np.empty(len(feat_df), dtype=np.float64)
            stds = np.empty(len(feat_df), dtype=np.float64)
            for i in range(len(feat_df)):
                r = feat_df.iloc[i]
                stub = IMM1GBPhysicsResult(
                    pmf_barrier_kT40=float(r.get("pmf_barrier_kT40", 10.5)),
                    pmf_core_kT40=float(r.get("pmf_core_kT40", 10.5)),
                    pmf_interface_kT40=float(r.get("pmf_interface_kT40", 0.0)),
                    pmf_amph_trap_kT40=float(r.get("pmf_amph_trap_kT40", 0.0)),
                    hct_asym1_dG_kT40=float(r.get("hct_asym1_dG_kT40", -32.0)),
                    hct_p85_dG_kT40=float(r.get("hct_p85_dG_kT40", -32.0)),
                    hbd_q2B_max_min=float(r.get("hbd_q2B_max_min", 0.08)),
                    hbd_q2B_l2_min=float(r.get("hbd_q2B_l2_min", 0.08)),
                    hbd_q2B_sum_mem=float(r.get("hbd_q2B_sum_mem", 0.10)),
                    sasa_hbdH_mem=float(r.get("sasa_hbdH_mem", 10.0)),
                    a_min_perp_mem=float(r.get("a_min_perp_mem", 60.0)),
                )
                preds[i], stds[i] = zero_fit_imm1_gb_log_peff(stub)
        else:
            preds = np.empty(len(feat_df), dtype=np.float64)
            stds = np.empty(len(feat_df), dtype=np.float64)
            for i in range(len(feat_df)):
                preds[i], stds[i] = _heuristic_physics_score(feat_df.iloc[i].to_dict(), self.tier)

        out: List[PermeabilityPrediction] = []
        latencies = aux.get("per_mol_latencies_s", [0.0] * len(feat_df))
        for i in range(len(feat_df)):
            row_dict = feat_df.iloc[i].to_dict()
            kp = _extract_key_physics(row_dict)
            guidance = explain_design_guidance(kp)
            y_hat = float(preds[i])
            out.append(
                PermeabilityPrediction(
                    smiles=str(feat_df.iloc[i]["smiles"]),
                    inchikey=str(feat_df.iloc[i]["inchikey"]),
                    tier=self.tier,
                    predicted_log_peff=y_hat,
                    ensemble_std=float(stds[i]),
                    permeability_class=_classify_permeability(y_hat),
                    key_physics=kp,
                    design_guidance=guidance,
                    latency_s=float(latencies[i]),
                )
            )
        return out


def cascade_screen(
    smiles_list: Sequence[str],
    model_dir: Optional[Union[str, Path]] = None,
    tier0_top_k: int = 200,
    tier1_top_k: int = 50,
    tier2_top_k: int = 15,
    tier3_bro5_only: bool = True,
    n_workers: int = 4,
    cache_dir: Optional[Union[str, Path]] = None,
    n_confs: int = 20,
    max_mmff_iters: int = 2000,
    timeout_s: float = 45.0,
    relax_steps: int = 50,
) -> CascadeScreenResult:
    """Run progressive Tier 0 -> Tier 1 -> Tier 2 Flagship -> Tier 3 Deep IK funnel."""
    t_total0 = time.perf_counter()
    smis = [str(s) for s in smiles_list]
    if not smis:
        return CascadeScreenResult(
            input_count=0,
            stage_counts={},
            stage_timings_s={},
            stage_predictions={},
            final_predictions=[],
            survival_trace=[],
            total_time_s=0.0,
        )

    stage_counts: Dict[str, int] = {}
    stage_timings: Dict[str, float] = {}
    stage_preds: Dict[str, List[PermeabilityPrediction]] = {}
    trace: List[Dict[str, Any]] = []

    def _run_stage(tier_name: str, cand_smis: List[str], keep_k: int) -> List[PermeabilityPrediction]:
        t_s0 = time.perf_counter()
        predictor = MacrocyclePermeabilityPredictor(
            tier=tier_name,
            model_dir=model_dir,
            n_confs=int(n_confs),
            max_mmff_iters=int(max_mmff_iters),
            timeout_s=float(timeout_s),
            relax_steps=int(relax_steps),
        )
        preds = predictor.predict(cand_smis, n_workers=n_workers, cache_dir=cache_dir)
        preds_sorted = sorted(preds, key=lambda p: p.predicted_log_peff, reverse=True)
        dt = float(time.perf_counter() - t_s0)
        stage_counts[tier_name] = len(cand_smis)
        stage_timings[tier_name] = dt
        stage_preds[tier_name] = preds_sorted
        survivors = preds_sorted[: max(1, min(int(keep_k), len(preds_sorted)))]
        trace.append(
            {
                "tier": tier_name,
                "evaluated": len(cand_smis),
                "kept": len(survivors),
                "wall_time_s": dt,
                "top_predicted_log_peff": float(survivors[0].predicted_log_peff) if survivors else float("nan"),
            }
        )
        return survivors

    s0 = _run_stage("tier0", smis, tier0_top_k)
    s1 = _run_stage("tier1", [p.smiles for p in s0], tier1_top_k)
    s2 = _run_stage("tier2_flagship", [p.smiles for p in s1], tier2_top_k)

    # Stage 4: Tier 3 Deep IK on finalists (optionally bRo5-only adaptive routing)
    t3_start = time.perf_counter()
    s2_smis = [p.smiles for p in s2]
    if tier3_bro5_only:
        bro5_smis: List[str] = []
        ro5_passthrough: List[PermeabilityPrediction] = []
        for p in s2:
            mw = p.key_physics.get("mw", 0.0)
            if math.isfinite(mw) and mw > 500.0:
                bro5_smis.append(p.smiles)
            else:
                ro5_passthrough.append(
                    PermeabilityPrediction(
                        smiles=p.smiles,
                        inchikey=p.inchikey,
                        tier="tier3_deep_ik",
                        predicted_log_peff=p.predicted_log_peff,
                        ensemble_std=p.ensemble_std,
                        permeability_class=p.permeability_class,
                        key_physics=dict(p.key_physics),
                        design_guidance=list(p.design_guidance),
                        latency_s=0.0,
                    )
                )
        t3_preds = (
            MacrocyclePermeabilityPredictor(
                tier="tier3_deep_ik",
                model_dir=model_dir,
                n_confs=int(n_confs),
                max_mmff_iters=int(max_mmff_iters),
                timeout_s=float(timeout_s),
                relax_steps=int(relax_steps),
            ).predict(bro5_smis, n_workers=n_workers, cache_dir=cache_dir)
            if bro5_smis
            else []
        )
        final_preds = sorted(t3_preds + ro5_passthrough, key=lambda p: p.predicted_log_peff, reverse=True)
    else:
        t3_preds = MacrocyclePermeabilityPredictor(
            tier="tier3_deep_ik",
            model_dir=model_dir,
            n_confs=int(n_confs),
            max_mmff_iters=int(max_mmff_iters),
            timeout_s=float(timeout_s),
            relax_steps=int(relax_steps),
        ).predict(s2_smis, n_workers=n_workers, cache_dir=cache_dir)
        final_preds = sorted(t3_preds, key=lambda p: p.predicted_log_peff, reverse=True)

    t3_dt = float(time.perf_counter() - t3_start)
    stage_counts["tier3_deep_ik"] = len(s2_smis)
    stage_timings["tier3_deep_ik"] = t3_dt
    stage_preds["tier3_deep_ik"] = final_preds
    trace.append(
        {
            "tier": "tier3_deep_ik",
            "evaluated": len(s2_smis),
            "kept": len(final_preds),
            "wall_time_s": t3_dt,
            "top_predicted_log_peff": float(final_preds[0].predicted_log_peff) if final_preds else float("nan"),
        }
    )

    return CascadeScreenResult(
        input_count=len(smis),
        stage_counts=stage_counts,
        stage_timings_s=stage_timings,
        stage_predictions=stage_preds,
        final_predictions=final_preds,
        survival_trace=trace,
        total_time_s=float(time.perf_counter() - t_total0),
    )


__all__ = [
    "VALID_TIERS",
    "PermeabilityPrediction",
    "CascadeScreenResult",
    "explain_design_guidance",
    "MacrocyclePermeabilityPredictor",
    "cascade_screen",
]
