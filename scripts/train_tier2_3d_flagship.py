#!/usr/bin/env python3
"""Train and export a production ``tier2_3d_flagship.pt`` bundle
(``PhysRes_3D_GeoGNN_v2_SWA + IMM1-GB PMF``).

Fits a multi-seed SWA ``FastFactorized3DGNN`` predicting the shrunk residual
(``res_scale = 0.40``) over the winsorized OLS-calibrated zero-fit ``IMM1-GB PMF``
translocation barrier, using length-bucketed batching, censored Huber + pairwise
margin ranking loss, and optional ring-scaffold inverse frequency weighting.

Example:
    OMP_NUM_THREADS=1 .venv/bin/python scripts/train_tier2_3d_flagship.py \\
        --csv data/pampa_clean.csv \\
        --out models/tier2_3d_flagship.pt \\
        --seeds 0 1 --epochs 28 --swa-epochs 6
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from openmm_dock.permeability.conformers import generate_macrocycle_ensemble
from openmm_dock.permeability.geo_gnn_3d import (
    PhysRes3DGeoGNNBundle,
    _create_gnn_module,
    build_conformer_3d_graph_features,
)
from openmm_dock.permeability.imm1_gb_physics import compute_imm1_gb_pmf_ensemble


def _make_length_batches(indices: np.ndarray, n_atoms: np.ndarray, batch_size: int, rng: np.random.Generator) -> List[np.ndarray]:
    order = indices[np.argsort(n_atoms[indices])]
    batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    rng.shuffle(batches)
    return batches


def _collate(graphs: Sequence[Dict[str, np.ndarray]], idxs: np.ndarray, n_mean, n_std, cf_mean, cf_std, device):
    B = len(idxs)
    K = graphs[idxs[0]]["X_node"].shape[0]
    D = graphs[idxs[0]]["X_node"].shape[2]
    Dc = graphs[idxs[0]]["conf_feats"].shape[1]
    N_max = max(graphs[i]["X_node"].shape[1] for i in idxs)

    X = np.zeros((B, K, N_max, D), dtype=np.float32)
    C = np.zeros((B, K, N_max, 3), dtype=np.float32)
    am = np.zeros((B, N_max), dtype=bool)
    bm = np.zeros((B, N_max, N_max), dtype=np.uint8)
    t4 = np.zeros((B, N_max, N_max), dtype=np.uint8)
    cf = np.zeros((B, K, Dc), dtype=np.float32)
    cm = np.zeros((B, K), dtype=bool)
    for b, idx in enumerate(idxs):
        g = graphs[idx]
        na = g["X_node"].shape[1]
        X[b, :, :na, :] = np.clip((g["X_node"] - n_mean) / n_std, -6.0, 6.0)
        C[b, :, :na, :] = g["coords"]
        am[b, :na] = True
        bm[b, :na, :na] = g["bond_mat"]
        t4[b, :na, :na] = g["top_ge4"]
        cf[b] = np.clip((g["conf_feats"] - cf_mean) / cf_std, -6.0, 6.0)
        cm[b] = g["conf_mask"]
    return (
        torch.from_numpy(X).to(device),
        torch.from_numpy(C).to(device),
        torch.from_numpy(am).to(device),
        torch.from_numpy(bm).to(device),
        torch.from_numpy(t4).to(device),
        torch.from_numpy(cf).to(device),
        torch.from_numpy(cm).to(device),
    )


def train_flagship_bundle(
    graphs: List[Dict[str, np.ndarray]],
    pmf_barriers: np.ndarray,
    y_log_peff: np.ndarray,
    scaffolds: Optional[Sequence[str]] = None,
    seeds: Sequence[int] = (0, 1),
    epochs: int = 28,
    swa_epochs: int = 6,
    batch_size: int = 48,
    res_scale: float = 0.40,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-3,
    device: Optional[str] = None,
) -> PhysRes3DGeoGNNBundle:
    """Train a multi-seed SWA ``PhysRes3DGeoGNNBundle`` on pre-featurized 3D conformer graphs."""
    dev = torch.device(device if device is not None else ("mps" if torch.backends.mps.is_available() else "cpu"))
    N_mol = len(graphs)
    n_atoms = np.array([g["X_node"].shape[1] for g in graphs], dtype=np.int32)

    # Fit winsorized OLS physics anchor on -pmf_barrier_kT40
    raw_anc = -np.asarray(pmf_barriers, dtype=np.float64)
    anc_mu = float(np.mean(raw_anc))
    anc_sd = float(np.std(raw_anc)) + 1e-6
    z_anc = np.clip((raw_anc - anc_mu) / anc_sd, -3.5, 3.5)
    anc_slope, anc_intercept = [float(v) for v in np.polyfit(z_anc, y_log_peff, 1)]
    y_anc = anc_slope * z_anc + anc_intercept

    # Feature normalization stats
    all_nodes = np.concatenate([g["X_node"][g["conf_mask"]].reshape(-1, g["X_node"].shape[2]) for g in graphs], axis=0)
    n_mean = all_nodes.mean(axis=0).astype(np.float32)
    n_std = np.maximum(all_nodes.std(axis=0), 1e-3).astype(np.float32)
    all_cf = np.concatenate([g["conf_feats"][g["conf_mask"]] for g in graphs], axis=0)
    cf_mean = all_cf.mean(axis=0).astype(np.float32)
    cf_std = np.maximum(all_cf.std(axis=0), 1e-3).astype(np.float32)

    # Scaffold-inverse sample weights
    if scaffolds is not None:
        counts = Counter(scaffolds)
        sw = np.array([float(counts[s]) ** (-0.15) for s in scaffolds], dtype=np.float32)
        sw /= float(sw.mean()) + 1e-8
    else:
        sw = np.ones(N_mol, dtype=np.float32)

    is_floor = (y_log_peff <= -7.99).astype(np.float32)
    huber = nn.SmoothL1Loss(beta=0.5, reduction="none")
    arch_kwargs = {"d_node": 27, "d_conf": 7, "hidden": 64, "n_rbf": 6, "n_layers": 3, "dropout": 0.22}
    state_dicts: List[Dict[str, torch.Tensor]] = []

    for seed in seeds:
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        model = _create_gnn_module(**arch_kwargs).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        swa_acc: Optional[Dict[str, torch.Tensor]] = None
        swa_cnt = 0

        all_idx = np.arange(N_mol, dtype=np.int64)
        for ep in range(epochs):
            model.train()
            for b_idx in _make_length_batches(all_idx, n_atoms, batch_size, rng):
                xn, cr, am, bm, t4, cf, cm = _collate(graphs, b_idx, n_mean, n_std, cf_mean, cf_std, dev)
                y_b = torch.from_numpy(y_log_peff[b_idx].astype(np.float32)).to(dev)
                ya_b = torch.from_numpy(y_anc[b_idx].astype(np.float32)).to(dev)
                w_b = torch.from_numpy(sw[b_idx]).to(dev)
                fl_b = torch.from_numpy(is_floor[b_idx]).to(dev)

                pred = ya_b + res_scale * model(xn, cr, am, bm, t4, cf, cm)
                err = pred - y_b
                cens_mask = 1.0 - fl_b * (pred < y_b).float()
                loss_reg = (w_b * huber(err * cens_mask, torch.zeros_like(err))).mean()

                # Pairwise ranking margin loss
                dy = y_b.unsqueeze(1) - y_b.unsqueeze(0)
                dp = pred.unsqueeze(1) - pred.unsqueeze(0)
                valid_pair = dy > 0.25
                if valid_pair.any():
                    loss_rank = torch.nn.functional.softplus(-2.0 * (dp[valid_pair] - 0.15 * dy[valid_pair])).mean()
                else:
                    loss_rank = torch.tensor(0.0, device=dev)

                loss = loss_reg + 0.35 * loss_rank
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep >= max(0, epochs - swa_epochs):
                cur = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if swa_acc is None:
                    swa_acc = cur
                else:
                    for k in swa_acc:
                        swa_acc[k] += cur[k]
                swa_cnt += 1

        assert swa_acc is not None and swa_cnt > 0
        for k in swa_acc:
            swa_acc[k] /= float(swa_cnt)
        state_dicts.append(swa_acc)

    return PhysRes3DGeoGNNBundle(
        state_dicts=state_dicts,
        n_mean=n_mean,
        n_std=n_std,
        cf_mean=cf_mean,
        cf_std=cf_std,
        anchor_mu=anc_mu,
        anchor_sd=anc_sd,
        anchor_slope=anc_slope,
        anchor_intercept=anc_intercept,
        res_scale=res_scale,
        arch_kwargs=arch_kwargs,
        device=str(dev),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Train and export tier2_3d_flagship.pt bundle.")
    ap.add_argument("--csv", required=True, help="Input CSV with SMILES and Log Peff target column.")
    ap.add_argument("--smiles-col", default="smiles", help="SMILES column name.")
    ap.add_argument("--target-col", default="log_peff", help="Target Log Peff column name.")
    ap.add_argument("--scaffold-col", default=None, help="Optional scaffold column for inverse frequency weighting.")
    ap.add_argument("--n-confs", type=int, default=20, help="Conformers per molecule.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1], help="Random seeds for SWA ensemble.")
    ap.add_argument("--epochs", type=int, default=28, help="Training epochs per seed.")
    ap.add_argument("--swa-epochs", type=int, default=6, help="Final epochs averaged for SWA.")
    ap.add_argument("--out", required=True, help="Output .pt bundle path (e.g. models/tier2_3d_flagship.pt).")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    graphs: List[Dict[str, np.ndarray]] = []
    bars: List[float] = []
    targets: List[float] = []
    scafs: List[str] = []

    for idx, row in df.iterrows():
        smi = str(row[args.smiles_col])
        y_val = float(row[args.target_col])
        ens = generate_macrocycle_ensemble(smiles=smi, n_confs=args.n_confs, seed=42)
        imm1 = compute_imm1_gb_pmf_ensemble(
            mol=ens.mol,
            coords_A=ens.coords_A,
            energies_gas_kcal=ens.mmff_energies_vac,
            charges=ens.mmff_charges,
            kT_eff=4.0,
        )
        g = build_conformer_3d_graph_features(
            mol=ens.mol,
            coords_A=ens.coords_A,
            energies_mem=ens.mmff_energies_low_eps,
            energies_wat=ens.mmff_energies_high_eps,
            charges_per_conf=ens.mmff_charges,
            k_confs=4,
        )
        graphs.append(g)
        bars.append(imm1.pmf_barrier_kT40)
        targets.append(y_val)
        if args.scaffold_col and args.scaffold_col in df.columns:
            scafs.append(str(row[args.scaffold_col]))

    bundle = train_flagship_bundle(
        graphs=graphs,
        pmf_barriers=np.asarray(bars, dtype=np.float64),
        y_log_peff=np.asarray(targets, dtype=np.float64),
        scaffolds=scafs if scafs else None,
        seeds=args.seeds,
        epochs=args.epochs,
        swa_epochs=args.swa_epochs,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bundle.save(out_path)
    print(f"Saved tier2_3d_flagship bundle ({len(args.seeds)} SWA seeds, {len(graphs)} mols) -> {out_path}")


if __name__ == "__main__":
    main()
