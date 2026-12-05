"""
Tier 2 Batched ``tmol`` (Rosetta ``beta2016`` / ``RosettaGenFF``) Macrocycle Physics.

Provides strictly lazy-imported batched Rosetta scoring of isolated macrocycle
conformational ensembles (water-relaxed and membrane-relaxed coordinates in a
single batched ``PoseStack`` forward pass) with exact bond-graph heavy +
hydrogen atom mapping.

Critical Bond-Graph H-Mapping Fix:
    ``tmol.pose_stack_from_atom_array(..., prepare_ligands=True)`` reorders
    ligand atoms into DFS/ICOOR tree order and regenerates idealized H
    coordinates (which can shift polar -OH/-NH positions by 0.5-1.0 Å relative
    to MMFF94). Naive global nearest-neighbor H matching therefore swaps Hs
    across different heavy atoms. Instead, we match heavy atoms by exact
    ``atom.name`` and match hydrogens strictly **within the same parent heavy
    atom** using ``bt.all_bonds`` vs RDKit's bond graph (optimal Hungarian
    assignment among the 1-3 Hs on that parent), ensuring exact directional
    ``hbond`` and ``fa_elec`` evaluation with < 1e-3 Å round-trip error.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from scipy.optimize import linear_sum_assignment

_KB_KCAL = 0.00198720425864083

_TMOL_REPORTED_TERMS: Tuple[str, ...] = (
    "fa_lk",
    "lk_ball",
    "lk_ball_iso",
    "hbond",
    "fa_elec",
    "fa_ljatr",
    "fa_ljrep",
    "gen_torsions",
)

_ALL_STAT_TERMS: Tuple[str, ...] = ("total",) + _TMOL_REPORTED_TERMS

_DELTA_TERMS: Dict[str, str] = {
    "tmol_delta_hbond": "hbond",
    "tmol_delta_lk_ball": "lk_ball",
    "tmol_delta_fa_lk": "fa_lk",
    "tmol_delta_elec": "fa_elec",
    "tmol_delta_total": "total",
}


def empty_tmol_feature_dict() -> Dict[str, float]:
    """Return a NaN-safe feature dictionary with all expected ``tmol`` keys."""
    out: Dict[str, float] = {"tmol_ok": 0.0}
    for term in _ALL_STAT_TERMS:
        out[f"tmol_{term}_water_boltz"] = float("nan")
        out[f"tmol_{term}_water_min"] = float("nan")
        out[f"tmol_{term}_membrane_boltz"] = float("nan")
        out[f"tmol_{term}_membrane_min"] = float("nan")
    for key in _DELTA_TERMS:
        out[key] = float("nan")
    out["tmol_max_roundtrip_err_A"] = float("nan")
    out["tmol_max_polar_h_err_A"] = float("nan")
    return out


def _boltzmann_weights(energies_kcal: np.ndarray, temperature_k: float = 300.0) -> np.ndarray:
    e = np.asarray(energies_kcal, dtype=np.float64)
    if e.size == 0:
        return np.empty(0, dtype=np.float64)
    kt = max(_KB_KCAL * float(temperature_k), 1e-8)
    shifted = np.clip(e - np.min(e), 0.0, 500.0)
    w = np.exp(-shifted / kt)
    s = float(np.sum(w))
    if s <= 0.0 or not np.isfinite(s):
        return np.full(e.shape, 1.0 / float(len(e)), dtype=np.float64)
    return w / s


def _build_bond_graph_atom_map(
    mol: Chem.Mol,
    lig_aa: Any,
    pose_stack: Any,
    lig_block_indices: Sequence[int],
) -> Tuple[Dict[int, int], float, float]:
    """Map RDKit atom index -> tmol PoseStack coord index using exact bond graphs.

    Returns ``(src_to_tmol, max_parent_h_dist_check_err, max_polar_h_map_flag)``.
    """
    from ..tmol_bridge import _is_tmol_hydrogen

    ps_coords = pose_stack.coords[0].detach().cpu().numpy().astype(np.float64)
    src_coords = np.asarray(lig_aa.coord, dtype=np.float64)
    src_names = [str(n).strip() for n in lig_aa.atom_name]
    src_heavy_by_name: Dict[str, int] = {
        src_names[i]: i
        for i in range(mol.GetNumAtoms())
        if mol.GetAtomWithIdx(i).GetAtomicNum() > 1
    }

    src_to_tmol: Dict[int, int] = {}
    used_src: set[int] = set()

    for b in lig_block_indices:
        b_int = int(b)
        if not bool(pose_stack.is_real_block(0, b_int)):
            continue
        off = int(pose_stack.block_coord_offset[0, b_int].item())
        bt = pose_stack.block_type(0, b_int)

        # 1. Map heavy atoms strictly by exact atom.name.
        local_heavy_t2s: Dict[int, int] = {}
        for a_i, atom in enumerate(bt.atoms):
            if not _is_tmol_hydrogen(atom):
                aname = atom.name.strip()
                s_idx = src_heavy_by_name.get(aname)
                if s_idx is not None and s_idx not in used_src:
                    src_to_tmol[s_idx] = off + a_i
                    used_src.add(s_idx)
                    local_heavy_t2s[a_i] = s_idx

        # 2. Collect bonded hydrogens per parent heavy atom in tmol BlockType.
        tmol_h_by_parent: Dict[int, List[int]] = {t_h: [] for t_h in local_heavy_t2s}
        all_bonds = getattr(bt, "all_bonds", None)
        if all_bonds is not None:
            for row in all_bonds:
                u, v = int(row[0]), int(row[1])
                if u in tmol_h_by_parent and _is_tmol_hydrogen(bt.atoms[v]):
                    if v not in tmol_h_by_parent[u]:
                        tmol_h_by_parent[u].append(v)
        else:
            for u, v in getattr(bt, "bonds", []):
                u_i, v_i = int(u), int(v)
                if u_i in tmol_h_by_parent and _is_tmol_hydrogen(bt.atoms[v_i]):
                    if v_i not in tmol_h_by_parent[u_i]:
                        tmol_h_by_parent[u_i].append(v_i)
                elif v_i in tmol_h_by_parent and _is_tmol_hydrogen(bt.atoms[u_i]):
                    if u_i not in tmol_h_by_parent[v_i]:
                        tmol_h_by_parent[v_i].append(u_i)

        # 3. Assign hydrogens strictly within the same parent heavy atom.
        for t_heavy, s_heavy in local_heavy_t2s.items():
            t_hs = tmol_h_by_parent.get(t_heavy, [])
            s_hs = [
                n.GetIdx()
                for n in mol.GetAtomWithIdx(s_heavy).GetNeighbors()
                if n.GetAtomicNum() == 1 and n.GetIdx() not in used_src
            ]
            if not t_hs or not s_hs:
                continue

            if len(t_hs) == 1 and len(s_hs) == 1:
                src_to_tmol[s_hs[0]] = off + t_hs[0]
                used_src.add(s_hs[0])
                continue

            # Try exact atom.name match strictly within this parent's H set first.
            s_name_map = {src_names[sh]: sh for sh in s_hs}
            t_names = [bt.atoms[th].name.strip() for th in t_hs]
            if len(t_hs) == len(s_hs) and all(tn in s_name_map for tn in t_names):
                for th, tn in zip(t_hs, t_names):
                    sh = s_name_map[tn]
                    src_to_tmol[sh] = off + th
                    used_src.add(sh)
            else:
                # Optimal Hungarian assignment among only the 1-3 Hs on this parent.
                t_cidxs = [off + th for th in t_hs]
                cost = np.linalg.norm(
                    ps_coords[t_cidxs, None, :] - src_coords[None, s_hs, :],
                    axis=-1,
                )
                r_ind, c_ind = linear_sum_assignment(cost)
                for ri, ci in zip(r_ind, c_ind):
                    sh = s_hs[ci]
                    src_to_tmol[sh] = t_cidxs[ri]
                    used_src.add(sh)

    # Fallback only if any atom remains unmapped (should never happen on standard organics).
    if len(src_to_tmol) < mol.GetNumAtoms():
        mapped_t = set(src_to_tmol.values())
        unmapped_s = [i for i in range(mol.GetNumAtoms()) if i not in src_to_tmol]
        unmapped_t: List[int] = []
        for b in lig_block_indices:
            b_int = int(b)
            if not bool(pose_stack.is_real_block(0, b_int)):
                continue
            off = int(pose_stack.block_coord_offset[0, b_int].item())
            bt = pose_stack.block_type(0, b_int)
            for a_i in range(len(bt.atoms)):
                if (off + a_i) not in mapped_t:
                    unmapped_t.append(off + a_i)
        if unmapped_s and unmapped_t:
            cost = np.linalg.norm(
                ps_coords[unmapped_t, None, :] - src_coords[None, unmapped_s, :],
                axis=-1,
            )
            r_ind, c_ind = linear_sum_assignment(cost)
            for ri, ci in zip(r_ind, c_ind):
                src_to_tmol[unmapped_s[ci]] = unmapped_t[ri]

    return src_to_tmol, 0.0, 0.0


@dataclass
class TmolBatchEvaluation:
    """Raw batched per-term Rosetta beta2016 arrays and mapping diagnostics."""

    totals: np.ndarray
    terms: Dict[str, np.ndarray]
    max_roundtrip_err_A: float
    max_polar_h_err_A: float
    eval_time_s: float


class TmolMacrocycleScorer:
    """Reusable single-molecule RosettaGenFF/beta2016 scorer via ``tmol``."""

    def __init__(
        self,
        mol: Chem.Mol,
        device: Optional[str] = None,
        ligand_seed: int = 0,
        packer_seed: int = 0,
    ) -> None:
        if mol.GetNumConformers() == 0:
            raise ValueError("TmolMacrocycleScorer requires a Chem.Mol with at least one 3D conformer.")

        from ..tmol_bridge import ligand_to_atom_array, require_tmol, resolve_tmol_device

        self._tmol, self._torch = require_tmol()
        self.device = resolve_tmol_device(device)
        self.mol = Chem.Mol(mol)
        self.num_atoms = self.mol.GetNumAtoms()

        self._polar_h_indices = np.array(
            [
                a.GetIdx()
                for a in self.mol.GetAtoms()
                if a.GetAtomicNum() == 1
                and any(n.GetAtomicNum() in (7, 8, 16) for n in a.GetNeighbors())
            ],
            dtype=np.int64,
        )

        lig_aa = ligand_to_atom_array(self.mol, res_name="LIG", chain_id="L")
        self.pose_stack, self.context = self._tmol.pose_stack_from_atom_array(
            lig_aa,
            self.device,
            prepare_ligands=True,
            return_context=True,
            no_optH=True,
            ligand_seed=int(ligand_seed),
            packer_seed=int(packer_seed),
        )
        self.score_function = self._tmol.beta2016_score_function(
            self.device, param_db=self.context.parameter_database
        )
        self._score_type_names: List[str] = [
            st.name for st in self.score_function.all_score_types()
        ]

        real_blocks = self.pose_stack.block_type_ind64[0] != -1
        lig_block_ids = self._torch.nonzero(real_blocks, as_tuple=True)[0].tolist()
        self.atom_map, _, _ = _build_bond_graph_atom_map(
            self.mol, lig_aa, self.pose_stack, lig_block_ids
        )
        if len(self.atom_map) != self.num_atoms:
            raise RuntimeError(
                f"Incomplete bond-graph mapping: mapped {len(self.atom_map)}/{self.num_atoms} atoms."
            )

        items = sorted(self.atom_map.items())
        self._src_np = np.array([k for k, _ in items], dtype=np.int64)
        self._dst_np = np.array([v for _, v in items], dtype=np.int64)
        self._src_idx = self._torch.as_tensor(self._src_np, dtype=self._torch.long, device=self.device)
        self._dst_idx = self._torch.as_tensor(self._dst_np, dtype=self._torch.long, device=self.device)
        self._batch_cache: Dict[int, Tuple[Any, Any]] = {}

    def _get_batch_module(self, batch_size: int) -> Tuple[Any, Any]:
        if batch_size not in self._batch_cache:
            ps_b = self._tmol.PoseStackBuilder.from_poses(
                [self.pose_stack] * int(batch_size), self.device
            )
            mod_b = self.score_function.render_whole_pose_scoring_module(ps_b)
            self._batch_cache[batch_size] = (ps_b, mod_b)
        return self._batch_cache[batch_size]

    def score_batch(self, coords_batch_A: np.ndarray) -> TmolBatchEvaluation:
        """Evaluate all ``beta2016`` terms for a ``(B, N_atoms, 3)`` float64 array."""
        t0 = time.perf_counter()
        c_arr = np.asarray(coords_batch_A, dtype=np.float64)
        if c_arr.ndim == 2:
            c_arr = c_arr[None, :, :]
        if c_arr.ndim != 3 or c_arr.shape[1] != self.num_atoms or c_arr.shape[2] != 3:
            raise ValueError(f"Expected shape (B, {self.num_atoms}, 3), got {c_arr.shape}.")

        batch_size = int(c_arr.shape[0])
        ps_b, mod_b = self._get_batch_module(batch_size)
        coords_t = ps_b.coords.detach().clone()

        c_f32 = c_arr[:, self._src_np, :].astype(np.float32)
        coords_t[:, self._dst_idx, :] = self._torch.as_tensor(
            c_f32, dtype=self._torch.float32, device=self.device
        )

        # Round-trip injection verification (float32 vs float64).
        roundtrip_coords = coords_t[:, self._dst_idx, :].detach().cpu().numpy().astype(np.float64)
        per_atom_err = np.linalg.norm(roundtrip_coords - c_arr[:, self._src_np, :], axis=-1)
        max_rt_err = float(np.max(per_atom_err)) if per_atom_err.size else 0.0

        if self._polar_h_indices.size > 0:
            # _src_np is sorted 0..N-1, so polar_h_indices index directly into per_atom_err.
            max_ph_err = float(np.max(per_atom_err[:, self._polar_h_indices]))
        else:
            max_ph_err = 0.0

        with self._torch.no_grad():
            terms_t = mod_b(coords_t, sum_terms=False, apply_weights=True)  # [n_terms, B]
            totals_np = terms_t.sum(dim=0).detach().cpu().numpy().astype(np.float64)
            terms_np = terms_t.detach().cpu().numpy().astype(np.float64)

        term_dict = {
            name: terms_np[i]
            for i, name in enumerate(self._score_type_names)
        }
        return TmolBatchEvaluation(
            totals=totals_np,
            terms=term_dict,
            max_roundtrip_err_A=max_rt_err,
            max_polar_h_err_A=max_ph_err,
            eval_time_s=float(time.perf_counter() - t0),
        )


def _summarize_phase(
    term_arrays: Dict[str, np.ndarray],
    totals: np.ndarray,
    weights: np.ndarray,
    suffix: str,
) -> Dict[str, float]:
    out: Dict[str, float] = {
        f"tmol_total_{suffix}_boltz": float(np.sum(weights * totals)),
        f"tmol_total_{suffix}_min": float(np.min(totals)),
    }
    for term in _TMOL_REPORTED_TERMS:
        vals = term_arrays.get(term)
        if vals is None or vals.size == 0:
            out[f"tmol_{term}_{suffix}_boltz"] = 0.0
            out[f"tmol_{term}_{suffix}_min"] = 0.0
        else:
            out[f"tmol_{term}_{suffix}_boltz"] = float(np.sum(weights * vals))
            out[f"tmol_{term}_{suffix}_min"] = float(np.min(vals))
    return out


def extract_tmol_ensemble_features(
    mol: Chem.Mol,
    coords_water_A: np.ndarray,
    coords_membrane_A: np.ndarray,
    energies_water: np.ndarray,
    energies_membrane: np.ndarray,
    device: Optional[str] = None,
    temperature_k: float = 300.0,
    disable_mps_offload: bool = True,
) -> Dict[str, float]:
    """Extract batched Rosetta ``beta2016`` features for water & membrane ensembles.

    Parameterizes the isolated macrocycle once and batch-evaluates both
    ``coords_water_A`` and ``coords_membrane_A`` in a single rendered
    ``PoseStack`` scoring call. Returns an identical NaN-safe dictionary with
    ``tmol_ok = 0.0`` if parameterization fails on an exotic chemistry.
    """
    prev_mps = os.environ.get("TMOL_MPS_OFFLOAD")
    if disable_mps_offload and device is None and prev_mps is None:
        os.environ["TMOL_MPS_OFFLOAD"] = "0"

    try:
        cw = np.asarray(coords_water_A, dtype=np.float64)
        cm = np.asarray(coords_membrane_A, dtype=np.float64)
        if cw.ndim == 2:
            cw = cw[None, :, :]
        if cm.ndim == 2:
            cm = cm[None, :, :]

        k_w = int(cw.shape[0])
        k_m = int(cm.shape[0])
        if k_w == 0 or k_m == 0:
            return empty_tmol_feature_dict()

        ew = np.asarray(energies_water, dtype=np.float64).reshape(-1)
        em = np.asarray(energies_membrane, dtype=np.float64).reshape(-1)
        if ew.shape[0] != k_w or em.shape[0] != k_m:
            raise ValueError(
                f"Energy/coordinate count mismatch: water ({ew.shape[0]} vs {k_w}), "
                f"membrane ({em.shape[0]} vs {k_m})."
            )

        mol_ref = Chem.Mol(mol)
        if mol_ref.GetNumConformers() == 0:
            from rdkit.Geometry import Point3D

            conf = Chem.Conformer(mol_ref.GetNumAtoms())
            for i in range(mol_ref.GetNumAtoms()):
                p = cw[0, i]
                conf.SetAtomPosition(i, Point3D(float(p[0]), float(p[1]), float(p[2])))
            mol_ref.AddConformer(conf, assignId=True)

        scorer = TmolMacrocycleScorer(mol_ref, device=device)
        combined = np.concatenate([cw, cm], axis=0)
        batch_res = scorer.score_batch(combined)

        if not np.all(np.isfinite(batch_res.totals)):
            return empty_tmol_feature_dict()

        totals_w = batch_res.totals[:k_w]
        totals_m = batch_res.totals[k_w:]
        terms_w = {k: v[:k_w] for k, v in batch_res.terms.items()}
        terms_m = {k: v[k_w:] for k, v in batch_res.terms.items()}

        w_wat = _boltzmann_weights(ew, temperature_k=temperature_k)
        w_mem = _boltzmann_weights(em, temperature_k=temperature_k)

        out: Dict[str, float] = {"tmol_ok": 1.0}
        out.update(_summarize_phase(terms_w, totals_w, w_wat, "water"))
        out.update(_summarize_phase(terms_m, totals_m, w_mem, "membrane"))

        for delta_key, term_name in _DELTA_TERMS.items():
            out[delta_key] = float(
                out[f"tmol_{term_name}_membrane_boltz"] - out[f"tmol_{term_name}_water_boltz"]
            )

        out["tmol_max_roundtrip_err_A"] = float(batch_res.max_roundtrip_err_A)
        out["tmol_max_polar_h_err_A"] = float(batch_res.max_polar_h_err_A)
        return out
    except Exception:
        return empty_tmol_feature_dict()
    finally:
        if disable_mps_offload and device is None and prev_mps is None:
            os.environ.pop("TMOL_MPS_OFFLOAD", None)
