"""
Rosetta ``beta2016`` / ``RosettaGenFF`` scoring wrappers built on :mod:`tmol`
for ``openmm_dock``.

Provides three integration layers matching ``openmm_dock``'s existing interfaces:

1. :class:`TmolScore` — subclasses :class:`~openmm_dock.scoring_function.BaseScoringFunction`
   for drop-in composition with :class:`~openmm_dock.scoring_function.OpenMMPhysicalScore`
   inside :class:`~openmm_dock.scoring_function.CompositeScoringFunction` (plus exact
   PyTorch autograd gradients via :meth:`TmolScore.score_with_grad` and batched
   scoring via :meth:`TmolScore.score_batch`).
2. :class:`TmolBatchRescorer` — post-docking GPU/Metal-batched rescoring and
   rank-fusion consensus sorting on ``List[DockingResult]``.
3. :class:`TmolProteinProteinScorer` & :func:`build_tmol_protein_protein_energy_fn` —
   drop-in ``(trans_A, quat_xyzw) -> energy`` callable for
   :class:`~openmm_dock.glowworm_swarm.GlowwormSwarmOptimizer` (sibling to
   :func:`~openmm_dock.lightdock_dfire_scoring.build_dfire_energy_fn`).

All ``tmol`` and ``torch`` imports are strictly lazy via :mod:`~openmm_dock.tmol_bridge`.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from rdkit import Chem
from scipy.spatial.transform import Rotation as ScipyRotation

from .core import MolecularSystem, PDBParser
from .scoring_function import BaseScoringFunction
from .tmol_bridge import (
    TmolPoseBridge,
    build_complex_bridge,
    build_protein_protein_bridge,
    require_tmol,
)

if TYPE_CHECKING:
    from .engine import DockingResult

logger = logging.getLogger(__name__)

PoseEnergyFn = Callable[[np.ndarray, np.ndarray], float]  # (trans_A, quat_xyzw) -> energy

_VALID_MODES = frozenset({"receptor", "interface", "complex"})

# Key Rosetta beta2016 terms propagated as SD/score tags during batch rescoring.
_REPORTED_BATCH_TERMS = (
    "fa_ljatr",
    "fa_ljrep",
    "fa_lk",
    "fa_elec",
    "hbond",
    "lk_ball",
    "lk_ball_iso",
    "lk_bridge",
    "dunbrack_rot",
    "gen_torsions",
)


class TmolScore(BaseScoringFunction):
    """Differentiable, batchable Rosetta ``beta2016`` / ``RosettaGenFF`` scorer.

    Modes
    -----
    - ``"receptor"``: Receptor-only internal energy. When ``subtract_reference``
      is ``True`` (the default for ``"receptor"``), returns
      ``E_rec(x_rec) - E_rec(x_rec_ref)`` so it composes cleanly with
      :class:`OpenMMPhysicalScore` inside :class:`CompositeScoringFunction`
      with zero double-counting (``openmm_dock`` evaluates zero receptor-receptor
      nonbonded energy) and zero absolute-offset swamping.
    - ``"interface"``: Inter-partner interaction energy computed via
      ``render_block_pair_scoring_module(ps, interaction_only=True)`` summed
      symmetrically across ``receptor_block_mask <-> ligand_block_mask``.
    - ``"complex"``: Whole-pose ``beta2016`` energy of the full ``PoseStack``.

    All coordinates are in **Angstroms** and returned energies are in **REU**
    (Rosetta Energy Units, calibrated ~kcal/mol; **lower is better**).
    """

    def __init__(
        self,
        bridge: TmolPoseBridge,
        mode: str = "receptor",
        weight: float = 1.0,
        subtract_reference: Optional[bool] = None,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(weight=weight)
        require_tmol()

        if mode not in _VALID_MODES:
            raise ValueError(f"Invalid mode {mode!r}; expected one of {sorted(_VALID_MODES)}.")
        if mode == "interface" and not bridge.has_ligand:
            raise ValueError(
                "TmolScore(mode='interface') requires a bridge containing ligand blocks."
            )

        self.bridge = bridge
        self.mode = mode
        self.subtract_reference = (
            (mode == "receptor") if subtract_reference is None else bool(subtract_reference)
        )
        self.name = name if name is not None else f"tmol_{mode}"

        ps = bridge.pose_stack
        sfxn = bridge.score_function
        self._score_type_names: List[str] = [st.name for st in sfxn.all_score_types()]

        # Pre-render B=1 scoring modules.
        self._whole_pose_mod = sfxn.render_whole_pose_scoring_module(ps)
        self._bp_inter_mod = (
            sfxn.render_block_pair_scoring_module(ps, interaction_only=True)
            if bridge.has_ligand
            else None
        )
        # Receptor-only scoring on a complex bridge uses full block-pair restricted to rec x rec.
        self._bp_full_mod = (
            sfxn.render_block_pair_scoring_module(ps, interaction_only=False)
            if (mode == "receptor" and bridge.has_ligand)
            else None
        )

        # Cache of batched PoseStacks + rendered modules keyed by (cache_kind, batch_size).
        self._batch_cache: Dict[Tuple[str, int], Tuple[Any, Any]] = {}

        # Reference energy on bridge's initial coordinates (for delta scoring).
        self._ref_energy: float = 0.0
        if self.subtract_reference:
            _, torch = require_tmol()
            with torch.no_grad():
                ref_val = self._eval_tensor_single(ps.coords)
            self._ref_energy = float(ref_val.item())

    def _eval_tensor_single(self, coords: Any) -> Any:
        """Evaluate scalar tensor energy for a ``[1, max_n_pose_atoms, 3]`` coordinate tensor."""
        if self.mode == "complex":
            return self._whole_pose_mod(coords)[0]
        if self.mode == "interface":
            bp_mat = self._bp_inter_mod(coords)  # [1, M, M], upper-triangular
            rec_m = self.bridge.receptor_block_mask
            lig_m = self.bridge.ligand_block_mask
            return bp_mat[0][rec_m][:, lig_m].sum() + bp_mat[0][lig_m][:, rec_m].sum()
        # mode == "receptor"
        if not self.bridge.has_ligand:
            return self._whole_pose_mod(coords)[0]
        bp_full = self._bp_full_mod(coords)
        rec_m = self.bridge.receptor_block_mask
        return bp_full[0][rec_m][:, rec_m].sum()

    def _get_batch_module(self, kind: str, batch_size: int) -> Any:
        """Return a rendered scoring module for ``batch_size`` copies of ``bridge.pose_stack``.

        Important: ``tmol``'s rendered modules are bound to the ``PoseStack``'s
        batch size (passing ``[B, N, 3]`` to a ``B=1`` module returns shape ``(1,)``),
        so we cache ``PoseStackBuilder.from_poses([ps] * B)`` + rendered module per ``B``.
        """
        if batch_size == 1:
            if kind == "whole":
                return self._whole_pose_mod
            if kind == "bp_inter":
                return self._bp_inter_mod
            if kind == "bp_full":
                return self._bp_full_mod

        key = (kind, batch_size)
        if key not in self._batch_cache:
            tmol, _ = require_tmol()
            ps_b = tmol.PoseStackBuilder.from_poses(
                [self.bridge.pose_stack] * batch_size, self.bridge.device
            )
            sfxn = self.bridge.score_function
            if kind == "whole":
                mod_b = sfxn.render_whole_pose_scoring_module(ps_b)
            elif kind == "bp_inter":
                mod_b = sfxn.render_block_pair_scoring_module(ps_b, interaction_only=True)
            elif kind == "bp_full":
                mod_b = sfxn.render_block_pair_scoring_module(ps_b, interaction_only=False)
            else:
                raise ValueError(f"Unknown batch module kind: {kind!r}")
            self._batch_cache[key] = (ps_b, mod_b)
        return self._batch_cache[key][1]

    def score(
        self,
        lig_coords: Optional[np.ndarray] = None,
        rec_coords: Optional[np.ndarray] = None,
    ) -> float:
        """Return scalar Rosetta energy (REU, lower is better) for a single pose."""
        _, torch = require_tmol()
        coords = self.bridge.make_coords_tensor(
            lig_coords=lig_coords, rec_coords=rec_coords, requires_grad=False
        )
        with torch.no_grad():
            val = float(self._eval_tensor_single(coords).item())
        return val - self._ref_energy

    def score_with_grad(
        self,
        lig_coords: Optional[np.ndarray] = None,
        rec_coords: Optional[np.ndarray] = None,
    ) -> Tuple[float, Optional[np.ndarray], Optional[np.ndarray]]:
        """Evaluate scalar score and exact PyTorch autograd coordinate gradients (REU/Å).

        Returns
        -------
        tuple of ``(energy, lig_grad, rec_grad)``
            - ``lig_grad``: ``(len(lig_coords), 3)`` float64 array (or ``None`` if
              ``lig_coords is None`` or the bridge has no mapped ligand atoms).
            - ``rec_grad``: ``(len(rec_coords), 3)`` float64 array (or ``None`` if
              ``rec_coords is None`` or the bridge has no mapped receptor atoms).
        """
        coords = self.bridge.make_coords_tensor(
            lig_coords=lig_coords, rec_coords=rec_coords, requires_grad=True
        )
        energy_t = self._eval_tensor_single(coords)
        energy_t.backward()

        grad_full = coords.grad[0].detach().cpu().numpy().astype(np.float64)

        lig_grad: Optional[np.ndarray] = None
        if lig_coords is not None and self.bridge._lig_src_np.size > 0:
            lig_arr = np.asarray(lig_coords)
            lig_grad = np.zeros((len(lig_arr), 3), dtype=np.float64)
            valid = self.bridge._lig_src_np < len(lig_arr)
            lig_grad[self.bridge._lig_src_np[valid]] = grad_full[self.bridge._lig_dst_np[valid]]

        rec_grad: Optional[np.ndarray] = None
        if rec_coords is not None and self.bridge._rec_src_np.size > 0:
            rec_arr = np.asarray(rec_coords)
            rec_grad = np.zeros((len(rec_arr), 3), dtype=np.float64)
            valid = self.bridge._rec_src_np < len(rec_arr)
            rec_grad[self.bridge._rec_src_np[valid]] = grad_full[self.bridge._rec_dst_np[valid]]

        return float(energy_t.item()) - self._ref_energy, lig_grad, rec_grad

    def breakdown(
        self,
        lig_coords: Optional[np.ndarray] = None,
        rec_coords: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Return per-term weighted Rosetta energies (``SCORE.TMOL.*``)."""
        _, torch = require_tmol()
        coords = self.bridge.make_coords_tensor(
            lig_coords=lig_coords, rec_coords=rec_coords, requires_grad=False
        )
        out: Dict[str, float] = {}
        with torch.no_grad():
            terms = self._whole_pose_mod(coords, sum_terms=False, apply_weights=True)[:, 0]
            total = float(terms.sum().item())
            out["SCORE.TMOL.TOTAL"] = total
            for name, val in zip(self._score_type_names, terms.detach().cpu().tolist()):
                if abs(val) > 1e-8:
                    out[f"SCORE.TMOL.{name.upper()}"] = float(val)
            if self._bp_inter_mod is not None:
                bp_mat = self._bp_inter_mod(coords)
                rec_m = self.bridge.receptor_block_mask
                lig_m = self.bridge.ligand_block_mask
                inter = float(
                    (bp_mat[0][rec_m][:, lig_m].sum() + bp_mat[0][lig_m][:, rec_m].sum()).item()
                )
                out["SCORE.TMOL.INTER"] = inter
        return out

    def score_batch(
        self,
        lig_coords_batch: Optional[np.ndarray] = None,
        rec_coords_batch: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Batch-evaluate Rosetta energies for ``B`` poses in parallel.

        Returns a 1D ``float64`` NumPy array of shape ``(B,)``.
        """
        _, torch = require_tmol()

        # Detect empty batch cleanly
        for arr in (lig_coords_batch, rec_coords_batch):
            if arr is not None:
                np_arr = np.asarray(arr)
                if np_arr.ndim == 3 and np_arr.shape[0] == 0:
                    return np.empty(0, dtype=np.float64)

        coords_b = self.bridge.make_batch_coords_tensor(
            lig_coords_batch=lig_coords_batch,
            rec_coords_batch=rec_coords_batch,
        )
        batch_size = int(coords_b.shape[0])

        with torch.no_grad():
            if self.mode == "complex":
                mod = self._get_batch_module("whole", batch_size)
                vals = mod(coords_b)
            elif self.mode == "interface":
                mod = self._get_batch_module("bp_inter", batch_size)
                bp_mat = mod(coords_b)  # [B, M, M]
                rec_m = self.bridge.receptor_block_mask
                lig_m = self.bridge.ligand_block_mask
                vals = (
                    bp_mat[:, rec_m, :][:, :, lig_m].sum(dim=(-2, -1))
                    + bp_mat[:, lig_m, :][:, :, rec_m].sum(dim=(-2, -1))
                )
            else:
                # mode == "receptor"
                if not self.bridge.has_ligand:
                    mod = self._get_batch_module("whole", batch_size)
                    vals = mod(coords_b)
                else:
                    mod = self._get_batch_module("bp_full", batch_size)
                    bp_mat = mod(coords_b)
                    rec_m = self.bridge.receptor_block_mask
                    vals = bp_mat[:, rec_m, :][:, :, rec_m].sum(dim=(-2, -1))

        out = vals.detach().cpu().numpy().astype(np.float64)
        if self.subtract_reference:
            out = out - self._ref_energy
        return out

    def _batch_whole_pose_terms(
        self,
        lig_coords_batch: Optional[np.ndarray] = None,
        rec_coords_batch: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Internal helper returning ``(totals[B], term_dict[name -> array[B]])`` in one pass."""
        _, torch = require_tmol()
        coords_b = self.bridge.make_batch_coords_tensor(
            lig_coords_batch=lig_coords_batch,
            rec_coords_batch=rec_coords_batch,
        )
        batch_size = int(coords_b.shape[0])
        mod = self._get_batch_module("whole", batch_size)
        with torch.no_grad():
            terms = mod(coords_b, sum_terms=False, apply_weights=True)  # [n_terms, B]
            totals = terms.sum(dim=0).detach().cpu().numpy().astype(np.float64)
            terms_np = terms.detach().cpu().numpy().astype(np.float64)
        term_dict = {
            name: terms_np[i]
            for i, name in enumerate(self._score_type_names)
        }
        return totals, term_dict


# ---------------------------------------------------------------------------
# Post-docking batch rescorer
# ---------------------------------------------------------------------------

class TmolBatchRescorer:
    """Batch-rescore ``List[DockingResult]`` poses using ``tmol`` ``beta2016`` / ``RosettaGenFF``.

    Annotates each result's ``scores`` dictionary and RDKit ``mol`` SD properties
    with ``SCORE.TMOL.TOTAL``, ``SCORE.TMOL.INTER`` (when ligand parameterization
    succeeds), and key per-term ``SCORE.TMOL.*`` components, without overwriting
    OpenMM's ``res.score`` or ``SCORE.*`` tags.
    """

    def __init__(
        self,
        receptor: Union[str, Path, MolecularSystem],
        ligand_template: Optional[Union[Chem.Mol, str, Path]] = None,
        device: Optional[str] = None,
        fallback_receptor_only: bool = True,
        res_name: str = "LIG",
        ligand_seed: int = 0,
        packer_seed: int = 0,
        strip_waters: bool = True,
    ) -> None:
        require_tmol()
        self.receptor = receptor
        self.ligand_template = ligand_template
        self.device = device
        self.fallback_receptor_only = fallback_receptor_only
        self.res_name = res_name
        self.ligand_seed = ligand_seed
        self.packer_seed = packer_seed
        self.strip_waters = strip_waters

        self.bridge: Optional[TmolPoseBridge] = None
        self.receptor_only_fallback: bool = False
        self._complex_scorer: Optional[TmolScore] = None
        self._inter_scorer: Optional[TmolScore] = None

        if ligand_template is not None:
            self._init_bridge(ligand_template)

    def _init_bridge(self, ligand: Union[Chem.Mol, str, Path]) -> None:
        try:
            self.bridge = build_complex_bridge(
                self.receptor,
                ligand=ligand,
                device=self.device,
                res_name=self.res_name,
                ligand_seed=self.ligand_seed,
                packer_seed=self.packer_seed,
                strip_waters=self.strip_waters,
            )
            self.receptor_only_fallback = False
        except Exception as exc:
            if not self.fallback_receptor_only:
                raise
            logger.warning(
                "tmol ligand parameterization failed (%s); falling back to receptor-only scoring.",
                exc,
            )
            self.bridge = build_complex_bridge(
                self.receptor,
                ligand=None,
                device=self.device,
                packer_seed=self.packer_seed,
                strip_waters=self.strip_waters,
            )
            self.receptor_only_fallback = True

        self._complex_scorer = TmolScore(
            self.bridge, mode="complex", subtract_reference=False
        )
        self._inter_scorer = (
            TmolScore(self.bridge, mode="interface", subtract_reference=False)
            if self.bridge.has_ligand
            else None
        )

    def rescore_results(
        self,
        results: List["DockingResult"],
        sort_by: str = "tmol_inter",
        consensus_weight: Optional[float] = None,
        rec_coords: Optional[np.ndarray] = None,
    ) -> List["DockingResult"]:
        """Batch-rescore ``results`` in-place and return them sorted per ``sort_by``.

        Parameters
        ----------
        results:
            List of :class:`~openmm_dock.engine.DockingResult` poses.
        sort_by:
            One of ``"tmol_inter"`` (default; falls back to ``"tmol_total"`` in
            receptor-only mode), ``"tmol_total"``, ``"openmm"``, or ``"consensus"``
            (rank fusion between OpenMM ``res.score`` and ``tmol`` score).
        consensus_weight:
            Weight on ``tmol`` rank in ``[0, 1]`` when ``sort_by == "consensus"``
            (default ``0.5``; ``0.0`` = pure OpenMM, ``1.0`` = pure ``tmol``).
        rec_coords:
            Optional receptor coordinates ``(N_rec, 3)`` or ``(B, N_rec, 3)`` in Å
            if pocket sidechains were moved relative to the reference receptor.
        """
        if not results:
            return []

        valid_sort = {"tmol_inter", "tmol_total", "openmm", "consensus"}
        if sort_by not in valid_sort:
            raise ValueError(f"Invalid sort_by {sort_by!r}; expected one of {sorted(valid_sort)}.")

        if self.bridge is None:
            self._init_bridge(results[0].mol)

        assert self._complex_scorer is not None

        lig_batch: Optional[np.ndarray] = None
        if not self.receptor_only_fallback:
            lig_batch = np.stack(
                [np.asarray(r.mol.GetConformer().GetPositions(), dtype=np.float64) for r in results],
                axis=0,
            )

        totals, term_dict = self._complex_scorer._batch_whole_pose_terms(
            lig_coords_batch=lig_batch,
            rec_coords_batch=rec_coords,
        )
        inters: Optional[np.ndarray] = None
        if self._inter_scorer is not None:
            inters = self._inter_scorer.score_batch(
                lig_coords_batch=lig_batch,
                rec_coords_batch=rec_coords,
            )

        for idx, res in enumerate(results):
            res.scores["SCORE.TMOL.TOTAL"] = float(totals[idx])
            res.mol.SetProp("SCORE.TMOL.TOTAL", f"{totals[idx]:.4f}")
            if inters is not None:
                res.scores["SCORE.TMOL.INTER"] = float(inters[idx])
                res.mol.SetProp("SCORE.TMOL.INTER", f"{inters[idx]:.4f}")
            for term_name in _REPORTED_BATCH_TERMS:
                if term_name in term_dict:
                    val = float(term_dict[term_name][idx])
                    tag = f"SCORE.TMOL.{term_name.upper()}"
                    res.scores[tag] = val
                    res.mol.SetProp(tag, f"{val:.4f}")

        effective_sort = sort_by
        if effective_sort == "tmol_inter" and inters is None:
            effective_sort = "tmol_total"

        if effective_sort == "openmm":
            return sorted(results, key=lambda r: r.score)
        if effective_sort == "tmol_inter":
            return sorted(results, key=lambda r: r.scores["SCORE.TMOL.INTER"])
        if effective_sort == "tmol_total":
            return sorted(results, key=lambda r: r.scores["SCORE.TMOL.TOTAL"])

        # Consensus rank fusion: lower combined rank is better.
        w = 0.5 if consensus_weight is None else float(consensus_weight)
        n = len(results)
        omm_scores = np.array([r.score for r in results], dtype=np.float64)
        tmol_key = "SCORE.TMOL.INTER" if inters is not None else "SCORE.TMOL.TOTAL"
        tmol_scores = np.array([r.scores[tmol_key] for r in results], dtype=np.float64)

        omm_ranks = np.empty(n, dtype=np.float64)
        omm_ranks[np.argsort(omm_scores, kind="mergesort")] = np.arange(n, dtype=np.float64)
        tmol_ranks = np.empty(n, dtype=np.float64)
        tmol_ranks[np.argsort(tmol_scores, kind="mergesort")] = np.arange(n, dtype=np.float64)

        fused_ranks = (1.0 - w) * omm_ranks + w * tmol_ranks
        for idx, res in enumerate(results):
            res.scores["SCORE.TMOL.CONSENSUS_RANK"] = float(fused_ranks[idx])
            res.mol.SetProp("SCORE.TMOL.CONSENSUS_RANK", f"{fused_ranks[idx]:.4f}")

        order = np.argsort(fused_ranks, kind="mergesort")
        return [results[int(i)] for i in order]


# ---------------------------------------------------------------------------
# Protein-protein docking scorer (GlowwormSwarmOptimizer drop-in)
# ---------------------------------------------------------------------------

class TmolProteinProteinScorer:
    """Rigid-body protein-protein Rosetta ``beta2016`` scorer for ``GlowwormSwarmOptimizer``.

    Follows the exact pose convention of
    :mod:`~openmm_dock.glowworm_swarm` and :mod:`~openmm_dock.lightdock_dfire_scoring`:
    the mobile partner's local coordinates are centered at its centroid, and each
    pose is specified by ``(trans_A, quat_xyzw)`` with
    ``world = ligand_local_coords @ R.T + trans_A``.
    """

    def __init__(
        self,
        receptor_pdb: Union[str, Path],
        ligand_pdb: Union[str, Path],
        mode: str = "interface",
        device: Optional[str] = None,
        strip_waters: bool = True,
    ) -> None:
        tmol, _ = require_tmol()
        self.bridge = build_protein_protein_bridge(
            receptor_pdb, ligand_pdb, device=device, strip_waters=strip_waters
        )
        self.scorer = TmolScore(
            self.bridge, mode=mode, subtract_reference=False
        )

        # Extract mobile partner's initial coordinates in original PDB atom order
        # (for GlowwormSwarmOptimizer compatibility) AND all tmol ligand-block
        # coordinates (including Rosetta-added hydrogens) centered on the SAME
        # native centroid so rigid-body moves never leave hydrogens behind.
        lig_path = Path(ligand_pdb)
        fmt = "cif" if lig_path.suffix.lower() in (".cif", ".mmcif") else "pdb"
        if fmt == "pdb":
            base_coords = PDBParser.parse(lig_path).coordinates
        else:
            raw_lig = tmol.atom_array_from_file(lig_path, format=fmt)
            raw_xyz = np.asarray(raw_lig.coord, dtype=np.float64)
            base_coords = raw_xyz[np.all(np.isfinite(raw_xyz), axis=1)]
        self.native_centroid: np.ndarray = base_coords.mean(axis=0)
        self.ligand_local_coords: np.ndarray = base_coords - self.native_centroid

        _, torch = require_tmol()
        lig_blocks = torch.nonzero(self.bridge.ligand_block_mask, as_tuple=True)[0].tolist()
        self._tmol_lig_coord_ids: List[int] = self.bridge.block_coord_indices(lig_blocks)
        self._tmol_lig_idx_t = torch.as_tensor(
            self._tmol_lig_coord_ids, dtype=torch.long, device=self.bridge.device
        )
        tmol_lig_xyz = (
            self.bridge.pose_stack.coords[0, self._tmol_lig_idx_t]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        self._tmol_lig_local: np.ndarray = tmol_lig_xyz - self.native_centroid

    def _make_rigid_coords_single(self, trans: np.ndarray, quat: np.ndarray) -> Any:
        _, torch = require_tmol()
        q = np.asarray(quat, dtype=np.float64)
        q_norm = float(np.linalg.norm(q))
        rot = np.eye(3, dtype=np.float64) if q_norm <= 0.0 else ScipyRotation.from_quat(q / q_norm).as_matrix()
        world_tmol = self._tmol_lig_local @ rot.T + np.asarray(trans, dtype=np.float64)
        coords = self.bridge.pose_stack.coords.detach().clone()
        coords[0, self._tmol_lig_idx_t] = torch.as_tensor(
            world_tmol, dtype=torch.float32, device=self.bridge.device
        )
        return coords

    def score_pose(self, trans: np.ndarray, quat: np.ndarray) -> float:
        """Score a single ``(trans_A, quat_xyzw)`` rigid-body pose (REU, lower is better)."""
        _, torch = require_tmol()
        coords = self._make_rigid_coords_single(trans, quat)
        with torch.no_grad():
            return float(self.scorer._eval_tensor_single(coords).item())

    def score_batch(self, translations: np.ndarray, quats: np.ndarray) -> np.ndarray:
        """Batch-score ``B`` rigid-body poses ``(translations[B,3], quats[B,4])`` -> ``(B,)``."""
        _, torch = require_tmol()
        trans_arr = np.asarray(translations, dtype=np.float64)
        quats_arr = np.asarray(quats, dtype=np.float64)
        if trans_arr.ndim != 2 or trans_arr.shape[1] != 3:
            raise ValueError(f"Expected translations shape (B, 3), got {trans_arr.shape}.")
        if quats_arr.ndim != 2 or quats_arr.shape[1] != 4 or len(quats_arr) != len(trans_arr):
            raise ValueError(f"Expected quats shape ({len(trans_arr)}, 4), got {quats_arr.shape}.")

        batch_size = len(trans_arr)
        if batch_size == 0:
            return np.empty(0, dtype=np.float64)

        norms = np.linalg.norm(quats_arr, axis=1, keepdims=True)
        safe_quats = np.where(
            norms > 0.0,
            quats_arr / np.where(norms > 0.0, norms, 1.0),
            np.array([0.0, 0.0, 0.0, 1.0]),
        )
        rots = ScipyRotation.from_quat(safe_quats).as_matrix()  # (B, 3, 3)
        world_batch = np.einsum("nj,bij->bni", self._tmol_lig_local, rots) + trans_arr[:, None, :]

        coords_b = self.bridge.pose_stack.coords.detach().repeat(batch_size, 1, 1).clone()
        coords_b[:, self._tmol_lig_idx_t, :] = torch.as_tensor(
            world_batch, dtype=torch.float32, device=self.bridge.device
        )

        with torch.no_grad():
            if self.scorer.mode == "interface":
                mod = self.scorer._get_batch_module("bp_inter", batch_size)
                bp_mat = mod(coords_b)
                rec_m = self.bridge.receptor_block_mask
                lig_m = self.bridge.ligand_block_mask
                vals = (
                    bp_mat[:, rec_m, :][:, :, lig_m].sum(dim=(-2, -1))
                    + bp_mat[:, lig_m, :][:, :, rec_m].sum(dim=(-2, -1))
                )
            elif self.scorer.mode == "complex":
                mod = self.scorer._get_batch_module("whole", batch_size)
                vals = mod(coords_b)
            else:
                mod = self.scorer._get_batch_module("bp_full", batch_size)
                bp_mat = mod(coords_b)
                rec_m = self.bridge.receptor_block_mask
                vals = bp_mat[:, rec_m, :][:, :, rec_m].sum(dim=(-2, -1))
        return vals.detach().cpu().numpy().astype(np.float64)


def build_tmol_protein_protein_energy_fn(
    receptor_pdb: Union[str, Path],
    ligand_pdb: Union[str, Path],
    mode: str = "interface",
    device: Optional[str] = None,
) -> Tuple[PoseEnergyFn, np.ndarray]:
    """Drop-in ``tmol`` sibling to :func:`~openmm_dock.lightdock_dfire_scoring.build_dfire_energy_fn`.

    Returns ``(energy_fn, ligand_local_coords)`` compatible with
    :class:`~openmm_dock.glowworm_swarm.GlowwormSwarmOptimizer`, where
    ``energy_fn(trans_A, quat_xyzw) -> float`` evaluates Rosetta ``beta2016``
    energy (lower is better).
    """
    scorer = TmolProteinProteinScorer(
        receptor_pdb=receptor_pdb,
        ligand_pdb=ligand_pdb,
        mode=mode,
        device=device,
    )
    return scorer.score_pose, scorer.ligand_local_coords
