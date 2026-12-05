"""
Pocket sidechain repacking, local Cartesian/kinematic refinement, ``FastRelax``,
and alternating OpenMM <-> ``tmol`` induced-fit docking protocols.

All ``tmol``, ``torch``, and ``biotite`` imports are strictly lazy via
:mod:`~openmm_dock.tmol_bridge` so core ``openmm_dock`` remains lightweight
and importable without optional dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem

from .tmol_bridge import TmolPoseBridge, build_complex_bridge, require_tmol
from .tmol_scoring import TmolScore

if TYPE_CHECKING:
    from .engine import DockingEngine, DockingResult
    from .receptor_kinematics import ReceptorSideChainKinematics

_BACKBONE_HEAVY_NAMES = frozenset({"N", "CA", "C", "O", "OXT"})
_ALL_BACKBONE_NAMES = frozenset(
    {"N", "CA", "C", "O", "OXT", "H", "H1", "H2", "H3", "HA", "HA2", "HA3"}
)
_VALID_REFINE_MODES = frozenset({"repack", "repack_cart", "repack_kin"})


@dataclass
class TmolRefineResult:
    """Output container for ``tmol`` repacking and local minimization calls."""

    rec_coords: np.ndarray
    lig_coords: Optional[np.ndarray]
    score_before: float
    score_after: float
    repacked_residues: List[Tuple[str, int]]
    max_sc_displacement_A: float
    max_frozen_displacement_A: float
    pose_stack: Any = None


@dataclass
class InducedFitResult:
    """Output container for :class:`TmolInducedFitProtocol`."""

    docking_result: "DockingResult"
    rec_coords: np.ndarray
    cycle_history: List[Dict[str, float]]
    repacked_residues: List[Tuple[str, int]]


# ---------------------------------------------------------------------------
# Internal PoseStack, pocket-selection, and displacement helpers
# ---------------------------------------------------------------------------

def _make_conformer_samplers(bridge: TmolPoseBridge) -> List[Any]:
    """Build the three required ``tmol`` repacking conformer samplers.

    ``tmol.PackerPalette().default_conformer_samplers()`` only provides a
    ``FallbackSampler`` (zero rotamer sampling). Explicit Dunbrack + FixedAA +
    IncludeCurrent samplers are required for genuine sidechain repacking.
    """
    tmol, _ = require_tmol()
    return [
        tmol.pack.create_dunbrack_sampler_from_database(bridge.param_db, bridge.device),
        tmol.pack.FixedAAChiSampler(),
        tmol.pack.IncludeCurrentSampler(),
    ]


def _make_working_pose_stack(
    bridge: TmolPoseBridge,
    lig_coords: Optional[np.ndarray] = None,
    rec_coords: Optional[np.ndarray] = None,
    pose_stack: Any = None,
) -> Any:
    """Clone a ``PoseStack`` sharing topology and inject any updated coordinates."""
    _, torch = require_tmol()

    if pose_stack is not None:
        ps_work = pose_stack.clone_sharing_topology()
        if rec_coords is not None and bridge._rec_dst_idx is not None:
            rec_arr = np.asarray(rec_coords, dtype=np.float32)
            if rec_arr.ndim != 2 or rec_arr.shape[1] != 3:
                raise ValueError(f"Expected rec_coords shape (N, 3), got {rec_arr.shape}.")
            valid = bridge._rec_src_np < len(rec_arr)
            if np.all(valid):
                ps_work.coords[0, bridge._rec_dst_idx] = torch.as_tensor(
                    rec_arr[bridge._rec_src_np], dtype=torch.float32, device=bridge.device
                )
            else:
                src_sub = bridge._rec_src_np[valid]
                dst_sub = torch.as_tensor(
                    bridge._rec_dst_np[valid], dtype=torch.long, device=bridge.device
                )
                ps_work.coords[0, dst_sub] = torch.as_tensor(
                    rec_arr[src_sub], dtype=torch.float32, device=bridge.device
                )

        if lig_coords is not None and bridge._lig_dst_idx is not None:
            lig_arr = np.asarray(lig_coords, dtype=np.float32)
            if lig_arr.ndim != 2 or lig_arr.shape[1] != 3:
                raise ValueError(f"Expected lig_coords shape (N, 3), got {lig_arr.shape}.")
            valid = bridge._lig_src_np < len(lig_arr)
            if np.all(valid):
                ps_work.coords[0, bridge._lig_dst_idx] = torch.as_tensor(
                    lig_arr[bridge._lig_src_np], dtype=torch.float32, device=bridge.device
                )
            else:
                src_sub = bridge._lig_src_np[valid]
                dst_sub = torch.as_tensor(
                    bridge._lig_dst_np[valid], dtype=torch.long, device=bridge.device
                )
                ps_work.coords[0, dst_sub] = torch.as_tensor(
                    lig_arr[src_sub], dtype=torch.float32, device=bridge.device
                )
        return ps_work

    ps_work = bridge.pose_stack.clone_sharing_topology()
    if lig_coords is not None or rec_coords is not None:
        coords = bridge.make_coords_tensor(
            lig_coords=lig_coords, rec_coords=rec_coords, requires_grad=False
        )
        ps_work.coords.copy_(coords)
    return ps_work


def _select_pocket_blocks(
    bridge: TmolPoseBridge,
    ps_work: Any,
    pocket_residues: Optional[Sequence[Tuple[str, int]]] = None,
    pocket_radius: float = 5.0,
    lig_coords: Optional[np.ndarray] = None,
) -> Tuple[List[int], List[Tuple[str, int]]]:
    """Resolve pocket receptor block indices and their ``(chain, res_id)`` labels."""
    _, torch = require_tmol()
    rec_mask = bridge.receptor_block_mask

    if pocket_residues is not None:
        pocket_blocks = bridge.pocket_block_indices(residue_keys=pocket_residues)
    else:
        if bridge.has_ligand:
            lig_blocks = torch.nonzero(bridge.ligand_block_mask, as_tuple=True)[0].tolist()
            lig_coord_ids = bridge.block_coord_indices(lig_blocks)
            lig_xyz = ps_work.coords[0, lig_coord_ids]
        elif lig_coords is not None:
            lig_xyz = torch.as_tensor(
                np.asarray(lig_coords, dtype=np.float32), device=bridge.device
            )
        else:
            raise ValueError(
                "Pocket selection requires either pocket_residues, lig_coords, "
                "or a bridge containing ligand blocks."
            )

        if lig_xyz.numel() == 0:
            pocket_blocks = []
        else:
            pocket_blocks = []
            rec_blocks = torch.nonzero(rec_mask, as_tuple=True)[0].tolist()
            for b in rec_blocks:
                if not bool(ps_work.is_real_block(0, b)):
                    continue
                off = int(ps_work.block_coord_offset[0, b].item())
                n_at = len(ps_work.block_type(0, b).atoms)
                res_xyz = ps_work.coords[0, off : off + n_at]
                if float(torch.cdist(res_xyz, lig_xyz).min().item()) <= pocket_radius:
                    pocket_blocks.append(int(b))
            pocket_blocks.sort()

    residues: List[Tuple[str, int]] = [
        (
            str(ps_work.pdb_info.chain_labels[0, b]).strip(),
            int(ps_work.pdb_info.residue_labels[0, b]),
        )
        for b in pocket_blocks
    ]
    return pocket_blocks, residues


def _eval_whole_pose_score(sfxn: Any, ps: Any) -> float:
    """Evaluate total Rosetta ``beta2016`` score (REU) on a single-pose ``PoseStack``."""
    _, torch = require_tmol()
    score_mod = sfxn.render_whole_pose_scoring_module(ps)
    with torch.no_grad():
        return float(score_mod(ps.coords)[0].item())


def _extract_output_coords(
    bridge: TmolPoseBridge,
    ps_out: Any,
    rec_template: Optional[np.ndarray],
    lig_template: Optional[np.ndarray],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Extract float64 receptor and ligand coordinates (Å) from ``ps_out``."""
    if rec_template is not None:
        rec_out = bridge.extract_receptor_coords(ps_out, rec_template)
    else:
        n_rec = bridge.n_receptor_atoms
        if n_rec == 0 and bridge._rec_src_np.size > 0:
            n_rec = int(bridge._rec_src_np.max()) + 1
        base_rec = np.zeros((n_rec, 3), dtype=np.float64)
        rec_out = bridge.extract_receptor_coords(ps_out, base_rec)

    if lig_template is not None:
        lig_out: Optional[np.ndarray] = bridge.extract_ligand_coords(ps_out, lig_template)
    elif bridge.has_ligand:
        n_lig = bridge.n_ligand_atoms
        if n_lig == 0 and bridge._lig_src_np.size > 0:
            n_lig = int(bridge._lig_src_np.max()) + 1
        base_lig = np.zeros((n_lig, 3), dtype=np.float64)
        lig_out = bridge.extract_ligand_coords(ps_out, base_lig)
    else:
        lig_out = None

    return rec_out, lig_out


def _compute_block_displacements(
    ps_before: Any,
    ps_after: Any,
    pocket_blocks: Sequence[int],
    coord_mask: Any = None,
) -> Tuple[float, float]:
    """Compute ``(max_sc_displacement_A, max_frozen_displacement_A)`` between two ``PoseStack``s."""
    _, torch = require_tmol()
    with torch.no_grad():
        diff = (ps_after.coords[0] - ps_before.coords[0]).norm(dim=-1)
        real_atoms = ps_before.real_atoms[0]
        pocket_set = set(int(b) for b in pocket_blocks)

        max_sc = 0.0
        for b in pocket_set:
            if not bool(ps_before.is_real_block(0, b)):
                continue
            off = int(ps_before.block_coord_offset[0, b].item())
            bt = ps_before.block_type(0, b)
            for a_i, atom in enumerate(bt.atoms):
                if atom.name.strip() not in _ALL_BACKBONE_NAMES:
                    d = float(diff[off + a_i].item())
                    if d > max_sc:
                        max_sc = d

        if coord_mask is not None:
            frozen_mask = real_atoms & (~coord_mask[0])
            max_frozen = float(diff[frozen_mask].max().item()) if bool(frozen_mask.any().item()) else 0.0
            if not pocket_set and bool(coord_mask[0].any().item()):
                # If no receptor pocket sidechains were selected (e.g. ligand-only cart_min),
                # keep max_sc at 0.0 since no sidechains moved.
                max_sc = 0.0
            return max_sc, max_frozen

        max_frozen = 0.0
        for b in range(ps_before.max_n_blocks):
            if not bool(ps_before.is_real_block(0, b)):
                continue
            off = int(ps_before.block_coord_offset[0, b].item())
            bt = ps_before.block_type(0, b)
            if b not in pocket_set:
                block_max = float(diff[off : off + len(bt.atoms)].max().item())
                if block_max > max_frozen:
                    max_frozen = block_max
            else:
                for a_i, atom in enumerate(bt.atoms):
                    if atom.name.strip() in _BACKBONE_HEAVY_NAMES:
                        d = float(diff[off + a_i].item())
                        if d > max_frozen:
                            max_frozen = d
        return max_sc, max_frozen


def _update_mol_coords(mol: Chem.Mol, coords: np.ndarray) -> Chem.Mol:
    """Return a copy of ``mol`` with conformer positions updated from ``coords`` (Å)."""
    mol_copy = Chem.Mol(mol)
    conf = mol_copy.GetConformer()
    n_atoms = min(mol_copy.GetNumAtoms(), len(coords))
    for i in range(n_atoms):
        p = coords[i]
        conf.SetAtomPosition(i, (float(p[0]), float(p[1]), float(p[2])))
    return mol_copy


# ---------------------------------------------------------------------------
# TmolSideChainRepacker
# ---------------------------------------------------------------------------

class TmolSideChainRepacker:
    """Pocket-only Rosetta Dunbrack sidechain rotamer repacker built on ``tmol``.

    Repacks only the selected receptor pocket residues while holding non-pocket
    receptor residues, pocket backbones, and ligand atoms frozen.
    """

    def __init__(self, bridge: TmolPoseBridge) -> None:
        require_tmol()
        self.bridge = bridge
        self._samplers = _make_conformer_samplers(bridge)

    def repack(
        self,
        lig_coords: Optional[np.ndarray] = None,
        rec_coords: Optional[np.ndarray] = None,
        pocket_residues: Optional[List[Tuple[str, int]]] = None,
        pocket_radius: float = 5.0,
        seed: int = 42,
        pose_stack: Any = None,
    ) -> TmolRefineResult:
        """Repack pocket sidechains with Dunbrack rotamer sampling + simulated annealing.

        Parameters
        ----------
        lig_coords:
            Optional ligand coordinates ``(N_lig, 3)`` in Å.
        rec_coords:
            Optional receptor coordinates ``(N_rec, 3)`` in Å.
        pocket_residues:
            Optional explicit list of ``(chain_id, res_id)`` tuples to repack.
            When ``None``, selects all receptor residues within ``pocket_radius`` Å
            of the ligand.
        pocket_radius:
            Pocket selection radius in Å (used when ``pocket_residues is None``).
        seed:
            Random seed passed to ``tmol.pack_rotamers``.
        pose_stack:
            Optional starting ``PoseStack`` overriding ``self.bridge.pose_stack``.
        """
        tmol, torch = require_tmol()
        sfxn = self.bridge.score_function
        device = self.bridge.device

        ps_work = _make_working_pose_stack(
            self.bridge, lig_coords=lig_coords, rec_coords=rec_coords, pose_stack=pose_stack
        )
        pocket_blocks, repacked_residues = _select_pocket_blocks(
            self.bridge,
            ps_work,
            pocket_residues=pocket_residues,
            pocket_radius=pocket_radius,
            lig_coords=lig_coords,
        )
        score_before = _eval_whole_pose_score(sfxn, ps_work)

        if not pocket_blocks:
            rec_out, lig_out = _extract_output_coords(self.bridge, ps_work, rec_coords, lig_coords)
            return TmolRefineResult(
                rec_coords=rec_out,
                lig_coords=lig_out,
                score_before=score_before,
                score_after=score_before,
                repacked_residues=[],
                max_sc_displacement_A=0.0,
                max_frozen_displacement_A=0.0,
                pose_stack=ps_work,
            )

        palette = tmol.PackerPalette()
        task = tmol.PackerTask(ps_work, palette)
        task.restrict_to_repacking()
        for sampler in self._samplers:
            task.add_conformer_sampler(sampler)

        disable_mask = torch.ones(
            (ps_work.n_poses, ps_work.max_n_blocks), dtype=torch.bool, device=device
        )
        for b in pocket_blocks:
            disable_mask[0, b] = False
        task.disable_packing_by_block_mask(disable_mask)

        ps_packed = tmol.pack_rotamers(ps_work, sfxn, task, seed=seed)
        score_after = _eval_whole_pose_score(sfxn, ps_packed)
        max_sc, max_frozen = _compute_block_displacements(ps_work, ps_packed, pocket_blocks)
        rec_out, lig_out = _extract_output_coords(self.bridge, ps_packed, rec_coords, lig_coords)

        return TmolRefineResult(
            rec_coords=rec_out,
            lig_coords=lig_out,
            score_before=score_before,
            score_after=score_after,
            repacked_residues=repacked_residues,
            max_sc_displacement_A=max_sc,
            max_frozen_displacement_A=max_frozen,
            pose_stack=ps_packed,
        )

    def repack_pocket(
        self,
        lig_coords: Optional[np.ndarray] = None,
        rec_coords: Optional[np.ndarray] = None,
        pocket_residues: Optional[List[Tuple[str, int]]] = None,
        radius_A: float = 5.0,
        seed: int = 42,
        pose_stack: Any = None,
    ) -> TmolRefineResult:
        """Alias for :meth:`repack` accepting ``radius_A``."""
        return self.repack(
            lig_coords=lig_coords,
            rec_coords=rec_coords,
            pocket_residues=pocket_residues,
            pocket_radius=radius_A,
            seed=seed,
            pose_stack=pose_stack,
        )

    def repack_for_kinematics(
        self,
        rec_kin: "ReceptorSideChainKinematics",
        lig_coords: Optional[np.ndarray] = None,
        rec_coords: Optional[np.ndarray] = None,
        seed: int = 42,
    ) -> TmolRefineResult:
        """Repack the exact active-site residues configured on ``rec_kin``."""
        pocket_residues = [(r.chain_id, int(r.res_num)) for r in rec_kin.flex_residues]
        effective_rec = rec_kin.base_coords if rec_coords is None else rec_coords
        return self.repack(
            lig_coords=lig_coords,
            rec_coords=effective_rec,
            pocket_residues=pocket_residues,
            seed=seed,
        )


# ---------------------------------------------------------------------------
# TmolRefiner
# ---------------------------------------------------------------------------

class TmolRefiner:
    """Local Cartesian minimization, torsion-space minimization, and ``FastRelax`` via ``tmol``."""

    def __init__(self, bridge: TmolPoseBridge) -> None:
        require_tmol()
        self.bridge = bridge
        self._samplers = _make_conformer_samplers(bridge)

    def _build_coord_mask(
        self,
        ps_work: Any,
        pocket_blocks: Sequence[int],
        move_ligand: bool,
        move_pocket_sidechains: bool,
    ) -> Any:
        _, torch = require_tmol()
        coord_mask = torch.zeros(
            (ps_work.n_poses, ps_work.max_n_pose_atoms),
            dtype=torch.bool,
            device=self.bridge.device,
        )
        if move_pocket_sidechains:
            for b in pocket_blocks:
                if not bool(ps_work.is_real_block(0, b)):
                    continue
                off = int(ps_work.block_coord_offset[0, b].item())
                bt = ps_work.block_type(0, b)
                for a_i, atom in enumerate(bt.atoms):
                    if atom.name.strip() not in _BACKBONE_HEAVY_NAMES:
                        coord_mask[0, off + a_i] = True

        if move_ligand and self.bridge.has_ligand:
            lig_blocks = torch.nonzero(self.bridge.ligand_block_mask, as_tuple=True)[0].tolist()
            for b in lig_blocks:
                if not bool(ps_work.is_real_block(0, b)):
                    continue
                off = int(ps_work.block_coord_offset[0, b].item())
                n_at = len(ps_work.block_type(0, b).atoms)
                coord_mask[0, off : off + n_at] = True

        return coord_mask

    def minimize_cartesian(
        self,
        lig_coords: Optional[np.ndarray] = None,
        rec_coords: Optional[np.ndarray] = None,
        pocket_residues: Optional[List[Tuple[str, int]]] = None,
        pocket_radius: float = 5.0,
        move_ligand: bool = True,
        move_pocket_sidechains: bool = True,
        max_iter: int = 50,
        pose_stack: Any = None,
        pocket_radius_A: Optional[float] = None,
    ) -> TmolRefineResult:
        """Run masked Cartesian L-BFGS minimization via ``tmol.run_cart_min``."""
        tmol, _ = require_tmol()
        sfxn = self.bridge.score_function
        radius = pocket_radius if pocket_radius_A is None else float(pocket_radius_A)

        ps_work = _make_working_pose_stack(
            self.bridge, lig_coords=lig_coords, rec_coords=rec_coords, pose_stack=pose_stack
        )
        pocket_blocks, repacked_residues = _select_pocket_blocks(
            self.bridge,
            ps_work,
            pocket_residues=pocket_residues,
            pocket_radius=radius,
            lig_coords=lig_coords,
        )
        coord_mask = self._build_coord_mask(
            ps_work,
            pocket_blocks,
            move_ligand=move_ligand,
            move_pocket_sidechains=move_pocket_sidechains,
        )
        score_before = _eval_whole_pose_score(sfxn, ps_work)

        if not bool(coord_mask.any().item()):
            rec_out, lig_out = _extract_output_coords(self.bridge, ps_work, rec_coords, lig_coords)
            return TmolRefineResult(
                rec_coords=rec_out,
                lig_coords=lig_out,
                score_before=score_before,
                score_after=score_before,
                repacked_residues=repacked_residues if move_pocket_sidechains else [],
                max_sc_displacement_A=0.0,
                max_frozen_displacement_A=0.0,
                pose_stack=ps_work,
            )

        ps_min = tmol.run_cart_min(
            ps_work,
            sfxn,
            coord_mask=coord_mask,
            optimizer_kwargs={"max_iter": int(max_iter)},
        )
        score_after = _eval_whole_pose_score(sfxn, ps_min)
        max_sc, max_frozen = _compute_block_displacements(
            ps_work, ps_min, pocket_blocks if move_pocket_sidechains else [], coord_mask=coord_mask
        )
        rec_out, lig_out = _extract_output_coords(self.bridge, ps_min, rec_coords, lig_coords)

        return TmolRefineResult(
            rec_coords=rec_out,
            lig_coords=lig_out,
            score_before=score_before,
            score_after=score_after,
            repacked_residues=repacked_residues if move_pocket_sidechains else [],
            max_sc_displacement_A=max_sc,
            max_frozen_displacement_A=max_frozen,
            pose_stack=ps_min,
        )

    def minimize_torsions(
        self,
        lig_coords: Optional[np.ndarray] = None,
        rec_coords: Optional[np.ndarray] = None,
        pocket_residues: Optional[List[Tuple[str, int]]] = None,
        pocket_radius: float = 5.0,
        max_iter: int = 50,
        pose_stack: Any = None,
        pocket_radius_A: Optional[float] = None,
    ) -> TmolRefineResult:
        """Run internal-coordinate (chi-torsion) minimization via ``tmol.run_kin_min``."""
        tmol, torch = require_tmol()
        sfxn = self.bridge.score_function
        radius = pocket_radius if pocket_radius_A is None else float(pocket_radius_A)

        ps_work = _make_working_pose_stack(
            self.bridge, lig_coords=lig_coords, rec_coords=rec_coords, pose_stack=pose_stack
        )
        pocket_blocks, repacked_residues = _select_pocket_blocks(
            self.bridge,
            ps_work,
            pocket_residues=pocket_residues,
            pocket_radius=radius,
            lig_coords=lig_coords,
        )
        score_before = _eval_whole_pose_score(sfxn, ps_work)

        if not pocket_blocks:
            rec_out, lig_out = _extract_output_coords(self.bridge, ps_work, rec_coords, lig_coords)
            return TmolRefineResult(
                rec_coords=rec_out,
                lig_coords=lig_out,
                score_before=score_before,
                score_after=score_before,
                repacked_residues=[],
                max_sc_displacement_A=0.0,
                max_frozen_displacement_A=0.0,
                pose_stack=ps_work,
            )

        ff = tmol.FoldForest.reasonable_fold_forest(ps_work)
        mm = tmol.MoveMap.from_pose_stack(ps_work)
        mm.set_move_all_sc_tors_for_blocks(
            0, torch.tensor(pocket_blocks, dtype=torch.long, device=self.bridge.device), True
        )
        ps_min = tmol.run_kin_min(
            ps_work,
            sfxn,
            ff,
            mm,
            optimizer_kwargs={"max_iter": int(max_iter)},
        )
        score_after = _eval_whole_pose_score(sfxn, ps_min)
        max_sc, max_frozen = _compute_block_displacements(ps_work, ps_min, pocket_blocks)
        rec_out, lig_out = _extract_output_coords(self.bridge, ps_min, rec_coords, lig_coords)

        return TmolRefineResult(
            rec_coords=rec_out,
            lig_coords=lig_out,
            score_before=score_before,
            score_after=score_after,
            repacked_residues=repacked_residues,
            max_sc_displacement_A=max_sc,
            max_frozen_displacement_A=max_frozen,
            pose_stack=ps_min,
        )

    def fast_relax(
        self,
        lig_coords: Optional[np.ndarray] = None,
        rec_coords: Optional[np.ndarray] = None,
        pocket_residues: Optional[List[Tuple[str, int]]] = None,
        pocket_radius: float = 5.0,
        num_repeats: int = 1,
        move_ligand: bool = True,
        pose_stack: Any = None,
        pocket_radius_A: Optional[float] = None,
    ) -> TmolRefineResult:
        """Run pocket-masked ``tmol.fast_relax`` (ramped repacking + Cartesian minimization)."""
        tmol, torch = require_tmol()
        sfxn = self.bridge.score_function
        device = self.bridge.device
        radius = pocket_radius if pocket_radius_A is None else float(pocket_radius_A)

        ps_work = _make_working_pose_stack(
            self.bridge, lig_coords=lig_coords, rec_coords=rec_coords, pose_stack=pose_stack
        )
        pocket_blocks, repacked_residues = _select_pocket_blocks(
            self.bridge,
            ps_work,
            pocket_residues=pocket_residues,
            pocket_radius=radius,
            lig_coords=lig_coords,
        )
        coord_mask = self._build_coord_mask(
            ps_work,
            pocket_blocks,
            move_ligand=move_ligand,
            move_pocket_sidechains=True,
        )
        score_before = _eval_whole_pose_score(sfxn, ps_work)

        if not pocket_blocks and not bool(coord_mask.any().item()):
            rec_out, lig_out = _extract_output_coords(self.bridge, ps_work, rec_coords, lig_coords)
            return TmolRefineResult(
                rec_coords=rec_out,
                lig_coords=lig_out,
                score_before=score_before,
                score_after=score_before,
                repacked_residues=[],
                max_sc_displacement_A=0.0,
                max_frozen_displacement_A=0.0,
                pose_stack=ps_work,
            )

        disable_mask = torch.ones(
            (ps_work.n_poses, ps_work.max_n_blocks), dtype=torch.bool, device=device
        )
        for b in pocket_blocks:
            disable_mask[0, b] = False

        samplers = self._samplers

        def pocket_only_op(task: Any) -> None:
            task.restrict_to_repacking()
            for sampler in samplers:
                task.add_conformer_sampler(sampler)
            task.disable_packing_by_block_mask(disable_mask)

        ps_relaxed = tmol.fast_relax(
            ps_work,
            sfxn,
            minimizer=tmol.CartesianRelaxMinimizer(tmol.CartesianMoveMap(coord_mask)),
            task_operations=[pocket_only_op],
            num_repeats=int(num_repeats),
        )
        score_after = _eval_whole_pose_score(sfxn, ps_relaxed)
        max_sc, max_frozen = _compute_block_displacements(
            ps_work, ps_relaxed, pocket_blocks, coord_mask=coord_mask
        )
        rec_out, lig_out = _extract_output_coords(self.bridge, ps_relaxed, rec_coords, lig_coords)

        return TmolRefineResult(
            rec_coords=rec_out,
            lig_coords=lig_out,
            score_before=score_before,
            score_after=score_after,
            repacked_residues=repacked_residues,
            max_sc_displacement_A=max_sc,
            max_frozen_displacement_A=max_frozen,
            pose_stack=ps_relaxed,
        )


# ---------------------------------------------------------------------------
# TmolInducedFitProtocol (Alternating OpenMM <-> tmol loop)
# ---------------------------------------------------------------------------

class TmolInducedFitProtocol:
    """Alternating induced-fit docking protocol coupling OpenMM and ``tmol``.

    Each cycle executes:
    1. OpenMM local ligand minimization (``engine.minimize``) against the
       current receptor coordinates.
    2. ``tmol`` pocket sidechain repacking (:class:`TmolSideChainRepacker`),
       optionally followed by Cartesian (``refine_mode="repack_cart"``) or
       kinematic torsion (``refine_mode="repack_kin"``) minimization.
    3. OpenMM ligand re-minimization and scoring against the updated pocket
       receptor coordinates, recording per-cycle OpenMM and ``tmol`` metrics.

    The caller's ``engine.receptor.coordinates`` (and internal grid cache) are
    saved before the loop and restored in a ``finally:`` block so the engine
    is never silently mutated.
    """

    def __init__(
        self,
        engine: "DockingEngine",
        bridge: Optional[TmolPoseBridge] = None,
        pocket_radius: float = 5.0,
        device: Optional[str] = None,
        *,
        pocket_radius_A: Optional[float] = None,
        n_cycles: Optional[int] = None,
    ) -> None:
        require_tmol()
        self.engine = engine
        self.bridge = bridge
        self.pocket_radius = (
            float(pocket_radius) if pocket_radius_A is None else float(pocket_radius_A)
        )
        self.device = device
        self._default_n_cycles = 2 if n_cycles is None else int(n_cycles)

    def run(
        self,
        ligand_mol: Chem.Mol,
        n_cycles: Optional[int] = None,
        refine_mode: str = "repack",
        max_min_steps: int = 500,
        seed: int = 42,
    ) -> InducedFitResult:
        """Run the alternating OpenMM <-> ``tmol`` induced-fit refinement loop."""
        if refine_mode not in _VALID_REFINE_MODES:
            raise ValueError(
                f"Invalid refine_mode {refine_mode!r}; expected one of {sorted(_VALID_REFINE_MODES)}."
            )

        cycles = self._default_n_cycles if n_cycles is None else int(n_cycles)
        if cycles < 0:
            raise ValueError(f"n_cycles must be >= 0, got {cycles}.")

        bridge = self.bridge
        if bridge is None:
            receptor_src = (
                self.engine.receptor_path
                if self.engine.receptor_path.exists()
                else self.engine.receptor
            )
            bridge = build_complex_bridge(
                receptor_src,
                ligand=ligand_mol,
                device=self.device,
            )

        repacker = TmolSideChainRepacker(bridge)
        refiner = TmolRefiner(bridge) if refine_mode != "repack" else None
        tmol_complex_scorer = TmolScore(bridge, mode="complex", subtract_reference=False)
        tmol_inter_scorer = (
            TmolScore(bridge, mode="interface", subtract_reference=False)
            if bridge.has_ligand
            else None
        )

        orig_rec_coords = self.engine.receptor.coordinates.copy()
        orig_grid_cache = getattr(self.engine, "_grid_cache", None)

        working_rec_coords = orig_rec_coords.copy()
        working_pose_stack = bridge.pose_stack.clone_sharing_topology()
        working_mol = Chem.Mol(ligand_mol)
        cycle_history: List[Dict[str, float]] = []
        repacked_residues: List[Tuple[str, int]] = []
        last_result: Optional["DockingResult"] = None

        _, torch = require_tmol()

        try:
            if cycles == 0:
                last_result = self.engine.minimize(working_mol, max_iterations=max_min_steps)
            else:
                for cycle_idx in range(1, cycles + 1):
                    # Step 1: OpenMM ligand minimization against current receptor coords
                    self.engine.receptor.coordinates = working_rec_coords
                    if hasattr(self.engine, "_grid_cache"):
                        self.engine._grid_cache = None
                    pre_res = self.engine.minimize(working_mol, max_iterations=max_min_steps)
                    working_mol = pre_res.mol
                    lig_coords = np.asarray(
                        working_mol.GetConformer().GetPositions(), dtype=np.float64
                    )

                    # Step 2: tmol pocket sidechain repacking (+ optional minimization)
                    # Pass working_pose_stack so Rosetta-placed receptor hydrogens stay
                    # attached to repacked heavy atoms across cycles (crucial for heavy-atom PDBs).
                    repack_res = repacker.repack(
                        lig_coords=lig_coords,
                        rec_coords=None,
                        pocket_radius=self.pocket_radius,
                        seed=seed + cycle_idx - 1,
                        pose_stack=working_pose_stack,
                    )
                    tmol_before = float(repack_res.score_before)
                    tmol_after = float(repack_res.score_after)
                    repacked_residues = list(repack_res.repacked_residues)
                    working_pose_stack = repack_res.pose_stack
                    working_rec_coords = bridge.extract_receptor_coords(
                        working_pose_stack, working_rec_coords
                    )

                    if refine_mode == "repack_cart" and refiner is not None:
                        cart_res = refiner.minimize_cartesian(
                            lig_coords=lig_coords,
                            rec_coords=None,
                            pocket_residues=repacked_residues,
                            move_ligand=True,
                            move_pocket_sidechains=True,
                            max_iter=50,
                            pose_stack=working_pose_stack,
                        )
                        working_pose_stack = cart_res.pose_stack
                        working_rec_coords = bridge.extract_receptor_coords(
                            working_pose_stack, working_rec_coords
                        )
                        tmol_after = float(cart_res.score_after)
                        if cart_res.lig_coords is not None:
                            working_mol = _update_mol_coords(working_mol, cart_res.lig_coords)
                    elif refine_mode == "repack_kin" and refiner is not None:
                        kin_res = refiner.minimize_torsions(
                            lig_coords=lig_coords,
                            rec_coords=None,
                            pocket_residues=repacked_residues,
                            max_iter=50,
                            pose_stack=working_pose_stack,
                        )
                        working_pose_stack = kin_res.pose_stack
                        working_rec_coords = bridge.extract_receptor_coords(
                            working_pose_stack, working_rec_coords
                        )
                        tmol_after = float(kin_res.score_after)

                    # Step 3: Update working receptor coords and re-minimize/score ligand in OpenMM
                    self.engine.receptor.coordinates = working_rec_coords
                    if hasattr(self.engine, "_grid_cache"):
                        self.engine._grid_cache = None
                    last_result = self.engine.minimize(working_mol, max_iterations=max_min_steps)
                    working_mol = last_result.mol
                    lig_coords_post = np.asarray(
                        working_mol.GetConformer().GetPositions(), dtype=np.float64
                    )

                    # Evaluate tmol total & interface energies on the consistent PoseStack
                    # (repacked heavy + H receptor atoms + post-minimization ligand coords).
                    eval_ps = _make_working_pose_stack(
                        bridge,
                        lig_coords=lig_coords_post,
                        rec_coords=None,
                        pose_stack=working_pose_stack,
                    )
                    with torch.no_grad():
                        tmol_total = float(
                            tmol_complex_scorer._eval_tensor_single(eval_ps.coords).item()
                        )
                        tmol_inter = (
                            float(tmol_inter_scorer._eval_tensor_single(eval_ps.coords).item())
                            if tmol_inter_scorer is not None
                            else float("nan")
                        )

                    cycle_history.append(
                        {
                            "cycle": float(cycle_idx),
                            "openmm_score": float(last_result.score),
                            "tmol_total": tmol_total,
                            "tmol_inter": tmol_inter,
                            "tmol_before": tmol_before,
                            "tmol_after": tmol_after,
                        }
                    )

            assert last_result is not None
            if cycle_history:
                final_tmol_total = cycle_history[-1]["tmol_total"]
                final_tmol_inter = cycle_history[-1]["tmol_inter"]
                last_result.scores["SCORE.TMOL.TOTAL"] = final_tmol_total
                last_result.mol.SetProp("SCORE.TMOL.TOTAL", f"{final_tmol_total:.4f}")
                if np.isfinite(final_tmol_inter):
                    last_result.scores["SCORE.TMOL.INTER"] = final_tmol_inter
                    last_result.mol.SetProp("SCORE.TMOL.INTER", f"{final_tmol_inter:.4f}")
        finally:
            self.engine.receptor.coordinates = orig_rec_coords
            if hasattr(self.engine, "_grid_cache"):
                self.engine._grid_cache = orig_grid_cache

        return InducedFitResult(
            docking_result=last_result,
            rec_coords=working_rec_coords,
            cycle_history=cycle_history,
            repacked_residues=repacked_residues,
        )


__all__ = [
    "TmolRefineResult",
    "TmolSideChainRepacker",
    "TmolRefiner",
    "InducedFitResult",
    "TmolInducedFitProtocol",
]
