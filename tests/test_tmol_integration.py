"""
Unit and live integration tests for ``openmm_dock.tmol_bridge``,
``openmm_dock.tmol_scoring``, ``openmm_dock.tmol_refine``, and the ``tmol``
CLI flags in ``openmm_dock.cli``.

- Pure unit tests (lazy-import guard, Amber/SYBYL normalization helpers,
  actionable missing-dependency ImportError, CLI argparse flag registration)
  always run without requiring ``tmol`` or ``torch``.
- Live integration tests are gated with ``pytest.importorskip("tmol")`` and
  exercise real receptor/ligand and protein-protein benchmarks in
  ``test_examples/``.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
import openmm as mm
from openmm import unit

from openmm_dock.engine import DockingEngine, DockingResult
from openmm_dock.glowworm_swarm import GSOParameters, GlowwormSwarmOptimizer
from openmm_dock.scoring_function import CompositeScoringFunction, OpenMMPhysicalScore
from openmm_dock.tmol_bridge import (
    infer_element_from_sybyl,
    normalize_residue_name,
    require_tmol,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "test_examples"


# ---------------------------------------------------------------------------
# 1. Always-run pure unit tests (zero tmol / torch dependency)
# ---------------------------------------------------------------------------

def test_tmol_modules_do_not_eagerly_import_tmol_or_torch():
    """Importing core package, CLI, and tmol wrappers must not eagerly load tmol/torch/biotite."""
    code = (
        "import sys\n"
        "import openmm_dock\n"
        "import openmm_dock.cli\n"
        "import openmm_dock.tmol_bridge\n"
        "import openmm_dock.tmol_scoring\n"
        "import openmm_dock.tmol_refine\n"
        "assert 'tmol' not in sys.modules, 'tmol was eagerly imported'\n"
        "assert 'torch' not in sys.modules, 'torch was eagerly imported'\n"
        "assert 'biotite' not in sys.modules, 'biotite was eagerly imported'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\n{proc.stderr}"


@pytest.mark.parametrize("subcmd", ["score", "minimize", "dock", "mc", "ga"])
def test_cli_accepts_tmol_flags_on_docking_subcommands(
    subcmd: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    """Verify --tmol-rescore, --tmol-sort-by, and --tmol-repack are exposed on CLI subcommands."""
    from openmm_dock import cli

    monkeypatch.setattr(sys, "argv", ["omm-dock", subcmd, "--help"])
    with pytest.raises(SystemExit) as exc_info:
        cli.main()
    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "--tmol-rescore" in help_text
    assert "--tmol-sort-by" in help_text
    assert "--tmol-repack" in help_text


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("HID", "HIS"),
        ("HIE", "HIS"),
        ("HIP", "HIS"),
        ("HSD", "HIS"),
        ("CYX", "CYS"),
        ("CYM", "CYS"),
        ("ASH", "ASP"),
        ("GLH", "GLU"),
        ("LYN", "LYS"),
        ("  hid ", "HIS"),
        ("ala", "ALA"),
        ("TRP", "TRP"),
        ("ARG123", "ARG"),
        ("HID42", "HIS"),
        ("G5_4", "G"),
        ("G5_", "G"),
        ("G10", "G"),
        ("C3_26", "C"),
        ("C3_", "C"),
        ("A6", "A"),
        ("U8", "U"),
        ("RG5", "G"),
        ("DA5", "DA"),
        ("DT10", "DT"),
    ],
)
def test_normalize_residue_name(raw: str, expected: str):
    assert normalize_residue_name(raw) == expected


@pytest.mark.parametrize(
    "sybyl, fallback, expected",
    [
        ("C.ar", "", "C"),
        ("N.pl3", "", "N"),
        ("O.co2", "", "O"),
        ("S.3", "", "S"),
        ("Cl", "", "CL"),
        ("Br", "", "BR"),
        ("H4", "", "H"),
        ("C1", "", "C"),
        ("Zn", "", "ZN"),
        ("", "1HB", "H"),
        ("", "CA", "C"),
        ("", "Cl1", "CL"),
    ],
)
def test_infer_element_from_sybyl(sybyl: str, fallback: str, expected: str):
    assert infer_element_from_sybyl(sybyl, fallback) == expected


def test_require_tmol_actionable_error_when_missing(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "tmol", None)
    with pytest.raises(ImportError) as exc_info:
        require_tmol()
    msg = str(exc_info.value)
    assert "openmm-dock[tmol]" in msg


# ---------------------------------------------------------------------------
# 2. Live tmol integration tests (gated via pytest.importorskip("tmol"))
# ---------------------------------------------------------------------------

def _shift_mol_copy(mol: Chem.Mol, delta_xyz: np.ndarray) -> Chem.Mol:
    mol_copy = Chem.Mol(mol)
    conf = mol_copy.GetConformer()
    dx, dy, dz = float(delta_xyz[0]), float(delta_xyz[1]), float(delta_xyz[2])
    for i in range(mol_copy.GetNumAtoms()):
        pos = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (pos.x + dx, pos.y + dy, pos.z + dz))
    return mol_copy


def test_receptor_only_tmol_score_and_composite_with_openmm():
    pytest.importorskip("tmol")
    from openmm_dock.tmol_bridge import build_complex_bridge
    from openmm_dock.tmol_scoring import TmolScore

    rec_pdb = EXAMPLES_DIR / "macrocycle_6z6a" / "receptor.pdb"
    lig_sdf = EXAMPLES_DIR / "macrocycle_6z6a" / "q9e_crystal_pose.sdf"
    mol = Chem.SDMolSupplier(str(lig_sdf), removeHs=False)[0]
    conf = mol.GetConformer()
    lig_coords = np.array([conf.GetAtomPosition(i) for i in range(mol.GetNumAtoms())], dtype=np.float64)

    # Receptor-only bridge (reference-subtracted delta energy)
    bridge = build_complex_bridge(rec_pdb, ligand=None)
    tmol_rec = TmolScore(bridge, mode="receptor", weight=1.0, subtract_reference=True)
    rec_coords = DockingEngine(receptor_path=rec_pdb).receptor.coordinates.copy()

    assert abs(tmol_rec.score(lig_coords, rec_coords)) < 1e-4

    # Perturb a mapped receptor atom and confirm non-zero finite delta
    perturbed_rec = rec_coords.copy()
    mapped_rec_idx = next(iter(bridge.rec_atom_map.keys()))
    perturbed_rec[mapped_rec_idx] += np.array([0.8, 0.0, 0.0])
    delta_e = tmol_rec.score(lig_coords, perturbed_rec)
    assert np.isfinite(delta_e) and abs(delta_e) > 1e-2

    # Compose OpenMMPhysicalScore + TmolScore(mode="receptor") cleanly
    engine = DockingEngine(receptor_path=rec_pdb)
    system, _, lig_start, _ = engine._build_system(mol)
    context = mm.Context(system, mm.VerletIntegrator(1.0 * unit.femtoseconds))
    omm_phys = OpenMMPhysicalScore(context, engine._full_positions_from_coords, lig_start=lig_start, weight=1.0)
    combo = CompositeScoringFunction([omm_phys, tmol_rec])

    e_omm = omm_phys.score(lig_coords, rec_coords)
    e_combo = combo.score(lig_coords, rec_coords)
    bd = combo.breakdown(lig_coords, rec_coords)
    assert abs(e_combo - e_omm) < 1e-3  # tmol_rec delta is ~0 at reference coords
    assert set(bd.keys()) == {"openmm_physical", "tmol_receptor"}
    assert abs(bd["tmol_receptor"]) < 1e-4


def test_protein_ligand_complex_scoring_batch_breakdown_and_autograd():
    pytest.importorskip("tmol")
    from openmm_dock.tmol_bridge import build_complex_bridge
    from openmm_dock.tmol_scoring import TmolScore

    rec_pdb = EXAMPLES_DIR / "macrocycle_6z6a" / "receptor.pdb"
    lig_sdf = EXAMPLES_DIR / "macrocycle_6z6a" / "q9e_crystal_pose.sdf"
    mol = Chem.SDMolSupplier(str(lig_sdf), removeHs=False)[0]
    lig_coords = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)

    bridge = build_complex_bridge(rec_pdb, ligand=mol, res_name="Q9E", ligand_seed=0, packer_seed=0)
    assert bridge.has_ligand
    assert len(bridge.lig_atom_map) == mol.GetNumAtoms()

    inter_scorer = TmolScore(bridge, mode="interface")
    complex_scorer = TmolScore(bridge, mode="complex")

    e_native = inter_scorer.score(lig_coords)
    e_far = inter_scorer.score(lig_coords + np.array([50.0, 0.0, 0.0]))
    assert e_native < -5.0
    assert abs(e_far) < 1e-2

    # Breakdown contains total, interface, and attractive/repulsive physics terms
    bd = complex_scorer.breakdown(lig_coords)
    assert "SCORE.TMOL.TOTAL" in bd
    assert "SCORE.TMOL.INTER" in bd
    assert bd["SCORE.TMOL.FA_LJATR"] < 0.0
    assert bd["SCORE.TMOL.FA_LJREP"] > 0.0
    assert abs(bd["SCORE.TMOL.INTER"] - e_native) < 1e-3

    # Batched scoring (B=4) matches individual single-pose calls
    shifts = [
        np.array([0.0, 0.0, 0.0]),
        np.array([0.4, 0.0, 0.0]),
        np.array([0.0, -0.5, 0.0]),
        np.array([50.0, 0.0, 0.0]),
    ]
    batch_coords = np.stack([lig_coords + s for s in shifts], axis=0)
    batch_scores = inter_scorer.score_batch(lig_coords_batch=batch_coords)
    single_scores = np.array([inter_scorer.score(lig_coords + s) for s in shifts], dtype=np.float64)
    assert batch_scores.shape == (4,)
    assert np.allclose(batch_scores, single_scores, atol=1e-3)

    # PyTorch autograd gradients match central finite differences
    e_val, lig_grad, _ = inter_scorer.score_with_grad(lig_coords)
    assert abs(e_val - e_native) < 1e-3
    assert lig_grad is not None
    assert lig_grad.shape == lig_coords.shape
    assert np.all(np.isfinite(lig_grad))

    eps = 1e-3
    for atom_idx in (0, 5):
        for axis in (0, 1):
            c_plus = lig_coords.copy()
            c_minus = lig_coords.copy()
            c_plus[atom_idx, axis] += eps
            c_minus[atom_idx, axis] -= eps
            fd = (inter_scorer.score(c_plus) - inter_scorer.score(c_minus)) / (2.0 * eps)
            assert abs(lig_grad[atom_idx, axis] - fd) < 0.15


def test_mol2_receptor_and_batch_rescorer_ranking():
    pytest.importorskip("tmol")
    from openmm_dock.tmol_scoring import TmolBatchRescorer

    rec_mol2 = EXAMPLES_DIR / "score" / "receptor.mol2"
    lig_sd = EXAMPLES_DIR / "score" / "xtal-lig.sd"
    native_mol = Chem.SDMolSupplier(str(lig_sd), removeHs=False)[0]

    # Build 3 poses: far decoy (fake best OpenMM), clashing decoy, and true native
    far_decoy = _shift_mol_copy(native_mol, np.array([45.0, 0.0, 0.0]))
    clash_decoy = _shift_mol_copy(native_mol, np.array([1.2, 0.0, 0.0]))
    native_copy = _shift_mol_copy(native_mol, np.array([0.0, 0.0, 0.0]))

    results = [
        DockingResult(mol=far_decoy, score=-8.0, scores={"SCORE": -8.0}, run_idx=0),
        DockingResult(mol=clash_decoy, score=-2.0, scores={"SCORE": -2.0}, run_idx=1),
        DockingResult(mol=native_copy, score=-10.0, scores={"SCORE": -10.0}, run_idx=2),
    ]

    rescorer = TmolBatchRescorer(rec_mol2, ligand_template=native_mol, res_name="LIG")
    assert not rescorer.receptor_only_fallback

    ranked_inter = rescorer.rescore_results(list(results), sort_by="tmol_inter")
    assert ranked_inter[0].run_idx == 2  # native ranks #1
    assert ranked_inter[0].scores["SCORE.TMOL.INTER"] < -10.0
    assert abs(next(r for r in ranked_inter if r.run_idx == 0).scores["SCORE.TMOL.INTER"]) < 1e-2

    for res in ranked_inter:
        assert "SCORE.TMOL.TOTAL" in res.scores
        assert "SCORE.TMOL.INTER" in res.scores
        assert res.mol.HasProp("SCORE.TMOL.TOTAL")
        assert res.mol.HasProp("SCORE.TMOL.INTER")

    ranked_consensus = rescorer.rescore_results(list(results), sort_by="consensus", consensus_weight=0.5)
    assert ranked_consensus[0].run_idx == 2
    assert "SCORE.TMOL.CONSENSUS_RANK" in ranked_consensus[0].scores
    assert ranked_consensus[0].mol.HasProp("SCORE.TMOL.CONSENSUS_RANK")

    ranked_openmm = rescorer.rescore_results(list(results), sort_by="openmm")
    assert [r.run_idx for r in ranked_openmm] == [2, 0, 1]


def test_protein_protein_tmol_energy_fn_batch_and_gso():
    pytest.importorskip("tmol")
    from openmm_dock.tmol_scoring import (
        TmolProteinProteinScorer,
        build_tmol_protein_protein_energy_fn,
    )

    rec_pdb = EXAMPLES_DIR / "protein_protein_1brs" / "barnase_receptor.pdb"
    lig_pdb = EXAMPLES_DIR / "protein_protein_1brs" / "barstar_ligand.pdb"

    scorer = TmolProteinProteinScorer(rec_pdb, lig_pdb, mode="interface")
    energy_fn, lig_local = build_tmol_protein_protein_energy_fn(rec_pdb, lig_pdb, mode="interface")

    assert lig_local.ndim == 2 and lig_local.shape[1] == 3
    assert np.all(np.isfinite(lig_local))

    q_id = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    e_native = energy_fn(scorer.native_centroid, q_id)
    e_far = energy_fn(scorer.native_centroid + np.array([60.0, 0.0, 0.0]), q_id)
    assert e_native < -20.0
    assert abs(e_far) < 1e-2

    # Batch scoring matches single-pose scoring
    trans_batch = np.stack(
        [
            scorer.native_centroid,
            scorer.native_centroid + np.array([60.0, 0.0, 0.0]),
        ],
        axis=0,
    )
    quats_batch = np.stack([q_id, q_id], axis=0)
    batch_e = scorer.score_batch(trans_batch, quats_batch)
    assert batch_e.shape == (2,)
    assert np.allclose(batch_e, [e_native, e_far], atol=1e-2)

    # Short GlowwormSwarmOptimizer integration smoke test
    rng = np.random.default_rng(7)
    gso = GlowwormSwarmOptimizer(energy_fn, GSOParameters(initial_vision_range=15.0))
    swarm_centers = np.array([scorer.native_centroid], dtype=np.float64)
    glowworms = gso.initialize_swarm(swarm_centers, n_per_swarm=4, rng=rng, jitter=1.5)
    # Seed one glowworm near native so luciferin attraction has a clear gradient
    glowworms[0].trans = scorer.native_centroid.copy()
    glowworms[0].quat = q_id.copy()
    final_gws = gso.run(glowworms, n_steps=3, rng=rng)
    assert len(final_gws) == 4
    assert all(np.isfinite(gw.energy) for gw in final_gws)
    assert final_gws[0].energy <= final_gws[-1].energy
    assert final_gws[0].energy < -10.0


def test_sidechain_repacker_and_kinematics_on_6z6a():
    pytest.importorskip("tmol")
    from openmm_dock.receptor_kinematics import ReceptorSideChainKinematics
    from openmm_dock.tmol_bridge import build_complex_bridge
    from openmm_dock.tmol_refine import TmolSideChainRepacker

    rec_pdb = EXAMPLES_DIR / "macrocycle_6z6a" / "receptor.pdb"
    lig_sdf = EXAMPLES_DIR / "macrocycle_6z6a" / "q9e_crystal_pose.sdf"
    mol = Chem.SDMolSupplier(str(lig_sdf), removeHs=False)[0]
    lig_coords = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)

    bridge = build_complex_bridge(rec_pdb, ligand=mol, res_name="Q9E", ligand_seed=0, packer_seed=0)
    repacker = TmolSideChainRepacker(bridge)

    res = repacker.repack(lig_coords=lig_coords, pocket_radius=5.0, seed=42)
    assert len(res.repacked_residues) > 0
    assert res.score_after <= res.score_before
    assert res.max_sc_displacement_A > 0.0
    assert res.max_frozen_displacement_A < 1e-4

    # Also test convenience integration with ReceptorSideChainKinematics
    pocket_center = lig_coords.mean(axis=0)
    rec_kin = ReceptorSideChainKinematics(rec_pdb, pocket_center=pocket_center, flex_radius=5.0)
    assert len(rec_kin.flex_residues) > 0
    res_kin = repacker.repack_for_kinematics(rec_kin, lig_coords=lig_coords, seed=42)
    assert len(res_kin.repacked_residues) == len(rec_kin.flex_residues)
    assert res_kin.score_after <= res_kin.score_before
    assert res_kin.max_frozen_displacement_A < 1e-4
    assert res_kin.rec_coords.shape == rec_kin.base_coords.shape


def test_tmol_refiner_cartesian_and_torsions_on_6z6a():
    pytest.importorskip("tmol")
    from openmm_dock.tmol_bridge import build_complex_bridge
    from openmm_dock.tmol_refine import TmolRefiner

    rec_pdb = EXAMPLES_DIR / "macrocycle_6z6a" / "receptor.pdb"
    lig_sdf = EXAMPLES_DIR / "macrocycle_6z6a" / "q9e_crystal_pose.sdf"
    mol = Chem.SDMolSupplier(str(lig_sdf), removeHs=False)[0]
    lig_coords = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)

    bridge = build_complex_bridge(rec_pdb, ligand=mol, res_name="Q9E", ligand_seed=0, packer_seed=0)
    refiner = TmolRefiner(bridge)

    cart_res = refiner.minimize_cartesian(
        lig_coords=lig_coords,
        pocket_radius=5.0,
        move_ligand=True,
        move_pocket_sidechains=True,
        max_iter=30,
    )
    assert cart_res.score_after < cart_res.score_before
    assert cart_res.max_frozen_displacement_A < 1e-3
    assert cart_res.lig_coords is not None and cart_res.lig_coords.shape == lig_coords.shape

    kin_res = refiner.minimize_torsions(
        lig_coords=lig_coords,
        pocket_radius=5.0,
        max_iter=30,
    )
    assert kin_res.score_after < kin_res.score_before
    assert kin_res.max_frozen_displacement_A < 1e-3


def test_induced_fit_protocol_on_6z6a():
    pytest.importorskip("tmol")
    from openmm_dock.tmol_refine import InducedFitResult, TmolInducedFitProtocol

    rec_pdb = EXAMPLES_DIR / "macrocycle_6z6a" / "receptor.pdb"
    lig_sdf = EXAMPLES_DIR / "macrocycle_6z6a" / "q9e_crystal_pose.sdf"
    mol = Chem.SDMolSupplier(str(lig_sdf), removeHs=False)[0]

    engine = DockingEngine(receptor_path=rec_pdb)
    orig_rec_coords = engine.receptor.coordinates.copy()

    protocol = TmolInducedFitProtocol(engine, pocket_radius=5.0)
    if_res = protocol.run(mol, n_cycles=2, refine_mode="repack", max_min_steps=200, seed=42)

    assert isinstance(if_res, InducedFitResult)
    assert len(if_res.cycle_history) == 2
    assert len(if_res.repacked_residues) > 0
    for entry in if_res.cycle_history:
        assert np.isfinite(entry["openmm_score"])
        assert np.isfinite(entry["tmol_total"])
        assert np.isfinite(entry["tmol_inter"])
        assert entry["tmol_after"] <= entry["tmol_before"] + 1e-3
    assert np.isfinite(if_res.docking_result.score)
    # Original engine receptor coordinates must be restored bit-identically
    assert np.array_equal(engine.receptor.coordinates, orig_rec_coords)


def test_cli_score_with_tmol_rescore_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("tmol")
    from openmm_dock import cli

    prm_path = EXAMPLES_DIR / "score" / "cavity.prm"
    lig_path = EXAMPLES_DIR / "score" / "xtal-lig.sd"
    out_path = tmp_path / "scored_tmol.sd"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "omm-dock",
            "score",
            "-r",
            str(prm_path),
            "-i",
            str(lig_path),
            "-o",
            str(out_path),
            "--tmol-rescore",
            "--tmol-sort-by",
            "tmol_inter",
        ],
    )
    cli.main()

    assert out_path.exists()
    mols = [m for m in Chem.SDMolSupplier(str(out_path), removeHs=False) if m is not None]
    assert len(mols) == 1
    out_mol = mols[0]
    assert out_mol.HasProp("SCORE.TMOL.TOTAL")
    assert out_mol.HasProp("SCORE.TMOL.INTER")
    assert np.isfinite(float(out_mol.GetProp("SCORE.TMOL.TOTAL")))
    assert float(out_mol.GetProp("SCORE.TMOL.INTER")) < -10.0


def test_rna_1nem_receptor_bridge_and_rescorer_fallback():
    pytest.importorskip("tmol")
    from openmm_dock.core import SDFParser
    from openmm_dock.tmol_bridge import build_complex_bridge
    from openmm_dock.tmol_scoring import TmolBatchRescorer, TmolScore

    rna_mol2 = EXAMPLES_DIR / "rna_docking_example" / "1nem" / "1nem_rdock.mol2"
    lig_sd = EXAMPLES_DIR / "rna_docking_example" / "1nem" / "1nem_lig.sd"

    # Normalized rDock RNA residue names (G5_4, G10, C3_26, ...) build natively in tmol
    bridge = build_complex_bridge(rna_mol2, ligand=None)
    assert bridge.pose_stack.max_n_blocks == 23
    scorer = TmolScore(bridge, mode="complex", subtract_reference=False)
    bd = scorer.breakdown()
    assert np.isfinite(bd["SCORE.TMOL.TOTAL"])
    assert "SCORE.TMOL.NA_TORSION" in bd
    assert "SCORE.TMOL.NA_TORSION_WELL" in bd

    # Hexacationic Neomycin B fails OpenBabel MMFF94 charge perception -> graceful receptor-only fallback
    mol = SDFParser.load_molecules(lig_sd)[0]
    rescorer = TmolBatchRescorer(rna_mol2, ligand_template=mol, fallback_receptor_only=True)
    assert rescorer.receptor_only_fallback
    ranked = rescorer.rescore_results(
        [DockingResult(mol=mol, score=-1900.0, scores={"SCORE": -1900.0}, run_idx=0)]
    )
    assert "SCORE.TMOL.TOTAL" in ranked[0].scores
    assert np.isfinite(ranked[0].scores["SCORE.TMOL.TOTAL"])


