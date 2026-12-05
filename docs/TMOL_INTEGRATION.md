# `tmol` Integration Guide: Coupling OpenMM Docking with GPU-Accelerated Rosetta Scoring & Packing

This guide documents the architecture, physics conventions, platform setup, and usage patterns for integrating [**RosettaCommons/tmol**](https://github.com/RosettaCommons/tmol) (v1.0.0, BSD-3-Clause) into `openmm-dock`.

---

## Table of Contents

1. [Why `tmol` + `openmm-dock`?](#1-why-tmol--openmm-dock)
2. [Architecture & Coupling Choice](#2-architecture--coupling-choice)
3. [Physics & Non-Double-Counting Rules](#3-physics--non-double-counting-rules)
4. [Coordinate, Topology, and Chemistry Bridging](#4-coordinate-topology-and-chemistry-bridging)
5. [Installation & Platform Guide](#5-installation--platform-guide)
6. [Usage Examples](#6-usage-examples)
7. [References](#7-references)

---

## 1. Why `tmol` + `openmm-dock`?

`openmm-dock` provides fast GPU-accelerated sampling in internal and Cartesian coordinates (Simulated Annealing, Genetic Algorithms, Vina-style MCM, PSO, Metadynamics, Macrocycle Inverse Kinematics, and Protein-Protein GSO) using rDock-inspired soft-core empirical forces (`openmm_dock/scoring.py`). However, two structural physics gaps naturally motivate pairing `openmm-dock` with `tmol`:

1. **Missing receptor-internal & sidechain-rotamer energy during induced-fit docking:**
   In `openmm_dock/scoring.py`, all receptor and water atoms carry `is_lig = 0`, so `is_inter = is_lig1 + is_lig2 - 2*is_lig1*is_lig2` and `is_intra = is_lig1 * is_lig2` make **receptor–receptor nonbonded interactions and Dunbrack sidechain rotamer energies identically zero**. When `ReceptorSideChainKinematics` or `UnifiedKinematicPSOEngine` rotates pocket $\chi_1\text{--}\chi_4$ dihedrals, sidechains can clash into neighboring residues or backbone unpenalized.
2. **All-atom biophysical rescoring & refinement:**
   `tmol` implements Rosetta's **Beta2016 / RosettaGenFF** energy function (`fa_ljatr`, `fa_ljrep`, `fa_elec`, directional `hbond`, anisotropic Lazaridis-Karplus `fa_lk` / `lk_ball` / `lk_bridge`, `fa_dun`, `rama_prepro`, `p_aa_pp`, `dslf_fa13`, `cart_bonded`, `gen_bonded`) natively in PyTorch with automatic differentiation, GPU-batched `PoseStack` evaluation (up to 362× throughput over single-threaded PyRosetta), Dunbrack rotamer packing (`pack_rotamers`), Cartesian/kinematic L-BFGS minimization, and `FastRelax` — under a permissive **BSD-3-Clause** license with automatic small-molecule parameterization (`tmol[ligand]`).

Together, the two engines are complementary:
* **`openmm-dock`** excels at broad, clash-tolerant ligand conformational search (soft-core 4–8 LJ, AutoGrid-style cubic splines, macrocycle IK, pharmacophores, MCS tethers, explicit active-site waters, covalent restraints).
* **`tmol`** excels at all-atom biophysical scoring, GPU-batched pose ranking, clash-free pocket sidechain repacking, differentiable local refinement, and native protein-protein interface scoring.

---

## 2. Architecture & Coupling Choice

### Chosen Design: Loose Batched Handoff + Alternating Induced-Fit Loop

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                       OPENMM-DOCK  <──►  TMOL COUPLING ARCHITECTURE                    │
├──────────────────────────────────────────────┬─────────────────────────────────────────┤
│  OpenMM Sampling Layer (Å / kcal/mol API)    │  tmol Biophysical Layer (Å / REU)       │
│                                              │                                         │
│  • DockingEngine (SA / GA / MCM / PSO)       │  • TmolPoseBridge (cached PoseStack,    │
│  • ReceptorSideChainKinematics               │    bijective atom maps, block masks)    │
│  • BridgedTwoStageDockingEngine              │  • TmolScore (BaseScoringFunction:      │
│  • GlowwormSwarmOptimizer (protein-protein)  │    receptor / interface / complex,      │
│                                              │    batched [B, N, 3] + autograd)        │
│             │  coords (Å, float64)           │  • TmolBatchRescorer (PoseStack batch)  │
│             ▼                                │  • TmolSideChainRepacker (pack_rotamers)│
│      TmolPoseBridge ─────────────────────────┼─►• TmolRefiner (cart_min / kin_min /    │
│             ▲                                │    FastRelax)                           │
│             │  repacked rec_coords /         │  • TmolInducedFitProtocol (alternating  │
│             │  refined poses / SCORE.TMOL.*  │    OpenMM ligand <-> tmol pocket loop)  │
└──────────────────────────────────────────────┴─────────────────────────────────────────┘
```

All integration lives in three opt-in, lazy-imported modules:

| Module | Responsibility |
| :--- | :--- |
| `openmm_dock/tmol_bridge.py` | Lazy `tmol`/`torch` guards (`is_tmol_available`, `require_tmol`, `resolve_tmol_device`), PDB/CIF/`.mol2`/RDKit `Chem.Mol` $\to$ `PoseStack` builders (`build_complex_bridge`, `build_protein_protein_bridge`), Amber/CHARMM $\to$ Rosetta naming normalization, and bijective coordinate injection & extraction (`TmolPoseBridge`). |
| `openmm_dock/tmol_scoring.py` | `TmolScore` (`BaseScoringFunction` subclass with `score`, `score_batch`, `score_with_grad`, `breakdown`), `TmolBatchRescorer` (post-docking rescoring & consensus ranking), and `TmolProteinProteinScorer` / `build_tmol_protein_protein_energy_fn` (drop-in `GlowwormSwarmOptimizer` scorer). |
| `openmm_dock/tmol_refine.py` | `TmolSideChainRepacker` (pocket-only Dunbrack `pack_rotamers`), `TmolRefiner` (`minimize_cartesian`, `minimize_torsions`, `fast_relax`), `TmolInducedFitProtocol` (alternating OpenMM ligand optimization + `tmol` pocket repacking/refinement), and result containers (`TmolRefineResult`, `InducedFitResult`). |

### Why We Did **Not** Use `openmm-torch` (`TorchForce` / `PythonTorchForce`) or DLPack (`openmm-dlext`)

Tight, in-loop coupling—evaluating `tmol` as a custom OpenMM `Force` inside `Context` integration or `LocalEnergyMinimizer`—was evaluated and rejected for docking:

| Mechanism | Assessment for Docking |
| :--- | :--- |
| **Legacy `openmm-torch` `TorchForce` (TorchScript)** | **Not viable.** Explicitly deprecated in `openmm/openmm-torch` as TorchScript is unmaintained. `tmol` compiles custom C++/CUDA/Metal kernels (`tmol-ops`) via CMake + `pybind11` rather than `TORCH_LIBRARY` TorchScript op registration, so `tmol` scoring modules cannot be serialized into `.pt` archives. |
| **`openmm-torch` `PythonTorchForce` / `openmm.PythonForce`** | **Poor architectural fit.** (1) **Batch-size = 1 bottleneck:** an OpenMM `Context` evaluates a single pose per step (`B = 1`), forfeiting `tmol`'s GPU batching speedup while paying Python callback + GIL overhead every step. (2) **No discrete rotamer packing:** continuous force callbacks provide $\nabla_x E$ only and cannot run Dunbrack `pack_rotamers`. (3) **L-BFGS instability:** exploratory docking clashes yield extreme `fa_rep` or `NaN` gradients that abort OpenMM's `LocalEnergyMinimizer`. (4) **C++ ABI coupling:** pins OpenMM and PyTorch C++ ABIs simultaneously. |
| **DLPack (`SSAGESLabs/openmm-dlext`)** | **Superseded & platform-limited.** Shares the same `B = 1` limitation and adds a native C++ plugin dependency. On macOS Apple Silicon, OpenMM uses `OpenCL` while PyTorch uses `MPS` — PyTorch has no OpenCL device for `kDLOpenCL`, so zero-copy GPU sharing does not exist there anyway. |

By contrast, transferring a batch of $B = 100$ poses of $5{,}000$ atoms in `float32` via NumPy/PyTorch is only $\sim 6\text{ MB}$ ($< 1\text{ ms}$ over PCIe, microseconds on Apple Silicon Unified Memory), amortizes `PoseStack` construction once per receptor–ligand pair, unlocks `tmol`'s batched GPU kernels, and lets `tmol`'s native PyTorch autograd (`score_with_grad`, `run_cart_min`, `run_kin_min`, `fast_relax`) run directly in PyTorch without OpenMM callback overhead.

---

## 3. Physics & Non-Double-Counting Rules

### Energy Units and Scale Differences

* **OpenMM internals** use `nm`, `kJ/mol`, and `kJ/(mol·nm)`. At the public `openmm-dock` API (`MolecularSystem`, `DockingResult`, `BaseScoringFunction`), coordinates are converted to **Å** ($\times 10$) and energies to **kcal/mol** ($\div 4.184$).
* **`tmol` (`beta2016` / RosettaGenFF)** uses **Å** and **Rosetta Energy Units (REU)**. Although individual physical terms are calibrated against small-molecule thermodynamic benchmarks to roughly track kcal/mol (Park et al., 2016; Alford et al., 2017; Park et al., 2021), the composite weighted score in REU is **not** a physical $\Delta G$ and is **not** directly additive with rDock or AMBER/OpenFF energies.
* **Why naive summation fails:**
  1. *Double-counting:* Adding full complex `tmol` energy to OpenMM inter-molecular energy double-counts Lennard-Jones (`fa_ljatr`/`fa_ljrep` vs. soft-core 4–8 LJ), electrostatics (`fa_elec` vs. distance-dependent dielectric Coulomb), H-bonding (`hbond` vs. Gaussian contact H-bond), solvation (`fa_lk`/`lk_ball`/`lk_bridge` vs. hydrophobic desolvation/explicit water), and internal torsions (`gen_bonded` vs. `PeriodicTorsionForce`).
  2. *Scale swamping:* A 300-residue protein has a total `beta2016` score around $-800\text{ REU}$ versus a ligand interaction score around $-20\text{ kcal/mol}$. Adding raw total receptor energy swamps the binding signal unless referenced against an apo/starting conformation.

### Two Clean, Non-Double-Counting Formulations

#### 1. Domain-Split Hybrid Scoring (for Flexible-Receptor / Induced-Fit Sampling)

Because `openmm-dock` assigns identically **zero** receptor–receptor internal energy, receptor-only `tmol` energy can be added to `OpenMMPhysicalScore` inside `CompositeScoringFunction` with **zero double-counting** when referenced against the initial receptor state:

$$E_{\text{hybrid}}(\mathbf{x}_{\text{lig}}, \mathbf{x}_{\text{rec}}) = E_{\text{OpenMM}}^{\text{inter + lig\_intra + restraints}}(\mathbf{x}_{\text{lig}}, \mathbf{x}_{\text{rec}}) + w_{\text{rec}} \Big( E_{\text{tmol}}^{\text{rec\_only}}(\mathbf{x}_{\text{rec}}) - E_{\text{tmol}}^{\text{rec\_only}}(\mathbf{x}_{\text{rec}}^{\text{ref}}) \Big)$$

This is implemented directly by `TmolScore(bridge, mode="receptor", weight=w_rec)` (where `subtract_reference` defaults to `True` for `mode="receptor"` and `False` for `"interface"` / `"complex"`).

#### 2. Staged Interface Rescoring & Rank-Fusion Consensus (for Pose Ranking)

For post-docking pose ranking (`TmolBatchRescorer`), OpenMM and `tmol` scores are kept cleanly separated as independent SDF properties (`SCORE` / `SCORE.INTER.*` vs. `SCORE.TMOL.TOTAL`, `SCORE.TMOL.INTER`, and uppercase per-term `SCORE.TMOL.<TERM>` such as `SCORE.TMOL.FA_LJATR`, `SCORE.TMOL.FA_LJREP`, `SCORE.TMOL.FA_ELEC`, `SCORE.TMOL.HBOND`). Interface binding energy is extracted directly from `tmol`'s block-pair interaction matrix (`render_block_pair_scoring_module(..., interaction_only=True)` summed symmetrically over `receptor_block_mask` $\leftrightarrow$ `ligand_block_mask`). When combining both engines, use **rank-fusion / consensus sorting** (`sort_by="consensus"`, which writes `SCORE.TMOL.CONSENSUS_RANK`) rather than raw energy addition, exploiting the documented semi-orthogonality between molecular mechanics / empirical scoring and Rosetta potentials.

---

## 4. Coordinate, Topology, and Chemistry Bridging

`TmolPoseBridge` handles the subtle representation mismatches between OpenMM/RDKit/rDock inputs and `tmol`'s `PoseStack`:

| Pitfall | How `TmolPoseBridge` Handles It |
| :--- | :--- |
| **Coordinate units** | Bridges at `openmm-dock`'s public **Å** boundary (`float64` NumPy $\leftrightarrow$ `float32` PyTorch tensor), avoiding redundant `nm` conversions. |
| **`max_n_pose_atoms` vs. `max_n_atoms`** | In `tmol`, `pose_stack.max_n_atoms` is max atoms **per block** (e.g., 36), not per pose. All coordinate buffers use `pose_stack.max_n_pose_atoms` (`pose_stack.coords.shape[1]`). |
| **Atom ordering & ligand DFS reordering** | `openmm-dock` uses flat `[receptor, waters, ligand]` order; `tmol` packs padded `[B, max_n_pose_atoms, 3]` arrays via `PackedBlockTypes` + `block_coord_offset` and reorders ligand atoms into DFS/ICOOR tree order (`C1, C2, C21, ...`). Never copy raw index slices — `TmolPoseBridge` builds explicit bijective maps (`rec_atom_map` keyed by `(chain, res_id, atom_name)` aligned 1:1 with `PDBParser.parse()` to avoid AtomWorks NaN-row index drift on missing crystal atoms, and `lig_atom_map` matched by ligand atom name + greedy nearest-neighbor hydrogens). |
| **Heavy-atom alignment (`no_optH=True`)** | By default, `tmol`'s `no_optH=False` flips GLN/ASN/HIS heavy atoms (e.g., 28 atoms by up to `2.36 Å` on `6Z6A`) during initial H placement, causing `+3,000+ REU` bond-stretch spikes when unflipped OpenMM `rec_coords` are injected. Both `build_complex_bridge` and `build_protein_protein_bridge` default to `no_optH=True`, keeping all heavy atoms aligned to `~2.6e-6 Å` (exact `float32` parity). |
| **Heavy-atom-only PDB receptors** | `openmm-dock` accepts heavy-atom-only PDBs (e.g., `test_examples/macrocycle_6z6a/receptor.pdb`: 2,186 heavy atoms). `tmol` auto-hydrogenates via AtomWorks (4,271 atoms). `extract_receptor_coords()` writes only matched atoms back into the OpenMM template array so particle counts stay invariant, while multi-cycle protocols (`TmolInducedFitProtocol`) propagate `working_pose_stack` so Rosetta-placed hydrogens stay attached to repacked sidechains. |
| **rDock `.mol2` cutout receptors** | Passing a protein `.mol2` directly to `tmol.atom_array_from_file` misparses it as a single ligand. `receptor_to_atom_array()` parses via `Mol2Parser`, infers chemical elements from `sybyl_type` (`infer_element_from_sybyl`, avoiding `Mol2Parser`'s `.element` atom-name quirk), retains protein heavy atoms, builds connectivity with `connect_via_residue_names`, and prunes inter-residue bonds $> 2.0\text{ \AA}$ across cutout chain breaks (avoiding `tmol`'s `> 2.4 Å` polymer gap guard). |
| **Amber/CHARMM/Mol2 $\to$ Rosetta residue variants** | `normalize_residue_name()` maps protonation variants (`HID`/`HIE`/`HIP`/`HSD`/`HSE`/`HSP` $\to$ `HIS`, `CYX`/`CYM` $\to$ `CYS`, `ASH` $\to$ `ASP`, `GLH` $\to$ `GLU`, `LYN` $\to$ `LYS`, `ARN` $\to$ `ARG`), strips numbered Mol2 amino-acid suffixes (`ARG123` $\to$ `ARG`), and normalizes rDock/Amber RNA & DNA nucleotide codes (`G5_4`/`G5_`/`G10`/`C3_`/`RG5` $\to$ `G`/`C`/`A`/`U`; `DA5`/`DG3`/`DT10` $\to$ `DA`/`DG`/`DT`), unlocking native `na_torsion` scoring on RNA aptamers such as `1NEM`. |
| **Bond orders & ligand serialization** | `tmol` requires explicit bond orders (it does not infer bond orders from 3D coordinates alone). `ligand_to_atom_array()` serializes RDKit `Chem.Mol` objects in-memory via `SDWriter` + `io.StringIO` (retaining explicit hydrogens, formal charges, and bond orders) and fixes `ligand_seed` / `packer_seed` for deterministic parameterization. |
| **Explicit waters & PBC** | `openmm-dock` uses `CutoffNonPeriodic` (no PBC). Crystallographic waters (`HOH`, `WAT`, `TIP`, `TIP3`, `SOL`, `DOD`, `H2O`) are stripped before `tmol` by default (`strip_waters=True`) so they do not double-count `beta2016`'s implicit solvation (`fa_lk`) and bridging water (`lk_bridge`) terms. |
| **Charge models & static protonation** | `openmm-dock` assigns RDKit Gasteiger (or Mol2) charges, whereas `tmol[ligand]` uses OpenBabel MMFF94 + RosettaGenFF atom typing with a static protonation state determined by AtomWorks/input SDF. Always run `protonate_ligand_ph` before bridging so both engines see identical protonation states. |
| **Batch-size caching** | A `B = 1` rendered `WholePoseScoringModule` does not dynamically resize for `B > 1` tensors. `TmolScore.score_batch()` caches `PoseStackBuilder.from_poses([ps] * B)` and its rendered scoring module per batch size `B`. |
| **Dunbrack packer samplers** | `tmol.PackerPalette().default_conformer_samplers()` only includes `FallbackSampler()` (no rotamer moves). `TmolSideChainRepacker` explicitly attaches `create_dunbrack_sampler_from_database`, `FixedAAChiSampler`, and `IncludeCurrentSampler`, masking out non-pocket and ligand blocks so only pocket sidechains repack. |

---

## 5. Installation & Platform Guide

Core `openmm-dock` retains `requires-python = ">=3.9"` with lightweight dependencies (`openmm>=8.0`, `rdkit`, `numpy`, `scipy`, `pandas`). `tmol` requires **Python $\ge 3.12$** and **PyTorch $\ge 2.11$** and is packaged as an **optional extra** with lazy imports throughout `openmm_dock`.

### Quick Install

```bash
# Base + tmol (CPU + automatic Metal GPU offload on Apple Silicon; CPU on Linux)
pip install "openmm-dock[tmol]"
```

This pulls `torch>=2.11` and `tmol[ligand]>=1.0.0` (including `atomworks>=3.1.0`, `biotite==2.0.0`, `numba`, and `openbabel-wheel>=3.1.1.23` for automatic small-molecule parameterization).

### Platform-Specific Configuration

#### Linux + NVIDIA CUDA
1. Install a CUDA-matched PyTorch build first, then install `openmm-dock[tmol]` plus the matching `tmol` CUDA operator extra (`tmol[cu12]` or `tmol[cu13]`):
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu124
   pip install -e ".[tmol]"
   pip install "tmol[cu12]"   # or "tmol[cu13]" for CUDA 13
   ```
2. **VRAM coexistence (OpenMM CUDA + PyTorch CUDA):** Both frameworks manage independent CUDA memory pools; PyTorch's caching allocator can fragment VRAM needed by OpenMM. For large alternating induced-fit jobs, set:
   ```bash
   export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
   ```
   and call `torch.cuda.synchronize(); torch.cuda.empty_cache()` between OpenMM and `tmol` stages when operating near VRAM limits.

#### macOS Apple Silicon (M1–M4, arm64)
* Prebuilt `arm64` wheels install directly via `pip install "openmm-dock[tmol]"` on Python 3.12–3.14 (no C++ compilation required).
* OpenMM runs on `OpenCL` (or `CPU`), while `tmol` runs on `device = torch.device("cpu")` and **automatically offloads** its heaviest kernels (`fa_ljatr`, `fa_ljrep`, `fa_elec`, `fa_lk`, and packer simulated annealing) to Apple Silicon GPUs via custom Metal kernels (`TMOL_MPS_OFFLOAD=1` by default). `resolve_tmol_device()` maps both `None`/`"auto"` (when CUDA is unavailable) and `"mps"` to `torch.device("cpu")` so Metal offloading engages automatically.
* To force pure CPU execution (which can be faster for single-pose $B=1$ minimization loops), set `TMOL_MPS_OFFLOAD=0`.

**Measured Apple M4 Pro Timings (Python 3.12.14, `openmm==8.6`, `tmol==1.0.0`, `torch==2.15.0`):**

| Workload | Metal Offload (`default`) | CPU-Only (`TMOL_MPS_OFFLOAD=0`) | Notes |
| :--- | :---: | :---: | :--- |
| `1BRS` score, $B = 1$ (195 res) | `2.45 ms` | `2.17 ms` | Tie at single pose |
| `1BRS` score, $B = 16$ | **`12.96 ms`** (`0.81 ms/pose`) | `27.90 ms` (`1.74 ms/pose`) | **2.15× speedup** on Metal |
| `1BRS` score, $B = 64$ | **`62.19 ms`** (`0.97 ms/pose`) | `99.55 ms` (`1.56 ms/pose`) | **1.60× speedup** on Metal |
| `1BRS` block-pair interface ($B = 1$) | `7.64 ms` | `7.39 ms` | Direct interface decomposition |
| `6Z6A + Q9E` macrocycle `pack_rotamers` (19 pocket res) | `0.202 s` | **`0.159 s`** | Sub-0.2 s pocket repacking |
| `6Z6A + Q9E` `run_cart_min` (50 L-BFGS iters, $B = 1$) | `1.492 s` | **`0.651 s`** | CPU 2.3× faster for $B = 1$ |
| `6Z6A + Q9E` `run_kin_min` (50 L-BFGS iters, $B = 1$) | `2.099 s` | **`0.836 s`** | CPU 2.5× faster for $B = 1$ |
| `6Z6A + Q9E` `fast_relax` (1 repeat, $B = 1$) | `12.91 s` | **`5.29 s`** | CPU 2.4× faster for $B = 1$ |

#### CPU-Only / CI & Optional-Import Behavior
* Without `tmol` installed, importing `openmm_dock` and running all core OpenMM docking workflows continues to work unchanged.
* Use `openmm_dock.tmol_bridge.is_tmol_available()` to check availability; calling any `tmol`-backed API without `tmol` raises an `ImportError` pointing to `pip install "openmm-dock[tmol]"`.
* Live `tmol` tests are gated with `pytest.importorskip("tmol")`, while pure-Python topology/naming/mapping unit tests run in every environment.

---

## 6. Usage Examples

### 6.1 Hybrid Induced-Fit Scoring (`CompositeScoringFunction`)

Combine OpenMM's ligand–receptor physical energy with `tmol`'s referenced receptor-internal `beta2016` score (zero double-counting):

```python
from openmm_dock.scoring_function import CompositeScoringFunction, OpenMMPhysicalScore
from openmm_dock.tmol_bridge import build_complex_bridge
from openmm_dock.tmol_scoring import TmolScore

# Build receptor-only tmol bridge (auto-hydrogenates heavy-atom PDBs)
rec_bridge = build_complex_bridge("test_examples/macrocycle_6z6a/receptor.pdb")

# Reference-subtracted receptor internal energy (ΔE_rec = E(x_rec) - E(x_rec_ref))
tmol_rec_score = TmolScore(
    rec_bridge,
    mode="receptor",
    weight=0.5,
    subtract_reference=True,
)

# Combine with existing OpenMM physical scorer (lig-rec + lig-intra + restraints)
hybrid_scorer = CompositeScoringFunction([
    OpenMMPhysicalScore(context, engine._full_positions_from_coords, lig_start, weight=1.0),
    tmol_rec_score,
])

total_score = hybrid_scorer.score(lig_coords_A, rec_coords_A)
terms = hybrid_scorer.breakdown(lig_coords_A, rec_coords_A)
```

### 6.2 Batch Pose Rescoring, Per-Term Breakdown, and Autograd Gradients

```python
from openmm_dock.core import SDFParser
from openmm_dock.tmol_bridge import build_complex_bridge
from openmm_dock.tmol_scoring import TmolBatchRescorer, TmolScore

# 1. Rescore a list of DockingResult poses in one batched PoseStack call
rescorer = TmolBatchRescorer(
    receptor="test_examples/macrocycle_6z6a/receptor.pdb",
    fallback_receptor_only=True,  # graceful fallback if exotic ligand fails typing
)
ranked_results = rescorer.rescore_results(
    results,
    sort_by="tmol_inter",      # or "tmol_total", "openmm", "consensus"
    consensus_weight=0.5,      # used when sort_by="consensus"
)
# Populates SCORE.TMOL.TOTAL, SCORE.TMOL.INTER, SCORE.TMOL.FA_LJATR, SCORE.TMOL.FA_LJREP,
# SCORE.TMOL.FA_LK, SCORE.TMOL.FA_ELEC, SCORE.TMOL.HBOND, ..., SCORE.TMOL.CONSENSUS_RANK.

# 2. Direct batched scoring & exact PyTorch autograd gradients (REU / Å)
lig_mol = SDFParser.load_molecules("test_examples/macrocycle_6z6a/q9e_crystal_pose.sdf")[0]
bridge = build_complex_bridge("test_examples/macrocycle_6z6a/receptor.pdb", lig_mol)
scorer = TmolScore(bridge, mode="interface")

batch_energies = scorer.score_batch(lig_coords_batch_A)  # shape (B,)
energy, grad_lig, grad_rec = scorer.score_with_grad(lig_coords_A)
breakdown = scorer.breakdown(lig_coords_A)  # {"SCORE.TMOL.TOTAL": ..., "SCORE.TMOL.INTER": ..., ...}
```

### 6.3 Pocket Sidechain Repacking, Minimization, and Alternating Induced-Fit

```python
from openmm_dock.core import SDFParser
from openmm_dock.tmol_bridge import build_complex_bridge
from openmm_dock.tmol_refine import (
    TmolInducedFitProtocol,
    TmolRefiner,
    TmolSideChainRepacker,
)

lig_mol = SDFParser.load_molecules("test_examples/macrocycle_6z6a/q9e_crystal_pose.sdf")[0]
bridge = build_complex_bridge("test_examples/macrocycle_6z6a/receptor.pdb", lig_mol)

# 1. Repack only pocket sidechains within 5 Å of the ligand (backbone & ligand frozen)
repacker = TmolSideChainRepacker(bridge)
repack_out = repacker.repack(pocket_radius=5.0, seed=42)
# Also available: repacker.repack_for_kinematics(rec_kin, lig_coords=...)
# Inspect TmolRefineResult:
#   repack_out.rec_coords, repack_out.lig_coords, repack_out.score_before,
#   repack_out.score_after, repack_out.repacked_residues,
#   repack_out.max_sc_displacement_A, repack_out.max_frozen_displacement_A

# 2. Local Cartesian / torsion minimization or FastRelax on pocket + ligand
refiner = TmolRefiner(bridge)
refined_out = refiner.minimize_cartesian(
    pose_stack=repack_out.pose_stack,
    pocket_radius=5.0,
    move_ligand=True,
    move_pocket_sidechains=True,
    max_iter=50,
)
# Also available:
#   refiner.minimize_torsions(pose_stack=repack_out.pose_stack, pocket_radius=5.0, max_iter=50)
#   refiner.fast_relax(pose_stack=repack_out.pose_stack, pocket_radius=5.0, num_repeats=1)

# 3. Full alternating OpenMM ligand <-> tmol pocket induced-fit protocol
#    (engine.receptor.coordinates is saved and restored in a finally block)
protocol = TmolInducedFitProtocol(engine=docking_engine, pocket_radius=5.0)
ifd_result = protocol.run(
    lig_mol,
    n_cycles=2,
    refine_mode="repack",  # or "repack_cart", "repack_kin"
    max_min_steps=500,
    seed=42,
)
# Inspect InducedFitResult:
#   ifd_result.docking_result, ifd_result.rec_coords,
#   ifd_result.repacked_residues, ifd_result.cycle_history
```

### 6.4 Protein-Protein Docking (`GlowwormSwarmOptimizer`)

For canonical protein–protein complexes (e.g., barnase–barstar `1BRS`), `tmol` is a zero-ligand-gap drop-in replacement for `build_dfire_energy_fn` (and `TmolProteinProteinScorer.score_batch()` supports vectorized rigid-body swarm scoring):

```python
from openmm_dock.glowworm_swarm import GSOParameters, GlowwormSwarmOptimizer
from openmm_dock.tmol_scoring import (
    TmolProteinProteinScorer,
    build_tmol_protein_protein_energy_fn,
)

energy_fn, lig_local = build_tmol_protein_protein_energy_fn(
    "test_examples/protein_protein_1brs/barnase_receptor.pdb",
    "test_examples/protein_protein_1brs/barstar_ligand.pdb",
    mode="interface",
)

gso = GlowwormSwarmOptimizer(energy_fn, GSOParameters())
# Or batch-evaluate rigid-body poses directly:
pp_scorer = TmolProteinProteinScorer(
    "test_examples/protein_protein_1brs/barnase_receptor.pdb",
    "test_examples/protein_protein_1brs/barstar_ligand.pdb",
    mode="interface",
)
batch_scores = pp_scorer.score_batch(translations_B3, quats_xyzw_B4)
```

### 6.5 CLI Integration (`omm-dock`)

The optional flags `--tmol-rescore`, `--tmol-sort-by {tmol_inter,tmol_total,consensus,openmm}` (default: `tmol_inter`), and `--tmol-repack` are supported across `score`, `minimize`, `dock`, `mc`, and `ga` subcommands (strictly lazy-imported only when passed):

```bash
# Dock with OpenMM, then batch-rescore and consensus-rank poses with tmol Beta2016
omm-dock dock -r test_examples/score/cavity.prm -i test_examples/score/ii.sd \
    -o docked_tmol.sdf -n 10 --tmol-rescore --tmol-sort-by consensus

# Repack pocket sidechains and batch-rescore the repacked complex
omm-dock score -r test_examples/score/cavity.prm -i test_examples/score/xtal-lig.sd \
    -o repacked_scored.sdf --tmol-repack --tmol-rescore
```

`--tmol-rescore` writes `SCORE.TMOL.TOTAL`, `SCORE.TMOL.INTER`, per-term `SCORE.TMOL.*` tags (and `SCORE.TMOL.CONSENSUS_RANK` when `--tmol-sort-by consensus` is selected); `--tmol-repack` writes `SCORE.TMOL.REPACK_BEFORE`, `SCORE.TMOL.REPACK_AFTER`, and `SCORE.TMOL.REPACKED_RESIDUES` and propagates the repacked receptor (heavy + H) coordinates into `--tmol-rescore` when both flags are combined.

---

## 7. References

1. Leaver-Fay, A., Didi, K., Baker, D., DiMaio, F., *et al.* (2026). *tmol: a GPU-accelerated implementation of the Rosetta energy function for machine learning.* [arXiv:2611.21857](https://arxiv.org/abs/2611.21857) · [RosettaCommons/tmol](https://github.com/RosettaCommons/tmol) · [tmol Documentation](https://rosettacommons.github.io/tmol/latest/).
2. Park, H., Zhou, G., Baek, M., Baker, D., & DiMaio, F. (2021). *Force Field Optimization Guided by Small Molecule Crystal Lattice Data Enables Consistent Sub-Angstrom Protein–Ligand Docking.* J. Chem. Theory Comput., 17(3), 2000–2010 (RosettaGenFF / `gen_bonded`).
3. Alford, R. F., *et al.* (2017). *The Rosetta All-Atom Energy Function for Macromolecular Modeling and Design.* J. Chem. Theory Comput., 13(6), 3031–3048 (REU calibration & `beta_nov16`).
4. OpenMM PyTorch plugin (`PythonTorchForce` & deprecated `TorchForce`): [openmm/openmm-torch](https://github.com/openmm/openmm-torch).
5. OpenMM DLPack extension: [SSAGESLabs/openmm-dlext](https://github.com/SSAGESLabs/openmm-dlext).
