# OpenMM Docking Suite (`openmm-dock`)

A GPU-accelerated molecular docking, scoring, enhanced sampling, and induced-fit refinement framework implemented in **OpenMM** — with optional [**RosettaCommons/tmol**](https://github.com/RosettaCommons/tmol) (`beta2016` / `RosettaGenFF`) integration for all-atom Rosetta scoring, GPU/Metal-batched pose ranking, Dunbrack pocket sidechain repacking, and differentiable refinement.

`openmm-dock` ports the empirical scoring philosophy of [rDock (RiboDock)](https://github.com/CBDD/rDock) into OpenMM custom forces and expands it with internal-coordinate torsion kinematics, macrocycle inverse kinematics, pocket sidechain flexibility, swarm/metadynamics enhanced sampling, protein–protein Glowworm Swarm Optimization (GSO), and native `tmol` induced-fit coupling — supporting proteins, RNA/DNA aptamers, explicit flexible waters, pharmacophore restraints, MCS-tethered docking, covalent adducts, and macrocycles.

* **Architecture Deep-Dive:** [docs/TECHNICAL_DEEPDIVE.md](docs/TECHNICAL_DEEPDIVE.md)
* **`tmol` Integration Guide:** [docs/TMOL_INTEGRATION.md](docs/TMOL_INTEGRATION.md)
* **Macrocycle Permeability Handbook:** [docs/PERMEABILITY_MODEL.md](docs/PERMEABILITY_MODEL.md)

---

## 🎬 Visual Showcase (12 Animated Real-Physics Movies)

All **12 inline animated movies** (3 headline movies below + **9 modality-specific movies embedded across Levels 1–4**) are generated directly from live OpenMM + `tmol` runs via 5 reproducible scripts in `scripts/`: [`generate_readme_movies.py`](scripts/generate_readme_movies.py), [`generate_classical_movies.py`](scripts/generate_classical_movies.py), [`generate_kinematics_rna_movies.py`](scripts/generate_kinematics_rna_movies.py), [`generate_metadynamics_movies.py`](scripts/generate_metadynamics_movies.py), and [`generate_extra_movies.py`](scripts/generate_extra_movies.py).

### 1. Induced-Fit Macrocycle Docking: OpenMM ↔ `tmol` Pocket Repacking (`6Z6A + Q9E`)
KEAP1 bound to the 64-atom macrocycle Q9E cycling through **Initial Crystal → `tmol` Dunbrack Pocket Repack → OpenMM Ligand Minimization → Cycle 2 Repack → `tmol` Cartesian Minimization**. Pocket sidechains (`ARG380` 3.09 Å, `GLN530` 2.85 Å, `TYR334` 2.68 Å) swing cleanly out of steric clashes while frozen non-pocket atoms drift `< 1e-5 Å`, lowering Rosetta `beta2016` total energy from **`+19.9 → -116.2 REU`** (`R↔L` interface **`-15.9 → -25.4 REU`**) and OpenMM score from **`-225.4 → -241.1 kcal/mol`**.

![Induced-Fit Macrocycle Docking (KEAP1 6Z6A + Q9E)](docs/media/tmol_induced_fit_6z6a.gif)

### 2. Protein–Protein Docking with `GlowwormSwarmOptimizer` + `tmol` `beta2016` (`1BRS`)
Barnase–Barstar rigid-body docking driven by a 16-glowworm GSO swarm scoring `tmol` `beta2016` interface energies (`TmolProteinProteinScorer`). The tracked mobile partner descends smoothly from **`13.23 Å` (`0.0 REU`)** to **`0.25 Å` (`-48.0 REU`)** straight into the **`-55.9 REU`** native binding funnel.

![Protein-Protein Docking (Barnase-Barstar 1BRS)](docs/media/tmol_ppi_docking_1brs.gif)

### 3. Small-Molecule Kinase Docking + `tmol` Consensus Rescoring (`9Z1L` KIT V654A + BLU-654)
20-generation OpenMM kinematic PSO docking of BLU-654 (`A1CZZ`) into KIT V654A paired with live `TmolBatchRescorer(..., sort_by="consensus")`. The ligand locks onto the crystal overlay (**`5.48 → 0.18 Å`** heavy-atom RMSD) while OpenMM `SCORE` and `tmol` `SCORE.TMOL.INTER` agree strongly on the **Consensus #1** binding pose (**`-334.8 kcal/mol`**, **`-45.2 REU`**).

![Small-Molecule Kinase Docking + tmol Consensus Rescoring (KIT V654A 9Z1L)](docs/media/openmm_docking_pipeline_9z1l.gif)

---

## 💡 Why Isn't Docking a Native Out-of-the-Box Feature in OpenMM?

OpenMM was designed from the ground up as a **molecular dynamics (MD) engine**, which differs from classical docking tools in several fundamental ways:

| Concept | Molecular Dynamics (OpenMM) | Molecular Docking (rDock / Vina) |
| :--- | :--- | :--- |
| **Coordinate Space** | **$3N$ Cartesian Coordinates** ($x, y, z$ for all $N$ atoms; e.g. $\sim 100$ DOFs) | **Internal Torsion Space** ($6$ rigid-body DOFs $+ M$ rotatable bonds; e.g. $10\text{--}15$ DOFs) |
| **Search Engine** | Continuous differential equations ($F = -\nabla V = m\ddot{r}$) using Verlet / Langevin integrators | Discrete stochastic jumps (Metropolis Monte Carlo, Genetic Algorithms, PSO, Simplex) |
| **Energy Function** | Physical Hamiltonians (12-6 LJ, $1/r$ Coulomb, explicit water/PME) | Empirical scoring functions (soft-core 4-8 LJ, screened $\epsilon(r)$, directional H-bonds) |
| **Receptor Potential** | All-atom pairwise interactions $O(N_{\text{rec}} \times N_{\text{lig}})$ | Precalculated 3D potential grids ($O(N_{\text{lig}})$ trilinear / cubic-spline lookups) |
| **Host-Device Latency** | Integrates millions of continuous steps on GPU without CPU sync | Millions of tiny discrete pose evaluations in host memory |

`openmm-dock` bridges both worlds by translating rDock's soft-core scoring terms into separate OpenMM `CustomNonbondedForce` groups and precomputed 3D spline grids (`Continuous3DFunction`), pairing them with internal-coordinate kinematics, cross-ring triangulation, and optional GPU/Metal-batched `tmol` `beta2016` pocket repacking and rescoring.

---

## 🚀 Key Features

* **Decomposed rDock Scoring in OpenMM (`openmm_dock/scoring.py`):** Soft-core 4–8 / 6–9 LJ, distance-dependent dielectric electrostatics ($\epsilon(r) = D \cdot r$), contact & directional H-bonding, polar-clash repulsion, hydrophobic & Gaussian desolvation, and intra-ligand nonbonded strain — each read from its own force group (`SCORE.INTER.VDW`/`POLAR`/`REPUL`/`HYD`/`CONST`/`ROT`).
* **Ligand Structural Integrity & Aromatic Ring Planarity:** Stiff harmonic bonds ($k_b = 500{,}000\text{ kJ/(mol nm}^2)$), angles ($k_\theta = 2000\text{ kJ/(mol rad}^2)$), **cross-ring structural triangulation** (planar deviation $< 0.03\text{ \AA}$), and improper dihedrals.
* **Internal-Coordinate Kinematics & Macrocycle IK:** Exact $SE(3) \times \mathbb{T}^N$ torsion trees (`kinematics.py`), analytical cyclic inverse kinematics for macrocycles (`inverse_kinematics.py`), and pocket sidechain $\chi_1\text{--}\chi_4$ kinematics (`receptor_kinematics.py`).
* **Rich Search & Enhanced Sampling Suite:** Simulated Annealing (`dock`), Genetic Algorithm (`ga`), Monte Carlo Basin-Hopping (`mc`), Vina-style MCM, Unified Kinematic PSO, Multi-Walker & Collaborative Metadynamics, Reference-Free Generalized-CV Funnel Docking, Bridged Two-Stage Blind Docking, Bayesian/Gradient Optimizers, and Protein–Protein Glowworm Swarm Optimization (`glowworm_swarm.py`).
* **Restraints & Specialized Modalities:** Cavity spheres, pharmacophore restraints (`pharma.restr`), flexible tethered crystallographic waters, MCS template tethering (`tether`), covalent warhead docking (`covalent.py`), and RNA/DNA aptamers.
* **Optional Rosetta `tmol` Coupling (`openmm_dock/tmol_*.py`):** Strictly lazy-imported `beta2016` / `RosettaGenFF` scoring (`TmolScore`, `TmolBatchRescorer`), pocket-only Dunbrack sidechain repacking (`TmolSideChainRepacker`), Cartesian/kinematic L-BFGS & `FastRelax` (`TmolRefiner`), alternating OpenMM $\leftrightarrow$ `tmol` induced fit (`TmolInducedFitProtocol`), and native protein–protein scoring (`TmolProteinProteinScorer`).

---

## 📦 Installation

```bash
pip install -e .
```

Core dependencies (`requires-python >= 3.9`): `openmm>=8.0`, `rdkit`, `numpy`, `scipy`, `pandas`.

### Optional Rosetta `tmol` Integration (`beta2016` / `RosettaGenFF`)

For GPU/Metal-accelerated Rosetta `beta2016` / `RosettaGenFF` scoring, batch pose rescoring (`--tmol-rescore`), Dunbrack pocket sidechain repacking (`--tmol-repack`), Cartesian/kinematic refinement, `FastRelax`, and alternating OpenMM $\leftrightarrow$ `tmol` induced fit (requires Python $\ge 3.12$, PyTorch $\ge 2.11$):

```bash
pip install "openmm-dock[tmol]"
# On Linux with NVIDIA CUDA, install matching CUDA PyTorch first, then:
# pip install "tmol[cu12]"   # or "tmol[cu13]"
```

All `tmol` and `torch` imports are strictly lazy, so core `openmm-dock` stays lightweight when installed without `[tmol]`. See [docs/TMOL_INTEGRATION.md](docs/TMOL_INTEGRATION.md) for architecture details, non-double-counting physics, Apple Silicon Metal offload (`TMOL_MPS_OFFLOAD`), and full Python/CLI APIs.

---

## 🧬 `tmol` Visual Benchmarks & Cross-Example Validation

### Cross-Example Benchmark Across All 10 Biological Systems (23/23 Tracked `test_examples/` Directories)

Generated via [`scripts/run_tmol_all_examples_benchmark.py`](scripts/run_tmol_all_examples_benchmark.py) on Apple M4 Pro (Metal offload enabled):

![tmol Cross-Example Benchmark Across All 10 Biological Systems](docs/media/tmol_all_examples_benchmark.png)

<details>
<summary><b>📊 Full 10-System Cross-Example <code>tmol</code> Benchmark Table (click to expand)</b></summary>

| System | `test_examples/` Directories Covered | Blocks | OpenMM `SCORE` (kcal/mol) | `tmol` Inter Pre → Post (REU) | `tmol` Total Pre → Post (REU) | `ΔE_repack` (REU) | Pocket Res | Wall Time | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1BRS Barnase–Barstar (PPI)** | `protein_protein_1brs` | 195 | +2358.26 | `-55.94 → -53.23` | `569.93 → 502.77` | **`-67.16`** | 26 | 1.04s | `ok` |
| **KIT V654A 9Z1L + BLU-654** | `9z1l` | 313 | -284.13 | `-45.01 → -42.99` | `-305.23 → -317.64` | **`-12.41`** | 24 | 1.21s | `ok` |
| **1G9V (Score / Min)** | `score`, `minimize` | 267 | -91.35 | `-41.59 → -42.27` | `799.36 → 715.53` | **`-83.82`** | 34 | 1.57s | `ok` |
| **1G9V (Pharmacophore)** | `pharmacophores` | 267 | -91.35 | `-41.59 → -42.27` | `799.36 → 715.53` | **`-83.82`** | 34 | 0.98s | `ok` |
| **1UYM Hsp90 (Solvent)** | `solvent` | 211 | -210.25 | `-23.27 → -26.89` | `400.45 → 372.78` | **`-27.67`** | 26 | 1.11s | `ok` |
| **Keap1 6Z6A + Q9E (Macrocycle)** | `macrocycle_6z6a` + 8 sibling 6Z6A demos | 286 | +137.95 | `-16.73 → -19.28` | `20.87 → -5.64` | **`-26.51`** | 19 | 1.14s | `ok` |
| **Tethered Dimer** | `tethered` | 914 | +9403.04 | `+5.92 → +6.27` | `2050.06 → 2025.34` | **`-24.71`** | 24 | 2.00s | `ok` |
| **BTK 6DI9 + GJJ [covalent]** | `bridged_two_stage_docking_6di9`, `covalent_docking/6di9`, `kinematic_pso_demo`, `kinematics_workflow`, `receptor_sidechain_kinematics` | 253 | +288.76 | `+380.88 → -2.32` | `342.16 → -61.33` | **`-403.49`** | 23 | 1.47s | `ok_covalent_unlinked`¹ |
| **CDK2 Cys33 [covalent]** | `covalent_docking` | 267 | +1,643,722.51 | `+8270.64 → +6000.07` | `9069.75 → 7125.46` | **`-1944.29`** | 22 | 1.12s | `ok_covalent_unlinked`¹ |
| **1NEM RNA Aptamer [RNA]** | `rna_docking_example` | 23 | -1907.05 | *(receptor-only)* | `97.61` (`na_torsion`) | — | — | 0.32s | `ok_receptor_only_fallback`² |

> ¹ **Covalent adducts (`6DI9`, `CDK2`):** Without an explicit PDB `LINK` record declaring the covalent C–S bond, `tmol` evaluates LJ repulsion across the ~1.8 Å covalent contact (`ok_covalent_unlinked`). For covalent-adduct refinement, use OpenMM's `covalent.py` bond exclusions or supply explicit `LINK` records.
> ² **RNA aptamer (`1NEM` + Neomycin B):** `tmol_bridge.normalize_residue_name()` normalizes rDock Mol2 nucleotide codes (`G5_`, `G10`, `C3_` → `G`, `C`, `A`, `U`), so the 23-nucleotide RNA receptor scores natively in `tmol` (`97.61 REU`, including `SCORE.TMOL.NA_TORSION` and `NA_TORSION_WELL`). The +6 hexacationic aminoglycoside Neomycin B triggers an upstream OpenBabel MMFF94 charge-perception error inside `tmol[ligand]`, so `TmolBatchRescorer` automatically engages its graceful receptor-only fallback (`ok_receptor_only_fallback`).

</details>

### Induced-Fit Dashboard, GPU/Metal Batch Scaling & PyMOL Inspection

Generated via [`test_examples/tmol_integration_demo/run_tmol_demo.py`](test_examples/tmol_integration_demo/run_tmol_demo.py):

![tmol Induced-Fit Dashboard (6Z6A + Q9E & 1BRS Funnel)](test_examples/tmol_integration_demo/tmol_induced_fit_dashboard.png)

![tmol PoseStack Batch Scaling & OpenMM Consensus Rescoring](test_examples/tmol_integration_demo/tmol_batch_and_rescoring.png)

Inspect the initial vs. repacked `6Z6A` pocket sidechains and refined Q9E macrocycle interactively in PyMOL:

```bash
pymol test_examples/tmol_integration_demo/visualize_tmol_repack_pymol.pml
```

---

## 🎓 Educational Walkthrough of All `test_examples/` Cases

Every directory in `test_examples/` is organized below as a 5-level progressive learning path so newcomers can move from basic pose scoring to enhanced sampling, specialized modalities, and hybrid OpenMM + `tmol` induced fit.

### Level 1 — Classical Small-Molecule Docking Basics

*What it teaches:* rDock-style empirical scoring in OpenMM force groups, local L-BFGS energy minimization, explicit crystallographic water mediation, pharmacophore feature restraints, MCS scaffold tethering, and RNA aptamer docking.

| Example Directory | Biological System | Concept & Command |
| :--- | :--- | :--- |
| [`test_examples/score/`](test_examples/score/) | `1G9V` (Protein + Inhibitor) | **Decomposed Pose Scoring (zero movement):** `omm-dock score -r test_examples/score/cavity.prm -i test_examples/score/ii.sd -o scored.sdf` |
| [`test_examples/minimize/`](test_examples/minimize/) | `1G9V` (Protein + Inhibitor) | **Local Cartesian L-BFGS Minimization:** `omm-dock minimize -r test_examples/minimize/cavity.prm -i test_examples/minimize/ii.sd -o minimized.sdf` |
| [`test_examples/solvent/`](test_examples/solvent/) | `1UYM` (Hsp90 + Waters) | **Flexible Active-Site Crystallographic Waters:** `omm-dock dock -r test_examples/solvent/cavity.prm -w test_examples/solvent/test_waters.pdb -i test_examples/solvent/lig.sdf -o solvent_dock.sdf -n 5` |
| [`test_examples/pharmacophores/`](test_examples/pharmacophores/) | `1G9V` (Protein + Restraints) | **Pharmacophore-Constrained Docking (`pharma.restr`):** `omm-dock dock -r test_examples/pharmacophores/cavity.prm -p test_examples/pharmacophores/pharma.restr -i test_examples/pharmacophores/xtal-lig.sd -o pharma_dock.sdf -n 5` |
| [`test_examples/tethered/`](test_examples/tethered/) | Tethered Dimer | **MCS Template-Core Tethered Docking:** `omm-dock tether -r test_examples/tethered/cavity.prm -ref test_examples/tethered/xtal-lig.sd -i test_examples/tethered/query_ligands.sdf -o tethered_dock.sdf -n 5` |
| [`test_examples/rna_docking_example/`](test_examples/rna_docking_example/) | `1NEM` (RNA Aptamer + Neomycin) | **Nucleic-Acid Aptamer Docking:** `omm-dock dock -r test_examples/rna_docking_example/1nem/1nem_rdock.prm -i test_examples/rna_docking_example/1nem/1nem_lig.sd -o rna_dock.sdf -n 5` |

#### 🎥 Explicit Bridging Waters + `tmol` Rescoring (`1UYM` Hsp90)
*What you're seeing / Physics takeaway:* 12 active crystallographic water molecules (`solvent.py`) mediate a growing H-bond network (**`22 → 27`** H-bonds) as the ligand relaxes from **`3.25 Å → 0.25 Å`** RMSD onto the crystal pose (`OpenMM SCORE.INTER → -350.4 kcal/mol`, batched `tmol SCORE.TMOL.INTER → -24.8 REU`).

![Explicit-Water Docking on Hsp90 (1UYM)](docs/media/classical_docking_1g9v_1uym.gif)

#### 🎥 3D Pharmacophore Restraints (`1G9V`)
*What you're seeing / Physics takeaway:* The ligand starts outside all 4 pharmacophore tolerance spheres (**`0/4`** satisfied, `RMSD = 2.98 Å`, `SCORE.RESTR.PHARMA = 32.96 kcal/mol`); OpenMM Langevin annealing + L-BFGS pulls each pharmacophore feature into its sphere (red/amber → emerald green, **`4/4`** satisfied, `SCORE.RESTR.PHARMA = 0.00 kcal/mol`, `SCORE.INTER = -338.7 kcal/mol`, **`RMSD = 0.96 Å`**).

![3D Pharmacophore-Constrained Docking (1G9V)](docs/media/pharmacophore_tethered_docking.gif)

#### 🎥 RNA Aptamer Electrostatic Major-Groove Docking (`1NEM` + Neomycin B `+6`)
*What you're seeing / Physics takeaway:* Hexacationic Neomycin B docks from `7.17 Å` out of the 23-nt RNA hairpin major groove to **`0.25 Å`** crystal RMSD driven by strong electrostatic complementarity (`SCORE.INTER: -1594.9 → -2389.0 kcal/mol`, `POLAR = -2166.3 kcal/mol`), paired with `tmol`'s native RNA `beta2016` breakdown (**`97.61 REU`**, including `na_torsion = +117.2`, `na_torsion_well = +128.1`, `fa_ljatr = -290.0`).

![RNA Aptamer Docking on 1NEM + Neomycin B](docs/media/rna_docking_1nem.gif)

---

### Level 2 — Internal-Coordinate Kinematics, Macrocycles & Pocket Flexibility

*What it teaches:* Why docking searches in $6 + N_{\text{torsions}}$ internal coordinates instead of $3N$ Cartesian space (guaranteeing $0.000\text{ \AA}$ bond/angle distortion), analytical loop-closure inverse kinematics for cyclic macrocycles, collective-variable geometry descriptors ($R_g$, $\kappa^2$, Cremer–Pople puckering), and receptor $\chi_1\text{--}\chi_4$ sidechain kinematics.

| Example Directory | Biological System | Concept & Command |
| :--- | :--- | :--- |
| [`test_examples/kinematics_workflow/`](test_examples/kinematics_workflow/) | `6DI9` (BTK + GJJ) | **Forward-Kinematics Torsion Tree Sweep:** `python test_examples/kinematics_workflow/run_kinematics_demo.py` |
| [`test_examples/kinematic_pso_demo/`](test_examples/kinematic_pso_demo/) | `6DI9` (BTK + GJJ) | **Internal-Coordinate Particle Swarm Optimization:** `python test_examples/kinematic_pso_demo/run_pso_demo.py` |
| [`test_examples/receptor_sidechain_kinematics/`](test_examples/receptor_sidechain_kinematics/) | `6DI9` (BTK Pocket) | **Pocket Sidechain $\chi_1\text{--}\chi_4$ Forward Kinematics:** `python test_examples/receptor_sidechain_kinematics/run_sidechain_kinematics_demo.py` |
| [`test_examples/macrocycle_6z6a/`](test_examples/macrocycle_6z6a/) | `6Z6A` (KEAP1 + Q9E) | **Macrocycle Inverse Kinematics, Two-Tier & Unified PSO:** `python test_examples/macrocycle_6z6a/run_6z6a_ik_demo.py` & `run_unified_pso_demo.py` |
| [`test_examples/macrocycle_cv_benchmark/`](test_examples/macrocycle_cv_benchmark/) | `6Z6A` (Q9E Macrocycle) | **Macrocycle Collective-Variable & PMI Shape Benchmark:** `python test_examples/macrocycle_cv_benchmark/run_cv_benchmark.py` |

#### 🎥 Macrocycle Inverse Kinematics + Receptor $\chi_1\text{--}\chi_4$ FK (`6Z6A + Q9E`)
*What you're seeing / Physics takeaway:* `TwoTierMacrocycleEngine` (12-membered ring, 10 ring IK joints + 9 exocyclic FK joints) coupled with `ReceptorSideChainKinematics` (7 active-site residues / 14 $\chi$ hinges) breathes and flexes continuously while damped-least-squares loop closure keeps the `1.502 Å` closure bond sealed to **`max |Δ| = 0.000076 Å`** (zero ring breaking), scored live by OpenMM (`-225.8` to `-39.8 kcal/mol`) and domain-split `tmol` `TmolScore(mode="receptor")` (`0.0` to `+405.6 REU`).

![Macrocycle Inverse Kinematics & Receptor Sidechain FK (6Z6A + Q9E)](docs/media/kinematics_macrocycle_ik_6z6a.gif)

#### 🎥 Macrocycle Conformational Sampling & Live PMI Shape Triangle (`6Z6A` Q9E)
*What you're seeing / Physics takeaway:* **54 diverse ring-closed macrocycle conformers** (`max IK gap = 0.00008 Å`) traverse the normalized Principal Moments of Inertia triangle (`NPR1 ∈ [0.25, 0.68]`, `NPR2 ∈ [0.61, 0.96]`, `Rg ∈ [4.13, 5.32] Å`, strain `[-9.5, +49.1] kcal/mol`) from Rod toward Disc/Globular space, highlighting the bioactive crystal conformation (`NPR1 = 0.44`, `NPR2 = 0.88`, `Rg = 4.40 Å`).

![Macrocycle Conformational Sampling & PMI Shape Triangle (Q9E)](docs/media/macrocycle_cv_pmi_6z6a.gif)

![Macrocycle Collective Variable Benchmark (Q9E)](test_examples/macrocycle_cv_benchmark/cv_benchmark_comparison.png)

<details>
<summary><b>📈 View Principal Moments of Inertia (PMI) Triangular Shape Space Comparison</b></summary>

![Macrocycle PMI Triangular Comparison](test_examples/macrocycle_cv_benchmark/pmi_triangular_comparison.png)

</details>

---

### Level 3 — Enhanced Sampling, Metadynamics & Blind Two-Stage Docking

*What it teaches:* Escaping surface decoy traps with history-dependent Gaussian metadynamics biases, multi-walker and 2D collaborative free-energy reconstruction, reference-free universal funnel CVs, and two-stage blind global ingress → induced-fit pocket refinement.

| Example Directory | Biological System | Concept & Command |
| :--- | :--- | :--- |
| [`test_examples/macrocycle_metadynamics_6z6a/`](test_examples/macrocycle_metadynamics_6z6a/) | `6Z6A` (KEAP1 + Q9E) | **Single-Walker Kinematic Metadynamics:** `python test_examples/macrocycle_metadynamics_6z6a/run_metadynamics_macrocycle_demo.py` |
| [`test_examples/macrocycle_swarm_metadynamics_6z6a/`](test_examples/macrocycle_swarm_metadynamics_6z6a/) | `6Z6A` (KEAP1 + Q9E) | **Multi-Walker Swarm Metadynamics + Per-Residue Energy Footprint:** `python test_examples/macrocycle_swarm_metadynamics_6z6a/run_swarm_metadynamics_demo.py` |
| [`test_examples/collaborative_metadynamics_6z6a/`](test_examples/collaborative_metadynamics_6z6a/) | `6Z6A` (KEAP1 + Q9E) | **2D Collaborative Metadynamics Free-Energy Surface:** `python test_examples/collaborative_metadynamics_6z6a/run_collaborative_metadynamics_demo.py` |
| [`test_examples/generalized_cv_docking_6z6a/`](test_examples/generalized_cv_docking_6z6a/) | `6Z6A` (KEAP1 + Q9E) | **Reference-Free Universal Binding-Funnel CV Docking:** `python test_examples/generalized_cv_docking_6z6a/run_generalized_cv_demo.py` |
| [`test_examples/blind_global_docking_6z6a/`](test_examples/blind_global_docking_6z6a/) | `6Z6A` (KEAP1 + Q9E) | **Blind Global Docking (unaligned start outside pocket):** `python test_examples/blind_global_docking_6z6a/run_blind_global_docking_demo.py` |
| [`test_examples/bridged_two_stage_docking_6z6a/`](test_examples/bridged_two_stage_docking_6z6a/) | `6Z6A` (KEAP1 + Q9E) | **Bridged Two-Stage Docking (Stage 1 Ingress → Stage 2 Induced Fit):** `python test_examples/bridged_two_stage_docking_6z6a/run_bridged_two_stage_demo.py` |
| [`test_examples/bridged_two_stage_docking_6di9/`](test_examples/bridged_two_stage_docking_6di9/) | `6DI9` (BTK + 41 Å GJJ) | **Bridged Two-Stage Docking on Elongated BTK Inhibitor:** `python test_examples/bridged_two_stage_docking_6di9/run_bridged_6di9_demo.py` |

#### 🎥 Multi-Walker Swarm Metadynamics: Live 2D Free-Energy Surface Reconstruction (`6Z6A + Q9E`)
*What you're seeing / Physics takeaway:* `SwarmMetadynamicsEngine` deploys **15 coupled walkers** across 36 DOFs (4 ring IK + 9 exo FK + 17 pocket $\chi$ joints) for 24 iterations, depositing **180 Well-Tempered Gaussian hills** ($\gamma = 5.0$) that visibly carve the 2D Free-Energy Surface $F(\text{RMSD}, d_{\text{ARG415-O28}})$ down to **`-20.6 kcal/mol`** around the `~1.0 Å` native basin while walkers escape visited traps.

![Multi-Walker Swarm Metadynamics Live 2D FES (6Z6A + Q9E)](docs/media/metadynamics_fes_6z6a.gif)

#### 🎥 Automated Bridged Two-Stage Blind Docking: Bulk Solvent → `5.0 Å` Ingress Gate → Induced-Fit (`6Z6A + Q9E`)
*What you're seeing / Physics takeaway:* `BridgedTwoStageDockingEngine` launches inverted Q9E in bulk solvent (**`COM = 18.6 Å`** from pocket center), flies across KEAP1's $\beta$-propeller cleft through the automated **`5.0 Å` Ingress Gate (`PASSED` at `4.7 Å`)** with dynamic full-protein → pocket camera zoom, then unlocks 14 pocket sidechains (31 $\chi$ joints) + `tmol` repack/Cart-Min (`+375.7 → -100.8 REU`) + OpenMM polish to reach **`COM = 2.4 Å`** and **`-250.9 kcal/mol`**.

![Bridged Two-Stage Blind-to-Induced-Fit Docking (6Z6A + Q9E)](docs/media/bridged_blind_docking_6z6a.gif)

![2D Collaborative Metadynamics Free-Energy Surface (6Z6A)](test_examples/collaborative_metadynamics_6z6a/collaborative_2d_fes_contour.png)

![Bridged Two-Stage Blind-to-Induced-Fit Transition (6Z6A)](test_examples/bridged_two_stage_docking_6z6a/bridged_docking_stage_transition.png)

<details>
<summary><b>📈 View Additional Level 3 Free-Energy & Convergence Plots (6Z6A & 6DI9)</b></summary>

![Universal Reference-Free Binding Funnel FES (6Z6A)](test_examples/generalized_cv_docking_6z6a/universal_binding_funnel_fes.png)

![Multi-Walker Swarm Metadynamics FES (6Z6A)](test_examples/macrocycle_swarm_metadynamics_6z6a/free_energy_surface.png)

![Per-Residue Energy Footprint (6Z6A)](test_examples/macrocycle_swarm_metadynamics_6z6a/per_residue_energy_footprint.png)

![Collaborative Metadynamics Convergence (6Z6A)](test_examples/collaborative_metadynamics_6z6a/collaborative_convergence.png)

![Blind Global Docking Convergence (6Z6A)](test_examples/blind_global_docking_6z6a/blind_docking_convergence.png)

![Bridged Two-Stage Docking on 41 Å BTK Inhibitor (6DI9)](test_examples/bridged_two_stage_docking_6di9/bridged_6di9_stage_transition.png)

</details>

---

### Level 4 — Specialized Targets (Kinase `9Z1L`, Covalent, Protein–Protein, Pluggable Optimizers)

*What it teaches:* Multi-method kinase benchmarking (`9Z1L` KIT V654A + BLU-654), covalent warhead reaction-distance restraints (`CYS481` / `CYS33`), rigid-body protein–protein Glowworm Swarm Optimization (OpenMM / DFIRE / `tmol`), composable `CompositeScoringFunction` + GP Bayesian / Adam / L-BFGS optimization, and scoring-weight hyperparameter tuning.

| Example Directory | Biological System | Concept & Command |
| :--- | :--- | :--- |
| [`test_examples/9z1l/`](test_examples/9z1l/) | `9Z1L` (KIT V654A + BLU-654) | **Full Multi-Method Kinase Benchmark** (PSO, MetaD, Blind, Pharmacophore, Solvent, Kinematics): `python test_examples/9z1l/run_pso_demo.py` & `run_blind_docking_demo.py` |
| [`test_examples/covalent_docking/`](test_examples/covalent_docking/) | `CDK2` Cys33 & `6DI9` BTK Cys481 | **Covalent Warhead Docking (`--covalent-res`):** `bash test_examples/covalent_docking/run_covalent_docking.sh` & `bash test_examples/covalent_docking/6di9/run_6di9_demo.sh` |
| [`test_examples/protein_protein_1brs/`](test_examples/protein_protein_1brs/) | `1BRS` (Barnase–Barstar) | **Protein–Protein Glowworm Swarm Optimization (GSO):** `python test_examples/protein_protein_1brs/run_gso_docking_demo.py` |
| [`test_examples/pluggable_optimization_demo/`](test_examples/pluggable_optimization_demo/) | `6Z6A` (KEAP1 + Q9E) | **Pluggable `CompositeScoringFunction` + GP Bayesian / Gradient Optimizers:** `python test_examples/pluggable_optimization_demo/run_pluggable_optimization_demo.py` |
| [`test_examples/scoring_optimizer/`](test_examples/scoring_optimizer/) | Multi-target CLI | **Scoring-Function Weight Optimization Package:** `python -m test_examples.scoring_optimizer.cli --help` |

#### 🎥 Covalent Warhead Docking (`6DI9` BTK Cys481 + `GJJ`)
*What you're seeing / Physics takeaway:* Automated acrylamide warhead perception (`covalent.py`, electrophile atom `19`, target $r_0 = 1.82\text{ \AA}$) smoothly guides the reactive carbon from **`5.61 Å → 1.87 Å`** into the emerald `1.82 ± 0.2 Å` covalent reaction zone of `Cys481 SG` while non-bonded `SCORE.INTER` improves from **`-127.5 → -160.2 kcal/mol`**.

![Covalent Warhead Docking on BTK Cys481 (6DI9 + GJJ)](docs/media/covalent_docking_6di9.gif)

#### 🎥 Pluggable Hybrid `OpenMM + tmol` Scoring with GP `BayesianKinematicOptimizer` (`6Z6A + Q9E`)
*What you're seeing / Physics takeaway:* **28 real Matérn-5/2 Expected Improvement evaluations** over coupled pocket-depth + `ARG415 χ₄` DOFs collapse the Gaussian Process uncertainty band $\mu(x) \pm 2\sigma(x)$ from `EXPLORE` to `EXPLOIT`, driving the domain-split `CompositeScoringFunction([OpenMMPhysicalScore, TmolScore(mode="receptor")])` from **`-18.53 → -125.34`** at $x^* = -0.26\text{ \AA}$ (`OpenMM = -150.1 kcal/mol` + `tmol ΔE_rec = +24.7 REU`).

![Pluggable Hybrid OpenMM + tmol GP Bayesian Optimization (6Z6A)](docs/media/pluggable_bayesian_opt_6z6a.gif)

*(See also the headline movies at the top of this README for **KIT V654A `9Z1L` + `tmol` Consensus Rescoring** and **Barnase–Barstar `1BRS` Protein–Protein GSO Docking**.)*

![KIT V654A (9Z1L) Blind Docking Convergence](test_examples/9z1l/blind_docking_convergence.png)

---

### Level 5 — Hybrid OpenMM + `tmol` (Rosetta in PyTorch) Workflows

*What it teaches:* Closing `openmm-dock`'s missing receptor-internal energy gap via domain-split `CompositeScoringFunction([OpenMMPhysicalScore, TmolScore(mode="receptor")])` (zero double-counting), GPU/Metal-batched `PoseStack` rescoring & consensus ranking, pocket-only Dunbrack repacking, Cartesian/kinematic minimization, `FastRelax`, and alternating induced-fit docking.

| Example / Script | Biological Systems | Concept & Command |
| :--- | :--- | :--- |
| [`test_examples/tmol_integration_demo/`](test_examples/tmol_integration_demo/) | `6Z6A`, `1BRS`, `1G9V` | **End-to-End `tmol` Visual Demo + PyMOL Pocket Inspection:** `python test_examples/tmol_integration_demo/run_tmol_demo.py` |
| [`scripts/run_tmol_all_examples_benchmark.py`](scripts/run_tmol_all_examples_benchmark.py) | All 10 Systems (23 Dirs) | **Cross-Example `tmol` Benchmark Suite:** `python scripts/run_tmol_all_examples_benchmark.py` |
| [`scripts/generate_readme_movies.py`](scripts/generate_readme_movies.py) | `6Z6A`, `1BRS`, `9Z1L` | **Headline Animated GIF Generator (3 movies):** `python scripts/generate_readme_movies.py` |
| [`scripts/generate_classical_movies.py`](scripts/generate_classical_movies.py) | `1UYM`, `6DI9` | **Solvent & Covalent Animated GIF Generator (2 movies):** `python scripts/generate_classical_movies.py` |
| [`scripts/generate_kinematics_rna_movies.py`](scripts/generate_kinematics_rna_movies.py) | `6Z6A`, `1NEM` | **Macrocycle IK & RNA Aptamer GIF Generator (2 movies):** `python scripts/generate_kinematics_rna_movies.py` |
| [`scripts/generate_metadynamics_movies.py`](scripts/generate_metadynamics_movies.py) | `6Z6A` | **Swarm MetaD FES & Bridged Blind GIF Generator (2 movies):** `python scripts/generate_metadynamics_movies.py` |
| [`scripts/generate_extra_movies.py`](scripts/generate_extra_movies.py) | `1G9V`, `6Z6A` | **Pharmacophore, PMI Triangle & GP BO GIF Generator (3 movies):** `python scripts/generate_extra_movies.py` |

```bash
# CLI: Dock with OpenMM, then batch-rescore & consensus-rank with tmol beta2016
omm-dock dock -r test_examples/score/cavity.prm -i test_examples/score/ii.sd \
    -o docked_tmol.sdf -n 10 --tmol-rescore --tmol-sort-by consensus

# CLI: Repack pocket sidechains with tmol Dunbrack packer and rescore
omm-dock score -r test_examples/score/cavity.prm -i test_examples/score/xtal-lig.sd \
    -o repacked_scored.sdf --tmol-repack --tmol-rescore
```

---

## 🧪 Macrocycle Permeability Physics Model (Multi-Tier OpenMM + `tmol` + AIMNet2)

Beyond docking and pocket repacking, `openmm_dock.permeability` provides a **6-tier physics-grounded passive permeability engine** combining RDKit `ETKDGv3` macrocycle conformer ensembles, OpenMM OBC2 dielectric-switching ($\epsilon = 78.5 \leftrightarrow 2.0$) relaxation, batched Rosetta `tmol` `beta2016` H-bonding/solvation, **AIMNet2 ($\omega$B97M-D3/def2-TZVPP)** 3D QM-ESP $\sigma$-profiles & `aim` latent embeddings, an anisotropic **3-zone IMM1/PPM implicit lipid bilayer slab**, and adaptive bRo5 `MacrocycleInverseKinematics` refinement.

* **Full Architecture, Benchmarks & Python API:** [docs/PERMEABILITY_MODEL.md](docs/PERMEABILITY_MODEL.md)
* **Visuals Generator:** [`scripts/generate_permeability_visuals.py`](scripts/generate_permeability_visuals.py)

![Chameleonic Macrocycle Membrane Translocation (Azithromycin MC-0088)](docs/media/macrocycle_chameleonicity_permeability.gif)

![Multi-Tier Macrocycle Permeability Pareto & Unseen-Cluster Validation Dashboard](docs/media/permeability_pareto_dashboard.png)

* **Strict Unseen-Scaffold Validation (`Butina T >= 0.4`):** On 22 unseen test clusters (`N = 101`), pure 2D descriptors collapse (`ρ = 0.064, R² = -0.071`), whereas **Fast 3D Chameleonicity (`tier1`)** reaches **`ρ = 0.275, AUC = 0.632, EF20 = 1.50×`** (`bRo5 = 0.301, Neutral = 0.496`), **`tier2_flagship`** leads on `Charged pH 7.4` (`ρ = 0.417`, bootstrap `p = 0.045` vs Pure 2D) and transfers zero-shot to **157 unseen passive Caco-2 living-cell measurements** (**`ρ = 0.400, ROC-AUC = 0.734`**; `tier0` **`ρ = 0.428, ROC-AUC = 0.748`**), with **14 / 15** top test drivers coming from 3D/QM-ESP/IMM1-Slab physics.

---

## 🐍 Python API Quickstart

### Standard OpenMM Docking

```python
from openmm_dock import DockingEngine, CavityDefinition, SDFParser

cavity = CavityDefinition.from_prm_file("test_examples/score/cavity.prm")
engine = DockingEngine(receptor_path="test_examples/score/receptor.mol2", cavity=cavity)
ligand = SDFParser.load_molecules("test_examples/score/ii.sd")[0]

scores = engine.score(ligand)
min_result = engine.minimize(ligand)
docked_poses = engine.dock_simulated_annealing(ligand, n_runs=10)
print(f"Top Docked Pose Score: {docked_poses[0].score:.3f} kcal/mol")
```

### Hybrid OpenMM ↔ `tmol` Induced-Fit & Batch Rescoring

```python
from openmm_dock.tmol_refine import TmolInducedFitProtocol
from openmm_dock.tmol_scoring import TmolBatchRescorer

# 1. Batch-rescore OpenMM poses with tmol beta2016 + consensus rank fusion
rescorer = TmolBatchRescorer(receptor="test_examples/score/receptor.mol2")
ranked = rescorer.rescore_results(docked_poses, sort_by="consensus")

# 2. Alternating OpenMM ligand minimization <-> tmol Dunbrack pocket repacking
protocol = TmolInducedFitProtocol(engine=engine, pocket_radius=5.0)
ifd_result = protocol.run(ligand, n_cycles=2, refine_mode="repack", seed=42)
print(ifd_result.cycle_history)
```

---

## 🔬 Running the Test Suite

```bash
pytest -v tests/
```

The suite covers core OpenMM parsers, cavity/grid/force-group scoring, covalent docking, gradient/Bayesian/metadynamics optimizers, and all `tmol` bridge/scoring/refinement/CLI integration tests (gated cleanly via `pytest.importorskip("tmol")` when `[tmol]` is not installed).
