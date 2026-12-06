# Designing Cell-Permeable Macrocycles: A Project-Stage Medicinal Chemistry Playbook

> **Audience:** Medicinal Chemists, Drug-Discovery Project Leaders, and Computational Chemists supporting active macrocycle campaigns.
> **Companion Technical Manuscript:** [3D_MACROCYCLE_PERMEABILITY_MANUSCRIPT.pdf](3D_MACROCYCLE_PERMEABILITY_MANUSCRIPT.pdf) (full equations, bootstrap proofs, OpenMM metadynamics, and hydration thermodynamics).

---

## Executive Cheat Sheet — Five Rules to Carry Into Project Meetings

| Milestone / Metric | Verified Performance | Operational Takeaway |
| :--- | :---: | :--- |
| **New Series Triage ($m = 0$ lab data)** | **91.8%** quadrant acc ($\rho = +0.800$ zero-fit) | Screen virtual cores with `IMM1-GB PMF` before making a single compound. |
| **Series Calibration ($m = 3\text{–}5$ anchors)** | **RMSE 0.566–0.571** (`−0.201` on high-bias series) | Measure 3–5 early analogs & apply shrunk Empirical-Bayes shift (never raw 1-pt shift!). |
| **Stereoisomer & N-Methylation Cliffs** | **91.0%** (`HCT_asym1`) / **75.9%** (`PhysRes` stereo) | Rank D/L flips & selective N-Me targets via worst exposed donor `q²/B`. |
| **Zero-Shot Caco-2 & MDCK Transfer** | **0.88 AUC** passive Caco-2; **$\rho = 0.67\text{–}0.71$** MDCK | Passive ranking transfers zero-shot; anchor 2–5 cellular points & separate P-gp efflux (`ER > 2`). |

1. **Never reject a bRo5 macrocycle on 2D TPSA alone:** `MC-0141` (TPSA = 241.8 Å², Ring 24) crosses **635× faster** than unshielded `MC-2692` (TPSA = 186.3 Å²).
2. **Fix the single worst exposed N–H / O–H first:** One naked amide proton costs ~8–9 kcal/mol; selectively N-methylating or folding the highest `q²/B` donor unlocks 10–32× gains.
3. **Stop stripping polarity above `cLogP ~ 4.5–5.0`:** PAMPA peaks at `cLogP 4.5–5.0` (`-5.61`) and turns downward above `5.0` (`ρ_cLogP = -0.253`) as lipid-core trapping grows 16× deeper.
4. **Watch pH 7.4 basic amines (`q74 ≥ +2/+3`):** Adding a second basic nitrogen (e.g., piperazine tail) can drop permeability 125× with minimal TPSA change.
5. **Calibrate new series with 2–5 lab points using Empirical-Bayes shrinkage (`w_2=0.42, w_3=0.52, w_5=0.65`)** — never blindly shift by 1 noisy point (`w=1` spikes RMSE to `0.754`!).

---

## 1. Strategic Project-Stage Playbook: Which Tool to Run and When

![Figure 1: Strategic 3D Permeability Deployment Across Macrocycle Drug Discovery](media/medchem_playbook/figM1_drug_discovery_workflow.png)

*Figure 1 (PaperBanana Strategic Workflow). Stage-by-stage deployment from zero-shot Hit & Series Triage through Empirical-Bayes Lead Calibration, Atomic 3D SAR Editing, and Cellular Caco-2/MDCK Translation.*

| Discovery Stage | Med-Chem Question | Recommended Tool | Verified Accuracy | Go / No-Go Rule |
| :--- | :--- | :--- | :--- | :--- |
| **1. Hit & Series Triage ($m=0$)** | Which virtual macrocycle core has a permeable baseline? | `IMM1-GB PMF` (Zero-Fit) | **91.8%** triage acc; **$\rho = +0.800$** (73 ref cpds) | Advance: `Barrier < 11`, `Trap < 1.5`; Kill/Redesign: `Barrier > 15` or `Trap > 2.5`. |
| **2. Early Lead-Op ($m=2\text{–}5$)** | How do we rank 100 side-chain ideas with accurate absolute `Log Peff`? | `PhysRes_3D_GeoGNN_v2` / `3D_Combo_Cal_RMSE` + **EB Shift** | **RMSE 0.566–0.571** (`−0.201` on high-bias series) | Measure 3 early analogs $\to$ apply EB shift ($w_3 = 0.52$) $\to$ rank full library. |
| **3. Atomic SAR Editing** | Which 1 of 5 amide NHs to N-Me, or which D/L isomer folds best? | `HCT_asym1_kT40` + per-atom `q²/B` | **91.0%** (89 conf. cliffs); **75.9%** (29 stereo cliffs) | Target the single highest `q²/B` NH; synthesize top-2 edits dropping barrier $\ge 1.5$ kcal/mol. |
| **4. Cellular Gate (Caco-2/MDCK)** | Does passive ranking hold in cells, or is P-gp efflux blocking flux? | `IMM1-GB PMF` + `3D_Combo_Rank` + pH 7.4 / `ER` | **0.88 AUC** passive Caco-2; **$\rho = 0.67\text{–}0.71$** MDCK | Anchor +0.3 to +1.0 log cellular offset; if `ER > 2`, separate P-gp SAR from passive flux. |

---

## 2. Four Iconic Macrocycles Every Med Chemist Should Memorize

![Figure 2: Four Macrocycle Permeability Archetypes with Highlighted RDKit Structures](media/medchem_playbook/figM3_rdkit_four_archetypes.png)

*Figure 2 (Verified RDKit Archetype Gallery). Coral = H-bond donors (`NH/OH`); sky blue = polar HBA/amines; amber = greasy trap chain. `MC-0141` (TPSA 241.8 Å²) crosses 635× faster than polar brick `MC-2692` and 322× faster than lipophilic trap `MC-4998` (TPSA 25.3 Å²).*

---

## 3. Chemical-Space Traffic-Light & Synthetic Escape Map

![Figure 3: PaperBanana Chemical-Space Traffic-Light and Escape Map](media/medchem_playbook/figM2_medchem_escape_map.png)

![Figure 4: PaperBanana Atomic Diagnostic and SAR Decision Roadmap](media/manuscript_3d/fig6_medchem_sar_roadmap.png)

- **Green Sweet Spot (`Neutral, cLogP 1.5–4.75, HBD ≤ 3`):** Peak permeability (`-5.61`), highest model accuracy (`ρ = 0.71`). Preserve internal IMHB geometry.
- **Lipophilic Trap Zone (`cLogP > 5.0` or `Trap > 2.5`):** Permeability drops sharply (`ρ_cLogP = -0.253`) as lipid-core retention surges 16×. **Do NOT remove more polarity** — trim alkyl/aryl chains or add a shielded ether/pyridine.
- **Polar Exclusion Wall (`HBD ≥ 4` or `HA ≥ 45`):** Steep core barrier (`> 14 kcal/mol`) where every model flattens. Selectively N-methylate the worst `q²/B` donor, add a 1,5-IMHB acceptor, or run a D/L stereocenter scan.
- **pH 7.4 Basic Amine Wall (`q74 ≥ +2/+3`):** Severe unmodeled deprotonation penalty (`Bias +0.35`). Lower amine pK$_a$ (e.g., $\beta$-fluoro, morpholine) or cap to amide/ether.

---

## 4. Real Matched Molecular Pair (MMP) Activity Cliffs (32×, 125×, 385×)

![Figure 5: MCS-Aligned RDKit Matched Molecular Pair Cliffs](media/medchem_playbook/figM4_rdkit_matched_pairs_cliffs.png)

1. **Row 1 — 32× Stereoisomer Cliff (`MC-3451` vs `MC-3443`, identical 2D TPSA = 148.7 Å²):** 2D TPSA ties, Claude GNN inverts (`-0.01`), while `HCT_asym1` (`+1.78 kcal/mol`) and `PhysRes_3D_GeoGNN_v2` call it right.
2. **Row 2 — 125× Dication Cliff (`MC-2237` $q_{74}=+1$ vs `MC-3384` $q_{74}=+2$):** Adding a basic hydroxyethyl-piperazine doubles the IMM1-GB barrier (`2.05 → 4.79 kcal/mol`); `IMM1-GB PMF` ranks this $n=20$ series at `+0.685` vs Claude GNN `-0.649`.
3. **Row 3 — 385× Lipophilic Trap Cliff (`MC-2970` vs `MC-3387`):** Replacing 4-pyridyl (`cLogP 4.59`, `TPSA 76.6`) with p-Cl-phenethyl (`cLogP 5.89`, `TPSA 63.7`) *lowers* TPSA by 12.9 Å² yet crashes flux **385×** due to right-side-of-bell-curve membrane trapping!

---

## 5. Launching a Brand-New Series: 2–5 Lab Anchors Eliminate Scaffold Bias

![Figure 6: Lead-Optimization Calibration Walkthrough on Series MC-2182](media/medchem_playbook/figM5_rdkit_series_calibration_walkthrough.png)

*Figure 6. On Strategy B series `MC-2182` ($n=15$), `PhysRes_3D_GeoGNN_v2` ranks side chains at **$\rho = +0.901$ (`cRMSE = 0.208`)** out of the box but carries a `+0.65` vertical scaffold offset. Measuring 3 anchors (`MC-1702`, `MC-2899`, `MC-3133`) and applying the Empirical-Bayes shift ($w_3 = 0.523$, shift `−0.46`) slashes held-out RMSE from **0.68 → 0.22**.*

| Measured Anchors (`m`) | Shrinkage Weight (`w_m`) | All 75 Series RMSE (`3D_Combo` / `PhysRes`) | High-Bias 19 Series RMSE (`PhysRes`) | Naive Unshrunk (`w = 1`) |
| :---: | :---: | :---: | :---: | :---: |
| `m = 0` | `0.00` | **0.600** / 0.609 | 0.757 | 0.609 |
| `m = 1` | `0.27` | **0.589** / 0.596 | 0.671 | 0.754 *(Noise Spike!)* |
| `m = 2` | `0.42` | **0.582** / 0.589 | 0.619 | 0.666 |
| `m = 3` | `0.52` | **0.574** / 0.580 | 0.596 | 0.624 |
| `m = 5` | `0.65` | **0.566** / 0.571 | **0.556 (−0.201!)** | 0.592 |

---

## 6. Translating From PAMPA to Cellular Assays (Caco-2 & MDCK)

![Figure 7: PaperBanana Zero-Shot PAMPA to Cellular Translation Gate](media/medchem_playbook/figM6_cellular_translation_gate.png)

![Figure 8: Quantitative Zero-Shot Caco-2 and MDCK Performance Across 757 Unseen Macrocycles](media/medchem_playbook/figM7_cross_assay_caco2_mdck.png)

- **Passive Caco-2 (`ER ≤ 2`, $n=77$, 0 cellular training labels):** `3D_Combo_Cal` / `3D_Combo_Rank` hit **ROC-AUC = 0.882 / 0.880** (`r = 0.663 / 0.680`) vs `2D TPSA` AUC `0.718` and `OBC2` AUC `0.690`.
- **Charged Caco-2 Macrocycles ($n=74$):** `OBC2` collapses (`ρ = +0.150`), while `3D_Combo_Cal` (**`+0.649`**) and `PhysRes_3D_GeoGNN_v2` (**`+0.644`, AUC `0.847`**) transfer cleanly.
- **Unseen Patent MDCK Series:** Zero-fit `IMM1-GB PMF` hits **`ρ = +0.714`** (`US20250092063A`, $n=43$) and `HCT_asym1` hits **`+0.702`** (`WO2021108628A1`, $n=40$, bias `-0.01`).
- **Practical Rule:** Expect a `+0.3 to +1.0` log-unit upward shift from PAMPA to Caco-2 (calibrate with 2–5 EB cellular anchors), never pool `A→B` with `B→A`, and treat `ER > 2` as an orthogonal P-gp efflux optimization problem.

---

## 7. Monday-Morning Pre-Synthesis Checklist

1. Run `MacrocyclePermeabilityPredictor(tier="tier2_3d_flagship")` and inspect `imm1gb_pmf_barrier_kcal`, `hbd_max_q2_invB`, and `imm1gb_amph_trap_kcal`.
2. **Lipophilicity Gate:** Green = `cLogP 1.5–4.75`; Red = `cLogP > 5.0` or `Trap > 2.5` (dial cLogP *down*, do NOT cut polarity!).
3. **pH 7.4 Charge Gate:** Green = Neutral (`0`); Amber = Monocation (`+1`); Red = Dication/Polycation (`≥ +2/+3` — attenuate amine pK$_a$ or cap).
4. **Donor/Size Gate:** Green = `HBD ≤ 3`; Red = `HBD ≥ 4` or `HA ≥ 45` (measure early; scan N-Me / IMHB / D-L flips).
5. **Anchor New Series Early:** Apply Empirical-Bayes shrinkage (`w_2=0.42, w_3=0.52, w_5=0.65`) as soon as 2–5 analogs return from PAMPA or Caco-2/MDCK.
