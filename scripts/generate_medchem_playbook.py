#!/usr/bin/env python3
"""
Generate the Standalone Medicinal Chemistry Drug Discovery Playbook
=================================================================
Produces a bench-chemist-first strategic guide (HTML + Markdown; PDF rendered
via headless Chrome) focused 100% on applying 3D macrocycle permeability tools
strategically across real drug discovery projects — with PaperBanana diagrams,
highlighted RDKit molecular galleries, traffic-light decision rules, and
Monday-morning worksheets.

Outputs:
  - docs/MEDCHEM_MACROCYCLE_PERMEABILITY_PLAYBOOK.html
  - docs/MEDCHEM_MACROCYCLE_PERMEABILITY_PLAYBOOK.md
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path("/Users/leelasdodda/Codes/openmm-with-docking")
HTML_OUT = ROOT / "docs/MEDCHEM_MACROCYCLE_PERMEABILITY_PLAYBOOK.html"
MD_OUT = ROOT / "docs/MEDCHEM_MACROCYCLE_PERMEABILITY_PLAYBOOK.md"


HTML_DOC = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Medicinal Chemist's Strategic Playbook: 3D Macrocycle Permeability in Drug Discovery</title>
<style>
  :root {
    --ink: #0f172a;
    --muted: #475569;
    --border: #e2e8f0;
    --bg: #ffffff;
    --teal: #0f766e;
    --teal-bg: #f0fdfa;
    --blue: #1d4ed8;
    --blue-bg: #eff6ff;
    --amber: #c2410c;
    --amber-bg: #fff7ed;
    --red: #dc2626;
    --red-bg: #fef2f2;
    --purple: #6d28d9;
    --purple-bg: #f5f3ff;
    --green: #059669;
    --green-bg: #ecfdf5;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: var(--ink); background: var(--bg); line-height: 1.62;
  }
  .layout { display: grid; grid-template-columns: 245px minmax(0, 1fr); max-width: 1260px; margin: 0 auto; }
  nav.toc {
    position: sticky; top: 0; height: 100vh; overflow-y: auto;
    border-right: 1px solid var(--border); padding: 26px 18px; background: #f8fafc;
  }
  nav.toc h4 { margin: 0 0 12px; font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); }
  nav.toc a {
    display: block; padding: 6px 9px; margin: 2px 0; border-radius: 6px;
    color: var(--ink); text-decoration: none; font-size: 13px; font-weight: 500;
  }
  nav.toc a:hover { background: #e2e8f0; }
  main { padding: 36px 46px 70px; max-width: 980px; }
  .kicker {
    display: inline-block; font-size: 11.5px; font-weight: 800; letter-spacing: 0.08em;
    text-transform: uppercase; color: var(--teal); background: var(--teal-bg);
    border: 1px solid #99f6e4; padding: 4px 10px; border-radius: 999px; margin-bottom: 12px;
  }
  h1 { margin: 0 0 10px; font-size: 30px; line-height: 1.22; letter-spacing: -0.02em; color: var(--ink); }
  .subtitle { font-size: 15.5px; color: var(--muted); margin: 0 0 22px; }
  h2 {
    margin: 34px 0 12px; padding-bottom: 7px; border-bottom: 2px solid #0f766e;
    font-size: 21px; color: var(--ink); letter-spacing: -0.01em;
  }
  h3 { margin: 22px 0 8px; font-size: 16.5px; color: #0f766e; }
  p { margin: 0 0 12px; font-size: 14.5px; }
  li { font-size: 14.3px; margin: 5px 0; }
  ul, ol { margin: 6px 0 14px; padding-left: 22px; }
  code {
    background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 4px;
    padding: 1px 5px; font-size: 0.89em; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  th code {
    background: rgba(255, 255, 255, 0.16); border-color: rgba(255, 255, 255, 0.28);
    color: #ffffff;
  }

  .hero-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 18px 0 24px; }
  .hero-card {
    border: 1px solid var(--border); border-top: 4px solid var(--teal);
    border-radius: 8px; padding: 12px 14px; background: #f8fafc;
  }
  .hero-card.blue { border-top-color: var(--blue); }
  .hero-card.purple { border-top-color: var(--purple); }
  .hero-card.amber { border-top-color: var(--amber); }
  .hero-card .lbl { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; font-weight: 700; color: var(--muted); }
  .hero-card .num { font-size: 23px; font-weight: 800; color: var(--ink); margin: 3px 0; }
  .hero-card .desc { font-size: 12px; color: var(--muted); line-height: 1.38; }

  .rule-box {
    background: var(--teal-bg); border: 1.5px solid #5eead4; border-radius: 10px;
    padding: 16px 20px; margin: 16px 0 22px;
  }
  .rule-box h3 { margin: 0 0 10px; color: #115e59; font-size: 16px; }
  .rule-box ol { margin: 0; }

  .callout {
    border-left: 4px solid var(--blue); background: var(--blue-bg);
    border-radius: 0 8px 8px 0; padding: 13px 17px; margin: 14px 0 18px; font-size: 14px;
  }
  .callout.warn { border-left-color: var(--amber); background: var(--amber-bg); }
  .callout.danger { border-left-color: var(--red); background: var(--red-bg); }
  .callout.green { border-left-color: var(--green); background: var(--green-bg); }

  .fig-block {
    border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px;
    margin: 18px 0 22px; background: #ffffff;
  }
  .fig-block img { width: 100%; height: auto; display: block; border-radius: 6px; }
  .fig-caption { font-size: 12.8px; color: var(--muted); margin-top: 9px; line-height: 1.5; }
  .fig-caption b { color: var(--ink); }

  table { width: 100%; border-collapse: collapse; margin: 14px 0 20px; font-size: 13.2px; }
  th { background: #0f172a; color: #ffffff; text-align: left; padding: 9px 10px; font-weight: 700; }
  td { padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
  tr:nth-child(even) td { background: #f8fafc; }
  .pill {
    display: inline-block; padding: 2px 8px; border-radius: 999px;
    font-size: 11.5px; font-weight: 700; white-space: nowrap;
  }
  .pill.green { background: #dcfce7; color: #166534; }
  .pill.amber { background: #ffedd5; color: #9a3412; }
  .pill.red { background: #fee2e2; color: #991b1b; }
  .pill.blue { background: #dbeafe; color: #1e40af; }

  .two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin: 14px 0 20px; }
  .card { border: 1px solid var(--border); border-radius: 9px; padding: 14px 16px; background: #ffffff; }
  .card h4 { margin: 0 0 8px; font-size: 14.8px; color: var(--ink); }
  .card.green { border-top: 4px solid var(--green); background: #f0fdf4; }
  .card.amber { border-top: 4px solid var(--amber); background: #fffbeb; }
  .card.red { border-top: 4px solid var(--red); background: #fef2f2; }
  .card.purple { border-top: 4px solid var(--purple); background: #faf5ff; }

  .checklist {
    border: 1.5px solid #cbd5e1; border-radius: 10px; padding: 16px 20px; background: #f8fafc;
    margin: 16px 0 24px;
  }
  .checklist h3 { margin: 0 0 10px; color: var(--ink); }
  .checklist li { margin: 7px 0; }

  @media print {
    nav.toc { display: none !important; }
    .layout { display: block; max-width: 100%; }
    main { padding: 0 4px; max-width: 100%; font-size: 11.4px; line-height: 1.46; }
    p, li { font-size: 11.4px; }
    h1 { font-size: 21px; }
    h2 { font-size: 15.8px; margin: 16px 0 8px; break-after: avoid; page-break-after: avoid; }
    h3 { font-size: 13.4px; margin: 12px 0 5px; break-after: avoid; page-break-after: avoid; }
    .hero-grid, .rule-box, .callout, .fig-block, .two-col, .card, .checklist, tr {
      break-inside: avoid; page-break-inside: avoid;
    }
    .hero-card { padding: 8px 10px; }
    .hero-card .num { font-size: 17px; }
    .fig-block { padding: 8px 10px; margin: 10px 0 12px; }
    table { font-size: 9.8px; }
    th, td { padding: 5px 6px; }
    @page { size: letter portrait; margin: 0.45in; }
  }
</style>
</head>
<body>
<div class="layout">
  <nav class="toc">
    <h4>Med-Chem Playbook</h4>
    <a href="#exec">Executive Cheat Sheet</a>
    <a href="#ch1">1. Project Stage Playbook</a>
    <a href="#ch2">2. Four Iconic Macrocycles</a>
    <a href="#ch3">3. Chemical-Space Escape Map</a>
    <a href="#ch4">4. Matched-Pair Activity Cliffs</a>
    <a href="#ch5">5. Launching a New Series (EB)</a>
    <a href="#ch6">6. PAMPA → Caco-2 &amp; MDCK</a>
    <a href="#ch7">7. Monday-Morning Checklist</a>
  </nav>

  <main>
    <div class="kicker">Medicinal Chemistry Drug Discovery Strategy Playbook</div>
    <h1>Designing Cell-Permeable Macrocycles: A Project-Stage Medicinal Chemistry Playbook</h1>
    <p class="subtitle">How to use 3D membrane physics (<code>IMM1-GB PMF</code>), asymmetric Born-radius cliff scoring (<code>HCT_asym1</code>), and <code>PhysRes_3D_GeoGNN_v2</code> strategically from Hit Triage through Lead Optimization and Cellular Caco-2/MDCK Translation — with zero ML jargon and real molecular examples.</p>

    <div class="hero-grid" id="exec">
      <div class="hero-card">
        <div class="lbl">New Series Triage (m = 0)</div>
        <div class="num">91.8%</div>
        <div class="desc">Correct Permeable vs. Impermeable classification across 73 unseen series anchors (<code>IMM1-GB PMF</code>, ρ = +0.800 zero-fit).</div>
      </div>
      <div class="hero-card blue">
        <div class="lbl">Series Anchor Calibration</div>
        <div class="num">−0.20 Log</div>
        <div class="desc">Measuring just 3–5 early analogs slashes high-bias series RMSE from 0.757 → 0.556 (and 0.68 → 0.22 on <code>MC-2182</code>!).</div>
      </div>
      <div class="hero-card purple">
        <div class="lbl">Stereoisomer &amp; N-Me Cliffs</div>
        <div class="num">91.0%</div>
        <div class="desc">Direction accuracy on 89 conformational cliffs (<code>HCT_asym1</code>) and 75.9% on 29 exact 2D-identical stereoisomer pairs.</div>
      </div>
      <div class="hero-card amber">
        <div class="lbl">Zero-Shot Caco-2 / MDCK</div>
        <div class="num">0.88 AUC</div>
        <div class="desc">Passive Caco-2 classification zero-shot from PAMPA (0 cellular labels); ρ = 0.67–0.71 inside unseen MDCK patent series.</div>
      </div>
    </div>

    <div class="rule-box">
      <h3>The Five Rules Every Macrocycle Medicinal Chemist Should Carry Into Project Meetings</h3>
      <ol>
        <li><b>Never reject a bRo5 macrocycle on 2D TPSA alone:</b> A 24-membered ring with <code>TPSA = 242 Å²</code> (<code>MC-0141</code>) crosses membranes <b>635× faster</b> than a smaller unshielded macrocycle (<code>MC-2692</code>, TPSA 186) because internal H-bonds hide its polarity inside the lipid core.</li>
        <li><b>Fix the single worst exposed N–H / O–H first (The Weakest-Link Rule):</b> One naked acidic amide proton costs <b>~8–9 kcal/mol</b> to enter oil. Selectively N-methylating, sterically flanking, or D/L-flipping that single worst donor (highest <code>q²/B</code>) routinely unlocks <b>10–32× permeability gains</b> without touching target-binding groups.</li>
        <li><b>Stop stripping polarity above cLogP ~ 4.5–5.0 (The Lipophilic Trap Paradox):</b> Passive PAMPA permeability peaks at <code>cLogP 4.5–5.0</code> and then <b>drops sharply</b>! Above <code>cLogP 5.0</code>, adding greasy aryl or halophenyl groups traps your lead inside the lipid bilayer (<code>MC-4998</code>, <code>MC-3387</code>: 320–385× slower!).</li>
        <li><b>Watch pH 7.4 basic amines—especially dications and polycations:</b> Adding a second basic amine (e.g., piperazine tail, <code>q74 = +1 → +2</code>) can crush permeability by <b>125×</b> even when 2D TPSA barely moves. Lower amine pK<sub>a</sub> or cap basic nitrogens early.</li>
        <li><b>Calibrate every brand-new series with 2–5 lab measurements—never 1 unshrunk point:</b> Across our benchmark, core choice drives ~53% of permeability variance and side chains drive ~33%. On a brand-new scaffold, our models already rank side chains well, and 2–5 Empirical-Bayes anchors eliminate vertical offset error without injecting assay noise.</li>
      </ol>
    </div>

    <!-- ===================================================================== -->
    <h2 id="ch1">1. Strategic Project-Stage Playbook: Which Tool to Run and When</h2>
    <p>One of the biggest mistakes discovery teams make is running a single black-box QSAR model at every project stage. Different stages of a macrocycle campaign ask fundamentally different chemical questions—and require different physics vs. ML tools:</p>

    <div class="fig-block">
      <img src="media/medchem_playbook/figM1_drug_discovery_workflow.png" alt="Figure M1: Strategic 3D Permeability Deployment Across Macrocycle Drug Discovery"/>
      <div class="fig-caption"><b>Figure 1 (PaperBanana Strategic Workflow).</b> End-to-end deployment of our 3D permeability stack across the four phases of a macrocycle drug discovery campaign: zero-shot scaffold triage with <code>IMM1-GB PMF</code> (Stage 1), Empirical-Bayes series calibration using 2–5 early analogs (Stage 2), atomic 3D SAR editing using <code>HCT_asym1</code> and per-atom <code>q²/B</code> exposure maps (Stage 3), and cellular Caco-2/MDCK + efflux gating (Stage 4).</div>
    </div>

    <table>
      <thead>
        <tr>
          <th>Discovery Stage</th>
          <th>Medicinal Chemistry Question</th>
          <th>Recommended Tool</th>
          <th>Expected Performance</th>
          <th>Concrete Go / No-Go Action</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><b>1. Hit &amp; Series Triage</b><br/><i>(0 lab PAMPA points)</i></td>
          <td>Which of 15 virtual macrocycle scaffolds from DEL/mRNA display has a permeable core baseline?</td>
          <td><code>IMM1-GB PMF</code><br/><i>(Zero-Fit Physics)</i></td>
          <td><b>91.8%</b> series triage acc;<br/><b>ρ = +0.800</b> across 73 ref cpds</td>
          <td><span class="pill green">Advance</span> Barrier &lt; 11, Trap &lt; 1.5<br/><span class="pill red">Deprioritize</span> Barrier &gt; 15 or Trap &gt; 2.5</td>
        </tr>
        <tr>
          <td><b>2. Early Lead-Op</b><br/><i>(2–5 measured analogs)</i></td>
          <td>We picked our lead core; now we want exact absolute <code>Log Peff</code> predictions for 100 side-chain ideas.</td>
          <td><code>PhysRes_3D_GeoGNN_v2</code><br/>(or <code>3D_Combo_Cal_RMSE</code>)<br/>+ <b>EB Anchor Shift</b></td>
          <td><b>RMSE = 0.566–0.571</b><br/>(High-bias series drop <b>−0.201</b> log!)</td>
          <td>Measure 3 diverse early analogs → compute EB shift (<code>w_3 = 0.52</code>) → rank full virtual library before synthesis.</td>
        </tr>
        <tr>
          <td><b>3. Atomic SAR Editing</b><br/><i>(Stereocenters &amp; N-Me)</i></td>
          <td>Which 1 of 5 amide NHs should I N-methylate, or which D/L-stereoisomer folds best?</td>
          <td><code>HCT_asym1_kT40</code> +<br/>per-atom <code>q²/B</code> list</td>
          <td><b>91.0%</b> on 89 conf. cliffs;<br/><b>75.9%</b> on 29 stereo cliffs</td>
          <td>Sort amide NHs by worst <code>q²/B</code>; synthesize top-2 N-Me or D/L flips predicted to drop barrier by ≥ 1.5 kcal/mol.</td>
        </tr>
        <tr>
          <td><b>4. Cellular Gate</b><br/><i>(Caco-2 / MDCK)</i></td>
          <td>Will our passive PAMPA ranking carry over to cellular monolayers, or is efflux blocking us?</td>
          <td><code>IMM1-GB PMF</code> +<br/><code>3D_Combo_Rank</code> +<br/>pH 7.4 &amp; ER check</td>
          <td><b>0.88 AUC</b> passive Caco-2;<br/><b>ρ = 0.67–0.71</b> MDCK series</td>
          <td>Expect +0.3 to +1.0 log shift vs PAMPA; if <code>ER &gt; 2</code>, run parallel P-gp SAR (reduce HBD/MW/basicity).</td>
        </tr>
      </tbody>
    </table>

    <!-- ===================================================================== -->
    <h2 id="ch2">2. Four Iconic Macrocycles Every Med Chemist Should Memorize</h2>
    <p>Before running any calculation on your own series, internalize these <b>four real benchmark macrocycles</b>. Together, they shatter every simplistic 2D rule-of-thumb and show visually why 3D bilayer physics (<code>IMM1-GB PMF</code>) immediately separates true chameleonic drugs from look-alike traps:</p>

    <div class="fig-block">
      <img src="media/medchem_playbook/figM3_rdkit_four_archetypes.png" alt="Figure M3: Four Macrocycle Permeability Archetypes with Highlighted RDKit Structures"/>
      <div class="fig-caption"><b>Figure 2 (Verified RDKit Archetype Gallery).</b> Coral highlights indicate H-bond donors (<code>NH/OH</code>); sky blue indicates polar H-bond acceptors/amines; amber highlights greasy lipophilic chains that cause lipid-core trapping. Notice how <b>MC-0141</b> (24-membered ring, TPSA = 241.8 Å²) crosses <b>635× faster</b> than <b>MC-2692</b> (TPSA = 186.3 Å²) and <b>322× faster</b> than <b>MC-4998</b> (TPSA = 25.3 Å²)!</div>
    </div>

    <div class="two-col">
      <div class="card green">
        <h4>What Winning Macrocycles Look Like (MC-0141 &amp; MC-3008)</h4>
        <p style="margin:0;"><code>MC-0141</code> breaks every Lipinski limit (53 heavy atoms, TPSA = 241.8 Å²), yet achieves fast permeability (<code>y = -4.72</code>) because its thiazole/amide backbone folds internally to cut its bilayer barrier in half (<code>11.2 kcal/mol</code>). Meanwhile <code>MC-3008</code> (<code>y = -4.77</code>) sits right in the compact sweet spot (0 HBD, <code>barrier = 3.3 kcal/mol</code>, gentle positive core <code>G(0) = +2.16</code>).</p>
      </div>
      <div class="card red">
        <h4>The Two Opposite Ways Macrocycles Die (MC-2692 &amp; MC-4998)</h4>
        <p style="margin:0;"><code>MC-2692</code> (<code>y = -7.52</code>) is a <b>Polar Brick</b>: 7 exposed NH/OH donors point straight outward (<code>barrier = 23.4 kcal/mol</code>), bouncing off the membrane wall. <code>MC-4998</code> (<code>y = -7.23</code>) dies for the <b>exact opposite reason</b>: its long greasy hydrocarbon tail dives into a deep <code>−7.0 kcal/mol</code> lipid-core canyon (<code>Trap = 5.6</code>) and refuses to exit into receiver water!</p>
      </div>
    </div>

    <!-- ===================================================================== -->
    <h2 id="ch3">3. The Chemical-Space Traffic-Light &amp; Synthetic Escape Map</h2>
    <p>Auditing all <b>3,444 macrocycles</b> across 75 Strategy B chemical series revealed a remarkably clean global geography. Rather than guessing why a series is flat or failing, plot your lead on the two axes below—<b>Lipophilicity (<code>cLogP</code>)</b> vs. <b>Exposed Polarity &amp; pH 7.4 Charge</b>—to identify both your <b>model confidence zone</b> and your <b>exact synthetic escape vector</b>:</p>

    <div class="fig-block">
      <img src="media/medchem_playbook/figM2_medchem_escape_map.png" alt="Figure M2: PaperBanana Medicinal Chemist's Chemical-Space Traffic-Light and Escape Map"/>
      <div class="fig-caption"><b>Figure 3 (PaperBanana Chemical-Space &amp; Escape Map).</b> Passive permeability peaks in the <b>Green Sweet Spot</b> (Neutral, <code>cLogP 1.5–4.75</code>, <code>HBD ≤ 3</code>; model accuracy ρ = 0.71). Moving outside this window triggers three distinct physical failure walls—each requiring an <i>opposite</i> synthetic intervention to steer back into the permeable zone.</div>
    </div>

    <div class="fig-block">
      <img src="media/manuscript_3d/fig6_medchem_sar_roadmap.png" alt="Figure 4: PaperBanana Atomic Diagnostic and SAR Decision Roadmap"/>
      <div class="fig-caption"><b>Figure 4 (PaperBanana Atomic Diagnostic Playbook).</b> How to translate the three scalar outputs of <code>MacrocyclePermeabilityPredictor(tier="tier2_3d_flagship")</code> (<code>imm1gb_pmf_barrier_kcal</code>, <code>hbd_max_q2_invB</code>, and <code>imm1gb_amph_trap_kcal</code>) directly into next-week synthesis priorities.</div>
    </div>

    <div class="callout warn">
      <b>Critical Med-Chem Warning — The cLogP 5.0 Bell-Curve Turnover:</b> Across all 3,444 macrocycles, average PAMPA permeability climbs steadily from <code>−6.97</code> (<code>cLogP 0–0.5</code>) to a peak of <b><code>−5.61</code> at <code>cLogP 4.5–5.0</code></b>, then <b>turns sharply downward above <code>cLogP 5.0</code></b> (within-bin <code>ρ(y, cLogP) = −0.253</code> in <i>both</i> neutral and charged molecules!) as IMM1-GB interfacial trapping grows <b>16× deeper</b>. <b>Operational Rule:</b> If your series mean <code>cLogP &gt; 4.5</code> and permeability is dropping as analogs get greasier, <i>do not trust monotonic desolvation rankings</i>—instead dial lipophilicity <b>back down</b> toward <code>cLogP 3.0–4.5</code> by swapping halophenyl/alkyl tails for polar heterocycles (pyridine, pyrimidine, pyrazine, morpholine-amide).
    </div>

    <!-- ===================================================================== -->
    <h2 id="ch4">4. Real Matched Molecular Pair (MMP) Activity Cliffs (32×, 125×, 385×)</h2>
    <p>Nothing teaches macrocycle SAR faster than real matched molecular pairs from our dataset where a single surgical edit flips permeability by 1.5 to 2.6 log units—and where standard 2D rules give completely wrong advice:</p>

    <div class="fig-block">
      <img src="media/medchem_playbook/figM4_rdkit_matched_pairs_cliffs.png" alt="Figure M4: Matched Molecular Pair Activity Cliffs Gallery"/>
      <div class="fig-caption"><b>Figure 5 (MCS-Aligned RDKit Matched-Pair Cliffs).</b> Three real benchmark cliffs illustrating the three highest-leverage med-chem design levers: <b>(Row 1)</b> Stereochemical folding with identical 2D structure (32× drop); <b>(Row 2)</b> Basic-amine dication penalty (125× drop); and <b>(Row 3)</b> Right-side-of-the-bell-curve lipophilic trapping where <i>lower</i> TPSA yields 385× <i>worse</i> permeability!</div>
    </div>

    <ul>
      <li><b>Lesson from Row 1 (<code>MC-3451</code> vs. <code>MC-3443</code> — 32× Stereoisomer Cliff):</b> Both cyclic peptides share the <i>exact same</i> 2D drawing, formula, and <code>TPSA = 148.7 Å²</code>. Changing just two ring stereocenters (<code>S,R,R,S → S,S,S,S</code>) forces an internal amide NH to point outward into water, dropping permeability <b>32×</b>. Before stripping out polar pharmacophores that drive target potency, always run a virtual <b>D/L-stereocenter and single N-methylation scan</b> with <code>HCT_asym1_kT40</code> (91% cliff accuracy) and <code>PhysRes_3D_GeoGNN_v2</code> (75.9% on exact stereoisomer cliffs!).</li>
      <li><b>Lesson from Row 2 (<code>MC-2237</code> vs. <code>MC-3384</code> — 125× Dication Cliff):</b> Swapping a difluorobenzyl tail (<code>q74 = +1</code>, <code>y = -5.12</code>) for a hydroxyethyl-piperazine (<code>q74 = +2</code>, <code>y = -7.22</code>) adds a second protonated basic nitrogen at pH 7.4 and doubles the IMM1-GB barrier (<code>2.05 → 4.79 kcal/mol</code>), crashing flux <b>125×</b>. Across the entire benchmark, neutralizing from <code>q74 = +2/+3</code> down to <code>0/+1</code> is one of the fastest ways to recover permeability (and restores model accuracy to <code>ρ = 0.71</code>!).</li>
      <li><b>Lesson from Row 3 (<code>MC-2970</code> vs. <code>MC-3387</code> — 385× Lipophilic Trap Cliff):</b> Look closely at the numbers: <code>MC-3387</code> (p-Cl-phenethyl tail) has <b>12.9 Å² LOWER TPSA</b> (<code>63.7</code> vs. <code>76.6</code>) than <code>MC-2970</code> (4-pyridyl tail)—yet crosses <b>385× SLOWER</b> (<code>−7.52</code> vs. <code>−4.94</code>)! Why? Because at <code>cLogP = 5.89</code>, the greasy halo-aryl tail pushes the compound over the <code>cLogP 5.0</code> cliff into membrane trapping and sink retention. Swapping back to a 4-pyridyl ring brings <code>cLogP</code> to <code>4.59</code> and restores high permeability immediately!</li>
    </ul>

    <!-- ===================================================================== -->
    <h2 id="ch5">5. Launching a Brand-New Series: How 2–5 Lab Points Eliminate Scaffold Bias</h2>
    <p>In real drug discovery, you rarely stay at <i>zero</i> experimental data for long. Within the first two weeks of launching a new macrocycle series, your team typically measures PAMPA on 2–5 early compounds. Here is the single most valuable operational insight from our 75-series audit:</p>

    <div class="callout green">
      <b>The Vertical-Offset Discovery:</b> On unseen series where our model shows high RMSE (<code>|Bias| &gt; 0.45</code>), <b>58.5% of the error is a constant vertical scaffold shift—NOT analog ranking error!</b> In 8 of those 19 series, <code>PhysRes_3D_GeoGNN_v2</code> already ranks side chains at <code>ρ = +0.45 to +0.90</code> right out of the box—every point just sits parallel above or below the 1:1 diagonal by a fixed constant.
    </div>

    <div class="fig-block">
      <img src="media/medchem_playbook/figM5_rdkit_series_calibration_walkthrough.png" alt="Figure M5: Lead-Optimization Calibration Walkthrough on MC-2182 Series"/>
      <div class="fig-caption"><b>Figure 6 (Real Lead-Op Walkthrough on Series MC-2182, n = 15).</b> Left: Four MCS-aligned analogs from the same spiro-macrocycle series spanning 1.2 log units of permeability as exposed HBD tails (aminothiazole NH<sub>2</sub>, pyrazole NH) are replaced by shielded cyclobutyl and methylthiazole/pyridyl groups. Right: Before calibration (red squares), <code>PhysRes_3D_GeoGNN_v2</code> already gets the exact rank order right (<b>ρ = +0.901, cRMSE = 0.208</b>) but sits +0.65 log units too high. Measuring just <b>3 anchors</b> (gold stars) and applying our shrunk Empirical-Bayes shift drops held-out RMSE from <b>0.68 → 0.22 log units</b> (tighter than the 0.30 assay noise floor!).</div>
    </div>

    <h3>The 3-Step Pocket Empirical-Bayes Worksheet (Works in Excel!)</h3>
    <p>Never subtract 100% of the error from your first measured compound! Because experimental PAMPA carries <code>±0.30</code> replicate noise (and single-analog prediction variance is <code>σ ≈ 0.54</code>), blindly shifting by 1 compound (<code>w = 1</code>) actually <b>makes RMSE worse (0.609 → 0.754!)</b>. Instead, shrink the shift using our validated Empirical-Bayes weight <code>w_m</code>:</p>
    <table>
      <thead>
        <tr>
          <th>Measured Anchors in Series (<code>m</code>)</th>
          <th>Shrinkage Weight (<code>w_m</code>)</th>
          <th>Formula for Unmeasured Analogs</th>
          <th>All 75 Series RMSE (<code>3D_Combo</code> / <code>PhysRes</code>)</th>
          <th>High-Bias 19 Series RMSE (<code>PhysRes</code>)</th>
          <th>Naive Unshrunk Shift (<code>w = 1</code>) — Don't Do This!</th>
        </tr>
      </thead>
      <tbody>
        <tr><td><b>m = 0</b> (Brand-new series)</td><td><code>0.00</code></td><td>Use raw prediction <code>ŷ_0</code></td><td><b>0.600</b> / 0.609</td><td>0.757</td><td>0.609</td></tr>
        <tr><td><b>m = 1</b> (First analog)</td><td><code>0.27</code></td><td><code>ŷ_0 + 0.27 × (y_1 − ŷ_0,1)</code></td><td><b>0.589</b> / 0.596</td><td>0.671</td><td><span class="pill red">0.754 (Noise Spike!)</span></td></tr>
        <tr><td><b>m = 2</b> (Two analogs)</td><td><code>0.42</code></td><td><code>ŷ_0 + 0.42 × mean(y − ŷ_0)</code></td><td><b>0.582</b> / 0.589</td><td>0.619</td><td>0.666</td></tr>
        <tr><td><b>m = 3</b> (Recommended!)</td><td><code>0.52</code></td><td><code>ŷ_0 + 0.52 × mean(y − ŷ_0)</code></td><td><b>0.574</b> / 0.580</td><td>0.596</td><td>0.624</td></tr>
        <tr><td><b>m = 5</b> (Full calibration)</td><td><code>0.65</code></td><td><code>ŷ_0 + 0.65 × mean(y − ŷ_0)</code></td><td><b>0.566</b> / 0.571</td><td><b>0.556 (−0.201!)</b></td><td>0.592</td></tr>
      </tbody>
    </table>

    <!-- ===================================================================== -->
    <h2 id="ch6">6. Translating From PAMPA to Cellular Assays (Caco-2 &amp; MDCK) &amp; Managing Efflux</h2>
    <p>Ultimately, drugs have to cross living cells—not artificial PAMPA filters. To test how well our PAMPA-only 3D models transfer <b>zero-shot</b> (trained with <i>zero</i> Caco-2 or MDCK labels!) into real cellular drug-discovery assays, we audited all <b>757 unseen cellular macrocycles</b> (410 Caco-2 + 347 MDCK, 99.1% strictly novel at <code>Tanimoto &lt; 0.50</code> to PAMPA):</p>

    <div class="fig-block">
      <img src="media/medchem_playbook/figM6_cellular_translation_gate.png" alt="Figure M6: PaperBanana Zero-Shot PAMPA to Cellular Caco-2 and MDCK Translation Gate"/>
      <div class="fig-caption"><b>Figure 7 (PaperBanana Cellular Translation Guide).</b> Passive bilayer physics transfers zero-shot into Caco-2 and MDCK monolayers (<b>AUC = 0.88</b> on passive Caco-2; <b>ρ = 0.67–0.71</b> inside unseen patent MDCK series), but teams must account for two cellular realities: (1) a systematic <b>+0.3 to +1.0 log-unit scale offset</b> vs. PAMPA (fixed immediately via 2–5 EB cellular anchors), and (2) active <b>P-gp/MDR1 efflux pumps (ER = BA/AB &gt; 2)</b> that suppress A→B flux independently of passive diffusion.</div>
    </div>

    <div class="fig-block">
      <img src="media/medchem_playbook/figM7_cross_assay_caco2_mdck.png" alt="Figure M7: Quantitative Zero-Shot Caco-2 and MDCK Performance Across 757 Unseen Macrocycles"/>
      <div class="fig-caption"><b>Figure 8 (757-Compound Zero-Shot Cellular Benchmark).</b> Left: Zero-shot Spearman ρ across six cellular cohorts (zero Caco-2/MDCK labels ever seen). Notice how zero-fit <code>IMM1-GB PMF</code> nearly doubles <code>OBC2</code> on external Caco-2 (+0.609 vs +0.314), crushes charged Caco-2 (+0.602 to +0.649 vs <code>OBC2</code> +0.150!), and hits +0.714 on modern patent MDCK (<code>US20250092063A</code>). Right: Measured Caco-2 <code>Log Papp</code> vs. PAMPA-trained <code>PhysRes_3D_GeoGNN_v2</code> showing the clean +1.06 log assay-scale shift and passive vs. effluxed separation.</div>
    </div>

    <div class="two-col">
      <div class="card green">
        <h4>Where Zero-Shot Cellular Transfer Shines</h4>
        <ul style="margin:0; padding-left:18px;">
          <li><b>Passive Caco-2 (<code>ER ≤ 2</code>, n=77):</b> <code>3D_Combo_Cal</code> achieves <b>ROC-AUC = 0.882</b> (<code>r = +0.663</code>) vs. <code>2D TPSA</code> AUC <code>0.718</code> and <code>OBC2</code> <code>0.690</code>.</li>
          <li><b>Charged Caco-2 Macrocycles (n=74):</b> Standard <code>OBC2</code> crashes (<code>ρ = +0.150</code>), while our <code>3D_Combo_Cal</code> (<b>+0.649</b>) and <code>PhysRes</code> (<b>+0.644, AUC 0.847</b>) transfer cleanly.</li>
          <li><b>Within-Project MDCK Patents:</b> Zero-fit <code>IMM1-GB PMF</code> hits <b>ρ = +0.714</b> on <code>US20250092063A</code> (n=43) and <code>HCT_asym1</code> hits <b>+0.702</b> on <code>WO2021108628A1</code> (n=40, near-zero bias −0.01!).</li>
        </ul>
      </div>
      <div class="card amber">
        <h4>Three Cellular Pitfalls to Watch For</h4>
        <ul style="margin:0; padding-left:18px;">
          <li><b>Assay-Scale Offset:</b> Caco-2 <code>Log Papp</code> typically reads <b>0.5–1.0 log units higher</b> than PAMPA <code>Log Peff</code>. Use zero-shot predictions for <i>ranking</i>, then apply 2–5 EB cellular anchors for absolute values.</li>
          <li><b>Never Pool A→B with B→A:</b> In efflux-active assays (MDCK-MDR1), <code>B→A</code> is pump-boosted (<code>−4.5</code>) while <code>A→B</code> is pump-suppressed (<code>−5.9</code>). Always evaluate <code>A→B</code> and <code>ER = BA/AB</code> separately.</li>
          <li><b>Efflux Is Separate SAR:</b> If passive PAMPA is high (<code>&gt; −5.5</code>) and <code>IMM1-GB</code> predicts a green pass yet Caco-2 <code>A→B</code> is low with <code>ER &gt; 2</code>, stop optimizing passive diffusion—optimize against P-gp (trim HBD count, lower basic pK<sub>a</sub>, reduce MW).</li>
        </ul>
      </div>
    </div>

    <!-- ===================================================================== -->
    <h2 id="ch7">7. Monday-Morning Project Checklist &amp; Honest Domain Boundaries</h2>
    <p>Print this one-page checklist for your weekly medicinal chemistry SAR review. Every green check keeps your team in the high-confidence zone (<code>ρ = 0.65–0.80</code>); every red flag tells you immediately when experimental testing is mandatory rather than relying on any computational model:</p>

    <div class="checklist">
      <h3>Pre-Synthesis Macrocycle Permeability Triage Checklist</h3>
      <ol>
        <li><b>Run <code>tier2_3d_flagship</code> on your virtual design set</b> and inspect all three diagnostic columns: <code>imm1gb_pmf_barrier_kcal</code>, <code>hbd_max_q2_invB</code>, and <code>imm1gb_amph_trap_kcal</code>.</li>
        <li><b>Check the Lipophilicity Gate (<code>cLogP</code>):</b>
          <ul>
            <li><span class="pill green">GREEN (1.5 – 4.75)</span> Desolvation-limited sweet spot. Trust <code>IMM1-GB PMF</code> &amp; <code>PhysRes_3D_GeoGNN_v2</code> rankings directly.</li>
            <li><span class="pill red">RED (&gt; 5.0 or Trap &gt; 2.5)</span> Right side of the bell curve! Do <b>NOT</b> remove more polarity; dial <code>cLogP</code> back down toward 3.5–4.5 with polar heterocycles or ethers.</li>
          </ul>
        </li>
        <li><b>Check the pH 7.4 Charge Gate (<code>q74</code>):</b>
          <ul>
            <li><span class="pill green">GREEN (Neutral, q74 = 0)</span> Peak accuracy (<code>ρ = 0.71</code>).</li>
            <li><span class="pill amber">AMBER (Monocation, +1)</span> Reliable ranking (<code>ρ = 0.54</code>), expect ~0.3–0.5 log lower flux than neutral isosteres.</li>
            <li><span class="pill red">RED (Dication +2 / Polycation ≥ +3)</span> High deprotonation penalty; models systematically over-predict polycations (<code>Bias +0.35</code>). Cap or attenuate basic amines before synthesizing large libraries.</li>
          </ul>
        </li>
        <li><b>Check the Giant-Polar Wall (<code>HBD</code> &amp; <code>HA</code>):</b>
          <ul>
            <li><span class="pill green">GREEN (HBD ≤ 3)</span> Our 3D physics pushes reliable prediction all the way to <code>HBD = 3</code> (<code>ρ = 0.44</code> vs. <code>2D TPSA 0.24</code>!).</li>
            <li><span class="pill red">RED (HBD ≥ 4 or HA ≥ 45)</span> Universal physical wall across all models (<code>ρ ≈ 0</code>, RMSE ~1.0). Mask donors via N-Me/IMHB scans or measure experimentally early.</li>
          </ul>
        </li>
        <li><b>Apply Empirical-Bayes Series Calibration as soon as 2–5 analogs return from PAMPA / Caco-2:</b> Use <code>w_2 = 0.42</code>, <code>w_3 = 0.52</code>, <code>w_5 = 0.65</code> — never <code>w_1 = 1.0</code>!</li>
        <li><b>When Ranking Stereoisomers or N-Methylation Positions:</b> Always prioritize <code>HCT_asym1_kT40</code> (91% cliff accuracy) + per-atom <code>q²/B</code> exposure rank alongside <code>PhysRes_3D_GeoGNN_v2</code> (75.9% exact stereoisomer cliff accuracy).</li>
      </ol>
    </div>

    <p style="font-size:12.5px; color:var(--muted); border-top:1px solid var(--border); padding-top:12px;">
      <b>Companion Technical Manuscript &amp; Code:</b> For full mathematical derivations, 2,000-resample scaffold-block bootstrap proofs, OpenMM metadynamics benchmarks, and the experimental hydration free-energy Pareto analysis, see <code>docs/3D_MACROCYCLE_PERMEABILITY_MANUSCRIPT.pdf</code> and production package <code>openmm_dock/permeability/</code> (<code>MacrocyclePermeabilityPredictor(tier="tier2_3d_flagship")</code>).
    </p>
  </main>
</div>
</body>
</html>
"""


MD_DOC = r"""# Designing Cell-Permeable Macrocycles: A Project-Stage Medicinal Chemistry Playbook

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
"""


def main():
    HTML_OUT.write_text(HTML_DOC, encoding="utf-8")
    MD_OUT.write_text(MD_DOC, encoding="utf-8")
    print(f"Wrote Med-Chem Playbook HTML: {HTML_OUT} ({HTML_OUT.stat().st_size / 1024:.1f} KB)")
    print(f"Wrote Med-Chem Playbook MD:   {MD_OUT} ({MD_OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
