"""Generate Interactive 3D Molecular Conformer & Lipid Bilayer Viewer (docs/3D_CONFORMER_BILAYER_VIEWER.html).

Displays real 3D conformer coordinates, AIMNet2 partial charges q_i^QM, covalent bonds,
intramolecular H-bonds (IMHBs), and translucent 3-zone lipid bilayer slabs (|z|=10 A core,
|z|=15 A headgroup) in interactive Plotly 3D for:
  1. 4 real exemplar macrocycles (MC-3008 High-Perm, MC-0141 Chameleonic bRo5,
     MC-4998 Lipophilic Core-Trapped, MC-2692 High-Barrier Polar) positioned at their
     exact IMM1-GB optimal bilayer depth z*.
  2. Side-by-side interactive 3D conformational cliff pair (MC-3451 y=-6.27 vs
     MC-3443 y=-7.78; identical 2D TPSA = 148.7 A^2, HA = 41) highlighting exposed
     vs IMHB-shielded polar H-bond donors.
  3. Interactive 3D descriptor space of all N = 3,444 macrocycles in
     (IMM1-GB PMF Barrier, HCT_asym1 dG, max_q2_invB_hbd_min) colored by Log Peff.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/Users/leelasdodda/Codes/openmm-with-docking")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scratch/hc"))

from eval_harness import StrictBenchmark, CLAUDE_ROOT
from openmm_dock.permeability.imm1_gb_physics import (
    BONDI_RADII_A,
    HCT_SCREENS,
    compute_hct_born_radii,
    compute_imm1_gb_pmf_ensemble,
)

OUT_HTML = ROOT / "docs/3D_CONFORMER_BILAYER_VIEWER.html"


def _add_bilayer_planes(fig, row, col, xy_lim=11.0):
    xs = [-xy_lim, xy_lim, xy_lim, -xy_lim]
    ys = [-xy_lim, -xy_lim, xy_lim, xy_lim]
    for z_val, color, name in [
        (10.0, "rgba(245, 158, 11, 0.16)", "Core boundary (+10 Å)"),
        (-10.0, "rgba(245, 158, 11, 0.16)", "Core boundary (-10 Å)"),
        (15.0, "rgba(14, 165, 233, 0.12)", "Headgroup (+15 Å)"),
        (-15.0, "rgba(14, 165, 233, 0.12)", "Headgroup (-15 Å)"),
    ]:
        fig.add_trace(
            go.Mesh3d(
                x=xs, y=ys, z=[z_val] * 4,
                i=[0, 0], j=[1, 2], k=[2, 3],
                color=color, opacity=0.22, hoverinfo="skip", showlegend=False,
            ),
            row=row, col=col,
        )


def _add_molecule_3d(fig, mol, coords, q_qm, z_shift=0.0, row=1, col=1, show_colorbar=False):
    rc = coords - coords.mean(axis=0)
    rc[:, 2] += z_shift
    N = mol.GetNumAtoms()
    Z = np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
    syms = [a.GetSymbol() for a in mol.GetAtoms()]
    dmat_top = Chem.GetDistanceMatrix(mol)

    # Covalent bonds
    bx, by, bz = [], [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bx.extend([rc[i, 0], rc[j, 0], None])
        by.extend([rc[i, 1], rc[j, 1], None])
        bz.extend([rc[i, 2], rc[j, 2], None])
    fig.add_trace(
        go.Scatter3d(
            x=bx, y=by, z=bz, mode="lines",
            line=dict(color="#475569", width=3.5), hoverinfo="skip", showlegend=False,
        ),
        row=row, col=col,
    )

    # Intramolecular H-bonds (polar H ... O/N, >=4 bonds apart, d <= 2.55 A)
    hx, hy, hz = [], [], []
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 1 and a.GetNeighbors() and a.GetNeighbors()[0].GetAtomicNum() in (7, 8):
            h_i = a.GetIdx()
            d_i = a.GetNeighbors()[0].GetIdx()
            for acc in mol.GetAtoms():
                if acc.GetAtomicNum() in (7, 8):
                    a_i = acc.GetIdx()
                    if dmat_top[d_i, a_i] >= 4:
                        dist = float(np.linalg.norm(rc[a_i] - rc[h_i]))
                        if dist <= 2.55:
                            hx.extend([rc[h_i, 0], rc[a_i, 0], None])
                            hy.extend([rc[h_i, 1], rc[a_i, 1], None])
                            hz.extend([rc[h_i, 2], rc[a_i, 2], None])
    if hx:
        fig.add_trace(
            go.Scatter3d(
                x=hx, y=hy, z=hz, mode="lines",
                line=dict(color="#10b981", width=5, dash="dash"),
                name="IMHB (≤2.55 Å)", hoverinfo="name", showlegend=(row == 1 and col == 1),
            ),
            row=row, col=col,
        )

    # Atoms colored by AIMNet2 partial charge q_qm
    sizes = [4.5 if z == 1 else (8.5 if z in (7, 8) else 6.8) for z in Z]
    htxt = [f"Atom {i} ({syms[i]})<br>q_QM = {q_qm[i]:+.3f} e<br>z = {rc[i,2]:+.1f} Å" for i in range(N)]
    fig.add_trace(
        go.Scatter3d(
            x=rc[:, 0], y=rc[:, 1], z=rc[:, 2], mode="markers",
            marker=dict(
                size=sizes, color=q_qm, colorscale="RdBu", cmin=-0.65, cmax=0.65,
                colorbar=dict(title="q_QM (e)", len=0.45, x=1.02) if show_colorbar else None,
                line=dict(width=0.6, color="#1e293b"),
            ),
            text=htxt, hovertemplate="%{text}<extra></extra>", showlegend=False,
        ),
        row=row, col=col,
    )


def main():
    bm = StrictBenchmark(n_boot=200, seed=0)
    p3 = pd.read_csv(ROOT / "scratch/hc/track_phys3d/phys3d_v3_3444.csv")
    p5 = pd.read_csv(ROOT / "scratch/hc/track_phys3d/phys3d_pmf_v5_3444.csv")

    # 1. 4 Exemplar Macrocycles inside 3-zone lipid bilayer
    exemplars = [
        ("<b>MC-3008: High-Perm</b><br>y = −4.77 | z* = 14 Å | bar = 3.3", "NCUGGGFDJITBBW-UHFFFAOYSA-N", 14.0),
        ("<b>MC-0141: Chameleonic bRo5</b><br>y = −4.72 | TPSA = 242 | bar = 11.1", "CFXBLGFMQUFLKS-FUEDQDKVSA-N", 16.5),
        ("<b>MC-4998: Lipophilic Core Trap</b><br>y = −7.23 | z* = 0 Å | G(0) = −7.0", "VMIRBALVRWLFJW-UHFFFAOYSA-N", 0.0),
        ("<b>MC-2692: High-Barrier Polar</b><br>y = −7.52 | TPSA = 186 | bar = 23.4", "DCLUILIEUMFEIT-UHFFFAOYSA-N", 18.0),
    ]
    fig_bilayer = make_subplots(
        rows=2, cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}], [{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=[e[0] for e in exemplars],
        horizontal_spacing=0.07, vertical_spacing=0.10,
    )
    for idx, (title, ik, z_opt) in enumerate(exemplars):
        r, c = divmod(idx, 2)
        o = pickle.load(open(f"{CLAUDE_ROOT}/ens/{ik}.pkl", "rb"))
        mol = Chem.AddHs(Chem.MolFromSmiles(o["smiles"]))
        qi = o["qm"]["idx"]
        # Lowest membrane-energy QM conformer
        best_j = int(np.argmin(o["E_mem"][qi]))
        coords = o["X"][qi[best_j]].astype(np.float64)
        q_qm = o["qm"]["q_qm"][best_j].astype(np.float64)
        _add_bilayer_planes(fig_bilayer, r + 1, c + 1, xy_lim=11.0)
        _add_molecule_3d(fig_bilayer, mol, coords, q_qm, z_shift=z_opt, row=r + 1, col=c + 1, show_colorbar=(idx == 1))

    scene_cfg = dict(
        xaxis=dict(title="x (Å)", range=[-12, 12], backgroundcolor="#f8fafc"),
        yaxis=dict(title="y (Å)", range=[-12, 12], backgroundcolor="#f8fafc"),
        zaxis=dict(title="Bilayer z (Å)", range=[-16, 23], backgroundcolor="#f8fafc"),
        aspectmode="manual", aspectratio=dict(x=1, y=1, z=1.15),
    )
    fig_bilayer.update_annotations(font_size=12)
    fig_bilayer.update_layout(
        template="plotly_white", height=900,
        scene=scene_cfg, scene2=scene_cfg, scene3=scene_cfg, scene4=scene_cfg,
        margin=dict(l=10, r=45, t=75, b=20),
    )

    # 2. Side-by-Side 3D Conformational Cliff Pair (MC-3451 vs MC-3443)
    row_a = bm.df[bm.df["ID"] == "MC-3451"].iloc[0]
    row_b = bm.df[bm.df["ID"] == "MC-3443"].iloc[0]
    fig_cliff = make_subplots(
        rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=(
            f"<b>PERMEABLE (+): MC-3451</b><br>y = {row_a.y:.2f} | TPSA = {row_a.tpsa:.1f} Å² | HA = {row_a.HA}",
            f"<b>IMPERMEABLE (−): MC-3443</b><br>y = {row_b.y:.2f} | TPSA = {row_b.tpsa:.1f} Å² | HA = {row_b.HA}",
        ),
        horizontal_spacing=0.08,
    )
    for col_i, r_row in enumerate([row_a, row_b], start=1):
        o = pickle.load(open(f"{CLAUDE_ROOT}/ens/{r_row.InchiKey}.pkl", "rb"))
        mol = Chem.AddHs(Chem.MolFromSmiles(o["smiles"]))
        qi = o["qm"]["idx"]
        best_j = int(np.argmin(o["E_mem"][qi]))
        _add_molecule_3d(fig_cliff, mol, o["X"][qi[best_j]].astype(np.float64), o["qm"]["q_qm"][best_j].astype(np.float64),
                         z_shift=0.0, row=1, col=col_i, show_colorbar=(col_i == 2))
    sc_mol = dict(
        xaxis=dict(title="x (Å)", backgroundcolor="#f8fafc"),
        yaxis=dict(title="y (Å)", backgroundcolor="#f8fafc"),
        zaxis=dict(title="z (Å)", backgroundcolor="#f8fafc"),
        aspectmode="data",
    )
    fig_cliff.update_annotations(font_size=12)
    fig_cliff.update_layout(template="plotly_white", height=540, scene=sc_mol, scene2=sc_mol, margin=dict(l=10, r=45, t=72, b=20))

    # 3. Interactive 3D Descriptor Space Explorer (N = 3,444)
    x_pmf = p5["v5_qm_np_bar_kT4"].values
    y_hct = p3["hct_asym1_all_dG_kT40"].values
    z_hbd = np.clip(p3["hbd_q2B_max_min"].values, 0.0, 0.25)
    y_val = bm.y

    fig_space = go.Figure()
    for label, mask, sz, op, sym in [
        ("Rzepiela (n=3,220)", bm.rz, 3.2, 0.45, "circle"),
        ("External Non-Rzepiela (n=224)", bm.nonrz, 6.2, 0.92, "diamond"),
    ]:
        idx_m = np.where(mask)[0]
        ht = [
            f"<b>{bm.df.iloc[i].ID}</b> ({'Non-Rz' if bm.nonrz[i] else 'Rz'})<br>Log Peff = {y_val[i]:.2f}<br>"
            f"IMM1-GB Barrier = {x_pmf[i]:.2f} kcal/mol<br>HCT_asym1 = {y_hct[i]:+.2f}<br>max q²/B (HBD) = {z_hbd[i]:.3f}<br>"
            f"HA = {bm.df.iloc[i].HA} | Ring = {bm.df.iloc[i].ring} | TPSA = {bm.df.iloc[i].tpsa:.1f}"
            for i in idx_m
        ]
        fig_space.add_trace(go.Scatter3d(
            x=x_pmf[idx_m], y=y_hct[idx_m], z=z_hbd[idx_m], mode="markers", name=label,
            marker=dict(
                size=sz, symbol=sym, color=y_val[idx_m], colorscale="Plasma", cmin=-8.0, cmax=-4.5,
                opacity=op, colorbar=dict(title="Measured Log Peff") if label.startswith("External") else None,
            ),
            text=ht, hovertemplate="%{text}<extra></extra>",
        ))
    fig_space.update_layout(
        template="plotly_white", height=640,
        scene=dict(
            xaxis_title="IMM1-GB PMF Barrier (kcal/mol)",
            yaxis_title="−ΔG HCT_asym1 (kcal/mol)",
            zaxis_title="Worst Exposed HBD-H q²/B (e²/Å)",
            xaxis=dict(range=[0, 32]),
            yaxis=dict(range=[-55, -5]),
            zaxis=dict(range=[0, 0.22]),
        ),
        legend=dict(orientation="h", y=1.04), margin=dict(l=10, r=40, t=40, b=10),
    )

    d1 = fig_bilayer.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True, "displaylogo": False})
    d2 = fig_cliff.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True, "displaylogo": False})
    d3 = fig_space.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True, "displaylogo": False})

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Interactive 3D Macrocycle Conformer &amp; Lipid Bilayer Explorer</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  body {{ margin:0; font-family:'Inter',-apple-system,sans-serif; color:#0f172a; background:#ffffff; line-height:1.6; }}
  main {{ max-width:1260px; margin:0 auto; padding:32px 36px 70px; }}
  h1 {{ font-family:Georgia,serif; font-size:28px; margin:0 0 8px; }}
  h2 {{ font-family:Georgia,serif; font-size:20px; margin:34px 0 10px; border-bottom:1px solid #e2e8f0; padding-bottom:6px; }}
  .sub {{ color:#475569; font-size:14px; margin-bottom:24px; }}
  .card {{ border:1px solid #e2e8f0; border-radius:10px; padding:14px; margin:16px 0 28px; background:#fff; }}
  .note {{ font-size:13px; color:#475569; margin-top:8px; }}
  a {{ color:#0f766e; font-weight:600; text-decoration:none; }}
</style>
</head>
<body>
<main>
  <div style="font-size:12px;font-weight:700;color:#0f766e;text-transform:uppercase;letter-spacing:0.08em;">OpenMM-Dock Companion Interactive 3D Viewer</div>
  <h1>3D Macrocycle Conformers, Lipid Bilayer Positioning &amp; Conformational Cliff Explorer</h1>
  <div class="sub">Rotate and zoom every molecule in 3D. Atoms are colored by conformation-dependent AIMNet2 (&omega;B97M-D3/def2-TZVPP) partial charges (red = HBA O/N, blue = acidic HBD H); dashed green lines denote geometric intramolecular H-bonds (&le; 2.55 &Aring;, &ge; 4 bonds apart). &nbsp;|&nbsp; <a href="3D_MACROCYCLE_PERMEABILITY_MANUSCRIPT.html">&larr; Back to Interactive Manuscript</a></div>

  <h2>1. Four Real Exemplar Macrocycles Positioned Inside the 3-Zone IMM1-GB Bilayer</h2>
  <div class="card">
    {d1}
    <div class="note">Amber planes mark the hydrocarbon core boundary (|z| = 10 &Aring;, &epsilon; &approx; 2.0); cyan planes mark the polar headgroup interface (|z| = 15 &Aring;, &epsilon; &approx; 15). Note <b>MC-4998</b> trapped deep at z* = 0 &Aring; (G(0) = &minus;7.02 kcal/mol &rarr; low permeability y = &minus;7.23 despite TPSA = 25 &Aring;&sup2;), and <b>MC-0141</b> (TPSA = 242 &Aring;&sup2;) folding intramolecular H-bonds to permeate at y = &minus;4.72.</div>
  </div>

  <h2>2. Interactive 3D Conformational Cliff Pair: MC-3451 vs MC-3443 (&Delta;y = +1.51, Identical 2D TPSA = 148.7 &Aring;&sup2;)</h2>
  <div class="card">
    {d2}
    <div class="note">Both isomers share identical 2D connectivity descriptors (TPSA = 148.7 &Aring;&sup2;, HA = 41), yet MC-3451 is 32&times; more permeable. Rotate both conformers to inspect internal H-bond shielding (dashed green) and buried vs solvent-exposed polar amide hydrogens (dark blue).</div>
  </div>

  <h2>3. Full N = 3,444 Macrocycle 3D Physics Manifold (IMM1-GB PMF &times; HCT_asym1 &times; Exposed HBD-H)</h2>
  <div class="card">
    {d3}
    <div class="note">Click legend items to toggle Rzepiela (n = 3,220) vs External Non-Rzepiela (n = 224) macrocycles. Hover over any compound to inspect exact compound ID, measured Log P<sub>eff</sub>, and all three orthogonal 3D physics observables.</div>
  </div>
</main>
</body>
</html>"""
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote interactive 3D conformer viewer: {OUT_HTML} ({OUT_HTML.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
