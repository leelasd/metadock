"""
Tier 0 instant 2D + pH 7.4 ionization (+ optional fast fingerprints) featurizer
for macrocycle permeability.

Supports two clean feature configurations under ``< 10 ms/mol``:
1. **Pure Physicochemical 2D** (``include_fingerprints=False``, 79 features):
   RDKit 2D descriptors, VSA summaries, BCUT2D, Gasteiger partial charge
   extrema, topological 5/6-membered IMHB proximity proxy (``hbd_eff_2d``),
   functional-group/N-Me ratios, bRo5/LogP nonlinear interactions, OpenBabel
   pH 7.4 ionization & protonated ``logp_ph74``/``tpsa_ph74``, plus optional
   ``is_pampa_papp``.
2. **Full Tier 0 (2D PhysChem + Fingerprints)** (``include_fingerprints=True``,
   1,270 features): appends log1p-count ECFP4-512, MACCS-167, and RDKitFP-512.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import (
    Descriptors,
    GraphDescriptors,
    Lipinski,
    MACCSkeys,
    QED,
    rdFingerprintGenerator,
    rdMolDescriptors,
)

from .dataset import DEFAULT_OUTPUT_DIR, _perceive_ph74_smarts

RDLogger.DisableLog("rdApp.*")

try:
    from openbabel import openbabel as _ob

    _HAS_OPENBABEL = True
    _OB_CONV = _ob.OBConversion()
    _OB_CONV.SetInAndOutFormats("smi", "smi")
except Exception:  # pragma: no cover
    _ob = None
    _HAS_OPENBABEL = False
    _OB_CONV = None

_SMARTS_2D: Dict[str, Chem.Mol] = {
    "sec_amide_nh": Chem.MolFromSmarts("[NX3H1][CX3](=[OX1])"),
    "tert_amide": Chem.MolFromSmarts("[NX3H0]([#6])[CX3](=[OX1])"),
    "n_me_amide": Chem.MolFromSmarts("[NX3H0]([CH3])[CX3](=[OX1])"),
    "ester": Chem.MolFromSmarts("[#6][CX3](=[OX1])[OX2][#6]"),
    "oh_neutral": Chem.MolFromSmarts("[OX2H1;!$([OX2H1][CX3]=O);!$([OX2H1][SX4,PX4]=O)]"),
    "basic_n": Chem.MolFromSmarts(
        "[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*);!$(NC=N);!$(N[#7,#8])]"
    ),
    "guanidine_amidine": Chem.MolFromSmarts("[NX3,NX2]=[CX3]([NX3])[NX3,#6]"),
    "quat_n": Chem.MolFromSmarts("[NX4+]"),
    "acid_cooh": Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]"),
    "acid_sp": Chem.MolFromSmarts("[SX4,PX4](=O)(=O)[OX2H1,OX1-]"),
    "acid_tet": Chem.MolFromSmarts("c1nnn[nH]1"),
    "acid_acylsulf": Chem.MolFromSmarts("[CX3](=O)[NX3H1][SX4](=O)(=O)"),
    # Topological 5- and 6-membered intramolecular H-bond proximity
    "imhb_ring5": Chem.MolFromSmarts("[NX3H1,OX2H1]~[*]~[*]~[OX1,OX2,NX2,NX3]"),
    "imhb_ring6": Chem.MolFromSmarts("[NX3H1,OX2H1]~[*]~[*]~[*]~[OX1,OX2,NX2,NX3]"),
    "halogens": Chem.MolFromSmarts("[F,Cl,Br,I]"),
    "sulfonamide": Chem.MolFromSmarts("[SX4](=[OX1])(=[OX1])[NX3]"),
    "ether": Chem.MolFromSmarts("[#6;!$(C=O)][OX2][#6;!$(C=O)]"),
}

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)
_RDKIT_FP_GEN = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=512)

_ECFP_COLS: List[str] = [f"ecfp4_{i}" for i in range(512)]
_MACCS_COLS: List[str] = [f"maccs_{i}" for i in range(167)]
_RDKFP_COLS: List[str] = [f"rdkfp_{i}" for i in range(512)]
TIER0_FP_FEATURES: List[str] = _ECFP_COLS + _MACCS_COLS + _RDKFP_COLS

TIER0_BASE_FEATURES: List[str] = [
    # Core RDKit physicochemical
    "MW",
    "MolLogP",
    "TPSA",
    "LabuteASA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "FractionCSP3",
    "BertzCT",
    "NumAromaticRings",
    "NumAliphaticRings",
    "MaxRingSize",
    "HeavyAtomCount",
    "NOCount",
    "NHOHCount",
    "HallKierAlpha",
    "Kappa1",
    "Kappa2",
    "Kappa3",
    "Chi0v",
    "Chi1v",
    # Compact VSA summaries
    "PEOE_VSA_neg",
    "PEOE_VSA_zero",
    "PEOE_VSA_pos",
    "PEOE_VSA_polar",
    "SMR_VSA_low",
    "SMR_VSA_mid",
    "SMR_VSA_high",
    "SlogP_VSA_polar",
    "SlogP_VSA_mid",
    "SlogP_VSA_lipo",
    # Functional groups & macrocycle ratios
    "n_amide",
    "n_nme_amide",
    "n_ester",
    "n_sec_amide_nh",
    "n_oh",
    "n_basic_n",
    "n_acidic_g",
    "hbd_to_mw",
    "tpsa_to_mw",
    "nme_fraction",
    # pH 7.4 ionization features
    "ph74_net_charge",
    "ph74_abs_charge",
    "ph74_pos_centers",
    "ph74_neg_centers",
    "is_neutral_ph74",
    "is_basic_ph74",
    "is_zwitterion_ph74",
    "logd74_proxy",
    # Hill-climbed 2D physchem, BCUT2D, pH 7.4 species, IMHB-2D & bRo5 nonlinearities
    "logp_ph74",
    "tpsa_ph74",
    "delta_tpsa_ph74",
    "MolMR",
    "QED",
    "BCUT_MWHI",
    "BCUT_MWLOW",
    "BCUT_CHGHI",
    "BCUT_CHGLO",
    "BCUT_LOGPHI",
    "BCUT_LOGPLOW",
    "BCUT_MRHI",
    "BCUT_MRLOW",
    "MaxPartialCharge",
    "MinPartialCharge",
    "n_prox_donors_2d",
    "hbd_eff_2d",
    "n_halogens",
    "n_sulfonamide",
    "n_ether",
    "logp_sq",
    "logd_sq",
    "tpsa_x_absq",
    "logp_minus_tpsa",
    "logd_minus_tpsa",
    "mw_per_ha",
    "mr_to_mw",
    "hbd_per_ha",
    "hba_per_ha",
]


def get_tier0_feature_names(
    include_endpoint_indicator: bool = True,
    include_fingerprints: bool = False,
) -> List[str]:
    """Return ordered list of Tier 0 feature column names."""
    names = list(TIER0_BASE_FEATURES)
    if include_endpoint_indicator:
        names.append("is_pampa_papp")
    if include_fingerprints:
        names.extend(TIER0_FP_FEATURES)
    return names


def _safe_float(val: float, default: float = 0.0) -> float:
    fval = float(val)
    return fval if np.isfinite(fval) else default


def _perceive_ph74_with_mol(
    smiles: str, mol: Chem.Mol, ph: float = 7.4
) -> Tuple[int, int, int, Optional[Chem.Mol]]:
    """
    Single-pass OpenBabel ``CorrectForPH(7.4)`` returning charge tuple AND
    the protonated RDKit molecule (for ``logp_ph74`` / ``tpsa_ph74``).
    """
    if _HAS_OPENBABEL and _OB_CONV is not None and smiles:
        try:
            obmol = _ob.OBMol()
            if _OB_CONV.ReadString(obmol, smiles):
                obmol.CorrectForPH(ph)
                pos_atoms: Dict[int, int] = {}
                neg_atoms: Dict[int, int] = {}
                for atom in _ob.OBMolAtomIter(obmol):
                    q = int(atom.GetFormalCharge())
                    if q > 0:
                        pos_atoms[atom.GetIdx()] = q
                    elif q < 0:
                        neg_atoms[atom.GetIdx()] = -q

                dipolar_pos = set()
                dipolar_neg = set()
                for pidx in pos_atoms:
                    patom = obmol.GetAtom(pidx)
                    for nbr in _ob.OBAtomAtomIter(patom):
                        nidx = nbr.GetIdx()
                        if nidx in neg_atoms and nidx not in dipolar_neg:
                            dipolar_pos.add(pidx)
                            dipolar_neg.add(nidx)
                            break

                pos_centers = sum(q for idx, q in pos_atoms.items() if idx not in dipolar_pos)
                neg_centers = sum(q for idx, q in neg_atoms.items() if idx not in dipolar_neg)
                net_q = sum(pos_atoms.values()) - sum(neg_atoms.values())

                # Fast skip of MolFromSmiles + 2nd descriptor pass when molecule is unchanged (neutral)
                if not pos_atoms and not neg_atoms:
                    return 0, 0, 0, None
                out_smi = _OB_CONV.WriteString(obmol).strip().split()[0]
                ph_mol = Chem.MolFromSmiles(out_smi) if out_smi else None
                return int(net_q), int(pos_centers), int(neg_centers), ph_mol
        except Exception:
            pass

    net_q, pos_c, neg_c = _perceive_ph74_smarts(mol)
    return net_q, pos_c, neg_c, None


def featurize_mol_2d(
    mol_or_smiles: Union[str, Chem.Mol],
    endpoint_type: Optional[str] = None,
    include_endpoint_indicator: bool = True,
    include_fingerprints: bool = False,
    _smiles_hint: Optional[str] = None,
) -> Dict[str, float]:
    """
    Compute Tier 0 2D RDKit + pH 7.4 ionization (+ optional fingerprint) features.
    """
    if isinstance(mol_or_smiles, str):
        smiles = mol_or_smiles
        mol = Chem.MolFromSmiles(smiles)
    else:
        mol = mol_or_smiles
        if _smiles_hint is not None:
            smiles = _smiles_hint
        elif mol is not None:
            smiles = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        else:
            smiles = ""

    if mol is None:
        raise ValueError(f"Invalid molecule/SMILES passed to featurize_mol_2d: {mol_or_smiles!r}")

    mw = float(Descriptors.MolWt(mol))
    logp = float(Descriptors.MolLogP(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    labute_asa = float(rdMolDescriptors.CalcLabuteASA(mol))
    hbd = float(rdMolDescriptors.CalcNumHBD(mol))
    hba = float(rdMolDescriptors.CalcNumHBA(mol))
    rotb = float(rdMolDescriptors.CalcNumRotatableBonds(mol))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    bertz = float(GraphDescriptors.BertzCT(mol))
    arom_rings = float(rdMolDescriptors.CalcNumAromaticRings(mol))
    aliph_rings = float(rdMolDescriptors.CalcNumAliphaticRings(mol))
    atom_rings = mol.GetRingInfo().AtomRings()
    max_ring = float(max((len(r) for r in atom_rings), default=0))
    heavy = float(mol.GetNumHeavyAtoms())
    no_count = float(Lipinski.NOCount(mol))
    nhoh_count = float(Lipinski.NHOHCount(mol))
    hk_alpha = float(GraphDescriptors.HallKierAlpha(mol))
    kappa1 = float(GraphDescriptors.Kappa1(mol))
    kappa2 = float(GraphDescriptors.Kappa2(mol))
    kappa3 = _safe_float(GraphDescriptors.Kappa3(mol))
    chi0v = float(GraphDescriptors.Chi0v(mol))
    chi1v = float(GraphDescriptors.Chi1v(mol))

    peoe = rdMolDescriptors.PEOE_VSA_(mol)
    smr = rdMolDescriptors.SMR_VSA_(mol)
    slogp = rdMolDescriptors.SlogP_VSA_(mol)

    n_sec_amide = float(len(mol.GetSubstructMatches(_SMARTS_2D["sec_amide_nh"])))
    n_tert_amide = float(len(mol.GetSubstructMatches(_SMARTS_2D["tert_amide"])))
    n_amide = n_sec_amide + n_tert_amide
    n_nme = float(len(mol.GetSubstructMatches(_SMARTS_2D["n_me_amide"])))
    n_ester = float(len(mol.GetSubstructMatches(_SMARTS_2D["ester"])))
    n_oh = float(len(mol.GetSubstructMatches(_SMARTS_2D["oh_neutral"])))
    n_basic = float(
        len(mol.GetSubstructMatches(_SMARTS_2D["basic_n"]))
        + len(mol.GetSubstructMatches(_SMARTS_2D["guanidine_amidine"]))
        + len(mol.GetSubstructMatches(_SMARTS_2D["quat_n"]))
    )
    n_acid = float(
        len(mol.GetSubstructMatches(_SMARTS_2D["acid_cooh"]))
        + len(mol.GetSubstructMatches(_SMARTS_2D["acid_sp"]))
        + len(mol.GetSubstructMatches(_SMARTS_2D["acid_tet"]))
        + len(mol.GetSubstructMatches(_SMARTS_2D["acid_acylsulf"]))
    )

    ph74_q, ph74_pos, ph74_neg, ph_mol = _perceive_ph74_with_mol(smiles, mol)
    ph74_abs = float(abs(ph74_q))
    is_neut = 1.0 if (ph74_pos == 0 and ph74_neg == 0 and ph74_q == 0) else 0.0
    is_basic = 1.0 if ph74_q > 0 else 0.0
    is_zwit = 1.0 if (ph74_pos > 0 and ph74_neg > 0) else 0.0
    logd74_proxy = logp - 2.0 * ph74_abs - 1.5 * is_zwit

    logp_ph74 = float(Descriptors.MolLogP(ph_mol)) if ph_mol is not None else logp
    tpsa_ph74 = float(rdMolDescriptors.CalcTPSA(ph_mol)) if ph_mol is not None else tpsa
    mr = float(Descriptors.MolMR(mol))
    qed_val = _safe_float(QED.qed(mol))
    try:
        bcut = rdMolDescriptors.BCUT2D(mol)
    except Exception:
        bcut = [0.0] * 8
    max_q = _safe_float(Descriptors.MaxPartialCharge(mol))
    min_q = _safe_float(Descriptors.MinPartialCharge(mol))

    d5 = {m[0] for m in mol.GetSubstructMatches(_SMARTS_2D["imhb_ring5"])}
    d6 = {m[0] for m in mol.GetSubstructMatches(_SMARTS_2D["imhb_ring6"])}
    n_prox_donors = float(len(d5 | d6))
    hbd_eff_2d = max(0.0, hbd - 0.5 * n_prox_donors)
    n_halogens = float(len(mol.GetSubstructMatches(_SMARTS_2D["halogens"])))
    n_sulfonamide = float(len(mol.GetSubstructMatches(_SMARTS_2D["sulfonamide"])))
    n_ether = float(len(mol.GetSubstructMatches(_SMARTS_2D["ether"])))

    feats: Dict[str, float] = {
        "MW": mw,
        "MolLogP": logp,
        "TPSA": tpsa,
        "LabuteASA": labute_asa,
        "NumHDonors": hbd,
        "NumHAcceptors": hba,
        "NumRotatableBonds": rotb,
        "FractionCSP3": fsp3,
        "BertzCT": bertz,
        "NumAromaticRings": arom_rings,
        "NumAliphaticRings": aliph_rings,
        "MaxRingSize": max_ring,
        "HeavyAtomCount": heavy,
        "NOCount": no_count,
        "NHOHCount": nhoh_count,
        "HallKierAlpha": hk_alpha,
        "Kappa1": kappa1,
        "Kappa2": kappa2,
        "Kappa3": kappa3,
        "Chi0v": chi0v,
        "Chi1v": chi1v,
        "PEOE_VSA_neg": float(sum(peoe[:5])),
        "PEOE_VSA_zero": float(sum(peoe[5:8])),
        "PEOE_VSA_pos": float(sum(peoe[8:])),
        "PEOE_VSA_polar": float(sum(peoe[:3]) + sum(peoe[11:])),
        "SMR_VSA_low": float(sum(smr[:3])),
        "SMR_VSA_mid": float(sum(smr[3:7])),
        "SMR_VSA_high": float(sum(smr[7:])),
        "SlogP_VSA_polar": float(sum(slogp[:4])),
        "SlogP_VSA_mid": float(sum(slogp[4:7])),
        "SlogP_VSA_lipo": float(sum(slogp[7:])),
        "n_amide": n_amide,
        "n_nme_amide": n_nme,
        "n_ester": n_ester,
        "n_sec_amide_nh": n_sec_amide,
        "n_oh": n_oh,
        "n_basic_n": n_basic,
        "n_acidic_g": n_acid,
        "hbd_to_mw": hbd / max(mw, 1.0),
        "tpsa_to_mw": tpsa / max(mw, 1.0),
        "nme_fraction": (n_nme / n_amide) if n_amide > 0.0 else 0.0,
        "ph74_net_charge": float(ph74_q),
        "ph74_abs_charge": ph74_abs,
        "ph74_pos_centers": float(ph74_pos),
        "ph74_neg_centers": float(ph74_neg),
        "is_neutral_ph74": is_neut,
        "is_basic_ph74": is_basic,
        "is_zwitterion_ph74": is_zwit,
        "logd74_proxy": float(logd74_proxy),
        "logp_ph74": logp_ph74,
        "tpsa_ph74": tpsa_ph74,
        "delta_tpsa_ph74": tpsa_ph74 - tpsa,
        "MolMR": mr,
        "QED": qed_val,
        "BCUT_MWHI": _safe_float(bcut[0]),
        "BCUT_MWLOW": _safe_float(bcut[1]),
        "BCUT_CHGHI": _safe_float(bcut[2]),
        "BCUT_CHGLO": _safe_float(bcut[3]),
        "BCUT_LOGPHI": _safe_float(bcut[4]),
        "BCUT_LOGPLOW": _safe_float(bcut[5]),
        "BCUT_MRHI": _safe_float(bcut[6]),
        "BCUT_MRLOW": _safe_float(bcut[7]),
        "MaxPartialCharge": max_q,
        "MinPartialCharge": min_q,
        "n_prox_donors_2d": n_prox_donors,
        "hbd_eff_2d": hbd_eff_2d,
        "n_halogens": n_halogens,
        "n_sulfonamide": n_sulfonamide,
        "n_ether": n_ether,
        "logp_sq": logp * logp,
        "logd_sq": logd74_proxy * logd74_proxy,
        "tpsa_x_absq": tpsa * ph74_abs,
        "logp_minus_tpsa": logp - 0.02 * tpsa,
        "logd_minus_tpsa": logd74_proxy - 0.02 * tpsa,
        "mw_per_ha": mw / max(heavy, 1.0),
        "mr_to_mw": mr / max(mw, 1.0),
        "hbd_per_ha": hbd / max(heavy, 1.0),
        "hba_per_ha": hba / max(heavy, 1.0),
    }

    if include_endpoint_indicator:
        feats["is_pampa_papp"] = 1.0 if endpoint_type == "Log Papp" else 0.0

    if include_fingerprints:
        ecfp = np.log1p(_MORGAN_GEN.GetCountFingerprintAsNumPy(mol))
        maccs = np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.float64)
        rdk = _RDKIT_FP_GEN.GetFingerprintAsNumPy(mol).astype(np.float64)
        for idx, v in enumerate(ecfp):
            feats[f"ecfp4_{idx}"] = float(v)
        for idx, v in enumerate(maccs):
            feats[f"maccs_{idx}"] = float(v)
        for idx, v in enumerate(rdk):
            feats[f"rdkfp_{idx}"] = float(v)

    return feats


def featurize_dataframe_2d(
    df: pd.DataFrame,
    smiles_col: str = "smiles",
    endpoint_col: Optional[str] = "endpoint_type",
    include_endpoint_indicator: bool = True,
    include_fingerprints: bool = False,
) -> Tuple[pd.DataFrame, float]:
    """
    Featurize a dataset DataFrame and return ``(features_df, ms_per_mol)``.
    """
    t0 = time.perf_counter()
    rows: List[Dict[str, float]] = []
    fp_rows: List[np.ndarray] = []
    has_ep = endpoint_col is not None and endpoint_col in df.columns
    smis = df[smiles_col].astype(str).tolist()
    eps = (
        [str(v) if pd.notna(v) else None for v in df[endpoint_col].tolist()]
        if has_ep
        else [None] * len(smis)
    )
    for smi, ep in zip(smis, eps):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES in featurize_dataframe_2d: {smi!r}")
        rows.append(
            featurize_mol_2d(
                mol,
                endpoint_type=ep,
                include_endpoint_indicator=include_endpoint_indicator,
                include_fingerprints=False,
                _smiles_hint=smi,
            )
        )
        if include_fingerprints:
            ecfp = np.log1p(_MORGAN_GEN.GetCountFingerprintAsNumPy(mol))
            maccs = np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.float64)
            rdk = _RDKIT_FP_GEN.GetFingerprintAsNumPy(mol).astype(np.float64)
            fp_rows.append(np.concatenate([ecfp, maccs, rdk]))

    pure_cols = get_tier0_feature_names(
        include_endpoint_indicator=include_endpoint_indicator,
        include_fingerprints=False,
    )
    feat_df = pd.DataFrame(rows, columns=pure_cols)
    if include_fingerprints and fp_rows:
        fp_mat = np.vstack(fp_rows)
        fp_df = pd.DataFrame(fp_mat, columns=TIER0_FP_FEATURES, index=feat_df.index)
        feat_df = pd.concat([feat_df, fp_df], axis=1)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_mol = elapsed_ms / max(len(df), 1)
    return feat_df, float(ms_per_mol)


def build_and_cache_tier0_features(
    data_dir: Union[str, Path] = DEFAULT_OUTPUT_DIR,
    include_endpoint_indicator: bool = True,
    include_fingerprints: bool = True,
) -> Dict[str, object]:
    """
    Compute and cache ``tier0_pampa_500.csv`` and ``tier0_caco2_ext.csv`` in ``data_dir``.

    Caches the full feature set (79 Pure 2D PhysChem + 1,191 fingerprints when
    ``include_fingerprints=True``) so downstream callers can slice either Pure 2D
    or Full Tier 0 cleanly from the cached CSV.
    """
    out_dir = Path(data_dir)
    pampa_df = pd.read_csv(out_dir / "pampa_subset_500.csv")
    caco_df = pd.read_csv(out_dir / "caco2_passive_ext.csv")

    pampa_feats, pampa_ms = featurize_dataframe_2d(
        pampa_df,
        include_endpoint_indicator=include_endpoint_indicator,
        include_fingerprints=include_fingerprints,
    )
    caco_feats, caco_ms = featurize_dataframe_2d(
        caco_df,
        include_endpoint_indicator=include_endpoint_indicator,
        include_fingerprints=include_fingerprints,
    )

    assert np.isfinite(pampa_feats.to_numpy()).all(), "NaN/Inf in Tier 0 PAMPA features!"
    assert np.isfinite(caco_feats.to_numpy()).all(), "NaN/Inf in Tier 0 Caco-2 features!"

    pampa_out = pd.concat(
        [
            pampa_df[["id", "smiles", "inchikey", "y", "split", "cv_fold", "butina_cluster"]],
            pampa_feats,
        ],
        axis=1,
    )
    caco_out = pd.concat(
        [
            caco_df[
                [
                    "id",
                    "smiles",
                    "inchikey",
                    "y",
                    "endpoint_type",
                    "in_pampa_train",
                    "butina_cluster",
                ]
            ],
            caco_feats,
        ],
        axis=1,
    )

    pampa_cache_path = out_dir / "tier0_pampa_500.csv"
    caco_cache_path = out_dir / "tier0_caco2_ext.csv"
    pampa_out.to_csv(pampa_cache_path, index=False)
    caco_out.to_csv(caco_cache_path, index=False)

    pure_cols = get_tier0_feature_names(
        include_endpoint_indicator=include_endpoint_indicator,
        include_fingerprints=False,
    )
    return {
        "pampa_cache_path": str(pampa_cache_path),
        "caco2_cache_path": str(caco_cache_path),
        "n_pure2d_features": len(pure_cols),
        "n_total_features": len(pampa_feats.columns),
        "pampa_ms_per_mol": pampa_ms,
        "caco2_ms_per_mol": caco_ms,
    }


if __name__ == "__main__":
    import json

    res = build_and_cache_tier0_features()
    print(json.dumps(res, indent=2))
