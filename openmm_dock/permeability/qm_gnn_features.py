"""
Pretrained 3D QM-GNN Embeddings, 3D QM-ESP sigma-Profiles & QM Deprotonation Thermodynamics.

Provides zero-pip-conflict quantum-mechanical featurization for macrocycle ensembles
using standalone AIMNet2 (wB97M-D3/def2-TZVPP) TorchScript weights loaded via
``torch.jit.load`` on Apple Silicon / CPU:

1. **AIMNet2 Batched QM Inference & Internal Atomic Latent Embeddings (``aim``)**:
   - Evaluates conformation-dependent DFT energies (kcal/mol) and conserved DFT
     atomic partial charges ``q_i^QM(R)`` for neutral and charged (``+1/+2/-1``)
     macrocycles across water-relaxed and membrane-relaxed conformer ensembles.
   - Extracts internal 256-dim ``aim`` atomic message-passing vectors pooled
     separately over all atoms, polar N/O/S/P atoms, H-bond donor hydrogens, and
     apolar C atoms (Boltzmann-weighted in water vs membrane, plus cosine shifts
     and optional flattened columns for CV PCA/SVD compression).

2. **3D QM-ESP sigma-Profile & Politzer GIPF Descriptors**:
   - Evaluates the molecular electrostatic potential ``V(r_s)`` in kcal/(mol*e) on
     an exclusion-filtered Fibonacci vdW surface mesh (``1.25 * R_Bondi``).
   - Emits Politzer GIPF descriptors (``V_s_max``, ``V_s_min``, ``sigma_+^2``,
     ``sigma_-^2``, ``sigma_tot^2``, electrostatic balance ``nu``, average local
     polarity ``Pi``), a 7-bin COSMO-RS-like area-weighted sigma-profile histogram,
     QM dipole/charge polarization metrics, and chameleonic shifts between water
     and membrane ensembles.

3. **First-Principles QM Deprotonation & Micro-pKa Thermodynamics**:
   - For ionizable macrocycles (``ph74_charge != 0``), computes conformation-dependent
     AIMNet2 DFT proton-affinity / deprotonation delta ``dE_DFT(neutral - charged)``
     plus local QM-ESP / DFT charge at the ionizable basic/acidic heteroatom,
     paired with continuous SMARTS micro-pKa and ``log_f_neutral(pH 7.4)``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from .descriptors_3d import BONDI_RADII, E_ANGSTROM_TO_DEBYE, KB_KCAL_MOL_K


_HARTREE_TO_KCAL = 627.5094740631
_EV_TO_KCAL = 23.06054783061903
_COULOMB_KCAL_A_E2 = 332.06371329919216
_SURFACE_SCALE = 1.25

# Calibrated AIMNet2 wB97M-D3/def2-TZVPP gas-phase reference protonation deltas (kcal/mol)
_REF_AMINE_PA_KCAL = 222.8188
_REF_ACID_PA_KCAL = 357.1044

# Elements supported by AIMNet2 (H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I)
AIMNET2_SUPPORTED_Z = frozenset({1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53})

_DEFAULT_MODEL_URL = (
    "https://github.com/zubatyuk/aimnet-model-zoo/raw/main/aimnet2/aimnet2_wb97m_0.jpt"
)
_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_MODEL_PATH = _REPO_ROOT / "scratch" / "qm_models" / "aimnet2_wb97m_0.jpt"

# 7 COSMO-RS-like ESP bins in kcal/(mol*e):
#   bin0: <= -25 (strong HBA), bin1: (-25, -12] (mod HBA), bin2: (-12, -5] (weak neg),
#   bin3: (-5, +5] (nonpolar/hydrophobic), bin4: (+5, +12] (weak pos),
#   bin5: (+12, +25] (mod HBD), bin6: > +25 (strong HBD)
_SIGMA_BIN_EDGES = (-25.0, -12.0, -5.0, 5.0, 12.0, 25.0)

_POOL_NAMES = ("all", "polar_no", "hbd_h", "apolar_c")
_LATENT_DIM = 256

_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: Dict[Tuple[str, str], Any] = {}
_UNIT_SPHERE_CACHE: Dict[int, np.ndarray] = {}
_SMARTS_CACHE: Optional[Dict[str, Tuple[Chem.Mol, float]]] = None
_BASIC_N_SMARTS: Optional[Chem.Mol] = None
_ACID_O_SMARTS: Optional[Chem.Mol] = None


@dataclass
class QMGNNFeatureResult:
    """Container for AIMNet2 QM-GNN features, DFT charges, and pooled latent embeddings."""

    features: Dict[str, float]
    charges_water: np.ndarray
    charges_membrane: np.ndarray
    energies_dft_water: np.ndarray
    energies_dft_membrane: np.ndarray
    latent_water: Dict[str, np.ndarray] = field(default_factory=dict)
    latent_membrane: Dict[str, np.ndarray] = field(default_factory=dict)
    eval_time_s: float = 0.0
    qm_ok: bool = True


def _fibonacci_unit_sphere(n_points: int) -> np.ndarray:
    """Return deterministic unit vectors roughly uniformly distributed on S^2."""
    n = max(4, int(n_points))
    cached = _UNIT_SPHERE_CACHE.get(n)
    if cached is not None:
        return cached

    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / float(n))
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    theta = golden_angle * idx
    pts = np.stack(
        [
            np.sin(phi) * np.cos(theta),
            np.sin(phi) * np.sin(theta),
            np.cos(phi),
        ],
        axis=1,
    )
    _UNIT_SPHERE_CACHE[n] = pts
    return pts


def _boltzmann_weights(energies_kcal: np.ndarray, temperature_k: float = 300.0) -> np.ndarray:
    """Compute numerically stable Boltzmann weights from kcal/mol energies."""
    e = np.asarray(energies_kcal, dtype=np.float64).reshape(-1)
    if e.size == 0 or not np.all(np.isfinite(e)):
        return np.full(max(1, e.size), 1.0 / max(1, e.size), dtype=np.float64)
    kt = max(KB_KCAL_MOL_K * float(temperature_k), 1e-8)
    shifted = np.clip(e - float(np.min(e)), 0.0, 500.0)
    w = np.exp(-shifted / kt)
    s = float(np.sum(w))
    if s <= 0.0 or not np.isfinite(s):
        return np.full(e.size, 1.0 / float(e.size), dtype=np.float64)
    return w / s


def resolve_aimnet2_model_path(
    model_path: Optional[Union[str, Path]] = None,
    auto_download: bool = True,
) -> Path:
    """Resolve or download the standalone AIMNet2 TorchScript `.jpt` weights."""
    path = Path(model_path) if model_path is not None else _DEFAULT_MODEL_PATH
    if path.is_file() and path.stat().st_size > 1_000_000:
        return path
    if not auto_download:
        raise FileNotFoundError(f"AIMNet2 TorchScript weights not found at {path}")

    import requests

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".jpt.tmp")
    resp = requests.get(_DEFAULT_MODEL_URL, timeout=120)
    resp.raise_for_status()
    tmp_path.write_bytes(resp.content)
    tmp_path.replace(path)
    return path


class AIMNet2TorchWrapper:
    """Pure-PyTorch wrapper around standalone AIMNet2 TorchScript weights."""

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        device: str = "cpu",
        auto_download: bool = True,
    ) -> None:
        import torch

        # Note: aimnet2_wb97m_0.jpt outputs float64 energies internally; Apple MPS
        # does not support float64 tensors, so CPU is the reliable fast backend.
        self.device = str(device)
        if self.device == "mps":
            self.device = "cpu"
        self.model_path = resolve_aimnet2_model_path(model_path, auto_download=auto_download)
        key = (str(self.model_path.resolve()), self.device)
        with _MODEL_CACHE_LOCK:
            mod = _MODEL_CACHE.get(key)
            if mod is None:
                mod = torch.jit.load(str(self.model_path), map_location=self.device)
                mod.eval()
                _MODEL_CACHE[key] = mod
        self.model = mod
        self.cutoff = float(getattr(self.model, "cutoff", 5.0))

    @staticmethod
    def _build_nbmat_batch(coords_b: Any, cutoff: float) -> Any:
        """Build vectorized symmetric neighbor matrix for batched conformers."""
        import torch

        b_size, n_atoms, _ = coords_b.shape
        # Disabling mm_for_euclid_dist avoids ~1e-3 float32 diagonal noise.
        dists = torch.cdist(
            coords_b,
            coords_b,
            compute_mode="donot_use_mm_for_euclid_dist",
        )
        eye = torch.eye(n_atoms, dtype=torch.bool, device=coords_b.device).unsqueeze(0)
        mask = (~eye) & (dists <= cutoff)
        counts = mask.sum(dim=-1)
        max_nb = max(1, int(counts.max().item()))

        vals, idx = torch.topk(
            mask.to(torch.float32),
            k=max_nb,
            dim=-1,
            largest=True,
            sorted=False,
        )
        offsets = (
            torch.arange(b_size, device=coords_b.device, dtype=torch.int32) * n_atoms
        ).view(b_size, 1, 1)
        idx_global = idx.to(torch.int32) + offsets
        pad_val = b_size * n_atoms
        idx_global = torch.where(
            vals > 0.5,
            idx_global,
            torch.full_like(idx_global, pad_val),
        )
        nbmat = idx_global.reshape(b_size * n_atoms, max_nb)
        pad_row = torch.full((1, max_nb), pad_val, dtype=torch.int32, device=coords_b.device)
        return torch.cat([nbmat, pad_row], dim=0)

    def evaluate_batch(
        self,
        coords_A: np.ndarray,
        atomic_nums: Sequence[int],
        charges: Union[float, Sequence[float]] = 0.0,
        chunk_size: int = 32,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate batched coordinates `(K, N, 3)` returning `(energies_kcal, q_qm, aim)`.

        Returns:
            energies_kcal: shape ``(K,)`` float64
            q_qm: shape ``(K, N)`` float64
            aim: shape ``(K, N, 256)`` float32
        """
        import torch

        coords_np = np.asarray(coords_A, dtype=np.float32)
        if coords_np.ndim == 2:
            coords_np = coords_np[None, :, :]
        k_tot, n_atoms, _ = coords_np.shape
        nums_arr = np.asarray(atomic_nums, dtype=np.int32).reshape(-1)
        if nums_arr.shape[0] != n_atoms:
            raise ValueError(f"Expected {n_atoms} atomic numbers, got {nums_arr.shape[0]}")
        if np.ndim(charges) == 0:
            q_arr = np.full((k_tot,), float(charges), dtype=np.float32)
        else:
            q_arr = np.asarray(charges, dtype=np.float32).reshape(-1)
            if q_arr.shape[0] != k_tot:
                raise ValueError(f"Expected {k_tot} molecular charges, got {q_arr.shape[0]}")

        energies_out = np.empty(k_tot, dtype=np.float64)
        charges_out = np.empty((k_tot, n_atoms), dtype=np.float64)
        aim_out = np.empty((k_tot, n_atoms, _LATENT_DIM), dtype=np.float32)

        nums_t = torch.from_numpy(nums_arr).to(device=self.device)
        cutoff_lr_t = torch.tensor(float("inf"), dtype=torch.float32, device=self.device)

        with torch.no_grad(), torch.jit.optimized_execution(False):
            for start in range(0, k_tot, max(1, int(chunk_size))):
                end = min(k_tot, start + max(1, int(chunk_size)))
                b_size = end - start
                c_b = torch.from_numpy(np.ascontiguousarray(coords_np[start:end])).to(
                    device=self.device
                )
                nums_flat = nums_t.unsqueeze(0).expand(b_size, n_atoms).reshape(b_size * n_atoms)
                mol_idx = (
                    torch.arange(b_size, dtype=torch.int32, device=self.device)
                    .unsqueeze(1)
                    .expand(b_size, n_atoms)
                    .reshape(b_size * n_atoms)
                )
                data = {
                    "coord": torch.nn.functional.pad(
                        c_b.reshape(b_size * n_atoms, 3), (0, 0, 0, 1), value=0.0
                    ),
                    "numbers": torch.nn.functional.pad(nums_flat, (0, 1), value=0),
                    "charge": torch.from_numpy(np.ascontiguousarray(q_arr[start:end])).to(
                        device=self.device
                    ),
                    "mol_idx": torch.nn.functional.pad(mol_idx, (0, 1), value=max(0, b_size - 1)),
                    "nbmat": self._build_nbmat_batch(c_b, self.cutoff),
                    "nbmat_lr": self._build_nbmat_batch(c_b, float("inf")),
                    "cutoff_lr": cutoff_lr_t,
                }
                out = self.model(data)
                e_ev = out["energy"][:b_size].detach().cpu().numpy().astype(np.float64)
                q_pred = out["charges"][: b_size * n_atoms].detach().cpu().numpy().reshape(b_size, n_atoms)
                aim_pred = out["aim"][: b_size * n_atoms].detach().cpu().numpy().reshape(
                    b_size, n_atoms, _LATENT_DIM
                )
                energies_out[start:end] = e_ev * _EV_TO_KCAL
                charges_out[start:end] = q_pred.astype(np.float64)
                aim_out[start:end] = aim_pred.astype(np.float32)

        return energies_out, charges_out, aim_out


def compute_qm_esp_descriptors(
    coords_A: np.ndarray,
    charges_qm: np.ndarray,
    atomic_nums: Sequence[int],
    points_per_atom: int = 16,
) -> Dict[str, float]:
    """Compute Politzer GIPF, 7-bin COSMO-RS sigma-profile, and QM dipole for one conformer."""
    xyz = np.asarray(coords_A, dtype=np.float64)
    q = np.asarray(charges_qm, dtype=np.float64).reshape(-1)
    z_arr = np.asarray(atomic_nums, dtype=np.int64).reshape(-1)
    n_atoms = xyz.shape[0]

    r_vdw = np.array([BONDI_RADII.get(int(z), 1.70) for z in z_arr], dtype=np.float64)
    r_surf = _SURFACE_SCALE * r_vdw
    unit_pts = _fibonacci_unit_sphere(points_per_atom)
    m_pts = unit_pts.shape[0]

    # Candidate surface points: (n_atoms, m_pts, 3) -> (n_atoms * m_pts, 3)
    surf_pts = (xyz[:, None, :] + r_surf[:, None, None] * unit_pts[None, :, :]).reshape(-1, 3)
    pt_areas = np.repeat((4.0 * math.pi * (r_surf ** 2)) / float(m_pts), m_pts)

    # Distance from each candidate point to every atom
    diff = surf_pts[:, None, :] - xyz[None, :, :]
    dists = np.sqrt(np.sum(diff * diff, axis=-1))

    # Keep points strictly outside all atoms' scaled vdW spheres (allow tiny tolerance for parent atom)
    inside_any = np.any(dists < (0.995 * r_surf[None, :]), axis=1)
    keep = ~inside_any
    if not np.any(keep):
        keep = np.ones(surf_pts.shape[0], dtype=bool)

    d_keep = np.maximum(dists[keep], 0.5)
    w = pt_areas[keep]
    w_sum = max(float(np.sum(w)), 1e-12)

    # Electrostatic potential V(r_s) in kcal/(mol*e)
    v_esp = _COULOMB_KCAL_A_E2 * ((1.0 / d_keep) @ q)

    v_max = float(np.max(v_esp))
    v_min = float(np.min(v_esp))
    v_mean = float(np.sum(w * v_esp) / w_sum)

    pos_mask = v_esp > 0.0
    neg_mask = v_esp < 0.0
    if np.any(pos_mask):
        w_pos = w[pos_mask]
        w_pos_sum = max(float(np.sum(w_pos)), 1e-12)
        v_pos = v_esp[pos_mask]
        mean_pos = float(np.sum(w_pos * v_pos) / w_pos_sum)
        var_pos = float(np.sum(w_pos * ((v_pos - mean_pos) ** 2)) / w_pos_sum)
        pos_frac = float(w_pos_sum / w_sum)
    else:
        mean_pos = 0.0
        var_pos = 0.0
        pos_frac = 0.0

    if np.any(neg_mask):
        w_neg = w[neg_mask]
        w_neg_sum = max(float(np.sum(w_neg)), 1e-12)
        v_neg = v_esp[neg_mask]
        mean_neg = float(np.sum(w_neg * v_neg) / w_neg_sum)
        var_neg = float(np.sum(w_neg * ((v_neg - mean_neg) ** 2)) / w_neg_sum)
        neg_frac = float(w_neg_sum / w_sum)
    else:
        mean_neg = 0.0
        var_neg = 0.0
        neg_frac = 0.0

    var_tot = var_pos + var_neg
    nu = float((var_pos * var_neg) / (var_tot ** 2)) if var_tot > 1e-12 else 0.0
    pi_pol = float(np.sum(w * np.abs(v_esp - v_mean)) / w_sum)

    # Higher moments of V(r_s)
    std_all = math.sqrt(max(float(np.sum(w * ((v_esp - v_mean) ** 2)) / w_sum), 0.0))
    if std_all > 1e-8:
        z_v = (v_esp - v_mean) / std_all
        skew_v = float(np.sum(w * (z_v ** 3)) / w_sum)
        kurt_v = float(np.sum(w * (z_v ** 4)) / w_sum) - 3.0
    else:
        skew_v = 0.0
        kurt_v = 0.0

    # 7-bin COSMO-RS-like sigma-profile histogram
    bin_idx = np.digitize(v_esp, _SIGMA_BIN_EDGES, right=True)
    bin_areas = np.bincount(bin_idx, weights=w, minlength=7).astype(np.float64)
    bin_fracs = bin_areas / w_sum

    # 3D QM dipole (centered at geometric centroid for charge-invariant origin)
    centroid = np.mean(xyz, axis=0, keepdims=True)
    dipole_vec = np.sum((xyz - centroid) * q[:, None], axis=0)
    dipole_debye = float(np.linalg.norm(dipole_vec) * E_ANGSTROM_TO_DEBYE)

    out: Dict[str, float] = {
        "qm_esp_max": v_max,
        "qm_esp_min": v_min,
        "qm_esp_range": v_max - v_min,
        "qm_esp_mean": v_mean,
        "qm_esp_mean_pos": mean_pos,
        "qm_esp_mean_neg": mean_neg,
        "qm_esp_var_pos": var_pos,
        "qm_esp_var_neg": var_neg,
        "qm_esp_var_tot": var_tot,
        "qm_esp_nu": nu,
        "qm_esp_pi": pi_pol,
        "qm_esp_skew": skew_v,
        "qm_esp_kurt": kurt_v,
        "qm_esp_area_total": w_sum,
        "qm_esp_pos_frac": pos_frac,
        "qm_esp_neg_frac": neg_frac,
        "qm_esp_hydrophobic_frac": float(bin_fracs[3]),
        "qm_sigma_hb_acc_area": float(bin_areas[0] + bin_areas[1]),
        "qm_sigma_nonpolar_area": float(bin_areas[3]),
        "qm_sigma_hb_don_area": float(bin_areas[5] + bin_areas[6]),
        "qm_dipole_debye": dipole_debye,
    }
    for b in range(7):
        out[f"qm_sigma_bin{b}_frac"] = float(bin_fracs[b])
    return out


def _get_pka_smarts() -> Tuple[Dict[str, Tuple[Chem.Mol, float]], Chem.Mol, Chem.Mol]:
    """Lazily compile SMARTS patterns for fast micro-pKa & ionizable-site detection."""
    global _SMARTS_CACHE, _BASIC_N_SMARTS, _ACID_O_SMARTS
    if _SMARTS_CACHE is None:
        raw_rules = {
            # Basic nitrogen classes (approximate intrinsic aqueous pKa)
            "guanidine_amidine": ("[NX3,NX2]=[CX3]([NX3])[NX3,#6]", 12.5),
            "tert_aliphatic_n": ("[NX3;H0;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*);!$(NC=N);!$(N[#7,#8])]", 9.8),
            "sec_aliphatic_n": ("[NX3;H1;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*);!$(NC=N);!$(N[#7,#8])]", 10.3),
            "prim_aliphatic_n": ("[NX3;H2;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*);!$(NC=N);!$(N[#7,#8])]", 10.5),
            "beta_oxy_amine": ("[NX3;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*)][CX4][CX4][OX2]", 8.6),
            "pyridine_n": ("[nX2;r6]", 5.2),
            "aniline_n": ("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O)][a]", 4.6),
            # Acidic classes (approximate intrinsic aqueous pKa)
            "cooh": ("[CX3](=O)[OX2H1,OX1-]", 4.2),
            "acylsulfonamide": ("[CX3](=O)[NX3H1][SX4](=O)(=O)", 4.5),
            "tetrazole": ("c1nnn[nH]1", 4.9),
            "sulfonic_phosphonic": ("[SX4,PX4](=O)(=O)[OX2H1,OX1-]", 2.0),
            "phenol": ("[OX2H1][a]", 9.9),
        }
        _SMARTS_CACHE = {k: (Chem.MolFromSmarts(pat), val) for k, (pat, val) in raw_rules.items()}
        _BASIC_N_SMARTS = Chem.MolFromSmarts(
            "[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*);!$(NC=N);!$(N[#7,#8])]"
        )
        _ACID_O_SMARTS = Chem.MolFromSmarts(
            "[OX2H1;$([OX2H1][CX3,SX4,PX4]=O),$([OX2H1][a])]"
        )
    return _SMARTS_CACHE, _BASIC_N_SMARTS, _ACID_O_SMARTS


def estimate_micro_pka_ph74(mol: Chem.Mol, ph: float = 7.4) -> Dict[str, Any]:
    """Estimate continuous micro-pKa and ``log_f_neutral(pH 7.4)`` via SMARTS rules."""
    rules, basic_pat, acid_pat = _get_pka_smarts()
    base_pkas: List[float] = []
    acid_pkas: List[float] = []

    beta_oxy_atoms = {m[0] for m in mol.GetSubstructMatches(rules["beta_oxy_amine"][0])}
    for key in ("guanidine_amidine", "tert_aliphatic_n", "sec_aliphatic_n", "prim_aliphatic_n", "pyridine_n", "aniline_n"):
        pat, pka_base = rules[key]
        for match in mol.GetSubstructMatches(pat):
            pka = pka_base
            if match[0] in beta_oxy_atoms and key in ("tert_aliphatic_n", "sec_aliphatic_n", "prim_aliphatic_n"):
                pka -= 1.2
            base_pkas.append(pka)

    for key in ("cooh", "acylsulfonamide", "tetrazole", "sulfonic_phosphonic", "phenol"):
        pat, pka_acid = rules[key]
        for _ in mol.GetSubstructMatches(pat):
            acid_pkas.append(pka_acid)

    # Henderson-Hasselbalch neutral fraction: f_neut = 1 / (1 + sum 10^(pKa_b - pH) + sum 10^(pH - pKa_a))
    denom = 1.0
    for pka in base_pkas:
        denom += 10.0 ** max(-20.0, min(12.0, pka - ph))
    for pka in acid_pkas:
        denom += 10.0 ** max(-20.0, min(12.0, ph - pka))

    log_f_neutral = float(-math.log10(denom))
    pka_most_basic = float(max(base_pkas)) if base_pkas else 0.0
    pka_most_acidic = float(min(acid_pkas)) if acid_pkas else 14.0

    basic_indices = [int(m[0]) for m in mol.GetSubstructMatches(basic_pat)]
    acid_indices = [int(m[0]) for m in mol.GetSubstructMatches(acid_pat)]

    return {
        "pka_est_most_basic": pka_most_basic,
        "pka_est_most_acidic": pka_most_acidic,
        "n_ionizable_basic": float(len(base_pkas)),
        "n_ionizable_acidic": float(len(acid_pkas)),
        "log_f_neutral_ph74": log_f_neutral,
        "basic_indices": basic_indices,
        "acid_indices": acid_indices,
    }


def _classify_atom_pools(mol: Chem.Mol) -> Dict[str, np.ndarray]:
    """Return boolean masks over atoms for the 4 QM-GNN latent pooling groups."""
    n_atoms = mol.GetNumAtoms()
    all_mask = np.ones(n_atoms, dtype=bool)
    polar_no = np.zeros(n_atoms, dtype=bool)
    hbd_h = np.zeros(n_atoms, dtype=bool)
    apolar_c = np.zeros(n_atoms, dtype=bool)

    for idx, atom in enumerate(mol.GetAtoms()):
        z = atom.GetAtomicNum()
        if z in (7, 8, 15, 16):
            polar_no[idx] = True
        elif z == 6:
            # Apolar carbon: not carbonyl/guanidine C bonded to >=2 electronegative hetero atoms
            n_polar_nb = sum(1 for nb in atom.GetNeighbors() if nb.GetAtomicNum() in (7, 8, 16))
            if n_polar_nb <= 1:
                apolar_c[idx] = True
        elif z == 1:
            nbs = atom.GetNeighbors()
            if nbs and nbs[0].GetAtomicNum() in (7, 8, 16):
                hbd_h[idx] = True

    return {
        "all": all_mask,
        "polar_no": polar_no,
        "hbd_h": hbd_h,
        "apolar_c": apolar_c,
    }


def _pool_aim_vectors(
    aim: np.ndarray,
    weights: np.ndarray,
    pools: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Boltzmann-average and mask-pool `(K, N, 256)` atomic embeddings into `(4, 256)`."""
    # Boltzmann-average over conformers first -> (N, 256)
    aim_boltz = np.tensordot(weights, aim.astype(np.float64), axes=(0, 0))
    pooled: Dict[str, np.ndarray] = {}
    for name in _POOL_NAMES:
        mask = pools[name]
        if np.any(mask):
            pooled[name] = np.mean(aim_boltz[mask], axis=0)
        else:
            pooled[name] = np.zeros(_LATENT_DIM, dtype=np.float64)
    return pooled


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 1.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def _local_ionizable_protonate_3d(
    mol: Chem.Mol,
    coords_subset: np.ndarray,
    site_indices: Sequence[int],
    target_charge: int,
) -> Optional[Tuple[Chem.Mol, np.ndarray]]:
    """Construct 3D ionized geometries preserving the neutral macrocycle ring conformation."""
    if not site_indices or target_charge == 0:
        return None
    n_sites = abs(int(target_charge))
    chosen = list(site_indices[:n_sites])

    # Build template with conformer 0 so AddHs(addCoords=True) places new protons cleanly
    base = Chem.Mol(mol)
    base.RemoveAllConformers()
    conf0 = Chem.Conformer(mol.GetNumAtoms())
    for i in range(mol.GetNumAtoms()):
        conf0.SetAtomPosition(i, coords_subset[0, i].tolist())
    base.AddConformer(conf0, assignId=True)

    try:
        if target_charge > 0:
            rw = Chem.RWMol(base)
            for idx in chosen:
                atom = rw.GetAtomWithIdx(int(idx))
                atom.SetFormalCharge(atom.GetFormalCharge() + 1)
            m_ion = rw.GetMol()
            Chem.SanitizeMol(m_ion)
            m_ion = Chem.AddHs(m_ion, addCoords=True, onlyOnAtoms=chosen)
            # Build all conformers by copying heavy/existing coords and relaxing added Hs
            out_coords = np.empty((coords_subset.shape[0], m_ion.GetNumAtoms(), 3), dtype=np.float64)
            n_orig = mol.GetNumAtoms()
            for k in range(coords_subset.shape[0]):
                mk = Chem.Mol(m_ion)
                mk.RemoveAllConformers()
                ck = Chem.Conformer(mk.GetNumAtoms())
                for i in range(n_orig):
                    ck.SetAtomPosition(i, coords_subset[k, i].tolist())
                # Initialize new H atoms near parent N using conf0's relative vector
                ref_conf = m_ion.GetConformer()
                for h_idx in range(n_orig, mk.GetNumAtoms()):
                    nb = mk.GetAtomWithIdx(h_idx).GetNeighbors()[0].GetIdx()
                    rel = np.array(ref_conf.GetAtomPosition(h_idx)) - np.array(ref_conf.GetAtomPosition(nb))
                    pos = coords_subset[k, nb] + rel
                    ck.SetAtomPosition(h_idx, pos.tolist())
                mk.AddConformer(ck, assignId=True)
                try:
                    mp = AllChem.MMFFGetMoleculeProperties(mk)
                    if mp is not None:
                        ff = AllChem.MMFFGetMoleculeForceField(mk, mp)
                        if ff is not None:
                            for i in range(n_orig):
                                ff.AddFixedPoint(i)
                            ff.Minimize(maxIts=50)
                except Exception:
                    pass
                out_coords[k] = np.asarray(mk.GetConformer().GetPositions(), dtype=np.float64)
            return m_ion, out_coords

        # target_charge < 0: remove acidic H(s) from chosen O/N sites
        rw = Chem.RWMol(base)
        remove_hs: List[int] = []
        for idx in chosen:
            atom = rw.GetAtomWithIdx(int(idx))
            for nb in atom.GetNeighbors():
                if nb.GetAtomicNum() == 1:
                    remove_hs.append(nb.GetIdx())
                    break
            atom.SetFormalCharge(atom.GetFormalCharge() - 1)
        if not remove_hs:
            return None
        keep_idx = [i for i in range(mol.GetNumAtoms()) if i not in set(remove_hs)]
        for h_idx in sorted(set(remove_hs), reverse=True):
            rw.RemoveAtom(h_idx)
        m_ion = rw.GetMol()
        Chem.SanitizeMol(m_ion)
        return m_ion, coords_subset[:, keep_idx, :]
    except Exception:
        return None


def _compute_ionizable_site_esp(
    coords_A: np.ndarray,
    charges_qm: np.ndarray,
    atomic_nums: Sequence[int],
    site_indices: Sequence[int],
) -> Tuple[float, float]:
    """Evaluate local QM-ESP extremum near ionizable atoms and their DFT charge."""
    if not site_indices:
        return 0.0, 0.0
    xyz = np.asarray(coords_A, dtype=np.float64)
    q = np.asarray(charges_qm, dtype=np.float64).reshape(-1)
    z_arr = np.asarray(atomic_nums, dtype=np.int64).reshape(-1)
    r_surf = _SURFACE_SCALE * np.array([BONDI_RADII.get(int(z), 1.70) for z in z_arr])
    unit_pts = _fibonacci_unit_sphere(16)

    site_arr = np.asarray(site_indices, dtype=np.int64)
    site_pts = (xyz[site_arr, None, :] + r_surf[site_arr, None, None] * unit_pts[None, :, :]).reshape(-1, 3)
    diff = site_pts[:, None, :] - xyz[None, :, :]
    dists = np.sqrt(np.sum(diff * diff, axis=-1))
    keep = ~np.any(dists < (0.995 * r_surf[None, :]), axis=1)
    if not np.any(keep):
        keep = np.ones(site_pts.shape[0], dtype=bool)
    d_keep = np.maximum(dists[keep], 0.5)
    v_site = _COULOMB_KCAL_A_E2 * ((1.0 / d_keep) @ q)

    q_site = float(np.mean(q[site_arr]))
    # Return min ESP for basic N (negative lone pair), max ESP for acidic H
    esp_ext = float(np.min(v_site)) if z_arr[site_arr[0]] == 7 else float(np.max(v_site))
    return esp_ext, q_site


def _aggregate_ensemble_esp(
    coords_A: np.ndarray,
    charges_qm: np.ndarray,
    atomic_nums: Sequence[int],
    weights: np.ndarray,
    points_per_atom: int = 16,
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    """Compute Boltzmann-averaged QM-ESP Politzer & sigma-profile across K conformers."""
    per_conf: List[Dict[str, float]] = []
    for k in range(coords_A.shape[0]):
        per_conf.append(
            compute_qm_esp_descriptors(
                coords_A[k],
                charges_qm[k],
                atomic_nums,
                points_per_atom=points_per_atom,
            )
        )
    keys = list(per_conf[0].keys())
    agg: Dict[str, float] = {}
    for key in keys:
        vals = np.array([row[key] for row in per_conf], dtype=np.float64)
        agg[key] = float(np.dot(weights, vals))
    return agg, per_conf


def empty_qm_feature_dict(include_latent_cols: bool = False) -> Dict[str, float]:
    """Return a canonical NaN-safe feature dictionary with all QM-GNN feature keys."""
    esp_keys = [
        "qm_esp_max",
        "qm_esp_min",
        "qm_esp_range",
        "qm_esp_mean",
        "qm_esp_mean_pos",
        "qm_esp_mean_neg",
        "qm_esp_var_pos",
        "qm_esp_var_neg",
        "qm_esp_var_tot",
        "qm_esp_nu",
        "qm_esp_pi",
        "qm_esp_skew",
        "qm_esp_kurt",
        "qm_esp_area_total",
        "qm_esp_pos_frac",
        "qm_esp_neg_frac",
        "qm_esp_hydrophobic_frac",
        "qm_sigma_hb_acc_area",
        "qm_sigma_nonpolar_area",
        "qm_sigma_hb_don_area",
        "qm_dipole_debye",
    ] + [f"qm_sigma_bin{b}_frac" for b in range(7)]

    out: Dict[str, float] = {}
    for suffix in ("water", "membrane"):
        for k in esp_keys:
            out[f"{k}_{suffix}"] = float("nan")
    for k in (
        "qm_esp_max",
        "qm_esp_min",
        "qm_esp_pi",
        "qm_esp_var_tot",
        "qm_esp_nu",
        "qm_esp_hydrophobic_frac",
        "qm_sigma_hb_don_area",
        "qm_sigma_hb_acc_area",
        "qm_dipole_debye",
    ):
        out[f"delta_{k}"] = float("nan")

    for k in (
        "qm_dft_e_reorg",
        "qm_dft_e_min_delta",
        "qm_charge_max_water",
        "qm_charge_min_water",
        "qm_charge_polar_std_water",
        "qm_hbd_h_charge_max_water",
        "qm_hbd_h_charge_mean_water",
        "qm_hbd_h_charge_max_membrane",
        "delta_qm_hbd_h_charge_max",
        "qm_deprot_dE_dft",
        "qm_deprot_dE_rel",
        "qm_esp_ionizable_ext",
        "qm_charge_ionizable",
        "pka_est_most_basic",
        "pka_est_most_acidic",
        "n_ionizable_basic",
        "n_ionizable_acidic",
        "log_f_neutral_ph74",
        "qm_ph74_charge",
        "qm_ok",
        "qm_eval_time_s",
    ):
        out[k] = float("nan")

    for pool in _POOL_NAMES:
        out[f"qm_aim_norm_water_{pool}"] = float("nan")
        out[f"qm_aim_norm_membrane_{pool}"] = float("nan")
        out[f"qm_aim_cos_wm_{pool}"] = float("nan")
        out[f"qm_aim_l2shift_wm_{pool}"] = float("nan")
        if include_latent_cols:
            for d in range(_LATENT_DIM):
                out[f"qm_aim_{pool}_{d:03d}"] = float("nan")

    out["qm_ok"] = 0.0
    out["qm_eval_time_s"] = 0.0
    return out


def extract_qm_gnn_features(
    mol: Chem.Mol,
    coords_water_A: np.ndarray,
    coords_membrane_A: Optional[np.ndarray] = None,
    energies_water: Optional[np.ndarray] = None,
    energies_membrane: Optional[np.ndarray] = None,
    ph74_charge: Optional[int] = None,
    ph74_mol: Optional[Chem.Mol] = None,
    ph74_coords_A: Optional[np.ndarray] = None,
    model_path: Optional[Union[str, Path]] = None,
    temperature_k: float = 300.0,
    points_per_atom: int = 16,
    max_deprot_confs: int = 4,
    include_latent_cols: bool = False,
) -> QMGNNFeatureResult:
    """Compute AIMNet2 QM-GNN embeddings, 3D QM-ESP sigma-profile, and QM deprotonation features."""
    t0 = time.perf_counter()
    c_wat = np.asarray(coords_water_A, dtype=np.float64)
    if c_wat.ndim == 2:
        c_wat = c_wat[None, :, :]
    c_mem = c_wat if coords_membrane_A is None else np.asarray(coords_membrane_A, dtype=np.float64)
    if c_mem.ndim == 2:
        c_mem = c_mem[None, :, :]

    n_atoms = mol.GetNumAtoms()
    atomic_nums = [a.GetAtomicNum() for a in mol.GetAtoms()]
    pka_info = estimate_micro_pka_ph74(mol)
    net_q74 = int(ph74_charge) if ph74_charge is not None else int(
        round(pka_info["n_ionizable_basic"] - pka_info["n_ionizable_acidic"])
    )

    if (
        c_wat.size == 0
        or c_wat.shape[1] != n_atoms
        or not all(z in AIMNET2_SUPPORTED_Z for z in atomic_nums)
    ):
        feats = empty_qm_feature_dict(include_latent_cols=include_latent_cols)
        feats.update(
            {
                "pka_est_most_basic": float(pka_info["pka_est_most_basic"]),
                "pka_est_most_acidic": float(pka_info["pka_est_most_acidic"]),
                "n_ionizable_basic": float(pka_info["n_ionizable_basic"]),
                "n_ionizable_acidic": float(pka_info["n_ionizable_acidic"]),
                "log_f_neutral_ph74": float(pka_info["log_f_neutral_ph74"]),
                "qm_ph74_charge": float(net_q74),
                "qm_eval_time_s": float(time.perf_counter() - t0),
            }
        )
        return QMGNNFeatureResult(
            features=feats,
            charges_water=np.empty((0, n_atoms), dtype=np.float64),
            charges_membrane=np.empty((0, n_atoms), dtype=np.float64),
            energies_dft_water=np.empty(0, dtype=np.float64),
            energies_dft_membrane=np.empty(0, dtype=np.float64),
            eval_time_s=float(time.perf_counter() - t0),
            qm_ok=False,
        )

    wrapper = AIMNet2TorchWrapper(model_path=model_path, device="cpu", auto_download=True)

    # Concatenate water & membrane coordinates into one batched AIMNet2 pass when same atom count
    k_w = c_wat.shape[0]
    k_m = c_mem.shape[0]
    mol_formal_q = float(Chem.GetFormalCharge(mol))

    if coords_membrane_A is None:
        e_dft_w, q_w, aim_w = wrapper.evaluate_batch(c_wat, atomic_nums, charges=mol_formal_q)
        e_dft_m, q_m, aim_m = e_dft_w, q_w, aim_w
    else:
        c_both = np.concatenate([c_wat, c_mem], axis=0)
        e_both, q_both, aim_both = wrapper.evaluate_batch(c_both, atomic_nums, charges=mol_formal_q)
        e_dft_w, e_dft_m = e_both[:k_w], e_both[k_w:]
        q_w, q_m = q_both[:k_w], q_both[k_w:]
        aim_w, aim_m = aim_both[:k_w], aim_both[k_w:]

    # Boltzmann weights (prefer solvent-aware external energies when provided, else AIMNet2 DFT)
    w_wat = _boltzmann_weights(
        e_dft_w if energies_water is None else np.asarray(energies_water, dtype=np.float64),
        temperature_k=temperature_k,
    )
    w_mem = _boltzmann_weights(
        e_dft_m if energies_membrane is None else np.asarray(energies_membrane, dtype=np.float64),
        temperature_k=temperature_k,
    )

    # Step B: 3D QM-ESP Politzer GIPF + 7-bin COSMO-RS sigma-profile
    esp_wat, _ = _aggregate_ensemble_esp(
        c_wat, q_w, atomic_nums, w_wat, points_per_atom=points_per_atom
    )
    if coords_membrane_A is None and np.allclose(w_wat, w_mem):
        esp_mem = dict(esp_wat)
    else:
        esp_mem, _ = _aggregate_ensemble_esp(
            c_mem, q_m, atomic_nums, w_mem, points_per_atom=points_per_atom
        )

    feats: Dict[str, float] = {}
    for k, v in esp_wat.items():
        feats[f"{k}_water"] = float(v)
    for k, v in esp_mem.items():
        feats[f"{k}_membrane"] = float(v)
    for k in (
        "qm_esp_max",
        "qm_esp_min",
        "qm_esp_pi",
        "qm_esp_var_tot",
        "qm_esp_nu",
        "qm_esp_hydrophobic_frac",
        "qm_sigma_hb_don_area",
        "qm_sigma_hb_acc_area",
        "qm_dipole_debye",
    ):
        feats[f"delta_{k}"] = float(esp_wat[k] - esp_mem[k])

    # DFT internal reorganization energy & atomic charge statistics
    feats["qm_dft_e_reorg"] = float(np.dot(w_mem, e_dft_m) - np.dot(w_wat, e_dft_w))
    feats["qm_dft_e_min_delta"] = float(np.min(e_dft_m) - np.min(e_dft_w))

    pools = _classify_atom_pools(mol)
    q_w_boltz = np.tensordot(w_wat, q_w, axes=(0, 0))
    q_m_boltz = np.tensordot(w_mem, q_m, axes=(0, 0))
    feats["qm_charge_max_water"] = float(np.max(q_w_boltz))
    feats["qm_charge_min_water"] = float(np.min(q_w_boltz))
    feats["qm_charge_polar_std_water"] = (
        float(np.std(q_w_boltz[pools["polar_no"]])) if np.any(pools["polar_no"]) else 0.0
    )
    if np.any(pools["hbd_h"]):
        hbd_q_w = float(np.max(q_w_boltz[pools["hbd_h"]]))
        hbd_q_w_mean = float(np.mean(q_w_boltz[pools["hbd_h"]]))
        hbd_q_m = float(np.max(q_m_boltz[pools["hbd_h"]]))
    else:
        hbd_q_w = 0.0
        hbd_q_w_mean = 0.0
        hbd_q_m = 0.0
    feats["qm_hbd_h_charge_max_water"] = hbd_q_w
    feats["qm_hbd_h_charge_mean_water"] = hbd_q_w_mean
    feats["qm_hbd_h_charge_max_membrane"] = hbd_q_m
    feats["delta_qm_hbd_h_charge_max"] = float(hbd_q_w - hbd_q_m)

    # Step A: Pooled internal QM-GNN atomic latent embeddings (256-d x 4 pools)
    lat_wat = _pool_aim_vectors(aim_w, w_wat, pools)
    lat_mem = _pool_aim_vectors(aim_m, w_mem, pools)
    for pool in _POOL_NAMES:
        vw = lat_wat[pool]
        vm = lat_mem[pool]
        feats[f"qm_aim_norm_water_{pool}"] = float(np.linalg.norm(vw))
        feats[f"qm_aim_norm_membrane_{pool}"] = float(np.linalg.norm(vm))
        feats[f"qm_aim_cos_wm_{pool}"] = _cosine_sim(vw, vm)
        feats[f"qm_aim_l2shift_wm_{pool}"] = float(np.linalg.norm(vw - vm))
        if include_latent_cols:
            v_mean = 0.5 * (vw + vm)
            for d in range(_LATENT_DIM):
                feats[f"qm_aim_{pool}_{d:03d}"] = float(v_mean[d])

    # Step C: First-principles QM deprotonation / micro-pKa thermodynamics
    feats["pka_est_most_basic"] = float(pka_info["pka_est_most_basic"])
    feats["pka_est_most_acidic"] = float(pka_info["pka_est_most_acidic"])
    feats["n_ionizable_basic"] = float(pka_info["n_ionizable_basic"])
    feats["n_ionizable_acidic"] = float(pka_info["n_ionizable_acidic"])
    feats["log_f_neutral_ph74"] = float(pka_info["log_f_neutral_ph74"])
    feats["qm_ph74_charge"] = float(net_q74)

    ion_sites = pka_info["basic_indices"] if net_q74 >= 0 else pka_info["acid_indices"]
    if ion_sites:
        best_idx = int(np.argmax(w_wat))
        esp_ion, q_ion = _compute_ionizable_site_esp(
            c_wat[best_idx], q_w[best_idx], atomic_nums, ion_sites
        )
    else:
        esp_ion, q_ion = 0.0, 0.0
    feats["qm_esp_ionizable_ext"] = float(esp_ion)
    feats["qm_charge_ionizable"] = float(q_ion)

    deprot_de = 0.0
    deprot_rel = 0.0
    if net_q74 != 0:
        # Select top lowest-energy water conformers for exact 3D protonation/deprotonation delta
        top_idx = np.argsort(w_wat)[::-1][: max(1, min(int(max_deprot_confs), k_w))]
        e_neut_sub = e_dft_w[top_idx]
        w_sub = w_wat[top_idx] / max(float(np.sum(w_wat[top_idx])), 1e-12)

        if ph74_mol is not None and ph74_coords_A is not None:
            c_ion = np.asarray(ph74_coords_A, dtype=np.float64)
            if c_ion.ndim == 2:
                c_ion = c_ion[None, :, :]
            ion_nums = [a.GetAtomicNum() for a in ph74_mol.GetAtoms()]
            if c_ion.shape[0] > 0 and all(z in AIMNET2_SUPPORTED_Z for z in ion_nums):
                c_ion_sub = c_ion[top_idx] if c_ion.shape[0] == k_w else c_ion[: len(top_idx)]
                e_ion_sub, _, _ = wrapper.evaluate_batch(
                    c_ion_sub, ion_nums, charges=float(net_q74)
                )
                w_ion_sub = _boltzmann_weights(e_ion_sub, temperature_k=temperature_k)
                e_ion_avg = float(np.dot(w_ion_sub, e_ion_sub))
                e_neut_avg = float(np.dot(w_sub, e_neut_sub))
                deprot_de = (
                    (e_neut_avg - e_ion_avg) if net_q74 > 0 else (e_ion_avg - e_neut_avg)
                )
        else:
            local_res = _local_ionizable_protonate_3d(
                mol,
                c_wat[top_idx],
                ion_sites,
                target_charge=net_q74,
            )
            if local_res is not None:
                m_ion, c_ion_sub = local_res
                ion_nums = [a.GetAtomicNum() for a in m_ion.GetAtoms()]
                if all(z in AIMNET2_SUPPORTED_Z for z in ion_nums):
                    e_ion_sub, _, _ = wrapper.evaluate_batch(
                        c_ion_sub, ion_nums, charges=float(Chem.GetFormalCharge(m_ion))
                    )
                    # Same conformer indices correspond 1-to-1 -> Boltzmann weight by neutral state
                    e_neut_avg = float(np.dot(w_sub, e_neut_sub))
                    e_ion_avg = float(np.dot(w_sub, e_ion_sub))
                    q_actual = abs(int(Chem.GetFormalCharge(m_ion)))
                    if q_actual > 0:
                        raw_de = (
                            (e_neut_avg - e_ion_avg)
                            if Chem.GetFormalCharge(m_ion) > 0
                            else (e_ion_avg - e_neut_avg)
                        )
                        deprot_de = raw_de / float(q_actual)

        if deprot_de != 0.0:
            ref = _REF_AMINE_PA_KCAL if net_q74 > 0 else _REF_ACID_PA_KCAL
            deprot_rel = float(deprot_de - ref)

    feats["qm_deprot_dE_dft"] = float(deprot_de)
    feats["qm_deprot_dE_rel"] = float(deprot_rel)

    eval_time = float(time.perf_counter() - t0)
    feats["qm_ok"] = 1.0
    feats["qm_eval_time_s"] = eval_time

    return QMGNNFeatureResult(
        features=feats,
        charges_water=q_w,
        charges_membrane=q_m,
        energies_dft_water=e_dft_w,
        energies_dft_membrane=e_dft_m,
        latent_water=lat_wat,
        latent_membrane=lat_mem,
        eval_time_s=eval_time,
        qm_ok=True,
    )


def extract_qm_gnn_feature_dict(
    mol: Chem.Mol,
    coords_water_A: np.ndarray,
    coords_membrane_A: Optional[np.ndarray] = None,
    energies_water: Optional[np.ndarray] = None,
    energies_membrane: Optional[np.ndarray] = None,
    ph74_charge: Optional[int] = None,
    ph74_mol: Optional[Chem.Mol] = None,
    ph74_coords_A: Optional[np.ndarray] = None,
    model_path: Optional[Union[str, Path]] = None,
    temperature_k: float = 300.0,
    points_per_atom: int = 16,
    max_deprot_confs: int = 4,
    include_latent_cols: bool = False,
) -> Dict[str, float]:
    """Convenience wrapper returning the flat QM-GNN scalar feature dictionary."""
    return extract_qm_gnn_features(
        mol=mol,
        coords_water_A=coords_water_A,
        coords_membrane_A=coords_membrane_A,
        energies_water=energies_water,
        energies_membrane=energies_membrane,
        ph74_charge=ph74_charge,
        ph74_mol=ph74_mol,
        ph74_coords_A=ph74_coords_A,
        model_path=model_path,
        temperature_k=temperature_k,
        points_per_atom=points_per_atom,
        max_deprot_confs=max_deprot_confs,
        include_latent_cols=include_latent_cols,
    ).features
