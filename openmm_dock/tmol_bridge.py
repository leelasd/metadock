"""
Bridge between ``openmm_dock`` structures/coordinates and ``tmol`` (RosettaCommons'
GPU-accelerated PyTorch implementation of Rosetta's ``beta2016`` / ``RosettaGenFF``
energy function).

All ``tmol``, ``torch``, and ``biotite`` imports are strictly lazy so the core
``openmm_dock`` package remains lightweight and importable without optional
dependencies (matching ``lightdock_dfire_scoring.py`` and ``protonation.py``).

Pure chemistry normalization helpers (:func:`normalize_residue_name`,
:func:`infer_element_from_sybyl`) have zero optional dependencies and can be
imported and tested in any environment.
"""
from __future__ import annotations

import importlib.util
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from rdkit import Chem

from .core import Mol2Parser, MolecularSystem, PDBParser

if TYPE_CHECKING:
    import torch

# Standard Amber / CHARMM protonation-state residue names -> canonical Rosetta/PDB 3-letter names.
_RESNAME_NORMALIZATION: Dict[str, str] = {
    "HID": "HIS",
    "HIE": "HIS",
    "HIP": "HIS",
    "HSD": "HIS",
    "HSE": "HIS",
    "HSP": "HIS",
    "CYX": "CYS",
    "CYM": "CYS",
    "ASH": "ASP",
    "GLH": "GLU",
    "LYN": "LYS",
    "ARN": "ARG",
}

_WATER_RESNAMES = frozenset({"HOH", "WAT", "TIP", "TIP3", "SOL", "DOD", "H2O"})

_BACKBONE_ATOM_NAMES = frozenset(
    {"N", "CA", "C", "O", "OXT", "H", "H1", "H2", "H3", "HA", "HA2", "HA3"}
)

# Common 2-letter chemical elements encountered in biomolecular/ligand structures.
_TWO_LETTER_ELEMENTS = frozenset(
    {
        "CL", "BR", "NA", "MG", "CA", "ZN", "FE", "MN", "CU", "CO", "NI",
        "SE", "SI", "AL", "LI", "BE", "NE", "AR", "KR", "XE", "AG", "AU",
        "HG", "PT", "PD", "CD", "SN", "SB", "TE", "BA", "SR", "CS", "RB",
        "MO", "RU", "RH", "IR", "OS", "PB", "BI", "AS", "GA", "GE", "TI",
        "CR", "ZR",
    }
)

_INSTALL_HINT = (
    "tmol integration requires Python >= 3.12, PyTorch >= 2.11, and tmol >= 1.0.0. "
    'Install with: pip install "openmm-dock[tmol]" '
    '(or pip install "tmol[ligand]" / "tmol[cu12,ligand]" on Linux CUDA).'
)


# ---------------------------------------------------------------------------
# Lazy import & device helpers
# ---------------------------------------------------------------------------

def is_tmol_available() -> bool:
    """Return ``True`` if both ``tmol`` and ``torch`` are importable."""
    return (
        importlib.util.find_spec("tmol") is not None
        and importlib.util.find_spec("torch") is not None
    )


def require_tmol() -> Tuple[Any, Any]:
    """Lazily import and return ``(tmol, torch)`` or raise an actionable ``ImportError``."""
    try:
        import torch  # type: ignore[import-not-found]
        import tmol  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            f"Optional dependency missing for tmol integration ({exc}). {_INSTALL_HINT}"
        ) from exc
    return tmol, torch


def resolve_tmol_device(device: Optional[str] = None) -> "torch.device":
    """Resolve a PyTorch device for ``tmol`` execution.

    - If ``device`` is ``None``: selects ``cuda`` when both ``tmol.has_cuda()``
      and ``torch.cuda.is_available()`` are true; otherwise ``cpu``.
    - On macOS Apple Silicon, ``torch.device("cpu")`` is the intended device:
      ``tmol`` automatically offloads heavy scoring and annealing kernels onto
      Metal unless ``TMOL_MPS_OFFLOAD=0`` is set.
    """
    tmol, torch = require_tmol()
    if device is None:
        if tmol.has_cuda() and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    dev_str = str(device).strip().lower()
    if dev_str == "auto":
        return resolve_tmol_device(None)
    if dev_str == "mps":
        # tmol manages Apple Silicon GPU offloading internally from CPU poses.
        return torch.device("cpu")
    dev = torch.device(dev_str)
    if dev.type == "cuda" and not (tmol.has_cuda() and torch.cuda.is_available()):
        raise RuntimeError(
            "CUDA device requested for tmol, but CUDA is unavailable "
            f"(tmol.has_cuda()={tmol.has_cuda()}, torch.cuda.is_available()={torch.cuda.is_available()})."
        )
    return dev


# ---------------------------------------------------------------------------
# Pure chemistry normalization helpers (no optional deps required)
# ---------------------------------------------------------------------------

_RNA_RESNAME_RE = re.compile(r"^R?([ACGU])(?:[35]_?)?\d*$")
_DNA_RESNAME_RE = re.compile(r"^D([ACGT])(?:[35]_?)?\d*$")
_AA_NUMBERED_RE = re.compile(r"^([A-Z]{3})\d+$")


def normalize_residue_name(res_name: str) -> str:
    """Normalize Amber/CHARMM/rDock polymer residue names to canonical PDB/Rosetta codes.

    Handles:
    - Amber/CHARMM protein protonation variants: ``HID``/``HIE``/``HIP``/``HSD`` -> ``HIS``,
      ``CYX``/``CYM`` -> ``CYS``, ``ASH`` -> ``ASP``, ``GLH`` -> ``GLU``, ``LYN`` -> ``LYS``.
    - Numbered Mol2 amino-acid labels: ``ARG123`` -> ``ARG``, ``HID42`` -> ``HIS``.
    - rDock/Amber RNA nucleotide labels: ``G5_4``, ``G5_``, ``G10``, ``C3_26``, ``A6``,
      ``U8``, ``RG5`` -> ``G``/``C``/``A``/``U``.
    - Amber/rDock DNA nucleotide labels: ``DA5``, ``DG3``, ``DT10`` -> ``DA``/``DG``/``DT``.
    """
    cleaned = res_name.strip().upper()
    if not cleaned:
        return "UNK"
    if cleaned in _RESNAME_NORMALIZATION:
        return _RESNAME_NORMALIZATION[cleaned]

    m_aa = _AA_NUMBERED_RE.match(cleaned)
    if m_aa:
        base = m_aa.group(1)
        return _RESNAME_NORMALIZATION.get(base, base)

    m_rna = _RNA_RESNAME_RE.match(cleaned)
    if m_rna:
        return m_rna.group(1)

    m_dna = _DNA_RESNAME_RE.match(cleaned)
    if m_dna:
        return f"D{m_dna.group(1)}"

    return cleaned


def infer_element_from_sybyl(sybyl_type: str, fallback_name: str = "") -> str:
    """Infer an uppercase chemical element symbol from a Tripos SYBYL atom type.

    Handles standard SYBYL types (``C.3``, ``N.am``, ``Cl``, ``Br``) as well as
    non-standard rDock/Mol2 numbered types (``C1``, ``H3``, ``O2``, ``N1``) and
    falls back to ``fallback_name`` (stripping leading digits like ``1HB`` -> ``H``)
    when ``sybyl_type`` is empty or unrecognizable.
    """
    raw = (sybyl_type or "").strip()
    if raw:
        head = raw.split(".", 1)[0].strip()
        # Strip trailing digits (e.g. "C1" -> "C", "H4" -> "H", "CL1" -> "CL")
        m = re.match(r"^([A-Za-z]+)", head)
        if m:
            letters = m.group(1)
            upper = letters.upper()
            if len(upper) >= 2 and upper[:2] in _TWO_LETTER_ELEMENTS:
                # Preserve exact 2-letter element when mixed case (e.g. "Cl", "Br", "Zn")
                # or all-caps 2-letter (e.g. "CL", "BR") rather than PDB-style "CA" (alpha-carbon).
                if len(letters) == 2 and (letters[1].islower() or upper in {"CL", "BR", "ZN", "MG", "FE", "MN", "CU", "NA", "SE"}):
                    return upper
            return upper[0]

    fb = (fallback_name or "").strip()
    if fb:
        fb_nodigit = fb.lstrip("0123456789")
        m = re.match(r"^([A-Za-z]+)", fb_nodigit)
        if m:
            letters = m.group(1)
            upper = letters.upper()
            if len(letters) == 2 and letters[1].islower() and upper in _TWO_LETTER_ELEMENTS:
                return upper
            return upper[0]
    return "C"


def _is_tmol_hydrogen(atom: Any) -> bool:
    """Return True if a ``tmol`` block-type ``Atom`` is a hydrogen."""
    atom_type = getattr(atom, "atom_type", "") or ""
    if atom_type.startswith("H"):
        return True
    name = (getattr(atom, "name", "") or "").strip().lstrip("0123456789")
    return name.startswith("H")


def _prune_long_inter_residue_bonds(atom_array: Any, max_inter_res_dist_A: float = 2.0) -> Any:
    """Remove inter-residue covalent bonds longer than ``max_inter_res_dist_A``.

    Cutout binding-site receptors (such as rDock ``.mol2`` files) contain missing
    loop gaps between consecutively numbered residues; pruning bonds > 2.0 Å lets
    ``tmol`` treat those gaps as clean chain breaks instead of raising a geometry
    gap error.
    """
    import biotite.structure as struc  # type: ignore[import-not-found]

    if atom_array.bonds is None:
        return atom_array
    bond_arr = atom_array.bonds.as_array()
    if len(bond_arr) == 0:
        return atom_array

    coords = np.asarray(atom_array.coord, dtype=np.float64)
    res_ids = atom_array.res_id
    chain_ids = atom_array.chain_id

    i_idx = bond_arr[:, 0]
    j_idx = bond_arr[:, 1]
    same_res = (res_ids[i_idx] == res_ids[j_idx]) & (chain_ids[i_idx] == chain_ids[j_idx])
    dists = np.linalg.norm(coords[i_idx] - coords[j_idx], axis=1)
    keep = same_res | (dists <= max_inter_res_dist_A)

    if not np.all(keep):
        atom_array.bonds = struc.BondList(len(atom_array), bond_arr[keep])
    return atom_array


def _normalize_atom_array_residues(atom_array: Any, strip_waters: bool = True) -> Any:
    """Normalize Amber/CHARMM residue names and optionally strip solvent waters."""
    norm_res = np.array([normalize_residue_name(str(r)) for r in atom_array.res_name])
    atom_array.res_name = norm_res
    if strip_waters:
        keep_mask = np.array([str(r) not in _WATER_RESNAMES for r in atom_array.res_name], dtype=bool)
        if not np.all(keep_mask):
            atom_array = atom_array[keep_mask]
    return atom_array


def _molecular_system_to_atom_array(
    mol_sys: MolecularSystem,
    strip_waters: bool = True,
    heavy_only: bool = True,
) -> Tuple[Any, List[Tuple[int, str, int, str]]]:
    """Convert an ``openmm_dock.MolecularSystem`` into a Biotite ``AtomArray``.

    Returns ``(atom_array, source_keys)`` where ``source_keys`` holds
    ``(orig_atom_idx, chain_id, res_id, atom_name)`` for every atom in
    ``mol_sys`` (so caller can build ``rec_atom_map`` back to original indices).
    """
    import biotite.structure as struc  # type: ignore[import-not-found]

    n = len(mol_sys.atoms)
    aa = struc.AtomArray(n)
    aa.coord = mol_sys.coordinates.astype(np.float32)

    chains: List[str] = []
    res_ids: List[int] = []
    res_names: List[str] = []
    atom_names: List[str] = []
    elements: List[str] = []
    source_keys: List[Tuple[int, str, int, str]] = []

    for idx, a in enumerate(mol_sys.atoms):
        ch = (a.chain or "A").strip() or "A"
        rname = normalize_residue_name(a.residue_name if a.residue_name else "UNK")
        aname = a.name.strip()
        el = infer_element_from_sybyl(a.sybyl_type, aname)
        chains.append(ch)
        res_ids.append(int(a.residue_idx))
        res_names.append(rname)
        atom_names.append(aname)
        elements.append(el)
        source_keys.append((idx, ch, int(a.residue_idx), aname))

    aa.chain_id = np.array(chains)
    aa.res_id = np.array(res_ids, dtype=int)
    aa.res_name = np.array(res_names)
    aa.atom_name = np.array(atom_names)
    aa.element = np.array(elements)
    aa.hetero = np.zeros(n, dtype=bool)

    keep = np.ones(n, dtype=bool)
    if strip_waters:
        keep &= np.array([r not in _WATER_RESNAMES for r in res_names], dtype=bool)
    if heavy_only:
        keep &= (aa.element != "H")
    aa = aa[keep]

    aa.bonds = struc.connect_via_residue_names(aa)
    aa = _prune_long_inter_residue_bonds(aa, max_inter_res_dist_A=2.0)
    return aa, source_keys


def receptor_to_atom_array(
    receptor: Union[str, Path, MolecularSystem],
    strip_waters: bool = True,
) -> Any:
    """Convert a receptor file (``.pdb``, ``.cif``, ``.mol2``) or ``MolecularSystem``
    into a clean Biotite ``AtomArray`` ready for ``tmol``.

    - For ``.mol2`` and ``MolecularSystem`` inputs, parses via :class:`Mol2Parser`
      (if a path), infers clean element symbols from SYBYL types, keeps protein
      heavy atoms so ``tmol`` places Rosetta-consistent hydrogens, builds standard
      residue bonds via ``connect_via_residue_names``, and prunes inter-residue
      bonds longer than 2.0 Å to handle cutout binding-site gaps cleanly.
    - For ``.pdb`` and ``.cif`` inputs, loads via ``tmol.atom_array_from_file``,
      normalizes Amber/CHARMM residue names, strips waters if requested, and
      prunes any long gap bonds.
    """
    tmol, _ = require_tmol()
    import biotite.structure as struc  # type: ignore[import-not-found]

    if isinstance(receptor, MolecularSystem):
        aa, _ = _molecular_system_to_atom_array(receptor, strip_waters=strip_waters, heavy_only=True)
        return aa

    path = Path(receptor)
    suffix = path.suffix.lower()
    if suffix == ".mol2":
        mol_sys = Mol2Parser.parse(path)
        aa, _ = _molecular_system_to_atom_array(mol_sys, strip_waters=strip_waters, heavy_only=True)
        return aa

    fmt = "cif" if suffix in (".cif", ".mmcif") else "pdb"
    aa = tmol.atom_array_from_file(path, format=fmt)
    aa = _normalize_atom_array_residues(aa, strip_waters=strip_waters)
    if aa.bonds is None:
        aa.bonds = struc.connect_via_residue_names(aa)
    aa = _prune_long_inter_residue_bonds(aa, max_inter_res_dist_A=2.0)
    return aa


def ligand_to_atom_array(
    ligand: Union[Chem.Mol, str, Path],
    res_name: str = "LIG",
    chain_id: str = "L",
) -> Any:
    """Convert an RDKit ``Chem.Mol`` or ligand file (``.sdf``/``.sd``/``.mol2``/``.pdb``/``.cif``)
    into a Biotite ``AtomArray`` with explicit bond orders preserved.

    For an RDKit ``Chem.Mol``, serializes in-memory via ``Chem.SDWriter`` into
    ``io.StringIO`` so explicit bond orders, formal charges, and hydrogens pass
    cleanly to ``tmol`` without touching disk.
    """
    tmol, _ = require_tmol()

    if isinstance(ligand, Chem.Mol):
        if ligand.GetNumConformers() == 0:
            raise ValueError("RDKit ligand molecule must have at least one 3D conformer.")
        buf = io.StringIO()
        writer = Chem.SDWriter(buf)
        writer.write(ligand)
        writer.close()
        buf.seek(0)
        aa = tmol.atom_array_from_file(buf, format="sdf", res_name=res_name)
    else:
        path = Path(ligand)
        suffix = path.suffix.lower()
        fmt_map = {".sdf": "sdf", ".sd": "sdf", ".mol2": "mol2", ".pdb": "pdb", ".cif": "cif", ".mmcif": "cif"}
        fmt = fmt_map.get(suffix, "sdf")
        aa = tmol.atom_array_from_file(path, format=fmt, res_name=res_name)

    aa.chain_id[:] = chain_id
    aa.res_id[:] = 1
    aa.res_name[:] = res_name
    aa.hetero[:] = True
    return aa


def _choose_free_chain_id(used_chains: Sequence[str], preferred: str = "L") -> str:
    """Choose a single-character chain ID not already present in ``used_chains``."""
    used = {str(c).strip() for c in used_chains}
    if preferred not in used:
        return preferred
    for candidate in "LXYZBDEFGHIJKMNOPQRSTUVWAC0123456789":
        if candidate not in used:
            return candidate
    raise ValueError(f"Unable to allocate a free chain ID (used={sorted(used)}).")


# ---------------------------------------------------------------------------
# TmolPoseBridge
# ---------------------------------------------------------------------------

@dataclass
class TmolPoseBridge:
    """Cached topology & coordinate-mapping bridge between ``openmm_dock`` and ``tmol``.

    Construct once per ``(receptor, ligand)`` system via :func:`build_complex_bridge`
    or :func:`build_protein_protein_bridge`, then reuse for fast single-pose or
    batched coordinate scoring, gradient evaluation, and sidechain repacking.
    """

    pose_stack: Any
    context: Any
    param_db: Any
    score_function: Any
    device: Any
    rec_atom_map: Dict[int, int]
    lig_atom_map: Dict[int, int]
    receptor_block_mask: Any
    ligand_block_mask: Any
    n_receptor_atoms: int = 0
    n_ligand_atoms: int = 0

    _rec_src_idx: Any = field(default=None, init=False, repr=False)
    _rec_dst_idx: Any = field(default=None, init=False, repr=False)
    _lig_src_idx: Any = field(default=None, init=False, repr=False)
    _lig_dst_idx: Any = field(default=None, init=False, repr=False)
    _rec_src_np: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64), init=False, repr=False)
    _rec_dst_np: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64), init=False, repr=False)
    _lig_src_np: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64), init=False, repr=False)
    _lig_dst_np: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64), init=False, repr=False)
    _res_to_block: Dict[Tuple[str, int], int] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        _, torch = require_tmol()

        if self.rec_atom_map:
            items = sorted(self.rec_atom_map.items())
            self._rec_src_np = np.array([k for k, _ in items], dtype=np.int64)
            self._rec_dst_np = np.array([v for _, v in items], dtype=np.int64)
            self._rec_src_idx = torch.as_tensor(self._rec_src_np, dtype=torch.long, device=self.device)
            self._rec_dst_idx = torch.as_tensor(self._rec_dst_np, dtype=torch.long, device=self.device)

        if self.lig_atom_map:
            items = sorted(self.lig_atom_map.items())
            self._lig_src_np = np.array([k for k, _ in items], dtype=np.int64)
            self._lig_dst_np = np.array([v for _, v in items], dtype=np.int64)
            self._lig_src_idx = torch.as_tensor(self._lig_src_np, dtype=torch.long, device=self.device)
            self._lig_dst_idx = torch.as_tensor(self._lig_dst_np, dtype=torch.long, device=self.device)

        ps = self.pose_stack
        if ps is not None:
            for b in range(ps.max_n_blocks):
                if not bool(ps.is_real_block(0, b)):
                    continue
                ch = str(ps.pdb_info.chain_labels[0, b]).strip()
                res_id = int(ps.pdb_info.residue_labels[0, b])
                self._res_to_block[(ch, res_id)] = b

    @property
    def max_n_pose_atoms(self) -> int:
        """Total atom coordinate slots per pose (``pose_stack.coords.shape[1]``)."""
        return int(self.pose_stack.max_n_pose_atoms)

    @property
    def has_ligand(self) -> bool:
        """Return ``True`` if this bridge includes at least one ligand block."""
        return bool(self.ligand_block_mask.any().item())

    def block_index_for_residue(self, chain: str, res_id: Union[int, str]) -> Optional[int]:
        """Look up the ``tmol`` block index for ``(chain, res_id)`` (or ``None`` if absent)."""
        key = (str(chain).strip(), int(res_id))
        if key in self._res_to_block:
            return self._res_to_block[key]
        # Fallback if chain was blank in source PDB and assigned 'A'
        if not key[0]:
            return self._res_to_block.get(("A", key[1]))
        return None

    def block_coord_indices(
        self,
        block_indices: Sequence[int],
        heavy_only: bool = False,
        sidechain_only: bool = False,
    ) -> List[int]:
        """Return sorted ``tmol`` coordinate indices (in ``0..max_n_pose_atoms-1``) for ``block_indices``."""
        ps = self.pose_stack
        indices: List[int] = []
        for b in block_indices:
            b_int = int(b)
            if b_int < 0 or b_int >= ps.max_n_blocks or not bool(ps.is_real_block(0, b_int)):
                continue
            off = int(ps.block_coord_offset[0, b_int].item())
            bt = ps.block_type(0, b_int)
            for a_i, atom in enumerate(bt.atoms):
                if heavy_only and _is_tmol_hydrogen(atom):
                    continue
                if sidechain_only and atom.name.strip() in _BACKBONE_ATOM_NAMES:
                    continue
                indices.append(off + a_i)
        return sorted(indices)

    def pocket_block_indices(
        self,
        lig_coords: Optional[np.ndarray] = None,
        radius_A: float = 5.0,
        residue_keys: Optional[Sequence[Tuple[str, int]]] = None,
    ) -> List[int]:
        """Return sorted receptor block indices defining the binding pocket.

        - If ``residue_keys`` (iterable of ``(chain, res_id)`` pairs) is provided,
          resolves those explicit receptor blocks.
        - Otherwise selects all receptor blocks with any atom within ``radius_A`` Å
          of the ligand atoms (using ``lig_coords`` if supplied, else the bridge's
          reference ligand coordinates).
        """
        _, torch = require_tmol()
        ps = self.pose_stack
        rec_mask = self.receptor_block_mask

        if residue_keys is not None:
            resolved: List[int] = []
            for ch, rid in residue_keys:
                b = self.block_index_for_residue(ch, rid)
                if b is not None and bool(rec_mask[b].item()):
                    resolved.append(b)
            return sorted(set(resolved))

        if lig_coords is not None:
            lig_xyz = torch.as_tensor(np.asarray(lig_coords, dtype=np.float32), device=self.device)
        elif self.has_ligand:
            lig_blocks = torch.nonzero(self.ligand_block_mask, as_tuple=True)[0].tolist()
            lig_coord_ids = self.block_coord_indices(lig_blocks)
            lig_xyz = ps.coords[0, lig_coord_ids]
        else:
            raise ValueError(
                "pocket_block_indices requires either residue_keys, lig_coords, "
                "or a bridge with ligand blocks."
            )

        if lig_xyz.numel() == 0:
            return []

        pocket: List[int] = []
        rec_blocks = torch.nonzero(rec_mask, as_tuple=True)[0].tolist()
        for b in rec_blocks:
            if not bool(ps.is_real_block(0, b)):
                continue
            off = int(ps.block_coord_offset[0, b].item())
            n_at = len(ps.block_type(0, b).atoms)
            res_xyz = ps.coords[0, off : off + n_at]
            if float(torch.cdist(res_xyz, lig_xyz).min().item()) <= radius_A:
                pocket.append(int(b))
        return sorted(pocket)

    def make_coords_tensor(
        self,
        lig_coords: Optional[np.ndarray] = None,
        rec_coords: Optional[np.ndarray] = None,
        requires_grad: bool = False,
    ) -> "torch.Tensor":
        """Build a ``[1, max_n_pose_atoms, 3]`` ``float32`` coordinate tensor in Å.

        Unmapped atoms (e.g., Rosetta-added receptor hydrogens when passing
        heavy-atom-only coordinates) retain their reference coordinates from
        ``self.pose_stack.coords``. When ``requires_grad=True``, returns a leaf
        tensor so ``.grad`` is populated after ``.backward()``.
        """
        _, torch = require_tmol()
        coords = self.pose_stack.coords.detach().clone()

        if rec_coords is not None and self._rec_dst_idx is not None:
            rec_arr = np.asarray(rec_coords, dtype=np.float32)
            if rec_arr.ndim != 2 or rec_arr.shape[1] != 3:
                raise ValueError(f"Expected rec_coords shape (N, 3), got {rec_arr.shape}.")
            valid = self._rec_src_np < len(rec_arr)
            if np.all(valid):
                rec_t = torch.as_tensor(rec_arr[self._rec_src_np], dtype=torch.float32, device=self.device)
                coords[0, self._rec_dst_idx] = rec_t
            else:
                src_sub = self._rec_src_np[valid]
                dst_sub = torch.as_tensor(self._rec_dst_np[valid], dtype=torch.long, device=self.device)
                coords[0, dst_sub] = torch.as_tensor(rec_arr[src_sub], dtype=torch.float32, device=self.device)

        if lig_coords is not None and self._lig_dst_idx is not None:
            lig_arr = np.asarray(lig_coords, dtype=np.float32)
            if lig_arr.ndim != 2 or lig_arr.shape[1] != 3:
                raise ValueError(f"Expected lig_coords shape (N, 3), got {lig_arr.shape}.")
            valid = self._lig_src_np < len(lig_arr)
            if np.all(valid):
                lig_t = torch.as_tensor(lig_arr[self._lig_src_np], dtype=torch.float32, device=self.device)
                coords[0, self._lig_dst_idx] = lig_t
            else:
                src_sub = self._lig_src_np[valid]
                dst_sub = torch.as_tensor(self._lig_dst_np[valid], dtype=torch.long, device=self.device)
                coords[0, dst_sub] = torch.as_tensor(lig_arr[src_sub], dtype=torch.float32, device=self.device)

        if requires_grad:
            coords = coords.detach().requires_grad_(True)
        return coords

    def make_batch_coords_tensor(
        self,
        lig_coords_batch: Optional[np.ndarray] = None,
        rec_coords_batch: Optional[np.ndarray] = None,
    ) -> "torch.Tensor":
        """Build a ``[B, max_n_pose_atoms, 3]`` ``float32`` coordinate tensor in Å.

        - ``lig_coords_batch``: shape ``(B, N_lig, 3)`` or ``(N_lig, 3)`` (broadcast).
        - ``rec_coords_batch``: shape ``(B, N_rec, 3)`` or ``(N_rec, 3)`` (broadcast).
        """
        _, torch = require_tmol()

        batch_size: Optional[int] = None
        lig_arr = None if lig_coords_batch is None else np.asarray(lig_coords_batch, dtype=np.float32)
        rec_arr = None if rec_coords_batch is None else np.asarray(rec_coords_batch, dtype=np.float32)

        if lig_arr is not None and lig_arr.ndim == 3:
            batch_size = lig_arr.shape[0]
        if rec_arr is not None and rec_arr.ndim == 3:
            if batch_size is not None and rec_arr.shape[0] != batch_size:
                raise ValueError(
                    f"Batch size mismatch: lig_coords_batch has B={batch_size}, "
                    f"rec_coords_batch has B={rec_arr.shape[0]}."
                )
            batch_size = rec_arr.shape[0]
        if batch_size is None:
            batch_size = 1

        coords = self.pose_stack.coords.detach().repeat(batch_size, 1, 1).clone()

        if rec_arr is not None and self._rec_dst_idx is not None:
            n_rec = rec_arr.shape[-2]
            valid = self._rec_src_np < n_rec
            src_sub = self._rec_src_np[valid]
            dst_t = (
                self._rec_dst_idx
                if np.all(valid)
                else torch.as_tensor(self._rec_dst_np[valid], dtype=torch.long, device=self.device)
            )
            if rec_arr.ndim == 2:
                rec_t = torch.as_tensor(rec_arr[src_sub], dtype=torch.float32, device=self.device)
                coords[:, dst_t, :] = rec_t.unsqueeze(0)
            elif rec_arr.ndim == 3:
                rec_t = torch.as_tensor(rec_arr[:, src_sub, :], dtype=torch.float32, device=self.device)
                coords[:, dst_t, :] = rec_t
            else:
                raise ValueError(f"rec_coords_batch must be 2D or 3D, got shape {rec_arr.shape}.")

        if lig_arr is not None and self._lig_dst_idx is not None:
            n_lig = lig_arr.shape[-2]
            valid = self._lig_src_np < n_lig
            src_sub = self._lig_src_np[valid]
            dst_t = (
                self._lig_dst_idx
                if np.all(valid)
                else torch.as_tensor(self._lig_dst_np[valid], dtype=torch.long, device=self.device)
            )
            if lig_arr.ndim == 2:
                lig_t = torch.as_tensor(lig_arr[src_sub], dtype=torch.float32, device=self.device)
                coords[:, dst_t, :] = lig_t.unsqueeze(0)
            elif lig_arr.ndim == 3:
                lig_t = torch.as_tensor(lig_arr[:, src_sub, :], dtype=torch.float32, device=self.device)
                coords[:, dst_t, :] = lig_t
            else:
                raise ValueError(f"lig_coords_batch must be 2D or 3D, got shape {lig_arr.shape}.")

        return coords

    def extract_receptor_coords(
        self,
        pose_stack: Any,
        template_rec_coords: np.ndarray,
        pose_idx: int = 0,
    ) -> np.ndarray:
        """Extract receptor coordinates from ``pose_stack`` into a float64 copy of ``template_rec_coords`` (Å)."""
        out = np.array(template_rec_coords, dtype=np.float64, copy=True)
        if self._rec_src_np.size == 0:
            return out
        ps_coords = pose_stack.coords[pose_idx].detach().cpu().numpy().astype(np.float64)
        valid = self._rec_src_np < len(out)
        out[self._rec_src_np[valid]] = ps_coords[self._rec_dst_np[valid]]
        return out

    def extract_ligand_coords(
        self,
        pose_stack: Any,
        template_lig_coords: np.ndarray,
        pose_idx: int = 0,
    ) -> np.ndarray:
        """Extract ligand coordinates from ``pose_stack`` into a float64 copy of ``template_lig_coords`` (Å)."""
        out = np.array(template_lig_coords, dtype=np.float64, copy=True)
        if self._lig_src_np.size == 0:
            return out
        ps_coords = pose_stack.coords[pose_idx].detach().cpu().numpy().astype(np.float64)
        valid = self._lig_src_np < len(out)
        out[self._lig_src_np[valid]] = ps_coords[self._lig_dst_np[valid]]
        return out


# ---------------------------------------------------------------------------
# Internal atom-index mapping helpers
# ---------------------------------------------------------------------------

def _build_tmol_atom_lookup(
    pose_stack: Any,
    block_indices: Sequence[int],
) -> Dict[Tuple[str, int, str], int]:
    """Build ``(chain, res_id, atom_name) -> tmol_coord_idx`` over ``block_indices``."""
    lookup: Dict[Tuple[str, int, str], int] = {}
    for b in block_indices:
        b_int = int(b)
        if not bool(pose_stack.is_real_block(0, b_int)):
            continue
        ch = str(pose_stack.pdb_info.chain_labels[0, b_int]).strip()
        rid = int(pose_stack.pdb_info.residue_labels[0, b_int])
        off = int(pose_stack.block_coord_offset[0, b_int].item())
        bt = pose_stack.block_type(0, b_int)
        for a_i, atom in enumerate(bt.atoms):
            lookup[(ch, rid, atom.name.strip())] = off + a_i
    return lookup


def _map_source_keys_to_tmol(
    source_keys: Sequence[Tuple[int, str, int, str]],
    tmol_lookup: Dict[Tuple[str, int, str], int],
    chain_remap: Optional[Dict[str, str]] = None,
) -> Dict[int, int]:
    """Map source atom indices via ``(chain, res_id, atom_name)`` into ``tmol_lookup``."""
    atom_map: Dict[int, int] = {}
    # Also prepare a chain-agnostic fallback for single-chain PDBs with blank chain IDs.
    by_res_atom: Dict[Tuple[int, str], List[int]] = {}
    for (_ch, rid, aname), cidx in tmol_lookup.items():
        by_res_atom.setdefault((rid, aname), []).append(cidx)

    for src_idx, ch, rid, aname in source_keys:
        mapped_ch = chain_remap.get(ch, ch) if chain_remap else ch
        cidx = tmol_lookup.get((mapped_ch, rid, aname))
        if cidx is None and not mapped_ch:
            cidx = tmol_lookup.get(("A", rid, aname))
        if cidx is None:
            cands = by_res_atom.get((rid, aname))
            if cands and len(cands) == 1:
                cidx = cands[0]
        if cidx is not None:
            atom_map[int(src_idx)] = int(cidx)
    return atom_map


def _map_ligand_atoms_to_tmol(
    lig_aa: Any,
    pose_stack: Any,
    lig_block_indices: Sequence[int],
) -> Dict[int, int]:
    """Map ligand atom indices (matching RDKit/SDF order in ``lig_aa``) to ``tmol`` coord indices.

    Solves two ``tmol`` quirks discovered during live probing:
    1. ``tmol`` reorders ligand atoms into DFS/ICOOR tree order, so mapping MUST
       use ``atom.name`` rather than positional index.
    2. While heavy atoms match to ``0.000000 Å`` by ``atom.name``, ``tmol`` may
       permute equivalent hydrogen names (e.g. methyl hydrogens). We match heavy
       atoms by exact ``atom.name`` and hydrogens by exact ``atom.name`` when
       within 0.5 Å, falling back to greedy nearest-neighbor geometric matching
       among remaining hydrogens.
    """
    if not lig_block_indices:
        return {}

    ps_coords = pose_stack.coords[0].detach().cpu().numpy().astype(np.float64)
    src_coords = np.asarray(lig_aa.coord, dtype=np.float64)
    src_names = [str(n).strip() for n in lig_aa.atom_name]
    src_elements = [str(e).strip().upper() for e in lig_aa.element]
    src_name_to_idx = {name: i for i, name in enumerate(src_names)}

    atom_map: Dict[int, int] = {}
    used_src: set[int] = set()
    unmatched_tmol_h: List[int] = []

    for b in lig_block_indices:
        b_int = int(b)
        if not bool(pose_stack.is_real_block(0, b_int)):
            continue
        off = int(pose_stack.block_coord_offset[0, b_int].item())
        bt = pose_stack.block_type(0, b_int)
        for a_i, atom in enumerate(bt.atoms):
            cidx = off + a_i
            aname = atom.name.strip()
            is_h = _is_tmol_hydrogen(atom)
            src_i = src_name_to_idx.get(aname)
            if not is_h:
                if src_i is not None and src_i not in used_src:
                    atom_map[src_i] = cidx
                    used_src.add(src_i)
            else:
                if (
                    src_i is not None
                    and src_i not in used_src
                    and src_elements[src_i] == "H"
                    and float(np.linalg.norm(ps_coords[cidx] - src_coords[src_i])) <= 0.5
                ):
                    atom_map[src_i] = cidx
                    used_src.add(src_i)
                else:
                    unmatched_tmol_h.append(cidx)

    # Nearest-neighbor matching for any permuted/renamed ligand hydrogens
    remaining_src_h = [i for i, el in enumerate(src_elements) if el == "H" and i not in used_src]
    if unmatched_tmol_h and remaining_src_h:
        # Sort pairs by distance for deterministic 1-to-1 greedy assignment
        pairs: List[Tuple[float, int, int]] = []
        for cidx in unmatched_tmol_h:
            for src_i in remaining_src_h:
                d = float(np.linalg.norm(ps_coords[cidx] - src_coords[src_i]))
                pairs.append((d, src_i, cidx))
        pairs.sort(key=lambda x: x[0])
        matched_c: set[int] = set()
        for _d, src_i, cidx in pairs:
            if src_i not in used_src and cidx not in matched_c:
                atom_map[src_i] = cidx
                used_src.add(src_i)
                matched_c.add(cidx)

    return atom_map


def _extract_receptor_source_keys(
    receptor: Union[str, Path, MolecularSystem],
    strip_waters: bool = True,
) -> Tuple[Any, List[Tuple[int, str, int, str]], int]:
    """Return ``(rec_atom_array, source_keys, n_source_atoms)`` for a receptor."""
    if isinstance(receptor, MolecularSystem):
        aa, keys = _molecular_system_to_atom_array(receptor, strip_waters=strip_waters, heavy_only=True)
        return aa, keys, len(receptor.atoms)

    path = Path(receptor)
    if path.suffix.lower() == ".mol2":
        mol_sys = Mol2Parser.parse(path)
        aa, keys = _molecular_system_to_atom_array(mol_sys, strip_waters=strip_waters, heavy_only=True)
        return aa, keys, len(mol_sys.atoms)

    # PDB / mmCIF:
    # For PDB files, derive source_keys from openmm_dock's PDBParser so atom indices
    # 0..N-1 align 1-to-1 with MolecularSystem / ReceptorSideChainKinematics / OpenMM
    # (AtomWorks's atom_array_from_file may insert NaN rows for missing crystal atoms).
    tmol, _ = require_tmol()
    import biotite.structure as struc  # type: ignore[import-not-found]

    fmt = "cif" if path.suffix.lower() in (".cif", ".mmcif") else "pdb"
    raw_aa = tmol.atom_array_from_file(path, format=fmt)
    if fmt == "pdb":
        pdb_sys = PDBParser.parse(path)
        n_raw = len(pdb_sys.atoms)
        keys: List[Tuple[int, str, int, str]] = [
            (
                i,
                (a.chain or "").strip(),
                int(a.residue_idx),
                a.name.strip(),
            )
            for i, a in enumerate(pdb_sys.atoms)
        ]
    else:
        n_raw = len(raw_aa)
        keys = [
            (i, str(raw_aa.chain_id[i]).strip(), int(raw_aa.res_id[i]), str(raw_aa.atom_name[i]).strip())
            for i in range(n_raw)
        ]
    aa = _normalize_atom_array_residues(raw_aa.copy(), strip_waters=strip_waters)
    if aa.bonds is None:
        aa.bonds = struc.connect_via_residue_names(aa)
    aa = _prune_long_inter_residue_bonds(aa, max_inter_res_dist_A=2.0)
    return aa, keys, n_raw


# ---------------------------------------------------------------------------
# Public bridge builders
# ---------------------------------------------------------------------------

def build_complex_bridge(
    receptor: Union[str, Path, MolecularSystem],
    ligand: Optional[Union[Chem.Mol, str, Path]] = None,
    device: Optional[str] = None,
    res_name: str = "LIG",
    ligand_chain: str = "L",
    ligand_seed: int = 0,
    packer_seed: int = 0,
    strip_waters: bool = True,
    no_optH: bool = True,
) -> TmolPoseBridge:
    """Build a :class:`TmolPoseBridge` for a receptor alone or a protein-ligand complex.

    - When ``ligand is None``: builds a receptor-only ``PoseStack`` (fast, works on
      heavy-atom-only PDBs like ``6Z6A/receptor.pdb`` and cutout ``.mol2`` receptors).
    - When ``ligand`` is supplied (RDKit ``Chem.Mol`` or SDF/MOL2/PDB/CIF file):
      parameterizes the ligand on-the-fly via ``tmol``'s ``RosettaGenFF`` pipeline
      (``prepare_ligands=True, return_context=True``) with deterministic seeds and
      creates a ``beta2016_score_function`` bound to ``ctx.parameter_database``.
    - ``no_optH=True`` (default) prevents ``tmol`` from flipping GLN/ASN/HIS heavy
      atoms during initial hydrogen placement so ``PoseStack`` heavy-atom
      coordinates remain bit-for-bit aligned with ``openmm_dock``'s input receptor.
    """
    tmol, torch = require_tmol()
    dev = resolve_tmol_device(device)

    rec_aa, rec_keys, n_rec_atoms = _extract_receptor_source_keys(receptor, strip_waters=strip_waters)

    if ligand is None:
        ps, ctx = tmol.pose_stack_from_atom_array(
            rec_aa,
            dev,
            return_context=True,
            no_optH=no_optH,
            packer_seed=packer_seed,
        )
        param_db = ctx.parameter_database
        sfxn = tmol.beta2016_score_function(dev, param_db=param_db)

        real_blocks = ps.block_type_ind64[0] != -1
        rec_mask = real_blocks.clone()
        lig_mask = torch.zeros_like(real_blocks)

        rec_block_ids = torch.nonzero(rec_mask, as_tuple=True)[0].tolist()
        tmol_lookup = _build_tmol_atom_lookup(ps, rec_block_ids)
        rec_atom_map = _map_source_keys_to_tmol(rec_keys, tmol_lookup)

        return TmolPoseBridge(
            pose_stack=ps,
            context=ctx,
            param_db=param_db,
            score_function=sfxn,
            device=dev,
            rec_atom_map=rec_atom_map,
            lig_atom_map={},
            receptor_block_mask=rec_mask,
            ligand_block_mask=lig_mask,
            n_receptor_atoms=n_rec_atoms,
            n_ligand_atoms=0,
        )

    free_chain = _choose_free_chain_id(rec_aa.chain_id, preferred=ligand_chain)
    lig_aa = ligand_to_atom_array(ligand, res_name=res_name, chain_id=free_chain)
    combined = rec_aa + lig_aa

    ps, ctx = tmol.pose_stack_from_atom_array(
        combined,
        dev,
        prepare_ligands=True,
        return_context=True,
        no_optH=no_optH,
        ligand_seed=ligand_seed,
        packer_seed=packer_seed,
    )
    param_db = ctx.parameter_database
    sfxn = tmol.beta2016_score_function(dev, param_db=param_db)

    real_blocks = ps.block_type_ind64[0] != -1
    # Identify ligand blocks via tmol.get_ligand_mask OR matching the assigned ligand chain.
    lig_mask_tmol = tmol.get_ligand_mask(ps)[0]
    lig_chain_mask = torch.tensor(
        [
            bool(real_blocks[b].item()) and str(ps.pdb_info.chain_labels[0, b]).strip() == free_chain
            for b in range(ps.max_n_blocks)
        ],
        dtype=torch.bool,
        device=dev,
    )
    lig_mask = (lig_mask_tmol | lig_chain_mask) & real_blocks
    rec_mask = real_blocks & (~lig_mask)

    rec_block_ids = torch.nonzero(rec_mask, as_tuple=True)[0].tolist()
    lig_block_ids = torch.nonzero(lig_mask, as_tuple=True)[0].tolist()

    rec_lookup = _build_tmol_atom_lookup(ps, rec_block_ids)
    rec_atom_map = _map_source_keys_to_tmol(rec_keys, rec_lookup)
    lig_atom_map = _map_ligand_atoms_to_tmol(lig_aa, ps, lig_block_ids)

    return TmolPoseBridge(
        pose_stack=ps,
        context=ctx,
        param_db=param_db,
        score_function=sfxn,
        device=dev,
        rec_atom_map=rec_atom_map,
        lig_atom_map=lig_atom_map,
        receptor_block_mask=rec_mask,
        ligand_block_mask=lig_mask,
        n_receptor_atoms=n_rec_atoms,
        n_ligand_atoms=len(lig_aa),
    )


def build_protein_protein_bridge(
    receptor_pdb: Union[str, Path],
    ligand_pdb: Union[str, Path],
    device: Optional[str] = None,
    strip_waters: bool = True,
    packer_seed: int = 0,
    no_optH: bool = True,
) -> TmolPoseBridge:
    """Build a two-protein :class:`TmolPoseBridge` with disjoint receptor and ligand masks.

    Handles chain-ID collisions automatically (remapping mobile partner chains if
    they collide with receptor chains) while preserving accurate atom-index maps
    back to the original PDB atom orders.
    """
    tmol, torch = require_tmol()
    dev = resolve_tmol_device(device)

    rec_aa, rec_keys, n_rec_atoms = _extract_receptor_source_keys(receptor_pdb, strip_waters=strip_waters)
    lig_aa, lig_keys, n_lig_atoms = _extract_receptor_source_keys(ligand_pdb, strip_waters=strip_waters)

    rec_chains = {str(c).strip() for c in rec_aa.chain_id}
    lig_orig_chains = sorted({str(c).strip() for c in lig_aa.chain_id})
    chain_remap: Dict[str, str] = {}
    used = set(rec_chains)
    for ch in lig_orig_chains:
        if ch in used or not ch:
            new_ch = _choose_free_chain_id(list(used), preferred="D" if "D" not in used else "L")
            chain_remap[ch] = new_ch
            used.add(new_ch)
        else:
            chain_remap[ch] = ch
            used.add(ch)

    lig_aa = lig_aa.copy()
    lig_aa.chain_id = np.array([chain_remap[str(c).strip()] for c in lig_aa.chain_id])
    lig_final_chains = set(chain_remap.values())

    combined = rec_aa + lig_aa
    ps, ctx = tmol.pose_stack_from_atom_array(
        combined,
        dev,
        return_context=True,
        no_optH=no_optH,
        packer_seed=packer_seed,
    )
    param_db = ctx.parameter_database
    sfxn = tmol.beta2016_score_function(dev, param_db=param_db)

    real_blocks = ps.block_type_ind64[0] != -1
    lig_mask = torch.tensor(
        [
            bool(real_blocks[b].item()) and str(ps.pdb_info.chain_labels[0, b]).strip() in lig_final_chains
            for b in range(ps.max_n_blocks)
        ],
        dtype=torch.bool,
        device=dev,
    )
    rec_mask = real_blocks & (~lig_mask)

    rec_block_ids = torch.nonzero(rec_mask, as_tuple=True)[0].tolist()
    lig_block_ids = torch.nonzero(lig_mask, as_tuple=True)[0].tolist()

    rec_lookup = _build_tmol_atom_lookup(ps, rec_block_ids)
    lig_lookup = _build_tmol_atom_lookup(ps, lig_block_ids)
    rec_atom_map = _map_source_keys_to_tmol(rec_keys, rec_lookup)
    lig_atom_map = _map_source_keys_to_tmol(lig_keys, lig_lookup, chain_remap=chain_remap)

    return TmolPoseBridge(
        pose_stack=ps,
        context=ctx,
        param_db=param_db,
        score_function=sfxn,
        device=dev,
        rec_atom_map=rec_atom_map,
        lig_atom_map=lig_atom_map,
        receptor_block_mask=rec_mask,
        ligand_block_mask=lig_mask,
        n_receptor_atoms=n_rec_atoms,
        n_ligand_atoms=n_lig_atoms,
    )
