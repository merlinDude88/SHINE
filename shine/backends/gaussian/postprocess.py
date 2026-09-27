#!/usr/bin/env python3
"""
gaussian_pp.py

Collector for Gaussian workflow outputs.

Key features:
- Point group (PG) is read from Gaussian archive trailer at the end:
    ... \\PG=C01 [X(...)]\\@
  Some logs break it across lines, e.g.:
    ... \\P
     G=C01 ...  -> effectively '\\PG=C01' once whitespace is removed.
  We remove ALL whitespace in the tail before searching for '\\PG='.
  PG=C01 is normalized to C1.
  SHG allowed is deduced from PG (forbidden only if centrosymmetric).

- Dipole:
  Parse from "Dipole moment (field-independent basis, Debye):"
  and store components + total:
    dipole_x_D, dipole_y_D, dipole_z_D, dipole_tot_D

- Quadrupole:
  Parse ONLY from the "Quadrupole moment (field-independent basis, Debye-Ang):"
  block, NOT from the "Traceless Quadrupole moment ..." block.

- n_acc / n_don columns:
  Contain "species:count" strings for acceptors and donors, respectively.
  Example: n_acc="F:5", n_don="CN:1, NH2:2"
  Empty -> "-"

Outputs:
- gaussian_summary.csv
- gaussian_summary.json
- gaussian_summary.dat (aligned fixed-width table)

Sorting:
- Records are sorted by decreasing dipole_tot_D (largest first; missing at the end).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
try:
    from tqdm import tqdm  # type: ignore
except Exception:
    tqdm = None
import csv
import json
import math
import os
import re
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Tuple, List, Dict

HARTREE_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903

STAGE_OPT = "stage_opt"
STAGE_N   = "stage_sp_neutral"
STAGE_A   = "stage_sp_anion"
STAGE_C   = "stage_sp_cation"

LABELS_MARKER = "_labels-"

# Gaussian numeric: int/float + optional exponent E/D
NUM = r"[-+]?\d+(?:\.\d*)?(?:[EeDd][-+]?\d+)?"

_RE_NORMAL_TERM = re.compile(r"Normal termination of Gaussian", re.IGNORECASE)
_RE_SCF_DONE = re.compile(rf"SCF Done:\s+E\([^)]+\)\s*=\s*({NUM})")

# Dipole
_RE_DIPOLE_HEADER = re.compile(r"Dipole moment\s*\(field-independent basis,\s*Debye\)\s*:", re.IGNORECASE)
_RE_DIPOLE_LINE = re.compile(
    rf"X\s*=\s*({NUM})\s+Y\s*=\s*({NUM})\s+Z\s*=\s*({NUM})\s+Tot\s*=\s*({NUM})",
    re.IGNORECASE,
)

# Quadrupole (non-traceless block only)
_RE_QUAD_HEADER = re.compile(
    r"(?im)^\s*Quadrupole moment\s*\(field-independent basis,\s*Debye-Ang\)\s*:\s*$"
)
_RE_QUAD_XXYYZZ = re.compile(rf"XX\s*=\s*({NUM})\s+YY\s*=\s*({NUM})\s+ZZ\s*=\s*({NUM})", re.IGNORECASE)
_RE_QUAD_XYXZYZ = re.compile(rf"XY\s*=\s*({NUM})\s+XZ\s*=\s*({NUM})\s+YZ\s*=\s*({NUM})", re.IGNORECASE)

# Archive trailer PG token
_RE_PG_ARCHIVE = re.compile(r"\\PG=([A-Za-z0-9]+)", re.IGNORECASE)

# Substituent classification (edit as needed)
DEFAULT_ACCEPTOR = {"F", "CL", "BR", "I", "NO2", "CF3", "CHO", "COOH", "COOR", "COR", "SO2R", "SO3R"}
DEFAULT_DONOR    = {"CN", "NH2", "NME2", "NR2", "OH", "OCH3", "OME", "SME", "ME", "TBU", "TBUTYL"}

TOKEN_ALIASES = {
    "OME": "OME",
    "OCH3": "OCH3",
    "NME2": "NME2",
    "TBU": "TBU",
}

# =========================
# XYZ extraction utilities
# =========================

_ATOMIC_NUMBER_TO_SYMBOL = {
    1: "H", 2: "He", 3: "Li", 4: "Be", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 10: "Ne",
    11: "Na", 12: "Mg", 13: "Al", 14: "Si", 15: "P", 16: "S", 17: "Cl", 18: "Ar",
    19: "K", 20: "Ca", 35: "Br", 53: "I",
}

def _read_text_safe(path: Path) -> str:
    try:
        return path.read_text(errors="ignore")
    except Exception:
        return ""


def _parse_atom_selection(value) -> Optional[List[int]]:
    if value in (None, "", False):
        return None
    if isinstance(value, int):
        return [int(value)]
    if isinstance(value, (list, tuple)):
        out: List[int] = []
        for item in value:
            parsed = _parse_atom_selection(item)
            if parsed:
                out.extend(parsed)
        return sorted(set(out))
    text = str(value).replace(";", ",").replace(" ", ",")
    atoms: List[int] = []
    for part in [p.strip() for p in text.split(",") if p.strip()]:
        if "-" in part:
            start_s, stop_s = part.split("-", 1)
            start, stop = int(start_s), int(stop_s)
            if stop < start:
                start, stop = stop, start
            atoms.extend(range(start, stop + 1))
        else:
            atoms.append(int(part))
    return sorted(set(atoms)) if atoms else None


def _parse_fchk_array(text: str, label: str):
    """Return a numeric array from a Gaussian formatted-checkpoint section."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if not line.lstrip().startswith(label):
            continue
        m = re.search(r"\bN=\s*(\d+)", line)
        if not m:
            return None
        nvals = int(m.group(1))
        vals = []
        for data_line in lines[i + 1:]:
            if len(vals) >= nvals:
                break
            for token in data_line.split():
                if len(vals) >= nvals:
                    break
                try:
                    vals.append(float(token.replace("D", "E").replace("d", "E")))
                except ValueError:
                    # A new fchk section before nvals usually means the file is
                    # incomplete or the requested label was not an array.
                    if vals:
                        return None
        if len(vals) != nvals:
            return None
        return vals
    return None


def parse_current_cartesian_from_fchk(fchk_path: Path):
    """Parse final Cartesian coordinates from a Gaussian .fchk file.

    Gaussian formatted checkpoints store ``Current cartesian coordinates`` in
    Bohr.  SHINE exports XYZ in Angstrom.
    """
    text = _read_text_safe(fchk_path)
    if not text:
        return None
    atomic_numbers = _parse_fchk_array(text, "Atomic numbers")
    coords_bohr = _parse_fchk_array(text, "Current cartesian coordinates")
    if not atomic_numbers or not coords_bohr:
        return None
    if len(coords_bohr) != 3 * len(atomic_numbers):
        return None

    atoms = []
    for idx, znum in enumerate(atomic_numbers):
        j = 3 * idx
        atoms.append(
            (
                int(round(znum)),
                coords_bohr[j] * BOHR_TO_ANG,
                coords_bohr[j + 1] * BOHR_TO_ANG,
                coords_bohr[j + 2] * BOHR_TO_ANG,
            )
        )
    return atoms


def _parse_last_orientation_block(log_text: str, key: str):
    idx = log_text.rfind(key)
    if idx < 0:
        return None
    tail = log_text[idx:]
    lines = tail.splitlines()
    sep_indices = [i for i, ln in enumerate(lines) if re.match(r"\s*-{5,}\s*$", ln)]
    if len(sep_indices) < 2:
        return None
    start = sep_indices[1] + 1
    end = None
    for i in range(start, len(lines)):
        if re.match(r"\s*-{5,}\s*$", lines[i]):
            end = i
            break
    if end is None:
        return None
    atoms = []
    for ln in lines[start:end]:
        parts = ln.split()
        if len(parts) < 6:
            continue
        try:
            Z = int(parts[1])
            x, y, z = float(parts[3]), float(parts[4]), float(parts[5])
            atoms.append((Z, x, y, z))
        except Exception:
            continue
    return atoms if atoms else None

def _parse_archive_xyz(log_text: str):
    """
    Fallback: parse geometry from the Gaussian archive section (Geom=Checkpoint style).
    It contains a fragment like: '\\0,1\\C,0,x,y,z\\C,0,x,y,z\\...\\\\Version=...'
    Returns list of (sym, x, y, z) in Angstrom.
    """
    s = log_text.replace("\n", "")
    m = re.search(r"\\\\0,\-?\d+\\\\", s)
    if not m:
        return None
    start = m.end()
    m2 = re.search(r"\\\\\\\\Version=", s[start:])
    if not m2:
        m2 = re.search(r"\\\\\\\\@", s[start:])
    if not m2:
        return None
    geom = s[start:start + m2.start()]
    toks = geom.split("\\")
    atoms = []
    for t in toks:
        if not t:
            continue
        parts = t.split(",")
        if len(parts) < 5:
            continue
        sym = parts[0].strip()
        try:
            x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
        except Exception:
            continue
        atoms.append((sym, x, y, z))
    return atoms if atoms else None

def parse_last_standard_orientation_from_log(log_text: str, orientation_block: str = "standard"):
    """
    Parse coordinates from Gaussian output.
    Priority:
      - orientation_block='standard':
          1) last 'Standard orientation:' table
          2) last 'Input orientation:' table
      - orientation_block='input':
          1) last 'Input orientation:' table
          2) last 'Standard orientation:' table
      3) archive section geometry (Geom=Checkpoint)
    Returns list of tuples:
      - table: (Z, x, y, z)
      - archive: (sym, x, y, z)
    """
    if orientation_block == "input":
        keys = ("Input orientation:", "Standard orientation:")
    else:
        keys = ("Standard orientation:", "Input orientation:")
    for key in keys:
        atoms = _parse_last_orientation_block(log_text, key)
        if atoms is not None:
            return atoms
    return _parse_archive_xyz(log_text)



def _atoms_to_symbols_and_coords(atoms):
    symbols = []
    coords = []
    for a in atoms:
        if len(a) != 4:
            continue
        first, x, y, z = a
        if isinstance(first, int):
            sym = _ATOMIC_NUMBER_TO_SYMBOL.get(first, str(first))
        else:
            sym = str(first)
        symbols.append(sym)
        coords.append([float(x), float(y), float(z)])
    return symbols, coords


def _symbols_and_coords_to_atoms(symbols, coords):
    return [(sym, float(x), float(y), float(z)) for sym, (x, y, z) in zip(symbols, coords)]


def _align_extracted_atoms(
    atoms,
    *,
    mode: str = "none",
    force_inertia: bool = False,
    force_inplane_inertia: bool = False,
    plane_threshold: float = 0.01,
    include_h_in_plane_fit: bool = False,
    no_symmetry: bool = False,
    symmetry_order: int = 0,
    symmetry_threshold: float = 0.15,
    symmetry_min_n: int = 3,
    symmetry_max_n: int = 8,
    align_indices: Optional[List[int]] = None,
    prefer_axis_atoms: Optional[str] = None,
    axis_indices: Optional[Tuple[int, int]] = None,
    zero_based: bool = False,
    verbose: bool = False,
):
    if mode == "none":
        return atoms, "as_extracted"

    symbols, coords = _atoms_to_symbols_and_coords(atoms)
    if not symbols:
        return atoms, "as_extracted_empty"

    if mode == "center":
        import numpy as np
        from shine.generation.align import center_at_com

        centered = center_at_com(symbols, np.asarray(coords, dtype=float))
        return _symbols_and_coords_to_atoms(symbols, centered), "centered_at_com"

    if mode == "shine":
        from shine.generation.align import align_atoms

        aligned_symbols, aligned_coords, comment = align_atoms(
            symbols,
            coords,
            recenter=True,
            force_inertia=force_inertia,
            force_inplane_inertia=force_inplane_inertia,
            plane_threshold=plane_threshold,
            include_h_in_plane_fit=include_h_in_plane_fit,
            no_symmetry=no_symmetry,
            symmetry_order=symmetry_order,
            symmetry_threshold=symmetry_threshold,
            symmetry_min_n=symmetry_min_n,
            symmetry_max_n=symmetry_max_n,
            align_indices=align_indices,
            prefer_axis_atoms=prefer_axis_atoms,
            axis_indices=axis_indices,
            zero_based=zero_based,
            verbose=verbose,
        )
        return _symbols_and_coords_to_atoms(aligned_symbols, aligned_coords), comment

    raise ValueError(f"Unknown extract alignment mode: {mode}")


def write_xyz(path: Path, atoms, title: str = ""):
    """
    Write XYZ file.
    atoms can be list of:
      - (Z, x, y, z) where Z is atomic number
      - (sym, x, y, z) where sym is element symbol
    """
    with path.open("w") as f:
        f.write(f"{len(atoms)}\n")
        f.write((title.strip() if title else path.stem) + "\n")
        for a in atoms:
            if len(a) != 4:
                continue
            first, x, y, z = a
            if isinstance(first, int):
                sym = _ATOMIC_NUMBER_TO_SYMBOL.get(first, str(first))
            else:
                sym = str(first)
            f.write(f"{sym:2s}  {float(x): .8f}  {float(y): .8f}  {float(z): .8f}\n")


def _candidate_fchk_paths(r) -> List[Path]:
    paths: List[Path] = []
    sysname = getattr(r, "system", "")

    for attr in ("opt_log", "sp_neutral_log", "sp_anion_log", "sp_cation_log"):
        log = getattr(r, attr, None)
        if not log:
            continue
        p = Path(log)
        try:
            mol_dir = p.parents[2]
        except IndexError:
            continue
        chk_dir = mol_dir / "chk"
        if sysname:
            paths.append(chk_dir / f"{sysname}.fchk")
        paths.extend(sorted(chk_dir.glob("*.fchk")) if chk_dir.exists() else [])

    unique: Dict[str, Path] = {}
    for path in paths:
        unique[str(path.resolve())] = path
    return list(unique.values())


def _mol_dir_from_record(r) -> Optional[Path]:
    for attr in ("opt_log", "sp_neutral_log", "sp_anion_log", "sp_cation_log"):
        log = getattr(r, attr, None)
        if not log:
            continue
        p = Path(log)
        try:
            return p.parents[2]
        except IndexError:
            continue
    return None


def _selected_system_names(
    records,
    ids=None,
    ids_file=None,
    top_n_dipole=None,
    extract_all: bool = False,
):
    sel = set()
    if extract_all:
        sel.update(getattr(r, "system") for r in records)
    if ids:
        sel.update(ids)

    if ids_file:
        p = Path(ids_file)
        if p.exists():
            for ln in p.read_text(errors="ignore").splitlines():
                ln = ln.strip()
                if ln and not ln.startswith("#"):
                    sel.add(ln)

    if top_n_dipole is not None and top_n_dipole > 0:
        sortable = []
        for r in records:
            try:
                mu = float(getattr(r, "dipole_tot_D"))
            except Exception:
                continue
            if mu == mu and abs(mu) != float("inf"):
                sortable.append((mu, r))
        sortable.sort(key=lambda t: t[0], reverse=True)
        for mu, r in sortable[:top_n_dipole]:
            sel.add(getattr(r, "system"))

    return sel


def ensure_fchk_for_records(
    records,
    *,
    formchk_exec: str = "formchk",
    force: bool = False,
    ids=None,
    ids_file=None,
    top_n_dipole=None,
    extract_all: bool = False,
):
    """Run Gaussian formchk for selected records when .fchk is missing/stale."""
    sel = _selected_system_names(
        records,
        ids=ids,
        ids_file=ids_file,
        top_n_dipole=top_n_dipole,
        extract_all=extract_all,
    )
    if not sel:
        return {"created": 0, "skipped": 0, "missing_chk": 0}

    created = 0
    skipped = 0
    missing_chk = 0

    for r in records:
        sysname = getattr(r, "system")
        if sysname not in sel:
            continue
        mol_dir = _mol_dir_from_record(r)
        if mol_dir is None:
            missing_chk += 1
            continue

        chk_dir = mol_dir / "chk"
        candidates = []
        preferred = chk_dir / f"{sysname}.chk"
        if preferred.exists():
            candidates.append(preferred)
        if chk_dir.exists():
            candidates.extend(p for p in sorted(chk_dir.glob("*.chk")) if p not in candidates)
        if not candidates:
            missing_chk += 1
            continue

        chk = candidates[0]
        fchk = chk.with_suffix(".fchk")
        stale = fchk.exists() and chk.stat().st_mtime > fchk.stat().st_mtime
        if fchk.exists() and not force and not stale:
            skipped += 1
            continue

        subprocess.run([formchk_exec, str(chk), str(fchk)], check=True)
        created += 1

    return {"created": created, "skipped": skipped, "missing_chk": missing_chk}


def _extract_geometry_for_record(
    r,
    *,
    geometry_source: str = "auto",
    orientation_block: str = "standard",
):
    if geometry_source in ("auto", "fchk"):
        for fchk in _candidate_fchk_paths(r):
            if not fchk.exists():
                continue
            atoms = parse_current_cartesian_from_fchk(fchk)
            if atoms is not None:
                return atoms, f"fchk:{fchk}"
        if geometry_source == "fchk":
            return None, ""

    opt_log = getattr(r, "opt_log", None)
    sp_log = getattr(r, "sp_neutral_log", None)
    log_path = opt_log or sp_log
    if not log_path:
        return None, ""
    opt_path = Path(log_path)
    if not opt_path.exists():
        return None, ""
    text = _read_text_safe(opt_path)
    atoms = parse_last_standard_orientation_from_log(text, orientation_block=orientation_block)
    if atoms is None:
        return None, ""
    return atoms, f"log:{orientation_block}:{opt_path}"


def export_selected_xyz(
    records,
    outdir: Path,
    ids=None,
    ids_file=None,
    top_n_dipole=None,
    extract_all: bool = False,
    geometry_source: str = "auto",
    orientation_block: str = "standard",
    align_mode: str = "none",
    force_inertia: bool = False,
    force_inplane_inertia: bool = False,
    plane_threshold: float = 0.01,
    include_h_in_plane_fit: bool = False,
    no_symmetry: bool = False,
    symmetry_order: int = 0,
    symmetry_threshold: float = 0.15,
    symmetry_min_n: int = 3,
    symmetry_max_n: int = 8,
    align_indices: Optional[List[int]] = None,
    prefer_axis_atoms: Optional[str] = None,
    axis_indices: Optional[Tuple[int, int]] = None,
    zero_based: bool = False,
):
    """
    Export XYZ geometries (from OPT logs) for selected systems.
    Selection = union of (ids, ids_file, top_n_dipole).
    """
    sel = _selected_system_names(
        records,
        ids=ids,
        ids_file=ids_file,
        top_n_dipole=top_n_dipole,
        extract_all=extract_all,
    )

    if not sel:
        return 0, 0

    outdir.mkdir(parents=True, exist_ok=True)
    n_written = 0
    n_missing = 0

    for r in records:
        sysname = getattr(r, "system")
        if sysname not in sel:
            continue
        atoms, source = _extract_geometry_for_record(
            r,
            geometry_source=geometry_source,
            orientation_block=orientation_block,
        )
        if atoms is None:
            n_missing += 1
            continue
        atoms, align_note = _align_extracted_atoms(
            atoms,
            mode=align_mode,
            force_inertia=force_inertia,
            force_inplane_inertia=force_inplane_inertia,
            plane_threshold=plane_threshold,
            include_h_in_plane_fit=include_h_in_plane_fit,
            no_symmetry=no_symmetry,
            symmetry_order=symmetry_order,
            symmetry_threshold=symmetry_threshold,
            symmetry_min_n=symmetry_min_n,
            symmetry_max_n=symmetry_max_n,
            align_indices=align_indices,
            prefer_axis_atoms=prefer_axis_atoms,
            axis_indices=axis_indices,
            zero_based=zero_based,
        )
        outpath = outdir / f"{sysname}.xyz"
        write_xyz(outpath, atoms, title=f"{sysname} | source={source} | align={align_note}")
        n_written += 1

    return n_written, n_missing



def _fnum(s: str) -> float:
    return float(s.replace("D", "E").replace("d", "E"))

def read_text(p: Path) -> str:
    return p.read_text(errors="ignore")

def is_finished(log_text: str) -> bool:
    return bool(_RE_NORMAL_TERM.search(log_text))

def last_scf_energy(log_text: str) -> Optional[float]:
    vals = _RE_SCF_DONE.findall(log_text)
    return _fnum(vals[-1]) if vals else None

def dipole_debye(log_text: str) -> Optional[Tuple[float, float, float, float]]:
    m = _RE_DIPOLE_HEADER.search(log_text)
    if not m:
        return None
    tail = log_text[m.end(): m.end() + 3000]
    m2 = _RE_DIPOLE_LINE.search(tail) or _RE_DIPOLE_LINE.search(log_text)
    if not m2:
        return None
    x, y, z, tot = [_fnum(v) for v in m2.groups()]
    return x, y, z, tot

def extract_pg_from_archive_tail(log_text: str) -> Optional[str]:
    """
    Extract PG from Gaussian archive trailer near the end.

    Handles broken token across lines:
      '\\P\\n G=C01' -> '\\PG=C01' after whitespace removal.
    """
    tail = log_text[-30000:] if len(log_text) > 30000 else log_text
    compact = re.sub(r"\s+", "", tail)
    hits = _RE_PG_ARCHIVE.findall(compact)
    if not hits:
        return None
    raw = hits[-1].strip().upper()
    raw = re.sub(r"^(C|D|S)0+(\d)", r"\1\2", raw)  # C01 -> C1, D02H -> D2H
    return raw

def _is_centrosymmetric_pg(pg: str) -> bool:
    key = pg.strip().upper().replace(" ", "")
    centrosym_exact = {"CI", "D2H", "D3D", "D4H", "D5D", "D6H", "OH", "IH", "TH", "S2"}
    if key in centrosym_exact:
        return True
    if re.fullmatch(r"C\d+H", key):
        return True
    if re.fullmatch(r"D\d+H", key):
        return True
    if re.fullmatch(r"D\d+D", key):
        return True
    return False

def shg_allowed_from_pg(pg: Optional[str]) -> Optional[bool]:
    if pg is None:
        return None
    return not _is_centrosymmetric_pg(pg)

def quadrupole_components_nontraceless(log_text: str) -> Optional[Tuple[float, float, float, float, float, float]]:
    headers = list(_RE_QUAD_HEADER.finditer(log_text))
    if not headers:
        return None
    h = headers[-1]
    tail = log_text[h.end(): h.end() + 5000]
    m1 = _RE_QUAD_XXYYZZ.search(tail)
    m2 = _RE_QUAD_XYXZYZ.search(tail)
    if not (m1 and m2):
        return None
    qxx, qyy, qzz = [_fnum(v) for v in m1.groups()]
    qxy, qxz, qyz = [_fnum(v) for v in m2.groups()]
    return (qxx, qyy, qzz, qxy, qxz, qyz)

def stage_log(mol_dir: Path, stage: str) -> Path:
    return mol_dir / stage / "logs" / f"{stage}.log"

def parse_stage(mol_dir: Path, stage: str):
    p = stage_log(mol_dir, stage)
    if not p.exists():
        return None, None, None
    txt = read_text(p)
    fin = is_finished(txt)
    return p, txt, fin

def _normalize_token(tok: str) -> str:
    key = tok.strip().upper().replace("-", "")
    return TOKEN_ALIASES.get(key, key)

def parse_substituents_from_name(system: str) -> List[str]:
    if LABELS_MARKER in system:
        tail = system.split(LABELS_MARKER, 1)[1]
        toks = [t for t in tail.split("-") if t.strip()]
        return [_normalize_token(t) for t in toks]
    parts = system.split("_")
    if len(parts) <= 1:
        return []
    return [_normalize_token(p) for p in parts[1:] if p.strip()]

def count_species(subs: List[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for s in subs:
        out[s] = out.get(s, 0) + 1
    return out

def format_species_counts(d: Dict[str, int]) -> str:
    if not d:
        return "-"
    items = sorted(d.items(), key=lambda kv: kv[0])
    return ", ".join([f"{k}:{v}" for k, v in items])

def classify_and_format_acc_don(subs: List[str]) -> Tuple[str, str]:
    c = count_species(subs)
    acc = {k: v for k, v in c.items() if k in DEFAULT_ACCEPTOR}
    don = {k: v for k, v in c.items() if k in DEFAULT_DONOR}
    return format_species_counts(acc), format_species_counts(don)

@dataclass
class Record:
    system: str

    sp_neutral_log: Optional[str] = None
    sp_anion_log: Optional[str] = None
    sp_cation_log: Optional[str] = None
    opt_log: Optional[str] = None

    sp_neutral_finished: Optional[bool] = None
    sp_anion_finished: Optional[bool] = None
    sp_cation_finished: Optional[bool] = None
    opt_finished: Optional[bool] = None

    point_group: Optional[str] = None
    shg_allowed_nonzero: Optional[bool] = None

    n_acc: str = "-"
    n_don: str = "-"

    # Dipole components + total (Debye)
    dipole_x_D: Optional[float] = None
    dipole_y_D: Optional[float] = None
    dipole_z_D: Optional[float] = None
    dipole_tot_D: Optional[float] = None

    E_neutral_Ha: Optional[float] = None
    E_anion_Ha: Optional[float] = None
    E_cation_Ha: Optional[float] = None

    EA_vert_eV: Optional[float] = None
    IP_vert_eV: Optional[float] = None
    gap_vert_eV: Optional[float] = None

    quad_xx: Optional[float] = None
    quad_yy: Optional[float] = None
    quad_zz: Optional[float] = None
    quad_xy: Optional[float] = None
    quad_xz: Optional[float] = None
    quad_yz: Optional[float] = None

def process_system(mol_dir: Path) -> Record:
    rec = Record(system=mol_dir.name)

    subs = parse_substituents_from_name(rec.system)
    rec.n_acc, rec.n_don = classify_and_format_acc_don(subs)

    p_opt, txt_opt, fin_opt = parse_stage(mol_dir, STAGE_OPT)
    p_n,   txt_n,   fin_n   = parse_stage(mol_dir, STAGE_N)
    p_a,   txt_a,   fin_a   = parse_stage(mol_dir, STAGE_A)
    p_c,   txt_c,   fin_c   = parse_stage(mol_dir, STAGE_C)

    rec.opt_log = str(p_opt) if p_opt else None
    rec.sp_neutral_log = str(p_n) if p_n else None
    rec.sp_anion_log = str(p_a) if p_a else None
    rec.sp_cation_log = str(p_c) if p_c else None

    rec.opt_finished = fin_opt
    rec.sp_neutral_finished = fin_n
    rec.sp_anion_finished = fin_a
    rec.sp_cation_finished = fin_c

    # Point group + SHG: from neutral SP archive tail (preferred), fallback to opt if needed
    if txt_n is not None:
        pg = extract_pg_from_archive_tail(txt_n)
        rec.point_group = pg
        rec.shg_allowed_nonzero = shg_allowed_from_pg(pg)
    elif txt_opt is not None:
        pg = extract_pg_from_archive_tail(txt_opt)
        rec.point_group = pg
        rec.shg_allowed_nonzero = shg_allowed_from_pg(pg)

    # Dipole: from neutral SP preferred (components + total)
    dip = None
    if txt_n is not None:
        dip = dipole_debye(txt_n)
    elif txt_opt is not None:
        dip = dipole_debye(txt_opt)

    if dip:
        rec.dipole_x_D, rec.dipole_y_D, rec.dipole_z_D, rec.dipole_tot_D = dip

    # Energies: vertical EA/IP on neutral geometry (SP stages)
    if txt_n is not None and fin_n:
        rec.E_neutral_Ha = last_scf_energy(txt_n)
    if txt_a is not None and fin_a:
        rec.E_anion_Ha = last_scf_energy(txt_a)
    if txt_c is not None and fin_c:
        rec.E_cation_Ha = last_scf_energy(txt_c)

    if rec.E_neutral_Ha is not None and rec.E_anion_Ha is not None:
        rec.EA_vert_eV = (rec.E_neutral_Ha - rec.E_anion_Ha) * HARTREE_TO_EV
    if rec.E_cation_Ha is not None and rec.E_neutral_Ha is not None:
        rec.IP_vert_eV = (rec.E_cation_Ha - rec.E_neutral_Ha) * HARTREE_TO_EV
    if rec.IP_vert_eV is not None and rec.EA_vert_eV is not None:
        rec.gap_vert_eV = rec.IP_vert_eV - rec.EA_vert_eV

    # Quadrupole: parse ONLY non-traceless block from neutral SP log
    if txt_n is not None:
        q = quadrupole_components_nontraceless(txt_n)
        if q:
            rec.quad_xx, rec.quad_yy, rec.quad_zz, rec.quad_xy, rec.quad_xz, rec.quad_yz = q

    return rec

# ---------------- outputs ----------------
def write_csv(records: List[Record], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        out_csv.write_text("")
        return
    fields = list(asdict(records[0]).keys())
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            w.writerow(asdict(r))

def _fmt_float(x: Optional[float], width: int, prec: int) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return f"{'nan':>{width}s}"
    return f"{x:>{width}.{prec}f}"

def _fmt_shg(flag: Optional[bool], width: int) -> str:
    if flag is True:
        return f"{'yes':>{width}s}"
    if flag is False:
        return f"{'no':>{width}s}"
    return f"{'NA':>{width}s}"

def _truncate_left(s: str, width: int) -> str:
    if len(s) <= width:
        return f"{s:<{width}s}"
    if width <= 3:
        return s[:width]
    return f"...{s[-(width-3):]}"

def write_dat_table(records: List[Record], out_dat: Path) -> None:
    out_dat.parent.mkdir(parents=True, exist_ok=True)
    MAX_SYS_W = 100
    sys_w = 30
    if records:
        sys_w = min(MAX_SYS_W, max(30, max(len(r.system) for r in records)))

    cols = [
        ("system",      sys_w, lambda r: _truncate_left(r.system, sys_w)),
        ("PG",           6,    lambda r: f"{(r.point_group or 'NA'):>6s}"),
        ("shg",          3,    lambda r: _fmt_shg(r.shg_allowed_nonzero, 3)),
        ("n_acc",       22,    lambda r: f"{r.n_acc:>22s}"),
        ("n_don",       22,    lambda r: f"{r.n_don:>22s}"),

        # dipole components
        ("mux",         10,    lambda r: _fmt_float(r.dipole_x_D,   10, 4)),
        ("muy",         10,    lambda r: _fmt_float(r.dipole_y_D,   10, 4)),
        ("muz",         10,    lambda r: _fmt_float(r.dipole_z_D,   10, 4)),
        ("muTot",       10,    lambda r: _fmt_float(r.dipole_tot_D, 10, 4)),

        ("EA_eV",       10,    lambda r: _fmt_float(r.EA_vert_eV,   10, 4)),
        ("IP_eV",       10,    lambda r: _fmt_float(r.IP_vert_eV,   10, 4)),
        ("gap_eV",      10,    lambda r: _fmt_float(r.gap_vert_eV,  10, 4)),

        ("Qxx",         12,    lambda r: _fmt_float(r.quad_xx,      12, 4)),
        ("Qyy",         12,    lambda r: _fmt_float(r.quad_yy,      12, 4)),
        ("Qzz",         12,    lambda r: _fmt_float(r.quad_zz,      12, 4)),
        ("Qxy",         12,    lambda r: _fmt_float(r.quad_xy,      12, 4)),
        ("Qxz",         12,    lambda r: _fmt_float(r.quad_xz,      12, 4)),
        ("Qyz",         12,    lambda r: _fmt_float(r.quad_yz,      12, 4)),
    ]

    header = "  ".join([f"{name:<{w}s}" if name == "system" else f"{name:>{w}s}"
                        for name, w, _ in cols])
    sep = "-" * len(header)

    with out_dat.open("w") as f:
        f.write("# Gaussian summary (vertical EA/IP on neutral geometry)\n")
        f.write("# shg: yes allowed (non-centrosymmetric), no forbidden (centrosymmetric), NA unknown\n")
        f.write("# n_acc / n_don: species:count lists from system name after '_labels-'\n")
        f.write("# Dipole: field-independent basis, Debye (components in Gaussian input frame)\n")
        f.write("# Quadrupole: NON-traceless values from 'Quadrupole moment (Debye-Ang)' block\n")
        f.write("# Sorted by decreasing muTot\n")
        f.write("#\n")
        f.write("#" + sep + "\n")
        f.write("#" + header + "\n")
        f.write("#" + sep + "\n")

        for r in records:
            row = "  ".join(fmt(r) for _, _, fmt in cols)
            f.write(" " + row + "\n")



# ===========================================================================
# TDDFT parsing — appended to g16_wfpp.py
# ===========================================================================
#
# Two complementary readers:
#   parse_td_log(log_path)  — parses Gaussian TD .log file via cclib + regex
#   parse_td_fchk(fchk_path)— parses Gaussian TD .fchk file via cclib
#
# Both return a list of TDState objects (one per excited state).
# The fchk reader is preferred when available (more robust, adds Δμ when
# Density=Current was used).  The log reader is the fallback.
#
# Column names written to the TD CSV:
#   mol_id, state, E_eV, f_osc, mu_ge_x_au, mu_ge_y_au, mu_ge_z_au,
#   mu_ge_D, sym, dominant_occ, dominant_virt, dominant_coeff,
#   delta_mu_D (NaN unless fchk + Density=Current),
#   homo_eV, lumo_eV, gap_eV
# ===========================================================================

import re as _re
import math as _math
from dataclasses import dataclass as _dataclass, asdict as _asdict, field as _field
from pathlib import Path as _Path
from typing import List as _List, Optional as _Optional, Tuple as _Tuple

_AU_TO_DEBYE = 2.541746        # e·a₀ → D
_CM1_TO_EV   = 1.0 / 8065.544 # cm⁻¹ → eV

STAGE_TD = "stage_td"


@_dataclass
class TDState:
    mol_id:          str   = ""
    state:           int   = 0
    E_eV:            float = float("nan")
    f_osc:           float = float("nan")
    mu_ge_x_au:      float = float("nan")
    mu_ge_y_au:      float = float("nan")
    mu_ge_z_au:      float = float("nan")
    mu_ge_D:         float = float("nan")   # |μ_ge| in Debye
    sym:             str   = ""
    dominant_occ:    int   = -1
    dominant_virt:   int   = -1
    dominant_coeff:  float = float("nan")
    delta_mu_D:      float = float("nan")   # Δμ — only from fchk+Density=Current
    homo_eV:         float = float("nan")
    lumo_eV:         float = float("nan")
    gap_eV:          float = float("nan")
    source:          str   = ""             # "log" | "fchk"


# ---------------------------------------------------------------------------
# log reader  (cclib primary, regex fallback)
# ---------------------------------------------------------------------------

def parse_td_log(log_path: _Path, mol_id: str = "") -> _List[TDState]:
    """Parse a Gaussian TDDFT .log file.

    Uses cclib as the primary reader (handles all NStates, unit conversions,
    MO contributions automatically).  Falls back to regex if cclib is not
    installed or fails.

    Returns list of TDState — one entry per excited state.
    """
    log_path = _Path(log_path)
    if not log_path.exists():
        return []

    # ── cclib path (preferred) ──────────────────────────────────────────
    try:
        import cclib as _cclib
        import numpy as _np

        data = _cclib.io.ccread(str(log_path))
        if data is None or not hasattr(data, "etenergies"):
            raise ValueError("cclib returned no TD data")

        nst = len(data.etenergies)

        # HOMO / LUMO
        homo_idx  = int(data.homos[0]) if hasattr(data, "homos") else -1
        mo_eV     = data.moenergies[0] if hasattr(data, "moenergies") else []
        homo_eV   = float(mo_eV[homo_idx])        if homo_idx >= 0 and homo_idx < len(mo_eV) else float("nan")
        lumo_eV   = float(mo_eV[homo_idx + 1])    if homo_idx >= 0 and homo_idx + 1 < len(mo_eV) else float("nan")
        gap_eV    = (lumo_eV - homo_eV)           if _math.isfinite(homo_eV) and _math.isfinite(lumo_eV) else float("nan")

        states: _List[TDState] = []
        for i in range(nst):
            E_eV  = float(data.etenergies[i]) * _CM1_TO_EV
            f     = float(data.etoscs[i])
            dip   = _np.asarray(data.etdips[i], dtype=float) if hasattr(data, "etdips") else _np.zeros(3)
            mu_D  = float(_np.linalg.norm(dip)) * _AU_TO_DEBYE
            sym   = data.etsyms[i]                              if hasattr(data, "etsyms") else ""

            # dominant MO transition (largest |coeff|)
            dom_occ = dom_virt = -1
            dom_coeff = 0.0
            if hasattr(data, "etsecs") and i < len(data.etsecs):
                for (occ, _spin), (virt, _spin2), coeff in data.etsecs[i]:
                    if abs(coeff) > abs(dom_coeff):
                        dom_coeff = float(coeff)
                        dom_occ   = int(occ)
                        dom_virt  = int(virt)

            states.append(TDState(
                mol_id=mol_id, state=i + 1,
                E_eV=E_eV, f_osc=f,
                mu_ge_x_au=float(dip[0]), mu_ge_y_au=float(dip[1]), mu_ge_z_au=float(dip[2]),
                mu_ge_D=mu_D, sym=sym,
                dominant_occ=dom_occ, dominant_virt=dom_virt, dominant_coeff=dom_coeff,
                homo_eV=homo_eV, lumo_eV=lumo_eV, gap_eV=gap_eV,
                source="log_cclib",
            ))
        return states

    except Exception:
        pass  # fall through to regex

    # ── regex fallback ──────────────────────────────────────────────────
    return _parse_td_log_regex(log_path, mol_id)


def _parse_td_log_regex(log_path: _Path, mol_id: str) -> _List[TDState]:
    """Pure-regex TD log parser — no cclib dependency."""
    text = log_path.read_text(errors="replace")

    # ── Excited State lines ─────────────────────────────────────────────
    # " Excited State   1:      Singlet-A      2.2102 eV  560.96 nm  f=0.0032  <S**2>=0.000"
    ES_RE = _re.compile(
        r"^ Excited State\s+(\d+):\s+(\S+)\s+([\d.]+)\s+eV\s+[\d.]+\s+nm\s+f=([\d.]+)",
        _re.MULTILINE,
    )
    # MO contribution line: "      80 -> 83         0.50906" or "      80 <- 83        -0.10905"
    MO_RE = _re.compile(r"^\s{4,}(\d+)\s+(?:->|<-)\s+(\d+)\s+([-\d.]+)\s*$", _re.MULTILINE)

    # ── Transition dipole table ─────────────────────────────────────────
    # "Ground to excited state transition electric dipole moments (Au):"
    # " state  X  Y  Z  Dip. S.  Osc."
    # "   1   -0.2414  -0.0000  0.0000  0.0583  0.0032"
    DIPM_RE = _re.compile(
        r"Ground to excited state transition electric dipole moments \(Au\):"
        r".+?state\s+X\s+Y\s+Z\s+Dip\.\s*S\.\s+Osc\.\s*\n"
        r"((?:\s+\d+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\s*\n)+)",
        _re.DOTALL,
    )
    DIPROW_RE = _re.compile(
        r"^\s+(\d+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)",
        _re.MULTILINE,
    )

    # ── HOMO / LUMO from "Alpha  occ. eigenvalues" block ───────────────
    HOMO_EV, LUMO_EV = float("nan"), float("nan")
    occ_block  = _re.findall(r"Alpha  occ\. eigenvalues -- ([\d\s.E+-]+)", text)
    virt_block = _re.findall(r"Alpha virt\. eigenvalues -- ([\d\s.E+-]+)", text)
    if occ_block:
        vals = [float(v) * 27.211386 for v in occ_block[-1].split()]
        HOMO_EV = vals[-1] if vals else float("nan")
    if virt_block:
        vals = [float(v) * 27.211386 for v in virt_block[0].split()]
        LUMO_EV = vals[0] if vals else float("nan")
    gap_eV = (LUMO_EV - HOMO_EV) if _math.isfinite(HOMO_EV) and _math.isfinite(LUMO_EV) else float("nan")

    # ── Collect dipoles from table ──────────────────────────────────────
    dip_table: dict[int, _Tuple[float, float, float]] = {}
    m = DIPM_RE.search(text)
    if m:
        for row in DIPROW_RE.finditer(m.group(1)):
            st = int(row.group(1))
            # Dip.S. = |μ|² in au; use sqrt for magnitude then convert
            # Store raw X,Y,Z in au directly
            dip_table[st] = (float(row.group(2)), float(row.group(3)), float(row.group(4)))

    # ── Collect MO contributions grouped by state ───────────────────────
    # Split text into per-state chunks using the "Excited State N:" boundary
    chunks: list[tuple[int, str]] = []
    positions = [(m.start(), int(m.group(1))) for m in ES_RE.finditer(text)]
    for idx, (pos, snum) in enumerate(positions):
        end = positions[idx + 1][0] if idx + 1 < len(positions) else len(text)
        chunks.append((snum, text[pos:end]))

    # ── Build TDState list ──────────────────────────────────────────────
    states: _List[TDState] = []
    for es_m in ES_RE.finditer(text):
        snum  = int(es_m.group(1))
        sym   = es_m.group(2)
        E_eV  = float(es_m.group(3))
        f_osc = float(es_m.group(4))

        # dipole
        dip = dip_table.get(snum, (float("nan"), float("nan"), float("nan")))
        mu_D = (_math.sqrt(dip[0]**2 + dip[1]**2 + dip[2]**2) * _AU_TO_DEBYE
                if all(_math.isfinite(v) for v in dip) else float("nan"))

        # MO contributions — scan the chunk for this state
        chunk = ""
        for (n, c) in chunks:
            if n == snum:
                chunk = c
                break
        dom_occ = dom_virt = -1; dom_coeff = 0.0
        for mo_m in MO_RE.finditer(chunk):
            c = float(mo_m.group(3))
            if abs(c) > abs(dom_coeff):
                dom_coeff = c; dom_occ = int(mo_m.group(1)); dom_virt = int(mo_m.group(2))

        states.append(TDState(
            mol_id=mol_id, state=snum,
            E_eV=E_eV, f_osc=f_osc,
            mu_ge_x_au=dip[0], mu_ge_y_au=dip[1], mu_ge_z_au=dip[2],
            mu_ge_D=mu_D, sym=sym,
            dominant_occ=dom_occ, dominant_virt=dom_virt, dominant_coeff=dom_coeff,
            homo_eV=HOMO_EV, lumo_eV=LUMO_EV, gap_eV=gap_eV,
            source="log_regex",
        ))
    return states


# ---------------------------------------------------------------------------
# fchk reader  (preferred when available; adds Δμ)
# ---------------------------------------------------------------------------

def parse_td_fchk(fchk_path: _Path, mol_id: str = "") -> _List[TDState]:
    """Parse a Gaussian TDDFT formatted checkpoint (.fchk) file.

    Uses cclib for clean extraction.  Falls back to direct fchk line parsing.

    Extra quantities available from fchk vs log:
      • Exact HOMO/LUMO orbital eigenvalues (Alpha Orbital Energies section)
      • Δμ = μ_ee − μ_gg  when the run included Density=Current
        (readable from the ETran state values block, layout per state:
         E_exc(au), f, <S²>, μ_ge_x, μ_ge_y, μ_ge_z,
         vel_x, vel_y, vel_z, mag_x, mag_y, mag_z  + optional Δμ block)
    """
    fchk_path = _Path(fchk_path)
    if not fchk_path.exists():
        return []

    # ── cclib path ──────────────────────────────────────────────────────
    try:
        import cclib as _cclib
        import numpy as _np

        data = _cclib.io.ccread(str(fchk_path))
        if data is None or not hasattr(data, "etenergies"):
            raise ValueError("cclib: no TD data in fchk")

        homo_idx = int(data.homos[0]) if hasattr(data, "homos") else -1
        mo_eV    = data.moenergies[0] if hasattr(data, "moenergies") else []
        homo_eV  = float(mo_eV[homo_idx])     if homo_idx >= 0 and homo_idx < len(mo_eV) else float("nan")
        lumo_eV  = float(mo_eV[homo_idx + 1]) if homo_idx >= 0 and homo_idx + 1 < len(mo_eV) else float("nan")
        gap_eV   = (lumo_eV - homo_eV)        if _math.isfinite(homo_eV) and _math.isfinite(lumo_eV) else float("nan")

        # GS dipole for Δμ calculation
        gs_dip = _np.zeros(3)
        if hasattr(data, "moments") and len(data.moments) > 1:
            gs_dip = _np.asarray(data.moments[1], dtype=float)  # Debye

        # Excited-state dipole (Density=Current → moments[2] or etdips_excited)
        # cclib does not yet expose per-state permanent dipoles from fchk,
        # so we read the ETran block directly below.
        etran_delta_mu = _parse_etran_delta_mu(fchk_path)  # dict[state_idx] → Δμ (D) or NaN

        nst = len(data.etenergies)
        states: _List[TDState] = []
        for i in range(nst):
            E_eV = float(data.etenergies[i]) * _CM1_TO_EV
            f    = float(data.etoscs[i])
            dip  = _np.asarray(data.etdips[i], dtype=float) if hasattr(data, "etdips") else _np.zeros(3)
            mu_D = float(_np.linalg.norm(dip)) * _AU_TO_DEBYE
            sym  = data.etsyms[i] if hasattr(data, "etsyms") else ""

            dom_occ = dom_virt = -1; dom_coeff = 0.0
            if hasattr(data, "etsecs") and i < len(data.etsecs):
                for (occ, _), (virt, _), coeff in data.etsecs[i]:
                    if abs(coeff) > abs(dom_coeff):
                        dom_coeff = float(coeff); dom_occ = int(occ); dom_virt = int(virt)

            delta_mu = etran_delta_mu.get(i + 1, float("nan"))

            states.append(TDState(
                mol_id=mol_id, state=i + 1,
                E_eV=E_eV, f_osc=f,
                mu_ge_x_au=float(dip[0]), mu_ge_y_au=float(dip[1]), mu_ge_z_au=float(dip[2]),
                mu_ge_D=mu_D, sym=sym,
                dominant_occ=dom_occ, dominant_virt=dom_virt, dominant_coeff=dom_coeff,
                delta_mu_D=delta_mu,
                homo_eV=homo_eV, lumo_eV=lumo_eV, gap_eV=gap_eV,
                source="fchk_cclib",
            ))
        return states

    except Exception:
        pass  # fall through to direct fchk parser

    return _parse_td_fchk_direct(fchk_path, mol_id)


def _parse_etran_delta_mu(fchk_path: _Path) -> dict:
    """Extract per-state Δμ from the ETran section of a fchk file.

    The ETran state values array encodes, per state (18 values in G16):
      [E_exc(au), f, <S²>, μ_ge_x, μ_ge_y, μ_ge_z,
       vel_x, vel_y, vel_z, mag_x, mag_y, mag_z,
       quad_xx, quad_yy, quad_zz, quad_xy, quad_xz, quad_yz]
    When Density=Current is present, additional blocks store the excited-state
    density; the permanent dipole difference is then stored separately in the
    "ETran scalars" / "Excited State Dipole Moments" section.
    """
    result = {}
    try:
        text = fchk_path.read_text(errors="replace")

        # Look for "Excited State Dipole Moments" section (written when Density=Current)
        # Format: "Excited State Dipole Moments     R   N\n  x1 y1 z1 x2 y2 z2 ..."
        ESDIP_RE = _re.compile(
            r"Excited State Dipole Moments\s+R\s+(\d+)\n([\s\d.E+\-]+?)(?=\n[A-Z]|\Z)",
            _re.DOTALL,
        )
        m = ESDIP_RE.search(text)
        if m:
            vals = [float(v) for v in m.group(2).split()]
            # vals is flat: [x1, y1, z1, x2, y2, z2, ...]  in Debye (au × 2.5418)
            nst = len(vals) // 3
            # GS dipole for subtraction — read from "Dipole Moment" section
            gs = _re.search(r"Dipole Moment\s+R\s+3\n\s*([-\d.E+]+)\s+([-\d.E+]+)\s+([-\d.E+]+)", text)
            gsx = gsy = gsz = 0.0
            if gs:
                gsx, gsy, gsz = float(gs.group(1)), float(gs.group(2)), float(gs.group(3))
                # fchk dipole is in Debye already
            for i in range(nst):
                ex_x = vals[3*i]   - gsx
                ex_y = vals[3*i+1] - gsy
                ex_z = vals[3*i+2] - gsz
                # Convert to magnitude Δμ in Debye
                # Note: fchk stores dipoles in atomic units in some G16 versions
                # and in Debye in others — we apply the AU→D factor if values are small
                mag = _math.sqrt(ex_x**2 + ex_y**2 + ex_z**2)
                # Heuristic: if |Δμ| < 0.1, assume au and convert
                if mag < 0.1 and mag > 1e-8:
                    mag *= _AU_TO_DEBYE
                result[i + 1] = mag
    except Exception:
        pass
    return result


def _parse_td_fchk_direct(fchk_path: _Path, mol_id: str) -> _List[TDState]:
    """Direct fchk parser without cclib — reads ETran state values block."""
    try:
        text = fchk_path.read_text(errors="replace")
        import numpy as _np

        # Read ETran state values (flat float array, 18 values per state in G16)
        ETRAN_RE = _re.compile(
            r"ETran state values\s+R\s+(\d+)\n([\s\d.E+\-]+?)(?=\n[A-Z]|\Z)",
            _re.DOTALL,
        )
        m = ETRAN_RE.search(text)
        if not m:
            return []

        vals = _np.array([float(v) for v in m.group(2).split()])
        nvals_per_state = 18   # standard G16 layout
        nst = len(vals) // nvals_per_state

        # HOMO/LUMO from Alpha Orbital Energies
        ORB_RE = _re.compile(r"Alpha Orbital Energies\s+R\s+(\d+)\n([\s\d.E+\-]+?)(?=\n[A-Z]|\Z)", _re.DOTALL)
        HOMO_RE = _re.compile(r"Number of alpha electrons\s+I\s+(\d+)")
        homo_eV = lumo_eV = float("nan")
        om = ORB_RE.search(text); hm = HOMO_RE.search(text)
        if om and hm:
            orbs_au = [float(v) for v in om.group(2).split()]
            homo_idx = int(hm.group(1)) - 1   # 0-based
            if 0 <= homo_idx < len(orbs_au):
                homo_eV = orbs_au[homo_idx] * 27.211386
            if homo_idx + 1 < len(orbs_au):
                lumo_eV = orbs_au[homo_idx + 1] * 27.211386
        gap_eV = (lumo_eV - homo_eV) if _math.isfinite(homo_eV) and _math.isfinite(lumo_eV) else float("nan")

        delta_mus = _parse_etran_delta_mu(fchk_path)

        states = []
        for i in range(nst):
            base  = i * nvals_per_state
            E_exc = float(vals[base + 0]) * 27.211386   # au → eV
            f     = float(vals[base + 1])
            # length gauge transition dipoles at positions 3,4,5 (au)
            dx, dy, dz = float(vals[base+3]), float(vals[base+4]), float(vals[base+5])
            mu_D  = _math.sqrt(dx**2 + dy**2 + dz**2) * _AU_TO_DEBYE

            states.append(TDState(
                mol_id=mol_id, state=i + 1,
                E_eV=E_exc, f_osc=f,
                mu_ge_x_au=dx, mu_ge_y_au=dy, mu_ge_z_au=dz,
                mu_ge_D=mu_D,
                delta_mu_D=delta_mus.get(i + 1, float("nan")),
                homo_eV=homo_eV, lumo_eV=lumo_eV, gap_eV=gap_eV,
                source="fchk_direct",
            ))
        return states
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Per-molecule TD processing  (called from process_system)
# ---------------------------------------------------------------------------

STAGE_TD_LOG  = "logs/stage_td.log"
STAGE_TD_FCHK = "../chk/{mol_name}.fchk"


def process_td_stage(mol_dir: _Path) -> _List[TDState]:
    """Find and parse the TDDFT output for a molecule directory.

    Search order:
    1. stage_td/  fchk  (most complete — has Δμ if Density=Current)
    2. stage_td/  log   (cclib → regex fallback)
    3. Any *.fchk in mol_dir/chk/ that has TD data

    Returns list of TDState for all excited states, or [] if TD not run.
    """
    td_dir = mol_dir / STAGE_TD
    if not td_dir.is_dir():
        return []

    mol_id = mol_dir.name

    # fchk lives in mol_dir/chk/<mol_name>.fchk
    fchk = mol_dir / "chk" / f"{mol_id}.fchk"
    if not fchk.exists():
        # also accept *.fchk
        candidates = list((mol_dir / "chk").glob("*.fchk"))
        fchk = candidates[0] if candidates else _Path("__nonexistent__")

    # log lives in stage_td/logs/stage_td.log
    log = td_dir / "logs" / "stage_td.log"
    if not log.exists():
        # also accept *.log directly in stage_td/
        cands = list(td_dir.glob("*.log"))
        log = cands[0] if cands else _Path("__nonexistent__")

    # prefer fchk (richer), fall back to log
    states: _List[TDState] = []
    if fchk.exists():
        states = parse_td_fchk(fchk, mol_id)
    if not states and log.exists():
        states = parse_td_log(log, mol_id)

    return states


# ---------------------------------------------------------------------------
# Write TD summary CSV
# ---------------------------------------------------------------------------

def write_td_csv(all_states: _List[TDState], out_csv: _Path) -> None:
    """Write all TD states to a CSV file.

    Columns: mol_id, state, E_eV, f_osc,
             mu_ge_x_au, mu_ge_y_au, mu_ge_z_au, mu_ge_D,
             sym, dominant_occ, dominant_virt, dominant_coeff,
             delta_mu_D, homo_eV, lumo_eV, gap_eV, source
    """
    import csv as _csv
    if not all_states:
        out_csv.write_text("")
        return
    fields = list(_asdict(all_states[0]).keys())
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = _csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for st in all_states:
            w.writerow(_asdict(st))
    print(f"[TD] wrote {len(all_states)} state rows → {out_csv}")


def main():
    ap = argparse.ArgumentParser(description="Gaussian workflow post-processing collector.")
    ap.add_argument("--root", type=str, default="wf_gaussian", help="Workflow output root.")
    ap.add_argument("--csv", type=str, default="gaussian_summary.csv", help="Output CSV filename.")
    ap.add_argument("--json", type=str, default="gaussian_summary.json", help="Output JSON filename.")
    ap.add_argument("--dat", type=str, default="gaussian_summary.dat", help="Output DAT filename.")
    ap.add_argument("--require-sp", action="store_true",
                    help="Keep only systems where neutral+anion+cation SP stages finished.")
    ap.add_argument("--parallel", type=int, default=max(1, min(8, (os.cpu_count() or 4))),
                    help="Number of parallel workers to parse systems (default: min(8, CPU count)).")
    ap.add_argument("--no-progress", action="store_true",
                    help="Disable progress bar even if tqdm is available.")
    ap.add_argument('--formchk', action='store_true',
                    help='Before XYZ export, run formchk for selected systems when .fchk is missing or older than .chk.')
    ap.add_argument('--formchk-force', action='store_true',
                    help='With --formchk, overwrite existing .fchk files even if they are newer than .chk.')
    ap.add_argument('--formchk-exec', type=str, default='formchk',
                    help='Gaussian formchk executable name/path (default: formchk).')
    ap.add_argument('--extract-xyz', type=str, default=None,
                    help='If set, export selected optimized XYZ geometries into this folder.')
    ap.add_argument('--extract-all', action='store_true',
                    help='With --extract-xyz, export every parsed system.')
    ap.add_argument('--extract-ids', nargs='+', default=None,
                    help='One or more system IDs to export as XYZ (exact names as in summary).')
    ap.add_argument('--extract-ids-file', type=str, default=None,
                    help='Text file with system IDs to export (one per line).')
    ap.add_argument('--extract-top-n-dipole', type=int, default=None,
                    help='Export the top N systems with largest dipole_tot_D as XYZ.')
    ap.add_argument('--extract-geometry-source', choices=['auto', 'fchk', 'log'], default='auto',
                    help='Geometry source for XYZ export: prefer .fchk in auto mode, else Gaussian log.')
    ap.add_argument('--extract-orientation-block', choices=['standard', 'input'], default='standard',
                    help='When reading logs, prefer Gaussian Standard or Input orientation.')
    ap.add_argument('--extract-align', choices=['none', 'center', 'shine'], default='none',
                    help='Post-extraction recenter/alignment before writing XYZ.')
    ap.add_argument('--extract-force-inertia', action='store_true',
                    help='With --extract-align shine, skip symmetry detection and align by the inertia tensor.')
    ap.add_argument('--extract-force-inplane-inertia', action='store_true',
                    help='With --extract-align shine, fit the plane first and align the in-plane inertia axis to +X.')
    ap.add_argument('--extract-plane-threshold', type=float, default=0.01,
                    help='Planarity RMS threshold in Angstrom for --extract-align shine.')
    ap.add_argument('--extract-include-h-in-plane-fit', action='store_true',
                    help='Include H atoms when fitting the molecular plane for --extract-align shine.')
    ap.add_argument('--extract-no-symmetry', action='store_true',
                    help='Disable symmetry-based in-plane alignment for --extract-align shine.')
    ap.add_argument('--extract-symmetry-order', type=int, default=0,
                    help='Force C_N in-plane symmetry order for --extract-align shine (0=auto).')
    ap.add_argument('--extract-symmetry-threshold', type=float, default=0.15,
                    help='Angular structure-factor threshold for symmetry alignment.')
    ap.add_argument('--extract-symmetry-min-n', type=int, default=3,
                    help='Minimum C_N order used by automatic symmetry alignment.')
    ap.add_argument('--extract-symmetry-max-n', type=int, default=8,
                    help='Maximum C_N order tested by automatic symmetry alignment.')
    ap.add_argument('--extract-align-atoms', nargs='+', default=None,
                    help='Atom selection used as plane/axis reference for --extract-align shine, e.g. 1-20 or 1 2 3.')
    ap.add_argument('--extract-prefer-axis-atoms', type=str, default=None,
                    help='Fallback in-plane axis element for --extract-align shine, e.g. F or Br.')
    ap.add_argument('--extract-axis-indices', nargs=2, type=int, default=None,
                    help='Fallback in-plane axis atom pair for --extract-align shine.')
    ap.add_argument('--extract-zero-based', action='store_true',
                    help='Interpret --extract-axis-indices as zero-based.')
    args = ap.parse_args()

    root = Path(args.root).resolve()
    if not root.exists():
        raise SystemExit(f"[ERROR] root not found: {root}")

    records: List[Record] = []

    mol_dirs = [p for p in root.iterdir() if p.is_dir()]
    mol_dirs = sorted(mol_dirs)

    # Filter to directories that look like workflow systems
    def _is_system_dir(d: Path) -> bool:
        return any((d / s).is_dir() for s in [STAGE_OPT, STAGE_N, STAGE_A, STAGE_C])

    mol_dirs = [d for d in mol_dirs if _is_system_dir(d)]
    total = len(mol_dirs)

    use_tqdm = (tqdm is not None) and (not args.no_progress)

    if args.parallel <= 1:
        it = mol_dirs
        if use_tqdm:
            it = tqdm(it, total=total, desc="Parsing systems", unit="sys")
        for mol_dir in it:
            rec = process_system(mol_dir)
            if args.require_sp:
                if not (rec.sp_neutral_finished and rec.sp_anion_finished and rec.sp_cation_finished):
                    continue
            records.append(rec)
    else:
        # Parallel parsing (I/O bound): threads are usually best on shared filesystems
        with ThreadPoolExecutor(max_workers=int(args.parallel)) as ex:
            futs = [ex.submit(process_system, d) for d in mol_dirs]
            it = futs
            if use_tqdm:
                it = tqdm(as_completed(futs), total=total, desc=f"Parsing systems ({args.parallel}w)", unit="sys")
            else:
                it = as_completed(futs)
            for fut in it:
                rec = fut.result()
                if args.require_sp:
                    if not (rec.sp_neutral_finished and rec.sp_anion_finished and rec.sp_cation_finished):
                        continue
                records.append(rec)

    # Sort output by decreasing dipole strength (largest muTot first); NaNs/None at the end
    def _sort_key(r: Record):
        v = r.dipole_tot_D
        if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
            return (1, 0.0)
        return (0, -float(v))

    records.sort(key=_sort_key)

    out_csv = Path(args.csv).resolve()
    out_json = Path(args.json).resolve()
    out_dat = Path(args.dat).resolve()

    write_csv(records, out_csv)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps([asdict(r) for r in records], indent=2))
    write_dat_table(records, out_dat)


    # Optional XYZ export (optimized geometries)
    if getattr(args, "extract_xyz", None):
        if getattr(args, "formchk", False):
            stats = ensure_fchk_for_records(
                records,
                formchk_exec=str(getattr(args, "formchk_exec", "formchk")),
                force=bool(getattr(args, "formchk_force", False)),
                ids=getattr(args, "extract_ids", None),
                ids_file=getattr(args, "extract_ids_file", None),
                top_n_dipole=getattr(args, "extract_top_n_dipole", None),
                extract_all=bool(getattr(args, "extract_all", False)),
            )
            print(
                "[FCHK] created={created}  skipped={skipped}  missing_chk={missing_chk}".format(**stats)
            )
        outdir_xyz = Path(args.extract_xyz)
        n_written, n_missing = export_selected_xyz(
            records,
            outdir_xyz,
            ids=getattr(args, "extract_ids", None),
            ids_file=getattr(args, "extract_ids_file", None),
            top_n_dipole=getattr(args, "extract_top_n_dipole", None),
            extract_all=bool(getattr(args, "extract_all", False)),
            geometry_source=str(getattr(args, "extract_geometry_source", "auto")),
            orientation_block=str(getattr(args, "extract_orientation_block", "standard")),
            align_mode=str(getattr(args, "extract_align", "none")),
            force_inertia=bool(getattr(args, "extract_force_inertia", False)),
            force_inplane_inertia=bool(getattr(args, "extract_force_inplane_inertia", False)),
            plane_threshold=float(getattr(args, "extract_plane_threshold", 0.01)),
            include_h_in_plane_fit=bool(getattr(args, "extract_include_h_in_plane_fit", False)),
            no_symmetry=bool(getattr(args, "extract_no_symmetry", False)),
            symmetry_order=int(getattr(args, "extract_symmetry_order", 0)),
            symmetry_threshold=float(getattr(args, "extract_symmetry_threshold", 0.15)),
            symmetry_min_n=int(getattr(args, "extract_symmetry_min_n", 3)),
            symmetry_max_n=int(getattr(args, "extract_symmetry_max_n", 8)),
            align_indices=_parse_atom_selection(getattr(args, "extract_align_atoms", None)),
            prefer_axis_atoms=getattr(args, "extract_prefer_axis_atoms", None),
            axis_indices=tuple(getattr(args, "extract_axis_indices", None) or ()) or None,
            zero_based=bool(getattr(args, "extract_zero_based", False)),
        )
        print(f"[XYZ] wrote={n_written}  missing_or_unparsed={n_missing}  outdir={outdir_xyz}")
    print(f"[OK] Systems parsed: {len(records)}")
    print(f"[OK] CSV : {out_csv}")
    print(f"[OK] JSON: {out_json}")
    print(f"[OK] DAT : {out_dat}")

    # ── TDDFT post-processing (optional) ────────────────────────────────
    all_td_states = []
    for mol_dir in mol_dirs:
        if _is_system_dir(mol_dir):
            all_td_states.extend(process_td_stage(mol_dir))

    if all_td_states:
        td_csv = out_csv.parent / (out_csv.stem + "_td.csv")
        write_td_csv(all_td_states, td_csv)
        print(f"[OK] TD CSV: {td_csv}")
    else:
        print("[INFO] No TDDFT stage outputs found (stage_td/ directories). "
              "Enable stages.td=true in your config to run TDDFT.")


if __name__ == "__main__":
    main()
