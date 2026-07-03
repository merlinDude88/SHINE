#!/usr/bin/env python3
"""
wf_pp_pretty_fixed.py

Pretty post-processing for Octopus GS LayerPCM workflows.
This version fixes HOMO/LUMO parsing by using a more permissive Eigenvalues parser.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import yaml as _yaml
    _HAVE_YAML = True
except ImportError:
    _HAVE_YAML = False


def info(msg: str) -> None:
    print(f"[INFO] {msg}", flush=True)


def warn(msg: str) -> None:
    print(f"[WARN] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Tilt-axis resolution from cfg YAML
# ---------------------------------------------------------------------------

def _read_xyz_atoms(xyz_path: Path) -> List[Tuple[str, float, float, float]]:
    """Return list of (symbol, x, y, z) from a .xyz file (1-based by position)."""
    lines = xyz_path.read_text(errors="replace").splitlines()
    if len(lines) < 3:
        raise ValueError(f"XYZ file too short: {xyz_path}")
    n = int(lines[0].strip())
    atoms = []
    for line in lines[2:2 + n]:
        toks = line.split()
        if len(toks) >= 4:
            atoms.append((toks[0], float(toks[1]), float(toks[2]), float(toks[3])))
    if len(atoms) != n:
        raise ValueError(f"XYZ {xyz_path}: expected {n} atoms, got {len(atoms)}")
    return atoms


def resolve_tilt_axis_from_cfg(cfg_path: Path, input_dir: Path) -> Optional[Dict]:
    """
    Read the YAML config and resolve the tilt axis to a normalised (nx,ny,nz) vector
    plus a human-readable spec string.

    Returns a dict:
      {
        "spec":  "y" | "0.123,0.456,0.789" | "atoms:5,12",
        "vec":   [nx, ny, nz],            # normalised floats
        "source": "cardinal" | "custom" | "atoms",
      }
    or None if cfg cannot be read / pcm not enabled.
    """
    if not _HAVE_YAML:
        warn("PyYAML not installed — cannot read cfg for tilt axis (pip install pyyaml).")
        return None
    if not cfg_path.is_file():
        warn(f"Config file not found: {cfg_path}")
        return None

    try:
        with cfg_path.open("r", encoding="utf-8") as f:
            raw = _yaml.safe_load(f)
    except Exception as e:
        warn(f"Cannot parse config {cfg_path}: {e}")
        return None

    pcm_block = raw.get("pcm", {}) or {}
    layerpcm_enabled = bool(pcm_block.get("layerpcm_enabled", False))
    pcm_enabled = bool(pcm_block.get("enabled", False))
    if not (pcm_enabled or layerpcm_enabled):
        # gas-phase run — no tilt axis
        return None

    orient = pcm_block.get("orientation", {}) or {}
    rotation_axis = str(orient.get("rotation_axis", "x")).strip().lower()

    _CARDINAL = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
    if rotation_axis in _CARDINAL:
        v = _CARDINAL[rotation_axis]
        return {"spec": rotation_axis, "vec": list(v), "source": "cardinal"}

    if rotation_axis == "custom":
        ca = orient.get("custom_axis", None)
        if not (isinstance(ca, list) and len(ca) == 3):
            warn("cfg: rotation_axis=custom but custom_axis is missing/invalid.")
            return None
        nx, ny, nz = float(ca[0]), float(ca[1]), float(ca[2])
        norm = math.sqrt(nx**2 + ny**2 + nz**2)
        if norm < 1e-10:
            warn("cfg: custom_axis has zero length.")
            return None
        v = [nx / norm, ny / norm, nz / norm]
        spec = f"{v[0]:.6g},{v[1]:.6g},{v[2]:.6g}"
        return {"spec": spec, "vec": v, "source": "custom"}

    if rotation_axis == "vector_from_atoms":
        af = orient.get("axis_from_atoms", None)
        if not (isinstance(af, dict) and "i" in af and "j" in af):
            warn("cfg: rotation_axis=vector_from_atoms but axis_from_atoms is missing/invalid.")
            return None
        i_idx, j_idx = int(af["i"]), int(af["j"])

        # Find the first XYZ file in input_dir
        xyz_files = sorted(input_dir.glob("*.xyz"))
        if not xyz_files:
            warn(f"cfg: rotation_axis=vector_from_atoms but no .xyz in {input_dir}")
            return None
        xyz_path = xyz_files[0]
        info(f"Resolving tilt axis from atoms {i_idx}→{j_idx} using {xyz_path.name}")
        try:
            atoms = _read_xyz_atoms(xyz_path)
        except Exception as e:
            warn(f"Cannot read XYZ {xyz_path}: {e}")
            return None

        n = len(atoms)
        if i_idx < 1 or i_idx > n or j_idx < 1 or j_idx > n:
            warn(f"axis_from_atoms indices ({i_idx},{j_idx}) out of range (1..{n}).")
            return None

        _, xi, yi, zi = atoms[i_idx - 1]
        _, xj, yj, zj = atoms[j_idx - 1]
        dx, dy, dz = xj - xi, yj - yi, zj - zi
        norm = math.sqrt(dx**2 + dy**2 + dz**2)
        if norm < 1e-10:
            warn(f"axis_from_atoms: atoms {i_idx} and {j_idx} are at the same position.")
            return None
        v = [dx / norm, dy / norm, dz / norm]
        info(f"  → axis vector: ({v[0]:.4f}, {v[1]:.4f}, {v[2]:.4f})")
        return {
            "spec": f"atoms:{i_idx},{j_idx}",
            "vec": v,
            "source": "atoms",
            "xyz_used": str(xyz_path),
        }

    warn(f"cfg: unrecognised rotation_axis value '{rotation_axis}'.")
    return None


def find_info_files(root: Path) -> List[Path]:
    return sorted([p for p in root.rglob("static/info") if p.is_file()])


def infer_tilt_deg(path: Path) -> Optional[float]:
    for part in path.parts:
        m = re.fullmatch(r"tilt_([+-]?\d+(?:\.\d+)?)", part)
        if m:
            return float(m.group(1))
    return None


def infer_molecule(path: Path) -> str:
    parts = path.parts
    for i, part in enumerate(parts):
        if part == "gs" and i > 0:
            return parts[i - 1]
        if re.fullmatch(r"tilt_([+-]?\d+(?:\.\d+)?)", part) and i > 0:
            return parts[i - 1]
    return path.parents[3].name if len(path.parents) >= 4 else path.parent.name


def sanitize_energy_key(label: str) -> str:
    s = label.strip()
    s = s.replace("-", "_").replace("/", "_")
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^A-Za-z0-9_]", "", s)
    return f"energy_{s}_eV"


ENERGY_HEADER_RE = re.compile(r"^\s*Energy\s*\[eV\]\s*:\s*$", re.IGNORECASE)
EIG_HEADER_RE = re.compile(r"^\s*Eigenvalues\s*\[eV\]\s*$", re.IGNORECASE)
DIPOLE_HEADER_RE = re.compile(r"^\s*Dipole:\s*\[A\]\s*\[Debye\]\s*$", re.IGNORECASE)
ENERGY_LINE_RE = re.compile(r"^\s*([A-Za-z0-9_\- /]+?)\s*=\s*([+-]?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?)\s*$")
DIPOLE_LINE_RE = re.compile(
    r"^\s*<([xyz])>\s*=\s*([+-]?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?)\s+([+-]?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?)\s*$",
    re.IGNORECASE,
)
SCF_IT_RE = re.compile(r"SCF\s+converged\s+in\s+(\d+)\s+iterations", re.IGNORECASE)
NOT_FULLY_CONV_RE = re.compile(r"Some\s+of\s+the\s+states\s+are\s+not\s+fully\s+converged", re.IGNORECASE)


def parse_energy_section(lines: List[str], start_idx: int) -> Tuple[Dict[str, float], int]:
    energies: Dict[str, float] = {}
    i = start_idx + 1
    while i < len(lines):
        line = lines[i].rstrip("\n")
        if not line.strip():
            break
        if set(line.strip()) <= {"-"}:
            i += 1
            continue
        m = ENERGY_LINE_RE.match(line)
        if m:
            energies[m.group(1).strip()] = float(m.group(2))
            i += 1
            continue
        if re.match(r"^\S", line):
            break
        i += 1
    return energies, i


def parse_eigen_section(lines: List[str], start_idx: int) -> Tuple[List[Dict[str, float]], int]:
    """
    Robust parser for:
      #st  Spin   Eigenvalue      Occupation
         1   up    -6.123456       1.000000
    but tolerant to different spin labels / spacing.
    """
    states: List[Dict[str, float]] = []
    i = start_idx + 1

    # move to header line containing state/eigenvalue/occupation labels
    while i < len(lines):
        line = lines[i]
        if "#st" in line and "Eigenvalue" in line and "Occupation" in line:
            i += 1
            break
        i += 1

    while i < len(lines):
        raw = lines[i].rstrip("\n")
        if not raw.strip():
            break

        toks = raw.split()

        # Expect at least 4 tokens: state, spin, eigenvalue, occupation
        if len(toks) >= 4:
            try:
                st = int(toks[0])
                spin = toks[1]
                eig = float(toks[2])
                occ = float(toks[3])
                states.append(
                    {
                        "state": st,
                        "spin": spin,
                        "eigenvalue_eV": eig,
                        "occupation": occ,
                    }
                )
                i += 1
                continue
            except Exception:
                pass

        # stop if a new section likely begins (but never stall on the column header)
        if re.match(r"^\S", raw) and "#st" not in raw:
            break
        # always advance to avoid infinite loop on unparseable lines
        i += 1

    return states, i


def parse_dipole_section(lines: List[str], start_idx: int) -> Tuple[Dict[str, float], int]:
    dip: Dict[str, float] = {}
    i = start_idx + 1
    while i < len(lines):
        line = lines[i].rstrip("\n")
        if not line.strip():
            break
        m = DIPOLE_LINE_RE.match(line)
        if m:
            comp = m.group(1).lower()
            dip[f"dipole_{comp}_A"] = float(m.group(2))
            dip[f"dipole_{comp}_D"] = float(m.group(3))
            i += 1
            continue
        if re.match(r"^\S", line):
            break
        i += 1
    return dip, i


def parse_info_file(path: Path) -> Dict[str, object]:
    text = path.read_text(errors="replace")
    lines = text.splitlines()

    energies: Dict[str, float] = {}
    eigs: List[Dict[str, float]] = []
    dipole: Dict[str, float] = {}
    scf_iterations: Optional[int] = None
    states_not_fully_converged = False

    i = 0
    while i < len(lines):
        line = lines[i]

        if ENERGY_HEADER_RE.match(line):
            parsed, i = parse_energy_section(lines, i)
            energies.update(parsed)
            continue

        if EIG_HEADER_RE.match(line):
            parsed, i = parse_eigen_section(lines, i)
            eigs = parsed
            continue

        if DIPOLE_HEADER_RE.match(line):
            parsed, i = parse_dipole_section(lines, i)
            dipole.update(parsed)
            continue

        m = SCF_IT_RE.search(line)
        if m:
            scf_iterations = int(m.group(1))

        if NOT_FULLY_CONV_RE.search(line):
            states_not_fully_converged = True

        i += 1

    occ_states = [s for s in eigs if s["occupation"] > 1e-12]
    virt_states = [s for s in eigs if abs(s["occupation"]) <= 1e-12]

    homo = max((s["eigenvalue_eV"] for s in occ_states), default=None)
    lumo = min((s["eigenvalue_eV"] for s in virt_states), default=None)
    gap = None if homo is None or lumo is None else (lumo - homo)

    row: Dict[str, object] = {
        "molecule": infer_molecule(path),
        "tilt_deg": infer_tilt_deg(path),
        "run_dir": str(path.parents[1]),
        "info_file": str(path),
        "homo_eV": homo,
        "lumo_eV": lumo,
        "gap_eV": gap,
        "scf_iterations": scf_iterations,
        "states_not_fully_converged": states_not_fully_converged,
        "n_states_parsed": len(eigs),
    }

    for label, value in energies.items():
        row[sanitize_energy_key(label)] = value

    row.update(dipole)

    dx = row.get("dipole_x_D")
    dy = row.get("dipole_y_D")
    dz = row.get("dipole_z_D")
    if dx is not None and dy is not None and dz is not None:
        row["dipole_tot_D"] = math.sqrt(dx * dx + dy * dy + dz * dz)

    return row


def collect_rows(root: Path) -> List[Dict[str, object]]:
    info_files = find_info_files(root)
    total = len(info_files)
    if total == 0:
        return []
    info(f"Found {total} static/info files under {root}")
    rows: List[Dict[str, object]] = []
    for idx, info_file in enumerate(info_files, start=1):
        pct = int(100 * idx / total)
        # Show molecule/tilt label for context
        label = "/".join(info_file.parts[-4:-1])
        print(f"\r[{pct:3d}%] ({idx}/{total}) {label:<60}", end="", flush=True)
        try:
            rows.append(parse_info_file(info_file))
        except Exception as e:
            warn(f"\nfailed to parse {info_file}: {e}")
    print()  # newline after progress line
    rows.sort(key=lambda r: (str(r.get("molecule", "")), float(-1 if r.get("tilt_deg") is None else r.get("tilt_deg"))))
    return rows


def write_csv(rows: List[Dict[str, object]], out_csv: Path,
              metadata: Optional[Dict] = None) -> None:
    preferred = [
        "molecule", "tilt_deg",
        "homo_eV", "lumo_eV", "gap_eV",
        "dipole_x_D", "dipole_y_D", "dipole_z_D", "dipole_tot_D",
        "energy_Total_eV", "energy_Free_eV",
        "energy_E_e_solvent_eV", "energy_E_n_solvent_eV", "energy_E_M_solvent_eV",
        "scf_iterations", "states_not_fully_converged", "n_states_parsed",
        "run_dir", "info_file",
    ]
    all_keys = set()
    for r in rows:
        all_keys.update(r.keys())
    energy_keys = sorted(k for k in all_keys if k.startswith("energy_") and k not in preferred)
    other_keys = sorted(k for k in all_keys if k not in set(preferred) | set(energy_keys))
    fieldnames = [k for k in preferred if k in all_keys] + energy_keys + other_keys

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        # Write metadata as comment lines before the CSV header
        if metadata:
            if "tilt_axis_vec" in metadata:
                v = metadata["tilt_axis_vec"]
                f.write(f"# tilt_axis_vec: {v[0]:.8g},{v[1]:.8g},{v[2]:.8g}\n")
            if "tilt_axis_spec" in metadata:
                f.write(f"# tilt_axis_spec: {metadata['tilt_axis_spec']}\n")
            if "tilt_axis_source" in metadata:
                f.write(f"# tilt_axis_source: {metadata['tilt_axis_source']}\n")
            if "tilt_axis_xyz" in metadata:
                f.write(f"# tilt_axis_xyz: {metadata['tilt_axis_xyz']}\n")
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_dat(rows: List[Dict[str, object]], out_dat: Path,
              metadata: Optional[Dict] = None) -> None:
    header = [
        ("molecule", 68, None),
        ("tilt", 6, 0),
        ("HOMO", 10, 4),
        ("LUMO", 10, 4),
        ("gap", 10, 4),
        ("muX", 10, 4),
        ("muY", 10, 4),
        ("muZ", 10, 4),
        ("muTot", 10, 4),
        ("Etot", 14, 6),
        ("Free", 14, 6),
        ("E_e-solv", 12, 6),
        ("E_n-solv", 12, 6),
        ("E_M-solv", 12, 6),
        ("SCF_it", 8, 0),
        ("warn", 6, None),
    ]

    lines: List[str] = []
    lines.append("# Octopus GS LayerPCM summary")
    lines.append("# HOMO = highest eigenvalue with occupation > 0")
    lines.append("# LUMO = lowest eigenvalue with occupation = 0")
    lines.append("# Dipoles in Debye")
    lines.append("# Sorted by molecule, then by tilt")
    if metadata:
        if "tilt_axis_vec" in metadata:
            v = metadata["tilt_axis_vec"]
            lines.append(f"# tilt_axis_vec: {v[0]:.8g},{v[1]:.8g},{v[2]:.8g}")
        if "tilt_axis_spec" in metadata:
            lines.append(f"# tilt_axis_spec: {metadata['tilt_axis_spec']}")
        if "tilt_axis_source" in metadata:
            lines.append(f"# tilt_axis_source: {metadata['tilt_axis_source']}")
        if "tilt_axis_xyz" in metadata:
            lines.append(f"# tilt_axis_xyz: {metadata['tilt_axis_xyz']}")
    lines.append("#")
    total_width = sum(w for _, w, _ in header) + len(header) - 1
    lines.append("#" + "-" * total_width)
    lines.append("#" + " ".join(
        f"{name:<{width}s}" if name == "molecule" else f"{name:>{width}s}"
        for name, width, _ in header
    ))
    lines.append("#" + "-" * total_width)

    for r in rows:
        vals = [
            r.get("molecule"),
            r.get("tilt_deg"),
            r.get("homo_eV"),
            r.get("lumo_eV"),
            r.get("gap_eV"),
            r.get("dipole_x_D"),
            r.get("dipole_y_D"),
            r.get("dipole_z_D"),
            r.get("dipole_tot_D"),
            r.get("energy_Total_eV"),
            r.get("energy_Free_eV"),
            r.get("energy_E_e_solvent_eV"),
            r.get("energy_E_n_solvent_eV"),
            r.get("energy_E_M_solvent_eV"),
            r.get("scf_iterations"),
            "yes" if r.get("states_not_fully_converged") else "no",
        ]
        parts = []
        for val, (name, width, prec) in zip(vals, header):
            if prec is None:
                if name == "molecule":
                    s = str(val) if val is not None else "-"
                    parts.append(f"{s:<{width}s}")
                else:
                    s = str(val) if val is not None else "-"
                    parts.append(f"{s:>{width}s}")
            else:
                if val is None:
                    parts.append(f"{'-':>{width}s}")
                elif prec == 0:
                    parts.append(f"{float(val):>{width}.0f}")
                else:
                    parts.append(f"{float(val):>{width}.{prec}f}")
        lines.append(" " + " ".join(parts))

    out_dat.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_json(rows: List[Dict[str, object]], out_json: Path,
               metadata: Optional[Dict] = None) -> None:
    payload: Dict = {"rows": rows}
    if metadata:
        payload["metadata"] = metadata
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)




# ===========================================================================
# Casida TDDFT parser — injected into oct_wfpp.py
# ===========================================================================
#
# Reads Octopus Casida output from casida/ subdirectories.
#
# File formats (confirmed from real output):
#
#   casida/casida
#     Header: "   E [eV]   <x> [A]   <y> [A]   <z> [A]   <f>"
#     Data:   " idx  E_eV  mu_x_A  mu_y_A  mu_z_A  f_osc"
#     Units: E in eV, dipoles in e·Å, f dimensionless
#
#   casida/casida_excitations/NNNNN  (one per state)
#     Header lines:
#       # Energy [eV] =  2.33088E+00
#       # <x> [A] =  2.27551E-02
#       # <y> [A] =  9.62605E-03
#       # <z> [A] = -7.36358E-06
#     Data: "occ_idx  virt_idx  spin_idx  coefficient"
#
# Output CSV: octopus_gs_summary_td.csv
#   molecule, tilt_deg, state, E_eV, f_osc,
#   mu_ge_x_A, mu_ge_y_A, mu_ge_z_A, mu_ge_D,
#   dominant_occ, dominant_virt, dominant_coeff
# ===========================================================================

import math as _c_math
import re as _c_re
import csv as _c_csv
from pathlib import Path as _C_Path
from typing import List as _C_List, Dict as _C_Dict, Optional as _C_Optional

_DEBYE_PER_E_ANG = 4.80320427   # e·Å → Debye


class CasidaState:
    __slots__ = (
        "molecule", "tilt_deg", "state",
        "E_eV", "f_osc",
        "mu_ge_x_A", "mu_ge_y_A", "mu_ge_z_A", "mu_ge_D",
        "dominant_occ", "dominant_virt", "dominant_coeff",
    )

    def __init__(self):
        self.molecule       = ""
        self.tilt_deg       = float("nan")
        self.state          = 0
        self.E_eV           = float("nan")
        self.f_osc          = float("nan")
        self.mu_ge_x_A      = float("nan")
        self.mu_ge_y_A      = float("nan")
        self.mu_ge_z_A      = float("nan")
        self.mu_ge_D        = float("nan")
        self.dominant_occ   = -1
        self.dominant_virt  = -1
        self.dominant_coeff = float("nan")

    def as_dict(self):
        return {s: getattr(self, s) for s in self.__slots__}


_CASIDA_DATA_RE = _c_re.compile(
    r"^\s{0,8}(\d+)\s+([-\d.E+]+)\s+([-\d.E+]+)\s+([-\d.E+]+)\s+([-\d.E+]+)\s+([-\d.E+]+)\s*$"
)

def _parse_casida_file(casida_file):
    if not casida_file.exists():
        return []
    rows = []
    for line in casida_file.read_text(errors="replace").splitlines():
        m = _CASIDA_DATA_RE.match(line)
        if not m:
            continue
        try:
            idx  = int(m.group(1))
            E    = float(m.group(2))
            mx   = float(m.group(3))
            my   = float(m.group(4))
            mz   = float(m.group(5))
            f    = float(m.group(6))
            mu_D = _c_math.sqrt(mx**2 + my**2 + mz**2) * _DEBYE_PER_E_ANG
            rows.append(dict(state=idx, E_eV=E,
                             mu_ge_x_A=mx, mu_ge_y_A=my, mu_ge_z_A=mz,
                             mu_ge_D=mu_D, f_osc=f))
        except (ValueError, IndexError):
            continue
    return rows


_EXC_E_RE  = _c_re.compile(r"#\s*Energy\s*\[eV\]\s*=\s*([-\d.E+]+)")
_EXC_X_RE  = _c_re.compile(r"#\s*<x>\s*\[A\]\s*=\s*([-\d.E+]+)")
_EXC_Y_RE  = _c_re.compile(r"#\s*<y>\s*\[A\]\s*=\s*([-\d.E+]+)")
_EXC_Z_RE  = _c_re.compile(r"#\s*<z>\s*\[A\]\s*=\s*([-\d.E+]+)")
_EXC_DAT_RE = _c_re.compile(r"^\s+(\d+)\s+(\d+)\s+(\d+)\s+([-\d.E+]+)\s*$")

def _parse_excitation_file(exc_file):
    if not exc_file.exists():
        return None
    try:
        state_idx = int(exc_file.name)
    except ValueError:
        return None

    E_eV = mu_x = mu_y = mu_z = float("nan")
    dom_occ = dom_virt = -1
    dom_coeff = 0.0
    coeffs_raw = {}  # (occ_1based, virt_1based) → coeff  (for SOS)

    for line in exc_file.read_text(errors="replace").splitlines():
        m = _EXC_E_RE.search(line);  E_eV = float(m.group(1)) if m else E_eV
        m = _EXC_X_RE.search(line);  mu_x = float(m.group(1)) if m else mu_x
        m = _EXC_Y_RE.search(line);  mu_y = float(m.group(1)) if m else mu_y
        m = _EXC_Z_RE.search(line);  mu_z = float(m.group(1)) if m else mu_z
        m = _EXC_DAT_RE.match(line)
        if m:
            c = float(m.group(4))
            occ_1b  = int(m.group(1))
            virt_1b = int(m.group(2))
            coeffs_raw[(occ_1b, virt_1b)] = c
            if abs(c) > abs(dom_coeff):
                dom_coeff = c
                dom_occ   = occ_1b
                dom_virt  = virt_1b

    return dict(state_idx=state_idx, E_eV=E_eV,
                mu_x_A=mu_x, mu_y_A=mu_y, mu_z_A=mu_z,
                dominant_occ=dom_occ, dominant_virt=dom_virt,
                dominant_coeff=dom_coeff,
                coeffs_raw=coeffs_raw)


def _parse_casida_dir(casida_dir, molecule, tilt_deg):
    main_rows = _parse_casida_file(casida_dir / "casida")
    if not main_rows:
        return []

    exc_dir  = casida_dir / "casida_excitations"
    exc_data = {}
    if exc_dir.is_dir():
        for f in sorted(exc_dir.iterdir()):
            p = _parse_excitation_file(f)
            if p:
                exc_data[p["state_idx"]] = p

    states = []
    for row in main_rows:
        st = CasidaState()
        st.molecule   = molecule
        st.tilt_deg   = tilt_deg
        st.state      = row["state"]
        st.E_eV       = row["E_eV"]
        st.f_osc      = row["f_osc"]
        st.mu_ge_x_A  = row["mu_ge_x_A"]
        st.mu_ge_y_A  = row["mu_ge_y_A"]
        st.mu_ge_z_A  = row["mu_ge_z_A"]
        st.mu_ge_D    = row["mu_ge_D"]
        exc = exc_data.get(st.state)
        if exc:
            st.dominant_occ   = exc["dominant_occ"]
            st.dominant_virt  = exc["dominant_virt"]
            st.dominant_coeff = exc["dominant_coeff"]
        states.append(st)
    return states


def collect_casida_rows(root):
    """Walk tilt-centric and legacy Casida folders and collect CasidaState objects."""
    def _tilt_deg_from_name(name):
        try:
            label = name.split("_", 1)[1]
        except IndexError:
            return float("nan")
        if label.startswith("m"):
            label = "-" + label[1:]
        try:
            return float(label)
        except ValueError:
            return float("nan")

    all_states = []
    for mol_dir in sorted(root.iterdir()):
        if not mol_dir.is_dir():
            continue
        molecule = mol_dir.name
        gs_dir = mol_dir / "gs"
        if not gs_dir.is_dir():
            gs_dir = mol_dir

        tilt_dirs = sorted(gs_dir.glob("tilt_*"))
        if not tilt_dirs:
            casida_direct = mol_dir / "casida"
            if casida_direct.is_dir():
                all_states.extend(
                    _parse_casida_dir(casida_direct, molecule, float("nan")))
            continue

        for tilt_dir in tilt_dirs:
            tilt_deg = _tilt_deg_from_name(tilt_dir.name)
            if (tilt_dir / "casida").is_file():
                all_states.extend(
                    _parse_casida_dir(tilt_dir, molecule, tilt_deg))

            casida_dir = tilt_dir / "casida"
            if casida_dir.is_dir():
                all_states.extend(
                    _parse_casida_dir(casida_dir, molecule, tilt_deg))

    return all_states


_CASIDA_CSV_FIELDS = [
    "molecule", "tilt_deg", "state",
    "E_eV", "f_osc",
    "mu_ge_x_A", "mu_ge_y_A", "mu_ge_z_A", "mu_ge_D",
    "dominant_occ", "dominant_virt", "dominant_coeff",
]


def write_casida_csv(states, out_csv):
    """Write Casida TD states to a CSV file (units comment in header)."""
    if not states:
        out_csv.write_text("")
        return
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        f.write("# E_eV: excitation energy [eV]  "
                "mu_ge_*_A: transition dipole [e*Ang]  "
                "mu_ge_D: |mu_ge| [Debye]  "
                "f_osc: oscillator strength\n")
        w = _c_csv.DictWriter(f, fieldnames=_CASIDA_CSV_FIELDS)
        w.writeheader()
        for st in states:
            d = st.as_dict()
            w.writerow({k: d[k] for k in _CASIDA_CSV_FIELDS})



def main() -> None:
    ap = argparse.ArgumentParser(
        description="Post-process Octopus GS LayerPCM workflow outputs."
    )
    ap.add_argument("--root", required=True, help="Workflow root to scan recursively")
    ap.add_argument("--cfg",  default=None,
                    help="Path to workflow YAML config (cfg_.yml). Used to embed "
                         "tilt-axis metadata in output files so plot_data.py can "
                         "auto-detect the rotation axis.")
    ap.add_argument("--csv",  default="octopus_gs_summary.csv", help="Output CSV path")
    ap.add_argument("--dat",  default="octopus_gs_summary.dat", help="Output pretty DAT path")
    ap.add_argument("--json", default=None, help="Optional output JSON path")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out_csv  = Path(args.csv).resolve()
    out_dat  = Path(args.dat).resolve()
    out_json = Path(args.json).resolve() if args.json else None

    # --- resolve tilt axis metadata from cfg ---
    metadata: Optional[Dict] = None
    if args.cfg:
        cfg_path = Path(args.cfg).resolve()
        # input_dir from cfg if possible, else use root
        input_dir = root
        if _HAVE_YAML:
            try:
                with cfg_path.open("r", encoding="utf-8") as f:
                    _raw = _yaml.safe_load(f)
                _inp = _raw.get("input_dir", None)
                if _inp:
                    _candidate = (cfg_path.parent / _inp).resolve()
                    if _candidate.is_dir():
                        input_dir = _candidate
            except Exception:
                pass
        axis_info = resolve_tilt_axis_from_cfg(cfg_path, input_dir)
        if axis_info:
            metadata = {
                "tilt_axis_vec":    axis_info["vec"],
                "tilt_axis_spec":   axis_info["spec"],
                "tilt_axis_source": axis_info["source"],
            }
            if "xyz_used" in axis_info:
                metadata["tilt_axis_xyz"] = axis_info["xyz_used"]
            v = axis_info["vec"]
            info(f"Tilt axis from cfg: spec='{axis_info['spec']}' "
                 f"vec=({v[0]:.4f},{v[1]:.4f},{v[2]:.4f}) "
                 f"[source: {axis_info['source']}]")
        else:
            info("No tilt axis metadata embedded (gas-phase or unresolvable cfg).")
    else:
        info("No --cfg provided; tilt-axis metadata will not be embedded in outputs.")

    # --- collect data ---
    rows = collect_rows(root)
    if not rows:
        raise SystemExit("[ERROR] No static/info files found or parsed successfully.")

    write_csv(rows, out_csv, metadata=metadata)
    info(f"Wrote CSV : {out_csv}")

    write_dat(rows, out_dat, metadata=metadata)
    info(f"Wrote DAT : {out_dat}")

    if out_json is not None:
        write_json(rows, out_json, metadata=metadata)
        info(f"Wrote JSON: {out_json}")

    info(f"Done. Parsed {len(rows)} runs.")

    # --- Casida TDDFT parsing (optional, runs if casida/ dirs exist) ---
    td_rows = collect_casida_rows(root)
    if td_rows:
        td_csv = out_csv.parent / (out_csv.stem + "_td.csv")
        write_casida_csv(td_rows, td_csv)
        info(f"Wrote Casida TD CSV: {td_csv}  ({len(td_rows)} state rows)")
    else:
        info("No casida/ output directories found. "
             "Set octopus.casida_enabled=true in your config to run Casida TDDFT.")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# KS dipole matrix element parser
# ---------------------------------------------------------------------------

def parse_ks_me_dipole(path: "Path") -> "np.ndarray":
    """Parse an Octopus ks_me_dipole.k1_{x,y,z} file.

    These files are written when the GS inp contains::

        %Output
         matrix_elements
        %
        %OutputMatrixElements
         dipole
        %

    File format (after 3 header lines):
        Row-major flat matrix of space-separated floats.
        One matrix row per text line.
        Values are ABSOLUTE VALUES |<Phi_i|r_alpha|Phi_j>| in Ångström.
        The matrix is symmetric (real wavefunctions).

    Parameters
    ----------
    path : path to one component file (e.g. static/ks_me_dipole.k1_x)

    Returns
    -------
    np.ndarray, shape (n_orb, n_orb), dtype float
        Absolute-value dipole matrix |<phi_i|r|phi_j>| in Å.
    """
    import numpy as np
    with open(path) as f:
        lines = f.readlines()
    # Skip 3 header comment lines
    data_lines = [l.strip() for l in lines[3:] if l.strip()]
    rows = [[float(x) for x in l.split()] for l in data_lines]
    return np.array(rows, dtype=float)


def load_ks_me_dipole_all(static_dir: "Path",
                           n_occ: int) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """Load all three KS dipole matrix element components and split into blocks.

    Parameters
    ----------
    static_dir : directory containing ks_me_dipole.k1_x, .k1_y, .k1_z
    n_occ      : number of occupied orbitals (HOMO index, 1-based e.g. 57)

    Returns
    -------
    mu_vv : (n_virt, n_virt, 3) float array  — virtual-virtual block (Å)
    mu_oo : (n_occ,  n_occ,  3) float array  — occupied-occupied block (Å)
    mu_full : (n_orb, n_orb, 3) float array  — full matrix (Å)

    Notes
    -----
    The files contain absolute values |<φ_i|r|φ_j>|. Sign information is
    lost. For use in the SOS formula the sign ambiguity means individual
    β tensor component signs are uncertain, but magnitudes are correct.
    To obtain signed matrix elements, use the momentum-gauge relation:
        <φ_i|r|φ_a> = iħ <φ_i|∇|φ_a> / (ε_a - ε_i)
    or request a modified Octopus build that writes signed values.
    """
    from pathlib import Path
    import numpy as np
    sd = Path(static_dir)
    files = {'x': sd/'ks_me_dipole.k1_x',
             'y': sd/'ks_me_dipole.k1_y',
             'z': sd/'ks_me_dipole.k1_z'}
    matrices = []
    for comp in ('x', 'y', 'z'):
        p = files[comp]
        if not p.exists():
            raise FileNotFoundError(f"KS dipole matrix file not found: {p}\n"
                                    "Add to the Octopus GS inp:\n"
                                    "  %Output\n   matrix_elements\n  %\n"
                                    "  %OutputMatrixElements\n   dipole\n  %")
        matrices.append(parse_ks_me_dipole(p))

    n_orb = matrices[0].shape[0]
    n_virt = n_orb - n_occ

    mu_full = np.stack(matrices, axis=-1)          # (n_orb, n_orb, 3)
    mu_vv   = mu_full[n_occ:, n_occ:, :]          # (n_virt, n_virt, 3)
    mu_oo   = mu_full[:n_occ, :n_occ, :]          # (n_occ,  n_occ,  3)
    return mu_vv, mu_oo, mu_full


def prepare_sos_inputs(casida_dir: "Path",
                        static_dir: "Path",
                        n_occ: int,
                        f_thresh: float = 1e-4
                        ) -> "dict":
    """Prepare all inputs needed by chi2.tensor.beta_sos_casida().

    Reads the Casida output (excitation energies + eigenvectors) and the
    KS orbital dipole matrix elements from a completed Octopus run.

    Parameters
    ----------
    casida_dir : directory containing 'casida' file and 'casida_excitations/'
    static_dir : directory containing 'ks_me_dipole.k1_{x,y,z}'
    n_occ      : number of occupied orbitals (= HOMO index, 1-based)
    f_thresh   : minimum oscillator strength for a state to be included

    Returns
    -------
    dict with keys:
        'states'      : list of (state_idx, E_eV, f_osc) tuples
        'mu_ge_vecs'  : (N, 3) float array of signed transition dipoles (e·Å)
        'X_coeffs'    : dict {state_idx: dict{(occ_0based, virt_0based): coeff}}
        'mu_vv'       : (n_virt, n_virt, 3) abs orbital matrix elements (Å)
        'mu_oo'       : (n_occ,  n_occ,  3) abs orbital matrix elements (Å)
        'n_occ'       : int
        'n_virt'      : int
    """
    import numpy as np
    from pathlib import Path

    casida_dir = Path(casida_dir)
    static_dir = Path(static_dir)

    # 1. Parse main Casida file (energies + signed μ_ge)
    casida_rows = _parse_casida_file(casida_dir / 'casida')
    states = [(r['state'], r['E_eV'], r['f_osc'])
              for r in casida_rows if r['f_osc'] >= f_thresh]
    state_ids = {r['state'] for r in casida_rows}
    mu_ge_dict = {r['state']: (r['mu_ge_x_A'], r['mu_ge_y_A'], r['mu_ge_z_A'])
                  for r in casida_rows}

    # 2. Parse eigenvectors
    exc_dir = casida_dir / 'casida_excitations'
    X_coeffs = {}
    n_occ_0b = n_occ   # n_occ is 1-based count = 0-based max index + 1
    if exc_dir.exists():
        for fname in sorted(exc_dir.iterdir()):
            if fname.name.isdigit():
                n = int(fname.name)
                exc = _parse_excitation_file(fname)
                # Convert to 0-based (occ,virt) indices where virt is LOCAL (0-based)
                coeffs = {}
                for key, c in exc.get('coeffs_raw', {}).items():
                    occ_1b, virt_1b = key
                    coeffs[(occ_1b - 1, virt_1b - 1 - n_occ)] = c
                X_coeffs[n] = coeffs

    # Filter states to those with eigenvectors
    states = [(idx, E, f) for idx, E, f in states if idx in X_coeffs]
    mu_ge_vecs = np.array([mu_ge_dict.get(idx, (0.0, 0.0, 0.0)) for idx, _, _ in states])

    # 3. Load KS orbital dipole matrix elements (signed, from ks_me_multipoles)
    # Prefer ks_me_multipoles.{1,2,3} (signed, correct for SOS β).
    # Fallback to ks_me_dipole.k1_{x,y,z} (absolute values only — sign unknown,
    # gives spurious nonzero β for centrosymmetric molecules; use with caution).
    multipoles_ok = all(
        (Path(static_dir) / f'ks_me_multipoles.{k}').exists() for k in [1, 2, 3]
    )
    if multipoles_ok:
        mu_vv, mu_oo, mu_full = parse_ks_me_multipoles(Path(static_dir), n_occ)
        info("[prepare_sos_inputs] Using signed ks_me_multipoles (correct for SOS β)")
    else:
        warn(
            "[prepare_sos_inputs] ks_me_multipoles.{1,2,3} not found in "
            f"{static_dir}. Falling back to ks_me_dipole (ABSOLUTE VALUES). "
            "SOS β will be incorrect for centrosymmetric molecules. "
            "Add %OutputMatrixElements ks_multipoles % to the Casida inp."
        )
        mu_vv, mu_oo, _ = load_ks_me_dipole_all(static_dir, n_occ)
        mu_full = None

    return dict(
        states=states,
        mu_ge_vecs=mu_ge_vecs,
        X_coeffs=X_coeffs,
        mu_vv=mu_vv,
        mu_oo=mu_oo,
        n_occ=n_occ,
        n_virt=mu_vv.shape[0],
        signed_dipoles=multipoles_ok,   # flag: True = correct signs, False = abs values
        mu_full=mu_full,                # full (N_orb, N_orb, 3) matrix or None
    )



# ---------------------------------------------------------------------------
# eps_diff parser (alternative Octopus LR-TDDFT output format)
# ---------------------------------------------------------------------------

def parse_eps_diff(path: "Path", n_occ: int) -> list:
    """Parse Octopus eps_diff file (imaginary part of dielectric function).

    The eps_diff file stores (i, a, E_ia, epsilon_ia) for all KS pairs
    within the Casida energy window.  It is an alternative/complementary
    output to the main ``casida`` file and is useful for:
      - Cross-checking KS orbital energy gaps against eigenvalue differences
      - Identifying which transitions fall within a given energy window
      - Sanity check: E_ia from eps_diff should equal eps_a - eps_i from info

    Parameters
    ----------
    path  : path to the ``eps_diff`` file
    n_occ : number of occupied orbitals (for 0-based index conversion)

    Returns
    -------
    list of dict with keys: occ_1b, virt_1b, E_eV
        occ_1b  : occupied orbital index (1-based)
        virt_1b : virtual orbital index (1-based)
        E_eV    : KS single-particle energy gap E_a - E_i (eV)
    """
    from pathlib import Path
    rows = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or s.startswith("From"):
                continue
            parts = s.split()
            if len(parts) < 4:
                continue
            try:
                i   = int(parts[0])   # occupied (1-based)
                a   = int(parts[1])   # virtual  (1-based)
                E   = float(parts[2]) # E_ia in eV
                rows.append({"occ_1b": i, "virt_1b": a, "E_eV": E})
            except (ValueError, IndexError):
                continue
    return rows


def cross_check_eps_diff_vs_info(
    eps_diff_path: "Path",
    evals: dict,
    n_occ: int,
    tol_eV: float = 0.001,
) -> dict:
    """Cross-check eps_diff KS gaps against eigenvalue differences from info.

    Verifies that E_ia from eps_diff matches eps_a - eps_i from the info
    file to within tol_eV.  Returns a dict with consistency statistics.

    Parameters
    ----------
    eps_diff_path : path to eps_diff file
    evals         : {orbital_idx: energy_eV} from parse_info_eigenvalues()
    n_occ         : number of occupied orbitals
    tol_eV        : tolerance for mismatch flagging

    Returns
    -------
    dict with keys: n_pairs, n_mismatch, max_diff_eV, consistent (bool)
    """
    rows = parse_eps_diff(eps_diff_path, n_occ)
    n_mismatch = 0
    max_diff = 0.0
    for r in rows:
        i, a = r["occ_1b"], r["virt_1b"]
        if i in evals and a in evals:
            e_ref = evals[a] - evals[i]
            diff  = abs(r["E_eV"] - e_ref)
            if diff > tol_eV:
                n_mismatch += 1
            max_diff = max(max_diff, diff)
    return {
        "n_pairs":     len(rows),
        "n_mismatch":  n_mismatch,
        "max_diff_eV": max_diff,
        "consistent":  n_mismatch == 0,
    }

# ---------------------------------------------------------------------------
# Momentum matrix element parser (signed, for SOS sign recovery)
# ---------------------------------------------------------------------------

def parse_ks_me_momentum(path: "Path") -> "np.ndarray":
    """Parse an Octopus ks_me_momentum.k1_{x,y,z} file.

    Written when the GS inp contains::

        %OutputMatrixElements
         momentum
        %

    The momentum matrix elements ⟨φ_i|p̂_α|φ_j⟩ are PURELY IMAGINARY for
    real KS wavefunctions, anti-Hermitian:  ⟨φ_i|p̂|φ_j⟩ = -⟨φ_j|p̂|φ_i⟩.

    The position matrix elements (signed) are recovered via the relation::

        ⟨φ_i|r̂_α|φ_j⟩ = (iħ/m_e) ⟨φ_i|p̂_α|φ_j⟩ / (ε_j - ε_i)   [i ≠ j]

    where ε_i, ε_j are KS eigenvalues.  In Hartree atomic units (ħ = m_e = 1):

        ⟨φ_i|r̂_α|φ_j⟩ = i ⟨φ_i|p̂_α|φ_j⟩ / (ε_j - ε_i)

    This SIGNED position matrix element is exactly what is needed for the
    full SOS β tensor, replacing the absolute-value ks_me_dipole files.

    Returns
    -------
    np.ndarray, shape (n_orb, n_orb), dtype complex128
        p_{ij} = ⟨φ_i|p̂_α|φ_j⟩  (imaginary-valued for real wavefunctions)
    """
    import numpy as np
    with open(path) as f:
        lines = f.readlines()
    data_lines = [l.strip() for l in lines[3:] if l.strip()]
    rows = [[float(x) for x in l.split()] for l in data_lines]
    # Momentum matrix elements are purely imaginary for real wavefunctions:
    # the file may write just the imaginary part (real-valued array on disk)
    raw = np.array(rows, dtype=float)
    return 1j * raw   # multiply by i to get the imaginary matrix


def signed_position_from_momentum(p_matrix: "np.ndarray",
                                   eigenvalues_eV: "np.ndarray",
                                   ) -> "np.ndarray":
    """Recover SIGNED position matrix elements from momentum matrix elements.

    Uses the length-gauge / velocity-gauge relation (Hartree atomic units,
    with energies converted from eV to Hartree for the denominator):

        r_{ij} = i * p_{ij} / (ε_j - ε_i)     [i ≠ j, in Hartree a.u.]

    The imaginary factor i makes r_{ij} real for purely imaginary p_{ij},
    giving SIGNED real matrix elements for all off-diagonal pairs.

    Diagonal elements (⟨φ_i|r̂|φ_i⟩ = permanent dipole contributions)
    are set to zero here — they should be taken from the ks_me_dipole files.

    Parameters
    ----------
    p_matrix      : (n_orb, n_orb) complex array from parse_ks_me_momentum()
    eigenvalues_eV: (n_orb,) array of KS eigenvalues in eV

    Returns
    -------
    r_signed : (n_orb, n_orb) real float array — signed ⟨φ_i|r̂_α|φ_j⟩ (bohr)
               (convert to Å: multiply by 0.529177)
    """
    import numpy as np
    _EV_TO_HARTREE = 1.0 / 27.2114
    n = p_matrix.shape[0]
    eps = eigenvalues_eV * _EV_TO_HARTREE  # (n,)
    delta_E = eps[None, :] - eps[:, None]  # (n, n): ε_j - ε_i
    # Avoid division by zero on diagonal and near-degenerate pairs
    safe_dE = np.where(np.abs(delta_E) > 1e-6, delta_E, 1.0)
    r_signed = np.imag(p_matrix / safe_dE)   # i * p_ij / (ε_j - ε_i) → real
    # Zero out diagonal (use dipole file for those)
    np.fill_diagonal(r_signed, 0.0)
    # Zero out near-degenerate pairs (numerically unreliable)
    r_signed[np.abs(delta_E) < 1e-6] = 0.0
    return r_signed   # bohr; multiply by 0.529177 for Å


def detect_inversion_symmetry(info_text: "str") -> bool:
    """Return True if the molecule has an inversion centre (from Octopus info file).

    Octopus reports symmetry elements in the info file as:
        Symmetry elements : (i) (C4) ...
    The presence of '(i)' in the symmetry elements line indicates inversion.
    """
    import re
    m = re.search(r'Symmetry elements\s*:(.*)', info_text)
    if m:
        return '(i)' in m.group(1)
    return False


# ---------------------------------------------------------------------------
# Multipole matrix element parser (signed dipole matrix elements, all blocks)
# ---------------------------------------------------------------------------

def parse_ks_me_multipoles(static_dir: "Path",
                            n_occ: int,
                            ) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """Parse Octopus ks_me_multipoles.{1,2,3} and return SIGNED Cartesian dipole
    matrix elements for ALL orbital pairs (OO + OV + VV).

    Written when the Casida inp contains::

        %OutputMatrixElements
         ks_multipoles
        %
        OutputMEMultipoles = 1

    File format (4 header lines, then row-major matrix):
        ⟨φ_i | r^l · Y_{l,m}(θ,φ) | φ_j⟩   [Units: Å, real solid harmonics]
        .1  →  (l=1, m=-1)  ∝  y component
        .2  →  (l=1, m= 0)  ∝  z component
        .3  →  (l=1, m=+1)  ∝  x component

    Cartesian conversion (real solid harmonics, normalisation C = √(4π/3)):
        ⟨φ_i|x|φ_j⟩ = file.3[i,j] × C
        ⟨φ_i|y|φ_j⟩ = file.1[i,j] × C
        ⟨φ_i|z|φ_j⟩ = file.2[i,j] × C

    Verified: |signed value| = |ks_me_dipole| to ~10⁻¹² Å (machine precision).

    CRITICAL: The files must come from the **Casida inp**, not the GS inp.
    If computed in a separate GS run, the orbital phases may differ from
    the Casida excitation coefficients for degenerate orbital pairs (E_g,
    E_u irreps in D4h, D6h, etc.), making the signs inconsistent.

    Parameters
    ----------
    static_dir : directory containing ks_me_multipoles.1 / .2 / .3
    n_occ      : number of occupied orbitals

    Returns
    -------
    mu_vv : (n_virt, n_virt, 3) float array — signed virt-virt block (Å)
    mu_oo : (n_occ,  n_occ,  3) float array — signed occ-occ block (Å)
    mu_full : (n_orb, n_orb, 3) float array — full signed matrix (Å)
        axis-2 order: [x, y, z]
    """
    from pathlib import Path
    import numpy as np

    _C = np.sqrt(4 * np.pi / 3)   # real solid harmonic normalisation
    sd  = Path(static_dir)
    files = {
        'y': sd / 'ks_me_multipoles.1',   # m=-1 → y
        'z': sd / 'ks_me_multipoles.2',   # m= 0 → z
        'x': sd / 'ks_me_multipoles.3',   # m=+1 → x
    }

    matrices = {}
    for comp, p in files.items():
        if not p.exists():
            raise FileNotFoundError(
                f"Multipole file not found: {p}\n"
                "Add to the Casida inp (NOT the GS inp):\n"
                "  %OutputMatrixElements\n   ks_multipoles\n  %\n"
                "  OutputMEMultipoles = 1\n"
                "Running in the Casida inp ensures orbital phase consistency."
            )
        with open(p) as f:
            lines = f.readlines()
        data = [[float(v) for v in l.split()] for l in lines[4:] if l.strip()]
        matrices[comp] = np.array(data) * _C   # signed Å

    # Stack as (n_orb, n_orb, 3) in [x, y, z] order
    mu_full = np.stack([matrices['x'], matrices['y'], matrices['z']], axis=-1)
    mu_vv   = mu_full[n_occ:, n_occ:, :]
    mu_oo   = mu_full[:n_occ, :n_occ, :]
    return mu_vv, mu_oo, mu_full


# ---------------------------------------------------------------------------
# Full Casida TDM reconstruction  (lrtddft_casida formula, verified exact)
# ---------------------------------------------------------------------------

def reconstruct_tdm_full_casida(
    casida_excitations_dir,
    mu_ov,
    eigenvalues,
    n_occ: int,
    max_states: int = None,
):
    """Reconstruct ground→excited transition dipoles for Octopus full Casida.

    Correct formula (verified to 1.4e-7 Å RMS for MgPc with 100 states)::

        μ_I^α = Σ_{ia} F_{ia}^(I) · √(2 ε_{ia} / Ω_I) · d_{ia}^α

    where
      F_{ia}^(I)  = coefficient stored in casida_excitations/NNNNN (‖F‖ = 1)
                    This equals (X-Y)_{ia} in Casida matrix notation.
      ε_{ia}      = ε_a - ε_i  (KS orbital energy difference, in eV)
      Ω_I         = Casida excitation energy (eV)
      d_{ia}^α    = sqrt(4π/3) · M_{ia}^α   (from ks_me_multipoles)

    The factor √(2ε_{ia}/Ω_I) converts (X-Y) → (X+Y) in the diagonal
    approximation, recovering the correct Casida transition density.

    For TDA (tamm_dancoff): Y=0, use mu_ov directly without weighting.

    Parameters
    ----------
    casida_excitations_dir : Path-like
        Directory (or zip) containing the per-state excitation files.
    mu_ov : (n_occ, n_virt, 3) array
        Signed OV block of the KS Cartesian dipole matrix (Å).
        From parse_ks_me_multipoles(...), sliced as mu_full[:n_occ, n_occ:, :].
    eigenvalues : dict or array-like
        KS eigenvalues in eV.  dict {1-based index: eV}  or  array[0..n_orb-1].
    n_occ : int
        Number of occupied orbitals (= index of LUMO - 1).
    max_states : int, optional
        Only process states 1..max_states. Default: all available.

    Returns
    -------
    mu_ge_vecs : (N_states, 3) float array — reconstructed μ_ge in e·Å
    omega_arr  : (N_states,) float array — excitation energies in eV
    """
    import numpy as np
    import zipfile
    from pathlib import Path

    src = Path(casida_excitations_dir)

    # Normalize eigenvalue access to a simple callable
    if isinstance(eigenvalues, dict):
        def _ev(idx_1based):  # idx is 1-based orbital index
            return eigenvalues[idx_1based]
    else:
        ev_arr = np.asarray(eigenvalues)
        def _ev(idx_1based):
            return float(ev_arr[idx_1based - 1])

    n_virt = mu_ov.shape[1]

    # --- Read excitation files ------------------------------------------------
    def _read_file(fh):
        """Return (Omega_eV, list_of_(i0, a0, F_ia)) from an excitation file."""
        Omega = None
        coeffs = []
        for raw_line in fh:
            line = raw_line.decode("utf-8", errors="ignore") if isinstance(raw_line, bytes) else raw_line
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                if "Energy [eV]" in s:
                    try:
                        Omega = float(s.split("=")[1].strip())
                    except Exception:
                        pass
                continue
            parts = s.split()
            if len(parts) < 4:
                continue
            i1 = int(parts[0])   # 1-based occupied index
            a1 = int(parts[1])   # 1-based virtual (absolute orbital index)
            F  = float(parts[3])
            i0 = i1 - 1                  # 0-based occ
            a0 = a1 - n_occ - 1         # 0-based virt
            if 0 <= i0 < n_occ and 0 <= a0 < n_virt:
                coeffs.append((i0, a0, F, _ev(a1) - _ev(i1)))
        return Omega, coeffs

    # Collect all state files
    state_data = {}  # {state_int: (Omega, coeffs)}
    if src.is_dir():
        for p in sorted(src.iterdir()):
            if p.name.isdigit():
                with p.open("rb") as fh:
                    Omega, coeffs = _read_file(fh)
                state_data[int(p.name)] = (Omega, coeffs)
    elif src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src, "r") as zf:
            for name in zf.namelist():
                base = Path(name).name
                if not base.isdigit():
                    continue
                with zf.open(name) as fh:
                    Omega, coeffs = _read_file(fh)
                state_data[int(base)] = (Omega, coeffs)
    else:
        raise ValueError(f"casida_excitations_dir must be a directory or .zip: {src}")

    if not state_data:
        raise ValueError(f"No excitation files found in {src}")

    state_ids = sorted(state_data.keys())
    if max_states is not None:
        state_ids = state_ids[:max_states]

    # --- Build corrected (X+Y) amplitudes and reconstruct TDMs ---------------
    N = len(state_ids)
    mu_ge_vecs = np.zeros((N, 3), dtype=float)
    omega_arr  = np.zeros(N,     dtype=float)

    for idx, st in enumerate(state_ids):
        Omega, coeffs = state_data[st]
        if Omega is None or Omega <= 0.0:
            continue
        omega_arr[idx] = Omega
        for i0, a0, F, eps_ia in coeffs:
            if eps_ia <= 0.0:
                continue
            w = F * (2.0 * eps_ia / Omega) ** 0.5
            mu_ge_vecs[idx] += w * mu_ov[i0, a0, :]

    return mu_ge_vecs, omega_arr


def build_corrected_X_plus_Y(
    casida_excitations_dir,
    eigenvalues,
    n_occ: int,
    n_virt: int,
    max_states: int = None,
):
    """Build the corrected (X+Y) amplitude tensor for all Casida states.

    Returns
    -------
    C : (N_states, n_occ, n_virt) float array
        C[n, i, a] = F_{ia}^(n) * sqrt(2 * eps_{ia} / Omega_n)
                   ≈ (X+Y)_{ia}^(n)   [diagonal approximation]
    state_ids : list[int]
    omega_arr : (N,) float array — excitation energies in eV
    """
    import numpy as np
    import zipfile
    from pathlib import Path

    src = Path(casida_excitations_dir)
    if isinstance(eigenvalues, dict):
        def _ev(idx): return eigenvalues[idx]
    else:
        ev_arr = np.asarray(eigenvalues)
        def _ev(idx): return float(ev_arr[idx - 1])

    def _read_file(fh):
        Omega = None; coeffs = []
        for raw in fh:
            line = raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else raw
            s = line.strip()
            if not s: continue
            if s.startswith("#"):
                if "Energy [eV]" in s:
                    try: Omega = float(s.split("=")[1].strip())
                    except: pass
                continue
            p = s.split()
            if len(p) < 4: continue
            i1, a1, F = int(p[0]), int(p[1]), float(p[3])
            i0 = i1 - 1; a0 = a1 - n_occ - 1
            if 0 <= i0 < n_occ and 0 <= a0 < n_virt:
                coeffs.append((i0, a0, F, _ev(a1) - _ev(i1)))
        return Omega, coeffs

    state_data = {}
    if src.is_dir():
        for p in sorted(src.iterdir()):
            if p.name.isdigit():
                with p.open("rb") as fh: state_data[int(p.name)] = _read_file(fh)
    else:
        with zipfile.ZipFile(src, "r") as zf:
            for name in zf.namelist():
                base = Path(name).name
                if not base.isdigit(): continue
                with zf.open(name) as fh: state_data[int(base)] = _read_file(fh)

    state_ids = sorted(state_data.keys())
    if max_states is not None:
        state_ids = state_ids[:max_states]

    N = len(state_ids)
    C = np.zeros((N, n_occ, n_virt), dtype=float)
    omega_arr = np.zeros(N, dtype=float)

    for idx, st in enumerate(state_ids):
        Omega, coeffs = state_data[st]
        if not Omega or Omega <= 0.0: continue
        omega_arr[idx] = Omega
        for i0, a0, F, eps_ia in coeffs:
            if eps_ia > 0.0:
                C[idx, i0, a0] = F * (2.0 * eps_ia / Omega) ** 0.5

    return C, state_ids, omega_arr


# ---------------------------------------------------------------------------
# Tilt-angle interpolation of β_mol tensor
# ---------------------------------------------------------------------------

def build_beta_tilt_interpolator(
    theta_deg_list: list,
    beta_list:      list,
    method:         str = "cubic",
) -> "callable":
    """Build a tilt-angle interpolator for the β_mol tensor.

    Given β_mol computed at a small number of tilt angles (typically 2 or 3),
    returns a callable β_interp(theta_deg) that interpolates all 27 independent
    tensor components using scipy splines.

    Parameters
    ----------
    theta_deg_list : list of float
        Tilt angles at which β_mol was computed, e.g. [0, 45, 90].
        At minimum two angles are required; three give cubic interpolation.
    beta_list : list of (3,3,3) real ndarray
        β_mol tensor (in molecular frame) at each tilt angle.
        Shape of each element: (3,3,3).
    method : 'linear' or 'cubic'
        Interpolation method. 'cubic' requires at least 3 points.

    Returns
    -------
    beta_interp : callable
        beta_interp(theta_deg: float) -> (3,3,3) ndarray (real)

    Usage
    -----
        # Run Casida at theta=0, 45, 90 and build interpolator:
        beta_interp = build_beta_tilt_interpolator([0, 45, 90], [b0, b45, b90])
        beta_30 = beta_interp(30.0)   # β at 30°

    Physical rationale
    ------------------
    β_mol(θ) in the molecular frame is independent of θ if no substrate screening
    (pure geometry). With LayerPCM, different orbitals face the substrate at
    different tilt angles, so β changes slightly. Interpolating between 2-3
    calculations captures this without running a Casida at every θ.

    Note: this interpolates β in the molecular frame. After calling beta_interp(θ),
    rotate the result to the lab frame via rotate_chi2(beta, R(θ,φ,ψ)) as usual.
    """
    import numpy as np
    from scipy.interpolate import interp1d, CubicSpline

    thetas = np.array(theta_deg_list, dtype=float)
    betas  = np.array(beta_list, dtype=float)   # (N_pts, 3, 3, 3)

    N_pts = len(thetas)
    if N_pts < 2:
        raise ValueError("Need at least 2 tilt angles for interpolation.")

    # Sort by angle
    order  = np.argsort(thetas)
    thetas = thetas[order]
    betas  = betas[order]

    # Flatten (3,3,3) → 27 components, interpolate each
    flat = betas.reshape(N_pts, 27)   # (N_pts, 27)

    if method == "cubic" and N_pts >= 3:
        splines = [CubicSpline(thetas, flat[:, c]) for c in range(27)]
        def beta_interp(theta_deg: float) -> np.ndarray:
            vals = np.array([sp(float(theta_deg)) for sp in splines])
            return vals.reshape(3, 3, 3)
    else:
        interps = [interp1d(thetas, flat[:, c], kind='linear', fill_value='extrapolate')
                   for c in range(27)]
        def beta_interp(theta_deg: float) -> np.ndarray:
            vals = np.array([ip(float(theta_deg)) for ip in interps])
            return vals.reshape(3, 3, 3)

    return beta_interp
