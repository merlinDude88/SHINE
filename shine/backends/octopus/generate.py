#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prep_octopus_workflow_array.py

Octopus LayerPCM (equilibrium / ground-state) workflow generator with:
  • Tilt/orientation scan (rotating the LayerPCM surface normal + surface point together)
  • Constant molecule–surface distance (default: reference point mode)
  • Optional distance mode: keep closest-atom distance constant
  • Optional check geometry writer (canonical layer frame: surface is XY plane at z=0, normal -> (0,0,1))
  • SLURM ARRAY batching + restart continuation inside each array task
  • srun-based execution in generated launch script

CLI
---
Create a template config in the *current working directory*:
  python prep_octopus_workflow_array.py --config-init cfg.yml --verbose 2

Generate workflow folders:
  python prep_octopus_workflow_array.py --config cfg.yml --verbose 2

Submit array jobs (only if restart_strategy.mode == batched):
  bash <out>/submit_array.sh

Notes
-----
• This script targets equilibrium/gs scans (CalculationMode=gs).
• For the executable path key, the YAML supports both:
    - octopus_exec: /path/to/octopus
    - g16_exec:     /path/to/octopus   (alias to keep your naming convention)
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    import yaml  # type: ignore
except Exception:
    yaml = None


# ----------------------------
# logging helpers
# ----------------------------
def info(msg: str) -> None:
    print(f"[INFO] {msg}")


def warn(msg: str) -> None:
    print(f"[WARN] {msg}", file=sys.stderr)


def die(msg: str, code: int = 2) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr)
    raise SystemExit(code)


def indent_block(s: str, n: int) -> str:
    pad = " " * n
    return "\n".join(pad + line for line in s.splitlines())


# ----------------------------
# XYZ IO
# ----------------------------
def read_xyz(path: Path) -> Tuple[List[str], List[List[float]], str]:
    lines = path.read_text().strip().splitlines()
    if len(lines) < 3:
        die(f"XYZ too short: {path}")
    try:
        n = int(lines[0].strip())
    except Exception:
        die(f"XYZ first line must be integer atom count: {path}")
    if len(lines) < 2 + n:
        die(f"XYZ truncated: {path} (expected {n} atoms)")

    comment = lines[1].rstrip("\n")
    elems: List[str] = []
    coords: List[List[float]] = []
    for i in range(n):
        p = lines[2 + i].split()
        if len(p) < 4:
            die(f"Bad XYZ line {2+i+1} in {path}: {lines[2+i]}")
        elems.append(p[0])
        coords.append([float(p[1]), float(p[2]), float(p[3])])
    return elems, coords, comment


def write_xyz(path: Path, elems: List[str], coords: List[List[float]], comment: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = [str(len(elems)), comment]
    for e, r in zip(elems, coords):
        out.append(f"{e}  {r[0]: .10f}  {r[1]: .10f}  {r[2]: .10f}")
    path.write_text("\n".join(out) + "\n")


# ----------------------------
# vector algebra
# ----------------------------
def dot(a: List[float], b: List[float]) -> float:
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


def cross(a: List[float], b: List[float]) -> List[float]:
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]


def add(a: List[float], b: List[float]) -> List[float]:
    return [a[0]+b[0], a[1]+b[1], a[2]+b[2]]


def sub(a: List[float], b: List[float]) -> List[float]:
    return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]


def mul(s: float, a: List[float]) -> List[float]:
    return [s*a[0], s*a[1], s*a[2]]


def norm(a: List[float]) -> float:
    return math.sqrt(dot(a, a))


def unit(a: List[float], eps: float = 1e-15) -> List[float]:
    n = norm(a)
    if n < eps:
        die(f"Cannot normalize zero-length vector: {a}")
    return [a[0]/n, a[1]/n, a[2]/n]


def mat_vec(M: List[List[float]], v: List[float]) -> List[float]:
    return [
        M[0][0]*v[0] + M[0][1]*v[1] + M[0][2]*v[2],
        M[1][0]*v[0] + M[1][1]*v[1] + M[1][2]*v[2],
        M[2][0]*v[0] + M[2][1]*v[1] + M[2][2]*v[2],
    ]


def rodrigues(axis: List[float], theta_rad: float) -> List[List[float]]:
    a = unit(axis)
    ax, ay, az = a
    ct = math.cos(theta_rad)
    st = math.sin(theta_rad)
    vt = 1.0 - ct
    return [
        [ct + ax*ax*vt,      ax*ay*vt - az*st, ax*az*vt + ay*st],
        [ay*ax*vt + az*st,   ct + ay*ay*vt,    ay*az*vt - ax*st],
        [az*ax*vt - ay*st,   az*ay*vt + ax*st, ct + az*az*vt],
    ]


def rotation_align(a: List[float], b: List[float]) -> List[List[float]]:
    """Return Q such that Q * a_hat = b_hat."""
    ah = unit(a)
    bh = unit(b)
    v = cross(ah, bh)
    s = norm(v)
    c = dot(ah, bh)

    if s < 1e-12 and c > 0:
        return [[1.0,0.0,0.0],[0.0,1.0,0.0],[0.0,0.0,1.0]]
    if s < 1e-12 and c < 0:
        tmp = [1.0,0.0,0.0] if abs(ah[0]) < 0.9 else [0.0,1.0,0.0]
        ax = cross(ah, tmp)
        return rodrigues(ax, math.pi)

    axis = unit(v)
    theta = math.atan2(s, c)
    return rodrigues(axis, theta)


# ----------------------------
# angle parsing
# ----------------------------
AngleSpec = Union[List[float], str, Dict[str, Any]]


def parse_angles_deg(spec: AngleSpec) -> List[float]:
    """
    Accepted:
      - [0, 10, 20]
      - {start: 0, stop: 90, step: 10}  (inclusive stop)
      - "0-90 9"  (inclusive endpoints; 9 intervals => 10 points)
    """
    if isinstance(spec, list):
        return [float(x) for x in spec]

    if isinstance(spec, dict):
        # {start, stop, step}  OR  {start, stop, num}
        keys = set(spec.keys())
        if not {"start", "stop"} <= keys:
            die(f"angles_deg dict must have at least start/stop, got keys={list(spec.keys())}")
        start = float(spec["start"])
        stop = float(spec["stop"])

        if "step" in spec and "num" in spec:
            die("angles_deg: specify either step OR num (not both)")

        if "num" in spec:
            num = int(spec["num"])
            if num < 2:
                die("angles_deg.num must be >= 2 (number of points including endpoints)")
            out = []
            for k in range(num):
                t = k / (num - 1)
                out.append(start*(1-t) + stop*t)
            return [round(x, 12) for x in out]

        if "step" in spec:
            step = float(spec["step"])
            if step <= 0:
                die("angles_deg.step must be > 0")
            out: List[float] = []
            x = start
            tol = 1e-9
            while x <= stop + tol:
                out.append(round(x, 12))
                x += step
            if abs(out[-1] - stop) > 1e-6 and out[-1] < stop:
                out.append(stop)
            return out

        die("angles_deg dict must contain either step or num")
    if isinstance(spec, str):
        s = spec.strip()
        m = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)\s*-\s*([+-]?\d+(?:\.\d+)?)\s+(\d+)\s*$", s)
        if not m:
            die(f"angles_deg string must look like '0-90 9', got {spec!r}")
        a = float(m.group(1)); b = float(m.group(2)); n = int(m.group(3))
        if n <= 0:
            die("angles_deg 'a-b n': n must be positive (number of intervals)")
        out = []
        for k in range(n+1):
            t = k / n
            out.append(a*(1-t) + b*t)
        return [round(x, 12) for x in out]

    die(f"Unsupported angles_deg type: {type(spec)}")
    return []


# ----------------------------
# distances
# ----------------------------
def parse_angstrom_value(s: str) -> float:
    ss = str(s).strip().replace(" ", "")
    ss = ss.replace("*Angstrom", "").replace("Angstrom", "")
    try:
        return float(ss)
    except Exception:
        die(f"Could not parse Angstrom distance from {s!r}")


# ----------------------------
# COM (simple mass map; fallback=12)
# ----------------------------
def compute_com(elems: List[str], coords: List[List[float]]) -> List[float]:
    masses = {
        "H": 1.0079, "C": 12.0107, "N": 14.0067, "O": 15.999, "F": 18.998,
        "P": 30.9738, "S": 32.065, "Cl": 35.453, "Br": 79.904, "I": 126.904,
        "Si": 28.085, "B": 10.811, "Li": 6.941, "Na": 22.99, "K": 39.098,
        "Mg": 24.305, "Al": 26.982, "Ca": 40.078, "Zn": 65.38,
        "Se": 78.971, "Au": 196.967, "W": 183.84,
    }
    tot = 0.0
    c = [0.0, 0.0, 0.0]
    for e, r in zip(elems, coords):
        w = masses.get(e, 12.0)
        tot += w
        c[0] += w * r[0]; c[1] += w * r[1]; c[2] += w * r[2]
    return [c[0]/tot, c[1]/tot, c[2]/tot]


# ----------------------------
# config dataclasses
# ----------------------------
@dataclass
class SlurmConfig:
    job_name: str = "layerpcm_scan"
    partition: str = "standard"
    account: Optional[str] = None
    time: str = "0-02:00:00"
    nodes: int = 1
    ntasks_per_node: int = 48
    cpus_per_task: int = 1
    mem_per_cpu: Optional[str] = None
  #  gres: str = "gpu:1"
    stdout: str = "slurm.out%j"
    stderr: str = "slurm.err%j"
    env_lines: str = "ulimit -s unlimited\nulimit -f unlimited"
    launch_cmd: str = "srun"   # srun | mpirun | mpiexec | "" (bare exec)


@dataclass
class RestartStrategy:
    mode: str = "batched"        # none | batched
    batch_size: int = 4
    copy_mode: str = "copy"      # copy | symlink
    max_parallel: int = 0        # 0 => no throttle, else %max_parallel


@dataclass
class GeometryOptConfig:
    """Configuration for the optional pre-scan geometry optimization step."""
    enabled: bool = False
    go_method: str = "fire"              # fire|steep|cg_fr|cg_pr|cg_bfgs|cg_bfgs2|simplex
    go_tolerance: str = "1e-5*eV/Angstrom"
    max_iter: int = 500
    keep_symmetry: bool = False          # constrain out-of-plane forces for planar molecules
    symmetry_plane: str = "auto"         # auto | xy | xz | yz
    planarity_tol: float = 0.05          # Å, RMS out-of-plane deviation threshold for planarity auto-detection


@dataclass
class WorkflowConfig:
    out: Path
    input_dir: Path
    octopus_exec: str

    # octopus
    calculation_mode: str = "gs"
    from_scratch_default: bool = True
    experimental_features: bool = True
    radius: str = "6*Angstrom"
    spacing: str = "0.24*Angstrom"
    units_output: str = "eV_Angstrom"
    extra_states: int = 10
    pseudo_set: str = "hgh_lda"

    # PCM
    pcm_enabled: bool = False
    layerpcm_enabled: bool = False
    pcm_calculation: bool = True
    pcm_method: str = "pcm_direct"
    pcm_static_epsilon: Optional[float] = None

    # LayerPCM
    layers: List[Dict[str, Any]] = field(default_factory=list)

    # surface/orientation
    base_normal: List[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])
    distance_mode: str = "ref_point"   # ref_point | closest_atom
    distance: str = "3.3*Angstrom"     # used verbatim in inp
    distance_value_A: float = 3.3      # used numerically
    reference_point: str = "com"       # com | free
    reference_free: List[float] = field(default_factory=lambda: [0.0,0.0,0.0])
    recenter_xyz: str = "com"          # com | free | none
    recenter_free: List[float] = field(default_factory=lambda: [0.0,0.0,0.0])

    rotation_axis: str = "x"           # x|y|z|custom|vector_from_atoms
    custom_axis: Optional[List[float]] = None
    axis_from_atoms: Optional[Dict[str, int]] = None
    angles_deg: AngleSpec = field(default_factory=lambda: {"start": 0, "stop": 90, "step": 10})
    write_check_xyz: bool = True
    clearance_min_A: float = 0.2

    include_reflection: bool = False
    td_external_fields: str = ""
    wave_vectors: str = ""

    slurm: SlurmConfig = field(default_factory=SlurmConfig)
    restart: RestartStrategy = field(default_factory=RestartStrategy)
    geo_opt: GeometryOptConfig = field(default_factory=GeometryOptConfig)

    # Casida TDDFT (run after GS, per tilt directory)
    casida_enabled: bool = False
    casida_nstates: int = 50          # number of Casida states
    casida_energy_window: float = 30.0
    casida_spin_symmetry: str = "singlet"   # singlet | triplet | both
    casida_theory_level: str = "lrtddft_casida"


# ----------------------------
# template YAML (pretty)
# ----------------------------
def write_template_yaml(path: Path,
                       verbose_level: int = 2,
                       input_dir_override: Optional[str] = None,
                       out_override: Optional[str] = None) -> None:
    """
    Write a template YAML config in a clean, human-friendly style.
    """
    if verbose_level not in (1, 2):
        verbose_level = 2

    input_dir = input_dir_override or "./xyz"
    out_dir = out_override or "wf_layerpcm"
    env_block = "ulimit -s unlimited\nulimit -f unlimited"

    reflection_block = ""
    if verbose_level >= 2:
        reflection_block = """
  reflection:
    enabled: false                  # LayerPCMIncludeReflection = yes/no
    # Only used if enabled: true
    td_external_fields: |
      #electric_field | ex | ey | ez | omega | "pulse"
    wave_vectors: |
      #kx | ky | kz
"""

    yml = f"""out: {out_dir}
input_dir: {input_dir}

# used by the script as the executable path
octopus_exec: <octopus-bin-path>

octopus:
  calculation_mode: gs
  from_scratch: true              # only affects the first run in each batch; later ones auto-restart
  experimental_features: true
  radius: 6*Angstrom
  spacing: 0.24*Angstrom
  units_output: eV_Angstrom
  extra_states: 10
  pseudo_set: hgh_lda

pcm:
  enabled: true
  method: pcm_direct
  static_epsilon: 1.0
  layerpcm_enabled: true

  layers:
    - thickness: 5.46*Angstrom
      mode: eq
      eps_para: 16.52
      eps_perp: 10.08
    - thickness: substrate
      mode: eq
      eps_para: 1.0
      eps_perp: 1.0

  surface:
    base_normal: [0, 0, 1]
    distance_mode: closest_atom      # ref_point | closest_atom
    distance: 3.3*Angstrom
    clearance_min: 0.0*Angstrom
    reference_point: com             # com | free
    reference_free: [0.0, 0.0, 0.0]
    recenter_xyz: com                # com | free | none
    recenter_free: [0.0, 0.0, 0.0]

  orientation:
    rotation_axis: x                 # x|y|z|custom|vector_from_atoms
    # custom_axis: [1, 0, 0]
    # axis_from_atoms: {{i: 5, j: 12}} # 1-based indices
    angles_deg: {{start: 0, stop: 0, step: 0}}   # or: {{start: 0, stop: 90, num: 6}}
    write_check_xyz: true{reflection_block}

restart_strategy:
  mode: batched                    # none | batched
  batch_size: 4
  copy_mode: copy                  # copy | symlink
  max_parallel: 0                  # 0 => no throttle, else use %max_parallel

# === SLURM settings ===
slurm:
  job_name: layerpcm_scan
  partition: standard
  time: 0-02:00:00
  nodes: 1
  ntasks_per_node: 48
  cpus_per_task: 1
  stdout: "slurm.out%j"
  stderr: "slurm.err%j"
  launch_cmd: srun             # srun | mpirun | mpiexec | "" (bare exec, no MPI wrapper)
  env_lines: |
{indent_block(env_block, 4)}

geometry_optimization:
  enabled: false                  # set true to run CalculationMode=go once per molecule before the scan
  go_method: fire                 # fire | steep | cg_fr | cg_pr | cg_bfgs | cg_bfgs2 | simplex
  go_tolerance: 1e-5*eV/Angstrom  # GOTolerance
  max_iter: 500                   # GOMaxIter
  keep_symmetry: false            # if true, constrain out-of-plane forces for planar molecules
  symmetry_plane: auto            # auto (detect from geometry) | xy | xz | yz
  planarity_tol: 0.05             # Angstrom, RMS out-of-plane deviation threshold (orientation-independent)

submit:
  chunk: 10
  sleep: 20000
"""
    Path(path).write_text(yml, encoding="utf-8")
    info(f"Template config written: {Path(path).resolve()}")

def _resolve_length_ang(block: Dict[str, Any], key: str, key_ang: str, default: str) -> str:
    """Resolve an Octopus length input (e.g. Radius, Spacing) that can be
    given either as a pre-formatted Octopus expression under `key`
    (e.g. radius: "6*Angstrom") or as a bare numeric Angstrom value under
    `key_ang` (e.g. radius_ang: 6.0), which is the form documented as
    MANDATORY in the annotated workflow templates. `key_ang` takes
    precedence if both are present.
    """
    if key_ang in block:
        return f"{float(block[key_ang])}*Angstrom"
    return str(block.get(key, default))


def cfg_from_yaml(path: Path, override_in: Optional[Path], override_out: Optional[Path]) -> WorkflowConfig:
    if yaml is None:
        die("PyYAML not installed; cannot read YAML. (pip install pyyaml)")
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        die("Top-level YAML must be a mapping")

    out = Path(override_out or raw.get("out") or "wf_layerpcm").expanduser().resolve()
    inp = Path(override_in or raw.get("input_dir") or ".").expanduser().resolve()

    oct_exec = raw.get("octopus_exec", None) or raw.get("octopus_exec", None) or raw.get("g16_exec", None)
    if not oct_exec:
        die("Missing required key: octopus_exec (or g16_exec alias)")
    oct_exec = str(oct_exec).strip()

    octo = raw.get("octopus", {}) or {}
    # Top-level "pcm:" block drives both PCM and LayerPCM settings.
    pcm_block = raw.get("pcm", {}) or {}
    pcm_enabled = bool(pcm_block.get("enabled", True))
    layerpcm_enabled = pcm_enabled and bool(pcm_block.get("layerpcm_enabled", True))

    surf = pcm_block.get("surface", {}) or {}
    reflection = pcm_block.get("reflection", {}) or {}
    orient = pcm_block.get("orientation", {}) or {}
    rs = raw.get("restart_strategy", {}) or {}
    sl = raw.get("slurm", {}) or {}

    # Layers are only required/validated when LayerPCM is active.
    if layerpcm_enabled:
        layers = pcm_block.get("layers", None)
        if not layers or not isinstance(layers, list):
            die("pcm.layers must be a non-empty list when layerpcm_enabled: true")
        if str(layers[-1].get("thickness","")).strip().lower() != "substrate":
            die("pcm.layers: last entry must have thickness: substrate")
    else:
        layers = []  # gas-phase: no layers needed
        info("PCM/LayerPCM disabled — running in gas phase")

    if layerpcm_enabled:
        distance_mode = str(surf.get("distance_mode", "ref_point")).strip().lower()
        if distance_mode not in ("ref_point", "closest_atom"):
            die("pcm.surface.distance_mode must be ref_point|closest_atom")

        distance_str = str(surf.get("distance", "3.3*Angstrom"))
        distance_A = parse_angstrom_value(distance_str)
        clearance_A = parse_angstrom_value(str(surf.get("clearance_min", "0.0*Angstrom")))
        include_reflection = bool(reflection.get("enabled", False))
        td_external_fields = str(reflection.get("td_external_fields", "")).rstrip()
        wave_vectors = str(reflection.get("wave_vectors", "")).rstrip()

        base_normal = surf.get("base_normal", [0, 0, 1])
        if not (isinstance(base_normal, list) and len(base_normal) == 3):
            die("pcm.surface.base_normal must be a 3-element list")

        reference_point = str(surf.get("reference_point", "com")).strip().lower()
        if reference_point not in ("com", "free"):
            die("pcm.surface.reference_point must be com|free")

        recenter_xyz = str(surf.get("recenter_xyz", "com")).strip().lower()
        if recenter_xyz not in ("com", "free", "none"):
            die("pcm.surface.recenter_xyz must be com|free|none")

        rotation_axis = str(orient.get("rotation_axis", "x")).strip().lower()
        if rotation_axis not in ("x", "y", "z", "custom", "vector_from_atoms"):
            die("pcm.orientation.rotation_axis must be x|y|z|custom|vector_from_atoms")

        custom_axis = None
        axis_from_atoms = None
        if rotation_axis == "custom":
            ca = orient.get("custom_axis", None)
            if not (isinstance(ca, list) and len(ca) == 3):
                die("pcm.orientation.custom_axis must be a 3-element list for rotation_axis=custom")
            custom_axis = [float(ca[0]), float(ca[1]), float(ca[2])]
        if rotation_axis == "vector_from_atoms":
            af = orient.get("axis_from_atoms", None)
            if not (isinstance(af, dict) and "i" in af and "j" in af):
                die("pcm.orientation.axis_from_atoms must be {i: <1-based>, j: <1-based>} for rotation_axis=vector_from_atoms")
            axis_from_atoms = {"i": int(af["i"]), "j": int(af["j"])}

        angles_deg = orient.get("angles_deg", {"start": 0, "stop": 0, "step": 1})
    else:
        distance_mode = "ref_point"
        distance_str = "0.0*Angstrom"
        distance_A = 0.0
        clearance_A = 0.0
        include_reflection = False
        td_external_fields = ""
        wave_vectors = ""
        base_normal = [0.0, 0.0, 1.0]
        reference_point = "com"
        recenter_xyz = "com"
        rotation_axis = "x"
        custom_axis = None
        axis_from_atoms = None
        # Gas-phase: single calculation, no tilt scan needed.
        angles_deg = [0.0]

    slurm = SlurmConfig(
        job_name=str(sl.get("job_name", "layerpcm_scan")),
        partition=str(sl.get("partition", "standard")),
        account=(str(sl["account"]) if sl.get("account") else None),
        time=str(sl.get("time", "0-02:00:00")),
        nodes=int(sl.get("nodes", 1)),
        ntasks_per_node=int(sl.get("ntasks_per_node", 48)),
        cpus_per_task=int(sl.get("cpus_per_task", 1)),
        mem_per_cpu=(str(sl["mem_per_cpu"]) if sl.get("mem_per_cpu") else None),
        stdout=str(sl.get("stdout", "slurm.out%j")),
        stderr=str(sl.get("stderr", "slurm.err%j")),
        env_lines=str(sl.get("env_lines", "ulimit -s unlimited\nulimit -f unlimited")).rstrip(),
        launch_cmd=str(sl.get("launch_cmd", "srun")).strip(),
    )

    restart = RestartStrategy(
        mode=str(rs.get("mode", "batched")).strip().lower(),
        batch_size=int(rs.get("batch_size", 4)),
        copy_mode=str(rs.get("copy_mode", "copy")).strip().lower(),
        max_parallel=int(rs.get("max_parallel", 0)),
    )
    if restart.mode not in ("none","batched"):
        die("restart_strategy.mode must be none|batched")
    if restart.batch_size <= 0:
        die("restart_strategy.batch_size must be > 0")
    if restart.copy_mode not in ("copy","symlink"):
        die("restart_strategy.copy_mode must be copy|symlink")

    pcm_static = pcm_block.get("static_epsilon", None)
    pcm_static_epsilon = None if pcm_static is None else float(pcm_static)

    # --- geometry_optimization block ---
    go_raw = raw.get("geometry_optimization", {}) or {}
    _go_method_valid = ("fire", "steep", "steep_native", "cg_fr", "cg_pr", "cg_bfgs", "cg_bfgs2", "simplex")
    _go_method = str(go_raw.get("go_method", "fire")).strip().lower()
    if _go_method not in _go_method_valid:
        die(f"geometry_optimization.go_method must be one of {_go_method_valid}, got {_go_method!r}")
    _go_sym_plane = str(go_raw.get("symmetry_plane", "auto")).strip().lower()
    if _go_sym_plane not in ("auto", "xy", "xz", "yz"):
        die("geometry_optimization.symmetry_plane must be auto|xy|xz|yz")
    geo_opt = GeometryOptConfig(
        enabled=bool(go_raw.get("enabled", False)),
        go_method=_go_method,
        go_tolerance=str(go_raw.get("go_tolerance", "1e-5*eV/Angstrom")).strip(),
        max_iter=int(go_raw.get("max_iter", 500)),
        keep_symmetry=bool(go_raw.get("keep_symmetry", False)),
        symmetry_plane=_go_sym_plane,
        planarity_tol=float(go_raw.get("planarity_tol", 0.05)),
    )

    return WorkflowConfig(
        out=out,
        input_dir=inp,
        octopus_exec=oct_exec,
        calculation_mode=str(octo.get("calculation_mode", "gs")),
        from_scratch_default=bool(octo.get("from_scratch", True)),
        experimental_features=bool(octo.get("experimental_features", True)),
        radius=_resolve_length_ang(octo, "radius", "radius_ang", "6*Angstrom"),
        spacing=_resolve_length_ang(octo, "spacing", "spacing_ang", "0.24*Angstrom"),
        units_output=str(octo.get("units_output", "eV_Angstrom")),
        extra_states=int(octo.get("extra_states", 10)),
        pseudo_set=str(octo.get("pseudo_set", "hgh_lda")),
        pcm_enabled=pcm_enabled,
        layerpcm_enabled=layerpcm_enabled,
        pcm_calculation=bool(pcm_block.get("calculation", pcm_enabled)),
        pcm_method=str(pcm_block.get("method", "pcm_direct")),
        pcm_static_epsilon=pcm_static_epsilon,
        layers=layers,
        base_normal=[float(base_normal[0]), float(base_normal[1]), float(base_normal[2])],
        distance_mode=distance_mode,
        distance=distance_str,
        distance_value_A=distance_A,
        reference_point=reference_point,
        reference_free=[float(x) for x in surf.get("reference_free", [0,0,0])],
        recenter_xyz=recenter_xyz,
        recenter_free=[float(x) for x in surf.get("recenter_free", [0,0,0])],
        rotation_axis=rotation_axis,
        custom_axis=custom_axis,
        axis_from_atoms=axis_from_atoms,
        angles_deg=angles_deg,
        write_check_xyz=bool(orient.get("write_check_xyz", True)),
        clearance_min_A=clearance_A,
        include_reflection=include_reflection,
        td_external_fields=td_external_fields,
        wave_vectors=wave_vectors,
        slurm=slurm,
        restart=restart,
        geo_opt=geo_opt,
        casida_enabled=bool(octo.get("casida_enabled", False)),
        casida_nstates=int(octo.get("casida_nstates", 50)),
        casida_energy_window=float(octo.get("casida_energy_window", 30.0)),
        casida_spin_symmetry=str(octo.get("casida_spin_symmetry", "singlet")),
        casida_theory_level=str(octo.get("casida_theory_level", "lrtddft_casida")),
    )


# ----------------------------
# inp generation
# ----------------------------
def format_layers_block(layers: List[Dict[str, Any]]) -> str:
    """Format the %LayerPCMLayers block.

    Supports two entry forms in YAML:
      - {thickness_ang: 5.46, eps_para: 16.52, eps_perp: 10.08}    # finite layer
      - {substrate, eps_para: 1.0, eps_perp: 1.0}                  # semi-infinite
        (also accepted as: thickness: substrate, or the legacy 'type: substrate' form)
    """
    out: List[str] = []
    for row in layers:
        th = str(row.get("thickness", row.get("thickness_ang", ""))).strip()
        mode = str(row.get("mode", "eq")).strip()
        epsp = row.get("eps_para", None)
        epss = row.get("eps_perp", None)
        # Accept 'substrate' shorthand: key without value means semi-infinite substrate
        if "substrate" in row and th == "":
            th = "substrate"
        # Also accept {type: substrate} legacy form
        if str(row.get("type", "")).strip().lower() == "substrate":
            th = "substrate"
        # thickness_ang: convert to Octopus form (with *Angstrom suffix)
        if th and th != "substrate" and "Angstrom" not in th and "*" not in th:
            try:
                th = f"{float(th)}*Angstrom"
            except ValueError:
                pass
        if not th or epsp is None or epss is None:
            die(f"Invalid layer row: {row} (need thickness/substrate, eps_para, eps_perp)")
        out.append(f"{th} | {mode} | {epsp} | {epss}")
    return "\n".join(out)


def build_inp(cfg: WorkflowConfig, xyz_rel: str, p: List[float], nhat: List[float], from_scratch: bool) -> str:
    lines: List[str] = []
    lines.append(f"FromScratch={'yes' if from_scratch else 'no'}")
    lines.append(f"CalculationMode={cfg.calculation_mode}")
    lines.append(f"ExperimentalFeatures={'yes' if cfg.experimental_features else 'no'}")
    lines.append(f"Radius={cfg.radius}")
    lines.append(f"Spacing={cfg.spacing}")
    lines.append(f"UnitsOutput={cfg.units_output}")
    lines.append(f"XYZCoordinates='{xyz_rel}'")
    lines.append(f"ExtraStates={cfg.extra_states}")
    lines.append(f"PseudopotentialSet={cfg.pseudo_set}")
    lines.append("")

    if cfg.pcm_calculation and cfg.pcm_enabled:
        lines.append("PCMCalculation=true")
        lines.append(f"PCMCalcMethod={cfg.pcm_method}")
        if cfg.pcm_static_epsilon is not None:
            lines.append(f"PCMStaticEpsilon={cfg.pcm_static_epsilon}")
        lines.append("")

    if cfg.layerpcm_enabled and cfg.layers:
        lines.append("LayerPCMIncludeSubstrate = yes")
        lines.append("")
        lines.append("%LayerPCMSurfacePoint")
        lines.append(f"{p[0]}*Angstrom | {p[1]}*Angstrom | {p[2]}*Angstrom")
        lines.append("%")
        lines.append("")
        lines.append("%LayerPCMSurfaceNormalVector")
        lines.append(f"{nhat[0]} | {nhat[1]} | {nhat[2]}")
        lines.append("%")
        lines.append("")
        lines.append("%LayerPCMLayers")
        lines.append(format_layers_block(cfg.layers))
        lines.append("%")
        lines.append("")
        lines.append(f"LayerPCMIncludeReflection = {'yes' if cfg.include_reflection else 'no'}")
        if cfg.include_reflection:
            if cfg.td_external_fields.strip():
                lines.append("")
                lines.append("%TDExternalFields")
                lines.extend([ln for ln in cfg.td_external_fields.splitlines() if ln.strip() and not ln.strip().startswith("#")])
                lines.append("%")
            if cfg.wave_vectors.strip():
                lines.append("")
                lines.append("%LayerPCMWaveVectors")
                lines.extend([ln for ln in cfg.wave_vectors.splitlines() if ln.strip() and not ln.strip().startswith("#")])
                lines.append("%")


    # Output block: always write matrix elements (needed for SOS beta in pp stage)
    # These produce static/ks_me_multipoles.{1,2,3} — signed dipole matrix elements
    # for all orbital pairs (OO, OV, VV). MUST be in GS inp (not Casida inp) to
    # ensure ks_me_multipoles share the same orbital basis as the GS restart.
    lines.append("%Output")
    lines.append(" matrix_elements")
    lines.append("%")
    lines.append("%OutputMatrixElements")
    lines.append(" ks_multipoles")
    lines.append("%")
    lines.append("OutputMEMultipoles= 1")
    lines.append("")

    return "\n".join(lines)


# ----------------------------
# planarity detection  (PCA best-fit plane)
# ----------------------------
def _covariance_3x3(coords: List[List[float]]) -> List[List[float]]:
    """Return the 3x3 covariance matrix of a centred point cloud (pure Python)."""
    n = len(coords)
    cx = sum(r[0] for r in coords) / n
    cy = sum(r[1] for r in coords) / n
    cz = sum(r[2] for r in coords) / n
    C = [[0.0]*3 for _ in range(3)]
    for r in coords:
        d = [r[0]-cx, r[1]-cy, r[2]-cz]
        for i in range(3):
            for j in range(3):
                C[i][j] += d[i]*d[j]
    for i in range(3):
        for j in range(3):
            C[i][j] /= n
    return C


def _jacobi_eigen_3x3(C: List[List[float]]) -> Tuple[List[float], List[List[float]]]:
    """
    Jacobi iterative eigendecomposition of a real symmetric 3×3 matrix.
    Returns (eigenvalues, eigenvectors) sorted ascending by eigenvalue.
    No external dependencies required.
    """
    import copy
    A = [row[:] for row in C]
    # V starts as identity
    V = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]

    for _ in range(100):          # at most 100 sweeps — always converges for 3×3
        # find largest off-diagonal element
        p, q = 0, 1
        for i in range(3):
            for j in range(i+1, 3):
                if abs(A[i][j]) > abs(A[p][q]):
                    p, q = i, j
        if abs(A[p][q]) < 1e-14:
            break
        # Jacobi rotation angle
        theta = 0.5 * math.atan2(2.0*A[p][q], A[q][q] - A[p][p])
        ct = math.cos(theta)
        st = math.sin(theta)
        # apply rotation to A and accumulate in V
        A_new = [row[:] for row in A]
        A_new[p][p] = ct*ct*A[p][p] - 2*ct*st*A[p][q] + st*st*A[q][q]
        A_new[q][q] = st*st*A[p][p] + 2*ct*st*A[p][q] + ct*ct*A[q][q]
        A_new[p][q] = A_new[q][p] = 0.0
        for r in range(3):
            if r != p and r != q:
                A_new[r][p] = A_new[p][r] = ct*A[r][p] - st*A[r][q]
                A_new[r][q] = A_new[q][r] = st*A[r][p] + ct*A[r][q]
        A = A_new
        V_new = [row[:] for row in V]
        for r in range(3):
            V_new[r][p] =  ct*V[r][p] - st*V[r][q]
            V_new[r][q] =  st*V[r][p] + ct*V[r][q]
        V = V_new

    evals = [A[i][i] for i in range(3)]
    evecs = [[V[r][i] for r in range(3)] for i in range(3)]  # column i of V
    # sort ascending
    order = sorted(range(3), key=lambda i: evals[i])
    return [evals[i] for i in order], [evecs[i] for i in order]


def _rms_out_of_plane(coords: List[List[float]], normal: List[float]) -> float:
    """RMS distance of atoms from the best-fit plane (whose normal is `normal`)."""
    n = len(coords)
    cx = sum(r[0] for r in coords) / n
    cy = sum(r[1] for r in coords) / n
    cz = sum(r[2] for r in coords) / n
    centre = [cx, cy, cz]
    rms2 = sum(dot(sub(r, centre), normal)**2 for r in coords) / n
    return math.sqrt(rms2)


def detect_plane_normal(coords: List[List[float]],
                        tol: float = 0.05) -> Optional[str]:
    """
    PCA-based planarity detection — orientation-independent.

    Fits the best-fit plane to all atomic positions via eigendecomposition of
    the 3×3 coordinate covariance matrix.  The eigenvector with the *smallest*
    eigenvalue is the plane normal.

    `tol` is the RMS out-of-plane deviation threshold in Ångström.
    Physical meaning: average distance of atoms from the best-fit plane.
    Typical values:
      • benzene optimised      ~ 0.000 Å  (perfect)
      • coronene / porphyrin   ~ 0.001 Å
      • slightly distorted ring ~ 0.01–0.03 Å
      • boat cyclohexane       ~ 0.3 Å  (not planar)

    Returns the *closest cardinal axis* (x/y/z) to the best-fit plane normal
    if RMS < tol, otherwise None.  The cardinal-axis snapping means the
    GOConstraints block always constrains a clean x, y, or z direction.
    If the true normal is far from all three axes (oblique plane), a warning
    is printed and None is returned — the user should set symmetry_plane
    explicitly in that case.
    """
    if len(coords) < 3:
        return None

    C = _covariance_3x3(coords)
    evals, evecs = _jacobi_eigen_3x3(C)

    # evecs[0] corresponds to the smallest eigenvalue = plane normal
    normal = evecs[0]
    n_len = norm(normal)
    if n_len < 1e-12:
        return None
    normal = [x / n_len for x in normal]

    rms = _rms_out_of_plane(coords, normal)
    if rms >= tol:
        return None   # not planar

    # Snap to closest cardinal axis
    axes = {"x": [1.0, 0.0, 0.0], "y": [0.0, 1.0, 0.0], "z": [0.0, 0.0, 1.0]}
    best_axis, best_cos = None, -1.0
    for name, avec in axes.items():
        c = abs(dot(normal, avec))
        if c > best_cos:
            best_cos, best_axis = c, name

    # Warn if the normal is not well-aligned with any cardinal axis
    # (cos > ~0.97 means < 15° off-axis)
    if best_cos < 0.97:
        warn(
            f"Molecule is planar (RMS={rms:.4f} A) but the best-fit plane normal "
            f"{[f'{x:.3f}' for x in normal]} is not well-aligned with any "
            f"Cartesian axis (best alignment: {best_axis}, cos={best_cos:.3f}). "
            "Set symmetry_plane: xy|xz|yz explicitly in the config."
        )
        return None

    return best_axis


# ----------------------------
# GO inp generation
# ----------------------------
def build_inp_go(cfg: WorkflowConfig, xyz_rel: str,
                 coords: List[List[float]], from_scratch: bool = True) -> str:
    """
    Build the Octopus inp file for CalculationMode=go (gas-phase geometry optimisation).
    PCM/LayerPCM blocks are intentionally omitted: the GO step is always gas-phase.
    The optimised geometry is then re-centred and fed into the scan calculations.
    """
    go = cfg.geo_opt
    lines: List[str] = []
    lines.append(f"FromScratch={'yes' if from_scratch else 'no'}")
    lines.append("CalculationMode = go")
    lines.append(f"ExperimentalFeatures={'yes' if cfg.experimental_features else 'no'}")
    lines.append(f"Radius={cfg.radius}")
    lines.append(f"Spacing={cfg.spacing}")
    lines.append(f"UnitsOutput={cfg.units_output}")
    lines.append(f"XYZCoordinates='{xyz_rel}'")
    lines.append(f"ExtraStates={cfg.extra_states}")
    lines.append(f"PseudopotentialSet={cfg.pseudo_set}")
    lines.append("")
    lines.append(f"GOMethod = {go.go_method}")
    lines.append(f"GOTolerance = {go.go_tolerance}")
    lines.append(f"GOMaxIter = {go.max_iter}")
    lines.append("")

    # --- symmetry / planarity constraint ---
    if go.keep_symmetry:
        plane = go.symmetry_plane
        if plane == "auto":
            plane = detect_plane_normal(coords, tol=go.planarity_tol)
            if plane is None:
                warn(
                    "geometry_optimization.keep_symmetry=true but molecule does not appear "
                    f"planar (planarity_tol={go.planarity_tol} A). No GOConstraints written. "
                    "Set symmetry_plane: xy|xz|yz explicitly to override."
                )
            else:
                info(f"  Auto-detected plane normal: {plane.upper()} "
                     f"-> constraining all atoms in {plane.upper()} direction.")

        if plane is not None and plane in ("x", "y", "z"):
            dir_idx = {"x": 1, "y": 2, "z": 3}[plane]
            plane_name = {"x": "YZ", "y": "XZ", "z": "XY"}[plane]
            lines.append(f"# Keep {plane_name} molecular plane: freeze all {plane.upper()} forces")
            lines.append("%GOConstraints")
            for atom_idx in range(1, len(coords) + 1):
                lines.append(f"  {atom_idx} | {dir_idx}")
            lines.append("%")
            lines.append("")

    return "\n".join(lines)


# ----------------------------
# orientation geometry
# ----------------------------
def recenter_coords(cfg: WorkflowConfig, elems: List[str], coords: List[List[float]]) -> List[List[float]]:
    if cfg.recenter_xyz == "none":
        return [r[:] for r in coords]
    if cfg.recenter_xyz == "com":
        c = compute_com(elems, coords)
        return [sub(r, c) for r in coords]
    if cfg.recenter_xyz == "free":
        c = cfg.recenter_free
        return [sub(r, c) for r in coords]
    die(f"Unknown recenter_xyz: {cfg.recenter_xyz}")
    return coords


def get_reference_point(cfg: WorkflowConfig, elems: List[str], coords: List[List[float]]) -> List[float]:
    if cfg.reference_point == "com":
        return compute_com(elems, coords)
    if cfg.reference_point == "free":
        return cfg.reference_free
    die(f"Unknown reference_point: {cfg.reference_point}")
    return [0.0,0.0,0.0]


def get_rotation_axis(cfg: WorkflowConfig, coords: List[List[float]]) -> List[float]:
    if cfg.rotation_axis == "x":
        return [1.0,0.0,0.0]
    if cfg.rotation_axis == "y":
        return [0.0,1.0,0.0]
    if cfg.rotation_axis == "z":
        return [0.0,0.0,1.0]
    if cfg.rotation_axis == "custom":
        if cfg.custom_axis is None:
            die("rotation_axis=custom requires orientation.custom_axis")
        return cfg.custom_axis
    if cfg.rotation_axis == "vector_from_atoms":
        if not cfg.axis_from_atoms:
            die("rotation_axis=vector_from_atoms requires orientation.axis_from_atoms")
        i = int(cfg.axis_from_atoms["i"]) - 1
        j = int(cfg.axis_from_atoms["j"]) - 1
        if not (0 <= i < len(coords) and 0 <= j < len(coords)):
            die(f"axis_from_atoms out of range: i={i+1}, j={j+1}, natoms={len(coords)}")
        return sub(coords[j], coords[i])
    die(f"Unknown rotation_axis: {cfg.rotation_axis}")
    return [1.0,0.0,0.0]


def signed_dist_to_plane(r: List[float], p: List[float], nhat: List[float]) -> float:
    return dot(sub(r, p), nhat)


def compute_surface_point_and_normal(cfg: WorkflowConfig,
                                     coords: List[List[float]],
                                     theta_deg: float,
                                     axis_vec: List[float],
                                     r_ref: List[float]) -> Tuple[List[float], List[float], float]:
    """
    distance_mode:
      - ref_point (default): keep r_ref-to-plane distance fixed at d
            p = r_ref - d * n
      - closest_atom: keep closest-atom-to-plane distance fixed at d
            start with p0 = r_ref - d * n, then shift along n so that min_i (r_i - p)·n = d
    """
    R = rodrigues(axis_vec, math.radians(theta_deg))
    n0 = unit(cfg.base_normal)
    nhat = unit(mat_vec(R, n0))

    d = cfg.distance_value_A
    p = sub(r_ref, mul(d, nhat))
    smin = min(signed_dist_to_plane(r, p, nhat) for r in coords)

    if cfg.distance_mode == "closest_atom":
        delta = d - smin
        p = sub(p, mul(delta, nhat))
        smin = min(signed_dist_to_plane(r, p, nhat) for r in coords)

    return p, nhat, smin



def build_casida_inp(cfg: "WorkflowConfig") -> str:
    """Build the Octopus inp file for a Casida TDDFT calculation.

    The Casida run is launched from the same tilt directory as the converged
    GS calculation so Octopus can read restart/gs without copying or linking
    restart data.  The generated Casida input is stored as inp.casida and is
    copied to inp only for the duration of the Casida run.

    The caller must ensure the GS run has finished before submitting the
    Casida job.  The recommended workflow is:
        1. Run GS array (run_array.slurm)
        2. Run Casida array (run_casida.slurm, dependency on GS)

    Casida output files:
        casida                     — state energies, transition dipoles, f
        eps_diff                   — single-particle transitions
        casida_excitations/        — per-state eigenvectors (00001, 00002, ...)
        octopus.casida.out         — Casida stdout/stderr log
    """
    spin = str(cfg.casida_spin_symmetry).lower()

    lines: list[str] = [
        # FromScratch=yes means redo the Casida diagonalisation even if a
        # Casida restart exists; the GS wavefunctions are always read from the
        # GS restart directory (../restart/gs/ relative to the casida/ subdir).
        "FromScratch=yes",
        "CalculationMode=casida",
        f"ExperimentalFeatures={'yes' if cfg.experimental_features else 'no'}",
        f"Radius={cfg.radius}",
        f"Spacing={cfg.spacing}",
        f"UnitsOutput={cfg.units_output}",
        f"XYZCoordinates='geo.xyz'",
        f"ExtraStates={cfg.extra_states}",
        f"PseudopotentialSet={cfg.pseudo_set}",
        "",
        # Energy window for the Casida active space.
        # CasidaKSEnergyWindow selects all KS transitions below this energy.
        f"CasidaKSEnergyWindow  = {cfg.casida_energy_window}*eV",
        # Number of excited states to print in casida_excitations/.
        f"CasidaPrintExcitations= \"1-{cfg.casida_nstates}\"",
        "",
        # CasidaWriteTransitions = yes writes casida_excitations/NNNNN with
        # the F_ia eigenvectors needed by beta_sos_casida().
        "# CasidaWriteTransitions is enabled by CasidaPrintExcitations above.",
        "",
        # NOTE: OutputMatrixElements ks_multipoles is NOT repeated here.
        # It belongs in the GS inp so ks_me_multipoles.{1,2,3} are in static/
        # using the same orbital basis as the Casida restart.
    ]

    if spin in ("singlet", "both"):
        lines.append("CasidaCalcSinglet = yes")
    if spin in ("triplet", "both"):
        lines.append("CasidaCalcTriplet = yes")
    if spin == "singlet":
        lines.append("CasidaCalcTriplet = no")

    lines.append("")
    return "\n".join(lines)


def write_check_xyz(elems: List[str],
                    coords: List[List[float]],
                    theta_deg: float,
                    p: List[float],
                    nhat: List[float],
                    smin: float,
                    out_path: Path) -> None:
    # shift so surface point is origin
    coords_t = [sub(r, p) for r in coords]
    # rotate so nhat -> +z
    Q = rotation_align(nhat, [0.0,0.0,1.0])
    coords_c = [mat_vec(Q, r) for r in coords_t]
    min_z = min(r[2] for r in coords_c)
    comment = f"theta_deg={theta_deg:.6f}  min_signed_dist={smin:.6f}A  min_z={min_z:.6f}A  normal->(0,0,1)"
    write_xyz(out_path, elems, coords_c, comment=comment)


# ----------------------------
# SLURM scripts
# ----------------------------
def write_run_array_slurm(cfg: WorkflowConfig, out_root: Path, n_tasks: int) -> None:
    s = cfg.slurm
    rs = cfg.restart
    array_range = f"0-{n_tasks-1}"
    if rs.max_parallel and rs.max_parallel > 0:
        array_range = f"{array_range}%{rs.max_parallel}"

    script: List[str] = []
    script.append("#!/bin/bash -l")
    script.append(f"#SBATCH --job-name={s.job_name}")
    script.append(f"#SBATCH --partition={s.partition}")
    if getattr(s, "account", None):
        script.append(f"#SBATCH --account={s.account}")
    script.append(f"#SBATCH --time={s.time}")
    script.append(f"#SBATCH --nodes={s.nodes}")
    script.append(f"#SBATCH --ntasks-per-node={s.ntasks_per_node}")
    script.append(f"#SBATCH --cpus-per-task={s.cpus_per_task}")
    if getattr(s, "mem_per_cpu", None):
        script.append(f"#SBATCH --mem-per-cpu={s.mem_per_cpu}")
 #  script.append(f"#SBATCH --gres={s.gres}")
    def _abs_log(template: str, token: str) -> str:
        """Return absolute log path — prepend out_root if template is relative."""
        t = template.replace("%j", token)
        p = Path(t)
        return str(out_root / p) if not p.is_absolute() else t

    script.append(f"#SBATCH --output={_abs_log(s.stdout, '%A_%a')}")
    script.append(f"#SBATCH --error={_abs_log(s.stderr, '%A_%a')}")
    script.append(f"#SBATCH --array={array_range}")
    script.append("")
    script.append(s.env_lines.rstrip())
    script.append("")
    script.append(f'OCTOPUS="{cfg.octopus_exec}"')
    script.append(f'COPY_MODE="{rs.copy_mode}"')
    script.append(f'CASIDA_ENABLED="{1 if cfg.casida_enabled else 0}"')
    script.append(f'ROOT="{out_root}"  # absolute path set at generation time')
    script.append('cd "$ROOT"')
    script.append("")
    done_re = 'Calculation[[:space:]]+ended[[:space:]]+on|Walltime[[:space:]]*:|Calculation[[:space:]]+finished|Total[[:space:]]+time[[:space:]]*:|End[[:space:]]+of[[:space:]]+(run|calculation)|finished[[:space:]]+successfully|(^|[[:space:]])Bye([[:space:]]|$)'
    script.append('is_done() {')
    script.append(f'  [[ -f "$1" ]] && grep -qiE "{done_re}" "$1"')
    script.append('}')
    script.append("")
    script.append('JOB_LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$ROOT/array_jobs.list")')
    script.append('if [[ -z "$JOB_LINE" ]]; then echo "[ERROR] No line for task $SLURM_ARRAY_TASK_ID" >&2; exit 2; fi')
    script.append('read -r -a FIELDS <<< "$JOB_LINE"')
    script.append('MOL="${FIELDS[0]}"')
    script.append('BATCH="${FIELDS[1]}"')
    script.append('DIRS=("${FIELDS[@]:2}")')
    script.append('echo "[INFO] MOL=$MOL  BATCH=$BATCH  NDIRS=${#DIRS[@]}"')
    script.append("")
    script.append('PREV=""')
    script.append('for D in "${DIRS[@]}"; do')
    script.append('  RUN_DIR="$ROOT/$D"')
    script.append('  echo "[INFO] Running: $RUN_DIR"')
    script.append('  cd "$RUN_DIR"')
    script.append('  # restart-safe: skip completed runs')
    script.append('  if is_done octopus.out; then')
    script.append('    echo "[SKIP] already finished: $RUN_DIR"')
    script.append('  else')
    script.append('    if [[ -n "$PREV" ]]; then')
    script.append('      sed -i.bak -E "s/^FromScratch=.*/FromScratch=no/" inp || true')
    script.append('      rm -rf restart 2>/dev/null || true')
    script.append('      if [[ "$COPY_MODE" == "symlink" ]]; then')
    script.append('        ln -s "$ROOT/$PREV/restart" restart || true')
    script.append('      else')
    script.append('        if [[ -d "$ROOT/$PREV/restart" ]]; then cp -a "$ROOT/$PREV/restart" ./restart; fi')
    script.append('      fi')
    script.append('    else')
    script.append('      sed -i.bak -E "s/^FromScratch=.*/FromScratch=yes/" inp || true')
    script.append('    fi')
    gs_launch = f'    {s.launch_cmd} "$OCTOPUS" > octopus.out 2>&1' if s.launch_cmd else '    "$OCTOPUS" > octopus.out 2>&1'
    script.append(gs_launch)
    script.append('    GS_RC=$?')
    script.append('    if [[ $GS_RC -ne 0 ]]; then echo "[ERROR] GS failed with rc=$GS_RC: $RUN_DIR" >&2; exit $GS_RC; fi')
    script.append('    if ! is_done octopus.out; then echo "[ERROR] GS did not finish cleanly: $RUN_DIR" >&2; exit 3; fi')
    script.append('  fi')
    script.append('  if [[ "$CASIDA_ENABLED" == "1" ]]; then')
    script.append('    if [[ ! -f "$RUN_DIR/inp.casida" ]]; then echo "[ERROR] Missing Casida inp: $RUN_DIR/inp.casida" >&2; exit 4; fi')
    script.append('    if is_done "$RUN_DIR/octopus.casida.out" || is_done "$RUN_DIR/casida/octopus.out"; then')
    script.append('      echo "[SKIP] Casida already finished: $RUN_DIR"')
    script.append('    else')
    script.append('      echo "[INFO] Running Casida: $RUN_DIR"')
    script.append('      cd "$RUN_DIR"')
    script.append('      if [[ -d casida ]]; then')
    script.append('        LEGACY_CASIDA_DIR="casida_legacy_$(date +%Y%m%d%H%M%S)"')
    script.append('        echo "[INFO] Moving legacy Casida subdir to $LEGACY_CASIDA_DIR"')
    script.append('        mv casida "$LEGACY_CASIDA_DIR"')
    script.append('      fi')
    script.append('      cp -f inp.gs inp 2>/dev/null || true')
    script.append('      cp -f inp inp.gs')
    script.append('      cp -f inp.casida inp')
    casida_launch = f'      {s.launch_cmd} "$OCTOPUS" > octopus.casida.out 2>&1' if s.launch_cmd else '      "$OCTOPUS" > octopus.casida.out 2>&1'
    script.append(casida_launch)
    script.append('      CASIDA_RC=$?')
    script.append('      cp -f inp.gs inp')
    script.append('      if [[ $CASIDA_RC -ne 0 ]]; then echo "[ERROR] Casida failed with rc=$CASIDA_RC: $RUN_DIR" >&2; exit $CASIDA_RC; fi')
    script.append('      if ! is_done "$RUN_DIR/octopus.casida.out"; then echo "[ERROR] Casida did not finish cleanly: $RUN_DIR" >&2; exit 5; fi')
    script.append('    fi')
    script.append('  fi')
    script.append('  cd "$ROOT"')
    script.append('  PREV="$D"')
    script.append('done')
    script.append('echo "[DONE] task $SLURM_ARRAY_TASK_ID"')

    p = out_root / "run_array.slurm"
    p.write_text("\n".join(script) + "\n")
    os.chmod(p, 0o755)


def write_go_jobs_list(out_root: Path, go_jobs: List[Dict[str, Any]]) -> None:
    """Write go_jobs.list: one line per molecule — molecule_name  relative_go_dir"""
    p = out_root / "go_jobs.list"
    with p.open("w", encoding="utf-8") as f:
        for j in go_jobs:
            f.write(j["molecule"] + " " + j["go_rel_dir"] + "\n")


def write_run_go_slurm(cfg: WorkflowConfig, out_root: Path, n_mols: int) -> None:
    """
    SLURM array script that runs one geometry optimisation per molecule.
    After the GO run completes it calls reprocess_opt.py to:
      1. Locate the optimised geometry (min.xyz or last geom/go.*.xyz)
      2. Re-centre it (same recipe as the main workflow)
      3. Copy it as geo.xyz into every tilt directory for that molecule
    """
    s = cfg.slurm
    go = cfg.geo_opt
    array_range = f"0-{n_mols-1}"

    script: List[str] = []
    script.append("#!/bin/bash -l")
    script.append(f"#SBATCH --job-name={s.job_name}_go")
    script.append(f"#SBATCH --partition={s.partition}")
    if getattr(s, "account", None):
        script.append(f"#SBATCH --account={s.account}")
    script.append(f"#SBATCH --time={s.time}")
    script.append(f"#SBATCH --nodes={s.nodes}")
    script.append(f"#SBATCH --ntasks-per-node={s.ntasks_per_node}")
    script.append(f"#SBATCH --cpus-per-task={s.cpus_per_task}")
    if getattr(s, "mem_per_cpu", None):
        script.append(f"#SBATCH --mem-per-cpu={s.mem_per_cpu}")
    # For array jobs use %A (array job ID) + %a (task index) so each task gets
    # its own log file.  Replace any %j token the user put in their template;
    # if the template already uses %A/%a leave it untouched.
    def _array_log(template: str, suffix: str) -> str:
        s_ = template.replace("%j", "%A_%a")
        # insert _go suffix before the extension (or at the end)
        dot = s_.rfind(".")
        base = (s_[:dot] + suffix + s_[dot:]) if dot > 0 else (s_ + suffix)
        # make absolute so log lands in out_root regardless of submit dir
        p = Path(base)
        return str(out_root / p) if not p.is_absolute() else base

    script.append(f"#SBATCH --output={_array_log(s.stdout, '_go')}")
    script.append(f"#SBATCH --error={_array_log(s.stderr, '_go')}")
    script.append(f"#SBATCH --array={array_range}")
    script.append("")
    script.append(s.env_lines.rstrip())
    script.append("")
    script.append(f'OCTOPUS="{cfg.octopus_exec}"')
    script.append(f'ROOT="{out_root}"  # absolute path set at generation time')
    script.append('cd "$ROOT"')
    script.append("")
    script.append('JOB_LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$ROOT/go_jobs.list")')
    script.append('if [[ -z "$JOB_LINE" ]]; then echo "[ERROR] No GO line for task $SLURM_ARRAY_TASK_ID" >&2; exit 2; fi')
    script.append('read -r MOL GO_REL_DIR <<< "$JOB_LINE"')
    script.append('GO_DIR="$ROOT/$GO_REL_DIR"')
    script.append('echo "[INFO] GO: mol=$MOL  dir=$GO_DIR"')
    script.append("")
    script.append('# Skip if already finished')
    script.append('if [[ -f "$GO_DIR/octopus.out" ]] && grep -qiE "Calculation[[:space:]]+ended[[:space:]]+on|Walltime[[:space:]]*:|Calculation[[:space:]]+finished|Total[[:space:]]+time[[:space:]]*:|End[[:space:]]+(run|calculation)|finished[[:space:]]+successfully|(^|[[:space:]])Bye([[:space:]]|$)" "$GO_DIR/octopus.out"; then')
    script.append('  echo "[SKIP] GO already finished: $GO_DIR"')
    script.append('else')
    script.append('  cd "$GO_DIR"')
    go_launch = f'  {s.launch_cmd} "$OCTOPUS" > octopus.out 2>&1' if s.launch_cmd else '  "$OCTOPUS" > octopus.out 2>&1'
    script.append(go_launch)
    script.append('  cd "$ROOT"')
    script.append('fi')
    script.append("")
    script.append('# Post-process: re-centre optimised geometry and distribute to all tilt dirs')
    script.append('python3 "$ROOT/reprocess_opt.py" --mol "$MOL" --root "$ROOT"')
    script.append('echo "[DONE] GO task $SLURM_ARRAY_TASK_ID ($MOL)"')

    p = out_root / "run_go.slurm"
    p.write_text("\n".join(script) + "\n")
    os.chmod(p, 0o755)


def write_reprocess_opt_py(out_root: Path) -> None:
    """
    Write a self-contained helper script (reprocess_opt.py) into the workflow root.
    Called by run_go.slurm after each geometry optimisation run.  It:
      1. Finds the Octopus-optimised geometry in <mol>/go/ (min.xyz or last geom/go.*.xyz)
      2. Re-centres it (COM to origin)
      3. Copies the result as geo.xyz into every tilt_* directory of the molecule
    """
    script = '''#!/usr/bin/env python3
"""
reprocess_opt.py  —  post-GO geometry distributor (auto-generated by wf_gen.py)

Usage (called by run_go.slurm):
  python3 reprocess_opt.py --mol <mol_name> --root <workflow_root>

What it does
------------
1.  Locates the optimised geometry produced by Octopus in <mol>/go/:
      - Prefers min.xyz (written by Octopus when GOMethod=fire or cg_*)
      - Falls back to the last file in geom/go.*.xyz (step trajectory)
2.  Re-centres the geometry so the centre of mass is at the origin
    (same COM recipe as wf_gen.py).
3.  Copies the re-centred geometry as geo.xyz into every tilt_* directory
    found under <mol>/, replacing the placeholder written at workflow
    generation time.
"""
import argparse
import glob
import math
import sys
from pathlib import Path


MASSES = {
    "H": 1.0079, "C": 12.0107, "N": 14.0067, "O": 15.999, "F": 18.998,
    "P": 30.9738, "S": 32.065, "Cl": 35.453, "Br": 79.904, "I": 126.904,
    "Si": 28.085, "B": 10.811, "Li": 6.941, "Na": 22.99, "K": 39.098,
    "Mg": 24.305, "Al": 26.982, "Ca": 40.078, "Zn": 65.38,
    "Se": 78.971, "Au": 196.967, "W": 183.84,
}


def die(msg):
    print(f"[ERROR] {msg}", file=sys.stderr)
    raise SystemExit(1)


def read_xyz(path):
    lines = Path(path).read_text(errors="replace").strip().splitlines()
    n = int(lines[0].strip())
    comment = lines[1]
    elems, coords = [], []
    for row in lines[2:2+n]:
        p = row.split()
        elems.append(p[0])
        coords.append([float(p[1]), float(p[2]), float(p[3])])
    return elems, coords, comment


def write_xyz(path, elems, coords, comment=""):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out = [str(len(elems)), comment]
    for e, r in zip(elems, coords):
        out.append(f"{e}  {r[0]: .10f}  {r[1]: .10f}  {r[2]: .10f}")
    Path(path).write_text("\n".join(out) + "\n")


def com_centre(elems, coords):
    tot, c = 0.0, [0.0, 0.0, 0.0]
    for e, r in zip(elems, coords):
        w = MASSES.get(e, 12.0)
        tot += w
        c[0] += w*r[0]; c[1] += w*r[1]; c[2] += w*r[2]
    cx, cy, cz = c[0]/tot, c[1]/tot, c[2]/tot
    return [[r[0]-cx, r[1]-cy, r[2]-cz] for r in coords]


def find_opt_xyz(go_dir):
    """Return path to optimised geometry, or None if not found."""
    # 1) min.xyz — written by Octopus after successful GO
    p = go_dir / "min.xyz"
    if p.exists():
        return p
    # 2) last step in geom/go.*.xyz trajectory
    geom_files = sorted((go_dir / "geom").glob("go.*.xyz")) if (go_dir / "geom").exists() else []
    if geom_files:
        return geom_files[-1]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mol", required=True)
    ap.add_argument("--root", required=True)
    args = ap.parse_args()

    root = Path(args.root).resolve()
    mol  = args.mol
    go_dir = root / mol / "go"

    if not go_dir.is_dir():
        die(f"GO directory not found: {go_dir}")

    opt_xyz = find_opt_xyz(go_dir)
    if opt_xyz is None:
        die(
            f"Optimised geometry not found in {go_dir}.\n"
            "Expected min.xyz or geom/go.*.xyz — check that the GO run completed."
        )

    print(f"[INFO] Found optimised geometry: {opt_xyz}")
    elems, coords_raw, comment = read_xyz(opt_xyz)
    coords_centred = com_centre(elems, coords_raw)
    print(f"[INFO] Re-centred {len(elems)} atoms (COM -> origin)")

    # Distribute to every tilt_* directory. Prefer the tilt-centric layout
    # (<mol>/tilt_XXX/) but keep legacy <mol>/gs/tilt_XXX/ support.
    mol_dir = root / mol
    tilt_dirs = sorted(mol_dir.glob("tilt_*")) if mol_dir.is_dir() else []
    if not tilt_dirs:
        gs_dir = mol_dir / "gs"
        tilt_dirs = sorted(gs_dir.glob("tilt_*")) if gs_dir.is_dir() else []
    if not tilt_dirs:
        die(f"No tilt_* directories found under {mol_dir} or {mol_dir / 'gs'}")

    for td in tilt_dirs:
        dest = td / "geo.xyz"
        write_xyz(dest, elems, coords_centred, comment=f"opt_from={opt_xyz.name}")
        print(f"[INFO]   -> {dest}")

    print(f"[INFO] Done: distributed optimised geometry to {len(tilt_dirs)} tilt directories.")


if __name__ == "__main__":
    main()
'''
    p = out_root / "reprocess_opt.py"
    p.write_text(script.lstrip() + "\n")
    os.chmod(p, 0o755)


def write_submit_array(out_root: Path, has_geo_opt: bool = False) -> None:
    """
    Write submit_array.sh (or submit_all.sh when GO is enabled).

    When has_geo_opt=True the script:
      1. Submits run_go.slurm  → captures $GO_JOBID
      2. Submits run_array.slurm with --dependency=afterok:$GO_JOBID
    This guarantees that geometry optimisations complete before any GS scan starts.
    """
    if has_geo_opt:
        lines = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            'ROOT="$(cd "$(dirname "$0")" && pwd)"',
            "",
            'echo "[INFO] Submitting GO array: $ROOT/run_go.slurm"',
            'GO_JOBID=$(sbatch --parsable "$ROOT/run_go.slurm")',
            'echo "[INFO] GO job ID: $GO_JOBID"',
            "",
            'echo "[INFO] Submitting GS scan array (dependency=afterok:$GO_JOBID): $ROOT/run_array.slurm"',
            'sbatch --dependency=afterok:$GO_JOBID "$ROOT/run_array.slurm"',
        ]
        fname = "submit_all.sh"
    else:
        lines = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            'ROOT="$(cd "$(dirname "$0")" && pwd)"',
            'echo "[INFO] Submitting SLURM array: $ROOT/run_array.slurm"',
            'sbatch "$ROOT/run_array.slurm"',
        ]
        fname = "submit_array.sh"

    p = out_root / fname
    p.write_text("\n".join(lines) + "\n")
    os.chmod(p, 0o755)




def write_status_py(out_root: Path) -> None:
    """Write a SLURM-aware status monitor script into the workflow root.

    This version classifies each tilt_* directory using:
      1) Per-tilt octopus.out completion markers (primary truth)
      2) Strong failure markers in octopus.out
      3) Non-empty slurm.err* files for the SLURM job(s) that referenced a tilt (hard crash signal)
      4) Otherwise: RUNNING if started, PENDING if not started

    It also parses slurm.out* to map which SLURM log referenced which tilt, using lines like:
      [INFO] Running: /abs/path/to/.../tilt_080
    """
    # --- Write status.py (generated) ---
    status_py = r'''
#!/usr/bin/env python3
"""
status.py (LayerPCM workflow status; SLURM-aware)

Classification per tilt directory (tilt_XXX):

DONE:
  - tilt_XXX/octopus.out contains "Calculation ended on" OR "Walltime:"

FAILED:
  - strong fatal markers in tilt_XXX/octopus.out (FATAL, MPI_Abort, segfault, SCF not converged, ...)
  - OR the SLURM stderr file (slurm.err*) for the task that referenced this tilt is non-empty
    (mapping is inferred from slurm.out* lines: "[INFO] Running: /.../tilt_XXX")

RUNNING:
  - tilt_XXX/octopus.out exists but is not DONE/FAILED
  - OR tilt referenced in slurm.out* but octopus.out not created yet

PENDING:
  - no octopus.out and not referenced in any slurm.out*

Usage:
  python status.py --root ./
  python status.py --root ./ --details
  python status.py --root ./ --details --only FAILED
  python status.py --root ./ --watch 2
"""

from __future__ import annotations

import argparse
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DONE_PATTERNS = [
    re.compile(r"Calculation ended on", re.IGNORECASE),
    re.compile(r"\bWalltime\s*:", re.IGNORECASE),
]

FAIL_PATTERNS = [
    re.compile(r"\bFATAL\b", re.IGNORECASE),
    re.compile(r"Segmentation fault", re.IGNORECASE),
    re.compile(r"Floating point exception", re.IGNORECASE),
    re.compile(r"\bMPI_Abort\b", re.IGNORECASE),
    re.compile(r"\bAbort(?:ing)?\b", re.IGNORECASE),
    re.compile(r"SCF.*(?:did\s+not\s+converge|not\s+converged|failed|diverg)", re.IGNORECASE),
    re.compile(r"^\s*ERROR\b", re.IGNORECASE),
    re.compile(r"\bERROR:\b", re.IGNORECASE),
]

FAIL_FALSE_POSITIVE = [
    re.compile(r"error\s+estimate", re.IGNORECASE),
    re.compile(r"estimated\s+error", re.IGNORECASE),
    re.compile(r"relative\s+error", re.IGNORECASE),
]

SLURM_RUNNING_RE = re.compile(r"^\[INFO\]\s+Running(?:\s+Casida)?:\s+(?P<path>.+?)\s*$")

@dataclass
class RunStatus:
    state: str
    reason: str = ""


def _read_tail(path: Path, max_bytes: int = 4_000_000) -> str:
    """Read up to max_bytes from the end of a file. Large default to avoid
    missing the completion marker in long Octopus outputs."""
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            start = max(0, size - max_bytes)
            f.seek(start, os.SEEK_SET)
            return f.read().decode("utf-8", errors="replace")
    except Exception:
        return ""


def _looks_done(text: str) -> bool:
    return any(p.search(text) for p in DONE_PATTERNS)


def _looks_failed(text: str) -> Optional[str]:
    for line in text.splitlines():
        l = line.strip()
        if not l:
            continue
        if any(fp.search(l) for fp in FAIL_FALSE_POSITIVE):
            continue
        for p in FAIL_PATTERNS:
            if p.search(l):
                return l[:200]
    return None


def find_tilt_dirs(root: Path) -> List[Path]:
    out: List[Path] = []
    for p in root.rglob("tilt_*"):
        if p.is_dir() and (p / "inp").exists():
            out.append(p)
    out.sort()
    return out



def parse_slurm_out(root: Path) -> Dict[str, str]:
    """
    Map tilt_dir_realpath -> slurm_jobid extracted from slurm.out<jobid> filename.
    Only reads the most recent log file per task index to avoid stale entries
    from previous (re)submissions polluting the RUNNING detection.
    """
    # Group files by task index (the part after _), keep only the newest per task
    # Filename formats: slurm.out<jobid>  or  slurm.out<arrayid>_<taskid>
    task_to_file: Dict[str, Path] = {}  # task_key -> most recent file
    for f in root.glob("slurm.out*"):
        mjob = re.search(r"slurm\.out(\d+)(?:_(\d+))?$", f.name)
        if not mjob:
            continue
        task_key = mjob.group(2) if mjob.group(2) else "0"  # task index or "0" for non-array
        prev = task_to_file.get(task_key)
        if prev is None or f.stat().st_mtime > prev.stat().st_mtime:
            task_to_file[task_key] = f

    mapping: Dict[str, str] = {}
    for f in task_to_file.values():
        mjob = re.search(r"slurm\.out(\d+(?:_\d+)?)", f.name)
        jobid = mjob.group(1) if mjob else ""
        try:
            txt = f.read_text(errors="replace")
        except Exception:
            continue
        for line in txt.splitlines():
            m = SLURM_RUNNING_RE.match(line.strip())
            if not m:
                continue
            p = m.group("path").strip()
            rp = os.path.realpath(p)
            mapping[rp] = jobid
    return mapping


def slurm_err_nonempty(root: Path, jobid: str) -> bool:
    if not jobid:
        return False
    for f in root.glob(f"slurm.err{jobid}*"):
        try:
            if f.is_file() and f.stat().st_size > 0:
                return True
        except Exception:
            continue
    return False


def classify_log(run_dir: Path, log_name: str, tilt2jobid: Dict[str, str], root: Path) -> RunStatus:
    """Classify one calculation stage in a tilt directory."""
    rp = os.path.realpath(str(run_dir))
    jobid = tilt2jobid.get(rp, "")

    outp = run_dir / log_name
    if not outp.exists():
        if rp in tilt2jobid:
            return RunStatus("RUNNING", f"mentioned in slurm.out but no {log_name} yet")
        return RunStatus("PENDING", f"no {log_name}")

    text = _read_tail(outp)

    if _looks_done(text):
        return RunStatus("DONE", "octopus completion marker")

    if slurm_err_nonempty(root, jobid):
        return RunStatus("FAILED", f"non-empty slurm.err{jobid}*")

    fail = _looks_failed(text)
    if fail is not None:
        return RunStatus("FAILED", f"failure marker: {fail}")

    return RunStatus("RUNNING", f"{log_name} exists but no completion marker")


def progress_bar(done: int, total: int, width: int = 32) -> str:
    if total <= 0:
        return ""
    frac = done / total
    filled = int(round(frac * width))
    filled = max(0, min(width, filled))
    return "█" * filled + "░" * (width - filled)


def one_shot(root: Path, details: bool, only: Optional[str]) -> None:
    tilts = find_tilt_dirs(root)
    tilt2jobid = parse_slurm_out(root)

    counts = {k: 0 for k in ["DONE", "RUNNING", "FAILED", "PENDING"]}
    rows: List[Tuple[str, Path, str, str]] = []

    for tdir in tilts:
        st = classify_log(tdir, "octopus.out", tilt2jobid, root)
        counts[st.state] += 1
        rows.append((st.state, tdir, "gs", st.reason))
        if (tdir / "inp.casida").exists():
            st = classify_log(tdir, "octopus.casida.out", tilt2jobid, root)
            counts[st.state] += 1
            rows.append((st.state, tdir, "casida", st.reason))

    total = len(rows)
    done = counts["DONE"]
    pct = (100.0 * done / total) if total else 0.0

    print(f"Total: {total}  DONE: {counts['DONE']}  RUNNING: {counts['RUNNING']}  FAILED: {counts['FAILED']}  PENDING: {counts['PENDING']}")
    print(f"Progress: {progress_bar(done, total)}  {pct:.1f}%")

    if details or only:
        for state, tdir, stage, reason in rows:
            if only and state != only:
                continue
            rel = tdir.relative_to(root)
            print(f"{state:7s} {rel}/{stage:<6s}  {reason}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="Workflow root to scan (default: .)")
    ap.add_argument("--details", action="store_true", help="List each run directory with its state")
    ap.add_argument("--only", choices=["DONE", "RUNNING", "FAILED", "PENDING"], help="Show only one state in --details mode")
    ap.add_argument("--watch", type=float, default=0.0, help="Refresh every N seconds (0 = one-shot)")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    if args.watch and args.watch > 0:
        try:
            while True:
                os.system("clear" if os.name != "nt" else "cls")
                one_shot(root, args.details, args.only)
                time.sleep(args.watch)
        except KeyboardInterrupt:
            return
    else:
        one_shot(root, args.details, args.only)


if __name__ == "__main__":
    main()
'''
    p = out_root / "status.py"
    p.write_text(status_py + "\n")
    os.chmod(p, 0o755)


def chunk_list(xs: List[str], k: int) -> List[List[str]]:
    return [xs[i:i+k] for i in range(0, len(xs), k)]


def write_array_jobs_list(out_root: Path, jobs: List[Dict[str, Any]]) -> None:
    p = out_root / "array_jobs.list"
    with p.open("w", encoding="utf-8") as f:
        for j in jobs:
            f.write(j["molecule"] + " " + j["batch"] + " " + " ".join(j["rel_dirs"]) + "\n")


# ----------------------------
# discovery helpers
# ----------------------------
def iter_xyz(input_dir: Path) -> List[Path]:
    xs = sorted(input_dir.glob("*.xyz"))
    if xs:
        return xs
    return sorted(input_dir.rglob("*.xyz"))


def theta_label(theta_deg: float) -> str:
    return f"tilt_{theta_deg:03.0f}"


# ----------------------------
# main
# ----------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Prepare Octopus LayerPCM workflow folders + SLURM ARRAY scripts for batched restart continuation."
    )
    ap.add_argument("--config", "-c", default="cfg.yml", help="YAML config path (default: cfg.yml)")
    ap.add_argument(
        "--config-init",
        nargs="?",
        const="cfg.yml",
        metavar="CFG.yml",
        help="Write template config in current directory and exit. Usage: --config-init <cfg.yml>"
    )
    ap.add_argument("--input-dir", "-i", default=None, help="Override YAML input_dir")
    ap.add_argument("--out", "-o", default=None, help="Override YAML out")
    ap.add_argument("--limit", type=int, default=None, help="Only process first N xyz files")
    ap.add_argument("--dry-run", action="store_true", help="Print actions without writing files")
    ap.add_argument("--verbose", type=int, choices=[1, 2], default=1, help="Verbosity: 1 minimal, 2 detailed")
    args = ap.parse_args()

    if args.config_init is not None:
        out_cfg = Path(args.config_init).expanduser()
        write_template_yaml(out_cfg, verbose_level=args.verbose, input_dir_override=args.input_dir, out_override=args.out)
        return

    cfg_path = Path(args.config).expanduser().resolve()
    if not cfg_path.exists():
        die(f"Config not found: {cfg_path} (tip: run --config-init cfg.yml)")

    cfg = cfg_from_yaml(
        cfg_path,
        override_in=(Path(args.input_dir).expanduser().resolve() if args.input_dir else None),
        override_out=(Path(args.out).expanduser().resolve() if args.out else None),
    )

    xyz_files = iter_xyz(cfg.input_dir)
    if args.limit is not None:
        xyz_files = xyz_files[:args.limit]
    if not xyz_files:
        die(f"No .xyz found in {cfg.input_dir}")

    angles = parse_angles_deg(cfg.angles_deg)
    if not angles:
        die("No angles generated from orientation.angles_deg")

    info(f"Config      : {cfg_path}")
    info(f"Input dir   : {cfg.input_dir}")
    info(f"Output root : {cfg.out}")
    info(f"Mode        : {'gas phase' if not cfg.layerpcm_enabled else 'LayerPCM'}")
    if args.verbose >= 2:
        info(f"Exec        : {cfg.octopus_exec}")
        info(f"Angles      : {angles}")
        if cfg.layerpcm_enabled:
            info(f"Axis mode   : {cfg.rotation_axis}")
            info(f"Distance    : {cfg.distance_mode} / {cfg.distance} ({cfg.distance_value_A} A)")
        info(f"Restart     : {cfg.restart.mode} batch={cfg.restart.batch_size} copy={cfg.restart.copy_mode} maxpar={cfg.restart.max_parallel}")
        info(f"SLURM       : {cfg.slurm.partition} {cfg.slurm.time} nodes={cfg.slurm.nodes} ntpn={cfg.slurm.ntasks_per_node}")
    else:
        info(f"Angles      : {angles[0]} .. {angles[-1]} (N={len(angles)})")
        info(f"Restart     : {cfg.restart.mode} (batch={cfg.restart.batch_size})")

    if cfg.geo_opt.enabled:
        info(f"Geo-opt     : ENABLED  method={cfg.geo_opt.go_method}  tol={cfg.geo_opt.go_tolerance}  maxiter={cfg.geo_opt.max_iter}")
        info(f"              keep_symmetry={cfg.geo_opt.keep_symmetry}  plane={cfg.geo_opt.symmetry_plane}")
    else:
        info("Geo-opt     : disabled (using input geometries directly)")

    if not args.dry_run:
        cfg.out.mkdir(parents=True, exist_ok=True)

    all_jobs: List[Dict[str, Any]] = []
    go_jobs:  List[Dict[str, Any]] = []

    for xyz in xyz_files:
        mol = xyz.stem
        elems, coords_raw, comment = read_xyz(xyz)
        coords = recenter_coords(cfg, elems, coords_raw)
        r_ref = get_reference_point(cfg, elems, coords)
        ax = unit(get_rotation_axis(cfg, coords))

        # ------------------------------------------------------------------
        # Optional: geometry optimisation directory  (<mol>/go/)
        # ------------------------------------------------------------------
        if cfg.geo_opt.enabled:
            go_rel_dir = f"{mol}/go"
            go_jobs.append({"molecule": mol, "go_rel_dir": go_rel_dir})

            if not args.dry_run:
                go_dir = cfg.out / mol / "go"
                go_dir.mkdir(parents=True, exist_ok=True)
                write_xyz(go_dir / "geo.xyz", elems, coords, comment=comment)
                inp_go_text = build_inp_go(cfg, "geo.xyz", coords, from_scratch=True)
                (go_dir / "inp").write_text(inp_go_text + "\n", encoding="utf-8")
            elif args.verbose >= 2:
                plane = cfg.geo_opt.symmetry_plane
                if plane == "auto":
                    plane = detect_plane_normal(coords, tol=cfg.geo_opt.planarity_tol) or "none (not planar)"
                info(f"[DRY] GO {mol}  keep_symmetry={cfg.geo_opt.keep_symmetry}  plane={plane}")

        # ------------------------------------------------------------------
        # Tilt-centric GS / Casida directories  (<mol>/tilt_XXX/)
        # ------------------------------------------------------------------
        base_dir = cfg.out / mol
        if not args.dry_run:
            base_dir.mkdir(parents=True, exist_ok=True)

        tilt_rel_dirs: List[str] = []
        for th in angles:
            run_dir = base_dir / theta_label(th)
            rel_dir = f"{mol}/{theta_label(th)}"
            tilt_rel_dirs.append(rel_dir)

            p, nhat, smin = compute_surface_point_and_normal(cfg, coords, th, ax, r_ref)
            if cfg.layerpcm_enabled and smin < cfg.clearance_min_A - 1e-9:
                warn(f"[CLEARANCE] {mol} {theta_label(th)}: min_signed_dist={smin:.4f} A < clearance_min={cfg.clearance_min_A:.4f} A")

            if args.dry_run:
                if args.verbose >= 2:
                    info(f"[DRY] GS {mol} {theta_label(th)} p={p} n={nhat} minDist={smin:.4f}A")
                continue

            run_dir.mkdir(parents=True, exist_ok=True)
            # geo.xyz is written here with the (possibly pre-GO) input geometry.
            # If geo_opt is enabled, run_go.slurm will overwrite it via reprocess_opt.py
            # after the GO run finishes, before this GS calculation begins.
            write_xyz(run_dir / "geo.xyz", elems, coords, comment=comment)

            inp_text = build_inp(cfg, "geo.xyz", p, nhat, from_scratch=True)
            (run_dir / "inp").write_text(inp_text + "\n", encoding="utf-8")

            # Keep an explicit GS input backup because Casida must run from the
            # same tilt directory to see restart/gs. The array runner swaps
            # inp.casida into inp only while Casida is running.
            (run_dir / "inp.gs").write_text(inp_text + "\n", encoding="utf-8")

            if cfg.casida_enabled:
                casida_inp = build_casida_inp(cfg)
                (run_dir / "inp.casida").write_text(casida_inp + "\n", encoding="utf-8")

            if cfg.layerpcm_enabled and cfg.write_check_xyz:
                write_check_xyz(elems, coords, th, p, nhat, smin, run_dir / "check_tilt.xyz")

        if cfg.restart.mode == "batched":
            # Each array task processes a small sequence of tilt folders.  When
            # Casida is enabled, the task still runs GS -> Casida for each tilt
            # before moving to the next tilt in the same batch.
            batches = chunk_list(tilt_rel_dirs, cfg.restart.batch_size)
            for bi, b in enumerate(batches):
                all_jobs.append({"molecule": mol, "batch": f"batch_{bi:03d}", "rel_dirs": b})

    if args.dry_run:
        info("Dry-run complete (no files written).")
        return

    if cfg.restart.mode == "batched":
        write_array_jobs_list(cfg.out, all_jobs)
        write_run_array_slurm(cfg, cfg.out, len(all_jobs))

        if cfg.geo_opt.enabled:
            write_go_jobs_list(cfg.out, go_jobs)
            write_run_go_slurm(cfg, cfg.out, len(go_jobs))
            write_reprocess_opt_py(cfg.out)
            write_submit_array(cfg.out, has_geo_opt=True)
            info(f"Wrote GO array:  tasks={len(go_jobs)}  (run_go.slurm)")
            info(f"Wrote GS array:  tasks={len(all_jobs)}  (run_array.slurm)")
            info("Use submit_all.sh — submits GO first, then GS with --dependency=afterok")
        else:
            write_submit_array(cfg.out, has_geo_opt=False)
            info(f"Wrote SLURM array workflow: tasks={len(all_jobs)}")

        write_status_py(cfg.out)
    else:
        write_status_py(cfg.out)
        info("restart_strategy.mode == none: array scripts not generated.")

    info("Done.")


if __name__ == "__main__":
    main()
