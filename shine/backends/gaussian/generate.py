#!/usr/bin/env python
# -*- coding: utf-8 -*-
#v3.4
"""prep_gaussian_workflow.py

Prepare a SLURM-ready Gaussian16 workflow after structure generation.

Workflow (per molecule):
  - stage_opt: geometry optimization (optionally enforce symmetry; default off)
  - stage_sp_neutral: single-point neutral on optimized geometry
  - stage_sp_anion:   single-point anion  on optimized geometry
  - stage_sp_cation:  single-point cation on optimized geometry

This script generates (under OUT_ROOT, default wf_gaussian):
  <OUT_ROOT>/<molecule>/
    chk/
    stage_opt/
    stage_sp_neutral/
    stage_sp_anion/
    stage_sp_cation/
  submit_all.sh
  status.py
  cancel_all_jobs.sh
  clean_completed.sh

Key choices:
  - %chk is written as a *relative* path (../chk/<mol>.chk) to avoid line-wrap issues.
  - Avoid the bare Gaussian keyword 'Symmetry' (it can trigger route-line parsing problems on some installs).
    Use Symm=Follow or Symm(PG=...,Follow) when symmetry is desired.

"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import yaml  # type: ignore
except Exception:
    yaml = None


def die(msg: str, code: int = 2) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr)
    raise SystemExit(code)


def sanitize_ascii(s: object) -> str:
    if s is None:
        return ""
    s = str(s).replace("\r", "")
    s = "".join(ch for ch in s if ch.isprintable())
    s = s.strip().strip('"').strip("'")
    s = " ".join(s.split())
    return s.encode("ascii", "ignore").decode("ascii")


def write_file(path: Path, text: str, make_executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not text.endswith("\n"):
        text += "\n"
    path.write_text(text)
    if make_executable:
        os.chmod(path, 0o755)


def gaussian_input_text(text: str) -> str:
    """Return Gaussian input text with a terminating blank line.

    Gaussian input records are separated by blank lines, and the final optional
    section, such as ModRedundant constraints, also needs to be closed by a
    blank line.  Enforce that explicitly for every generated .gjf file.
    """
    return text.rstrip() + "\n\n"


def write_gaussian_input(path: Path, text: str) -> None:
    write_file(path, gaussian_input_text(text))

def write_enabled_stages_file(out_root: Path, cfg: "WorkflowConfig") -> None:
    """
    Write OUT_ROOT/.enabled_stages listing stage directories to be considered
    by submit_all.sh, in the correct workflow order.
    """
    # Map boolean flags -> stage directory names (NEW 4-stage workflow)
    ordered = [
        ("opt",        "stage_opt"),
        ("sp_neutral", "stage_sp_neutral"),
        ("sp_anion",   "stage_sp_anion"),
        ("sp_cation",  "stage_sp_cation"),
        ("td",         "stage_td"),
    ]

    enabled: list[str] = []
    for attr, stage_dir in ordered:
        if getattr(cfg.stages, attr, True):
            enabled.append(stage_dir)

    # Safety: never allow empty list (submit_all would do nothing)
    if not enabled:
        # default to opt at least, but better to hard error
        raise ValueError("All stages disabled in YAML. Enable at least one stage.")

    path = out_root / ".enabled_stages"
    path.write_text("\n".join(enabled) + "\n", encoding="utf-8")


def find_xyz(inp: Path) -> List[Path]:
    if inp.is_file():
        if inp.suffix.lower() != ".xyz":
            die(f"--inp is a file but not .xyz: {inp}")
        return [inp]
    if not inp.exists():
        die(f"--inp not found: {inp}")
    return sorted([p for p in inp.rglob("*.xyz") if p.is_file()])


def coords_block_from_xyz(xyz_path: Path) -> Tuple[str, str]:
    lines = xyz_path.read_text().splitlines()
    if len(lines) < 3:
        die(f"XYZ too short: {xyz_path}")
    title = lines[1].strip() or xyz_path.stem
    coords = "\n".join(lines[2:]).strip() + "\n"
    return title, coords


def which(cmd: str) -> Optional[str]:
    from shutil import which as _w
    return _w(cmd)


@dataclass
class StageEnable:
    opt: bool = True
    sp_neutral: bool = True
    sp_anion: bool = True
    sp_cation: bool = True
    td: bool = False          # TDDFT stage (runs after sp_neutral geometry)


@dataclass
class SymmetryPolicy:
    mode: str = "none"  # none|follow|pg
    pg: Optional[str] = None


@dataclass
class OptSettings:
    opt: str = "Tight"
    calcfc: bool = False
    symmetry: SymmetryPolicy = field(default_factory=SymmetryPolicy)
    freeze_atoms: List[int] = field(default_factory=list)
    modredundant: List[str] = field(default_factory=list)


@dataclass
class GaussianSettings:
    method: str = "cam-b3lyp"
    basis: str = "cc-pVTZ"
    mem: str = "8GB"
    nproc: int = 48
    route_extra: str = "SCF=XQC Integral=UltraFine EmpiricalDispersion=GD3"
    solvent: Optional[str] = None
    mult_neutral: int = 1
    mult_anion: int = 2
    mult_cation: int = 2
    optimization: OptSettings = field(default_factory=OptSettings)
    # TDDFT options
    td_nstates: int = 20              # number of excited states to compute
    td_density_current: bool = False  # add Density=Current for Δμ (expensive)


@dataclass
class SlurmSettings:
    partition: str = "short"
    account: Optional[str] = None
    time_limit: str = "0-03:00:00"
    nodes: int = 1
    ntasks_per_node: int = 1
    cpus_per_task: int = 48
    mem_per_cpu: Optional[str] = None
    stdout: str = "slurm.out%j"
    stderr: str = "slurm.err%j"
    chdir: str = "absolute"
    env_lines: str = ""


@dataclass
class SubmitSettings:
    chunk: int = 5
    sleep: int = 60


@dataclass
class WorkflowConfig:
    out: str = "wf_gaussian"
    g16_exec:  str = "g16"
    executable: str = "g16"   # alias; takes precedence if set

    # Checkpoint file management
    chk_keep:       bool = False   # keep .chk after fchk is written
    chk_compress:   bool = False   # gzip .chk instead of deleting
    chk_write_fchk: bool = True    # run formchk to produce .fchk
    use_redirect: bool = False
    clean_scratch: bool = True
    stages: StageEnable = field(default_factory=StageEnable)
    gaussian: GaussianSettings = field(default_factory=GaussianSettings)
    slurm: SlurmSettings = field(default_factory=SlurmSettings)
    submit: SubmitSettings = field(default_factory=SubmitSettings)
    postprocess: Dict[str, object] = field(default_factory=dict)


def load_config(path: Optional[Path]) -> Dict:
    if path is None:
        return {}
    if not path.exists():
        die(f"Config not found: {path}")
    txt = path.read_text()
    if path.suffix.lower() in (".yml", ".yaml"):
        if yaml is None:
            die("PyYAML not available, cannot read YAML config.")
        return yaml.safe_load(txt) or {}
    import json
    return json.loads(txt)


def deep_get(d: Dict, keys: List[str], default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def parse_atom_selection(value) -> List[int]:
    """Parse YAML atom selections such as [1, 2, 3] or "1-20,25"."""
    if value in (None, "", False):
        return []
    if isinstance(value, int):
        return [int(value)]
    if isinstance(value, (list, tuple)):
        out: List[int] = []
        for item in value:
            out.extend(parse_atom_selection(item))
        return sorted(set(out))
    text = str(value).replace(";", ",").replace(" ", ",")
    atoms: List[int] = []
    for part in [p for p in text.split(",") if p.strip()]:
        part = part.strip()
        if "-" in part:
            start_s, stop_s = part.split("-", 1)
            start, stop = int(start_s), int(stop_s)
            if stop < start:
                start, stop = stop, start
            atoms.extend(range(start, stop + 1))
        else:
            atoms.append(int(part))
    return sorted(set(atoms))


def parse_modredundant_lines(value) -> List[str]:
    if value in (None, "", False):
        return []
    if isinstance(value, str):
        return [ln.strip() for ln in value.splitlines() if ln.strip()]
    if isinstance(value, (list, tuple)):
        return [sanitize_ascii(v) for v in value if sanitize_ascii(v)]
    return [sanitize_ascii(value)]


def build_cfg(raw: Dict, cli: argparse.Namespace) -> WorkflowConfig:
    cfg = WorkflowConfig()

    cfg.out = sanitize_ascii(cli.out or deep_get(raw, ["out"], cfg.out)) or cfg.out
    cfg.g16_exec = sanitize_ascii(cli.g16_exec or deep_get(raw, ["g16_exec"], cfg.g16_exec)) or cfg.g16_exec
    cfg.use_redirect = bool(cli.use_redirect) if cli.use_redirect else bool(deep_get(raw, ["use_redirect"], cfg.use_redirect))
    cfg.clean_scratch = (not cli.no_clean_scratch) if cli.no_clean_scratch else bool(deep_get(raw, ["clean_scratch"], cfg.clean_scratch))

    stages_raw = deep_get(raw, ["stages"], {}) or {}
    def _stage_bool(*keys: str, default: bool) -> bool:
        for k in keys:
            if k in stages_raw:
                return bool(stages_raw[k])
        return default

    # Accept both short keys and the folder-like keys
    cfg.stages.opt = _stage_bool("opt", "stage_opt", "stage1_opt", default=cfg.stages.opt)
    cfg.stages.sp_neutral = _stage_bool("sp_neutral", "stage_sp_neutral", "stage3_sp_neutral", default=cfg.stages.sp_neutral)
    cfg.stages.sp_anion = _stage_bool("sp_anion", "stage_sp_anion", "stage4_sp_anion", default=cfg.stages.sp_anion)
    cfg.stages.sp_cation = _stage_bool("sp_cation", "stage_sp_cation", "stage5_sp_cation", default=cfg.stages.sp_cation)
    cfg.stages.td = _stage_bool("td", "stage_td", "tddft", default=cfg.stages.td)

    # TD-specific settings (read from stages.td_* or top-level td_* keys)
    td_raw = stages_raw.get("td_settings", {}) or {}
    cfg.gaussian.td_nstates = int(
        td_raw.get("nstates") or td_raw.get("n_states") or deep_get(raw, ["td_nstates"], cfg.gaussian.td_nstates))
    cfg.gaussian.td_density_current = bool(
        td_raw.get("density_current") or deep_get(raw, ["td_density_current"], cfg.gaussian.td_density_current))


    cfg.gaussian.method = sanitize_ascii(cli.method or deep_get(raw, ["method"], cfg.gaussian.method)) or cfg.gaussian.method
    cfg.gaussian.basis = sanitize_ascii(cli.basis or deep_get(raw, ["basis"], cfg.gaussian.basis)) or cfg.gaussian.basis
    cfg.gaussian.mem = sanitize_ascii(cli.mem or deep_get(raw, ["mem"], cfg.gaussian.mem)) or cfg.gaussian.mem
    _nproc_raw = cli.nproc if cli.nproc is not None else deep_get(raw, ["nproc"], None)
    if _nproc_raw is not None:
        cfg.gaussian.nproc = int(_nproc_raw)
    cfg.gaussian.route_extra = sanitize_ascii(cli.route_extra or deep_get(raw, ["route_extra"], cfg.gaussian.route_extra))
    cfg.gaussian.solvent = sanitize_ascii(cli.solvent) if cli.solvent else deep_get(raw, ["solvent"], cfg.gaussian.solvent)

    cfg.gaussian.mult_neutral = int(cli.mult_neutral or deep_get(raw, ["mult_neutral"], cfg.gaussian.mult_neutral))
    cfg.gaussian.mult_anion = int(cli.mult_anion or deep_get(raw, ["mult_anion"], cfg.gaussian.mult_anion))
    cfg.gaussian.mult_cation = int(cli.mult_cation or deep_get(raw, ["mult_cation"], cfg.gaussian.mult_cation))

    chk_raw = deep_get(raw, ["chk_management"], {}) or {}
    cfg.chk_write_fchk = bool(chk_raw.get("write_fchk", cfg.chk_write_fchk))
    cfg.chk_keep = bool(chk_raw.get("keep_chk", cfg.chk_keep))
    cfg.chk_compress = bool(chk_raw.get("compress_chk", cfg.chk_compress))
    cfg.postprocess = dict(
        deep_get(raw, ["postprocess"], deep_get(raw, ["gaussian", "postprocess"], {})) or {}
    )

    opt_raw = deep_get(raw, ["gaussian", "optimization"], {}) or {}
    cfg.gaussian.optimization.opt = sanitize_ascii(cli.opt or opt_raw.get("opt", cfg.gaussian.optimization.opt)) or cfg.gaussian.optimization.opt
    cfg.gaussian.optimization.calcfc = bool(cli.calcfc) if cli.calcfc else bool(opt_raw.get("calcfc", cfg.gaussian.optimization.calcfc))
    cfg.gaussian.optimization.freeze_atoms = parse_atom_selection(
        opt_raw.get("freeze_atoms", cfg.gaussian.optimization.freeze_atoms)
    )
    cfg.gaussian.optimization.modredundant = parse_modredundant_lines(
        opt_raw.get(
            "modredundant",
            opt_raw.get("modredundant_lines", cfg.gaussian.optimization.modredundant),
        )
    )

    sym_raw = opt_raw.get("symmetry", {}) or {}
    sym_mode = sanitize_ascii(cli.symm_mode or sym_raw.get("mode", cfg.gaussian.optimization.symmetry.mode)) or "none"
    sym_pg = sanitize_ascii(cli.symm_pg or sym_raw.get("pg", cfg.gaussian.optimization.symmetry.pg or "")) or None
    cfg.gaussian.optimization.symmetry = SymmetryPolicy(mode=sym_mode, pg=sym_pg)

    slurm_raw = deep_get(raw, ["slurm"], {}) or {}
    cfg.slurm.partition = sanitize_ascii(cli.partition or slurm_raw.get("partition", cfg.slurm.partition)) or cfg.slurm.partition
    acct = cli.account if cli.account is not None else slurm_raw.get("account", cfg.slurm.account)
    cfg.slurm.account = sanitize_ascii(acct) if acct else None
    cfg.slurm.time_limit = sanitize_ascii(cli.time or slurm_raw.get("time", cfg.slurm.time_limit)) or cfg.slurm.time_limit
    cfg.slurm.nodes = int(cli.nodes or slurm_raw.get("nodes", cfg.slurm.nodes))
    cfg.slurm.ntasks_per_node = int(cli.ntasks_per_node or slurm_raw.get("ntasks_per_node", cfg.slurm.ntasks_per_node))
    cfg.slurm.cpus_per_task = int(cli.cpus_per_task or slurm_raw.get("cpus_per_task", cfg.slurm.cpus_per_task))
    cfg.slurm.mem_per_cpu = sanitize_ascii(slurm_raw.get("mem_per_cpu", cfg.slurm.mem_per_cpu)) or None
    cfg.slurm.stdout = sanitize_ascii(cli.stdout or slurm_raw.get("stdout", cfg.slurm.stdout)) or cfg.slurm.stdout
    cfg.slurm.stderr = sanitize_ascii(cli.stderr or slurm_raw.get("stderr", cfg.slurm.stderr)) or cfg.slurm.stderr
    cfg.slurm.chdir = sanitize_ascii(slurm_raw.get("chdir", cfg.slurm.chdir)) or cfg.slurm.chdir
    cfg.slurm.env_lines = cli.env_lines if cli.env_lines else slurm_raw.get("env_lines", cfg.slurm.env_lines) or ""
    if _nproc_raw is None:
        cfg.gaussian.nproc = cfg.slurm.cpus_per_task

    submit_raw = deep_get(raw, ["submit"], {}) or {}
    cfg.submit.chunk = int(cli.submit_chunk or submit_raw.get("chunk", cfg.submit.chunk))
    cfg.submit.sleep = int(cli.submit_sleep or submit_raw.get("sleep", cfg.submit.sleep))

    return cfg


def enabled_stages(cfg: WorkflowConfig) -> List[str]:
    out: List[str] = []
    if cfg.stages.opt:
        out.append("stage_opt")
    if cfg.stages.sp_neutral:
        out.append("stage_sp_neutral")
    if cfg.stages.sp_anion:
        out.append("stage_sp_anion")
    if cfg.stages.sp_cation:
        out.append("stage_sp_cation")
    if cfg.stages.td:
        out.append("stage_td")
    return out


def build_opt_route(cfg: WorkflowConfig, restart: bool) -> str:
    method = sanitize_ascii(cfg.gaussian.method)
    basis = sanitize_ascii(cfg.gaussian.basis)
    extra = sanitize_ascii(cfg.gaussian.route_extra)

    opt_bits: List[str] = []
    if restart:
        opt_bits.append("Restart")
    if cfg.gaussian.optimization.calcfc and not restart:
        opt_bits.append("CalcFC")
    if (
        not restart
        and (cfg.gaussian.optimization.freeze_atoms or cfg.gaussian.optimization.modredundant)
    ):
        opt_bits.append("ModRedundant")
    opt_bits.append(sanitize_ascii(cfg.gaussian.optimization.opt) or "Tight")
    opt_kw = f"Opt=({','.join(opt_bits)})"

    sym = cfg.gaussian.optimization.symmetry
    sym_token = ""
    mode = (sym.mode or "none").lower()
    if mode in ("none", "off", "false", "0"):
        sym_token = "NoSymm"
    elif mode in ("follow", "auto", "detect"):
        sym_token = "Symm=Follow"
    elif mode in ("pg", "pointgroup", "point_group"):
        if sym.pg:
            sym_token = f"Symm(PG={sanitize_ascii(sym.pg)},Follow)"
        else:
            sym_token = "Symm=Follow"
    else:
        sym_token = "NoSymm"

    solvent = sanitize_ascii(cfg.gaussian.solvent) if cfg.gaussian.solvent else ""
    sol_token = f"SCRF=(SMD,Solvent={solvent})" if solvent else ""

    geom_guess = "Geom=AllCheck Guess=Read" if restart else ""

    toks = ["#P", f"{method}/{basis}"]
    if extra:
        toks.append(extra)
    toks.append(opt_kw)
    if geom_guess:
        toks.append(geom_guess)
    if sol_token:
        toks.append(sol_token)
    if sym_token:
        toks.append(sym_token)
    return " ".join(toks)


def build_modredundant_block(cfg: WorkflowConfig) -> str:
    lines = [f"X {int(idx)} F" for idx in cfg.gaussian.optimization.freeze_atoms]
    lines.extend(cfg.gaussian.optimization.modredundant)
    return "\n".join(lines).strip()


def build_sp_route(cfg: WorkflowConfig) -> str:
    method = sanitize_ascii(cfg.gaussian.method)
    basis = sanitize_ascii(cfg.gaussian.basis)
    extra = sanitize_ascii(cfg.gaussian.route_extra)
    solvent = sanitize_ascii(cfg.gaussian.solvent) if cfg.gaussian.solvent else ""
    sol_token = f"SCRF=(SMD,Solvent={solvent})" if solvent else ""

    toks = ["#P", f"{method}/{basis}"]
    if extra:
        toks.append(extra)
    toks += ["SP", "Geom=Checkpoint"]
    if sol_token:
        toks.append(sol_token)
    return " ".join(toks)


def build_td_route(cfg: WorkflowConfig) -> str:
    """Build the Gaussian route card for a TDDFT calculation.

    Uses the neutral geometry from the checkpoint file.
    The TD keyword requests *nstates* singlet excited states.
    If *td_density_current* is True, adds Density=Current which writes
    the excited-state 1-particle density to the checkpoint, enabling
    extraction of Δμ_eg from the fchk file.
    """
    method  = sanitize_ascii(cfg.gaussian.method)
    basis   = sanitize_ascii(cfg.gaussian.basis)
    extra   = sanitize_ascii(cfg.gaussian.route_extra)
    solvent = sanitize_ascii(cfg.gaussian.solvent) if cfg.gaussian.solvent else ""
    sol_tok = f"SCRF=(SMD,Solvent={solvent})" if solvent else ""

    nst     = int(cfg.gaussian.td_nstates)
    td_kw   = f"TD=(NStates={nst},Singlets)"

    # Density=Current requests the excited-state density for Root=1.
    # This enables Δμ extraction but roughly doubles the memory/time cost.
    density = "Density=Current" if cfg.gaussian.td_density_current else ""

    toks = ["#P", f"{method}/{basis}"]
    if extra:
        toks.append(extra)
    toks += [td_kw, "Geom=Checkpoint", "Guess=Read"]
    if density:
        toks.append(density)
    if sol_tok:
        toks.append(sol_tok)
    return " ".join(toks)


def _chk_cleanup_lines(chk_path: str, write_fchk: bool,
                        keep: bool, compress: bool) -> str:
    """Return bash lines to manage the .chk file after a Gaussian job.

    Parameters
    ----------
    chk_path   : path to the .chk file (as used in the job script)
    write_fchk : if True, run formchk first
    keep       : if True, keep the .chk file unchanged
    compress   : if True, gzip instead of deleting (only when keep=False)

    Produces a small inline bash block appended to the SLURM job script.
    """
    lines = ["", "# -- checkpoint file management --"]
    if write_fchk:
        fchk = chk_path.replace(".chk", ".fchk")
        lines.append(f"formchk {chk_path} {fchk} && echo '[OK] fchk written'")
    if not keep:
        if compress:
            lines.append(f"gzip -f {chk_path} && echo '[OK] chk compressed'")
        else:
            lines.append(f"rm -f {chk_path} && echo '[OK] chk removed'")
    return "\n".join(lines) + "\n"


def _auto_opt_postprocess_enabled(cfg: WorkflowConfig) -> bool:
    pp = getattr(cfg, "postprocess", {}) or {}
    if not pp.get("extract_xyz"):
        return False
    return bool(pp.get("auto_after_opt", True))


def _auto_opt_postprocess_lines(cfg: WorkflowConfig, stage_dir: Path) -> str:
    if not _auto_opt_postprocess_enabled(cfg):
        return ""

    strict = bool((getattr(cfg, "postprocess", {}) or {}).get("auto_after_opt_strict", True))
    if stage_dir.name.startswith("stage_"):
        helper_rel = "../../postprocess_completed_opt.sh"
        mol_rel = ".."
    else:
        helper_rel = "../postprocess_completed_opt.sh"
        mol_rel = "."

    lines = [
        "",
        "# -- SHINE optimized-geometry post-processing --",
        'if [[ "${SHINE_AUTO_POSTPROCESS:-1}" != "0" ]]; then',
        '  RUN_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
        f'  POSTPROC_HELPER="$RUN_SCRIPT_DIR/{helper_rel}"',
        f'  POSTPROC_MOL_DIR="$RUN_SCRIPT_DIR/{mol_rel}"',
        '  if [[ ! -x "$POSTPROC_HELPER" ]]; then',
        '    echo "[ERROR] SHINE postprocess helper not found/executable: $POSTPROC_HELPER"',
        "    exit 126",
        "  fi",
        '  echo "[INFO] Extracting optimized XYZ with SHINE postprocess helper"',
    ]
    if strict:
        lines.append('  "$POSTPROC_HELPER" --mol-dir "$POSTPROC_MOL_DIR"')
    else:
        lines.append('  "$POSTPROC_HELPER" --mol-dir "$POSTPROC_MOL_DIR" || echo "[WARN] SHINE optimized-geometry postprocess failed"')
    lines.extend(["fi", ""])
    return "\n".join(lines)


def slurm_script(jobname: str, cfg, stage_dir: Path, log_rel: str) -> str:
    """
    Build SLURM script for one stage directory.

    - Uses cfg.slurm.* for resources + env_lines
    - Runs from stage_dir via #SBATCH --chdir
    - Executes Gaussian via cfg.g16_exec (usually 'g16')
    - Writes Gaussian output to log_rel (e.g. logs/stage_opt.log)

    Idempotent behavior:
    - If log_rel exists and contains "Normal termination of Gaussian", the job exits early.
    - If log_rel exists but is not complete, it is rotated to *.bak_TIMESTAMP.log before rerun.
    """
    s = cfg.slurm

    header = (
        "#!/bin/bash -l\n"
        f"#SBATCH --job-name={jobname}\n"
        f"#SBATCH --partition={s.partition}\n"
    )
    if getattr(s, "account", None):
        header += f"#SBATCH --account={s.account}\n"

    header += (
        f"#SBATCH --time={s.time_limit}\n"
        f"#SBATCH --nodes={s.nodes}\n"
        f"#SBATCH --ntasks-per-node={s.ntasks_per_node}\n"
        f"#SBATCH --cpus-per-task={s.cpus_per_task}\n"
    )
    if getattr(s, "mem_per_cpu", None):
        header += f"#SBATCH --mem-per-cpu={s.mem_per_cpu}\n"
    chdir_mode = str(getattr(s, "chdir", "absolute") or "absolute").strip().lower()
    if chdir_mode in ("none", "off", "false", "0", "no"):
        chdir_line = ""
    elif chdir_mode in ("submit", "submit_dir", "submission", ".", "relative"):
        chdir_line = "#SBATCH --chdir=.\n"
    else:
        chdir_line = f"#SBATCH --chdir={stage_dir.resolve()}\n"

    header += (
        f"#SBATCH --output={s.stdout}\n"
        f"#SBATCH --error={s.stderr}\n"
        f"{chdir_line}"
        "\n"
    )

    body = (
        "set -euo pipefail\n"
        "pwd\n"
        "ls -l\n"
        f"export OMP_NUM_THREADS={s.cpus_per_task}\n"
        "ulimit -s unlimited\n"
    )

    # env_lines (module load, scratch setup, etc.)
    if getattr(s, "env_lines", None):
        body += s.env_lines.rstrip() + "\n"

    # Resolve g16 AFTER env_lines (so module load is active)
    g16_exec = getattr(cfg, "g16_exec", "g16")
    body += (
        "\n"
        f'G16_EXE="{g16_exec}"\n'
        'if command -v "$G16_EXE" >/dev/null 2>&1; then\n'
        '  G16_PATH="$(command -v "$G16_EXE")"\n'
        'else\n'
        '  echo "[ERROR] Gaussian executable not found on PATH: $G16_EXE"\n'
        '  echo "[ERROR] PATH=$PATH"\n'
        "  exit 127\n"
        "fi\n"
        'echo "[INFO] g16=$G16_PATH"\n'
    )

    # Idempotent guard + log rotation
    body += (
        "\n"
        "mkdir -p logs ../chk\n"
        f'STAGE_LOG="{log_rel}"\n'
        'INPUT="${1:-input.gjf}"\n'
        "\n"
        '# If already finished, skip\n'
        'if [[ -f "$STAGE_LOG" ]] && grep -q "Normal termination of Gaussian" "$STAGE_LOG"; then\n'
        '  echo "[SKIP] Already finished (Normal termination found): $STAGE_LOG"\n'
        "  exit 0\n"
        "fi\n"
        "\n"
        "# Preserve previous log if present (failed/partial)\n"
        'if [[ -f "$STAGE_LOG" ]]; then\n'
        '  ts="$(date +%Y%m%d-%H%M%S)"\n'
        '  mv "$STAGE_LOG" "${STAGE_LOG%.log}.bak_${ts}.log"\n'
        "fi\n"
    )

    # Always run Gaussian with stdin/stdout redirection (portable)
    body += (
        "\n"
        f'echo "[START] {jobname}"\n'
        'echo "[INFO] Using input: $INPUT"\n'
        '"$G16_PATH" < "$INPUT" > "$STAGE_LOG"\n'
        f'echo "[DONE] {jobname}"\n'
    )

    # Checkpoint-file management.  When requested, write a formatted checkpoint
    # after every successful stage so opt-only workflows also provide a
    # machine-readable geometry source.  Destructive cleanup remains restricted
    # to the TD/final stage to avoid removing the shared checkpoint before
    # downstream stages have consumed it.
    mol_name_guess = stage_dir.parent.name
    chk_path = f"../chk/{mol_name_guess}.chk"
    if log_rel.endswith("stage_td.log"):
        if getattr(cfg, "chk_write_fchk", True):
            body += _chk_cleanup_lines(
                chk_path,
                write_fchk=True,
                keep=bool(getattr(cfg, "chk_keep", False)),
                compress=bool(getattr(cfg, "chk_compress", False)),
            )
        elif not getattr(cfg, "chk_keep", False):
            body += _chk_cleanup_lines(
                chk_path, write_fchk=False,
                keep=False,
                compress=bool(getattr(cfg, "chk_compress", False)),
            )
    elif getattr(cfg, "chk_write_fchk", True):
        body += _chk_cleanup_lines(chk_path, write_fchk=True, keep=True, compress=False)

    if log_rel.endswith("stage_opt.log"):
        body += _auto_opt_postprocess_lines(cfg, stage_dir)

    # Optional scratch cleanup
    if getattr(cfg, "clean_scratch", True):
        body += (
            "\n"
            'if [[ -n "${GAUSS_SCRDIR:-}" && -d "${GAUSS_SCRDIR:-}" ]]; then\n'
            '  echo "[INFO] Cleaning GAUSS_SCRDIR=${GAUSS_SCRDIR}"\n'
            '  rm -rf "${GAUSS_SCRDIR}" || true\n'
            "fi\n"
        )

    return header + body

def write_stage_inputs(mol_dir: Path, mol_name: str, title: str, coords: str, cfg: WorkflowConfig) -> None:
    chk_dir = mol_dir / "chk"
    chk_dir.mkdir(parents=True, exist_ok=True)
    chk_rel = f"../chk/{mol_name}.chk"

    stages = enabled_stages(cfg)
    modredundant = build_modredundant_block(cfg)
    modredundant_section = f"{modredundant}\n" if modredundant else ""

    if "stage_opt" in stages:
        st = mol_dir / "stage_opt"
        (st / "logs").mkdir(parents=True, exist_ok=True)

        route = build_opt_route(cfg, restart=False)
        inp = (
            f"%chk={chk_rel}\n"
            f"%mem={sanitize_ascii(cfg.gaussian.mem)}\n"
            f"%nprocshared={int(cfg.gaussian.nproc)}\n"
            f"{route}\n\n"
            f"{sanitize_ascii(title)} : OPT\n\n"
            f"0 {int(cfg.gaussian.mult_neutral)}\n"
            f"{coords}\n"
            f"{modredundant_section}"
        )
        write_gaussian_input(st / "input.gjf", inp)

        route_r = build_opt_route(cfg, restart=True)
        inp_r = (
            f"%chk={chk_rel}\n"
            f"%mem={sanitize_ascii(cfg.gaussian.mem)}\n"
            f"%nprocshared={int(cfg.gaussian.nproc)}\n"
            f"{route_r}\n\n"
        )
        write_gaussian_input(st / "input.restart.gjf", inp_r)

        run = slurm_script(f"{mol_name}_stage_opt", cfg, st, "logs/stage_opt.log")
        write_file(st / "run.slurm", run, make_executable=True)

    sp_route = build_sp_route(cfg)

    def write_sp(stage: str, charge: int, mult: int) -> None:
        st = mol_dir / stage
        (st / "logs").mkdir(parents=True, exist_ok=True)
        inp = (
            f"%chk={chk_rel}\n"
            f"%mem={sanitize_ascii(cfg.gaussian.mem)}\n"
            f"%nprocshared={int(cfg.gaussian.nproc)}\n"
            f"{sp_route}\n\n"
            f"{sanitize_ascii(title)} : {stage}\n\n"
            f"{charge} {int(mult)}\n\n"
        )
        write_gaussian_input(st / "input.gjf", inp)
        write_gaussian_input(st / "input.restart.gjf", inp)
        run = slurm_script(f"{mol_name}_{stage}", cfg, st, f"logs/{stage}.log")
        write_file(st / "run.slurm", run, make_executable=True)

    if "stage_sp_neutral" in stages:
        write_sp("stage_sp_neutral", 0, cfg.gaussian.mult_neutral)
    if "stage_sp_anion" in stages:
        write_sp("stage_sp_anion", -1, cfg.gaussian.mult_anion)
    if "stage_sp_cation" in stages:
        write_sp("stage_sp_cation", +1, cfg.gaussian.mult_cation)

    if "stage_td" in stages:
        st = mol_dir / "stage_td"
        (st / "logs").mkdir(parents=True, exist_ok=True)
        td_route = build_td_route(cfg)
        # TD runs on the neutral geometry; Geom=Checkpoint reads from chk
        inp = (
            f"%chk={chk_rel}\n"
            f"%mem={sanitize_ascii(cfg.gaussian.mem)}\n"
            f"%nprocshared={int(cfg.gaussian.nproc)}\n"
            f"{td_route}\n\n"
            f"{sanitize_ascii(title)} : TDDFT NStates={cfg.gaussian.td_nstates}\n\n"
            f"0 {int(cfg.gaussian.mult_neutral)}\n\n"
        )
        write_gaussian_input(st / "input.gjf", inp)
        write_gaussian_input(st / "input.restart.gjf", inp)   # TD is not restartable; same file
        run = slurm_script(f"{mol_name}_stage_td", cfg, st, "logs/stage_td.log")
        write_file(st / "run.slurm", run, make_executable=True)




def write_link1_inputs(mol_dir: Path, mol_name: str, title: str, coords: str, cfg: WorkflowConfig) -> None:
    """
    Create a *single* Gaussian input file using --Link1-- sections, plus one run.slurm in mol_dir.

    This is optional and intended for users who prefer one Gaussian run per molecule:
      OPT -> SP(neutral) -> SP(anion) -> SP(cation)

    Notes:
      - Uses the same checkpoint file throughout: chk/<mol>.chk
      - SP steps use Geom=Checkpoint (from build_sp_route) and Guess=Read
      - Stage enable flags still apply (disabled stages are skipped)
    """
    chk_dir = mol_dir / "chk"
    chk_dir.mkdir(parents=True, exist_ok=True)
    chk_rel = f"chk/{mol_name}.chk"

    stages = enabled_stages(cfg)

    blocks: List[str] = []

    # --- OPT (only block that carries coordinates) ---
    if "stage_opt" in stages:
        route = build_opt_route(cfg, restart=False)
        modredundant = build_modredundant_block(cfg)
        modredundant_section = f"{modredundant}\n" if modredundant else ""
        blocks.append(
            (
                f"%chk={chk_rel}\n"
                f"%mem={sanitize_ascii(cfg.gaussian.mem)}\n"
                f"%nprocshared={int(cfg.gaussian.nproc)}\n"
                f"{route}\n\n"
                f"{sanitize_ascii(title)} : OPT\n\n"
                f"0 {int(cfg.gaussian.mult_neutral)}\n"
                f"{coords}\n"
                f"{modredundant_section}"
            )
        )

    # --- SP blocks (read geometry/guess from checkpoint) ---
    sp_route_base = build_sp_route(cfg)

    def sp_block(label: str, charge: int, mult: int) -> str:
        # build_sp_route already includes "SP Geom=Checkpoint"
        # For different charge states, Guess=Read helps re-use the wavefunction.
        sp_route = f"{sp_route_base} Guess=Read"
        return (
            f"%chk={chk_rel}\n"
            f"%mem={sanitize_ascii(cfg.gaussian.mem)}\n"
            f"%nprocshared={int(cfg.gaussian.nproc)}\n"
            f"{sp_route}\n\n"
            f"{sanitize_ascii(title)} : {label}\n\n"
            f"{charge} {int(mult)}\n\n"
        )

    if "stage_sp_neutral" in stages:
        blocks.append(sp_block("SP neutral", 0, cfg.gaussian.mult_neutral))
    if "stage_sp_anion" in stages:
        blocks.append(sp_block("SP anion", -1, cfg.gaussian.mult_anion))
    if "stage_sp_cation" in stages:
        blocks.append(sp_block("SP cation", +1, cfg.gaussian.mult_cation))

    if not blocks:
        return

    # Join with Link1 separators
    inp = "\n\n--Link1--\n".join(block.rstrip() for block in blocks)
    (mol_dir / "logs").mkdir(parents=True, exist_ok=True)
    write_gaussian_input(mol_dir / "input.gjf", inp)

    run = slurm_script(f"{mol_name}_link1", cfg, mol_dir, "logs/link1.log")
    write_file(mol_dir / "run.slurm", run, make_executable=True)


def write_submit_all_sh(out_root: Path, cfg, workflow: str = "per_stage") -> None:
    """
    Write submit_all.sh into OUT_ROOT for per-stage Gaussian workflow.

    - Default: safe mode -> submit only the next required stage per molecule.
    - Optional: --chain -> submit all remaining enabled stages per molecule with dependencies.

    IMPORTANT: do NOT use .format(), because bash contains ${...} braces.
    Use token replacement instead.
    """
    default_chunk = int(getattr(cfg, "submit_chunk", 5))
    default_sleep = int(getattr(cfg, "submit_sleep", 60))

    workflow = (workflow or "per_stage").strip().lower()
    if workflow not in ("per_stage", "link1"):
        die(f"Unknown workflow: {workflow}. Use 'per_stage' or 'link1'.")

    if workflow == "link1":
        # submit_all.sh for Link1 workflow (one job per molecule)
        template = r'''#!/usr/bin/env bash
set -euo pipefail

# submit_all.sh (Link1 Gaussian workflow: 1 job per molecule)
#
# Usage:
#   ./submit_all.sh [--array] [--chain] [MAX_AT_ONCE] [SLEEP_SECONDS]
#
# Notes:
#   - --chain is accepted for compatibility but is a no-op in Link1 mode.
#   - MAX_AT_ONCE throttles how many sbatch commands are issued (not running jobs).

usage() {
  cat <<'EOF'
Usage: ./submit_all.sh [options]

Options:
  --array                 Build array_jobs.list instead of submitting now
  --array-mode MODE       submit (default) | compute
  --chain                 Enable dependent submissions (if supported)
  --chunk N               Max submits per burst
  --sleep SECONDS         Sleep between bursts
  --dry-run               Print actions without submitting
  -h, --help              Show this help and exit
EOF
}


ROOT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "$ROOT_DIR"
cd "$ROOT_DIR"


ARRAY_MODE="submit"
ARRAY_MODE_ENABLED=0
CHAIN_MODE=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --array)
      ARRAY_MODE_ENABLED=1
      shift
      ;;
    --array-mode)
      [[ $# -ge 2 ]] || { echo "[ERROR] --array-mode requires a value"; usage; exit 2; }
      ARRAY_MODE="$2"
      shift 2
      ;;
    --chain)
      CHAIN_MODE=1
      shift
      ;;
    --chunk)
      [[ $# -ge 2 ]] || { echo "[ERROR] --chunk requires a value"; usage; exit 2; }
      MAX_SUBMITS_PER_BURST="$2"
      shift 2
      ;;
    --sleep)
      [[ $# -ge 2 ]] || { echo "[ERROR] --sleep requires a value"; usage; exit 2; }
      SLEEP_SECONDS="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown option: $1"
      usage
      exit 2
      ;;
  esac
done

[[ "$ARRAY_MODE" == "submit" || "$ARRAY_MODE" == "compute" ]] || { echo "[ERROR] --array-mode must be submit|compute"; exit 2; }
[[ "${MAX_SUBMITS_PER_BURST}" =~ ^[0-9]+$ ]] || { echo "[ERROR] --chunk must be an integer"; exit 2; }
[[ "${SLEEP_SECONDS}" =~ ^[0-9]+$ ]] || { echo "[ERROR] --sleep must be an integer"; exit 2; }


MAX_AT_ONCE="${1:-__DEFAULT_MAX_AT_ONCE__}"
SLEEP_SECONDS="${2:-__DEFAULT_SLEEP_SECONDS__}"

command -v sbatch >/dev/null 2>&1 || { echo "[ERROR] sbatch not found"; exit 2; }
command -v squeue >/dev/null 2>&1 || { echo "[ERROR] squeue not found"; exit 2; }

mapfile -t MOLS < <(find "$ROOT_DIR" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" | sort)

submitted=0
skipped_running=0
skipped_missing=0
checked=0
USER="${USER:-$(whoami)}"

echo "[INFO] Root: $ROOT_DIR"
echo "[INFO] Molecules: ${#MOLS[@]}  MAX_AT_ONCE=$MAX_AT_ONCE  SLEEP_SECONDS=$SLEEP_SECONDS"
echo "[INFO] Tip: python status.py $ROOT_DIR"

ARRAY_LIST="${ROOT_DIR}/array_jobs.list"
MODE_FILE="${ROOT_DIR}/.array_mode"
if [[ "$ARRAY_MODE_ENABLED" -eq 1 ]]; then
  rm -f "$ARRAY_LIST"
  : > "$ARRAY_LIST"

  # Link1 workflow submits a SLURM job per molecule (run.slurm is a SLURM script).
  # "compute" mode would require running Gaussian directly inside the array task, which is not wired here.
  if [[ "$ARRAY_KIND" != "submit" ]]; then
    echo "[WARN] Link1 workflow supports only --array-mode submit. Forcing to 'submit'."
    ARRAY_KIND="submit"
  fi

  echo "$ARRAY_KIND" > "$MODE_FILE"
  echo "[INFO] Array mode enabled: building ${ARRAY_LIST} instead of submitting now."
  echo "[INFO] Array mode kind: ${ARRAY_KIND}"
  echo "[INFO] After this finishes, run: ./launch_array.sh"
fi

for mol in "${MOLS[@]}"; do
  checked=$((checked+1))
  mol_dir="$ROOT_DIR/$mol"

  # skip if already running/pending for this molecule
  if squeue -h -u "$USER" -n "${mol}_link1" >/dev/null 2>&1; then
    if squeue -h -u "$USER" -n "${mol}_link1" | grep -q .; then
      skipped_running=$((skipped_running+1))
      continue
    fi
  fi

  if [[ ! -f "$mol_dir/run.slurm" ]]; then
    skipped_missing=$((skipped_missing+1))
    continue
  fi

  if [[ "$ARRAY_MODE_ENABLED" -eq 1 ]]; then
    echo "( cd \"$mol_dir\" && sbatch \"run.slurm\" )" >> "$ARRAY_LIST"
    submitted=$((submitted+1))
    continue
  else
    ( cd "$mol_dir" && sbatch "run.slurm" >/dev/null )
    submitted=$((submitted+1))

    if (( submitted % MAX_AT_ONCE == 0 )); then
      echo "[INFO] Throttle: submitted=$submitted (sleep ${SLEEP_SECONDS}s)"
      sleep "$SLEEP_SECONDS"
    fi
  fi
done

echo "[SUMMARY] checked=${checked} submitted=${submitted} skipped_running=${skipped_running} skipped_missing_run=${skipped_missing}"

if [[ "$ARRAY_MODE_ENABLED" -eq 1 ]]; then
  N=$(wc -l < "$ARRAY_LIST" | tr -d ' ')
  echo "[ARRAY] Wrote $N commands to $ARRAY_LIST"
  if [[ "$N" -gt 0 ]]; then
    echo "[ARRAY] Submit with: sbatch --array=1-${N}%${MAX_AT_ONCE} submit_array.sh"
  fi
fi
'''
        script = (
            template
            .replace("__DEFAULT_MAX_AT_ONCE__", str(int(default_chunk)))
            .replace("__DEFAULT_SLEEP_SECONDS__", str(int(default_sleep)))
        )
        path = out_root / "submit_all.sh"
        write_file(path, script if script.endswith("\n") else script + "\n")
        os.chmod(path, 0o755)
        return


    template = r"""#!/usr/bin/env bash
set -euo pipefail

# submit_all.sh (per-stage Gaussian workflow)
#
# Usage:
#   ./submit_all.sh [--array] [--chain] [MAX_AT_ONCE] [SLEEP_SECONDS]
#
# Examples:
#   ./submit_all.sh               # safe mode, defaults from generator
#   ./submit_all.sh 10 2          # safe mode, override throttling
#   ./submit_all.sh --chain       # chain mode, defaults throttling
#   ./submit_all.sh --chain 10 2  # chain mode, override throttling
#
# Notes:
#   - Enabled stages are read from: $ROOT_DIR/.enabled_stages
#   - Molecule directories are immediate children of $ROOT_DIR
#   - A stage is "finished" if logs/<stage>.log contains "Normal termination of Gaussian"
#   - Restart input (input.restart.gjf) is used ONLY if:
#       * mol_dir/chk/<molecule>.chk exists AND
#       * stage log exists but is NOT finished AND
#       * stage_dir/input.restart.gjf exists

usage() {
  cat <<'EOF'
Usage: ./submit_all.sh [options]

Options:
  --array                 Build array_jobs.list instead of submitting now
  --array-mode MODE       submit (default) | compute
  --chain                 Enable dependent submissions (if supported)
  --chunk N               Max submits per burst
  --sleep SECONDS         Sleep between bursts
  --dry-run               Print actions without submitting
  -h, --help              Show this help and exit
EOF
}


ARRAY_MODE_ENABLED=0
ARRAY_KIND="submit"
CHAIN=0
DRY_RUN=0

# defaults from generator (can be overridden via --chunk/--sleep)
MAX_SUBMITS_PER_BURST="__DEFAULT_MAX_AT_ONCE__"
SLEEP_SECONDS="__DEFAULT_SLEEP_SECONDS__"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --array)
      ARRAY_MODE_ENABLED=1
      shift
      ;;
    --array-mode)
      [[ $# -ge 2 ]] || { echo "[ERROR] --array-mode requires a value"; usage; exit 2; }
      ARRAY_KIND="$2"
      shift 2
      ;;
    --chain)
      CHAIN=1
      shift
      ;;
    --chunk)
      [[ $# -ge 2 ]] || { echo "[ERROR] --chunk requires a value"; usage; exit 2; }
      MAX_SUBMITS_PER_BURST="$2"
      shift 2
      ;;
    --sleep)
      [[ $# -ge 2 ]] || { echo "[ERROR] --sleep requires a value"; usage; exit 2; }
      SLEEP_SECONDS="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown option: $1"
      usage
      exit 2
      ;;
  esac
done

[[ "$ARRAY_KIND" == "submit" || "$ARRAY_KIND" == "compute" ]] || { echo "[ERROR] --array-mode must be submit|compute"; exit 2; }
[[ "${MAX_SUBMITS_PER_BURST}" =~ ^[0-9]+$ ]] || { echo "[ERROR] --chunk must be an integer"; exit 2; }
[[ "${SLEEP_SECONDS}" =~ ^[0-9]+$ ]] || { echo "[ERROR] --sleep must be an integer"; exit 2; }

MAX_AT_ONCE="$MAX_SUBMITS_PER_BURST"

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "[INFO] Root: ${ROOT_DIR}"
echo "[INFO] Max submits per burst: ${MAX_AT_ONCE} | Sleep: ${SLEEP_SECONDS} s"
if [[ "$CHAIN" -eq 1 ]]; then
  echo "[INFO] Mode: --chain (submit all enabled stages per molecule with dependencies)"
else
  echo "[INFO] Mode: safe (submit only next stage per molecule)"
fi

ARRAY_LIST="${ROOT_DIR}/array_jobs.list"
MODE_FILE="${ROOT_DIR}/.array_mode"
if [[ "$ARRAY_MODE_ENABLED" -eq 1 ]]; then
  rm -f "$ARRAY_LIST"
  : > "$ARRAY_LIST"

  # sanitize array kind
  if [[ "$ARRAY_KIND" != "submit" && "$ARRAY_KIND" != "compute" ]]; then
    echo "[WARN] Unknown --array-mode '$ARRAY_KIND' (expected: submit|compute). Falling back to 'submit'."
    ARRAY_KIND="submit"
  fi

  # compute mode cannot represent --chain dependencies (afterok) as a single-task list entry
  if [[ "$CHAIN" -eq 1 && "$ARRAY_KIND" == "compute" ]]; then
    echo "[WARN] --array-mode compute is incompatible with --chain dependencies. Forcing array-mode to 'submit'."
    ARRAY_KIND="submit"
  fi

  echo "$ARRAY_KIND" > "$MODE_FILE"
  echo "[INFO] Array mode enabled: building ${ARRAY_LIST} instead of submitting now."
  echo "[INFO] Array mode kind: ${ARRAY_KIND}"
  echo "[INFO] After this finishes, run: ./launch_array.sh  (or see below summary)"
fi

ENABLED_FILE="${ROOT_DIR}/.enabled_stages"
if [[ ! -f "$ENABLED_FILE" ]]; then
  echo "[ERROR] Missing ${ENABLED_FILE}. Regenerate workflow."
  exit 2
fi

# Read enabled stages (space-separated or newline-separated)
mapfile -t _st_lines < "$ENABLED_FILE"
ENABLED_STAGES=()
for ln in "${_st_lines[@]}"; do
  # split by whitespace
  for tok in $ln; do
    [[ -n "$tok" ]] && ENABLED_STAGES+=("$tok")
  done
done

if [[ "${#ENABLED_STAGES[@]}" -eq 0 ]]; then
  echo "[ERROR] No enabled stages found in ${ENABLED_FILE}."
  exit 2
fi

echo "[INFO] Enabled stages: ${ENABLED_STAGES[*]}"

HAVE_SQUEUE=0
if command -v squeue >/dev/null 2>&1; then
  HAVE_SQUEUE=1
fi

is_finished() {
  local log="$1"
  [[ -f "$log" ]] && grep -q "Normal termination of Gaussian" "$log"
}

is_running_or_pending() {
  local jobname="$1"
  if [[ "$HAVE_SQUEUE" -eq 0 ]]; then
    return 1
  fi
  # match exact jobname; report RUNNING or PENDING
  squeue -u "$USER" -h -o "%j %T" | awk -v j="$jobname" '$1==j {print $2}' | grep -Eq "RUNNING|PENDING"
}

# Decide whether to use restart input
pick_input() {
  local mol_dir="$1"
  local stage_dir="$2"
  local stage_name="$3"

  local mol_name
  mol_name="$(basename "$mol_dir")"
  local chk="${mol_dir}/chk/${mol_name}.chk"
  local chk_found=0
  if [[ -s "$chk" ]]; then
    chk_found=1
  fi

  local log="${stage_dir}/logs/${stage_name}.log"
  local fresh="${stage_dir}/input.gjf"
  local restart="${stage_dir}/input.restart.gjf"

  # restart only if chk exists and there's an unfinished log and restart input exists
  if [[ "$chk_found" -eq 1 && -f "$restart" && -f "$log" ]] && ! is_finished "$log"; then
    echo "input.restart.gjf"
  else
    echo "input.gjf"
  fi
}

submitted=0
checked=0
skipped_running=0
skipped_missing_stage=0
done_count=0

# Molecules: immediate children that are directories and contain at least one enabled stage dir
mapfile -t MOLS < <(find "$ROOT_DIR" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" | sort)

echo "[INFO] Molecules found: ${#MOLS[@]}"

throttle_if_needed() {
  if (( submitted > 0 && submitted % MAX_AT_ONCE == 0 )); then
    echo "[INFO] Throttling: submitted ${submitted} jobs; sleeping ${SLEEP_SECONDS} s..."
    sleep "${SLEEP_SECONDS}"
  fi
}

# Submit a stage; optional dependency
\
submit_stage() {
  local mol="$1"
  local stage="$2"
  local dep="$3"     # empty or "afterok:<jobid>"

  local mol_dir="${ROOT_DIR}/${mol}"
  local stage_dir="${mol_dir}/${stage}"

  local runslurm="${stage_dir}/run.slurm"
  local stage_name="${stage}"        # logs use stage dir name (e.g. stage_opt)
  local jobname="${mol}_${stage}"    # must match what generator writes in SBATCH --job-name

  if [[ ! -f "$runslurm" ]]; then
    skipped_missing_stage=$((skipped_missing_stage+1))
    return 1
  fi

  if is_running_or_pending "$jobname"; then
    skipped_running=$((skipped_running+1))
    return 2
  fi

  local input
  input="$(pick_input "$mol_dir" "$stage_dir" "$stage_name")"

  local sbatch_cmd=(sbatch)
  if [[ -n "$dep" ]]; then
    sbatch_cmd+=(--dependency="$dep")
  fi

  if [[ "$ARRAY_MODE_ENABLED" -eq 1 ]]; then
    # In array mode: DO NOT submit now. Just queue work into array_jobs.list.
    #
    # Two behaviors (selected by --array-mode and stored in .array_mode):
    #   - submit  (default): queue an sbatch command (array-of-submissions)
    #   - compute           : queue the stage directory; the array task runs Gaussian directly
    if [[ "${ARRAY_KIND:-submit}" == "compute" ]]; then
      # In compute mode, we cannot represent SLURM dependencies (afterok) inside a single task list entry.
      # If CHAIN mode is used (dependencies), submit_all.sh forces ARRAY_KIND back to "submit".
      printf '%s
' "$stage_dir" >> "$ARRAY_LIST"
    else
      # submit mode: queue the exact sbatch command
      printf 'cd "%s" && %q' "$stage_dir" "${sbatch_cmd[0]}" >> "$ARRAY_LIST"
      for ((i=1;i<${#sbatch_cmd[@]};i++)); do
        printf ' %q' "${sbatch_cmd[$i]}" >> "$ARRAY_LIST"
      done
      printf ' %q %q
' "./run.slurm" "$input" >> "$ARRAY_LIST"
    fi
    echo "[QUEUE] ${mol} :: ${stage}  (input=${input})"
    submitted=$((submitted+1))
    return 0
  fi

  echo "[SUBMIT] ${mol} :: ${stage}  (input=${input})"

  # submit from within stage_dir so relative files are clean
  local out
  out="$(
    cd "$stage_dir" && "${sbatch_cmd[@]}" "./run.slurm" "$input"
  )" || return 3

  echo "$out"
  submitted=$((submitted+1))
  throttle_if_needed

  # Extract job id
  local jid
  jid="$(echo "$out" | awk '{print $NF}' | tr -d '\r')"
  echo "$jid"
  return 0
}

for mol in "${MOLS[@]}"; do
  mol_dir="${ROOT_DIR}/${mol}"

  # Skip if it doesn't look like a workflow molecule dir (no stage dirs)
  have_any=0
  for st in "${ENABLED_STAGES[@]}"; do
    if [[ -d "${mol_dir}/${st}" ]]; then
      have_any=1
      break
    fi
  done
  if [[ "$have_any" -eq 0 ]]; then
    continue
  fi

  checked=$((checked+1))

  if [[ "$CHAIN" -eq 0 ]]; then
    # SAFE MODE: find the first enabled stage that is not finished; submit only that
    for st in "${ENABLED_STAGES[@]}"; do
      stage_dir="${mol_dir}/${st}"
      if [[ ! -d "$stage_dir" ]]; then
        continue
      fi
      log="${stage_dir}/logs/${st}.log"
      if is_finished "$log"; then
        continue
      fi
      # submit this stage only
      submit_stage "$mol" "$st" "" || true
      break
    done
  \
else
    # CHAIN MODE: submit all remaining enabled stages in order with afterok deps
    # NOTE: In --array mode we cannot precompute jobids, so we queue one per-molecule helper
    # that performs the chained submissions when executed by submit_array.sh.
    if [[ "$ARRAY_MODE_ENABLED" -eq 1 ]]; then
      echo "[QUEUE] ${mol} :: CHAIN helper"
      echo "bash \"${ROOT_DIR}/submit_chain_one.sh\" \"${mol}\"" >> "$ARRAY_LIST"
      submitted=$((submitted+1))
    else
      prev_jid=""
      for st in "${ENABLED_STAGES[@]}"; do
        stage_dir="${mol_dir}/${st}"
        if [[ ! -d "$stage_dir" ]]; then
          continue
        fi
        log="${stage_dir}/logs/${st}.log"
        if is_finished "$log"; then
          continue
        fi

        dep=""
        if [[ -n "$prev_jid" ]]; then
          dep="afterok:${prev_jid}"
        fi

        jid="$(submit_stage "$mol" "$st" "$dep" || true)"
        prev_jid="$(echo "$jid" | tail -n 1 | awk '{print $NF}' | tr -d '\r')"
        if [[ -z "$prev_jid" || ! "$prev_jid" =~ ^[0-9]+$ ]]; then
          break
        fi
      done
    fi
  fi
done

echo "[SUMMARY] checked=${checked} submitted=${submitted} running_or_pending=${skipped_running} missing_stage_slurm=${skipped_missing_stage}"

if [[ "$ARRAY_MODE_ENABLED" -eq 1 ]]; then
  N=$(wc -l < "$ARRAY_LIST" | tr -d ' ')
  echo "[ARRAY] Wrote $N commands to $ARRAY_LIST"
  if [[ "$N" -gt 0 ]]; then
    echo "[ARRAY] Submit with: sbatch --array=1-${N}%${MAX_AT_ONCE} submit_array.sh"
  fi
fi
"""

    script = (
        template
        .replace("__DEFAULT_MAX_AT_ONCE__", str(int(default_chunk)))
        .replace("__DEFAULT_SLEEP_SECONDS__", str(int(default_sleep)))
    )

    path = out_root / "submit_all.sh"
    write_file(path, script if script.endswith("\n") else script + "\n")
    os.chmod(path, 0o755)



STATUS_PY = r'''#!/usr/bin/env python3
import argparse
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------
# Helpers: ANSI
# ----------------------------

def supports_ansi(stream) -> bool:
    if not stream.isatty():
        return False
    term = os.environ.get("TERM", "")
    if term in ("dumb", ""):
        return False
    return True

class Ansi:
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    RED = "\033[31m"
    DIM = "\033[2m"
    RESET = "\033[0m"

def c(text: str, color: str, enable: bool) -> str:
    if not enable:
        return text
    return f"{color}{text}{Ansi.RESET}"

# ----------------------------
# Parsing Gaussian log times
# ----------------------------

CPU_RE = re.compile(r"Job cpu time:\s+(\d+)\s+days\s+(\d+)\s+hours\s+(\d+)\s+minutes\s+([0-9.]+)\s+seconds\.")
ELAP_RE = re.compile(r"Elapsed time:\s+(\d+)\s+days\s+(\d+)\s+hours\s+(\d+)\s+minutes\s+([0-9.]+)\s+seconds\.")

def dhms_to_seconds(d: int, h: int, m: int, s: float) -> float:
    return d * 86400 + h * 3600 + m * 60 + s

def fmt_hms(seconds: Optional[float]) -> str:
    if seconds is None:
        return "--"
    if seconds < 0:
        return "--"
    s = int(round(seconds))
    h = s // 3600
    s -= h * 3600
    m = s // 60
    s -= m * 60
    if h > 0:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:d}:{s:02d}"

def parse_gaussian_times(log_path: Path) -> Tuple[Optional[float], Optional[float]]:
    """Return (cpu_seconds, elapsed_seconds) from Gaussian footer if present."""
    if not log_path.exists():
        return (None, None)
    try:
        txt = log_path.read_text(errors="ignore")
    except Exception:
        return (None, None)

    cpu = None
    elap = None

    m = None
    for m in CPU_RE.finditer(txt):
        pass
    if m:
        d, h, mi, se = int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4))
        cpu = dhms_to_seconds(d, h, mi, se)

    m2 = None
    for m2 in ELAP_RE.finditer(txt):
        pass
    if m2:
        d, h, mi, se = int(m2.group(1)), int(m2.group(2)), int(m2.group(3)), float(m2.group(4))
        elap = dhms_to_seconds(d, h, mi, se)

    return (cpu, elap)

def is_normal_termination(log_path: Path) -> bool:
    if not log_path.exists():
        return False
    try:
        # Search only tail-ish portion to be fast
        with log_path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            chunk = 200_000
            f.seek(max(0, size - chunk), os.SEEK_SET)
            tail = f.read().decode("utf-8", errors="ignore")
        return "Normal termination of Gaussian" in tail
    except Exception:
        # fallback full read
        try:
            txt = log_path.read_text(errors="ignore")
            return "Normal termination of Gaussian" in txt
        except Exception:
            return False

# ----------------------------
# squeue integration
# ----------------------------

@dataclass
class QueueInfo:
    state: str  # RUNNING / PENDING / etc
    time_str: str  # "MM:SS" or "HH:MM:SS" or "DD-HH:MM:SS"
    jobid: str

def parse_squeue_time_to_seconds(t: str) -> Optional[float]:
    # SLURM TIME formats: "MM:SS", "HH:MM:SS", "DD-HH:MM:SS"
    t = t.strip()
    if not t:
        return None
    days = 0
    if "-" in t:
        d, rest = t.split("-", 1)
        try:
            days = int(d)
        except ValueError:
            return None
        t = rest
    parts = t.split(":")
    try:
        if len(parts) == 2:
            m, s = int(parts[0]), int(parts[1])
            return days * 86400 + m * 60 + s
        if len(parts) == 3:
            h, m, s = int(parts[0]), int(parts[1]), int(parts[2])
            return days * 86400 + h * 3600 + m * 60 + s
    except ValueError:
        return None
    return None

def get_squeue_map(user: str) -> Dict[str, QueueInfo]:
    """Map jobname -> QueueInfo for current user."""
    if shutil.which("squeue") is None:
        return {}
    cmd = [
        "squeue",
        "-u", user,
        "-h",
        "-o", "%j|%T|%M|%i",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return {}
    m: Dict[str, QueueInfo] = {}
    for line in out.splitlines():
        if "|" not in line:
            continue
        name, st, tm, jid = line.split("|", 3)
        name = name.strip()
        if not name:
            continue
        m[name] = QueueInfo(state=st.strip(), time_str=tm.strip(), jobid=jid.strip())
    return m

# ----------------------------
# Stage semantics
# ----------------------------

STAGE_INFO = {
    "stage_opt": "Geometry optimization (optionally symmetry-enforced)",
    "stage_sp_neutral": "Single-point: neutral (Geom=AllCheck / Guess=Read)",
    "stage_sp_anion": "Single-point: anion (Geom=AllCheck / Guess=Read)",
    "stage_sp_cation": "Single-point: cation (Geom=AllCheck / Guess=Read)",
}

def stage_log_name(stage: str) -> str:
    # Generator writes logs/<stage>.log
    return f"{stage}.log"

def stage_jobname(mol: str, stage: str) -> str:
    # Generator uses {mol}_{stage}
    return f"{mol}_{stage}"

# ----------------------------
# Core scan
# ----------------------------

@dataclass
class StageStatus:
    stage: str
    state: str          # DONE / RUNNING / PENDING / TODO / ERROR
    symbol: str         # ✓ ▶ ☐ ✖
    log_path: Path
    cpu_s: Optional[float]
    elap_s: Optional[float]
    queue: Optional[QueueInfo]

def read_enabled_stages(root: Path) -> List[str]:
    p = root / ".enabled_stages"
    if not p.exists():
        # fallback: guess by known stage dirs present in tree
        return []
    stages = []
    for line in p.read_text(errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        stages.append(line)
    return stages

def discover_molecules(root: Path) -> List[Path]:
    # molecule dir contains stage_* dirs
    mols = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        # heuristic: contains at least one stage_ directory
        if any((d / s).is_dir() for s in STAGE_INFO.keys()) or any(x.name.startswith("stage_") for x in d.iterdir() if x.is_dir()):
            mols.append(d)
    return mols

def compute_stage_status(mol_dir: Path, mol_name: str, stage: str, squeue_map: Dict[str, QueueInfo], color: bool) -> StageStatus:
    st_dir = mol_dir / stage
    logp = st_dir / "logs" / stage_log_name(stage)

    q = squeue_map.get(stage_jobname(mol_name, stage))
    done = is_normal_termination(logp)

    cpu_s, elap_s = parse_gaussian_times(logp)

    if done:
        sym = c("✓", Ansi.GREEN, color)
        return StageStatus(stage, "DONE", sym, logp, cpu_s, elap_s, q)

    if q is not None:
        # Use squeue time as "current elapsed"
        elap_run = parse_squeue_time_to_seconds(q.time_str)
        sym = c("▶", Ansi.YELLOW, color)
        return StageStatus(stage, q.state, sym, logp, cpu_s, elap_run if elap_run is not None else elap_s, q)

    # Not done, not in queue
    if logp.exists():
        # There is a log, but no normal termination and not in queue → likely crashed or canceled
        sym = c("✖", Ansi.RED, color)
        return StageStatus(stage, "ERROR", sym, logp, cpu_s, elap_s, None)

    sym = "☐"
    return StageStatus(stage, "TODO", sym, logp, None, None, None)

def progress_bar(done: int, total: int, width: int = 22) -> str:
    if total <= 0:
        return "[no stages]"
    frac = max(0.0, min(1.0, done / total))
    filled = int(round(frac * width))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + f"] {int(round(frac * 100)):d}%"

# ----------------------------
# Output
# ----------------------------

def print_info_block(enabled: List[str]) -> None:
    print("[INFO] Stage definitions:")
    for st in enabled:
        desc = STAGE_INFO.get(st, "(unknown stage)")
        print(f"  - {st}: {desc}")
    print()

def main() -> int:
    ap = argparse.ArgumentParser(description="Workflow status for Gaussian per-stage runs (wf_gaussian).")
    ap.add_argument("root", nargs="?", default="wf_gaussian", help="Workflow root directory (default: wf_gaussian)")
    ap.add_argument("--details", action="store_true", help="Show per-stage table for each molecule.")
    ap.add_argument("--summary-only", action="store_true", help="Only print totals + progress bar.")
    ap.add_argument("--color", action="store_true", help="Force ANSI colors.")
    ap.add_argument("--no-color", action="store_true", help="Disable ANSI colors.")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    if not root.exists():
        print(f"[ERROR] Root not found: {root}", file=sys.stderr)
        return 2

    color = supports_ansi(sys.stdout)
    if args.color:
        color = True
    if args.no_color:
        color = False

    enabled = read_enabled_stages(root)
    if not enabled:
        # fallback to default order if file missing
        enabled = ["stage_opt", "stage_sp_neutral", "stage_sp_anion", "stage_sp_cation"]

    user = os.environ.get("USER", "")
    squeue_map = get_squeue_map(user) if user else {}

    mol_dirs = discover_molecules(root)
    print(f"[INFO] Root: {root}")
    print(f"[INFO] Enabled stages: {' '.join(enabled)}")
    print(f"[INFO] Molecules found: {len(mol_dirs)}")

    if not args.summary_only:
        print_info_block(enabled)

    total_stages = len(mol_dirs) * len(enabled)
    total_done = 0
    total_running = 0
    total_pending = 0
    total_error = 0
    total_todo = 0

    # Precompute all statuses
    all_stats: Dict[str, List[StageStatus]] = {}
    for mol_dir in mol_dirs:
        mol = mol_dir.name
        stats = []
        for st in enabled:
            stats.append(compute_stage_status(mol_dir, mol, st, squeue_map, color))
        all_stats[mol] = stats

        for s in stats:
            if s.state == "DONE":
                total_done += 1
            elif s.state == "RUNNING":
                total_running += 1
            elif s.state == "PENDING":
                total_pending += 1
            elif s.state == "ERROR":
                total_error += 1
            elif s.state == "TODO":
                total_todo += 1
            else:
                # other SLURM states count as pending-ish
                total_pending += 1

    if args.summary_only:
        print(progress_bar(total_done, total_stages))
        print(f"[SUMMARY] done={total_done}/{total_stages}  running={total_running}  pending={total_pending}  error={total_error}  todo={total_todo}")
        return 0

    # Per-molecule compact line + optional details table
    for mol in sorted(all_stats.keys()):
        stats = all_stats[mol]
        done = sum(1 for s in stats if s.state == "DONE")
        rem = len(stats) - done
        symline = " ".join(f"{s.symbol}{s.stage.replace('stage_', '')}" for s in stats)

        print(f"{mol}")
        print(f"  {symline}")
        print(f"  remaining stages: {rem}/{len(stats)}")

        if args.details:
            # Table: Stage | State | Elapsed | CPU | Log
            print("  " + "-" * 78)
            print("  {:<16} {:<10} {:>10} {:>10}  {}".format("STAGE", "STATE", "ELAPSED", "CPU", "LOG"))
            for s in stats:
                el = fmt_hms(s.elap_s)
                cpu = fmt_hms(s.cpu_s)
                log_short = str(s.log_path.relative_to(root)) if s.log_path.exists() else str((s.log_path.parent).relative_to(root))
                print("  {:<16} {:<10} {:>10} {:>10}  {}".format(
                    s.stage, s.state, el, cpu, log_short
                ))
            print("  " + "-" * 78)
        print()

    print(progress_bar(total_done, total_stages))
    print(f"[SUMMARY] done={total_done}/{total_stages}  running={total_running}  pending={total_pending}  error={total_error}  todo={total_todo}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''

def write_submit_array_helpers(out_root: Path, cfg: WorkflowConfig, max_concurrent: int) -> None:
    # Helper scripts for SLURM job-array submission.
    # Usage:
    #   1) ./submit_all.sh --array [--chain]  -> builds array_jobs.list (sbatch commands)
    #   2) ./launch_array.sh [MAX_RUNNING]    -> submits submit_array.sh as a job array
    #
    # This is an "array of submissions": each array task issues one sbatch command.

    submit_array = r'''#!/usr/bin/env bash
#SBATCH --job-name=gauss_array
#SBATCH --output=logs/array_%A_%a.out
#SBATCH --error=logs/array_%A_%a.err
#SBATCH --partition=__ARRAY_PARTITION__
__ARRAY_ACCOUNT_LINE__
#SBATCH --time=__ARRAY_TIME__
#SBATCH --nodes=__ARRAY_NODES__
#SBATCH --ntasks-per-node=__ARRAY_NTASKS_PER_NODE__
#SBATCH --cpus-per-task=__ARRAY_CPUS_PER_TASK__
__ARRAY_MEM_LINE__
# NOTE:
#   This script supports TWO array modes, controlled by a file written by submit_all.sh:
#     - submit  (default): array_jobs.list contains shell commands (typically `cd ... && sbatch ./run.slurm ...`)
#     - compute           : array_jobs.list contains stage directories; each array task runs Gaussian directly
#
#   Mode file: .array_mode (content: "submit" or "compute")

set -euo pipefail

ROOT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "$ROOT_DIR"
mkdir -p logs

LIST="${ROOT_DIR}/array_jobs.list"
MODE_FILE="${ROOT_DIR}/.array_mode"
ARRAY_MODE="submit"
if [[ -f "$MODE_FILE" ]]; then
  ARRAY_MODE="$(tr -d ' \t\r\n' < "$MODE_FILE")"
fi
if [[ "$ARRAY_MODE" != "submit" && "$ARRAY_MODE" != "compute" ]]; then
  echo "[WARN] Unknown array mode '$ARRAY_MODE' in $MODE_FILE; falling back to 'submit'."
  ARRAY_MODE="submit"
fi

if [[ ! -f "$LIST" ]]; then
  echo "[ERROR] Missing $LIST. Run ./submit_all.sh --array first."
  exit 2
fi

LINE="$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$LIST")"
if [[ -z "${LINE}" ]]; then
  echo "[ERROR] Empty entry for SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}"
  exit 2
fi

echo "[ARRAY_TASK] id=${SLURM_ARRAY_TASK_ID} mode=${ARRAY_MODE}"

if [[ "$ARRAY_MODE" == "submit" ]]; then
  echo "[CMD] $LINE"
  eval "$LINE"
else
  # compute mode: LINE is a stage directory (absolute or relative to ROOT_DIR)
  STAGE_DIR="$LINE"
  if [[ "$STAGE_DIR" != /* ]]; then
    STAGE_DIR="${ROOT_DIR}/${STAGE_DIR}"
  fi
  if [[ ! -d "$STAGE_DIR" ]]; then
    echo "[ERROR] Stage directory not found: $STAGE_DIR"
    exit 3
  fi
  cd "$STAGE_DIR"
  if [[ ! -f "./run.slurm" ]]; then
    echo "[ERROR] Missing run.slurm in: $STAGE_DIR"
    exit 3
  fi
  # run.slurm is a normal bash script (SBATCH headers are ignored by bash)
  chmod +x ./run.slurm 2>/dev/null || true
  bash ./run.slurm input.gjf
fi
'''

    # Fill SBATCH defaults for compute-array mode (used only when .array_mode == compute).
    part = getattr(cfg.slurm, "partition", None) or "standard"
    tim = getattr(cfg.slurm, "time_limit", None) or "0-01:00:00"
    nodes = int(getattr(cfg.slurm, "nodes", 1) or 1)
    ntpn = int(getattr(cfg.slurm, "ntasks_per_node", 1) or 1)
    cpt = int(getattr(cfg.slurm, "cpus_per_task", 1) or 1)
    acct = getattr(cfg.slurm, "account", None)
    mem_per_cpu = getattr(cfg.slurm, "mem_per_cpu", None)
    account_line = f"#SBATCH --account={acct}" if acct else ""
    mem_line = f"#SBATCH --mem-per-cpu={mem_per_cpu}" if mem_per_cpu else ""

    # __ARRAY_ACCOUNT_LINE__ / __ARRAY_MEM_LINE__ each sit on their own
    # template line; drop that whole line when the setting is unset, rather
    # than leaving a blank line where an #SBATCH directive would go.
    submit_array_filled = "\n".join(
        line for line in submit_array.split("\n")
        if (line != "__ARRAY_ACCOUNT_LINE__" or account_line)
        and (line != "__ARRAY_MEM_LINE__" or mem_line)
    )
    submit_array_filled = (
        submit_array_filled
        .replace("__ARRAY_PARTITION__", str(part))
        .replace("__ARRAY_ACCOUNT_LINE__", account_line)
        .replace("__ARRAY_TIME__", str(tim))
        .replace("__ARRAY_NODES__", str(nodes))
        .replace("__ARRAY_NTASKS_PER_NODE__", str(ntpn))
        .replace("__ARRAY_CPUS_PER_TASK__", str(cpt))
        .replace("__ARRAY_MEM_LINE__", mem_line)
    )

    write_file(out_root / "submit_array.sh", submit_array_filled, make_executable=True)

    launch_array = f'''#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
LIST="${{ROOT_DIR}}/array_jobs.list"

if [[ ! -f "$LIST" ]]; then
  echo "[ERROR] Missing $LIST. Run ./submit_all.sh --array first."
  exit 2
fi

N="$(wc -l < "$LIST" | tr -d ' ')"
if [[ -z "$N" || "$N" -le 0 ]]; then
  echo "[INFO] Nothing to submit (N=$N)."
  exit 0
fi

MAX_RUNNING="${{1:-{max_concurrent}}}"

mkdir -p "${{ROOT_DIR}}/logs"

echo "[INFO] Submitting $N commands as job array with max concurrent tasks: $MAX_RUNNING"
sbatch --array=1-"$N"%${{MAX_RUNNING}} "${{ROOT_DIR}}/submit_array.sh"
'''
    write_file(out_root / "launch_array.sh", launch_array, make_executable=True)




def write_readme(out_root: Path, cfg: WorkflowConfig) -> None:
    """
    Write README.md explaining array submission, chain mode, restarts, and post-processing.
    """
    stages = enabled_stages(cfg)

    md = "# Gaussian workflow (generated)\n\n"
    md += "This folder was generated by `prep_gaussian_workflow_array.py`.\n\n"
    md += "## Layout\n"
    md += "- One subfolder per molecule\n"
    md += "- In **per_stage** workflow, each molecule contains stage folders:\n"
    for st in stages:
        md += f"  - {st}\n"
    md += "\n## Launch with SLURM job arrays\n\n"
    md += "### 1) Build the array command list (no submissions yet)\n"
    md += "From this folder:\n\n"
    md += "```bash\n./submit_all.sh --array\n```\n\n"
    md += "**Optional (true compute-array):**\n\n"
    md += "```bash\n./submit_all.sh --array --array-mode compute\n```\n\n"

    md += "This creates `array_jobs.list` with one command per molecule (safe mode: next missing stage only).\n\n"
    md += "### 2) Submit the SLURM array\n"
    md += "Choose a concurrency limit (example: 50):\n\n"
    md += "```bash\nN=$(wc -l < array_jobs.list)\nsbatch --array=1-$N%50 submit_array.sh\n```\n\n"
    md += "Or use the helper:\n\n"
    md += "```bash\n./launch_array.sh 50\n```\n\n"
    md += "## Chain mode (dependencies)\n"
    md += "Submit all enabled stages per molecule with `afterok` dependencies:\n\n"
    md += "```bash\n./submit_all.sh --array --chain\n./launch_array.sh 50\n```\n\n"
    md += "## Restarting after crashes\n"
    md += "The generated run scripts are **idempotent**:\n"
    md += "- They **skip** if the stage log already contains `Normal termination of Gaussian`.\n"
    md += "- If a previous log exists but is incomplete/failed, it is rotated to `*.bak_YYYYmmdd-HHMMSS.log`.\n\n"
    md += "To restart:\n\n"
    md += "```bash\n./submit_all.sh --array\nN=$(wc -l < array_jobs.list)\n[[ $N -gt 0 ]] && sbatch --array=1-$N%50 submit_array.sh\n```\n\n"
    md += "## Status\n\n```bash\npython status.py .\n```\n\n"
    md += "## Post-processing and plotting\n"
    md += "If present in this folder:\n"
    md += "- `gaussian_pp.py` : parse Gaussian logs, extract dipoles, PG/SHG, point group, etc.\n"
    md += "- `plot_data.py`   : plotting utilities for the post-processed CSV\n\n"
    md += "Typical usage (adapt to your filenames):\n\n"
    md += "```bash\npython gaussian_pp.py .\npython plot_data.py summary.csv\n```\n"

    write_file(out_root / "README.md", md)
def write_chain_submit_helper(out_root: Path) -> None:
    """Helper used when submit_all.sh is invoked with --array --chain.

    We cannot precompute SLURM job-ids in array-list generation mode, so we queue one command per molecule:
        bash submit_chain_one.sh <molecule_dirname>

    This helper then submits all remaining stages with proper afterok dependencies.
    """
    script = r'''#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
MOL="${1:-}"
if [[ -z "$MOL" ]]; then
  echo "[ERROR] Usage: $0 <molecule_dirname>"
  exit 2
fi

ENABLED_FILE="${ROOT_DIR}/.enabled_stages"
if [[ ! -f "$ENABLED_FILE" ]]; then
  echo "[ERROR] Missing ${ENABLED_FILE}."
  exit 2
fi

# Read enabled stages (space-separated or newline-separated)
mapfile -t _st_lines < "$ENABLED_FILE"
ENABLED_STAGES=()
for ln in "${_st_lines[@]}"; do
  for tok in $ln; do
    [[ -n "$tok" ]] && ENABLED_STAGES+=("$tok")
  done
done

if [[ "${#ENABLED_STAGES[@]}" -eq 0 ]]; then
  echo "[ERROR] No enabled stages found in ${ENABLED_FILE}."
  exit 2
fi

HAVE_SQUEUE=0
if command -v squeue >/dev/null 2>&1; then
  HAVE_SQUEUE=1
fi

is_finished() {
  local log="$1"
  [[ -f "$log" ]] && grep -q "Normal termination of Gaussian" "$log"
}

is_running_or_pending() {
  local jobname="$1"
  if [[ "$HAVE_SQUEUE" -eq 0 ]]; then
    return 1
  fi
  squeue -u "$USER" -h -o "%j %T" | awk -v j="$jobname" '$1==j {print $2}' | grep -Eq "RUNNING|PENDING"
}

pick_input() {
  local mol_dir="$1"
  local stage_dir="$2"
  local stage_name="$3"

  local mol_name
  mol_name="$(basename "$mol_dir")"
  local chk="${mol_dir}/chk/${mol_name}.chk"
  local chk_found=0
  if [[ -s "$chk" ]]; then
    chk_found=1
  fi

  local log="${stage_dir}/logs/${stage_name}.log"
  local restart="${stage_dir}/input.restart.gjf"

  if [[ "$chk_found" -eq 1 && -f "$restart" && -f "$log" ]] && ! is_finished "$log"; then
    echo "input.restart.gjf"
  else
    echo "input.gjf"
  fi
}

mol_dir="${ROOT_DIR}/${MOL}"
if [[ ! -d "$mol_dir" ]]; then
  echo "[ERROR] Molecule directory not found: $mol_dir"
  exit 2
fi

prev_jid=""
for st in "${ENABLED_STAGES[@]}"; do
  stage_dir="${mol_dir}/${st}"
  if [[ ! -d "$stage_dir" ]]; then
    continue
  fi
  runslurm="${stage_dir}/run.slurm"
  if [[ ! -f "$runslurm" ]]; then
    continue
  fi

  log="${stage_dir}/logs/${st}.log"
  if is_finished "$log"; then
    continue
  fi

  jobname="${MOL}_${st}"
  if is_running_or_pending "$jobname"; then
    echo "[SKIP] ${MOL} :: ${st} already RUNNING/PENDING (${jobname})"
    exit 0
  fi

  input="$(pick_input "$mol_dir" "$stage_dir" "$st")"

  sbatch_cmd=(sbatch)
  if [[ -n "$prev_jid" ]]; then
    sbatch_cmd+=(--dependency="afterok:${prev_jid}")
  fi

  echo "[SUBMIT_CHAIN] ${MOL} :: ${st} (input=${input})"
  out="$(
    cd "$stage_dir" && "${sbatch_cmd[@]}" "./run.slurm" "$input"
  )"

  echo "$out"
  jid="$(echo "$out" | awk '{print $NF}' | tr -d '\r')"
  if [[ -z "$jid" || ! "$jid" =~ ^[0-9]+$ ]]; then
    echo "[ERROR] Could not parse jobid for ${MOL} :: ${st}"
    exit 1
  fi
  prev_jid="$jid"
done
'''
    write_file(out_root / "submit_chain_one.sh", script, make_executable=True)

def write_status_py(out_root: Path) -> None:
    write_file(out_root / "status.py", STATUS_PY, make_executable=True)


def copy_aux_scripts(out_root: Path, script_dir: Path) -> None:
    """
    Copy auxiliary scripts into out_root if they exist next to the generator:
      - gaussian_pp.py
      - plot_data.py
    """
    for fn in ("gaussian_pp.py", "plot_data.py"):
        src = script_dir / fn
        if src.exists():
            dst = out_root / fn
            try:
                dst.write_text(src.read_text())
                os.chmod(dst, 0o755)
                print(f"[OK] Copied {fn} -> {dst}")
            except Exception as e:
                print(f"[WARN] Could not copy {fn}: {e}")


def write_cancel_all_jobs(out_root: Path) -> None:
    script = r'''#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
echo "[INFO] Root: $ROOT_DIR"

command -v squeue >/dev/null 2>&1 || { echo "[ERROR] squeue not found"; exit 2; }
command -v scancel >/dev/null 2>&1 || { echo "[ERROR] scancel not found"; exit 2; }

mapfile -t MOLS < <(find "$ROOT_DIR" -mindepth 1 -maxdepth 1 -type d -printf "%f
" | sort)
USER="${USER:-$(whoami)}"
to_cancel=()

while read -r jid jname; do
  for m in "${MOLS[@]}"; do
    if [[ "$jname" == "${m}_"* ]]; then
      to_cancel+=("$jid")
      break
    fi
  done
done < <(squeue -u "$USER" -h -o "%i %j")

if [[ "${#to_cancel[@]}" -eq 0 ]]; then
  echo "[INFO] No matching jobs to cancel."
  exit 0
fi

echo "[INFO] Cancelling ${#to_cancel[@]} jobs..."
scancel "${to_cancel[@]}"
echo "[OK] Done."
'''
    write_file(out_root / "cancel_all_jobs.sh", script, make_executable=True)


def write_clean_completed(out_root: Path) -> None:
    script = r'''#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
echo "[INFO] Root: $ROOT_DIR"

is_finished() { [[ -f "$1" ]] && grep -q "Normal termination of Gaussian" "$1"; }

removed=0
checked=0
mapfile -t STAGE_DIRS < <(find "$ROOT_DIR" -type f -name "run.slurm" -print0 | xargs -0 -n1 dirname | sort -u)

for sd in "${STAGE_DIRS[@]}"; do
  checked=$((checked+1))
  st="$(basename "$sd")"
  log="$sd/logs/${st}.log"
  is_finished "$log" || continue
  for pat in "*.rwf" "*.int" "*.d2e" "*.scr" "fort.*" "*.tmp" "core.*"; do
    if ls "$sd"/$pat >/dev/null 2>&1; then
      rm -f "$sd"/$pat || true
      removed=$((removed+1))
    fi
  done
done

echo "[SUMMARY] checked=$checked removed_groups=$removed"
'''
    write_file(out_root / "clean_completed.sh", script, make_executable=True)


def write_auto_postprocess_scripts(out_root: Path, cfg: WorkflowConfig) -> None:
    """Write per-molecule optimized-geometry extraction helpers."""
    if not _auto_opt_postprocess_enabled(cfg):
        return

    shell = r'''#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -n "${SHINE_ROOT:-}" ]]; then
  export PYTHONPATH="${SHINE_ROOT}:${PYTHONPATH:-}"
fi

PY="${SHINE_PYTHON:-python3}"
exec "$PY" "$SCRIPT_DIR/postprocess_completed_opt.py" "$@"
'''

    py = r'''#!/usr/bin/env python3
"""Extract one optimized Gaussian geometry after a successful SHINE opt job.

This helper is generated by SHINE next to workflow_config.yaml.  It is called
by stage_opt/run.slurm after Gaussian and formchk have both completed.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if os.environ.get("SHINE_ROOT"):
    sys.path.insert(0, os.environ["SHINE_ROOT"])

try:
    import yaml  # type: ignore
except Exception as exc:
    raise SystemExit(
        "[ERROR] PyYAML is required for SHINE Gaussian post-processing. "
        "Load a Python environment with yaml available."
    ) from exc

try:
    from shine.backends.gaussian import postprocess as gpp
except Exception as exc:
    raise SystemExit(
        "[ERROR] Could not import SHINE. Set SHINE_ROOT=/path/to/SHINE "
        "or install SHINE in the Python environment used on this cluster."
    ) from exc


def _as_tuple2(value):
    if not value:
        return None
    vals = list(value)
    if len(vals) != 2:
        return None
    return (int(vals[0]), int(vals[1]))


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Extract the optimized XYZ for one completed Gaussian molecule."
    )
    ap.add_argument("--mol-dir", required=True, help="Molecule workflow directory.")
    ap.add_argument(
        "--config",
        default=None,
        help="Workflow config. Defaults to workflow_config.yaml next to this helper.",
    )
    args = ap.parse_args()

    script_dir = Path(__file__).resolve().parent
    cfg_path = Path(args.config).resolve() if args.config else script_dir / "workflow_config.yaml"
    if not cfg_path.exists():
        raise SystemExit(f"[ERROR] Missing workflow config: {cfg_path}")

    cfg = yaml.safe_load(cfg_path.read_text()) or {}
    pp = cfg.get("postprocess", {}) or {}
    extract_xyz = pp.get("extract_xyz")
    if not extract_xyz:
        print("[INFO] gaussian.postprocess.extract_xyz is not set; skipping XYZ export.")
        return 0

    mol_dir = Path(args.mol_dir).resolve()
    if not mol_dir.is_dir():
        raise SystemExit(f"[ERROR] Molecule directory not found: {mol_dir}")

    outdir = Path(str(extract_xyz))
    if not outdir.is_absolute():
        outdir = (script_dir / outdir).resolve()

    rec = gpp.process_system(mol_dir)
    if not rec.opt_finished:
        raise SystemExit(
            f"[ERROR] Gaussian opt stage is not marked as normally terminated for {mol_dir.name}."
        )

    n_written, n_missing = gpp.export_selected_xyz(
        [rec],
        outdir,
        ids=[rec.system],
        geometry_source=str(pp.get("extract_geometry_source", "auto")),
        orientation_block=str(pp.get("extract_orientation_block", "standard")),
        align_mode=str(pp.get("extract_align", "none")),
        force_inertia=bool(pp.get("extract_force_inertia", False)),
        force_inplane_inertia=bool(pp.get("extract_force_inplane_inertia", False)),
        plane_threshold=float(pp.get("extract_plane_threshold", 0.01)),
        include_h_in_plane_fit=bool(pp.get("extract_include_h_in_plane_fit", False)),
        no_symmetry=bool(pp.get("extract_no_symmetry", False)),
        symmetry_order=int(pp.get("extract_symmetry_order", 0)),
        symmetry_threshold=float(pp.get("extract_symmetry_threshold", 0.15)),
        symmetry_min_n=int(pp.get("extract_symmetry_min_n", 3)),
        symmetry_max_n=int(pp.get("extract_symmetry_max_n", 8)),
        align_indices=gpp._parse_atom_selection(pp.get("extract_align_atoms")),
        prefer_axis_atoms=pp.get("extract_prefer_axis_atoms"),
        axis_indices=_as_tuple2(pp.get("extract_axis_indices")),
        zero_based=bool(pp.get("extract_zero_based", False)),
    )
    if n_written < 1:
        raise SystemExit(
            f"[ERROR] Could not export optimized XYZ for {rec.system}; missing_or_unparsed={n_missing}."
        )

    print(f"[OK] Optimized XYZ exported for {rec.system} -> {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

    write_file(out_root / "postprocess_completed_opt.sh", shell, make_executable=True)
    write_file(out_root / "postprocess_completed_opt.py", py, make_executable=True)


YAML_HELP_TEXT = """# ============================================================================
# HOW TO USE workflow_config.yaml
# ============================================================================
#
# method/basis/mem/nproc set the Gaussian header (%mem, %nprocshared, and route).
#
# route_extra is appended verbatim to the route line, e.g.:
#   route_extra: "SCF=XQC Integral=UltraFine EmpiricalDispersion=GD3"
#
# Unified OPT stage (stage_opt):
# gaussian:
#   optimization:
#     opt: Tight
#     calcfc: false
#     freeze_atoms: []       # e.g. [1-20] or "1-20,25"; emits X i F lines
#     modredundant: []       # optional extra raw ModRedundant lines
#     symmetry:
#       mode: none      # none | follow | pg
#       pg: null        # e.g. Cs, C2v, D2h (used only if mode: pg)
#
# Symmetry modes:
#   none   -> NoSymm (default)
#   follow -> Symm=Follow
#   pg     -> Symm(PG=<pg>,Follow) if pg is given, else Symm=Follow
#
# Enable/disable stages:
# stages:
#   opt: true
#   sp_neutral: true
#   sp_anion: true
#   sp_cation: true
#
# SLURM: env_lines is inserted near the top of each run.slurm.
# Put GAUSS_SCRDIR setup + module load there.
# Use slurm.chdir: submit_dir for portable run.slurm files when submit_all.sh
# submits from inside each stage directory. The default is absolute.
#
# Automatic optimized-geometry extraction after successful stage_opt:
# postprocess:
#   auto_after_opt: true             # default true when extract_xyz is set
#   auto_after_opt_strict: true      # fail job if extraction fails
#   extract_xyz: optimized_geometries
#   extract_geometry_source: auto    # .fchk first; log fallback
#   extract_align: shine             # none | center | shine
#   extract_force_inplane_inertia: true  # planar-core long-axis convention
# ============================================================================
"""


def maybe_append_yaml_help(cfg_path: Path) -> None:
    if not cfg_path.exists():
        return
    txt = cfg_path.read_text()
    if "HOW TO USE workflow_config.yaml" in txt:
        return
    cfg_path.write_text(txt.rstrip() + "\n\n" + YAML_HELP_TEXT + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare SLURM-ready Gaussian16 per-stage workflows.")
    ap.add_argument("--inp", required=True, help="Input .xyz file or directory (recursively searched).")
    ap.add_argument("--config", default=None, help="YAML/JSON config file.")
    ap.add_argument(
        "--workflow",
        choices=["per_stage", "link1"],
        default="per_stage",
        help="Workflow style: per_stage (default) creates one folder+SLURM job per stage; "
             "link1 creates one Gaussian input with --Link1-- blocks + one SLURM job per molecule."
    )
    ap.add_argument(
        "--array",
        action="store_true",
        help="Generate SLURM job-array submission helpers (submit_array.sh, launch_array.sh) and enable --array mode in submit_all.sh."
    )
    ap.add_argument("--out", default=None)
    ap.add_argument("--g16-exec", default=None)
    ap.add_argument("--use-redirect", action="store_true")
    ap.add_argument("--no-clean-scratch", action="store_true")

    # Gaussian basics
    ap.add_argument("--method", default=None)
    ap.add_argument("--basis", default=None)
    ap.add_argument("--mem", default=None)
    ap.add_argument("--nproc", type=int, default=None)
    ap.add_argument("--route-extra", default=None)
    ap.add_argument("--solvent", default=None)

    ap.add_argument("--mult-neutral", type=int, default=None)
    ap.add_argument("--mult-anion", type=int, default=None)
    ap.add_argument("--mult-cation", type=int, default=None)

    # unified opt
    ap.add_argument("--opt", default=None)
    ap.add_argument("--calcfc", action="store_true")
    ap.add_argument("--symm-mode", default=None)
    ap.add_argument("--symm-pg", default=None)

    # slurm
    ap.add_argument("--partition", default=None)
    ap.add_argument("--account", default=None)
    ap.add_argument("--time", default=None)
    ap.add_argument("--nodes", type=int, default=None)
    ap.add_argument("--ntasks-per-node", type=int, default=None)
    ap.add_argument("--cpus-per-task", type=int, default=None)
    ap.add_argument("--stdout", default=None)
    ap.add_argument("--stderr", default=None)
    ap.add_argument("--env-lines", default=None)

    # submit
    ap.add_argument("--submit-chunk", type=int, default=None)
    ap.add_argument("--submit-sleep", type=int, default=None)

    args = ap.parse_args()

    cfg_path = Path(args.config).resolve() if args.config else None
    raw = load_config(cfg_path) if cfg_path else {}
    cfg = build_cfg(raw, args)

    if cfg_path:
        print(f"[INFO] Loaded config from {cfg_path}")
        maybe_append_yaml_help(cfg_path)

    inp = Path(args.inp).expanduser().resolve()
    xyz_files = find_xyz(inp)
    if not xyz_files:
        die(f"No .xyz found under: {inp}")

    out_root = Path(cfg.out).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    for xyz in xyz_files:
        mol_name = xyz.stem
        title, coords = coords_block_from_xyz(xyz)
        mol_dir = out_root / mol_name
        mol_dir.mkdir(parents=True, exist_ok=True)
        (write_link1_inputs if args.workflow == "link1" else write_stage_inputs)(mol_dir, mol_name, title, coords, cfg)
        print(f"[OK] Prepared {mol_dir}")

    write_enabled_stages_file(out_root, cfg)
    write_submit_all_sh(out_root, cfg, workflow=args.workflow)
    if args.array:
        max_concurrent = 5
        if getattr(cfg, "submit", None) is not None and getattr(cfg.submit, "chunk", None) is not None:
            max_concurrent = int(cfg.submit.chunk)
        write_submit_array_helpers(out_root, cfg, max_concurrent=max_concurrent)
        write_chain_submit_helper(out_root)
    write_auto_postprocess_scripts(out_root, cfg)
    write_status_py(out_root)
    write_cancel_all_jobs(out_root)
    write_clean_completed(out_root)

    # Copy auxiliary post-processing + plotting scripts if available next to the generator
    copy_aux_scripts(out_root, Path(__file__).resolve().parent)

    # Write README instructions
    write_readme(out_root, cfg)

    print(f"[OK] Wrote {out_root/'submit_all.sh'}")
    print(f"[OK] Wrote {out_root/'status.py'}")
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())
