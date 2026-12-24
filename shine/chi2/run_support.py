"""shine.chi2.run_support
==========================
Helpers added in v3.6 for the chi2 pipeline: coverage (N_s) precedence, unit
mode resolution, per-molecule beta assignment, run IDs, and persistence of the
computed tensors so that ``chi2 plot`` reproduces ``chi2 run`` exactly.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .. import units as U

TENSORS_FILE = "chi2_tensors.npz"
SETTINGS_FILE = "chi2_run_settings.json"


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def canonical_mol_id(value) -> str:
    """Canonical molecule ID: basename without a structure-file extension."""
    s = str(value).strip()
    s = s.replace("\\", "/").rsplit("/", 1)[-1]
    for ext in (".xyz", ".gjf", ".com", ".log", ".out", ".pdb", ".mol", ".sdf"):
        if s.lower().endswith(ext):
            s = s[: -len(ext)]
            break
    return s


def ensure_mol_id(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "mol_id" not in out.columns:
        id_col = next((c for c in ("molecule", "system", "name", "mol") if c in out.columns), None)
        out["mol_id"] = (out[id_col].astype(str) if id_col else
                         pd.Series([f"row_{i:05d}" for i in range(len(out))], index=out.index))
    out["mol_id"] = out["mol_id"].map(canonical_mol_id)
    return out


def _lookup(mapping: dict, mol_id: str):
    """Exact key first, then a unique glob key."""
    if mol_id in mapping:
        return mapping[mol_id]
    hits = [k for k in mapping if any(c in str(k) for c in "*?[") and fnmatch.fnmatchcase(mol_id, str(k))]
    if len(hits) > 1:
        raise ValueError(f"Molecule {mol_id!r} matches several patterns {hits}")
    return mapping[hits[0]] if hits else None


# ---------------------------------------------------------------------------
# C1: surface density precedence
# ---------------------------------------------------------------------------

def yaml_coverage(chi2_cfg: dict):
    """Return the YAML coverage spec in Ang^-2: float, {mol_id: float}, or None."""
    if chi2_cfg.get("N_s") is not None:
        v = chi2_cfg["N_s"]
        if isinstance(v, dict):
            return {str(k): float(x) for k, x in v.items()}
        return float(v)
    cov = chi2_cfg.get("coverage")
    if cov is None:
        return None
    if isinstance(cov, dict) and "value" in cov:
        return U.coverage_to_ang2(cov["value"], cov.get("unit", "ang^-2"))
    if isinstance(cov, dict):
        return {str(k): U.coverage_to_ang2(x["value"], x.get("unit", "ang^-2"))
                if isinstance(x, dict) else float(x) for k, x in cov.items()}
    return float(cov)


def resolve_coverage(df: pd.DataFrame, chi2_cfg: dict, units_mode: str, log=print) -> tuple[pd.DataFrame, dict]:
    """Apply N_s precedence: YAML chi2.N_s/coverage > descriptor column > error.

    In ``model_legacy`` mode a missing coverage falls back to 1 Ang^-2 (the
    published convention) with a warning.  Returns (df, info).
    """
    out = df.copy()
    spec = yaml_coverage(chi2_cfg)
    has_col = "N_s" in out.columns and out["N_s"].notna().any()
    source = None
    if spec is not None:
        if isinstance(spec, dict):
            vals = []
            for mid in out["mol_id"].astype(str):
                v = _lookup(spec, mid)
                if v is None:
                    if has_col:
                        v = float("nan")
                    else:
                        raise ValueError(f"chi2.N_s has no entry for molecule {mid!r}")
                vals.append(v)
            vals = np.asarray(vals, dtype=float)
            if has_col:
                vals = np.where(np.isfinite(vals), vals, out["N_s"].to_numpy(dtype=float))
            new = vals
        else:
            new = np.full(len(out), float(spec))
        if has_col:
            old = out["N_s"].to_numpy(dtype=float)
            if np.any(np.isfinite(old) & ~np.isclose(old, new)):
                log("  N_s: YAML value overrides the descriptor column")
        out["N_s"] = new
        source = "yaml"
    elif has_col:
        if out["N_s"].isna().any():
            raise ValueError("Descriptor column N_s has missing values; set chi2.N_s in the YAML")
        source = "descriptors"
    elif units_mode == "model_legacy":
        warnings.warn("No surface density given (chi2.N_s or descriptor column); using the "
                      "legacy default N_s = 1 Ang^-2 (model units).")
        out["N_s"] = 1.0
        source = "legacy_default"
    else:
        raise ValueError("units=si_sheet needs a surface density: set chi2.N_s (Ang^-2) or "
                         "chi2.coverage: {value: 1.0, unit: nm^-2}")
    ns = out["N_s"].to_numpy(dtype=float)
    if np.any(~np.isfinite(ns)) or np.any(ns <= 0):
        raise ValueError("N_s must be positive and finite for every row")
    per_mol = out.groupby("mol_id")["N_s"].first().to_dict()
    return out, {"source": source, "per_molecule_ang2": {k: float(v) for k, v in per_mol.items()}}


# ---------------------------------------------------------------------------
# Unit mode
# ---------------------------------------------------------------------------

def resolve_efish_model(chi2_cfg: dict) -> str:
    """efish.model > explicit include_efish > default 'none' (v4.0)."""
    from .efish import normalise_model
    ef = chi2_cfg.get("efish")
    if isinstance(ef, dict) and ef.get("model") is not None:
        return normalise_model(ef["model"])
    if isinstance(ef, (str, bool)):
        return normalise_model(ef)
    if "include_efish" in chi2_cfg and chi2_cfg["include_efish"] is not None:
        v = chi2_cfg["include_efish"]
        on = v if isinstance(v, bool) else str(v).strip().lower() in {"1", "true", "yes", "on"}
        return "legacy_dipole" if on else "none"
    return "none"


def resolve_units_mode(requested, substrate_units: str, include_efish,
                       ct_enabled: bool, log=print, substrate_chi3_units: str = "normalised") -> str:
    req = str(requested or "auto").strip().lower()
    if req == "auto":
        mode = "si_sheet" if substrate_units == "m2/V" else "model_legacy"
        if mode == "model_legacy":
            warnings.warn(
                "chi2.units=auto: the substrate tensor has no absolute scale "
                f"({substrate_units}); running in model_legacy units. The molecule/substrate "
                "ratio is then not physical. Give substrate.sheet_scale_m2_per_V or a "
                "Wannier90 table with cell_height_ang for calibrated results.")
    else:
        mode = U.normalise_unit_mode(req)
    if mode == "si_sheet":
        if substrate_units != "m2/V":
            raise ValueError(
                f"units=si_sheet needs an absolute substrate tensor in m^2/V; got {substrate_units}. "
                "Set substrate.sheet_scale_m2_per_V (presets) or substrate.cell_height_ang "
                "(Wannier90 pm/V tables), or use units: model_legacy.")
        model = include_efish if isinstance(include_efish, str) else (
            "legacy_dipole" if include_efish else "none")
        if model == "legacy_dipole":
            raise ValueError(
                "The legacy EFISH term (F = N_s mu / eps) is defined only in model units. "
                "Use efish.model: charge_transfer or none for units=si_sheet.")
        if model == "charge_transfer" and substrate_chi3_units != "m3/V2":
            raise ValueError(
                "efish.model=charge_transfer needs an absolute substrate chi3 (sheet, m^3/V^2): "
                "set substrate.chi3_sheet_scale_m3_per_V2.")
        if ct_enabled:
            raise ValueError("chi2_int (CT term) is defined only in model units; disable it for si_sheet.")
    else:
        if include_efish == "charge_transfer":
            raise ValueError("efish.model=charge_transfer is defined in SI units only; use units: si_sheet.")
        if substrate_units == "m2/V":
            warnings.warn("units=model_legacy with an absolute (m^2/V) substrate: molecule and "
                          "substrate are in different units.")
    log(f"  Units: {mode} (substrate chi2 in {substrate_units})")
    return mode


def mol_scale_for(mode: str) -> float:
    return U.model_to_sheet_scale(1.0) if mode == "si_sheet" else 1.0


# ---------------------------------------------------------------------------
# C2/C3: per-molecule beta assignment
# ---------------------------------------------------------------------------

def inject_betas(df: pd.DataFrame, betas: dict, source: str, metas: Optional[dict] = None) -> pd.DataFrame:
    """Write the molecular-frame beta of each molecule into its own rows."""
    out = df.copy()
    if "beta_mol_sos" not in out.columns:
        out["beta_mol_sos"] = [None] * len(out)
    if "beta_source" not in out.columns:
        out["beta_source"] = "two_level"
    col = list(out["beta_mol_sos"])
    src = list(out["beta_source"])
    for i, mid in enumerate(out["mol_id"].astype(str)):
        if mid in betas:
            col[i] = np.asarray(betas[mid])
            src[i] = source
    out["beta_mol_sos"] = col
    out["beta_source"] = src
    return out


def sos_targets(cfg: dict, mol_ids: list[str]) -> dict:
    """Map mol_id -> (casida_dir, static_dir) for SOS, rejecting ambiguous inputs.

    ``octopus.casida_dirs: {mol_id: {casida_dir:, static_dir:}}`` assigns per
    molecule.  A single ``octopus.casida_dir`` is accepted only for a single
    molecule or together with ``octopus.casida_mol_id``.
    """
    oct_cfg = cfg.get("octopus", {}) or {}
    per = oct_cfg.get("casida_dirs")
    if isinstance(per, dict) and per:
        out = {}
        for mid in mol_ids:
            spec = _lookup({str(k): v for k, v in per.items()}, mid)
            if spec is None:
                continue
            if isinstance(spec, str):
                root = Path(spec)
                out[mid] = (root / "casida", root / "static")
            else:
                out[mid] = (Path(spec.get("casida_dir", "casida")), Path(spec.get("static_dir", "static")))
        return out
    cdir = Path(oct_cfg.get("casida_dir", "casida"))
    sdir = Path(oct_cfg.get("static_dir", "static"))
    target = oct_cfg.get("casida_mol_id")
    if target is not None:
        target = canonical_mol_id(target)
        if target not in mol_ids:
            raise ValueError(f"octopus.casida_mol_id={target!r} is not among the molecules {mol_ids}")
        return {target: (cdir, sdir)}
    if len(mol_ids) == 1:
        return {mol_ids[0]: (cdir, sdir)}
    if cdir.exists():
        raise ValueError(
            f"A single Casida directory ({cdir}) with {len(mol_ids)} molecules is ambiguous. "
            "Set octopus.casida_mol_id, or octopus.casida_dirs per molecule.")
    return {}


# ---------------------------------------------------------------------------
# C6/C7: run IDs and persistence
# ---------------------------------------------------------------------------

def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, complex):
        return {"re": obj.real, "im": obj.imag}
    if isinstance(obj, Path):
        return str(obj)
    return obj


def make_run_id(settings: dict, betas: dict) -> str:
    h = hashlib.sha1()
    h.update(json.dumps(_jsonable(settings), sort_keys=True, default=str).encode())
    for k in sorted(betas):
        h.update(k.encode())
        h.update(np.ascontiguousarray(np.asarray(betas[k], dtype=complex)).tobytes())
    return h.hexdigest()[:12]


def save_run(outdir: Path, df_eff: pd.DataFrame, settings: dict) -> tuple[Path, Path]:
    outdir = Path(outdir)
    n = len(df_eff)
    chi = np.zeros((n, 3, 3, 3), dtype=complex)
    beta = np.zeros((n, 3, 3, 3), dtype=complex)
    has_beta = np.zeros(n, dtype=bool)
    for i, (c, b) in enumerate(zip(df_eff["chi2_eff"],
                                   df_eff.get("beta_mol_sos", pd.Series([None] * n)))):
        if isinstance(c, np.ndarray):
            chi[i] = c
        if b is not None and not (isinstance(b, float) and math.isnan(b)):
            arr = np.asarray(b)
            if arr.size == 27:
                beta[i] = arr.reshape(3, 3, 3)
                has_beta[i] = True
    tpath = outdir / TENSORS_FILE
    np.savez_compressed(tpath, chi2_eff=chi, beta_mol=beta, has_beta=has_beta,
                        run_id=np.array(settings.get("run_id", "")))
    spath = outdir / SETTINGS_FILE
    spath.write_text(json.dumps(_jsonable(settings), indent=2, sort_keys=True, default=str))
    return tpath, spath


def load_run(outdir: Path) -> tuple[pd.DataFrame, dict]:
    """Return (df_eff with chi2_eff and beta_mol_sos restored, settings)."""
    outdir = Path(outdir)
    summary = outdir / "chi2_summary.csv"
    tpath = outdir / TENSORS_FILE
    spath = outdir / SETTINGS_FILE
    for p in (summary, tpath, spath):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found; run 'shine chi2 run' first (SHINE >= 3.6).")
    df = pd.read_csv(summary)
    settings = json.loads(spath.read_text())
    with np.load(tpath) as d:
        chi, beta, has = d["chi2_eff"], d["beta_mol"], d["has_beta"]
    if len(chi) != len(df):
        raise ValueError(f"{tpath} has {len(chi)} tensors but {summary} has {len(df)} rows")
    df["chi2_eff"] = [_maybe_real(c) for c in chi]
    df["beta_mol_sos"] = [(_maybe_real(b) if h else None) for b, h in zip(beta, has)]
    return df, settings


def _maybe_real(a: np.ndarray) -> np.ndarray:
    return np.real(a).copy() if not np.any(np.imag(a)) else a.copy()
