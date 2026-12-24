"""chi2.descriptors
=================
Load and unify descriptors from Gaussian (g16_wfpp) and/or Octopus
(oct_wfpp) post-processing outputs into a single pandas DataFrame.

Each row in the output DataFrame corresponds to one DFT-screened
configuration (molecule × orientation × substrate distance) and carries
the full descriptor set D required by the chi2 model:

    D = { mu0, theta, phi, E_HOMO, E_LUMO, E_gap,
          E_eg_tddft, f_osc, mu_ge, delta_mu_eg,
          N_s, S_overlap, E_CT }

Sources
-------
Ground-state (GS) descriptors  →  oct_wfpp / g16_wfpp CSV output
TDDFT descriptors               →  g16_wfpp CSV (Gaussian excited-state route)
                                   oct_wfpp CSV (Octopus TDDFT, if available)
Orientation                     →  tilt_angle column from pp CSV *or*
                                   derived from dipole-vector metadata

All energies are in eV; dipoles in Debye; angles in degrees.
"""

from __future__ import annotations

import warnings
import math
import fnmatch
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Column-name aliases: maps the internal descriptor name onto the possible
# column names written by g16_wfpp / oct_wfpp.  The first matching name wins.
# ---------------------------------------------------------------------------
_COL_ALIASES: dict[str, list[str]] = {
    # Permanent dipole magnitude (Debye)
    "mu0":          ["mu_total_D", "mu_D", "dipole_D", "mu0_D", "dipole_total",
                     "dipole_tot_D"],
    # Dipole Cartesian components (Debye)
    "mu_x":         ["mu_x_D", "dipole_x_D", "mu_x"],
    "mu_y":         ["mu_y_D", "dipole_y_D", "mu_y"],
    "mu_z":         ["mu_z_D", "dipole_z_D", "mu_z"],
    # Tilt angle θ (deg) — molecule long axis vs. surface normal
    "theta":        ["tilt_deg", "tilt_angle_deg", "theta_deg", "tilt"],
    # Azimuthal angle φ (deg)
    "phi":          ["phi_deg", "azimuth_deg", "phi"],
    # Molecular roll angle ψ (deg)
    "psi":          ["psi_deg", "roll_deg", "psi"],
    # Energy levels (eV) — substrate-renormalised when LayerPCM was used
    # Octopus: homo_eV / lumo_eV  (DFT KS eigenvalues)
    # Gaussian: IP_vert_eV ≈ -E_HOMO, EA_vert_eV ≈ -E_LUMO (Koopmans)
    #   → handled by _apply_g16_energy_conventions() after column mapping
    "E_HOMO":       ["HOMO_eV", "homo_eV", "E_HOMO", "homo", "E_homo_eV"],
    "E_LUMO":       ["LUMO_eV", "lumo_eV", "E_LUMO", "lumo", "E_lumo_eV"],
    "E_gap":        ["gap_eV", "E_gap_eV", "HOMO_LUMO_gap_eV", "gap",
                     "gap_vert_eV"],          # g16_wfpp uses gap_vert_eV
    # TDDFT excitation energy of the dominant transition (eV)
    # — g16_wfpp TD CSV uses "E_eV"; oct_wfpp Casida CSV also uses "E_eV"
    "E_eg":         ["E_eV",           # ← NEW: both g16 and oct TD CSV
                     "E_eg_eV", "excitation_eV", "E_S1_eV", "E_S1", "E_exc_eV"],
    # Oscillator strength (dimensionless)
    # — both TD CSV outputs use "f_osc" already
    "f_osc":        ["f_osc", "oscillator_strength", "f", "fosc"],
    # Transition dipole moment |μ_ge| (Debye)
    # — g16_wfpp TD CSV: "mu_ge_D";  oct_wfpp Casida CSV: "mu_ge_D"
    "mu_ge":        ["mu_ge_D",        # ← used by both TD CSV writers
                     "trans_dip_D", "transition_dipole_D", "mu_ge"],
    # Transition dipole Cartesian components (au from g16; Å from oct)
    # These are stored for reference; chi2 model uses the magnitude only
    "mu_ge_x":      ["mu_ge_x_au", "mu_ge_x_A", "mu_x_au", "mu_x_A"],
    "mu_ge_y":      ["mu_ge_y_au", "mu_ge_y_A", "mu_y_au", "mu_y_A"],
    "mu_ge_z":      ["mu_ge_z_au", "mu_ge_z_A", "mu_z_au", "mu_z_A"],
    # Excited-state – ground-state dipole difference Δμ (Debye)
    # — g16_wfpp TD CSV uses "delta_mu_D"; oct Casida does not provide this
    "delta_mu_eg":  ["delta_mu_D",     # ← g16 TD CSV column name
                     "delta_mu_eg_D", "dmu_D", "Dmu_D"],
    # Dominant MO pair for the transition
    "dominant_occ":   ["dominant_occ",  "occ", "dom_occ"],
    "dominant_virt":  ["dominant_virt", "virt", "dom_virt"],
    "dominant_coeff": ["dominant_coeff", "coeff", "dom_coeff"],
    # Symmetry label (Gaussian only)
    "sym":          ["sym", "symmetry", "etsym"],
    # Surface number density of molecules (molecules / Å²)
    "N_s":          ["N_s", "surface_density", "mol_density"],
    # Molecule–substrate electronic coupling (dimensionless proxy)
    "S_overlap":    ["S_overlap", "overlap", "coupling"],
    # Charge-transfer excitation energy (eV)
    "E_CT":         ["E_CT_eV", "E_CT", "charge_transfer_eV"],
    # Structure identifier
    "mol_id":       ["mol_id", "molecule", "structure", "name", "mol",
                     "system"],             # g16_wfpp uses 'system'
}


def _apply_g16_energy_conventions(df: pd.DataFrame) -> pd.DataFrame:
    """Convert g16_wfpp Koopmans IP/EA columns to E_HOMO / E_LUMO.

    g16_wfpp does not extract DFT frontier orbital eigenvalues; instead it
    computes vertical ionisation potential and electron affinity from the
    neutral/cation/anion single-point energy differences:

        IP_vert_eV  ≈  –E_HOMO   (Koopmans' theorem)
        EA_vert_eV  ≈  –E_LUMO

    This function applies the sign flip only when E_HOMO / E_LUMO are still
    absent after the standard alias mapping.
    """
    df = df.copy()
    if "E_HOMO" not in df.columns or df["E_HOMO"].isna().all():
        if "IP_vert_eV" in df.columns:
            df["E_HOMO"] = -df["IP_vert_eV"]
    if "E_LUMO" not in df.columns or df["E_LUMO"].isna().all():
        if "EA_vert_eV" in df.columns:
            df["E_LUMO"] = -df["EA_vert_eV"]
    # gap_vert_eV is already aliased to E_gap; no sign flip needed
    return df


def _warn_missing_theta(df: pd.DataFrame, source: str) -> None:
    """Warn when theta is absent from a Gaussian-sourced DataFrame.

    The Gaussian workflow does not scan tilt angles; theta must be supplied
    externally (e.g. from a tilt-angle column added manually, or from the
    geometry metadata written by geo_align).  Without theta the chi2 model
    defaults to theta=0 (upright orientation) for all Gaussian molecules.
    """
    if "theta" not in df.columns or df["theta"].isna().all():
        warnings.warn(
            f"[{source}] No tilt-angle column found. "
            "The Gaussian workflow does not scan tilt angles. "
            "All molecules will be treated as theta=0 (upright). "
            "Add a 'tilt_deg' column to the CSV if you have orientation data.",
            UserWarning,
        )


def _pick_col(df: pd.DataFrame, descriptor: str) -> Optional[str]:
    """Return the first column alias that exists in *df*, or None."""
    for cname in _COL_ALIASES.get(descriptor, [descriptor]):
        if cname in df.columns:
            return cname
    return None


def _map_cols(df: pd.DataFrame, extra_aliases: Optional[dict] = None) -> pd.DataFrame:
    """Rename columns to canonical descriptor names.

    Columns that don't map to any canonical name are kept as-is.
    """
    aliases = dict(_COL_ALIASES)
    if extra_aliases:
        aliases.update(extra_aliases)

    rename = {}
    for canon, candidates in aliases.items():
        if canon in df.columns:
            continue  # already canonical
        for c in candidates:
            if c in df.columns:
                rename[c] = canon
                break
    return df.rename(columns=rename)


def _convert_theta_flat_zero_to_vertical_zero(
    df: pd.DataFrame,
    source: str = "unknown",
) -> pd.DataFrame:
    """Convert tilt convention from 0=flat / 90=vertical to internal 0=vertical.

    Internal chi2 model convention is:
      theta_internal = 0° vertical (surface normal), 90° flat (in-plane).
    Some workflow outputs provide:
      theta_input = 0° flat, 90° vertical.
    For those, apply theta_internal = 90° - theta_input.
    """
    if "theta" not in df.columns:
        return df

    out = df.copy()
    th = pd.to_numeric(out["theta"], errors="coerce")
    th_conv = 90.0 - th
    th_conv = np.where(np.isfinite(th_conv), np.clip(th_conv, 0.0, 180.0), np.nan)
    out["theta"] = th_conv
    warnings.warn(
        f"[{source}] Converted tilt convention: input 0°=flat,90°=vertical "
        "-> internal 0°=vertical,90°=flat.",
        UserWarning,
    )
    return out


# ---------------------------------------------------------------------------
# Orientation derivation from dipole vector
# ---------------------------------------------------------------------------

def _derive_orientation(df: pd.DataFrame) -> pd.DataFrame:
    """Compute θ and φ from the dipole vector if not already present.

    For a molecule adsorbed on a surface (z = surface normal):
        θ = polar angle of μ from +z  (0° = upright, 90° = flat)
        φ = azimuthal angle of μ in xy plane

    This is a proxy: the permanent-dipole orientation is often a good
    approximation to the molecular-axis orientation for strongly dipolar
    push-pull molecules, but can be misleading for non-dipolar systems.
    A warning is issued in that case.
    """
    has_theta = "theta" in df.columns and df["theta"].notna().any()
    if has_theta:
        return df

    for xc, yc, zc in [("mu_x", "mu_y", "mu_z"),
                        ("mu_x_D", "mu_y_D", "mu_z_D")]:
        if all(c in df.columns for c in (xc, yc, zc)):
            mx = df[xc].to_numpy(dtype=float)
            my = df[yc].to_numpy(dtype=float)
            mz = df[zc].to_numpy(dtype=float)
            mag = np.sqrt(mx**2 + my**2 + mz**2)
            low_mu = mag < 0.5   # < 0.5 D → dipole direction unreliable
            if low_mu.any():
                warnings.warn(
                    f"{low_mu.sum()} rows have |μ| < 0.5 D; "
                    "dipole-derived θ/φ may be unreliable.", UserWarning)
            with np.errstate(invalid="ignore", divide="ignore"):
                theta = np.where(mag > 1e-6,
                                 np.degrees(np.arccos(np.clip(mz / mag, -1, 1))),
                                 0.0)
                phi   = np.where(mag > 1e-6,
                                 np.degrees(np.arctan2(my, mx)) % 360.0,
                                 0.0)
            df = df.copy()
            df["theta"] = theta
            df["phi"]   = phi
            return df

    return df   # cannot derive — columns will be NaN


# ---------------------------------------------------------------------------
# Derived columns
# ---------------------------------------------------------------------------

def _add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Add E_gap and mu0 if missing but can be derived."""
    df = df.copy()
    if "E_gap" not in df.columns:
        if "E_HOMO" in df.columns and "E_LUMO" in df.columns:
            df["E_gap"] = df["E_LUMO"] - df["E_HOMO"]

    if "mu0" not in df.columns:
        for xc, yc, zc in [("mu_x", "mu_y", "mu_z"),
                            ("mu_x_D", "mu_y_D", "mu_z_D")]:
            if all(c in df.columns for c in (xc, yc, zc)):
                df["mu0"] = np.sqrt(
                    df[xc].to_numpy(dtype=float)**2 +
                    df[yc].to_numpy(dtype=float)**2 +
                    df[zc].to_numpy(dtype=float)**2)
                break

    # v3.6 (C1): N_s is no longer defaulted here; chi2_model resolves it with
    # the precedence YAML chi2.N_s > descriptor column > (legacy default | error).

    # Default S_overlap, E_CT to NaN (user can fill in later)
    if "S_overlap" not in df.columns:
        df["S_overlap"] = float("nan")
    if "E_CT" not in df.columns:
        df["E_CT"] = float("nan")

    return df


# ---------------------------------------------------------------------------
# Public loaders
# ---------------------------------------------------------------------------

def load_gaussian_csv(path: Union[str, Path],
                      extra_aliases: Optional[dict] = None,
                      tilt_zero_is_flat: bool = True) -> pd.DataFrame:
    """Load a ``gaussian_summary.csv`` produced by *g16_wfpp* into a
    descriptor DataFrame.

    Parameters
    ----------
    path:
        Path to the CSV file.
    extra_aliases:
        Optional dict mapping canonical descriptor names to additional
        column-name variants specific to your g16_wfpp version.

    Returns
    -------
    pd.DataFrame with canonical column names; TDDFT columns filled where
    available (E_eg, f_osc, mu_ge, delta_mu_eg).
    """
    df = pd.read_csv(path, comment="#")
    df = _map_cols(df, extra_aliases)
    df = _apply_g16_energy_conventions(df)
    explicit_theta = ("theta" in df.columns and df["theta"].notna().any())
    if explicit_theta and bool(tilt_zero_is_flat):
        df = _convert_theta_flat_zero_to_vertical_zero(df, source="gaussian")
    df = _derive_orientation(df)
    _warn_missing_theta(df, "gaussian")
    df = _add_derived(df)
    df["_source"] = "gaussian"
    return df


def load_octopus_csv(path: Union[str, Path],
                     extra_aliases: Optional[dict] = None,
                     tilt_zero_is_flat: bool = True) -> pd.DataFrame:
    """Load an ``octopus_gs_summary.csv`` produced by *oct_wfpp* into a
    descriptor DataFrame.

    The CSV may contain an embedded comment line::

        # tilt_axis_vec: nx,ny,nz

    which is used when ``theta``/``phi`` columns are absent.

    Parameters
    ----------
    path:
        Path to the CSV file.
    extra_aliases:
        Optional extra column-name mappings.

    Returns
    -------
    pd.DataFrame with canonical column names.
    """
    df = pd.read_csv(path, comment="#")
    df = _map_cols(df, extra_aliases)
    explicit_theta = ("theta" in df.columns and df["theta"].notna().any())
    if explicit_theta and bool(tilt_zero_is_flat):
        df = _convert_theta_flat_zero_to_vertical_zero(df, source="octopus")
    df = _derive_orientation(df)
    df = _add_derived(df)
    df["_source"] = "octopus"
    return df


def load_tddft_csv(path: Union[str, Path],
                   extra_aliases: Optional[dict] = None,
                   keep: str = "dominant",
                   n_states: Optional[int] = None) -> pd.DataFrame:
    """Load a TDDFT excited-state summary CSV.

    Accepts output from both:
      - ``g16_wfpp.py``  →  ``gaussian_summary_td.csv``
        (columns: mol_id, state, E_eV, f_osc, mu_ge_D, delta_mu_D, homo_eV, ...)
      - ``oct_wfpp.py``  →  ``octopus_gs_summary_td.csv``
        (columns: molecule, tilt_deg, state, E_eV, f_osc, mu_ge_D, ...)

    Parameters
    ----------
    path:
        Path to the TD CSV file.
    extra_aliases:
        Optional extra column-name mappings.
    keep:
        How to select states per molecule / tilt angle:
        ``"dominant"``  — keep only the state with highest f_osc (default).
        ``"brightest"`` — synonym for dominant.
        ``"all"``       — keep every state (one row per state).
        ``"n"``         — keep *n_states* lowest-energy states.
    n_states:
        Number of lowest-energy states to keep when ``keep="n"``.

    Returns
    -------
    pd.DataFrame with canonical column names (E_eg, f_osc, mu_ge, ...).
    When ``keep="dominant"`` the result has one row per unique molecule /
    tilt angle combination.
    """
    df = pd.read_csv(path, comment="#")
    df = _map_cols(df, extra_aliases)

    # Detect which column identifies the molecule
    id_col   = _pick_col(df, "mol_id")    # maps from "molecule", "mol_id", etc.
    # After _map_cols: tilt_deg → theta.  Group by (mol_id, theta) for Casida CSV.
    has_tilt = "theta" in df.columns

    group_cols = [id_col] if id_col else []
    if has_tilt:
        group_cols.append("theta")

    keep = keep.lower()

    if keep in ("dominant", "brightest") and group_cols:
        f_col = _pick_col(df, "f_osc") or "f_osc"
        if f_col in df.columns:
            df = (df.sort_values(f_col, ascending=False)
                    .groupby(group_cols, sort=False)
                    .first()
                    .reset_index())
        else:
            # fall back: keep first row per group
            df = df.groupby(group_cols, sort=False).first().reset_index()

    elif keep == "n" and n_states and group_cols:
        E_col = _pick_col(df, "E_eg") or "E_eg"
        if E_col in df.columns:
            df = (df.sort_values(E_col, ascending=True)
                    .groupby(group_cols, sort=False)
                    .head(n_states)
                    .reset_index(drop=True))

    # keep == "all": return as-is

    df["_source"] = "tddft"
    return df


# back-compat alias
load_gaussian_td_csv  = load_tddft_csv
load_octopus_casida_csv = load_tddft_csv



def merge_descriptors(gs_df: pd.DataFrame,
                      tddft_df: Optional[pd.DataFrame] = None,
                      on: str = "mol_id") -> pd.DataFrame:
    """Merge ground-state and TDDFT descriptor DataFrames.

    If *tddft_df* is None the GS DataFrame is returned as-is with TDDFT
    columns set to NaN (they will be treated as absent in the χ² model).

    Parameters
    ----------
    gs_df:
        Ground-state descriptor DataFrame (from :func:`load_gaussian_csv`
        or :func:`load_octopus_csv`).
    tddft_df:
        TDDFT descriptor DataFrame (from :func:`load_tddft_csv`), optional.
    on:
        Column to merge on.

    Returns
    -------
    Merged DataFrame.  TDDFT columns not present in *tddft_df* remain NaN.
    """
    if tddft_df is None:
        for col in ("E_eg", "f_osc", "mu_ge", "delta_mu_eg"):
            if col not in gs_df.columns:
                gs_df = gs_df.copy()
                gs_df[col] = float("nan")
        return gs_df

    tddft_cols = [c for c in tddft_df.columns
                  if c not in ("_source",) and c in (
                      "E_eg", "f_osc", "mu_ge", "delta_mu_eg", on)]
    merged = pd.merge(gs_df, tddft_df[tddft_cols], on=on, how="left",
                      suffixes=("", "_tddft"))

    # Prefer merged TDDFT columns over any pre-existing ones in gs_df
    for col in ("E_eg", "f_osc", "mu_ge", "delta_mu_eg"):
        twin = f"{col}_tddft"
        if twin in merged.columns:
            merged[col] = merged[twin].where(
                merged[twin].notna(), merged.get(col))
            merged.drop(columns=[twin], inplace=True)

    return merged


def from_config(cfg: dict,
                tddft_path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """High-level loader driven by the package YAML config.

    Reads the Gaussian and/or Octopus pp CSV paths from *cfg*, loads and
    merges them, optionally merges TDDFT data.

    Parameters
    ----------
    cfg:
        Parsed YAML config dict (``load_yaml(cfg_path)``).
    tddft_path:
        Optional explicit path to a TDDFT CSV.  If None, the function looks
        for ``chi2.tddft_csv`` in the config.

    Returns
    -------
    Unified descriptor DataFrame.
    """
    from pathlib import Path as _P

    chi2_cfg = cfg.get("chi2", {})

    # Try Octopus first, then Gaussian
    frames = []

    oct_cfg = cfg.get("octopus", {})
    if oct_cfg.get("enabled", False):
        root = _P(oct_cfg.get("workflow_root", "wf_octopus"))
        for candidate in ["octopus_gs_summary.csv", "oct_summary.csv"]:
            csv = root / candidate
            if csv.exists():
                frames.append(load_octopus_csv(
                    csv,
                    tilt_zero_is_flat=bool(oct_cfg.get("tilt_zero_is_flat", True)),
                ))
                break

    g_cfg = cfg.get("gaussian", {})
    if g_cfg.get("enabled", False):
        root = _P(g_cfg.get("workflow_root", "wf_gaussian"))
        for candidate in ["gaussian_summary.csv", "g16_summary.csv"]:
            csv = root / candidate
            if csv.exists():
                frames.append(load_gaussian_csv(
                    csv,
                    tilt_zero_is_flat=bool(g_cfg.get("tilt_zero_is_flat", True)),
                ))
                break

    if not frames:
        raise FileNotFoundError(
            "No pp CSV files found. Run 'python main.py octopus pp cfg.yml' "
            "and/or 'python main.py gaussian pp cfg.yml' first.")

    # Concatenate sources (different engines → different rows)
    df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]

    # Merge TDDFT if available
    td_path = tddft_path or chi2_cfg.get("tddft_csv")
    if td_path and _P(str(td_path)).exists():
        tddft = load_tddft_csv(td_path)
        df = merge_descriptors(df, tddft)
    else:
        df = merge_descriptors(df, None)

    # Optional molecule/system filtering (glob patterns, e.g. perylene_*_F-F*)
    df = _apply_system_filters(df, cfg.get("chi2", {}))

    return df


def _as_patterns(value) -> list[str]:
    """Normalise YAML scalar/list input into a list of non-empty patterns."""
    if value is None:
        return []
    if isinstance(value, str):
        s = value.strip()
        return [s] if s else []
    if isinstance(value, (list, tuple, set)):
        out = []
        for item in value:
            if item is None:
                continue
            s = str(item).strip()
            if s:
                out.append(s)
        return out
    s = str(value).strip()
    return [s] if s else []


def _ensure_mol_id(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure we have a canonical mol_id column for filtering/grouping."""
    if "mol_id" in df.columns:
        return df
    id_col = next((c for c in ("molecule", "system", "name", "mol")
                   if c in df.columns), None)
    if id_col is None:
        out = df.copy()
        out["mol_id"] = [f"row_{i:05d}" for i in range(len(out))]
        return out
    out = df.copy()
    out["mol_id"] = out[id_col].astype(str)
    return out


def _apply_system_filters(df: pd.DataFrame, chi2_cfg: dict) -> pd.DataFrame:
    """Apply optional include/exclude wildcard filters on mol_id."""
    include = _as_patterns(chi2_cfg.get("system_select", chi2_cfg.get("molecule_select")))
    if not include:
        include = _as_patterns(chi2_cfg.get("select_systems", chi2_cfg.get("select_molecules")))
    exclude = _as_patterns(chi2_cfg.get("system_exclude", chi2_cfg.get("molecule_exclude")))
    if not exclude:
        exclude = _as_patterns(chi2_cfg.get("exclude_systems", chi2_cfg.get("exclude_molecules")))

    if not include and not exclude:
        return df

    out = _ensure_mol_id(df)
    ids = out["mol_id"].astype(str).to_numpy()

    if include:
        keep_mask = np.array([any(fnmatch.fnmatchcase(mid, pat) for pat in include)
                              for mid in ids], dtype=bool)
    else:
        keep_mask = np.ones(len(out), dtype=bool)

    if exclude:
        drop_mask = np.array([any(fnmatch.fnmatchcase(mid, pat) for pat in exclude)
                              for mid in ids], dtype=bool)
        keep_mask &= ~drop_mask

    filtered = out.loc[keep_mask].copy()
    if filtered.empty:
        raise ValueError(
            "System filtering removed all rows. "
            f"include={include or '<none>'}, exclude={exclude or '<none>'}"
        )
    return filtered


# ---------------------------------------------------------------------------
# Descriptor validation / summary
# ---------------------------------------------------------------------------

_REQUIRED_GS    = ["mu0", "theta", "E_HOMO", "E_LUMO"]
_REQUIRED_TDDFT = ["E_eg", "f_osc", "mu_ge", "delta_mu_eg"]
_ALL_DESCRIPTORS = _REQUIRED_GS + _REQUIRED_TDDFT + [
    "N_s", "S_overlap", "E_CT", "phi", "psi", "E_gap"]


def describe_descriptors(df: pd.DataFrame, verbose: bool = True) -> dict:
    """Print and return a summary of descriptor coverage.

    Parameters
    ----------
    df:
        Descriptor DataFrame (output of any loader or :func:`from_config`).
    verbose:
        Print to stdout if True.

    Returns
    -------
    dict with keys ``"n_rows"``, ``"present"``, ``"missing"``,
    ``"partial"`` (columns with some NaN), ``"coverage_pct"``.
    """
    n = len(df)
    present, missing, partial = [], [], []
    for col in _ALL_DESCRIPTORS:
        if col not in df.columns:
            missing.append(col)
        elif df[col].isna().all():
            missing.append(col)
        elif df[col].isna().any():
            partial.append(col)
        else:
            present.append(col)

    coverage = 100.0 * len(present) / len(_ALL_DESCRIPTORS)

    if verbose:
        print(f"\n{'='*60}")
        print(f"Descriptor summary  ({n} rows)")
        print(f"{'='*60}")
        print(f"  Present  ({len(present):2d}): {', '.join(present)}")
        if partial:
            print(f"  Partial  ({len(partial):2d}): {', '.join(partial)}")
        if missing:
            print(f"  Missing  ({len(missing):2d}): {', '.join(missing)}")
        print(f"  Coverage: {coverage:.0f}%")
        if missing:
            gs_miss  = [c for c in missing if c in _REQUIRED_GS]
            td_miss  = [c for c in missing if c in _REQUIRED_TDDFT]
            if gs_miss:
                print(f"\n  ⚠ Missing GS descriptors: {gs_miss}")
                print("    → Check that oct_wfpp / g16_wfpp ran successfully.")
            if td_miss:
                print(f"\n  ℹ Missing TDDFT descriptors: {td_miss}")
                print("    → Run TDDFT (Gaussian TD or Octopus TDDFT) and "
                      "supply --tddft-csv.")
        print(f"{'='*60}\n")

    return dict(n_rows=n, present=present, missing=missing,
                partial=partial, coverage_pct=coverage)
