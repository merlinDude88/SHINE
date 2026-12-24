"""chi2.chi2_model
==================
Top-level orchestrator for the DFT → descriptors → χ⁽²⁾ → SHG pipeline.

Called from ``main.py`` via::

    python main.py chi2 run cfg.yml

Workflow
--------
1. Load descriptor CSV(s) from Gaussian/Octopus pp outputs
2. (Optional) Load full Casida data and compute SOS β_mol directly
3. Build the substrate χ⁽²⁾/χ⁽³⁾ tensor model
4. Compute χ⁽²⁾_eff = χ²_ML + χ²_mol + χ²_EFISH + χ²_int for every configuration
5. Generate standard output plots and a summary CSV
6. Store results in the seed database

All parameters are read from the ``chi2:`` section of the integrated YAML config.

SOS β path vs two-level fallback
---------------------------------
- If Casida data is present (``casida/`` dir + ``ks_me_multipoles.{1,2,3}``):
  → Full SOS β via ``beta_sos_casida()`` (exact, all states)
  → Also computes two-level approximation for comparison
- Otherwise:
  → Two-level β from CSV descriptors (E_eg, mu_ge, delta_mu)
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
try:
    from tqdm.auto import tqdm as _tqdm
except Exception:
    _tqdm = None


# ---------------------------------------------------------------------------
# Default parameter values (overridden by YAML chi2: section)
# ---------------------------------------------------------------------------
_DEFAULTS = {
    "outdir":          "chi2_results",
    "omega_eV":        0.0,
    "gamma_eV":        0.05,
    "gamma_CT_eV":     0.10,
    "eps_para":        1.0,
    "eps_perp":        1.0,
    "n_phi":           360,
    "channels":        ["pp", "ps", "sp", "ss", "pz", "sz", "zp", "zs"],
    "twist_channel":   ["pp"],  # set [] to disable twist-scan line plots
    "tddft_csv":       None,
    "normalise_polar": False,   # default: keep polar amplitudes unnormalized
    "log_violin":      False,
    "dpi":             150,
    "use_sos":         True,    # try full SOS if Casida data available
    "include_efish":   None,    # legacy switch; v4.0: use chi2.efish.model (default none)
    "sos_expression":  "full",  # Orr-Ward assembly: "full" (all permutations) | "legacy_single_term"
    "sos_tdm_source":  "amplitudes",  # mu_g->n from Casida amplitudes (sign-consistent) | "printed" (legacy)
    "beta_source":     "auto",  # auto | external | sos | two_level
    "beta_phase":      "complex",  # complex | real_legacy (drop Im beta, SHINE <= 3.5)
    "units":           "auto",  # auto | si_sheet | model_legacy
    "f_thresh":        0.001,   # min oscillator strength for SOS states
    "sos_max_states":  None,    # optional cap on number of SOS states (top by oscillator strength)
    "jobs":            1,       # parallel workers for chi2 tensor assembly
    "progress":        True,    # show progress bar during chi2 tensor assembly
    "verbosity_output": 1,      # 1=compact, 2=normal, 3=detailed
    "system_select":   None,    # optional wildcard include filter on molecule IDs
    "system_exclude":  None,    # optional wildcard exclude filter on molecule IDs
    "orientation_average_plot": False,  # plot orientationally averaged polar response
    "orientation_average_method": "dataset",  # dataset | random_euler
    "orientation_average_samples": 1000,  # Monte Carlo samples for random_euler
    "orientation_average_rng_seed": None,  # RNG seed for reproducibility
    "orientation_average_theta_max_deg": 180.0,  # random-euler theta range [0, theta_max]
    "twist_polar_plot": True,   # per-system polar plots with twist-angle colour map
    "theta_scan_plot":   True,   # enable theta-scan polar outputs
    "plot_scan_per_system": True,  # global per-system switch for scanned plots (theta/twist)
    "theta_scan_phis_deg": [0.0, 45.0, 90.0],  # fixed molecular azimuth values (deg)
    "theta_scan_range_deg": [0.0, 90.0],       # tilt scan range: 0=flat, 90=vertical
    "theta_scan_points": 19,     # number of theta samples for tilt-scan plots
    "synthetic_tilt": False,       # duplicate reference rows and rotate beta/mu for synthetic tilt diagnostics
    "synthetic_tilt_mode": "fill_missing",  # fill_missing | reference | mirror_negative
    "synthetic_tilt_reference_deg": 0.0,  # input convention: 0=flat when tilt_zero_is_flat=true
    "synthetic_tilt_match_tol_deg": 1.0e-6,
    "signed_tilt_fast": False,     # legacy alias for synthetic_tilt
    "signed_tilt_range_deg": [-90.0, 90.0],  # legacy alias for chi2.tilt.angles_deg
    "signed_tilt_points": 19,      # legacy alias for chi2.tilt.angles_deg num
    "signed_tilt_reference_deg": 0.0,  # legacy alias for synthetic_tilt_reference_deg
    "lattice_overlay": True,      # draw faint substrate-lattice guide on polar plots
    "lattice_overlay_kind": "auto",  # auto | hex | square | none
    "lattice_overlay_alpha": 0.10,   # transparency of lattice guide lines
    "lattice_overlay_color": "#6f6f6f",  # lattice guide color (any matplotlib color)
    "show_substrate_reference": True,  # overlay substrate chi2 layer/background references on hybrid polar plots
    "plot_style": "light",        # light | dark | any matplotlib style name
    "colorcode": "viridis",       # main colormap for scan/polar families
    "dipole_colorcode": "plasma", # colormap for dipole/scatter color-coding
    "shared_polar_scale": True,   # enforce a shared radial scale across channel polar plots
    "polar_grid_plot": False,     # group channel polar PNGs into multipanel figure(s)
    "polar_grid_groups": None,    # optional named channel groups for multipanel polar grids
    "polar_grid_shape": None,     # optional grid shape: "2x2", "4x1", "1x4", or [rows, cols]
    "dipole_scan_plot": False,    # cross-system dipole-aligned polar scan
    "dipole_scan_theta_deg": [0.0, 45.0, 90.0],  # target tilt angles for dipole scan
    "dipole_scatter_plot": False, # scatter: tilt vs max SHG and |mu0| vs max SHG
    "violin_mu_group_tol_pct": 1.0,  # dipole grouping tolerance (%) for violin point colors
    "violin_marker_size_dpi": 14.0,  # violin scatter marker size (pt^2-like matplotlib 's')
    "save_database":   True,    # write results to seed database (ndjson)
    "db_path":         "screening.ndjson",
}



# ---------------------------------------------------------------------------
# YAML section template (for --init-config)
# ---------------------------------------------------------------------------
CHI2_YAML_SECTION = """
chi2:
  substrate:
    type: monolayer             # monolayer | bilayer | multilayer | external_data
    material: MoS2              # MoS2 | WSe2 | hBN | weak
    # point_group: C3v          # optional symmetry override (C3v/C6v/D3h/D3d/D6h)
    # point_group2: C3v         # optional for bilayer layer-2 (if omitted, homo-bilayer reuses point_group)
    twist_zero_reference: auto  # auto: homo-stacks use i-symmetric phase at twist=0
    isymmetric_shift_deg: 60.0  # internal shift used when twist_zero_reference applies
    # overlay_translation2_frac: [0.3333, 0.6667]  # optional in-plane layer-2 shift for top-view lattice overlay
    # Optional substrate χ3 overrides (symmetry-allowed families):
    # chi3_xxxx: 1.0
    # chi3_xxyy: 0.3
    # chi3_xxzz: 0.3
    # chi3_zzxx: 0.3
    # chi3_zzzz: 1.0
    # Legacy aliases still accepted: type: preset + name: MoS2
    # For multilayer:
    # layers:
    #   - {material: MoS2, orientation_deg: 0.0, twist_deg: 0.0, overlay_translation_frac: [0.0, 0.0]}
    #   - {material: WSe2, orientation_deg: 0.0, twist_range: [0, 60, 5], overlay_translation_frac: [0.3333, 0.6667]}
    # scan_layer: 2             # optional global scan-layer index (1-based)
    # external_data example:
    # external_path: /path/to/SHG_data_MoS2/Monolayer
    # format: wannier90_shg
    # cell_height_ang: 20.0     # L_z of the postw90 cell -> sheet chi2 in m^2/V (units: si_sheet)
    # allow_fallback: false     # true: use the preset if the external data cannot be read
    # sheet_scale_m2_per_V: 1.0e-19  # presets: chi_yyy = 1 -> absolute sheet value (units: si_sheet)
  dielectric:
    eps_para: 16.52             # in-plane dielectric constant (MoS2 LayerPCM)
    eps_perp: 10.08             # out-of-plane dielectric constant
    # Optional multilayer dielectric form:
    # layers:
    #   - {eps_para: 16.52, eps_perp: 10.08}
    #   - {eps_para: 13.50, eps_perp:  8.20}
  units: auto                  # auto | si_sheet (absolute, m^2/V) | model_legacy (relative, SHINE <= 3.5)
  N_s: 0.01                    # molecular surface density (Ang^-2); or coverage: {value: 1.0, unit: nm^-2}
  beta_source: auto            # auto | external | sos | two_level
  # beta_external:             # direct beta from Gaussian CPKS / Octopus Sternheimer / finite field
  #   format: gaussian         # gaussian | octopus_sternheimer | finite_field_npz | npz
  #   frequency: static        # static | N (N-th dynamic block / em_resp freq)
  #   sign: auto               # auto applies the source convention (Gaussian x -1)
  #   pattern: g16/{mol_id}__CAMB3LYP__augccpVDZ.log
  beta_phase: complex          # complex | real_legacy
  sos_tdm_source: amplitudes   # amplitudes (sign-consistent) | printed (legacy, arbitrary signs)
  omega_eV: 0.0                # probe photon energy (0 = static limit)
  gamma_eV: 0.05               # molecular linewidth (eV)
  gamma_CT_eV: 0.10            # CT state linewidth (eV)
  use_sos: true                # use full SOS beta if Casida data available
  efish:                       # v4.0; legacy include_efish: true = model legacy_dipole
    model: none                # none | charge_transfer | legacy_dipole (model units only)
    # delta_q: 0.05            # e per molecule (scalar or {mol_id: value}); molecule positive
    # countercharge: uniform   # uniform | bottom | top
    # degeneracy: 3            # K in chi2 = K chi3 . E (Boyd convention)
  # ensemble:                  # v4.0: domain / azimuth / tilt-roll averages -> chi2_ensemble_summary.csv
  #   - {mode: domains, coherent: true}
  #   - {mode: random_azimuth, coherent: true, tilt_sigma_deg: 10}
  sos_expression: full         # Orr-Ward SOS: full (all permutations, Taylor convention) | legacy_single_term (pre-v3.6, published paper)
  f_thresh: 0.001              # min oscillator strength for SOS states
  sos_max_states: null         # optional cap on SOS states (top by oscillator strength)
  jobs: 1                      # parallel workers for chi2 tensor assembly
  progress: true               # show progress bar during chi2 tensor assembly
  verbosity_output: 1          # output verbosity: 1=compact, 2=normal, 3=detailed
  system_select: null          # optional include filter (glob), e.g. perylene_*_F-F*
  system_exclude: null         # optional exclude filter (glob), scalar or list
  orientation_average_plot: false  # also plot orientationally averaged SHG polar
  orientation_average_method: dataset    # dataset | random_euler
  orientation_average_samples: 1000      # random_euler MC samples
  orientation_average_rng_seed: null     # optional RNG seed
  orientation_average_theta_max_deg: 180.0  # random theta range [0, theta_max]
  twist_polar_plot: true       # if twist scan exists: save polar plots coloured by twist
  theta_scan_plot: true        # enable theta-scan polar outputs
  plot_scan_per_system: true   # true: per-system scan plots (theta/twist); false: aggregated scans only in outdir
  theta_scan_phis_deg: [0,45,90]  # fixed molecular azimuth values (deg)
  theta_scan_range_deg: [0,90]    # tilt scan interval (deg): 0=flat, 90=vertical
  theta_scan_points: 19        # number of sampled theta values for the scan
  synthetic_tilt: false        # fast PP diagnostic: reuse reference row and rotate beta/mu over tilt.angles_deg
  synthetic_tilt_mode: fill_missing  # fill_missing | reference | mirror_negative
  synthetic_tilt_reference_deg: 0 # descriptor row used as reference, in input convention (0=flat)
  synthetic_tilt_match_tol_deg: 1.0e-6
  tilt:
    angles_deg: {start: -90, stop: 90, step: 10}  # synthetic tilt scan, same shape as Octopus workflow tilt
  lattice_overlay: true        # draw faint substrate lattice guide on polar plots
  lattice_overlay_kind: auto   # auto | hex | square | none
  lattice_overlay_alpha: 0.10  # transparency for lattice guide lines
  lattice_overlay_color: "#6f6f6f"  # lattice guide color (hex/name)
  show_substrate_reference: true  # overlay substrate chi2 (per-layer + total) as faint background on hybrid polars
  plot_style: light            # light | dark | matplotlib style (e.g. ggplot, seaborn-v0_8-darkgrid)
  colorcode: viridis           # main colormap (e.g. viridis, inferno, magma, cividis)
  dipole_colorcode: plasma     # colormap for dipole/scatter |mu|-coded overlays
  shared_polar_scale: true     # use the same radial max across channel polar plots
  polar_grid_plot: false       # also write grouped multipanel polar PNGs
  # Optional custom grouped polar grids. If provided, grouped grids are written
  # even when polar_grid_plot is false. Shapes can be "2x2", "4x1", "1x4", or [rows, cols].
  polar_grid_shape: 2x2
  polar_grid_groups:
    inplane: [pp, ps, sp, ss]
    mixed_z: [pz, sz, zp, zs]
  dipole_scan_plot: false      # cross-system dipole-aligned polar scans
  dipole_scan_theta_deg: [0,45,90]  # tilt values (deg) for dipole scan
  dipole_scatter_plot: false   # scatter diagnostics: tilt/max-SHG and |mu0|/max-SHG
  violin_mu_group_tol_pct: 1.0 # group points by |mu| if relative difference <= this percentage
  violin_marker_size_dpi: 14.0 # scatter marker size for violin points
  chi2_int:
    enabled: false             # CT interface term (off by default)
    source: anderson_model     # 'anderson_model' or 'manual'
    E_CT_eV: null              # supply if source=manual
    S_overlap: null
  tilt_scan:
    angles_deg: [0,10,20,30,40,50,60,70,80,90]
    phi_deg: 0.0
  save_database: true
  db_path: screening.ndjson
"""

# ---------------------------------------------------------------------------
# Public runner
# ---------------------------------------------------------------------------

def run(cfg: dict, verbose: Optional[object] = None) -> dict:
    """Run the full chi2 pipeline from a loaded YAML config dict.

    Parameters
    ----------
    cfg     : parsed YAML config (from ``core.config_io.load_yaml``)
    verbose : optional verbosity override (int 1..3 or bool)

    Returns
    -------
    dict with keys:
        ``descriptors``   – pd.DataFrame of merged descriptors
        ``df_eff``        – pd.DataFrame with chi2_eff column
        ``beta_sos``      – (3,3,3) ndarray if SOS path used, else None
        ``sos_vs_tl``     – comparison dict from compare_sos_vs_twolevel, or None
        ``saved_plots``   – dict mapping plot name → Path
        ``summary_csv``   – Path to the written summary CSV
        ``database_path`` – Path to ndjson database, or None
    """
    from .descriptors import from_config as desc_from_cfg, describe_descriptors
    from .substrate   import from_config as sub_from_cfg, BilayerChi2, MultilayerChi2
    from .            import run_support as RS
    from .tensor      import (compute_all, compute_channels,
                               beta_sos_casida, compare_sos_vs_twolevel,
                               rotate_chi2, _euler_rotation)
    from .shg_pattern import plot_all

    chi2_cfg = cfg.get("chi2", {})
    p = {k: chi2_cfg.get(k, v) for k, v in _DEFAULTS.items()}
    normalise_polar = _coerce_bool(p.get("normalise_polar"), default=False)

    # Resolve verbosity level: CLI override > YAML > default(1).
    verbosity = _coerce_verbosity(p.get("verbosity_output", 1), default=1)
    if verbose is not None:
        if isinstance(verbose, bool):
            verbosity = 2 if verbose else 1
        else:
            verbosity = _coerce_verbosity(verbose, default=verbosity)

    # Keep one compact global bar by default; inner bars only at verbosity >=2.
    inner_progress = bool(p["progress"]) and (verbosity >= 2)
    gp_total = 6 + (1 if bool(p["save_database"]) else 0)
    gp = None
    if bool(p["progress"]) and (_tqdm is not None):
        gp = _tqdm(total=gp_total, desc="chi2 pipeline", unit="step")

    def _step(stage: str) -> None:
        if gp is not None:
            try:
                gp.set_postfix_str(stage, refresh=False)
                gp.update(1)
            except Exception:
                pass
    outdir = Path(p["outdir"])
    outdir.mkdir(parents=True, exist_ok=True)

    eps_para, eps_perp = _eps_from_layerpcm(cfg)
    eps_para = float(chi2_cfg.get("eps_para", eps_para))
    eps_perp = float(chi2_cfg.get("eps_perp", eps_perp))
    _log(verbosity, f"  EFISH dielectric: eps_para={eps_para:.2f}  eps_perp={eps_perp:.2f}", level=1)
    _log(verbosity, f"  Polar normalization: {'ON' if normalise_polar else 'OFF'}", level=2)

    # ── 1. Descriptors ──────────────────────────────────────────────────
    _log(verbosity, "Loading descriptors ...", level=1)
    df = desc_from_cfg(cfg, tddft_path=p["tddft_csv"])
    df = RS.ensure_mol_id(df)
    info = describe_descriptors(df, verbose=(verbosity >= 2))
    n_sys = int(df["mol_id"].nunique()) if "mol_id" in df.columns else len(df)
    if verbosity < 2:
        _log(verbosity,
             f"  {len(df)} configurations loaded ({n_sys} systems), descriptor coverage={info.get('coverage_pct', float('nan')):.0f}%",
             level=1)
    else:
        _log(verbosity, f"  {len(df)} configurations loaded ({n_sys} systems)")
    if p["system_select"] or p["system_exclude"]:
        _log(verbosity, f"  System filters: include={p['system_select']} exclude={p['system_exclude']}")
    synthetic_cfg_for_plots = _synthetic_tilt_cfg(chi2_cfg, p)
    df = _expand_synthetic_tilt(df, chi2_cfg, p, verbosity)
    if synthetic_cfg_for_plots["enabled"] and "theta_scan_range_deg" not in chi2_cfg:
        p["theta_scan_range_deg"] = [
            min(synthetic_cfg_for_plots["angles_deg"]),
            max(synthetic_cfg_for_plots["angles_deg"]),
        ]
    _step("descriptors")

    # ── 1b. Optional CT/interface term policy ───────────────────────────
    int_cfg = chi2_cfg.get("chi2_int", {}) or {}
    ct_enabled = bool(int_cfg.get("enabled", False))
    ct_source = str(int_cfg.get("source", "manual")).strip().lower()

    if not ct_enabled:
        # Hard-disable CT term by forcing missing descriptor values.
        df["E_CT"] = float("nan")
        df["S_overlap"] = float("nan")
        _log(verbosity, "  chi2_int: disabled (CT contribution set to zero)")
    else:
        if ct_source == "manual":
            ect = int_cfg.get("E_CT_eV", None)
            sov = int_cfg.get("S_overlap", None)

            ect_set = False
            sov_set = False
            if ect is not None:
                try:
                    ect_v = float(ect)
                    if math.isfinite(ect_v):
                        df["E_CT"] = ect_v
                        ect_set = True
                except (TypeError, ValueError):
                    pass
            if sov is not None:
                try:
                    sov_v = float(sov)
                    if math.isfinite(sov_v):
                        df["S_overlap"] = sov_v
                        sov_set = True
                except (TypeError, ValueError):
                    pass

            if ect_set or sov_set:
                _log(verbosity, "  chi2_int(manual): broadcasting YAML E_CT/S_overlap to all rows")
            else:
                _log(verbosity, "  chi2_int(manual): using E_CT/S_overlap columns from descriptors")
        else:
            _log(verbosity, f"  chi2_int({ct_source}): using E_CT/S_overlap columns from descriptors")

    # ── 2. Substrate and unit mode ──────────────────────────────────────
    _log(verbosity, "Building substrate tensor ...", level=1)
    substrate = sub_from_cfg(cfg)
    sub_type = type(substrate).__name__
    if isinstance(substrate, (BilayerChi2, MultilayerChi2)):
        _log(verbosity, f"  {sub_type}  twist_angles={substrate.twist_angles[0]:.0f}"
             f"..{substrate.twist_angles[-1]:.0f} deg")
    else:
        _log(verbosity, f"  {sub_type}  point_group={substrate.point_group}")
    sub_units = str(getattr(substrate, "chi2_units", "normalised"))
    efish_model = RS.resolve_efish_model(chi2_cfg)
    units_mode = RS.resolve_units_mode(
        p["units"], sub_units, efish_model, ct_enabled,
        log=lambda m: _log(verbosity, m, level=1),
        substrate_chi3_units=str(getattr(substrate, "chi3_units", "normalised")))
    df, cov_info = RS.resolve_coverage(df, chi2_cfg, units_mode,
                                       log=lambda m: _log(verbosity, m, level=1))
    df["mol_scale"] = RS.mol_scale_for(units_mode)
    beta_phase = str(p.get("beta_phase", "complex")).strip().lower()
    if beta_phase not in {"complex", "real_legacy"}:
        raise ValueError(f"chi2.beta_phase must be complex or real_legacy; got {beta_phase!r}")
    df["beta_real_only"] = (beta_phase == "real_legacy")
    # EFISH model per row (v4.0)
    efish_cfg = chi2_cfg.get("efish") if isinstance(chi2_cfg.get("efish"), dict) else {}
    df["efish_model"] = efish_model
    if efish_model == "charge_transfer":
        from .efish import charge_transfer_field_z, resolve_delta_q, field_magnitude_note
        dq = resolve_delta_q(efish_cfg, df)
        cc = str(efish_cfg.get("countercharge", "uniform"))
        df["delta_q"] = dq
        df["efish_E_z"] = [charge_transfer_field_z(ns, q, eps_perp, cc)
                           for ns, q in zip(df["N_s"].to_numpy(float), dq)]
        df["chi3_degeneracy"] = float(efish_cfg.get("degeneracy", 3.0))
        _log(verbosity, "  EFISH: charge-transfer field " + ", ".join(
            f"{m}: {field_magnitude_note(e)}" for m, e in
            df.groupby("mol_id")["efish_E_z"].first().items()), level=1)
    else:
        _log(verbosity, f"  EFISH: {efish_model}", level=1)
    # Substrate dressing of the molecular transition (v4.0, levels 0-3)
    dress_cfg = dict(chi2_cfg.get("dressing") or {})
    dress_cfg["_omega_eV"], dress_cfg["_gamma_eV"] = float(p["omega_eV"]), float(p["gamma_eV"])
    from .dressing import build_columns as _dress_cols
    df, dress_info = _dress_cols(df, dress_cfg, eps_para, eps_perp,
                                 log=lambda m: _log(verbosity, m, level=1))
    _step("substrate")

    # ── 3. Molecular beta: external | SOS | two-level ──────────────────
    beta_sos_result = None
    sos_vs_tl_result = None
    beta_metas: dict = {}
    mol_ids = sorted(df["mol_id"].astype(str).unique().tolist())
    beta_source = str(p["beta_source"]).strip().lower()
    if beta_source == "auto":
        if chi2_cfg.get("beta_external"):
            beta_source = "external"
        elif p["use_sos"]:
            beta_source = "sos_if_available"
        else:
            beta_source = "two_level"
    df["beta_source"] = "two_level"

    if beta_source == "external":
        from .beta_import import load_external_betas
        base_dir = chi2_cfg.get("beta_external", {}).get("base_dir") or cfg.get("_config_dir")
        betas, beta_metas = load_external_betas(chi2_cfg.get("beta_external", {}), mol_ids, base_dir)
        df = RS.inject_betas(df, betas, "external")
        for mid, b in betas.items():
            _log(verbosity, f"  beta[{mid}] external ({beta_metas[mid]['source']}): "
                 f"|beta|_F = {np.linalg.norm(b):.4f} (e*Ang)^3/eV^2", level=2)
        _log(verbosity, f"  External beta loaded for {len(betas)}/{len(mol_ids)} molecules", level=1)
    elif beta_source in {"sos", "sos_if_available"}:
        targets = RS.sos_targets(cfg, mol_ids)
        betas = {}
        for mid, (cdir, sdir) in targets.items():
            b, cmp_ = _try_load_sos_beta(
                cfg, verbosity, float(p["omega_eV"]), float(p["gamma_eV"]),
                float(p["f_thresh"]), inner_progress,
                None if p["sos_max_states"] is None else int(p["sos_max_states"]),
                sos_expression=str(p.get("sos_expression", "full")),
                casida_dir=cdir, static_dir=sdir,
                tdm_source=str(p.get("sos_tdm_source", "amplitudes")),
            )
            if b is None:
                continue
            betas[mid] = b
            beta_metas[mid] = {"source": "sos", "casida_dir": str(cdir),
                               "sos_expression": str(p.get("sos_expression", "full")),
                               "tdm_source": str(p.get("sos_tdm_source", "amplitudes"))}
            if beta_sos_result is None:
                beta_sos_result, sos_vs_tl_result = b, cmp_
            _log(verbosity, f"  Full SOS beta[{mid}]: |beta|_F = {np.linalg.norm(b):.4f} (e*Ang)^3/eV^2")
        if beta_source == "sos" and set(betas) != set(mol_ids):
            raise ValueError(f"beta_source=sos but SOS beta missing for "
                             f"{sorted(set(mol_ids) - set(betas))}")
        if betas:
            df = RS.inject_betas(df, betas, "sos")
        else:
            _log(verbosity, "  No SOS beta available - two-level model from descriptors", level=1)
    elif beta_source != "two_level":
        raise ValueError(f"chi2.beta_source must be auto|external|sos|two_level; got {p['beta_source']!r}")
    _step("sos")

    # ── 4. Compute χ²_eff ───────────────────────────────────────────────
    _log(verbosity, "Computing chi2_eff tensors ...", level=1)

    df_eff = compute_all(
        df, substrate,
        omega_eV    = float(p["omega_eV"]),
        gamma_eV    = float(p["gamma_eV"]),
        gamma_CT_eV = float(p["gamma_CT_eV"]),
        eps_para    = eps_para,
        eps_perp    = eps_perp,
        include_efish = (efish_model == "legacy_dipole"),
        n_jobs      = int(p["jobs"]),
        progress    = inner_progress,
        progress_desc = "chi2 tensors",
    )

    # Add per-channel SHG columns for all requested channels (including z channels)
    channels_req = [str(ch).strip().lower() for ch in p["channels"] if str(ch).strip()]
    twist_cfg = p.get("twist_channel")
    if isinstance(twist_cfg, (list, tuple)):
        twist_channels = [str(ch).strip().lower() for ch in twist_cfg if str(ch).strip()]
    else:
        twist_channels = [str(twist_cfg).strip().lower()] if str(twist_cfg).strip() else []
    channels_req.extend(twist_channels)
    channels_req = list(dict.fromkeys(channels_req))
    for ch in channels_req:
        col = f"I_{ch}"
        df_eff[col] = df_eff["chi2_eff"].apply(
            lambda c: compute_channels(c, channels=(ch,)).get(ch, 0.0)
            if isinstance(c, np.ndarray) else float("nan")
        )

    _log(verbosity, f"  {len(df_eff)} (molecule x orientation) combinations computed", level=1)
    _step("tensors")

    # ── 5. Summary CSV, tensors and effective settings ─────────────────
    settings = {
        "shine_version": _shine_version(),
        "chi2_params": {k: p[k] for k in sorted(p)},
        "units_mode": units_mode,
        "substrate": {"type": sub_type, "point_group": str(getattr(substrate, "point_group", "")),
                      "chi2_units": sub_units,
                      "config": chi2_cfg.get("substrate", {})},
        "coverage": cov_info,
        "mol_scale": RS.mol_scale_for(units_mode),
        "eps_para": eps_para, "eps_perp": eps_perp,
        "normalise_polar": normalise_polar,
        "beta_source": beta_source,
        "beta_meta": beta_metas,
        "efish": {"model": efish_model, **(efish_cfg or {})},
        "dressing": {"config": chi2_cfg.get("dressing"), "info": dress_info},
        "ensemble": chi2_cfg.get("ensemble"),
        "chi2_int": int_cfg,
        "synthetic_tilt": synthetic_cfg_for_plots,
    }
    betas_for_id = {}
    for mid, b in zip(df_eff["mol_id"].astype(str), df_eff.get("beta_mol_sos", [None] * len(df_eff))):
        if b is not None and not (isinstance(b, float) and math.isnan(b)) and mid not in betas_for_id:
            betas_for_id[mid] = np.asarray(b)
    run_id = RS.make_run_id({k: v for k, v in settings.items() if k != "shine_version"}, betas_for_id)
    settings["run_id"] = run_id
    df_eff["run_id"] = run_id
    df_eff["units_mode"] = units_mode
    df_eff["chi2_units"] = "m2/V" if units_mode == "si_sheet" else "model"

    summary_path = outdir / "chi2_summary.csv"
    _skip = {"chi2_eff", "beta_mol_sos", "dress_mu_ge", "dress_dmu", "dress_mu_g",
             "dress_g_stat", "dress_g_dyn", "dress_hyb"}
    cols_to_save = [c for c in df_eff.columns if c not in _skip]
    df_eff[cols_to_save].to_csv(summary_path, index=False)
    tpath, spath = RS.save_run(outdir, df_eff, settings)
    _log(verbosity, f"  Summary CSV -> {summary_path}  (run_id {run_id})", level=1)
    _log(verbosity, f"  Tensors -> {tpath}; settings -> {spath}", level=2)
    ens_path = None
    if chi2_cfg.get("ensemble"):
        ens_path = _write_ensemble(df_eff, substrate, chi2_cfg["ensemble"], p,
                                   eps_para, eps_perp, efish_model, outdir)
        _log(verbosity, f"  Ensemble summary -> {ens_path}", level=1)
    _step("summary")

    # ── 6. Plots ────────────────────────────────────────────────────────
    _log(verbosity, "Generating SHG plots ...", level=1)
    saved = plot_all(df_eff, substrate, **_plot_kwargs(p, eps_para, eps_perp, normalise_polar, outdir))
    # Detailed list of every saved artifact only at highest verbosity.
    if verbosity >= 3:
        for name, path in saved.items():
            _log(verbosity, f"    {name} -> {path}", level=3)
    else:
        _log(verbosity, f"  Plots saved: {len(saved)} files", level=1)
    _step("plots")

    # ── 7. Seed database ────────────────────────────────────────────────
    db_path = None
    if p["save_database"]:
        db_path = _write_database(
            df_eff, beta_sos_result, sos_vs_tl_result,
            substrate, float(p["omega_eV"]),
            Path(p["db_path"]), run_id=run_id, units_mode=units_mode,
        )
        _log(verbosity, f"  Database -> {db_path}  ({len(df_eff)} records)", level=1)
        _step("database")

    if gp is not None:
        try:
            gp.close()
        except Exception:
            pass

    return dict(
        descriptors   = df,
        df_eff        = df_eff,
        beta_sos      = beta_sos_result,
        sos_vs_tl     = sos_vs_tl_result,
        saved_plots   = saved,
        summary_csv   = summary_path,
        database_path = db_path,
        run_id        = run_id,
        settings      = settings,
        ensemble_csv  = ens_path,
    )


def _write_ensemble(df_eff, substrate, ens_cfg, p, eps_para, eps_perp, efish_model, outdir) -> Path:
    """Ensemble-averaged sample-rotation patterns per row (v4.0).

    ``chi2.ensemble`` is one spec or a list of specs with keys mode
    (single|domains|random_azimuth), coherent, tilt_sigma_deg, roll_sigma_deg,
    n_quad, n_azimuth, mirror_normal_deg, channels, n_phi.  Writes
    chi2_ensemble_summary.csv (max/min/mean and contrast per channel) and
    chi2_ensemble_patterns.npz.  Bilayer/multilayer substrates use their
    default twist.
    """
    from .ensemble import ensemble_members, azimuthal_patterns
    specs = ens_cfg if isinstance(ens_cfg, list) else [ens_cfg]
    kw = dict(omega_eV=float(p["omega_eV"]), gamma_eV=float(p["gamma_eV"]),
              gamma_CT_eV=float(p["gamma_CT_eV"]), eps_para=eps_para, eps_perp=eps_perp,
              include_efish=(efish_model == "legacy_dipole"))
    rows, patterns = [], {}
    for si, spec in enumerate(specs):
        spec = dict(spec or {})
        mode = str(spec.get("mode", "domains"))
        coherent = _coerce_bool(spec.get("coherent", True), True)
        chans = [str(c).lower() for c in spec.get("channels", ["pp", "ss"])]
        n_phi = int(spec.get("n_phi", 360))
        label = str(spec.get("label", f"{mode}_{'coh' if coherent else 'incoh'}_{si}"))
        seen = set()
        for i, row in df_eff.iterrows():
            key = (row.get("mol_id"), row.get("theta"), row.get("phi"), row.get("psi"))
            if key in seen:            # twist copies of the same configuration
                continue
            seen.add(key)
            rd = {k: v for k, v in row.items() if k not in {"chi2_eff"}}
            members = ensemble_members(
                rd, substrate, kw, mode=mode, coherent=coherent,
                tilt_sigma_deg=float(spec.get("tilt_sigma_deg", 0.0)),
                roll_sigma_deg=float(spec.get("roll_sigma_deg", 0.0)),
                n_quad=int(spec.get("n_quad", 7)), n_azimuth=int(spec.get("n_azimuth", 72)),
                mirror_normal_deg=spec.get("mirror_normal_deg"))
            phis, pats = azimuthal_patterns(members, chans, n_phi)
            for ch, I in pats.items():
                patterns[f"{label}|{row.get('mol_id')}|{float(row.get('theta', 0.0)):g}|{ch}"] = I
                imax, imin = float(I.max()), float(I.min())
                rows.append(dict(label=label, mode=mode, coherent=coherent,
                                 tilt_sigma_deg=float(spec.get("tilt_sigma_deg", 0.0)),
                                 roll_sigma_deg=float(spec.get("roll_sigma_deg", 0.0)),
                                 mol_id=row.get("mol_id"), theta=row.get("theta"),
                                 phi=row.get("phi"), channel=ch, I_max=imax, I_min=imin,
                                 I_mean=float(I.mean()), phi_at_max=float(phis[int(I.argmax())]),
                                 contrast=(imax - imin) / (imax + imin) if imax + imin > 0 else 0.0,
                                 run_id=row.get("run_id")))
    out = Path(outdir) / "chi2_ensemble_summary.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    np.savez_compressed(Path(outdir) / "chi2_ensemble_patterns.npz",
                        phi_deg=np.linspace(0.0, 360.0, 360, endpoint=False),
                        **{k.replace("/", "_"): v for k, v in patterns.items()})
    return out


def _shine_version() -> str:
    try:
        from .. import __version__
        return str(__version__)
    except Exception:
        return "unknown"


def _plot_kwargs(p: dict, eps_para: float, eps_perp: float, normalise_polar: bool, outdir) -> dict:
    """Keyword arguments for plot_all(); shared by run() and replot() (C6)."""
    try:
        theta_scan_phis = tuple(float(x) for x in (p.get("theta_scan_phis_deg") or [0.0, 45.0, 90.0]))
    except Exception:
        theta_scan_phis = (0.0, 45.0, 90.0)
    try:
        theta_scan_range = tuple(float(x) for x in (p.get("theta_scan_range_deg") or [0.0, 90.0]))
        if len(theta_scan_range) != 2:
            theta_scan_range = (0.0, 90.0)
    except Exception:
        theta_scan_range = (0.0, 90.0)
    return dict(
        outdir    = Path(outdir),
        channels  = p["channels"],
        twist_channel = p["twist_channel"],
        n_phi     = int(p["n_phi"]),
        normalise_polar = bool(normalise_polar),
        log_violin      = bool(p["log_violin"]),
        orientation_average_plot = bool(p["orientation_average_plot"]),
        orientation_average_method = str(p["orientation_average_method"]),
        orientation_average_samples = int(p["orientation_average_samples"]),
        orientation_average_rng_seed = (
            None if p["orientation_average_rng_seed"] is None
            else int(p["orientation_average_rng_seed"])
        ),
        orientation_average_theta_max_deg = float(p["orientation_average_theta_max_deg"]),
        omega_eV    = float(p["omega_eV"]),
        gamma_eV    = float(p["gamma_eV"]),
        gamma_CT_eV = float(p["gamma_CT_eV"]),
        eps_para    = float(eps_para),
        eps_perp    = float(eps_perp),
        twist_polar_plot = bool(p["twist_polar_plot"]),
        theta_scan_plot = bool(p["theta_scan_plot"]),
        plot_scan_per_system = bool(p.get("plot_scan_per_system", p.get("theta_scan_per_system", True))),
        theta_scan_phis_deg = theta_scan_phis,
        theta_scan_range_deg = theta_scan_range,
        theta_scan_points = int(p["theta_scan_points"]),
        lattice_overlay = bool(p["lattice_overlay"]),
        lattice_overlay_kind = str(p["lattice_overlay_kind"]),
        lattice_overlay_alpha = float(p["lattice_overlay_alpha"]),
        lattice_overlay_color = str(p["lattice_overlay_color"]),
        show_substrate_reference = bool(p["show_substrate_reference"]),
        plot_style = str(p["plot_style"]),
        colorcode = str(p["colorcode"]),
        dipole_colorcode = str(p["dipole_colorcode"]),
        shared_polar_scale = bool(p["shared_polar_scale"]),
        polar_grid_plot = bool(p["polar_grid_plot"]),
        polar_grid_groups = p.get("polar_grid_groups"),
        polar_grid_shape = p.get("polar_grid_shape"),
        dipole_scan_plot = bool(p["dipole_scan_plot"]),
        dipole_scan_theta_deg = tuple(float(x) for x in (p.get("dipole_scan_theta_deg") or [0.0, 45.0, 90.0])),
        dipole_scatter_plot = bool(p["dipole_scatter_plot"]),
        violin_mu_group_tol_pct = float(p.get("violin_mu_group_tol_pct", 1.0)),
        violin_marker_size_dpi = float(p.get("violin_marker_size_dpi", 14.0)),
        plot_progress = bool(p["progress"]),
        dpi       = int(p["dpi"]),
    )


def replot(cfg: dict, verbose: Optional[object] = None, plot_fn=None) -> dict:
    """Re-plot from the tensors and effective settings saved by :func:`run` (C6).

    Nothing is recomputed from the CSV: chi2_eff and the per-row molecular beta
    come from ``chi2_tensors.npz`` and every plot option from
    ``chi2_run_settings.json``, so the figures equal those of the run.
    Plot-only options in the current YAML (style, dpi, channels, ...) may
    override the saved ones; physics options may not.
    """
    from .substrate import from_config as sub_from_cfg
    from . import run_support as RS
    if plot_fn is None:
        from .shg_pattern import plot_all as plot_fn
    chi2_cfg = cfg.get("chi2", {})
    outdir = Path(chi2_cfg.get("outdir", _DEFAULTS["outdir"]))
    df_eff, settings = RS.load_run(outdir)
    p = dict(_DEFAULTS)
    p.update(settings.get("chi2_params", {}))
    physics = {"omega_eV", "gamma_eV", "gamma_CT_eV", "include_efish", "units", "beta_source", "dressing",
               "beta_phase", "sos_expression", "sos_tdm_source", "f_thresh", "sos_max_states",
               "use_sos", "eps_para", "eps_perp"}
    for k, v in chi2_cfg.items():
        if k in _DEFAULTS and k not in physics:
            p[k] = v
        elif k in physics and k in settings.get("chi2_params", {}) and v != settings["chi2_params"][k]:
            raise ValueError(f"chi2.{k} differs from the saved run ({v!r} vs "
                             f"{settings['chi2_params'][k]!r}); rerun 'shine chi2 run'.")
    dsave = (settings.get("dressing") or {}).get("config")
    if dsave:
        from .dressing import build_columns as _dress_cols
        dc = dict(dsave)
        dc["_omega_eV"], dc["_gamma_eV"] = float(p["omega_eV"]), float(p["gamma_eV"])
        df_eff, _ = _dress_cols(df_eff, dc, settings["eps_para"], settings["eps_perp"], log=lambda m: None)
    substrate = sub_from_cfg(cfg)
    if str(getattr(substrate, "chi2_units", "")) != settings["substrate"]["chi2_units"]:
        raise ValueError("Substrate units differ from the saved run; rerun 'shine chi2 run'.")
    saved = plot_fn(df_eff, substrate, **_plot_kwargs(
        p, settings["eps_para"], settings["eps_perp"], settings["normalise_polar"], outdir))
    _log(_coerce_verbosity(verbose if verbose is not None else p.get("verbosity_output", 1)),
         f"  Plots saved: {len(saved)} files (run_id {settings.get('run_id')})", level=1)
    return dict(df_eff=df_eff, settings=settings, saved_plots=saved)


def _parse_tilt_angles_deg(spec, default_points: int = 19) -> list[float]:
    """Resolve tilt.angles_deg using the same shapes as the workflow YAML."""
    if isinstance(spec, (list, tuple)):
        return [float(x) for x in spec]
    if isinstance(spec, dict):
        start = float(spec.get("start", 0.0))
        stop = float(spec.get("stop", 0.0))
        if "num" in spec:
            num = max(2, int(spec["num"]))
            return [
                round(start * (1.0 - k / (num - 1)) + stop * (k / (num - 1)), 12)
                for k in range(num)
            ]
        step = float(spec.get("step", 10.0))
        if step == 0.0:
            raise ValueError("chi2.tilt.angles_deg.step must be non-zero")
        if (stop - start) * step < 0:
            step = -step
        out = []
        x = start
        if step > 0:
            while x <= stop + 1e-9:
                out.append(round(x, 12))
                x += step
        else:
            while x >= stop - 1e-9:
                out.append(round(x, 12))
                x += step
        if out and abs(out[-1] - stop) > 1e-6:
            out.append(stop)
        return out
    if spec is None:
        return list(np.linspace(-90.0, 90.0, int(default_points)))
    return [float(spec)]


def _synthetic_tilt_cfg(chi2_cfg: dict, p: dict) -> dict:
    """Normalise chi2.synthetic_tilt settings.

    Preferred YAML form:
      synthetic_tilt: true
      synthetic_tilt_reference_deg: 0
      tilt:
        angles_deg: {start: -90, stop: 90, step: 10}

    Legacy signed_tilt_* keys are still accepted.
    """
    raw = chi2_cfg.get("synthetic_tilt", p.get("synthetic_tilt", False))
    legacy_raw = chi2_cfg.get("signed_tilt_fast", p.get("signed_tilt_fast", False))
    if isinstance(raw, dict):
        enabled = bool(raw.get("enabled", False))
        mode = str(raw.get("mode", raw.get("synthetic_tilt_mode", "fill_missing"))).strip().lower()
        ref = raw.get("reference_deg", raw.get("synthetic_tilt_reference_deg", None))
        tilt_spec = raw.get("angles_deg", raw.get("tilt", {}).get("angles_deg", None))
    else:
        enabled = bool(raw) or bool(legacy_raw)
        mode = str(chi2_cfg.get("synthetic_tilt_mode", p.get("synthetic_tilt_mode", "fill_missing"))).strip().lower()
        ref = None
        tilt_spec = None
    if mode in {"mirror", "mirror_neg", "mirror-negative", "negative_from_positive"}:
        mode = "mirror_negative"
    if mode in {"fill", "missing", "complete", "complete_grid"}:
        mode = "fill_missing"
    if mode not in {"fill_missing", "reference", "mirror_negative"}:
        mode = "fill_missing"

    # 'tilt_scan' is the name used in the annotated YAML templates; 'tilt'
    # is an older internal alias. Accept either, preferring tilt_scan.
    tilt_block = chi2_cfg.get("tilt_scan", chi2_cfg.get("tilt", {})) or {}
    if tilt_spec is None:
        tilt_spec = tilt_block.get("angles_deg", None)
    if tilt_spec is None and "signed_tilt_range_deg" in chi2_cfg:
        pts = int(chi2_cfg.get("signed_tilt_points", p.get("signed_tilt_points", 19)))
        rng = chi2_cfg.get("signed_tilt_range_deg", p.get("signed_tilt_range_deg", [-90.0, 90.0]))
        tilt_spec = {"start": float(rng[0]), "stop": float(rng[1]), "num": pts}
    if tilt_spec is None:
        pts = int(p.get("signed_tilt_points", 19))
        rng = p.get("signed_tilt_range_deg", [-90.0, 90.0])
        tilt_spec = {"start": float(rng[0]), "stop": float(rng[1]), "num": pts}

    if ref is None:
        ref = chi2_cfg.get(
            "synthetic_tilt_reference_deg",
            chi2_cfg.get("signed_tilt_reference_deg", p.get("synthetic_tilt_reference_deg", p.get("signed_tilt_reference_deg", 0.0))),
        )

    return {
        "enabled": enabled,
        "mode": mode,
        "angles_deg": _parse_tilt_angles_deg(tilt_spec, int(p.get("signed_tilt_points", 19))),
        "reference_deg": float(ref),
        "match_tol_deg": float(chi2_cfg.get("synthetic_tilt_match_tol_deg", p.get("synthetic_tilt_match_tol_deg", 1.0e-6))),
    }


def _nearest_row_by_display_tilt(group: pd.DataFrame, target_deg: float):
    theta_vals = pd.to_numeric(group["theta"], errors="coerce")
    display = 90.0 - theta_vals
    idx = (display - float(target_deg)).abs().idxmin()
    return group.loc[idx].copy(), float(display.loc[idx])


def _matching_row_by_display_tilt(group: pd.DataFrame, target_deg: float, tol_deg: float):
    theta_vals = pd.to_numeric(group["theta"], errors="coerce")
    display = 90.0 - theta_vals
    delta = (display - float(target_deg)).abs()
    if delta.notna().any() and float(delta.min()) <= float(tol_deg):
        idx = delta.idxmin()
        return group.loc[idx].copy(), float(display.loc[idx])
    return None, float("nan")


def _expand_synthetic_tilt(df: pd.DataFrame, chi2_cfg: dict, p: dict, verbosity: int) -> pd.DataFrame:
    """Create a synthetic tilt descriptor scan from reference rows.

    This is a fast post-processing diagnostic. It reuses one descriptor row
    per molecule (normally the flat row) and lets the normal tensor code rotate
    the molecular SOS beta/permanent dipole for signed tilts. It does not
    replace true negative-tilt LayerPCM calculations.
    """
    cfg = _synthetic_tilt_cfg(chi2_cfg, p)
    if not cfg["enabled"]:
        return df

    synthetic_tilts = [float(x) for x in cfg["angles_deg"]]
    mode = str(cfg["mode"])
    ref_deg = float(cfg["reference_deg"])
    match_tol = float(cfg["match_tol_deg"])
    ref_theta_internal = 90.0 - ref_deg

    if "mol_id" not in df.columns:
        _log(verbosity, "  synthetic_tilt: skipped because mol_id column is absent")
        return df
    if "theta" not in df.columns:
        _log(verbosity, "  synthetic_tilt: skipped because theta column is absent")
        return df

    rows = []
    for mol_id, group in df.groupby("mol_id", sort=False):
        if mode in {"fill_missing", "mirror_negative"}:
            display_vals = 90.0 - pd.to_numeric(group["theta"], errors="coerce")
            nonneg = group[display_vals >= -1e-9]
            if nonneg.empty:
                nonneg = group
        theta_vals = pd.to_numeric(group["theta"], errors="coerce")
        if theta_vals.notna().any():
            idx = (theta_vals - ref_theta_internal).abs().idxmin()
            ref = group.loc[idx].copy()
            ref_source_deg = 90.0 - float(theta_vals.loc[idx])
        else:
            ref = group.iloc[0].copy()
            ref_source_deg = float("nan")
        for tilt in synthetic_tilts:
            if mode == "reference":
                row = ref.copy()
                source_deg = ref_source_deg
                is_synthetic = True
            else:
                exact_row = None
                exact_source = float("nan")
                if mode == "fill_missing" or float(tilt) >= -match_tol:
                    exact_row, exact_source = _matching_row_by_display_tilt(group, float(tilt), match_tol)
                if exact_row is not None:
                    row = exact_row
                    source_deg = exact_source
                    is_synthetic = False
                elif float(tilt) < 0.0:
                    source_target = abs(float(tilt))
                    row, source_deg = _nearest_row_by_display_tilt(nonneg, source_target)
                    is_synthetic = True
                else:
                    row, source_deg = _nearest_row_by_display_tilt(group, float(tilt))
                    is_synthetic = True

            if mode == "mirror_negative" and float(tilt) < -match_tol:
                source_target = abs(float(tilt))
                row, source_deg = _nearest_row_by_display_tilt(nonneg, source_target)
                is_synthetic = bool(float(tilt) < -1e-9)
            row["theta"] = 90.0 - float(tilt)
            row["synthetic_tilt_deg"] = float(tilt)
            row["synthetic_tilt"] = is_synthetic
            row["synthetic_tilt_mode"] = mode
            row["synthetic_tilt_source_deg"] = source_deg
            row["synthetic_tilt_reference_deg"] = ref_deg
            # Legacy aliases kept in summary CSVs for old plotting/notebooks.
            row["signed_tilt_deg"] = float(tilt)
            row["signed_tilt_fast"] = is_synthetic
            row["signed_tilt_reference_deg"] = ref_deg
            rows.append(row)

    out = pd.DataFrame(rows).reset_index(drop=True)
    t0, t1 = min(synthetic_tilts), max(synthetic_tilts)
    _log(
        verbosity,
        f"  synthetic_tilt: expanded {df['mol_id'].nunique()} systems to "
        f"{len(out)} tilt rows ({t0:g}..{t1:g} deg, mode={mode})"
    )
    return out


# ---------------------------------------------------------------------------
# SOS β loading helper
# ---------------------------------------------------------------------------

def _try_load_sos_beta(
    cfg:       dict,
    verbose:   bool,
    omega_eV:  float,
    gamma_eV:  float,
    f_thresh:  float,
    progress:  bool = False,
    max_states: Optional[int] = None,
    sos_expression: str = "full",
    casida_dir: Optional[Path] = None,
    static_dir: Optional[Path] = None,
    tdm_source: str = "amplitudes",
) -> tuple:
    """Attempt to load full SOS β from Casida data.

    ``sos_expression`` selects the Orr-Ward assembly: ``"full"`` (default,
    all permutations, Taylor convention) or ``"legacy_single_term"`` (the
    pre-v3.6 / published-paper expression; reproduction only).

    Returns (beta_mol, sos_vs_tl_dict) where beta_mol is (3,3,3) complex ndarray,
    or (None, None) if data not found.

    Looks for Casida data in:
      cfg['octopus']['casida_dir'] (explicit path), or
      <structures_dir>/<molecule>/casida/
    """
    from .tensor import compare_sos_vs_twolevel

    SQRT_4PI_OVER_3 = math.sqrt(4.0 * math.pi / 3.0)

    # Locate directories
    oct_cfg   = cfg.get("octopus", {})
    casida_dir = Path(casida_dir if casida_dir is not None else oct_cfg.get("casida_dir", "casida"))
    static_dir = Path(static_dir if static_dir is not None else oct_cfg.get("static_dir", "static"))
    info_file  = static_dir / "info"
    tdm_source = str(tdm_source).strip().lower()
    if tdm_source not in {"amplitudes", "printed"}:
        raise ValueError(f"chi2.sos_tdm_source must be amplitudes or printed; got {tdm_source!r}")

    if not casida_dir.exists() or not info_file.exists():
        _log(verbose, "  SOS: Casida data not found - falling back to two-level model")
        return None, None

    try:
        # Parse eigenvalues
        evals = _parse_eigenvalues(info_file)
        n_occ = max(k for k, (_, occ) in evals.items() if occ > 0.5)

        # Load signed dipole matrix elements
        multipoles_ok = all(
            (static_dir / f"ks_me_multipoles.{k}").exists() for k in [1, 2, 3]
        )
        if not multipoles_ok:
            _log(verbose, "  SOS: ks_me_multipoles not found - "
                 "enable gs.output_matrix_elements so GS writes ks_me_multipoles.{1,2,3}")
            return None, None

        mu_full_signed = _load_multipoles(static_dir, SQRT_4PI_OVER_3)
        n_total = mu_full_signed.shape[1]
        n_virt  = n_total - n_occ

        d_ov = mu_full_signed[:, :n_occ, n_occ:]
        d_oo = mu_full_signed[:, :n_occ, :n_occ]
        d_vv = mu_full_signed[:, n_occ:, n_occ:]

        # Parse Casida file (main output). If missing, recover minimal state
        # metadata from casida_excitations headers.
        casida_main = casida_dir / "casida"
        if casida_main.exists():
            cas = _parse_casida_file_simple(casida_main)
        else:
            _log(verbose, "  SOS: casida file missing; reconstructing states from casida_excitations headers")
            cas = _parse_casida_from_excitations(casida_dir / "casida_excitations")

        if not cas:
            raise FileNotFoundError(
                f"No usable Casida state metadata found in {casida_dir}. "
                "Need 'casida' file or parseable headers in casida_excitations/."
            )

        # Build corrected (X+Y) amplitude tensor C[state, occ, virt].
        # Keep only states that actually have amplitudes in casida_excitations.
        C, loaded_state_ids = _build_C_tensor(
            cas, casida_dir, evals, n_occ, n_virt, progress=progress
        )
        if not loaded_state_ids:
            raise FileNotFoundError(
                "No usable Casida amplitudes found in casida_excitations/."
            )

        loaded_state_ids = sorted(int(sid) for sid in loaded_state_ids if sid in cas)
        if not loaded_state_ids:
            raise FileNotFoundError(
                "No overlap between Casida states and excitation amplitudes."
            )

        # Optional f-threshold trimming on loaded states only.
        filt_state_ids = [sid for sid in loaded_state_ids if float(cas[sid]["f"]) >= f_thresh]
        state_ids = filt_state_ids if filt_state_ids else loaded_state_ids

        # Optional cap on number of SOS states (keeps strongest oscillator strengths).
        if max_states is not None and int(max_states) > 0 and len(state_ids) > int(max_states):
            k = int(max_states)
            ranked = sorted(
                state_ids,
                key=lambda sid: (-float(cas[sid]["f"]), float(cas[sid]["E"]))
            )
            state_ids = sorted(ranked[:k], key=lambda sid: float(cas[sid]["E"]))
            _log(verbose, f"  SOS: capped to top {k} states by oscillator strength")

        _log(
            verbose,
            f"  SOS: using {len(state_ids)} states "
            f"(loaded={len(loaded_state_ids)}, listed={len(cas)})"
        )

        idx = np.array(state_ids, dtype=int) - 1  # 0-based rows in C tensor
        C_sel = C[idx, :, :]
        n_states = C_sel.shape[0]

        # Re-index states to 0..N-1 for compare_sos_vs_twolevel() indexing.
        states = [(i, float(cas[sid]["E"]), float(cas[sid]["f"]))
                  for i, sid in enumerate(state_ids)]
        mu_printed = np.array([cas[sid]["mu"] for sid in state_ids], dtype=float)
        if tdm_source == "amplitudes":
            # v3.6: Octopus prints transition dipoles with arbitrary signs relative
            # to the Casida eigenvectors.  Rebuild mu_g->n from the same amplitudes
            # used for mu_bar so that every SOS product has a consistent sign.
            mu_ge = np.einsum("nia,xia->nx", C_sel, d_ov)
            ref = np.linalg.norm(mu_printed, axis=1)
            rec = np.linalg.norm(mu_ge, axis=1)
            ok = ref > 1e-6
            if np.any(ok):
                dev = float(np.max(np.abs(rec[ok] - ref[ok]) / ref[ok]))
                _log(verbose, f"  SOS: |mu_ge| from amplitudes vs printed: max rel. dev. {dev:.2e}")
                if dev > 0.05:
                    _log(verbose, "  SOS: WARNING amplitude-rebuilt |mu_ge| deviates >5% from the "
                         "printed values (check unocc convergence / KS state window)", level=1)
        else:
            mu_ge = mu_printed
        omega_arr = np.array([cas[sid]["E"] for sid in state_ids], dtype=float)

        # mu_bar: excited→excited transition dipoles
        mu_bar = np.zeros((3, n_states, n_states))
        for j in range(3):
            A = np.einsum("nia,ab->nib", C_sel, d_vv[j])
            mu_bar[j] += np.einsum("nib,mib->nm", A, C_sel)
            B = np.einsum("nia,ij->nja", C_sel, d_oo[j])
            mu_bar[j] -= np.einsum("nja,mja->nm", B, C_sel)

        # Full SOS β (complete Orr-Ward permutation sum unless legacy is requested)
        from .tensor import orr_ward_shg
        beta_sos = orr_ward_shg(mu_ge, mu_bar, omega_arr, omega_eV, gamma_eV,
                                expression=sos_expression)
        _log(verbose, f"  SOS: Orr-Ward expression = {sos_expression}")

        # Two-level comparison
        sos_vs_tl = compare_sos_vs_twolevel(
            states, mu_ge, C_sel,
            d_vv.transpose(1, 2, 0),
            d_oo.transpose(1, 2, 0),
            omega_eV=omega_eV, gamma_eV=gamma_eV, f_thresh=f_thresh,
            expression=sos_expression,
        )

        return beta_sos, sos_vs_tl

    except Exception as exc:
        _log(verbose, f"  SOS: failed ({exc}) - falling back to two-level")
        return None, None


def _inject_sos_beta(df: pd.DataFrame, beta_sos: np.ndarray, cfg: dict) -> pd.DataFrame:
    """Inject pre-computed SOS β into descriptor rows as 'beta_mol_sos' column.

    The compute_all() function reads beta from descriptors; by storing the
    (3,3,3) tensor here we let it use the full SOS value instead of two-level.
    Each row gets the same molecular-frame β (rotated per theta/phi in compute_all).
    """
    df = df.copy()
    # Store as list in each cell (compute_all checks for this column)
    df["beta_mol_sos"] = [beta_sos] * len(df)
    return df


# ---------------------------------------------------------------------------
# Internal parsing helpers
# ---------------------------------------------------------------------------

def _parse_eigenvalues(info_path: Path) -> dict:
    """Return {orbital_idx: (energy_eV, occupation)} from Octopus info file."""
    evals = {}
    in_block = False
    with open(info_path) as f:
        for line in f:
            if "Eigenvalues [eV]" in line:
                in_block = True
                continue
            if in_block:
                p = line.split()
                if len(p) == 4:
                    try:
                        evals[int(p[0])] = (float(p[2]), float(p[3]))
                    except ValueError:
                        pass
    return evals


def _load_multipoles(static_dir: Path, scale: float) -> np.ndarray:
    """Load ks_me_multipoles.{1,2,3} → signed Cartesian (3, N, N) array."""
    def read_mat(path):
        rows = []
        with open(path) as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                rows.append([float(x) for x in s.split()])
        return np.array(rows)

    mx = scale * read_mat(static_dir / "ks_me_multipoles.3")  # x: m=+1
    my = scale * read_mat(static_dir / "ks_me_multipoles.1")  # y: m=-1
    mz = scale * read_mat(static_dir / "ks_me_multipoles.2")  # z: m= 0
    return np.stack([mx, my, mz], axis=0)  # (3, N, N)


def _parse_casida_file_simple(casida_path: Path) -> dict:
    """Return {state_idx: {E, f, mu}} from the Casida main output file."""
    cas = {}
    with open(casida_path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or s.startswith("E ["):
                continue
            p = s.split()
            if len(p) >= 6:
                try:
                    idx = int(p[0])
                    cas[idx] = {
                        "E":  float(p[1]),
                        "mu": np.array([float(p[2]), float(p[3]), float(p[4])]),
                        "f":  float(p[5]),
                    }
                except (ValueError, IndexError):
                    pass
    return cas


def _parse_casida_from_excitations(exc_dir: Path) -> dict:
    """Fallback parser when casida main file is absent.

    Reads each `casida_excitations/NNNNN` header:
      # Energy [eV] = ...
      # <x> [A] = ...
      # <y> [A] = ...
      # <z> [A] = ...

    Returns {state_idx: {E, f, mu}} where f is estimated from E and |mu|.
    """
    cas = {}
    if not exc_dir.exists():
        return cas

    for path in sorted(exc_dir.iterdir()):
        if not path.is_file():
            continue
        try:
            idx = int(path.name)
        except ValueError:
            continue

        E = None
        mx = my = mz = None
        try:
            with open(path) as f:
                for line in f:
                    s = line.strip()
                    if not s.startswith("#"):
                        # Headers are always at top; can stop at first data row.
                        break
                    if "Energy [eV]" in s:
                        E = float(s.split("=")[-1].strip())
                    elif "<x>" in s:
                        mx = float(s.split("=")[-1].strip())
                    elif "<y>" in s:
                        my = float(s.split("=")[-1].strip())
                    elif "<z>" in s:
                        mz = float(s.split("=")[-1].strip())
        except Exception:
            continue

        if E is None or mx is None or my is None or mz is None:
            continue

        mu = np.array([mx, my, mz], dtype=float)
        # Approximate oscillator-strength proxy for f-threshold filtering.
        f_est = (2.0 / 3.0) * max(E, 0.0) * float(np.dot(mu, mu))
        if not math.isfinite(f_est):
            f_est = 1.0
        cas[idx] = {"E": float(E), "mu": mu, "f": float(f_est)}

    return cas


def _build_C_tensor(
    cas:      dict,
    cas_dir:  Path,
    evals:    dict,
    n_occ:    int,
    n_virt:   int,
    progress: bool = False,
) -> tuple:
    """Build corrected (X+Y) amplitude tensor C[state, occ_0, virt_0]."""
    n_states = len(cas)
    C = np.zeros((n_states, n_occ, n_virt))
    exc_dir = cas_dir / "casida_excitations"
    if not exc_dir.exists():
        return C, []

    loaded_state_ids = []
    state_iter = range(1, n_states + 1)
    if progress:
        try:
            from tqdm.auto import tqdm as _tqdm
            state_iter = _tqdm(
                state_iter, total=n_states, desc="SOS amplitudes", leave=False
            )
        except Exception:
            pass

    for state_idx in state_iter:
        fname = exc_dir / f"{state_idx:05d}"
        if not fname.exists():
            continue
        Omega = cas[state_idx]["E"]
        has_amp = False
        with open(fname) as fh:
            for line in fh:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                p = s.split()
                if len(p) < 4:
                    continue
                try:
                    i = int(p[0]) - 1          # 0-based occ
                    a = int(p[1]) - n_occ - 1  # 0-based virt
                    F = float(p[3])
                except (ValueError, IndexError):
                    continue
                if 0 <= i < n_occ and 0 <= a < n_virt:
                    eps = evals.get(a + n_occ + 1, (0.0,))[0] - evals.get(i + 1, (0.0,))[0]
                    if eps > 0:
                        C[state_idx - 1, i, a] = F * math.sqrt(2.0 * eps / Omega)
                        has_amp = True
        if has_amp:
            loaded_state_ids.append(state_idx)
    return C, loaded_state_ids


# ---------------------------------------------------------------------------
# Database writer
# ---------------------------------------------------------------------------

def _write_database(
    df_eff:     pd.DataFrame,
    beta_sos:   Optional[np.ndarray],
    sos_vs_tl:  Optional[dict],
    substrate,
    omega_eV:   float,
    db_path:    Path,
    run_id:     str = "",
    units_mode: str = "model_legacy",
) -> Path:
    """Write chi2 results to the seed database (ndjson).

    v3.6 (C7/C8): records are keyed by (mol_id, theta, phi, psi, twist,
    substrate, omega, run_id); re-running the same settings replaces the
    records instead of appending duplicates.  Each row stores its own beta.
    """
    try:
        from ..database.seed_db import SeedDatabase
    except ImportError:
        from shine.database.seed_db import SeedDatabase

    db = SeedDatabase(db_path)
    sub_name = getattr(substrate, "point_group", "unknown")

    def _f(row, key):
        try:
            v = float(row.get(key, float("nan")))
        except (TypeError, ValueError):
            return None
        return round(v, 6) if math.isfinite(v) else None

    for _, row in df_eff.iterrows():
        mol   = str(row.get("mol_id", row.get("molecule", row.get("name", "unknown"))))
        config = {"theta": _f(row, "theta"), "phi": _f(row, "phi"),
                  "psi": _f(row, "psi"), "twist_deg": _f(row, "twist_deg")}
        desc  = {k: v for k, v in row.items()
                 if k not in {"chi2_eff", "beta_mol_sos"} and _is_scalar(v)}
        channels = {ch: float(row[f"I_{ch}"]) for ch in ["pp","ps","sp","ss"]
                    if f"I_{ch}" in row}
        b = row.get("beta_mol_sos", None)
        if b is None or (isinstance(b, float) and math.isnan(b)):
            b = None
        db.upsert(
            molecule      = mol,
            config        = config,
            descriptors   = desc,
            beta_mol      = b,
            chi2_channels = channels,
            eta_channels  = {},
            substrate     = sub_name,
            omega_eV      = omega_eV,
            run_id        = run_id,
            extra         = {"units_mode": units_mode,
                             "beta_source": str(row.get("beta_source", ""))},
        )
    db.save()
    return db_path


def _is_scalar(v) -> bool:
    if isinstance(v, (int, float, str, bool)):
        return True
    if isinstance(v, float) and math.isfinite(v):
        return True
    return False


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _eps_from_layerpcm(cfg: dict) -> tuple:
    """Extract effective (eps_para, eps_perp) for EFISH screening.

    Priority:
      1) chi2.dielectric.eps_para / eps_perp
      2) chi2.dielectric.layers (average across listed layers)
      3) chi2.dielectric.eps_para1/eps_perp1 ... eps_paraN/eps_perpN (average)
      4) octopus.gs.layerpcm.layers first finite layer
      5) vacuum default (1.0, 1.0)
    """
    diel = cfg.get("chi2", {}).get("dielectric", {})
    if diel.get("eps_para") and diel.get("eps_perp"):
        return float(diel["eps_para"]), float(diel["eps_perp"])

    # Multilayer dielectric list form
    layer_list = diel.get("layers")
    if isinstance(layer_list, list) and layer_list:
        vals = []
        for layer in layer_list:
            if isinstance(layer, dict) and ("eps_para" in layer) and ("eps_perp" in layer):
                vals.append((float(layer["eps_para"]), float(layer["eps_perp"])))
        if vals:
            ep = float(np.mean([v[0] for v in vals]))
            ez = float(np.mean([v[1] for v in vals]))
            return ep, ez

    # Numbered form eps_para1/eps_perp1 ... eps_paraN/eps_perpN
    numbered = []
    i = 1
    while True:
        k_para = f"eps_para{i}"
        k_perp = f"eps_perp{i}"
        if (k_para in diel) and (k_perp in diel):
            numbered.append((float(diel[k_para]), float(diel[k_perp])))
            i += 1
            continue
        break
    if numbered:
        ep = float(np.mean([v[0] for v in numbered]))
        ez = float(np.mean([v[1] for v in numbered]))
        return ep, ez

    layers = (cfg.get("octopus", {}).get("gs", {})
                 .get("layerpcm", {}).get("layers", []))
    for layer in layers:
        th = str(layer.get("thickness", layer.get("thickness_ang", "substrate"))).strip()
        if th.lower() != "substrate" and layer.get("eps_para"):
            return float(layer["eps_para"]), float(layer["eps_perp"])
    return 1.0, 1.0


def _coerce_verbosity(value, default: int = 1) -> int:
    try:
        v = int(value)
    except (TypeError, ValueError):
        v = int(default)
    return min(3, max(1, v))


def _coerce_bool(value, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return bool(default)
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        s = value.strip().lower()
        if s in {"1", "true", "t", "yes", "y", "on"}:
            return True
        if s in {"0", "false", "f", "no", "n", "off", ""}:
            return False
    return bool(default)


def _log(verbose, msg: str, level: int = 2) -> None:
    """Verbosity-aware logger.

    Levels:
      1 = compact, essential milestones
      2 = normal details
      3 = full detailed output
    """
    v = 2 if isinstance(verbose, bool) and verbose else (
        1 if isinstance(verbose, bool) else _coerce_verbosity(verbose, 1)
    )
    if v >= int(level):
        print(msg)
