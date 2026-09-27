
from pathlib import Path
import os
import shutil
import subprocess
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
GENERATION   = ROOT / "generation"
BACKENDS_G16 = ROOT / "backends" / "gaussian"
BACKENDS_OCT = ROOT / "backends" / "octopus"

def _merge_dict(a, b):
    out = dict(a or {})
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge_dict(out[k], v)
        else:
            out[k] = v
    return out

def _slurm_from_cfg(cfg, section_override=None):
    return _merge_dict(cfg.get("slurm", {}), section_override or {})

def _submit_from_cfg(cfg, section_override=None):
    return _merge_dict(cfg.get("submit", {}), section_override or {})

def _tilt_angles(tilt_cfg: dict) -> list:
    """Resolve tilt angles from tilt config dict.

    Accepted formats for angles_deg:
      list  : [0, 45, 90]
      dict  : {start: 0, stop: 90, step: 10}  -> [0, 10, 20, ..., 90]
              {start: 0, stop: 90, num: 10}    -> 10 evenly-spaced points
    """
    spec = tilt_cfg.get("angles_deg", [0])
    if isinstance(spec, list):
        return [float(x) for x in spec]
    if isinstance(spec, dict):
        start = float(spec.get("start", 0))
        stop  = float(spec.get("stop", 0))
        if "num" in spec:
            num = int(spec["num"])
            if num < 2:
                return [start]
            return [round(start*(1-k/(num-1)) + stop*(k/(num-1)), 10) for k in range(num)]
        step = float(spec.get("step", 10))
        if step == 0:
            raise ValueError("tilt.angles_deg.step must be non-zero")
        if (stop - start) * step < 0:
            step = -step
        angles = []
        a = start
        if step > 0:
            while a <= stop + 1e-9:
                angles.append(round(a, 10))
                a += step
        else:
            while a >= stop - 1e-9:
                angles.append(round(a, 10))
                a += step
        return angles
    return [float(spec)]


def ensure_structures(cfg, outver=1):
    """Create/populate the structures directory from the generation: config block.

    Supports both new-style (generation:) and legacy (shared: + build:) config.
    """
    # ── Resolve config from new generation: block or legacy shared:/build: ──
    gen  = cfg.get("generation", {})
    shared = cfg.get("shared", {})
    build  = cfg.get("build", {})

    # Output directory: generation.outdir > shared.structures_dir > "structures"
    structures_dir = Path(
        gen.get("outdir")
        or shared.get("structures_dir", "structures")
    )
    structures_dir.mkdir(parents=True, exist_ok=True)

    # Should we run pre_gen.py?
    run_pregen = gen.get("enabled", build.get("run_preprocessing", False))

    if run_pregen:
        # New-style: generation.parent; legacy: shared.input_structure
        parent = gen.get("parent") or shared.get("input_structure")
        if not parent:
            raise ValueError(
                "generation.parent (or shared.input_structure) must be set "
                "when generation.enabled is true."
            )

        n_jobs = gen.get("n_jobs")

        cmd = [
            sys.executable, "-m", "shine.generation.enumerate",
            str(parent),
            "--outdir", str(structures_dir),
            "--species", *[str(x) for x in gen.get("substituents",
                           cfg.get("preprocessing", {}).get("species", ["F", "CN"]))],
            "--k-range",
            str(gen.get("n_substituents", cfg.get("preprocessing", {}).get("k_range", [1,1]))[0]),
            str(gen.get("n_substituents", cfg.get("preprocessing", {}).get("k_range", [1,1]))[1]),
            "--top-n", str(gen.get("top_n",
                           cfg.get("preprocessing", {}).get("top_n", 10))),
        ]
        if gen.get("save_only_top", cfg.get("preprocessing", {}).get("save_only_top", False)):
            cmd.append("--save-only-top")
        min_dip = gen.get("min_dipole_D", cfg.get("preprocessing", {}).get("min_dipole_D"))
        if min_dip is not None:
            cmd += ["--min-dipole-D", str(min_dip)]
        sites = gen.get("sites", cfg.get("preprocessing", {}).get("sites"))
        if sites not in (None, "all"):
            cmd += ["--sites", *[str(s) for s in sites]]
        if gen.get("symmetry_filter", cfg.get("preprocessing", {}).get("symmetry_filter", False)):
            cmd.append("--symmetry-filter")
            sym_tol = gen.get("symmetry_tol",
                       cfg.get("preprocessing", {}).get("symmetry_tol"))
            if sym_tol is not None:
                cmd += ["--symmetry-tol", str(sym_tol)]
        max_structures = gen.get("max_structures",
                          cfg.get("preprocessing", {}).get("max_structures"))
        if max_structures is not None:
            cmd += ["--max-structures", str(max_structures)]
        if gen.get("preserve_planarity", cfg.get("preprocessing", {}).get("preserve_planarity", False)):
            cmd += ["--preserve-planarity"]
            cmd += ["--planarity-mode",
                    str(gen.get("planarity_mode",
                        cfg.get("preprocessing", {}).get("planarity_mode", "core_only")))]
            cmd += ["--mm-max-iters",
                    str(gen.get("mm_max_iters",
                        cfg.get("preprocessing", {}).get("mm_max_iters", 400)))]
        if n_jobs is not None:
            cmd += ["--n-jobs", str(n_jobs)]
        if outver >= 2:
            cmd += ["--outver", "2"]
        if gen.get("dry_run", build.get("dry_run", False)):
            print("[DRY-RUN]", " ".join(cmd))
        else:
            subprocess.run(cmd, check=True)
    else:
        # No generation: just copy the parent molecule into structures_dir
        parent = gen.get("parent") or shared.get("input_structure")
        if parent:
            src = Path(parent)
            dst = structures_dir / src.name
            if src.resolve() != dst.resolve() and src.exists():
                shutil.copy2(src, dst)

    # ── Geometry alignment (inside generation.geo_align or top-level geo_align) ──
    ga = gen.get("geo_align", cfg.get("geo_align", {}))
    run_align = ga.get("enabled", False) or build.get("run_geo_align", False)
    if run_align:
        from ..generation.align import align_geometry, write_xyz, read_xyz
        mode = ga.get("output_mode", "overwrite")
        suffix = ga.get("suffix", "_aligned")
        for xyz in structures_dir.glob("*.xyz"):
            atoms, coords = align_geometry(
                str(xyz),
                output_path=None,
                plane_threshold=float(ga.get("plane_threshold", 0.01)),
                symmetry_threshold=float(ga.get("symmetry_threshold", 0.15)),
                symmetry_max_n=int(ga.get("max_symmetry_order", 8)),
                no_symmetry=bool(ga.get("no_symmetry", False)),
                prefer_axis_atoms=ga.get("prefer_axis_atoms"),
                axis_indices=tuple(ga.get("axis_indices")) if ga.get("axis_indices") else None,
                force_inertia=bool(ga.get("force_inertia", False)),
            )
            out = xyz if mode == "overwrite" else xyz.with_name(f"{xyz.stem}{suffix}.xyz")
            write_xyz(str(out), atoms, coords, comment="Aligned structure")

    return structures_dir

def _write_yaml(path: Path, data):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)

def _relative_path_for_generated_workflow(value, workflow_root: Path):
    if value in (None, ""):
        return value
    p = Path(str(value))
    if p.is_absolute():
        return str(p)
    cwd = Path.cwd()
    target = (cwd / p).resolve()
    anchor = workflow_root if workflow_root.is_absolute() else (cwd / workflow_root)
    return os.path.relpath(target, anchor.resolve())

def _gaussian_postprocess_for_generated_config(g: dict, workflow_root: Path) -> dict:
    pp = dict(g.get("postprocess", {}) or {})
    for key in ("csv", "json", "dat", "extract_xyz", "extract_ids_file"):
        if pp.get(key):
            pp[key] = _relative_path_for_generated_workflow(pp[key], workflow_root)
    return pp

def build_gaussian(cfg, structures_dir: Path):
    g = cfg.get("gaussian", {})
    if not g.get("enabled", False):
        return None
    out = Path(g.get("workflow_root", "wf_gaussian"))
    out.mkdir(parents=True, exist_ok=True)
    # Merge td_settings into stages dict for g16_wfgen
    stages = dict(g.get("stages", {}))
    td_s = g.get("td_settings", {})
    if td_s:
        # Normalise: YAML may use n_states or nstates; g16_wfgen expects nstates
        td_norm = dict(td_s)
        if "n_states" in td_norm and "nstates" not in td_norm:
            td_norm["nstates"] = td_norm.pop("n_states")
        stages["td_settings"] = td_norm

    g_cfg = {
        "method": g.get("method"),
        "basis": g.get("basis"),
        "mem": g.get("mem"),
        "nproc": g.get("nproc"),
        "stages": stages,
        "gaussian": {"optimization": g.get("optimization", {})},
        "route_extra": g.get("route_extra"),
        "solvent": g.get("solvent"),
        "mult_neutral": g.get("mult_neutral", 1),
        "mult_anion": g.get("mult_anion", 2),
        "mult_cation": g.get("mult_cation", 2),
        "chk_management": g.get("chk_management", {}),
        "postprocess": _gaussian_postprocess_for_generated_config(g, out),
        "out": str(out),
        "slurm": _slurm_from_cfg(cfg, g.get("slurm_override", {})),
        "submit": _submit_from_cfg(cfg, g.get("submit_override", {})),
        "g16_exec": g.get("executable", g.get("g16_exec", "g16")),
    }
    cfg_path = out / "workflow_config.yaml"
    _write_yaml(cfg_path, g_cfg)
    # input_dir may override structures_dir (used when not generating)
    input_dir = Path(g.get("input_dir", str(structures_dir)))
    if not input_dir.is_absolute():
        input_dir = input_dir  # keep as-is (relative to cwd)
    cmd = [
        sys.executable, str(BACKENDS_G16 / "generate.py"),
        "--inp", str(input_dir),
        "--config", str(cfg_path),
        "--out", str(out),
        "--g16-exec", str(g.get("executable", g.get("g16_exec", "g16"))),
    ]
    if g.get("use_redirect", False):
        cmd.append("--use-redirect")
    if g.get("no_clean_scratch", False):
        cmd.append("--no-clean-scratch")
    subprocess.run(cmd, check=True)
    return out

def build_octopus(cfg, structures_dir: Path):
    o = cfg.get("octopus", {})
    if not o.get("enabled", False):
        return None
    out = Path(o.get("workflow_root", "wf_octopus"))
    out.mkdir(parents=True, exist_ok=True)
    # Resolve input directory first (needed in ocfg)
    oct_input_dir = Path(o.get("input_dir", str(structures_dir)))

    # Translate new-style gs.layerpcm config to old oct_wfgen pcm format
    gs_cfg  = o.get("gs", {})
    lpcm    = gs_cfg.get("layerpcm", {})
    cas_cfg = o.get("casida", {})
    # Backward-compatible LayerPCM distance handling:
    # prefer explicit distance_from_molecule; otherwise infer from surface point.
    distance_ang = lpcm.get("distance_from_molecule")
    if distance_ang is None:
        sp = lpcm.get("surface_point_ang")
        sn = lpcm.get("surface_normal", [0, 0, 1])
        if isinstance(sp, (list, tuple)) and len(sp) == 3 and isinstance(sn, (list, tuple)) and len(sn) == 3:
            try:
                px, py, pz = (float(sp[0]), float(sp[1]), float(sp[2]))
                nx, ny, nz = (float(sn[0]), float(sn[1]), float(sn[2]))
                nn = (nx * nx + ny * ny + nz * nz) ** 0.5
                if nn > 1e-12:
                    distance_ang = abs((px * nx + py * ny + pz * nz) / nn)
            except (TypeError, ValueError):
                distance_ang = None
    if distance_ang is None:
        distance_ang = 3.30

    # Build octopus block for oct_wfgen
    oct_block = o.get("octopus", {})
    if not oct_block:
        oct_block = {
            "calculation_mode": "gs",
            "from_scratch": True,
            "experimental_features": True,
            "radius": f"{gs_cfg.get('radius_ang', 5.0)}*Angstrom",
            "spacing": f"{gs_cfg.get('spacing_ang', 0.16)}*Angstrom",
            "units_output": "eV_Angstrom",
            "extra_states": gs_cfg.get("extra_states", 100),
            "pseudo_set": gs_cfg.get("pseudopotentials", "hgh_lda"),
            "casida_enabled": cas_cfg.get("enabled", True),
            "casida_nstates": cas_cfg.get("n_excitations", cas_cfg.get("nstates", 100)),
            "casida_spin_symmetry": cas_cfg.get("spin_symmetry", "singlet"),
            "casida_energy_window": cas_cfg.get("energy_window_eV", 30.0),
            "casida_theory_level": cas_cfg.get("theory_level", "lrtddft_casida"),
        }

    # Build pcm block for oct_wfgen
    if lpcm.get("enabled", False):
        raw_layers = lpcm.get("layers", [])
        pcm_layers = []
        tilt_cfg = o.get("tilt", {})
        for lay in raw_layers:
            if lay.get("type") == "substrate":
                pcm_layers.append({
                    "thickness": "substrate",
                    "mode": "eq",
                    "eps_para": lay.get("eps_para", 1.0),
                    "eps_perp": lay.get("eps_perp", 1.0),
                })
            else:
                t = lay.get("thickness_ang", lay.get("thickness", 6.5))
                pcm_layers.append({
                    "thickness": f"{t}*Angstrom",
                    "mode": "eq",
                    "eps_para": lay.get("eps_para", 1.0),
                    "eps_perp": lay.get("eps_perp", 1.0),
                })
        pcm_block = {
            "enabled": True,
            "method": "pcm_direct",
            "static_epsilon": 1.0,
            "layerpcm_enabled": True,
            "layers": pcm_layers,
            "surface": {
                "base_normal": lpcm.get("surface_normal", [0, 0, 1]),
                "distance_mode": lpcm.get("distance_mode", "closest_atom"),
                "distance": f"{distance_ang}*Angstrom",
                "clearance_min": "0.0*Angstrom",
                "recenter_xyz": lpcm.get("recenter", "com"),
            },
            "orientation": {
                "rotation_axis": tilt_cfg.get("rotation_axis", "x"),
                "angles_deg": tilt_cfg.get("angles_deg",
                                           {"start": 0, "stop": 0, "step": 0}),
                "write_check_xyz": True,
            },
        }
        if "custom_axis" in tilt_cfg:
            pcm_block["orientation"]["custom_axis"] = tilt_cfg["custom_axis"]
        if "axis_from_atoms" in tilt_cfg:
            pcm_block["orientation"]["axis_from_atoms"] = tilt_cfg["axis_from_atoms"]
    else:
        pcm_block = o.get("pcm", {"enabled": False, "layerpcm_enabled": False})

    ocfg = {
        "input_dir": str(oct_input_dir),
        "out": str(out),
        "octopus_exec": o.get("executable", o.get("octopus_exec", "octopus")),
        "octopus": oct_block,
        "pcm": pcm_block,
        "restart_strategy": o.get("restart_strategy", {"mode": "batched", "batch_size": 1}),
        "slurm": _slurm_from_cfg(cfg, o.get("slurm_override", {})),
        "submit": _submit_from_cfg(cfg, o.get("submit_override", {})),
    }
    cfg_path = out / "cfg_.yml"
    _write_yaml(cfg_path, ocfg)
    cmd = [
        sys.executable, str(BACKENDS_OCT / "generate.py"),
        "--config", str(cfg_path),
        "--input-dir", str(oct_input_dir),
        "--verbose", str(cfg.get("build", {}).get("verbose", 1)),
    ]
    if cfg.get("build", {}).get("dry_run", False):
        cmd.append("--dry-run")
    subprocess.run(cmd, check=True)
    return out

def build_workflows(cfg, outver=1):
    structures_dir = ensure_structures(cfg, outver=outver)
    built = {"structures_dir": str(structures_dir)}
    g = build_gaussian(cfg, structures_dir)
    if g:
        built["gaussian_root"] = str(g)
    o = build_octopus(cfg, structures_dir)
    if o:
        built["octopus_root"] = str(o)
    return built

def run_gaussian_pp(cfg):
    g = cfg.get("gaussian", {})
    root = Path(g.get("workflow_root", "wf_gaussian"))
    pp = g.get("postprocess", {}) or {}
    cmd = [
        sys.executable, str(BACKENDS_G16 / "postprocess.py"),
        "--root", str(root)
    ]
    if pp.get("csv"):
        cmd += ["--csv", str(pp["csv"])]
    if pp.get("json"):
        cmd += ["--json", str(pp["json"])]
    if pp.get("dat"):
        cmd += ["--dat", str(pp["dat"])]
    if pp.get("require_sp", False):
        cmd.append("--require-sp")
    if pp.get("parallel") is not None:
        cmd += ["--parallel", str(pp["parallel"])]
    if pp.get("no_progress", False):
        cmd.append("--no-progress")
    if pp.get("formchk", pp.get("formchk_missing", False)):
        cmd.append("--formchk")
    if pp.get("formchk_force", False):
        cmd.append("--formchk-force")
    if pp.get("formchk_exec"):
        cmd += ["--formchk-exec", str(pp["formchk_exec"])]

    extract = pp.get("extract_xyz", None)
    if extract:
        cmd += ["--extract-xyz", str(extract)]
        if pp.get("extract_all", False):
            cmd.append("--extract-all")
        if pp.get("extract_ids"):
            cmd += ["--extract-ids", *[str(x) for x in pp["extract_ids"]]]
        if pp.get("extract_ids_file"):
            cmd += ["--extract-ids-file", str(pp["extract_ids_file"])]
        if pp.get("extract_top_n_dipole") is not None:
            cmd += ["--extract-top-n-dipole", str(pp["extract_top_n_dipole"])]
        if pp.get("extract_geometry_source"):
            cmd += ["--extract-geometry-source", str(pp["extract_geometry_source"])]
        if pp.get("extract_orientation_block"):
            cmd += ["--extract-orientation-block", str(pp["extract_orientation_block"])]
        if pp.get("extract_align"):
            cmd += ["--extract-align", str(pp["extract_align"])]
        if pp.get("extract_force_inertia", False):
            cmd.append("--extract-force-inertia")
        if pp.get("extract_force_inplane_inertia", False):
            cmd.append("--extract-force-inplane-inertia")
        if pp.get("extract_plane_threshold") is not None:
            cmd += ["--extract-plane-threshold", str(pp["extract_plane_threshold"])]
        if pp.get("extract_include_h_in_plane_fit", False):
            cmd.append("--extract-include-h-in-plane-fit")
        if pp.get("extract_no_symmetry", False):
            cmd.append("--extract-no-symmetry")
        if pp.get("extract_symmetry_order") is not None:
            cmd += ["--extract-symmetry-order", str(pp["extract_symmetry_order"])]
        if pp.get("extract_symmetry_threshold") is not None:
            cmd += ["--extract-symmetry-threshold", str(pp["extract_symmetry_threshold"])]
        if pp.get("extract_symmetry_min_n") is not None:
            cmd += ["--extract-symmetry-min-n", str(pp["extract_symmetry_min_n"])]
        if pp.get("extract_symmetry_max_n") is not None:
            cmd += ["--extract-symmetry-max-n", str(pp["extract_symmetry_max_n"])]
        if pp.get("extract_align_atoms"):
            raw = pp["extract_align_atoms"]
            if isinstance(raw, (list, tuple)):
                cmd += ["--extract-align-atoms", *[str(x) for x in raw]]
            else:
                cmd += ["--extract-align-atoms", str(raw)]
        if pp.get("extract_prefer_axis_atoms"):
            cmd += ["--extract-prefer-axis-atoms", str(pp["extract_prefer_axis_atoms"])]
        if pp.get("extract_axis_indices"):
            cmd += ["--extract-axis-indices", *[str(x) for x in pp["extract_axis_indices"]]]
        if pp.get("extract_zero_based", False):
            cmd.append("--extract-zero-based")

    subprocess.run(cmd, check=True)

def run_gaussian_plot(cfg):
    g = cfg.get("gaussian", {})
    root = Path(g.get("workflow_root", "wf_gaussian"))
    csv = root / "gaussian_summary.csv"
    if not csv.exists():
        csv = Path("gaussian_summary.csv")
    outdir = root / "plots"
    subprocess.run([
        sys.executable, str(BACKENDS_G16 / "plot.py"),
        "--csv", str(csv),
        "--outdir", str(outdir)
    ], check=True)

def run_octopus_pp(cfg):
    o = cfg.get("octopus", {})
    root = Path(o.get("workflow_root", "wf_octopus"))
    cmd = [
        sys.executable, str(BACKENDS_OCT / "postprocess.py"),
        "--root", str(root),
    ]
    # Pass the per-octopus cfg_.yml so oct_wfpp embeds tilt-axis metadata
    # into the CSV header (needed by chi2 descriptors loader).
    oct_cfg = root / "cfg_.yml"
    if oct_cfg.exists():
        cmd += ["--cfg", str(oct_cfg)]
    subprocess.run(cmd, check=True)

def run_octopus_plot(cfg):
    o = cfg.get("octopus", {})
    root = Path(o.get("workflow_root", "wf_octopus"))
    csv = root / "octopus_gs_summary.csv"
    if not csv.exists():
        csv = Path("octopus_gs_summary.csv")
    outdir = root / "plots"
    subprocess.run([
        sys.executable, str(BACKENDS_OCT / "plot.py"),
        "--csv", str(csv),
        "--outdir", str(outdir)
    ], check=True)

def run_chi2(cfg, replot_only: bool = False):
    """Run the chi2 SHG pipeline from a loaded YAML config.

    If *replot_only* is True, load the existing chi2_summary.csv and
    re-compute chi2_eff from the saved descriptor columns before plotting.
    The tensors are never stored in the CSV (numpy arrays are not
    serialisable), so re-computation is always required for replot.
    """
    from pathlib import Path as _P
    import pandas as _pd
    from ..chi2.chi2_model import run as _chi2_run
    from ..chi2 import substrate_from_config, plot_all
    from ..chi2.tensor import compute_all, compute_channels
    import numpy as _np

    c2 = cfg.get("chi2", {})
    try:
        outver = int(c2.get("verbosity_output", 1))
    except (TypeError, ValueError):
        outver = 1
    outver = min(3, max(1, outver))

    if replot_only:
        outdir = _P(c2.get("outdir", "chi2_results"))
        summary = outdir / "chi2_summary.csv"
        if not summary.exists():
            raise FileNotFoundError(
                f"chi2_summary.csv not found at {summary}. "
                "Run 'python main.py chi2 run cfg.yml' first.")
        df = _pd.read_csv(summary)
        substrate = substrate_from_config(cfg)
        diel = c2.get("dielectric", {})
        eps_para = float(c2.get("eps_para", diel.get("eps_para", 1.0)))
        eps_perp = float(c2.get("eps_perp", diel.get("eps_perp", 1.0)))
        # Re-compute chi2_eff from the saved descriptor columns
        df_eff = compute_all(
            df, substrate,
            omega_eV    = float(c2.get("omega_eV",    0.0)),
            gamma_eV    = float(c2.get("gamma_eV",    0.05)),
            gamma_CT_eV = float(c2.get("gamma_CT_eV", 0.10)),
            eps_para    = eps_para,
            eps_perp    = eps_perp,
            n_jobs      = int(c2.get("jobs", 1)),
            progress    = bool(c2.get("progress", True)),
        )
        for col in ["I_pp", "I_ps", "I_sp", "I_ss"]:
            df_eff[col] = df_eff["chi2_eff"].apply(
                lambda c: compute_channels(c).get(col[2:], 0.0)
                if isinstance(c, _np.ndarray) else float("nan"))
        saved = plot_all(df_eff, substrate,
                         outdir=outdir / "plots",
                         channels=tuple(c2.get("channels", ["pp", "ss"])))
        if outver >= 3:
            for name, path in saved.items():
                print(f"  {name:20s} → {path}")
        else:
            print(f"  Plots saved: {len(saved)} files")
        return

    _chi2_run(cfg, verbose=outver)


def run_remove_dupl(args):
    cmd = [sys.executable, str(ROOT / "utils" / "remove_dupl.py"), "--src", args.src, "--ref", args.ref]
    if args.ext:
        cmd += ["--ext", args.ext]
    if args.recursive:
        cmd += ["--recursive"]
    if args.dry_run:
        cmd += ["--dry-run"]
    if args.delete:
        cmd += ["--delete"]
    subprocess.run(cmd, check=True)

def run_symdet(args):
    cmd = [sys.executable, str(GENERATION / "symmetry.py"), args.xyz]
    if args.tol is not None:
        cmd += ["--tol", str(args.tol)]
    if args.print_ops:
        cmd += ["--print-ops"]
    subprocess.run(cmd, check=True)
