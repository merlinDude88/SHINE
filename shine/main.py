#!/usr/bin/env python3
"""shine — main CLI entry point.

Run as `shine ...` after `pip install -e .`, or as
`python -m shine.main ...` from the repository root.
"""
import argparse
from .core.config_io import load_yaml, write_template, write_pp_template
from .core.workflow import (
    build_workflows, run_gaussian_pp, run_gaussian_plot,
    run_octopus_pp, run_octopus_plot, run_remove_dupl, run_symdet,
    run_chi2,
)


def _build_parser():
    ap = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Integrated workflow manager: preprocessing, "
            "Gaussian, Octopus, and chi2 SHG calculations."
        ),
    )
    ap.add_argument("--wf-cfg", dest="init_config", metavar="FILE",
                    help="Write a YAML workflow config template to FILE and exit.")
    ap.add_argument("--init-config", dest="init_config", metavar="FILE",
                    help=argparse.SUPPRESS)
    ap.add_argument("--pp-cfg", dest="init_pp_config", metavar="FILE",
                    help="Write a chi2 post-processing YAML template to FILE and exit.")
    ap.add_argument("--init-pp-config", dest="init_pp_config", metavar="FILE",
                    help=argparse.SUPPRESS)
    ap.add_argument("--build-wf", dest="build_workflow", metavar="CFG",
                    help=("Read the YAML config at CFG and create all DFT workflow "
                          "folders (Gaussian and/or Octopus) under the paths defined "
                          "in gaussian.workflow_root / octopus.workflow_root. "
                          "Runs shine.generation.enumerate if generation.enabled=true."))
    ap.add_argument("--build-workflow", dest="build_workflow", metavar="CFG",
                    help=argparse.SUPPRESS)
    ap.add_argument("-W", "--workflow-verbose",
                    type=int, choices=[1,2,3], default=None,
                    help=("Verbosity for --wf-cfg and --build-wf: "
                          "1=basic, 2=intermediate, 3=advanced "
                          "(default: build.verbosity_output in YAML, else 1)."))
    ap.add_argument("--pp", metavar="FILE",
                    help=("YAML post-processing config file to run "
                          "(equivalent to: shine chi2 run FILE)."))
    ap.add_argument("-j", "--jobs", type=int, default=None,
                    help=("Parallel workers for chi2 post-processing "
                          "(overrides chi2.jobs in YAML)."))
    ap.add_argument("-V", "--verbose-level", type=int, choices=[1, 2, 3], default=None,
                    help=("Verbosity for chi2 post-processing output: "
                          "1=compact, 2=normal, 3=detailed "
                          "(overrides chi2.verbosity_output in YAML)."))

    sub = ap.add_subparsers(dest="cmd")

    # gaussian
    g = sub.add_parser("gaussian", help="Gaussian workflow utilities.")
    gsub = g.add_subparsers(dest="gcmd")
    gsub.add_parser("pp",   help="Post-processing.").add_argument("config", nargs="?")
    gsub.add_parser("plot", help="Plotting.").add_argument("config", nargs="?")

    # octopus
    o = sub.add_parser("octopus", help="Octopus workflow utilities.")
    osub = o.add_subparsers(dest="ocmd")
    osub.add_parser("pp",   help="Post-processing.").add_argument("config", nargs="?")
    osub.add_parser("plot", help="Plotting.").add_argument("config", nargs="?")

    # chi2
    c = sub.add_parser("chi2",
        help="chi2 SHG model: DFT descriptors -> chi2_eff -> SHG patterns.")
    csub = c.add_subparsers(dest="ccmd")
    crun = csub.add_parser("run",
        help="Full pipeline: descriptors -> chi2_eff -> plots.")
    crun.add_argument("config", nargs="?")
    crun.add_argument("--tddft-csv",   default=None,
                      help="TDDFT excited-state CSV (overrides config).")
    crun.add_argument("--substrate",   default=None,
                      help="Override substrate material (e.g. MoS2, WSe2, hBN).")
    crun.add_argument("--twist-range", nargs=3, type=float,
                      metavar=("START","STOP","STEP"),
                      help="Override bilayer twist-angle scan.")
    crun.add_argument("--omega-eV",    type=float, default=None,
                      help="Probe photon energy in eV (0=static, 1.55=800nm).")
    crun.add_argument("--synthetic-tilt", "--signed-tilt-fast", dest="synthetic_tilt",
                      action="store_true",
                      help="Fast PP diagnostic: synthesize tilt scan from reference descriptors.")
    crun.add_argument("--synthetic-tilt-range", "--signed-tilt-range", dest="synthetic_tilt_range",
                      nargs=2, type=float,
                      metavar=("START","STOP"),
                      help="Synthetic tilt range in degrees, e.g. -90 90.")
    crun.add_argument("--synthetic-tilt-step", type=float, default=None,
                      help="Synthetic tilt step in degrees, e.g. 10.")
    crun.add_argument("--synthetic-tilt-points", "--signed-tilt-points",
                      dest="synthetic_tilt_points", type=int, default=None,
                      help="Number of synthetic tilt samples.")
    crun.add_argument("--synthetic-tilt-mode",
                      choices=["fill_missing", "reference", "mirror_negative"],
                      default=None,
                      help="fill_missing: keep existing rows and synthesize missing angles; reference: all angles from one row; mirror_negative: synthesize negative from +|theta| rows.")
    crun.add_argument("-j", "--jobs",  type=int, default=None,
                      help="Parallel workers for chi2 post-processing.")
    crun.add_argument("-V", "--verbose-level", type=int, choices=[1, 2, 3], default=None,
                      help="Verbosity: 1=compact, 2=normal, 3=detailed.")
    cplot = csub.add_parser("plot",
        help="Re-plot from existing chi2_summary.csv.")
    cplot.add_argument("config", nargs="?")
    cplot.add_argument("-V", "--verbose-level", type=int, choices=[1, 2, 3], default=None,
                       help="Verbosity: 1=compact, 2=normal, 3=detailed.")

    # analysis
    a = sub.add_parser("analysis", help="Reusable post-processing analysis utilities.")
    asub = a.add_subparsers(dest="acmd")

    cas = asub.add_parser(
        "casida-descriptors",
        help="Extract Casida/TDDFT descriptors, spectra, and SOS-pair tables.",
    )
    cas.add_argument("folders", nargs="+",
                     help="Calculation folders containing casida/casida.")
    cas.add_argument("--labels", nargs="*",
                     help="Optional system labels, one per folder.")
    cas.add_argument("--outdir", default="casida_analysis",
                     help="Output directory for descriptor CSVs and plots.")
    cas.add_argument("--top-n", type=int, default=10,
                     help="Number of dominant states to write per system.")
    cas.add_argument("--composition-threshold", type=float, default=0.10,
                     help="Minimum KS-transition weight printed in compositions.")
    cas.add_argument("--f-thresh", type=float, default=1.0e-3,
                     help="Oscillator-strength threshold for bright SOS states.")
    cas.add_argument("--rank-by", choices=["sos", "osc", "mu_mag", "osc_over_energy2"],
                     default="sos",
                     help="Criterion used to choose the dominant-state table.")
    cas.add_argument("--omega-eV", type=float, default=0.0,
                     help="Photon energy used in the SOS participation denominator.")
    cas.add_argument("--gamma-eV", type=float, default=0.05,
                     help="Broadening used in the SOS participation denominator.")
    cas.add_argument("--sigma-eV", type=float, default=0.10,
                     help="Gaussian broadening for absorption spectra.")
    cas.add_argument("--no-plots", action="store_true",
                     help="Write tables only.")
    cas.add_argument("--dpi", type=int, default=200,
                     help="Figure DPI.")

    ch = asub.add_parser(
        "channel-tilt",
        help="Plot channel-resolved max SHG versus tilt from summaries or configs.",
    )
    ch.add_argument("summary_csv", nargs="+",
                    help="One or more chi2_summary.csv files, or YAML configs with --from-config.")
    ch.add_argument("--from-config", action="store_true",
                    help="Treat inputs as YAML configs and rerun chi2 for true azimuthal maxima.")
    ch.add_argument("--labels", nargs="*",
                    help="Optional run labels for --from-config mode.")
    ch.add_argument("--outdir", default="channel_tilt_analysis",
                    help="Output directory for tidy CSVs and plots.")
    ch.add_argument("--channels", nargs="+",
                    default=["pp", "ps", "sp", "ss", "pz", "sz", "zp", "zs", "zz"],
                    help="Polarization channels to include.")
    ch.add_argument("--theta-is-tilt", action="store_true",
                    help="Treat a theta column as the tilt angle itself; default uses 90-theta.")
    ch.add_argument("--interpolate", choices=["none", "linear", "cubic"], default="none",
                    help="Optional interpolation for plotted curves.")
    ch.add_argument("--interpolation-points", type=int, default=181,
                    help="Number of interpolated points.")
    ch.add_argument("--n-phi", type=int, default=None,
                    help="Azimuth samples used in --from-config mode.")
    ch.add_argument("--title", default=None,
                    help="Optional common plot title.")
    ch.add_argument("--no-plots", action="store_true",
                    help="Write tidy CSVs only.")
    ch.add_argument("--dpi", type=int, default=200,
                    help="Figure DPI.")

    sen = asub.add_parser(
        "substrate-sensitivity",
        help="Re-run chi2 while scaling substrate chi2/chi3 tensor components.",
    )
    sen.add_argument("config",
                     help="Post-processing YAML config.")
    sen.add_argument("--outdir", default="substrate_sensitivity",
                     help="Output directory for scaled runs and summary plots.")
    sen.add_argument("--factors", nargs="+", type=float, default=[0.5, 1.0, 2.0],
                     help="Substrate tensor scaling factors.")
    sen.add_argument("--channels", nargs="+", default=None,
                     help="Optional channel list; defaults to chi2.channels.")
    sen.add_argument("--n-phi", type=int, default=None,
                     help="Azimuth samples used for max-over-azimuth extraction.")
    sen.add_argument("--keep-pipeline-plots", action="store_true",
                     help="Keep normal chi2 plots for every scaled run.")
    sen.add_argument("--no-summary-plot", action="store_true",
                     help="Write CSVs only.")
    sen.add_argument("--dpi", type=int, default=200,
                     help="Figure DPI.")

    # util
    u = sub.add_parser("util", help="Standalone utilities.")
    usub = u.add_subparsers(dest="ucmd")
    rd = usub.add_parser("remove-dupl", help="Remove duplicate xyz files.")
    rd.add_argument("--src", required=True)
    rd.add_argument("--ref", required=True)
    rd.add_argument("--ext",       default=".xyz")
    rd.add_argument("--recursive", action="store_true")
    rd.add_argument("--dry-run",   action="store_true")
    rd.add_argument("--delete",    action="store_true")
    sd = usub.add_parser("symdet", help="Point-group detection on XYZ file.")
    sd.add_argument("xyz")
    sd.add_argument("--tol",       type=float, default=0.20)
    sd.add_argument("--print-ops", action="store_true")

    return ap


def _resolve_config(args):
    return (getattr(args, "config", None)
            or getattr(args, "build_workflow", None))


def _resolve_workflow_outver(args, cfg=None) -> int:
    """Resolve workflow verbosity with CLI override, then YAML, then default."""
    if getattr(args, "workflow_verbose", None) is not None:
        return int(args.workflow_verbose)

    if isinstance(cfg, dict):
        b = cfg.get("build", {})
        # New key: verbosity_output. Keep legacy aliases for compatibility.
        v = b.get("verbosity_output",
                  b.get("outver", b.get("workflow_verbose", None)))
        if v is not None:
            try:
                vv = int(v)
                return min(3, max(1, vv))
            except (TypeError, ValueError):
                pass
    return 1


def _apply_chi2_overrides(cfg, args):
    c2  = cfg.setdefault("chi2", {})
    sub = c2.setdefault("substrate", {})
    if getattr(args, "tddft_csv",   None): c2["tddft_csv"]  = args.tddft_csv
    if getattr(args, "omega_eV",    None) is not None: c2["omega_eV"] = args.omega_eV
    if getattr(args, "substrate",   None): sub["material"]  = args.substrate
    if getattr(args, "jobs", None) is not None: c2["jobs"] = int(args.jobs)
    if getattr(args, "verbose_level", None) is not None:
        c2["verbosity_output"] = int(args.verbose_level)
    if getattr(args, "twist_range", None):
        start, stop, step = args.twist_range
        sub["type"] = "bilayer"
        sub["twist_range"] = [start, stop, step]
    if getattr(args, "synthetic_tilt", False):
        c2["synthetic_tilt"] = True
    if getattr(args, "synthetic_tilt_mode", None):
        c2["synthetic_tilt_mode"] = args.synthetic_tilt_mode
    if getattr(args, "synthetic_tilt_range", None):
        start, stop = float(args.synthetic_tilt_range[0]), float(args.synthetic_tilt_range[1])
        c2.setdefault("tilt", {})["angles_deg"] = {"start": start, "stop": stop}
        if getattr(args, "synthetic_tilt_step", None) is not None:
            c2["tilt"]["angles_deg"]["step"] = float(args.synthetic_tilt_step)
        elif getattr(args, "synthetic_tilt_points", None) is not None:
            c2["tilt"]["angles_deg"]["num"] = int(args.synthetic_tilt_points)
    elif getattr(args, "synthetic_tilt_points", None) is not None:
        c2["signed_tilt_points"] = int(args.synthetic_tilt_points)


def main():
    ap = _build_parser()
    args = ap.parse_args()

    if args.init_config:
        wf_outver = _resolve_workflow_outver(args, cfg=None)
        write_template(args.init_config, wf_outver)
        print(f"[OK] wrote config template: {args.init_config}")
        return

    if args.init_pp_config:
        pp_outver = int(args.verbose_level) if args.verbose_level is not None else 1
        write_pp_template(args.init_pp_config, pp_outver)
        print(f"[OK] wrote post-processing config template: {args.init_pp_config}")
        return

    if args.pp:
        cfg = load_yaml(args.pp)
        if args.jobs is not None:
            cfg.setdefault("chi2", {})["jobs"] = int(args.jobs)
        if args.verbose_level is not None:
            cfg.setdefault("chi2", {})["verbosity_output"] = int(args.verbose_level)
        run_chi2(cfg, replot_only=False)
        return

    if args.cmd == "util":
        if args.ucmd == "remove-dupl": run_remove_dupl(args)
        elif args.ucmd == "symdet":    run_symdet(args)
        else: ap.error("util: specify remove-dupl or symdet")
        return

    if args.cmd == "analysis":
        if args.acmd == "casida-descriptors":
            from .analysis.casida import run_casida_descriptors

            labels = args.labels if args.labels else None
            paths = run_casida_descriptors(
                args.folders,
                labels=labels,
                outdir=args.outdir,
                top_n=int(args.top_n),
                composition_threshold=float(args.composition_threshold),
                f_thresh=float(args.f_thresh),
                rank_by=str(args.rank_by),
                omega_eV=float(args.omega_eV),
                gamma_eV=float(args.gamma_eV),
                sigma_eV=float(args.sigma_eV),
                make_plots=not bool(args.no_plots),
                dpi=int(args.dpi),
            )
            print(f"[OK] Casida descriptor tables -> {args.outdir}")
            for key, value in paths.items():
                if key == "plots":
                    for path in value:
                        print(f"  plot: {path}")
                else:
                    print(f"  {key}: {value}")
            return
        if args.acmd == "channel-tilt":
            from .analysis.tilt_plots import run_channel_tilt_from_config, run_channel_tilt_plot

            if bool(args.from_config):
                cfgs = [load_yaml(path) for path in args.summary_csv]
                labels = args.labels if args.labels else None
                paths = run_channel_tilt_from_config(
                    cfgs,
                    labels=labels,
                    outdir=args.outdir,
                    channels=args.channels,
                    n_phi=args.n_phi,
                    interpolate=str(args.interpolate),
                    interpolation_points=int(args.interpolation_points),
                    title=args.title,
                    make_plots=not bool(args.no_plots),
                    dpi=int(args.dpi),
                )
            else:
                paths = run_channel_tilt_plot(
                    args.summary_csv,
                    outdir=args.outdir,
                    channels=args.channels,
                    theta_is_polar=not bool(args.theta_is_tilt),
                    interpolate=str(args.interpolate),
                    interpolation_points=int(args.interpolation_points),
                    title=args.title,
                    make_plots=not bool(args.no_plots),
                    dpi=int(args.dpi),
                )
            print(f"[OK] channel-vs-tilt analysis -> {args.outdir}")
            for key, value in paths.items():
                if key == "plots":
                    for path in value:
                        print(f"  plot: {path}")
                elif key == "run_dirs":
                    for path in value:
                        print(f"  run: {path}")
                else:
                    print(f"  {key}: {value}")
            return
        if args.acmd == "substrate-sensitivity":
            from .analysis.sensitivity import run_substrate_sensitivity

            cfg = load_yaml(args.config)
            paths = run_substrate_sensitivity(
                cfg,
                outdir=args.outdir,
                factors=args.factors,
                channels=args.channels,
                n_phi=args.n_phi,
                disable_pipeline_plots=not bool(args.keep_pipeline_plots),
                make_plot=not bool(args.no_summary_plot),
                dpi=int(args.dpi),
            )
            print(f"[OK] substrate sensitivity analysis -> {args.outdir}")
            for key, value in paths.items():
                if key == "run_dirs":
                    for path in value:
                        print(f"  run: {path}")
                else:
                    print(f"  {key}: {value}")
            return
        ap.error("analysis: specify casida-descriptors, channel-tilt, or substrate-sensitivity")

    cfg_path = _resolve_config(args)
    if not cfg_path:
        ap.error("Provide a config via --build-wf or positional arg.")

    cfg = load_yaml(cfg_path)

    if args.build_workflow:
        wf_outver = _resolve_workflow_outver(args, cfg=cfg)
        for k, v in build_workflows(cfg, outver=wf_outver).items():
            print(f"{k}: {v}")
        return

    if args.cmd == "gaussian":
        if args.gcmd == "pp":   run_gaussian_pp(cfg)
        elif args.gcmd == "plot": run_gaussian_plot(cfg)
        else: ap.error("gaussian: use pp or plot")
        return

    if args.cmd == "octopus":
        if args.ocmd == "pp":   run_octopus_pp(cfg)
        elif args.ocmd == "plot": run_octopus_plot(cfg)
        else: ap.error("octopus: use pp or plot")
        return

    if args.cmd == "chi2":
        if args.ccmd in ("run", "plot"):
            _apply_chi2_overrides(cfg, args)
            run_chi2(cfg, replot_only=(args.ccmd == "plot"))
        else:
            ap.error("chi2: use run or plot")
        return

    ap.error("No action selected.")


if __name__ == "__main__":
    main()
