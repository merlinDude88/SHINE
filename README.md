# shine

**shine** (**SHG Hybrid Interface screeNing Engine**) is a Python package for
high-throughput screening of hybrid organic/2D-material interfaces for
second-harmonic generation (SHG). It automates the full pipeline from
combinatorial generation of functionalized molecular adsorbates, through
DFT/TDDFT execution on two interchangeable backends (Gaussian16 or Octopus
with the implicit LayerPCM dielectric-screening model), to evaluation of a
physics-informed, descriptor-based model for the effective interfacial
second-order susceptibility $\chi^{(2)}_{\rm eff}$.

## Installation

```bash
git clone <repository-url> shine
cd shine
pip install -e .
```

This installs two console scripts, `shine` (main CLI) and `shine-status`
(live job-status monitor), plus the importable `shine` package.

## Quick start

```bash
# Write a workflow config template (structure generation + DFT backends).
shine --wf-cfg cfg.yml -W 2

# Write a post-processing / chi2 config template.
shine --pp-cfg pp.yml -V 2

# Build structure/DFT workflow folders from a workflow config.
shine --build-wf cfg.yml

# Post-process finished DFT calculations.
shine gaussian pp cfg.yml
shine gaussian plot cfg.yml
shine octopus pp cfg.yml
shine octopus plot cfg.yml

# Export optimized Gaussian geometries with SHINE recentering/alignment.
python -m shine.backends.gaussian.postprocess \
  --root wf_gaussian_core_frozen \
  --extract-xyz optimized_geometries/core_frozen \
  --extract-all \
  --extract-geometry-source auto \
  --extract-orientation-block input \
  --extract-align shine \
  --extract-align-atoms 1-20

# Run the chi2 SHG model end to end.
shine chi2 run pp.yml

# Replot from an existing chi2_summary.csv.
shine chi2 plot pp.yml

# Reusable analysis utilities.
shine analysis casida-descriptors calc1/ calc2/ --labels SA-F4 LA-F4 --outdir tddft_analysis
shine analysis channel-tilt chi2_results/chi2_summary.csv --interpolate cubic
shine analysis channel-tilt pp.yml --from-config --labels D3d --interpolate cubic
shine analysis substrate-sensitivity pp.yml --factors 0.5 1.0 2.0 --outdir robustness

# Standalone utilities.
shine util remove-dupl --src new/ --ref ref/ --ext .xyz --recursive --dry-run
shine util symdet structure.xyz --tol 0.20 --print-ops

# Live job-status monitor.
shine-status --watch 10
```

If you prefer not to install the package, every command above also works as
`python -m shine.main ...` from the repository root.

## Package layout

```text
shine/
|-- main.py            CLI entry point (console script: shine)
|-- status.py           Live job-status monitor (console script: shine-status)
|-- core/               YAML config loading and workflow orchestration
|-- generation/         Adsorbate enumeration, geometry alignment, symmetry detection
|-- backends/
|   |-- gaussian/       Gaussian16 workflow generation, post-processing, plotting
|   `-- octopus/        Octopus + LayerPCM workflow generation, post-processing, plotting
|-- chi2/               Descriptor harmonization, tensor algebra, substrate models,
|                       chi2_eff pipeline orchestration, SHG plotting
|-- analysis/           Reusable Casida, tilt-scan, and substrate-sensitivity tools
|-- database/           ndjson seed database
`-- utils/              Small standalone helpers (duplicate-structure removal)

yaml_templates/         Workflow and post-processing YAML examples
  gaussian/             Gaussian16 optimization/TDDFT templates
  octopus/              Octopus/LayerPCM and chi2 post-processing templates
examples/                Example DFT runs and reference structures
tests/                  Automated pytest suite
docs/                   Manual (LaTeX) and legacy documentation
```

## Workflow organization

SHINE separates the repository/package code from the workflow folders it
generates for calculations:

```text
cfg.yml                 Workflow-build config: generation + Gaussian/Octopus setup
pp.yml                  Post-processing config: descriptor loading + chi2 model
structures/             Generated or copied parent/substituted XYZ structures
wf_gaussian/            Gaussian workflow root, if gaussian.enabled=true
|-- workflow_config.yaml
|-- submit_array.sh
`-- <molecule>/stage_*/  Gaussian input, logs, and checkpoint files
wf_octopus/             Octopus/LayerPCM workflow root, if octopus.enabled=true
|-- cfg_.yml
|-- run_array.slurm
`-- <molecule>/tilt_*/  Octopus input, static, casida, and output files
chi2_results/           chi2_summary.csv, seed database output, and plots/
```

The package code lives under `shine/`; generated workflows should live in
user-selected working directories such as `wf_gaussian/`, `wf_octopus/`, and
`chi2_results/`. The `examples/` directory contains reference inputs and small
completed workflow snippets for testing and documentation, not files imported
by the installed package at runtime.

## Generation and screening filters

`generation.enumerate` (invoked automatically by `shine --build-wf`) supports
several filters, all controllable from the `generation:` block of a workflow
YAML config:

- `sites: [3, 7, 11]` — restrict substitution to specific 1-based site
  indices (as ordered by site detection); default `all` uses every detected
  aromatic C-H site.
- `min_dipole_D: 0.5` — discard structures with permanent dipole magnitude
  below this threshold (Debye).
- `symmetry_filter: true` (+ `symmetry_tol: 0.2`) — discard structures whose
  final 3D geometry has an inversion center (point groups Ci, C2h, S2n,
  D_nd, D_nh, ...): the first hyperpolarizability vanishes identically by
  symmetry for these, so they are not useful SHG screening candidates.
- `max_structures: 500` — hard cap on the number of candidates generated.
- `top_n` / `save_only_top` — keep only the top-N structures by dipole
  magnitude.

These can also be passed directly to `python -m shine.generation.enumerate`
via `--sites`, `--min-dipole-D`, `--symmetry-filter`, `--symmetry-tol`, and
`--max-structures`.

## Configuration templates

Workflow templates:

```bash
shine --wf-cfg cfg.yml -W 1   # compact
shine --wf-cfg cfg.yml -W 2   # annotated
shine --wf-cfg cfg.yml -W 3   # advanced notes
```

Post-processing templates:

```bash
shine --pp-cfg pp.yml -V 1
shine --pp-cfg pp.yml -V 2
shine --pp-cfg pp.yml -V 3
```

Ready-made post-processing examples are available in `yaml_templates/octopus/`:

- `octopus/01_pp_basic_bilayer.yaml`
- `octopus/02_pp_sos_bilayer_pointgroup.yaml`
- `octopus/03_pp_multilayer_pointgroups.yaml`
- `octopus/04_pp_from_dft_substrate.yaml`

Gaussian16 workflow-generation templates are available in
`yaml_templates/gaussian/`:

- `gaussian/01_gaussian_core_frozen_relaxation.yml`
- `gaussian/02_gaussian_full_relaxation.yml`

`gaussian`/`octopus` blocks in a post-processing YAML (`pp.yml`) can point
`workflow_root` at a folder of already-completed DFT jobs (no `--build-wf`
step required) to read descriptors directly. Enable only one of `gaussian`
or `octopus` at a time; `static_dir`/`casida_dir` under `octopus` are only
needed when `chi2.use_sos: true`. Set `chi2.include_efish: false` when a
system should exclude the EFISH term, for example a nominally non-dipolar
pristine molecule whose raw geometry gives a small numerical dipole.
Gaussian workflow generation also supports constrained pre-relaxations through
`gaussian.optimization.freeze_atoms` and raw `modredundant` lines, which are
written to the `stage_opt` input as Gaussian `Opt=ModRedundant` constraints.
When `gaussian.postprocess.extract_xyz` is set, the generated Gaussian workflow
also includes `postprocess_completed_opt.sh/.py`; with
`gaussian.postprocess.auto_after_opt: true`, each successful optimization runs
`formchk` and immediately exports the optimized XYZ using the same `.fchk`-first
and deterministic alignment settings used by `shine gaussian pp`.
For already completed workflows, set `gaussian.postprocess.formchk: true` or
pass `--formchk` to the Gaussian postprocessor to create missing/stale `.fchk`
files before XYZ extraction.

For substrate responses from other codes, set
`chi2.substrate.type: external_data` and select the file/code convention with
`format`, for example `format: wannier90_shg`. SHINE can read either an
external SOS `.npz` bundle or direct Wannier90-style SHG tables named
`wannier90-shg_abc.dat`. For these `.dat` files, only the first three columns
are read: photon energy in eV, `Re[chi2_abc]` in pm/V, and `Im[chi2_abc]` in
pm/V. The complex substrate tensor is interpolated at `chi2.omega_eV` and
replaces the parametric point-group substrate chi2. Direct SHG tables do not
contain chi3; provide `chi3_*` fallback components or set
`include_efish: false` if EFISH should not be evaluated. The older
`type: from_dft` and `code:` keys are still accepted as compatibility aliases.

## Reusable analysis utilities

The `shine analysis` subcommands collect the general post-processing tools
that are useful beyond a single paper:

- `shine analysis casida-descriptors`: reads Octopus `casida/` and, when
  available, `static/ks_me_multipoles.{1,2,3}`. It writes Casida state
  tables, compact dominant-state descriptors, broadened absorption spectra,
  and SOS-pair contribution tables/heatmaps for the molecular beta
  reconstruction.
- `shine analysis channel-tilt`: reads one or more `chi2_summary.csv` files,
  or reruns YAML configs with `--from-config`, and writes channel-resolved
  max-SHG-vs-tilt CSVs/plots. CSV mode maximizes over rows available at the
  same molecule, tilt, and channel; `--from-config` mode computes the true
  maximum over azimuth from the in-memory `chi2_eff` tensors.
- `shine analysis substrate-sensitivity`: reruns the chi2 model while scaling
  all numeric `chi2_*` and `chi3_*` substrate parameters by selected factors,
  then writes channel-resolved and endpoint robustness summaries.

## Testing

```bash
pip install -e ".[dev]"
pytest tests/
```

## Dependencies

```bash
pip install numpy scipy pandas matplotlib pyyaml tqdm rdkit
```

External codes are needed only for the corresponding workflow stage:

- Gaussian 16 for Gaussian workflows.
- Octopus for Octopus/LayerPCM workflows.
- `pymatgen` (optional) for point-group detection in `shine.generation.symmetry`;
  falls back to an internal detector if unavailable.
- Open Babel (optional) for XYZ bond perception during structure generation.

## Documentation

The full theoretical background (the $\chi^{(2)}_{\rm eff}$ model, descriptor
definitions, and validation suite) is in `docs/Manual_v2_5.tex`. The README is
the authoritative quick reference for the current SHINE v3 package layout and
console commands.

## License

MIT (see `LICENSE`).
