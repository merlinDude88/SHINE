# NOA_v2_3_pkg

Integrated DFT screening workflow and chi2 SHG post-processing package for the
A8 NOA project.

The package combines:

1. Structure generation and optional geometry alignment.
2. Gaussian 16 and Octopus/LayerPCM workflow generation.
3. Gaussian and Octopus post-processing into descriptor tables.
4. chi2 SHG model evaluation, replotting, and compact diagnostic figures.

The full theoretical background is in `Manual.tex`. The compiled PDFs in this
folder are snapshots; rebuild them from `Manual.tex` when a TeX compiler is
available.

## Quick Start

Run commands from the package root:

```bash
cd NOA_v2_3_pkg

# Create a workflow config.
python main.py --init-config cfg.yml -W 2

# Create a post-processing-only config.
python main.py --init-pp-config pp.yml -V 2

# Build structure/DFT workflow folders from a workflow config.
python main.py --build-workflow cfg.yml

# Post-process finished DFT calculations.
python main.py gaussian pp cfg.yml
python main.py gaussian plot cfg.yml
python main.py octopus pp cfg.yml
python main.py octopus plot cfg.yml

# Run the chi2 SHG model.
python main.py chi2 run pp.yml
python main.py --pp pp.yml

# Replot from an existing chi2_summary.csv.
python main.py chi2 plot pp.yml
```

Useful overrides:

```bash
python main.py chi2 run pp.yml --substrate WSe2 --omega-eV 1.55
python main.py chi2 run pp.yml --twist-range 0 60 5
python main.py chi2 run pp.yml --tddft-csv tddft.csv
python main.py chi2 run pp.yml -j 4 -V 1
```

Standalone utilities and job monitoring:

```bash
# Remove duplicate XYZ structures (compare --src against --ref)
python main.py util remove-dupl --src new/ --ref ref/ --ext .xyz --recursive --dry-run
python main.py util remove-dupl --src new/ --ref ref/ --delete

# Point-group detection
python main.py util symdet structure.xyz --tol 0.20 --print-ops

# Live job-status monitor for generated DFT workflow folders
python status.py --watch 10
```

## Package Layout

```text
NOA_v2_3_pkg/
|-- main.py                  Main CLI entry point
|-- status.py                Live job-status monitor for DFT workflow folders
|-- core/                    Config loading and workflow orchestration
|-- vendor/                  Gaussian, Octopus, and preprocessing CLIs
|-- preprocessing/           Geometry alignment
|-- chi2/                    chi2 tensor and SHG plotting model
|-- utils/                   database.py (seed ndjson database), remove_dupl.py, symdet.py
|-- yaml_templates/          Workflow and post-processing YAML examples
|-- tests/                   Small molecules and package test material
`-- documentation/           README, LaTeX manual, PDFs, reports/slides
```

`gaussian`/`octopus` blocks in a post-processing YAML (`pp.yml`) can point
`workflow_root` at a folder of already-completed DFT jobs (no
`--build-workflow` step required) to read descriptors directly; see the
numbered examples in `yaml_templates/`. Enable only one of `gaussian` or
`octopus` at a time; `static_dir`/`casida_dir` under `octopus` are only
needed when `chi2.use_sos: true`.

## Configuration Templates

Workflow templates:

```bash
python main.py --init-config cfg.yml -W 1   # compact
python main.py --init-config cfg.yml -W 2   # annotated
python main.py --init-config cfg.yml -W 3   # advanced notes
```

Post-processing templates:

```bash
python main.py --init-pp-config pp.yml -V 1
python main.py --init-pp-config pp.yml -V 2
python main.py --init-pp-config pp.yml -V 3
```

Ready-made post-processing examples are also available in `yaml_templates/`:

- `01_pp_basic_bilayer.yaml`
- `02_pp_sos_bilayer_pointgroup.yaml`
- `03_pp_multilayer_pointgroups.yaml`
- `04_pp_from_dft_substrate.yaml`

## Common Workflows

Build DFT input folders:

```bash
python main.py --build-workflow cfg.yml
```

Post-process DFT outputs:

```bash
python main.py gaussian pp cfg.yml
python main.py octopus pp cfg.yml
```

Run chi2 after descriptors are available:

```bash
python main.py chi2 run pp.yml
```

Replot only, using an existing `chi2.outdir/chi2_summary.csv`:

```bash
python main.py chi2 plot pp.yml
```

## Fast Scratch Post-Processing

The scratch-level folder next to this package,
`../test/`, is intended for quick post-processing outputs and helper scripts.
It already contains an example `chi2_summary.csv` and generated plot folders.

Recommended convention:

```text
../test/
|-- chi2_summary.csv
|-- summaries/
|-- scatter/
|-- violin/
|-- shg_polar/
|-- chi_sub/
|-- scripts/
`-- templates/
```

Use this area for fast checks that should not mutate production DFT workflow
folders.

## Dependencies

Python dependencies:

```bash
pip install numpy scipy pandas matplotlib pyyaml tqdm rdkit
```

External codes are needed only for the corresponding workflow stages:

- Gaussian 16 for Gaussian workflows.
- Octopus for Octopus/LayerPCM workflows.
- Open Babel is optional but useful for XYZ bond perception.
