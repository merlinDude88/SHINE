# SHINE YAML templates

The examples are grouped by the calculation backend they primarily prepare or
post-process.

## Gaussian templates

Use `gaussian/` for Gaussian16 geometry optimizations, TDDFT jobs, and cluster
submission settings. These templates are cluster-independent; edit the `slurm:`
block for the target HPC environment.

1. `gaussian/01_gaussian_core_frozen_relaxation.yml`
   - Geometry optimization with a frozen aromatic core through Gaussian
     ModRedundant Cartesian constraints.
   - Useful for planar adsorbate seeds before Octopus/LayerPCM calculations.
2. `gaussian/02_gaussian_full_relaxation.yml`
   - Control optimization with no frozen atoms.

Run with:

```bash
shine --build-wf yaml_templates/gaussian/01_gaussian_core_frozen_relaxation.yml
```

or call the Gaussian backend directly:

```bash
python -m shine.backends.gaussian.generate \
  --inp structures \
  --config yaml_templates/gaussian/01_gaussian_core_frozen_relaxation.yml
```

Edit the `slurm:` block to adapt partition, account, walltime, CPUs, module
commands, and scratch setup to the cluster where Gaussian will run.

## Octopus and chi2 templates

Use `octopus/` for Octopus/LayerPCM workflows and chi2/SHG post-processing:

1. `octopus/01_pp_basic_bilayer.yaml`
   - Minimal chi2 run from existing molecular descriptors.
   - Bilayer preset substrate, no SOS.
2. `octopus/02_pp_sos_bilayer_pointgroup.yaml`
   - Adds SOS, filters, theta/twist scans, and explicit point-group control.
3. `octopus/03_pp_multilayer_pointgroups.yaml`
   - Multilayer stack with per-layer material, symmetry, and twist.
4. `octopus/04_pp_from_dft_substrate.yaml`
   - Substrate chi2/chi3 read from external SOS bundles or direct Wannier90 SHG
     tables.

Run with:

```bash
shine --pp yaml_templates/octopus/01_pp_basic_bilayer.yaml
shine --pp yaml_templates/octopus/02_pp_sos_bilayer_pointgroup.yaml -j 8 -V 1
```

Notes:
- Enable only one source between `gaussian.enabled` and `octopus.enabled` in
  post-processing YAML files.
- `verbosity_output` in YAML controls output detail (`1/2/3`).
- CLI `-j` overrides YAML `chi2.jobs`.
