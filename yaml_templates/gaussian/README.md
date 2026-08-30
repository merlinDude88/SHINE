# Gaussian YAML templates

These templates prepare Gaussian16 workflow folders from existing XYZ
structures. They are intended for geometry pre-relaxation and TDDFT preparation
before Octopus/LayerPCM and chi2 post-processing.

## Templates

1. `01_gaussian_core_frozen_relaxation.yml`
   - Recommended first relaxation for planar adsorbate seeds.
   - Optimizes substituents and terminal groups while freezing atoms `1-20`.
   - Uses Gaussian ModRedundant Cartesian constraints (`X i F`).
2. `02_gaussian_full_relaxation.yml`
   - Optional control relaxation with no frozen atoms.

## Usage

From a project working directory containing a `structures/` folder:

```bash
shine --build-wf yaml_templates/gaussian/01_gaussian_core_frozen_relaxation.yml
```

or call the backend directly:

```bash
python -m shine.backends.gaussian.generate \
  --inp structures \
  --config yaml_templates/gaussian/01_gaussian_core_frozen_relaxation.yml
```

For an HPC cluster, edit the `slurm:` block and the Gaussian executable/module
setup. The templates use `slurm.chdir: submit_dir`, so generated `run.slurm`
files remain portable when the workflow folder is copied to the cluster and
submitted through `submit_all.sh`.
