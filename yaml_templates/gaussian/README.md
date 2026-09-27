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

When `gaussian.postprocess.extract_xyz` and `auto_after_opt: true` are set,
`shine --build-wf` also writes `postprocess_completed_opt.sh/.py` into the
Gaussian workflow root. Each successful `stage_opt/run.slurm` then runs:

```text
Gaussian -> formchk -> optimized XYZ extraction
```

The generated helper uses `.fchk` geometries first, falls back to Gaussian log
coordinates, and applies the alignment options from the YAML file. On an HPC
cluster, make SHINE importable before submitting, for example:

```bash
export SHINE_ROOT=/path/to/SHINE
```

You can still re-run the same extraction manually for the whole workflow:

```bash
python -m shine.backends.gaussian.postprocess \
  --root wf_gaussian_core_frozen \
  --formchk \
  --extract-xyz optimized_geometries/core_frozen \
  --extract-all \
  --extract-geometry-source auto \
  --extract-orientation-block input \
  --extract-align shine \
  --extract-align-atoms 1-20
```

`--formchk` is useful for workflows prepared before the automatic hook existed:
it creates missing/stale `.fchk` files from existing `.chk` files before XYZ
export.
