# Octopus and chi2 YAML templates

These templates cover Octopus/LayerPCM workflows and chi2/SHG
post-processing from completed Octopus descriptors.

## Post-processing templates

1. `01_pp_basic_bilayer.yaml`
   - Minimal chi2 run from existing molecular descriptors.
   - Bilayer preset substrate, no SOS.
2. `02_pp_sos_bilayer_pointgroup.yaml`
   - Adds SOS molecular beta, filters, theta/twist scans, and point-group
     controls.
3. `03_pp_multilayer_pointgroups.yaml`
   - Multilayer substrate with per-layer material, symmetry, and twist.
4. `04_pp_from_dft_substrate.yaml`
   - Substrate chi2/chi3 read from external SOS bundles or Wannier90 SHG
     tables.

## Workflow examples

- `cfg.yml`, `wf_cfg.yml`, and `cfg_test.yml` are full/integrated workflow
  examples.
- `cfg_rotX.yml` is a tilt-scan workflow example.
- `pp_test.yaml` and `pp_test_.yaml` are local historical post-processing
  tests retained as editable examples.

## Usage

```bash
shine --pp yaml_templates/octopus/01_pp_basic_bilayer.yaml
shine --pp yaml_templates/octopus/02_pp_sos_bilayer_pointgroup.yaml -j 8 -V 1
shine --build-wf yaml_templates/octopus/cfg_rotX.yml
```
