# Post-processing YAML templates

Ordered from simplest to most advanced:

1. `01_pp_basic_bilayer.yaml`
   - Minimal chi2 run from existing molecular descriptors
   - Bilayer preset substrate, no SOS
2. `02_pp_sos_bilayer_pointgroup.yaml`
   - Adds SOS, filters, theta/twist scans, explicit point-group control
3. `03_pp_multilayer_pointgroups.yaml`
   - Multilayer stack with per-layer material/symmetry/twist
4. `04_pp_from_dft_substrate.yaml`
   - Substrate chi2/chi3 read from external DFT SOS bundle (`from_dft`)

Run with:

```bash
python main.py --pp yaml_templates/01_pp_basic_bilayer.yaml
python main.py --pp yaml_templates/02_pp_sos_bilayer_pointgroup.yaml -j 8 -V 1
```

Notes:
- Enable only one source between `gaussian.enabled` and `octopus.enabled`.
- `verbosity_output` in YAML controls output detail (`1/2/3`).
- CLI `-j` overrides YAML `chi2.jobs`.
