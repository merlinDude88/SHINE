# Changelog

Version numbers here correspond to the delivered `SHINE-repo_vX` archives.

## v4.0 (in progress, branch `release/v4.0`)

- **New: EFISH v2** (`shine/chi2/efish.py`, `chi2.efish.model`).
  `charge_transfer`: a ground-state charge transfer Delta_q per molecule gives a
  charge sheet sigma = N_s Delta_q e and a static field in the substrate,
  <E_z> = -f sigma / (eps0 eps_perp) with f = 1/2 (countercharge spread through
  the layer, default), 1 (at the far side) or 0 (at the near surface).
  chi2_EFISH = K chi3_ijkz E_z with K = 3 (Boyd convention, configurable).
  SI units only; needs `substrate.chi3_sheet_scale_m3_per_V2`. Delta_q from
  YAML (scalar or per molecule) or a descriptor column `delta_q`.
  The legacy dipole term (F = N_s mu / eps) is kept as `legacy_dipole`, in model
  units only. A uniform neutral dipole layer has no q = 0 field, so the
  legacy term has no physical counterpart.
- **Changed default: EFISH is off** unless `chi2.efish.model` or
  `include_efish: true` is given. To reproduce published runs add
  `include_efish: true` (with the v3.6 legacy switches).
- **Fixed: plots ignored `include_efish: false`.** Polar plots that recompute
  tensors (theta scans, random-Euler orientation averages) always included
  the legacy EFISH term. The EFISH model now travels with each row
  (`efish_model`), so plots and run agree.
- **New: ensemble averaging** (`shine/chi2/ensemble.py`, `chi2.ensemble`):
  `single`, `domains` (z-preserving substrate group: C3v for D3h/D3d/C3v,
  C6v for D6h/C6v), `random_azimuth`, plus Gaussian tilt/roll disorder
  (Gauss-Hermite), coherent or incoherent. Writes
  `chi2_ensemble_summary.csv` (I_max, I_min, mean, contrast, phi at max per
  channel) and `chi2_ensemble_patterns.npz`. Verified: random azimuth removes
  the in-plane molecule/substrate cross term on D3h; epitaxial domains keep it.
- **New: substrate dressing of the molecular excitation** (`shine/chi2/dressing.py`,
  `chi2.dressing.level` 0-3), progressive models for stronger molecule/substrate
  interaction. The dominant transition E0 is shifted to E0 + Delta E (complex),
  and beta is rescaled by the two-level dispersion ratio D(E',w)/D(E0,w); the
  shift depends on the molecular orientation and is applied in run, plots and
  ensembles alike.
  1 `static_image`: static image (reaction-field) energy of the permanent
    dipoles, U(mu_g + dmu) - U(mu_g).
  2 `dynamic_image`: plus the quasi-static Chance-Prock-Silbey self-energy of
    the transition dipole, -mu_ge.G(E0).mu_ge (shift and energy-transfer width),
    with eps(omega) static, tabulated or Lorentz-oscillator.
  3 `hybridization`: plus a wide-band Newns-Anderson term Lambda - i Gamma/2
    per molecule (from the explicit interface calculation).
  Image Green function for a uniaxial half-space or slab (LayerPCM-like eps_par,
  eps_perp, thickness). Per-row diagnostics `dress_shift_eV`, `dress_width_eV`,
  `dress_factor_abs` and an applicability flag (valid / caution / outside from
  the relative shift, the width and Delta_q). Replot rebuilds the dressing.
- **Fixed: Octopus Sternheimer import index order.** Octopus prints beta(w, w, -2w)
  with the 2w output on the last index; the importer now returns beta[out, in, in].
  Verified against RT-TDDFT field scans (all channels within 0.1-3 % at weak field).
  Only dynamic tensors were affected (the static tensor is Kleinman symmetric).
- Docs: corrected the mirror-plane convention of the D3h/C3v presets (mirrors
  normal to x, chi_yyy nonzero).
- Tests: `tests/test_v40_efish_ensemble.py` (16 tests).

## v3.6 (branch `release/v3.6`)

- **Fixed: incomplete sum-over-states expression for beta.** All SOS paths
  (`chi2_model._try_load_sos_beta`, `tensor.beta_sos_casida`,
  `tensor.compare_sos_vs_twolevel`) evaluated only the first Orr-Ward term
  (output index on the left), symmetrised over the two input indices. The
  complete expression sums over the six permutations of (i,-2w), (j,w), (k,w).
  New shared function `tensor.orr_ward_shg()` implements it (Taylor convention;
  static limit fully permutation symmetric; two-level limit
  6|mu|^2 dmu E^2/((E^2-w^2)(E^2-4w^2))). Effect on the published F4/F6 data:
  overall factor ~6, and for SA-F6 also a different tensor shape (overlap 0.78).
  The old assembly stays available as `chi2.sos_expression: legacy_single_term`
  to reproduce published numbers; the default is `full`.
- Tests: `tests/test_sos_orr_ward.py` (two-level limit at several frequencies,
  Kleinman symmetry at w=0, equality with the permutation sum, legacy
  reproduction, input validation).
- **New: external beta import** (`shine/chi2/beta_import.py`, `chi2.beta_source:
  external`, `chi2.beta_external`). Readers for Gaussian 16 CPKS logs (static
  and `Beta(-w;w,0)` blocks; `Polar=DCSHG` deliberately refused until its index
  layout is checked), Octopus Sternheimer `em_resp/freq_*/beta`, finite-field
  npz (`beta_au`) and generic npz/npy. Per-molecule paths (exact, glob or
  `{mol_id}` pattern; ambiguous globs are errors), optional frame rotation.
  **Sign:** Gaussian's printed beta has the opposite overall sign to the density
  dipole (field-sign convention); the reader multiplies by -1 by default
  (checked: overlap +0.999 with Octopus finite field for SA-F4 after the flip).
  Octopus Sternheimer and finite-field betas are used as printed.
- **New: `shine.units`** (beta in a.u./esu/SI/Ang^5/(e*Ang)^3 eV^-2, coverage
  units, sheet vs bulk chi2, dipole-layer sheet chi2 = N_s beta / eps0).
- **New: unit modes** `chi2.units: auto | si_sheet | model_legacy`.
  `si_sheet` gives absolute sheet susceptibilities (m^2/V) for molecule and
  substrate; it requires an absolute substrate (`substrate.sheet_scale_m2_per_V`
  for presets, `substrate.cell_height_ang` for Wannier90 pm/V tables) and refuses
  the legacy EFISH and CT terms, which are only defined in model units. `auto`
  picks `si_sheet` when the substrate is absolute and otherwise falls back to
  `model_legacy` with a warning.
- **Fixed (C1): N_s precedence.** `chi2.N_s` (or `chi2.coverage: {value, unit}`,
  scalar or per molecule) now overrides the descriptor column; the descriptor
  loader no longer injects N_s = 1. Missing coverage is an error in `si_sheet`
  and the legacy default 1 Ang^-2 (with a warning) in `model_legacy`. The
  effective N_s per molecule is written to the run settings.
- **Fixed (C2/C3): beta assignment per molecule.** SOS and external betas are
  injected only into the rows of their own molecule. A single Casida directory
  with several molecules is rejected unless `octopus.casida_mol_id` is set;
  `octopus.casida_dirs` assigns Casida data per molecule. Molecule IDs are
  canonical (basename without structure-file extension).
- **Fixed (C4): complex molecular tensors end to end.** `Im[beta]` is no longer
  dropped (SOS with damping, two-level at finite frequency, external dynamic
  beta). `chi2.beta_phase: real_legacy` restores the old behaviour.
- **Fixed: SOS transition dipoles.** Octopus prints Casida transition dipoles
  with arbitrary signs relative to the eigenvectors; mixing them with mu_bar
  from the eigenvectors randomised the off-diagonal SOS terms. mu_g->n is now
  rebuilt from the same amplitudes (`chi2.sos_tdm_source: amplitudes`, default;
  `printed` = legacy). The run logs the |mu| deviation from the printed values.
- **Fixed (C5): strict external substrate input.** A missing or unreadable
  `external_path` is an error; `substrate.allow_fallback: true` restores the
  preset fallback.
- **Fixed (C6): `chi2 plot` reproduces `chi2 run`.** `run` writes
  `chi2_tensors.npz` (chi2_eff and per-row beta) and `chi2_run_settings.json`
  (effective settings, units, coverage, beta provenance, run ID); `replot`
  plots from them with the same options and refuses physics settings that
  differ from the saved run. Previously the replot recomputed from the CSV with
  the two-level beta and EFISH on.
- **Fixed (C7/C8): run IDs and idempotent database writes.** Each run gets a
  run ID (hash of the effective settings and betas). Database records are keyed
  by (molecule, substrate, omega, run ID, configuration incl. psi and twist);
  re-running replaces records instead of duplicating them. Each record stores
  its own molecule's beta (imaginary part kept separately).
- **Fixed (C9): substrate sensitivity scales the resolved tensors**
  (`substrate.tensor_scale_chi2/chi3`), including preset components that are
  not written in the YAML and external tensors.
- **New: Wannier90 sheet conversion.** `substrate.cell_height_ang` (L_z)
  converts postw90 SHG tables (pm/V for the slab cell) to sheet units,
  chi2_sheet = chi2 x L_z.
- Fixed: plotting with matplotlib >= 3.9 (`matplotlib.cm.get_cmap` removed).
- Tests: `tests/test_v36_units_import.py` (19 tests) including a frozen
  benchmark: with `units: model_legacy`, `beta_phase: real_legacy`,
  `sos_expression: legacy_single_term`, `sos_tdm_source: printed`, v3.6
  reproduces SHINE v3.5 to 1e-12 on SA-F6 Casida data (C3v and D3h, 19 tilts,
  EFISH on), both at tensor level and through `chi2_model.run`.
- Reproducing published numbers: set `units: model_legacy`, `N_s: 1.0`,
  `beta_phase: real_legacy`, `sos_expression: legacy_single_term`,
  `sos_tdm_source: printed`.

## Unreleased

- Added reusable `shine analysis` commands for paper-style post-processing
  without hard-coding paper paths: `casida-descriptors` extracts Casida/TDDFT
  state tables, absorption spectra, KS compositions, and SOS-pair descriptors;
  `channel-tilt` plots channel-resolved max SHG versus tilt from
  `chi2_summary.csv` or reruns YAML configs for true azimuthal maxima;
  `substrate-sensitivity` reruns the chi2 model while scaling all substrate
  `chi2_*`/`chi3_*` components to test trend robustness.
- Added direct external-substrate chi2 input for Wannier90 SHG tables:
  directories containing `wannier90-shg_abc.dat` files are now accepted by
  `chi2.substrate.type=external_data` with `format=wannier90_shg`. SHINE reads
  only the first three columns (photon energy in eV, Re[chi2] in pm/V,
  Im[chi2] in pm/V), interpolates the complex tensor at `chi2.omega_eV`, and
  symmetrizes the last two indices for degenerate SHG input photons. Direct
  chi2 tables can be combined with optional `chi3_*` fallback components for
  EFISH. Legacy `type=from_dft` and `code=` spellings remain accepted aliases.

## v1 — 0.1.0 — initial refactor

- Renamed the package from `workflow_pkg`/`NOA_v2_6_pkg` to `shine` (SHG
  Interface screening ENgine).
- Restructured module layout:
  - `vendor/` (misleadingly named — held original, non-vendored code) split
    into `generation/` (adsorbate enumeration, alignment, symmetry) and
    `backends/{gaussian,octopus}/`.
  - `utils/database.py` moved to its own `database/` subpackage.
  - `tests/` (which held example production runs, not automated tests)
    renamed to `examples/`.
- Added `pyproject.toml`: the package is now `pip install -e .`-able and
  exposes `shine` and `shine-status` console scripts.
- Added a real automated `tests/` suite (previously nonexistent): import
  smoke tests plus physics regression tests (C3v forbids the `pp` SHG
  channel; in-plane channels vanish at the inversion-symmetric bilayer
  twist).
- Removed the internal grant-proposal PDF from `docs/` (does not belong in
  a code repository).
- Verified end to end: fresh install, full test suite, CLI templates,
  structure generation, symmetry detection, and the
  descriptors -> substrate -> seed-database chain, all exercised against
  the real 1071-row example dataset.

## v3 — 0.3.0 — SLURM/config-wiring bug fixes

Found via a systematic sweep: for every YAML key documented in the
annotated templates, traced whether it is actually consumed by code
anywhere in the package (not just declared). This surfaced several real,
previously-silent gaps in the workflow-generation config surface,
distinct from the screening-filter gaps fixed in v2.

Confirmed real bugs, fixed:

- **Octopus backend never emitted `#SBATCH --account`**: `SlurmConfig`
  (Octopus) had no `account` field at all, unlike Gaussian's
  `SlurmSettings`. On HPC systems that require an account/project for
  billing, Octopus-backend job scripts could fail to submit. Added the
  field, wired it from the shared `slurm.account` config key, and added
  the conditional `#SBATCH --account=...` line to both the GS/Casida
  array script and the geometry-optimization array script.
- **`slurm.mem_per_cpu` documented in both backends, implemented in
  neither**: no dataclass field existed in `SlurmSettings` (Gaussian) or
  `SlurmConfig` (Octopus); never written to any `#SBATCH` line in either
  backend. Added the field and the corresponding `#SBATCH --mem-per-cpu=...`
  line to all four SLURM-script generators (Gaussian per-stage script and
  array wrapper; Octopus GS/Casida array and geometry-optimization array).
- **`gaussian.chk_management.{write_fchk,keep_chk,compress_chk}` silently
  ignored**: `workflow.py` forwarded this block into the config it writes,
  but `generate.py`'s `build_cfg()` never read it back out, so checkpoint
  handling always used the hardcoded defaults regardless of what a user
  set. Wired it into `build_cfg()`.
- **`formchk` conversion was dead code**: the helper that actually runs
  `formchk` (`_chk_cleanup_lines`) was placed *after* the
  `if __name__ == "__main__":` guard that calls `main()`, so it was
  never reachable even once wired up above -- calling it raised
  `NameError` at the exact point a real workflow would trigger it,
  i.e. whenever a TD stage with `Density=Current` needed its `.fchk` for
  the excited-state dipole shift. Moved the function before its call
  site. Without this, `beta_eff_single_transition`'s two-level model was
  silently falling back to its less-accurate `|mu_ge|` proxy for
  $\Delta\mu_{eg}$ in every Gaussian-backend run, since the `.fchk` file
  needed for the real value was never produced.
- **Gaussian's array wrapper read a nonexistent `cfg.slurm.time`
  attribute** (the real field is `time_limit`): `getattr(cfg.slurm,
  "time", None)` always returned `None`, so the array wrapper's job time
  limit silently ignored the user's `slurm.time`/`time_limit` setting and
  used a hardcoded 1-hour fallback instead. Fixed to read `time_limit`.
- **`chi2.tilt_scan.{angles_deg,phi_deg}` documented; code read
  `chi2.tilt.angles_deg`**: only affects the `synthetic_tilt` diagnostic
  shortcut (real DFT-driven tilt scans are unaffected, since those come
  from actual descriptor rows). Made the code accept `tilt_scan` as the
  primary key, falling back to the legacy `tilt` name.

Documentation-only correction (not a functional bug): `output_matrix_elements`
is unconditionally hardcoded on in the Octopus GS input (deliberately --
it is cheap and required for the SOS beta reconstruction, so always-on is
the safer default) but was documented as a toggle. Comments corrected to
say so rather than changing the — already correct — always-on behavior.

Also made `octopus/generate.py` accept `radius_ang`/`spacing_ang` as
bare-numeric-Angstrom aliases for `radius`/`spacing` directly, in addition
to the pre-formatted Octopus expression strings it already accepted. This
is defensive, not a required fix: `workflow.py`'s `build_octopus()`
already translates `gs.radius_ang`/`gs.spacing_ang` correctly before
calling this script, so the documented, supported `shine --build-wf` path
was never affected. It only matters if `octopus/generate.py` is invoked
directly with a config using those key names.

10 new regression tests (`tests/test_slurm_and_config_wiring.py`) lock in
every fix above. Full suite: 24/24 passing on a clean install.

## v2 — 0.2.0 — screening-filter wiring

Several screening filters were documented (in the manual and the annotated
YAML templates) but not actually implemented or connected end to end. All
are now real:

- `--sites` (generation.sites): restrict substitution to specific 1-based
  site indices. Previously not implemented at all (no CLI option existed).
- `--min-dipole-D` (generation.min_dipole_D): now actually filters:
  previously accepted as a CLI argument and forwarded from YAML, but never
  read after parsing (a no-op).
- `--symmetry-filter` / `--symmetry-tol` (generation.symmetry_filter):
  new implementation. Discards any candidate whose final 3D geometry has an
  inversion center (Ci, C2h, S2n, D_nd, D_nh, ...), since the first
  hyperpolarizability vanishes identically by symmetry for those -- reuses
  a standalone `has_inversion_center()` helper extracted from the existing
  point-group detector (`generation/symmetry.py`). Verified against real
  data: correctly removes exactly the 3 centrosymmetric F2-perylene
  isomers out of 21 symmetry-distinct k=2 candidates.
- `max_structures` (generation.max_structures): the internal enumeration
  cap already existed in `generation/enumerate.py` but was never forwarded
  from the YAML config path; now wired through.
- Corrected the `rank_by: dipole | gap | none` template comment: only
  dipole-based ranking is implemented (gap-based ranking isn't meaningful
  pre-DFT anyway, since the gap is a post-DFT quantity).

Bug fixes surfaced during this work:

- `generation/enumerate.py` needed a relative import
  (`from .symmetry import has_inversion_center`), which broke when
  `core/workflow.py` invoked it via a direct script path in a subprocess.
  Fixed by switching that invocation to `-m shine.generation.enumerate`.
- `generation/symmetry.py` called `ensure_pymatgen()` (a network-touching,
  pip-install-attempting probe) unconditionally at **module import time**.
  This meant every single generation run -- even with no symmetry-related
  option requested -- silently attempted a pymatgen install on every
  invocation. Fixed by making the probe lazy: it now runs only inside
  `main()` (the `shine util symdet` CLI path), right before it is actually
  needed. `has_inversion_center()` and `fallback_pointgroup()` are pure
  NumPy and never needed pymatgen in the first place.

Added regression tests for all of the above (sites restriction,
symmetry-filter correctness on real perylene data, min-dipole-D filtering,
and a dedicated test asserting that importing `shine.generation.symmetry`
has no pymatgen side effect).

Verified: backward compatibility with old-style YAML configs (no new keys)
is unchanged; default behavior (no filters requested) exactly reproduces
the pre-change baseline (21/21 kept); full test suite green (14/14) on a
clean install.
