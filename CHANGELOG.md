# Changelog

Version numbers here correspond to the delivered `SHINE-repo_vX` archives.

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
