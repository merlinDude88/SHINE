"""core.config_io — YAML configuration loader and template writer."""

from pathlib import Path
import yaml

# =============================================================================
# BASIC TEMPLATE  (--wf-cfg cfg.yml  /  -v 1)
# All mandatory parameters shown with MANDATORY markers.
# Non-critical optional parameters use sensible defaults silently.
# =============================================================================

BASIC_TEMPLATE = """\
# =============================================================================
# shine — Integrated DFT Screening Configuration
# =============================================================================
# Generated with: shine --wf-cfg cfg.yml
# Full annotated template: shine --wf-cfg cfg.yml -W 2
#
# Typical usage:
#   1. shine --build-wf cfg.yml         # generate DFT input folders
#   2. Submit jobs from wf_gaussian/ and/or wf_octopus/ to your cluster
#   3. shine octopus pp  cfg.yml        # post-process Octopus output
#   4. shine chi2 run    cfg.yml        # evaluate chi2 SHG model
#   shine-status --watch 10         # monitor all job states
# =============================================================================


# =============================================================================
# WORKFLOW BUILD CONTROLS  (used by --build-wf)
# =============================================================================

build:
  verbosity_output: 1               # Equivalent to CLI -W/--workflow-verbose (1|2|3)
                                    # If CLI flag is omitted, this YAML value is used.
  verbose: 1                        # oct_wfgen verbosity (passed as --verbose)
  dry_run: false                    # true -> print build commands without executing


# =============================================================================
# STRUCTURE GENERATION  (shine.generation.enumerate)
# Enumerates substituted derivatives of a parent molecule, embeds 3D
# coordinates with planarity preservation, and ranks by permanent dipole.
# Set enabled: false to use an existing structures_dir directly.
# =============================================================================

generation:
  enabled: true
  parent: molecule.xyz               # MANDATORY: parent molecule XYZ file
  outdir: structures                 # output folder for generated XYZ files
  substituents: [F, CN, NH2]        # MANDATORY: functional groups to enumerate
  n_substituents: [1, 2]            # MANDATORY: [kmin, kmax] substitution counts
  top_n: 20                         # keep top-N structures by dipole (0 = keep all)
  min_dipole_D: 0.5                 # discard structures with |mu0| below this (Debye)
  preserve_planarity: true          # freeze backbone, relax substituents only
  n_jobs: null                      # parallel workers for embedding (null = all cores)


# =============================================================================
# GAUSSIAN 16 WORKFLOW
# =============================================================================

gaussian:
  enabled: true
  workflow_root: wf_gaussian         # output folder for Gaussian jobs
  input_dir: structures              # folder with XYZ input structures

  executable: g16                   # MANDATORY: Gaussian 16 binary name or full path
                                     #   e.g. /opt/gaussian/g16/g16

  method: cam-b3lyp                 # MANDATORY: DFT functional
  basis:  cc-pVTZ                   # MANDATORY: basis set
  mem:    8GB                       # Gaussian %mem
  nproc:  null                      # null -> use slurm.cpus_per_task

  stages:
    opt:        true                # geometry optimisation
    sp_neutral: true                # single-point neutral
    sp_anion:   true                # single-point anion (for EA)
    sp_cation:  true                # single-point cation (for IP)
    td:         true                # TD-DFT excited states

  td_settings:
    n_states: 50
    route_extra: "TD(NStates=50) Density=Current"

  chk_management:
    write_fchk:   true              # run formchk after each stage
    keep_chk:     false             # delete .chk after fchk (saves disk space)
    compress_chk: false             # gzip .chk instead of delete

  postprocess:
    auto_after_opt: true             # successful opt: Gaussian -> formchk -> optimized XYZ
    auto_after_opt_strict: true      # fail the job if automatic extraction fails
    formchk: true                    # manual pp creates missing/stale .fchk before XYZ export
    formchk_exec: formchk
    csv: wf_gaussian/gaussian_summary.csv
    json: wf_gaussian/gaussian_summary.json
    dat: wf_gaussian/gaussian_summary.dat
    extract_xyz: optimized_geometries
    extract_all: true
    extract_geometry_source: auto    # .fchk first; log fallback
    extract_orientation_block: input # used only for log fallback
    extract_align: shine             # none | center | shine

  mult_neutral: 1
  mult_anion:   2
  mult_cation:  2

  slurm_override: {}               # per-stage SLURM overrides (leave empty to inherit)


# =============================================================================
# OCTOPUS + LayerPCM WORKFLOW
# =============================================================================

octopus:
  enabled: true
  workflow_root: wf_octopus          # output folder for Octopus jobs
  input_dir: structures              # folder with XYZ input structures

  executable: octopus               # MANDATORY: Octopus binary name or full path
                                     #   e.g. /usr/local/bin/octopus

  gs:
    spacing_ang: 0.16               # MANDATORY: real-space grid spacing (Angstrom)
    radius_ang:  5.0                # MANDATORY: simulation sphere radius (Angstrom)
    extra_states: 100               # empty KS states for Casida (>= n_excitations)
    xc: lda_x+lda_c_pz
    pseudopotentials: hgh_lda
    output_matrix_elements: true    # Always written regardless of this value (cheap,
                                     # needed for SOS beta); kept here for documentation only
                                     # These are written by the GS run and re-used by Casida

    layerpcm:
      enabled: true                 # false -> gas-phase calculation
      distance_from_molecule: 3.30  # MANDATORY: molecule-to-substrate distance (Angstrom)
      layers:                       # MANDATORY: substrate dielectric layer stack
        - {thickness_ang: 5.46, eps_para: 16.52, eps_perp: 10.08}   # 2D material layer
        - {type: substrate, eps_para: 1.0, eps_perp: 1.0}            # semi-infinite below

  casida:
    enabled: true                   # false -> GS only (skip Casida)
    n_excitations: 100              # number of excited states
    energy_window_eV: 30.0
    write_transitions: true         # write casida_excitations/ (required for SOS beta)

  tilt:
    angles_deg: [0, 45, 90]        # explicit list of tilt angles, OR use dict range:
                                   #   angles_deg: {start: 0, stop: 90, step: 10}
                                   #   -> generates [0, 10, 20, ..., 90]
    interpolate: cubic              # none | linear | cubic

  restart_strategy:
    mode: batched                   # none | batched
    batch_size: 2                   # number of tilt folders per array task
    copy_mode: copy                 # copy | symlink  (restart transfer inside a batch)
    max_parallel: 1                 # 0=no throttle; else Slurm array limit, e.g. %1

  slurm_override: {}


# =============================================================================
# CHI2 SHG MODEL
# Run AFTER DFT jobs complete: shine chi2 run cfg.yml
# Set enabled: false to skip during --build-wf.
# =============================================================================

chi2:
  enabled: false

  substrate:
    type: monolayer
    material: MoS2                  # MANDATORY: MoS2 | WSe2 | hBN | weak
    # point_group: C3v             # optional symmetry override (C3v/C6v/D3h/D3d/D6h)
    # Legacy aliases still accepted: type: preset + name: MoS2

  dielectric:
    eps_para: 16.52                 # MANDATORY: must match layerpcm.layers values
    eps_perp: 10.08

  N_s:      0.01                    # MANDATORY: molecular surface density (molecules/Ang^2)
  omega_eV: 0.0                     # probe photon energy (0=static, 1.55=800nm)
  use_sos:  true                    # use full SOS beta if Casida data available
  include_efish: true               # set false to suppress EFISH from permanent dipoles

  save_database: true
  db_path: screening.ndjson
  outdir:  chi2_results


# =============================================================================
# SLURM  (shared defaults; override per-code with gaussian.slurm_override etc.)
# =============================================================================

slurm:
  account:         my_account       # MANDATORY: HPC account / project name
  partition:       standard         # MANDATORY: queue/partition name
  time:            0-06:00:00       # wall-clock limit (d-hh:mm:ss)
  nodes:           1
  ntasks_per_node: 1
  cpus_per_task:   48               # MANDATORY: cores per job
  stdout:          "slurm.out%j"
  stderr:          "slurm.err%j"
  chdir:           absolute         # Gaussian: absolute | submit_dir | none
  launch_cmd:      srun             # srun | mpirun | ""
  env_lines: |
    ulimit -f unlimited
    # module load gaussian/g16
    # module load octopus/14
"""


# =============================================================================
# FULL TEMPLATE  (--wf-cfg cfg.yml  /  -W 2)
# Complete annotated reference including all optional parameters.
# =============================================================================

FULL_TEMPLATE = """\
# =============================================================================
# shine — Integrated DFT Screening Configuration  (full template, -W 2)
# =============================================================================
# Project A8|Cocchi (NOA CRC) — WP1: Screening of functionalized rylene dyes
#
# Commands:
#   shine --build-wf cfg.yml          # generate DFT input folders
#   shine gaussian  pp   cfg.yml      # post-process Gaussian output
#   shine octopus   pp   cfg.yml      # post-process Octopus output
#   shine chi2 run       cfg.yml      # run chi2 SHG model
#   shine-status --watch 10       # monitor all job states
# =============================================================================


# =============================================================================
# WORKFLOW BUILD CONTROLS  (used by --build-wf)
# =============================================================================

build:
  verbosity_output: 1              # Equivalent to CLI -W/--workflow-verbose (1|2|3)
                                   # If CLI flag is omitted, this YAML value is used.
  verbose: 1                       # oct_wfgen verbosity (passed as --verbose)
  dry_run: false                   # true -> print build commands without executing


# =============================================================================
# STRUCTURE GENERATION  (shine.generation.enumerate)
# =============================================================================
# Enumerates symmetry-inequivalent substituted derivatives of the parent
# molecule, embeds 3D coordinates (ETKDGv3 + planarity preservation + MM),
# and ranks by Gasteiger permanent dipole moment.
#
# Physical motivation (WP1):
#   Rylene dyes with electron-withdrawing + electron-donating substituents
#   (push-pull pattern) maximise beta_mol and favour type-II level alignment.

generation:
  enabled: true                      # false -> use existing outdir directly
  parent: perylene.xyz               # Parent molecule XYZ file or SMILES string
  outdir: structures                 # Output folder for generated XYZ files
  substituents: [F, Cl, CN, NH2, NO2, OMe, CF3]
                                     # Functional groups: F, Cl, Br, I, CN, NO2,
                                     # NH2, OH, OMe, CF3, NMe2, tBu, Ac, COOH,
                                     # COOMe, SO3H, CHO, Ph, SH, SMe, PO3H2, NHCHO
  n_substituents: [1, 2]            # [kmin, kmax] simultaneous substitutions
                                     # WARNING: k>=3 on 12 sites -> >1000 structures
  sites: all                        # 'all' or list of 1-based site indices [3,7,11]
  top_n: 20                         # Keep top-N by dipole (0 = keep all)
  save_only_top: false              # true -> write XYZ only for top-N
  min_dipole_D: 0.5                 # Discard |mu0| < threshold (Debye)
  symmetry_filter: true             # Discard structures whose 3D geometry has an
                                     # inversion center (beta=0 by symmetry); see
                                     # symmetry_tol below for the detection tolerance
  symmetry_tol: 0.2                 # Angstrom tolerance for the inversion-center test
  max_structures: 500               # Hard cap on generated structures
  preserve_planarity: true          # Freeze backbone, relax substituents only
  planarity_mode: core_only         # core_only: freeze aromatic C atoms
                                     # strict: freeze all heavy backbone atoms
                                     # (both currently equivalent; strict reserved
                                     #  for non-aromatic backbones)
  mm_max_iters: 400                 # MM relaxation iterations (MMFF94/UFF)
  n_jobs: null                      # Parallel workers: null=all cores, 1=serial
  rank_by: dipole                   # dipole (only supported mode currently;
                                     # gap-based ranking is not available since the
                                     # gap is a post-DFT quantity, not known at
                                     # generation time)

  geo_align:                        # Optional alignment after generation
    enabled: false                  # true -> align each XYZ to canonical frame
    plane_threshold: 0.01           # Angstrom; planarity detection
    symmetry_threshold: 0.15
    max_symmetry_order: 8
    no_symmetry: false
    prefer_axis_atoms: null         # element for long-axis pair, e.g. N
    axis_indices: null              # explicit pair [i, j] (1-based)
    force_inertia: false

  overwrite: false                  # true -> regenerate even if outdir exists
  dry_run:   false                  # true -> print actions without writing files
  verbose:   1                      # 1=basic, 2=detailed


# =============================================================================
# GAUSSIAN 16 WORKFLOW
# =============================================================================
# Runs GS DFT and TD-DFT to extract:
#   mu0 (GS dipole), E_HOMO/E_LUMO, mu_ge (transition dipole), Delta_mu
# These descriptors feed the chi2 SHG model two-level beta calculation.

gaussian:
  enabled: true
  workflow_root: wf_gaussian
  input_dir: structures

  executable: g16                   # Gaussian 16 binary or full path:
                                     #   g16                         (if in $PATH)
                                     #   /opt/gaussian/g16/g16       (full path)
                                     #   g16.sse4                    (SSE4 build)

  method: cam-b3lyp                 # DFT functional (CAM-B3LYP recommended
                                     # for CT excitations in push-pull molecules)
  basis:  cc-pVTZ                   # Basis set (cc-pVTZ or def2-TZVP)
  mem:    8GB
  nproc:  null                      # null -> inherited from slurm.cpus_per_task
  route_extra: "SCF=XQC EmpiricalDispersion=GD3"
  solvent: null                     # SMD solvent, e.g. Acetonitrile

  stages:
    opt:        true                # Geometry optimisation
    sp_neutral: true                # Single-point neutral (mu0, HOMO/LUMO)
    sp_anion:   true                # Single-point anion (EA = E_a - E_n)
    sp_cation:  true                # Single-point cation (IP = E_c - E_n)
    td:         true                # TD-DFT (mu_ge, Delta_mu, E_eg, f)

  td_settings:
    n_states: 50
    route_extra: "TD(NStates=50) Density=Current"
                                     # Density=Current: writes excited-state density
                                     # to .fchk -> enables Delta_mu extraction

  optimization:
    opt:     Loose                  # Loose | Tight | VeryTight
    calcfc:  false
    freeze_atoms: []                # Optional Gaussian ModRedundant Cartesian
                                    # freezes, e.g. "1-20,25" or [1,2,3]
    modredundant: []                # Optional extra raw ModRedundant lines
    symmetry:
      mode: follow                 # none | follow | pg
      pg: null

  mult_neutral: 1
  mult_anion:   2
  mult_cation:  2

  chk_management:
    write_fchk:   true             # Run formchk -> .fchk (always kept)
    keep_chk:     false            # false -> delete .chk after fchk is written
    compress_chk: false            # true  -> gzip .chk instead of deleting

  postprocess:
    auto_after_opt: true            # successful opt: Gaussian -> formchk -> optimized XYZ
    auto_after_opt_strict: true     # fail the job if automatic extraction fails
    formchk: true                   # manual pp creates missing/stale .fchk before XYZ export
    formchk_exec: formchk
    csv: wf_gaussian/gaussian_summary.csv
    json: wf_gaussian/gaussian_summary.json
    dat: wf_gaussian/gaussian_summary.dat
    extract_xyz: optimized_geometries
    extract_all: true
    extract_geometry_source: auto   # .fchk first; log fallback
    extract_orientation_block: input
    extract_align: shine            # none | center | shine

  slurm_override: {}               # Override any slurm key for Gaussian jobs only
                                     # Example: {time: 1-12:00:00, mem_per_cpu: 4G}


# =============================================================================
# OCTOPUS + LayerPCM WORKFLOW
# =============================================================================
# Runs real-space DFT with optional LayerPCM substrate and Casida LR-TDDFT.
#
# Key outputs:
#   static/info                       -> eigenvalues, GS dipole
#   static/ks_me_multipoles.{1,2,3}  -> signed KS dipole matrix elements (SOS beta)
#   casida                            -> excitation energies, transition dipoles
#   casida_excitations/NNNNN          -> Casida eigenvectors F_ia^(I)
#
# NOTE: output_matrix_elements is controlled in octopus.gs and printed by GS.

octopus:
  enabled: true
  workflow_root: wf_octopus
  input_dir: structures

  executable: octopus               # Octopus binary or full path:
                                     #   octopus                      (if in $PATH)
                                     #   /usr/local/bin/octopus        (full path)
                                     #   /opt/octopus/14/bin/octopus

  gs:
    spacing_ang:   0.16             # Grid spacing (Ang): 0.16=production, 0.24=test
    radius_ang:    5.0              # Sphere radius (Ang): molecule + ~3 Ang buffer
    extra_states:  100              # Empty KS states (must be >= n_excitations)
    xc:            lda_x+lda_c_pz  # XC functional (pbe also works)
    pseudopotentials: hgh_lda       # Pseudopotential set
    output_matrix_elements: true    # Always written (see NOTE above); not actually toggleable
                                     # REQUIRED for full SOS beta calculation

    layerpcm:
      enabled: true                 # false -> gas-phase GS
      distance_from_molecule: 3.30  # Molecule-to-substrate surface distance (Ang)
      distance_mode: closest_atom   # closest_atom | ref_point
      surface_normal: [0, 0, 1]    # Substrate normal vector
      recenter: com                 # com | none  (translate mol to CoM before PCM)
      include_reflection: false
      layers:                       # Layer stack: top-to-bottom
        - thickness_ang: 5.46       # 2D material thickness (Ang)
          eps_para: 16.52           # In-plane dielectric constant
          eps_perp: 10.08           # Out-of-plane dielectric constant
        - type: substrate           # Semi-infinite below (vacuum: eps=1)
          eps_para: 1.0
          eps_perp: 1.0

  casida:
    enabled:           true         # false -> GS only
    n_excitations:     100          # Number of excited states
    energy_window_eV:  30.0        # KS active space energy window
    write_transitions: true         # Write casida_excitations/NNNNN
    theory_level: lrtddft_casida   # lrtddft_casida (full) | lrtddft (TDA)

  tilt:
    angles_deg: [0, 45, 90]        # Explicit LayerPCM+Casida angles, OR use:
                                     # range: [start, stop, step]  (e.g. range: [0, 90, 10])
                                     # which generates [0, 10, 20, ..., 90].
                                     # [0]: single calc, rotate beta for all others (fastest)
                                     # [0, 45, 90]: cubic interpolation (recommended)
    # angles_deg: {start: 0, stop: 90, step: 10}  # range alternative -> [0,10,...,90]
    interpolate: cubic             # none | linear | cubic
    phi_deg: 0.0                   # Fixed azimuthal angle

  restart_strategy:
    mode: batched                  # none | batched
    batch_size: 2                  # number of tilt folders per array task
    copy_mode: copy                # copy | symlink  (restart transfer inside a batch)
    max_parallel: 1                # 0=no throttle; else Slurm array limit, e.g. %1

  slurm_override: {}               # Override any slurm key for Octopus jobs only


# =============================================================================
# CHI2 SHG MODEL
# =============================================================================
# Evaluates chi2_eff = chi2_ML + chi2_mol + chi2_EFISH + chi2_int
# Set enabled: false during --build-wf; run separately after DFT.

chi2:
  enabled: false                    # false -> skip during --build-wf

  substrate:
    type: monolayer                 # monolayer | bilayer | multilayer | external_data
    material: MoS2                  # MoS2 | WSe2 | hBN | weak
    # Legacy aliases still accepted: type: preset + name: MoS2

  dielectric:
    eps_para: 16.52                 # Must match layerpcm.layers values above
    eps_perp: 10.08

  N_s:       0.01                   # Surface density (molecules/Ang^2)
  omega_eV:  0.0                    # Probe energy (0=static, 1.55=800nm)
  gamma_eV:  0.05                   # Molecular linewidth (eV)
  gamma_CT_eV: 0.10

  use_sos:   true                   # Full SOS beta if Casida data available
  include_efish: true               # set false to suppress EFISH from permanent dipoles
  f_thresh:  0.001                  # Min oscillator strength for SOS states

  chi2_int:
    enabled: false                  # Interface/CT term
    source: anderson_model          # anderson_model | manual
    E_CT_eV:   null
    S_overlap: null

  tilt_scan:
    angles_deg: [0,10,20,30,40,50,60,70,80,90]
    phi_deg: 0.0

  save_database: true
  db_path:  screening.ndjson
  outdir:   chi2_results


# =============================================================================
# SLURM  (shared defaults; override per-code with slurm_override above)
# =============================================================================

slurm:
  account:         my_account
  partition:       standard
  time:            0-06:00:00       # d-hh:mm:ss
  nodes:           1
  ntasks_per_node: 1
  cpus_per_task:   48
  mem_per_cpu:     null             # e.g. 2G (null = system default)
  stdout:          "slurm.out%j"
  stderr:          "slurm.err%j"
  chdir:           absolute         # Gaussian: absolute | submit_dir | none
  launch_cmd:      srun             # srun | mpirun | ""
  max_parallel:    10               # max simultaneous submissions
  env_lines: |
    ulimit -f unlimited
    # module load gaussian/g16
    # module load octopus/14
    # export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
"""

# =============================================================================
# POST-PROCESSING TEMPLATES (--pp-cfg)
# =============================================================================

PP_TEMPLATE_BASIC = """\
# =============================================================================
# shine — chi2 post-processing config (basic)
# Generated with: shine --pp-cfg chi2_pp.yml -V 1
# =============================================================================

gaussian:
  enabled: false                      # true -> read Gaussian pp CSV
  workflow_root: wf_gaussian          # expects gaussian_summary.csv (or g16_summary.csv)
  tilt_zero_is_flat: true             # input tilt convention: 0=flat, 90=vertical (converted internally)

octopus:
  enabled: true                       # true -> read Octopus pp CSV
  workflow_root: wf_octopus           # expects octopus_gs_summary.csv (or oct_summary.csv)
  tilt_zero_is_flat: true             # default Octopus tilt convention: 0=flat, 90=vertical (converted internally)
  static_dir: static                  # for use_sos=true: static/info + ks_me_multipoles.{1,2,3}
  casida_dir: casida                  # for use_sos=true: casida + casida_excitations/

chi2:
  outdir: chi2_results                # output folder for csv + plots

  substrate:
    type: bilayer                     # monolayer | bilayer | multilayer | external_data
    material: MoS2                    # layer-1 preset material
    material2: MoS2                   # layer-2 preset material (bilayer)
    # point_group: C3v               # optional symmetry override for layer-1
    # point_group2: C3v              # optional symmetry override for layer-2
    twist_zero_reference: auto        # auto: homo-stacks use i-symmetric phase at twist=0
    isymmetric_shift_deg: 60.0        # internal shift used when twist_zero_reference applies
    # overlay_translation2_frac: [0.3333, 0.6667]  # optional in-plane layer-2 lattice shift (top-view overlay)
    # Optional χ3 overrides (symmetry-allowed families):
    # chi3_xxxx: 1.0
    # chi3_xxyy: 0.3
    # chi3_xxzz: 0.3
    # chi3_zzxx: 0.3
    # chi3_zzzz: 1.0
    twist_range: [0, 60, 10]          # [start, stop, step] in degrees

  dielectric:
    eps_para: 16.52                   # in-plane dielectric screening for EFISH
    eps_perp: 10.08                   # out-of-plane dielectric screening for EFISH

  N_s: 0.01                           # molecular surface density (molecules / Ang^2)
  omega_eV: 0.0                       # probe photon energy (eV), 0 = static limit
  gamma_eV: 0.05                      # molecular linewidth (eV)
  gamma_CT_eV: 0.10                   # CT linewidth (eV)

  use_sos: false                      # true -> build full SOS beta from Octopus Casida data
  include_efish: true                 # set false to suppress EFISH from permanent dipoles
  sos_max_states: null                # optional cap on SOS states (top by oscillator strength)
  jobs: 1                             # parallel workers for chi2 tensor assembly
  progress: true                      # show progress bar while assembling chi2 tensors
  verbosity_output: 1                 # output verbosity: 1=compact, 2=normal, 3=detailed
  system_select: null                 # optional wildcard include filter, e.g. perylene_*_F-F*
  system_exclude: null                # optional wildcard exclude filter, scalar or list
  channels: [pp, ps, sp, ss]          # SHG channels to plot
  twist_channel: [pp]                 # channel(s) for global twist scan: scalar or list ([] disables twist scans)
  n_phi: 360                          # azimuthal sampling points for polar plots
  normalise_polar: false              # false -> keep absolute (unnormalized) polar intensity
  log_violin: false                   # true -> logarithmic y-axis for violin plots
  orientation_average_plot: false     # also plot global orientation-averaged SHG polar per system
  orientation_average_method: dataset # dataset | random_euler
  orientation_average_samples: 1000   # random_euler Monte Carlo samples
  orientation_average_rng_seed: null  # optional RNG seed for random_euler
  orientation_average_theta_max_deg: 180.0  # random-euler theta range [0, theta_max]
  twist_polar_plot: true              # if twist scan exists: per-system polar plots colored by twist
  theta_scan_plot: true               # enable theta-scan polar outputs
  plot_scan_per_system: true          # true: per-system scan plots (theta/twist); false: aggregated scans only in outdir
  theta_scan_phis_deg: [0, 45, 90]    # fixed molecular azimuth values (deg)
  theta_scan_range_deg: [0, 90]       # tilt scan interval (deg): 0=flat, 90=vertical
  theta_scan_points: 19               # number of sampled theta values for the scan
  synthetic_tilt: false               # fast PP diagnostic: rotate reference beta/mu over tilt.angles_deg
  synthetic_tilt_mode: fill_missing   # fill_missing | reference | mirror_negative
  synthetic_tilt_reference_deg: 0     # reference descriptor row in input convention (0=flat)
  synthetic_tilt_match_tol_deg: 1.0e-6 # angle match tolerance for existing real rows
  tilt:
    angles_deg: {start: -90, stop: 90, step: 10}  # synthetic tilt scan, same shape as workflow tilt
  lattice_overlay: true               # draw faint substrate-lattice guide on polar plots
  lattice_overlay_kind: auto          # auto | hex | square | none
  lattice_overlay_alpha: 0.10         # transparency of lattice guide lines
  lattice_overlay_color: "#6f6f6f"    # lattice guide color (hex/name)
  show_substrate_reference: true      # overlay substrate chi2 (layers + total) on hybrid polar plots
  plot_style: light                   # light | dark | matplotlib style name
  colorcode: viridis                  # main colormap for scan/polar figures
  dipole_colorcode: plasma            # colormap for dipole/scatter |mu|-coded figures
  shared_polar_scale: true            # enforce shared radial scale across channel polar plots
  polar_grid_plot: false              # also save grouped multipanel channel-polar figures
  dipole_scan_plot: false             # cross-system dipole-aligned scan (requires >=1 system)
  dipole_scan_theta_deg: [0, 45, 90]  # tilt angles (deg) for dipole scan
  dipole_scatter_plot: false          # scatter: tilt/max-SHG and |mu0|/max-SHG
  violin_mu_group_tol_pct: 1.0        # dipole grouping tolerance (%) for violin point colors
  violin_marker_size_dpi: 14.0        # scatter marker size for violin points

  save_database: false                # true -> write ndjson seed database
  db_path: screening.ndjson           # ndjson database output path
"""


PP_TEMPLATE_INTERMEDIATE = """\
# =============================================================================
# shine — chi2 post-processing config (intermediate)
# Generated with: shine --pp-cfg chi2_pp.yml -V 2
# =============================================================================

gaussian:
  enabled: false                      # set true to use Gaussian pp descriptors
  workflow_root: wf_gaussian          # folder with gaussian_summary.csv / g16_summary.csv
  tilt_zero_is_flat: true             # input tilt convention: 0=flat, 90=vertical (converted internally)

octopus:
  enabled: true                       # set true to use Octopus pp descriptors
  workflow_root: wf_octopus           # folder with octopus_gs_summary.csv / oct_summary.csv
  tilt_zero_is_flat: true             # default Octopus tilt convention: 0=flat, 90=vertical (converted internally)
  static_dir: static                  # required only when chi2.use_sos=true
  casida_dir: casida                  # required only when chi2.use_sos=true

chi2:
  outdir: chi2_results                # output folder for chi2 tables and figures

  substrate:
    type: bilayer                     # monolayer | bilayer | multilayer | external_data
    material: MoS2                    # preset substrate for layer-1
    material2: MoS2                   # preset substrate for layer-2
    # point_group: C3v               # optional symmetry override for layer-1
    # point_group2: C3v              # optional symmetry override for layer-2
    twist_zero_reference: auto        # auto: homo-stacks use i-symmetric phase at twist=0
    isymmetric_shift_deg: 60.0        # internal shift used when twist_zero_reference applies
    # overlay_translation2_frac: [0.3333, 0.6667]  # optional in-plane layer-2 lattice shift (top-view overlay)
    orientation_deg: 0.0              # in-plane rotation for layer-1 (deg)
    orientation2_deg: 0.0             # in-plane rotation for layer-2 (deg)
    # Optional χ3 overrides (symmetry-allowed families):
    # chi3_xxxx: 1.0
    # chi3_xxyy: 0.3
    # chi3_xxzz: 0.3
    # chi3_zzxx: 0.3
    # chi3_zzzz: 1.0
    twist_range: [0, 60, 10]          # scan over layer-2 twist (deg)
    # type=external_data:
    # external_path: /path/to/substrate_sos.npz
    # format: external_sos_npz
    # fallback_material: MoS2

    # type=multilayer (recommended format):
    # layers:
    #   - {material: MoS2, point_group: C3v, orientation_deg: 0.0, twist_deg: 0.0, overlay_translation_frac: [0.0, 0.0]}
    #   - {material: WSe2, point_group: C3v, orientation_deg: 0.0, twist_range: [0, 60, 5], overlay_translation_frac: [0.3333, 0.6667]}
    # scan_layer: 2                  # optional (1-based), when using global twist_range

  dielectric:
    eps_para: 16.52                   # uniform effective in-plane dielectric screening
    eps_perp: 10.08                   # uniform effective out-of-plane dielectric screening
    # Multilayer dielectric alternatives:
    # layers:
    #   - {eps_para: 16.52, eps_perp: 10.08}
    #   - {eps_para: 13.50, eps_perp: 8.20}
    # or numbered keys:
    # eps_para1: 16.52
    # eps_perp1: 10.08
    # eps_para2: 13.50
    # eps_perp2: 8.20

  N_s: 0.01                           # molecular surface density (molecules / Ang^2)
  omega_eV: 0.0                       # probe photon energy (eV), 0 = static limit
  gamma_eV: 0.05                      # molecular linewidth (eV)
  gamma_CT_eV: 0.10                   # CT/interface linewidth (eV)

  use_sos: false                      # true -> use full SOS beta when Octopus data is available
  include_efish: true                 # set false to suppress EFISH from permanent dipoles
  f_thresh: 0.001                    # oscillator-strength cutoff for SOS states
  sos_max_states: null               # optional cap on SOS states (top by oscillator strength)
  jobs: 1                             # parallel workers for chi2 tensor assembly
  progress: true                      # show progress bar while assembling chi2 tensors
  verbosity_output: 1                 # output verbosity: 1=compact, 2=normal, 3=detailed
  tddft_csv: null                    # optional TDDFT CSV override path
  system_select: null                # optional wildcard include filter on molecule/system IDs
  system_exclude: null               # optional wildcard exclude filter on molecule/system IDs

  channels: [pp, ps, sp, ss, pz, sz, zp, zs]   # channels to compute/plot
  twist_channel: [pp]                 # channel(s) for global twist scan: scalar or list ([] disables twist scans)
  n_phi: 360                          # azimuthal sampling points for polar patterns
  normalise_polar: false              # false -> keep absolute (unnormalized) polar intensity
  log_violin: false                   # true -> logarithmic y-axis for violin plots
  orientation_average_plot: false     # also save per-system global orientation-averaged polar
  orientation_average_method: dataset # dataset | random_euler
  orientation_average_samples: 1000   # random_euler Monte Carlo samples
  orientation_average_rng_seed: null  # optional RNG seed for random_euler
  orientation_average_theta_max_deg: 180.0  # random-euler theta range [0, theta_max]
  twist_polar_plot: true              # if twist scan exists: per-system polar plots colored by twist
  theta_scan_plot: true               # enable theta-scan polar outputs
  plot_scan_per_system: true          # true: per-system scan plots (theta/twist); false: aggregated scans only in outdir
  theta_scan_phis_deg: [0, 45, 90]    # fixed molecular azimuth values (deg)
  theta_scan_range_deg: [0, 90]       # tilt scan interval (deg): 0=flat, 90=vertical
  theta_scan_points: 19               # number of sampled theta values for the scan
  synthetic_tilt: false               # fast PP diagnostic: rotate reference beta/mu over tilt.angles_deg
  synthetic_tilt_mode: fill_missing   # fill_missing | reference | mirror_negative
  synthetic_tilt_reference_deg: 0     # reference descriptor row in input convention (0=flat)
  synthetic_tilt_match_tol_deg: 1.0e-6 # angle match tolerance for existing real rows
  tilt:
    angles_deg: {start: -90, stop: 90, step: 10}  # synthetic tilt scan, same shape as workflow tilt
  lattice_overlay: true               # draw faint substrate-lattice guide on polar plots
  lattice_overlay_kind: auto          # auto | hex | square | none
  lattice_overlay_alpha: 0.10         # transparency of lattice guide lines
  lattice_overlay_color: "#6f6f6f"    # lattice guide color (hex/name)
  show_substrate_reference: true      # overlay substrate chi2 (layers + total) on hybrid polar plots
  plot_style: light                   # light | dark | matplotlib style name
  colorcode: viridis                  # main colormap for scan/polar figures
  dipole_colorcode: plasma            # colormap for dipole/scatter |mu|-coded figures
  shared_polar_scale: true            # enforce shared radial scale across channel polar plots
  polar_grid_plot: false              # also save grouped multipanel channel-polar figures
  dipole_scan_plot: false             # cross-system dipole-aligned scan (requires >=1 system)
  dipole_scan_theta_deg: [0, 45, 90]  # tilt angles (deg) for dipole scan
  dipole_scatter_plot: false          # scatter: tilt/max-SHG and |mu0|/max-SHG
  violin_mu_group_tol_pct: 1.0        # dipole grouping tolerance (%) for violin point colors
  violin_marker_size_dpi: 14.0        # scatter marker size for violin points
  dpi: 150                            # figure resolution for saved PNGs

  save_database: true                 # true -> append run summary to ndjson database
  db_path: screening.ndjson           # ndjson database path
"""


PP_TEMPLATE_ADVANCED = """\
# =============================================================================
# shine — chi2 post-processing config (advanced)
# Generated with: shine --pp-cfg chi2_pp.yml -V 3
# =============================================================================
# Use this template for full SHG analyses with substrate-model variants.

gaussian:
  enabled: false                      # enable ONLY ONE source in normal runs
  workflow_root: wf_gaussian          # gaussian_summary.csv or g16_summary.csv
  tilt_zero_is_flat: true             # input tilt convention: 0=flat, 90=vertical (converted internally)

octopus:
  enabled: true                       # enable ONLY ONE source in normal runs
  workflow_root: wf_octopus           # octopus_gs_summary.csv or oct_summary.csv
  tilt_zero_is_flat: true             # default Octopus tilt convention: 0=flat, 90=vertical (converted internally)
  static_dir: static                  # for use_sos=true (info + ks_me_multipoles files)
  casida_dir: casida                  # for use_sos=true (casida + casida_excitations)

chi2:
  outdir: chi2_results                # output folder for chi2 tables and figures

  substrate:
    type: multilayer                  # monolayer | bilayer | multilayer | external_data
    # point_group: C3v               # optional global/default symmetry override
    twist_zero_reference: auto        # auto: homo-stacks use i-symmetric phase at twist=0
    isymmetric_shift_deg: 60.0        # internal shift used when twist_zero_reference applies
    # overlay_translation2_frac: [0.3333, 0.6667]  # for bilayer mode: optional in-plane layer-2 shift (overlay)
    # monolayer/bilayer:
    # material: MoS2
    # material2: WSe2
    # point_group: C3v
    # point_group2: C3v
    # chi3_xxxx: 1.0
    # chi3_xxyy: 0.3
    # chi3_xxzz: 0.3
    # chi3_zzxx: 0.3
    # chi3_zzzz: 1.0
    # twist_range: [0, 60, 5]

    # multilayer explicit list (preferred):
    layers:
      - material: MoS2                # layer 1 preset material
        point_group: C3v              # optional symmetry override for this layer
        orientation_deg: 0.0          # intrinsic azimuthal orientation (deg)
        twist_deg: 0.0                # additional external rotation (deg)
        overlay_translation_frac: [0.0, 0.0]  # optional in-plane shift for overlay
      - material: WSe2                # layer 2 preset material
        point_group: C3v              # optional symmetry override for this layer
        orientation_deg: 0.0
        twist_range: [0, 60, 5]       # scan THIS layer over twist angle
        overlay_translation_frac: [0.3333, 0.6667]  # optional in-plane shift for overlay
      - material: hBN                 # layer 3 preset material
        point_group: D3h              # optional symmetry override for this layer
        orientation_deg: 0.0
        twist_deg: 0.0
        overlay_translation_frac: [0.0, 0.0]
    scan_layer: 2                     # optional global scan layer (1-based)
    # Alternate compact syntax also supported:
    # material1/material2/... + orientation_deg1/... + twist_deg1/...

    # external_data mode:
    # external_path: /path/to/substrate_sos.npz
    # format: external_sos_npz
    # Or direct Wannier90 SHG tables:
    # external_path: /path/to/SHG_data_MoS2/Monolayer  # contains wannier90-shg_abc.dat
    # format: wannier90_shg                   # reads columns: energy_eV, Re chi2, Im chi2
    # chi2_scale: 1.0                         # optional pm/V rescaling
    # chi3_*: optional fallback chi3 for EFISH when only direct chi2 tables are supplied
    # k_grid: [12, 12, 1]
    # broadening_eV: 0.05
    # inversion_symmetric: false
    # fallback_material: MoS2

  dielectric:
    # Option A: uniform effective screening
    eps_para: 16.52                   # effective in-plane dielectric screening (EFISH)
    eps_perp: 10.08                   # effective out-of-plane dielectric screening (EFISH)
    # Option B: per-layer list (effective value = layer-average)
    # layers:
    #   - {eps_para: 16.52, eps_perp: 10.08}
    #   - {eps_para: 13.50, eps_perp: 8.20}
    # Option C: numbered keys (effective value = average over provided indices)
    # eps_para1: 16.52
    # eps_perp1: 10.08
    # eps_para2: 13.50
    # eps_perp2: 8.20

  N_s: 0.01                           # molecular surface density (molecules / Ang^2)
  omega_eV: 0.0                       # probe photon energy (eV), 0 = static limit
  gamma_eV: 0.05                      # molecular linewidth (eV)
  gamma_CT_eV: 0.10                   # CT/interface linewidth (eV)

  use_sos: true                       # full SOS from Octopus Casida/static data
  include_efish: true                 # set false to suppress EFISH from permanent dipoles
  f_thresh: 0.001                     # oscillator-strength cutoff for SOS states
  sos_max_states: null                # optional cap on SOS states (top by oscillator strength)
  jobs: 1                             # parallel workers for chi2 tensor assembly
  progress: true                      # show progress bar while assembling chi2 tensors
  verbosity_output: 1                 # output verbosity: 1=compact, 2=normal, 3=detailed
  tddft_csv: null                     # optional explicit TDDFT CSV path
  system_select: null                 # optional wildcard include filter on molecule/system IDs
  system_exclude: null                # optional wildcard exclude filter on molecule/system IDs
  normalise_polar: false              # false -> keep absolute (unnormalized) polar intensity
  log_violin: false                   # true -> logarithmic y-axis for violin plots
  channels: [pp, ps, sp, ss, pz, sz, zp, zs]   # channels to compute/plot
  twist_channel: [pp]                 # channel(s) for global twist scan: scalar or list ([] disables twist scans)
  n_phi: 360                          # azimuthal sampling points for polar patterns
  orientation_average_plot: false     # also save per-system global orientation-averaged polar
  orientation_average_method: dataset # dataset | random_euler
  orientation_average_samples: 1000   # random_euler Monte Carlo samples
  orientation_average_rng_seed: null  # optional RNG seed for random_euler
  orientation_average_theta_max_deg: 180.0  # random-euler theta range [0, theta_max]
  twist_polar_plot: true              # if twist scan exists: per-system polar plots colored by twist
  theta_scan_plot: true               # enable theta-scan polar outputs
  plot_scan_per_system: true          # true: per-system scan plots (theta/twist); false: aggregated scans only in outdir
  theta_scan_phis_deg: [0, 45, 90]    # fixed molecular azimuth values (deg)
  theta_scan_range_deg: [0, 90]       # tilt scan interval (deg): 0=flat, 90=vertical
  theta_scan_points: 19               # number of sampled theta values for the scan
  synthetic_tilt: false               # fast PP diagnostic: rotate reference beta/mu over tilt.angles_deg
  synthetic_tilt_mode: fill_missing   # fill_missing | reference | mirror_negative
  synthetic_tilt_reference_deg: 0     # reference descriptor row in input convention (0=flat)
  synthetic_tilt_match_tol_deg: 1.0e-6 # angle match tolerance for existing real rows
  tilt:
    angles_deg: {start: -90, stop: 90, step: 10}  # synthetic tilt scan, same shape as workflow tilt
  lattice_overlay: true               # draw faint substrate-lattice guide on polar plots
  lattice_overlay_kind: auto          # auto | hex | square | none
  lattice_overlay_alpha: 0.10         # transparency of lattice guide lines
  lattice_overlay_color: "#6f6f6f"    # lattice guide color (hex/name)
  show_substrate_reference: true      # overlay substrate chi2 (layers + total) on hybrid polar plots
  plot_style: light                   # light | dark | matplotlib style name
  colorcode: viridis                  # main colormap for scan/polar figures
  dipole_colorcode: plasma            # colormap for dipole/scatter |mu|-coded figures
  shared_polar_scale: true            # enforce shared radial scale across channel polar plots
  polar_grid_plot: false              # also save grouped multipanel channel-polar figures
  dipole_scan_plot: false             # cross-system dipole-aligned scan (requires >=1 system)
  dipole_scan_theta_deg: [0, 45, 90]  # tilt angles (deg) for dipole scan
  dipole_scatter_plot: false          # scatter: tilt/max-SHG and |mu0|/max-SHG
  violin_mu_group_tol_pct: 1.0        # dipole grouping tolerance (%) for violin point colors
  violin_marker_size_dpi: 14.0        # scatter marker size for violin points
  dpi: 150                            # figure resolution for saved PNGs

  chi2_int:
    enabled: false                    # include interface/charge-transfer contribution
    source: anderson_model            # anderson_model | manual
    E_CT_eV: null                     # CT excitation energy (eV), used in manual mode
    S_overlap: null                   # donor/acceptor overlap factor, used in manual mode

  save_database: true                 # true -> append run summary to ndjson database
  db_path: screening.ndjson           # ndjson database path
"""


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_template(path: str, verbosity: int = 1) -> None:
    """Write a workflow YAML config template to *path*.

    Parameters
    ----------
    path      : output file path
    verbosity : 1 = basic
                2 = intermediate
                3 = advanced
    """
    v = int(verbosity)
    if v <= 1:
        text = BASIC_TEMPLATE
    elif v == 2:
        text = FULL_TEMPLATE
    else:
        text = FULL_TEMPLATE + "\n\n# Advanced mode (-W 3):\n" \
                              "# This template includes all optional workflow parameters.\n" \
                              "# For post-processing-only configs use --pp-cfg.\n"
    text = text.rstrip() + "\n"
    Path(path).write_text(text, encoding="utf-8")


def write_pp_template(path: str, verbosity: int = 1) -> None:
    """Write a chi2 post-processing YAML template to *path*.

    Parameters
    ----------
    path      : output file path
    verbosity : 1 = basic
                2 = intermediate
                3 = advanced
    """
    v = int(verbosity)
    if v <= 1:
        text = PP_TEMPLATE_BASIC
    elif v == 2:
        text = PP_TEMPLATE_INTERMEDIATE
    else:
        text = PP_TEMPLATE_ADVANCED
    text = text.rstrip() + "\n"
    Path(path).write_text(text, encoding="utf-8")
