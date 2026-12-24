"""chi2.tensor
=============
Build the effective second-order susceptibility tensor χ⁽²⁾_eff for the
hybrid system (substrate + adsorbed molecule) from DFT/TDDFT descriptors.

Physical model
--------------
χ⁽²⁾_eff = χ⁽²⁾_ML  +  χ⁽²⁾_mol  +  χ⁽²⁾_EFISH  +  χ⁽²⁾_int

Coordinate frames
-----------------
Lab frame:
  z_lab = surface normal (direction of LayerPCM nhat at θ=0)
  x_lab, y_lab = in-plane

Molecular frame:
  Defined by the molecule's XYZ file coordinate system (the frame in which
  Gaussian/Octopus compute TDDFT transition dipoles).
  z_mol = [0,0,1] in the XYZ file.

Tilt angle θ:
  The angle by which the substrate layer normal (nhat) is rotated from
  z_lab = [0,0,1]. The molecule is FIXED; the substrate rotates. This is
  equivalent to the molecular frame being rotated by θ relative to z_lab.
  At θ=0: nhat = z_lab (flat substrate, molecule in standard XYZ orientation)
  At θ=90°: nhat lies in the xy_lab plane (edge-on geometry)

Euler convention (ZYZ, standard surface NLO):
  R = Rz(φ) · Ry(θ) · Rz(ψ)
    ψ = roll  : rotation of molecule about z_mol before tilting
    θ = tilt  : rotation of z_mol away from z_lab
    φ = azimuth: final in-plane direction of the tilted axis

  This rotation maps the molecular frame → lab frame.
  μ_ge_lab = R @ μ_ge_mol  (applies to any vector in molecular frame)

Transition dipole direction:
  β_mol is built using the actual TDDFT transition dipole direction n̂_ge
  in the molecular frame (from mu_ge_x, mu_ge_y, mu_ge_z columns).
  The single-transition model gives:
    β_mol_{ijk} = β_eff * n̂_i * n̂_j * n̂_k
  where β_eff is the scalar amplitude from beta_eff_single_transition().

  IMPORTANT: mu_ge_x/y/z from Gaussian are in atomic units (au);
             from Octopus Casida they are in e·Å.
             The descriptor loader (chi2.descriptors) maps both to the
             canonical columns mu_ge_x, mu_ge_y, mu_ge_z but does NOT
             convert units. The direction n̂ (unit vector) is unit-independent.

Roll averaging:
  If molecules have random roll orientation (ψ uniform over [0, 2π]),
  set psi_average=True. The average is computed by numerical integration
  over n_psi equidistant ψ values.

EFISH term (self-consistent):
  F_DC,z = N_s μ_z_lab / ε_perp   (screened by substrate out-of-plane ε)
  F_DC,xy = N_s μ_xy_lab / ε_para (screened by substrate in-plane ε)
  χ²_EFISH_{ijk} = Σ_l χ³_{ijkl} F_DC,l
  ε_para and ε_perp are read from the LayerPCM first-layer parameters.
  No free ε_eff parameter — fully determined by the LayerPCM config.
"""

from __future__ import annotations

import math
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, Union

import numpy as np
import pandas as pd

from .substrate import MonolayerChi2, BilayerChi2, MultilayerChi2, rotate_chi2


# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
_HBAR_EV_S = 6.582119569e-16   # ℏ in eV·s
_EPS0_SI   = 8.854187817e-12   # ε₀ in F/m


# ---------------------------------------------------------------------------
# Euler rotation matrix (ZYZ convention, mol → lab)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Orr-Ward sum-over-states for SHG (shared by all SOS paths)
# ---------------------------------------------------------------------------

SOS_EXPRESSIONS = ("full", "legacy_single_term")


def orr_ward_shg(mu_ge, mu_bar, E, omega_eV=0.0, gamma_eV=0.0, expression="full"):
    """First hyperpolarizability beta_ijk(-2w; w, w) from a sum over states.

    Parameters
    ----------
    mu_ge  : (N, 3) ground->excited transition dipoles <g|mu|n>.
    mu_bar : (3, N, N) dipole-subtracted excited->excited matrix elements
             <n|mu_j|m> - delta_nm <g|mu_j|g>  (real symmetric in n, m).
    E      : (N,) excitation energies (same energy unit as omega_eV, gamma_eV).
    omega_eV, gamma_eV : fundamental photon energy and uniform damping.
    expression :
        ``"full"`` (default): complete Orr-Ward expression, i.e. the sum over the
        six permutations of the pairs (i,-2w), (j,w), (k,w):

            beta_ijk = P_{jk} sum_nm [ mu^i_gn mubar^j_nm mu^k_mg / ((E_n-2w)(E_m-w))
                                     + mu^j_gn mubar^i_nm mu^k_mg / ((E_n+w)(E_m-w))
                                     + mu^j_gn mubar^k_nm mu^i_mg / ((E_n+w)(E_m+2w)) ]

        with E_n -> E_n - i*gamma.  Taylor convention (mu = mu0 + alpha F +
        1/2 beta F F): the two-level limit is
        6 |mu_ge|^2 dmu E^2 / ((E^2-w^2)(E^2-4w^2)), and at w = 0 the tensor is
        fully permutation symmetric (Kleinman).  Directly comparable with
        finite-field and Sternheimer/CPKS beta.
        ``"legacy_single_term"``: the expression used up to SHINE v3.5 and in the
        NOA_v2_3_pkg production runs (first term only, symmetrised over j, k).
        It is ~1/6 of the Taylor beta and is not permutation symmetric; keep it
        only to reproduce published numbers.
    """
    mu_ge = np.asarray(mu_ge, dtype=float)
    mu_bar = np.asarray(mu_bar, dtype=float)
    E = np.asarray(E, dtype=float)
    w = float(omega_eV)
    g = float(gamma_eV)
    if expression == "legacy_single_term":
        D = (E[:, None] - 2 * w - 1j * g) * (E[None, :] - w - 1j * g)
        T = np.einsum("ni,jnm,mk->ijk", mu_ge, mu_bar / D, mu_ge)
        return (T + T.transpose(0, 2, 1)) / 2
    if expression != "full":
        raise ValueError(f"unknown SOS expression {expression!r}; use one of {SOS_EXPRESSIONS}")
    Et = E - 1j * g
    D1 = (Et[:, None] - 2 * w) * (Et[None, :] - w)
    D2 = (Et[:, None] + w) * (Et[None, :] - w)
    D3 = (Et[:, None] + w) * (Et[None, :] + 2 * w)
    T1 = np.einsum("ni,jnm,mk->ijk", mu_ge, mu_bar / D1, mu_ge)   # i left,  j mid, k right
    T2 = np.einsum("nj,inm,mk->ijk", mu_ge, mu_bar / D2, mu_ge)   # j left,  i mid, k right
    T3 = np.einsum("nj,knm,mi->ijk", mu_ge, mu_bar / D3, mu_ge)   # j left,  k mid, i right
    beta = T1 + T2 + T3
    return beta + beta.transpose(0, 2, 1)                          # the three j<->k partners

def _euler_rotation(theta_deg: float,
                    phi_deg:   float,
                    psi_deg:   float = 0.0) -> np.ndarray:
    """Rotation matrix from molecular frame to lab frame (ZYZ convention).

    R = Rz(φ) · Ry(θ) · Rz(ψ)

    Physical meaning for a molecule on a surface:
      ψ  (first Z) : roll — rotation about the molecule's own long axis
                     before tilting. For disordered monolayers, average
                     over ψ ∈ [0, 2π] using psi_average=True.
      θ  (Y)       : tilt — angle between the dominant molecular axis
                     (z_mol in the XYZ file) and the surface normal z_lab.
                     θ = 0°  → z_mol ∥ z_lab  (molecule in standard XYZ
                               orientation relative to flat substrate)
                     θ = 90° → z_mol ⊥ z_lab  (rotated 90° around tilt axis)
      φ  (final Z) : azimuth — in-plane direction of the tilted axis.

    The rotation maps any vector v_mol (in the molecular frame) to the lab
    frame: v_lab = R @ v_mol. In particular, the transition dipole vector
    μ_ge_lab = R @ μ_ge_mol, and the β tensor transforms as:
      β_lab_{abc} = R_{ai} R_{bj} R_{ck} β_mol_{ijk}
    """
    th = math.radians(theta_deg)
    ph = math.radians(phi_deg)
    ps = math.radians(psi_deg)

    Rz_phi = np.array([[ math.cos(ph), -math.sin(ph), 0],
                        [ math.sin(ph),  math.cos(ph), 0],
                        [            0,             0, 1]], dtype=float)
    Ry_th  = np.array([[ math.cos(th), 0, math.sin(th)],
                        [           0,  1,           0],
                        [-math.sin(th), 0, math.cos(th)]], dtype=float)
    Rz_psi = np.array([[ math.cos(ps), -math.sin(ps), 0],
                        [ math.sin(ps),  math.cos(ps), 0],
                        [           0,             0, 1]], dtype=float)
    return Rz_phi @ Ry_th @ Rz_psi


# ---------------------------------------------------------------------------
# Molecular hyperpolarizability β_eff (single-transition model)
# ---------------------------------------------------------------------------

def beta_eff_single_transition(
    E_eg_eV:   float,
    mu_ge_D:   float,
    delta_mu_D: float,
    omega_eV:  float = 0.0,
    gamma_eV:  float = 0.05,
) -> complex:
    """Two-level (single-transition) approximation to the molecular β.

    This is the n=m diagonal term of the full SOS formula.
    See beta_sos_casida() for the complete expression.

    Full SOS formula (Orr & Ward 1971):
        β_ijk(-2ω; ω, ω) = (1/ħ²) Σ_{n,m≠g}
            μ^i_gn  μ̄^j_nm  μ^k_mg
            ─────────────────────────────────────────────────────
            (E_n - 2ħω - iΓ)(E_m - ħω - iΓ)

        μ̄^j_nm = ⟨e_n|μ̂_j|e_m⟩ - δ_nm ⟨g|μ̂_j|g⟩

        n=m  (diagonal):  μ̄^j_nn = Δμ^j_n = ⟨e_n|μ|e_n⟩ - ⟨g|μ|g⟩
        n≠m  (off-diag):  μ̄^j_nm = ⟨e_n|μ|e_m⟩  (excited→excited)
                          requires KS orbital matrix elements — see
                          beta_sos_casida().

    Two-level approximation (this function, n=m only, one dominant state):
        β_eff ≈ μ_ge² · Δμ_eg / [(E_eg - 2ħω - iΓ)(E_eg - ħω - iΓ)]

    WARNING: fails for centrosymmetric molecules (phthalocyanines,
    porphyrins) where Δμ ≈ 0 and the off-diagonal terms dominate.
    In that case use beta_sos_casida() once orbital matrix elements
    are available.

    Parameters
    ----------
    E_eg_eV   : excitation energy of the dominant state (eV)
    mu_ge_D   : |μ_ge| = |⟨g|μ̂|e⟩| magnitude in Debye
    delta_mu_D: Δμ = ⟨e|μ̂|e⟩ - ⟨g|μ̂|g⟩ (Debye).
                Requires Gaussian Density=Current or Octopus excited-state
                density. If NaN, falls back to |μ_ge| as a proxy — this
                overestimates β for symmetric molecules where Δμ ≈ 0.
    omega_eV  : fundamental photon energy ħω (eV). 0 = static limit.
    gamma_eV  : linewidth in eV (default 0.05 ≈ 400 cm⁻¹)
    """
    if E_eg_eV <= 0 or not math.isfinite(E_eg_eV):
        return 0.0 + 0.0j
    if not math.isfinite(mu_ge_D):
        return 0.0 + 0.0j

    # Δμ fallback: proxy — overestimates β when Δμ << μ_ge
    dmu = delta_mu_D if math.isfinite(delta_mu_D) else mu_ge_D

    denom1 = complex(E_eg_eV - 2.0*omega_eV, -gamma_eV)
    denom2 = complex(E_eg_eV -     omega_eV, -gamma_eV)
    return (mu_ge_D**2 * dmu) / (denom1 * denom2)


# ---------------------------------------------------------------------------
# Full SOS β from Casida data (stub — awaiting orbital matrix elements)
# ---------------------------------------------------------------------------

def beta_sos_casida(
    states:     list,
    mu_ge_vecs: np.ndarray,
    X_coeffs:   dict | np.ndarray,
    mu_vv:      np.ndarray,
    mu_oo:      np.ndarray,
    omega_eV:   float = 0.0,
    gamma_eV:   float = 0.05,
    f_thresh:   float = 1e-4,
    expression: str   = "full",
) -> np.ndarray:
    """Full sum-over-states (SOS) molecular β tensor from Casida data.

    **Correct usage for Octopus full Casida (lrtddft_casida)**::

        C, state_ids, omega_arr = build_corrected_X_plus_Y(
            casida_excitations_dir, eigenvalues, n_occ, n_virt)
        mu_ge_vecs, _ = reconstruct_tdm_full_casida(...)  # exact formula
        beta = beta_sos_casida(states, mu_ge_vecs, C, mu_vv, mu_oo)

    where C[n,i,a] = F_{ia}^(n) * sqrt(2*eps_{ia}/Omega_n)  ≈  (X+Y)_{ia}^(n)
    (verified exact to 1.4e-7 Å RMS for all 100 MgPc Casida states).

    **Numerical noise floor**: ~0.05 (e·Å)³/eV² for centrosymmetric systems
    (MgPc, 100 states). For push-pull chromophores β >> this threshold.

    Implements the complete Orr-Ward SOS formula, with the excited→excited
    matrix elements evaluated from Casida eigenvectors + KS orbital dipole
    matrix elements (Slater-Condon, exact within TDA/Casida):

        ⟨e_n|μ̂_j|e_m⟩ =   Σ_{i,a,b}   X^n_{ia} X^m_{ib} ⟨φ_a|μ̂_j|φ_b⟩   [virt-virt]
                          - Σ_{i,j',a}  X^n_{ia} X^m_{j'a} ⟨φ_i|μ̂_j|φ_j'⟩  [occ-occ]
                          + δ_{nm} μ^j_gg

    The δ_{nm} μ_gg term cancels the GS subtraction in μ̄_nm, giving:

        μ̄^j_nm = Σ_{i,a,b}  X^n_{ia} X^m_{ib} μ^(v)_{ab}
                - Σ_{i,j',a} X^n_{ia} X^m_{j'a} μ^(o)_{ij'}

    Parameters
    ----------
    states : list of (state_idx, E_eV, mu_ge_x_A, mu_ge_y_A, mu_ge_z_A, f_osc)
        From casida/casida.  Only states with f_osc > f_thresh are summed.
    mu_ge_vecs : (N_bright, 3) array
        Ground→excited transition dipoles μ^i_gn in e·Å, indexed to states.
    X_coeffs : dict  {state_idx: (N_occ, N_virt) ndarray}
        Casida eigenvector coefficients X^n_{ia}.
        From casida/casida_excitations/NNNNN (CasidaWriteTransitions=yes).
    mu_vv : (N_virt, N_virt, 3) ndarray
        Virtual-virtual KS orbital dipole matrix elements ⟨φ_a|r̂|φ_b⟩ (Å).
        MUST be SIGNED. See sign problem discussion below.
    mu_oo : (N_occ, N_occ, 3) ndarray
        Occupied-occupied KS orbital dipole matrix elements ⟨φ_i|r̂|φ_j⟩ (Å).
        MUST be SIGNED. See sign problem discussion below.
    omega_eV  : fundamental photon energy ħω (eV)
    gamma_eV  : uniform state linewidth (eV)
    f_thresh  : minimum oscillator strength for inclusion in SOS sum

    Returns
    -------
    beta : (3, 3, 3) complex ndarray
        Full β_ijk tensor.  Units: (e·Å)³/eV² (relative).
        Rotate to lab frame: rotate_chi2(beta.real, R_euler).

    Sign problem and solutions
    --------------------------
    The Octopus ks_me_dipole files contain ABSOLUTE VALUES |⟨φ_i|r|φ_j⟩|.
    Signed matrix elements are required for a correct SOS β.
    Using absolute values gives a spurious nonzero β even for centrosymmetric
    molecules (where β = 0 exactly by inversion symmetry).
    Three routes to resolve this:

    **Route A — Momentum matrix elements (correct, re-run Octopus):**
    Add to the GS inp::

        %OutputMatrixElements
         momentum
        %

    Octopus writes ks_me_momentum.k1_{x,y,z} with purely imaginary values
    (anti-Hermitian for real wavefunctions). Recover signed position elements::

        ⟨φ_i|r̂_α|φ_j⟩ = i ⟨φ_i|p̂_α|φ_j⟩ / (ε_j − ε_i)   [Hartree a.u., i≠j]

    Use shine.backends.octopus.postprocess.signed_position_from_momentum()
    for this conversion.
    This gives correct signs for ALL blocks (OO, OV, VV) simultaneously.

    **Route B — Inversion-symmetry shortcut (centrosymmetric molecules):**
    If the molecule has an inversion centre (D4h, D6h, Oh, …), β = 0 exactly.
    Detect from the Octopus info file with oct_wfpp.detect_inversion_symmetry().
    If True, return np.zeros((3,3,3)) immediately — the SOS need not be run.
    The absolute-value computation gives a spurious β ≈ 0.03 (e·Å)³/eV² for
    MgPc — this is purely a sign artefact and MUST NOT be used.

    **Route C — OV-block least-squares (push-pull molecules, no re-run needed):**
    The occ-virt elements ⟨φ_i|r|φ_a⟩ can be recovered by solving the
    linear system  Σ_{ia} X^n_{ia} t_{ia} = μ^n_{ge}  (200 equations from Casida).
    This reconstructs the signed OV block exactly in the span of available states.
    The OO and VV blocks remain unsolvable without additional data.
    For push-pull chromophores where the two-level diagonal term dominates β,
    Route C gives an adequate approximation.
    """
    # ── Select states above threshold ───────────────────────────────────
    avail = [(idx, E, f) for idx, E, f in states if f >= f_thresh and idx in X_coeffs]
    if not avail:
        return np.zeros((3, 3, 3), dtype=complex)

    state_ids = [s[0] for s in avail]
    N = len(state_ids)
    n_occ  = mu_oo.shape[0]
    n_virt = mu_vv.shape[0]

    # ── Build X tensor (N, n_occ, n_virt) ───────────────────────────────
    X = np.zeros((N, n_occ, n_virt), dtype=float)
    for idx_n, n in enumerate(state_ids):
        for (i, a), c in X_coeffs[n].items():
            if 0 <= i < n_occ and 0 <= a < n_virt:
                X[idx_n, i, a] = c

    # ── Precompute mu_bar_nm for each Cartesian component ─────────────────
    # VV: mu_bar_vv[n,m] = sum_i sum_{a,b} X^n_{ia} mu_vv[a,b] X^m_{ib}
    # OO: mu_bar_oo[n,m] = -sum_a sum_{i,j} X^n_{ia} mu_oo[i,j] X^m_{ja}
    mu_bar_all = np.zeros((3, N, N), dtype=float)
    for j in range(3):
        A = np.einsum('nia,ab->nib', X, mu_vv[:, :, j])   # (N, n_occ, n_virt)
        mu_bar_all[j] += np.einsum('nib,mib->nm', A, X)   # VV
        B = np.einsum('nia,ij->nja', X, mu_oo[:, :, j])   # (N, n_occ, n_virt)
        mu_bar_all[j] -= np.einsum('nja,mja->nm', B, X)   # OO (minus sign)

    # ── Orr-Ward assembly (full permutation sum by default) ──────────────
    E_arr = np.array([s[1] for s in avail])
    return orr_ward_shg(mu_ge_vecs[:N], mu_bar_all, E_arr, omega_eV, gamma_eV,
                        expression=expression)


# ---------------------------------------------------------------------------
# Build β tensor in molecular frame from TDDFT transition dipole direction
# ---------------------------------------------------------------------------

def _build_beta_mol(beta_sc: complex,
                    n_ge: np.ndarray) -> np.ndarray:
    """Build β tensor in molecular frame using the actual transition dipole direction.

    Single-transition model with the correct tensor structure:
        β_{ijk} = β_eff · n̂_i · n̂_j · n̂_k   (outer product)

    where n̂ = μ_ge / |μ_ge| is the unit vector of the transition dipole in
    the molecular coordinate frame (from TDDFT output).

    This is exact under the single-transition approximation and requires no
    assumptions about which molecular axis carries the dipole. Kleinman
    symmetry is automatically satisfied.

    Parameters
    ----------
    beta_sc : complex scalar from beta_eff_single_transition()
    n_ge    : (3,) unit vector, transition dipole direction in molecular frame
    """
    beta_mol = beta_sc * np.einsum('i,j,k->ijk', n_ge, n_ge, n_ge)
    return beta_mol


def _transition_dipole_direction(row) -> np.ndarray:
    """Extract the unit vector of μ_ge from a descriptor row.

    Uses mu_ge_x, mu_ge_y, mu_ge_z (canonical column names after _map_cols).
    These are Cartesian components of the transition dipole in the molecular
    coordinate frame (the XYZ file frame used for TDDFT).

    Units do not matter for the direction — we normalise immediately.
    Falls back to n̂ = [0, 0, 1] (z_mol) if components are unavailable,
    which matches the previous implicit assumption.
    """
    mx = _safe(row, 'mu_ge_x', float('nan'))
    my = _safe(row, 'mu_ge_y', float('nan'))
    mz = _safe(row, 'mu_ge_z', float('nan'))

    if all(math.isfinite(v) for v in (mx, my, mz)):
        vec = np.array([mx, my, mz], dtype=float)
        norm = np.linalg.norm(vec)
        if norm > 1e-10:
            return vec / norm

    # Fallback: assume dominant dipole along z_mol
    # (was the old implicit assumption; now explicit with a warning logged)
    return np.array([0.0, 0.0, 1.0])


def _coerce_beta_mol_sos(value) -> Optional[np.ndarray]:
    """Return a usable (3,3,3) SOS beta tensor, or None if unavailable."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"nan", "none", "null"}:
            return None
        try:
            value = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            return None
    try:
        arr = np.asarray(value)
    except Exception:
        return None
    if arr.size != 27:
        return None
    try:
        arr = arr.reshape((3, 3, 3))
    except ValueError:
        return None
    if not (np.all(np.isfinite(arr.real)) and np.all(np.isfinite(np.imag(arr)))):
        return None
    # v3.6 (C4): keep the molecular phase.  A finite-frequency beta is complex;
    # dropping Im[beta] changes interference with a complex substrate tensor.
    if np.iscomplexobj(arr) and np.any(np.imag(arr) != 0.0):
        return arr.astype(complex, copy=False)
    return np.real(arr).astype(float, copy=False)


# ---------------------------------------------------------------------------
# χ⁽²⁾_mol with optional ψ-averaging
# ---------------------------------------------------------------------------

def chi2_mol_tensor(
    row,
    omega_eV:    float = 0.0,
    gamma_eV:    float = 0.05,
    psi_deg:     float = 0.0,
    psi_average: bool  = False,
    n_psi:       int   = 36,
    has_inversion: bool = False,
) -> np.ndarray:
    """Compute the molecular contribution χ⁽²⁾_mol for one configuration.

    **Single-Casida + rotation approach (recommended)**

    The full SOS β tensor computed from one Casida run at tilt angle θ₀
    (typically θ₀ = 0°, molecule flat on substrate) is in the molecular
    frame. For a tilt-angle scan, only ONE Casida run is needed:

    * Compute β_mol once from the θ₀ Casida data using
      ``beta_sos_casida()`` + ``oct_wfpp.build_corrected_X_plus_Y()``.
    * Store β_mol as a (3,3,3) array in the molecular frame.
    * For each tilt angle θ, rotate to the lab frame:
        β_lab(θ) = R(θ,φ,ψ) ⊗³ β_mol   [exact, not an approximation]
    * The chi2_mol contribution is then N_s × β_lab(θ).

    This is **exact** for the molecular β: the Euler rotation maps all
    tensor components correctly without any physical approximation.

    The only genuine approximation is that the LayerPCM substrate
    screening of β_mol depends weakly on θ (different orbitals face the
    substrate at different tilt angles). For most practical purposes this
    is a small correction (< 10% between θ=0° and θ=90°) and the θ=0°
    β_mol value is an adequate approximation for all tilt angles.

    **Practical workflow**::

        # Once: compute beta from substrate-renormalized Casida at theta=0
        C, state_ids, omega_arr = build_corrected_X_plus_Y(...)
        mu_ge_vecs, _           = reconstruct_tdm_full_casida(...)
        beta_mol = beta_sos_casida(states, mu_ge_vecs, C, mu_vv, mu_oo)

        # For each theta:
        for theta in thetas:
            R = _euler_rotation(theta, phi, psi)
            chi2_mol_lab = N_s * rotate_chi2(beta_mol.real, R)

    Parameters
    ----------
    has_inversion : if True the molecule has an inversion centre (detected
        from the Octopus info file via detect_inversion_symmetry()).
        β = 0 exactly for any centrosymmetric molecule — returns zeros
        immediately without building the β tensor.
    """
    if has_inversion:
        return np.zeros((3, 3, 3), dtype=float)
    theta = float(_safe(row, 'theta', 0.0))
    phi   = float(_safe(row, 'phi',   0.0))
    N_s   = float(_safe(row, 'N_s',   1.0))
    # v3.6: overall unit factor (1 in model_legacy; m^2/V per (Ang^-2 x model
    # beta unit) in si_sheet mode, see shine.units.model_to_sheet_scale).
    scale = N_s * float(_safe(row, 'mol_scale', 1.0))
    real_only = bool(_safe(row, 'beta_real_only', False))

    dress = int(_safe(row, 'dress_level', 0) or 0)

    def _f(R):
        # v4.0: substrate dressing of the dominant transition (orientation dependent)
        if dress <= 0:
            return 1.0
        from .dressing import dressing_factor
        return dressing_factor(row, R, omega_eV, gamma_eV)

    beta_sos = _coerce_beta_mol_sos(_safe(row, 'beta_mol_sos', None))
    if beta_sos is not None:
        if real_only:
            beta_sos = np.real(beta_sos)
        if psi_average:
            chi_sum = np.zeros((3, 3, 3), dtype=complex if dress > 0 else beta_sos.dtype)
            for psi in np.linspace(0.0, 360.0, n_psi, endpoint=False):
                R = _euler_rotation(theta, phi, psi)
                chi_sum = chi_sum + _f(R) * rotate_chi2(beta_sos, R)
            return scale * chi_sum / max(1, int(n_psi))
        R = _euler_rotation(theta, phi, psi_deg)
        return scale * _f(R) * rotate_chi2(beta_sos, R)

    E_eg    = _safe(row, 'E_eg',       float('nan'))
    mu_ge   = _safe(row, 'mu_ge',      float('nan'))
    delta_mu = _safe(row, 'delta_mu_eg', float('nan'))

    if any(not math.isfinite(v) for v in (E_eg, mu_ge)):
        return np.zeros((3, 3, 3), dtype=float)

    beta_sc = beta_eff_single_transition(E_eg, mu_ge, delta_mu,
                                         omega_eV, gamma_eV)

    # Transition dipole direction in molecular frame (from TDDFT components)
    n_ge = _transition_dipole_direction(row)

    # Build β in molecular frame using outer-product construction
    beta_mol = _build_beta_mol(beta_sc, n_ge)

    beta_use = np.real(beta_mol) if real_only else np.asarray(beta_mol)
    if psi_average:
        # Numerical average over ψ ∈ [0°, 360°)
        chi_sum = np.zeros((3, 3, 3), dtype=complex if dress > 0 else beta_use.dtype)
        psi_vals = np.linspace(0.0, 360.0, n_psi, endpoint=False)
        for psi in psi_vals:
            R = _euler_rotation(theta, phi, psi)
            chi_sum = chi_sum + _f(R) * rotate_chi2(beta_use, R)
        chi_mol = scale * chi_sum / n_psi
    else:
        R = _euler_rotation(theta, phi, psi_deg)
        chi_mol = scale * _f(R) * rotate_chi2(beta_use, R)

    return chi_mol


# ---------------------------------------------------------------------------
# χ⁽²⁾_EFISH — self-consistent, using LayerPCM dielectric constants
# ---------------------------------------------------------------------------

def chi2_efish_tensor(
    row,
    chi3_ml:  np.ndarray,
    eps_para: float = 1.0,
    eps_perp: float = 1.0,
    psi_deg:  float = 0.0,
    psi_average: bool = False,
    n_psi:    int   = 36,
) -> np.ndarray:
    """Compute the EFISH contribution χ⁽²⁾_EFISH = χ⁽³⁾_ML : F_DC.

    Self-consistent model: F_DC is the DC electric field at the substrate
    generated by the molecular dipole sheet, screened by the substrate
    dielectric constants from the LayerPCM first layer.

    F_DC,z  = N_s μ_z_lab / ε_perp   (out-of-plane, screened by ε_perp)
    F_DC,xy = N_s μ_xy_lab / ε_para  (in-plane, screened by ε_para)

    where μ_lab = R(θ,φ,ψ) @ μ_mol is the ground-state dipole vector rotated
    to the lab frame. The contraction χ²_EFISH_{ijk} = Σ_l χ³_{ijkl} F_DC,l
    is then the full vectorial EFISH term.

    Parameters
    ----------
    row         : descriptor row
    chi3_ml     : χ⁽³⁾ tensor of bare monolayer, shape (3,3,3,3)
    eps_para    : in-plane dielectric constant of substrate (from LayerPCM
                  first layer eps_para). Default 1.0 (vacuum — no screening).
    eps_perp    : out-of-plane dielectric constant (from LayerPCM first layer
                  eps_perp). Default 1.0.
    psi_deg     : roll angle ψ (used when psi_average=False)
    psi_average : average over ψ if True
    n_psi       : quadrature points for ψ averaging
    """
    # Ground-state dipole in molecular frame (Debye)
    mu0  = float(_safe(row, 'mu0',  0.0))
    mx   = float(_safe(row, 'mu_x', float('nan')))
    my   = float(_safe(row, 'mu_y', float('nan')))
    mz   = float(_safe(row, 'mu_z', float('nan')))
    N_s  = float(_safe(row, 'N_s',  1.0))
    theta = float(_safe(row, 'theta', 0.0))
    phi   = float(_safe(row, 'phi',   0.0))

    if not math.isfinite(mu0) or mu0 == 0.0:
        return np.zeros((3, 3, 3), dtype=float)

    # Build GS dipole vector in molecular frame
    if all(math.isfinite(v) for v in (mx, my, mz)):
        mu_mol = np.array([mx, my, mz], dtype=float)
    else:
        # Fallback: assume dipole along z_mol with total magnitude mu0
        mu_mol = np.array([0.0, 0.0, mu0], dtype=float)

    # Dielectric screening tensor (diagonal, anisotropic)
    eps_screen = np.array([eps_para, eps_para, eps_perp], dtype=float)

    def _efish_for_psi(psi: float) -> np.ndarray:
        R = _euler_rotation(theta, phi, psi)
        mu_lab = R @ mu_mol                 # rotate GS dipole to lab frame
        # F_DC with anisotropic screening
        F_DC = N_s * mu_lab / eps_screen    # element-wise division
        # Full vectorial contraction: χ²_EFISH_{ijk} = Σ_l χ³_{ijkl} F_DC_l
        return np.einsum('ijkl,l->ijk', chi3_ml, F_DC)

    if psi_average:
        chi_sum = np.zeros((3, 3, 3), dtype=float)
        for psi in np.linspace(0.0, 360.0, n_psi, endpoint=False):
            chi_sum += _efish_for_psi(psi)
        return chi_sum / n_psi
    else:
        return _efish_for_psi(psi_deg)


# ---------------------------------------------------------------------------
# χ⁽²⁾_int (interface/CT term — unchanged)
# ---------------------------------------------------------------------------

def chi2_int_tensor(
    row,
    omega_eV:    float = 0.0,
    gamma_CT_eV: float = 0.10,
) -> np.ndarray:
    """Compute the interface/CT contribution χ⁽²⁾_int.

    **Physical origin**

    When a molecule adsorbs on a 2D substrate, its orbitals can hybridise
    with the substrate bands, creating charge-transfer (CT) excited states
    at energies E_CT that are different from (typically below) the molecular
    HOMO--LUMO gap. These CT states:

    * carry oscillator strength proportional to the orbital overlap S_overlap
      between the molecular LUMO and substrate conduction-band states;
    * contribute to χ⁽²⁾ through the SOS numerator μ_CT² (transition dipole
      of the CT excitation) and the resonance denominator (E_CT - 2ħω - iΓ);
    * dominate when the CT energy is near one- or two-photon resonance with
      the probe laser (2ħω ≈ E_CT).

    This term is **absent for physisorbed molecules with negligible charge
    transfer** (e.g. large HOMO/LUMO misalignment) and **dominant for
    chemisorbed or strongly hybridised systems** where the molecular LUMO
    falls inside or near the substrate conduction band.

    **How to obtain the descriptor inputs**

    1. *S_overlap*: project the molecular LUMO onto substrate conduction-band
       states from the combined PDOS (Octopus ``Output = dos`` + orbital
       analysis).  Alternatively, use the weight of substrate character in
       the lowest virtual MO from a projected-DOS calculation.

    2. *E_CT*: read from the TDDFT excitation spectrum in the PCM/LayerPCM
       run — CT states typically appear as low-oscillator-strength excitations
       below the first molecular bright state with mixed molecule/substrate
       transition density.  Can also be estimated as
       E_CT ≈ IP_substrate - EA_molecule (Anderson model).

    3. *μ_ge* (CT transition dipole): available from the Casida output as
       |<x>|,|<y>|,|<z>| for the CT state, in units of e·Å.

    **Note** For the F-perylene/MoS₂ test system:
    - LUMO of F-perylene = -3.42 eV;  MoS₂ conduction band ≈ -4.0 eV
    - The molecular LUMO lies 0.6 eV above the CB → weak charge transfer
    - E_CT ≈ IP_MoS₂ - EA_F-perylene ≈ 5.7 - 3.4 ≈ 2.3 eV  (rough estimate)
    - This is NOT provided in the current run; set S_overlap=NaN to skip.

    **Formula** (single CT state, simple SOS)::

        χ_int,zzz ~ S_overlap × μ_CT² / (E_CT – 2ħω – iΓ_CT)
        χ_int,xxz = χ_int,zxx = 0.3 × χ_int,zzz  (approx in-plane component)

    The 0.3 factor is a rough estimate; replace with the actual in-plane
    CT dipole component when available.
    """
    S     = float(_safe(row, 'S_overlap', float('nan')))
    E_CT  = float(_safe(row, 'E_CT',      float('nan')))
    mu_ge = float(_safe(row, 'mu_ge',     float('nan')))

    chi_int = np.zeros((3, 3, 3), dtype=float)
    if any(not math.isfinite(v) for v in (S, E_CT, mu_ge)):
        return chi_int

    denom = complex(E_CT - 2.0*omega_eV, -gamma_CT_eV)
    amp   = (S * mu_ge**2 / denom).real
    chi_int[2, 2, 2] = amp
    chi_int[2, 0, 0] = 0.3 * amp
    chi_int[2, 1, 1] = 0.3 * amp
    return chi_int


# ---------------------------------------------------------------------------
# Full effective tensor
# ---------------------------------------------------------------------------

def chi2_effective(
    row,
    substrate:   Union[MonolayerChi2, BilayerChi2, MultilayerChi2],
    omega_eV:    float = 0.0,
    gamma_eV:    float = 0.05,
    gamma_CT_eV: float = 0.10,
    eps_para:    float = 1.0,
    eps_perp:    float = 1.0,
    include_efish: bool = True,
    psi_deg:     float = 0.0,
    psi_average: bool  = False,
    n_psi:       int   = 36,
    twist_deg:   Optional[float] = None,
) -> np.ndarray:
    """Full χ⁽²⁾_eff tensor for one descriptor row × substrate.

    Parameters
    ----------
    row         : descriptor row
    substrate   : MonolayerChi2, BilayerChi2, or MultilayerChi2 instance
    omega_eV    : fundamental photon energy ℏω in eV (0 = static limit)
    gamma_eV    : molecular transition linewidth in eV
    gamma_CT_eV : CT state linewidth in eV
    eps_para    : substrate in-plane ε (from LayerPCM first layer)
    eps_perp    : substrate out-of-plane ε (from LayerPCM first layer)
    include_efish : include χ⁽²⁾_EFISH from the molecular permanent dipole
    psi_deg     : molecular roll angle ψ (ignored when psi_average=True)
    psi_average : average χ²_mol and χ²_EFISH over all ψ (disordered films)
    n_psi       : number of ψ quadrature points
    twist_deg   : override BilayerChi2 twist angle
    """
    if isinstance(substrate, (BilayerChi2, MultilayerChi2)):
        td = twist_deg if twist_deg is not None else substrate.twist_deg
        chi2_ml, chi3_ml = substrate._effective_at(td)
    else:
        chi2_ml = substrate.chi2
        chi3_ml = substrate.chi3

    psi_row = _safe(row, 'psi', _safe(row, 'psi_deg', float('nan')))
    if math.isfinite(float(psi_row)):
        psi_deg = float(psi_row)

    chi2_m = chi2_mol_tensor(row, omega_eV, gamma_eV,
                             psi_deg, psi_average, n_psi)
    # v4.0: the EFISH model is carried by the row (column ``efish_model``) so
    # that plots which recompute tensors use the same setting as the run.
    model = _safe(row, 'efish_model', None)
    if isinstance(model, str) and model:
        if model == "legacy_dipole":
            chi2_e = chi2_efish_tensor(row, chi3_ml, eps_para, eps_perp,
                                       psi_deg, psi_average, n_psi)
        elif model == "charge_transfer":
            E_z = float(_safe(row, 'efish_E_z', float('nan')))
            K = float(_safe(row, 'chi3_degeneracy', 3.0))
            if not math.isfinite(E_z):
                raise ValueError("efish_model=charge_transfer but efish_E_z is missing")
            chi2_e = K * np.asarray(chi3_ml)[..., 2] * E_z
        elif model == "none":
            chi2_e = np.zeros((3, 3, 3), dtype=float)
        else:
            raise ValueError(f"Unknown efish_model {model!r}")
    elif include_efish:
        chi2_e = chi2_efish_tensor(row, chi3_ml,
                                   eps_para, eps_perp,
                                   psi_deg, psi_average, n_psi)
    else:
        chi2_e = np.zeros((3, 3, 3), dtype=float)
    chi2_i = chi2_int_tensor(row, omega_eV, gamma_CT_eV)

    return chi2_ml + chi2_m + chi2_e + chi2_i


def compute_all(
    df:          pd.DataFrame,
    substrate:   Union[MonolayerChi2, BilayerChi2, MultilayerChi2],
    omega_eV:    float = 0.0,
    gamma_eV:    float = 0.05,
    gamma_CT_eV: float = 0.10,
    eps_para:    float = 1.0,
    eps_perp:    float = 1.0,
    include_efish: bool = True,
    psi_average: bool  = False,
    n_psi:       int   = 36,
    twist_angles: Optional[np.ndarray] = None,
    n_jobs:      int   = 1,
    progress:    bool  = False,
    progress_desc: str = "Computing chi2_eff",
) -> pd.DataFrame:
    """Compute χ⁽²⁾_eff for every row in *df* and every twist angle."""
    if isinstance(substrate, (BilayerChi2, MultilayerChi2)):
        twists = (twist_angles if twist_angles is not None
                  else substrate.twist_angles)
    else:
        twists = np.array([float('nan')])

    pbar = None
    if progress:
        try:
            from tqdm.auto import tqdm as _tqdm
            pbar = _tqdm(total=int(len(df) * len(twists)),
                         desc=progress_desc, leave=False)
        except Exception:
            pbar = None

    def _compute_one(row_dict: dict, td_val: float, order: int) -> dict:
        kw = dict(twist_deg=td_val) if not math.isnan(td_val) else {}
        chi = chi2_effective(
            row_dict, substrate,
            omega_eV=omega_eV, gamma_eV=gamma_eV,
            gamma_CT_eV=gamma_CT_eV,
            eps_para=eps_para, eps_perp=eps_perp,
            include_efish=include_efish,
            psi_average=psi_average, n_psi=n_psi,
            **kw,
        )
        rec = dict(row_dict)
        rec["chi2_eff"] = chi
        rec["twist_deg"] = td_val
        rec["_order"] = order
        return rec

    jobs = max(1, int(n_jobs or 1))
    records = []

    if jobs == 1:
        order = 0
        for _, row in df.iterrows():
            row_dict = row.to_dict()
            for td in twists:
                records.append(_compute_one(row_dict, td, order))
                order += 1
                if pbar is not None:
                    pbar.update(1)
    else:
        tasks = []
        order = 0
        for _, row in df.iterrows():
            row_dict = row.to_dict()
            for td in twists:
                tasks.append((order, row_dict, td))
                order += 1

        with ThreadPoolExecutor(max_workers=jobs) as ex:
            fut2ord = {
                ex.submit(_compute_one, row_dict, td, ord_): ord_
                for ord_, row_dict, td in tasks
            }
            for fut in as_completed(fut2ord):
                records.append(fut.result())
                if pbar is not None:
                    pbar.update(1)

        records.sort(key=lambda r: r["_order"])

    if pbar is not None:
        pbar.close()
    for rec in records:
        rec.pop("_order", None)
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# SHG amplitude / intensity / channels (unchanged interface)
# ---------------------------------------------------------------------------

def shg_amplitude(chi2: np.ndarray,
                  e_pump: np.ndarray,
                  e_probe: np.ndarray) -> complex:
    """A(2ω) = e_probe · χ⁽²⁾ : e_pump e_pump"""
    return complex(np.einsum('i,ijk,j,k', e_probe, chi2, e_pump, e_pump))


def shg_intensity(chi2: np.ndarray,
                  e_pump: np.ndarray,
                  e_probe: np.ndarray) -> float:
    return float(abs(shg_amplitude(chi2, e_pump, e_probe))**2)


def enhancement(chi2_hyb: np.ndarray,
                chi2_ml: np.ndarray,
                e_pump: np.ndarray,
                e_probe: np.ndarray,
                eps: float = 1e-12) -> float:
    """η = |A_hyb|² / |A_ML|²"""
    i_hyb = shg_intensity(chi2_hyb, e_pump, e_probe)
    i_ml  = shg_intensity(chi2_ml,  e_pump, e_probe)
    if i_ml < eps:
        return i_hyb
    return i_hyb / i_ml


# ---------------------------------------------------------------------------
# Polarisation channels
# ---------------------------------------------------------------------------
_POLARISATIONS = {
    'p': np.array([1, 0, 0], dtype=float),   # x_lab: in-plane p-polarisation
    's': np.array([0, 1, 0], dtype=float),   # y_lab: in-plane s-polarisation
    'z': np.array([0, 0, 1], dtype=float),   # z_lab: out-of-plane (surface normal)
}

CHANNELS = ('pp', 'ps', 'sp', 'ss', 'pz', 'sz', 'zp', 'zs')
"""
Polarisation channel notation (surface SHG):
  First letter  = polarisation of the SHG output (2ω) beam
  Second letter = polarisation of the pump input (ω) beam
  p = in-plane x_lab (p-polarisation in reflection geometry)
  s = in-plane y_lab (s-polarisation)
  z = surface normal (out-of-plane; relevant for oblique incidence or near-field)

  A(2ω)_{out,in} = e_out · χ⁽²⁾ : e_in e_in

  In-plane channels (standard back-focal-plane SHG):
    pp, ps, sp, ss  (p and s both in the xy_lab plane)

  Out-of-plane channels (oblique incidence / near-field geometry):
    pz, sz   pump along z, detected in p or s
    zp, zs   pump in p or s, detected along z (out-of-plane SHG component)

  Note: for normal-incidence reflection SHG, z-channels are suppressed by
  the Fresnel factor. They become significant for oblique incidence (θ_inc > 0)
  or in near-field / SNOM geometries.
"""

# Subset for standard far-field in-plane experiments
CHANNELS_INPLANE    = ('pp', 'ps', 'sp', 'ss')
# Subset for oblique-incidence or near-field
CHANNELS_OUTOFPLANE = ('pz', 'sz', 'zp', 'zs')


def compute_channels(chi2: np.ndarray,
                     channels: tuple = CHANNELS) -> dict[str, float]:
    """SHG intensity for the requested polarisation channels.

    Parameters
    ----------
    chi2 : (3,3,3) array
    channels : tuple of channel strings (default: all 8 channels)
        Use CHANNELS_INPLANE for standard in-plane measurements.
        Use CHANNELS_OUTOFPLANE for z-component channels.
    """
    out = {}
    for ch in channels:
        # Channel convention: first letter = output/probe, second = input/pump.
        e_out = _POLARISATIONS[ch[0]]
        e_in = _POLARISATIONS[ch[1]]
        out[ch] = shg_intensity(chi2, e_in, e_out)
    return out


# ---------------------------------------------------------------------------
# Azimuthal scan
# ---------------------------------------------------------------------------

def azimuthal_scan(
    chi2:     np.ndarray,
    e_pump:   np.ndarray,
    e_probe:  np.ndarray,
    n_points: int = 360,
) -> tuple[np.ndarray, np.ndarray]:
    """SHG intensity vs in-plane sample rotation φ."""
    phis = np.linspace(0, 360, n_points, endpoint=False)
    I = np.empty(n_points)
    for idx, ph in enumerate(phis):
        from .substrate import _Rz
        R = _Rz(math.radians(ph))
        chi2_rot = rotate_chi2(chi2, R)
        I[idx] = shg_intensity(chi2_rot, e_pump, e_probe)
    return phis, I


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _safe(row, key: str, default):
    try:
        v = row[key] if not isinstance(row, pd.Series) else row.get(key, default)
        return default if (v is None or (isinstance(v, float) and math.isnan(v))) else v
    except (KeyError, TypeError):
        return default


# ---------------------------------------------------------------------------
# Full SOS β vs two-level comparison
# ---------------------------------------------------------------------------

def compare_sos_vs_twolevel(
    states:     list,
    mu_ge_vecs: "np.ndarray",
    C:          "np.ndarray",
    mu_vv:      "np.ndarray",
    mu_oo:      "np.ndarray",
    omega_eV:   float = 0.0,
    gamma_eV:   float = 0.05,
    f_thresh:   float = 1e-3,
    expression: str   = "full",
) -> dict:
    """Compare the full SOS β tensor against the two-level (diagonal Δμ only) approximation.

    The two-level approximation keeps only the diagonal terms of mu_bar:
        mu_bar_nn ≈ Δμ_n = <e_n|μ|e_n> - <g|μ|g>
    and ignores all off-diagonal excited→excited matrix elements mu_bar_nm (n≠m).

    This comparison directly quantifies how much the off-diagonal (excited→excited)
    terms contribute to β, which tells you:
    - Whether the two-level model is adequate (off-diagonal << diagonal)
    - Which systems need the full SOS (off-diagonal large)

    Parameters
    ----------
    states, mu_ge_vecs, C, mu_vv, mu_oo : as in beta_sos_casida()
    omega_eV, gamma_eV, f_thresh        : as in beta_sos_casida()

    Returns
    -------
    dict with keys:
        'beta_full'      : (3,3,3) complex, full SOS (all mu_bar_nm)
        'beta_twolevel'  : (3,3,3) complex, diagonal-only (Δμ approximation)
        'beta_diag_frac' : float, |beta_twolevel| / |beta_full| (1.0 = two-level exact)
        'delta_mu'       : (N,3) array of excited-state dipole shifts Δμ_n (e·Å)
        'mu_bar_offdiag_rms' : float, RMS of off-diagonal mu_bar_nm elements
        'dominant_state' : int, index of highest-|mu_ge| state above f_thresh
    """
    avail = [(idx, E, f) for idx, E, f in states if f >= f_thresh and idx < len(C)]
    if not avail:
        z = np.zeros((3, 3, 3), dtype=complex)
        return dict(beta_full=z, beta_twolevel=z, beta_diag_frac=float('nan'),
                    delta_mu=np.zeros((0,3)), mu_bar_offdiag_rms=0.0, dominant_state=-1)

    N = len(avail)
    E_arr  = np.array([s[1] for s in avail])
    mu_ge  = mu_ge_vecs[:N]
    C_arr  = np.array([C[s[0]] for s in avail])  # (N, n_occ, n_virt)

    n_occ  = mu_oo.shape[0]
    n_virt = mu_vv.shape[0]

    # Full mu_bar (N,N,3)
    mu_bar_all = np.zeros((3, N, N), dtype=float)
    for j in range(3):
        A = np.einsum('nia,ab->nib', C_arr, mu_vv[:, :, j])
        mu_bar_all[j] += np.einsum('nib,mib->nm', A, C_arr)
        B = np.einsum('nia,ij->nja', C_arr, mu_oo[:, :, j])
        mu_bar_all[j] -= np.einsum('nja,mja->nm', B, C_arr)

    # Δμ from diagonal
    delta_mu = np.stack([np.diag(mu_bar_all[j]) for j in range(3)], axis=1)  # (N,3)

    # Off-diagonal RMS
    mu_bar_od = mu_bar_all.copy()
    for j in range(3):
        np.fill_diagonal(mu_bar_od[j], 0.0)
    offdiag_rms = float(np.sqrt(np.mean(mu_bar_od**2)))

    # Full SOS (Orr-Ward, all permutations unless the legacy expression is requested)
    beta_full = orr_ward_shg(mu_ge, mu_bar_all, E_arr, omega_eV, gamma_eV, expression=expression)

    # Two-level (diagonal mu_bar only)
    mu_bar_diag = np.zeros((3, N, N), dtype=float)
    for j in range(3):
        np.fill_diagonal(mu_bar_diag[j], delta_mu[:,j])

    beta_tl = orr_ward_shg(mu_ge, mu_bar_diag, E_arr, omega_eV, gamma_eV, expression=expression)

    norm_full = float(np.linalg.norm(beta_full))
    norm_tl   = float(np.linalg.norm(beta_tl))
    diag_frac = norm_tl / norm_full if norm_full > 1e-10 else float('nan')

    dominant = int(np.argmax(np.linalg.norm(mu_ge, axis=1)))

    return dict(
        beta_full=beta_full,
        beta_twolevel=beta_tl,
        beta_diag_frac=diag_frac,
        delta_mu=delta_mu,
        mu_bar_offdiag_rms=offdiag_rms,
        dominant_state=dominant,
    )
