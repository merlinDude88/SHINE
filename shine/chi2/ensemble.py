"""shine.chi2.ensemble
=======================
Ensemble averaging of the interface chi2 (v4.0).

A measured SHG signal comes from a spot that usually contains many molecular
domains.  Which average is appropriate depends on how the molecules sit:

``single``          one domain (the bare model of SHINE <= 3.6).
``domains``         epitaxial domains related by the z-preserving symmetry
                    operations of the substrate (C3v for D3h/D3d/C3v
                    substrates, C6v for D6h/C6v).  The substrate tensor is
                    invariant under these operations; the molecular tensor is
                    not, so each domain adds g . chi_mol.
``random_azimuth``  no epitaxy: molecules uniformly distributed in azimuth.
                    For a purely in-plane rank-3 tensor this averages to zero,
                    so the in-plane molecule/substrate cross term vanishes.

``tilt_sigma_deg`` / ``roll_sigma_deg`` add Gaussian distributions of the
tilt (theta) and roll (psi) angles around the nominal values (Gauss-Hermite
quadrature).

``coherent: true`` averages amplitudes (domains smaller than the coherence
area, the usual case for a focused beam on molecular domains);
``coherent: false`` averages intensities (domains much larger than the spot
region that interferes).  Note <|A|^2> >= |<A>|^2.

Convention: SHINE's D3h/C3v presets have chi_yyy as the nonzero in-plane
component, so the vertical mirror planes are normal to x (yz plane) at
orientation 0.  ``mirror_normal_deg`` sets the first mirror normal relative
to the lab x axis (substrate ``orientation_deg`` is added automatically).
"""
from __future__ import annotations

import math
from typing import Iterable, Optional

import numpy as np

from .substrate import _Rz, rotate_chi2

ENSEMBLE_MODES = ("single", "domains", "random_azimuth")

_SURFACE_GROUP = {
    "C1": (1, False), "CS": (1, True), "C3": (3, False), "C3V": (3, True),
    "D3H": (3, True), "D3D": (3, True), "D3": (3, False), "C6": (6, False),
    "C6V": (6, True), "D6H": (6, True), "D6": (6, False), "C3H": (3, False),
    "C2V": (2, True), "D2H": (2, True), "C4V": (4, True), "D4H": (4, True),
}


def _mirror(normal_deg: float) -> np.ndarray:
    a = math.radians(normal_deg)
    n = np.array([math.cos(a), math.sin(a), 0.0])
    return np.eye(3) - 2.0 * np.outer(n, n)


def surface_group_ops(point_group: str, mirror_normal_deg: float = 0.0) -> list[np.ndarray]:
    """z-preserving operations of a substrate point group (proper C_n about z
    plus vertical mirrors).  These map the substrate onto itself and relate
    equivalent adsorption domains."""
    pg = str(point_group).strip().upper().replace("_", "")
    if pg not in _SURFACE_GROUP:
        raise ValueError(f"No surface group for point group {point_group!r}; "
                         f"known: {sorted(_SURFACE_GROUP)}")
    n, mirrors = _SURFACE_GROUP[pg]
    ops = [_Rz(2.0 * math.pi * k / n) for k in range(n)]
    if mirrors:
        ops += [_mirror(mirror_normal_deg + 180.0 * k / n) for k in range(n)]
    return ops


def azimuth_ops(n: int = 72) -> list[np.ndarray]:
    """Uniform rotations about z (exact for rank-3 tensors when n >= 4)."""
    return [_Rz(2.0 * math.pi * k / int(n)) for k in range(int(n))]


def group_average(chi: np.ndarray, ops: Iterable[np.ndarray]) -> np.ndarray:
    ops = list(ops)
    return sum(rotate_chi2(chi, g) for g in ops) / len(ops)


def gauss_hermite_nodes(center: float, sigma: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and normalised weights for a Gaussian N(center, sigma^2)."""
    if sigma <= 0 or n <= 1:
        return np.array([float(center)]), np.array([1.0])
    x, w = np.polynomial.hermite_e.hermegauss(int(n))
    return center + sigma * x, w / w.sum()


def orientation_samples(theta: float, phi: float, psi: float,
                        tilt_sigma_deg: float = 0.0, roll_sigma_deg: float = 0.0,
                        n_quad: int = 7) -> list[tuple[float, float, float, float]]:
    """(theta, phi, psi, weight) samples for Gaussian tilt/roll disorder."""
    th, wt = gauss_hermite_nodes(theta, float(tilt_sigma_deg), n_quad)
    ps, wp = gauss_hermite_nodes(psi, float(roll_sigma_deg), n_quad)
    return [(float(a), float(phi), float(b), float(wa * wb))
            for a, wa in zip(th, wt) for b, wb in zip(ps, wp)]


def ensemble_members(row: dict, substrate, chi2_effective_kwargs: dict,
                     mode: str = "single", coherent: bool = True,
                     tilt_sigma_deg: float = 0.0, roll_sigma_deg: float = 0.0,
                     n_quad: int = 7, n_azimuth: int = 72,
                     mirror_normal_deg: Optional[float] = None) -> list[tuple[np.ndarray, float]]:
    """Return [(chi_eff_member, weight)] for one descriptor row.

    Each member is chi_sub + g . (chi_eff(orientation) - chi_sub): the
    adsorbate part (molecule, EFISH, CT) is transformed, the substrate is not.
    """
    from .tensor import chi2_effective
    mode = str(mode).strip().lower()
    if mode not in ENSEMBLE_MODES:
        raise ValueError(f"ensemble.mode must be one of {ENSEMBLE_MODES}; got {mode!r}")
    chi_sub = np.asarray(substrate.chi2)
    if mode == "single":
        ops = [np.eye(3)]
    elif mode == "domains":
        ori = float(getattr(substrate, "orientation_deg", 0.0) or 0.0)
        mn = (0.0 if mirror_normal_deg is None else float(mirror_normal_deg)) + ori
        ops = surface_group_ops(getattr(substrate, "point_group", "C1"), mn)
    else:
        ops = azimuth_ops(n_azimuth)
    theta = float(row.get("theta", 0.0))
    phi = float(row.get("phi", 0.0))
    psi = row.get("psi", 0.0)
    psi = float(psi) if psi is not None and math.isfinite(float(psi)) else 0.0
    members = []
    for th, ph, ps, w in orientation_samples(theta, phi, psi, tilt_sigma_deg, roll_sigma_deg, n_quad):
        r = dict(row, theta=th, phi=ph, psi=ps)
        ads = chi2_effective(r, substrate, **chi2_effective_kwargs) - chi_sub
        for g in ops:
            members.append((chi_sub + rotate_chi2(ads, g), w / len(ops)))
    if coherent:
        tot = sum(w * c for c, w in members)
        return [(tot, 1.0)]
    return members


def azimuthal_patterns(members: list[tuple[np.ndarray, float]], channels=("pp", "ss"),
                       n_phi: int = 360) -> tuple[np.ndarray, dict]:
    """Sample-rotation patterns I_ch(phi) = sum_m w_m |e_out . R(phi) chi_m : e_in e_in|^2."""
    from .tensor import _POLARISATIONS
    phis = np.linspace(0.0, 360.0, int(n_phi), endpoint=False)
    Rs = [_Rz(math.radians(p)) for p in phis]
    out = {}
    for ch in channels:
        e_out, e_in = _POLARISATIONS[ch[0]], _POLARISATIONS[ch[1]]
        I = np.zeros(len(phis))
        for chi, w in members:
            for i, R in enumerate(Rs):
                a = np.einsum("i,ijk,j,k", e_out, rotate_chi2(chi, R), e_in, e_in)
                I[i] += w * abs(a) ** 2
        out[ch] = I
    return phis, out
