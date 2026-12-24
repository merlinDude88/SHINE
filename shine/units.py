"""shine.units
=================
Unit conversions used by SHINE (new in v3.6).

Conventions
-----------
* Molecular hyperpolarisabilities are in the **Taylor convention**
  (mu = mu0 + alpha F + 1/2 beta F F + ...), which is what Gaussian, Octopus
  and the Orr-Ward sum-over-states in :func:`shine.chi2.tensor.orr_ward_shg`
  use.  No 1/2 (perturbation-series) factors are applied here.
* SHINE's internal molecular unit is ``(e*Ang)^3/eV^2`` ("model beta unit").
* Sheet (2D) susceptibilities are in m^2/V; bulk susceptibilities in pm/V.
  A 2D sheet value is a bulk value times an effective thickness L.
* Surface densities ``N_s`` are given in Ang^-2 inside SHINE.

Absolute scale of the hybrid model
----------------------------------
In ``units: si_sheet`` mode the molecular term is the sheet susceptibility of
a dipole layer,  chi2_sheet = N_s * beta / eps0  (N_s in m^-2, beta in
C m^3 V^-2), and the substrate tensor must also be a sheet value in m^2/V.
In ``units: model_legacy`` mode (published paper, SHINE <= 3.5) beta is used
in (e*Ang)^3/eV^2 times N_s in Ang^-2 and added to a substrate tensor that is
normalised to chi_yyy = 1; the molecule/substrate ratio then has no absolute
meaning.  :func:`model_to_sheet_scale` gives the factor that maps one model
unit to m^2/V.
"""
from __future__ import annotations

import math

import numpy as np

# CODATA 2018 constants (SI)
E_CHARGE = 1.602176634e-19          # C
EPS0 = 8.8541878128e-12             # F/m
BOHR = 0.529177210903e-10           # m
HARTREE_EV = 27.211386245988        # eV
ANG = 1.0e-10                       # m
COULOMB_EV_ANG = 14.399645478425668  # e^2/(4 pi eps0) in eV*Ang

# Atomic unit of first hyperpolarisability: e^3 a0^3 / Eh^2 (C^3 m^3 J^-2 = C m^3 V^-2)
BETA_AU_SI = E_CHARGE**3 * BOHR**3 / (HARTREE_EV * E_CHARGE) ** 2
# Atomic unit in esu (statvolt^-1 cm^4): 8.6392e-33
BETA_AU_ESU = 8.639418e-33
# Model unit (e*Ang)^3/eV^2 in SI: e*Ang^3/V^2
BETA_MODEL_SI = E_CHARGE * ANG**3
# Model unit in atomic units (~4996.9)
BETA_MODEL_AU = BETA_MODEL_SI / BETA_AU_SI
# Octopus hyperpolarisability printed in Ang^5 (eV_Angstrom units):
# 1 (e*Ang)^3/eV^2 = (e^2/4 pi eps0 [eV Ang])^2 Ang^5 / e  -> 207.35 Ang^5
BETA_MODEL_ANG5 = COULOMB_EV_ANG**2

_BETA_TO_MODEL = {
    "model": 1.0,
    "(eang)^3/ev^2": 1.0,
    "e3a3/ev2": 1.0,
    "au": 1.0 / BETA_MODEL_AU,
    "a.u.": 1.0 / BETA_MODEL_AU,
    "esu": BETA_AU_ESU**-1 / BETA_MODEL_AU,
    "1e-30esu": 1.0e-30 / BETA_AU_ESU / BETA_MODEL_AU,
    "si": 1.0 / BETA_MODEL_SI,
    "cm3/v2": 1.0 / BETA_MODEL_SI,
    "ang5": 1.0 / BETA_MODEL_ANG5,
    "a^5": 1.0 / BETA_MODEL_ANG5,
}


def _key(unit: str) -> str:
    k = str(unit).strip().lower().replace(" ", "").replace("**", "^")
    k = k.replace("å", "a").replace("angstrom", "ang")
    aliases = {"bohr": "au", "atomic": "au", "hartree": "au", "c^3m^3j^-2": "si",
               "cm^3/v^2": "si", "cm3v-2": "si", "10^-30esu": "1e-30esu",
               "ang^5": "ang5", "a5": "ang5", "(e*ang)^3/ev^2": "model",
               "(ea)^3/ev^2": "model"}
    return aliases.get(k, k)


def beta_to_model(value, unit: str):
    """Convert a hyperpolarisability (scalar or array) to (e*Ang)^3/eV^2."""
    k = _key(unit)
    if k not in _BETA_TO_MODEL:
        raise ValueError(f"Unknown beta unit {unit!r}; known: {sorted(_BETA_TO_MODEL)}")
    return np.asarray(value) * _BETA_TO_MODEL[k]


def beta_from_model(value, unit: str):
    """Convert from (e*Ang)^3/eV^2 to *unit*."""
    k = _key(unit)
    if k not in _BETA_TO_MODEL:
        raise ValueError(f"Unknown beta unit {unit!r}; known: {sorted(_BETA_TO_MODEL)}")
    return np.asarray(value) / _BETA_TO_MODEL[k]


# ---------------------------------------------------------------------------
# Coverage and sheet susceptibilities
# ---------------------------------------------------------------------------

def coverage_to_ang2(value: float, unit: str = "ang^-2") -> float:
    """Surface density in Ang^-2 from Ang^-2, nm^-2, m^-2 or cm^-2."""
    k = str(unit).strip().lower().replace(" ", "").replace("**", "^").replace("å", "a")
    fac = {"ang^-2": 1.0, "a^-2": 1.0, "1/ang2": 1.0, "nm^-2": 1e-2, "1/nm2": 1e-2,
           "m^-2": 1e-20, "1/m2": 1e-20, "cm^-2": 1e-16, "1/cm2": 1e-16}
    if k not in fac:
        raise ValueError(f"Unknown coverage unit {unit!r}")
    return float(value) * fac[k]


def chi2_sheet_from_beta(beta_model, N_s_ang2: float):
    """Sheet chi2 (m^2/V) of a dipole layer: N_s * beta / eps0.

    *beta_model* in (e*Ang)^3/eV^2 (scalar or tensor), *N_s_ang2* in Ang^-2.
    """
    return np.asarray(beta_model) * model_to_sheet_scale(N_s_ang2)


def model_to_sheet_scale(N_s_ang2: float = 1.0) -> float:
    """m^2/V per (model beta unit x N_s in Ang^-2).

    One (e*Ang)^3/eV^2 at N_s = 1 Ang^-2 is 1.8095e-18 m^2/V; at 1 nm^-2 it is
    1.8095e-20 m^2/V.
    """
    return float(N_s_ang2) * 1.0e20 * BETA_MODEL_SI / EPS0


def bulk_to_sheet(chi2_pm_per_V, thickness_ang: float):
    """Bulk chi2 in pm/V times an effective thickness -> sheet chi2 in m^2/V."""
    if not (thickness_ang and math.isfinite(float(thickness_ang)) and float(thickness_ang) > 0):
        raise ValueError("thickness_ang must be a positive number (cell height L_z in Ang)")
    return np.asarray(chi2_pm_per_V) * 1.0e-12 * float(thickness_ang) * ANG


def sheet_to_bulk(chi2_m2_per_V, thickness_ang: float):
    """Inverse of :func:`bulk_to_sheet` (m^2/V -> pm/V)."""
    return np.asarray(chi2_m2_per_V) / (1.0e-12 * float(thickness_ang) * ANG)


UNIT_MODES = ("si_sheet", "model_legacy")


def normalise_unit_mode(value) -> str:
    k = str(value or "").strip().lower().replace("-", "_")
    aliases = {"si": "si_sheet", "sheet": "si_sheet", "si_sheet": "si_sheet",
               "legacy": "model_legacy", "model": "model_legacy",
               "model_legacy": "model_legacy", "relative": "model_legacy"}
    if k not in aliases:
        raise ValueError(f"chi2.units must be one of {UNIT_MODES}; got {value!r}")
    return aliases[k]
