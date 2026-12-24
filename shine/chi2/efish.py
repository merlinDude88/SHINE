"""shine.chi2.efish
====================
Field-induced (EFISH) contribution to the interface chi2, version 2 (v4.0).

chi2_EFISH,ijk = K * sum_l chi3_ijkl(-2w; w, w, 0) * E_DC,l

with K the degeneracy factor of the chosen chi3 convention (K = 3 in the
Boyd convention for two degenerate optical fields and one static field).

Why the legacy model is replaced
--------------------------------
SHINE <= 3.6 used F = N_s * mu / eps (``legacy_dipole``).  This is a surface
dipole density, not a field (it lacks 1/eps0 and a length), and more
fundamentally a laterally uniform layer of *neutral* dipoles produces no
macroscopic (q = 0) static field outside the layer: each point dipole's flux
through any plane not containing it integrates to zero, and image dipoles in a
dielectric slab do not change that.  The legacy term therefore has no
physical counterpart at q = 0.  It is kept only to reproduce published runs.

Models
------
``none``             no EFISH term (default from v4.0).
``charge_transfer``  ground-state charge transfer Delta_q per molecule
                     (molecule positive for Delta_q > 0) forms a charge sheet
                     sigma = N_s * Delta_q * e above the substrate, with the
                     countercharge inside the substrate.  The field in the
                     substrate is along z; its average over the substrate
                     thickness depends on where the countercharge sits
                     (``countercharge``):
                       uniform : spread evenly through the layer -> <E_z> = -sigma/(2 eps0 eps_perp)
                       bottom  : at the far side                  -> <E_z> = -sigma/(eps0 eps_perp)
                       top     : at the near surface (metal-like) -> <E_z> = 0
                     Requires an absolute substrate chi3 (m^3/V^2, sheet).
``legacy_dipole``    the SHINE <= 3.6 expression (model units only).
"""
from __future__ import annotations

import math

import numpy as np

from ..units import E_CHARGE, EPS0

EFISH_MODELS = ("none", "charge_transfer", "legacy_dipole")
COUNTERCHARGE = {"uniform": 0.5, "bottom": 1.0, "top": 0.0}


def normalise_model(value) -> str:
    k = str(value or "none").strip().lower().replace("-", "_")
    aliases = {"off": "none", "false": "none", "no": "none", "none": "none",
               "ct": "charge_transfer", "charge_transfer": "charge_transfer",
               "legacy": "legacy_dipole", "dipole": "legacy_dipole",
               "legacy_dipole": "legacy_dipole", "true": "legacy_dipole"}
    if k not in aliases:
        raise ValueError(f"efish.model must be one of {EFISH_MODELS}; got {value!r}")
    return aliases[k]


def charge_transfer_field_z(N_s_ang2: float, delta_q_e: float, eps_perp: float,
                            countercharge: str = "uniform") -> float:
    """Average static field E_z (V/m) inside the substrate from charge transfer.

    *N_s_ang2* molecules per Ang^2, *delta_q_e* charge on each molecule in units
    of e (positive: electrons moved to the substrate), *eps_perp* the substrate
    out-of-plane dielectric constant.  The field points from the positive
    molecular sheet into the substrate, i.e. along -z for delta_q > 0.
    """
    cc = str(countercharge).strip().lower()
    if cc not in COUNTERCHARGE:
        raise ValueError(f"countercharge must be one of {sorted(COUNTERCHARGE)}; got {countercharge!r}")
    if not (eps_perp and float(eps_perp) > 0):
        raise ValueError("eps_perp must be positive")
    sigma = float(N_s_ang2) * 1.0e20 * float(delta_q_e) * E_CHARGE      # C/m^2
    return -COUNTERCHARGE[cc] * sigma / (EPS0 * float(eps_perp))


def dipole_layer_field_q0(*_args, **_kwargs) -> float:
    """Macroscopic (q = 0) field of a uniform neutral dipole layer: zero."""
    return 0.0


def chi2_from_field(chi3: np.ndarray, E_dc, degeneracy: float = 3.0) -> np.ndarray:
    """K * chi3_ijkl E_l for a static field vector (or a scalar E_z)."""
    E = np.asarray(E_dc, dtype=float)
    if E.ndim == 0:
        E = np.array([0.0, 0.0, float(E)])
    return float(degeneracy) * np.einsum("ijkl,l->ijk", np.asarray(chi3), E)


def resolve_delta_q(efish_cfg: dict, df) -> np.ndarray:
    """Delta_q per row: YAML ``efish.delta_q`` (scalar or {mol_id: value}) >
    descriptor column ``delta_q`` > error."""
    import fnmatch
    spec = efish_cfg.get("delta_q")
    if spec is None:
        if "delta_q" in df.columns and df["delta_q"].notna().all():
            return df["delta_q"].to_numpy(dtype=float)
        raise ValueError("efish.model=charge_transfer needs efish.delta_q (e per molecule, scalar "
                         "or per molecule) or a descriptor column delta_q")
    if not isinstance(spec, dict):
        return np.full(len(df), float(spec))
    out = []
    for mid in df["mol_id"].astype(str):
        if mid in spec:
            out.append(float(spec[mid]))
            continue
        hits = [k for k in spec if fnmatch.fnmatchcase(mid, str(k))]
        if len(hits) != 1:
            raise ValueError(f"efish.delta_q: no unique entry for molecule {mid!r}")
        out.append(float(spec[hits[0]]))
    return np.asarray(out, dtype=float)


def field_magnitude_note(E_z: float) -> str:
    return f"{E_z:.3e} V/m ({E_z * 1e-9:+.4f} V/nm)" if math.isfinite(E_z) else "nan"
