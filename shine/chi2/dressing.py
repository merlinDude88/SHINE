"""shine.chi2.dressing
=======================
Substrate dressing of the molecular excitations (v4.0): three levels of
increasing complexity for molecule/substrate interactions beyond additive
chi2_sub + chi2_mol.

Each level renormalises the energy of the dominant molecular transition,
E0 -> E' = E0 + Delta E (complex; Im < 0 is a broadening), and rescales the
molecular beta by the dispersion ratio of a two-level (dominant-state) model

    beta_dressed = beta * D(E', w) / D(E0, w),   D(E, w) = E^2 / ((E^2 - w^2)(E^2 - 4 w^2))

with the same damping gamma in both, so that level 0 is the identity.  The
ratio depends on the molecular orientation (through the lab-frame dipoles)
and is evaluated for every orientation, including those of the plots.

Level 1 ``static_image``  static reaction field of the substrate on the
    permanent dipoles: Delta E = U(mu_g + dmu) - U(mu_g),
    U(p) = -1/2 p . G_static . p  (image-dipole energy, static eps).
Level 2 ``dynamic_image`` level 1 plus the quasi-static Chance-Prock-Silbey
    self-energy of the transition dipole near the substrate,
    Sigma = - mu_ge . G(E0) . mu_ge   (Re: shift; -2 Im: energy-transfer width),
    with the substrate eps(omega) evaluated on shell at E0.
Level 3 ``hybridization`` level 2 plus a wide-band Newns-Anderson term
    Lambda - i Gamma/2 per molecule (from the explicit interface calculation:
    level shift and broadening of the molecular resonance), together with the
    applicability flag.

Image Green function of a uniaxial substrate (eps_par, eps_perp) of
thickness t (slab) or half-space, for a point dipole at distance d above
its image plane (quasi-static):

    G_zz = (1/4 pi eps0) g_perp,   G_xx = G_yy = (1/4 pi eps0) g_par = G_zz / 2
    g_perp = int_0^inf q^2 r(q) exp(-2 q d) dq
    r_inf = (eps_bar - 1)/(eps_bar + 1),  eps_bar = sqrt(eps_par eps_perp)
    r(q) = r_inf (1 - e^{-2 q t'}) / (1 - r_inf^2 e^{-2 q t'}),  t' = t sqrt(eps_par/eps_perp)

For a half-space g_perp = r_inf / (4 d^3).  Energies follow from
e^2/(4 pi eps0) = 14.39965 eV Ang with dipoles in e*Ang.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np

from ..units import COULOMB_EV_ANG

DEBYE_EANG = 0.20819434
LEVELS = {"none": 0, "static_image": 1, "dynamic_image": 2, "hybridization": 3}


def normalise_level(value) -> int:
    if value is None:
        return 0
    if isinstance(value, (int, np.integer)) and 0 <= int(value) <= 3:
        return int(value)
    k = str(value).strip().lower()
    if k.isdigit() and 0 <= int(k) <= 3:
        return int(k)
    aliases = {"off": "none", "image": "static_image", "static": "static_image",
               "cps": "dynamic_image", "dynamic": "dynamic_image", "energy_transfer": "dynamic_image",
               "newns_anderson": "hybridization", "hybrid": "hybridization"}
    k = aliases.get(k, k)
    if k not in LEVELS:
        raise ValueError(f"dressing.level must be 0-3 or one of {list(LEVELS)}; got {value!r}")
    return LEVELS[k]


# ---------------------------------------------------------------------------
# Substrate response
# ---------------------------------------------------------------------------

def reflection_inf(eps_par, eps_perp) -> complex:
    eb = np.sqrt(complex(eps_par) * complex(eps_perp))
    if eb.real < 0:
        eb = -eb
    return complex((eb - 1.0) / (eb + 1.0))


def image_green(d_ang: float, eps_par, eps_perp, thickness_ang: Optional[float] = None,
                n_quad: int = 400) -> tuple[complex, complex]:
    """(g_par, g_perp) in Ang^-3 (complex if eps is complex)."""
    if not (d_ang and d_ang > 0):
        raise ValueError("image distance d must be positive")
    r = reflection_inf(eps_par, eps_perp)
    if thickness_ang is None or thickness_ang <= 0 or not math.isfinite(float(thickness_ang)):
        g_perp = r / (4.0 * d_ang ** 3)
    else:
        tp = float(thickness_ang) * math.sqrt(abs(complex(eps_par) / complex(eps_perp)))
        # Gauss-Laguerre in x = 2 q d: int q^2 r(q) e^{-2qd} dq = (1/(2d)^3) int x^2 r e^{-x} dx
        x, w = np.polynomial.laguerre.laggauss(min(int(n_quad), 120))
        e = np.exp(-x * tp / d_ang)
        rq = r * (1.0 - e) / (1.0 - r * r * e)
        g_perp = complex(np.sum(w * x ** 2 * rq)) / (2.0 * d_ang) ** 3
    return 0.5 * g_perp, complex(g_perp)


def _quad_form(mu, g_par, g_perp) -> complex:
    mu = np.asarray(mu, dtype=float)
    return g_par * (mu[0] ** 2 + mu[1] ** 2) + g_perp * mu[2] ** 2


def image_energy(p_lab, g_par, g_perp) -> complex:
    """Image interaction energy of a permanent dipole: -1/2 p.G.p (eV)."""
    return -0.5 * COULOMB_EV_ANG * _quad_form(p_lab, g_par, g_perp)


def transition_self_energy(mu_ge_lab, g_par, g_perp) -> complex:
    """Complex shift Delta E - i Gamma/2 = - mu.G.mu (eV)."""
    return -COULOMB_EV_ANG * _quad_form(mu_ge_lab, g_par, g_perp)


class EpsilonModel:
    """Substrate dielectric function: static, tabulated or Lorentz oscillators."""

    def __init__(self, spec: Optional[dict], eps_par_static: float, eps_perp_static: float):
        spec = dict(spec or {})
        self.kind = str(spec.get("model", "static")).lower()
        self.static = (complex(eps_par_static), complex(eps_perp_static))
        if self.kind == "table":
            arr = np.loadtxt(Path(spec["path"]).expanduser(), comments="#")
            if arr.ndim != 2 or arr.shape[1] not in (3, 5):
                raise ValueError("epsilon table needs columns E re_par im_par [re_perp im_perp]")
            self.E = arr[:, 0]
            self.par = arr[:, 1] + 1j * arr[:, 2]
            self.perp = (arr[:, 3] + 1j * arr[:, 4]) if arr.shape[1] == 5 else None
        elif self.kind == "lorentz":
            self.eps_inf_par = float(spec.get("eps_inf_par", 1.0))
            self.eps_perp_fixed = complex(spec.get("eps_perp", eps_perp_static))
            self.osc = [(float(o["E0"]), float(o["f"]), float(o["gamma"])) for o in spec.get("oscillators", [])]
        elif self.kind != "static":
            raise ValueError(f"dressing.epsilon.model must be static|table|lorentz; got {self.kind!r}")

    def __call__(self, E_eV: float) -> tuple[complex, complex]:
        if self.kind == "static":
            return self.static
        if self.kind == "table":
            if not (self.E[0] <= E_eV <= self.E[-1]):
                raise ValueError(f"epsilon table does not cover E = {E_eV} eV")
            par = np.interp(E_eV, self.E, self.par.real) + 1j * np.interp(E_eV, self.E, self.par.imag)
            perp = self.static[1] if self.perp is None else (
                np.interp(E_eV, self.E, self.perp.real) + 1j * np.interp(E_eV, self.E, self.perp.imag))
            return complex(par), complex(perp)
        par = self.eps_inf_par + sum(f * E0 ** 2 / (E0 ** 2 - E_eV ** 2 - 1j * g * E_eV)
                                     for E0, f, g in self.osc)
        return complex(par), self.eps_perp_fixed


# ---------------------------------------------------------------------------
# Per-molecule parameters and the dressing factor
# ---------------------------------------------------------------------------

def dispersion(E, omega_eV: float, gamma_eV: float) -> complex:
    Et = complex(E) - 1j * float(gamma_eV)
    w = float(omega_eV)
    return Et ** 2 / ((Et ** 2 - w ** 2) * (Et ** 2 - 4.0 * w ** 2))


def _vec(v, unit: str) -> np.ndarray:
    a = np.asarray(v, dtype=float).reshape(3)
    return a * DEBYE_EANG if str(unit).lower().startswith("d") else a


def molecule_params(spec: dict, level: int, eps: EpsilonModel, height_ang: float,
                    image_offset_ang: float, thickness_ang: Optional[float],
                    mu_g_debye=None) -> dict:
    """Row parameters for one molecule (all scalars/arrays, JSON-safe)."""
    unit = spec.get("mu_unit", "debye")
    E0 = float(spec["E_eV"])
    mu_ge = _vec(spec["mu_ge"], unit)
    dmu = _vec(spec.get("delta_mu", [0.0, 0.0, 0.0]), unit)
    mu_g = _vec(spec["mu_g"], unit) if spec.get("mu_g") is not None else (
        _vec(mu_g_debye, "debye") if mu_g_debye is not None else np.zeros(3))
    d = float(height_ang) + float(image_offset_ang)
    gs = image_green(d, *eps.static, thickness_ang)
    gd = image_green(d, *eps(E0), thickness_ang) if level >= 2 else (0j, 0j)
    hyb = 0j
    if level >= 3:
        hyb = complex(float(spec.get("Lambda_eV", 0.0)), -0.5 * float(spec.get("Gamma_eV", 0.0)))
    return {"dress_level": int(level), "dress_E0": E0, "dress_mu_ge": mu_ge, "dress_dmu": dmu,
            "dress_mu_g": mu_g, "dress_g_stat": np.array(gs, complex), "dress_g_dyn": np.array(gd, complex),
            "dress_hyb": hyb}


def complex_shift(params: dict, R: np.ndarray) -> tuple[complex, dict]:
    """Delta E (complex, eV) of the dominant transition for rotation R (mol -> lab)."""
    lvl = int(params.get("dress_level", 0))
    if lvl <= 0:
        return 0j, {}
    g_s = np.asarray(params["dress_g_stat"], complex)
    mu_g = R @ np.asarray(params["dress_mu_g"], float)
    dmu = R @ np.asarray(params["dress_dmu"], float)
    dE1 = image_energy(mu_g + dmu, *g_s) - image_energy(mu_g, *g_s)
    parts = {"static": dE1}
    tot = dE1
    if lvl >= 2:
        g_d = np.asarray(params["dress_g_dyn"], complex)
        s2 = transition_self_energy(R @ np.asarray(params["dress_mu_ge"], float), *g_d)
        parts["dynamic"] = s2
        tot += s2
    if lvl >= 3:
        parts["hybridization"] = complex(params.get("dress_hyb", 0j))
        tot += parts["hybridization"]
    return complex(tot), parts


def dressing_factor(params: dict, R: np.ndarray, omega_eV: float, gamma_eV: float) -> complex:
    lvl = int(params.get("dress_level", 0) or 0)
    if lvl <= 0:
        return 1.0 + 0j
    dE, _ = complex_shift(params, R)
    E0 = float(params["dress_E0"])
    return dispersion(E0 + dE, omega_eV, gamma_eV) / dispersion(E0, omega_eV, gamma_eV)


# ---------------------------------------------------------------------------
# Applicability flag (level 3 diagnostics; computed at every level >= 1)
# ---------------------------------------------------------------------------

DEFAULT_THRESHOLDS = {"shift_rel": (0.05, 0.15), "gamma_eV": (0.10, 0.30), "delta_q_e": (0.05, 0.10)}


def applicability(dE: complex, E0: float, delta_q: Optional[float] = None,
                  thresholds: Optional[dict] = None) -> tuple[str, dict]:
    """'valid' | 'caution' | 'outside' from the dressing shift, width and Delta_q."""
    th = dict(DEFAULT_THRESHOLDS)
    th.update(thresholds or {})
    m = {"shift_rel": abs(dE.real) / abs(E0) if E0 else float("inf"),
         "gamma_eV": max(0.0, -2.0 * dE.imag),
         "delta_q_e": abs(delta_q) if delta_q is not None and math.isfinite(delta_q) else 0.0}
    level = 0
    for k, v in m.items():
        lo, hi = th[k]
        level = max(level, 2 if v > hi else 1 if v > lo else 0)
    return ("valid", "caution", "outside")[level], m


# ---------------------------------------------------------------------------
# Pipeline helper (used by chi2_model.run and chi2_model.replot)
# ---------------------------------------------------------------------------

ROW_KEYS = ("dress_level", "dress_E0", "dress_mu_ge", "dress_dmu", "dress_mu_g",
            "dress_g_stat", "dress_g_dyn", "dress_hyb")


def _spec_for(molecules: dict, mol_id: str) -> Optional[dict]:
    import fnmatch
    if mol_id in molecules:
        return molecules[mol_id]
    hits = [k for k in molecules if fnmatch.fnmatchcase(mol_id, str(k))]
    if len(hits) > 1:
        hits = [h for h in hits if h != "*"] or hits
    if len(hits) > 1:
        raise ValueError(f"dressing.molecules: several entries match {mol_id!r}: {hits}")
    return molecules[hits[0]] if hits else None


def build_columns(df, dress_cfg: dict, eps_para: float, eps_perp: float, log=print):
    """Add the dress_* row columns and per-row diagnostics.  Returns (df, info)."""
    import pandas as pd
    from .tensor import _euler_rotation
    out = df.copy()
    level = normalise_level((dress_cfg or {}).get("level", 0))
    out["dress_level"] = level
    if level == 0:
        return out, {"level": 0}
    eps = EpsilonModel(dress_cfg.get("epsilon"), eps_para, eps_perp)
    height = float(dress_cfg.get("height_ang", 3.3))
    offset = float(dress_cfg.get("image_plane_offset_ang", 0.0))
    th = dress_cfg.get("thickness_ang")
    thickness = None if th in (None, "half_space", "none") else float(th)
    mols = {str(k): v for k, v in (dress_cfg.get("molecules") or {}).items()}
    params = {}
    for mid, grp in out.groupby("mol_id"):
        spec = _spec_for(mols, str(mid))
        if spec is None:
            raise ValueError(f"dressing level {level} needs dressing.molecules entry for {mid!r} "
                             "(E_eV, mu_ge[, delta_mu, mu_g, Lambda_eV, Gamma_eV])")
        r0 = grp.iloc[0]
        mu_g_d = None
        if spec.get("mu_g") is None and all(c in grp.columns for c in ("mu_x", "mu_y", "mu_z")):
            v = [float(r0[c]) for c in ("mu_x", "mu_y", "mu_z")]
            mu_g_d = v if all(math.isfinite(x) for x in v) else None
        params[str(mid)] = molecule_params(spec, level, eps, height, offset, thickness, mu_g_d)
    for k in ROW_KEYS[1:]:
        out[k] = [params[str(m)][k] for m in out["mol_id"].astype(str)]
    shifts, widths, flags, facs = [], [], [], []
    dq = out["delta_q"] if "delta_q" in out.columns else pd.Series([None] * len(out), index=out.index)
    for (_, row), q in zip(out.iterrows(), dq):
        psi = row.get("psi", 0.0)
        psi = float(psi) if psi is not None and math.isfinite(float(psi)) else 0.0
        R = _euler_rotation(float(row.get("theta", 0.0)), float(row.get("phi", 0.0)), psi)
        p = {k: row[k] for k in ROW_KEYS}
        dE, _ = complex_shift(p, R)
        flag, _m = applicability(dE, float(row["dress_E0"]),
                                 None if q is None else float(q), dress_cfg.get("thresholds"))
        shifts.append(dE.real); widths.append(-2.0 * dE.imag); flags.append(flag)
        facs.append(abs(dressing_factor(p, R, float(dress_cfg.get("_omega_eV", 0.0)),
                                        float(dress_cfg.get("_gamma_eV", 0.0)))))
    out["dress_shift_eV"] = shifts
    out["dress_width_eV"] = widths
    out["dress_factor_abs"] = facs
    out["applicability"] = flags
    info = {"level": level, "height_ang": height, "image_plane_offset_ang": offset,
            "thickness_ang": thickness, "epsilon_model": eps.kind,
            "per_molecule": {m: {"E0": p["dress_E0"],
                                 "g_static": [complex(x) for x in p["dress_g_stat"]],
                                 "g_dynamic": [complex(x) for x in p["dress_g_dyn"]],
                                 "hybridization": complex(p["dress_hyb"])} for m, p in params.items()}}
    nflag = {f: flags.count(f) for f in ("valid", "caution", "outside")}
    log(f"  Dressing level {level}: shift {min(shifts):+.3f}..{max(shifts):+.3f} eV, "
        f"width up to {max(widths):.3f} eV; applicability {nflag}")
    return out, info
