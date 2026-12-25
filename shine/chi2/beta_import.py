"""shine.chi2.beta_import
==========================
Import molecular first hyperpolarisabilities computed outside SHINE
(new in v3.6).  All readers return a (3,3,3) array in the molecular frame of
the source calculation, in SHINE's internal unit (e*Ang)^3/eV^2, Taylor
convention, with the **physical sign** (the sign that goes with the dipole
moment computed from the electron density).

Supported sources
-----------------
``gaussian``             Gaussian 16 log, ``Polar`` / ``Polar CPHF=RdFreq``,
                         block "First dipole hyperpolarizability, Beta (input
                         orientation)".  Gaussian's printed beta has the
                         opposite overall sign to the density dipole (field-sign
                         convention); the reader multiplies by -1 by default.
                         Verified against Octopus finite-field beta for five
                         perylene derivatives (overlap -0.99 before the flip).
``octopus_sternheimer``  Octopus ``em_resp/freq_*/beta`` (EMHyperpol); file in
                         Ang^5 unless a.u. is stated.  Sign as printed
                         (overlap +0.92 with finite field for SA-F4).
``finite_field_npz``     ``beta_ff_<set>.npz`` from the K10 finite-field
                         analysis (key ``beta_au``, atomic units, physical sign).
``npz`` / ``npy``        generic arrays; give ``units`` and ``key``.

Configuration (``chi2.beta_external``)::

    chi2:
      beta_source: external          # auto | external | sos | two_level
      beta_external:
        format: gaussian             # one of the sources above
        frequency: static            # static | index of the dynamic block (0,1,..)
        sign: auto                   # auto (source default) | +1 | -1
        units: auto                  # for npz/npy: au | model | ang5 | esu | si
        key: beta_au                 # npz key
        paths:                       # mol_id -> file (or a pattern with {mol_id})
          LA-F6_perylene: runs/LA-F6_perylene__CAMB3LYP__augccpVDZ.log
        # pattern: runs/{mol_id}__CAMB3LYP__augccpVDZ.log
        frame_rotation: null         # optional 3x3 matrix, source -> SHINE molecular frame
        missing: error               # error | skip  (molecules without a file)
"""
from __future__ import annotations

import fnmatch
import re
from pathlib import Path
from typing import Optional

import numpy as np

from ..units import beta_to_model

_AX = {"x": 0, "y": 1, "z": 2}

DEFAULT_SIGN = {
    "gaussian": -1.0,
    "octopus_sternheimer": +1.0,
    "finite_field_npz": +1.0,
    "npz": +1.0,
    "npy": +1.0,
}

_FORMAT_ALIASES = {
    "gaussian": "gaussian", "g16": "gaussian", "gaussian_log": "gaussian", "cpks": "gaussian",
    "octopus_sternheimer": "octopus_sternheimer", "sternheimer": "octopus_sternheimer",
    "em_resp": "octopus_sternheimer", "octopus_em_resp": "octopus_sternheimer",
    "finite_field_npz": "finite_field_npz", "ff": "finite_field_npz",
    "finite_field": "finite_field_npz", "octopus_ff": "finite_field_npz",
    "npz": "npz", "npy": "npy",
}


def normalise_format(fmt: str) -> str:
    k = str(fmt or "").strip().lower()
    if k not in _FORMAT_ALIASES:
        raise ValueError(f"Unknown beta_external.format {fmt!r}; supported: "
                         f"{sorted(set(_FORMAT_ALIASES.values()))}")
    return _FORMAT_ALIASES[k]


def _is_static(frequency) -> bool:
    """``static`` (or None) selects the static block; an integer selects the
    N-th dynamic block (Gaussian) or the N-th em_resp/freq_* directory (Octopus)."""
    if frequency is None:
        return True
    if isinstance(frequency, (int, float)) and not isinstance(frequency, bool):
        return False
    return str(frequency).strip().lower() in {"static", "none", "0;0,0", ""}


def _fnum(s: str) -> float:
    return float(s.replace("D", "E").replace("d", "e"))


# ---------------------------------------------------------------------------
# Gaussian
# ---------------------------------------------------------------------------

_G_HEADER = "First dipole hyperpolarizability, Beta (input orientation)."
_G_BLOCK = re.compile(r"^\s*Beta\((?P<spec>[^)]*)\)(?:\s*w=\s*(?P<wl>[\d.]+)\s*nm)?:\s*$")


def parse_gaussian_beta_blocks(text: str) -> list[dict]:
    """Return every beta block of the *last* "input orientation" section.

    Each entry: ``{"spec": "0;0,0" | "-w;w,0" | ..., "wavelength_nm": float|None,
    "beta_au": (3,3,3) raw printed values in a.u. (Gaussian sign)}``.
    """
    pos = text.rfind(_G_HEADER)
    if pos < 0:
        return []
    lines = text[pos:].splitlines()[1:]
    blocks: list[dict] = []
    cur: Optional[dict] = None
    for line in lines:
        m = _G_BLOCK.match(line)
        if m:
            cur = {"spec": m.group("spec").replace(" ", ""),
                   "wavelength_nm": float(m.group("wl")) if m.group("wl") else None,
                   "vals": {}}
            blocks.append(cur)
            continue
        if cur is None:
            continue
        p = line.split()
        if not p:
            if cur["vals"]:
                cur = None
            continue
        lab = p[0]
        if len(lab) == 3 and set(lab) <= set("xyz") and len(p) >= 2:
            cur["vals"][lab] = _fnum(p[1])
        elif lab in {"x", "y", "z", "(au)"} or lab.startswith("||") or lab.startswith("_|_"):
            continue
        elif cur["vals"]:
            cur = None
    out = []
    for b in blocks:
        if not b["vals"]:
            continue
        out.append({"spec": b["spec"], "wavelength_nm": b["wavelength_nm"],
                    "beta_au": _gaussian_tensor(b["spec"], b["vals"])})
    return out


def _gaussian_tensor(spec: str, vals: dict) -> np.ndarray:
    beta = np.zeros((3, 3, 3))
    if spec == "0;0,0":
        # static: Kleinman/full permutation symmetry, unique components printed
        for lab, v in vals.items():
            a, b, c = (_AX[ch] for ch in lab)
            for perm in {(a, b, c), (a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a)}:
                beta[perm] = v
        return beta
    if spec == "-w;w,0":
        # beta_ijk = d alpha_ij(-w;w) / dF_k : symmetric in the first two indices
        for lab, v in vals.items():
            a, b, c = (_AX[ch] for ch in lab)
            beta[a, b, c] = v
            if (lab[1] + lab[0] + lab[2]) not in vals:
                beta[b, a, c] = v
        return beta
    raise NotImplementedError(
        f"Gaussian beta block Beta({spec}) is not supported yet: the index layout of "
        "Polar=DCSHG output must first be checked against a reference run.")


def read_gaussian_beta(path, frequency="static", sign=None) -> tuple[np.ndarray, dict]:
    """Read beta from a Gaussian log.  Returns (beta_model, meta)."""
    path = Path(path)
    text = path.read_text(errors="replace")
    if "Normal termination" not in text:
        raise ValueError(f"{path}: Gaussian job did not terminate normally")
    blocks = parse_gaussian_beta_blocks(text)
    if not blocks:
        raise ValueError(f"{path}: no 'First dipole hyperpolarizability' block found")
    if _is_static(frequency):
        sel = [b for b in blocks if b["spec"] == "0;0,0"]
        if not sel:
            raise ValueError(f"{path}: no static Beta(0;0,0) block")
        blk = sel[0]
    else:
        dyn = [b for b in blocks if b["spec"] != "0;0,0"]
        idx = int(frequency)
        if idx >= len(dyn):
            raise ValueError(f"{path}: dynamic block {idx} requested, {len(dyn)} present")
        blk = dyn[idx]
    s = DEFAULT_SIGN["gaussian"] if sign is None else float(sign)
    beta = s * beta_to_model(blk["beta_au"], "au")
    meta = {"source": "gaussian", "path": str(path), "spec": blk["spec"],
            "wavelength_nm": blk["wavelength_nm"], "sign_applied": s, "units_in": "au"}
    return beta, meta


# ---------------------------------------------------------------------------
# Octopus Sternheimer (em_resp)
# ---------------------------------------------------------------------------

def read_octopus_sternheimer_beta(path, frequency="static", sign=None) -> tuple[np.ndarray, dict]:
    """Read ``em_resp/freq_*/beta``.  *path* may be the run dir, em_resp/ or the file."""
    path = Path(path)
    if path.is_dir():
        root = path / "em_resp" if (path / "em_resp").is_dir() else path
        freqs = sorted(root.glob("freq_*"), key=lambda p: float(p.name.split("_", 1)[1]))
        if not freqs:
            raise ValueError(f"{path}: no em_resp/freq_* directories")
        if _is_static(frequency):
            fdir = freqs[0]
            if abs(float(fdir.name.split("_", 1)[1])) > 1e-8:
                raise ValueError(f"{path}: no static em_resp/freq_0.0000 directory")
        else:
            fdir = freqs[int(frequency)]
        fpath = fdir / "beta"
    else:
        fpath = path
    if not fpath.exists():
        raise ValueError(f"{fpath}: Sternheimer beta file not found")
    beta = np.zeros((3, 3, 3))
    unit = "ang5"
    seen = 0
    for line in fpath.read_text(errors="replace").splitlines():
        low = line.lower()
        if "b^5" in low or "bohr" in low or "[a.u.]" in low:
            unit = "au"
        p = line.split()
        if len(p) >= 3 and p[0] == "beta" and len(p[1]) == 3 and set(p[1]) <= set("xyz"):
            a, b, c = (_AX[ch] for ch in p[1])
            beta[a, b, c] = _fnum(p[2])
            seen += 1
    if seen == 0:
        raise ValueError(f"{fpath}: no 'beta ijk value' lines found")
    # Octopus prints beta(w1, w2, w3) with EMHyperpol = 1 | 1 | -2: the 2w output
    # is the LAST index (the printed tensor is symmetric in its first two indices).
    # SHINE uses beta[out, in, in]: move the output index to the front.  Checked
    # against RT-TDDFT field scans (K12): all channels agree after this transpose.
    beta = np.transpose(beta, (2, 0, 1))
    s = DEFAULT_SIGN["octopus_sternheimer"] if sign is None else float(sign)
    meta = {"source": "octopus_sternheimer", "path": str(fpath), "components": seen,
            "sign_applied": s, "units_in": unit, "index_order": "octopus (w,w,-2w) -> SHINE (out,in,in)"}
    return s * beta_to_model(beta, unit), meta


# ---------------------------------------------------------------------------
# npz / npy
# ---------------------------------------------------------------------------

def read_npz_beta(path, key=None, units="au", sign=None, fmt="npz") -> tuple[np.ndarray, dict]:
    path = Path(path)
    if path.suffix == ".npy":
        arr = np.load(path)
    else:
        with np.load(path) as d:
            k = key or ("beta_au" if "beta_au" in d.files else
                        "beta" if "beta" in d.files else None)
            if k is None or k not in d.files:
                raise ValueError(f"{path}: key {key!r} not found (have {d.files})")
            arr = d[k]
            if key is None and k == "beta_au":
                units = "au"
    arr = np.asarray(arr)
    if arr.size != 27:
        raise ValueError(f"{path}: beta must have 27 components, got shape {arr.shape}")
    s = DEFAULT_SIGN.get(fmt, 1.0) if sign is None else float(sign)
    beta = s * beta_to_model(arr.reshape(3, 3, 3), units)
    return beta, {"source": fmt, "path": str(path), "units_in": units, "sign_applied": s}


# ---------------------------------------------------------------------------
# Dispatcher and per-molecule resolution
# ---------------------------------------------------------------------------

def read_beta(path, fmt: str, *, frequency="static", sign=None, units=None, key=None):
    fmt = normalise_format(fmt)
    if fmt == "gaussian":
        return read_gaussian_beta(path, frequency=frequency, sign=sign)
    if fmt == "octopus_sternheimer":
        return read_octopus_sternheimer_beta(path, frequency=frequency, sign=sign)
    if fmt == "finite_field_npz":
        return read_npz_beta(path, key=key or "beta_au", units=units or "au",
                             sign=sign, fmt="finite_field_npz")
    return read_npz_beta(path, key=key, units=units or "au", sign=sign, fmt=fmt)


def _parse_sign(value):
    if value is None:
        return None
    s = str(value).strip().lower()
    if s in {"auto", "default", ""}:
        return None
    v = float(s)
    if v not in (1.0, -1.0):
        raise ValueError(f"beta_external.sign must be auto, +1 or -1; got {value!r}")
    return v


def resolve_paths(ext_cfg: dict, mol_ids, base_dir=None) -> dict:
    """Map each mol_id to a file path from ``paths`` (exact or glob keys) or ``pattern``."""
    base = Path(base_dir) if base_dir else Path(".")
    paths_cfg = ext_cfg.get("paths") or {}
    pattern = ext_cfg.get("pattern")
    out = {}
    for mid in mol_ids:
        mid = str(mid)
        hit = None
        if mid in paths_cfg:
            hit = paths_cfg[mid]
        else:
            globs = [k for k in paths_cfg if any(ch in str(k) for ch in "*?[")
                     and fnmatch.fnmatchcase(mid, str(k))]
            if len(globs) > 1:
                raise ValueError(f"beta_external.paths: molecule {mid!r} matches several "
                                 f"patterns {globs}; make them unambiguous")
            if globs:
                hit = paths_cfg[globs[0]]
            elif pattern:
                hit = str(pattern).format(mol_id=mid)
        if hit is not None:
            p = Path(str(hit).format(mol_id=mid)).expanduser()
            out[mid] = p if p.is_absolute() else base / p
    return out


def load_external_betas(ext_cfg: dict, mol_ids, base_dir=None) -> tuple[dict, dict]:
    """Load one beta per molecule.  Returns ({mol_id: beta}, {mol_id: meta})."""
    if not isinstance(ext_cfg, dict) or not ext_cfg:
        raise ValueError("chi2.beta_source=external requires a chi2.beta_external section")
    fmt = normalise_format(ext_cfg.get("format", ""))
    sign = _parse_sign(ext_cfg.get("sign", "auto"))
    units = ext_cfg.get("units")
    units = None if units in (None, "auto") else str(units)
    key = ext_cfg.get("key")
    freq = ext_cfg.get("frequency", "static")
    missing = str(ext_cfg.get("missing", "error")).strip().lower()
    R = ext_cfg.get("frame_rotation")
    if R is not None:
        R = np.asarray(R, dtype=float)
        if R.shape != (3, 3) or not np.allclose(R @ R.T, np.eye(3), atol=1e-6):
            raise ValueError("beta_external.frame_rotation must be an orthogonal 3x3 matrix")
    mapping = resolve_paths(ext_cfg, sorted({str(m) for m in mol_ids}), base_dir)
    betas, metas = {}, {}
    for mid in sorted({str(m) for m in mol_ids}):
        if mid not in mapping:
            if missing == "skip":
                continue
            raise ValueError(f"beta_external: no file for molecule {mid!r} "
                             "(add it to paths/pattern or set missing: skip)")
        beta, meta = read_beta(mapping[mid], fmt, frequency=freq, sign=sign, units=units, key=key)
        if R is not None:
            beta = np.einsum("ai,bj,ck,ijk->abc", R, R, R, beta)
            meta["frame_rotation"] = R.tolist()
        betas[mid] = beta
        metas[mid] = meta
    return betas, metas
