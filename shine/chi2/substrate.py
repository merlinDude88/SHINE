"""chi2.substrate
================
Second- and third-order susceptibility tensors for the bare substrate.

Supported substrates
--------------------
* Single monolayer (TMD or hBN-class): D3h or C3v point group
* Homo/hetero bilayer with a twist angle Δφ between layers
* Generic multilayer stacks (N layers) with optional per-layer twist

The model tensors are parametric: you supply the independent nonzero
components and the module builds the full 3×3×3 array obeying the
relevant selection rules.

All tensors are stored as NumPy arrays with shape (3, 3, 3).
Index convention:  T[i, j, k]  →  χ_{ijk}  (lab frame: x=0, y=1, z=2)

Units: χ⁽²⁾ in pm/V (SI);  χ⁽³⁾ in pm²/V²

References
----------
* Autere et al., Adv. Mater. 2018, 30, 1705963
* Shen, "The Principles of Nonlinear Optics", Wiley 2002
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Optional, Union
import warnings

import numpy as np

# ---------------------------------------------------------------------------
# Symmetry groups used by the phenomenological χ²/χ³ builders
# ---------------------------------------------------------------------------

# χ² electric-dipole forbidden (inversion-symmetric point groups)
_CENTROSYMMETRIC_GROUPS = {
    "CI", "C2H", "C6H", "D2H", "D3D", "D4H", "D6H", "OH", "IH", "TH", "S2", "S4", "S6",
}

# Supported trigonal/hexagonal non-centrosymmetric groups for χ² in this model.
_CHI2_INPLANE_ONLY_GROUPS = {"D3H"}         # z-family forbidden by sigma_h
_CHI2_INPLANE_PLUS_Z_GROUPS = {"C3V", "C6V"}  # in-plane + (zzz, zxx/xxz) families

# χ³ model is uniaxial (five-family basis: a,b,c,d,e) for trigonal/hexagonal
# 2D materials used in this workflow. If group is outside this set we warn and
# still use the same uniaxial approximation.
_CHI3_UNIAXIAL_GROUPS = {"C3V", "C6V", "D3H", "D3D", "D6H"}

# ---------------------------------------------------------------------------
# Euler / rotation helpers
# ---------------------------------------------------------------------------

def _Rz(phi: float) -> np.ndarray:
    """Rotation matrix about the z-axis by angle phi (radians)."""
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[ c, -s, 0],
                     [ s,  c, 0],
                     [ 0,  0, 1]], dtype=float)


def rotate_chi2(chi: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotate a rank-3 tensor χ_{ijk} by rotation matrix R.

    χ'_{abc} = R_{ai} R_{bj} R_{ck} χ_{ijk}
    """
    return np.einsum("ai,bj,ck,ijk->abc", R, R, R, chi)


def rotate_chi3(chi: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotate a rank-4 tensor χ_{ijkl} by rotation matrix R."""
    return np.einsum("ai,bj,ck,dl,ijkl->abcd", R, R, R, R, chi)


# ---------------------------------------------------------------------------
# Monolayer tensors
# ---------------------------------------------------------------------------

class MonolayerChi2:
    """χ⁽²⁾ and χ⁽³⁾ tensor model for a single 2D monolayer.

    Point groups:
      - C3v / C6v: in-plane family + out-of-plane χzzz/χzxx families
      - D3h: in-plane family only (horizontal mirror forbids z-index terms)
      - centrosymmetric groups (e.g. D3d, D6h): χ⁽²⁾ = 0 (electric-dipole)

    For C3v the independent χ⁽²⁾ components (SHG, in-plane excitation) are:
        yyy = –yxx = –xxy = –xyx  (intrinsic to C3v in-plane)
        zzz, zxx, xxz  (out-of-plane, usually smaller)

    For the in-plane SHG pattern the dominant element is χ_yyy.  In the
    standard orientation (orientation_deg = 0) the vertical mirror planes are
    normal to x (the yz plane and its C3 images): x -> -x leaves χ invariant.

    Parameters
    ----------
    point_group : "C3v" | "C6v" | "D3h" | centrosymmetric labels
        Symmetry label used to build allowed χ⁽²⁾ tensor families.
    chi2_yyy : float
        Value of χ_yyy in pm/V.  All other components are derived by
        the C3v symmetry relations.
    chi2_zzz : float | None
        χ_zzz component (out-of-plane). If None and z-family is symmetry
        allowed, defaults to 0.25 * chi2_yyy.
    chi2_zxx : float | None
        χ_zxx = χ_zyy component (Kleinman symmetry assumed). If None and
        z-family is symmetry allowed, defaults to 0.15 * chi2_yyy.
    chi3_xxxx : float
        χ_xxxx = χ_yyyy (in-plane principal component).
    chi3_xxyy : float
        χ_xxyy family (χ_xxyy, χ_xyxy, χ_xyyx and y permutations).
    chi3_xxzz : float | None
        χ_xxzz family (χ_xxzz, χ_xzxz, χ_xzzx and y permutations).
        If None, defaults to chi3_xxyy.
    chi3_zzxx : float | None
        χ_zzxx family (χ_zzxx, χ_zxzx, χ_zxxz and y permutations).
        If None, defaults to chi3_xxzz.
    chi3_zzzz : float | None
        χ_zzzz component. If None, defaults to chi3_xxxx.
    orientation_deg : float
        In-plane azimuthal orientation of the monolayer (degrees).
        0° = mirror plane along x.
    """

    def __init__(
        self,
        point_group: str = "C3v",
        chi2_yyy: float = 1.0,
        chi2_zzz: Optional[float] = None,
        chi2_zxx: Optional[float] = None,
        chi3_xxxx: float = 1.0,
        chi3_xxyy: float = 0.3,
        chi3_xxzz: Optional[float] = None,
        chi3_zzxx: Optional[float] = None,
        chi3_zzzz: Optional[float] = None,
        orientation_deg: float = 0.0,
    ):
        self.point_group = point_group.upper()
        self.chi2_yyy = float(chi2_yyy)
        # Symmetry-consistent defaults for z-families when not explicitly set.
        if chi2_zzz is None:
            chi2_zzz = 0.25 * self.chi2_yyy if self.point_group in {"C3V", "C6V"} else 0.0
        if chi2_zxx is None:
            chi2_zxx = 0.15 * self.chi2_yyy if self.point_group in {"C3V", "C6V"} else 0.0
        self.chi2_zzz = float(chi2_zzz)
        self.chi2_zxx = float(chi2_zxx)
        self.chi3_xxxx = float(chi3_xxxx)
        self.chi3_xxyy = float(chi3_xxyy)
        self.chi3_xxzz = float(chi3_xxyy if chi3_xxzz is None else chi3_xxzz)
        self.chi3_zzxx = float(self.chi3_xxzz if chi3_zzxx is None else chi3_zzxx)
        self.chi3_zzzz = float(chi3_xxxx if chi3_zzzz is None else chi3_zzzz)
        self.orientation_deg = float(orientation_deg)

        self._chi2 = self._build_chi2()
        self._chi3 = self._build_chi3()

        # Apply azimuthal orientation
        if orientation_deg != 0.0:
            R = _Rz(math.radians(orientation_deg))
            self._chi2 = rotate_chi2(self._chi2, R)
            self._chi3 = rotate_chi3(self._chi3, R)

    def _build_chi2(self) -> np.ndarray:
        chi = np.zeros((3, 3, 3), dtype=complex)
        pg = self.point_group
        if pg in _CENTROSYMMETRIC_GROUPS:
            return chi.real  # electric-dipole χ² forbidden by inversion symmetry

        # In-plane family for supported non-centrosymmetric trigonal/hex monolayers:
        # χ_yyy = –χ_yxx = –χ_xyx = –χ_xxy
        y, x, z = 1, 0, 2
        v = self.chi2_yyy
        chi[y, y, y] = v
        chi[y, x, x] = -v
        chi[x, y, x] = -v
        chi[x, x, y] = -v

        # z-family depends on symmetry:
        # D3h: forbidden (horizontal mirror); C3v/C6v: allowed.
        if pg in _CHI2_INPLANE_PLUS_Z_GROUPS:
            chi[z, z, z] = self.chi2_zzz
            chi[z, x, x] = self.chi2_zxx
            chi[z, y, y] = self.chi2_zxx
            chi[x, x, z] = self.chi2_zxx
            chi[y, y, z] = self.chi2_zxx
        elif pg not in _CHI2_INPLANE_ONLY_GROUPS:
            warnings.warn(
                f"Point group '{pg}' is outside the supported χ² symmetry set "
                f"{sorted(_CHI2_INPLANE_ONLY_GROUPS | _CHI2_INPLANE_PLUS_Z_GROUPS | _CENTROSYMMETRIC_GROUPS)}. "
                "Using in-plane trigonal family only."
            )

        return chi.real  # keep real for static model

    def _build_chi3(self) -> np.ndarray:
        """Build χ⁽³⁾ with all non-zero components allowed by uniaxial symmetry.

        We use a symmetry-complete static model for trigonal monolayers
        (C3v / D3h) in the principal-axis frame, enforcing j↔k degeneracy
        (relevant for EFISH χ⁽³⁾(-2ω; ω, ω, 0)).

        Independent families:
          a = χ_xxxx = χ_yyyy
          b = χ_xxyy = χ_xyxy = χ_xyyx (+ y permutations)
          c = χ_xxzz = χ_xzxz = χ_xzzx (+ y permutations)
          d = χ_zzxx = χ_zxzx = χ_zxxz (+ y permutations)
          e = χ_zzzz
        """
        pg = self.point_group
        if pg not in _CHI3_UNIAXIAL_GROUPS and pg not in _CENTROSYMMETRIC_GROUPS:
            warnings.warn(
                f"Point group '{pg}' is outside the explicit χ³ uniaxial symmetry set "
                f"{sorted(_CHI3_UNIAXIAL_GROUPS | _CENTROSYMMETRIC_GROUPS)}. "
                "Using uniaxial five-family χ³ approximation (a,b,c,d,e)."
            )

        chi = np.zeros((3, 3, 3, 3), dtype=float)
        x, y, z = 0, 1, 2

        a = self.chi3_xxxx
        b = self.chi3_xxyy
        c = self.chi3_xxzz
        d = self.chi3_zzxx
        e = self.chi3_zzzz

        # In-plane principal
        chi[x, x, x, x] = a
        chi[y, y, y, y] = a

        # In-plane mixed family b
        for idx in (
            (x, x, y, y), (x, y, x, y), (x, y, y, x),
            (y, y, x, x), (y, x, y, x), (y, x, x, y),
        ):
            chi[idx] = b

        # xxzz family c (+ y permutations)
        for idx in (
            (x, x, z, z), (x, z, x, z), (x, z, z, x),
            (y, y, z, z), (y, z, y, z), (y, z, z, y),
        ):
            chi[idx] = c

        # zzxx family d (+ y permutations)
        for idx in (
            (z, z, x, x), (z, x, z, x), (z, x, x, z),
            (z, z, y, y), (z, y, z, y), (z, y, y, z),
        ):
            chi[idx] = d

        # Out-of-plane principal
        chi[z, z, z, z] = e

        return chi

    @property
    def chi2(self) -> np.ndarray:
        """χ⁽²⁾ tensor, shape (3,3,3), units pm/V."""
        return self._chi2.copy()

    @property
    def chi3(self) -> np.ndarray:
        """χ⁽³⁾ tensor, shape (3,3,3,3), units pm²/V²."""
        return self._chi3.copy()


# ---------------------------------------------------------------------------
# Bilayer (homo/hetero) with twist
# ---------------------------------------------------------------------------

class BilayerChi2:
    """Effective χ⁽²⁾ and χ⁽³⁾ for a twisted bilayer substrate.

    The bilayer effective tensor is the coherent sum of the two layers,
    with layer 2 rotated by the twist angle Δφ relative to layer 1::

        χ⁽²⁾_bil = χ⁽²⁾_L1 + R(Δφ) χ⁽²⁾_L2 R(Δφ)ᵀ

    For a homo-bilayer (same material) the twist angle determines how
    much of the in-plane SHG survives:
    * Δφ = 0°: constructive → doubled signal
    * Δφ = 60°: destructive (C3v rotated by one mirror-plane interval)

    For a hetero-bilayer, layer 1 and layer 2 have different χ⁽²⁾ tensors.

    Parameters
    ----------
    layer1, layer2 : MonolayerChi2
        The two constituent monolayers.
    twist_deg : float
        Twist angle of layer 2 relative to layer 1 (degrees).
        A twist_range can be supplied instead for scanning (see below).
    twist_range : tuple[float, float, float] | None
        (start, stop, step) in degrees.  If given, ``twist_deg`` is ignored
        and :attr:`chi2_scan` / :attr:`chi3_scan` return arrays over the scan.
    """

    def __init__(
        self,
        layer1: MonolayerChi2,
        layer2: MonolayerChi2,
        twist_deg: float = 0.0,
        twist_range: Optional[tuple] = None,
        twist_zero_shift_deg: float = 0.0,
    ):
        self.layer1 = layer1
        self.layer2 = layer2
        self.twist_deg = float(twist_deg)
        self.twist_range = twist_range
        self.twist_zero_shift_deg = float(twist_zero_shift_deg)

        if twist_range is not None:
            start, stop, step = twist_range
            self._twist_angles = np.arange(start, stop + 1e-9, step)
        else:
            self._twist_angles = np.array([self.twist_deg])

    def _map_twist_deg(self, twist_deg: float) -> float:
        """Map user-facing twist to the internal physical reference."""
        return float(twist_deg) + float(self.twist_zero_shift_deg)

    def _effective_at(self, twist_deg: float):
        tw_eff = self._map_twist_deg(twist_deg)
        R = _Rz(math.radians(tw_eff))
        chi2 = self.layer1.chi2 + rotate_chi2(self.layer2.chi2, R)
        chi3 = self.layer1.chi3 + rotate_chi3(self.layer2.chi3, R)
        return chi2, chi3

    @property
    def chi2(self) -> np.ndarray:
        """Effective χ⁽²⁾ at the fixed twist angle, shape (3,3,3)."""
        chi2, _ = self._effective_at(self.twist_deg)
        return chi2

    @property
    def chi3(self) -> np.ndarray:
        """Effective χ⁽³⁾ at the fixed twist angle, shape (3,3,3,3)."""
        _, chi3 = self._effective_at(self.twist_deg)
        return chi3

    @property
    def twist_angles(self) -> np.ndarray:
        """Array of twist angles (degrees) for scanning."""
        return self._twist_angles.copy()

    def chi2_scan(self) -> np.ndarray:
        """χ⁽²⁾ tensors over the twist scan, shape (N, 3, 3, 3)."""
        return np.array([self._effective_at(a)[0] for a in self._twist_angles])

    def chi3_scan(self) -> np.ndarray:
        """χ⁽³⁾ tensors over the twist scan, shape (N, 3, 3, 3, 3)."""
        return np.array([self._effective_at(a)[1] for a in self._twist_angles])


# ---------------------------------------------------------------------------
# Generic multilayer substrate
# ---------------------------------------------------------------------------

class MultilayerChi2:
    """Effective χ⁽²⁾/χ⁽³⁾ for an arbitrary stack of monolayers.

    Each layer contributes coherently:
        χ_stack = Σ_l Rz(φ_l) χ_l Rz(φ_l)^T

    where φ_l is the in-plane twist/rotation angle for layer ``l``.

    Optional twist scanning is supported by selecting one layer index whose
    angle is scanned over ``twist_range``.
    """

    def __init__(
        self,
        layers: list[MonolayerChi2],
        base_twists_deg: Optional[list[float]] = None,
        scan_layer_idx: Optional[int] = None,
        twist_range: Optional[tuple[float, float, float]] = None,
        scan_twist_zero_shift_deg: float = 0.0,
    ):
        if not layers:
            raise ValueError("MultilayerChi2 requires at least one layer.")
        self.layers = list(layers)
        self.n_layers = len(self.layers)
        self.point_group = "MULTILAYER"

        if base_twists_deg is None:
            base_twists_deg = [0.0] * self.n_layers
        if len(base_twists_deg) != self.n_layers:
            raise ValueError(
                f"base_twists_deg length {len(base_twists_deg)} != n_layers {self.n_layers}"
            )
        self.base_twists_deg = [float(x) for x in base_twists_deg]

        self.scan_layer_idx = scan_layer_idx
        self.twist_range = twist_range
        self.scan_twist_zero_shift_deg = float(scan_twist_zero_shift_deg)

        if twist_range is not None:
            if scan_layer_idx is None:
                raise ValueError("twist_range provided but scan_layer_idx is None.")
            start, stop, step = (float(twist_range[0]), float(twist_range[1]), float(twist_range[2]))
            self._twist_angles = np.arange(start, stop + 1e-9, step)
            self.twist_deg = float(start)
        elif scan_layer_idx is not None:
            self.twist_deg = float(self.base_twists_deg[scan_layer_idx])
            self._twist_angles = np.array([self.twist_deg], dtype=float)
        else:
            self.twist_deg = 0.0
            self._twist_angles = np.array([0.0], dtype=float)

    def _map_scan_twist_deg(self, twist_deg: float) -> float:
        """Map scanned layer twist to the internal physical reference."""
        return float(twist_deg) + float(self.scan_twist_zero_shift_deg)

    def _effective_at(self, twist_deg: float):
        twists = list(self.base_twists_deg)
        if self.scan_layer_idx is not None:
            twists[self.scan_layer_idx] = self._map_scan_twist_deg(twist_deg)

        # Keep complex dtype to support future resonant/complex layer tensors.
        chi2 = np.zeros((3, 3, 3), dtype=complex)
        chi3 = np.zeros((3, 3, 3, 3), dtype=float)

        for layer, phi_deg in zip(self.layers, twists):
            if abs(phi_deg) < 1e-14:
                chi2 += layer.chi2
                chi3 += layer.chi3
            else:
                R = _Rz(math.radians(phi_deg))
                chi2 += rotate_chi2(layer.chi2, R)
                chi3 += rotate_chi3(layer.chi3, R)

        return chi2, chi3

    @property
    def chi2(self) -> np.ndarray:
        chi2, _ = self._effective_at(self.twist_deg)
        return chi2

    @property
    def chi3(self) -> np.ndarray:
        _, chi3 = self._effective_at(self.twist_deg)
        return chi3

    @property
    def twist_angles(self) -> np.ndarray:
        return self._twist_angles.copy()


# ---------------------------------------------------------------------------
# Preset substrate library
# ---------------------------------------------------------------------------

_PRESETS: dict[str, dict] = {
    # MoS2 monolayer: chi2_yyy from literature (Malard et al. 2013 ~0.5 nm/V,
    # normalised to 1 for relative comparisons).  An ideal free-standing
    # 2H-MoS2 monolayer has D3h symmetry, so only the in-plane χ² family is
    # enabled by default; use point_group="C3v" as an explicit override for a
    # mirror-broken/interface/effective monolayer model with z-index χ² terms.
    "MoS2": dict(point_group="D3h", chi2_yyy=1.0, chi2_zzz=0.0, chi2_zxx=0.0,
                 chi3_xxxx=1.0, chi3_xxyy=0.3, chi3_xxzz=0.3, chi3_zzxx=0.3, chi3_zzzz=1.0),
    # Janus MoSSe monolayer/effective polar layer: top/bottom chalcogen
    # inequivalence breaks σ_h, reducing D3h -> C3v and allowing z-index χ²
    # families. Values are normalized model amplitudes for relative tests.
    "MoSSe": dict(point_group="C3v", chi2_yyy=1.0, chi2_zzz=0.25, chi2_zxx=0.15,
                  chi3_xxxx=1.0, chi3_xxyy=0.3, chi3_xxzz=0.3, chi3_zzxx=0.3, chi3_zzzz=1.0),
    "WSe2": dict(point_group="C3v", chi2_yyy=1.2, chi2_zzz=0.30, chi2_zxx=0.18,
                 chi3_xxxx=1.1, chi3_xxyy=0.3, chi3_xxzz=0.3, chi3_zzxx=0.3, chi3_zzzz=1.1),
    "hBN":  dict(point_group="D3h", chi2_yyy=0.0,
                 chi3_xxxx=0.5, chi3_xxyy=0.2, chi3_xxzz=0.2, chi3_zzxx=0.2, chi3_zzzz=0.5),
    # Generic weak substrate
    "weak": dict(point_group="C3v", chi2_yyy=0.1, chi2_zzz=0.025, chi2_zxx=0.015,
                 chi3_xxxx=0.2, chi3_xxyy=0.05, chi3_xxzz=0.05, chi3_zzxx=0.05, chi3_zzzz=0.2),
}


def get_substrate(name: str,
                  orientation_deg: float = 0.0,
                  **overrides) -> MonolayerChi2:
    """Return a preset :class:`MonolayerChi2` by name.

    Parameters
    ----------
    name : str
        One of ``'MoS2'``, ``'MoSSe'``, ``'WSe2'``, ``'hBN'``, ``'weak'``.
    orientation_deg : float
        In-plane azimuthal orientation override (degrees).
    **overrides:
        Override any preset parameter (e.g. ``chi2_yyy=2.5``).
    """
    if name not in _PRESETS:
        raise ValueError(f"Unknown substrate '{name}'. "
                         f"Choose from: {sorted(_PRESETS)}")
    kw = dict(_PRESETS[name])
    kw.update(overrides)
    kw["orientation_deg"] = orientation_deg
    return MonolayerChi2(**kw)


# ---------------------------------------------------------------------------
# Substrate-from-DFT loader (external SOS dataset)
# ---------------------------------------------------------------------------

def _first_present(d: dict, keys: tuple[str, ...], default=None):
    for k in keys:
        if k in d:
            return d[k]
    return default


def _to_k_resolved(arr: np.ndarray, name: str, *, square: bool = False) -> np.ndarray:
    """Normalise arrays to k-resolved shape.

    Returns
    -------
    Non-square arrays:
      (nband,)      -> (1, nband)
      (nk, nband)   -> unchanged

    Square arrays:
      (nband, nband)      -> (1, nband, nband)
      (nk, nband, nband)  -> unchanged
    """
    a = np.asarray(arr)
    if not square:
        if a.ndim == 1:
            return a[None, :]
        if a.ndim == 2:
            return a
        raise ValueError(f"{name} must be 1D or 2D; got shape {a.shape}")
    if a.ndim == 2:
        return a[None, :, :]
    if a.ndim == 3:
        return a
    raise ValueError(f"{name} must be 2D or 3D; got shape {a.shape}")


def _centrosymmetric_from_meta(meta: dict[str, Any]) -> Optional[bool]:
    """Infer inversion symmetry from metadata when available."""
    inv = _first_present(meta, ("inversion_symmetric", "is_centrosymmetric",
                                "centrosymmetric"), None)
    if inv is not None:
        return bool(inv)

    pg = str(_first_present(meta, ("point_group", "pointgroup", "symmetry"), "")).upper()
    centrosymmetric_groups = {
        "CI", "CS", "C2H", "D2H", "D3D", "D4H", "D5D", "D6H", "D8H",
        "S2", "S4", "S6", "S8", "C6H", "OH", "IH", "TH",
    }
    if pg in centrosymmetric_groups:
        return True
    return None


_WANNIER90_SHG_RE = re.compile(r"shg[_-]?([xyzXYZ]{3})\.dat$")
_AXIS_TO_INDEX = {"x": 0, "y": 1, "z": 2}


def _read_metadata_json(root: Path) -> dict[str, Any]:
    meta_path = root / "metadata.json"
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        warnings.warn(f"Could not parse {meta_path}: {exc}")
        return {}


def _component_from_wannier90_shg_name(path: Path) -> Optional[str]:
    match = _WANNIER90_SHG_RE.search(path.name)
    if not match:
        return None
    return match.group(1).lower()


_EXTERNAL_FORMAT_ALIASES = {
    "": "auto",
    "auto": "auto",
    "external": "auto",
    "external_data": "auto",
    "ext_data": "auto",
    "ab_initio": "auto",
    "wannier90": "wannier90_shg",
    "wannier90_shg": "wannier90_shg",
    "w90": "wannier90_shg",
    "w90_shg": "wannier90_shg",
    "external_sos_npz": "external_sos_npz",
    "sos_npz": "external_sos_npz",
    "substrate_sos_npz": "external_sos_npz",
    "npz": "external_sos_npz",
}


def _normalize_external_format(format_name: Optional[str]) -> str:
    key = str(format_name or "auto").strip().lower().replace("-", "_")
    if key in _EXTERNAL_FORMAT_ALIASES:
        return _EXTERNAL_FORMAT_ALIASES[key]
    supported = "auto, wannier90_shg, external_sos_npz"
    raise ValueError(
        f"Unsupported external substrate format '{format_name}'. "
        f"Supported formats are: {supported}."
    )


def _interp_complex(
    energy_eV: np.ndarray,
    values: np.ndarray,
    omega_eV: float,
    source: Path,
) -> complex:
    energy = np.asarray(energy_eV, dtype=float).reshape(-1)
    vals = np.asarray(values, dtype=complex).reshape(-1)
    if energy.size == 0:
        raise ValueError(f"No energy grid in {source}")
    if energy.size != vals.size:
        raise ValueError(f"Energy/value length mismatch in {source}")

    order = np.argsort(energy)
    energy = energy[order]
    vals = vals[order]

    if energy.size == 1:
        return complex(vals[0])

    omega = float(omega_eV)
    emin = float(energy[0])
    emax = float(energy[-1])
    if omega < emin or omega > emax:
        warnings.warn(
            f"Requested substrate omega_eV={omega:g} is outside the tabulated "
            f"range [{emin:g}, {emax:g}] in {source}; using endpoint extrapolation."
        )

    re_val = np.interp(omega, energy, vals.real)
    im_val = np.interp(omega, energy, vals.imag)
    return complex(re_val, im_val)


def _load_wannier90_shg_payload(
    root: Path,
    omega_eV: float,
    chi2_scale: float = 1.0,
    single_file: Optional[Path] = None,
) -> Optional[dict[str, Any]]:
    """Load direct Wannier90 SHG tensor tables.

    Files are expected to be named like ``wannier90-shg_abc.dat``.  Only the
    first three columns are read:

      1. photon/probe energy hbar*omega in eV
      2. Re[chi^(2)_abc(-2w;w,w)] in pm/V
      3. Im[chi^(2)_abc(-2w;w,w)] in pm/V

    The last two tensor indices are symmetrized because the two input photons
    have the same frequency.
    """
    if single_file is not None:
        comp = _component_from_wannier90_shg_name(single_file)
        paths = [single_file] if comp else []
    else:
        paths = [
            p for p in sorted(root.glob("*shg*.dat"))
            if _component_from_wannier90_shg_name(p) is not None
        ]
    if not paths:
        return None

    chi2 = np.zeros((3, 3, 3), dtype=complex)
    filled = np.zeros((3, 3, 3), dtype=bool)
    loaded_components: list[str] = []
    energy_grids: dict[str, np.ndarray] = {}

    for path in paths:
        comp = _component_from_wannier90_shg_name(path)
        if comp is None:
            continue
        try:
            arr = np.loadtxt(path, comments="#", usecols=(0, 1, 2))
        except Exception as exc:
            raise ValueError(f"Could not read Wannier90 SHG file {path}: {exc}") from exc
        arr = np.atleast_2d(arr)
        if arr.shape[1] < 3:
            raise ValueError(
                f"Wannier90 SHG file {path} must have at least three columns "
                "(energy_eV, Re chi2, Im chi2)."
            )

        energy = arr[:, 0]
        values = chi2_scale * (arr[:, 1] + 1j * arr[:, 2])
        val = _interp_complex(energy, values, omega_eV, path)

        ia, ib, ic = (_AXIS_TO_INDEX[c] for c in comp)
        idx = (ia, ib, ic)
        chi2[idx] = val
        filled[idx] = True

        # SHG input photons are degenerate, so chi_abc = chi_acb unless both
        # components are explicitly tabulated.
        sym_idx = (ia, ic, ib)
        if not filled[sym_idx]:
            chi2[sym_idx] = val

        loaded_components.append(comp)
        energy_grids[comp] = np.asarray(energy, dtype=float)

    return {
        "chi2_tensor": chi2,
        "chi2_energy_grids_eV": energy_grids,
        "chi2_loaded_components": sorted(set(loaded_components)),
        "chi2_units": "pm/V",
        "chi2_source": "wannier90_shg",
        "_direct_chi2_only": True,
    }


class ExternalSubstrateData:
    """Compute or load substrate χ²/χ³ tensors from external data.

    Supported inputs:

    1. A `.npz` bundle containing
    `energies_eV`, `occupations`, and optical matrix elements `mu_x/mu_y/mu_z`.
    This route reconstructs chi2/chi3 from an independent-particle SOS model.

    2. A directory containing direct Wannier90 SHG tables named
    `wannier90-shg_abc.dat`.  Only columns 1-3 are read
    (energy_eV, Re chi2, Im chi2), and the tensor is interpolated at
    `omega_eV`.

    Supported shapes:
      - energies_eV: (nband,) or (nk, nband)
      - occupations: same as energies_eV
      - mu_x/y/z:    (nband, nband) or (nk, nband, nband)

    Optional:
      - `k_weights` (nk,)
      - `inversion_symmetric` (bool)
      - precomputed `chi2_tensor` (3,3,3) and/or `chi3_tensor` (3,3,3,3)

    If inversion symmetry is detected or requested, χ² is set to zero by
    symmetry.  Direct chi2 table input does not contain chi3; in that case
    chi3 is zero unless chi3_* fallback components are supplied in the YAML.
    """

    NPZ_CANDIDATES = (
        "substrate_sos.npz",
        "substrate_external_sos.npz",
        "sos_data.npz",
        "bandstructure_optics.npz",
        "substrate_dft_sos.npz",
    )

    def __init__(
        self,
        external_path: Optional[str] = None,
        code: str = "external",
        format: Optional[str] = None,
        k_grid=None,
        broadening_eV: float = 0.05,
        omega_eV: float = 0.0,
        occupation_threshold: float = 0.5,
        inversion_symmetric: Optional[bool] = None,
        orientation_deg: float = 0.0,
        point_group: Optional[str] = None,
        material: Optional[str] = None,
        chi2_scale: float = 1.0,
        chi3_scale: float = 1.0,
        chi3_fallback: Optional[dict[str, Any]] = None,
        dft_path: Optional[str] = None,
        cell_height_ang: Optional[float] = None,
    ):
        resolved_path = external_path if external_path is not None else dft_path
        if resolved_path is None:
            raise ValueError("ExternalSubstrateData requires external_path (or legacy dft_path).")
        self.external_path = str(resolved_path)
        self.dft_path = self.external_path  # backward-compatible public attribute
        self.format = _normalize_external_format(format or code or "auto")
        self.code = self.format  # backward-compatible public attribute
        self.k_grid = k_grid or [12, 12, 1]
        self.broadening_eV = float(broadening_eV)
        self.omega_eV = float(omega_eV)
        self.occupation_threshold = float(occupation_threshold)
        self.inversion_symmetric = inversion_symmetric
        self.orientation_deg = float(orientation_deg)
        self.material = str(material or "external")
        self.point_group = str(point_group or "external").upper()
        self.chi2_scale = float(chi2_scale)
        self.chi3_scale = float(chi3_scale)
        self.chi3_fallback = dict(chi3_fallback or {})
        self.loaded_components: list[str] = []

        payload, meta = self._load_payload(
            Path(self.external_path),
            data_format=self.format,
            omega_eV=self.omega_eV,
            chi2_scale=self.chi2_scale,
        )
        if point_group is None:
            self.point_group = str(
                _first_present(meta, ("point_group", "pointgroup", "symmetry"), self.point_group)
            ).upper()
        if material is None:
            self.material = str(_first_present(meta, ("material", "name"), self.material))
        self.loaded_components = list(payload.get("chi2_loaded_components", []))
        self._chi2, self._chi3 = self._compute_tensors(payload, meta)
        self.chi2_units = str(payload.get("chi2_units", "pm/V"))
        # v3.6: Wannier90/postw90 SHG of a slab supercell is a bulk-like value
        # (pm/V) for the cell height L_z; the sheet susceptibility is value x L_z.
        L = cell_height_ang if cell_height_ang is not None else _first_present(
            meta, ("cell_height_ang", "L_z_ang", "thickness_ang"), None)
        self.cell_height_ang = None if L is None else float(L)
        if self.cell_height_ang is not None:
            if self.chi2_units.replace(" ", "").lower() not in {"pm/v"}:
                raise ValueError(
                    f"cell_height_ang given but the external chi2 is in {self.chi2_units!r}; "
                    "only pm/V tables can be converted to sheet units.")
            from ..units import bulk_to_sheet
            self._chi2 = bulk_to_sheet(self._chi2, self.cell_height_ang)
            self.chi2_units = "m2/V"

        if self.orientation_deg != 0.0:
            R = _Rz(math.radians(self.orientation_deg))
            self._chi2 = rotate_chi2(self._chi2, R)
            self._chi3 = rotate_chi3(self._chi3, R)

    @staticmethod
    def _load_payload(
        data_path: Path,
        data_format: str = "auto",
        omega_eV: float = 0.0,
        chi2_scale: float = 1.0,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        fmt = _normalize_external_format(data_format)
        allow_wannier = fmt in {"auto", "wannier90_shg"}
        allow_sos_npz = fmt in {"auto", "external_sos_npz"}

        if data_path.is_file():
            if data_path.suffix.lower() == ".npz":
                if not allow_sos_npz:
                    raise ValueError(f"format={fmt} cannot read SOS .npz file {data_path}")
                npz_path = data_path
                root = data_path.parent
            else:
                if not allow_wannier:
                    raise ValueError(f"format={fmt} cannot read direct SHG table {data_path}")
                root = data_path.parent
                meta = _read_metadata_json(root)
                direct = _load_wannier90_shg_payload(
                    root,
                    omega_eV=omega_eV,
                    chi2_scale=chi2_scale,
                    single_file=data_path,
                )
                if direct is not None:
                    return direct, meta
                raise ValueError(
                    f"Unsupported external substrate data format: {data_path}. "
                    "Use a .npz file, a Wannier90 SHG .dat file, or a directory containing them."
                )
        elif data_path.is_dir():
            root = data_path
            meta = _read_metadata_json(root)
            npz_path = None
            if allow_wannier:
                direct = _load_wannier90_shg_payload(
                    root,
                    omega_eV=omega_eV,
                    chi2_scale=chi2_scale,
                )
                if direct is not None:
                    return direct, meta
            if allow_sos_npz:
                for name in ExternalSubstrateData.NPZ_CANDIDATES:
                    cand = root / name
                    if cand.exists():
                        npz_path = cand
                        break
                if npz_path is None:
                    npzs = sorted(root.glob("*.npz"))
                    if len(npzs) == 1:
                        npz_path = npzs[0]
        else:
            raise FileNotFoundError(f"External substrate data path not found: {data_path}")

        if npz_path is None:
            if allow_wannier and not allow_sos_npz:
                raise FileNotFoundError(
                    f"No Wannier90 SHG tables found in {root}. "
                    "Expected files named wannier90-shg_abc.dat."
                )
            raise FileNotFoundError(
                f"No external substrate dataset found in {root}. "
                "Expected Wannier90 SHG tables named wannier90-shg_abc.dat "
                f"or one of: {', '.join(ExternalSubstrateData.NPZ_CANDIDATES)}"
            )

        payload: dict[str, Any] = {}
        with np.load(npz_path, allow_pickle=True) as npz:
            for k in npz.files:
                payload[k] = npz[k]

        meta: dict[str, Any] = _read_metadata_json(root)

        if "metadata" in payload and hasattr(payload["metadata"], "item"):
            try:
                meta_np = payload["metadata"].item()
                if isinstance(meta_np, dict):
                    meta.update(meta_np)
            except Exception:
                pass

        return payload, meta

    def _compute_tensors(
        self,
        payload: dict[str, Any],
        meta: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray]:
        # Optional precomputed tensors
        pre_chi2 = _first_present(payload, ("chi2_tensor", "chi2", "chi2_ml"), None)
        pre_chi3 = _first_present(payload, ("chi3_tensor", "chi3", "chi3_ml"), None)

        inv_flag = self.inversion_symmetric
        if inv_flag is None:
            inv_flag = _first_present(
                payload,
                ("inversion_symmetric", "is_centrosymmetric", "centrosymmetric"),
                None,
            )
        if inv_flag is None:
            inv_flag = _centrosymmetric_from_meta(meta)
        inv_flag = bool(inv_flag) if inv_flag is not None else False

        if inv_flag:
            chi2 = np.zeros((3, 3, 3), dtype=complex)
        elif pre_chi2 is not None:
            chi2 = np.asarray(pre_chi2, dtype=complex)
            if chi2.shape != (3, 3, 3):
                raise ValueError(f"chi2 tensor must have shape (3,3,3); got {chi2.shape}")
        else:
            chi2 = self._chi2_from_sos(payload)

        if pre_chi3 is not None:
            chi3 = np.asarray(pre_chi3, dtype=complex)
            if chi3.shape != (3, 3, 3, 3):
                raise ValueError(f"chi3 tensor must have shape (3,3,3,3); got {chi3.shape}")
            chi3 = chi3 * self.chi3_scale
        elif bool(payload.get("_direct_chi2_only", False)):
            chi3 = self._chi3_from_fallback()
        else:
            chi3 = self._chi3_from_sos(payload)

        return chi2, chi3

    def _chi3_from_fallback(self) -> np.ndarray:
        cfg = self.chi3_fallback
        keys = ("chi3_xxxx", "chi3_xxyy", "chi3_xxzz", "chi3_zzxx", "chi3_zzzz")
        if not any(k in cfg for k in keys):
            warnings.warn(
                "Direct substrate chi2 data were loaded but no substrate chi3 data "
                "or chi3_* fallback components were provided; EFISH will use chi3=0."
            )
            return np.zeros((3, 3, 3, 3), dtype=float)

        pg = str(cfg.get("point_group", self.point_group or "D3h"))
        if pg.upper() == "EXTERNAL":
            pg = "D3h"
        mono = MonolayerChi2(
            point_group=pg,
            chi2_yyy=0.0,
            chi2_zzz=0.0,
            chi2_zxx=0.0,
            chi3_xxxx=float(cfg.get("chi3_xxxx", 1.0)),
            chi3_xxyy=float(cfg.get("chi3_xxyy", 0.3)),
            chi3_xxzz=cfg.get("chi3_xxzz"),
            chi3_zzxx=cfg.get("chi3_zzxx"),
            chi3_zzzz=cfg.get("chi3_zzzz"),
        )
        return self.chi3_scale * mono.chi3

    def _extract_sos_inputs(self, payload: dict[str, Any]):
        energies = _first_present(payload, ("energies_eV", "band_energies_eV", "energies", "E_eV"))
        if energies is None:
            raise ValueError("Missing energies array (energies_eV / band_energies_eV)")
        energies = _to_k_resolved(np.asarray(energies, dtype=float), "energies_eV", square=False)

        occ = _first_present(payload, ("occupations", "occ", "occupancy"))
        if occ is None:
            n_occ = _first_present(payload, ("n_occ", "n_occupied", "valence_bands"), None)
            if n_occ is None:
                raise ValueError("Missing occupations (occupations) or n_occ in SOS dataset")
            occ = np.zeros_like(energies)
            occ[..., :int(n_occ)] = 1.0
        occ = _to_k_resolved(np.asarray(occ, dtype=float), "occupations", square=False)

        mu = _first_present(payload, ("mu", "optical_matrix", "dipole_matrix"))
        if mu is not None:
            mu = np.asarray(mu)
            if mu.ndim == 3 and mu.shape[-1] == 3:
                mx, my, mz = mu[..., 0], mu[..., 1], mu[..., 2]
            elif mu.ndim == 4 and mu.shape[-1] == 3:
                mx, my, mz = mu[..., 0], mu[..., 1], mu[..., 2]
            else:
                raise ValueError(f"Unsupported combined mu shape {mu.shape}; expected (...,3)")
        else:
            mx = _first_present(payload, ("mu_x", "dipole_x", "optical_x", "p_x", "matrix_x"))
            my = _first_present(payload, ("mu_y", "dipole_y", "optical_y", "p_y", "matrix_y"))
            mz = _first_present(payload, ("mu_z", "dipole_z", "optical_z", "p_z", "matrix_z"))
            if mx is None or my is None or mz is None:
                raise ValueError(
                    "Missing optical matrix elements. Provide mu_x/mu_y/mu_z "
                    "or combined mu[...,3]."
                )

        mx = _to_k_resolved(np.asarray(mx, dtype=complex), "mu_x", square=True)
        my = _to_k_resolved(np.asarray(my, dtype=complex), "mu_y", square=True)
        mz = _to_k_resolved(np.asarray(mz, dtype=complex), "mu_z", square=True)

        nk, nband = energies.shape
        if occ.shape != energies.shape:
            if occ.shape[0] == 1 and occ.shape[1] == nband:
                occ = np.repeat(occ, nk, axis=0)
            else:
                raise ValueError(f"occupations shape {occ.shape} incompatible with energies {energies.shape}")

        mats = [mx, my, mz]
        norm_mats = []
        for i, m in enumerate(mats):
            if m.shape[1:] != (nband, nband):
                raise ValueError(f"mu_{'xyz'[i]} shape {m.shape} incompatible with nband={nband}")
            if m.shape[0] == 1 and nk > 1:
                m = np.repeat(m, nk, axis=0)
            if m.shape[0] != nk:
                raise ValueError(f"mu_{'xyz'[i]} k-grid mismatch: {m.shape[0]} vs {nk}")
            norm_mats.append(m)

        weights = _first_present(payload, ("k_weights", "weights"), None)
        if weights is None:
            weights = np.ones(nk, dtype=float) / max(nk, 1)
        else:
            weights = np.asarray(weights, dtype=float).reshape(-1)
            if len(weights) != nk:
                raise ValueError(f"k_weights length {len(weights)} incompatible with nk={nk}")
            s = float(weights.sum())
            if s <= 0:
                raise ValueError("k_weights must have positive sum")
            weights = weights / s

        return energies, occ, norm_mats, weights

    def _chi2_from_sos(self, payload: dict[str, Any]) -> np.ndarray:
        energies, occ, mats, weights = self._extract_sos_inputs(payload)
        omega = self.omega_eV
        gamma = self.broadening_eV
        thr = self.occupation_threshold
        eps = 1e-14

        chi2 = np.zeros((3, 3, 3), dtype=complex)

        for ik, w in enumerate(weights):
            E = energies[ik]
            mu = [m[ik] for m in mats]
            occ_idx = np.where(occ[ik] > thr)[0]
            virt_idx = np.where(occ[ik] <= thr)[0]
            if len(occ_idx) == 0 or len(virt_idx) == 0:
                continue

            chi2_k = np.zeros((3, 3, 3), dtype=complex)
            for v in occ_idx:
                Ev = E[v]
                for c in virt_idx:
                    d1 = complex(E[c] - Ev - 2.0 * omega, -gamma)
                    if abs(d1) < eps:
                        continue
                    # Diagonal (single-transition) contribution.
                    d2_same = complex(E[c] - Ev - omega, -gamma)
                    denom_same = d1 * d2_same
                    if abs(denom_same) >= eps:
                        chi2_k += np.einsum(
                            "a,b,c->abc",
                            [mu[a][v, c] for a in range(3)],
                            [mu[b][c, v] for b in range(3)],
                            [mu[g][v, c] for g in range(3)],
                        ) / denom_same

                    for m in virt_idx:
                        d2 = complex(E[m] - Ev - omega, -gamma)
                        denom = d1 * d2
                        if abs(denom) < eps:
                            continue
                        # χ²_abc ~ μ_vc^a μ_cm^b μ_mv^c / ((E_cv-2ω-iγ)(E_mv-ω-iγ))
                        chi2_k += np.einsum(
                            "a,b,c->abc",
                            [mu[a][v, c] for a in range(3)],
                            [mu[b][c, m] for b in range(3)],
                            [mu[g][m, v] for g in range(3)],
                        ) / denom

            chi2 += w * chi2_k

        # Enforce permutation symmetry on last two indices.
        chi2 = 0.5 * (chi2 + chi2.transpose(0, 2, 1))
        return chi2.real

    def _chi3_from_sos(self, payload: dict[str, Any]) -> np.ndarray:
        energies, occ, mats, weights = self._extract_sos_inputs(payload)
        omega = self.omega_eV
        gamma = self.broadening_eV
        thr = self.occupation_threshold
        eps = 1e-14

        chi3 = np.zeros((3, 3, 3, 3), dtype=complex)

        for ik, w in enumerate(weights):
            E = energies[ik]
            mu = [m[ik] for m in mats]
            occ_idx = np.where(occ[ik] > thr)[0]
            virt_idx = np.where(occ[ik] <= thr)[0]
            if len(occ_idx) == 0 or len(virt_idx) == 0:
                continue

            chi3_k = np.zeros((3, 3, 3, 3), dtype=complex)
            for v in occ_idx:
                Ev = E[v]
                for c in virt_idx:
                    dE = E[c] - Ev
                    denom = (
                        complex(dE - 3.0 * omega, -gamma)
                        * complex(dE - 2.0 * omega, -gamma)
                        * complex(dE - 1.0 * omega, -gamma)
                    )
                    if abs(denom) < eps:
                        continue
                    # Reduced all-transition SOS form:
                    # χ³_abcd ~ μ_vc^a μ_cv^b μ_vc^c μ_cv^d / Π_n(E_cv-nω-iγ)
                    chi3_k += np.einsum(
                        "a,b,c,d->abcd",
                        [mu[a][v, c] for a in range(3)],
                        [mu[b][c, v] for b in range(3)],
                        [mu[g][v, c] for g in range(3)],
                        [mu[d][c, v] for d in range(3)],
                    ) / denom

            chi3 += w * chi3_k

        return chi3.real

    @property
    def chi2(self) -> np.ndarray:
        return self._chi2.copy()

    @property
    def chi3(self) -> np.ndarray:
        return self._chi3.copy()


# Backward-compatible class name kept for older imports/config discussions.
SubstrateFromDFT = ExternalSubstrateData


def substrate_layers(sub) -> list:
    """Distinct leaf layer objects of a substrate (monolayer/external: itself)."""
    if isinstance(sub, BilayerChi2):
        cand = [sub.layer1, sub.layer2]
    elif isinstance(sub, MultilayerChi2):
        cand = list(sub.layers)
    else:
        cand = [sub]
    out, seen = [], set()
    for L in cand:
        if id(L) not in seen:
            seen.add(id(L))
            out.append(L)
    return out


def substrate_chi2_units(sub) -> str:
    """'m2/V' (absolute sheet), 'pm/V' (bulk-like) or 'normalised' (preset)."""
    units = {str(getattr(L, "chi2_units", "normalised")) for L in substrate_layers(sub)}
    if len(units) > 1:
        raise ValueError(f"Substrate layers carry mixed chi2 units {sorted(units)}")
    return units.pop()


def apply_sheet_scale(sub, factor_m2_per_V: float) -> None:
    """Scale normalised preset tensors (chi_yyy = 1) to absolute sheet units."""
    f = float(factor_m2_per_V)
    if not (math.isfinite(f) and f > 0):
        raise ValueError("sheet_scale_m2_per_V must be a positive number")
    for L in substrate_layers(sub):
        if str(getattr(L, "chi2_units", "normalised")) != "normalised":
            raise ValueError("sheet_scale_m2_per_V applies only to normalised preset layers; "
                             f"this layer is already in {L.chi2_units}")
        L._chi2 = L._chi2 * f
        L.chi2_units = "m2/V"


def from_config(cfg: dict) -> Union[MonolayerChi2, BilayerChi2, MultilayerChi2, ExternalSubstrateData]:
    """Build the substrate (see :func:`_from_config_raw`) and resolve its units.

    v3.6: ``chi2.substrate.sheet_scale_m2_per_V`` turns a normalised preset
    (chi_yyy = 1) into an absolute sheet tensor; ``cell_height_ang`` converts
    Wannier90 pm/V tables to sheet units (m^2/V).
    """
    sub = _from_config_raw(cfg)
    sub_cfg = cfg.get("chi2", {}).get("substrate", {}) or {}
    for L in substrate_layers(sub):
        if not hasattr(L, "chi2_units"):
            L.chi2_units = "normalised"
    scale = sub_cfg.get("sheet_scale_m2_per_V")
    if scale is not None:
        apply_sheet_scale(sub, float(scale))
    for L in substrate_layers(sub):
        if not hasattr(L, "chi3_units"):
            L.chi3_units = "normalised"
    s3 = sub_cfg.get("chi3_sheet_scale_m3_per_V2")
    if s3 is not None:
        s3 = float(s3)
        if not (math.isfinite(s3) and s3 > 0):
            raise ValueError("chi3_sheet_scale_m3_per_V2 must be a positive number")
        for L in substrate_layers(sub):
            if L.chi3_units != "normalised":
                raise ValueError(f"chi3 already in {L.chi3_units}; cannot apply chi3_sheet_scale")
            L._chi3 = L._chi3 * s3
            L.chi3_units = "m3/V2"
    # Sensitivity factors on the *resolved* tensors (presets, overrides and
    # external data alike); used by `shine analysis substrate-sensitivity`.
    f2 = float(sub_cfg.get("tensor_scale_chi2", 1.0))
    f3 = float(sub_cfg.get("tensor_scale_chi3", 1.0))
    if f2 != 1.0 or f3 != 1.0:
        for L in substrate_layers(sub):
            L._chi2 = L._chi2 * f2
            L._chi3 = L._chi3 * f3
    sub.chi2_units = substrate_chi2_units(sub)
    u3 = {str(getattr(L, "chi3_units", "normalised")) for L in substrate_layers(sub)}
    if len(u3) > 1:
        raise ValueError(f"Substrate layers carry mixed chi3 units {sorted(u3)}")
    sub.chi3_units = u3.pop()
    return sub


def _from_config_raw(cfg: dict) -> Union[MonolayerChi2, BilayerChi2, MultilayerChi2, ExternalSubstrateData]:
    """Build the substrate object from the *chi2* section of the YAML config.

    Expected YAML structure::

        chi2:
          substrate:
            type: monolayer            # monolayer | bilayer | multilayer | external_data
            material: MoS2             # preset name
            orientation_deg: 0.0
            # Override individual tensor components:
            chi2_yyy: 1.0
            chi3_xxxx: 1.0
            chi3_xxyy: 0.3
            chi3_xxzz: 0.3
            chi3_zzxx: 0.3
            chi3_zzzz: 1.0
            # Bilayer extras:
            material2: WSe2            # for hetero-bilayer
            orientation2_deg: 0.0
            twist_deg: 30.0            # fixed twist
            twist_range: [0, 60, 5]    # or scan: [start, stop, step]
            # External-data extras:
            external_path: /path/to/SHG_data_MoS2/Monolayer
            format: wannier90_shg       # or external_sos_npz
    """
    sub_cfg = cfg.get("chi2", {}).get("substrate", {})
    stype = str(sub_cfg.get("type", "monolayer")).lower().strip()
    # Backward-compatible aliases:
    #  - legacy docs/configs: type=preset + name=MoS2
    #  - newer schema:        type=monolayer + material=MoS2
    mat = str(sub_cfg.get("material", sub_cfg.get("name", "MoS2")))
    ori = float(sub_cfg.get("orientation_deg", 0.0))

    def _want_isymmetric_zero(mode: str) -> bool:
        v = str(sub_cfg.get("twist_zero_reference", "auto")).strip().lower()
        if v in {"none", "off", "false", "0", "constructive"}:
            return False
        if v in {"isymmetric", "i-symmetric", "inversion", "centrosymmetric", "2h"}:
            return True
        # auto
        return (mode == "homo")

    # Collect any component overrides
    override_keys = {"chi2_yyy", "chi2_zzz", "chi2_zxx",
                     "chi3_xxxx", "chi3_xxyy", "chi3_xxzz", "chi3_zzxx", "chi3_zzzz",
                     "point_group"}
    overrides = {k: sub_cfg[k] for k in override_keys if k in sub_cfg}

    monolayer_like = {"monolayer", "single", "ml", "preset"}
    if stype in monolayer_like:
        ml = get_substrate(mat, orientation_deg=ori, **overrides)
        ml.overlay_shift_fracs = [(0.0, 0.0)]
        return ml

    external_like = {"external_data", "external", "ext_data", "ab_initio", "from_dft", "dft"}
    if stype in external_like:
        data_path = (
            sub_cfg.get("external_path")
            or sub_cfg.get("data_path")
            or sub_cfg.get("dft_path")
        )
        data_format = (
            sub_cfg.get("format")
            or sub_cfg.get("data_format")
            or sub_cfg.get("source_format")
            or sub_cfg.get("code")
            or "auto"
        )
        fallback_name = str(sub_cfg.get("fallback_material", mat))
        # v3.6 (C5): an unusable external substrate is an error unless the user
        # explicitly opts in to the preset fallback.
        allow_fallback = bool(sub_cfg.get("allow_fallback", False))
        if not data_path:
            msg = (f"chi2.substrate.type={stype} but no external_path/data_path/dft_path provided.")
            if not allow_fallback:
                raise ValueError(msg + " Set substrate.allow_fallback: true to use the preset "
                                 f"'{fallback_name}' instead.")
            warnings.warn(msg + f" Falling back to preset substrate '{fallback_name}'.")
            return get_substrate(fallback_name, orientation_deg=ori, **overrides)

        try:
            return ExternalSubstrateData(
                external_path=str(data_path),
                code=str(data_format),
                format=str(data_format),
                k_grid=sub_cfg.get("k_grid", [12, 12, 1]),
                broadening_eV=float(sub_cfg.get("broadening_eV", 0.05)),
                omega_eV=float(cfg.get("chi2", {}).get("omega_eV", 0.0)),
                occupation_threshold=float(sub_cfg.get("occupation_threshold", 0.5)),
                inversion_symmetric=sub_cfg.get("inversion_symmetric"),
                orientation_deg=ori,
                point_group=sub_cfg.get("point_group"),
                material=mat,
                chi2_scale=float(sub_cfg.get("chi2_scale", 1.0)),
                chi3_scale=float(sub_cfg.get("chi3_scale", 1.0)),
                chi3_fallback=sub_cfg,
                cell_height_ang=_first_present(
                    sub_cfg, ("cell_height_ang", "L_z_ang", "thickness_ang"), None),
            )
        except Exception as exc:
            if not allow_fallback:
                raise ValueError(
                    f"Could not build external substrate data from {data_path!r}: {exc}"
                ) from exc
            warnings.warn(
                f"Could not build external substrate data ({exc}). "
                f"Falling back to preset substrate '{fallback_name}'."
            )
            return get_substrate(fallback_name, orientation_deg=ori, **overrides)

    if stype in {"multilayer", "nlayer", "stack"}:
        layer_specs = sub_cfg.get("layers", None)

        # Alternate compact syntax:
        #   material1: MoS2
        #   material2: WSe2
        #   orientation_deg1: 0
        #   twist_deg2: 30
        if not isinstance(layer_specs, list):
            layer_specs = []
            i = 1
            while (f"material{i}" in sub_cfg) or (f"name{i}" in sub_cfg):
                li_pg = sub_cfg.get(f"point_group{i}", None)
                if li_pg is None and "point_group" in sub_cfg:
                    li_pg = sub_cfg.get("point_group")
                layer_specs.append({
                    "material": sub_cfg.get(f"material{i}", sub_cfg.get(f"name{i}")),
                    "orientation_deg": sub_cfg.get(f"orientation_deg{i}", 0.0),
                    "twist_deg": sub_cfg.get(f"twist_deg{i}", 0.0),
                    "point_group": li_pg,
                })
                i += 1

        if not layer_specs:
            warnings.warn(
                "substrate.type=multilayer but no layers provided. "
                f"Falling back to monolayer '{mat}'."
            )
            return get_substrate(mat, orientation_deg=ori, **overrides)

        layers: list[MonolayerChi2] = []
        base_twists: list[float] = []
        layer_mats: list[str] = []
        overlay_shift_fracs: list[tuple[float, float]] = []
        scan_layer_idx: Optional[int] = None
        scan_twist_range: Optional[tuple[float, float, float]] = None

        for idx, spec in enumerate(layer_specs):
            if not isinstance(spec, dict):
                raise ValueError(f"Invalid substrate.layers[{idx}] entry: expected mapping.")
            li_mat = str(spec.get("material", spec.get("name", mat)))
            layer_mats.append(li_mat)
            li_ori = float(spec.get("orientation_deg", 0.0))
            li_overrides = {k: spec[k] for k in override_keys if k in spec}
            layers.append(get_substrate(li_mat, orientation_deg=li_ori, **li_overrides))

            li_twist = float(spec.get("twist_deg", 0.0))
            base_twists.append(li_twist)
            # Optional per-layer overlay translation in primitive-fraction coordinates.
            # Example: overlay_translation_frac: [0.3333, 0.6667]
            sfrac = spec.get("overlay_translation_frac", spec.get("translation_frac", None))
            if isinstance(sfrac, (list, tuple)) and len(sfrac) == 2:
                try:
                    overlay_shift_fracs.append((float(sfrac[0]), float(sfrac[1])))
                except Exception:
                    overlay_shift_fracs.append((0.0, 0.0))
            else:
                overlay_shift_fracs.append((0.0, 0.0))

            tr = spec.get("twist_range", None)
            if isinstance(tr, (list, tuple)) and len(tr) == 3:
                if scan_layer_idx is not None:
                    raise ValueError("Only one multilayer entry may define twist_range.")
                scan_layer_idx = idx
                scan_twist_range = tuple(float(x) for x in tr)

        # Optional global scan definition for multilayer:
        # substrate.twist_range + substrate.scan_layer (1-based index)
        gtr = sub_cfg.get("twist_range", None)
        if scan_layer_idx is None and isinstance(gtr, (list, tuple)) and len(gtr) == 3:
            scan_layer = int(sub_cfg.get("scan_layer", len(layers)))
            scan_layer_idx = max(0, min(len(layers) - 1, scan_layer - 1))
            scan_twist_range = tuple(float(x) for x in gtr)

        # For homo-multilayer scan mode, map twist=0 to i-symmetric reference
        # by shifting the scanned layer by +60 deg in the internal frame.
        homo_stack = (len(layer_mats) >= 2 and
                      all(m.lower() == layer_mats[0].lower() for m in layer_mats[1:]))
        scan_twist_zero_shift = 0.0
        if scan_layer_idx is not None and _want_isymmetric_zero("homo" if homo_stack else "hetero"):
            scan_twist_zero_shift = float(sub_cfg.get("isymmetric_shift_deg", 60.0))

        ml = MultilayerChi2(
            layers=layers,
            base_twists_deg=base_twists,
            scan_layer_idx=scan_layer_idx,
            twist_range=scan_twist_range,
            scan_twist_zero_shift_deg=scan_twist_zero_shift,
        )
        # If no explicit per-layer shifts were set, use a 2H-like offset for the
        # scanned layer in homo stacks with i-symmetric zero-reference.
        if all(abs(u) < 1e-14 and abs(v) < 1e-14 for (u, v) in overlay_shift_fracs):
            if (scan_layer_idx is not None and homo_stack and
                    _want_isymmetric_zero("homo")):
                overlay_shift_fracs[int(scan_layer_idx)] = (1.0 / 3.0, 2.0 / 3.0)
        ml.overlay_shift_fracs = overlay_shift_fracs
        return ml

    if stype not in {"bilayer", "twisted_bilayer"}:
        warnings.warn(
            f"Unknown substrate type '{stype}', treating as monolayer preset '{mat}'."
        )
        return get_substrate(mat, orientation_deg=ori, **overrides)

    # Bilayer
    layer1 = get_substrate(mat, orientation_deg=ori, **overrides)
    mat2  = sub_cfg.get("material2", sub_cfg.get("name2", mat))
    ori2  = float(sub_cfg.get("orientation2_deg", 0.0))
    overrides2 = {}
    for k in override_keys:
        k2 = k + "2"
        if k2 in sub_cfg:
            overrides2[k] = sub_cfg[k2]
    # Convenience: for homo-bilayers, if point_group is explicitly provided
    # and point_group2 is omitted, apply the same symmetry to layer-2.
    if ("point_group" in overrides) and ("point_group2" not in sub_cfg):
        if str(mat).lower() == str(mat2).lower():
            overrides2.setdefault("point_group", overrides["point_group"])
    layer2 = get_substrate(mat2, orientation_deg=ori2, **overrides2)

    twist = sub_cfg.get("twist_deg", 0.0)
    twist_range = sub_cfg.get("twist_range", None)
    if isinstance(twist_range, (list, tuple)) and len(twist_range) == 3:
        twist_range = tuple(float(x) for x in twist_range)
    else:
        twist_range = None

    homo_bilayer = (str(mat).lower() == str(mat2).lower())
    twist_zero_shift = 0.0
    if _want_isymmetric_zero("homo" if homo_bilayer else "hetero"):
        twist_zero_shift = float(sub_cfg.get("isymmetric_shift_deg", 60.0))

    bl = BilayerChi2(layer1, layer2,
                     twist_deg=float(twist),
                     twist_range=twist_range,
                     twist_zero_shift_deg=twist_zero_shift)
    # Overlay-only in-plane layer translations (top-view guidance).
    # For homo bilayers with i-symmetric reference, default to a 2H-like shift.
    shift1 = (0.0, 0.0)
    shift2 = (0.0, 0.0)
    if "overlay_translation1_frac" in sub_cfg:
        try:
            s = sub_cfg.get("overlay_translation1_frac")
            shift1 = (float(s[0]), float(s[1]))
        except Exception:
            shift1 = (0.0, 0.0)
    if "overlay_translation2_frac" in sub_cfg:
        try:
            s = sub_cfg.get("overlay_translation2_frac")
            shift2 = (float(s[0]), float(s[1]))
        except Exception:
            shift2 = (0.0, 0.0)
    elif homo_bilayer and _want_isymmetric_zero("homo"):
        # Approximate 2H in-plane registry in primitive-fraction coordinates.
        shift2 = (1.0 / 3.0, 2.0 / 3.0)
    bl.overlay_shift_fracs = [shift1, shift2]
    return bl
