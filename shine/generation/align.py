#!/usr/bin/env python3
"""shine.generation.align — deterministic molecular alignment to Cartesian axes.

Invocation:

  1. Via the shine CLI (as part of --build-wf).

  2. Via workflow YAML (applied before workflow build):
       workflow:
         geo_align: true

  3. Standalone.

Public API:
    atoms, coords = align_geometry("molecule.xyz")
    align_geometry("molecule.xyz", output_path="aligned.xyz")

Alignment strategy
------------------
The procedure has two stages:

  Stage 1 — Out-of-plane (for planar molecules):
      Fits a best-fit plane (SVD) to heavy atoms.  If the RMS distance
      from the plane is below ``plane_threshold`` (default 0.01 Å) the
      molecule is planar and its normal is rotated to +Z.  Otherwise the
      inertia-tensor eigenvectors are used (works for 3-D molecules).

  Stage 2 — In-plane rotation (for planar molecules):
      Three modes, selected automatically:

      (a) Symmetry-based [default when n ≥ 3 detected]:
          Computes the angular structure factor
              Z_n = Σ_i w_i · exp(i·n·φ_i),   φ_i = atan2(y_i, x_i)
          for n = 2…max_n.  The highest n whose score |Z_n| exceeds
          ``symmetry_threshold`` (default 0.15) is adopted as the
          molecular symmetry order.  arg(Z_n)/n gives the angle of the
          primary C_n axis, which is rotated to +X.
          This is the ONLY mode that correctly handles molecules with
          degenerate in-plane inertia (D4h, D6h, …), where the
          inertia-tensor approach gives an arbitrary in-plane rotation.

      (b) Preferred-element axis (legacy):
          Active when ``prefer_axis_atoms`` is set and no C_n≥3 symmetry
          is detected.  The farthest pair of that element defines the axis.

      (c) Farthest heavy-atom pair (legacy):
          Fallback.  The farthest pair among non-hydrogen atoms.

      Use ``--no-symmetry`` / ``no_symmetry=True`` to always use (b)/(c).
      Use ``--force-inplane-inertia`` / ``force_inplane_inertia=True`` to
      fit the molecular plane first and then align the in-plane principal
      axis of the selected atoms to +X.  This is useful for elongated
      molecular cores whose substituents can trigger pseudo-C_n scores.
      Use ``--symmetry-order N`` / ``symmetry_order=N`` to force a
      specific n.
"""
from __future__ import annotations
from typing import Optional

import argparse
import numpy as np
from scipy.spatial.transform import Rotation as R


# ── atomic masses ─────────────────────────────────────────────────────────────

_ATOMIC_MASS = {
    "H":  1.00784,  "He": 4.002602,
    "Li": 6.941,    "Be": 9.0122,
    "C":  12.0107,  "N":  14.0067,   "O":  15.999,
    "F":  18.998403163,
    "Ne": 20.180,   "Na": 22.990,    "Mg": 24.305,
    "Al": 26.982,   "Si": 28.086,
    "P":  30.973761998, "S": 32.065,
    "Cl": 35.45,    "Ar": 39.948,
    "K":  39.098,   "Ca": 40.078,
    "Ti": 47.867,   "V":  50.942,    "Cr": 51.996,
    "Mn": 54.938,   "Fe": 55.845,    "Co": 58.933,
    "Ni": 58.693,   "Cu": 63.546,    "Zn": 65.38,
    "Ge": 72.630,   "As": 74.922,    "Se": 78.971,
    "Br": 79.904,   "Kr": 83.798,
    "Ru": 101.07,   "Pd": 106.42,    "Ag": 107.868,
    "Sn": 118.71,   "I":  126.90447, "Xe": 131.293,
    "Pt": 195.08,   "Au": 196.967,
}


def atomic_mass(sym: str) -> float:
    return _ATOMIC_MASS.get(sym, 12.0)   # fallback: C-like mass


# ── I/O ───────────────────────────────────────────────────────────────────────

def read_xyz(filename):
    with open(filename) as f:
        lines = f.read().splitlines()
    nat = int(lines[0].strip())
    atoms, coords = [], []
    for line in lines[2:2 + nat]:
        if not line.strip():
            continue
        p = line.split()
        atoms.append(p[0])
        coords.append([float(p[1]), float(p[2]), float(p[3])])
    return atoms, np.asarray(coords, dtype=float)


def write_xyz(filename, atoms, coords, comment="Aligned structure"):
    with open(filename, "w") as f:
        f.write(f"{len(atoms)}\n{comment}\n")
        for a, (x, y, z) in zip(atoms, coords):
            f.write(f"{a:2s} {x: .8f} {y: .8f} {z: .8f}\n")


# ── math utilities ────────────────────────────────────────────────────────────

def center_at_com(atoms, coords):
    m = np.array([atomic_mass(a) for a in atoms], dtype=float)
    com = (coords * m[:, None]).sum(axis=0) / m.sum()
    return coords - com


def best_fit_plane_normal(coords):
    """SVD best-fit plane: return (unit_normal, rms_distance_from_plane)."""
    c = coords - coords.mean(axis=0)
    _, _, vh = np.linalg.svd(c, full_matrices=False)
    n = vh[-1] / np.linalg.norm(vh[-1])
    rms = float(np.sqrt(np.mean((c @ n)**2)))
    return n, rms


def rotate_plane_normal_to_z(coords, normal, eps=1e-14):
    """Minimal rotation so that *normal* maps to +Z."""
    z = np.array([0.0, 0.0, 1.0])
    n = normal / np.linalg.norm(normal)
    if np.dot(n, z) < 0:
        n = -n
    axis = np.cross(n, z)
    s = np.linalg.norm(axis)
    if s < eps:
        return coords
    axis /= s
    angle = float(np.arccos(np.clip(np.dot(n, z), -1.0, 1.0)))
    return R.from_rotvec(angle * axis).apply(coords)


def rotate_vector_in_xy_to_x(coords, vec_xy, eps=1e-14):
    """Pure Z-rotation so vec_xy maps to +X."""
    vx, vy = float(vec_xy[0]), float(vec_xy[1])
    if np.hypot(vx, vy) < eps:
        return coords
    return R.from_euler("z", -float(np.arctan2(vy, vx))).apply(coords)


def farthest_pair_vector(coords, indices, use_xy=True):
    """Vector from the farthest atom pair among *indices* (deterministic tie-break)."""
    idx = np.array(indices, dtype=int)
    if len(idx) < 2:
        raise ValueError("Need ≥ 2 atoms to define an axis.")
    pts = coords[idx, :2] if use_xy else coords[idx]
    d2 = np.sum((pts[:, None] - pts[None, :])**2, axis=2)
    mx = float(np.max(d2))
    tol = 1e-12 * max(1.0, mx)
    candidates = sorted(
        (int(idx[a]), int(idx[b]))
        for a, b in np.argwhere(np.abs(d2 - mx) <= tol) if a < b
    )
    i, j = candidates[0] if candidates else (int(idx[0]), int(idx[1]))
    return coords[j] - coords[i]


def inplane_principal_axis_vector(coords, indices, masses):
    """Major in-plane principal axis for a selected atom pool."""
    idx = np.array(indices, dtype=int)
    if len(idx) < 2:
        raise ValueError("Need >= 2 atoms to define an in-plane inertia axis.")
    pts = np.asarray(coords[idx, :2], dtype=float)
    w = np.asarray(masses[idx], dtype=float)
    wsum = float(w.sum())
    if wsum <= 1e-30:
        w = np.ones(len(idx), dtype=float)
        wsum = float(w.sum())
    cen = (pts * w[:, None]).sum(axis=0) / wsum
    x = pts - cen
    cov = (x * w[:, None]).T @ x
    vals, vecs = np.linalg.eigh(cov)
    vec = vecs[:, int(np.argmax(vals))]
    if np.linalg.norm(vec) < 1e-14:
        return farthest_pair_vector(coords, idx, use_xy=True)[:2]
    # Deterministic sign: the dominant Cartesian component is positive.
    if vec[int(np.argmax(np.abs(vec)))] < 0:
        vec *= -1.0
    return vec


def inertia_tensor_mass_weighted(atoms, coords):
    m = np.array([atomic_mass(a) for a in atoms], dtype=float)
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    return np.array([
        [ np.sum(m*(y*y+z*z)), -np.sum(m*x*y),      -np.sum(m*x*z)     ],
        [-np.sum(m*x*y),        np.sum(m*(x*x+z*z)), -np.sum(m*y*z)     ],
        [-np.sum(m*x*z),       -np.sum(m*y*z),        np.sum(m*(x*x+y*y))],
    ], dtype=float)


def deterministic_right_handed_frame(V):
    """Fix sign ambiguities; enforce det(V) = +1."""
    V = np.array(V, dtype=float)
    for k in range(3):
        col = V[:, k]
        if col[np.argmax(np.abs(col))] < 0:
            V[:, k] *= -1.0
    if np.linalg.det(V) < 0:
        V[:, 2] *= -1.0
    return V


def align_by_inertia(atoms, coords):
    _, V = np.linalg.eigh(inertia_tensor_mass_weighted(atoms, coords))
    return coords @ deterministic_right_handed_frame(V)


def _coerce_indices(indices, natoms: int, *, zero_based: bool = False):
    if indices is None:
        return None
    out = []
    for idx in indices:
        i = int(idx) if zero_based else int(idx) - 1
        if not (0 <= i < natoms):
            raise ValueError(f"alignment atom index out of range: {idx} (natoms={natoms})")
        out.append(i)
    return sorted(set(out))


# ── symmetry detection ────────────────────────────────────────────────────────

def detect_symmetry_order_2d(
    coords_2d: np.ndarray,
    masses: np.ndarray,
    max_n: int = 8,
    score_threshold: float = 0.15,
) -> tuple:
    """Detect the highest n-fold rotational symmetry in the XY plane.

    Algorithm — radially-weighted angular structure factor:
        Z_n = Σ_i w_i · exp(i·n·φ_i),   w_i = m_i·r_i / Σ(m_j·r_j)
        φ_i = atan2(y_i, x_i),  r_i = sqrt(x_i²+y_i²)

    Weighting by both mass and radial distance r is critical:
      * Atoms near the centre (e.g. a metal atom at the origin) have
        numerically undefined angles; their r≈0 contribution is
        naturally suppressed to zero.
      * Atoms further from the centre carry more angular information
        about the symmetry, so the heavier weighting is physically
        motivated.

    The score |Z_n| ∈ [0, 1] measures how strongly the mass density
    repeats with angular period 2π/n:
      |Z_n| → 1   for atoms dominated by a single n-fold orbit
      |Z_n| ≈ 1/√N  for a random arrangement (noise floor)

    arg(Z_n)/n gives the exact angle of the primary C_n axis.
    Rotating by −arg(Z_n)/n aligns that axis to +X.

    This is the correct approach for molecules with degenerate in-plane
    inertia (D4h, D6h, …), where the inertia eigenvectors are undefined.

    Parameters
    ----------
    coords_2d       : (N, 2+) array — only columns 0,1 are used
    masses          : (N,) array of atomic masses
    max_n           : highest order to test (default 8)
    score_threshold : minimum |Z_n| to consider a detection (default 0.15)

    Returns
    -------
    n          : int   — highest detected order (1 = none found)
    axis_angle : float — angle [rad] of the C_n primary axis in XY plane
    score      : float — |Z_n| for the returned n (0 if n=1)
    """
    phi = np.arctan2(coords_2d[:, 1], coords_2d[:, 0])
    r = np.linalg.norm(coords_2d[:, :2], axis=1)
    # mass × r weighting: central atoms (r≈0, undefined φ) contribute ~0
    mr = masses * r
    mr_sum = mr.sum()
    if mr_sum < 1e-30:
        return 1, 0.0, 0.0
    w = mr / mr_sum

    # compute (score, n, Z) for every order
    scored = []
    for n in range(2, max_n + 1):
        Z = np.sum(w * np.exp(1j * n * phi))
        scored.append((float(abs(Z)), n, Z))

    # pick the highest n that clears the threshold
    best_n, best_angle, best_score = 1, 0.0, 0.0
    for score, n, Z in sorted(scored, key=lambda x: x[1], reverse=True):
        if score >= score_threshold:
            best_n, best_angle, best_score = n, float(np.angle(Z)) / n, score
            break

    return best_n, best_angle, best_score


# ── core alignment logic ──────────────────────────────────────────────────────

def _do_align(
    atoms,
    coords,
    *,
    force_inertia=False,
    force_inplane_inertia=False,
    plane_threshold=0.01,
    include_h_in_plane_fit=False,
    align_indices=None,
    # in-plane symmetry
    no_symmetry=False,
    symmetry_order=0,
    symmetry_threshold=0.15,
    symmetry_min_n=3,
    symmetry_max_n=8,
    # legacy
    prefer_axis_atoms=None,
    axis_indices=None,
    zero_based=False,
    verbose=True,
):
    """Core alignment logic.  Returns (aligned_coords, comment_str)."""

    def _info(msg):
        if verbose:
            print(msg)

    masses = np.array([atomic_mass(a) for a in atoms], dtype=float)
    ref_idx = sorted(set(int(i) for i in align_indices)) if align_indices is not None else None
    if ref_idx is not None:
        if not ref_idx:
            raise ValueError("align_indices cannot be empty.")
        if min(ref_idx) < 0 or max(ref_idx) >= len(atoms):
            raise ValueError("align_indices out of range.")

    # ── planarity / Stage 1 ──────────────────────────────────────────────────
    if ref_idx is not None:
        fit_idx = ref_idx
        axis_pool_idx = ref_idx
        _info(f"[geo_align] Using {len(ref_idx)} reference atoms for plane/axis alignment.")
    else:
        fit_idx = (
            list(range(len(atoms)))
            if include_h_in_plane_fit
            else ([i for i, a in enumerate(atoms) if a.upper() != "H"]
                  or list(range(len(atoms))))
        )
        axis_pool_idx = fit_idx

    if force_inertia:
        _info("[geo_align] Inertia-tensor alignment (forced).")
        return align_by_inertia(atoms, coords), "Aligned by inertia tensor"

    normal, rms = best_fit_plane_normal(coords[fit_idx])
    _info(f"[geo_align] Planarity RMS = {rms:.6f} Å  "
          f"(threshold = {plane_threshold:.6f} Å)")

    if rms >= plane_threshold:
        _info("[geo_align] Non-planar → inertia-tensor alignment.")
        return align_by_inertia(atoms, coords), "Aligned by inertia tensor"

    _info("[geo_align] Planar → aligning plane to XY.")
    coords_xy = rotate_plane_normal_to_z(coords, normal)

    # ── in-plane inertia degeneracy check (informational) ────────────────────
    x2, y2 = coords_xy[axis_pool_idx, 0], coords_xy[axis_pool_idx, 1]
    m_axis = masses[axis_pool_idx]
    Ixx = float(np.sum(m_axis * y2**2))
    Iyy = float(np.sum(m_axis * x2**2))
    avg_I = (Ixx + Iyy) / 2.0
    deg_rel = abs(Ixx - Iyy) / max(avg_I, 1e-10)
    if deg_rel < 0.02:
        _info(f"[geo_align] In-plane moments degenerate: "
              f"Ixx ≈ Iyy  (|ΔI|/avg = {deg_rel:.2e}). "
              "Inertia-based in-plane orientation is undefined.")

    # ── Stage 2: in-plane rotation ────────────────────────────────────────────
    if force_inplane_inertia:
        vec = inplane_principal_axis_vector(coords_xy, axis_pool_idx, masses)
        coords_final = rotate_vector_in_xy_to_x(coords_xy, vec[:2])
        coords_final[np.abs(coords_final) < 1e-12] = 0.0
        comment = "Aligned planar molecule (plane→XY, in-plane inertia axis→+X)"
        _info("[geo_align] In-plane: principal inertia axis → +X.")
        return coords_final, comment

    # Always compute symmetry; used either for auto-detect or for reporting.
    # Very small reference pools can spuriously satisfy high-order angular
    # structure factors, so require at least symmetry_min_n atoms.
    if len(axis_pool_idx) >= max(3, int(symmetry_min_n)):
        sym_n, sym_angle, sym_score = detect_symmetry_order_2d(
            coords_xy[axis_pool_idx, :2], masses[axis_pool_idx],
            max_n=symmetry_max_n,
            score_threshold=symmetry_threshold,
        )
    else:
        sym_n, sym_angle, sym_score = 1, 0.0, 0.0

    # ── decide which mode to use ──────────────────────────────────────────────
    if symmetry_order > 0:
        # User forced a specific Cn: recompute axis angle for that n
        # Use mass×r weighting (same as detect_symmetry_order_2d)
        phi = np.arctan2(coords_xy[axis_pool_idx, 1], coords_xy[axis_pool_idx, 0])
        r   = np.linalg.norm(coords_xy[axis_pool_idx, :2], axis=1)
        mr  = masses[axis_pool_idx] * r
        w   = mr / max(mr.sum(), 1e-30)
        Z = np.sum(w * np.exp(1j * symmetry_order * phi))
        sym_n = symmetry_order
        sym_angle = float(np.angle(Z)) / symmetry_order
        sym_score = float(abs(Z))
        use_sym = True
        _info(f"[geo_align] Symmetry order forced: C{sym_n}  "
              f"(|Z_{sym_n}| = {sym_score:.3f}, "
              f"axis = {np.degrees(sym_angle):+.1f}°)")

    elif not no_symmetry and sym_n >= symmetry_min_n:
        use_sym = True
        _info(f"[geo_align] C{sym_n} symmetry auto-detected  "
              f"(|Z_{sym_n}| = {sym_score:.3f}, "
              f"axis = {np.degrees(sym_angle):+.1f}°)")

    else:
        use_sym = False
        if no_symmetry:
            _info("[geo_align] Symmetry alignment disabled (--no-symmetry).")
        else:
            reason = (f"C{sym_n} below min_n={symmetry_min_n}"
                      if sym_n > 1 else "none detected")
            _info(f"[geo_align] No Cn≥{symmetry_min_n} symmetry ({reason}) "
                  "→ farthest-pair alignment.")

    # ── apply chosen alignment ────────────────────────────────────────────────
    if use_sym:
        axis_vec = np.array([np.cos(sym_angle), np.sin(sym_angle)])
        coords_final = rotate_vector_in_xy_to_x(coords_xy, axis_vec)
        coords_final[np.abs(coords_final) < 1e-12] = 0.0
        comment = (f"Aligned planar molecule "
                   f"(plane→XY, C{sym_n} axis→+X, |Z_{sym_n}|={sym_score:.3f})")
        _info(f"[geo_align] In-plane: C{sym_n} axis → +X.")

    else:
        # legacy farthest-pair / user-specified axis
        if axis_indices is not None:
            i1, i2 = (axis_indices if zero_based
                      else (axis_indices[0]-1, axis_indices[1]-1))
            if not (0 <= i1 < len(atoms) and 0 <= i2 < len(atoms)):
                raise ValueError("axis_indices out of range.")
            vec = coords_xy[i2] - coords_xy[i1]
            src = f"atoms {i1+1}→{i2+1}"
            _info(f"[geo_align] In-plane axis: user vector {i1+1}→{i2+1}.")

        elif prefer_axis_atoms:
            elem = prefer_axis_atoms
            idx = [i for i in axis_pool_idx if atoms[i] == elem]
            if len(idx) < 2:
                _info(f"[geo_align] Not enough {elem} atoms; using heavy-atom pair.")
                idx = [i for i in axis_pool_idx if atoms[i].upper() != "H"] or list(axis_pool_idx)
            vec = farthest_pair_vector(coords_xy, idx, use_xy=True)
            src = f"farthest {elem}–{elem} pair"
            _info(f"[geo_align] In-plane axis: {src}.")

        else:
            idx = ([i for i in axis_pool_idx if atoms[i].upper() != "H"]
                   or list(axis_pool_idx))
            vec = farthest_pair_vector(coords_xy, idx, use_xy=True)
            src = "farthest heavy pair"
            _info(f"[geo_align] In-plane axis: {src}.")

        coords_final = rotate_vector_in_xy_to_x(coords_xy, vec[:2])
        coords_final[np.abs(coords_final) < 1e-12] = 0.0
        comment = f"Aligned planar molecule (plane→XY, axis→+X via {src})"

    return coords_final, comment


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Deterministic alignment of molecules to Cartesian axes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
In-plane alignment (planar molecules)
--------------------------------------
Default (auto):
  Detects n-fold C_n symmetry via Z_n = Σ w_i·exp(i·n·φ_i).  If the
  score |Z_n| ≥ --symmetry-threshold for n ≥ --symmetry-min-n, the
  C_n axis is aligned to +X.  Works correctly for D4h, D6h, … where
  the inertia tensor gives an arbitrary in-plane rotation.

--no-symmetry:
  Use farthest heavy-atom pair instead (old behaviour).

--symmetry-order N:
  Force exactly C_N regardless of the auto-detected score.

Examples:
  # Mg-phthalocyanine (D4h): auto-detects C4, N–Mg–N bonds → ±X/Y
  python -m vibat.geo_align -i MgPc.xyz -o MgPc_aligned.xyz

  # Force C4, checking the result:
  python -m vibat.geo_align -i molecule.xyz -o out.xyz --symmetry-order 4

  # Old farthest-pair behaviour:
  python -m vibat.geo_align -i molecule.xyz -o out.xyz --no-symmetry
""")
    ap.add_argument("-i", "--input",  required=True)
    ap.add_argument("-o", "--output", required=True)

    pg = ap.add_argument_group("Planarity / Stage-1")
    pg.add_argument("--force-inertia",        action="store_true")
    pg.add_argument("--force-inplane-inertia", action="store_true",
                    help="Fit plane first, then align selected atoms' in-plane principal axis to +X.")
    pg.add_argument("--plane-threshold",      type=float, default=0.01,
                    metavar="Å")
    pg.add_argument("--include-h-in-plane-fit", action="store_true")
    pg.add_argument("--align-atoms", nargs="+", type=int,
                    help="Optional atom indices used as the plane/axis reference.")

    sg = ap.add_argument_group("In-plane symmetry alignment (Stage-2, new)")
    sg.add_argument("--no-symmetry",          action="store_true",
                    help="Use farthest-pair; skip symmetry detection")
    sg.add_argument("--symmetry-order",       type=int, default=0, metavar="N",
                    help="Force C_N symmetry (0 = auto)")
    sg.add_argument("--symmetry-threshold",   type=float, default=0.15,
                    metavar="T",
                    help="|Z_n| threshold for auto-detection (default 0.15)")
    sg.add_argument("--symmetry-min-n",       type=int, default=3, metavar="N",
                    help="Minimum order to trigger auto-symmetry (default 3)")
    sg.add_argument("--symmetry-max-n",       type=int, default=8, metavar="N",
                    help="Maximum order to test (default 8)")

    lg = ap.add_argument_group("Legacy in-plane axis options (fallback)")
    lg.add_argument("--prefer-axis-atoms",  metavar="ELEM")
    lg.add_argument("--axis-indices",       nargs=2, type=int)
    lg.add_argument("--zero-based",         action="store_true")

    args = ap.parse_args()

    atoms, coords = read_xyz(args.input)
    coords = center_at_com(atoms, coords)
    align_indices = _coerce_indices(args.align_atoms, len(atoms), zero_based=args.zero_based)

    aligned, comment = _do_align(
        atoms, coords,
        force_inertia=args.force_inertia,
        force_inplane_inertia=args.force_inplane_inertia,
        plane_threshold=args.plane_threshold,
        include_h_in_plane_fit=args.include_h_in_plane_fit,
        align_indices=align_indices,
        no_symmetry=args.no_symmetry,
        symmetry_order=args.symmetry_order,
        symmetry_threshold=args.symmetry_threshold,
        symmetry_min_n=args.symmetry_min_n,
        symmetry_max_n=args.symmetry_max_n,
        prefer_axis_atoms=args.prefer_axis_atoms,
        axis_indices=tuple(args.axis_indices) if args.axis_indices else None,
        zero_based=args.zero_based,
    )

    write_xyz(args.output, atoms, aligned, comment=comment)
    print(f"[geo_align] Written → {args.output}")
    print(f"[geo_align] {comment}")


if __name__ == "__main__":
    main()


# ─── Public API ───────────────────────────────────────────────────────────────

def align_atoms(
    atoms,
    coords,
    *,
    recenter: bool = True,
    force_inertia: bool = False,
    force_inplane_inertia: bool = False,
    plane_threshold: float = 0.01,
    include_h_in_plane_fit: bool = False,
    align_indices: Optional[list] = None,
    # symmetry
    no_symmetry: bool = False,
    symmetry_order: int = 0,
    symmetry_threshold: float = 0.15,
    symmetry_min_n: int = 3,
    symmetry_max_n: int = 8,
    # legacy
    prefer_axis_atoms: Optional[str] = None,
    axis_indices: Optional[tuple] = None,
    zero_based: bool = False,
    verbose: bool = True,
) -> tuple:
    """Align an in-memory molecular geometry deterministically.

    This is the programmatic counterpart of :func:`align_geometry`; it is used
    by backends that extract coordinates directly from electronic-structure
    outputs and should not need to write a temporary XYZ file first.

    Returns
    -------
    atoms, aligned_coords, comment
    """
    coords = np.asarray(coords, dtype=float)
    if recenter:
        coords = center_at_com(atoms, coords)
    align_indices_zb = _coerce_indices(align_indices, len(atoms), zero_based=zero_based)

    aligned, comment = _do_align(
        atoms,
        coords,
        force_inertia=force_inertia,
        force_inplane_inertia=force_inplane_inertia,
        plane_threshold=plane_threshold,
        include_h_in_plane_fit=include_h_in_plane_fit,
        align_indices=align_indices_zb,
        no_symmetry=no_symmetry,
        symmetry_order=symmetry_order,
        symmetry_threshold=symmetry_threshold,
        symmetry_min_n=symmetry_min_n,
        symmetry_max_n=symmetry_max_n,
        prefer_axis_atoms=prefer_axis_atoms,
        axis_indices=axis_indices,
        zero_based=zero_based,
        verbose=verbose,
    )
    return list(atoms), aligned, comment


def align_geometry(
    input_path: str,
    output_path: Optional[str] = None,
    *,
    force_inertia: bool = False,
    force_inplane_inertia: bool = False,
    plane_threshold: float = 0.01,
    include_h_in_plane_fit: bool = False,
    align_indices: Optional[list] = None,
    # symmetry
    no_symmetry: bool = False,
    symmetry_order: int = 0,
    symmetry_threshold: float = 0.15,
    symmetry_min_n: int = 3,
    symmetry_max_n: int = 8,
    # legacy
    prefer_axis_atoms: Optional[str] = None,
    axis_indices: Optional[tuple] = None,
    zero_based: bool = False,
    verbose: bool = True,
) -> tuple:
    """Align a molecule deterministically to Cartesian axes.

    Parameters
    ----------
    input_path          : path to input XYZ file
    output_path         : if given, write aligned structure here
    force_inertia       : skip planarity check; always use inertia alignment
    force_inplane_inertia : fit plane, then align selected atoms' in-plane
                            principal axis to +X
    plane_threshold     : RMS threshold (Å) for planarity (default 0.01)
    include_h_in_plane_fit : include H in best-fit plane
    align_indices      : optional atom subset used to define plane and axes
    no_symmetry         : disable symmetry alignment; use farthest-pair
    symmetry_order      : force specific C_n (0 = auto)
    symmetry_threshold  : |Z_n| threshold for auto-detection (default 0.15)
    symmetry_min_n      : minimum n to trigger symmetry mode (default 3)
    symmetry_max_n      : maximum n to test (default 8)
    prefer_axis_atoms   : element for preferred in-plane axis (fallback)
    axis_indices        : explicit 1-based axis atom pair (fallback)
    zero_based          : interpret axis_indices as 0-based
    verbose             : print progress messages

    Returns
    -------
    atoms  : list[str]
    coords : np.ndarray shape (N, 3) — aligned coordinates in Å
    """
    atoms, coords = read_xyz(input_path)
    coords = center_at_com(atoms, coords)
    align_indices_zb = _coerce_indices(align_indices, len(atoms), zero_based=zero_based)

    aligned, comment = _do_align(
        atoms, coords,
        force_inertia=force_inertia,
        force_inplane_inertia=force_inplane_inertia,
        plane_threshold=plane_threshold,
        include_h_in_plane_fit=include_h_in_plane_fit,
        align_indices=align_indices_zb,
        no_symmetry=no_symmetry,
        symmetry_order=symmetry_order,
        symmetry_threshold=symmetry_threshold,
        symmetry_min_n=symmetry_min_n,
        symmetry_max_n=symmetry_max_n,
        prefer_axis_atoms=prefer_axis_atoms,
        axis_indices=axis_indices,
        zero_based=zero_based,
        verbose=verbose,
    )

    if output_path is not None:
        write_xyz(output_path, atoms, aligned, comment=comment)
        if verbose:
            print(f"[geo_align] Written → {output_path}")

    return atoms, aligned
