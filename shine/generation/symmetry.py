#!/usr/bin/env python3
"""
Point-group detection (pymatgen preferred) + symmetry-based reorientation.
- Tries to import pymatgen; if missing, auto-installs via pip (requires internet/permissions).
- If pymatgen is unavailable or fails, falls back to an internal lightweight detector.
- Always writes <input_basename>_oriented.xyz in the CURRENT WORKING DIRECTORY.
"""

import argparse
import os
import sys
import math
import subprocess
import numpy as np

# -----------------------------
# Optional pymatgen imports (with auto-install)
# -----------------------------
PMG_OK = False
def ensure_pymatgen():
    global PMG_OK
    try:
        from pymatgen.symmetry.analyzer import PointGroupAnalyzer  # noqa: F401
        from pymatgen.core import Molecule  # noqa: F401
        PMG_OK = True
    except Exception:
        # Try auto-install
        try:
            print("pymatgen not found. Attempting to install: pip install pymatgen")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "pymatgen"])
            from pymatgen.symmetry.analyzer import PointGroupAnalyzer  # noqa: F401
            from pymatgen.core import Molecule  # noqa: F401
            PMG_OK = True
            print("pymatgen installed successfully.")
        except Exception as e:
            print(f"Warning: could not install/import pymatgen ({e}). Falling back to internal detector.")
            PMG_OK = False

# NOTE: ensure_pymatgen() is intentionally NOT called at import time. It is
# only needed by main() (the `shine util symdet` CLI), which calls it lazily
# right before deciding whether to use pymatgen or the internal fallback
# detector. has_inversion_center() and fallback_pointgroup() are pure-numpy
# and never need pymatgen, so merely importing this module (e.g. to reuse
# has_inversion_center() as a lightweight symmetry pre-filter elsewhere)
# must not trigger a network call / pip-install attempt as a side effect.


# -----------------------------
# Utilities
# -----------------------------
def normalize(v):
    v = np.array(v, dtype=float)
    n = np.linalg.norm(v)
    return v if n < 1e-15 else v / n

def is_rotation(R, tol=1e-6):
    R = np.asarray(R, float)
    if not np.allclose(R.T @ R, np.eye(3), atol=tol):
        return False
    return abs(np.linalg.det(R) - 1.0) < 1e-6

def rotation_axis_angle(R):
    R = np.asarray(R, float)
    angle = math.acos(max(-1.0, min(1.0, 0.5*(np.trace(R) - 1.0))))
    w, v = np.linalg.eig(R)
    idx = np.argmin(np.abs(w - 1.0))
    axis = normalize(np.real(v[:, idx]))
    if angle < 1e-8:
        axis = np.array([0.0, 0.0, 1.0])  # arbitrary
    return axis, angle

def nearest_n_from_angle(angle, tol=5e-3):
    if angle < 1e-6:
        return None
    two_pi = 2.0*math.pi
    candidates = [2,3,4,5,6,8,10,12]
    for n in candidates:
        target = two_pi / n
        if abs((angle % two_pi) - target) < tol:
            return n
    n_est = round(two_pi / angle)
    if n_est >= 2 and abs(angle - two_pi/n_est) < 2e-2:
        return n_est
    return None

def build_canonical_frame(z_axis, x_hint=None):
    ez = normalize(z_axis)
    if np.linalg.norm(ez) < 1e-12:
        return np.eye(3)
    if x_hint is None or np.linalg.norm(x_hint) < 1e-12 or abs(np.dot(normalize(x_hint), ez)) > 0.999:
        tmp = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(tmp, ez)) > 0.8:
            tmp = np.array([0.0, 1.0, 0.0])
        ex = normalize(np.cross(ez, np.cross(tmp, ez)))
    else:
        ex = normalize(x_hint - np.dot(x_hint, ez)*ez)
    ey = normalize(np.cross(ez, ex))
    ex = normalize(np.cross(ey, ez))
    # Rows are the new basis vectors (ex, ey, ez)
    R = np.vstack([ex, ey, ez])
    return R

def center_of_mass(coords, masses=None):
    if masses is None:
        masses = np.ones(len(coords))
    masses = np.asarray(masses, float)
    M = masses.sum()
    return (coords * masses[:, None]).sum(axis=0) / M


# -----------------------------
# Safe XYZ reader (no blank-line trimming)
# -----------------------------
def safe_read_xyz(path):
    with open(path, "r") as f:
        lines = f.readlines()
    if len(lines) < 2:
        raise ValueError("XYZ file too short.")
    try:
        n = int(lines[0].split()[0])
        start = 2  # comment line may be empty; that's fine
        atom_lines = lines[start:start+n]
        if len(atom_lines) < n:
            raise ValueError("XYZ claims more atoms than lines provided.")
        elems, coords = [], []
        for ln in atom_lines:
            parts = ln.split()
            if len(parts) < 4:
                raise ValueError(f"Malformed atom line: {ln.strip()}")
            elems.append(parts[0])
            x, y, z = map(float, parts[1:4])
            coords.append([x, y, z])
        return np.array(elems), np.array(coords, float)
    except Exception:
        # Try headerless fallback: assume all lines are atoms
        elems, coords = [], []
        for ln in lines:
            parts = ln.split()
            if len(parts) >= 4 and parts[0].isalpha():
                elems.append(parts[0])
                x, y, z = map(float, parts[1:4])
                coords.append([x, y, z])
        if len(elems) == 0:
            raise
        return np.array(elems), np.array(coords, float)


# -----------------------------
# Fallback symmetry detector
# -----------------------------
def has_inversion_center(coords, elems, tol=0.2, com=None):
    """Test whether a structure has an inversion center at its center of mass
    (unweighted geometric centroid convention, consistent with the rest of
    this module).

    For every atom at position r (relative to the center), there must be an
    atom of the *same element* at position -r within `tol` Angstrom.

    Returns True/False. This is the same test used internally by
    `fallback_pointgroup` to decide the "i" (inversion) part of a point-group
    label such as Ci, C2h, S2n, D_nd, D_nh; it is exposed standalone here so
    it can be reused as a cheap centrosymmetry pre-filter elsewhere (e.g. to
    discard candidate structures whose first hyperpolarizability vanishes by
    symmetry, without needing the full point-group classification).
    """
    coords = np.asarray(coords, float)
    elems = np.asarray(elems)
    if com is None:
        com = center_of_mass(coords)
    X = coords - com
    for e, r in zip(elems, X):
        mask = (elems == e)
        d = np.linalg.norm(X[mask] + r, axis=1)
        if d.size == 0 or np.min(d) > tol:
            return False
    return True


def fallback_pointgroup(coords, elems, tol=0.2):
    coords = np.asarray(coords, float)
    elems = np.asarray(elems)
    com = center_of_mass(coords)
    X = coords - com

    inv_ok = has_inversion_center(coords, elems, tol=tol, com=com)

    # trial axes
    trial = [normalize(v) for v in
             ([1,0,0],[0,1,0],[0,0,1],[1,1,0],[1,0,1],[0,1,1],[1,1,1],[-1,1,1],[1,-1,1],[1,1,-1])]
    def matches(R):
        Y = (X @ R.T)
        for e in set(elems):
            src = Y[elems==e]
            dst = X[elems==e]
            used = np.zeros(len(dst), dtype=bool)
            for p in src:
                d = np.linalg.norm(dst - p, axis=1)
                j = np.argmin(d)
                if used[j] or d[j] > tol:
                    return False
                used[j] = True
        return True

    found_ops = []
    best_n, best_axis = 1, None
    for ax in trial:
        for n in (6,5,4,3,2):
            ok_all = True
            for k in range(1, n):
                ang = 2*math.pi*k/n
                x,y,z = ax
                c, s, C = math.cos(ang), math.sin(ang), 1 - math.cos(ang)
                R = np.array([
                    [c + x*x*C, x*y*C - z*s, x*z*C + y*s],
                    [y*x*C + z*s, c + y*y*C, y*z*C - x*s],
                    [z*x*C - y*s, z*y*C + x*s, c + z*z*C]
                ], float)
                if not matches(R):
                    ok_all = False
                    break
            if ok_all:
                if n > best_n:
                    best_n, best_axis = n, ax
                # store generator
                ang = 2*math.pi/n
                x,y,z = ax
                c, s, C = math.cos(ang), math.sin(ang), 1 - math.cos(ang)
                Rgen = np.array([
                    [c + x*x*C, x*y*C - z*s, x*z*C + y*s],
                    [y*x*C + z*s, c + y*y*C, y*z*C - x*s],
                    [z*x*C - y*s, z*y*C + x*s, c + z*z*C]
                ], float)
                found_ops.append(Rgen)
                break

    if best_n >= 3:
        label = f"C{best_n}"
        if inv_ok and best_n in (3,4,6):
            label = f"D{best_n}d"
        elif inv_ok:
            label = f"C{best_n}h"
    elif best_n == 2:
        label = "C2h" if inv_ok else "C2"
    else:
        label = "Ci" if inv_ok else "C1"
    return label, found_ops


# -----------------------------
# Canonical symmetry-based orientation
# -----------------------------
def symmetry_canonical_orientation(coords, ops):
    if not ops:
        return np.eye(3)
    # pick highest-order axis from provided ops
    best = None
    candidates = []
    for R in ops:
        if not is_rotation(R):
            continue
        axis, angle = rotation_axis_angle(R)
        n = nearest_n_from_angle(angle)
        if n is None or n < 2:
            continue
        candidates.append((n, axis))
        if best is None or n > best[0]:
            best = (n, axis)
    if best is None:
        return np.eye(3)
    nmax, main_axis = best
    # find perpendicular C2 as x-hint, if present
    x_hint = None
    for n, ax in candidates:
        if n == 2 and abs(np.dot(main_axis, ax)) < 0.2:
            x_hint = ax
            break
    return build_canonical_frame(main_axis, x_hint)


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser(description="Point-group detection (pymatgen preferred) + symmetry-based reorientation.")
    ap.add_argument("xyz", help="Input .xyz")
    ap.add_argument("--tol", type=float, default=0.20, help="Tolerance (Å) for symmetry equivalence")
    ap.add_argument("--print-ops", action="store_true", help="Print detected symmetry operation angles/axes")
    args = ap.parse_args()

    ensure_pymatgen()

    # Read atoms safely
    elems, coords = safe_read_xyz(args.xyz)

    # Try pymatgen point group
    pg_label, ops, used_engine = None, [], "fallback"
    if PMG_OK:
        try:
            from pymatgen.core import Molecule
            from pymatgen.symmetry.analyzer import PointGroupAnalyzer
            mol = Molecule(elems.tolist(), coords.tolist())  # Angstrom
            pga = PointGroupAnalyzer(mol, tolerance=args.tol)
            pg_label = pga.sch_symbol            # e.g., "C2h", "D2h", ...
            # Collect only proper rotations for orientation (ignore inversions/mirrors)
            ops = [op.rotation_matrix for op in pga.symmops if abs(np.linalg.det(op.rotation_matrix) - 1.0) < 1e-6]
            used_engine = "pymatgen"
        except Exception as e:
            print(f"Warning: pymatgen PointGroupAnalyzer failed ({e}). Falling back to internal detector.")
            pg_label, ops = None, []
            used_engine = "fallback"

    # Fallback if needed
    if pg_label is None:
        pg_label, ops = fallback_pointgroup(coords, elems, tol=args.tol)

    # Center and orient
    com = center_of_mass(coords)
    X = coords - com
    Rcanon = symmetry_canonical_orientation(X, ops)
    X_oriented = (Rcanon @ X.T).T

    # Safety: ensure counts match before writing
    if len(elems) != len(X_oriented):
        raise RuntimeError(f"Internal error: atom count mismatch ({len(elems)} vs {len(X_oriented)}).")

    # Write oriented structure in CWD
    outname = os.path.join(
        os.getcwd(),
        os.path.splitext(os.path.basename(args.xyz))[0] + "_oriented.xyz"
    )
    with open(outname, "w") as f:
        f.write(f"{len(elems)}\nSymmetry-oriented (canonical); point group={pg_label}; engine={used_engine}\n")
        for s, (x, y, z) in zip(elems, X_oriented):
            f.write(f"{s:2s} {x:12.6f} {y:12.6f} {z:12.6f}\n")

    # Report
    print(f"Detected point group: {pg_label}")
    print(f"Engine used: {used_engine}")
    print(f"Saved oriented structure to: {outname}")

    if args.print_ops and ops:
        print("Symmetry operations (proper rotations) used for orientation:")
        for R in ops:
            if is_rotation(R):
                axis, angle = rotation_axis_angle(R)
                n = nearest_n_from_angle(angle) or "-"
                deg = angle * 180.0 / math.pi
                ax_s = f"[{axis[0]:.3f}, {axis[1]:.3f}, {axis[2]:.3f}]"
                print(f"  angle={deg:8.3f} deg  ~ C{n:<2}  axis={ax_s}")

if __name__ == "__main__":
    main()


