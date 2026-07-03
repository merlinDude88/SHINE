#!/usr/bin/env python3
"""
plot_data.py

Flexible plotting script for Octopus GS summary tables.

Dipole frame note
-----------------
The workflow keeps the molecule fixed and rotates the layer (LayerPCMSurfacePoint /
LayerPCMSurfaceNormalVector) to different tilt angles.  Therefore the Octopus dipole
output is ALREADY in the fixed molecular frame.  By default dipoles are plotted as-is
(molecular frame).  Use --frame layer to rotate them into the tilted layer frame.

Supports three plotting modes:
  aggregated (default) – distribution across all systems for each tilt angle
  separate             – one figure per molecule
  ratio                – systems grouped by acceptor:donor ratio

Figures produced:
  homo_lumo.png  – HOMO / LUMO violin/box distributions
  gap.png        – gap distributions
  dipoles.png    – μx μy μz |μ| distributions

Input formats (mutually exclusive):
  --csv   octopus_gs_summary.csv
  --dat   octopus_gs_summary.dat
  --json  octopus_gs_summary.json

Usage examples:
  python plot_data.py --csv summary.csv
  python plot_data.py --dat summary.dat --mode ratio
  python plot_data.py --csv summary.csv --frame layer --tilt-axis y
  python plot_data.py --csv summary.csv --plot box --mode separate
"""

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt


# ─── utilities ───────────────────────────────────────────────────────────────

def warn(msg: str) -> None:
    print(f"[WARN] {msg}", file=sys.stderr)


def to_float(x):
    try:
        if x is None or str(x).strip() in ("", "-", "None"):
            return None
        return float(x)
    except Exception:
        return None


# ─── readers ─────────────────────────────────────────────────────────────────

def _normalise(r: dict) -> dict:
    return {
        "system": r.get("molecule"),
        "tilt":   to_float(r.get("tilt_deg")),
        "homo":   to_float(r.get("homo_eV")),
        "lumo":   to_float(r.get("lumo_eV")),
        "gap":    to_float(r.get("gap_eV")),
        "mux":    to_float(r.get("dipole_x_D")),
        "muy":    to_float(r.get("dipole_y_D")),
        "muz":    to_float(r.get("dipole_z_D")),
        "mutot":  to_float(r.get("dipole_tot_D")),
    }


def _parse_axis_comment(value: str):
    """
    Parse 'nx,ny,nz' string (from metadata comment) into a normalised tuple.
    Returns (nx, ny, nz) or None on failure.
    """
    try:
        parts = [float(x) for x in value.strip().split(",")]
        if len(parts) != 3:
            return None
        norm = math.sqrt(sum(v**2 for v in parts))
        if norm < 1e-10:
            return None
        return tuple(v / norm for v in parts)
    except Exception:
        return None


def read_csv(path: str) -> tuple:
    """Returns (rows, metadata_dict)."""
    metadata = {}
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        lines = f.readlines()

    # Extract comment-line metadata before the CSV header
    data_lines = []
    for line in lines:
        if line.startswith("# tilt_axis_vec:"):
            v = _parse_axis_comment(line.split(":", 1)[1])
            if v:
                metadata["tilt_axis_vec"] = v
        elif line.startswith("# tilt_axis_spec:"):
            metadata["tilt_axis_spec"] = line.split(":", 1)[1].strip()
        elif line.startswith("# tilt_axis_source:"):
            metadata["tilt_axis_source"] = line.split(":", 1)[1].strip()
        elif line.startswith("# tilt_axis_xyz:"):
            metadata["tilt_axis_xyz"] = line.split(":", 1)[1].strip()
        elif line.startswith("#"):
            pass  # other comment lines — skip
        else:
            data_lines.append(line)

    import io
    reader = csv.DictReader(io.StringIO("".join(data_lines)))
    rows = [_normalise(r) for r in reader]
    return rows, metadata


def read_json(path: str) -> tuple:
    """Returns (rows, metadata_dict).  Supports both list format and {rows,metadata}."""
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    metadata = {}
    if isinstance(payload, list):
        raw_rows = payload
    else:
        raw_rows = payload.get("rows", [])
        raw_meta = payload.get("metadata", {})
        if "tilt_axis_vec" in raw_meta:
            v = raw_meta["tilt_axis_vec"]
            if isinstance(v, (list, tuple)) and len(v) == 3:
                norm = math.sqrt(sum(x**2 for x in v))
                if norm > 1e-10:
                    metadata["tilt_axis_vec"] = tuple(x / norm for x in v)
        for key in ("tilt_axis_spec", "tilt_axis_source", "tilt_axis_xyz"):
            if key in raw_meta:
                metadata[key] = raw_meta[key]
    rows = [_normalise(r) for r in raw_rows]
    return rows, metadata


def read_dat(path: str) -> tuple:
    """Parse the pretty-printed .dat produced by wf_pp.py.  Returns (rows, metadata_dict)."""
    rename = {
        "molecule": "molecule", "tilt": "tilt_deg",
        "HOMO": "homo_eV",   "LUMO": "lumo_eV",   "gap": "gap_eV",
        "muX":  "dipole_x_D", "muY": "dipole_y_D", "muZ": "dipole_z_D",
        "muTot": "dipole_tot_D",
    }
    metadata = {}
    col_names = None
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("# tilt_axis_vec:"):
                v = _parse_axis_comment(line.split(":", 1)[1])
                if v:
                    metadata["tilt_axis_vec"] = v
            elif line.startswith("# tilt_axis_spec:"):
                metadata["tilt_axis_spec"] = line.split(":", 1)[1].strip()
            elif line.startswith("# tilt_axis_source:"):
                metadata["tilt_axis_source"] = line.split(":", 1)[1].strip()
            elif line.startswith("# tilt_axis_xyz:"):
                metadata["tilt_axis_xyz"] = line.split(":", 1)[1].strip()
            elif line.startswith("#") and "molecule" in line:
                col_names = [rename.get(h, h) for h in line.lstrip("#").split()]
            elif line.startswith(" ") and col_names:
                toks = line.split()
                if len(toks) >= 2:
                    rows.append(_normalise(dict(zip(col_names, toks))))
    return rows, metadata


# ─── frame transformation ────────────────────────────────────────────────────

def _parse_tilt_axis(spec: str):
    """
    Parse --tilt-axis value into a normalised (nx, ny, nz) tuple.
    Accepts:
      x / y / z              → cardinal axes
      nx,ny,nz               → arbitrary vector, e.g. '0.707,0.707,0'
      atoms:i,j              → vector from atom i to atom j (1-based indices,
                               requires --xyz to be provided separately)
    Returns either a (nx, ny, nz) tuple, or the string 'atoms:i,j' which
    must be resolved later via resolve_atoms_axis().
    Raises ValueError on bad input.
    """
    s = spec.strip().lower()
    if s == "x":
        return (1.0, 0.0, 0.0)
    if s == "y":
        return (0.0, 1.0, 0.0)
    if s == "z":
        return (0.0, 0.0, 1.0)
    # atoms:i,j syntax — defer resolution until XYZ is available
    m = re.match(r"^atoms:(\d+)[,\s]+(\d+)$", s)
    if m:
        return ("atoms", int(m.group(1)), int(m.group(2)))
    # try comma or whitespace separated float vector
    parts = re.split(r"[,\s]+", s)
    if len(parts) != 3:
        raise ValueError(
            f"--tilt-axis must be x/y/z, nx,ny,nz, or atoms:i,j  (got '{spec}')"
        )
    try:
        nx, ny, nz = (float(p) for p in parts)
    except ValueError:
        raise ValueError(f"--tilt-axis: cannot parse as float vector: '{spec}'")
    norm = math.sqrt(nx**2 + ny**2 + nz**2)
    if norm < 1e-10:
        raise ValueError("--tilt-axis vector has zero length")
    return (nx / norm, ny / norm, nz / norm)


def read_xyz(path: str) -> list:
    """
    Read a .xyz file and return a list of (symbol, x, y, z) tuples (1-based indexing
    preserved by list position: atom i → index i-1).
    """
    atoms = []
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    if len(lines) < 3:
        raise ValueError(f"XYZ file too short: {path}")
    try:
        n_atoms = int(lines[0].strip())
    except ValueError:
        raise ValueError(f"XYZ file first line must be atom count: {path}")
    # line 1 is comment, atoms start at line 2
    for line in lines[2:2 + n_atoms]:
        toks = line.split()
        if len(toks) < 4:
            continue
        atoms.append((toks[0], float(toks[1]), float(toks[2]), float(toks[3])))
    if len(atoms) != n_atoms:
        raise ValueError(f"XYZ: expected {n_atoms} atoms, got {len(atoms)}")
    return atoms


def resolve_atoms_axis(axis_spec: tuple, xyz_path: str) -> tuple:
    """
    Given an ('atoms', i, j) spec and a path to a .xyz file, return the
    normalised vector from atom i to atom j (1-based indices).
    """
    _, i, j = axis_spec
    atoms = read_xyz(xyz_path)
    n = len(atoms)
    if i < 1 or i > n:
        raise ValueError(f"--tilt-axis atoms: index i={i} out of range (1..{n})")
    if j < 1 or j > n:
        raise ValueError(f"--tilt-axis atoms: index j={j} out of range (1..{n})")
    _, xi, yi, zi = atoms[i - 1]
    _, xj, yj, zj = atoms[j - 1]
    dx, dy, dz = xj - xi, yj - yi, zj - zi
    norm = math.sqrt(dx**2 + dy**2 + dz**2)
    if norm < 1e-10:
        raise ValueError(f"--tilt-axis atoms: atoms {i} and {j} are at the same position")
    print(f"[INFO] Tilt axis from atoms {i}→{j}: "
          f"({dx/norm:.4f}, {dy/norm:.4f}, {dz/norm:.4f})")
    return (dx / norm, dy / norm, dz / norm)


def _rodrigues(mx, my, mz, nx, ny, nz, theta):
    """
    Rodrigues' rotation formula: rotate vector (mx,my,mz) by angle theta
    around unit axis (nx,ny,nz).

        v' = v·cos(θ) + (n×v)·sin(θ) + n·(n·v)·(1−cos(θ))
    """
    c, s = math.cos(theta), math.sin(theta)
    dot   = nx * mx + ny * my + nz * mz          # n · v
    # n × v
    cx = ny * mz - nz * my
    cy = nz * mx - nx * mz
    cz = nx * my - ny * mx

    mx2 = mx * c + cx * s + nx * dot * (1 - c)
    my2 = my * c + cy * s + ny * dot * (1 - c)
    mz2 = mz * c + cz * s + nz * dot * (1 - c)
    return mx2, my2, mz2


def _rotate_to_layer_frame(row: dict, axis_vec: tuple) -> dict:
    """
    Rotate dipole from fixed molecular frame INTO the tilted layer frame.

    The molecule is fixed; the layer is rotated by +θ around axis_vec.
    To express the molecular dipole in the layer frame we apply R(+θ)
    via the general Rodrigues formula.
    """
    tilt = row.get("tilt")
    mx, my, mz = row.get("mux"), row.get("muy"), row.get("muz")
    if any(v is None for v in (tilt, mx, my, mz)):
        return row

    nx, ny, nz = axis_vec
    theta = math.radians(tilt)
    mx2, my2, mz2 = _rodrigues(mx, my, mz, nx, ny, nz, theta)

    new = dict(row)
    new["mux"], new["muy"], new["muz"] = mx2, my2, mz2
    new["mutot"] = math.sqrt(mx2**2 + my2**2 + mz2**2)
    return new


def apply_frame(rows: list, frame: str, axis_vec: tuple) -> list:
    """
    frame='mol'   → no-op (Octopus output is already in the molecular frame)
    frame='layer' → rotate into the tilted layer frame via Rodrigues
    """
    if frame == "mol":
        return rows
    return [_rotate_to_layer_frame(r, axis_vec) for r in rows]


# ─── aggregation ─────────────────────────────────────────────────────────────

def extract_ratio(name):
    if name is None:
        return "unknown"
    m = re.search(r"_labels-([A-Za-z0-9\-]+)", name)
    if not m:
        return "unknown"
    labels = m.group(1).split("-")
    acc = sum(1 for x in labels if x in ("F", "CN", "NO2"))
    don = sum(1 for x in labels if x in ("NH2", "OH", "OMe"))
    return f"{acc}:{don}"


def aggregate(rows, key):
    data = defaultdict(list)
    for r in rows:
        t, v = r["tilt"], r[key]
        if t is not None and v is not None:
            data[t].append(v)
    tilts = sorted(data.keys())
    return tilts, [data[t] for t in tilts]


# ─── distribution plot helper ─────────────────────────────────────────────────

def make_distribution(ax, tilts, values, kind="violin", color=None, width=None):
    if not tilts or not any(v for v in values):
        return None
    if kind == "box":
        w = width if width is not None else 2
        vp = ax.boxplot(values, positions=tilts, widths=w, patch_artist=True)
        if color:
            for patch in vp["boxes"]:
                patch.set_facecolor(color)
                patch.set_alpha(0.55)
        return vp
    else:
        w = width if width is not None else 3
        vp = ax.violinplot(values, positions=tilts, widths=w)
        if color:
            for body in vp.get("bodies", []):
                body.set_facecolor(color)
                body.set_alpha(0.55)
            for key in ("cmaxes", "cmins", "cbars", "cmedians"):
                if key in vp:
                    vp[key].set_color(color)
        return vp


# ─── plot functions ───────────────────────────────────────────────────────────

HOMO_COLOR = "#4C72B0"   # blue
LUMO_COLOR = "#DD8452"   # orange


def plot_homo_lumo(rows, outdir, plot_type):
    tilts_h, data_h = aggregate(rows, "homo")
    tilts_l, data_l = aggregate(rows, "lumo")
    if not tilts_h and not tilts_l:
        warn("No HOMO/LUMO data to plot.")
        return

    fig, ax = plt.subplots(figsize=(11, 5))

    make_distribution(ax, tilts_h, data_h, plot_type, color=HOMO_COLOR)
    make_distribution(ax, tilts_l, data_l, plot_type, color=LUMO_COLOR)

    all_tilts = sorted(set(tilts_h) | set(tilts_l))
    ax.set_xticks(all_tilts)
    ax.set_xlabel("Tilt angle (deg)")
    ax.set_ylabel("Energy (eV)")
    ax.set_title("HOMO / LUMO distribution vs tilt")

    homo_patch = mpatches.Patch(facecolor=HOMO_COLOR, alpha=0.7, label="HOMO")
    lumo_patch = mpatches.Patch(facecolor=LUMO_COLOR, alpha=0.7, label="LUMO")
    # Place legend at centre-right of the axes — this lands in the empty gap
    # between the HOMO and LUMO bands regardless of the absolute energy values.
    ax.legend(handles=[homo_patch, lumo_patch],
              loc="center right", framealpha=0.9)

    fig.tight_layout()
    fig.savefig(outdir / "homo_lumo.png", dpi=200)
    plt.close()


def plot_gap(rows, outdir, plot_type):
    tilts, data = aggregate(rows, "gap")
    if not tilts:
        warn("No gap data to plot.")
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    make_distribution(ax, tilts, data, plot_type)
    ax.set_xticks(tilts)
    ax.set_xlabel("Tilt angle (deg)")
    ax.set_ylabel("Gap (eV)")
    ax.set_title("Gap distribution vs tilt")
    fig.tight_layout()
    fig.savefig(outdir / "gap.png", dpi=200)
    plt.close()


def plot_dipoles(rows, outdir, plot_type, frame_label="molecular frame"):
    """
    Two equal-height panels:
      Left  — μx, μy, μz interleaved on ONE shared y-axis (same scale = max range)
      Right — |μ| vs tilt
    Component violins at each tilt are offset so they sit side-by-side without overlap.
    """
    COMP_COLORS = {
        "mux": "#4C72B0",   # blue
        "muy": "#2CA02C",   # green
        "muz": "#D62728",   # red
    }
    COMP_LABELS = {
        "mux": r"$\mu_x$",
        "muy": r"$\mu_y$",
        "muz": r"$\mu_z$",
    }
    components = ["mux", "muy", "muz"]

    # Pre-aggregate
    agg = {k: aggregate(rows, k) for k in components + ["mutot"]}

    has_comp  = any(agg[k][0] for k in components)
    has_total = bool(agg["mutot"][0])
    if not has_comp and not has_total:
        warn("No dipole data to plot.")
        return

    fig, (ax_comp, ax_tot) = plt.subplots(1, 2, figsize=(18, 6))

    # ── Left panel: interleaved components ─────────────────────────────────
    if has_comp:
        # Determine inter-component offset from the tilt step
        all_tilts = sorted(set(t for k in components for t in agg[k][0]))
        step = (all_tilts[1] - all_tilts[0]) if len(all_tilts) > 1 else 10.0
        # Each group of 3 violins spans 60 % of the step; violin width = 20 % of step
        vw      = step * 0.20
        offsets = [-step * 0.22, 0.0, step * 0.22]   # left, centre, right

        for key, offset in zip(components, offsets):
            tilts, data = agg[key]
            if not tilts:
                continue
            shifted = [t + offset for t in tilts]
            make_distribution(ax_comp, shifted, data, plot_type,
                              color=COMP_COLORS[key], width=vw)

        # Shared y-scale: union of all component values
        all_vals = [v for k in components for vals in agg[k][1] for v in vals]
        if all_vals:
            lo, hi = min(all_vals), max(all_vals)
            pad = (hi - lo) * 0.08 or 0.5
            ax_comp.set_ylim(lo - pad, hi + pad)

        ax_comp.set_xticks(all_tilts)
        ax_comp.set_xticklabels([str(int(t)) for t in all_tilts],
                                 rotation=45, ha="right")
        ax_comp.set_xlabel("Tilt angle (deg)")
        ax_comp.set_ylabel("Dipole (Debye)")
        ax_comp.set_title(f"Components  [{frame_label}]")

        legend_patches = [
            mpatches.Patch(facecolor=COMP_COLORS[k], alpha=0.7,
                           label=COMP_LABELS[k])
            for k in components
        ]
        ax_comp.legend(handles=legend_patches, loc="upper center",
                       bbox_to_anchor=(0.5, 1.0), ncol=3,
                       framealpha=0.9, borderpad=0.4)

    # ── Right panel: |μ| ───────────────────────────────────────────────────
    if has_total:
        tilts_t, data_t = agg["mutot"]
        step_t = (tilts_t[1] - tilts_t[0]) if len(tilts_t) > 1 else 10.0
        make_distribution(ax_tot, tilts_t, data_t, plot_type,
                          color=LUMO_COLOR, width=step_t * 0.45)
        ax_tot.set_xticks(tilts_t)
        ax_tot.set_xticklabels([str(int(t)) for t in tilts_t],
                                rotation=45, ha="right")
        ax_tot.set_xlabel("Tilt angle (deg)")
        ax_tot.set_ylabel("Dipole (Debye)")
        ax_tot.set_title(r"Total $|\mu|$  [" + frame_label + "]")

    fig.suptitle(f"Dipole distributions vs tilt  [{frame_label}]", fontsize=12)
    fig.tight_layout()
    fig.savefig(outdir / "dipoles.png", dpi=200)
    plt.close()


# ─── run modes ────────────────────────────────────────────────────────────────

def run_aggregated(rows, outdir, plot_type, frame_label="molecular frame"):
    plot_homo_lumo(rows, outdir, plot_type)
    plot_gap(rows, outdir, plot_type)
    plot_dipoles(rows, outdir, plot_type, frame_label=frame_label)


def run_separate(rows, outdir, plot_type, frame_label="molecular frame"):
    systems = defaultdict(list)
    for r in rows:
        systems[r["system"]].append(r)
    for s, data in systems.items():
        subdir = outdir / str(s)
        subdir.mkdir(exist_ok=True)
        run_aggregated(data, subdir, plot_type, frame_label=frame_label)


def run_ratio(rows, outdir, plot_type, frame_label="molecular frame"):
    groups = defaultdict(list)
    for r in rows:
        groups[extract_ratio(r["system"])].append(r)
    for ratio, data in groups.items():
        subdir = outdir / f"ratio_{ratio}"
        subdir.mkdir(exist_ok=True)
        run_aggregated(data, subdir, plot_type, frame_label=frame_label)


# ─── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Plot Octopus GS summary (csv / dat / json)"
    )

    inp = parser.add_mutually_exclusive_group(required=True)
    inp.add_argument("--csv",  help="CSV summary file from wf_pp.py")
    inp.add_argument("--dat",  help="DAT summary file from wf_pp.py")
    inp.add_argument("--json", help="JSON summary file from wf_pp.py")

    parser.add_argument("--outdir", default="plots")
    parser.add_argument("--mode",   choices=["aggregated", "separate", "ratio"],
                        default="aggregated")
    parser.add_argument("--plot",   choices=["violin", "box"], default="violin")
    parser.add_argument(
        "--frame", choices=["mol", "layer"], default="mol",
        help="Dipole reference frame: mol=molecular/fixed (default), "
             "layer=tilted layer frame",
    )
    parser.add_argument(
        "--tilt-axis", default="y",
        metavar="AXIS",
        help="Axis the layer rotates around. Accepts:\n"
             "  x / y / z           cardinal axis (default: y)\n"
             "  nx,ny,nz            arbitrary vector, e.g. '0.707,0.707,0'\n"
             "  atoms:i,j           vector from atom i to atom j (1-based);\n"
             "                      requires --xyz.\n"
             "Used only with --frame layer.",
    )
    parser.add_argument(
        "--xyz", default=None, metavar="FILE",
        help="Path to the molecular geometry .xyz file. Required when "
             "--tilt-axis atoms:i,j is used.",
    )

    args = parser.parse_args()

    # Parse and validate tilt axis early so errors are caught before reading data
    _user_set_axis = (args.tilt_axis != "y")   # True if user explicitly passed --tilt-axis
    try:
        axis_spec = _parse_tilt_axis(args.tilt_axis)
    except ValueError as e:
        raise SystemExit(f"[ERROR] {e}")

    # Resolve atoms:i,j if needed
    if isinstance(axis_spec, tuple) and axis_spec[0] == "atoms":
        if not args.xyz:
            raise SystemExit(
                "[ERROR] --tilt-axis atoms:i,j requires --xyz <geometry.xyz>"
            )
        try:
            axis_vec = resolve_atoms_axis(axis_spec, args.xyz)
        except (ValueError, FileNotFoundError) as e:
            raise SystemExit(f"[ERROR] {e}")
        i_atom, j_atom = axis_spec[1], axis_spec[2]
        axis_label = f"atoms {i_atom}→{j_atom} " \
                     f"({axis_vec[0]:.3g},{axis_vec[1]:.3g},{axis_vec[2]:.3g})"
    else:
        axis_vec = axis_spec
        axis_label = args.tilt_axis

    # Read data (all readers now return (rows, metadata))
    if args.csv:
        rows, file_meta = read_csv(args.csv);  src = args.csv
    elif args.dat:
        rows, file_meta = read_dat(args.dat);  src = args.dat
    else:
        rows, file_meta = read_json(args.json); src = args.json

    if not rows:
        raise SystemExit(f"[ERROR] No data rows found in {src}")

    # Auto-detect tilt axis from file metadata when --frame layer is requested
    # and the user has not explicitly overridden --tilt-axis
    if args.frame == "layer" and not _user_set_axis and "tilt_axis_vec" in file_meta:
        auto_vec = file_meta["tilt_axis_vec"]
        spec_str = file_meta.get("tilt_axis_spec", f"{auto_vec[0]:.4g},{auto_vec[1]:.4g},{auto_vec[2]:.4g}")
        src_str  = file_meta.get("tilt_axis_source", "data file")
        print(f"[INFO] Auto-detected tilt axis from data: spec='{spec_str}' "
              f"vec=({auto_vec[0]:.4f},{auto_vec[1]:.4f},{auto_vec[2]:.4f}) "
              f"[source: {src_str}]")
        axis_vec   = auto_vec
        axis_label = spec_str
    elif args.frame == "layer" and not _user_set_axis and "tilt_axis_vec" not in file_meta:
        print(f"[WARN] --frame layer requested but no tilt-axis metadata found in {src}. "
              f"Falling back to default axis '{args.tilt_axis}'. "
              f"Re-run wf_pp.py with --cfg to embed axis metadata.")

    rows = apply_frame(rows, args.frame, axis_vec)

    if args.frame == "mol":
        frame_label = "molecular frame"
    else:
        frame_label = f"layer frame, tilt axis={axis_label}"

    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)

    if args.mode == "aggregated":
        run_aggregated(rows, outdir, args.plot, frame_label=frame_label)
    elif args.mode == "separate":
        run_separate(rows, outdir, args.plot, frame_label=frame_label)
    elif args.mode == "ratio":
        run_ratio(rows, outdir, args.plot, frame_label=frame_label)

    print(f"[INFO] Plots written to {outdir}/")


if __name__ == "__main__":
    main()
