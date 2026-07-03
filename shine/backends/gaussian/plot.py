#!/usr/bin/env python
"""
plot_data.py

Plots from gaussian_summary.csv produced by gaussian_pp.py.

Outputs into --outdir:
  - EA_vs_IP_bubbles.png
  - dipole_orientation_polar.png
  - dipole_orientation_polar_quadrant.png
  - dipole_components_violin_abs.png   (by default)

Key features:
  - Optional iso-gap cuts: --iso-gaps g1 g2 ... with tolerance --isogap-tol
    -> EA/IP scatter and BOTH polar plots will show ONLY points near those gaps.
  - Bubble radius scales with dipole magnitude using user-controlled radius range:
      --r-min (pt) --r-max (pt)
    (Matplotlib scatter uses marker area; we convert your radius to area internally.)
  - Bubble edge color encodes XY dipole angle using a cyclic HSV colormap (+X right, +Y up).
  - Optional ratio filter: --ratio 1:0 1:1 ...
  - Violin plot split by acceptor:donor ratio: --violin-split-ratio
    -> ratios are ordered monotonically left→right by increasing (acc/don), with pure acceptors at far right.
    -> counts n=... are printed above each group (readable).
"""

from __future__ import annotations

import argparse
import colorsys
import math
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ------------------------ helpers ------------------------

def parse_count_field(x) -> int:
    """Parse n_acc/n_don columns that may be:
      - int
      - '6'
      - 'F:6'
      - 'CN:2,NH2:1'
    Returns total count.
    """
    if x is None:
        return 0
    if isinstance(x, (int, np.integer)):
        return int(x)
    s = str(x).strip()
    if s == "" or s.lower() in ("na", "nan", "none"):
        return 0
    try:
        return int(s)
    except Exception:
        pass

    total = 0
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            n = part.split(":")[-1].strip()
            try:
                total += int(n)
            except Exception:
                continue
    return total


def _reduce_ratio(a: int, d: int) -> tuple[int, int]:
    a = int(a); d = int(d)
    if a <= 0 and d <= 0:
        return (0, 0)
    # For *pure* cases keep absolute counts so 1:0, 2:0, ... remain distinct.
    if d == 0:
        return (max(a, 0), 0)
    if a == 0:
        return (0, max(d, 0))
    g = math.gcd(abs(a), abs(d))
    return (a // g, d // g)

def ratio_label(n_acc: int, n_don: int) -> str:
    a, d = _reduce_ratio(n_acc, n_don)
    return f"{a}:{d}"

def ratio_sort_key(label: str):
    a, d = map(int, label.split(":"))
    if d == 0:          # 1:0 goes far right
        return (math.inf, a)
    return (a / d, a)   # increasing a/d left→right



def filter_by_isogaps(EA: np.ndarray, IP: np.ndarray, iso_gaps: Optional[List[float]], tol: float) -> np.ndarray:
    """Return boolean mask selecting points with |(IP-EA) - g| <= tol for any g in iso_gaps."""
    if not iso_gaps:
        return np.ones_like(EA, dtype=bool)
    gap = IP - EA
    sel = np.zeros_like(gap, dtype=bool)
    for g0 in iso_gaps:
        sel |= np.abs(gap - float(g0)) <= float(tol)
    return sel


def hsv_from_xy(mx: np.ndarray, my: np.ndarray) -> np.ndarray:
    """Cyclic color from in-plane angle. Returns RGB in [0,1]."""
    ang = np.arctan2(my, mx)  # [-pi, pi]
    hue = (ang + math.pi) / (2.0 * math.pi)  # [0,1)
    rgb = np.zeros((len(hue), 3), dtype=float)
    for i, h in enumerate(hue):
        r, g, b = colorsys.hsv_to_rgb(float(h), 1.0, 1.0)
        rgb[i] = (r, g, b)
    return rgb


def choose_inset_loc(ax, x: np.ndarray, y: np.ndarray, size: float = 0.18) -> Tuple[float, float]:
    """Pick an inset location (axes coords) that minimizes overlap with points."""
    # candidate lower-left corners in axes coords
    candidates = [
        (0.05, 0.05),  # bl
        (0.77, 0.05),  # br
        (0.05, 0.74),  # tl
        (0.77, 0.74),  # tr
        (0.60, 0.55),
        (0.10, 0.55),
    ]
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    # normalize points to axes coords
    xn = (x - xmin) / (xmax - xmin + 1e-12)
    yn = (y - ymin) / (ymax - ymin + 1e-12)

    best = candidates[0]
    best_score = float("inf")
    for (lx, ly) in candidates:
        inside = (xn >= lx) & (xn <= lx + size) & (yn >= ly) & (yn <= ly + size)
        score = inside.sum()
        if score < best_score:
            best_score = score
            best = (lx, ly)
    return best


def draw_hsv_wheel_legend(ax, x: np.ndarray, y: np.ndarray, radius_scale: float = 0.90):
    """Draw a circular HSV color wheel legend (no black rim), labeled +X/-X/+Y/-Y."""
    size = 0.18 * float(radius_scale)
    lx, ly = choose_inset_loc(ax, x, y, size=size)
    inset = ax.inset_axes([lx, ly, size, size])
    inset.set_axis_off()
    inset.set_aspect("equal")

    N = 220
    xx = np.linspace(-1, 1, N)
    yy = np.linspace(-1, 1, N)
    X, Y = np.meshgrid(xx, yy)
    R = np.sqrt(X**2 + Y**2)
    A = np.arctan2(Y, X)
    H = (A + np.pi) / (2*np.pi)

    # build RGB image for pixels inside circle
    img = np.ones((N, N, 4), dtype=float)
    img[..., 3] = 0.0  # transparent by default

    inside = R <= 1.0
    H_in = H[inside].reshape(-1)
    rgb = np.array([colorsys.hsv_to_rgb(float(h), 1.0, 1.0) for h in H_in], dtype=float)
    img_inside = img[inside]
    img_inside[:, 0:3] = rgb
    img_inside[:, 3] = 1.0
    img[inside] = img_inside

    # use imshow (stable) instead of pcolormesh
    inset.imshow(img, origin="lower", extent=(-1, 1, -1, 1), interpolation="bilinear")

    # labels
    inset.text(1.05, 0.00, "+X", ha="left", va="center", fontsize=9, color="k")
    inset.text(-1.05, 0.00, "-X", ha="right", va="center", fontsize=9, color="k")
    inset.text(0.00, 1.05, "+Y", ha="center", va="bottom", fontsize=9, color="k")
    inset.text(0.00, -1.05, "-Y", ha="center", va="top", fontsize=9, color="k")


# ------------------------ plots ------------------------

def plot_ea_ip_bubbles(df: pd.DataFrame, args: argparse.Namespace, outpath: Path):
    # columns
    col_ea = "EA_vert_eV"
    col_ip = "IP_vert_eV"
    col_gap = "gap_vert_eV"

    EA = df[col_ea].to_numpy()
    IP = df[col_ip].to_numpy()
    GAP = df[col_gap].to_numpy() if col_gap in df.columns else (IP - EA)

    mx = df["dipole_x_D"].to_numpy()
    my = df["dipole_y_D"].to_numpy()
    mu = df["dipole_tot_D"].to_numpy()

    good = np.isfinite(EA) & np.isfinite(IP) & np.isfinite(mx) & np.isfinite(my) & np.isfinite(mu)
    EA, IP, GAP, mx, my, mu = EA[good], IP[good], GAP[good], mx[good], my[good], mu[good]

    # optional top-n (for performance / focus)
    if args.top_n is not None and 0 < args.top_n < len(mu):
        idx = np.argsort(mu)[::-1][: args.top_n]
        EA, IP, GAP, mx, my, mu = EA[idx], IP[idx], GAP[idx], mx[idx], my[idx], mu[idx]

    # iso-gap cut: show ONLY selected points
    if args.iso_gaps:
        sel = filter_by_isogaps(EA, IP, args.iso_gaps, args.isogap_tol)
        EA, IP, GAP, mx, my, mu = EA[sel], IP[sel], GAP[sel], mx[sel], my[sel], mu[sel]
        if len(EA) == 0:
            print(f"[WARN] No points within iso-gaps {args.iso_gaps} ± {args.isogap_tol} eV. Skipping EA/IP plot.")
            return

    fig, ax = plt.subplots(figsize=(9.2, 7.2))

    # axis limits: focus on the occupied EA/IP region (avoid huge blank space)
    x0, x1 = float(np.min(EA)), float(np.max(EA))
    y0, y1 = float(np.min(IP)), float(np.max(IP))
    xr = max(x1 - x0, 1e-6)
    yr = max(y1 - y0, 1e-6)
    xpad = max(0.03 * xr, 0.01)
    ypad = max(0.03 * yr, 0.01)
    ax.set_xlim(x0 - xpad, x1 + xpad)
    ax.set_ylim(y0 - ypad, y1 + ypad)

    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    # iso-gap guide lines (slope 1)
    xx = np.array([xmin - 2 * xpad, xmax + 2 * xpad])
    gmin_vis = float((ymin) - (xmax))
    gmax_vis = float((ymax) - (xmin))

    # thin lines every 0.1 eV
    g0 = math.floor(gmin_vis / 0.1) * 0.1
    g1 = math.ceil(gmax_vis / 0.1) * 0.1
    for g in np.arange(g0, g1 + 1e-9, 0.1):
        ax.plot(xx, xx + g, color="gray", lw=0.45, alpha=0.25, zorder=0)

    # thick lines every 0.5 eV + labels
    g0 = math.floor(gmin_vis / 0.5) * 0.5
    g1 = math.ceil(gmax_vis / 0.5) * 0.5
    for g in np.arange(g0, g1 + 1e-9, 0.5):
        ax.plot(xx, xx + g, color="gray", lw=1.25, alpha=0.60, zorder=1)

        # label near right edge, only if visible
        xr = xmax - 0.02 * (xmax - xmin + 1e-12)
        yr = xr + g
        if (ymin) <= yr <= (ymax):
            ax.text(
                xr, yr, f"{g:.1f} eV",
                fontsize=9, rotation=45,
                ha="right", va="bottom",
                color="0.35",
                zorder=2
            )

    # color by angle (HSV)
    rgb = hsv_from_xy(mx, my)

    # bubble radius scaling (radius in pt, convert to area s in pt^2)
    mu_max = float(np.nanmax(mu)) if len(mu) else 1.0
    mu_n = np.clip(mu / (mu_max + 1e-12), 0.0, 1.0)
    r = args.r_min + (args.r_max - args.r_min) * mu_n
    s = r**2  # matplotlib scatter uses marker area in points^2

    # transparency by dipole magnitude (weak dipoles more transparent)
    alpha = args.alpha_min + (args.alpha_max - args.alpha_min) * mu_n
    edge_rgba = np.c_[rgb, alpha]

    ax.scatter(
        EA, IP,
        s=s,
        facecolors="none",
        edgecolors=edge_rgba,
        linewidths=args.linewidth,
        zorder=3,
    )

    ax.set_xlabel("Electron affinity EA (eV)")
    ax.set_ylabel("Ionization potential IP (eV)")

    # N label (top-left)
    ax.text(0.02, 0.98, f"N={len(EA)}", transform=ax.transAxes, ha="left", va="top", fontsize=10, color="k")

    # HSV wheel legend (inside, away from data)
    draw_hsv_wheel_legend(ax, EA, IP, radius_scale=args.legend_radius_scale)

    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    print(f"[OK] Wrote {outpath}")


def plot_dipole_polar(df: pd.DataFrame, args: argparse.Namespace, outpath: Path, quadrant_fold: bool = False):
    mx = df["dipole_x_D"].to_numpy()
    my = df["dipole_y_D"].to_numpy()
    mu = df["dipole_tot_D"].to_numpy()

    good = np.isfinite(mx) & np.isfinite(my) & np.isfinite(mu)
    mx, my, mu = mx[good], my[good], mu[good]

    # optional top-n
    if args.top_n is not None and 0 < args.top_n < len(mu):
        idx = np.argsort(mu)[::-1][: args.top_n]
        mx, my, mu = mx[idx], my[idx], mu[idx]

    # iso-gap cut: show ONLY selected points (requires EA/IP columns)
    if args.iso_gaps and ("EA_vert_eV" in df.columns) and ("IP_vert_eV" in df.columns):
        EA = df["EA_vert_eV"].to_numpy()[good]
        IP = df["IP_vert_eV"].to_numpy()[good]
        if args.top_n is not None and 0 < args.top_n < len(mu):
            EA, IP = EA[idx], IP[idx]
        sel = filter_by_isogaps(EA, IP, args.iso_gaps, args.isogap_tol)
        mx, my, mu = mx[sel], my[sel], mu[sel]
        if len(mu) == 0:
            print(f"[WARN] No points within iso-gaps {args.iso_gaps} ± {args.isogap_tol} eV. Skipping polar plot.")
            return

    if quadrant_fold:
        mx = np.abs(mx)
        my = np.abs(my)

    theta = np.arctan2(my, mx)
    if quadrant_fold:
        # fold to [0, pi/2]
        theta = np.abs(theta)
        theta = np.where(theta > (np.pi/2), np.pi - theta, theta)

    fig = plt.figure(figsize=(7.2, 6.4))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("E")   # +X horizontal to the right
    ax.set_theta_direction(1)         # CCW so +Y is up

    # Full polar dipole plot in grayscale (requested): radius = |mu|.
    r = mu
    ax.scatter(theta, r, s=12, c="0.35", alpha=0.40, edgecolors="none")

    ax.set_rlabel_position(135)
    ax.grid(True, alpha=0.35)

    if quadrant_fold:
        ax.set_thetamin(0)
        ax.set_thetamax(90)
        ax.set_title("Dipole orientation (folded to 1st quadrant): |μx| vs |μy| (radius = |μ|)")
    else:
        ax.set_title("Dipole orientation (XY plane): angle(μx,μy) with radius = |μ|")

    ax.text(0.02, 0.98, f"N={len(mu)}", transform=ax.transAxes, ha="left", va="top", fontsize=10, color="k")

    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    print(f"[OK] Wrote {outpath}")



def plot_dipole_polar_quadrant_gray(df: pd.DataFrame, args: argparse.Namespace, outpath: Path):
    """
    Quadrant (folded) polar plot using absolute in-plane components:
      theta = arctan2(|mu_y|, |mu_x|) in [0, pi/2]
      r     = |mu| (total dipole magnitude)
    Rendered in grayscale and with explicit |mu_x| / |mu_y| labels.
    Respects --top-n and --iso-gaps selection (same logic as plot_dipole_polar).
    """
    mx = df["dipole_x_D"].to_numpy()
    my = df["dipole_y_D"].to_numpy()
    mu = df["dipole_tot_D"].to_numpy()

    good = np.isfinite(mx) & np.isfinite(my) & np.isfinite(mu)
    mx, my, mu = mx[good], my[good], mu[good]

    # optional top-n
    if args.top_n is not None and 0 < args.top_n < len(mu):
        idx = np.argsort(mu)[::-1][: args.top_n]
        mx, my, mu = mx[idx], my[idx], mu[idx]
    else:
        idx = None

    # iso-gap cut: show ONLY selected points (requires EA/IP columns)
    if args.iso_gaps and ("EA_vert_eV" in df.columns) and ("IP_vert_eV" in df.columns):
        EA = df["EA_vert_eV"].to_numpy()[good]
        IP = df["IP_vert_eV"].to_numpy()[good]
        if idx is not None:
            EA, IP = EA[idx], IP[idx]
        sel = filter_by_isogaps(EA, IP, args.iso_gaps, args.isogap_tol)
        mx, my, mu = mx[sel], my[sel], mu[sel]
        if len(mu) == 0:
            print(f"[WARN] No points within iso-gaps {args.iso_gaps} ± {args.isogap_tol} eV. Skipping quadrant polar plot.")
            return

    mx = np.abs(mx)
    my = np.abs(my)

    theta = np.arctan2(my, mx)  # [0, pi/2]
    r = mu

    fig = plt.figure(figsize=(7.2, 7.2))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("E")   # +X horizontal to the right
    ax.set_theta_direction(1)         # CCW so +Y is up
    ax.set_thetamin(0)
    ax.set_thetamax(90)

    # points (gray)
    ax.scatter(theta, r, s=10, c="0.35", alpha=0.40, linewidths=0.0)

    ax.set_rlabel_position(135)
    ax.grid(True, alpha=0.30)

    # title and N
    ax.set_title(r"Folded in-plane dipole: $|\mu_x|$ vs $|\mu_y|$ (radius = $|\mu|$)", pad=18)
    ax.text(0.02, 0.98, f"N={len(r)}", transform=ax.transAxes, ha="left", va="top", fontsize=10, color="k")

    # axis-like labels slightly outside the max radius
    rmax = float(np.nanmax(r)) if len(r) else 1.0
    ax.set_rlim(0, rmax * 1.02)
    ax.text(0.0, rmax * 1.08, r"$|\mu_x|$", ha="left", va="center", fontsize=13, color="0.25")
    ax.text(np.pi/2, rmax * 1.08, r"$|\mu_y|$", ha="center", va="bottom", fontsize=13, color="0.25")

    # prevent cropping
    fig.subplots_adjust(left=0.06, right=0.96, bottom=0.06, top=0.90)
    fig.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Wrote {outpath}")

def plot_dipole_violin_abs(df: pd.DataFrame, args: argparse.Namespace, outpath: Path):
    # Use ONLY dipole data availability (so you don't lose rows because EA/IP missing)
    mx = df["dipole_x_D"].to_numpy()
    my = df["dipole_y_D"].to_numpy()
    mz = df["dipole_z_D"].to_numpy() if "dipole_z_D" in df.columns else np.zeros_like(mx)
    mu = df["dipole_tot_D"].to_numpy()

    good = np.isfinite(mx) & np.isfinite(my) & np.isfinite(mz) & np.isfinite(mu)
    mx, my, mz, mu = np.abs(mx[good]), np.abs(my[good]), np.abs(mz[good]), np.abs(mu[good])

    # optional top-n
    if args.top_n is not None and 0 < args.top_n < len(mu):
        idx = np.argsort(mu)[::-1][: args.top_n]
        mx, my, mz, mu = mx[idx], my[idx], mz[idx], mu[idx]

    series = [mx, my, mz, mu]
    labels = [r"|μx| (D)", r"|μy| (D)", r"|μz| (D)", r"|μ| (D)"]

    yall = np.concatenate(series) if series else np.array([0.0])
    yall = yall[np.isfinite(yall)]
    ymin, ymax = 0.0, float(np.nanmax(yall) * 1.05 if len(yall) else 1.0)
    if ymax <= 0:
        ymax = 1.0
    ylim = (ymin, ymax)

    # default unsplit: one violin per row
    if not args.violin_split_ratio:
        fig, axes = plt.subplots(nrows=4, ncols=1, figsize=(10.5, 8.8), sharex=True)
        for ax, y, lab in zip(axes, series, labels):
            parts = ax.violinplot([y], positions=[1], widths=0.85, showmeans=False, showmedians=True, showextrema=True)
            for pc in parts["bodies"]:
                pc.set_facecolor("0.82")
                pc.set_edgecolor("0.35")
                pc.set_alpha(1.0)
            for kk in ("cmedians", "cbars", "cmins", "cmaxes"):
                if kk in parts:
                    parts[kk].set_color("k")
                    parts[kk].set_linewidth(1.6)
            ax.set_ylabel(lab)
            ax.set_ylim(*ylim)
            ax.grid(axis="y", color="0.9")
            ax.set_xticks([1])
            ax.set_xticklabels(["all"], fontsize=11)

        # Place the total N in the figure margin (avoids overlap with per-group annotations)
        fig.text(0.015, 0.975, f"N={len(mu)}", ha="left", va="top", fontsize=11, color="k")
        fig.suptitle("Dipole component distributions (absolute values)", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(outpath, dpi=200)
        plt.close(fig)
        print(f"[OK] Wrote {outpath}")
        return

    # split by acceptor:donor ratio
    n_acc_raw = df["n_acc"].to_numpy()[good] if "n_acc" in df.columns else np.zeros(int(np.sum(good)), dtype=int)
    n_don_raw = df["n_don"].to_numpy()[good] if "n_don" in df.columns else np.zeros(int(np.sum(good)), dtype=int)
    n_acc = np.array([parse_count_field(v) for v in n_acc_raw], dtype=int)
    n_don = np.array([parse_count_field(v) for v in n_don_raw], dtype=int)
    keys = np.array([ratio_label(a, d) for a, d in zip(n_acc, n_don)], dtype=object)

    uniq, counts = np.unique(keys, return_counts=True)
    keep_mask = counts >= int(args.min_per_ratio)
    keep = uniq[keep_mask]
    keep_counts = {k: int(c) for k, c in zip(uniq, counts)}

    if len(keep) == 0:
        # fallback
        args2 = argparse.Namespace(**vars(args))
        args2.violin_split_ratio = False
        return plot_dipole_violin_abs(df, args2, outpath)

    order_all = sorted(list(keep), key=ratio_sort_key)
    if args.max_ratios is not None and len(order_all) > int(args.max_ratios):
        order = order_all[: int(args.max_ratios)]
    else:
        order = order_all

    positions = np.arange(1, len(order) + 1)

    # widths proportional to sqrt(n) (still comparable), to show sample size
    nvals = np.array([keep_counts.get(k, 0) for k in order], dtype=float)
    nmax = float(np.max(nvals)) if len(nvals) else 1.0
    base_w = 0.90
    widths = base_w * np.sqrt(np.clip(nvals / (nmax + 1e-12), 0.0, 1.0))
    widths = np.clip(widths, 0.22, base_w)

    fig, axes = plt.subplots(nrows=4, ncols=1, figsize=(max(10.5, 0.7*len(order) + 8.0), 9.2), sharex=True)

    for ax, y, lab in zip(axes, series, labels):
        for pos, k, w in zip(positions, order, widths):
            yy = y[keys == k]
            if len(yy) == 0:
                continue
            parts = ax.violinplot([yy], positions=[pos], widths=w, showmeans=False, showmedians=True, showextrema=True)
            for pc in parts["bodies"]:
                pc.set_facecolor("0.82")
                pc.set_edgecolor("0.35")
                pc.set_alpha(1.0)
            for kk in ("cmedians", "cbars", "cmins", "cmaxes"):
                if kk in parts:
                    parts[kk].set_color("k")
                    parts[kk].set_linewidth(1.6)

        ax.set_ylabel(lab, fontsize=11)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", color="0.9")
        ax.tick_params(axis="y", labelsize=10)

    axes[-1].set_xticks(positions)
    axes[-1].set_xticklabels(order, fontsize=11, rotation=0)

    # counts ABOVE each group (x in data coords, y in axes coords) -> never collides with y-scale
    top_ax = axes[0]
    for pos, k in zip(positions, order):
        n = keep_counts.get(k, 0)
        top_ax.text(
            pos,
            0.985,
            f"n={n}",
            transform=top_ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=12,
            color="k",
            clip_on=False,
        )

    # Total N in the figure margin (requested: avoid overlap with group counts)
    fig.text(0.015, 0.975, f"N={len(mu)}", ha="left", va="top", fontsize=11, color="k")

    fig.suptitle("Dipole component distributions split by acceptor:donor ratio (absolute values)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    print(f"[OK] Wrote {outpath}")


# ------------------------ CLI ------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Plot Gaussian post-processing summaries (EA/IP + dipoles).")
    ap.add_argument("--csv", required=True, help="Path to gaussian_summary.csv")
    ap.add_argument("--outdir", required=True, help="Output folder for plots")
    ap.add_argument("--top-n", type=int, default=None, help="Keep only top-N by dipole_tot_D (optional)")
    ap.add_argument("--r-min", type=float, default=0.8, help="Minimum bubble radius (points)")
    ap.add_argument("--r-max", type=float, default=6.0, help="Maximum bubble radius (points)")
    ap.add_argument("--alpha-min", type=float, default=0.15, help="Minimum bubble opacity for weakest dipoles")
    ap.add_argument("--alpha-max", type=float, default=0.95, help="Maximum bubble opacity for strongest dipoles")
    ap.add_argument("--linewidth", type=float, default=1.0, help="Bubble edge line width")
    ap.add_argument("--legend-radius-scale", type=float, default=0.90, help="Scale HSV wheel legend size (0.5..1.2)")

    ap.add_argument("--iso-gaps", nargs="+", type=float, default=None,
                    help="One or more gap values (eV). If set, show ONLY points near those gaps.")
    ap.add_argument("--isogap-tol", type=float, default=0.01, help="Tolerance for --iso-gaps selection (eV).")

    ap.add_argument("--ratio", nargs="+", default=None,
                    help="Filter by acceptor:donor ratios (e.g. --ratio 1:0 1:1).")

    ap.add_argument("--violin-split-ratio", action="store_true",
                    help="Split dipole violins by acceptor:donor ratio (requires n_acc/n_don columns).")
    ap.add_argument(
        "--min-per-ratio",
        type=int,
        default=1,
        help="Min datapoints per ratio group to show (split mode). Use >1 to hide tiny groups.",
    )
    ap.add_argument("--max-ratios", type=int, default=None, help="Cap number of ratio groups (split mode).")

    return ap


def main():
    args = build_parser().parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)

    # Optional ratio filter on FULL df
    if args.ratio:
        if ("n_acc" not in df.columns) or ("n_don" not in df.columns):
            raise KeyError("Requested --ratio but CSV lacks n_acc/n_don columns.")
        n_acc = np.array([parse_count_field(v) for v in df["n_acc"].to_numpy()], dtype=int)
        n_don = np.array([parse_count_field(v) for v in df["n_don"].to_numpy()], dtype=int)
        keys = np.array([ratio_label(a, d) for a, d in zip(n_acc, n_don)], dtype=object)
        want = set([str(r).strip() for r in args.ratio])
        df = df[np.isin(keys, list(want))].reset_index(drop=True)
        if len(df) == 0:
            print(f"[WARN] --ratio {args.ratio} matched 0 rows. No plots produced.")
            return

    # EA/IP bubbles
    plot_ea_ip_bubbles(df, args, outdir / "EA_vs_IP_bubbles.png")

    # polar plots
    plot_dipole_polar(df, args, outdir / "dipole_orientation_polar.png", quadrant_fold=False)
    plot_dipole_polar_quadrant_gray(df, args, outdir / "dipole_orientation_polar_quadrant.png")

    # violins (default on)
    plot_dipole_violin_abs(df, args, outdir / "dipole_components_violin_abs.png")


if __name__ == "__main__":
    main()


