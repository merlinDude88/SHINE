"""chi2.shg_pattern
==================
Generate SHG pattern visualisations.

Plot functions
--------------
1. plot_polar            — azimuthal I(φ) patterns, one line per molecule,
                           multiple channels side by side in one figure.
                           Bare substrate shown as dashed reference.
2. plot_polar_tilt_scan  — polar pattern coloured by tilt angle θ.
3. plot_violins          — distribution of SHG intensity / enhancement η
                           across molecules and orientations.
4. plot_twist_scan       — SHG vs. bilayer twist angle Δφ for multiple
                           molecules and optionally per-layer contributions.
5. plot_enhancement      — scatter: η vs. μ₀cosθ  and  η vs. f_osc.
6. plot_all              — convenience wrapper that calls all of the above
                           and saves to files.

Polarisation channel convention
--------------------------------
  first letter  = polarisation of SHG output (2ω)
  second letter = polarisation of pump input (ω)
  p = x_lab (in-plane), s = y_lab (in-plane), z = surface normal

  All standard channels:  pp, ps, sp, ss
  Out-of-plane channels:  zz, zp, zs, pz, sz  (oblique/near-field geometry)
  To include z channels, add them to channels: [pp, ss, zz]

Bilayer per-layer contributions
---------------------------------
  In twist-scan plots, individual layer contributions are drawn as thin
  dashed lines when show_layers=True:
    layer 1:  same colour, thin dashed (α = 0.45)
    layer 2:  same colour, thin dash-dot (α = 0.45)
"""

from __future__ import annotations

import math
import re
import shutil
import warnings
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors
    from matplotlib.path import Path as MplPath
    from matplotlib.transforms import Affine2D
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False

try:
    from tqdm.auto import tqdm as _tqdm
except Exception:
    _tqdm = None

_LATTICE_OVERLAY_COLOR = "#6f6f6f"
_ALL_POLAR_CHANNELS = ("pp", "ps", "pz", "sp", "ss", "sz", "zp", "zs", "zz")

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _require_mpl():
    if not _HAS_MPL:
        raise ImportError(
            "matplotlib is required for SHG plots. "
            "Install with: pip install matplotlib")


def _apply_plot_style(plot_style: Optional[str]) -> None:
    """Apply a matplotlib style token with light/dark aliases."""
    _require_mpl()
    if plot_style is None:
        return
    tok = str(plot_style).strip()
    if not tok:
        return
    tkl = tok.lower()
    if tkl in ("light", "default", "white"):
        sty = "default"
    elif tkl in ("dark", "dark_background", "black"):
        sty = "dark_background"
    else:
        sty = tok
    try:
        plt.style.use(sty)
    except Exception:
        warnings.warn(f"Unknown plot_style '{plot_style}', falling back to default.")
        try:
            plt.style.use("default")
        except Exception:
            pass


def _set_lattice_overlay_color(color: Optional[str]) -> None:
    """Set global lattice overlay color with safe fallback."""
    global _LATTICE_OVERLAY_COLOR
    if color is None:
        return
    col = str(color).strip()
    if not col:
        return
    try:
        if not mcolors.is_color_like(col):
            warnings.warn(
                f"Invalid lattice_overlay_color '{color}', using default '{_LATTICE_OVERLAY_COLOR}'."
            )
            return
    except Exception:
        return
    _LATTICE_OVERLAY_COLOR = col


def _safe_get_cmap(cmap_name: str, fallback: str = "viridis"):
    """Get colormap by name with safe fallback."""
    name = str(cmap_name or "").strip().lower()
    if name in {"noa_angle", "angle_dark", "dark_angle"}:
        return mcolors.LinearSegmentedColormap.from_list(
            "noa_angle",
            ["#082567", "#2146b5", "#6a1b9a", "#b0006d", "#d7191c", "#9c4a00"],
            N=256,
        )
    if name in {"noa_vibrant", "angle_vibrant", "vibrant_angle"}:
        return mcolors.LinearSegmentedColormap.from_list(
            "noa_vibrant",
            ["#06155f", "#0047ff", "#008cff", "#008a5b", "#5b20d6", "#b0008e", "#d7191c"],
            N=256,
        )
    try:
        return _mpl_cmap(cmap_name)
    except Exception:
        return _mpl_cmap(fallback)


def _mpl_cmap(name):
    """matplotlib.cm.get_cmap was removed in matplotlib 3.9."""
    try:
        import matplotlib
        return matplotlib.colormaps[name] if isinstance(name, str) else name
    except (AttributeError, ImportError):
        return cm.get_cmap(name)


def _fmt_outer_radius(val: float) -> str:
    """Compact readable label for the outer radial tick."""
    try:
        v = float(val)
    except Exception:
        return ""
    av = abs(v)
    if av >= 100:
        return f"{v:.0f}"
    if av >= 10:
        return f"{v:.1f}"
    if av >= 1:
        return f"{v:.2g}"
    return f"{v:.3g}"


def _label_outer_radial_tick_only(ax, n_rings: int = 6) -> None:
    """Keep equally spaced radial grid rings but label only the outer radius."""
    try:
        rmax = float(ax.get_rmax())
    except Exception:
        return
    if not math.isfinite(rmax) or rmax <= 0.0:
        return
    n_rings = max(2, int(n_rings))
    ticks = np.linspace(0.0, rmax, n_rings + 1)[1:]
    labels = [""] * (len(ticks) - 1) + [_fmt_outer_radius(rmax)]
    ax.set_rticks(ticks)
    ax.set_yticklabels(labels)


def _single_hue_cmap(base_color, name: str = "single_hue"):
    """Create a monochromatic gradient colormap around *base_color*."""
    rgb = np.array(mcolors.to_rgb(base_color), dtype=float)
    c_dark = np.clip(rgb * 0.25, 0.0, 1.0)
    c_mid = np.clip(rgb * 0.95, 0.0, 1.0)
    c_light = np.clip(1.0 - (1.0 - rgb) * 0.18, 0.0, 1.0)
    return mcolors.LinearSegmentedColormap.from_list(name, [c_dark, c_mid, c_light], N=256)


def _single_hue_from_cmap(cmap_name: str, name: str):
    """Derive a single-hue gradient from a reference colormap name."""
    cobj = _safe_get_cmap(cmap_name, fallback="viridis")
    base = cobj(0.72)
    return _single_hue_cmap(base, name=name)


def _distinct_single_hue_pair(theta_cmap_name: str, mu_cmap_name: str):
    """Return two visibly distinct single-hue colormaps (theta, mu)."""
    c_theta = _safe_get_cmap(theta_cmap_name, fallback="viridis")
    c_mu = _safe_get_cmap(mu_cmap_name, fallback="plasma")
    base_theta = np.array(c_theta(0.78)[:3], dtype=float)
    base_mu = np.array(c_mu(0.35)[:3], dtype=float)
    # If too close in RGB space, force a warm/cool separation.
    if float(np.linalg.norm(base_theta - base_mu)) < 0.28:
        # Keep theta cooler, push mu to warm orange for clear contrast.
        base_theta = np.array(c_theta(0.78)[:3], dtype=float)
        base_mu = np.array(mcolors.to_rgb("#ff8c00"), dtype=float)
    theta_cm = _single_hue_cmap(base_theta, name="violin_theta_single")
    mu_cm = _single_hue_cmap(base_mu, name="violin_mu_single")
    return theta_cm, mu_cm


def _savefig(fig, path: Path, dpi: int = 150, close: bool = True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    if close:
        plt.close(fig)


def _ep_es(channel: str):
    """Return (e_pump, e_probe) for channel labels [out, in].

    Convention:
      channel[0] = output/probe polarization (2ω)
      channel[1] = input/pump polarization (ω)
    """
    from .tensor import _POLARISATIONS
    e_out = _POLARISATIONS.get(channel[0], np.array([1., 0., 0.]))
    e_in = _POLARISATIONS.get(channel[1], np.array([1., 0., 0.]))
    return e_in, e_out


def _substrate_chi2_for_twist(substrate, twist_deg: Optional[float]) -> Optional[np.ndarray]:
    """Return bare-substrate chi2 tensor for the requested twist (if available)."""
    try:
        if twist_deg is not None and hasattr(substrate, "_effective_at"):
            chi2_ml, _ = substrate._effective_at(float(twist_deg))
            if isinstance(chi2_ml, np.ndarray) and chi2_ml.shape == (3, 3, 3):
                return chi2_ml
        chi2 = getattr(substrate, "chi2", None)
        if isinstance(chi2, np.ndarray) and chi2.shape == (3, 3, 3):
            return chi2
    except Exception:
        return None
    return None


def _substrate_layer_chi2_for_twist(
    substrate,
    twist_deg: Optional[float],
) -> tuple[list[tuple[str, np.ndarray]], Optional[np.ndarray]]:
    """Return per-layer substrate chi2 tensors (if available) and their coherent total."""
    from .substrate import _Rz, rotate_chi2

    layers_out: list[tuple[str, np.ndarray]] = []
    total_out: Optional[np.ndarray] = None
    if substrate is None:
        return layers_out, total_out

    try:
        # Multilayer path.
        if hasattr(substrate, "layers") and isinstance(getattr(substrate, "layers"), (list, tuple)):
            layers = list(getattr(substrate, "layers"))
            base_tw = list(getattr(substrate, "base_twists_deg", [0.0] * len(layers)))
            if len(base_tw) != len(layers):
                base_tw = [0.0] * len(layers)

            scan_idx = getattr(substrate, "scan_layer_idx", None)
            if scan_idx is not None and 0 <= int(scan_idx) < len(base_tw):
                tw_user = float(twist_deg) if twist_deg is not None else float(getattr(substrate, "twist_deg", 0.0))
                tw_eff = tw_user
                if hasattr(substrate, "_map_scan_twist_deg"):
                    try:
                        tw_eff = float(substrate._map_scan_twist_deg(tw_user))
                    except Exception:
                        tw_eff = tw_user
                base_tw[int(scan_idx)] = tw_eff

            for i, (lay, twd) in enumerate(zip(layers, base_tw), start=1):
                chi = getattr(lay, "chi2", None)
                if not (isinstance(chi, np.ndarray) and chi.shape == (3, 3, 3)):
                    continue
                if abs(float(twd)) > 1e-14:
                    R = _Rz(math.radians(float(twd)))
                    chi = rotate_chi2(chi, R)
                layers_out.append((f"L{i}", np.asarray(chi)))

        # Bilayer path.
        elif hasattr(substrate, "layer1") and hasattr(substrate, "layer2"):
            l1 = getattr(substrate, "layer1", None)
            l2 = getattr(substrate, "layer2", None)
            c1 = getattr(l1, "chi2", None)
            c2 = getattr(l2, "chi2", None)
            if isinstance(c1, np.ndarray) and c1.shape == (3, 3, 3):
                layers_out.append(("L1", np.asarray(c1)))
            if isinstance(c2, np.ndarray) and c2.shape == (3, 3, 3):
                tw_user = float(twist_deg) if twist_deg is not None else float(getattr(substrate, "twist_deg", 0.0))
                tw_eff = tw_user
                if hasattr(substrate, "_map_twist_deg"):
                    try:
                        tw_eff = float(substrate._map_twist_deg(tw_user))
                    except Exception:
                        tw_eff = tw_user
                R = _Rz(math.radians(float(tw_eff)))
                layers_out.append(("L2", np.asarray(rotate_chi2(c2, R))))

        # Monolayer/fallback path.
        else:
            c0 = getattr(substrate, "chi2", None)
            if isinstance(c0, np.ndarray) and c0.shape == (3, 3, 3):
                layers_out.append(("L1", np.asarray(c0)))

        if layers_out:
            total = np.zeros((3, 3, 3), dtype=complex)
            for _, chi in layers_out:
                total += np.asarray(chi)
            total_out = total
        else:
            total_out = _substrate_chi2_for_twist(substrate, twist_deg)
    except Exception:
        return [], _substrate_chi2_for_twist(substrate, twist_deg)

    return layers_out, total_out


def _substrate_layer_chi3_for_twist(
    substrate,
    twist_deg: Optional[float],
) -> tuple[list[tuple[str, np.ndarray]], Optional[np.ndarray]]:
    """Return per-layer substrate chi3 tensors (if available) and their coherent total."""
    from .substrate import _Rz, rotate_chi3

    layers_out: list[tuple[str, np.ndarray]] = []
    total_out: Optional[np.ndarray] = None
    if substrate is None:
        return layers_out, total_out

    try:
        # Multilayer path.
        if hasattr(substrate, "layers") and isinstance(getattr(substrate, "layers"), (list, tuple)):
            layers = list(getattr(substrate, "layers"))
            base_tw = list(getattr(substrate, "base_twists_deg", [0.0] * len(layers)))
            if len(base_tw) != len(layers):
                base_tw = [0.0] * len(layers)

            scan_idx = getattr(substrate, "scan_layer_idx", None)
            if scan_idx is not None and 0 <= int(scan_idx) < len(base_tw):
                tw_user = float(twist_deg) if twist_deg is not None else float(getattr(substrate, "twist_deg", 0.0))
                tw_eff = tw_user
                if hasattr(substrate, "_map_scan_twist_deg"):
                    try:
                        tw_eff = float(substrate._map_scan_twist_deg(tw_user))
                    except Exception:
                        tw_eff = tw_user
                base_tw[int(scan_idx)] = tw_eff

            for i, (lay, twd) in enumerate(zip(layers, base_tw), start=1):
                chi = getattr(lay, "chi3", None)
                if not (isinstance(chi, np.ndarray) and chi.shape == (3, 3, 3, 3)):
                    continue
                if abs(float(twd)) > 1e-14:
                    R = _Rz(math.radians(float(twd)))
                    chi = rotate_chi3(chi, R)
                layers_out.append((f"L{i}", np.asarray(chi)))

        # Bilayer path.
        elif hasattr(substrate, "layer1") and hasattr(substrate, "layer2"):
            l1 = getattr(substrate, "layer1", None)
            l2 = getattr(substrate, "layer2", None)
            c1 = getattr(l1, "chi3", None)
            c2 = getattr(l2, "chi3", None)
            if isinstance(c1, np.ndarray) and c1.shape == (3, 3, 3, 3):
                layers_out.append(("L1", np.asarray(c1)))
            if isinstance(c2, np.ndarray) and c2.shape == (3, 3, 3, 3):
                tw_user = float(twist_deg) if twist_deg is not None else float(getattr(substrate, "twist_deg", 0.0))
                tw_eff = tw_user
                if hasattr(substrate, "_map_twist_deg"):
                    try:
                        tw_eff = float(substrate._map_twist_deg(tw_user))
                    except Exception:
                        tw_eff = tw_user
                R = _Rz(math.radians(float(tw_eff)))
                layers_out.append(("L2", np.asarray(rotate_chi3(c2, R))))

        # Monolayer/fallback path.
        else:
            c0 = getattr(substrate, "chi3", None)
            if isinstance(c0, np.ndarray) and c0.shape == (3, 3, 3, 3):
                layers_out.append(("L1", np.asarray(c0)))

        if layers_out:
            total = np.zeros((3, 3, 3, 3), dtype=float)
            for _, chi in layers_out:
                total += np.asarray(chi, dtype=float)
            total_out = total
        else:
            c0 = getattr(substrate, "chi3", None)
            if isinstance(c0, np.ndarray) and c0.shape == (3, 3, 3, 3):
                total_out = np.asarray(c0)
    except Exception:
        c0 = getattr(substrate, "chi3", None)
        if isinstance(c0, np.ndarray) and c0.shape == (3, 3, 3, 3):
            return [], np.asarray(c0)
        return [], None

    return layers_out, total_out


def _plot_substrate_layered_polar_reference(
    ax,
    substrate,
    twist_deg: Optional[float],
    e_pump: np.ndarray,
    e_probe: np.ndarray,
    *,
    n_phi: int = 360,
    normalise: bool = True,
    draw_total: bool = True,
    reference_scale: Optional[float] = None,
) -> dict:
    """Draw coherent total substrate SHG reference on a polar axis."""
    layers, chi2_total = _substrate_layer_chi2_for_twist(substrate, twist_deg)

    handles = []
    labels = []
    n_layers_drawn = 0
    total_drawn = False

    if draw_total and isinstance(chi2_total, np.ndarray) and chi2_total.shape == (3, 3, 3):
        phs, Is, sgns = _azimuthal_intensity_with_sign(chi2_total, e_pump, e_probe, n_points=n_phi)
        if np.nanmax(Is) > 1e-30:
            if (reference_scale is not None) and math.isfinite(float(reference_scale)) and (float(reference_scale) > 1e-30):
                Is = Is / float(reference_scale)
            elif normalise and Is.max() > 1e-30:
                Is = Is / Is.max()
            _plot_signed_polar_curve(
                ax, phs, Is, sgns, color="black",
                linewidth=1.6, alpha=0.08, zorder=7
            )
            _plot_signed_polar_curve(
                ax, phs, Is, sgns, color="red",
                linewidth=0.95, alpha=0.26, zorder=8
            )
            h, = ax.plot([], [], color="red", linewidth=1.0, alpha=0.42)
            handles.append(h)
            labels.append("substrate total")
            total_drawn = True

    return {
        "handles": handles,
        "labels": labels,
        "n_layers_drawn": n_layers_drawn,
        "total_drawn": total_drawn,
    }


def _max_layered_substrate_intensity(
    substrate,
    twist_deg: Optional[float],
    e_pump: np.ndarray,
    e_probe: np.ndarray,
    *,
    n_phi: int = 360,
    normalise: bool = False,
) -> float:
    """Return max polar intensity among per-layer and total substrate references."""
    layers, chi2_total = _substrate_layer_chi2_for_twist(substrate, twist_deg)
    vals: list[float] = []
    for _, chi2_l in layers:
        if not (isinstance(chi2_l, np.ndarray) and chi2_l.shape == (3, 3, 3)):
            continue
        _, I, _ = _azimuthal_intensity_with_sign(chi2_l, e_pump, e_probe, n_points=n_phi)
        if np.nanmax(I) > 1e-30:
            vals.append(1.0 if normalise else float(np.nanmax(I)))
    if isinstance(chi2_total, np.ndarray) and chi2_total.shape == (3, 3, 3):
        _, I, _ = _azimuthal_intensity_with_sign(chi2_total, e_pump, e_probe, n_points=n_phi)
        if np.nanmax(I) > 1e-30:
            vals.append(1.0 if normalise else float(np.nanmax(I)))
    return float(max(vals)) if vals else 0.0


def _substrate_total_max_intensity(
    substrate,
    twist_deg: Optional[float],
    e_pump: np.ndarray,
    e_probe: np.ndarray,
    *,
    n_phi: int = 360,
) -> float:
    """Return max substrate-only intensity using coherent total if available."""
    layers, chi2_total = _substrate_layer_chi2_for_twist(substrate, twist_deg)
    vals: list[float] = []
    if isinstance(chi2_total, np.ndarray) and chi2_total.shape == (3, 3, 3):
        _, I, _ = _azimuthal_intensity_with_sign(chi2_total, e_pump, e_probe, n_points=n_phi)
        if np.nanmax(I) > 1e-30:
            vals.append(float(np.nanmax(I)))
    else:
        for _, chi2_l in layers:
            if not (isinstance(chi2_l, np.ndarray) and chi2_l.shape == (3, 3, 3)):
                continue
            _, I, _ = _azimuthal_intensity_with_sign(chi2_l, e_pump, e_probe, n_points=n_phi)
            if np.nanmax(I) > 1e-30:
                vals.append(float(np.nanmax(I)))
    return float(max(vals)) if vals else 0.0


def _estimate_global_polar_rmax(
    df_ref: pd.DataFrame,
    substrate,
    channels: list[str],
    *,
    n_phi: int = 360,
    show_substrate_reference: bool = True,
) -> Optional[float]:
    """Estimate one absolute radial max to reuse across all unnormalized polar plots."""
    rows = df_ref.copy()
    if rows.empty or not channels:
        return None

    nphi_scale = max(36, min(120, int(max(1, n_phi) // 3)))
    gmax = 0.0

    # Limit expensive estimation on huge datasets while keeping broad coverage.
    idxs = rows.index.to_numpy()
    nmax = 1200
    if len(idxs) > nmax:
        pick = np.linspace(0, len(idxs) - 1, nmax, dtype=int)
        rows = rows.loc[idxs[pick]]

    for _, row in rows.iterrows():
        chi2 = row.get("chi2_eff")
        if not (isinstance(chi2, np.ndarray) and chi2.shape == (3, 3, 3)):
            continue
        for ch in channels:
            ep, es = _ep_es(ch)
            _, I, _ = _azimuthal_intensity_with_sign(chi2, ep, es, n_points=nphi_scale)
            if np.nanmax(I) > 1e-30:
                gmax = max(gmax, float(np.nanmax(I)))

    if bool(show_substrate_reference):
        twists = [None]
        if "twist_deg" in rows.columns and rows["twist_deg"].notna().any():
            u = sorted(rows["twist_deg"].dropna().astype(float).unique().tolist())
            # Keep estimate bounded in cost for wide twist grids.
            if len(u) > 24:
                pick = np.linspace(0, len(u) - 1, 24, dtype=int)
                u = [u[i] for i in pick]
            twists = u
        for tw in twists:
            for ch in channels:
                ep, es = _ep_es(ch)
                gmax = max(gmax, _max_layered_substrate_intensity(
                    substrate, tw, ep, es, n_phi=nphi_scale, normalise=False
                ))

    if gmax > 0.0 and math.isfinite(gmax):
        return 1.03 * float(gmax)
    return None


def _azimuthal_intensity_with_sign(
    chi2: np.ndarray,
    e_pump: np.ndarray,
    e_probe: np.ndarray,
    n_points: int = 360,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return azimuthal SHG intensity and phase-sign proxy sign(Re[A])."""
    from .substrate import _Rz
    from .tensor import rotate_chi2, shg_amplitude

    phis = np.linspace(0.0, 360.0, int(n_points), endpoint=False)
    I = np.empty(len(phis), dtype=float)
    sgn = np.empty(len(phis), dtype=float)
    for i, ph in enumerate(phis):
        R = _Rz(math.radians(float(ph)))
        chi2_rot = rotate_chi2(chi2, R)
        amp = shg_amplitude(chi2_rot, e_pump, e_probe)
        I[i] = float(abs(amp) ** 2)
        re = float(np.real(amp))
        sgn[i] = 1.0 if re >= 0.0 else -1.0
    return phis, I, sgn


def _azimuthal_intensity_chi3_norm(
    chi3: np.ndarray,
    e_pump: np.ndarray,
    e_probe: np.ndarray,
    n_points: int = 360,
) -> tuple[np.ndarray, np.ndarray]:
    """Return azimuthal channel response from chi3 as ||B_l||^2.

    B_l(phi) = sum_{i,j,k} chi3_{ijkl}(phi) e_probe_i e_pump_j e_pump_k
    I(phi)   = sum_l |B_l(phi)|^2
    """
    from .substrate import _Rz, rotate_chi3

    phis = np.linspace(0.0, 360.0, int(n_points), endpoint=False)
    I = np.empty(len(phis), dtype=float)
    for i, ph in enumerate(phis):
        R = _Rz(math.radians(float(ph)))
        chi3_rot = rotate_chi3(chi3, R)
        bvec = np.einsum("ijkl,i,j,k->l", chi3_rot, e_probe, e_pump, e_pump)
        I[i] = float(np.real(np.vdot(bvec, bvec)))
    return phis, I


def _plot_substrate_tensor_channel_grids(
    substrate,
    outdir: Path,
    *,
    twist_deg: Optional[float] = None,
    channels: Optional[list[str]] = None,
    n_phi: int = 360,
    dpi: int = 150,
    lattice_overlay: bool = True,
    lattice_overlay_kind: str = "auto",
    lattice_overlay_alpha: float = 0.10,
    shared_polar_scale: bool = True,
) -> dict[str, Path]:
    """Write substrate-only chi2/chi3 channel-polar summary grids."""
    _require_mpl()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    chans = list(channels or _ALL_POLAR_CHANNELS)
    chans = [c for c in chans if isinstance(c, str) and len(c) == 2 and c[0] in "psz" and c[1] in "psz"]
    if not chans:
        chans = list(_ALL_POLAR_CHANNELS)

    layer_cmap = _mpl_cmap("tab10")

    # ---- chi2 substrate-only ----
    layers2, total2 = _substrate_layer_chi2_for_twist(substrate, twist_deg)
    if isinstance(total2, np.ndarray) and total2.shape == (3, 3, 3):
        n_rows, n_cols = _grid_shape(len(chans), max_cols=3)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 4.2 * n_rows),
                                 subplot_kw={"projection": "polar"})
        if not isinstance(axes, np.ndarray):
            axes = np.array([[axes]])
        axes_flat = axes.ravel()

        shared_rmax = None
        if bool(shared_polar_scale):
            gmax = 0.0
            for ch in chans:
                ep, es = _ep_es(ch)
                for _, chi_l in layers2:
                    if isinstance(chi_l, np.ndarray) and chi_l.shape == (3, 3, 3):
                        _, I_l, _ = _azimuthal_intensity_with_sign(chi_l, ep, es, n_points=n_phi)
                        gmax = max(gmax, float(np.nanmax(I_l)))
                _, I_t, _ = _azimuthal_intensity_with_sign(total2, ep, es, n_points=n_phi)
                gmax = max(gmax, float(np.nanmax(I_t)))
            if gmax > 0.0:
                shared_rmax = 1.03 * gmax

        for i, ch in enumerate(chans):
            ax = axes_flat[i]
            ep, es = _ep_es(ch)

            # Per-layer overlays (mainly useful for bilayer/multilayer).
            for li, (lname, chi_l) in enumerate(layers2):
                if not (isinstance(chi_l, np.ndarray) and chi_l.shape == (3, 3, 3)):
                    continue
                ph, I_l, s_l = _azimuthal_intensity_with_sign(chi_l, ep, es, n_points=n_phi)
                col = layer_cmap(li if li <= 9 else (li % 10) / 9.0)
                _plot_signed_polar_curve(ax, ph, I_l, s_l, color=col, linewidth=1.0, alpha=0.75, zorder=3)

            ph, I_t, s_t = _azimuthal_intensity_with_sign(total2, ep, es, n_points=n_phi)
            _plot_signed_polar_curve(ax, ph, I_t, s_t, color="red", linewidth=1.25, alpha=0.65, zorder=4)

            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)
            if shared_rmax is not None and math.isfinite(shared_rmax) and shared_rmax > 0.0:
                ax.set_ylim(0.0, float(shared_rmax))
            if lattice_overlay:
                _draw_fixed_twist_layered_lattice_overlay(
                    ax, substrate=substrate, rows=None,
                    lattice_kind=lattice_overlay_kind,
                    alpha=float(lattice_overlay_alpha),
                )
            ax.set_title(ch, fontsize=10, pad=8)
            ax.tick_params(labelsize=8)

        for j in range(len(chans), len(axes_flat)):
            axes_flat[j].axis("off")

        # Shared legend
        handles, labels = [], []
        if len(layers2) > 1:
            for li, (lname, _) in enumerate(layers2):
                col = layer_cmap(li if li <= 9 else (li % 10) / 9.0)
                h, = axes_flat[0].plot([], [], color=col, linewidth=1.4, alpha=0.80)
                handles.append(h)
                labels.append(f"layer {lname}")
        htot, = axes_flat[0].plot([], [], color="red", linewidth=1.4, alpha=0.70)
        handles.append(htot)
        labels.append("total")
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
                   ncol=max(2, min(5, len(labels))), fontsize=8, framealpha=0.72)

        twtxt = "" if twist_deg is None else f" (twist={float(twist_deg):.2f}° ref)"
        fig.suptitle(f"Substrate-only χ² polar channels{twtxt}", fontsize=12, y=1.04)
        fig.subplots_adjust(left=0.04, right=0.98, bottom=0.04, top=0.90, wspace=0.26, hspace=0.28)
        p2 = outdir / "chi2_sub_polar_grid.png"
        _savefig(fig, p2, dpi=dpi)
        saved["chi2_sub_grid"] = p2

    # ---- chi3 substrate-only ----
    layers3, total3 = _substrate_layer_chi3_for_twist(substrate, twist_deg)
    if isinstance(total3, np.ndarray) and total3.shape == (3, 3, 3, 3):
        n_rows, n_cols = _grid_shape(len(chans), max_cols=3)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 4.2 * n_rows),
                                 subplot_kw={"projection": "polar"})
        if not isinstance(axes, np.ndarray):
            axes = np.array([[axes]])
        axes_flat = axes.ravel()

        shared_rmax = None
        if bool(shared_polar_scale):
            gmax = 0.0
            for ch in chans:
                ep, es = _ep_es(ch)
                for _, chi_l in layers3:
                    if isinstance(chi_l, np.ndarray) and chi_l.shape == (3, 3, 3, 3):
                        _, I_l = _azimuthal_intensity_chi3_norm(chi_l, ep, es, n_points=n_phi)
                        gmax = max(gmax, float(np.nanmax(I_l)))
                _, I_t = _azimuthal_intensity_chi3_norm(total3, ep, es, n_points=n_phi)
                gmax = max(gmax, float(np.nanmax(I_t)))
            if gmax > 0.0:
                shared_rmax = 1.03 * gmax

        for i, ch in enumerate(chans):
            ax = axes_flat[i]
            ep, es = _ep_es(ch)

            for li, (lname, chi_l) in enumerate(layers3):
                if not (isinstance(chi_l, np.ndarray) and chi_l.shape == (3, 3, 3, 3)):
                    continue
                ph, I_l = _azimuthal_intensity_chi3_norm(chi_l, ep, es, n_points=n_phi)
                col = layer_cmap(li if li <= 9 else (li % 10) / 9.0)
                ax.plot(np.radians(ph), I_l, color=col, linewidth=1.0, alpha=0.75, zorder=3)

            ph, I_t = _azimuthal_intensity_chi3_norm(total3, ep, es, n_points=n_phi)
            ax.plot(np.radians(ph), I_t, color="red", linewidth=1.25, alpha=0.65, zorder=4)

            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)
            if shared_rmax is not None and math.isfinite(shared_rmax) and shared_rmax > 0.0:
                ax.set_ylim(0.0, float(shared_rmax))
            if lattice_overlay:
                _draw_fixed_twist_layered_lattice_overlay(
                    ax, substrate=substrate, rows=None,
                    lattice_kind=lattice_overlay_kind,
                    alpha=float(lattice_overlay_alpha),
                )
            ax.set_title(ch, fontsize=10, pad=8)
            ax.tick_params(labelsize=8)

        for j in range(len(chans), len(axes_flat)):
            axes_flat[j].axis("off")

        handles, labels = [], []
        if len(layers3) > 1:
            for li, (lname, _) in enumerate(layers3):
                col = layer_cmap(li if li <= 9 else (li % 10) / 9.0)
                h, = axes_flat[0].plot([], [], color=col, linewidth=1.4, alpha=0.80)
                handles.append(h)
                labels.append(f"layer {lname}")
        htot, = axes_flat[0].plot([], [], color="red", linewidth=1.4, alpha=0.70)
        handles.append(htot)
        labels.append("total")
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
                   ncol=max(2, min(5, len(labels))), fontsize=8, framealpha=0.72)

        twtxt = "" if twist_deg is None else f" (twist={float(twist_deg):.2f}° ref)"
        fig.suptitle(f"Substrate-only χ³ polar channels{twtxt}", fontsize=12, y=1.04)
        fig.subplots_adjust(left=0.04, right=0.98, bottom=0.04, top=0.90, wspace=0.26, hspace=0.28)
        p3 = outdir / "chi3_sub_polar_grid.png"
        _savefig(fig, p3, dpi=dpi)
        saved["chi3_sub_grid"] = p3

    return saved


def _plot_signed_polar_curve(
    ax,
    phis_deg: np.ndarray,
    intens: np.ndarray,
    sign_re: np.ndarray,
    color,
    linewidth: float = 1.2,
    alpha: float = 0.9,
    zorder: int = 3,
):
    """Plot SHG polar curve with phase sign encoded as solid/dashed segments."""
    mpos = sign_re >= 0.0
    mneg = ~mpos
    y_pos = np.where(mpos, intens, np.nan)
    y_neg = np.where(mneg, intens, np.nan)
    ax.plot(np.radians(phis_deg), y_pos, color=color, linewidth=linewidth,
            alpha=alpha, linestyle="-", zorder=zorder)
    ax.plot(np.radians(phis_deg), y_neg, color=color, linewidth=linewidth,
            alpha=max(0.6, alpha - 0.1), linestyle="--", zorder=zorder)


def _find_id_col(df: pd.DataFrame) -> Optional[str]:
    return next((c for c in ("mol_id", "molecule", "system", "name")
                 if c in df.columns), None)


def _with_mol_id(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    id_col = _find_id_col(out)
    if id_col is None:
        out["mol_id"] = [f"row_{i:05d}" for i in range(len(out))]
    elif id_col != "mol_id":
        out["mol_id"] = out[id_col].astype(str)
    else:
        out["mol_id"] = out["mol_id"].astype(str)
    return out


def _safe_slug(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("_")
    return slug or "unnamed"


def _theta_plot_from_internal(theta_internal: float) -> float:
    """External/display convention: 0=flat, 90=vertical."""
    return 90.0 - float(theta_internal)


def _theta_internal_from_plot(theta_plot: float) -> float:
    """Internal model convention: 0=vertical, 90=flat."""
    return 90.0 - float(theta_plot)


def _substrate_point_groups(substrate) -> list[str]:
    """Collect point-group labels from substrate objects (if available)."""
    pgs: list[str] = []
    if substrate is None:
        return pgs

    pg0 = getattr(substrate, "point_group", None)
    if isinstance(pg0, str) and pg0.strip():
        pgs.append(pg0.strip().upper())

    layer1 = getattr(substrate, "layer1", None)
    layer2 = getattr(substrate, "layer2", None)
    for lay in (layer1, layer2):
        pg = getattr(lay, "point_group", None)
        if isinstance(pg, str) and pg.strip():
            pgs.append(pg.strip().upper())

    layers = getattr(substrate, "layers", None)
    if isinstance(layers, (list, tuple)):
        for lay in layers:
            pg = getattr(lay, "point_group", None)
            if isinstance(pg, str) and pg.strip():
                pgs.append(pg.strip().upper())

    return list(dict.fromkeys(pgs))


def _resolve_lattice_kind(substrate, lattice_kind: Optional[str] = "auto") -> Optional[str]:
    """Map user/config lattice request to a concrete lattice style."""
    lk = str("auto" if lattice_kind is None else lattice_kind).strip().lower()
    if lk in {"", "none", "off", "false", "0", "no"}:
        return None
    if lk in {"hex", "hexagonal", "honeycomb"}:
        return "hex"
    if lk in {"square", "rect", "rectangular"}:
        return "square"
    if lk != "auto":
        return None

    pgs = _substrate_point_groups(substrate)
    if any(pg in {"C3V", "D3H", "C6V", "C6", "D6H"} for pg in pgs):
        return "hex"
    if any(pg in {"C4V", "D4H", "C2V"} for pg in pgs):
        return "square"
    return None


def _resolve_lattice_orientation_deg(substrate) -> float:
    """Best-effort in-plane lattice orientation in degrees."""
    if substrate is None:
        return 0.0

    for obj in (
        substrate,
        getattr(substrate, "layer1", None),
        (getattr(substrate, "layers", [None]) or [None])[0],
    ):
        if obj is None:
            continue
        try:
            return float(getattr(obj, "orientation_deg", 0.0))
        except Exception:
            continue
    return 0.0


def _draw_polar_lattice_overlay(
    ax,
    substrate=None,
    orientation_deg: Optional[float] = None,
    lattice_kind: Optional[str] = "auto",
    lattice_shift_frac: Optional[tuple[float, float]] = None,
    alpha: float = 0.10,
    color: Optional[str] = None,
    linewidth: float = 0.34,
) -> None:
    """Draw faint substrate-lattice guide lines on a polar axis."""
    kind = _resolve_lattice_kind(substrate, lattice_kind=lattice_kind)
    if kind is None:
        return
    if color is None:
        color = _LATTICE_OVERLAY_COLOR

    try:
        rmax = float(ax.get_rmax())
    except Exception:
        rmax = 1.0
    if not math.isfinite(rmax) or rmax <= 1e-15:
        rmax = 1.0

    if orientation_deg is None:
        orientation_deg = _resolve_lattice_orientation_deg(substrate)
    phi0 = math.radians(float(orientation_deg))
    c0, s0 = math.cos(phi0), math.sin(phi0)

    def _rot_xy(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xr = c0 * x - s0 * y
        yr = s0 * x + c0 * y
        return xr, yr

    def _plot_segment(x1: float, y1: float, x2: float, y2: float) -> None:
        t = np.linspace(0.0, 1.0, 36, endpoint=True)
        x = x1 + (x2 - x1) * t
        y = y1 + (y2 - y1) * t
        x, y = _rot_xy(x, y)
        rr = np.hypot(x, y)
        mask = rr <= (1.001 * rmax)
        if not np.any(mask):
            return
        th = np.where(mask, np.arctan2(y, x), np.nan)
        rr = np.where(mask, rr, np.nan)
        ax.plot(th, rr, color=color, linewidth=linewidth, alpha=alpha, zorder=0)

    if kind == "square":
        step = rmax / 5.0
        vals = np.arange(-rmax, rmax + 0.5 * step, step)
        sx = 0.0
        sy = 0.0
        if isinstance(lattice_shift_frac, (list, tuple)) and len(lattice_shift_frac) == 2:
            try:
                sx = float(lattice_shift_frac[0]) * step
                sy = float(lattice_shift_frac[1]) * step
            except Exception:
                sx = sy = 0.0
        for v in vals:
            _plot_segment(-rmax + sx, v + sy, rmax + sx, v + sy)
            _plot_segment(v + sx, -rmax + sy, v + sx, rmax + sy)
        return

    # Hex/honeycomb overlay (flat-top hexagons in xy, clipped to polar circle).
    side = rmax / 6.0
    dx = 1.5 * side
    dy = math.sqrt(3.0) * side
    # Optional in-plane translation in primitive triangular basis:
    # shift = u * a1 + v * a2, with a1=(dx, dy/2), a2=(0, dy)
    sx = 0.0
    sy = 0.0
    if isinstance(lattice_shift_frac, (list, tuple)) and len(lattice_shift_frac) == 2:
        try:
            u = float(lattice_shift_frac[0])
            v = float(lattice_shift_frac[1])
            sx = u * dx
            sy = u * (0.5 * dy) + v * dy
        except Exception:
            sx = sy = 0.0
    n_i = int(math.ceil((1.25 * rmax) / max(dx, 1e-12))) + 1
    n_j = int(math.ceil((1.25 * rmax) / max(dy, 1e-12))) + 2
    # Flat-top hexagons: vertices at 0,60,...,300 degrees.
    # This matches the chosen center spacing (dx=1.5a, dy=sqrt(3)a)
    # and avoids geometric interpenetration artifacts.
    angles = np.radians(np.arange(6, dtype=float) * 60.0)

    seen_edges: set[tuple[int, int, int, int]] = set()
    q = max(1e-8, side * 1e-3)
    for i in range(-n_i, n_i + 1):
        cx = dx * float(i) + sx
        yoff = 0.5 * dy if (i % 2) else 0.0
        for j in range(-n_j, n_j + 1):
            cy = dy * float(j) + yoff + sy
            if math.hypot(cx, cy) > (1.25 * rmax):
                continue
            vx = cx + side * np.cos(angles)
            vy = cy + side * np.sin(angles)
            for k in range(6):
                x1, y1 = float(vx[k]), float(vy[k])
                x2, y2 = float(vx[(k + 1) % 6]), float(vy[(k + 1) % 6])
                a = (int(round(x1 / q)), int(round(y1 / q)))
                b = (int(round(x2 / q)), int(round(y2 / q)))
                edge = (a[0], a[1], b[0], b[1]) if a <= b else (b[0], b[1], a[0], a[1])
                if edge in seen_edges:
                    continue
                seen_edges.add(edge)
                _plot_segment(x1, y1, x2, y2)


def _draw_fixed_twist_layered_lattice_overlay(
    ax,
    substrate,
    rows: Optional[pd.DataFrame] = None,
    lattice_kind: Optional[str] = "auto",
    alpha: float = 0.10,
) -> None:
    """Draw a single reference lattice guide for fixed-twist polar plots.

    For now, overlay is intentionally simplified to one layer only (layer-1 /
    first layer), even for bilayer/multilayer substrates.
    """
    if substrate is None:
        return

    # Determine active user twist for this fixed-twist system slice.
    twist_user = None
    if isinstance(rows, pd.DataFrame) and ("twist_deg" in rows.columns):
        tw = pd.to_numeric(rows["twist_deg"], errors="coerce")
        tw = tw[np.isfinite(tw)]
        if len(tw):
            try:
                twist_user = float(tw.mode().iloc[0])
            except Exception:
                twist_user = float(np.nanmean(tw.to_numpy(float)))
    if twist_user is None:
        try:
            twist_user = float(getattr(substrate, "twist_deg", 0.0))
        except Exception:
            twist_user = 0.0

    # Prepare layer list + effective external twists.
    layers = None
    ext_twists = None

    # Generic multilayer path.
    if hasattr(substrate, "layers") and isinstance(getattr(substrate, "layers"), (list, tuple)):
        layers = list(getattr(substrate, "layers"))
        try:
            ext_twists = [float(x) for x in getattr(substrate, "base_twists_deg", [0.0] * len(layers))]
        except Exception:
            ext_twists = [0.0] * len(layers)
        if len(ext_twists) != len(layers):
            ext_twists = [0.0] * len(layers)

        scan_idx = getattr(substrate, "scan_layer_idx", None)
        if scan_idx is not None and 0 <= int(scan_idx) < len(ext_twists):
            tw_eff = float(twist_user)
            if hasattr(substrate, "_map_scan_twist_deg"):
                try:
                    tw_eff = float(substrate._map_scan_twist_deg(twist_user))
                except Exception:
                    pass
            ext_twists[int(scan_idx)] = tw_eff

    # Bilayer path.
    elif hasattr(substrate, "layer1") and hasattr(substrate, "layer2"):
        layers = [getattr(substrate, "layer1"), getattr(substrate, "layer2")]
        tw_eff = float(twist_user)
        if hasattr(substrate, "_map_twist_deg"):
            try:
                tw_eff = float(substrate._map_twist_deg(twist_user))
            except Exception:
                pass
        ext_twists = [0.0, tw_eff]

    # Monolayer/fallback.
    if not layers:
        _draw_polar_lattice_overlay(
            ax, substrate=substrate, lattice_kind=lattice_kind, alpha=alpha
        )
        return
    if not ext_twists:
        ext_twists = [0.0] * len(layers)
    shift_fracs = getattr(substrate, "overlay_shift_fracs", None)
    if not isinstance(shift_fracs, (list, tuple)) or len(shift_fracs) != len(layers):
        shift_fracs = [(0.0, 0.0)] * len(layers)

    # Single-layer overlay policy (reference layer only).
    i = 0
    layer = layers[0] if len(layers) else None
    if layer is None:
        return
    try:
        ori_base = float(getattr(layer, "orientation_deg", 0.0))
    except Exception:
        ori_base = 0.0
    tw = float(ext_twists[0]) if len(ext_twists) else 0.0
    ori = ori_base + tw
    _draw_polar_lattice_overlay(
        ax,
        substrate=substrate,
        orientation_deg=ori,
        lattice_kind=lattice_kind,
        lattice_shift_frac=shift_fracs[i],
        alpha=max(0.03, float(alpha)),
        color=None,
        linewidth=0.34,
    )


def _grid_shape(n_panels: int, max_cols: int = 3) -> tuple[int, int]:
    n_panels = max(1, int(n_panels))
    n_cols = min(max_cols, n_panels)
    n_rows = int(math.ceil(n_panels / n_cols))
    return n_rows, n_cols


def _phi_slug(phi_deg: float) -> str:
    pslug = f"{int(round(float(phi_deg)))}"
    if pslug.startswith("-"):
        pslug = "m" + pslug[1:]
    return pslug


def _save_polar_image_grid(
    items: list[tuple[str, Path]],
    outpath: Path,
    title: str,
    dpi: int = 150,
    max_cols: int = 4,
    grid_shape: Optional[tuple[int, int]] = None,
) -> Optional[Path]:
    """Compose already-saved polar images into a compact multipanel figure."""
    _require_mpl()
    valid = [(lbl, Path(p)) for (lbl, p) in items if Path(p).exists()]
    if not valid:
        return None

    n = len(valid)
    if grid_shape is not None:
        n_rows = max(1, int(grid_shape[0]))
        n_cols = max(1, int(grid_shape[1]))
        if n_rows * n_cols < n:
            n_cols = min(max_cols, max(1, n))
            n_rows = int(math.ceil(n / n_cols))
    else:
        n_cols = min(max_cols, max(1, n))
        n_rows = int(math.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 4.2 * n_rows))
    if not isinstance(axes, np.ndarray):
        axes = np.array([[axes]])
    axes_flat = axes.ravel()

    for i, (lbl, pth) in enumerate(valid):
        ax = axes_flat[i]
        try:
            img = plt.imread(str(pth))
            ax.imshow(img)
            ax.set_title(lbl, fontsize=9)
            ax.axis("off")
        except Exception:
            ax.axis("off")

    for j in range(len(valid), len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    _savefig(fig, outpath, dpi=dpi)
    return outpath


def _parse_grid_shape(shape) -> Optional[tuple[int, int]]:
    """Parse grid shapes like '2x2', [2, 2], or {'rows': 2, 'cols': 2}."""
    if shape in (None, "", False):
        return None
    try:
        if isinstance(shape, str):
            txt = shape.strip().lower().replace(" ", "")
            for sep in ("x", ",", ":"):
                if sep in txt:
                    a, b = txt.split(sep, 1)
                    rows, cols = int(a), int(b)
                    return (max(1, rows), max(1, cols))
            val = int(txt)
            return (1, max(1, val))
        if isinstance(shape, dict):
            rows = int(shape.get("rows", shape.get("n_rows", shape.get("row", 0))))
            cols = int(shape.get("cols", shape.get("n_cols", shape.get("col", 0))))
            if rows > 0 and cols > 0:
                return (rows, cols)
        if isinstance(shape, (list, tuple)) and len(shape) >= 2:
            rows, cols = int(shape[0]), int(shape[1])
            return (max(1, rows), max(1, cols))
    except Exception:
        return None
    return None


def _safe_group_slug(name: str) -> str:
    txt = str(name or "group").strip().lower()
    txt = re.sub(r"[^a-z0-9]+", "_", txt)
    txt = re.sub(r"_+", "_", txt).strip("_")
    return txt or "group"


def _normalise_polar_grid_groups(
    channels: list[str],
    groups=None,
    default_shape=None,
) -> list[dict]:
    """Return grid group specs with name, slug, channels, and optional shape.

    Accepted YAML forms:
      polar_grid_groups:
        inplane: [pp, ps, sp, ss]
        mixed_z: [pz, sz, zp, zs]

      polar_grid_groups:
        - name: inplane
          channels: [pp, ps, sp, ss]
          shape: 2x2
    """
    available = [str(ch).strip().lower() for ch in channels if str(ch).strip()]
    allowed = set(available)
    default_grid_shape = _parse_grid_shape(default_shape)

    specs: list[dict] = []
    if groups:
        if isinstance(groups, dict):
            iterable = []
            for name, value in groups.items():
                if isinstance(value, dict):
                    spec = dict(value)
                    spec.setdefault("name", name)
                else:
                    spec = {"name": name, "channels": value}
                iterable.append(spec)
        elif isinstance(groups, (list, tuple)):
            iterable = []
            for idx, value in enumerate(groups, start=1):
                if isinstance(value, dict):
                    spec = dict(value)
                    spec.setdefault("name", f"group{idx}")
                else:
                    spec = {"name": f"group{idx}", "channels": value}
                iterable.append(spec)
        else:
            iterable = []

        for spec in iterable:
            raw_ch = spec.get("channels", [])
            if isinstance(raw_ch, str):
                raw_ch = [p for p in re.split(r"[,\s]+", raw_ch) if p]
            chs = [str(ch).strip().lower() for ch in raw_ch if str(ch).strip()]
            chs = [ch for ch in chs if ch in allowed]
            if not chs:
                continue
            name = str(spec.get("name", f"group{len(specs) + 1}"))
            specs.append({
                "name": name,
                "slug": _safe_group_slug(str(spec.get("slug", name))),
                "channels": chs,
                "shape": _parse_grid_shape(spec.get("shape", spec.get("grid_shape", None))) or default_grid_shape,
            })

    if specs:
        return specs
    return [{
        "name": "all channels",
        "slug": "grid",
        "channels": available,
        "shape": default_grid_shape,
    }]


def _save_polar_group_grids(
    plot_saved: dict[str, Path],
    groups: list[dict],
    key_template: str,
    outdir: Path,
    filename_template: str,
    title_template: str,
    saved: dict[str, Path],
    saved_key_template: str,
    dpi: int = 150,
) -> None:
    """Compose configured channel groups from already-saved per-channel PNGs."""
    for group in groups:
        items = []
        for ch in group["channels"]:
            key = key_template.format(ch=ch)
            if key in plot_saved:
                items.append((ch.upper(), plot_saved[key]))
        if not items:
            continue
        gpath = _save_polar_image_grid(
            items,
            outdir / filename_template.format(group=group["slug"]),
            title=title_template.format(group=group["name"]),
            dpi=dpi,
            max_cols=4,
            grid_shape=group.get("shape"),
        )
        if gpath is not None:
            saved[saved_key_template.format(group=group["slug"])] = gpath


def _row_dipole_angle_deg(row: pd.Series) -> float:
    """Best-effort in-plane dipole azimuth from row fields."""
    mx = row.get("mu_x", row.get("mu_x_D", np.nan))
    my = row.get("mu_y", row.get("mu_y_D", np.nan))
    try:
        mx = float(mx)
        my = float(my)
        if math.isfinite(mx) and math.isfinite(my) and (mx * mx + my * my) > 1e-18:
            return float(math.degrees(math.atan2(my, mx)))
    except Exception:
        pass
    try:
        ph = float(row.get("phi", 0.0))
        if math.isfinite(ph):
            return ph
    except Exception:
        pass
    return 0.0


def _row_dipole_magnitude(row: pd.Series) -> float:
    """Best-effort molecular dipole magnitude |mu| in Debye."""
    mx = row.get("mu_x", row.get("mu_x_D", np.nan))
    my = row.get("mu_y", row.get("mu_y_D", np.nan))
    mz = row.get("mu_z", row.get("mu_z_D", np.nan))
    try:
        mx = float(mx)
        my = float(my)
        mz = float(mz)
        if math.isfinite(mx) and math.isfinite(my) and math.isfinite(mz):
            return float(math.sqrt(mx * mx + my * my + mz * mz))
        if math.isfinite(mx) and math.isfinite(my):
            return float(math.sqrt(mx * mx + my * my))
    except Exception:
        pass
    mu0 = row.get("mu0", np.nan)
    try:
        mu0 = float(mu0)
        if math.isfinite(mu0):
            return float(abs(mu0))
    except Exception:
        pass
    return float("nan")


def _max_shg_over_channels(
    chi2: np.ndarray,
    channels: list[str],
    n_phi: int = 180,
) -> float:
    if not (isinstance(chi2, np.ndarray) and chi2.shape == (3, 3, 3)):
        return float("nan")
    m = 0.0
    for ch in channels:
        ep, es = _ep_es(ch)
        _, I, _ = _azimuthal_intensity_with_sign(chi2, ep, es, n_points=n_phi)
        if np.nanmax(I) > m:
            m = float(np.nanmax(I))
    return float(m)


def _cleanup_stale_outputs(outdir: Path, expected_slugs: set[str]) -> None:
    """Remove stale SHG files/folders from previous runs in *outdir*.

    Cleanup policy:
      - remove legacy root SHG PNGs from old global plotting mode
      - remove legacy `outdir/systems/` folder (old layout)
      - remove per-system folders not present in current run (only if they
        contain marker files generated by this module)
      - inside current per-system folders, remove old `shg_*.png` and
        `chi2_summary_system.csv` before writing refreshed outputs
    """
    outdir = Path(outdir)
    if not outdir.exists():
        return

    # Root-level SHG PNGs from previous runs (including old global mode).
    for p in outdir.glob("shg_*.png"):
        if p.is_file():
            try:
                p.unlink()
            except OSError:
                pass

    # Legacy pre-v10_2 layout.
    legacy_systems = outdir / "systems"
    if legacy_systems.exists() and legacy_systems.is_dir():
        try:
            shutil.rmtree(legacy_systems)
        except OSError:
            pass

    markers = ("chi2_summary_system.csv",)
    managed_roots = [
        outdir,
        outdir / "summaries",
        outdir / "shg_polar" / "channels",
        outdir / "shg_polar" / "theta_scans",
        outdir / "shg_polar" / "twist",
        outdir / "shg_polar" / "orientation_average",
    ]
    for root in managed_roots:
        if not root.exists() or (not root.is_dir()):
            continue
        for d in root.iterdir():
            if not d.is_dir():
                continue
            slug = d.name
            has_marker = any((d / m).exists() for m in markers)
            has_shg = any(d.glob("shg_*.png"))
            managed = has_marker or has_shg
            if not managed:
                continue

            if slug not in expected_slugs:
                try:
                    shutil.rmtree(d)
                except OSError:
                    pass
                continue

            # Current system folder: clear old managed files and rewrite them.
            for p in d.glob("shg_*.png"):
                if p.is_file():
                    try:
                        p.unlink()
                    except OSError:
                        pass
            s_csv = d / "chi2_summary_system.csv"
            if s_csv.exists():
                try:
                    s_csv.unlink()
                except OSError:
                    pass


def _ensure_intensity_columns(df: pd.DataFrame, channels: list[str]) -> pd.DataFrame:
    from .tensor import compute_channels

    out = df.copy()
    needed = [str(ch).strip().lower() for ch in channels if str(ch).strip()]
    needed = list(dict.fromkeys(needed))
    for ch in needed:
        col = f"I_{ch}"
        if col not in out.columns:
            out[col] = float("nan")

    for idx, row in out.iterrows():
        chi2 = row.get("chi2_eff")
        if not (isinstance(chi2, np.ndarray) and chi2.shape == (3, 3, 3)):
            continue
        vals = compute_channels(chi2, channels=tuple(needed))
        for ch, v in vals.items():
            out.at[idx, f"I_{ch}"] = float(v)
    return out


def _plot_system_polar_per_channel(
    df_sys: pd.DataFrame,
    substrate,
    channels: list[str],
    outdir: Path,
    n_phi: int = 360,
    normalise: bool = True,
    dpi: int = 150,
    cmap: str = "viridis",
    lattice_overlay: bool = True,
    lattice_overlay_kind: str = "auto",
    lattice_overlay_alpha: float = 0.10,
    shared_polar_scale: bool = True,
    filename_suffix: str = "",
    show_substrate_reference: bool = True,
    fixed_rmax: Optional[float] = None,
) -> dict[str, Path]:
    _require_mpl()

    outdir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}
    rows = df_sys.copy()
    substrate_norm = bool(show_substrate_reference)
    if "theta" in rows.columns:
        rows["theta_plot"] = rows["theta"].astype(float).map(_theta_plot_from_internal)
        rows = rows.sort_values("theta_plot", ascending=True)

    theta_vals = rows["theta_plot"].to_numpy(float) if "theta_plot" in rows.columns else np.array([0.0])
    tmin = float(np.nanmin(theta_vals)) if len(theta_vals) else 0.0
    tmax = float(np.nanmax(theta_vals)) if len(theta_vals) else 1.0
    if not math.isfinite(tmin):
        tmin = 0.0
    if not math.isfinite(tmax) or abs(tmax - tmin) < 1e-9:
        tmax = tmin + 1.0
    cmap_obj = _safe_get_cmap(cmap, fallback="viridis")
    norm = mcolors.Normalize(vmin=tmin, vmax=tmax)

    # Shared radial axis across channels for easier inter-channel comparison.
    shared_rmax = None
    if bool(shared_polar_scale):
        gmax = 0.0
        twist_bg = None
        if "twist_deg" in rows.columns and rows["twist_deg"].notna().any():
            try:
                twist_bg = float(rows["twist_deg"].dropna().mode().iloc[0])
            except Exception:
                twist_bg = None
        sub_scale_by_ch: dict[str, Optional[float]] = {}
        for ch in channels:
            ep, es = _ep_es(ch)
            if substrate_norm:
                sref = _substrate_total_max_intensity(substrate, twist_bg, ep, es, n_phi=n_phi)
                sub_scale_by_ch[ch] = float(sref) if sref > 1e-30 else None
            else:
                sub_scale_by_ch[ch] = None
        if normalise:
            # Any non-zero curve becomes max=1 after normalisation.
            for ch in channels:
                ep, es = _ep_es(ch)
                sref = sub_scale_by_ch.get(ch)
                if substrate_norm:
                    if sref is not None:
                        gmax = max(gmax, 1.0)
                elif bool(show_substrate_reference):
                    gmax = max(gmax, _max_layered_substrate_intensity(
                        substrate, twist_bg, ep, es, n_phi=n_phi, normalise=True
                    ))
                for _, row in rows.iterrows():
                    chi2 = row.get("chi2_eff")
                    if not (isinstance(chi2, np.ndarray) and chi2.shape == (3, 3, 3)):
                        continue
                    _, I, _ = _azimuthal_intensity_with_sign(chi2, ep, es, n_points=n_phi)
                    if np.nanmax(I) > 1e-30:
                        if substrate_norm and (sref is not None):
                            gmax = max(gmax, float(np.nanmax(I)) / float(sref))
                        else:
                            gmax = max(gmax, 1.0)
            if gmax > 0.0:
                shared_rmax = 1.03 * gmax
        else:
            for ch in channels:
                ep, es = _ep_es(ch)
                sref = sub_scale_by_ch.get(ch)
                if substrate_norm:
                    if sref is not None:
                        gmax = max(gmax, 1.0)
                elif bool(show_substrate_reference):
                    gmax = max(gmax, _max_layered_substrate_intensity(
                        substrate, twist_bg, ep, es, n_phi=n_phi, normalise=False
                    ))
                for _, row in rows.iterrows():
                    chi2 = row.get("chi2_eff")
                    if not (isinstance(chi2, np.ndarray) and chi2.shape == (3, 3, 3)):
                        continue
                    _, I, _ = _azimuthal_intensity_with_sign(chi2, ep, es, n_points=n_phi)
                    if np.nanmax(I) > 1e-30:
                        if substrate_norm and (sref is not None):
                            gmax = max(gmax, float(np.nanmax(I)) / float(sref))
                        else:
                            gmax = max(gmax, float(np.nanmax(I)))
            if gmax > 0.0:
                shared_rmax = 1.03 * gmax
    if fixed_rmax is not None and math.isfinite(float(fixed_rmax)) and float(fixed_rmax) > 0.0:
        shared_rmax = float(fixed_rmax)

    for ch in channels:
        ep, es = _ep_es(ch)
        fig, ax = plt.subplots(figsize=(4.6, 4.6), subplot_kw={"projection": "polar"})
        dipoles = []

        # Bare substrate background: layer-resolved overlays + coherent total.
        twist_bg = None
        if "twist_deg" in rows.columns and rows["twist_deg"].notna().any():
            try:
                twist_bg = float(rows["twist_deg"].dropna().mode().iloc[0])
            except Exception:
                twist_bg = None
        sref_ch = None
        if substrate_norm:
            sref_raw = _substrate_total_max_intensity(substrate, twist_bg, ep, es, n_phi=n_phi)
            if sref_raw > 1e-30:
                sref_ch = float(sref_raw)
        if bool(show_substrate_reference):
            sub_overlay = _plot_substrate_layered_polar_reference(
                ax, substrate, twist_bg, ep, es,
                n_phi=n_phi, normalise=(normalise and (not substrate_norm)), draw_total=True,
                reference_scale=sref_ch if substrate_norm else None,
            )
        else:
            sub_overlay = {"handles": [], "labels": [], "n_layers_drawn": 0, "total_drawn": False}

        for _, row in rows.iterrows():
            chi2 = row.get("chi2_eff")
            if not (isinstance(chi2, np.ndarray) and chi2.shape == (3, 3, 3)):
                continue
            phis, I, sgn = _azimuthal_intensity_with_sign(chi2, ep, es, n_points=n_phi)
            if substrate_norm and (sref_ch is not None):
                I = I / float(sref_ch)
            elif normalise and I.max() > 1e-30:
                I = I / I.max()
            theta_plot = float(row.get("theta_plot", _theta_plot_from_internal(row.get("theta", 90.0))))
            col = cmap_obj(norm(theta_plot))
            _plot_signed_polar_curve(
                ax, phis, I, sgn, color=col,
                linewidth=1.2, alpha=0.90, zorder=3
            )

            # Dipole orientation for this row (in-plane compass overlay).
            mx = row.get("mu_x", row.get("mu_x_D", np.nan))
            my = row.get("mu_y", row.get("mu_y_D", np.nan))
            try:
                mx, my = float(mx), float(my)
            except Exception:
                mx, my = np.nan, np.nan

            if not (np.isfinite(mx) and np.isfinite(my)):
                mu0 = row.get("mu0", np.nan)
                th = row.get("theta", np.nan)
                ph = row.get("phi", 0.0)
                try:
                    mu0 = float(mu0)
                    th = math.radians(float(th))
                    ph = math.radians(float(ph))
                    mu_xy = mu0 * math.sin(th)
                    mx = mu_xy * math.cos(ph)
                    my = mu_xy * math.sin(ph)
                except Exception:
                    mx, my = np.nan, np.nan

            if np.isfinite(mx) and np.isfinite(my):
                dipoles.append((mx, my, col))

        if dipoles:
            mu_xy = np.array([math.hypot(mx, my) for mx, my, _ in dipoles], dtype=float)
            max_xy = float(np.nanmax(mu_xy)) if len(mu_xy) else 0.0
            if max_xy < 1e-12:
                max_xy = 1.0
            rmax = float(ax.get_rmax())
            if not math.isfinite(rmax) or rmax <= 0.0:
                rmax = 1.0
            r_arrow_max = 0.26 * rmax
            for mx, my, col in dipoles:
                r_arr = r_arrow_max * (math.hypot(mx, my) / max_xy)
                if r_arr <= 1e-12:
                    continue
                phi_arr = math.atan2(my, mx)
                phi_opp = phi_arr + math.pi
                # +mu direction (solid).
                ax.annotate(
                    "",
                    xy=(phi_arr, r_arr),
                    xytext=(phi_arr, 0.0),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.0, alpha=0.80),
                    zorder=4,
                )
                # -mu direction (dashed opposite arrow).
                ax.annotate(
                    "",
                    xy=(phi_opp, r_arr),
                    xytext=(phi_opp, 0.0),
                    arrowprops=dict(
                        arrowstyle="->", color=col, lw=0.9,
                        alpha=0.65, linestyle="--"
                    ),
                    zorder=4,
                )
            ax.text(
                0.02, 0.02, "dipole compass: +μ solid, -μ dashed",
                transform=ax.transAxes, fontsize=7, alpha=0.8
            )
            ax.text(
                0.02, 0.08, "solid: Re(A)≥0, dashed: Re(A)<0",
                transform=ax.transAxes, fontsize=7, alpha=0.8
            )

        sm = cm.ScalarMappable(cmap=cmap_obj, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, pad=0.12, fraction=0.04)
        cbar.set_label("Tilt θ (deg; 0=flat, 90=vertical)", fontsize=8)

        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        if shared_rmax is not None and math.isfinite(shared_rmax) and shared_rmax > 0.0:
            ax.set_ylim(0.0, float(shared_rmax))
        if lattice_overlay:
            _draw_fixed_twist_layered_lattice_overlay(
                ax, substrate=substrate, rows=rows,
                lattice_kind=lattice_overlay_kind,
                alpha=float(lattice_overlay_alpha),
            )
        if bool(show_substrate_reference) and sub_overlay["handles"]:
            nleg = max(1, min(3, len(sub_overlay["labels"])))
            ax.legend(
                sub_overlay["handles"], sub_overlay["labels"],
                loc="upper center", bbox_to_anchor=(0.5, 1.13),
                ncol=nleg, fontsize=6.6, framealpha=0.68,
                borderpad=0.25, handlelength=2.1, columnspacing=0.8,
            )
        ttl = f"{ch} polar (tilt-colored)"
        if substrate_norm:
            ttl += " [vs substrate]"
        elif normalise:
            ttl += " [normalized]"
        ax.set_title(ttl, fontsize=10, pad=12)
        ax.tick_params(labelsize=8)
        fig.tight_layout()

        fname = outdir / f"shg_polar_{ch}{filename_suffix}.png"
        _savefig(fig, fname, dpi=dpi)
        saved[f"polar_{ch}{filename_suffix}"] = fname
    return saved


def _plot_system_violin_grid(
    df_sys: pd.DataFrame,
    channels: list[str],
    outpath: Path,
    log_scale: bool = False,
    dpi: int = 150,
    cmap: str = "viridis",
    mu_cmap: str = "plasma",
    mu_group_tol_pct: float = 1.0,
    marker_size_dpi: float = 14.0,
) -> Optional[Path]:
    """Per-channel violin with spread scatter.

    Scatter styling:
      - color: dipole-magnitude groups (|mu| relative tolerance <= mu_group_tol_pct)
      - marker shape: tilt theta (0 deg = circle, 90 deg = vertical oval)
        with constant marker area for all theta values.
    """
    _require_mpl()
    n_rows, n_cols = 2, 4
    if len(channels) > 8:
        warnings.warn("More than 8 channels requested for violin grid; showing first 8.")
    channels_plot = list(channels[:8])
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.8 * n_rows))
    if not isinstance(axes, np.ndarray):
        axes = np.array([[axes]])
    axes_flat = axes.ravel()

    cmap_theta = _safe_get_cmap(cmap, fallback="viridis")
    cmap_mu = _safe_get_cmap(mu_cmap, fallback="plasma")
    has_theta = ("theta" in df_sys.columns and df_sys["theta"].notna().any())
    theta_display = (
        df_sys["theta"].astype(float).map(_theta_plot_from_internal).to_numpy()
        if has_theta else None
    )
    mu_vals = np.array([_row_dipole_magnitude(r) for _, r in df_sys.iterrows()], dtype=float)
    has_mu = bool(np.isfinite(mu_vals).any())

    if has_theta:
        th_fin = np.asarray(theta_display, dtype=float)
        th_fin = th_fin[np.isfinite(th_fin)]
        tmin = float(np.nanmin(th_fin)) if th_fin.size else 0.0
        tmax = float(np.nanmax(th_fin)) if th_fin.size else 1.0
        if abs(tmax - tmin) < 1e-9:
            tmax = tmin + 1.0
        norm_t = mcolors.Normalize(vmin=tmin, vmax=tmax)
    else:
        norm_t = None

    if has_mu:
        mf = mu_vals[np.isfinite(mu_vals)]
        mmin = float(np.nanmin(mf)) if mf.size else 0.0
        mmax = float(np.nanmax(mf)) if mf.size else 1.0
        if abs(mmax - mmin) < 1e-9:
            mmax = mmin + 1.0
    else:
        mmin, mmax = 0.0, 1.0

    def _group_mu_values(mu_arr: np.ndarray, tol_pct: float) -> tuple[np.ndarray, list[float]]:
        """Group finite mu values by relative tolerance and return (group_ids, group_centers)."""
        gids = np.full(len(mu_arr), -1, dtype=int)
        fin_idx = np.where(np.isfinite(mu_arr))[0]
        if fin_idx.size == 0:
            return gids, []
        tol = max(0.0, float(tol_pct)) / 100.0
        order = fin_idx[np.argsort(mu_arr[fin_idx], kind="mergesort")]
        group_centers: list[float] = []
        current: list[int] = [int(order[0])]
        gid = 0

        def _flush(indices: list[int], group_id: int) -> None:
            vals = mu_arr[np.asarray(indices, dtype=int)]
            ctr = float(np.nanmean(vals))
            group_centers.append(ctr)
            gids[np.asarray(indices, dtype=int)] = int(group_id)

        for idx in order[1:]:
            idx = int(idx)
            ctr = float(np.nanmean(mu_arr[np.asarray(current, dtype=int)]))
            den = max(abs(ctr), 1e-12)
            rel = abs(float(mu_arr[idx]) - ctr) / den
            if rel <= tol:
                current.append(idx)
            else:
                _flush(current, gid)
                gid += 1
                current = [idx]
        _flush(current, gid)
        return gids, group_centers

    def _theta_marker(theta_deg: float):
        """Area-preserving marker morph: circle (0) -> vertical oval (90)."""
        try:
            td = float(theta_deg)
        except Exception:
            td = 0.0
        tnorm = float(np.clip(td / 90.0, 0.0, 1.0))
        # Aspect ratio k = height / width.
        k = 1.0 + 1.4 * tnorm
        sx = 1.0 / math.sqrt(k)
        sy = math.sqrt(k)
        return MplPath.unit_circle().transformed(Affine2D().scale(sx, sy))

    mu_group_ids, mu_group_centers = _group_mu_values(mu_vals, mu_group_tol_pct)
    n_groups = len(mu_group_centers)
    if n_groups > 0:
        gc_arr = np.asarray(mu_group_centers, dtype=float)
        gmin = float(np.nanmin(gc_arr))
        gmax = float(np.nanmax(gc_arr))
        if abs(gmax - gmin) < 1e-12:
            gmax = gmin + 1.0
        mu_group_norm = mcolors.Normalize(vmin=gmin, vmax=gmax)
        group_colors = [cmap_mu(mu_group_norm(float(gc))) for gc in mu_group_centers]
    else:
        mu_group_norm = mcolors.Normalize(vmin=0.0, vmax=1.0)
        group_colors = []

    def _width_map(parts):
        wy = np.array([0.0, 1.0], dtype=float)
        wv = np.array([0.30, 0.30], dtype=float)
        try:
            verts = parts["bodies"][0].get_paths()[0].vertices
            vy = np.asarray(verts[:, 1], dtype=float)
            vx = np.abs(np.asarray(verts[:, 0], dtype=float))
            key = np.round(vy, 8)
            yuniq = np.unique(key)
            wuniq = np.array([float(np.nanmax(vx[key == yu])) for yu in yuniq], dtype=float)
            if yuniq.size >= 2:
                wy = yuniq.astype(float)
                wv = np.clip(wuniq.astype(float), 0.02, 0.35)
        except Exception:
            pass
        return wy, wv

    def _spread(yarr, wy, wv, keyarr=None):
        """Place points on horizontal iso-intensity lines.

        Points in each line are equally spaced from -w(y) to +w(y), where w(y)
        is the local violin half-width at that intensity.
        """
        if len(yarr) == 0:
            return np.array([], dtype=float)

        yy = np.asarray(yarr, dtype=float)
        x = np.zeros(len(yy), dtype=float)
        y0 = float(np.nanmin(yy))
        y1 = float(np.nanmax(yy))

        if abs(y1 - y0) < 1e-14:
            w0 = float(np.interp(y0, wy, wv, left=wv[0], right=wv[-1]))
            w0 = float(np.clip(w0, 0.03, 0.35))
            if len(yy) == 1:
                return np.array([0.0], dtype=float)
            return np.linspace(-0.98 * w0, 0.98 * w0, len(yy), endpoint=True)

        # Exact-zero floor often has many points; keep it as a dedicated line.
        eps0 = max(1e-12, 1e-6 * max(1.0, y1 - y0))
        idx_zero = np.where(np.abs(yy) <= eps0)[0]
        idx_rest = np.where(np.abs(yy) > eps0)[0]

        def _place_group(indices: np.ndarray, ylev: float) -> None:
            if indices.size == 0:
                return
            w = float(np.interp(ylev, wy, wv, left=wv[0], right=wv[-1]))
            w = float(np.clip(w, 0.03, 0.35))
            if keyarr is not None:
                ord_idx = indices[np.argsort(np.asarray(keyarr, dtype=float)[indices], kind="mergesort")]
            else:
                ord_idx = indices
            if len(ord_idx) == 1:
                x[ord_idx] = 0.0
            else:
                x[ord_idx] = np.linspace(-0.98 * w, 0.98 * w, len(ord_idx), endpoint=True)

        _place_group(idx_zero, 0.0)

        if idx_rest.size > 0:
            yrest = yy[idx_rest]
            r0 = float(np.nanmin(yrest))
            r1 = float(np.nanmax(yrest))
            if abs(r1 - r0) < 1e-14:
                _place_group(idx_rest, r0)
            else:
                # Equal-count horizontal lines (quantile-like):
                # this keeps enough points per line so spacing appears uniform
                # even near the upper tail.
                n_tot = int(len(yrest))
                # target roughly 18 points per line, bounded for readability.
                n_levels = int(max(8, min(24, round(n_tot / 18.0))))
                n_levels = max(1, min(n_levels, n_tot))
                ord_idx = idx_rest[np.argsort(yy[idx_rest], kind="mergesort")]
                groups = np.array_split(ord_idx, n_levels)
                for grp in groups:
                    if grp.size == 0:
                        continue
                    ylev = float(np.nanmean(yy[grp]))
                    _place_group(grp, ylev)

        return x

    for i, ch in enumerate(channels_plot):
        ax = axes_flat[i]
        y_col = f"I_{ch}"
        if y_col not in df_sys.columns:
            ax.axis("off")
            continue
        yy = pd.to_numeric(df_sys[y_col], errors="coerce").to_numpy(float)
        vals = yy[np.isfinite(yy)]
        if len(vals) == 0:
            ax.axis("off")
            continue

        parts = ax.violinplot([vals], positions=[0.0], widths=0.70, showmedians=True, showextrema=False)
        for pc in parts["bodies"]:
            pc.set_facecolor("#d9d9d9")
            pc.set_alpha(0.85)
            pc.set_edgecolor("0.25")
            pc.set_linewidth(0.8)
        if "cmedians" in parts:
            parts["cmedians"].set_colors("#333333")
            parts["cmedians"].set_linewidths(1.2)

        wy, wv = _width_map(parts)
        if has_theta and (norm_t is not None):
            th = np.asarray(theta_display, dtype=float)
            idx_full = np.arange(len(yy), dtype=int)
            mask = np.isfinite(yy) & np.isfinite(th)
            yv = yy[mask]
            thv = th[mask]
            idxv = idx_full[mask]
            x = _spread(yv, wy, wv, keyarr=thv)
            gids = mu_group_ids[idxv] if len(mu_group_ids) == len(yy) else np.full(len(yv), -1, dtype=int)
            for xx, yy0, th0, gid in zip(x, yv, thv, gids):
                if int(gid) >= 0 and int(gid) < len(group_colors):
                    col = group_colors[int(gid)]
                else:
                    col = cmap_theta(norm_t(float(th0)))
                ax.scatter(
                    [float(xx)], [float(yy0)],
                    s=max(1.0, float(marker_size_dpi)),
                    marker=_theta_marker(float(th0)),
                    c=[col],
                    edgecolors="none",
                    alpha=0.90,
                    zorder=3,
                )
        else:
            yv = yy[np.isfinite(yy)]
            x = _spread(yv, wy, wv, keyarr=None)
            ax.scatter(
                x, yv,
                s=max(1.0, float(marker_size_dpi)),
                c="#b0b0b0",
                edgecolors="none",
                alpha=0.85,
                zorder=3,
            )

        ax.set_title(f"{ch}", fontsize=10)
        ax.set_xlim(-0.30, 0.30)
        ax.set_xticks([0.0])
        ax.set_xticklabels([""], fontsize=8)
        ax.set_xlabel("Color: |μ| group | Shape: θ", fontsize=8)
        ax.set_ylabel(f"I_{ch} (arb.)", fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        if log_scale:
            ax.set_yscale("log")
        ax.grid(False)

    for j in range(len(channels_plot), len(axes_flat)):
        axes_flat[j].axis("off")

    if n_groups > 0:
        fig.subplots_adjust(right=0.88)
        sm_mu = cm.ScalarMappable(cmap=cmap_mu, norm=mu_group_norm)
        sm_mu.set_array([])
        cax_mu = fig.add_axes([0.90, 0.22, 0.015, 0.60])
        cb_mu = fig.colorbar(sm_mu, cax=cax_mu)
        cb_mu.set_label(f"|μ| groups (Δ≤{float(mu_group_tol_pct):.2f}%)", fontsize=8)
        cb_mu.ax.tick_params(labelsize=8)
        axm = fig.add_axes([0.89, 0.08, 0.08, 0.10])
        axm.set_xlim(0, 1)
        axm.set_ylim(0, 1)
        axm.axis("off")
        sref = max(12.0, float(marker_size_dpi) * 4.2)
        axm.scatter([0.20], [0.50], s=sref, marker=_theta_marker(0.0), c=["#d0d0d0"], edgecolors="none", alpha=0.95)
        axm.scatter([0.50], [0.50], s=sref, marker=_theta_marker(45.0), c=["#d0d0d0"], edgecolors="none", alpha=0.95)
        axm.scatter([0.80], [0.50], s=sref, marker=_theta_marker(90.0), c=["#d0d0d0"], edgecolors="none", alpha=0.95)
        axm.text(0.50, 0.08, "0°     mid     90°", ha="center", va="bottom", fontsize=6.8)
    elif has_theta and (norm_t is not None):
        fig.subplots_adjust(right=0.88)
        sm_t = cm.ScalarMappable(cmap=cmap_theta, norm=norm_t)
        sm_t.set_array([])
        cax_t = fig.add_axes([0.90, 0.22, 0.015, 0.60])
        cb_t = fig.colorbar(sm_t, cax=cax_t)
        cb_t.set_label("Tilt θ (deg; 0=flat, 90=vertical)", fontsize=8)
        cb_t.ax.tick_params(labelsize=8)
        axm = fig.add_axes([0.89, 0.08, 0.08, 0.10])
        axm.set_xlim(0, 1)
        axm.set_ylim(0, 1)
        axm.axis("off")
        sref = max(12.0, float(marker_size_dpi) * 4.2)
        axm.scatter([0.20], [0.50], s=sref, marker=_theta_marker(0.0), c=["#d0d0d0"], edgecolors="none", alpha=0.95)
        axm.scatter([0.50], [0.50], s=sref, marker=_theta_marker(45.0), c=["#d0d0d0"], edgecolors="none", alpha=0.95)
        axm.scatter([0.80], [0.50], s=sref, marker=_theta_marker(90.0), c=["#d0d0d0"], edgecolors="none", alpha=0.95)
        axm.text(0.50, 0.08, "0°     mid     90°", ha="center", va="bottom", fontsize=6.8)

    fig.suptitle("SHG intensity distributions by channel", fontsize=11)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="This figure includes Axes that are not compatible with tight_layout.*",
            category=UserWarning,
        )
        if (n_groups > 0) or (has_theta and (norm_t is not None)):
            fig.tight_layout(rect=[0.0, 0.0, 0.88, 0.95])
        else:
            fig.tight_layout()
    _savefig(fig, outpath, dpi=dpi)
    return outpath


def _plot_system_violin_grid_topbin(
    df_sys: pd.DataFrame,
    channels: list[str],
    outpath: Path,
    log_scale: bool = False,
    dpi: int = 150,
    cmap: str = "viridis",
) -> Optional[Path]:
    """Option 2: violin + top 2D binned strip (θ vs |μ| colored by mean I)."""
    _require_mpl()
    n_rows, n_cols = 2, 4
    if len(channels) > 8:
        warnings.warn("More than 8 channels requested for violin grid; showing first 8.")
    channels_plot = list(channels[:8])
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.8 * n_rows))
    if not isinstance(axes, np.ndarray):
        axes = np.array([[axes]])
    axes_flat = axes.ravel()

    cmap_theta = _safe_get_cmap(cmap, fallback="viridis")
    cmap_mean = _safe_get_cmap("magma", fallback="magma")
    has_theta = ("theta" in df_sys.columns and df_sys["theta"].notna().any())
    theta_display = df_sys["theta"].astype(float).map(_theta_plot_from_internal).to_numpy() if has_theta else None
    mu_vals = np.array([_row_dipole_magnitude(r) for _, r in df_sys.iterrows()], dtype=float)
    has_mu = bool(np.isfinite(mu_vals).any())
    if has_theta:
        th_fin = np.asarray(theta_display, dtype=float)
        th_fin = th_fin[np.isfinite(th_fin)]
        tmin = float(np.nanmin(th_fin)) if th_fin.size else 0.0
        tmax = float(np.nanmax(th_fin)) if th_fin.size else 1.0
        if abs(tmax - tmin) < 1e-9:
            tmax = tmin + 1.0
        norm_t = mcolors.Normalize(vmin=tmin, vmax=tmax)
    else:
        norm_t = None
    if has_mu:
        mf = mu_vals[np.isfinite(mu_vals)]
        mmin = float(np.nanmin(mf)) if mf.size else 0.0
        mmax = float(np.nanmax(mf)) if mf.size else 1.0
        if abs(mmax - mmin) < 1e-9:
            mmax = mmin + 1.0
    else:
        mmin, mmax = 0.0, 1.0

    all_i = []
    for ch in channels_plot:
        col = f"I_{ch}"
        if col in df_sys.columns:
            all_i.extend(pd.to_numeric(df_sys[col], errors="coerce").to_numpy(float).tolist())
    all_i = np.asarray(all_i, dtype=float)
    all_i = all_i[np.isfinite(all_i)]
    if all_i.size:
        inorm = mcolors.Normalize(vmin=float(np.nanmin(all_i)), vmax=float(np.nanmax(all_i)) + 1e-12)
    else:
        inorm = mcolors.Normalize(vmin=0.0, vmax=1.0)
    im_handle = None

    def _width_map(parts):
        wy = np.array([0.0, 1.0], dtype=float)
        wv = np.array([0.30, 0.30], dtype=float)
        try:
            verts = parts["bodies"][0].get_paths()[0].vertices
            vy = np.asarray(verts[:, 1], dtype=float)
            vx = np.abs(np.asarray(verts[:, 0], dtype=float))
            key = np.round(vy, 8)
            yuniq = np.unique(key)
            wuniq = np.array([float(np.nanmax(vx[key == yu])) for yu in yuniq], dtype=float)
            if yuniq.size >= 2:
                wy = yuniq.astype(float)
                wv = np.clip(wuniq.astype(float), 0.02, 0.35)
        except Exception:
            pass
        return wy, wv

    def _spread(yarr, wy, wv, keyarr=None):
        if len(yarr) == 0:
            return np.array([], dtype=float)
        yy = np.asarray(yarr, dtype=float)
        ww = np.interp(yy, wy, wv, left=wv[0], right=wv[-1])
        x = np.zeros(len(yy), dtype=float)
        y0 = float(np.nanmin(yy)); y1 = float(np.nanmax(yy))
        if abs(y1 - y0) < 1e-14:
            w = float(np.nanmin(ww)) if np.isfinite(ww).any() else 0.12
            return np.linspace(-w, w, len(yy), endpoint=True) if len(yy) > 1 else np.array([0.0])
        n_bands = int(max(12, min(48, round(math.sqrt(len(yy)) * 3.0))))
        bands = np.floor((yy - y0) / max((y1 - y0) / float(n_bands), 1e-12)).astype(int)
        for b in np.unique(bands):
            idx = np.where(bands == b)[0]
            w = float(np.nanmin(ww[idx])) if np.isfinite(ww[idx]).any() else 0.12
            w = float(np.clip(w, 0.03, 0.35))
            if keyarr is not None:
                ord_idx = idx[np.argsort(np.asarray(keyarr, dtype=float)[idx], kind="mergesort")]
            else:
                ord_idx = idx
            x[ord_idx] = np.linspace(-w, w, len(ord_idx), endpoint=True) if len(ord_idx) > 1 else 0.0
        return x

    for i, ch in enumerate(channels_plot):
        ax = axes_flat[i]
        y_col = f"I_{ch}"
        if y_col not in df_sys.columns:
            ax.axis("off")
            continue
        yy = pd.to_numeric(df_sys[y_col], errors="coerce").to_numpy(float)
        vals = yy[np.isfinite(yy)]
        if len(vals) == 0:
            ax.axis("off")
            continue
        parts = ax.violinplot([vals], positions=[0.0], widths=0.70, showmedians=True, showextrema=False)
        for pc in parts["bodies"]:
            pc.set_facecolor("#d9d9d9"); pc.set_alpha(0.85); pc.set_edgecolor("0.25"); pc.set_linewidth(0.8)
        if "cmedians" in parts:
            parts["cmedians"].set_colors("#333333"); parts["cmedians"].set_linewidths(1.2)
        wy, wv = _width_map(parts)
        if has_theta and (norm_t is not None):
            th = np.asarray(theta_display, dtype=float)
            mask = np.isfinite(yy) & np.isfinite(th)
            yv = yy[mask]; thv = th[mask]
            x = _spread(yv, wy, wv, keyarr=thv)
            cols = np.asarray(cmap_theta(norm_t(thv)))
            ax.scatter(x, yv, s=12, c=cols, edgecolors="none", alpha=0.86, zorder=3)
        else:
            yv = yy[np.isfinite(yy)]
            x = _spread(yv, wy, wv, keyarr=None)
            ax.scatter(x, yv, s=12, c="#b0b0b0", edgecolors="none", alpha=0.80, zorder=3)

        if has_theta and has_mu and (norm_t is not None):
            th = np.asarray(theta_display, dtype=float)
            mu = np.asarray(mu_vals, dtype=float)
            mask = np.isfinite(yy) & np.isfinite(th) & np.isfinite(mu)
            if np.any(mask):
                thv = th[mask]; muv = mu[mask]; yv = yy[mask]
                tb = np.linspace(float(norm_t.vmin), float(norm_t.vmax), 24)
                mb = np.linspace(mmin, mmax, 16)
                sumI, _, _ = np.histogram2d(thv, muv, bins=[tb, mb], weights=yv)
                cnt, _, _ = np.histogram2d(thv, muv, bins=[tb, mb])
                meanI = np.divide(sumI, cnt, out=np.full_like(sumI, np.nan), where=cnt > 0)
                im = ax.inset_axes([0.10, 0.80, 0.80, 0.15])
                im_handle = im.imshow(
                    np.ma.masked_invalid(meanI.T),
                    origin="lower", aspect="auto",
                    extent=[tb[0], tb[-1], mb[0], mb[-1]],
                    cmap=cmap_mean, norm=inorm
                )
                im.set_xticks([]); im.set_yticks([])
                for sp in im.spines.values():
                    sp.set_linewidth(0.4); sp.set_alpha(0.4)

        ax.set_title(f"{ch}", fontsize=10)
        ax.set_xlim(-0.30, 0.30)
        ax.set_xticks([0.0]); ax.set_xticklabels(["θ"], fontsize=8)
        ax.set_xlabel("Tilt-colored spread + top binned strip", fontsize=8)
        ax.set_ylabel(f"I_{ch} (arb.)", fontsize=8)
        if log_scale:
            ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.25)

    for j in range(len(channels_plot), len(axes_flat)):
        axes_flat[j].axis("off")

    right = 0.86 if has_theta else 0.96
    fig.subplots_adjust(right=right)
    if has_theta and (norm_t is not None):
        sm_t = cm.ScalarMappable(cmap=cmap_theta, norm=norm_t); sm_t.set_array([])
        cax_t = fig.add_axes([0.88, 0.58, 0.012, 0.30]); cb_t = fig.colorbar(sm_t, cax=cax_t)
        cb_t.set_label("Tilt θ", fontsize=8); cb_t.ax.tick_params(labelsize=8)
    if im_handle is not None:
        cax_i = fig.add_axes([0.88, 0.16, 0.012, 0.30]); cb_i = fig.colorbar(im_handle, cax=cax_i)
        cb_i.set_label("Mean I (top strip)", fontsize=8); cb_i.ax.tick_params(labelsize=8)

    fig.suptitle("SHG intensity distributions by channel (option 2)", fontsize=11)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="This figure includes Axes that are not compatible with tight_layout.*",
            category=UserWarning,
        )
        if has_theta or (im_handle is not None):
            fig.tight_layout(rect=[0.0, 0.0, 0.86, 0.95])
        else:
            fig.tight_layout()
    _savefig(fig, outpath, dpi=dpi)
    return outpath


def _plot_system_violin_grid_barcode(
    df_sys: pd.DataFrame,
    channels: list[str],
    outpath: Path,
    log_scale: bool = False,
    dpi: int = 150,
    cmap: str = "viridis",
) -> Optional[Path]:
    """Option 3: barcode segments (hue=θ, segment length=|μ|) at each I bin."""
    _require_mpl()
    n_rows, n_cols = 2, 4
    if len(channels) > 8:
        warnings.warn("More than 8 channels requested for violin grid; showing first 8.")
    channels_plot = list(channels[:8])
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.6 * n_rows))
    if not isinstance(axes, np.ndarray):
        axes = np.array([[axes]])
    axes_flat = axes.ravel()

    cmap_theta = _safe_get_cmap(cmap, fallback="viridis")
    has_theta = ("theta" in df_sys.columns and df_sys["theta"].notna().any())
    theta_display = df_sys["theta"].astype(float).map(_theta_plot_from_internal).to_numpy() if has_theta else None
    if has_theta:
        th_fin = np.asarray(theta_display, dtype=float)
        th_fin = th_fin[np.isfinite(th_fin)]
        tmin = float(np.nanmin(th_fin)) if th_fin.size else 0.0
        tmax = float(np.nanmax(th_fin)) if th_fin.size else 1.0
        if abs(tmax - tmin) < 1e-9:
            tmax = tmin + 1.0
        norm_t = mcolors.Normalize(vmin=tmin, vmax=tmax)
    else:
        norm_t = None
    mu_vals = np.array([_row_dipole_magnitude(r) for _, r in df_sys.iterrows()], dtype=float)
    has_mu = bool(np.isfinite(mu_vals).any())
    if has_mu:
        mf = mu_vals[np.isfinite(mu_vals)]
        mmin = float(np.nanmin(mf)) if mf.size else 0.0
        mmax = float(np.nanmax(mf)) if mf.size else 1.0
        if abs(mmax - mmin) < 1e-9:
            mmax = mmin + 1.0
    else:
        mmin, mmax = 0.0, 1.0

    def _width_map(parts):
        wy = np.array([0.0, 1.0], dtype=float)
        wv = np.array([0.30, 0.30], dtype=float)
        try:
            verts = parts["bodies"][0].get_paths()[0].vertices
            vy = np.asarray(verts[:, 1], dtype=float)
            vx = np.abs(np.asarray(verts[:, 0], dtype=float))
            key = np.round(vy, 8)
            yuniq = np.unique(key)
            wuniq = np.array([float(np.nanmax(vx[key == yu])) for yu in yuniq], dtype=float)
            if yuniq.size >= 2:
                wy = yuniq.astype(float)
                wv = np.clip(wuniq.astype(float), 0.02, 0.35)
        except Exception:
            pass
        return wy, wv

    for i, ch in enumerate(channels_plot):
        ax = axes_flat[i]
        y_col = f"I_{ch}"
        if y_col not in df_sys.columns:
            ax.axis("off")
            continue
        yy = pd.to_numeric(df_sys[y_col], errors="coerce").to_numpy(float)
        vals = yy[np.isfinite(yy)]
        if len(vals) == 0:
            ax.axis("off")
            continue

        parts = ax.violinplot([vals], positions=[0.0], widths=0.70, showmedians=True, showextrema=False)
        for pc in parts["bodies"]:
            pc.set_facecolor("#d9d9d9"); pc.set_alpha(0.85); pc.set_edgecolor("0.25"); pc.set_linewidth(0.8)
        if "cmedians" in parts:
            parts["cmedians"].set_colors("#333333"); parts["cmedians"].set_linewidths(1.2)

        wy, wv = _width_map(parts)
        if has_theta and has_mu and (norm_t is not None):
            th = np.asarray(theta_display, dtype=float)
            mu = np.asarray(mu_vals, dtype=float)
            mask = np.isfinite(yy) & np.isfinite(th) & np.isfinite(mu)
            yv = yy[mask]; thv = th[mask]; muv = mu[mask]
            if len(yv):
                ww = np.interp(yv, wy, wv, left=wv[0], right=wv[-1])
                n_bands = int(max(12, min(48, round(math.sqrt(len(yv)) * 3.0))))
                y0 = float(np.nanmin(yv)); y1 = float(np.nanmax(yv))
                dy = max((y1 - y0) / float(max(1, n_bands)), 1e-12)
                bands = np.floor((yv - y0) / dy).astype(int)
                for b in np.unique(bands):
                    idx = np.where(bands == b)[0]
                    if idx.size == 0:
                        continue
                    w_band = float(np.nanmin(ww[idx])) if np.isfinite(ww[idx]).any() else 0.12
                    w_band = float(np.clip(w_band, 0.03, 0.35))
                    ord_idx = idx[np.argsort(thv[idx], kind="mergesort")]
                    k = len(ord_idx)
                    xc = np.linspace(-0.92 * w_band, 0.92 * w_band, k, endpoint=True) if k > 1 else np.array([0.0])
                    if (mmax - mmin) > 1e-12:
                        rel = (np.clip(muv[ord_idx], mmin, mmax) - mmin) / (mmax - mmin)
                    else:
                        rel = np.full(k, 0.5, dtype=float)
                    seg = 0.004 + (0.10 * w_band) + (0.52 * w_band) * rel
                    cols = np.asarray(cmap_theta(norm_t(thv[ord_idx])))
                    for xx, yy0, ll, cc in zip(xc, yv[ord_idx], seg, cols):
                        ax.hlines(yy0, xx - ll, xx + ll, colors=[cc], linewidth=1.0, alpha=0.92, zorder=3)
        else:
            yv = yy[np.isfinite(yy)]
            for yy0 in yv:
                ax.hlines(yy0, -0.08, 0.08, colors=["#9a9a9a"], linewidth=0.9, alpha=0.85, zorder=3)

        ax.set_title(f"{ch}", fontsize=10)
        ax.set_xlim(-0.30, 0.30)
        ax.set_xticks([0.0]); ax.set_xticklabels(["barcode"], fontsize=8)
        ax.set_xlabel("Hue=θ, length∝|μ|", fontsize=8)
        ax.set_ylabel(f"I_{ch} (arb.)", fontsize=8)
        if log_scale:
            ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.25)

    for j in range(len(channels_plot), len(axes_flat)):
        axes_flat[j].axis("off")

    if has_theta and (norm_t is not None):
        fig.subplots_adjust(right=0.86)
        sm = cm.ScalarMappable(cmap=cmap_theta, norm=norm_t)
        sm.set_array([])
        cax_t = fig.add_axes([0.88, 0.30, 0.012, 0.56])
        cbar_t = fig.colorbar(sm, cax=cax_t)
        cbar_t.set_label("Tilt θ (deg; 0=flat, 90=vertical)", fontsize=8)
        cbar_t.ax.tick_params(labelsize=8)
        if has_mu:
            fig.text(0.88, 0.24, "Segment length ∝ |μ|", fontsize=8, ha="left", va="center")
    fig.suptitle("SHG intensity distributions by channel (option 3)", fontsize=11)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="This figure includes Axes that are not compatible with tight_layout.*",
            category=UserWarning,
        )
        if has_theta and (norm_t is not None):
            fig.tight_layout(rect=[0.0, 0.0, 0.86, 0.95])
        else:
            fig.tight_layout()
    _savefig(fig, outpath, dpi=dpi)
    return outpath


def _plot_system_orientation_average(
    df_sys: pd.DataFrame,
    channels: list[str],
    outpath: Path,
    n_phi: int = 360,
    normalise: bool = True,
    dpi: int = 150,
    method: str = "dataset",
    substrate=None,
    omega_eV: float = 0.0,
    gamma_eV: float = 0.05,
    gamma_CT_eV: float = 0.10,
    eps_para: float = 1.0,
    eps_perp: float = 1.0,
    twist_deg: Optional[float] = None,
    n_samples: int = 1000,
    rng_seed: Optional[int] = None,
    theta_max_deg: float = 180.0,
    lattice_overlay: bool = True,
    lattice_overlay_kind: str = "auto",
    lattice_overlay_alpha: float = 0.10,
) -> Optional[Path]:
    _require_mpl()
    from .tensor import azimuthal_scan, chi2_effective

    n_rows, n_cols = _grid_shape(len(channels), max_cols=3)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.0 * n_cols, 4.0 * n_rows),
                             subplot_kw={"projection": "polar"})
    if not isinstance(axes, np.ndarray):
        axes = np.array([[axes]])
    axes_flat = axes.ravel()

    mode = str(method or "dataset").strip().lower()
    if mode not in {"dataset", "random_euler"}:
        mode = "dataset"

    # Build orientation tensor pool:
    # - dataset: use precomputed chi2_eff rows
    # - random_euler: Monte Carlo sample Euler angles and recompute chi2_eff
    chi2_pool: list[np.ndarray] = []
    if mode == "random_euler":
        if substrate is None:
            warnings.warn("orientation_average_plot(random_euler): missing substrate; falling back to dataset.")
            mode = "dataset"
        else:
            seeds = df_sys.copy()

            if seeds.empty:
                mode = "dataset"
            else:
                rng = np.random.default_rng(rng_seed)
                nmc = max(1, int(n_samples))
                tmax = float(theta_max_deg)
                tmax = min(180.0, max(0.0, tmax))
                cmin = math.cos(math.radians(tmax))

                idxs = seeds.index.to_numpy()
                for _ in range(nmc):
                    row = seeds.loc[rng.choice(idxs)].copy()
                    # Uniform random orientation over SO(3) or truncated spherical cap.
                    cos_t = (2.0 * rng.random() - 1.0) if tmax >= 179.999 else (cmin + (1.0 - cmin) * rng.random())
                    cos_t = float(np.clip(cos_t, -1.0, 1.0))
                    theta = math.degrees(math.acos(cos_t))
                    phi = 360.0 * rng.random()
                    psi = 360.0 * rng.random()
                    row["theta"] = theta
                    row["phi"] = phi

                    try:
                        chi = chi2_effective(
                            row, substrate,
                            omega_eV=omega_eV, gamma_eV=gamma_eV, gamma_CT_eV=gamma_CT_eV,
                            eps_para=eps_para, eps_perp=eps_perp,
                            psi_deg=psi, psi_average=False, n_psi=1,
                            twist_deg=twist_deg,
                        )
                    except Exception:
                        continue

                    if isinstance(chi, np.ndarray) and chi.shape == (3, 3, 3):
                        chi2_pool.append(chi)

                if not chi2_pool:
                    mode = "dataset"

    if mode == "dataset":
        for _, row in df_sys.iterrows():
            chi = row.get("chi2_eff")
            if isinstance(chi, np.ndarray) and chi.shape == (3, 3, 3):
                chi2_pool.append(chi)

    if not chi2_pool:
        return None

    n_orient = len(chi2_pool)
    for i, ch in enumerate(channels):
        ax = axes_flat[i]
        ep, es = _ep_es(ch)
        stack = []
        phis_ref = None
        for chi2 in chi2_pool:
            phis, I = azimuthal_scan(chi2, ep, es, n_points=n_phi)
            phis_ref = phis
            stack.append(I)

        if not stack or phis_ref is None:
            ax.set_title(f"{ch} (no data)", fontsize=9)
            continue

        arr = np.vstack(stack)
        n_orient = max(n_orient, arr.shape[0])
        I_avg = np.nanmean(arr, axis=0)
        if normalise and np.nanmax(I_avg) > 1e-30:
            I_avg = I_avg / np.nanmax(I_avg)
        ax.plot(np.radians(phis_ref), I_avg, color="#1f77b4", linewidth=2.0)
        ax.fill_between(np.radians(phis_ref), 0.0, I_avg, color="#1f77b4", alpha=0.15)
        ax.set_title(f"{ch}", fontsize=10)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        if lattice_overlay:
            _draw_polar_lattice_overlay(
                ax, substrate=substrate,
                lattice_kind=lattice_overlay_kind,
                alpha=float(lattice_overlay_alpha),
            )
        ax.tick_params(labelsize=7)

    for j in range(len(channels), len(axes_flat)):
        axes_flat[j].axis("off")

    if mode == "random_euler":
        fig.suptitle(
            f"Global orientation-averaged SHG polar (random Euler, N={n_orient})",
            fontsize=11
        )
    else:
        fig.suptitle(f"Global orientation-averaged SHG polar (N={n_orient} orientations)", fontsize=11)
    fig.tight_layout()
    _savefig(fig, outpath, dpi=dpi)
    return outpath


def _plot_system_polar_vs_twist(
    df_sys_all: pd.DataFrame,
    substrate,
    channels: list[str],
    outdir: Path,
    n_phi: int = 360,
    normalise: bool = True,
    dpi: int = 150,
    cmap: str = "cividis",
    lattice_overlay: bool = True,
    lattice_overlay_kind: str = "auto",
    lattice_overlay_alpha: float = 0.10,
    shared_polar_scale: bool = True,
    filename_suffix: str = "",
    show_substrate_reference: bool = True,
    fixed_rmax: Optional[float] = None,
) -> dict[str, Path]:
    """Per-system polar plots where line colour encodes twist angle."""
    _require_mpl()

    outdir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    if "twist_deg" not in df_sys_all.columns:
        return saved
    rows = df_sys_all[df_sys_all["twist_deg"].notna()].copy()
    if rows.empty:
        return saved
    substrate_norm = bool(show_substrate_reference)

    # Build one representative tensor per twist.
    theta_ref = None
    if "theta" in rows.columns and rows["theta"].notna().any():
        theta_ref = float(rows["theta"].dropna().mode().iloc[0])

    selected_rows = []
    for tw in sorted(rows["twist_deg"].dropna().unique()):
        sub = rows[np.isclose(rows["twist_deg"], tw, atol=1e-8)]
        if sub.empty:
            continue
        if theta_ref is not None and "theta" in sub.columns and sub["theta"].notna().any():
            idx = (sub["theta"].astype(float) - theta_ref).abs().idxmin()
            sel = sub.loc[idx]
        else:
            sel = sub.iloc[0]
        if isinstance(sel.get("chi2_eff"), np.ndarray) and sel["chi2_eff"].shape == (3, 3, 3):
            selected_rows.append(sel)

    if not selected_rows:
        return saved

    sel_df = pd.DataFrame(selected_rows).sort_values("twist_deg")
    twists = sel_df["twist_deg"].to_numpy(float)
    tmin = float(np.nanmin(twists))
    tmax = float(np.nanmax(twists))
    if not math.isfinite(tmin):
        tmin = 0.0
    if not math.isfinite(tmax) or abs(tmax - tmin) < 1e-9:
        tmax = tmin + 1.0
    cmap_obj = _safe_get_cmap(cmap, fallback="viridis")
    norm = mcolors.Normalize(vmin=tmin, vmax=tmax)

    shared_rmax = None
    if bool(shared_polar_scale):
        gmax = 0.0
        tw_bg = float(np.nanmean(twists)) if len(twists) else None
        if normalise:
            for ch in channels:
                ep, es = _ep_es(ch)
                if substrate_norm:
                    sref_bg = _substrate_total_max_intensity(substrate, tw_bg, ep, es, n_phi=n_phi)
                    if sref_bg > 1e-30:
                        gmax = max(gmax, 1.0)
                elif bool(show_substrate_reference):
                    gmax = max(gmax, _max_layered_substrate_intensity(
                        substrate, tw_bg, ep, es, n_phi=n_phi, normalise=True
                    ))
                for _, row in sel_df.iterrows():
                    chi2 = row.get("chi2_eff")
                    if not (isinstance(chi2, np.ndarray) and chi2.shape == (3, 3, 3)):
                        continue
                    _, I, _ = _azimuthal_intensity_with_sign(chi2, ep, es, n_points=n_phi)
                    if np.nanmax(I) > 1e-30:
                        if substrate_norm:
                            tw_row = float(row.get("twist_deg", tw_bg if tw_bg is not None else 0.0))
                            sref_row = _substrate_total_max_intensity(substrate, tw_row, ep, es, n_phi=n_phi)
                            if sref_row > 1e-30:
                                gmax = max(gmax, float(np.nanmax(I)) / float(sref_row))
                            else:
                                gmax = max(gmax, 1.0)
                        else:
                            gmax = max(gmax, 1.0)
            if gmax > 0.0:
                shared_rmax = 1.03 * gmax
        else:
            for ch in channels:
                ep, es = _ep_es(ch)
                if substrate_norm:
                    sref_bg = _substrate_total_max_intensity(substrate, tw_bg, ep, es, n_phi=n_phi)
                    if sref_bg > 1e-30:
                        gmax = max(gmax, 1.0)
                elif bool(show_substrate_reference):
                    gmax = max(gmax, _max_layered_substrate_intensity(
                        substrate, tw_bg, ep, es, n_phi=n_phi, normalise=False
                    ))
                for _, row in sel_df.iterrows():
                    chi2 = row.get("chi2_eff")
                    if not (isinstance(chi2, np.ndarray) and chi2.shape == (3, 3, 3)):
                        continue
                    _, I, _ = _azimuthal_intensity_with_sign(chi2, ep, es, n_points=n_phi)
                    if np.nanmax(I) > 1e-30:
                        if substrate_norm:
                            tw_row = float(row.get("twist_deg", tw_bg if tw_bg is not None else 0.0))
                            sref_row = _substrate_total_max_intensity(substrate, tw_row, ep, es, n_phi=n_phi)
                            if sref_row > 1e-30:
                                gmax = max(gmax, float(np.nanmax(I)) / float(sref_row))
                            else:
                                gmax = max(gmax, float(np.nanmax(I)))
                        else:
                            gmax = max(gmax, float(np.nanmax(I)))
            if gmax > 0.0:
                shared_rmax = 1.03 * gmax
    if fixed_rmax is not None and math.isfinite(float(fixed_rmax)) and float(fixed_rmax) > 0.0:
        shared_rmax = float(fixed_rmax)

    for ch in channels:
        ep, es = _ep_es(ch)
        fig, ax = plt.subplots(figsize=(4.6, 4.6), subplot_kw={"projection": "polar"})

        # Bare substrate at reference twist: layer-resolved overlays + coherent total.
        tw_bg = float(np.nanmean(twists)) if len(twists) else None
        sref_ch = None
        if substrate_norm:
            sref_raw = _substrate_total_max_intensity(substrate, tw_bg, ep, es, n_phi=n_phi)
            if sref_raw > 1e-30:
                sref_ch = float(sref_raw)
        if bool(show_substrate_reference):
            sub_overlay = _plot_substrate_layered_polar_reference(
                ax, substrate, tw_bg, ep, es,
                n_phi=n_phi, normalise=(normalise and (not substrate_norm)), draw_total=True,
                reference_scale=sref_ch if substrate_norm else None,
            )
        else:
            sub_overlay = {"handles": [], "labels": [], "n_layers_drawn": 0, "total_drawn": False}

        for _, row in sel_df.iterrows():
            chi2 = row.get("chi2_eff")
            if not (isinstance(chi2, np.ndarray) and chi2.shape == (3, 3, 3)):
                continue
            phis, I, sgn = _azimuthal_intensity_with_sign(chi2, ep, es, n_points=n_phi)
            if substrate_norm:
                tw_row = float(row.get("twist_deg", tw_bg if tw_bg is not None else 0.0))
                sref_row = _substrate_total_max_intensity(substrate, tw_row, ep, es, n_phi=n_phi)
                if sref_row > 1e-30:
                    I = I / float(sref_row)
                elif normalise and I.max() > 1e-30:
                    I = I / I.max()
            elif normalise and I.max() > 1e-30:
                I = I / I.max()
            tw = float(row.get("twist_deg", tmin))
            _plot_signed_polar_curve(
                ax, phis, I, sgn, color=cmap_obj(norm(tw)),
                linewidth=1.2, alpha=0.90, zorder=3
            )

        sm = cm.ScalarMappable(cmap=cmap_obj, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, pad=0.12, fraction=0.04)
        cbar.set_label("Twist Δφ (deg)", fontsize=8)

        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        if shared_rmax is not None and math.isfinite(shared_rmax) and shared_rmax > 0.0:
            ax.set_ylim(0.0, float(shared_rmax))
        if lattice_overlay:
            _draw_polar_lattice_overlay(
                ax, substrate=substrate,
                lattice_kind=lattice_overlay_kind,
                alpha=float(lattice_overlay_alpha),
            )
        if bool(show_substrate_reference) and sub_overlay["handles"]:
            nleg = max(1, min(3, len(sub_overlay["labels"])))
            ax.legend(
                sub_overlay["handles"], sub_overlay["labels"],
                loc="upper center", bbox_to_anchor=(0.5, 1.13),
                ncol=nleg, fontsize=6.6, framealpha=0.68,
                borderpad=0.25, handlelength=2.1, columnspacing=0.8,
            )
        if theta_ref is None:
            ttl = f"{ch} polar (twist-colored)"
        else:
            theta_ref_plot = _theta_plot_from_internal(theta_ref)
            ttl = f"{ch} polar (twist-colored, θ≈{theta_ref_plot:.0f}°)"
        if substrate_norm:
            ttl += " [vs substrate]"
        elif normalise:
            ttl += " [normalized]"
        ax.set_title(ttl, fontsize=10, pad=12)
        ax.tick_params(labelsize=8)
        ax.text(0.02, 0.02, "solid: Re(A)≥0, dashed: Re(A)<0",
                transform=ax.transAxes, fontsize=7, alpha=0.8)
        fig.tight_layout()

        fname = outdir / f"shg_polar_twist_{ch}{filename_suffix}.png"
        _savefig(fig, fname, dpi=dpi)
        saved[f"polar_twist_{ch}{filename_suffix}"] = fname

    return saved


def _plot_system_polar_vs_theta_at_phis(
    df_sys_ref: pd.DataFrame,
    substrate,
    channels: list[str],
    outdir: Path,
    phi_targets_deg: list[float],
    theta_min_deg: float = 0.0,
    theta_max_deg: float = 90.0,
    theta_points: int = 19,
    n_phi: int = 360,
    normalise: bool = True,
    dpi: int = 150,
    cmap: str = "viridis",
    omega_eV: float = 0.0,
    gamma_eV: float = 0.05,
    gamma_CT_eV: float = 0.10,
    eps_para: float = 1.0,
    eps_perp: float = 1.0,
    source_mode: str = "auto",
    lattice_overlay: bool = True,
    lattice_overlay_kind: str = "auto",
    lattice_overlay_alpha: float = 0.10,
    shared_polar_scale: bool = True,
    show_substrate_reference: bool = True,
    fixed_rmax: Optional[float] = None,
) -> dict[str, Path]:
    """Per-system polar plots where line colour encodes molecular tilt θ.

    For each fixed molecular azimuth φ in ``phi_targets_deg``:
      - if dataset has multi-tilt coverage, use existing rows (dataset mode);
      - otherwise, fall back to model scan over θ in [theta_min_deg, theta_max_deg]
        with on-the-fly χ²_eff recomputation from one representative seed row.

    Display convention for θ is always 0=flat, 90=vertical.
    """
    _require_mpl()
    from .tensor import chi2_effective

    outdir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}
    if df_sys_ref.empty:
        return saved

    rows = df_sys_ref.copy()
    substrate_norm = bool(show_substrate_reference)
    if "theta" in rows.columns:
        rows["theta_plot"] = rows["theta"].astype(float).map(_theta_plot_from_internal)
    else:
        rows["theta_plot"] = np.nan
    if "phi" in rows.columns:
        rows["phi_plot"] = rows["phi"].astype(float)
    else:
        rows["phi_plot"] = np.nan

    n_theta_unique = 0
    if "theta_plot" in rows.columns and rows["theta_plot"].notna().any():
        n_theta_unique = int(rows["theta_plot"].round(6).nunique())
    n_phi_unique = 0
    if "phi_plot" in rows.columns and rows["phi_plot"].notna().any():
        n_phi_unique = int(rows["phi_plot"].round(6).nunique())
    if str(source_mode).strip().lower() not in ("auto", "dataset", "model"):
        source_mode = "auto"
    theta_points = max(3, int(theta_points))
    t0, t1 = float(theta_min_deg), float(theta_max_deg)
    if t1 < t0:
        t0, t1 = t1, t0
    theta_vals = np.linspace(t0, t1, theta_points, endpoint=True)
    cmap_obj = _safe_get_cmap(cmap, fallback="viridis")
    norm = mcolors.Normalize(vmin=t0, vmax=t1 if abs(t1 - t0) > 1e-12 else t0 + 1.0)

    def _seed_for_phi(phi_target: float) -> dict:
        if "phi" in rows.columns and rows["phi"].notna().any():
            ph = rows["phi"].astype(float).to_numpy()
            d = ((ph - float(phi_target) + 180.0) % 360.0) - 180.0
            idx = rows.index[int(np.argmin(np.abs(d)))]
            return rows.loc[idx].to_dict()
        return rows.iloc[0].to_dict()

    def _dataset_rows_for_phi(phi_target: float) -> Optional[pd.DataFrame]:
        """Select one representative row per available tilt for a target phi."""
        base = rows.copy()
        if "chi2_eff" in base.columns:
            base = base[base["chi2_eff"].apply(lambda x: isinstance(x, np.ndarray) and x.shape == (3, 3, 3))]
        base = base[base["theta_plot"].notna()]
        if base.empty:
            return None
        if int(base["theta_plot"].round(6).nunique()) < 2:
            return None

        # Prefer rows closest to phi_target when phi is available.
        if "phi" in base.columns and base["phi"].notna().any():
            ph = base["phi"].astype(float).to_numpy()
            dphi = np.abs(((ph - float(phi_target) + 180.0) % 360.0) - 180.0)
            base = base.assign(_dphi=dphi)
        else:
            base = base.assign(_dphi=0.0)

        selected = []
        for th in sorted(base["theta_plot"].round(6).unique()):
            sub = base[np.isclose(base["theta_plot"], th, atol=1e-6)]
            if sub.empty:
                continue
            idx = sub["_dphi"].astype(float).idxmin()
            selected.append(base.loc[idx])
        if not selected:
            return None
        out = pd.DataFrame(selected).sort_values("theta_plot")
        return out

    for phi_target in [float(p) for p in phi_targets_deg]:
        use_dataset = False
        if source_mode == "dataset":
            use_dataset = True
        elif source_mode == "auto":
            use_dataset = (n_theta_unique >= 2)
            # If user requests multiple phi targets but dataset has no real phi coverage,
            # switch to model mode so phi actually rotates molecular contributions.
            if len(phi_targets_deg) > 1 and n_phi_unique < 2:
                use_dataset = False

        seed = _seed_for_phi(phi_target)
        twist_val = seed.get("twist_deg", float("nan"))
        twist_kw = {}
        if isinstance(twist_val, (int, float)) and math.isfinite(float(twist_val)):
            twist_kw["twist_deg"] = float(twist_val)
        ph_ref = math.radians(float(phi_target))

        # Shared radial scale across channels for this fixed-phi theta-scan.
        shared_rmax_phi = None
        if bool(shared_polar_scale):
            if normalise:
                if substrate_norm:
                    gmax = 1.0
                    ch_epes = {ch: _ep_es(ch) for ch in channels}
                    chi_pool: list[np.ndarray] = []
                    if use_dataset:
                        ds_rows_probe = _dataset_rows_for_phi(phi_target)
                    else:
                        ds_rows_probe = None
                    if ds_rows_probe is not None and not ds_rows_probe.empty:
                        for _, drow in ds_rows_probe.iterrows():
                            chi2 = drow.get("chi2_eff")
                            if isinstance(chi2, np.ndarray) and chi2.shape == (3, 3, 3):
                                chi_pool.append(chi2)
                    else:
                        for theta_deg in theta_vals:
                            rowp = dict(seed)
                            rowp["theta"] = float(_theta_internal_from_plot(theta_deg))
                            rowp["phi"] = float(phi_target)
                            chi2 = chi2_effective(
                                rowp, substrate,
                                omega_eV=omega_eV, gamma_eV=gamma_eV,
                                gamma_CT_eV=gamma_CT_eV,
                                eps_para=eps_para, eps_perp=eps_perp,
                                psi_average=False, n_psi=1,
                                **twist_kw,
                            )
                            if isinstance(chi2, np.ndarray) and chi2.shape == (3, 3, 3):
                                chi_pool.append(chi2)
                    for ch in channels:
                        ep0, es0 = ch_epes[ch]
                        sref = _substrate_total_max_intensity(substrate, twist_kw.get("twist_deg"), ep0, es0, n_phi=n_phi)
                        if sref <= 1e-30:
                            continue
                        for chi2 in chi_pool:
                            _, I0, _ = _azimuthal_intensity_with_sign(chi2, ep0, es0, n_points=n_phi)
                            if np.nanmax(I0) > 1e-30:
                                gmax = max(gmax, float(np.nanmax(I0)) / float(sref))
                    shared_rmax_phi = 1.03 * gmax
                else:
                    shared_rmax_phi = 1.03
            else:
                ch_epes = {ch: _ep_es(ch) for ch in channels}
                gmax = 0.0
                for ch in channels:
                    ep0, es0 = ch_epes[ch]
                    if substrate_norm:
                        sref = _substrate_total_max_intensity(substrate, twist_kw.get("twist_deg"), ep0, es0, n_phi=n_phi)
                        if sref > 1e-30:
                            gmax = max(gmax, 1.0)
                    elif bool(show_substrate_reference):
                        gmax = max(gmax, _max_layered_substrate_intensity(
                            substrate, twist_kw.get("twist_deg"), ep0, es0,
                            n_phi=n_phi, normalise=False
                        ))

                chi_pool: list[np.ndarray] = []
                if use_dataset:
                    ds_rows_probe = _dataset_rows_for_phi(phi_target)
                else:
                    ds_rows_probe = None

                if ds_rows_probe is not None and not ds_rows_probe.empty:
                    for _, drow in ds_rows_probe.iterrows():
                        chi2 = drow.get("chi2_eff")
                        if isinstance(chi2, np.ndarray) and chi2.shape == (3, 3, 3):
                            chi_pool.append(chi2)
                else:
                    for theta_deg in theta_vals:
                        rowp = dict(seed)
                        rowp["theta"] = float(_theta_internal_from_plot(theta_deg))
                        rowp["phi"] = float(phi_target)
                        chi2 = chi2_effective(
                            rowp, substrate,
                            omega_eV=omega_eV, gamma_eV=gamma_eV,
                            gamma_CT_eV=gamma_CT_eV,
                            eps_para=eps_para, eps_perp=eps_perp,
                            psi_average=False, n_psi=1,
                            **twist_kw,
                        )
                        if isinstance(chi2, np.ndarray) and chi2.shape == (3, 3, 3):
                            chi_pool.append(chi2)

                for chi2 in chi_pool:
                    for ch in channels:
                        ep0, es0 = ch_epes[ch]
                        _, I0, _ = _azimuthal_intensity_with_sign(chi2, ep0, es0, n_points=n_phi)
                        if np.nanmax(I0) > 1e-30:
                            if substrate_norm:
                                sref = _substrate_total_max_intensity(substrate, twist_kw.get("twist_deg"), ep0, es0, n_phi=n_phi)
                                if sref > 1e-30:
                                    gmax = max(gmax, float(np.nanmax(I0)) / float(sref))
                                else:
                                    gmax = max(gmax, float(np.nanmax(I0)))
                            else:
                                gmax = max(gmax, float(np.nanmax(I0)))

                if gmax > 0.0:
                    shared_rmax_phi = 1.03 * gmax
        if fixed_rmax is not None and math.isfinite(float(fixed_rmax)) and float(fixed_rmax) > 0.0:
            shared_rmax_phi = float(fixed_rmax)

        for ch in channels:
            ep, es = _ep_es(ch)
            fig, ax = plt.subplots(figsize=(4.7, 4.7), subplot_kw={"projection": "polar"})
            sref_ch = None
            if substrate_norm:
                sref_raw = _substrate_total_max_intensity(substrate, twist_kw.get("twist_deg"), ep, es, n_phi=n_phi)
                if sref_raw > 1e-30:
                    sref_ch = float(sref_raw)

            # Bare substrate background for current twist:
            # layer-resolved overlays + coherent total.
            if bool(show_substrate_reference):
                sub_overlay = _plot_substrate_layered_polar_reference(
                    ax, substrate, twist_kw.get("twist_deg"), ep, es,
                    n_phi=n_phi, normalise=(normalise and (not substrate_norm)), draw_total=True,
                    reference_scale=sref_ch if substrate_norm else None,
                )
            else:
                sub_overlay = {"handles": [], "labels": [], "n_layers_drawn": 0, "total_drawn": False}

            if use_dataset:
                ds_rows = _dataset_rows_for_phi(phi_target)
            else:
                ds_rows = None

            if ds_rows is not None and not ds_rows.empty:
                for _, drow in ds_rows.iterrows():
                    chi2 = drow.get("chi2_eff")
                    if not (isinstance(chi2, np.ndarray) and chi2.shape == (3, 3, 3)):
                        continue
                    th_plot = float(drow.get("theta_plot", np.nan))
                    if not math.isfinite(th_plot):
                        continue
                    phis, I, sgn = _azimuthal_intensity_with_sign(chi2, ep, es, n_points=n_phi)
                    if substrate_norm and (sref_ch is not None):
                        I = I / float(sref_ch)
                    elif normalise and I.max() > 1e-30:
                        I = I / I.max()
                    col = cmap_obj(norm(th_plot))
                    _plot_signed_polar_curve(
                        ax, phis, I, sgn, color=col,
                        linewidth=1.8, alpha=0.90, zorder=3
                    )
            else:
                for theta_deg in theta_vals:
                    row = dict(seed)
                    row["theta"] = float(_theta_internal_from_plot(theta_deg))
                    row["phi"] = float(phi_target)
                    chi2 = chi2_effective(
                        row, substrate,
                        omega_eV=omega_eV, gamma_eV=gamma_eV,
                        gamma_CT_eV=gamma_CT_eV,
                        eps_para=eps_para, eps_perp=eps_perp,
                        psi_average=False, n_psi=1,
                        **twist_kw,
                    )
                    phis, I, sgn = _azimuthal_intensity_with_sign(chi2, ep, es, n_points=n_phi)
                    if substrate_norm and (sref_ch is not None):
                        I = I / float(sref_ch)
                    elif normalise and I.max() > 1e-30:
                        I = I / I.max()
                    col = cmap_obj(norm(float(theta_deg)))
                    _plot_signed_polar_curve(
                        ax, phis, I, sgn, color=col,
                        linewidth=1.8, alpha=0.90, zorder=3
                    )

            # Color encodes the molecular tilt. The polar radius encodes
            # SHG magnitude, while solid/dashed segments encode the phase sign.
            fig.subplots_adjust(right=0.86)
            sm = cm.ScalarMappable(cmap=cmap_obj, norm=norm)
            sm.set_array([])
            cax_tilt = fig.add_axes([0.88, 0.18, 0.022, 0.64])
            cbar = fig.colorbar(sm, cax=cax_tilt)
            cbar.set_label("Tilt θ (deg; 0=flat, 90=vertical)", fontsize=10)
            cbar.ax.tick_params(labelsize=9)

            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)
            try:
                ax.set_box_aspect(1)
                ax.set_aspect("equal", adjustable="box")
            except Exception:
                pass
            if shared_rmax_phi is not None and math.isfinite(shared_rmax_phi) and shared_rmax_phi > 0.0:
                ax.set_ylim(0.0, float(shared_rmax_phi))
            _label_outer_radial_tick_only(ax)
            if lattice_overlay:
                _draw_fixed_twist_layered_lattice_overlay(
                    ax, substrate=substrate, rows=ds_rows if ds_rows is not None else rows,
                    lattice_kind=lattice_overlay_kind,
                    alpha=float(lattice_overlay_alpha),
                )
            ttl = f"{ch} θ-scan, φ={phi_target:.0f}°"
            if normalise and not substrate_norm:
                ttl += " [normalized]"
            ax.set_title(ttl, fontsize=12, pad=12)
            ax.tick_params(labelsize=10)
            # Custom colorbar axes are incompatible with tight_layout.
            fig.subplots_adjust(left=0.07, right=0.86, bottom=0.06, top=0.95)

            pslug = f"{int(round(phi_target))}"
            if pslug.startswith("-"):
                pslug = "m" + pslug[1:]
            fname = outdir / f"shg_polar_theta_scan_phi{pslug}_{ch}.png"
            _savefig(fig, fname, dpi=dpi)
            saved[f"polar_theta_phi{pslug}_{ch}"] = fname

    return saved


# ---------------------------------------------------------------------------
# Cross-system dipole-aligned scans + global scatter diagnostics
# ---------------------------------------------------------------------------

def _plot_dipole_scan_across_systems(
    df_ref: pd.DataFrame,
    substrate,
    channels: list[str],
    theta_targets_deg: list[float],
    outdir: Path,
    n_phi: int = 360,
    normalise: bool = True,
    dpi: int = 150,
    shared_polar_scale: bool = True,
    lattice_overlay: bool = True,
    lattice_overlay_kind: str = "auto",
    lattice_overlay_alpha: float = 0.10,
    cmap: str = "viridis",
    show_substrate_reference: bool = True,
    fixed_rmax: Optional[float] = None,
) -> dict[str, Path]:
    """Dipole-aligned SHG polar scan across systems for selected tilt angles."""
    _require_mpl()
    from .substrate import _Rz, rotate_chi2
    substrate_norm = bool(show_substrate_reference)

    saved: dict[str, Path] = {}
    rows = _with_mol_id(df_ref)
    if rows.empty:
        return saved

    mol_ids = sorted(rows["mol_id"].astype(str).unique())
    if not mol_ids:
        return saved
    cmap_obj = _mpl_cmap(cmap)

    for theta_target in [float(t) for t in theta_targets_deg]:
        aligned_rows: list[tuple[float, np.ndarray, Optional[float]]] = []
        twist_refs: list[float] = []
        for mol in mol_ids:
            sub = rows[rows["mol_id"].astype(str) == mol]
            if sub.empty:
                continue
            if "theta" in sub.columns and sub["theta"].notna().any():
                th_plot = sub["theta"].astype(float).map(_theta_plot_from_internal)
                idx = (th_plot - float(theta_target)).abs().idxmin()
                row = sub.loc[idx]
            else:
                row = sub.iloc[0]

            chi2_eff = row.get("chi2_eff")
            if not (isinstance(chi2_eff, np.ndarray) and chi2_eff.shape == (3, 3, 3)):
                continue

            tw = row.get("twist_deg", np.nan)
            twist_deg = float(tw) if isinstance(tw, (int, float)) and math.isfinite(float(tw)) else None
            if twist_deg is not None:
                twist_refs.append(float(twist_deg))

            # Align molecular in-plane dipole direction across molecules:
            # rotate non-substrate contribution so +mu is collinear.
            phi_mu = _row_dipole_angle_deg(row)
            dphi = -float(phi_mu)
            R = _Rz(math.radians(dphi))

            chi_sub = _substrate_chi2_for_twist(substrate, twist_deg)
            if isinstance(chi_sub, np.ndarray) and chi_sub.shape == (3, 3, 3):
                chi_non_sub = np.asarray(chi2_eff) - np.asarray(chi_sub)
                chi2_aligned = np.asarray(chi_sub) + rotate_chi2(chi_non_sub, R)
            else:
                chi2_aligned = rotate_chi2(np.asarray(chi2_eff), R)

            mu_abs = _row_dipole_magnitude(row)
            aligned_rows.append((float(mu_abs), np.asarray(chi2_aligned), twist_deg))

        if not aligned_rows:
            continue
        aligned_rows.sort(key=lambda x: (not math.isfinite(x[0]), x[0] if math.isfinite(x[0]) else 0.0))

        mu_vals = np.array([float(m) for (m, _, _) in aligned_rows], dtype=float)
        finite_mu = mu_vals[np.isfinite(mu_vals)]
        if finite_mu.size > 0:
            vmin = float(np.min(finite_mu))
            vmax = float(np.max(finite_mu))
            if abs(vmax - vmin) < 1e-12:
                vmin -= 0.5
                vmax += 0.5
            norm_mu = mcolors.Normalize(vmin=vmin, vmax=vmax)
        else:
            norm_mu = mcolors.Normalize(vmin=0.0, vmax=1.0)

        n_rows, n_cols = _grid_shape(len(channels), max_cols=4)
        fig, axes = plt.subplots(
            n_rows, n_cols, figsize=(4.3 * n_cols, 4.7 * n_rows),
            subplot_kw={"projection": "polar"}
        )
        if not isinstance(axes, np.ndarray):
            axes = np.array([[axes]])
        axes_flat = axes.ravel()

        rmax_shared = None
        if bool(shared_polar_scale):
            gmax = 0.0
            twist_bg = None
            if twist_refs:
                try:
                    twist_bg = float(pd.Series(twist_refs).mode().iloc[0])
                except Exception:
                    twist_bg = float(np.nanmean(np.asarray(twist_refs, dtype=float)))
            for _, chi, _twr in aligned_rows:
                for ch in channels:
                    ep, es = _ep_es(ch)
                    if substrate_norm:
                        sref_bg = _substrate_total_max_intensity(substrate, twist_bg, ep, es, n_phi=n_phi)
                        if sref_bg > 1e-30:
                            gmax = max(gmax, 1.0)
                    elif bool(show_substrate_reference):
                        gmax = max(gmax, _max_layered_substrate_intensity(
                            substrate, twist_bg, ep, es, n_phi=n_phi, normalise=normalise
                        ))
                    _, I, _ = _azimuthal_intensity_with_sign(chi, ep, es, n_points=n_phi)
                    if np.nanmax(I) > 1e-30:
                        if substrate_norm:
                            sref_bg = _substrate_total_max_intensity(substrate, twist_bg, ep, es, n_phi=n_phi)
                            if sref_bg > 1e-30:
                                gmax = max(gmax, float(np.nanmax(I)) / float(sref_bg))
                            else:
                                gmax = max(gmax, 1.0 if normalise else float(np.nanmax(I)))
                        else:
                            gmax = max(gmax, 1.0 if normalise else float(np.nanmax(I)))
            if gmax > 0.0:
                rmax_shared = 1.03 * gmax
        if fixed_rmax is not None and math.isfinite(float(fixed_rmax)) and float(fixed_rmax) > 0.0:
            rmax_shared = float(fixed_rmax)

        for i, ch in enumerate(channels):
            ax = axes_flat[i]
            ep, es = _ep_es(ch)
            twist_bg_ch = None
            if twist_refs:
                try:
                    twist_bg_ch = float(pd.Series(twist_refs).mode().iloc[0])
                except Exception:
                    twist_bg_ch = float(np.nanmean(np.asarray(twist_refs, dtype=float)))
            sref_ch = None
            if substrate_norm:
                sref_raw = _substrate_total_max_intensity(substrate, twist_bg_ch, ep, es, n_phi=n_phi)
                if sref_raw > 1e-30:
                    sref_ch = float(sref_raw)
            if bool(show_substrate_reference):
                _plot_substrate_layered_polar_reference(
                    ax, substrate, twist_bg_ch, ep, es,
                    n_phi=n_phi, normalise=(normalise and (not substrate_norm)), draw_total=True,
                    reference_scale=sref_ch if substrate_norm else None,
                )
            for mu_abs, chi, tw_row in aligned_rows:
                phis, I, sgn = _azimuthal_intensity_with_sign(chi, ep, es, n_points=n_phi)
                if substrate_norm:
                    sref_row = _substrate_total_max_intensity(substrate, tw_row, ep, es, n_phi=n_phi)
                    if sref_row > 1e-30:
                        I = I / float(sref_row)
                    elif normalise and I.max() > 1e-30:
                        I = I / I.max()
                elif normalise and I.max() > 1e-30:
                    I = I / I.max()
                mu_plot = float(mu_abs) if math.isfinite(float(mu_abs)) else float(norm_mu.vmin)
                col = cmap_obj(norm_mu(mu_plot))
                _plot_signed_polar_curve(
                    ax, phis, I, sgn, color=col,
                    linewidth=1.15, alpha=0.84, zorder=3
                )

            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)
            if rmax_shared is not None and math.isfinite(rmax_shared) and rmax_shared > 0.0:
                ax.set_ylim(0.0, float(rmax_shared))
            if lattice_overlay:
                _draw_polar_lattice_overlay(
                    ax, substrate=substrate,
                    lattice_kind=lattice_overlay_kind,
                    alpha=float(lattice_overlay_alpha),
                )

            # Visual dipole-reference overlay for aligned scans:
            # all systems are aligned to phi=0 (top axis), and colored ticks
            # along the rod indicate each system's |mu| value.
            rmax_ax = float(ax.get_rmax())
            if not math.isfinite(rmax_ax) or rmax_ax <= 0.0:
                rmax_ax = 1.0
            rod_len = 0.18 * rmax_ax
            ax.plot([0.0, 0.0], [0.0, rod_len], color="0.15", linewidth=1.3, alpha=0.90, zorder=6)
            ax.plot([math.pi, math.pi], [0.0, rod_len], color="0.15", linewidth=1.3, alpha=0.90, zorder=6)
            mu_ticks = np.array([float(m) for (m, _, _) in aligned_rows if math.isfinite(float(m))], dtype=float)
            if mu_ticks.size > 0:
                mu_ticks = np.sort(mu_ticks)
                r_marks = np.linspace(0.03 * rmax_ax, 0.16 * rmax_ax, int(mu_ticks.size))
                dr = 0.007 * rmax_ax
                for rr, mu_abs in zip(r_marks, mu_ticks):
                    col_mu = cmap_obj(norm_mu(float(mu_abs)))
                    ax.plot([0.0, 0.0], [max(0.0, rr - dr), rr + dr], color=col_mu,
                            linewidth=3.0, alpha=0.95, solid_capstyle="butt", zorder=7)
                    ax.plot([math.pi, math.pi], [max(0.0, rr - dr), rr + dr], color=col_mu,
                            linewidth=3.0, alpha=0.95, solid_capstyle="butt", zorder=7)
            ttl = f"{ch}"
            if normalise and not substrate_norm:
                ttl += " [normalized]"
            ax.set_title(ttl, fontsize=14, pad=14)
            ax.tick_params(labelsize=11)

        for j in range(len(channels), len(axes_flat)):
            axes_flat[j].axis("off")

        sm = cm.ScalarMappable(norm=norm_mu, cmap=cmap_obj)
        sm.set_array([])
        # Reserve a fixed right margin for the colorbar to avoid overlap
        # with the rightmost polar panels in dense 2x4 grids.
        cax = fig.add_axes([0.915, 0.16, 0.018, 0.68])
        cbar = fig.colorbar(sm, cax=cax)
        cbar.set_label("|μ| (D)", fontsize=14, labelpad=10)
        cbar.ax.tick_params(labelsize=12)
        fig.suptitle(
            f"Dipole-aligned polar scan across systems (θ={theta_target:.0f}°, φ_ref=0° top)\n"
            f"s-pol: φ=90°, p-pol: φ=0°",
            fontsize=15,
            y=0.985,
        )
        # Custom colorbar axes are incompatible with tight_layout.
        fig.subplots_adjust(left=0.04, right=0.90, bottom=0.05, top=0.82, wspace=0.30, hspace=0.36)

        slug = _phi_slug(theta_target)
        out = outdir / f"shg_dipole_scan_theta{slug}_grid.png"
        _savefig(fig, out, dpi=dpi)
        saved[f"dipole_scan_theta{slug}_grid"] = out

    return saved


def _plot_max_shg_scatter(
    df_ref: pd.DataFrame,
    channels: list[str],
    outdir: Path,
    dpi: int = 150,
    cmap: str = "viridis",
) -> dict[str, Path]:
    """Scatter diagnostics:
    1) max SHG vs tilt angle
    2) max SHG vs dipole magnitude
    3) tilt angle vs dipole magnitude (colored by max SHG)
    """
    _require_mpl()
    rows = _with_mol_id(df_ref)
    saved: dict[str, Path] = {}
    if rows.empty:
        return saved

    def _draw_tilt_traces(
        ax,
        df_in: pd.DataFrame,
        *,
        x_col: str,
        y_col: str,
        sort_col: Optional[str] = None,
        id_col: str = "mol_id",
        color: str = "0.70",
        alpha: float = 0.30,
        lw: float = 0.85,
    ) -> None:
        """Draw faint per-system traces across tilt angle.

        For stability when multiple rows share the same tilt angle for one system,
        y-values are averaged at fixed x before drawing the polyline.
        """
        if id_col not in df_in.columns:
            return
        for _, g in df_in.groupby(id_col, sort=False):
            if g.empty:
                continue
            order_col = str(sort_col or x_col)
            cols = [x_col, y_col]
            if order_col not in cols:
                cols.append(order_col)
            gg = g[cols].copy()
            gg[x_col] = pd.to_numeric(gg[x_col], errors="coerce")
            gg[y_col] = pd.to_numeric(gg[y_col], errors="coerce")
            gg[order_col] = pd.to_numeric(gg[order_col], errors="coerce")
            gg = gg[np.isfinite(gg[x_col].to_numpy(float)) & np.isfinite(gg[y_col].to_numpy(float))]
            if gg.empty:
                continue
            gg = gg[np.isfinite(gg[order_col].to_numpy(float))]
            if gg.empty:
                continue
            # Follow the tilt progression by sort_col.
            # If sort_col differs from x_col, average repeated sort points.
            if order_col == x_col:
                gplot = gg.groupby(x_col, as_index=False)[y_col].mean().sort_values(x_col)
            else:
                gplot = (
                    gg.groupby(order_col, as_index=False)[[x_col, y_col]]
                    .mean()
                    .sort_values(order_col)
                )
            if len(gplot) < 2:
                continue
            ax.plot(
                gplot[x_col].to_numpy(float),
                gplot[y_col].to_numpy(float),
                "-", color=color, alpha=float(alpha), linewidth=float(lw), zorder=1
            )

    recs = []
    for _, row in rows.iterrows():
        chi = row.get("chi2_eff")
        if not (isinstance(chi, np.ndarray) and chi.shape == (3, 3, 3)):
            continue
        imax = _max_shg_over_channels(chi, channels, n_phi=180)
        if not math.isfinite(imax):
            continue
        th = row.get("theta", np.nan)
        try:
            th_plot = _theta_plot_from_internal(float(th)) if math.isfinite(float(th)) else float("nan")
        except Exception:
            th_plot = float("nan")
        mu_abs = _row_dipole_magnitude(row)
        recs.append((str(row.get("mol_id", "row")), th_plot, float(mu_abs), float(imax)))

    if not recs:
        return saved

    dfp = pd.DataFrame(recs, columns=["mol_id", "theta_plot", "mu_abs", "Imax"])
    cmap_obj = _mpl_cmap(cmap)
    th_all = pd.to_numeric(dfp["theta_plot"], errors="coerce").to_numpy(float)
    th_fin = th_all[np.isfinite(th_all)]
    if th_fin.size > 0:
        tmin = float(np.min(th_fin))
        tmax = float(np.max(th_fin))
        if abs(tmax - tmin) < 1e-12:
            tmin -= 0.5
            tmax += 0.5
        norm_theta = mcolors.Normalize(vmin=tmin, vmax=tmax)
    else:
        norm_theta = mcolors.Normalize(vmin=0.0, vmax=1.0)
    mu_all = pd.to_numeric(dfp["mu_abs"], errors="coerce").to_numpy(float)
    mu_fin = mu_all[np.isfinite(mu_all)]
    if mu_fin.size > 0:
        vmin = float(np.min(mu_fin))
        vmax = float(np.max(mu_fin))
        if abs(vmax - vmin) < 1e-12:
            vmin -= 0.5
            vmax += 0.5
        norm_mu = mcolors.Normalize(vmin=vmin, vmax=vmax)
    else:
        norm_mu = mcolors.Normalize(vmin=0.0, vmax=1.0)

    # 1) max SHG vs tilt angle
    fig1, ax1 = plt.subplots(figsize=(7.0, 5.0))
    x1 = pd.to_numeric(dfp["theta_plot"], errors="coerce").to_numpy(float)
    y1 = pd.to_numeric(dfp["Imax"], errors="coerce").to_numpy(float)
    c1 = pd.to_numeric(dfp["mu_abs"], errors="coerce").to_numpy(float)
    _draw_tilt_traces(ax1, dfp, x_col="theta_plot", y_col="Imax", sort_col="theta_plot")
    mask1 = np.isfinite(x1) & np.isfinite(y1) & np.isfinite(c1)
    if np.any(mask1):
        sc1 = ax1.scatter(
            x1[mask1], y1[mask1], c=c1[mask1], cmap=cmap_obj, norm=norm_mu,
            s=28, alpha=0.84, edgecolors="none"
        )
        cbar1 = fig1.colorbar(sc1, ax=ax1)
        cbar1.set_label("|μ| (D)", fontsize=11)
        cbar1.ax.tick_params(labelsize=10)
    ax1.set_xlabel("Molecular dipole tilt θ (deg; 0=flat, 90=vertical)", fontsize=12)
    ax1.set_ylabel("Max SHG over channels (arb.)", fontsize=12)
    ax1.set_title("Max SHG vs molecular dipole orientation", fontsize=14)
    ax1.tick_params(labelsize=10)
    ax1.grid(False)
    fig1.tight_layout()
    out1 = outdir / "shg_scatter_theta_vs_max.png"
    _savefig(fig1, out1, dpi=dpi)
    saved["scatter_theta_vs_max"] = out1

    # 2) max SHG vs dipole magnitude
    fig2, ax2 = plt.subplots(figsize=(7.0, 5.0))
    x2 = pd.to_numeric(dfp["mu_abs"], errors="coerce").to_numpy(float)
    y2 = pd.to_numeric(dfp["Imax"], errors="coerce").to_numpy(float)
    c2 = pd.to_numeric(dfp["theta_plot"], errors="coerce").to_numpy(float)
    _draw_tilt_traces(ax2, dfp, x_col="mu_abs", y_col="Imax", sort_col="theta_plot")
    mask2 = np.isfinite(x2) & np.isfinite(y2) & np.isfinite(c2)
    if np.any(mask2):
        sc2 = ax2.scatter(
            x2[mask2], y2[mask2], c=c2[mask2], cmap=cmap_obj, norm=norm_theta,
            s=28, alpha=0.84, edgecolors="none"
        )
        cbar2 = fig2.colorbar(sc2, ax=ax2)
        cbar2.set_label("Tilt θ (deg; 0=flat, 90=vertical)", fontsize=11)
        cbar2.ax.tick_params(labelsize=10)
    ax2.set_xlabel("Molecular dipole magnitude |μ| (D)", fontsize=12)
    ax2.set_ylabel("Max SHG over channels (arb.)", fontsize=12)
    ax2.set_title("Max SHG vs molecular dipole magnitude", fontsize=14)
    ax2.tick_params(labelsize=10)
    ax2.grid(False)
    fig2.tight_layout()
    out2 = outdir / "shg_scatter_mu0_vs_max.png"
    _savefig(fig2, out2, dpi=dpi)
    saved["scatter_mu0_vs_max"] = out2

    # 3) tilt angle vs dipole magnitude, color = max SHG
    fig3, ax3 = plt.subplots(figsize=(7.0, 5.0))
    x3 = pd.to_numeric(dfp["theta_plot"], errors="coerce").to_numpy(float)
    y3 = pd.to_numeric(dfp["mu_abs"], errors="coerce").to_numpy(float)
    c3 = pd.to_numeric(dfp["Imax"], errors="coerce").to_numpy(float)
    _draw_tilt_traces(ax3, dfp, x_col="theta_plot", y_col="mu_abs", sort_col="theta_plot")
    mask3 = np.isfinite(x3) & np.isfinite(y3) & np.isfinite(c3)
    if np.any(mask3):
        c3f = c3[mask3]
        vmin3 = float(np.min(c3f))
        vmax3 = float(np.max(c3f))
        if abs(vmax3 - vmin3) < 1e-12:
            vmin3 -= 0.5
            vmax3 += 0.5
        norm_i = mcolors.Normalize(vmin=vmin3, vmax=vmax3)
        sc3 = ax3.scatter(
            x3[mask3], y3[mask3], c=c3f, cmap=cmap_obj, norm=norm_i,
            s=30, alpha=0.86, edgecolors="none"
        )
        cbar3 = fig3.colorbar(sc3, ax=ax3)
        cbar3.set_label("Max SHG over channels (arb.)", fontsize=11)
        cbar3.ax.tick_params(labelsize=10)
    ax3.set_xlabel("Molecular dipole tilt θ (deg; 0=flat, 90=vertical)", fontsize=12)
    ax3.set_ylabel("Molecular dipole magnitude |μ| (D)", fontsize=12)
    ax3.set_title("Dipole orientation vs dipole magnitude (colored by max SHG)", fontsize=14)
    ax3.tick_params(labelsize=10)
    ax3.grid(False)
    fig3.tight_layout()
    out3 = outdir / "shg_scatter_theta_vs_mu_color_max.png"
    _savefig(fig3, out3, dpi=dpi)
    saved["scatter_theta_vs_mu_color_max"] = out3

    return saved


# ---------------------------------------------------------------------------
# 1. Polar plot — multiple molecules, multiple channels side by side
# ---------------------------------------------------------------------------

def plot_polar(
    chi2_tensors: Union[np.ndarray, list],
    labels:   Optional[list[str]] = None,
    channels: tuple[str, ...] = ("pp", "ss"),
    n_phi:    int   = 360,
    normalise: bool = True,
    outpath:  Optional[Union[str, Path]] = None,
    title:    str   = "",
    cmap:     str   = "tab10",
    chi2_ref: Optional[np.ndarray] = None,
    ref_label: str  = "bare substrate",
) -> "plt.Figure":
    """Polar plot of in-plane SHG azimuthal pattern I(φ).

    Parameters
    ----------
    chi2_tensors : (3,3,3) array or list of (3,3,3) arrays
    labels       : legend labels for each tensor
    channels     : polarisation channels, one panel per channel
    normalise    : normalise each curve to its maximum
    chi2_ref     : optional reference tensor (e.g. bare substrate) drawn
                   as a thick dashed grey line in each panel
    ref_label    : legend label for the reference line
    """
    _require_mpl()
    if isinstance(chi2_tensors, np.ndarray) and chi2_tensors.ndim == 3:
        chi2_tensors = [chi2_tensors]
    n_tensors = len(chi2_tensors)

    colors = [_mpl_cmap(cmap)(i / max(n_tensors, 1)) for i in range(n_tensors)]
    lbs    = labels or [f"mol {i+1}" for i in range(n_tensors)]

    n_ch   = len(channels)
    fig, axes = plt.subplots(1, n_ch, figsize=(3.8*n_ch, 4.0),
                             subplot_kw={"projection": "polar"})
    if n_ch == 1:
        axes = [axes]

    for ax, ch in zip(axes, channels):
        ep, es = _ep_es(ch)

        # Reference (bare substrate)
        if chi2_ref is not None:
            phis, I_ref, s_ref = _azimuthal_intensity_with_sign(chi2_ref, ep, es, n_points=n_phi)
            if normalise and I_ref.max() > 1e-30:
                I_ref = I_ref / I_ref.max()
            _plot_signed_polar_curve(
                ax, phis, I_ref, s_ref, color="0.45",
                linewidth=1.2, alpha=0.95, zorder=0
            )
            ax.plot([], [], color="0.45", linewidth=1.2, label=ref_label)

        for chi2, col, lb in zip(chi2_tensors, colors, lbs):
            phis, I, sgn = _azimuthal_intensity_with_sign(chi2, ep, es, n_points=n_phi)
            if normalise and I.max() > 1e-30:
                I = I / I.max()
            _plot_signed_polar_curve(
                ax, phis, I, sgn, color=col,
                linewidth=1.6, alpha=0.9, zorder=3
            )
            ax.plot([], [], color=col, linewidth=1.6, label=lb)

        ax.set_title(f"{ch} channel", fontsize=9, pad=8)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.tick_params(labelsize=7)

    # Single legend outside the last axis
    handles, labs = [], []
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        for hh, ll in zip(h, l):
            if ll not in labs:
                handles.append(hh); labs.append(ll)
    if handles:
        fig.legend(handles, labs,
                   loc="upper right", bbox_to_anchor=(1.02, 1.0),
                   fontsize=7, framealpha=0.7)

    if title:
        fig.suptitle(title, fontsize=10, y=1.02)
    fig.tight_layout()

    if outpath:
        _savefig(fig, outpath, close=False)
    return fig


# ---------------------------------------------------------------------------
# 2. Polar plot — tilt-angle colour scan
# ---------------------------------------------------------------------------

def plot_polar_tilt_scan(
    df_tensors: pd.DataFrame,
    channel:    str  = "pp",
    n_phi:      int  = 360,
    normalise:  bool = True,
    outpath:    Optional[Union[str, Path]] = None,
    title:      str  = "",
    cmap:       str  = "plasma",
    mol_label:  str  = "",
) -> "plt.Figure":
    """Polar plot of SHG pattern coloured by tilt angle θ.

    df_tensors must have columns ``chi2_eff`` (3,3,3 array) and ``theta``.
    """
    _require_mpl()
    fig, ax = plt.subplots(figsize=(4.5, 4.5), subplot_kw={"projection": "polar"})
    ep, es = _ep_es(channel)

    cmap_obj = _mpl_cmap(cmap)
    thetas_internal = df_tensors["theta"].to_numpy(dtype=float)
    thetas = np.array([_theta_plot_from_internal(t) for t in thetas_internal], dtype=float)
    t_min, t_max = thetas.min(), thetas.max()

    for _, row in df_tensors.iterrows():
        chi2 = row["chi2_eff"]
        if not isinstance(chi2, np.ndarray) or chi2.shape != (3, 3, 3):
            continue
        phis, I, sgn = _azimuthal_intensity_with_sign(chi2, ep, es, n_points=n_phi)
        if normalise and I.max() > 1e-30:
            I = I / I.max()
        t_internal = float(row.get("theta", 45))
        t = _theta_plot_from_internal(t_internal)
        norm_t   = (t - t_min) / (t_max - t_min + 1e-9)
        _plot_signed_polar_curve(
            ax, phis, I, sgn, color=cmap_obj(norm_t),
            linewidth=0.9, alpha=0.75, zorder=3
        )

    sm = cm.ScalarMappable(cmap=cmap_obj,
                           norm=mcolors.Normalize(vmin=t_min, vmax=t_max))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.12, fraction=0.04)
    cbar.set_label("Tilt θ (deg; 0=flat, 90=vertical)", fontsize=8)

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.tick_params(labelsize=7)
    ax.text(0.02, 0.02, "solid: Re(A)≥0, dashed: Re(A)<0",
            transform=ax.transAxes, fontsize=7, alpha=0.8)

    ttl = f"{channel} polar — tilt scan"
    if mol_label:
        ttl += f"\n{mol_label}"
    ax.set_title(ttl, fontsize=9, pad=10)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()

    if outpath:
        _savefig(fig, outpath, close=False)
    return fig


# ---------------------------------------------------------------------------
# 3. Violin plots
# ---------------------------------------------------------------------------

def plot_violins(
    df:        pd.DataFrame,
    y_col:     str  = "I_pp",
    group_col: Optional[str] = "mol_id",
    outpath:   Optional[Union[str, Path]] = None,
    title:     str  = "SHG intensity distribution",
    ylabel:    str  = "SHG intensity (arb.)",
    log_scale: bool = False,
    cmap:      str  = "tab10",
) -> "plt.Figure":
    """Violin plots showing distribution of a SHG metric across molecules."""
    _require_mpl()

    if y_col not in df.columns:
        warnings.warn(f"Column '{y_col}' not found in DataFrame.")
        return plt.figure()

    if group_col and group_col in df.columns:
        groups = df[group_col].unique()
    else:
        groups = ["all"]
        group_col = None

    n_groups = len(groups)
    cmap_obj = _mpl_cmap(cmap)
    colors   = [cmap_obj(i / max(n_groups, 1)) for i in range(n_groups)]

    fig, ax = plt.subplots(figsize=(max(5, 1.4*n_groups), 4))

    data = []
    for g in groups:
        if group_col:
            vals = df.loc[df[group_col] == g, y_col].dropna().to_numpy(float)
        else:
            vals = df[y_col].dropna().to_numpy(float)
        data.append(vals if len(vals) > 0 else np.array([0.0]))

    positions = np.arange(n_groups)
    parts = ax.violinplot(data, positions=positions,
                          showmedians=True, showextrema=True)

    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(colors[i])
        pc.set_alpha(0.70)
    parts["cmedians"].set_colors("#e05c28")
    parts["cmedians"].set_linewidths(2)
    parts["cmins"].set_linewidths(0.8)
    parts["cmaxes"].set_linewidths(0.8)

    ax.set_xticks(positions)
    ax.set_xticklabels([str(g) for g in groups], rotation=30,
                       ha="right", fontsize=8)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=10)
    if log_scale:
        ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    if outpath:
        _savefig(fig, outpath, close=False)
    return fig


# ---------------------------------------------------------------------------
# 4. Twist-angle scan — with optional per-layer contributions
# ---------------------------------------------------------------------------

def plot_twist_scan(
    df_eff:       pd.DataFrame,
    substrate,                                    # BilayerChi2 object
    channel:      str   = "pp",
    mol_ids:      Optional[list[str]] = None,
    show_layers:  bool  = True,
    outpath:      Optional[Union[str, Path]] = None,
    title:        str   = "",
    cmap:         str   = "tab10",
    theta_deg:    Optional[float] = None,
) -> "plt.Figure":
    """SHG intensity vs. bilayer twist angle for multiple molecules.

    For each molecule the total SHG (χ²_eff) is drawn as a thick solid line.
    If *show_layers* is True, the individual layer contributions are overlaid
    as thin lines:
      layer 1 (unrotated):  thin dashed, same colour
      layer 2 (rotated):    thin dash-dot, same colour

    The per-layer χ²_eff is computed by replacing χ²_ML with only that
    layer's tensor while keeping the molecular (mol + EFISH + int) terms.

    Parameters
    ----------
    df_eff      : output of compute_all(), must have twist_deg and chi2_eff
    substrate   : BilayerChi2 object
    channel     : polarisation channel for the y-axis
    mol_ids     : subset of mol_id values to plot (None = all)
    show_layers : draw individual layer contributions as thin lines
    theta_deg   : if set, filter df_eff to this display tilt angle
                  (0=flat, 90=vertical)
    """
    _require_mpl()
    from .tensor import shg_intensity
    from .substrate import BilayerChi2, MultilayerChi2, rotate_chi2

    if not isinstance(substrate, (BilayerChi2, MultilayerChi2)):
        warnings.warn("plot_twist_scan requires a twist-capable substrate.")
        return plt.figure()

    if not isinstance(substrate, BilayerChi2):
        # Generic multilayer: plot total signal only (no per-layer overlay).
        show_layers = False

    ep, es = _ep_es(channel)

    # Filter to requested tilt angle if given
    df = df_eff.copy()
    if theta_deg is not None and "theta" in df.columns:
        theta_internal_target = _theta_internal_from_plot(float(theta_deg))
        thetas = df["theta"].to_numpy(float)
        closest = thetas.flat[np.abs(thetas - theta_internal_target).argmin()]
        df = df[np.isclose(df["theta"], closest, atol=0.5)]

    twist_vals = np.sort(df["twist_deg"].dropna().unique())
    if len(twist_vals) == 0:
        warnings.warn("No twist_deg values found in df_eff.")
        return plt.figure()

    # Identify molecules
    id_col = next((c for c in ("mol_id", "molecule", "system", "name")
                   if c in df.columns), None)
    if id_col:
        all_mols = df[id_col].unique()
    else:
        all_mols = ["all"]
        id_col   = None

    if mol_ids is not None:
        all_mols = [m for m in mol_ids if m in all_mols]
    n_mols = len(all_mols)

    cmap_obj = _mpl_cmap(cmap)
    colors   = [cmap_obj(i / max(n_mols, 1)) for i in range(n_mols)]

    fig, ax = plt.subplots(figsize=(6.5, 4))

    for mol, col in zip(all_mols, colors):
        # Total χ²_eff per twist
        I_total = []
        I_layer1 = []
        I_layer2 = []

        for td in twist_vals:
            if id_col:
                sub = df[(df[id_col] == mol) &
                         np.isclose(df["twist_deg"], td, atol=0.1)]
            else:
                sub = df[np.isclose(df["twist_deg"], td, atol=0.1)]

            if sub.empty:
                I_total.append(float("nan"))
                I_layer1.append(float("nan"))
                I_layer2.append(float("nan"))
                continue

            row = sub.iloc[0]
            chi2_full = row.get("chi2_eff")
            if not isinstance(chi2_full, np.ndarray):
                I_total.append(0.0); I_layer1.append(0.0); I_layer2.append(0.0)
                continue

            I_total.append(shg_intensity(chi2_full, ep, es))

            if show_layers and isinstance(substrate, BilayerChi2):
                # Reconstruct mol+EFISH+int contribution (everything minus ML)
                chi2_ml_full, chi3_ml_full = substrate._effective_at(td)
                chi2_mol_only = chi2_full - chi2_ml_full   # all non-substrate terms

                from .substrate import _Rz
                R  = _Rz(math.radians(td))
                c2_L1 = substrate.layer1.chi2                     # layer 1, unrotated
                c2_L2 = rotate_chi2(substrate.layer2.chi2, R)     # layer 2, rotated

                chi2_hyb_L1 = c2_L1 + chi2_mol_only
                chi2_hyb_L2 = c2_L2 + chi2_mol_only
                I_layer1.append(shg_intensity(chi2_hyb_L1, ep, es))
                I_layer2.append(shg_intensity(chi2_hyb_L2, ep, es))

        I_total  = np.array(I_total,  dtype=float)
        I_layer1 = np.array(I_layer1, dtype=float)
        I_layer2 = np.array(I_layer2, dtype=float)

        lbl = str(mol) if mol != "all" else channel
        ax.plot(twist_vals, I_total, "-",   color=col, linewidth=2.2,
                label=lbl, zorder=3)

        if show_layers and isinstance(substrate, BilayerChi2):
            ax.plot(twist_vals, I_layer1, "--", color=col, linewidth=0.9,
                    alpha=0.5, label=f"{lbl} L1", zorder=2)
            ax.plot(twist_vals, I_layer2, "-.", color=col, linewidth=0.9,
                    alpha=0.5, label=f"{lbl} L2", zorder=2)

    # Mark 60° symmetry point for C3v homo-bilayer
    if twist_vals.max() >= 60.0:
        ax.axvline(60.0, color="0.6", linewidth=0.7, linestyle=":", zorder=1)
        ax.text(60.5, ax.get_ylim()[1]*0.95, "60°", fontsize=7, color="0.5")

    ax.set_xlabel(f"Bilayer twist angle Δφ (°)", fontsize=9)
    ax.set_ylabel(f"I_{channel} (arb.)", fontsize=9)
    ax.set_title(title or f"SHG vs. twist angle ({channel})", fontsize=10)
    ax.grid(alpha=0.3)

    handles, labs = ax.get_legend_handles_labels()
    # Only show solid lines in legend (not per-layer dashed) unless few mols.
    if show_layers and n_mols > 3:
        handles = [h for h, l in zip(handles, labs) if not ("L1" in l or "L2" in l)]
        labs = [l for l in labs if not ("L1" in l or "L2" in l)]
    if handles:
        # Keep legend outside plot area to avoid overlap with curves.
        ax.legend(
            handles, labs,
            fontsize=7.5, framealpha=0.75,
            loc="upper left", bbox_to_anchor=(1.01, 1.00), borderaxespad=0.0,
        )
        fig.subplots_adjust(left=0.10, right=0.80, bottom=0.12, top=0.90)
    else:
        fig.subplots_adjust(left=0.10, right=0.97, bottom=0.12, top=0.90)

    if outpath:
        _savefig(fig, outpath, close=False)
    return fig


# ---------------------------------------------------------------------------
# 5. Enhancement scatter — η vs. μ₀cosθ  and  η vs. f_osc
# ---------------------------------------------------------------------------

def plot_enhancement(
    df_eff:    pd.DataFrame,
    channel:   str  = "pp",
    group_col: Optional[str] = "mol_id",
    outpath:   Optional[Union[str, Path]] = None,
    title:     str  = "Enhancement",
    cmap:      str  = "tab10",
) -> "plt.Figure":
    """Scatter plot of SHG enhancement η vs. EFISH and optical descriptors.

    Left panel:   η vs. μ₀ cosθ  (EFISH scaling parameter)
    Right panel:  η vs. f_osc    (oscillator strength)

    Requires columns: eta_pp (or eta_<channel>), mu0, theta, f_osc.
    """
    _require_mpl()

    eta_col = f"eta_{channel}"
    if eta_col not in df_eff.columns:
        warnings.warn(f"Column '{eta_col}' not in DataFrame. Run compute_all first.")
        return plt.figure()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    groups = df_eff[group_col].unique() if (group_col and group_col in df_eff.columns) else ["all"]
    n_g    = len(groups)
    cmap_obj = _mpl_cmap(cmap)
    colors   = {g: cmap_obj(i / max(n_g, 1)) for i, g in enumerate(groups)}

    for g in groups:
        sub = df_eff[df_eff[group_col] == g] if (group_col and group_col in df_eff.columns) else df_eff
        eta = sub[eta_col].to_numpy(float)
        col = colors[g]
        lbl = str(g)

        # Left: vs EFISH parameter using display tilt convention:
        # θ_display: 0=flat, 90=vertical  =>  μ_z = μ0 * sin(θ_display)
        if "mu0" in sub.columns and "theta" in sub.columns:
            mu0   = sub["mu0"].to_numpy(float)
            theta_display_deg = np.array(
                [_theta_plot_from_internal(t) for t in sub["theta"].to_numpy(float)],
                dtype=float
            )
            theta_display = np.radians(theta_display_deg)
            efish = mu0 * np.sin(theta_display)
            ax1.scatter(efish, eta, color=col, label=lbl, s=30, alpha=0.8)

        # Right: vs oscillator strength
        if "f_osc" in sub.columns:
            f = sub["f_osc"].to_numpy(float)
            ax2.scatter(f, eta, color=col, label=lbl, s=30, alpha=0.8)

    ax1.set_xlabel("μ₀ sin θ (D), θ: 0=flat, 90=vertical", fontsize=9)
    ax1.set_ylabel(f"η_{channel} = I_hyb / I_ML", fontsize=9)
    ax1.set_title("Enhancement vs. EFISH scaling parameter", fontsize=9)
    ax1.grid(alpha=0.25)

    ax2.set_xlabel("Oscillator strength f", fontsize=9)
    ax2.set_ylabel(f"η_{channel}", fontsize=9)
    ax2.set_title("Enhancement vs. oscillator strength", fontsize=9)
    ax2.grid(alpha=0.25)

    # Shared legend
    handles, labs = ax2.get_legend_handles_labels()
    if handles:
        ax2.legend(handles, labs, fontsize=7.5, framealpha=0.7,
                   loc="upper left")

    if title:
        fig.suptitle(title, fontsize=11, y=1.01)
    fig.tight_layout()

    if outpath:
        _savefig(fig, outpath, close=False)
    return fig


# ---------------------------------------------------------------------------
# 6. plot_all — generate the full standard set
# ---------------------------------------------------------------------------

def plot_all(
    df_eff:       pd.DataFrame,
    substrate,
    outdir:       Union[str, Path] = "plots_shg",
    channels:     tuple[str, ...] = ("pp", "ss"),
    twist_channel: Union[str, list[str], tuple[str, ...]] = "pp",
    n_phi:        int  = 360,
    normalise_polar: bool = False,
    log_violin:   bool  = False,
    prefix:       str   = "",
    show_layers:  bool  = True,
    orientation_average_plot: bool = False,
    orientation_average_method: str = "dataset",
    orientation_average_samples: int = 1000,
    orientation_average_rng_seed: Optional[int] = None,
    orientation_average_theta_max_deg: float = 180.0,
    omega_eV: float = 0.0,
    gamma_eV: float = 0.05,
    gamma_CT_eV: float = 0.10,
    eps_para: float = 1.0,
    eps_perp: float = 1.0,
    twist_polar_plot: bool = True,
    theta_scan_plot: bool = True,
    plot_scan_per_system: bool = True,
    theta_scan_phis_deg: tuple[float, ...] = (0.0, 45.0, 90.0),
    theta_scan_range_deg: tuple[float, float] = (0.0, 90.0),
    theta_scan_points: int = 19,
    lattice_overlay: bool = True,
    lattice_overlay_kind: str = "auto",
    lattice_overlay_alpha: float = 0.10,
    lattice_overlay_color: str = "#6f6f6f",
    show_substrate_reference: bool = True,
    plot_style: str = "light",
    colorcode: str = "viridis",
    dipole_colorcode: str = "plasma",
    shared_polar_scale: bool = True,
    polar_grid_plot: bool = False,
    polar_grid_groups = None,
    polar_grid_shape = None,
    dipole_scan_plot: bool = False,
    dipole_scan_theta_deg: tuple[float, ...] = (0.0, 45.0, 90.0),
    dipole_scatter_plot: bool = False,
    violin_mu_group_tol_pct: float = 1.0,
    violin_marker_size_dpi: float = 14.0,
    plot_progress: bool = True,
    dpi:          int   = 150,
) -> dict[str, Path]:
    """Generate the full standard SHG plot set and save to *outdir*.

    Output files
    ------------
    shg_polar_<ch>.png                 — per-channel polar patterns, tilt-colored
                                         (includes dipole compass overlay: +μ solid, −μ dashed)
    shg_polar_orientation_average_<ch>.png
                                       — optional orientational average per channel
    shg_polar_twist_<ch>.png           — optional per-system twist-colored polar maps
    shg_polar_theta_scan_phi<deg>_<ch>.png
                                       — optional tilt scan θ at fixed molecular azimuth φ
    shg_polar_*_grid.png               — optional grouped multipanel polar figure(s)
    shg_dipole_scan_theta<deg>_grid.png
                                       — optional cross-system dipole-aligned comparison
    shg_scatter_theta_vs_max.png
    shg_scatter_mu0_vs_max.png
    shg_scatter_theta_vs_mu_color_max.png
                                       — optional SHG-max scatter diagnostics
    shg_twist.png / shg_twist_<ch>.png — per-system SHG vs. twist diagnostic

    Parameters
    ----------
    show_layers : draw per-layer contributions on twist plot (bilayer only)
    """
    _require_mpl()
    _apply_plot_style(plot_style)
    _set_lattice_overlay_color(lattice_overlay_color)
    cmap_main = str(colorcode or "viridis")
    cmap_dipole = str(dipole_colorcode or cmap_main)

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    chan_list = [str(ch).strip().lower() for ch in channels if str(ch).strip()]
    if not chan_list:
        chan_list = ["pp"]
    polar_grid_enabled = bool(polar_grid_plot) or bool(polar_grid_groups)
    polar_grid_group_specs = _normalise_polar_grid_groups(
        chan_list,
        groups=polar_grid_groups,
        default_shape=polar_grid_shape,
    )

    if isinstance(twist_channel, (list, tuple)):
        twist_chan_list = [str(ch).strip().lower() for ch in twist_channel if str(ch).strip()]
    elif twist_channel is None:
        twist_chan_list = []
    else:
        twist_chan_list = [str(twist_channel).strip().lower()] if str(twist_channel).strip() else []
    if (not twist_chan_list) and (not isinstance(twist_channel, (list, tuple))):
        twist_chan_list = ["pp"]

    for ch in twist_chan_list:
        if ch not in chan_list:
            chan_list.append(ch)

    df_all = _with_mol_id(df_eff)
    df_all = _ensure_intensity_columns(df_all, chan_list)

    has_twist = ("twist_deg" in df_all.columns and df_all["twist_deg"].notna().any())
    if has_twist:
        twist_vals = np.array(sorted(df_all["twist_deg"].dropna().unique()), dtype=float)
        twist_ref = float(twist_vals[0])
        df_plot = df_all[np.isclose(df_all["twist_deg"], twist_ref, atol=1e-8)].copy()
    else:
        twist_ref = None
        df_plot = df_all.copy()

    n_systems_plot = int(df_plot["mol_id"].nunique()) if "mol_id" in df_plot.columns else 1
    n_systems_plot = max(1, n_systems_plot)

    # Plot mode selection:
    # - plot_scan_per_system=true  -> per-system outputs for scanned quantities
    # - plot_scan_per_system=false -> aggregate-only outputs in outdir
    #   (theta-scan PNGs are disabled in aggregate-only mode)
    #   (raw aggregate non-aligned channel polars are skipped for multi-system runs)
    per_system_mode = bool(plot_scan_per_system)
    aggregate_theta_mode = False
    aggregate_raw_polar_allowed = (n_systems_plot <= 1)
    if (not per_system_mode) and bool(theta_scan_plot):
        warnings.warn(
            "theta_scan_plot=true with plot_scan_per_system=false: "
            "theta-scan plots are skipped in aggregate-only mode."
        )
    if (not per_system_mode) and (not aggregate_raw_polar_allowed):
        warnings.warn(
            "aggregate mode with multiple systems: raw non-aligned channel polars are skipped; "
            "use dipole_scan_plot for aligned cross-system polar comparisons."
        )
    expected_slugs = (
        {_safe_slug(m) for m in df_plot["mol_id"].astype(str).unique()}
        if per_system_mode else set()
    )
    _cleanup_stale_outputs(outdir, expected_slugs)

    global_abs_rmax = None
    if (not bool(normalise_polar)) and bool(shared_polar_scale) and (not bool(show_substrate_reference)):
        try:
            global_abs_rmax = _estimate_global_polar_rmax(
                df_all, substrate, chan_list,
                n_phi=n_phi, show_substrate_reference=show_substrate_reference,
            )
        except Exception:
            global_abs_rmax = None

    # Dedicated plotting-stage progress bar (separate from pipeline-stage bar).
    n_mols_plot = int(df_plot["mol_id"].nunique()) if "mol_id" in df_plot.columns else 1
    n_mols_plot = max(1, n_mols_plot)
    plot_tasks = 1  # substrate-only chi_sub diagnostics
    if per_system_mode:
        per_sys = 1  # summary csv
        per_sys += 1  # theta-scan family OR non-theta polar family
        if orientation_average_plot:
            per_sys += len(chan_list)
        if twist_polar_plot and has_twist:
            per_sys += 1
        if has_twist and hasattr(substrate, "twist_angles") and hasattr(substrate, "_effective_at"):
            per_sys += len(twist_chan_list)
        plot_tasks += n_mols_plot * per_sys
    else:
        plot_tasks += 1  # aggregated summary csv
        plot_tasks += 1  # aggregated theta/non-theta family
        plot_tasks += 1  # aggregated violin
        if orientation_average_plot:
            plot_tasks += len(chan_list)
        if twist_polar_plot and has_twist:
            plot_tasks += 1
        if has_twist and hasattr(substrate, "twist_angles") and hasattr(substrate, "_effective_at"):
            plot_tasks += len(twist_chan_list)
    if dipole_scan_plot:
        plot_tasks += 1
    if dipole_scatter_plot:
        plot_tasks += 1

    ppbar = None
    if bool(plot_progress) and (_tqdm is not None):
        ppbar = _tqdm(total=int(plot_tasks), desc="SHG plotting", unit="task")

    def _pstep(stage: str) -> None:
        if ppbar is not None:
            try:
                ppbar.set_postfix_str(stage, refresh=False)
                ppbar.update(1)
            except Exception:
                pass

    # Category folders for clearer output organization.
    shg_polar_root = outdir / "shg_polar"
    summaries_root = outdir / "summaries"
    theta_root = shg_polar_root / "theta_scans"
    polar_root = shg_polar_root / "channels"
    twist_root = shg_polar_root / "twist"
    orient_avg_root = shg_polar_root / "orientation_average"
    violin_root = outdir / "violin"
    dipole_scans_root = shg_polar_root / "dipole_scans"
    scatter_root = outdir / "scatter"
    chi_sub_root = outdir / "chi_sub"
    twist_scan_enabled = bool(
        has_twist and (len(twist_chan_list) > 0)
        and hasattr(substrate, "twist_angles") and hasattr(substrate, "_effective_at")
    )
    twist_outputs_enabled = bool((twist_polar_plot and has_twist) or twist_scan_enabled)

    dirs_to_create: list[Path] = [summaries_root, shg_polar_root, violin_root, scatter_root, chi_sub_root]
    if per_system_mode:
        if bool(theta_scan_plot):
            dirs_to_create.append(theta_root)
        else:
            dirs_to_create.append(polar_root)
    else:
        if aggregate_theta_mode:
            dirs_to_create.append(theta_root)
        elif aggregate_raw_polar_allowed:
            dirs_to_create.append(polar_root)
    if orientation_average_plot:
        dirs_to_create.append(orient_avg_root)
    if twist_outputs_enabled:
        dirs_to_create.append(twist_root)
    if dipole_scan_plot:
        dirs_to_create.append(dipole_scans_root)

    # Remove legacy/unused roots from previous runs before creating active dirs.
    legacy_roots = [
        outdir / "polar",
        outdir / "theta_scans",
        outdir / "twist_polar",
        outdir / "twist_scans",
        outdir / "orientation_average",
        outdir / "dipole_scans",
    ]
    for d in legacy_roots:
        if d.exists() and d.is_dir():
            try:
                shutil.rmtree(d)
            except OSError:
                pass

    for d in dict.fromkeys(dirs_to_create):
        d.mkdir(parents=True, exist_ok=True)

    # Remove optional folders when features are disabled.
    if (not dipole_scan_plot) and dipole_scans_root.exists() and dipole_scans_root.is_dir():
        try:
            shutil.rmtree(dipole_scans_root)
        except OSError:
            pass
    if (not twist_outputs_enabled) and twist_root.exists() and twist_root.is_dir():
        try:
            shutil.rmtree(twist_root)
        except OSError:
            pass
    if (not per_system_mode) and (not aggregate_theta_mode) and theta_root.exists() and theta_root.is_dir():
        try:
            shutil.rmtree(theta_root)
        except OSError:
            pass
    if ((not per_system_mode) and (not aggregate_raw_polar_allowed)) and polar_root.exists() and polar_root.is_dir():
        try:
            shutil.rmtree(polar_root)
        except OSError:
            pass
    if (not orientation_average_plot) and orient_avg_root.exists() and orient_avg_root.is_dir():
        try:
            shutil.rmtree(orient_avg_root)
        except OSError:
            pass

    # Remove stale managed plot files from previous runs so disabled families
    # do not leave misleading old figures behind.
    for p in outdir.rglob("shg_*.png"):
        if p.is_file():
            try:
                p.unlink()
            except OSError:
                pass
    for p in (
        summaries_root / "chi2_summary_aggregated.csv",
        violin_root / "shg_violin_grid.png",
        violin_root / "shg_violin_grid_topbin.png",
        violin_root / "shg_violin_grid_barcode.png",
        scatter_root / "shg_scatter_theta_vs_max.png",
        scatter_root / "shg_scatter_mu0_vs_max.png",
        scatter_root / "shg_scatter_theta_vs_mu_color_max.png",
        chi_sub_root / "chi2_sub_polar_grid.png",
        chi_sub_root / "chi3_sub_polar_grid.png",
    ):
        if p.exists() and p.is_file():
            try:
                p.unlink()
            except OSError:
                pass

    # Always save substrate-only channel summaries (chi2 / chi3).
    try:
        sub_saved = _plot_substrate_tensor_channel_grids(
            substrate, chi_sub_root,
            twist_deg=twist_ref,
            channels=list(_ALL_POLAR_CHANNELS),
            n_phi=n_phi,
            dpi=dpi,
            lattice_overlay=lattice_overlay,
            lattice_overlay_kind=lattice_overlay_kind,
            lattice_overlay_alpha=lattice_overlay_alpha,
            shared_polar_scale=shared_polar_scale,
        )
        for k, pth in sub_saved.items():
            saved[k] = pth
        _pstep("chi_sub")
    except Exception as e:
        warnings.warn(f"substrate-only chi2/chi3 channel plots failed: {e}")
        _pstep("chi_sub (warn)")

    if per_system_mode:
        # Per-system folder mode.
        sys_summary_root = summaries_root
        sys_theta_root = theta_root
        sys_polar_root = polar_root
        sys_twist_root = twist_root
        sys_orient_root = orient_avg_root
        for mol_id in sorted(df_plot["mol_id"].unique()):
            sub = df_plot[df_plot["mol_id"] == mol_id].copy()
            sub_all = df_all[df_all["mol_id"] == mol_id].copy()
            mol_name = str(mol_id)
            slug = _safe_slug(mol_name)
            sys_summary_dir = sys_summary_root / slug
            sys_theta_dir = sys_theta_root / slug
            sys_polar_dir = sys_polar_root / slug
            sys_twist_dir = sys_twist_root / slug
            sys_orient_dir = sys_orient_root / slug
            dirs_sys = [sys_summary_dir]
            if bool(theta_scan_plot):
                dirs_sys.append(sys_theta_dir)
            else:
                dirs_sys.append(sys_polar_dir)
            if orientation_average_plot:
                dirs_sys.append(sys_orient_dir)
            if twist_outputs_enabled:
                dirs_sys.append(sys_twist_dir)
            for d in dirs_sys:
                d.mkdir(parents=True, exist_ok=True)

            # Per-system CSV (scalar columns only)
            cols_to_save = [c for c in sub.columns if c != "chi2_eff"]
            sub[cols_to_save].to_csv(sys_summary_dir / "chi2_summary_system.csv", index=False)
            saved[f"{mol_name}/summary"] = sys_summary_dir / "chi2_summary_system.csv"
            _pstep(f"{mol_name}: summary")

            if theta_scan_plot:
                # Per-system theta-scan family.
                try:
                    tmin, tmax = float(theta_scan_range_deg[0]), float(theta_scan_range_deg[1])
                except Exception:
                    tmin, tmax = 0.0, 90.0
                theta_saved = _plot_system_polar_vs_theta_at_phis(
                    sub, substrate=substrate, channels=chan_list, outdir=sys_theta_dir,
                    phi_targets_deg=[float(pv) for pv in theta_scan_phis_deg],
                    theta_min_deg=tmin, theta_max_deg=tmax, theta_points=int(theta_scan_points),
                    n_phi=n_phi, normalise=normalise_polar, dpi=dpi,
                    cmap=cmap_main,
                    omega_eV=omega_eV, gamma_eV=gamma_eV, gamma_CT_eV=gamma_CT_eV,
                    eps_para=eps_para, eps_perp=eps_perp,
                    source_mode="auto",
                    lattice_overlay=lattice_overlay,
                    lattice_overlay_kind=lattice_overlay_kind,
                    lattice_overlay_alpha=lattice_overlay_alpha,
                    shared_polar_scale=shared_polar_scale,
                    show_substrate_reference=show_substrate_reference,
                    fixed_rmax=global_abs_rmax,
                )
                for k, pth in theta_saved.items():
                    saved[f"{mol_name}/{k}"] = pth
                if polar_grid_enabled:
                    for phv in [float(p) for p in theta_scan_phis_deg]:
                        pslug = _phi_slug(phv)
                        _save_polar_group_grids(
                            theta_saved,
                            polar_grid_group_specs,
                            key_template=f"polar_theta_phi{pslug}_{{ch}}",
                            outdir=sys_theta_dir,
                            filename_template=f"shg_polar_theta_scan_phi{pslug}_{{group}}.png",
                            title_template=f"θ-scan {{group}} (φ={phv:.0f}°)",
                            saved=saved,
                            saved_key_template=f"{mol_name}/polar_theta_phi{pslug}_{{group}}",
                            dpi=dpi,
                        )
                _pstep(f"{mol_name}: theta")
            else:
                # Per-system non-theta polar family.
                pol_saved = _plot_system_polar_per_channel(
                    sub, substrate=substrate, channels=chan_list, outdir=sys_polar_dir,
                    n_phi=n_phi, normalise=normalise_polar, dpi=dpi,
                    cmap=cmap_main,
                    lattice_overlay=lattice_overlay,
                    lattice_overlay_kind=lattice_overlay_kind,
                    lattice_overlay_alpha=lattice_overlay_alpha,
                    shared_polar_scale=shared_polar_scale,
                    show_substrate_reference=show_substrate_reference,
                    fixed_rmax=global_abs_rmax,
                )
                for k, pth in pol_saved.items():
                    saved[f"{mol_name}/{k}"] = pth
                if polar_grid_enabled:
                    _save_polar_group_grids(
                        pol_saved,
                        polar_grid_group_specs,
                        key_template="polar_{ch}",
                        outdir=sys_polar_dir,
                        filename_template="shg_polar_{group}.png",
                        title_template="Polar {group}",
                        saved=saved,
                        saved_key_template=f"{mol_name}/polar_{{group}}",
                        dpi=dpi,
                    )
                _pstep(f"{mol_name}: polar")

            # Optional global orientational average (per-system).
            if orientation_average_plot:
                for ch in chan_list:
                    avg = _plot_system_orientation_average(
                        sub, channels=[ch],
                        outpath=sys_orient_dir / f"shg_polar_orientation_average_{ch}.png",
                        n_phi=n_phi, normalise=normalise_polar, dpi=dpi,
                        method=orientation_average_method,
                        substrate=substrate,
                        omega_eV=omega_eV, gamma_eV=gamma_eV, gamma_CT_eV=gamma_CT_eV,
                        eps_para=eps_para, eps_perp=eps_perp,
                        twist_deg=twist_ref,
                        n_samples=orientation_average_samples,
                        rng_seed=orientation_average_rng_seed,
                        theta_max_deg=orientation_average_theta_max_deg,
                        lattice_overlay=lattice_overlay,
                        lattice_overlay_kind=lattice_overlay_kind,
                        lattice_overlay_alpha=lattice_overlay_alpha,
                    )
                    if avg is not None:
                        saved[f"{mol_name}/polar_orientation_average_{ch}"] = avg
                    _pstep(f"{mol_name}: orient {ch}")

            # Optional twist-colored polar maps (per-system).
            if twist_polar_plot and has_twist:
                tw_saved = _plot_system_polar_vs_twist(
                    sub_all, substrate=substrate, channels=chan_list, outdir=sys_twist_dir,
                    n_phi=n_phi, normalise=normalise_polar, dpi=dpi,
                    cmap=cmap_main,
                    lattice_overlay=lattice_overlay,
                    lattice_overlay_kind=lattice_overlay_kind,
                    lattice_overlay_alpha=lattice_overlay_alpha,
                    shared_polar_scale=shared_polar_scale,
                    show_substrate_reference=show_substrate_reference,
                    fixed_rmax=global_abs_rmax,
                )
                for k, pth in tw_saved.items():
                    saved[f"{mol_name}/{k}"] = pth
                if polar_grid_enabled:
                    _save_polar_group_grids(
                        tw_saved,
                        polar_grid_group_specs,
                        key_template="polar_twist_{ch}",
                        outdir=sys_twist_dir,
                        filename_template="shg_polar_twist_{group}.png",
                        title_template="Twist-colored polar {group}",
                        saved=saved,
                        saved_key_template=f"{mol_name}/polar_twist_{{group}}",
                        dpi=dpi,
                    )
                _pstep(f"{mol_name}: twist polar")

            # Per-system twist scan diagnostic (vs twist angle).
            if has_twist and hasattr(substrate, "twist_angles") and hasattr(substrate, "_effective_at"):
                for ch in twist_chan_list:
                    if len(twist_chan_list) == 1:
                        fname = sys_twist_dir / f"{prefix}shg_twist.png"
                        key = "twist"
                    else:
                        fname = sys_twist_dir / f"{prefix}shg_twist_{ch}.png"
                        key = f"twist_{ch}"
                    try:
                        theta_nom = None
                        if "theta" in sub_all.columns and sub_all["theta"].notna().any():
                            theta_nom = _theta_plot_from_internal(float(sub_all["theta"].dropna().mode().iloc[0]))
                        fig = plot_twist_scan(
                            sub_all, substrate, channel=ch,
                            show_layers=show_layers, theta_deg=theta_nom,
                            title=(f"{mol_name} — SHG vs. twist angle ({ch})"
                                   + (f"  [ref θ={theta_nom:.0f}°]" if theta_nom is not None else "")),
                        )
                        _savefig(fig, fname, dpi=dpi)
                        saved[f"{mol_name}/{key}"] = fname
                        _pstep(f"{mol_name}: twist {ch}")
                    except Exception as e:
                        warnings.warn(f"twist scan ({mol_name}, {ch}): {e}")
                        _pstep(f"{mol_name}: twist {ch} warn")
    else:
        # Aggregate-only mode: no per-system folders.
        cols_to_save = [c for c in df_plot.columns if c != "chi2_eff"]
        agg_csv = summaries_root / "chi2_summary_aggregated.csv"
        df_plot[cols_to_save].to_csv(agg_csv, index=False)
        saved["summary_aggregated"] = agg_csv
        _pstep("aggregated: summary")

        if aggregate_theta_mode:
            # Aggregated theta-scan outputs in outdir.
            try:
                tmin, tmax = float(theta_scan_range_deg[0]), float(theta_scan_range_deg[1])
            except Exception:
                tmin, tmax = 0.0, 90.0
            theta_saved = _plot_system_polar_vs_theta_at_phis(
                df_plot, substrate=substrate, channels=chan_list, outdir=theta_root,
                phi_targets_deg=[float(pv) for pv in theta_scan_phis_deg],
                theta_min_deg=tmin, theta_max_deg=tmax, theta_points=int(theta_scan_points),
                n_phi=n_phi, normalise=normalise_polar, dpi=dpi,
                cmap=cmap_main,
                omega_eV=omega_eV, gamma_eV=gamma_eV, gamma_CT_eV=gamma_CT_eV,
                eps_para=eps_para, eps_perp=eps_perp,
                source_mode="auto",
                lattice_overlay=lattice_overlay,
                lattice_overlay_kind=lattice_overlay_kind,
                lattice_overlay_alpha=lattice_overlay_alpha,
                shared_polar_scale=shared_polar_scale,
                show_substrate_reference=show_substrate_reference,
                fixed_rmax=global_abs_rmax,
            )
            for k, pth in theta_saved.items():
                saved[k] = pth
            if polar_grid_enabled:
                for phv in [float(p) for p in theta_scan_phis_deg]:
                    pslug = _phi_slug(phv)
                    _save_polar_group_grids(
                        theta_saved,
                        polar_grid_group_specs,
                        key_template=f"polar_theta_phi{pslug}_{{ch}}",
                        outdir=theta_root,
                        filename_template=f"shg_polar_theta_scan_phi{pslug}_{{group}}.png",
                        title_template=f"Aggregated θ-scan {{group}} (φ={phv:.0f}°)",
                        saved=saved,
                        saved_key_template=f"polar_theta_phi{pslug}_{{group}}",
                        dpi=dpi,
                    )
            _pstep("aggregated: theta")
        else:
            # Aggregated non-theta channel polar plots in outdir.
            if aggregate_raw_polar_allowed:
                pol_saved = _plot_system_polar_per_channel(
                    df_plot, substrate=substrate, channels=chan_list, outdir=polar_root,
                    n_phi=n_phi, normalise=normalise_polar, dpi=dpi,
                    cmap=cmap_main,
                    lattice_overlay=lattice_overlay,
                    lattice_overlay_kind=lattice_overlay_kind,
                    lattice_overlay_alpha=lattice_overlay_alpha,
                    shared_polar_scale=shared_polar_scale,
                    show_substrate_reference=show_substrate_reference,
                    fixed_rmax=global_abs_rmax,
                )
                for k, pth in pol_saved.items():
                    saved[k] = pth
                if polar_grid_enabled:
                    _save_polar_group_grids(
                        pol_saved,
                        polar_grid_group_specs,
                        key_template="polar_{ch}",
                        outdir=polar_root,
                        filename_template="shg_polar_{group}.png",
                        title_template="Aggregated polar {group}",
                        saved=saved,
                        saved_key_template="polar_{group}",
                        dpi=dpi,
                    )
                _pstep("aggregated: polar")
            else:
                _pstep("aggregated: polar skipped")

        # Aggregated violin distributions by channel pair.
        vpath = _plot_system_violin_grid(
            df_plot, channels=chan_list, outpath=violin_root / "shg_violin_grid.png",
            log_scale=bool(log_violin), dpi=dpi, cmap=cmap_main, mu_cmap=cmap_dipole,
            mu_group_tol_pct=float(violin_mu_group_tol_pct),
            marker_size_dpi=float(violin_marker_size_dpi),
        )
        if vpath is not None:
            saved["violin_grid"] = vpath
        _pstep("aggregated: violin")

        # Optional orientational-average polars (aggregate).
        if orientation_average_plot:
            for ch in chan_list:
                avg = _plot_system_orientation_average(
                    df_plot, channels=[ch],
                    outpath=orient_avg_root / f"shg_polar_orientation_average_{ch}.png",
                    n_phi=n_phi, normalise=normalise_polar, dpi=dpi,
                    method=orientation_average_method,
                    substrate=substrate,
                    omega_eV=omega_eV, gamma_eV=gamma_eV, gamma_CT_eV=gamma_CT_eV,
                    eps_para=eps_para, eps_perp=eps_perp,
                    twist_deg=twist_ref,
                    n_samples=orientation_average_samples,
                    rng_seed=orientation_average_rng_seed,
                    theta_max_deg=orientation_average_theta_max_deg,
                    lattice_overlay=lattice_overlay,
                    lattice_overlay_kind=lattice_overlay_kind,
                    lattice_overlay_alpha=lattice_overlay_alpha,
                )
                if avg is not None:
                    saved[f"polar_orientation_average_{ch}"] = avg
                _pstep(f"aggregated: orient {ch}")

        # Optional twist-colored polar maps (aggregate).
        if twist_polar_plot and has_twist:
            tw_saved = _plot_system_polar_vs_twist(
                df_all, substrate=substrate, channels=chan_list, outdir=twist_root,
                n_phi=n_phi, normalise=normalise_polar, dpi=dpi,
                cmap=cmap_main,
                lattice_overlay=lattice_overlay,
                lattice_overlay_kind=lattice_overlay_kind,
                lattice_overlay_alpha=lattice_overlay_alpha,
                shared_polar_scale=shared_polar_scale,
                show_substrate_reference=show_substrate_reference,
                fixed_rmax=global_abs_rmax,
            )
            for k, pth in tw_saved.items():
                saved[k] = pth
            if polar_grid_enabled:
                _save_polar_group_grids(
                    tw_saved,
                    polar_grid_group_specs,
                    key_template="polar_twist_{ch}",
                    outdir=twist_root,
                    filename_template="shg_polar_twist_{group}.png",
                    title_template="Aggregated twist-colored polar {group}",
                    saved=saved,
                    saved_key_template="polar_twist_{group}",
                    dpi=dpi,
                )
            _pstep("aggregated: twist polar")

        # Aggregate twist diagnostics.
        if has_twist and hasattr(substrate, "twist_angles") and hasattr(substrate, "_effective_at"):
            for ch in twist_chan_list:
                if len(twist_chan_list) == 1:
                    fname = twist_root / f"{prefix}shg_twist.png"
                    key = "twist"
                else:
                    fname = twist_root / f"{prefix}shg_twist_{ch}.png"
                    key = f"twist_{ch}"
                try:
                    theta_nom = None
                    if "theta" in df_all.columns and df_all["theta"].notna().any():
                        theta_nom = _theta_plot_from_internal(float(df_all["theta"].dropna().mode().iloc[0]))
                    fig = plot_twist_scan(
                        df_all, substrate, channel=ch,
                        show_layers=show_layers, theta_deg=theta_nom,
                        title=(f"Aggregated SHG vs. twist angle ({ch})"
                               + (f"  [ref θ={theta_nom:.0f}°]" if theta_nom is not None else "")),
                    )
                    _savefig(fig, fname, dpi=dpi)
                    saved[key] = fname
                    _pstep(f"aggregated: twist {ch}")
                except Exception as e:
                    warnings.warn(f"aggregated twist scan ({ch}): {e}")
                    _pstep(f"aggregated: twist {ch} warn")

    # 5) Optional cross-system dipole-aligned scans at fixed theta values.
    if dipole_scan_plot:
        try:
            dipole_scans_root.mkdir(parents=True, exist_ok=True)
            dsave = _plot_dipole_scan_across_systems(
                df_plot, substrate=substrate, channels=chan_list,
                theta_targets_deg=[float(t) for t in dipole_scan_theta_deg],
                outdir=dipole_scans_root, n_phi=n_phi, normalise=normalise_polar, dpi=dpi,
                shared_polar_scale=shared_polar_scale,
                lattice_overlay=lattice_overlay,
                lattice_overlay_kind=lattice_overlay_kind,
                lattice_overlay_alpha=lattice_overlay_alpha,
                cmap=cmap_dipole,
                show_substrate_reference=show_substrate_reference,
                fixed_rmax=global_abs_rmax,
            )
            for k, pth in dsave.items():
                saved[k] = pth
            _pstep("dipole scans")
        except Exception as e:
            warnings.warn(f"dipole_scan_plot failed: {e}")
            _pstep("dipole scans warn")

    # 6) Optional SHG-max scatter diagnostics.
    if dipole_scatter_plot:
        try:
            scatter_root.mkdir(parents=True, exist_ok=True)
            ssave = _plot_max_shg_scatter(
                df_plot, channels=chan_list, outdir=scatter_root, dpi=dpi, cmap=cmap_dipole
            )
            for k, pth in ssave.items():
                saved[k] = pth
            _pstep("scatter")
        except Exception as e:
            warnings.warn(f"dipole_scatter_plot failed: {e}")
            _pstep("scatter warn")

    if ppbar is not None:
        try:
            ppbar.close()
        except Exception:
            pass
    return saved
