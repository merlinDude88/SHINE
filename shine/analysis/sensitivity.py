"""Substrate tensor scaling/sensitivity utilities for chi2 workflows."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from ..chi2.chi2_model import run as run_chi2_model
from ..chi2.shg_pattern import _azimuthal_intensity_with_sign, _ep_es


DEFAULT_CHANNELS = ("pp", "ps", "sp", "ss", "pz", "sz", "zp", "zs", "zz")


def _require_mpl():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - exercised only without mpl
        raise ImportError("matplotlib is required for sensitivity plots") from exc
    return plt


def scale_substrate_components(substrate_cfg: dict, factor: float) -> dict:
    """Return a copy with every numeric ``chi2_*``/``chi3_*`` value scaled."""
    scaled = copy.deepcopy(substrate_cfg or {})

    def visit(obj):
        if isinstance(obj, dict):
            for key, value in list(obj.items()):
                if isinstance(value, (dict, list, tuple)):
                    obj[key] = visit(value)
                elif (
                    isinstance(value, (int, float))
                    and (str(key).startswith("chi2_") or str(key).startswith("chi3_"))
                ):
                    obj[key] = float(value) * float(factor)
            return obj
        if isinstance(obj, list):
            return [visit(item) for item in obj]
        if isinstance(obj, tuple):
            return tuple(visit(item) for item in obj)
        return obj

    return visit(scaled)


def scale_substrate_tensors(substrate_cfg: dict, factor: float) -> dict:
    """Return a copy that scales the *resolved* substrate chi2 and chi3 tensors.

    v3.6 (C9): unlike :func:`scale_substrate_components`, this also scales
    preset components that are not written in the YAML and external
    (Wannier90) tensors, via ``tensor_scale_chi2``/``tensor_scale_chi3``.
    """
    scaled = copy.deepcopy(substrate_cfg or {})
    for key in ("tensor_scale_chi2", "tensor_scale_chi3"):
        scaled[key] = float(scaled.get(key, 1.0)) * float(factor)
    return scaled


def _tilt_from_row(row: pd.Series) -> float:
    for col in ("tilt_angle_deg", "tilt_deg", "synthetic_tilt_deg"):
        if col in row and pd.notna(row[col]):
            return float(row[col])
    if "theta" in row and pd.notna(row["theta"]):
        return 90.0 - float(row["theta"])
    return float("nan")


def _config_for_factor(base_cfg: dict, factor: float, outdir: Path, disable_plots: bool) -> dict:
    cfg = copy.deepcopy(base_cfg)
    c2 = cfg.setdefault("chi2", {})
    c2["outdir"] = str(outdir)
    c2["save_database"] = False
    c2["progress"] = False
    if disable_plots:
        for key in (
            "orientation_average_plot",
            "twist_polar_plot",
            "theta_scan_plot",
            "plot_scan_per_system",
            "polar_grid_plot",
            "dipole_scan_plot",
            "dipole_scatter_plot",
        ):
            c2[key] = False
        c2["twist_channel"] = []
    c2["substrate"] = scale_substrate_tensors(c2.get("substrate", {}), factor)
    return cfg


def channel_max_from_df_eff(
    df_eff: pd.DataFrame,
    channels: Iterable[str] = DEFAULT_CHANNELS,
    n_phi: int = 360,
) -> pd.DataFrame:
    """Maximize SHG over azimuth for each channel and available row."""
    rows = []
    channels_norm = [str(ch).strip().lower() for ch in channels if str(ch).strip()]
    for _, row in df_eff.iterrows():
        chi2_eff = row.get("chi2_eff", None)
        if not isinstance(chi2_eff, np.ndarray):
            continue
        mol_id = str(row.get("mol_id", row.get("system_id", "system")))
        tilt = _tilt_from_row(row)
        for ch in channels_norm:
            e_pump, e_probe = _ep_es(ch)
            _, intensity, _ = _azimuthal_intensity_with_sign(
                chi2_eff,
                e_pump,
                e_probe,
                n_points=int(n_phi),
            )
            rows.append(
                {
                    "mol_id": mol_id,
                    "tilt_angle_deg": tilt,
                    "channel": ch,
                    "max_shg": float(np.nanmax(intensity)) if len(intensity) else math.nan,
                }
            )
    return pd.DataFrame(rows)


def _summarise_channel_max(channel_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if channel_df.empty:
        return channel_df.copy(), channel_df.copy()
    by_tilt = (
        channel_df.groupby(["scale_factor", "mol_id", "tilt_angle_deg"], as_index=False, sort=True)["max_shg"]
        .max()
        .rename(columns={"max_shg": "max_over_channels"})
    )
    endpoints = []
    for (factor, mol_id), sub in by_tilt.groupby(["scale_factor", "mol_id"], sort=False):
        if sub.empty:
            continue
        zero = sub.iloc[(sub["tilt_angle_deg"].abs()).to_numpy().argmin()]
        pos = sub.iloc[(sub["tilt_angle_deg"] - 90.0).abs().to_numpy().argmin()]
        neg = sub.iloc[(sub["tilt_angle_deg"] + 90.0).abs().to_numpy().argmin()]
        i0 = float(zero["max_over_channels"])
        endpoints.append(
            {
                "scale_factor": float(factor),
                "mol_id": mol_id,
                "I_0deg": i0,
                "I_plus90deg": float(pos["max_over_channels"]),
                "I_minus90deg": float(neg["max_over_channels"]),
                "ratio_plus90_over_0": float(pos["max_over_channels"]) / i0 if i0 else math.nan,
                "ratio_minus90_over_0": float(neg["max_over_channels"]) / i0 if i0 else math.nan,
            }
        )
    return by_tilt, pd.DataFrame(endpoints)


def plot_sensitivity_max_vs_tilt(
    by_tilt: pd.DataFrame,
    outpath: str | Path,
    dpi: int = 200,
) -> Optional[Path]:
    """Plot max-over-channel SHG vs tilt, colored by substrate scale factor."""
    if by_tilt.empty:
        return None
    plt = _require_mpl()
    mol_ids = list(by_tilt["mol_id"].drop_duplicates())
    n = max(1, len(mol_ids))
    fig, axes = plt.subplots(n, 1, figsize=(7.5, 3.3 * n), sharex=True, squeeze=False)
    factors = sorted(float(v) for v in by_tilt["scale_factor"].drop_duplicates())
    cmap = plt.get_cmap("turbo")
    norm = plt.Normalize(min(factors), max(factors)) if len(factors) > 1 else plt.Normalize(0, 1)
    for ax, mol_id in zip(axes[:, 0], mol_ids):
        sub_m = by_tilt[by_tilt["mol_id"] == mol_id]
        for factor in factors:
            sub = sub_m[sub_m["scale_factor"] == factor].sort_values("tilt_angle_deg")
            if sub.empty:
                continue
            lw = 3.0 if abs(float(factor) - 1.0) < 1.0e-12 else 1.8
            alpha = 1.0 if abs(float(factor) - 1.0) < 1.0e-12 else 0.75
            ax.plot(
                sub["tilt_angle_deg"],
                sub["max_over_channels"],
                color=cmap(norm(float(factor))),
                lw=lw,
                alpha=alpha,
            )
        ax.set_title(str(mol_id))
        ax.set_ylabel("max SHG intensity (a.u.)")
        ax.grid(False)
    axes[-1, 0].set_xlabel("tilt angle theta (deg)")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), pad=0.02)
    cbar.set_label("scaling factor of substrate chi2/chi3 components")
    out = Path(outpath)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=int(dpi), bbox_inches="tight")
    plt.close(fig)
    return out


def run_substrate_sensitivity(
    cfg: dict,
    outdir: str | Path = "substrate_sensitivity",
    factors: Iterable[float] = (0.5, 1.0, 2.0),
    channels: Optional[Iterable[str]] = None,
    n_phi: Optional[int] = None,
    disable_pipeline_plots: bool = True,
    make_plot: bool = True,
    dpi: int = 200,
) -> dict[str, object]:
    """Run repeated chi2 calculations with scaled substrate tensor amplitudes."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    c2 = cfg.get("chi2", {})
    channels_eff = tuple(channels or c2.get("channels", DEFAULT_CHANNELS))
    n_phi_eff = int(n_phi if n_phi is not None else c2.get("n_phi", 360))

    all_channel_rows = []
    run_dirs = []
    for factor in factors:
        run_dir = out / "runs" / f"scale_{float(factor):g}x"
        run_dirs.append(run_dir)
        run_cfg = _config_for_factor(
            cfg,
            float(factor),
            run_dir,
            disable_plots=disable_pipeline_plots,
        )
        result = run_chi2_model(run_cfg)
        channel_df = channel_max_from_df_eff(
            result["df_eff"],
            channels=channels_eff,
            n_phi=n_phi_eff,
        )
        channel_df.insert(0, "scale_factor", float(factor))
        all_channel_rows.append(channel_df)

    channel_long = pd.concat(all_channel_rows, ignore_index=True) if all_channel_rows else pd.DataFrame()
    by_tilt, endpoints = _summarise_channel_max(channel_long)

    channel_csv = out / "sensitivity_channel_max_by_tilt.csv"
    by_tilt_csv = out / "sensitivity_max_over_channels_vs_tilt.csv"
    endpoints_csv = out / "sensitivity_endpoint_summary.csv"
    channel_long.to_csv(channel_csv, index=False)
    by_tilt.to_csv(by_tilt_csv, index=False)
    endpoints.to_csv(endpoints_csv, index=False)

    plot_path = None
    if make_plot:
        plot_path = plot_sensitivity_max_vs_tilt(
            by_tilt,
            out / "sensitivity_max_over_channels_vs_tilt.png",
            dpi=dpi,
        )

    return {
        "channel_csv": channel_csv,
        "max_over_channels_csv": by_tilt_csv,
        "endpoint_csv": endpoints_csv,
        "plot": plot_path,
        "run_dirs": run_dirs,
    }
