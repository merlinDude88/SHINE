"""Generic channel-resolved SHG-vs-tilt plotting utilities."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


DEFAULT_CHANNELS = ("pp", "ps", "sp", "ss", "pz", "sz", "zp", "zs", "zz")
CHANNEL_COLORS = {
    "pp": "#0057ff",
    "ps": "#008b5a",
    "sp": "#00a9d6",
    "ss": "#d7191c",
    "pz": "#7b2cbf",
    "sz": "#b0008e",
    "zp": "#ff7f0e",
    "zs": "#111827",
    "zz": "#8c564b",
}
CHANNEL_STYLES = {
    "pp": "-",
    "ps": "-",
    "sp": "--",
    "ss": "--",
    "pz": "-",
    "sz": "--",
    "zp": "-",
    "zs": "--",
    "zz": "-.",
}


def _require_mpl():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - exercised only without mpl
        raise ImportError("matplotlib is required for channel-tilt plots") from exc
    return plt


def _tilt_from_frame(df: pd.DataFrame, theta_is_polar: bool = True) -> pd.Series:
    for col in ("tilt_angle_deg", "tilt_deg", "synthetic_tilt_deg"):
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce")
    if "theta" in df.columns:
        theta = pd.to_numeric(df["theta"], errors="coerce")
        return 90.0 - theta if theta_is_polar else theta
    raise ValueError(
        "Cannot infer tilt angle: expected one of tilt_angle_deg, tilt_deg, "
        "synthetic_tilt_deg, or theta."
    )


def load_channel_summary(
    summary_csvs: Iterable[str | Path],
    channels: Iterable[str] = DEFAULT_CHANNELS,
    theta_is_polar: bool = True,
) -> pd.DataFrame:
    """Load one or more ``chi2_summary.csv`` files into tidy channel rows."""
    rows = []
    channels_norm = [str(ch).lower() for ch in channels]
    for csv_path in summary_csvs:
        path = Path(csv_path)
        df = pd.read_csv(path)
        tilt = _tilt_from_frame(df, theta_is_polar=theta_is_polar)
        mol_ids = df["mol_id"].astype(str) if "mol_id" in df.columns else pd.Series(path.parent.name, index=df.index)
        source = path.parent.name
        for ch in channels_norm:
            col = f"I_{ch}"
            if col not in df.columns:
                continue
            vals = pd.to_numeric(df[col], errors="coerce")
            for mol_id, t, value in zip(mol_ids, tilt, vals):
                rows.append(
                    {
                        "source": source,
                        "mol_id": str(mol_id),
                        "tilt_angle_deg": float(t) if pd.notna(t) else np.nan,
                        "channel": ch,
                        "intensity": float(value) if pd.notna(value) else np.nan,
                    }
                )
    tidy = pd.DataFrame(rows)
    if tidy.empty:
        return tidy
    return tidy.dropna(subset=["tilt_angle_deg", "intensity"])


def channel_max_by_tilt(tidy: pd.DataFrame) -> pd.DataFrame:
    """Maximize each channel over available rows at the same tilt."""
    if tidy.empty:
        return tidy.copy()
    group_cols = ["source", "mol_id", "tilt_angle_deg", "channel"]
    return (
        tidy.groupby(group_cols, as_index=False, sort=True)["intensity"]
        .max()
        .rename(columns={"intensity": "max_shg"})
    )


def _interpolate_curve(x: np.ndarray, y: np.ndarray, points: int, method: str) -> tuple[np.ndarray, np.ndarray]:
    if method == "none" or len(x) < 2:
        return x, y
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    x_new = np.linspace(float(x.min()), float(x.max()), int(points))
    if method == "cubic" and len(x) >= 4:
        try:
            from scipy.interpolate import CubicSpline

            return x_new, CubicSpline(x, y)(x_new)
        except Exception:
            pass
    return x_new, np.interp(x_new, x, y)


def plot_channel_max_vs_tilt(
    summary: pd.DataFrame,
    outdir: str | Path,
    channels: Iterable[str] = DEFAULT_CHANNELS,
    interpolate: str = "none",
    interpolation_points: int = 181,
    title: Optional[str] = None,
    dpi: int = 200,
) -> list[Path]:
    """Write one channel-resolved max-SHG-vs-tilt plot per molecule/source."""
    plt = _require_mpl()
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    if summary.empty:
        return paths

    channels_norm = [str(ch).lower() for ch in channels]
    for (source, mol_id), sub in summary.groupby(["source", "mol_id"], sort=False):
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        for ch in channels_norm:
            ss = sub[sub["channel"] == ch].sort_values("tilt_angle_deg")
            if ss.empty:
                continue
            x = ss["tilt_angle_deg"].to_numpy(float)
            y = ss["max_shg"].to_numpy(float)
            xx, yy = _interpolate_curve(x, y, interpolation_points, interpolate)
            ax.plot(
                xx,
                yy,
                color=CHANNEL_COLORS.get(ch, None),
                ls=CHANNEL_STYLES.get(ch, "-"),
                lw=2.4,
                alpha=0.88,
                label=ch,
            )
        ax.set_xlabel("tilt angle theta (deg)")
        ax.set_ylabel("max SHG intensity (a.u.)")
        ax.set_title(title or f"{mol_id} ({source})")
        ax.legend(frameon=False, ncol=min(5, max(1, len(channels_norm))))
        ax.grid(False)
        path = out / f"{source}_{mol_id}_channel_max_shg_vs_tilt.png"
        path = path.with_name(path.name.replace("/", "_").replace(" ", "_"))
        fig.savefig(path, dpi=int(dpi), bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def run_channel_tilt_plot(
    summary_csvs: Iterable[str | Path],
    outdir: str | Path = "channel_tilt_analysis",
    channels: Iterable[str] = DEFAULT_CHANNELS,
    theta_is_polar: bool = True,
    interpolate: str = "none",
    interpolation_points: int = 181,
    title: Optional[str] = None,
    make_plots: bool = True,
    dpi: int = 200,
) -> dict[str, object]:
    """Create tidy channel-max CSVs and optional plots from summary CSVs."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    tidy = load_channel_summary(summary_csvs, channels=channels, theta_is_polar=theta_is_polar)
    max_df = channel_max_by_tilt(tidy)
    tidy_path = out / "channel_tilt_long.csv"
    max_path = out / "channel_max_shg_vs_tilt.csv"
    tidy.to_csv(tidy_path, index=False)
    max_df.to_csv(max_path, index=False)
    plot_paths: list[Path] = []
    if make_plots:
        plot_paths = plot_channel_max_vs_tilt(
            max_df,
            out,
            channels=channels,
            interpolate=interpolate,
            interpolation_points=interpolation_points,
            title=title,
            dpi=dpi,
        )
    return {"long_csv": tidy_path, "max_csv": max_path, "plots": plot_paths}


def run_channel_tilt_from_config(
    cfgs: Iterable[dict],
    labels: Optional[Iterable[str]] = None,
    outdir: str | Path = "channel_tilt_analysis",
    channels: Iterable[str] = DEFAULT_CHANNELS,
    n_phi: Optional[int] = None,
    interpolate: str = "none",
    interpolation_points: int = 181,
    title: Optional[str] = None,
    make_plots: bool = True,
    dpi: int = 200,
) -> dict[str, object]:
    """Rerun chi2 config(s) and plot true azimuthal channel maxima vs tilt."""
    from ..chi2.chi2_model import run as run_chi2_model
    from .sensitivity import channel_max_from_df_eff

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    cfg_list = list(cfgs)
    if labels is None:
        names = [f"run_{idx + 1}" for idx in range(len(cfg_list))]
    else:
        names = [str(v) for v in labels]
        if len(names) != len(cfg_list):
            raise ValueError("--labels must contain the same number of entries as config files")

    frames = []
    run_dirs = []
    for cfg, label in zip(cfg_list, names):
        run_cfg = copy.deepcopy(cfg)
        c2 = run_cfg.setdefault("chi2", {})
        run_dir = out / "runs" / label
        run_dirs.append(run_dir)
        c2["outdir"] = str(run_dir)
        c2["save_database"] = False
        c2["progress"] = False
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
        n_phi_eff = int(n_phi if n_phi is not None else c2.get("n_phi", 360))
        result = run_chi2_model(run_cfg)
        df = channel_max_from_df_eff(
            result["df_eff"],
            channels=channels,
            n_phi=n_phi_eff,
        )
        df.insert(0, "source", label)
        frames.append(df)

    max_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    max_path = out / "channel_max_shg_vs_tilt.csv"
    max_df.to_csv(max_path, index=False)
    plot_paths: list[Path] = []
    if make_plots:
        plot_paths = plot_channel_max_vs_tilt(
            max_df,
            out,
            channels=channels,
            interpolate=interpolate,
            interpolation_points=interpolation_points,
            title=title,
            dpi=dpi,
        )
    return {"max_csv": max_path, "plots": plot_paths, "run_dirs": run_dirs}
