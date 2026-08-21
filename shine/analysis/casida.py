"""Casida/TDDFT descriptor extraction utilities.

The routines here turn an Octopus ``static/`` + ``casida/`` calculation
folder into compact tables and optional diagnostic plots.  When the static
Kohn-Sham multipole matrix elements are present, the same excited-state
manifold is also reduced to state- and pair-resolved SOS participation
descriptors for the molecular beta reconstruction.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


DEFAULT_COMPOSITION_THRESHOLD = 0.10
DEFAULT_COMPONENTS = 5


def _require_mpl():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
    except Exception as exc:  # pragma: no cover - exercised only without mpl
        raise ImportError("matplotlib is required for Casida plots") from exc
    return plt, LinearSegmentedColormap


def _resolve_calc_folder(folder: str | Path) -> Path:
    root = Path(folder).expanduser()
    if (root / "casida").is_file():
        return root.parent
    if (root / "casida" / "casida").is_file():
        return root
    if root.name == "casida" and (root / "casida").is_file():
        return root.parent
    raise FileNotFoundError(
        f"Cannot find casida/casida under {root}. "
        "Pass the calculation folder, or the casida folder itself."
    )


def safe_slug(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text).strip())
    return slug.strip("._-") or "system"


def read_casida_table(folder: str | Path) -> pd.DataFrame:
    """Read Octopus ``casida/casida`` into a state descriptor table."""
    root = _resolve_calc_folder(folder)
    rows = []
    with (root / "casida" / "casida").open() as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 6:
                continue
            try:
                state = int(parts[0])
                energy, mx, my, mz, osc = [float(v) for v in parts[1:6]]
            except ValueError:
                continue
            rows.append((state, energy, mx, my, mz, osc))
    df = pd.DataFrame(
        rows,
        columns=["state", "energy_ev", "mu_x", "mu_y", "mu_z", "osc"],
    )
    if not df.empty:
        df["mu_mag"] = np.sqrt(df["mu_x"] ** 2 + df["mu_y"] ** 2 + df["mu_z"] ** 2)
    else:
        df["mu_mag"] = []
    return df


def printed_excitation_states(folder: str | Path) -> list[int]:
    """Return the state IDs for which ``casida_excitations/NNNNN`` exists."""
    root = _resolve_calc_folder(folder)
    exc_dir = root / "casida" / "casida_excitations"
    if not exc_dir.is_dir():
        return []
    states = []
    for item in sorted(exc_dir.glob("[0-9][0-9][0-9][0-9][0-9]")):
        try:
            states.append(int(item.name))
        except ValueError:
            pass
    return states


def read_excitation_composition(folder: str | Path, state: int) -> pd.DataFrame:
    """Read one Octopus Casida excitation-vector file."""
    root = _resolve_calc_folder(folder)
    path = root / "casida" / "casida_excitations" / f"{int(state):05d}"
    rows = []
    if not path.exists():
        return pd.DataFrame(columns=["occ", "virt", "spin", "coeff", "weight"])
    with path.open() as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if len(parts) < 4:
                continue
            try:
                occ = int(parts[0])
                virt = int(parts[1])
                spin = int(parts[2])
                coeff = float(parts[3])
            except ValueError:
                continue
            rows.append((occ, virt, spin, coeff, coeff * coeff))
    comp = pd.DataFrame(rows, columns=["occ", "virt", "spin", "coeff", "weight"])
    if comp.empty:
        return comp
    return comp.sort_values("weight", ascending=False).reset_index(drop=True)


def parse_eigenvalues(info_path: str | Path) -> dict[int, tuple[float, float]]:
    """Parse ``static/info`` eigenvalues as ``index -> (energy_ev, occ)``."""
    path = Path(info_path)
    evals: dict[int, tuple[float, float]] = {}
    if not path.exists():
        return evals
    in_block = False
    with path.open(errors="ignore") as handle:
        for line in handle:
            if "Eigenvalues [eV]" in line:
                in_block = True
                continue
            if in_block:
                parts = line.split()
                if len(parts) == 4:
                    try:
                        evals[int(parts[0])] = (float(parts[2]), float(parts[3]))
                    except ValueError:
                        pass
                elif evals:
                    break
    return evals


def infer_n_occ(folder: str | Path, states: Optional[Iterable[int]] = None) -> Optional[int]:
    """Infer HOMO index from ``static/info`` first, then excitation vectors."""
    root = _resolve_calc_folder(folder)
    evals = parse_eigenvalues(root / "static" / "info")
    occupied = [idx for idx, (_, occ) in evals.items() if occ > 0.5]
    if occupied:
        return max(occupied)
    occ_seen: list[int] = []
    for state in (states or printed_excitation_states(root)):
        comp = read_excitation_composition(root, int(state))
        if not comp.empty:
            occ_seen.extend(int(v) for v in comp["occ"].to_list())
    return max(occ_seen) if occ_seen else None


def occ_label(occ: int, n_occ: Optional[int]) -> str:
    if n_occ is None:
        return f"occ {occ}"
    if occ == n_occ:
        return "HOMO"
    if occ < n_occ:
        return f"HOMO-{n_occ - occ}"
    return f"occ {occ}"


def virt_label(virt: int, n_occ: Optional[int]) -> str:
    if n_occ is None:
        return f"virt {virt}"
    lumo = n_occ + 1
    if virt == lumo:
        return "LUMO"
    if virt > lumo:
        return f"LUMO+{virt - lumo}"
    return f"virt {virt}"


def transition_summary(
    comp: pd.DataFrame,
    n_occ: Optional[int],
    max_terms: int = DEFAULT_COMPONENTS,
    min_weight: float = DEFAULT_COMPOSITION_THRESHOLD,
) -> str:
    """Compact KS transition composition string."""
    if comp.empty or float(comp["weight"].sum()) <= 0.0:
        return "--"
    total = float(comp["weight"].sum())
    entries = []
    for _, row in comp.iterrows():
        frac = float(row["weight"]) / total
        if frac < float(min_weight):
            continue
        entries.append(
            f"{occ_label(int(row['occ']), n_occ)}->{virt_label(int(row['virt']), n_occ)} "
            f"({100.0 * frac:.0f}%)"
        )
        if len(entries) >= int(max_terms):
            break
    return ", ".join(entries) if entries else "--"


def _load_multipoles(static_dir: Path) -> np.ndarray:
    """Load Octopus spherical multipoles and convert to x/y/z dipole matrices."""
    scale = math.sqrt(4.0 * math.pi / 3.0)

    def read_matrix(path: Path) -> np.ndarray:
        rows = []
        with path.open() as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                rows.append([float(value) for value in stripped.split()])
        return np.array(rows, dtype=float)

    # Octopus OutputMEMultipoles=1 writes spherical components:
    # 1=(1,-1), 2=(1,0), 3=(1,1).  This is the local convention used by
    # the package SOS reconstruction.
    mx = scale * read_matrix(static_dir / "ks_me_multipoles.3")
    my = scale * read_matrix(static_dir / "ks_me_multipoles.1")
    mz = scale * read_matrix(static_dir / "ks_me_multipoles.2")
    return np.stack([mx, my, mz], axis=0)


def _build_corrected_c_tensor(
    folder: Path,
    state_ids: list[int],
    evals: dict[int, tuple[float, float]],
    n_occ: int,
    n_virt: int,
    energy_by_state: dict[int, float],
) -> tuple[np.ndarray, list[int]]:
    rows = []
    loaded = []
    exc_dir = folder / "casida" / "casida_excitations"
    for state_id in state_ids:
        path = exc_dir / f"{state_id:05d}"
        if not path.exists():
            continue
        omega = float(energy_by_state[state_id])
        c_state = np.zeros((n_occ, n_virt), dtype=float)
        has_amp = False
        with path.open() as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                parts = stripped.split()
                if len(parts) < 4:
                    continue
                try:
                    occ_0 = int(parts[0]) - 1
                    virt_0 = int(parts[1]) - n_occ - 1
                    coeff = float(parts[3])
                except ValueError:
                    continue
                if 0 <= occ_0 < n_occ and 0 <= virt_0 < n_virt:
                    occ_e = evals.get(occ_0 + 1, (0.0,))[0]
                    virt_e = evals.get(virt_0 + n_occ + 1, (0.0,))[0]
                    eps = float(virt_e) - float(occ_e)
                    if eps > 0.0 and omega > 0.0:
                        c_state[occ_0, virt_0] = coeff * math.sqrt(2.0 * eps / omega)
                        has_amp = True
        if has_amp:
            rows.append(c_state)
            loaded.append(int(state_id))
    if not rows:
        return np.zeros((0, n_occ, n_virt), dtype=float), []
    return np.stack(rows, axis=0), loaded


def compute_sos_participation(
    folder: str | Path,
    printed_df: pd.DataFrame,
    state_ids: list[int],
    system_id: str,
    omega_eV: float = 0.0,
    gamma_eV: float = 0.05,
) -> tuple[dict[int, float], dict[int, str], pd.DataFrame]:
    """Build pair-resolved approximate SOS participation descriptors.

    The pair term is the Frobenius norm of the coherent beta contribution
    associated with a state pair ``(I,J)`` divided by the quasi-static
    Orr-Ward denominator ``(E_I - 2 omega - i gamma)(E_J - omega - i gamma)``.
    Percentages are normalized by the sum of pair amplitudes inside the
    retained bright-state manifold.
    """
    root = _resolve_calc_folder(folder)
    static_dir = root / "static"
    required = [static_dir / "info"] + [static_dir / f"ks_me_multipoles.{i}" for i in (1, 2, 3)]
    if not all(path.exists() for path in required) or not state_ids:
        return {}, {}, pd.DataFrame()

    evals = parse_eigenvalues(static_dir / "info")
    occupied = [idx for idx, (_, occ) in evals.items() if occ > 0.5]
    if not occupied:
        return {}, {}, pd.DataFrame()
    n_occ = max(occupied)
    mu_full = _load_multipoles(static_dir)
    n_total = int(mu_full.shape[1])
    n_virt = n_total - n_occ
    if n_virt <= 0:
        return {}, {}, pd.DataFrame()

    rows_by_state = printed_df.set_index("state")
    energy_by_state = dict(zip(printed_df["state"].astype(int), printed_df["energy_ev"].astype(float)))
    c_sel, loaded = _build_corrected_c_tensor(
        root, state_ids, evals, n_occ, n_virt, energy_by_state
    )
    if not loaded:
        return {}, {}, pd.DataFrame()

    mu_ge = np.array(
        [
            [
                rows_by_state.loc[sid, "mu_x"],
                rows_by_state.loc[sid, "mu_y"],
                rows_by_state.loc[sid, "mu_z"],
            ]
            for sid in loaded
        ],
        dtype=float,
    )
    omega_arr = np.array([energy_by_state[sid] for sid in loaded], dtype=float)
    d_oo = mu_full[:, :n_occ, :n_occ]
    d_vv = mu_full[:, n_occ:, n_occ:]

    n_states = int(c_sel.shape[0])
    mu_bar = np.zeros((3, n_states, n_states), dtype=float)
    for comp in range(3):
        a_vv = np.einsum("nia,ab->nib", c_sel, d_vv[comp])
        mu_bar[comp] += np.einsum("nib,mib->nm", a_vv, c_sel)
        b_oo = np.einsum("nia,ij->nja", c_sel, d_oo[comp])
        mu_bar[comp] -= np.einsum("nja,mja->nm", b_oo, c_sel)

    denom = (omega_arr[:, None] - 2.0 * float(omega_eV) - 1j * float(gamma_eV)) * (
        omega_arr[None, :] - float(omega_eV) - 1j * float(gamma_eV)
    )

    pair_tensors: dict[tuple[int, int], np.ndarray] = {}
    for n_idx in range(n_states):
        for m_idx in range(n_states):
            term = np.einsum("i,j,k->ijk", mu_ge[n_idx], mu_bar[:, n_idx, m_idx], mu_ge[m_idx])
            term = term / denom[n_idx, m_idx]
            term = (term + term.transpose(0, 2, 1)) / 2.0
            pair_tensors[(n_idx, m_idx)] = term

    rows = []
    for n_idx, sid_i in enumerate(loaded):
        for m_idx in range(n_idx, n_states):
            sid_j = loaded[m_idx]
            term = pair_tensors[(n_idx, m_idx)].copy()
            if m_idx != n_idx:
                term += pair_tensors[(m_idx, n_idx)]
            amp = float(np.sqrt(np.real(np.vdot(term, term))))
            rows.append(
                {
                    "system_id": system_id,
                    "state_i": int(sid_i),
                    "state_j": int(sid_j),
                    "energy_i_ev": float(rows_by_state.loc[sid_i, "energy_ev"]),
                    "energy_j_ev": float(rows_by_state.loc[sid_j, "energy_ev"]),
                    "osc_i": float(rows_by_state.loc[sid_i, "osc"]),
                    "osc_j": float(rows_by_state.loc[sid_j, "osc"]),
                    "coherent_amp": amp,
                }
            )
    pair_df = pd.DataFrame(rows)
    total = float(pair_df["coherent_amp"].sum()) if not pair_df.empty else 0.0
    if total <= 1.0e-30:
        return {}, {}, pair_df
    pair_df["coherent_amp_pct"] = 100.0 * pair_df["coherent_amp"] / total

    state_pct = {sid: 0.0 for sid in loaded}
    partners = {sid: [] for sid in loaded}
    for _, row in pair_df.iterrows():
        pct = float(row["coherent_amp_pct"])
        sid_i = int(row["state_i"])
        sid_j = int(row["state_j"])
        if sid_i == sid_j:
            state_pct[sid_i] += pct
        else:
            state_pct[sid_i] += 0.5 * pct
            state_pct[sid_j] += 0.5 * pct
        label = f"S{sid_i}" if sid_i == sid_j else f"S{sid_i}<->S{sid_j}"
        partners[sid_i].append((pct, label))
        if sid_j != sid_i:
            partners[sid_j].append((pct, label))

    partner_text = {
        sid: ", ".join(f"{label} ({pct:.1f}%)" for pct, label in sorted(vals, reverse=True)[:3])
        for sid, vals in partners.items()
    }
    return state_pct, partner_text, pair_df


def gaussian_spectrum(
    energies: np.ndarray,
    strengths: np.ndarray,
    grid: np.ndarray,
    sigma_eV: float,
) -> np.ndarray:
    diff = grid[:, None] - energies[None, :]
    return np.sum(strengths[None, :] * np.exp(-0.5 * (diff / float(sigma_eV)) ** 2), axis=1)


def build_casida_descriptors(
    folders: Iterable[str | Path],
    labels: Optional[Iterable[str]] = None,
    top_n: int = 10,
    composition_threshold: float = DEFAULT_COMPOSITION_THRESHOLD,
    f_thresh: float = 1.0e-3,
    rank_by: str = "sos",
    omega_eV: float = 0.0,
    gamma_eV: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return all-state, summary, selected-state, and SOS-pair tables."""
    roots = [_resolve_calc_folder(path) for path in folders]
    if labels is None:
        names = [root.parent.name if root.name.startswith("tilt_") else root.name for root in roots]
    else:
        names = [str(v) for v in labels]
        if len(names) != len(roots):
            raise ValueError("--labels must contain the same number of entries as folders")

    all_states = []
    summary_rows = []
    selected_rows = []
    pair_tables = []

    for root, label in zip(roots, names):
        states_df = read_casida_table(root)
        printed = printed_excitation_states(root)
        printed_df = states_df[states_df["state"].isin(printed)].copy() if printed else states_df.copy()
        printed_df["system_id"] = label
        all_states.append(printed_df)

        bright = printed_df[printed_df["osc"] >= float(f_thresh)].copy()
        state_ids = sorted(bright["state"].astype(int).to_list())
        sos_scores, sos_partners, pair_df = compute_sos_participation(
            root,
            printed_df,
            state_ids,
            label,
            omega_eV=omega_eV,
            gamma_eV=gamma_eV,
        )
        if not pair_df.empty:
            pair_tables.append(pair_df)

        lowest_bright = bright.sort_values("energy_ev").head(1)
        summary_rows.append(
            {
                "system_id": label,
                "folder": str(root),
                "n_casida_rows": int(len(states_df)),
                "printed_states": int(len(printed)),
                "printed_range": f"1--{max(printed)}" if printed else "",
                "n_bright_states": int(len(bright)),
                "energy_min_ev": float(printed_df["energy_ev"].min()) if not printed_df.empty else math.nan,
                "energy_max_ev": float(printed_df["energy_ev"].max()) if not printed_df.empty else math.nan,
                "lowest_bright_ev": float(lowest_bright["energy_ev"].iloc[0])
                if not lowest_bright.empty
                else math.nan,
            }
        )

        if bright.empty:
            selected = printed_df.copy()
        else:
            selected = bright.copy()
        if rank_by == "sos" and sos_scores:
            selected["rank_score"] = selected["state"].map(sos_scores).fillna(0.0)
            if float(selected["rank_score"].sum()) <= 0.0:
                selected["rank_score"] = selected["osc"]
        elif rank_by == "mu_mag":
            selected["rank_score"] = selected["mu_mag"]
        elif rank_by == "osc_over_energy2":
            selected["rank_score"] = selected["osc"] / np.maximum(selected["energy_ev"], 1.0e-12) ** 2
        else:
            selected["rank_score"] = selected["osc"]
        selected = selected.sort_values("rank_score", ascending=False).head(int(top_n)).copy()

        n_occ = infer_n_occ(root, printed)
        for _, row in selected.iterrows():
            state = int(row["state"])
            comp = read_excitation_composition(root, state)
            selected_rows.append(
                {
                    "system_id": label,
                    "state": state,
                    "energy_ev": float(row["energy_ev"]),
                    "osc": float(row["osc"]),
                    "mu_x": float(row["mu_x"]),
                    "mu_y": float(row["mu_y"]),
                    "mu_z": float(row["mu_z"]),
                    "mu_mag": float(row["mu_mag"]),
                    "rank_score": float(row["rank_score"]),
                    "sos_state_pct": float(sos_scores.get(state, 0.0)),
                    "dominant_sos_pairs": sos_partners.get(state, "--"),
                    "ks_composition": transition_summary(
                        comp,
                        n_occ,
                        max_terms=DEFAULT_COMPONENTS,
                        min_weight=composition_threshold,
                    ),
                }
            )

    states = pd.concat(all_states, ignore_index=True) if all_states else pd.DataFrame()
    summary = pd.DataFrame(summary_rows)
    selected = pd.DataFrame(selected_rows)
    pairs = pd.concat(pair_tables, ignore_index=True) if pair_tables else pd.DataFrame()
    return states, summary, selected, pairs


def plot_absorption_spectra(
    states: pd.DataFrame,
    outpath: str | Path,
    sigma_eV: float = 0.10,
    x_min: float = 0.0,
    x_max: Optional[float] = None,
    dpi: int = 200,
) -> Path:
    """Plot oscillator-strength-broadened Casida absorption traces."""
    plt, _ = _require_mpl()
    out = Path(outpath)
    out.parent.mkdir(parents=True, exist_ok=True)
    if states.empty:
        raise ValueError("No Casida states available for absorption plot")
    emax = float(states["energy_ev"].max()) if x_max is None else float(x_max)
    grid = np.linspace(float(x_min), max(emax + 0.25, float(x_min) + 0.1), 2200)
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for system_id, sub in states.groupby("system_id", sort=False):
        y = gaussian_spectrum(
            sub["energy_ev"].to_numpy(float),
            sub["osc"].to_numpy(float),
            grid,
            sigma_eV,
        )
        ax.plot(grid, y, lw=2.4, label=str(system_id))
    ax.set_xlabel("excitation energy (eV)")
    ax.set_ylabel("absorption (a.u.)")
    ax.set_xlim(float(x_min), float(grid.max()))
    ax.legend(frameon=False)
    fig.savefig(out, dpi=int(dpi), bbox_inches="tight")
    plt.close(fig)
    return out


def plot_sos_pair_heatmaps(
    pair_terms: pd.DataFrame,
    outdir: str | Path,
    dpi: int = 200,
    sigma_eV: float = 0.08,
) -> list[Path]:
    """Write one smoothed SOS-pair heatmap per system."""
    if pair_terms.empty:
        return []
    plt, LinearSegmentedColormap = _require_mpl()
    cmap = LinearSegmentedColormap.from_list(
        "shine_sos_white_ylorrd",
        ["#ffffff", "#fff9c9", "#fee391", "#fec44f", "#fe9929", "#f03b20", "#bd0026"],
        N=256,
    )
    cmap.set_under("#ffffff")
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for system_id, sub in pair_terms.groupby("system_id", sort=False):
        emax = max(float(sub["energy_i_ev"].max()), float(sub["energy_j_ev"].max()), 0.1)
        grid = np.linspace(0.0, emax + 0.2, 240)
        xx, yy = np.meshgrid(grid, grid)
        z = np.zeros_like(xx)
        for _, row in sub.iterrows():
            amp = float(row["coherent_amp_pct"])
            ei = float(row["energy_i_ev"])
            ej = float(row["energy_j_ev"])
            z += amp * np.exp(-0.5 * (((xx - ei) / sigma_eV) ** 2 + ((yy - ej) / sigma_eV) ** 2))
            if abs(ei - ej) > 1.0e-12:
                z += amp * np.exp(-0.5 * (((xx - ej) / sigma_eV) ** 2 + ((yy - ei) / sigma_eV) ** 2))
        fig, ax = plt.subplots(figsize=(5.4, 4.8))
        vmax = float(np.nanmax(z)) if np.isfinite(z).any() else 1.0
        image = ax.imshow(
            z,
            origin="lower",
            extent=[0.0, grid.max(), 0.0, grid.max()],
            cmap=cmap,
            vmin=0.0,
            vmax=max(vmax, 1.0e-12),
            interpolation="bilinear",
            aspect="equal",
        )
        ax.set_xlabel("excitation energy I (eV)")
        ax.set_ylabel("excitation energy J (eV)")
        cbar = fig.colorbar(image, ax=ax, pad=0.02)
        cbar.set_label("SOS contribution (%)")
        path = out / f"{safe_slug(system_id)}_sos_pair_heatmap.png"
        fig.savefig(path, dpi=int(dpi), bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def run_casida_descriptors(
    folders: Iterable[str | Path],
    labels: Optional[Iterable[str]] = None,
    outdir: str | Path = "casida_analysis",
    top_n: int = 10,
    composition_threshold: float = DEFAULT_COMPOSITION_THRESHOLD,
    f_thresh: float = 1.0e-3,
    rank_by: str = "sos",
    omega_eV: float = 0.0,
    gamma_eV: float = 0.05,
    sigma_eV: float = 0.10,
    make_plots: bool = True,
    dpi: int = 200,
) -> dict[str, object]:
    """Build Casida descriptor tables and optional diagnostic figures."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    states, summary, selected, pairs = build_casida_descriptors(
        folders,
        labels=labels,
        top_n=top_n,
        composition_threshold=composition_threshold,
        f_thresh=f_thresh,
        rank_by=rank_by,
        omega_eV=omega_eV,
        gamma_eV=gamma_eV,
    )
    paths: dict[str, object] = {
        "states_csv": out / "casida_states.csv",
        "summary_csv": out / "casida_summary.csv",
        "selected_states_csv": out / "casida_selected_states.csv",
        "sos_pair_terms_csv": out / "casida_sos_pair_terms.csv",
    }
    states.to_csv(paths["states_csv"], index=False)
    summary.to_csv(paths["summary_csv"], index=False)
    selected.to_csv(paths["selected_states_csv"], index=False)
    pairs.to_csv(paths["sos_pair_terms_csv"], index=False)
    plot_paths: list[Path] = []
    if make_plots and not states.empty:
        plot_paths.append(
            plot_absorption_spectra(
                states,
                out / "casida_absorption_spectra.png",
                sigma_eV=sigma_eV,
                dpi=dpi,
            )
        )
        plot_paths.extend(plot_sos_pair_heatmaps(pairs, out / "sos_heatmaps", dpi=dpi))
    paths["plots"] = plot_paths
    return paths
