"""Tests for the SHINE v3.6 additions: units, external beta import, N_s
precedence, unit modes, strict substrate input, sheet conversions, complex
beta, sign-consistent SOS transition dipoles, persistence/replot and
idempotent database writes."""
from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from shine import units as U
from shine.chi2 import beta_import as BI
from shine.chi2 import run_support as RS
from shine.chi2 import substrate as S
from shine.chi2 import tensor as T

DATA = Path(__file__).parent / "data"
G16 = DATA / "g16_beta_SA-F4_SVWN.log"
FF = DATA / "beta_ff_SA-F4_vac.npz"


def ov(a, b):
    return float(np.sum(a * b) / np.linalg.norm(a) / np.linalg.norm(b))


# ---------------------------------------------------------------------------
# units
# ---------------------------------------------------------------------------

def test_unit_constants():
    assert U.BETA_MODEL_AU == pytest.approx(4996.87, rel=1e-4)
    assert U.BETA_MODEL_ANG5 == pytest.approx(207.35, rel=1e-4)
    assert U.BETA_AU_SI == pytest.approx(3.2064e-53, rel=1e-4)
    # 1 (eA)^3/eV^2 at 1 molecule/nm^2 -> 1.81e-20 m^2/V
    assert U.model_to_sheet_scale(U.coverage_to_ang2(1.0, "nm^-2")) == pytest.approx(1.8095e-20, rel=1e-3)
    # 1e-30 esu = 115.7 a.u.
    assert U.beta_to_model(1.0, "1e-30esu") * U.BETA_MODEL_AU == pytest.approx(115.75, rel=1e-3)
    assert U.beta_from_model(U.beta_to_model(3.0, "ang5"), "ang5") == pytest.approx(3.0)
    assert U.bulk_to_sheet(100.0, 6.15) == pytest.approx(6.15e-20)
    with pytest.raises(ValueError):
        U.beta_to_model(1.0, "furlong")
    assert U.normalise_unit_mode("legacy") == "model_legacy"


# ---------------------------------------------------------------------------
# external beta
# ---------------------------------------------------------------------------

def test_gaussian_static_sign_and_agreement_with_finite_field():
    g, meta = BI.read_gaussian_beta(G16)
    f, _ = BI.read_beta(FF, "finite_field_npz")
    assert meta["sign_applied"] == -1.0
    assert np.linalg.norm(g) == pytest.approx(0.181, abs=2e-3)
    assert ov(g, f) > 0.99                        # physical sign after the flip
    raw, _ = BI.read_gaussian_beta(G16, sign=+1)
    assert ov(raw, f) < -0.99
    # static block is fully permutation symmetric
    assert np.allclose(g, g.transpose(1, 0, 2)) and np.allclose(g, g.transpose(0, 2, 1))


def test_gaussian_dynamic_blocks():
    blocks = BI.parse_gaussian_beta_blocks(G16.read_text())
    assert [b["spec"] for b in blocks] == ["0;0,0", "-w;w,0", "-w;w,0"]
    assert blocks[1]["wavelength_nm"] == pytest.approx(1064.0)
    d, meta = BI.read_gaussian_beta(G16, frequency=0)
    assert meta["wavelength_nm"] == pytest.approx(1064.0)
    assert np.allclose(d, d.transpose(1, 0, 2))     # d alpha_ij / dF_k
    assert not np.allclose(d, d.transpose(0, 2, 1))
    with pytest.raises(NotImplementedError):
        BI._gaussian_tensor("-2w;w,w", {"xxx": 1.0})


def test_gaussian_requires_normal_termination(tmp_path):
    bad = tmp_path / "bad.log"
    bad.write_text(G16.read_text().replace("Normal termination", "Error termination"))
    with pytest.raises(ValueError, match="terminate"):
        BI.read_gaussian_beta(bad)


def test_octopus_sternheimer_reader(tmp_path):
    d = tmp_path / "run" / "em_resp" / "freq_0.0000"
    d.mkdir(parents=True)
    lines = ["# Static hyperpolarizability [A^5]"]
    lines += [f"beta {a}{b}{c} {1.0 if (a, b, c) == ('y', 'y', 'y') else 0.0} [A^5]"
              for a in "xyz" for b in "xyz" for c in "xyz"]
    (d / "beta").write_text("\n".join(lines) + "\n")
    beta, meta = BI.read_octopus_sternheimer_beta(tmp_path / "run")
    assert meta["components"] == 27 and meta["units_in"] == "ang5"
    assert beta[1, 1, 1] == pytest.approx(1.0 / U.BETA_MODEL_ANG5)
    # dynamic tensor: Octopus 'beta yyx' (w, w, -2w) is SHINE beta[x, y, y]
    d2 = tmp_path / "dyn" / "em_resp" / "freq_0.0294"
    d2.mkdir(parents=True)
    d2.joinpath("beta").write_text("First hyperpolarizability tensor: beta( 1.0, 1.0, -2.0) [b^5]\n"
                                   "beta yyx  -0.64320698E+03  0.5E+00\nbeta xyy  -0.373E+02  0.0\n")
    b2, m2 = BI.read_octopus_sternheimer_beta(tmp_path / "dyn", frequency=0)
    assert m2["units_in"] == "au"
    assert b2[0, 1, 1] == pytest.approx(U.beta_to_model(-643.20698, "au"))
    assert b2[1, 0, 1] == pytest.approx(U.beta_to_model(-37.3, "au"))


def test_path_resolution_and_missing(tmp_path):
    cfg = {"format": "gaussian", "paths": {"LA-*": "a.log", "*-F6*": "b.log"}}
    with pytest.raises(ValueError, match="several patterns"):
        BI.resolve_paths(cfg, ["LA-F6_perylene"], tmp_path)
    m = BI.resolve_paths({"pattern": "g/{mol_id}.log"}, ["X"], tmp_path)
    assert m["X"] == tmp_path / "g" / "X.log"
    with pytest.raises(ValueError, match="no file"):
        BI.load_external_betas({"format": "gaussian", "paths": {}}, ["X"], tmp_path)
    betas, _ = BI.load_external_betas({"format": "gaussian", "paths": {}, "missing": "skip"}, ["X"])
    assert betas == {}


def test_frame_rotation_applied(tmp_path):
    R = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    b0, _ = BI.load_external_betas({"format": "gaussian", "paths": {"m": str(G16)}}, ["m"])
    b1, _ = BI.load_external_betas({"format": "gaussian", "paths": {"m": str(G16)},
                                    "frame_rotation": R}, ["m"])
    Rm = np.array(R, float)
    assert np.allclose(b1["m"], np.einsum("ai,bj,ck,ijk->abc", Rm, Rm, Rm, b0["m"]))


# ---------------------------------------------------------------------------
# complex beta (C4)
# ---------------------------------------------------------------------------

def test_complex_beta_kept_and_legacy_real():
    b = np.zeros((3, 3, 3), complex)
    b[1, 1, 1] = 1.0 + 0.5j
    row = {"theta": 90.0, "phi": 0.0, "N_s": 1.0, "beta_mol_sos": b}
    chi = T.chi2_mol_tensor(row)
    assert np.iscomplexobj(chi) and np.max(np.abs(chi.imag)) > 0.1
    chi_r = T.chi2_mol_tensor({**row, "beta_real_only": True})
    assert np.max(np.abs(np.imag(chi_r))) == 0.0
    chi_s = T.chi2_mol_tensor({**row, "mol_scale": 2.0})
    assert np.allclose(chi_s, 2.0 * chi)


# ---------------------------------------------------------------------------
# N_s precedence (C1) and unit modes
# ---------------------------------------------------------------------------

def _df(ns=None):
    d = pd.DataFrame({"mol_id": ["A", "A", "B"], "theta": [0, 90, 0]})
    if ns is not None:
        d["N_s"] = ns
    return d


def test_coverage_precedence():
    out, info = RS.resolve_coverage(_df([0.5, 0.5, 0.2]), {"N_s": 0.01}, "si_sheet", log=lambda m: None)
    assert np.allclose(out["N_s"], 0.01) and info["source"] == "yaml"
    out, info = RS.resolve_coverage(_df([0.5, 0.5, 0.2]), {}, "si_sheet", log=lambda m: None)
    assert info["source"] == "descriptors" and info["per_molecule_ang2"]["B"] == 0.2
    out, _ = RS.resolve_coverage(_df(), {"coverage": {"value": 2.0, "unit": "nm^-2"}}, "si_sheet",
                                 log=lambda m: None)
    assert np.allclose(out["N_s"], 0.02)
    out, _ = RS.resolve_coverage(_df(), {"N_s": {"A": 0.01, "B*": 0.03}}, "si_sheet", log=lambda m: None)
    assert list(out["N_s"]) == [0.01, 0.01, 0.03]
    with pytest.raises(ValueError, match="surface density"):
        RS.resolve_coverage(_df(), {}, "si_sheet", log=lambda m: None)
    with pytest.warns(UserWarning, match="legacy default"):
        out, info = RS.resolve_coverage(_df(), {}, "model_legacy", log=lambda m: None)
    assert np.allclose(out["N_s"], 1.0)


def test_unit_mode_resolution():
    q = lambda m: None
    assert RS.resolve_units_mode("auto", "m2/V", False, False, log=q) == "si_sheet"
    with pytest.warns(UserWarning, match="model_legacy"):
        assert RS.resolve_units_mode("auto", "normalised", True, False, log=q) == "model_legacy"
    with pytest.raises(ValueError, match="absolute substrate"):
        RS.resolve_units_mode("si_sheet", "normalised", False, False, log=q)
    with pytest.raises(ValueError, match="EFISH"):
        RS.resolve_units_mode("si_sheet", "m2/V", True, False, log=q)
    assert RS.mol_scale_for("si_sheet") == pytest.approx(1.8095e-18, rel=1e-3)


# ---------------------------------------------------------------------------
# substrate: strict input (C5), sheet units, tensor scaling (C9)
# ---------------------------------------------------------------------------

def test_external_substrate_strict_and_opt_in_fallback(tmp_path):
    cfg = {"chi2": {"substrate": {"type": "external_data", "external_path": str(tmp_path / "none")}}}
    with pytest.raises(ValueError, match="Could not build"):
        S.from_config(cfg)
    cfg["chi2"]["substrate"]["allow_fallback"] = True
    with pytest.warns(UserWarning):
        sub = S.from_config(cfg)
    assert sub.chi2_units == "normalised"


def test_wannier_cell_height_gives_sheet_units(tmp_path):
    e = np.linspace(0.0, 3.0, 31)
    np.savetxt(tmp_path / "wannier90-shg_yyy.dat", np.c_[e, 100.0 + 0 * e, 0 * e])
    base = {"type": "external_data", "external_path": str(tmp_path), "format": "wannier90_shg"}
    sub = S.from_config({"chi2": {"omega_eV": 1.0, "substrate": dict(base)}})
    assert sub.chi2_units == "pm/V" and sub.chi2[1, 1, 1].real == pytest.approx(100.0)
    sub = S.from_config({"chi2": {"omega_eV": 1.0, "substrate": {**base, "cell_height_ang": 20.0}}})
    assert sub.chi2_units == "m2/V"
    assert sub.chi2[1, 1, 1].real == pytest.approx(100e-12 * 20e-10)


def test_sheet_scale_and_resolved_tensor_scaling():
    sub = S.from_config({"chi2": {"substrate": {"type": "bilayer", "material": "MoS2",
                                                "sheet_scale_m2_per_V": 2e-19}}})
    assert sub.chi2_units == "m2/V"
    ref = S.from_config({"chi2": {"substrate": {"type": "monolayer", "material": "MoS2"}}})
    scaled = S.from_config({"chi2": {"substrate": {"type": "monolayer", "material": "MoS2",
                                                   "tensor_scale_chi2": 3.0, "tensor_scale_chi3": 0.5}}})
    assert np.allclose(scaled.chi2, 3.0 * ref.chi2) and np.allclose(scaled.chi3, 0.5 * ref.chi3)
    from shine.analysis.sensitivity import scale_substrate_tensors
    c = scale_substrate_tensors({"material": "MoS2", "tensor_scale_chi2": 2.0}, 1.5)
    assert c["tensor_scale_chi2"] == 3.0 and c["tensor_scale_chi3"] == 1.5


# ---------------------------------------------------------------------------
# SOS: sign-consistent transition dipoles and molecule assignment (C2/C3)
# ---------------------------------------------------------------------------

def _fake_octopus(root: Path, flip_printed: bool, seed: int = 3):
    """2 occupied + 3 virtual KS states, 4 Casida states."""
    rng = np.random.default_rng(seed)
    nocc, nvirt, nst = 2, 3, 4
    N = nocc + nvirt
    eps = np.array([-7.0, -6.0, -3.0, -2.5, -1.0])
    d = rng.normal(size=(3, N, N)); d = 0.5 * (d + d.transpose(0, 2, 1))
    static = root / "static"; static.mkdir(parents=True)
    with open(static / "info", "w") as f:
        f.write(" Eigenvalues [eV]\n")
        for i in range(N):
            f.write(f"  {i + 1}   --   {eps[i]:.6f}   {2.0 if i < nocc else 0.0:.6f}\n")
    sc = math.sqrt(4 * math.pi / 3)
    for comp, ax in ((1, 1), (2, 2), (3, 0)):
        np.savetxt(static / f"ks_me_multipoles.{comp}", d[ax] / sc)
    cas = root / "casida"; (cas / "casida_excitations").mkdir(parents=True)
    E = np.array([3.2, 3.9, 4.4, 5.1])
    lines = ["# casida"]
    for n in range(nst):
        F = rng.normal(size=(nocc, nvirt))
        C = np.zeros((nocc, nvirt))
        with open(cas / "casida_excitations" / f"{n + 1:05d}", "w") as f:
            f.write(f"# Energy [eV] = {E[n]}\n")
            for i in range(nocc):
                for a in range(nvirt):
                    f.write(f"{i + 1} {nocc + a + 1} 1 {F[i, a]:.10f}\n")
                    C[i, a] = F[i, a] * math.sqrt(2 * (eps[nocc + a] - eps[i]) / E[n])
        mu = np.einsum("ia,xia->x", C, d[:, :nocc, nocc:])
        if flip_printed and n % 2 == 1:
            mu = -mu
        lines.append(f"{n + 1} {E[n]} {mu[0]:.10f} {mu[1]:.10f} {mu[2]:.10f} 0.5")
    (cas / "casida").write_text("\n".join(lines) + "\n")
    return cas, static


def test_sos_transition_dipoles_rebuilt_from_amplitudes(tmp_path):
    from shine.chi2.chi2_model import _try_load_sos_beta
    args = dict(cfg={}, verbose=1, omega_eV=0.0, gamma_eV=0.0, f_thresh=0.0)
    c0, s0 = _fake_octopus(tmp_path / "ok", flip_printed=False)
    c1, s1 = _fake_octopus(tmp_path / "flip", flip_printed=True)
    b_ref, _ = _try_load_sos_beta(**args, casida_dir=c0, static_dir=s0, tdm_source="printed")
    b_amp, _ = _try_load_sos_beta(**args, casida_dir=c1, static_dir=s1, tdm_source="amplitudes")
    b_bad, _ = _try_load_sos_beta(**args, casida_dir=c1, static_dir=s1, tdm_source="printed")
    assert b_ref is not None and np.allclose(b_amp, b_ref, atol=1e-10)
    assert not np.allclose(b_bad, b_ref, atol=1e-3)


def test_single_casida_dir_with_several_molecules_is_ambiguous(tmp_path):
    (tmp_path / "casida").mkdir()
    cfg = {"octopus": {"casida_dir": str(tmp_path / "casida"), "static_dir": str(tmp_path / "static")}}
    with pytest.raises(ValueError, match="ambiguous"):
        RS.sos_targets(cfg, ["A", "B"])
    cfg["octopus"]["casida_mol_id"] = "B.xyz"
    assert list(RS.sos_targets(cfg, ["A", "B"])) == ["B"]
    assert RS.canonical_mol_id("path/to/LA-F6_perylene.xyz") == "LA-F6_perylene"


# ---------------------------------------------------------------------------
# end to end: external beta, si_sheet, persistence/replot (C6), idempotent DB (C7/C8)
# ---------------------------------------------------------------------------

_PLOTS_OFF = {k: False for k in (
    "orientation_average_plot", "twist_polar_plot", "theta_scan_plot", "plot_scan_per_system",
    "polar_grid_plot", "dipole_scan_plot", "dipole_scatter_plot", "lattice_overlay",
    "show_substrate_reference")}


def _e2e_cfg(tmp_path):
    (tmp_path / "wf_gaussian").mkdir()
    (tmp_path / "wf_gaussian" / "gaussian_summary.csv").write_text(
        "molecule,tilt_deg,phi,mu_x,mu_y,mu_z,E_HOMO,E_LUMO\n"
        "SA-F4_perylene.xyz,0,0,0.0,4.36,0.0,-5.0,-3.0\n"
        "SA-F4_perylene.xyz,90,0,0.0,4.36,0.0,-5.0,-3.0\n")
    return {
        "gaussian": {"enabled": True, "workflow_root": str(tmp_path / "wf_gaussian")},
        "chi2": {"outdir": str(tmp_path / "out"), "progress": False, "save_database": True,
                 "db_path": str(tmp_path / "db.ndjson"),
                 "substrate": {"type": "monolayer", "material": "MoS2", "sheet_scale_m2_per_V": 1e-19},
                 "units": "si_sheet", "include_efish": False,
                 "coverage": {"value": 1.0, "unit": "nm^-2"},
                 "beta_external": {"format": "gaussian", "paths": {"SA-F4_perylene": str(G16)}},
                 "channels": ["pp", "ss"], "twist_channel": [], **_PLOTS_OFF},
    }


def test_end_to_end_external_beta_si_units_replot_and_db(tmp_path):
    from shine.chi2 import chi2_model as cm
    from shine.database.seed_db import SeedDatabase
    cfg = _e2e_cfg(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r1 = cm.run(cfg, verbose=1)
        r2 = cm.run(cfg, verbose=1)
    df = r1["df_eff"]
    assert set(df["beta_source"]) == {"external"} and np.allclose(df["N_s"], 0.01)
    assert set(df["units_mode"]) == {"si_sheet"}
    assert r1["run_id"] == r2["run_id"]
    assert len(SeedDatabase(tmp_path / "db.ndjson")) == len(df)      # no duplicates
    # molecular term = N_s beta / eps0 on top of the substrate
    beta, _ = BI.read_gaussian_beta(G16)
    flat = df[df["theta"] == 90.0].iloc[0]
    sub = S.from_config(cfg)
    chi_mol = flat["chi2_eff"] - sub.chi2
    expected = T.rotate_chi2(beta, T._euler_rotation(90.0, 0.0, 0.0)) * U.model_to_sheet_scale(0.01)
    assert np.allclose(chi_mol, expected, rtol=1e-10, atol=1e-35)
    # replot uses the saved tensors and the same plot options
    captured = {}

    def fake_plot(df_eff, substrate, **kw):
        captured.update(kw)
        captured["df"] = df_eff
        return {}

    rp = cm.replot(cfg, plot_fn=fake_plot)
    for a, b in zip(captured["df"]["chi2_eff"], df["chi2_eff"]):
        assert np.allclose(a, b)
    assert captured["df"]["beta_mol_sos"].iloc[0] is not None
    assert captured["eps_para"] == r1["settings"]["eps_para"]
    cfg["chi2"]["omega_eV"] = 1.17
    with pytest.raises(ValueError, match="differs from the saved run"):
        cm.replot(cfg, plot_fn=fake_plot)


# ---------------------------------------------------------------------------
# legacy mode reproduces SHINE v3.5 bit for bit (frozen benchmark)
# ---------------------------------------------------------------------------

LEGACY = DATA / "legacy_v35_SA-F6_C3v_D3h.npz"
_SUB = {"chi2_yyy": 1.0, "chi2_zzz": 0.25, "chi2_zxx": 0.15, "chi3_xxxx": 1.0, "chi3_xxyy": 0.3,
        "chi3_xxzz": 0.3, "chi3_zzxx": 0.3, "chi3_zzzz": 1.0}


def _legacy_rows(which="c3v"):
    d = np.load(LEGACY)
    df = pd.DataFrame(d["rows_" + which], columns=list(d["cols"]))
    for c in df.columns:
        if c != "mol_id":
            df[c] = df[c].astype(float)
    return d, df


@pytest.mark.parametrize("pg,mat,key", [("C3v", "MoSSe", "chi2_c3v"), ("D3h", "MoS2", "chi2_d3h")])
def test_legacy_mode_reproduces_v35_tensors(pg, mat, key):
    """Frozen output of SHINE v3.5 (SA-F6 Casida SOS beta from the Zenodo raw
    data, 19 synthetic tilts, EFISH on, N_s = 1, eps from LayerPCM)."""
    d, df = _legacy_rows(key.split("_")[1])
    sub = S.from_config({"chi2": {"substrate": {"type": "monolayer", "material": mat,
                                                "point_group": pg, **_SUB}}})
    df["beta_mol_sos"] = [d["beta_legacy"]] * len(df)
    df["beta_real_only"] = True
    out = T.compute_all(df, sub, omega_eV=0.0, gamma_eV=0.05, eps_para=16.52, eps_perp=10.08,
                        include_efish=True)
    got = np.array(list(out["chi2_eff"]))
    assert np.allclose(got, d[key], rtol=0, atol=1e-13)


def test_legacy_pipeline_run_matches_v35(tmp_path):
    """Same benchmark through chi2_model.run(): external npz beta in model
    units, units=model_legacy, beta_phase=real_legacy, EFISH on."""
    from shine.chi2 import chi2_model as cm
    d, df = _legacy_rows()
    np.save(tmp_path / "beta.npy", d["beta_legacy"])
    wf = tmp_path / "wf_gaussian"; wf.mkdir()
    csv = df.rename(columns={"mol_id": "molecule"}).copy()
    csv["tilt_deg"] = 90.0 - csv.pop("theta")
    csv.to_csv(wf / "gaussian_summary.csv", index=False)
    cfg = {"gaussian": {"enabled": True, "workflow_root": str(wf)},
           "chi2": {"outdir": str(tmp_path / "out"), "progress": False, "save_database": False,
                    "units": "model_legacy", "N_s": 1.0, "beta_phase": "real_legacy",
                    "include_efish": True, "gamma_eV": 0.05,
                    "dielectric": {"eps_para": 16.52, "eps_perp": 10.08},
                    "substrate": {"type": "monolayer", "material": "MoSSe", "point_group": "C3v", **_SUB},
                    "beta_external": {"format": "npy", "units": "model",
                                      "paths": {"*": str(tmp_path / "beta.npy")}},
                    "channels": ["pp"], "twist_channel": [], **_PLOTS_OFF}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = cm.run(cfg, verbose=1)
    got = r["df_eff"].sort_values("theta", ascending=False)
    ref = d["chi2_c3v"][np.argsort(-df["theta"].to_numpy(), kind="stable")]
    assert np.allclose(np.array(list(got["chi2_eff"])), ref, rtol=0, atol=1e-12)
