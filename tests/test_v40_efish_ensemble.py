"""Tests for SHINE v4.0: EFISH v2 (charge-transfer field) and ensemble averaging."""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from shine import units as U
from shine.chi2 import efish as EF
from shine.chi2 import ensemble as EN
from shine.chi2 import run_support as RS
from shine.chi2 import substrate as S
from shine.chi2 import tensor as T


def _rand_tensor(seed=0, inplane_only=False, sym=True):
    rng = np.random.default_rng(seed)
    b = rng.normal(size=(3, 3, 3))
    if sym:
        b = 0.5 * (b + b.transpose(0, 2, 1))
    if inplane_only:
        b[2, :, :] = 0.0
        b[:, 2, :] = 0.0
        b[:, :, 2] = 0.0
    return b


# ---------------------------------------------------------------------------
# EFISH v2
# ---------------------------------------------------------------------------

def test_charge_transfer_field_magnitude_and_sign():
    # 1 molecule/nm^2, 0.05 e each, eps_perp = 10, uniform countercharge:
    # sigma = 8.01e-3 C/m^2 -> <E_z> = -sigma / (2 eps0 eps_perp) = -4.52e7 V/m
    E = EF.charge_transfer_field_z(0.01, 0.05, 10.0, "uniform")
    assert E == pytest.approx(-0.01e20 * 0.05 * U.E_CHARGE / (2 * U.EPS0 * 10.0))
    assert E == pytest.approx(-4.524e7, rel=1e-3)
    assert EF.charge_transfer_field_z(0.01, 0.05, 10.0, "bottom") == pytest.approx(2 * E)
    assert EF.charge_transfer_field_z(0.01, 0.05, 10.0, "top") == 0.0
    assert EF.charge_transfer_field_z(0.01, -0.05, 10.0) == pytest.approx(-E)
    assert EF.dipole_layer_field_q0() == 0.0
    with pytest.raises(ValueError):
        EF.charge_transfer_field_z(0.01, 0.05, 10.0, "middle")


def test_chi2_from_field_and_row_model_override():
    sub = S.get_substrate("MoS2")
    chi3 = sub.chi3
    assert np.allclose(EF.chi2_from_field(chi3, -1.0, degeneracy=3.0), -3.0 * chi3[..., 2])
    row = {"theta": 90.0, "phi": 0.0, "N_s": 1.0, "mu0": 2.0, "mu_x": 0.0, "mu_y": 0.0, "mu_z": 2.0,
           "E_eg": float("nan"), "mu_ge": float("nan"), "S_overlap": float("nan"), "E_CT": float("nan")}
    base = T.chi2_effective({**row, "efish_model": "none"}, sub, include_efish=True)
    assert np.allclose(base, sub.chi2)                        # row 'none' wins over the flag
    leg = T.chi2_effective({**row, "efish_model": "legacy_dipole"}, sub, include_efish=False)
    assert not np.allclose(leg, sub.chi2)                     # row 'legacy' wins too
    ct = T.chi2_effective({**row, "efish_model": "charge_transfer", "efish_E_z": 2.0,
                           "chi3_degeneracy": 3.0}, sub)
    assert np.allclose(ct - sub.chi2, 6.0 * chi3[..., 2])
    with pytest.raises(ValueError, match="efish_E_z"):
        T.chi2_effective({**row, "efish_model": "charge_transfer"}, sub)


def test_efish_model_resolution_and_unit_checks():
    assert RS.resolve_efish_model({}) == "none"
    assert RS.resolve_efish_model({"include_efish": True}) == "legacy_dipole"
    assert RS.resolve_efish_model({"include_efish": True, "efish": {"model": "ct"}}) == "charge_transfer"
    q = lambda m: None
    with pytest.raises(ValueError, match="chi3"):
        RS.resolve_units_mode("si_sheet", "m2/V", "charge_transfer", False, log=q)
    assert RS.resolve_units_mode("si_sheet", "m2/V", "charge_transfer", False, log=q,
                                 substrate_chi3_units="m3/V2") == "si_sheet"
    with pytest.raises(ValueError, match="SI units"):
        RS.resolve_units_mode("model_legacy", "normalised", "charge_transfer", False, log=q)
    sub = S.from_config({"chi2": {"substrate": {"type": "monolayer", "material": "MoS2",
                                                "chi3_sheet_scale_m3_per_V2": 1e-28}}})
    assert sub.chi3_units == "m3/V2"


# ---------------------------------------------------------------------------
# ensemble
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("pg", ["D3h", "C3v"])
def test_surface_group_leaves_substrate_invariant_and_closes(pg):
    sub = S.get_substrate("MoS2", point_group=pg)
    ops = EN.surface_group_ops(pg)
    assert len(ops) == 6
    for g in ops:
        assert np.allclose(T.rotate_chi2(sub.chi2, g), sub.chi2)
        assert abs(g[2, 2] - 1.0) < 1e-12
    # closure: every product is again in the group
    for a in ops:
        for b in ops:
            assert any(np.allclose(a @ b, c) for c in ops)


def test_domain_average_is_a_projector_onto_invariant_tensors():
    ops = EN.surface_group_ops("D3h")
    b = _rand_tensor(1)
    avg = EN.group_average(b, ops)
    for g in ops:
        assert np.allclose(T.rotate_chi2(avg, g), avg)
    assert np.allclose(EN.group_average(avg, ops), avg)
    # C3v-invariant in-plane part keeps a yyy-type component: cross term survives
    assert abs(avg[1, 1, 1]) > 1e-6 or abs(avg[2, 2, 2]) > 1e-6


def test_random_azimuth_kills_inplane_rank3_tensors():
    b = _rand_tensor(2, inplane_only=True)
    avg = EN.group_average(b, EN.azimuth_ops(72))
    assert np.allclose(avg, 0.0, atol=1e-12)
    full = _rand_tensor(3)
    avg = EN.group_average(full, EN.azimuth_ops(72))
    assert avg[2, 2, 2] == pytest.approx(full[2, 2, 2])
    assert avg[2, 0, 0] == pytest.approx(avg[2, 1, 1])
    assert avg[1, 1, 1] == pytest.approx(0.0, abs=1e-12)


def _row(beta, theta=90.0):
    return {"theta": theta, "phi": 0.0, "psi": 0.0, "N_s": 1.0, "beta_mol_sos": beta,
            "efish_model": "none", "mu0": 0.0}


def test_random_azimuth_removes_cross_term_with_D3h_substrate():
    """P9: a flat molecule with in-plane beta, random azimuth, coherent: the
    pattern equals the bare substrate pattern."""
    sub = S.get_substrate("MoS2", point_group="D3h")
    beta = _rand_tensor(4, inplane_only=True)
    m = EN.ensemble_members(_row(beta), sub, {}, mode="random_azimuth", coherent=True)
    _, pat = EN.azimuthal_patterns(m, ("pp", "ss"), 72)
    _, ref = EN.azimuthal_patterns([(sub.chi2, 1.0)], ("pp", "ss"), 72)
    for ch in ("pp", "ss"):
        assert np.allclose(pat[ch], ref[ch], atol=1e-12)
    # epitaxial domains keep an in-plane molecular contribution
    m = EN.ensemble_members(_row(beta), sub, {}, mode="domains", coherent=True)
    _, dom = EN.azimuthal_patterns(m, ("ss",), 72)
    assert not np.allclose(dom["ss"], ref["ss"])


def test_incoherent_average_is_not_smaller_than_coherent():
    sub = S.get_substrate("MoS2", point_group="C3v")
    beta = _rand_tensor(5)
    kw = dict(tilt_sigma_deg=15.0, roll_sigma_deg=20.0, n_quad=5)
    coh = EN.ensemble_members(_row(beta, 60.0), sub, {}, mode="domains", coherent=True, **kw)
    inc = EN.ensemble_members(_row(beta, 60.0), sub, {}, mode="domains", coherent=False, **kw)
    assert len(inc) == 6 * 25 and math.isclose(sum(w for _, w in inc), 1.0)
    _, pc = EN.azimuthal_patterns(coh, ("pp", "ps"), 36)
    _, pi = EN.azimuthal_patterns(inc, ("pp", "ps"), 36)
    for ch in ("pp", "ps"):
        assert np.all(pi[ch] >= pc[ch] - 1e-12)


def test_gauss_hermite_tilt_quadrature():
    x, w = EN.gauss_hermite_nodes(30.0, 10.0, 7)
    assert w.sum() == pytest.approx(1.0)
    assert np.sum(w * x) == pytest.approx(30.0)
    assert np.sum(w * (x - 30.0) ** 2) == pytest.approx(100.0)
    assert EN.orientation_samples(30, 0, 0) == [(30.0, 0.0, 0.0, 1.0)]


# ---------------------------------------------------------------------------
# pipeline: charge-transfer EFISH in SI units + ensemble outputs
# ---------------------------------------------------------------------------

def test_pipeline_charge_transfer_and_ensemble(tmp_path):
    import pandas as pd
    from shine.chi2 import chi2_model as cm
    from test_v36_units_import import _e2e_cfg, G16
    cfg = _e2e_cfg(tmp_path)
    c2 = cfg["chi2"]
    c2.pop("include_efish")
    c2["substrate"]["chi3_sheet_scale_m3_per_V2"] = 1e-28
    c2["dielectric"] = {"eps_para": 16.52, "eps_perp": 10.08}
    c2["efish"] = {"model": "charge_transfer", "delta_q": 0.05, "countercharge": "uniform"}
    c2["ensemble"] = [{"mode": "single"}, {"mode": "domains", "coherent": True},
                      {"mode": "random_azimuth", "coherent": True, "n_phi": 72}]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = cm.run(cfg, verbose=1)
    df = r["df_eff"]
    E = EF.charge_transfer_field_z(0.01, 0.05, 10.08)
    assert np.allclose(df["efish_E_z"], E)
    sub = S.from_config(cfg)
    flat = df[df["theta"] == 90.0].iloc[0]
    beta = flat["beta_mol_sos"]
    expected = (sub.chi2 + U.model_to_sheet_scale(0.01) * T.rotate_chi2(beta, T._euler_rotation(90, 0, 0))
                + 3.0 * sub.chi3[..., 2] * E)
    assert np.allclose(flat["chi2_eff"], expected, rtol=1e-10, atol=1e-35)
    ens = pd.read_csv(r["ensemble_csv"])
    assert set(ens["mode"]) == {"single", "domains", "random_azimuth"}
    single = ens[(ens["mode"] == "single") & (ens["theta"] == 90.0) & (ens["channel"] == "ss")]
    assert single["I_max"].iloc[0] == pytest.approx(
        max(T.compute_channels(T.rotate_chi2(flat["chi2_eff"], S._Rz(math.radians(p))), ("ss",))["ss"]
            for p in np.linspace(0, 360, 360, endpoint=False)), rel=1e-9)
