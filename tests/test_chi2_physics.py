"""Physics regression tests for the chi2 tensor engine.

These are lightweight numerical checks on symmetry-protected properties of
the built-in substrate models -- independent of any DFT input -- so they
can run in CI without external quantum-chemistry codes.
"""
import numpy as np
import pytest

from shine.chi2 import substrate, tensor
from shine.chi2.substrate import (
    MonolayerChi2,
    BilayerChi2,
    ExternalSubstrateData,
    from_config as substrate_from_config,
)


def test_mos2_monolayer_pp_forbidden_by_c3v():
    """A bare C3v monolayer (e.g. MoS2) must have I_pp = 0: the pp channel
    is forbidden by the C3v point group for an ideal monolayer, and is only
    activated once a symmetry-breaking adsorbate is introduced.
    """
    sub = substrate.get_substrate("MoS2")
    channels = tensor.compute_channels(sub.chi2, channels=("pp", "ss"))
    assert channels["pp"] == pytest.approx(0.0, abs=1e-12)
    # ss is the allowed, dominant in-plane channel and must be non-zero.
    assert channels["ss"] > 0.0


def test_centrosymmetric_homobilayer_inplane_channels_vanish():
    """At the inversion-symmetric twist angle of a homobilayer (60 deg for
    two C3v layers), all standard normal-incidence SHG channels (in-plane
    pump and probe) must vanish: the in-plane block of chi2 cancels exactly
    between the two rotated layers.

    Note: BilayerChi2 composes the two layers via a pure in-plane rotation
    of layer 2 (it does not model the full 3D mirror/inversion operation of
    true AB stacking), so the *out-of-plane* channels (oblique-incidence /
    near-field, e.g. zp, zs) are not required to vanish here -- only the
    in-plane channels that correspond to standard normal-incidence SHG.
    """
    layer1 = MonolayerChi2(point_group="C3v", chi2_yyy=1.0)
    layer2 = MonolayerChi2(point_group="C3v", chi2_yyy=1.0)
    bl = BilayerChi2(layer1, layer2, twist_deg=0.0, twist_zero_shift_deg=60.0)
    inplane = tensor.compute_channels(bl.chi2, channels=tensor.CHANNELS_INPLANE)
    for channel, intensity in inplane.items():
        assert intensity == pytest.approx(0.0, abs=1e-20), channel


def test_shg_intensity_is_nonnegative():
    chi2 = substrate.get_substrate("MoS2").chi2
    e = np.array([0.0, 1.0, 0.0])
    assert tensor.shg_intensity(chi2, e, e) >= 0.0


def test_include_efish_flag_disables_dipole_chi3_term():
    sub = substrate.get_substrate("MoS2")
    row = {
        "mu0": 2.0,
        "mu_x": 0.0,
        "mu_y": 0.0,
        "mu_z": 2.0,
        "theta": 0.0,
        "phi": 0.0,
        "N_s": 1.0,
        "E_eg": float("nan"),
        "mu_ge": float("nan"),
        "S_overlap": float("nan"),
        "E_CT": float("nan"),
    }

    with_efish = tensor.chi2_effective(row, sub, eps_para=16.52, eps_perp=10.08)
    without_efish = tensor.chi2_effective(
        row, sub, eps_para=16.52, eps_perp=10.08, include_efish=False
    )
    efish = tensor.chi2_efish_tensor(row, sub.chi3, eps_para=16.52, eps_perp=10.08)

    assert np.linalg.norm(efish) > 0.0
    assert np.allclose(with_efish - without_efish, efish)


def test_wannier90_shg_tables_load_as_external_substrate(tmp_path):
    """Direct Wannier90 SHG files should become a complex substrate chi2 tensor.

    The files provide energy, Re[chi2], Im[chi2].  SHINE interpolates at the
    requested probe energy and symmetrizes the last two indices because the
    two input photons are degenerate.
    """
    (tmp_path / "wannier90-shg_xxy.dat").write_text(
        "0.0 0.0 0.0\n"
        "2.0 10.0 2.0\n",
        encoding="utf-8",
    )
    (tmp_path / "wannier90-shg_yxx.dat").write_text(
        "0.0 2.0 0.0\n"
        "2.0 4.0 1.0\n",
        encoding="utf-8",
    )

    with pytest.warns(UserWarning, match="no substrate chi3 data"):
        sub = ExternalSubstrateData(
            external_path=str(tmp_path),
            format="wannier90_shg",
            omega_eV=1.0,
            point_group="D3h",
        )

    assert sub.chi2[0, 0, 1] == pytest.approx(5.0 + 1.0j)
    assert sub.chi2[0, 1, 0] == pytest.approx(5.0 + 1.0j)
    assert sub.chi2[1, 0, 0] == pytest.approx(3.0 + 0.5j)
    assert np.linalg.norm(sub.chi3) == pytest.approx(0.0)

    cfg_sub = substrate_from_config({
        "chi2": {
            "omega_eV": 1.0,
            "substrate": {
                "type": "external_data",
                "external_path": str(tmp_path),
                "format": "wannier90_shg",
                "point_group": "D3h",
                "chi3_xxxx": 1.0,
                "chi3_xxyy": 0.3,
            },
        }
    })
    assert isinstance(cfg_sub, ExternalSubstrateData)
    assert cfg_sub.chi2[0, 0, 1] == pytest.approx(5.0 + 1.0j)
    assert cfg_sub.chi3[0, 0, 0, 0] == pytest.approx(1.0)
