from pathlib import Path

import pandas as pd

from shine.analysis.casida import run_casida_descriptors
from shine.analysis.sensitivity import scale_substrate_components
from shine.analysis.tilt_plots import run_channel_tilt_plot


def _write_minimal_casida_calc(root: Path) -> None:
    (root / "casida" / "casida_excitations").mkdir(parents=True)
    (root / "static").mkdir()
    (root / "casida" / "casida").write_text(
        "1 2.000 0.10 0.00 0.00 0.010\n"
        "2 3.000 0.00 0.20 0.00 0.020\n"
    )
    (root / "casida" / "casida_excitations" / "00001").write_text(
        "5 6 1 0.900\n"
        "4 6 1 0.200\n"
    )
    (root / "casida" / "casida_excitations" / "00002").write_text(
        "5 7 1 0.800\n"
        "5 6 1 0.300\n"
    )
    (root / "static" / "info").write_text(
        "Eigenvalues [eV]\n"
        " 1 -- -10.0 2.0\n"
        " 2 --  -8.0 2.0\n"
        " 3 --  -6.0 2.0\n"
        " 4 --  -4.0 2.0\n"
        " 5 --  -2.0 2.0\n"
        " 6 --   1.0 0.0\n"
        " 7 --   2.0 0.0\n"
    )


def test_casida_descriptors_write_tables(tmp_path):
    calc = tmp_path / "calc"
    _write_minimal_casida_calc(calc)
    out = tmp_path / "casida_out"

    paths = run_casida_descriptors(
        [calc],
        labels=["toy"],
        outdir=out,
        top_n=1,
        make_plots=False,
    )

    selected = pd.read_csv(paths["selected_states_csv"])
    assert selected.loc[0, "system_id"] == "toy"
    assert "HOMO->" in selected.loc[0, "ks_composition"]
    assert Path(paths["summary_csv"]).exists()


def test_channel_tilt_plot_writes_tidy_csv_and_png(tmp_path):
    summary = tmp_path / "chi2_summary.csv"
    pd.DataFrame(
        {
            "mol_id": ["A", "A", "A"],
            "synthetic_tilt_deg": [0, 45, 90],
            "I_pp": [1.0, 1.4, 2.0],
            "I_ss": [0.5, 0.8, 1.2],
        }
    ).to_csv(summary, index=False)

    paths = run_channel_tilt_plot(
        [summary],
        outdir=tmp_path / "tilt_out",
        channels=["pp", "ss"],
    )

    max_df = pd.read_csv(paths["max_csv"])
    assert set(max_df["channel"]) == {"pp", "ss"}
    assert len(paths["plots"]) == 1
    assert Path(paths["plots"][0]).exists()


def test_scale_substrate_components_recurses_into_layers():
    cfg = {
        "material": "MoS2",
        "chi2_yyy": 1.0,
        "chi3_xxxx": 2.0,
        "unchanged": 4.0,
        "layers": [{"chi2_yyy": 0.5, "chi3_zzzz": 3.0}],
    }

    scaled = scale_substrate_components(cfg, 2.0)

    assert scaled["chi2_yyy"] == 2.0
    assert scaled["chi3_xxxx"] == 4.0
    assert scaled["unchanged"] == 4.0
    assert scaled["layers"][0]["chi2_yyy"] == 1.0
    assert scaled["layers"][0]["chi3_zzzz"] == 6.0
    assert cfg["chi2_yyy"] == 1.0
