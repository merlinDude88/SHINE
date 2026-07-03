"""Smoke tests: every public subpackage imports cleanly, and the packaged
console-script entry points are wired correctly.
"""
import subprocess
import sys


def test_import_core():
    from shine.core import config_io, workflow  # noqa: F401


def test_import_generation():
    from shine.generation import align, enumerate, symmetry  # noqa: F401


def test_import_backends():
    from shine.backends.octopus import compare_tdm  # noqa: F401


def test_import_chi2():
    from shine.chi2 import (  # noqa: F401
        descriptors, tensor, substrate, chi2_model, shg_pattern,
    )


def test_import_database():
    from shine.database import SeedDatabase  # noqa: F401


def test_cli_writes_workflow_template(tmp_path):
    out = tmp_path / "wf_cfg.yml"
    result = subprocess.run(
        [sys.executable, "-m", "shine.main", "--wf-cfg", str(out), "-W", "1"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert out.exists()


def test_cli_writes_pp_template(tmp_path):
    out = tmp_path / "pp_cfg.yml"
    result = subprocess.run(
        [sys.executable, "-m", "shine.main", "--pp-cfg", str(out), "-V", "1"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert out.exists()
