"""Regression tests for the generation/screening filters (sites,
min-dipole-D, symmetry-filter). These exercise the real RDKit-based
enumeration pipeline end to end against the bundled example structures,
so they are slower than the smoke tests but catch real wiring regressions
that pure import checks cannot.
"""
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "test_systems"
PERYLENE = EXAMPLES / "perylene.xyz"
BENZENE = EXAMPLES / "benzene.xyz"

pytestmark = pytest.mark.skipif(
    not PERYLENE.exists() or not BENZENE.exists(),
    reason="bundled example structures not found",
)


def _run_enumerate(tmp_path, parent, extra_args):
    outdir = tmp_path / "out"
    cmd = [sys.executable, "-m", "shine.generation.enumerate", str(parent),
           "--outdir", str(outdir), "--outver", "1"] + extra_args
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    return outdir, result.stdout + result.stderr


def test_sites_restriction_reduces_candidate_count(tmp_path):
    outdir, log = _run_enumerate(
        tmp_path, BENZENE,
        ["--species", "F", "--k-range", "1", "1", "--top-n", "0",
         "--outver", "2", "--sites", "1", "2"],
    )
    assert "restricted to 2/6 detected sites" in log


def test_symmetry_filter_removes_centrosymmetric_difluoro_perylene(tmp_path):
    """F2-substitution at two sites related by perylene's inversion center
    must be discarded by --symmetry-filter (beta = 0 for a centrosymmetric
    structure); non-centrosymmetric isomers must survive.
    """
    common = ["--species", "F", "--k-range", "2", "2", "--top-n", "0",
              "--preserve-planarity"]

    outdir_base, _ = _run_enumerate(tmp_path / "base", PERYLENE, common)
    outdir_filt, _ = _run_enumerate(
        tmp_path / "filt", PERYLENE, common + ["--symmetry-filter"]
    )

    n_base = len(list(outdir_base.glob("*.xyz")))
    n_filt = len(list(outdir_filt.glob("*.xyz")))

    assert n_base == 21          # all symmetry-distinct k=2 F,F isomers
    assert n_filt == 18          # 3 centrosymmetric isomers removed
    assert n_filt < n_base


def test_min_dipole_threshold_removes_low_dipole_structures(tmp_path):
    common = ["--species", "F", "--k-range", "2", "2", "--top-n", "0",
              "--preserve-planarity"]

    outdir_base, _ = _run_enumerate(tmp_path / "base", PERYLENE, common)
    outdir_thr, log = _run_enumerate(
        tmp_path / "thr", PERYLENE, common + ["--min-dipole-D", "1.5"]
    )

    n_base = len(list(outdir_base.glob("*.xyz")))
    n_thr = len(list(outdir_thr.glob("*.xyz")))

    assert "removed 5 structures with |mu| < 1.5 D" in log
    assert n_thr == n_base - 5
