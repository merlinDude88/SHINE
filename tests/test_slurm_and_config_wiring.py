"""Regression tests for the SLURM config-wiring and chk-management bugs
found by a systematic sweep of documented-vs-consumed YAML keys, and fixed
in the same pass. Each test targets one specific, previously-silent gap.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_module(unique_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(unique_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[unique_name] = module
    spec.loader.exec_module(module)
    return module


def _gaussian_module():
    return _load_module(
        "_test_gaussian_generate",
        _REPO_ROOT / "shine" / "backends" / "gaussian" / "generate.py",
    )


def _octopus_module():
    return _load_module(
        "_test_octopus_generate",
        _REPO_ROOT / "shine" / "backends" / "octopus" / "generate.py",
    )


def test_gaussian_slurm_script_includes_account_and_mem_per_cpu():
    g = _gaussian_module()
    cfg = g.WorkflowConfig()
    cfg.slurm.account = "my_account"
    cfg.slurm.mem_per_cpu = "4G"
    script = g.slurm_script("job", cfg, Path("/tmp/stagedir"), "logs/stage_opt.log")
    assert "#SBATCH --account=my_account" in script
    assert "#SBATCH --mem-per-cpu=4G" in script


def test_gaussian_slurm_script_omits_account_and_mem_when_unset():
    g = _gaussian_module()
    cfg = g.WorkflowConfig()
    script = g.slurm_script("job", cfg, Path("/tmp/stagedir"), "logs/stage_opt.log")
    assert "--account=" not in script
    assert "--mem-per-cpu=" not in script


def test_gaussian_array_wrapper_includes_account_and_mem_per_cpu(tmp_path):
    g = _gaussian_module()
    cfg = g.WorkflowConfig()
    cfg.slurm.account = "my_account"
    cfg.slurm.mem_per_cpu = "4G"
    g.write_submit_array_helpers(tmp_path, cfg, max_concurrent=5)
    text = (tmp_path / "submit_array.sh").read_text()
    assert "#SBATCH --account=my_account" in text
    assert "#SBATCH --mem-per-cpu=4G" in text
    # time_limit must be read correctly (previously read a nonexistent
    # `.time` attribute and silently fell back to a hardcoded 1h default).
    assert "#SBATCH --time=0-03:00:00" in text


def test_gaussian_chk_management_write_fchk_and_keep(tmp_path):
    """chk_management.{write_fchk,keep_chk,compress_chk} must actually
    affect the generated TD-stage script (previously read from the raw
    config by workflow.py but never consumed by build_cfg()).
    """
    g = _gaussian_module()
    cfg = g.WorkflowConfig()
    cfg.chk_write_fchk = True
    cfg.chk_keep = True
    cfg.chk_compress = False
    script = g.slurm_script("job", cfg, tmp_path / "stage_td", "logs/stage_td.log")
    assert "formchk" in script
    assert "rm -f" not in script
    assert "gzip" not in script


def test_gaussian_chk_management_delete_when_not_kept():
    g = _gaussian_module()
    cfg = g.WorkflowConfig()
    cfg.chk_write_fchk = True
    cfg.chk_keep = False
    cfg.chk_compress = False
    script = g.slurm_script("job", cfg, Path("/tmp/mol/stage_td"), "logs/stage_td.log")
    assert "formchk" in script
    assert "rm -f" in script


def test_gaussian_chk_management_only_applies_to_td_stage():
    """Checkpoint cleanup must only run after the TD stage (the checkpoint
    state post-processing actually reads), not after opt/SP stages.
    """
    g = _gaussian_module()
    cfg = g.WorkflowConfig()
    cfg.chk_write_fchk = True
    script = g.slurm_script("job", cfg, Path("/tmp/mol/stage_opt"), "logs/stage_opt.log")
    assert "formchk" not in script


def test_octopus_slurm_script_includes_account_and_mem_per_cpu(tmp_path):
    g = _octopus_module()
    cfg = g.WorkflowConfig(out="out", input_dir="in", octopus_exec="octopus")
    cfg.slurm.account = "my_account"
    cfg.slurm.mem_per_cpu = "4G"
    g.write_run_array_slurm(cfg, tmp_path, n_tasks=3)
    text = (tmp_path / "run_array.slurm").read_text()
    assert "#SBATCH --account=my_account" in text
    assert "#SBATCH --mem-per-cpu=4G" in text


def test_octopus_slurm_script_omits_account_when_unset(tmp_path):
    g = _octopus_module()
    cfg = g.WorkflowConfig(out="out", input_dir="in", octopus_exec="octopus")
    g.write_run_array_slurm(cfg, tmp_path, n_tasks=1)
    text = (tmp_path / "run_array.slurm").read_text()
    assert "--account=" not in text
    assert "--mem-per-cpu=" not in text


def test_chi2_tilt_scan_key_is_read():
    """chi2.tilt_scan.angles_deg (the documented key) must be read;
    previously only chi2.tilt.angles_deg (an internal-only alias) worked.
    """
    from shine.chi2.chi2_model import _synthetic_tilt_cfg

    cfg = {"synthetic_tilt": True, "tilt_scan": {"angles_deg": [0, 45, 90]}}
    result = _synthetic_tilt_cfg(cfg, {})
    assert result["angles_deg"] == [0.0, 45.0, 90.0]


def test_chi2_tilt_legacy_key_still_works():
    from shine.chi2.chi2_model import _synthetic_tilt_cfg

    cfg = {"synthetic_tilt": True, "tilt": {"angles_deg": [5, 15, 25]}}
    result = _synthetic_tilt_cfg(cfg, {})
    assert result["angles_deg"] == [5.0, 15.0, 25.0]
