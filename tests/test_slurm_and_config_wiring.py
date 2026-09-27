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


def _gaussian_pp_module():
    return _load_module(
        "_test_gaussian_postprocess",
        _REPO_ROOT / "shine" / "backends" / "gaussian" / "postprocess.py",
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


def test_gaussian_chk_management_writes_fchk_after_opt_without_cleanup():
    """Opt-only workflows need formatted checkpoints for geometry extraction,
    but the shared binary checkpoint must remain available to later stages.
    """
    g = _gaussian_module()
    cfg = g.WorkflowConfig()
    cfg.chk_write_fchk = True
    script = g.slurm_script("job", cfg, Path("/tmp/mol/stage_opt"), "logs/stage_opt.log")
    assert "formchk" in script
    assert "rm -f" not in script
    assert "gzip" not in script


def test_gaussian_inputs_end_with_blank_line_for_plain_and_modredundant(tmp_path):
    g = _gaussian_module()
    coords = "C 0.0 0.0 0.0\nH 0.0 0.0 1.0\n"

    plain = g.WorkflowConfig()
    plain.stages.sp_neutral = False
    plain.stages.sp_anion = False
    plain.stages.sp_cation = False
    g.write_stage_inputs(tmp_path / "plain", "plain", "plain title", coords, plain)

    constrained = g.WorkflowConfig()
    constrained.stages.sp_neutral = False
    constrained.stages.sp_anion = False
    constrained.stages.sp_cation = False
    constrained.gaussian.optimization.freeze_atoms = [1, 2]
    g.write_stage_inputs(tmp_path / "constrained", "constrained", "constrained title", coords, constrained)

    for gjf in tmp_path.rglob("*.gjf"):
        assert gjf.read_bytes().endswith(b"\n\n"), f"{gjf} lacks final blank line"

    constrained_text = (tmp_path / "constrained" / "stage_opt" / "input.gjf").read_text()
    assert constrained_text.endswith("X 1 F\nX 2 F\n\n")

    link1 = g.WorkflowConfig()
    link1.gaussian.optimization.freeze_atoms = [1]
    g.write_link1_inputs(tmp_path / "link1", "link1", "link1 title", coords, link1)
    link1_text = (tmp_path / "link1" / "input.gjf").read_text()
    assert link1_text.endswith("\n\n")
    assert "\n\n--Link1--\n" in link1_text


def test_gaussian_auto_postprocess_hook_and_helpers(tmp_path):
    g = _gaussian_module()
    cfg = g.WorkflowConfig()
    cfg.postprocess = {
        "auto_after_opt": True,
        "extract_xyz": "../optimized_geometries/full_relax",
        "extract_geometry_source": "auto",
        "extract_align": "shine",
        "extract_force_inplane_inertia": True,
    }
    stage = tmp_path / "wf" / "molA" / "stage_opt"
    script = g.slurm_script("job", cfg, stage, "logs/stage_opt.log")
    assert "postprocess_completed_opt.sh" in script
    assert "POSTPROC_MOL_DIR" in script
    assert 'SHINE_AUTO_POSTPROCESS:-1' in script

    g.write_auto_postprocess_scripts(tmp_path / "wf", cfg)
    sh = tmp_path / "wf" / "postprocess_completed_opt.sh"
    py = tmp_path / "wf" / "postprocess_completed_opt.py"
    assert sh.exists()
    assert py.exists()
    assert "SHINE_ROOT" in sh.read_text()
    py_text = py.read_text()
    assert "export_selected_xyz" in py_text
    assert "force_inplane_inertia=bool(pp.get(\"extract_force_inplane_inertia\", False))" in py_text


def test_gaussian_postprocess_paths_are_workflow_root_relative(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from shine.core.workflow import _gaussian_postprocess_for_generated_config

    g = {
        "postprocess": {
            "csv": "data/gaussian_relaxation_shine/full_relax/gaussian_summary.csv",
            "json": "data/gaussian_relaxation_shine/full_relax/gaussian_summary.json",
            "dat": "data/gaussian_relaxation_shine/full_relax/gaussian_summary.dat",
            "extract_xyz": "data/optimized_geometries/full_relax",
        }
    }
    pp = _gaussian_postprocess_for_generated_config(
        g, Path("data/gaussian_relaxation_shine/full_relax")
    )
    assert pp["csv"] == "gaussian_summary.csv"
    assert pp["json"] == "gaussian_summary.json"
    assert pp["dat"] == "gaussian_summary.dat"
    assert pp["extract_xyz"] == "../../optimized_geometries/full_relax"


def test_gaussian_pp_formchk_then_extracts_xyz(tmp_path):
    pp = _gaussian_pp_module()
    mol = tmp_path / "wf" / "molA"
    (mol / "stage_opt" / "logs").mkdir(parents=True)
    (mol / "chk").mkdir()
    (mol / "stage_opt" / "logs" / "stage_opt.log").write_text("Normal termination of Gaussian\n")
    (mol / "chk" / "molA.chk").write_text("binary checkpoint placeholder\n")

    fake_formchk = tmp_path / "formchk"
    fake_formchk.write_text(
        "#!/usr/bin/env bash\n"
        "cat > \"$2\" <<'EOF'\n"
        "Atomic numbers                            I   N=           2\n"
        "           6           1\n"
        "Current cartesian coordinates             R   N=           6\n"
        "  0.000000000000E+00  0.000000000000E+00  0.000000000000E+00\n"
        "  0.000000000000E+00  0.000000000000E+00  1.889726124565E+00\n"
        "EOF\n"
    )
    fake_formchk.chmod(0o755)

    rec = pp.process_system(mol)
    stats = pp.ensure_fchk_for_records(
        [rec],
        formchk_exec=str(fake_formchk),
        extract_all=True,
    )
    assert stats == {"created": 1, "skipped": 0, "missing_chk": 0}

    n_written, n_missing = pp.export_selected_xyz(
        [rec],
        tmp_path / "xyz",
        extract_all=True,
        geometry_source="auto",
    )
    assert (n_written, n_missing) == (1, 0)
    text = (tmp_path / "xyz" / "molA.xyz").read_text()
    assert "source=fchk:" in text
    assert "H    0.00000000   0.00000000   1.00000000" in text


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
