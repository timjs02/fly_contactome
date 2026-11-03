import csv
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from config import DataConfig, RunConfig
from preproc import parse_runner_config
from runner import main, run_analysis


def _write_triangle(path: Path, *, z_offset: float = 0.0) -> Path:
    """Write a small triangular OBJ mesh for runner integration tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"v 0 0 {z_offset}\n"
        f"v 1 0 {z_offset}\n"
        f"v 0 1 {z_offset}\n"
        "f 1 2 3\n",
        encoding="utf-8",
    )
    return path


def _run_config(output_dir: Path) -> RunConfig:
    """Return a short deterministic sweep configuration for tests."""
    return RunConfig(
        thresholds_nm=[1.0],
        voxel_size_nm=[10.0],
        workers=1,
        output_dir=output_dir,
    )


def test_parser_builds_configs_and_uses_defaults(tmp_path):
    """Parse one mesh directory and check established sweep defaults."""
    mesh_dir = tmp_path / "mesh-set"
    data_config_a, data_config_b, run_config = parse_runner_config(
        ["--mesh-dir-a", str(mesh_dir)],
        interactive=False,
    )

    assert data_config_a.mesh_dir == mesh_dir
    assert data_config_b is None
    assert run_config.thresholds_nm == (25.0, 50.0, 75.0, 100.0)
    assert run_config.voxel_size_nm == (100.0, 200.0, 300.0, 400.0)
    assert run_config.output_dir == tmp_path / "exports" / "mesh-set"


def test_parser_prompts_for_missing_mesh_directory(tmp_path):
    """Supply the required mesh path through the interactive prompt callback."""
    prompted = []

    def input_fn(prompt: str) -> str:
        """Return the test mesh path while recording that prompting occurred."""
        prompted.append(prompt)
        return str(tmp_path / "interactive-meshes")

    data_config_a, data_config_b, run_config = parse_runner_config(
        [],
        input_fn=input_fn,
    )

    assert prompted
    assert data_config_a.mesh_dir == tmp_path / "interactive-meshes"
    assert data_config_b is None
    assert run_config.output_dir == tmp_path / "exports" / "interactive-meshes"


def test_parser_reports_missing_path_without_interactive_input():
    """Reject missing required input when prompting is disabled."""
    with pytest.raises(SystemExit) as error:
        parse_runner_config([], interactive=False)

    assert error.value.code == 2


def test_main_runs_from_command_line_arguments(tmp_path, capsys):
    """Run the full entry point using only command-line arguments."""
    mesh_dir = tmp_path / "meshes"
    _write_triangle(mesh_dir / "1.obj")
    _write_triangle(mesh_dir / "2.obj", z_offset=0.1)
    output_root = tmp_path / "exports"

    exit_code = main(
        [
            "--mesh-dir-a",
            str(mesh_dir),
            "--thresholds-nm",
            "1",
            "--voxel-sizes-nm",
            "10",
            "--workers",
            "1",
            "--nm-per-native-unit",
            "1",
            "--output-dir",
            str(output_root),
        ]
    )

    assert exit_code == 0
    report_lines = capsys.readouterr().out.splitlines()
    report_path = Path(report_lines[-1].split(": ", 1)[1])
    assert report_path.is_file()
    assert report_path.parent.parent == output_root


@pytest.mark.parametrize("voxel_sizes", [[], [0.0], [-1.0]])
def test_run_config_rejects_invalid_voxel_sizes(voxel_sizes):
    """Reject empty, zero, and negative voxel sizes in the run config."""
    with pytest.raises(ValueError):
        RunConfig(
            thresholds_nm=[1.0],
            voxel_size_nm=voxel_sizes,
        )


def test_run_analysis_compares_unique_pairs_and_links_outputs(tmp_path):
    """Compare within one directory and validate the run report's CSV links."""
    mesh_dir = tmp_path / "meshes"
    _write_triangle(mesh_dir / "1.obj")
    _write_triangle(mesh_dir / "2.obj", z_offset=0.1)
    output_root = tmp_path / "exports"

    report_path = run_analysis(
        DataConfig(mesh_dir, nm_per_native_unit=1.0),
        _run_config(output_root),
    )

    assert report_path.is_file()
    assert report_path.parent.parent == output_root
    report = report_path.read_text(encoding="utf-8")
    assert "within one directory" in report
    assert "Potential mesh pairs:** 1" in report
    assert "No contacts were found" not in report

    artifacts = list(report_path.parent.glob("*.csv"))
    assert len(artifacts) == 2
    assert all(f"]({artifact.name})" in report for artifact in artifacts)
    summary_path = next(path for path in artifacts if path.name.startswith("threshold_sweep_summary"))
    with summary_path.open(newline="", encoding="utf-8") as handle:
        summary_rows = list(csv.DictReader(handle))
    assert summary_rows[0]["contacting_pairs"] == "1"
    assert summary_rows[0]["total_score_sum"] == "3"


def test_run_analysis_compares_across_directories_and_documents_empty_results(tmp_path):
    """Compare two directories and report a run with no contacts."""
    mesh_dir_a = tmp_path / "set-a"
    mesh_dir_b = tmp_path / "set-b"
    _write_triangle(mesh_dir_a / "1.obj")
    _write_triangle(mesh_dir_b / "2.obj", z_offset=100.0)
    output_root = tmp_path / "exports"

    report_path = run_analysis(
        DataConfig(mesh_dir_a, nm_per_native_unit=1.0),
        _run_config(output_root),
        DataConfig(mesh_dir_b, nm_per_native_unit=1.0),
    )

    report = report_path.read_text(encoding="utf-8")
    assert "across two directories" in report
    assert "Potential mesh pairs:** 1" in report
    assert "No contacts were found" in report
    summary_path = next(report_path.parent.glob("threshold_sweep_summary*.csv"))
    with summary_path.open(newline="", encoding="utf-8") as handle:
        summary_rows = list(csv.DictReader(handle))
    assert summary_rows[0]["contacting_pairs"] == "0"
