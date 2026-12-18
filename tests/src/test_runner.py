import csv
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

# These tests lock down the public CLI contract for the mesh analysis runner.
# They ensure default thresholds, output directories, and visualization options
# stay stable as the scientific pipeline evolves.
from config import DataConfig, RunConfig
from mainprocessing.contact.neuron_comp import NeuronComp
from preprocessing.cli import parse_runner_config
from preprocessing.mesh_io import get_all_mesh_paths
import runner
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
    data_config_a, data_config_b, run_config, visualization_config = parse_runner_config(
        ["--mesh-dir-a", str(mesh_dir)],
    )

    assert data_config_a.mesh_dir == mesh_dir
    assert data_config_b.mesh_dir == mesh_dir
    assert run_config.thresholds_nm == (25.0, 50.0, 75.0, 100.0)
    assert run_config.voxel_size_nm == (200.0, 400.0)
    assert run_config.output_dir == tmp_path / "exports" / "mesh-set"
    assert visualization_config.mode == "analyze"


def test_parser_prints_help_and_examples_when_mesh_directory_is_missing(capsys):
    """Print complete help and exit instead of prompting for the required path."""
    with pytest.raises(SystemExit) as error:
        parse_runner_config([])

    assert error.value.code == 2
    captured = capsys.readouterr()
    help_text = " ".join(captured.out.split())
    assert "--mesh-dir-a" in help_text
    assert "Examples:" in help_text
    assert "python src/runner.py --mesh-dir-a data/meshes/Dm4_meshes" in help_text
    assert "--mesh-dir-a is required" in captured.err


def test_parser_help_explains_options_defaults_and_comparison_modes(capsys):
    """Expose argparse help without requiring an input mesh directory."""
    with pytest.raises(SystemExit) as error:
        parse_runner_config(["--help"])

    assert error.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    for expected in (
        "-h, --help",
        "--mesh-dir-a",
        "--mesh-dir-b",
        "--thresholds-nm",
        "default: 25 50 75 100",
        "--voxel-sizes-nm",
        "--workers",
        "--nm-per-native-unit",
        "--output-dir",
        "--mode",
        "analyze-and-visualize",
        "--results-csv",
        "--top-by-area",
        "--top-by-score",
        "--body-pair",
        "--threshold-nm",
        "--ranking-scope",
        "--visualization-output-dir",
        "Examples:",
    ):
        assert expected in help_text


def test_parser_configures_existing_result_visualization(tmp_path):
    results_csv = tmp_path / "all_contacting_pairs.csv"
    mesh_dir_a = tmp_path / "mesh-a"
    mesh_dir_b = tmp_path / "mesh-b"

    data_config_a, data_config_b, _, visualization_config = parse_runner_config(
        [
            "--mode",
            "visualize",
            "--results-csv",
            str(results_csv),
            "--mesh-dir-a",
            str(mesh_dir_a),
            "--mesh-dir-b",
            str(mesh_dir_b),
            "--top-by-score",
            "4",
            "--ranking-scope",
            "per-threshold",
        ]
    )

    assert data_config_a.mesh_dir == mesh_dir_a
    assert data_config_b.mesh_dir == mesh_dir_b
    assert visualization_config.mode == "visualize"
    assert visualization_config.results_csv == results_csv
    assert visualization_config.selection == "score"
    assert visualization_config.top_n == 4
    assert visualization_config.ranking_scope == "per-threshold"


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--mode", "visualize", "--mesh-dir-a", "meshes"], "--results-csv is required"),
        (
            [
                "--mode",
                "visualize",
                "--results-csv",
                "results.csv",
                "--mesh-dir-a",
                "meshes",
                "--top-by-area",
                "0",
            ],
            "top-N must be a positive integer",
        ),
        (
            ["--mode", "analyze-and-visualize", "--mesh-dir-a", "meshes", "--body-pair", "1", "2"],
            "--body-pair and --threshold-nm must be provided together",
        ),
    ],
)
def test_parser_rejects_invalid_visualization_options(arguments, message):
    with pytest.raises(SystemExit) as error:
        parse_runner_config(arguments)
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


def test_main_analyzes_then_visualizes_contact_pair(tmp_path, capsys):
    mesh_dir = tmp_path / "meshes"
    _write_triangle(mesh_dir / "1.obj")
    _write_triangle(mesh_dir / "2.obj", z_offset=0.1)
    output_root = tmp_path / "exports"

    exit_code = main(
        [
            "--mode",
            "analyze-and-visualize",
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
    report_path = next(output_root.glob("run_*/run_report.md"))
    visualizations = list(report_path.parent.glob("contact_visualizations/*.html"))
    assert len(visualizations) == 1
    assert visualizations[0].is_file()
    assert visualizations[0].name in report_path.read_text(encoding="utf-8")


def test_main_visualizes_existing_results_without_running_analysis(tmp_path, monkeypatch):
    mesh_dir = tmp_path / "meshes"
    _write_triangle(mesh_dir / "1.obj")
    _write_triangle(mesh_dir / "2.obj", z_offset=0.1)
    results_csv = tmp_path / "all_contacting_pairs.csv"
    results_csv.write_text(
        "voxel_size_nm,threshold_nm,body_id_a,body_id_b,score,min_contact_area\n"
        "10,1,1,2,3,0.5\n",
        encoding="utf-8",
    )

    def fail_if_analysis_runs(*args, **kwargs):
        raise AssertionError("visualize mode must not run a new analysis")

    monkeypatch.setattr(runner, "run_analysis", fail_if_analysis_runs)
    output_dir = tmp_path / "visualizations"
    exit_code = runner.main(
        [
            "--mode",
            "visualize",
            "--results-csv",
            str(results_csv),
            "--mesh-dir-a",
            str(mesh_dir),
            "--body-pair",
            "1",
            "2",
            "--threshold-nm",
            "1",
            "--visualization-output-dir",
            str(output_dir),
        ]
    )

    assert exit_code == 0
    outputs = list(output_dir.glob("*.html"))
    assert len(outputs) == 1
    html = outputs[0].read_text(encoding="utf-8")
    assert "Contact 1-2 at 1 nm" in html
    assert "CSV minimum contact area" in html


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
        DataConfig(mesh_dir, nm_per_native_unit=1.0),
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
    assert "total_pair_min_area_nm2" in summary_rows[0]
    pairs_path = next(path for path in artifacts if path.name.startswith("all_contacting_pairs"))
    with pairs_path.open(newline="", encoding="utf-8") as handle:
        pair_rows = list(csv.DictReader(handle))
    assert "min_contact_area" in pair_rows[0]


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


def test_run_analysis_delegates_cross_directory_pairs_to_neuroncomp(tmp_path):
    """Run a contacting cross-set pair through NeuronComp and export its score."""
    mesh_dir_a = tmp_path / "set-a"
    mesh_dir_b = tmp_path / "set-b"
    _write_triangle(mesh_dir_a / "1.obj")
    _write_triangle(mesh_dir_b / "2.obj", z_offset=0.1)

    report_path = run_analysis(
        DataConfig(mesh_dir_a, nm_per_native_unit=1.0),
        _run_config(tmp_path / "exports"),
        DataConfig(mesh_dir_b, nm_per_native_unit=1.0),
    )

    summary_path = next(report_path.parent.glob("threshold_sweep_summary*.csv"))
    with summary_path.open(newline="", encoding="utf-8") as handle:
        summary_rows = list(csv.DictReader(handle))
    assert summary_rows[0]["contacting_pairs"] == "1"
    assert summary_rows[0]["total_score_sum"] == "3"
    assert summary_rows[0]["total_pair_min_area_nm2"]
    pairs_path = next(report_path.parent.glob("all_contacting_pairs*.csv"))
    with pairs_path.open(newline="", encoding="utf-8") as handle:
        pair_rows = list(csv.DictReader(handle))
    assert "min_contact_area" in pair_rows[0]


def test_neuroncomp_uses_the_second_directory_kdtrees_for_cross_comparison(
    tmp_path, monkeypatch
):
    """Load each cross-set KDTree from its own directory and compare through NeuronComp."""
    mesh_dir_a = tmp_path / "set-a"
    mesh_dir_b = tmp_path / "set-b"
    _write_triangle(mesh_dir_a / "1.obj")
    _write_triangle(mesh_dir_b / "2.obj", z_offset=0.1)

    comparison = NeuronComp(mesh_dir_a, mesh_dir_b, base_res=1.0)
    monkeypatch.setattr(
        comparison,
        "vertex_span_surface_area",
        lambda *_args, **_kwargs: (6.0, 2.0),
    )

    np.testing.assert_array_equal(
        comparison.meshtrees1[1].data,
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )
    np.testing.assert_allclose(
        comparison.meshtrees2[2].data,
        [[0.0, 0.0, 0.1], [1.0, 0.0, 0.1], [0.0, 1.0, 0.1]],
    )
    assert comparison.boxes_overlap(1, 2, margin=1.0)

    body_id_a, body_id_b, voxel_score, min_contact_area = (
        comparison.compare_pair_in_memory(
            1,
            2,
            threshold_native=1.0,
            voxel_size_nm=10.0,
        )
    )

    assert (body_id_a, body_id_b) == (1, 2)
    assert voxel_score == 3
    assert min_contact_area == 2.0


def test_neuroncomp_reuses_preloaded_meshes_for_identical_directories(tmp_path):
    """Avoid duplicate mesh, bounds, and KDTree preloads for self-comparisons."""
    mesh_dir = tmp_path / "same-set"
    _write_triangle(mesh_dir / "1.obj")
    _write_triangle(mesh_dir / "2.obj", z_offset=0.1)

    comparison = NeuronComp(mesh_dir, mesh_dir, base_res=1.0)

    assert comparison.meshpaths1 is comparison.meshpaths2
    assert comparison.mesh_verts1 is comparison.mesh_verts2
    assert comparison.meshbounds1 is comparison.meshbounds2
    assert comparison.meshtrees1 is comparison.meshtrees2


def test_get_all_mesh_paths_validates_directories_and_numeric_meshes(tmp_path):
    """Keep optional mesh-set handling and directory checks in preprocessing."""
    assert get_all_mesh_paths(None) == {}

    missing_directory = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        get_all_mesh_paths(missing_directory)

    mesh_file = tmp_path / "not-a-directory.obj"
    mesh_file.write_text("v 0 0 0\n", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        get_all_mesh_paths(mesh_file)

    empty_directory = tmp_path / "empty"
    empty_directory.mkdir()
    with pytest.raises(ValueError, match="No OBJ meshes"):
        get_all_mesh_paths(empty_directory)
