import argparse
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from config import DataConfig, RunConfig, VisualizationConfig


def build_runner_argument_parser() -> argparse.ArgumentParser:
    """Create the argument parser for local mesh comparison and visualization.

    Returns:
        An ``ArgumentParser`` containing mesh paths, sweep settings, execution
        options, and output-directory arguments.
    """
    parser = argparse.ArgumentParser(
        description="Analyze local OBJ mesh contacts or visualize saved contact results.",
        epilog=(
            "Examples:\n"
            "  python src/runner.py --mesh-dir-a data/meshes/Dm4_meshes "
            "--mesh-dir-b data/meshes/L3_meshes "
            "--thresholds-nm 25 50 100 --voxel-sizes-nm 200 400\n\n"
            "  python src/runner.py --mode visualize --results-csv results/all_contacting_pairs.csv "
            "--mesh-dir-a data/meshes/Dm4_meshes --mesh-dir-b data/meshes/L3_meshes "
            "--top-by-area 10\n\n"
            "  python src/runner.py --mode analyze-and-visualize "
            "--mesh-dir-a data/meshes/Dm4_meshes --mesh-dir-b data/meshes/L3_meshes\n\n"
            "When --mesh-dir-b is omitted, the runner compares meshes within "
            "mesh-dir-a."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        # Explicitly keep the standard -h/--help action enabled.
        add_help=True,
    )
    parser.add_argument(
        "--mesh-dir-a",
        metavar="DIR",
        help="Directory containing the first set of numeric-body-ID OBJ meshes.",
    )
    parser.add_argument(
        "--mesh-dir-b",
        metavar="DIR",
        help="Second set of numeric-body-ID OBJ meshes (default: same as --mesh-dir-a).",
    )
    parser.add_argument(
        "--mode",
        choices=("analyze", "visualize", "analyze-and-visualize"),
        default="analyze",
        help="Execution mode (default: analyze).",
    )
    parser.add_argument(
        "--results-csv",
        metavar="CSV",
        help="Existing all_contacting_pairs CSV (required in visualize mode).",
    )
    parser.add_argument(
        "--thresholds-nm",
        type=float,
        nargs="+",
        default=None,
        metavar="NM",
        help="One or more contact thresholds in nm (default: 25 50 75 100).",
    )
    parser.add_argument(
        "--voxel-sizes-nm",
        type=float,
        nargs="+",
        default=None,
        metavar="NM",
        help="One or more voxel sizes in nm (default: 200 400).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="Maximum number of worker threads (default: 8).",
    )
    parser.add_argument(
        "--nm-per-native-unit",
        type=float,
        default=8.0,
        help="Coordinate scale in nm per native mesh unit (default: 8).",
    )
    parser.add_argument(
        "--output-dir",
        metavar="DIR",
        help="Output root (default: a named directory under mesh-dir-a's sibling exports directory).",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--top-by-area",
        type=int,
        metavar="N",
        help="Visualize the top N pairs ranked by min_contact_area.",
    )
    selection.add_argument(
        "--top-by-score",
        type=int,
        metavar="N",
        help="Visualize the top N pairs ranked by voxel score.",
    )
    selection.add_argument(
        "--body-pair",
        type=int,
        nargs=2,
        metavar=("BODY_ID_A", "BODY_ID_B"),
        help="Visualize one body-ID pair; requires --threshold-nm.",
    )
    parser.add_argument(
        "--threshold-nm",
        type=float,
        help="Threshold for --body-pair, in nm.",
    )
    parser.add_argument(
        "--ranking-scope",
        choices=("global", "per-threshold"),
        default="global",
        help=(
            "Rank top-N selections globally or per threshold; score ranking "
            "also groups per voxel size (default: global)."
        ),
    )
    parser.add_argument(
        "--visualization-output-dir",
        metavar="DIR",
        help="Directory for generated visualization HTML files.",
    )
    return parser


def parse_runner_config(
    argv: Sequence[str] | None = None,
) -> tuple[DataConfig, DataConfig, RunConfig, VisualizationConfig]:
    """Parse analysis and visualization options.

    Optional run settings use established defaults. Analysis requires
    ``--mesh-dir-a``; the second mesh directory defaults to the first.

    Args:
        argv: Optional command-line argument sequence; defaults to ``sys.argv``.

    Returns:
        Both mesh configs, run config, and visualization configuration.

    Raises:
        SystemExit: If required command-line arguments are missing or invalid.
    """
    parser = build_runner_argument_parser()
    arguments = parser.parse_args(argv)

    if not arguments.mesh_dir_a:
        parser.print_help()
        parser.exit(2, f"{parser.prog}: error: --mesh-dir-a is required\n")

    if arguments.mode == "visualize" and arguments.results_csv is None:
        parser.error("--results-csv is required when --mode visualize")
    if arguments.mode != "visualize" and arguments.results_csv is not None:
        parser.error("--results-csv can only be used with --mode visualize")

    if (arguments.body_pair is None) != (arguments.threshold_nm is None):
        parser.error("--body-pair and --threshold-nm must be provided together")
    if arguments.body_pair is not None and arguments.ranking_scope != "global":
        parser.error("--ranking-scope only applies to top-N selections")

    selection_options_used = (
        arguments.top_by_area is not None
        or arguments.top_by_score is not None
        or arguments.body_pair is not None
        or arguments.ranking_scope != "global"
        or arguments.visualization_output_dir is not None
    )
    if arguments.mode == "analyze" and selection_options_used:
        parser.error(
            "visualization options require --mode visualize or --mode analyze-and-visualize"
        )

    top_n = (
        arguments.top_by_area
        if arguments.top_by_area is not None
        else arguments.top_by_score
        if arguments.top_by_score is not None
        else 10
    )
    if top_n < 1:
        parser.error("top-N must be a positive integer")
    if arguments.threshold_nm is not None and (
        not np.isfinite(arguments.threshold_nm) or arguments.threshold_nm < 0
    ):
        parser.error("--threshold-nm must be finite and non-negative")

    mesh_dir_a = Path(arguments.mesh_dir_a)
    mesh_dir_b = Path(arguments.mesh_dir_b) if arguments.mesh_dir_b else mesh_dir_a
    data_config_a = DataConfig(
        mesh_dir=mesh_dir_a,
        nm_per_native_unit=arguments.nm_per_native_unit,
    )
    data_config_b = DataConfig(
        mesh_dir=mesh_dir_b,
        nm_per_native_unit=arguments.nm_per_native_unit,
    )

    # Keep established sweep defaults when the corresponding CLI options are omitted.
    thresholds_nm = arguments.thresholds_nm or (25.0, 50.0, 75.0, 100.0)
    voxel_sizes_nm = arguments.voxel_sizes_nm or (200.0, 400.0)

    if arguments.output_dir is None:
        # Separate default roots by mesh-set names; runner adds a unique run folder below.
        output_name = data_config_a.mesh_dir.name
        if (
            data_config_a.mesh_dir.expanduser().resolve()
            != data_config_b.mesh_dir.expanduser().resolve()
        ):
            output_name += "_" + data_config_b.mesh_dir.name
        output_dir = data_config_a.mesh_dir.parent / "exports" / output_name
    else:
        output_dir = arguments.output_dir

    run_config = RunConfig(
        thresholds_nm=thresholds_nm,
        voxel_size_nm=voxel_sizes_nm,
        workers=arguments.workers,
        output_dir=output_dir,
    )
    visualization_config = VisualizationConfig(
        mode=arguments.mode,
        results_csv=Path(arguments.results_csv) if arguments.results_csv else None,
        selection=(
            "pair"
            if arguments.body_pair is not None
            else "score"
            if arguments.top_by_score is not None
            else "area"
        ),
        top_n=top_n,
        body_pair=tuple(arguments.body_pair)
        if arguments.body_pair is not None
        else None,
        threshold_nm=arguments.threshold_nm,
        ranking_scope=arguments.ranking_scope,
        output_dir=(
            Path(arguments.visualization_output_dir)
            if arguments.visualization_output_dir is not None
            else None
        ),
    )
    return data_config_a, data_config_b, run_config, visualization_config
