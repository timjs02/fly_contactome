"""Configurable local mesh-comparison runner."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from itertools import combinations, product
from pathlib import Path

import postproc
import preproc
from config import DataConfig, RunConfig, VisualizationConfig
from mainproc import NeuronComp

# sdsdsf

def _pair_batches(
    comparison: NeuronComp,
    mesh_ids_a: Sequence[int],
    mesh_ids_b: Sequence[int],
    *,
    same_directory: bool,
    threshold_native: float,
    batch_size: int,
) -> Iterator[list[tuple[int, int]]]:
    """Yield bounded groups of pairs whose existing AABBs overlap.

    Args:
        comparison: Preloaded comparison object providing mesh bounds.
        mesh_ids_a: Body IDs in the first mesh set.
        mesh_ids_b: Body IDs in the second mesh set.
        same_directory: Use unique unordered pairs for a self-comparison.
        threshold_native: Bounding-box margin in mesh-native units.
        batch_size: Maximum number of candidate pairs yielded at once.

    Yields:
        Batches of body-ID pairs that pass the existing AABB test.
    """
    ordered_a = sorted(mesh_ids_a)
    if same_directory:
        possible_pairs = combinations(ordered_a, 2)
    else:
        possible_pairs = product(ordered_a, sorted(mesh_ids_b))

    batch: list[tuple[int, int]] = []
    # The expensive mesh-comparison work is only worth scheduling for pairs whose
    # axis-aligned bounding boxes already overlap in the native coordinate frame.
    # This cheap pruning step avoids submitting a large number of irrelevant jobs to
    # the thread pool while still preserving the exact geometry checks later.
    for body_id_a, body_id_b in possible_pairs:
        # Reuse NeuronComp's precomputed bounds and pruning rule before scheduling work.
        if not comparison.boxes_overlap(body_id_a, body_id_b, threshold_native):
            continue
        batch.append((body_id_a, body_id_b))
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _create_run_directory(output_root: Path, started_at: datetime) -> Path:
    """Create a unique timestamped run directory under ``output_root``.

    A numeric suffix handles simultaneous runs that receive the same timestamp.
    """
    output_root.mkdir(parents=True, exist_ok=True)
    name = f"run_{started_at.strftime('%Y%m%d_%H%M%S_%f')}"
    run_directory = output_root / name
    suffix = 1
    while run_directory.exists():
        run_directory = output_root / f"{name}_{suffix}"
        suffix += 1
    run_directory.mkdir()
    return run_directory


def run_analysis(
    data_config_a: DataConfig,
    run_config: RunConfig,
    data_config_b: DataConfig,
    *,
    visualization_config: VisualizationConfig | None = None,
) -> Path:
    """Run the local mesh sweep with `NeuronComp` and return its report path.

    This function validates the shared coordinate scale and lets
    ``NeuronComp`` discover and preload the OBJ meshes, bounds, and KDTrees.
    It then generates either unique pairs within one directory or cross-set
    pairs, prunes them with ``NeuronComp.boxes_overlap()``, and submits
    bounded batches to ``NeuronComp.compare_pair_in_memory()`` for every
    threshold and voxel size. The existing comparison method supplies both
    the voxel score and minimum vertex-span area estimate (the smaller of the
    two neurons' estimates). Finally, this function
    writes the per-run CSV outputs and Markdown report with artifact links.
    When ``visualization_config`` is provided, selected pair CSV records are
    visualized before the report is written and those HTML files are linked.

    Args:
        data_config_a: First mesh directory and shared coordinate scale.
        run_config: Thresholds, voxel sizes, worker count, and output root.
        data_config_b: Second mesh directory; use the same directory for both
            configs to compare meshes within one directory.
        visualization_config: Optional selection and output settings for
            visualizing this run's generated pair CSV.

    Returns:
        Path to the generated Markdown run report.

    Raises:
        ValueError: If mesh directories use different coordinate scales, a
            directory contains no supported OBJ meshes, or configuration is invalid.
        FileNotFoundError: If a mesh directory or referenced mesh file is missing.
        NotADirectoryError: If a configured mesh path is not a directory.
        Errors from mesh parsing, comparisons, or output writing propagate.
    """
    started_at = datetime.now().astimezone()
    if data_config_a.nm_per_native_unit != data_config_b.nm_per_native_unit:
        raise ValueError("Both mesh directories must use the same nm_per_native_unit")

    resolved_dir_a = data_config_a.mesh_dir.expanduser().resolve()
    resolved_dir_b = data_config_b.mesh_dir.expanduser().resolve()
    same_directory = resolved_dir_a == resolved_dir_b

    comparison = NeuronComp(
        meshdir1=resolved_dir_a,
        meshdir2=resolved_dir_b,
        base_res=data_config_a.nm_per_native_unit,
        run_conf=run_config,
    )
    mesh_ids_a = sorted(comparison.meshpaths1)
    mesh_ids_b = sorted(comparison.meshpaths2)

    report_mesh_dirs = (
        (data_config_a.mesh_dir,)
        if same_directory
        else (data_config_a.mesh_dir, data_config_b.mesh_dir)
    )
    report_mesh_counts = (
        (len(mesh_ids_a),)
        if same_directory
        else (len(mesh_ids_a), len(mesh_ids_b))
    )
    total_pairs = (
        len(mesh_ids_a) * (len(mesh_ids_a) - 1) // 2
        if same_directory
        else len(mesh_ids_a) * len(mesh_ids_b)
    )
    all_contact_records: list[dict[str, int | float]] = []
    candidate_pairs_by_threshold: dict[float, int] = {}
    # A modest batch size keeps the thread pool busy without creating one future per
    # possible body pair in extremely large mesh directories.
    batch_size = max(run_config.workers * 4, 1)

    # The outer loop walks the requested contact thresholds in order so the CSV and
    # report output stay interpretable and follow the same scientific sweep.
    print(f"\nTotal potential pairwise combinations: {total_pairs:,}")
    for threshold_nm in run_config.thresholds_nm:
        threshold_native = comparison.get_native_units(threshold_nm)
        candidate_count = 0
        contacts_at_threshold = 0
        print(f"\n[Threshold: {threshold_nm:g} nm] Querying candidate pairs...")

        with ThreadPoolExecutor(max_workers=run_config.workers) as pool:
            for batch in _pair_batches(
                comparison,
                mesh_ids_a,
                mesh_ids_b,
                same_directory=same_directory,
                threshold_native=threshold_native,
                batch_size=batch_size,
            ):
                candidate_count += len(batch)
                # Bound outstanding futures so large mesh sets do not allocate one task per pair.
                # Map each future to its own pair and voxel size: the loop
                # variables alone would mislabel every record except the last
                # pair of the batch once futures complete out of order.
                futures = {
                    pool.submit(
                        comparison.compare_pair_in_memory,
                        body_id_a,
                        body_id_b,
                        threshold_nm,
                        voxel_size_nm,
                        run_config.analysis_criteria,
                    ): (body_id_a, body_id_b, voxel_size_nm)
                    for body_id_a, body_id_b in batch
                    for voxel_size_nm in run_config.voxel_size_nm
                }
                for future in as_completed(futures):
                    body_id_a, body_id_b, voxel_size_nm = futures[future]
                    result = future.result()
                    voxel_score = result.get("total_contact_score", 0)
                    min_contact_area = result.get("min_area", 0.0)
                    if voxel_score > 0 or min_contact_area > 0:
                        contacts_at_threshold += 1
                        all_contact_records.append(
                            {
                                "voxel_size_nm": voxel_size_nm,
                                "threshold_nm": threshold_nm,
                                "body_id_a": body_id_a,
                                "body_id_b": body_id_b,
                                "score": voxel_score,
                                "min_contact_area": min_contact_area,
                            }
                        )

        candidate_pairs_by_threshold[threshold_nm] = candidate_count
        print(
            f"  -> Queried {candidate_count:,} candidates; "
            f"found {contacts_at_threshold:,} contacting pair/voxel combinations."
        )

    all_contact_records.sort(
        key=lambda record: (
            record["threshold_nm"],
            record["voxel_size_nm"],
            record["body_id_a"],
            record["body_id_b"],
        )
    )
    finished_at = datetime.now().astimezone()
    run_directory = _create_run_directory(run_config.output_dir, started_at)
    artifacts = postproc.comparison_report(
        run_directory,
        all_contact_records,
        include_empty=True,
        thresholds_nm=run_config.thresholds_nm,
        voxel_sizes_nm=run_config.voxel_size_nm,
    )
    if visualization_config is not None and not all_contact_records:
        print("No contact records to visualize; skipping automatic visualizations.")
    elif visualization_config is not None:
        pairs_csv = next(
            (Path(path) for path in artifacts if Path(path).name.startswith("all_contacting_pairs")),
            None,
        )
        if pairs_csv is None:
            raise FileNotFoundError("Analysis did not produce an all_contacting_pairs CSV")
        visualization_dir = (
            visualization_config.output_dir
            if visualization_config.output_dir is not None
            else run_directory / "contact_visualizations"
        )
        artifacts.extend(
            postproc.visualize_contact_results(
                pairs_csv,
                data_config_a.mesh_dir,
                data_config_b.mesh_dir,
                nm_per_native_unit=data_config_a.nm_per_native_unit,
                output_dir=visualization_dir,
                selection=visualization_config.selection,
                top_n=visualization_config.top_n,
                body_pair=visualization_config.body_pair,
                threshold_nm=visualization_config.threshold_nm,
                ranking_scope=visualization_config.ranking_scope,
            )
        )
    report_path = postproc.write_run_document(
        run_directory / "run_report.md",
        mesh_dirs=report_mesh_dirs,
        mesh_counts=report_mesh_counts,
        thresholds_nm=run_config.thresholds_nm,
        voxel_sizes_nm=run_config.voxel_size_nm,
        nm_per_native_unit=data_config_a.nm_per_native_unit,
        workers=run_config.workers,
        total_pairs=total_pairs,
        candidate_pairs_by_threshold=candidate_pairs_by_threshold,
        contact_records=len(all_contact_records),
        started_at=started_at,
        finished_at=finished_at,
        artifacts=artifacts,
    )
    print(f"Run documentation written to: {report_path}")
    return report_path


def main(argv: list[str] | None = None) -> int:
    """Parse options, run the mesh sweep, and write its linked run report.

    The parser accepts mesh directories and analysis settings from the command
    line. If the required first directory is missing, it prints the full help
    message and examples before exiting. Parsed arguments become the project's
    ``DataConfig`` and ``RunConfig`` objects. Those configs drive
    ``NeuronComp`` mesh loading, within-directory or cross-directory pair
    selection, bounded AABB-pruned comparisons, CSV export, and a timestamped
    Markdown report linking to the run's outputs.

    Args:
        argv: Optional command-line arguments; ``None`` uses ``sys.argv``.

    Returns:
        Zero after the run and its documentation complete successfully.

    Raises:
        SystemExit: If argument parsing fails or required input is unavailable.
        Errors from configuration, comparisons, or output generation propagate.
    """
    data_config_a, data_config_b, run_config, visualization_config = (
        preproc.parse_runner_config(argv)
    )
    if visualization_config.mode == "visualize":
        if visualization_config.results_csv is None:
            raise ValueError("--results-csv is required in visualize mode")
        output_dir = (
            visualization_config.output_dir
            if visualization_config.output_dir is not None
            else visualization_config.results_csv.parent / "contact_visualizations"
        )
        outputs = postproc.visualize_contact_results(
            visualization_config.results_csv,
            data_config_a.mesh_dir,
            data_config_b.mesh_dir,
            nm_per_native_unit=data_config_a.nm_per_native_unit,
            output_dir=output_dir,
            selection=visualization_config.selection,
            top_n=visualization_config.top_n,
            body_pair=visualization_config.body_pair,
            threshold_nm=visualization_config.threshold_nm,
            ranking_scope=visualization_config.ranking_scope,
        )
        for output_path in outputs:
            print(f"Visualization written to: {output_path}")
    else:
        # The analysis pass writes the threshold sweep outputs first; the optional
        # visualization mode can then select a subset of those records for the HTML
        # figures without re-running the expensive geometry search.
        run_analysis(
            data_config_a,
            run_config,
            data_config_b,
            visualization_config=(
                visualization_config
                if visualization_config.mode == "analyze-and-visualize"
                else None
            ),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
