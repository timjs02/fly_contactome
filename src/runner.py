"""Configurable local mesh-comparison runner."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from itertools import combinations, product
from pathlib import Path

if __package__:
    from . import postproc, preproc
    from .config import DataConfig, RunConfig
    from .my_methods import NeuronComp
else:
    import postproc
    import preproc
    from config import DataConfig, RunConfig
    from my_methods import NeuronComp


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
    data_config_b: DataConfig | None = None,
) -> Path:
    """Run the local mesh sweep with `NeuronComp` and return its report path.

    This function validates the shared coordinate scale and lets
    ``NeuronComp`` discover and preload the OBJ meshes, bounds, and KDTrees.
    It then generates either unique pairs within one directory or cross-set
    pairs, prunes them with ``NeuronComp.boxes_overlap()``, and submits
    bounded batches to ``NeuronComp.compare_pair_in_memory()`` for every
    threshold and voxel size. The existing comparison method supplies both
    the voxel score and vertex-span area estimate. Finally, this function
    writes the per-run CSV outputs and Markdown report with artifact links.

    Args:
        data_config_a: First mesh directory and shared coordinate scale.
        run_config: Thresholds, voxel sizes, worker count, and output root.
        data_config_b: Optional second directory for cross-directory comparisons.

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
    if (
        data_config_b is not None
        and data_config_a.nm_per_native_unit != data_config_b.nm_per_native_unit
    ):
        raise ValueError("Both mesh directories must use the same nm_per_native_unit")

    resolved_dir_a = data_config_a.mesh_dir.expanduser().resolve()
    resolved_dir_b = (
        data_config_b.mesh_dir.expanduser().resolve()
        if data_config_b is not None
        else resolved_dir_a
    )
    same_directory = resolved_dir_a == resolved_dir_b

    comparison = NeuronComp(
        meshdir1=resolved_dir_a,
        meshdir2=resolved_dir_b,
        base_res=data_config_a.nm_per_native_unit,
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
    batch_size = max(run_config.workers * 4, 1)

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
                futures = {
                    pool.submit(
                        comparison.compare_pair_in_memory,
                        body_id_a,
                        body_id_b,
                        threshold_native,
                        voxel_size_nm,
                    ): voxel_size_nm
                    for body_id_a, body_id_b in batch
                    for voxel_size_nm in run_config.voxel_size_nm
                }
                for future in as_completed(futures):
                    body_id_a, body_id_b, voxel_score, max_contact_area = future.result()
                    if voxel_score > 0 or max_contact_area > 0:
                        contacts_at_threshold += 1
                        all_contact_records.append(
                            {
                                "voxel_size_nm": futures[future],
                                "threshold_nm": threshold_nm,
                                "body_id_a": body_id_a,
                                "body_id_b": body_id_b,
                                "score": voxel_score,
                                "max_contact_area": max_contact_area,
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
    line, prompting for the required first directory only when it is missing
    and interactive input is available. Parsed arguments become the project's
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
    data_config_a, data_config_b, run_config = preproc.parse_runner_config(argv)
    run_analysis(data_config_a, run_config, data_config_b)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
