"""Configurable local mesh-comparison runner."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.spatial import KDTree

if __package__:
    from . import postproc, preproc
    from .config import DataConfig, RunConfig
    from .my_methods import NeuronProcessing
else:
    import postproc
    import preproc
    from config import DataConfig, RunConfig
    from my_methods import NeuronProcessing


@dataclass(slots=True)
class _Mesh:
    body_id: int
    path: Path
    vertices: np.ndarray
    faces: np.ndarray
    bounds: tuple[np.ndarray, np.ndarray]
    tree: KDTree


def _load_meshes(data_config: DataConfig) -> dict[int, _Mesh]:
    mesh_directory = data_config.mesh_dir.expanduser().resolve()
    if not mesh_directory.exists():
        raise FileNotFoundError(f"Mesh directory not found: {mesh_directory}")
    if not mesh_directory.is_dir():
        raise NotADirectoryError(f"Mesh path is not a directory: {mesh_directory}")

    mesh_paths = preproc.get_all_mesh_paths(mesh_directory)
    if not mesh_paths:
        raise ValueError(f"No OBJ meshes with numeric body IDs found in {mesh_directory}")

    meshes: dict[int, _Mesh] = {}
    for body_id, path_string in sorted(mesh_paths.items()):
        path = Path(path_string)
        vertices, faces = preproc.load_obj_mesh(path)
        vertices = np.asarray(vertices, dtype=np.float32)
        meshes[body_id] = _Mesh(
            body_id=body_id,
            path=path,
            vertices=vertices,
            faces=faces,
            bounds=(vertices.min(axis=0), vertices.max(axis=0)),
            tree=KDTree(vertices, balanced_tree=True),
        )
    return meshes


def _boxes_overlap(
    bounds_a: tuple[np.ndarray, np.ndarray],
    bounds_b: tuple[np.ndarray, np.ndarray],
    margin: float,
) -> bool:
    minimum_a, maximum_a = bounds_a
    minimum_b, maximum_b = bounds_b
    return bool(
        np.all(minimum_a - margin <= maximum_b)
        and np.all(minimum_b - margin <= maximum_a)
    )


def _shared_voxel_score(
    vertices_a: np.ndarray,
    vertices_b: np.ndarray,
    voxel_size_native: float,
) -> int:
    voxel_counts: list[dict[tuple[int, int, int], int]] = []
    for vertices in (vertices_a, vertices_b):
        indices, counts = np.unique(
            np.floor(vertices / voxel_size_native).astype(np.int64),
            axis=0,
            return_counts=True,
        )
        voxel_counts.append(
            {
                tuple(int(axis_index) for axis_index in index): int(count)
                for index, count in zip(indices, counts)
            }
        )
    counts_a, counts_b = voxel_counts
    return sum(
        min(count, counts_b[index])
        for index, count in counts_a.items()
        if index in counts_b
    )


def _compare_pair(
    mesh_a: _Mesh,
    mesh_b: _Mesh,
    processing: NeuronProcessing,
    threshold_nm: float,
    threshold_native: float,
    voxel_sizes_nm: tuple[float, ...],
) -> list[dict[str, int | float]]:
    distances_a, _ = mesh_b.tree.query(
        mesh_a.vertices,
        k=1,
        distance_upper_bound=threshold_native,
    )
    adjacent_indices_a = np.flatnonzero(np.isfinite(distances_a))
    if not len(adjacent_indices_a):
        return []

    distances_b, _ = mesh_a.tree.query(
        mesh_b.vertices,
        k=1,
        distance_upper_bound=threshold_native,
    )
    adjacent_indices_b = np.flatnonzero(np.isfinite(distances_b))
    if not len(adjacent_indices_b):
        return []

    contact_area_nm2 = processing.contact_area_adj_vert(
        ((mesh_a.vertices, mesh_a.faces), (mesh_b.vertices, mesh_b.faces)),
        (adjacent_indices_a, adjacent_indices_b),
    )
    adjacent_vertices_a = mesh_a.vertices[adjacent_indices_a]
    adjacent_vertices_b = mesh_b.vertices[adjacent_indices_b]
    records: list[dict[str, int | float]] = []
    for voxel_size_nm in voxel_sizes_nm:
        voxel_size_native = processing.get_native_units(voxel_size_nm)
        score = _shared_voxel_score(
            adjacent_vertices_a,
            adjacent_vertices_b,
            voxel_size_native,
        )
        if score > 0 or contact_area_nm2 > 0:
            records.append(
                {
                    "voxel_size_nm": voxel_size_nm,
                    "threshold_nm": threshold_nm,
                    "body_id_a": mesh_a.body_id,
                    "body_id_b": mesh_b.body_id,
                    "score": score,
                    "max_contact_area": contact_area_nm2,
                }
            )
    return records


def _pair_batches(
    meshes_a: dict[int, _Mesh],
    meshes_b: dict[int, _Mesh],
    *,
    same_directory: bool,
    threshold_native: float,
    batch_size: int,
) -> Iterator[list[tuple[_Mesh, _Mesh]]]:
    ordered_a = [meshes_a[body_id] for body_id in sorted(meshes_a)]
    if same_directory:
        possible_pairs = combinations(ordered_a, 2)
    else:
        ordered_b = [meshes_b[body_id] for body_id in sorted(meshes_b)]
        possible_pairs = product(ordered_a, ordered_b)

    batch: list[tuple[_Mesh, _Mesh]] = []
    for mesh_a, mesh_b in possible_pairs:
        if not _boxes_overlap(mesh_a.bounds, mesh_b.bounds, threshold_native):
            continue
        batch.append((mesh_a, mesh_b))
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _create_run_directory(output_root: Path, started_at: datetime) -> Path:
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
    """Run a local mesh sweep and return the generated Markdown report path."""
    started_at = datetime.now().astimezone()
    if (
        data_config_b is not None
        and data_config_a.nm_per_native_unit != data_config_b.nm_per_native_unit
    ):
        raise ValueError("Both mesh directories must use the same nm_per_native_unit")

    meshes_a = _load_meshes(data_config_a)
    if data_config_b is None:
        same_directory = True
        meshes_b = meshes_a
        report_mesh_dirs = (data_config_a.mesh_dir,)
        report_mesh_counts = (len(meshes_a),)
    elif (
        data_config_a.mesh_dir.expanduser().resolve()
        == data_config_b.mesh_dir.expanduser().resolve()
    ):
        same_directory = True
        meshes_b = meshes_a
        report_mesh_dirs = (data_config_a.mesh_dir,)
        report_mesh_counts = (len(meshes_a),)
    else:
        same_directory = False
        meshes_b = _load_meshes(data_config_b)
        report_mesh_dirs = (data_config_a.mesh_dir, data_config_b.mesh_dir)
        report_mesh_counts = (len(meshes_a), len(meshes_b))

    total_pairs = (
        len(meshes_a) * (len(meshes_a) - 1) // 2
        if same_directory
        else len(meshes_a) * len(meshes_b)
    )
    processing = NeuronProcessing(base_res=data_config_a.nm_per_native_unit)
    all_contact_records: list[dict[str, int | float]] = []
    candidate_pairs_by_threshold: dict[float, int] = {}
    batch_size = max(run_config.workers * 4, 1)

    print(f"\nTotal potential pairwise combinations: {total_pairs:,}")
    for threshold_nm in run_config.thresholds_nm:
        threshold_native = data_config_a.to_native_unit(threshold_nm)
        candidate_count = 0
        print(f"\n[Threshold: {threshold_nm:g} nm] Querying candidate pairs...")

        with ThreadPoolExecutor(max_workers=run_config.workers) as pool:
            for batch in _pair_batches(
                meshes_a,
                meshes_b,
                same_directory=same_directory,
                threshold_native=threshold_native,
                batch_size=batch_size,
            ):
                candidate_count += len(batch)
                futures = [
                    pool.submit(
                        _compare_pair,
                        mesh_a,
                        mesh_b,
                        processing,
                        threshold_nm,
                        threshold_native,
                        run_config.voxel_size_nm,
                    )
                    for mesh_a, mesh_b in batch
                ]
                for future in as_completed(futures):
                    all_contact_records.extend(future.result())

        candidate_pairs_by_threshold[threshold_nm] = candidate_count
        print(
            f"  -> Queried {candidate_count:,} candidates; "
            f"{sum(record['threshold_nm'] == threshold_nm for record in all_contact_records):,} "
            "contact records at this threshold."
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
    """Parse command-line options and run the configured comparison."""
    data_config_a, data_config_b, run_config = preproc.parse_runner_config(argv)
    run_analysis(data_config_a, run_config, data_config_b)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
