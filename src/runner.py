"""Minimal local mesh-comparison runner.

Loads OBJ meshes from one or two directories, compares every pair whose
bounding boxes overlap at each requested contact threshold, and writes a
single timestamped CSV of contact records.

Example:
    python src/runner.py --mesh-dir-a data/meshes/dm4 --mesh-dir-b data/meshes/l3

    python src/runner.py --mesh-dir-a data/meshes/dm4 --thresholds-nm 25 50 100
"""

from __future__ import annotations

import argparse
from itertools import combinations, product
from pathlib import Path

from mainprocessing.contact.neuron_comp import NeuronComp
from postprocessing.reporting.export import export_to_csv
from preprocessing import mesh_io

ANALYSIS_CRITERIA = ["shared_voxel_score", "min_vertex_span_area"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse runner options from ``argv`` (or ``sys.argv``)."""
    parser = argparse.ArgumentParser(
        description="Compare OBJ neuron meshes for physical contacts."
    )
    parser.add_argument(
        "--mesh-dir-a",
        required=True,
        type=Path,
        help="directory containing numeric-ID OBJ meshes (cohort A)",
    )
    parser.add_argument(
        "--mesh-dir-b",
        type=Path,
        default=None,
        help="second mesh directory; omit to compare meshes within cohort A",
    )
    parser.add_argument(
        "--thresholds-nm",
        type=float,
        nargs="+",
        default=[50.0],
        help="contact distance thresholds in nanometres",
    )
    parser.add_argument(
        "--voxel-sizes-nm",
        type=float,
        nargs="+",
        default=[200.0],
        help="voxel side lengths for the shared-voxel score, in nanometres",
    )
    parser.add_argument(
        "--base-res",
        type=float,
        default=8.0,
        help="nanometres per native coordinate unit",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/results"),
        help="directory for the timestamped results CSV",
    )
    return parser.parse_args(argv)


def run_analysis(
    mesh_dir_a: Path,
    mesh_dir_b: Path | None,
    thresholds_nm: list[float],
    voxel_sizes_nm: list[float],
    base_res: float,
    output_dir: Path,
) -> Path:
    """Compare mesh pairs and write one CSV of contact records.

    Returns the path to the written CSV.
    """
    resolved_a = Path(mesh_dir_a).expanduser().resolve()
    resolved_b = (
        Path(mesh_dir_b).expanduser().resolve()
        if mesh_dir_b is not None
        else resolved_a
    )
    same_directory = resolved_a == resolved_b

    comparison = NeuronComp(
        load_dir=True,
        meshdirs=[resolved_a, resolved_b],
        same_type=same_directory,
        base_res=base_res,
    )
    ids_a = sorted(mesh_io.get_all_mesh_paths(resolved_a))
    pairs = (
        list(combinations(ids_a, 2))
        if same_directory
        else list(product(ids_a, sorted(mesh_io.get_all_mesh_paths(resolved_b))))
    )
    if not pairs:
        raise ValueError(
            f"Not enough meshes to compare: {len(ids_a)} in {resolved_a}"
            + (f", {len(mesh_io.get_all_mesh_paths(resolved_b))} in {resolved_b}" if not same_directory else "")
        )

    records: list[dict[str, int | float]] = []
    for threshold_nm in thresholds_nm:
        threshold_native = comparison.get_native_units(threshold_nm)
        compared = 0
        for body_id_a, body_id_b in pairs:
            if not comparison.boxes_overlap(body_id_a, body_id_b, threshold_native):
                continue
            for voxel_size_nm in voxel_sizes_nm:
                results = comparison.compare_pair_in_memory(
                    body_id_a,
                    body_id_b,
                    threshold_nm,
                    voxel_size_nm,
                    ANALYSIS_CRITERIA,
                )
                records.append(
                    {
                        "threshold_nm": threshold_nm,
                        "voxel_size_nm": voxel_size_nm,
                        "body_id_a": body_id_a,
                        "body_id_b": body_id_b,
                        "shared_voxel_score": results.get("shared_voxel_score", 0.0),
                        "min_contact_area": results.get("min_area", 0.0),
                    }
                )
            compared += 1
        print(f"[{threshold_nm:g} nm] compared {compared} overlapping pairs")

    csv_path = export_to_csv(
        records,
        output_dir,
        filename="all_contacting_pairs.csv",
        metadata={"base_res": base_res, "criteria": ANALYSIS_CRITERIA},
    )
    print(f"Wrote {len(records)} contact records to: {csv_path}")
    return csv_path


def main(argv: list[str] | None = None) -> int:
    """Parse options, run the pair sweep, and write its results CSV."""
    args = parse_args(argv)
    run_analysis(
        args.mesh_dir_a,
        args.mesh_dir_b,
        args.thresholds_nm,
        args.voxel_sizes_nm,
        args.base_res,
        args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
