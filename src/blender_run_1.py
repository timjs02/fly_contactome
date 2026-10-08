"""Prepare labeled mesh vertices for the Blender visualization workflow.

Run this stage with the project's Python environment:

    python src/blender_run_1.py

The resulting CSV contains the full vertex clouds and their nearby subsets.
Run ``blender_visualize_1.py`` from Blender to turn those coordinate groups
into a colored, interactive scene.
"""

import argparse
import csv
from pathlib import Path
from typing import Mapping

import numpy as np

if __package__:
    from .my_methods import NeuronProcessing
    from .preproc import load_obj_vertices
else:
    from my_methods import NeuronProcessing
    from preproc import load_obj_vertices


SCRIPT_DIRECTORY = Path(__file__).resolve().parent
PROJECT_DIRECTORY = SCRIPT_DIRECTORY.parent
DEFAULT_MESH_A = PROJECT_DIRECTORY / "tests/meshes/Dm4_meshes/61997.obj"
DEFAULT_MESH_B = PROJECT_DIRECTORY / "tests/meshes/L3_meshes/117461.obj"
DEFAULT_OUTPUT = PROJECT_DIRECTORY / "data/run1.0/blender_adjacent_vertices.csv"
CSV_COLUMNS = ("mesh_label", "point_type", "x", "y", "z")


def build_vertex_groups(
    vertices_a: np.ndarray,
    vertices_b: np.ndarray,
    *,
    label_a: str,
    label_b: str,
    threshold: float,
) -> dict[tuple[str, str], np.ndarray]:
    """Group each full vertex cloud with its threshold-adjacent subset."""
    if not label_a or not label_b:
        raise ValueError("Mesh labels must not be empty")
    if label_a == label_b:
        raise ValueError("Mesh labels must be different")

    # Reuse the notebook's proximity rule so both meshes contribute their
    # vertices whose nearest counterpart is no farther than the chosen cutoff.
    adjacent_a, adjacent_b = NeuronProcessing().adjacent_vertices(
        vertices_a,
        vertices_b,
        threshold=threshold,
    )
    return {
        (label_a, "full"): np.asarray(vertices_a, dtype=float),
        (label_a, "adjacent"): adjacent_a,
        (label_b, "full"): np.asarray(vertices_b, dtype=float),
        (label_b, "adjacent"): adjacent_b,
    }


def write_vertex_groups_csv(
    output_path: str | Path,
    vertex_groups: Mapping[tuple[str, str], np.ndarray],
) -> Path:
    """Write labeled ``(x, y, z)`` rows for each full or adjacent group."""
    path = Path(output_path)
    if path.suffix.lower() != ".csv":
        raise ValueError("The Blender vertex export must use a .csv file")

    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep source coordinates untouched: the Blender stage receives the same
    # coordinate frame used by the project's OBJ loader and proximity helper.
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(CSV_COLUMNS)
        for (mesh_label, point_type), vertices in vertex_groups.items():
            if not mesh_label:
                raise ValueError("Mesh labels must not be empty")
            if point_type not in {"full", "adjacent"}:
                raise ValueError(f"Unsupported point type: {point_type}")
            points = np.asarray(vertices, dtype=float)
            if points.ndim != 2 or points.shape[1] != 3:
                raise ValueError(f"{mesh_label} {point_type} points must have shape (n, 3)")
            if not np.isfinite(points).all():
                raise ValueError(f"{mesh_label} {point_type} points must be finite")
            # Seventeen significant digits preserve float64 coordinates on round-trip.
            writer.writerows(
                (mesh_label, point_type, *(format(float(value), ".17g") for value in point))
                for point in points
            )
    return path


def export_adjacent_vertices(
    mesh_a_path: str | Path,
    mesh_b_path: str | Path,
    output_path: str | Path,
    *,
    label_a: str = "Dm4",
    label_b: str = "L3",
    threshold: float = 10.0,
) -> tuple[Path, dict[tuple[str, str], np.ndarray]]:
    """Load two OBJ meshes, find neighboring vertices, and export their groups."""
    vertices_a = load_obj_vertices(mesh_a_path)
    vertices_b = load_obj_vertices(mesh_b_path)
    groups = build_vertex_groups(
        vertices_a,
        vertices_b,
        label_a=label_a,
        label_b=label_b,
        threshold=threshold,
    )
    return write_vertex_groups_csv(output_path, groups), groups


def parse_arguments() -> argparse.Namespace:
    """Parse paths and proximity settings for the preprocessing stage."""
    parser = argparse.ArgumentParser(
        description="Export two labeled OBJ vertex clouds and their adjacent subsets for Blender."
    )
    parser.add_argument("--mesh-a", type=Path, default=DEFAULT_MESH_A, help="First OBJ mesh (Dm4 by default).")
    parser.add_argument("--mesh-b", type=Path, default=DEFAULT_MESH_B, help="Second OBJ mesh (L3 by default).")
    parser.add_argument("--label-a", default="Dm4", help="Display label for the first mesh.")
    parser.add_argument("--label-b", default="L3", help="Display label for the second mesh.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=10.0,
        help="Inclusive maximum vertex distance in the coordinate units of the OBJ files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Destination CSV (default: {DEFAULT_OUTPUT})",
    )
    return parser.parse_args()


def main() -> None:
    """Run the preprocessing stage and report the exported group sizes."""
    arguments = parse_arguments()
    output_path, groups = export_adjacent_vertices(
        arguments.mesh_a,
        arguments.mesh_b,
        arguments.output,
        label_a=arguments.label_a,
        label_b=arguments.label_b,
        threshold=arguments.threshold,
    )
    for (mesh_label, point_type), vertices in groups.items():
        print(f"{mesh_label} {point_type}: {len(vertices):,} vertices")
    print(f"Blender CSV written to: {output_path}")


if __name__ == "__main__":
    main()
