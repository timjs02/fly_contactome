import csv
import sys
from pathlib import Path

import numpy as np
import pytest

CONTACTOME_DIR = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = CONTACTOME_DIR / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from blender.blender_run_1 import export_adjacent_vertices


def write_obj(path: Path, vertices: list[tuple[float, float, float]]) -> Path:
    path.write_text(
        "".join(f"v {x} {y} {z}\n" for x, y, z in vertices),
        encoding="utf-8",
    )
    return path


def test_export_adjacent_vertices_writes_full_and_inclusive_nearby_groups(tmp_path):
    mesh_a = write_obj(
        tmp_path / "dm4.obj",
        [(0.0, 0.0, 0.0), (5.0, 0.0, 0.0), (100.0, 0.0, 0.0)],
    )
    mesh_b = write_obj(
        tmp_path / "l3.obj",
        [(0.0, 2.0, 0.0), (8.0, 0.0, 0.0)],
    )
    output = tmp_path / "exports" / "adjacent.csv"

    output_path, groups = export_adjacent_vertices(
        mesh_a,
        mesh_b,
        output,
        threshold=2.0,
    )

    assert output_path == output
    np.testing.assert_array_equal(groups[("Dm4", "adjacent")], [[0.0, 0.0, 0.0]])
    np.testing.assert_array_equal(groups[("L3", "adjacent")], [[0.0, 2.0, 0.0]])

    with output.open("r", newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))

    assert len(rows) == 7
    assert {(row["mesh_label"], row["point_type"]) for row in rows} == {
        ("Dm4", "full"),
        ("Dm4", "adjacent"),
        ("L3", "full"),
        ("L3", "adjacent"),
    }
    exported_adjacent_a = [
        (float(row["x"]), float(row["y"]), float(row["z"]))
        for row in rows
        if row["mesh_label"] == "Dm4" and row["point_type"] == "adjacent"
    ]
    assert exported_adjacent_a == [(0.0, 0.0, 0.0)]


def test_export_adjacent_vertices_rejects_duplicate_display_labels(tmp_path):
    mesh_a = write_obj(tmp_path / "a.obj", [(0.0, 0.0, 0.0)])
    mesh_b = write_obj(tmp_path / "b.obj", [(0.0, 0.0, 0.0)])

    with pytest.raises(ValueError, match="different"):
        export_adjacent_vertices(
            mesh_a,
            mesh_b,
            tmp_path / "adjacent.csv",
            label_a="same",
            label_b="same",
            threshold=1.0,
        )
