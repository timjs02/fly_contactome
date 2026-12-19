"""Smoke tests for the simplified runner in ``src/runner.py``."""

import sys
from pathlib import Path

import pandas as pd
import trimesh

CONTACTOME_DIR = Path(__file__).resolve().parents[2]
SRC_DIRECTORY = CONTACTOME_DIR / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

import runner


def _write_mesh(directory: Path, body_id: int, center) -> None:
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=600)
    mesh.apply_translation(center)
    mesh.export(directory / f"{body_id}.obj")


def test_runner_writes_contact_csv(tmp_path, monkeypatch):
    # The vertex-span precheck rejects sparse synthetic meshes, so this smoke
    # test exercises the runner with the vertex-only voxel criterion.
    monkeypatch.setattr(runner, "ANALYSIS_CRITERIA", ["shared_voxel_score"])

    mesh_dir = tmp_path / "meshes"
    mesh_dir.mkdir()
    _write_mesh(mesh_dir, 100, (0, 0, 0))
    _write_mesh(mesh_dir, 101, (800, 0, 0))
    _write_mesh(mesh_dir, 102, (5000, 0, 0))

    csv_path = runner.run_analysis(
        mesh_dir_a=mesh_dir,
        mesh_dir_b=None,
        thresholds_nm=[200.0],
        voxel_sizes_nm=[400.0],
        base_res=8.0,
        output_dir=tmp_path / "results",
    )

    frame = pd.read_csv(csv_path)
    assert set(frame.columns) >= {
        "threshold_nm",
        "voxel_size_nm",
        "body_id_a",
        "body_id_b",
        "shared_voxel_score",
        "min_contact_area",
    }
    # Pair (100, 101) overlaps; 102 is far away and pruned by AABB.
    compared_pairs = set(zip(frame["body_id_a"], frame["body_id_b"]))
    assert (100, 101) in compared_pairs
    assert all(body_id != 102 for body_id in frame["body_id_b"])


def test_runner_rejects_single_mesh_directory(tmp_path):
    mesh_dir = tmp_path / "meshes"
    mesh_dir.mkdir()
    _write_mesh(mesh_dir, 100, (0, 0, 0))

    import pytest

    with pytest.raises(ValueError, match="Not enough meshes"):
        runner.run_analysis(
            mesh_dir_a=mesh_dir,
            mesh_dir_b=None,
            thresholds_nm=[50.0],
            voxel_sizes_nm=[200.0],
            base_res=8.0,
            output_dir=tmp_path / "results",
        )
