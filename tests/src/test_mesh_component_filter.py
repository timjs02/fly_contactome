from __future__ import annotations

import sys
from pathlib import Path

import navis
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from mainprocessing.bush.geometry import (
    VerticalBushBoundary,
    heal_bush_mesh,
    split_bush_mesh_components,
)


def test_heal_bush_mesh_grows_within_vertical_margin_and_radial_limit() -> None:
    vertices = np.arange(36, dtype=float).reshape(12, 3)
    faces = np.array(
        [
            [0, 1, 2],
            [2, 1, 3],
            [3, 1, 4],
            [4, 1, 5],
            [0, 1, 6],
            [0, 6, 7],
            [0, 2, 8],
            [8, 2, 9],
            [9, 2, 10],
        ],
        dtype=np.int32,
    )
    bush_mesh = navis.MeshNeuron(
        (vertices[:3], np.array([[0, 1, 2]], dtype=np.int32)),
        process=False,
    )
    arbor_area_mesh = navis.MeshNeuron(
        (vertices, faces),
        process=False,
    )
    projection = pd.DataFrame(
        {
            "vertex_index": np.arange(len(vertices)),
            "arclength_nm": [0, 0, 0, 300, 0, 600, -300, 0, 0, 0, 0, 0],
            "radial_distance_nm": np.zeros(len(vertices)),
        }
    )
    boundary = VerticalBushBoundary(
        mode_s_nm=0,
        lower_s_nm=0,
        upper_s_nm=0,
        mode_xyz_native=np.zeros(3),
        lower_xyz_native=np.zeros(3),
        upper_xyz_native=np.zeros(3),
        percentile=50,
    )

    added_face_indices, healed_mesh = heal_bush_mesh(
        bush_mesh,
        arbor_area_mesh,
        projection,
        boundary,
        radial_limit_nm=100,
        vertical_margin_nm=100,
    )

    np.testing.assert_array_equal(added_face_indices, [1, 2, 4, 5, 6, 7])
    assert len(healed_mesh.faces) == 7


def test_heal_bush_mesh_does_not_add_faces_outside_radial_limit() -> None:
    vertices = np.arange(12, dtype=float).reshape(4, 3)
    faces = np.array([[0, 1, 2], [2, 1, 3]], dtype=np.int32)
    bush_mesh = navis.MeshNeuron(
        (vertices[:3], np.array([[0, 1, 2]], dtype=np.int32)),
        process=False,
    )
    arbor_area_mesh = navis.MeshNeuron((vertices, faces), process=False)
    projection = pd.DataFrame(
        {
            "vertex_index": np.arange(4),
            "arclength_nm": [0, 0, 0, 300],
            "radial_distance_nm": [0, 0, 0, 600],
        }
    )
    boundary = VerticalBushBoundary(
        mode_s_nm=0,
        lower_s_nm=0,
        upper_s_nm=0,
        mode_xyz_native=np.zeros(3),
        lower_xyz_native=np.zeros(3),
        upper_xyz_native=np.zeros(3),
        percentile=50,
    )

    added_face_indices, healed_mesh = heal_bush_mesh(
        bush_mesh,
        arbor_area_mesh,
        projection,
        boundary,
        radial_limit_nm=100,
        vertical_margin_nm=100,
    )

    assert len(added_face_indices) == 0
    assert len(healed_mesh.faces) == 1


def test_split_bush_mesh_components_keeps_largest_shared_vertex_component() -> None:
    vertices = np.arange(36, dtype=float).reshape(12, 3)
    faces = np.array(
        [
            [0, 1, 2],
            [0, 3, 4],
            [0, 5, 6],
            [7, 8, 9],
            [9, 10, 11],
        ],
        dtype=np.int32,
    )
    mesh = navis.MeshNeuron(
        (vertices, faces),
        id=123,
        name="candidate",
        units="1 nm",
        process=False,
    )
    original_vertices = np.asarray(mesh.vertices).copy()
    original_faces = np.asarray(mesh.faces).copy()

    discarded_mesh, bush_mesh = split_bush_mesh_components(mesh)

    np.testing.assert_array_equal(bush_mesh.vertices, vertices[:7])
    np.testing.assert_array_equal(bush_mesh.faces, faces[:3])
    np.testing.assert_array_equal(discarded_mesh.vertices, vertices[7:])
    np.testing.assert_array_equal(
        discarded_mesh.faces,
        [[0, 1, 2], [2, 3, 4]],
    )
    assert bush_mesh.id == discarded_mesh.id == 123
    assert bush_mesh.units == discarded_mesh.units == mesh.units
    assert bush_mesh.name == "candidate_bush"
    assert discarded_mesh.name == "candidate_discarded"
    np.testing.assert_array_equal(mesh.vertices, original_vertices)
    np.testing.assert_array_equal(mesh.faces, original_faces)


def test_split_bush_mesh_components_breaks_ties_by_first_face() -> None:
    vertices = np.arange(27, dtype=float).reshape(9, 3)
    faces = np.array(
        [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
        dtype=np.int32,
    )
    mesh = navis.MeshNeuron((vertices, faces), process=False)

    discarded_mesh, bush_mesh = split_bush_mesh_components(mesh)

    np.testing.assert_array_equal(bush_mesh.vertices, vertices[:3])
    np.testing.assert_array_equal(bush_mesh.faces, [[0, 1, 2]])
    np.testing.assert_array_equal(discarded_mesh.vertices, vertices[3:])
    np.testing.assert_array_equal(
        discarded_mesh.faces,
        [[0, 1, 2], [3, 4, 5]],
    )


def test_split_bush_mesh_components_accepts_empty_mesh() -> None:
    mesh = navis.MeshNeuron(
        (np.empty((0, 3)), np.empty((0, 3), dtype=np.int32)),
        process=False,
    )

    discarded_mesh, bush_mesh = split_bush_mesh_components(mesh)

    assert discarded_mesh.vertices.shape == bush_mesh.vertices.shape == (0, 3)
    assert discarded_mesh.faces.shape == bush_mesh.faces.shape == (0, 3)
