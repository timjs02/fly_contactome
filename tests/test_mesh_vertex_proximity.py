import sys
from pathlib import Path

import numpy as np
import pytest

CONTACTOME_DIR = Path(__file__).resolve().parents[1]
if str(CONTACTOME_DIR) not in sys.path:
    sys.path.insert(0, str(CONTACTOME_DIR))

from my_methods import NeuronMethods


def test_find_nearby_mesh_vertices_returns_matches_from_both_meshes():
    vertices_a = np.array([
        [0.0, 0.0, 0.0],
        [5.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
    ])
    vertices_b = np.array([
        [0.5, 0.0, 0.0],
        [12.0, 0.0, 0.0],
    ])

    near_a, near_b = NeuronMethods().find_nearby_mesh_vertices(
        vertices_a,
        vertices_b,
        threshold=2.0,
    )

    np.testing.assert_array_equal(near_a, vertices_a[[0]])
    np.testing.assert_array_equal(near_b, vertices_b[[0]])


def test_find_nearby_mesh_vertices_uses_strict_threshold():
    vertices_a = np.array([[0.0, 0.0, 0.0]])
    vertices_b = np.array([[2.0, 0.0, 0.0]])

    near_a, near_b = NeuronMethods().find_nearby_mesh_vertices(
        vertices_a,
        vertices_b,
        threshold=2.0,
    )

    assert near_a.shape == (0, 3)
    assert near_b.shape == (0, 3)


def test_find_nearby_mesh_vertices_handles_empty_mesh():
    vertices_a = np.empty((0, 3))
    vertices_b = np.array([[0.0, 0.0, 0.0]])

    near_a, near_b = NeuronMethods().find_nearby_mesh_vertices(
        vertices_a,
        vertices_b,
        threshold=1.0,
    )

    assert near_a.shape == (0, 3)
    assert near_b.shape == (0, 3)


def test_count_contact_vertices_by_voxel_uses_minimum_count_per_shared_voxel():
    nearby_vertices = (
        np.array([
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
            [101.0, 2.0, 3.0],
        ]),
        np.array([
            [10.0, 20.0, 30.0],
            [40.0, 50.0, 60.0],
            [201.0, 2.0, 3.0],
        ]),
    )

    voxel_min_counts, total_score = NeuronMethods().count_contact_vertices_by_voxel(
        nearby_vertices,
        resolution=100.0,
    )

    assert voxel_min_counts == {(0, 0, 0): 2}
    assert total_score == 2


def test_count_contact_vertices_by_voxel_uses_origin_aligned_floor_bins():
    nearby_vertices = (
        np.array([
            [-0.1, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [100.0, 0.0, 0.0],
        ]),
        np.array([
            [-99.9, 99.9, 0.0],
            [99.9, 99.9, 0.0],
            [199.9, 99.9, 0.0],
        ]),
    )

    voxel_min_counts, total_score = NeuronMethods().count_contact_vertices_by_voxel(
        nearby_vertices,
        resolution=100.0,
    )

    assert voxel_min_counts == {(-1, 0, 0): 1, (0, 0, 0): 1, (1, 0, 0): 1}
    assert total_score == 3


def test_count_contact_vertices_by_voxel_returns_zero_for_empty_mesh():
    voxel_min_counts, total_score = NeuronMethods().count_contact_vertices_by_voxel(
        (np.empty((0, 3)), np.array([[0.0, 0.0, 0.0]]))
    )

    assert voxel_min_counts == {}
    assert total_score == 0


@pytest.mark.parametrize("resolution", [0.0, -1.0, np.inf, np.nan, "invalid"])
def test_count_contact_vertices_by_voxel_rejects_invalid_resolution(resolution):
    nearby_vertices = (np.array([[0.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 0.0]]))

    with pytest.raises(ValueError, match="resolution"):
        NeuronMethods().count_contact_vertices_by_voxel(nearby_vertices, resolution=resolution)


@pytest.mark.parametrize(
    "nearby_vertices",
    [
        (np.array([0.0, 0.0, 0.0]), np.empty((0, 3))),
        (np.array([[np.nan, 0.0, 0.0]]), np.empty((0, 3))),
        (np.empty((0, 3)),),
    ],
)
def test_count_contact_vertices_by_voxel_rejects_invalid_point_arrays(nearby_vertices):
    with pytest.raises(ValueError):
        NeuronMethods().count_contact_vertices_by_voxel(nearby_vertices)
