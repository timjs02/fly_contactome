import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from my_methods import NeuronProcessing
from preproc import load_obj_mesh


def test_adjacent_vertex_indices_match_adjacent_vertex_coordinates():
    vertices_a = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    vertices_b = np.array([[0.1, 0.0, 0.0], [1.1, 0.0, 0.0], [8.0, 0.0, 0.0]])
    processing = NeuronProcessing(base_res=1.0)

    indices_a, indices_b = processing.adjacent_vertex_indices(
        vertices_a,
        vertices_b,
        threshold_nm=0.2,
    )
    adjacent_a, adjacent_b = processing.adjacent_vertices(
        vertices_a,
        vertices_b,
        threshold_nm=0.2,
    )

    np.testing.assert_array_equal(indices_a, [0, 1])
    np.testing.assert_array_equal(indices_b, [0, 1])
    np.testing.assert_array_equal(adjacent_a, vertices_a[indices_a])
    np.testing.assert_array_equal(adjacent_b, vertices_b[indices_b])


def test_contact_area_averages_adjacent_triangle_areas_in_square_nm():
    vertices_a = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    vertices_b = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    all_adjacent = np.array([0, 1, 2], dtype=np.intp)

    area_nm2 = NeuronProcessing(base_res=2.0).contact_area_adj_vert(
        ((vertices_a, faces), (vertices_b, faces)),
        (all_adjacent, all_adjacent),
    )

    assert area_nm2 == 3.0


def test_contact_area_requires_all_triangle_vertices_to_be_adjacent():
    vertices = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ])
    faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
    adjacent = np.array([0, 1, 2], dtype=np.intp)

    area_nm2 = NeuronProcessing(base_res=1.0).contact_area_adj_vert(
        ((vertices, faces), (vertices, faces)),
        (adjacent, adjacent),
    )

    assert area_nm2 == 0.5


def test_contact_area_returns_zero_for_empty_adjacent_patch():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    empty_indices = np.empty(0, dtype=np.intp)

    area_nm2 = NeuronProcessing().contact_area_adj_vert(
        ((vertices, faces), (vertices, faces)),
        (empty_indices, empty_indices),
    )

    assert area_nm2 == 0.0


def test_load_obj_mesh_triangulates_polygons_with_negative_indices(tmp_path):
    obj_path = tmp_path / "quad.obj"
    obj_path.write_text(
        "v 0 0 0\n"
        "v 1 0 0\n"
        "v 1 1 0\n"
        "v 0 1 0\n"
        "f -4 -3 -2 -1\n",
        encoding="utf-8",
    )

    vertices, faces = load_obj_mesh(obj_path)

    assert vertices.shape == (4, 3)
    np.testing.assert_array_equal(faces, [[0, 1, 2], [0, 2, 3]])
