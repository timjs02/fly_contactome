import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from mainprocessing.anatomy.roi import NeuronProcessing
from mainprocessing.contact.neuron_comp import NeuronComp
from preprocessing.mesh_io import load_obj_mesh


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


def test_triangle_patch_area_returns_one_mesh_area_in_square_nm():
    vertices_a = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    vertices_b = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    all_adjacent = np.array([0, 1, 2], dtype=np.intp)

    area_a_nm2 = NeuronComp(base_res=2.0).triangle_patch_area_nm2(
        vertices_a,
        faces,
        all_adjacent,
    )
    area_b_nm2 = NeuronComp(base_res=2.0).triangle_patch_area_nm2(
        vertices_b,
        faces,
        all_adjacent,
    )

    assert area_a_nm2 == 2.0
    assert area_b_nm2 == 4.0


def test_contact_area_requires_all_triangle_vertices_to_be_adjacent():
    vertices = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ])
    faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
    adjacent = np.array([0, 1, 2], dtype=np.intp)

    area_nm2 = NeuronComp(base_res=1.0).triangle_patch_area_nm2(
        vertices,
        faces,
        adjacent,
    )

    assert area_nm2 == 0.5


def test_contact_area_returns_zero_for_empty_adjacent_patch():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    empty_indices = np.empty(0, dtype=np.intp)

    area_nm2 = NeuronComp().triangle_patch_area_nm2(
        vertices,
        faces,
        empty_indices,
    )

    assert area_nm2 == 0.0


def test_vertex_span_area_checks_near_equal_nearest_neighbor_spacing():
    angles = np.arange(6) * (np.pi / 3)
    regular_neighborhood = np.vstack(
        (
            [0.0, 0.0, 0.0],
            np.column_stack((np.cos(angles), np.sin(angles), np.zeros(6))),
        )
    )
    neurons = {
        body_id: NeuronComp.wrap_mesh_as_neuron(body_id, regular_neighborhood)
        for body_id in (1, 2)
    }
    comparison = NeuronComp(neurons=neurons, base_res=1.0)

    assert comparison.check_vertex_span_surface_area_assumptions(1, np.array([0]))
    area_a, area_b = comparison.vertex_span_surface_area(
        1,
        2,
        np.array([0]),
        np.array([0]),
        weight_by_contact_neighbors=False,
    )

    np.testing.assert_allclose((area_a, area_b), (np.sqrt(3) / 2, np.sqrt(3) / 2))


def test_vertex_span_area_rejects_irregular_nearest_neighbor_spacing():
    irregular_neighborhood = np.column_stack(
        (np.array([0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0]), np.zeros((7, 2)))
    )
    regular_neighborhood = np.vstack(
        (
            [0.0, 0.0, 0.0],
            np.column_stack(
                (
                    np.cos(np.arange(6) * (np.pi / 3)),
                    np.sin(np.arange(6) * (np.pi / 3)),
                    np.zeros(6),
                )
            ),
        )
    )
    neurons = {
        1: NeuronComp.wrap_mesh_as_neuron(1, irregular_neighborhood),
        2: NeuronComp.wrap_mesh_as_neuron(2, regular_neighborhood),
    }
    comparison = NeuronComp(neurons=neurons, base_res=1.0)

    assert not comparison.check_vertex_span_surface_area_assumptions(
        1,
        np.array([0]),
    )
    with pytest.raises(ValueError, match="local vertex-spacing assumptions"):
        comparison.vertex_span_surface_area(
            1,
            2,
            np.array([0]),
            np.array([0]),
            weight_by_contact_neighbors=False,
        )


def test_compare_pair_reports_combined_adjacent_vertex_fraction(tmp_path):
    mesh_dir_a = tmp_path / "mesh-a"
    mesh_dir_b = tmp_path / "mesh-b"
    mesh_dir_a.mkdir()
    mesh_dir_b.mkdir()
    (mesh_dir_a / "1.obj").write_text(
        "v 0 0 0\nv 1 0 0\nv 5 0 0\n",
        encoding="utf-8",
    )
    (mesh_dir_b / "2.obj").write_text(
        "v 0.1 0 0\nv 1.1 0 0\nv 8 0 0\n",
        encoding="utf-8",
    )
    comparison = NeuronComp.from_obj_dir(
        [mesh_dir_a, mesh_dir_b],
        base_res=1.0,
    )

    result = comparison.compare_pair_in_memory(
        1,
        2,
        threshold_nm=0.2,
        voxel_size_nm=1.0,
        analysis_criteria=["combined_frac_adj_verts"],
    )

    assert result == {"combined_frac_adj": 4 / 6}


def test_load_dir_accepts_multiple_mesh_directories(tmp_path):
    mesh_dirs = [tmp_path / f"mesh-{index}" for index in range(3)]
    for body_id, mesh_dir in enumerate(mesh_dirs, start=1):
        mesh_dir.mkdir()
        (mesh_dir / f"{body_id}.obj").write_text(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\n",
            encoding="utf-8",
        )

    comparison = NeuronComp(load_dir=True, meshdirs=mesh_dirs)

    assert set(comparison.neurons) == {1, 2, 3}


@pytest.mark.parametrize(
    ("meshdirs", "message"),
    [
        (None, "meshdirs is required"),
        ([], "meshdirs must contain at least one directory"),
    ],
)
def test_load_dir_requires_mesh_directories(meshdirs, message):
    with pytest.raises(ValueError, match=message):
        NeuronComp(load_dir=True, meshdirs=meshdirs)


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
