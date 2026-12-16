import sys
from pathlib import Path

import numpy as np
import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SRC_DIRECTORY = REPOSITORY_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from mainprocessing.contact import neuron_comp
from mainprocessing.contact.neuron_comp import NeuronComp


def _comparison(
    *,
    z_offset: float = 0.125,
    base_res: float = 2.0,
    faces_a: np.ndarray | None = None,
) -> NeuronComp:
    vertices_a = np.array([
        [0.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [4.0, 4.0, 0.0],
        [0.0, 4.0, 0.0],
    ])
    vertices_b = np.array([
        [1.0, 1.0, z_offset],
        [5.0, 1.0, z_offset],
        [5.0, 5.0, z_offset],
        [1.0, 5.0, z_offset],
    ])
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    mesh_a = NeuronComp.wrap_mesh_as_neuron(
        1,
        vertices_a,
        faces if faces_a is None else faces_a,
    )
    mesh_b = NeuronComp.wrap_mesh_as_neuron(2, vertices_b, faces)
    return NeuronComp(neurons={1: mesh_a, 2: mesh_b}, base_res=base_res)


def test_sampled_surface_proximity_detects_close_triangle_interiors():
    comparison = _comparison()

    result = comparison.compare_pair_in_memory(
        1,
        2,
        threshold_nm=0.5,
        voxel_size_nm=1.0,
        analysis_criteria=[
            "combined_frac_adj_verts",
            "sampled_surface_proximity",
        ],
    )

    assert result["combined_frac_adj"] == 0.0
    assert result["sampled_surface_min_distance_nm"] == pytest.approx(0.25)
    assert result["sampled_surface_near_area_nm2_a"] > 0.0
    assert result["sampled_surface_near_area_nm2_b"] > 0.0


def test_sampled_surface_proximity_is_symmetric_and_inclusive_at_threshold():
    comparison = _comparison()

    forward = comparison.sampled_surface_proximity_metrics(1, 2, threshold_nm=0.25)
    reverse = comparison.sampled_surface_proximity_metrics(2, 1, threshold_nm=0.25)

    assert forward["sampled_surface_min_distance_nm"] == pytest.approx(0.25)
    assert forward["sampled_surface_near_area_nm2_a"] > 0.0
    assert forward["sampled_surface_near_area_nm2_a"] == pytest.approx(
        reverse["sampled_surface_near_area_nm2_b"]
    )
    assert forward["sampled_surface_near_area_fraction_a"] == pytest.approx(
        reverse["sampled_surface_near_area_fraction_b"]
    )


def test_sampled_surface_proximity_refreshes_mesh_after_vertex_update():
    comparison = _comparison()
    initial = comparison.sampled_surface_proximity_metrics(1, 2, threshold_nm=1.0)
    updated_vertices = comparison.get_vertices(2).copy()
    updated_vertices[:, 2] += 0.125

    comparison.set_vertices(2, updated_vertices)
    updated = comparison.sampled_surface_proximity_metrics(1, 2, threshold_nm=1.0)

    assert initial["sampled_surface_min_distance_nm"] == pytest.approx(0.25)
    assert updated["sampled_surface_min_distance_nm"] == pytest.approx(0.5)


def test_sampled_surface_proximity_streams_triangle_chunks(monkeypatch):
    comparison = _comparison()
    expected = comparison.sampled_surface_proximity_metrics(1, 2, threshold_nm=0.5)
    monkeypatch.setattr(neuron_comp, "_SURFACE_SAMPLE_CHUNK_SIZE", 1)

    chunked = comparison.sampled_surface_proximity_metrics(1, 2, threshold_nm=0.5)

    assert chunked == pytest.approx(expected)


def test_sampled_surface_proximity_requires_triangle_faces():
    comparison = _comparison(faces_a=np.empty((0, 3), dtype=np.int32))

    with pytest.raises(ValueError, match="no triangular faces"):
        comparison.sampled_surface_proximity_metrics(1, 2, threshold_nm=1.0)


@pytest.mark.parametrize("threshold_nm", [-1.0, np.inf, np.nan])
def test_sampled_surface_proximity_rejects_invalid_threshold(threshold_nm):
    comparison = _comparison()

    with pytest.raises(ValueError, match="threshold_nm"):
        comparison.sampled_surface_proximity_metrics(1, 2, threshold_nm)
