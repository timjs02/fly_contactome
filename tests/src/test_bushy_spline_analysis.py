from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import navis
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

import mainproc

from mainproc import (
    HorizontalBushBoundary,
    SplinePlaneFrame,
    VerticalBushBoundary,
    bushesamongtrees,
)


def _projection(arclengths: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "vertex_index": np.arange(len(arclengths)),
            "arclength_nm": arclengths,
        }
    )


def _snap(
    spline_points: np.ndarray,
    vertices: np.ndarray,
    *,
    voxel_size_nm: float = 8.0,
) -> pd.DataFrame:
    spline_key = (0, 0, "R")
    analysis = bushesamongtrees(
        mesh_map={1: SimpleNamespace(vertices=vertices)},
        spline_map={spline_key: spline_points},
    )
    analysis.set_selected_splines({spline_key: spline_points})
    return analysis.snap_vertices_to_spline(
        spline_key,
        1,
        voxel_size_nm=voxel_size_nm,
    )


def _reference_snap(
    spline_points: np.ndarray,
    vertices: np.ndarray,
    *,
    voxel_size_nm: float,
) -> pd.DataFrame:
    segment_vectors = spline_points[1:] - spline_points[:-1]
    segment_lengths = np.linalg.norm(segment_vectors, axis=1)
    original_segment_indices = np.flatnonzero(segment_lengths > 0)
    segment_vectors = segment_vectors[original_segment_indices]
    segment_lengths = segment_lengths[original_segment_indices]
    segment_starts = spline_points[original_segment_indices]
    segment_length_squared = np.square(segment_lengths)
    cumulative_lengths_nm = np.concatenate(
        ([0.0], np.cumsum(np.linalg.norm(np.diff(spline_points, axis=0), axis=1)))
    ) * voxel_size_nm

    vertex_tree = mainproc.KDTree(spline_points)
    nearest_vertex_distances, _ = vertex_tree.query(vertices)
    segment_midpoints = segment_starts + segment_vectors / 2.0
    segment_tree = mainproc.KDTree(segment_midpoints)
    search_radii = nearest_vertex_distances + segment_lengths.max() / 2.0

    nearest_points = np.empty_like(vertices)
    radial_distances = np.empty(len(vertices), dtype=float)
    nearest_segment_indices = np.empty(len(vertices), dtype=np.intp)
    fractions = np.empty(len(vertices), dtype=float)
    for vertex_index, (vertex, radius) in enumerate(zip(vertices, search_radii)):
        candidates = segment_tree.query_ball_point(vertex, radius)
        candidate_indices = np.asarray(candidates, dtype=np.intp)
        candidate_vectors = segment_vectors[candidate_indices]
        offsets = vertex - segment_starts[candidate_indices]
        candidate_fractions = np.clip(
            np.einsum("ij,ij->i", offsets, candidate_vectors)
            / segment_length_squared[candidate_indices],
            0.0,
            1.0,
        )
        candidate_points = (
            segment_starts[candidate_indices]
            + candidate_fractions[:, None] * candidate_vectors
        )
        candidate_distances = np.linalg.norm(candidate_points - vertex, axis=1)
        best = int(np.argmin(candidate_distances))
        nearest_points[vertex_index] = candidate_points[best]
        radial_distances[vertex_index] = candidate_distances[best] * voxel_size_nm
        nearest_segment_indices[vertex_index] = original_segment_indices[
            candidate_indices[best]
        ]
        fractions[vertex_index] = candidate_fractions[best]

    arclength_nm = (
        cumulative_lengths_nm[nearest_segment_indices]
        + fractions
        * segment_lengths[
            np.searchsorted(original_segment_indices, nearest_segment_indices)
        ]
        * voxel_size_nm
    )
    return pd.DataFrame(
        {
            "vertex_index": np.arange(len(vertices), dtype=np.intp),
            "x_native": vertices[:, 0],
            "y_native": vertices[:, 1],
            "z_native": vertices[:, 2],
            "segment_index": nearest_segment_indices,
            "segment_fraction": fractions,
            "arclength_nm": arclength_nm,
            "projected_x_native": nearest_points[:, 0],
            "projected_y_native": nearest_points[:, 1],
            "projected_z_native": nearest_points[:, 2],
            "radial_distance_nm": radial_distances,
        }
    )


def test_parallel_map_preserves_input_order_and_uses_cpu_count_by_default(
    monkeypatch,
) -> None:
    captured_worker_counts = []

    class InlineExecutor:
        def __init__(self, max_workers: int) -> None:
            captured_worker_counts.append(max_workers)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback) -> None:
            return None

        def map(self, function, items):
            return map(function, items)

    monkeypatch.setattr(mainproc, "cpu_count", lambda: 3)
    monkeypatch.setattr(mainproc, "ThreadPoolExecutor", InlineExecutor)

    results = bushesamongtrees.parallel_map(lambda value: value * 2, [3, 1, 2])

    assert results == [6, 2, 4]
    assert captured_worker_counts == [3]


def test_parallel_map_rejects_non_positive_worker_count() -> None:
    with np.testing.assert_raises_regex(ValueError, "max_workers"):
        bushesamongtrees.parallel_map(lambda value: value, [1], max_workers=0)


def test_snap_vertices_uses_continuous_segment_projection() -> None:
    projected = _snap(
        np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
        np.array([[2.0, 3.0, 0.0], [8.0, 0.0, 4.0]]),
        voxel_size_nm=2.0,
    )

    np.testing.assert_allclose(projected["arclength_nm"], [4.0, 16.0])
    np.testing.assert_allclose(projected["radial_distance_nm"], [6.0, 8.0])
    np.testing.assert_allclose(projected["projected_x_native"], [2.0, 8.0])
    np.testing.assert_array_equal(projected["segment_index"], [0, 0])


def test_snap_vertices_handles_repeated_spline_points() -> None:
    projected = _snap(
        np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
            ]
        ),
        np.array([[5.0, 1.0, 0.0]]),
        voxel_size_nm=1.0,
    )

    assert projected.loc[0, "segment_index"] == 1
    assert projected.loc[0, "arclength_nm"] == 5.0
    assert projected.loc[0, "radial_distance_nm"] == 1.0


def test_snap_vertices_matches_reference_across_chunks_and_ties(monkeypatch) -> None:
    monkeypatch.setattr(mainproc, "_PROJECTION_CHUNK_SIZE", 2)
    spline_points = np.array(
        [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
        ]
    )
    vertices = np.array(
        [
            [2.0, 1.0, 0.0],
            [0.0, 2.0, 0.0],
            [3.0, 0.0, 2.0],
            [-1.0, 1.0, 0.0],
            [0.0, 4.0, 1.0],
        ]
    )

    actual = _snap(spline_points, vertices, voxel_size_nm=2.0)
    expected = _reference_snap(
        spline_points,
        vertices,
        voxel_size_nm=2.0,
    )

    pd.testing.assert_frame_equal(actual, expected)


def test_select_splines_in_neuron_bounds_uses_sample_point_distance() -> None:
    neuron = SimpleNamespace(
        vertices=np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
            ]
        )
    )
    splines = {
        (0, 0, "R"): np.array([[1.25, 1.0, 1.0], [2.0, 1.0, 1.0]]),
        (1, 0, "R"): np.array([[1.26, 1.0, 1.0], [2.0, 1.0, 1.0]]),
        (2, 0, "R"): np.array([[-1.0, 0.5, 0.5], [2.0, 0.5, 0.5]]),
    }

    analysis = bushesamongtrees({1: neuron}, splines)
    selected = analysis.select_splines_in_neuron_bounds(
        1,
        padding_nm=2.0,
        voxel_size_nm=8.0,
    )

    assert list(selected) == [(0, 0, "R")]
    assert selected[(0, 0, "R")] is splines[(0, 0, "R")]


def test_select_splines_in_neuron_bounds_converts_padding_to_native_units() -> None:
    neuron = SimpleNamespace(
        vertices=np.array([[0.0, 0.0, 0.0]])
    )
    splines = {
        (0, 0, "R"): np.array([[0.25, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        (1, 0, "R"): np.array([[0.26, 0.0, 0.0], [2.0, 0.0, 0.0]]),
    }

    analysis = bushesamongtrees({1: neuron}, splines)
    selected = analysis.select_splines_in_neuron_bounds(
        1,
        padding_nm=2.0,
        voxel_size_nm=8.0,
    )

    assert list(selected) == [(0, 0, "R")]


def test_select_splines_in_neuron_bounds_defaults_to_2000_nm() -> None:
    neuron = SimpleNamespace(vertices=np.array([[0.0, 0.0, 0.0]]))
    splines = {
        (0, 0, "R"): np.array([[250.0, 0.0, 0.0], [251.0, 0.0, 0.0]]),
        (1, 0, "R"): np.array([[250.01, 0.0, 0.0], [251.0, 0.0, 0.0]]),
    }

    analysis = bushesamongtrees({1: neuron}, splines)
    selected = analysis.select_splines_in_neuron_bounds(
        1,
    )

    assert list(selected) == [(0, 0, "R")]


def test_select_splines_in_neuron_bounds_zero_padding_requires_exact_match() -> None:
    neuron = SimpleNamespace(vertices=np.array([[0.0, 0.0, 0.0]]))
    splines = {
        (0, 0, "R"): np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        (1, 0, "R"): np.array([[0.01, 0.0, 0.0], [2.0, 0.0, 0.0]]),
    }

    analysis = bushesamongtrees({1: neuron}, splines)
    selected = analysis.select_splines_in_neuron_bounds(
        1,
        padding_nm=0.0,
        voxel_size_nm=8.0,
    )

    assert list(selected) == [(0, 0, "R")]


def test_select_splines_in_neuron_bounds_rejects_invalid_spline() -> None:
    neuron = SimpleNamespace(vertices=np.array([[0.0, 0.0, 0.0]]))

    with np.testing.assert_raises_regex(ValueError, "Spline .* finite array"):
        bushesamongtrees(
            {1: neuron},
            {(0, 0, "R"): np.array([[0.0, 0.0, 0.0]])},
        ).select_splines_in_neuron_bounds(
            1,
        )


def test_select_splines_in_neuron_bounds_rejects_invalid_padding() -> None:
    neuron = SimpleNamespace(vertices=np.array([[0.0, 0.0, 0.0]]))

    with np.testing.assert_raises_regex(ValueError, "padding_nm"):
        bushesamongtrees({1: neuron}, {}).select_splines_in_neuron_bounds(
            1,
            padding_nm=-1.0,
        )


def test_analysis_instance_stores_maps_and_yields_projections_lazily() -> None:
    mesh = SimpleNamespace(vertices=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    spline = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    mesh_map = {16333: mesh}
    spline_map = {(1, 2, "L"): spline}

    analysis = bushesamongtrees(mesh_map=mesh_map, spline_map=spline_map)
    mesh_map.clear()
    spline_map.clear()

    assert analysis.mesh_map[16333] is mesh
    assert analysis.spline_map[(1, 2, "L")] is spline
    analysis.set_selected_splines(analysis.spline_map)
    projections = list(
        analysis.iter_spline_projections(
            16333,
            voxel_size_nm=1.0,
        )
    )
    assert [key for key, _ in projections] == [(1, 2, "L")]
    np.testing.assert_allclose(
        projections[0][1]["arclength_nm"],
        [0.0, 1.0],
    )


def test_analysis_instance_reports_unknown_body_id() -> None:
    analysis = bushesamongtrees(
        mesh_map={16333: SimpleNamespace(vertices=np.array([[0.0, 0.0, 0.0]]))},
        spline_map={},
    )

    with np.testing.assert_raises_regex(KeyError, "body ID 42"):
        list(analysis.iter_spline_projections(42))


def test_vertical_boundary_captures_main_lobe_mass_without_distant_side_lobe() -> None:
    positions = [4.2] * 10 + [3.2] * 4 + [5.2] * 4 + [10.2] * 8

    boundary = bushesamongtrees.find_vertical_bush_boundary(
        _projection(positions),
        np.array([[0.0, 0.0, 0.0], [12.0, 0.0, 0.0]]),
        voxel_size_nm=1.0,
        bin_size_nm=1.0,
        percentile=60.0,
    )

    assert boundary.mode_s_nm == 4.5
    assert boundary.lower_s_nm == 3.0
    assert boundary.upper_s_nm == 6.0
    assert boundary.percentile == 60.0
    np.testing.assert_allclose(boundary.mode_xyz_native, [4.5, 0.0, 0.0])
    np.testing.assert_allclose(boundary.lower_xyz_native, [3.0, 0.0, 0.0])
    np.testing.assert_allclose(boundary.upper_xyz_native, [6.0, 0.0, 0.0])


def test_plane_projection_returns_local_coordinates_and_projected_xyz() -> None:
    plane = bushesamongtrees._make_plane_frame(
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        0.0,
    )
    vertices = pd.DataFrame(
        {
            "vertex_index": [7],
            "x_native": [5.0],
            "y_native": [2.0],
            "z_native": [3.0],
        }
    )

    result = bushesamongtrees.project_vertices_to_plane(
        vertices,
        plane,
        voxel_size_nm=2.0,
    )

    np.testing.assert_allclose(
        result[["plane_u_nm", "plane_v_nm", "plane_offset_nm"]],
        [[6.0, -4.0, 10.0]],
    )
    np.testing.assert_allclose(
        result[["projected_x_native", "projected_y_native", "projected_z_native"]],
        [[0.0, 2.0, 3.0]],
    )


def test_spline_plane_origin_uses_highest_histogram_bin() -> None:
    spline = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    projection = _projection([1.2, 4.2, 4.4, 4.6, 8.2])

    plane = bushesamongtrees.find_splinal_plane_origin(
        spline,
        projection,
        voxel_size_nm=1.0,
        bin_size_nm=1.0,
    )

    assert plane.origin_s_nm == 4.5
    np.testing.assert_allclose(plane.origin_xyz, [4.5, 0.0, 0.0])
    np.testing.assert_allclose(plane.tangent_xyz, [1.0, 0.0, 0.0])


def test_horizontal_boundary_selects_cluster_nearest_spline_origin() -> None:
    points = np.array(
        [
            [0.0, 0.0],
            [0.1, 0.0],
            [0.0, 0.1],
            [10.0, 0.0],
            [10.1, 0.0],
            [10.0, 0.1],
        ]
    )
    projection = pd.DataFrame(
        {
            "vertex_index": np.arange(len(points)),
            "plane_u_nm": points[:, 0],
            "plane_v_nm": points[:, 1],
        }
    )

    boundary = bushesamongtrees.find_horizontal_bush_boundary(
        projection,
        eps_nm=0.5,
        min_samples=2,
    )

    assert boundary.selected_label >= 0
    np.testing.assert_array_equal(boundary.selected_vertex_indices, [0, 1, 2])


def test_aliasing_returns_axial_neighbors_and_all_pairwise_scores() -> None:
    keys = [(0.0, 0.0, "R"), (1.0, 0.0, "R"), (3.0, 0.0, "R")]
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [50.0, 0.0, 0.0],
            [50.1, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
        ]
    )
    indices = {
        keys[0]: np.array([0, 1]),
        keys[1]: np.array([2, 3]),
        keys[2]: np.array([4, 5]),
    }
    frames = {
        key: bushesamongtrees._make_plane_frame(
            np.array([float(i), 0.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            0.0,
        )
        for i, key in enumerate(keys)
    }

    result = bushesamongtrees.get_aliasing_error_from_hist(
        vertices,
        indices,
        frames,
        voxel_size_nm=1.0,
        bin_size_nm=1.0,
    )

    assert len(result.neighbor_scores) == 1
    assert result.neighbor_scores.iloc[0]["column_a"] == keys[0]
    assert result.neighbor_scores.iloc[0]["column_b"] == keys[1]
    assert result.neighbor_scores.iloc[0]["histogram_intersection"] == 0.0
    assert result.all_pairs_matrix.loc[keys[0], keys[2]] == 1.0
    assert result.per_column_summary.loc[0, "neighbor_count"] == 1
    assert np.isnan(result.per_column_summary.loc[2, "mean_neighbor_overlap"])


def test_mesh_crop_keeps_only_faces_with_all_vertices_in_boundaries(monkeypatch) -> None:
    mesh = SimpleNamespace(
        vertices=np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.0, 1.0, 0.0],
            ]
        ),
        faces=np.array([[0, 1, 2], [2, 3, 4]], dtype=np.int32),
        id=1,
        name="mesh",
        units="1 nm",
    )
    monkeypatch.setattr(
        navis,
        "MeshNeuron",
        lambda geometry, **kwargs: SimpleNamespace(
            vertices=geometry[0],
            faces=geometry[1],
            **kwargs,
        ),
    )
    horizontal = HorizontalBushBoundary(
        selected_vertex_indices=np.array([0, 1, 2, 3]),
        selected_points_uv_nm=np.empty((4, 2)),
        labels=np.zeros(5, dtype=int),
        selected_label=0,
    )
    vertical = VerticalBushBoundary(
        mode_s_nm=1.0,
        lower_s_nm=0.0,
        upper_s_nm=10.0,
        mode_xyz_native=np.array([1.0, 0.0, 0.0]),
        lower_xyz_native=np.array([0.0, 0.0, 0.0]),
        upper_xyz_native=np.array([10.0, 0.0, 0.0]),
        percentile=95.0,
    )
    projection = pd.DataFrame(
        {
            "vertex_index": np.arange(5),
            "arclength_nm": np.arange(5, dtype=float),
        }
    )

    result = bushesamongtrees.get_bush_verts(
        horizontal,
        vertical,
        projection,
        mesh,
    )

    np.testing.assert_array_equal(result.source_face_indices, [0])
    np.testing.assert_array_equal(result.source_vertex_indices, [0, 1, 2])
    np.testing.assert_array_equal(result.mesh.faces, [[0, 1, 2]])
    assert result.discarded_vertex_count == 2


def test_distribution_plots_support_histograms_and_optional_kde() -> None:
    import matplotlib.pyplot as plt

    projection_1d = pd.DataFrame(
        {"arclength_nm": [0.2, 0.4, 1.2, 1.4, 2.2, 2.4]}
    )
    figure_1d, axis_1d = bushesamongtrees.plot_1D_spline_distribution(
        projection_1d,
        bins=3,
        kde=True,
        kde_bandwidth_nm=0.5,
    )
    assert len(axis_1d.patches) == 3

    projection_2d = pd.DataFrame(
        {
            "plane_u_nm": [0.0, 0.2, 1.0, 1.2, 2.0, 2.2],
            "plane_v_nm": [0.0, 0.2, 1.0, 1.2, 2.0, 2.2],
        }
    )
    figure_2d, axis_2d = bushesamongtrees.plot_snapped_verts(
        projection_2d,
        bin_size_nm=1.0,
        kde=True,
        kde_bandwidth_nm=0.5,
    )

    assert axis_1d.get_xlabel() == "Arclength along spline (nm)"
    assert axis_2d.get_xlabel() == "Plane coordinate u (nm)"
    assert len(axis_2d.collections) >= 1
    plt.close(figure_1d)
    plt.close(figure_2d)
