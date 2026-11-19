from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import navis
import numpy as np
import pandas as pd
import mainproc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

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
    mesh = SimpleNamespace(
        vertices=np.array([[2.0, 3.0, 0.0], [8.0, 0.0, 4.0]])
    )

    projected = bushesamongtrees.snap_vertices_to_spline(
        np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
        mesh,
        voxel_size_nm=2.0,
    )

    np.testing.assert_allclose(projected["arclength_nm"], [4.0, 16.0])
    np.testing.assert_allclose(projected["radial_distance_nm"], [6.0, 8.0])
    np.testing.assert_allclose(projected["projected_x_native"], [2.0, 8.0])
    np.testing.assert_array_equal(projected["segment_index"], [0, 0])


def test_snap_vertices_handles_repeated_spline_points() -> None:
    mesh = SimpleNamespace(vertices=np.array([[5.0, 1.0, 0.0]]))

    projected = bushesamongtrees.snap_vertices_to_spline(
        np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
            ]
        ),
        mesh,
        voxel_size_nm=1.0,
    )

    assert projected.loc[0, "segment_index"] == 1
    assert projected.loc[0, "arclength_nm"] == 5.0
    assert projected.loc[0, "radial_distance_nm"] == 1.0


def test_select_splines_in_neuron_bounds_includes_intersections_only() -> None:
    neuron = SimpleNamespace(
        vertices=np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
            ]
        )
    )
    splines = {
        (0, 0, "R"): np.array([[-1.0, 0.5, 0.5], [2.0, 0.5, 0.5]]),
        (1, 0, "R"): np.array([[-1.0, 0.9, 0.5], [0.9, 2.0, 0.5]]),
        (2, 0, "R"): np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
    }

    selected = bushesamongtrees.select_splines_in_neuron_bounds(splines, neuron)

    assert list(selected) == [(0, 0, "R"), (2, 0, "R")]
    assert selected[(0, 0, "R")] is splines[(0, 0, "R")]


def test_select_splines_in_neuron_bounds_converts_padding_to_native_units() -> None:
    neuron = SimpleNamespace(
        vertices=np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    )
    splines = {
        (0, 0, "R"): np.array([[1.25, 0.5, 0.5], [2.0, 0.5, 0.5]]),
    }

    selected = bushesamongtrees.select_splines_in_neuron_bounds(
        splines,
        neuron,
        padding_nm=2.0,
        voxel_size_nm=8.0,
    )

    assert list(selected) == [(0, 0, "R")]


def test_select_splines_in_neuron_bounds_rejects_invalid_spline() -> None:
    neuron = SimpleNamespace(vertices=np.array([[0.0, 0.0, 0.0]]))

    with np.testing.assert_raises_regex(ValueError, "Spline .* finite array"):
        bushesamongtrees.select_splines_in_neuron_bounds(
            {(0, 0, "R"): np.array([[0.0, 0.0, 0.0]])},
            neuron,
        )


def test_select_splines_in_neuron_bounds_rejects_invalid_padding() -> None:
    neuron = SimpleNamespace(vertices=np.array([[0.0, 0.0, 0.0]]))

    with np.testing.assert_raises_regex(ValueError, "padding_nm"):
        bushesamongtrees.select_splines_in_neuron_bounds(
            {},
            neuron,
            padding_nm=-1.0,
        )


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
