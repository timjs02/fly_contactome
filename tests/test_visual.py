import sys
import csv
import re
from pathlib import Path
from typing import Any, cast

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend import Legend
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D
import numpy as np
import pytest

CONTACTOME_DIR = Path(__file__).resolve().parents[1]
if str(CONTACTOME_DIR) not in sys.path:
    sys.path.insert(0, str(CONTACTOME_DIR))

# The visualization tests cover the coordinate system, voxel overlays, and the
# rendered geometric output. They act as a safety check that the plotting code
# preserves the same spatial semantics as the contact analysis itself.
from postproc import (
    export_voxel_counts,
    plot_3d_points,
    plot_3d_points_interactive,
    visualize_contact_surface,
    visualize_contact_results,
)
from mainproc import NeuronComp


def test_visualization_uses_neuroncomp_exclusive_threshold(tmp_path):
    mesh_dir_a = tmp_path / "mesh-a"
    mesh_dir_b = tmp_path / "mesh-b"
    mesh_dir_a.mkdir()
    mesh_dir_b.mkdir()
    (mesh_dir_a / "1.obj").write_text("v 0 0 0\n", encoding="utf-8")
    (mesh_dir_b / "2.obj").write_text("v 1 0 0\n", encoding="utf-8")
    comparison = NeuronComp(mesh_dir_a, mesh_dir_b, base_res=1.0)

    indices_at_boundary = comparison.adjacent_vertex_indices(
        1,
        2,
        threshold_native=1.0,
    )
    indices_inside_threshold = comparison.adjacent_vertex_indices(
        1,
        2,
        threshold_native=1.01,
    )

    assert [indices.tolist() for indices in indices_at_boundary] == [[], []]
    assert [indices.tolist() for indices in indices_inside_threshold] == [[0], [0]]


def test_plot_3d_points_returns_figure_and_plots_single_array():
    points = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])

    fig, ax = plot_3d_points(points, title="Vertices")

    assert fig is ax.figure
    assert len(ax.collections) == 1
    assert ax.get_title() == "Vertices"
    assert [ax.get_xlabel(), ax.get_ylabel(), ax.get_zlabel()] == ["X", "Y", "Z"]
    plt.close(fig)


def test_plot_3d_points_plots_named_groups_with_colors_and_legend():
    groups = {
        "first": np.array([[0.0, 0.0, 0.0]]),
        "second": np.array([[1.0, 2.0, 3.0]]),
    }

    fig, ax = plot_3d_points(groups, colors={"first": "red", "second": "blue"})

    assert [collection.get_label() for collection in ax.collections] == ["first", "second"]
    legend = cast(Legend, ax.get_legend())
    assert [text.get_text() for text in legend.get_texts()] == ["first", "second"]
    np.testing.assert_allclose(np.asarray(ax.collections[0].get_facecolor())[0], [1.0, 0.0, 0.0, 0.8])
    np.testing.assert_allclose(np.asarray(ax.collections[1].get_facecolor())[0], [0.0, 0.0, 1.0, 0.8])
    plt.close(fig)


def test_plot_3d_points_shows_legend_for_single_named_group():
    fig, ax = plot_3d_points({"only group": np.array([[0.0, 0.0, 0.0]])})

    legend = cast(Legend, ax.get_legend())
    assert [text.get_text() for text in legend.get_texts()] == ["only group"]
    plt.close(fig)


def test_plot_3d_points_reuses_axes_and_sets_equal_spatial_scale():
    fig = plt.figure()
    ax = cast(Axes3D, fig.add_subplot(111, projection="3d"))
    points = np.array([[0.0, 0.0, 0.0], [4.0, 2.0, 1.0]])

    returned_fig, returned_ax = plot_3d_points(points, ax=ax)

    assert returned_fig is fig
    assert returned_ax is ax
    aspect = cast(np.ndarray, ax.get_box_aspect())
    np.testing.assert_allclose(aspect / aspect[0], [1.0, 0.5, 0.25])
    plt.close(fig)


@pytest.mark.parametrize(
    "points",
    [
        np.array([1.0, 2.0, 3.0]),
        np.empty((0, 3)),
        np.array([[0.0, np.nan, 1.0]]),
        np.array([["x", "y", "z"]]),
    ],
)
def test_plot_3d_points_rejects_invalid_or_empty_data(points):
    with pytest.raises(ValueError):
        plot_3d_points(points)


def test_plot_3d_points_rejects_invalid_axes():
    fig, ax = plt.subplots()

    with pytest.raises(ValueError, match="3D axes"):
        plot_3d_points(np.array([[0.0, 0.0, 0.0]]), ax=cast(Axes3D, ax))

    plt.close(fig)


def test_plot_3d_points_draws_origin_aligned_voxel_wireframes():
    points = {"mesh": np.array([[0.0, 0.0, 0.0]])}
    voxel_indices = np.array([[-1, 0, 2]])

    fig, ax = plot_3d_points(
        points,
        voxel_indices=voxel_indices,
        voxel_size=2.0,
    )

    voxel_lines = next(
        collection for collection in ax.collections
        if isinstance(collection, Line3DCollection)
    )
    segments = np.asarray(voxel_lines._segments3d)
    assert segments.shape == (12, 2, 3)
    np.testing.assert_allclose(segments.min(axis=(0, 1)), [-2.0, 0.0, 4.0])
    np.testing.assert_allclose(segments.max(axis=(0, 1)), [0.0, 2.0, 6.0])
    np.testing.assert_allclose(voxel_lines.get_colors()[0], [1.0, 0.0, 0.0, 1.0])
    plt.close(fig)


def test_plot_3d_points_interactive_matplotlib_returns_figure_and_voxel_overlay():
    fig, ax = plot_3d_points_interactive(
        {"mesh": np.array([[0.0, 0.0, 0.0]])},
        backend="matplotlib",
        voxel_indices=np.array([[0, 0, 0]]),
        voxel_size=4.0,
    )

    assert fig is ax.figure
    assert len(ax.collections) == 2
    plt.close(fig)


@pytest.mark.parametrize(
    ("voxel_indices", "voxel_size"),
    [
        (np.array([[0, 0, 0]]), None),
        (None, 1.0),
        (np.array([[0.5, 0, 0]]), 1.0),
        (np.array([[0, 0]]), 1.0),
    ],
)
def test_plot_3d_points_rejects_invalid_voxel_overlay(voxel_indices, voxel_size):
    with pytest.raises(ValueError):
        plot_3d_points(
            np.array([[0.0, 0.0, 0.0]]),
            voxel_indices=voxel_indices,
            voxel_size=voxel_size,
        )


@pytest.mark.parametrize(
    ("suffix", "delimiter"),
    [(".csv", ","), (".tsv", "\t")],
)
def test_export_voxel_counts_writes_corner_coordinates_counts_and_total(tmp_path, suffix, delimiter):
    output_path = tmp_path / f"counts{suffix}"
    voxel_counts = ({(-1, 0, 2): 3, (0, 1, -1): 1}, 9)
    adjacent_vertices = (
        np.array([[10.0, 11.0, 12.0], [13.0, 14.0, 15.0]]),
        np.array([[21.0, 22.0, 23.0]]),
    )

    result_path = export_voxel_counts(
        voxel_counts,
        output_path,
        adjacent_vertices=adjacent_vertices,
        neuron_ids=(61997, 117461),
        voxel_size=100.0,
        contact_area_nm2=12.5,
    )

    assert result_path.parent == output_path.parent
    assert re.fullmatch(rf"counts_\d{{8}}_\d{{6}}_\d{{6}}{suffix}", result_path.name)
    assert result_path.is_file()
    with result_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter=delimiter))
    assert list(rows[0]) == [
        "record_type", "neuron_a_body_id", "neuron_b_body_id", "vertex_body_id",
        "vertex_x", "vertex_y", "vertex_z", "voxel_corner_x", "voxel_corner_y",
        "voxel_corner_z", "min_vertex_count", "total_score", "contact_area_nm2",
    ]
    assert [row["record_type"] for row in rows] == [
        "adjacent_vertex", "adjacent_vertex", "adjacent_vertex", "voxel", "voxel", "summary"
    ]
    assert [(row["neuron_a_body_id"], row["neuron_b_body_id"]) for row in rows] == [
        ("61997", "117461")
    ] * 6
    assert [
        (row["vertex_body_id"], row["vertex_x"], row["vertex_y"], row["vertex_z"])
        for row in rows[:3]
    ] == [
        ("61997", "10.0", "11.0", "12.0"),
        ("61997", "13.0", "14.0", "15.0"),
        ("117461", "21.0", "22.0", "23.0"),
    ]
    assert [
        (row["voxel_corner_x"], row["voxel_corner_y"], row["voxel_corner_z"], row["min_vertex_count"])
        for row in rows[3:5]
    ] == [("-100.0", "0.0", "200.0", "3"), ("0.0", "100.0", "-100.0", "1")]
    assert rows[-1]["total_score"] == "9"
    assert rows[-1]["contact_area_nm2"] == "12.5"


def test_export_voxel_counts_writes_summary_for_empty_mapping(tmp_path):
    output_path = tmp_path / "empty.csv"

    result_path = export_voxel_counts(
        ({}, 0),
        output_path,
        adjacent_vertices=(np.empty((0, 3)), np.empty((0, 3))),
        neuron_ids=(1, 2),
        voxel_size=100.0,
    )

    assert re.fullmatch(r"empty_\d{8}_\d{6}_\d{6}\.csv", result_path.name)
    with result_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["record_type"] for row in rows] == ["summary"]
    assert rows[0]["total_score"] == "0"


@pytest.mark.parametrize(
    ("voxel_counts", "adjacent_vertices", "neuron_ids", "output_path", "voxel_size"),
    [
        (({}, 0), (np.empty((0, 3)), np.empty((0, 3))), (1, 2), "counts.txt", 100.0),
        (({}, 0), (np.empty((0, 3)), np.empty((0, 3))), (1, 2), "counts.csv", 0.0),
        (({}, 0), (np.empty((0, 3)), np.empty((0, 3))), (1, 2), "counts.csv", np.inf),
        ([], (np.empty((0, 3)), np.empty((0, 3))), (1, 2), "counts.csv", 100.0),
        (([], 0), (np.empty((0, 3)), np.empty((0, 3))), (1, 2), "counts.csv", 100.0),
        (({(0, 0): 1}, 1), (np.empty((0, 3)), np.empty((0, 3))), (1, 2), "counts.csv", 100.0),
        (({(0, 0, 0): 0}, 0), (np.empty((0, 3)), np.empty((0, 3))), (1, 2), "counts.csv", 100.0),
        (({}, -1), (np.empty((0, 3)), np.empty((0, 3))), (1, 2), "counts.csv", 100.0),
        (({}, 1.5), (np.empty((0, 3)), np.empty((0, 3))), (1, 2), "counts.csv", 100.0),
        (({}, 0), (np.array([1.0, 2.0, 3.0]), np.empty((0, 3))), (1, 2), "counts.csv", 100.0),
        (({}, 0), (np.empty((0, 3)), np.empty((0, 3))), (1,), "counts.csv", 100.0),
    ],
)
def test_export_voxel_counts_rejects_invalid_arguments(
    tmp_path, voxel_counts, adjacent_vertices, neuron_ids, output_path, voxel_size
):
    with pytest.raises(ValueError):
        export_voxel_counts(
            voxel_counts,
            tmp_path / output_path,
            adjacent_vertices=adjacent_vertices,
            neuron_ids=neuron_ids,
            voxel_size=voxel_size,
        )


def test_plot_3d_points_interactive_saves_labeled_plotly_html(tmp_path):
    requested_path = tmp_path / "plots" / "points.html"
    points = {
        "Dm4": np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]),
        "L3": np.array([[6.0, 7.0, 8.0]]),
    }

    fig = plot_3d_points_interactive(
        points,
        requested_path,
        colors={"Dm4": "red", "L3": "blue"},
        point_size=4.0,
        opacity=0.5,
        title="Nearby neuron points",
        axis_labels=("X nm", "Y nm", "Z nm"),
    )

    output_path = next(requested_path.parent.glob("points_*.html"))
    assert re.fullmatch(r"points_\d{8}_\d{6}_\d{6}\.html", output_path.name)
    assert output_path.is_file()
    html = output_path.read_text(encoding="utf-8")
    assert "<html" in html.lower()
    assert "Plotly.newPlot" in html
    plotly_data = cast(Any, fig).data
    assert len(plotly_data) == 2
    assert [trace.name for trace in plotly_data] == ["Dm4", "L3"]
    assert [trace.marker.color for trace in plotly_data] == ["red", "blue"]
    assert [trace.marker.size for trace in plotly_data] == [4.0, 4.0]
    assert fig.layout.title.text == "Nearby neuron points"
    assert fig.layout.scene.xaxis.title.text == "X nm"


def test_plot_3d_points_interactive_adds_plotly_voxel_wireframe(tmp_path):
    requested_path = tmp_path / "plots" / "contact.html"
    points = {"mesh": np.array([[-2.0, 0.0, 4.0]])}

    fig = plot_3d_points_interactive(
        points,
        requested_path,
        voxel_indices=np.array([[-1, 0, 2]]),
        voxel_size=2.0,
    )

    assert len(fig.data) == 2
    wireframe = fig.data[1]
    assert wireframe.mode == "lines"
    assert wireframe.name == "contact voxels"
    assert wireframe.line.color == "red"
    assert wireframe.hoverinfo == "skip"
    assert tuple(wireframe.x[:3]) == (-2.0, 0.0, None)
    assert tuple(wireframe.y[:3]) == (0.0, 0.0, None)
    assert tuple(wireframe.z[:3]) == (4.0, 4.0, None)
    assert tuple(wireframe.x[3:6]) == (0.0, 0.0, None)
    assert tuple(wireframe.y[3:6]) == (0.0, 2.0, None)
    assert tuple(wireframe.z[3:6]) == (4.0, 4.0, None)
    assert next(requested_path.parent.glob("contact_*.html")).is_file()


def test_visualize_contact_surface_highlights_method_selection_and_area_labels(tmp_path):
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    requested_path = tmp_path / "surface.html"

    figure = visualize_contact_surface(
        vertices,
        faces,
        selected_face_indices=np.array([1]),
        selected_vertex_indices=np.array([0, 2]),
        estimated_area_nm2=0.5,
        reference_area_nm2=0.75,
        method_name="triangle patch",
        output_html=requested_path,
    )

    assert [trace.name for trace in figure.data] == [
        "Mesh",
        "Detected faces (1)",
        "Detected vertices (2)",
    ]
    assert tuple(figure.data[1].i) == (0,)
    assert tuple(figure.data[1].j) == (2,)
    assert tuple(figure.data[1].k) == (3,)
    assert "triangle patch" in figure.layout.title.text
    assert "Estimated area: 0.500 nm²" in figure.layout.title.text
    assert "Reference area: 0.750 nm²" in figure.layout.title.text
    output_path = next(tmp_path.glob("surface_*.html"))
    assert "Plotly.newPlot" in output_path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("selected_face_indices", "selected_vertex_indices"),
    [
        (np.array([2]), None),
        (None, np.array([-1])),
        (np.array([0.5]), None),
    ],
)
def test_visualize_contact_surface_rejects_invalid_selections(
    selected_face_indices,
    selected_vertex_indices,
):
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    )
    faces = np.array([[0, 1, 2]], dtype=np.int32)

    with pytest.raises(ValueError):
        visualize_contact_surface(
            vertices,
            faces,
            selected_face_indices=selected_face_indices,
            selected_vertex_indices=selected_vertex_indices,
        )


@pytest.mark.parametrize("area_column", ("min_contact_area", "max_contact_area"))
def test_visualize_contact_results_reruns_detection_and_deduplicates_area_rows(
    tmp_path, area_column
):
    mesh_dir = tmp_path / "meshes"
    mesh_dir.mkdir()
    for body_id, offset in ((1, 0.0), (2, 0.1), (3, 10.0)):
        (mesh_dir / f"{body_id}.obj").write_text(
            f"v 0 0 {offset}\n"
            f"v 1 0 {offset}\n"
            f"v 0 1 {offset}\n"
            "f 1 2 3\n",
            encoding="utf-8",
        )
    results_csv = tmp_path / "all_contacting_pairs.csv"
    with results_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "voxel_size_nm",
                "threshold_nm",
                "body_id_a",
                "body_id_b",
                "score",
                area_column,
            ],
        )
        writer.writeheader()
        writer.writerows(
            [
                {
                    "voxel_size_nm": 100,
                    "threshold_nm": 0.5,
                    "body_id_a": 1,
                    "body_id_b": 2,
                    "score": 3,
                    area_column: 4,
                },
                {
                    "voxel_size_nm": 200,
                    "threshold_nm": 0.5,
                    "body_id_a": 1,
                    "body_id_b": 2,
                    "score": 5,
                    area_column: 4,
                },
                {
                    "voxel_size_nm": 100,
                    "threshold_nm": 0.5,
                    "body_id_a": 1,
                    "body_id_b": 3,
                    "score": 10,
                    area_column: 2,
                },
            ]
        )

    outputs = visualize_contact_results(
        results_csv,
        mesh_dir,
        nm_per_native_unit=1.0,
        output_dir=tmp_path / "visualizations",
        selection="area",
        top_n=1,
    )

    assert len(outputs) == 1
    assert "contact_1_2_threshold_0.5nm" in outputs[0].name
    html = outputs[0].read_text(encoding="utf-8")
    assert "Contact faces A (1)" in html
    assert "Detected vertices B (3)" in html
    assert "Fully selected face area" in html
    assert "mean 0.500 nm\\u00b2" in html
    expected_area_label = (
        "CSV minimum contact area"
        if area_column == "min_contact_area"
        else "CSV legacy maximum contact area"
    )
    assert expected_area_label in html
    assert "0.500 nm" in html

    score_outputs = visualize_contact_results(
        results_csv,
        mesh_dir,
        nm_per_native_unit=1.0,
        output_dir=tmp_path / "score-visualizations",
        selection="score",
        top_n=1,
        ranking_scope="per-threshold",
    )
    assert len(score_outputs) == 2
    assert any("_voxel_100nm" in path.name for path in score_outputs)
    assert any("_voxel_200nm" in path.name for path in score_outputs)
