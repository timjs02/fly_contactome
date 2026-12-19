import numpy as np
import pytest
import trimesh

from src.mainprocessing.anatomy.roi import fit_open3d_concave_hull


def _torus_mesh() -> trimesh.Trimesh:
    major_segments, minor_segments = 24, 12
    major_radius, minor_radius = 2.0, 0.7
    major_angles = np.arange(major_segments) * (2 * np.pi / major_segments)
    minor_angles = np.arange(minor_segments) * (2 * np.pi / minor_segments)
    major_grid, minor_grid = np.meshgrid(major_angles, minor_angles, indexing="ij")
    vertices = np.column_stack(
        (
            ((major_radius + minor_radius * np.cos(minor_grid)) * np.cos(major_grid)).ravel(),
            ((major_radius + minor_radius * np.cos(minor_grid)) * np.sin(major_grid)).ravel(),
            (minor_radius * np.sin(minor_grid)).ravel(),
        )
    )
    faces = []
    for major_index in range(major_segments):
        for minor_index in range(minor_segments):
            a = major_index * minor_segments + minor_index
            b = ((major_index + 1) % major_segments) * minor_segments + minor_index
            c = ((major_index + 1) % major_segments) * minor_segments + (minor_index + 1) % minor_segments
            d = major_index * minor_segments + (minor_index + 1) % minor_segments
            faces.extend(((a, b, c), (a, c, d)))
    return trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces), process=False)


def test_open3d_alpha_shape_wraps_open_concave_surface() -> None:
    source_mesh = _torus_mesh()
    source_mesh.update_faces(np.arange(len(source_mesh.faces) - 1))
    assert not source_mesh.is_watertight
    source_vertices = source_mesh.vertices.copy()

    fit = fit_open3d_concave_hull(
        source_mesh,
        n_surface_samples=2_000,
        max_input_points=2_500,
    )

    assert fit.accepted
    assert fit.mesh.is_volume and fit.mesh.is_watertight
    assert fit.selected.component_count == 1
    assert fit.selected.sampled_surface_coverage == 1.0
    assert fit.mesh.volume < source_mesh.convex_hull.volume * 0.9
    assert fit.input_point_count <= 2_500
    np.testing.assert_array_equal(source_mesh.vertices, source_vertices)


@pytest.mark.parametrize(
    ("extra_uncovered_points", "expected_accepted"),
    ((0, True), (1, False)),
)
def test_hull_acceptance_uses_99_95_percent_coverage_threshold(
    monkeypatch: pytest.MonkeyPatch,
    extra_uncovered_points: int,
    expected_accepted: bool,
) -> None:
    def signed_distance(
        _candidate: trimesh.Trimesh,
        points: np.ndarray,
    ) -> np.ndarray:
        max_uncovered = int(np.floor(0.0005 * len(points)))
        distances = np.zeros(len(points))
        distances[: max_uncovered + extra_uncovered_points] = -1.0
        return distances

    monkeypatch.setattr(trimesh.proximity, "signed_distance", signed_distance)
    fit = fit_open3d_concave_hull(
        _torus_mesh(),
        n_surface_samples=2_000,
        max_input_points=2_500,
    )

    assert fit.accepted is expected_accepted
    assert (
        fit.selected.sampled_surface_coverage >= 0.9995
    ) is expected_accepted


def test_open3d_alpha_shape_rejects_non_increasing_alpha_schedule() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        fit_open3d_concave_hull(
            _torus_mesh(),
            n_surface_samples=100,
            max_input_points=200,
            alpha_fractions=(0.2, 0.1),
        )
