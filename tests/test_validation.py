import math
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from mainproc import NeuronComp
from validation import (
    compare_contact_area_estimate,
    sphere_surface_contact_areas_nm2,
)


def _write_uv_sphere(
    path: Path,
    center_x: float,
    *,
    latitude_count: int = 20,
    longitude_count: int = 40,
) -> None:
    vertices = [[center_x, 0.0, 1.0]]
    for latitude_index in range(1, latitude_count):
        theta = math.pi * latitude_index / latitude_count
        for longitude_index in range(longitude_count):
            phi = 2.0 * math.pi * longitude_index / longitude_count
            vertices.append(
                [
                    center_x + math.sin(theta) * math.cos(phi),
                    math.sin(theta) * math.sin(phi),
                    math.cos(theta),
                ]
            )
    bottom_index = len(vertices)
    vertices.append([center_x, 0.0, -1.0])

    faces = []
    first_ring = 1
    for longitude_index in range(longitude_count):
        next_longitude = (longitude_index + 1) % longitude_count
        faces.append([0, first_ring + longitude_index, first_ring + next_longitude])
    for ring_index in range(latitude_count - 2):
        current_ring = 1 + ring_index * longitude_count
        next_ring = current_ring + longitude_count
        for longitude_index in range(longitude_count):
            next_longitude = (longitude_index + 1) % longitude_count
            a = current_ring + longitude_index
            b = current_ring + next_longitude
            c = next_ring + longitude_index
            d = next_ring + next_longitude
            faces.extend(([a, b, c], [b, d, c]))
    last_ring = 1 + (latitude_count - 2) * longitude_count
    for longitude_index in range(longitude_count):
        next_longitude = (longitude_index + 1) % longitude_count
        faces.append(
            [bottom_index, last_ring + next_longitude, last_ring + longitude_index]
        )

    with path.open("w", encoding="utf-8") as handle:
        for vertex in vertices:
            handle.write("v {:.12f} {:.12f} {:.12f}\n".format(*vertex))
        for face in faces:
            handle.write("f {} {} {}\n".format(*(index + 1 for index in face)))


def test_concentric_spheres_with_matching_surface_return_full_areas():
    area_a, area_b = sphere_surface_contact_areas_nm2(
        radius_a_nm=2.0,
        radius_b_nm=2.0,
        center_distance_nm=0.0,
        tolerance_nm=0.0,
    )

    assert area_a == pytest.approx(16.0 * math.pi)
    assert area_b == pytest.approx(16.0 * math.pi)


def test_sphere_pair_tolerance_returns_exact_spherical_band_areas():
    area_a, area_b = sphere_surface_contact_areas_nm2(
        radius_a_nm=2.0,
        radius_b_nm=1.0,
        center_distance_nm=2.0,
        tolerance_nm=0.5,
    )

    assert area_a == pytest.approx(2.0 * math.pi)
    assert area_b == pytest.approx(2.0 * math.pi)


def test_tangent_sphere_surfaces_have_zero_area_at_zero_tolerance():
    areas = sphere_surface_contact_areas_nm2(
        radius_a_nm=1.0,
        radius_b_nm=1.0,
        center_distance_nm=2.0,
        tolerance_nm=0.0,
    )

    assert areas == (0.0, 0.0)


def test_sphere_surface_contact_areas_reject_unrepresentable_area():
    with pytest.raises(ValueError, match="finite numeric range"):
        sphere_surface_contact_areas_nm2(
            radius_a_nm=1e308,
            radius_b_nm=1e308,
            center_distance_nm=0.0,
            tolerance_nm=0.0,
        )


@pytest.mark.parametrize(
    ("radius_a_nm", "radius_b_nm", "center_distance_nm", "tolerance_nm"),
    [
        (0.0, 1.0, 0.0, 0.0),
        (1.0, -1.0, 0.0, 0.0),
        (1.0, 1.0, -0.1, 0.0),
        (1.0, 1.0, 0.0, -0.1),
        (1.0, 1.0, math.inf, 1.0),
        (1.0, 1.0, 0.0, math.nan),
        (True, 1.0, 0.0, 0.0),
    ],
)
def test_sphere_surface_contact_areas_reject_invalid_geometry(
    radius_a_nm,
    radius_b_nm,
    center_distance_nm,
    tolerance_nm,
):
    with pytest.raises((TypeError, ValueError)):
        sphere_surface_contact_areas_nm2(
            radius_a_nm,
            radius_b_nm,
            center_distance_nm,
            tolerance_nm,
        )


def test_contact_area_validation_compares_an_existing_neuroncomp_estimate():
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    )
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    estimate_nm2 = NeuronComp(base_res=1.0).triangle_patch_area_nm2(
        vertices,
        faces,
        np.array([0, 1, 2], dtype=np.intp),
    )

    result = compare_contact_area_estimate(estimate_nm2, 1.0)

    assert result.estimated_area_nm2 == pytest.approx(0.5)
    assert result.reference_area_nm2 == 1.0
    assert result.absolute_error_nm2 == pytest.approx(0.5)
    assert result.relative_error == pytest.approx(0.5)


def test_sphere_reference_can_validate_existing_vertex_span_estimator(tmp_path):
    mesh_dir_a = tmp_path / "sphere-a"
    mesh_dir_b = tmp_path / "sphere-b"
    mesh_dir_a.mkdir()
    mesh_dir_b.mkdir()
    _write_uv_sphere(mesh_dir_a / "1.obj", center_x=0.0)
    _write_uv_sphere(mesh_dir_b / "2.obj", center_x=2.0)
    comparison = NeuronComp(mesh_dir_a, mesh_dir_b, base_res=1.0)

    body_id_a, body_id_b, score, estimate_nm2 = comparison.compare_pair_in_memory(
        1,
        2,
        threshold_native=0.5,
        voxel_size_nm=1.0,
    )
    reference_areas_nm2 = sphere_surface_contact_areas_nm2(
        radius_a_nm=1.0,
        radius_b_nm=1.0,
        center_distance_nm=2.0,
        tolerance_nm=0.5,
    )
    result = compare_contact_area_estimate(
        estimate_nm2,
        min(reference_areas_nm2),
    )

    assert (body_id_a, body_id_b) == (1, 2)
    assert score > 0
    assert result.estimated_area_nm2 > 0.0
    assert result.reference_area_nm2 == pytest.approx(0.625 * math.pi)
    assert result.absolute_error_nm2 >= 0.0
    assert result.relative_error is not None


def test_contact_area_validation_marks_relative_error_undefined_for_zero_reference():
    result = compare_contact_area_estimate(0.0, 0.0)

    assert result.absolute_error_nm2 == 0.0
    assert result.relative_error is None


def test_contact_area_validation_rejects_unrepresentable_relative_error():
    with pytest.raises(ValueError, match="relative error"):
        compare_contact_area_estimate(1e308, 1e-308)


@pytest.mark.parametrize(
    ("estimate", "reference"),
    [
        (-1.0, 0.0),
        (0.0, math.inf),
        (math.nan, 1.0),
        (True, 1.0),
    ],
)
def test_contact_area_validation_rejects_invalid_areas(estimate, reference):
    with pytest.raises((TypeError, ValueError)):
        compare_contact_area_estimate(estimate, reference)
