"""Offline tests for ``src/simple_api.py`` using stubbed neuPrint access.

The neuPrint client constructor and mesh fetch are replaced with stubs, so
these tests exercise the full wrapper wiring (token guard, caching, criteria
mapping, and figure construction) without any network access.
"""

import inspect
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import trimesh
from navis import MeshNeuron

CONTACTOME_DIR = Path(__file__).resolve().parents[2]
SRC_DIRECTORY = CONTACTOME_DIR / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

import simple_api
from mainprocessing.anatomy.roi import ROIHullResult

SPHERE_A = 1
SPHERE_B = 2
SPHERE_C = 3
SPHERE_RADIUS = 600.0


def _make_icosphere(body_id: int, center) -> MeshNeuron:
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=SPHERE_RADIUS)
    mesh.apply_translation(center)
    return MeshNeuron(
        (np.asarray(mesh.vertices), np.asarray(mesh.faces, dtype=np.int32)),
        id=body_id,
    )


STUB_MESHES = {
    SPHERE_A: _make_icosphere(SPHERE_A, (0, 0, 0)),
    SPHERE_B: _make_icosphere(SPHERE_B, (800, 0, 0)),  # overlaps sphere A
    SPHERE_C: _make_icosphere(SPHERE_C, (5000, 0, 0)),  # far from A and B
}


class DummyClient:
    def __init__(self, *args, **kwargs) -> None:
        pass


@pytest.fixture(autouse=True)
def _stub_neuprint(monkeypatch):
    """Stub the network: client constructor, token, and mesh fetch."""
    monkeypatch.setattr(simple_api, "Client", DummyClient)
    monkeypatch.setenv("NEUPRINT_API_KEY", "dummy-token-for-offline-test")
    monkeypatch.setattr(
        simple_api.neuprint_io,
        "get_mesh_dict",
        lambda client, body_ids, lod=0: {bid: STUB_MESHES[bid] for bid in body_ids},
    )
    simple_api.reset_cache()
    yield
    simple_api.reset_cache()


@pytest.fixture(autouse=True)
def _bypass_span_precheck(monkeypatch):
    """The uniform-spacing precheck belongs to the underlying vertex-span
    method (covered by the neuron_comp tests); synthetic meshes bypass it."""
    import mainprocessing.contact.neuron_comp as neuron_comp_mod

    monkeypatch.setattr(
        neuron_comp_mod.NeuronComp,
        "check_vertex_span_surface_area_assumptions",
        lambda self, *args, **kwargs: True,
    )


def test_placeholder_token_raises(monkeypatch):
    monkeypatch.setenv("NEUPRINT_API_KEY", "paste your token here")
    simple_api.reset_cache()
    with pytest.raises(ValueError, match="NEUPRINT_API_KEY"):
        simple_api.get_total_surface(SPHERE_A)


def test_get_total_surface_value():
    area = simple_api.get_total_surface(SPHERE_A)
    expected = float(STUB_MESHES[SPHERE_A].trimesh.area) * 8.0**2
    assert area == pytest.approx(expected)
    # Second call is served from the mesh cache.
    assert simple_api.get_total_surface(SPHERE_A) == area


def test_get_total_surface_rejects_unknown_method():
    with pytest.raises(ValueError, match="available methods"):
        simple_api.get_total_surface(SPHERE_A, method="nope")


def test_get_contact_area_vertex_span():
    span = simple_api.get_contact_area(
        SPHERE_A, SPHERE_B, method="vertex_span", threshold_nm=400.0
    )
    total = simple_api.get_total_surface(SPHERE_A)
    assert 0 < span < total / 10


def test_get_contact_area_proximity_and_voxel():
    proximity = simple_api.get_contact_area(
        SPHERE_A, SPHERE_B, method="proximity", threshold_nm=400.0
    )
    assert proximity > 0

    voxel = simple_api.get_contact_area(
        SPHERE_A, SPHERE_B, method="voxel", threshold_nm=400.0, voxel_size_nm=400.0
    )
    assert np.isfinite(voxel)


def test_get_contact_area_rejects_unknown_method():
    with pytest.raises(ValueError, match="available methods"):
        simple_api.get_contact_area(SPHERE_A, SPHERE_B, method="nope")


def test_get_relative_contact_methods():
    total = simple_api.get_total_surface(SPHERE_A)
    span = simple_api.get_contact_area(
        SPHERE_A, SPHERE_B, method="vertex_span", threshold_nm=400.0
    )

    frac = simple_api.get_relative_contact(
        SPHERE_A, SPHERE_B, method="vertex_span_frac", threshold_nm=400.0
    )
    assert frac == pytest.approx(min(span / total, 1.0))

    min_frac = simple_api.get_relative_contact(
        SPHERE_A, SPHERE_B, method="min_frac_adj_verts", threshold_nm=400.0
    )
    combined = simple_api.get_relative_contact(
        SPHERE_A, SPHERE_B, method="combined_frac_adj_verts", threshold_nm=400.0
    )
    assert 0 <= min_frac <= 1
    assert 0 <= combined <= 1
    assert min_frac <= combined


def test_get_relative_contact_default_method():
    default = inspect.signature(simple_api.get_relative_contact).parameters[
        "method"
    ].default
    assert default == "min_frac_adj_verts"
    value = simple_api.get_relative_contact(SPHERE_A, SPHERE_B, threshold_nm=400.0)
    assert 0 <= value <= 1


def test_get_surface_in_roi(monkeypatch):
    def fake_build_roi_hull(self, roi_name=None, *, client=None, **kwargs):
        box = trimesh.creation.box(extents=(1200, 1200, 1200))
        box.apply_translation((600, 0, 0))
        fit = types.SimpleNamespace(accepted=True, mesh=box)
        return ROIHullResult(
            roi_name=roi_name, source_volume=None, source_mesh=box, units=None, fit=fit
        )

    import mainprocessing.anatomy.roi as roi_mod

    monkeypatch.setattr(roi_mod.NeuronProcessing, "build_roi_hull", fake_build_roi_hull)

    roi_area = simple_api.get_surface_in_roi(SPHERE_A, "TEST_ROI")
    total = simple_api.get_total_surface(SPHERE_A)
    assert 0 < roi_area < total


def test_plot_contact_returns_figure_with_contact_vertices():
    figure = simple_api.plot_contact(SPHERE_A, SPHERE_B, threshold_nm=400.0)
    trace_names = [trace.name or "" for trace in figure.data]
    assert any("adjacent vertices" in name for name in trace_names)


# ----------------------------------------------------------------------
# Batch workflow tests
# ----------------------------------------------------------------------


def test_get_contact_area_batch():
    pairs = [(SPHERE_A, SPHERE_B), (SPHERE_B, SPHERE_A)]
    results = simple_api.get_contact_area_batch(
        pairs, method="proximity", threshold_nm=400.0
    )
    assert len(results) == 2
    for r in results:
        assert "body_id_a" in r
        assert "body_id_b" in r
        assert "sampled_surface_near_area_nm2_min" in r
        assert r["sampled_surface_near_area_nm2_min"] > 0


def test_get_contact_area_batch_empty():
    results = simple_api.get_contact_area_batch([], method="proximity")
    assert results == []


def test_get_contact_area_batch_rejects_unknown_method():
    with pytest.raises(ValueError, match="available methods"):
        simple_api.get_contact_area_batch(
            [(SPHERE_A, SPHERE_B)], method="nope"
        )


def test_get_contact_matrix_aabb_pruning():
    # A and B overlap; C is far away and should be pruned by AABB
    results = simple_api.get_contact_matrix(
        [SPHERE_A, SPHERE_B, SPHERE_C],
        method="proximity",
        threshold_nm=400.0,
    )
    pair_ids = {(r["body_id_a"], r["body_id_b"]) for r in results}
    # Only the (A, B) pair should survive AABB pruning
    assert (SPHERE_A, SPHERE_B) in pair_ids or (SPHERE_B, SPHERE_A) in pair_ids
    assert all(
        SPHERE_C not in (r["body_id_a"], r["body_id_b"]) for r in results
    )


def test_get_contact_matrix_too_few_ids():
    results = simple_api.get_contact_matrix([SPHERE_A], method="proximity")
    assert results == []


def test_run_threshold_sweep():
    thresholds = [200.0, 400.0]
    results = simple_api.run_threshold_sweep(
        [SPHERE_A, SPHERE_B],
        thresholds,
        method="proximity",
    )
    # Should have results for both thresholds (A and B overlap)
    threshold_values = {r["threshold_nm"] for r in results}
    assert threshold_values == set(thresholds)
    for r in results:
        assert "threshold_nm" in r
        assert "body_id_a" in r
        assert "body_id_b" in r


def test_run_threshold_sweep_empty():
    results = simple_api.run_threshold_sweep(
        [SPHERE_A, SPHERE_B], [], method="proximity"
    )
    assert results == []


def test_get_total_surface_batch():
    results = simple_api.get_total_surface_batch(
        [SPHERE_A, SPHERE_B, SPHERE_C]
    )
    assert len(results) == 3
    assert SPHERE_A in results
    assert SPHERE_B in results
    assert SPHERE_C in results
    # All spheres have the same radius, so areas should be equal
    assert results[SPHERE_A] == pytest.approx(results[SPHERE_B])
    assert results[SPHERE_A] == pytest.approx(results[SPHERE_C])
    # Cross-check against single-pair API
    single = simple_api.get_total_surface(SPHERE_A)
    assert results[SPHERE_A] == pytest.approx(single)


def test_get_total_surface_batch_empty():
    results = simple_api.get_total_surface_batch([])
    assert results == {}
