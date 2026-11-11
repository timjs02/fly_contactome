"""Tests for the cached, cropped contact queries used by the Dm4 pipeline."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.distance import cdist

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from config import RunConfig
from mainproc import NeuronComp


def _mesh(vertices: np.ndarray) -> SimpleNamespace:
    """Minimal stand-in for a MeshNeuron: the pipeline only reads ``vertices``."""
    return SimpleNamespace(vertices=np.asarray(vertices, dtype=float))


def _comparison(
    verts_a: np.ndarray,
    verts_b: np.ndarray,
    run_conf: RunConfig | None = None,
) -> NeuronComp:
    return NeuronComp(
        neuprint_use=True,
        neulist_a={1: _mesh(verts_a)},
        neulist_b={2: _mesh(verts_b)},
        run_conf=run_conf,
        base_res=1.0,
    )


def _reference_indices(verts_a, verts_b, threshold):
    """Brute-force strict-inequality reference (distance < threshold)."""
    distances = cdist(verts_a, verts_b)
    return (
        np.flatnonzero(distances.min(axis=1) < threshold),
        np.flatnonzero(distances.min(axis=0) < threshold),
    )


@pytest.fixture
def partially_overlapping_clouds():
    rng = np.random.default_rng(7)
    verts_a = rng.uniform(0, 20, size=(400, 3))
    # B only overlaps the upper corner of A, so cropping must skip many points.
    verts_b = rng.uniform(15, 40, size=(300, 3))
    return verts_a, verts_b


@pytest.mark.parametrize("threshold", [0.5, 1.0, 2.5, 5.0])
def test_indices_match_bruteforce_reference(partially_overlapping_clouds, threshold):
    verts_a, verts_b = partially_overlapping_clouds
    comparison = _comparison(verts_a, verts_b)

    got_a, got_b = comparison.adjacent_vertex_indices(1, 2, threshold)
    want_a, want_b = _reference_indices(verts_a, verts_b, threshold)

    np.testing.assert_array_equal(got_a, want_a)
    np.testing.assert_array_equal(got_b, want_b)


def test_vertex_exactly_at_threshold_is_excluded():
    """Boundary semantics: nearest-neighbor distance must be strictly below the threshold."""
    verts_a = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    verts_b = np.array([[1.0, 0.0, 0.0], [30.0, 0.0, 0.0]])
    comparison = _comparison(verts_a, verts_b)

    at_boundary_a, at_boundary_b = comparison.adjacent_vertex_indices(1, 2, 1.0)
    just_above_a, just_above_b = comparison.adjacent_vertex_indices(1, 2, 1.0001)

    assert at_boundary_a.size == 0 and at_boundary_b.size == 0
    np.testing.assert_array_equal(just_above_a, [0])
    np.testing.assert_array_equal(just_above_b, [0])


def test_boundary_vertex_is_excluded_when_a_larger_sweep_bound_cached_it():
    """With a sweep, the cached query bound is larger than the threshold, so the
    strict ``<`` filter (not SciPy's exclusive bound) enforces the boundary."""
    verts_a = np.array([[0.0, 0.0, 0.0]])
    verts_b = np.array([[1.0, 0.0, 0.0]])
    comparison = _comparison(verts_a, verts_b, run_conf=RunConfig([1.0, 5.0], [200]))

    assert comparison.adjacent_vertex_indices(1, 2, 1.0)[0].size == 0
    assert comparison.adjacent_vertex_indices(1, 2, 5.0)[0].size == 1


def test_sweep_results_do_not_depend_on_query_order(partially_overlapping_clouds):
    """A cached larger-bound query must give the same answer as a fresh small-bound query."""
    verts_a, verts_b = partially_overlapping_clouds
    run_conf = RunConfig([0.5, 1.0, 2.5, 5.0], [200])
    swept = _comparison(verts_a, verts_b, run_conf=run_conf)

    for threshold in (5.0, 0.5, 2.5, 1.0):  # deliberately not sorted
        fresh = _comparison(verts_a, verts_b)
        for got, want in zip(
            swept.adjacent_vertex_indices(1, 2, threshold),
            fresh.adjacent_vertex_indices(1, 2, threshold),
        ):
            np.testing.assert_array_equal(got, want)


def test_threshold_sweep_issues_one_query_per_direction(partially_overlapping_clouds):
    verts_a, verts_b = partially_overlapping_clouds
    thresholds = [0.5, 1.0, 2.5, 5.0]
    comparison = _comparison(verts_a, verts_b, run_conf=RunConfig(thresholds, [200]))

    calls = {"a_into_b": 0, "b_into_a": 0}
    tree_b, tree_a = comparison.meshtrees2[2], comparison.meshtrees1[1]
    real_query_b, real_query_a = tree_b.query, tree_a.query

    def counting_query_b(*args, **kwargs):
        calls["a_into_b"] += 1
        return real_query_b(*args, **kwargs)

    def counting_query_a(*args, **kwargs):
        calls["b_into_a"] += 1
        return real_query_a(*args, **kwargs)

    tree_b.query, tree_a.query = counting_query_b, counting_query_a
    for threshold in thresholds:
        comparison.adjacent_vertex_indices(1, 2, threshold)

    assert calls == {"a_into_b": 1, "b_into_a": 1}


def test_query_is_cropped_to_partner_bounding_box(partially_overlapping_clouds):
    verts_a, verts_b = partially_overlapping_clouds
    comparison = _comparison(verts_a, verts_b)
    sizes: list[int] = []
    tree_b = comparison.meshtrees2[2]
    real_query = tree_b.query

    def recording_query(points, *args, **kwargs):
        sizes.append(len(points))
        return real_query(points, *args, **kwargs)

    tree_b.query = recording_query
    comparison.adjacent_vertex_indices(1, 2, 1.0)

    assert 0 < sizes[0] < len(verts_a)


def test_cache_is_dropped_when_meshes_are_replaced():
    verts_a = np.array([[0.0, 0.0, 0.0]])
    verts_b = np.array([[0.5, 0.0, 0.0]])
    comparison = _comparison(verts_a, verts_b)
    assert comparison.adjacent_vertex_indices(1, 2, 1.0)[0].size == 1

    comparison._convertNlToArray("b", {2: _mesh([[50.0, 0.0, 0.0]])})
    comparison.meshtrees2 = {
        2: type(comparison.meshtrees2[2])(comparison.mesh_verts2[2])
    }
    comparison.meshbounds2 = {
        2: (comparison.mesh_verts2[2].min(axis=0), comparison.mesh_verts2[2].max(axis=0))
    }

    assert comparison.adjacent_vertex_indices(1, 2, 1.0)[0].size == 0


def _reference_span_area(verts, idx, base_res, k_ring=6, weighted=True):
    """Direct (uncached) re-implementation of the vertex-span area estimate."""
    from scipy.spatial import KDTree

    tree = KDTree(verts)
    mask = np.zeros(len(verts), dtype=bool)
    mask[idx] = True
    selected = np.flatnonzero(mask)
    dists, nbrs = tree.query(verts[selected], k=min(k_ring + 1, len(verts)))
    edge = dists[:, 1:].mean(axis=1)
    areas = (np.sqrt(3.0) / 2.0) * edge**2
    if weighted:
        areas = areas * mask[nbrs[:, 1:]].mean(axis=1)
    return areas.sum() * base_res**2


def test_vertex_span_area_cache_matches_reference_across_selections():
    rng = np.random.default_rng(3)
    verts_a = rng.uniform(0, 10, size=(200, 3))
    verts_b = rng.uniform(0, 10, size=(180, 3))
    comparison = _comparison(verts_a, verts_b)

    # Overlapping, growing selections mimic a threshold sweep reusing the table.
    for count in (10, 40, 120, 40):
        idx_a = np.arange(count)
        idx_b = np.arange(0, 2 * count, 2) % len(verts_b)
        got_a, got_b = comparison.vertex_span_surface_area(1, 2, idx_a, idx_b)
        np.testing.assert_allclose(got_a, _reference_span_area(verts_a, idx_a, 1.0))
        np.testing.assert_allclose(got_b, _reference_span_area(verts_b, idx_b, 1.0))


def test_neuprint_mode_populates_both_vertex_maps():
    verts = np.zeros((3, 3))
    comparison = _comparison(verts, verts + 1.0)

    assert set(comparison.mesh_verts1) == {1}
    assert set(comparison.mesh_verts2) == {2}
    assert set(comparison.meshtrees1) == {1}
    assert set(comparison.meshtrees2) == {2}


def test_neuprint_mode_requires_second_set_unless_same_type():
    with pytest.raises(ValueError, match="neulist_b"):
        NeuronComp(neuprint_use=True, neulist_a={1: _mesh(np.zeros((2, 3)))})
    same = NeuronComp(
        neuprint_use=True,
        neulist_a={1: _mesh(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))},
        same_type=True,
    )
    assert same.mesh_verts2 is not None


def test_compare_pair_reports_body_ids_and_requested_criteria(
    partially_overlapping_clouds,
):
    verts_a, verts_b = partially_overlapping_clouds
    comparison = _comparison(verts_a, verts_b)

    result = comparison.compare_pair_in_memory(
        1,
        2,
        threshold_nm=2.5,
        voxel_size_nm=2.0,
        analysis_criteria=["shared_voxel_score", "min_vertex_span_area"],
    )

    assert (result["body_id_a"], result["body_id_b"]) == (1, 2)
    assert result["threshold_nm"] == 2.5 and result["voxel_size_nm"] == 2.0
    assert result["total_contact_score"] >= 0
    assert result["min_area"] >= 0
    assert "min_area_frac" not in result


def test_compare_pair_requires_criteria():
    comparison = _comparison(np.zeros((2, 3)), np.ones((2, 3)))
    with pytest.raises(ValueError, match="analysis criteria"):
        comparison.compare_pair_in_memory(1, 2, 1.0, 1.0, [])


def test_mesh_object_criteria_rejected_without_mesh_objects(tmp_path):
    (tmp_path / "1.obj").write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8"
    )
    comparison = NeuronComp(
        meshdir1=tmp_path, meshdir2=tmp_path, same_type=True, base_res=1.0
    )
    assert set(comparison.mesh_verts1) == {1}
    with pytest.raises(ValueError, match="mesh objects"):
        comparison.get_meshneuron(1)
