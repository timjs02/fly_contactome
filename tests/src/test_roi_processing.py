import sys
from pathlib import Path
from types import SimpleNamespace

import navis
import numpy as np
import pytest
import trimesh

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIRECTORY = PROJECT_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from mainprocessing.anatomy import roi as roi_module
from mainprocessing.anatomy.roi import (
    ConcaveHullCandidate,
    ConcaveHullFit,
    NeuronProcessing,
    ROIHullResult,
)


def _make_fit(accepted: bool = True) -> ConcaveHullFit:
    mesh = trimesh.creation.box()
    candidate = ConcaveHullCandidate(
        alpha_native_units=1.0,
        component_count=1,
        watertight=True,
        winding_consistent=True,
        volume_valid=True,
        sampled_surface_coverage=1.0 if accepted else 0.9994,
        volume_native_units3=float(mesh.volume),
        accepted=accepted,
    )
    return ConcaveHullFit(
        mesh=mesh,
        accepted=accepted,
        selected=candidate,
        candidates=(candidate,),
        coverage_tolerance=0.01,
        input_point_count=len(mesh.vertices),
        coverage_point_count=len(mesh.vertices),
    )


def _make_roi_result(accepted: bool = True) -> ROIHullResult:
    mesh = trimesh.creation.box()
    source_volume = navis.Volume(
        vertices=mesh.vertices,
        faces=mesh.faces,
        name="ME_R_layer_01",
        units="8 nm",
    )
    return ROIHullResult(
        roi_name="ME_R_layer_01",
        source_volume=source_volume,
        source_mesh=mesh,
        units="8 nanometer",
        fit=_make_fit(accepted),
    )


def _make_neuron() -> navis.MeshNeuron:
    mesh = trimesh.creation.box()
    return navis.MeshNeuron(
        (mesh.vertices, mesh.faces.astype(np.int32)),
        id=123,
        name="test-neuron",
        units="8 nm",
        process=False,
    )


def test_select_roi_supports_all_names_and_numbered_prompt() -> None:
    processing = NeuronProcessing(
        client=SimpleNamespace(
            all_rois=["ME_R_layer_02", "ME_L_layer_10", "ME_R_layer_10"]
        )
    )

    assert processing.get_available_rois() == [
        "ME_L_layer_10",
        "ME_R_layer_02",
        "ME_R_layer_10",
    ]
    assert processing.select_roi("ME_L_layer_10") == "ME_L_layer_10"
    responses = iter(("layer_10", "2"))
    assert (
        processing.select_roi(input_fn=lambda _: next(responses))
        == "ME_R_layer_10"
    )


def test_select_roi_refinement_narrows_the_next_search() -> None:
    processing = NeuronProcessing(
        client=SimpleNamespace(
            all_rois=[
                "ME_L_layer_10",
                "ME_R_layer_10",
                "ME_R_layer_11",
                "ME_L_11_neuropil",
            ]
        )
    )
    responses = iter(("layer", "ME_R", "11"))
    prompts: list[str] = []

    def input_fn(prompt: str) -> str:
        prompts.append(prompt)
        return next(responses)

    assert processing.select_roi(input_fn=input_fn) == "ME_R_layer_11"
    assert "(2 ROIs available)" in prompts[-1]


def test_build_roi_hull_fetches_selected_roi_and_calls_open3d(monkeypatch) -> None:
    client = SimpleNamespace(all_rois=["ME_L_layer_10"])
    processing = NeuronProcessing(client=client)
    source_mesh = trimesh.creation.box()
    source_volume = SimpleNamespace(
        vertices=source_mesh.vertices,
        faces=source_mesh.faces,
        units="8 nm",
    )
    expected_fit = _make_fit()
    fetched = {}
    fitted = {}

    def fetch_roi(roi_name, *, client):
        fetched.update(roi_name=roi_name, client=client)
        return source_volume

    def fit_hull(mesh, **kwargs):
        fitted.update(mesh=mesh, kwargs=kwargs)
        return expected_fit

    monkeypatch.setattr(roi_module.neu, "fetch_roi", fetch_roi)
    monkeypatch.setattr(roi_module, "fit_open3d_concave_hull", fit_hull)

    result = processing.build_roi_hull(
        "ME_L_layer_10",
        n_surface_samples=100,
        max_input_points=200,
    )

    assert result.roi_name == "ME_L_layer_10"
    assert result.source_volume is source_volume
    assert result.fit is expected_fit
    assert fetched == {"roi_name": "ME_L_layer_10", "client": client}
    assert fitted["kwargs"] == {
        "n_surface_samples": 100,
        "max_input_points": 200,
        "alpha_fractions": roi_module.DEFAULT_ALPHA_FRACTIONS,
        "random_seed": 0,
    }


def test_clip_neuron_to_roi_uses_validated_hull_without_mutation() -> None:
    processing = NeuronProcessing()
    roi_result = _make_roi_result()
    neuron = _make_neuron()
    source_vertices = neuron.vertices.copy()

    result = processing.clip_neuron_to_roi(neuron, roi_result)

    assert result is not neuron
    assert result.id == neuron.id
    assert len(result.vertices) == len(neuron.vertices)
    assert len(result.faces) == len(neuron.faces)
    np.testing.assert_array_equal(neuron.vertices, source_vertices)


def test_clip_neuron_to_roi_rejects_unverified_hull() -> None:
    with pytest.raises(ValueError, match="failed validation"):
        NeuronProcessing().clip_neuron_to_roi(
            _make_neuron(),
            _make_roi_result(accepted=False),
        )


def test_intersect_neuron_with_roi_uses_available_boolean_backend(monkeypatch) -> None:
    processing = NeuronProcessing()
    roi_result = _make_roi_result()
    neuron = _make_neuron()
    calls = {}
    expected_mesh = trimesh.creation.box()

    def intersection(meshes, *, engine, check_volume):
        calls.update(meshes=meshes, engine=engine, check_volume=check_volume)
        return expected_mesh

    monkeypatch.setattr(trimesh.boolean, "engines_available", {"manifold"})
    monkeypatch.setattr(trimesh.boolean, "intersection", intersection)

    result = processing.intersect_neuron_with_roi(neuron, roi_result)

    assert isinstance(result, navis.MeshNeuron)
    assert result.id == neuron.id
    assert result.name == "test-neuron_in_ME_R_layer_01"
    assert calls["engine"] == "manifold"
    assert calls["check_volume"] is True
    assert len(calls["meshes"]) == 2


def test_intersect_neuron_with_roi_returns_empty_mesh_for_no_overlap(monkeypatch) -> None:
    processing = NeuronProcessing()
    monkeypatch.setattr(trimesh.boolean, "engines_available", {"manifold"})
    monkeypatch.setattr(trimesh.boolean, "intersection", lambda *args, **kwargs: None)

    result = processing.intersect_neuron_with_roi(
        _make_neuron(),
        _make_roi_result(),
    )

    assert len(result.vertices) == 0
    assert len(result.faces) == 0
