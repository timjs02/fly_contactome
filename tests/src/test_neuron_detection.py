import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SRC_DIRECTORY = REPOSITORY_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

import navis.interfaces.neuprint as neu
from navis.interfaces.neuprint import Client
from mainprocessing.anatomy.detection import NeuronDetection
from mainprocessing.contact.neuron_comp import NeuronComp
from preprocessing import neuprint_io as preproc


def _mesh(body_id: int, z: float):
    vertices = np.array(
        [
            [0.0, 0.0, z],
            [2.0, 0.0, z],
            [0.0, 2.0, z],
        ]
    )
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    return NeuronComp.wrap_mesh_as_neuron(body_id, vertices, faces)


class _Client(Client):
    def __init__(self) -> None:
        pass

    @property
    def all_rois(self) -> list[str]:
        return ["ROI(A)", "ROI(B)"]

    def fetch_custom(
        self,
        cypher: str,
        dataset: str = "",
        format: str = "pandas",
        use_arrow: bool = False,
    ) -> pd.DataFrame:
        assert "n.bodyId = 1" in cypher
        return pd.DataFrame(
            {"neuron": [{"ROI(A)": False, "ROI(B)": True}]}
        )


def _configure_online_mocks(monkeypatch, candidate_ids, meshes):
    captured = {}

    def fetch_neurons(*, criteria, client, omit_rois, returned_columns):
        captured["criteria"] = criteria
        assert client is not None
        assert omit_rois is True
        assert returned_columns == ["bodyId"]
        return pd.DataFrame({"bodyId": candidate_ids})

    def fetch_meshes(client, body_ids, *, lod, with_synapses):
        captured.setdefault("body_id_batches", []).append(body_ids)
        assert client is not None
        assert lod == 0
        assert with_synapses is False
        return SimpleNamespace(neurons=meshes)

    monkeypatch.setattr(neu, "fetch_neurons", fetch_neurons)
    monkeypatch.setattr(preproc, "fetch_mesh_via_neuprint", fetch_meshes)
    return captured


def test_find_nearby_neurons_queries_roi_union_and_ranks_exact_distance(monkeypatch):
    source = _mesh(1, 0.0)
    farther = _mesh(2, 0.5)
    closer = _mesh(3, 0.25)
    captured = _configure_online_mocks(
        monkeypatch,
        [1, 2, 3, 2],
        [source, farther, closer],
    )

    results = NeuronDetection(_Client(), base_res=2.0).find_nearby_neurons(1)

    assert set(captured["criteria"].rois) == {"ROI(B)"}
    assert captured["criteria"].roi_req == "any"
    assert captured["body_id_batches"] == [[1], [2, 3]]
    assert results["bodyId"].tolist() == [3, 2]
    assert results["distance_nm"].tolist() == pytest.approx([0.5, 1.0])


def test_find_nearby_neurons_applies_inclusive_optional_cutoff(monkeypatch):
    source = _mesh(1, 0.0)
    at_cutoff = _mesh(2, 0.25)
    beyond_cutoff = _mesh(3, 0.5)
    _configure_online_mocks(
        monkeypatch,
        [2, 3],
        [source, at_cutoff, beyond_cutoff],
    )

    results = NeuronDetection(_Client(), base_res=2.0).find_nearby_neurons(
        1,
        threshold_nm=0.5,
    )

    assert results["bodyId"].tolist() == [2]
    assert results["distance_nm"].tolist() == pytest.approx([0.5])


def test_find_nearby_neurons_reports_zero_for_intersecting_surfaces(monkeypatch):
    source = _mesh(1, 0.0)
    intersecting = _mesh(2, 0.0)
    _configure_online_mocks(monkeypatch, [2], [source, intersecting])

    results = NeuronDetection(_Client()).find_nearby_neurons(1)

    assert results["bodyId"].tolist() == [2]
    assert results["distance_nm"].tolist() == pytest.approx([0.0])


def test_find_nearby_neurons_returns_typed_empty_result_without_candidates(
    monkeypatch,
):
    _configure_online_mocks(monkeypatch, [1], [])

    results = NeuronDetection(_Client()).find_nearby_neurons(1)

    assert results.empty
    assert results.dtypes.to_dict() == {
        "bodyId": np.dtype("int64"),
        "distance_nm": np.dtype("float64"),
    }


@pytest.mark.parametrize("threshold_nm", [-1.0, np.inf, np.nan, True])
def test_find_nearby_neurons_rejects_invalid_threshold(threshold_nm):
    detection = NeuronDetection(_Client())

    with pytest.raises((TypeError, ValueError), match="threshold_nm"):
        detection.find_nearby_neurons(1, threshold_nm=threshold_nm)


def test_find_nearby_neurons_rejects_non_integer_body_id():
    detection = NeuronDetection(_Client())

    with pytest.raises(TypeError, match="bodyId"):
        detection.find_nearby_neurons(1.5)  # type: ignore[arg-type]


def test_preproc_mesh_fetcher_can_skip_synapses(monkeypatch):
    expected_meshes = object()
    captured = {}

    def fetch_mesh_neuron(
        body_ids,
        *,
        client,
        lod,
        with_synapses,
        missing_mesh,
        max_threads,
        parallel,
    ):
        captured.update(
            body_ids=body_ids,
            client=client,
            lod=lod,
            with_synapses=with_synapses,
            missing_mesh=missing_mesh,
            max_threads=max_threads,
            parallel=parallel,
        )
        return expected_meshes

    monkeypatch.setattr(preproc, "fetch_mesh_neuron", fetch_mesh_neuron)
    client = _Client()

    result = preproc.fetch_mesh_via_neuprint(
        client,
        [42],
        lod=1,
        with_synapses=False,
    )

    assert result is expected_meshes
    assert captured["body_ids"] == [42]
    assert captured["client"] is client
    assert captured["lod"] == 1
    assert captured["with_synapses"] is False
    assert captured["missing_mesh"] == "raise"
    assert captured["parallel"] is True
