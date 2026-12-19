import sys
import warnings
from pathlib import Path

import navis
import numpy as np
import pytest
import trimesh

CONTACTOME_DIR = Path(__file__).resolve().parents[1]
if str(CONTACTOME_DIR) not in sys.path:
    sys.path.insert(0, str(CONTACTOME_DIR))

import preprocessing.mesh_repair as mesh_repair
from preprocessing.mesh_repair import navis_fix_mesh_dict


def _disconnected_mesh_neuron() -> navis.MeshNeuron:
    vertices = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [10.0, 0.0, 0.0],
        [11.0, 0.0, 0.0],
        [10.0, 1.0, 0.0],
    ])
    faces = np.array([
        [0, 1, 2],
        [1, 2, 3],
        [4, 5, 6],
    ])
    return navis.MeshNeuron(trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        process=False,
    ))


def test_navis_fix_mesh_dict_removes_small_fragment_by_vertex_count():
    mesh = _disconnected_mesh_neuron()

    fixed = navis_fix_mesh_dict(
        {123: mesh},
        {"fill_holes": False, "remove_fragments": 3, "inplace": False},
    )[123]

    assert fixed is not mesh
    assert len(fixed.vertices) == 4
    assert len(mesh.vertices) == 7


def test_navis_fix_mesh_dict_inplace_updates_fragment_removed_mesh():
    mesh = _disconnected_mesh_neuron()

    fixed = navis_fix_mesh_dict(
        {123: mesh},
        {"fill_holes": False, "remove_fragments": 3, "inplace": True},
    )[123]

    assert fixed is mesh
    assert len(mesh.vertices) == 4


def test_navis_fix_mesh_dict_can_return_original_snapshot_for_inplace_fixes():
    mesh = _disconnected_mesh_neuron()

    originals, fixed = navis_fix_mesh_dict(
        {123: mesh},
        {"fill_holes": False, "remove_fragments": 3, "inplace": True},
        return_originals=True,
    )

    assert originals[123] is not mesh
    assert len(originals[123].vertices) == 7
    assert fixed[123] is mesh
    assert len(fixed[123].vertices) == 4


def test_navis_fix_mesh_dict_handles_zero_volume_closed_components():
    faces = np.array([
        [0, 2, 1],
        [0, 1, 3],
        [1, 2, 3],
        [2, 0, 3],
    ])
    vertices = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [10.0, 0.0, 0.0],
        [11.0, 0.0, 0.0],
        [10.0, 1.0, 0.0],
        [11.0, 1.0, 0.0],
    ])
    mesh = navis.MeshNeuron(
        trimesh.Trimesh(
            vertices=vertices,
            faces=np.vstack((faces, faces + 4)),
            process=False,
        )
    )

    fixed = navis_fix_mesh_dict(
        {123: mesh},
        {"fill_holes": False, "remove_fragments": False, "inplace": False},
    )[123]

    assert len(fixed.faces) == 8
    assert np.isfinite(fixed.trimesh.area)


def test_navis_fix_mesh_dict_does_not_suppress_runtime_warnings(
    monkeypatch: pytest.MonkeyPatch,
):
    mesh = _disconnected_mesh_neuron()

    def fake_fix_mesh_neuron(
        mesh: navis.MeshNeuron,
        fill_holes: bool = False,
        remove_fragments: int | None = 5,
    ) -> navis.MeshNeuron:
        warnings.warn("zero-volume geometry", RuntimeWarning)
        return mesh

    monkeypatch.setattr(mesh_repair, "fix_mesh_neuron", fake_fix_mesh_neuron)

    with pytest.warns(RuntimeWarning, match="zero-volume geometry"):
        fixed = navis_fix_mesh_dict(
            {101: mesh},
            {"fill_holes": False, "remove_fragments": False, "inplace": True},
        )

    assert fixed[101] is mesh


def test_navis_fix_mesh_dict_raises_for_failed_body_and_preserves_cause(
    monkeypatch: pytest.MonkeyPatch,
):
    successful_mesh = _disconnected_mesh_neuron()
    error_mesh = _disconnected_mesh_neuron()
    later_mesh = _disconnected_mesh_neuron()
    processed: list[navis.MeshNeuron] = []

    def fake_fix_mesh_neuron(
        mesh: navis.MeshNeuron,
        fill_holes: bool = False,
        remove_fragments: int | None = 5,
    ) -> navis.MeshNeuron:
        processed.append(mesh)
        if mesh is error_mesh:
            raise ValueError("invalid mesh")
        return mesh

    monkeypatch.setattr(mesh_repair, "fix_mesh_neuron", fake_fix_mesh_neuron)

    with pytest.raises(RuntimeError, match="body ID 202") as exc_info:
        navis_fix_mesh_dict(
            {101: successful_mesh, 202: error_mesh, 303: later_mesh},
            {"fill_holes": False, "remove_fragments": False, "inplace": True},
        )

    assert isinstance(exc_info.value.__cause__, ValueError)
    assert processed == [successful_mesh, error_mesh]
