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

import preproc
from preproc import navis_fix_mesh_dict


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


def test_navis_fix_mesh_dict_aggregates_runtime_warnings_and_exceptions(
    monkeypatch: pytest.MonkeyPatch,
):
    warning_mesh = _disconnected_mesh_neuron()
    error_mesh = _disconnected_mesh_neuron()
    successful_mesh = _disconnected_mesh_neuron()
    processed: list[navis.MeshNeuron] = []

    def fake_fix_mesh_neuron(
        mesh: navis.MeshNeuron,
        fill_holes: bool = False,
    ) -> navis.MeshNeuron:
        processed.append(mesh)
        if mesh is warning_mesh:
            warnings.warn("zero-volume geometry", RuntimeWarning)
        elif mesh is error_mesh:
            raise ValueError("invalid mesh")
        return mesh

    monkeypatch.setattr(preproc, "fix_mesh_neuron", fake_fix_mesh_neuron)

    with pytest.raises(RuntimeError) as exc_info:
        navis_fix_mesh_dict(
            {101: warning_mesh, 202: error_mesh, 303: successful_mesh},
            {"fill_holes": False, "remove_fragments": False, "inplace": True},
        )

    message = str(exc_info.value)
    assert "body ID 101" in message
    assert "RuntimeWarning: zero-volume geometry" in message
    assert "body ID 202" in message
    assert "ValueError: invalid mesh" in message
    assert processed == [warning_mesh, error_mesh, successful_mesh]
