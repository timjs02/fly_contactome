import sys
from pathlib import Path

import navis
import numpy as np
import trimesh

CONTACTOME_DIR = Path(__file__).resolve().parents[1]
if str(CONTACTOME_DIR) not in sys.path:
    sys.path.insert(0, str(CONTACTOME_DIR))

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
