"""Offline checks for the opt-in MeshNeuron bridge."""

import sys
from pathlib import Path

import navis
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mainprocessing.contact.neuron_comp import NeuronComp
from preprocessing.mesh_io import (
    get_all_mesh_paths,
    load_mesh_neuron,
    load_obj_mesh,
    preload_mesh_neurons,
    preload_meshes,
)


@pytest.fixture
def mesh_dirs(tmp_path: Path) -> tuple[Path, Path]:
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    # A has duplicate and unused vertices. B is exactly 4 nm away at scale 8.
    (a / "1.obj").write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 100 100 100\nv 0 0 0\n"
        "f 1 2 3\n", encoding="utf-8",
    )
    (b / "2.obj").write_text(
        "v 0 0 0.5\nv 1 0 0.5\nv 0 1 0.5\nf 1 2 3\n",
        encoding="utf-8",
    )
    return a, b


def test_loader_preserves_index_space_and_analysis_dtype(mesh_dirs):
    paths = get_all_mesh_paths(mesh_dirs[0])
    mesh = load_mesh_neuron(paths[1], 1)
    vertices, faces = load_obj_mesh(paths[1])
    np.testing.assert_array_equal(mesh.vertices, vertices.astype(np.float64))
    np.testing.assert_array_equal(mesh.faces, faces)
    np.testing.assert_array_equal(mesh.vertices, preload_meshes(paths)[1])
    assert mesh.vertices.dtype == np.float64
    assert len(mesh.vertices) == 5
    assert mesh.id == 1 and mesh.name == "1"
    np.testing.assert_array_equal(mesh.units_xyz.to("nm").magnitude, [8, 8, 8])


def test_loader_retains_polygon_triangulation_and_negative_indices(tmp_path):
    path = tmp_path / "7.obj"
    path.write_text(
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf -4 -3 -2 -1\n",
        encoding="utf-8",
    )
    mesh = load_mesh_neuron(path, 7, 2.0)
    np.testing.assert_array_equal(mesh.faces, [[0, 1, 2], [0, 2, 3]])
    assert mesh.units.to("nm").magnitude == 2.0


def test_loader_preserves_noninteger_scale_precision(mesh_dirs):
    scale = 8.1234567890123
    mesh = load_mesh_neuron(mesh_dirs[0] / "1.obj", 1, scale)
    assert mesh.units.to("nm").magnitude == scale
    NeuronComp.from_neurons({1: mesh}, base_res=scale)


@pytest.mark.parametrize("threshold_nm", [0.0, 3.999, 4.0, 4.001, 8.0])
@pytest.mark.parametrize("voxel_nm", [8.0, 16.0])
def test_synthetic_equivalence(mesh_dirs, threshold_nm, voxel_nm):
    a, b = mesh_dirs
    old = NeuronComp(a, b)
    meshes_a = preload_mesh_neurons(get_all_mesh_paths(a))
    meshes_b = preload_mesh_neurons(get_all_mesh_paths(b))
    bridge = NeuronComp.from_neurons(meshes_a, meshes_b)
    threshold_native = threshold_nm / 8
    indices = bridge.adjacent_vertex_indices(1, 2, threshold_native)
    for expected, actual in zip(
        old.adjacent_vertex_indices(1, 2, threshold_native), indices
    ):
        np.testing.assert_array_equal(expected, actual)
    assert old.compare_pair_in_memory(1, 2, threshold_native, voxel_nm) == (
        bridge.compare_pair_in_memory(1, 2, threshold_native, voxel_nm)
    )
    if threshold_nm <= 4:
        assert len(indices[0]) == len(indices[1]) == 0
    else:
        assert (len(indices[0]), len(indices[1])) == (4, 3)


@pytest.mark.parametrize("explicit_second", [False, True])
def test_same_registry_shares_caches_and_borrows_geometry(mesh_dirs, explicit_second):
    meshes = preload_mesh_neurons(get_all_mesh_paths(mesh_dirs[0]))
    comp = NeuronComp.from_neurons(meshes, meshes if explicit_second else None)
    assert comp.neurons1 is comp.neurons2
    assert comp.neurons1 is not meshes  # Registry snapshot, not a geometry copy.
    assert comp.neurons1[1] is meshes[1]
    assert comp.mesh_verts1[1] is meshes[1].vertices
    for name in ("meshpaths", "mesh_verts", "meshbounds", "meshtrees"):
        assert getattr(comp, name + "1") is getattr(comp, name + "2")
    meshes.clear()
    assert 1 in comp.neurons1


def test_bounds_ignore_connectors_and_custom_face_metric_works(mesh_dirs):
    meshes = preload_mesh_neurons(get_all_mesh_paths(mesh_dirs[0]))
    mesh = meshes[1]
    mesh.connectors = pd.DataFrame({"x": [1000.0], "y": [1000.0], "z": [1000.0]})
    comp = NeuronComp.from_neurons(meshes)
    np.testing.assert_array_equal(comp.meshbounds1[1][1], [100, 100, 100])
    indices = np.array([0, 1, 2])
    selected = np.zeros(len(mesh.vertices), dtype=bool)
    selected[indices] = True
    mask = selected[mesh.faces].all(axis=1)
    custom_area = mesh.trimesh.area_faces[mask].sum() * comp.base_res**2
    assert custom_area == comp.triangle_patch_area_nm2(
        mesh.vertices, mesh.faces, indices
    )
    assert custom_area == 32.0
    assert navis.NeuronList(list(comp.neurons1.values())).idx[1].id == 1


@pytest.mark.parametrize("scale", [0, -1, np.nan, np.inf])
def test_invalid_scale_rejected(mesh_dirs, scale):
    mesh = load_mesh_neuron(mesh_dirs[0] / "1.obj", 1)
    with pytest.raises(ValueError, match="finite and positive"):
        NeuronComp.from_neurons({1: mesh}, base_res=scale)
    with pytest.raises(ValueError, match="finite and positive"):
        load_mesh_neuron(mesh_dirs[0] / "1.obj", 1, scale)


@pytest.mark.parametrize("scale", [True, "8"])
def test_non_numeric_scale_rejected(mesh_dirs, scale):
    with pytest.raises(TypeError, match="real number"):
        load_mesh_neuron(mesh_dirs[0] / "1.obj", 1, scale)
    with pytest.raises(TypeError, match="real number"):
        NeuronComp.from_neurons({}, base_res=scale)


def test_missing_unknown_mismatched_and_anisotropic_units_rejected(mesh_dirs):
    mesh = load_mesh_neuron(mesh_dirs[0] / "1.obj", 1)
    for units in (None, "8 seconds", "1 nm", ["4 nm", "4 nm", "40 nm"]):
        mesh.units = units
        with pytest.raises(ValueError, match="units|isotropic"):
            NeuronComp.from_neurons({1: mesh})


def test_explicit_conversion_requires_new_scale_and_rebuilt_cache(mesh_dirs):
    mesh = load_mesh_neuron(mesh_dirs[0] / "1.obj", 1)
    native = NeuronComp.from_neurons({1: mesh})
    converted = mesh.convert_units("nm")
    with pytest.raises(ValueError, match="isotropic"):
        NeuronComp.from_neurons({1: converted})
    physical = NeuronComp.from_neurons({1: converted}, base_res=1.0)
    np.testing.assert_array_equal(physical.mesh_verts1[1], native.mesh_verts1[1] * 8)
    assert physical.meshtrees1[1] is not native.meshtrees1[1]


def test_bad_ids_and_empty_cohorts_rejected(mesh_dirs):
    path = mesh_dirs[0] / "1.obj"
    mesh = load_mesh_neuron(path, 1)
    for bad_id in ("1", True, 1.5):
        with pytest.raises(TypeError):
            load_mesh_neuron(path, bad_id)
        with pytest.raises(TypeError):
            NeuronComp.from_neurons({bad_id: mesh})
    with pytest.raises(ValueError, match="match integer"):
        NeuronComp.from_neurons({2: mesh})
    with pytest.raises(ValueError, match="nonempty"):
        NeuronComp.from_neurons({})
    with pytest.raises(ValueError, match="nonempty"):
        NeuronComp.from_neurons({1: mesh}, {})
    with pytest.raises(ValueError, match="nonempty"):
        preload_mesh_neurons({})
    with pytest.raises(TypeError, match="mappings"):
        NeuronComp.from_neurons([mesh])
    with pytest.raises(TypeError, match="MeshNeuron"):
        NeuronComp.from_neurons({1: object()})


def test_nonfinite_and_invalid_faces_rejected(mesh_dirs):
    mesh = load_mesh_neuron(mesh_dirs[0] / "1.obj", 1)
    mesh.vertices[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        NeuronComp.from_neurons({1: mesh})
    mesh.vertices[0, 0] = 0
    mesh.faces[0, 0] = len(mesh.vertices)
    with pytest.raises(ValueError, match="out-of-range"):
        NeuronComp.from_neurons({1: mesh})


def test_vertex_only_obj_and_loader_errors(tmp_path):
    path = tmp_path / "1.obj"
    path.write_text("v 0 0 0\n", encoding="utf-8")
    mesh = load_mesh_neuron(path, 1)
    assert mesh.faces.shape == (0, 3)
    NeuronComp.from_neurons({1: mesh})
    path.write_text("v nan 0 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        load_mesh_neuron(path, 1)
    with pytest.raises(FileNotFoundError):
        load_mesh_neuron(tmp_path / "missing.obj", 2)


def test_bundled_mesh_equivalence():
    a = PROJECT_ROOT / "tests/meshes/Dm4_meshes"
    b = PROJECT_ROOT / "tests/meshes/L3_meshes"
    old = NeuronComp(a, b)
    meshes_a = preload_mesh_neurons(get_all_mesh_paths(a))
    meshes_b = preload_mesh_neurons(get_all_mesh_paths(b))
    bridge = NeuronComp.from_neurons(meshes_a, meshes_b)
    assert old.neurons1 is None and old.neurons2 is None
    assert bridge.meshpaths1 == bridge.meshpaths2 == {}
    for threshold_nm in (25, 50, 100):
        threshold_native = threshold_nm / 8
        for expected, actual in zip(
            old.adjacent_vertex_indices(61997, 117461, threshold_native),
            bridge.adjacent_vertex_indices(61997, 117461, threshold_native),
        ):
            np.testing.assert_array_equal(expected, actual)
        for voxel_nm in (200, 400):
            assert old.compare_pair_in_memory(
                61997, 117461, threshold_native, voxel_nm
            ) == bridge.compare_pair_in_memory(
                61997, 117461, threshold_native, voxel_nm
            )
