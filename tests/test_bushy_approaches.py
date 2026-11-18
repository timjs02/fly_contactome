from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import navis
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from mainproc import bushesamongtrees


def test_geodesic_approach_returns_filtered_nodes_and_diagnostics(
    monkeypatch,
) -> None:
    neuron = SimpleNamespace(
        nodes=pd.DataFrame(
            {
                "node_id": [1, 2, 3],
                "x": [0.0, 1.0, 2.0],
                "y": [0.0, 0.0, 0.0],
                "z": [0.0, 0.0, 0.0],
            }
        ),
        segments=[[1, 2, 3]],
    )
    distances = pd.DataFrame(
        [[0.0, 1.0], [1.0, 0.0]],
        index=[1, 3],
        columns=[1, 3],
    )
    monkeypatch.setattr(navis, "geodesic_matrix", lambda *args, **kwargs: distances)
    monkeypatch.setattr(
        navis,
        "subset_neuron",
        lambda source, node_ids: list(node_ids),
    )

    geo_dists, tuft_node_ids, tufts_only = (
        bushesamongtrees.isolate_by_geodesic(
            neuron,
            np.array([1, 3]),
            voxel_size_nm=1.0,
            cable_distance_nm=1.0,
            max_unbranched_length_nm=1.5,
        )
    )

    assert geo_dists is distances
    assert set(tuft_node_ids) == {1, 3}
    assert set(tufts_only) == {1, 3}


def test_density_approach_returns_local_counts_and_selected_nodes(monkeypatch) -> None:
    neuron = SimpleNamespace(
        nodes=pd.DataFrame(
            {
                "node_id": [1, 2, 3],
                "x": [0.0, 0.5, 1.0],
                "y": [0.0, 0.0, 0.0],
                "z": [0.0, 0.0, 0.0],
                "type": ["branch", "slab", "branch"],
            }
        )
    )
    monkeypatch.setattr(
        navis,
        "subset_neuron",
        lambda source, node_ids: list(node_ids),
    )

    tufts_only, tuft_node_ids, node_counts, branch_counts = (
        bushesamongtrees.isolate_by_spatial_density(
            neuron,
            voxel_size_nm=1.0,
            sphere_radius_nm=1.0,
            min_nodes_in_sphere=2,
            min_branches_in_sphere=1,
        )
    )

    assert set(tuft_node_ids) == {1, 2, 3}
    assert set(tufts_only) == {1, 2, 3}
    np.testing.assert_array_equal(node_counts, [3, 3, 3])
    np.testing.assert_array_equal(branch_counts, [2, 2, 2])


def test_depth_approach_filters_noise_and_snaps_retained_connectors() -> None:
    neuron = SimpleNamespace(
        nodes=pd.DataFrame(
            {
                "node_id": [10, 11, 12, 13, 14, 15],
                "x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                "y": [0.0] * 6,
                "z": [0.0] * 6,
            }
        )
    )
    key = (1, 2, "R")
    spline = np.array([[float(x), 0.0, 0.0] for x in range(6)])
    synapses = pd.DataFrame(
        {
            "hex1": [1, 1, 1, 1],
            "hex2": [2, 2, 2, 2],
            "hemi": ["R", "R", "R", "R"],
            "x": [0.1, 0.2, 0.3, 5.0],
            "y": [0.0] * 4,
            "z": [0.0] * 4,
        }
    )

    connectors = bushesamongtrees.cluster_connectors_by_depth(
        neuron,
        synapses,
        {key: spline},
        [key],
        voxel_size_nm=1.0,
        eps_nm=1.0,
        min_samples=3,
    )

    assert len(connectors) == 3
    assert set(connectors["node_id"]) == {10}
    assert len(neuron.connectors) == 3


def test_spline_cylinder_approach_returns_nodes_inside_column_tubes(
    monkeypatch,
) -> None:
    neuron = SimpleNamespace(
        nodes=pd.DataFrame(
            {
                "node_id": [10, 11, 12],
                "x": [0.0, 10.0, 100.0],
                "y": [0.0, 0.0, 0.0],
                "z": [0.0, 0.0, 0.0],
            }
        )
    )
    first_key = (1, 2, "R")
    second_key = (1, 3, "R")
    spline_dict = {
        first_key: np.array([[0.0, 0.0, z] for z in range(3)]),
        second_key: np.array([[10.0, 0.0, z] for z in range(3)]),
    }
    monkeypatch.setattr(
        navis,
        "subset_neuron",
        lambda source, node_ids: list(node_ids),
    )

    tuft = bushesamongtrees.select_nodes_with_spline_cylinders(
        neuron,
        spline_dict,
        [first_key, second_key],
        voxel_size_nm=1.0,
    )

    assert set(tuft) == {10, 11}


def test_column_extraction_retains_overlaps_uncertainty_and_vertex_counts(
    monkeypatch,
) -> None:
    node_coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 5.0, 0.0],
            [3.0, 10.0, 0.0],
            [4.0, 10.0, 0.0],
            [100.0, 100.0, 0.0],
        ]
    )
    neuron = SimpleNamespace(
        nodes=pd.DataFrame(
            {
                "node_id": [10, 11, 12, 13, 14, 15],
                "parent_id": [-1, 10, 11, 12, 13, 14],
                "x": node_coords[:, 0],
                "y": node_coords[:, 1],
                "z": node_coords[:, 2],
            }
        )
    )
    first_key = (1, 2, "R")
    second_key = (1, 3, "R")
    synapses = pd.DataFrame(
        {
            "hex1": [1, 1],
            "hex2": [2, 3],
            "hemi": ["R", "R"],
            "node_id": [10, 14],
        }
    )
    spline_dict = {
        first_key: np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        second_key: np.array([[2.0, 10.0, 0.0], [4.0, 10.0, 0.0]]),
    }
    mesh = SimpleNamespace(
        vertices=node_coords.copy(),
        faces=np.array([[0, 1, 2], [2, 3, 4], [0, 4, 5]], dtype=np.int32),
        id=16333,
        name="Dm4",
        units="1 nm",
    )
    monkeypatch.setattr(
        navis,
        "subset_neuron",
        lambda source, node_ids, inplace=False: SimpleNamespace(
            selected_node_ids=np.asarray(node_ids)
        ),
    )
    monkeypatch.setattr(
        navis,
        "MeshNeuron",
        lambda geometry, **kwargs: SimpleNamespace(
            vertices=geometry[0],
            faces=geometry[1],
            **kwargs,
        ),
    )

    result = bushesamongtrees.extract_bushes_by_column(
        neuron,
        mesh,
        synapses,
        spline_dict,
        [first_key, second_key],
        voxel_size_nm=1.0,
        max_spline_distance_nm=6.0,
        max_graph_distance_nm=20.0,
        max_mesh_skeleton_distance_nm=2.0,
        ambiguity_margin_nm=1.0,
    )

    first_tree, first_mesh = result.bushes_by_column[first_key]
    second_tree, second_mesh = result.bushes_by_column[second_key]
    assert 12 in first_tree.selected_node_ids
    assert 12 in second_tree.selected_node_ids
    assert set(result.uncertain_node_ids) == {12, 15}
    assert first_mesh.faces.shape == (1, 3)
    assert second_mesh.faces.shape == (1, 3)
    assert result.uncertain_mesh is not None
    assert result.uncertain_face_count == 1
    assert result.source_vertex_count == 6
    assert result.unique_bush_vertex_count == 5

    diagnostics = result.mesh_diagnostics.set_index("column_key")
    first_diagnostics = diagnostics.loc[
        [key == first_key for key in diagnostics.index]
    ]
    second_diagnostics = diagnostics.loc[
        [key == second_key for key in diagnostics.index]
    ]
    assert first_diagnostics["retained_vertex_count"].iloc[0] == 3
    assert first_diagnostics["discarded_vertex_count"].iloc[0] == 3
    assert second_diagnostics["retained_vertex_count"].iloc[0] == 3
    assert second_diagnostics["discarded_vertex_count"].iloc[0] == 3
    node_12 = result.node_diagnostics.set_index("node_id").loc[12]
    assert node_12["status"] == "ambiguous"
    assert set(node_12["candidate_columns"]) == {first_key, second_key}
