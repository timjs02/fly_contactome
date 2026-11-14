from __future__ import annotations

from types import SimpleNamespace

import navis
import numpy as np
import pandas as pd

from src import (
    bushy_approach_density,
    bushy_approach_depth,
    bushy_approach_geodesic,
)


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
        bushy_approach_geodesic.isolate_by_geodesic(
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
        bushy_approach_density.isolate_by_spatial_density(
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

    connectors = bushy_approach_depth.cluster_connectors_by_depth(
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

    tuft = bushy_approach_depth.select_nodes_with_spline_cylinders(
        neuron,
        spline_dict,
        [first_key, second_key],
        voxel_size_nm=1.0,
    )

    assert set(tuft) == {10, 11}
