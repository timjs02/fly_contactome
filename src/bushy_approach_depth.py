"""Approach 3: cluster synapses along column depth and mask spline cylinders."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import navis
import numpy as np
import pandas as pd
from navis import TreeNeuron
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

ColumnKey = tuple[object, object, str]
SplineMap = Mapping[ColumnKey, np.ndarray]


def cluster_connectors_by_depth(
    neuron: TreeNeuron,
    synapses: pd.DataFrame,
    spline_dict: SplineMap,
    occupied_cols: Sequence[ColumnKey],
    voxel_size_nm: float,
    *,
    eps_nm: float = 1000.0,
    min_samples: int = 3,
) -> pd.DataFrame:
    """Filter synapses by 1D DBSCAN depth and attach them to nearest nodes.

    The synapses are projected to their nearest sampled spline point. All
    non-noise DBSCAN clusters are retained, and the resulting connectors are
    attached to ``neuron`` for visualization, matching the notebook behavior.
    """
    if not math.isfinite(voxel_size_nm) or voxel_size_nm <= 0:
        raise ValueError("voxel_size_nm must be a finite positive number")
    if not math.isfinite(eps_nm) or eps_nm <= 0:
        raise ValueError("eps_nm must be a finite positive number")
    if min_samples < 1:
        raise ValueError("min_samples must be at least 1")

    eps_1d_voxels = eps_nm / voxel_size_nm
    valid_core_synapses: list[pd.DataFrame] = []

    for hex1, hex2, hemi in occupied_cols:
        col_mask = (
            (synapses["hex1"] == hex1)
            & (synapses["hex2"] == hex2)
            & (synapses["hemi"] == hemi)
        )
        column_synapses = synapses[col_mask].copy()

        spline_points = spline_dict[(hex1, hex2, hemi)]
        spline_tree = cKDTree(spline_points)
        _, nearest_point_indices = spline_tree.query(
            column_synapses[["x", "y", "z"]].values
        )

        segment_lengths = np.linalg.norm(
            spline_points[1:] - spline_points[:-1],
            axis=1,
        )
        cumulative_distance = np.insert(np.cumsum(segment_lengths), 0, 0)
        one_d_depths = cumulative_distance[nearest_point_indices].reshape(-1, 1)

        clustering = DBSCAN(eps=eps_1d_voxels, min_samples=min_samples).fit(
            one_d_depths
        )
        column_synapses["cluster"] = clustering.labels_
        valid_core_synapses.append(column_synapses[column_synapses["cluster"] != -1])

    if not valid_core_synapses:
        raise RuntimeError("No core synapses remained after 1D depth clustering.")

    connectors = pd.concat(valid_core_synapses).reset_index(drop=True)
    nodes = neuron.nodes
    node_tree = cKDTree(nodes[["x", "y", "z"]].values)
    _, nearest_node_indices = node_tree.query(connectors[["x", "y", "z"]].values)
    connectors["node_id"] = nodes.iloc[nearest_node_indices]["node_id"].values
    neuron.connectors = connectors.copy()
    return connectors


def select_nodes_with_spline_cylinders(
    neuron: TreeNeuron,
    spline_dict: SplineMap,
    occupied_cols: Sequence[ColumnKey],
    voxel_size_nm: float,
    *,
    fallback_radius_nm: float = 2500.0,
) -> TreeNeuron:
    """Keep all skeleton nodes within fixed-radius tubes around occupied splines.

    The radius is half the distance from each spline midpoint to the nearest
    sampled point on another spline in the same hemisphere. This intentionally
    preserves the notebook's cylinder-mask behavior; it does not use DBSCAN
    cluster depth ranges.
    """
    if not math.isfinite(voxel_size_nm) or voxel_size_nm <= 0:
        raise ValueError("voxel_size_nm must be a finite positive number")
    if not math.isfinite(fallback_radius_nm) or fallback_radius_nm < 0:
        raise ValueError("fallback_radius_nm must be finite and non-negative")

    tuft_node_ids: set[int] = set()
    nodes = neuron.nodes
    node_coords = nodes[["x", "y", "z"]].values

    for hex1, hex2, hemi in occupied_cols:
        column_key = (hex1, hex2, hemi)
        spline_points = spline_dict[column_key]
        other_spline_points = np.vstack(
            [
                points
                for key, points in spline_dict.items()
                if key != column_key and key[2] == hemi
            ]
        )

        if len(other_spline_points) > 0:
            other_spline_tree = cKDTree(other_spline_points)
            midpoint = spline_points[len(spline_points) // 2]
            distance_to_neighbor, _ = other_spline_tree.query(midpoint)
            cylinder_radius = distance_to_neighbor / 2.0
        else:
            cylinder_radius = fallback_radius_nm / voxel_size_nm

        spline_tree = cKDTree(spline_points)
        node_distances, _ = spline_tree.query(node_coords)
        valid_nodes = nodes.loc[
            node_distances <= cylinder_radius,
            "node_id",
        ].values
        tuft_node_ids.update(valid_nodes)

    return navis.subset_neuron(neuron, list(tuft_node_ids))
