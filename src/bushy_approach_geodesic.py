"""Approach 1: isolate bushy regions using skeleton graph distances."""

from __future__ import annotations

import math

import navis
import numpy as np
import pandas as pd
from navis import TreeNeuron


def isolate_by_geodesic(
    neuron: TreeNeuron,
    synapse_node_ids: np.ndarray,
    voxel_size_nm: float,
    *,
    cable_distance_nm: float = 1200.0,
    min_local_synapses: int = 1,
    max_unbranched_length_nm: float = 5000.0,
) -> tuple[pd.DataFrame, np.ndarray, TreeNeuron]:
    """Keep synapse-dense skeleton nodes, excluding long segment interiors.

    Distances supplied in nanometres are converted to native skeleton units.
    Returns the synapse geodesic-distance matrix, selected node IDs, and
    the subset neuron, in that order.
    """
    if not math.isfinite(voxel_size_nm) or voxel_size_nm <= 0:
        raise ValueError("voxel_size_nm must be a finite positive number")
    if cable_distance_nm < 0 or max_unbranched_length_nm < 0:
        raise ValueError("distance thresholds must be non-negative")
    if min_local_synapses < 1:
        raise ValueError("min_local_synapses must be at least 1")

    geo_dists = navis.geodesic_matrix(
        neuron,
        from_=synapse_node_ids,
        directed=False,
    )
    max_synapse_cable_dist = cable_distance_nm / voxel_size_nm
    nearby_synapse_counts = (geo_dists <= max_synapse_cable_dist).sum(axis=0)
    synapse_dense_nodes = set(
        nearby_synapse_counts[
            nearby_synapse_counts >= min_local_synapses
        ].index.values
    )

    nodes_by_id = neuron.nodes.set_index("node_id")
    max_unbranched_len = max_unbranched_length_nm / voxel_size_nm
    loop_bridge_nodes: set[int] = set()

    for segment in neuron.segments:
        coords = nodes_by_id.loc[segment, ["x", "y", "z"]].values
        segment_length = np.sum(np.linalg.norm(coords[1:] - coords[:-1], axis=1))
        if segment_length > max_unbranched_len:
            loop_bridge_nodes.update(segment[1:-1])

    tuft_node_ids = np.array(list(synapse_dense_nodes - loop_bridge_nodes))
    tufts_only = navis.subset_neuron(neuron, tuft_node_ids)
    return geo_dists, tuft_node_ids, tufts_only
