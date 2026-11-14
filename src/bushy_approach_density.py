"""Approach 2: isolate bushy regions using local 3D skeleton density."""

from __future__ import annotations

import math

import navis
import numpy as np
from navis import TreeNeuron
from scipy.spatial import cKDTree


def isolate_by_spatial_density(
    neuron: TreeNeuron,
    voxel_size_nm: float,
    *,
    sphere_radius_nm: float = 1500.0,
    min_nodes_in_sphere: int = 200,
    min_branches_in_sphere: int = 30,
) -> tuple[TreeNeuron, np.ndarray, np.ndarray, np.ndarray]:
    """Keep nodes in locally dense, highly branched 3D regions.

    Returns the subset neuron, selected node IDs, local node counts, and local
    branch-point counts. The count arrays correspond to rows in ``neuron.nodes``.
    """
    if not math.isfinite(voxel_size_nm) or voxel_size_nm <= 0:
        raise ValueError("voxel_size_nm must be a finite positive number")
    if sphere_radius_nm < 0:
        raise ValueError("sphere_radius_nm must be non-negative")
    if min_nodes_in_sphere < 0 or min_branches_in_sphere < 0:
        raise ValueError("local density thresholds must be non-negative")

    nodes = neuron.nodes
    node_coords = nodes[["x", "y", "z"]].values
    node_tree = cKDTree(node_coords)
    sphere_radius = sphere_radius_nm / voxel_size_nm

    local_node_counts = np.array(
        [
            len(indices)
            for indices in node_tree.query_ball_point(node_coords, r=sphere_radius)
        ]
    )

    branch_coords = nodes.loc[nodes["type"] == "branch", ["x", "y", "z"]].values
    branch_tree = cKDTree(branch_coords)
    local_branch_counts = np.array(
        [
            len(indices)
            for indices in branch_tree.query_ball_point(node_coords, r=sphere_radius)
        ]
    )

    is_bush_mask = (
        (local_node_counts >= min_nodes_in_sphere)
        & (local_branch_counts >= min_branches_in_sphere)
    )
    tuft_node_ids = nodes.loc[is_bush_mask, "node_id"].values
    tufts_only = navis.subset_neuron(neuron, tuft_node_ids)
    return tufts_only, tuft_node_ids, local_node_counts, local_branch_counts
