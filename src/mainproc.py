import logging
import math
import pickle
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import chain, combinations, product
from numbers import Integral, Real
from os import cpu_count
from pathlib import Path
from time import perf_counter
from typing import Any, Literal, TypeVar

import matplotlib.pyplot as plt
import navis
import navis.interfaces.neuprint as neu
import ncollpyde
import numpy as np
import pandas as pd
import trimesh
from navis import MeshNeuron, NeuronList, TreeNeuron
from navis.interfaces.neuprint import Client, fetch_mesh_neuron
from neuprint import NeuronCriteria, fetch_synapses
from scipy.interpolate import splev, splprep
from scipy.signal import find_peaks
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import KDTree
from sklearn.cluster import DBSCAN
from sklearn.neighbors import KernelDensity
from trimesh.collision import CollisionManager
from trimesh.interfaces import blender as trimesh_blender

import postproc
import preproc
from preproc import RunConfig
from roi_hull import (
    DEFAULT_ALPHA_FRACTIONS,
    ConcaveHullFit,
    fit_open3d_concave_hull,
)

logging.basicConfig(level=logging.INFO)

_ParallelItem = TypeVar("_ParallelItem")
_ParallelResult = TypeVar("_ParallelResult")
_PROJECTION_CHUNK_SIZE = 8192
_SURFACE_SAMPLE_CHUNK_SIZE = 4096
_NEURON_MESH_FETCH_BATCH_SIZE = 10
_ROI_SELECTION_DISPLAY_LIMIT = 150
# Canonical AMISE bandwidth conversion factors relative to a standard Gaussian kernel:
# scale = (R(K) / mu_2(K)^2)^(1/5) / (4 * pi)^(-1/10)
_KERNEL_CANONICAL_SCALES: dict[str, float] = {
    "gaussian": 1.0,
    "epanechnikov": (60.0 * np.pi) ** 0.1,  # ~2.2138
    "tophat": (9.0 * np.pi) ** 0.1,         # ~1.3958 (uniform kernel)
    "triangular": (24.0 * np.pi) ** 0.1,    # ~1.5403
    "cosine": ((np.pi ** 5) / (16.0 * ((np.pi ** 2 - 8.0) ** 2))) ** 0.1 / ((4.0 * np.pi) ** -0.1),
}

ColumnKey = tuple[int, int, str]
SplineMap = Mapping[ColumnKey, np.ndarray]
MeshMap = Mapping[int, MeshNeuron]


@dataclass(frozen=True)
class VerticalBushBoundary:
    """Main-mode spline interval containing a requested fraction of vertices."""

    mode_s_nm: float
    lower_s_nm: float
    upper_s_nm: float
    mode_xyz_native: np.ndarray
    lower_xyz_native: np.ndarray
    upper_xyz_native: np.ndarray
    percentile: float

@dataclass(frozen=True)
class SplinePlaneFrame:
    """Origin and orthonormal axes for a plane normal to a spline tangent."""

    origin_xyz: np.ndarray
    tangent_xyz: np.ndarray
    axis_u_xyz: np.ndarray
    axis_v_xyz: np.ndarray
    origin_s_nm: float

@dataclass(frozen=True)
class HorizontalBushBoundary:
    """DBSCAN-selected source vertices and their local plane coordinates."""

    selected_vertex_indices: np.ndarray
    selected_points_uv_nm: np.ndarray
    labels: np.ndarray
    selected_label: int

@dataclass(frozen=True)
class BushMeshResult:
    """Cropped mesh and its source-index mapping and retention diagnostics."""

    mesh: MeshNeuron
    source_vertex_indices: np.ndarray
    source_face_indices: np.ndarray
    discarded_vertex_count: int

@dataclass(frozen=True)
class AliasingResult:
    """Neighbor-pair alias scores, all-pairs scores, and neighbor summaries."""

    neighbor_scores: pd.DataFrame
    all_pairs_matrix: pd.DataFrame
    per_column_summary: pd.DataFrame


@dataclass(frozen=True)
class ROIHullResult:
    """Source ROI and its validated Open3D concave-hull fit."""

    roi_name: str
    source_volume: Any
    source_mesh: trimesh.Trimesh
    units: str | None
    fit: ConcaveHullFit


def get_native_units(real_units: float) -> float:
        """Convert a nanometer value to the dataset-native units.

        Args:
            real_units: A distance in nanometers.

        Returns:
            The distance divided by ``8nm``, in native coordinate units.

        Raises:
            TypeError: If ``real_units`` is not numeric.
        """
        return real_units / 8


def split_bush_mesh_components(
    mesh: MeshNeuron,
) -> tuple[MeshNeuron, MeshNeuron]:
    """Split a bush mesh into discarded components and its largest component.

    Faces are considered connected when they share at least one vertex. The
    component with the most faces is returned as the bush; ties are resolved by
    keeping the component containing the earliest source face.
    """
    # Normalize array views before checking geometry and face indices.
    vertices = np.asarray(mesh.vertices, dtype=float)
    faces = np.asarray(mesh.faces)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or not np.isfinite(vertices).all()
    ):
        raise ValueError("mesh.vertices must be a finite array with shape (N, 3)")

    # Reject malformed triangles and indices before building adjacency.
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or not np.issubdtype(faces.dtype, np.integer)
    ):
        raise ValueError("mesh.faces must be an integer array with shape (M, 3)")
    if len(faces) and (faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("mesh.faces must reference valid vertices")

    if len(faces):
        # Flatten triangle corners while keeping each corner's owning face.
        face_indices = np.repeat(np.arange(len(faces), dtype=np.intp), 3)
        flat_faces = faces.reshape(-1)

        # Sort by vertex so all faces sharing a vertex are in one contiguous run.
        order = np.argsort(flat_faces, kind="stable")
        sorted_vertices = flat_faces[order]
        sorted_faces = face_indices[order]

        # Locate the start of each vertex's run and its number of corners.
        group_starts = np.r_[
            0,
            np.flatnonzero(sorted_vertices[1:] != sorted_vertices[:-1]) + 1,
        ]
        group_lengths = np.diff(np.r_[group_starts, len(sorted_vertices)])
        group_anchor_positions = np.repeat(group_starts, group_lengths)
        non_anchor = np.arange(len(sorted_vertices)) != group_anchor_positions

        # Link each face in a run to its anchor face; this connects all faces
        # sharing that vertex, including faces that only meet at a point.
        rows = sorted_faces[group_anchor_positions[non_anchor]]
        cols = sorted_faces[non_anchor]
        face_graph = csr_matrix(
            (np.ones(len(rows), dtype=np.uint8), (rows, cols)),
            shape=(len(faces), len(faces)),
        )

        # Connected-component labels describe groups of mutually connected faces.
        component_count, labels = connected_components(
            face_graph,
            directed=False,
            return_labels=True,
        )

        # Keep the component with the most faces, then the earliest source face.
        face_counts = np.bincount(labels, minlength=component_count)
        first_faces = np.full(component_count, len(faces), dtype=np.intp)
        np.minimum.at(first_faces, labels, np.arange(len(faces), dtype=np.intp))
        bush_component = min(
            range(component_count),
            key=lambda label: (-face_counts[label], first_faces[label]),
        )
        bush_face_mask = labels == bush_component
    else:
        # Empty input has no bush component, so both results remain empty.
        bush_face_mask = np.zeros(0, dtype=bool)

    def make_submesh(face_mask: np.ndarray, suffix: str) -> MeshNeuron:
        # Drop unreferenced vertices and remap faces to compact local indices.
        selected_faces = faces[face_mask]
        used_vertices = np.unique(selected_faces)
        local_faces = np.searchsorted(used_vertices, selected_faces).astype(
            np.int32,
            copy=False,
        )

        # Keep the source identity and units without mutating the input mesh.
        return navis.MeshNeuron(
            (vertices[used_vertices].copy(), local_faces),
            id=mesh.id,
            name=f"{mesh.name or 'mesh'}_{suffix}",
            units=mesh.units,
            process=False,
        )

    return make_submesh(~bush_face_mask, "discarded"), make_submesh(
        bush_face_mask,
        "bush",
    )


def heal_bush_mesh(
    bush_mesh: MeshNeuron,
    arbor_area_mesh: MeshNeuron,
    vertex_projection: pd.DataFrame,
    vertical_boundary: VerticalBushBoundary,
    *,
    radial_limit_nm: float,
    vertical_margin_nm: float = 100.0,
    lateral_face_rings: int = 2,
) -> tuple[np.ndarray, MeshNeuron]:
    """Extend a bush through edge-connected faces near its spline interval.

    The cropped bush mesh may have a different vertex indexing from the
    arbor-area mesh, so faces are matched by their vertex coordinates. The
    returned face indices refer to ``arbor_area_mesh.faces`` and contain only
    the additional faces. Lateral growth inside the vertical interval is
    limited to ``lateral_face_rings`` edge-adjacency steps. Axial growth beyond
    either endpoint continues through connected faces within
    ``vertical_margin_nm`` and ``radial_limit_nm`` of the spline. Projection
    values and distance limits are in nanometres.
    """
    # Normalize and validate both inputs before using their topology.
    def validated_geometry(
        mesh: MeshNeuron,
        label: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        # Compare coordinates in one consistent floating-point representation.
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces)
        # Every mesh vertex must be a finite 3D coordinate.
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or not np.isfinite(vertices).all()
        ):
            raise ValueError(f"{label}.vertices must be finite with shape (N, 3)")
        # Face rows must describe triangles using integer vertex indices.
        if (
            faces.ndim != 2
            or faces.shape[1] != 3
            or not np.issubdtype(faces.dtype, np.integer)
        ):
            raise ValueError(f"{label}.faces must be an integer array with shape (M, 3)")
        # Reject malformed topology before indexing the vertex array.
        if len(faces) and (faces.min() < 0 or faces.max() >= len(vertices)):
            raise ValueError(f"{label}.faces must reference valid vertices")
        return vertices, faces

    # Keep bush and arbor-area geometry in their original mesh objects.
    bush_vertices, bush_faces = validated_geometry(bush_mesh, "bush_mesh")
    area_vertices, area_faces = validated_geometry(arbor_area_mesh, "arbor_area_mesh")

    # Validate distances in nm and require complete per-vertex projection data.
    if not math.isfinite(radial_limit_nm) or radial_limit_nm < 0:
        raise ValueError("radial_limit_nm must be finite and non-negative")
    # The margin controls growth past either axial endpoint.
    if not math.isfinite(vertical_margin_nm) or vertical_margin_nm < 0:
        raise ValueError("vertical_margin_nm must be finite and non-negative")
    if not isinstance(lateral_face_rings, (int, np.integer)) or lateral_face_rings < 0:
        raise ValueError("lateral_face_rings must be a non-negative integer")
    # Reversed or non-finite bounds would make the candidate interval ambiguous.
    lower_s_nm = vertical_boundary.lower_s_nm
    upper_s_nm = vertical_boundary.upper_s_nm
    if (
        not math.isfinite(lower_s_nm)
        or not math.isfinite(upper_s_nm)
        or lower_s_nm > upper_s_nm
    ):
        raise ValueError("vertical_boundary must have finite, ordered bounds")
    # Projection records map spline measurements back to source vertex indices.
    if not isinstance(vertex_projection, pd.DataFrame):
        raise TypeError("vertex_projection must be a pandas DataFrame")
    # Both arclength and radial distance are needed to bound face growth.
    projection_columns = {"vertex_index", "arclength_nm", "radial_distance_nm"}
    missing_columns = projection_columns - set(vertex_projection.columns)
    if missing_columns:
        raise ValueError(
            f"vertex_projection is missing columns: {sorted(missing_columns)}",
        )

    # Floating-point indices could silently address the wrong source vertices.
    raw_vertex_indices = vertex_projection["vertex_index"].to_numpy()
    if not np.issubdtype(raw_vertex_indices.dtype, np.integer):
        raise ValueError("vertex_projection vertex_index values must be integers")
    projection_vertex_indices = raw_vertex_indices.astype(np.intp, copy=False)
    # Reject invalid indices before sorting or assigning into source-sized arrays.
    if len(projection_vertex_indices) and (
        projection_vertex_indices.min() < 0
        or projection_vertex_indices.max() >= len(area_vertices)
    ):
        raise ValueError("vertex_projection contains out-of-range vertex indices")
    # Every source vertex must occur exactly once for face centroids to be valid.
    if not np.array_equal(
        np.sort(projection_vertex_indices),
        np.arange(len(area_vertices), dtype=np.intp),
    ):
        raise ValueError("vertex_projection must contain exactly one row per source vertex")
    # Reject non-finite values before comparing them with the limits.
    arclength_by_vertex = vertex_projection["arclength_nm"].to_numpy(dtype=float)
    radial_by_vertex = vertex_projection["radial_distance_nm"].to_numpy(dtype=float)
    if not np.isfinite(arclength_by_vertex).all() or not np.isfinite(
        radial_by_vertex,
    ).all():
        raise ValueError("vertex_projection distances must all be finite")
    # Projection rows may arrive in any order; restore source mesh ordering.
    source_arclength_nm = np.empty(len(area_vertices), dtype=float)
    source_radial_distance_nm = np.empty(len(area_vertices), dtype=float)
    source_arclength_nm[projection_vertex_indices] = arclength_by_vertex
    source_radial_distance_nm[projection_vertex_indices] = radial_by_vertex

    # Keep the mask in source-face index space for the returned index array.
    # This mask starts with source faces that already belong to the bush.
    included_face_mask = np.zeros(len(area_faces), dtype=bool)
    original_bush_face_mask = np.zeros(len(area_faces), dtype=bool)
    if len(bush_faces):
        # Empty crops have no seeds, so skip coordinate and adjacency work.
        # Structured records make each exact 3D coordinate searchable as one key.
        coordinate_dtype = np.dtype(
            [("x", np.float64), ("y", np.float64), ("z", np.float64)],
        )
        # Sort source coordinates once to build stable canonical vertex IDs.
        area_coordinate_keys = np.ascontiguousarray(area_vertices).view(
            coordinate_dtype,
        ).reshape(-1)
        coordinate_order = np.argsort(area_coordinate_keys, kind="stable")
        sorted_coordinate_keys = area_coordinate_keys[coordinate_order]
        # Both meshes now share this sorted coordinate table as their ID source.
        # Convert the cropped mesh's coordinates into the same key format.
        bush_coordinate_keys = np.ascontiguousarray(bush_vertices).view(
            coordinate_dtype,
        ).reshape(-1)
        # Binary search maps each bush vertex to its source-mesh coordinate rank.
        bush_coordinate_positions = np.searchsorted(
            sorted_coordinate_keys,
            bush_coordinate_keys,
        )
        # Guard the search result before dereferencing its possible end position.
        valid_positions = bush_coordinate_positions < len(sorted_coordinate_keys)
        valid_vertex_mask = np.zeros(len(bush_vertices), dtype=bool)
        valid_indices = np.flatnonzero(valid_positions)
        # Confirm exact equality; nearby but different coordinates are not matches.
        valid_vertex_mask[valid_indices] = (
            sorted_coordinate_keys[bush_coordinate_positions[valid_indices]]
            == bush_coordinate_keys[valid_indices]
        )
        # Fail explicitly rather than silently matching an unrelated source face.
        if not valid_vertex_mask.all():
            raise ValueError(
                "bush_mesh contains vertices that are absent from arbor_area_mesh",
            )

        # Canonical coordinate ranks bridge the meshes' different local indices.
        # Canonical IDs let faces be matched despite independent local indexing.
        area_vertex_ids = np.searchsorted(
            sorted_coordinate_keys,
            area_coordinate_keys,
        )
        bush_vertex_ids = bush_coordinate_positions
        # Sorting each triangle's IDs removes dependence on winding direction.
        area_face_keys = np.sort(area_vertex_ids[area_faces], axis=1)
        bush_face_keys = np.sort(bush_vertex_ids[bush_faces], axis=1)
        # Store each sorted triangle as a single structured comparison key.
        face_key_dtype = np.dtype(
            [("v0", np.intp), ("v1", np.intp), ("v2", np.intp)],
        )
        area_face_key_records = np.ascontiguousarray(area_face_keys).view(
            face_key_dtype,
        ).reshape(-1)
        bush_face_key_records = np.ascontiguousarray(bush_face_keys).view(
            face_key_dtype,
        ).reshape(-1)
        # Sorted lookup finds every source occurrence of each original bush face.
        face_order = np.argsort(area_face_key_records, kind="stable")
        sorted_area_face_keys = area_face_key_records[face_order]
        face_starts = np.searchsorted(sorted_area_face_keys, bush_face_key_records)
        face_ends = np.searchsorted(
            sorted_area_face_keys,
            bush_face_key_records,
            side="right",
        )
        # An empty range means at least one cropped triangle has no source match.
        if np.any(face_starts == face_ends):
            raise ValueError(
                "bush_mesh contains faces that are absent from arbor_area_mesh",
            )
        # Preserve duplicate source triangles as part of the original bush mask.
        for start, end in zip(face_starts, face_ends):
            included_face_mask[face_order[start:end]] = True

        # Retain this seed mask so duplicate matches are never reported as additions.
        original_bush_face_mask = included_face_mask.copy()

        # Edges are stacked by edge position, so repeat face IDs in that same order.
        face_indices = np.tile(np.arange(len(area_faces), dtype=np.intp), 3)
        # The tiled IDs align each block of edge rows with its source triangles.
        # Represent all three triangle edges; sorting endpoints makes them undirected.
        edges = np.concatenate(
            (
                area_faces[:, [0, 1]],
                area_faces[:, [1, 2]],
                area_faces[:, [2, 0]],
            ),
            axis=0,
        )
        edges.sort(axis=1)
        # Group identical edges to derive face adjacency from shared edges.
        edge_order = np.lexsort((edges[:, 1], edges[:, 0]))
        ordered_edges = edges[edge_order]
        ordered_face_indices = face_indices[edge_order]
        # Mark each edge group's first row so all other incident faces can link to it.
        edge_group_starts = np.r_[
            0,
            np.flatnonzero(np.any(ordered_edges[1:] != ordered_edges[:-1], axis=1))
            + 1,
        ]
        edge_group_lengths = np.diff(np.r_[edge_group_starts, len(ordered_edges)])
        edge_anchor_positions = np.repeat(edge_group_starts, edge_group_lengths)
        edge_positions = np.arange(len(ordered_edges))
        # Pair each group's anchor with all other triangles incident to that edge.
        # Connect every repeated edge occurrence to its group's anchor occurrence.
        non_anchor = edge_positions != edge_anchor_positions
        rows = ordered_face_indices[edge_anchor_positions[non_anchor]]
        cols = ordered_face_indices[edge_positions[non_anchor]]
        # Ignore repeated edges within a single degenerate triangle.
        non_self_edges = rows != cols
        rows = rows[non_self_edges]
        cols = cols[non_self_edges]
        # Add both directions because the sparse graph is treated as undirected.
        adjacency = csr_matrix(
            (
                np.ones(2 * len(rows), dtype=np.int32),
                (np.r_[rows, cols], np.r_[cols, rows]),
            ),
            shape=(len(area_faces), len(area_faces)),
        )
        # Multiple shared edges still represent one face-to-face adjacency.
        adjacency.data[:] = 1
        # Mean vertex projections approximate each face's center along the spline.
        face_arclength_nm = source_arclength_nm[area_faces].mean(axis=1)
        face_radial_distance_nm = source_radial_distance_nm[area_faces].mean(axis=1)
        # Separate limited lateral filling from axial growth beyond the bounds.
        within_vertical_interval = (
            (face_arclength_nm >= lower_s_nm)
            & (face_arclength_nm <= upper_s_nm)
        )
        below_boundary = (
            (face_arclength_nm >= lower_s_nm - vertical_margin_nm)
            & (face_arclength_nm < lower_s_nm)
        )
        above_boundary = (
            (face_arclength_nm > upper_s_nm)
            & (face_arclength_nm <= upper_s_nm + vertical_margin_nm)
        )
        # Both growth modes stay near the spline to avoid distant branches.
        radial_candidates = face_radial_distance_nm <= radial_limit_nm
        lateral_candidates = within_vertical_interval & radial_candidates
        axial_candidates = (below_boundary | above_boundary) & radial_candidates

        # Fill a bounded number of lateral rings inside the original interval.
        frontier = included_face_mask.copy()
        for _ in range(lateral_face_rings):
            adjacent_faces = np.asarray(
                adjacency @ frontier.astype(np.int32),
            ).reshape(-1) > 0
            newly_included = adjacent_faces & lateral_candidates & ~included_face_mask
            if not newly_included.any():
                break
            included_face_mask |= newly_included
            frontier = newly_included

        # Axial growth can span as many rings as fit inside its physical margin.
        frontier = included_face_mask.copy()
        while frontier.any():
            adjacent_faces = np.asarray(
                adjacency @ frontier.astype(np.int32),
            ).reshape(-1) > 0
            newly_included = adjacent_faces & axial_candidates & ~included_face_mask
            if not newly_included.any():
                break
            included_face_mask |= newly_included
            frontier = newly_included

    # Convert the selected source faces into a compact, locally indexed mesh.
    included_face_indices = np.flatnonzero(included_face_mask)
    selected_faces = area_faces[included_face_indices]
    used_vertices = np.unique(selected_faces)
    local_faces = np.searchsorted(used_vertices, selected_faces).astype(
        np.int32,
        copy=False,
    )
    # Return additions as indices into the original arbor-area face array.
    # Keep source metadata while leaving both input meshes untouched.
    healed_mesh = navis.MeshNeuron(
        (
            area_vertices[used_vertices].copy(),
            local_faces,
        ),
        id=bush_mesh.id,
        name=f"{bush_mesh.name or 'mesh'}_healed",
        units=bush_mesh.units,
        process=False,
    )
    # Return only additions; choose one matching source face per original face.
    added_face_indices = np.flatnonzero(
        included_face_mask & ~original_bush_face_mask,
    )
    return added_face_indices, healed_mesh


def pca_tangential_cutoff(
    vertices: np.ndarray,
    faces: np.ndarray,
    seed_mask: np.ndarray | None = None,
    normal_half_thickness: float | None = None,
    tangential_radius: float | None = None,
    center: np.ndarray | None = None,
):
    """Filter a surface mesh toward a tangential bushy arbor using PCA + spatial cutoff.

    Parameters
    ----------
    vertices : (N, 3) float array
        Mesh vertex coordinates.
    faces : (M, 3) int array
        Mesh triangle vertex indices.
    seed_mask : (N,) bool array, optional
        Subset of vertices used to fit PCA & define the center (e.g., a rough
        initial guess of the bushy arbor). Defaults to all vertices.
    normal_half_thickness : float, optional
        Max allowed |coord along smallest-variance (normal) PC| from center.
        If None, defaults to 1.5 * std along that axis.
    tangential_radius : float, optional
        Max allowed radial distance in the top-2 PC (tangential) plane from center.
        If None, no radial cutoff is applied.
    center : (3,) float array, optional
        Reference origin for the cutoff. Defaults to mean of seed/fit vertices.
    """
    verts = np.asarray(vertices, dtype=float)
    tris = np.asarray(faces, dtype=int)

    fit_verts = verts if seed_mask is None else verts[np.asarray(seed_mask, dtype=bool)]
    if len(fit_verts) < 3:
        raise ValueError("Need at least 3 vertices to compute 3D PCA.")

    origin = np.mean(fit_verts, axis=0) if center is None else np.asarray(center, dtype=float)

    # 1. PCA via SVD on centered fit vertices
    centered_fit = fit_verts - origin
    _, _, vt = np.linalg.svd(centered_fit, full_matrices=False)
    # vt rows are principal axes ordered from largest to smallest variance:
    # pc1, pc2 ~ tangential plane of a bushy sheet; pc3 ~ normal / thickness axis
    axes = vt  # shape (3, 3)

    # 2. Project all mesh vertices into PCA coordinates relative to `origin`
    proj = (verts - origin) @ axes.T  # shape (N, 3): [u, v, w]
    u, v, w = proj[:, 0], proj[:, 1], proj[:, 2]

    # 3. Spatial cutoff in PCA space
    if normal_half_thickness is None:
        w_fit = (fit_verts - origin) @ axes[2]
        normal_half_thickness = 1.5 * np.std(w_fit)

    keep_vert = np.abs(w) <= normal_half_thickness

    if tangential_radius is not None:
        r_tangential = np.hypot(u, v)
        keep_vert &= r_tangential <= tangential_radius

    # 4. Keep only faces whose 3 vertices are all retained, then compact indices
    keep_face = keep_vert[tris].all(axis=1)
    kept_faces = tris[keep_face]

    used_vert_idx = np.unique(kept_faces) if len(kept_faces) > 0 else np.array([], dtype=int)
    remap = np.full(len(verts), -1, dtype=int)
    remap[used_vert_idx] = np.arange(len(used_vert_idx))

    clean_verts = verts[used_vert_idx]
    clean_faces = remap[kept_faces]

    info = {
        "origin": origin,
        "axes": axes,          # axes[0], axes[1] = tangential; axes[2] = normal
        "proj": proj,
        "keep_vert_mask": keep_vert,
        "keep_face_mask": keep_face,
    }
    return clean_verts, clean_faces, info

def dm4_bush_pipeline(
    bid: int = 16333,
    label: str = "Dm4",
    client: Client | None = None,
    df_pins: pd.DataFrame | None = None,
    proj_root: Path | None = None,
    thresholds: tuple[int, ...] = (25, 50, 75, 100),
    voxelside: tuple[int, ...] = (200,),
    analysis_criteria: list[str] | None = None,
    lod: int = 1,
    entry_buffer_native: float = 600.0,
    synapse_snap_tol_native: float = 50.0,
    padding_nm: float = 2000.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the Dm4 bushy-arbor mesh cleaning, spline filtering, and vertex projection pipeline.

    Returns a dictionary containing intermediate and final pipeline artifacts:
        - run_config: RunConfig instance
        - mesh_dict: dict mapping body_id -> cleaned MeshNeuron
        - clean_mesh: cleaned MeshNeuron for `bid`
        - strip_diagnostics: diagnostics returned by `strip_soma_and_cbf_geodesic`
        - raw_syn: full synapse DataFrame for `bid`
        - bushy_syn: filtered synapse DataFrame (excluding cell-body-fiber and axon)
        - filtered_pins: ColumnPins restricted to the neuron's synapse columns
        - spline_dict: mapping of ColumnKeys to spline point arrays
        - bush_analysis: initialized `BushesamongTrees` analyzer
        - selected_splines: splines within `padding_nm` of the neuron bounds
        - projections: dict of vertex projections onto `selected_splines`
    """
    if proj_root is None:
        cwd = Path.cwd().resolve()
        if cwd.name != "src":
            raise RuntimeError(f"Expected working directory to be 'src', got: {cwd}")
        proj_root = cwd.parent

    token_path = proj_root / "token.txt"
    results_path = proj_root / "data/results"

    if client is None:
        client = preproc.get_neuprint_client(tok_path=str(token_path))

    if analysis_criteria is None:
        analysis_criteria = [
            "min_frac_adj_verts",
            "min_vertex_span_area_frac",
            "save_adj_vertices",
        ]

    outdir = postproc._timestamped_path(results_path / "dm4_other_splinal")
    run_cfg = RunConfig(
        thresholds,
        voxelside,
        output_dir=outdir,
        analysis_criteria=analysis_criteria,
    )

    # 1. Fetch Medulla ColumnPins (if not pre-supplied)
    if df_pins is None:
        df_pins = preproc.fetch_medulla_column_pins(client)
        if verbose:
            print(f"Fetched {len(df_pins)} column pins")
    else:
        df_pins = df_pins.copy()

    # 2. Fetch neuron mesh (voxel-scaled)
    lbl_bid: dict[str, list[int]] = {label: [bid]}
    type_nl: dict[str, NeuronList] = {
        lbl: preproc.fetch_mesh_via_neuprint(client, bidlist, lod=lod)
        for lbl, bidlist in lbl_bid.items()
    }
    mesh_dict: dict[int, MeshNeuron] = {
        n.id: n
        for t in type_nl
        for n in type_nl[t].neurons
        if n
    }
    if bid not in mesh_dict:
        raise RuntimeError(f"Failed to fetch mesh for body ID {bid}.")

    # 3. Fetch synapses safely
    try:
        if verbose:
            print("Fetching synapses via Cypher...")
        synapse_query = f"""
        MATCH (n:Segment {{bodyId: {bid}}})-[:Contains]->(s:Synapse)
        RETURN
            id(s) AS connector_id,
            s.location.x AS x,
            s.location.y AS y,
            s.location.z AS z,
            s.type AS type,
            s.compartment AS compartment,
            s.olHex1 AS olHex1,
            s.olHex2 AS olHex2,
            CASE
                WHEN s.`ME(R)` THEN 'ME(R)'
                WHEN s.`ME(L)` THEN 'ME(L)'
                ELSE ''
            END AS roi
        """
        raw_syn = client.fetch_custom(synapse_query)
        if raw_syn.empty:
            raise RuntimeError(f"NeuPrint returned no synapses for body ID {bid}.")
    except Exception as e:
        if verbose:
            print(f"Cypher fetch failed ({e}); falling back to neuprint.fetch_synapses...")
        raw_syn = fetch_synapses(bid, client=client)
        if raw_syn.empty:
            raise RuntimeError(f"NeuPrint returned no synapses for body ID {bid}.")

    if "connector_id" not in raw_syn.columns or raw_syn["connector_id"].isnull().any():
        raw_syn["connector_id"] = np.arange(len(raw_syn))

    raw_syn["hemi"] = "L"
    if "roi" in raw_syn.columns:
        raw_syn.loc[raw_syn["roi"].str.contains("(R)", regex=False, na=False), "hemi"] = "R"

    # 4. Strip soma and cell-body fiber from mesh
    clean_dm4, diag = strip_soma_and_cbf_geodesic(
        mesh_dict[bid],
        raw_syn,
        keep_compartments=("dendrite", "axon"),
        cut_compartments=("cell-body-fiber", "soma"),
        entry_buffer_native=entry_buffer_native,
        synapse_snap_tol_native=synapse_snap_tol_native,
    )
    mesh_dict[bid] = clean_dm4

    # 5. Filter synapses and retain matching column pins
    excluded_compartments = ["cell-body-fiber", "axon"]
    bushy_syn = raw_syn[~raw_syn["compartment"].isin(excluded_compartments)].copy()
    bushy_syn.rename(columns={"olHex1": "hex1", "olHex2": "hex2"}, inplace=True)

    synapse_columns = (
        bushy_syn[["hex1", "hex2", "hemi"]]
        .dropna(subset=["hex1", "hex2"])
        .drop_duplicates()
    )
    filtered_pins = df_pins.merge(
        synapse_columns,
        on=["hex1", "hex2", "hemi"],
        how="inner",
    )

    # 6. Build splines and project mesh vertices
    spline_dict = build_splines(filtered_pins)
    bush_analysis = BushesamongTrees(
        mesh_map=mesh_dict,
        spline_map=spline_dict,
    )
    if verbose:
        print(
            f"Loaded {len(bush_analysis.mesh_map)} mesh(es) and "
            f"{len(bush_analysis.spline_map)} spline(s)"
        )

    t0 = perf_counter()
    sel_spl = bush_analysis.select_splines_in_neuron_bounds(
        body_id=bid,
        padding_nm=padding_nm,
    )
    if verbose:
        print(
            f"Found {len(sel_spl)} splines in neuron bounds for bodyid {bid} "
            f"in {perf_counter() - t0:.3f} s"
        )

    t0 = perf_counter()
    projections = dict(
        bush_analysis.iter_project_on_splines(
            body_id=bid,
            splines_dict=sel_spl,
        )
    )
    if verbose:
        print(
            f"{len(projections)} projections done for bodyid {bid} "
            f"in {perf_counter() - t0:.3f} s"
        )

    return {
        "run_config": run_cfg,
        "mesh_dict": mesh_dict,
        "clean_mesh": clean_dm4,
        "strip_diagnostics": diag,
        "raw_syn": raw_syn,
        "bushy_syn": bushy_syn,
        "filtered_pins": filtered_pins,
        "spline_dict": spline_dict,
        "bush_analysis": bush_analysis,
        "selected_splines": sel_spl,
        "projections": projections,
    }

def build_splines(df_pins: pd.DataFrame):
    """Build splines from neuprint column pin query result dataframe.

    Args:
        pin_dataframe (pd.DataFrame): DataFrame containing the column pin data

    Returns:
        _type_: _description_
    """
    # Build piecewise linear (k=1) splines for ALL columns to define the global grid
    spline_dict: dict[ColumnKey, np.ndarray] = {}
    single_pin_cols = []

    for (hex1, hex2, hemi), group in df_pins.groupby(['hex1', 'hex2', 'hemi']):
        pts = group.sort_values('depth')[['x', 'y', 'z']].values
        if len(pts) >= 2:
            # k=1 ensures strict linear dot-to-dot connection (no smoothing)
            tck, _ = splprep(pts.T, s=0, k=1)
            u_fine = np.linspace(0, 1, 1000)
            spline_dict[(int(hex1), int(hex2), str(hemi))] = np.array(splev(u_fine, tck)).T
        elif len(pts) == 1:
            single_pin_cols.append(((int(hex1), int(hex2), str(hemi)), pts[0]))
    
    assert spline_dict
    
    # 2. Extrude 1-pin columns based on the multi-pin neighborhood
    if single_pin_cols and spline_dict:
        all_spline_pts = []
        spline_keys = []
        for k, pts in spline_dict.items():
            all_spline_pts.extend(pts)
            spline_keys.extend([k] * len(pts))
            
        ref_tree = KDTree(all_spline_pts)

        for (hex1, hex2, hemi), pt in single_pin_cols:
            _, idx = ref_tree.query(pt)
            nearest_col_key = spline_keys[idx]
            neighbor_pts = spline_dict[nearest_col_key]

            axis_vec = neighbor_pts[-1] - neighbor_pts[0]
            half_span = np.linalg.norm(axis_vec) / 2.0
            unit_axis = axis_vec / np.linalg.norm(axis_vec)

            t = np.linspace(-half_span, half_span, 1000)[:, None]
            spline_dict[(hex1, hex2, hemi)] = pt + t * unit_axis
            
    print(f"{len(spline_dict)} column pin arrays")
    print(f"Single pin arrays {single_pin_cols}")
    return spline_dict

def strip_soma_and_cbf_geodesic(
    neuron: MeshNeuron,
    synapses: pd.DataFrame,
    *,
    keep_compartments: tuple[str, ...] = ("dendrite",),
    cut_compartments: tuple[str, ...] = ("cell-body-fiber", "soma", "axon"),
    min_cut_seed_dist_native: float = 250.0,  # ~2000 nm at 8 nm/voxel
    entry_buffer_native: float = 25.0,        # ~200 nm before first dendrite synapse
    synapse_snap_tol_native: float = 25.0,    # ~200 nm tolerance to rescue disconnected arbor islands
    verbose: bool = True,
) -> tuple[MeshNeuron, dict[str, object]]:
    """Remove soma and cell-body fiber while preserving disconnected dendritic islands.

    1. Finds the soma/CBF root furthest along the stalk from the dendritic arbor.
    2. Cuts across the stalk right before the first dendritic synapses appear.
    3. Splits into connected components and retains EVERY component that either
       contains dendritic synapses or is NOT the severed soma/CBF stalk—rescuing
       pinched-off dendritic fragments in sparsely connected columns.
    """
    verts = np.asarray(neuron.vertices, dtype=float)
    faces = np.asarray(neuron.faces, dtype=np.intp)
    n_verts = len(verts)

    if n_verts == 0 or len(faces) == 0:
        raise ValueError("Input MeshNeuron has empty vertices or faces.")

    required_cols = {"x", "y", "z", "compartment"}
    missing = required_cols - set(synapses.columns)
    if missing:
        raise ValueError(f"synapses DataFrame missing required columns: {sorted(missing)}")

    # 1. Extract dendrite synapses & snap to mesh
    keep_syn = (
        synapses[synapses["compartment"].isin(keep_compartments)][["x", "y", "z"]]
        .dropna()
        .to_numpy(dtype=float)
    )
    if len(keep_syn) == 0:
        raise ValueError(f"No synapses found in keep_compartments={keep_compartments}")

    mesh_tree = KDTree(verts)
    _, keep_seed_verts = mesh_tree.query(keep_syn, workers=-1)
    keep_seed_verts = np.unique(keep_seed_verts)

    # 2. Build undirected edge-length graph
    tm = neuron.trimesh
    edges = tm.edges_unique
    edge_lengths = tm.edges_unique_length
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    weights = np.concatenate([edge_lengths, edge_lengths])
    adj = csr_matrix((weights, (rows, cols)), shape=(n_verts, n_verts))

    # 3. Geodesic distance from dendritic synapses (inf for disconnected islands!)
    dist_from_arbor = dijkstra(
        csgraph=adj, directed=False, indices=keep_seed_verts, min_only=True
    )

    # 4. Find the soma/CBF root vertex on the connected main stalk
    cut_syn = (
        synapses[synapses["compartment"].isin(cut_compartments)][["x", "y", "z"]]
        .dropna()
        .to_numpy(dtype=float)
    )
    soma_root_vert: int | None = None
    if len(cut_syn) > 0:
        _, cut_seed_verts = mesh_tree.query(cut_syn, workers=-1)
        cut_seed_verts = np.unique(cut_seed_verts)
        far_cut_verts = cut_seed_verts[
            np.isfinite(dist_from_arbor[cut_seed_verts])
            & (dist_from_arbor[cut_seed_verts] >= min_cut_seed_dist_native)
        ]
        if len(far_cut_verts) > 0:
            soma_root_vert = int(far_cut_verts[np.argmax(dist_from_arbor[far_cut_verts])])

    if soma_root_vert is None:
        finite_mask = np.isfinite(dist_from_arbor)
        soma_root_vert = int(np.flatnonzero(finite_mask)[np.argmax(dist_from_arbor[finite_mask])])

    # 5. Geodesic distance from soma root; cut right before dendritic synapses begin
    dist_from_soma = dijkstra(
        csgraph=adj, directed=False, indices=soma_root_vert, min_only=True
    )
    connected_keep_seeds = keep_seed_verts[np.isfinite(dist_from_soma[keep_seed_verts])]
    if len(connected_keep_seeds) == 0:
        raise RuntimeError("Soma root is disconnected from all dendrite synapses.")

    # Cut right at the entry to the arbor (minimum geodesic distance to any dendrite synapse minus small buffer)
    arbor_entry_dist = float(np.min(dist_from_soma[connected_keep_seeds]))
    cut_dist = max(0.0, arbor_entry_dist - entry_buffer_native)

    # Keep everything past the cut AND any disconnected islands (~isfinite)
    keep_vert_mask = ~np.isfinite(dist_from_soma) | (dist_from_soma > cut_dist)

    # 6. Subset faces & filter connected components:
    # Keep ALL components that contain dendritic synapses (rescues pinched-off arbor fragments!)
    keep_face_mask = keep_vert_mask[faces].all(axis=1)
    if not np.any(keep_face_mask):
        raise RuntimeError("Cut removed all faces; check arbor_entry_dist / cut_dist.")

    kept_faces = faces[keep_face_mask]
    source_vert_idx = np.unique(kept_faces)
    remap = np.full(n_verts, -1, dtype=np.intp)
    remap[source_vert_idx] = np.arange(len(source_vert_idx))

    sub_verts = verts[source_vert_idx]
    sub_faces = remap[kept_faces]

    sub_tm = trimesh.Trimesh(vertices=sub_verts, faces=sub_faces, process=False)
    components = sub_tm.split(only_watertight=False)

    if len(components) > 1:
        kept_components = []
        for comp in components:
            # Check if this mesh component has at least 1 dendritic synapse nearby
            dists, _ = KDTree(comp.vertices).query(keep_syn)
            if np.any(dists <= synapse_snap_tol_native):
                kept_components.append(comp)

        if not kept_components:
            kept_components = [max(components, key=lambda m: len(m.vertices))]

        merged_tm = trimesh.util.concatenate(kept_components)
        _, comp_map = KDTree(sub_verts).query(merged_tm.vertices)
        source_vert_idx = source_vert_idx[comp_map]
        sub_verts = np.asarray(merged_tm.vertices)
        sub_faces = np.asarray(merged_tm.faces)

    cropped_neuron = navis.MeshNeuron(
        (sub_verts, sub_faces.astype(np.int32)),
        id=neuron.id,
        name=f"{neuron.name or neuron.id}_arbor",
        units=neuron.units,
        process=False,
    )

    initial_vertex_count = int(n_verts)
    clean_vertex_count = int(len(cropped_neuron.vertices))
    dropped_vertex_count = initial_vertex_count - clean_vertex_count
    retained_vertex_fraction = clean_vertex_count / initial_vertex_count

    if verbose:
        print(
            f"Retained {clean_vertex_count:,} / {initial_vertex_count:,} vertices "
            f"({retained_vertex_fraction:.4%}); dropped {dropped_vertex_count:,} vertices "
            f"(cut at {cut_dist:.1f} native units from soma root; "
            f"kept {len(kept_components) if len(components) > 1 else 1}/{len(components)} components)."
        )

    diagnostics: dict[str, object] = {
        "keep_vert_mask": keep_vert_mask,
        "source_vertex_indices": source_vert_idx,
        "soma_root_vert": soma_root_vert,
        "cut_dist_native": cut_dist,
        "arbor_entry_dist_native": arbor_entry_dist,
        "initial_vertex_count": initial_vertex_count,
        "clean_vertex_count": clean_vertex_count,
        "dropped_vertex_count": dropped_vertex_count,
        "retained_vertex_fraction": retained_vertex_fraction,
    }
    return cropped_neuron, diagnostics


class BushesamongTrees:
    """
    Analyze bush regions relative to column splines.

    Vertex projections retain source mesh indices and report spline arclength
    and radial distance in nm. Histogram modes define spline-plane origins;
    the smallest interval around a mode containing the requested vertex-mass
    percentile defines vertical bounds. Plane projections support histogram
    and optional Gaussian KDE plots. DBSCAN selects the horizontal cluster
    nearest the spline origin. Neighbor aliasing uses normalized histogram
    intersection, and mesh extraction retains only faces whose vertices all
    satisfy the selected horizontal and vertical bounds.
    """
    
    def __init__(self, mesh_map: MeshMap, spline_map: SplineMap) -> None:
        """Store loaded meshes by body ID and splines by column key."""
        if not isinstance(mesh_map, Mapping):
            raise TypeError("mesh_map must be a mapping of body IDs to meshes")
        if not isinstance(spline_map, Mapping):
            raise TypeError("spline_map must be a mapping of column keys to splines")

        self.mesh_map: dict[int, MeshNeuron] = dict(mesh_map)
        self.spline_map: SplineMap = dict(
            spline_map
        )
        #self.local_splines: Mapping[tuple[object, object, str], np.ndarray] = {}

    @staticmethod
    def parallel_map(
        function: Callable[[_ParallelItem], _ParallelResult],
        items: Iterable[_ParallelItem],
        max_workers: int | None = None,
    ) -> list[_ParallelResult]:
        """Apply ``function`` to each item concurrently, preserving input order.

        By default, the thread count is based on the number of available CPU
        cores. Exceptions raised by ``function`` are propagated to the caller.
        """
        if max_workers is not None and (
            isinstance(max_workers, bool)
            or not isinstance(max_workers, int)
            or max_workers <= 0
        ):
            raise ValueError("max_workers must be a positive integer or None")

        worker_count = max_workers if max_workers is not None else (cpu_count() or 1)
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            return list(executor.map(function, items))

    def select_splines_in_neuron_bounds(
        self,
        body_id,
        *,
        padding_nm: float = 2000.0,
        voxel_size_nm: float = 8.0,
    ) -> list[ColumnKey]:
        """Return splines with sampled points near a mesh vertex.

        A spline is selected when any sampled point is within ``padding_nm``
        of any mesh vertex. Distances use native coordinates, so the padding
        is converted from nanometres using ``voxel_size_nm``. The threshold is
        inclusive; zero padding selects exact point coincidences only.
        """
        if not math.isfinite(padding_nm) or padding_nm < 0:
            raise ValueError("padding_nm must be a finite non-negative number")
        if not math.isfinite(voxel_size_nm) or voxel_size_nm <= 0:
            raise ValueError("voxel_size_nm must be a finite positive number")
        
        vertices = np.asarray(self.mesh_map[body_id].vertices, dtype=float)
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or len(vertices) == 0
            or not np.isfinite(vertices).all()
        ):
            raise ValueError("neuron.vertices must be a finite, non-empty (N, 3) array")

        padding_native = padding_nm / voxel_size_nm
        vertex_tree = KDTree(vertices)
        selected: list[ColumnKey] = []

        for key, spline in self.spline_map.items():
            points = np.asarray(spline, dtype=float)
            if (
                points.ndim != 2
                or points.shape[1] != 3
                or len(points) < 2
                or not np.isfinite(points).all()
            ):
                raise ValueError(
                    f"Spline {key!r} must be a finite array with shape (N, 3), N >= 2"
                )

            nearest_distances, _ = vertex_tree.query(points, distance_upper_bound=padding_native+0.1, workers=-1)
            if np.any(nearest_distances <= padding_native):
                selected.append(key)
        return selected

    def iter_project_on_splines(
        self,
        body_id: int,
        splines_dict: Iterable[ColumnKey],
        *,
        voxel_size_nm: float = 8.0,
    ) -> Iterator[tuple[ColumnKey, pd.DataFrame]]:
        """Yield each nearby spline's vertex projection for one mesh on demand."""
        if body_id not in self.mesh_map:
            raise KeyError(f"No mesh loaded for body ID {body_id}")

        for column_key in splines_dict:
            yield column_key, self.snap_vertices_to_spline(
                column_key,
                body_id=body_id,
                voxel_size_nm=voxel_size_nm,
            )

    def snap_vertices_to_spline(
        self,
        col_key: ColumnKey,
        body_id: int,
        voxel_size_nm: float = 8,
    ) -> pd.DataFrame:
        """Project every mesh vertex to the closest point on a spline polyline.

        Returns one row per source vertex, including its original index,
        projected point, cumulative spline position, and radial distance. XYZ
        columns remain in native coordinate units; distances and arclength are
        reported in nanometres. Candidate searches and projections are batched
        to bound temporary memory usage.
        """
        spline_points = np.asarray(self.spline_map[col_key], dtype=float)
        neuron = self.mesh_map[body_id]
        vertices = np.asarray(neuron.vertices, dtype=float)
        
        # validation
        if not math.isfinite(voxel_size_nm) or voxel_size_nm <= 0:
            raise ValueError("voxel_size_nm must be a finite positive number")
        if (
            spline_points.ndim != 2
            or spline_points.shape[1] != 3
            or len(spline_points) < 2
            or not np.isfinite(spline_points).all()
        ):
            raise ValueError("spline_points must be a finite array with shape (N, 3), N >= 2")
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or len(vertices) == 0
            or not np.isfinite(vertices).all()
        ):
            raise ValueError("neuron.vertices must be a finite, non-empty (N, 3) array")

        # get segment info
        segment_vectors = spline_points[1:] - spline_points[:-1]
        segment_lengths = np.linalg.norm(segment_vectors, axis=1)
        nonzero_segments = segment_lengths > 0
        if not nonzero_segments.any():
            raise ValueError("spline_points must span at least one nonzero segment")

        # get nonzero & noninfinite segment info 
        original_segment_indices = np.flatnonzero(nonzero_segments)
        segment_vectors = segment_vectors[nonzero_segments]
        segment_lengths = segment_lengths[nonzero_segments]
        segment_starts = spline_points[original_segment_indices]
        segment_length_squared = np.square(segment_lengths)
        cumulative_lengths_nm = np.concatenate(
            ([0.0], np.cumsum(np.linalg.norm(np.diff(spline_points, axis=0), axis=1)))
        ) * voxel_size_nm

        vertex_tree = KDTree(spline_points)
        
        # Get nearest spline vertex distance from each vertice as upper bound on the true distance
        nearest_vertex_distances, _ = vertex_tree.query(vertices, workers=-1)
        
        # Searching segment midpoints within upper bound plus half the longest
        # segment is guaranteed to include the closest segment.
        segment_midpoints = segment_starts + segment_vectors / 2.0
        segment_tree = KDTree(segment_midpoints)
        search_radii = nearest_vertex_distances + segment_lengths.max() / 2.0

        nearest_points = np.empty_like(vertices)
        radial_distances = np.empty(len(vertices), dtype=float)
        nearest_segment_indices = np.empty(len(vertices), dtype=np.intp)
        fractions = np.empty(len(vertices), dtype=float)

        for chunk_start in range(0, len(vertices), _PROJECTION_CHUNK_SIZE):
            chunk_stop = min(chunk_start + _PROJECTION_CHUNK_SIZE, len(vertices))
            chunk_vertices = vertices[chunk_start:chunk_stop]
            candidate_lists = segment_tree.query_ball_point(
                chunk_vertices,
                search_radii[chunk_start:chunk_stop],
                workers=1,
                return_sorted=False,
            )
            candidate_counts = np.fromiter(
                map(len, candidate_lists),
                dtype=np.intp,
                count=len(chunk_vertices),
            )
            missing_candidates = np.flatnonzero(candidate_counts == 0)
            if len(missing_candidates):
                vertex_index = chunk_start + int(missing_candidates[0])
                # The upper-bound argument guarantees at least one candidate.
                raise RuntimeError(
                    f"No spline segment candidates found for mesh vertex {vertex_index}"
                )

            candidate_indices = np.fromiter(
                chain.from_iterable(candidate_lists),
                dtype=np.intp,
                count=int(candidate_counts.sum()),
            )
            candidate_vertex_indices = np.repeat(
                np.arange(len(chunk_vertices), dtype=np.intp),
                candidate_counts,
            )
            candidate_vectors = segment_vectors[candidate_indices]
            # Offset from each candidate segment start to its mesh vertex.
            offsets = (
                chunk_vertices[candidate_vertex_indices]
                - segment_starts[candidate_indices]
            )
            # Project the offset onto each segment to obtain a fraction t.
            # t = dot(vertex - start, segment_vector) / dot(vector, vector)
            # Clipping to [0, 1] restricts the point to the finite segment:
            # 0 is the start, 0.5 is the midpoint, and 1 is the end.
            candidate_fractions = np.clip(
                np.einsum("ij,ij->i", offsets, candidate_vectors)
                / segment_length_squared[candidate_indices],
                0.0,
                1.0,
            )
            # Convert each fraction t into the projected 3D point:
            # point = segment_start + t * segment_vector.
            candidate_points = (
                segment_starts[candidate_indices]
                + candidate_fractions[:, None] * candidate_vectors
            )
            candidate_distances = np.linalg.norm(
                candidate_points - chunk_vertices[candidate_vertex_indices],
                axis=1,
            )
            nearest_distances = np.minimum.reduceat(
                candidate_distances,
                np.concatenate(([0], np.cumsum(candidate_counts[:-1]))),
            )
            is_nearest = candidate_distances == np.repeat(
                nearest_distances,
                candidate_counts,
            )
            best_candidate_positions = np.full(
                len(chunk_vertices),
                len(candidate_indices),
                dtype=np.intp,
            )
            np.minimum.at(
                best_candidate_positions,
                candidate_vertex_indices[is_nearest],
                np.flatnonzero(is_nearest),
            )

            nearest_points[chunk_start:chunk_stop] = candidate_points[
                best_candidate_positions
            ]
            radial_distances[chunk_start:chunk_stop] = (
                candidate_distances[best_candidate_positions] * voxel_size_nm
            )
            nearest_segment_indices[chunk_start:chunk_stop] = original_segment_indices[
                candidate_indices[best_candidate_positions]
            ]
            fractions[chunk_start:chunk_stop] = candidate_fractions[
                best_candidate_positions
            ]

        arclength_nm = (
            cumulative_lengths_nm[nearest_segment_indices]
            + fractions * segment_lengths[
                np.searchsorted(original_segment_indices, nearest_segment_indices)
            ] * voxel_size_nm
        )
        return pd.DataFrame(
            {
                "vertex_index": np.arange(len(vertices), dtype=np.intp),
                "x_native": vertices[:, 0],
                "y_native": vertices[:, 1],
                "z_native": vertices[:, 2],
                "segment_index": nearest_segment_indices,
                "segment_fraction": fractions,
                "arclength_nm": arclength_nm,
                "projected_x_native": nearest_points[:, 0],
                "projected_y_native": nearest_points[:, 1],
                "projected_z_native": nearest_points[:, 2],
                "radial_distance_nm": radial_distances,
            }
        )

    @staticmethod
    def _histogram_1d(
        vertex_projection: pd.DataFrame,
        bin_size_nm: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        # input validation
        if not math.isfinite(bin_size_nm) or bin_size_nm <= 0:
            raise ValueError("bin_size_nm must be a finite positive number")
        if "arclength_nm" not in vertex_projection:
            raise ValueError("vertex_projection must contain 'arclength_nm'")
        positions = vertex_projection["arclength_nm"].to_numpy(dtype=float)
        if len(positions) == 0 or not np.isfinite(positions).all():
            raise ValueError("vertex_projection must contain finite arclength values")
        if np.any(positions < 0):
            raise ValueError("arclength_nm values must be non-negative")
        # bin number =  highest arclength (nm) / bin size (nm)
        bin_count = max(1, int(math.ceil(float(positions.max()) / bin_size_nm)))
        edges = np.arange(bin_count + 1, dtype=float) * bin_size_nm
        counts, _ = np.histogram(positions, bins=edges)
        return counts, edges
  
    @staticmethod
    def _compute_bandwidth(
        positions: np.ndarray,
        bw: float | str | None = None,
        kernel: str = "epanechnikov",
    ) -> float:
        """Resolve bandwidth from explicit float, 'silverman', or 'scott', scaled for the target kernel."""
        # Return immediately without rescaling if the caller supplied an explicit numeric bandwidth
        if isinstance(bw, (int, float)):
            if bw <= 0:
                raise ValueError("Bandwidth must be > 0")
            return float(bw)

        # Normalize the rule name and fall back to a 1.0 nm default for single-point inputs
        method = "silverman" if bw is None else str(bw).lower()
        n = len(positions)
        if n < 2:
            return 1.0

        # Compute sample standard deviation and normalized interquartile range (IQR / 1.34)
        std = float(np.std(positions, ddof=1))
        q75, q25 = np.percentile(positions, [75, 25])
        iqr_scale = float((q75 - q25) / 1.34)

        # Choose the smaller positive scale estimator to resist heavy-tailed outliers
        spread_candidates = [s for s in (std, iqr_scale) if s > 0]
        spread = min(spread_candidates) if spread_candidates else 1.0

        # Compute the baseline Gaussian-equivalent 1D plug-in bandwidth
        if method == "silverman":
            base_bw = 0.9 * spread * (n ** (-0.2))
        elif method == "scott":
            base_bw = 1.059 * spread * (n ** (-0.2))
        else:
            raise ValueError(f"Unknown bandwidth method: {bw!r}. Use a float, 'silverman', or 'scott'.")

        # Scale the Gaussian plug-in rule by the canonical AMISE factor for the active kernel
        kernel_scale = _KERNEL_CANONICAL_SCALES.get(str(kernel).lower(), 1.0)
        return base_bw * kernel_scale
   
    @staticmethod
    def _fit_kde(
        positions: np.ndarray,
        grid: np.ndarray,
        bandwidth: float,
        kernel: str = "epanechnikov",
        reflect: bool = True,
        lower_bound: float = 0.0,
        upper_bound: float | None = None,
    ) -> np.ndarray:
        """Fit a 1D KDE, optionally reflecting at [lower_bound, upper_bound] to prevent boundary leakage."""
        # Default the upper reflection boundary to the maximum observed arclength
        if upper_bound is None:
            upper_bound = float(positions.max())

        # Use a standard unreflected KDE when reflection is disabled or the spline span is degenerate
        if not reflect or upper_bound <= lower_bound:
            kde_model = KernelDensity(kernel=kernel, bandwidth=bandwidth).fit(positions.reshape(-1, 1))
            return np.exp(kde_model.score_samples(grid))

        # Mirror sample coordinates across both endpoints to prevent boundary probability leakage
        left_reflected = 2.0 * lower_bound - positions
        right_reflected = 2.0 * upper_bound - positions
        augmented = np.concatenate([left_reflected, positions, right_reflected]).reshape(-1, 1)

        # Fit on the tripled dataset and multiply density by 3 to restore unit integral on [lower, upper]
        kde_model = KernelDensity(kernel=kernel, bandwidth=bandwidth).fit(augmented)
        density = 3.0 * np.exp(kde_model.score_samples(grid))

        # Clamp any evaluation points outside the physical spline domain to zero density
        outside_domain = (grid[:, 0] < lower_bound) | (grid[:, 0] > upper_bound)
        density[outside_domain] = 0.0
        return density
 
    @staticmethod
    def _extract_kde_peaks(
        grid_1d: np.ndarray,
        density: np.ndarray,
        bandwidth: float,
        prominence_ratio: float = 0.1,
        min_distance_nm: float | None = None,
    ) -> list[dict]:
        """
        Detect local maxima on a 1D KDE curve, including boundary modes at 0 and upper_bound.
        Returns peaks sorted descending by density.
        """
        # Exit early if the density curve is empty or completely flat
        if len(density) < 2 or density.max() <= 0:
            return []

        # Convert the minimum physical peak separation (in nm) into discrete grid index steps
        dx = float(grid_1d[1] - grid_1d[0])
        min_dist_nm = bandwidth if min_distance_nm is None else min_distance_nm
        min_dist_steps = max(1, int(round(min_dist_nm / dx))) if dx > 0 else 1

        # Pad both ends with -inf so find_peaks detects maxima sitting directly on the boundaries
        padded_density = np.concatenate([[-np.inf], density, [-np.inf]])
        peak_indices, properties = find_peaks(
            padded_density,
            prominence=prominence_ratio * float(density.max()),
            distance=min_dist_steps,
        )
        # Shift detected indices back by 1 to undo the left -inf padding
        peak_indices = peak_indices - 1

        # Collect each peak's arclength position, height, and topographic prominence
        peaks = []
        for idx, prom in zip(peak_indices, properties["prominences"]):
            peaks.append({
                "arclength_nm": float(grid_1d[idx]),
                "density": float(density[idx]),
                "prominence": float(prom),
            })

        # Rank modes from highest probability density (primary mode) to lowest
        peaks.sort(key=lambda p: p["density"], reverse=True)
        return peaks

    @classmethod
    def dm4_spline_projection_distribution(
        cls,
        projections: dict,
        bid=None,
        lim=None,
        bw=None,
        kernel="epanechnikov",
        reflect: bool = True,
        bins=None,
        kde=True,
        hist=True,
        allinone=True,
        spline_lengths: dict | None = None,
        prominence_ratio: float = 0.1,
        min_peak_distance_nm: float | None = None,
        max_modes_plotted: int = 3,
        output_dir: str | Path | None = None,
        file_prefix: str | None = None,
        fig_format: str = "png",
        dpi: int = 300,
        show: bool = True,
    ) -> pd.DataFrame:
        """
        Plot vertex projection distributions, extract dominant modes per spline, and optionally save artifacts.
        """
        # Slice the projections mapping if an item limit is set, and validate non-empty input
        _projections = list(projections.items()) if lim is None else list(projections.items())[:lim + 1]
        if not _projections:
            raise ValueError("No spline projections to plot")

        # Extract 1D float NumPy arrays of arclength coordinates for each spline key
        values = [
            (colkey, df["arclength_nm"].to_numpy(dtype=float))
            for colkey, df in _projections
        ]

        # Initialize deterministic RNG for rug jitter and accumulator lists for peak summaries
        rng = np.random.default_rng(42)
        peak_density = 0.0
        mode_records: list[dict] = []

        # Create either one shared Axes repeated per spline or a 4-column subplot grid
        if allinone:
            figure, axes = plt.subplots(figsize=(11, 5))
            axes_flat = [axes] * len(values)
        else:
            ncols = 4
            nrows = (len(values) + ncols - 1) // ncols
            figure, axes = plt.subplots(
                nrows, ncols,
                figsize=(5 * ncols, 4 * nrows),
                squeeze=False,
            )
            axes_flat = list(axes.flat)

        # Iterate through each spline dataset and its target Matplotlib Axes
        for ax, (colkey, positions) in zip(axes_flat, values):
            if len(positions) == 0:
                continue

            # Reset vertical scale tracking per subplot when splines do not share an axis
            if not allinone:
                peak_density = 0.0

            # Reserve one consistent color from the cycle for this spline's histogram, KDE, and rug
            series_color = ax._get_lines.get_next_color()

            # Determine the physical [0, L] domain using known spline lengths or sample maxima
            lower_bound = 0.0
            upper_bound = (
                float(spline_lengths[colkey])
                if (spline_lengths is not None and colkey in spline_lengths)
                else float(positions.max())
            )

            # Resolve bandwidth early so unreflected grids can pad smoothly past the endpoints
            kde_bw = cls._compute_bandwidth(positions, bw=bw, kernel=str(kernel)) if kde else np.nan
            grid_pad = 0.0 if reflect else (kde_bw if kde else 1.5)
            grid_1d = np.linspace(lower_bound - grid_pad, upper_bound + grid_pad, 500)
            grid = grid_1d.reshape(-1, 1)

            hist_mode_nm = np.nan
            hist_mode_density = np.nan

            if hist:
                # Default to Freedman-Diaconis binning and suppress duplicate legend labels in overlay mode
                hist_bins = "fd" if bins is None else bins
                hist_label = "_nolegend_" if (allinone and kde) else f"Hist ({colkey})"
                mode_label = "_nolegend_" if allinone else "Hist mode"

                # Render normalized probability density histogram aligned to [lower_bound, upper_bound]
                densities, edges, _ = ax.hist(
                    positions,
                    bins=hist_bins,
                    range=(lower_bound, upper_bound) if upper_bound > lower_bound else None,
                    density=True,
                    color=series_color,
                    alpha=0.30 if allinone else 0.40,
                    label=hist_label,
                )

                # Locate the midpoint of the tallest histogram bin
                mode_index = int(np.argmax(densities))
                hist_mode_nm = float((edges[mode_index] + edges[mode_index + 1]) / 2.0)
                hist_mode_density = float(densities[mode_index])

                # Draw a dashed vertical line at the histogram mode only when KDE is turned off
                if not kde:
                    ax.axvline(
                        hist_mode_nm,
                        linestyle="--",
                        color=series_color,
                        alpha=0.8,
                        label=mode_label,
                    )
                peak_density = max(peak_density, float(densities.max()))

            if kde:
                # Evaluate either the boundary-reflected or standard unreflected KDE on the grid
                density = cls._fit_kde(
                    positions=positions,
                    grid=grid,
                    bandwidth=kde_bw,
                    kernel=str(kernel),
                    reflect=reflect,
                    lower_bound=lower_bound,
                    upper_bound=upper_bound,
                )

                # Extract prominent local maxima from the smooth KDE curve
                peaks = cls._extract_kde_peaks(
                    grid_1d=grid_1d,
                    density=density,
                    bandwidth=kde_bw,
                    prominence_ratio=prominence_ratio,
                    min_distance_nm=min_peak_distance_nm,
                )

                # Format the curve legend entry with bandwidth and primary mode location
                primary_mode_str = f", mode={peaks[0]['arclength_nm']:.1f} nm" if peaks else ""
                kde_label = (
                    f"{colkey} (bw={kde_bw:.1f} nm{primary_mode_str})"
                    if allinone
                    else f"KDE (bw={kde_bw:.1f} nm, {kernel})"
                )
                # Plot the smooth KDE density profile
                ax.plot(
                    grid_1d,
                    density,
                    color=series_color,
                    linewidth=1.8,
                    label=kde_label,
                )

                # Annotate the top-ranked modes directly on the KDE curve
                for rank, peak in enumerate(peaks[:max_modes_plotted], start=1):
                    is_primary = rank == 1
                    ax.plot(
                        peak["arclength_nm"],
                        peak["density"],
                        marker="o" if is_primary else "d",
                        markersize=6 if is_primary else 4.5,
                        color=series_color,
                        markeredgecolor="white",
                        markeredgewidth=0.8,
                        zorder=5,
                        label=(
                            f"Mode {rank}: {peak['arclength_nm']:.1f} nm"
                            if not allinone
                            else "_nolegend_"
                        ),
                    )
                    # Drop a vertical dotted guide line from the primary mode to the x-axis
                    if is_primary:
                        ax.vlines(
                            peak["arclength_nm"],
                            ymin=0,
                            ymax=peak["density"],
                            linestyles=":",
                            colors=series_color,
                            alpha=0.75,
                            label="_nolegend_",
                        )

                # Append all detected KDE peaks to the output records table
                for rank, peak in enumerate(peaks, start=1):
                    mode_records.append({
                        "bid": bid,
                        "colkey": colkey,
                        "mode_rank": rank,
                        "arclength_nm": peak["arclength_nm"],
                        "normalized_arclength": (
                            peak["arclength_nm"] / upper_bound if upper_bound > 0 else np.nan
                        ),
                        "density": peak["density"],
                        "prominence": peak["prominence"],
                        "bandwidth_nm": kde_bw,
                        "kernel": str(kernel),
                        "reflect": reflect,
                        "n_vertices": len(positions),
                    })

                peak_density = max(peak_density, float(density.max()))

            elif hist:
                # Record the single histogram bin mode when KDE estimation is disabled
                mode_records.append({
                    "bid": bid,
                    "colkey": colkey,
                    "mode_rank": 1,
                    "arclength_nm": hist_mode_nm,
                    "normalized_arclength": (
                        hist_mode_nm / upper_bound if upper_bound > 0 else np.nan
                    ),
                    "density": hist_mode_density,
                    "prominence": np.nan,
                    "bandwidth_nm": np.nan,
                    "kernel": "none",
                    "reflect": False,
                    "n_vertices": len(positions),
                })

            # Subsample up to 500 vertices and jitter them below y=0 as a 1D rug strip
            sampled = rng.choice(positions, size=min(500, len(positions)), replace=False)
            y_lim = -0.12 * peak_density if peak_density > 0 else -0.05
            y = rng.uniform(y_lim, 0, size=len(sampled))
            ax.plot(
                sampled,
                y,
                linestyle="None",
                marker="+",
                color=series_color,
                alpha=0.5,
                markersize=3,
                label="_nolegend_",
            )

            # Configure axis labels, vertical headroom, and background grid
            ax.set_xlabel("Arclength along spline (nm)")
            ax.set_ylabel("Probability density")
            if peak_density > 0:
                ax.set_ylim(bottom=y_lim, ymax=peak_density * 1.15)
            ax.grid(True, alpha=0.3)

            # Add per-panel title and internal legend when plotting in grid mode
            if not allinone:
                ax.set_title(str(colkey))
                ax.legend(fontsize="small", frameon=True)

        # Assemble the mode summary DataFrame prior to legend formatting so summary stats are available
        modes_df = pd.DataFrame(mode_records)

        if allinone:
            # Format plot title and legend header to display the active KDE kernel, reflection state, and mode stats
            ax = axes_flat[0]
            reflect_str = ", reflected" if reflect else ", unreflected"
            kernel_tag = f" [kernel={kernel}{reflect_str}]" if kde else ""
            base_title = f"Spline Projections (bid={bid})" if bid is not None else "All Spline Projections"
            ax.set_title(f"{base_title}{kernel_tag}")

            legend_title = f"Spline (Bandwidth, Primary Mode) — {kernel}" if kde else "Spline (Histogram)"
            if not modes_df.empty and "mode_rank" in modes_df.columns:
                primary_modes = modes_df.loc[modes_df["mode_rank"] == 1, "arclength_nm"].dropna()
                if not primary_modes.empty:
                    legend_title += (
                        f"\nPrimary Mode — Min: {primary_modes.min():.1f} nm | "
                        f"Med: {primary_modes.median():.1f} nm | "
                        f"Max: {primary_modes.max():.1f} nm"
                    )

            # Place a multi-column external legend outside the right edge of the shared plot
            legend_cols = 2 if len(values) > 12 else 1
            ax.legend(
                title=legend_title,
                bbox_to_anchor=(1.02, 1.0),
                loc="upper left",
                borderaxespad=0.0,
                ncol=legend_cols,
                fontsize="small",
            )
        else:
            # Hide any unused trailing subplot cells in the last grid row
            for ax in axes_flat[len(values):]:
                ax.set_visible(False)

        # Adjust subplot spacing before exporting or displaying
        figure.tight_layout()

        if output_dir is not None:
            # Create output directory and build standardized artifact filenames
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            layout_tag = "allinone" if allinone else "grid"
            stem = file_prefix or (f"mesh_analysis_{bid}_{layout_tag}" if bid is not None else f"mesh_analysis_{layout_tag}")

            # Export the figure (preserving external legends) and write the mode table to CSV
            fig_path = out_path / f"{stem}.{fig_format.lstrip('.')}"
            csv_path = out_path / f"{stem}_modes.csv"
            figure.savefig(fig_path, dpi=dpi, bbox_inches="tight")
            modes_df.to_csv(csv_path, index=False)

        # Display interactively or close the figure buffer to prevent RAM leaks in batch loops
        if show:
            plt.show()
        else:
            plt.close(figure)

        return modes_df  
    
    @staticmethod
    def find_vertical_bush_boundary(
        vertex_projection: pd.DataFrame,
        spline_points: np.ndarray,
        *,
        voxel_size_nm: float,
        density_threshold_ratio: float = 0.25,
        bw: float | str | None = "silverman",
        kernel: str = "epanechnikov",
        reflect: bool = True,
        grid_step_nm: float = 5.0,
        prominence_ratio: float = 0.1,
        stop_at_local_min: bool = True,
    ) -> VerticalBushBoundary:
        """Find the main-mode arclength interval bounded by a relative KDE density cutoff.
    
        Evaluates a boundary-reflected 1D KDE along the spline, locates the primary
        density mode, and walks outward left and right until density drops below
        ``density_threshold_ratio * peak_density`` (or hits a local valley if
        ``stop_at_local_min=True``).
        """
        if not math.isfinite(density_threshold_ratio) or not 0 < density_threshold_ratio < 1:
            raise ValueError("density_threshold_ratio must be strictly between 0 and 1")
        if not math.isfinite(grid_step_nm) or grid_step_nm <= 0:
            raise ValueError("grid_step_nm must be a finite positive number")
        if "arclength_nm" not in vertex_projection:
            raise ValueError("vertex_projection must contain 'arclength_nm'")
    
        positions = vertex_projection["arclength_nm"].to_numpy(dtype=float)
        if len(positions) == 0 or not np.isfinite(positions).all():
            raise ValueError("vertex_projection must contain finite arclength values")
        if np.any(positions < 0):
            raise ValueError("arclength_nm values must be non-negative")
    
        spline_points = np.asarray(spline_points, dtype=float)
        spline_length_nm = BushesamongTrees._spline_length_nm(spline_points, voxel_size_nm)
        if spline_length_nm <= 0:
            raise ValueError("spline_points must span a positive total length")
    
        # Handle degenerate single-vertex or zero-spread edge cases cleanly
        if len(positions) < 2 or np.ptp(positions) == 0.0:
            mode_s_nm = float(np.clip(positions[0], 0.0, spline_length_nm))
            mode_xyz, _ = BushesamongTrees._point_and_tangent_at_arclength(
                spline_points, mode_s_nm, voxel_size_nm
            )
            return VerticalBushBoundary(
                mode_s_nm=mode_s_nm,
                lower_s_nm=mode_s_nm,
                upper_s_nm=mode_s_nm,
                mode_xyz_native=mode_xyz,
                lower_xyz_native=mode_xyz.copy(),
                upper_xyz_native=mode_xyz.copy(),
                percentile=100.0,
            )
    
        # Evaluate reflected 1D KDE over the physical [0, spline_length_nm] domain
        n_grid = max(50, int(math.ceil(spline_length_nm / grid_step_nm)) + 1)
        grid_1d = np.linspace(0.0, spline_length_nm, n_grid)
        grid = grid_1d.reshape(-1, 1)
    
        kde_bw = BushesamongTrees._compute_bandwidth(positions, bw=bw, kernel=kernel)
        density = BushesamongTrees._fit_kde(
            positions=positions,
            grid=grid,
            bandwidth=kde_bw,
            kernel=kernel,
            reflect=reflect,
            lower_bound=0.0,
            upper_bound=spline_length_nm,
        )
    
        peaks = BushesamongTrees._extract_kde_peaks(
            grid_1d=grid_1d,
            density=density,
            bandwidth=kde_bw,
            prominence_ratio=prominence_ratio,
        )
    
        if peaks:
            mode_s_nm = float(peaks[0]["arclength_nm"])
            mode_idx = int(np.argmin(np.abs(grid_1d - mode_s_nm)))
        else:
            mode_idx = int(np.argmax(density))
            mode_s_nm = float(grid_1d[mode_idx])
    
        cutoff_density = float(density[mode_idx]) * density_threshold_ratio
    
        # Walk left from primary mode until density drops below cutoff (or hits a valley)
        lower_idx = mode_idx
        while lower_idx > 0:
            next_idx = lower_idx - 1
            if density[next_idx] < cutoff_density:
                break
            if stop_at_local_min and density[next_idx] > density[lower_idx]:
                break
            lower_idx = next_idx
    
        # Walk right from primary mode until density drops below cutoff (or hits a valley)
        upper_idx = mode_idx
        last_idx = len(grid_1d) - 1
        while upper_idx < last_idx:
            next_idx = upper_idx + 1
            if density[next_idx] < cutoff_density:
                break
            if stop_at_local_min and density[next_idx] > density[upper_idx]:
                break
            upper_idx = next_idx
    
        # Linearly interpolate exact threshold crossings when not stopped by a boundary/valley
        if lower_idx > 0 and density[lower_idx - 1] < cutoff_density <= density[lower_idx]:
            denom = density[lower_idx] - density[lower_idx - 1]
            alpha = (cutoff_density - density[lower_idx - 1]) / denom if denom > 0 else 1.0
            lower_s_nm = float(grid_1d[lower_idx - 1] + alpha * (grid_1d[lower_idx] - grid_1d[lower_idx - 1]))
        else:
            lower_s_nm = float(grid_1d[lower_idx])
    
        if upper_idx < last_idx and density[upper_idx + 1] < cutoff_density <= density[upper_idx]:
            denom = density[upper_idx] - density[upper_idx + 1]
            alpha = (density[upper_idx] - cutoff_density) / denom if denom > 0 else 0.0
            upper_s_nm = float(grid_1d[upper_idx] + alpha * (grid_1d[upper_idx + 1] - grid_1d[upper_idx]))
        else:
            upper_s_nm = float(grid_1d[upper_idx])
    
        lower_s_nm = float(np.clip(lower_s_nm, 0.0, spline_length_nm))
        upper_s_nm = float(np.clip(upper_s_nm, 0.0, spline_length_nm))
        mode_s_nm = float(np.clip(mode_s_nm, lower_s_nm, upper_s_nm))
    
        captured_frac = float(
            np.mean((positions >= lower_s_nm) & (positions <= upper_s_nm)) * 100.0
        )
    
        mode_xyz, _ = BushesamongTrees._point_and_tangent_at_arclength(
            spline_points, mode_s_nm, voxel_size_nm
        )
        lower_xyz, _ = BushesamongTrees._point_and_tangent_at_arclength(
            spline_points, lower_s_nm, voxel_size_nm
        )
        upper_xyz, _ = BushesamongTrees._point_and_tangent_at_arclength(
            spline_points, upper_s_nm, voxel_size_nm
        )
    
        return VerticalBushBoundary(
            mode_s_nm=mode_s_nm,
            lower_s_nm=lower_s_nm,
            upper_s_nm=upper_s_nm,
            mode_xyz_native=mode_xyz,
            lower_xyz_native=lower_xyz,
            upper_xyz_native=upper_xyz,
            percentile=captured_frac,
        )
    
    @staticmethod
    def _point_and_tangent_at_arclength(
        spline_points: np.ndarray,
        arclength_nm: float,
        voxel_size_nm: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        points = np.asarray(spline_points, dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or len(points) < 2
            or not np.isfinite(points).all()
            or not math.isfinite(arclength_nm)
            or arclength_nm < 0
            or not math.isfinite(voxel_size_nm)
            or voxel_size_nm <= 0
        ):
            raise ValueError("Invalid spline points, arclength, or voxel_size_nm")
        segment_vectors = np.diff(points, axis=0)
        segment_lengths = np.linalg.norm(segment_vectors, axis=1)
        cumulative_nm = np.concatenate(([0.0], np.cumsum(segment_lengths))) * voxel_size_nm
        if arclength_nm > cumulative_nm[-1]:
            raise ValueError("arclength_nm exceeds the spline length")
        nonzero_segments = np.flatnonzero(
            (segment_lengths > 0) & (arclength_nm <= cumulative_nm[1:])
        )
        if len(nonzero_segments) == 0:
            raise ValueError("Spline has no nonzero tangent at the requested arclength")
        segment_index = int(nonzero_segments[0])
        fraction = (
            arclength_nm - cumulative_nm[segment_index]
        ) / (segment_lengths[segment_index] * voxel_size_nm)
        point = points[segment_index] + fraction * (
            points[segment_index + 1] - points[segment_index]
        )
        tangent = points[segment_index + 1] - points[segment_index]
        tangent /= np.linalg.norm(tangent)
        return point, tangent

    @staticmethod
    def _make_plane_frame(
        origin_xyz: np.ndarray,
        tangent_xyz: np.ndarray,
        origin_s_nm: float,
    ) -> SplinePlaneFrame:
        origin = np.asarray(origin_xyz, dtype=float)
        tangent = np.asarray(tangent_xyz, dtype=float)
        if (
            origin.shape != (3,)
            or tangent.shape != (3,)
            or not np.isfinite(origin).all()
            or not np.isfinite(tangent).all()
            or np.linalg.norm(tangent) == 0
        ):
            raise ValueError("Plane origin and tangent must be finite 3D vectors")
        tangent = tangent / np.linalg.norm(tangent)
        reference_axis = np.eye(3)[int(np.argmin(np.abs(tangent)))]
        axis_u = np.cross(tangent, reference_axis)
        axis_u /= np.linalg.norm(axis_u)
        axis_v = np.cross(tangent, axis_u)
        return SplinePlaneFrame(origin, tangent, axis_u, axis_v, float(origin_s_nm))

    @staticmethod
    def _spline_length_nm(
        spline_points: np.ndarray,
        voxel_size_nm: float,
    ) -> float:
        """Compute total polyline arclength in nanometres."""
        if not math.isfinite(voxel_size_nm) or voxel_size_nm <= 0:
            raise ValueError("voxel_size_nm must be a finite positive number")
        points = np.asarray(spline_points, dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or len(points) < 2
            or not np.isfinite(points).all()
        ):
            raise ValueError("spline_points must be a finite array with shape (N, 3), N >= 2")
        return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum() * voxel_size_nm)

    @staticmethod
    def find_splinal_plane_origin(
        spline_points: np.ndarray,
        vertex_projection: pd.DataFrame,
        *,
        voxel_size_nm: float,
        bin_size_nm: float = 100.0,
    ) -> SplinePlaneFrame:
        """Place a perpendicular plane at the highest-density arclength bin."""
        if not math.isfinite(voxel_size_nm) or voxel_size_nm <= 0:
            raise ValueError("voxel_size_nm must be a finite positive number")
        spline_points = np.asarray(spline_points, dtype=float)
        if (
            spline_points.ndim != 2
            or spline_points.shape[1] != 3
            or len(spline_points) < 2
            or not np.isfinite(spline_points).all()
        ):
            raise ValueError("spline_points must be a finite array with shape (N, 3), N >= 2")
        counts, edges = BushesamongTrees._histogram_1d(vertex_projection, bin_size_nm)
        mode_index = int(np.argmax(counts))
        mode_s_nm = float((edges[mode_index] + edges[mode_index + 1]) / 2.0)
        spline_points = np.asarray(spline_points, dtype=float)
        spline_length_nm = BushesamongTrees._spline_length_nm(spline_points, voxel_size_nm)
        mode_s_nm = min(mode_s_nm, spline_length_nm)
        return BushesamongTrees.get_plane(
            spline_points,
            mode_s_nm,
            voxel_size_nm=voxel_size_nm,
        )

    @staticmethod
    def get_plane(
        spline_points: np.ndarray,
        origin_s_nm: float,
        *,
        voxel_size_nm: float,
    ) -> SplinePlaneFrame:
        """Build a plane frame normal to the spline tangent at ``origin_s_nm``."""
        origin, tangent = BushesamongTrees._point_and_tangent_at_arclength(
            spline_points,
            origin_s_nm,
            voxel_size_nm,
        )
        return BushesamongTrees._make_plane_frame(origin, tangent, origin_s_nm)

    @staticmethod
    def project_vertices_to_plane(
        vertex_projection: pd.DataFrame,
        plane: SplinePlaneFrame,
        *,
        voxel_size_nm: float,
    ) -> pd.DataFrame:
        """Project source vertices into a plane's local nanometre coordinates."""
        if not math.isfinite(voxel_size_nm) or voxel_size_nm <= 0:
            raise ValueError("voxel_size_nm must be a finite positive number")
        required = {"vertex_index", "x_native", "y_native", "z_native"}
        missing = required - set(vertex_projection.columns)
        if missing:
            raise ValueError(f"vertex_projection is missing columns: {sorted(missing)}")
        source_xyz = vertex_projection[
            ["x_native", "y_native", "z_native"]
        ].to_numpy(dtype=float)
        if not np.isfinite(source_xyz).all():
            raise ValueError("vertex_projection coordinates must all be finite")
        vertex_indices = vertex_projection["vertex_index"].to_numpy()
        if not np.issubdtype(vertex_indices.dtype, np.integer):
            raise ValueError("vertex_projection vertex_index values must be integers")
        offsets_nm = (source_xyz - plane.origin_xyz) * voxel_size_nm
        plane_u_nm = offsets_nm @ plane.axis_u_xyz
        plane_v_nm = offsets_nm @ plane.axis_v_xyz
        plane_offset_nm = offsets_nm @ plane.tangent_xyz
        projected_xyz = (
            plane.origin_xyz
            + plane_u_nm[:, None] / voxel_size_nm * plane.axis_u_xyz
            + plane_v_nm[:, None] / voxel_size_nm * plane.axis_v_xyz
        )
        return pd.DataFrame(
            {
                "vertex_index": vertex_projection["vertex_index"].to_numpy(),
                "plane_u_nm": plane_u_nm,
                "plane_v_nm": plane_v_nm,
                "plane_offset_nm": plane_offset_nm,
                "projected_x_native": projected_xyz[:, 0],
                "projected_y_native": projected_xyz[:, 1],
                "projected_z_native": projected_xyz[:, 2],
            }
        )

    @staticmethod
    def get_aliasing_error_from_hist(
        mesh_vertices: np.ndarray,
        vertex_indices_by_column: Mapping[ColumnKey, np.ndarray],
        plane_by_column: Mapping[ColumnKey, SplinePlaneFrame],
        voxel_size_nm: float,
        *,
        bin_size_nm: float = 100.0,
    ) -> AliasingResult:
        """Compare selected column clouds using normalized 2D histogram overlap.

        Each pair is projected to a plane through the midpoint of its spline
        origins, with a normal from their aligned local tangents. Scores are
        histogram intersections of normalized counts, between zero and one.
        """
        if not math.isfinite(bin_size_nm) or bin_size_nm <= 0:
            raise ValueError("bin_size_nm must be a finite positive number")
        if not math.isfinite(voxel_size_nm) or voxel_size_nm <= 0:
            raise ValueError("voxel_size_nm must be a finite positive number")
        column_keys = tuple(vertex_indices_by_column)
        if len(column_keys) < 2:
            raise ValueError("At least two columns are required for an aliasing comparison")
        if set(column_keys) != set(plane_by_column):
            raise ValueError("vertex_indices_by_column and plane_by_column keys must match")
        vertices = np.asarray(mesh_vertices, dtype=float)
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or len(vertices) == 0
            or not np.isfinite(vertices).all()
        ):
            raise ValueError("mesh_vertices must be a finite array with shape (N, 3)")

        normalized_indices: dict[tuple[object, object, str], np.ndarray] = {}
        for key in column_keys:
            raw_indices = np.asarray(vertex_indices_by_column[key])
            if raw_indices.ndim != 1 or not np.issubdtype(raw_indices.dtype, np.integer):
                raise ValueError(f"Vertex indices for {key!r} must be a 1D integer array")
            indices = raw_indices.astype(np.intp, copy=False)
            if (
                len(indices) == 0
                or indices.min() < 0
                or indices.max() >= len(vertices)
            ):
                raise ValueError(f"Column {key!r} must have valid, non-empty vertex indices")
            normalized_indices[key] = np.unique(indices)

        def axial_neighbors(
            first: tuple[object, object, str],
            second: tuple[object, object, str],
        ) -> bool:
            if first[2] != second[2]:
                return False
            try:
                delta = (
                    float(second[0]) - float(first[0]),
                    float(second[1]) - float(first[1]),
                )
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "Axial neighbor detection requires numeric hex1 and hex2 coordinates"
                ) from error
            return any(
                math.isclose(delta[0], dx, abs_tol=1e-8)
                and math.isclose(delta[1], dy, abs_tol=1e-8)
                for dx, dy in (
                    (1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)
                )
            )

        def pair_frame(
            first: SplinePlaneFrame,
            second: SplinePlaneFrame,
        ) -> SplinePlaneFrame:
            second_tangent = second.tangent_xyz.copy()
            if np.dot(first.tangent_xyz, second_tangent) < 0:
                second_tangent *= -1
            normal = first.tangent_xyz + second_tangent
            if np.linalg.norm(normal) <= np.finfo(float).eps:
                normal = first.tangent_xyz
            return BushesamongTrees._make_plane_frame(
                (first.origin_xyz + second.origin_xyz) / 2.0,
                normal,
                0.0,
            )

        matrix_values = np.eye(len(column_keys), dtype=float)
        neighbor_records: list[dict[str, object]] = []
        for first_index in range(len(column_keys)):
            for second_index in range(first_index + 1, len(column_keys)):
                first_key = column_keys[first_index]
                second_key = column_keys[second_index]
                frame = pair_frame(
                    plane_by_column[first_key],
                    plane_by_column[second_key],
                )
                pair_indices = (
                    normalized_indices[first_key],
                    normalized_indices[second_key],
                )
                pair_points = [
                    np.column_stack(
                        (
                            (vertices[indices] - frame.origin_xyz)
                            @ frame.axis_u_xyz
                            * voxel_size_nm,
                            (vertices[indices] - frame.origin_xyz)
                            @ frame.axis_v_xyz
                            * voxel_size_nm,
                        )
                    )
                    for indices in pair_indices
                ]
                combined = np.vstack(pair_points)
                lower = np.floor(combined.min(axis=0) / bin_size_nm) * bin_size_nm
                upper = np.ceil(combined.max(axis=0) / bin_size_nm) * bin_size_nm
                upper = np.maximum(upper, lower + bin_size_nm)
                x_edges = np.arange(lower[0], upper[0] + bin_size_nm, bin_size_nm)
                y_edges = np.arange(lower[1], upper[1] + bin_size_nm, bin_size_nm)
                first_hist, _, _ = np.histogram2d(
                    pair_points[0][:, 0],
                    pair_points[0][:, 1],
                    bins=(x_edges, y_edges),
                )
                second_hist, _, _ = np.histogram2d(
                    pair_points[1][:, 0],
                    pair_points[1][:, 1],
                    bins=(x_edges, y_edges),
                )
                first_hist /= first_hist.sum()
                second_hist /= second_hist.sum()
                score = float(np.minimum(first_hist, second_hist).sum())
                matrix_values[first_index, second_index] = score
                matrix_values[second_index, first_index] = score
                if axial_neighbors(first_key, second_key):
                    neighbor_records.append(
                        {
                            "column_a": first_key,
                            "column_b": second_key,
                            "histogram_intersection": score,
                        }
                    )

        key_index = pd.MultiIndex.from_tuples(column_keys, names=("hex1", "hex2", "hemi"))
        all_pairs_matrix = pd.DataFrame(
            matrix_values,
            index=key_index,
            columns=key_index,
        )
        neighbor_scores = pd.DataFrame.from_records(
            neighbor_records,
            columns=("column_a", "column_b", "histogram_intersection"),
        )
        summary_records = []
        for key in column_keys:
            scores = [
                float(record["histogram_intersection"])
                for record in neighbor_records
                if record["column_a"] == key or record["column_b"] == key
            ]
            summary_records.append(
                {
                    "column_key": key,
                    "neighbor_count": len(scores),
                    "mean_neighbor_overlap": float(np.mean(scores)) if scores else np.nan,
                    "max_neighbor_overlap": float(np.max(scores)) if scores else np.nan,
                }
            )
        return AliasingResult(
            neighbor_scores=neighbor_scores,
            all_pairs_matrix=all_pairs_matrix,
            per_column_summary=pd.DataFrame.from_records(summary_records),
        )

    @staticmethod
    def find_horizontal_bush_boundary(
        plane_projection: pd.DataFrame,
        *,
        eps_nm: float = 500.0,
        min_samples: int = 10,
        origin_uv_nm: tuple[float, float] = (0.0, 0.0),
        max_origin_dist_nm: float | None = 1000.0,
    ) -> HorizontalBushBoundary:
        """Select the largest DBSCAN cluster within ``max_origin_dist_nm`` of the spline origin."""
        if not math.isfinite(eps_nm) or eps_nm <= 0:
            raise ValueError("eps_nm must be a finite positive number")
        if min_samples < 1:
            raise ValueError("min_samples must be at least 1")
        if max_origin_dist_nm is not None and (
            not math.isfinite(max_origin_dist_nm) or max_origin_dist_nm < 0
        ):
            raise ValueError("max_origin_dist_nm must be None or a finite non-negative number")

        required = {"vertex_index", "plane_u_nm", "plane_v_nm"}
        missing = required - set(plane_projection.columns)
        if missing:
            raise ValueError(f"plane_projection is missing columns: {sorted(missing)}")

        points = plane_projection[["plane_u_nm", "plane_v_nm"]].to_numpy(dtype=float)
        origin = np.asarray(origin_uv_nm, dtype=float)
        if len(points) == 0 or not np.isfinite(points).all():
            raise ValueError("plane_projection must contain finite 2D points")
        if origin.shape != (2,) or not np.isfinite(origin).all():
            raise ValueError("origin_uv_nm must be a finite 2D coordinate")

        vertex_indices = plane_projection["vertex_index"].to_numpy()
        if not np.issubdtype(vertex_indices.dtype, np.integer):
            raise ValueError("plane_projection vertex_index values must be integers")
        labels = DBSCAN(eps=eps_nm, min_samples=min_samples).fit_predict(points)
        candidate_labels = [int(lbl) for lbl in np.unique(labels) if lbl >= 0]

        def _noise_fallback() -> HorizontalBushBoundary:
            noise_mask = labels == -1
            return HorizontalBushBoundary(
                selected_vertex_indices=plane_projection.loc[
                    noise_mask, "vertex_index"
                ].to_numpy(dtype=np.intp),
                selected_points_uv_nm=points[noise_mask].copy(),
                labels=labels,
                selected_label=-1,
            )

        if not candidate_labels:
            return _noise_fallback()

        # Compute size and minimum distance to spline origin for each cluster
        cluster_metrics: list[tuple[int, int, float]] = []
        for lbl in candidate_labels:
            pts_lbl = points[labels == lbl]
            size = len(pts_lbl)
            min_dist = float(np.linalg.norm(pts_lbl - origin, axis=1).min())
            cluster_metrics.append((lbl, size, min_dist))

        # Filter out neighboring-column artifacts beyond max_origin_dist_nm
        if max_origin_dist_nm is not None:
            in_range = [m for m in cluster_metrics if m[2] <= max_origin_dist_nm]
            if not in_range:
                return _noise_fallback()
        else:
            in_range = cluster_metrics

        # Order by largest vertex count first, breaking ties by closest proximity to origin
        selected_label, _, _ = max(in_range, key=lambda m: (m[1], -m[2]))

        selected_mask = labels == selected_label
        return HorizontalBushBoundary(
            selected_vertex_indices=plane_projection.loc[
                selected_mask, "vertex_index"
            ].to_numpy(dtype=np.intp),
            selected_points_uv_nm=points[selected_mask].copy(),
            labels=labels,
            selected_label=selected_label, # denotes which cluster is selected
        )

    @staticmethod
    def get_bush_from_boundaries(
        horizontal_boundary: HorizontalBushBoundary,
        vertical_boundary: VerticalBushBoundary,
        neuron: MeshNeuron,
        vertex_projection: pd.DataFrame | None = None,
    ) -> BushMeshResult:
        """Crop a mesh to the bush boundary, retaining only fully enclosed faces.

        Accepts either a pre-filtered subset DataFrame (such as ``close``, where
        vertical bounds were already applied before DBSCAN) or a full-mesh
        ``vertex_projection`` DataFrame. The source mesh is not modified.
        """
        vertices = np.asarray(neuron.vertices, dtype=float)
        faces = np.asarray(neuron.faces)
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or not np.isfinite(vertices).all()
        ):
            raise ValueError("neuron.vertices must be a finite array with shape (N, 3)")
        if (
            faces.ndim != 2
            or faces.shape[1] != 3
            or not np.issubdtype(faces.dtype, np.integer)
        ):
            raise ValueError("neuron.faces must be an integer array with shape (M, 3)")
        if len(faces) == 0 or faces.min() < 0 or faces.max() >= len(vertices):
            raise ValueError("neuron.faces must reference valid, non-empty vertices")

        raw_selected_horizontal = np.asarray(horizontal_boundary.selected_vertex_indices)
        if raw_selected_horizontal.ndim != 1 or not np.issubdtype(
            raw_selected_horizontal.dtype,
            np.integer,
        ):
            raise ValueError("horizontal boundary vertex indices must be a 1D integer array")
        selected_horizontal = raw_selected_horizontal.astype(np.intp, copy=False)
        if len(selected_horizontal) and (
            selected_horizontal.min() < 0 or selected_horizontal.max() >= len(vertices)
        ):
            raise ValueError("horizontal boundary contains invalid source vertex indices")

        selected_vertex_mask = np.zeros(len(vertices), dtype=bool)
        selected_vertex_mask[selected_horizontal] = True

        # If a subset (e.g. `close`) or full projection DataFrame is provided, also enforce vertical bounds
        if vertex_projection is not None:
            required = {"vertex_index", "arclength_nm"}
            missing = required - set(vertex_projection.columns)
            if missing:
                raise ValueError(f"vertex_projection is missing columns: {sorted(missing)}")

            v_idx = vertex_projection["vertex_index"].to_numpy(dtype=np.intp)
            arc_nm = vertex_projection["arclength_nm"].to_numpy(dtype=float)
            if len(v_idx) and (v_idx.min() < 0 or v_idx.max() >= len(vertices)):
                raise ValueError("vertex_projection contains out-of-range vertex indices")
            if not np.isfinite(arc_nm).all():
                raise ValueError("vertex_projection arclength values must all be finite")

            in_vertical = (arc_nm >= vertical_boundary.lower_s_nm) & (
                arc_nm <= vertical_boundary.upper_s_nm
            )
            vertical_mask = np.zeros(len(vertices), dtype=bool)
            vertical_mask[v_idx[in_vertical]] = True
            selected_vertex_mask &= vertical_mask

        # Retain only faces where all 3 vertices belong to the selected bush subset
        selected_face_mask = selected_vertex_mask[faces].all(axis=1)
        source_face_indices = np.flatnonzero(selected_face_mask)
        if len(source_face_indices) == 0:
            empty_mesh = navis.MeshNeuron(
                (
                    np.empty((0, 3), dtype=vertices.dtype),
                    np.empty((0, 3), dtype=np.int32),
                ),
                id=neuron.id,
                name=f"{neuron.name or 'mesh'}_bush",
                units=neuron.units,
                process=False,
            )
            return BushMeshResult(
                mesh=empty_mesh,
                source_vertex_indices=np.empty(0, dtype=np.intp),
                source_face_indices=np.empty(0, dtype=np.intp),
                discarded_vertex_count=len(vertices),
            )

        selected_faces = faces[source_face_indices]
        source_vertex_indices = np.unique(selected_faces)
        local_faces = np.searchsorted(source_vertex_indices, selected_faces)
        cropped_mesh = navis.MeshNeuron(
            (
                vertices[source_vertex_indices].copy(),
                local_faces.astype(np.int32, copy=False),
            ),
            id=neuron.id,
            name=f"{neuron.name or 'mesh'}_bush",
            units=neuron.units,
            process=False,
        )
        return BushMeshResult(
            mesh=cropped_mesh,
            source_vertex_indices=source_vertex_indices,
            source_face_indices=source_face_indices,
            discarded_vertex_count=len(vertices) - len(source_vertex_indices),
        )


class NeuronProcessing:
    """Handle neuron annotations, ROI selection, and ROI geometry processing.

    Build an ROI hull once with :meth:`build_roi_hull`, then pass its result to
    :meth:`clip_neuron_to_roi` for vertex subsetting or
    :meth:`intersect_neuron_with_roi` for a closed-solid Boolean intersection.

    Example:
        roi_result = processing.build_roi_hull("ME_R_layer_03")
        subset = processing.clip_neuron_to_roi(neuron, roi_result)
        solid_intersection = processing.intersect_neuron_with_roi(
            neuron, roi_result
        )

    Args:
        base_res: Nanometers represented by one native coordinate unit.
        client: Optional neuPrint client retained for ROI selection and fitting.
    """

    def __init__(
        self,
        base_res: float = 8.0,
        client: Client | None = None,
    ) -> None:
        # Each mesh vertex position is stored in native dataset units, while the
        # scientific thresholds and area metrics are reported in nanometres. This
        # conversion factor keeps the comparison logic consistent across both.
        self.base_res = base_res
        self.client = client

    def _resolve_neuprint_client(self, client: Client | None) -> Client:
        resolved_client = client if client is not None else self.client
        if resolved_client is None:
            raise ValueError(
                "An initialized neuPrint client is required for ROI operations"
            )
        return resolved_client

    def get_available_rois(self, client: Client | None = None) -> list[str]:
        """Return every ROI name exposed by the selected neuPrint dataset."""
        resolved_client = self._resolve_neuprint_client(client)
        roi_names = getattr(resolved_client, "all_rois", None)
        if not isinstance(roi_names, (list, tuple, set)):
            raise TypeError("neuPrint client must expose its dataset ROI names")
        if any(not isinstance(name, str) or not name.strip() for name in roi_names):
            raise TypeError("neuPrint ROI names must be non-empty strings")
        return sorted(set(roi_names))

    def select_roi(
        self,
        roi_name: str | None = None,
        *,
        client: Client | None = None,
        input_fn: Callable[[str], str] = input,
    ) -> str:
        """Validate an explicit ROI or prompt from all dataset ROI names.

        The interactive prompt accepts an exact name or a case-insensitive
        substring. Ambiguous searches show a numbered shortlist, and subsequent
        substring searches narrow that shortlist. No ROI prefix or layer-name
        filtering is applied.
        """
        roi_names = self.get_available_rois(client)
        if not roi_names:
            raise ValueError("The selected neuPrint dataset exposes no ROI names")
        if roi_name is not None:
            if not isinstance(roi_name, str) or not roi_name.strip():
                raise ValueError("roi_name must be a non-empty string or None")
            selected_roi = roi_name.strip()
            if selected_roi not in roi_names:
                raise ValueError(
                    f"ROI {selected_roi!r} is not available in the selected dataset"
                )
            return selected_roi

        while True:
            query = input_fn(
                f"Enter an exact ROI name or a search substring "
                f"({len(roi_names)} ROIs available): "
            ).strip()
            if query in roi_names:
                return query
            matches = [
                name for name in roi_names if query.casefold() in name.casefold()
            ]
            if not matches:
                print(f"No ROI names match {query!r}.")
                continue
            if len(matches) == 1:
                return matches[0]

            displayed_matches = matches[:_ROI_SELECTION_DISPLAY_LIMIT]
            print(f"{len(matches)} matching ROIs:")
            for index, name in enumerate(displayed_matches, start=1):
                print(f"{index}. {name}")
            if len(matches) > len(displayed_matches):
                print(
                    f"Showing the first {len(displayed_matches)}; "
                    "refine the search to see other matches."
                )
            selection = input_fn(
                "Select a listed number or exact ROI name, or enter a substring "
                "to refine these matches: "
            ).strip()
            if selection in matches:
                return selection
            try:
                index = int(selection)
            except ValueError:
                refined_matches = [
                    name
                    for name in matches
                    if selection.casefold() in name.casefold()
                ]
                if len(refined_matches) == 1:
                    return refined_matches[0]
                if refined_matches:
                    roi_names = refined_matches
                    print(f"Search narrowed to {len(roi_names)} ROIs.")
                else:
                    roi_names = matches
                    print(f"No matching ROI names contain {selection!r}.")
                continue
            if 1 <= index <= len(displayed_matches):
                return displayed_matches[index - 1]
            print(f"Enter a number from 1 to {len(displayed_matches)}.")
            roi_names = matches

    def build_roi_hull(
        self,
        roi_name: str | None = None,
        *,
        client: Client | None = None,
        input_fn: Callable[[str], str] = input,
        n_surface_samples: int = 25_000,
        max_input_points: int = 35_000,
        alpha_fractions: Sequence[float] = DEFAULT_ALPHA_FRACTIONS,
        random_seed: int = 0,
    ) -> ROIHullResult:
        """Select any dataset ROI and fit its Open3D alpha-shape envelope.

        Pass an ROI name to select it directly, or leave ``roi_name`` unset to
        search all names interactively. Reuse the result for vertex subsetting
        or Boolean intersection.
        """
        resolved_client = self._resolve_neuprint_client(client)
        selected_roi = self.select_roi(
            roi_name,
            client=resolved_client,
            input_fn=input_fn,
        )
        source_volume = neu.fetch_roi(selected_roi, client=resolved_client)
        source_mesh = trimesh.Trimesh(
            vertices=np.asarray(source_volume.vertices, dtype=np.float64),
            faces=np.asarray(source_volume.faces, dtype=np.int64),
            process=False,
        )
        fit = fit_open3d_concave_hull(
            source_mesh,
            n_surface_samples=n_surface_samples,
            max_input_points=max_input_points,
            alpha_fractions=alpha_fractions,
            random_seed=random_seed,
        )
        source_units = getattr(source_volume, "units", None)
        return ROIHullResult(
            roi_name=selected_roi,
            source_volume=source_volume,
            source_mesh=source_mesh,
            units=str(source_units) if source_units is not None else None,
            fit=fit,
        )

    def save_roi_hull(
        self,
        roi_result: ROIHullResult,
        path: str | Path,
    ) -> Path:
        """Save a complete ``ROIHullResult`` to a local pickle file."""
        self._validated_roi_hull(roi_result)
        output_path = Path(path)
        if not output_path.name:
            raise ValueError("path must include a filename")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with output_path.open("wb") as handle:
                pickle.dump(roi_result, handle, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as exc:
            raise ValueError(
                f"Failed to save ROI hull for {roi_result.roi_name!r} "
                f"to {output_path}: {exc}"
            ) from exc
        if not output_path.is_file():
            raise RuntimeError(
                f"ROI hull save did not create a file at {output_path}"
            )
        return output_path

    def load_roi_hull(self, path: str | Path) -> ROIHullResult:
        """Load a saved ``ROIHullResult`` from a local pickle file."""
        input_path = Path(path)
        if not input_path.is_file():
            raise FileNotFoundError(f"Saved ROI hull file not found: {input_path}")
        target_prefix = "src." if ROIHullResult.__module__.startswith("src.") else ""

        class _ROIHullUnpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str):
                if module in {"mainproc", "roi_hull"} and target_prefix:
                    module = f"{target_prefix}{module}"
                elif module in {"src.mainproc", "src.roi_hull"} and not target_prefix:
                    module = module.removeprefix("src.")
                return super().find_class(module, name)

        try:
            with input_path.open("rb") as handle:
                roi_result = _ROIHullUnpickler(handle).load()
        except Exception as exc:
            raise ValueError(
                f"Failed to load ROI hull from {input_path}: {exc}"
            ) from exc
        if not isinstance(roi_result, ROIHullResult):
            raise TypeError(
                f"Expected ROIHullResult in {input_path}, "
                f"got {type(roi_result).__name__}"
            )
        self._validated_roi_hull(roi_result)
        return roi_result

    @staticmethod
    def _validated_roi_hull(roi_result: ROIHullResult) -> trimesh.Trimesh:
        if not isinstance(roi_result, ROIHullResult):
            raise TypeError("roi_result must be an ROIHullResult from build_roi_hull")
        if not roi_result.fit.accepted:
            raise ValueError(
                f"ROI hull for {roi_result.roi_name!r} failed validation; "
                "clipping is disabled"
            )
        if not roi_result.fit.mesh.is_volume:
            raise ValueError(
                f"ROI hull for {roi_result.roi_name!r} is not a valid closed volume"
            )
        return roi_result.fit.mesh

    def clip_neuron_to_roi(
        self,
        neuron: MeshNeuron,
        roi_result: ROIHullResult,
    ) -> MeshNeuron:
        """Subset a neuron to vertices/faces inside an accepted ROI hull."""
        roi_mesh = self._validated_roi_hull(roi_result)
        if not isinstance(neuron, MeshNeuron):
            raise TypeError("neuron must be a navis MeshNeuron")
        roi_volume = navis.Volume(
            vertices=np.asarray(roi_mesh.vertices, dtype=np.float64),
            faces=np.asarray(roi_mesh.faces, dtype=np.int64),
            name=roi_result.roi_name,
            units=roi_result.units,
        )
        clipped = navis.in_volume(
            neuron,
            roi_volume,
            mode="IN",
            backend="ncollpyde",
            validate=False,
            inplace=False,
        )
        if clipped is None:
            raise RuntimeError(
                f"navis.in_volume returned no mesh for ROI {roi_result.roi_name!r}"
            )
        if not isinstance(clipped, MeshNeuron):
            raise TypeError(
                "navis.in_volume returned an unexpected result type "
                f"{type(clipped).__name__}"
            )
        return clipped

    @staticmethod
    def _select_boolean_engine(
        engine: Literal["blender", "manifold"] | None,
    ) -> Literal["blender", "manifold"]:
        available_engines = set(trimesh.boolean.engines_available)
        if engine is not None:
            if engine not in available_engines:
                raise ValueError(
                    f"Boolean engine {engine!r} is unavailable; "
                    f"available engines: {sorted(available_engines)}"
                )
            return engine
        if "manifold" in available_engines:
            return "manifold"
        if (
            "blender" in available_engines
            and trimesh_blender.exists
        ):
            return "blender"
        raise RuntimeError("No supported trimesh Boolean engine is available")

    def intersect_neuron_with_roi(
        self,
        neuron: MeshNeuron,
        roi_result: ROIHullResult,
        *,
        engine: Literal["blender", "manifold"] | None = None,
    ) -> MeshNeuron:
        """Return the Boolean solid intersection of a neuron and accepted ROI hull.

        Both meshes must be valid closed volumes. An empty intersection is
        returned as an empty ``MeshNeuron`` rather than treated as a failure.
        """
        roi_mesh = self._validated_roi_hull(roi_result)
        if not isinstance(neuron, MeshNeuron):
            raise TypeError("neuron must be a navis MeshNeuron")
        neuron_mesh = trimesh.Trimesh(
            vertices=np.asarray(neuron.vertices, dtype=np.float64),
            faces=np.asarray(neuron.faces, dtype=np.int64),
            process=False,
        )
        if not neuron_mesh.is_volume:
            raise ValueError("Boolean intersection requires a watertight neuron solid")

        selected_engine = self._select_boolean_engine(engine)
        result = trimesh.boolean.intersection(
            [neuron_mesh, roi_mesh],
            engine=selected_engine,
            check_volume=True,
        )
        empty_result = trimesh.Trimesh(
            vertices=np.empty((0, 3), dtype=np.float64),
            faces=np.empty((0, 3), dtype=np.int64),
            process=False,
        )
        if isinstance(result, trimesh.Scene):
            geometries = list(result.geometry.values())
            result = trimesh.util.concatenate(geometries) if geometries else empty_result
        elif result is None:
            result = empty_result
        if not isinstance(result, trimesh.Trimesh):
            raise TypeError(
                "trimesh.boolean.intersection returned an unexpected result type "
                f"{type(result).__name__}"
            )
        return MeshNeuron(
            (
                np.asarray(result.vertices, dtype=np.float64),
                np.asarray(result.faces, dtype=np.int32),
            ),
            id=neuron.id,
            name=f"{neuron.name or 'neuron'}_in_{roi_result.roi_name}",
            units=str(neuron.units),
            process=False,
        )

    def get_neuprint_annotations(
        self, client: Client, criteria: str
    ) -> pd.DataFrame:
        """Fetch neuron annotations from a neuprint server.

        The second value returned by ``neu.fetch_neurons`` (assigned to
        ``syndist``) is discarded. Exceptions are logged and converted to an
        empty DataFrame.

        Args:
            client: An instance of the neuprint Client.
            criteria: Criteria used to filter neurons (for example, a neuron
                type), following neuprint's ``NeuronCriteria`` conventions.

        Returns:
            A DataFrame containing the matching neuron annotations, or an empty
            DataFrame if the request fails. Returns ``None`` without making a
            request when ``client`` is ``None``.
        """

        try:
            if client is not None:
                neurons, syndist = neu.fetch_neurons(criteria=criteria, client=client)
                return neurons
        except Exception as e:
            logging.error(f"Error fetching neuron annotations: {e}")
            return pd.DataFrame()

    def get_neurontype_bybodyid(self, bodyId: int, dataset: pd.DataFrame) -> str:
        """Look up a neuron type in an annotations table.

        Args:
            bodyId: The unique identifier for the neuron.
            dataset: A DataFrame with ``bodyId`` and ``type`` columns.

        Returns:
            The ``type`` value of the first matching row, or a descriptive
            fallback string when no row has the requested ``bodyId``.
        """
        row = dataset[dataset["bodyId"] == bodyId]
        if row.empty:
            return f"No annotation found for bodyId {bodyId}"
        else:
            return row["type"].iloc[0]

    def get_neurons_bytype(
        self, neuron_type: str, dataset: pd.DataFrame
    ) -> pd.DataFrame:
        """Select annotations with an exact neuron-type match.

        Args:
            neuron_type: The neuron type to match against the ``type`` column.
            dataset: The local dataset containing neuron annotations.

        Returns:
            The matching rows, or an empty DataFrame if an exception occurs.
        """
        try:
            neurons = dataset[dataset["type"] == neuron_type]
            return neurons
        except Exception as e:
            logging.error(f"Error fetching local neuron annotations: {e}")
            return pd.DataFrame()

    def get_native_units(self, real_units: float) -> float:
        """Convert a nanometer value to the dataset-native units.

        Args:
            real_units: A distance in nanometers.

        Returns:
            The distance divided by ``base_res``, in native coordinate units.

        Raises:
            TypeError: If ``real_units`` is not numeric.
        """
        return real_units / self.base_res


class NeuronDetection:
    """Find nearby neuPrint neurons using ROI membership and mesh geometry.

    Args:
        client: Initialized neuPrint client for the selected dataset.
        base_res: Nanometers represented by one native mesh coordinate unit.
    """

    def __init__(self, client: Client, base_res: float = 8.0) -> None:
        if client is None:
            raise ValueError("client must be an initialized neuPrint Client")
        self.client = client
        if isinstance(base_res, bool) or not isinstance(base_res, Real):
            raise TypeError("base_res must be a real number")
        self.base_res = float(base_res)
        if not np.isfinite(self.base_res) or self.base_res <= 0:
            raise ValueError("base_res must be finite and strictly positive")

    @staticmethod
    def _mesh_bounds(mesh: MeshNeuron, body_id: int) -> tuple[np.ndarray, np.ndarray]:
        """Return validated native-coordinate AABB bounds for a triangle mesh."""
        vertices = np.asarray(mesh.vertices, dtype=float)
        faces = np.asarray(mesh.faces)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
            raise ValueError(f"Mesh for body_id {body_id} must have nonempty (n, 3) vertices")
        if not np.isfinite(vertices).all():
            raise ValueError(f"Mesh for body_id {body_id} has non-finite vertices")
        if (
            faces.ndim != 2
            or faces.shape[1] != 3
            or not np.issubdtype(faces.dtype, np.integer)
            or not len(faces)
        ):
            raise ValueError(f"Mesh for body_id {body_id} must have triangular faces")
        if faces.min() < 0 or faces.max() >= len(vertices):
            raise ValueError(f"Mesh for body_id {body_id} has invalid face indices")
        return vertices.min(axis=0), vertices.max(axis=0)

    @staticmethod
    def _aabb_distance(
        bounds_a: tuple[np.ndarray, np.ndarray],
        bounds_b: tuple[np.ndarray, np.ndarray],
    ) -> float:
        """Return the lower-bound distance between two native-coordinate AABBs."""
        min_a, max_a = bounds_a
        min_b, max_b = bounds_b
        gap = np.maximum(np.maximum(min_a - max_b, min_b - max_a), 0.0)
        return float(np.linalg.norm(gap))

    @staticmethod
    def _collision_manager(mesh: MeshNeuron, body_id: int) -> CollisionManager:
        """Build an FCL-backed collision manager for a validated neuron mesh."""
        vertices = np.asarray(mesh.vertices, dtype=float)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        triangle_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        manager = CollisionManager()
        manager.add_object(str(body_id), triangle_mesh)
        return manager

    def _get_intersecting_rois(self, body_id: int) -> list[str]:
        """Fetch geometric ROI flags directly from the source Neuron node."""
        query = (
            "MATCH (n:Neuron) "
            f"WHERE n.bodyId = {body_id} "
            "RETURN n AS neuron"
        )
        neuron_rows = self.client.fetch_custom(query)
        if not isinstance(neuron_rows, pd.DataFrame) or "neuron" not in neuron_rows:
            raise ValueError("neuPrint source-neuron query returned an invalid result")
        if len(neuron_rows) != 1:
            raise ValueError(
                f"Expected one neuPrint neuron for body ID {body_id}; "
                f"received {len(neuron_rows)}"
            )
        neuron_properties = neuron_rows.iloc[0]["neuron"]
        if not isinstance(neuron_properties, Mapping):
            raise TypeError("neuPrint source-neuron properties must be a mapping")

        rois = getattr(self.client, "all_rois", None)
        if not isinstance(rois, (list, tuple, set)):
            raise TypeError("neuPrint client must expose its dataset ROI names")
        return sorted(
            roi
            for roi in rois
            if isinstance(roi, str) and bool(neuron_properties.get(roi, False))
        )

    def find_nearby_neurons(
        self,
        bodyId: int,
        threshold_nm: float | None = None,
    ) -> pd.DataFrame:
        """Rank neurons sharing any source ROI by exact mesh-surface distance.

        If ``threshold_nm`` is supplied, it is an inclusive maximum distance.
        Otherwise, every candidate neuron in the source neuron's ROI union is
        ranked. The returned DataFrame has ``bodyId`` and ``distance_nm``
        columns and is sorted by distance, then body ID. Candidate meshes are
        fetched in batches; their AABBs are computed locally, so the bounds
        prune exact FCL queries but do not reduce mesh-download volume.
        """
        empty_results = pd.DataFrame(
            {
                "bodyId": pd.Series(dtype="int64"),
                "distance_nm": pd.Series(dtype="float64"),
            }
        )
        if isinstance(bodyId, bool) or not isinstance(bodyId, Integral):
            raise TypeError("bodyId must be an integer")
        source_id = int(bodyId)
        if source_id < 0:
            raise ValueError("bodyId must be non-negative")

        threshold_native: float | None = None
        if threshold_nm is not None:
            if isinstance(threshold_nm, bool) or not isinstance(threshold_nm, Real):
                raise TypeError("threshold_nm must be a real number or None")
            threshold = float(threshold_nm)
            if not np.isfinite(threshold) or threshold < 0:
                raise ValueError("threshold_nm must be finite and non-negative")
            threshold_native = threshold / self.base_res

        source_rois = self._get_intersecting_rois(source_id)
        result_columns = ["bodyId", "distance_nm"]
        if not source_rois:
            return empty_results

        criteria = NeuronCriteria(rois=source_rois, roi_req="any")
        candidates = neu.fetch_neurons(
            criteria=criteria,
            client=self.client,
            omit_rois=True,
            returned_columns=["bodyId"],
        )
        if not isinstance(candidates, pd.DataFrame):
            raise TypeError("neuPrint ROI query must return a pandas DataFrame")
        if "bodyId" not in candidates:
            raise ValueError("neuPrint ROI query did not return bodyId values")
        candidate_id_set: set[int] = set()
        for candidate_id in candidates["bodyId"].dropna():
            if isinstance(candidate_id, bool) or not isinstance(candidate_id, Integral):
                raise TypeError("neuPrint ROI query returned a non-integer bodyId")
            candidate_id_set.add(int(candidate_id))
        candidate_ids = sorted(candidate_id_set - {source_id})
        if not candidate_ids:
            return empty_results

        source_meshes = preproc.fetch_mesh_via_neuprint(
            self.client,
            [source_id],
            lod=0,
            with_synapses=False,
        )
        source_mesh_by_id = {
            int(neuron.id): neuron for neuron in source_meshes.neurons
        }
        if source_id not in source_mesh_by_id:
            raise ValueError(f"neuPrint did not return a mesh for body ID {source_id}")
        source_mesh = source_mesh_by_id[source_id]
        source_bounds = self._mesh_bounds(source_mesh, source_id)
        source_manager = self._collision_manager(source_mesh, source_id)
        rows: list[tuple[int, float]] = []
        for start in range(0, len(candidate_ids), _NEURON_MESH_FETCH_BATCH_SIZE):
            candidate_batch = candidate_ids[
                start : start + _NEURON_MESH_FETCH_BATCH_SIZE
            ]
            fetched_meshes = preproc.fetch_mesh_via_neuprint(
                self.client,
                candidate_batch,
                lod=0,
                with_synapses=False,
            )
            mesh_by_id = {int(neuron.id): neuron for neuron in fetched_meshes.neurons}
            missing_ids = sorted(set(candidate_batch) - mesh_by_id.keys())
            if missing_ids:
                raise ValueError(
                    f"neuPrint did not return meshes for body IDs {missing_ids}"
                )

            for candidate_id in candidate_batch:
                candidate_mesh = mesh_by_id[candidate_id]
                candidate_bounds = self._mesh_bounds(candidate_mesh, candidate_id)
                bounds_distance = self._aabb_distance(source_bounds, candidate_bounds)
                if threshold_native is not None and bounds_distance > threshold_native:
                    continue

                candidate_manager = self._collision_manager(
                    candidate_mesh, candidate_id
                )
                distance_native = float(
                    source_manager.min_distance_other(candidate_manager)
                )
                if not np.isfinite(distance_native) or distance_native < 0:
                    raise ValueError(
                        f"FCL returned an invalid surface distance for body ID {candidate_id}"
                    )
                distance_nm = distance_native * self.base_res
                if threshold_nm is None or distance_nm <= float(threshold_nm):
                    rows.append((candidate_id, distance_nm))

        results = pd.DataFrame(rows, columns=result_columns)
        if results.empty:
            return empty_results
        return results.sort_values(
            ["distance_nm", "bodyId"], kind="stable"
        ).reset_index(drop=True)


class NeuronComp(NeuronProcessing):
    """Contact calculations for neuron meshes using a single unified body-ID mapping.

    All meshes are stored in a single ``body_id -> MeshNeuron`` dictionary
    (``self.neurons``). Pairwise comparisons pass two body IDs (``body_id_a``,
    ``body_id_b``) into methods that resolve both against the same underlying
    mappings.

    Mesh coordinates are stored in dataset-native units. ``base_res`` converts
    between those units and nanometers for length- and area-based methods.

    Args:
        neurons: Mapping of body IDs to ``navis.MeshNeuron`` objects.
        load_dir: If ``True``, load meshes from ``meshdirs`` via ``preproc``.
        meshdirs: Directories containing numeric-ID ``.obj`` meshes. Their
            meshes are merged into the unified ``neurons`` mapping.
        wrap_as_meshneuron: If ``True`` when loading from disk, wrap loaded
            mesh data into ``navis.MeshNeuron`` instances.
        same_type: Whether comparisons between cohorts are within-type /
            unordered pairs (used by batch generation).
        run_conf: Optional runtime configuration object.
        base_res: Nanometers represented by one native coordinate unit.
            Defaults to ``8.0`` nm.
    """

    def __init__(
        self,
        neurons: Mapping[int, navis.MeshNeuron] | None = None,
        *,
        load_dir: bool = False,
        meshdirs: list[Path] | None = None,
        wrap_as_meshneuron: bool = True,
        same_type: bool = False,
        run_conf: RunConfig | None = None,
        base_res: float = 8.0,
    ) -> None:
        self.base_res = self._validate_positive_finite(base_res, "base_res")
        self.same_type = same_type
        self.run_conf = run_conf

        merged_neurons: dict[int, navis.MeshNeuron] = {}
        raw_verts_override: dict[int, np.ndarray] = {}

        if load_dir:
            if meshdirs is None:
                raise ValueError("meshdirs is required when load_dir=True")
            loaded_neurons, loaded_verts = self._load_from_directories(
                meshdirs=meshdirs,
                wrap_as_meshneuron=wrap_as_meshneuron,
            )
            merged_neurons.update(loaded_neurons)
            raw_verts_override.update(loaded_verts)

        if neurons:
            if not isinstance(neurons, Mapping):
                raise TypeError("neurons must be a mapping of body_id -> MeshNeuron")
            for bid, mesh in neurons.items():
                key = int(bid)
                if not isinstance(mesh, navis.MeshNeuron):
                    raise TypeError(
                        f"Expected navis.MeshNeuron for body_id {key}, got {type(mesh).__name__}"
                    )
                merged_neurons[key] = mesh
                raw_verts_override.pop(key, None)

        if not merged_neurons:
            raise ValueError(
                "No neurons provided: pass `neurons` or set `load_dir=True` with `meshdirs`."
            )

        self.neurons: dict[int, navis.MeshNeuron] = merged_neurons
        self._vertices: dict[int, np.ndarray] = {}
        self._bounds: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._trees: dict[int, Any] = {}

        self._rebuild_caches(raw_verts_override=raw_verts_override)

    # ------------------------------------------------------------------
    # Loading & Wrapping Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def wrap_mesh_as_neuron(
        body_id: int,
        vertices: np.ndarray,
        faces: np.ndarray | None = None,
        *,
        units: str | None = None,
    ) -> navis.MeshNeuron:
        """Wrap raw mesh arrays (e.g., from a manually loaded ``.obj``) in a ``MeshNeuron``."""
        verts_arr = np.asarray(vertices, dtype=float)
        faces_arr = (
            np.empty((0, 3), dtype=np.int64)
            if faces is None
            else np.asarray(faces, dtype=np.int64)
        )
        neuron = navis.MeshNeuron({"vertices": verts_arr, "faces": faces_arr}, id=int(body_id))
        if units is not None:
            neuron.units = units
        return neuron

    @classmethod
    def from_obj_dir(
        cls,
        meshdirs: list[Path],
        *,
        same_type: bool = False,
        run_conf: RunConfig | None = None,
        base_res: float = 8.0,
        units: str | None = None,
    ) -> "NeuronComp":
        """Load ``.obj`` files from disk, wrap them in ``navis.MeshNeuron``, and build ``NeuronComp``."""
        if not isinstance(meshdirs, list):
            raise TypeError("meshdirs must be a list of directory paths")
        if not meshdirs:
            raise ValueError("meshdirs must contain at least one directory")

        wrapped: dict[int, navis.MeshNeuron] = {}
        for directory in meshdirs:
            meshpaths = preproc.get_all_mesh_paths(Path(directory))
            verts_by_id = preproc.preload_meshes(meshpaths)
            for bid, verts in verts_by_id.items():
                key = int(bid)
                # If preproc exposes faces per path/id, attach them; otherwise wrap vertices
                faces = None
                if hasattr(preproc, "load_obj_faces"):
                    faces = preproc.load_obj_faces(meshpaths[key]) if isinstance(meshpaths, Mapping) else None
                wrapped[key] = cls.wrap_mesh_as_neuron(key, verts, faces, units=units)

        return cls(
            neurons=wrapped,
            same_type=same_type,
            run_conf=run_conf,
            base_res=base_res,
        )

    def _load_from_directories(
        self,
        meshdirs: list[Path],
        *,
        wrap_as_meshneuron: bool,
    ) -> tuple[dict[int, navis.MeshNeuron], dict[int, np.ndarray]]:
        if not isinstance(meshdirs, list):
            raise TypeError("meshdirs must be a list of directory paths")
        if not meshdirs:
            raise ValueError(
                "meshdirs must contain at least one directory when load_dir=True"
            )

        directories = [Path(directory) for directory in meshdirs]
        if self.same_type:
            unique_directories: list[Path] = []
            seen_directories: set[Path] = set()
            for directory in directories:
                resolved_directory = directory.expanduser().resolve()
                if resolved_directory not in seen_directories:
                    unique_directories.append(directory)
                    seen_directories.add(resolved_directory)
            directories = unique_directories

        neurons_out: dict[int, navis.MeshNeuron] = {}
        verts_out: dict[int, np.ndarray] = {}

        for directory in directories:
            meshpaths = preproc.get_all_mesh_paths(directory)
            verts_map = preproc.preload_meshes(meshpaths)
            for bid, verts in verts_map.items():
                key = int(bid)
                verts_arr = np.asarray(verts, dtype=float)
                if wrap_as_meshneuron:
                    neurons_out[key] = self.wrap_mesh_as_neuron(key, verts_arr)
                else:
                    verts_out[key] = verts_arr

        return neurons_out, verts_out

    def _rebuild_caches(
        self,
        raw_verts_override: dict[int, np.ndarray] | None = None,
    ) -> None:
        """Populate unified vertex, AABB bound, and KDTree caches from ``self.neurons``."""
        overrides = raw_verts_override or {}
        self._vertices = {
            bid: (
                np.asarray(overrides[bid], dtype=float)
                if bid in overrides
                else np.asarray(mesh.vertices, dtype=float)
            )
            for bid, mesh in self.neurons.items()
        }
        self._bounds = preproc.preload_meshbounds(self._vertices)
        self._trees = preproc.preload_meshtrees(self._vertices)
        self._surface_meshes: dict[int, ncollpyde.Volume] = {}

    # ------------------------------------------------------------------
    # Validation & Unified Lookup Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_positive_finite(value: Any, name: str) -> float:
        try:
            num = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be finite and strictly positive") from exc
        if not np.isfinite(num) or num <= 0:
            raise ValueError(f"{name} must be finite and strictly positive")
        return num

    def _check_body_id(self, body_id: int) -> int:
        key = int(body_id)
        if key not in self.neurons or key not in self._vertices:
            raise ValueError(f"body_id {key} not found in NeuronComp mapping")
        return key

    def get_meshneuron(self, body_id: int) -> navis.MeshNeuron:
        """Return the ``MeshNeuron`` for ``body_id`` from the unified mapping."""
        key = self._check_body_id(body_id)
        return self.neurons[key]

    def get_vertices(
        self,
        body_id: int,
        indices: np.ndarray | Sequence[int] | None = None,
    ) -> np.ndarray:
        """Return all vertices for ``body_id``, or a subset selected by ``indices``."""
        key = self._check_body_id(body_id)
        verts = self._vertices[key]
        if indices is None:
            return verts
        idx_arr = np.asarray(indices)
        return verts[idx_arr]

    def set_vertices(self, body_id: int, vertices: np.ndarray) -> None:
        """Update vertices for a single ``body_id`` and refresh its bound and KDTree."""
        key = self._check_body_id(body_id)
        verts_arr = np.asarray(vertices, dtype=float)
        self._vertices[key] = verts_arr
        self._bounds[key] = preproc.preload_meshbounds({key: verts_arr})[key]
        self._trees[key] = preproc.preload_meshtrees({key: verts_arr})[key]
        self._surface_meshes.pop(key, None)

    # ------------------------------------------------------------------
    # Geometric & Contact Methods
    # ------------------------------------------------------------------

    def adjacent_vertex_indices(
        self,
        body_id_a: int,
        body_id_b: int,
        threshold_native: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """ Find vertex indices in ``body_id_a`` and ``body_id_b`` within ``threshold_native``. 
            Uses a non-strict/inclusive distance filter.
        """
        id_a = self._check_body_id(body_id_a)
        id_b = self._check_body_id(body_id_b)

        vertices_a = self._vertices[id_a]
        vertices_b = self._vertices[id_b]

        for name, vertices in (("vertices_a", vertices_a), ("vertices_b", vertices_b)):
            if vertices.ndim != 2 or vertices.shape[1] != 3:
                raise ValueError(f"{name} must have shape (n_vertices, 3)")
            if not np.isfinite(vertices).all():
                raise ValueError(f"{name} must contain only finite coordinates")

        try:
            thresh = float(threshold_native)
        except (TypeError, ValueError) as exc:
            raise TypeError("threshold_native must be numeric") from exc
        if not np.isfinite(thresh) or thresh < 0:
            raise ValueError("threshold_native must be finite and non-negative")

        if len(vertices_a) == 0 or len(vertices_b) == 0:
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)

        tree_a = self._trees[id_a]
        tree_b = self._trees[id_b]

        distance_a, _ = tree_b.query(vertices_a, k=1, distance_upper_bound=thresh)
        distance_b, _ = tree_a.query(vertices_b, k=1, distance_upper_bound=thresh)

        return np.flatnonzero(np.isfinite(distance_a)), np.flatnonzero(
            np.isfinite(distance_b)
        )

    def _get_surface_mesh(self, body_id: int) -> ncollpyde.Volume:
        """Return a cached surface-distance index for a body ID."""
        key = self._check_body_id(body_id)
        if key in self._surface_meshes:
            return self._surface_meshes[key]

        vertices = self._vertices[key]
        faces = np.asarray(self.neurons[key].faces)
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError(f"Mesh for body_id {key} must have triangular faces")
        if not np.issubdtype(faces.dtype, np.integer):
            raise ValueError(f"Faces for body_id {key} must contain integer indices")
        if faces.size == 0:
            raise ValueError(f"Mesh for body_id {key} has no triangular faces")
        if faces.min() < 0 or faces.max() >= len(vertices):
            raise ValueError(f"Faces for body_id {key} contain invalid vertex indices")
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError(f"Vertices for body_id {key} must have shape (n, 3)")
        if not np.isfinite(vertices).all():
            raise ValueError(f"Vertices for body_id {key} must be finite")

        surface_mesh = ncollpyde.Volume(vertices, faces)
        self._surface_meshes[key] = surface_mesh
        return surface_mesh

    @staticmethod
    def _sample_triangle_surface(
        surface_mesh: ncollpyde.Volume,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield seven deterministic, equally weighted samples per face in chunks."""
        for start in range(0, len(surface_mesh.faces), _SURFACE_SAMPLE_CHUNK_SIZE):
            face_slice = surface_mesh.faces[
                start : start + _SURFACE_SAMPLE_CHUNK_SIZE
            ]
            triangles = np.asarray(surface_mesh.points[face_slice], dtype=float)
            cross_products = np.cross(
                triangles[:, 1] - triangles[:, 0],
                triangles[:, 2] - triangles[:, 0],
            )
            areas = np.linalg.norm(cross_products, axis=1) / 2.0
            if not np.isfinite(areas).all():
                raise ValueError("Surface triangle areas must be finite")

            positive_area = areas > 0
            if not np.any(positive_area):
                continue

            triangles = triangles[positive_area]
            areas = areas[positive_area]
            v0, v1, v2 = triangles[:, 0], triangles[:, 1], triangles[:, 2]
            samples = np.stack(
                (
                    v0,
                    v1,
                    v2,
                    (v0 + v1) / 2.0,
                    (v1 + v2) / 2.0,
                    (v2 + v0) / 2.0,
                    triangles.mean(axis=1),
                ),
                axis=1,
            ).reshape(-1, 3)
            area_weights = np.repeat(areas / 7.0, 7)
            yield samples, area_weights

    @staticmethod
    def _sampled_surface_summary(
        source: ncollpyde.Volume,
        target: ncollpyde.Volume,
        threshold_native: float,
    ) -> tuple[float, float, float]:
        """Return sampled minimum distance, near area, and total area in native units."""
        minimum_distance = math.inf
        near_area = 0.0
        total_area = 0.0
        for samples, area_weights in NeuronComp._sample_triangle_surface(source):
            distances = target.distance(samples, signed=False, threads=False)
            if not np.isfinite(distances).all():
                raise ValueError("Surface proximity query returned non-finite distances")
            minimum_distance = min(minimum_distance, float(distances.min()))
            near_area += float(area_weights[distances <= threshold_native].sum())
            total_area += float(area_weights.sum())

        if total_area <= 0:
            raise ValueError("Surface mesh must contain at least one non-degenerate face")
        return minimum_distance, near_area, total_area

    def sampled_surface_proximity_metrics(
        self,
        body_id_a: int,
        body_id_b: int,
        threshold_nm: float,
    ) -> dict[str, float]:
        """Estimate bidirectional surface proximity from deterministic face samples.

        Point-to-triangle distances are exact for the sampled locations, while
        the minimum distance and area coverage remain approximations between
        those samples. This works for open triangle meshes and makes no
        watertightness or biological-contact claim.
        """
        id_a = self._check_body_id(body_id_a)
        id_b = self._check_body_id(body_id_b)
        try:
            threshold = float(threshold_nm)
        except (TypeError, ValueError) as exc:
            raise TypeError("threshold_nm must be numeric") from exc
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold_nm must be finite and non-negative")

        mesh_a = self._get_surface_mesh(id_a)
        mesh_b = self._get_surface_mesh(id_b)
        threshold_native = self.get_native_units(threshold)
        minimum_a, near_area_a_native, total_area_a_native = (
            self._sampled_surface_summary(mesh_a, mesh_b, threshold_native)
        )
        minimum_b, near_area_b_native, total_area_b_native = (
            self._sampled_surface_summary(mesh_b, mesh_a, threshold_native)
        )
        scale = self.base_res
        area_scale = scale**2
        near_area_a = near_area_a_native * area_scale
        near_area_b = near_area_b_native * area_scale
        total_area_a = total_area_a_native * area_scale
        total_area_b = total_area_b_native * area_scale

        return {
            "sampled_surface_min_distance_nm": float(
                min(minimum_a, minimum_b) * scale
            ),
            "sampled_surface_near_area_nm2_a": near_area_a,
            "sampled_surface_near_area_nm2_b": near_area_b,
            "sampled_surface_near_area_nm2_min": min(near_area_a, near_area_b),
            "sampled_surface_near_area_fraction_a": near_area_a / total_area_a,
            "sampled_surface_near_area_fraction_b": near_area_b / total_area_b,
        }

    def get_mesh_surface_area_nm2(self, body_id: int) -> float:
        """Return the surface area of a mesh in square nanometers."""
        mesh = self.get_meshneuron(body_id)
        if not hasattr(mesh, "faces") or not hasattr(mesh, "vertices"):
            raise ValueError(f"MeshNeuron for body_id {body_id} lacks faces or vertices")
        
        return float(mesh.trimesh.area) * (self.base_res**2)
    
    def count_contact_vertices_by_voxel(
        self,
        body_id_a: int,
        body_id_b: int,
        adj_verts_idx: tuple[np.ndarray, np.ndarray],
        resolution_nm: float,
    ) -> tuple[dict[tuple[int, int, int], int], int]:
        """Count shared-voxel vertex support as a contact proxy between two body IDs."""
        id_a = self._check_body_id(body_id_a)
        id_b = self._check_body_id(body_id_b)

        try:
            res_nm = float(resolution_nm)
        except (TypeError, ValueError) as exc:
            raise TypeError("resolution_nm must be numeric") from exc
        resolution = self._validate_positive_finite(
            self.get_native_units(res_nm), "resolution"
        )
        
        # The voxel score is a geometric proxy, not a true area measurement. It
        # bins nearby vertices into small cubes and records the minimum count in any
        # cube shared by both meshes, which is a useful summary of how tightly the
        # contact region is sampled.
        point_clouds: list[np.ndarray] = []
        for name, bid, idx in (
            ("vertices_a", id_a, adj_verts_idx[0]),
            ("vertices_b", id_b, adj_verts_idx[1]),
        ):
            points = self._vertices[bid][idx]
            try:
                array = np.asarray(points, dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be a numeric point array") from exc
            if array.ndim != 2 or array.shape[1] != 3:
                raise ValueError(f"{name} must have shape (n_vertices, 3)")
            if not np.isfinite(array).all():
                raise ValueError(f"{name} must contain only finite coordinates")
            point_clouds.append(array)

        voxel_counts: list[dict[tuple[int, int, int], int]] = []
        for points in point_clouds:
            voxel_indices, counts = np.unique(
                np.floor(points / resolution).astype(np.int64),
                axis=0,
                return_counts=True,
            )
            voxel_counts.append(
                {tuple(int(x) for x in index): int(count) for index, count in zip(voxel_indices, counts)}
            )

        counts_a, counts_b = voxel_counts
        
        # The arrays contain independently nearby vertices, not paired matches.
        voxel_min_counts = {
            voxel_idx: min(count, counts_b[voxel_idx])
            for voxel_idx, count in counts_a.items()
            if voxel_idx in counts_b
        }
        
        # The total score is the sum of all minimum counts across all voxels.
        total_score = sum(voxel_min_counts.values())
        return voxel_min_counts, total_score

    def triangle_patch_area_nm2(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        adjacent_indices: np.ndarray,
    ) -> float:
        """ Return the area (in nm²) of triangles whose 3 vertices lie in ``adjacent_indices``.
            To estimate a two-mesh patch, call this method once per mesh and combine the returned areas as needed.
        """
        base_res = self._validate_positive_finite(self.base_res, "base_res")

        vertices = np.asarray(vertices)
        faces = np.asarray(faces)
        adjacent_indices = np.asarray(adjacent_indices)

        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError("vertices must have shape (n_vertices, 3)")
        if not np.issubdtype(vertices.dtype, np.number) or np.issubdtype(
            vertices.dtype, np.complexfloating
        ):
            raise ValueError("vertices must be real numeric coordinates")
        if not np.isfinite(vertices).all():
            raise ValueError("vertices must contain only finite coordinates")
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError("faces must have shape (n_faces, 3)")
        if not np.issubdtype(faces.dtype, np.integer):
            raise ValueError("faces must contain integer vertex indices")
        if faces.size and (faces.min() < 0 or faces.max() >= len(vertices)):
            raise ValueError("faces contain out-of-range vertex indices")
        if adjacent_indices.ndim != 1 or not np.issubdtype(
            adjacent_indices.dtype, np.integer
        ):
            raise ValueError("adjacent_indices must be a one-dimensional integer array")
        if adjacent_indices.size and (
            adjacent_indices.min() < 0 or adjacent_indices.max() >= len(vertices)
        ):
            raise ValueError("adjacent_indices contain out-of-range values")

        
        # Build a boolean mask that marks whether each mesh vertex is in the
        # thresholded nearby set. A face contributes only if all three of its
        # vertices are marked as adjacent, so the surface area reflects the actual
        # contact patch rather than every face touching the neuron.
        adjacent_mask = np.zeros(len(vertices), dtype=bool)
        adjacent_mask[adjacent_indices] = True
        adjacent_faces = faces[adjacent_mask[faces].all(axis=1)]
        if adjacent_faces.size == 0:
            return 0.0
        
        # Each triangle's contribution is computed from the cross product of two
        # edge vectors; summing these magnitudes gives the total patch area in the
        # native coordinate system before converting to nm^2.
        triangles = vertices[adjacent_faces].astype(float, copy=False)
        cross_products = np.cross(
            triangles[:, 1] - triangles[:, 0],
            triangles[:, 2] - triangles[:, 0],
        )
        patch_area = float(np.linalg.norm(cross_products, axis=1).sum() / 2.0)
        if not np.isfinite(patch_area):
            raise ValueError("Adjacent triangle area is not finite")
        return patch_area * (base_res**2)

    def boxes_overlap(self, body_id_a: int, body_id_b: int, margin: float) -> bool:
        """Check if the AABBs of ``body_id_a`` and ``body_id_b`` are within ``margin``."""
        id_a = self._check_body_id(body_id_a)
        id_b = self._check_body_id(body_id_b)

        min_a, max_a = self._bounds[id_a]
        min_b, max_b = self._bounds[id_b]
        for axis in range(3):
            if (min_a[axis] - margin > max_b[axis]) or (
                min_b[axis] - margin > max_a[axis]
            ):
                return False
        return True

    def get_aabb_pair_batches(
        self,
        ids_a: Sequence[int],
        ids_b: Sequence[int] | None = None,
        *,
        same_type: bool | None = None,
        threshold_native: float,
        batch_size: int,
    ) -> Iterator[list[tuple[int, int]]]:
        """Yield batches of ``(body_id_a, body_id_b)`` pairs whose AABBs overlap."""
        ordered_a = [self._check_body_id(bid) for bid in sorted(set(ids_a))]
        use_same_type = self.same_type if same_type is None else same_type

        if use_same_type or ids_b is None:
            possible_pairs = combinations(ordered_a, 2)
        else:
            ordered_b = [self._check_body_id(bid) for bid in sorted(set(ids_b))]
            possible_pairs = product(ordered_a, ordered_b)

        batch: list[tuple[int, int]] = []
        for id_a, id_b in possible_pairs:
            if not self.boxes_overlap(id_a, id_b, threshold_native):
                continue
            batch.append((id_a, id_b))
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    def check_vertex_span_surface_area_assumptions(
        self,
        body_id: int,
        vertex_indices: np.ndarray,
        k_ring: int = 6,
        relative_tolerance: float = 0.1,
    ) -> bool:
        """Check whether selected vertices have near-equal k-neighbor spacing.

        For every selected vertex, the relative spread
        ``(max(neighbor_distances) - min(neighbor_distances)) / mean(...)``
        among its ``k_ring`` nearest other vertices must not exceed
        ``relative_tolerance``. This is a vertex-only screening check for the
        approximately equilateral, locally uniform sampling assumed by
        :meth:`vertex_span_surface_area`; it cannot verify triangle shape or
        mesh connectivity.

        Returns ``True`` when the selected neighborhoods pass, ``False`` when
        there are too few vertices or the spacing criterion fails. Invalid
        indices or options raise ``ValueError``.
        """
        key = self._check_body_id(body_id)
        if isinstance(k_ring, bool) or not isinstance(k_ring, Integral) or k_ring < 2:
            raise ValueError("k_ring must be an integer of at least 2")
        if isinstance(relative_tolerance, bool):
            raise ValueError("relative_tolerance must be finite and non-negative")
        try:
            tolerance = float(relative_tolerance)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "relative_tolerance must be finite and non-negative"
            ) from exc
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("relative_tolerance must be finite and non-negative")

        vertices = self._vertices[key]
        indices = np.asarray(vertex_indices)
        if indices.ndim != 1 or (
            indices.size > 0 and not np.issubdtype(indices.dtype, np.integer)
        ):
            raise ValueError("vertex_indices must be a 1D integer array")
        if indices.size == 0:
            return True
        if indices.min() < 0 or indices.max() >= len(vertices):
            raise ValueError("vertex_indices contain out-of-range values")
        if len(vertices) <= k_ring:
            return False

        unique_indices = np.unique(indices)
        distances, _ = self._trees[key].query(
            vertices[unique_indices],
            k=k_ring + 1,
        )
        neighbor_distances = np.asarray(distances, dtype=float)[:, 1:]
        means = neighbor_distances.mean(axis=1)
        valid_means = np.isfinite(means) & (means > 0)
        relative_spread = np.full(means.shape, np.inf, dtype=float)
        relative_spread[valid_means] = (
            np.ptp(neighbor_distances[valid_means], axis=1) / means[valid_means]
        )
        return bool(np.all(relative_spread <= tolerance))

    def vertex_span_surface_area(
        self,
        body_id_a: int,
        body_id_b: int,
        indices_a: np.ndarray,
        indices_b: np.ndarray,
        k_ring: int = 6,
        weight_by_contact_neighbors: bool = True,
    ) -> tuple[np.float64, np.float64]:
        """Estimate contact-patch area on each mesh, returning ``(area_a, area_b)`` in nm².

        For each mesh, ``indices_a`` or ``indices_b`` selects contact vertices.
        For every unique selected vertex, the method averages distances to its
        ``k_ring`` nearest *other vertices* (a spatial neighborhood, not mesh
        topology). It estimates that vertex's area as
        ``(sqrt(3) / 2) * mean_distance**2``, the area per vertex of a regular
        equilateral triangular tessellation with approximately six neighbors.
        This assumes roughly uniform vertex spacing and locally near-equilateral
        sampling; it is not an exact barycentric or face-area calculation and
        does not use mesh faces.

        If ``weight_by_contact_neighbors`` is true, each estimate is multiplied
        by the fraction of those nearest neighbors also selected as contact
        vertices, reducing contributions near the patch boundary. The weighted
        estimates are summed and converted from native-unit² to nm² using
        ``base_res**2``. Thus the result is an approximate area for each
        vertex patch, and may be inaccurate for irregularly sampled meshes,
        boundaries, or non-triangular local topology. Before estimating, each
        nonempty patch must pass
        :meth:`check_vertex_span_surface_area_assumptions` with its default
        10% relative-spread tolerance; a failed check raises ``ValueError``.
        """
        base_res = self._validate_positive_finite(self.base_res, "base_res")
        if isinstance(k_ring, bool) or not isinstance(k_ring, Integral) or k_ring < 2:
            raise ValueError("k_ring must be an integer of at least 2")

        id_a = self._check_body_id(body_id_a)
        id_b = self._check_body_id(body_id_b)

        areas_nm2: list[np.float64] = []
        specs = (
            ("mesh_a", id_a, indices_a),
            ("mesh_b", id_b, indices_b),
        )

        for name, bid, idx in specs:
            full_verts = self._vertices[bid]
            tree = self._trees[bid]

            idx_arr = np.asarray(idx)
            if idx_arr.ndim != 1 or (
                idx_arr.size > 0 and not np.issubdtype(idx_arr.dtype, np.integer)
            ):
                raise ValueError(f"{name} indices must be a 1D integer array")
            
            # Empty selection or mesh with < 2 vertices cannot span an area
            if idx_arr.size == 0 or len(full_verts) < 2:
                areas_nm2.append(np.float64(0.0))
                continue

            if idx_arr.min() < 0 or idx_arr.max() >= len(full_verts):
                raise ValueError(f"{name} indices contain out-of-range values")

            if not self.check_vertex_span_surface_area_assumptions(
                bid,
                idx_arr,
                k_ring=k_ring,
            ):
                raise ValueError(
                    f"{name} does not meet the local vertex-spacing assumptions "
                    "for vertex_span_surface_area"
                )
            
            # Deduplicate indices via a boolean mask over the full vertex array
            contact_mask = np.zeros(len(full_verts), dtype=bool)
            contact_mask[idx_arr] = True
            unique_idx = np.flatnonzero(contact_mask)
            selected_verts = full_verts[unique_idx]
            
            # Query k_ring + 1 because k=1 is the vertex itself (distance 0)
            k_query = min(k_ring + 1, len(full_verts))
            dists, nbr_indices = tree.query(selected_verts, k=k_query)
            
            # Drop the self-match column (index 0)
            nbr_dists = np.asarray(dists[:, 1:], dtype=float)
            nbr_idx = np.asarray(nbr_indices[:, 1:], dtype=np.intp)
            
            # Mean local edge length l_i in native units for each contact vertex
            mean_edge_native = nbr_dists.mean(axis=1)
            # Barycentric dual cell area per vertex: 2 * (sqrt(3)/4) * l_i^2
            dual_areas_native: np.float64 = (np.sqrt(3.0) / 2.0) * np.square(
                mean_edge_native
            )
            
            # Fraction of 1-ring neighbors that are also part of the contact set
            if weight_by_contact_neighbors:
                in_patch_fraction = np.float64(contact_mask[nbr_idx].mean(axis=1))
                dual_areas_native *= in_patch_fraction

            area_nm2 = np.float64(dual_areas_native.sum() * (base_res**2))
            areas_nm2.append(area_nm2)

        return areas_nm2[0], areas_nm2[1]

    def compare_pair_in_memory(
        self,
        body_id_a: int,
        body_id_b: int,
        threshold_nm: float,
        voxel_size_nm: float,
        analysis_criteria: list[str],
    ) -> dict[str, Any]:
        """Compute requested contact metrics between ``body_id_a`` and ``body_id_b``."""
        if not analysis_criteria:
            raise ValueError("No valid analysis criteria provided.")

        id_a = self._check_body_id(body_id_a)
        id_b = self._check_body_id(body_id_b)

        threshold_native = self.get_native_units(threshold_nm)
        indices_a, indices_b = self.adjacent_vertex_indices(
            id_a, id_b, threshold_native
        )

        res: dict[str, Any] = {}

        if "total_area_nm" in analysis_criteria:
            # compute area via trimesh for all faces of a neuron, not just the contact patch
            area_a = self.get_mesh_surface_area_nm2(id_a)
            area_b = self.get_mesh_surface_area_nm2(id_b)
            res["total_area_nm_a"] = area_a
            res["total_area_nm_b"] = area_b
        
        if "shared_voxel_score" in analysis_criteria:
            _, total_contact_score = self.count_contact_vertices_by_voxel(
                body_id_a=id_a,
                body_id_b=id_b,
                adj_verts_idx=(indices_a, indices_b),
                resolution_nm=voxel_size_nm,
            )
            res["shared_voxel_score"] = total_contact_score

        if "sampled_surface_proximity" in analysis_criteria:
            res.update(
                self.sampled_surface_proximity_metrics(
                    id_a,
                    id_b,
                    threshold_nm,
                )
            )

        if "min_vertex_span_area" in analysis_criteria:
            area_a, area_b = self.vertex_span_surface_area(
                id_a, id_b, indices_a, indices_b
            )
            res.update(
                {
                    "min_area": min(area_a, area_b),
                    "area_a": area_a,
                    "area_b": area_b,
                }
            )

        if "min_vertex_span_area_frac" in analysis_criteria:
            # PRECONDITION: WATERTIGHT MESH
            area_a, area_b = self.vertex_span_surface_area(
                id_a, id_b, indices_a, indices_b
            )
            total_a = self.get_mesh_surface_area_nm2(id_a)
            total_b = self.get_mesh_surface_area_nm2(id_b)
            a_frac = area_a / total_a if total_a > 0 else 0.0
            b_frac = area_b / total_b if total_b > 0 else 0.0
            res.update(
                {
                    "min_area_frac": min(a_frac, b_frac),
                    "area_frac_a": a_frac,
                    "area_frac_b": b_frac,
                }
            )

        if "min_frac_adj_verts" in analysis_criteria:
            n_verts_a = len(self._vertices[id_a])
            n_verts_b = len(self._vertices[id_b])
            frac_adj_a = len(indices_a) / n_verts_a if n_verts_a > 0 else 0.0
            frac_adj_b = len(indices_b) / n_verts_b if n_verts_b > 0 else 0.0
            res.update(
                {
                    "min_frac_adj": min(frac_adj_a, frac_adj_b),
                    "frac_adj_a": frac_adj_a,
                    "frac_adj_b": frac_adj_b,
                }
            )

        if "combined_frac_adj_verts" in analysis_criteria:
            total_verts = len(self._vertices[id_a]) + len(self._vertices[id_b])
            total_adjacent_verts = len(indices_a) + len(indices_b)
            res["combined_frac_adj"] = (
                total_adjacent_verts / total_verts if total_verts > 0 else 0.0
            )

        if "save_adj_vertices" in analysis_criteria:
            res["adj_vertices_a"] = self._vertices[id_a][indices_a]
            res["adj_vertices_b"] = self._vertices[id_b][indices_b]

        if "mesh_density" in analysis_criteria:
            # PRECONDITION: WATERTIGHT MESH
            res["mesh_density_a"] = self.get_meshneuron(id_a).trimesh.density
            res["mesh_density_b"] = self.get_meshneuron(id_b).trimesh.density

        return res
