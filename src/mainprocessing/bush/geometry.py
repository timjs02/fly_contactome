import math
from collections.abc import Mapping
from dataclasses import dataclass

import navis
import numpy as np
import pandas as pd
from navis import MeshNeuron
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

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
