import scipy.spatial._kdtree
from pathlib import Path
import pandas as pd
import numpy as np
import logging
import navis.interfaces.neuprint as neu
from scipy.spatial import KDTree

import preproc

class NeuronProcessing:
    """Coordinate neuron meshes.

    Mesh coordinates are stored in dataset-native units. ``base_res`` converts
    between those units and nanometers for length- and area-based methods.

    Args:
        base_res: Nanometers represented by one native coordinate unit.
    """
    def __init__(self, base_res: float = 8.0) -> None:
        self.base_res = base_res # baseline voxel resolution [nm] given by data, default 8 nm x 8 nm x 8 nm per coordinate unit

    def get_neuprint_annotations(self, client: neu.Client, criteria: str) -> pd.DataFrame:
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

    def get_neurons_bytype(self, neuron_type: str, dataset: pd.DataFrame) -> pd.DataFrame:
        """Select annotations with an exact neuron-type match.

        Args:
            neuron_type: The neuron type to match against the ``type`` column.
            dataset: The local dataset containing neuron annotations.

        Returns:
            The matching rows, or an empty DataFrame if an exception occurs.
        """
        try:
            neurons = dataset[dataset['type'] == neuron_type]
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

    def find_nearby_neurons(self, bodyId: int, locations: list, annotations: pd.DataFrame, threshold_nm: float, resolution_nm: int = 8) -> pd.DataFrame:
        """Convert a distance threshold for a not-yet-implemented neuron search.

        This method is currently a stub. It converts ``threshold_nm`` to native
        units and then ends; no neuron filtering or distance calculation is
        performed. ``bodyId``, ``locations``, ``annotations``, and
        ``resolution_nm`` are currently unused.

        Args:
            bodyId: The bodyId of the target neuron. Currently unused.
            locations: Candidate locations for the search. Currently unused.
            annotations: Local neuron annotations. Currently unused.
            threshold_nm: Distance threshold in nanometers, converted to
                native units.
            resolution_nm: Voxel resolution in nanometers. Currently unused.

        Returns:
            ``None``. The declared ``pd.DataFrame`` return type describes the
            intended behavior, not the current implementation.

        Raises:
            TypeError: If ``threshold_nm`` is not numeric.
        """
        threshold = self.get_native_units(threshold_nm)  # Convert threshold to native units
        return pd.DataFrame()

    def adjacent_vertices(
        self,
        vertices_a: np.ndarray,
        vertices_b: np.ndarray,
        threshold_nm: float,
        *args, **kwargs
        ) -> tuple[np.ndarray, np.ndarray]:
        """Return vertices in each mesh that are near any vertex in the other.

        A vertex is included when its nearest vertex in the other array is
        strictly closer than ``threshold_nm``. This method delegates the
        search to :meth:`adjacent_vertex_indices` and only selects coordinates.

        Args:
            vertices_a: First mesh's vertex coordinates, shaped ``(n, 3)``.
            vertices_b: Second mesh's vertex coordinates, shaped ``(m, 3)``.
            threshold_nm: Exclusive maximum distance, in nm. Must be finite and
                non-negative.

        Returns:
            A pair ``(near_a, near_b)``. ``near_a`` contains vertices from
            ``vertices_a`` near at least one vertex in ``vertices_b``;
            ``near_b`` contains the reciprocal matches. Each result has shape
            ``(number_of_matches, 3)`` and preserves the input coordinate
            values and order. No matches yields arrays shaped ``(0, 3)``.

        Raises:
            ValueError: If an input is not a finite ``(n, 3)`` array, or if
                ``threshold_nm`` is negative or non-finite.
            TypeError: If ``threshold_nm`` is not numeric.
        """
        vertices_a = np.asarray(vertices_a, dtype=float)
        vertices_b = np.asarray(vertices_b, dtype=float)
        indices_a, indices_b = self.adjacent_vertex_indices(
            vertices_a,
            vertices_b,
            threshold_nm,
        )
        return vertices_a[indices_a], vertices_b[indices_b]      

    def adjacent_vertex_indices(
        self,
        vertices_a: np.ndarray,
        vertices_b: np.ndarray,
        threshold_nm: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Find vertex indices near a vertex in the opposing mesh.

        ``threshold_nm`` is converted to native units before searching. A
        KDTree is built for each mesh, and each vertex is queried only against
        the other mesh. A vertex qualifies when its nearest neighbor is
        strictly closer than the converted threshold.

        Args:
            vertices_a: First mesh's vertex coordinates, shaped ``(n, 3)``.
            vertices_b: Second mesh's vertex coordinates, shaped ``(m, 3)``.
            threshold_nm: Exclusive maximum distance, in nm. Must be finite and
                non-negative.

        Returns:
            A pair ``(indices_a, indices_b)`` of one-dimensional integer arrays.
            ``indices_a`` indexes qualifying vertices in ``vertices_a`` and
            ``indices_b`` indexes qualifying vertices in ``vertices_b``. The
            indices are ordered by their original positions. Both arrays are
            empty when either mesh is empty or no vertices qualify.

        Raises:
            ValueError: If an input is not a finite ``(n, 3)`` array, or if
                ``threshold_nm`` is negative or non-finite.
            TypeError: If ``threshold_nm`` is not numeric.
        """
        # KDTree coordinates use dataset-native units, so convert the nm cutoff first.
        threshold = self.get_native_units(threshold_nm)

        vertices_a = np.asarray(vertices_a, dtype=float)
        vertices_b = np.asarray(vertices_b, dtype=float)

        for name, vertices in (("vertices_a", vertices_a), ("vertices_b", vertices_b)):
            if vertices.ndim != 2 or vertices.shape[1] != 3:
                raise ValueError(f"{name} must have shape (n_vertices, 3)")
            if not np.isfinite(vertices).all():
                raise ValueError(f"{name} must contain only finite coordinates")

        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and non-negative")

        # No cross-array matches are possible if either mesh has no vertices.
        if len(vertices_a) == 0 or len(vertices_b) == 0:
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)

        
        # Build one spatial index per mesh; each query below searches only the other mesh.
        tree_a = KDTree(vertices_a, balanced_tree=True)
        tree_b = KDTree(vertices_b, balanced_tree=True)

        # For each A vertex, find its nearest B vertex; the distance bound avoids
        # searching for matches beyond the cutoff (those distances are returned as inf).
        distance_a, _ = tree_b.query(vertices_a, k=1, distance_upper_bound=threshold)

        # Repeat in the opposite direction so qualifying vertices from both meshes are kept.
        distance_b, _ = tree_a.query(vertices_b, k=1, distance_upper_bound=threshold)

        # A finite nearest-neighbor distance means that vertex found a match within threshold.
        return np.flatnonzero(np.isfinite(distance_a)), np.flatnonzero(np.isfinite(distance_b))


class NeuronComp(NeuronProcessing):
    """Contact calculations for neuron meshes.

    Mesh coordinates are stored in dataset-native units. ``base_res`` converts
    between those units and nanometers for length- and area-based methods.

    Args:
        base_res: Nanometers represented by one native coordinate unit.
            Defaults to 8.0 nm, matching the usual 8 nm isotropic voxel size.
        meshdir1, meshdir2: path to meshes to compare against
    
    Init:
        meshbounds1, meshbounds2: dictionaries with body id key to tuple(minimum of vertices along axis 0, maximum of vertices along axis 0)
        meshtrees1, meshtrees2: dictionaries with body id key to a spatial KDTree object
    """
    def __init__(self, meshdir1: Path | None = None, meshdir2: Path | None = None, base_res: float = 8.0) -> None:
        self.base_res = base_res # baseline voxel resolution [nm] given by data, default 8 nm x 8 nm x 8 nm per coordinate unit
        if meshdir1:
            self.meshpaths1 = preproc.get_all_mesh_paths(meshdir1)
        if meshdir2:
            self.meshpaths2 = preproc.get_all_mesh_paths(meshdir2) 

        if self.meshpaths1:
            self.mesh_verts1: dict[int, np.ndarray] = preproc.preload_meshes(self.meshpaths1)
        
        if self.meshpaths2:
            self.mesh_verts2: dict[int, np.ndarray] = preproc.preload_meshes(self.meshpaths2)
        #print(self.meshpaths1)
        #print(self.meshpaths2)
        print("Loaded vertices into float32 to reduce memory footprint")

        if self.mesh_verts1:
            self.meshbounds1: dict[int, tuple[np.ndarray, np.ndarray]] = preproc.preload_meshbounds(self.mesh_verts1)
            if self.mesh_verts2:
                self.meshbounds2: dict[int, tuple[np.ndarray, np.ndarray]] = preproc.preload_meshbounds(self.mesh_verts2)
        if self.mesh_verts2:
            self.meshbounds2: dict[int, tuple[np.ndarray, np.ndarray]] = preproc.preload_meshbounds(self.mesh_verts2)
            if self.mesh_verts1:
                self.meshbounds1: dict[int, tuple[np.ndarray, np.ndarray]] = preproc.preload_meshbounds(self.mesh_verts1)
        print("Precomputed Axis-Aligned Bounding Boxes (AABB) for instant spatial rejection\nBounds structure: (min_x, min_y, min_z), (max_x, max_y, max_z)")

        if self.mesh_verts1:
            self.meshtrees1: dict[int, scipy.spatial.KDTree] = preproc.preload_meshtrees(self.mesh_verts1)
            if self.mesh_verts2:
                self.meshtrees2: dict[int, scipy.spatial.KDTree] = preproc.preload_meshtrees(self.mesh_verts2)
        if self.mesh_verts2:
            self.meshtrees2: dict[int, scipy.spatial.KDTree] = preproc.preload_meshtrees(self.mesh_verts1)
            if self.mesh_verts1:
                self.meshtrees1: dict[int, scipy.spatial.KDTree] = preproc.preload_meshtrees(self.mesh_verts2)
        print("Prebuilt spatial KDTrees once per neuron")
    
    def adjacent_vertices(
        self,
        body_id_a: int,
        body_id_b: int,
        threshold_nm: float, 
        *args, **kwargs
        ) -> tuple[np.ndarray, np.ndarray]:
        """Return vertices in each mesh that are near any vertex in the other.

        A vertex is included when its nearest vertex in the other array is
        strictly closer than ``threshold_nm``. This method delegates the
        search to :meth:`adjacent_vertex_indices` and only selects coordinates.

        Args:
            vertices_a: First mesh's vertex coordinates, shaped ``(n, 3)``.
            vertices_b: Second mesh's vertex coordinates, shaped ``(m, 3)``.
            threshold_nm: Exclusive maximum distance, in nm. Must be finite and
                non-negative.

        Returns:
            A pair ``(near_a, near_b)``. ``near_a`` contains vertices from
            ``vertices_a`` near at least one vertex in ``vertices_b``;
            ``near_b`` contains the reciprocal matches. Each result has shape
            ``(number_of_matches, 3)`` and preserves the input coordinate
            values and order. No matches yields arrays shaped ``(0, 3)``.

        Raises:
            ValueError: If an input is not a finite ``(n, 3)`` array, or if
                ``threshold_nm`` is negative or non-finite.
            TypeError: If ``threshold_nm`` is not numeric.
        """
        indices_a, indices_b = self.adjacent_vertex_indices(
            body_id_a,
            body_id_b,
            threshold_nm
        )
        return self.mesh_verts1[body_id_a][indices_a], self.mesh_verts2[body_id_b][indices_b]
        
    def adjacent_vertex_indices(
        self,
        body_id_a: int,
        body_id_b: int,
        threshold_native: float,
        *args, **kwargs
    ) -> tuple[np.ndarray, np.ndarray]:
        """Find vertex indices near a vertex in the opposing mesh.

        ``threshold_nm`` is converted to native units before searching. A
        KDTree is built for each mesh, and each vertex is queried only against
        the other mesh. A vertex qualifies when its nearest neighbor is
        strictly closer than the converted threshold.

        Args:
            vertices_a: First mesh's vertex coordinates, shaped ``(n, 3)``.
            vertices_b: Second mesh's vertex coordinates, shaped ``(m, 3)``.
            threshold_nm: Exclusive maximum distance, in coordinate-native units. Must be finite and
                non-negative.

        Returns:
            A pair ``(indices_a, indices_b)`` of one-dimensional integer arrays.
            ``indices_a`` indexes qualifying vertices in ``self.mesh_verts1[body_id_a]`` and
            ``indices_b`` indexes qualifying vertices in ``mesh_verts2[body_id_b]``. The
            indices are ordered by their original positions. Both arrays are
            empty when either mesh is empty or no vertices qualify.

        Raises:
            ValueError: If an input is not a finite ``(n, 3)`` array, or if
                ``threshold_nm`` is negative or non-finite.
            TypeError: If ``threshold_nm`` is not numeric.
        """

        vertices_a = self.mesh_verts1[body_id_a]
        vertices_b = self.mesh_verts2[body_id_b]

        for name, vertices in (("vertices_a", vertices_a), ("vertices_b", vertices_b)):
            if vertices.ndim != 2 or vertices.shape[1] != 3:
                raise ValueError(f"{name} must have shape (n_vertices, 3)")
            if not np.isfinite(vertices).all():
                raise ValueError(f"{name} must contain only finite coordinates")

        if not np.isfinite(threshold_native) or threshold_native < 0:
            raise ValueError("threshold must be finite and non-negative")

        # No cross-array matches are possible if either mesh has no vertices.
        if len(vertices_a) == 0 or len(vertices_b) == 0:
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)

        
        # Build one spatial index per mesh; each query below searches only the other mesh.
        tree_a = self.meshtrees1[body_id_a]
        tree_b = self.meshtrees2[body_id_b]

        # For each A vertex, find its nearest B vertex; the distance bound avoids
        # searching for matches beyond the cutoff (those distances are returned as inf).
        distance_a, _ = tree_b.query(vertices_a, k=1, distance_upper_bound=threshold_native)

        # Repeat in the opposite direction so qualifying vertices from both meshes are kept.
        distance_b, _ = tree_a.query(vertices_b, k=1, distance_upper_bound=threshold_native)

        # A finite nearest-neighbor distance means that vertex found a match within threshold.
        return np.flatnonzero(np.isfinite(distance_a)), np.flatnonzero(np.isfinite(distance_b))

    def count_contact_vertices_by_voxel(
        self,
        body_id_a: int,
        body_id_b: int,
        adj_verts_idx: tuple[np.ndarray, np.ndarray],
        resolution_nm: float
    ) -> tuple[dict[tuple[int, int, int], int], int]:
        """Count shared-voxel vertex support as a contact proxy.

        Each input point cloud is binned independently into cubic voxels whose
        grid is anchored at the coordinate origin. Binning uses
        ``floor(point / resolution)``, so negative coordinates map to negative
        voxel indices. For every voxel occupied by both clouds, the result
        stores the smaller of their two vertex counts. The sum is a
        vertex-count proxy, not a calibrated contact area; it is sensitive to
        mesh sampling density.

        Args:
            nearby_vertices: The pair of point arrays returned by
                :meth:`adjacent_vertices`.
            resolution_nm: Required cubic voxel side length, in nm. It is
                converted to native units before binning.

        Returns:
            A pair ``(voxel_min_counts, total_score)``. ``voxel_min_counts``
            maps integer ``(ix, iy, iz)`` voxel indices to positive minimum
            vertex counts for voxels occupied by both clouds. ``total_score``
            is the sum of all minimum counts, in unweighted vertices.

        Raises:
            ValueError: If the input is not a pair of finite ``(n, 3)`` arrays
                or if ``resolution_nm`` is not finite and strictly positive.
            TypeError: If ``resolution_nm`` is not numeric.
        """
        resolution = self.get_native_units(resolution_nm)  # Convert resolution (nm) to native units
        
        try:
            resolution = float(resolution)
        except (TypeError, ValueError) as error:
            raise ValueError("resolution must be finite and strictly positive") from error
        if not np.isfinite(resolution) or resolution <= 0:
            raise ValueError("resolution must be finite and strictly positive")

        point_clouds = []
        for name, points in zip(
                ("vertices_a", "vertices_b"), 
                (self.mesh_verts1[body_id_a][adj_verts_idx[0]], 
                self.mesh_verts2[body_id_b][adj_verts_idx[1]])):
            try:
                array = np.asarray(points, dtype=float)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{name} must be a numeric point array") from error
            if array.ndim != 2 or array.shape[1] != 3:
                raise ValueError(f"{name} must have shape (n_vertices, 3)")
            if not np.isfinite(array).all():
                raise ValueError(f"{name} must contain only finite coordinates")
            point_clouds.append(array)

        voxel_counts = []
        for points in point_clouds:
            # Floor-based indices provide a stable origin-aligned grid, including for negatives.
            voxel_indices, counts = np.unique(
                np.floor(points / resolution).astype(np.int64),
                axis=0,
                return_counts=True,
            )
            voxel_counts.append(
                {tuple(index): int(count) for index, count in zip(voxel_indices, counts)}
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
        
    def contact_area_adj_vert(
        self,
        meshes: tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
        adjacent_indices: tuple[np.ndarray, np.ndarray],
    ) -> float:
        """Estimate contact area from adjacent triangle patches, in nm².

        For each mesh, only triangles whose three vertices are adjacent to the
        opposing mesh are included. Triangle areas are summed in native units,
        the two mesh patch areas are averaged, and the result is converted to
        nm² by multiplying by ``base_res**2``. A mesh with no qualifying
        triangles contributes a patch area of 0.

        Args:
            meshes: A pair of ``(vertices, faces)`` tuples, ordered to match
                ``adjacent_indices``. Vertices are native-unit coordinates
                shaped ``(n_vertices, 3)``; faces are integer triangle indices
                shaped ``(n_faces, 3)``.
            adjacent_indices: A pair of one-dimensional integer index arrays
                from :meth:`adjacent_vertex_indices`, identifying vertices in
                each mesh that are near the opposing mesh.

        Returns:
            The averaged adjacent-patch area, in nm².

        Raises:
            ValueError: If ``meshes`` or ``adjacent_indices`` is not a pair,
                ``base_res`` is not finite and strictly positive, vertices are
                not finite ``(n, 3)`` arrays, faces are not integer ``(m, 3)``
                arrays, or any face/index is out of range.
            TypeError: If ``base_res`` is not numeric.
        """
        if not isinstance(meshes, tuple) or len(meshes) != 2:
            raise ValueError("meshes must be a pair of (vertices, faces) tuples")
        if not isinstance(adjacent_indices, tuple) or len(adjacent_indices) != 2:
            raise ValueError("adjacent_indices must be a pair of index arrays")
        try:
            base_res = float(self.base_res)
        except (TypeError, ValueError) as error:
            raise ValueError("base_res must be finite and strictly positive") from error
        if not np.isfinite(base_res) or base_res <= 0:
            raise ValueError("base_res must be finite and strictly positive")

        patch_areas = []
        for mesh, indices, name in zip(
            meshes,
            adjacent_indices,
            ("mesh_a", "mesh_b"),
        ):
            if not isinstance(mesh, tuple) or len(mesh) != 2:
                raise ValueError(f"{name} must be a (vertices, faces) tuple")
            vertices, faces = mesh
            vertices = np.asarray(vertices)
            faces = np.asarray(faces)
            if vertices.ndim != 2 or vertices.shape[1] != 3:
                raise ValueError(f"{name} vertices must have shape (n_vertices, 3)")
            if not np.issubdtype(vertices.dtype, np.number) or np.issubdtype(
                vertices.dtype,
                np.complexfloating,
            ):
                raise ValueError(f"{name} vertices must be real numeric coordinates")
            if not np.isfinite(vertices).all():
                raise ValueError(f"{name} vertices must contain only finite coordinates")
            if faces.ndim != 2 or faces.shape[1] != 3:
                raise ValueError(f"{name} faces must have shape (n_faces, 3)")
            if not np.issubdtype(faces.dtype, np.integer):
                raise ValueError(f"{name} faces must contain integer vertex indices")
            if faces.size and (faces.min() < 0 or faces.max() >= len(vertices)):
                raise ValueError(f"{name} faces contain out-of-range vertex indices")

            indices = np.asarray(indices)
            if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
                raise ValueError(f"{name} adjacent indices must be a one-dimensional integer array")
            if indices.size and (indices.min() < 0 or indices.max() >= len(vertices)):
                raise ValueError(f"{name} adjacent indices contain out-of-range values")

            adjacent_mask = np.zeros(len(vertices), dtype=bool)
            adjacent_mask[indices] = True
            adjacent_faces = faces[adjacent_mask[faces].all(axis=1)]
            if adjacent_faces.size == 0:
                patch_areas.append(0.0)
                continue

            triangles = vertices[adjacent_faces].astype(float, copy=False)
            cross_products = np.cross(
                triangles[:, 1] - triangles[:, 0],
                triangles[:, 2] - triangles[:, 0],
            )
            patch_area = float(np.linalg.norm(cross_products, axis=1).sum() / 2.0)
            if not np.isfinite(patch_area):
                raise ValueError(f"{name} adjacent triangle area is not finite")
            patch_areas.append(patch_area)

        return float(np.mean(patch_areas) * self.base_res**2)
    
    def boxes_overlap(
        self, 
        body_id_a: int,
        body_id_b: int,
        margin: float) -> bool:
        """Check if two AABBs are within margin distance along all 3 axes."""
        min_a, max_a = self.meshbounds1[body_id_a]
        min_b, max_b = self.meshbounds2[body_id_b]
        if (min_a[0] - margin > max_b[0]) or (min_b[0] - margin > max_a[0]):
            return False
        if (min_a[1] - margin > max_b[1]) or (min_b[1] - margin > max_a[1]):
            return False
        if (min_a[2] - margin > max_b[2]) or (min_b[2] - margin > max_a[2]):
            return False
        return True
    
    def vertex_span_surface_area(
        self,
        body_id_a: int,
        body_id_b: int,
        indices_a: np.ndarray,
        indices_b: np.ndarray,
        k_ring: int = 6,
        weight_by_contact_neighbors: bool = True,
    ) -> tuple[float, float]:
        """Estimate the surface area (in nm²) spanned by selected vertices for each neuron.

        Uses the prebuilt full-mesh KDTrees (``self.meshtrees1`` and
        ``self.meshtrees2``) to estimate the local 1-ring edge length around
        each selected vertex. On a triangulated 2-manifold, each vertex dual
        cell spans two equilateral-equivalent triangles of area
        ``(sqrt(3) / 2) * l_i^2``.

        Args:
            body_id_a: Neuron body ID in ``self.mesh_verts1``.
            body_id_b: Neuron body ID in ``self.mesh_verts2``.
            indices_a: 1D integer array of vertex indices for ``body_id_a``.
            indices_b: 1D integer array of vertex indices for ``body_id_b``.
            k_ring: Number of nearest mesh neighbors used to estimate local
                mesh spacing (default 6 corresponds to the standard 1-ring in
                a triangular mesh).
            weight_by_contact_neighbors: If True, scales each vertex's dual
                area by the fraction of its ``k_ring`` mesh neighbors that are
                also present in the selected index set. This suppresses
                isolated single-vertex touches and mimics requiring complete
                surface patches.

        Returns:
            A tuple ``(area_a_nm2, area_b_nm2)`` with the estimated surface
            area for ``body_id_a`` and ``body_id_b`` in nm².
        """
        if not np.isfinite(self.base_res) or self.base_res <= 0:
            raise ValueError("base_res must be finite and strictly positive")
        if k_ring < 1:
            raise ValueError("k_ring must be at least 1")

        areas_nm2: list[float] = []
        specs = (
            ("mesh_a", self.mesh_verts1[body_id_a], self.meshtrees1[body_id_a], indices_a),
            ("mesh_b", self.mesh_verts2[body_id_b], self.meshtrees2[body_id_b], indices_b),
        )

        for name, full_verts, tree, idx in specs:
            idx = np.asarray(idx)
            if idx.ndim != 1 or (idx.size > 0 and not np.issubdtype(idx.dtype, np.integer)):
                raise ValueError(f"{name} indices must be a 1D integer array")

            # Empty selection or mesh with < 2 vertices cannot span an area
            if idx.size == 0 or len(full_verts) < 2:
                areas_nm2.append(0.0)
                continue

            if idx.min() < 0 or idx.max() >= len(full_verts):
                raise ValueError(f"{name} indices contain out-of-range values")

            # Deduplicate indices via a boolean mask over the full vertex array
            contact_mask = np.zeros(len(full_verts), dtype=bool)
            contact_mask[idx] = True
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
            dual_areas_native = (np.sqrt(3.0) / 2.0) * np.square(mean_edge_native)

            if weight_by_contact_neighbors:
                # Fraction of 1-ring neighbors that are also part of the contact set
                in_patch_fraction = contact_mask[nbr_idx].mean(axis=1)
                dual_areas_native *= in_patch_fraction

            area_nm2 = float(dual_areas_native.sum() * (self.base_res ** 2))
            areas_nm2.append(area_nm2)

        return areas_nm2[0], areas_nm2[1]

    def compare_pair_in_memory(
        self,
        body_id_a: int,
        body_id_b: int,
        threshold_native: float,
        voxel_size_nm: float,
    ) -> tuple[int, int, float, float]:
    
        indices_a, indices_b = self.adjacent_vertex_indices(
            body_id_a, body_id_b, threshold_native
        )

        voxel_min_counts, total_contact_score = self.count_contact_vertices_by_voxel(
            body_id_a, 
            body_id_b,
            (indices_a, indices_b),
            resolution_nm=voxel_size_nm,
        )
        max_area = max(self.vertex_span_surface_area(body_id_a, body_id_b, indices_a, indices_b))

        return (body_id_a, body_id_b, total_contact_score, max_area)
