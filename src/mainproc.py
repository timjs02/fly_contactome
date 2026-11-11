from numpy import ndarray
from typing import Any, Optional
from collections.abc import Mapping
import logging
from pathlib import Path

from collections.abc import Iterator, Sequence
from itertools import combinations, product

from navis import NeuronList, MeshNeuron
import navis.interfaces.neuprint as neu
import numpy as np
import pandas as pd
from numpy import ndarray

# from dataclass import dataclass
import preproc
from preproc import RunConfig

logging.basicConfig(level=logging.INFO)

"""@dataclass(frozen=False)
class Neuron:
    # Class representing one neuron
    
@dataclass(frozen=False)
class NeuronList(navis.Neuron)"""



logging.basicConfig(level=logging.INFO)

"""@dataclass(frozen=False)
class Neuron:
    # Class representing one neuron
    
@dataclass(frozen=False)
class NeuronList(navis.Neuron)"""



class NeuronProcessing:
    """Handle unit conversion and neuron annotation lookups (online and local).
    Args:
        base_res: Nanometers represented by one native coordinate unit.
    """

    def __init__(self, base_res: float = 8.0) -> None:
        # Each mesh vertex position is stored in native dataset units, while the
        # scientific thresholds and area metrics are reported in nanometres. This
        # conversion factor keeps the comparison logic consistent across both.
        self.base_res = base_res

    def get_neuprint_annotations(
        self, client: neu.Client, criteria: str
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


class NeuronDetection(NeuronProcessing):
    """Handle detection of nearby neurons based on annotation, mesh or other criteria.
    This class is intended to handle search at the neuropil or brain level, and is not intended for fine-grained contact detection between individual neurons.

    Args:
        NeuronProcessing (_type_):
    """

    def find_nearby_neurons(self, bodyId: int, threshold_nm: float):
        """Find neurons near a given neuron."""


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
    
    def __init__(
        self,
        meshdir1: Path | None = None,
        meshdir2: Path | None = None,
        neuprint_use: bool | None = None,
            neulist_a: dict[int, MeshNeuron] | None = None,
            neulist_b: dict[int, MeshNeuron] | None = None,
        same_type: bool = False,
        run_conf: RunConfig | None = None,
        base_res: float = 8.0,
    ) -> None:
        """Load mesh sets and prepare their bounds and spatial indexes.

        Args:
            meshdir1: Optional directory for the first mesh set.
            meshdir2: Optional directory for the second mesh set.
            base_res: Nanometers represented by one native coordinate unit.

        Raises:
            FileNotFoundError: If a provided mesh directory does not exist.
            NotADirectoryError: If a provided path is not a directory.
            ValueError: If a provided directory has no numeric-ID OBJ meshes.
        """
        self.base_res = base_res
        self.mesh_verts1: dict[int, np.ndarray]
        self.mesh_verts2: dict[int, np.ndarray]
        self.RunConfig = run_conf
        # Query caches: nearest-neighbor distances per body-ID pair and
        # full-mesh k-ring neighbor tables. They are invalidated whenever the
        # vertex data behind them is replaced (see _invalidate_query_caches).
        self._nn_distance_cache: dict[
            tuple[int, int], tuple[float, np.ndarray, np.ndarray]
        ] = {}
        self._knn_table_cache: dict[
            tuple[str, int, int], tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = {}

        # When the mode is not stated, infer it from the provided arguments so
        # local OBJ runs keep working without passing neuprint_use=False.
        if neuprint_use is None:
            neuprint_use = neulist_a is not None or neulist_b is not None

        if neuprint_use:
            if not neulist_a:
                raise ValueError("neuprint mode requires neulist_a")
            self.id_meshobj_map_a: dict[int, MeshNeuron] = neulist_a
            self._convertNlToArray("a", neulist_a)
            if same_type:
                self.id_meshobj_map_b: dict[int, MeshNeuron] = neulist_a
            elif neulist_b:
                self.id_meshobj_map_b: dict[int, MeshNeuron] = neulist_b
            else:
                raise ValueError(
                    "neuprint mode requires neulist_b when same_type is False"
                )
            self._convertNlToArray("b", self.id_meshobj_map_b)

        else:
            self.meshpaths1 = preproc.get_all_mesh_paths(meshdir1)
            if same_type and not (meshdir1 and meshdir2
                and Path(meshdir1).expanduser().resolve() == Path(meshdir2).expanduser().resolve()):
                raise ValueError("if same_type true then meshdir1 and meshdir2 must resolve to same dir")
            # A self-comparison needs only one copy of potentially large mesh data and indexes.
            # Reusing the same loaded arrays and KD-trees keeps the run memory footprint
            # manageable when comparing meshes against themselves.
            self.meshpaths2 = (
                self.meshpaths1 if same_type else preproc.get_all_mesh_paths(meshdir2)
            )

            self.mesh_verts1 = preproc.preload_meshes(self.meshpaths1)
            self.mesh_verts2 = (
                self.mesh_verts1
                if same_type
                else preproc.preload_meshes(self.meshpaths2)
            )
        
        self.meshbounds1 = preproc.preload_meshbounds(self.mesh_verts1)
        self.meshbounds2 = (
            self.meshbounds1
            if same_type
            else preproc.preload_meshbounds(self.mesh_verts2)
        )
        self.meshtrees1 = preproc.preload_meshtrees(self.mesh_verts1)
        self.meshtrees2 = (
            self.meshtrees1
            if same_type
            else preproc.preload_meshtrees(self.mesh_verts2)
        )
    
    def _convertNlToArray(self, target: str, neulist: dict[int, MeshNeuron]):
        """Convert a NeuronList to a dictionary of body IDs to vertex arrays.

        Args:
            target: A string indicating which mesh set to populate ('a' or 'b').
            neulist: A dictionary mapping body IDs to MeshNeuron objects.

        Raises:
            ValueError: If the target is not 'a' or 'b'.
        """
        if target == "a":
            self.mesh_verts1 = {bid: mesh.vertices for bid, mesh in neulist.items()}
        elif target == "b":
            self.mesh_verts2 = {bid: mesh.vertices for bid, mesh in neulist.items()}
        else:
            raise ValueError("target must be 'a' or 'b'")
        self._invalidate_query_caches()

    def _invalidate_query_caches(self) -> None:
        """Drop cached queries after the underlying mesh vertices change."""
        self._nn_distance_cache = {}
        self._knn_table_cache = {}

    def set_meshverts1(self, d: dict[int, ndarray]):
        self.mesh_verts1 = d
        self._invalidate_query_caches()
    def set_meshverts2(self, d: dict[int, ndarray]):
        self.mesh_verts2 = d
        self._invalidate_query_caches()
    
    def get_meshverts1(self):
        return self.mesh_verts1
    def get_meshverts2(self):
        return self.mesh_verts2

    @classmethod
    def from_neurons(
        cls,
        neurons1: Mapping[int, MeshNeuron],
        neurons2: Mapping[int, MeshNeuron] | None = None,
        *,
        base_res: float = 8.0,
    ) -> "NeuronComp":
        """Prepare the existing contact engine from in-memory navis meshes.

        Registry keys and neuron IDs must be matching integers. Every mesh must
        declare the same isotropic scale as ``base_res``; no coordinates, faces
        or dtypes are converted here. For a NeuronList use ``{n.id: n for n in
        neurons}`` after checking that IDs are unique.

        Mesh objects/arrays are borrowed, not copied. Treat their geometry and
        units as read-only while this comparison is in use. After transforming,
        processing or rescaling geometry, discard old contact indices and build
        a new comparison with this factory; external caches cannot auto-update.
        The mappings themselves are shallow snapshots.

        Omitting ``neurons2`` or supplying the same mapping shares both sides'
        objects, vertices, bounds and trees. Both cohorts must be nonempty.
        Mesh paths are empty for this in-memory API; the directory constructor
        and runner CLI remain unchanged. Bounds use vertices only, not attached
        connectors. Scientific methods and threshold semantics are unchanged.
        """
        scale = preproc._validate_mesh_scale(base_res)
        if not isinstance(neurons1, Mapping) or (
            neurons2 is not None and not isinstance(neurons2, Mapping)
        ):
            raise TypeError("neurons1 and neurons2 must be body-ID mappings")
        same_set = neurons2 is None or neurons2 is neurons1
        first = dict(neurons1)
        second = first if same_set else dict(neurons2)
        for registry in (first,) if same_set else (first, second):
            if not registry:
                raise ValueError("MeshNeuron comparisons require nonempty cohorts")
            for body_id, mesh in registry.items():
                preproc._validate_mesh_neuron(mesh, body_id, scale)

        comparison = cls(base_res=scale)
        comparison.neurons1, comparison.neurons2 = first, second
        comparison.mesh_verts1 = {bid: mesh.vertices for bid, mesh in first.items()}
        comparison.mesh_verts2 = (
            comparison.mesh_verts1
            if same_set
            else {bid: mesh.vertices for bid, mesh in second.items()}
        )
        comparison.meshbounds1 = preproc.preload_meshbounds(comparison.mesh_verts1)
        comparison.meshbounds2 = (
            comparison.meshbounds1
            if same_set
            else preproc.preload_meshbounds(comparison.mesh_verts2)
        )
        comparison.meshtrees1 = preproc.preload_meshtrees(comparison.mesh_verts1)
        comparison.meshtrees2 = (
            comparison.meshtrees1
            if same_set
            else preproc.preload_meshtrees(comparison.mesh_verts2)
        )
        if same_set:
            comparison.meshpaths2 = comparison.meshpaths1
        return comparison

    def get_vertices(
        self, body_id: int, indices: ndarray | None = None, *args, **kwargs
    ) -> ndarray:
        """Get vertices of a neuron after passing its body id and indices in class-owned meshvertices dicts, if no indices, then get all verts.

            Args:
                body_id (int): body id of neuron
                indices (ndarray | None, optional): indices of neuron vertices to return. Defaults to None.

            Raises:
                ValueError: bodyid in neither class-owned mesh dict 

            Returns:
                ndarray: vertices matching the indices or all vertices of neuron with bodyid
        """
        if body_id in self.mesh_verts1.keys():
            return (
                self.mesh_verts1[body_id][indices]
                if indices
                else self.mesh_verts1[body_id]
            )
        elif body_id in self.mesh_verts2.keys():
            return (
                self.mesh_verts2[body_id][indices]
                if indices
                else self.mesh_verts2[body_id]
            )
        raise ValueError("bodyid in neither class-owned mesh dict")

    def get_meshneuron(self, bodyid: int) -> MeshNeuron:
        """Return the mesh object behind a body ID.

        Only neuprint-mode runs hold full ``MeshNeuron`` objects; local OBJ runs
        store plain vertex arrays. Area-fraction and mesh-density criteria rely
        on mesh objects, so local runs raise here instead of reporting a
        fallback.

        Raises:
            ValueError: If the body ID is unknown or no mesh objects are loaded.
        """
        if not hasattr(self, "id_meshobj_map_a"):
            raise ValueError(
                "no mesh objects loaded; area-fraction and mesh-density "
                "criteria require neuprint-mode runs"
            )
        if bodyid in self.id_meshobj_map_a: return self.id_meshobj_map_a[bodyid]
        elif bodyid in self.id_meshobj_map_b: return self.id_meshobj_map_b[bodyid]
        raise ValueError("bodyid in neither meshobj map loaded")

    def adjacent_vertex_indices(
        self, body_id_a: int, body_id_b: int, threshold_native: float, *args, **kwargs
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

        # This is the core geometric gate for the pipeline: each mesh is queried
        # against the other with a nearest-neighbor threshold to find vertices that
        # are close enough to count as a contact candidate.
        vertices_a = self.get_vertices(body_id_a)
        vertices_b = self.get_vertices(body_id_b)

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

        # Query once at the largest threshold of the attached run config sweep
        # (or this threshold when no run config is attached), and reuse the
        # cached distances for every smaller threshold. One query per neuron
        # pair replaces one query per (pair, threshold) combination.
        upper_bound_native = threshold_native
        if self.RunConfig is not None:
            sweep_max_native = max(
                (self.get_native_units(t) for t in self.RunConfig.thresholds_nm),
                default=threshold_native,
            )
            upper_bound_native = max(upper_bound_native, sweep_max_native)

        distance_a, distance_b = self._pairwise_nn_distances(
            body_id_a, body_id_b, upper_bound_native
        )

        # A vertex qualifies when its nearest neighbor is strictly closer than
        # the threshold. SciPy's distance_upper_bound is exclusive: distances
        # equal to the query bound are returned as inf, so filtering the
        # cached distances with a strict "<" reproduces exactly the indices a
        # per-threshold query at this threshold would return.
        return (
            np.flatnonzero(distance_a < threshold_native),
            np.flatnonzero(distance_b < threshold_native),
        )

    def _pairwise_nn_distances(
        self,
        body_id_a: int,
        body_id_b: int,
        upper_bound_native: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return cached bidirectional nearest-neighbor distances for one pair.

        Each mesh's vertices are queried once against the other mesh's KDTree
        with ``distance_upper_bound=upper_bound_native``. Vertices outside the
        partner's axis-aligned bounding box expanded by the upper bound are
        skipped: their nearest neighbor is necessarily farther than the bound,
        so they cannot qualify at any threshold not exceeding it and their
        distances stay ``inf``. This keeps the query small when two meshes
        overlap only partially.

        Distances are cached per body-ID pair and reused while a cached query
        bound covers the requested one, so threshold sweeps share a single
        query per pair.

        Args:
            body_id_a: Body ID in ``self.mesh_verts1``.
            body_id_b: Body ID in ``self.mesh_verts2``.
            upper_bound_native: Exclusive nearest-neighbor search bound, in
                mesh-native units. Must be finite and positive.

        Returns:
            A pair ``(distances_a, distances_b)``. ``distances_a[i]`` is the
            distance from vertex ``i`` of mesh A to its nearest mesh-B vertex
            (``inf`` when farther than the bound or outside the cropped
            region), and symmetrically for ``distances_b``.

        Raises:
            ValueError: If either mesh has no vertices or the bound is not
                finite and positive.
        """
        cached = self._nn_distance_cache.get((body_id_a, body_id_b))
        if cached is not None and cached[0] >= upper_bound_native:
            return cached[1], cached[2]

        vertices_a = self.mesh_verts1[body_id_a]
        vertices_b = self.mesh_verts2[body_id_b]
        if len(vertices_a) == 0 or len(vertices_b) == 0:
            raise ValueError("pairwise queries require both meshes to be non-empty")
        if not np.isfinite(upper_bound_native) or upper_bound_native <= 0:
            raise ValueError("query bound must be finite and strictly positive")
        margin = upper_bound_native

        distances: list[np.ndarray] = []
        # One entry per direction: query points, the partner tree, partner bounds.
        directions = (
            (vertices_a, self.meshtrees2[body_id_b], self.meshbounds2[body_id_b]),
            (vertices_b, self.meshtrees1[body_id_a], self.meshbounds1[body_id_a]),
        )
        for query_points, partner_tree, partner_bounds in directions:
            distances_one = np.full(len(query_points), np.inf)
            min_b, max_b = partner_bounds
            # Only points inside the partner's bounding box expanded by the
            # margin can have a neighbor within the bound; skip the rest.
            inside = np.all(
                (query_points >= min_b - margin) & (query_points <= max_b + margin),
                axis=1,
            )
            if inside.any():
                distances_one[inside] = partner_tree.query(
                    query_points[inside], k=1, distance_upper_bound=margin
                )[0].ravel()
            distances.append(distances_one)

        self._nn_distance_cache[(body_id_a, body_id_b)] = (
            upper_bound_native,
            distances[0],
            distances[1],
        )
        return distances[0], distances[1]

    def count_contact_vertices_by_voxel(
        self,
        body_id_a: int,
        body_id_b: int,
        adj_verts_idx: tuple[np.ndarray, np.ndarray],
        resolution_nm: float,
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
        resolution = self.get_native_units(
            resolution_nm
        )  # Convert resolution (nm) to native units

        try:
            resolution = float(resolution)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "resolution must be finite and strictly positive"
            ) from error
        if not np.isfinite(resolution) or resolution <= 0:
            raise ValueError("resolution must be finite and strictly positive")

        # The voxel score is a geometric proxy, not a true area measurement. It
        # bins nearby vertices into small cubes and records the minimum count in any
        # cube shared by both meshes, which is a useful summary of how tightly the
        # contact region is sampled.
        point_clouds = []
        for name, points in zip(
            ("vertices_a", "vertices_b"),
            (
                self.mesh_verts1[body_id_a][adj_verts_idx[0]],
                self.mesh_verts2[body_id_b][adj_verts_idx[1]],
            ),
        ):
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
                {
                    tuple(index): int(count)
                    for index, count in zip(voxel_indices, counts)
                }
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
        """Return the area of fully selected triangles in one mesh, in nm².

        A triangle contributes only when all three of its vertex indices are
        present in ``adjacent_indices``. To estimate a two-mesh patch, call
        this method once per mesh and combine the returned areas as needed.
        """
        try:
            base_res = float(self.base_res)
        except (TypeError, ValueError) as error:
            raise ValueError("base_res must be finite and strictly positive") from error
        if not np.isfinite(base_res) or base_res <= 0:
            raise ValueError("base_res must be finite and strictly positive")

        # The triangle-patch area is the geometric footprint of the contact region.
        # We only keep triangles whose three vertices all lie in the nearby subset,
        # which isolates the mesh patch that is actually inside the thresholded
        # contact zone rather than the entire neuron surface.
        vertices = np.asarray(vertices)
        faces = np.asarray(faces)
        adjacent_indices = np.asarray(adjacent_indices)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError("vertices must have shape (n_vertices, 3)")
        if not np.issubdtype(vertices.dtype, np.number) or np.issubdtype(
            vertices.dtype,
            np.complexfloating,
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
            adjacent_indices.dtype,
            np.integer,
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
        return patch_area * base_res**2

    def boxes_overlap(self, body_id_a: int, body_id_b: int, margin: float) -> bool:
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

    def get_aabb_pair_batches(
        self,
        mesh_ids_a: Sequence[int],
        mesh_ids_b: Sequence[int],
        *,
        same_type: bool,
        threshold_native: float,
        batch_size: int,
    ) -> Iterator[list[tuple[int, int]]]:
        """Yield bounded groups of pairs whose existing AABBs overlap.

        Args:
            comparison: Preloaded comparison object providing mesh bounds.
            mesh_ids_a: Body IDs in the first mesh set.
            mesh_ids_b: Body IDs in the second mesh set.
            same_directory: Use unique unordered pairs for a self-comparison.
            threshold_native: Bounding-box margin in mesh-native units.
            batch_size: Maximum number of candidate pairs yielded at once.
                (usually take e.g. max(run_config.workers * 4, 1) )
        Yields:
            Batches of body-ID pairs that pass the existing AABB test.
        """
        ordered_a = sorted(mesh_ids_a)
        if same_type:
            possible_pairs = combinations(ordered_a, 2)
        else:
            possible_pairs = product(ordered_a, sorted(mesh_ids_b))

        batch: list[tuple[int, int]] = []
        # The expensive mesh-comparison work is only worth scheduling for pairs whose
        # axis-aligned bounding boxes already overlap in the native coordinate frame.
        # This cheap pruning step avoids submitting a large number of irrelevant jobs to
        # the thread pool while still preserving the exact geometry checks later.
        for body_id_a, body_id_b in possible_pairs:
            # Reuse NeuronComp's precomputed bounds and pruning rule before scheduling work.
            if not self.boxes_overlap(body_id_a, body_id_b, threshold_native):
                continue
            batch.append((body_id_a, body_id_b))
            if len(batch) == batch_size:
                yield batch
                batch = []
        if batch:
            yield batch
            
    def _knn_edge_table(
        self,
        side: str,
        body_id: int,
        full_verts: np.ndarray,
        tree: Any,
        k_ring: int,
        needed_idx: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return lazily filled per-vertex mean edge lengths and neighbor indices.

        The table covers the whole mesh but is only populated for vertices that
        have been requested through ``needed_idx``; missing entries are
        computed with one KDTree query for just those vertices. Concurrent
        threads may compute the same entry twice, which is harmless because
        the values are deterministic.

        Args:
            side: ``"a"`` for ``mesh_verts1`` or ``"b"`` for ``mesh_verts2``.
            body_id: Body ID of the mesh.
            full_verts: Vertices of the mesh, shaped ``(n, 3)``.
            tree: KDTree built from ``full_verts``.
            k_ring: Number of mesh neighbors used to estimate local spacing.
            needed_idx: Sorted unique vertex indices that must be available.

        Returns:
            ``(mean_edge_native, neighbor_indices)`` with shapes ``(n,)`` and
            ``(n, k)``; rows outside ``needed_idx`` may be unfilled.
        """
        # k=1 is the vertex itself (distance 0), so query one extra neighbor.
        k_query = min(k_ring + 1, len(full_verts))
        key = (side, body_id, k_query)
        entry = self._knn_table_cache.get(key)
        if entry is None:
            entry = self._knn_table_cache.setdefault(
                key,
                (
                    np.zeros(len(full_verts), dtype=np.float64),
                    np.zeros((len(full_verts), k_query - 1), dtype=np.int32),
                    np.zeros(len(full_verts), dtype=bool),
                ),
            )
        mean_edge, nbr_idx, computed = entry

        missing = needed_idx[~computed[needed_idx]]
        if missing.size:
            dists, nbr_indices = tree.query(full_verts[missing], k=k_query)
            mean_edge[missing] = np.asarray(dists[:, 1:], dtype=float).mean(axis=1)
            nbr_idx[missing] = np.asarray(nbr_indices[:, 1:])
            computed[missing] = True
        return mean_edge, nbr_idx

    def vertex_span_surface_area(
        self,
        body_id_a: int,
        body_id_b: int,
        indices_a: np.ndarray,
        indices_b: np.ndarray,
        k_ring: int = 6,
        weight_by_contact_neighbors: bool = True,
    ) -> tuple[np.float64, np.float64]:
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

        areas_nm2: list[np.float64] = []
        specs = (
            (
                "mesh_a",
                self.mesh_verts1[body_id_a],
                self.meshtrees1[body_id_a],
                indices_a,
            ),
            (
                "mesh_b",
                self.mesh_verts2[body_id_b],
                self.meshtrees2[body_id_b],
                indices_b,
            ),
        )

        for side, (name, full_verts, tree, idx) in zip(("a", "b"), specs):
            idx = np.asarray(idx)
            if idx.ndim != 1 or (
                idx.size > 0 and not np.issubdtype(idx.dtype, np.integer)
            ):
                raise ValueError(f"{name} indices must be a 1D integer array")

            # Empty selection or mesh with < 2 vertices cannot span an area
            if idx.size == 0 or len(full_verts) < 2:
                areas_nm2.append(np.float64(0.0))
                continue

            if idx.min() < 0 or idx.max() >= len(full_verts):
                raise ValueError(f"{name} indices contain out-of-range values")

            # Deduplicate indices via a boolean mask over the full vertex array
            contact_mask = np.zeros(len(full_verts), dtype=bool)
            contact_mask[idx] = True
            unique_idx = np.flatnonzero(contact_mask)

            # Mean local edge length and k-ring neighbors depend only on the
            # mesh, not on the threshold or voxel size, so each vertex is
            # queried once and reused across the whole sweep.
            body_id = body_id_a if side == "a" else body_id_b
            mean_edge_all, nbr_idx_all = self._knn_edge_table(
                side, body_id, full_verts, tree, k_ring, unique_idx
            )
            mean_edge_native = mean_edge_all[unique_idx]
            nbr_idx = nbr_idx_all[unique_idx].astype(np.intp, copy=False)

            # Barycentric dual cell area per vertex: 2 * (sqrt(3)/4) * l_i^2
            dual_areas_native: np.float64 = (np.sqrt(3.0) / 2.0) * np.square(mean_edge_native)

            if weight_by_contact_neighbors:
                # Fraction of 1-ring neighbors that are also part of the contact set
                in_patch_fraction = np.float64(contact_mask[nbr_idx].mean(axis=1))
                dual_areas_native *= in_patch_fraction

            area_nm2 = np.float64(dual_areas_native.sum() * (self.base_res**2))
            areas_nm2.append(area_nm2)

        return areas_nm2[0], areas_nm2[1]

    def compare_pair_in_memory(
        self,
        body_id_a: int,
        body_id_b: int,
        threshold_nm: float,
        voxel_size_nm: float,
        analysis_criteria: list[str]
    ) -> dict[str, Any]:
        """Return the shared-voxel score and minimum vertex-span area for one pair.

        ``threshold_native`` is expressed in mesh coordinate units;
        ``voxel_size_nm`` is converted from nanometers by the existing voxel
        counting method. The reported area is the smaller of the two
        vertex-span estimates, one from each neuron, in square nanometers.

        Returns:
            A dict with ``body_id_a``, ``body_id_b``, ``threshold_nm`` and
            ``voxel_size_nm`` plus one entry per requested criterion:
            ``total_contact_score`` (shared-voxel vertex count, unweighted),
            ``min_area`` (nm²), ``min_area_frac`` (dimensionless),
            ``save_adj_vertices_a/b`` (native-unit coordinates),
            ``mesh_density_a/b`` and ``min_frac_adj`` (dimensionless).

        Raises:
            ValueError: If ``analysis_criteria`` is empty.
        """
        threshold_native = self.get_native_units(threshold_nm)
        indices_a, indices_b = self.adjacent_vertex_indices(
            body_id_a, body_id_b, threshold_native
        )
        total_contact_score: int = 0
        min_area: np.float64 = np.float64(0)
        if not analysis_criteria: raise ValueError("No valid analysis criteria provided.")
        res: dict[str, Any] = {
            "body_id_a": body_id_a,
            "body_id_b": body_id_b,
            "threshold_nm": threshold_nm,
            "voxel_size_nm": voxel_size_nm,
        }
        # Both area criteria use the same per-side vertex-span areas, so compute
        # them once per pair instead of once per criterion.
        areas: tuple[np.float64, np.float64] | None = None
        if (
            "min_vertex_span_area" in analysis_criteria
            or "min_vertex_span_area_frac" in analysis_criteria
        ):
            areas = self.vertex_span_surface_area(
                body_id_a, body_id_b, indices_a, indices_b
            )
        if "shared_voxel_score" in analysis_criteria:
            voxel_min_counts, total_contact_score = self.count_contact_vertices_by_voxel(
                body_id_a=body_id_a,
                body_id_b=body_id_b,
                adj_verts_idx=(indices_a, indices_b),
                resolution_nm=voxel_size_nm,
            )
            res.update({"total_contact_score": total_contact_score})
        if "min_vertex_span_area" in analysis_criteria:
            assert areas is not None
            min_area = min(areas)
            res.update({"min_area": min_area})
        if "min_vertex_span_area_frac" in analysis_criteria:
            # PRECONDITION: WATERTIGHT MESH
            assert areas is not None
            area_a, area_b = areas
            total_a, total_b = self.get_meshneuron(body_id_a).trimesh.area*(self.base_res**2), self.get_meshneuron(body_id_b).trimesh.area*(self.base_res**2)
            min_area_frac = min(area_a / total_a, area_b / total_b)
            res.update({"min_area_frac": min_area_frac})
        if "save_adj_vertices" in analysis_criteria:
            res.update({"save_adj_vertices_a": self.mesh_verts1[body_id_a][indices_a]})
            res.update({"save_adj_vertices_b": self.mesh_verts2[body_id_b][indices_b]})
        if "mesh_density" in analysis_criteria:
            # PRECONDITION: WATERTIGHT MESH
            dens_a = self.id_meshobj_map_a[body_id_a].trimesh.density
            dens_b = self.id_meshobj_map_b[body_id_b].trimesh.density
            res.update({"mesh_density_a": dens_a, "mesh_density_b": dens_b})
        if "min_frac_adj_verts" in analysis_criteria:
            frac_adj_a = len(indices_a) / len(self.mesh_verts1[body_id_a]) if len(self.mesh_verts1[body_id_a]) > 0 else 0
            frac_adj_b = len(indices_b) / len(self.mesh_verts2[body_id_b]) if len(self.mesh_verts2[body_id_b]) > 0 else 0
            min_frac_adj = min(frac_adj_a, frac_adj_b)
            res.update({"min_frac_adj": min_frac_adj})
        
        return res
