import math
from collections.abc import Iterator, Mapping, Sequence
from itertools import combinations, product
from numbers import Integral
from pathlib import Path
from typing import Any

import navis
import ncollpyde
import numpy as np

from config import RunConfig
from mainprocessing.anatomy.roi import NeuronProcessing
from preprocessing import mesh_io

_SURFACE_SAMPLE_CHUNK_SIZE = 4096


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
        """Initialize the mesh registry and its spatial caches."""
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
            meshpaths = mesh_io.get_all_mesh_paths(Path(directory))
            verts_by_id = mesh_io.preload_meshes(meshpaths)
            for bid, verts in verts_by_id.items():
                key = int(bid)
                # If preproc exposes faces per path/id, attach them; otherwise wrap vertices
                faces = None
                if hasattr(mesh_io, "load_obj_faces"):
                    faces = mesh_io.load_obj_faces(meshpaths[key]) if isinstance(meshpaths, Mapping) else None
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
            meshpaths = mesh_io.get_all_mesh_paths(directory)
            verts_map = mesh_io.preload_meshes(meshpaths)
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
        self._bounds = mesh_io.preload_meshbounds(self._vertices)
        self._trees = mesh_io.preload_meshtrees(self._vertices)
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
        self._bounds[key] = mesh_io.preload_meshbounds({key: verts_arr})[key]
        self._trees[key] = mesh_io.preload_meshtrees({key: verts_arr})[key]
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
            distances = target.distance(samples, signed=False, threads=True)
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
