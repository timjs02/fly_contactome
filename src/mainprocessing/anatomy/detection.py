from collections.abc import Mapping
from numbers import Integral, Real

import navis.interfaces.neuprint as neu
import numpy as np
import pandas as pd
import trimesh
from navis import MeshNeuron
from navis.interfaces.neuprint import Client
from neuprint import NeuronCriteria
from trimesh.collision import CollisionManager

from preprocessing import neuprint_io as preproc

_NEURON_MESH_FETCH_BATCH_SIZE = 10


class NeuronDetection:
    """Find nearby neuPrint neurons using ROI membership and mesh geometry.

    Args:
        client: Initialized neuPrint client for the selected dataset.
        base_res: Nanometers represented by one native mesh coordinate unit.
    """

    def __init__(self, client: Client, base_res: float = 8.0) -> None:
        """Initialize nearby-neuron detection with a client and coordinate scale."""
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
