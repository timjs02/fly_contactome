from pathlib import Path
<<<<<<< HEAD
from networkx import neighbors
import pywavefront
=======
>>>>>>> e00e083 (setup on omarchypc)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging
import navis
import navis.interfaces.neuprint as neu
from typing import Optional, List
from scipy.spatial import KDTree, cKDTree
""" 
Conceptual overview:
    We have a neuron with annotations. One value is the bodyId, a unique identifier for the neuron. 
    We also have a mesh representation of the neuron, which is a 3D model that can be used to visualize the neuron in space. 
    The mesh is typically stored in an .obj file format, which contains the vertices and faces of the 3D model.
    These obj files contain as names the bodyId of the neuron, so we can use this to link the mesh to the neuron annotations.
    
    Idea:
    Get neuron soma locations, find nearby neurons, via distance 
"""

class NeuronProcessing:
    def __init__(self, resolution: float = 8.0) -> None:
        self.resolution = resolution # voxel resolution [nm], default 8 nm x 8 nm x 8 nm per coordinate unit
        
    def get_neuprint_annotations(self, client: neu.Client, criteria: str) -> pd.DataFrame:
        """
        Fetch neuron annotations from the neuprint server based on given criteria.
        Args:
                criteria (str): The criteria to filter neurons (e.g., neuron type), see NeuronCriteria class in neuprint.
                client (neu.Client): An instance of the neuprint Client.

        Returns:
                pd.DataFrame: A DataFrame containing neuron annotations.
        """

        try:
            if client is not None:
                neurons, syndist = neu.fetch_neurons(criteria=criteria, client=client)
                return neurons
        except Exception as e:
            logging.error(f"Error fetching neuron annotations: {e}")
            return pd.DataFrame()
    
    def get_neurontype_bybodyid(self, bodyId: int, dataset: pd.DataFrame) -> str:
        """
        Extract the neuron type from a neuron DataFrame based on bodyId.
        
        Args:
            bodyId (int): The unique identifier for the neuron.
        """
        row = dataset[dataset["bodyId"] == bodyId]
        if row.empty:
            return f"No annotation found for bodyId {bodyId}"
        else:
            return row["type"].iloc[0]


    def get_neurons_bytype(self, neuron_type: str, dataset: pd.DataFrame) -> pd.DataFrame:
        """
        Fetch neuron annotations for a given neuron type from a local dataset.

        Args:
            neuron_type (str): The type of neuron to fetch annotations for.
            dataset (pd.DataFrame): The local dataset containing neuron annotations.

        Returns:
            pd.DataFrame: A DataFrame containing neuron annotations.
        """
        try:
            neurons = dataset[dataset['type'] == neuron_type]
            return neurons
        except Exception as e:
            logging.error(f"Error fetching local neuron annotations: {e}")
            return pd.DataFrame()

    def get_native_units(self, real_units: float) -> float:
        """
        Convert a value from nanometers to the dataset-native units.

        Args:
            real_units (float): The real unit value in nanometers.

        Returns:
            float: The corresponding value in native units.
        """
        return real_units / self.resolution

    def adjacent_vertices(
        self,
        vertices_a: np.ndarray,
        vertices_b: np.ndarray,
        threshold_nm: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return vertices in each mesh that are near any vertex in the other.

        A vertex is included when its nearest vertex in the other array has a
        Euclidean distance less than or equal to ``threshold``. The returned
        arrays preserve each input's coordinate values and order.

        Args:
            vertices_a: First mesh's vertex coordinates, shaped ``(n, 3)``.
            vertices_b: Second mesh's vertex coordinates, shaped ``(m, 3)``.
            threshold_nm: Inclusive maximum distance, in nm. Must be finite and non-negative.

        Returns:
            A pair ``(near_a, near_b)``. ``near_a`` contains vertices from
            ``vertices_a`` near at least one vertex in ``vertices_b``;
            ``near_b`` contains the reciprocal matches. Each result has shape
            ``(number_of_matches, 3)``. The number of matched vertices in each
            mesh is available as ``len(near_a)`` and ``len(near_b)``.

        Raises:
            ValueError: If an input is not a finite ``(n, 3)`` array, or if
                ``threshold`` is negative or non-finite.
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
            return vertices_a[:0].copy(), vertices_b[:0].copy()

        
        # Build one spatial index per mesh; each query below searches only the other mesh.
        tree_a = KDTree(vertices_a, balanced_tree=True)
        tree_b = KDTree(vertices_b, balanced_tree=True)

        # For each A vertex, find its nearest B vertex; the distance bound avoids
        # searching for matches beyond the cutoff (those distances are returned as inf).
        distance_a, _ = tree_b.query(vertices_a, k=1, distance_upper_bound=threshold)

        # Repeat in the opposite direction so qualifying vertices from both meshes are kept.
        distance_b, _ = tree_a.query(vertices_b, k=1, distance_upper_bound=threshold)

        # A finite nearest-neighbor distance means that vertex found a match within threshold.
        near_a = vertices_a[np.isfinite(distance_a)]
        near_b = vertices_b[np.isfinite(distance_b)]
        return near_a, near_b


    # revise
        """idea:
        Voxel contact proxy: navis.voxelize is relevant: 
        it can voxelize mesh vertices and optionally store per-voxel point counts 
        with counts=True. It is not a drop-in replacement for your shared-voxel/minimum-count score. 
        To compare two outputs, voxelize them at the same pitch and with common bounds/grid alignment, 
        then combine their counts. Navis’s voxelization counts sampled vertices; 
        it does not turn your score into a calibrated contact area.
        """
    def count_contact_vertices_by_voxel(
        self,
        nearby_vertices: tuple[np.ndarray, np.ndarray],
        resolution_nm: float
    ) -> tuple[dict[tuple[int, int, int], int], int]:
        """Count shared-voxel vertex support as a contact proxy.

        Each input point cloud is binned independently into cubic voxels
        anchored at coordinate origin. For every voxel occupied by both
        clouds, the result stores the smaller of their two vertex counts.
        The sum is a vertex-count proxy, not a calibrated contact area; it is
        sensitive to mesh sampling density.

        Args:
            nearby_vertices: The pair of point arrays returned by
                ``find_nearby_mesh_vertices``.
            resolution_nm: Cubic voxel side length in which to count minimum vertices, in nm. Defaults to 100.

        Returns:
            A pair ``(voxel_min_counts, total_score)``. The dictionary voxel_min_counts maps
            integer ``(ix, iy, iz)`` voxel indices to positive minimum vertex counts per voxel.
            The int total_score is the sum of all minimum counts across all voxels.

        Raises:
            ValueError: If the input is not a pair of finite ``(n, 3)`` arrays
                or if ``resolution`` is not finite and strictly positive.
        """
        resolution = self.get_native_units(resolution_nm)  # Convert resolution (nm) to native units
        
        if not isinstance(nearby_vertices, tuple) or len(nearby_vertices) != 2:
            raise ValueError("nearby_vertices must be a pair of point arrays")

        try:
            resolution = float(resolution)
        except (TypeError, ValueError) as error:
            raise ValueError("resolution must be finite and strictly positive") from error
        if not np.isfinite(resolution) or resolution <= 0:
            raise ValueError("resolution must be finite and strictly positive")

        point_clouds = []
        for name, points in zip(("vertices_a", "vertices_b"), nearby_vertices):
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
        
    def find_nearby_neurons(self, bodyId: int, locations: list, annotations: pd.DataFrame, threshold_nm: float, resolution_nm: int = 8) -> pd.DataFrame:
        """
        Find neurons within a distance threshold of a target neuron using local annotations.

        Args:
            bodyId: The bodyId of the target neuron.
            locations: A list of locations to check for nearby neurons.
            annotations: A DataFrame containing local neuron annotations with somaLocation.
            threshold_nm: Maximum distance in nanometers.
            resolution_nm: Voxel resolution in nanometers (default is 8).

        Returns:
            Local neuron annotations with a distance_nm column, excluding the target.
        """
        threshold = self.get_native_units(threshold_nm)  # Convert threshold to native units
    