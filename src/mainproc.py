from typing import Any, Optional, TypeVar
import logging
from pathlib import Path
from collections.abc import Callable, Iterable, Iterator, Sequence, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations, product
from os import cpu_count

import matplotlib.pyplot as plt

from scipy.spatial import KDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.interpolate import splprep, splev
from sklearn.cluster import DBSCAN
from sklearn.neighbors import KernelDensity
import math
import numpy as np
import pandas as pd

import navis
from navis import NeuronList, MeshNeuron, TreeNeuron
import navis.interfaces.neuprint as neu

# from dataclass import dataclass
import preproc
from preproc import RunConfig

logging.basicConfig(level=logging.INFO)

_ParallelItem = TypeVar("_ParallelItem")
_ParallelResult = TypeVar("_ParallelResult")

"""@dataclass(frozen=False)
class Neuron:
    # Class representing one neuron
"""    


@dataclass(frozen=True)
class BushExtractionResult:
    """Per-column bush meshes and diagnostics from spline-guided assignment."""

    bushes_by_column: dict[
        tuple[object, object, str], tuple[TreeNeuron, MeshNeuron]
    ]
    uncertain_node_ids: np.ndarray
    node_diagnostics: pd.DataFrame
    mesh_diagnostics: pd.DataFrame
    uncertain_mesh: MeshNeuron | None
    source_vertex_count: int
    unique_bush_vertex_count: int
    uncertain_face_count: int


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

def build_splines(df_pins: pd.DataFrame):
    """Build splines from neuprint column pin query result dataframe.

    Args:
        pin_dataframe (pd.DataFrame): DataFrame containing the column pin data

    Returns:
        _type_: _description_
    """
    # Build piecewise linear (k=1) splines for ALL columns to define the global grid
    spline_dict = {}
    single_pin_cols = []

    for (hex1, hex2, hemi), group in df_pins.groupby(['hex1', 'hex2', 'hemi']):
        pts = group.sort_values('depth')[['x', 'y', 'z']].values
        if len(pts) >= 2:
            # k=1 ensures strict linear dot-to-dot connection (no smoothing)
            tck, _ = splprep(pts.T, s=0, k=1)
            u_fine = np.linspace(0, 1, 1000)
            spline_dict[(hex1, hex2, hemi)] = np.array(splev(u_fine, tck)).T
        elif len(pts) == 1:
            single_pin_cols.append(((hex1, hex2, hemi), pts[0]))
    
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

class bushesamongtrees:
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

    ColumnKey = tuple[object, object, str]
    SplineMap = Mapping[ColumnKey, np.ndarray]
    MeshMap = Mapping[int, MeshNeuron]

    def __init__(self, mesh_map: MeshMap, spline_map: SplineMap) -> None:
        """Store loaded meshes by body ID and splines by column key."""
        if not isinstance(mesh_map, Mapping):
            raise TypeError("mesh_map must be a mapping of body IDs to meshes")
        if not isinstance(spline_map, Mapping):
            raise TypeError("spline_map must be a mapping of column keys to splines")

        self.mesh_map: dict[int, MeshNeuron] = dict(mesh_map)
        self.spline_map: dict[tuple[object, object, str], np.ndarray] = dict(
            spline_map
        )
        self.local_splines: dict[tuple[object, object, str], np.ndarray] = {}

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

    @staticmethod
    def select_splines_in_neuron_bounds(
        spline_map: SplineMap,
        neuron: MeshNeuron,
        *,
        padding_nm: float = 2000.0,
        voxel_size_nm: float = 8.0,
    ) -> dict[tuple[object, object, str], np.ndarray]:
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

        vertices = np.asarray(neuron.vertices, dtype=float)
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or len(vertices) == 0
            or not np.isfinite(vertices).all()
        ):
            raise ValueError("neuron.vertices must be a finite, non-empty (N, 3) array")

        padding_native = padding_nm / voxel_size_nm
        vertex_tree = KDTree(vertices)
        selected: dict[tuple[object, object, str], np.ndarray] = {}

        for key, spline in spline_map.items():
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

            nearest_distances, _ = vertex_tree.query(points)
            if np.any(nearest_distances <= padding_native):
                selected[key] = points

        return selected

    def set_selected_splines(self, splines: SplineMap):
        self.local_splines = splines

    def iter_spline_projections(
        self,
        body_id: int,
        *,
        voxel_size_nm: float = 8.0,
    ) -> Iterator[tuple[ColumnKey, pd.DataFrame]]:
        """Yield each nearby spline's vertex projection for one mesh on demand."""
        try:
            neuron = self.mesh_map[body_id]
        except KeyError as error:
            raise KeyError(f"No mesh loaded for body ID {body_id}") from error

        for column_key, spline_points in self.local_splines.items():
            yield column_key, self.snap_vertices_to_spline(
                spline_points,
                neuron,
                voxel_size_nm=voxel_size_nm,
            )

    def snap_vertices_to_spline(
        self,
        spline_key: ColumnKey,
        body_id: int,
        voxel_size_nm: float = 8,
    ) -> pd.DataFrame:
        """Project every mesh vertex to the closest point on a spline polyline.

        Returns one row per source vertex, including its original index,
        projected point, cumulative spline position, and radial distance. XYZ
        columns remain in native coordinate units; distances and arclength are
        reported in nanometres.
        """
        spline_points = np.asarray(self.local_splines[spline_key], dtype=float)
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
        nearest_vertex_distances, _ = vertex_tree.query(vertices)
        segment_midpoints = segment_starts + segment_vectors / 2.0
        segment_tree = KDTree(segment_midpoints)
        
        # Searching segment midpoints within upper bound plus half the longest
        # segment is guaranteed to include the closest segment.
        search_radii = nearest_vertex_distances + segment_lengths.max() / 2.0

        nearest_points = np.empty_like(vertices)
        radial_distances = np.empty(len(vertices), dtype=float)
        nearest_segment_indices = np.empty(len(vertices), dtype=np.intp)
        fractions = np.empty(len(vertices), dtype=float)

        for vertex_index, (vertex, radius) in enumerate(zip(vertices, search_radii)):
            # Candidates are seg midpoints within search radius from vertices
            candidates = segment_tree.query_ball_point(vertex, radius)
            if not candidates:
                # The upper-bound argument guarantees at least one candidate.
                raise RuntimeError(
                    f"No spline segment candidates found for mesh vertex {vertex_index}"
                )
            candidate_indices = np.asarray(candidates, dtype=np.intp)
            candidate_vectors = segment_vectors[candidate_indices]
            # Offset from each candidate segment start to the mesh vertex:
            # offset = vertex - segment_start.
            offsets = vertex - segment_starts[candidate_indices]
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
            candidate_distances = np.linalg.norm(candidate_points - vertex, axis=1)
            best = int(np.argmin(candidate_distances))
            local_segment_index = int(candidate_indices[best])
            source_segment_index = int(original_segment_indices[local_segment_index])
            fraction = float(candidate_fractions[best])

            nearest_points[vertex_index] = candidate_points[best]
            radial_distances[vertex_index] = candidate_distances[best] * voxel_size_nm
            nearest_segment_indices[vertex_index] = source_segment_index
            fractions[vertex_index] = fraction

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
    def plot_1D_spline_distribution(
        vertex_projection: pd.DataFrame,
        *,
        bins: int = 10,
        kde: bool = False,
        kde_bandwidth_nm: float | None = None,
        ax: Any | None = None,
    ) -> tuple[Any, Any]:
        """Plot vertex arclength density with an optional fixed-bandwidth KDE.

        Matplotlib determines the bin width and edges from ``bins`` and the
        range of the vertex arclength values.
        """
        positions = vertex_projection["arclength_nm"].to_numpy(dtype=float)
        if (
            isinstance(bins, bool)
            or not isinstance(bins, (int, np.integer))
            or bins <= 0
        ):
            raise ValueError("bins must be a positive integer")
        if "arclength_nm" not in vertex_projection:
            raise ValueError("vertex_projection must contain 'arclength_nm'")
        if len(positions) == 0 or not np.isfinite(positions).all():
            raise ValueError("vertex_projection must contain finite arclength values")
        if np.any(positions < 0):
            raise ValueError("arclength_nm values must be non-negative")
        if kde and (
            kde_bandwidth_nm is None
            or not math.isfinite(kde_bandwidth_nm)
            or kde_bandwidth_nm <= 0
        ):
            raise ValueError("kde_bandwidth_nm must be finite and positive when kde=True")
        if ax is None:
            figure, axis = plt.subplots()
        else:
            axis = ax
            figure = axis.figure

        densities, edges, _ = axis.hist(
            positions,
            bins=int(bins),
            density=True,
            alpha=0.45,
            label="Vertices",
        )
        mode_index = int(np.argmax(densities))
        mode_s_nm = (edges[mode_index] + edges[mode_index + 1]) / 2.0
        axis.axvline(mode_s_nm, color="tab:red", linestyle="--", label="Histogram mode")
        axis.set_xlabel("Arclength along spline (nm)")
        axis.set_ylabel("Probability density")
        if kde:
            estimator = KernelDensity(kernel="gaussian", bandwidth=kde_bandwidth_nm)
            estimator.fit(positions.reshape(-1, 1))
            grid = np.linspace(edges[0], edges[-1], 500).reshape(-1, 1)
            axis.plot(
                grid[:, 0],
                np.exp(estimator.score_samples(grid)),
                label=f"Gaussian KDE (bandwidth={kde_bandwidth_nm:g} nm)",
            )
        axis.legend()
        axis.set_title(f"Vertex distribution along spline (bins={int(bins)})")
        return figure, axis

    @staticmethod
    def find_vertical_bush_boundary(
        vertex_projection: pd.DataFrame,
        spline_points: np.ndarray,
        *,
        voxel_size_nm: float,
        bin_size_nm: float = 100.0,
        percentile: float = 95.0,
    ) -> VerticalBushBoundary:
        """Find the smallest histogram-bin interval around the global mode that
        contains the requested fraction of projected vertices.
        """
        if not math.isfinite(percentile) or not 0 < percentile <= 100:
            raise ValueError("percentile must be greater than 0 and at most 100")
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
        counts, edges = bushesamongtrees._histogram_1d(vertex_projection, bin_size_nm)
        mode_index = int(np.argmax(counts))
        target_count = math.ceil(counts.sum() * percentile / 100.0)
        cumulative = np.concatenate(([0], np.cumsum(counts)))
        best_interval: tuple[int, int, int] | None = None

        for lower_index in range(mode_index + 1):
            # For each possible lower edge, find the first upper edge that
            # contains enough observations while still including the mode bin.
            required_prefix = cumulative[lower_index] + target_count
            upper_prefix_index = int(np.searchsorted(cumulative, required_prefix))
            upper_index = max(mode_index, upper_prefix_index - 1)
            if upper_index >= len(counts):
                continue
            width = upper_index - lower_index
            center_offset = abs((lower_index + upper_index) / 2.0 - mode_index)
            interval = (width, lower_index, upper_index)
            if best_interval is None:
                best_interval = interval
            else:
                best_center_offset = abs(
                    (best_interval[1] + best_interval[2]) / 2.0 - mode_index
                )
                if (width, center_offset, lower_index) < (
                    best_interval[0],
                    best_center_offset,
                    best_interval[1],
                ):
                    best_interval = interval

        if best_interval is None:
            raise RuntimeError("Could not find a vertex-mass interval around the histogram mode")
        _, lower_index, upper_index = best_interval
        spline_length_nm = float(
            np.linalg.norm(np.diff(np.asarray(spline_points, dtype=float), axis=0), axis=1).sum()
            * voxel_size_nm
        )
        mode_s_nm = min(
            float((edges[mode_index] + edges[mode_index + 1]) / 2.0),
            spline_length_nm,
        )
        lower_s_nm = min(float(edges[lower_index]), spline_length_nm)
        upper_s_nm = min(float(edges[upper_index + 1]), spline_length_nm)
        mode_xyz, _ = bushesamongtrees._point_and_tangent_at_arclength(
            spline_points,
            mode_s_nm,
            voxel_size_nm,
        )
        lower_xyz, _ = bushesamongtrees._point_and_tangent_at_arclength(
            spline_points,
            lower_s_nm,
            voxel_size_nm,
        )
        upper_xyz, _ = bushesamongtrees._point_and_tangent_at_arclength(
            spline_points,
            upper_s_nm,
            voxel_size_nm,
        )
        return VerticalBushBoundary(
            mode_s_nm=mode_s_nm,
            lower_s_nm=lower_s_nm,
            upper_s_nm=upper_s_nm,
            mode_xyz_native=mode_xyz,
            lower_xyz_native=lower_xyz,
            upper_xyz_native=upper_xyz,
            percentile=percentile,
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
        counts, edges = bushesamongtrees._histogram_1d(vertex_projection, bin_size_nm)
        mode_index = int(np.argmax(counts))
        mode_s_nm = float((edges[mode_index] + edges[mode_index + 1]) / 2.0)
        spline_points = np.asarray(spline_points, dtype=float)
        spline_length_nm = float(
            np.linalg.norm(np.diff(spline_points, axis=0), axis=1).sum()
            * voxel_size_nm
        )
        mode_s_nm = min(mode_s_nm, spline_length_nm)
        return bushesamongtrees.get_plane(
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
        origin, tangent = bushesamongtrees._point_and_tangent_at_arclength(
            spline_points,
            origin_s_nm,
            voxel_size_nm,
        )
        return bushesamongtrees._make_plane_frame(origin, tangent, origin_s_nm)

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
    def plot_snapped_verts(
        plane_projection: pd.DataFrame,
        *,
        bin_size_nm: float = 100.0,
        kde: bool = False,
        kde_bandwidth_nm: float | None = None,
        ax: Any | None = None,
    ) -> tuple[Any, Any]:
        """Plot the 2D projected-vertex histogram and optional Gaussian KDE."""
        import matplotlib.pyplot as plt

        if not math.isfinite(bin_size_nm) or bin_size_nm <= 0:
            raise ValueError("bin_size_nm must be a finite positive number")
        if kde and (
            kde_bandwidth_nm is None
            or not math.isfinite(kde_bandwidth_nm)
            or kde_bandwidth_nm <= 0
        ):
            raise ValueError("kde_bandwidth_nm must be finite and positive when kde=True")
        required = {"plane_u_nm", "plane_v_nm"}
        missing = required - set(plane_projection.columns)
        if missing:
            raise ValueError(f"plane_projection is missing columns: {sorted(missing)}")
        points = plane_projection[["plane_u_nm", "plane_v_nm"]].to_numpy(dtype=float)
        if len(points) == 0 or not np.isfinite(points).all():
            raise ValueError("plane_projection must contain finite 2D points")
        x_min = math.floor(points[:, 0].min() / bin_size_nm) * bin_size_nm
        x_max = math.ceil(points[:, 0].max() / bin_size_nm) * bin_size_nm
        y_min = math.floor(points[:, 1].min() / bin_size_nm) * bin_size_nm
        y_max = math.ceil(points[:, 1].max() / bin_size_nm) * bin_size_nm
        if x_max <= x_min:
            x_max = x_min + bin_size_nm
        if y_max <= y_min:
            y_max = y_min + bin_size_nm
        x_edges = np.arange(x_min, x_max + bin_size_nm, bin_size_nm)
        y_edges = np.arange(y_min, y_max + bin_size_nm, bin_size_nm)

        if ax is None:
            figure, axis = plt.subplots()
        else:
            axis = ax
            figure = axis.figure
        histogram = axis.hist2d(
            points[:, 0],
            points[:, 1],
            bins=(x_edges, y_edges),
            cmap="Greys",
        )
        figure.colorbar(histogram[3], ax=axis, label="Projected vertices")
        axis.scatter(
            [0.0],
            [0.0],
            marker="+",
            color="tab:red",
            s=80,
            label="Spline origin",
            zorder=3,
        )
        if kde:
            padding = 3.0 * float(kde_bandwidth_nm)
            x_grid = np.linspace(points[:, 0].min() - padding, points[:, 0].max() + padding, 100)
            y_grid = np.linspace(points[:, 1].min() - padding, points[:, 1].max() + padding, 100)
            grid_x, grid_y = np.meshgrid(x_grid, y_grid)
            grid = np.column_stack((grid_x.ravel(), grid_y.ravel()))
            estimator = KernelDensity(kernel="gaussian", bandwidth=kde_bandwidth_nm)
            estimator.fit(points)
            log_density = np.concatenate(
                [
                    estimator.score_samples(grid[start : start + 256])
                    for start in range(0, len(grid), 256)
                ]
            )
            density = np.exp(log_density).reshape(grid_x.shape)
            axis.contour(grid_x, grid_y, density, colors="tab:red", linewidths=0.8)
        axis.set_xlabel("Plane coordinate u (nm)")
        axis.set_ylabel("Plane coordinate v (nm)")
        axis.set_title(f"Projected bush vertices (bin={bin_size_nm:g} nm)")
        axis.set_aspect("equal", adjustable="datalim")
        axis.legend()
        return figure, axis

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
            return bushesamongtrees._make_plane_frame(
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
    ) -> HorizontalBushBoundary:
        """Select the DBSCAN cluster nearest the projected spline origin."""
        if not math.isfinite(eps_nm) or eps_nm <= 0:
            raise ValueError("eps_nm must be a finite positive number")
        if min_samples < 1:
            raise ValueError("min_samples must be at least 1")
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
        candidate_labels = np.unique(labels[labels >= 0])
        if len(candidate_labels) == 0:
            raise RuntimeError(
                "DBSCAN found no non-noise horizontal bush cluster; adjust eps_nm "
                "or min_samples after reviewing the 2D projection."
            )
        selected_label = min(
            (int(label) for label in candidate_labels),
            key=lambda label: float(
                np.linalg.norm(points[labels == label] - origin, axis=1).min()
            ),
        )
        selected_mask = labels == selected_label
        return HorizontalBushBoundary(
            selected_vertex_indices=plane_projection.loc[
                selected_mask, "vertex_index"
            ].to_numpy(dtype=np.intp),
            selected_points_uv_nm=points[selected_mask].copy(),
            labels=labels,
            selected_label=selected_label,
        )

    @staticmethod
    def get_bush_verts(
        horizontal_boundary: HorizontalBushBoundary,
        vertical_boundary: VerticalBushBoundary,
        vertex_projection: pd.DataFrame,
        neuron: MeshNeuron,
    ) -> BushMeshResult:
        """Crop a mesh to both boundaries, retaining only fully enclosed faces.

        A triangle is kept only when all three of its source vertices belong to
        the selected horizontal DBSCAN cluster and vertical arclength interval.
        The source mesh is not modified.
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
        if (
            len(faces) == 0
            or faces.min() < 0
            or faces.max() >= len(vertices)
        ):
            raise ValueError("neuron.faces must reference valid, non-empty vertices")
        required = {"vertex_index", "arclength_nm"}
        missing = required - set(vertex_projection.columns)
        if missing:
            raise ValueError(f"vertex_projection is missing columns: {sorted(missing)}")
        raw_vertex_indices = vertex_projection["vertex_index"].to_numpy()
        if not np.issubdtype(raw_vertex_indices.dtype, np.integer):
            raise ValueError("vertex_projection vertex_index values must be integers")
        if not (
            math.isfinite(vertical_boundary.lower_s_nm)
            and math.isfinite(vertical_boundary.upper_s_nm)
            and vertical_boundary.lower_s_nm <= vertical_boundary.upper_s_nm
        ):
            raise ValueError("vertical boundary arclength limits must be finite and ordered")

        vertex_indices = raw_vertex_indices.astype(np.intp, copy=False)
        if (
            len(vertex_indices) != len(vertices)
            or not np.array_equal(vertex_indices, np.arange(len(vertices)))
        ):
            raise ValueError("vertex_projection must include source mesh vertices in index order")
        horizontal_mask = np.zeros(len(vertices), dtype=bool)
        raw_selected_horizontal = np.asarray(horizontal_boundary.selected_vertex_indices)
        if raw_selected_horizontal.ndim != 1 or not np.issubdtype(
            raw_selected_horizontal.dtype,
            np.integer,
        ):
            raise ValueError("horizontal boundary vertex indices must be a 1D integer array")
        selected_horizontal = raw_selected_horizontal.astype(np.intp, copy=False)
        if (
            len(selected_horizontal)
            and (selected_horizontal.min() < 0 or selected_horizontal.max() >= len(vertices))
        ):
            raise ValueError("horizontal boundary contains invalid source vertex indices")
        horizontal_mask[selected_horizontal] = True
        arclength_nm = vertex_projection["arclength_nm"].to_numpy(dtype=float)
        if not np.isfinite(arclength_nm).all():
            raise ValueError("vertex_projection arclength values must all be finite")
        vertical_mask = (
            (arclength_nm >= vertical_boundary.lower_s_nm)
            & (arclength_nm <= vertical_boundary.upper_s_nm)
        )
        selected_vertex_mask = horizontal_mask & vertical_mask
        selected_face_mask = selected_vertex_mask[faces].all(axis=1)
        source_face_indices = np.flatnonzero(selected_face_mask)
        if len(source_face_indices) == 0:
            raise RuntimeError(
                "No mesh faces remain inside both bush boundaries; inspect the "
                "projection and boundary diagnostics before relaxing thresholds."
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

class oldbushes:
    """Approach 4"""
    ColumnKey = bushesamongtrees.ColumnKey
    SplineMap = bushesamongtrees.SplineMap

    @staticmethod
    def extract_bushes_by_column(
        neuron: TreeNeuron,
        mesh: MeshNeuron,
        synapses: pd.DataFrame,
        spline_dict: SplineMap,
        occupied_cols: Sequence[ColumnKey],
        voxel_size_nm: float,
        *,
        max_spline_distance_nm: float = 3000.0,
        max_graph_distance_nm: float = 6000.0,
        max_mesh_skeleton_distance_nm: float = 2500.0,
        ambiguity_margin_nm: float = 500.0,
    ) -> BushExtractionResult:
        """Assign bush skeletons and mesh faces to occupied column splines.

        A node is a candidate for a column when it is close enough to that
        column's spline and to a synapse-labeled seed along the skeleton graph.
        Nodes may belong to multiple columns. Unassigned nodes and nodes with
        near-tied candidate scores are retained in ``uncertain_node_ids`` and
        ``node_diagnostics``.

        Mesh vertices inherit membership from the nearest skeleton node for
        each column. A face belongs to a column when at least two of its
        vertices belong to that column. Faces with no majority remain in the
        returned ``uncertain_mesh``.

        All distance thresholds are in nanometres; neuron, mesh, and spline
        coordinates must share the same native coordinate system.
        """
        if not math.isfinite(voxel_size_nm) or voxel_size_nm <= 0:
            raise ValueError("voxel_size_nm must be a finite positive number")
        distance_limits = {
            "max_spline_distance_nm": max_spline_distance_nm,
            "max_graph_distance_nm": max_graph_distance_nm,
            "max_mesh_skeleton_distance_nm": max_mesh_skeleton_distance_nm,
        }
        for name, value in distance_limits.items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not math.isfinite(ambiguity_margin_nm) or ambiguity_margin_nm < 0:
            raise ValueError("ambiguity_margin_nm must be finite and non-negative")
        column_keys = tuple(occupied_cols)
        if not column_keys:
            raise ValueError("occupied_cols must contain at least one ColumnKey")
        if len(set(column_keys)) != len(column_keys):
            raise ValueError("occupied_cols must not contain duplicate ColumnKeys")

        required_synapse_columns = {"hex1", "hex2", "hemi", "node_id"}
        missing_synapse_columns = required_synapse_columns - set(synapses.columns)
        if missing_synapse_columns:
            raise ValueError(
                "synapses is missing required columns: "
                f"{sorted(missing_synapse_columns)}"
            )

        nodes = neuron.nodes
        required_node_columns = {"node_id", "parent_id", "x", "y", "z"}
        missing_node_columns = required_node_columns - set(nodes.columns)
        if missing_node_columns:
            raise ValueError(
                "neuron.nodes is missing required columns: "
                f"{sorted(missing_node_columns)}"
            )
        if nodes.empty:
            raise ValueError("neuron must contain at least one skeleton node")
        if not nodes["node_id"].is_unique:
            raise ValueError("neuron.nodes must have unique node_id values")

        node_ids = nodes["node_id"].to_numpy()
        node_coords = nodes[["x", "y", "z"]].to_numpy(dtype=float)
        if not np.isfinite(node_coords).all():
            raise ValueError("neuron node coordinates must all be finite")
        node_index = {node_id: index for index, node_id in enumerate(node_ids)}

        mesh_vertices = np.asarray(mesh.vertices, dtype=float)
        mesh_faces = np.asarray(mesh.faces)
        if (
            mesh_vertices.ndim != 2
            or mesh_vertices.shape[1] != 3
            or not np.isfinite(mesh_vertices).all()
        ):
            raise ValueError("mesh.vertices must be a finite array with shape (N, 3)")
        if (
            mesh_faces.ndim != 2
            or mesh_faces.shape[1] != 3
            or not np.issubdtype(mesh_faces.dtype, np.integer)
        ):
            raise ValueError("mesh.faces must be an integer array with shape (M, 3)")
        if (
            len(mesh_faces) == 0
            or mesh_faces.min() < 0
            or mesh_faces.max() >= len(mesh_vertices)
        ):
            raise ValueError("mesh.faces must reference valid, non-empty vertices")

        rows: list[int] = []
        cols: list[int] = []
        weights: list[float] = []
        for child_index, (child_id, parent_id) in enumerate(
            zip(node_ids, nodes["parent_id"].to_numpy())
        ):
            if pd.isna(parent_id) or parent_id == -1:
                continue
            if parent_id not in node_index:
                raise ValueError(
                    f"node {child_id!r} refers to missing parent_id {parent_id!r}"
                )
            parent_index = node_index[parent_id]
            edge_length = float(
                np.linalg.norm(node_coords[child_index] - node_coords[parent_index])
            )
            edge_length = max(edge_length, np.finfo(float).eps)
            rows.extend((child_index, parent_index))
            cols.extend((parent_index, child_index))
            weights.extend((edge_length, edge_length))

        skeleton_graph = csr_matrix(
            (weights, (rows, cols)),
            shape=(len(nodes), len(nodes)),
            dtype=float,
        )

        max_spline_distance = max_spline_distance_nm / voxel_size_nm
        max_graph_distance = max_graph_distance_nm / voxel_size_nm
        max_mesh_skeleton_distance = (
            max_mesh_skeleton_distance_nm / voxel_size_nm
        )
        memberships: dict[ColumnKey, np.ndarray] = {}
        score_by_column: dict[ColumnKey, np.ndarray] = {}

        for column_key in column_keys:
            if column_key not in spline_dict:
                raise KeyError(f"No spline points found for occupied column {column_key!r}")

            spline_points = np.asarray(spline_dict[column_key], dtype=float)
            if (
                spline_points.ndim != 2
                or spline_points.shape[1] != 3
                or len(spline_points) == 0
                or not np.isfinite(spline_points).all()
            ):
                raise ValueError(
                    f"Spline for {column_key!r} must be a finite, non-empty (N, 3) array"
                )

            column_synapses = synapses.loc[
                (synapses["hex1"] == column_key[0])
                & (synapses["hex2"] == column_key[1])
                & (synapses["hemi"] == column_key[2]),
                "node_id",
            ]
            seed_ids = pd.unique(column_synapses.dropna())
            if len(seed_ids) == 0:
                raise ValueError(
                    f"Occupied column {column_key!r} has no labeled synapse seed nodes"
                )
            missing_seed_ids = [seed_id for seed_id in seed_ids if seed_id not in node_index]
            if missing_seed_ids:
                raise ValueError(
                    f"Column {column_key!r} has synapse node IDs absent from neuron: "
                    f"{missing_seed_ids[:5]}"
                )

            seed_indices = np.array(
                [node_index[seed_id] for seed_id in seed_ids],
                dtype=np.intp,
            )
            graph_distances = dijkstra(
                skeleton_graph,
                directed=False,
                indices=seed_indices,
                min_only=True,
            )
            graph_distances_nm = graph_distances * voxel_size_nm

            spline_tree = KDTree(spline_points)
            spline_distances, _ = spline_tree.query(node_coords)
            spline_distances_nm = spline_distances * voxel_size_nm
            candidate_mask = (
                (spline_distances <= max_spline_distance)
                & (graph_distances <= max_graph_distance)
            )

            memberships[column_key] = candidate_mask
            score_by_column[column_key] = np.hypot(
                spline_distances_nm,
                graph_distances_nm,
            )

        node_records: list[dict[str, object]] = []
        uncertain_node_ids: list[object] = []
        for node_index_value, node_id in enumerate(node_ids):
            candidates = [
                (key, float(score_by_column[key][node_index_value]))
                for key in column_keys
                if memberships[key][node_index_value]
            ]
            candidates.sort(key=lambda item: item[1])
            if not candidates:
                status = "unassigned"
                uncertain_node_ids.append(node_id)
            elif (
                len(candidates) > 1
                and candidates[1][1] - candidates[0][1] <= ambiguity_margin_nm
            ):
                status = "ambiguous"
                uncertain_node_ids.append(node_id)
            elif len(candidates) > 1:
                status = "overlapping"
            else:
                status = "assigned"

            node_records.append(
                {
                    "node_id": node_id,
                    "status": status,
                    "candidate_columns": tuple(key for key, _ in candidates),
                    "candidate_scores_nm": tuple(score for _, score in candidates),
                }
            )

        node_diagnostics = pd.DataFrame.from_records(node_records)
        empty_columns = [
            key for key in column_keys if not memberships[key].any()
        ]
        if empty_columns:
            raise RuntimeError(
                "No skeleton nodes met the spline and graph criteria for columns: "
                f"{empty_columns!r}. Increase the distance limits or inspect their seeds."
            )

        node_membership_matrix = np.column_stack(
            [memberships[key] for key in column_keys]
        )
        vertex_skeleton_distances, nearest_node_indices = KDTree(
            node_coords
        ).query(mesh_vertices)
        vertex_membership_matrix = node_membership_matrix[nearest_node_indices]
        vertex_membership_matrix[
            vertex_skeleton_distances > max_mesh_skeleton_distance
        ] = False

        bushes_by_column: dict[ColumnKey, tuple[TreeNeuron, MeshNeuron]] = {}
        mesh_records: list[dict[str, object]] = []
        retained_vertex_indices: set[int] = set()
        face_indices_by_column: list[np.ndarray] = []
        face_membership_counts = np.zeros(len(mesh_faces), dtype=np.uint32)
        for column_index, column_key in enumerate(column_keys):
            column_node_indices = np.flatnonzero(memberships[column_key])
            column_node_ids = node_ids[column_node_indices]
            tree_bush = navis.subset_neuron(
                neuron,
                column_node_ids,
                inplace=False,
            )

            vertex_mask = vertex_membership_matrix[:, column_index]
            face_membership = vertex_mask[mesh_faces].sum(axis=1) >= 2
            face_indices = np.flatnonzero(face_membership)
            face_indices_by_column.append(face_indices)
            face_membership_counts += face_membership
            if len(face_indices) == 0:
                raise RuntimeError(
                    f"No mesh faces were assigned to column {column_key!r}; "
                    "increase max_mesh_skeleton_distance_nm or inspect the mesh/skeleton alignment."
                )

            selected_faces = mesh_faces[face_indices]
            source_vertex_indices = np.unique(selected_faces)
            retained_vertex_indices.update(source_vertex_indices.tolist())
            local_faces = np.searchsorted(source_vertex_indices, selected_faces)
            mesh_bush = navis.MeshNeuron(
                (
                    mesh_vertices[source_vertex_indices].copy(),
                    local_faces.astype(np.int32, copy=False),
                ),
                id=mesh.id,
                name=f"{mesh.name or 'mesh'}_bush_{column_key}",
                units=mesh.units,
                process=False,
            )
            bushes_by_column[column_key] = (tree_bush, mesh_bush)
            mesh_records.append(
                {
                    "column_key": column_key,
                    "source_vertex_count": len(mesh_vertices),
                    "retained_vertex_count": len(source_vertex_indices),
                    "discarded_vertex_count": (
                        len(mesh_vertices) - len(source_vertex_indices)
                    ),
                    "retained_face_count": len(face_indices),
                    "overlapping_face_count": 0,
                }
            )

        for column_index, record in enumerate(mesh_records):
            record["overlapping_face_count"] = int(
                (face_membership_counts[face_indices_by_column[column_index]] > 1).sum()
            )

        uncertain_face_indices = np.flatnonzero(face_membership_counts == 0)
        uncertain_mesh = None
        if len(uncertain_face_indices):
            uncertain_faces = mesh_faces[uncertain_face_indices]
            uncertain_vertex_indices = np.unique(uncertain_faces)
            uncertain_local_faces = np.searchsorted(
                uncertain_vertex_indices,
                uncertain_faces,
            )
            uncertain_mesh = navis.MeshNeuron(
                (
                    mesh_vertices[uncertain_vertex_indices].copy(),
                    uncertain_local_faces.astype(np.int32, copy=False),
                ),
                id=mesh.id,
                name=f"{mesh.name or 'mesh'}_uncertain",
                units=mesh.units,
                process=False,
            )

        return BushExtractionResult(
            bushes_by_column=bushes_by_column,
            uncertain_node_ids=np.asarray(uncertain_node_ids, dtype=node_ids.dtype),
            node_diagnostics=node_diagnostics,
            mesh_diagnostics=pd.DataFrame.from_records(mesh_records),
            uncertain_mesh=uncertain_mesh,
            source_vertex_count=len(mesh_vertices),
            unique_bush_vertex_count=len(retained_vertex_indices),
            uncertain_face_count=len(uncertain_face_indices),
        )

    """Approach 3: cluster synapses along column depth and mask spline cylinders."""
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
            spline_tree = KDTree(spline_points)
            _, nearest_point_indices = spline_tree.query(
                column_synapses[["x", "y", "z"]].values
            )

            segment_lengths = np.linalg.norm(
                spline_points[1:] - spline_points[:-1],
                axis=1,
            )
            # TODO: recheck this part
            cumulative_distance = np.insert(np.cumsum(segment_lengths), 0, 0)
            one_d_depths = cumulative_distance[nearest_point_indices].reshape(-1, 1)

            clustering = DBSCAN(eps=eps_1d_voxels, min_samples=min_samples).fit(
                one_d_depths
            )
            column_synapses["cluster"] = clustering.labels_
            
            # keep non-noise synapses
            valid_core_synapses.append(column_synapses[column_synapses["cluster"] != -1])

        if not valid_core_synapses:
            raise RuntimeError("No core synapses remained after 1D depth clustering.")

        connectors = pd.concat(valid_core_synapses).reset_index(drop=True)
        nodes = neuron.nodes
        node_tree = KDTree(nodes[["x", "y", "z"]].values)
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
                other_spline_tree = KDTree(other_spline_points)
                midpoint = spline_points[len(spline_points) // 2]
                distance_to_neighbor, _ = other_spline_tree.query(midpoint)
                cylinder_radius = distance_to_neighbor / 2.0
            else:
                cylinder_radius = fallback_radius_nm / voxel_size_nm

            spline_tree = KDTree(spline_points)
            node_distances, _ = spline_tree.query(node_coords)
            valid_nodes = nodes.loc[
                node_distances <= cylinder_radius,
                "node_id",
            ].values
            tuft_node_ids.update(valid_nodes)

        return navis.subset_neuron(neuron, list(tuft_node_ids))

    """Approach 2: isolate bushy regions using local 3D skeleton density."""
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
        node_tree = KDTree(node_coords)
        sphere_radius = sphere_radius_nm / voxel_size_nm

        local_node_counts = np.array(
            [
                len(indices)
                for indices in node_tree.query_ball_point(node_coords, r=sphere_radius)
            ]
        )

        branch_coords = nodes.loc[nodes["type"] == "branch", ["x", "y", "z"]].values
        branch_tree = KDTree(branch_coords)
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

    """Approach 1: isolate bushy regions using skeleton graph distances."""
    def isolate_by_geodesic(
        neuron: TreeNeuron,
        synapse_node_ids:np.ndarray,
        voxel_size_nm: float,
        *,
        cable_distance_nm: float = 1200.0,
        min_local_synapses: int = 1,
        max_unbranched_length_nm: float = 1000.0,
    ) -> tuple[pd.DataFrame,np.ndarray, set]:
        """Keep synapse-dense skeleton nodes, excluding long segment interiors.

        Distances supplied in nanometres are converted to native skeleton units.
        Returns the synapse geodesic-distance matrix, selected node IDs, and
        the nodes with high local synaptic density, in that order.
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
        return geo_dists, tuft_node_ids, synapse_dense_nodes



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
        neuprint_use: bool | None = True,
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
        self.same_type = same_type
        self.mesh_verts1: dict[int, np.ndarray]
        self.mesh_verts2: dict[int, np.ndarray]
        self.RunConfig = run_conf
        
        if neuprint_use:
            if not (neulist_a or neulist_b):
                raise ValueError("missing neulist args")        
            
            if neulist_a:
                self.id_meshobj_map_a: dict[int, MeshNeuron] = neulist_a
                if same_type:
                    self.id_meshobj_map_b: dict[int, MeshNeuron] = neulist_a
                    self._convertNlToArray("b", neulist_a)
                elif neulist_b:
                    self.id_meshobj_map_b: dict[int, MeshNeuron] = neulist_b
                    self._convertNlToArray("b", neulist_b)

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
    
    def set_meshverts1(self, d: dict[int,np.ndarray]):
        self.mesh_verts1 = d
    def set_meshverts2(self, d: dict[int,np.ndarray]):
        self.mesh_verts2 = d
    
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
        self, body_id: int, indices:np.ndarray | None = None, *args, **kwargs
    ) ->np.ndarray:
        """Get vertices of a neuron after passing its body id and indices in class-owned meshvertices dicts, if no indices, then get all verts.

            Args:
                body_id (int): body id of neuron
                indices (ndarray | None, optional): indices of neuron vertices to return. Defaults to None.

            Raises:
                ValueError: bodyid in neither class-owned mesh dict 

            Returns:
               np.ndarray: vertices matching the indices or all vertices of neuron with bodyid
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

        # Build one spatial index per mesh; each query below searches only the other mesh.
        tree_a = self.meshtrees1[body_id_a]
        tree_b = self.meshtrees2[body_id_b]

        # For each A vertex, find its nearest B vertex; the distance bound avoids
        # searching for matches beyond the cutoff (those distances are returned as inf).
        distance_a, _ = tree_b.query(
            vertices_a, k=1, distance_upper_bound=threshold_native
        )

        # Repeat in the opposite direction so qualifying vertices from both meshes are kept.
        distance_b, _ = tree_a.query(
            vertices_b, k=1, distance_upper_bound=threshold_native
        )

        # A finite nearest-neighbor distance means that vertex found a match within threshold.
        return np.flatnonzero(np.isfinite(distance_a)), np.flatnonzero(
            np.isfinite(distance_b)
        )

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

        for name, full_verts, tree, idx in specs:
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
            First body ID, second body ID, shared-voxel score, and estimated
            minimum contact area in nm².
        """
        threshold_native = self.get_native_units(threshold_nm)
        indices_a, indices_b = self.adjacent_vertex_indices(
            body_id_a, body_id_b, threshold_native
        )
        
        if not analysis_criteria: raise ValueError("No valid analysis criteria provided.")
        res = {}
        if "shared_voxel_score" in analysis_criteria:
            voxel_min_counts, total_contact_score = self.count_contact_vertices_by_voxel(
                body_id_a=body_id_a,
                body_id_b=body_id_b,
                adj_verts_idx=(indices_a, indices_b),
                resolution_nm=voxel_size_nm,
            )
            res.update({"total_contact_score": total_contact_score})
        if "min_vertex_span_area" in analysis_criteria:
            a = self.vertex_span_surface_area(body_id_a, body_id_b, indices_a, indices_b)
            res.update({"min_area": min(a)})
            res.update({"area_a": a[0]})
            res.update({"area_b": a[1]})
            
        if "min_vertex_span_area_frac" in analysis_criteria:
            # PRECONDITION: WATERTIGHT MESH
            area_a, area_b = self.vertex_span_surface_area(body_id_a, body_id_b, indices_a, indices_b)
            total_a, total_b = self.get_meshneuron(body_id_a).trimesh.area*(self.base_res**2), self.get_meshneuron(body_id_b).trimesh.area*(self.base_res**2)
            a_frac = area_a / total_a
            b_frac = area_b / total_b
            min_area_frac = min(a_frac, b_frac)
            res.update({"min_area_frac": min_area_frac})
            res.update({"area_frac_a": a_frac})
            res.update({"area_frac_b": b_frac})  
            
        if "min_frac_adj_verts" in analysis_criteria:
            frac_adj_a = len(indices_a) / len(self.mesh_verts1[body_id_a]) if len(self.mesh_verts1[body_id_a]) > 0 else 0
            frac_adj_b = len(indices_b) / len(self.mesh_verts2[body_id_b]) if len(self.mesh_verts2[body_id_b]) > 0 else 0
            min_frac_adj = min(frac_adj_a, frac_adj_b)
            res.update({"min_frac_adj": min_frac_adj})
            res.update({"frac_adj_a": frac_adj_a})
            res.update({"frac_adj_b": frac_adj_b})
            
        if "save_adj_vertices" in analysis_criteria:
            res.update({"save_adj_vertices_a": self.mesh_verts1[body_id_a][indices_a]})
            res.update({"save_adj_vertices_b": self.mesh_verts2[body_id_b][indices_b]})
            
        if "mesh_density" in analysis_criteria:
            # PRECONDITION: WATERTIGHT MESH
            dens_a = self.id_meshobj_map_a[body_id_a].trimesh.density
            dens_b = self.id_meshobj_map_b[body_id_b].trimesh.density
            res.update({"mesh_density_a": dens_a, "mesh_density_b": dens_b})
        
        
        return res
#
# class bushesamongtrees(NeuronComp):
    
#     def __init__(self, dm4_list: str = "a", *args, **kwargs):
#         super().__init__(*args, **kwargs)
#         # dm4_list needed for calculation 
#         if self.same_type:
#             self.tree_map = {bid: self.mesh2treeneuron(bid) for bid in self.id_meshobj_map_a}
#         else:
#             if dm4_list=="a":
#                 self.tree_map = {bid: self.mesh2treeneuron(bid) for bid in self.id_meshobj_map_a}
#             elif dm4_list=="b":
#                 self.tree_map = {bid: self.mesh2treeneuron(bid) for bid in self.id_meshobj_map_b}
    
#     def mesh2treeneuron(self, bodyid: int):
#         """Generate tree neuron from mesh
#         Note:
#             TODO:
#                 # 1. Use exact wavefront distance rather than vertex topological hops
#                 # Reduce step_size to match your terminal branch scale (e.g., in nanometers)
#                 skel_exact = navis.skeletonize(mesh, method='wavefront_exact', step_size=100)

#                 # 2. Alternatively, switch to TEASAR which preserves fine distal tips, but slower!
#                 skel_teasar = navis.skeletonize(mesh, method='teasar')
#         Args:
#             bodyid (int): _description_

#         Returns:
#             _type_: _description_
#         """
#         mesh = self.get_meshneuron(bodyid)
#         skel = mesh.skeletonize(
#             method="wavefront_exact", 
#             fix_mesh=False, 
#             shave=False, 
#             heal=False, 
#             connectors=True
#             )
#         soma_node = skel.snap(mesh.soma_pos, to="nodes")[0]
#         skel.reroot(soma_node, inplace=True)
#         return skel
    
#     def get_bush_verts(self, bodyid: int):
#         skel = self.tree_map[bodyid]
#         skel_with_strahler = navis.prune_by_strahler(to_prune=slice(0, [1, 2]), reroot_some=True)
#         # TODO: find strahler index of Dm4 example neuron to filter 
