import math
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import chain
from os import cpu_count
from pathlib import Path
from typing import TypeVar

import matplotlib.pyplot as plt
import navis
import numpy as np
import pandas as pd
from navis import MeshNeuron
from scipy.signal import find_peaks
from scipy.spatial import KDTree
from sklearn.cluster import DBSCAN
from sklearn.neighbors import KernelDensity

from mainprocessing.bush.geometry import (
    BushMeshResult,
    ColumnKey,
    HorizontalBushBoundary,
    MeshMap,
    SplineMap,
    SplinePlaneFrame,
    VerticalBushBoundary,
)

_ParallelItem = TypeVar("_ParallelItem")
_ParallelResult = TypeVar("_ParallelResult")
_PROJECTION_CHUNK_SIZE = 8192


_KERNEL_CANONICAL_SCALES: dict[str, float] = {
    "gaussian": 1.0,
    "epanechnikov": (60.0 * np.pi) ** 0.1,  # ~2.2138
    "tophat": (9.0 * np.pi) ** 0.1,         # ~1.3958 (uniform kernel)
    "triangular": (24.0 * np.pi) ** 0.1,    # ~1.5403
    "cosine": ((np.pi ** 5) / (16.0 * ((np.pi ** 2 - 8.0) ** 2))) ** 0.1 / ((4.0 * np.pi) ** -0.1),
}


@dataclass(frozen=True)
class AliasingResult:
    """Neighbor-pair alias scores, all-pairs scores, and neighbor summaries."""

    neighbor_scores: pd.DataFrame
    all_pairs_matrix: pd.DataFrame
    per_column_summary: pd.DataFrame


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
