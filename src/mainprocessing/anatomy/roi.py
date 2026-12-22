import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal
from pathlib import Path
import pickle
import navis
import navis.interfaces.neuprint as neu
import numpy as np
import open3d as o3d
import pandas as pd
import trimesh
from navis import MeshNeuron
from navis.interfaces.neuprint import Client
from trimesh.interfaces import blender as trimesh_blender

logging.basicConfig(level=logging.INFO)

_ROI_SELECTION_DISPLAY_LIMIT = 150


DEFAULT_ALPHA_FRACTIONS = (0.025, 0.04, 0.06, 0.09, 0.13, 0.18, 0.25, 0.35, 0.5, 0.7, 1.0, 1.4)


MINIMUM_SURFACE_COVERAGE = 0.9995


@dataclass(frozen=True)
class ConcaveHullCandidate:
    """Validation results for one alpha-shape candidate."""

    alpha_native_units: float
    component_count: int
    watertight: bool
    winding_consistent: bool
    volume_valid: bool
    sampled_surface_coverage: float
    volume_native_units3: float
    accepted: bool


@dataclass(frozen=True)
class ConcaveHullFit:
    """Selected candidate and diagnostics from an Open3D alpha-shape fit."""

    mesh: trimesh.Trimesh
    accepted: bool
    selected: ConcaveHullCandidate
    candidates: tuple[ConcaveHullCandidate, ...]
    coverage_tolerance: float
    input_point_count: int
    coverage_point_count: int


def _sample_surface_points(
    mesh: trimesh.Trimesh,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    valid_faces = np.isfinite(areas) & (areas > 0)
    if not valid_faces.any():
        raise ValueError("ROI mesh must contain at least one non-degenerate face")

    valid_indices = np.flatnonzero(valid_faces)
    probabilities = areas[valid_faces] / areas[valid_faces].sum()
    face_indices = rng.choice(valid_indices, size=count, p=probabilities)
    triangles = np.asarray(mesh.triangles, dtype=np.float64)[face_indices]
    root = np.sqrt(rng.random(count))
    along = rng.random(count)
    return (
        (1 - root)[:, None] * triangles[:, 0]
        + (root * (1 - along))[:, None] * triangles[:, 1]
        + (root * along)[:, None] * triangles[:, 2]
    )


def fit_open3d_concave_hull(
    mesh: trimesh.Trimesh,
    *,
    n_surface_samples: int = 25_000,
    max_input_points: int = 35_000,
    alpha_fractions: Sequence[float] = DEFAULT_ALPHA_FRACTIONS,
    random_seed: int = 0,
) -> ConcaveHullFit:
    """Fit the tightest tested valid Open3D alpha shape covering at least 99.95%.

    Alpha values are fractions of the source bounding-box diagonal. Candidates
    are tried from tight to loose; Open3D alpha shapes become more convex as
    alpha increases. The point cloud combines deterministic surface samples
    with minimally jittered source vertices to avoid degenerate tetrahedra.
    No disconnected components or convex-hull fallback are substituted.
    """
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not len(faces)
        or faces.min() < 0
        or faces.max() >= len(vertices)
    ):
        raise ValueError("ROI mesh must contain 3D vertices and triangular faces")
    if not np.isfinite(vertices).all():
        raise ValueError("ROI mesh vertices must all be finite")
    if n_surface_samples < 1:
        raise ValueError("n_surface_samples must be positive")
    if max_input_points < 5:
        raise ValueError("max_input_points must be at least five")
    if random_seed < 0:
        raise ValueError("random_seed must be non-negative")

    alpha_fractions_array = np.asarray(alpha_fractions, dtype=np.float64)
    if (
        alpha_fractions_array.ndim != 1
        or not len(alpha_fractions_array)
        or not np.isfinite(alpha_fractions_array).all()
        or np.any(alpha_fractions_array <= 0)
        or np.any(np.diff(alpha_fractions_array) <= 0)
    ):
        raise ValueError("alpha_fractions must be a non-empty, strictly increasing sequence of positive values")

    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    scale = float(np.linalg.norm(bounds[1] - bounds[0]))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("ROI mesh must span a finite, non-zero 3D extent")
    center = bounds.mean(axis=0)
    # Allow for small numerical offsets when testing candidate surface coverage.
    coverage_tolerance = max(scale * 1e-3, 1e-9)

    rng = np.random.default_rng(random_seed)
    surface_sample_count = min(n_surface_samples, max_input_points - 4)
    surface_samples = _sample_surface_points(mesh, surface_sample_count, rng)
    vertex_budget = max_input_points - surface_sample_count
    if len(vertices) <= vertex_budget:
        input_vertices = vertices
    else:
        vertex_indices = np.sort(rng.choice(len(vertices), size=vertex_budget, replace=False))
        input_vertices = vertices[vertex_indices]
    jittered_vertices = input_vertices + rng.normal(
        scale=scale * 1e-8,
        size=input_vertices.shape,
    )
    points = np.unique(
        np.vstack((jittered_vertices, surface_samples)),
        axis=0,
    )
    if len(points) < 4:
        raise ValueError("ROI surface needs at least four unique points for a 3D alpha shape")

    # Normalize coordinates to keep Qhull stable for meshes with large offsets.
    normalized_points = (points - center) / scale
    # Validate coverage on vertices, face centers, and independently sampled surface points.
    coverage_points = np.unique(
        np.vstack((vertices, mesh.triangles_center, surface_samples)),
        axis=0,
    )
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(normalized_points)
    try:
        tetra_mesh, point_map = o3d.geometry.TetraMesh.create_from_point_cloud(point_cloud)
    except RuntimeError as exc:
        raise ValueError("Could not tetrahedralize sampled ROI surface with Open3D") from exc

    diagnostics: list[ConcaveHullCandidate] = []
    best_mesh: trimesh.Trimesh | None = None
    best_info: ConcaveHullCandidate | None = None
    best_score: tuple[float, int, int, float] | None = None

    for alpha_fraction in alpha_fractions_array:
        alpha = float(alpha_fraction * scale)
        open3d_mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(
            point_cloud,
            float(alpha_fraction),
            tetra_mesh,
            point_map,
        )
        candidate = trimesh.Trimesh(
            vertices=np.asarray(open3d_mesh.vertices, dtype=np.float64) * scale + center,
            faces=np.asarray(open3d_mesh.triangles, dtype=np.int64),
            process=True,
            validate=True,
        )
        if not candidate.is_empty:
            trimesh.repair.fix_normals(candidate, multibody=True)
        components = candidate.split(only_watertight=False) if not candidate.is_empty else []
        component_count = len(components)
        volume_valid = bool(
            candidate.is_volume and np.isfinite(candidate.volume) and candidate.volume > 0
        )
        coverage = float("nan")
        if volume_valid:
            distances = trimesh.proximity.signed_distance(candidate, coverage_points)
            # A point counts as covered if it is inside or no farther than the tolerance outside.
            coverage = float(np.mean(distances >= -coverage_tolerance))
        # Permit up to 0.05% of validation points to fall outside the candidate.
        accepted = (
            volume_valid
            and component_count == 1
            and coverage >= MINIMUM_SURFACE_COVERAGE
        )
        info = ConcaveHullCandidate(
            alpha_native_units=alpha,
            component_count=component_count,
            watertight=bool(candidate.is_watertight),
            winding_consistent=bool(candidate.is_winding_consistent),
            volume_valid=volume_valid,
            sampled_surface_coverage=coverage,
            volume_native_units3=float(candidate.volume) if volume_valid else float("nan"),
            accepted=accepted,
        )
        diagnostics.append(info)

        coverage_score = coverage if np.isfinite(coverage) else -1.0
        score = (
            coverage_score,
            int(volume_valid),
            int(component_count == 1),
            -float(candidate.volume) if volume_valid else float("-inf"),
        )
        if best_score is None or score > best_score:
            best_mesh, best_info, best_score = candidate, info, score
        if accepted:
            return ConcaveHullFit(
                mesh=candidate,
                accepted=True,
                selected=info,
                candidates=tuple(diagnostics),
                coverage_tolerance=coverage_tolerance,
                input_point_count=len(points),
                coverage_point_count=len(coverage_points),
            )

    if best_mesh is None or best_info is None:
        raise ValueError("Open3D did not produce any alpha-shape candidates")
    return ConcaveHullFit(
        mesh=best_mesh,
        accepted=False,
        selected=best_info,
        candidates=tuple(diagnostics),
        coverage_tolerance=coverage_tolerance,
        input_point_count=len(points),
        coverage_point_count=len(coverage_points),
    )


@dataclass(frozen=True)
class ROIHullResult:
    """Source ROI and its validated Open3D concave-hull fit."""

    roi_name: str
    source_volume: Any
    source_mesh: trimesh.Trimesh
    units: str | None
    fit: ConcaveHullFit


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
        """Initialize ROI processing with a coordinate scale and optional client."""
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
