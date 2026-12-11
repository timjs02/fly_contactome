"""Open3D-backed concave envelopes for ROI surface meshes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import open3d as o3d
import trimesh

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
