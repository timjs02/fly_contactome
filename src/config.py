"""Read-only public configuration for mesh contact experiments."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from pathlib import Path
from os import cpu_count

def _validated_float(
    name: str,
    value: Real,
    *,
    allow_zero: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")

    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be finite")

    if allow_zero:
        if normalized < 0:
            raise ValueError(f"{name} must be non-negative")
    elif normalized <= 0:
        raise ValueError(f"{name} must be positive")

    return normalized


def _validated_path(name: str, value: str | Path) -> Path:
    """Normalize a path without accessing the filesystem."""
    if not isinstance(value, (str, Path)):
        raise TypeError(f"{name} must be a string or pathlib.Path")

    if isinstance(value, str) and not value.strip():
        raise ValueError(f"{name} must not be empty")

    return Path(value)


class DataConfig:
    """Input locations and the coordinate scale of loaded meshes.

    The scale assumes isotropic coordinates: the same number of
    nanometres per native coordinate unit along every axis.

    Construction does not check whether the input paths exist.
    """

    def __init__(
        self,
        mesh_dir: str | Path,
        nm_per_native_unit: Real = 8,
        annotation_path: str | Path | None = None,
    ) -> None:
        """Initialize validated mesh input and coordinate-scale settings."""
        # Keep the mesh source and the conversion scale together so later stages
        # cannot silently mix native coordinate units with nanometre-based
        # thresholds and area values.
        self._mesh_dir = _validated_path("mesh_dir", mesh_dir)
        self._nm_per_native_unit = _validated_float(
            "nm_per_native_unit",
            nm_per_native_unit,
        )
        self._annotation_path = (
            _validated_path("annotation_path", annotation_path)
            if annotation_path is not None
            else None
        )
    
    @property
    def mesh_dir(self) -> Path:
        """Return the directory containing the input meshes."""
        return self._mesh_dir

    @property
    def nm_per_native_unit(self) -> float:
        """Return the isotropic nanometres-per-native-unit scale."""
        return self._nm_per_native_unit

    @property
    def annotation_path(self) -> Path | None:
        """Return the optional annotation table path, or None."""
        return self._annotation_path
    
    def to_native_unit(self, nm: float) -> float:
        """Convert a distance in nanometres to dataset-native units."""
        return nm / self._nm_per_native_unit


class RunConfig:
    """Experiment and execution settings for a threshold sweep.

    Distances are specified in nanometres.
    Threshold order is preserved.
    A single-threshold run uses a one-element sequence.
    ``output_dir`` is the root under which the runner creates a unique
    directory for each run.
    """

    def __init__(
        self,
        thresholds_nm: tuple[float, ...] | list[float],
        voxel_size_nm: tuple[float, ...] | list[float],
        workers: int = cpu_count() or 1,
        analysis_criteria: list[str] = ["min_frac_adj_verts", "shared_voxel_score", "min_vertex_span_area", "min_vertex_span_area_frac", "save_adj_vertices", "mesh_density"],
        output_dir: str | Path = Path("data/results"),
    ) -> None:
        """Validate and store threshold-sweep execution settings."""
        # The sweep order matters for reporting, so the CLI input is normalized
        # into a fixed tuple before any comparisons or ranking logic run.
        if not isinstance(thresholds_nm, (tuple, list)):
            raise TypeError("thresholds_nm must be a tuple or list")

        if not thresholds_nm:
            raise ValueError("thresholds_nm must not be empty")

        # Copy into an immutable tuple. Later changes to an input list
        # cannot modify this configuration.
        thresholds = tuple(
            _validated_float(
                f"thresholds_nm[{index}]",
                threshold,
                allow_zero=True,
            )
            for index, threshold in enumerate(thresholds_nm)
        )

        if len(set(thresholds)) != len(thresholds):
            raise ValueError("thresholds_nm must not contain duplicates")

        if not isinstance(voxel_size_nm, (tuple, list)):
            raise TypeError("voxel_size_nm must be a tuple or list")

        if not voxel_size_nm:
            raise ValueError("voxel_size_nm must not be empty")

        voxels = tuple(
            _validated_float(f"voxel_size_nm[{index}]", voxel_size)
            for index, voxel_size in enumerate(voxel_size_nm)
        )

        if len(set(voxels)) != len(voxels):
            raise ValueError("voxel_size_nm must not contain duplicates")

        if isinstance(workers, bool) or not isinstance(workers, int):
            raise TypeError("workers must be an integer")

        if workers < 1:
            raise ValueError("workers must be positive")
                
        self._thresholds_nm = thresholds
        self._voxelsizes_nm = voxels
        self._workers = workers
        self._analysis_criteria = analysis_criteria
        self._output_dir = _validated_path("output_dir", output_dir)

    @property
    def thresholds_nm(self) -> tuple[float, ...]:
        """Return the ordered, unique contact thresholds in nanometres."""
        return self._thresholds_nm

    @property
    def voxel_size_nm(self) -> tuple[float, ...]:
        """Return the ordered, unique shared-voxel side lengths in nanometres."""
        return self._voxelsizes_nm

    @property
    def workers(self) -> int:
        """Return the maximum number of comparison workers."""
        return self._workers

    @property
    def output_dir(self) -> Path:
        """Return the root directory for run outputs."""
        return self._output_dir

    @property
    def analysis_criteria(self) -> list[str]:
        """Return the list of requested analysis criteria."""
        return self._analysis_criteria

@dataclass(frozen=True)
class VisualizationConfig:
    """CLI-selected mode and options for contact-patch visualization."""

    mode: str
    results_csv: Path | None
    selection: str
    top_n: int
    body_pair: tuple[int, int] | None
    threshold_nm: float | None
    ranking_scope: str
    output_dir: Path | None
