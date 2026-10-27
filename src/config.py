"""Read-only public configuration for mesh contact experiments."""

from __future__ import annotations

import math
from numbers import Real
from pathlib import Path


def _validated_float(
    name: str,
    value: Real,
    *,
    allow_zero: bool = False,
) -> float:
    """Normalize a numeric value and validate its range."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")

    result = float(value)

    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")

    if allow_zero:
        if result < 0:
            raise ValueError(f"{name} must be non-negative")
    elif result <= 0:
        raise ValueError(f"{name} must be positive")

    return result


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
        nm_per_native_unit: float,
        annotation_path: str | Path | None = None,
    ) -> None:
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
        return self._mesh_dir

    @property
    def nm_per_native_unit(self) -> float:
        return self._nm_per_native_unit

    @property
    def annotation_path(self) -> Path | None:
        return self._annotation_path


class RunConfig:
    """Experiment and execution settings for a threshold sweep.

    Distances are specified in nanometres.
    Threshold order is preserved.
    A single-threshold run uses a one-element sequence.
    """

    def __init__(
        self,
        thresholds_nm: tuple[float, ...] | list[float],
        voxel_size_nm: float,
        workers: int = 8,
        output_dir: str | Path = Path("results"),
    ) -> None:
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

        if isinstance(workers, bool) or not isinstance(workers, int):
            raise TypeError("workers must be an integer")

        if workers < 1:
            raise ValueError("workers must be positive")

        self._thresholds_nm = thresholds
        self._voxel_size_nm = _validated_float(
            "voxel_size_nm",
            voxel_size_nm,
        )
        self._workers = workers
        self._output_dir = _validated_path("output_dir", output_dir)

    @property
    def thresholds_nm(self) -> tuple[float, ...]:
        return self._thresholds_nm

    @property
    def voxel_size_nm(self) -> float:
        return self._voxel_size_nm

    @property
    def workers(self) -> int:
        return self._workers

    @property
    def output_dir(self) -> Path:
        return self._output_dir


class ContactParams:
    """Parameters for one comparison, in mesh-native units.

    Normally created through make_contact_params().
    Contains no filesystem or execution settings.
    """

    def __init__(
        self,
        threshold_native: float,
        voxel_size_native: float,
    ) -> None:
        self._threshold_native = _validated_float(
            "threshold_native",
            threshold_native,
            allow_zero=True,
        )
        self._voxel_size_native = _validated_float(
            "voxel_size_native",
            voxel_size_native,
        )

    @property
    def threshold_native(self) -> float:
        return self._threshold_native

    @property
    def voxel_size_native(self) -> float:
        return self._voxel_size_native


def make_contact_params(
    data: DataConfig,
    run: RunConfig,
    threshold_nm: float,
) -> ContactParams:
    """Convert one configured threshold step into mesh-native units.

    Pass a threshold directly from run.thresholds_nm rather than
    recomputing it with floating-point arithmetic.
    """
    threshold_nm = _validated_float(
        "threshold_nm",
        threshold_nm,
        allow_zero=True,
    )

    if threshold_nm not in run.thresholds_nm:
        raise ValueError(
            f"threshold_nm={threshold_nm} is not configured in "
            f"run.thresholds_nm={run.thresholds_nm}"
        )

    return ContactParams(
        threshold_native=threshold_nm / data.nm_per_native_unit,
        voxel_size_native=run.voxel_size_nm / data.nm_per_native_unit,
    )
