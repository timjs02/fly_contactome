"""Exact geometric references and comparison metrics for contact-area validation."""

import math
from dataclasses import dataclass
from numbers import Real


# A frozen dataclass keeps the comparison output together and prevents callers
# from accidentally changing the results after they have been calculated.
@dataclass(frozen=True)
class ContactAreaValidationResult:
    """Error metrics comparing an existing estimate with a reference, in nm²."""

    estimated_area_nm2: float
    reference_area_nm2: float
    absolute_error_nm2: float
    relative_error: float | None


def _validated_length(name: str, value: Real, *, allow_zero: bool) -> float:
    # Booleans are subclasses of integers in Python, but True/False are not
    # meaningful lengths, so reject them along with other non-real inputs.
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    try:
        # Convert accepted numeric types to one predictable type for later math.
        normalized = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be finite") from error
    # Infinity and NaN cannot describe valid geometry or produce reliable areas.
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be finite")
    # Radii must be greater than zero; distances and tolerances may be zero.
    if normalized < 0 or (not allow_zero and normalized == 0):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {qualifier}")
    return normalized


def _sphere_patch_area_nm2(
    radius_nm: float,
    other_radius_nm: float,
    center_distance_nm: float,
    tolerance_nm: float,
) -> float:
    """Calculate one sphere's exact surface area within tolerance of the other."""
    # With coincident centers, every point on a sphere is the same distance
    # from the other sphere's surface. The entire sphere is included or none is.
    if center_distance_nm == 0:
        if abs(radius_nm - other_radius_nm) > tolerance_nm:
            return 0.0
        # 4*pi*r^2 is the surface area of the complete sphere.
        area_nm2 = 4.0 * math.pi * radius_nm * radius_nm
        if not math.isfinite(area_nm2):
            raise ValueError("Sphere surface area is outside the finite numeric range")
        return area_nm2

    # Normalize lengths before squaring so ordinary finite inputs do not
    # overflow while computing the angular boundaries of the spherical band.
    scale = max(radius_nm, other_radius_nm, center_distance_nm, tolerance_nm)
    radius = radius_nm / scale
    other_radius = other_radius_nm / scale
    center_distance = center_distance_nm / scale
    tolerance = tolerance_nm / scale

    # A point on this sphere is described by its angle from the line joining
    # the sphere centers. Its distance to the other center follows the cosine
    # rule; the denominator below is the coefficient of cos(angle).
    denominator = 2.0 * center_distance * radius
    if denominator == 0.0:
        # Extremely small normalized lengths can underflow to zero. In that
        # case the sphere's surface distance is effectively constant.
        nearest_distance = abs(math.hypot(center_distance, radius) - other_radius)
        if nearest_distance > tolerance:
            return 0.0
        area_nm2 = 4.0 * math.pi * radius_nm * radius_nm
        if not math.isfinite(area_nm2):
            raise ValueError("Sphere surface area is outside the finite numeric range")
        return area_nm2

    # A point is within tolerance when its distance from the other sphere's
    # surface is at most tolerance. Therefore, its distance from the other
    # center must lie between these nearest and farthest allowed radii.
    radius_sum_squared = center_distance**2 + radius**2
    nearest_allowed = max(0.0, other_radius - tolerance)
    farthest_allowed = other_radius + tolerance

    # From s^2 = d^2 + r^2 - 2*d*r*cos(angle), the farthest allowed
    # distance gives the minimum cosine, and the nearest gives the maximum.
    # Clamp both to [-1, 1], the only possible cosine values.
    minimum_cosine = max(
        -1.0,
        (radius_sum_squared - farthest_allowed**2) / denominator,
    )
    maximum_cosine = min(
        1.0,
        (radius_sum_squared - nearest_allowed**2) / denominator,
    )
    # The allowed angles form a band on the sphere. A band spanning a cosine
    # interval of width delta has area 2*pi*r^2*delta; max avoids negative
    # area when the allowed interval does not intersect the sphere.
    cosine_span = max(0.0, maximum_cosine - minimum_cosine)
    area_nm2 = 2.0 * math.pi * radius_nm * radius_nm * cosine_span
    if not math.isfinite(area_nm2):
        raise ValueError("Sphere contact area is outside the finite numeric range")
    return area_nm2


def sphere_surface_contact_areas_nm2(
    radius_a_nm: Real,
    radius_b_nm: Real,
    center_distance_nm: Real,
    tolerance_nm: Real,
) -> tuple[float, float]:
    """Return exact tolerance-contact surface areas on two spheres, in nm².

    A point on either sphere belongs to its contact patch when its minimum
    Euclidean distance to the other sphere's surface is less than or equal to
    ``tolerance_nm``. This definition measures surface-to-surface proximity,
    not solid-volume overlap. The returned areas are ``(area_a_nm2,
    area_b_nm2)`` and may differ for spheres of different radii.

    Args:
        radius_a_nm: Positive radius of sphere A, in nm.
        radius_b_nm: Positive radius of sphere B, in nm.
        center_distance_nm: Non-negative distance between sphere centers, in nm.
        tolerance_nm: Non-negative surface-distance tolerance, in nm.

    Raises:
        TypeError: If any input is not a real number.
        ValueError: If any input is non-finite or outside its allowed range.
    """
    radius_a = _validated_length("radius_a_nm", radius_a_nm, allow_zero=False)
    radius_b = _validated_length("radius_b_nm", radius_b_nm, allow_zero=False)
    center_distance = _validated_length(
        "center_distance_nm",
        center_distance_nm,
        allow_zero=True,
    )
    tolerance = _validated_length("tolerance_nm", tolerance_nm, allow_zero=True)
    
    # Compute each sphere's patch independently: the same shared geometric
    # region can cover different amounts of surface on unequal spheres.
    area_a = _sphere_patch_area_nm2(
        radius_a,
        radius_b,
        center_distance,
        tolerance,
    )
    area_b = _sphere_patch_area_nm2(
        radius_b,
        radius_a,
        center_distance,
        tolerance,
    )
    return area_a, area_b


def compare_contact_area_estimate(
    estimated_area_nm2: Real,
    reference_area_nm2: Real,
) -> ContactAreaValidationResult:
    """Compare an existing contact-area result with an exact reference.

    Pass an area returned by an existing estimator, such as a value from
    ``NeuronComp.triangle_patch_area_nm2`` or
    ``NeuronComp.vertex_span_surface_area``. This helper evaluates error only;
    it does not calculate or aggregate an estimate. Relative error is a ratio
    (not a percentage), and is ``None`` when the reference area is zero.

    Args:
        estimated_area_nm2: Area produced by the method being validated.
        reference_area_nm2: Exact or otherwise trusted reference area.

    Raises:
        TypeError: If either value is not a real number.
        ValueError: If either value is non-finite or negative.
    """
    estimate = _validated_length(
        "estimated_area_nm2",
        estimated_area_nm2,
        allow_zero=True,
    )
    reference = _validated_length(
        "reference_area_nm2",
        reference_area_nm2,
        allow_zero=True,
    )
    # Absolute error is the magnitude of the difference, so overestimates and
    # underestimates are both reported as non-negative values.
    absolute_error = abs(estimate - reference)
    # Relative error makes the difference comparable across area scales. It is
    # undefined when the reference is zero, so represent that case as None.
    relative_error = absolute_error / reference if reference > 0 else None
    if relative_error is not None and not math.isfinite(relative_error):
        raise ValueError("relative error is outside the finite numeric range")
    # Return both original values and the derived errors so results are
    # self-describing when stored, printed, or passed to another function.
    return ContactAreaValidationResult(
        estimated_area_nm2=estimate,
        reference_area_nm2=reference,
        absolute_error_nm2=absolute_error,
        relative_error=relative_error,
    )
