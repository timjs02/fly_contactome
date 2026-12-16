"""Compatibility facade for the legacy ``roi_hull`` module.

The Open3D concave-hull implementation now lives in
``mainprocessing.anatomy.roi`` alongside the ROI processing code.
"""

import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from mainprocessing.anatomy.roi import (
    DEFAULT_ALPHA_FRACTIONS,
    MINIMUM_SURFACE_COVERAGE,
    ConcaveHullCandidate,
    ConcaveHullFit,
    _sample_surface_points,
    fit_open3d_concave_hull,
)

__all__ = [
    "DEFAULT_ALPHA_FRACTIONS",
    "MINIMUM_SURFACE_COVERAGE",
    "ConcaveHullCandidate",
    "ConcaveHullFit",
    "_sample_surface_points",
    "fit_open3d_concave_hull",
]
