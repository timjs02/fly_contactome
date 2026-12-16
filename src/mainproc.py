"""Compatibility facade for the legacy ``mainproc`` module.

Main-processing code is split by functional area under ``mainprocessing``:
bush geometry/analysis, ROI anatomy, neuron detection, and contact metrics.
This module re-exports the historical top-level API for existing callers.
"""

from os import cpu_count

import navis.interfaces.neuprint as neu
import trimesh
from navis.interfaces.neuprint import Client
from scipy.spatial import KDTree

import postproc
import preproc
from config import RunConfig
from mainprocessing.anatomy.detection import (
    _NEURON_MESH_FETCH_BATCH_SIZE,
    NeuronDetection,
)
from mainprocessing.anatomy.roi import (
    DEFAULT_ALPHA_FRACTIONS,
    MINIMUM_SURFACE_COVERAGE,
    ConcaveHullCandidate,
    ConcaveHullFit,
    NeuronProcessing,
    ROIHullResult,
    fit_open3d_concave_hull,
)
from mainprocessing.bush.analysis import (
    _KERNEL_CANONICAL_SCALES,
    _PROJECTION_CHUNK_SIZE,
    AliasingResult,
    BushesamongTrees,
)
from mainprocessing.bush.geometry import (
    BushMeshResult,
    ColumnKey,
    HorizontalBushBoundary,
    MeshMap,
    SplineMap,
    SplinePlaneFrame,
    VerticalBushBoundary,
    get_native_units,
    heal_bush_mesh,
    pca_tangential_cutoff,
    split_bush_mesh_components,
)
from mainprocessing.bush.pipeline import dm4_bush_pipeline
from mainprocessing.bush.splines import build_splines, strip_soma_and_cbf_geodesic
from mainprocessing.contact.neuron_comp import (
    _SURFACE_SAMPLE_CHUNK_SIZE,
    NeuronComp,
)

__all__ = [
    "DEFAULT_ALPHA_FRACTIONS",
    "MINIMUM_SURFACE_COVERAGE",
    "_KERNEL_CANONICAL_SCALES",
    "_NEURON_MESH_FETCH_BATCH_SIZE",
    "_PROJECTION_CHUNK_SIZE",
    "_SURFACE_SAMPLE_CHUNK_SIZE",
    "AliasingResult",
    "BushMeshResult",
    "BushesamongTrees",
    "Client",
    "ColumnKey",
    "ConcaveHullCandidate",
    "ConcaveHullFit",
    "HorizontalBushBoundary",
    "KDTree",
    "MeshMap",
    "NeuronComp",
    "NeuronDetection",
    "NeuronProcessing",
    "ROIHullResult",
    "RunConfig",
    "SplineMap",
    "SplinePlaneFrame",
    "VerticalBushBoundary",
    "build_splines",
    "cpu_count",
    "dm4_bush_pipeline",
    "fit_open3d_concave_hull",
    "get_native_units",
    "heal_bush_mesh",
    "neu",
    "pca_tangential_cutoff",
    "postproc",
    "preproc",
    "split_bush_mesh_components",
    "strip_soma_and_cbf_geodesic",
    "trimesh",
]
