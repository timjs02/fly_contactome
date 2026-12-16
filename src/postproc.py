"""Compatibility facade for the legacy ``postproc`` module.

Post-processing code is split by functional area under ``postprocessing``:
reporting/exports and static/interactive visualizations. This module
re-exports the historical top-level API for existing callers.
"""

from postprocessing.reporting.document import comparison_report, write_run_document
from postprocessing.reporting.export import (
    _records_to_dataframe,
    _timestamped_path,
    _write_meta_json,
    add_metadata,
    export_to_csv,
    export_voxel_counts,
)
from postprocessing.viz.interactive import (
    plot_3d_points_interactive,
    visualize_contact_results,
)
from postprocessing.viz.navis_view import navis_visualize
from postprocessing.viz.static import _voxel_wireframe_geometry, plot_3d_points

__all__ = [
    "_records_to_dataframe",
    "_timestamped_path",
    "_voxel_wireframe_geometry",
    "_write_meta_json",
    "add_metadata",
    "comparison_report",
    "export_to_csv",
    "export_voxel_counts",
    "navis_visualize",
    "plot_3d_points",
    "plot_3d_points_interactive",
    "visualize_contact_results",
    "write_run_document",
]
