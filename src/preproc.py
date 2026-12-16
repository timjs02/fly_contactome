"""Compatibility facade for the legacy ``preproc`` module.

Preprocessing code lives in the ``preprocessing`` package. This module
re-exports the historical top-level API for existing callers and notebooks.
"""

from navis.interfaces.neuprint import fetch_mesh_neuron

from config import DataConfig, RunConfig, VisualizationConfig
from preprocessing.cli import build_runner_argument_parser, parse_runner_config
from preprocessing.datasets import fetch_medulla_column_pins, load_dataset
from preprocessing.mesh_io import (
    _validate_mesh_neuron,
    _validate_mesh_scale,
    get_all_mesh_paths,
    load_mesh_neuron,
    load_obj_mesh,
    load_obj_vertices,
    preload_mesh_neurons,
    preload_meshbounds,
    preload_meshes,
    preload_meshtrees,
)
from preprocessing.mesh_repair import (
    fix_mesh_neuron,
    navis_fix_mesh_dict,
    remove_small_mesh_fragments,
)
from preprocessing.neuprint_io import (
    fetch_body_ids_by_type,
    fetch_meshes_via_neuprint,
    get_mesh_dict,
    get_neuprint_client,
)
from preprocessing.sftp_io import fetch_mesh_via_sftp, fetch_via_sftp

__all__ = [
    "DataConfig",
    "RunConfig",
    "VisualizationConfig",
    "_validate_mesh_neuron",
    "_validate_mesh_scale",
    "build_runner_argument_parser",
    "fetch_body_ids_by_type",
    "fetch_medulla_column_pins",
    "fetch_mesh_neuron",
    "fetch_mesh_via_sftp",
    "fetch_meshes_via_neuprint",
    "fetch_via_sftp",
    "fix_mesh_neuron",
    "get_all_mesh_paths",
    "get_mesh_dict",
    "get_neuprint_client",
    "load_dataset",
    "load_mesh_neuron",
    "load_obj_mesh",
    "load_obj_vertices",
    "navis_fix_mesh_dict",
    "parse_runner_config",
    "preload_mesh_neurons",
    "preload_meshbounds",
    "preload_meshes",
    "preload_meshtrees",
    "remove_small_mesh_fragments",
]
