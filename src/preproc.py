from navis import NeuronList, MeshNeuron
import argparse
import json
import json
import logging
import os
import warnings
from collections.abc import Mapping, Sequence
from numbers import Integral, Real
from pathlib import Path

from typing import Any
from navis.core import MeshNeuron, NeuronList
import asyncssh
import navis
from trimesh import Trimesh
import numpy as np
import pandas as pd
from navis.interfaces.neuprint import Client, fetch_mesh_neuron
from scipy.spatial import KDTree

from config import RunConfig
from config import DataConfig, RunConfig, VisualizationConfig

logging.basicConfig(level=logging.INFO)

# The preprocessing layer is the gateway to the analysis pipeline: it normalizes
# CLI input, discovers mesh files, validates their geometry, and prepares the
# per-body data structures used by the contact-detection code. These helpers are
# intentionally small and explicit so the scientific steps remain easy to follow.

def fetch_medulla_column_pins(client: Client) -> pd.DataFrame:
    """Fetch Medulla ColumnPins across both hemispheres and derive roi & hemi."""
    query_dfpins = """
    MATCH (p:ColumnPin)
    WHERE p.`ME(R)` OR p.`ME(L)`
    RETURN
        p.olHex1 AS hex1,
        p.olHex2 AS hex2,
        CASE WHEN p.`ME(R)` THEN 'ME(R)' ELSE 'ME(L)' END AS roi,
        CASE WHEN p.`ME(R)` THEN 'R' ELSE 'L' END AS hemi,
        p.type AS type,
        p.location.x AS x,
        p.location.y AS y,
        p.location.z AS z,
        p.depth AS depth
    """
    df_pins = client.fetch_custom(query_dfpins)
    df_pins["hex1"] = df_pins["hex1"].astype(int)
    df_pins["hex2"] = df_pins["hex2"].astype(int)
    df_pins["hemi"] = df_pins["hemi"].astype(str)
    return df_pins

"""
def get_unicol_labels(path: Path) -> list[str]:
    
"""

def build_runner_argument_parser() -> argparse.ArgumentParser:
    """Create the argument parser for local mesh comparison and visualization.

    Returns:
        An ``ArgumentParser`` containing mesh paths, sweep settings, execution
        options, and output-directory arguments.
    """
    parser = argparse.ArgumentParser(
        description="Analyze local OBJ mesh contacts or visualize saved contact results.",
        epilog=(
            "Examples:\n"
            "  python src/runner.py --mesh-dir-a data/meshes/Dm4_meshes "
            "--mesh-dir-b data/meshes/L3_meshes "
            "--thresholds-nm 25 50 100 --voxel-sizes-nm 200 400\n\n"
            "  python src/runner.py --mode visualize --results-csv results/all_contacting_pairs.csv "
            "--mesh-dir-a data/meshes/Dm4_meshes --mesh-dir-b data/meshes/L3_meshes "
            "--top-by-area 10\n\n"
            "  python src/runner.py --mode analyze-and-visualize "
            "--mesh-dir-a data/meshes/Dm4_meshes --mesh-dir-b data/meshes/L3_meshes\n\n"
            "When --mesh-dir-b is omitted, the runner compares meshes within "
            "mesh-dir-a."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        # Explicitly keep the standard -h/--help action enabled.
        add_help=True,
    )
    parser.add_argument(
        "--mesh-dir-a",
        metavar="DIR",
        help="Directory containing the first set of numeric-body-ID OBJ meshes.",
    )
    parser.add_argument(
        "--mesh-dir-b",
        metavar="DIR",
        help="Second set of numeric-body-ID OBJ meshes (default: same as --mesh-dir-a).",
    )
    parser.add_argument(
        "--mode",
        choices=("analyze", "visualize", "analyze-and-visualize"),
        default="analyze",
        help="Execution mode (default: analyze).",
    )
    parser.add_argument(
        "--results-csv",
        metavar="CSV",
        help="Existing all_contacting_pairs CSV (required in visualize mode).",
    )
    parser.add_argument(
        "--thresholds-nm",
        type=float,
        nargs="+",
        default=None,
        metavar="NM",
        help="One or more contact thresholds in nm (default: 25 50 75 100).",
    )
    parser.add_argument(
        "--voxel-sizes-nm",
        type=float,
        nargs="+",
        default=None,
        metavar="NM",
        help="One or more voxel sizes in nm (default: 200 400).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="Maximum number of worker threads (default: 8).",
    )
    parser.add_argument(
        "--nm-per-native-unit",
        type=float,
        default=8.0,
        help="Coordinate scale in nm per native mesh unit (default: 8).",
    )
    parser.add_argument(
        "--output-dir",
        metavar="DIR",
        help="Output root (default: a named directory under mesh-dir-a's sibling exports directory).",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--top-by-area",
        type=int,
        metavar="N",
        help="Visualize the top N pairs ranked by min_contact_area.",
    )
    selection.add_argument(
        "--top-by-score",
        type=int,
        metavar="N",
        help="Visualize the top N pairs ranked by voxel score.",
    )
    selection.add_argument(
        "--body-pair",
        type=int,
        nargs=2,
        metavar=("BODY_ID_A", "BODY_ID_B"),
        help="Visualize one body-ID pair; requires --threshold-nm.",
    )
    parser.add_argument(
        "--threshold-nm",
        type=float,
        help="Threshold for --body-pair, in nm.",
    )
    parser.add_argument(
        "--ranking-scope",
        choices=("global", "per-threshold"),
        default="global",
        help=(
            "Rank top-N selections globally or per threshold; score ranking "
            "also groups per voxel size (default: global)."
        ),
    )
    parser.add_argument(
        "--visualization-output-dir",
        metavar="DIR",
        help="Directory for generated visualization HTML files.",
    )
    return parser


def parse_runner_config(
    argv: Sequence[str] | None = None,
) -> tuple[DataConfig, DataConfig, RunConfig, VisualizationConfig]:
    """Parse analysis and visualization options.

    Optional run settings use established defaults. Analysis requires
    ``--mesh-dir-a``; the second mesh directory defaults to the first.

    Args:
        argv: Optional command-line argument sequence; defaults to ``sys.argv``.

    Returns:
        Both mesh configs, run config, and visualization configuration.

    Raises:
        SystemExit: If required command-line arguments are missing or invalid.
    """
    parser = build_runner_argument_parser()
    arguments = parser.parse_args(argv)

    if not arguments.mesh_dir_a:
        parser.print_help()
        parser.exit(2, f"{parser.prog}: error: --mesh-dir-a is required\n")

    if arguments.mode == "visualize" and arguments.results_csv is None:
        parser.error("--results-csv is required when --mode visualize")
    if arguments.mode != "visualize" and arguments.results_csv is not None:
        parser.error("--results-csv can only be used with --mode visualize")

    if (arguments.body_pair is None) != (arguments.threshold_nm is None):
        parser.error("--body-pair and --threshold-nm must be provided together")
    if arguments.body_pair is not None and arguments.ranking_scope != "global":
        parser.error("--ranking-scope only applies to top-N selections")

    selection_options_used = (
        arguments.top_by_area is not None
        or arguments.top_by_score is not None
        or arguments.body_pair is not None
        or arguments.ranking_scope != "global"
        or arguments.visualization_output_dir is not None
    )
    if arguments.mode == "analyze" and selection_options_used:
        parser.error(
            "visualization options require --mode visualize or --mode analyze-and-visualize"
        )

    top_n = (
        arguments.top_by_area
        if arguments.top_by_area is not None
        else arguments.top_by_score
        if arguments.top_by_score is not None
        else 10
    )
    if top_n < 1:
        parser.error("top-N must be a positive integer")
    if arguments.threshold_nm is not None and (
        not np.isfinite(arguments.threshold_nm) or arguments.threshold_nm < 0
    ):
        parser.error("--threshold-nm must be finite and non-negative")

    mesh_dir_a = Path(arguments.mesh_dir_a)
    mesh_dir_b = Path(arguments.mesh_dir_b) if arguments.mesh_dir_b else mesh_dir_a
    data_config_a = DataConfig(
        mesh_dir=mesh_dir_a,
        nm_per_native_unit=arguments.nm_per_native_unit,
    )
    data_config_b = DataConfig(
        mesh_dir=mesh_dir_b,
        nm_per_native_unit=arguments.nm_per_native_unit,
    )

    # Keep established sweep defaults when the corresponding CLI options are omitted.
    thresholds_nm = arguments.thresholds_nm or (25.0, 50.0, 75.0, 100.0)
    voxel_sizes_nm = arguments.voxel_sizes_nm or (200.0, 400.0)

    if arguments.output_dir is None:
        # Separate default roots by mesh-set names; runner adds a unique run folder below.
        output_name = data_config_a.mesh_dir.name
        if (
            data_config_a.mesh_dir.expanduser().resolve()
            != data_config_b.mesh_dir.expanduser().resolve()
        ):
            output_name += "_" + data_config_b.mesh_dir.name
        output_dir = data_config_a.mesh_dir.parent / "exports" / output_name
    else:
        output_dir = arguments.output_dir

    run_config = RunConfig(
        thresholds_nm=thresholds_nm,
        voxel_size_nm=voxel_sizes_nm,
        workers=arguments.workers,
        output_dir=output_dir,
    )
    visualization_config = VisualizationConfig(
        mode=arguments.mode,
        results_csv=Path(arguments.results_csv) if arguments.results_csv else None,
        selection=(
            "pair"
            if arguments.body_pair is not None
            else "score"
            if arguments.top_by_score is not None
            else "area"
        ),
        top_n=top_n,
        body_pair=tuple(arguments.body_pair)
        if arguments.body_pair is not None
        else None,
        threshold_nm=arguments.threshold_nm,
        ranking_scope=arguments.ranking_scope,
        output_dir=(
            Path(arguments.visualization_output_dir)
            if arguments.visualization_output_dir is not None
            else None
        ),
    )
    return data_config_a, data_config_b, run_config, visualization_config

def get_neuprint_client(tok_path: str, ds: str = "male-cns:v1.0") -> Client:
    """Create a neuprint client for the given dataset and token file.

    Args:
        ds: Dataset name (e.g. "male-cns:v1.0").
        tok_path: Path to a text file containing the neuprint API token.

    Returns:
        An initialized :class:`navis.interfaces.neuprint.Client` instance.

    Raises:
        FileNotFoundError: If the token file does not exist.
        ValueError: If the token file is empty or contains only whitespace.
    """
    token_file = Path(tok_path)
    if not token_file.exists():
        raise FileNotFoundError(f"Neuprint token file not found: {token_file}")
    with token_file.open("r", encoding="utf-8") as handle:
        token = handle.read().strip()
    if not token:
        raise ValueError(f"Neuprint token file is empty or whitespace: {token_file}")
    return Client("https://neuprint.janelia.org", dataset=ds, token=token)


def fetch_body_ids_by_type(client: Client, neuron_type: str) -> list[int]:
    """Fetch sorted, distinct neuron body IDs for an exact neuron type."""
    if not isinstance(neuron_type, str) or not neuron_type.strip():
        raise ValueError("neuron_type must be a non-empty string")

    escaped_type = neuron_type.replace("\\", "\\\\").replace("'", "\\'")
    query = f"""
    MATCH (n:Neuron)
    WHERE n.type = '{escaped_type}'
    RETURN DISTINCT n.bodyId AS bodyId
    ORDER BY bodyId
    """
    result = client.fetch_custom(query)
    if "bodyId" not in result.columns:
        raise ValueError("neuPrint neuron-type query did not return a bodyId column")

    body_ids = sorted({int(body_id) for body_id in result["bodyId"].dropna()})
    if not body_ids:
        raise ValueError(f"No body IDs found for neuron type {neuron_type!r}")
    return body_ids


# The dataset loader is intentionally flexible: it accepts tabular data in the
# common neuroscience formats and then normalizes the ID and quality-control
# columns that downstream contact analyses expect.
def load_dataset(
    path: str | Path,
    rename_map_path: str | Path | None = None,
    nan_check_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Load a tabular dataset, optionally renaming columns using a JSON mapping.

    Feather files are read with :func:`pandas.read_feather`, Parquet files
    (``.parquet`` or ``.pq``) with :func:`pandas.read_parquet`, and CSV, TSV,
    and text files with :func:`pandas.read_csv`. ``.txt`` files use automatic
    separator detection, while any other suffix is also passed to
    :func:`pandas.read_csv` with its default comma separator. Without
    ``rename_map_path``, column names are left unchanged. When provided, the
    JSON file must contain an object mapping existing column names to their
    desired names, for example ``{"body_id": "bodyId", "cell": "cell_type"}``.

    Args:
        path: Path to the tabular dataset.
        rename_map_path: Optional path to a JSON object mapping source column
            names to destination names.
        nan_check_columns: Optional list of column names used to filter rows;
            rows with a NaN value in any listed column are removed. Each column
            must be a string and exist after any rename mapping is applied.

    Returns:
        A DataFrame containing the loaded data after optional renaming and
        cleanup. When a ``bodyId`` column exists, non-numeric values are
        dropped and the remaining values are converted to integers. Rows with
        missing values in ``nan_check_columns`` are also dropped when that
        argument is given. The returned index is reset to be consecutive.

    Raises:
        FileNotFoundError: If the dataset or rename-map file does not exist.
        ValueError: If the rename map is not a JSON object of string names, a
            requested NaN-check column is missing, or the rename map is invalid
            JSON.
        TypeError: If ``nan_check_columns`` contains non-string entries.
    """
    # Resolve and validate the input path before selecting a reader.
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {data_path}")

    # Use the reader that matches the file format; infer separators for .txt.
    suffix = data_path.suffix.lower()
    if suffix == ".feather":
        df = pd.read_feather(data_path)
    elif suffix in {".parquet", ".pq"}:
        df = pd.read_parquet(data_path)
    elif suffix in {".csv", ".tsv", ".txt"}:
        sep = "," if suffix == ".csv" else ("\t" if suffix == ".tsv" else None)
        df = pd.read_csv(data_path, sep=sep, engine="python" if sep is None else "c")
    else:
        df = pd.read_csv(data_path)

    # Work on a copy so subsequent normalization does not affect shared data.
    df = df.copy()

    # Apply an optional JSON mapping from source names to destination names.
    if rename_map_path is not None:
        rename_path = Path(rename_map_path)
        if not rename_path.exists():
            raise FileNotFoundError(f"Column rename map not found: {rename_path}")
        with rename_path.open("r", encoding="utf-8") as handle:
            rename_map = json.load(handle)
        if not isinstance(rename_map, dict) or not all(
            isinstance(source, str) and isinstance(target, str)
            for source, target in rename_map.items()
        ):
            raise ValueError(
                "Column rename JSON must be an object of string column names"
            )
        df = df.rename(columns=rename_map)

    # Convert neuron IDs to integers and discard values that cannot be parsed.
    if "bodyId" in df.columns:
        df["bodyId"] = pd.to_numeric(df["bodyId"], errors="coerce")
        df = df.dropna(subset=["bodyId"])
        df["bodyId"] = df["bodyId"].astype(int)

    # Normalize coordinates and retain only rows with all three valid values.
    # coordinate_columns = ["x", "y", "z"]
    # if all(column in df.columns for column in coordinate_columns):
    #     for column in coordinate_columns:
    #         df[column] = pd.to_numeric(df[column], errors="coerce")
    #     df = df.dropna(subset=coordinate_columns)

    # Optionally remove rows missing values in caller-selected columns.
    if nan_check_columns is not None:
        if not all(isinstance(column, str) for column in nan_check_columns):
            raise TypeError("nan_check_columns must contain only column-name strings")
        missing_columns = [
            column for column in nan_check_columns if column not in df.columns
        ]
        if missing_columns:
            raise ValueError(
                f"NaN check columns not found in dataset: {missing_columns}"
            )
        if nan_check_columns:
            df = df.dropna(subset=nan_check_columns)

    # Return a clean, consecutive index after any rows were removed.
    return df.reset_index(drop=True)


def load_obj_vertices(obj_path: str | Path) -> np.ndarray:
    """Read vertex coordinates from a Wavefront OBJ file.

    Only ``v`` vertex records containing at least three coordinates are read.
    The first three values after ``v`` are retained, while comments, faces,
    normals, texture coordinates, and other records are ignored.

    Args:
        obj_path: Path to the OBJ file.

    Returns:
        A float NumPy array with shape ``(n_vertices, 3)``, containing the
        ``x``, ``y``, and ``z`` coordinates of each parsed vertex.

    Raises:
        FileNotFoundError: If ``obj_path`` does not exist.
        ValueError: If a vertex coordinate is malformed or no vertices exist.
    """
    # Ensure the requested mesh exists before opening it.
    path = Path(obj_path)
    if not path.exists():
        raise FileNotFoundError(f"Mesh file not found: {path}")

    # Read only OBJ vertex records; other records and comments are irrelevant.
    vertices: list[list[float]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if parts[0] == "v" and len(parts) >= 4:
                try:
                    # Keep the first three coordinates from each vertex record.
                    vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
                except ValueError as exc:
                    raise ValueError(
                        f"Malformed vertex in OBJ file {path}: {stripped}"
                    ) from exc

    # Reject empty meshes, otherwise return a numeric (n, 3) array.
    if not vertices:
        raise ValueError(f"No vertices found in OBJ file: {path}")
    return np.asarray(vertices, dtype=float)


def get_all_mesh_paths(mesh_dir: str | Path | None) -> dict[int, str]:
    """Discover OBJ meshes with numeric body IDs beneath a directory.

    Nested directories are searched recursively. Passing ``None`` represents
    an omitted optional mesh set and returns an empty mapping.

    Args:
        mesh_dir: Directory containing ``<body_id>.obj`` files, optionally
            nested beneath type-specific subdirectories.

    Returns:
        A mapping from numeric body IDs to resolved OBJ paths. An omitted
        directory returns an empty mapping.

    Raises:
        FileNotFoundError: If the provided directory does not exist.
        NotADirectoryError: If the provided path is not a directory.
        ValueError: If no OBJ files with numeric stems are found.
    """
    # Scalar mesh directories are treated as optional in the self-comparison case,
    # but a supplied directory must still be valid and populated with numeric OBJ
    # entries. The body ID is the stable key across the rest of the pipeline.
    if mesh_dir is None:
        # A missing second mesh directory represents self-comparison, not an error.
        return {}

    # Normalize paths once so tilde expansion and returned absolute paths agree.
    directory = Path(mesh_dir).expanduser().resolve()
    if not directory.exists():
        raise FileNotFoundError(f"Mesh directory not found: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Mesh path is not a directory: {directory}")

    # Use rglob so nested {neuron_type}/{body_id}.obj directories are also found.
    mesh_paths = {
        int(f.stem): str(f.resolve())
        for f in directory.rglob("*.obj")
        if f.stem.isdigit()
    }
    if not mesh_paths:
        # An empty directory is usually a mistaken input and cannot produce pairs.
        raise ValueError(f"No OBJ meshes with numeric body IDs found in {directory}")
    return mesh_paths


# TODO: should face reshaping to (N * 3, 3) via np.asarray(faces, dtype=np.int32).reshape((-1, 3)) be changed or not? reshaped version matches navis.MeshNeuron version
# Example: If your original faces array has a shape of (2, 3, 3) (so 2 triangles, totaling 18 elements), the resulting array will have a shape of (6, 3).
# [
#   [x1, y1, z1],  # Triangle 0 - Vertex 0
#   [x2, y2, z2],  # Triangle 0 - Vertex 1
#   [x3, y3, z3],  # Triangle 0 - Vertex 2
#   [x4, y4, z4],  # Triangle 1 - Vertex 0
#   [x5, y5, z5],  # Triangle 1 - Vertex 1
#   [x6, y6, z6],  # Triangle 1 - Vertex 2
#   ...
# ]
# You should keep the reshaped (-1, 3) version if you are passing this data to 3D rendering engines or graphics libraries (like OpenGL, open3d, trimesh, or a .obj file exporter). These tools almost universally expect a flat, continuous pool of 3D coordinates (Vertices) or a single list of indices.
# You should leave it in its original (N, 3, 3) shape if you are performing mathematical calculations that rely on individual triangles, such as computing face normals, finding triangle areas, or calculating ray-triangle intersections.
# 
def load_obj_mesh(obj_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read vertex coordinates (shape N, 3) and triangulated faces from a Wavefront OBJ file.

    Positive and negative OBJ vertex indices are supported. Faces are stored as int indices (shape N*3, 3) into the vertice array, where 3 consecutive arrays in dimension 0 constitute one face.
    """
    # Many OBJ files encode a single mesh as a list of vertices followed by faces.
    # The conversion below keeps the geometric coordinates and also expands each
    # polygonal face into triangles so downstream contact-area routines can work
    # with a regular triangular mesh representation.
    path = Path(obj_path)
    if not path.exists():
        raise FileNotFoundError(f"Mesh file not found: {path}")

    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if parts[0] == "v" and len(parts) >= 4:
                try:
                    vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
                except ValueError as exc:
                    raise ValueError(
                        f"Malformed vertex in OBJ file {path}: {stripped}"
                    ) from exc
            elif parts[0] == "f":
                if len(parts) < 4:
                    raise ValueError(f"Malformed face in OBJ file {path}: {stripped}")
                face_indices = []
                for part in parts[1:]:
                    try:
                        obj_index = int(part.split("/", 1)[0])
                    except ValueError as exc:
                        raise ValueError(
                            f"Malformed face in OBJ file {path}: {stripped}"
                        ) from exc
                    if obj_index == 0:
                        raise ValueError(
                            f"Invalid zero-based OBJ face index in {path}: {stripped}"
                        )
                    vertex_index = (
                        obj_index - 1 if obj_index > 0 else len(vertices) + obj_index
                    )
                    if vertex_index < 0 or vertex_index >= len(vertices):
                        raise ValueError(
                            f"OBJ face index out of range in {path}: {stripped}"
                        )
                    face_indices.append(vertex_index)

                for index in range(1, len(face_indices) - 1):
                    faces.append(
                        [
                            face_indices[index - 1],
                            face_indices[index],
                            face_indices[index + 1],
                        ]
                    )

    if not vertices:
        raise ValueError(f"No vertices found in OBJ file: {path}")
    return (
        np.asarray(vertices, dtype=float),
        np.asarray(faces, dtype=np.int32).reshape((-1, 3)),
    )

def _validate_mesh_scale(nm_per_native_unit: float) -> float:
    """Validate the isotropic coordinate scale used by the mesh bridge."""
    if isinstance(nm_per_native_unit, bool) or not isinstance(nm_per_native_unit, Real):
        raise TypeError("nm_per_native_unit must be a real number")
    scale = float(nm_per_native_unit)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("nm_per_native_unit must be finite and positive")
    return scale

def _validate_mesh_neuron(
    mesh: navis.MeshNeuron, body_id: int, nm_per_native_unit: float
) -> None:
    """Check geometry and metadata without processing or changing index order."""
    if isinstance(body_id, bool) or not isinstance(body_id, Integral):
        raise TypeError("Mesh registry keys must be integer body IDs")
    if not isinstance(mesh, navis.MeshNeuron):
        raise TypeError(f"Body {body_id} must be a navis.MeshNeuron")
    if (
        isinstance(mesh.id, bool)
        or not isinstance(mesh.id, Integral)
        or mesh.id != body_id
    ):
        raise ValueError(f"Mesh ID must match integer registry key {body_id}")
    vertices, faces = mesh.vertices, mesh.faces
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
        raise ValueError(f"Body {body_id} must have nonempty (n, 3) vertices")
    if not np.isfinite(vertices).all():
        raise ValueError(f"Body {body_id} has non-finite vertices")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"Body {body_id} must have (m, 3) triangular faces")
    if not np.issubdtype(faces.dtype, np.integer):
        raise ValueError(f"Body {body_id} must have integer face indices")
    if faces.size and (faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError(f"Body {body_id} has out-of-range face indices")
    try:
        units_nm = np.asarray(
            mesh.units_xyz.magnitude, dtype=float
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"Body {body_id} must declare physical length units") from exc
    if not np.allclose(units_nm, nm_per_native_unit, rtol=1e-12, atol=0):
        raise ValueError(
            f"Body {body_id} units must match isotropic {nm_per_native_unit:g} nm; "
            "convert coordinates explicitly before preparing the comparison"
        )

# TODO: recheck unit conversion logic and whether to use navis.MeshNeuron.convert_units() or not. 
# The current implementation uses convert_units() to check if the units of the mesh match the expected nm_per_native_unit. If they don't match, it raises a ValueError. 
# This is important for ensuring that all meshes are in the same unit system before performing any analysis.
def load_mesh_neuron(
    obj_path: str | Path | None,
    body_id: int,
    type: str | None = None,
    nm_per_native_unit: float = 8.0,
) -> navis.MeshNeuron:
    """Load mesh of neuron type as a vertex-order-preserving MeshNeuron from local mesh obj mesh files.
    If type isn't given, it will be estimated as the parent directory of the mesh file path in "obj_path".
    
    Coordinates are float64, matching ``preload_meshes``. Units are metadata,
    not a coordinate conversion. Duplicate and unused vertices and the existing
    polygon triangulation are preserved; no mesh processing is performed.
    Invalid geometry, non-integer IDs and non-positive scales raise errors.
    """
    scale = _validate_mesh_scale(nm_per_native_unit)
    if not isinstance(body_id, Integral):
        raise TypeError("body_id must be an integer")
    
    elif obj_path:
        if not type: type = str(Path(obj_path).resolve().parent)
        vertices, faces = load_obj_mesh(obj_path)
        mesh = navis.MeshNeuron(
            (vertices.astype(np.float64), faces.astype(np.int32)),
            id=int(body_id),
            name=type,
            units=f"{scale} nm",
            process=False,
        )
    else:
        raise ValueError("must specify obj_path and body_id -_-")
    _validate_mesh_neuron(mesh, body_id, scale)
    return mesh

def preload_mesh_neurons(
    mesh_paths: Mapping[int, str | Path],
    type: str | None,
    neuron_bids: list[int] | None = None,
    use_neuprint: bool | None = None,
    client: Client | None = None,
    nm_per_native_unit: float = 8.0,
) -> dict[int, navis.MeshNeuron]:
    """Load a nonempty body-ID registry with faces for opt-in navis analysis.

    Unlike the legacy vertex-only preloader, this retains faces for every body.
    File and geometry errors propagate; a missing cohort is not silently valid.
    """
    scale = _validate_mesh_scale(nm_per_native_unit)
    if use_neuprint:
        if not client:
            raise ValueError("to use neuprint, pass initialized interfaces.neuprint.Client class")
        elif not neuron_bids: raise ValueError("to use neuprint, pass list of body_ids to fetch corresponding meshes")
        elif neuron_bids: 
            ns: dict[int, MeshNeuron] = {int(n.id): n for n in fetch_via_neuprint(client, neuron_bids).neurons}
    if mesh_paths:
        ns: dict[int, MeshNeuron] = {
            int(body_id): load_mesh_neuron(path, body_id, type=type, nm_per_native_unit=scale)
            for body_id, path in mesh_paths.items()
        }
    else: raise ValueError("must load something -_-")
    return ns


def preload_meshes(mesh_paths: dict[int, str]) -> dict[int, np.ndarray]:
    """Load every mesh's vertices into memory.

    Args:
        mesh_paths: Mapping from integer body IDs to local OBJ file paths.

    Returns:
        A mapping from each body ID to its ``(n_vertices, 3)`` float vertex
        array, as returned by :func:`load_obj_vertices`.

    Raises:
        FileNotFoundError: If any OBJ file does not exist.
        ValueError: If any OBJ file has malformed or missing vertices.
    """
    # Convert each mesh to a compact float64 array once so the comparison stage
    # can query many point sets without repeatedly reparsing the file system.
    return {
        bid: np.asarray(load_obj_vertices(path), dtype=np.float64)
        for bid, path in mesh_paths.items()
    }


def preload_meshbounds(
    mesh_vertices: dict[int, np.ndarray],
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """
    Precompute Axis-Aligned Bounding Boxes (AABB) for instant spatial rejection
    Bounds structure: (min_x, min_y, min_z), (max_x, max_y, max_z)
    """
    # The bounding-box test is a cheap geometric filter: if the boxes do not
    # overlap at the supplied threshold, the expensive nearest-neighbor search can
    # be skipped for that body pair.
    return {
        bid: (verts.min(axis=0), verts.max(axis=0))
        for bid, verts in mesh_vertices.items()
    }


def preload_meshtrees(mesh_vertices: dict[int, np.ndarray]) -> dict[int, KDTree]:
    """Build a reusable balanced KDTree for each neuron's vertices.

    Args:
        mesh_vertices: Mapping from integer body IDs to ``(n_vertices, 3)``
            vertex arrays.

    Returns:
        A mapping from each body ID to a ``scipy.spatial.KDTree`` built from
        its vertices with ``balanced_tree=True``.
    """
    return {
        body_id: KDTree(verts, balanced_tree=True)
        for body_id, verts in mesh_vertices.items()
    }

async def fetch_mesh_via_sftp(
    meshes_by_type: dict[str, list[int]],
    remote_root: str,
    local_root: str | Path,
    host: str,
    username: str,
    password: str,
    port: int = 22,
    known_hosts: str | Path | None = None,
) -> dict[str, dict[int, str]]:
    """Connect by password-authenticated SSH and optionally download grouped meshes.

    Remote files are expected at ``{remote_root}/{neuron_type}/{body_id}.obj``
    and are saved beneath the same type-specific directory under ``local_root``.
    Each local neuron-type directory is created as needed. Passing an empty
    ``meshes_by_type`` mapping checks the SSH connection only; it does not start
    an SFTP session, create local directories, or access remote files.

    Args:
        meshes_by_type: Mapping from neuron-type directory names to lists of
            integer body IDs whose OBJ meshes should be downloaded.
        remote_root: Remote directory containing the neuron-type directories.
            A trailing slash is ignored.
        local_root: Local directory under which downloaded meshes are stored.
        host: SFTP server hostname.
        username: Account name used to authenticate with the server.
        password: Account password used to authenticate with the server.
        port: SSH/SFTP server port. Defaults to 22.
        known_hosts: Optional path to a known-hosts file. When omitted,
            AsyncSSH uses its default host-key verification settings.

    Returns:
        A nested mapping of neuron type to body ID to the downloaded local path.
        Returns an empty mapping when ``meshes_by_type`` is empty.

    Raises:
        RuntimeError: If the module-level ``asyncssh`` reference is ``None``.
            Importing this module normally requires AsyncSSH; this check is
            defensive.
        TypeError: If the mapping, its keys, or its body-ID lists have invalid
            types, or if a body ID is a boolean or non-integer.
        ValueError: If a neuron type is not a single directory name or a body
            ID is negative.
        Connection or transfer errors from AsyncSSH propagate to the caller.
    """
    # Require the optional SFTP library and a mapping before doing any work.
    if asyncssh is None:
        raise RuntimeError(
            "asyncssh is required for SFTP downloads; install it with 'pip install asyncssh'"
        )
    if not isinstance(meshes_by_type, dict):
        raise TypeError(
            "meshes_by_type must map neuron-type strings to lists of body IDs"
        )

    # Normalize the local destination and prepare the result mapping.
    local_root_path = Path(local_root)
    downloads: dict[str, dict[int, str]] = {}
    remote_root = remote_root.rstrip("/")

    # Validate names and IDs before opening the network connection.
    for neuron_type, body_ids in meshes_by_type.items():
        if not isinstance(neuron_type, str):
            raise TypeError("Neuron-type keys must be strings")
        if not neuron_type or "/" in neuron_type or neuron_type in {".", ".."}:
            raise ValueError(
                f"Neuron type must be a single directory name: {neuron_type!r}"
            )
        if not isinstance(body_ids, list):
            raise TypeError(f"Body IDs for neuron type {neuron_type!r} must be a list")
        for body_id in body_ids:
            if isinstance(body_id, bool) or not isinstance(body_id, (int, np.integer)):
                raise TypeError(f"Body IDs must be integers; got {body_id!r}")
            if body_id < 0:
                raise ValueError(f"Body IDs must be non-negative; got {body_id}")

    # Pass credentials and use an explicit known-hosts file only when supplied.
    connection_options = {
        "port": port,
        "username": username,
        "password": password,
    }
    if known_hosts is not None:
        connection_options["known_hosts"] = str(known_hosts)

    # Authenticate once; an empty request is a connection-only check.
    async with asyncssh.connect(host, **connection_options) as connection:
        if not meshes_by_type:
            return downloads
        # Reuse one SFTP session to download every requested mesh.
        async with connection.start_sftp_client() as sftp:
            for neuron_type, body_ids in meshes_by_type.items():
                # Mirror the server's neuron-type directory locally.
                type_directory = local_root_path / neuron_type
                type_directory.mkdir(parents=True, exist_ok=True)
                downloads[neuron_type] = {}

                for body_id in body_ids:
                    # Build matching remote/local OBJ paths and transfer the mesh.
                    filename = f"{body_id}.obj"
                    remote_path = f"{remote_root}/{neuron_type}/{filename}"
                    local_path = type_directory / filename
                    await sftp.get(remote_path, str(local_path))

                    # Keep the downloaded path indexed by its neuron type and ID.
                    downloads[neuron_type][body_id] = str(local_path)

    # Return the paths only after all requested files have downloaded.
    return downloads

async def fetch_via_sftp(
    paths: list[str] | list[Path],
    local_root: str | Path,
    host: str,
    username: str,
    password: str,
    port: int = 22,
    known_hosts: str | Path | None = None,
) -> dict[str, str]:
    """Connect by password-authenticated SSH and download remote paths.

    Each entry in ``paths`` is a path on the SFTP server. A remote directory
    is mirrored under ``local_root`` using the directory's own base name, so
    ``/data/meshes/L1`` is downloaded as ``local_root/L1``. The subtree is
    copied recursively, recreating nested files and empty directories; when
    the destination directory already exists, the remote tree is merged into
    it instead of being nested inside it. A remote file is saved as
    ``local_root/<file name>``. Passing an empty ``paths`` list checks the
    SSH connection only; it does not start an SFTP session, create
    ``local_root``, or access remote files.

    Args:
        paths: Remote paths of the files or directories to download. Entries
            must currently be ``str``; ``Path`` entries are rejected even
            though the type annotation accepts them.
        local_root: Local directory under which downloads are stored. When
            ``paths`` is non-empty, it is resolved to an absolute path and
            created, including any missing parents, before the transfer.
        host: SFTP server hostname.
        username: Account name used to authenticate with the server.
        password: Account password used to authenticate with the server.
        port: SSH/SFTP server port. Defaults to 22.
        known_hosts: Optional path to a known-hosts file. When omitted,
            AsyncSSH uses its default host-key verification settings.

    Returns:
        A mapping of remote paths to the absolute local paths they were
        downloaded to. Entries are recorded from AsyncSSH's transfer progress
        reports, so the mapping includes the requested files and any
        directories reported during the recursive transfer, plus nested
        transferred files. Empty directories are recreated locally but are not
        keys in the mapping. Returns an empty mapping when ``paths`` is empty.

    Raises:
        TypeError: If ``paths`` is not a list or holds non-``str`` entries.
        Connection or transfer errors from AsyncSSH propagate to the caller.
    """
    if not isinstance(paths, list):
        raise TypeError("paths must be a list of pathlib.Path objects")
    for p in paths:
        if not isinstance(p, str):
            raise TypeError(
                f"paths entries must be pathlib.Path objects; got {type(p).__name__}"
            )

    # Normalize the local destination and prepare the result mapping.
    local_root_path = Path(local_root).resolve()
    downloads: dict[str, str] = {}

    def _record_transfer(
        srcpath: bytes, dstpath: bytes, copied: int, total: int
    ) -> None:
        """Record each remote path reported by the recursive transfer."""
        downloads[os.fsdecode(srcpath)] = os.fsdecode(dstpath)

    # Pass credentials and use an explicit known-hosts file only when supplied.
    connection_options = {
        "port": port,
        "username": username,
        "password": password,
    }
    if known_hosts is not None:
        connection_options["known_hosts"] = str(known_hosts)

    # Authenticate once; an empty request is a connection-only check.
    async with asyncssh.connect(host, **connection_options) as connection:
        if not paths:
            return downloads
        # Reuse one SFTP session to download every file or directory
        async with connection.start_sftp_client() as sftp:
            local_root_path.mkdir(parents=True, exist_ok=True)

            # Mirror every requested path in a single recursive transfer; the
            # progress handler records each file as it is copied.
            await sftp.get(
                remotepaths=paths,
                localpath=str(local_root_path),
                recurse=True,
                progress_handler=_record_transfer,
            )

    # Return the paths only after all requested files have downloaded.
    return downloads

def fetch_meshes_via_neuprint(
    c: Client,
    nl: list[int],
    lod: int = 0,
    *,
    with_synapses: bool = True,
) -> NeuronList:
    """Fetch neurons via neuprint interface "online", requres pre-init neuprint client with loaded api-token and pre-selected dataset

    Args:
        c (Client): neuprint interface client object
        nl (list[int]): list of body ids to fetch
        lod: level of detail, keep default = 0 if goal is highest detail, higher lod -> less detail
        with_synapses: Whether to fetch synapses along with each mesh.
    """

    ns = fetch_mesh_neuron(
        nl,
        client=c,
        lod=lod,
        with_synapses=with_synapses,
        missing_mesh="raise",
        max_threads=os.cpu_count() or 1,
        parallel=True,
    )
    return ns

def get_mesh_dict(c: Client, body_ids: list[int], lod=0):
    """Fetch neurons via neuprint interface "online", requres pre-init neuprint client with loaded api-token and pre-selected dataset

    Args:
        c (Client): neuprint interface client object
        body_ids (list[int]): list of body ids to fetch
        lod: level of detail, keep default = 0 if goal is highest detail, higher lod -> less detail
    """
    
    """Fetch meshes for the requested IDs, preserving their input order."""
    if not body_ids:
        raise ValueError("body_ids must contain at least one ID")
    ns = fetch_meshes_via_neuprint(c, body_ids, lod=lod)
    mesh_dict = {int(n.id): navis.core.MeshNeuron(n) for n in ns.neurons}
    missing_ids = sorted(set(body_ids) - mesh_dict.keys())
    if missing_ids:
        raise ValueError(f"neuPrint returned no mesh for body IDs {missing_ids}")
    return mesh_dict

###
### Functions for fixing meshes
###

def remove_small_mesh_fragments(
    mesh: navis.core.MeshNeuron,
    threshold: int,
) -> None:
    """Remove connected vertex components no larger than threshold."""
    trimesh_mesh = mesh.trimesh
    to_drop = [
        vertex
        for component in navis.graph.graph_utils._connected_components(mesh)
        if len(component) <= threshold
        for vertex in component
    ]
    remove = np.isin(np.arange(len(trimesh_mesh.vertices)), to_drop)
    trimesh_mesh.update_vertices(~remove)

def fix_mesh_neuron(mesh: navis.core.MeshNeuron, fill_holes: bool = False) -> navis.core.MeshNeuron:
    """Apply compatible Trimesh cleanup and map it back to a MeshNeuron."""
    trimesh_mesh = mesh.trimesh

    if fill_holes:
        trimesh_mesh.fill_holes()

    trimesh_mesh.remove_infinite_values()
    trimesh_mesh.merge_vertices()

    if len(trimesh_mesh.faces):
        sorted_faces = np.sort(np.asarray(trimesh_mesh.faces), axis=1)
        _, unique_indices = np.unique(sorted_faces, axis=0, return_index=True)
        keep_faces = np.zeros(len(trimesh_mesh.faces), dtype=bool)
        keep_faces[np.sort(unique_indices)] = True
        trimesh_mesh.update_faces(keep_faces)

    degenerate = trimesh_mesh.nondegenerate_faces()
    if len(degenerate) == len(trimesh_mesh.faces):
        trimesh_mesh.update_faces(degenerate)

    # Per-component inversion checks divide by volume for planar closed fragments.
    trimesh_mesh.fix_normals(multibody=False)
    trimesh_mesh.remove_unreferenced_vertices()

    mesh.vertices, mesh.faces = trimesh_mesh.vertices, trimesh_mesh.faces
    mesh._clear_temp_attr()
    return mesh

def navis_fix_mesh_dict(
    mesh_dict: dict[int, navis.core.MeshNeuron],
    flags: dict | None,
    *,
    return_originals: bool = False,
) -> (
    dict[int, navis.core.MeshNeuron]
    | tuple[dict[int, navis.core.MeshNeuron], dict[int, navis.core.MeshNeuron]]
):
    """Fix meshes in a dictionary of MeshNeurons.
    What fix_mesh does:
    1. Remove infinite values
    2. Merge duplicate vertices
    3. Remove duplicate and degenerate faces
    4. Fix normals
    5. Remove unreference vertices
    6. Remove disconnected fragments (Optional)
    7. Fill holes (Optional)

    Args:
        mesh_dict (dict[int, navis.MeshNeuron]): A dictionary mapping body IDs to MeshNeurons.
        flags (dict): Flags for fixing the meshes.
            options: 
            fill_holes :        bool
                                If True will try to fix holes in the mesh.
            remove_fragments :  False | int
                                If a number is given, will iterate over the mesh's
                                connected components and remove those consisting of less
                                than the given number of vertices. For example,
                                `remove_fragments=5` will drop parts of the mesh
                                that consist of five or less connected vertices.
            inplace :           bool
                                If True, will perform fixes on the input mesh. If False,
                                will make a copy and leave the original untouched.
        return_originals: If True, return ``(original_meshes, fixed_meshes)``.
            The originals are snapshots taken before any in-place fixing.

    Returns:
        By default, a dictionary of fixed MeshNeurons. If ``return_originals``
        is True, a tuple containing pre-fix snapshots and the fixed meshes.
    """

    if flags is None:
        if return_originals:
            return (
                {bid: mesh.copy() for bid, mesh in mesh_dict.items()},
                mesh_dict,
            )
        return mesh_dict

    fixed_meshes: dict[int, navis.core.MeshNeuron] = {}
    original_meshes: dict[int, navis.core.MeshNeuron] = {}
    failures: dict[int, str] = {}
    remove_fragments = flags.get("remove_fragments", False)
    fill_holes = bool(flags.get("fill_holes", False))
    inplace = bool(flags.get("inplace", False))

    for bid, mesh in mesh_dict.items():
        if not isinstance(mesh, navis.core.MeshNeuron) or mesh is None:
            continue
        body_failures: list[str] = []
        fixed_mesh: navis.core.MeshNeuron | Trimesh = mesh
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always", RuntimeWarning)
            try:
                if return_originals:
                    original_meshes[bid] = mesh.copy()
                working_mesh = mesh if inplace else mesh.copy()
                if remove_fragments:
                    remove_small_mesh_fragments(
                        working_mesh,
                        threshold=int(remove_fragments),
                    )

                fixed_mesh = fix_mesh_neuron(
                    working_mesh,
                    fill_holes=fill_holes,
                )
            except Exception as exc:
                body_failures.append(f"{type(exc).__name__}: {exc}")

        body_failures.extend(
            f"{warning.category.__name__}: {warning.message}"
            for warning in caught_warnings
            if issubclass(warning.category, RuntimeWarning)
        )
        if body_failures:
            failures[bid] = "; ".join(body_failures)
        else:
            fixed_meshes[bid] = fixed_mesh

    if failures:
        failure_details = "; ".join(
            f"body ID {body_id}: {details}" for body_id, details in failures.items()
        )
        raise RuntimeError(
            f"Mesh fixing failed for {len(failures)} body ID(s): {failure_details}"
        )

    if return_originals:
        return original_meshes, fixed_meshes
    return fixed_meshes
