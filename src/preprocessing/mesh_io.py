from collections.abc import Mapping
from numbers import Integral, Real
from pathlib import Path

import navis
import numpy as np
from navis import MeshNeuron
from navis.interfaces.neuprint import Client
from scipy.spatial import KDTree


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
