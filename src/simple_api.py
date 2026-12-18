"""One-line helpers for the most common fly-contactome queries.

Each function hides the whole pipeline (neuPrint connection, mesh download,
optional repair, and the geometry itself) behind a single call. Set
``YOUR_TOKEN`` once, then ask direct questions:

    import simple_api
    simple_api.YOUR_TOKEN = "paste your token here"  # the token you need to access the neuprint server
    simple_api.get_total_surface(17299)
    simple_api.get_contact_area(61997, 117461)
    simple_api.get_surface_in_roi(17299, "ME_R_layer_03")
"""

from __future__ import annotations

from collections.abc import Sequence

from navis.core import MeshNeuron
from navis.interfaces.neuprint import Client

from mainprocessing.contact.neuron_comp import NeuronComp
from postprocessing.viz import navis_view
from preprocessing import mesh_repair, neuprint_io

YOUR_TOKEN = "paste your token here"  # the token you need to access the neuprint server

NEUPRINT_SERVER = "https://neuprint.janelia.org"
DATASET = "male-cns:v1.0"
DEFAULT_LOD = 0

_CONTACT_METHODS = {
    "vertex_span": ["min_vertex_span_area"],
    "proximity": ["sampled_surface_proximity"],
    "voxel": ["shared_voxel_score"],
}

_RELATIVE_CONTACT_METHODS = {
    "vertex_span_frac": ["min_vertex_span_area_frac"],
    "min_frac_adj_verts": ["min_frac_adj_verts"],
    "combined_frac_adj_verts": ["combined_frac_adj_verts"],
}

_client: Client | None = None
_meshes: dict[tuple[int, int], MeshNeuron] = {}


def reset_cache() -> None:
    """Drop the cached neuPrint client and all downloaded meshes."""
    global _client
    _client = None
    _meshes.clear()


def _get_client() -> Client:
    global _client
    if _client is None:
        token = YOUR_TOKEN
        if (
            not isinstance(token, str)
            or not token.strip()
            or "paste your token here" in token
        ):
            raise ValueError(
                "Set simple_api.YOUR_TOKEN to your neuprint API token "
                "before calling this function."
            )
        _client = Client(NEUPRINT_SERVER, dataset=DATASET, token=token.strip())
    return _client


def _get_meshes(
    body_ids: Sequence[int], lod: int = DEFAULT_LOD
) -> dict[int, MeshNeuron]:
    ids = [int(body_id) for body_id in body_ids]
    missing = sorted({body_id for body_id in ids if (body_id, lod) not in _meshes})
    if missing:
        fetched = neuprint_io.get_mesh_dict(_get_client(), missing, lod=lod)
        for body_id, mesh in fetched.items():
            _meshes[(body_id, lod)] = mesh
    return {body_id: _meshes[(body_id, lod)] for body_id in ids}


def _prepare_meshes(
    mesh_dict: dict[int, MeshNeuron], fix_mesh: bool
) -> dict[int, MeshNeuron]:
    if not fix_mesh:
        return mesh_dict
    return {
        body_id: mesh_repair.fix_mesh_neuron(mesh)
        for body_id, mesh in mesh_dict.items()
    }


def get_total_surface(
    body_id: int,
    method: str = "mesh",
    lod: int = DEFAULT_LOD,
    fix_mesh: bool = False,
) -> float:
    """Return the total surface area of one neuron in square nanometers.

    Args:
        body_id: neuPrint body ID of the neuron.
        method: Estimation method. Currently only ``"mesh"`` is implemented
            (sum of the mesh triangle areas).
        lod: Level of detail of the downloaded mesh (0 = highest detail).
        fix_mesh: If True, clean the mesh (merge duplicate vertices, fill
            holes, drop small fragments) before measuring.
    """
    if method != "mesh":
        raise ValueError(f"Unknown method {method!r}; available methods: 'mesh'")
    mesh_dict = _prepare_meshes(_get_meshes([body_id], lod), fix_mesh)
    comp = NeuronComp(mesh_dict)
    return comp.get_mesh_surface_area_nm2(int(body_id))


def get_contact_area(
    body_id_a: int,
    body_id_b: int,
    method: str = "proximity",
    threshold_nm: float = 30.0,
    voxel_size_nm: float = 200.0,
    lod: int = DEFAULT_LOD,
    fix_mesh: bool = False,
) -> float:
    """Return the estimated contact area between two neurons in square nanometers.

    Args:
        body_id_a: neuPrint body ID of the first neuron.
        body_id_b: neuPrint body ID of the second neuron.
        method: Estimation method (see below).
        threshold_nm: Maximum distance between surface points that still
            counts as contact (used by all methods).
        voxel_size_nm: Side length of the voxel grid used by the
            ``"voxel"`` method.
        lod: Level of detail of the downloaded meshes (0 = highest detail).
        fix_mesh: If True, clean both meshes before measuring.

    Methods:
        ``"proximity"`` (default): surface area of each neuron lying within 
        ``threshold_nm`` of the other one; the minimum of the two directions
        is returned. Works for open (non-watertight) meshes.
        ``"vertex_span"``: approximate contact-patch area from the
        span of the closest vertices on each mesh. The most direct area
        estimate; assumes locally uniform vertex spacing.
        ``"voxel"``: shared-voxel contact score. A unitless contact proxy,
        not an area in nm^2.
    """
    if method not in _CONTACT_METHODS:
        raise ValueError(
            f"Unknown method {method!r}; available methods: "
            f"{sorted(_CONTACT_METHODS)}"
        )
    mesh_dict = _prepare_meshes(_get_meshes([body_id_a, body_id_b], lod), fix_mesh)
    comp = NeuronComp(mesh_dict)
    results = comp.compare_pair_in_memory(
        int(body_id_a),
        int(body_id_b),
        threshold_nm=threshold_nm,
        voxel_size_nm=voxel_size_nm,
        analysis_criteria=_CONTACT_METHODS[method],
    )
    if method == "vertex_span":
        return float(results["min_area"])
    if method == "proximity":
        return float(results["sampled_surface_near_area_nm2_min"])
    return float(results["shared_voxel_score"])


def get_relative_contact(
    body_id_a: int,
    body_id_b: int,
    method: str = "min_frac_adj_verts",
    threshold_nm: float = 50.0,
    voxel_size_nm: float = 200.0,
    lod: int = DEFAULT_LOD,
    fix_mesh: bool = False,
) -> float:
    """Return relative contact between two neurons as a dimensionless fraction.

    While :func:`get_contact_area` answers "how much surface is in contact",
    this function answers "how much of the neurons is in contact", normalized
    by their size. Values are fractions between 0 and 1.

    Args:
        body_id_a: neuPrint body ID of the first neuron.
        body_id_b: neuPrint body ID of the second neuron.
        method: Estimation method (see below).
        threshold_nm: Maximum distance between surface points that still
            counts as contact.
        voxel_size_nm: Side length of the voxel grid (unused by the current
            methods, kept for interface symmetry with :func:`get_contact_area`).
        lod: Level of detail of the downloaded meshes (0 = highest detail).
        fix_mesh: If True, clean both meshes before measuring.

    Methods:
        ``"min_frac_adj_verts"`` (default): fraction of vertices of each neuron
        lying within ``threshold_nm`` of the other neuron; the minimum of both
        directions is returned. Makes no mesh-quality assumptions.
        ``"vertex_span_frac"``: contact-patch area (vertex-span
        estimate) divided by the total surface area of each neuron; the
        minimum of the two directions is returned. Assumes locally uniform
        vertex spacing.
        ``"combined_frac_adj_verts"``: fraction of contact vertices over all
        vertices of both neurons combined.
    """
    if method not in _RELATIVE_CONTACT_METHODS:
        raise ValueError(
            f"Unknown method {method!r}; available methods: "
            f"{sorted(_RELATIVE_CONTACT_METHODS)}"
        )
    mesh_dict = _prepare_meshes(_get_meshes([body_id_a, body_id_b], lod), fix_mesh)
    comp = NeuronComp(mesh_dict)
    results = comp.compare_pair_in_memory(
        int(body_id_a),
        int(body_id_b),
        threshold_nm=threshold_nm,
        voxel_size_nm=voxel_size_nm,
        analysis_criteria=_RELATIVE_CONTACT_METHODS[method],
    )
    if method == "vertex_span_frac":
        return float(results["min_area_frac"])
    if method == "min_frac_adj_verts":
        return float(results["min_frac_adj"])
    return float(results["combined_frac_adj"])


def plot_contact(
    body_id_a: int,
    body_id_b: int,
    threshold_nm: float = 50.0,
    lod: int = DEFAULT_LOD,
    fix_mesh: bool = False,
):
    """Return an interactive plotly figure of two neurons and their contact vertices.

    Both neuron meshes are drawn in 3D with the vertices lying within
    ``threshold_nm`` of the other neuron highlighted. The returned
    ``plotly.graph_objects.Figure`` opens with ``.show()``.

    Args:
        body_id_a: neuPrint body ID of the first neuron.
        body_id_b: neuPrint body ID of the second neuron.
        threshold_nm: Maximum distance between surface points that still
            counts as contact.
        lod: Level of detail of the downloaded meshes (0 = highest detail).
        fix_mesh: If True, clean both meshes before measuring and plotting.
    """
    mesh_dict = _prepare_meshes(_get_meshes([body_id_a, body_id_b], lod), fix_mesh)
    comp = NeuronComp(mesh_dict)
    results = comp.compare_pair_in_memory(
        int(body_id_a),
        int(body_id_b),
        threshold_nm=threshold_nm,
        voxel_size_nm=200.0,
        analysis_criteria=["save_adj_vertices"],
    )
    return navis_view.navis_visualize(
        mesh_dict, results, (int(body_id_a), int(body_id_b))
    )


def get_surface_in_roi(
    body_id: int,
    roi_name: str,
    lod: int = DEFAULT_LOD,
    fix_mesh: bool = False,
) -> float:
    """Return the surface area of the part of one neuron inside a named ROI in nm^2.

    ``roi_name`` is any ROI of the dataset, e.g. a medulla layer such as
    ``"ME_R_layer_03"``. The neuron mesh is clipped to the ROI volume and the
    surface area of the clipped part is measured.

    Args:
        body_id: neuPrint body ID of the neuron.
        roi_name: Name of the ROI/layer to clip to.
        lod: Level of detail of the downloaded mesh (0 = highest detail).
        fix_mesh: If True, clean the mesh before clipping and measuring.
    """
    client = _get_client()
    mesh_dict = _prepare_meshes(_get_meshes([body_id], lod), fix_mesh)
    comp = NeuronComp(mesh_dict)
    roi_result = comp.build_roi_hull(roi_name, client=client)
    clipped = comp.clip_neuron_to_roi(mesh_dict[int(body_id)], roi_result)
    return float(clipped.trimesh.area) * comp.base_res**2
