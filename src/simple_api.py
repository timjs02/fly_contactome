"""One-line helpers for the most common fly-contactome queries.

Each function hides the whole pipeline (neuPrint connection, mesh download,
optional repair, and the geometry itself) behind a single call. The shared
neuPrint helper loads ``NEUPRINT_API_KEY`` from the repository-root ``.env``
file or the process environment, then asks direct questions:

    import simple_api
    simple_api.get_total_surface(17299)
    simple_api.get_contact_area(61997, 117461)
    simple_api.get_surface_in_roi(17299, "ME_R_layer_03")
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from navis.core import MeshNeuron
from navis.interfaces.neuprint import Client

from mainprocessing.contact.neuron_comp import NeuronComp
from postprocessing.viz import navis_view
from preprocessing import mesh_repair, neuprint_io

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
        token = neuprint_io.get_neuprint_token()
        _client = Client(NEUPRINT_SERVER, dataset=DATASET, token=token)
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


def _compare_pairs_parallel(
    comp: NeuronComp,
    pairs: list[tuple[int, int]],
    threshold_nm: float,
    voxel_size_nm: float,
    analysis_criteria: list[str],
    max_workers: int | None = None,
) -> list[dict]:
    """Compare neuron pairs in parallel using a shared NeuronComp instance.

    The NeuronComp caches (vertices, KD-trees, AABB bounds) are read-only
    after construction, so they are safe to share across threads. The GIL
    makes dict operations in the lazy _surface_meshes cache atomic; worst
    case is duplicate surface-mesh construction, which is benign.
    """
    if not pairs:
        return []

    def _compare(pair: tuple[int, int]) -> dict:
        body_id_a, body_id_b = pair
        results = comp.compare_pair_in_memory(
            body_id_a,
            body_id_b,
            threshold_nm=threshold_nm,
            voxel_size_nm=voxel_size_nm,
            analysis_criteria=analysis_criteria,
        )
        return {"body_id_a": body_id_a, "body_id_b": body_id_b, **results}

    workers = max_workers or (os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(_compare, pairs))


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


# ----------------------------------------------------------------------
# Batch workflows for larger experiments
# ----------------------------------------------------------------------


def get_contact_area_batch(
    pairs: Sequence[tuple[int, int]],
    method: str = "proximity",
    threshold_nm: float = 30.0,
    voxel_size_nm: float = 200.0,
    lod: int = DEFAULT_LOD,
    fix_mesh: bool = False,
    max_workers: int | None = None,
) -> list[dict]:
    """Compare contact metrics for multiple neuron pairs in parallel.

    Meshes are fetched once for all unique body IDs, then pairs are compared
    concurrently using a shared :class:`NeuronComp` instance.

    Args:
        pairs: Sequence of ``(body_id_a, body_id_b)`` tuples to compare.
        method: Estimation method (see :func:`get_contact_area`).
        threshold_nm: Maximum distance between surface points that counts as
            contact.
        voxel_size_nm: Side length of the voxel grid (for ``"voxel"`` method).
        lod: Level of detail of the downloaded meshes.
        fix_mesh: If True, clean meshes before measuring.
        max_workers: Maximum number of parallel workers (default: CPU count).

    Returns:
        List of dicts, one per pair, with keys ``"body_id_a"``,
        ``"body_id_b"``, and all metrics from the comparison.
    """
    if method not in _CONTACT_METHODS:
        raise ValueError(
            f"Unknown method {method!r}; available methods: "
            f"{sorted(_CONTACT_METHODS)}"
        )
    if not pairs:
        return []
    all_ids = sorted({int(bid) for pair in pairs for bid in pair})
    mesh_dict = _prepare_meshes(_get_meshes(all_ids, lod), fix_mesh)
    comp = NeuronComp(mesh_dict)
    return _compare_pairs_parallel(
        comp,
        [(int(a), int(b)) for a, b in pairs],
        threshold_nm,
        voxel_size_nm,
        _CONTACT_METHODS[method],
        max_workers,
    )


def get_contact_matrix(
    body_ids: Sequence[int],
    method: str = "proximity",
    threshold_nm: float = 30.0,
    voxel_size_nm: float = 200.0,
    lod: int = DEFAULT_LOD,
    fix_mesh: bool = False,
    max_workers: int | None = None,
    batch_size: int = 1000,
) -> list[dict]:
    """Compute contact metrics for all AABB-overlapping pairs within ``body_ids``.

    Uses bounding-box pruning via :meth:`NeuronComp.get_aabb_pair_batches` to
    skip non-overlapping pairs efficiently, then compares surviving pairs in
    parallel.

    Args:
        body_ids: Sequence of neuPrint body IDs to compare pairwise.
        method: Estimation method (see :func:`get_contact_area`).
        threshold_nm: Maximum distance between surface points that counts as
            contact.
        voxel_size_nm: Side length of the voxel grid (for ``"voxel"`` method).
        lod: Level of detail of the downloaded meshes.
        fix_mesh: If True, clean meshes before measuring.
        max_workers: Maximum number of parallel workers (default: CPU count).
        batch_size: Number of pairs to process per AABB-pruning batch.

    Returns:
        List of dicts, one per overlapping pair, with keys ``"body_id_a"``,
        ``"body_id_b"``, and all metrics from the comparison.
    """
    if method not in _CONTACT_METHODS:
        raise ValueError(
            f"Unknown method {method!r}; available methods: "
            f"{sorted(_CONTACT_METHODS)}"
        )
    ids = sorted({int(bid) for bid in body_ids})
    if len(ids) < 2:
        return []
    mesh_dict = _prepare_meshes(_get_meshes(ids, lod), fix_mesh)
    comp = NeuronComp(mesh_dict)
    threshold_native = comp.get_native_units(threshold_nm)
    all_results: list[dict] = []
    for batch in comp.get_aabb_pair_batches(
        ids, threshold_native=threshold_native, batch_size=batch_size
    ):
        results = _compare_pairs_parallel(
            comp,
            batch,
            threshold_nm,
            voxel_size_nm,
            _CONTACT_METHODS[method],
            max_workers,
        )
        all_results.extend(results)
    return all_results


def run_threshold_sweep(
    body_ids: Sequence[int],
    thresholds_nm: Sequence[float],
    method: str = "proximity",
    voxel_size_nm: float = 200.0,
    lod: int = DEFAULT_LOD,
    fix_mesh: bool = False,
    max_workers: int | None = None,
    batch_size: int = 1000,
) -> list[dict]:
    """Run contact analysis across multiple thresholds for all pairs in ``body_ids``.

    Meshes are fetched once, then for each threshold the AABB-overlapping
    pairs are compared in parallel.

    Args:
        body_ids: Sequence of neuPrint body IDs to compare pairwise.
        thresholds_nm: Sequence of contact distance thresholds in nanometers.
        method: Estimation method (see :func:`get_contact_area`).
        voxel_size_nm: Side length of the voxel grid (for ``"voxel"`` method).
        lod: Level of detail of the downloaded meshes.
        fix_mesh: If True, clean meshes before measuring.
        max_workers: Maximum number of parallel workers (default: CPU count).
        batch_size: Number of pairs to process per AABB-pruning batch.

    Returns:
        List of dicts, one per ``(threshold, pair)`` combination, with keys
        ``"threshold_nm"``, ``"body_id_a"``, ``"body_id_b"``, and all metrics.
    """
    if method not in _CONTACT_METHODS:
        raise ValueError(
            f"Unknown method {method!r}; available methods: "
            f"{sorted(_CONTACT_METHODS)}"
        )
    ids = sorted({int(bid) for bid in body_ids})
    if len(ids) < 2 or not thresholds_nm:
        return []
    mesh_dict = _prepare_meshes(_get_meshes(ids, lod), fix_mesh)
    comp = NeuronComp(mesh_dict)
    all_results: list[dict] = []
    for threshold_nm in thresholds_nm:
        threshold_native = comp.get_native_units(threshold_nm)
        for batch in comp.get_aabb_pair_batches(
            ids, threshold_native=threshold_native, batch_size=batch_size
        ):
            results = _compare_pairs_parallel(
                comp,
                batch,
                threshold_nm,
                voxel_size_nm,
                _CONTACT_METHODS[method],
                max_workers,
            )
            for r in results:
                r["threshold_nm"] = threshold_nm
            all_results.extend(results)
    return all_results


def get_total_surface_batch(
    body_ids: Sequence[int],
    method: str = "mesh",
    lod: int = DEFAULT_LOD,
    fix_mesh: bool = False,
    max_workers: int | None = None,
) -> dict[int, float]:
    """Return total surface area for multiple neurons in parallel.

    Args:
        body_ids: Sequence of neuPrint body IDs.
        method: Estimation method. Currently only ``"mesh"`` is implemented.
        lod: Level of detail of the downloaded meshes.
        fix_mesh: If True, clean meshes before measuring.
        max_workers: Maximum number of parallel workers (default: CPU count).

    Returns:
        Dict mapping body_id to surface area in nm^2.
    """
    if method != "mesh":
        raise ValueError(f"Unknown method {method!r}; available methods: 'mesh'")
    ids = [int(bid) for bid in body_ids]
    if not ids:
        return {}
    mesh_dict = _prepare_meshes(_get_meshes(ids, lod), fix_mesh)
    comp = NeuronComp(mesh_dict)

    def _surface(bid: int) -> tuple[int, float]:
        return bid, comp.get_mesh_surface_area_nm2(bid)

    workers = max_workers or (os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return dict(executor.map(_surface, ids))
