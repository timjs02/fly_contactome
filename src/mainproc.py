from typing import Any, Optional, TypeVar
import logging
from pathlib import Path
from collections.abc import Callable, Iterable, Iterator, Sequence, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import chain, combinations, product
from os import cpu_count
import navis.interfaces.neuprint as neu
from navis.interfaces.neuprint import Client, fetch_mesh_neuron
from time import perf_counter

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from sklearn.neighbors import KernelDensity
from neuprint import fetch_synapses

import matplotlib.pyplot as plt

from scipy.spatial import KDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.interpolate import splprep, splev
from sklearn.cluster import DBSCAN
from sklearn.neighbors import KernelDensity
import math

import navis
from navis import NeuronList, MeshNeuron, TreeNeuron
import trimesh

import preproc
import postproc
from preproc import RunConfig

logging.basicConfig(level=logging.INFO)

_ParallelItem = TypeVar("_ParallelItem")
_ParallelResult = TypeVar("_ParallelResult")
_PROJECTION_CHUNK_SIZE = 8192
# Canonical AMISE bandwidth conversion factors relative to a standard Gaussian kernel:
# scale = (R(K) / mu_2(K)^2)^(1/5) / (4 * pi)^(-1/10)
_KERNEL_CANONICAL_SCALES: dict[str, float] = {
    "gaussian": 1.0,
    "epanechnikov": (60.0 * np.pi) ** 0.1,  # ~2.2138
    "tophat": (9.0 * np.pi) ** 0.1,         # ~1.3958 (uniform kernel)
    "triangular": (24.0 * np.pi) ** 0.1,    # ~1.5403
    "cosine": ((np.pi ** 5) / (16.0 * ((np.pi ** 2 - 8.0) ** 2))) ** 0.1 / ((4.0 * np.pi) ** -0.1),
}

ColumnKey = tuple[int, int, str]
SplineMap = Mapping[ColumnKey, np.ndarray]
MeshMap = Mapping[int, MeshNeuron]


@dataclass(frozen=True)
class VerticalBushBoundary:
    """Main-mode spline interval containing a requested fraction of vertices."""

    mode_s_nm: float
    lower_s_nm: float
    upper_s_nm: float
    mode_xyz_native: np.ndarray
    lower_xyz_native: np.ndarray
    upper_xyz_native: np.ndarray
    percentile: float

@dataclass(frozen=True)
class SplinePlaneFrame:
    """Origin and orthonormal axes for a plane normal to a spline tangent."""

    origin_xyz: np.ndarray
    tangent_xyz: np.ndarray
    axis_u_xyz: np.ndarray
    axis_v_xyz: np.ndarray
    origin_s_nm: float

@dataclass(frozen=True)
class HorizontalBushBoundary:
    """DBSCAN-selected source vertices and their local plane coordinates."""

    selected_vertex_indices: np.ndarray
    selected_points_uv_nm: np.ndarray
    labels: np.ndarray
    selected_label: int

@dataclass(frozen=True)
class BushMeshResult:
    """Cropped mesh and its source-index mapping and retention diagnostics."""

    mesh: MeshNeuron
    source_vertex_indices: np.ndarray
    source_face_indices: np.ndarray
    discarded_vertex_count: int

@dataclass(frozen=True)
class AliasingResult:
    """Neighbor-pair alias scores, all-pairs scores, and neighbor summaries."""

    neighbor_scores: pd.DataFrame
    all_pairs_matrix: pd.DataFrame
    per_column_summary: pd.DataFrame


def get_native_units(real_units: float) -> float:
        """Convert a nanometer value to the dataset-native units.

        Args:
            real_units: A distance in nanometers.

        Returns:
            The distance divided by ``8nm``, in native coordinate units.

        Raises:
            TypeError: If ``real_units`` is not numeric.
        """
        return real_units / 8

def pca_tangential_cutoff(
    vertices: np.ndarray,
    faces: np.ndarray,
    seed_mask: np.ndarray | None = None,
    normal_half_thickness: float | None = None,
    tangential_radius: float | None = None,
    center: np.ndarray | None = None,
):
    """Filter a surface mesh toward a tangential bushy arbor using PCA + spatial cutoff.

    Parameters
    ----------
    vertices : (N, 3) float array
        Mesh vertex coordinates.
    faces : (M, 3) int array
        Mesh triangle vertex indices.
    seed_mask : (N,) bool array, optional
        Subset of vertices used to fit PCA & define the center (e.g., a rough
        initial guess of the bushy arbor). Defaults to all vertices.
    normal_half_thickness : float, optional
        Max allowed |coord along smallest-variance (normal) PC| from center.
        If None, defaults to 1.5 * std along that axis.
    tangential_radius : float, optional
        Max allowed radial distance in the top-2 PC (tangential) plane from center.
        If None, no radial cutoff is applied.
    center : (3,) float array, optional
        Reference origin for the cutoff. Defaults to mean of seed/fit vertices.
    """
    verts = np.asarray(vertices, dtype=float)
    tris = np.asarray(faces, dtype=int)

    fit_verts = verts if seed_mask is None else verts[np.asarray(seed_mask, dtype=bool)]
    if len(fit_verts) < 3:
        raise ValueError("Need at least 3 vertices to compute 3D PCA.")

    origin = np.mean(fit_verts, axis=0) if center is None else np.asarray(center, dtype=float)

    # 1. PCA via SVD on centered fit vertices
    centered_fit = fit_verts - origin
    _, _, vt = np.linalg.svd(centered_fit, full_matrices=False)
    # vt rows are principal axes ordered from largest to smallest variance:
    # pc1, pc2 ~ tangential plane of a bushy sheet; pc3 ~ normal / thickness axis
    axes = vt  # shape (3, 3)

    # 2. Project all mesh vertices into PCA coordinates relative to `origin`
    proj = (verts - origin) @ axes.T  # shape (N, 3): [u, v, w]
    u, v, w = proj[:, 0], proj[:, 1], proj[:, 2]

    # 3. Spatial cutoff in PCA space
    if normal_half_thickness is None:
        w_fit = (fit_verts - origin) @ axes[2]
        normal_half_thickness = 1.5 * np.std(w_fit)

    keep_vert = np.abs(w) <= normal_half_thickness

    if tangential_radius is not None:
        r_tangential = np.hypot(u, v)
        keep_vert &= r_tangential <= tangential_radius

    # 4. Keep only faces whose 3 vertices are all retained, then compact indices
    keep_face = keep_vert[tris].all(axis=1)
    kept_faces = tris[keep_face]

    used_vert_idx = np.unique(kept_faces) if len(kept_faces) > 0 else np.array([], dtype=int)
    remap = np.full(len(verts), -1, dtype=int)
    remap[used_vert_idx] = np.arange(len(used_vert_idx))

    clean_verts = verts[used_vert_idx]
    clean_faces = remap[kept_faces]

    info = {
        "origin": origin,
        "axes": axes,          # axes[0], axes[1] = tangential; axes[2] = normal
        "proj": proj,
        "keep_vert_mask": keep_vert,
        "keep_face_mask": keep_face,
    }
    return clean_verts, clean_faces, info


def dm4_bush_pipeline(
    bid: int = 16333,
    label: str = "Dm4",
    client: Client | None = None,
    df_pins: pd.DataFrame | None = None,
    proj_root: Path | None = None,
    thresholds: tuple[int, ...] = (25, 50, 75, 100),
    voxelside: tuple[int, ...] = (200,),
    analysis_criteria: list[str] | None = None,
    lod: int = 1,
    entry_buffer_native: float = 600.0,
    synapse_snap_tol_native: float = 50.0,
    padding_nm: float = 2000.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the Dm4 bushy-arbor mesh cleaning, spline filtering, and vertex projection pipeline.

    Returns a dictionary containing intermediate and final pipeline artifacts:
        - run_config: RunConfig instance
        - mesh_dict: dict mapping body_id -> cleaned MeshNeuron
        - clean_mesh: cleaned MeshNeuron for `bid`
        - strip_diagnostics: diagnostics returned by `strip_soma_and_cbf_geodesic`
        - raw_syn: full synapse DataFrame for `bid`
        - bushy_syn: filtered synapse DataFrame (excluding cell-body-fiber and axon)
        - filtered_pins: ColumnPins restricted to the neuron's synapse columns
        - spline_dict: mapping of ColumnKeys to spline point arrays
        - bush_analysis: initialized `bushesamongtrees` analyzer
        - selected_splines: splines within `padding_nm` of the neuron bounds
        - projections: dict of vertex projections onto `selected_splines`
    """
    if proj_root is None:
        cwd = Path.cwd().resolve()
        if cwd.name != "src":
            raise RuntimeError(f"Expected working directory to be 'src', got: {cwd}")
        proj_root = cwd.parent

    token_path = proj_root / "token.txt"
    results_path = proj_root / "data/results"

    if client is None:
        client = preproc.get_neuprint_client(tok_path=str(token_path))

    if analysis_criteria is None:
        analysis_criteria = [
            "min_frac_adj_verts",
            "min_vertex_span_area_frac",
            "save_adj_vertices",
        ]

    outdir = postproc._timestamped_path(results_path / "dm4_other_splinal")
    run_cfg = RunConfig(
        thresholds,
        voxelside,
        output_dir=outdir,
        analysis_criteria=analysis_criteria,
    )

    # 1. Fetch Medulla ColumnPins (if not pre-supplied)
    if df_pins is None:
        df_pins = preproc.fetch_medulla_column_pins(client)
        if verbose:
            print(f"Fetched {len(df_pins)} column pins")
    else:
        df_pins = df_pins.copy()

    # 2. Fetch neuron mesh (voxel-scaled)
    lbl_bid: dict[str, list[int]] = {label: [bid]}
    type_nl: dict[str, NeuronList] = {
        lbl: preproc.fetch_mesh_via_neuprint(client, bidlist, lod=lod)
        for lbl, bidlist in lbl_bid.items()
    }
    mesh_dict: dict[int, MeshNeuron] = {
        n.id: n
        for t in type_nl
        for n in type_nl[t].neurons
        if n
    }
    if bid not in mesh_dict:
        raise RuntimeError(f"Failed to fetch mesh for body ID {bid}.")

    # 3. Fetch synapses safely
    try:
        if verbose:
            print("Fetching synapses via Cypher...")
        synapse_query = f"""
        MATCH (n:Segment {{bodyId: {bid}}})-[:Contains]->(s:Synapse)
        RETURN
            id(s) AS connector_id,
            s.location.x AS x,
            s.location.y AS y,
            s.location.z AS z,
            s.type AS type,
            s.compartment AS compartment,
            s.olHex1 AS olHex1,
            s.olHex2 AS olHex2,
            CASE
                WHEN s.`ME(R)` THEN 'ME(R)'
                WHEN s.`ME(L)` THEN 'ME(L)'
                ELSE ''
            END AS roi
        """
        raw_syn = client.fetch_custom(synapse_query)
        if raw_syn.empty:
            raise RuntimeError(f"NeuPrint returned no synapses for body ID {bid}.")
    except Exception as e:
        if verbose:
            print(f"Cypher fetch failed ({e}); falling back to neuprint.fetch_synapses...")
        raw_syn = fetch_synapses(bid, client=client)
        if raw_syn.empty:
            raise RuntimeError(f"NeuPrint returned no synapses for body ID {bid}.")

    if "connector_id" not in raw_syn.columns or raw_syn["connector_id"].isnull().any():
        raw_syn["connector_id"] = np.arange(len(raw_syn))

    raw_syn["hemi"] = "L"
    if "roi" in raw_syn.columns:
        raw_syn.loc[raw_syn["roi"].str.contains("(R)", regex=False, na=False), "hemi"] = "R"

    # 4. Strip soma and cell-body fiber from mesh
    clean_dm4, diag = strip_soma_and_cbf_geodesic(
        mesh_dict[bid],
        raw_syn,
        keep_compartments=("dendrite", "axon"),
        cut_compartments=("cell-body-fiber", "soma"),
        entry_buffer_native=entry_buffer_native,
        synapse_snap_tol_native=synapse_snap_tol_native,
    )
    mesh_dict[bid] = clean_dm4

    # 5. Filter synapses and retain matching column pins
    excluded_compartments = ["cell-body-fiber", "axon"]
    bushy_syn = raw_syn[~raw_syn["compartment"].isin(excluded_compartments)].copy()
    bushy_syn.rename(columns={"olHex1": "hex1", "olHex2": "hex2"}, inplace=True)

    synapse_columns = (
        bushy_syn[["hex1", "hex2", "hemi"]]
        .dropna(subset=["hex1", "hex2"])
        .drop_duplicates()
    )
    filtered_pins = df_pins.merge(
        synapse_columns,
        on=["hex1", "hex2", "hemi"],
        how="inner",
    )

    # 6. Build splines and project mesh vertices
    spline_dict = build_splines(filtered_pins)
    bush_analysis = bushesamongtrees(
        mesh_map=mesh_dict,
        spline_map=spline_dict,
    )
    if verbose:
        print(
            f"Loaded {len(bush_analysis.mesh_map)} mesh(es) and "
            f"{len(bush_analysis.spline_map)} spline(s)"
        )

    t0 = perf_counter()
    sel_spl = bush_analysis.select_splines_in_neuron_bounds(
        body_id=bid,
        padding_nm=padding_nm,
    )
    if verbose:
        print(
            f"Found {len(sel_spl)} splines in neuron bounds for bodyid {bid} "
            f"in {perf_counter() - t0:.3f} s"
        )

    t0 = perf_counter()
    projections = dict(
        bush_analysis.iter_project_on_splines(
            body_id=bid,
            splines_dict=sel_spl,
        )
    )
    if verbose:
        print(
            f"{len(projections)} projections done for bodyid {bid} "
            f"in {perf_counter() - t0:.3f} s"
        )

    return {
        "run_config": run_cfg,
        "mesh_dict": mesh_dict,
        "clean_mesh": clean_dm4,
        "strip_diagnostics": diag,
        "raw_syn": raw_syn,
        "bushy_syn": bushy_syn,
        "filtered_pins": filtered_pins,
        "spline_dict": spline_dict,
        "bush_analysis": bush_analysis,
        "selected_splines": sel_spl,
        "projections": projections,
    }



def build_splines(df_pins: pd.DataFrame):
    """Build splines from neuprint column pin query result dataframe.

    Args:
        pin_dataframe (pd.DataFrame): DataFrame containing the column pin data

    Returns:
        _type_: _description_
    """
    # Build piecewise linear (k=1) splines for ALL columns to define the global grid
    spline_dict: dict[ColumnKey, np.ndarray] = {}
    single_pin_cols = []

    for (hex1, hex2, hemi), group in df_pins.groupby(['hex1', 'hex2', 'hemi']):
        pts = group.sort_values('depth')[['x', 'y', 'z']].values
        if len(pts) >= 2:
            # k=1 ensures strict linear dot-to-dot connection (no smoothing)
            tck, _ = splprep(pts.T, s=0, k=1)
            u_fine = np.linspace(0, 1, 1000)
            spline_dict[(int(hex1), int(hex2), str(hemi))] = np.array(splev(u_fine, tck)).T
        elif len(pts) == 1:
            single_pin_cols.append(((int(hex1), int(hex2), str(hemi)), pts[0]))
    
    assert spline_dict
    
    # 2. Extrude 1-pin columns based on the multi-pin neighborhood
    if single_pin_cols and spline_dict:
        all_spline_pts = []
        spline_keys = []
        for k, pts in spline_dict.items():
            all_spline_pts.extend(pts)
            spline_keys.extend([k] * len(pts))
            
        ref_tree = KDTree(all_spline_pts)

        for (hex1, hex2, hemi), pt in single_pin_cols:
            _, idx = ref_tree.query(pt)
            nearest_col_key = spline_keys[idx]
            neighbor_pts = spline_dict[nearest_col_key]

            axis_vec = neighbor_pts[-1] - neighbor_pts[0]
            half_span = np.linalg.norm(axis_vec) / 2.0
            unit_axis = axis_vec / np.linalg.norm(axis_vec)

            t = np.linspace(-half_span, half_span, 1000)[:, None]
            spline_dict[(hex1, hex2, hemi)] = pt + t * unit_axis
            
    print(f"{len(spline_dict)} column pin arrays")
    print(f"Single pin arrays {single_pin_cols}")
    return spline_dict

def strip_soma_and_cbf_geodesic(
    neuron: MeshNeuron,
    synapses: pd.DataFrame,
    *,
    keep_compartments: tuple[str, ...] = ("dendrite",),
    cut_compartments: tuple[str, ...] = ("cell-body-fiber", "soma", "axon"),
    min_cut_seed_dist_native: float = 250.0,  # ~2000 nm at 8 nm/voxel
    entry_buffer_native: float = 25.0,        # ~200 nm before first dendrite synapse
    synapse_snap_tol_native: float = 25.0,    # ~200 nm tolerance to rescue disconnected arbor islands
    verbose: bool = True,
) -> tuple[MeshNeuron, dict[str, object]]:
    """Remove soma and cell-body fiber while preserving disconnected dendritic islands.

    1. Finds the soma/CBF root furthest along the stalk from the dendritic arbor.
    2. Cuts across the stalk right before the first dendritic synapses appear.
    3. Splits into connected components and retains EVERY component that either
       contains dendritic synapses or is NOT the severed soma/CBF stalk—rescuing
       pinched-off dendritic fragments in sparsely connected columns.
    """
    verts = np.asarray(neuron.vertices, dtype=float)
    faces = np.asarray(neuron.faces, dtype=np.intp)
    n_verts = len(verts)

    if n_verts == 0 or len(faces) == 0:
        raise ValueError("Input MeshNeuron has empty vertices or faces.")

    required_cols = {"x", "y", "z", "compartment"}
    missing = required_cols - set(synapses.columns)
    if missing:
        raise ValueError(f"synapses DataFrame missing required columns: {sorted(missing)}")

    # 1. Extract dendrite synapses & snap to mesh
    keep_syn = (
        synapses[synapses["compartment"].isin(keep_compartments)][["x", "y", "z"]]
        .dropna()
        .to_numpy(dtype=float)
    )
    if len(keep_syn) == 0:
        raise ValueError(f"No synapses found in keep_compartments={keep_compartments}")

    mesh_tree = KDTree(verts)
    _, keep_seed_verts = mesh_tree.query(keep_syn, workers=-1)
    keep_seed_verts = np.unique(keep_seed_verts)

    # 2. Build undirected edge-length graph
    tm = neuron.trimesh
    edges = tm.edges_unique
    edge_lengths = tm.edges_unique_length
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    weights = np.concatenate([edge_lengths, edge_lengths])
    adj = csr_matrix((weights, (rows, cols)), shape=(n_verts, n_verts))

    # 3. Geodesic distance from dendritic synapses (inf for disconnected islands!)
    dist_from_arbor = dijkstra(
        csgraph=adj, directed=False, indices=keep_seed_verts, min_only=True
    )

    # 4. Find the soma/CBF root vertex on the connected main stalk
    cut_syn = (
        synapses[synapses["compartment"].isin(cut_compartments)][["x", "y", "z"]]
        .dropna()
        .to_numpy(dtype=float)
    )
    soma_root_vert: int | None = None
    if len(cut_syn) > 0:
        _, cut_seed_verts = mesh_tree.query(cut_syn, workers=-1)
        cut_seed_verts = np.unique(cut_seed_verts)
        far_cut_verts = cut_seed_verts[
            np.isfinite(dist_from_arbor[cut_seed_verts])
            & (dist_from_arbor[cut_seed_verts] >= min_cut_seed_dist_native)
        ]
        if len(far_cut_verts) > 0:
            soma_root_vert = int(far_cut_verts[np.argmax(dist_from_arbor[far_cut_verts])])

    if soma_root_vert is None:
        finite_mask = np.isfinite(dist_from_arbor)
        soma_root_vert = int(np.flatnonzero(finite_mask)[np.argmax(dist_from_arbor[finite_mask])])

    # 5. Geodesic distance from soma root; cut right before dendritic synapses begin
    dist_from_soma = dijkstra(
        csgraph=adj, directed=False, indices=soma_root_vert, min_only=True
    )
    connected_keep_seeds = keep_seed_verts[np.isfinite(dist_from_soma[keep_seed_verts])]
    if len(connected_keep_seeds) == 0:
        raise RuntimeError("Soma root is disconnected from all dendrite synapses.")

    # Cut right at the entry to the arbor (minimum geodesic distance to any dendrite synapse minus small buffer)
    arbor_entry_dist = float(np.min(dist_from_soma[connected_keep_seeds]))
    cut_dist = max(0.0, arbor_entry_dist - entry_buffer_native)

    # Keep everything past the cut AND any disconnected islands (~isfinite)
    keep_vert_mask = ~np.isfinite(dist_from_soma) | (dist_from_soma > cut_dist)

    # 6. Subset faces & filter connected components:
    # Keep ALL components that contain dendritic synapses (rescues pinched-off arbor fragments!)
    keep_face_mask = keep_vert_mask[faces].all(axis=1)
    if not np.any(keep_face_mask):
        raise RuntimeError("Cut removed all faces; check arbor_entry_dist / cut_dist.")

    kept_faces = faces[keep_face_mask]
    source_vert_idx = np.unique(kept_faces)
    remap = np.full(n_verts, -1, dtype=np.intp)
    remap[source_vert_idx] = np.arange(len(source_vert_idx))

    sub_verts = verts[source_vert_idx]
    sub_faces = remap[kept_faces]

    sub_tm = trimesh.Trimesh(vertices=sub_verts, faces=sub_faces, process=False)
    components = sub_tm.split(only_watertight=False)

    if len(components) > 1:
        kept_components = []
        for comp in components:
            # Check if this mesh component has at least 1 dendritic synapse nearby
            dists, _ = KDTree(comp.vertices).query(keep_syn)
            if np.any(dists <= synapse_snap_tol_native):
                kept_components.append(comp)

        if not kept_components:
            kept_components = [max(components, key=lambda m: len(m.vertices))]

        merged_tm = trimesh.util.concatenate(kept_components)
        _, comp_map = KDTree(sub_verts).query(merged_tm.vertices)
        source_vert_idx = source_vert_idx[comp_map]
        sub_verts = np.asarray(merged_tm.vertices)
        sub_faces = np.asarray(merged_tm.faces)

    cropped_neuron = navis.MeshNeuron(
        (sub_verts, sub_faces.astype(np.int32)),
        id=neuron.id,
        name=f"{neuron.name or neuron.id}_arbor",
        units=neuron.units,
        process=False,
    )

    initial_vertex_count = int(n_verts)
    clean_vertex_count = int(len(cropped_neuron.vertices))
    dropped_vertex_count = initial_vertex_count - clean_vertex_count
    retained_vertex_fraction = clean_vertex_count / initial_vertex_count

    if verbose:
        print(
            f"Retained {clean_vertex_count:,} / {initial_vertex_count:,} vertices "
            f"({retained_vertex_fraction:.4%}); dropped {dropped_vertex_count:,} vertices "
            f"(cut at {cut_dist:.1f} native units from soma root; "
            f"kept {len(kept_components) if len(components) > 1 else 1}/{len(components)} components)."
        )

    diagnostics: dict[str, object] = {
        "keep_vert_mask": keep_vert_mask,
        "source_vertex_indices": source_vert_idx,
        "soma_root_vert": soma_root_vert,
        "cut_dist_native": cut_dist,
        "arbor_entry_dist_native": arbor_entry_dist,
        "initial_vertex_count": initial_vertex_count,
        "clean_vertex_count": clean_vertex_count,
        "dropped_vertex_count": dropped_vertex_count,
        "retained_vertex_fraction": retained_vertex_fraction,
    }
    return cropped_neuron, diagnostics


class bushesamongtrees:
    """
    Analyze bush regions relative to column splines.

    Vertex projections retain source mesh indices and report spline arclength
    and radial distance in nm. Histogram modes define spline-plane origins;
    the smallest interval around a mode containing the requested vertex-mass
    percentile defines vertical bounds. Plane projections support histogram
    and optional Gaussian KDE plots. DBSCAN selects the horizontal cluster
    nearest the spline origin. Neighbor aliasing uses normalized histogram
    intersection, and mesh extraction retains only faces whose vertices all
    satisfy the selected horizontal and vertical bounds.
    """
    
    def __init__(self, mesh_map: MeshMap, spline_map: SplineMap) -> None:
        """Store loaded meshes by body ID and splines by column key."""
        if not isinstance(mesh_map, Mapping):
            raise TypeError("mesh_map must be a mapping of body IDs to meshes")
        if not isinstance(spline_map, Mapping):
            raise TypeError("spline_map must be a mapping of column keys to splines")

        self.mesh_map: dict[int, MeshNeuron] = dict(mesh_map)
        self.spline_map: SplineMap = dict(
            spline_map
        )
        #self.local_splines: Mapping[tuple[object, object, str], np.ndarray] = {}

    @staticmethod
    def parallel_map(
        function: Callable[[_ParallelItem], _ParallelResult],
        items: Iterable[_ParallelItem],
        max_workers: int | None = None,
    ) -> list[_ParallelResult]:
        """Apply ``function`` to each item concurrently, preserving input order.

        By default, the thread count is based on the number of available CPU
        cores. Exceptions raised by ``function`` are propagated to the caller.
        """
        if max_workers is not None and (
            isinstance(max_workers, bool)
            or not isinstance(max_workers, int)
            or max_workers <= 0
        ):
            raise ValueError("max_workers must be a positive integer or None")

        worker_count = max_workers if max_workers is not None else (cpu_count() or 1)
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            return list(executor.map(function, items))

    def select_splines_in_neuron_bounds(
        self,
        body_id,
        *,
        padding_nm: float = 2000.0,
        voxel_size_nm: float = 8.0,
    ) -> list[ColumnKey]:
        """Return splines with sampled points near a mesh vertex.

        A spline is selected when any sampled point is within ``padding_nm``
        of any mesh vertex. Distances use native coordinates, so the padding
        is converted from nanometres using ``voxel_size_nm``. The threshold is
        inclusive; zero padding selects exact point coincidences only.
        """
        if not math.isfinite(padding_nm) or padding_nm < 0:
            raise ValueError("padding_nm must be a finite non-negative number")
        if not math.isfinite(voxel_size_nm) or voxel_size_nm <= 0:
            raise ValueError("voxel_size_nm must be a finite positive number")
        
        vertices = np.asarray(self.mesh_map[body_id].vertices, dtype=float)
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or len(vertices) == 0
            or not np.isfinite(vertices).all()
        ):
            raise ValueError("neuron.vertices must be a finite, non-empty (N, 3) array")

        padding_native = padding_nm / voxel_size_nm
        vertex_tree = KDTree(vertices)
        selected: list[ColumnKey] = []

        for key, spline in self.spline_map.items():
            points = np.asarray(spline, dtype=float)
            if (
                points.ndim != 2
                or points.shape[1] != 3
                or len(points) < 2
                or not np.isfinite(points).all()
            ):
                raise ValueError(
                    f"Spline {key!r} must be a finite array with shape (N, 3), N >= 2"
                )

            nearest_distances, _ = vertex_tree.query(points, distance_upper_bound=padding_native+0.1, workers=-1)
            if np.any(nearest_distances <= padding_native):
                selected.append(key)
        return selected

    def iter_project_on_splines(
        self,
        body_id: int,
        splines_dict: Iterable[ColumnKey],
        *,
        voxel_size_nm: float = 8.0,
    ) -> Iterator[tuple[ColumnKey, pd.DataFrame]]:
        """Yield each nearby spline's vertex projection for one mesh on demand."""
        if body_id not in self.mesh_map:
            raise KeyError(f"No mesh loaded for body ID {body_id}")

        for column_key in splines_dict:
            yield column_key, self.snap_vertices_to_spline(
                column_key,
                body_id=body_id,
                voxel_size_nm=voxel_size_nm,
            )

    def snap_vertices_to_spline(
        self,
        col_key: ColumnKey,
        body_id: int,
        voxel_size_nm: float = 8,
    ) -> pd.DataFrame:
        """Project every mesh vertex to the closest point on a spline polyline.

        Returns one row per source vertex, including its original index,
        projected point, cumulative spline position, and radial distance. XYZ
        columns remain in native coordinate units; distances and arclength are
        reported in nanometres. Candidate searches and projections are batched
        to bound temporary memory usage.
        """
        spline_points = np.asarray(self.spline_map[col_key], dtype=float)
        neuron = self.mesh_map[body_id]
        vertices = np.asarray(neuron.vertices, dtype=float)
        
        # validation
        if not math.isfinite(voxel_size_nm) or voxel_size_nm <= 0:
            raise ValueError("voxel_size_nm must be a finite positive number")
        if (
            spline_points.ndim != 2
            or spline_points.shape[1] != 3
            or len(spline_points) < 2
            or not np.isfinite(spline_points).all()
        ):
            raise ValueError("spline_points must be a finite array with shape (N, 3), N >= 2")
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or len(vertices) == 0
            or not np.isfinite(vertices).all()
        ):
            raise ValueError("neuron.vertices must be a finite, non-empty (N, 3) array")

        # get segment info
        segment_vectors = spline_points[1:] - spline_points[:-1]
        segment_lengths = np.linalg.norm(segment_vectors, axis=1)
        nonzero_segments = segment_lengths > 0
        if not nonzero_segments.any():
            raise ValueError("spline_points must span at least one nonzero segment")

        # get nonzero & noninfinite segment info 
        original_segment_indices = np.flatnonzero(nonzero_segments)
        segment_vectors = segment_vectors[nonzero_segments]
        segment_lengths = segment_lengths[nonzero_segments]
        segment_starts = spline_points[original_segment_indices]
        segment_length_squared = np.square(segment_lengths)
        cumulative_lengths_nm = np.concatenate(
            ([0.0], np.cumsum(np.linalg.norm(np.diff(spline_points, axis=0), axis=1)))
        ) * voxel_size_nm

        vertex_tree = KDTree(spline_points)
        
        # Get nearest spline vertex distance from each vertice as upper bound on the true distance
        nearest_vertex_distances, _ = vertex_tree.query(vertices, workers=-1)
        
        # Searching segment midpoints within upper bound plus half the longest
        # segment is guaranteed to include the closest segment.
        segment_midpoints = segment_starts + segment_vectors / 2.0
        segment_tree = KDTree(segment_midpoints)
        search_radii = nearest_vertex_distances + segment_lengths.max() / 2.0

        nearest_points = np.empty_like(vertices)
        radial_distances = np.empty(len(vertices), dtype=float)
        nearest_segment_indices = np.empty(len(vertices), dtype=np.intp)
        fractions = np.empty(len(vertices), dtype=float)

        for chunk_start in range(0, len(vertices), _PROJECTION_CHUNK_SIZE):
            chunk_stop = min(chunk_start + _PROJECTION_CHUNK_SIZE, len(vertices))
            chunk_vertices = vertices[chunk_start:chunk_stop]
            candidate_lists = segment_tree.query_ball_point(
                chunk_vertices,
                search_radii[chunk_start:chunk_stop],
                workers=1,
                return_sorted=False,
            )
            candidate_counts = np.fromiter(
                map(len, candidate_lists),
                dtype=np.intp,
                count=len(chunk_vertices),
            )
            missing_candidates = np.flatnonzero(candidate_counts == 0)
            if len(missing_candidates):
                vertex_index = chunk_start + int(missing_candidates[0])
                # The upper-bound argument guarantees at least one candidate.
                raise RuntimeError(
                    f"No spline segment candidates found for mesh vertex {vertex_index}"
                )

            candidate_indices = np.fromiter(
                chain.from_iterable(candidate_lists),
                dtype=np.intp,
                count=int(candidate_counts.sum()),
            )
            candidate_vertex_indices = np.repeat(
                np.arange(len(chunk_vertices), dtype=np.intp),
                candidate_counts,
            )
            candidate_vectors = segment_vectors[candidate_indices]
            # Offset from each candidate segment start to its mesh vertex.
            offsets = (
                chunk_vertices[candidate_vertex_indices]
                - segment_starts[candidate_indices]
            )
            # Project the offset onto each segment to obtain a fraction t.
            # t = dot(vertex - start, segment_vector) / dot(vector, vector)
            # Clipping to [0, 1] restricts the point to the finite segment:
            # 0 is the start, 0.5 is the midpoint, and 1 is the end.
            candidate_fractions = np.clip(
                np.einsum("ij,ij->i", offsets, candidate_vectors)
                / segment_length_squared[candidate_indices],
                0.0,
                1.0,
            )
            # Convert each fraction t into the projected 3D point:
            # point = segment_start + t * segment_vector.
            candidate_points = (
                segment_starts[candidate_indices]
                + candidate_fractions[:, None] * candidate_vectors
            )
            candidate_distances = np.linalg.norm(
                candidate_points - chunk_vertices[candidate_vertex_indices],
                axis=1,
            )
            nearest_distances = np.minimum.reduceat(
                candidate_distances,
                np.concatenate(([0], np.cumsum(candidate_counts[:-1]))),
            )
            is_nearest = candidate_distances == np.repeat(
                nearest_distances,
                candidate_counts,
            )
            best_candidate_positions = np.full(
                len(chunk_vertices),
                len(candidate_indices),
                dtype=np.intp,
            )
            np.minimum.at(
                best_candidate_positions,
                candidate_vertex_indices[is_nearest],
                np.flatnonzero(is_nearest),
            )

            nearest_points[chunk_start:chunk_stop] = candidate_points[
                best_candidate_positions
            ]
            radial_distances[chunk_start:chunk_stop] = (
                candidate_distances[best_candidate_positions] * voxel_size_nm
            )
            nearest_segment_indices[chunk_start:chunk_stop] = original_segment_indices[
                candidate_indices[best_candidate_positions]
            ]
            fractions[chunk_start:chunk_stop] = candidate_fractions[
                best_candidate_positions
            ]

        arclength_nm = (
            cumulative_lengths_nm[nearest_segment_indices]
            + fractions * segment_lengths[
                np.searchsorted(original_segment_indices, nearest_segment_indices)
            ] * voxel_size_nm
        )
        return pd.DataFrame(
            {
                "vertex_index": np.arange(len(vertices), dtype=np.intp),
                "x_native": vertices[:, 0],
                "y_native": vertices[:, 1],
                "z_native": vertices[:, 2],
                "segment_index": nearest_segment_indices,
                "segment_fraction": fractions,
                "arclength_nm": arclength_nm,
                "projected_x_native": nearest_points[:, 0],
                "projected_y_native": nearest_points[:, 1],
                "projected_z_native": nearest_points[:, 2],
                "radial_distance_nm": radial_distances,
            }
        )

    @staticmethod
    def _histogram_1d(
        vertex_projection: pd.DataFrame,
        bin_size_nm: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        # input validation
        if not math.isfinite(bin_size_nm) or bin_size_nm <= 0:
            raise ValueError("bin_size_nm must be a finite positive number")
        if "arclength_nm" not in vertex_projection:
            raise ValueError("vertex_projection must contain 'arclength_nm'")
        positions = vertex_projection["arclength_nm"].to_numpy(dtype=float)
        if len(positions) == 0 or not np.isfinite(positions).all():
            raise ValueError("vertex_projection must contain finite arclength values")
        if np.any(positions < 0):
            raise ValueError("arclength_nm values must be non-negative")
        # bin number =  highest arclength (nm) / bin size (nm)
        bin_count = max(1, int(math.ceil(float(positions.max()) / bin_size_nm)))
        edges = np.arange(bin_count + 1, dtype=float) * bin_size_nm
        counts, _ = np.histogram(positions, bins=edges)
        return counts, edges
  
    @staticmethod
    def _compute_bandwidth(
        positions: np.ndarray,
        bw: float | str | None = None,
        kernel: str = "epanechnikov",
    ) -> float:
        """Resolve bandwidth from explicit float, 'silverman', or 'scott', scaled for the target kernel."""
        # Return immediately without rescaling if the caller supplied an explicit numeric bandwidth
        if isinstance(bw, (int, float)):
            if bw <= 0:
                raise ValueError("Bandwidth must be > 0")
            return float(bw)

        # Normalize the rule name and fall back to a 1.0 nm default for single-point inputs
        method = "silverman" if bw is None else str(bw).lower()
        n = len(positions)
        if n < 2:
            return 1.0

        # Compute sample standard deviation and normalized interquartile range (IQR / 1.34)
        std = float(np.std(positions, ddof=1))
        q75, q25 = np.percentile(positions, [75, 25])
        iqr_scale = float((q75 - q25) / 1.34)

        # Choose the smaller positive scale estimator to resist heavy-tailed outliers
        spread_candidates = [s for s in (std, iqr_scale) if s > 0]
        spread = min(spread_candidates) if spread_candidates else 1.0

        # Compute the baseline Gaussian-equivalent 1D plug-in bandwidth
        if method == "silverman":
            base_bw = 0.9 * spread * (n ** (-0.2))
        elif method == "scott":
            base_bw = 1.059 * spread * (n ** (-0.2))
        else:
            raise ValueError(f"Unknown bandwidth method: {bw!r}. Use a float, 'silverman', or 'scott'.")

        # Scale the Gaussian plug-in rule by the canonical AMISE factor for the active kernel
        kernel_scale = _KERNEL_CANONICAL_SCALES.get(str(kernel).lower(), 1.0)
        return base_bw * kernel_scale
   
    @staticmethod
    def _fit_kde(
        positions: np.ndarray,
        grid: np.ndarray,
        bandwidth: float,
        kernel: str = "epanechnikov",
        reflect: bool = True,
        lower_bound: float = 0.0,
        upper_bound: float | None = None,
    ) -> np.ndarray:
        """Fit a 1D KDE, optionally reflecting at [lower_bound, upper_bound] to prevent boundary leakage."""
        # Default the upper reflection boundary to the maximum observed arclength
        if upper_bound is None:
            upper_bound = float(positions.max())

        # Use a standard unreflected KDE when reflection is disabled or the spline span is degenerate
        if not reflect or upper_bound <= lower_bound:
            kde_model = KernelDensity(kernel=kernel, bandwidth=bandwidth).fit(positions.reshape(-1, 1))
            return np.exp(kde_model.score_samples(grid))

        # Mirror sample coordinates across both endpoints to prevent boundary probability leakage
        left_reflected = 2.0 * lower_bound - positions
        right_reflected = 2.0 * upper_bound - positions
        augmented = np.concatenate([left_reflected, positions, right_reflected]).reshape(-1, 1)

        # Fit on the tripled dataset and multiply density by 3 to restore unit integral on [lower, upper]
        kde_model = KernelDensity(kernel=kernel, bandwidth=bandwidth).fit(augmented)
        density = 3.0 * np.exp(kde_model.score_samples(grid))

        # Clamp any evaluation points outside the physical spline domain to zero density
        outside_domain = (grid[:, 0] < lower_bound) | (grid[:, 0] > upper_bound)
        density[outside_domain] = 0.0
        return density
 
    @staticmethod
    def _extract_kde_peaks(
        grid_1d: np.ndarray,
        density: np.ndarray,
        bandwidth: float,
        prominence_ratio: float = 0.1,
        min_distance_nm: float | None = None,
    ) -> list[dict]:
        """
        Detect local maxima on a 1D KDE curve, including boundary modes at 0 and upper_bound.
        Returns peaks sorted descending by density.
        """
        # Exit early if the density curve is empty or completely flat
        if len(density) < 2 or density.max() <= 0:
            return []

        # Convert the minimum physical peak separation (in nm) into discrete grid index steps
        dx = float(grid_1d[1] - grid_1d[0])
        min_dist_nm = bandwidth if min_distance_nm is None else min_distance_nm
        min_dist_steps = max(1, int(round(min_dist_nm / dx))) if dx > 0 else 1

        # Pad both ends with -inf so find_peaks detects maxima sitting directly on the boundaries
        padded_density = np.concatenate([[-np.inf], density, [-np.inf]])
        peak_indices, properties = find_peaks(
            padded_density,
            prominence=prominence_ratio * float(density.max()),
            distance=min_dist_steps,
        )
        # Shift detected indices back by 1 to undo the left -inf padding
        peak_indices = peak_indices - 1

        # Collect each peak's arclength position, height, and topographic prominence
        peaks = []
        for idx, prom in zip(peak_indices, properties["prominences"]):
            peaks.append({
                "arclength_nm": float(grid_1d[idx]),
                "density": float(density[idx]),
                "prominence": float(prom),
            })

        # Rank modes from highest probability density (primary mode) to lowest
        peaks.sort(key=lambda p: p["density"], reverse=True)
        return peaks

    @classmethod
    def dm4_spline_projection_distribution(
        cls,
        projections: dict,
        bid=None,
        lim=None,
        bw=None,
        kernel="epanechnikov",
        reflect: bool = True,
        bins=None,
        kde=True,
        hist=True,
        allinone=True,
        spline_lengths: dict | None = None,
        prominence_ratio: float = 0.1,
        min_peak_distance_nm: float | None = None,
        max_modes_plotted: int = 3,
        output_dir: str | Path | None = None,
        file_prefix: str | None = None,
        fig_format: str = "png",
        dpi: int = 300,
        show: bool = True,
    ) -> pd.DataFrame:
        """
        Plot vertex projection distributions, extract dominant modes per spline, and optionally save artifacts.
        """
        # Slice the projections mapping if an item limit is set, and validate non-empty input
        _projections = list(projections.items()) if lim is None else list(projections.items())[:lim + 1]
        if not _projections:
            raise ValueError("No spline projections to plot")

        # Extract 1D float NumPy arrays of arclength coordinates for each spline key
        values = [
            (colkey, df["arclength_nm"].to_numpy(dtype=float))
            for colkey, df in _projections
        ]

        # Initialize deterministic RNG for rug jitter and accumulator lists for peak summaries
        rng = np.random.default_rng(42)
        peak_density = 0.0
        mode_records: list[dict] = []

        # Create either one shared Axes repeated per spline or a 4-column subplot grid
        if allinone:
            figure, axes = plt.subplots(figsize=(11, 5))
            axes_flat = [axes] * len(values)
        else:
            ncols = 4
            nrows = (len(values) + ncols - 1) // ncols
            figure, axes = plt.subplots(
                nrows, ncols,
                figsize=(5 * ncols, 4 * nrows),
                squeeze=False,
            )
            axes_flat = list(axes.flat)

        # Iterate through each spline dataset and its target Matplotlib Axes
        for ax, (colkey, positions) in zip(axes_flat, values):
            if len(positions) == 0:
                continue

            # Reset vertical scale tracking per subplot when splines do not share an axis
            if not allinone:
                peak_density = 0.0

            # Reserve one consistent color from the cycle for this spline's histogram, KDE, and rug
            series_color = ax._get_lines.get_next_color()

            # Determine the physical [0, L] domain using known spline lengths or sample maxima
            lower_bound = 0.0
            upper_bound = (
                float(spline_lengths[colkey])
                if (spline_lengths is not None and colkey in spline_lengths)
                else float(positions.max())
            )

            # Resolve bandwidth early so unreflected grids can pad smoothly past the endpoints
            kde_bw = cls._compute_bandwidth(positions, bw=bw, kernel=str(kernel)) if kde else np.nan
            grid_pad = 0.0 if reflect else (kde_bw if kde else 1.5)
            grid_1d = np.linspace(lower_bound - grid_pad, upper_bound + grid_pad, 500)
            grid = grid_1d.reshape(-1, 1)

            hist_mode_nm = np.nan
            hist_mode_density = np.nan

            if hist:
                # Default to Freedman-Diaconis binning and suppress duplicate legend labels in overlay mode
                hist_bins = "fd" if bins is None else bins
                hist_label = "_nolegend_" if (allinone and kde) else f"Hist ({colkey})"
                mode_label = "_nolegend_" if allinone else "Hist mode"

                # Render normalized probability density histogram aligned to [lower_bound, upper_bound]
                densities, edges, _ = ax.hist(
                    positions,
                    bins=hist_bins,
                    range=(lower_bound, upper_bound) if upper_bound > lower_bound else None,
                    density=True,
                    color=series_color,
                    alpha=0.30 if allinone else 0.40,
                    label=hist_label,
                )

                # Locate the midpoint of the tallest histogram bin
                mode_index = int(np.argmax(densities))
                hist_mode_nm = float((edges[mode_index] + edges[mode_index + 1]) / 2.0)
                hist_mode_density = float(densities[mode_index])

                # Draw a dashed vertical line at the histogram mode only when KDE is turned off
                if not kde:
                    ax.axvline(
                        hist_mode_nm,
                        linestyle="--",
                        color=series_color,
                        alpha=0.8,
                        label=mode_label,
                    )
                peak_density = max(peak_density, float(densities.max()))

            if kde:
                # Evaluate either the boundary-reflected or standard unreflected KDE on the grid
                density = cls._fit_kde(
                    positions=positions,
                    grid=grid,
                    bandwidth=kde_bw,
                    kernel=str(kernel),
                    reflect=reflect,
                    lower_bound=lower_bound,
                    upper_bound=upper_bound,
                )

                # Extract prominent local maxima from the smooth KDE curve
                peaks = cls._extract_kde_peaks(
                    grid_1d=grid_1d,
                    density=density,
                    bandwidth=kde_bw,
                    prominence_ratio=prominence_ratio,
                    min_distance_nm=min_peak_distance_nm,
                )

                # Format the curve legend entry with bandwidth and primary mode location
                primary_mode_str = f", mode={peaks[0]['arclength_nm']:.1f} nm" if peaks else ""
                kde_label = (
                    f"{colkey} (bw={kde_bw:.1f} nm{primary_mode_str})"
                    if allinone
                    else f"KDE (bw={kde_bw:.1f} nm, {kernel})"
                )
                # Plot the smooth KDE density profile
                ax.plot(
                    grid_1d,
                    density,
                    color=series_color,
                    linewidth=1.8,
                    label=kde_label,
                )

                # Annotate the top-ranked modes directly on the KDE curve
                for rank, peak in enumerate(peaks[:max_modes_plotted], start=1):
                    is_primary = rank == 1
                    ax.plot(
                        peak["arclength_nm"],
                        peak["density"],
                        marker="o" if is_primary else "d",
                        markersize=6 if is_primary else 4.5,
                        color=series_color,
                        markeredgecolor="white",
                        markeredgewidth=0.8,
                        zorder=5,
                        label=(
                            f"Mode {rank}: {peak['arclength_nm']:.1f} nm"
                            if not allinone
                            else "_nolegend_"
                        ),
                    )
                    # Drop a vertical dotted guide line from the primary mode to the x-axis
                    if is_primary:
                        ax.vlines(
                            peak["arclength_nm"],
                            ymin=0,
                            ymax=peak["density"],
                            linestyles=":",
                            colors=series_color,
                            alpha=0.75,
                            label="_nolegend_",
                        )

                # Append all detected KDE peaks to the output records table
                for rank, peak in enumerate(peaks, start=1):
                    mode_records.append({
                        "bid": bid,
                        "colkey": colkey,
                        "mode_rank": rank,
                        "arclength_nm": peak["arclength_nm"],
                        "normalized_arclength": (
                            peak["arclength_nm"] / upper_bound if upper_bound > 0 else np.nan
                        ),
                        "density": peak["density"],
                        "prominence": peak["prominence"],
                        "bandwidth_nm": kde_bw,
                        "kernel": str(kernel),
                        "reflect": reflect,
                        "n_vertices": len(positions),
                    })

                peak_density = max(peak_density, float(density.max()))

            elif hist:
                # Record the single histogram bin mode when KDE estimation is disabled
                mode_records.append({
                    "bid": bid,
                    "colkey": colkey,
                    "mode_rank": 1,
                    "arclength_nm": hist_mode_nm,
                    "normalized_arclength": (
                        hist_mode_nm / upper_bound if upper_bound > 0 else np.nan
                    ),
                    "density": hist_mode_density,
                    "prominence": np.nan,
                    "bandwidth_nm": np.nan,
                    "kernel": "none",
                    "reflect": False,
                    "n_vertices": len(positions),
                })

            # Subsample up to 500 vertices and jitter them below y=0 as a 1D rug strip
            sampled = rng.choice(positions, size=min(500, len(positions)), replace=False)
            y_lim = -0.12 * peak_density if peak_density > 0 else -0.05
            y = rng.uniform(y_lim, 0, size=len(sampled))
            ax.plot(
                sampled,
                y,
                linestyle="None",
                marker="+",
                color=series_color,
                alpha=0.5,
                markersize=3,
                label="_nolegend_",
            )

            # Configure axis labels, vertical headroom, and background grid
            ax.set_xlabel("Arclength along spline (nm)")
            ax.set_ylabel("Probability density")
            if peak_density > 0:
                ax.set_ylim(bottom=y_lim, ymax=peak_density * 1.15)
            ax.grid(True, alpha=0.3)

            # Add per-panel title and internal legend when plotting in grid mode
            if not allinone:
                ax.set_title(str(colkey))
                ax.legend(fontsize="small", frameon=True)

        # Assemble the mode summary DataFrame prior to legend formatting so summary stats are available
        modes_df = pd.DataFrame(mode_records)

        if allinone:
            # Format plot title and legend header to display the active KDE kernel, reflection state, and mode stats
            ax = axes_flat[0]
            reflect_str = ", reflected" if reflect else ", unreflected"
            kernel_tag = f" [kernel={kernel}{reflect_str}]" if kde else ""
            base_title = f"Spline Projections (bid={bid})" if bid is not None else "All Spline Projections"
            ax.set_title(f"{base_title}{kernel_tag}")

            legend_title = f"Spline (Bandwidth, Primary Mode) — {kernel}" if kde else "Spline (Histogram)"
            if not modes_df.empty and "mode_rank" in modes_df.columns:
                primary_modes = modes_df.loc[modes_df["mode_rank"] == 1, "arclength_nm"].dropna()
                if not primary_modes.empty:
                    legend_title += (
                        f"\nPrimary Mode — Min: {primary_modes.min():.1f} nm | "
                        f"Med: {primary_modes.median():.1f} nm | "
                        f"Max: {primary_modes.max():.1f} nm"
                    )

            # Place a multi-column external legend outside the right edge of the shared plot
            legend_cols = 2 if len(values) > 12 else 1
            ax.legend(
                title=legend_title,
                bbox_to_anchor=(1.02, 1.0),
                loc="upper left",
                borderaxespad=0.0,
                ncol=legend_cols,
                fontsize="small",
            )
        else:
            # Hide any unused trailing subplot cells in the last grid row
            for ax in axes_flat[len(values):]:
                ax.set_visible(False)

        # Adjust subplot spacing before exporting or displaying
        figure.tight_layout()

        if output_dir is not None:
            # Create output directory and build standardized artifact filenames
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            layout_tag = "allinone" if allinone else "grid"
            stem = file_prefix or (f"mesh_analysis_{bid}_{layout_tag}" if bid is not None else f"mesh_analysis_{layout_tag}")

            # Export the figure (preserving external legends) and write the mode table to CSV
            fig_path = out_path / f"{stem}.{fig_format.lstrip('.')}"
            csv_path = out_path / f"{stem}_modes.csv"
            figure.savefig(fig_path, dpi=dpi, bbox_inches="tight")
            modes_df.to_csv(csv_path, index=False)

        # Display interactively or close the figure buffer to prevent RAM leaks in batch loops
        if show:
            plt.show()
        else:
            plt.close(figure)

        return modes_df  
    
    """
    @staticmethod
    def plot_1D_spline_distribution(
        vertex_projection: pd.DataFrame,
        *,
        bins: int = 10,
        kde: bool = False,
        kde_bandwidth_nm: float | None = None,
        ax: Any | None = None,
    ) -> tuple[Any, Any]:
        #
        # Plot vertex arclength density with an optional fixed-bandwidth KDE.

        # Matplotlib determines the bin width and edges from ``bins`` and the
        # range of the vertex arclength values.
        # 
        positions = vertex_projection["arclength_nm"].to_numpy(dtype=float)
        if (
            isinstance(bins, bool)
            or not isinstance(bins, (int, np.integer))
            or bins <= 0
        ):
            raise ValueError("bins must be a positive integer")
        if "arclength_nm" not in vertex_projection:
            raise ValueError("vertex_projection must contain 'arclength_nm'")
        if len(positions) == 0 or not np.isfinite(positions).all():
            raise ValueError("vertex_projection must contain finite arclength values")
        if np.any(positions < 0):
            raise ValueError("arclength_nm values must be non-negative")
        if kde and (
            kde_bandwidth_nm is None
            or not math.isfinite(kde_bandwidth_nm)
            or kde_bandwidth_nm <= 0
        ):
            raise ValueError("kde_bandwidth_nm must be finite and positive when kde=True")
        if ax is None:
            figure, axis = plt.subplots()
        else:
            axis = ax
            figure = axis.figure

        if not bins:
            # Freedman Diaconis Estimator for bin number
            bins="fd"
        densities, edges, _ = axis.hist(
            positions,
            bins=bins,
            density=True,
            alpha=0.45,
            label="Vertices",
        )
        mode_index = int(np.argmax(densities))
        mode_s_nm = (edges[mode_index] + edges[mode_index + 1]) / 2.0
        axis.axvline(mode_s_nm, color="tab:red", linestyle="--", label="Histogram mode")
        axis.set_xlabel("Arclength along spline (nm)")
        axis.set_ylabel("Probability density")
        if kde:
            if not kde_bandwidth_nm:
                kde_bandwidth_nm = "silverman"
            estimator = KernelDensity(kernel="gaussian", bandwidth=kde_bandwidth_nm)
            estimator.fit(positions.reshape(-1, 1))
            grid = np.linspace(edges[0], edges[-1], 500).reshape(-1, 1)
            axis.plot(
                grid[:, 0],
                np.exp(estimator.score_samples(grid)),
                label=f"Gaussian KDE (bandwidth={kde_bandwidth_nm:g} nm)",
            )
        axis.legend()
        axis.set_title(f"Vertex distribution along spline (bins={int(bins)})")
        return figure, axis
    """

    @staticmethod
    def find_vertical_bush_boundary(
        vertex_projection: pd.DataFrame,
        spline_points: np.ndarray,
        *,
        voxel_size_nm: float,
        bin_size_nm: float = 100.0,
        percentile: float = 95.0,
    ) -> VerticalBushBoundary:
        """Find the smallest histogram-bin interval around the global mode that
        contains the requested fraction of projected vertices.
        """
        if not math.isfinite(percentile) or not 0 < percentile <= 100:
            raise ValueError("percentile must be greater than 0 and at most 100")
        if not math.isfinite(voxel_size_nm) or voxel_size_nm <= 0:
            raise ValueError("voxel_size_nm must be a finite positive number")
        spline_points = np.asarray(spline_points, dtype=float)
        if (
            spline_points.ndim != 2
            or spline_points.shape[1] != 3
            or len(spline_points) < 2
            or not np.isfinite(spline_points).all()
        ):
            raise ValueError("spline_points must be a finite array with shape (N, 3), N >= 2")
        counts, edges = bushesamongtrees._histogram_1d(vertex_projection, bin_size_nm)
        mode_index = int(np.argmax(counts))
        target_count = math.ceil(counts.sum() * percentile / 100.0)
        cumulative = np.concatenate(([0], np.cumsum(counts)))
        best_interval: tuple[int, int, int] | None = None

        for lower_index in range(mode_index + 1):
            # For each possible lower edge, find the first upper edge that
            # contains enough observations while still including the mode bin.
            required_prefix = cumulative[lower_index] + target_count
            upper_prefix_index = int(np.searchsorted(cumulative, required_prefix))
            upper_index = max(mode_index, upper_prefix_index - 1)
            if upper_index >= len(counts):
                continue
            width = upper_index - lower_index
            center_offset = abs((lower_index + upper_index) / 2.0 - mode_index)
            interval = (width, lower_index, upper_index)
            if best_interval is None:
                best_interval = interval
            else:
                best_center_offset = abs(
                    (best_interval[1] + best_interval[2]) / 2.0 - mode_index
                )
                if (width, center_offset, lower_index) < (
                    best_interval[0],
                    best_center_offset,
                    best_interval[1],
                ):
                    best_interval = interval

        if best_interval is None:
            raise RuntimeError("Could not find a vertex-mass interval around the histogram mode")
        _, lower_index, upper_index = best_interval
        spline_length_nm = float(
            np.linalg.norm(np.diff(np.asarray(spline_points, dtype=float), axis=0), axis=1).sum()
            * voxel_size_nm
        )
        mode_s_nm = min(
            float((edges[mode_index] + edges[mode_index + 1]) / 2.0),
            spline_length_nm,
        )
        lower_s_nm = min(float(edges[lower_index]), spline_length_nm)
        upper_s_nm = min(float(edges[upper_index + 1]), spline_length_nm)
        mode_xyz, _ = bushesamongtrees._point_and_tangent_at_arclength(
            spline_points,
            mode_s_nm,
            voxel_size_nm,
        )
        lower_xyz, _ = bushesamongtrees._point_and_tangent_at_arclength(
            spline_points,
            lower_s_nm,
            voxel_size_nm,
        )
        upper_xyz, _ = bushesamongtrees._point_and_tangent_at_arclength(
            spline_points,
            upper_s_nm,
            voxel_size_nm,
        )
        return VerticalBushBoundary(
            mode_s_nm=mode_s_nm,
            lower_s_nm=lower_s_nm,
            upper_s_nm=upper_s_nm,
            mode_xyz_native=mode_xyz,
            lower_xyz_native=lower_xyz,
            upper_xyz_native=upper_xyz,
            percentile=percentile,
        )

    @staticmethod
    def _point_and_tangent_at_arclength(
        spline_points: np.ndarray,
        arclength_nm: float,
        voxel_size_nm: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        points = np.asarray(spline_points, dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or len(points) < 2
            or not np.isfinite(points).all()
            or not math.isfinite(arclength_nm)
            or arclength_nm < 0
            or not math.isfinite(voxel_size_nm)
            or voxel_size_nm <= 0
        ):
            raise ValueError("Invalid spline points, arclength, or voxel_size_nm")
        segment_vectors = np.diff(points, axis=0)
        segment_lengths = np.linalg.norm(segment_vectors, axis=1)
        cumulative_nm = np.concatenate(([0.0], np.cumsum(segment_lengths))) * voxel_size_nm
        if arclength_nm > cumulative_nm[-1]:
            raise ValueError("arclength_nm exceeds the spline length")
        nonzero_segments = np.flatnonzero(
            (segment_lengths > 0) & (arclength_nm <= cumulative_nm[1:])
        )
        if len(nonzero_segments) == 0:
            raise ValueError("Spline has no nonzero tangent at the requested arclength")
        segment_index = int(nonzero_segments[0])
        fraction = (
            arclength_nm - cumulative_nm[segment_index]
        ) / (segment_lengths[segment_index] * voxel_size_nm)
        point = points[segment_index] + fraction * (
            points[segment_index + 1] - points[segment_index]
        )
        tangent = points[segment_index + 1] - points[segment_index]
        tangent /= np.linalg.norm(tangent)
        return point, tangent

    @staticmethod
    def _make_plane_frame(
        origin_xyz: np.ndarray,
        tangent_xyz: np.ndarray,
        origin_s_nm: float,
    ) -> SplinePlaneFrame:
        origin = np.asarray(origin_xyz, dtype=float)
        tangent = np.asarray(tangent_xyz, dtype=float)
        if (
            origin.shape != (3,)
            or tangent.shape != (3,)
            or not np.isfinite(origin).all()
            or not np.isfinite(tangent).all()
            or np.linalg.norm(tangent) == 0
        ):
            raise ValueError("Plane origin and tangent must be finite 3D vectors")
        tangent = tangent / np.linalg.norm(tangent)
        reference_axis = np.eye(3)[int(np.argmin(np.abs(tangent)))]
        axis_u = np.cross(tangent, reference_axis)
        axis_u /= np.linalg.norm(axis_u)
        axis_v = np.cross(tangent, axis_u)
        return SplinePlaneFrame(origin, tangent, axis_u, axis_v, float(origin_s_nm))

    @staticmethod
    def find_splinal_plane_origin(
        spline_points: np.ndarray,
        vertex_projection: pd.DataFrame,
        *,
        voxel_size_nm: float,
        bin_size_nm: float = 100.0,
    ) -> SplinePlaneFrame:
        """Place a perpendicular plane at the highest-density arclength bin."""
        if not math.isfinite(voxel_size_nm) or voxel_size_nm <= 0:
            raise ValueError("voxel_size_nm must be a finite positive number")
        spline_points = np.asarray(spline_points, dtype=float)
        if (
            spline_points.ndim != 2
            or spline_points.shape[1] != 3
            or len(spline_points) < 2
            or not np.isfinite(spline_points).all()
        ):
            raise ValueError("spline_points must be a finite array with shape (N, 3), N >= 2")
        counts, edges = bushesamongtrees._histogram_1d(vertex_projection, bin_size_nm)
        mode_index = int(np.argmax(counts))
        mode_s_nm = float((edges[mode_index] + edges[mode_index + 1]) / 2.0)
        spline_points = np.asarray(spline_points, dtype=float)
        spline_length_nm = float(
            np.linalg.norm(np.diff(spline_points, axis=0), axis=1).sum()
            * voxel_size_nm
        )
        mode_s_nm = min(mode_s_nm, spline_length_nm)
        return bushesamongtrees.get_plane(
            spline_points,
            mode_s_nm,
            voxel_size_nm=voxel_size_nm,
        )

    @staticmethod
    def get_plane(
        spline_points: np.ndarray,
        origin_s_nm: float,
        *,
        voxel_size_nm: float,
    ) -> SplinePlaneFrame:
        """Build a plane frame normal to the spline tangent at ``origin_s_nm``."""
        origin, tangent = bushesamongtrees._point_and_tangent_at_arclength(
            spline_points,
            origin_s_nm,
            voxel_size_nm,
        )
        return bushesamongtrees._make_plane_frame(origin, tangent, origin_s_nm)

    @staticmethod
    def project_vertices_to_plane(
        vertex_projection: pd.DataFrame,
        plane: SplinePlaneFrame,
        *,
        voxel_size_nm: float,
    ) -> pd.DataFrame:
        """Project source vertices into a plane's local nanometre coordinates."""
        if not math.isfinite(voxel_size_nm) or voxel_size_nm <= 0:
            raise ValueError("voxel_size_nm must be a finite positive number")
        required = {"vertex_index", "x_native", "y_native", "z_native"}
        missing = required - set(vertex_projection.columns)
        if missing:
            raise ValueError(f"vertex_projection is missing columns: {sorted(missing)}")
        source_xyz = vertex_projection[
            ["x_native", "y_native", "z_native"]
        ].to_numpy(dtype=float)
        if not np.isfinite(source_xyz).all():
            raise ValueError("vertex_projection coordinates must all be finite")
        vertex_indices = vertex_projection["vertex_index"].to_numpy()
        if not np.issubdtype(vertex_indices.dtype, np.integer):
            raise ValueError("vertex_projection vertex_index values must be integers")
        offsets_nm = (source_xyz - plane.origin_xyz) * voxel_size_nm
        plane_u_nm = offsets_nm @ plane.axis_u_xyz
        plane_v_nm = offsets_nm @ plane.axis_v_xyz
        plane_offset_nm = offsets_nm @ plane.tangent_xyz
        projected_xyz = (
            plane.origin_xyz
            + plane_u_nm[:, None] / voxel_size_nm * plane.axis_u_xyz
            + plane_v_nm[:, None] / voxel_size_nm * plane.axis_v_xyz
        )
        return pd.DataFrame(
            {
                "vertex_index": vertex_projection["vertex_index"].to_numpy(),
                "plane_u_nm": plane_u_nm,
                "plane_v_nm": plane_v_nm,
                "plane_offset_nm": plane_offset_nm,
                "projected_x_native": projected_xyz[:, 0],
                "projected_y_native": projected_xyz[:, 1],
                "projected_z_native": projected_xyz[:, 2],
            }
        )

    @staticmethod
    def plot_snapped_verts(
        plane_projection: pd.DataFrame,
        *,
        bin_size_nm: float = 100.0,
        kde: bool = False,
        kde_bandwidth_nm: float | None = None,
        ax: Any | None = None,
    ) -> tuple[Any, Any]:
        """Plot the 2D projected-vertex histogram and optional Gaussian KDE."""
        import matplotlib.pyplot as plt

        if not math.isfinite(bin_size_nm) or bin_size_nm <= 0:
            raise ValueError("bin_size_nm must be a finite positive number")
        if kde and (
            kde_bandwidth_nm is None
            or not math.isfinite(kde_bandwidth_nm)
            or kde_bandwidth_nm <= 0
        ):
            raise ValueError("kde_bandwidth_nm must be finite and positive when kde=True")
        required = {"plane_u_nm", "plane_v_nm"}
        missing = required - set(plane_projection.columns)
        if missing:
            raise ValueError(f"plane_projection is missing columns: {sorted(missing)}")
        points = plane_projection[["plane_u_nm", "plane_v_nm"]].to_numpy(dtype=float)
        if len(points) == 0 or not np.isfinite(points).all():
            raise ValueError("plane_projection must contain finite 2D points")
        x_min = math.floor(points[:, 0].min() / bin_size_nm) * bin_size_nm
        x_max = math.ceil(points[:, 0].max() / bin_size_nm) * bin_size_nm
        y_min = math.floor(points[:, 1].min() / bin_size_nm) * bin_size_nm
        y_max = math.ceil(points[:, 1].max() / bin_size_nm) * bin_size_nm
        if x_max <= x_min:
            x_max = x_min + bin_size_nm
        if y_max <= y_min:
            y_max = y_min + bin_size_nm
        x_edges = np.arange(x_min, x_max + bin_size_nm, bin_size_nm)
        y_edges = np.arange(y_min, y_max + bin_size_nm, bin_size_nm)

        if ax is None:
            figure, axis = plt.subplots()
        else:
            axis = ax
            figure = axis.figure
        histogram = axis.hist2d(
            points[:, 0],
            points[:, 1],
            bins=(x_edges, y_edges),
            cmap="Greys",
        )
        figure.colorbar(histogram[3], ax=axis, label="Projected vertices")
        axis.scatter(
            [0.0],
            [0.0],
            marker="+",
            color="tab:red",
            s=80,
            label="Spline origin",
            zorder=3,
        )
        if kde:
            padding = 3.0 * float(kde_bandwidth_nm)
            x_grid = np.linspace(points[:, 0].min() - padding, points[:, 0].max() + padding, 100)
            y_grid = np.linspace(points[:, 1].min() - padding, points[:, 1].max() + padding, 100)
            grid_x, grid_y = np.meshgrid(x_grid, y_grid)
            grid = np.column_stack((grid_x.ravel(), grid_y.ravel()))
            estimator = KernelDensity(kernel="gaussian", bandwidth=kde_bandwidth_nm)
            estimator.fit(points)
            log_density = np.concatenate(
                [
                    estimator.score_samples(grid[start : start + 256])
                    for start in range(0, len(grid), 256)
                ]
            )
            density = np.exp(log_density).reshape(grid_x.shape)
            axis.contour(grid_x, grid_y, density, colors="tab:red", linewidths=0.8)
        axis.set_xlabel("Plane coordinate u (nm)")
        axis.set_ylabel("Plane coordinate v (nm)")
        axis.set_title(f"Projected bush vertices (bin={bin_size_nm:g} nm)")
        axis.set_aspect("equal", adjustable="datalim")
        axis.legend()
        return figure, axis

    @staticmethod
    def get_aliasing_error_from_hist(
        mesh_vertices: np.ndarray,
        vertex_indices_by_column: Mapping[ColumnKey, np.ndarray],
        plane_by_column: Mapping[ColumnKey, SplinePlaneFrame],
        voxel_size_nm: float,
        *,
        bin_size_nm: float = 100.0,
    ) -> AliasingResult:
        """Compare selected column clouds using normalized 2D histogram overlap.

        Each pair is projected to a plane through the midpoint of its spline
        origins, with a normal from their aligned local tangents. Scores are
        histogram intersections of normalized counts, between zero and one.
        """
        if not math.isfinite(bin_size_nm) or bin_size_nm <= 0:
            raise ValueError("bin_size_nm must be a finite positive number")
        if not math.isfinite(voxel_size_nm) or voxel_size_nm <= 0:
            raise ValueError("voxel_size_nm must be a finite positive number")
        column_keys = tuple(vertex_indices_by_column)
        if len(column_keys) < 2:
            raise ValueError("At least two columns are required for an aliasing comparison")
        if set(column_keys) != set(plane_by_column):
            raise ValueError("vertex_indices_by_column and plane_by_column keys must match")
        vertices = np.asarray(mesh_vertices, dtype=float)
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or len(vertices) == 0
            or not np.isfinite(vertices).all()
        ):
            raise ValueError("mesh_vertices must be a finite array with shape (N, 3)")

        normalized_indices: dict[tuple[object, object, str], np.ndarray] = {}
        for key in column_keys:
            raw_indices = np.asarray(vertex_indices_by_column[key])
            if raw_indices.ndim != 1 or not np.issubdtype(raw_indices.dtype, np.integer):
                raise ValueError(f"Vertex indices for {key!r} must be a 1D integer array")
            indices = raw_indices.astype(np.intp, copy=False)
            if (
                len(indices) == 0
                or indices.min() < 0
                or indices.max() >= len(vertices)
            ):
                raise ValueError(f"Column {key!r} must have valid, non-empty vertex indices")
            normalized_indices[key] = np.unique(indices)

        def axial_neighbors(
            first: tuple[object, object, str],
            second: tuple[object, object, str],
        ) -> bool:
            if first[2] != second[2]:
                return False
            try:
                delta = (
                    float(second[0]) - float(first[0]),
                    float(second[1]) - float(first[1]),
                )
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "Axial neighbor detection requires numeric hex1 and hex2 coordinates"
                ) from error
            return any(
                math.isclose(delta[0], dx, abs_tol=1e-8)
                and math.isclose(delta[1], dy, abs_tol=1e-8)
                for dx, dy in (
                    (1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)
                )
            )

        def pair_frame(
            first: SplinePlaneFrame,
            second: SplinePlaneFrame,
        ) -> SplinePlaneFrame:
            second_tangent = second.tangent_xyz.copy()
            if np.dot(first.tangent_xyz, second_tangent) < 0:
                second_tangent *= -1
            normal = first.tangent_xyz + second_tangent
            if np.linalg.norm(normal) <= np.finfo(float).eps:
                normal = first.tangent_xyz
            return bushesamongtrees._make_plane_frame(
                (first.origin_xyz + second.origin_xyz) / 2.0,
                normal,
                0.0,
            )

        matrix_values = np.eye(len(column_keys), dtype=float)
        neighbor_records: list[dict[str, object]] = []
        for first_index in range(len(column_keys)):
            for second_index in range(first_index + 1, len(column_keys)):
                first_key = column_keys[first_index]
                second_key = column_keys[second_index]
                frame = pair_frame(
                    plane_by_column[first_key],
                    plane_by_column[second_key],
                )
                pair_indices = (
                    normalized_indices[first_key],
                    normalized_indices[second_key],
                )
                pair_points = [
                    np.column_stack(
                        (
                            (vertices[indices] - frame.origin_xyz)
                            @ frame.axis_u_xyz
                            * voxel_size_nm,
                            (vertices[indices] - frame.origin_xyz)
                            @ frame.axis_v_xyz
                            * voxel_size_nm,
                        )
                    )
                    for indices in pair_indices
                ]
                combined = np.vstack(pair_points)
                lower = np.floor(combined.min(axis=0) / bin_size_nm) * bin_size_nm
                upper = np.ceil(combined.max(axis=0) / bin_size_nm) * bin_size_nm
                upper = np.maximum(upper, lower + bin_size_nm)
                x_edges = np.arange(lower[0], upper[0] + bin_size_nm, bin_size_nm)
                y_edges = np.arange(lower[1], upper[1] + bin_size_nm, bin_size_nm)
                first_hist, _, _ = np.histogram2d(
                    pair_points[0][:, 0],
                    pair_points[0][:, 1],
                    bins=(x_edges, y_edges),
                )
                second_hist, _, _ = np.histogram2d(
                    pair_points[1][:, 0],
                    pair_points[1][:, 1],
                    bins=(x_edges, y_edges),
                )
                first_hist /= first_hist.sum()
                second_hist /= second_hist.sum()
                score = float(np.minimum(first_hist, second_hist).sum())
                matrix_values[first_index, second_index] = score
                matrix_values[second_index, first_index] = score
                if axial_neighbors(first_key, second_key):
                    neighbor_records.append(
                        {
                            "column_a": first_key,
                            "column_b": second_key,
                            "histogram_intersection": score,
                        }
                    )

        key_index = pd.MultiIndex.from_tuples(column_keys, names=("hex1", "hex2", "hemi"))
        all_pairs_matrix = pd.DataFrame(
            matrix_values,
            index=key_index,
            columns=key_index,
        )
        neighbor_scores = pd.DataFrame.from_records(
            neighbor_records,
            columns=("column_a", "column_b", "histogram_intersection"),
        )
        summary_records = []
        for key in column_keys:
            scores = [
                float(record["histogram_intersection"])
                for record in neighbor_records
                if record["column_a"] == key or record["column_b"] == key
            ]
            summary_records.append(
                {
                    "column_key": key,
                    "neighbor_count": len(scores),
                    "mean_neighbor_overlap": float(np.mean(scores)) if scores else np.nan,
                    "max_neighbor_overlap": float(np.max(scores)) if scores else np.nan,
                }
            )
        return AliasingResult(
            neighbor_scores=neighbor_scores,
            all_pairs_matrix=all_pairs_matrix,
            per_column_summary=pd.DataFrame.from_records(summary_records),
        )

    @staticmethod
    def find_horizontal_bush_boundary(
        plane_projection: pd.DataFrame,
        *,
        eps_nm: float = 500.0,
        min_samples: int = 10,
        origin_uv_nm: tuple[float, float] = (0.0, 0.0),
    ) -> HorizontalBushBoundary:
        """Select the DBSCAN cluster nearest the projected spline origin."""
        if not math.isfinite(eps_nm) or eps_nm <= 0:
            raise ValueError("eps_nm must be a finite positive number")
        if min_samples < 1:
            raise ValueError("min_samples must be at least 1")
        required = {"vertex_index", "plane_u_nm", "plane_v_nm"}
        missing = required - set(plane_projection.columns)
        if missing:
            raise ValueError(f"plane_projection is missing columns: {sorted(missing)}")
        points = plane_projection[["plane_u_nm", "plane_v_nm"]].to_numpy(dtype=float)
        origin = np.asarray(origin_uv_nm, dtype=float)
        if len(points) == 0 or not np.isfinite(points).all():
            raise ValueError("plane_projection must contain finite 2D points")
        if origin.shape != (2,) or not np.isfinite(origin).all():
            raise ValueError("origin_uv_nm must be a finite 2D coordinate")
        vertex_indices = plane_projection["vertex_index"].to_numpy()
        if not np.issubdtype(vertex_indices.dtype, np.integer):
            raise ValueError("plane_projection vertex_index values must be integers")

        labels = DBSCAN(eps=eps_nm, min_samples=min_samples).fit_predict(points)
        candidate_labels = np.unique(labels[labels >= 0])
        if len(candidate_labels) == 0:
            raise RuntimeError(
                "DBSCAN found no non-noise horizontal bush cluster; adjust eps_nm "
                "or min_samples after reviewing the 2D projection."
            )
        selected_label = min(
            (int(label) for label in candidate_labels),
            key=lambda label: float(
                np.linalg.norm(points[labels == label] - origin, axis=1).min()
            ),
        )
        selected_mask = labels == selected_label
        return HorizontalBushBoundary(
            selected_vertex_indices=plane_projection.loc[
                selected_mask, "vertex_index"
            ].to_numpy(dtype=np.intp),
            selected_points_uv_nm=points[selected_mask].copy(),
            labels=labels,
            selected_label=selected_label,
        )

    @staticmethod
    def get_bush_verts(
        horizontal_boundary: HorizontalBushBoundary,
        vertical_boundary: VerticalBushBoundary,
        vertex_projection: pd.DataFrame,
        neuron: MeshNeuron,
    ) -> BushMeshResult:
        """Crop a mesh to both boundaries, retaining only fully enclosed faces.

        A triangle is kept only when all three of its source vertices belong to
        the selected horizontal DBSCAN cluster and vertical arclength interval.
        The source mesh is not modified.
        """
        vertices = np.asarray(neuron.vertices, dtype=float)
        faces = np.asarray(neuron.faces)
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or not np.isfinite(vertices).all()
        ):
            raise ValueError("neuron.vertices must be a finite array with shape (N, 3)")
        if (
            faces.ndim != 2
            or faces.shape[1] != 3
            or not np.issubdtype(faces.dtype, np.integer)
        ):
            raise ValueError("neuron.faces must be an integer array with shape (M, 3)")
        if (
            len(faces) == 0
            or faces.min() < 0
            or faces.max() >= len(vertices)
        ):
            raise ValueError("neuron.faces must reference valid, non-empty vertices")
        required = {"vertex_index", "arclength_nm"}
        missing = required - set(vertex_projection.columns)
        if missing:
            raise ValueError(f"vertex_projection is missing columns: {sorted(missing)}")
        raw_vertex_indices = vertex_projection["vertex_index"].to_numpy()
        if not np.issubdtype(raw_vertex_indices.dtype, np.integer):
            raise ValueError("vertex_projection vertex_index values must be integers")
        if not (
            math.isfinite(vertical_boundary.lower_s_nm)
            and math.isfinite(vertical_boundary.upper_s_nm)
            and vertical_boundary.lower_s_nm <= vertical_boundary.upper_s_nm
        ):
            raise ValueError("vertical boundary arclength limits must be finite and ordered")

        vertex_indices = raw_vertex_indices.astype(np.intp, copy=False)
        if (
            len(vertex_indices) != len(vertices)
            or not np.array_equal(vertex_indices, np.arange(len(vertices)))
        ):
            raise ValueError("vertex_projection must include source mesh vertices in index order")
        horizontal_mask = np.zeros(len(vertices), dtype=bool)
        raw_selected_horizontal = np.asarray(horizontal_boundary.selected_vertex_indices)
        if raw_selected_horizontal.ndim != 1 or not np.issubdtype(
            raw_selected_horizontal.dtype,
            np.integer,
        ):
            raise ValueError("horizontal boundary vertex indices must be a 1D integer array")
        selected_horizontal = raw_selected_horizontal.astype(np.intp, copy=False)
        if (
            len(selected_horizontal)
            and (selected_horizontal.min() < 0 or selected_horizontal.max() >= len(vertices))
        ):
            raise ValueError("horizontal boundary contains invalid source vertex indices")
        horizontal_mask[selected_horizontal] = True
        arclength_nm = vertex_projection["arclength_nm"].to_numpy(dtype=float)
        if not np.isfinite(arclength_nm).all():
            raise ValueError("vertex_projection arclength values must all be finite")
        vertical_mask = (
            (arclength_nm >= vertical_boundary.lower_s_nm)
            & (arclength_nm <= vertical_boundary.upper_s_nm)
        )
        selected_vertex_mask = horizontal_mask & vertical_mask
        selected_face_mask = selected_vertex_mask[faces].all(axis=1)
        source_face_indices = np.flatnonzero(selected_face_mask)
        if len(source_face_indices) == 0:
            raise RuntimeError(
                "No mesh faces remain inside both bush boundaries; inspect the "
                "projection and boundary diagnostics before relaxing thresholds."
            )

        selected_faces = faces[source_face_indices]
        source_vertex_indices = np.unique(selected_faces)
        local_faces = np.searchsorted(source_vertex_indices, selected_faces)
        cropped_mesh = navis.MeshNeuron(
            (
                vertices[source_vertex_indices].copy(),
                local_faces.astype(np.int32, copy=False),
            ),
            id=neuron.id,
            name=f"{neuron.name or 'mesh'}_bush",
            units=neuron.units,
            process=False,
        )
        return BushMeshResult(
            mesh=cropped_mesh,
            source_vertex_indices=source_vertex_indices,
            source_face_indices=source_face_indices,
            discarded_vertex_count=len(vertices) - len(source_vertex_indices),
        )


class NeuronProcessing:
    """Handle unit conversion and neuron annotation lookups (online and local).
    Args:
        base_res: Nanometers represented by one native coordinate unit.
    """

    def __init__(self, base_res: float = 8.0) -> None:
        # Each mesh vertex position is stored in native dataset units, while the
        # scientific thresholds and area metrics are reported in nanometres. This
        # conversion factor keeps the comparison logic consistent across both.
        self.base_res = base_res

    def get_neuprint_annotations(
        self, client: Client, criteria: str
    ) -> pd.DataFrame:
        """Fetch neuron annotations from a neuprint server.

        The second value returned by ``neu.fetch_neurons`` (assigned to
        ``syndist``) is discarded. Exceptions are logged and converted to an
        empty DataFrame.

        Args:
            client: An instance of the neuprint Client.
            criteria: Criteria used to filter neurons (for example, a neuron
                type), following neuprint's ``NeuronCriteria`` conventions.

        Returns:
            A DataFrame containing the matching neuron annotations, or an empty
            DataFrame if the request fails. Returns ``None`` without making a
            request when ``client`` is ``None``.
        """

        try:
            if client is not None:
                neurons, syndist = neu.fetch_neurons(criteria=criteria, client=client)
                return neurons
        except Exception as e:
            logging.error(f"Error fetching neuron annotations: {e}")
            return pd.DataFrame()

    def get_neurontype_bybodyid(self, bodyId: int, dataset: pd.DataFrame) -> str:
        """Look up a neuron type in an annotations table.

        Args:
            bodyId: The unique identifier for the neuron.
            dataset: A DataFrame with ``bodyId`` and ``type`` columns.

        Returns:
            The ``type`` value of the first matching row, or a descriptive
            fallback string when no row has the requested ``bodyId``.
        """
        row = dataset[dataset["bodyId"] == bodyId]
        if row.empty:
            return f"No annotation found for bodyId {bodyId}"
        else:
            return row["type"].iloc[0]

    def get_neurons_bytype(
        self, neuron_type: str, dataset: pd.DataFrame
    ) -> pd.DataFrame:
        """Select annotations with an exact neuron-type match.

        Args:
            neuron_type: The neuron type to match against the ``type`` column.
            dataset: The local dataset containing neuron annotations.

        Returns:
            The matching rows, or an empty DataFrame if an exception occurs.
        """
        try:
            neurons = dataset[dataset["type"] == neuron_type]
            return neurons
        except Exception as e:
            logging.error(f"Error fetching local neuron annotations: {e}")
            return pd.DataFrame()

    def get_native_units(self, real_units: float) -> float:
        """Convert a nanometer value to the dataset-native units.

        Args:
            real_units: A distance in nanometers.

        Returns:
            The distance divided by ``base_res``, in native coordinate units.

        Raises:
            TypeError: If ``real_units`` is not numeric.
        """
        return real_units / self.base_res


class NeuronDetection(NeuronProcessing):
    """Handle detection of nearby neurons based on annotation, mesh or other criteria.
    This class is intended to handle search at the neuropil or brain level, and is not intended for fine-grained contact detection between individual neurons.

    Args:
        NeuronProcessing (_type_):
    """

    def find_nearby_neurons(self, bodyId: int, threshold_nm: float):
        """Find neurons near a given neuron."""

    
class NeuronComp(NeuronProcessing):
    """Contact calculations for neuron meshes.

    Mesh coordinates are stored in dataset-native units. ``base_res`` converts
    between those units and nanometers for length- and area-based methods.

    Args:
        base_res: Nanometers represented by one native coordinate unit.
            Defaults to 8.0 nm, matching the usual 8 nm isotropic voxel size.
        meshdir1, meshdir2: path to meshes to compare against

    Init:
        meshbounds1, meshbounds2: dictionaries with body id key to tuple(minimum of vertices along axis 0, maximum of vertices along axis 0)
        meshtrees1, meshtrees2: dictionaries with body id key to a spatial KDTree object
    """
    
    def __init__(
        self,
        load_dir: bool = False,
            meshdir1: Path | None = None,
            meshdir2: Path | None = None,
        neulist_a: dict[int, MeshNeuron] | None = None,
        neulist_b: dict[int, MeshNeuron] | None = None,
        same_type: bool = False,
        run_conf: RunConfig | None = None,
        base_res: float = 8.0,
    ) -> None:
        """Load mesh sets and prepare their bounds and spatial indexes.

        Args:
            meshdir1: Optional directory for the first mesh set.
            meshdir2: Optional directory for the second mesh set.
            base_res: Nanometers represented by one native coordinate unit.

        Raises:
            FileNotFoundError: If a provided mesh directory does not exist.
            NotADirectoryError: If a provided path is not a directory.
            ValueError: If a provided directory has no numeric-ID OBJ meshes.
        """
        self.base_res = base_res
        self.same_type = same_type
        self.mesh_verts1: dict[int, np.ndarray]
        self.mesh_verts2: dict[int, np.ndarray]
        self.RunConfig = run_conf
        
        # TODO: improve loading flow
        if load_dir:
            self.meshpaths1 = preproc.get_all_mesh_paths(meshdir1)
            if same_type and not (meshdir1 and meshdir2
                and Path(meshdir1).expanduser().resolve() == Path(meshdir2).expanduser().resolve()):
                raise ValueError("if same_type true then meshdir1 and meshdir2 must resolve to same dir")
            # A self-comparison needs only one copy of potentially large mesh data and indexes.
            # Reusing the same loaded arrays and KD-trees keeps the run memory footprint
            # manageable when comparing meshes against themselves.
            self.meshpaths2 = (
                self.meshpaths1 if same_type else preproc.get_all_mesh_paths(meshdir2)
            )

            self.mesh_verts1 = preproc.preload_meshes(self.meshpaths1)
            self.mesh_verts2 = (
                self.mesh_verts1
                if same_type
                else preproc.preload_meshes(self.meshpaths2)
            )
            
        else:
            if not (neulist_a or neulist_b):
                raise ValueError("missing neulist args")        
    
            if neulist_a:
                self.id_meshobj_map_a: dict[int, MeshNeuron] = neulist_a
                self._convertNlToArray("a", neulist_a)
                if same_type:
                    self.id_meshobj_map_b: dict[int, MeshNeuron] = neulist_a
                    self._convertNlToArray("b", neulist_a)
                elif neulist_b:
                    self.id_meshobj_map_b: dict[int, MeshNeuron] = neulist_b
                    self._convertNlToArray("b", neulist_b)
        
        self.meshbounds1 = preproc.preload_meshbounds(self.mesh_verts1)
        self.meshbounds2 = (
            self.meshbounds1
            if same_type
            else preproc.preload_meshbounds(self.mesh_verts2)
        )
        self.meshtrees1 = preproc.preload_meshtrees(self.mesh_verts1)
        self.meshtrees2 = (
            self.meshtrees1
            if same_type
            else preproc.preload_meshtrees(self.mesh_verts2)
        )
    
    def _convertNlToArray(self, target: str, neulist: dict[int, MeshNeuron]):
        """Convert a NeuronList to a dictionary of body IDs to vertex arrays.

        Args:
            target: A string indicating which mesh set to populate ('a' or 'b').
            neulist: A dictionary mapping body IDs to MeshNeuron objects.

        Raises:
            ValueError: If the target is not 'a' or 'b'.
        """
        if target.startswith("a"):
            self.mesh_verts1 = {bid: mesh.vertices for bid, mesh in neulist.items()}
        elif target.startswith("b"):
            self.mesh_verts2 = {bid: mesh.vertices for bid, mesh in neulist.items()}
        else:
            raise ValueError("target must be 'a' or 'b'")
    
    def set_meshverts1(self, d: dict[int,np.ndarray]):
        self.mesh_verts1 = d
    def set_meshverts2(self, d: dict[int,np.ndarray]):
        self.mesh_verts2 = d
    
    def get_meshverts1(self):
        return self.mesh_verts1
    def get_meshverts2(self):
        return self.mesh_verts2

    """    @classmethod
    def from_neurons(
        cls,
        neurons1: Mapping[int, MeshNeuron],
        neurons2: Mapping[int, MeshNeuron] | None = None,
        *,
        base_res: float = 8.0,
    ) -> "NeuronComp":
        # Prepare the existing contact engine from in-memory navis meshes.

        # Registry keys and neuron IDs must be matching integers. Every mesh must
        # declare the same isotropic scale as ``base_res``; no coordinates, faces
        # or dtypes are converted here. For a NeuronList use ``{n.id: n for n in
        # neurons}`` after checking that IDs are unique.

        # Mesh objects/arrays are borrowed, not copied. Treat their geometry and
        # units as read-only while this comparison is in use. After transforming,
        # processing or rescaling geometry, discard old contact indices and build
        # a new comparison with this factory; external caches cannot auto-update.
        # The mappings themselves are shallow snapshots.

        # Omitting ``neurons2`` or supplying the same mapping shares both sides'
        # objects, vertices, bounds and trees. Both cohorts must be nonempty.
        # Mesh paths are empty for this in-memory API; the directory constructor
        # and runner CLI remain unchanged. Bounds use vertices only, not attached
        # connectors. Scientific methods and threshold semantics are unchanged.
        
        scale = preproc._validate_mesh_scale(base_res)
        if not isinstance(neurons1, Mapping) or (
            neurons2 is not None and not isinstance(neurons2, Mapping)
        ):
            raise TypeError("neurons1 and neurons2 must be body-ID mappings")
        same_set = neurons2 is None or neurons2 is neurons1
        first = dict(neurons1)
        second = first if same_set else dict(neurons2)
        for registry in (first,) if same_set else (first, second):
            if not registry:
                raise ValueError("MeshNeuron comparisons require nonempty cohorts")
            for body_id, mesh in registry.items():
                preproc._validate_mesh_neuron(mesh, body_id, scale)

        comparison = cls(base_res=scale)
        comparison.neurons1, comparison.neurons2 = first, second
        comparison.mesh_verts1 = {bid: mesh.vertices for bid, mesh in first.items()}
        comparison.mesh_verts2 = (
            comparison.mesh_verts1
            if same_set
            else {bid: mesh.vertices for bid, mesh in second.items()}
        )
        comparison.meshbounds1 = preproc.preload_meshbounds(comparison.mesh_verts1)
        comparison.meshbounds2 = (
            comparison.meshbounds1
            if same_set
            else preproc.preload_meshbounds(comparison.mesh_verts2)
        )
        comparison.meshtrees1 = preproc.preload_meshtrees(comparison.mesh_verts1)
        comparison.meshtrees2 = (
            comparison.meshtrees1
            if same_set
            else preproc.preload_meshtrees(comparison.mesh_verts2)
        )
        if same_set:
            comparison.meshpaths2 = comparison.meshpaths1
        return comparison
    """
    def get_vertices(
        self, body_id: int, indices:np.ndarray | None = None, *args, **kwargs
    ) ->np.ndarray:
        """Get vertices of a neuron after passing its body id and indices in class-owned meshvertices dicts, if no indices, then get all verts.

            Args:
                body_id (int): body id of neuron
                indices (ndarray | None, optional): indices of neuron vertices to return. Defaults to None.

            Raises:
                ValueError: bodyid in neither class-owned mesh dict 

            Returns:
               np.ndarray: vertices matching the indices or all vertices of neuron with bodyid
        """
        if body_id in self.mesh_verts1.keys():
            return (
                self.mesh_verts1[body_id][indices]
                if indices
                else self.mesh_verts1[body_id]
            )
        elif body_id in self.mesh_verts2.keys():
            return (
                self.mesh_verts2[body_id][indices]
                if indices
                else self.mesh_verts2[body_id]
            )
        raise ValueError("bodyid in neither class-owned mesh dict")

    def get_meshneuron(self, bodyid: int) -> MeshNeuron:
        if bodyid in self.id_meshobj_map_a: return self.id_meshobj_map_a[bodyid]
        elif bodyid in self.id_meshobj_map_b: return self.id_meshobj_map_b[bodyid]
        raise ValueError("bodyid in neither meshobj map loaded")

    def adjacent_vertex_indices(
        self, body_id_a: int, body_id_b: int, threshold_native: float, *args, **kwargs
    ) -> tuple[np.ndarray, np.ndarray]:
        """Find vertex indices near a vertex in the opposing mesh.

        ``threshold_nm`` is converted to native units before searching. A
        KDTree is built for each mesh, and each vertex is queried only against
        the other mesh. A vertex qualifies when its nearest neighbor is
        strictly closer than the converted threshold.

        Args:
            vertices_a: First mesh's vertex coordinates, shaped ``(n, 3)``.
            vertices_b: Second mesh's vertex coordinates, shaped ``(m, 3)``.
            threshold_nm: Exclusive maximum distance, in coordinate-native units. Must be finite and
                non-negative.

        Returns:
            A pair ``(indices_a, indices_b)`` of one-dimensional integer arrays.
            ``indices_a`` indexes qualifying vertices in ``self.mesh_verts1[body_id_a]`` and
            ``indices_b`` indexes qualifying vertices in ``mesh_verts2[body_id_b]``. The
            indices are ordered by their original positions. Both arrays are
            empty when either mesh is empty or no vertices qualify.

        Raises:
            ValueError: If an input is not a finite ``(n, 3)`` array, or if
                ``threshold_nm`` is negative or non-finite.
            TypeError: If ``threshold_nm`` is not numeric.
        """

        # This is the core geometric gate for the pipeline: each mesh is queried
        # against the other with a nearest-neighbor threshold to find vertices that
        # are close enough to count as a contact candidate.
        vertices_a = self.get_vertices(body_id_a)
        vertices_b = self.get_vertices(body_id_b)

        for name, vertices in (("vertices_a", vertices_a), ("vertices_b", vertices_b)):
            if vertices.ndim != 2 or vertices.shape[1] != 3:
                raise ValueError(f"{name} must have shape (n_vertices, 3)")
            if not np.isfinite(vertices).all():
                raise ValueError(f"{name} must contain only finite coordinates")

        if not np.isfinite(threshold_native) or threshold_native < 0:
            raise ValueError("threshold must be finite and non-negative")

        # No cross-array matches are possible if either mesh has no vertices.
        if len(vertices_a) == 0 or len(vertices_b) == 0:
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)

        # Build one spatial index per mesh; each query below searches only the other mesh.
        tree_a = self.meshtrees1[body_id_a]
        tree_b = self.meshtrees2[body_id_b]

        # For each A vertex, find its nearest B vertex; the distance bound avoids
        # searching for matches beyond the cutoff (those distances are returned as inf).
        distance_a, _ = tree_b.query(
            vertices_a, k=1, distance_upper_bound=threshold_native
        )

        # Repeat in the opposite direction so qualifying vertices from both meshes are kept.
        distance_b, _ = tree_a.query(
            vertices_b, k=1, distance_upper_bound=threshold_native
        )

        # A finite nearest-neighbor distance means that vertex found a match within threshold.
        return np.flatnonzero(np.isfinite(distance_a)), np.flatnonzero(
            np.isfinite(distance_b)
        )

    def count_contact_vertices_by_voxel(
        self,
        body_id_a: int,
        body_id_b: int,
        adj_verts_idx: tuple[np.ndarray, np.ndarray],
        resolution_nm: float,
    ) -> tuple[dict[tuple[int, int, int], int], int]:
        """Count shared-voxel vertex support as a contact proxy.

        Each input point cloud is binned independently into cubic voxels whose
        grid is anchored at the coordinate origin. Binning uses
        ``floor(point / resolution)``, so negative coordinates map to negative
        voxel indices. For every voxel occupied by both clouds, the result
        stores the smaller of their two vertex counts. The sum is a
        vertex-count proxy, not a calibrated contact area; it is sensitive to
        mesh sampling density.

        Args:
            nearby_vertices: The pair of point arrays returned by
                :meth:`adjacent_vertices`.
            resolution_nm: Required cubic voxel side length, in nm. It is
                converted to native units before binning.

        Returns:
            A pair ``(voxel_min_counts, total_score)``. ``voxel_min_counts``
            maps integer ``(ix, iy, iz)`` voxel indices to positive minimum
            vertex counts for voxels occupied by both clouds. ``total_score``
            is the sum of all minimum counts, in unweighted vertices.

        Raises:
            ValueError: If the input is not a pair of finite ``(n, 3)`` arrays
                or if ``resolution_nm`` is not finite and strictly positive.
            TypeError: If ``resolution_nm`` is not numeric.
        """
        resolution = self.get_native_units(
            resolution_nm
        )  # Convert resolution (nm) to native units

        try:
            resolution = float(resolution)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "resolution must be finite and strictly positive"
            ) from error
        if not np.isfinite(resolution) or resolution <= 0:
            raise ValueError("resolution must be finite and strictly positive")

        # The voxel score is a geometric proxy, not a true area measurement. It
        # bins nearby vertices into small cubes and records the minimum count in any
        # cube shared by both meshes, which is a useful summary of how tightly the
        # contact region is sampled.
        point_clouds = []
        for name, points in zip(
            ("vertices_a", "vertices_b"),
            (
                self.mesh_verts1[body_id_a][adj_verts_idx[0]],
                self.mesh_verts2[body_id_b][adj_verts_idx[1]],
            ),
        ):
            try:
                array = np.asarray(points, dtype=float)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{name} must be a numeric point array") from error
            if array.ndim != 2 or array.shape[1] != 3:
                raise ValueError(f"{name} must have shape (n_vertices, 3)")
            if not np.isfinite(array).all():
                raise ValueError(f"{name} must contain only finite coordinates")
            point_clouds.append(array)

        voxel_counts = []
        for points in point_clouds:
            # Floor-based indices provide a stable origin-aligned grid, including for negatives.
            voxel_indices, counts = np.unique(
                np.floor(points / resolution).astype(np.int64),
                axis=0,
                return_counts=True,
            )
            voxel_counts.append(
                {
                    tuple(index): int(count)
                    for index, count in zip(voxel_indices, counts)
                }
            )

        counts_a, counts_b = voxel_counts

        # The arrays contain independently nearby vertices, not paired matches.
        voxel_min_counts = {
            voxel_idx: min(count, counts_b[voxel_idx])
            for voxel_idx, count in counts_a.items()
            if voxel_idx in counts_b
        }

        # The total score is the sum of all minimum counts across all voxels.
        total_score = sum(voxel_min_counts.values())
        return voxel_min_counts, total_score

    def triangle_patch_area_nm2(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        adjacent_indices: np.ndarray,
    ) -> float:
        """Return the area of fully selected triangles in one mesh, in nm².

        A triangle contributes only when all three of its vertex indices are
        present in ``adjacent_indices``. To estimate a two-mesh patch, call
        this method once per mesh and combine the returned areas as needed.
        """
        try:
            base_res = float(self.base_res)
        except (TypeError, ValueError) as error:
            raise ValueError("base_res must be finite and strictly positive") from error
        if not np.isfinite(base_res) or base_res <= 0:
            raise ValueError("base_res must be finite and strictly positive")

        # The triangle-patch area is the geometric footprint of the contact region.
        # We only keep triangles whose three vertices all lie in the nearby subset,
        # which isolates the mesh patch that is actually inside the thresholded
        # contact zone rather than the entire neuron surface.
        vertices = np.asarray(vertices)
        faces = np.asarray(faces)
        adjacent_indices = np.asarray(adjacent_indices)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError("vertices must have shape (n_vertices, 3)")
        if not np.issubdtype(vertices.dtype, np.number) or np.issubdtype(
            vertices.dtype,
            np.complexfloating,
        ):
            raise ValueError("vertices must be real numeric coordinates")
        if not np.isfinite(vertices).all():
            raise ValueError("vertices must contain only finite coordinates")
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError("faces must have shape (n_faces, 3)")
        if not np.issubdtype(faces.dtype, np.integer):
            raise ValueError("faces must contain integer vertex indices")
        if faces.size and (faces.min() < 0 or faces.max() >= len(vertices)):
            raise ValueError("faces contain out-of-range vertex indices")
        if adjacent_indices.ndim != 1 or not np.issubdtype(
            adjacent_indices.dtype,
            np.integer,
        ):
            raise ValueError("adjacent_indices must be a one-dimensional integer array")
        if adjacent_indices.size and (
            adjacent_indices.min() < 0 or adjacent_indices.max() >= len(vertices)
        ):
            raise ValueError("adjacent_indices contain out-of-range values")

        # Build a boolean mask that marks whether each mesh vertex is in the
        # thresholded nearby set. A face contributes only if all three of its
        # vertices are marked as adjacent, so the surface area reflects the actual
        # contact patch rather than every face touching the neuron.
        adjacent_mask = np.zeros(len(vertices), dtype=bool)
        adjacent_mask[adjacent_indices] = True
        adjacent_faces = faces[adjacent_mask[faces].all(axis=1)]
        if adjacent_faces.size == 0:
            return 0.0

        # Each triangle's contribution is computed from the cross product of two
        # edge vectors; summing these magnitudes gives the total patch area in the
        # native coordinate system before converting to nm^2.
        triangles = vertices[adjacent_faces].astype(float, copy=False)
        cross_products = np.cross(
            triangles[:, 1] - triangles[:, 0],
            triangles[:, 2] - triangles[:, 0],
        )
        patch_area = float(np.linalg.norm(cross_products, axis=1).sum() / 2.0)
        if not np.isfinite(patch_area):
            raise ValueError("Adjacent triangle area is not finite")
        return patch_area * base_res**2

    def boxes_overlap(self, body_id_a: int, body_id_b: int, margin: float) -> bool:
        """Check if two AABBs are within margin distance along all 3 axes."""
        min_a, max_a = self.meshbounds1[body_id_a]
        min_b, max_b = self.meshbounds2[body_id_b]
        if (min_a[0] - margin > max_b[0]) or (min_b[0] - margin > max_a[0]):
            return False
        if (min_a[1] - margin > max_b[1]) or (min_b[1] - margin > max_a[1]):
            return False
        if (min_a[2] - margin > max_b[2]) or (min_b[2] - margin > max_a[2]):
            return False
        return True

    def get_aabb_pair_batches(
        self,
        mesh_ids_a: Sequence[int],
        mesh_ids_b: Sequence[int],
        *,
        same_type: bool,
        threshold_native: float,
        batch_size: int,
    ) -> Iterator[list[tuple[int, int]]]:
        """Yield bounded groups of pairs whose existing AABBs overlap.

        Args:
            comparison: Preloaded comparison object providing mesh bounds.
            mesh_ids_a: Body IDs in the first mesh set.
            mesh_ids_b: Body IDs in the second mesh set.
            same_directory: Use unique unordered pairs for a self-comparison.
            threshold_native: Bounding-box margin in mesh-native units.
            batch_size: Maximum number of candidate pairs yielded at once.
                (usually take e.g. max(run_config.workers * 4, 1) )
        Yields:
            Batches of body-ID pairs that pass the existing AABB test.
        """
        ordered_a = sorted(mesh_ids_a)
        if same_type:
            possible_pairs = combinations(ordered_a, 2)
        else:
            possible_pairs = product(ordered_a, sorted(mesh_ids_b))

        batch: list[tuple[int, int]] = []
        # The expensive mesh-comparison work is only worth scheduling for pairs whose
        # axis-aligned bounding boxes already overlap in the native coordinate frame.
        # This cheap pruning step avoids submitting a large number of irrelevant jobs to
        # the thread pool while still preserving the exact geometry checks later.
        for body_id_a, body_id_b in possible_pairs:
            # Reuse NeuronComp's precomputed bounds and pruning rule before scheduling work.
            if not self.boxes_overlap(body_id_a, body_id_b, threshold_native):
                continue
            batch.append((body_id_a, body_id_b))
            if len(batch) == batch_size:
                yield batch
                batch = []
        if batch:
            yield batch
            
    def vertex_span_surface_area(
        self,
        body_id_a: int,
        body_id_b: int,
        indices_a: np.ndarray,
        indices_b: np.ndarray,
        k_ring: int = 6,
        weight_by_contact_neighbors: bool = True,
    ) -> tuple[np.float64, np.float64]:
        """Estimate the surface area (in nm²) spanned by selected vertices for each neuron.

        Uses the prebuilt full-mesh KDTrees (``self.meshtrees1`` and
        ``self.meshtrees2``) to estimate the local 1-ring edge length around
        each selected vertex. On a triangulated 2-manifold, each vertex dual
        cell spans two equilateral-equivalent triangles of area
        ``(sqrt(3) / 2) * l_i^2``.

        Args:
            body_id_a: Neuron body ID in ``self.mesh_verts1``.
            body_id_b: Neuron body ID in ``self.mesh_verts2``.
            indices_a: 1D integer array of vertex indices for ``body_id_a``.
            indices_b: 1D integer array of vertex indices for ``body_id_b``.
            k_ring: Number of nearest mesh neighbors used to estimate local
                mesh spacing (default 6 corresponds to the standard 1-ring in
                a triangular mesh).
            weight_by_contact_neighbors: If True, scales each vertex's dual
                area by the fraction of its ``k_ring`` mesh neighbors that are
                also present in the selected index set. This suppresses
                isolated single-vertex touches and mimics requiring complete
                surface patches.

        Returns:
            A tuple ``(area_a_nm2, area_b_nm2)`` with the estimated surface
            area for ``body_id_a`` and ``body_id_b`` in nm².
        """
        if not np.isfinite(self.base_res) or self.base_res <= 0:
            raise ValueError("base_res must be finite and strictly positive")
        if k_ring < 1:
            raise ValueError("k_ring must be at least 1")

        areas_nm2: list[np.float64] = []
        specs = (
            (
                "mesh_a",
                self.mesh_verts1[body_id_a],
                self.meshtrees1[body_id_a],
                indices_a,
            ),
            (
                "mesh_b",
                self.mesh_verts2[body_id_b],
                self.meshtrees2[body_id_b],
                indices_b,
            ),
        )

        for name, full_verts, tree, idx in specs:
            idx = np.asarray(idx)
            if idx.ndim != 1 or (
                idx.size > 0 and not np.issubdtype(idx.dtype, np.integer)
            ):
                raise ValueError(f"{name} indices must be a 1D integer array")

            # Empty selection or mesh with < 2 vertices cannot span an area
            if idx.size == 0 or len(full_verts) < 2:
                areas_nm2.append(np.float64(0.0))
                continue

            if idx.min() < 0 or idx.max() >= len(full_verts):
                raise ValueError(f"{name} indices contain out-of-range values")

            # Deduplicate indices via a boolean mask over the full vertex array
            contact_mask = np.zeros(len(full_verts), dtype=bool)
            contact_mask[idx] = True
            unique_idx = np.flatnonzero(contact_mask)
            selected_verts = full_verts[unique_idx]

            # Query k_ring + 1 because k=1 is the vertex itself (distance 0)
            k_query = min(k_ring + 1, len(full_verts))
            dists, nbr_indices = tree.query(selected_verts, k=k_query)

            # Drop the self-match column (index 0)
            nbr_dists = np.asarray(dists[:, 1:], dtype=float)
            nbr_idx = np.asarray(nbr_indices[:, 1:], dtype=np.intp)

            # Mean local edge length l_i in native units for each contact vertex
            mean_edge_native = nbr_dists.mean(axis=1)

            # Barycentric dual cell area per vertex: 2 * (sqrt(3)/4) * l_i^2
            dual_areas_native: np.float64 = (np.sqrt(3.0) / 2.0) * np.square(mean_edge_native)

            if weight_by_contact_neighbors:
                # Fraction of 1-ring neighbors that are also part of the contact set
                in_patch_fraction = np.float64(contact_mask[nbr_idx].mean(axis=1))
                dual_areas_native *= in_patch_fraction

            area_nm2 = np.float64(dual_areas_native.sum() * (self.base_res**2))
            areas_nm2.append(area_nm2)

        return areas_nm2[0], areas_nm2[1]

    def compare_pair_in_memory(
        self,
        body_id_a: int,
        body_id_b: int,
        threshold_nm: float,
        voxel_size_nm: float,
        analysis_criteria: list[str]
    ) -> dict[str, Any]:
        """Return the shared-voxel score and minimum vertex-span area for one pair.

        ``threshold_native`` is expressed in mesh coordinate units;
        ``voxel_size_nm`` is converted from nanometers by the existing voxel
        counting method. The reported area is the smaller of the two
        vertex-span estimates, one from each neuron, in square nanometers.

        Returns:
            First body ID, second body ID, shared-voxel score, and estimated
            minimum contact area in nm².
        """
        threshold_native = self.get_native_units(threshold_nm)
        indices_a, indices_b = self.adjacent_vertex_indices(
            body_id_a, body_id_b, threshold_native
        )
        
        if not analysis_criteria: raise ValueError("No valid analysis criteria provided.")
        res = {}
        if "shared_voxel_score" in analysis_criteria:
            voxel_min_counts, total_contact_score = self.count_contact_vertices_by_voxel(
                body_id_a=body_id_a,
                body_id_b=body_id_b,
                adj_verts_idx=(indices_a, indices_b),
                resolution_nm=voxel_size_nm,
            )
            res.update({"total_contact_score": total_contact_score})
        if "min_vertex_span_area" in analysis_criteria:
            a = self.vertex_span_surface_area(body_id_a, body_id_b, indices_a, indices_b)
            res.update({"min_area": min(a)})
            res.update({"area_a": a[0]})
            res.update({"area_b": a[1]})
            
        if "min_vertex_span_area_frac" in analysis_criteria:
            # PRECONDITION: WATERTIGHT MESH
            area_a, area_b = self.vertex_span_surface_area(body_id_a, body_id_b, indices_a, indices_b)
            total_a, total_b = self.get_meshneuron(body_id_a).trimesh.area*(self.base_res**2), self.get_meshneuron(body_id_b).trimesh.area*(self.base_res**2)
            a_frac = area_a / total_a
            b_frac = area_b / total_b
            min_area_frac = min(a_frac, b_frac)
            res.update({"min_area_frac": min_area_frac})
            res.update({"area_frac_a": a_frac})
            res.update({"area_frac_b": b_frac})  
            
        if "min_frac_adj_verts" in analysis_criteria:
            frac_adj_a = len(indices_a) / len(self.mesh_verts1[body_id_a]) if len(self.mesh_verts1[body_id_a]) > 0 else 0
            frac_adj_b = len(indices_b) / len(self.mesh_verts2[body_id_b]) if len(self.mesh_verts2[body_id_b]) > 0 else 0
            min_frac_adj = min(frac_adj_a, frac_adj_b)
            res.update({"min_frac_adj": min_frac_adj})
            res.update({"frac_adj_a": frac_adj_a})
            res.update({"frac_adj_b": frac_adj_b})
            
        if "save_adj_vertices" in analysis_criteria:
            res.update({"adj_vertices_a": self.mesh_verts1[body_id_a][indices_a]})
            res.update({"adj_vertices_b": self.mesh_verts2[body_id_b][indices_b]})
            
        if "mesh_density" in analysis_criteria:
            # PRECONDITION: WATERTIGHT MESH
            dens_a = self.id_meshobj_map_a[body_id_a].trimesh.density
            dens_b = self.id_meshobj_map_b[body_id_b].trimesh.density
            res.update({"mesh_density_a": dens_a, "mesh_density_b": dens_b})
        
        
        return res
