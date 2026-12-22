import navis
import numpy as np
import pandas as pd
import trimesh
from navis import MeshNeuron
from scipy.interpolate import splev, splprep
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import KDTree

from mainprocessing.bush.geometry import ColumnKey


def build_splines(df_pins: pd.DataFrame):
    """Build piecewise-linear splines from neuPrint column-pin data.

    Args:
        df_pins: DataFrame with ``hex1``, ``hex2``, ``hemi``, ``depth``, ``x``,
            ``y``, and ``z`` columns.

    Returns:
        A dictionary mapping ``(hex1, hex2, hemi)`` column keys to arrays of
        spline points. Columns with one pin are extended using a neighboring
        multi-pin spline when possible.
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
