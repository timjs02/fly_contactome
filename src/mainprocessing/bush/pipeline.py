from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from navis import MeshNeuron, NeuronList
from navis.interfaces.neuprint import Client
from neuprint import fetch_synapses

import preprocessing as preproc
from config import RunConfig
from mainprocessing.bush.analysis import BushesamongTrees
from mainprocessing.bush.splines import build_splines, strip_soma_and_cbf_geodesic
from postprocessing.reporting.export import _timestamped_path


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
        - bush_analysis: initialized `BushesamongTrees` analyzer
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

    outdir = _timestamped_path(results_path / "dm4_other_splinal")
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
        lbl: preproc.fetch_meshes_via_neuprint(client, bidlist, lod=lod)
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
    bush_analysis = BushesamongTrees(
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
