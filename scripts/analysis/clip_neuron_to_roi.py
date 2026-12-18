"""Fetch a neuron, subset it to a neuPrint ROI, and plot the result.

Run from the repository root, for example:

    python -m scripts.clip_neuron_to_roi \
        --body-id 123456789 --roi-name ME_R_layer_03

The ROI hull is built with ``NeuronProcessing.build_roi_hull``. Clipping uses
``clip_neuron_to_roi``, which retains in-ROI vertices/faces; it does not create
new triangles along the boundary. For a closed-solid Boolean intersection, use
``NeuronProcessing.intersect_neuron_with_roi`` and a watertight neuron mesh.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"
for import_path in (PROJECT_ROOT, SRC_DIRECTORY):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

import navis
import numpy as np
import plotly.graph_objects as go
import trimesh
from navis.interfaces.neuprint import fetch_mesh_neuron

from mainprocessing.anatomy.roi import NeuronProcessing, ROIHullResult
from preprocessing.neuprint_io import get_neuprint_client


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clip a neuPrint neuron to a fitted ROI hull."
    )
    parser.add_argument(
        "--body-id",
        type=int,
        required=True,
        help="neuPrint body ID of the neuron to fetch.",
    )
    parser.add_argument(
        "--roi-name",
        help=(
            "Exact ROI name from the selected neuPrint dataset, e.g. ME_R_layer_03. "
            "If omitted, the NeuronProcessing ROI selector prompts for one."
        ),
    )
    parser.add_argument(
        "--dataset",
        default="male-cns:v1.0",
        help="neuPrint dataset name (default: male-cns:v1.0).",
    )
    parser.add_argument(
        "--token-file",
        type=Path,
        default=PROJECT_ROOT / "token.txt",
        help="Path to the local neuPrint token file (default: repository token.txt).",
    )
    parser.add_argument(
        "--base-resolution-nm",
        type=float,
        default=8.0,
        help="Nanometers per native mesh coordinate unit (default: 8).",
    )
    return parser.parse_args(argv)


def _surface_area_nm2(mesh: navis.MeshNeuron, base_resolution_nm: float) -> float:
    """Measure a MeshNeuron's surface and convert native units squared to nm²."""
    trimesh_mesh = mesh.trimesh
    return float(trimesh_mesh.area) * base_resolution_nm**2


def _add_mesh_trace(
    figure: go.Figure,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    name: str,
    color: str,
    opacity: float,
) -> None:
    if len(vertices) == 0 or len(faces) == 0:
        return
    figure.add_trace(
        go.Mesh3d(
            x=vertices[:, 0],
            y=vertices[:, 1],
            z=vertices[:, 2],
            i=faces[:, 0],
            j=faces[:, 1],
            k=faces[:, 2],
            name=name,
            color=color,
            opacity=opacity,
            flatshading=True,
            hoverinfo="skip",
        )
    )


def _make_comparison_figure(
    initial_neuron: navis.MeshNeuron,
    clipped_neuron: navis.MeshNeuron,
    roi_hull: trimesh.Trimesh,
    *,
    body_id: int,
    roi_name: str,
) -> go.Figure:
    figure = go.Figure()
    _add_mesh_trace(
        figure,
        np.asarray(roi_hull.vertices),
        np.asarray(roi_hull.faces),
        name=f"{roi_name} hull",
        color="#4C9BE8",
        opacity=0.18,
    )
    _add_mesh_trace(
        figure,
        np.asarray(initial_neuron.vertices),
        np.asarray(initial_neuron.faces),
        name=f"Initial neuron {body_id}",
        color="#89939F",
        opacity=0.30,
    )
    _add_mesh_trace(
        figure,
        np.asarray(clipped_neuron.vertices),
        np.asarray(clipped_neuron.faces),
        name="Neuron subset inside ROI",
        color="#F28E2B",
        opacity=0.95,
    )
    figure.update_layout(
        title=f"Neuron {body_id} clipped to {roi_name}",
        scene={
            "xaxis_title": "X (native units)",
            "yaxis_title": "Y (native units)",
            "zaxis_title": "Z (native units)",
            "aspectmode": "data",
        },
        legend={"itemsizing": "constant"},
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
    )
    return figure


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.body_id <= 0:
        raise ValueError("--body-id must be a positive integer")
    if args.base_resolution_nm <= 0:
        raise ValueError("--base-resolution-nm must be positive")

    client = get_neuprint_client(tok_path=str(args.token_file), ds=args.dataset)
    processing = NeuronProcessing(
        base_res=args.base_resolution_nm,
        client=client,
    )

    roi_name = args.roi_name or processing.select_roi()

    # Fetch one highest-detail mesh; neuPrint returns a NeuronList.
    fetched_neurons = fetch_mesh_neuron(
        args.body_id,
        client=client,
        lod=0,
        missing_mesh="raise",
        parallel=False,
    )
    if len(fetched_neurons) != 1:
        raise RuntimeError(
            f"Expected one neuron mesh for body ID {args.body_id}, "
            f"received {len(fetched_neurons)}."
        )
    initial_neuron = fetched_neurons[0]

    roi_result: ROIHullResult = processing.build_roi_hull(roi_name)
    clipped_neuron = processing.clip_neuron_to_roi(initial_neuron, roi_result)

    initial_area_nm2 = _surface_area_nm2(
        initial_neuron, processing.base_res
    )
    clipped_area_nm2 = _surface_area_nm2(
        clipped_neuron, processing.base_res
    )
    print(f"Neuron body ID: {args.body_id}")
    print(f"ROI layer: {roi_result.roi_name}")
    print(
        "Initial neuron surface area: "
        f"{initial_area_nm2:,.2f} nm²"
    )
    print(
        "Clipped subset surface area: "
        f"{clipped_area_nm2:,.2f} nm²"
    )
    if initial_area_nm2 > 0:
        print(
            "Clipped/initial surface area: "
            f"{clipped_area_nm2 / initial_area_nm2:.2%}"
        )
    if len(clipped_neuron.faces) == 0:
        print("The selected ROI contains no neuron faces to display.")

    figure = _make_comparison_figure(
        initial_neuron,
        clipped_neuron,
        roi_result.fit.mesh,
        body_id=args.body_id,
        roi_name=roi_result.roi_name,
    )
    figure.show()


if __name__ == "__main__":
    main()
