from email.iterators import body_line_iterator
from networkx.algorithms.coloring.equitable_coloring import procedure_P
import argparse
import asyncio
from getpass import getpass
from itertools import combinations
import logging
import math
from pathlib import Path
import re
from typing import Sequence
from navis.interfaces import neuprint as neu

from my_methods import NeuronProcessing
import preproc
import postproc


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANNOTATIONS = PROJECT_ROOT / "data/body-annotations-male-cns-v1.0-minconf-0.5.feather"
DEFAULT_MESH_DIRECTORY = PROJECT_ROOT / "data/run2.0/meshes"
DEFAULT_OUTPUT_DIRECTORY = PROJECT_ROOT / "data/run2.0/exports"

def compare_mesh_pair(
    neuron_type: str,
    body_id_a: int,
    body_id_b: int,
    vertices_a,
    vertices_b,
    processing: NeuronProcessing,
    output_directory: str | Path,
    threshold_nm: float = 50.0,
    voxel_size_nm: float = 400.0,
) -> Path:
    """Compare one unordered mesh pair and export its tagged records."""
    if body_id_a == body_id_b:
        raise ValueError("A neuron cannot be compared with itself")
    if body_id_a > body_id_b:
        body_id_a, body_id_b = body_id_b, body_id_a
        vertices_a, vertices_b = vertices_b, vertices_a

    adjacent_vertices = processing.adjacent_vertices(
        vertices_a,
        vertices_b,
        threshold_nm=threshold_nm,
    )
    voxel_counts = processing.count_contact_vertices_by_voxel(
        adjacent_vertices,
        resolution_nm=voxel_size_nm,
    )

    #safe_type = _safe_filename_part(neuron_type)
    output_path = Path(output_directory) / f"{neuron_type}_comp / f"{body_id_a}_{body_id_b}_contact.csv"
    return postproc.export_voxel_counts(
        voxel_counts,
        output_path,
        adjacent_vertices=adjacent_vertices,
        neuron_ids=(body_id_a, body_id_b),
        voxel_size=processing.get_native_units(voxel_size_nm),
    )


def compare_downloaded_meshes(
    neuron_type: str,
    body_ids: Sequence[int],
    mesh_paths: dict[int, str],
    processing: NeuronProcessing,
    output_directory: str | Path,
    threshold_nm: float = 50.0,
    voxel_size_nm: float = 400.0,
) -> list[Path]:
    """Compare all unique pairs while keeping at most two meshes in memory."""
    ordered_ids = sorted({body_id for body_id in body_ids})
    missing_ids = [body_id for body_id in ordered_ids if body_id not in mesh_paths]
    if missing_ids:
        raise ValueError(f"Downloaded mesh paths missing body IDs: {missing_ids}")

    exports = []
    for index_a, body_id_a in enumerate(ordered_ids[:-1]):
        vertices_a = preproc.load_obj_vertices(mesh_paths[body_id_a])
        for body_id_b in ordered_ids[index_a + 1 :]:
            vertices_b = preproc.load_obj_vertices(mesh_paths[body_id_b])
            output_path = compare_mesh_pair(
                neuron_type,
                body_id_a,
                body_id_b,
                vertices_a,
                vertices_b,
                processing,
                output_directory,
                threshold_nm=threshold_nm,
                voxel_size_nm=voxel_size_nm,
            )
            exports.append(output_path)
            logging.info("Exported %s vs %s to %s", body_id_a, body_id_b, output_path)
    return exports

def main(argv: Sequence[str] | None = None) -> int:
    
    with open("../data/run2.0/Mi1_body_ids.txt") as fd: body_ids: list[int] = list(map(int, fd.readlines()))
    # type - mesh mapping
    ntmap: dict[str, list[int]] = {
        "Mi1_meshes": body_ids
    }

    with open("../serverconfig.txt") as fd: 
        lines = fd.readlines()
        hostip = lines[1]
        usn = lines[0]
            
    
    # get meshes 
    dl = await preproc.fetch_mesh_via_sftp(
        ntmap,
        host=hostip,
        port=22,
        username=usn,
        password=getpass("SFTP password: "),
        remote_root="/home/emil/data16/connectomics/malecns/neuron_meshes/v1.0",
        local_root="../tests/meshes"
        )



    # neuprint access token path
    token_path = "../data/token.txt"

    # set up class
    with open(token_path) as fd: tok = fd.read().strip()
    ncl = neu.Client(server="https://neuprint.janelia.org", dataset="male-cns:v1.0", token=tok)
    nc = NeuronProcessing()

    out_local = "../data/run2.0/"
    nt = "Mi1"

    exports = compare_downloaded_meshes(neuron_type=nt, body_ids= , mesh_paths= processing=nc)

    logging.info("Finished: %d pair exports written", len(exports))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
