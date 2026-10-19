import argparse
import asyncio
from getpass import getpass
from itertools import combinations
import logging
import math
from pathlib import Path
import re
from typing import Sequence

from my_methods import NeuronProcessing
import preproc
import postproc


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANNOTATIONS = PROJECT_ROOT / "data/body-annotations-male-cns-v1.0-minconf-0.5.feather"
DEFAULT_MESH_DIRECTORY = PROJECT_ROOT / "data/run2.0/meshes"
DEFAULT_OUTPUT_DIRECTORY = PROJECT_ROOT / "data/run2.0/exports"


def _finite_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a number") from error
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("must be finite")
    return parsed


def _positive_float(value: str) -> float:
    parsed = _finite_float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _nonnegative_float(value: str) -> float:
    parsed = _finite_float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def _safe_filename_part(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return cleaned or "neuron_type"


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

    safe_type = _safe_filename_part(neuron_type)
    output_path = Path(output_directory) / safe_type / f"{safe_type}_{body_id_a}_{body_id_b}_contact.csv"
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
    ordered_ids = sorted({int(body_id) for body_id in body_ids})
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


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare all neuron-mesh pairs of one annotated neuron type."
    )
    parser.add_argument("--neuron-type", required=True, help="Neuron type to compare")
    parser.add_argument("--mesh-host", required=True, help="SFTP server hostname")
    parser.add_argument("--username", required=True, help="SFTP username")
    parser.add_argument("--remote-root", required=True, help="Remote root containing type subdirectories")
    parser.add_argument("--port", type=int, default=22, help="SFTP server port")
    parser.add_argument("--known-hosts", type=Path, help="Optional SSH known-hosts file")
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--mesh-directory", type=Path, default=DEFAULT_MESH_DIRECTORY)
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    parser.add_argument("--threshold-nm", type=_nonnegative_float, default=50.0)
    parser.add_argument("--voxel-size-nm", type=_positive_float, default=400.0)
    parser.add_argument("--base-resolution-nm", type=_positive_float, default=8.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    annotations = preproc.load_dataset(args.annotations, nan_check_columns=["type"])
    missing_columns = {"bodyId", "type"}.difference(annotations.columns)
    if missing_columns:
        raise ValueError(f"Annotation dataset is missing required columns: {sorted(missing_columns)}")
    body_ids = sorted(
        {
            int(body_id)
            for body_id in annotations.loc[
                annotations["type"] == args.neuron_type, "bodyId"
            ].dropna()
        }
    )
    if len(body_ids) < 2:
        logging.info("Fewer than two neurons found for type %r; nothing to compare", args.neuron_type)
        return 0

    password = getpass(f"SFTP password for {args.username}@{args.mesh_host}: ")
    downloaded_by_type = asyncio.run(
        preproc.fetch_mesh_via_sftp(
            {args.neuron_type: body_ids},
            remote_root=args.remote_root,
            local_root=args.mesh_directory,
            host=args.mesh_host,
            username=args.username,
            password=password,
            port=args.port,
            known_hosts=args.known_hosts,
        )
    )

    processing = NeuronProcessing(base_res=args.base_resolution_nm)
    exports = compare_downloaded_meshes(
        args.neuron_type,
        body_ids,
        downloaded_by_type[args.neuron_type],
        processing,
        args.output_directory,
        threshold_nm=args.threshold_nm,
        voxel_size_nm=args.voxel_size_nm,
    )
    logging.info("Finished: %d pair exports written", len(exports))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
