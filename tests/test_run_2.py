import csv
import importlib.util
from pathlib import Path
import re
import sys

import pytest

CONTACTOME_DIR = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = CONTACTOME_DIR / "src"
if str(CONTACTOME_DIR) not in sys.path:
    sys.path.insert(0, str(CONTACTOME_DIR))
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

SCRIPT_PATH = SRC_DIRECTORY / "run_2.0.py"
SPEC = importlib.util.spec_from_file_location("run_2_0", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
run_2 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_2)


def test_compare_downloaded_meshes_exports_each_unique_pair_once(tmp_path):
    mesh_paths = {}
    for body_id, offset in ((1, 0.0), (2, 0.1), (3, 0.2)):
        mesh_path = tmp_path / f"{body_id}.obj"
        mesh_path.write_text(
            "".join(
                f"v {x + offset} {y + offset} {z + offset}\n"
                for x, y, z in (
                    (1.0, 1.0, 1.0),
                    (2.0, 1.0, 1.0),
                    (1.0, 2.0, 1.0),
                )
            ) + "f 1 2 3\n",
            encoding="utf-8",
        )
        mesh_paths[body_id] = str(mesh_path)

    exports = run_2.compare_downloaded_meshes(
        "L1",
        [3, 1, 2, 2],
        mesh_paths,
        run_2.NeuronProcessing(base_res=1.0),
        tmp_path / "exports",
        threshold_nm=1.0,
        voxel_size_nm=10.0,
    )

    assert [path.name.split("_contact_")[0] for path in exports] == [
        "L1_1_2", "L1_1_3", "L1_2_3"
    ]
    assert all(
        re.fullmatch(r"L1_[1-3]_[1-3]_contact_\d{8}_\d{6}_\d{6}\.csv", path.name)
        for path in exports
    )
    with exports[0].open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["record_type"] for row in rows] == [
        "adjacent_vertex", "adjacent_vertex", "adjacent_vertex",
        "adjacent_vertex", "adjacent_vertex", "adjacent_vertex", "voxel", "summary"
    ]
    assert rows[-1]["total_score"] == "3"
    assert rows[-1]["contact_area_nm2"] == "0.5"


def test_compare_downloaded_meshes_reports_missing_mesh_paths(tmp_path):
    with pytest.raises(ValueError, match="missing body IDs"):
        run_2.compare_downloaded_meshes(
            "L1",
            [1, 2],
            {1: str(tmp_path / "1.obj")},
            run_2.NeuronProcessing(base_res=1.0),
            tmp_path / "exports",
        )


def test_argument_parser_requires_connection_and_type_settings():
    with pytest.raises(SystemExit):
        run_2.build_argument_parser().parse_args([])
