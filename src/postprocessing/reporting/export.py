import csv
import json
import logging
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO)


def _timestamped_path(path: str | Path) -> Path:
	"""Insert a microsecond-resolution timestamp before a path's suffix.

	Args:
		path: Destination path whose stem and suffix are retained.

	Returns:
		The same directory and suffix with ``_YYYYMMDD_HHMMSS_ffffff`` appended
		to the stem.
	"""
	path = Path(path)
	timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
	return path.with_name(f"{path.stem}_{timestamp}{path.suffix}")


def export_voxel_counts(
	voxel_counts: tuple[Mapping[tuple[int, int, int], int], int],
	output_path: str | Path,
	*,
	adjacent_vertices: tuple[np.ndarray, np.ndarray],
	neuron_ids: tuple[int, int],
	voxel_size: float,
	contact_area_nm2: float | None = None,
) -> Path:
	"""Export adjacent vertices, voxel counts, and pair summary metrics.

	The output table has one row per adjacent vertex with
	``record_type="adjacent_vertex"``, one row per shared voxel with
	``record_type="voxel"``, and a final ``record_type="summary"`` row holding
	``total_score``. Voxel coordinates mark each voxel's lower corner and are
	calculated as ``voxel_index * voxel_size``. A timestamp is inserted into
	the output filename before the suffix, and parent directories are created
	as needed.

	Args:
		voxel_counts: The ``(voxel_min_counts, total_score)`` result returned by
			``count_contact_vertices_by_voxel``.
		output_path: Base destination with a ``.csv`` or ``.tsv`` suffix. The
			written filename receives an inserted timestamp but keeps this
			suffix.
		adjacent_vertices: Vertices selected for each neuron, in the same order
			as ``neuron_ids``.
		neuron_ids: The two non-negative integer body IDs identifying the
			compared neurons.
		voxel_size: Cubic voxel side length in the same native coordinate units
			as the mesh vertices; must be finite and strictly positive.

	Returns:
		The timestamped path to the written table.

	Raises:
		ValueError: If the result, pair data, path suffix, voxel size, voxel
			keys, counts, neuron IDs, or total score are invalid.
		TypeError: If ``output_path`` is not path-like.
	"""
	if not isinstance(voxel_counts, tuple) or len(voxel_counts) != 2:
		raise ValueError("voxel_counts must be a (voxel_min_counts, total_score) pair")
	voxel_min_counts, total_score = voxel_counts
	if not isinstance(voxel_min_counts, Mapping):
		raise ValueError("voxel_min_counts must be a mapping of voxel indices to counts")
	if not isinstance(adjacent_vertices, tuple) or len(adjacent_vertices) != 2:
		raise ValueError("adjacent_vertices must be a pair of point arrays")
	if (
		not isinstance(neuron_ids, tuple)
		or len(neuron_ids) != 2
		or any(
			isinstance(body_id, (bool, np.bool_))
			or not isinstance(body_id, (int, np.integer))
			or body_id < 0
			for body_id in neuron_ids
		)
	):
		raise ValueError("neuron_ids must be a pair of non-negative integer body IDs")
	if (
		isinstance(total_score, (bool, np.bool_))
		or not isinstance(total_score, (int, np.integer))
		or total_score < 0
	):
		raise ValueError("total_score must be a non-negative integer")
	if isinstance(voxel_size, (bool, np.bool_)):
		raise ValueError("voxel_size must be finite and strictly positive")
	try:
		voxel_size = float(voxel_size)
	except (TypeError, ValueError) as error:
		raise ValueError("voxel_size must be finite and strictly positive") from error
	if not np.isfinite(voxel_size) or voxel_size <= 0:
		raise ValueError("voxel_size must be finite and strictly positive")
	if contact_area_nm2 is not None:
		if isinstance(contact_area_nm2, (bool, np.bool_)):
			raise ValueError("contact_area_nm2 must be finite and non-negative")
		try:
			contact_area_nm2 = float(contact_area_nm2)
		except (TypeError, ValueError) as error:
			raise ValueError("contact_area_nm2 must be finite and non-negative") from error
		if not np.isfinite(contact_area_nm2) or contact_area_nm2 < 0:
			raise ValueError("contact_area_nm2 must be finite and non-negative")

	point_arrays = []
	for name, points in zip(("vertices_a", "vertices_b"), adjacent_vertices):
		try:
			array = np.asarray(points, dtype=float)
		except (TypeError, ValueError) as error:
			raise ValueError(f"{name} must be a numeric point array") from error
		if array.ndim != 2 or array.shape[1] != 3:
			raise ValueError(f"{name} must have shape (n_vertices, 3)")
		if not np.isfinite(array).all():
			raise ValueError(f"{name} must contain only finite coordinates")
		point_arrays.append(array)

	path = Path(output_path)
	if path.suffix.lower() == ".csv":
		delimiter = ","
	elif path.suffix.lower() == ".tsv":
		delimiter = "\t"
	else:
		raise ValueError("output_path must have a .csv or .tsv suffix")
	path = _timestamped_path(path)

	rows = []
	body_id_a, body_id_b = (body_id for body_id in neuron_ids)
	for body_id, points in zip(neuron_ids, point_arrays):
		for point in points:
			rows.append(
				{
					"record_type": "adjacent_vertex",
					"neuron_a_body_id": body_id_a,
					"neuron_b_body_id": body_id_b,
					"vertex_body_id": body_id,
					"vertex_x": float(point[0]),
					"vertex_y": float(point[1]),
					"vertex_z": float(point[2]),
					"voxel_corner_x": "",
					"voxel_corner_y": "",
					"voxel_corner_z": "",
					"min_vertex_count": "",
					"total_score": "",
					"contact_area_nm2": "",
				}
			)

	for voxel, count in voxel_min_counts.items():
		if (
			not isinstance(voxel, tuple)
			or len(voxel) != 3
			or any(isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)) for index in voxel)
		):
			raise ValueError("voxel keys must be three-integer tuples")
		if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count <= 0:
			raise ValueError("voxel counts must be positive integers")
		i, j, k = (index for index in voxel)
		rows.append(
			{
				"record_type": "voxel",
				"neuron_a_body_id": body_id_a,
				"neuron_b_body_id": body_id_b,
				"vertex_body_id": "",
				"vertex_x": "",
				"vertex_y": "",
				"vertex_z": "",
				"voxel_corner_x": i * voxel_size,
				"voxel_corner_y": j * voxel_size,
				"voxel_corner_z": k * voxel_size,
				"min_vertex_count": count,
				"total_score": "",
				"contact_area_nm2": "",
			}
		)
	rows.append(
		{
			"record_type": "summary",
			"neuron_a_body_id": body_id_a,
			"neuron_b_body_id": body_id_b,
			"vertex_body_id": "",
			"vertex_x": "",
			"vertex_y": "",
			"vertex_z": "",
			"voxel_corner_x": "",
			"voxel_corner_y": "",
			"voxel_corner_z": "",
			"min_vertex_count": "",
			"total_score": total_score,
			"contact_area_nm2": (
				contact_area_nm2 if contact_area_nm2 is not None else ""
			),
		}
	)

	path.parent.mkdir(parents=True, exist_ok=True)
	fieldnames = (
		"record_type",
		"neuron_a_body_id",
		"neuron_b_body_id",
		"vertex_body_id",
		"vertex_x",
		"vertex_y",
		"vertex_z",
		"voxel_corner_x",
		"voxel_corner_y",
		"voxel_corner_z",
		"min_vertex_count",
		"total_score",
		"contact_area_nm2",
	)
	with path.open("w", newline="", encoding="utf-8") as handle:
		writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter=delimiter)
		writer.writeheader()
		writer.writerows(rows)
	
	logging.info("Exported %s vs %s to %s", body_id_a, body_id_b, path)

	return path

#########################################
## Used in surface area runs
#########################################

def add_metadata(
	metadata: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
	"""Build a metadata dictionary with ``units`` defaulting to ``"nm"``."""
	meta: dict[str, Any] = {"units": "nm"}
	if metadata is not None:
		if not isinstance(metadata, Mapping):
			raise ValueError("metadata must be a mapping or None")
		for key, value in metadata.items():
			cleaned_key = str(key).strip()
			if not cleaned_key:
				raise ValueError("Metadata keys must be non-empty strings")
			if cleaned_key == "units":
				cleaned_units = str(value).strip()
				if not cleaned_units:
					raise ValueError("units must be a non-empty string")
				meta[cleaned_key] = cleaned_units
			else:
				meta[cleaned_key] = value

	return {"meta": meta}


def _records_to_dataframe(
	records: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> pd.DataFrame:
	"""Convert a records mapping or non-empty sequence of row mappings into a DataFrame."""
	if isinstance(records, Mapping):
		if all(
			isinstance(v, (list, tuple, np.ndarray, pd.Series)) for v in records.values()
		):
			lengths = {len(v) for v in records.values()}
			if len(lengths) == 1 and next(iter(lengths)) > 0:
				return pd.DataFrame({str(k): list(v) for k, v in records.items()})

		return pd.DataFrame([{"key": str(k), "value": v} for k, v in records.items()])

	if isinstance(records, Sequence) and not isinstance(records, (str, bytes)):
		if not records or not all(isinstance(row, Mapping) for row in records):
			raise ValueError("records sequence must contain non-empty row mappings")
		return pd.DataFrame([dict(row) for row in records])

	raise ValueError("records must be a mapping or a sequence of row mappings")


def _write_meta_json(
	results_path: Path,
	metadata: Mapping[str, Any] | None,
) -> Path:
	"""Write ``<results_stem>.meta.json`` alongside ``results_path`` with
	``results_output_path`` at the top level alongside ``meta``.
	"""
	if metadata is None:
		meta_section: dict[str, Any] = {}
	elif "meta" in metadata and isinstance(metadata["meta"], Mapping):
		meta_section = dict(metadata["meta"])
	else:
		meta_section = {k: v for k, v in metadata.items() if k != "results_output_path"}

	meta_payload: dict[str, Any] = {
		"meta": meta_section,
		"results_output_path": str(results_path.resolve()),
	}

	meta_path = results_path.with_name(f"{results_path.stem}.meta.json")
	meta_path.parent.mkdir(parents=True, exist_ok=True)
	with meta_path.open("w", encoding="utf-8") as handle:
		json.dump(meta_payload, handle, indent=2, default=str)
	return meta_path


def export_to_csv(
	records: Mapping[str, Any] | Sequence[Mapping[str, Any]],
	export_dir: str | Path,
	filename: str | Path,
	other_flags: dict[str, Any] | None = None,
	metadata: dict[str, Any] | None = None,
) -> Path:
	"""Export records to a timestamped CSV and write a companion ``<stem>.meta.json`` file."""
	resolved_export_dir = Path(export_dir).expanduser().resolve()
	is_valid_mapping = isinstance(records, Mapping)
	is_valid_row_seq = (
		isinstance(records, Sequence)
		and not isinstance(records, (str, bytes))
		and len(records) > 0
		and all(isinstance(row, Mapping) for row in records)
	)
	if not (is_valid_mapping or is_valid_row_seq):
		raise ValueError("records must be a non-empty mapping or sequence of row mappings")
	if not records:
		raise ValueError("records must contain at least one entry")
	if other_flags is not None and not isinstance(other_flags, Mapping):
		raise ValueError("other_flags must be a mapping or None")
	if metadata is not None and not isinstance(metadata, Mapping):
		raise ValueError("metadata must be a mapping or None")
	if isinstance(filename, (bool, bytes)):
		raise TypeError("filename must be a string or Path")

	try:
		filename_path = Path(filename)
	except (TypeError, ValueError) as error:
		raise TypeError("filename must be a string or Path") from error
	if filename_path.is_absolute():
		raise ValueError("filename must be relative to export_dir")
	if filename_path.suffix.lower() != ".csv":
		raise ValueError("filename must have a .csv suffix")
	if filename_path.name in ("", ".", ".."):
		raise ValueError("filename must name a CSV file")

	try:
		frame = _records_to_dataframe(records)
	except ValueError:
		raise
	except (TypeError, KeyError) as error:
		raise ValueError("records could not be converted to a CSV table") from error

	if frame.empty:
		raise ValueError("records must contain at least one row")

	if other_flags:
		for column_name, value in other_flags.items():
			name = str(column_name)
			if isinstance(value, (list, tuple, np.ndarray, pd.Series)):
				values = list(value)
				if len(values) != len(frame):
					raise ValueError(
						f"other_flags[{name!r}] has {len(values)} values; "
						f"expected {len(frame)}"
					)
			else:
				values = [value] * len(frame)
			frame[name] = values

	resolved_export_dir.mkdir(parents=True, exist_ok=True)
	output_path = _timestamped_path(resolved_export_dir / filename_path)
	output_path.parent.mkdir(parents=True, exist_ok=True)
	frame.to_csv(output_path, index=False)

	meta_path = _write_meta_json(output_path, metadata)
	logging.info("Exported records to %s and metadata to %s", output_path, meta_path)
	return output_path
