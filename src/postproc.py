import csv
import os
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote
import logging

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D
import plotly.graph_objects as go

# The post-processing layer turns raw per-pair geometry into human-readable
# reports, summary tables, and visualizations. The helper functions here are
# intentionally strict about validation so that generated CSVs and figures remain
# reproducible and easy to interpret.

def _timestamped_path(path: str | Path) -> Path:
	"""Insert a microsecond-resolution timestamp before a path's suffix.

	Args:
		path: Destination path whose stem and suffix are retained.

	Returns:
		The same directory and suffix with ``_YYYYMMDD_HHMMSS_ffffff`` appended
		to the stem.
	"""
	path = Path(path)
	timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
	return path.with_name(f"{path.stem}_{timestamp}{path.suffix}")

def _voxel_wireframe_geometry(
	voxel_indices: np.ndarray | None,
	voxel_size: float | None,
) -> tuple[np.ndarray, np.ndarray]:
	"""Return cube corners and wireframe segments for origin-aligned voxels.

	Each integer voxel index spans from ``index * voxel_size`` to
	``(index + 1) * voxel_size`` along every axis.

	Args:
		voxel_indices: Optional ``(n_voxels, 3)`` finite integer voxel indices.
		voxel_size: Voxel side length in the same coordinate units as the
			plotted points. Required when ``voxel_indices`` is provided and
			must be omitted otherwise.

	Returns:
		A pair ``(voxel_corners, segments)``. ``voxel_corners`` has shape
		``(8 * n_voxels, 3)`` and ``segments`` has shape
		``(12 * n_voxels, 2, 3)``. When no voxel indices are provided, both
		arrays are empty with shapes ``(0, 3)`` and ``(0, 2, 3)``.

	Raises:
		ValueError: If only one of ``voxel_indices`` and ``voxel_size`` is
			provided, ``voxel_size`` is not finite and strictly positive, or
			``voxel_indices`` is not a finite integer ``(n, 3)`` array.
	"""
	if voxel_indices is None:
		if voxel_size is not None:
			raise ValueError("voxel_indices are required when voxel_size is provided")
		return np.empty((0, 3)), np.empty((0, 2, 3))
	if voxel_size is None:
		raise ValueError("voxel_size is required when voxel_indices are provided")

	try:
		voxel_size = float(voxel_size)
	except (TypeError, ValueError) as error:
		raise ValueError("voxel_size must be finite and strictly positive") from error
	if not np.isfinite(voxel_size) or voxel_size <= 0:
		raise ValueError("voxel_size must be finite and strictly positive")

	try:
		indices = np.asarray(voxel_indices, dtype=float)
	except (TypeError, ValueError) as error:
		raise ValueError("voxel_indices must be an integer point array") from error
	if indices.size == 0:
		indices = indices.reshape(0, 3)
	if indices.ndim != 2 or indices.shape[1] != 3:
		raise ValueError("voxel_indices must have shape (n_voxels, 3)")
	if not np.isfinite(indices).all() or not np.equal(indices, np.floor(indices)).all():
		raise ValueError("voxel_indices must contain finite integer coordinates")

	corner_offsets = np.array(
		[
			[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
			[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
		],
		dtype=float,
	)
	edge_indices = np.array(
		[
			[0, 1], [1, 2], [2, 3], [3, 0],
			[4, 5], [5, 6], [6, 7], [7, 4],
			[0, 4], [1, 5], [2, 6], [3, 7],
		],
		dtype=int,
	)

	voxel_corners = indices[:, None, :] * voxel_size + corner_offsets[None, :, :] * voxel_size
	segments = voxel_corners[:, edge_indices, :].reshape(-1, 2, 3)
	return voxel_corners.reshape(-1, 3), segments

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

def plot_3d_points(
	points: np.ndarray | Mapping[str, np.ndarray],
	*,
	ax: Axes3D | None = None,
	colors: str | Sequence[str] | Mapping[str, str] | None = None,
	voxel_indices: np.ndarray | None = None,
	voxel_size: float | None = None,
	point_size: float = 1.0,
	alpha: float = 0.8,
	title: str | None = None,
	axis_labels: Sequence[str] = ("X", "Y", "Z"),
	equal_aspect: bool = True,
	elev: float = 30,
	azim: float = -60,
) -> tuple[Figure, Axes3D]:
	"""Plot one 3D point cloud or multiple labeled point clouds.

	Each point cloud must be a finite numeric array with shape ``(n, 3)``.
	Group labels, when supplied through a mapping, must be strings.
	``colors`` may be one color, a color sequence in group order, or a mapping
	from group labels to colors. A color sequence must have one entry per
	group, and a color mapping requires labeled groups. Unspecified group
	colors use Matplotlib's default color cycle. Empty groups are allowed, but
	at least one point across all groups is required. The legend is shown only
	when every group is labeled.

	Args:
		points: An ``(n, 3)`` array, or a mapping of labels to such arrays.
		ax: Existing Matplotlib 3D axes to draw on; otherwise create a figure.
		colors: Optional color, per-group color sequence, or label-to-color
			mapping.
		voxel_indices: Optional ``(n, 3)`` integer voxel indices to outline in
			red. Must be supplied together with ``voxel_size``.
		voxel_size: Side length of each voxel in the same coordinate units as
			points. Must be supplied together with ``voxel_indices``.
		point_size: Marker area in points squared; must be finite and
			non-negative.
		alpha: Marker opacity from 0 to 1.
		title: Optional axes title.
		axis_labels: Three strings labeling the x, y, and z axes.
		equal_aspect: Scale the 3D box to preserve equal coordinate units.
		elev: Camera elevation angle in degrees; must be finite.
		azim: Camera azimuth angle in degrees; must be finite.

	Returns:
		The Matplotlib figure and 3D axes. The function does not display them.
		When ``ax`` is provided, it is returned with the supplied figure.

	Raises:
		ValueError: If labels, point data, colors, voxel arguments, plot
			options, or axes are invalid.
		TypeError: If a numeric plot option is non-numeric or ``axis_labels``
			is not a sized sequence.
	"""
	# Normalize both input forms so validation and plotting use one code path.
	if isinstance(points, Mapping):
		groups = list(points.items())
		if any(not isinstance(label, str) for label, _ in groups):
			raise ValueError("Point group labels must be strings")
	else:
		groups = [(None, points)]

	# Validate every group before creating artists, avoiding a partial plot on bad input.
	validated_groups: list[tuple[str | None, np.ndarray]] = []
	for label, group_points in groups:
		try:
			array = np.asarray(group_points, dtype=float)
		except (TypeError, ValueError) as error:
			raise ValueError("Point coordinates must be numeric arrays") from error
		if array.ndim != 2 or array.shape[1] != 3:
			raise ValueError("Each point array must have shape (n_points, 3)")
		if not np.isfinite(array).all():
			raise ValueError("Point coordinates must all be finite")
		validated_groups.append((label, array))
	voxel_corners, voxel_segments = _voxel_wireframe_geometry(voxel_indices, voxel_size)

	if not validated_groups or not any(len(array) for _, array in validated_groups):
		raise ValueError("At least one point is required")
	if not np.isfinite(point_size) or point_size < 0:
		raise ValueError("point_size must be finite and non-negative")
	if not np.isfinite(alpha) or not 0 <= alpha <= 1:
		raise ValueError("alpha must be between 0 and 1")
	if len(axis_labels) != 3 or any(not isinstance(label, str) for label in axis_labels):
		raise ValueError("axis_labels must contain three strings")
	if not np.isfinite(elev) or not np.isfinite(azim):
		raise ValueError("elev and azim must be finite")
	if ax is not None and not isinstance(ax, Axes3D):
		raise ValueError("ax must be a Matplotlib 3D axes")

	group_count = len(validated_groups)
	if isinstance(colors, Mapping):
		group_colors = []
		for label, _ in validated_groups:
			if label is None:
				raise ValueError("A color mapping requires labeled point groups")
			# None lets Matplotlib choose the next color from its default cycle.
			group_colors.append(colors.get(label))
	elif isinstance(colors, str) or colors is None:
		group_colors = [colors] * group_count
	else:
		if len(colors) != group_count:
			raise ValueError("A color sequence must have one color per point group")
		group_colors = list(colors)

	if ax is None:
		fig = plt.figure()
		ax = fig.add_subplot(111, projection="3d")
	else:
		fig = cast(Figure, ax.figure)

	# Matplotlib's typing stubs omit array-valued z coordinates for 3D scatter.
	plot_ax = cast(Any, ax)
	for (label, array), color in zip(validated_groups, group_colors):
		plot_ax.scatter(
			array[:, 0],
			array[:, 1],
			array[:, 2],
			s=point_size,
			alpha=alpha,
			color=color,
			label=label,
		)
	if len(voxel_segments):
		ax.add_collection3d(Line3DCollection(voxel_segments, colors="red", linewidths=0.8))

	ax.set_title(title or "")
	ax.set_xlabel(axis_labels[0])
	ax.set_ylabel(axis_labels[1])
	ax.set_zlabel(axis_labels[2])
	ax.view_init(elev=elev, azim=azim)
	if all(label is not None for label, _ in validated_groups):
		ax.legend()
	all_points = np.concatenate(
		[array for _, array in validated_groups if len(array)]
		+ ([voxel_corners] if len(voxel_corners) else [])
	)
	ax.auto_scale_xyz(all_points[:, 0], all_points[:, 1], all_points[:, 2])
	if equal_aspect:
		spans = np.ptp(all_points, axis=0)
		# Planar or linear clouds have zero spans; a unit extent keeps the box aspect valid.
		spans[spans == 0] = 1.0
		ax.set_box_aspect(spans)

	return fig, ax

def plot_3d_points_interactive(
	points: np.ndarray | Mapping[str, np.ndarray],
	output_html: str | Path | None = None,
	*,
	backend: str = "plotly",
	colors: str | Sequence[str] | Mapping[str, str] | None = None,
	voxel_indices: np.ndarray | None = None,
	voxel_size: float | None = None,
	point_size: float = 2.0,
	opacity: float = 0.8,
	title: str | None = None,
	axis_labels: Sequence[str] = ("X", "Y", "Z"),
) -> go.Figure | tuple[Figure, Axes3D]:
	"""Plot 3D point clouds with Plotly HTML or Matplotlib figures.

	Plotly is the default backend: it writes a standalone HTML file (without
	opening it) and returns the figure. The Matplotlib backend delegates to
	:func:`plot_3d_points` and returns its figure and axes. Both backends can
	optionally draw origin-aligned voxel indices as red wireframe cubes. Each
	cube spans ``voxel_index * voxel_size`` to ``(voxel_index + 1) *
	voxel_size``, so the resulting coordinates use the same units as the
	points. The Matplotlib backend does not accept ``output_html``. Plotly
	inserts a timestamp before the requested HTML file extension.

	Args:
		points: An ``(n, 3)`` array, or a mapping of labels to such arrays.
		output_html: Plotly base destination path with a ``.html`` or ``.htm``
			suffix. Required for Plotly and rejected for Matplotlib.
		backend: ``"plotly"`` to save HTML or ``"matplotlib"`` to return a
			figure.
		colors: Optional color, per-group color sequence, or label-to-color
			mapping. A mapping requires labeled groups, and a sequence must have
			one entry per group.
		voxel_indices: Optional integer voxel indices to outline as wireframe
			cubes. Must be supplied together with ``voxel_size``.
		voxel_size: Voxel side length in the point-coordinate units. Must be
			supplied together with ``voxel_indices``.
		point_size: Marker size. For Plotly this is the marker diameter in
			pixels; for Matplotlib it is forwarded as the scatter area in points
			squared. Must be finite and non-negative.
		opacity: Marker opacity from 0 to 1; forwarded as ``alpha`` for
			Matplotlib.
		title: Optional plot title.
		axis_labels: Three strings labeling the x, y, and z axes.

	Returns:
		For Plotly, the figure written to the timestamped HTML path. For
		Matplotlib, the ``(fig, ax)`` pair returned by :func:`plot_3d_points`.

	Raises:
		ValueError: If the backend, points, labels, colors, voxel arguments,
			plot options, output path, or backend-specific argument combination
			is invalid.
		TypeError: If a numeric plot option is non-numeric, ``axis_labels`` is
			not a sized sequence, or ``output_html`` is not path-like.
	"""
	if backend == "matplotlib":
		if output_html is not None:
			raise ValueError("output_html is only supported by the Plotly backend")
		return plot_3d_points(
			points,
			colors=colors,
			voxel_indices=voxel_indices,
			voxel_size=voxel_size,
			point_size=point_size,
			alpha=opacity,
			title=title,
			axis_labels=axis_labels,
		)
	if backend != "plotly":
		raise ValueError("backend must be 'plotly' or 'matplotlib'")
	if output_html is None:
		raise ValueError("output_html is required for the Plotly backend")

	path = Path(output_html)
	if path.suffix.lower() not in {".html", ".htm"}:
		raise ValueError("output_html must have a .html or .htm suffix")
	path = _timestamped_path(path)

	if isinstance(points, Mapping):
		groups = list(points.items())
		if any(not isinstance(label, str) for label, _ in groups):
			raise ValueError("Point group labels must be strings")
	else:
		groups = [(None, points)]

	validated_groups: list[tuple[str | None, np.ndarray]] = []
	for label, group_points in groups:
		try:
			array = np.asarray(group_points, dtype=float)
		except (TypeError, ValueError) as error:
			raise ValueError("Point coordinates must be numeric arrays") from error
		if array.ndim != 2 or array.shape[1] != 3:
			raise ValueError("Each point array must have shape (n_points, 3)")
		if not np.isfinite(array).all():
			raise ValueError("Point coordinates must all be finite")
		validated_groups.append((label, array))
	_, voxel_segments = _voxel_wireframe_geometry(voxel_indices, voxel_size)

	if not validated_groups or not any(len(array) for _, array in validated_groups):
		raise ValueError("At least one point is required")
	if not np.isfinite(point_size) or point_size < 0:
		raise ValueError("point_size must be finite and non-negative")
	if not np.isfinite(opacity) or not 0 <= opacity <= 1:
		raise ValueError("opacity must be between 0 and 1")
	if len(axis_labels) != 3 or any(not isinstance(label, str) for label in axis_labels):
		raise ValueError("axis_labels must contain three strings")

	group_count = len(validated_groups)
	if isinstance(colors, Mapping):
		group_colors = []
		for label, _ in validated_groups:
			if label is None:
				raise ValueError("A color mapping requires labeled point groups")
			group_colors.append(colors.get(label))
	elif isinstance(colors, str) or colors is None:
		group_colors = [colors] * group_count
	else:
		if len(colors) != group_count:
			raise ValueError("A color sequence must have one color per point group")
		group_colors = list(colors)

	fig = go.Figure()
	for (label, array), color in zip(validated_groups, group_colors):
		marker: dict[str, Any] = {"size": point_size, "opacity": opacity}
		if color is not None:
			marker["color"] = color
		fig.add_trace(
			go.Scatter3d(
				x=array[:, 0],
				y=array[:, 1],
				z=array[:, 2],
				mode="markers",
				name=label if label is not None else "points",
				showlegend=label is not None,
				marker=marker,
			)
		)
	if len(voxel_segments):
		wireframe_x: list[float | None] = []
		wireframe_y: list[float | None] = []
		wireframe_z: list[float | None] = []
		for segment in voxel_segments:
			wireframe_x.extend((float(segment[0, 0]), float(segment[1, 0]), None))
			wireframe_y.extend((float(segment[0, 1]), float(segment[1, 1]), None))
			wireframe_z.extend((float(segment[0, 2]), float(segment[1, 2]), None))
		fig.add_trace(
			go.Scatter3d(
				x=wireframe_x,
				y=wireframe_y,
				z=wireframe_z,
				mode="lines",
				name="contact voxels",
				line={"color": "red", "width": 3},
				hoverinfo="skip",
			)
		)

	fig.update_layout(
		title=title,
		scene={
			"xaxis_title": axis_labels[0],
			"yaxis_title": axis_labels[1],
			"zaxis_title": axis_labels[2],
			"aspectmode": "data",
		},
		showlegend=all(label is not None for label, _ in validated_groups),
	)
	path.parent.mkdir(parents=True, exist_ok=True)
	fig.write_html(path, include_plotlyjs=True, auto_open=False)
	return fig

## used in validation.py
def visualize_contact_surface(
	vertices: np.ndarray,
	faces: np.ndarray,
	*,
	selected_face_indices: np.ndarray | None = None,
	selected_vertex_indices: np.ndarray | None = None,
	estimated_area_nm2: float | None = None,
	reference_area_nm2: float | None = None,
	method_name: str | None = None,
	output_html: str | Path | None = None,
	title: str | None = None,
) -> go.Figure:
	"""Visualize a mesh and any method's selected contact surface.

	The full mesh is shown as a translucent surface. Selected faces are
	highlighted, and selected vertices can optionally be shown as markers.
	This function does not run a detector or infer a surface patch from selected
	vertices; callers provide the exact face and vertex selections produced by
	the method they are validating. Area values are annotations only, in nm².

	Args:
		vertices: Finite mesh coordinates shaped ``(n_vertices, 3)``.
		faces: Integer triangle vertex indices shaped ``(n_faces, 3)``.
		selected_face_indices: Optional integer indices into ``faces``.
		selected_vertex_indices: Optional integer indices into ``vertices``.
		estimated_area_nm2: Optional area reported by the tested method.
		reference_area_nm2: Optional exact or trusted reference area.
		method_name: Optional name for the tested method.
		output_html: Optional .html or .htm destination. A timestamp is
			inserted before the extension; the returned figure is also available
			when no file is written.
		title: Optional figure title.

	Returns:
		The Plotly figure containing the full mesh and selected contact region.

	Raises:
		ValueError: If mesh geometry, selections, areas, or output suffix are
			invalid.
		TypeError: If a numeric value or path has an unsupported type.
	"""
	raw_vertices = np.asarray(vertices)
	if np.issubdtype(raw_vertices.dtype, np.complexfloating):
		raise ValueError("vertices must contain real coordinates")
	try:
		mesh_vertices = np.asarray(vertices, dtype=float)
	except (TypeError, ValueError) as error:
		raise ValueError("vertices must be a numeric point array") from error
	if mesh_vertices.ndim != 2 or mesh_vertices.shape[1] != 3:
		raise ValueError("vertices must have shape (n_vertices, 3)")
	if len(mesh_vertices) == 0 or not np.isfinite(mesh_vertices).all():
		raise ValueError("vertices must contain finite coordinates")

	mesh_faces = np.asarray(faces)
	if mesh_faces.size == 0:
		mesh_faces = np.empty((0, 3), dtype=np.intp)
	if mesh_faces.ndim != 2 or mesh_faces.shape[1] != 3:
		raise ValueError("faces must have shape (n_faces, 3)")
	if not np.issubdtype(mesh_faces.dtype, np.integer):
		raise ValueError("faces must contain integer vertex indices")
	if mesh_faces.size and (
		mesh_faces.min() < 0 or mesh_faces.max() >= len(mesh_vertices)
	):
		raise ValueError("faces contain out-of-range vertex indices")
	if len(mesh_faces) == 0:
		raise ValueError("faces must contain at least one triangle")

	def validate_indices(
		name: str,
		indices: np.ndarray | None,
		upper_bound: int,
	) -> np.ndarray:
		if indices is None:
			return np.empty(0, dtype=np.intp)
		array = np.asarray(indices)
		if array.size == 0:
			array = np.empty(0, dtype=np.intp)
		if array.ndim != 1 or not np.issubdtype(array.dtype, np.integer):
			raise ValueError(f"{name} must be a one-dimensional integer array")
		if array.size and (array.min() < 0 or array.max() >= upper_bound):
			raise ValueError(f"{name} contain out-of-range values")
		return np.unique(array.astype(np.intp, copy=False))

	selected_faces = validate_indices(
		"selected_face_indices",
		selected_face_indices,
		len(mesh_faces),
	)
	selected_vertices = validate_indices(
		"selected_vertex_indices",
		selected_vertex_indices,
		len(mesh_vertices),
	)
	if method_name is not None and (
		not isinstance(method_name, str) or not method_name.strip()
	):
		raise ValueError("method_name must be a non-empty string")
	if title is not None and not isinstance(title, str):
		raise TypeError("title must be a string")
	for name, area in (
		("estimated_area_nm2", estimated_area_nm2),
		("reference_area_nm2", reference_area_nm2),
	):
		if area is None:
			continue
		if isinstance(area, (bool, np.bool_)):
			raise ValueError(f"{name} must be finite and non-negative")
		try:
			normalized_area = float(area)
		except (TypeError, ValueError) as error:
			raise TypeError(f"{name} must be a real number") from error
		if not np.isfinite(normalized_area) or normalized_area < 0:
			raise ValueError(f"{name} must be finite and non-negative")
		if name == "estimated_area_nm2":
			estimated_area_nm2 = normalized_area
		else:
			reference_area_nm2 = normalized_area

	path: Path | None = None
	if output_html is not None:
		try:
			path = Path(output_html)
		except TypeError as error:
			raise TypeError("output_html must be path-like") from error
		if path.suffix.lower() not in {".html", ".htm"}:
			raise ValueError("output_html must have a .html or .htm suffix")
		path = _timestamped_path(path)

	figure = go.Figure()
	figure.add_trace(
		go.Mesh3d(
			x=mesh_vertices[:, 0],
			y=mesh_vertices[:, 1],
			z=mesh_vertices[:, 2],
			i=mesh_faces[:, 0],
			j=mesh_faces[:, 1],
			k=mesh_faces[:, 2],
			name="Mesh",
			color="#9aa0a6",
			opacity=0.2,
			hoverinfo="skip",
		)
	)
	if len(selected_faces):
		contact_faces = mesh_faces[selected_faces]
		figure.add_trace(
			go.Mesh3d(
				x=mesh_vertices[:, 0],
				y=mesh_vertices[:, 1],
				z=mesh_vertices[:, 2],
				i=contact_faces[:, 0],
				j=contact_faces[:, 1],
				k=contact_faces[:, 2],
				name=f"Detected faces ({len(selected_faces)})",
				color="#d62728",
				opacity=0.95,
				flatshading=True,
			)
		)
	if len(selected_vertices):
		contact_vertices = mesh_vertices[selected_vertices]
		figure.add_trace(
			go.Scatter3d(
				x=contact_vertices[:, 0],
				y=contact_vertices[:, 1],
				z=contact_vertices[:, 2],
				mode="markers",
				name=f"Detected vertices ({len(selected_vertices)})",
				marker={"color": "#ff7f0e", "size": 4},
			)
		)

	title_parts = [title or "Detected contact surface"]
	if method_name is not None:
		title_parts.append(method_name)
	if estimated_area_nm2 is not None:
		title_parts.append(f"Estimated area: {estimated_area_nm2:,.3f} nm²")
	if reference_area_nm2 is not None:
		title_parts.append(f"Reference area: {reference_area_nm2:,.3f} nm²")
	figure.update_layout(
		title="<br>".join(title_parts),
		scene={
			"xaxis_title": "X (mesh units)",
			"yaxis_title": "Y (mesh units)",
			"zaxis_title": "Z (mesh units)",
			"aspectmode": "data",
		},
	)
	if path is not None:
		path.parent.mkdir(parents=True, exist_ok=True)
		figure.write_html(path, include_plotlyjs=True, auto_open=False)
	return figure

## used in runner.py
def visualize_contact_results(
	results_csv: str | Path,
	mesh_dir_a: str | Path,
	mesh_dir_b: str | Path | None = None,
	*,
	nm_per_native_unit: float = 8.0,
	output_dir: str | Path | None = None,
	selection: str = "area",
	top_n: int = 10,
	body_pair: tuple[int, int] | None = None,
	threshold_nm: float | None = None,
	ranking_scope: str = "global",
) -> list[Path]:
	"""Visualize selected contact pairs from a saved comparison CSV.

	The original OBJ meshes are reloaded for selected pairs, and their contact
	vertices are recomputed with the same strict nearest-neighbor threshold
	used by analysis. Fully selected triangles are highlighted alongside the
	detected vertices in a self-contained Plotly HTML file. Area ranking uses
	``min_contact_area``; legacy ``max_contact_area`` CSVs remain accepted and
	are labeled as legacy maximum-area values.
	"""
	# Validate the user-facing selection semantics before touching any data. The
	# visualization mode determines whether we rank by contact area, voxel score, or
	# a single body-pair query, and those modes have different required arguments.
	if selection not in {"area", "score", "pair"}:
		raise ValueError("selection must be 'area', 'score', or 'pair'")
	if ranking_scope not in {"global", "per-threshold"}:
		raise ValueError("ranking_scope must be 'global' or 'per-threshold'")
	if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
		raise ValueError("top_n must be a positive integer")
	if selection == "pair":
		if body_pair is None or threshold_nm is None:
			raise ValueError("body_pair and threshold_nm are required for pair selection")
		if (
			len(body_pair) != 2
			or any(isinstance(body_id, bool) or not isinstance(body_id, int) for body_id in body_pair)
		):
			raise ValueError("body_pair must contain two integer body IDs")
		if not np.isfinite(threshold_nm) or threshold_nm < 0:
			raise ValueError("threshold_nm must be finite and non-negative")
	elif body_pair is not None or threshold_nm is not None:
		raise ValueError("body_pair and threshold_nm are only valid for pair selection")
	if not np.isfinite(nm_per_native_unit) or nm_per_native_unit <= 0:
		raise ValueError("nm_per_native_unit must be finite and positive")

	# The CSV we visualize is an export of the mesh-analysis sweep, so we re-use the
	# same scientific semantics (thresholds, score, and area) and reject malformed
	# or non-numeric rows before building the Plotly scenes.
	csv_path = Path(results_csv).expanduser().resolve()
	if not csv_path.is_file():
		raise FileNotFoundError(f"Contact results CSV not found: {csv_path}")
	pairs = pd.read_csv(csv_path)
	required_columns = {
		"body_id_a",
		"body_id_b",
		"threshold_nm",
		"score",
		"voxel_size_nm",
	}
	missing_columns = sorted(required_columns - set(pairs.columns))
	if missing_columns:
		raise ValueError(
			"Contact results CSV is missing required columns: "
			+ ", ".join(missing_columns)
		)
	area_column = "min_contact_area"
	if area_column not in pairs.columns:
		if "max_contact_area" not in pairs.columns:
			raise ValueError(
				"Contact results CSV is missing required column: "
				"min_contact_area (or legacy max_contact_area)"
			)
		area_column = "max_contact_area"
	area_label = (
		"minimum contact area"
		if area_column == "min_contact_area"
		else "legacy maximum contact area"
	)
	# Keep the downstream ranking logic consistent by normalizing all area values to
	# the same column name, even when older CSV exports used the legacy field name.
	pairs["min_contact_area"] = pairs[area_column]
	required_columns.add("min_contact_area")
	if pairs.empty:
		raise ValueError(f"No contact records found in {csv_path}")

	# Coerce every important numeric field to a real number. This catches malformed
	# CSV rows early and prevents a bad floating-point value from passing through to
	# the 3D rendering step.
	for column in required_columns:
		pairs[column] = pd.to_numeric(pairs[column], errors="raise")
	if not np.isfinite(pairs[list(required_columns)].to_numpy(dtype=float)).all():
		raise ValueError("Contact results CSV contains non-finite numeric values")
	for column in ("body_id_a", "body_id_b"):
		values = pairs[column].to_numpy(dtype=float)
		if not np.equal(values, np.floor(values)).all():
			raise ValueError(f"{column} values must be integers")
		pairs[column] = values.astype(np.int64)
	if (pairs["threshold_nm"] < 0).any() or (pairs["voxel_size_nm"] <= 0).any():
		raise ValueError("Thresholds must be non-negative and voxel sizes positive")
	if (pairs["score"] < 0).any() or (pairs["min_contact_area"] < 0).any():
		raise ValueError("Contact scores and areas must be non-negative")

	# Build the ranking query that determines which saved entries become individual
	# HTML visualizations. The pair mode chooses one exact pair/threshold, while the
	# top-N modes rank by area or score across the saved sweep output.
	pair_columns = ["body_id_a", "body_id_b", "threshold_nm"]
	if selection == "pair":
		assert body_pair is not None and threshold_nm is not None
		pairs = pairs[
			(pairs["body_id_a"] == body_pair[0])
			& (pairs["body_id_b"] == body_pair[1])
			& (pairs["threshold_nm"] == threshold_nm)
		]
		if pairs.empty:
			raise ValueError(
				f"No saved contact record for pair {body_pair} at {threshold_nm:g} nm"
			)
		pairs = (
			pairs.sort_values(
				["min_contact_area", "score", "voxel_size_nm"],
				ascending=[False, False, True],
				kind="stable",
			)
			.drop_duplicates(pair_columns)
		)
	else:
		metric = "min_contact_area" if selection == "area" else "score"
		group_columns = list(pair_columns)
		if selection == "score" and ranking_scope == "per-threshold":
			group_columns.append("voxel_size_nm")
		pairs = (
			pairs.sort_values(
				[metric, *group_columns],
				ascending=[False, *([True] * len(group_columns))],
				kind="stable",
			)
			.drop_duplicates(group_columns)
		)

		if ranking_scope == "global":
			pairs = pairs.head(top_n)
		else:
			rank_groups = ["threshold_nm"]
			if selection == "score":
				rank_groups.append("voxel_size_nm")
			pairs = (
				pairs.groupby(rank_groups, sort=True, group_keys=False)
				.head(top_n)
			)
	if pairs.empty:
		raise ValueError("No contact records match the visualization selection")

	# After selecting the relevant CSV rows, reload the actual mesh OBJ files to
	# reconstruct the contact geometry. This ensures that the HTML scenes match the
	# original mesh data rather than only the summary values exported from the run.
	try:
		from mainproc import NeuronComp
		from preproc import get_all_mesh_paths, load_obj_mesh
	except ImportError:
		from .mainproc import NeuronComp
		from .preproc import get_all_mesh_paths, load_obj_mesh

	directory_a = Path(mesh_dir_a).expanduser().resolve()
	directory_b = Path(mesh_dir_b).expanduser().resolve() if mesh_dir_b is not None else directory_a
	paths_a = get_all_mesh_paths(directory_a)
	paths_b = paths_a if directory_a == directory_b else get_all_mesh_paths(directory_b)
	comparison = NeuronComp(directory_a, directory_b, base_res=nm_per_native_unit)
	# Cache meshes by path so each OBJ file is parsed only once even when multiple
	# contact rows involve the same neuron body.
	mesh_cache: dict[Path, tuple[np.ndarray, np.ndarray]] = {}

	def load_body_mesh(paths: Mapping[int, str], body_id: int) -> tuple[np.ndarray, np.ndarray]:
		if body_id not in paths:
			raise FileNotFoundError(f"Body ID {body_id} has no OBJ mesh in the configured directory")
		mesh_path = Path(paths[body_id]).resolve()
		if mesh_path not in mesh_cache:
			mesh_cache[mesh_path] = load_obj_mesh(mesh_path)
		return mesh_cache[mesh_path]

	destination = (
		Path(output_dir).expanduser().resolve()
		if output_dir is not None
		else csv_path.parent / "contact_visualizations"
	)
	destination.mkdir(parents=True, exist_ok=True)
	visualizations: list[Path] = []
	for row in pairs.itertuples(index=False):
		# Every saved row is turned into one standalone Plotly figure. The figure uses
		# the same threshold and mesh geometry that defined the original contact.
		body_id_a = int(row.body_id_a)
		body_id_b = int(row.body_id_b)
		threshold = float(row.threshold_nm)
		mesh_a = load_body_mesh(paths_a, body_id_a)
		mesh_b = load_body_mesh(paths_b, body_id_b)
		# Recompute the nearby vertex indices from the original mesh data to make sure
		# the rendered points match the thresholded contact points from the analysis.
		indices_a, indices_b = comparison.adjacent_vertex_indices(
			body_id_a,
			body_id_b,
			threshold / nm_per_native_unit,
		)
		# A per-mesh boolean mask is used to identify which vertices and which faces
		# belong to the contact region, since only fully selected triangles should be
		# highlighted as the actual patch.
		selected_a = np.zeros(len(mesh_a[0]), dtype=bool)
		selected_b = np.zeros(len(mesh_b[0]), dtype=bool)
		selected_a[indices_a] = True
		selected_b[indices_b] = True
		faces_a = mesh_a[1][selected_a[mesh_a[1]].all(axis=1)]
		faces_b = mesh_b[1][selected_b[mesh_b[1]].all(axis=1)]
		# The triangle-patch area is a geometric summary of the selected contact region.
		# This value is included in the figure title so the viewer can immediately see
		# the scale of the patch being rendered.
		area_a = comparison.triangle_patch_area_nm2(mesh_a[0], mesh_a[1], indices_a)
		area_b = comparison.triangle_patch_area_nm2(mesh_b[0], mesh_b[1], indices_b)

		fig = go.Figure()
		for label, (vertices, faces), selected_faces, selected_indices, color in (
			("A", mesh_a, faces_a, indices_a, "#1f77b4"),
			("B", mesh_b, faces_b, indices_b, "#ff7f0e"),
		):
			# Plot the full mesh as a translucent shell to give context; the selected
			# contact patch is then overlaid more strongly on top.
			if len(faces):
				fig.add_trace(
					go.Mesh3d(
						x=vertices[:, 0],
						y=vertices[:, 1],
						z=vertices[:, 2],
						i=faces[:, 0],
						j=faces[:, 1],
						k=faces[:, 2],
						name=f"Mesh {label}",
						color=color,
						opacity=0.16,
						hoverinfo="skip",
					)
				)
			# The contact patch itself is drawn with greater opacity and full shading so
			# the actual thresholded region stands out from the rest of the neuron.
			if len(selected_faces):
				fig.add_trace(
					go.Mesh3d(
						x=vertices[:, 0],
						y=vertices[:, 1],
						z=vertices[:, 2],
						i=selected_faces[:, 0],
						j=selected_faces[:, 1],
						k=selected_faces[:, 2],
						name=f"Contact faces {label} ({len(selected_faces)})",
						color=color,
						opacity=0.9,
						flatshading=True,
					)
				)
			# Individual nearby vertices are then placed on top as smaller markers so
			# the raw thresholded contact points remain visible even when the face patch
			# is dense or partially occluded.
			if len(selected_indices):
				contact_vertices = vertices[selected_indices]
				fig.add_trace(
					go.Scatter3d(
						x=contact_vertices[:, 0],
						y=contact_vertices[:, 1],
						z=contact_vertices[:, 2],
						mode="markers",
						name=f"Detected vertices {label} ({len(selected_indices)})",
						marker={"color": color, "size": 4, "symbol": "circle"},
					)
				)

		# The figure title combines the pair identity, threshold, exported area metric,
		# and the fully selected contact-patch area so the generated HTML is self-
		# explanatory when opened in a browser or exported to a report.
		fig.update_layout(
			title=(
				f"Contact {body_id_a}-{body_id_b} at {threshold:g} nm"
				f"<br>CSV {area_label}: {float(row.min_contact_area):,.3f} nm²"
				f"<br>Fully selected face area: A {area_a:,.3f} nm²; "
				f"B {area_b:,.3f} nm²; mean {(area_a + area_b) / 2:,.3f} nm²"
			),
			scene={
				"xaxis_title": "X (native units)",
				"yaxis_title": "Y (native units)",
				"zaxis_title": "Z (native units)",
				"aspectmode": "data",
			},
		)
		voxel_suffix = (
			f"_voxel_{float(row.voxel_size_nm):g}nm"
			if selection == "score" and ranking_scope == "per-threshold"
			else ""
		)
		# Write each plot as an independent HTML asset so users can inspect the most
		# relevant contact events without opening the full run report.
		output_path = _timestamped_path(
			destination
			/ f"contact_{body_id_a}_{body_id_b}_threshold_{threshold:g}nm{voxel_suffix}.html"
		)
		fig.write_html(output_path, include_plotlyjs=True, auto_open=False)
		visualizations.append(output_path)
	return visualizations

## used in runner.py
def comparison_report(
    export_dir: Path,
    all_contact_records: list[dict],
    *,
    include_empty: bool = False,
    thresholds_nm: Sequence[float] = (),
    voxel_sizes_nm: Sequence[float] = (),
) -> list[Path]:
    # Each row in the contact record list represents one pair/voxel combination that
    # was deemed relevant by the geometry sweep. The export stage then summarizes
    # those rows into a deterministic CSV set and a report that is easier to inspect.
    """Export contact-pair records and descriptive statistics as CSV files.

    Pair areas are the minimum of the two neurons' vertex-span estimates.
    Empty results produce no files by default, preserving the existing
    behavior. Set ``include_empty`` to also write zero-contact summary rows
    and an empty contact-pair CSV for the supplied sweep settings.
    """
    export_dir = Path(export_dir)
    if not all_contact_records:
        if not include_empty:
            print("\nNo contact pairs detected across the evaluated thresholds.")
            return []

        column_order = [
            "threshold_nm",
            "voxel_size_nm",
            "contacting_pairs",
            "total_pair_min_area_nm2",
            "mean_pair_min_area_nm2",
            "std_pair_min_area_nm2",
            "median_pair_min_area_nm2",
            "iqr_pair_min_area_nm2",
            "min_pair_min_area_nm2",
            "q25_pair_min_area_nm2",
            "q75_pair_min_area_nm2",
            "max_pair_min_area_nm2",
            "total_score_sum",
            "mean_score",
            "std_score",
            "median_score",
            "iqr_score",
            "min_score",
            "q25_score",
            "q75_score",
            "max_score",
        ]
        summary_rows = []
        for threshold_nm in thresholds_nm:
            for voxel_size_nm in voxel_sizes_nm:
                # Keep every requested configuration visible even when no pair scored.
                row: dict[str, Any] = {column: float("nan") for column in column_order}
                row.update(
                    {
                        "threshold_nm": threshold_nm,
                        "voxel_size_nm": voxel_size_nm,
                        "contacting_pairs": 0,
                        "total_pair_min_area_nm2": 0.0,
                        "total_score_sum": 0,
                    }
                )
                summary_rows.append(row)

        summary_df = pd.DataFrame(summary_rows, columns=column_order)
        pairs_df = pd.DataFrame(
            columns=(
                "threshold_nm",
                "voxel_size_nm",
                "body_id_a",
                "body_id_b",
                "score",
                "min_contact_area",
            )
        )
        export_dir.mkdir(parents=True, exist_ok=True)
        summary_csv_path = _timestamped_path(export_dir / "threshold_sweep_summary.csv")
        pairs_csv_path = _timestamped_path(export_dir / "all_contacting_pairs.csv")
        summary_df.to_csv(summary_csv_path, index=False)
        pairs_df.to_csv(pairs_csv_path, index=False)
        print("\nNo contact pairs detected across the evaluated thresholds.")
        print(f"Empty summary table exported to: {summary_csv_path}")
        print(f"Empty contact table exported to: {pairs_csv_path}")
        return [summary_csv_path, pairs_csv_path]

    if all_contact_records:
        df_pairs = pd.DataFrame(all_contact_records)

        # 1. Compute parametric & non-parametric distribution statistics
        group_columns = ["threshold_nm", "voxel_size_nm"]
        grouped_scores = df_pairs.groupby(group_columns)["score"]
        grouped_areas = df_pairs.groupby(group_columns)["min_contact_area"]

        stats_score_df = grouped_scores.describe()
        stats_areas_df = grouped_areas.describe()

        # 2. Append additional distribution metrics (total sum and IQR)
        stats_score_df["total_score"] = grouped_scores.sum()
        stats_score_df["iqr"] = stats_score_df["75%"] - stats_score_df["25%"]

        stats_areas_df["total_area"] = grouped_areas.sum()
        stats_areas_df["iqr"] = stats_areas_df["75%"] - stats_areas_df["25%"]

        # 3. Clean up column names and index for reporting
        stats_score_df = stats_score_df.reset_index().rename(
            columns={
                "count": "contacting_pairs",
                "mean": "mean_score",
                "std": "std_score",
                "min": "min_score",
                "25%": "q25_score",
                "50%": "median_score",
                "75%": "q75_score",
                "max": "max_score",
                "total_score": "total_score_sum",
                "iqr": "iqr_score",
            }
        )

        stats_areas_df = stats_areas_df.drop(columns=["count"]).reset_index().rename(
            columns={
                "mean": "mean_pair_min_area_nm2",
                "std": "std_pair_min_area_nm2",
                "min": "min_pair_min_area_nm2",
                "25%": "q25_pair_min_area_nm2",
                "50%": "median_pair_min_area_nm2",
                "75%": "q75_pair_min_area_nm2",
                "max": "max_pair_min_area_nm2",
                "total_area": "total_pair_min_area_nm2",
                "iqr": "iqr_pair_min_area_nm2",
            }
        )

        # Convert integer counts before merging
        stats_score_df["contacting_pairs"] = stats_score_df["contacting_pairs"].astype(int)
        stats_score_df["total_score_sum"] = stats_score_df["total_score_sum"].astype(int)

        # Merge both summary tables into a single DataFrame
        summary_df = pd.merge(
            stats_score_df,
            stats_areas_df,
            on=group_columns,
            how="inner",
        )

        # Reorder columns logically: grouping -> sample size -> voxel scores -> surface areas
        column_order = [
            "threshold_nm",
            "voxel_size_nm",
            "contacting_pairs",
            # Per-pair minimum surface area metrics (nm²)
            "total_pair_min_area_nm2",
            "mean_pair_min_area_nm2",
            "std_pair_min_area_nm2",
            "median_pair_min_area_nm2",
            "iqr_pair_min_area_nm2",
            "min_pair_min_area_nm2",
            "q25_pair_min_area_nm2",
            "q75_pair_min_area_nm2",
            "max_pair_min_area_nm2",
            # Voxel score metrics
            "total_score_sum",
            "mean_score",
            "std_score",
            "median_score",
            "iqr_score",
            "min_score",
            "q25_score",
            "q75_score",
            "max_score"
        ]
        summary_df = summary_df[column_order]

        # 4. Export artifacts to disk
        summary_csv_path = _timestamped_path(export_dir / "threshold_sweep_summary.csv")
        pairs_csv_path = _timestamped_path(export_dir / "all_contacting_pairs.csv")

        export_dir.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(summary_csv_path, index=False)
        df_pairs.to_csv(pairs_csv_path, index=False)

        print("\n" + "=" * 110)
        print("THRESHOLD SWEEP DISTRIBUTION SUMMARY (VOXEL SCORE & PAIR MINIMUM SURFACE AREA [nm²])")
        print("=" * 110)
        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 1000)
        print(summary_df.to_string(index=False))
        print("=" * 110)
        print(f"Combined summary table exported to: {summary_csv_path}")
        print(f"Raw contact records exported to: {pairs_csv_path}")
        return [summary_csv_path, pairs_csv_path]

    else:
        print("\nNo contact pairs detected across the evaluated thresholds.")
        return []

## used in runner.py
def write_run_document(
    output_path: str | Path,
    *,
    mesh_dirs: Sequence[str | Path],
    mesh_counts: Sequence[int],
    thresholds_nm: Sequence[float],
    voxel_sizes_nm: Sequence[float],
    nm_per_native_unit: float,
    workers: int,
    total_pairs: int,
    candidate_pairs_by_threshold: Mapping[float, int],
    contact_records: int,
    started_at: datetime,
    finished_at: datetime,
    artifacts: Sequence[str | Path],
) -> Path:
    """Write a readable Markdown report for one completed mesh-comparison run.

    Artifact links are relative to the report, so the complete run directory
    can be moved without breaking its CSV links.

    Args:
        output_path: Markdown report destination.
        mesh_dirs: One input directory for self-comparison, or two for a cross-sweep.
        mesh_counts: Number of numeric-ID OBJ meshes loaded from each input.
        thresholds_nm: Distance thresholds evaluated by the run.
        voxel_sizes_nm: Voxel sizes evaluated at each distance threshold.
        nm_per_native_unit: Coordinate conversion scale used by the calculations.
        workers: Maximum number of comparison worker threads.
        total_pairs: Number of possible pairs before spatial pruning.
        candidate_pairs_by_threshold: Number of AABB-qualified pairs per threshold.
        contact_records: Number of contact records exported across the sweep.
        started_at: Localized start timestamp.
        finished_at: Localized completion timestamp.
        artifacts: Generated files to link in the report.

    Returns:
        The path to the written Markdown file.

    Raises:
        ValueError: If the input directory counts do not match or timestamps
            are out of order.
        FileNotFoundError: If an artifact path does not exist as a file.
    """
    if len(mesh_dirs) not in (1, 2) or len(mesh_dirs) != len(mesh_counts):
        raise ValueError("Provide one or two mesh directories and matching mesh counts")
    if finished_at < started_at:
        raise ValueError("finished_at must not precede started_at")

    report_path = Path(output_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    elapsed_seconds = (finished_at - started_at).total_seconds()
    mode = "within one directory" if len(mesh_dirs) == 1 else "across two directories"

    lines = [
        "# Mesh comparison run",
        "",
        f"- **Started:** {started_at.astimezone().isoformat(timespec='seconds')}",
        f"- **Duration:** {elapsed_seconds:.2f} seconds",
        f"- **Comparison mode:** {mode}",
        "",
        "## Inputs",
        "",
    ]
    for index, (mesh_dir, mesh_count) in enumerate(zip(mesh_dirs, mesh_counts), start=1):
        lines.append(
            f"- **Mesh directory {index}:** `{Path(mesh_dir)}` ({mesh_count:,} meshes)"
        )

    lines.extend(
        [
            "",
            "## Run settings",
            "",
            f"- **Thresholds:** {', '.join(f'{value:g}' for value in thresholds_nm)} nm",
            f"- **Voxel sizes:** {', '.join(f'{value:g}' for value in voxel_sizes_nm)} nm",
            f"- **Coordinate scale:** {nm_per_native_unit:g} nm per native unit",
            f"- **Workers:** {workers}",
            "",
            "## Results",
            "",
            f"- **Potential mesh pairs:** {total_pairs:,}",
            f"- **Contact records:** {contact_records:,}",
            "- **Candidate pairs queried by threshold:** "
            + ", ".join(
                f"{threshold:g} nm: {count:,}"
                for threshold, count in candidate_pairs_by_threshold.items()
            ),
        ]
    )
    if contact_records == 0:
        lines.extend(["", "No contacts were found for the configured thresholds and voxel sizes."])

    lines.extend(["", "## Generated artifacts", ""])
    if artifacts:
        report_directory = report_path.parent.resolve()
        for artifact in artifacts:
            artifact_path = Path(artifact).resolve()
            if not artifact_path.is_file():
                raise FileNotFoundError(f"Run artifact does not exist: {artifact_path}")
            # URL-escape spaces and special characters while retaining path separators.
            relative_path = os.path.relpath(artifact_path, report_directory).replace(os.sep, "/")
            lines.append(
                f"- [{artifact_path.name}]({quote(relative_path, safe='/._-')})"
            )
    else:
        lines.append("No output files were generated.")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
