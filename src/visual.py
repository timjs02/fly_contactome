import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.axes3d import Axes3D
import plotly.graph_objects as go


def plot_3d_points(
	points: np.ndarray | Mapping[str, np.ndarray],
	*,
	ax: Axes3D | None = None,
	colors: str | Sequence[str] | Mapping[str, str] | None = None,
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
	``colors`` may be one color, a color sequence in group order, or a mapping
	from group labels to colors. Unspecified group colors use Matplotlib's
	default color cycle. Empty groups are allowed, but at least one point
	across all groups is required.

	Args:
		points: An ``(n, 3)`` array, or a mapping of labels to such arrays.
		ax: Existing Matplotlib 3D axes to draw on; otherwise create a figure.
		colors: Optional color or per-group colors.
		point_size: Marker area in points squared; must be finite and non-negative.
		alpha: Marker opacity from 0 to 1.
		title: Optional axes title.
		axis_labels: Labels for the x, y, and z axes.
		equal_aspect: Scale the 3D box to preserve equal coordinate units.
		elev: Camera elevation angle in degrees.
		azim: Camera azimuth angle in degrees.

	Returns:
		The Matplotlib figure and 3D axes. The function does not display them.

	Raises:
		ValueError: If point data, plot options, or axes are invalid.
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

	ax.set_title(title or "")
	ax.set_xlabel(axis_labels[0])
	ax.set_ylabel(axis_labels[1])
	ax.set_zlabel(axis_labels[2])
	ax.view_init(elev=elev, azim=azim)
	if all(label is not None for label, _ in validated_groups):
		ax.legend()
	if equal_aspect:
		all_points = np.concatenate([array for _, array in validated_groups if len(array)])
		spans = np.ptp(all_points, axis=0)
		# Planar or linear clouds have zero spans; a unit extent keeps the box aspect valid.
		spans[spans == 0] = 1.0
		ax.set_box_aspect(spans)

	return fig, ax


def export_voxel_counts(
	voxel_min_counts: Mapping[tuple[int, int, int], int],
	output_path: str | Path,
	resolution: float = 100.0,
) -> Path:
	"""Write voxel contact counts as a CSV or TSV table.

	The table contains integer voxel indices, voxel-center coordinates in the
	same units as ``resolution``, and the minimum vertex count for each voxel.

	Args:
		voxel_min_counts: Sparse mapping returned by
			``NeuronMethods.count_contact_vertices_by_voxel``.
		output_path: Destination with a ``.csv`` or ``.tsv`` suffix.
		resolution: Cubic voxel side length used to calculate voxel centers.

	Returns:
		The path to the written table.

	Raises:
		ValueError: If the path suffix, resolution, voxel indices, or counts are invalid.
	"""
	if not isinstance(voxel_min_counts, Mapping):
		raise ValueError("voxel_min_counts must be a mapping of voxel indices to counts")
	path = Path(output_path)
	if path.suffix.lower() == ".csv":
		delimiter = ","
	elif path.suffix.lower() == ".tsv":
		delimiter = "\t"
	else:
		raise ValueError("output_path must have a .csv or .tsv suffix")

	try:
		resolution = float(resolution)
	except (TypeError, ValueError) as error:
		raise ValueError("resolution must be finite and strictly positive") from error
	if not np.isfinite(resolution) or resolution <= 0:
		raise ValueError("resolution must be finite and strictly positive")

	rows = []
	for voxel, count in voxel_min_counts.items():
		if (
			not isinstance(voxel, tuple)
			or len(voxel) != 3
			or any(isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)) for index in voxel)
		):
			raise ValueError("voxel keys must be three-integer tuples")
		if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count <= 0:
			raise ValueError("voxel counts must be positive integers")
		i, j, k = (int(index) for index in voxel)
		rows.append(
			{
				"voxel_i": i,
				"voxel_j": j,
				"voxel_k": k,
				"x": (i + 0.5) * resolution,
				"y": (j + 0.5) * resolution,
				"z": (k + 0.5) * resolution,
				"min_vertex_count": int(count),
			}
		)

	path.parent.mkdir(parents=True, exist_ok=True)
	fieldnames = ("voxel_i", "voxel_j", "voxel_k", "x", "y", "z", "min_vertex_count")
	with path.open("w", newline="", encoding="utf-8") as handle:
		writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter=delimiter)
		writer.writeheader()
		writer.writerows(rows)
	return path


def plot_3d_points_interactive(
	points: np.ndarray | Mapping[str, np.ndarray],
	output_html: str | Path,
	*,
	colors: str | Sequence[str] | Mapping[str, str] | None = None,
	point_size: float = 2.0,
	opacity: float = 0.8,
	title: str | None = None,
	axis_labels: Sequence[str] = ("X", "Y", "Z"),
) -> go.Figure:
	"""Create and save an interactive Plotly 3D scatter plot as standalone HTML.

	This function builds a Plotly figure from point arrays; it does not convert
	a Matplotlib figure. The HTML embeds Plotly.js and does not open a browser.

	Args:
		points: An ``(n, 3)`` array, or a mapping of labels to such arrays.
		output_html: Destination path with a ``.html`` or ``.htm`` suffix.
		colors: Optional color, per-group color sequence, or label-to-color mapping.
		point_size: Marker diameter in pixels; must be finite and non-negative.
		opacity: Marker opacity from 0 to 1.
		title: Optional plot title.
		axis_labels: Labels for the x, y, and z axes.

	Returns:
		The Plotly figure that was written to ``output_html``.

	Raises:
		ValueError: If the point arrays, plot options, or output suffix are invalid.
	"""
	path = Path(output_html)
	if path.suffix.lower() not in {".html", ".htm"}:
		raise ValueError("output_html must have a .html or .htm suffix")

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
