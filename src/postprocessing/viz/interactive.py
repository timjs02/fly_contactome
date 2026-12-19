from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.axes3d import Axes3D

from mainprocessing.contact.neuron_comp import NeuronComp
from postprocessing.reporting.export import _timestamped_path
from postprocessing.viz.static import _voxel_wireframe_geometry, plot_3d_points
from preprocessing.mesh_io import get_all_mesh_paths, load_obj_mesh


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
						opacity=0.10,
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
