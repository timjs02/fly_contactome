from collections.abc import Mapping, Sequence
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D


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
