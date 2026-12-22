import navis
import numpy as np
import plotly.graph_objects as go


def navis_visualize(body_id_mesh_dict: dict[int, navis.MeshNeuron], results: dict[str, np.ndarray], body_ids: tuple[int, int]) -> go.Figure:
	"""Return a 3D figure with two neuron meshes and their adjacent vertices.

	Args:
		body_id_mesh_dict: Mapping of body IDs to neuron meshes.
		results: Comparison results containing ``adj_vertices_a`` and ``adj_vertices_b``.
		body_ids: The two body IDs to display, in mesh order.

	Returns:
		A Plotly figure with both meshes and highlighted adjacent vertices.
	"""
	fig = navis.plot3d(
		[body_id_mesh_dict[body_ids[0]], body_id_mesh_dict[body_ids[1]]],
		color=["red", "orange"],
		alpha=[0.5, 0.5],
		legend_group={body_ids[0]: f"neuron mesh {body_ids[0]}", body_ids[1]: f"neuron mesh {body_ids[1]}"},
		inline=False,
		hover_name=True,
	)  # plot the first neuron mesh in 3D

	fig.add_trace(
		go.Scatter3d(
			x=results["adj_vertices_a"][:, 0],
			y=results["adj_vertices_a"][:, 1],
			z=results["adj_vertices_a"][:, 2],
			mode="markers",
			marker=dict(size=2, color="blue"),
			name=f"adjacent vertices on neuron ({body_ids[0]})",
		)
	)
	fig.add_trace(
		go.Scatter3d(
			x=results["adj_vertices_b"][:, 0],
			y=results["adj_vertices_b"][:, 1],
			z=results["adj_vertices_b"][:, 2],
			mode="markers",
			marker=dict(size=2, color="green"),
			name=f"adjacent vertices on neuron ({body_ids[1]})",
		)
	)
	fig.update_layout(
		title=f"Contact comparison between body ids {body_ids[0]} and {body_ids[1]}",
		scene=dict(
			xaxis_title="X",
			yaxis_title="Y",
			zaxis_title="Z",
		),
	)
	return fig
