import navis
import numpy as np


def remove_small_mesh_fragments(
    mesh: navis.core.MeshNeuron,
    threshold: int,
) -> None:
    """Remove connected vertex components no larger than threshold."""
    trimesh_mesh = mesh.trimesh
    to_drop = [
        vertex
        for component in navis.graph.graph_utils._connected_components(mesh)
        if len(component) <= threshold
        for vertex in component
    ]
    remove = np.isin(np.arange(len(trimesh_mesh.vertices)), to_drop)
    trimesh_mesh.update_vertices(~remove)

def fix_mesh_neuron(mesh: navis.core.MeshNeuron, fill_holes: bool = True, remove_fragments: None | int = 5 ) -> navis.core.MeshNeuron:
    """Apply compatible Trimesh cleanup and map it back to a MeshNeuron."""
    if remove_fragments:
        remove_small_mesh_fragments(
            mesh,
            threshold=int(remove_fragments),
        )
        
    trimesh_mesh = mesh.trimesh
    
    if fill_holes:
        print(f"Filled mesh {mesh._id} is {"not" if not trimesh_mesh.fill_holes() else ""} watertight")
    
    # removing removing NaN and Inf values + merging duplicate vertices
    fixed_mesh = trimesh_mesh.process(validate=False, merge_tex=False, merge_norm=False)
    
    ## custom validation
    # get a mask with only unique and non-degenerate faces
    mask = fixed_mesh.unique_faces() & fixed_mesh.nondegenerate_faces()
    fixed_mesh.update_faces(mask)
    fixed_mesh.fix_normals(multibody=False)
    
    fixed_mesh.remove_unreferenced_vertices()

    mesh.vertices, mesh.faces = fixed_mesh.vertices, fixed_mesh.faces
    mesh._clear_temp_attr()
    return mesh

def navis_fix_mesh_dict(
    mesh_dict: dict[int, navis.core.MeshNeuron],
    flags: dict | None,
    *,
    return_originals: bool = False,
    parallel: bool = False,
    max_workers: int | None = None,
) -> (
    dict[int, navis.core.MeshNeuron]
    | tuple[dict[int, navis.core.MeshNeuron], dict[int, navis.core.MeshNeuron]]
):
    """Fix meshes in a dictionary of MeshNeurons.
    What fix_mesh does:
    1. Remove infinite values
    2. Merge duplicate vertices
    3. Remove duplicate and degenerate faces
    4. Fix normals
    5. Remove unreference vertices
    6. Remove disconnected fragments (Optional)
    7. Fill holes (Optional)

    Args:
        mesh_dict (dict[int, navis.MeshNeuron]): A dictionary mapping body IDs to MeshNeurons.
        flags (dict): Flags for fixing the meshes. options: 
            fill_holes :        bool
                                If True will try to fix holes in the mesh.
            remove_fragments :  False | int
                                If a number is given, will iterate over the mesh's
                                connected components and remove those consisting of less
                                than the given number of vertices. For example,
                                `remove_fragments=5` will drop parts of the mesh
                                that consist of five or less connected vertices.
            inplace :           bool
                                If True, will perform fixes on the input mesh. If False,
                                will make a copy and leave the original untouched.
        return_originals: If True, return ``(original_meshes, fixed_meshes)``. The originals are snapshots taken before any in-place fixing.

    Returns:
        By default, a dictionary of fixed MeshNeurons. If ``return_originals``
        is True, a tuple containing pre-fix snapshots and the fixed meshes.
    """

    if flags is None:
        if return_originals:
            return (
                {bid: mesh.copy() for bid, mesh in mesh_dict.items()},
                mesh_dict,
            )
        return mesh_dict

    fixed_meshes: dict[int, navis.core.MeshNeuron] = {}
    original_meshes: dict[int, navis.core.MeshNeuron] = {}
    remove_fragments = flags.get("remove_fragments", False)
    fill_holes = bool(flags.get("fill_holes", False))
    inplace = bool(flags.get("inplace", False))

    items = [
        (bid, mesh)
        for bid, mesh in mesh_dict.items()
        if isinstance(mesh, navis.core.MeshNeuron)
    ]

    def _fix_one(
        item: tuple[int, navis.core.MeshNeuron],
    ) -> tuple[int, navis.core.MeshNeuron | None, navis.core.MeshNeuron]:
        bid, mesh = item
        try:
            orig = mesh.copy() if return_originals else None
            working_mesh = mesh if inplace else mesh.copy()
            fixed = fix_mesh_neuron(
                working_mesh,
                fill_holes=fill_holes,
                remove_fragments=remove_fragments,
            )
            return bid, orig, fixed
        except Exception as exc:
            raise RuntimeError(f"Mesh fixing failed for body ID {bid}: {exc}") from exc

    if parallel:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(_fix_one, items))
    else:
        results = [_fix_one(item) for item in items]

    for bid, orig, fixed in results:
        if return_originals and orig is not None:
            original_meshes[bid] = orig
        fixed_meshes[bid] = fixed

    if return_originals:
        return original_meshes, fixed_meshes
    return fixed_meshes
