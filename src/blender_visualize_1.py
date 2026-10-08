"""Build a Blender point-cloud scene from ``blender_run_1.py``'s CSV export.

Run this file either from Blender's Scripting workspace (open the saved
``src/blender_visualize_1.py`` in the Text Editor and choose Run Script) or
from the command line, for example:

    blender --python src/blender_visualize_1.py

The input path below is editable for custom exports. Mesh coordinates remain
in their original coordinate frame; the viewport is simply aimed at their
combined bounds for a useful first view.
"""

import csv
import math
from pathlib import Path

import bpy


PROJECT_DIRECTORY_OVERRIDE: Path | None = None


def project_root_from_file(file_path: str | Path) -> Path | None:
    """Find the repository root above a saved script or Blender project file."""
    path = Path(file_path).expanduser().resolve()
    for candidate in (path.parent, *path.parents):
        if (candidate / "src").is_dir() and (candidate / "data" / "run1.0").is_dir():
            return candidate
    return None


def project_directory() -> Path:
    """Find the repository root in both command-line and Text Editor runs."""
    if PROJECT_DIRECTORY_OVERRIDE is not None:
        configured_root = PROJECT_DIRECTORY_OVERRIDE.expanduser().resolve()
        if not configured_root.is_dir():
            raise FileNotFoundError(f"Configured project directory not found: {configured_root}")
        return configured_root

    script_path = globals().get("__file__")
    if script_path:
        discovered_root = project_root_from_file(script_path)
        if discovered_root is not None:
            return discovered_root

    # Blender's in-app Text Editor may execute a text datablock without
    # defining __file__; use the saved text path when Blender provides one.
    active_space = getattr(bpy.context, "space_data", None)
    active_text = getattr(active_space, "text", None)
    if active_text is not None and active_text.filepath:
        text_path = bpy.path.abspath(active_text.filepath)
        discovered_root = project_root_from_file(text_path)
        if discovered_root is not None:
            return discovered_root

    # A .blend saved inside the repository also provides a reliable anchor.
    blend_path = getattr(bpy.data, "filepath", "")
    if blend_path:
        discovered_root = project_root_from_file(blend_path)
        if discovered_root is not None:
            return discovered_root

    raise RuntimeError(
        "Could not locate the project root. Save the Blender file inside the "
        "project, open src/blender_visualize_1.py from the project, or set "
        "PROJECT_DIRECTORY_OVERRIDE to the repository folder."
    )


PROJECT_DIRECTORY = project_directory()
CSV_PATH = PROJECT_DIRECTORY / "data/run1.0/blender_adjacent_vertices.csv"
COLLECTION_NAME = "Adjacent Vertex Workflow"
FULL_COLORS = {
    "Dm4": (0.20, 0.55, 0.95, 1.0),
    "L3": (0.95, 0.55, 0.15, 1.0),
}
ADJACENT_COLORS = {
    "Dm4": (0.10, 0.95, 0.85, 1.0),
    "L3": (1.00, 0.15, 0.55, 1.0),
}
FULL_POINT_RADIUS = 0.8
ADJACENT_POINT_RADIUS = 2.0


def read_vertex_groups(csv_path: str | Path) -> dict[tuple[str, str], list[tuple[float, float, float]]]:
    """Read and validate coordinate groups while preserving empty overlays."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Vertex CSV not found: {path}")

    required_columns = {"mesh_label", "point_type", "x", "y", "z"}
    groups: dict[tuple[str, str], list[tuple[float, float, float]]] = {}
    with path.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                f"Vertex CSV must contain columns: {', '.join(sorted(required_columns))}"
            )

        for row_number, row in enumerate(reader, start=2):
            mesh_label = row["mesh_label"]
            point_type = row["point_type"]
            if not mesh_label:
                raise ValueError(f"Missing mesh label in CSV row {row_number}")
            if point_type not in {"full", "adjacent"}:
                raise ValueError(f"Unsupported point type in CSV row {row_number}: {point_type}")

            try:
                point = (float(row["x"]), float(row["y"]), float(row["z"]))
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid coordinates in CSV row {row_number}") from error
            if not all(math.isfinite(value) for value in point):
                raise ValueError(f"Non-finite coordinates in CSV row {row_number}")

            groups.setdefault((mesh_label, "full"), [])
            groups.setdefault((mesh_label, "adjacent"), [])
            groups[(mesh_label, point_type)].append(point)

    if not groups:
        raise ValueError(f"Vertex CSV contains no coordinate rows: {path}")
    if any(not points for (label, point_type), points in groups.items() if point_type == "full"):
        raise ValueError("Every mesh must contain at least one full-cloud vertex")
    return groups


def workflow_collection() -> bpy.types.Collection:
    """Replace only this workflow's old collection, leaving the rest of the scene intact."""
    collection = bpy.data.collections.get(COLLECTION_NAME)
    if collection is None:
        collection = bpy.data.collections.new(COLLECTION_NAME)
        bpy.context.scene.collection.children.link(collection)
        return collection

    # Remove only objects tagged by an earlier run, not anything a user may
    # have placed in this collection themselves.
    for old_object in list(collection.objects):
        if old_object.get("adjacent_vertex_workflow") is not True:
            continue
        old_mesh = old_object.data if old_object.type == "MESH" else None
        bpy.data.objects.remove(old_object, do_unlink=True)
        if old_mesh is not None and old_mesh.users == 0:
            bpy.data.meshes.remove(old_mesh)

    # Release only orphaned data blocks bearing this workflow's reserved names.
    for node_group in list(bpy.data.node_groups):
        if node_group.name.startswith("Adjacency Markers |") and node_group.users == 0:
            bpy.data.node_groups.remove(node_group)
    for material in list(bpy.data.materials):
        if material.name.startswith("Adjacency |") and material.users == 0:
            bpy.data.materials.remove(material)
    return collection


def create_material(mesh_label: str, point_type: str, color: tuple[float, float, float, float]) -> bpy.types.Material:
    """Create a viewport/render material for one visually distinct point group."""
    suffix = "Adjacent" if point_type == "adjacent" else "Full"
    material = bpy.data.materials.new(f"Adjacency | {mesh_label} | {suffix}")
    material.diffuse_color = color
    material.use_nodes = True
    principled = material.node_tree.nodes.get("Principled BSDF")
    if principled is not None:
        principled.inputs["Base Color"].default_value = color
    return material


def create_point_marker_nodes(
    point_object: bpy.types.Object,
    *,
    radius: float,
    material: bpy.types.Material,
) -> None:
    """Instance one tiny ico-sphere on every cloud vertex without duplicating objects."""
    # The source mesh stores one vertex per coordinate; instancing one shared
    # low-poly ico-sphere keeps hundreds of thousands of markers manageable.
    node_group = bpy.data.node_groups.new(
        f"Adjacency Markers | {point_object.name}",
        "GeometryNodeTree",
    )
    if hasattr(node_group, "interface"):
        node_group.interface.new_socket(
            name="Geometry",
            in_out="INPUT",
            socket_type="NodeSocketGeometry",
        )
        node_group.interface.new_socket(
            name="Geometry",
            in_out="OUTPUT",
            socket_type="NodeSocketGeometry",
        )
    else:
        node_group.inputs.new("NodeSocketGeometry", "Geometry")
        node_group.outputs.new("NodeSocketGeometry", "Geometry")

    nodes = node_group.nodes
    links = node_group.links
    group_input = nodes.new("NodeGroupInput")
    group_input.location = (-500, 100)
    point_instance = nodes.new("GeometryNodeInstanceOnPoints")
    point_instance.location = (250, 100)
    sphere = nodes.new("GeometryNodeMeshIcoSphere")
    sphere.location = (-500, -150)
    sphere.inputs[0].default_value = radius
    sphere.inputs[1].default_value = 1
    set_material = nodes.new("GeometryNodeSetMaterial")
    set_material.location = (-250, -150)
    set_material.inputs["Material"].default_value = material
    group_output = nodes.new("NodeGroupOutput")
    group_output.location = (500, 100)

    links.new(group_input.outputs["Geometry"], point_instance.inputs["Points"])
    links.new(sphere.outputs["Mesh"], set_material.inputs["Geometry"])
    links.new(set_material.outputs["Geometry"], point_instance.inputs["Instance"])
    links.new(point_instance.outputs["Instances"], group_output.inputs["Geometry"])

    marker_modifier = point_object.modifiers.new("Visible point markers", "NODES")
    marker_modifier.node_group = node_group


def create_point_cloud(
    collection: bpy.types.Collection,
    mesh_label: str,
    point_type: str,
    points: list[tuple[float, float, float]],
) -> bpy.types.Object:
    """Make a point-only source mesh and dress its vertices as colored markers."""
    display_name = f"{mesh_label} | {'Adjacent' if point_type == 'adjacent' else 'Full'}"
    mesh = bpy.data.meshes.new(f"{display_name} Coordinates")
    mesh.from_pydata(points, [], [])
    mesh.update()
    point_object = bpy.data.objects.new(display_name, mesh)
    point_object["adjacent_vertex_workflow"] = True
    collection.objects.link(point_object)

    color = (
        ADJACENT_COLORS.get(mesh_label, (0.95, 0.20, 0.75, 1.0))
        if point_type == "adjacent"
        else FULL_COLORS.get(mesh_label, (0.25, 0.65, 0.95, 1.0))
    )
    point_object.color = color
    material = create_material(mesh_label, point_type, color)
    point_object.data.materials.append(material)

    if points:
        marker_radius = ADJACENT_POINT_RADIUS if point_type == "adjacent" else FULL_POINT_RADIUS
        create_point_marker_nodes(point_object, radius=marker_radius, material=material)
    else:
        point_object.hide_viewport = True
        point_object.hide_render = True
    return point_object


def aim_view_at_points(
    collection: bpy.types.Collection,
    points: list[tuple[float, float, float]],
) -> None:
    """Select this workflow's points and frame them without moving their coordinates."""
    if not points:
        return

    workflow_objects = list(collection.objects)
    for scene_object in bpy.context.view_layer.objects:
        scene_object.select_set(False)
    for scene_object in workflow_objects:
        scene_object.select_set(True)
    if workflow_objects:
        bpy.context.view_layer.objects.active = workflow_objects[0]

    # Explicitly run the viewport's Frame Selected operator in a 3D View
    # context; assignments through a Text Editor context can otherwise leave
    # the visible viewport centered at the world origin.
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.shading.color_type = "MATERIAL"
                window_region = next(
                    (region for region in area.regions if region.type == "WINDOW"),
                    None,
                )
                if window_region is not None:
                    with bpy.context.temp_override(
                        window=window,
                        area=area,
                        region=window_region,
                    ):
                        bpy.ops.view3d.view_selected(use_all_regions=False)


def main() -> None:
    """Load the prepared CSV and create a reusable four-layer point-cloud scene."""
    # Separate source clouds and adjacency overlays become four independently
    # toggleable Blender objects, matching the notebook's labeled plot layers.
    groups = read_vertex_groups(CSV_PATH)
    collection = workflow_collection()

    all_points: list[tuple[float, float, float]] = []
    for (mesh_label, point_type), points in groups.items():
        create_point_cloud(collection, mesh_label, point_type, points)
        if point_type == "full":
            all_points.extend(points)

    # Keep the coordinate origin meaningful, but select and frame the distant data.
    bpy.context.scene.cursor.location = (0.0, 0.0, 0.0)
    aim_view_at_points(collection, all_points)
    print(f"Created {len(groups)} labeled point groups from {CSV_PATH}")


if __name__ == "__main__":
    main()
