---
layout: default
title: Technical API reference
permalink: /api-reference.html
---

# Technical API reference

This reference describes the public entry points in the current `src/` tree. It is a source-level reference, not a generated package API: the repository has no packaging metadata, and several modules import one another as top-level modules.

## Import setup and conventions

From the repository root, either add `src/` to `PYTHONPATH` or use the notebook pattern of adding both the repository root and `src/` to `sys.path`:

```python
from pathlib import Path
import sys

project_root = Path.cwd()
sys.path.insert(0, str(project_root / "src"))
```

The main data type is `navis.MeshNeuron`. Analysis mappings use integer body IDs as keys:

```python
mesh_by_id = {
    61997: mesh_a,
    117461: mesh_b,
}
```

| Convention | Meaning |
| --- | --- |
| Native coordinates | Coordinates remain in the units stored in the mesh. |
| `base_res` | Nanometres per native coordinate unit in `NeuronComp` and `NeuronProcessing`. |
| `nm_per_native_unit` | The corresponding scale in `DataConfig` and mesh loaders. |
| `threshold_nm` | Inclusive maximum distance in nanometres for the relevant metric. |
| `voxel_size_nm` | Shared-voxel grid side length in nanometres. |
| Area | Square nanometres unless the result is explicitly a fraction or score. |

## Configuration

### `config.DataConfig`

```python
DataConfig(
    mesh_dir: str | Path,
    nm_per_native_unit: Real = 8,
    annotation_path: str | Path | None = None,
)
```

Read-only properties are `mesh_dir`, `nm_per_native_unit`, and `annotation_path`. `to_native_unit(nm)` converts a nanometre distance to native units. Construction validates values but does not check that paths exist.

### `config.RunConfig`

```python
RunConfig(
    thresholds_nm: tuple[float, ...] | list[float],
    voxel_size_nm: tuple[float, ...] | list[float],
    workers: int = cpu_count() or 1,
    analysis_criteria: list[str] = [...],
    output_dir: str | Path = Path("data/results"),
)
```

Thresholds and voxel sizes must be non-empty, finite, duplicate-free sequences. Thresholds may be zero; voxel sizes must be positive. `workers` must be a positive integer. Properties are `thresholds_nm`, `voxel_size_nm`, `workers`, `analysis_criteria`, and `output_dir`.

The default criteria are `min_frac_adj_verts`, `shared_voxel_score`, `min_vertex_span_area`, `min_vertex_span_area_frac`, `save_adj_vertices`, and `mesh_density`.

### `config.VisualizationConfig`

A frozen dataclass with the fields `mode`, `results_csv`, `selection`, `top_n`, `body_pair`, `threshold_nm`, `ranking_scope`, and `output_dir`. It is used by the richer parser in `preprocessing/cli.py`; it is not required to call the analysis classes directly.

## Local runner API

Module: `runner` (executed as `python src/runner.py`).

```python
parse_args(argv: list[str] | None = None) -> argparse.Namespace
```

Parses the minimal runner options documented in [Architecture and workflows](workflows.html).

```python
run_analysis(
    mesh_dir_a: Path,
    mesh_dir_b: Path | None,
    thresholds_nm: list[float],
    voxel_sizes_nm: list[float],
    base_res: float,
    output_dir: Path,
) -> Path
```

Resolves the input directories, constructs the pair list, applies AABB pruning at each threshold, evaluates the module's `ANALYSIS_CRITERIA`, writes the timestamped CSV and metadata, and returns the CSV path. `mesh_dir_b=None` means within-cohort unique pairs. The module-level `ANALYSIS_CRITERIA` is `["shared_voxel_score", "min_vertex_span_area"]`.

```python
main(argv: list[str] | None = None) -> int
```

Parses command-line arguments, calls `run_analysis`, and returns an exit code.

## High-level simple API

Module: `simple_api` (or `src.simple_api` when using the repository-root import style).

Copy `.env.example` to `.env` in the repository root and set `NEUPRINT_API_KEY` to your token. Import `simple_api` and call its helpers; the shared neuPrint helper loads the token on first use. Reset the cache after changing credentials or datasets.

`NEUPRINT_SERVER` defaults to `https://neuprint.janelia.org`, `DATASET` to `male-cns:v1.0`, and `DEFAULT_LOD` to `0`. Missing, empty, and placeholder token values are rejected with a `ValueError` before a network request.

### `reset_cache()`

Drops the cached neuPrint client and all downloaded meshes.

### `get_total_surface`

```python
get_total_surface(
    body_id: int,
    method: str = "mesh",
    lod: int = 0,
    fix_mesh: bool = False,
) -> float
```

Returns total triangle-mesh surface area in nm². `method="mesh"` is the only implemented method. `lod=0` is highest detail; higher values request coarser meshes. `fix_mesh=True` applies the mesh-repair helper before measurement.

### `get_contact_area`

```python
get_contact_area(
    body_id_a: int,
    body_id_b: int,
    method: str = "proximity",
    threshold_nm: float = 30.0,
    voxel_size_nm: float = 200.0,
    lod: int = 0,
    fix_mesh: bool = False,
) -> float
```

| `method` | Returned value | Interpretation |
| --- | --- | --- |
| `proximity` | Minimum of the two directional sampled near-surface areas, in nm². | Works with open triangle meshes; an estimate, not exact biological contact area. |
| `vertex_span` | Minimum of the two vertex-span patch estimates, in nm². | Assumes locally uniform vertex spacing and passes the spacing precheck. |
| `voxel` | Shared-voxel score. | Unitless and count-based; despite the function name, this is not nm². |

### `get_relative_contact`

```python
get_relative_contact(
    body_id_a: int,
    body_id_b: int,
    method: str = "min_frac_adj_verts",
    threshold_nm: float = 50.0,
    voxel_size_nm: float = 200.0,
    lod: int = 0,
    fix_mesh: bool = False,
) -> float
```

Returns a dimensionless fraction.

| `method` | Meaning |
| --- | --- |
| `min_frac_adj_verts` | Minimum directional fraction of vertices within the threshold. |
| `vertex_span_frac` | Minimum of the vertex-span patch-area fraction for each neuron. |
| `combined_frac_adj_verts` | Adjacent vertices divided by all vertices across both meshes. |

The current relative-contact methods do not use `voxel_size_nm`; it remains in the signature for interface symmetry.

### `plot_contact`

```python
plot_contact(
    body_id_a: int,
    body_id_b: int,
    threshold_nm: float = 50.0,
    lod: int = 0,
    fix_mesh: bool = False,
)
```

Returns a Plotly figure containing both meshes and the adjacent vertices on each mesh. Call `.show()` to display it.

### `get_surface_in_roi`

```python
get_surface_in_roi(
    body_id: int,
    roi_name: str,
    lod: int = 0,
    fix_mesh: bool = False,
) -> float
```

Builds the selected ROI hull, clips the neuron to it, and returns the clipped surface area in nm². ROI operations require neuPrint access and a valid accepted hull.

### Batch and threshold-sweep helpers

These helpers use the same contact method names as `get_contact_area`: `proximity`, `vertex_span`, and `voxel`. The `lod` and `fix_mesh` arguments have the same meanings, and `max_workers=None` uses the available CPU count. The voxel method remains a unitless score rather than an area.

#### `get_contact_area_batch`

```python
get_contact_area_batch(
    pairs: Sequence[tuple[int, int]],
    method: str = "proximity",
    threshold_nm: float = 30.0,
    voxel_size_nm: float = 200.0,
    lod: int = 0,
    fix_mesh: bool = False,
    max_workers: int | None = None,
) -> list[dict]:
```

Fetches each unique body ID once, then compares the requested pairs concurrently using a shared `NeuronComp`. Returns one dictionary per input pair with `body_id_a`, `body_id_b`, and all requested metrics. An empty `pairs` sequence returns `[]`.

#### `get_contact_matrix`

```python
get_contact_matrix(
    body_ids: Sequence[int],
    method: str = "proximity",
    threshold_nm: float = 30.0,
    voxel_size_nm: float = 200.0,
    lod: int = 0,
    fix_mesh: bool = False,
    max_workers: int | None = None,
    batch_size: int = 1000,
) -> list[dict]:
```

Uses `NeuronComp.get_aabb_pair_batches` to skip non-overlapping pairs, then compares the surviving pairs in parallel. `batch_size` controls the number of pairs per AABB-pruning batch. Returns one dictionary per overlapping pair with `body_id_a`, `body_id_b`, and all requested metrics. Fewer than two unique body IDs returns `[]`.

#### `run_threshold_sweep`

```python
run_threshold_sweep(
    body_ids: Sequence[int],
    thresholds_nm: Sequence[float],
    method: str = "proximity",
    voxel_size_nm: float = 200.0,
    lod: int = 0,
    fix_mesh: bool = False,
    max_workers: int | None = None,
    batch_size: int = 1000,
) -> list[dict]:
```

Fetches the meshes once, then repeats the AABB-pruned parallel comparison for each threshold. Returns one dictionary per `(threshold, pair)` combination with `threshold_nm`, `body_id_a`, `body_id_b`, and all requested metrics. Fewer than two unique body IDs or an empty threshold sequence returns `[]`.

#### `get_total_surface_batch`

```python
get_total_surface_batch(
    body_ids: Sequence[int],
    method: str = "mesh",
    lod: int = 0,
    fix_mesh: bool = False,
    max_workers: int | None = None,
) -> dict[int, float]:
```

Computes total surface areas in parallel. Only `method="mesh"` is implemented. Returns a dictionary mapping each body ID to its surface area in nm²; an empty body-ID sequence returns `{}`.

## `NeuronComp`: pairwise contact analysis

Module: `mainprocessing.contact.neuron_comp`.

```python
NeuronComp(
    neurons: Mapping[int, navis.MeshNeuron] | None = None,
    *,
    load_dir: bool = False,
    meshdirs: list[Path] | None = None,
    wrap_as_meshneuron: bool = True,
    same_type: bool = False,
    run_conf: RunConfig | None = None,
    base_res: float = 8.0,
)
```

At least one neuron or a valid directory-loading configuration is required. The constructor builds vertex, axis-aligned-bounding-box, and KD-tree caches. `base_res` must be finite and strictly positive.

For face-aware analysis, prefer constructing the object from `MeshNeuron` instances that contain triangular faces. Directory loading in the current minimal path primarily loads vertex arrays; vertex-only metrics do not require faces.

### Construction and mesh access

| API | Purpose |
| --- | --- |
| `wrap_mesh_as_neuron(body_id, vertices, faces=None, *, units=None)` | Wrap raw arrays in a `MeshNeuron`. |
| `from_obj_dir(meshdirs, *, same_type=False, run_conf=None, base_res=8.0, units=None)` | Classmethod for directory-based construction. Review the current vertex-only loading behavior before requesting face-based metrics. |
| `get_meshneuron(body_id)` | Return the registered `MeshNeuron`. |
| `get_vertices(body_id, indices=None)` | Return all vertices or an indexed subset. |
| `set_vertices(body_id, vertices)` | Replace vertices and refresh bounds, KD-tree, and surface cache. |
| `get_native_units(real_units)` | Convert nm to native units using `base_res`. |

### Geometric primitives

| API | Purpose |
| --- | --- |
| `adjacent_vertex_indices(body_id_a, body_id_b, threshold_native)` | Return two arrays of vertex indices whose nearest vertex on the other mesh is within the inclusive native-unit threshold. |
| `get_mesh_surface_area_nm2(body_id)` | Return total triangle area in nm². |
| `sampled_surface_proximity_metrics(body_id_a, body_id_b, threshold_nm)` | Estimate bidirectional point-to-triangle proximity using seven deterministic samples per non-degenerate triangle. |
| `count_contact_vertices_by_voxel(body_id_a, body_id_b, adj_verts_idx, resolution_nm)` | Return `(voxel_min_counts, total_score)` for shared occupied voxels. |
| `triangle_patch_area_nm2(vertices, faces, adjacent_indices)` | Sum areas of triangles whose three vertices are all selected; returns nm². |
| `boxes_overlap(body_id_a, body_id_b, margin)` | Test native-coordinate AABBs expanded by `margin`. |
| `get_aabb_pair_batches(ids_a, ids_b=None, *, same_type=None, threshold_native, batch_size)` | Yield batches of AABB-qualified pairs. |

The proximity result contains:

- `sampled_surface_min_distance_nm`
- `sampled_surface_near_area_nm2_a` and `sampled_surface_near_area_nm2_b`
- `sampled_surface_near_area_nm2_min`
- `sampled_surface_near_area_fraction_a` and `sampled_surface_near_area_fraction_b`

### Vertex-span estimation

```python
check_vertex_span_surface_area_assumptions(
    body_id, vertex_indices, k_ring=6, relative_tolerance=0.1
) -> bool
```

Checks relative spread in each selected vertex's nearest-neighbor distances. It is a vertex-only screen; it does not prove triangle shape or mesh connectivity.

```python
vertex_span_surface_area(
    body_id_a,
    body_id_b,
    indices_a,
    indices_b,
    k_ring=6,
    weight_by_contact_neighbors=True,
) -> tuple[np.float64, np.float64]
```

Returns `(area_a, area_b)` in nm². The estimate uses mean nearest-neighbor spacing and an equilateral-tessellation area model. It does not use mesh faces. Nonempty patches must pass the spacing check; irregular meshes can raise `ValueError`.

### `compare_pair_in_memory`

```python
compare_pair_in_memory(
    body_id_a: int,
    body_id_b: int,
    threshold_nm: float,
    voxel_size_nm: float,
    analysis_criteria: list[str],
) -> dict[str, Any]
```

The first step always selects adjacent vertices using the threshold. Requested criteria then add the following results:

| Criterion | Result keys | Units or meaning |
| --- | --- | --- |
| `total_area_nm` | `total_area_nm_a`, `total_area_nm_b` | Total surface area; values are nm² despite the key suffix. |
| `shared_voxel_score` | `shared_voxel_score` | Unitless sum of minimum per-voxel vertex counts. |
| `sampled_surface_proximity` | The six proximity keys listed above | Distances in nm, areas in nm², fractions dimensionless. |
| `min_vertex_span_area` | `min_area`, `area_a`, `area_b` | Approximate patch areas in nm². |
| `min_vertex_span_area_frac` | `min_area_frac`, `area_frac_a`, `area_frac_b` | Vertex-span area divided by total mesh area; watertight meshes are expected. |
| `min_frac_adj_verts` | `min_frac_adj`, `frac_adj_a`, `frac_adj_b` | Directional adjacent-vertex fractions and their minimum. |
| `combined_frac_adj_verts` | `combined_frac_adj` | Adjacent vertices over all vertices of both meshes. |
| `save_adj_vertices` | `adj_vertices_a`, `adj_vertices_b` | Coordinate arrays in native units for plotting or export. |
| `mesh_density` | `mesh_density_a`, `mesh_density_b` | Trimesh density values; watertight meshes are expected. |

Request only the criteria needed for a run. In particular, requesting a face-based criterion with vertex-only meshes can raise an error rather than silently producing a meaningful area.

## ROI and anatomy processing

Module: `mainprocessing.anatomy.roi`.

### `NeuronProcessing`

```python
NeuronProcessing(base_res: float = 8.0, client: Client | None = None)
```

| API | Purpose |
| --- | --- |
| `get_available_rois(client=None)` | Return sorted ROI names exposed by the dataset. |
| `select_roi(roi_name=None, *, client=None, input_fn=input)` | Validate an exact name or interactively search ROI names. |
| `build_roi_hull(roi_name=None, *, client=None, input_fn=input, n_surface_samples=25000, max_input_points=35000, alpha_fractions=DEFAULT_ALPHA_FRACTIONS, random_seed=0)` | Fetch an ROI and fit a validated Open3D concave-hull envelope. |
| `save_roi_hull(roi_result, path)` | Pickle a complete `ROIHullResult` and return its path. |
| `load_roi_hull(path)` | Load and validate a saved `ROIHullResult`. |
| `clip_neuron_to_roi(neuron, roi_result)` | Subset vertices/faces inside an accepted hull; no new boundary triangles are created. |
| `intersect_neuron_with_roi(neuron, roi_result, *, engine=None)` | Boolean closed-solid intersection; both inputs must be valid volumes. |
| `get_neuprint_annotations(client, criteria)` | Fetch annotation rows; this legacy helper logs request failures and returns an empty DataFrame. |
| `get_neurontype_bybodyid(bodyId, dataset)` | Look up a type in a local annotation table. |
| `get_neurons_bytype(neuron_type, dataset)` | Filter a local annotation table by exact type. |
| `get_native_units(real_units)` | Convert nm to native units. |

`clip_neuron_to_roi` and `intersect_neuron_with_roi` answer different questions. Use clipping for an in-ROI subset, and Boolean intersection when a closed-solid result is required. Boolean intersection requires a watertight neuron and an available `manifold` or Blender backend.

### ROI result types

- `ConcaveHullCandidate`: alpha value, component count, watertightness, winding consistency, volume validity, sampled coverage, volume, and acceptance flag.
- `ConcaveHullFit`: selected mesh, acceptance flag, selected candidate, all candidates, coverage tolerance, and input/coverage point counts.
- `ROIHullResult`: `roi_name`, `source_volume`, `source_mesh`, `units`, and `fit`.

The fitting defaults are `DEFAULT_ALPHA_FRACTIONS = (0.025, 0.04, 0.06, 0.09, 0.13, 0.18, 0.25, 0.35, 0.5, 0.7, 1.0, 1.4)` and `MINIMUM_SURFACE_COVERAGE = 0.9995` (99.95% coverage).

`fit_open3d_concave_hull(mesh, *, n_surface_samples=25000, max_input_points=35000, alpha_fractions=DEFAULT_ALPHA_FRACTIONS, random_seed=0)` tries candidates from tight to loose. A candidate is accepted only when it is a valid single-component volume and covers at least 99.95% of the validation points within tolerance. Failed fits remain inspectable but cannot be used for clipping.

## Nearby-neuron detection

Module: `mainprocessing.anatomy.detection`.

```python
NeuronDetection(client: Client, base_res: float = 8.0)
```

```python
find_nearby_neurons(bodyId: int, threshold_nm: float | None = None) -> pd.DataFrame
```

Finds candidate neurons sharing any source ROI, downloads their meshes in batches, prunes with AABBs, and ranks exact FCL mesh-surface distances. The result has `bodyId` and `distance_nm` columns, sorted by distance and then body ID. An optional threshold is inclusive. An empty result has typed columns rather than an unstructured empty frame.

## Preprocessing APIs

Module: `preprocessing` and its submodules.

| Function | Purpose |
| --- | --- |
| `mesh_io.load_obj_vertices(obj_path)` | Read OBJ `v` records into an `(n, 3)` float array. |
| `mesh_io.get_all_mesh_paths(mesh_dir)` | Recursively discover numeric-stem OBJ files as `{body_id: path}`. |
| `mesh_io.load_obj_mesh(obj_path)` | Read vertices and triangulate polygonal faces, including negative OBJ indices. |
| `mesh_io.load_mesh_neuron(obj_path, body_id, type=None, nm_per_native_unit=8.0)` | Load a face-aware `MeshNeuron` with validated units and geometry. |
| `mesh_io.preload_mesh_neurons(mesh_paths, type, neuron_bids=None, use_neuprint=None, client=None, nm_per_native_unit=8.0)` | Load a non-empty body-ID registry with faces for navis analysis; file and geometry errors propagate. |
| `mesh_io.preload_meshes(mesh_paths)` | Load vertex arrays for a body-ID/path mapping. |
| `mesh_io.preload_meshbounds(mesh_vertices)` | Precompute AABB bounds. |
| `mesh_io.preload_meshtrees(mesh_vertices)` | Build reusable balanced SciPy KD-trees. |
| `mesh_repair.fix_mesh_neuron(mesh, fill_holes=True, remove_fragments=5)` | Clean and repair one mesh in place and return it. |
| `mesh_repair.navis_fix_mesh_dict(mesh_dict, flags, *, return_originals=False, parallel=False, max_workers=None)` | Apply repair flags to a mesh mapping; optionally return pre-fix snapshots. |
| `mesh_repair.remove_small_mesh_fragments(mesh, threshold)` | Remove connected components no larger than the threshold. |
| `neuprint_io.get_neuprint_token() -> str` | Load and validate `NEUPRINT_API_KEY` from the repository-root `.env` or the process environment; reject missing, empty, or placeholder values. |
| `neuprint_io.get_neuprint_client(ds="male-cns:v1.0", *, server="https://neuprint.janelia.org")` | Create a client using `NEUPRINT_API_KEY`; the repository-root `.env` is loaded regardless of the current working directory. |
| `neuprint_io.fetch_body_ids_by_type(client, neuron_type)` | Fetch sorted distinct body IDs for an exact type. |
| `neuprint_io.fetch_meshes_via_neuprint(c, nl, lod=0, *, with_synapses=True)` | Fetch a `NeuronList` of meshes. |
| `neuprint_io.get_mesh_dict(c, body_ids, lod=0)` | Fetch meshes into a body-ID dictionary and reject missing IDs. |
| `datasets.load_dataset(path, rename_map_path=None, nan_check_columns=None)` | Load Feather, Parquet, CSV, TSV, or text data, optionally rename columns and drop incomplete rows. |
| `datasets.fetch_medulla_column_pins(client)` | Fetch medulla column-pin positions with ROI and hemisphere fields. |
| `sftp_io.fetch_mesh_via_sftp(...)` | Async grouped OBJ download using the remote layout `{type}/{body_id}.obj`. |
| `sftp_io.fetch_via_sftp(...)` | Async recursive download of remote files or directories. |

The SFTP functions accept host, username, password, port, and optional known-hosts settings. Use a secret manager or local ignored credential input; do not place credentials in documentation, notebooks, or result metadata.

`preprocessing.cli.build_runner_argument_parser()` and `parse_runner_config(argv)` provide the richer parser and configuration objects described in the workflow compatibility notes. They are separate from the minimal `src/runner.py` parser.

## Dm4 bush and spline APIs

### Pipeline

```python
dm4_bush_pipeline(
    bid: int = 16333,
    label: str = "Dm4",
    client: Client | None = None,
    df_pins: pd.DataFrame | None = None,
    proj_root: Path | None = None,
    thresholds: tuple[int, ...] = (25, 50, 75, 100),
    voxelside: tuple[int, ...] = (200,),
    analysis_criteria: list[str] | None = None,
    lod: int = 1,
    entry_buffer_native: float = 600.0,
    synapse_snap_tol_native: float = 50.0,
    padding_nm: float = 2000.0,
    verbose: bool = True,
) -> dict[str, Any]
```

The pipeline fetches or reuses column pins, downloads the neuron mesh, fetches synapses, strips soma/cell-body-fiber geometry, builds splines, selects nearby splines, and projects vertices. It returns `run_config`, `mesh_dict`, `clean_mesh`, `strip_diagnostics`, `raw_syn`, `bushy_syn`, `filtered_pins`, `spline_dict`, `bush_analysis`, `selected_splines`, and `projections`.

If `proj_root` is omitted, the current implementation expects the working directory to be `src/` and derives the project root from it. Pass `proj_root` explicitly for a notebook or script launched elsewhere. A client can be supplied directly; otherwise the pipeline loads `NEUPRINT_API_KEY` from the repository-root `.env` or the process environment.

### Spline and mesh helpers

| API | Purpose |
| --- | --- |
| `bush.splines.build_splines(df_pins)` | Build piecewise-linear column splines keyed by `(hex1, hex2, hemi)`; single-pin columns are extended from a neighboring spline. |
| `bush.splines.strip_soma_and_cbf_geodesic(neuron, synapses, *, keep_compartments, cut_compartments, ...)` | Cut soma/CBF geometry using mesh geodesics while retaining relevant disconnected arbor islands. |
| `bush.geometry.split_bush_mesh_components(mesh)` | Return `(discarded, largest_component)` meshes. |
| `bush.geometry.heal_bush_mesh(...)` | Grow a cropped bush through bounded edge-connected faces; returns added source-face indices and a healed mesh. |
| `bush.geometry.pca_tangential_cutoff(vertices, faces, ...)` | Filter a mesh toward a PCA tangential sheet; returns cleaned arrays and diagnostic masks. |
| `bush.geometry.get_native_units(real_units)` | Convert a distance in nanometres to native units using the module's fixed `8 nm` scale. |

### `BushesamongTrees`

```python
BushesamongTrees(mesh_map: MeshMap, spline_map: SplineMap)
```

| API | Purpose |
| --- | --- |
| `parallel_map(function, items, max_workers=None)` | Apply a function concurrently while preserving input order; exceptions propagate to the caller. |
| `select_splines_in_neuron_bounds(body_id, *, padding_nm=2000.0, voxel_size_nm=8.0)` | Select splines with a sampled point near the mesh. |
| `iter_project_on_splines(body_id, splines_dict, *, voxel_size_nm=8.0)` | Yield `(column_key, projection_dataframe)` pairs. |
| `snap_vertices_to_spline(col_key, body_id, voxel_size_nm=8)` | Project every source vertex to the closest spline segment. |
| `dm4_spline_projection_distribution(projections, ...)` | Plot projection histograms/KDEs and return mode summaries. |
| `find_vertical_bush_boundary(vertex_projection, spline_points, *, voxel_size_nm, ...)` | Find the main KDE-mode arclength interval. |
| `find_splinal_plane_origin(...)`, `get_plane(...)`, `project_vertices_to_plane(...)` | Construct and use a plane normal to a spline tangent. |
| `get_aliasing_error_from_hist(...)` | Compare column clouds using normalized histogram intersection; returns `AliasingResult`. |
| `find_horizontal_bush_boundary(plane_projection, *, eps_nm=500.0, min_samples=10, ...)` | Select a DBSCAN cluster near the spline origin. |
| `get_bush_from_boundaries(horizontal_boundary, vertical_boundary, neuron, vertex_projection=None)` | Crop to fully enclosed faces and return a `BushMeshResult`. |

Projection dataframes retain `vertex_index`, native XYZ coordinates, segment information, `arclength_nm`, projected native coordinates, and `radial_distance_nm`. Plane projections use `plane_u_nm`, `plane_v_nm`, and `plane_offset_nm`.

### Bush data types

`ColumnKey` is the `(hex1, hex2, hemi)` tuple used to identify a medulla column. `SplineMap` maps column keys to spline point arrays, and `MeshMap` maps body IDs to `MeshNeuron` objects.

| Type | Fields and meaning |
| --- | --- |
| `VerticalBushBoundary` | `mode_s_nm`, `lower_s_nm`, and `upper_s_nm` define the main-mode arclength interval; `mode_xyz_native`, `lower_xyz_native`, and `upper_xyz_native` store the corresponding native coordinates; `percentile` records the captured vertex fraction. |
| `SplinePlaneFrame` | `origin_xyz`, `tangent_xyz`, `axis_u_xyz`, and `axis_v_xyz` define a plane normal to a spline tangent; `origin_s_nm` stores its arclength origin. |
| `HorizontalBushBoundary` | `selected_vertex_indices` and `selected_points_uv_nm` identify the DBSCAN-selected source vertices and their plane coordinates; `labels` contains all cluster labels and `selected_label` identifies the chosen cluster. |
| `BushMeshResult` | `mesh` is the cropped mesh; `source_vertex_indices` and `source_face_indices` map it back to the source mesh; `discarded_vertex_count` records retention diagnostics. |
| `AliasingResult` | `neighbor_scores` contains neighboring-column scores, `all_pairs_matrix` contains all-pairs scores, and `per_column_summary` contains per-column summaries. |

## Reporting and visualization

### Reporting

| API | Purpose |
| --- | --- |
| `export.add_metadata(metadata=None)` | Build a `{"meta": ...}` metadata mapping with a default `units` field. |
| `export.export_to_csv(records, export_dir, filename, other_flags=None, metadata=None)` | Write a timestamped CSV and companion metadata JSON; return the CSV path. |
| `export.export_voxel_counts(voxel_counts, output_path, *, adjacent_vertices, neuron_ids, voxel_size, contact_area_nm2=None)` | Write adjacent-vertex, voxel, and summary rows to CSV or TSV. |
| `document.comparison_report(export_dir, all_contact_records, *, include_empty=False, thresholds_nm=(), voxel_sizes_nm=())` | Write threshold/voxel summary and pair CSVs for records containing `score` and `min_contact_area`. |
| `document.write_run_document(...)` | Write a Markdown run report with relative links to existing artifacts. |

### Visualization

| API | Purpose |
| --- | --- |
| `viz.static.plot_3d_points(points, *, ax=None, colors=None, voxel_indices=None, voxel_size=None, ...)` | Return a Matplotlib figure and 3D axes for one or more labeled point clouds. |
| `viz.interactive.plot_3d_points_interactive(points, output_html=None, *, backend="plotly", ...)` | Save a standalone Plotly HTML file or delegate to the Matplotlib backend; returns the figure, not the generated path. |
| `viz.interactive.visualize_contact_results(results_csv, mesh_dir_a, mesh_dir_b=None, *, ...)` | Select saved pairs by area, score, or exact body pair and return HTML paths. This helper has the CSV and constructor compatibility issues described in [Architecture and workflows](workflows.html). |
| `viz.navis_view.navis_visualize(body_id_mesh_dict, results, body_ids)` | Return a navis/Plotly figure with both meshes and `adj_vertices_a`/`adj_vertices_b` highlighted. |

Plotly HTML helpers insert a timestamp into the requested filename and do not automatically open a browser.

## Validation and error behavior

Public configuration and geometry APIs generally validate types, finite values, positive scales, array shapes, face indices, and body-ID membership. Invalid inputs raise informative `TypeError`, `ValueError`, `FileNotFoundError`, or backend-specific errors. Do not treat an empty result as permission to ignore a failed fetch or malformed mesh; inspect the exception and the input assumptions.

For reproducible analyses, record the coordinate scale, thresholds, voxel sizes, LOD, repair flags, dataset, and source body IDs in the output metadata.
