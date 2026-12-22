---
layout: default
title: Technical API reference
permalink: /api-reference.html
---

# Technical API reference

This reference describes the public entry points in the current `src/` tree. It is a source-level reference, not a generated package API: the repository has no packaging metadata, and several modules import one another as top-level modules.

<details>
<summary><strong>Import setup and conventions</strong></summary>

### Import setup and conventions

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

</details>

<details>
<summary><strong>Configuration</strong></summary>

### Configuration

#### `config.DataConfig`

<!-- pdoc:start config.DataConfig -->
```python
DataConfig(
    mesh_dir: str | Path,
    nm_per_native_unit: Real = 8,
    annotation_path: str | Path | None = None,
)
```

Input locations and the coordinate scale of loaded meshes. The scale assumes isotropic coordinates: the same number of nanometres per native coordinate unit along every axis. Construction does not check whether the input paths exist.
<!-- pdoc:end config.DataConfig -->

Read-only properties are `mesh_dir`, `nm_per_native_unit`, and `annotation_path`. `to_native_unit(nm)` converts a nanometre distance to native units.

#### `config.RunConfig`

<!-- pdoc:start config.RunConfig -->
```python
RunConfig(
    thresholds_nm: tuple[float, ...] | list[float],
    voxel_size_nm: tuple[float, ...] | list[float],
    workers: int = cpu_count() or 1,
    analysis_criteria: list[str] = [...],
    output_dir: str | Path = Path("data/results"),
)
```

Experiment and execution settings for a threshold sweep. Distances are specified in nanometres. Threshold order is preserved. A single-threshold run uses a one-element sequence. `output_dir` is the root under which the runner creates a unique directory for each run.
<!-- pdoc:end config.RunConfig -->

Thresholds and voxel sizes must be non-empty, finite, duplicate-free sequences. Thresholds may be zero; voxel sizes must be positive. `workers` must be a positive integer. Properties are `thresholds_nm`, `voxel_size_nm`, `workers`, `analysis_criteria`, and `output_dir`.

The default criteria are `min_frac_adj_verts`, `shared_voxel_score`, `min_vertex_span_area`, `min_vertex_span_area_frac`, `save_adj_vertices`, and `mesh_density`.

#### `config.VisualizationConfig`

<!-- pdoc:start config.VisualizationConfig -->
A frozen dataclass with the fields `mode`, `results_csv`, `selection`, `top_n`, `body_pair`, `threshold_nm`, `ranking_scope`, and `output_dir`. CLI-selected mode and options for contact-patch visualization.
<!-- pdoc:end config.VisualizationConfig -->

It is used by the richer parser in `preprocessing/cli.py`; it is not required to call the analysis classes directly.

</details>

<details>
<summary><strong>Local runner API</strong></summary>

### Local runner API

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

</details>

<details>
<summary><strong>High-level simple API</strong></summary>

### High-level simple API

Module: `simple_api` (or `src.simple_api` when using the repository-root import style).

Copy `.env.example` to `.env` in the repository root and set `NEUPRINT_API_KEY` to your token. Import `simple_api` and call its helpers; the shared neuPrint helper loads the token on first use. Reset the cache after changing credentials or datasets.

`NEUPRINT_SERVER` defaults to `https://neuprint.janelia.org`, `DATASET` to `male-cns:v1.0`, and `DEFAULT_LOD` to `0`. Missing, empty, and placeholder token values are rejected with a `ValueError` before a network request.

#### `reset_cache()`

<!-- pdoc:start simple_api.reset_cache -->
Drops the cached neuPrint client and all downloaded meshes.
<!-- pdoc:end simple_api.reset_cache -->

#### `get_total_surface`

<!-- pdoc:start simple_api.get_total_surface -->
```python
get_total_surface(
    body_id: int,
    method: str = "mesh",
    lod: int = 0,
    fix_mesh: bool = False,
) -> float
```

Return the total surface area of one neuron in square nanometers. `method="mesh"` is the only implemented method. `lod=0` is highest detail; higher values request coarser meshes. `fix_mesh=True` applies the mesh-repair helper before measurement.
<!-- pdoc:end simple_api.get_total_surface -->

#### `get_contact_area`

<!-- pdoc:start simple_api.get_contact_area -->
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

Return the estimated contact area between two neurons in square nanometers. Methods: `proximity` (sampled near-surface areas, an estimate), `vertex_span` (vertex-span patch estimates), `voxel` (shared-voxel score, unitless).
<!-- pdoc:end simple_api.get_contact_area -->

| `method` | Returned value | Interpretation |
| --- | --- | --- |
| `proximity` | Minimum of the two directional sampled near-surface areas, in nm². | Works with open triangle meshes; an estimate, not exact biological contact area. |
| `vertex_span` | Minimum of the two vertex-span patch estimates, in nm². | Assumes locally uniform vertex spacing and passes the spacing precheck. |
| `voxel` | Shared-voxel score. | Unitless and count-based; despite the function name, this is not nm². |

#### `get_relative_contact`

<!-- pdoc:start simple_api.get_relative_contact -->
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

Return relative contact between two neurons as a dimensionless fraction. Methods: `min_frac_adj_verts`, `vertex_span_frac`, `combined_frac_adj_verts`. The current relative-contact methods do not use `voxel_size_nm`; it remains in the signature for interface symmetry.
<!-- pdoc:end simple_api.get_relative_contact -->

Returns a dimensionless fraction.

| `method` | Meaning |
| --- | --- |
| `min_frac_adj_verts` | Minimum directional fraction of vertices within the threshold. |
| `vertex_span_frac` | Minimum of the vertex-span patch-area fraction for each neuron. |
| `combined_frac_adj_verts` | Adjacent vertices divided by all vertices across both meshes. |

#### `plot_contact`

<!-- pdoc:start simple_api.plot_contact -->
```python
plot_contact(
    body_id_a: int,
    body_id_b: int,
    threshold_nm: float = 50.0,
    lod: int = 0,
    fix_mesh: bool = False,
)
```

Return an interactive plotly figure of two neurons and their contact vertices. Call `.show()` to display it.
<!-- pdoc:end simple_api.plot_contact -->

#### `get_surface_in_roi`

<!-- pdoc:start simple_api.get_surface_in_roi -->
```python
get_surface_in_roi(
    body_id: int,
    roi_name: str,
    lod: int = 0,
    fix_mesh: bool = False,
) -> float
```

Return the surface area of the part of one neuron inside a named ROI in nm². Builds the selected ROI hull, clips the neuron to it, and returns the clipped surface area. ROI operations require neuPrint access and a valid accepted hull.
<!-- pdoc:end simple_api.get_surface_in_roi -->

#### Batch and threshold-sweep helpers

These helpers use the same contact method names as `get_contact_area`: `proximity`, `vertex_span`, and `voxel`. The `lod` and `fix_mesh` arguments have the same meanings, and `max_workers=None` uses the available CPU count. The voxel method remains a unitless score rather than an area.

##### `get_contact_area_batch`

<!-- pdoc:start simple_api.get_contact_area_batch -->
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
<!-- pdoc:end simple_api.get_contact_area_batch -->

##### `get_contact_matrix`

<!-- pdoc:start simple_api.get_contact_matrix -->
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
<!-- pdoc:end simple_api.get_contact_matrix -->

##### `run_threshold_sweep`

<!-- pdoc:start simple_api.run_threshold_sweep -->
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
<!-- pdoc:end simple_api.run_threshold_sweep -->

##### `get_total_surface_batch`

<!-- pdoc:start simple_api.get_total_surface_batch -->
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
<!-- pdoc:end simple_api.get_total_surface_batch -->

</details>

<details>
<summary><strong>NeuronComp: pairwise contact analysis</strong></summary>

### NeuronComp: pairwise contact analysis

Module: `mainprocessing.contact.neuron_comp`.

<!-- pdoc:start mainprocessing.contact.neuron_comp.NeuronComp -->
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

Contact calculations for neuron meshes using a single unified body-ID mapping. All meshes are stored in a single `body_id -> MeshNeuron` dictionary. Pairwise comparisons pass two body IDs into methods that resolve both against the same underlying mappings. Mesh coordinates are stored in dataset-native units. `base_res` converts between those units and nanometers for length- and area-based methods.
<!-- pdoc:end mainprocessing.contact.neuron_comp.NeuronComp -->

At least one neuron or a valid directory-loading configuration is required. The constructor builds vertex, axis-aligned-bounding-box, and KD-tree caches. `base_res` must be finite and strictly positive.

For face-aware analysis, prefer constructing the object from `MeshNeuron` instances that contain triangular faces. Directory loading in the current minimal path primarily loads vertex arrays; vertex-only metrics do not require faces.

#### Construction and mesh access

##### `wrap_mesh_as_neuron`

<!-- pdoc:start mainprocessing.contact.neuron_comp.NeuronComp.wrap_mesh_as_neuron -->
```python
wrap_mesh_as_neuron(body_id: int, vertices: np.ndarray, faces: np.ndarray | None = None, *, units: str | None = None) -> navis.MeshNeuron
```

Wrap raw mesh arrays (e.g., from a manually loaded `.obj`) in a `MeshNeuron`.
<!-- pdoc:end mainprocessing.contact.neuron_comp.NeuronComp.wrap_mesh_as_neuron -->

Wrap raw arrays in a `MeshNeuron`.

##### `from_obj_dir`

<!-- pdoc:start mainprocessing.contact.neuron_comp.NeuronComp.from_obj_dir -->
```python
from_obj_dir(meshdirs: list[Path], *, same_type: bool = False, run_conf: RunConfig | None = None, base_res: float = 8.0, units: str | None = None) -> NeuronComp
```

Load `.obj` files from disk, wrap them in `navis.MeshNeuron`, and build `NeuronComp`.
<!-- pdoc:end mainprocessing.contact.neuron_comp.NeuronComp.from_obj_dir -->

Classmethod for directory-based construction. Review the current vertex-only loading behavior before requesting face-based metrics.

##### `get_meshneuron`

<!-- pdoc:start mainprocessing.contact.neuron_comp.NeuronComp.get_meshneuron -->
```python
get_meshneuron(body_id: int) -> navis.MeshNeuron
```

Return the registered `MeshNeuron`.
<!-- pdoc:end mainprocessing.contact.neuron_comp.NeuronComp.get_meshneuron -->

Return the registered `MeshNeuron`.

##### `get_vertices`

<!-- pdoc:start mainprocessing.contact.neuron_comp.NeuronComp.get_vertices -->
```python
get_vertices(body_id: int, indices: Sequence[int] | None = None) -> np.ndarray
```

Return all vertices or an indexed subset.
<!-- pdoc:end mainprocessing.contact.neuron_comp.NeuronComp.get_vertices -->

Return all vertices or an indexed subset.

##### `set_vertices`

<!-- pdoc:start mainprocessing.contact.neuron_comp.NeuronComp.set_vertices -->
```python
set_vertices(body_id: int, vertices: np.ndarray) -> None
```

Replace vertices and refresh bounds, KD-tree, and surface cache.
<!-- pdoc:end mainprocessing.contact.neuron_comp.NeuronComp.set_vertices -->

Replace vertices and refresh bounds, KD-tree, and surface cache.

##### `get_native_units`

<!-- pdoc:start mainprocessing.contact.neuron_comp.NeuronComp.get_native_units -->
```python
get_native_units(real_units: float) -> float
```

Convert nm to native units using `base_res`.
<!-- pdoc:end mainprocessing.contact.neuron_comp.NeuronComp.get_native_units -->

Convert nm to native units using `base_res`.

#### Geometric primitives

##### `adjacent_vertex_indices`

<!-- pdoc:start mainprocessing.contact.neuron_comp.NeuronComp.adjacent_vertex_indices -->
```python
adjacent_vertex_indices(body_id_a: int, body_id_b: int, threshold_native: float) -> tuple[np.ndarray, np.ndarray]
```

Return two arrays of vertex indices whose nearest vertex on the other mesh is within the inclusive native-unit threshold.
<!-- pdoc:end mainprocessing.contact.neuron_comp.NeuronComp.adjacent_vertex_indices -->

Return two arrays of vertex indices whose nearest vertex on the other mesh is within the inclusive native-unit threshold.

##### `get_mesh_surface_area_nm2`

<!-- pdoc:start mainprocessing.contact.neuron_comp.NeuronComp.get_mesh_surface_area_nm2 -->
```python
get_mesh_surface_area_nm2(body_id: int) -> float
```

Return total triangle area in nm².
<!-- pdoc:end mainprocessing.contact.neuron_comp.NeuronComp.get_mesh_surface_area_nm2 -->

Return total triangle area in nm².

##### `sampled_surface_proximity_metrics`

<!-- pdoc:start mainprocessing.contact.neuron_comp.NeuronComp.sampled_surface_proximity_metrics -->
```python
sampled_surface_proximity_metrics(body_id_a: int, body_id_b: int, threshold_nm: float) -> dict[str, Any]
```

Estimate bidirectional point-to-triangle proximity using seven deterministic samples per non-degenerate triangle.
<!-- pdoc:end mainprocessing.contact.neuron_comp.NeuronComp.sampled_surface_proximity_metrics -->

Estimate bidirectional point-to-triangle proximity using seven deterministic samples per non-degenerate triangle.

The proximity result contains:

- `sampled_surface_min_distance_nm`
- `sampled_surface_near_area_nm2_a` and `sampled_surface_near_area_nm2_b`
- `sampled_surface_near_area_nm2_min`
- `sampled_surface_near_area_fraction_a` and `sampled_surface_near_area_fraction_b`

##### `count_contact_vertices_by_voxel`

<!-- pdoc:start mainprocessing.contact.neuron_comp.NeuronComp.count_contact_vertices_by_voxel -->
```python
count_contact_vertices_by_voxel(body_id_a: int, body_id_b: int, adj_verts_idx: tuple[np.ndarray, np.ndarray], resolution_nm: float) -> tuple[dict, float]
```

Return `(voxel_min_counts, total_score)` for shared occupied voxels.
<!-- pdoc:end mainprocessing.contact.neuron_comp.NeuronComp.count_contact_vertices_by_voxel -->

Return `(voxel_min_counts, total_score)` for shared occupied voxels.

##### `triangle_patch_area_nm2`

<!-- pdoc:start mainprocessing.contact.neuron_comp.NeuronComp.triangle_patch_area_nm2 -->
```python
triangle_patch_area_nm2(vertices: np.ndarray, faces: np.ndarray, adjacent_indices: np.ndarray) -> float
```

Sum areas of triangles whose three vertices are all selected; returns nm².
<!-- pdoc:end mainprocessing.contact.neuron_comp.NeuronComp.triangle_patch_area_nm2 -->

Sum areas of triangles whose three vertices are all selected; returns nm².

##### `boxes_overlap`

<!-- pdoc:start mainprocessing.contact.neuron_comp.NeuronComp.boxes_overlap -->
```python
boxes_overlap(body_id_a: int, body_id_b: int, margin: float) -> bool
```

Test native-coordinate AABBs expanded by `margin`.
<!-- pdoc:end mainprocessing.contact.neuron_comp.NeuronComp.boxes_overlap -->

Test native-coordinate AABBs expanded by `margin`.

##### `get_aabb_pair_batches`

<!-- pdoc:start mainprocessing.contact.neuron_comp.NeuronComp.get_aabb_pair_batches -->
```python
get_aabb_pair_batches(ids_a: Sequence[int], ids_b: Sequence[int] | None = None, *, same_type: bool | None = None, threshold_native: float, batch_size: int) -> Iterator[list[tuple[int, int]]]
```

Yield batches of AABB-qualified pairs.
<!-- pdoc:end mainprocessing.contact.neuron_comp.NeuronComp.get_aabb_pair_batches -->

Yield batches of AABB-qualified pairs.

#### Vertex-span estimation

##### `check_vertex_span_surface_area_assumptions`

<!-- pdoc:start mainprocessing.contact.neuron_comp.NeuronComp.check_vertex_span_surface_area_assumptions -->
```python
check_vertex_span_surface_area_assumptions(body_id: int, vertex_indices: np.ndarray, k_ring: int = 6, relative_tolerance: float = 0.1) -> bool
```

Checks relative spread in each selected vertex's nearest-neighbor distances. It is a vertex-only screen; it does not prove triangle shape or mesh connectivity.
<!-- pdoc:end mainprocessing.contact.neuron_comp.NeuronComp.check_vertex_span_surface_area_assumptions -->

Checks relative spread in each selected vertex's nearest-neighbor distances. It is a vertex-only screen; it does not prove triangle shape or mesh connectivity.

##### `vertex_span_surface_area`

<!-- pdoc:start mainprocessing.contact.neuron_comp.NeuronComp.vertex_span_surface_area -->
```python
vertex_span_surface_area(body_id_a: int, body_id_b: int, indices_a: np.ndarray, indices_b: np.ndarray, k_ring: int = 6, weight_by_contact_neighbors: bool = True) -> tuple[np.float64, np.float64]
```

Returns `(area_a, area_b)` in nm². The estimate uses mean nearest-neighbor spacing and an equilateral-tessellation area model. It does not use mesh faces. Nonempty patches must pass the spacing check; irregular meshes can raise `ValueError`.
<!-- pdoc:end mainprocessing.contact.neuron_comp.NeuronComp.vertex_span_surface_area -->

Returns `(area_a, area_b)` in nm². The estimate uses mean nearest-neighbor spacing and an equilateral-tessellation area model. It does not use mesh faces. Nonempty patches must pass the spacing check; irregular meshes can raise `ValueError`.

#### `compare_pair_in_memory`

<!-- pdoc:start mainprocessing.contact.neuron_comp.NeuronComp.compare_pair_in_memory -->
```python
compare_pair_in_memory(
    body_id_a: int,
    body_id_b: int,
    threshold_nm: float,
    voxel_size_nm: float,
    analysis_criteria: list[str],
) -> dict[str, Any]
```

Compare a pair of neurons in memory. The first step always selects adjacent vertices using the threshold. Requested criteria then add the following results: `total_area_nm`, `shared_voxel_score`, `sampled_surface_proximity`, `min_vertex_span_area`, `min_vertex_span_area_frac`, `min_frac_adj_verts`, `combined_frac_adj_verts`, `save_adj_vertices`, `mesh_density`.
<!-- pdoc:end mainprocessing.contact.neuron_comp.NeuronComp.compare_pair_in_memory -->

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

</details>

<details>
<summary><strong>ROI and anatomy processing</strong></summary>

### ROI and anatomy processing

Module: `mainprocessing.anatomy.roi`.

#### `NeuronProcessing`

<!-- pdoc:start mainprocessing.anatomy.roi.NeuronProcessing -->
```python
NeuronProcessing(base_res: float = 8.0, client: Client | None = None)
```

ROI and anatomy processing for neuron meshes. Provides methods for ROI selection, hull building, clipping, and Boolean intersection.
<!-- pdoc:end mainprocessing.anatomy.roi.NeuronProcessing -->

##### `get_available_rois`

<!-- pdoc:start mainprocessing.anatomy.roi.NeuronProcessing.get_available_rois -->
```python
get_available_rois(client: Client | None = None) -> list[str]
```

Return sorted ROI names exposed by the dataset.
<!-- pdoc:end mainprocessing.anatomy.roi.NeuronProcessing.get_available_rois -->

Return sorted ROI names exposed by the dataset.

##### `select_roi`

<!-- pdoc:start mainprocessing.anatomy.roi.NeuronProcessing.select_roi -->
```python
select_roi(roi_name: str | None = None, *, client: Client | None = None, input_fn=input) -> str
```

Validate an exact name or interactively search ROI names.
<!-- pdoc:end mainprocessing.anatomy.roi.NeuronProcessing.select_roi -->

Validate an exact name or interactively search ROI names.

##### `build_roi_hull`

<!-- pdoc:start mainprocessing.anatomy.roi.NeuronProcessing.build_roi_hull -->
```python
build_roi_hull(roi_name: str | None = None, *, client: Client | None = None, input_fn=input, n_surface_samples: int = 25000, max_input_points: int = 35000, alpha_fractions: tuple = DEFAULT_ALPHA_FRACTIONS, random_seed: int = 0) -> ROIHullResult
```

Fetch an ROI and fit a validated Open3D concave-hull envelope.
<!-- pdoc:end mainprocessing.anatomy.roi.NeuronProcessing.build_roi_hull -->

Fetch an ROI and fit a validated Open3D concave-hull envelope.

##### `save_roi_hull`

<!-- pdoc:start mainprocessing.anatomy.roi.NeuronProcessing.save_roi_hull -->
```python
save_roi_hull(roi_result: ROIHullResult, path: str | Path) -> Path
```

Pickle a complete `ROIHullResult` and return its path.
<!-- pdoc:end mainprocessing.anatomy.roi.NeuronProcessing.save_roi_hull -->

Pickle a complete `ROIHullResult` and return its path.

##### `load_roi_hull`

<!-- pdoc:start mainprocessing.anatomy.roi.NeuronProcessing.load_roi_hull -->
```python
load_roi_hull(path: str | Path) -> ROIHullResult
```

Load and validate a saved `ROIHullResult`.
<!-- pdoc:end mainprocessing.anatomy.roi.NeuronProcessing.load_roi_hull -->

Load and validate a saved `ROIHullResult`.

##### `clip_neuron_to_roi`

<!-- pdoc:start mainprocessing.anatomy.roi.NeuronProcessing.clip_neuron_to_roi -->
```python
clip_neuron_to_roi(neuron: navis.MeshNeuron, roi_result: ROIHullResult) -> navis.MeshNeuron
```

Subset vertices/faces inside an accepted hull; no new boundary triangles are created.
<!-- pdoc:end mainprocessing.anatomy.roi.NeuronProcessing.clip_neuron_to_roi -->

Subset vertices/faces inside an accepted hull; no new boundary triangles are created.

##### `intersect_neuron_with_roi`

<!-- pdoc:start mainprocessing.anatomy.roi.NeuronProcessing.intersect_neuron_with_roi -->
```python
intersect_neuron_with_roi(neuron: navis.MeshNeuron, roi_result: ROIHullResult, *, engine: str | None = None) -> navis.MeshNeuron
```

Boolean closed-solid intersection; both inputs must be valid volumes.
<!-- pdoc:end mainprocessing.anatomy.roi.NeuronProcessing.intersect_neuron_with_roi -->

Boolean closed-solid intersection; both inputs must be valid volumes.

`clip_neuron_to_roi` and `intersect_neuron_with_roi` answer different questions. Use clipping for an in-ROI subset, and Boolean intersection when a closed-solid result is required. Boolean intersection requires a watertight neuron and an available `manifold` or Blender backend.

##### `get_neuprint_annotations`

<!-- pdoc:start mainprocessing.anatomy.roi.NeuronProcessing.get_neuprint_annotations -->
```python
get_neuprint_annotations(client: Client, criteria: dict) -> pd.DataFrame
```

Fetch annotation rows; this legacy helper logs request failures and returns an empty DataFrame.
<!-- pdoc:end mainprocessing.anatomy.roi.NeuronProcessing.get_neuprint_annotations -->

Fetch annotation rows; this legacy helper logs request failures and returns an empty DataFrame.

##### `get_neurontype_bybodyid`

<!-- pdoc:start mainprocessing.anatomy.roi.NeuronProcessing.get_neurontype_bybodyid -->
```python
get_neurontype_bybodyid(bodyId: int, dataset: str) -> str | None
```

Look up a type in a local annotation table.
<!-- pdoc:end mainprocessing.anatomy.roi.NeuronProcessing.get_neurontype_bybodyid -->

Look up a type in a local annotation table.

##### `get_neurons_bytype`

<!-- pdoc:start mainprocessing.anatomy.roi.NeuronProcessing.get_neurons_bytype -->
```python
get_neurons_bytype(neuron_type: str, dataset: str) -> list[int]
```

Filter a local annotation table by exact type.
<!-- pdoc:end mainprocessing.anatomy.roi.NeuronProcessing.get_neurons_bytype -->

Filter a local annotation table by exact type.

##### `get_native_units`

<!-- pdoc:start mainprocessing.anatomy.roi.NeuronProcessing.get_native_units -->
```python
get_native_units(real_units: float) -> float
```

Convert nm to native units.
<!-- pdoc:end mainprocessing.anatomy.roi.NeuronProcessing.get_native_units -->

Convert nm to native units.

#### ROI result types

<!-- pdoc:start mainprocessing.anatomy.roi.ROIHullResult -->
- `ConcaveHullCandidate`: alpha value, component count, watertightness, winding consistency, volume validity, sampled coverage, volume, and acceptance flag.
- `ConcaveHullFit`: selected mesh, acceptance flag, selected candidate, all candidates, coverage tolerance, and input/coverage point counts.
- `ROIHullResult`: `roi_name`, `source_volume`, `source_mesh`, `units`, and `fit`.
<!-- pdoc:end mainprocessing.anatomy.roi.ROIHullResult -->

The fitting defaults are `DEFAULT_ALPHA_FRACTIONS = (0.025, 0.04, 0.06, 0.09, 0.13, 0.18, 0.25, 0.35, 0.5, 0.7, 1.0, 1.4)` and `MINIMUM_SURFACE_COVERAGE = 0.9995` (99.95% coverage).

`fit_open3d_concave_hull(mesh, *, n_surface_samples=25000, max_input_points=35000, alpha_fractions=DEFAULT_ALPHA_FRACTIONS, random_seed=0)` tries candidates from tight to loose. A candidate is accepted only when it is a valid single-component volume and covers at least 99.95% of the validation points within tolerance. Failed fits remain inspectable but cannot be used for clipping.

</details>

<details>
<summary><strong>Nearby-neuron detection</strong></summary>

### Nearby-neuron detection

Module: `mainprocessing.anatomy.detection`.

<!-- pdoc:start mainprocessing.anatomy.detection.NeuronDetection -->
```python
NeuronDetection(client: Client, base_res: float = 8.0)
```

```python
find_nearby_neurons(bodyId: int, threshold_nm: float | None = None) -> pd.DataFrame
```

Finds candidate neurons sharing any source ROI, downloads their meshes in batches, prunes with AABBs, and ranks exact FCL mesh-surface distances. The result has `bodyId` and `distance_nm` columns, sorted by distance and then body ID. An optional threshold is inclusive. An empty result has typed columns rather than an unstructured empty frame.
<!-- pdoc:end mainprocessing.anatomy.detection.NeuronDetection -->

</details>

<details>
<summary><strong>Preprocessing APIs</strong></summary>

### Preprocessing APIs

Module: `preprocessing` and its submodules.

#### `mesh_io`

##### `load_obj_vertices`

<!-- pdoc:start preprocessing.mesh_io.load_obj_vertices -->
```python
load_obj_vertices(obj_path: str | Path) -> np.ndarray
```

Read OBJ `v` records into an `(n, 3)` float array.
<!-- pdoc:end preprocessing.mesh_io.load_obj_vertices -->

Read OBJ `v` records into an `(n, 3)` float array.

##### `get_all_mesh_paths`

<!-- pdoc:start preprocessing.mesh_io.get_all_mesh_paths -->
```python
get_all_mesh_paths(mesh_dir: str | Path) -> dict[int, Path]
```

Recursively discover numeric-stem OBJ files as `{body_id: path}`.
<!-- pdoc:end preprocessing.mesh_io.get_all_mesh_paths -->

Recursively discover numeric-stem OBJ files as `{body_id: path}`.

##### `load_obj_mesh`

<!-- pdoc:start preprocessing.mesh_io.load_obj_mesh -->
```python
load_obj_mesh(obj_path: str | Path) -> tuple[np.ndarray, np.ndarray]
```

Read vertices and triangulate polygonal faces, including negative OBJ indices.
<!-- pdoc:end preprocessing.mesh_io.load_obj_mesh -->

Read vertices and triangulate polygonal faces, including negative OBJ indices.

##### `load_mesh_neuron`

<!-- pdoc:start preprocessing.mesh_io.load_mesh_neuron -->
```python
load_mesh_neuron(obj_path: str | Path, body_id: int, type: str | None = None, nm_per_native_unit: float = 8.0) -> navis.MeshNeuron
```

Load a face-aware `MeshNeuron` with validated units and geometry.
<!-- pdoc:end preprocessing.mesh_io.load_mesh_neuron -->

Load a face-aware `MeshNeuron` with validated units and geometry.

##### `preload_mesh_neurons`

<!-- pdoc:start preprocessing.mesh_io.preload_mesh_neurons -->
```python
preload_mesh_neurons(mesh_paths: dict[int, Path], type: str, neuron_bids: list[int] | None = None, use_neuprint: bool | None = None, client: Client | None = None, nm_per_native_unit: float = 8.0) -> dict[int, navis.MeshNeuron]
```

Load a non-empty body-ID registry with faces for navis analysis; file and geometry errors propagate.
<!-- pdoc:end preprocessing.mesh_io.preload_mesh_neurons -->

Load a non-empty body-ID registry with faces for navis analysis; file and geometry errors propagate.

##### `preload_meshes`

<!-- pdoc:start preprocessing.mesh_io.preload_meshes -->
```python
preload_meshes(mesh_paths: dict[int, Path]) -> dict[int, np.ndarray]
```

Load vertex arrays for a body-ID/path mapping.
<!-- pdoc:end preprocessing.mesh_io.preload_meshes -->

Load vertex arrays for a body-ID/path mapping.

##### `preload_meshbounds`

<!-- pdoc:start preprocessing.mesh_io.preload_meshbounds -->
```python
preload_meshbounds(mesh_vertices: dict[int, np.ndarray]) -> dict[int, tuple[np.ndarray, np.ndarray]]
```

Precompute AABB bounds.
<!-- pdoc:end preprocessing.mesh_io.preload_meshbounds -->

Precompute AABB bounds.

##### `preload_meshtrees`

<!-- pdoc:start preprocessing.mesh_io.preload_meshtrees -->
```python
preload_meshtrees(mesh_vertices: dict[int, np.ndarray]) -> dict[int, Any]
```

Build reusable balanced SciPy KD-trees.
<!-- pdoc:end preprocessing.mesh_io.preload_meshtrees -->

Build reusable balanced SciPy KD-trees.

#### `mesh_repair`

##### `fix_mesh_neuron`

<!-- pdoc:start preprocessing.mesh_repair.fix_mesh_neuron -->
```python
fix_mesh_neuron(mesh: navis.MeshNeuron, fill_holes: bool = True, remove_fragments: int = 5) -> navis.MeshNeuron
```

Clean and repair one mesh in place and return it.
<!-- pdoc:end preprocessing.mesh_repair.fix_mesh_neuron -->

Clean and repair one mesh in place and return it.

##### `navis_fix_mesh_dict`

<!-- pdoc:start preprocessing.mesh_repair.navis_fix_mesh_dict -->
```python
navis_fix_mesh_dict(mesh_dict: dict, flags: dict, *, return_originals: bool = False, parallel: bool = False, max_workers: int | None = None) -> dict
```

Apply repair flags to a mesh mapping; optionally return pre-fix snapshots.
<!-- pdoc:end preprocessing.mesh_repair.navis_fix_mesh_dict -->

Apply repair flags to a mesh mapping; optionally return pre-fix snapshots.

##### `remove_small_mesh_fragments`

<!-- pdoc:start preprocessing.mesh_repair.remove_small_mesh_fragments -->
```python
remove_small_mesh_fragments(mesh: trimesh.Trimesh, threshold: int) -> trimesh.Trimesh
```

Remove connected components no larger than the threshold.
<!-- pdoc:end preprocessing.mesh_repair.remove_small_mesh_fragments -->

Remove connected components no larger than the threshold.

#### `neuprint_io`

##### `get_neuprint_token`

<!-- pdoc:start preprocessing.neuprint_io.get_neuprint_token -->
```python
get_neuprint_token() -> str
```

Load and validate `NEUPRINT_API_KEY` from the repository-root `.env` or the process environment; reject missing, empty, or placeholder values.
<!-- pdoc:end preprocessing.neuprint_io.get_neuprint_token -->

Load and validate `NEUPRINT_API_KEY` from the repository-root `.env` or the process environment; reject missing, empty, or placeholder values.

##### `get_neuprint_client`

<!-- pdoc:start preprocessing.neuprint_io.get_neuprint_client -->
```python
get_neuprint_client(ds: str = "male-cns:v1.0", *, server: str = "https://neuprint.janelia.org") -> Client
```

Create a client using `NEUPRINT_API_KEY`; the repository-root `.env` is loaded regardless of the current working directory.
<!-- pdoc:end preprocessing.neuprint_io.get_neuprint_client -->

Create a client using `NEUPRINT_API_KEY`; the repository-root `.env` is loaded regardless of the current working directory.

##### `fetch_body_ids_by_type`

<!-- pdoc:start preprocessing.neuprint_io.fetch_body_ids_by_type -->
```python
fetch_body_ids_by_type(client: Client, neuron_type: str) -> list[int]
```

Fetch sorted distinct body IDs for an exact type.
<!-- pdoc:end preprocessing.neuprint_io.fetch_body_ids_by_type -->

Fetch sorted distinct body IDs for an exact type.

##### `fetch_meshes_via_neuprint`

<!-- pdoc:start preprocessing.neuprint_io.fetch_meshes_via_neuprint -->
```python
fetch_meshes_via_neuprint(c: Client, nl: NeuronList, lod: int = 0, *, with_synapses: bool = True) -> NeuronList
```

Fetch a `NeuronList` of meshes.
<!-- pdoc:end preprocessing.neuprint_io.fetch_meshes_via_neuprint -->

Fetch a `NeuronList` of meshes.

##### `get_mesh_dict`

<!-- pdoc:start preprocessing.neuprint_io.get_mesh_dict -->
```python
get_mesh_dict(c: Client, body_ids: list[int], lod: int = 0) -> dict[int, navis.MeshNeuron]
```

Fetch meshes into a body-ID dictionary and reject missing IDs.
<!-- pdoc:end preprocessing.neuprint_io.get_mesh_dict -->

Fetch meshes into a body-ID dictionary and reject missing IDs.

#### `datasets`

##### `load_dataset`

<!-- pdoc:start preprocessing.datasets.load_dataset -->
```python
load_dataset(path: str | Path, rename_map_path: str | Path | None = None, nan_check_columns: list[str] | None = None) -> pd.DataFrame
```

Load Feather, Parquet, CSV, TSV, or text data, optionally rename columns and drop incomplete rows.
<!-- pdoc:end preprocessing.datasets.load_dataset -->

Load Feather, Parquet, CSV, TSV, or text data, optionally rename columns and drop incomplete rows.

##### `fetch_medulla_column_pins`

<!-- pdoc:start preprocessing.datasets.fetch_medulla_column_pins -->
```python
fetch_medulla_column_pins(client: Client) -> pd.DataFrame
```

Fetch medulla column-pin positions with ROI and hemisphere fields.
<!-- pdoc:end preprocessing.datasets.fetch_medulla_column_pins -->

Fetch medulla column-pin positions with ROI and hemisphere fields.

#### `sftp_io`

##### `fetch_mesh_via_sftp`

<!-- pdoc:start preprocessing.sftp_io.fetch_mesh_via_sftp -->
Async grouped OBJ download using the remote layout `{type}/{body_id}.obj`.
<!-- pdoc:end preprocessing.sftp_io.fetch_mesh_via_sftp -->

Async grouped OBJ download using the remote layout `{type}/{body_id}.obj`.

##### `fetch_via_sftp`

<!-- pdoc:start preprocessing.sftp_io.fetch_via_sftp -->
Async recursive download of remote files or directories.
<!-- pdoc:end preprocessing.sftp_io.fetch_via_sftp -->

Async recursive download of remote files or directories.

The SFTP functions accept host, username, password, port, and optional known-hosts settings. Use a secret manager or local ignored credential input; do not place credentials in documentation, notebooks, or result metadata.

`preprocessing.cli.build_runner_argument_parser()` and `parse_runner_config(argv)` provide the richer parser and configuration objects described in the workflow compatibility notes. They are separate from the minimal `src/runner.py` parser.

</details>

<details>
<summary><strong>Dm4 bush and spline APIs</strong></summary>

### Dm4 bush and spline APIs

#### Pipeline

<!-- pdoc:start mainprocessing.bush.pipeline.dm4_bush_pipeline -->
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
<!-- pdoc:end mainprocessing.bush.pipeline.dm4_bush_pipeline -->

If `proj_root` is omitted, the current implementation expects the working directory to be `src/` and derives the project root from it. Pass `proj_root` explicitly for a notebook or script launched elsewhere. A client can be supplied directly; otherwise the pipeline loads `NEUPRINT_API_KEY` from the repository-root `.env` or the process environment.

#### Spline and mesh helpers

##### `build_splines`

<!-- pdoc:start mainprocessing.bush.splines.build_splines -->
```python
build_splines(df_pins: pd.DataFrame) -> SplineMap
```

Build piecewise-linear column splines keyed by `(hex1, hex2, hemi)`; single-pin columns are extended from a neighboring spline.
<!-- pdoc:end mainprocessing.bush.splines.build_splines -->

Build piecewise-linear column splines keyed by `(hex1, hex2, hemi)`; single-pin columns are extended from a neighboring spline.

##### `strip_soma_and_cbf_geodesic`

<!-- pdoc:start mainprocessing.bush.splines.strip_soma_and_cbf_geodesic -->
```python
strip_soma_and_cbf_geodesic(neuron: navis.MeshNeuron, synapses: pd.DataFrame, *, keep_compartments: set, cut_compartments: set, ...) -> navis.MeshNeuron
```

Cut soma/CBF geometry using mesh geodesics while retaining relevant disconnected arbor islands.
<!-- pdoc:end mainprocessing.bush.splines.strip_soma_and_cbf_geodesic -->

Cut soma/CBF geometry using mesh geodesics while retaining relevant disconnected arbor islands.

##### `split_bush_mesh_components`

<!-- pdoc:start mainprocessing.bush.geometry.split_bush_mesh_components -->
```python
split_bush_mesh_components(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, trimesh.Trimesh]
```

Return `(discarded, largest_component)` meshes.
<!-- pdoc:end mainprocessing.bush.geometry.split_bush_mesh_components -->

Return `(discarded, largest_component)` meshes.

##### `heal_bush_mesh`

<!-- pdoc:start mainprocessing.bush.geometry.heal_bush_mesh -->
Grow a cropped bush through bounded edge-connected faces; returns added source-face indices and a healed mesh.
<!-- pdoc:end mainprocessing.bush.geometry.heal_bush_mesh -->

Grow a cropped bush through bounded edge-connected faces; returns added source-face indices and a healed mesh.

##### `pca_tangential_cutoff`

<!-- pdoc:start mainprocessing.bush.geometry.pca_tangential_cutoff -->
```python
pca_tangential_cutoff(vertices: np.ndarray, faces: np.ndarray, ...) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
```

Filter a mesh toward a PCA tangential sheet; returns cleaned arrays and diagnostic masks.
<!-- pdoc:end mainprocessing.bush.geometry.pca_tangential_cutoff -->

Filter a mesh toward a PCA tangential sheet; returns cleaned arrays and diagnostic masks.

##### `get_native_units`

<!-- pdoc:start mainprocessing.bush.geometry.get_native_units -->
```python
get_native_units(real_units: float) -> float
```

Convert a distance in nanometres to native units using the module's fixed `8 nm` scale.
<!-- pdoc:end mainprocessing.bush.geometry.get_native_units -->

Convert a distance in nanometres to native units using the module's fixed `8 nm` scale.

#### `BushesamongTrees`

<!-- pdoc:start mainprocessing.bush.analysis.BushesamongTrees -->
```python
BushesamongTrees(mesh_map: MeshMap, spline_map: SplineMap)
```

Analysis of Dm4 bushy arbors among trees. Provides methods for spline selection, vertex projection, boundary detection, and bush cropping.
<!-- pdoc:end mainprocessing.bush.analysis.BushesamongTrees -->

##### `parallel_map`

<!-- pdoc:start mainprocessing.bush.analysis.BushesamongTrees.parallel_map -->
```python
parallel_map(function: Callable, items: Sequence, max_workers: int | None = None) -> list
```

Apply a function concurrently while preserving input order; exceptions propagate to the caller.
<!-- pdoc:end mainprocessing.bush.analysis.BushesamongTrees.parallel_map -->

Apply a function concurrently while preserving input order; exceptions propagate to the caller.

##### `select_splines_in_neuron_bounds`

<!-- pdoc:start mainprocessing.bush.analysis.BushesamongTrees.select_splines_in_neuron_bounds -->
```python
select_splines_in_neuron_bounds(body_id: int, *, padding_nm: float = 2000.0, voxel_size_nm: float = 8.0) -> list
```

Select splines with a sampled point near the mesh.
<!-- pdoc:end mainprocessing.bush.analysis.BushesamongTrees.select_splines_in_neuron_bounds -->

Select splines with a sampled point near the mesh.

##### `iter_project_on_splines`

<!-- pdoc:start mainprocessing.bush.analysis.BushesamongTrees.iter_project_on_splines -->
```python
iter_project_on_splines(body_id: int, splines_dict: SplineMap, *, voxel_size_nm: float = 8.0) -> Iterator[tuple]
```

Yield `(column_key, projection_dataframe)` pairs.
<!-- pdoc:end mainprocessing.bush.analysis.BushesamongTrees.iter_project_on_splines -->

Yield `(column_key, projection_dataframe)` pairs.

##### `snap_vertices_to_spline`

<!-- pdoc:start mainprocessing.bush.analysis.BushesamongTrees.snap_vertices_to_spline -->
```python
snap_vertices_to_spline(col_key: ColumnKey, body_id: int, voxel_size_nm: int = 8) -> pd.DataFrame
```

Project every source vertex to the closest spline segment.
<!-- pdoc:end mainprocessing.bush.analysis.BushesamongTrees.snap_vertices_to_spline -->

Project every source vertex to the closest spline segment.

##### `dm4_spline_projection_distribution`

<!-- pdoc:start mainprocessing.bush.analysis.BushesamongTrees.dm4_spline_projection_distribution -->
Plot projection histograms/KDEs and return mode summaries.
<!-- pdoc:end mainprocessing.bush.analysis.BushesamongTrees.dm4_spline_projection_distribution -->

Plot projection histograms/KDEs and return mode summaries.

##### `find_vertical_bush_boundary`

<!-- pdoc:start mainprocessing.bush.analysis.BushesamongTrees.find_vertical_bush_boundary -->
```python
find_vertical_bush_boundary(vertex_projection: pd.DataFrame, spline_points: np.ndarray, *, voxel_size_nm: float, ...) -> VerticalBushBoundary
```

Find the main KDE-mode arclength interval.
<!-- pdoc:end mainprocessing.bush.analysis.BushesamongTrees.find_vertical_bush_boundary -->

Find the main KDE-mode arclength interval.

##### `find_splinal_plane_origin` / `get_plane` / `project_vertices_to_plane`

<!-- pdoc:start mainprocessing.bush.analysis.plane_helpers -->
Construct and use a plane normal to a spline tangent: `find_splinal_plane_origin(...)`, `get_plane(...)`, `project_vertices_to_plane(...)`.
<!-- pdoc:end mainprocessing.bush.analysis.plane_helpers -->

Construct and use a plane normal to a spline tangent.

##### `get_aliasing_error_from_hist`

<!-- pdoc:start mainprocessing.bush.analysis.BushesamongTrees.get_aliasing_error_from_hist -->
```python
get_aliasing_error_from_hist(...) -> AliasingResult
```

Compare column clouds using normalized histogram intersection; returns `AliasingResult`.
<!-- pdoc:end mainprocessing.bush.analysis.BushesamongTrees.get_aliasing_error_from_hist -->

Compare column clouds using normalized histogram intersection; returns `AliasingResult`.

##### `find_horizontal_bush_boundary`

<!-- pdoc:start mainprocessing.bush.analysis.BushesamongTrees.find_horizontal_bush_boundary -->
```python
find_horizontal_bush_boundary(plane_projection: pd.DataFrame, *, eps_nm: float = 500.0, min_samples: int = 10, ...) -> HorizontalBushBoundary
```

Select a DBSCAN cluster near the spline origin.
<!-- pdoc:end mainprocessing.bush.analysis.BushesamongTrees.find_horizontal_bush_boundary -->

Select a DBSCAN cluster near the spline origin.

##### `get_bush_from_boundaries`

<!-- pdoc:start mainprocessing.bush.analysis.BushesamongTrees.get_bush_from_boundaries -->
```python
get_bush_from_boundaries(horizontal_boundary: HorizontalBushBoundary, vertical_boundary: VerticalBushBoundary, neuron: navis.MeshNeuron, vertex_projection: pd.DataFrame | None = None) -> BushMeshResult
```

Crop to fully enclosed faces and return a `BushMeshResult`.
<!-- pdoc:end mainprocessing.bush.analysis.BushesamongTrees.get_bush_from_boundaries -->

Crop to fully enclosed faces and return a `BushMeshResult`.

Projection dataframes retain `vertex_index`, native XYZ coordinates, segment information, `arclength_nm`, projected native coordinates, and `radial_distance_nm`. Plane projections use `plane_u_nm`, `plane_v_nm`, and `plane_offset_nm`.

#### Bush data types

`ColumnKey` is the `(hex1, hex2, hemi)` tuple used to identify a medulla column. `SplineMap` maps column keys to spline point arrays, and `MeshMap` maps body IDs to `MeshNeuron` objects.

| Type | Fields and meaning |
| --- | --- |
| `VerticalBushBoundary` | `mode_s_nm`, `lower_s_nm`, and `upper_s_nm` define the main-mode arclength interval; `mode_xyz_native`, `lower_xyz_native`, and `upper_xyz_native` store the corresponding native coordinates; `percentile` records the captured vertex fraction. |
| `SplinePlaneFrame` | `origin_xyz`, `tangent_xyz`, `axis_u_xyz`, and `axis_v_xyz` define a plane normal to a spline tangent; `origin_s_nm` stores its arclength origin. |
| `HorizontalBushBoundary` | `selected_vertex_indices` and `selected_points_uv_nm` identify the DBSCAN-selected source vertices and their plane coordinates; `labels` contains all cluster labels and `selected_label` identifies the chosen cluster. |
| `BushMeshResult` | `mesh` is the cropped mesh; `source_vertex_indices` and `source_face_indices` map it back to the source mesh; `discarded_vertex_count` records retention diagnostics. |
| `AliasingResult` | `neighbor_scores` contains neighboring-column scores, `all_pairs_matrix` contains all-pairs scores, and `per_column_summary` contains per-column summaries. |

</details>

<details>
<summary><strong>Reporting and visualization</strong></summary>

### Reporting and visualization

#### Reporting

##### `export.add_metadata`

<!-- pdoc:start postprocessing.reporting.export.add_metadata -->
```python
add_metadata(metadata: dict | None = None) -> dict
```

Build a `{"meta": ...}` metadata mapping with a default `units` field.
<!-- pdoc:end postprocessing.reporting.export.add_metadata -->

Build a `{"meta": ...}` metadata mapping with a default `units` field.

##### `export.export_to_csv`

<!-- pdoc:start postprocessing.reporting.export.export_to_csv -->
```python
export_to_csv(records: list[dict], export_dir: str | Path, filename: str, other_flags: dict | None = None, metadata: dict | None = None) -> Path
```

Write a timestamped CSV and companion metadata JSON; return the CSV path.
<!-- pdoc:end postprocessing.reporting.export.export_to_csv -->

Write a timestamped CSV and companion metadata JSON; return the CSV path.

##### `export.export_voxel_counts`

<!-- pdoc:start postprocessing.reporting.export.export_voxel_counts -->
```python
export_voxel_counts(voxel_counts: dict, output_path: str | Path, *, adjacent_vertices: dict, neuron_ids: list, voxel_size: float, contact_area_nm2: float | None = None) -> None
```

Write adjacent-vertex, voxel, and summary rows to CSV or TSV.
<!-- pdoc:end postprocessing.reporting.export.export_voxel_counts -->

Write adjacent-vertex, voxel, and summary rows to CSV or TSV.

##### `document.comparison_report`

<!-- pdoc:start postprocessing.reporting.document.comparison_report -->
```python
comparison_report(export_dir: str | Path, all_contact_records: list[dict], *, include_empty: bool = False, thresholds_nm: tuple = (), voxel_sizes_nm: tuple = ()) -> None
```

Write threshold/voxel summary and pair CSVs for records containing `score` and `min_contact_area`.
<!-- pdoc:end postprocessing.reporting.document.comparison_report -->

Write threshold/voxel summary and pair CSVs for records containing `score` and `min_contact_area`.

##### `document.write_run_document`

<!-- pdoc:start postprocessing.reporting.document.write_run_document -->
Write a Markdown run report with relative links to existing artifacts.
<!-- pdoc:end postprocessing.reporting.document.write_run_document -->

Write a Markdown run report with relative links to existing artifacts.

#### Visualization

##### `viz.static.plot_3d_points`

<!-- pdoc:start postprocessing.viz.static.plot_3d_points -->
```python
plot_3d_points(points: dict, *, ax=None, colors: dict | None = None, voxel_indices: dict | None = None, voxel_size: float | None = None, ...) -> tuple[plt.Figure, Axes3D]
```

Return a Matplotlib figure and 3D axes for one or more labeled point clouds.
<!-- pdoc:end postprocessing.viz.static.plot_3d_points -->

Return a Matplotlib figure and 3D axes for one or more labeled point clouds.

##### `viz.interactive.plot_3d_points_interactive`

<!-- pdoc:start postprocessing.viz.interactive.plot_3d_points_interactive -->
```python
plot_3d_points_interactive(points: dict, output_html: str | Path | None = None, *, backend: str = "plotly", ...) -> Any
```

Save a standalone Plotly HTML file or delegate to the Matplotlib backend; returns the figure, not the generated path.
<!-- pdoc:end postprocessing.viz.interactive.plot_3d_points_interactive -->

Save a standalone Plotly HTML file or delegate to the Matplotlib backend; returns the figure, not the generated path.

##### `viz.interactive.visualize_contact_results`

<!-- pdoc:start postprocessing.viz.interactive.visualize_contact_results -->
```python
visualize_contact_results(results_csv: str | Path, mesh_dir_a: str | Path, mesh_dir_b: str | Path | None = None, *, ...) -> dict
```

Select saved pairs by area, score, or exact body pair and return HTML paths.
<!-- pdoc:end postprocessing.viz.interactive.visualize_contact_results -->

Select saved pairs by area, score, or exact body pair and return HTML paths. This helper has the CSV and constructor compatibility issues described in [Architecture and workflows](workflows.html).

##### `viz.navis_view.navis_visualize`

<!-- pdoc:start postprocessing.viz.navis_view.navis_visualize -->
```python
navis_visualize(body_id_mesh_dict: dict, results: dict, body_ids: list) -> Any
```

Return a navis/Plotly figure with both meshes and `adj_vertices_a`/`adj_vertices_b` highlighted.
<!-- pdoc:end postprocessing.viz.navis_view.navis_visualize -->

Return a navis/Plotly figure with both meshes and `adj_vertices_a`/`adj_vertices_b` highlighted.

Plotly HTML helpers insert a timestamp into the requested filename and do not automatically open a browser.

</details>

<details>
<summary><strong>Validation and error behavior</strong></summary>

### Validation and error behavior

Public configuration and geometry APIs generally validate types, finite values, positive scales, array shapes, face indices, and body-ID membership. Invalid inputs raise informative `TypeError`, `ValueError`, `FileNotFoundError`, or backend-specific errors. Do not treat an empty result as permission to ignore a failed fetch or malformed mesh; inspect the exception and the input assumptions.

For reproducible analyses, record the coordinate scale, thresholds, voxel sizes, LOD, repair flags, dataset, and source body IDs in the output metadata.

</details>
