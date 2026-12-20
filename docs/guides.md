---
layout: default
title: Analysis guides
permalink: /guides.html
---

# Analysis guides

This page collects practical routes through the code. The first sections reproduce or extend analyses found in `scripts/analysis/`; the later sections describe analyses you can build outside that directory with the same public modules.

## Choose a workflow

| Question | Use this route |
| --- | --- |
| How much total surface does one neuPrint neuron have? | `simple_api.get_total_surface` |
| How close are two neurons, and how much nearby surface is estimated? | `simple_api.get_contact_area` or `NeuronComp.compare_pair_in_memory` |
| How does the estimate change with distance or voxel resolution? | Threshold/voxel sweep with `NeuronComp` |
| Can I reproduce a cohort comparison without a network? | `src/runner.py` with local numeric-ID OBJ files |
| How much of a neuron is in an anatomical layer? | `NeuronProcessing.build_roi_hull` and `clip_neuron_to_roi` |
| Which neurons share a region and are geometrically nearby? | `NeuronDetection.find_nearby_neurons` |
| How sensitive is an area estimate to mesh repair? | Original-versus-fixed comparison with `navis_fix_mesh_dict` |
| How is a Dm4 arbor distributed along medulla columns? | `dm4_bush_pipeline` and `BushesamongTrees` |
| How do I inspect a result interactively? | Plotly/navis visualization helpers |

## Compare two neurons with the simple API

The simple API is the shortest route for a one-off neuPrint query. Copy `.env.example` to `.env` in the repository root and set `NEUPRINT_API_KEY`, then choose the metric that matches the question:

```python
import simple_api

area = simple_api.get_total_surface(17299)
contact = simple_api.get_contact_area(
    61997,
    117461,
    method="proximity",
    threshold_nm=50,
)
relative = simple_api.get_relative_contact(
    61997,
    117461,
    method="min_frac_adj_verts",
    threshold_nm=50,
)
```

Use `method="vertex_span"` only after considering its uniform-spacing assumption. Use `method="voxel"` when you want a unitless shared-voxel proxy, not an area. Lower `lod` values give more detail and usually cost more download and compute time. `fix_mesh=True` changes the input geometry and should be recorded as part of the analysis.

See [Tutorial 2](tutorials.html#tutorial-2-quick-neuprint-queries-with-the-simple-api) for a complete session, including caching and plotting.

## Run a local cohort comparison

Prepare one or two directories containing numeric-stem OBJ files:

```text
mesh-set-a/
  61997.obj
  62000.obj
mesh-set-b/
  117461.obj
  118000.obj
```

Run a within-cohort comparison by omitting `--mesh-dir-b`:

```bash
python src/runner.py \
  --mesh-dir-a mesh-set-a \
  --thresholds-nm 25 50 100 \
  --voxel-sizes-nm 200 400 \
  --base-res 8 \
  --output-dir data/results
```

Run a cross-cohort comparison by supplying both directories. The runner first removes pairs whose expanded AABBs cannot meet the threshold, then evaluates the requested metrics. Inspect the timestamped CSV and its `.meta.json` companion for the exact settings and output path.

The current runner requests `shared_voxel_score` and `min_vertex_span_area`. If your meshes are sparse or irregular, the vertex-span precheck can reject an estimate; use the in-memory API to request `shared_voxel_score` or `min_frac_adj_verts` alone, or use a denser, locally uniform mesh.

## Build an in-memory contact analysis

For custom analyses, construct face-aware `MeshNeuron` objects and pass them to `NeuronComp`. This example loads two local OBJ files without using neuPrint:

```python
from preprocessing.mesh_io import load_mesh_neuron
from mainprocessing.contact.neuron_comp import NeuronComp

mesh_a = load_mesh_neuron(
    "mesh-set-a/61997.obj", 61997, nm_per_native_unit=8
)
mesh_b = load_mesh_neuron(
    "mesh-set-b/117461.obj", 117461, nm_per_native_unit=8
)

comparison = NeuronComp(
    neurons={61997: mesh_a, 117461: mesh_b},
    base_res=8,
)
results = comparison.compare_pair_in_memory(
    61997,
    117461,
    threshold_nm=50,
    voxel_size_nm=200,
    analysis_criteria=[
        "sampled_surface_proximity",
        "min_frac_adj_verts",
        "shared_voxel_score",
        "save_adj_vertices",
    ],
)
```

Use `results["adj_vertices_a"]` and `results["adj_vertices_b"]` for plotting or export. Use `sampled_surface_proximity_metrics` directly when you only need proximity and do not need adjacent-vertex criteria.

For a vertex-only workflow, `NeuronComp.wrap_mesh_as_neuron(body_id, vertices)` can wrap an array, but face-based area and proximity methods require triangular faces.

## Sweep thresholds and voxel sizes

A sensitivity analysis should change one scientific setting at a time and retain the settings for every row:

```python
import pandas as pd

rows = []
for threshold_nm in (25, 50, 75, 100):
    proximity = comparison.sampled_surface_proximity_metrics(
        61997, 117461, threshold_nm=threshold_nm
    )
    proximity["threshold_nm"] = threshold_nm
    rows.append(proximity)

threshold_sweep = pd.DataFrame(rows).set_index("threshold_nm")
```

Repeat the same pattern for `voxel_size_nm` when evaluating `shared_voxel_score`. Do not compare a voxel score directly with an area in nm². Record `base_res`, LOD, repair flags, and mesh identifiers alongside the sweep.

The notebook [contact estimation exploration](https://github.com/timjs02/fly_contactome/blob/main/scripts/examples/contact_estimation_exploration.ipynb) demonstrates this style of threshold-sensitive proximity analysis.

## Compare original and repaired meshes

Mesh repair can change vertex count, face count, connected components, watertightness, and area. Keep both versions and report the differences rather than only the repaired result:

```python
from preprocessing import mesh_repair

original_meshes, fixed_meshes = mesh_repair.navis_fix_mesh_dict(
    body_id_mesh_dict,
    flags={
        "fill_holes": True,
        "remove_fragments": 5,
        "inplace": False,
    },
    return_originals=True,
)
```

Then construct separate `NeuronComp` objects for the original and fixed mappings and compare `get_mesh_surface_area_nm2`, topology summaries, and any contact metrics of interest. Use `inplace=False` when you need to preserve the source objects.

Existing examples:

- [Fixed versus non-fixed meshes](https://github.com/timjs02/fly_contactome/blob/main/scripts/analysis/fixed_vs_non-fixed.ipynb)
- [Surface-area batch runner](https://github.com/timjs02/fly_contactome/blob/main/scripts/analysis/surface_area_run.py)

A repair flag is part of the experimental condition. Do not silently mix repaired and unrepaired meshes in one cohort comparison.

## Measure surface area inside an ROI

Build a hull once and reuse it for multiple neurons:

```python
from mainprocessing.anatomy.roi import NeuronProcessing

processing = NeuronProcessing(base_res=8, client=client)
roi_result = processing.build_roi_hull("ME_R_layer_03")
processing.save_roi_hull(roi_result, "data/results/roi_hulls/ME_R_layer_03.pkl")

clipped = processing.clip_neuron_to_roi(neuron, roi_result)
clipped_area_nm2 = float(clipped.trimesh.area) * processing.base_res**2
```

Use `processing.load_roi_hull(path)` to avoid refitting a saved hull. `clip_neuron_to_roi` subsets existing vertices and faces and does not create new triangles along the boundary. For a closed-solid intersection, use `intersect_neuron_with_roi` with a watertight neuron and an available Boolean backend.

The high-level `simple_api.get_surface_in_roi(body_id, roi_name)` combines these steps for one query.

Existing examples:

- [Clip a neuron to an ROI](https://github.com/timjs02/fly_contactome/blob/main/scripts/examples/example_clip_neuron_to_roi.ipynb)
- [Save and load an ROI hull](https://github.com/timjs02/fly_contactome/blob/main/scripts/examples/save_roi_hull.ipynb)
- [CLI clipping script](https://github.com/timjs02/fly_contactome/blob/main/scripts/analysis/clip_neuron_to_roi.py)

## Inspect ROI hulls and watertight layer geometry

ROI analysis has two separate quality questions:

1. Does the fitted concave hull cover the source ROI and form a valid single volume?
2. Can source ROI components be processed into watertight geometry for Boolean operations?

The notebook [Open3D concave alpha-shape envelopes](https://github.com/timjs02/fly_contactome/blob/main/scripts/analysis/roi_concave_hull.ipynb) fits every Medulla layer and records candidate diagnostics. The notebook [Derive watertight meshes from processed Medulla layer ROIs](https://github.com/timjs02/fly_contactome/blob/main/scripts/analysis/roi_layer_watertight.ipynb) audits component retention, hole filling, winding, volume, and neighboring-layer comparisons.

Do not disable hull validation to make a clipping operation succeed. Inspect `fit.accepted`, component count, coverage, and volume diagnostics instead.

## Find nearby neurons by ROI and surface distance

`NeuronDetection` is useful when the goal is candidate discovery rather than a single predefined pair:

```python
from mainprocessing.anatomy.detection import NeuronDetection

detector = NeuronDetection(client=client, base_res=8)
nearby = detector.find_nearby_neurons(61997, threshold_nm=500)
```

The result contains `bodyId` and `distance_nm`, sorted by distance. The method starts with neurons sharing any source ROI, downloads candidate meshes in batches, and uses exact mesh-surface distance for the final ranking. Without a threshold it returns the ranked ROI-union candidates; with a threshold it applies an inclusive cutoff.

This is different from `NeuronComp`: detection discovers candidates online, while `NeuronComp` performs pairwise geometry on an existing mesh mapping.

## Estimate contact area with vertex spans

Vertex-span estimation is appropriate for locally uniform, approximately equilateral vertex sampling. Check the assumption before interpreting the result:

```python
indices_a, indices_b = comparison.adjacent_vertex_indices(
    61997,
    117461,
    comparison.get_native_units(50),
)

valid_a = comparison.check_vertex_span_surface_area_assumptions(
    61997, indices_a
)
area_a, area_b = comparison.vertex_span_surface_area(
    61997,
    117461,
    indices_a,
    indices_b,
    k_ring=6,
    weight_by_contact_neighbors=True,
)
```

Vary `k_ring` and `weight_by_contact_neighbors` in a sensitivity analysis. The notebook [Vertex-span surface-area checker](https://github.com/timjs02/fly_contactome/blob/main/scripts/analysis/vertex_span_surface_area.ipynb) demonstrates the default estimate and a parameter sweep. A failed spacing check is a reason to choose another estimator, not to ignore the warning.

## Analyze a Dm4 bushy arbor

The Dm4 workflow has several distinct stages:

```text
Column pins -> piecewise-linear splines
Neuron mesh + synapses -> soma/CBF removal
Clean mesh + nearby splines -> vertex projections
Projections -> vertical and horizontal boundaries -> bush mesh
```

`dm4_bush_pipeline` performs the online stages and returns the cleaned mesh, synapse tables, filtered pins, spline map, analyzer, selected splines, and projections. For finer control, use `build_splines`, `strip_soma_and_cbf_geodesic`, and `BushesamongTrees` directly.

The notebook [Dm4 bushy detection](https://github.com/timjs02/fly_contactome/blob/main/scripts/examples/example_bushy_detection.ipynb) follows the projection distributions, vertical boundaries, horizontal clustering, and bush visualization stages. Pass `proj_root` explicitly when running the pipeline from a notebook, and provide the neuPrint client or configure `NEUPRINT_API_KEY` in the repository-root `.env`.

## Export and visualize results

For an in-memory pair, `navis_visualize` can display both meshes and adjacent vertices:

```python
from postprocessing.viz.navis_view import navis_visualize

figure = navis_visualize(
    {61997: mesh_a, 117461: mesh_b},
    results,
    (61997, 117461),
)
figure.show()
```

For point clouds and voxel overlays, use `plot_3d_points` for Matplotlib or `plot_3d_points_interactive` for standalone Plotly HTML. For saved pair tables, `visualize_contact_results` supports area ranking, score ranking, and exact-pair selection; check the CSV schema compatibility note in [Architecture and workflows](workflows.html) before using it with the simplified runner.

## Analyses beyond `scripts/analysis`

The modular API supports analyses that are not already captured by a notebook:

| Additional analysis | Suggested construction |
| --- | --- |
| LOD and resolution sensitivity | Download the same body IDs at several `lod` values and compare area, proximity, and vertex counts while holding thresholds fixed. |
| Repair effect on contact, not just area | Compute the same contact criteria on original and repaired mappings and report paired deltas. |
| ROI-normalized contact | Clip both meshes to a shared ROI hull, then run contact metrics on the clipped face-aware meshes. |
| Cross-cohort ranking | Use `NeuronComp.get_aabb_pair_batches` or the local runner, then rank saved results by area or score without evaluating distant pairs. |
| Local candidate discovery | Build AABBs/KD-trees for a local cohort and use `boxes_overlap` and `get_aabb_pair_batches` before expensive pairwise queries. |
| Mesh-quality-aware analysis | Combine topology summaries with `fix_mesh_neuron` diagnostics and record whether each metric assumes watertight input. |
| Spline projection and aliasing studies | Use `BushesamongTrees` projections, plane frames, KDE modes, and `get_aliasing_error_from_hist` on custom column selections. |
| Tabular correlations | Use `load_dataset` to join body IDs, types, sizes, and exported metrics, then compute correlations only on complete, consistently annotated rows. |
| Reproducible parameter grids | Store threshold, voxel size, LOD, repair flags, coordinate scale, and body IDs in every exported row or metadata file. |

These are composition guides, not additional scientific validation. Each new analysis should define its units, inclusion rule, and mesh-quality assumptions before comparing results.

## Analysis and example catalog

The following files are the repository's existing research entry points. Links point to the GitHub source so they remain usable from the published documentation site.

| File | Analysis or example |
| --- | --- |
| [fixed_vs_non-fixed.ipynb](https://github.com/timjs02/fly_contactome/blob/main/scripts/analysis/fixed_vs_non-fixed.ipynb) | Compare topology and surface area before and after mesh repair. |
| [mi1_size_surface_area_correlation.ipynb](https://github.com/timjs02/fly_contactome/blob/main/scripts/analysis/mi1_size_surface_area_correlation.ipynb) | Join exported Mi1 areas to neuPrint annotations and examine size/area correlation. |
| [roi_concave_hull.ipynb](https://github.com/timjs02/fly_contactome/blob/main/scripts/analysis/roi_concave_hull.ipynb) | Fit and validate Open3D concave hulls for Medulla layers. |
| [roi_layer_watertight.ipynb](https://github.com/timjs02/fly_contactome/blob/main/scripts/analysis/roi_layer_watertight.ipynb) | Derive and audit watertight ROI component meshes. |
| [vertex_span_surface_area.ipynb](https://github.com/timjs02/fly_contactome/blob/main/scripts/analysis/vertex_span_surface_area.ipynb) | Check vertex-span area assumptions and parameter sensitivity. |
| [surface_area_run.py](https://github.com/timjs02/fly_contactome/blob/main/scripts/analysis/surface_area_run.py) | Batch surface-area and ROI comparisons with original/fixed meshes. |
| [clip_neuron_to_roi.py](https://github.com/timjs02/fly_contactome/blob/main/scripts/analysis/clip_neuron_to_roi.py) | Command-line ROI clipping and area comparison. |
| [contact_estimation_exploration.ipynb](https://github.com/timjs02/fly_contactome/blob/main/scripts/examples/contact_estimation_exploration.ipynb) | Proximity metrics, threshold sensitivity, and contact visualization. |
| [example_bushy_detection.ipynb](https://github.com/timjs02/fly_contactome/blob/main/scripts/examples/example_bushy_detection.ipynb) | Dm4 spline, projection, boundary, and bush workflow. |
| [example_clip_neuron_to_roi.ipynb](https://github.com/timjs02/fly_contactome/blob/main/scripts/examples/example_clip_neuron_to_roi.ipynb) | NeuPrint neuron clipping and 3D comparison. |
| [example_contact.ipynb](https://github.com/timjs02/fly_contactome/blob/main/scripts/examples/example_contact.ipynb) | Two-neuron contact metrics and adjacent-vertex visualization. |
| [save_roi_hull.ipynb](https://github.com/timjs02/fly_contactome/blob/main/scripts/examples/save_roi_hull.ipynb) | Save and reload a complete ROI hull result. |
| [01_get_total_surface.ipynb](https://github.com/timjs02/fly_contactome/blob/main/scripts/examples/simple/01_get_total_surface.ipynb) | Simple-API total surface and ROI surface queries. |
| [02_get_contact_area.ipynb](https://github.com/timjs02/fly_contactome/blob/main/scripts/examples/simple/02_get_contact_area.ipynb) | Simple-API contact methods, thresholds, and relative contact. |

## Related pages

- [Technical API reference](api-reference.html)
- [Step-by-step tutorials](tutorials.html)
- [Architecture and workflows](workflows.html)
