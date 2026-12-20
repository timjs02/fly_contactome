---
layout: default
title: Tutorials
permalink: /tutorials.html
---

# Tutorials

These tutorials use the current source layout. Run commands from the repository root unless a tutorial says otherwise. Replace paths and body IDs with values for your dataset.

## Tutorial 1: Run a local OBJ contact sweep

### Goal

Compare all eligible pairs in two local mesh cohorts over several distance thresholds and voxel sizes, then inspect the exported table.

### Prerequisites

- Python dependencies from `requirements.txt` are installed.
- Each input directory contains OBJ files named with numeric body IDs, such as `61997.obj`.
- The meshes are suitable for the requested metrics. The current runner requests both `shared_voxel_score` and `min_vertex_span_area`; sparse or irregular meshes can fail the vertex-span spacing check.

### 1. Prepare the inputs

```text
mesh-set-a/
  61997.obj
  62000.obj
mesh-set-b/
  117461.obj
  118000.obj
```

Nested type directories are also searched. Keep source meshes unchanged.

### 2. Run the sweep

```bash
python src/runner.py \
  --mesh-dir-a mesh-set-a \
  --mesh-dir-b mesh-set-b \
  --thresholds-nm 25 50 100 \
  --voxel-sizes-nm 200 400 \
  --base-res 8 \
  --output-dir data/results
```

Omit `--mesh-dir-b` to compare unique pairs within `mesh-set-a` instead of the cross-directory product.

### 3. Inspect the result

The runner prints the number of overlapping pairs evaluated at each threshold and the final CSV path. Find the newest result and read it with pandas:

```python
from pathlib import Path
import pandas as pd

csv_path = max(
    Path("data/results").glob("all_contacting_pairs_*.csv"),
    key=lambda path: path.stat().st_mtime,
)
results = pd.read_csv(csv_path)
print(csv_path)
print(results.head())
```

The table includes `threshold_nm`, `voxel_size_nm`, `body_id_a`, `body_id_b`, `shared_voxel_score`, and `min_contact_area`. The companion `.meta.json` file records the coordinate scale and criteria.

### 4. Interpret the output

- AABB pruning means distant pairs do not appear in the evaluated output.
- A zero score or area can be a valid evaluated result, not necessarily a failed download.
- `shared_voxel_score` is unitless. `min_contact_area` is the minimum vertex-span estimate in nm².
- If the vertex-span precheck rejects a mesh, rerun a custom `NeuronComp` analysis with only the metrics appropriate for that mesh, as shown in [Build an in-memory contact analysis](guides.html#build-an-in-memory-contact-analysis).

## Tutorial 2: Quick neuPrint queries with the simple API

### Goal

Measure total surface, estimated contact, relative contact, and an interactive contact figure for two neuPrint body IDs.

### 1. Provide the credential securely

Copy `.env.example` to `.env` in the repository root and set `NEUPRINT_API_KEY` to your token. Do not paste the value into a notebook, documentation file, or source file.

### 2. Import and configure the API

```python
import sys

sys.path.insert(0, "src")
import simple_api
```

The default server and dataset are `https://neuprint.janelia.org` and `male-cns:v1.0`. The default LOD is `0`, the highest detail.

### 3. Run the queries

```python
total_area = simple_api.get_total_surface(17299)
print("Total surface area (nm^2):", total_area)

contact_area = simple_api.get_contact_area(
    61997,
    117461,
    method="proximity",
    threshold_nm=50,
)
print("Estimated nearby surface area (nm^2):", contact_area)

relative_contact = simple_api.get_relative_contact(
    61997,
    117461,
    method="min_frac_adj_verts",
    threshold_nm=50,
)
print("Relative adjacent-vertex fraction:", relative_contact)
```

Try the other contact methods deliberately:

```python
vertex_span = simple_api.get_contact_area(
    61997, 117461, method="vertex_span", threshold_nm=50
)
voxel_score = simple_api.get_contact_area(
    61997, 117461, method="voxel", threshold_nm=50, voxel_size_nm=200
)
```

`vertex_span` is an approximation with a spacing precondition. `voxel_score` is not an area.

### 4. Display the contact geometry

```python
figure = simple_api.plot_contact(
    61997,
    117461,
    threshold_nm=50,
)
figure.show()
```

The figure contains both meshes and the selected adjacent vertices on each mesh.

### 5. Reset the cache when needed

```python
simple_api.reset_cache()
```

Resetting drops the cached client and meshes. Use it when changing credentials or when you want to force a fresh download.

### Troubleshooting

- **Missing or placeholder token error:** set `NEUPRINT_API_KEY` in `.env` before the first query and reset the cache after changing it.
- **Missing mesh or network error:** check the body ID, dataset, LOD, and neuPrint access.
- **Unexpected area:** inspect LOD, repair flags, threshold, and whether the mesh is open or irregular. Proximity and vertex-span estimates are not interchangeable.

## Tutorial 3: Clip a neuron to an anatomical ROI

### Goal

Fetch one neuPrint neuron, build and save an ROI hull, clip the neuron to that ROI, and measure the clipped surface area.

### 1. Create a client and processing object

Copy `.env.example` to `.env` in the repository root and set `NEUPRINT_API_KEY`; do not commit the `.env` file.

```python
import sys
sys.path.insert(0, "src")

from navis.interfaces.neuprint import fetch_mesh_neuron
from mainprocessing.anatomy.roi import NeuronProcessing
from preprocessing.neuprint_io import get_neuprint_client

client = get_neuprint_client(ds="male-cns:v1.0")
processing = NeuronProcessing(base_res=8, client=client)
```

### 2. Build and save the ROI hull

```python
roi_result = processing.build_roi_hull("ME_R_layer_03")
print("Accepted:", roi_result.fit.accepted)
print("Coverage:", roi_result.fit.selected.sampled_surface_coverage)

saved_path = processing.save_roi_hull(
    roi_result,
    "data/results/roi_hulls/ME_R_layer_03.pkl",
)
```

The hull must be accepted before clipping. A later session can use `processing.load_roi_hull(saved_path)` instead of refitting it.

### 3. Fetch and clip the neuron

```python
fetched = fetch_mesh_neuron(
    17299,
    client=client,
    lod=0,
    missing_mesh="raise",
    parallel=False,
)
neuron = fetched[0]
clipped = processing.clip_neuron_to_roi(neuron, roi_result)

initial_area = float(neuron.trimesh.area) * processing.base_res**2
clipped_area = float(clipped.trimesh.area) * processing.base_res**2
print("Initial area (nm^2):", initial_area)
print("Clipped area (nm^2):", clipped_area)
```

Clipping retains in-ROI vertices and faces; it does not create new triangles at the ROI boundary. If you need a closed-solid Boolean intersection, use `processing.intersect_neuron_with_roi(neuron, roi_result)` with a watertight neuron and an installed Boolean backend.

### Troubleshooting

- **No accepted hull:** inspect the candidate diagnostics and source ROI geometry rather than bypassing validation.
- **Boolean engine unavailable:** install or select an available `manifold` or Blender backend, or use clipping instead.
- **Missing ROI name:** call `processing.get_available_rois()` or `processing.select_roi()` to inspect the dataset catalog.

## Tutorial 4: Build a custom threshold sweep and plot

### Goal

Use local face-aware meshes to compare sampled proximity at several thresholds and save an interactive plot of the selected vertices.

### 1. Load the meshes and create the comparator

```python
import sys
sys.path.insert(0, "src")

import pandas as pd
from preprocessing.mesh_io import load_mesh_neuron
from mainprocessing.contact.neuron_comp import NeuronComp

mesh_a = load_mesh_neuron("mesh-set-a/61997.obj", 61997, nm_per_native_unit=8)
mesh_b = load_mesh_neuron("mesh-set-b/117461.obj", 117461, nm_per_native_unit=8)
comparison = NeuronComp(
    neurons={61997: mesh_a, 117461: mesh_b},
    base_res=8,
)
```

### 2. Evaluate a threshold grid

```python
rows = []
for threshold_nm in (25, 50, 75, 100):
    result = comparison.compare_pair_in_memory(
        61997,
        117461,
        threshold_nm=threshold_nm,
        voxel_size_nm=200,
        analysis_criteria=[
            "sampled_surface_proximity",
            "save_adj_vertices",
        ],
    )
    rows.append({
        "threshold_nm": threshold_nm,
        **{
            key: value
            for key, value in result.items()
            if not hasattr(value, "shape")
        },
    })

sweep = pd.DataFrame(rows).set_index("threshold_nm")
print(sweep)
```

The coordinate arrays are intentionally omitted from the tabular summary but retained in the last `result` for plotting.

### 3. Save an interactive point plot

```python
from postprocessing.viz.interactive import plot_3d_points_interactive

figure = plot_3d_points_interactive(
    {
        "Neuron A nearby vertices": result["adj_vertices_a"],
        "Neuron B nearby vertices": result["adj_vertices_b"],
    },
    "data/results/contact_points.html",
    colors={
        "Neuron A nearby vertices": "blue",
        "Neuron B nearby vertices": "green",
    },
    title="Contact vertices at 100 nm",
)
```

The helper writes a timestamped, self-contained HTML file beside the requested path and returns the Plotly figure, not the path. Open the generated `contact_points_<timestamp>.html` file in a browser; the helper does not open a browser automatically. If both selected vertex arrays are empty, choose a larger threshold or another analysis because the plotting helper requires at least one point.

## Tutorial 5: Start a Dm4 bush analysis

### Goal

Run the online Dm4 preparation pipeline and inspect its projection artifacts before choosing boundaries or extracting a bush.

### 1. Prepare the online inputs

Use an initialized neuPrint `client` and, optionally, a pre-fetched `df_pins` table with `hex1`, `hex2`, `hemi`, `x`, `y`, `z`, and `depth` fields. Keep credentials out of the notebook.

### 2. Run the pipeline

```python
from pathlib import Path
from mainprocessing.bush.pipeline import dm4_bush_pipeline

run = dm4_bush_pipeline(
    bid=16333,
    label="Dm4",
    client=client,
    proj_root=Path.cwd(),
    verbose=True,
)
```

Passing `proj_root` avoids the pipeline's current requirement that the working directory be `src/` when it is omitted.

### 3. Inspect the returned artifacts

```python
clean_mesh = run["clean_mesh"]
projections = run["projections"]
bush_analysis = run["bush_analysis"]
selected_splines = run["selected_splines"]
```

Use `bush_analysis.dm4_spline_projection_distribution` to inspect arclength distributions, then `find_vertical_bush_boundary`, plane projection, and `find_horizontal_bush_boundary` for the later bush-extraction stages. The [Dm4 bushy detection notebook](https://github.com/timjs02/fly_contactome/blob/main/scripts/examples/example_bushy_detection.ipynb) shows the complete exploratory sequence.

This workflow downloads data and can be computationally expensive. Start with one body ID and a small selection of splines before running a large column set.

## Where to go next

- [Technical API reference](api-reference.html) for exact signatures and result keys.
- [Analysis guides](guides.html) for additional analyses and the notebook catalog.
- [GitHub Pages publishing](publishing.html) for hosting this documentation.
