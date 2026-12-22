---
layout: default
title: Architecture and workflows
permalink: /workflows.html
---

# Architecture and workflows

## Pipeline at a glance

```text
Local OBJ files / neuPrint / SFTP
                 |
                 v
        Preprocessing and mesh preparation
                 |
                 v
   Contact, ROI, detection, or bush analysis
                 |
                 v
       Export, reporting, and visualization
```

The reusable pipeline lives in `src/`. Notebooks and scripts under `scripts/` are exploratory entry points that compose those modules; they are not a substitute for the modular pipeline when a repeatable analysis is needed.

## Contact estimation workflow

The diagram below connects mesh preparation and unit conversion to the alternative contact metrics used by `NeuronComp`. It also distinguishes area estimates, dimensionless fractions, and the unitless shared-voxel score.

[Open the standalone contact-estimation diagram]({{ '/diagrams/contact-estimation.html' | prepend: site.baseurl }}).

<iframe
  src="{{ '/diagrams/contact-estimation.html' | prepend: site.baseurl }}"
  title="How contact is estimated"
  loading="lazy"
  style="width: 100%; height: 1800px; border: 1px solid #d0d7de; border-radius: 6px;"
></iframe>

## Repository map

| Path | Role |
| --- | --- |
| `src/config.py` | `DataConfig`, `RunConfig`, and `VisualizationConfig` values and validation. |
| `src/preprocessing/` | CLI parsing, tabular datasets, OBJ loading, mesh repair, neuPrint access, and SFTP downloads. |
| `src/mainprocessing/contact/` | `NeuronComp`, the unified body-ID mesh registry and pairwise contact metrics. |
| `src/mainprocessing/anatomy/` | ROI hulls, neuron clipping and Boolean intersection, annotations, and nearby-neuron detection. |
| `src/mainprocessing/bush/` | Dm4 mesh cleaning, column splines, projections, boundaries, aliasing, and bush extraction. |
| `src/postprocessing/reporting/` | CSV and metadata exports, voxel-count tables, summary tables, and Markdown run documents. |
| `src/postprocessing/viz/` | Matplotlib, Plotly, navis, and saved-result visualizations. |
| `src/simple_api.py` | High-level one-call neuPrint helpers with client and mesh caching. |
| `src/runner.py` | Minimal executable local OBJ pair sweep. |
| `scripts/analysis/` | Surface-area, repair, ROI, watertightness, correlation, and vertex-span analyses. |
| `scripts/examples/` | Contact, ROI, simple-API, and Dm4 bush example notebooks. |
| `tests/` | Pytest tests and small OBJ fixtures. |
| `data/` | Input manifests, meshes, annotations, and generated historical results. |

## Input and unit conventions

| Concept | Convention |
| --- | --- |
| Body identity | Integer neuPrint body ID; local OBJ files use the numeric filename stem. |
| Mesh coordinates | Dataset-native units; no implicit coordinate rescaling during loading. |
| Coordinate scale | Nanometres per native unit, commonly `8`; area conversion uses the square of that scale. |
| Distance arguments | Nanometres at public analysis boundaries; converted to native units for KD-tree queries. |
| Area results | Square nanometres unless a result is explicitly a fraction or a unitless proxy. |
| Pair mapping | One `body_id -> MeshNeuron` mapping is used by `NeuronComp`. |

`DataConfig.to_native_unit(nm)` and `NeuronProcessing.get_native_units(real_units)` divide a nanometre distance by the configured scale. The bush geometry module also has a `get_native_units` helper that currently uses a fixed divisor of `8`; prefer the explicit `voxel_size_nm` arguments in `BushesamongTrees` methods when using another scale.

## Execution modes

### 1. Local OBJ runner

`src/runner.py` is the current minimal command-line entry point. Its options are:

| Option | Meaning | Default |
| --- | --- | --- |
| `--mesh-dir-a` | Required directory of numeric-ID OBJ meshes. | Required |
| `--mesh-dir-b` | Optional second cohort; omit for within-cohort pairs. | Same as A |
| `--thresholds-nm` | One or more inclusive contact-distance thresholds. | `50` |
| `--voxel-sizes-nm` | One or more shared-voxel grid side lengths. | `200` |
| `--base-res` | Nanometres per native coordinate unit. | `8` |
| `--output-dir` | Destination for timestamped result files. | `data/results` |

The runner compares unique pairs with `itertools.combinations` when both directories resolve to the same location, and the cross-directory product otherwise. Axis-aligned bounding boxes prune pairs that cannot be within the current threshold. It requests `shared_voxel_score` and `min_vertex_span_area` through its module-level `ANALYSIS_CRITERIA` setting.

The CSV contains one row per evaluated pair, threshold, and voxel-size combination:

```text
threshold_nm, voxel_size_nm, body_id_a, body_id_b,
shared_voxel_score, min_contact_area
```

A companion `.meta.json` file records run metadata and the resolved result path. A row can contain zero values when no adjacent vertices or area estimate is found; it is an evaluated result row, not necessarily a biological contact.

### 2. In-memory Python analysis

Load or construct `navis.MeshNeuron` objects, pass them as `neurons={body_id: mesh}` to `NeuronComp`, and call `compare_pair_in_memory` with an explicit list of analysis criteria. This is the most flexible route for custom metrics, threshold sweeps, and visualization.

Use face-aware meshes for surface-area, triangle-patch, and sampled-surface-proximity calculations. Vertex-only loading is sufficient for nearest-vertex and shared-voxel metrics.

### 3. High-level neuPrint API

`src/simple_api.py` hides client creation, mesh download, optional repair, and geometry behind functions such as `get_total_surface`, `get_contact_area`, `get_relative_contact`, `get_surface_in_roi`, and `plot_contact`. It caches the client and downloaded meshes until `reset_cache()` is called.

Copy `.env.example` to `.env` in the repository root and set `NEUPRINT_API_KEY`; the shared helper loads it from `.env` or the process environment rather than writing a token into a notebook or source file.

### 4. Exploratory scripts and notebooks

The notebooks under `scripts/analysis/` and `scripts/examples/` show how the modules are composed for particular research questions. Some contain saved outputs, old errors, or older API usage. Treat them as research narratives and examples to review, not as a guarantee that every cell runs unchanged in the current source snapshot.

## Output artifacts

| Artifact | Producer | Purpose |
| --- | --- | --- |
| Timestamped CSV | `export_to_csv`, `comparison_report`, local runner | Tabular pair, threshold, area, score, or surface-area results. |
| Companion `.meta.json` | `export_to_csv` | Units, dataset, run settings, and result-path metadata. |
| Voxel-count CSV or TSV | `export_voxel_counts` | Adjacent vertices, shared voxels, and a summary row. |
| ROI hull pickle | `NeuronProcessing.save_roi_hull` | Reusable validated ROI geometry and fit diagnostics. |
| Markdown run document | `write_run_document` | Human-readable run settings and relative artifact links. |
| Standalone HTML | Plotly visualization helpers | Interactive meshes, points, contact patches, and voxel overlays. |
| Matplotlib figures | Static and bush analyses | Publication-oriented plots and diagnostic distributions. |

## Current-snapshot compatibility notes

These details matter when following older material:

- `src/preprocessing/cli.py` contains a separate, richer argument parser with analysis and visualization modes. The current `src/runner.py` does not call that parser. Use `python src/runner.py --help` for the flags of the executable entry point.
- Some tests and notebooks refer to older `NeuronComp` constructors or result fields. Follow the signatures in the [API reference](api-reference.html) and inspect the current source before reusing an old cell.
- `visualize_contact_results` expects a CSV with `body_id_a`, `body_id_b`, `threshold_nm`, `score`, `voxel_size_nm`, and `min_contact_area` (or legacy `max_contact_area`). The simplified local runner currently writes `shared_voxel_score` instead of `score`. The helper also constructs `NeuronComp(directory_a, directory_b, ...)`, an older positional form that is incompatible with the current constructor. Review both issues before using it with current runner output.
- Saved notebook outputs can reflect a different dependency or source version. Clear outputs and rerun deliberately after reviewing setup and credentials.

## Further reading

- [Technical API reference](api-reference.html)
- [Analysis guides](guides.html)
- [Tutorials](tutorials.html)
