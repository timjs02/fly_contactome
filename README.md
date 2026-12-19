# Fly contactome

> Research code for exploring the physical contacts between neurons in fly connectome mesh data.

<p align="center">
  <img src="data/assets/neuron-contact-hero.svg" alt="Two branching neurons meeting around a highlighted contact patch" width="390">
</p>

The project compares neuron mesh geometry to find nearby surface vertices, quantify contact patches, and visualize the results. The notebooks are the best place to see how the analyses are composed.

## Getting set up

Project tested with python version 3.13.2, later versions may be compatible. Python 2 is not recommended.

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

For neuPrint access, copy `.env.example` to `.env` in the repository root and set `NEUPRINT_API_KEY` to your API token:

```bash
cp .env.example .env
```

Edit `.env` with your token. The `.env` file is ignored; never commit credentials.

## Getting started

Open one of the notebooks under [`scripts/simple/`](scripts/simple/) in your notebook environment. The contact example uses neuPrint data; local mesh loading and in-memory analysis helpers are available in `src/preprocessing/` and `src/mainprocessing/`, and one-line access to the most common queries is available in `src/simple_api.py`.

The shared neuPrint helpers load your token from `NEUPRINT_API_KEY` in the repository-root `.env` file or the process environment for online neuPrint interactions, e.g. fetching meshes.

Analysis thresholds and reported contact areas are expressed in nanometres and square nanometres, respectively. Mesh coordinates remain in their dataset-native units and are converted using the configured nanometres-per-native-unit scale.

## Explore the project

| Example                                                                           | What it shows                                                                                                                                         |
| --------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`scripts/example_contact.ipynb`](scripts/example_contact.ipynb)                 | A two-neuron contact comparison: fetches meshes for body IDs `61997` and `117461`, calculates contact metrics, then visualizes adjacent vertices. |
| [`scripts/example_bushy_detection.ipynb`](scripts/example_bushy_detection.ipynb) | Experimental bush detection and spline-based analysis using mesh geometry and medulla column data.                                                    |

Important to note, these examples connect to neuPrint and need `NEUPRINT_API_KEY` configured in `.env`. Keep credentials private; never commit them.

## Contact measurements

The contact example `example_contact.ipynb` uses three settings:

| Setting            |                Example value | Meaning                                                  |
| ------------------ | ---------------------------: | -------------------------------------------------------- |
| Distance threshold |              **50 nm** | Distance cutoff used to identify adjacent mesh vertices. |
| Voxel side length  |             **200 nm** | Grid resolution used by the shared-voxel contact score.  |
| Coordinate scale   | **8 nm / native unit** | Conversion from mesh coordinates to physical distance.   |

For a neuron pair, `NeuronComp.compare_pair_in_memory` computes any subset of
the analysis criteria below (passed as its `analysis_criteria` list):

| Criterion                    | What it measures                                                                                                     |
| ---------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| `total_area_nm`              | Total mesh surface area of each neuron, in nm².                                                                       |
| `shared_voxel_score`         | Shared-voxel contact proxy: bins nearby vertices into cubes of side `voxel_size_nm` and scores cubes shared by both meshes. Unitless, not an area. |
| `min_vertex_span_area`       | Approximate contact-patch area on each mesh, estimated from the spacing of the selected contact vertices, in nm². The pair value is the smaller of the two estimates. Assumes locally uniform vertex spacing. |
| `min_vertex_span_area_frac`  | `min_vertex_span_area` divided by each neuron's total surface area (dimensionless). Requires watertight meshes.       |
| `min_frac_adj_verts`         | Fraction of each neuron's vertices lying within `threshold_nm` of the other neuron; the smaller of the two directions. |
| `combined_frac_adj_verts`    | Fraction of contact vertices over all vertices of both neurons combined (one number per pair).                        |
| `sampled_surface_proximity`  | Sampling-based near-surface area: samples each triangle at its vertices, edge midpoints, and centroid and measures each sample's distance to the other mesh, in nm². Area-weighted estimates, not exact patch areas; supports open meshes and does not directly imply biological contact. |
| `mesh_density`               | Mesh density (vertices per surface area) of each neuron. Requires watertight meshes.                                  |
| `save_adj_vertices`          | Returns the coordinates of the selected contact vertices on each mesh, used for visualization.                        |

## Code map

- [`src/`](src/.) main application source code, organized into stage packages:
  - [`src/preprocessing/`](src/preprocessing/) loads and prepares mesh and dataset inputs:
    - [`cli.py`](src/preprocessing/cli.py) runner argument parsing helpers.
    - [`datasets.py`](src/preprocessing/datasets.py) loads datasets and fetches medulla column pin positions.
    - [`mesh_io.py`](src/preprocessing/mesh_io.py) loads OBJ meshes and preloads neurons, bounds, and KD-trees.
    - [`mesh_repair.py`](src/preprocessing/mesh_repair.py) heals meshes by filling holes and removing small fragments.
    - [`neuprint_io.py`](src/preprocessing/neuprint_io.py) creates the neuPrint client, queries body IDs, and fetches meshes.
    - [`sftp_io.py`](src/preprocessing/sftp_io.py) downloads meshes over password-authenticated SSH/SFTP.
  - [`src/mainprocessing/`](src/mainprocessing/) contains the geometry and neuron-pair analysis methods:
    - [`bush/`](src/mainprocessing/bush/) Dm4 bush analysis: [`geometry.py`](src/mainprocessing/bush/geometry.py) (bush mesh splitting, healing, PCA cutoffs), [`splines.py`](src/mainprocessing/bush/splines.py) (spline fitting and soma/CBF stripping), [`analysis.py`](src/mainprocessing/bush/analysis.py) (bushes-among-trees and aliasing results), and [`pipeline.py`](src/mainprocessing/bush/pipeline.py) (the `dm4_bush_pipeline` entry point).
    - [`anatomy/`](src/mainprocessing/anatomy/) ROI-scoped anatomy: [`roi.py`](src/mainprocessing/anatomy/roi.py) (concave-hull ROI operations and `NeuronProcessing`) and [`detection.py`](src/mainprocessing/anatomy/detection.py) (`NeuronDetection`).
    - [`contact/`](src/mainprocessing/contact/) neuron-pair contact metrics: [`neuron_comp.py`](src/mainprocessing/contact/neuron_comp.py) defines `NeuronComp`.
  - [`src/postprocessing/`](src/postprocessing/) exports tabular summaries and creates visualizations and reports:
    - [`reporting/`](src/postprocessing/reporting/) results output: [`export.py`](src/postprocessing/reporting/export.py) (CSV/JSON exports with metadata) and [`document.py`](src/postprocessing/reporting/document.py) (comparison reports and Markdown run documents).
    - [`viz/`](src/postprocessing/viz/) visualizations: [`static.py`](src/postprocessing/viz/static.py) (static Matplotlib 3D plots), [`interactive.py`](src/postprocessing/viz/interactive.py) (interactive Plotly contact visualizations), and [`navis_view.py`](src/postprocessing/viz/navis_view.py) (navis-based mesh views).
  - [`src/simple_api.py`](src/simple_api.py) provides one-line helpers (`get_total_surface`, `get_contact_area`, `get_relative_contact`, `get_surface_in_roi`, `plot_contact`) that hide client creation, mesh download, and geometry behind single calls; they load `NEUPRINT_API_KEY` from `.env`.
  - [`src/config.py`](src/config.py) defines the data, analysis, and visualization configuration objects.
- [`scripts/`](scripts/.) deployment scripts and database helper scripts
- [`data/`](data/.) analysis results and data such as mesh files used as input
  - [`data/assets/`](assets/.) pictures used in README or documentation
- [`tests/`](tests/) contains the project's test suite and sample meshes.
- [`docs/`](docs/.) the documentation lives here
