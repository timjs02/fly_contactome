# Fly contactome

> Research code for exploring the physical contacts between neurons in fly connectome mesh data.

<p align="center">
  <img src="assets/neuron-contact-hero.svg" alt="Two branching neurons meeting around a highlighted contact patch" width="390">
</p>

The project compares neuron mesh geometry to find nearby surface vertices, quantify contact patches, and visualize the results. The notebooks are the best place to see how the analyses are composed.

## Getting set up

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Open one of the notebooks under [`scripts/`](scripts/) in your notebook environment. The contact example uses neuPrint data; local mesh loading and in-memory analysis helpers are available in `src/preprocessing/` and `src/mainprocessing/` (with legacy `src/preproc.py` and `src/mainproc.py` facades).

Put a file "token.txt" in your repository root folder containing the neuprint API access token for online neuPrint interactions, e.g. fetching meshes.

Analysis thresholds and reported contact areas are expressed in nanometres and square nanometres, respectively. Mesh coordinates remain in their dataset-native units and are converted using the configured nanometres-per-native-unit scale.

## Explore the project

| Example                                                                           | What it shows                                                                                                                                         |
| --------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`scripts/example_contact.ipynb`](scripts/example_contact.ipynb)                 | A two-neuron contact comparison: fetches meshes for body IDs `61997` and `117461`, calculates contact metrics, then visualizes adjacent vertices. |
| [`scripts/dm4_analysis_pipeline.ipynb`](scripts/example_bu)                      | An exploratory Dm4 analysis, including local and neuPrint mesh sources and comparisons with other neuron types.                                       |
| [`scripts/example_bushy_detection.ipynb`](scripts/example_bushy_detection.ipynb) | Experimental bush detection and spline-based analysis using mesh geometry and medulla column data.                                                    |

Important to note, these examples connect to neuPrint and needs access credentials (in token.txt) configured locally. Keep credentials private; never commit them.

## Contact measurements

The contact example `example_contact.ipynb` uses three settings:

| Setting            |                Example value | Meaning                                                  |
| ------------------ | ---------------------------: | -------------------------------------------------------- |
| Distance threshold |              **50 nm** | Distance cutoff used to identify adjacent mesh vertices. |
| Voxel side length  |             **200 nm** | Grid resolution used by the shared-voxel contact score.  |
| Coordinate scale   | **8 nm / native unit** | Conversion from mesh coordinates to physical distance.   |

For a neuron pair, the analysis can count shared occupied voxels and estimate contact-patch area on each mesh from its selected vertices. The pair area is the smaller of those two estimates. The example notebook also displays the selected contact vertices on the neuron meshes.

For an alternate, sampling-based surface-proximity estimate, request the
`sampled_surface_proximity` analysis criterion. It samples each triangle at its
vertices, edge midpoints, and centroid, then measures each sample's closest
distance to the other mesh's triangles. The returned near-area values are
area-weighted estimates, not exact patch areas; the method supports open meshes
and does not directly imply biological contact.

`NeuronDetection.find_nearby_neurons` provides an ROI-scoped nearest-neuron
search. It finds the source neuron's intersected ROIs, queries neurons in any
of those ROIs, and ranks their fetched meshes by exact FCL triangle-surface
distance. `threshold_nm` is optional; when supplied, it is an inclusive
maximum distance. Standard neuPrint neuron queries do not expose per-neuron
mesh bounding boxes, so the search computes AABBs from fetched mesh vertices.
Candidates are fetched in batches; local bounds prune FCL calculations, not
network transfers, so searching without a distance cutoff can be data-intensive.

```python
detector = mainproc.NeuronDetection(client, base_res=8.0)
ranked_neighbors = detector.find_nearby_neurons(bodyId=12345, threshold_nm=500)
```

## Code map

- [`src/`](src/.) main application source code, organized into stage packages
  with per-area modules and compatibility facades:
  - [`src/preprocessing/`](src/preprocessing/) loads and prepares mesh and dataset inputs (CLI, datasets, neuPrint/SFTP I/O, mesh loading and repair).
  - [`src/mainprocessing/`](src/mainprocessing/) contains the geometry and neuron-pair analysis methods (`bush/`, `anatomy/`, and `contact/`).
  - [`src/postprocessing/`](src/postprocessing/) exports tabular summaries and creates visualizations and reports (`reporting/` and `viz/`).
  - [`src/preproc.py`](src/preproc.py), [`src/mainproc.py`](src/mainproc.py), and [`src/postproc.py`](src/postproc.py) remain as compatibility facades re-exporting the historical top-level APIs.
  - [`src/config.py`](src/config.py) defines the data, analysis, and visualization configuration objects.
- [`scripts/`](scripts/.) deployment scripts and database helper scripts
- [`data/`](data/.) analysis results and data such as mesh files used as input
- [`tests/`](tests/) contains the project's test suite and sample meshes.
- [`docs/`](docs/.) the documentation lives here
- [`assets/`](assets/.) pictures used in README or documentation
