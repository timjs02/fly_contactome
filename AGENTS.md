# Fly Contactome Repository Guide

This repository studies physical contacts between fly neurons from connectome
mesh data. It is primarily a Python research project using NumPy, SciPy,
Trimesh, PyKDTree, pandas, Plotly, Matplotlib, navis, neuPrint, and pytest.

The source tree is split into importable pipeline modules. Repeatable mesh
experiments should be run through `src/runner.py`, while notebooks and
experimental scripts are for exploration and remain secondary to the modular
pipeline.

## Repository layout

- `src/` - current Python application modules:
  - `config.py` - validated `DataConfig`, `RunConfig`, and
    `VisualizationConfig` values.
  - `preprocessing/` - stage package split by area: `cli.py` (argument parsing),
    `datasets.py`, `neuprint_io.py`, `sftp_io.py`, `mesh_io.py` (OBJ loading,
    preloading, KD-trees, bounding boxes), and `mesh_repair.py`.
  - `mainprocessing/` - stage package split by area: `bush/` (`geometry.py`,
    `splines.py`, `analysis.py`, `pipeline.py`), `anatomy/` (`roi.py`,
    `detection.py`), and `contact/` (`neuron_comp.py`).
  - `postprocessing/` - stage package split by area: `reporting/` (`export.py`,
    `document.py`) and `viz/` (`static.py`, `interactive.py`, `navis_view.py`).
  - `preproc.py`, `mainproc.py`, `postproc.py`, `roi_hull.py` - compatibility
    facades that re-export the historical top-level APIs.
  - `runner.py` - repeatable command-line run orchestration. It creates
    timestamped run directories, prunes pairs by AABB overlap, runs threshold
    and voxel sweeps, and writes reports/artifacts.
  - `__init__.py` - package marker.
  - `testing.py` - profiling helper, not the pytest suite.
- `scripts/` - notebooks and a navis bridge note. The contact, Dm4, bush, and
  surface analyses are documented in notebooks; these are exploratory inputs,
  not the primary source of reusable production logic.
- `tests/` - pytest suite:
  - `tests/src/` contains unit and integration-style tests for the modules,
    runner, visualizations, bush analysis, navis interop, and mesh geometry.
  - `tests/meshes/` contains small OBJ fixtures.
  - `test_ds.ipynb` and `test_online.ipynb` are notebook tests.
- `data/` - repository data and generated analysis artifacts:
  - mesh directories, annotation and manifest data, and body-ID lists;
  - `data/results/` contains historical runs, exported sweeps, plots, and
    reports. Treat these files as generated or historical, not source meshes.
- `assets/` - documentation image assets.
- `requirements.txt` - pinned Python environment dependencies.
- `pyrefly.toml` - local Pyrefly configuration, including the Python 3.14
  virtual-environment search path.
- `README.md` - setup, examples, and the high-level code map.
- `AGENTS.md` - repository instructions for coding agents.

There is no `src/blender/` directory in the current tree. Any Blender work is
kept outside the present Python pipeline unless it is added in a future change.

## Current execution paths

Common commands:

```bash
python -m pytest tests/ -v
python src/runner.py --help
python src/runner.py --mesh-dir-a <DIR_A> --mesh-dir-b <DIR_B> \
  --thresholds-nm 25 50 100 --voxel-sizes-nm 200 400
python src/runner.py --mode visualize \
  --results-csv <all_contacting_pairs.csv> \
  --mesh-dir-a <DIR_A> --mesh-dir-b <DIR_B> --top-by-area 10
python src/runner.py --mode analyze-and-visualize \
  --mesh-dir-a <DIR_A> --mesh-dir-b <DIR_B>
```

The runner supports within-directory comparisons and cross-directory
comparisons. A within-directory run compares unique mesh pairs; a
cross-directory run compares the Cartesian product. Candidate pairs are first
pruned using native-coordinate axis-aligned bounding boxes.

The runner uses a thread pool for geometry work, but mesh loading/preloading
and configuration remain outside the worker pair loop. An analysis run writes
a unique `run_<timestamp>` directory beneath `data/results/` (or another
configured output root) containing CSV summaries, a Markdown report, and
optional visualizations.

## Scientific and data conventions

- Mesh coordinates remain in dataset-native units.
- `DataConfig.nm_per_native_unit` is the isotropic conversion scale to nm.
- CLI thresholds and reported voxel lengths use nm.
- Contact areas use nm².
- Preserve existing threshold inclusivity and contact-area definitions unless
  the scientific behavior is intentionally changed, documented, and covered by
  boundary tests.
- Candidate pair pruning must not change later geometry semantics.
- Do not overwrite source meshes, annotations, credentials, or existing run
  artifacts. Add new generated output only under a configured run/output
  location.
- `token.txt` and other neuPrint credentials are local private inputs. Never
  commit or log credentials, server configuration, or API tokens.
- Live neuPrint/SFTP behavior must not make ordinary unit tests nondeterministic.
  Keep external-service coverage opt-in or clearly isolated.

## Code conventions

- Write strict, useful Python type annotations on public functions and
  configuration APIs. Prefer `Path` objects for filesystem paths.
- Keep geometry, I/O, configuration, reporting, and CLI orchestration in their
  established modules. Reuse existing classes/helpers before adding
  duplicates.
- Route repeatable analysis behavior through `src/runner.py`; do not add core
  behavior back to legacy scripts or notebooks.
- Validate public configuration values explicitly and raise informative
  exceptions with the original cause preserved.
- Never use bare `except:` or convert failures into silent defaults or
  success-shaped empty results.
- Prefer NumPy vectorization and existing KD-tree/trimesh helpers where they
  fit; avoid unrelated refactors.
- Keep local changes surgical and batch coherent edits. Do not rewrite entire
  files for localized fixes.
- Follow existing pytest patterns. Use small synthetic NumPy inputs and
  `tmp_path` for file-based tests whenever possible.
- Do not introduce dependencies when the standard library or existing project
  dependencies provide the needed behavior.
- Keep the supported Python floor and test/tool configuration aligned; there
  is currently no packaging metadata or standalone Python-version declaration
  to use as the canonical floor. Do not introduce syntax newer than the
  repository's established environment without updating tooling/documentation.

## Validation

Run the smallest relevant test target first, then the full suite when needed:

```bash
python -m pytest tests/src/test_<area>.py -v
python -m pytest tests/ -v
ruff check .
pyrefly check
```

There is no repository-provided packaging build; verify actual behavior through
pytest and the relevant `src/runner.py` mode.
