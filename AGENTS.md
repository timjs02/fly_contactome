# Project Overview & Architecture

This repository is dedicated to analysing and characterising the fly connectome as a contactome (the physical contacts between neurons). It is written in Python and tested via pytest. The supported Python version should be kept consistent with the version declared by the project.

Design philosophy: A "run" is an experiment or analysis pipeline conducted on connectome data. The runs have a repeatable structure and should be executed through the script runner.py. Functions are added into the module files for better modularity.

## Directory Structure & Responsibilities

- `src/`: contains scripts
  - `./blender/`: blender visualization files
  - `config.py`: config for runs via the DataConfig and RunConfig classes
  - `fetch.ipynb`: used to retrieve files from remote sftp server
  - `preproc.py`: functions for parsing, loading data, preloading data in runs to reduce memory footprint and get paths
  - `postproc.py`: funtions for plotting, exporting data after runs and documenting runs
  - `mainproc.py`: classes with functions used in analysis pipeline to detect adjacency of vertices and faces, contact area, comparing neuron pairs in memory and check bonding box overlap
  - `runner.py`: script / main program to execute each run (analysis pipeline) in a repeatable fashion, here the functions from the other files in `src/` are imported
- `tests/`: Pytest suite. Unit tests for scripts in  /src.
- `data/`: contains data as input for runs and past ouputs of runs such as documentation and results

## Development Commands

- Run tests with the active interpreter: `python -m pytest tests/ -v`
- Type checking: `pyright src/` (or `mypy src/`); use the checker selected/configured by the project.
- Lint: `ruff check .`
- Run a local mesh comparison: `python src/runner.py --help`
- Example threshold/voxel sweep: `python src/runner.py --mesh-dir-a <DIR> --mesh-dir-b <DIR> --thresholds-nm 25 50 100 --voxel-sizes-nm 200 400`
- Visualize saved results without rerunning analysis: `python src/runner.py --mode visualize --results-csv <all_contacting_pairs.csv> --mesh-dir-a <DIR_A> --mesh-dir-b <DIR_B> --top-by-area 10`
- Run analysis and visualize its top 10 contact areas: `python src/runner.py --mode analyze-and-visualize --mesh-dir-a <DIR_A> --mesh-dir-b <DIR_B>`
- Rank scores by threshold and voxel size with `--ranking-scope per-threshold`; select one saved pair with `--body-pair <BODY_ID_A> <BODY_ID_B> --threshold-nm <NM>`.

## Code Conventions & Standards

- Language version: Python. Keep the supported minimum and tested version aligned across project documentation and tooling; do not assume Node.js is part of this project.
- Type annotations: Strict typing required on all public function signatures. Prefer `Path` for filesystem paths and explicit validation for public configuration values.
- Error handling: Never use bare `except:`. Raise informative, domain-specific exceptions and preserve the original cause. Do not silently convert failures into empty results or fallback values.
- Dependencies: Prefer standard library or existing dependencies before proposing new packages.
- Architecture: Keep configuration, preprocessing, contact analysis, postprocessing, and run orchestration in their established modules under `src/`. Route repeatable analysis runs through `src/runner.py`; avoid adding new behavior to legacy scripts when the current pipeline is appropriate.
- New features or changes should not duplicate those already implemented in other files, modularity is key.
- Scientific correctness: State units explicitly. Mesh coordinates use dataset-native units; thresholds and reported measurements may use nm or nm². Preserve existing threshold-boundary and contact-area semantics unless intentionally changed and documented.
- Tests: Follow the existing pytest style. Prefer small synthetic NumPy inputs and `tmp_path` for file-based tests; tests should be deterministic and should not require live SFTP/neuprint access by default.

## Negative Constraints (What NOT to do)

- Do NOT rewrite entire files when making localized edits.
- Do NOT add mock fallback data inside core pipelines.
- Do NOT commit or create files outside the designated subdirectories.
- Do NOT silently return empty data, defaults, or success-shaped results when an operation fails; report or raise an informative error.
- Do NOT change coordinate scales, units, threshold inclusivity, or contact-area definitions without documenting the change and adding focused tests, including boundary cases where relevant.
- Do NOT overwrite source meshes, annotations, credentials, or existing experiment results; add generated outputs only to the configured output location.
- Do NOT make ordinary unit tests depend on live services, credentials, or large downloads. Keep external-service tests explicitly opt-in.
- Do NOT expose credentials or server configuration in logs, tests, generated files, or commits.
- Do NOT refactor legacy notebooks/scripts or reformat unrelated files as part of a localized change.
- Do NOT use Python features newer than the declared minimum supported version.
- Do NOT assume past-session history is available; use repository documentation and current code as the source of truth, and ask for missing context when it matters.
