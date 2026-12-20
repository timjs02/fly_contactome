---
layout: default
title: Fly Contactome documentation
permalink: /index.html
---

# Fly Contactome

Fly Contactome is research code for studying physical contacts between fly neurons from connectome mesh data. It can compare local OBJ meshes, download meshes from neuPrint, estimate contact and surface-area metrics, clip neurons to anatomical regions, visualize contact patches, and analyze Dm4 bushy arbors.

## Documentation map

| Section | What it contains |
| --- | --- |
| [Architecture and workflows](workflows.html) | Pipeline stages, repository layout, execution modes, units, and output conventions. |
| [Technical API reference](api-reference.html) | Public configuration, analysis, preprocessing, ROI, bush, export, and visualization APIs. |
| [Analysis guides](guides.html) | Recipes for existing analyses and additional analyses you can build with the code. |
| [Tutorials](tutorials.html) | Step-by-step local, neuPrint, ROI, and custom-sweep tutorials. |
| [GitHub Pages publishing](publishing.html) | How to publish this directory as the repository documentation site. |

## Quick start

Install the dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

Inspect the executable local runner:

```bash
python src/runner.py --help
```

Run a threshold and voxel-size sweep over two directories of numeric-ID OBJ meshes:

```bash
python src/runner.py \
  --mesh-dir-a /path/to/mesh-set-a \
  --mesh-dir-b /path/to/mesh-set-b \
  --thresholds-nm 25 50 100 \
  --voxel-sizes-nm 200 400 \
  --base-res 8 \
  --output-dir data/results
```

Omit `--mesh-dir-b` to compare unique pairs within one cohort. Meshes are discovered when an OBJ filename has a numeric body ID as its stem, such as `61997.obj`; nonnumeric OBJ files are ignored, and nested directories are searched recursively.

For a quick neuPrint-based query, see the [simple API tutorial](tutorials.html#tutorial-2-quick-neuprint-queries-with-the-simple-api). For a fully local, face-aware Python analysis, see [Build an in-memory contact analysis](guides.html#build-an-in-memory-contact-analysis).

## Choose an entry point

| Need | Recommended entry point |
| --- | --- |
| Repeatable local cohort comparison | `src/runner.py` |
| One-off neuPrint surface or contact query | `src/simple_api.py` |
| Fine-grained metrics on loaded meshes | `NeuronComp` in `src/mainprocessing/contact/neuron_comp.py` |
| ROI surface area or clipping | `NeuronProcessing` in `src/mainprocessing/anatomy/roi.py` |
| Nearby-neuron candidate discovery | `NeuronDetection` in `src/mainprocessing/anatomy/detection.py` |
| Dm4 bush and column-spline analysis | `src/mainprocessing/bush/` and the bush example notebook |
| Exploratory notebook analysis | Notebooks under `scripts/analysis/` and `scripts/examples/` |

## Scientific conventions

- Mesh coordinates stay in dataset-native units.
- `base_res` in analysis classes and `nm_per_native_unit` in configuration describe nanometres per native coordinate unit. The usual default is `8`.
- Distance thresholds and voxel side lengths are specified in nanometres.
- Surface areas and sampled near-surface areas are reported in square nanometres.
- The shared-voxel score is a unitless geometric proxy, not an area.
- Vertex-span areas are approximations that assume locally uniform vertex spacing. Sampled surface proximity is also an estimate, not proof of biological contact.

## Credentials and generated data

NeuPrint and SFTP workflows need credentials. For neuPrint, copy `.env.example` to `.env` in the repository root and set `NEUPRINT_API_KEY`. Keep tokens and passwords in local ignored files or environment variables; never commit or print them. If an existing notebook contains a pasted credential, remove it from the shared source and rotate that credential.

Generated CSV, JSON, pickle, plot, and HTML artifacts belong under configured result directories. They are analysis outputs, not documentation source files.

## Publishing

This directory is configured as a Jekyll site with `index.md` as its homepage. See [GitHub Pages publishing](publishing.html) for the repository settings and the exact `/docs` folder selection.
