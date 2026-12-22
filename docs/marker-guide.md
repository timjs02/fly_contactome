# Adding pdoc Markers to API Reference

This guide shows how to add HTML comment markers to `docs/api-reference.md` so that the GitHub Action can auto-update specific sections from code docstrings while preserving your curated narrative.

## Marker Pattern

Wrap any section you want auto-updated with these HTML comments:

```markdown
<!-- pdoc:start Module.Class -->
*Content here will be replaced by pdoc output on each push to main.*
<!-- pdoc:end Module.Class -->
```

The identifier (`Module.Class`) must match a Python module or class path, for example:

- `config.DataConfig`
- `config.RunConfig`
- `mainprocessing.contact.neuron_comp.NeuronComp`
- `simple_api.get_contact_area`

## Example: Adding markers to existing sections

Here's how a section in your current `api-reference.md` would look with markers:

**Before:**

```markdown
### `config.DataConfig`

```python
DataConfig(
    mesh_dir: str | Path,
    nm_per_native_unit: Real = 8,
    annotation_path: str | Path | None = None,
)
```

Read-only properties are `mesh_dir`, `nm_per_native_unit`, and `annotation_path`.

```

**After (with markers):**
```markdown
### `config.DataConfig`

<!-- pdoc:start config.DataConfig -->
*Auto-generated from docstrings — will be replaced on push to main.*
<!-- pdoc:end config.DataConfig -->

Read-only properties are `mesh_dir`, `nm_per_native_unit`, and `annotation_path`.
*Your curated notes about DataConfig behavior stay here.*
```

## Sections to mark in your current api-reference.md

You can add markers to any of these sections. The GitHub Action will only replace content between the markers:

| Section                               | Marker identifier                                 |
| ------------------------------------- | ------------------------------------------------- |
| `config.DataConfig`                 | `config.DataConfig`                             |
| `config.RunConfig`                  | `config.RunConfig`                              |
| `config.VisualizationConfig`        | `config.VisualizationConfig`                    |
| `NeuronComp` constructor            | `mainprocessing.contact.neuron_comp.NeuronComp` |
| `simple_api.get_contact_area`       | `simple_api.get_contact_area`                   |
| `simple_api.get_total_surface`      | `simple_api.get_total_surface`                  |
| `simple_api.get_relative_contact`   | `simple_api.get_relative_contact`               |
| ROI processing (`NeuronProcessing`) | `mainprocessing.anatomy.roi.NeuronProcessing`   |

## What stays curated (never auto-replaced)

These sections have no markers and will never be touched by the GitHub Action:

- Import setup and conventions
- Usage guides, tutorials and examples
- Scientific caveats and notes
- Cross-references to other pages
- Validation and error behavior notes

## Workflow

1. You add markers to `docs/api-reference.md` around sections you want auto-synced
2. You push changes to `src/**/*.py` (or manually trigger the workflow)
3. GitHub Action runs pdoc to generate markdown from docstrings
4. The marker replacement script swaps content between markers only
5. Your curated narrative outside markers is preserved exactly
6. Changes are committed back to `main` with `[skip ci]` to avoid loops
