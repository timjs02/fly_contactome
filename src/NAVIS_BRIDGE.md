# Opt-in MeshNeuron bridge

The bridge lets custom analyses use navis morphology objects with the existing
`NeuronComp` contact engine. It does not change the OBJ parser, contact definition,
area estimator, threshold boundary, CSV schema, directory constructor or runner
CLI. The default CLI remains vertex-only to avoid loading faces for whole cohorts
without an explicit choice.

## Local meshes

Run this from a notebook with `src` on `sys.path`, or import these functions from
the existing modules when composing a run in `runner.py`:

```python
from pathlib import Path
from preproc import get_all_mesh_paths, preload_mesh_neurons
from mainproc import NeuronComp

a = preload_mesh_neurons(get_all_mesh_paths(Path("data/meshes/Dm4_meshes")), 8.0)
b = preload_mesh_neurons(get_all_mesh_paths(Path("data/meshes/L3_meshes")), 8.0)
comp = NeuronComp.from_neurons(a, b, base_res=8.0)

threshold_native = comp.get_native_units(50.0)
result = comp.compare_pair_in_memory(16333, 100049, threshold_native, 200.0) # comp of dm4 neuron with bid 16333 to l3 neuron with bid 100049
indices_a, indices_b = comp.adjacent_vertex_indices(
    61997, 117461, threshold_native
)
```

Body IDs must exist in your chosen cohorts. The loader wraps `load_obj_mesh` using
`MeshNeuron(..., process=False)`, retains duplicate and unused vertices and the
parser's triangulation, and uses the same float64 coordinates as the legacy
preloader. It sets unit metadata without rescaling coordinates.

## Custom functions and existing navis objects

Your functions can consume a MeshNeuron and original vertex indices directly:

```python
import navis
import numpy as np

def selected_face_area_nm2(
    mesh: navis.MeshNeuron, indices: np.ndarray, nm_per_unit: float
) -> float:
    selected = np.zeros(len(mesh.vertices), dtype=bool)
    selected[indices] = True
    face_mask = selected[mesh.faces].all(axis=1)
    return float(mesh.trimesh.area_faces[face_mask].sum()) * nm_per_unit**2

area = selected_face_area_nm2(comp.neurons1[61997], indices_a, comp.base_res)
neurons = navis.NeuronList(list(comp.neurons1.values()))
```

This fully-selected-triangle measurement is distinct from the existing
`min_contact_area` vertex-span estimate; do not substitute it silently.
`.trimesh` may allocate additional geometry buffers, so create those views only
when needed. Faces are held in memory for every explicitly loaded MeshNeuron.

For an already fetched `NeuronList`, check unique integer IDs before constructing
`{n.id: n for n in neurons}` and passing the registry to `from_neurons`.
No remote connection or fetch is performed by the bridge. Dataset identity,
spatial alignment, source resolution and cohort completeness remain caller
responsibilities; unit validation alone cannot establish them.

## Invariants and limitations

- **Input contract:** Both cohorts must be nonempty mappings with matching integer
  keys and neuron IDs, finite nonempty vertices, valid triangular face indices,
  and physical isotropic units matching `base_res`. Empty face tables are allowed.
- **Units:** Imported arrays are not cast or rescaled by `from_neurons`. Mixed,
  unknown, dimensionless and anisotropic units are rejected. Convert explicitly
  before building the comparison; if coordinates become nm, use `base_res=1.0`.
- **Ownership:** Registry mappings are shallow snapshots, but MeshNeuron objects
  and vertex arrays are borrowed. Treat geometry and units as read-only while
  using a comparison. After any mutation, transformation, processing or unit
  conversion, discard old contact indices and rebuild with `from_neurons`.
  External KDTree/bounds caches do not automatically follow navis mutations.
- **Self-comparison:** `from_neurons(a)` or `from_neurons(a, a)` shares both sides'
  registries, arrays, bounds and trees. Two distinct mappings create separate
  caches. Bounds use mesh vertices only, never attached synapse connectors.
- **Files:** In-memory instances have empty `meshpaths1/2`. They support the
  numerical methods; they do not pretend to have a directory-backed provenance.
  For directory-created instances, `neurons1/2` are `None`.
- **Existing unit wrapper:** The legacy `adjacent_vertices(threshold_nm)` wrapper
  still has its pre-existing conversion issue. This bridge deliberately does not
  fix unrelated behavior: use `adjacent_vertex_indices` with the explicit native
  threshold, as above. Scientific kernels are unchanged.

Run the new offline checks with:

```bash
python -m pytest tests/test_navis_interop.py -q
```

They cover original indexing, duplicate/unused vertices, polygon triangulation,
units, connector-independent bounds, shared caches, strict threshold boundaries,
custom face metrics and exact equivalence on the bundled Dm4/L3 meshes.
