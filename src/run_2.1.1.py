import numpy as np
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor, as_completed
from scipy.spatial import KDTree
from pathlib import Path

import preproc
from my_methods import NeuronProcessing


# -------------------------------------------------------------------------
# STEP 1: Preload All Meshes & Precompute Geometric Structures Once
# -------------------------------------------------------------------------
print("Loading all meshes into RAM...")
mesh_dir = Path("../data/run2.0/Mi1_meshes/")
mesh_paths = {
    int(f.stem): str(f.resolve())
    for f in mesh_dir.glob("*.obj")
    if f.stem.isdigit()
}

# 1. Load vertices into float32 to reduce memory footprint (~1.5 GB for 1,773 meshes)
mesh_vertices = {
    bid: np.asarray(preproc.load_obj_vertices(path), dtype=np.float32)
    for bid, path in mesh_paths.items()
}

# 2. Precompute Axis-Aligned Bounding Boxes (AABB) for instant spatial rejection
# Bounds structure: (min_x, min_y, min_z), (max_x, max_y, max_z)
mesh_bounds = {
    bid: (verts.min(axis=0), verts.max(axis=0))
    for bid, verts in mesh_vertices.items()
}

# 3. Prebuild spatial KDTrees once per neuron
print("Prebuilding spatial KDTrees...")
mesh_trees = {
    bid: KDTree(verts, balanced_tree=True)
    for bid, verts in mesh_vertices.items()
}

# -------------------------------------------------------------------------
# STEP 2: Optimized Comparison Function with Pruning
# -------------------------------------------------------------------------
def boxes_overlap(bounds_a: tuple[np.ndarray, np.ndarray], 
                  bounds_b: tuple[np.ndarray, np.ndarray], 
                  margin: float) -> bool:
    """Check if two AABBs are within margin distance along all 3 axes."""
    min_a, max_a = bounds_a
    min_b, max_b = bounds_b
    if (min_a[0] - margin > max_b[0]) or (min_b[0] - margin > max_a[0]):
        return False
    if (min_a[1] - margin > max_b[1]) or (min_b[1] - margin > max_a[1]):
        return False
    if (min_a[2] - margin > max_b[2]) or (min_b[2] - margin > max_a[2]):
        return False
    return True

def compare_pair_in_memory(
    body_id_a: int,
    body_id_b: int,
    processing: NeuronProcessing,
    threshold_nm: float,
    voxel_size_nm: float,
) -> tuple[int, int, int]:
    threshold_native = processing.get_native_units(threshold_nm)

    # 1. AABB Rejection (Nanosecond check: eliminates ~90-95% of pairs)
    if not boxes_overlap(mesh_bounds[body_id_a], mesh_bounds[body_id_b], threshold_native):
        return (body_id_a, body_id_b, 0)

    verts_a = mesh_vertices[body_id_a]
    verts_b = mesh_vertices[body_id_b]
    tree_a = mesh_trees[body_id_a]
    tree_b = mesh_trees[body_id_b]

    # 2. Dual KD-Tree Query (C++ executes in parallel; GIL released)
    dist_a, _ = tree_b.query(verts_a, k=1, distance_upper_bound=threshold_native)
    near_a = verts_a[np.isfinite(dist_a)]
    if len(near_a) == 0:
        return (body_id_a, body_id_b, 0)

    dist_b, _ = tree_a.query(verts_b, k=1, distance_upper_bound=threshold_native)
    near_b = verts_b[np.isfinite(dist_b)]
    if len(near_b) == 0:
        return (body_id_a, body_id_b, 0)

    # 3. Voxel Binning on Contacting Vertices
    _, total_score = processing.count_contact_vertices_by_voxel(
        (near_a, near_b),
        resolution_nm=voxel_size_nm,
    )
    return (body_id_a, body_id_b, total_score)

# -------------------------------------------------------------------------
# STEP 3: Multi-Threshold Evaluation Runner
# -------------------------------------------------------------------------
threshold_candidates = [25.0, 50.0, 75.0, 100.0]  # in nm
voxel_size_nm = 400.0
all_pairs = list(combinations(sorted(mesh_paths.keys()), 2))

sweep_summary = {}

for thresh_nm in threshold_candidates:
    print(f"\nEvaluating distance threshold: {thresh_nm} nm...")
    interacting_pairs = []
    
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [
            pool.submit(
                compare_pair_in_memory,
                id_a,
                id_b,
                NeuronProcessing(),
                threshold_nm=thresh_nm,
                voxel_size_nm=voxel_size_nm,
            )
            for id_a, id_b in all_pairs
        ]
        
        for future in as_completed(futures):
            body_a, body_b, score = future.result()
            if score > 0:
                interacting_pairs.append((body_a, body_b, score))
                
    total_contact_score = sum(score for _, _, score in interacting_pairs)
    sweep_summary[thresh_nm] = {
        "num_interacting_pairs": len(interacting_pairs),
        "total_score_sum": total_contact_score,
    }
    print(f"Results for {thresh_nm} nm: {len(interacting_pairs)} contacting pairs, Total Score Sum: {total_contact_score}")
