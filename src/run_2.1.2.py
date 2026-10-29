from unittest import result
import numpy as np
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor, as_completed
from scipy.spatial import KDTree
from pathlib import Path
import time
import pandas as pd


import preproc
from postproc import _timestamped_path
from my_methods import NeuronProcessing

t0 = time.time()

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# -------------------------------------------------------------------------
# STEP 1: Preload All Meshes & Precompute Geometric Structures Once
# -------------------------------------------------------------------------
print("Loading all meshes into RAM...")
mesh_dir = PROJECT_ROOT / "data/run2.0/Mi1_meshes"
mesh_paths = {
    int(f.stem): str(f.resolve())
    for f in mesh_dir.glob("*.obj")
    if f.stem.isdigit()
}

# 1. Preload compact vertex coordinates and triangle indices for area calculations.
mesh_vertices: dict[int, np.ndarray] = {}
mesh_faces: dict[int, np.ndarray] = {}
for body_id, path in mesh_paths.items():
    vertices, faces = preproc.load_obj_mesh(path)
    mesh_vertices[body_id] = np.asarray(vertices, dtype=np.float32)
    mesh_faces[body_id] = faces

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
    threshold_native: float,
    voxel_size_nm: float,
) -> tuple[int, int, int, float]:
    # (AABB check removed here because it was already validated in candidate_pairs)
    verts_a = mesh_vertices[body_id_a]
    verts_b = mesh_vertices[body_id_b]
    tree_a = mesh_trees[body_id_a]
    tree_b = mesh_trees[body_id_b]

    dist_a, _ = tree_b.query(verts_a, k=1, distance_upper_bound=threshold_native)
    adjacent_indices_a = np.flatnonzero(np.isfinite(dist_a))
    near_a = verts_a[adjacent_indices_a]
    if len(near_a) == 0:
        return (body_id_a, body_id_b, 0, 0.0)

    dist_b, _ = tree_a.query(verts_b, k=1, distance_upper_bound=threshold_native)
    adjacent_indices_b = np.flatnonzero(np.isfinite(dist_b))
    near_b = verts_b[adjacent_indices_b]
    if len(near_b) == 0:
        return (body_id_a, body_id_b, 0, 0.0)

    _, total_score = processing.count_contact_vertices_by_voxel(
        (near_a, near_b),
        resolution_nm=voxel_size_nm,
    )
    contact_area_nm2 = processing.contact_area_adj_vert(
        (
            (verts_a, mesh_faces[body_id_a]),
            (verts_b, mesh_faces[body_id_b]),
        ),
        (adjacent_indices_a, adjacent_indices_b),
    )
    return (body_id_a, body_id_b, total_score, contact_area_nm2)


# -------------------------------------------------------------------------
# STEP 3: Multi-Threshold Evaluation Runner
# -------------------------------------------------------------------------
threshold_candidates = [25.0, 50.0, 75.0, 100.0]  # in nm
voxel_sizes_nm = [100.0, 200.0, 300.0, 400.0]
all_pairs = list(combinations(sorted(mesh_paths.keys()), 2))
nc = NeuronProcessing()

all_contact_records: list[dict] = []

print(f"\nTotal potential pairwise combinations: {len(all_pairs):,}")

for thresh_nm in threshold_candidates:
    for vox_nm in voxel_sizes_nm:
        threshold_native = nc.get_native_units(thresh_nm)

        # Pre-filter candidate pairs on the main thread (avoids 1.5M dead Future objects)
        candidate_pairs = [
            (id_a, id_b)
            for id_a, id_b in all_pairs
            if boxes_overlap(mesh_bounds[id_a], mesh_bounds[id_b], threshold_native)
        ]
        print(
            f"\n[Threshold: {thresh_nm} nm] "
            f"\n[Voxel size: {vox_nm} nm] "
            f"AABB pruned {len(all_pairs) - len(candidate_pairs):,} pairs. "
            f"Querying {len(candidate_pairs):,} candidates across threads..."
        )

        contact_count = 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [
                pool.submit(
                    compare_pair_in_memory,
                    id_a,
                    id_b,
                    nc,
                    threshold_native=threshold_native,
                    voxel_size_nm=vox_nm,
                )
                for id_a, id_b in candidate_pairs
            ]

            for future in as_completed(futures):
                body_a, body_b, score, contact_area_nm2 = future.result()
                if score > 0 or contact_area_nm2 > 0:
                    contact_count += 1
                    all_contact_records.append(
                        {
                            "voxel_size_nm": vox_nm,
                            "threshold_nm": thresh_nm,
                            "body_id_a": body_a,
                            "body_id_b": body_b,
                            "score": score,
                            "contact_area_nm2": contact_area_nm2,
                        }
                    )

    print(f"  -> Found {contact_count:,} contacting pairs.")

# -------------------------------------------------------------------------
# STEP 4: Distribution Metrics via pandas .describe() & Export
# -------------------------------------------------------------------------
# Define output export directory
export_dir = mesh_dir.parent / "exports"
export_dir.mkdir(parents=True, exist_ok=True)

if all_contact_records:
    df_pairs = pd.DataFrame(all_contact_records)

    # 1. Compute parametric & non-parametric distribution statistics
    group_columns = ["threshold_nm", "voxel_size_nm"]
    grouped = df_pairs.groupby(group_columns)
    grouped_scores = grouped["score"]
    grouped_areas = grouped["contact_area_nm2"]
    stats_df = grouped_scores.describe()

    # 2. Append additional distribution metrics (total sum and IQR)
    stats_df["total_score"] = grouped_scores.sum()
    stats_df["iqr"] = stats_df["75%"] - stats_df["25%"]
    area_stats = grouped_areas.describe().drop(columns="count").add_prefix("contact_area_")
    stats_df = stats_df.join(area_stats)
    stats_df["contact_area_total_nm2"] = grouped_areas.sum()
    stats_df["contact_area_iqr_nm2"] = (
        stats_df["contact_area_75%"] - stats_df["contact_area_25%"]
    )

    # 3. Clean up column names and index for reporting
    stats_df = stats_df.reset_index().rename(
        columns={
            "threshold_nm": "threshold_nm",
            "voxel_size_nm": "voxel_size_nm",
            "count": "contacting_pairs",
            "mean": "mean_score",
            "std": "std_score",
            "min": "min_score",
            "25%": "q25_score",
            "50%": "median_score",
            "75%": "q75_score",
            "max": "max_score",
            "total_score": "total_score_sum",
            "iqr": "iqr_score",
            "contact_area_mean": "mean_contact_area_nm2",
            "contact_area_std": "std_contact_area_nm2",
            "contact_area_min": "min_contact_area_nm2",
            "contact_area_25%": "q25_contact_area_nm2",
            "contact_area_50%": "median_contact_area_nm2",
            "contact_area_75%": "q75_contact_area_nm2",
            "contact_area_max": "max_contact_area_nm2",
        }
    )

    # Reorder columns logically: sample size -> totals -> central tendencies -> quartiles -> spread
    column_order = [
        "threshold_nm",
        "voxel_size_nm",
        "contacting_pairs",
        "total_score_sum",
        "contact_area_total_nm2",
        "mean_score",
        "std_score",
        "median_score",
        "iqr_score",
        "mean_contact_area_nm2",
        "std_contact_area_nm2",
        "median_contact_area_nm2",
        "contact_area_iqr_nm2",
        "min_score",
        "q25_score",
        "q75_score",
        "max_score",
        "min_contact_area_nm2",
        "q25_contact_area_nm2",
        "q75_contact_area_nm2",
        "max_contact_area_nm2",
    ]
    stats_df = stats_df[column_order]

    # Convert integer counts for clean display
    stats_df["contacting_pairs"] = stats_df["contacting_pairs"].astype(int)
    stats_df["total_score_sum"] = stats_df["total_score_sum"].astype(int)

    # 4. Export artifacts to disk
    summary_csv_path = _timestamped_path(export_dir / "threshold_sweep_summary.csv")
    pairs_csv_path = _timestamped_path(export_dir / "all_contacting_pairs.csv")

    stats_df.to_csv(summary_csv_path, index=False)
    df_pairs.to_csv(pairs_csv_path, index=False)

    print("\n" + "=" * 90)
    print("THRESHOLD SWEEP DISTRIBUTION SUMMARY")
    print("=" * 90)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)
    print(stats_df.to_string(index=False))
    print("=" * 90)
    print(f"Summary table exported to: {summary_csv_path}")
    print(f"Raw contact records exported to: {pairs_csv_path}")

else:
    print("\nNo contact pairs detected across the evaluated thresholds.")


    
t1 = time.time()
print(f"{t1-t0} s total execution time")
