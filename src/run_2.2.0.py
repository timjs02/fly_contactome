import __main__
from unittest import result
from itertools import product, combinations
from concurrent.futures import ThreadPoolExecutor, as_completed
from scipy.spatial import KDTree
from pathlib import Path
import time, os
import pandas as pd, numpy as np

from my_methods import NeuronComp
import postproc

def main(meshdir1: Path, meshdir2: Path, threshold_candidates_nm, voxel_sizes_nm) -> int:
    nc = NeuronComp(meshdir1=meshdir1, meshdir2=meshdir2)
    #print(nc.meshpaths1)
    if meshdir1 and not meshdir2:
        all_pairs = list(combinations(sorted(nc.meshpaths1.keys()), 2))
    elif meshdir2 and not meshdir1:
        all_pairs = list(combinations(sorted(nc.meshpaths2.keys()), 2))
    elif meshdir1 and meshdir2:
        all_pairs = list(product(nc.meshpaths1.keys(), nc.meshpaths2.keys()))
    else:
        print("no mesh dir given!")
        return 1

    all_contact_records: list[dict] = []
    
    print(f"\nTotal potential pairwise combinations: {len(all_pairs):,}")

    for thresh_nm in threshold_candidates_nm:
        for vox_nm in voxel_sizes_nm:
            threshold_native = nc.get_native_units(thresh_nm)

            # Pre-filter candidate pairs on the main thread (avoids 1.5M dead Future objects)
            candidate_pairs = [
                (id_a, id_b)
                for id_a, id_b in all_pairs
                if nc.boxes_overlap(id_a, id_b, threshold_native)
            ]
            print(
                f"\n[Threshold: {thresh_nm} nm] "
                f"\n[Voxel size: {vox_nm} nm] "
                f"AABB pruned {len(all_pairs) - len(candidate_pairs):,} pairs. "
                f"Querying {len(candidate_pairs):,} candidates across threads..."
            )

            contact_count = 0
            with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
                futures = [
                    pool.submit(
                        nc.compare_pair_in_memory,
                        id_a,
                        id_b,
                        threshold_native=threshold_native,
                        voxel_size_nm=vox_nm,
                    )
                    for id_a, id_b in candidate_pairs
                ]

                # process futures outputs and add as readable info to contact records
                for future in as_completed(futures):
                    body_a, body_b, voxel_score, max_contact_area = future.result()
                    if voxel_score > 0 or max_contact_area>0:
                        contact_count += 1
                        all_contact_records.append(
                            {
                                "voxel_size_nm": vox_nm,
                                "threshold_nm": thresh_nm,
                                "body_id_a": body_a,
                                "body_id_b": body_b,
                                "score": voxel_score,
                                "max_contact_area": max_contact_area
                            }
                        )

            print(f"  -> Found {contact_count:,} contacting pairs.")

    if meshdir1 and meshdir2:
        export_dir = meshdir1.parent / "exports" / f"{meshdir1.stem + meshdir2.stem}"
        export_dir.mkdir(parents=True, exist_ok=True)
        postproc.comparison_report(export_dir, all_contact_records)
        return 0

    elif meshdir1:
        export_dir = meshdir1.parent / "exports" / meshdir1.stem
        export_dir.mkdir(parents=True, exist_ok=True)
        postproc.comparison_report(export_dir, all_contact_records)
        return 0
        
    elif meshdir2:
        export_dir = meshdir2.parent / "exports" / meshdir2.stem
        export_dir.mkdir(parents=True, exist_ok=True)
        postproc.comparison_report(export_dir, all_contact_records)
        return 0
    
    else:
        return 1

if __name__ == "__main__":
    t0 = time.time()
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    meshdir1 = PROJECT_ROOT / "data" / "meshes" / "Dm4_meshes"
    meshdir2 = PROJECT_ROOT / "data" / "meshes" / "L3_meshes"
    
    threshold_candidates = [25.0, 50.0, 75.0, 100.0]  # in nm
    voxel_sizes_nm = [200.0, 400.0]

    main(meshdir1, meshdir2, threshold_candidates, voxel_sizes_nm)

    t1 = time.time()
    print(f"{t1-t0} s total execution time")
