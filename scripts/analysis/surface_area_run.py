import gc
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from os import getcwd
from pathlib import Path

import navis
import pandas as pd
import plotly.graph_objects as go
	
SCRIPT_DIR = Path(__file__).resolve().parent
PROJ_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "scripts" else SCRIPT_DIR
#print(PROJ_ROOT)
SRC_DIR = PROJ_ROOT / "src"
for p in (PROJ_ROOT, SRC_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

TOKEN_PATH = PROJ_ROOT / "token.txt" # path to file containing neuprint token 
RESULTS_PATH = PROJ_ROOT / "data/results/surface_area_runs" # path to directory that should store results 
ROI_HULLS_PATH = PROJ_ROOT / "data/results/roi_hulls" # path to directory containing local ROI hull pickles

import src.preprocessing as preproc
from src.mainprocessing.anatomy.roi import NeuronProcessing
from src.mainprocessing.contact import neuron_comp
from src.postprocessing.reporting import export
from src.preprocessing import mesh_repair, neuprint_io


def batch_in_increments(c, neuron_type, step):
    bodyid_cypher = f"""
    MATCH (n:Neuron {{type: "{neuron_type}"}})
    RETURN n.bodyId AS bodyId
    ORDER BY bodyId
    """
    rres = c.fetch_custom(bodyid_cypher, dataset="male-cns:v1.0")
    m=len(rres)
    print(f"Got {m} body ids for type {neuron_type}")
    
    # chunk the run into 250 neuron increments (RAM memory constraint, 1 Mi1 neuron approx. ~35-40MB at lod=0
    batches = [rres.iloc[i : i + step] for i in range(0, len(rres), step)]
    return batches

_ROI_HULL_CACHE: dict[str, object] = {}


def get_roi_names(client, roi_filter=["ME", "layer"]) -> list[str]:
	"""Return ROI names matching every case-insensitive roi_filter term."""
	if roi_filter is None:
		filters = []
	elif isinstance(roi_filter, str):
		filters = [roi_filter]
	else:
		filters = [str(term) for term in roi_filter]
	filters = [term.strip().casefold() for term in filters if term.strip()]

	return sorted(
		roi
		for roi in client.all_rois
		if not filters or all(term in roi.casefold() for term in filters)
	)


def mesh_topology(mesh: navis.core.MeshNeuron) -> dict[str, object]:
	"""Return vertex/face/component/watertight summary for a mesh."""
	triangle_mesh = mesh.trimesh
	components = triangle_mesh.split(only_watertight=False)
	return {
		"vertices": len(mesh.vertices),
		"faces": len(mesh.faces),
		"components": len(components),
		"watertight": bool(triangle_mesh.is_watertight),
	}


def mesh_surface_area_nm2(mesh: navis.core.MeshNeuron, base_res: float) -> float:
	"""Return mesh surface area converted from native units squared to nm2."""
	return float(mesh.trimesh.area) * (base_res ** 2)


def comparison_fields(
	nonfixed_mesh: navis.core.MeshNeuron,
	fixed_mesh: navis.core.MeshNeuron,
	nonfixed_area_nm2: float,
	fixed_area_nm2: float,
) -> dict[str, object]:
	"""Build the fixed vs. non-fixed comparison columns used in the notebook."""
	nonfixed_topology = mesh_topology(nonfixed_mesh)
	fixed_topology = mesh_topology(fixed_mesh)
	area_delta = fixed_area_nm2 - nonfixed_area_nm2
	return {
		"area_nonfixed_nm2": nonfixed_area_nm2,
		"area_fixed_nm2": fixed_area_nm2,
		"area_delta_nm2": area_delta,
		"area_delta_percent": 100 * area_delta / nonfixed_area_nm2 if nonfixed_area_nm2 else float("nan"),
		"vertices_nonfixed": nonfixed_topology["vertices"],
		"vertices_fixed": fixed_topology["vertices"],
		"vertex_delta": fixed_topology["vertices"] - nonfixed_topology["vertices"],
		"faces_nonfixed": nonfixed_topology["faces"],
		"faces_fixed": fixed_topology["faces"],
		"face_delta": fixed_topology["faces"] - nonfixed_topology["faces"],
		"components_nonfixed": nonfixed_topology["components"],
		"components_fixed": fixed_topology["components"],
		"watertight_nonfixed": nonfixed_topology["watertight"],
		"watertight_fixed": fixed_topology["watertight"],
	}


def main(neuprintClass, neuron_type, base_res, roi_filter, step, analysis_type, flags_var={"fill_holes": True, "remove_fragments": 5, "inplace": True}):
	# Batch run into increments by fetching all meshes of neuron type in increments proportional to step
	batches = batch_in_increments(neuprintClass, neuron_type, step)
	all_rows: list[dict[str, object]] = []

	roi_names = get_roi_names(neuprintClass, roi_filter=roi_filter)
	if not roi_names:
		raise ValueError("No ROIs found matching the roi_filter")

	processing_class = NeuronProcessing(base_res=base_res, client=neuprintClass)
	roi_hulls = {}
	for roi_name in roi_names:
		if roi_name not in _ROI_HULL_CACHE:
			roi_hull_path = ROI_HULLS_PATH / f"{roi_name}.pkl"
			_ROI_HULL_CACHE[roi_name] = processing_class.load_roi_hull(roi_hull_path)
		roi_hulls[roi_name] = _ROI_HULL_CACHE[roi_name]
	print(f"Prepared {len(roi_hulls)} ROI hulls")

	with ThreadPoolExecutor(max_workers=4) as pool:
		for i, batch in enumerate(batches):
			print(f"Starting batch {i} at {datetime.now().strftime('%Y-%m-%d_%Hh-%Mmin-%Ssec')}")
			body_ids = batch["bodyId"].tolist()

			# Build mesh dictionary mapping body id to MeshNeuron object (highest level of detail)
			body_id_mesh_dict: dict[int, navis.core.MeshNeuron] = preproc.get_mesh_dict(
				neuprintClass, body_ids, lod=0
			)
			print(f"Constructed mesh map in batch {i}")
			# Heal meshes, keeping pre-fix snapshots for fixed vs. non-fixed comparison
			original_meshes, fixed_meshes = preproc.navis_fix_mesh_dict(
				body_id_mesh_dict, flags=flags_var, return_originals=True, parallel=True
			)
			print(f"Constructed fixed mesh map in batch {i}")

			# Initialize worker classes and compute results for current batch
			original_comp = neuron_comp.NeuronComp(neurons=original_meshes, base_res=base_res)
			fixed_comp = neuron_comp.NeuronComp(neurons=fixed_meshes, base_res=base_res)

			def _process_pair(pair: tuple[int, str | None]) -> dict[str, object]:
				bid, roi_name = pair
				if roi_name is None:
					nonfixed_mesh = original_meshes[bid]
					fixed_mesh = fixed_meshes[bid]
					nonfixed_area = original_comp.get_mesh_surface_area_nm2(body_id=bid)
					fixed_area = fixed_comp.get_mesh_surface_area_nm2(body_id=bid)
				else:
					nonfixed_mesh = processing_class.clip_neuron_to_roi(
						original_meshes[bid], roi_hulls[roi_name]
					)
					fixed_mesh = processing_class.clip_neuron_to_roi(
						fixed_meshes[bid], roi_hulls[roi_name]
					)
					nonfixed_area = mesh_surface_area_nm2(nonfixed_mesh, base_res)
					fixed_area = mesh_surface_area_nm2(fixed_mesh, base_res)

				return {
					"bodyId": bid,
					"neuron_type": neuron_type,
					"roi": roi_name,
					**comparison_fields(
						nonfixed_mesh, fixed_mesh, nonfixed_area, fixed_area
					),
				}

			pairs = [(bid, roi_name) for bid in body_ids for roi_name in [None, *roi_names]]
			batch_rows = list(pool.map(_process_pair, pairs))

			all_rows.extend(batch_rows)
			print(f"Computed {len(batch_rows)} results in batch {i}")

			# Free batch objects explicitly to prevent memory buildup
			del body_id_mesh_dict, original_meshes, fixed_meshes, original_comp, fixed_comp, batch_rows, pairs
			gc.collect()

	meta = export.add_metadata(
		{"units": "nm2", "analysis_type": analysis_type, "dataset": "male-cns:v1.0", "source": "fly_contactome", "fetching_batch_step": step, "neuron_type": neuron_type, "mesh_healing_flags": flags_var, "base_res": base_res, "rois_analyzed": roi_names, "roi_filter": roi_filter},
	)

	return export.export_to_csv(
		all_rows,
		export_dir=RESULTS_PATH,
		filename=f"surface-area_fixed-nonfixed_meshes_{neuron_type}.csv",
		metadata=meta,
	)

if __name__== "__main__":
    c = preproc.get_neuprint_client(tok_path=str(TOKEN_PATH))
    flags_var={"fill_holes": True, "remove_fragments": 5, "inplace": True}
    # types_to_analyze = [
    #     "Mi2", "Mi4", "Mi9", "Mi10", "Mi13", "Mi14",
    #     "Mi15", "Mi16", "Mi17", "Mi18", "Mi19", "Mi20",
    # ]
    types_to_analyze = [
		"Mi4", "Mi9"
	]
    roi_filter = ["ME", "layer"]
    analysis_type = "surface area comparison on nonfixed vs fixed neuron meshes clipped to no roi and to multiple rois per neuron"
    for t in types_to_analyze:
        print(main(neuprintClass=c, neuron_type=t, base_res=8, roi_filter=roi_filter, step=5, analysis_type=analysis_type, flags_var=flags_var))
