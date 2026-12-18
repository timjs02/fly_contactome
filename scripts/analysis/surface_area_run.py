import sys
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

def main(neuprintClass, neuron_type, step):
	# Batch run into increments by fetching all meshes of neuron type in increments proportional to step
	batches = batch_in_increments(neuprintClass, neuron_type, step)
	all_rows: list[dict[str, object]] = []

	flags_var = {"fill_holes": True, "remove_fragments": 5, "inplace": True}

	for i, batch in enumerate(batches):
		print(f"Starting batch {i} at {datetime.now().strftime('%Y-%m-%d_%Hh-%Mmin-%Ssec')}")
		body_ids = batch["bodyId"].tolist()

		# Build mesh dictionary mapping body id to MeshNeuron object (highest level of detail)
		body_id_mesh_dict: dict[int, navis.core.MeshNeuron] = neuprint_io.get_mesh_dict(
			neuprintClass, body_ids, lod=0
		)

		# Heal meshes and compare results to original meshes to ensure no significant changes in surface area
		body_id_mesh_dict = mesh_repair.navis_fix_mesh_dict(body_id_mesh_dict, flags=flags_var)

		print(f"Constructed mesh map in batch {i}")

		# Initialize worker class and compute results for current batch
		worker_class = neuron_comp.NeuronComp(body_id_mesh_dict)
		batch_rows = [
			{
				"bodyId": bid,
				"surface_area_nm2": worker_class.get_mesh_surface_area_nm2(body_id=bid),
				"neuron_type": neuron_type,
			}
			for bid in body_ids
		]
		all_rows.extend(batch_rows)
		print(f"Computed {len(batch_rows)} results in batch {i}")

	meta = export.add_metadata(
		unit="nm2",
		other_meta={"dataset": "male-cns:v1.0", "source": "fly_contactome", "fetching_batch_step": step, "neuron_type": neuron_type, "mesh_healing_flags": flags_var},
	)

	return export.export_to_csv(
		all_rows,
		export_dir=RESULTS_PATH,
		filename=f"surface-area_healed-meshes_{neuron_type}.csv",
		metadata=meta,
	)

if __name__== "__main__":
    c = neuprint_io.get_neuprint_client(tok_path=str(TOKEN_PATH))
    r0 = main(neuprintClass=c, neuron_type="Mi1", step=5)
    r = main(neuprintClass=c, neuron_type="Mi4", step=5)
    r1 = main(neuprintClass=c, neuron_type="Mi9", step=5)
