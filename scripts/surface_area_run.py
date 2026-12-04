from pathlib import Path
from os import getcwd
import navis
import plotly.graph_objects as go
import sys
from pathlib import Path
import sys
import navis
import plotly.graph_objects as go
from datetime import datetime

SCRIPT_DIR = Path(__file__).resolve().parent
PROJ_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "scripts" else SCRIPT_DIR
#print(PROJ_ROOT)
SRC_DIR = PROJ_ROOT / "src"
for p in (PROJ_ROOT, SRC_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

TOKEN_PATH = PROJ_ROOT / "token.txt" # path to file containing neuprint token 
RESULTS_PATH = PROJ_ROOT / "data/results" # path to directory that should store results 

import mainproc
import preproc
import postproc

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

def add_metadata(results: dict) -> dict:
    return {
        "meta": {
            "unit": "nm2",
        },
        "data": results,
    }

def main(neuprintClass, neuron_type, step):
    # Batch run into increments
    batches = batch_in_increments(neuprintClass, neuron_type, step)
    results = {}
    for i, batch in enumerate(batches):
        print(f"Starting batch {i} at {datetime.now().strftime("%Y-%m-%d_%Hh-%Mmin-%Ssec")}")
        body_ids = batch["bodyId"].tolist()

        # Build mesh dictionary mapping body id to MeshNeuron object (highest level of detail)
        body_id_mesh_dict: dict[int, navis.MeshNeuron] = preproc.get_mesh_dict(
            neuprintClass, body_ids, lod=0
        )
        print(f"Constructed mesh map in batch {i}")
        
        # Initialize worker class and compute results for current batch
        worker_class = mainproc.NeuronComp(body_id_mesh_dict)
        batch_results = {
            bid: worker_class.get_mesh_surface_area_nm2(body_id=bid)
            for bid in body_ids
        }
        results.update(batch_results)
        print(f"Surface results in batch {i}:\n{batch_results}")

    # Export all results with metadata to timestamped csv file in RESULTS_PATH
    final_form = add_metadata(results)
    output_path = postproc.export_to_csv(final_form, export_dir=RESULTS_PATH, filename=f"surface-area_{neuron_type}")
    return output_path
    
if __name__== "__main__":
    
    c = preproc.get_neuprint_client(tok_path=str(TOKEN_PATH))
    
    r = main(neuprintClass=c, neuron_type="Mi1", step=250)
    print(r)