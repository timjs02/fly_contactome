import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SRC_DIRECTORY = REPOSITORY_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from preprocessing.neuprint_io import get_neuprint_client
import logging
import navis
import navis.interfaces.neuprint as neu
import plotly.offline

"""Example:
    client = get_neuprint_client(ds="male-cns:v1.0")

    # Get neuron annotations and neuropil innervation
    from neuprint import fetch_neurons
    neurons, syndist = fetch_neurons("DNge104")

    # Get connectivity
    from neuprint import fetch_adjacencies
    outgoing_edges, neuron_info = fetch_adjacencies("DNge104")
    incoming_edges, neuron_info2 = fetch_adjacencies(None, "DNge104")    
"""
c = get_neuprint_client(ds="male-cns:v1.0")
print(c.fetch_version())

# q = """
#     MATCH (n :Neuron {`AB(R)`: true})
#     WHERE n.pre > 10
#     RETURN n.bodyId AS bodyId, n.type as type, n.instance AS instance, n.pre AS numpre, n.post AS numpost
#     ORDER BY n.pre + n.post DESC
# """
# results = c.fetch_custom(q)

# print(f"Found {len(results)} results")
# skels = neu.fetch_skeletons(neu.NeuronCriteria(type="DNge104"))
# # fig, ax = navis.plot2d(skels, view=('z', 'x'), radius=True)
# fig = navis.plot3d(skels)

# _ = plotly.offline.plot(fig)


# dm4_neu = neu.fetch_neurons(criteria="Dm4", omit_rois=True, returned_columns="core")
# nl1 = neu.fetch_mesh_neuron(dm4_neu, parallel=True, client=c)
# fig = navis.plot3d(nl1[0], backend="plotly")
# _ = plotly.offline.plot(fig)

