import os
from pathlib import Path

import navis
from navis import NeuronList
from navis.interfaces.neuprint import Client, fetch_mesh_neuron


def get_neuprint_client(tok_path: str, ds: str = "male-cns:v1.0") -> Client:
    """Create a neuprint client for the given dataset and token file.

    Args:
        ds: Dataset name (e.g. "male-cns:v1.0").
        tok_path: Path to a text file containing the neuprint API token.

    Returns:
        An initialized :class:`navis.interfaces.neuprint.Client` instance.

    Raises:
        FileNotFoundError: If the token file does not exist.
        ValueError: If the token file is empty or contains only whitespace.
    """
    token_file = Path(tok_path)
    if not token_file.exists():
        raise FileNotFoundError(f"Neuprint token file not found: {token_file}")
    with token_file.open("r", encoding="utf-8") as handle:
        token = handle.read().strip()
    if not token:
        raise ValueError(f"Neuprint token file is empty or whitespace: {token_file}")
    return Client("https://neuprint.janelia.org", dataset=ds, token=token)


def fetch_body_ids_by_type(client: Client, neuron_type: str) -> list[int]:
    """Fetch sorted, distinct neuron body IDs for an exact neuron type."""
    if not isinstance(neuron_type, str) or not neuron_type.strip():
        raise ValueError("neuron_type must be a non-empty string")

    escaped_type = neuron_type.replace("\\", "\\\\").replace("'", "\\'")
    query = f"""
    MATCH (n:Neuron)
    WHERE n.type = '{escaped_type}'
    RETURN DISTINCT n.bodyId AS bodyId
    ORDER BY bodyId
    """
    result = client.fetch_custom(query)
    if "bodyId" not in result.columns:
        raise ValueError("neuPrint neuron-type query did not return a bodyId column")

    body_ids = sorted({int(body_id) for body_id in result["bodyId"].dropna()})
    if not body_ids:
        raise ValueError(f"No body IDs found for neuron type {neuron_type!r}")
    return body_ids


def fetch_meshes_via_neuprint(
    c: Client,
    nl: list[int],
    lod: int = 0,
    *,
    with_synapses: bool = True,
) -> NeuronList:
    """Fetch neurons via neuprint interface "online", requres pre-init neuprint client with loaded api-token and pre-selected dataset

    Args:
        c (Client): neuprint interface client object
        nl (list[int]): list of body ids to fetch
        lod: level of detail, keep default = 0 if goal is highest detail, higher lod -> less detail
        with_synapses: Whether to fetch synapses along with each mesh.
    """

    ns = fetch_mesh_neuron(
        nl,
        client=c,
        lod=lod,
        with_synapses=with_synapses,
        missing_mesh="raise",
        max_threads=os.cpu_count() or 1,
        parallel=True,
    )
    return ns


def get_mesh_dict(c: Client, body_ids: list[int], lod=0):
    """Fetch neurons via neuprint interface "online", requres pre-init neuprint client with loaded api-token and pre-selected dataset

    Args:
        c (Client): neuprint interface client object
        body_ids (list[int]): list of body ids to fetch
        lod: level of detail, keep default = 0 if goal is highest detail, higher lod -> less detail
    """
    
    """Fetch meshes for the requested IDs, preserving their input order."""
    if not body_ids:
        raise ValueError("body_ids must contain at least one ID")
    ns = fetch_meshes_via_neuprint(c, body_ids, lod=lod)
    mesh_dict = {int(n.id): navis.core.MeshNeuron(n) for n in ns.neurons}
    missing_ids = sorted(set(body_ids) - mesh_dict.keys())
    if missing_ids:
        raise ValueError(f"neuPrint returned no mesh for body IDs {missing_ids}")
    return mesh_dict
