import os
from pathlib import Path

import navis
from dotenv import load_dotenv
from navis import NeuronList
from navis.interfaces.neuprint import Client, fetch_mesh_neuron

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_DATASET = "male-cns:v1.0"
_DEFAULT_SERVER = "https://neuprint.janelia.org"
_PLACEHOLDER_TOKENS = {
    "paste your token here",
    "paste your neuprint api key here",
}


def get_neuprint_token() -> str:
    """Load and validate the neuPrint token from the repository environment."""
    load_dotenv(_REPOSITORY_ROOT / ".env")
    token = os.getenv("NEUPRINT_API_KEY")
    normalized_token = token.strip() if token else ""
    placeholder_token = normalized_token.casefold().replace("_", " ")
    if not normalized_token or placeholder_token in _PLACEHOLDER_TOKENS:
        raise ValueError(
            "NEUPRINT_API_KEY is missing, empty, or still set to a placeholder. "
            "Copy .env.example to .env in the repository root and set "
            "NEUPRINT_API_KEY to your neuPrint API token."
        )
    return normalized_token


def get_neuprint_client(
    ds: str = _DEFAULT_DATASET,
    *,
    server: str = _DEFAULT_SERVER,
) -> Client:
    """Create a neuPrint client using NEUPRINT_API_KEY from .env or the environment.

    The repository-root .env is loaded regardless of the current working directory.
    """
    token = get_neuprint_token()
    return Client(server, dataset=ds, token=token)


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
