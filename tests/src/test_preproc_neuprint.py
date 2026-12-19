import sys
from pathlib import Path

import pandas as pd
import pytest

SOURCE_DIR = Path(__file__).resolve().parents[2] / "src"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from preprocessing import neuprint_io as preproc


class _FakeClient:
    def __init__(self, result: pd.DataFrame) -> None:
        self.result = result
        self.query: str | None = None

    def fetch_custom(self, query: str) -> pd.DataFrame:
        self.query = query
        return self.result


def test_fetch_body_ids_by_type_returns_sorted_distinct_ids_and_escapes_type():
    client = _FakeClient(pd.DataFrame({"bodyId": [12, 5, 12, None]}))

    body_ids = preproc.fetch_body_ids_by_type(client, "O'Brien")

    assert body_ids == [5, 12]
    assert client.query is not None
    assert "WHERE n.type = 'O\\'Brien'" in client.query


@pytest.mark.parametrize("neuron_type", ["", "  ", None])
def test_fetch_body_ids_by_type_rejects_empty_or_non_string_type(neuron_type):
    client = _FakeClient(pd.DataFrame({"bodyId": [1]}))

    with pytest.raises(ValueError, match="non-empty string"):
        preproc.fetch_body_ids_by_type(client, neuron_type)


def test_fetch_body_ids_by_type_raises_when_query_returns_no_ids():
    client = _FakeClient(pd.DataFrame({"bodyId": [None]}))

    with pytest.raises(ValueError, match="No body IDs found"):
        preproc.fetch_body_ids_by_type(client, "L3")


def test_get_neuprint_token_reads_and_strips_environment(monkeypatch):
    monkeypatch.setattr(preproc, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setenv("NEUPRINT_API_KEY", "  dummy-token-for-offline-test  ")

    assert preproc.get_neuprint_token() == "dummy-token-for-offline-test"


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "   ",
        "PASTE_YOUR_NEUPRINT_API_KEY_HERE",
        "PASTE YOUR NEUPRINT API KEY HERE",
    ],
)
def test_get_neuprint_token_rejects_missing_empty_and_placeholder_values(
    monkeypatch, value
):
    monkeypatch.setattr(preproc, "load_dotenv", lambda *args, **kwargs: None)
    if value is None:
        monkeypatch.delenv("NEUPRINT_API_KEY", raising=False)
    else:
        monkeypatch.setenv("NEUPRINT_API_KEY", value)

    with pytest.raises(ValueError, match=r"\.env\.example"):
        preproc.get_neuprint_token()
