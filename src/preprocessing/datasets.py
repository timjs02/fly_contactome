import json
from pathlib import Path

import pandas as pd
from navis.interfaces.neuprint import Client


def fetch_medulla_column_pins(client: Client) -> pd.DataFrame:
    """Fetch Medulla ColumnPins across both hemispheres and derive roi & hemi."""
    query_dfpins = """
    MATCH (p:ColumnPin)
    WHERE p.`ME(R)` OR p.`ME(L)`
    RETURN
        p.olHex1 AS hex1,
        p.olHex2 AS hex2,
        CASE WHEN p.`ME(R)` THEN 'ME(R)' ELSE 'ME(L)' END AS roi,
        CASE WHEN p.`ME(R)` THEN 'R' ELSE 'L' END AS hemi,
        p.type AS type,
        p.location.x AS x,
        p.location.y AS y,
        p.location.z AS z,
        p.depth AS depth
    """
    df_pins = client.fetch_custom(query_dfpins)
    df_pins["hex1"] = df_pins["hex1"].astype(int)
    df_pins["hex2"] = df_pins["hex2"].astype(int)
    df_pins["hemi"] = df_pins["hemi"].astype(str)
    return df_pins


def load_dataset(
    path: str | Path,
    rename_map_path: str | Path | None = None,
    nan_check_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Load a tabular dataset, optionally renaming columns using a JSON mapping.

    Feather files are read with :func:`pandas.read_feather`, Parquet files
    (``.parquet`` or ``.pq``) with :func:`pandas.read_parquet`, and CSV, TSV,
    and text files with :func:`pandas.read_csv`. ``.txt`` files use automatic
    separator detection, while any other suffix is also passed to
    :func:`pandas.read_csv` with its default comma separator. Without
    ``rename_map_path``, column names are left unchanged. When provided, the
    JSON file must contain an object mapping existing column names to their
    desired names, for example ``{"body_id": "bodyId", "cell": "cell_type"}``.

    Args:
        path: Path to the tabular dataset.
        rename_map_path: Optional path to a JSON object mapping source column
            names to destination names.
        nan_check_columns: Optional list of column names used to filter rows;
            rows with a NaN value in any listed column are removed. Each column
            must be a string and exist after any rename mapping is applied.

    Returns:
        A DataFrame containing the loaded data after optional renaming and
        cleanup. When a ``bodyId`` column exists, non-numeric values are
        dropped and the remaining values are converted to integers. Rows with
        missing values in ``nan_check_columns`` are also dropped when that
        argument is given. The returned index is reset to be consecutive.

    Raises:
        FileNotFoundError: If the dataset or rename-map file does not exist.
        ValueError: If the rename map is not a JSON object of string names, a
            requested NaN-check column is missing, or the rename map is invalid
            JSON.
        TypeError: If ``nan_check_columns`` contains non-string entries.
    """
    # Resolve and validate the input path before selecting a reader.
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {data_path}")

    # Use the reader that matches the file format; infer separators for .txt.
    suffix = data_path.suffix.lower()
    if suffix == ".feather":
        df = pd.read_feather(data_path)
    elif suffix in {".parquet", ".pq"}:
        df = pd.read_parquet(data_path)
    elif suffix in {".csv", ".tsv", ".txt"}:
        sep = "," if suffix == ".csv" else ("\t" if suffix == ".tsv" else None)
        df = pd.read_csv(data_path, sep=sep, engine="python" if sep is None else "c")
    else:
        df = pd.read_csv(data_path)

    # Work on a copy so subsequent normalization does not affect shared data.
    df = df.copy()

    # Apply an optional JSON mapping from source names to destination names.
    if rename_map_path is not None:
        rename_path = Path(rename_map_path)
        if not rename_path.exists():
            raise FileNotFoundError(f"Column rename map not found: {rename_path}")
        with rename_path.open("r", encoding="utf-8") as handle:
            rename_map = json.load(handle)
        if not isinstance(rename_map, dict) or not all(
            isinstance(source, str) and isinstance(target, str)
            for source, target in rename_map.items()
        ):
            raise ValueError(
                "Column rename JSON must be an object of string column names"
            )
        df = df.rename(columns=rename_map)

    # Convert neuron IDs to integers and discard values that cannot be parsed.
    if "bodyId" in df.columns:
        df["bodyId"] = pd.to_numeric(df["bodyId"], errors="coerce")
        df = df.dropna(subset=["bodyId"])
        df["bodyId"] = df["bodyId"].astype(int)

    # Normalize coordinates and retain only rows with all three valid values.
    # coordinate_columns = ["x", "y", "z"]
    # if all(column in df.columns for column in coordinate_columns):
    #     for column in coordinate_columns:
    #         df[column] = pd.to_numeric(df[column], errors="coerce")
    #     df = df.dropna(subset=coordinate_columns)

    # Optionally remove rows missing values in caller-selected columns.
    if nan_check_columns is not None:
        if not all(isinstance(column, str) for column in nan_check_columns):
            raise TypeError("nan_check_columns must contain only column-name strings")
        missing_columns = [
            column for column in nan_check_columns if column not in df.columns
        ]
        if missing_columns:
            raise ValueError(
                f"NaN check columns not found in dataset: {missing_columns}"
            )
        if nan_check_columns:
            df = df.dropna(subset=nan_check_columns)

    # Return a clean, consecutive index after any rows were removed.
    return df.reset_index(drop=True)
