import os
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pandas as pd

from postprocessing.reporting.export import _timestamped_path


def comparison_report(
    export_dir: Path,
    all_contact_records: list[dict],
    *,
    include_empty: bool = False,
    thresholds_nm: Sequence[float] = (),
    voxel_sizes_nm: Sequence[float] = (),
) -> list[Path]:
    # Each row in the contact record list represents one pair/voxel combination that
    # was deemed relevant by the geometry sweep. The export stage then summarizes
    # those rows into a deterministic CSV set and a report that is easier to inspect.
    """Export contact-pair records and descriptive statistics as CSV files.

    Pair areas are the minimum of the two neurons' vertex-span estimates.
    Empty results produce no files by default, preserving the existing
    behavior. Set ``include_empty`` to also write zero-contact summary rows
    and an empty contact-pair CSV for the supplied sweep settings.
    """
    export_dir = Path(export_dir)
    if not all_contact_records:
        if not include_empty:
            print("\nNo contact pairs detected across the evaluated thresholds.")
            return []

        column_order = [
            "threshold_nm",
            "voxel_size_nm",
            "contacting_pairs",
            "total_pair_min_area_nm2",
            "mean_pair_min_area_nm2",
            "std_pair_min_area_nm2",
            "median_pair_min_area_nm2",
            "iqr_pair_min_area_nm2",
            "min_pair_min_area_nm2",
            "q25_pair_min_area_nm2",
            "q75_pair_min_area_nm2",
            "max_pair_min_area_nm2",
            "total_score_sum",
            "mean_score",
            "std_score",
            "median_score",
            "iqr_score",
            "min_score",
            "q25_score",
            "q75_score",
            "max_score",
        ]
        summary_rows = []
        for threshold_nm in thresholds_nm:
            for voxel_size_nm in voxel_sizes_nm:
                # Keep every requested configuration visible even when no pair scored.
                row: dict[str, Any] = {column: float("nan") for column in column_order}
                row.update(
                    {
                        "threshold_nm": threshold_nm,
                        "voxel_size_nm": voxel_size_nm,
                        "contacting_pairs": 0,
                        "total_pair_min_area_nm2": 0.0,
                        "total_score_sum": 0,
                    }
                )
                summary_rows.append(row)

        summary_df = pd.DataFrame(summary_rows, columns=column_order)
        pairs_df = pd.DataFrame(
            columns=(
                "threshold_nm",
                "voxel_size_nm",
                "body_id_a",
                "body_id_b",
                "score",
                "min_contact_area",
            )
        )
        export_dir.mkdir(parents=True, exist_ok=True)
        summary_csv_path = _timestamped_path(export_dir / "threshold_sweep_summary.csv")
        pairs_csv_path = _timestamped_path(export_dir / "all_contacting_pairs.csv")
        summary_df.to_csv(summary_csv_path, index=False)
        pairs_df.to_csv(pairs_csv_path, index=False)
        print("\nNo contact pairs detected across the evaluated thresholds.")
        print(f"Empty summary table exported to: {summary_csv_path}")
        print(f"Empty contact table exported to: {pairs_csv_path}")
        return [summary_csv_path, pairs_csv_path]

    if all_contact_records:
        df_pairs = pd.DataFrame(all_contact_records)

        # 1. Compute parametric & non-parametric distribution statistics
        group_columns = ["threshold_nm", "voxel_size_nm"]
        grouped_scores = df_pairs.groupby(group_columns)["score"]
        grouped_areas = df_pairs.groupby(group_columns)["min_contact_area"]

        stats_score_df = grouped_scores.describe()
        stats_areas_df = grouped_areas.describe()

        # 2. Append additional distribution metrics (total sum and IQR)
        stats_score_df["total_score"] = grouped_scores.sum()
        stats_score_df["iqr"] = stats_score_df["75%"] - stats_score_df["25%"]

        stats_areas_df["total_area"] = grouped_areas.sum()
        stats_areas_df["iqr"] = stats_areas_df["75%"] - stats_areas_df["25%"]

        # 3. Clean up column names and index for reporting
        stats_score_df = stats_score_df.reset_index().rename(
            columns={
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
            }
        )

        stats_areas_df = stats_areas_df.drop(columns=["count"]).reset_index().rename(
            columns={
                "mean": "mean_pair_min_area_nm2",
                "std": "std_pair_min_area_nm2",
                "min": "min_pair_min_area_nm2",
                "25%": "q25_pair_min_area_nm2",
                "50%": "median_pair_min_area_nm2",
                "75%": "q75_pair_min_area_nm2",
                "max": "max_pair_min_area_nm2",
                "total_area": "total_pair_min_area_nm2",
                "iqr": "iqr_pair_min_area_nm2",
            }
        )

        # Convert integer counts before merging
        stats_score_df["contacting_pairs"] = stats_score_df["contacting_pairs"].astype(int)
        stats_score_df["total_score_sum"] = stats_score_df["total_score_sum"].astype(int)

        # Merge both summary tables into a single DataFrame
        summary_df = pd.merge(
            stats_score_df,
            stats_areas_df,
            on=group_columns,
            how="inner",
        )

        # Reorder columns logically: grouping -> sample size -> voxel scores -> surface areas
        column_order = [
            "threshold_nm",
            "voxel_size_nm",
            "contacting_pairs",
            # Per-pair minimum surface area metrics (nm²)
            "total_pair_min_area_nm2",
            "mean_pair_min_area_nm2",
            "std_pair_min_area_nm2",
            "median_pair_min_area_nm2",
            "iqr_pair_min_area_nm2",
            "min_pair_min_area_nm2",
            "q25_pair_min_area_nm2",
            "q75_pair_min_area_nm2",
            "max_pair_min_area_nm2",
            # Voxel score metrics
            "total_score_sum",
            "mean_score",
            "std_score",
            "median_score",
            "iqr_score",
            "min_score",
            "q25_score",
            "q75_score",
            "max_score"
        ]
        summary_df = summary_df[column_order]

        # 4. Export artifacts to disk
        summary_csv_path = _timestamped_path(export_dir / "threshold_sweep_summary.csv")
        pairs_csv_path = _timestamped_path(export_dir / "all_contacting_pairs.csv")

        export_dir.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(summary_csv_path, index=False)
        df_pairs.to_csv(pairs_csv_path, index=False)

        print("\n" + "=" * 110)
        print("THRESHOLD SWEEP DISTRIBUTION SUMMARY (VOXEL SCORE & PAIR MINIMUM SURFACE AREA [nm²])")
        print("=" * 110)
        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 1000)
        print(summary_df.to_string(index=False))
        print("=" * 110)
        print(f"Combined summary table exported to: {summary_csv_path}")
        print(f"Raw contact records exported to: {pairs_csv_path}")
        return [summary_csv_path, pairs_csv_path]

    else:
        print("\nNo contact pairs detected across the evaluated thresholds.")
        return []


def write_run_document(
    output_path: str | Path,
    *,
    mesh_dirs: Sequence[str | Path],
    mesh_counts: Sequence[int],
    thresholds_nm: Sequence[float],
    voxel_sizes_nm: Sequence[float],
    nm_per_native_unit: float,
    workers: int,
    total_pairs: int,
    candidate_pairs_by_threshold: Mapping[float, int],
    contact_records: int,
    started_at: datetime,
    finished_at: datetime,
    artifacts: Sequence[str | Path],
) -> Path:
    """Write a readable Markdown report for one completed mesh-comparison run.

    Artifact links are relative to the report, so the complete run directory
    can be moved without breaking its CSV links.

    Args:
        output_path: Markdown report destination.
        mesh_dirs: One input directory for self-comparison, or two for a cross-sweep.
        mesh_counts: Number of numeric-ID OBJ meshes loaded from each input.
        thresholds_nm: Distance thresholds evaluated by the run.
        voxel_sizes_nm: Voxel sizes evaluated at each distance threshold.
        nm_per_native_unit: Coordinate conversion scale used by the calculations.
        workers: Maximum number of comparison worker threads.
        total_pairs: Number of possible pairs before spatial pruning.
        candidate_pairs_by_threshold: Number of AABB-qualified pairs per threshold.
        contact_records: Number of contact records exported across the sweep.
        started_at: Localized start timestamp.
        finished_at: Localized completion timestamp.
        artifacts: Generated files to link in the report.

    Returns:
        The path to the written Markdown file.

    Raises:
        ValueError: If the input directory counts do not match or timestamps
            are out of order.
        FileNotFoundError: If an artifact path does not exist as a file.
    """
    if len(mesh_dirs) not in (1, 2) or len(mesh_dirs) != len(mesh_counts):
        raise ValueError("Provide one or two mesh directories and matching mesh counts")
    if finished_at < started_at:
        raise ValueError("finished_at must not precede started_at")

    report_path = Path(output_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    elapsed_seconds = (finished_at - started_at).total_seconds()
    mode = "within one directory" if len(mesh_dirs) == 1 else "across two directories"

    lines = [
        "# Mesh comparison run",
        "",
        f"- **Started:** {started_at.astimezone().isoformat(timespec='seconds')}",
        f"- **Duration:** {elapsed_seconds:.2f} seconds",
        f"- **Comparison mode:** {mode}",
        "",
        "## Inputs",
        "",
    ]
    for index, (mesh_dir, mesh_count) in enumerate(zip(mesh_dirs, mesh_counts), start=1):
        lines.append(
            f"- **Mesh directory {index}:** `{Path(mesh_dir)}` ({mesh_count:,} meshes)"
        )

    lines.extend(
        [
            "",
            "## Run settings",
            "",
            f"- **Thresholds:** {', '.join(f'{value:g}' for value in thresholds_nm)} nm",
            f"- **Voxel sizes:** {', '.join(f'{value:g}' for value in voxel_sizes_nm)} nm",
            f"- **Coordinate scale:** {nm_per_native_unit:g} nm per native unit",
            f"- **Workers:** {workers}",
            "",
            "## Results",
            "",
            f"- **Potential mesh pairs:** {total_pairs:,}",
            f"- **Contact records:** {contact_records:,}",
            "- **Candidate pairs queried by threshold:** "
            + ", ".join(
                f"{threshold:g} nm: {count:,}"
                for threshold, count in candidate_pairs_by_threshold.items()
            ),
        ]
    )
    if contact_records == 0:
        lines.extend(["", "No contacts were found for the configured thresholds and voxel sizes."])

    lines.extend(["", "## Generated artifacts", ""])
    if artifacts:
        report_directory = report_path.parent.resolve()
        for artifact in artifacts:
            artifact_path = Path(artifact).resolve()
            if not artifact_path.is_file():
                raise FileNotFoundError(f"Run artifact does not exist: {artifact_path}")
            # URL-escape spaces and special characters while retaining path separators.
            relative_path = os.path.relpath(artifact_path, report_directory).replace(os.sep, "/")
            lines.append(
                f"- [{artifact_path.name}]({quote(relative_path, safe='/._-')})"
            )
    else:
        lines.append("No output files were generated.")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
