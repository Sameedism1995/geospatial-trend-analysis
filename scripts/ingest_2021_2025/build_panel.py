"""Build the 2021-2025 extraction panels (one parquet per year) for the five-year ingestion.

Grid: cells of the archived 838-cell Stockholm-expanded panel whose centroid lies inside the
study AOI (17.5-23.0 E, 58.7-61.0 N). That panel is the one behind the Turku-Mariehamn thesis
results; the archived 315-cell panel is a subset of it.

Weeks: 7-day windows anchored on Sundays, aligned with the archived 2023 weeks
(2023-01-01 + 7k), so 2023 rows are directly comparable with the archive.

Writes only into the run directory given on the command line.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC_838 = (
    ROOT
    / "archive/AUTHORITATIVE_FINAL_RUN_20260510/run/processed/final_run_stockholm_fixed_20260505_1356/features_ml_ready.parquet"
)
SRC_315 = ROOT / "archive/AUTHORITATIVE_FINAL_RUN_20260510/run/data/modeling_dataset.parquet"
AOI = {"lon_min": 17.5, "lon_max": 23.0, "lat_min": 58.7, "lat_max": 61.0}
YEARS = range(2021, 2026)
ANCHOR = pd.Timestamp("2023-01-01", tz="UTC")  # Sunday; first archived week


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    a = p.parse_args()
    out = a.run_dir / "inputs"
    out.mkdir(parents=True, exist_ok=True)

    g = (
        pd.read_parquet(SRC_838, columns=["grid_cell_id", "grid_centroid_lat", "grid_centroid_lon"])
        .drop_duplicates("grid_cell_id")
        .reset_index(drop=True)
    )
    inside = g.grid_centroid_lat.between(AOI["lat_min"], AOI["lat_max"]) & g.grid_centroid_lon.between(
        AOI["lon_min"], AOI["lon_max"]
    )
    g = g[inside].sort_values("grid_cell_id").reset_index(drop=True)
    in315 = set(pd.read_parquet(SRC_315, columns=["grid_cell_id"]).grid_cell_id)
    g["in_archived_315_panel"] = g.grid_cell_id.isin(in315)
    g.to_csv(out / "grid_cells.csv", index=False)

    first = ANCHOR - pd.Timedelta(weeks=104)  # 2021-01-03
    weeks = pd.date_range(first, pd.Timestamp("2025-12-31", tz="UTC"), freq="7D")
    summary = {"n_cells": int(len(g)), "n_cells_in_archived_315": int(g.in_archived_315_panel.sum()), "years": {}}
    for y in YEARS:
        wy = weeks[weeks.year == y]
        panel = g[["grid_cell_id", "grid_centroid_lat", "grid_centroid_lon"]].merge(
            pd.DataFrame({"week_start_utc": wy}), how="cross"
        )
        panel.to_parquet(out / f"panel_{y}.parquet", index=False)
        summary["years"][y] = {"n_weeks": int(len(wy)), "first": str(wy.min().date()), "last": str(wy.max().date()), "rows": int(len(panel))}
    summary["aoi"] = AOI
    summary["source_grid"] = str(SRC_838.relative_to(ROOT))
    (out / "panel_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
