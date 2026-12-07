"""Build an extended 0.1 deg grid that covers at least 120 km around every hub.

Why: the 2021-2025 study AOI (17.5-23.0 E, 58.7-61.0 N) truncates Stockholm's surroundings
32 km to the west and Turku's 43 km to the east. A port-vs-city comparison needs full rings
(e.g. 60-120 km background rings, Cunha 2026; Ialongo et al. 2014 e-folding ~52 km).

Grid ids follow the existing scheme g0.100_r{floor((lat+90)/0.1)}_c{floor((lon+180)/0.1)},
so cells shared with the 504-cell grid have identical ids. Weeks are the same Sunday-anchored
7-day windows as scripts/ingest_2021_2025/build_panel.py.

Writes only into the run directory given on the command line.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OLD_GRID = ROOT / "data/runs/ingest_2021_2025_20261203/inputs/grid_cells.csv"
HUBS = {
    "Stockholm": (59.3293, 18.0686),
    "Turku": (60.435, 22.225),
    "Naantali": (60.467, 22.033),
    "Mariehamn": (60.097, 19.934),
}
RADIUS_KM = 120.0
YEARS = range(2021, 2026)
ANCHOR = pd.Timestamp("2023-01-01", tz="UTC")


def hav_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    a = p.parse_args()
    out = a.run_dir / "inputs"
    out.mkdir(parents=True, exist_ok=True)

    # Box that contains RADIUS_KM around every hub (+ one cell margin).
    lat_pad = RADIUS_KM / 111.0
    lats = [h[0] for h in HUBS.values()]
    lons = [h[1] for h in HUBS.values()]
    lat_min, lat_max = min(lats) - lat_pad, max(lats) + lat_pad
    lon_min = min(lo - RADIUS_KM / (111.32 * np.cos(np.radians(la))) for la, lo in HUBS.values())
    lon_max = max(lo + RADIUS_KM / (111.32 * np.cos(np.radians(la))) for la, lo in HUBS.values())
    r0, r1 = int(np.floor((lat_min + 90) / 0.1)) - 1, int(np.floor((lat_max + 90) / 0.1)) + 1
    c0, c1 = int(np.floor((lon_min + 180) / 0.1)) - 1, int(np.floor((lon_max + 180) / 0.1)) + 1

    rows = []
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            rows.append(
                {
                    "grid_cell_id": f"g0.100_r{r}_c{c}",
                    "grid_centroid_lat": round(r * 0.1 - 90 + 0.05, 6),
                    "grid_centroid_lon": round(c * 0.1 - 180 + 0.05, 6),
                }
            )
    g = pd.DataFrame(rows)
    for h, (la, lo) in HUBS.items():
        g[f"dist_{h}_km"] = hav_km(g.grid_centroid_lat.values, g.grid_centroid_lon.values, la, lo)
    dcols = [f"dist_{h}_km" for h in HUBS]
    g["nearest_hub"] = g[dcols].idxmin(axis=1).str.replace("dist_", "").str.replace("_km", "")
    g["dist_nearest_hub_km"] = g[dcols].min(axis=1)
    old = pd.read_csv(OLD_GRID)
    # Old ids were built from float centroids; verify they map onto this scheme.
    old_ids = set(old.grid_cell_id)
    g["in_504_grid"] = g.grid_cell_id.isin(old_ids)
    missing = old_ids - set(g.grid_cell_id)
    g = g.sort_values("grid_cell_id").reset_index(drop=True)
    g.to_csv(out / "grid_cells.csv", index=False)

    first = ANCHOR - pd.Timedelta(weeks=104)
    weeks = pd.date_range(first, pd.Timestamp("2025-12-31", tz="UTC"), freq="7D")
    summary = {
        "n_cells": int(len(g)),
        "n_in_504_grid": int(g.in_504_grid.sum()),
        "old_ids_not_in_new_grid": len(missing),
        "bbox_centroids": {
            "lat_min": float(g.grid_centroid_lat.min()),
            "lat_max": float(g.grid_centroid_lat.max()),
            "lon_min": float(g.grid_centroid_lon.min()),
            "lon_max": float(g.grid_centroid_lon.max()),
        },
        "radius_km": RADIUS_KM,
        "hubs": HUBS,
        "cells_within_radius": {h: int((g[f"dist_{h}_km"] <= RADIUS_KM).sum()) for h in HUBS},
        "years": {},
    }
    for y in YEARS:
        wy = weeks[weeks.year == y]
        panel = g[["grid_cell_id", "grid_centroid_lat", "grid_centroid_lon"]].merge(
            pd.DataFrame({"week_start_utc": wy}), how="cross"
        )
        panel.to_parquet(out / f"panel_{y}.parquet", index=False)
        summary["years"][y] = {"n_weeks": int(len(wy)), "rows": int(len(panel))}
    (out / "panel_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
