"""Daily near-overpass wind at each hub (ERA5-Land hourly, GEE: ECMWF/ERA5_LAND/HOURLY).

Sampled at 11:00 UTC (S5P overpass ~13:30 local = 10:30-11:30 UTC in Finland/Sweden summer).
Variables: u_component_of_wind_10m, v_component_of_wind_10m (m/s) at the hub point
(ERA5-Land native ~0.1 deg / 11132 m). Derived: speed and direction the wind blows FROM.
Note: Ialongo et al. (2014) used mean winds below 950 hPa; 10 m wind is a simpler proxy and
is labelled as such.

Output: <run-dir>/aux/era5_hub_wind/hub_wind_daily.parquet
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_panel_extended import HUBS  # noqa: E402
from data_sources.gee_grid_utils import initialize_earth_engine  # noqa: E402
from utils.ee_timeout import safe_ee_call  # noqa: E402

COLL = "ECMWF/ERA5_LAND/HOURLY"
BANDS = ["u_component_of_wind_10m", "v_component_of_wind_10m"]
LOG = logging.getLogger("era5_hub_wind")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    import ee

    initialize_earth_engine(ee)
    rows = []
    for hub, (lat, lon) in HUBS.items():
        pt = ee.Geometry.Point([lon, lat])
        for y in range(2021, 2026):
            for half in ((1, 7), (7, 13)):
                d0 = f"{y}-{half[0]:02d}-01"
                d1 = f"{y + (half[1] == 13)}-{(half[1] - 1) % 12 + 1:02d}-01"
                ic = (
                    ee.ImageCollection(COLL)
                    .filterDate(d0, d1)
                    .filter(ee.Filter.calendarRange(11, 11, "hour"))
                    .select(BANDS)
                )
                info = safe_ee_call(
                    lambda: ic.getRegion(pt, 11132).getInfo(), timeout_seconds=300, max_retries=3,
                    logger=LOG, context=f"{hub} {d0}",
                )
                if not info or len(info) < 2:
                    LOG.warning("no data %s %s", hub, d0)
                    continue
                df = pd.DataFrame(info[1:], columns=info[0])
                df["hub"] = hub
                rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    out["time_utc"] = pd.to_datetime(out["time"], unit="ms", utc=True)
    out["date"] = out.time_utc.dt.date
    out = out.rename(columns={"u_component_of_wind_10m": "u10", "v_component_of_wind_10m": "v10"})
    out["wind_speed_10m"] = np.hypot(out.u10, out.v10)
    out["wind_from_deg"] = (np.degrees(np.arctan2(-out.u10, -out.v10)) + 360) % 360
    out = out[["hub", "date", "time_utc", "u10", "v10", "wind_speed_10m", "wind_from_deg"]]
    od = a.run_dir / "aux" / "era5_hub_wind"
    od.mkdir(parents=True, exist_ok=True)
    out.to_parquet(od / "hub_wind_daily.parquet", index=False)
    print(out.groupby("hub").agg(n=("date", "size"), first=("date", "min"), last=("date", "max"),
                                 nan_u=("u10", lambda s: int(s.isna().sum()))))


if __name__ == "__main__":
    main()
