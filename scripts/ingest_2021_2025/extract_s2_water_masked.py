"""Water-masked Sentinel-2 water indices, one year per call.

Identical to src/data_sources/sentinel2_water_quality.py (same collection, SCL cloud mask, scene
cloud filter, weekly mean composite, index formulas, 60 m reduce scale), except that:
  * each cell is reduced over its sea geometry (connected sea, lakes excluded, >= 100 m from land)
    instead of the full 0.2 deg box -> no land or lake pixels;
  * the scene search area is the AOI only;
  * a valid-pixel count is stored per index (n_valid_px), so thin samples can be filtered.
Output: <run-dir>/aux/sentinel2_water_masked/<year>.parquet
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from data_sources import sentinel2_water_quality as s2  # noqa: E402
from utils.ee_init import safe_initialize_ee  # noqa: E402

CHUNK = 60
BANDS = ["ndwi", "ndti", "ndci", "fai"]
LOG = logging.getLogger("s2_water_masked")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--months", default="4-9", help="analysis season, inclusive (framework change F4)")
    a = ap.parse_args()
    m_lo, m_hi = (int(x) for x in a.months.split("-"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    import ee

    safe_initialize_ee(ee)
    geoms = gpd.read_file(a.run_dir / "inputs" / "s2_sea_geoms_margin100m.gpkg")
    geoms = geoms[~geoms.geometry.is_empty]
    feats = [ee.Feature(ee.Geometry(g.__geo_interface__), {"grid_cell_id": gid}) for gid, g in zip(geoms.grid_cell_id, geoms.geometry)]
    chunks = [ee.FeatureCollection(feats[i : i + CHUNK]) for i in range(0, len(feats), CHUNK)]
    bbox = ee.Geometry.Rectangle([17.4, 58.6, 23.1, 61.1])
    weeks = [w for w in sorted(pd.read_parquet(a.run_dir / "inputs" / f"panel_{a.year}.parquet").week_start_utc.unique()) if m_lo <= pd.Timestamp(w).month <= m_hi]
    reducer = ee.Reducer.mean().combine(ee.Reducer.median(), sharedInputs=True).combine(ee.Reducer.count(), sharedInputs=True)

    rows = []
    t0 = time.time()
    for i, wk in enumerate(weeks, 1):
        wk = pd.Timestamp(wk)
        s, e = ee.Date(wk.isoformat()), ee.Date((wk + pd.Timedelta(days=7)).isoformat())
        ic = s2._build_weekly_collection(ee, bbox, s, e)
        n = ic.size().getInfo()
        if n == 0:
            LOG.info("week %d/%d %s scenes=0", i, len(weeks), wk.date())
            continue
        comp = ic.map(lambda img: s2._mask_and_scale(ee, img)).mean().select(BANDS)
        for ch in chunks:
            for attempt in range(4):
                try:
                    info = comp.reduceRegions(collection=ch, reducer=reducer, scale=s2.REDUCE_SCALE_M, tileScale=4).getInfo()
                    break
                except Exception as ex:  # noqa: BLE001
                    LOG.warning("retry %d week %s: %s", attempt + 1, wk.date(), str(ex)[:200])
                    time.sleep(10 * (attempt + 1))
            else:
                info = {"features": []}
                LOG.error("FAILED chunk week %s", wk.date())
            for f in info["features"]:
                p = f["properties"]
                r = {"grid_cell_id": p["grid_cell_id"], "week_start_utc": wk, "n_scenes": n}
                for b in BANDS:
                    r[f"{b}_mean"] = p.get(f"{b}_mean")
                    r[f"{b}_median"] = p.get(f"{b}_median")
                    r[f"{b}_n_valid_px"] = p.get(f"{b}_count")
                rows.append(r)
        LOG.info("week %d/%d %s scenes=%d elapsed=%.0fs", i, len(weeks), wk.date(), n, time.time() - t0)

    df = pd.DataFrame(rows)
    df["week_start_utc"] = pd.to_datetime(df.week_start_utc, utc=True)
    od = a.run_dir / "aux" / "sentinel2_water_masked"
    od.mkdir(parents=True, exist_ok=True)
    df.to_parquet(od / f"{a.year}.parquet", index=False)
    meta = {"year": a.year, "rows": len(df), "cells_with_sea": len(geoms), "weeks": len(weeks), "months": a.months,
            "valid_ndti_share": float(df.ndti_mean.notna().mean()) if len(df) else 0.0,
            "mask": "connected sea (WorldCover 2021, lakes excluded) minus 100 m coastal margin; SCL cloud mask as original"}
    (od / f"{a.year}_meta.json").write_text(json.dumps(meta, indent=2))
    print("JOB_DONE", json.dumps(meta))


if __name__ == "__main__":
    main()
