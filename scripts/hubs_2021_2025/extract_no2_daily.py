"""Daily Sentinel-5P tropospheric NO2 per grid cell, for the weekday/weekend (port vs city) test.

For each UTC calendar day (S5P overpass ~13:30 local, so the UTC date is the local date):
  - NRTI : COPERNICUS/S5P/NRTI/L3_NO2  (same collection as the weekly extractor)
  - OFFL : COPERNICUS/S5P/OFFL/L3_NO2  (offline product; NRTI-vs-OFFL check)
  - band tropospheric_NO2_column_number_density (mol/m2), plus OFFL cloud_fraction
  - the day's granules are averaged (ImageCollection.mean), then reduceRegions(mean, count)
    over the same cell boxes as the weekly extractor (centroid +/- 0.1 deg) at 3500 m.
No gap filling. Days with no granule give NaN rows.

Resumable: one parquet per month under <run-dir>/aux/no2_daily/parts/; finished months are
skipped. Every Earth Engine call has a timeout (lesson from the 2026-12 hung S2 jobs).
Uses the existing helper modules in src/ read-only; nothing in src/ is modified.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from data_sources.gee_grid_utils import (  # noqa: E402
    DEFAULT_BUFFER_DEG_NO2,
    build_grid_feature_collection,
    initialize_earth_engine,
    study_bbox,
)
from utils.ee_timeout import safe_ee_call  # noqa: E402

BAND = "tropospheric_NO2_column_number_density"
COLL = {"nrti": "COPERNICUS/S5P/NRTI/L3_NO2", "offl": "COPERNICUS/S5P/OFFL/L3_NO2"}
SCALE_M = 3500
TIMEOUT_S = 240
RETRIES = 3
LOG = logging.getLogger("no2_daily")


def day_image(ee, bbox, day: pd.Timestamp):
    """Return (image or None, n_granules dict)."""
    d0 = ee.Date(day.strftime("%Y-%m-%d"))
    d1 = d0.advance(1, "day")
    ics = {k: ee.ImageCollection(v).filterBounds(bbox).filterDate(d0, d1) for k, v in COLL.items()}
    sizes = safe_ee_call(
        lambda: ee.Dictionary({k: ic.size() for k, ic in ics.items()}).getInfo(),
        timeout_seconds=TIMEOUT_S, max_retries=RETRIES, logger=LOG, context=f"size {day.date()}",
    )
    if sizes is None:
        return None, None
    bands = []
    if sizes.get("nrti", 0) > 0:
        bands.append(ics["nrti"].select([BAND], ["nrti"]).mean())
    if sizes.get("offl", 0) > 0:
        bands.append(ics["offl"].select([BAND, "cloud_fraction"], ["offl", "offl_cf"]).mean())
    if not bands:
        return None, sizes
    img = bands[0]
    for b in bands[1:]:
        img = img.addBands(b)
    return img, sizes


def extract_month(ee, grids, fc, bbox, year: int, month: int) -> pd.DataFrame:
    days = pd.date_range(f"{year}-{month:02d}-01", periods=pd.Period(f"{year}-{month:02d}").days_in_month, freq="D")
    reducer = ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True)
    ids = grids.grid_cell_id.tolist()
    frames = []
    for day in days:
        img, sizes = day_image(ee, bbox, day)
        rec = pd.DataFrame({"grid_cell_id": ids})
        rec["date"] = day.date()
        for c in ("nrti_mean", "nrti_count", "offl_mean", "offl_count", "offl_cf_mean"):
            rec[c] = float("nan")
        rec["n_gran_nrti"] = (sizes or {}).get("nrti", -1)
        rec["n_gran_offl"] = (sizes or {}).get("offl", -1)
        if img is not None:
            red = img.reduceRegions(collection=fc, reducer=reducer, scale=SCALE_M, tileScale=4)
            info = safe_ee_call(
                lambda: red.getInfo(), timeout_seconds=TIMEOUT_S, max_retries=RETRIES, logger=LOG,
                context=f"reduce {day.date()}",
            )
            if info is None:
                rec["status"] = "ee_failed"
            else:
                props = pd.DataFrame([f["properties"] for f in info["features"]])
                keep = [c for c in props.columns if c in rec.columns and c != "date"]
                rec = rec.drop(columns=[c for c in keep if c != "grid_cell_id"]).merge(
                    props[keep], on="grid_cell_id", how="left"
                )
                rec["status"] = "ok"
        else:
            rec["status"] = "no_granule" if sizes is not None else "ee_failed"
        frames.append(rec)
        LOG.info("day %s sizes=%s status=%s", day.date(), sizes, rec["status"].iat[0])
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--year", type=int, required=True)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    import ee

    initialize_earth_engine(ee)
    grids = pd.read_csv(a.run_dir / "inputs" / "grid_cells.csv")
    fc = build_grid_feature_collection(grids, DEFAULT_BUFFER_DEG_NO2, ee)
    bbox = study_bbox(grids, ee)
    parts = a.run_dir / "aux" / "no2_daily" / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for m in range(1, 13):
        f = parts / f"{a.year}-{m:02d}.parquet"
        if f.exists():
            LOG.info("skip %s (done)", f.name)
            continue
        df = extract_month(ee, grids, fc, bbox, a.year, m)
        tmp = f.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        tmp.rename(f)
        LOG.info("MONTH_DONE %s rows=%d ok_days=%d", f.name, len(df), df.drop_duplicates("date").status.eq("ok").sum())
    year_files = sorted(parts.glob(f"{a.year}-*.parquet"))
    if len(year_files) == 12:
        out = a.run_dir / "aux" / "no2_daily" / f"{a.year}.parquet"
        pd.concat([pd.read_parquet(x) for x in year_files], ignore_index=True).to_parquet(out, index=False)
        LOG.info("wrote %s", out)
    print(f"JOB_DONE no2_daily year={a.year} elapsed_s={time.time() - t0:.0f}")


if __name__ == "__main__":
    main()
