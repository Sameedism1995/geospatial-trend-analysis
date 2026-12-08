"""Land, built-up, cropland and tree fractions per grid cell from ESA WorldCover 2021 (v200, 10 m).

Used as covariates for the port-vs-city NO2 tests (land-fraction / urban-fraction checks).
Classes: 10 tree, 40 cropland, 50 built-up, 80 permanent water (everything else non-water = land).
Each class indicator is averaged from 10 m to 100 m with reduceResolution(mean) and then
averaged over two footprints:
  * cell     : centroid +/- 0.05 deg (the 0.1 deg cell itself)
  * no2box   : centroid +/- 0.1 deg  (the box the NO2 extractors average over)
Output: <run-dir>/aux/landcover/worldcover2021_fractions.parquet (one row per cell).
Resumable in chunks of 400 cells. Uses src/ helpers read-only.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from data_sources.gee_grid_utils import build_grid_feature_collection, initialize_earth_engine  # noqa: E402
from utils.ee_timeout import safe_ee_call  # noqa: E402

LOG = logging.getLogger("landcover")
CLASSES = {"land": None, "built": 50, "crop": 40, "tree": 10}
FOOTPRINTS = {"cell": 0.05, "no2box": 0.1}
CHUNK = 400


def frac_image(ee):
    # WorldCover masks open sea (no data) instead of labelling it water: unmask to class 80 so
    # sea counts as water (otherwise coastal cells over-state land and open-sea cells are empty).
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").unmask(80)
    bands = []
    for name, cls in CLASSES.items():
        b = wc.neq(80) if cls is None else wc.eq(cls)
        bands.append(b.rename(name).toFloat())
    img = ee.Image.cat(bands)
    proj = wc.projection()
    return img.setDefaultProjection(proj).reduceResolution(ee.Reducer.mean(), maxPixels=1024).reproject(
        crs="EPSG:3067", scale=100)  # ETRS-TM35FIN, metric, covers the study area


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    import ee

    initialize_earth_engine(ee)
    grids = pd.read_csv(a.run_dir / "inputs" / "grid_cells.csv")
    out = a.run_dir / "aux" / "landcover"
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    img = frac_image(ee)
    for fp, buf in FOOTPRINTS.items():
        for i in range(0, len(grids), CHUNK):
            f = parts / f"{fp}_{i:05d}.parquet"
            if f.exists():
                continue
            fc = build_grid_feature_collection(grids.iloc[i:i + CHUNK], buf, ee)
            red = img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=100, tileScale=4)
            info = safe_ee_call(lambda: red.getInfo(), timeout_seconds=600, max_retries=4, logger=LOG, context=f"{fp} {i}")
            if info is None:
                raise SystemExit(f"Earth Engine failed for {fp} chunk {i}")
            df = pd.DataFrame([x["properties"] for x in info["features"]])
            df = df.rename(columns={c: f"{c}_frac_{fp}" for c in CLASSES})
            df.to_parquet(f, index=False)
            LOG.info("done %s chunk %d (%d cells)", fp, i, len(df))
    res = grids[["grid_cell_id"]]
    for fp in FOOTPRINTS:
        res = res.merge(pd.concat([pd.read_parquet(p) for p in sorted(parts.glob(f"{fp}_*.parquet"))]), on="grid_cell_id", how="left")
    res.to_parquet(out / "worldcover2021_fractions.parquet", index=False)
    print(res.describe().round(3).to_string())
    print("missing:", int(res.isna().any(axis=1).sum()))


if __name__ == "__main__":
    main()
