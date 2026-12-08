"""Per-cell sea geometries for water-masked Sentinel-2 extraction (framework changes F1/F2/F6).

For every grid cell: (cell centroid +/- 0.1 deg box, the same aggregation region as the original
extractor) intersected with the connected-sea polygon of the AOI (WorldCover 2021, lakes excluded;
docs/verification_20261119/aoi_v0_draft.gpkg), eroded by 100 m from land (coastal-margin rule),
simplified by 30 m. Cells with no sea left get an empty geometry and no water values.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[2]
POLY = ROOT / "docs/verification_20261119/aoi_v0_draft.gpkg"
MARGIN_M = 100
SIMPLIFY_M = 30


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    a = p.parse_args()
    cells = pd.read_csv(a.run_dir / "inputs" / "grid_cells.csv")
    aoi = gpd.read_file(POLY)
    sea = aoi[aoi.zone_id == "AOI"].to_crs(3035).geometry.iloc[0].buffer(-MARGIN_M)
    boxes = gpd.GeoSeries(
        [box(r.grid_centroid_lon - 0.1, r.grid_centroid_lat - 0.1, r.grid_centroid_lon + 0.1, r.grid_centroid_lat + 0.1) for r in cells.itertuples()],
        crs=4326,
    ).to_crs(3035)
    geoms = [sea.intersection(b).simplify(SIMPLIFY_M) for b in boxes]
    g = gpd.GeoDataFrame({"grid_cell_id": cells.grid_cell_id, "sea_share_of_box": [x.area / b.area for x, b in zip(geoms, boxes)]}, geometry=geoms, crs=3035)
    g = g.to_crs(4326)
    out = a.run_dir / "inputs" / "s2_sea_geoms_margin100m.gpkg"
    g.to_file(out, driver="GPKG")
    print(g.sea_share_of_box.describe(), "\nempty:", int(g.geometry.is_empty.sum()), "\nwrote", out)


if __name__ == "__main__":
    main()
