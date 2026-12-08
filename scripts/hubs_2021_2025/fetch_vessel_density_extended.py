"""EMODnet vessel density for the extended hub grid.

Runs the unmodified scripts/ingest_2021_2025/fetch_vessel_density.py logic with only the WCS
bounding box widened to the extended grid (15.7-24.7 E, 58.0-61.8 N). Same coverages, same
sampling (centroid + cell mean), same WMS fallback where WCS cannot serve a period.

Usage: python fetch_vessel_density_extended.py --run-dir data/runs/hubs_2021_2025_20261206
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ingest_2021_2025"))
import fetch_vessel_density as fvd  # noqa: E402

R = 6378137.0


def to3857(lon: float, lat: float) -> tuple[float, float]:
    return R * math.radians(lon), R * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


x0, y0 = to3857(15.7, 58.0)
x1, y1 = to3857(24.7, 61.8)
fvd.BBOX_3857 = (round(x0), round(y0), round(x1), round(y1))

if __name__ == "__main__":
    print("BBOX_3857", fvd.BBOX_3857, flush=True)
    fvd.main()
