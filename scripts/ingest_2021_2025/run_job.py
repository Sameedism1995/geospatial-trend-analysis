"""Run one (source, year) Earth Engine extraction with the existing, unmodified extractors.

All outputs go under <run-dir>/aux/<source>/; nothing is written to data/aux or the archive.
Methods, scales and buffers are the extractor defaults used by the archived final run.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from data_sources.gee_grid_utils import DEFAULT_BUFFER_DEG_NO2, DEFAULT_BUFFER_DEG_S1  # noqa: E402

SOURCES = ("no2", "sentinel1", "sentinel2_water", "land_ndvi")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=SOURCES, required=True)
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    a = p.parse_args()

    inp = a.run_dir / "inputs" / f"panel_{a.year}.parquet"
    od = a.run_dir / "aux" / a.source
    od.mkdir(parents=True, exist_ok=True)
    out = od / f"{a.year}.parquet"
    val = od / f"{a.year}_validation.json"
    dbg = od / f"{a.year}_debug.json"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    t0 = time.time()
    if a.source == "no2":
        from data_sources.no2_gee_pipeline import run_pipeline

        run_pipeline(inp, out, val, buffer_deg=DEFAULT_BUFFER_DEG_NO2)
    elif a.source == "sentinel1":
        from data_sources.sentinel1_oil_pipeline import run_pipeline

        run_pipeline(inp, out, val, DEFAULT_BUFFER_DEG_S1, resume=True, debug_log_json=dbg)
    elif a.source == "sentinel2_water":
        from data_sources.sentinel2_water_quality import run_pipeline

        run_pipeline(inp, out, val, DEFAULT_BUFFER_DEG_NO2, debug_log_json=dbg)
    elif a.source == "land_ndvi":
        from data_sources.land_impact.sentinel2_land_metrics import run_pipeline

        run_pipeline(inp, out, val, DEFAULT_BUFFER_DEG_NO2, debug_log_json=dbg)
    print(f"JOB_DONE source={a.source} year={a.year} elapsed_s={time.time() - t0:.0f}")


if __name__ == "__main__":
    main()
