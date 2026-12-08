"""EMODnet Human Activities vessel density (all ship types), 2021-2024, clipped to the study AOI via WCS.

Downloads (raw, kept unmodified under <run-dir>/raw/emodnet_vessel_density/):
  - emodnet__vesseldensity_allavg   annual layer, 2021-2024
  - emodnet__vesseldensity_all      monthly layers, 2021-01 .. 2024-12
EMODnet has not published 2025 (verified in DATA_SOURCE_AVAILABILITY_REPORT.md).

Per grid cell it records:
  - *_centroid : value of the raster cell under the grid-cell centroid (the archived pipeline's
                 sampling method, src/build_modeling_dataset.py, which summed per-type layers)
  - *_cellmean : mean of raster cells whose centres fall inside the 0.1 deg grid cell
Units: hours per km2 per month (EMODnet). Licence CC BY 4.0, cite EMODnet Human Activities / CLS.
"""

from __future__ import annotations

import argparse
import json
import ssl
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

try:
    import certifi

    SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:  # pragma: no cover
    SSL_CTX = ssl.create_default_context()

WCS = "https://ows.emodnet-humanactivities.eu/wcs"
# AOI with margin, EPSG:3857 (17.2-23.3 E, 58.4-61.3 N)
BBOX_3857 = (1914600, 8051800, 2593800, 8695100)
YEARS = range(2021, 2025)


def fetch(cov: str, t: str, dest: Path) -> bool:
    """Download one WCS coverage slice. Returns False if the server cannot serve it."""
    if dest.exists() and dest.stat().st_size > 10000:
        return True
    x0, y0, x1, y1 = BBOX_3857
    url = (
        f"{WCS}?service=WCS&version=2.0.1&request=GetCoverage&coverageId={cov}&format=image/tiff"
        f"&subset=X({x0},{x1})&subset=Y({y0},{y1})&subset=time(%22{t}%22)"
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=300, context=SSL_CTX) as r:
                body = r.read()
                ctype = r.headers.get("Content-Type", "")
            if "tiff" not in ctype:
                raise RuntimeError(f"unexpected content-type {ctype}: {body[:200]!r}")
            dest.write_bytes(body)
            return True
        except Exception as e:  # noqa: BLE001
            print(f"retry {attempt + 1} {cov} {t}: {str(e)[:300]}", flush=True)
            time.sleep(3 * (attempt + 1))
    print(f"WCS_UNAVAILABLE {cov} {t}", flush=True)
    return False


WMS = "https://ows.emodnet-humanactivities.eu/wms"


def wms_point(layer: str, t: str, lat: float, lon: float) -> float:
    """Raw value (GRAY_INDEX) under a point via WMS GetFeatureInfo."""
    d = 0.01
    url = (
        f"{WMS}?service=WMS&version=1.3.0&request=GetFeatureInfo&layers={layer}&query_layers={layer}"
        f"&crs=EPSG:4326&bbox={lat - d},{lon - d},{lat + d},{lon + d}&width=3&height=3&i=1&j=1"
        f"&info_format=application/json&time={t}"
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120, context=SSL_CTX) as r:
                js = json.loads(r.read())
            feats = js.get("features", [])
            if not feats:
                return np.nan
            v = feats[0]["properties"].get("GRAY_INDEX")
            return np.nan if v is None or v < -1e30 else float(v)
        except Exception:  # noqa: BLE001
            time.sleep(2 * (attempt + 1))
    return np.nan


def wms_centroids(layer: str, t: str, cells: pd.DataFrame) -> np.ndarray:
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(6) as ex:
        return np.array(list(ex.map(lambda r: wms_point(layer, t, r[0], r[1]), zip(cells.grid_centroid_lat, cells.grid_centroid_lon))))


def sample(path: Path, cells: pd.DataFrame, half: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    with rasterio.open(path) as r:
        a = r.read(1).astype("float64")
        if r.nodata is not None:
            a[a == r.nodata] = np.nan
        a[a < 0] = np.nan
        tr = Transformer.from_crs(4326, r.crs, always_xy=True)
        x, y = tr.transform(cells.grid_centroid_lon.values, cells.grid_centroid_lat.values)
        rows, cols = rasterio.transform.rowcol(r.transform, x, y)
        rows, cols = np.asarray(rows), np.asarray(cols)
        ok = (rows >= 0) & (rows < a.shape[0]) & (cols >= 0) & (cols < a.shape[1])
        cen = np.full(len(cells), np.nan)
        cen[ok] = a[rows[ok], cols[ok]]
        # cell mean: raster cell centres converted to lon/lat
        rr, cc = np.meshgrid(np.arange(a.shape[0]), np.arange(a.shape[1]), indexing="ij")
        xs, ys = rasterio.transform.xy(r.transform, rr.ravel(), cc.ravel())
        lon, lat = Transformer.from_crs(r.crs, 4326, always_xy=True).transform(np.asarray(xs), np.asarray(ys))
        vals = a.ravel()
        mean = np.full(len(cells), np.nan)
        for i, (la, lo) in enumerate(zip(cells.grid_centroid_lat.values, cells.grid_centroid_lon.values)):
            m = (np.abs(lat - la) <= half) & (np.abs(lon - lo) <= half)
            v = vals[m]
            if np.isfinite(v).any():
                mean[i] = np.nanmean(v)
    return cen, mean


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    a = p.parse_args()
    raw = a.run_dir / "raw" / "emodnet_vessel_density"
    raw.mkdir(parents=True, exist_ok=True)
    cells = pd.read_csv(a.run_dir / "inputs" / "grid_cells.csv")

    annual, monthly, method = [], [], {}
    nan = np.full(len(cells), np.nan)
    for y in YEARS:
        t = f"{y}-01-01T00:00:00.000Z"
        f = raw / f"vesseldensity_allavg_{y}.tif"
        if fetch("emodnet__vesseldensity_allavg", t, f):
            c, m = sample(f, cells)
            method[f"{y}_annual"] = "WCS raster (centroid + cell mean)"
        else:
            c, m = wms_centroids("vesseldensity_allavg", t, cells), nan
            method[f"{y}_annual"] = "WMS GetFeatureInfo at centroid (WCS read failure); no cell mean"
        annual.append(pd.DataFrame({"grid_cell_id": cells.grid_cell_id, "year": y, "vd_annual_centroid": c, "vd_annual_cellmean": m}))
        for mo in range(1, 13):
            t = f"{y}-{mo:02d}-01T00:00:00.000Z"
            f = raw / f"vesseldensity_all_{y}-{mo:02d}.tif"
            if fetch("emodnet__vesseldensity_all", t, f):
                c, m = sample(f, cells)
                method[f"{y}-{mo:02d}"] = "WCS raster"
            else:
                c, m = wms_centroids("vesseldensity_all", t, cells), nan
                method[f"{y}-{mo:02d}"] = "WMS centroid"
            monthly.append(pd.DataFrame({"grid_cell_id": cells.grid_cell_id, "year": y, "month": mo, "vd_month_centroid": c, "vd_month_cellmean": m}))
        print(f"vessel density {y} done", flush=True)

    # validate the WMS fallback against the WCS raster on a year both serve
    w23 = wms_centroids("vesseldensity_allavg", "2023-01-01T00:00:00.000Z", cells)
    r23 = annual[YEARS.index(2023)].vd_annual_centroid.values
    ok = np.isfinite(w23) & np.isfinite(r23)
    check = {"n": int(ok.sum()), "pearson_r": float(np.corrcoef(w23[ok], r23[ok])[0, 1]) if ok.sum() > 2 else None,
             "share_within_1pct": float(np.mean(np.isclose(w23[ok], r23[ok], rtol=0.01))) if ok.sum() else None}
    print("WMS vs WCS 2023 centroid check:", check, flush=True)

    od = a.run_dir / "aux" / "vessel_density"
    od.mkdir(parents=True, exist_ok=True)
    pd.concat(annual).to_parquet(od / "annual_2021_2024.parquet", index=False)
    pd.concat(monthly).to_parquet(od / "monthly_2021_2024.parquet", index=False)
    meta = {
        "source": "EMODnet Human Activities, Vessel Density (Cogea/CLS), WCS " + WCS,
        "coverages": ["emodnet__vesseldensity_allavg", "emodnet__vesseldensity_all"],
        "years": list(YEARS),
        "not_available": "2025 (not published by EMODnet as of 2026-11-19)",
        "units": "hours per km2 per month",
        "licence": "CC BY 4.0",
        "bbox_epsg3857": BBOX_3857,
        "retrieved": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "method_by_period": method,
        "wms_vs_wcs_2023_centroid_check": check,
    }
    (od / "metadata.json").write_text(json.dumps(meta, indent=2))
    print("wrote", od)


if __name__ == "__main__":
    main()
