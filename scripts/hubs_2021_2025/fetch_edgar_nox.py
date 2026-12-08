"""Download EDGAR v8.1 NOx 2022 sector gridmaps (0.1 deg, t/yr) and clip them to the study box.

Source: JRC EDGAR v8.1 air pollutants, CC BY 4.0 (https://edgar.jrc.ec.europa.eu/dataset_ap81).
Global zips go to --download-dir (not the repo, ~35 MB). Only the clip is written to
<run-dir>/aux/edgar/edgar_v81_nox_2022_studybox.parquet (columns lat, lon, sector, nox_t_per_yr).
Reads NetCDF through GDAL/rasterio (NETCDF:"file":emissions).
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests

BASE = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/EDGAR/datasets/v81_FT2022_AP_new/NOx"
SECTORS = ["TOTALS", "TNR_Ship", "TRO", "RCO", "ENE", "IND"]
BOX = (58.0, 61.8, 15.7, 24.7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--download-dir", type=Path, required=True)
    ap.add_argument("--year", type=int, default=2022)
    a = ap.parse_args()
    a.download_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in SECTORS:
        name = f"v8.1_FT2022_AP_NOx_{a.year}_{s}_emi_nc"
        z = a.download_dir / f"{name}.zip"
        if not z.exists():
            r = requests.get(f"{BASE}/{s}/emi_nc/{name}.zip", timeout=600)
            r.raise_for_status()
            z.write_bytes(r.content)
        with zipfile.ZipFile(z) as zz:
            nc = [n for n in zz.namelist() if n.endswith(".nc")][0]
            zz.extract(nc, a.download_dir / s)
        f = a.download_dir / s / nc
        with rasterio.open(f'NETCDF:"{f}":emissions') as src:
            arr, t = src.read(1), src.transform
        lon = t.c + t.a * (np.arange(arr.shape[1]) + 0.5)
        lat = t.f + t.e * (np.arange(arr.shape[0]) + 0.5)
        li = np.where((lat > BOX[0]) & (lat < BOX[1]))[0]
        lj = np.where((lon > BOX[2]) & (lon < BOX[3]))[0]
        L, O = np.meshgrid(lat[li], lon[lj], indexing="ij")
        rows.append(pd.DataFrame({"lat": L.ravel().round(3), "lon": O.ravel().round(3), "sector": s,
                                  "nox_t_per_yr": arr[np.ix_(li, lj)].ravel()}))
    df = pd.concat(rows, ignore_index=True)
    out = a.run_dir / "aux" / "edgar"
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / f"edgar_v81_nox_{a.year}_studybox.parquet", index=False)
    print(df.groupby("sector").nox_t_per_yr.sum().round(0).to_string())


if __name__ == "__main__":
    main()
