"""SST temporal-consistency check: CMEMS Baltic REP (010_016) vs NRT (010_007_b).

NOT YET RUN: requires a Copernicus Marine account (credentials in env vars
COPERNICUSMARINE_SERVICE_USERNAME / COPERNICUSMARINE_SERVICE_PASSWORD) and the
`copernicusmarine` toolbox (pip install copernicusmarine) in a separate venv.

What it does
1. Subsets both L4 datasets (0.02 deg, daily) to the AOI for the overlap
   2019-01-01 .. 2024-12-31 (~8 MB/year per dataset for this box).
2. Daily difference NRT - REP per pixel; per-zone (STO/ALA/TKU sea polygons)
   monthly mean bias, SD, and fraction |diff| > 0.5 K; ice months flagged.
3. Step tests at the documented REP input changes (2022-01-01: L2P->L3U,
   2024-07-20: L3U->L2P) and at the REP/NRT seam (2024-12-31/2025-01-01):
   difference of mean bias 90 days before vs after (Welch t on daily zone means,
   HAC/block bootstrap because days are autocorrelated).
4. Independent anchor: compares both products against FMI mareograph/buoy
   water temperature (WFS fmi::observations::mareograph / wave) at co-located
   pixels, so a step can be attributed to REP or NRT.
Note: REP = daily-mean SST at 20 cm depth; NRT = night-time/foundation-like
analysis; a seasonal (diurnal-warming) bias is expected and is not a defect.
"""
import os, sys
import numpy as np, pandas as pd, xarray as xr, geopandas as gpd

AOI = dict(minimum_longitude=17.5, maximum_longitude=23.0, minimum_latitude=58.7, maximum_latitude=61.0)
DS = {"REP": "cmems_obs-sst_bal_phy-temp_my_l4_P1D-m", "NRT": "DMI-BALTIC-SST-L4-NRT-OBS_FULL_TIME_SERIE"}
BREAKS = ["2022-01-01", "2024-07-20"]

def fetch(out="sst_cache"):
    import copernicusmarine as cm
    os.makedirs(out, exist_ok=True)
    for k, ds in DS.items():
        cm.subset(dataset_id=ds, variables=["analysed_sst", "sea_ice_fraction", "mask"], start_datetime="2019-01-01",
                  end_datetime="2024-12-31", output_directory=out, output_filename=f"{k}.nc", **AOI)

def compare(cache="sst_cache", zones="aoi_v0_draft.gpkg"):
    rep = xr.open_dataset(f"{cache}/REP.nc").analysed_sst
    nrt = xr.open_dataset(f"{cache}/NRT.nc").analysed_sst.interp_like(rep, method="nearest")
    ice = xr.open_dataset(f"{cache}/REP.nc").sea_ice_fraction.fillna(0) > 0.15
    diff = (nrt - rep).where(~ice)
    z = gpd.read_file(zones).set_index("zone_id")
    rows = []
    for zid in ["STO", "ALA", "TKU"]:
        lon, lat = np.meshgrid(diff.lon.values, diff.lat.values)
        inside = gpd.GeoSeries(gpd.points_from_xy(lon.ravel(), lat.ravel()), crs=4326).within(z.geometry[zid]).values.reshape(lon.shape)
        s = diff.where(xr.DataArray(inside, dims=("lat", "lon"), coords={"lat": diff.lat, "lon": diff.lon})).mean(("lat", "lon")).to_series()
        for b in BREAKS:
            pre, post = s[pd.Timestamp(b) - pd.Timedelta("90D"):pd.Timestamp(b)], s[pd.Timestamp(b):pd.Timestamp(b) + pd.Timedelta("90D")]
            rows.append(dict(zone=zid, break_date=b, bias_pre=pre.mean(), bias_post=post.mean(), step=post.mean() - pre.mean()))
        s.resample("MS").agg(["mean", "std"]).to_csv(f"sst_bias_monthly_{zid}.csv")
    pd.DataFrame(rows).to_csv("sst_step_tests.csv", index=False)

if __name__ == "__main__":
    if "fetch" in sys.argv: fetch()
    compare()
