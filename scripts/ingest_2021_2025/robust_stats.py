"""Autocorrelation-robust statistics for the 2021-2025 panel (with water-masked Sentinel-2 indices).

Why: the earlier tables treated every cell (or cell-week) as independent, so p-values were too small.
Here:
  * the unit is the cell-season mean (one value per cell and year), never the cell-week;
  * standard errors are cluster-robust by spatial block (0.5 deg lon x 0.25 deg lat, ~28 km),
    which allows arbitrary correlation among neighbouring cells and across years within a block;
    inference uses t with (G-1) degrees of freedom, G = number of blocks;
  * Moran's I of the residuals (k = 8 nearest cells, permutation p) shows how much spatial
    autocorrelation the naive tests ignored;
  * trends use cell-month panels with cell and calendar-month fixed effects, same block clustering.

Writes to <run-dir>/comparison/robust/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_results import HUBS, cells_with_hubs, hav_km, load_new  # noqa: E402

BLOCK_LON, BLOCK_LAT = 0.5, 0.25
MIN_PX = 10  # minimum valid 60 m sea pixels for a masked cell-week value (3.6 ha)
SEASON = {"no2": (4, 9), "oil": (4, 9), "ndti_m": (4, 9), "ndwi_m": (4, 9), "ndci_m": (4, 9), "fai_m": (4, 9),
          "ndti_u": (4, 9), "ndvi": (6, 8)}
LABEL = {"no2": "NO2 (log)", "oil": "S1 oil proxy", "ndti_m": "NDTI masked", "ndwi_m": "NDWI masked", "ndci_m": "NDCI masked",
         "fai_m": "FAI masked", "ndti_u": "NDTI unmasked (old)", "ndvi": "land NDVI", "vd": "vessel density (log1p, cell mean)",
         "vdw": "vessel density (log1p, WMS centre)"}


def fit(y, X, groups):
    """OLS with naive and block-cluster SEs. Returns dict for the first non-constant column."""
    X = sm.add_constant(X, has_constant="add")
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y, X, g = y[ok], X[ok], np.asarray(groups)[ok]
    naive = sm.OLS(y, X).fit()
    cl = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g)[0], "use_correction": True})
    G = len(np.unique(g))
    b, se = cl.params[1], cl.bse[1]
    tval = b / se
    p_cl = 2 * stats.t.sf(abs(tval), df=max(G - 1, 1))
    return {"coef": b, "se_cluster": se, "ci95_low": b - stats.t.ppf(0.975, max(G - 1, 1)) * se, "ci95_high": b + stats.t.ppf(0.975, max(G - 1, 1)) * se,
            "p_cluster": p_cl, "p_naive": naive.pvalues[1], "n": int(ok.sum()), "n_blocks": G, "resid": naive.resid, "ok": ok}


def morans_i(values, lat, lon, k=8, perms=999, seed=0):
    v = np.asarray(values, float)
    if len(v) < k + 3:
        return np.nan, np.nan
    xy = np.c_[np.asarray(lon) * np.cos(np.radians(np.mean(lat))), np.asarray(lat)]
    d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    W = np.zeros_like(d)
    idx = np.argsort(d, axis=1)[:, :k]
    W[np.arange(len(v))[:, None], idx] = 1.0 / k
    z = v - v.mean()

    def I(zz):
        return len(zz) / W.sum() * (zz @ W @ zz) / (zz @ zz)

    obs = I(z)
    rng = np.random.default_rng(seed)
    sims = np.array([I(rng.permutation(z)) for _ in range(perms)])
    return obs, (1 + (np.abs(sims) >= abs(obs)).sum()) / (perms + 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    a = ap.parse_args()
    run = a.run_dir
    out = run / "comparison" / "robust"
    out.mkdir(parents=True, exist_ok=True)

    cells = cells_with_hubs(pd.read_csv(run / "inputs" / "grid_cells.csv"))
    cells["block"] = (np.floor(cells.grid_centroid_lon / BLOCK_LON).astype(int).astype(str) + "_" + np.floor(cells.grid_centroid_lat / BLOCK_LAT).astype(int).astype(str))
    sea = __import__("geopandas").read_file(run / "inputs" / "s2_sea_geoms_margin100m.gpkg")[["grid_cell_id", "sea_share_of_box"]]
    cells = cells.merge(sea, on="grid_cell_id")

    panel, _ = load_new(run)
    panel = panel.rename(columns={"no2_mean_t": "no2", "oil_slick_probability_t": "oil", "ndti_mean": "ndti_u", "ndvi_mean": "ndvi"})
    panel["no2"] = np.log(panel["no2"].where(panel["no2"] > 0))
    m = pd.concat([pd.read_parquet(f) for f in sorted((run / "aux" / "sentinel2_water_masked").glob("20*.parquet"))])
    m["week_start_utc"] = pd.to_datetime(m.week_start_utc, utc=True)
    for b in ("ndti", "ndwi", "ndci", "fai"):
        m[f"{b}_m"] = m[f"{b}_mean"].where(m[f"{b}_n_valid_px"].fillna(0) >= MIN_PX)
    panel = panel.merge(m[["grid_cell_id", "week_start_utc", "ndti_m", "ndwi_m", "ndci_m", "fai_m", "ndti_n_valid_px"]], on=["grid_cell_id", "week_start_utc"], how="left")
    panel["year"], panel["month"] = panel.week_start_utc.dt.year, panel.week_start_utc.dt.month
    panel = panel.merge(cells[["grid_cell_id", "zone", "nearest_hub", "block", "dist_nearest_hub_km", "dist_Turku_km", "grid_centroid_lat", "grid_centroid_lon", "sea_share_of_box"]], on="grid_cell_id")

    vd = pd.read_parquet(run / "aux" / "vessel_density" / "annual_2021_2024.parquet")
    w = pd.read_parquet(run / "aux" / "vessel_density" / "annual_wms_centroid_2021_2024.parquet").melt(id_vars="grid_cell_id", var_name="year", value_name="vdw_raw")
    w["year"] = w.year.astype(int)
    vd = vd.merge(w, on=["grid_cell_id", "year"], how="left")
    vd["vd"], vd["vdw"] = np.log1p(vd.vd_annual_cellmean), np.log1p(vd.vdw_raw)

    # cell-season means
    cy = []
    for v, (lo, hi) in SEASON.items():
        s = panel[panel.month.between(lo, hi)].groupby(["grid_cell_id", "year"])[v].mean().rename(v)
        cy.append(s)
    cy = pd.concat(cy, axis=1).reset_index().merge(vd[["grid_cell_id", "year", "vd", "vdw"]], on=["grid_cell_id", "year"], how="left")
    cy = cy.merge(cells[["grid_cell_id", "zone", "nearest_hub", "block", "dist_nearest_hub_km", "dist_Turku_km", "grid_centroid_lat", "grid_centroid_lon"]], on="grid_cell_id")
    cy.to_parquet(out / "cell_season_means.parquet", index=False)

    # ---- 0. masked vs unmasked Sentinel-2 ----
    rows = []
    both = panel[panel.month.between(4, 9)].dropna(subset=["ndti_u", "ndti_m"])
    rows.append({"what": "cell-weeks Apr-Sep with value", "unmasked": int(panel[panel.month.between(4, 9)].ndti_u.notna().sum()), "masked": int(panel[panel.month.between(4, 9)].ndti_m.notna().sum())})
    rows.append({"what": "cells with any masked value", "unmasked": int(panel.groupby("grid_cell_id").ndti_u.count().gt(0).sum()), "masked": int(panel.groupby("grid_cell_id").ndti_m.count().gt(0).sum())})
    rows.append({"what": "pearson r masked vs unmasked NDTI (cell-weeks)", "unmasked": np.nan, "masked": float(np.corrcoef(both.ndti_u, both.ndti_m)[0, 1])})
    for q, lab in ((0.25, "sea share of box < 25%"), (1.01, "all cells")):
        bb = both[both.sea_share_of_box < q]
        rows.append({"what": f"mean NDTI, {lab}", "unmasked": bb.ndti_u.mean(), "masked": bb.ndti_m.mean()})
    pd.DataFrame(rows).to_csv(out / "R0_masked_vs_unmasked.csv", index=False)

    years = sorted(cy.year.unique())
    res = []

    def add(test, var, period, r, extra=None):
        d = {"test": test, "variable": LABEL.get(var, var), "period": period, **{k: v for k, v in r.items() if k not in ("resid", "ok")}}
        if extra:
            d.update(extra)
        res.append(d)

    # ---- 1. Turku vs Mariehamn ----
    tm = cy[cy.nearest_hub.isin(["Turku", "Mariehamn"])].copy()
    tm["turku"] = (tm.nearest_hub == "Turku").astype(float)
    for v in ("no2", "vd", "vdw", "ndti_m", "ndwi_m", "ndci_m", "fai_m", "oil"):
        for y in years:
            d = tm[tm.year == y]
            if d[v].notna().sum() > 10:
                r = fit(d[v].values, d[["turku"]].values, d.block)
                add("Turku vs Mariehamn", v, str(y), r, {"ratio_if_log": float(np.exp(r["coef"])) if v in ("no2",) else np.nan})
        d = tm.copy()
        X = pd.concat([d[["turku"]], pd.get_dummies(d.year, prefix="y", drop_first=True).astype(float)], axis=1)
        if d[v].notna().sum() > 10:
            r = fit(d[v].values, X.values, d.block)
            add("Turku vs Mariehamn", v, "pooled (year FE)", r, {"ratio_if_log": float(np.exp(r["coef"])) if v == "no2" else np.nan})

    # ---- 2. NO2 decline with distance from Turku (cells <= 100 km); coef per 10 km ----
    dd = cy[cy.dist_Turku_km <= 100].copy()
    dd["d10"] = dd.dist_Turku_km / 10
    for y in years:
        d = dd[dd.year == y]
        r = fit(d.no2.values, d[["d10"]].values, d.block)
        add("NO2 vs distance from Turku (per 10 km)", "no2", str(y), r, {"pct_change_per_10km": 100 * (np.exp(r["coef"]) - 1)})
    X = pd.concat([dd[["d10"]], pd.get_dummies(dd.year, prefix="y", drop_first=True).astype(float)], axis=1)
    r = fit(dd.no2.values, X.values, dd.block)
    add("NO2 vs distance from Turku (per 10 km)", "no2", "pooled (year FE)", r, {"pct_change_per_10km": 100 * (np.exp(r["coef"]) - 1)})

    # ---- 3. each variable vs distance to nearest hub (standardised, per 10 km) + Moran's I ----
    mor = []
    for v in ("no2", "vd", "vdw", "ndti_m", "ndwi_m", "ndci_m", "fai_m", "ndti_u", "oil", "ndvi"):
        d = cy.dropna(subset=[v]).copy()
        if len(d) < 20:
            continue
        d["z"] = (d[v] - d[v].mean()) / d[v].std()
        d["d10"] = d.dist_nearest_hub_km / 10
        X = pd.concat([d[["d10"]], pd.get_dummies(d.year, prefix="y", drop_first=True).astype(float)], axis=1)
        r = fit(d.z.values, X.values, d.block)
        add("variable vs distance to nearest hub (SD per 10 km)", v, "pooled (year FE)", r)
        yr = 2023 if 2023 in d.year.values else d.year.max()
        dy = d[d.year == yr]
        rr = fit(dy.z.values, dy[["d10"]].values, dy.block)
        I_raw, p_raw = morans_i(dy.z.values, dy.grid_centroid_lat.values, dy.grid_centroid_lon.values)
        I_res, p_res = morans_i(rr["resid"], dy.grid_centroid_lat.values[rr["ok"]], dy.grid_centroid_lon.values[rr["ok"]])
        mor.append({"variable": LABEL[v], "year": yr, "n_cells": len(dy), "morans_I_values": I_raw, "p_values": p_raw, "morans_I_residuals_after_distance": I_res, "p_residuals": p_res})
    pd.DataFrame(mor).to_csv(out / "R3_morans_i.csv", index=False)

    # ---- 4. vessel density vs NO2 (zone FE + year FE) ----
    for vv in ("vd", "vdw"):
        d = cy.dropna(subset=[vv, "no2"])
        X = pd.concat([d[[vv]], pd.get_dummies(d.zone, drop_first=True).astype(float), pd.get_dummies(d.year, prefix="y", drop_first=True).astype(float)], axis=1)
        r = fit(d.no2.values, X.values, d.block)
        add("NO2 (log) vs vessel density, zone+year FE", vv, "pooled", r, {"pct_no2_per_unit_log1p_vd": 100 * (np.exp(r["coef"]) - 1)})
        for y in sorted(d.year.unique()):
            dy = d[d.year == y]
            X = pd.concat([dy[[vv]], pd.get_dummies(dy.zone, drop_first=True).astype(float)], axis=1)
            r = fit(dy.no2.values, X.values, dy.block)
            add("NO2 (log) vs vessel density, zone+year FE", vv, str(y), r, {"pct_no2_per_unit_log1p_vd": 100 * (np.exp(r["coef"]) - 1)})
    pd.DataFrame(res).to_csv(out / "R1_R4_cross_sectional.csv", index=False)

    # ---- 5. trends: cell-month panel, cell + month FE, block clusters ----
    tr = []
    for v, (lo, hi) in SEASON.items():
        cm = panel[panel.month.between(lo, hi)].groupby(["grid_cell_id", "zone", "block", "year", "month"])[v].mean().reset_index().dropna()
        variants = [("2021-2025", cm)]
        if v == "no2":
            variants.append(("2022-2025 (post v2.3.1 only)", cm[cm.year >= 2022]))
        if v.endswith("_m"):
            variants.append(("2021-2024 (before Sentinel-2C)", cm[cm.year <= 2024]))
        for lab, c in variants:
            for z in ["all", *sorted(c.zone.unique())]:
                d = c if z == "all" else c[c.zone == z]
                if len(d) < 50:
                    continue
                # within transformation: remove cell x month means (absorbs cell and seasonal FE)
                y_ = d[v] - d.groupby(["grid_cell_id", "month"])[v].transform("mean")
                x_ = d.year - d.groupby(["grid_cell_id", "month"]).year.transform("mean")
                r = fit(y_.values, x_.values.reshape(-1, 1), d.block)
                base = d[v].mean()
                pct = 100 * (np.exp(r["coef"]) - 1) if v == "no2" else 100 * r["coef"] / abs(base) if base else np.nan
                tr.append({"variable": LABEL[v], "period": lab, "zone": z, "season": f"{lo}-{hi}", "slope_per_year": r["coef"], "pct_per_year": pct,
                           "ci95_low": r["ci95_low"], "ci95_high": r["ci95_high"], "p_cluster": r["p_cluster"], "p_naive": r["p_naive"], "n_cell_months": r["n"], "n_blocks": r["n_blocks"]})
    for vv in ("vd", "vdw"):
        d = cy.dropna(subset=[vv])
        for z in ["all", *sorted(d.zone.unique())]:
            dz = d if z == "all" else d[d.zone == z]
            y_ = dz[vv] - dz.groupby("grid_cell_id")[vv].transform("mean")
            x_ = dz.year - dz.groupby("grid_cell_id").year.transform("mean")
            r = fit(y_.values, x_.values.reshape(-1, 1), dz.block)
            tr.append({"variable": LABEL[vv], "period": f"{dz.year.min()}-{dz.year.max()}", "zone": z, "season": "annual", "slope_per_year": r["coef"],
                       "pct_per_year": 100 * (np.exp(r["coef"]) - 1), "ci95_low": r["ci95_low"], "ci95_high": r["ci95_high"], "p_cluster": r["p_cluster"],
                       "p_naive": r["p_naive"], "n_cell_months": r["n"], "n_blocks": r["n_blocks"]})
    pd.DataFrame(tr).to_csv(out / "R5_trends.csv", index=False)
    meta = {"block_size_deg": [BLOCK_LON, BLOCK_LAT], "n_blocks_total": int(cells.block.nunique()), "min_valid_px_masked": MIN_PX,
            "blocks_per_zone": cells.groupby("zone").block.nunique().to_dict()}
    (out / "robust_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
