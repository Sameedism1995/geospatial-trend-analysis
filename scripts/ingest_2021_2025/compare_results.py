"""Compare the 2021-2025 ingestion with the archived 2023 final run, and re-test headline results per year.

Reads only: the run directory, the archive, and the archived thesis output tables. Writes only to
<run-dir>/comparison/.

Sections (one CSV each):
  A  reproducibility_2023.csv     new 2023 values vs archived values on identical cell-weeks
  B  coverage_by_year.csv         valid share per variable, year, zone, season
  C1 turku_vs_mariehamn.csv       NO2 / vessel density contrast per year (cell level and row level)
  C2 no2_decay_from_turku.csv     NO2 by distance band from Turku per year
  C3 distance_correlations.csv    Spearman(distance to nearest hub, variable) per year, cell level
  C4 vessel_vs_no2.csv            Spearman(vessel density, NO2) per year, cell level
  D  five_year_change.csv         zone-level seasonal means per year, Sen slope + seasonal Kendall test
  E  no2_processor_epochs.csv     zone NO2 by S5P processor-version epoch
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
ARCH = ROOT / "archive/AUTHORITATIVE_FINAL_RUN_20260510"
ARCH_838 = ARCH / "run/processed/final_run_stockholm_fixed_20260505_1356/features_ml_ready.parquet"
ARCH_315 = ARCH / "thesis_consumed/processed/features_ml_ready.parquet"
HUBS = {"Stockholm": (59.3293, 18.0686), "Turku": (60.435, 22.225), "Naantali": (60.467, 22.033), "Mariehamn": (60.097, 19.934)}
VD_COLS = ("vd_annual_wms_centroid", "vd_annual_centroid", "vd_annual_cellmean")
ZONE_OF_HUB = {"Stockholm": "Stockholm", "Mariehamn": "Aland", "Turku": "Turku", "Naantali": "Turku"}
VARS = {
    "no2": ["no2_mean_t"],
    "sentinel1": ["oil_slick_probability_t"],
    "sentinel2_water": ["ndti_mean", "ndwi_mean", "ndci_mean", "fai_mean"],
    "land_ndvi": ["ndvi_mean"],
}
SEASON = {  # analysis season per variable (F4); NO2/oil also reported all-year
    "no2_mean_t": (4, 9),
    "oil_slick_probability_t": (4, 9),
    "ndti_mean": (4, 9),
    "ndwi_mean": (4, 9),
    "ndci_mean": (4, 9),
    "fai_mean": (4, 9),
    "ndvi_mean": (6, 8),
}
# S5P NRTI processor epochs observed in GEE over the AOI (queried 2026-12-03)
NO2_EPOCHS = [
    ("v1.4.0", "2021-01-01", "2021-07-05"),
    ("v2.2.0", "2021-07-05", "2021-11-17"),
    ("v2.3.1", "2021-11-17", "2022-07-20"),
    ("v2.4.0", "2022-07-20", "2023-03-15"),
    ("v2.5.0", "2023-03-15", "2023-11-29"),
    ("v2.6.0", "2023-11-29", "2024-09-11"),
    ("v2.7.1", "2024-09-11", "2024-11-20"),
    ("v2.8.0", "2024-11-20", "2025-11-26"),
    ("v2.9.1", "2025-11-26", "2026-01-01"),
]


def hav_km(lat, lon, plat, plon):
    lat, lon = np.radians(lat), np.radians(lon)
    plat, plon = np.radians(plat), np.radians(plon)
    a = np.sin((lat - plat) / 2) ** 2 + np.cos(lat) * np.cos(plat) * np.sin((lon - plon) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def cells_with_hubs(cells: pd.DataFrame) -> pd.DataFrame:
    c = cells.copy()
    for h, (la, lo) in HUBS.items():
        c[f"dist_{h}_km"] = hav_km(c.grid_centroid_lat.values, c.grid_centroid_lon.values, la, lo)
    d = c[[f"dist_{h}_km" for h in HUBS]]
    c["nearest_hub"] = d.idxmin(axis=1).str.replace("dist_", "").str.replace("_km", "")
    c["dist_nearest_hub_km"] = d.min(axis=1)
    c["zone"] = c.nearest_hub.map(ZONE_OF_HUB)
    return c


def load_new(run: Path) -> tuple[pd.DataFrame, dict]:
    frames, avail = [], {}
    for src, cols in VARS.items():
        parts = []
        for y in range(2021, 2026):
            f = run / "aux" / src / f"{y}.parquet"
            if f.exists():
                parts.append(pd.read_parquet(f, columns=["grid_cell_id", "week_start_utc", *[c for c in cols if c in pd.read_parquet(f).columns]]))
        avail[src] = sorted(int(p.week_start_utc.dt.year.mode()[0]) for p in parts)
        if parts:
            df = pd.concat(parts)
            df["week_start_utc"] = pd.to_datetime(df.week_start_utc, utc=True)
            frames.append(df.set_index(["grid_cell_id", "week_start_utc"]))
    panel = pd.concat(frames, axis=1).reset_index() if frames else pd.DataFrame()
    return panel, avail


def cliffs_delta(a, b) -> tuple[float, float]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return np.nan, np.nan
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return 2 * u / (len(a) * len(b)) - 1, p


def seasonal_kendall(df: pd.DataFrame, value: str) -> dict:
    """Seasonal (monthly) Mann-Kendall test and seasonal Sen slope, per year units. df: year, month, value."""
    s_tot, var_tot, slopes = 0.0, 0.0, []
    for _, g in df.dropna(subset=[value]).groupby("month"):
        g = g.sort_values("year")
        x, yv = g.year.values.astype(float), g[value].values
        n = len(g)
        if n < 3:
            continue
        for i in range(n - 1):
            for j in range(i + 1, n):
                s_tot += np.sign(yv[j] - yv[i])
                slopes.append((yv[j] - yv[i]) / (x[j] - x[i]))
        var_tot += n * (n - 1) * (2 * n + 5) / 18.0
    if var_tot == 0:
        return {"sen_slope_per_year": np.nan, "kendall_S": np.nan, "z": np.nan, "p": np.nan, "n_pairs": 0}
    z = (s_tot - np.sign(s_tot)) / np.sqrt(var_tot) if s_tot != 0 else 0.0
    return {"sen_slope_per_year": float(np.median(slopes)), "kendall_S": s_tot, "z": z, "p": 2 * (1 - stats.norm.cdf(abs(z))), "n_pairs": len(slopes)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    a = ap.parse_args()
    run = a.run_dir
    out = run / "comparison"
    out.mkdir(exist_ok=True)

    cells = cells_with_hubs(pd.read_csv(run / "inputs" / "grid_cells.csv"))
    new, avail = load_new(run)
    new = new.merge(cells[["grid_cell_id", "zone", "nearest_hub", "dist_nearest_hub_km", "dist_Turku_km", "in_archived_315_panel"]], on="grid_cell_id")
    new["year"] = new.week_start_utc.dt.year
    new["month"] = new.week_start_utc.dt.month
    present = [c for cols in VARS.values() for c in cols if c in new.columns]

    # vessel density (annual, centroid sample = archived method; cell mean for robustness)
    vd_path = run / "aux" / "vessel_density" / "annual_2021_2024.parquet"
    vd = pd.read_parquet(vd_path) if vd_path.exists() else pd.DataFrame(columns=["grid_cell_id", "year", "vd_annual_centroid", "vd_annual_cellmean"])
    # WMS centroid series: the only method that serves all of 2021-2024 consistently (WCS fails for 2021)
    wms_path = run / "aux" / "vessel_density" / "annual_wms_centroid_2021_2024.parquet"
    if wms_path.exists() and len(vd):
        w = pd.read_parquet(wms_path).melt(id_vars="grid_cell_id", var_name="year", value_name="vd_annual_wms_centroid")
        w["year"] = w.year.astype(int)
        vd = vd.merge(w, on=["grid_cell_id", "year"], how="left")

    arch838 = pd.read_parquet(ARCH_838)
    arch838["week_start_utc"] = pd.to_datetime(arch838.week_start_utc, utc=True)
    arch315 = pd.read_parquet(ARCH_315)
    arch315["week_start_utc"] = pd.to_datetime(arch315.week_start_utc, utc=True)

    # ---------- A. reproducibility 2023 ----------
    rows = []
    n23 = new[new.year == 2023]
    for label, arch in (("archive_838_stockholm_expanded", arch838), ("archive_315_thesis_main", arch315)):
        for v in present:
            if v not in arch.columns:
                continue
            m = n23[["grid_cell_id", "week_start_utc", v]].merge(arch[["grid_cell_id", "week_start_utc", v]], on=["grid_cell_id", "week_start_utc"], suffixes=("_new", "_old"))
            both = m.dropna(subset=[f"{v}_new", f"{v}_old"])
            x, y = both[f"{v}_new"].values, both[f"{v}_old"].values
            rows.append({
                "compared_with": label, "variable": v, "common_cell_weeks": len(m),
                "valid_old": int(m[f"{v}_old"].notna().sum()), "valid_new": int(m[f"{v}_new"].notna().sum()), "valid_both": len(both),
                "pearson_r": np.corrcoef(x, y)[0, 1] if len(both) > 2 else np.nan,
                "share_identical": float(np.isclose(x, y, rtol=1e-6, atol=0).mean()) if len(both) else np.nan,
                "median_abs_diff": float(np.median(np.abs(x - y))) if len(both) else np.nan,
                "mean_old": float(y.mean()) if len(both) else np.nan, "mean_new": float(x.mean()) if len(both) else np.nan,
            })
    if len(vd):
        v23 = vd[vd.year == 2023]
        for label, arch in (("archive_838_stockholm_expanded", arch838), ("archive_315_thesis_main", arch315)):
            ac = arch.groupby("grid_cell_id").vessel_density_t.first().rename("old").reset_index()
            for col in VD_COLS:
                m = v23[["grid_cell_id", col]].merge(ac, on="grid_cell_id").dropna()
                rows.append({
                    "compared_with": label, "variable": f"vessel_density_t vs EMODnet {col}", "common_cell_weeks": len(m),
                    "valid_old": len(m), "valid_new": len(m), "valid_both": len(m),
                    "pearson_r": np.corrcoef(m[col], m.old)[0, 1] if len(m) > 2 else np.nan,
                    "spearman_rho": stats.spearmanr(m[col], m.old)[0] if len(m) > 2 else np.nan,
                    "share_identical": float(np.isclose(m[col], m.old, rtol=1e-3).mean()) if len(m) else np.nan,
                    "median_ratio_new_over_old": float(np.median(m[col][m.old > 0] / m.old[m.old > 0])) if len(m) else np.nan,
                    "mean_old": m.old.mean(), "mean_new": m[col].mean(),
                })
    pd.DataFrame(rows).to_csv(out / "A_reproducibility_2023.csv", index=False)

    # ---------- B. coverage ----------
    rows = []
    for v in present:
        lo, hi = SEASON[v]
        for (y, z), g in new.groupby(["year", "zone"]):
            s = g[g.month.between(lo, hi)]
            rows.append({"variable": v, "year": y, "zone": z, "valid_pct_all_year": 100 * g[v].notna().mean(), f"valid_pct_season": 100 * s[v].notna().mean(), "season_months": f"{lo}-{hi}", "n_cell_weeks": len(g)})
    for v in present:
        if v in arch315.columns:
            g = arch315.merge(cells[["grid_cell_id", "zone"]], on="grid_cell_id")
            for z, gg in g.groupby("zone"):
                lo, hi = SEASON[v]
                s = gg[gg.week_start_utc.dt.month.between(lo, hi)]
                rows.append({"variable": v, "year": "2023 archived (315 panel, in-AOI cells)", "zone": z, "valid_pct_all_year": 100 * gg[v].notna().mean(), "valid_pct_season": 100 * s[v].notna().mean(), "season_months": f"{lo}-{hi}", "n_cell_weeks": len(gg)})
    pd.DataFrame(rows).to_csv(out / "B_coverage_by_year.csv", index=False)

    # cell-level annual (season) means
    def cell_year(df, v, months=None):
        d = df if months is None else df[df.month.between(*months)]
        return d.groupby(["grid_cell_id", "year"])[v].mean().rename(v).reset_index()

    # ---------- C1. Turku vs Mariehamn ----------
    rows = []

    def tm_row(label, df_rows, df_cells, v):
        t_r, m_r = df_rows.loc[df_rows.nearest_hub == "Turku", v], df_rows.loc[df_rows.nearest_hub == "Mariehamn", v]
        d_r, p_r = cliffs_delta(t_r, m_r)
        t_c, m_c = df_cells.loc[df_cells.nearest_hub == "Turku", v], df_cells.loc[df_cells.nearest_hub == "Mariehamn", v]
        d_c, p_c = cliffs_delta(t_c, m_c)
        return {
            "period": label, "variable": v,
            "n_rows_turku": int(t_r.notna().sum()), "n_rows_mariehamn": int(m_r.notna().sum()),
            "median_turku": t_r.median(), "median_mariehamn": m_r.median(), "ratio_median_T_over_M": t_r.median() / m_r.median() if m_r.median() else np.nan,
            "cliffs_delta_rows": d_r, "p_rows": p_r,
            "n_cells_turku": int(t_c.notna().sum()), "n_cells_mariehamn": int(m_c.notna().sum()),
            "cliffs_delta_cells": d_c, "p_cells": p_c,
        }

    hubcols = cells[["grid_cell_id", "nearest_hub", "in_archived_315_panel"]]
    a315 = arch315.merge(hubcols, on="grid_cell_id")
    for v in ("no2_mean_t", "oil_slick_probability_t", "ndti_mean"):
        if v in a315.columns:
            cy = a315.groupby(["grid_cell_id", "nearest_hub"])[v].mean().reset_index()
            rows.append(tm_row("2023 archived (315 panel, in-AOI cells only)", a315, cy, v))
    a315v = a315.drop_duplicates("grid_cell_id")
    rows.append(tm_row("2023 archived (315 panel, in-AOI cells only)", a315v, a315v, "vessel_density_t"))
    for v in [c for c in ("no2_mean_t", "oil_slick_probability_t", "ndti_mean") if c in present]:
        for y, g in new.groupby("year"):
            cy = cell_year(g, v).merge(hubcols, on="grid_cell_id")
            rows.append(tm_row(str(y), g, cy, v))
            g315 = g[g.in_archived_315_panel]
            rows.append(tm_row(f"{y} (archived-315 cells only)", g315, cy[cy.in_archived_315_panel], v))
    if len(vd):
        for y, g in vd.merge(hubcols, on="grid_cell_id").groupby("year"):
            for col in VD_COLS:
                r = tm_row(str(y), g, g, col)
                rows.append(r)
    pd.DataFrame(rows).to_csv(out / "C1_turku_vs_mariehamn.csv", index=False)

    # ---------- C2. NO2 decay from Turku ----------
    bands = [(0, 10), (10, 30), (30, 50), (50, 100)]
    rows = []

    def decay(label, df, v="no2_mean_t", dcol="dist_Turku_km"):
        r = {"period": label}
        for lo, hi in bands:
            s = df.loc[(df[dcol] > lo) & (df[dcol] <= hi), v]
            r[f"mean_{lo}_{hi}km"] = s.mean()
            r[f"n_{lo}_{hi}km"] = int(s.notna().sum())
        cl = df[df[dcol] <= 100].groupby("grid_cell_id").agg(d=(dcol, "first"), v=(v, "mean")).dropna()
        rho, p = stats.spearmanr(cl.d, cl.v) if len(cl) > 3 else (np.nan, np.nan)
        r.update({"spearman_cells_dist_vs_no2": rho, "p_cells": p, "n_cells": len(cl), "near_over_far_ratio": r["mean_0_10km"] / r["mean_50_100km"] if r["mean_50_100km"] else np.nan})
        return r

    a315["dist_Turku_km"] = hav_km(a315.grid_centroid_lat.values, a315.grid_centroid_lon.values, *HUBS["Turku"])
    a315_all = arch315.copy()
    a315_all["dist_Turku_km"] = hav_km(a315_all.grid_centroid_lat.values, a315_all.grid_centroid_lon.values, *HUBS["Turku"])
    rows.append(decay("2023 archived (315 panel, all cells)", a315_all))
    if "no2_mean_t" in present:
        for y, g in new.groupby("year"):
            rows.append(decay(str(y), g))
            gs = g[g.month.between(4, 9)]
            rows.append(decay(f"{y} Apr-Sep", gs))
    pd.DataFrame(rows).to_csv(out / "C2_no2_decay_from_turku.csv", index=False)

    # ---------- C3. distance to nearest hub vs variables (cell level) ----------
    rows = []
    for v in present:
        for y, g in new.groupby("year"):
            cy = cell_year(g, v, SEASON[v]).merge(cells[["grid_cell_id", "dist_nearest_hub_km"]], on="grid_cell_id").dropna()
            if len(cy) > 5:
                rho, p = stats.spearmanr(cy.dist_nearest_hub_km, cy[v])
                rows.append({"variable": v, "year": y, "season": SEASON[v], "n_cells": len(cy), "spearman_rho": rho, "p": p})
    if len(vd):
        for y, g in vd.merge(cells[["grid_cell_id", "dist_nearest_hub_km"]], on="grid_cell_id").groupby("year"):
            for col in VD_COLS:
                gg = g.dropna(subset=[col])
                rho, p = stats.spearmanr(gg.dist_nearest_hub_km, gg[col])
                rows.append({"variable": col, "year": y, "season": "annual", "n_cells": len(gg), "spearman_rho": rho, "p": p})
    pd.DataFrame(rows).to_csv(out / "C3_distance_correlations.csv", index=False)

    # ---------- C4. vessel density vs NO2 ----------
    rows = []
    if len(vd) and "no2_mean_t" in present:
        for y, g in new.groupby("year"):
            cy = cell_year(g, "no2_mean_t").merge(vd[vd.year == y], on=["grid_cell_id", "year"]).merge(cells[["grid_cell_id", "zone"]], on="grid_cell_id")
            for col in VD_COLS:
                gg = cy.dropna(subset=[col, "no2_mean_t"])
                if len(gg) > 5:
                    rho, p = stats.spearmanr(gg[col], gg.no2_mean_t)
                    rows.append({"year": y, "vessel_measure": col, "zone": "all", "n_cells": len(gg), "spearman_rho": rho, "p": p})
                for z, gz in gg.groupby("zone"):
                    if len(gz) > 5:
                        rho, p = stats.spearmanr(gz[col], gz.no2_mean_t)
                        rows.append({"year": y, "vessel_measure": col, "zone": z, "n_cells": len(gz), "spearman_rho": rho, "p": p})
    pd.DataFrame(rows).to_csv(out / "C4_vessel_vs_no2.csv", index=False)

    # ---------- D. five-year change per zone ----------
    rows = []
    for v in present:
        lo, hi = SEASON[v]
        zm = new[new.month.between(lo, hi)].groupby(["zone", "year", "month"])[v].mean().reset_index()
        for z, g in zm.groupby("zone"):
            yr = g.groupby("year")[v].mean()
            sk = seasonal_kendall(g, v)
            r = {"variable": v, "zone": z, "season": f"{lo}-{hi}", **{f"mean_{y}": yr.get(y, np.nan) for y in range(2021, 2026)}}
            first, last = yr.dropna().index.min() if yr.notna().any() else None, yr.dropna().index.max() if yr.notna().any() else None
            r["pct_change_first_to_last"] = 100 * (yr[last] - yr[first]) / abs(yr[first]) if first is not None and first != last and yr[first] else np.nan
            r["years_used"] = f"{first}-{last}"
            r.update(sk)
            r["sen_slope_pct_of_mean_per_year"] = 100 * sk["sen_slope_per_year"] / abs(yr.mean()) if yr.mean() else np.nan
            rows.append(r)
    if len(vd):
        vz = vd.merge(cells[["grid_cell_id", "zone"]], on="grid_cell_id")
        for col in VD_COLS:
            for z, g in vz.groupby("zone"):
                yr = g.groupby("year")[col].mean()
                ts = stats.theilslopes(yr.values, yr.index.values) if yr.notna().sum() > 2 else (np.nan,)
                kt = stats.kendalltau(yr.index.values, yr.values) if yr.notna().sum() > 2 else (np.nan, np.nan)
                rows.append({"variable": col, "zone": z, "season": "annual", **{f"mean_{y}": yr.get(y, np.nan) for y in range(2021, 2026)},
                             "pct_change_first_to_last": 100 * (yr.iloc[-1] - yr.iloc[0]) / yr.iloc[0] if yr.iloc[0] else np.nan, "years_used": f"{yr.index.min()}-{yr.index.max()}",
                             "sen_slope_per_year": ts[0], "p": kt[1], "sen_slope_pct_of_mean_per_year": 100 * ts[0] / yr.mean() if yr.mean() else np.nan})
    pd.DataFrame(rows).to_csv(out / "D_five_year_change.csv", index=False)

    # ---------- E. NO2 by processor epoch ----------
    rows = []
    if "no2_mean_t" in present:
        for name, s, e in NO2_EPOCHS:
            g = new[(new.week_start_utc >= pd.Timestamp(s, tz="UTC")) & (new.week_start_utc < pd.Timestamp(e, tz="UTC"))]
            for z, gz in g.groupby("zone"):
                rows.append({"epoch": name, "start": s, "end": e, "zone": z, "no2_mean": gz.no2_mean_t.mean(), "no2_median": gz.no2_mean_t.median(),
                             "months": ",".join(map(str, sorted(gz.month.unique()))), "n": int(gz.no2_mean_t.notna().sum())})
    pd.DataFrame(rows).to_csv(out / "E_no2_processor_epochs.csv", index=False)

    meta = {"years_available_per_source": avail, "variables": present, "vessel_density_years": sorted(vd.year.unique().tolist()) if len(vd) else [],
            "n_cells": int(len(cells)), "zones": cells.zone.value_counts().to_dict()}
    (out / "comparison_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
