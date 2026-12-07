"""Autocorrelation-robust NO2 tests on the four-hub grid (Stockholm, Turku, Naantali, Mariehamn).

Same conventions as scripts/ingest_2021_2025/robust_stats.py:
  * unit = cell-season mean (Apr-Sep, log NO2), one value per cell and year;
  * cluster-robust SEs by spatial block (0.5 deg lon x 0.25 deg lat), t with G-1 df;
  * block-size sensitivity (1.0 x 0.5, 2.0 x 1.0).
Added here:
  * wild cluster bootstrap p-values (restricted, Webb 6-point weights, 1999 reps): reliable when
    the number of clusters is small or the regressor varies in few clusters (Cameron,
    Gelbach & Miller 2008; Webb 2023);
  * hub-vs-hub tests on distance-decay slopes;
  * NO2 vs vessel density with distance to the nearest hub as a control (vessel density also
    rises toward ports, so without it an urban gradient can pass for a vessel effect);
  * monthly within-cell test: does NO2 rise in months when the same cell has more ships?

Tests
  H1  per-hub NO2 decay with distance (0-120 km), %/10 km, per year and pooled (year FE)
  H2  hub-vs-hub comparison of decay slopes (regions: Stockholm / Turku+Naantali / Mariehamn)
  H3  near-hub (<=15 km) vs ring (60-120 km) NO2 ratio per hub, with wild bootstrap
  H4  NO2 vs vessel density, cross-section (region FE + year FE, +/- distance control)
  H5  NO2 vs vessel density, monthly within-cell (cell FE + year-month FE)
  H6  hub enhancement by year and its trend (year-means test, df = 3)
  H7  block-size sensitivity of H1/H2/H4
  H8  Moran's I of residuals (2023)

Output: <run-dir>/analysis/robust/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ingest_2021_2025"))
from build_panel_extended import HUBS  # noqa: E402
from robust_stats import fit, morans_i  # noqa: E402

SEASON = (4, 9)
NEAR_KM, RING = 15.0, (60.0, 120.0)
RADIUS_KM, EXCL_KM = 120.0, 30.0
BLOCKS = [(0.5, 0.25), (1.0, 0.5), (2.0, 1.0)]
NBOOT = 1999
RNG = np.random.default_rng(20261206)
REGION_OF_HUB = {"Stockholm": "Stockholm", "Turku": "Turku", "Naantali": "Turku", "Mariehamn": "Mariehamn"}


# ---------------------------------------------------------------- wild cluster bootstrap
def _cluster_t(X, y, gidx, G, XtXi, j):
    b = XtXi @ (X.T @ y)
    u = y - X @ b
    S = np.zeros((G, X.shape[1]))
    np.add.at(S, gidx, X * u[:, None])
    n, k = X.shape
    c = G / (G - 1) * (n - 1) / (n - k)
    V = c * XtXi @ (S.T @ S) @ XtXi
    return b[j], np.sqrt(V[j, j])


def wild_p(y, X, groups, j=1, B=None):
    """Restricted wild cluster bootstrap p-value for H0: beta_j = 0 (X includes constant)."""
    B = NBOOT if B is None else B
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y, X, g = y[ok], X[ok], np.asarray(groups)[ok]
    gidx, uniq = pd.factorize(g)
    G = len(uniq)
    if G < 3:
        return np.nan
    XtXi = np.linalg.pinv(X.T @ X)
    b0, s0 = _cluster_t(X, y, gidx, G, XtXi, j)
    t0 = b0 / s0
    Xr = np.delete(X, j, axis=1)
    br = np.linalg.lstsq(Xr, y, rcond=None)[0]
    yhat, ur = Xr @ br, y - Xr @ br
    webb = np.array([-np.sqrt(1.5), -1, -np.sqrt(0.5), np.sqrt(0.5), 1, np.sqrt(1.5)])
    ts = np.empty(B)
    for i in range(B):
        w = RNG.choice(webb, size=G)[gidx]
        bb, ss = _cluster_t(X, yhat + ur * w, gidx, G, XtXi, j)
        ts[i] = bb / ss
    return float((np.abs(ts) >= abs(t0)).mean())


def design(df, cols, fe=()):
    parts = [df[cols].astype(float)]
    for f in fe:
        parts.append(pd.get_dummies(df[f], prefix=f, drop_first=True).astype(float))
    return pd.concat(parts, axis=1)


def run_fit(df, ycol, cols, fe, block_col="block", wild=True):
    """fit() from robust_stats (first column of cols is tested) + wild bootstrap p."""
    X = design(df, cols, fe)
    y = df[ycol].values.astype(float)
    r = fit(y, X.values, df[block_col].values)
    Xc = np.c_[np.ones(len(X)), X.values]
    r["p_wild"] = wild_p(y, Xc, df[block_col].values) if wild else np.nan
    return {k: v for k, v in r.items() if k not in ("resid", "ok")}, r


def blocks(df, bl, bt):
    return np.floor(df.grid_centroid_lon / bl).astype(int).astype(str) + "_" + np.floor(df.grid_centroid_lat / bt).astype(int).astype(str)


def main() -> None:
    global NBOOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--nboot", type=int, default=NBOOT)
    a = ap.parse_args()
    NBOOT = a.nboot
    run = a.run_dir
    out = run / "analysis" / "robust"
    out.mkdir(parents=True, exist_ok=True)

    g = pd.read_csv(run / "inputs" / "grid_cells.csv")
    g["block"] = blocks(g, *BLOCKS[0])
    # 3-region assignment (Naantali merged into Turku; 11 km apart, not separable by gradients)
    rd = pd.DataFrame({r: g[[f"dist_{h}_km" for h, rr in REGION_OF_HUB.items() if rr == r]].min(axis=1) for r in ("Stockholm", "Turku", "Mariehamn")})
    g["region"], g["dist_region_km"] = rd.idxmin(axis=1), rd.min(axis=1)

    wk = pd.concat([pd.read_parquet(f) for f in sorted((run / "aux" / "no2").glob("20*.parquet"))])
    wk["week_start_utc"] = pd.to_datetime(wk.week_start_utc, utc=True)
    wk["year"], wk["month"] = wk.week_start_utc.dt.year, wk.week_start_utc.dt.month
    wk["lno2"] = np.log(wk.no2_mean_t.where(wk.no2_mean_t > 0))
    cs = wk[wk.month.between(*SEASON)].groupby(["grid_cell_id", "year"]).lno2.mean().rename("no2").reset_index()

    vd = pd.read_parquet(run / "aux" / "vessel_density" / "annual_2021_2024.parquet")
    vd["vd"], vd["vdc"] = np.log1p(vd.vd_annual_cellmean), np.log1p(vd.vd_annual_centroid)
    cs = cs.merge(vd[["grid_cell_id", "year", "vd", "vdc"]], on=["grid_cell_id", "year"], how="left").merge(g, on="grid_cell_id")
    cs.to_parquet(out / "cell_season_means.parquet", index=False)
    years = sorted(cs.year.unique())

    res = []

    def add(test, sample, period, r, **extra):
        res.append({"test": test, "sample": sample, "period": period, **r, **extra})

    # ---------------- H1 per-hub decay -----------------------------------------------
    def hub_sample(h, df):
        m = df[f"dist_{h}_km"] <= RADIUS_KM
        for o in HUBS:
            if o != h and REGION_OF_HUB[o] != REGION_OF_HUB[h]:
                m &= df[f"dist_{o}_km"] > EXCL_KM
        return df[m].assign(d10=lambda x: x[f"dist_{h}_km"] / 10)

    for h in HUBS:
        s = hub_sample(h, cs)
        for y in years:
            r, _ = run_fit(s[s.year == y], "no2", ["d10"], ())
            add("H1 NO2 decay from hub (per 10 km)", h, str(y), r, pct_per_10km=100 * (np.exp(r["coef"]) - 1))
        r, _ = run_fit(s, "no2", ["d10"], ("year",))
        add("H1 NO2 decay from hub (per 10 km)", h, "pooled (year FE)", r, pct_per_10km=100 * (np.exp(r["coef"]) - 1))
        # first 0-60 km only (plume scale), pooled
        r, _ = run_fit(s[s[f"dist_{h}_km"] <= 60], "no2", ["d10"], ("year",))
        add("H1 NO2 decay from hub, 0-60 km (per 10 km)", h, "pooled (year FE)", r, pct_per_10km=100 * (np.exp(r["coef"]) - 1))
        # sector split: west vs east of the hub (e.g. Turku: sea/archipelago west, Finnish mainland east)
        for sector, m in (("west", s.grid_centroid_lon < HUBS[h][1]), ("east", s.grid_centroid_lon >= HUBS[h][1])):
            ss = s[m]
            if ss.no2.notna().sum() > 30:
                r, _ = run_fit(ss, "no2", ["d10"], ("year",))
                add("H1 NO2 decay from hub, by sector (per 10 km)", f"{h} {sector}", "pooled (year FE)", r,
                    pct_per_10km=100 * (np.exp(r["coef"]) - 1))
        # sample of the earlier 504-cell analysis (R2): cells <= 100 km inside the old AOI
        if h == "Turku":
            old = s[(s.dist_Turku_km <= 100) & s.in_504_grid]
            r, _ = run_fit(old, "no2", ["d10"], ("year",))
            add("H1 NO2 decay from hub (per 10 km)", "Turku, old 504-cell AOI only (replicates R2)", "pooled (year FE)", r,
                pct_per_10km=100 * (np.exp(r["coef"]) - 1))

    # ---------------- H2 hub-vs-hub slope differences ---------------------------------
    rs = cs[cs.dist_region_km <= RADIUS_KM].copy()
    rs["d10"] = rs.dist_region_km / 10
    for a_, b_ in (("Stockholm", "Mariehamn"), ("Turku", "Mariehamn"), ("Stockholm", "Turku")):
        s = rs[rs.region.isin([a_, b_])].copy()
        s["isA"] = (s.region == a_).astype(float)
        s["d10_x_A"] = s.d10 * s.isA
        # tested coefficient first: slope difference (A minus B), with region intercepts + year FE
        r, _ = run_fit(s, "no2", ["d10_x_A", "d10", "isA"], ("year",))
        add("H2 decay-slope difference (A - B, log per 10 km)", f"{a_} - {b_}", "pooled (year FE)", r,
            pct_points_per_10km=100 * r["coef"])
        # level difference within 30 km of each hub
        n30 = s[s.dist_region_km <= 30]
        r, _ = run_fit(n30, "no2", ["isA"], ("year",))
        add("H2 NO2 level within 30 km (A vs B)", f"{a_} vs {b_}", "pooled (year FE)", r, ratio=float(np.exp(r["coef"])))

    # ---------------- H3 near vs ring per hub -----------------------------------------
    h3 = []
    for h in HUBS:
        s = hub_sample(h, cs)
        d = s[f"dist_{h}_km"]
        s = s[(d <= NEAR_KM) | d.between(*RING)].assign(near=lambda x: (x[f"dist_{h}_km"] <= NEAR_KM).astype(float))
        r, _ = run_fit(s, "no2", ["near"], ("year",))
        add("H3 near (<=15 km) vs ring (60-120 km)", h, "pooled (year FE)", r, ratio=float(np.exp(r["coef"])),
            n_near_blocks=int(s[s.near == 1].block.nunique()))
        for y in years:
            sy = s[s.year == y]
            h3.append({"hub": h, "year": y, "ratio_near_ring": float(np.exp(sy[sy.near == 1].no2.mean() - sy[sy.near == 0].no2.mean()))})

    # ---------------- H4 NO2 vs vessel density, cross-section --------------------------
    for v, lab in (("vd", "cell mean, 2022-2024"), ("vdc", "centroid, 2021-2024 (2021 via WMS)")):
        s = cs.dropna(subset=[v, "no2"]).copy()
        s["d10"] = s.dist_region_km / 10
        r, _ = run_fit(s, "no2", [v], ("region", "year"))
        add("H4 NO2 vs vessel density (region+year FE)", lab, "pooled", r, pct_no2_per_unit=100 * (np.exp(r["coef"]) - 1))
        r, _ = run_fit(s, "no2", [v, "d10"], ("region", "year"))
        add("H4 NO2 vs vessel density (region+year FE + distance to hub)", lab, "pooled", r, pct_no2_per_unit=100 * (np.exp(r["coef"]) - 1))
        for rg in ("Stockholm", "Turku", "Mariehamn"):
            sr = s[s.region == rg]
            r, _ = run_fit(sr, "no2", [v, "d10"], ("year",))
            add("H4 NO2 vs vessel density (year FE + distance), by region", f"{lab} | {rg}", "pooled", r,
                pct_no2_per_unit=100 * (np.exp(r["coef"]) - 1))

    # ---------------- H5 monthly within-cell ------------------------------------------
    vm = pd.read_parquet(run / "aux" / "vessel_density" / "monthly_2021_2024.parquet")
    vm["vdm"] = np.log1p(vm.vd_month_cellmean)
    nm = wk.groupby(["grid_cell_id", "year", "month"]).lno2.mean().rename("no2m").reset_index()
    pm = nm.merge(vm[["grid_cell_id", "year", "month", "vdm"]], on=["grid_cell_id", "year", "month"]).merge(g[["grid_cell_id", "block", "region"]], on="grid_cell_id")
    pm = pm[pm.month.between(*SEASON)].dropna(subset=["no2m", "vdm"])
    # two-way within transformation (cell, year-month) by alternating projections
    pm["ym"] = pm.year.astype(str) + "-" + pm.month.astype(str)
    for c in ("no2m", "vdm"):
        x = pm[c].copy()
        for _ in range(50):
            x = x - x.groupby(pm.grid_cell_id).transform("mean")
            x = x - x.groupby(pm.ym).transform("mean")
        pm[c + "_w"] = x
    r, _ = run_fit(pm, "no2m_w", ["vdm_w"], ())
    add("H5 monthly within-cell: NO2 vs vessel density (cell + year-month FE)", "all cells with monthly cell-mean vd", "2022-2024 Apr-Sep", r,
        pct_no2_per_unit=100 * (np.exp(r["coef"]) - 1), n_cells=int(pm.grid_cell_id.nunique()))
    for rg in ("Stockholm", "Turku", "Mariehamn"):
        r, _ = run_fit(pm[pm.region == rg], "no2m_w", ["vdm_w"], ())
        add("H5 monthly within-cell: NO2 vs vessel density (cell + year-month FE)", rg, "2022-2024 Apr-Sep", r,
            pct_no2_per_unit=100 * (np.exp(r["coef"]) - 1))

    tab = pd.DataFrame(res)
    tab.to_csv(out / "H1_H5_tests.csv", index=False)

    # ---------------- H6 enhancement by year + year-means trend -----------------------
    h3 = pd.DataFrame(h3)
    trends = []
    for h, d in h3.groupby("hub"):
        lr = stats.linregress(d.year, np.log(d.ratio_near_ring))
        trends.append({"hub": h, "pct_change_of_ratio_per_year": 100 * (np.exp(lr.slope) - 1), "p_df3": lr.pvalue,
                       **{f"ratio_{int(y)}": float(r_) for y, r_ in zip(d.year, d.ratio_near_ring)}})
    pd.DataFrame(trends).to_csv(out / "H6_enhancement_by_year.csv", index=False)

    # ---------------- H7 block-size sensitivity ---------------------------------------
    sens = []
    key_tests = []
    for h in HUBS:
        key_tests.append((f"H1 decay {h}", hub_sample(h, cs), "no2", ["d10"], ("year",)))
    for a_, b_ in (("Stockholm", "Mariehamn"), ("Turku", "Mariehamn"), ("Stockholm", "Turku")):
        s = rs[rs.region.isin([a_, b_])].copy()
        s["isA"] = (s.region == a_).astype(float)
        s["d10_x_A"] = s.d10 * s.isA
        key_tests.append((f"H2 slope diff {a_}-{b_}", s, "no2", ["d10_x_A", "d10", "isA"], ("year",)))
    s = cs.dropna(subset=["vd", "no2"]).assign(d10=lambda x: x.dist_region_km / 10)
    key_tests.append(("H4 NO2~vd (region+year FE)", s, "no2", ["vd"], ("region", "year")))
    key_tests.append(("H4 NO2~vd (+distance)", s, "no2", ["vd", "d10"], ("region", "year")))
    for bl, bt in BLOCKS:
        for name, s, yv, cols, fe in key_tests:
            s = s.copy()
            s["blk"] = blocks(s, bl, bt)
            r, _ = run_fit(s, yv, cols, fe, block_col="blk", wild=True)
            sens.append({"test": name, "block": f"{bl}x{bt}", "coef": r["coef"], "p_cluster": r["p_cluster"],
                         "p_wild": r["p_wild"], "n_blocks": r["n_blocks"]})
    sens = pd.DataFrame(sens)
    sens.to_csv(out / "H7_block_size_sensitivity.csv", index=False)

    # ---------------- H8 Moran's I (2023 residuals of decay-by-region model) ---------
    d = rs[rs.year == 2023].dropna(subset=["no2"])
    X = design(d.assign(d10=d.d10), ["d10"], ("region",)).values
    rr = fit(d.no2.values, X, d.block.values)
    I0, p0 = morans_i(d.no2.values, d.grid_centroid_lat.values, d.grid_centroid_lon.values, perms=199)
    I1, p1 = morans_i(rr["resid"], d.grid_centroid_lat.values[rr["ok"]], d.grid_centroid_lon.values[rr["ok"]], perms=199)
    mor = {"year": 2023, "n_cells": int(len(d)), "morans_I_no2": I0, "p": p0, "morans_I_resid_after_region_distance": I1, "p_resid": p1}

    meta = {"season_months": SEASON, "near_km": NEAR_KM, "ring_km": RING, "radius_km": RADIUS_KM, "exclude_other_hub_km": EXCL_KM,
            "blocks": BLOCKS, "n_blocks_base": int(g.block.nunique()), "wild_bootstrap": {"weights": "Webb 6-point", "reps": NBOOT, "restricted": True},
            "n_cells": int(g.shape[0]), "years": [int(y) for y in years], "morans_i": mor}
    (out / "robust_meta.json").write_text(json.dumps(meta, indent=2, default=float))

    pd.set_option("display.width", 260)
    cols = ["test", "sample", "period", "coef", "p_cluster", "p_wild", "n", "n_blocks", "pct_per_10km", "pct_points_per_10km", "ratio", "pct_no2_per_unit"]
    show = tab[~tab.period.str.match(r"^\d{4}$")]
    print(show[[c for c in cols if c in show.columns]].round(4).to_string())
    print(pd.DataFrame(trends).round(3).to_string())
    print(sens.pivot_table(index="test", columns="block", values=["p_cluster", "p_wild"]).round(4).to_string())
    print(json.dumps(mor, default=float))


if __name__ == "__main__":
    main()
