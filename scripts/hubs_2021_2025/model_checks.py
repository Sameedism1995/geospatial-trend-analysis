"""Audit of the statistical models used in robust_hubs.py / weekday_weekend.py.

M1  Implementation: the cluster-robust SE in robust_hubs._cluster_t equals statsmodels' CR1 SE.
M2  Implementation: the two-way within transformation (alternating projections, 50 sweeps) used
    for H5 gives the same coefficient as an explicit least-squares fit with cell and
    year-month dummies (sparse LSQR).
M3  Calibration under the null (the key check). Spatial autocorrelation that extends beyond one
    0.5 x 0.25 deg block can make block-clustered tests reject too often.
    - Estimate the spatial correlogram of the real 2023 residuals (after region + distance).
    - Fit an exponential correlation exp(-d / L) to it.
    - Simulate NO2-like fields on the real 3,168 cells with that L: a persistent cell component plus
      a yearly component, with variance shares taken from the data. They contain NO hub effect.
    - Run the real test designs on them (H1 Stockholm decay, H1 Turku decay, H3 Turku near vs
      ring, H2 Stockholm vs Turku level, H4 vessel density + distance).
    - Report how often p < 0.05 (should be ~5%) for the cluster t (G-1 df) and the wild
      bootstrap, at each block size.
M4  Weekly-cycle test: HAC (Newey-West, 7 lags over valid rows) vs SEs clustered by ISO week and by
    month, and a placebo: the same model with each weekday in turn labelled 'Sunday'.

Output: <run-dir>/analysis/model_checks/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.optimize import curve_fit
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import lsqr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ingest_2021_2025"))
import robust_hubs as rh  # noqa: E402
from build_panel_extended import HUBS  # noqa: E402
from robust_stats import fit  # noqa: E402
from weekday_weekend import add_daytype, holiday_set, hub_series, load_daily  # noqa: E402


def hub_sample(h, df):
    """Same selection as robust_hubs.main().hub_sample: cells <= 120 km from hub h, excluding cells
    within 30 km of a hub in another region."""
    m = df[f"dist_{h}_km"] <= rh.RADIUS_KM
    for o in HUBS:
        if o != h and rh.REGION_OF_HUB[o] != rh.REGION_OF_HUB[h]:
            m &= df[f"dist_{o}_km"] > rh.EXCL_KM
    return df[m]

RNG = np.random.default_rng(7)


def km_xy(lat, lon):
    return np.c_[np.radians(lon) * 6371 * np.cos(np.radians(60.0)), np.radians(lat) * 6371]


def load_cs(run):
    cs = pd.read_parquet(run / "analysis/robust/cell_season_means.parquet")
    return cs


def m1_cluster_se(cs):
    s = hub_sample("Stockholm", cs).assign(d10=lambda x: x.dist_Stockholm_km / 10).dropna(subset=["no2"])
    X = rh.design(s, ["d10"], ("year",))
    Xc = np.c_[np.ones(len(X)), X.values]
    gidx, uq = pd.factorize(s.block)
    b, se = rh._cluster_t(Xc, s.no2.values, gidx, len(uq), np.linalg.pinv(Xc.T @ Xc), 1)
    r = fit(s.no2.values, X.values, s.block.values)
    return {"coef_own": b, "coef_statsmodels": r["coef"], "se_own": se, "se_statsmodels": r["se_cluster"],
            "rel_diff_se": abs(se - r["se_cluster"]) / r["se_cluster"]}


def m2_within(run, cs):
    wk = pd.concat([pd.read_parquet(f) for f in sorted((run / "aux" / "no2").glob("20*.parquet"))])
    wk["week_start_utc"] = pd.to_datetime(wk.week_start_utc, utc=True)
    wk["year"], wk["month"] = wk.week_start_utc.dt.year, wk.week_start_utc.dt.month
    wk["lno2"] = np.log(wk.no2_mean_t.where(wk.no2_mean_t > 0))
    vm = pd.read_parquet(run / "aux" / "vessel_density" / "monthly_2021_2024.parquet")
    vm["vdm"] = np.log1p(vm.vd_month_cellmean)
    nm = wk.groupby(["grid_cell_id", "year", "month"]).lno2.mean().rename("no2m").reset_index()
    pm = nm.merge(vm[["grid_cell_id", "year", "month", "vdm"]], on=["grid_cell_id", "year", "month"])
    pm = pm[pm.month.between(4, 9)].dropna(subset=["no2m", "vdm"]).reset_index(drop=True)
    pm["ym"] = pm.year.astype(str) + "-" + pm.month.astype(str)
    w = {}
    for c in ("no2m", "vdm"):
        x = pm[c].copy()
        for _ in range(50):
            x = x - x.groupby(pm.grid_cell_id).transform("mean")
            x = x - x.groupby(pm.ym).transform("mean")
        w[c] = x.values
    b_ap = float(np.dot(w["vdm"], w["no2m"]) / np.dot(w["vdm"], w["vdm"]))
    ci, _ = pd.factorize(pm.grid_cell_id)
    yi, _ = pd.factorize(pm.ym)
    n = len(pm)
    D1 = csr_matrix((np.ones(n), (np.arange(n), ci)))
    D2 = csr_matrix((np.ones(n), (np.arange(n), yi)))[:, 1:]
    X = hstack([csr_matrix(pm.vdm.values[:, None]), D1, D2]).tocsr()
    sol = lsqr(X, pm.no2m.values, atol=1e-12, btol=1e-12, iter_lim=20000)[0]
    return {"coef_alternating_projections": b_ap, "coef_dummy_lsqr": float(sol[0]), "n": n,
            "abs_diff": abs(b_ap - float(sol[0]))}


def correlogram(cs):
    rs = cs[(cs.year == 2023) & (cs.dist_region_km <= rh.RADIUS_KM)].dropna(subset=["no2"]).copy()
    rs["d10"] = rs.dist_region_km / 10
    X = rh.design(rs, ["d10"], ("region",))
    r = fit(rs.no2.values, X.values, rs.block.values)
    e = np.asarray(r["resid"])
    xy = km_xy(rs.grid_centroid_lat.values[r["ok"]], rs.grid_centroid_lon.values[r["ok"]])
    D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    z = (e - e.mean()) / e.std()
    bins = np.arange(0, 205, 10)
    out = []
    iu = np.triu_indices(len(z), 1)
    dd, pp = D[iu], (z[:, None] * z[None])[iu]
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (dd >= lo) & (dd < hi)
        out.append({"d_km": (lo + hi) / 2, "corr": float(pp[m].mean()), "pairs": int(m.sum())})
    cg = pd.DataFrame(out)
    (L,), _ = curve_fit(lambda d, L: np.exp(-d / L), cg.d_km, cg["corr"], p0=[50])
    return cg, float(L)


def m3_null_sims(run, cs, L, nsim, B):
    g = pd.read_csv(run / "inputs/grid_cells.csv")
    xy = km_xy(g.grid_centroid_lat.values, g.grid_centroid_lon.values)
    D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    C = np.linalg.cholesky(np.exp(-D / L) + 1e-8 * np.eye(len(g)))
    # variance shares: persistent cell part vs yearly part, from the real cell-year residuals
    rs = cs[cs.dist_region_km <= rh.RADIUS_KM].dropna(subset=["no2"])
    dev = rs.no2 - rs.groupby("year").no2.transform("mean")
    v_cell = dev.groupby(rs.grid_cell_id).mean().var()
    v_year = (dev - dev.groupby(rs.grid_cell_id).transform("mean")).var()
    years = sorted(cs.year.unique())
    base = cs[["grid_cell_id", "year", "grid_centroid_lat", "grid_centroid_lon", "block", "region", "dist_region_km", "vd",
               *[f"dist_{h}_km" for h in HUBS]]].copy()
    pos = pd.Series(np.arange(len(g)), index=g.grid_cell_id)
    pidx = pos.loc[base.grid_cell_id].values
    yidx = base.year.map({y: i for i, y in enumerate(years)}).values
    present = cs.no2.notna().values

    def designs(df):
        tests = {}
        for h in ("Stockholm", "Turku"):
            s = hub_sample(h, df).assign(d10=lambda x: x[f"dist_{h}_km"] / 10)
            tests[f"H1 decay {h}"] = (s, ["d10"], ("year",))
        s = hub_sample("Turku", df)
        d = s.dist_Turku_km
        tests["H3 Turku near vs ring"] = (s[(d <= rh.NEAR_KM) | d.between(*rh.RING)].assign(near=lambda x: (x.dist_Turku_km <= rh.NEAR_KM).astype(float)), ["near"], ("year",))
        s = df[(df.dist_region_km <= 30) & df.region.isin(["Stockholm", "Turku"])].assign(isA=lambda x: (x.region == "Stockholm").astype(float))
        tests["H2 level Stockholm vs Turku"] = (s, ["isA"], ("year",))
        s = df.dropna(subset=["vd"]).assign(d10=lambda x: x.dist_region_km / 10)
        s = s[s.dist_region_km <= rh.RADIUS_KM]
        tests["H4 vd + distance"] = (s, ["vd", "d10"], ("region", "year"))
        return tests

    rh.NBOOT = B
    rows = []
    t0 = time.time()
    for k in range(nsim):
        a = C @ RNG.standard_normal(len(g)) * np.sqrt(v_cell)
        e = (C @ RNG.standard_normal((len(g), len(years)))) * np.sqrt(v_year)
        df = base.copy()
        df["no2"] = a[pidx] + e[pidx, yidx]
        df.loc[~present, "no2"] = np.nan
        for name, (s, cols, fe) in designs(df).items():
            for bl, bt in rh.BLOCKS:
                s2 = s.assign(blk=rh.blocks(s, bl, bt))
                r, _ = rh.run_fit(s2, "no2", cols, fe, block_col="blk", wild=True)
                rows.append({"sim": k, "test": name, "block": f"{bl}x{bt}", "p_cluster": r["p_cluster"], "p_wild": r["p_wild"],
                             "p_naive": r["p_naive"], "n_blocks": r["n_blocks"]})
        if k % 25 == 0:
            print(f"  sim {k}/{nsim} {time.time() - t0:.0f}s", flush=True)
    sims = pd.DataFrame(rows)
    size = sims.groupby(["test", "block"]).agg(
        reject_naive=("p_naive", lambda p: (p < 0.05).mean()),
        reject_cluster=("p_cluster", lambda p: (p < 0.05).mean()),
        reject_wild=("p_wild", lambda p: (p < 0.05).mean()),
        n_blocks=("n_blocks", "median")).reset_index()
    return sims, size, {"v_cell": float(v_cell), "v_year": float(v_year)}


def m4_weekly(run):
    d = load_daily(run)
    g = pd.read_csv(run / "inputs/grid_cells.csv")
    wind = pd.read_parquet(run / "aux/era5_hub_wind/hub_wind_daily.parquet")
    wind["date"] = pd.to_datetime(wind["date"])
    years = sorted(d.date.dt.year.unique())
    rows = []
    for hub in HUBS:
        s = hub_series(d, g, hub, "nrti", "ring60_120")
        s = add_daytype(s, holiday_set("SE" if hub == "Stockholm" else "FI", years))
        s = s.merge(wind.loc[wind.hub == hub, ["date", "wind_speed_10m"]], on="date").dropna(subset=["wind_speed_10m"])
        s = s[s.month.between(4, 9) & (s.daytype != "holiday")].copy()
        s["dow"] = s.date.dt.day_of_week
        for k, name in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]):
            x = s.assign(target=(s.dow == k).astype(float))
            m = smf.ols("delta ~ target + C(month) + C(year) + wind_speed_10m", data=x)
            fits = {"hac7": m.fit(cov_type="HAC", cov_kwds={"maxlags": 7}),
                    "week_cluster": m.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(x.week)[0]}),
                    "month_cluster": m.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(x.year.astype(str) + "-" + x.month.astype(str))[0]})}
            rows.append({"hub": hub, "day_vs_rest": name, "coef_umol": fits["hac7"].params["target"],
                         **{f"p_{k_}": f_.pvalues["target"] for k_, f_ in fits.items()}, "n": int(fits["hac7"].nobs)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--nsim", type=int, default=200)
    ap.add_argument("--wild-reps", type=int, default=199)
    a = ap.parse_args()
    run = a.run_dir
    out = run / "analysis" / "model_checks"
    out.mkdir(parents=True, exist_ok=True)
    cs = load_cs(run)
    g = pd.read_csv(run / "inputs/grid_cells.csv")
    g["block"] = rh.blocks(g, *rh.BLOCKS[0])
    rd = pd.DataFrame({r: g[[f"dist_{h}_km" for h, rr in rh.REGION_OF_HUB.items() if rr == r]].min(axis=1) for r in ("Stockholm", "Turku", "Mariehamn")})
    meta = {}
    meta["M1_cluster_se"] = m1_cluster_se(cs)
    print("M1", meta["M1_cluster_se"], flush=True)
    meta["M2_within"] = m2_within(run, cs)
    print("M2", meta["M2_within"], flush=True)
    cg, L = correlogram(cs)
    cg.to_csv(out / "M3_residual_correlogram_2023.csv", index=False)
    meta["M3_corr_length_km"] = L
    print("M3 correlogram\n", cg.head(12).round(3).to_string(), "\n L =", round(L, 1), "km", flush=True)
    sims, size, var = m3_null_sims(run, cs, L, a.nsim, a.wild_reps)
    meta["M3_variance_components"] = var
    meta["M3_nsim"], meta["M3_wild_reps"] = a.nsim, a.wild_reps
    sims.to_csv(out / "M3_null_simulations.csv", index=False)
    size.to_csv(out / "M3_false_positive_rates.csv", index=False)
    print(size.round(3).to_string(), flush=True)
    wk = m4_weekly(run)
    wk.to_csv(out / "M4_weekly_placebo_and_se.csv", index=False)
    print(wk.round(4).to_string(), flush=True)
    (out / "model_checks_meta.json").write_text(json.dumps(meta, indent=2, default=float))


if __name__ == "__main__":
    main()
