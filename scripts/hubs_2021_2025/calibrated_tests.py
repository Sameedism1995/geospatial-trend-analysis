"""Simulation-calibrated p-values for the cross-sectional NO2 tests (H1-H4).

Why: model_checks.py (M3) showed that, with the spatial correlation actually present in the data
(exponential correlation length ~32 km), the block-clustered t-tests and the wild cluster
bootstrap reject a true null far more often than 5% for distance-decay and level tests.
Smooth random NO2 fields contain chance gradients at the 100 km scale.

Method (parametric spatial bootstrap / Monte Carlo test):
  1. Null model: Gaussian random field on the real 3,168 cells.
     - Exponential correlation with length L, fitted to the real 2023 residual correlogram.
     - A persistent cell component plus independent yearly components, with variance shares
       from the data.
     - Same missing-data pattern as the real data.
     - No hub effect.
  2. Run every test design on N simulated fields and keep |t| (block-clustered t,
     0.5 x 0.25 deg blocks).
  3. Calibrated p = (1 + #{|t_sim| >= |t_obs|}) / (N + 1).
  Sensitivity: L x 1.5 (a smoother, more conservative null).
Only the tested statistic changes; the estimates are the ones in H1_H5_tests.csv.

Output: <run-dir>/analysis/model_checks/M5_calibrated_pvalues.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ingest_2021_2025"))
import robust_hubs as rh  # noqa: E402
from build_panel_extended import HUBS  # noqa: E402
from model_checks import correlogram, hub_sample, km_xy  # noqa: E402

RNG = np.random.default_rng(11)


def tests_for(df):
    """All cross-sectional designs: name -> (sample, cols, fe). First col is tested."""
    T = {}
    for h in HUBS:
        s = hub_sample(h, df).assign(d10=lambda x, h=h: x[f"dist_{h}_km"] / 10)
        T[f"H1 decay 0-120 km | {h}"] = (s, ["d10"], ("year",))
        T[f"H1 decay 0-60 km | {h}"] = (s[s[f"dist_{h}_km"] <= 60], ["d10"], ("year",))
        T[f"H1 decay west | {h}"] = (s[s.grid_centroid_lon < HUBS[h][1]], ["d10"], ("year",))
        T[f"H1 decay east | {h}"] = (s[s.grid_centroid_lon >= HUBS[h][1]], ["d10"], ("year",))
        d = s[f"dist_{h}_km"]
        T[f"H3 near vs ring | {h}"] = (s[(d <= rh.NEAR_KM) | d.between(*rh.RING)].assign(
            near=lambda x, h=h: (x[f"dist_{h}_km"] <= rh.NEAR_KM).astype(float)), ["near"], ("year",))
    rs = df[df.dist_region_km <= rh.RADIUS_KM].assign(d10=lambda x: x.dist_region_km / 10)
    for a_, b_ in (("Stockholm", "Mariehamn"), ("Turku", "Mariehamn"), ("Stockholm", "Turku")):
        s = rs[rs.region.isin([a_, b_])].assign(isA=lambda x, a_=a_: (x.region == a_).astype(float))
        s = s.assign(d10_x_A=s.d10 * s.isA)
        T[f"H2 slope difference | {a_} - {b_}"] = (s, ["d10_x_A", "d10", "isA"], ("year",))
        T[f"H2 level within 30 km | {a_} vs {b_}"] = (s[s.dist_region_km <= 30], ["isA"], ("year",))
    v = df.dropna(subset=["vd"]).assign(d10=lambda x: x.dist_region_km / 10)  # all cells, as in robust_hubs H4
    T["H4 NO2 ~ vessel density | region+year FE"] = (v, ["vd"], ("region", "year"))
    T["H4 NO2 ~ vessel density | + distance"] = (v, ["vd", "d10"], ("region", "year"))
    return T


class Prepared:
    """Precompute X, (X'X)^-1 and block index per test so each simulation only needs y."""

    def __init__(self, df):
        self.items = {}
        for name, (s, cols, fe) in tests_for(df).items():
            X = rh.design(s, cols, fe)
            Xc = np.c_[np.ones(len(X)), X.values]
            ok = np.all(np.isfinite(Xc), axis=1)
            gidx, uq = pd.factorize(s.block.values)
            self.items[name] = {"rows": s.index.values, "X": Xc, "ok": ok, "gidx": gidx, "G": len(uq)}

    def tstats(self, y_full):
        out = {}
        for name, it in self.items.items():
            y = y_full[it["rows"]]
            ok = it["ok"] & np.isfinite(y)
            X, g = it["X"][ok], it["gidx"][ok]
            g2, uq = pd.factorize(g)
            XtXi = np.linalg.pinv(X.T @ X)
            b, se = rh._cluster_t(X, y[ok], g2, len(uq), XtXi, 1)
            out[name] = (b, b / se, len(uq))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--nsim", type=int, default=1000)
    a = ap.parse_args()
    run = a.run_dir
    out = run / "analysis" / "model_checks"
    out.mkdir(parents=True, exist_ok=True)

    cs = pd.read_parquet(run / "analysis/robust/cell_season_means.parquet").reset_index(drop=True)
    _, L = correlogram(cs)
    prep = Prepared(cs)
    obs = prep.tstats(cs.no2.values.astype(float))

    g = pd.read_csv(run / "inputs/grid_cells.csv")
    xy = km_xy(g.grid_centroid_lat.values, g.grid_centroid_lon.values)
    D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    rs = cs[cs.dist_region_km <= rh.RADIUS_KM].dropna(subset=["no2"])
    dev = rs.no2 - rs.groupby("year").no2.transform("mean")
    v_cell = dev.groupby(rs.grid_cell_id).mean().var()
    v_year = (dev - dev.groupby(rs.grid_cell_id).transform("mean")).var()
    years = sorted(cs.year.unique())
    pidx = pd.Series(np.arange(len(g)), index=g.grid_cell_id).loc[cs.grid_cell_id].values
    yidx = cs.year.map({y: i for i, y in enumerate(years)}).values
    present = cs.no2.notna().values

    rows = []
    meta = {"L_km_fitted": L, "nsim": a.nsim, "v_cell": float(v_cell), "v_year": float(v_year)}
    for lab, Lk in (("L fitted", L), ("L x 1.5", 1.5 * L)):
        C = np.linalg.cholesky(np.exp(-D / Lk) + 1e-8 * np.eye(len(g)))
        sims = {k: [] for k in obs}
        t0 = time.time()
        for i in range(a.nsim):
            aa = C @ RNG.standard_normal(len(g)) * np.sqrt(v_cell)
            ee = (C @ RNG.standard_normal((len(g), len(years)))) * np.sqrt(v_year)
            y = aa[pidx] + ee[pidx, yidx]
            y[~present] = np.nan
            for k, (_, t, _) in prep.tstats(y).items():
                sims[k].append(t)
            if i % 200 == 0:
                print(f"  {lab}: sim {i}/{a.nsim} {time.time() - t0:.0f}s", flush=True)
        for k, (b, t, G) in obs.items():
            ts = np.abs(np.asarray(sims[k]))
            rows.append({"test": k.split(" | ")[0], "sample": k.split(" | ")[1], "null_model": lab, "coef": b, "t_obs": t,
                         "n_blocks": G, "p_calibrated": (1 + (ts >= abs(t)).sum()) / (len(ts) + 1),
                         "t_crit_95_calibrated": float(np.quantile(ts, 0.95))})
    res = pd.DataFrame(rows)
    wide = res.pivot_table(index=["test", "sample"], columns="null_model", values=["p_calibrated", "t_crit_95_calibrated"])
    wide.columns = [f"{a_}__{b_}" for a_, b_ in wide.columns]
    wide = res[res.null_model == "L fitted"][["test", "sample", "coef", "t_obs", "n_blocks"]].merge(wide.reset_index(), on=["test", "sample"])
    wide.to_csv(out / "M5_calibrated_pvalues.csv", index=False)
    (out / "M5_meta.json").write_text(json.dumps(meta, indent=2, default=float))
    pd.set_option("display.width", 250)
    print(wide.round(4).to_string())


if __name__ == "__main__":
    main()
