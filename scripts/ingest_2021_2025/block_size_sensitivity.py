"""Sensitivity of headline cross-sectional p-values to cluster block size (0.5x0.25 deg baseline vs 1.0x0.5 and 2.0x1.0)."""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from robust_stats import fit  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--run-dir", type=Path, required=True); a = ap.parse_args()
d = a.run_dir / "comparison" / "robust"
cs = pd.read_parquet(d / "cell_season_means.parquet")
yfe = lambda x: pd.get_dummies(x.year, prefix="y", drop_first=True).astype(float)
rows = []
for bl, bt in [(0.5, 0.25), (1.0, 0.5), (2.0, 1.0)]:
    c = cs.copy()
    c["blk"] = (np.floor(c.grid_centroid_lon / bl)).astype(int).astype(str) + "_" + (np.floor(c.grid_centroid_lat / bt)).astype(int).astype(str)
    tm = c[c.nearest_hub.isin(["Turku", "Mariehamn"])].assign(turku=lambda x: (x.nearest_hub == "Turku").astype(float))  # same sample as R1
    for v in ["no2", "vd", "vdw", "ndti_m"]:
        s = tm.dropna(subset=[v]); s = s.loc[:, ~s.columns.duplicated()]
        X = pd.concat([s[["turku"]], yfe(s)], axis=1).values
        r = fit(s[v].values, X, s.blk); rows.append({"test": "Turku vs Mariehamn (pooled, year FE)", "var": v, "block": f"{bl}x{bt}", **{k: r[k] for k in ("coef", "p_cluster", "n_blocks")}})
    t = c[c.dist_Turku_km <= 100].assign(d10=lambda x: x.dist_Turku_km / 10)  # same sample as R2
    X = pd.concat([t[["d10"]], yfe(t)], axis=1).values
    r = fit(t.no2.values, X, t.blk); rows.append({"test": "NO2 vs distance from Turku (pooled)", "var": "no2", "block": f"{bl}x{bt}", **{k: r[k] for k in ("coef", "p_cluster", "n_blocks")}})
    for v in ["no2", "vd", "ndti_m", "ndti_u"]:
        s = c.dropna(subset=[v]).assign(d10=lambda x: x.dist_nearest_hub_km / 10)
        s = s.assign(z=(s[v] - s[v].mean()) / s[v].std())
        X = pd.concat([s[["d10"]], yfe(s)], axis=1).values
        r = fit(s.z.values, X, s.blk); rows.append({"test": "vs distance to nearest hub (SD/10 km)", "var": v, "block": f"{bl}x{bt}", **{k: r[k] for k in ("coef", "p_cluster", "n_blocks")}})
    for v in ["vd", "vdw"]:
        s = c.dropna(subset=[v, "no2"])
        X = pd.concat([s[[v]], pd.get_dummies(s.zone, drop_first=True).astype(float), yfe(s)], axis=1).values
        r = fit(s.no2.values, X, s.blk); rows.append({"test": "NO2 vs vessel density (zone+year FE)", "var": v, "block": f"{bl}x{bt}", **{k: r[k] for k in ("coef", "p_cluster", "n_blocks")}})
out = pd.DataFrame(rows)
w = out.pivot_table(index=["test", "var"], columns="block", values=["p_cluster", "n_blocks"]).round(4)
out.to_csv(d / "R7_block_size_sensitivity.csv", index=False)
pd.set_option("display.width", 250); print(out.groupby(["test", "var"]).coef.first().round(4).to_string()); print(w.to_string())
