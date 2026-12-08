"""Trend check robust to common year shocks: OLS of the zone's season mean (one value per year) on year.
Block-clustered panel trends (R5) treat blocks as independent and ignore region-wide weather years;
with 5 seasons the honest test has 5 points (df = n_years - 2). Reads robust/cell_season_means.parquet."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ap = argparse.ArgumentParser(); ap.add_argument("--run-dir", type=Path, required=True); a = ap.parse_args()
d = a.run_dir / "comparison" / "robust"
cs = pd.read_parquet(d / "cell_season_means.parquet")
LAB = {"no2": "NO2 (log)", "oil": "S1 oil proxy", "ndti_m": "NDTI masked", "ndwi_m": "NDWI masked", "ndci_m": "NDCI masked",
       "fai_m": "FAI masked", "ndti_u": "NDTI unmasked (old)", "ndvi": "land NDVI", "vd": "vessel density (log1p, cell mean)", "vdw": "vessel density (log1p, WMS centre)"}
rows = []
for v in [c for c in LAB if c in cs.columns]:
    for yrs_lab, yr_filter in [("all years", lambda s: s), ("2022+", lambda s: s[s.year >= 2022]), ("<=2024", lambda s: s[s.year <= 2024])]:
        if (yrs_lab == "2022+" and v != "no2") or (yrs_lab == "<=2024" and not v.endswith("_m")):
            continue
        s = yr_filter(cs.dropna(subset=[v]))
        # balanced: only cells present in every year of the window, so the mean is not driven by changing coverage
        ny = s.year.nunique(); keep = s.groupby("grid_cell_id").year.nunique() == ny
        s = s[s.grid_cell_id.isin(keep[keep].index)]
        for z in ["all", *sorted(s.zone.unique())]:
            t = (s if z == "all" else s[s.zone == z]).groupby("year")[v].mean()
            if len(t) < 3:
                continue
            r = stats.linregress(t.index.values, t.values)
            rows.append({"variable": LAB[v], "years": f"{t.index.min()}-{t.index.max()}", "zone": z, "n_years": len(t),
                         "n_cells_balanced": int((s if z == "all" else s[s.zone == z]).grid_cell_id.nunique()),
                         "slope_per_year": r.slope, "p_year_means": r.pvalue, "season_means": "; ".join(f"{y}:{x:.4g}" for y, x in t.items())})
out = pd.DataFrame(rows); out.to_csv(d / "R6_trends_year_means.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
print(out.round(4).to_string())
