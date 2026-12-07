"""How large would a ferry/shipping NO2 signal at Mariehamn have to be for us to detect it?

1. Emissions: EDGAR v8.1 NOx 2022 (CC BY 4.0, JRC) at 0.1 deg, summed within 15 km of each hub, by sector
   (TOTALS, TNR_Ship shipping, TRO road, RCO buildings, ENE power, IND industry).
   Input: <run-dir>/aux/edgar/edgar_v81_nox_2022_studybox.parquet (clipped from the global grids).
2. Empirical signal per emission, from the three cities (Stockholm, Turku, Naantali), for two
   signals measured the same way at every hub:
     S1 workday hub enhancement (<=15 km minus 60-120 km ring, NRTI, Apr-Sep), weekday_weekend WW1;
     S2 downwind-minus-upwind, sector-matched (Apr-Sep), extra_checks C1.
   scale = signal / (kt NOx/yr within 15 km). The spread across cities is carried as a range.
3. Expected signal at Mariehamn = scale x Mariehamn emissions (EDGAR: ~0.93 kt, 92% shipping).
4. Detection threshold at Mariehamn:
     S2 statistical: minimum detectable effect, 80% power, two-sided 5% = 2.80 x bootstrap SE;
     S2 empirical:   95th percentile of the same statistic at 86 placebo background points minus their median
                      (the spread a no-source location shows);
     S1 statistical: 2.80 x week-block bootstrap SE of the mean workday enhancement.
5. Emission detection limit = threshold / scale.

Caveats (stated in the report): EDGAR 2022 only, with its own spatial proxies (shipping on lanes, ports
as points). The scaling assumes NO2 enhancement grows roughly linearly with emissions at the same
distance. Ship emissions are spread along lanes rather than concentrated in a city.

Output: <run-dir>/analysis/detection_limit/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_panel_extended import HUBS  # noqa: E402

RNG = np.random.default_rng(3)
NEAR_KM = 15.0
Z = 1.96 + 0.84  # two-sided 5%, 80% power


def km(la0, lo0, la, lo):
    p0, p1 = np.radians(la0), np.radians(la)
    a = np.sin((p1 - p0) / 2) ** 2 + np.cos(p0) * np.cos(p1) * np.sin(np.radians(lo - lo0) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    a = ap.parse_args()
    run = a.run_dir
    out = run / "analysis" / "detection_limit"
    out.mkdir(parents=True, exist_ok=True)

    e = pd.read_parquet(run / "aux/edgar/edgar_v81_nox_2022_studybox.parquet")
    em = {}
    for h, (la, lo) in HUBS.items():
        d = km(la, lo, e.lat.values, e.lon.values)
        em[h] = e[d <= NEAR_KM].groupby("sector").nox_t_per_yr.sum()
    em = pd.DataFrame(em).T / 1000.0  # kt/yr
    em.to_csv(out / "D1_edgar_nox_within_15km_kt.csv")

    ww = pd.read_csv(run / "analysis/weekday_weekend/WW1_hub_weekend_effects.csv")
    ww = ww[(ww["product"] == "nrti") & (ww.ring == "ring60_120") & (ww.season == "AprSep") & (ww.wind == "all_wind")].set_index("hub")
    c1 = pd.read_csv(run / "analysis/extra_checks/C1_wind_downwind_minus_upwind.csv")
    c1 = c1[c1.season == "AprSep"].set_index("hub")
    pl = pd.read_csv(run / "analysis/extra_checks/C1b_wind_placebo_background_points.csv")

    # S1 bootstrap SE at Mariehamn (mean workday enhancement), week blocks
    ser = pd.read_parquet(run / "analysis/weekday_weekend/hub_daily_series.parquet")
    s = ser[(ser.hub == "Mariehamn") & (ser["product"] == "nrti") & (ser.ring_def == "ring60_120") & ser.month.between(4, 9) & (ser.daytype == "workday")]
    wk = s.groupby("week").delta.agg(["sum", "count"])
    idx = RNG.integers(0, len(wk), size=(4000, len(wk)))
    bm = wk["sum"].values[idx].sum(1) / wk["count"].values[idx].sum(1)
    se_s1 = float(bm.std())
    se_s2 = float((c1.loc["Mariehamn", "hi"] - c1.loc["Mariehamn", "lo"]) / (2 * 1.96))

    cities = ["Stockholm", "Turku", "Naantali"]
    sig = pd.DataFrame({"S1_workday_enhancement_umol": ww.loc[cities + ["Mariehamn"], "delta_work"],
                        "S2_downwind_minus_upwind_umol": c1.loc[cities + ["Mariehamn"], "downwind_minus_upwind_umol"],
                        "edgar_total_kt": em.loc[cities + ["Mariehamn"], "TOTALS"],
                        "edgar_ship_kt": em.loc[cities + ["Mariehamn"], "TNR_Ship"]})
    rows = []
    E_m = float(em.loc["Mariehamn", "TOTALS"])
    for col, thr in (("S1_workday_enhancement_umol", {"statistical MDE (2.8 x SE)": Z * se_s1}),
                     ("S2_downwind_minus_upwind_umol", {"statistical MDE (2.8 x SE)": Z * se_s2,
                                                        "placebo spread (p95 - median)": float(pl.downwind_minus_upwind_umol.quantile(0.95) - pl.downwind_minus_upwind_umol.median())})):
        sc = sig.loc[cities, col] / sig.loc[cities, "edgar_total_kt"]
        for tname, t in thr.items():
            rows.append({"signal": col, "threshold_type": tname, "threshold_umol": t,
                         "scale_umol_per_kt_min": sc.min(), "scale_umol_per_kt_mean": sc.mean(), "scale_umol_per_kt_max": sc.max(),
                         "expected_mariehamn_umol_min": sc.min() * E_m, "expected_mariehamn_umol_max": sc.max() * E_m,
                         "detection_limit_kt_min": t / sc.max(), "detection_limit_kt_max": t / sc.min(),
                         "mariehamn_edgar_kt": E_m, "observed_mariehamn_umol": sig.loc["Mariehamn", col]})
    res = pd.DataFrame(rows)
    res.to_csv(out / "D2_detection_limit.csv", index=False)
    sig.to_csv(out / "D0_signal_vs_emissions.csv")
    meta = {"se_S1_mariehamn": se_s1, "se_S2_mariehamn": se_s2, "placebo_n": int(len(pl)), "edgar": "v8.1 FT2022 AP, NOx 2022, 0.1 deg, CC BY 4.0"}
    (out / "detection_limit_meta.json").write_text(json.dumps(meta, indent=2, default=float))
    pd.set_option("display.width", 250)
    print(em.round(3).to_string())
    print(sig.round(3).to_string())
    print(res.round(3).T.to_string())


if __name__ == "__main__":
    main()
