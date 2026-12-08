"""Weekday/weekend NO2 contrast per hub: a port-vs-city attribution test.

Rationale (Fioletov et al. 2025, ACP 25, 575): urban NOx emissions on Sundays are typically
20-50 % below workdays. Road traffic and most commuting drop on Sundays; scheduled ferry and
port traffic largely does not (an assumption to be checked with daily AIS; EMODnet is monthly).
So:
  - an enhancement driven by the city should shrink on Sundays,
  - an enhancement driven by ships/port should not.

Per hub and per day d:
  near_d  = mean NO2 over cells within NEAR_KM of the hub
  ring_d  = mean NO2 over cells in a background ring (60-120 km primary; 40-80 km as before),
            excluding cells within EXCL_KM of any other hub
  delta_d = near_d - ring_d   (enhancement)
A day is used if >= MIN_VALID of near cells and of ring cells have data.

Day types, with hub-specific public holidays (Stockholm: Sweden; others: Finland), plus
de-facto days off (Midsummer Eve, Christmas Eve, New Year's Eve):
  workday = Mon-Fri, not holiday; saturday; sunday (not holiday); holiday.

Statistics:
  - Sunday / workday ratios of near, ring and delta, plus weekend effect
    = 1 - delta_sun / delta_work.
  - 95 % CI from a block bootstrap over ISO weeks (2000 reps; days within a week stay
    together, so serial correlation within a week is kept).
  - Paired-week bootstrap of the difference in weekend effect between hubs.
  - OLS delta_d ~ sunday + saturday + holiday + month FE + year FE + wind speed,
    Newey-West HAC SEs (maxlags 7).
  - Sensitivities: NRTI vs OFFL; Apr-Sep vs full year; ring definition; wind < 5 m/s days.

Output: <run-dir>/analysis/weekday_weekend/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_panel_extended import HUBS  # noqa: E402

NEAR_KM = 15.0
RINGS = {"ring60_120": (60.0, 120.0), "ring40_80": (40.0, 80.0)}
EXCL_KM = 30.0
MIN_VALID = 0.5
SEASONS = {"AprSep": range(4, 10), "all_year": range(1, 13)}
NBOOT = 2000
UMOL = 1e6  # mol/m2 -> umol/m2
RNG = np.random.default_rng(20261206)


def holiday_set(country: str, years) -> set:
    h = holidays.Sweden(years=years) if country == "SE" else holidays.Finland(years=years)
    days = {d for d, name in h.items() if "Sunday" not in name and "Söndag" not in name}
    for y in years:
        days |= {pd.Timestamp(f"{y}-12-24").date(), pd.Timestamp(f"{y}-12-31").date()}
        # Midsummer Eve = Friday between 19 and 25 June
        for dd in range(19, 26):
            t = pd.Timestamp(f"{y}-06-{dd}")
            if t.dayofweek == 4:
                days.add(t.date())
    return days


def load_daily(run_dir: Path) -> pd.DataFrame:
    parts = sorted((run_dir / "aux" / "no2_daily" / "parts").glob("*.parquet"))
    if not parts:
        raise SystemExit("no daily parts yet")
    d = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    d["date"] = pd.to_datetime(d["date"])
    return d


def hub_series(d: pd.DataFrame, g: pd.DataFrame, hub: str, product: str, ring: str) -> pd.DataFrame:
    others = [h for h in HUBS if h != hub]
    near_ids = set(g.loc[g[f"dist_{hub}_km"] <= NEAR_KM, "grid_cell_id"])
    lo, hi = RINGS[ring]
    rmask = g[f"dist_{hub}_km"].between(lo, hi)
    for o in others:
        rmask &= g[f"dist_{o}_km"] > EXCL_KM
    ring_ids = set(g.loc[rmask, "grid_cell_id"])
    col = f"{product}_mean"
    x = d[["grid_cell_id", "date", col]].copy()
    x["grp"] = np.where(x.grid_cell_id.isin(near_ids), "near", np.where(x.grid_cell_id.isin(ring_ids), "ring", None))
    x = x[x.grp.notna()]
    n_tot = {"near": len(near_ids), "ring": len(ring_ids)}
    agg = x.groupby(["date", "grp"])[col].agg(["mean", "count"]).unstack("grp")
    out = pd.DataFrame(index=agg.index)
    for gname in ("near", "ring"):
        out[gname] = agg[("mean", gname)] * UMOL
        out[f"frac_{gname}"] = agg[("count", gname)] / n_tot[gname]
    ok = (out.frac_near >= MIN_VALID) & (out.frac_ring >= MIN_VALID)
    out = out[ok].copy()
    out["delta"] = out.near - out.ring
    out.attrs["n_near_cells"], out.attrs["n_ring_cells"] = n_tot["near"], n_tot["ring"]
    return out.reset_index()


def add_daytype(s: pd.DataFrame, hol: set) -> pd.DataFrame:
    s = s.copy()
    dow = s.date.dt.dayofweek
    is_h = s.date.dt.date.isin(hol)
    s["daytype"] = np.select([is_h, dow == 6, dow == 5], ["holiday", "sunday", "saturday"], "workday")
    iso = s.date.dt.isocalendar()
    s["week"] = iso.year.astype(str) + "-" + iso.week.astype(str).str.zfill(2)
    s["month"], s["year"] = s.date.dt.month, s.date.dt.year
    return s


def ratios(s: pd.DataFrame) -> dict:
    w, su = s[s.daytype == "workday"], s[s.daytype == "sunday"]
    if len(w) < 5 or len(su) < 5:
        return {}
    r = {
        "near_sun_over_work": su.near.mean() / w.near.mean(),
        "ring_sun_over_work": su.ring.mean() / w.ring.mean(),
        "delta_work": w.delta.mean(),
        "delta_sun": su.delta.mean(),
    }
    r["weekend_effect"] = 1 - r["delta_sun"] / r["delta_work"] if r["delta_work"] != 0 else np.nan
    return r


def week_sums(s: pd.DataFrame, weeks: np.ndarray) -> np.ndarray:
    """Per week: [n, sum near, sum ring, sum delta] for workdays then Sundays (8 columns)."""
    out = np.zeros((len(weeks), 8))
    pos = {w: i for i, w in enumerate(weeks)}
    for j, dt in enumerate(("workday", "sunday")):
        x = s[s.daytype == dt].groupby("week").agg(n=("near", "size"), a=("near", "sum"), b=("ring", "sum"), c=("delta", "sum"))
        for w, r in x.iterrows():
            if w in pos:
                out[pos[w], 4 * j: 4 * j + 4] = r.values
    return out


def ratios_from_sums(S: np.ndarray) -> pd.DataFrame:
    """Vectorised ratios() for bootstrap totals S (n_boot x 8). Same definitions as ratios()."""
    with np.errstate(divide="ignore", invalid="ignore"):
        nw, ns = S[:, 0], S[:, 4]
        mw = S[:, 1:4] / nw[:, None]
        ms = S[:, 5:8] / ns[:, None]
        df = pd.DataFrame({
            "near_sun_over_work": ms[:, 0] / mw[:, 0],
            "ring_sun_over_work": ms[:, 1] / mw[:, 1],
            "delta_work": mw[:, 2],
            "delta_sun": ms[:, 2],
        })
        df["weekend_effect"] = 1 - df.delta_sun / df.delta_work
    df[(nw < 5) | (ns < 5)] = np.nan
    return df


def boot(s: pd.DataFrame) -> pd.DataFrame:
    """Block bootstrap over ISO weeks (weeks resampled with replacement)."""
    wk = np.array(sorted(s.week.unique()))
    W = week_sums(s, wk)
    idx = RNG.integers(0, len(wk), size=(NBOOT, len(wk)))
    return ratios_from_sums(W[idx].sum(axis=1))


def ci(v: pd.Series) -> tuple[float, float]:
    v = v.replace([np.inf, -np.inf], np.nan).dropna()
    return (float(v.quantile(0.025)), float(v.quantile(0.975))) if len(v) else (np.nan, np.nan)


def main() -> None:
    global NBOOT
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--nboot", type=int, default=NBOOT)
    a = p.parse_args()
    NBOOT = a.nboot
    od = a.run_dir / "analysis" / "weekday_weekend"
    od.mkdir(parents=True, exist_ok=True)

    g = pd.read_csv(a.run_dir / "inputs" / "grid_cells.csv")
    d = load_daily(a.run_dir)
    years = sorted(d.date.dt.year.unique())
    wind = pd.read_parquet(a.run_dir / "aux" / "era5_hub_wind" / "hub_wind_daily.parquet")
    wind["date"] = pd.to_datetime(wind["date"])
    hol = {h: holiday_set("SE" if h == "Stockholm" else "FI", years) for h in HUBS}

    # NRTI vs OFFL agreement (cell-days where both valid)
    both = d.dropna(subset=["nrti_mean", "offl_mean"])
    prod_check = {
        "n_cell_days_both": int(len(both)),
        "pearson_r": float(np.corrcoef(both.nrti_mean, both.offl_mean)[0, 1]) if len(both) > 2 else None,
        "mean_nrti_minus_offl_umol": float((both.nrti_mean - both.offl_mean).mean() * UMOL) if len(both) else None,
        "days_with_data": {k: int(d.groupby("date")[f"{k}_mean"].count().gt(0).sum()) for k in ("nrti", "offl")},
        "days_total": int(d.date.nunique()),
    }

    rows, series_all, regs = [], [], []
    boots = {}
    for product in ("nrti", "offl"):
        for ring in RINGS:
            for hub in HUBS:
                s0 = hub_series(d, g, hub, product, ring)
                s0 = add_daytype(s0, hol[hub]).merge(
                    wind.loc[wind.hub == hub, ["date", "wind_speed_10m", "wind_from_deg"]], on="date", how="left"
                )
                s0["hub"], s0["product"], s0["ring_def"] = hub, product, ring
                series_all.append(s0)
                for season, months in SEASONS.items():
                    for wsel in ("all_wind", "wind_lt5"):
                        s = s0[s0.month.isin(months)]
                        if wsel == "wind_lt5":
                            s = s[s.wind_speed_10m < 5]
                        r = ratios(s)
                        if not r:
                            continue
                        b = boot(s)
                        boots[(product, ring, season, wsel, hub)] = (s, b)
                        rec = {"product": product, "ring": ring, "season": season, "wind": wsel, "hub": hub,
                               "n_near_cells": s0.attrs.get("n_near_cells"), "n_ring_cells": s0.attrs.get("n_ring_cells"),
                               **{f"n_{k}": int((s.daytype == k).sum()) for k in ("workday", "saturday", "sunday", "holiday")},
                               "near_work_umol": s[s.daytype == "workday"].near.mean(),
                               "ring_work_umol": s[s.daytype == "workday"].ring.mean(), **r}
                        for k in ("near_sun_over_work", "ring_sun_over_work", "weekend_effect"):
                            rec[f"{k}_lo"], rec[f"{k}_hi"] = ci(b[k])
                        rec["p_weekend_effect_le0"] = float((b.weekend_effect <= 0).mean())
                        rows.append(rec)
                        if wsel == "all_wind":
                            m = smf.ols("delta ~ C(daytype, Treatment('workday')) + C(month) + C(year) + wind_speed_10m",
                                        data=s.dropna(subset=["wind_speed_10m"])).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
                            for term in m.params.index:
                                if term.startswith("C(daytype"):
                                    regs.append({"product": product, "ring": ring, "season": season, "hub": hub,
                                                 "term": term.split("T.")[-1].rstrip("]"), "coef_umol": m.params[term],
                                                 "se": m.bse[term], "p": m.pvalues[term],
                                                 "workday_delta_mean": s[s.daytype == "workday"].delta.mean(), "n": int(m.nobs)})

    res = pd.DataFrame(rows)
    res.to_csv(od / "WW1_hub_weekend_effects.csv", index=False)
    pd.DataFrame(regs).to_csv(od / "WW2_hac_regressions.csv", index=False)

    # Paired-week difference in weekend effect between hubs (same product/ring/season)
    diffs = []
    pairs = [("Stockholm", "Mariehamn"), ("Turku", "Mariehamn"), ("Stockholm", "Turku"), ("Naantali", "Mariehamn")]
    for product in ("nrti", "offl"):
        for ring in RINGS:
            for season in SEASONS:
                for h1, h2 in pairs:
                    k1, k2 = (product, ring, season, "all_wind", h1), (product, ring, season, "all_wind", h2)
                    if k1 not in boots or k2 not in boots:
                        continue
                    s1, s2 = boots[k1][0], boots[k2][0]
                    common = np.intersect1d(s1.week.unique(), s2.week.unique())
                    W1, W2 = week_sums(s1, common), week_sums(s2, common)
                    idx = RNG.integers(0, len(common), size=(NBOOT, len(common)))  # same weeks for both hubs
                    R1, R2 = ratios_from_sums(W1[idx].sum(axis=1)), ratios_from_sums(W2[idx].sum(axis=1))
                    dd = (R1.weekend_effect - R2.weekend_effect).dropna()
                    # Absolute Sunday change of the enhancement (umol/m2); well defined even when a
                    # hub's workday enhancement is ~0 or negative (Mariehamn), unlike the ratio.
                    da = ((R1.delta_sun - R1.delta_work) - (R2.delta_sun - R2.delta_work)).dropna()
                    a1 = ratios(s1[s1.week.isin(common)])
                    a2 = ratios(s2[s2.week.isin(common)])
                    est_abs = (a1["delta_sun"] - a1["delta_work"]) - (a2["delta_sun"] - a2["delta_work"])
                    alo, ahi = ci(da)
                    est = ratios(s1[s1.week.isin(common)])["weekend_effect"] - ratios(s2[s2.week.isin(common)])["weekend_effect"]
                    lo, hi = ci(dd)
                    diffs.append({"product": product, "ring": ring, "season": season, "hub_a": h1, "hub_b": h2,
                                  "weekend_effect_a_minus_b": est, "lo": lo, "hi": hi,
                                  "p_two_sided": float(min(1, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))),
                                  "sunday_change_umol_a": a1["delta_sun"] - a1["delta_work"],
                                  "sunday_change_umol_b": a2["delta_sun"] - a2["delta_work"],
                                  "sunday_change_a_minus_b_umol": est_abs, "abs_lo": alo, "abs_hi": ahi,
                                  "abs_p_two_sided": float(min(1, 2 * min((da <= 0).mean(), (da >= 0).mean()))),
                                  "n_common_weeks": int(len(common))})
    pd.DataFrame(diffs).to_csv(od / "WW3_hub_differences.csv", index=False)

    ser = pd.concat(series_all, ignore_index=True)
    ser.to_parquet(od / "hub_daily_series.parquet", index=False)

    # Cell-level Sunday/workday ratio map (NRTI, Apr-Sep), for figures
    dd_ = d[d.date.dt.month.isin(SEASONS["AprSep"])].copy()
    dow = dd_.date.dt.dayofweek
    allhol = set().union(*hol.values())
    dd_["dt"] = np.where(dd_.date.dt.date.isin(allhol), "holiday", np.where(dow == 6, "sunday", np.where(dow == 5, "saturday", "workday")))
    cm = dd_.groupby(["grid_cell_id", "dt"]).nrti_mean.mean().unstack()
    cm = (cm.reindex(columns=["workday", "sunday"]) * UMOL).rename(columns=lambda c: f"nrti_{c}_umol")
    cm["sun_over_work"] = cm.nrti_sunday_umol / cm.nrti_workday_umol
    g.merge(cm.reset_index(), on="grid_cell_id", how="left").to_csv(od / "cell_sunday_ratio_AprSep_nrti.csv", index=False)

    meta = {"near_km": NEAR_KM, "rings_km": RINGS, "exclude_other_hub_km": EXCL_KM, "min_valid_frac": MIN_VALID,
            "nboot": NBOOT, "years": [int(y) for y in years], "product_check": prod_check,
            "holidays": "python-holidays 0.110 (FI / SE) + Midsummer Eve, 24.12, 31.12",
            "wind": "ERA5-Land 10 m at 11 UTC at hub point"}
    (od / "weekday_weekend_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    pd.set_option("display.width", 250)
    show = res[(res["product"] == "nrti") & (res.wind == "all_wind")]
    print(show[["ring", "season", "hub", "n_workday", "n_sunday", "near_work_umol", "ring_work_umol", "delta_work",
                "near_sun_over_work", "ring_sun_over_work", "weekend_effect", "weekend_effect_lo", "weekend_effect_hi"]].round(3).to_string())
    print(json.dumps(prod_check, indent=1))


if __name__ == "__main__":
    main()
