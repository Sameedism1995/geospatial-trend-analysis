"""Weekly cycle of port activity (Digitraffic port calls) and whether it explains the Sunday NO2 drop.

Input: aux/port_calls/port_calls_2021_2025.parquet (fetch_port_calls.py), hub daily NO2 series.
Vessel groups (Portnet vesselTypeCode):
  ferry = 10 passenger vessel, 20 passenger car ferry, 30 rail ferry
  cargo = 40 ro-ro, 44 car carrier, 50 container, 60 dry bulk, 70 dry cargo, 80-83 tankers
  other = 90+ (tugs, barges, other)
Daily metrics per port, by local date (Europe/Helsinki):
  arrivals                       number of port calls whose ATA falls on the day
  hours_in_port_0614             vessel-hours at berth between 06:00 and 14:00 local, i.e. before the
                                 ~13:30 local Sentinel-5P overpass (NO2 lifetime is a few hours)
P1  weekday profile of each metric and Sunday / workday ratio (holidays excluded), week-block CI.
P2  hub NO2 enhancement (NRTI, ring 60-120 km) regressed on day type plus the port's same-day ferry and
    cargo hours (06-14), month and year FE and wind speed, with HAC SEs. If the Sunday coefficient barely
    changes when port activity is added, port activity does not explain the Sunday drop.
    Port mapping: Turku hub = FITKU; Naantali hub = FINLI; Mariehamn hub = FIMHQ (Långnäs FILAN, 25 km
    away, is reported in P1 only).

Output: <run-dir>/analysis/port_activity/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from weekday_weekend import holiday_set  # noqa: E402

RNG = np.random.default_rng(5)
TZ = "Europe/Helsinki"
GROUP = {10: "ferry", 20: "ferry", 30: "ferry", 40: "cargo", 44: "cargo", 50: "cargo", 60: "cargo", 70: "cargo",
         80: "cargo", 81: "cargo", 82: "cargo", 83: "cargo"}
PORT_OF_HUB = {"Turku": "FITKU", "Naantali": "FINLI", "Mariehamn": "FIMHQ"}
NAMES = {"FITKU": "Turku", "FINLI": "Naantali", "FIMHQ": "Mariehamn", "FILAN": "Langnas"}


def daily_metrics(pc: pd.DataFrame) -> pd.DataFrame:
    pc = pc.dropna(subset=["ata"]).copy()
    pc["group"] = pc.vesselTypeCode.map(GROUP).fillna("other")
    pc["ata_l"] = pc.ata.dt.tz_convert(TZ)
    # missing or implausible departure: assume 2 h stay (ferries typically < 1 h; flagged in meta)
    atd = pc.atd.where((pc.atd > pc.ata) & (pc.atd - pc.ata < pd.Timedelta(days=7)), pc.ata + pd.Timedelta(hours=2))
    pc["atd_l"] = atd.dt.tz_convert(TZ)
    days = pd.date_range("2021-01-01", "2025-12-31", freq="D")
    recs = []
    for (loc, grp), g in pc.groupby(["locode", "group"]):
        arr = g.groupby(g.ata_l.dt.tz_localize(None).dt.normalize()).size().reindex(days, fill_value=0)
        hrs = np.zeros(len(days))
        d0 = pd.Timestamp("2021-01-01")
        for a_, b_ in zip(g.ata_l.dt.tz_localize(None), g.atd_l.dt.tz_localize(None)):
            k0, k1 = max(0, (a_.normalize() - d0).days), min(len(days) - 1, (b_.normalize() - d0).days)
            for k in range(k0, k1 + 1):
                w0, w1 = d0 + pd.Timedelta(days=k, hours=6), d0 + pd.Timedelta(days=k, hours=14)
                ov = (min(b_, w1) - max(a_, w0)).total_seconds() / 3600
                if ov > 0:
                    hrs[k] += ov
        recs.append(pd.DataFrame({"date": days, "locode": loc, "group": grp, "arrivals": arr.values, "hours_in_port_0614": hrs}))
    return pd.concat(recs, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    a = ap.parse_args()
    run = a.run_dir
    out = run / "analysis" / "port_activity"
    out.mkdir(parents=True, exist_ok=True)
    pc = pd.read_parquet(run / "aux/port_calls/port_calls_2021_2025.parquet")
    meta = {"n_port_call_rows": int(len(pc)), "share_missing_or_bad_atd": float(((pc.atd.isna()) | (pc.atd <= pc.ata)).mean()),
            "rows_by_port": pc.locode.value_counts().to_dict()}
    dm = daily_metrics(pc)
    dm.to_parquet(out / "port_daily_metrics.parquet", index=False)

    hol = holiday_set("FI", list(range(2021, 2026)))
    dm["dow"] = dm.date.dt.day_of_week
    dm["holiday"] = dm.date.dt.date.isin(hol)
    iso = dm.date.dt.isocalendar()
    dm["week"] = iso.year.astype(str) + "-" + iso.week.astype(str).str.zfill(2)

    # P1 weekday profile
    prof, ratios = [], []
    x = dm[~dm.holiday]
    for (loc, grp), g in x.groupby(["locode", "group"]):
        for metric in ("arrivals", "hours_in_port_0614"):
            p = g.groupby("dow")[metric].mean()
            prof.append({"port": NAMES.get(loc, loc), "group": grp, "metric": metric, **{d: p.get(i, np.nan) for i, d in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])}})
            wk = g.assign(work=g.dow < 5, sun=g.dow == 6)
            W = wk.groupby("week").apply(lambda t: pd.Series({"ws": t.loc[t.work, metric].sum(), "wn": t.work.sum(),
                                                              "ss": t.loc[t.sun, metric].sum(), "sn": t.sun.sum()}), include_groups=False)
            idx = RNG.integers(0, len(W), size=(2000, len(W)))
            S = W.values[idx].sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                bs = (S[:, 2] / S[:, 3]) / (S[:, 0] / S[:, 1])
            est = (W.ss.sum() / W.sn.sum()) / (W.ws.sum() / W.wn.sum()) if W.ws.sum() > 0 else np.nan
            bs = bs[np.isfinite(bs)]
            ratios.append({"port": NAMES.get(loc, loc), "group": grp, "metric": metric, "workday_mean": W.ws.sum() / W.wn.sum(),
                           "sunday_mean": W.ss.sum() / W.sn.sum(), "sunday_over_workday": est,
                           "lo": np.percentile(bs, 2.5) if len(bs) else np.nan, "hi": np.percentile(bs, 97.5) if len(bs) else np.nan})
    pd.DataFrame(prof).to_csv(out / "P1_weekday_profile.csv", index=False)
    rt = pd.DataFrame(ratios)
    rt.to_csv(out / "P1_sunday_over_workday.csv", index=False)

    # P2 NO2 enhancement with port activity controls
    ser = pd.read_parquet(run / "analysis/weekday_weekend/hub_daily_series.parquet")
    ser = ser[(ser["product"] == "nrti") & (ser.ring_def == "ring60_120")]
    ser["date"] = pd.to_datetime(ser.date)
    rows = []
    for hub, loc in PORT_OF_HUB.items():
        act = dm[dm.locode == loc].pivot_table(index="date", columns="group", values="hours_in_port_0614", aggfunc="sum").fillna(0)
        act = act.reindex(columns=["ferry", "cargo", "other"], fill_value=0).add_suffix("_h").reset_index()
        s = ser[ser.hub == hub].merge(act, on="date", how="left").dropna(subset=["wind_speed_10m"])
        for season, months in (("AprSep", range(4, 10)), ("all_year", range(1, 13))):
            d = s[s.month.isin(months)].copy()
            base = "delta ~ C(daytype, Treatment('workday')) + C(month) + C(year) + wind_speed_10m"
            for lab, f in (("day type only", base), ("+ ferry & cargo hours 06-14", base + " + ferry_h + cargo_h")):
                m = smf.ols(f, data=d).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
                t = "C(daytype, Treatment('workday'))[T.sunday]"
                rows.append({"hub": hub, "port": loc, "season": season, "model": lab, "sunday_coef_umol": m.params[t], "sunday_se": m.bse[t], "sunday_p": m.pvalues[t],
                             "cargo_h_coef": m.params.get("cargo_h", np.nan), "cargo_h_p": m.pvalues.get("cargo_h", np.nan),
                             "ferry_h_coef": m.params.get("ferry_h", np.nan), "ferry_h_p": m.pvalues.get("ferry_h", np.nan),
                             "n": int(m.nobs)})
    p2 = pd.DataFrame(rows)
    p2.to_csv(out / "P2_sunday_effect_with_port_controls.csv", index=False)
    (out / "port_activity_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    pd.set_option("display.width", 250)
    print(json.dumps(meta, default=str))
    print(pd.DataFrame(prof).round(2).to_string())
    print(rt.round(3).to_string())
    print(p2.round(4).to_string())


if __name__ == "__main__":
    main()
