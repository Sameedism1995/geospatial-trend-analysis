"""Additional checks requested before writing: wind, season, land/urban fraction, log-transform.

C1  WIND. Does the hub enhancement move with the wind?
    For each hub, the 10-60 km annulus is split into 8 sectors of 45 deg. Each day, each sector's
    NO2 is expressed relative to the same day's 60-120 km ring mean (removes the regional air mass).
    A sector is 'downwind' when the 11 UTC ERA5-Land wind blows from the hub into it (+/- 22.5 deg)
    and 'upwind' when it blows from the sector towards the hub. Effect = mean over sectors of
    [sector value when downwind - same sector when upwind], so fixed geography (land/sea,
    mainland vs archipelago) cancels. Days with wind < 2 m/s are dropped (direction undefined).
    Week-block bootstrap CI (2000). Mariehamn is the control: a plume-free hub should give ~0.
    Also: NO2 by distance, downwind vs upwind (for a figure).
C2  SEASON. Oct-Mar vs Apr-Sep for H1 (decay), H3 (near/ring) and the weekday/weekend
    (absolute Sunday change of the enhancement). Winter retrievals at 58-62 N are sparse and
    noisier (low sun, snow); coverage is reported.
C3  LAND / URBAN FRACTION (ESA WorldCover 2021, needs extract_landcover.py output).
    H1 and H3 with land fraction and built-up fraction of the NO2 footprint as covariates; the
    Stockholm-vs-Turku and city-vs-Mariehamn level contrasts with the same controls; H4 vessel
    density with built-up fraction added.
C4  LOG TRANSFORM. H1/H3 refitted on untransformed cell-season means (umol/m2), which keeps the
    weekly values <= 0 that the log drops.

Output: <run-dir>/analysis/extra_checks/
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
sys.path.insert(0, str(HERE.parent / "ingest_2021_2025"))
import robust_hubs as rh  # noqa: E402
from build_panel_extended import HUBS  # noqa: E402
from weekday_weekend import add_daytype, holiday_set, hub_series, load_daily  # noqa: E402


def hub_sample(h, df):
    """Same selection as robust_hubs.main().hub_sample: cells <= 120 km from hub h, excluding cells
    within 30 km of a hub in another region."""
    m = df[f"dist_{h}_km"] <= rh.RADIUS_KM
    for o in HUBS:
        if o != h and rh.REGION_OF_HUB[o] != rh.REGION_OF_HUB[h]:
            m &= df[f"dist_{o}_km"] > rh.EXCL_KM
    return df[m]

UMOL = 1e6
RNG = np.random.default_rng(20261207)
NBOOT = 2000
ANN = (10.0, 60.0)
RING = (60.0, 120.0)
MIN_WIND = 2.0
SEASONS = {"AprSep": tuple(range(4, 10)), "OctMar": (10, 11, 12, 1, 2, 3)}


def bearing(lat0, lon0, lat, lon):
    p0, p1 = np.radians(lat0), np.radians(lat)
    dl = np.radians(lon - lon0)
    x = np.sin(dl) * np.cos(p1)
    y = np.cos(p0) * np.sin(p1) - np.sin(p0) * np.cos(p1) * np.cos(dl)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360


def week_boot(df, stat, n=NBOOT):
    weeks = df.week.unique()
    groups = {w: g for w, g in df.groupby("week")}
    out = np.empty(n)
    for i in range(n):
        pick = RNG.choice(weeks, size=len(weeks))
        out[i] = stat(pd.concat([groups[w] for w in pick]))
    out = out[np.isfinite(out)]
    return np.percentile(out, [2.5, 97.5]), out


# ---------------------------------------------------------------------------------------- C1
def wind_check(run, d, g, wind, out):
    rows, prof = [], []
    for hub, (la, lo) in HUBS.items():
        dist = g[f"dist_{hub}_km"]
        excl = np.ones(len(g), bool)
        for o in HUBS:
            if o != hub and rh.REGION_OF_HUB[o] != rh.REGION_OF_HUB[hub]:
                excl &= g[f"dist_{o}_km"] > rh.EXCL_KM
        cells = g[excl].copy()
        cells["dist"] = cells[f"dist_{hub}_km"]
        cells["brg"] = bearing(la, lo, cells.grid_centroid_lat, cells.grid_centroid_lon)
        cells["sector"] = ((cells.brg + 22.5) // 45 % 8).astype(int)
        ann = cells[cells.dist.between(*ANN)]
        ring_ids = set(cells.loc[cells.dist.between(*RING), "grid_cell_id"])
        x = d[d.grid_cell_id.isin(set(ann.grid_cell_id) | ring_ids)][["grid_cell_id", "date", "nrti_mean"]].dropna()
        ringm = x[x.grid_cell_id.isin(ring_ids)].groupby("date").nrti_mean.agg(["mean", "count"])
        ringm = ringm[ringm["count"] >= 0.5 * len(ring_ids)]["mean"].rename("ring")
        sx = x.merge(ann[["grid_cell_id", "sector", "dist"]], on="grid_cell_id")
        sec = sx.groupby(["date", "sector"]).nrti_mean.agg(["mean", "count"]).reset_index()
        nsec = ann.groupby("sector").size()
        sec = sec[sec["count"] >= 0.5 * sec.sector.map(nsec)]
        sec = sec.merge(ringm, on="date")
        sec["rel"] = (sec["mean"] - sec["ring"]) * UMOL
        w = wind[wind.hub == hub][["date", "wind_speed_10m", "wind_from_deg"]]
        sec = sec.merge(w, on="date")
        sec = sec[sec.wind_speed_10m >= MIN_WIND]
        wind_to = (sec.wind_from_deg + 180) % 360
        sec_center = sec.sector * 45.0
        ang = np.abs((wind_to - sec_center + 180) % 360 - 180)
        sec["pos"] = np.where(ang <= 22.5, "down", np.where(ang >= 157.5, "up", "side"))
        sec["month"], sec["year"] = sec.date.dt.month, sec.date.dt.year
        iso = sec.date.dt.isocalendar()
        sec["week"] = iso.year.astype(str) + "-" + iso.week.astype(str).str.zfill(2)

        def stat(s):
            m = s[s.pos != "side"].groupby(["sector", "pos"]).rel.mean().unstack()
            if "down" not in m or "up" not in m:
                return np.nan
            return float((m["down"] - m["up"]).dropna().mean())

        for season, months in {**SEASONS, "all_year": tuple(range(1, 13))}.items():
            s = sec[sec.month.isin(months)]
            est = stat(s)
            (lo_, hi_), bs = week_boot(s, stat)
            rows.append({"hub": hub, "season": season, "downwind_minus_upwind_umol": est, "lo": lo_, "hi": hi_,
                         "p_two_sided": float(min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))),
                         "n_down_sector_days": int((s.pos == "down").sum()), "n_up_sector_days": int((s.pos == "up").sum()),
                         "n_days": int(s.date.nunique())})
        # distance profile (Apr-Sep), downwind vs upwind cells, relative to same-day ring
        cx = x.merge(cells[["grid_cell_id", "dist", "brg"]], on="grid_cell_id").merge(ringm, on="date").merge(w, on="date")
        cx = cx[(cx.wind_speed_10m >= MIN_WIND) & cx.date.dt.month.isin(SEASONS["AprSep"]) & (cx.dist <= 60)]
        a2 = np.abs(((cx.wind_from_deg + 180) % 360 - cx.brg + 180) % 360 - 180)
        cx["pos"] = np.where(a2 <= 30, "down", np.where(a2 >= 150, "up", "side"))
        cx["rel"] = (cx.nrti_mean - cx.ring) * UMOL
        cx["bin"] = (cx.dist // 10) * 10 + 5
        pr = cx[cx.pos != "side"].groupby(["pos", "bin"]).rel.agg(["mean", "count"]).reset_index()
        pr["hub"] = hub
        prof.append(pr)
    res = pd.DataFrame(rows)
    res.to_csv(out / "C1_wind_downwind_minus_upwind.csv", index=False)
    pd.concat(prof).to_csv(out / "C1_wind_distance_profile_AprSep.csv", index=False)
    return res


def _km(lat0, lon0, lat, lon):
    p0, p1 = np.radians(lat0), np.radians(lat)
    a = np.sin((p1 - p0) / 2) ** 2 + np.cos(p0) * np.cos(p1) * np.sin(np.radians(lon - lon0) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def wind_placebo(d, g, wind, out):
    """Same sector-matched downwind-minus-upwind statistic (Apr-Sep) at background points >= 60 km
    from every hub. Wind = ERA5 at the nearest hub. Cells within 30 km of any hub are excluded, so
    no hub plume enters the placebo annulus. Shows what the test gives where there is no source."""
    pts = [(la, lo) for la in np.arange(58.8, 61.01, 0.3) for lo in np.arange(17.0, 23.61, 0.4)
           if min(_km(la, lo, *HUBS[h]) for h in HUBS) >= 60]
    keep = np.ones(len(g), bool)
    for h in HUBS:
        keep &= g[f"dist_{h}_km"] > rh.EXCL_KM
    dd = d[d.date.dt.month.between(4, 9)][["grid_cell_id", "date", "nrti_mean"]].dropna()
    rows = []
    for la, lo in pts:
        cells = g[keep].copy()
        cells["dist"] = _km(la, lo, cells.grid_centroid_lat.values, cells.grid_centroid_lon.values)
        cells["sector"] = ((bearing(la, lo, cells.grid_centroid_lat, cells.grid_centroid_lon) + 22.5) // 45 % 8).astype(int)
        ann = cells[cells.dist.between(*ANN)]
        ring_ids = set(cells.loc[cells.dist.between(*RING), "grid_cell_id"])
        if len(ann) < 40 or len(ring_ids) < 100:
            continue
        x = dd[dd.grid_cell_id.isin(set(ann.grid_cell_id) | ring_ids)]
        ringm = x[x.grid_cell_id.isin(ring_ids)].groupby("date").nrti_mean.agg(["mean", "count"])
        ringm = ringm[ringm["count"] >= 0.5 * len(ring_ids)]["mean"].rename("ring")
        sec = x.merge(ann[["grid_cell_id", "sector"]], on="grid_cell_id").groupby(["date", "sector"]).nrti_mean.agg(["mean", "count"]).reset_index()
        sec = sec[sec["count"] >= 0.5 * sec.sector.map(ann.groupby("sector").size())].merge(ringm, on="date")
        hub = min(HUBS, key=lambda h: _km(la, lo, *HUBS[h]))
        sec = sec.merge(wind[wind.hub == hub][["date", "wind_speed_10m", "wind_from_deg"]], on="date")
        sec = sec[sec.wind_speed_10m >= MIN_WIND]
        ang = np.abs(((sec.wind_from_deg + 180) % 360 - sec.sector * 45.0 + 180) % 360 - 180)
        sec["pos"] = np.where(ang <= 22.5, "down", np.where(ang >= 157.5, "up", "side"))
        sec["rel"] = (sec["mean"] - sec["ring"]) * UMOL
        m = sec[sec.pos != "side"].groupby(["sector", "pos"]).rel.mean().unstack()
        if "down" in m and "up" in m:
            rows.append({"lat": la, "lon": lo, "wind_from_hub": hub, "downwind_minus_upwind_umol": float((m["down"] - m["up"]).dropna().mean()),
                         "n_annulus_cells": len(ann)})
    res = pd.DataFrame(rows)
    res.to_csv(out / "C1b_wind_placebo_background_points.csv", index=False)
    return res


# ---------------------------------------------------------------------------------------- C2
def cell_means(wk, months):
    s = wk[wk.month.isin(months)]
    a = s.groupby(["grid_cell_id", "year"]).agg(no2=("lno2", "mean"), lin=("no2_mean_t", "mean"),
                                                n_weeks=("no2_mean_t", "count")).reset_index()
    a["lin"] *= UMOL
    return a


def core_tests(cs, tag, out_rows, ycol="no2", extra=(), fe_extra=()):
    """H1 (0-120 km, 0-60 km, west/east), H3 per hub; H2 level contrasts. ycol 'no2' = log, 'lin' = umol/m2."""
    def eff(coef, base=None):
        if ycol == "no2":
            return 100 * (np.exp(coef) - 1)
        return 100 * coef / base

    for h in HUBS:
        s = hub_sample(h, cs).assign(d10=lambda x: x[f"dist_{h}_km"] / 10).dropna(subset=[ycol, *extra])
        base = s[ycol].mean()
        for lab, ss in (("0-120 km", s), ("0-60 km", s[s[f"dist_{h}_km"] <= 60]),
                        ("west", s[s.grid_centroid_lon < HUBS[h][1]]), ("east", s[s.grid_centroid_lon >= HUBS[h][1]])):
            r, _ = rh.run_fit(ss, ycol, ["d10", *extra], ("year", *fe_extra))
            out_rows.append({"check": tag, "test": f"H1 decay {lab}", "sample": h, "coef": r["coef"], "effect_pct": eff(r["coef"], base),
                             "p_cluster": r["p_cluster"], "p_wild": r["p_wild"], "n": r["n"], "n_blocks": r["n_blocks"]})
        d = s[f"dist_{h}_km"]
        s3 = s[(d <= rh.NEAR_KM) | d.between(*rh.RING)].assign(near=lambda x: (x[f"dist_{h}_km"] <= rh.NEAR_KM).astype(float))
        r, _ = rh.run_fit(s3, ycol, ["near", *extra], ("year", *fe_extra))
        rb = s3[s3.near == 0][ycol].mean()
        out_rows.append({"check": tag, "test": "H3 near vs ring", "sample": h, "coef": r["coef"],
                         "effect_pct": eff(r["coef"], rb), "p_cluster": r["p_cluster"], "p_wild": r["p_wild"], "n": r["n"], "n_blocks": r["n_blocks"]})
    rs = cs[cs.dist_region_km <= 30].dropna(subset=[ycol, *extra])
    for a_, b_ in (("Stockholm", "Mariehamn"), ("Turku", "Mariehamn"), ("Stockholm", "Turku")):
        s = rs[rs.region.isin([a_, b_])].assign(isA=lambda x: (x.region == a_).astype(float))
        r, _ = rh.run_fit(s, ycol, ["isA", *extra], ("year",))
        out_rows.append({"check": tag, "test": "H2 level within 30 km", "sample": f"{a_} vs {b_}", "coef": r["coef"],
                         "effect_pct": eff(r["coef"], s[s.isA == 0][ycol].mean()), "p_cluster": r["p_cluster"], "p_wild": r["p_wild"],
                         "n": r["n"], "n_blocks": r["n_blocks"]})


def weekday_season(run, d, g, wind, out):
    years = sorted(d.date.dt.year.unique())
    rows = []
    for hub in HUBS:
        s = hub_series(d, g, hub, "nrti", "ring60_120")
        s = add_daytype(s, holiday_set("SE" if hub == "Stockholm" else "FI", years))
        s = s.merge(wind.loc[wind.hub == hub, ["date", "wind_speed_10m"]], on="date", how="left")
        for season, months in SEASONS.items():
            x = s[s.month.isin(months)].dropna(subset=["wind_speed_10m"])
            x = x[x.daytype.isin(["workday", "sunday"])].copy()
            m = smf.ols("delta ~ C(daytype, Treatment('workday')) + C(month) + C(year) + wind_speed_10m", data=x)
            term = "C(daytype, Treatment('workday'))[T.sunday]"
            hac = m.fit(cov_type="HAC", cov_kwds={"maxlags": 7})
            wcl = m.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(x.week)[0]})
            rows.append({"hub": hub, "season": season, "sunday_change_umol": hac.params[term], "p_hac": hac.pvalues[term],
                         "p_week_cluster": wcl.pvalues[term], "workday_enh_umol": x[x.daytype == "workday"].delta.mean(),
                         "n_workdays": int((x.daytype == "workday").sum()), "n_sundays": int((x.daytype == "sunday").sum())})
    res = pd.DataFrame(rows)
    res.to_csv(out / "C2_weekday_by_season.csv", index=False)
    return res


# ---------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--nboot-wild", type=int, default=999)
    a = ap.parse_args()
    rh.NBOOT = a.nboot_wild
    run = a.run_dir
    out = run / "analysis" / "extra_checks"
    out.mkdir(parents=True, exist_ok=True)
    meta = {"wild_reps": rh.NBOOT, "week_boot_reps": NBOOT, "annulus_km": ANN, "ring_km": RING, "min_wind_ms": MIN_WIND}

    g = pd.read_csv(run / "inputs" / "grid_cells.csv")
    g["block"] = rh.blocks(g, *rh.BLOCKS[0])
    rd = pd.DataFrame({r: g[[f"dist_{h}_km" for h, rr in rh.REGION_OF_HUB.items() if rr == r]].min(axis=1) for r in ("Stockholm", "Turku", "Mariehamn")})
    g["region"], g["dist_region_km"] = rd.idxmin(axis=1), rd.min(axis=1)
    lc_file = run / "aux" / "landcover" / "worldcover2021_fractions.parquet"
    if lc_file.exists():
        g = g.merge(pd.read_parquet(lc_file), on="grid_cell_id", how="left")

    wind = pd.read_parquet(run / "aux" / "era5_hub_wind" / "hub_wind_daily.parquet")
    wind["date"] = pd.to_datetime(wind["date"])
    d = load_daily(run)

    print("C1 wind ...", flush=True)
    c1 = wind_check(run, d, g, wind, out)
    print(c1.round(3).to_string(), flush=True)
    pl = wind_placebo(d, g, wind, out)
    meta["wind_placebo"] = {"n_points": int(len(pl)), "mean": float(pl.downwind_minus_upwind_umol.mean()),
                            "sd": float(pl.downwind_minus_upwind_umol.std()),
                            "q025_q975": pl.downwind_minus_upwind_umol.quantile([0.025, 0.975]).tolist(),
                            "max": float(pl.downwind_minus_upwind_umol.max())}
    print("wind placebo:", meta["wind_placebo"], flush=True)

    # weekly panel -> cell-season means for both seasons
    wk = pd.concat([pd.read_parquet(f) for f in sorted((run / "aux" / "no2").glob("20*.parquet"))])
    wk["week_start_utc"] = pd.to_datetime(wk.week_start_utc, utc=True)
    wk["year"], wk["month"] = wk.week_start_utc.dt.year, wk.week_start_utc.dt.month
    wk["lno2"] = np.log(wk.no2_mean_t.where(wk.no2_mean_t > 0))
    cov = []
    for season, months in SEASONS.items():
        s = wk[wk.month.isin(months)]
        cov.append({"season": season, "share_cell_weeks_valid": float(s.no2_mean_t.notna().mean()),
                    "share_valid_le0_dropped_by_log": float((s.no2_mean_t <= 0).sum() / s.no2_mean_t.notna().sum())})
    meta["coverage"] = cov
    print(cov, flush=True)

    rows = []
    print("C2 season ...", flush=True)
    for season, months in SEASONS.items():
        cs = cell_means(wk, months).merge(g, on="grid_cell_id")
        core_tests(cs, f"season {season} (log)", rows)
        if season == "OctMar":
            core_tests(cs, "OctMar linear umol/m2 (keeps values <= 0)", rows, ycol="lin")
    c2w = weekday_season(run, d, g, wind, out)
    print(c2w.round(4).to_string(), flush=True)

    cs = cell_means(wk, SEASONS["AprSep"]).merge(g, on="grid_cell_id")
    print("C4 linear scale ...", flush=True)
    core_tests(cs, "AprSep linear umol/m2 (keeps values <= 0)", rows, ycol="lin")

    if "land_frac_no2box" in g:
        print("C3 land/built controls ...", flush=True)
        core_tests(cs, "AprSep log + land & built fraction (NO2 box)", rows, extra=("land_frac_no2box", "built_frac_no2box"))
        vd = pd.read_parquet(run / "aux" / "vessel_density" / "annual_2021_2024.parquet")
        vd["vd"] = np.log1p(vd.vd_annual_cellmean)
        s = cs.merge(vd[["grid_cell_id", "year", "vd"]], on=["grid_cell_id", "year"]).dropna(subset=["vd", "no2"])
        s = s[s.dist_region_km <= rh.RADIUS_KM].assign(d10=lambda x: x.dist_region_km / 10)
        for lab, cols in (("vd + distance", ["vd", "d10"]), ("vd + distance + land + built", ["vd", "d10", "land_frac_no2box", "built_frac_no2box"])):
            r, _ = rh.run_fit(s, "no2", cols, ("region", "year"))
            rows.append({"check": "H4 vessel density, cell-year 2022-2024", "test": lab, "sample": "all regions <=120 km",
                         "coef": r["coef"], "effect_pct": 100 * (np.exp(r["coef"]) - 1), "p_cluster": r["p_cluster"],
                         "p_wild": r["p_wild"], "n": r["n"], "n_blocks": r["n_blocks"]})
        lc = g[["grid_cell_id", "land_frac_no2box", "built_frac_no2box"]]
        hubdesc = []
        for h in HUBS:
            near = g[g[f"dist_{h}_km"] <= rh.NEAR_KM]
            hubdesc.append({"hub": h, "near_land_frac": near.land_frac_no2box.mean(), "near_built_frac": near.built_frac_no2box.mean(),
                            "n_near_cells": len(near)})
        meta["near_hub_landcover"] = hubdesc
        print(pd.DataFrame(hubdesc).round(3).to_string())
    else:
        print("landcover file missing: C3 skipped")
    res = pd.DataFrame(rows)
    res.to_csv(out / "C2_C4_core_tests.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.round(4).to_string())
    (out / "extra_checks_meta.json").write_text(json.dumps(meta, indent=2, default=float))


if __name__ == "__main__":
    main()
