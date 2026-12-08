"""How much NO2 does the wind carry from shipping at sea to the coast and the port cities?

Idea: on each day, every grid cell receives air that passed over some ships and some land sources.
Which ones depends on that day's wind. If ship NOx reaches the cell, the cell's NO2 should rise on days
when more shipping lies upwind, after accounting for what lies upwind on land (cities, roads, power
plants). The land term does the "subtract the city" step statistically rather than by subtraction.

Exposure of receptor cell i on day t (wind from direction phi_t at speed u_t, from the nearest hub):
    E_it = sum_j  Q_j * exp(-0.5 (dtheta_ij / sigma)^2) * exp(-d_ij / (u_t * tau)) / u_t
  j        source cells within 150 km (own cell excluded)
  Q_j      source strength. Ships (main): EMODnet vessel density, mean 2021-2024 (observed AIS traffic).
           Land: EDGAR v8.1 2022 NOx (t/yr), TOTALS - TNR_Ship. Alternative ship map: EDGAR TNR_Ship.
           When both ship maps enter one model, EMODnet keeps the effect and EDGAR drops to ~0, so EMODnet is main.
  dtheta   angle between the bearing receptor->source and the wind-from direction (0 = straight upwind)
  sigma    20 deg plume spread; tau = 3 h NO2 lifetime (Ialongo et al. 2014: 3-3.5 h over the Baltic)
  1/u      dilution; u * tau = e-folding transport distance
Wind is binned (5 deg, 11 speed bins) so exposures are precomputed once per bin.

Model (Apr-Sep, NRTI, days with wind >= 2 m/s at the nearest hub, receptors <= 120 km from a hub):
    NO2_it = a_i + g_{t,region} + b_ship * Eship_it + b_land * Eland_it + e
  a_i              cell fixed effect (everything permanent about the place, incl. the sea/land retrieval)
  g_{t,region}     day x nearest-hub fixed effect (regional weather and background on that day)
  SEs clustered by ISO week (spatial correlation within days and serial correlation across days).
Checks:
  permutation      wind of each day replaced by the wind of another day in the same calendar month (same
                   hub), 200 times -> null distribution of b_ship; calibrated p = rank
  falsification    add DOWNWIND exposures (wind rotated 180 deg); they should have no effect
Sensitivities: EDGAR ship map and both maps together; lane-only ships (sources > 15 km from every hub); land or sea receptors
only; OFFL; all year; tau 2 h / 5 h; sigma 30 deg; fixed 50 km decay; cell x month FE.

Contribution at each hub: b x mean exposure over the sample days, for near cells (<= 15 km) and the
60-120 km ring (as in weekday_weekend); the ship part of the hub enhancement is b_ship x (E_near - E_ring).
Linear extrapolation from day-to-day variation to the mean level; transported (advected) part only:
ships at berth inside the hub's own cell are not separable from the city.

Output: <run-dir>/analysis/ship_transport/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_panel_extended import HUBS  # noqa: E402

UMOL = 1e6
DMAX, MIN_WIND, RADIUS = 150.0, 2.0, 120.0
NEAR_KM, RING, EXCL_KM = 15.0, (60.0, 120.0), 30.0
LANE_EXCL_KM = 15.0
DIR_BIN = 5.0
SPEED_EDGES = np.array([2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 99.0])
SPEED_MID = np.array([2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 11.0, 13.5, 17.0])
REGION_OF_HUB = {"Stockholm": "Stockholm", "Turku": "Turku", "Naantali": "Turku", "Mariehamn": "Mariehamn"}
KERNELS = {"main": dict(tau=3.0, sigma=20.0, fixed=None), "tau2h": dict(tau=2.0, sigma=20.0, fixed=None),
           "tau5h": dict(tau=5.0, sigma=20.0, fixed=None), "sigma30": dict(tau=3.0, sigma=30.0, fixed=None),
           "fixed50km": dict(tau=None, sigma=20.0, fixed=50.0)}
SRC_COLS = ["land_edgar", "ship_edgar", "ship_vd", "ship_edgar_lanes", "ship_vd_lanes", "land_area"]
NPERM = 200
RNG = np.random.default_rng(20261208)


def hav_km(la0, lo0, la, lo):
    p0, p1 = np.radians(la0), np.radians(la)
    a = np.sin((p1 - p0) / 2) ** 2 + np.cos(p0) * np.cos(p1) * np.sin(np.radians(lo - lo0) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def bearing(la0, lo0, la, lo):
    p0, p1 = np.radians(la0), np.radians(la)
    dl = np.radians(lo - lo0)
    return (np.degrees(np.arctan2(np.sin(dl) * np.cos(p1), np.cos(p0) * np.sin(p1) - np.sin(p0) * np.cos(p1) * np.cos(dl))) + 360) % 360


def sources(run: Path, g: pd.DataFrame) -> pd.DataFrame:
    e = pd.read_parquet(run / "aux/edgar/edgar_v81_nox_2022_studybox.parquet")
    e["key"] = e.lat.round(2).astype(str) + "_" + e.lon.round(2).astype(str)
    p = e.pivot_table(index="key", columns="sector", values="nox_t_per_yr", aggfunc="sum")
    s = g[["grid_cell_id", "grid_centroid_lat", "grid_centroid_lon"]].copy()
    s["key"] = s.grid_centroid_lat.round(2).astype(str) + "_" + s.grid_centroid_lon.round(2).astype(str)
    s = s.merge(p[["TOTALS", "TNR_Ship"]].reset_index(), on="key", how="left")
    s["ship_edgar"] = s.TNR_Ship.fillna(0.0)
    s["land_edgar"] = (s.TOTALS - s.TNR_Ship).fillna(0.0).clip(lower=0)
    vd = pd.read_parquet(run / "aux/vessel_density/annual_2021_2024.parquet")
    vd = vd.groupby("grid_cell_id").vd_annual_cellmean.mean()
    s["ship_vd"] = s.grid_cell_id.map(vd).fillna(0.0)
    hubd = np.min([hav_km(la, lo, s.grid_centroid_lat.values, s.grid_centroid_lon.values) for la, lo in HUBS.values()], axis=0)
    s["ship_edgar_lanes"] = np.where(hubd > LANE_EXCL_KM, s.ship_edgar, 0.0)
    s["ship_vd_lanes"] = np.where(hubd > LANE_EXCL_KM, s.ship_vd, 0.0)
    s["land_area"] = g.land_frac_cell.fillna(0.0).values  # air-mass control: how much land (vs sea) the air crossed
    s.attrs["edgar_matched_cells"] = int(s.TOTALS.notna().sum())
    return s


def exposure_tables(rec: pd.DataFrame, src: pd.DataFrame) -> dict:
    """E[kernel] -> array (n_src_cols, n_rec, n_dir, n_speed) for wind FROM each direction bin."""
    rla, rlo = rec.grid_centroid_lat.values[:, None], rec.grid_centroid_lon.values[:, None]
    sla, slo = src.grid_centroid_lat.values[None, :], src.grid_centroid_lon.values[None, :]
    d = hav_km(rla, rlo, sla, slo)
    ri, sj = np.nonzero((d > 1.0) & (d <= DMAX))
    dd = d[ri, sj].astype(np.float32)
    brg = bearing(rla, rlo, sla, slo)[ri, sj].astype(np.float32)
    del d
    Q = src[SRC_COLS].values.T.astype(np.float64)[:, sj]  # (n_cols, n_pairs)
    dirs = np.arange(0, 360, DIR_BIN)
    nr = len(rec)
    out = {}
    for kname, k in KERNELS.items():
        E = np.zeros((len(SRC_COLS), nr, len(dirs), len(SPEED_MID)), np.float32)
        for a, phi in enumerate(dirs):
            dth = np.abs((brg - phi + 180) % 360 - 180)
            m = dth < 3 * k["sigma"]
            A, dm, rm, Qm = np.exp(-0.5 * (dth[m] / k["sigma"]) ** 2), dd[m], ri[m], Q[:, m]
            for b, u in enumerate(SPEED_MID):
                w = A * np.exp(-dm / k["fixed"]) if k["fixed"] else A * np.exp(-dm / (u * 3.6 * k["tau"])) / u
                for c in range(len(SRC_COLS)):
                    E[c, :, a, b] = np.bincount(rm, weights=w * Qm[c], minlength=nr)
                if k["fixed"]:
                    E[:, :, a, b + 1:] = E[:, :, a, b:b + 1]
                    break
        out[kname] = E
    return out


def demean(X: np.ndarray, groups: list, tol=1e-10, maxit=2000) -> tuple[np.ndarray, int]:
    X = np.array(X, dtype=np.float64, copy=True)
    if X.ndim == 1:
        X = X[:, None]
    cnt = [np.bincount(gi).astype(float) for gi in groups]
    scale = np.maximum(X.std(0), 1e-30)
    for it in range(maxit):
        worst = 0.0
        for gi, c in zip(groups, cnt):
            for j in range(X.shape[1]):
                mu = np.bincount(gi, weights=X[:, j], minlength=len(c)) / np.maximum(c, 1)
                X[:, j] -= mu[gi]
                worst = max(worst, np.abs(mu).max() / scale[j])
        if worst < tol:
            return X, it + 1
    return X, maxit


def ols_cluster(y, X, cl):
    XtX = X.T @ X
    b = np.linalg.solve(XtX, X.T @ y)
    e = y - X @ b
    G = cl.max() + 1
    S = np.zeros((G, X.shape[1]))
    np.add.at(S, cl, X * e[:, None])
    inv = np.linalg.inv(XtX)
    V = inv @ (S.T @ S) @ inv * G / (G - 1)
    se = np.sqrt(np.diag(V))
    p = 2 * stats.t.sf(np.abs(b / se), G - 1)
    return b, se, p, int(G)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=Path(__file__).resolve().parents[2] / "data/runs/hubs_2021_2025_20261206")
    ap.add_argument("--nperm", type=int, default=NPERM)
    a = ap.parse_args()
    run = a.run_dir
    out = run / "analysis" / "ship_transport"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    g = pd.read_csv(run / "inputs/grid_cells.csv")
    lc = pd.read_parquet(run / "aux/landcover/worldcover2021_fractions.parquet")[["grid_cell_id", "land_frac_cell"]]
    g = g.merge(lc, on="grid_cell_id", how="left")
    src = sources(run, g)
    rec = g[g.dist_nearest_hub_km <= RADIUS].reset_index(drop=True)
    rec["ridx"] = np.arange(len(rec))
    print(f"receptors {len(rec)}, sources {len(src)}, EDGAR matched {src.attrs['edgar_matched_cells']}", flush=True)
    src_tot = src[SRC_COLS].sum().to_dict()

    E = exposure_tables(rec, src)
    print(f"exposure tables {time.time() - t0:.0f}s", flush=True)

    # daily NO2 rows
    d = pd.concat([pd.read_parquet(run / f"aux/no2_daily/{y}.parquet", columns=["grid_cell_id", "date", "nrti_mean", "offl_mean"])
                   for y in range(2021, 2026)], ignore_index=True)
    d = d.merge(rec[["grid_cell_id", "ridx", "nearest_hub"]], on="grid_cell_id")
    d["date"] = pd.to_datetime(d.date)
    w = pd.read_parquet(run / "aux/era5_hub_wind/hub_wind_daily.parquet")[["hub", "date", "wind_speed_10m", "wind_from_deg"]]
    w["date"] = pd.to_datetime(w.date)
    d = d.merge(w, left_on=["nearest_hub", "date"], right_on=["hub", "date"])
    d = d[d.wind_speed_10m >= MIN_WIND].drop(columns="hub")
    d["month"], d["year"] = d.date.dt.month, d.date.dt.year
    iso = d.date.dt.isocalendar()
    d["week"] = pd.factorize(iso.year.astype(str) + "-" + iso.week.astype(str))[0]
    d["dbin"] = (np.round(d.wind_from_deg / DIR_BIN).astype(int) % int(360 / DIR_BIN))
    d["dbin_down"] = (d.dbin + int(180 / DIR_BIN)) % int(360 / DIR_BIN)
    d["sbin"] = np.clip(np.searchsorted(SPEED_EDGES, d.wind_speed_10m.values, side="right") - 1, 0, len(SPEED_MID) - 1)
    d["dayreg"] = pd.factorize(d.date.astype(str) + "_" + d.nearest_hub)[0]
    land_rec = rec.land_frac_cell.fillna(0).values >= 0.5

    def expo(kname, col, r, db, sb):
        return E[kname][SRC_COLS.index(col), r, db, sb].astype(np.float64)

    def fit(sample: pd.DataFrame, ycol: str, terms: list, fe="cell", ret_parts=False):
        s = sample.dropna(subset=[ycol])
        y = s[ycol].values * UMOL
        r, db, sb = s.ridx.values, s.dbin.values, s.sbin.values
        X = np.column_stack([expo(k, c, r, s.dbin_down.values if down else db, sb) for (k, c, down) in terms])
        g1 = pd.factorize(s.ridx.astype(str) + ("_" + s.month.astype(str) if fe == "cell_month" else ""))[0]
        g2 = pd.factorize(s.dayreg)[0]
        Z, it = demean(np.column_stack([y, X]), [g1, g2])
        b, se, p, G = ols_cluster(Z[:, 0], Z[:, 1:], pd.factorize(s.week)[0])
        res = dict(b=b, se=se, p=p, G=G, n=len(s), cells=int(s.ridx.nunique()), days=int(s.date.nunique()), iters=it)
        if ret_parts:
            res.update(s=s, Zy=Z[:, 0], g=[g1, g2], cl=pd.factorize(s.week)[0])
        return res

    apr = d[d.month.between(4, 9)]
    T = lambda k, c, down=False: (k, c, down)  # noqa: E731
    M = "main: EMODnet ship traffic + land"
    V = lambda k="main", down=False: T(k, "ship_vd", down)  # noqa: E731
    L = lambda k="main", down=False: T(k, "land_edgar", down)  # noqa: E731
    specs = [
        (M, apr, "nrti_mean", [V(), L()], "cell"),
        ("both ship maps (EMODnet vs EDGAR)", apr, "nrti_mean", [V(), T("main", "ship_edgar"), L()], "cell"),
        ("EDGAR ship emissions + land", apr, "nrti_mean", [T("main", "ship_edgar"), L()], "cell"),
        ("lanes only (ships > 15 km from hubs)", apr, "nrti_mean", [T("main", "ship_vd_lanes"), L()], "cell"),
        ("lanes only, EDGAR", apr, "nrti_mean", [T("main", "ship_edgar_lanes"), L()], "cell"),
        ("+ upwind land area (air-mass control)", apr, "nrti_mean", [V(), L(), T("main", "land_area")], "cell"),
        ("falsification: + downwind exposures", apr, "nrti_mean", [V(), L(), V(down=True), L(down=True)], "cell"),
        ("falsification with air-mass control", apr, "nrti_mean",
         [V(), L(), T("main", "land_area"), V(down=True), L(down=True), T("main", "land_area", True)], "cell"),
        ("land receptors only", apr[land_rec[apr.ridx.values]], "nrti_mean", [V(), L()], "cell"),
        ("sea receptors only", apr[~land_rec[apr.ridx.values]], "nrti_mean", [V(), L()], "cell"),
        ("OFFL product", apr, "offl_mean", [V(), L()], "cell"),
        ("all year", d, "nrti_mean", [V(), L()], "cell"),
        ("lifetime 2 h", apr, "nrti_mean", [V("tau2h"), L("tau2h")], "cell"),
        ("lifetime 5 h", apr, "nrti_mean", [V("tau5h"), L("tau5h")], "cell"),
        ("plume spread 30 deg", apr, "nrti_mean", [V("sigma30"), L("sigma30")], "cell"),
        ("fixed 50 km decay, no dilution", apr, "nrti_mean", [V("fixed50km"), L("fixed50km")], "cell"),
        ("cell x month FE", apr, "nrti_mean", [V(), L()], "cell_month"),
    ]
    rows, fits = [], {}
    for name, s, ycol, terms, fe in specs:
        f = fit(s, ycol, terms, fe, ret_parts=(name.startswith("main")))
        fits[name] = (f, terms)
        for (k, c, down), b, se, p in zip(terms, f["b"], f["se"], f["p"]):
            rows.append({"spec": name, "term": ("downwind " if down else "upwind ") + c, "kernel": k, "coef": b, "se": se,
                         "t": b / se, "p_cluster_week": p, "ci_lo": b - stats.t.ppf(0.975, f["G"] - 1) * se,
                         "ci_hi": b + stats.t.ppf(0.975, f["G"] - 1) * se, "n": f["n"], "cells": f["cells"], "days": f["days"],
                         "week_clusters": f["G"], "fe": fe, "demean_iters": f["iters"]})
        print(f"{name:48s} " + "  ".join(f"{c}{'(dn)' if dn else ''}={b:.4g} (t={b / se:.1f})" for (k, c, dn), b, se in zip(terms, f["b"], f["se"])), flush=True)
    coef = pd.DataFrame(rows)

    # permutation null for the main spec: wind of each sample day replaced by another day's (same hub, same calendar month)
    fm, terms = fits[M]
    s = fm["s"]
    days = s[["date", "nearest_hub", "month", "dbin", "sbin"]].drop_duplicates(["date", "nearest_hub"])
    null = []
    for k in range(a.nperm):
        perm = []
        for (hub, mo), gd in days.groupby(["nearest_hub", "month"]):
            idx = RNG.permutation(len(gd))
            perm.append(pd.DataFrame({"date": gd.date.values, "nearest_hub": hub, "pd": gd.dbin.values[idx], "ps": gd.sbin.values[idx]}))
        perm = pd.concat(perm)
        sp = s[["date", "nearest_hub", "ridx"]].merge(perm, on=["date", "nearest_hub"], how="left")
        X = np.column_stack([expo("main", c, sp.ridx.values, sp["pd"].values, sp["ps"].values) for (_, c, _) in terms])
        Z, _ = demean(X, fm["g"])
        b = np.linalg.lstsq(Z, fm["Zy"], rcond=None)[0]
        null.append({"perm": k, "b_ship": b[0], "b_land": b[1]})
        if (k + 1) % 25 == 0:
            print(f"perm {k + 1}/{a.nperm} {time.time() - t0:.0f}s", flush=True)
    null = pd.DataFrame(null)
    null.to_csv(out / "T3_permutation_null_main.csv", index=False)
    bs, bl = fm["b"][0], fm["b"][1]
    perm_p = {"ship": float((1 + (np.abs(null.b_ship) >= abs(bs)).sum()) / (len(null) + 1)),
              "land": float((1 + (np.abs(null.b_land) >= abs(bl)).sum()) / (len(null) + 1))}
    coef["p_permutation"] = np.nan
    mi = coef.spec == M
    coef.loc[mi & (coef.term == "upwind ship_vd"), "p_permutation"] = perm_p["ship"]
    coef.loc[mi & (coef.term == "upwind land_edgar"), "p_permutation"] = perm_p["land"]
    coef.to_csv(out / "T1_coefficients.csv", index=False)

    # contributions at each hub
    crow = []
    for name in [M, "lanes only (ships > 15 km from hubs)", "+ upwind land area (air-mass control)", "EDGAR ship emissions + land"]:
        f, terms = fits[name]
        s0 = apr.dropna(subset=["nrti_mean"])
        for hub in HUBS:
            near = set(rec.loc[rec[f"dist_{hub}_km"] <= NEAR_KM, "ridx"])
            rmask = rec[f"dist_{hub}_km"].between(*RING)
            for o in HUBS:
                if REGION_OF_HUB[o] != REGION_OF_HUB[hub]:
                    rmask &= rec[f"dist_{o}_km"] > EXCL_KM
            ring = set(rec.loc[rmask, "ridx"])
            sn, sr = s0[s0.ridx.isin(near)], s0[s0.ridx.isin(ring)]
            obs = sn.nrti_mean.mean() * UMOL - sr.nrti_mean.mean() * UMOL
            tcrit = stats.t.ppf(0.975, f["G"] - 1)
            for (k, c, _), b, se in zip(terms, f["b"], f["se"]):
                en = expo(k, c, sn.ridx.values, sn.dbin.values, sn.sbin.values).mean()
                er = expo(k, c, sr.ridx.values, sr.dbin.values, sr.sbin.values).mean()
                crow.append({"spec": name, "hub": hub, "source": c, "coef": b,
                             "contribution_near_umol": b * en, "near_ci_lo": (b - tcrit * se) * en, "near_ci_hi": (b + tcrit * se) * en, "contribution_ring_umol": b * er,
                             "contribution_to_enhancement_umol": b * (en - er),
                             "ci_lo": (b - tcrit * se) * (en - er), "ci_hi": (b + tcrit * se) * (en - er),
                             "observed_enhancement_umol": obs, "share_of_observed_enhancement": b * (en - er) / obs if obs > 0.5 else np.nan,
                             "mean_near_no2_umol": sn.nrti_mean.mean() * UMOL, "n_near_cells": len(near), "n_ring_cells": len(ring)})
    contrib = pd.DataFrame(crow)
    emis = contrib[contrib.source != "land_area"].copy()
    tot = emis.groupby(["spec", "hub"]).contribution_near_umol.transform("sum")
    contrib["share_of_modelled_transported_no2_near"] = (emis.contribution_near_umol / tot).reindex(contrib.index)
    contrib.to_csv(out / "T2_hub_contributions.csv", index=False)

    # T4: ship NO2 arriving at every cell (Apr-Sep mean over sample days, real wind), both ship maps
    s0 = apr.dropna(subset=["nrti_mean"])
    cell = pd.DataFrame({"ridx": s0.ridx.values, "no2_umol": s0.nrti_mean.values * UMOL})
    for name, col in ((M, "ship_vd"), ("EDGAR ship emissions + land", "ship_edgar")):
        b = fits[name][0]["b"][0]
        cell[f"ship_no2_{col}_umol"] = b * expo("main", col, s0.ridx.values, s0.dbin.values, s0.sbin.values)
    cell = cell.groupby("ridx").mean().join(rec.set_index("ridx")[["grid_cell_id", "grid_centroid_lat", "grid_centroid_lon",
                                                                     "land_frac_cell", "nearest_hub", "dist_nearest_hub_km"]])
    cell["area_type"] = pd.cut(cell.land_frac_cell.fillna(0), [-1, 0.05, 0.5, 0.95, 2],
                               labels=["open sea", "coast (mostly sea)", "coast (mostly land)", "inland"]).astype(str)
    for col in ("ship_edgar", "ship_vd"):
        cell[f"ship_share_{col}_pct"] = 100 * cell[f"ship_no2_{col}_umol"] / cell.no2_umol
    cell.reset_index(drop=True).to_csv(out / "T4_cell_ship_no2_AprSep.csv", index=False)
    print(cell.groupby("area_type")[[c for c in cell.columns if c.startswith("ship_")] + ["no2_umol"]].mean().round(2).to_string())

    meta = {"receptors": int(len(rec)), "sources": int(len(src)), "edgar_matched_cells": src.attrs["edgar_matched_cells"],
            "source_totals": src_tot, "kernels": KERNELS, "dmax_km": DMAX, "min_wind": MIN_WIND, "dir_bin_deg": DIR_BIN,
            "speed_edges": SPEED_EDGES.tolist(), "nperm": a.nperm, "perm_p": perm_p,
            "null_ship_mean": float(null.b_ship.mean()), "null_ship_sd": float(null.b_ship.std()),
            "null_land_mean": float(null.b_land.mean()), "null_land_sd": float(null.b_land.std()),
            "runtime_s": round(time.time() - t0, 1)}
    (out / "ship_transport_meta.json").write_text(json.dumps(meta, indent=2, default=float))
    pd.set_option("display.width", 250)
    print(json.dumps(meta, indent=1, default=float))
    print(coef[["spec", "term", "coef", "se", "t", "p_cluster_week", "p_permutation", "n"]].to_string())
    print(contrib[["spec", "hub", "source", "contribution_near_umol", "share_of_modelled_transported_no2_near", "contribution_to_enhancement_umol", "ci_lo", "ci_hi", "observed_enhancement_umol", "share_of_observed_enhancement"]].round(3).to_string())


if __name__ == "__main__":
    main()
