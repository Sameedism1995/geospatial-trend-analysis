"""Paper figures for the four-hub NO2 analysis (2021-2025).

Reads only existing outputs of build_panel_extended.py, weekday_weekend.py and robust_hubs.py
and writes PNG (300 dpi) + PDF to <run-dir>/figures/. Nothing is recomputed upstream.

Basemap: Natural Earth 10 m land (public domain), clipped to the study box and cached at
<run-dir>/aux/basemap/ne_10m_land_clip.geojson. Pass --land-geojson the first time.

Usage:
  .venv/bin/python scripts/hubs_2021_2025/make_paper_figures.py --run-dir data/runs/hubs_2021_2025_20261206 \
      [--land-geojson /path/to/ne_10m_land.geojson]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from shapely.geometry import box

HUBS = {"Stockholm": (59.3293, 18.0686), "Turku": (60.435, 22.225),
        "Naantali": (60.467, 22.033), "Mariehamn": (60.097, 19.934)}
REGION_OF_HUB = {"Stockholm": "Stockholm", "Turku": "Turku", "Naantali": "Turku", "Mariehamn": "Mariehamn"}
RADIUS_KM, EXCL_KM = 120, 30
OLD_AOI = (17.5, 58.7, 23.0, 61.0)  # lon0, lat0, lon1, lat1 of the earlier 504-cell grid
BBOX = (15.7, 58.0, 24.7, 61.8)

# Validated categorical slots 1-4 (dataviz reference palette, light mode). Two slots are < 3:1 on
# white, so every hub series also carries a marker shape and a direct text label.
COL = {"Stockholm": "#257de0", "Turku": "#f47230", "Naantali": "#00b894", "Mariehamn": "#6a4ce2"}
MRK = {"Stockholm": "o", "Turku": "s", "Naantali": "^", "Mariehamn": "D"}
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("blue_red", ["#0f4a96", "#519ced", "#efefef", "#f08a8b", "#b3201f"])
UMOL = 1e6
RNG_J = np.random.default_rng(1)

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})


def save(fig, out: Path, name: str):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", name)


def land(run: Path, src: str | None) -> gpd.GeoDataFrame:
    cache = run / "aux" / "basemap" / "ne_10m_land_clip.geojson"
    if not cache.exists():
        if not src:
            raise SystemExit("no basemap cache; pass --land-geojson ne_10m_land.geojson once")
        cache.parent.mkdir(parents=True, exist_ok=True)
        g = gpd.read_file(src).clip(box(*BBOX))
        g[["geometry"]].to_file(cache, driver="GeoJSON")
    return gpd.read_file(cache)


def map_axes(ax, lnd):
    lnd.boundary.plot(ax=ax, color="#3a3a3a", linewidth=0.35, zorder=3)
    ax.set_xlim(BBOX[0] + 0.1, BBOX[2] - 0.1)
    ax.set_ylim(BBOX[1] + 0.1, BBOX[3] - 0.1)
    ax.set_aspect(1 / np.cos(np.deg2rad(60)))
    ax.grid(False)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)


def circle(lat, lon, r_km, n=180):
    t = np.linspace(0, 2 * np.pi, n)
    dlat = r_km / 111.2 * np.sin(t)
    dlon = r_km / (111.2 * np.cos(np.deg2rad(lat))) * np.cos(t)
    return lon + dlon, lat + dlat


def hub_marks(ax, rings=True, labels=True):
    off = {"Stockholm": (0.12, -0.12, "left"), "Turku": (0.12, 0.05, "left"),
           "Naantali": (-0.12, 0.08, "right"), "Mariehamn": (-0.12, -0.1, "right")}
    for h, (la, lo) in HUBS.items():
        if rings and h != "Naantali":
            x, y = circle(la, lo, RADIUS_KM)
            ax.plot(x, y, color=INK, lw=0.6, ls=(0, (4, 3)), zorder=4)
        ax.plot(lo, la, MRK[h], ms=6, mfc=COL[h], mec="white", mew=1.0, zorder=6)
        if labels:
            dx, dy, ha = off[h]
            ax.text(lo + dx, la + dy, h, ha=ha, va="center", fontsize=8, color=INK, zorder=7,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))


def cell_grid(df, col):
    """Pivot cell values to a 0.1° lon/lat mesh."""
    lats = np.round(np.arange(58.15, 61.65 + 1e-9, 0.1), 2)
    lons = np.round(np.arange(15.85, 24.55 + 1e-9, 0.1), 2)
    z = (df.assign(la=df.grid_centroid_lat.round(2), lo=df.grid_centroid_lon.round(2))
         .pivot_table(index="la", columns="lo", values=col).reindex(index=lats, columns=lons))
    return np.append(lons - 0.05, lons[-1] + 0.05), np.append(lats - 0.05, lats[-1] + 0.05), z.values


def hub_sample(h, df):
    m = df[f"dist_{h}_km"] <= RADIUS_KM
    for o in HUBS:
        if o != h and REGION_OF_HUB[o] != REGION_OF_HUB[h]:
            m &= df[f"dist_{o}_km"] > EXCL_KM
    return df[m]


# --------------------------------------------------------------------------------------------
def fig1_map(cs, lnd, out):
    m = cs.groupby("grid_cell_id").agg(no2=("no2", "mean"), grid_centroid_lat=("grid_centroid_lat", "first"),
                                       grid_centroid_lon=("grid_centroid_lon", "first")).reset_index()
    m["umol"] = np.exp(m.no2) * UMOL
    X, Y, Z = cell_grid(m, "umol")
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    lo, hi = np.nanpercentile(Z, [2, 98])
    pc = ax.pcolormesh(X, Y, Z, cmap=SEQ, vmin=lo, vmax=hi, shading="flat", zorder=1)
    map_axes(ax, lnd)
    a0, b0, a1, b1 = OLD_AOI
    ax.plot([a0, a1, a1, a0, a0], [b0, b0, b1, b1, b0], color="#b3201f", lw=0.9, zorder=5)
    ax.text(a1 - 0.05, b1 - 0.07, "earlier 504-cell area", ha="right", va="top", fontsize=7, color="#b3201f", zorder=5,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
    hub_marks(ax)
    cb = fig.colorbar(pc, ax=ax, shrink=0.82, pad=0.02, extend="both")
    cb.set_label("Tropospheric NO₂, µmol m⁻²\n(Apr–Sep geometric mean, 2021–2025)")
    cb.outline.set_linewidth(0.4)
    ax.set_title("TROPOMI NO₂ on the 0.1° grid; dashed circles = 120 km around each hub", loc="left", color=INK)
    save(fig, out, "fig1_study_area_no2_map")


def fig2_profiles(cs, h1, out):
    hubs = ["Stockholm", "Turku", "Naantali", "Mariehamn"]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.6), sharey=True)
    for ax, h in zip(axs, hubs):
        s = hub_sample(h, cs).copy()
        s["d"] = s[f"dist_{h}_km"]
        s["sector"] = np.where(s.grid_centroid_lon < HUBS[h][1], "west", "east")
        s["bin"] = (s.d // 10) * 10 + 5
        for sec, ls in (("west", "-"), ("east", (0, (3, 2)))):
            b = s[s.sector == sec].groupby("bin").agg(v=("no2", "mean"), n=("no2", "count"))
            b = b[b.n >= 8]
            ax.plot(b.index, np.exp(b.v) * UMOL, ls=ls, color=COL[h], lw=1.6,
                    marker=MRK[h], ms=3.2, mfc=COL[h] if sec == "west" else "white", mec=COL[h], mew=0.9)
            ax.annotate(sec, (b.index[-1], np.exp(b.v.iloc[-1]) * UMOL), xytext=(2, 0),
                        textcoords="offset points", fontsize=7, color=INK2, va="center")
        p120 = h1[(h1.test == "H1 NO2 decay from hub (per 10 km)") & (h1["sample"] == h)
                  & (h1.period == "pooled (year FE)")].iloc[0]
        txt = [f"0–120 km: {p120.pct_per_10km:+.1f}%/10 km"]
        for sec in ("west", "east"):
            row = h1[(h1.test.str.contains("by sector")) & (h1["sample"] == f"{h} {sec}")]
            if len(row):
                txt.append(f"{sec}: {row.pct_per_10km.iloc[0]:+.1f}%")
        ax.text(0.03, 0.98, "\n".join(txt), transform=ax.transAxes, ha="left", va="top", fontsize=6.6, color=INK,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
        ax.set_title(h, loc="left", color=INK)
        ax.set_xlim(0, 135)
        ax.set_ylim(11.3, 23.5)
        ax.set_xticks([0, 30, 60, 90, 120])
        ax.set_xlabel("Distance from hub (km)")
    axs[0].set_ylabel("NO₂, µmol m⁻²\n(Apr–Sep, 2021–2025)")
    fig.suptitle("NO₂ against distance from each hub, west vs east of the hub (10 km bins)",
                 x=0.01, ha="left", fontsize=9, color=INK)
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "fig2_distance_profiles_by_sector")


def boot_mean_ci(df, col, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    wk = df.groupby("week")[col].agg(["sum", "count"])
    s, c = wk["sum"].to_numpy(), wk["count"].to_numpy()
    idx = rng.integers(0, len(wk), size=(n, len(wk)))
    bm = s[idx].sum(1) / c[idx].sum(1)
    return s.sum() / c.sum(), *np.percentile(bm, [2.5, 97.5])


def fig3_weekly(daily, out):
    d = daily[(daily["product"] == "nrti") & (daily.ring_def == "ring60_120") & daily.month.between(4, 9)
              & (daily.daytype != "holiday")].copy()
    d["dow"] = pd.to_datetime(d.date).dt.day_of_week
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    hubs = ["Stockholm", "Turku", "Naantali", "Mariehamn"]
    rows = []
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.5), sharey=True)
    for ax, h in zip(axs, hubs):
        dh = d[d.hub == h]
        st = [boot_mean_ci(dh[dh.dow == k], "delta", seed=k) for k in range(7)]
        m, lo, hi = map(np.array, zip(*st))
        rows += [{"hub": h, "dow": names[k], "mean_delta_umol": m[k], "lo": lo[k], "hi": hi[k],
                  "n_days": int((dh.dow == k).sum())} for k in range(7)]
        x = np.arange(7)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.vlines(x, lo, hi, color=COL[h], lw=1.4, alpha=0.55)
        ax.plot(x, m, color=COL[h], lw=1.0, marker=MRK[h], ms=5, mfc=COL[h], mec="white", mew=0.8)
        ax.set_xticks(x, ["M", "T", "W", "T", "F", "S", "S"])
        ax.grid(axis="x", visible=False)
        ax.axvspan(4.5, 6.5, color="#f2f2f2", zorder=0, lw=0)
        ax.set_title(h, loc="left", color=INK)
    axs[0].set_ylabel("Hub enhancement, µmol m⁻²\n(≤15 km minus 60–120 km ring)")
    fig.suptitle("Day-of-week NO₂ enhancement, Apr–Sep 2021–2025 (holidays removed; bars = 95% week-block bootstrap CI)",
                 x=0.01, ha="left", fontsize=9, color=INK)
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "fig3_day_of_week_enhancement")
    pd.DataFrame(rows).to_csv(out / "fig3_data.csv", index=False)


def fig4_sunday_map(sr, lnd, out):
    X, Y, Z = cell_grid(sr, "sun_over_work")
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    pc = ax.pcolormesh(X, Y, Z, cmap=DIV, vmin=0.8, vmax=1.2, shading="flat", zorder=1)
    map_axes(ax, lnd)
    hub_marks(ax, rings=False)
    cb = fig.colorbar(pc, ax=ax, shrink=0.82, pad=0.02, extend="both")
    cb.set_label("Sunday ÷ workday NO₂ (Apr–Sep, NRTI)")
    cb.outline.set_linewidth(0.4)
    ax.set_title("Sunday-to-workday NO₂ ratio per cell, 2021–2025 (blue = lower on Sundays)", loc="left", color=INK)
    save(fig, out, "fig4_sunday_workday_ratio_map")


def fig5_by_year(h6, out):
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    yrs = [2021, 2022, 2023, 2024, 2025]
    ax.axhline(1, color=INK2, lw=0.7)
    ax.text(2025.35, 1.0, "no enhancement", fontsize=6.8, color=INK2, va="bottom", ha="right")
    for _, r in h6.set_index("hub").loc[["Stockholm", "Turku", "Naantali", "Mariehamn"]].iterrows():
        v = [r[f"ratio_{y}"] for y in yrs]
        ax.plot(yrs, v, color=COL[r.name], lw=1.6, marker=MRK[r.name], ms=5, mfc=COL[r.name], mec="white", mew=0.8)
        ax.annotate(f"{r.name}  ({r.pct_change_of_ratio_per_year:+.1f}%/yr, p={r.p_df3:.2f})", (2025, v[-1]),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=7, color=INK)
    ax.set_xticks(yrs)
    ax.set_xlim(2020.7, 2025.4)
    ax.set_ylabel("Near-hub ÷ ring NO₂ (Apr–Sep)")
    ax.set_title("Hub enhancement by year", loc="left", color=INK)
    save(fig, out, "fig5_enhancement_by_year")


def fmt_p(p):
    return "p < 0.001" if p < 0.001 else (f"p = {p:.3f}" if p < 0.05 else f"p = {p:.2f}")


def fig6_forest(h1, cal, out):
    """Cross-sectional estimates with 95% CIs calibrated by the spatial null simulation
    (calibrated_tests.py): CI = coef +/- t*_cal x SE_cluster, t*_cal = 95th percentile of |t| under the null."""
    pct = lambda v: 100 * (np.exp(v) - 1)
    hubs = ["Stockholm", "Turku", "Naantali", "Mariehamn"]
    c = cal.set_index(["test", "sample"])
    tc, pc = "t_crit_95_calibrated__L fitted", "p_calibrated__L fitted"
    specs = [("0–120 km", "H1 NO2 decay from hub (per 10 km)", "{h}", "H1 decay 0-120 km"),
             ("0–60 km", "H1 NO2 decay from hub, 0-60 km (per 10 km)", "{h}", "H1 decay 0-60 km"),
             ("west sector", "H1 NO2 decay from hub, by sector (per 10 km)", "{h} west", "H1 decay west"),
             ("east sector", "H1 NO2 decay from hub, by sector (per 10 km)", "{h} east", "H1 decay east")]
    pooled = h1[h1.period.str.startswith("pooled")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.8), gridspec_kw={"width_ratios": [1.05, 1]})
    y, ticks, labs = 0, [], []
    for h in hubs:
        for lab, t, smp, ct in specs:
            r = pooled[(pooled.test == t) & (pooled["sample"] == smp.format(h=h))]
            if not len(r) or (ct, h) not in c.index:
                continue
            r, k = r.iloc[0], c.loc[(ct, h)]
            lo_, hi_ = r.coef - k[tc] * r.se_cluster, r.coef + k[tc] * r.se_cluster
            sig = k[pc] < 0.05
            a.plot([pct(lo_), pct(hi_)], [y, y], color=COL[h], lw=1.4)
            a.plot(pct(r.coef), y, MRK[h], ms=5, mfc=COL[h] if sig else "white", mec=COL[h], mew=1.0)
            ticks.append(y)
            labs.append(f"{h} · {lab}" if lab == "0–120 km" else lab)
            y -= 1
        y -= 0.6
    a.axvline(0, color=INK2, lw=0.7)
    a.set_yticks(ticks, labs, fontsize=7)
    a.grid(axis="y", visible=False)
    a.set_xlabel("NO₂ change per 10 km from hub (%)\nfilled = calibrated p < 0.05")
    a.set_title("(a) Distance decay, calibrated 95% CI", loc="left", color=INK)

    vs = [("Region + year FE", "H4 NO2 vs vessel density (region+year FE)", "cell mean, 2022-2024", ("H4 NO2 ~ vessel density", "region+year FE")),
          ("+ distance to hub", "H4 NO2 vs vessel density (region+year FE + distance to hub)", "cell mean, 2022-2024", ("H4 NO2 ~ vessel density", "+ distance")),
          ("All cells", "H5 monthly within-cell: NO2 vs vessel density (cell + year-month FE)", "all cells with monthly cell-mean vd", None),
          ("Stockholm region", "H5 monthly within-cell: NO2 vs vessel density (cell + year-month FE)", "Stockholm", None),
          ("Turku region", "H5 monthly within-cell: NO2 vs vessel density (cell + year-month FE)", "Turku", None),
          ("Mariehamn region", "H5 monthly within-cell: NO2 vs vessel density (cell + year-month FE)", "Mariehamn", None)]
    ticks, labs = [], []
    for i, (lab, t, smp, ck) in enumerate(vs):
        r = h1[(h1.test == t) & (h1["sample"] == smp)].iloc[0]
        yy = -i - (1.3 if i >= 2 else 0)
        if ck is not None:
            k = c.loc[ck]
            lo_, hi_, p = r.coef - k[tc] * r.se_cluster, r.coef + k[tc] * r.se_cluster, k[pc]
        else:
            lo_, hi_, p = r.ci95_low, r.ci95_high, r.p_cluster
        b.plot([pct(lo_), pct(hi_)], [yy, yy], color=INK, lw=1.3)
        b.plot(pct(r.coef), yy, "o", ms=5, mfc=INK if p < 0.05 else "white", mec=INK, mew=1.0)
        b.annotate(fmt_p(p), (pct(hi_), yy), xytext=(4, 0), textcoords="offset points", va="center", fontsize=6.5, color=INK2)
        ticks.append(yy)
        labs.append(lab)
    b.axvline(0, color=INK2, lw=0.7)
    b.set_yticks(ticks, labs, fontsize=7)
    b.grid(axis="y", visible=False)
    for yy, txt in ((0.75, "Cross-sectional, cell-year (calibrated)"), (-2.45, "Within-cell, monthly (block-clustered)")):
        b.text(0.02, yy, txt, transform=b.get_yaxis_transform(), fontsize=7, color=INK, style="italic", va="center")
    b.set_ylim(-6.8, 1.3)
    b.set_xlabel("NO₂ change per log-unit vessel density (%)\nfilled = p < 0.05")
    b.set_title("(b) NO₂ and EMODnet vessel density, 2022–2024", loc="left", color=INK)
    x0, x1 = b.get_xlim()
    b.set_xlim(x0, x1 + 0.25 * (x1 - x0))
    fig.tight_layout(w_pad=1.5)
    save(fig, out, "fig6_effect_estimates")


def fig7_wind(c1, prof, pl, out):
    hubs = ["Stockholm", "Turku", "Naantali", "Mariehamn"]
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.0], hspace=0.65, wspace=0.12)
    a = fig.add_subplot(gs[0, :])
    s = c1[c1.season == "AprSep"].set_index("hub")
    v = pl.downwind_minus_upwind_umol.values
    xp = 4.6 + RNG_J.uniform(-0.22, 0.22, len(v))
    a.scatter(xp, v, s=9, color="#b8b8b8", edgecolor="none", zorder=2)
    a.plot([4.3, 4.9], [np.median(v)] * 2, color=INK2, lw=1.2, zorder=3)
    for i, h in enumerate(hubs):
        r = s.loc[h]
        a.plot([i, i], [r.lo, r.hi], color=COL[h], lw=1.6, zorder=3)
        a.plot(i, r.downwind_minus_upwind_umol, MRK[h], ms=7, mfc=COL[h], mec="white", mew=0.9, zorder=4)
        a.annotate(f"{r.downwind_minus_upwind_umol:+.1f}", (i, r.hi), xytext=(0, 4), textcoords="offset points",
                   ha="center", fontsize=7, color=INK)
    a.axhline(0, color=INK2, lw=0.7)
    a.set_xticks(list(range(4)) + [4.6], hubs + [f"{len(v)} background\npoints (placebo)"])
    a.grid(axis="x", visible=False)
    a.set_xlim(-0.5, 5.1)
    a.set_ylabel("Downwind − upwind NO₂\n(µmol m⁻², 10–60 km)")
    a.set_title("(a) NO₂ excess when an area is downwind of the hub vs the same area upwind (Apr–Sep, 95% CI)",
                loc="left", color=INK)
    axs = [fig.add_subplot(gs[1, k]) for k in range(4)]
    for ax, h in zip(axs, hubs):
        p = prof[prof.hub == h]
        for pos, ls, mf in (("down", "-", True), ("up", (0, (3, 2)), False)):
            q = p[p.pos == pos].sort_values("bin")
            ax.plot(q.bin, q["mean"], ls=ls, color=COL[h], lw=1.5, marker=MRK[h], ms=3.5,
                    mfc=COL[h] if mf else "white", mec=COL[h], mew=0.9)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_title(h, loc="left", color=INK, fontsize=8.5)
        ax.set_xticks([15, 35, 55])
        ax.set_xlabel("Distance (km)")
        if ax is not axs[0]:
            ax.tick_params(labelleft=False)
    lo_ = min(ax.get_ylim()[0] for ax in axs)
    hi_ = max(ax.get_ylim()[1] for ax in axs)
    for ax in axs:
        ax.set_ylim(lo_, hi_)
    axs[0].set_ylabel("NO₂ minus ring\n(µmol m⁻²)")
    from matplotlib.lines import Line2D
    axs[-1].legend(handles=[Line2D([], [], color=INK2, lw=1.5, marker="o", ms=3.5, label="downwind"),
                            Line2D([], [], color=INK2, lw=1.5, ls=(0, (3, 2)), marker="o", ms=3.5, mfc="white", label="upwind")],
                   loc="upper right", fontsize=6.5, handlelength=2.2)
    fig.text(0.01, 0.47, "(b) NO₂ by distance in cells downwind (within ±30°) and upwind of the hub, relative to the same-day 60–120 km ring",
             fontsize=9, color=INK, ha="left")
    save(fig, out, "fig7_wind_test")


def fig8_ports(prof, p2, out):
    ports = ["Turku", "Naantali", "Mariehamn"]
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.9], hspace=0.7, wspace=0.15)
    axs = [fig.add_subplot(gs[0, k]) for k in range(3)]
    arr = prof[prof.metric == "arrivals"]
    for ax, pt in zip(axs, ports):
        for grp, ls, mf in (("ferry", "-", True), ("cargo", (0, (3, 2)), False)):
            r = arr[(arr.port == pt) & (arr.group == grp)]
            if not len(r):
                continue
            v = r[days].values[0].astype(float)
            if np.nanmean(v[:5]) < 0.3:  # too few calls/day for a meaningful profile (Mariehamn cargo)
                continue
            ax.plot(range(7), v / np.nanmean(v[:5]), ls=ls, color=COL[pt], lw=1.5, marker=MRK[pt], ms=4,
                    mfc=COL[pt] if mf else "white", mec=COL[pt], mew=0.9)
            ax.annotate(f"{grp} ({np.nanmean(v[:5]):.1f}/day)", (6, v[6] / np.nanmean(v[:5])), xytext=(-2, 6 if grp == "ferry" else -10),
                        textcoords="offset points", ha="right", fontsize=6.5, color=INK2)
        ax.axhline(1, color=INK2, lw=0.6)
        ax.axvspan(4.5, 6.5, color="#f2f2f2", zorder=0, lw=0)
        ax.set_xticks(range(7), ["M", "T", "W", "T", "F", "S", "S"])
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0.3, 1.6)
        ax.set_title(pt, loc="left", color=INK, fontsize=8.5)
        if ax is not axs[0]:
            ax.tick_params(labelleft=False)
    axs[0].set_ylabel("Port calls per day\n÷ workday mean")
    fig.text(0.01, 0.95, "(a) Port arrivals by weekday, 2021–2025 (holidays excluded; Digitraffic port calls)", fontsize=9, color=INK)
    b = fig.add_subplot(gs[1, :])
    d = p2[p2.season == "AprSep"]
    for i, pt in enumerate(ports):
        for j, (mdl, mf) in enumerate((("day type only", True), ("+ ferry & cargo hours 06-14", False))):
            r = d[(d.hub == pt) & (d.model == mdl)].iloc[0]
            yy = -(i * 2.6 + j)
            b.plot([r.sunday_coef_umol - 1.96 * r.sunday_se, r.sunday_coef_umol + 1.96 * r.sunday_se], [yy, yy], color=COL[pt], lw=1.4)
            b.plot(r.sunday_coef_umol, yy, MRK[pt], ms=6, mfc=COL[pt] if mf else "white", mec=COL[pt], mew=1.0)
            b.text(1.6, yy, f"{pt} · {'without' if j == 0 else 'with'} port activity: {r.sunday_coef_umol:+.2f} ({fmt_p(r.sunday_p)})",
                   va="center", fontsize=7, color=INK)
    b.axvline(0, color=INK2, lw=0.7)
    b.set_yticks([])
    b.grid(axis="y", visible=False)
    b.spines["left"].set_visible(False)
    b.set_xlim(-3.6, 6.4)
    b.set_xlabel("Sunday change in hub NO₂ enhancement (µmol m⁻², Apr–Sep, 95% CI, HAC)")
    b.set_title("(b) Sunday NO₂ drop without and with each day's ferry and cargo hours at berth (06–14 local) as controls",
                loc="left", color=INK)
    save(fig, out, "fig8_port_activity")


def fig9_ship_coast(cell, t2, lnd, out):
    fig = plt.figure(figsize=(7.4, 6.3))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], hspace=0.3, wspace=0.42)
    ax = fig.add_subplot(gs[0, :])
    X, Y, Z = cell_grid(cell, "ship_no2_ship_vd_umol")
    pc = ax.pcolormesh(X, Y, Z, cmap=SEQ, vmin=0, vmax=np.nanpercentile(Z, 98), shading="flat", zorder=1)
    map_axes(ax, lnd)
    ax.set_xlim(16.6, 24.0)
    ax.set_ylim(58.6, 61.3)
    hub_marks(ax, rings=False)
    cb = fig.colorbar(pc, ax=ax, shrink=0.9, pad=0.02, extend="max")
    cb.set_label("Ship NO₂ carried in by the wind\n(µmol m⁻², Apr–Sep 2021–2025)")
    cb.outline.set_linewidth(0.4)
    ax.set_title("(a) Ship NO₂ arriving at each place (from EMODnet ship traffic)", loc="left", color=INK, fontsize=8.5)

    col = "#1757ac"
    ax = fig.add_subplot(gs[1, 0])
    order = ["open sea", "coast (mostly sea)", "coast (mostly land)", "inland"]
    agg = cell.groupby("area_type").ship_share_ship_vd_pct.mean().reindex(order)
    x = np.arange(len(order))
    ax.bar(x, agg, width=0.6, color=col, zorder=2)
    for xx, v in zip(x, agg):
        ax.text(xx, v + 0.08, f"{v:.1f}%", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(x, ["open sea", "coast,\nsea side", "coast,\nland side", "inland"], fontsize=7.5)
    ax.set_ylabel("Ship share of NO₂ (%)")
    ax.set_ylim(0, agg.max() * 1.25)
    ax.grid(axis="x", visible=False)
    ax.set_title("(b) Ship share of NO₂ by area type", loc="left", color=INK, fontsize=8.5)

    ax = fig.add_subplot(gs[1, 1])
    hubs = ["Stockholm", "Turku", "Naantali", "Mariehamn"]
    r = t2[(t2.spec == "main: EMODnet ship traffic + land") & (t2.source == "ship_vd")].set_index("hub").reindex(hubs)
    y = np.arange(len(hubs))
    ax.errorbar(r.contribution_near_umol, y, xerr=[r.contribution_near_umol - r.near_ci_lo, r.near_ci_hi - r.contribution_near_umol],
                fmt="none", ecolor=col, lw=1.8, zorder=2)
    for yy, h, v, hi, tot in zip(y, hubs, r.contribution_near_umol, r.near_ci_hi, r.mean_near_no2_umol):
        ax.plot(v, yy, MRK[h], color=COL[h], mec="white", mew=0.8, ms=7, zorder=3)
        ax.text(hi + 0.07, yy, f"{100 * v / tot:.0f}% of NO₂", va="center", fontsize=7, color=INK2)
    ax.set_yticks(y, hubs)
    ax.invert_yaxis()
    ax.set_xlim(0, 2.9)
    ax.set_xlabel("Ship NO₂ within 15 km (µmol m⁻², 95% CI)")
    ax.grid(axis="y", visible=False)
    ax.set_title("(c) At each port", loc="left", color=INK, fontsize=8.5)
    save(fig, out, "fig9_ship_no2_on_the_coast")

CAPTIONS = """# Figure captions (draft)

Generated by `scripts/hubs_2021_2025/make_paper_figures.py` from run `{run}`. PNG (300 dpi) and PDF.

**Fig. 1** Study area and mean tropospheric NO₂ (Sentinel-5P TROPOMI NRTI L3, GEE, QA ≥ 0.75), April–September
2021–2025, geometric mean of weekly 0.1° cell values. Markers: Stockholm (●), Turku (■), Naantali (▲),
Mariehamn (◆). Dashed circles: 120 km analysis radius. Red box: extent of the earlier 504-cell grid.
Coastline: Natural Earth 10 m.

**Fig. 2** NO₂ against distance from each hub, split into cells west and east of the hub's longitude
(10 km bins, ≥ 8 cell-years per bin). Cells within 30 km of a hub in a different region are excluded.
Panel text: pooled slopes with year fixed effects (H1, `HUBS_ROBUST_TESTS_REPORT.md`).

**Fig. 3** Day-of-week hub enhancement (mean NO₂ ≤ 15 km from the hub minus the 60–120 km ring), NRTI,
April–September 2021–2025, national holidays removed. Vertical bars: 95% bootstrap CI resampling ISO weeks.
Weekend shaded. Values: `fig3_data.csv`.

**Fig. 4** Ratio of mean Sunday to mean workday NO₂ per cell, NRTI, April–September 2021–2025.
Colour scale clipped at 0.8–1.2.

**Fig. 5** Near-hub (≤ 15 km) ÷ ring (60–120 km) NO₂ by year, April–September. Labels give the linear trend
and its p-value (5 points, df = 3).

**Fig. 6** (a) Pooled distance-decay slopes (year fixed effects). 95% CIs are calibrated by a spatial null
simulation (`calibrated_tests.py`): coefficient ± t*·SE, where SE is clustered on 0.5° × 0.25° blocks and t* is the
95th percentile of |t| over 2,000 simulated NO₂ fields with the observed spatial correlation (L ≈ 32 km) and no hub
effect. Filled markers: calibrated p < 0.05. (b) log(1 + vessel density) vs log NO₂. Cross-sectional cell-year
models (2022–2024, region and year fixed effects, then adding distance to hub) use the same calibration. The monthly
within-cell models (cell and year-month fixed effects) use block-clustered CIs and p.

**Fig. 7** Wind test, April–September 2021–2025. (a) For each hub, the 10–60 km annulus is split into eight 45°
sectors. Each sector's daily NO₂, minus the same day's 60–120 km ring mean, is compared between days when the sector
is downwind of the hub (ERA5-Land 10 m wind at 11 UTC, ±22.5°, ≥ 2 m s⁻¹) and days when it is upwind, then averaged
over sectors. 95% CI: week-block bootstrap. Grey points: the same statistic at 86 background locations ≥ 60 km from
every hub, with hub cells excluded (placebo); bar = median. (b) NO₂ minus the same-day ring, by 10 km distance bin,
for cells within ±30° of downwind and of upwind.

**Fig. 8** Port activity, Fintraffic Digitraffic port calls (Portnet) 2021–2025. (a) Mean arrivals per weekday
divided by the Monday–Friday mean, for passenger/car/rail ferries (solid) and cargo vessels (dashed: ro-ro, container,
bulk, general cargo, tankers); national holidays excluded. Mariehamn cargo (0.15 calls/day) is not shown. (b) Sunday
coefficient of the daily hub NO₂ enhancement (NRTI, ≤ 15 km minus the 60–120 km ring) from OLS with month and year
fixed effects and wind speed (Newey–West SEs, 7 lags), without (filled) and with (open) that day's ferry and cargo
vessel-hours at berth between 06:00 and 14:00 local time.

**Fig. 9. NO₂ from ships carried onto the coast.**
- **Method:** daily TROPOMI NO₂ (NRTI, Apr–Sep 2021–2025) in each 0.1° cell is regressed on two upwind exposures.
  - Upwind ship traffic: EMODnet vessel density 2021–2024.
  - Upwind land emissions: EDGAR v8.1 NOx 2022 excluding shipping.
  - Each source is weighted by angle from straight upwind (σ = 20°) and by distance, with a 3 h lifetime at that
    day's ERA5-Land wind speed (from the nearest hub).
  - Fixed effects for each cell and for each day × region; SEs clustered by week.
- **Main coefficient:** t = 11.0, with permutation p = 0.005 (0 of 200 wind-shuffled runs as large).
- **Model comparison:** with both ship maps in one model, EMODnet keeps the effect (t = 10.7) while EDGAR shipping drops
  to t = −1.8.
- **(a)** Mean ship NO₂ arriving at each cell, i.e. coefficient × that day's upwind ship exposure, averaged over the
  sample days. White areas are more than 120 km from every hub.
- **(b)** Ship share of total NO₂ by area type, from WorldCover land fraction: open sea < 5%, coast 5–50% and 50–95%
  land, inland > 95%.
- **(c)** Ship NO₂ within 15 km of each hub, with 95% CI and the share of the hub's mean NO₂.
- **Caveat:** this captures only NO₂ advected from outside each cell. Ships at berth within the hub's own cell are not
  separable from the city.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(Path(__file__).resolve().parents[2] / "data/runs/hubs_2021_2025_20261206"))
    ap.add_argument("--land-geojson")
    a = ap.parse_args()
    run = Path(a.run_dir)
    out = run / "figures"
    out.mkdir(exist_ok=True)
    lnd = land(run, a.land_geojson)
    cs = pd.read_parquet(run / "analysis/robust/cell_season_means.parquet")
    h1 = pd.read_csv(run / "analysis/robust/H1_H5_tests.csv")
    h6 = pd.read_csv(run / "analysis/robust/H6_enhancement_by_year.csv")
    daily = pd.read_parquet(run / "analysis/weekday_weekend/hub_daily_series.parquet")
    sr = pd.read_csv(run / "analysis/weekday_weekend/cell_sunday_ratio_AprSep_nrti.csv")

    fig1_map(cs, lnd, out)
    fig2_profiles(cs, h1, out)
    fig3_weekly(daily, out)
    fig4_sunday_map(sr, lnd, out)
    fig5_by_year(h6, out)
    an = run / "analysis"
    fig6_forest(h1, pd.read_csv(an / "model_checks/M5_calibrated_pvalues.csv"), out)
    fig7_wind(pd.read_csv(an / "extra_checks/C1_wind_downwind_minus_upwind.csv"),
              pd.read_csv(an / "extra_checks/C1_wind_distance_profile_AprSep.csv"),
              pd.read_csv(an / "extra_checks/C1b_wind_placebo_background_points.csv"), out)
    fig8_ports(pd.read_csv(an / "port_activity/P1_weekday_profile.csv"),
               pd.read_csv(an / "port_activity/P2_sunday_effect_with_port_controls.csv"), out)
    fig9_ship_coast(pd.read_csv(an / "ship_transport/T4_cell_ship_no2_AprSep.csv"),
                    pd.read_csv(an / "ship_transport/T2_hub_contributions.csv"), lnd, out)
    (out / "FIGURE_CAPTIONS.md").write_text(CAPTIONS.format(run=run))
    (out / "figures_meta.json").write_text(json.dumps({"hub_colors": COL, "basemap": "Natural Earth 10 m land"}, indent=1))


if __name__ == "__main__":
    main()
