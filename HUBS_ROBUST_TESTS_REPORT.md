# Robust NO₂ tests on the four-hub grid (2021–2025)

Script: `scripts/hubs_2021_2025/robust_hubs.py`. Output: `data/runs/hubs_2021_2025_20261206/analysis/robust/`.
Date: 2026-12-06.

This applies the same conventions as the 504-cell analysis (`INGESTION_2021_2025_REPORT.md` §6) to the
extended grid of 3,168 cells, which covers ≥ 120 km around Stockholm, Turku, Naantali and Mariehamn.

**Method**
- **Unit:** the April–September mean of log NO₂, one value per cell per year (S5P NRTI, weekly).
- **Standard errors:** clustered by spatial block (0.5° × 0.25°), with t on G − 1 degrees of freedom.
- **Additional p-value:** a restricted wild cluster bootstrap with Webb weights and 1,999 replications. It
  stays reliable when only a few clusters carry the comparison.
- **Block-size sensitivity:** blocks of 1 × 0.5° and 2 × 1°.

**Why clustering is needed:** Moran's I of the 2023 cell values is 0.91, and 0.77 for the residuals after
region and distance (both p = 0.005). Neighbouring cells are strongly correlated, so naive p-values would
be far too small.

## 1. Main results

### H1: NO₂ decline with distance from each hub
Pooled with year fixed effects. Cells within 30 km of another hub are excluded.

| Hub | 0–120 km, %/10 km | p (cluster / wild) | 0–60 km, %/10 km | West sector | East sector |
|---|---|---|---|---|---|
| Stockholm | **−2.7** | < 0.0001 / < 0.001 | −4.8 (p < 0.001) | −3.0 (p < 0.001) | −2.4 (p < 0.001) |
| Turku | −0.5 | 0.46 / 0.45 | **−3.3** (p 0.004 / 0.047) | **−1.9** (p < 0.001 / 0.002) | +0.8 (p 0.11) |
| Naantali | −0.6 | 0.35 / 0.35 | −2.0 (p 0.16) | −1.6 (p < 0.001 / 0.005) | +0.3 (p 0.54) |
| Mariehamn | +0.6 | 0.08 / 0.09 | +0.7 (p 0.21) | +0.1 (p 0.92) | +1.0 (p 0.002), rising toward Finland |

**Correction to the earlier result:** the earlier "NO₂ falls 3.5% per 10 km from Turku" replicates exactly
when the sample is restricted to the old 504-cell area (−3.49%/10 km, p < 0.0001). That area stopped 43 km
east of Turku, so it mostly measured the seaward, western side. With the full circle:
- the decline is local (≤ 60 km) and directional;
- it holds toward the sea and archipelago to the west;
- it disappears toward the Finnish mainland to the east, where background NO₂ is higher.

Stockholm is the only hub with a decline in every direction and out to 120 km.

### H2: comparisons between hubs
Naantali is merged into Turku for these comparisons, because the hubs are 11 km apart.

| Comparison | Estimate | p cluster (0.5° / 1° / 2° blocks) | p wild (same) |
|---|---|---|---|
| NO₂ level within 30 km: Stockholm vs Mariehamn | ×1.36 | < 0.0001 | < 0.001 |
| NO₂ level within 30 km: Turku vs Mariehamn | ×1.39 | < 0.0001 | < 0.001 |
| NO₂ level within 30 km: Stockholm vs Turku | ×0.98 | 0.71 | 0.72 |
| Decay slope: Stockholm − Mariehamn | −2.1 pp/10 km | < 0.0001 / 0.0005 / 0.008 | < 0.001 / 0.006 / 0.04 |
| Decay slope: Stockholm − Turku | −3.5 pp/10 km | < 0.0001 / 0.0006 / 0.011 | < 0.001 / 0.002 / 0.02 |
| Decay slope: Turku − Mariehamn | +1.4 pp/10 km | 0.03 / 0.17 / 0.28 | 0.04 / 0.21 / 0.34 (not robust) |

**Interpretation:**
- Stockholm and Turku have the same NO₂ level near the hub, about 1.4× Mariehamn.
- Only Stockholm has a broad gradient extending outward.

### H3: near hub (≤ 15 km) vs background ring (60–120 km)
These are cell-level tests.

| Hub | Ratio | p cluster | p wild |
|---|---|---|---|
| Stockholm | 1.41 | < 0.0001 | 0.08 |
| Turku | 1.18 | < 0.0001 | 0.15 |
| Naantali | 1.10 | 0.02 | 0.09 |
| Mariehamn | 0.94 | 0.001 | 0.19 |

**Note on power:** the "near" group falls in only 1–2 blocks per hub. The wild bootstrap correctly reports
that a cross-sectional contrast with so few clusters can't be established on its own. The day-to-day test in
`HUBS_WEEKDAY_WEEKEND_REPORT.md` doesn't have this problem, because it uses variation over time.

### H4–H5: NO₂ and vessel density

| Test | Effect on NO₂ per log-unit vessel density | p cluster | p wild | Block sensitivity |
|---|---|---|---|---|
| Cross-section, region and year fixed effects | +3.0% | < 0.0001 | < 0.001 | holds (p ≤ 0.017) |
| + distance to the hub as a control | +1.9% | 0.0009 | 0.003 | **weakens:** p 0.018 / 0.06 at 1° / 2° blocks; wild 0.03 / 0.08 |
| Same, Stockholm region only | +0.5% | 0.54 | 0.64 | — |
| Same, Turku region only | +3.5% | 0.006 | 0.006 | — |
| Same, Mariehamn region only | +1.8% | 0.049 | 0.045 | — |
| **Monthly within-cell** (cell and year-month fixed effects, 2022–2024, 209 blocks) | +0.8% | 0.13 | 0.14 | — |
| Monthly within-cell, by region (Stockholm / Turku / Mariehamn) | +0.0 / +1.6 / +0.9% | 0.95 / 0.10 / 0.47 | similar | — |

**Interpretation:**
- Cells with more shipping have somewhat more NO₂, but that association is cross-sectional. About a third of
  it disappears once distance to the hub is controlled for, and it isn't robust to larger blocks.
- **Within the same cell, months with more ships don't show detectably more NO₂** (p = 0.13).
- Shipping lanes run near coasts and ports, so the cross-sectional link is most likely spatial confounding.
  Ship emissions are not detectable at this scale. This matches Latsch et al. (2025): Baltic shipping NO₂ is
  only visible after heavy filtering at ~1°.

### H6: hub enhancement (near ÷ ring) by year

| Hub | 2021 | 2022 | 2023 | 2024 | 2025 | Trend %/yr (p, df = 3) |
|---|---|---|---|---|---|---|
| Stockholm | 1.44 | 1.45 | 1.36 | 1.38 | 1.44 | −0.5 (0.64) |
| Turku | 1.22 | 1.26 | 1.13 | 1.17 | 1.13 | −2.2 (0.16) |
| Naantali | 1.14 | 1.18 | 1.06 | 1.07 | 1.07 | −2.3 (0.14) |
| Mariehamn | 1.01 | 0.95 | 0.91 | 0.93 | 0.92 | −2.0 (0.13) |

The enhancement is persistent every year, and no hub shows a significant trend. Ratios aren't affected by
the S5P processor changes, which shift absolute values.

## 2. What changes for the paper

1. **Stockholm is the strongest and cleanest hub signal:**
   - ×1.41 vs background;
   - a decline in every direction to 120 km;
   - about 30% weekend drop.
   Leaving it out, as the thesis did, removed the clearest case.
2. **The Turku "gradient" is directional:**
   - It is a sea-ward decline within about 60 km, not a symmetric plume.
   - The earlier −3.5%/10 km came from a one-sided sample and should be reported that way.
3. **Mariehamn's lack of enhancement is robust:**
   - near ÷ ring 0.91–1.01 in every year;
   - no gradient;
   - no weekly cycle.
4. **No robust evidence that ship traffic raises NO₂ at the cell scale.** The within-cell monthly test is
   null. The cross-sectional association is fragile and consistent with confounding by coast and port
   location.
5. **For the paper, the robust findings are:**
   - persistent urban-hub NO₂ enhancement;
   - a strong weekly cycle at the city hubs;
   - no detectable ferry or shipping signal.
   This supports the city-dominated interpretation, with the caveat about port cargo operations given in
   the weekday/weekend report.

## 3. Output files

| File | Contents |
|---|---|
| `H1_H5_tests.csv` | All tests, per year and pooled: coefficients, cluster and wild p-values, block counts |
| `H6_enhancement_by_year.csv` | Hub enhancement ratios by year |
| `H7_block_size_sensitivity.csv` | Block-size sensitivity |
| `cell_season_means.parquet` | Analysis table |
| `robust_meta.json` | Settings and Moran's I |

Reproduce:

```bash
.venv/bin/python scripts/hubs_2021_2025/robust_hubs.py --run-dir data/runs/hubs_2021_2025_20261206
```
