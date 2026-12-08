# Five-Year Ingestion (2021–2025): Results and Comparison with the Archived Final Run

**Date:** 2026-12-03, updated 2026-12-06 with water-masked Sentinel-2 and autocorrelation-robust statistics (§6) · **Run folder:** `data/runs/ingest_2021_2025_20261203/` · **Scripts:** `scripts/ingest_2021_2025/`
**Compared against:** `archive/AUTHORITATIVE_FINAL_RUN_20260510/` (2023 only, 315-cell and 838-cell panels)
**Nothing in the archive, `data/aux/` or the extractor code was modified.**

---

## 0. Summary

| Question | Answer |
|---|---|
| Did the ingestion complete? | **Yes.** 20 of 20 Earth Engine jobs (4 layers × 5 years) succeeded; vessel density downloaded for 2021–2024 (EMODnet has not published 2025). |
| Does the new run reproduce the old one? | **NO₂: exactly** (22,599 of 22,599 cell-weeks identical). Sentinel-1 and Sentinel-2 values **differ**, because the old run's search area was wrong (see §2). |
| Biggest change from the old results | Sentinel-2 water coverage rises from **21–28% to 88–100%** of April–September cell-weeks, and land NDVI from **~0% to 70–96%**. The old run silently lost most images. |
| Do the thesis headline results hold over five years? | **NO₂ higher near Turku than near Mariehamn: yes, every year.** **NO₂ falls with distance from Turku: yes, every year.** **Vessel density higher near Turku: only with cell-mean sampling.** **"NO₂ increases with distance from port" (ρ = +0.08): no, it reverses to ρ ≈ −0.3 to −0.5.** It came from cells outside the study area. |
| What changed between 2021 and 2025? | **No significant NO₂ trend** in any zone. **Vessel density** roughly flat (Stockholm +15%, not significant). The **Sentinel-1 "oil" proxy doubles everywhere at once**, which is not a pollution signal. ~~FAI rises in Turku~~: **gone once land pixels are masked out** (§6). |
| After the water mask and robust statistics (§6) | **Still holds:** NO₂ Turku > Mariehamn (×1.30, p < 0.001 at every block size); NO₂ decline from Turku (−3.5% per 10 km); NO₂, vessel density lower away from hubs; NO₂–vessel association (cell means). **No longer holds:** turbidity (NDTI) higher near hubs (it was land in the pixels); vessel density higher near Turku than Mariehamn (p = 0.15–0.27); every 2021–2025 trend except the oil-proxy artefact, once common year-to-year weather is allowed for. |

---

## 1. What was ingested

| Item | Setting |
|---|---|
| Grid | **504 cells**, 0.1°. These are the cells of the archived 838-cell grid (the one behind the Turku–Mariehamn thesis results) whose centre lies inside the study area, 17.5–23.0 E, 58.7–61.0 N. Zones by nearest hub: **Stockholm 240, Åland 149, Turku 115** (Turku + Naantali). 228 of the cells are also in the archived 315-cell main panel. |
| Time | **261 weeks**, 2021-01-03 to 2025-12-28, Sunday-anchored and aligned with the archived 2023 weeks |
| Layers (Earth Engine, unchanged extractors) | NO₂ (Sentinel-5P NRTI), Sentinel-1 dark-water "oil" proxy, Sentinel-2 water indices (NDTI, NDWI, NDCI, FAI), land NDVI |
| Vessel density (EMODnet Human Activities, all ship types) | Annual and monthly, 2021–2024, clipped rasters via WCS. **WCS cannot serve any 2021 file** ("Failed to read the coverage"), so all four years were also sampled at cell centres through WMS. **Year-to-year comparisons use the WMS series**, because it is the only one measured the same way in every year. |
| Outputs | `aux/<layer>/<year>.parquet` plus validation JSON; raw vessel-density rasters in `raw/`; comparison tables in `comparison/` (A–E) |

Runtime: about 65 minutes in total. The old one-year run took 9.6 hours, almost all of it caused by the search-area defect below.

---

## 2. Why some 2023 values differ from the archive (method, not environment)

**The old run's search area spanned West Africa to Finland.** The archived 315-cell panel contains 87 cells outside the study area (centroids from 0.75° S to 63° N, 24° W to 21° E). The extractors size their Earth Engine search box from all cells, so:

- **Sentinel-2 (water and land):** each week's image list is capped at 500 images. With a continent-sized box the cap was reached with images far from the Baltic, so most Baltic images were never used.
- **Sentinel-1:** the "dark water" threshold is the 20th percentile of backscatter over the whole box, so it was calculated over a region spanning two continents.

**2023 reproducibility** (`comparison/A_reproducibility_2023.csv`, same cells and weeks):

| Variable | Valid cell-weeks, old → new | r (both valid) | Identical |
|---|---|---|---|
| NO₂ | 22,599 → 22,599 | 1.00 | 100% |
| S1 oil proxy | 25,704 → 25,704 | 0.92 | 8% |
| NDTI | 5,416 → **18,931** | 0.74 | 23% |
| NDWI / NDCI / FAI | 5,416 → **18,931** | 0.91 / 0.89 / 0.97 | 23% |
| Land NDVI | 764 → **17,308** | 0.96 | 10% |
| Vessel density (vs WMS centroid) | 210 cells | ρ = 0.78 | 15% |

NO₂ is unaffected because it uses no image cap and no regional threshold. Where old and new Sentinel-2 values both exist they agree well (r ≈ 0.9). The new run simply has 3.5× more observations.

**Vessel density:** the archive's values rank cells similarly (ρ 0.78–0.84) but their levels differ (archive mean 0.57 vs about 1.4 in the new data). The archive summed per-ship-type annual files from an earlier EMODnet download, so its absolute levels should not be mixed with the new series.

---

## 3. Coverage by year (April–September, % of cell-weeks with a value)

| Layer | Zone | 2021 | 2022 | 2023 | 2024 | 2025 | 2023 archived |
|---|---|---|---|---|---|---|---|
| NO₂ | all | 100 | 100 | 99–100 | 100 | 100 | 100 |
| S2 water (NDTI etc.) | Åland | 100 | 96 | 88 | 92 | 95 | 21 |
| | Stockholm | 98 | 94 | 90 | 91 | 93 | n/a |
| | Turku | 96 | 92 | 88 | 93 | 96 | 28 |
| Land NDVI (Jun–Aug) | Åland | 89 | 88 | 70 | 74 | 85 | 0 |
| | Stockholm | 90 | 86 | 79 | 90 | 84 | n/a |
| | Turku | 96 | 96 | 76 | 91 | 95 | 0 |

Caveat: these are weekly composites over 0.2° boxes (centre ± 0.1°). A cell-week counts as valid if any clear pixel exists in the box. **The water indices still have no water mask**, so near-shore boxes mix land and sea (known issue from the audit; framework change F6).

---

## 4. Do the thesis results hold in every year?

### 4.1 Turku vs Mariehamn (cells assigned to the nearest hub; 45 Turku cells, 149 Mariehamn cells)

| Period | NO₂ ratio, Turku/Mariehamn (median) | Cliff's δ, cell means | p, cells |
|---|---|---|---|
| 2023 archived (in-area cells) | 1.37 | 0.97 | 3×10⁻²¹ |
| 2021 | 1.28 | 0.83 | 4×10⁻¹⁷ |
| 2022 | 1.38 | 0.90 | 9×10⁻²⁰ |
| 2023 | 1.34 | 0.96 | 2×10⁻²² |
| 2024 | 1.25 | 0.65 | 3×10⁻¹¹ |
| 2025 | 1.21 | 0.99 | 9×10⁻²⁴ |

**This holds in all five years**, and it survives the spatial-autocorrelation-robust test in every year (§6.2).

**Vessel density, Turku vs Mariehamn:**
- **Centre sampling** (the archive's method): δ ≈ 0.0–0.2, **not significant in any year**.
- **Cell-mean sampling**: δ ≈ 0.22, p ≈ 0.02–0.03, in all three years where it exists (2022–2024).

So the archived result (δ = 0.26) **depends on the sampling method**. A single 1 km pixel at the cell centre often misses the shipping lane. Cell means are the defensible measure. **But even with cell means the difference is not significant once spatial autocorrelation is allowed for** (p = 0.15; §6.2).

**Oil proxy:** higher around Mariehamn than Turku in every year (δ −0.33 to −0.55). That is the opposite of a shipping signal; see §5.

### 4.2 NO₂ falls with distance from Turku (cells within 100 km)

| Period | 0–10 km | 10–30 | 30–50 | 50–100 | Spearman ρ (cells) | Near/far |
|---|---|---|---|---|---|---|
| 2021 | 2.77e‑5 | 2.43e‑5 | 2.08e‑5 | 1.70e‑5 | −0.88 | 1.63 |
| 2022 | 2.45e‑5 | 2.12e‑5 | 1.72e‑5 | 1.54e‑5 | −0.75 | 1.58 |
| 2023 | 1.97e‑5 | 1.72e‑5 | 1.47e‑5 | 1.22e‑5 | −0.81 | 1.61 |
| 2024 | 1.77e‑5 | 1.60e‑5 | 1.38e‑5 | 1.11e‑5 | −0.78 | 1.59 |
| 2025 | 2.07e‑5 | 1.84e‑5 | 1.62e‑5 | 1.57e‑5 | −0.59 | 1.32 |

Units: mol m⁻². **The decline with distance is present every year.** It is weaker in summer (Apr–Sep near/far ratio 1.25–1.46) and weaker in 2025.

### 4.3 Distance to nearest hub (cell-level Spearman ρ, analysis season)

| Variable | 2021 | 2022 | 2023 | 2024 | 2025 | Archived 2023 (315 panel) |
|---|---|---|---|---|---|---|
| NO₂ | −0.42 | −0.49 | −0.33 | −0.32 | −0.36 | **+0.08** |
| Vessel density (cell mean) | n/a | −0.36 | −0.36 | −0.35 | n/a | −0.26 |
| NDTI | −0.43 | −0.51 | −0.40 | −0.49 | −0.50 | +0.13 |
| Oil proxy | +0.44 | +0.44 | +0.46 | +0.42 | +0.45 | n/a |

**Two archived results reverse:**
- NO₂: archived ρ = +0.08, now −0.32 to −0.49.
- NDTI: archived ρ = +0.13, now −0.40 to −0.51.

The archived correlations included the 87 out-of-area cells at very large distances. On the Baltic cells alone, NO₂, vessel density and turbidity are all higher near the hubs, consistently every year. The NDTI pattern may be partly near-shore land contamination, since there is no water mask. It should not be read as ship-induced turbidity until the mask is applied. **With the mask applied, the NDTI gradient disappears** (§6.1).

### 4.4 Vessel density vs NO₂ (cell level)

All cells: ρ = 0.30 / 0.26 / 0.23 / 0.23 for 2021–2024 (WMS centre series), or 0.41 / 0.31 / 0.38 for 2022–2024 (cell means). The association is weak to moderate, positive and **stable across years**. It is strongest in Stockholm and weakest in Turku.

---

## 5. What changed between 2021 and 2025 (zone means, analysis season)

Seasonal Mann–Kendall test on monthly zone means. Sen slope as % of the five-year mean per year. `comparison/D_five_year_change.csv`.

| Variable | Zone | 2021 | 2022 | 2023 | 2024 | 2025 | Slope %/yr | p |
|---|---|---|---|---|---|---|---|---|
| NO₂ (×10⁻⁵) | Åland | 1.60 | 1.27 | 1.44 | 1.39 | 1.41 | −1.8 | 0.76 |
| | Stockholm | 1.84 | 1.44 | 1.64 | 1.56 | 1.58 | −1.4 | 0.48 |
| | Turku | 1.95 | 1.58 | 1.73 | 1.61 | 1.78 | −0.8 | 0.92 |
| Vessel density, h km⁻² mo⁻¹ (WMS centre, 2021–24) | Åland | 0.97 | 1.28 | 1.19 | 1.16 | n/a | n.s. | |
| | Stockholm | 18.1 | 18.9 | 20.3 | 20.7 | n/a | +4.6 | 0.08 |
| | Turku | 2.07 | 1.99 | 2.15 | 2.13 | n/a | n.s. | |
| Oil proxy | all zones | 0.08–0.15 | | | | 0.20–0.40 | **+20 to +26** | **<0.001** |
| FAI | Turku | 0.045 | 0.047 | 0.046 | 0.051 | 0.053 | +3.7 | **<0.001** |
| NDTI, NDWI, NDCI | all | stable | | | | | | all > 0.05 |
| NDVI (Jun–Aug) | all | stable | | | | | | all > 0.2 |

**How to read this:**

1. **NO₂: no detectable trend.** 2021 is the highest year in every zone, but 2021 straddles the processor change from v1.4 to v2.2 (July 2021). The product changed version **eight times** in the period:

   | Version | From |
   |---|---|
   | 1.4 | 2021-01 |
   | 2.2 | 2021-07-05 |
   | 2.3.1 | 2021-11-17 |
   | 2.4 | 2022-07-20 |
   | 2.5 | 2023-03-15 |
   | 2.6 | 2023-11-29 |
   | 2.7.1 | 2024-09-11 |
   | 2.8 | 2024-11-20 |
   | 2.9.1 | 2025-11-26 |

   The offline collection has the same breaks. Version changes cannot be separated from seasonality with five years (`E_no2_processor_epochs.csv`). **Use ratios and gradients** (Turku/Mariehamn, near/far), which are robust to a uniform version bias, rather than absolute NO₂ trends.
2. **Oil proxy: an artefact, not pollution.** It roughly doubles in all three zones at the same time, it is higher away from ports, and it is higher at Åland than Turku. Satellite availability doesn't explain it:
   - 2021: Sentinel-1A + 1B, 21 scenes a week
   - 2022–24: 1A only, 14 scenes a week
   - 2025: 1A + 1C, 25 scenes a week

   Yet the proxy rises steadily through all five years. The cause is still undetermined; candidates are the per-week relative threshold and wind/sea-state. **This layer should not be used as an oil or shipping indicator** in the paper.
3. **FAI in Turku (+17% over the period, p < 0.001)** is the only optical index with a significant rise. **Resolved in §6.1: with land pixels removed the rise is gone (p = 0.76–0.86), and masked FAI is negative everywhere, as expected for open water.** The original text follows for the record: FAI is a floating-algae index, but without a water mask and with Sentinel-2C joining in 2025 this needs checking before any interpretation: apply the mask, test without 2025, and compare with SYKE chlorophyll.
4. **Vessel density** is essentially flat in Åland and Turku, with a modest, non-significant rise in Stockholm. Cell rankings are very stable across years (ρ ≈ 0.92).

---

## 6. Water mask and autocorrelation-robust statistics (added 2026-12-06)

### 6.1 Water-masked Sentinel-2

**What changed.** Each cell's Sentinel-2 indices are now averaged over **sea only**:
- the cell's ±0.1° box, intersected with the connected-sea polygon of the study area (ESA WorldCover 2021, lakes excluded; `docs/verification_20261119/aoi_v0_draft.gpkg`)
- shrunk by **100 m from the shore** so that mixed land–water pixels are excluded

Everything else is identical to the original extractor: collection, SCL cloud mask, scene cloud filter, weekly mean composite, index formulas, 60 m scale. A cell-week counts only if at least 10 valid sea pixels remain.

Scope: April–September only, all five years, 26 weeks a year. Script: `scripts/ingest_2021_2025/extract_s2_water_masked.py`; geometries: `build_sea_geoms.py`.

- **75 of the 504 cells have no sea left** after the mask. They are inland or on islands, and they now have no water values. Previously they had values that were mostly land.
- **Coverage stays high:** 89–98% of sea cell-weeks have a valid NDTI, depending on year.

| | Unmasked (old) | Masked |
|---|---|---|
| Cell-weeks with a value, Apr–Sep 2021–25 | 61,147 | 52,006 |
| Cells with any value | 504 | 428 |
| Correlation with the old values (cell-weeks) | | r = 0.81 |
| Mean NDTI, cells whose box is < 25% sea | −0.127 | **−0.257** |
| Mean NDTI, all cells | −0.238 | −0.289 |

Land pixels pushed NDTI up, and the effect is largest in coastal cells. The hubs are on the coast, so that bias alone made turbidity look "higher near the hubs".

**What the mask changes:**

| Result | Unmasked (old) | Masked | Verdict |
|---|---|---|---|
| NDTI vs distance to nearest hub (SD per 10 km, pooled, cluster-robust) | −0.20, p < 0.001 | **−0.03, p = 0.52** | The turbidity gradient was land contamination. **Drop it.** |
| NDCI (chlorophyll index) vs distance | n/a | −0.09, p = 0.01 | Weak gradient; check against in-situ data before use |
| FAI level | Turku: +0.045 to +0.053 (positive, vegetation-like) | Turku: about −0.005; all zones −0.001 to −0.005 (negative, as for open water) | The old FAI was largely measuring land |
| FAI trend in Turku, 2021–25 | +17%, p < 0.001 | **+0.2%/yr, p = 0.76** (panel); p = 0.86 (year means) | **The FAI rise was an artefact. Drop it.** |
| NDTI, Turku vs Mariehamn (pooled) | n/a | −0.011, p = 0.23 | No difference |

Tables: `comparison/robust/R0_masked_vs_unmasked.csv`, `R1_R4_cross_sectional.csv`.

### 6.2 Autocorrelation-robust cross-sectional tests

**Why this is needed.** Neighbouring cells are not independent. Moran's I (k = 8 neighbours, 2023) is high for every layer, and stays high after removing the distance trend:

| Layer | Moran's I | After distance |
|---|---|---|
| NO₂ | 0.85 | 0.84 |
| Masked NDTI | 0.63 | 0.61 |
| Vessel density (cell mean) | 0.47 | 0.36 |
| Oil proxy | 0.90 | 0.88 |

All have p = 0.001 (999 permutations). Treating ~500 cells as independent therefore overstates the evidence by a large factor.

**Method.**
- Unit of analysis: the cell's **season mean** (April–September; NDVI June–August; vessel density annual), not the cell-week.
- OLS with **standard errors clustered by spatial block**: 0.5° longitude × 0.25° latitude, 62 blocks.
- t-tests use G − 1 degrees of freedom.
- Pooled models add year fixed effects, which also remove region-wide year-to-year differences.

**Sensitivity check.** Every headline test was repeated with blocks 2× and 4× larger (down to 4–10 blocks). Table: `R7_block_size_sensitivity.csv`.

| Test | Estimate | p (naive) | p (0.5×0.25° blocks) | p (1×0.5°) | p (2×1°) | Holds? |
|---|---|---|---|---|---|---|
| NO₂, Turku vs Mariehamn (pooled) | ×1.30 (+30%) | < 0.0001 | < 0.0001 | 0.0001 | 0.006 | **Yes.** Significant in every single year too (ratios 1.24–1.36) |
| NO₂ vs distance from Turku (≤ 100 km) | −3.5% per 10 km | < 0.0001 | < 0.0001 | 0.002 | 0.03 | **Yes**, every year (−2.7% to −4.9% per 10 km) |
| NO₂ vs distance to nearest hub | −0.15 SD per 10 km | < 0.0001 | 0.002 | 0.03 | 0.04 | **Yes** |
| Vessel density (cell mean) vs distance to hub | −0.20 SD per 10 km | < 0.0001 | < 0.0001 | 0.001 | 0.003 | **Yes** |
| NO₂ vs vessel density (cell mean), zone + year FE | +1.8% NO₂ per unit log1p(density) | < 0.0001 | 0.006 | 0.002 | 0.005 | **Yes, but small** |
| NO₂ vs vessel density (WMS centre) | +1.0% | < 0.0001 | 0.06 | 0.03 | 0.04 | Borderline |
| Vessel density (cell mean), Turku vs Mariehamn | +0.59 log units | < 0.0001 | 0.15 | 0.24 | 0.27 | **No.** Only significant if cells are wrongly treated as independent |
| Vessel density (WMS centre), Turku vs Mariehamn | +0.04 | 0.48 | 0.75 | 0.82 | 0.84 | **No** |
| Masked NDTI vs distance to hub | −0.03 SD | 0.004 | 0.52 | 0.61 | 0.53 | **No** |
| Unmasked NDTI vs distance to hub (old) | −0.20 SD | < 0.0001 | < 0.0001 | 0.0004 | 0.0002 | Significant, but it is land contamination (§6.1) |

**Note on the vessel-density contrast.** Its p-value also depends on how "Turku" and "Mariehamn" cells are defined:
- nearest hub, as in the thesis: p = 0.15
- whole Turku zone vs whole Åland zone: p = 0.03 at the smallest blocks, 0.08–0.11 at larger ones

It is not a result to lean on.

### 6.3 Trends: allowing for region-wide year-to-year variation

The block-clustered panel trend models (`R5_trends.csv`) treat blocks as independent. They **do not** allow for a weather year that affects the whole region at once. With only five seasons, that is the dominant source of uncertainty. Example for NO₂:
- the panel model gives −3.2%/yr for 2021–25 and **+0.9%/yr** for 2022–25, both "p < 0.001"
- they have opposite signs, which shows the p-values are not credible

The honest test regresses the zone's season mean on year: 5 points, 3 degrees of freedom, using only cells present in every year (`R6_trends_year_means.csv`).

| Variable | Zones | Trend p (year means) | Verdict |
|---|---|---|---|
| NO₂, 2021–25 and 2022–25 | all | 0.34–0.62 | **No trend** |
| Masked NDTI / NDWI / NDCI / FAI, with and without 2025 | all | 0.30–0.97 | **No trend** |
| Vessel density, cell mean 2022–24 and WMS 2021–24 | all | 0.10–0.97 | **No trend** |
| Land NDVI (Jun–Aug) | Åland | 0.03 (+1.6%/yr) | Weak; 5 points, one zone of three, not corrected for multiple tests |
| Land NDVI | Stockholm, Turku | 0.43–0.87 | No trend |
| S1 oil proxy | all | 0.010–0.016 | Rises, but in two steps (2023, 2024) in all zones at once: **instrument or method, not pollution** (§5) |

**Conclusion.** Five years are enough to show that the **spatial** patterns are stable from year to year. They are **not enough to detect a trend** in any environmental layer. A trend of the size the panel models report (~1–3% a year) would need many more years, or a variable with much less year-to-year variation, to be detected against weather variability.

### 6.4 Scripts and outputs

| Step | Script | Output |
|---|---|---|
| Sea geometry per cell | `build_sea_geoms.py` | `inputs/s2_sea_geoms_margin100m.gpkg` |
| Masked Sentinel-2, per year | `extract_s2_water_masked.py --year Y` | `aux/sentinel2_water_masked/Y.parquet` |
| Robust cross-sectional tests, Moran's I, panel trends | `robust_stats.py` | `comparison/robust/R0, R1_R4, R3, R5`, `cell_season_means.parquet` |
| Year-mean trend test | `trend_year_shock_check.py` | `comparison/robust/R6_trends_year_means.csv` |
| Block-size sensitivity | `block_size_sensitivity.py` | `comparison/robust/R7_block_size_sensitivity.csv` |

Operational note: the 2021, 2023 and 2025 masked jobs hung for about two days on an Earth Engine request with no timeout. They were rerun from scratch, with identical settings, and completed. The hung logs are kept as `logs/s2_water_masked_*_hung.log`.

---

## 7. Implications for the paper

**Robust over five years and under autocorrelation-robust tests, safe to report:**
- NO₂ about 30% higher near Turku than near Mariehamn
- NO₂ declining about 3.5% per 10 km from Turku
- NO₂ and vessel density (cell means) higher near hubs
- a small, positive, stable vessel–NO₂ association (cell-mean vessel density)

Report the cluster-robust p-values and the block-size sensitivity, not cell-level p-values.

**Change or drop:**
- the "NO₂ increases with port distance" result (ρ = +0.08) and the NDTI "increases with distance" result (ρ = +0.13): both are artefacts of out-of-area cells
- vessel density from centre sampling: use cell means
- the S1 oil proxy as a pollution indicator
- absolute NO₂ trends unless processor epochs are modelled
- **turbidity (NDTI) higher near hubs**: land contamination; gone once land pixels are masked out (§6.1)
- **FAI rise in Turku**: land contamination (§6.1)
- **vessel density higher near Turku than Mariehamn**: not significant once autocorrelation is allowed for (§6.2)
- **any 2021–25 trend claim**: none survives once region-wide year-to-year variation is allowed for (§6.3)
- unmasked Sentinel-2 indices in general: use the masked series

**Still open:**
- ~~water mask for Sentinel-2 indices (F6)~~ done (§6.1)
- ~~autocorrelation-robust p-values~~ done (§6.2–6.3)
- NDCI's weak gradient (p = 0.01): check against in-situ chlorophyll before use
- the cause of the oil-proxy rise
- SYKE in-situ validation in Turku
- 2025 vessel density (not published)
- Stockholm in-situ 2024–25 (SHARK delay)

---

## 8. Reproduce

```bash
RD=data/runs/ingest_2021_2025_20261203
.venv/bin/python scripts/ingest_2021_2025/build_panel.py --run-dir $RD
.venv/bin/python scripts/ingest_2021_2025/run_all.py --run-dir $RD --max-parallel 8   # ~65 min
.venv/bin/python scripts/ingest_2021_2025/fetch_vessel_density.py --run-dir $RD
.venv/bin/python scripts/ingest_2021_2025/compare_results.py --run-dir $RD
# water mask and robust statistics (§6)
.venv/bin/python scripts/ingest_2021_2025/build_sea_geoms.py --run-dir $RD
for Y in 2021 2022 2023 2024 2025; do .venv/bin/python scripts/ingest_2021_2025/extract_s2_water_masked.py --year $Y --run-dir $RD & done; wait   # ~55 min if none hangs
.venv/bin/python scripts/ingest_2021_2025/robust_stats.py --run-dir $RD
.venv/bin/python scripts/ingest_2021_2025/trend_year_shock_check.py --run-dir $RD
.venv/bin/python -W ignore scripts/ingest_2021_2025/block_size_sensitivity.py --run-dir $RD
```

The WMS centre series for all years (`aux/vessel_density/annual_wms_centroid_2021_2024.parquet`) was produced with the `wms_centroids` function in `fetch_vessel_density.py`, run as a one-off. `run_all.py` skips any job whose output file exists. Sentinel-1 writes its output progressively, so delete a partial Sentinel-1 file before re-queuing that year.
