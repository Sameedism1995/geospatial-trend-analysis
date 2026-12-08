# Data Verification Report: spatial, satellite and temporal checks (2021–2025)

*Run on 2026-11-19. Follows up `DATA_SOURCE_AVAILABILITY_REPORT.md` §7 (risks R3–R7) and fixes the framework in `DATA_INGESTION_STANDARDS.md` before any ingestion is built.*

**Purpose.** The thesis dataset covered less than one year (2023). The new framework targets **2021–2025 (five full years)**. This report checks, with real observations rather than catalogue claims, which data streams can support a five-year analysis in each zone.

**What was done.** No project code, configuration or research data was modified. All downloads were small:
- SYKE and SHARK per-station sampling reports (~2 MB in total)
- a WorldCover water mask (~6 MB)
- satellite statistics computed server-side in Google Earth Engine at ~1,600 points
- public Copernicus Marine metadata and documentation

Scripts, result tables and the draft zone polygons are in [`docs/verification_20261119/`](docs/verification_20261119/).

---

## 0. Summary

| Check | Result | Consequence for the 5-year framework |
|---|---|---|
| **In‑situ inside study polygons** | **TKU (Turku): yes, all 5 years.** About 1,100–1,190 marine sampling events a year at 313–351 sites, inside the sea polygon. **STO (Stockholm): 2021–2023 only**, and in 2022–23 only in July–August. **ALA (Åland): too thin.** Only about 6 stations are sampled every year, about 25–30 events a year. | Only Turku can support a five-year in‑situ trend or validation series. For Stockholm, in‑situ data validates 2021–23 summers only. For Åland, an external data request is needed. |
| **The bounding boxes are not fit for purpose** | 35–46% of the STO and ALA box sea area lies more than 5 km from any land, in open Baltic waters. The ALA box contains Swedish coast. The ALA and TKU boxes overlap. SYKE events in the TKU box are only 58% marine; the rest are rivers, lakes and ditches. | Replace the boxes with **sea polygons per zone** (v0 draft delivered; a v1 rule is proposed in §1.4). Always filter in‑situ data by site type **and** by the sea mask. |
| **Satellite valid-water pixels** | Sentinel‑2 gives **35–45 clear-water days per point between April and September, in every zone and every year 2021–2025**. Monthly April–September composites are possible at 96–99% of points. November–February are effectively empty. Pixels within 100 m of land are often contaminated. Sampling rises about 35% in 2025 (Sentinel‑2C). | Analysis window **April–September**. Exclude pixels within 100 m of land and 9 inner-channel TKU stations. Store `n_valid_obs` with every composite; 2025 needs a sampling-density control. |
| **Coastal contamination** | The median marine station is **280 m** from land. A 3×3 window of 300 m pixels fits at only **4% (STO)** and **9% (TKU)** of stations. A one-pixel margin at 100 m fits at 88–100%. | **Sentinel‑2-based 100 m products are the only satellite option** for coastal matchups. Use OLCI 300 m only for waters more than 1 km offshore. |
| **SST REP vs NRT** | **Data comparison not run: needs a Copernicus Marine account** (the script is ready). The documentation shows that **both** products change during 2021–2025. REP changes its input data on 2022‑01‑01 and 2024‑07‑20. NRT changes its under-ice rule (2021, 2024) and its **coastal land mask (2024‑07‑31)**, and adds a sensor (2025). The two products also define SST differently: a daily mean at 20 cm (REP) vs a night-time foundation temperature (NRT). | Use NRT as the single 2021–2025 series, with REP as a sensitivity check. Exclude ice-affected pixels. Record each change as a `processing_epoch` step covariate. |
| **HR ocean-colour versions** | The product is **never reprocessed** (processor V01, NRT only). There are 4 changes to its inputs or quality flags inside 2021–2025, plus a format change in November 2025. The provider found no step at the 2022 baseline change. Baltic chlorophyll validation is weak: r² = 0.24, MAPD 71%, N = 193. There are no Baltic turbidity matchups. | Treat HR chlorophyll as **semi-quantitative**. Include a `processing_epoch` covariate in trend models. Validate against SYKE in Turku. |

---

## 1. Spatial validation of in‑situ observations

### 1.1 Method
- **Sea mask.** Built from ESA WorldCover 2021 (10 m), aggregated to a water fraction on a 0.001° × 0.0005° grid (~55 m). A pixel is water when it is ≥ 50% water; WorldCover's unclassified open sea counts as water. "Sea" is the connected water body that contains the open Baltic.
  - Lake Mälaren and the Finnish lakes come out as separate bodies, which is correct (checked visually: `docs/verification_20261119/sea_mask_check.png`).
  - Narrow channels under ~55 m wide can disconnect small inner bays. This is a known limitation of a v0 mask.
- **Zone polygons v0 (draft).** Each zone box from Standards §2.1 intersected with the connected sea. Saved as `docs/verification_20261119/aoi_v0_draft.gpkg`.
- **Each observation is classified as:**
  - `sea`
  - `sea_edge_<=110m`: within 2 pixels, allowing for coordinate rounding
  - `other_water`: a lake, or a disconnected bay
  - `land`
  
  The distance to the coast is computed for every sea point.
- **Observations used:**
  - SYKE: all sampling events for 2021–2025 at sites within 18.5–23.3 E, 59.4–61.1 N (13,146 events at 866 sites), with SYKE's own site type.
  - SHARK: the `report_sampling_per_station` table for the data types *Physical and Chemical* and *Chlorophyll*, 2021–2025, selected by county (Stockholm, Uppsala, Södermanland) and by sea basin (Ålands hav, Skärgårdshavet). Visits are unique station × date × position.

### 1.2 SYKE (Finland: TKU and ALA)

**Site type compared with the sea mask (866 sites):**

| SYKE site type | sea | sea edge ≤110 m | other water | land |
|---|---|---|---|---|
| Coast, inner archipelago (368) | 345 | 10 | 11 | 2 |
| Coast, outer archipelago (144) | 144 | 0 | 0 | 0 |
| Open sea (14) | 14 | 0 | 0 | 0 |
| River / stream / ditch / other / lake / pond (340) | 6 | 4 | 83 | 247 |

- **Marine site types agree with the mask for 98% of sites (513 of 526).** The 13 mismatches are inner bays near Salo (Halikonlahti), Uusikaupunki and Vehmaa. They are cut off by narrow channels at 55 m, so these are mask errors, not coordinate errors.
- **Six non-marine sites lie on the sea:**
  - Four "lake" sites in Pohjanpitäjänlahti (23.2 E). This is a semi-enclosed brackish bay, outside the TKU box.
  - Two river-mouth sites, on the Aura in Turku and at Paimio.
- **Rule:** keep only sites with type 31, 32 or 33 **and** a mask class of `sea` or `sea_edge`.

**TKU zone, sampling events per year:**

| | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|
| All events in the box (as in the availability report) | 1,922 | 2,100 | 2,005 | 2,003 | 2,105 |
| Marine site type | 1,189 | 1,219 | 1,183 | 1,117 | 1,129 |
| **Marine type and inside the v0 polygon** | **1,174** | **1,190** | **1,149** | **1,100** | **1,116** |
| Distinct sites in the polygon | 351 | 348 | 331 | 323 | 313 |

**Results at marine sites only (counted via the OData API, box ∩ marine type):**

| TKU | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|
| Chlorophyll‑a (`CP`) | 828 | 835 | 827 | 770 | 786 |
| Turbidity (`TURB`) | 1,623 | 1,588 | 1,602 | 1,601 | 1,624 |
| Salinity (`SAL`) | 859 | 724 | 722 | 782 | 839 |
| Secchi depth (`SDT`) | 1,031 | 1,045 | 994 | 881 | 955 |

**Seasonality (TKU marine events by month):**
- July–August hold 45–50% of each year's events.
- November–January hold under 4%.
- Every year from 2021 to 2025 has data from February to October.

> **Correction to `DATA_SOURCE_AVAILABILITY_REPORT.md` §3.2:**
> - The TKU counts there included river, lake and ditch sites. Marine sampling events are about 58% of those figures. Turbidity is about 1,600 a year, not about 2,300.
> - The five-year conclusion for Turku still holds.

**ALA zone: the box is misleading.**
- Of the 227 SYKE events in the ALA box over 2021–2025, **145 (64%) fall in the 21.0–21.2 E strip it shares with TKU**. Most of those sites are in Kustavi, on the Finland Proper side.
- Sites inside Åland itself that are sampled in all five years:
  - F64 (open sea, about 19.1 E)
  - Marhällan (Mariehamn)
  - F69
  - Vårdö Delet
  - Kumlinge Kihti
  - Brändö (an intensive station, about 12 visits a year)
- That is **about 25–30 events a year, half of them at Brändö**. The 2021 "MAME" sites were a one-off campaign.

### 1.3 SHARK (Sweden: STO)

**Download note:** SHARK's `bounds` filter is unreliable. For 2021, a 17.5–23.0 E, 58.7–61.0 N box returned a single offshore station (BY29). Filtering must therefore be done by county or basin, followed by a local point-in-polygon test (Standards rule G‑005).

**County filter (Stockholm, Uppsala, Södermanland) → STO, station visits:**

| | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|
| All visits (county filter) | 538 | 341 | 318 | 0 | 0 |
| Inside the STO box | 371 | 171 | 148 | 0 | 0 |
| **Inside the STO sea polygon** | **352** | **163** | **140** | **0** | **0** |
| Stations in the polygon | 93 | 75 | 70 | 0 | 0 |
| Chlorophyll‑a bottle samples in the polygon | 151 | 143 | 140 | 0 | 0 |
| Secchi depth in the polygon | 348 | 163 | 140 | 0 | 0 |

- **The county filter is not a spatial filter.** 507 visits fall outside the STO box: the Södermanland coast near Oxelösund and Nyköping (west of 17.6 E), and the Uppsala coast north of 59.9 N. It also includes Hammarby sjö, a lake in central Stockholm, which the mask correctly rejects.
- **Season:**
  - 2021: visits spread from January to December.
  - 2022: visits in the polygon are almost all in July–August (151 of 163).
  - 2023: **only** July–August (140 of 140).
- **18 stations appear only in 2021.** They are inner archipelago stations such as Baggensfjärden, Trälhavet and Askrikefjärden, so a broader 2021 programme ended. Inner Stockholm has no consistent multi-year series in SHARK.
- **2024–2025 is empty.** SHARK's own package list (`/api/options` → `datasets`) has 48, 44 and 37 *PhysicalChemical* packages for 2021, 2022 and 2023, **9 for 2024 and none for 2025**. The coastal programme packages (e.g. `SVF_DEEP`) stop after 2023. This confirms a delivery delay at the source, not a query error.

**Basin filter (Ålands hav, Skärgårdshavet) → ALA:**
- 95, 93, 93 and 1 visits a year in 2021–2024. Only **9 a year** fall inside the ALA box, at Söderarm, Arholma, Havssvalget and Norrtäljeviken (all **on the Swedish side**, 19.0–19.3 E) and F64 (open sea).
- **SHARK contributes essentially nothing for Åland.**

> **Correction to the availability report §3.2:** "2021–2023 well covered for … the Sea of Åland" referred to the SHARK sea basin. That basin lies almost entirely along the Swedish coast. It does not cover the ALA study zone.

### 1.4 What is wrong with the zone boxes, and the fix

| Zone | Box sea area | % of sea > 5 km from land | Problems |
|---|---|---|---|
| STO | 8,858 km² | 46% | mostly open Baltic south and east of the archipelago; overlaps ALA at 19.0–19.6 E, 59.7–59.9 N |
| ALA | 10,591 km² | 35% | contains the Swedish coast (Söderarm, Arholma, Norrtälje); overlaps TKU at 21.0–21.2 E |
| TKU | 7,543 km² | 3% | includes the Hanko / Gulf of Finland entrance south of about 59.8 N; misses Pohjanpitäjänlahti (> 23.0 E) |

**Proposed v1 rule (a decision for you, in Standards §12 #1):**
- A zone is the **connected sea within 20 km of that region's own coastline**:
  - STO: Stockholm county, plus Uppsala county south of 59.9 N
  - ALA: the Åland municipalities
  - TKU: Varsinais‑Suomi (Finland Proper)
- Overlaps go to the nearest coast.
- An outer "open-sea context" band is kept as a separate zone (`OPEN`).
- **Why 20 km:**
  - it matches the strip covered by the Copernicus HR ocean-colour product
  - it keeps the inner, middle and outer archipelago, which is where shipping and land pressures act
  - it stops the open Baltic from dominating the zone averages
- **Inputs needed:** administrative boundaries (NUTS 2021 / national) and a better coastline. The WorldCover mask is adequate at 55 m but disconnects some inner bays.

---

## 2. Satellite pilot: valid water pixels, gaps and coastal contamination

### 2.1 Method and what it does and does not measure
- **Why Sentinel‑2:** Sentinel‑2 L2A Scene Classification (SCL, 20 m), `COPERNICUS/S2_SR_HARMONIZED`, read in Google Earth Engine. The Copernicus HR ocean-colour product (`009_202`) is built from Sentinel‑2 MSI. Its own quality flags could not be read without a Copernicus Marine account, so SCL is used as a proxy.
- **Sample points:**
  - 250 random sea points per zone, 50 in each distance-to-coast class: 0–100 m, 100–300 m, 0.3–1 km, 1–5 km and > 5 km
  - every in‑situ marine station inside the polygons: TKU 425, STO 93, ALA 29
- **Observations:** all overpasses for 2021–2025. Overlapping tiles from the same day are mosaicked so each **day is counted once**. Each observed day at a point is classed as:
  - clear water (SCL 6)
  - cloud or shadow (3, 8, 9, 10)
  - snow or ice (11)
  - land-like (4, 5), which is a sign of mixed or adjacency pixels at sea points
  - other (1, 2, 7)
- **What this does not measure:**
  - SCL is more permissive than the HR or OLCI water-quality flags. It misses thin cloud, haze, glint and adjacency. So "clear-water days" are an **upper bound** on valid HR pixels.
  - No OLCI (300 m) valid-pixel counts were made; that needs a Copernicus account. For OLCI, the distance-to-coast analysis in §2.3 is the binding constraint anyway.

### 2.2 Results (Sentinel‑2 SCL, daily, 2021–2025, 1,597 points)

**Acquisitions.** Distinct acquisition days per zone and year:

| Zone | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|
| STO | 213 | 210 | 210 | 210 | **236** |
| ALA | 222 | 216 | 224 | 213 | **250** |
| TKU | 206 | 206 | 202 | 202 | **226** |

Scene counts rise by about **35% in 2025**, when Sentinel‑2C joined Sentinel‑2A and 2B. **Sampling density is not constant across the five years.**

**Clear-water days per point per year (median):**

| Zone | Distance from land | 2021 | 2022 | 2023 | 2024 | 2025 | All years: median (p10) | % of observed days cloudy | % land-like |
|---|---|---|---|---|---|---|---|---|---|
| STO | 0–100 m | 54 | 53 | 52 | 46 | 55 | 52 (**5**) | 64 | **4.2** |
| | 100–300 m | 65 | 66 | 59 | 60 | 67 | 65 (50) | 62 | 0.2 |
| | > 1 km | 57–62 | 60 | 54–56 | 49–51 | 62–63 | 55–59 (48–49) | 60 | 0 |
| | **stations** | 60 | 58 | 58 | 54 | 63 | **58 (46)** | 63 | 0.1 |
| ALA | 0–100 m | 50 | 45 | 46 | 41 | 56 | 48 (32) | 64 | 2.0 |
| | > 1 km | 60–64 | 56–63 | 56–59 | 48–53 | 63–65 | 57–63 (48–51) | 60 | 0 |
| | **stations** | 57 | 50 | 56 | 48 | 60 | **55 (45)** | 60 | 0 |
| TKU | 0–100 m | 47 | 38 | 46 | 43 | 55 | 45 (**7**) | 63 | **4.9** |
| | 100–300 m | 58 | 55 | 54 | 48 | 63 | 56 (42) | 61 | 0 |
| | > 1 km | 58–61 | 58–59 | 59–60 | 52–54 | 64 | 59–60 (51–53) | 59 | 0 |
| | **stations** | 54 | 50 | 55 | 48 | 60 | **54 (40)** | 62 | 0.8 |

**Seasonal gaps.** Median clear-water days per month, at points more than 1 km offshore:

| Zone | J | F | M | A | M | J | J | A | S | O | N | D |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| STO | 3 | 3 | 4 | 7 | 8 | 7 | 8 | 6 | 5 | 4 | 3 | 1 |
| ALA | 3 | 3 | 6 | 6 | 8 | 9 | 8 | 6 | 5 | 5 | 3 | 1 |
| TKU | 2 | 3 | 5 | 7 | 7 | 9 | 7 | 7 | 5 | 5 | 3 | 1 |

**April–September, every year:**

| Zone | % of point-months with ≥ 1 clear day (2021–2025) | % with ≥ 2 clear days | Clear days per point, median, by year |
|---|---|---|---|
| STO | 96–98% | 93–97% | 41 / 38 / 39 / 34 / 42 |
| ALA | 98–99% | 93–99% | 40 / 34 / 37 / 33 / 43 |
| TKU | 96–97% | 91–96% | 40 / 35 / 35 / 36 / 44 |

**Interpretation:**
1. **Clear-sky availability is not the bottleneck.** About 35–38% of observed days are clear water. Every zone gets about **35–45 clear Sentinel‑2 days per point between April and September, in every year 2021–2025**. Monthly April–September composites are possible at 96–99% of points in every year.
2. **There is a usable seasonal window.** November to February give only 1–3 SCL "water" days per month. At about 60 °N the winter sun is very low, and ocean-colour processors reject such scenes, so these days are not usable for water quality.
   - **Framework window: April–September**, with March and October as optional shoulder months.
   - **Annual trend metrics: summer (June–August) and growing-season (April–September) means.** Not annual means.
3. **Coastal contamination is concentrated in the first 100 m from shore.**
   - In the 0–100 m class, the worst 10% of points get only **5–7 clear days a year** in STO and TKU, and 4–5% of observations look like land (mixed pixels).
   - From 100 m outward, the land-like share is 0–0.2%.
   - **In TKU, 9 of 425 stations (2%) have no clear-water day in April–September in any of the five years.** These are narrow inner channels with mixed pixels. Exclude them from satellite matchups.
   - Ice adds 2–3% of observations in the TKU inner archipelago in winter. That is outside the analysis window.
4. **The inter-annual differences are real artefacts to control:**
   - **2024** was the cloudiest year (about 10–15% fewer clear days).
   - **2025** has about 10–15% more clear days because a third satellite (S2C) was added.
   - Composites therefore have different numbers of observations each year.
   - **Framework rules:**
     - Store `n_valid_obs` with every composite.
     - Use per-year minimum-observation thresholds.
     - Optionally thin 2025 to the 2021–24 revisit rate in a sensitivity test.
5. **This is an upper bound.** SCL is less strict than the HR quality flags (no glint, adjacency or haze tests). Expect fewer valid HR pixels than shown here, especially in the 100–300 m class. **First step once credentials exist:** repeat the count with the HR product's own flags for one summer month per zone.

### 2.3 Coastal contamination, by geometry

**Share of each zone's sea area farther than X from any land pixel:**

| Zone | > 100 m | > 300 m | > 900 m | > 2 km | > 5 km |
|---|---|---|---|---|---|
| STO | 95% | 84% | 68% | 57% | 46% |
| ALA | 96% | 84% | 65% | 50% | 35% |
| TKU | 91% | 66% | 32% | 13% | 3% |

**Share of in‑situ marine stations that clear a land-free window:**

| Zone (stations) | > 100 m (HR, 1 px) | > 300 m (HR 3×3 / OLCI 1 px) | > 900 m (OLCI 3×3) | > 2 km (1 km products) |
|---|---|---|---|---|
| STO (93) | 95% | 42% | **4%** | 0% |
| ALA (29) | 100% | 83% | 69% | 41% |
| TKU (425) | 88% | 43% | **9%** | 1% |

**Medians:**
- distance from coast for SYKE marine stations: **284 m** (p90 ≈ 1.05 km)
- for SHARK STO stations: **278 m**

**Conclusion:**
- Satellite-to-in‑situ matchups and inner-archipelago water quality need a **100 m Sentinel‑2-based** product.
- **OLCI 300 m and the 1 km multi-sensor products only describe the open, outer waters.** That is a different spatial unit from where the stations are.

---

## 3. Temporal consistency

### 3.1 SST: reprocessed (REP) vs near-real-time (NRT)

| | `SST_BAL_SST_L4_REP_OBSERVATIONS_010_016` | `SST_BAL_SST_L4_NRT_OBSERVATIONS_010_007_b` |
|---|---|---|
| Dataset (STAC) | `cmems_obs-sst_bal_phy-temp_my_l4_P1D-m_202506` | `DMI-BALTIC-SST-L4-NRT-OBS_FULL_TIME_SERIE_202511` |
| Coverage | 1982‑01‑01 to **2024‑12‑31** | **2018‑12‑04** to present |
| Grid | 0.02°, daily, L4 (DMI optimal interpolation) | 0.02°, daily, L4 |
| What "SST" means | **daily mean at 20 cm depth** | night-time analysis from IR and microwave radiometers |
| Inputs inside 2021–2025 | SST_cci v3 L2P until 2021 → **C3S L3U 2022‑01‑01 to 2024‑07‑19** → **L2P from 2024‑07‑20** | AVHRR (NOAA, MetOp), SEVIRI, VIIRS (NOAA‑20; **NOAA‑21 added 2025‑06‑15**), SLSTR (Sentinel‑3A/B); dynamic bias correction against drifting and moored buoys |
| Changes inside 2021–2025 (NRT QUID issue 6.0, Table 4) | see the left column | **2021‑09‑15:** under-ice SST changed from −1.8 °C to −0.79 °C (ice concentration > 30%). **2022‑11‑15:** new first-guess variance (affects error fields only). **2024‑07‑31:** **new land mask** (Globolakes / SST_cci; changes coastal pixels) and a salinity-based freezing point (ice concentration > 15%). **2025‑06‑15:** VIIRS on NOAA‑21 added. System version stays "1.0"; **no reprocessing of earlier data is listed** |
| Published accuracy | (REP QUID not retrieved; the download was truncated) | L4 vs drifting buoys, Mar–Dec 2023: **mean bias −0.16 °C** |

- **Overlap:** 2018‑12‑04 to 2024‑12‑31, about 6 years, which is enough for a robust bias model.
- **Status: not compared.** Downloading the data requires a Copernicus Marine account, which the project doesn't have yet (availability report, risk R12).
- **The comparison is ready to run:** `docs/verification_20261119/scripts/sst_rep_vs_nrt.py`. It will:
  - compute daily NRT − REP bias per zone polygon, with ice months masked
  - test for steps at 2022‑01‑01 and 2024‑07‑20 (±90 days, with autocorrelation-robust tests)
  - anchor both products against FMI in‑situ water temperature, so any step can be attributed to the right product
- **Framework rule:**
  - Record `sst_product` and `input_epoch` on every SST record.
  - For 2021–2025, use **NRT as the single continuous series**, with REP as a sensitivity check.
  - Alternatively, use REP for 2021–24 plus NRT for 2025, after a monthly bias adjustment computed from the overlap.
  - Never splice the two without that adjustment.
  - **Exclude pixel-days with sea-ice fraction > 0.15 from SST trends.** The NRT product sets under-ice SST by rule, and that rule changed in 2021 and 2024. Left in, it creates artificial winter steps, especially in the ice-prone TKU and ALA archipelagos.
  - **Neither product is fully homogeneous over 2021–2025.** Both change their inputs inside the window (REP: 2022‑01‑01 and 2024‑07‑20; NRT: 2021‑09‑15, 2024‑07‑31 and 2025‑06‑15). Record these dates as `processing_epoch` and test for steps.
  - The NRT land-mask change on 2024‑07‑31 affects coastal 2 km pixels. Compare the archipelago pixels before and after it.
  - The expected seasonal bias (daily mean vs night-time) is a difference in definition, not an error.

### 3.2 HR ocean colour (`OCEANCOLOUR_BAL_BGC_HR_L3_NRT_009_202` / `L4_NRT_009_208`)

**Sources:** the product user manual (PUM, issue 3.0, Nov 2025) and the quality synthesis (SQO, issue 4.0, May 2025). The full quality document (QUID) could not be retrieved; the server was too slow.

**Dataset used:** `cmems_obs_oc_bal_bgc_tur-spm-chl_nrt_l3-hr-mosaic_P1D-m_202107` (CHL, SPM, TUR; about 100 m; daily from 2020‑01‑01). It is a single dataset that spans all of 2021–2025, and it continues after the November 2025 format change.

**Processing history inside the study window:**

| Date | Change | Effect on a 2021–2025 series |
|---|---|---|
| May 2021 | Service starts (EiS); products cover 2020‑01‑01 onwards | 2020 to mid‑2021 was probably produced in one batch at launch (inferred; not stated) |
| **2022‑01‑25** | Sentinel‑2 processing baseline 04.00 (radiometric harmonisation, BOA offset) | The provider found "no systematic changes" before vs after, but notes "subtle differences may be spotted when longer time series will be available" |
| **June 2022** | Improved quality flags: corrupt pixels, bottom reflection, cloud shadow | No reprocessing is mentioned, so **valid-pixel counts and shallow-water pixels may change from mid‑2022** |
| **2023‑07‑23** | Sentinel‑2 processing baseline 05.11 | No assessment published |
| **2025‑01‑23** | **Sentinel‑2C replaces Sentinel‑2A** | New sensor; a cross-calibration step is possible |
| Nov 2025 | Tile products frozen; regional mosaics only | Access path changes; the mosaic dataset is continuous |

**Processor:** version V01 throughout, NRT only, **no multi-year reprocessing exists**.

**Validation (SQO, L3, Baltic):**
- **Chlorophyll‑a:** r² = 0.24, MAPD = 71%, bias +0.06 (log10 units), N = 193.
- **Turbidity:** matchups only for the North-West Shelf, Iberia–Biscay–Ireland and Mediterranean regions (MAPD 61–69%). **There are no Baltic turbidity matchups.**

**Framework rules:**
1. Store `processing_epoch` on every record (E0 < 2022‑01‑25 ≤ E1 < 2022‑06 ≤ E2 < 2023‑07‑23 ≤ E3 < 2025‑01‑23 ≤ E4), along with the satellite platform (S2A, S2B or S2C).
2. Trend models include epoch step terms; a trend that only appears across an epoch boundary is flagged.
3. Valid-pixel counts are reported per epoch.
4. Use HR chlorophyll as a relative or anomaly indicator. Turbidity and SPM need local validation against SYKE turbidity in TKU before any quantitative use.

---

## 4. Which data streams actually support five years (2021–2025)?

**Legend:**
- ✅ all five years verified with observations inside the zone
- 🟡 five years available, with a stated caveat
- 🔶 fewer than five years, or partial
- ❌ not usable
- *(AR)* carried over from the availability report, not re-tested here

| Data stream | STO (Stockholm) | ALA (Åland) | TKU (Turku) |
|---|---|---|---|
| **In‑situ water quality** (Chl‑a, turbidity, Secchi) | 🔶 **2021–23 only.** SHARK has 140–352 visits a year in the polygon, July–August only in 2022–23, and nothing in 2024–25 (delivery delay) | ❌ about 25–30 SYKE events a year at 6 stations; SHARK contributes about none | ✅ **SYKE: about 1,100–1,190 marine events a year at 313–351 sites, every year.** Chl‑a about 770–835, turbidity about 1,600, Secchi about 880–1,045 a year |
| **Satellite water quality, 100 m** (Sentinel‑2 / HR ocean colour) | 🟡 40 clear days a year (April–September); HR is near-real-time with 4 processing changes; Chl‑a r² 0.24 | 🟡 same | 🟡 same; plus **SYKE matchups possible** (88% of stations more than 100 m from land) |
| **Satellite water quality, 300 m–1 km** (OLCI multi-year, GlobColour) | 🟡 reprocessed and consistent, but only for **open and outer waters** (4% of stations usable) | 🟡 more usable (69% of stations) | 🔶 inner archipelago unresolvable (9% of stations) |
| **SST** (Copernicus Marine L4, 2 km) | 🟡 the NRT product covers all 5 years as one series; data comparison pending credentials; exclude ice pixels | 🟡 | 🟡 2 km cells are coarse for the inner archipelago |
| **Shipping exposure** (EMODnet / HELCOM AIS density) *(AR)* | 🔶 **2021–2024**; no open 2025 | 🔶 2021–2024 | 🔶 2021–2024 |
| **Weather, sea level, waves** (FMI / SMHI stations; ERA5) *(AR)* | ✅ (AR, sampled) | ✅ (AR) | ✅ (AR) |
| **Physics and wave reanalysis** (Copernicus Marine BAL) *(AR)* | 🟡 catalogue to 2026, about 1 nmi grid, regional context only | 🟡 | 🟡 |

**Bottom line for "at least five years":**
- **A full five-year, in‑situ-validated design is possible in TKU only.** It combines SYKE, Sentinel‑2/HR April–September composites, SST and weather.
- **STO and ALA can have five-year satellite and physical series, but not five-year in‑situ validation.**
  - STO: validation from 2021–23 summers only.
  - ALA: from about 6 stations.
- **Shipping exposure is four years (2021–2024)** unless EMODnet releases 2025, or a commercial dataset is bought.

There are two honest ways to keep "five years" across all three zones:
- **(a)** Five years of satellite and physical indicators in all zones, with validation concentrated in TKU and transferred to STO/ALA as an explicit assumption; exposure analysis for 2021–2024.
- **(b)** Request data from Länsstyrelsen Stockholm and SMHI (SHARK delivery for 2024–25), and from ÅMHM / Ålands landskapsregering for Åland, before the in‑situ layer is frozen.

---

## 5. Changes to the framework (`DATA_INGESTION_STANDARDS.md`)

These are proposed edits. **`DATA_INGESTION_STANDARDS.md` has not been modified yet**; this list is for your approval.

| # | Section | Change | Evidence |
|---|---|---|---|
| F1 | §2.1 AOI | Replace the bounding boxes with **sea polygons per zone**: the region's coast + 20 km, connected sea, overlaps resolved to the nearest coast, plus a separate `OPEN` context zone. v0 draft polygons delivered. Needs admin boundaries and a coastline source (decision §12 #1, #8) | §1.4: the boxes are 35–46% open sea, ALA includes Sweden, ALA and TKU overlap |
| F2 | §2.1 / §12 #8 | Land/sea mask: start from WorldCover 2021 at about 55 m (as built here), refined with national coastlines for inner bays. Store `dist_to_coast_m` on every record | §1.1, §2.3 |
| F3 | QC rules | New rule **`G-011` in‑situ site eligibility**: SYKE `YmpTyyppi_Id ∈ {31, 32, 33}` **and** mask class `sea` or `sea_edge`; SHARK always point-in-polygon after a county/basin query (the API `bounds` filter is unreliable) | §1.2–1.3 |
| F4 | §2.2 temporal domain | Keep 2021–2025, and add **analysis seasons**: April–September (satellite water quality), June–August (summer metrics). Annual means are not computed for optical variables | §2.2 |
| F5 | Metadata schema | New fields: **`processing_epoch`**, `platform` (S2A/S2B/S2C, sensor), `n_valid_obs` (composites), `dist_to_coast_m`, `ice_flag` | §2.2, §3 |
| F6 | QC rules | New rule **`S-0xx` coastal margin**: drop satellite pixels within 100 m of land (100 m products) or within 900 m (300 m products); flag 100–300 m pixels as `suspect` | §2.2 item 3, §2.3 |
| F7 | QC rules | **SST:** exclude pixel-days with `sea_ice_fraction > 0.15` from trends; never splice REP and NRT without a bias model from their overlap | §3.1 |
| F8 | Analysis standards | Trend models include **epoch step terms** for HR (2022‑01‑25, 2022‑06, 2023‑07‑23, 2025‑01‑23) and SST (REP: 2022‑01‑01, 2024‑07‑20; NRT: 2021‑09‑15, 2024‑07‑31, 2025‑06‑15), plus a sampling-density covariate (`n_valid_obs`) | §2.2 item 4, §3 |
| F9 | Source registry | SYKE becomes the **primary validation source** (TKU). SHARK is marked "2021–2023, summer-only from 2022". ALA in‑situ is marked "data request required" | §1 |
| F10 | Pilot (Phase 3) | First credentialed task: HR L3 own-flag valid-pixel count for 1 month per zone, plus running the SST REP/NRT script. Both scripts are ready | §2.1, §3.1 |

**Open items that need you:**
1. Approve F1–F10, and choose design (a) or (b) from §4.
2. Create a free **Copernicus Marine** account (for SST, HR flags and OLCI) and, optionally, a CDSE account. Credentials go in environment variables only.
3. Decide whether to email SMHI/Länsstyrelsen (SHARK 2024–25) and ÅMHM (Åland). I can draft both emails.

---

### Reproducibility
- Everything is in `docs/verification_20261119/`: scripts, result CSVs, `aoi_v0_draft.gpkg` and the mask figure.
- The Earth Engine project is the one already used by the pipeline. The Earth Engine and WorldCover outputs are reproducible from the scripts.
- SYKE: `https://rajapinnat.ymparisto.fi/api/vesla/2.0/odata/` (`Naytteenotto`, `Paikka`, `VedenlTulos`, `YmpHavainto`). The service caps responses at 500 rows per page and requires `Accept: application/json` (`$format` is rejected).
- SHARK: `POST https://shark.smhi.se/api/sample/download` with `tableView=report_sampling_per_station`. Requests take 10 s to 25 min; a district-wide request timed out.
- Copernicus Marine: STAC metadata, plus the PUM and SQO at `documentation.marine.copernicus.eu`.
- Counts are as of 2026‑11‑19. Provider archives grow as delayed data arrives (especially SHARK for 2024–25).
