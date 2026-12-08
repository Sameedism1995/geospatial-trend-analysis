# Data Source Availability Report (2021–2025)

**Study areas:** Stockholm archipelago (STO), Åland Islands and Sea of Åland (ALA), Turku / Archipelago Sea (TKU)
**Period:** 2021‑01‑01 to 2025‑12‑31
**Checked on:** 2026‑11‑19. Nothing was downloaded beyond small metadata and sample responses, and no repository code, configuration or data was changed.
**Companion documents:** `CURRENT_DATA_INGESTION_AUDIT.md`, `DATA_INGESTION_STANDARDS.md`

> **Corrections (2026‑11‑19, see `DATA_VERIFICATION_REPORT.md` §1):**
> - The SYKE TKU counts in §3.2 include river, lake and ditch sites. Marine events are about 58% of them (about 1,100–1,190 a year).
> - SHARK's "Ålands hav" basin lies along the Swedish coast and contributes almost nothing to the ALA zone.
> - SHARK Stockholm sampling in 2022–23 is July–August only.

### How availability was verified
Each claim carries an **evidence level**. Only E3 and E4 count as proof that observations exist in our study areas.

| Level | Meaning |
|---|---|
| **E1** | Catalogue or metadata lists the period and variables (product exists; says nothing about valid data in our areas) |
| **E2** | A sample query returned **actual values** at points inside our study areas |
| **E3** | **Counted** observations per year inside our study areas via the provider's API |
| **E4** | Downloaded and quality-checked (not done in this audit) |
| **D** | Documentation or third-party reporting only (access terms, prices) |

All probes are reproducible from the endpoints listed in each section.

---

## 1. Existing data sources in the repository (re-checked today)

Re-inspected after the cleanup (`data/aux/`, `data/modeling_dataset.parquet`, `data/processed/`, `config/ingestion_sources.yaml`):

| Dataset in repo | Provider / access used | Variables | Resolution used | Coverage in repo | Status |
|---|---|---|---|---|---|
| `data/aux/sentinel2_water_quality.parquet` | Copernicus S2 L2A via Google Earth Engine | NDWI, NDTI, NDCI, FAI, B11 | weekly × 0.1° cells (0.2° sampling box) | **2023 only**; 18.2% non-null | no water mask; low coverage |
| `data/aux/no2_grid_week.parquet` | Sentinel‑5P NRTI L3 NO₂ via GEE | tropospheric NO₂ | weekly, 3.5 km reducer | **2023 only**; 89.9% non-null | NRTI, not reprocessed product |
| `data/aux/sentinel1_oil_slicks.parquet` | Sentinel‑1 GRD via GEE | dark-water fraction (VH < weekly p20) | weekly | **2023 only**; 94.6% non-null | relative proxy, not an oil product |
| `data/aux/sentinel2_land_metrics.parquet` | S2 L2A via GEE | land NDVI | weekly | **2023 only**; 2.3% non-null | land-only, near-empty at sea |
| `vessel_density_t` in `modeling_dataset.parquet` | EMODnet vessel density GeoTIFFs | hours km⁻² month⁻¹ (summed over ship types) | annual value per cell | **2023 only**; 75.9% non-null | annual value broadcast to weeks |
| `data/processed/emodnet_tiff_summary.csv` | EMODnet | per-file statistics | n/a | lists rasters for 2017–2024 | **raster files themselves not in the repo** |
| `data/processed/sentinel/spectral_weekly/` | Sentinel Hub Statistical API | NDVI/NDWI/EVI/NDTI | weekly per cell | 2023 only | no cloud or water mask |
| `data/processed/helcom/`, `data/processed/emodnet/` | HELCOM / EMODnet catalogues | **metadata only** | n/a | n/a | no measurements |
| wind (computed at analysis time) | Open‑Meteo ERA5 archive | u, v, speed | ≤ 8 cluster points | 2023 | not stored |
| `data/aux/baltic_ports.csv` | manual | port coordinates | n/a | n/a | 5 ports |

**What's missing, compared with the new research scope:**
- **Years:** every analysis dataset covers **2023 only**. 2021, 2022, 2024 and 2025 are entirely absent.
- **Space:** the main 315-cell panel covers the Åland–Turku box only. Stockholm cells exist only in the archived 838-cell "Stockholm-expanded" panel, where vessel density is 71.5% missing.
- **Variables absent:**
  - in‑situ chlorophyll‑a, turbidity, Secchi depth, suspended matter, salinity
  - satellite chlorophyll‑a / suspended particulate matter (SPM) products
  - sea surface temperature (SST), currents, waves, sea level
  - precipitation and air temperature
  - any AIS-derived traffic at monthly or finer resolution
- **Known quality limits** (detailed in `CURRENT_DATA_INGESTION_AUDIT.md` §10):
  - artefact grid cells outside the study area
  - Sentinel Hub grid-ID collisions
  - no water mask on the water-quality indices
  - overlapping sampling regions
  - annual vessel density with no weekly signal
  - Sentinel‑1 "probability" that is a relative darkness quantile, not a detection

---

## 2. Providers investigated

| Theme | Provider | Outcome |
|---|---|---|
| AIS / traffic | EMODnet Human Activities (vessel density by Cogea; route density by EMSA) | verified through WMS (E2) |
| | HELCOM AIS shipping density | verified metadata + download links (E1) |
| | Kpler (now including MarineTraffic and **Spire Maritime**) | commercial (D) |
| | EMSA SafeSeaNet / SAT‑AIS | restricted to authorities (D) |
| | *Extra:* Fintraffic Digitraffic AIS | open but no historical API (D) |
| In‑situ water quality | SYKE (Vesla database) | verified per-year counts (E3) |
| | SMHI SHARK | verified per-year counts (E3) |
| | ICES (oceanographic database) | API changed; **not verified** |
| | *Extra:* Åland (ÅMHM / landskapsregering) | no open data portal found |
| | *Extra:* Copernicus Marine Baltic in‑situ (`INSITU_BAL_…_013_032`) | catalogue only (E1) |
| Satellite ocean colour | Copernicus Marine Baltic OLCI multiyear, GlobColour, Baltic high-resolution | catalogue verified (E1) |
| | Sentinel‑3 OLCI via Copernicus Data Space (CDSE) / EUMETSAT | product counts over the study area (E3) |
| Weather & ocean | FMI open data | values returned for 2021 and 2025 (E2) |
| | SMHI open data (meteorological and oceanographic observations) | station spans verified (E1+) |
| | Copernicus Marine Baltic physics, waves, SST, biogeochemistry | catalogue verified (E1) |

---

## 3. Verified availability by source

### 3.1 Maritime traffic (AIS-derived)

**EMODnet Human Activities: Vessel Density** · [catalogue record](https://emodnet.ec.europa.eu/geonetwork/srv/api/records/0f2f3ff1-30ef-49e1-96e7-8ca78d58a07c) · WMS `https://ows.emodnet-humanactivities.eu/wms`
- **Layers:** `vesseldensity_all` (monthly totals), `vesseldensity_allavg` (annual averages), and per ship type `vesseldensity_00…` (codes 0 = Other, 1 = Fishing, 2 = Service, 3 = Dredging, …).
- **Units:** hours per km² per month, on a 1 km grid (EPSG:3035). Built from AIS purchased from CLS, ORBCOMM and vesseltracker.com.
- **Coverage (E1, WMS time dimension):** monthly **2017‑01 to 2024‑12**; annual 2017–2024. **2025 is not published.**
- **Sampled values (E2):**

  | Point | Jun 2021 | Jun 2024 | Jun 2025 |
  |---|---|---|---|
  | STO (59.40 N, 18.95 E) | 4.74 | 2.53 | service exception (not published) |
  | ALA (60.05 N, 19.50 E) | 0.10 | 0.40 | service exception |
  | TKU (60.30 N, 21.80 E) | 3.51 | 1.08 | service exception |

- **Licence:** CC BY 4.0. Cite EMODnet Human Activities and CLS (D).
- **Limitations:**
  - no 2025 data
  - monthly resolution at best, so no weekly dynamics
  - methodology is annual; check its consistency across years before computing trends

**EMODnet Human Activities: Route Density (EMSA)**, same WMS
- **Layers:** `routedensity_all` (monthly), `routedensity_allavg` (annual), `routedensity_allseasonal`.
- **Units:** number of routes per 1 km cell (EMSA).
- **Coverage (E1):** monthly **2019‑01 to 2026‑10**, annual 2019–2025, so **2025 is covered**.
- **Sampled values (E2):** present for 2021, 2023 and 2025.
- **⚠ Quality concern (unexplained):** at the Stockholm approach the June value fell from 153 (2021) and 171 (2023) to **5 (2025)**. The annual 2025 total there is 49. This may be a methodology or input change; the cause is not documented in the layer abstract. Treat this layer as **not comparable across years** until explained.

**HELCOM AIS shipping density** · [metadata record](https://metadata.helcom.fi/geonetwork/srv/api/records/2558244b-0cea-46e9-8053-af6ef5d01853) (dateStamp 2026‑04‑20)
- **Contents:** annual density maps (ships crossing each 1 km cell) per IMO ship category.
- **Coverage:** temporal extent **2006‑01‑01 to 2024‑12‑31**. Direct annual zips exist for 2020–2024, e.g. `https://maps.helcom.fi/website/download/Shipping_traffic_intensity/2024.zip`. A HEAD request returned HTTP 200 (2021: 13.4 MB; 2024: 3.1 MB). **No 2025.**
- **Licence:** free for non-commercial use with citation (D, from HELCOM material; confirm on the download page). Raw HELCOM AIS is governed by HELCOM Recommendation 33/1 and is not open.
- **Limitations:** annual only. The 2024 zip is a quarter the size of the 2021 one; its contents are unverified.

**Kpler (MarineTraffic; Spire Maritime acquired in 2025)** · [historical AIS product](https://www.kpler.com/product/maritime/historical-ais)
- **Offer:** historical AIS positions (stated "over 10–11 years" and "since 2010" on different pages), delivered through API, Snowflake, FTP or custom extracts. University research is listed as a use case (D).
- **Spire:** Spire Global's maritime AIS business was sold to Kpler in April 2025 (secondary reporting, e.g. [Riviera](https://www.rivieramm.com/news-content-hub/kpler-acquires-spire-maritime-82984)). Treat Spire as part of Kpler.
- **Price:** **not published.** Priced per dataset (area, vessels, date range, sampling). Requires a sales quote. **Restricted.**

**EMSA SafeSeaNet / SAT‑AIS** · [requesting access](https://www.emsa.europa.eu/we-do/safety/maritime-security/293-data/2078-requesting-access-to-safeseanet.html), [request forms](https://emsa.europa.eu/ssn-main/data-request-ssn/request-forms.html)
- Data is addressed to EU and national administrations. EMSA's SAT‑AIS procedure states that provision to **research institutions or universities is outside its scope** (D). **Restricted.** The only realistic route is through a national authority partner.
- EMSA's open contribution is the route-density product on EMODnet (above).

**Fintraffic Digitraffic AIS** · [marine traffic](https://digitraffic.fi/en/marine-traffic)
- **Licence:** CC BY 4.0, free.
- **Coverage:** Finnish waters, real time. The public API serves **latest positions only, with no history** (forum statement, D). It is unsuitable for 2021–2025 unless an archive is obtained separately (unverified).

### 3.2 In‑situ water quality (validation)

**SYKE: Vesla surface water quality** · OData `https://rajapinnat.ymparisto.fi/api/vesla/2.0/odata/`
- **Licence:** CC BY 4.0 ([SYKE licence](https://www.syke.fi/en/environmental-data/use-license-and-responsibilities)). No registration needed.
- **Counted per year (E3)**, with site coordinates inside the study-area boxes:

  | Box | Sites | Sampling events 2021 / 22 / 23 / 24 / 25 | Chl‑a results 21 / 23 / 25 | Turbidity (FNU) 21 / 23 / 25 | Salinity 21 / 23 / 25 | Secchi 21 / 25 |
  |---|---|---|---|---|---|---|
  | TKU (21.0–23.0 E, 59.7–60.9 N) | 1,806 | 1,922 / 2,100 / 2,005 / 2,003 / 2,105 | 878 / 873 / 835 | 2,300 / 2,357 / 2,556 | 859 / 722 / 839 | 1,157 / 1,110 |
  | ALA (19.0–21.2 E, 59.7–60.6 N) | 467 | 59 / 47 / 41 / 39 / 41 | 113 / 81 / 67 | 105 / 105 / 113 | 421 / 334 / 284 | n/c |

- **Codes:**
  - chlorophyll‑a `CP` (µg/l)
  - turbidity `TURB` (FNU)
  - salinity `SAL` (‰)
  - suspended solids `SS` (mg/l; present, not counted)
  - Secchi depth `SDT` (m; stored as a field observation, `YmpHavainto`)
- **Assessment:** **excellent for Turku in all five years; sparse for Åland.** Åland's own monitoring is run by ÅMHM for the regional government. Its data is reported to Finland and HELCOM, but **no open download was found** (see §7).
- **Limitations:**
  - mostly open-water season
  - mixed methods (several determination codes per quantity must be harmonised)
  - the boxes include some freshwater or estuary sites, so filtering by site type is needed

**SMHI SHARK (Swedish Ocean Archive)** · API `https://shark.smhi.se/api/` (`/options`, `/sample/count`, `/sample/download`), client [SHARK4R](https://github.com/sharksmhi/SHARK4R)
- The old `sharkdata.smhi.se` host **no longer resolves**. Code must use the new API.
- **Licence:** marine monitoring data is CC0 (D, SMHI). No registration needed.
- **Parameters** in "Physical and Chemical" include Chlorophyll‑a bottle, Secchi depth, Turbidity TURB, Humus, Salinity and Temperature (CTD and bottle), O₂.
- **Counted per year (E3)**, rows in the overview table:

  | Filter | Data type | 2021 | 2022 | 2023 | 2024 | 2025 |
  |---|---|---|---|---|---|---|
  | County = Stockholm | Physical & Chemical | 26,247 | 9,506 | 5,866 | **0** | **0** |
  | County = Stockholm | Phytoplankton | 15,735 | 12,473 | 15,090 | **0** | **0** |
  | Basin = Ålands hav | Physical & Chemical | 5,042 | 4,847 | 4,334 | 120 | **0** |
  | Basin = Skärgårdshavet (Archipelago Sea) | all | 0 | 0 | 0 | 0 | 0 |

- **Assessment:**
  - **2021–2023 well covered for Stockholm and the Sea of Åland.**
  - **2024–2025 are effectively missing**, although the API reports a maximum year of 2025. The likely cause is a delay in reporting data to SHARK (not confirmed with SMHI).
  - The falling row counts from 2021 to 2023 also need explaining (fewer deliveries, or different programmes).
  - SHARK does not cover Finnish waters (Turku).
  - The count endpoint ignores bounding boxes, so a station-level spatial filter must be applied after download.

**ICES oceanographic database** · [portal](https://www.ices.dk/data/data-portals/Pages/ocean.aspx)
- The documented SOAP service (`ocean.ices.dk/webservices/hydchem.asmx/GetICEData`) now returns the portal's HTML page instead of data. No replacement API was found.
- ICES Baltic holdings are largely national submissions (SMHI, SYKE), so they mostly duplicate the sources above. **Unverified.** Manual portal download or an email request (`accessions@ices.dk`) are possible.

**Copernicus Marine Baltic in‑situ** · `INSITU_BAL_PHYBGCWAV_DISCRETE_MYNRT_013_032`
- Catalogue lists chlorophyll (CPHL / CHLT), CDOM, currents (EWCT), oxygen and atmospheric parameters, with history to 1860 and latest data to 2026‑11 (E1). **Platforms inside our study areas: unverified.** Likely includes FMI/SMHI buoys and Ferrybox lines (e.g. Alg@line, which crosses the study region; unverified).

### 3.3 Satellite water-quality observations

All Copernicus Marine (CMEMS) items below were checked through the public STAC catalogue (`https://stac.marine.copernicus.eu/metadata/<PRODUCT_ID>/product.stac.json`), evidence level E1.

| Product ID | Dataset IDs (examples) | Variables | Resolution | Time coverage | 2021–25 |
|---|---|---|---|---|---|
| **`OCEANCOLOUR_BAL_BGC_L3_MY_009_133`** (Baltic multiyear L3) | `cmems_obs-oc_bal_bgc-plankton_my_l3-olci-300m_P1D-m_202506`; `…-plankton_my_l3-multi-1km_P1D_202411`; `…-transp_my_l3-olci-300m_P1D_202211`; `…-reflectance_my_l3-olci-300m_P1D_202211` | CHL, phytoplankton groups, CYANOBLOOM, KD490, Rrs (OLCI bands), IOPs, QI flags | OLCI 300 m; multi-sensor 1 km; daily | OLCI 2016‑04‑26 to 2026‑11‑10; multi 1997 to 2026‑09 | ✔ |
| `OCEANCOLOUR_BAL_BGC_L4_MY_009_134` | `…-plankton_my_l4-olci-300m_P1M-m_202506` | monthly CHL (+ count, error), primary production | 300 m / 1 km / 4 km; monthly | to 2026‑10 | ✔ |
| **`OCEANCOLOUR_BAL_BGC_HR_L3_NRT_009_202`** (high resolution) | `cmems_obs_oc_bal_bgc_tur-spm-chl_nrt_l3-hr-mosaic_P1D-m_202107` | **CHL, SPM, TUR** | ~100 m (lon step 0.00175°); daily | **2020‑01‑01** to 2026‑11‑17 | ✔ (NRT) |
| `OCEANCOLOUR_BAL_BGC_L3_NRT_009_131` | `…plankton_nrt_l3-olci-300m_P1D_202411` | CHL, Rrs, KD490 | 300 m | from 2023‑04 (CHL from 2024‑11) | ✘ partial |
| `OCEANCOLOUR_GLO_BGC_L3_MY_009_103` (GlobColour) | `cmems_obs-oc_glo_bgc-transp_my_l3-multi-4km_P1D_202611`; `…-plankton_my_l3-olci-300m_P1D_202611` | CHL; **SPM, ZSD (Secchi), KD490** at 4 km; CHL at 300 m | 4 km / 300 m | 1997 / 2016 to 2026‑11 | ✔ |

**Sentinel‑3 OLCI Level‑2 Water Full Resolution (`OL_2_WFR`)** via the [CDSE OData catalogue](https://catalogue.dataspace.copernicus.eu/odata/v1/Products) (no login needed to search):
- Products intersecting the study-area polygon: **1,027 (2021), 1,032 (2023), 1,028 (2025)** (E3 at product level).
- These are scene counts, not cloud-free water pixels.
- The same data is distributed by EUMETSAT; its Data Store collection IDs were not verified here.
- Free download needs a CDSE (or EUMETSAT) account.

Sentinel‑2 L2A remains available (382 products intersecting the study area in June 2025 alone, E3) for 10–20 m coastal work.

**Limitations common to all ocean colour data (expected, not yet measured):**
- Long gaps from November to February (low sun, cloud, ice).
- Adjacency and land contamination in the narrow archipelago channels, especially at 300 m.
- Baltic CDOM-rich waters make standard algorithms less reliable.
- **The number of valid pixels in the STO, ALA and TKU archipelagos is unverified.** It needs a small credentialed subset download (Phase 3 of the standards).

**Licence:** Copernicus Marine is free; personal credentials are issued; attribution "E.U. Copernicus Marine Service Information" plus DOI ([licence](https://marine.copernicus.eu/user-corner/service-commitments-and-licence)).

### 3.4 Weather and ocean conditions

**FMI open data** · WFS `https://opendata.fmi.fi/wfs` · licence **CC BY 4.0** ([FMI](https://en.ilmatieteenlaitos.fi/open-data-licence)). No key was needed for the sample queries.

| Stored query | Sample result (E2) |
|---|---|
| `fmi::observations::weather::daily::simple` | Turku and Mariehamn returned daily mean/min/max temperature, precipitation and snow on **2021‑01‑15 and 2025‑12‑15** |
| `fmi::observations::weather::hourly::simple` | 19 stations in the Finnish/Åland part of the box (including Utö, Mariehamn, Kumlinge); temperature, wind speed/direction, gusts, precipitation, humidity, pressure |
| `fmi::observations::mareograph::simple` | Turku sea level (`WATLEV`) and water temperature (`TW_PT1H_AVG`) on 2021‑06‑01 and 2025‑06‑01; gauges incl. Föglö/Degerby and Hanko |
| `fmi::observations::wave::simple` | Wave buoys returned Hs, period, direction and water temperature on 2021‑06‑01 and 2025‑06‑01; incl. Northern Baltic Proper (59.25 N, 21.00 E) |

Limitations: the wave buoys are removed in winter (expected; unverified). Continuity over the full five years has not been counted.

**SMHI open data** · meteorological API `https://opendata-download-metobs.smhi.se/api`, oceanographic API `https://opendata-download-ocobs.smhi.se/api` · licence **CC BY 4.0 SE** ([terms](https://www.smhi.se/data/oppna-data/villkor-for-anvandning-1.30622)). Stations in the whole study box whose record spans 2021‑01‑01 to 2025‑12‑31 (E1; continuity within the span unverified):

| Parameter | Stations in box | Spanning 2021–2025 | Examples |
|---|---|---|---|
| Wind speed (hourly) | 42 | 15 | Stockholm‑Bromma, Skarpö A, Landsort A, Berga |
| Air temperature (hourly) | 78 | 18 | same |
| Precipitation (daily) | 144 | 31 | Dalarö D, Norrveda |
| Sea temperature (oceanographic) | 13 | 7 | Huvudskär Ost buoy, Landsort Norra, Nynäshamn |
| Significant wave height | 9 | 2 | **Huvudskär Ost buoy**, Finngrundet |
| Sea level | 10 | 5 | Stockholm‑Skeppsholmen, Landsort Norra |

Note: SMHI's corrected archive and its recent-months data come from different endpoints, and the most recent months may still be provisional.

**Copernicus Marine Baltic models and SST** (E1):

| Product ID | Key dataset | Variables | Resolution | Time coverage | 2021–25 |
|---|---|---|---|---|---|
| **`BALTICSEA_MULTIYEAR_PHY_003_011`** | `cmems_mod_bal_phy_my_P1D-m_202303` | temperature, salinity, **currents uo/vo**, mixed layer, sea level, ice, bottom T | lon step 0.0278° (~1 nmi); daily, monthly, yearly | 1993 to **2026‑09‑30** | ✔ |
| `BALTICSEA_ANALYSISFORECAST_PHY_003_006` | `cmems_mod_bal_phy_anfc_PT1H-i_202411` (+ `_202611`) | as above + hourly, detided currents | ~1 nmi; 15‑min / hourly | from 2022‑12 (monthly from 2021‑11) | partial |
| **`BALTICSEA_MULTIYEAR_WAV_003_015`** | `cmems_mod_bal_wav_my_PT1H-i_202411` | **VHM0 (Hs)**, wind-sea/swell, direction, periods | ~1 nmi; hourly | 1980 to **2026‑09‑01** | ✔ |
| `BALTICSEA_MULTIYEAR_BGC_003_012` | `cmems_mod_bal_bgc_my_P1D-m_202303` | **model** chl, zsd, O₂, nutrients, pH | ~1 nmi; daily | 1993 to 2026‑09‑30 | ✔ (model) |
| `SST_BAL_SST_L4_REP_OBSERVATIONS_010_016` | `cmems_obs-sst_bal_phy-temp_my_l4_P1D-m_202506` | analysed SST, ice fraction | 0.02°, daily | 1982 to **2024‑12‑31** | ✘ 2025 missing |
| **`SST_BAL_SST_L4_NRT_OBSERVATIONS_010_007_b`** | `DMI-BALTIC-SST-L4-NRT-OBS_FULL_TIME_SERIE_202511` | analysed SST | 0.02°, daily | 2018‑12‑04 to 2026‑11‑18 | ✔ (NRT) |
| `SST_BAL_PHY_SUBSKIN_L4_NRT_010_034` | `cmems_obs-sst_bal_phy-subskin_nrt_l4_PT1H-m_202211` | hourly subskin SST | 0.02°, hourly | from 2022‑05 | partial |

**Limitation:** at ~1 nmi, the models cannot resolve the inner Stockholm and Turku archipelago channels. Values there are grid-cell averages and model output, not observations.

---

## 4. Availability by study region

✔ = verified for all of 2021–2025 · ◐ = partial (years or density) · ✘ = not available · ? = unverified

| Need | Stockholm (STO) | Åland (ALA) | Turku (TKU) |
|---|---|---|---|
| Vessel density, monthly (EMODnet) | ◐ 2021–24 (E2) | ◐ 2021–24 (E2) | ◐ 2021–24 (E2) |
| Route density, monthly (EMSA) | ◐ 2021–25, quality flag | ◐ | ◐ |
| HELCOM AIS density, annual | ◐ 2021–24 | ◐ 2021–24 | ◐ 2021–24 |
| In‑situ chl‑a / turbidity / Secchi | ◐ SHARK 2021–23 (E3) | ◐ SHARK 2021–23 + sparse SYKE (E3) | ✔ SYKE 2021–25 (E3) |
| Satellite CHL (300 m, multiyear) | ✔ (E1) | ✔ (E1) | ✔ (E1) |
| Satellite SPM / turbidity (~100 m, NRT) | ✔ (E1) | ✔ (E1) | ✔ (E1) |
| Valid satellite pixels in archipelago | ? | ? | ? |
| Weather stations (wind, temp, precip) | ✔ SMHI (E1) | ✔ FMI (E2) | ✔ FMI (E2) |
| Sea level gauges | ✔ SMHI (E1) | ✔ FMI Föglö/Degerby (E2) | ✔ FMI Turku (E2) |
| Wave observations | ◐ SMHI Huvudskär buoy (E1) | ◐ FMI buoys, open sea only | ◐ FMI buoys, open sea only |
| Currents / waves / sea temperature (models) | ✔ CMEMS (E1) | ✔ (E1) | ✔ (E1) |
| Satellite SST 2025 | ✔ NRT only (E1) | ✔ NRT only | ✔ NRT only |

---

## 5. Access requirements and costs

| Source | Registration | Cost | Licence |
|---|---|---|---|
| Copernicus Marine (all CMEMS products) | free account (personal credentials) | free | Copernicus Marine licence; attribution + DOI |
| CDSE / EUMETSAT (Sentinel‑2/‑3 raw) | free account | free | Copernicus open licence |
| EMODnet Human Activities | none | free | CC BY 4.0 (cite EMODnet + CLS) |
| HELCOM density maps | none | free | non-commercial use, cite HELCOM (confirm on page) |
| SYKE Vesla | none | free | CC BY 4.0 |
| SMHI SHARK | none | free | CC0 |
| SMHI meteorological / oceanographic | none | free | CC BY 4.0 SE |
| FMI open data | none for WFS samples | free | CC BY 4.0 |
| Digitraffic AIS | none (`Digitraffic-User` header requested) | free | CC BY 4.0, **no history** |
| Kpler / MarineTraffic / Spire | commercial contract | **not published; quote required** | proprietary |
| EMSA SafeSeaNet / SAT‑AIS | national-authority requests only | n/a | universities out of scope |
| ICES | none (portal) | free | ICES data policy (not reviewed) |
| Google Earth Engine (legacy route) | Cloud project | free for research/non-commercial (not re-verified) | Earth Engine terms |

---

## 6. Recommended datasets for the new pipeline

| Research need | Primary | Complement / alternative | Why |
|---|---|---|---|
| **Maritime traffic exposure** | EMODnet vessel density monthly, all types and per type, **2021–2024** | HELCOM annual density (independent cross-check); EMSA route density for 2025 **only after the anomaly is explained**; Kpler quote if 2025 or sub-monthly data is essential | only open, monthly, consistent AIS product |
| **Coastal water quality: chl‑a** | CMEMS `…plankton_my_l3-olci-300m_P1D-m_202506` (daily) + `…l4-olci-300m_P1M-m_202506` (monthly) | GlobColour 300 m CHL; CMEMS BGC model chl as context only | multiyear, consistently reprocessed, Baltic-tuned |
| **Turbidity / suspended matter** | CMEMS HR `…tur-spm-chl_nrt_l3-hr-mosaic_P1D-m_202107` (~100 m) | GlobColour 4 km SPM (offshore only); Sentinel‑2 L2A with a proper water mask; KD490 as an optical proxy | only product with SPM and TUR at archipelago scale |
| **In‑situ validation** | SYKE Vesla (TKU, ALA) + SHARK (STO, ALA 2021–23) | CMEMS in‑situ product, ICES and Åland ÅMHM data (once access is confirmed) | independent laboratory and field measurements |
| **Wind, precipitation, air temperature** | FMI (FI/ÅX) + SMHI (SE) station observations | ERA5 / ERA5‑Land gridded reanalysis (not probed here) for gap-free fields | observed, open, multi-station |
| **Currents, sea temperature, salinity** | CMEMS `BALTICSEA_MULTIYEAR_PHY_003_011` daily | analysis/forecast product for sub-daily data from 2022‑12 | continuous 1993–2026 |
| **Waves** | CMEMS `BALTICSEA_MULTIYEAR_WAV_003_015` hourly | FMI and SMHI buoys for validation | continuous 1980–2026 |
| **SST** | CMEMS `SST_BAL_SST_L4_REP_…_010_016` for 2021–2024 + `…_NRT_…_010_007_b` for 2025 | in‑situ sea temperature (SMHI, FMI) | the reprocessed series ends in 2024 |
| **Atmospheric NO₂ / SAR** (existing themes) | Sentinel‑5P (prefer the reprocessed **OFFL** product), Sentinel‑1 GRD via CDSE or GEE | none | not re-verified in this audit; outside the requested provider list |

---

## 7. Unresolved questions and research risks

| # | Risk / question | Impact | Suggested action |
|---|---|---|---|
| R1 | **No open 2025 AIS density** (EMODnet ends 2024‑12; HELCOM ends 2024) | traffic exposure analysis limited to 2021–2024 | decide: restrict exposure to 2021–24, wait for the EMODnet 2025 release (annual updates), or request a Kpler quote |
| R2 | **EMSA route density 2025 drop** (153 → 5 at the Stockholm approach) | could create a false "traffic decline" | ask EMODnet / EMSA; compare annual totals across years before use |
| R3 | **SHARK has no 2024–2025 rows** for Stockholm (and only 120 rows for the Sea of Åland in 2024) | no Swedish in‑situ validation for two years | contact SMHI about delivery status; check the CMEMS in‑situ product and regional programme data (e.g. Svealands kustvattenvårdsförbund; not checked) |
| R4 | **Åland in‑situ data is sparse in SYKE** (39–59 events a year) and has no open portal | weak validation for ALA | request data from ÅMHM / Ålands landskapsregering |
| R5 | **Valid ocean-colour pixels in the archipelagos unknown** | satellite water quality may be unusable in inner archipelagos | Phase 3 pilot: credentialed one-month subset per zone, count valid pixels |
| R6 | **HR ocean-colour data is NRT, not reprocessed** | algorithm or version changes during 2021–2025 may create artificial trends | read the product's quality documentation; check version boundaries; cross-check against SYKE |
| R7 | SST reprocessed product ends 2024; 2025 only from NRT | possible break in the series at the 2024/2025 boundary | compare REP and NRT over their overlap period (2019–2024) before merging |
| R8 | ~1 nmi models don't resolve archipelago channels | model variables are only valid as regional context | state this in methods; prefer observations near the coast |
| R9 | ICES API changed; legacy endpoint returns HTML | cannot automate ICES | treat as optional; likely redundant with SMHI/SYKE |
| R10 | Station record spans ≠ continuous data (SMHI, FMI) | hidden gaps | count actual observations per station-year during ingestion (`T-010` coverage report) |
| R11 | Mixed methods and units in in‑situ data (several determination codes; FNU vs NTU; ‰ vs PSU) | inconsistent validation data | method-aware harmonisation rules in `units.yaml` |
| R12 | Copernicus Marine and CDSE require personal accounts | the pipeline can't run without credentials | create accounts; store credentials only in environment variables (standards R6) |

---

## 8. Final categorisation

**Categories:**
- **Available:** all five years verified for the relevant regions; open.
- **Partially available:** years, regions or quality limited.
- **Restricted:** licence, payment or eligibility barrier.
- **Unverified:** could not be confirmed in this audit.

| Source | Dataset / ID | Category | Evidence | Main reason |
|---|---|---|---|---|
| Copernicus Marine | `OCEANCOLOUR_BAL_BGC_L3_MY_009_133` / `L4_MY_009_134` | **Available** | E1 | 2016–2026 OLCI 300 m; archipelago pixel validity still to test (R5) |
| Copernicus Marine | `BALTICSEA_MULTIYEAR_PHY_003_011` | **Available** | E1 | 1993–2026‑09 |
| Copernicus Marine | `BALTICSEA_MULTIYEAR_WAV_003_015` | **Available** | E1 | 1980–2026‑09 |
| Copernicus Marine | `SST_BAL_SST_L4_NRT_OBSERVATIONS_010_007_b` | **Available** | E1 | 2018–2026 (NRT) |
| Copernicus Marine | `BALTICSEA_MULTIYEAR_BGC_003_012` | **Available** (model) | E1 | context only, not observations |
| Copernicus Marine | `OCEANCOLOUR_GLO_BGC_L3_MY_009_103` (GlobColour) | **Available** | E1 | 4 km SPM too coarse for archipelagos |
| CDSE / EUMETSAT | Sentinel‑3 OLCI `OL_2_WFR` | **Available** | E3 (products) | ~1,030 products a year over the study area |
| CDSE | Sentinel‑2 L2A | **Available** | E3 (products) | 10–20 m |
| FMI | open data WFS (weather, sea level, waves) | **Available** | E2 | values returned for 2021 and 2025 |
| SMHI | meteorological + oceanographic APIs | **Available** | E1 | stations span 2021–2025; continuity to check |
| SYKE | Vesla (Turku / Archipelago Sea) | **Available** | E3 | ~2,000 events a year, 2021–2025 |
| Copernicus Marine | `OCEANCOLOUR_BAL_BGC_HR_L3_NRT_009_202` (CHL / SPM / TUR ~100 m) | **Partially available** | E1 | NRT, not reprocessed (R6) |
| Copernicus Marine | `SST_BAL_SST_L4_REP_OBSERVATIONS_010_016` | **Partially available** | E1 | ends 2024‑12‑31 |
| Copernicus Marine | `BALTICSEA_ANALYSISFORECAST_PHY_003_006` | **Partially available** | E1 | hourly/daily only from 2022‑12 |
| EMODnet HA | Vessel density (`vesseldensity_*`) | **Partially available** | E2 | 2021–2024; **no 2025** |
| EMODnet HA / EMSA | Route density (`routedensity_*`) | **Partially available** | E2 | 2025 present but unexplained drop (R2) |
| HELCOM | AIS shipping density maps | **Partially available** | E1 + HEAD | annual 2006–2024; no 2025 |
| SMHI | SHARK (Stockholm, Sea of Åland) | **Partially available** | E3 | 2021–2023 only (R3) |
| SYKE | Vesla (Åland) | **Partially available** | E3 | sparse (R4) |
| Kpler (incl. MarineTraffic, Spire Maritime) | historical AIS | **Restricted** | D | commercial; price on request |
| EMSA | SafeSeaNet / SAT‑AIS | **Restricted** | D | authorities only; universities out of scope |
| Fintraffic | Digitraffic AIS | **Restricted** (for history) | D | open, but no historical API |
| ICES | oceanographic database | **Unverified** | none | API endpoint changed (R9) |
| Åland ÅMHM / landskapsregering | coastal monitoring | **Unverified** | D | no open portal found (R4) |
| Copernicus Marine | `INSITU_BAL_PHYBGCWAV_DISCRETE_MYNRT_013_032` | **Unverified** | E1 | platforms inside study areas not checked |
| ECMWF / C3S | ERA5 / ERA5‑Land | **Unverified** | none | not probed in this audit (suggested alternative) |
| Sentinel‑5P / Sentinel‑1 (existing themes) | via GEE or CDSE | **Unverified** in this audit | none | outside the requested list; not re-probed |

---

### Reproducibility notes
- **Copernicus Marine:** product and dataset extents were read from the public STAC metadata.
- **EMODnet:** WMS `GetCapabilities` time dimensions, plus `GetFeatureInfo` samples (EPSG:4326, ±0.01° box).
- **SHARK:** `POST https://shark.smhi.se/api/sample/count`, with `tableView=sharkweb_overview` and county/basin filters.
- **SYKE:** OData `$inlinecount` on `Naytteenotto`, `VedenlTulos` (codes `CP`, `TURB`, `SAL`) and `YmpHavainto` (`SDT`). Site coordinates `KoordErLat` / `KoordErLong` are filtered as decimal literals.
- **FMI:** WFS stored queries named in §3.4.
- **SMHI:** `/api/version/latest/parameter/{id}.json` station lists.
- **CDSE:** OData `Products` with `OData.CSC.Intersects` over the study-area polygon (17.5–23.0 E, 58.7–61.0 N).
- **Counts are point-in-time** (2026‑11‑19). Provider archives grow as delayed data is delivered.
