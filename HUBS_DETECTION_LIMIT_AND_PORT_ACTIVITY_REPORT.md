# Detection limit for a ferry NO₂ signal, and port activity vs the Sunday drop

Run `data/runs/hubs_2021_2025_20261206/` · 2026-12-07. Only new files were added.

New scripts in `scripts/hubs_2021_2025/`:

| Script | Purpose |
|---|---|
| `detection_limit.py` | Smallest detectable source at Mariehamn |
| `fetch_port_calls.py` | Download 2021–2025 port calls |
| `port_activity.py` | Weekly cycle of port activity, and its effect on the Sunday NO₂ drop |

Outputs are in `analysis/detection_limit/` and `analysis/port_activity/`. Input data is in `aux/edgar/`, `aux/port_calls/` and
`raw/digitraffic_port_calls/`.

## Summary

1. **The Mariehamn null result is what the inventory predicts.**
   - EDGAR puts 0.93 kt/yr of NOx within 15 km of Mariehamn, 92% of it from shipping.
   - Using the signal-per-emission measured at the three cities, that should produce about **0.7–1.2 µmol m⁻²**.
   - The realistic detection threshold at Mariehamn is about **1.8 µmol m⁻²**, or about **1.3–2.2 kt NOx/yr**.

   So the paper can say that a ferry hub of Mariehamn's size is below what TROPOMI can detect with this design, and that any
   source more than about 2× the inventory would have been seen. It should not say that ferries don't emit.
2. **Historical AIS ship tracks aren't openly available, but port calls are.** Fintraffic's Digitraffic service provides every
   port call at Finnish ports since 2021, with vessel type and actual arrival and departure times (CC BY 4.0, no key needed).
3. **Ferries run the same on Sundays; cargo doesn't.**
   - Sunday ferry arrivals are 98–102% of workdays at Turku, Naantali, Mariehamn and Långnäs.
   - Cargo arrivals fall by 43% (Turku) and 50% (Naantali) on Sundays.
4. **Port activity doesn't explain the Sunday NO₂ drop.**
   - Adding each day's ferry and cargo vessel-hours at berth (06–14 local, before the overpass) barely changes the Sunday
     coefficient: Turku −1.89 → −1.81 µmol m⁻², Naantali −1.80 → −1.88.
   - Cargo hours have no detectable effect on NO₂ (p = 0.33–0.62).
   - So the weekly cycle at the Finnish hubs comes mainly from land-based working-week sources: road traffic, port trucking,
     industry.
5. **Ships are a real share of the near-hub inventory at the cities** (EDGAR): Stockholm 39%, Turku 21%, Naantali 26%.
   Since ferries are constant across the week, their share of the city signal sits in the Sunday remainder. "City-dominated"
   is the right wording; "no ship contribution" is not.

---

## 1. Data availability check

| Source | What it offers | Access | Usable here |
|---|---|---|---|
| **Fintraffic Digitraffic port calls** (`meri.digitraffic.fi/api/port-call/v1/port-calls`) | Every port call at Finnish ports from Portnet: vessel type, IMO, actual arrival and departure at berth, passengers. History back to at least 2021. | Open, CC BY 4.0, no key (asks for a `Digitraffic-User` header) | **Yes, downloaded** |
| Digitraffic AIS positions (`/api/ais/v1/locations`) | Each vessel's *latest* position only; the `from` parameter doesn't return past tracks | Open | No: no historical tracks |
| HELCOM AIS (all Baltic AIS since 2005) | Raw historical AIS | By request under the HELCOM AIS agreement, reviewed by the Secretariat; terms and fees not published | Possible, but needs an application |
| Commercial AIS (MarineTraffic, Spire, VesselFinder) | Historical tracks and port calls | Paid | Not used (would need payment) |
| Stockholm port calls | Swedish ports aren't in Portnet | No equivalent open API found | **No.** The Stockholm ferry assumption is unverified with data |

## 2. Detection limit (`analysis/detection_limit/`)

### Emissions within 15 km of each hub (EDGAR v8.1, NOx, 2022, kt/yr)

| Hub | Total | Shipping | Road | Power | Buildings | Industry |
|---|---|---|---|---|---|---|
| Stockholm | 5.95 | 2.32 (39%) | 1.11 | 1.24 | 0.72 | 0.36 |
| Turku | 3.29 | 0.69 (21%) | 0.70 | 1.01 | 0.34 | 0.43 |
| Naantali | 2.66 | 0.69 (26%) | 0.35 | 1.01 | 0.23 | 0.29 |
| Mariehamn | 0.93 | **0.85 (92%)** | 0.00 | 0.00 | 0.03 | 0.03 |

Turku and Naantali are 11 km apart, so their 15 km circles share some sources, such as the power plant.

### Signal per emission at the cities, and what Mariehamn should show

| Signal (Apr–Sep) | City values (µmol m⁻²) | µmol m⁻² per kt/yr | Expected at Mariehamn | Observed at Mariehamn |
|---|---|---|---|---|
| Workday enhancement (≤ 15 km minus 60–120 km ring) | 5.7 / 3.2 / 2.1 | 0.81–0.97 | 0.75–0.90 | −1.13 |
| Downwind minus upwind (sector-matched) | 4.7 / 3.6 / 3.5 | 0.79–1.31 | 0.73–1.22 | −0.80 |

The three cities give a consistent signal per emission, which supports a roughly linear scaling.

### Detection threshold at Mariehamn

| Threshold | µmol m⁻² | NOx detection limit (kt/yr) |
|---|---|---|
| Statistical only, workday enhancement (80% power, 2.8 × bootstrap SE) | 0.46 | 0.47–0.57 |
| Statistical only, wind test | 0.63 | 0.48–0.80 |
| **Realistic, wind test:** spread at 86 no-source background points (95th percentile minus median) | **1.76** | **1.35–2.24** |

**Why the realistic threshold is the right one**
- The statistical thresholds assume the only noise is day-to-day sampling.
- In practice, a location with no source still shows a non-zero value of the same statistic, because of geography and the
  sea/land retrieval. The no-source background points show this.
- The workday-enhancement level at Mariehamn is also pushed negative by geography: the near-hub cells are half sea. So only
  the sector-matched wind test can be used for a detection limit.

**Interpretation**
- The expected Mariehamn signal (0.7–1.2 µmol m⁻²) is below the realistic threshold (1.8). Not detecting it is the expected
  outcome.
- Any NOx source above about 2 kt/yr within 15 km of Mariehamn would very likely have been detected. That's about twice
  EDGAR's estimate.
- The observed −0.8 µmol m⁻² is typical of the open-sea background points north of Åland (−0.5 to −1.7).

**Limits**
- EDGAR is for 2022 only and uses its own spatial proxies (shipping on lanes, ports as points).
- Shipping emissions are spread along lanes, not concentrated like a city, so the city-based scaling is approximate.
- The detection limit refers to the 15 km zone and the Apr–Sep season.

## 3. Port activity (`analysis/port_activity/`)

**Data:** 44,974 port-area records, 2021–2025, for Turku (FITKU), Naantali (FINLI), Mariehamn (FIMHQ) and Långnäs (FILAN).
0.6% have a missing or invalid departure time and were given a 2-hour stay. One record carries an impossible arrival year
(year 7) and falls outside the analysis window.

### Sunday ÷ workday, holidays excluded, week-block 95% CI

| Port | Ferry arrivals | Cargo arrivals | Cargo vessel-hours at berth, 06–14 local |
|---|---|---|---|
| Turku | **1.02** [1.01, 1.04] | **0.57** [0.47, 0.69] | **0.56** [0.47, 0.66] |
| Naantali | **0.98** [0.96, 1.00] | **0.50** [0.43, 0.56] | 0.88 [0.78, 0.99] |
| Mariehamn | **1.02** [1.00, 1.04] | 0.76 [0.49, 1.09] (0.15/day) | 1.17 (rare) |
| Långnäs | **0.99** [0.98, 1.01] | ~0 (Mon and Sun) | 0.99 |

**Daily means on workdays**
- Turku: 3.3 ferry arrivals and 0.8 cargo arrivals.
- Naantali: 2.0 of each.
- Mariehamn: 8.4 ferry arrivals.
- Långnäs: 7.2 ferry arrivals.

Mariehamn's ferries spend more time at berth on Sunday mornings (1.8×), yet its NO₂ shows no Sunday response.

### Does port activity explain the Sunday NO₂ drop?

**Model:** daily hub enhancement on day type, month and year fixed effects and wind speed, with HAC SEs, then adding the port's
ferry and cargo vessel-hours at berth (06–14 local).

| Hub (port) | Season | Sunday change, day type only | + port activity | Cargo hours coefficient (p) | Ferry hours coefficient (p) |
|---|---|---|---|---|---|
| Turku (FITKU) | Apr–Sep | −1.89 (p = 0.004) | **−1.81 (p = 0.011)** | −0.02 (0.53) | +0.18 (0.03) |
| Turku | All year | −2.83 (p = 0.0002) | −2.55 (p = 0.001) | +0.05 (0.33) | +0.15 (0.20) |
| Naantali (FINLI) | Apr–Sep | −1.80 (p = 0.002) | **−1.88 (p = 0.002)** | +0.01 (0.62) | −0.18 (0.12) |
| Naantali | All year | −2.35 (p = 0.0001) | −2.41 (p = 0.0001) | +0.03 (0.38) | −0.24 (0.08) |
| Mariehamn (FIMHQ) | Apr–Sep | +0.34 (p = 0.35) | +0.32 (p = 0.38) | +0.05 (0.18) | +0.01 (0.92) |

**Interpretation**
- Cargo activity halves on Sundays, but adding it leaves the Sunday NO₂ drop almost unchanged, and cargo hours themselves don't
  predict NO₂.
- The weekly NO₂ cycle at Turku and Naantali therefore isn't driven by ships at berth. The remaining candidates are road
  traffic (including port trucking, which port calls don't measure) and industry.
- Turku's ferry hours have a small positive coefficient in summer (+0.18 µmol m⁻² per vessel-hour, p = 0.03). This could hint
  at a ferry contribution, but it isn't robust across seasons and would be one of many tests.

**Limits**
- Hours at berth are a proxy for at-berth emissions. Manoeuvring, approach and port trucking aren't measured.
- Stockholm has no equivalent open data.

## 4. What this adds to the paper

- **Detection limit:** state Mariehamn's null as "below a detection limit of about 1.5–2 kt NOx/yr within 15 km, which is
  about twice the EDGAR inventory". This turns the null into a quantitative result.
- **Ferry assumption:** verified with port-call data for the three Finnish hubs.
- **Cargo concern:** answered directly. Cargo does follow a weekly cycle, but it doesn't account for the Sunday NO₂ drop.
- **Wording:** "city-dominated, with ships a minority of the inventory whose signal is below detection", not "no shipping
  contribution".
- **Limits to state:** Stockholm's ferry schedule and port activity are unverified with data, and port trucking is unmeasured.

## Data and licences

- EDGAR v8.1 air pollutants (JRC, European Commission), NOx 2022 sector gridmaps.
  - Licence: CC BY 4.0, "Reuse is allowed provided appropriate credit is given and any changes are indicated."
  - Cite via https://edgar.jrc.ec.europa.eu/dataset_ap81. Only a study-area clip is stored.
- Fintraffic Digitraffic marine port calls (Portnet), CC BY 4.0. Raw responses are stored unmodified.

## Reproduce

```bash
R=data/runs/hubs_2021_2025_20261206
.venv/bin/python scripts/hubs_2021_2025/fetch_port_calls.py --run-dir $R     # ~10 min, network
.venv/bin/python scripts/hubs_2021_2025/port_activity.py --run-dir $R
.venv/bin/python scripts/hubs_2021_2025/fetch_edgar_nox.py --run-dir $R --download-dir /tmp/edgar   # ~35 MB download, clip only stored
.venv/bin/python scripts/hubs_2021_2025/detection_limit.py --run-dir $R
```

`fetch_edgar_nox.py` reproduces the stored EDGAR clip byte for byte.
