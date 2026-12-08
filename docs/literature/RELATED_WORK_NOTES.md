# Related work notes: satellite NO₂, ports and shipping in the Baltic

Compiled 2026-12-06 for the port-vs-city NO₂ paper (Stockholm, Turku, Naantali, Mariehamn;
Sentinel-5P, 2021–2025). Papers 1–4 were read in full text (open access, CC BY). Item 5 is a
GitHub repository, read from its README and `data.json`. Numbers are quoted as printed. This
is a web-search starting point; a Scopus / Web of Science search is still to be done.

---

## 1. Ialongo et al. (2014): closest precedent

Ialongo, I., Hakkarainen, J., Hyttinen, N., Jalkanen, J.-P., Johansson, L., Boersma, K. F.,
Krotkov, N., Tamminen, J. *Characterization of OMI tropospheric NO₂ over the Baltic Sea region.*
Atmos. Chem. Phys. 14, 7795–7805. https://doi.org/10.5194/acp-14-7795-2014

- **Data:** OMI NASA standard product v2.1. Pixel size is 13 × 24 km² at nadir and up to
  28 × 150 km² at the swath edge; only rows 6–24 are used. Summers (1 June–31 August)
  2005–2011, gridded at 0.1°. Pixels are dropped if SZA > 70° or effective cloud fraction > 30%.
- **Method:**
  - Beirle et al. (2011) megacity method. Winds are ECMWF 12 UTC means below 950 hPa at 0.25°.
  - Days are kept if w < 5 m s⁻¹ (the original method used 2), or sorted into four wind
    sectors.
  - Under westerlies, NO₂ is integrated across-wind over 2° of latitude into line densities.
  - The fitted model is M(x) = E · (e ⊗ G) + B, solved by MCMC. Lifetime τ = x₀ / w; emission
    E′ = E / τ.
- **Results:**

  | City | E′ (mol s⁻¹) | τ (h) | EMEP (mol s⁻¹) |
  |---|---|---|---|
  | Helsinki | 1.5 ± 0.6 | 3.0 ± 1.0 | 1.8 ± 0.3 |
  | Saint Petersburg | 5.0 ± 2.0 | 3.0 ± 1.3 | 3.0 ± 0.5 |
  | Stockholm | 2.2 ± 1.1 | 3.5 ± 1.5 | 1.4 ± 0.3 |

  - Helsinki e-folding distance x₀ = 52 ± 9 km, with w = 4.9 ± 0.2 m s⁻¹.
  - Turku is named as a visible feature on the summer map.
  - In the central Baltic shipping lane, OMI and STEAM both show a 2009 drop (financial
    crisis). The NO₂ relative change was about twice the emission change.
- **Limitations:**
  - Signal changes are near the OMI detection limit (±5 × 10¹⁴ molec cm⁻²).
  - Sources are close together and mix.
  - Restricting to weak winds discards about 70% of the data.
  - The Stockholm–Helsinki sea was not analysed to avoid urban influence.
  - Expects TROPOMI to improve the results.
- **Ports:** not separated; cities are treated as single sources.
- **Use for us:**
  - It is the precedent for a decay-with-distance analysis of Stockholm.
  - Wind-sector method to replicate.
  - x₀ ≈ 52 km means a 40–80 km "background" ring may still contain plume.

## 2. Pseftogkas et al. (2021): EMODnet + TROPOMI apportionment

Pseftogkas, A., Koukouli, M.-E., Skoulidou, I., Balis, D., Meleti, C., Stavrakou, T., Falco, L.,
van Geffen, J., Eskes, H., Segers, A., Manders, A. *A New Separation Methodology for the Maritime
Sector Emissions over the Mediterranean and Black Sea Regions.* Atmosphere 12, 1478.
https://doi.org/10.3390/atmos12111478

- **Data:**
  - TROPOMI tropospheric NO₂ for 2019, 0.1° grid, cloud-free (QA > 0.75), open-sea pixels only.
  - CAMS-GLOB-SHIP v2.1 (0.1°).
  - LOTOS-EUROS chemistry-transport model.
  - EMODnet monthly vessel density for 2017–2019 (5 categories).
- **Method:** per pixel, emissions (or NO₂ columns) for vessel type i are the total multiplied
  by vessel-density share: vessel density_i ÷ total vessel density.
- **Results:**
  - Cargo and tanker vessels make up about 80% of Mediterranean ship emissions; fishing 8%,
    passenger 7%, other 5%.
  - Annual maritime NO₂ is 1.26 ± 0.56 (observed) vs 0.98 ± 0.41 × 10¹⁵ molec cm⁻² (modelled).
  - Spatial correlation is 0.93–0.98.
  - Winter cargo correlation is 0.88 and passenger 0.95. Summer correlations are 0.85–0.94;
    the model's summer decrease is larger than observed.
- **Port vs city:** the method works for vessels in open sea. The fishing sector shows high NO₂
  because it is near shore and "directly affected from the outflow of pollution from port
  cities and their harbors". This is the same confounding we face.

## 3. Latsch et al. (2025): detectability of Baltic shipping in TROPOMI

Latsch, M., Richter, A., Burrows, J. P., Bösch, H. *Improved detection of global NO₂ signals from
shipping in Sentinel-5P TROPOMI data.* Atmos. Meas. Tech. 18, 4373–4395.
https://doi.org/10.5194/amt-18-4373-2025

- **Data:** TROPOMI RPRO + OFFL L2, processor versions 2.4.0–2.6.0, 1 May 2018 to 30 April
  2024. Uses tropospheric slant columns (not vertical columns) because the operational air-mass
  factor uses coarse TM5 profiles. Water pixels only.
- **Method:**
  - Data gridded at 0.03°.
  - Iterative high-pass filter: subtract a rolling mean (~1° box), masking values beyond
    ±3 × 10¹³ molec cm⁻²; repeated 10 times.
  - Fourier filter to remove orbit stripes.
  - Optional flags: QA > 0.75, cloud fraction < 0.5, low clouds, wind 0–5 m s⁻¹, sun glint.
  - Qualitative detection only; no emission estimates.
- **Baltic (quoted):** "weaker signals in the North Sea and Baltic Sea are more visible with a
  1° box size". Finer routes need about 0.25°. Finland, Sweden, Åland and ferries are not
  mentioned.
- **Caveats:**
  - Iterative filtering creates NO₂ "saturation" along coastlines.
  - DOAS fit problems arise along coasts and islands.
- **Use for us:**
  - Supports the idea that Mariehamn ferry emissions are near the detection limit.
  - Warns that archipelago and coastal pixels are retrieval-sensitive.

## 4. Fioletov et al. (2025): urban / industrial / background separation

Fioletov, V., McLinden, C. A., Griffin, D., Zhao, X., Eskes, H. *Global seasonal urban,
industrial, and background NO₂ estimated from TROPOMI satellite observations.* Atmos. Chem.
Phys. 25, 575–596. https://doi.org/10.5194/acp-25-575-2025

- **Data:**
  - 261 urban areas, each in a 3° × 4° box.
  - Cities above 1 million people, plus some European capitals of 0.7–1 million.
  - TROPOMI v2.4/2.5 with QA > 0.75, and ERA5 winds (1000/950/900 hPa).
- **Method:** NO₂ is fitted as three components:
  - urban plumes, with emissions proportional to GPW population on a 0.2° grid,
    each modelled as an exponentially modified Gaussian;
  - industrial point sources above 0.5 kt NOx yr⁻¹;
  - an elevation-dependent background.
  - Day-of-week indicator terms are included.
- **Key result:** "Urban emissions on Sundays (or Fridays for some countries) are typically
  20 %–50 % less than workday emissions for all regions except China." Background NO₂ shows
  a smaller weekday/weekend difference, which the authors read as a longer lifetime.
- **Ports and shipping:** not treated.
- **Use for us:** the weekday/weekend contrast is a tool for attribution. City traffic drops
  on Sundays while ferries keep sailing, which motivates the daily extraction in
  `data/runs/hubs_2021_2025_20261206/`.

## 5. Cunha (2026): eu-ports-no2 (software / dataset; not peer-reviewed)

Cunha, D. R. (2026). *Seen from space: NO₂ over Europe's ports, Sentinel-5P 2024* [Software and
dataset]. https://github.com/darlianecunha/eu-ports-no2. Licence CC BY 4.0.

- **Data:** S5P-PAL L3 annual mean for 2024 (~0.022°).
- **Method:** port is a ±0.15° box; background is a 0.6–1.2° ring (~60–120 km).
  Enhancement = port ÷ background − 1.
- **Coverage:** 15 ports and 2 shipping lanes, labelled urban, clean or lane. The only Baltic
  port is Gdańsk, at +45.0%. Examples range from Piraeus +232% to Genova −4.6%.
- **Caveat (quoted):** "NO₂ has many sources; metropolitan enhancements must not be read as
  ship-only."
- **Use for us:** a nearly identical ratio design, and a reason to also test a 60–120 km
  background ring.

---

## Context sources (abstract-level only, not yet read in full)

- **Port measurements in Baltic harbour cities:**
  - Urban exposure to NOx from local shipping in three Baltic harbour cities: up to 60% of
    NO₂ near ports. [ResearchGate 331134272](https://www.researchgate.net/publication/331134272)
  - Vessel departures and air pollution in Helsinki port, 2016–2021.
    [ResearchGate 370241046](https://www.researchgate.net/publication/370241046)
  - Pirjola et al., mobile ship-emission measurements in Helsinki and Turku harbours (AMT
    Discussions 2013). https://amt.copernicus.org/preprints/6/7149/2013/
- **Ship emission inventory:** HELCOM, *Emissions from Baltic Sea Shipping in 2024* (STEAM v5.1).
  https://helcom.fi/wp-content/uploads/2025/11/Emissions-from-Baltic-Sea-Shipping-in-2024-BSEFS.pdf
- **Single-ship plume detection:**
  - Georgoulias et al. (2020), ERL. https://edepot.wur.nl/541071
  - Kurchaba et al., arXiv 2203.06993 and 2302.12744.
- **Ferry effects on water and sediment:**
  - Långnäs (Åland) ferry turbidity study (Hydrobiologia, 2001).
    https://research.abo.fi/en/publications/effects-of-ship-traffic-on-archipelago-waters-off-the-l%25C3%25A5ngn%25C3%25A4s-har
  - EGU26-14010, ferry sediment disturbance on the Turku–Stockholm lane.
- **Prior publication:** the author's MSc thesis (Åland UAS) is public on Theseus. Disclose it
  in the cover letter and check journal policy.

## Implications recorded for the analysis plan

1. Test background rings of 40–80 km and 60–120 km; a 40–80 km ring may lie inside the plume
   (x₀ ≈ 52 km in OMI).
2. Run a weekday/weekend (Sunday) contrast per hub to separate city from port.
3. Use Sentinel-5P QA > 0.75 consistently and compare NRTI with OFFL. **Checked 2026-12-06:**
   the GEE catalog pages for COPERNICUS/S5P/NRTI/L3_NO2 and OFFL/L3_NO2 state that "The source
   data is filtered to remove pixels with QA values less than … 75% for the
   tropospheric_NO2_column_number_density band". L3 is gridded with harpconvert `bin_spatial`
   (1113.2 m pixels), one grid per orbit. Our pipeline therefore already matches the QA > 0.75
   convention of papers 2–4. The pages say NRTI assets "cover a smaller area than the OFFL
   assets, but appear more quickly"; the daily extraction records both.
4. Use wind sectors (upwind vs downwind) following Ialongo et al.
