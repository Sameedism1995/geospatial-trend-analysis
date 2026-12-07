"""Download 2021-2025 port calls for the Finnish hubs from Fintraffic Digitraffic (open data, CC BY 4.0).

API: https://meri.digitraffic.fi/api/port-call/v1/port-calls (Portnet data, no key; a
Digitraffic-User header is requested). Queried per port and month by actual time of arrival
(ataFrom/ataTo); a month is split into halves if the API's 1,000-item cap is hit.
Ports: FITKU Turku, FINLI Naantali, FIMHQ Mariehamn, FILAN Långnäs (Åland ferry port, 25 km E of
Mariehamn). Stockholm is Swedish and not in Portnet.

Raw responses: <run-dir>/raw/digitraffic_port_calls/<locode>/<YYYY-MM>[_a|_b].json (resumable)
Flat table:    <run-dir>/aux/port_calls/port_calls_2021_2025.parquet, one row per port call x port area,
               with ata/atd (UTC), vessel type, IMO, passengers, berth.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import requests

URL = "https://meri.digitraffic.fi/api/port-call/v1/port-calls"
HEADERS = {"Digitraffic-User": "geospatial-trend-analysis/research", "Accept-Encoding": "gzip"}
PORTS = {"FITKU": "Turku", "FINLI": "Naantali", "FIMHQ": "Mariehamn", "FILAN": "Langnas"}


def get(params, tries=5):
    for k in range(tries):
        try:
            r = requests.get(URL, params=params, headers=HEADERS, timeout=120)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(5 * (k + 1))
                continue
            return {"error": r.status_code, "text": r.text[:500]}
        except requests.RequestException:
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"failed {params}")


def fetch(raw: Path, locode: str, t0: pd.Timestamp, t1: pd.Timestamp, tag: str):
    f = raw / locode / f"{tag}.json"
    if f.exists():
        return
    d = get({"locode": locode, "ataFrom": t0.strftime("%Y-%m-%dT%H:%M:%SZ"), "ataTo": t1.strftime("%Y-%m-%dT%H:%M:%SZ")})
    if "error" in d or len(d.get("portCalls", [])) >= 1000:
        mid = t0 + (t1 - t0) / 2
        fetch(raw, locode, t0, mid, tag + "_a")
        fetch(raw, locode, mid, t1, tag + "_b")
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(d))
    time.sleep(0.3)


def flatten(raw: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(raw.rglob("*.json")):
        for pc in json.loads(f.read_text()).get("portCalls", []):
            imo = pc.get("imoInformation") or []
            pax = {i.get("imoGeneralDeclaration"): i.get("numberOfPassangers") for i in imo}
            for pa in pc.get("portAreaDetails") or [{}]:
                rows.append({"portCallId": pc["portCallId"], "locode": pc["portToVisit"], "vesselName": pc.get("vesselName"),
                             "imo": pc.get("imoLloyds"), "mmsi": pc.get("mmsi"), "vesselTypeCode": pc.get("vesselTypeCode"),
                             "prevPort": pc.get("prevPort"), "nextPort": pc.get("nextPort"),
                             "pax_arrival": pax.get("Arrival"), "pax_departure": pax.get("Departure"),
                             "portArea": pa.get("portAreaCode"), "berth": pa.get("berthName"),
                             "ata": pa.get("ata"), "atd": pa.get("atd")})
    df = pd.DataFrame(rows).drop_duplicates(["portCallId", "portArea", "berth", "ata"])
    for c in ("ata", "atd"):
        df[c] = pd.to_datetime(df[c], utc=True, errors="coerce")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    a = ap.parse_args()
    raw = a.run_dir / "raw" / "digitraffic_port_calls"
    for locode in PORTS:
        for m in pd.date_range("2021-01-01", "2025-12-01", freq="MS", tz="UTC"):
            fetch(raw, locode, m, m + pd.offsets.MonthBegin(1), m.strftime("%Y-%m"))
        print("done", locode, flush=True)
    df = flatten(raw)
    out = a.run_dir / "aux" / "port_calls"
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "port_calls_2021_2025.parquet", index=False)
    print(df.groupby(["locode", "vesselTypeCode"]).size().unstack(fill_value=0).to_string())
    print("rows", len(df), "ata range", df.ata.min(), df.ata.max())


if __name__ == "__main__":
    main()
