import sys, time, requests, pathlib
from concurrent.futures import ThreadPoolExecutor
URL = "https://shark.smhi.se/api/sample/download"
empty = dict(bounds=[], months=[], parameters=[], checkStatus="", qualityFlags=[], deliverers=[], orderers=[], projects=[], datasets=[],
             minSamplingDepth="", maxSamplingDepth="", redListedCategory=[], taxonName=[], stationName=[], vattenDistrikt=[], seaBasins=[],
             counties=[], municipalities=[], waterCategories=[], typOmraden=[], helcomOspar=[], seaAreas=[])
params = dict(tableView="report_sampling_per_station", delimiters="point-tab", lineEnd="win", encoding="utf_8", headerLang="internal_key", hideEmptyColumns=False)
jobs = {"counties": dict(counties=["Stockholm", "Uppsala", "Södermanland"]),
        "basins": dict(seaBasins=["4 - Ålands hav", "5 - Skärgårdshavet"])}
def run(name):
    f = pathlib.Path(f"shark/stations_{name}_2021_2025.tsv")
    q = dict(empty, fromYear=2021, toYear=2025, dataTypes=["Physical and Chemical", "Chlorophyll"], **jobs[name])
    t = time.time()
    try:
        r = requests.post(URL, json=dict(params=params, query=q), headers={"accept": "application/json"}, timeout=3000)
        f.write_bytes(r.content); return f"{name} {r.status_code} {len(r.content)} {round(time.time()-t)}s"
    except Exception as e:
        return f"{name} FAILED after {round(time.time()-t)}s: {type(e).__name__}"
with ThreadPoolExecutor(2) as ex:
    for m in ex.map(run, jobs): print(m, flush=True)
