import requests, json, pathlib, sys
B = "https://rajapinnat.ymparisto.fi/api/vesla/2.0/odata/"
out = pathlib.Path('syke'); out.mkdir(exist_ok=True)
def page(entity, params):
    rows, skip = [], 0
    while True:
        p = dict(params, **{"$skip": skip, "$top": 1000, }, **{})
        r = requests.get(B + entity, params=p, timeout=300, headers={"Accept": "application/json"}); r.raise_for_status()
        v = r.json().get("value", r.json().get("d", {}).get("results", []) if isinstance(r.json().get("d"), dict) else r.json().get("d", []))
        rows += v
        if not v: return rows
        skip += len(v)
# events 2021-2025 at sites within the broad ALA+TKU box (+buffer)
flt = ("Aika ge datetime'2021-01-01T00:00:00' and Aika lt datetime'2026-01-01T00:00:00' and "
       "Paikka/KoordErLong ge 18.5M and Paikka/KoordErLong le 23.3M and Paikka/KoordErLat ge 59.4M and Paikka/KoordErLat le 61.1M")
ev = page("Naytteenotto", {"$filter": flt, "$select": "Naytteenotto_Id,Paikka_Id,Aika,KoordErLat,KoordErLong"})
json.dump(ev, open(out/"events.json","w"), default=str); print("events", len(ev), flush=True)
ids = sorted({e["Paikka_Id"] for e in ev})
sites = []
for k in range(0, len(ids), 15):
    f = " or ".join(f"Paikka_Id eq {i}" for i in ids[k:k+15])
    sites += page("Paikka", {"$filter": f, "$select": "Paikka_Id,Nimi,KoordErLat,KoordErLong,YmpTyyppi_Id,AsemaTyyppi_Id"})
json.dump(sites, open(out/"sites.json","w"), default=str); print("sites", len(sites), flush=True)
for ent in ["YmpTyyppi", "AsemaTyyppi"]:
    try:
        json.dump(page(ent, {}), open(out/f"{ent}.json","w"), default=str); print(ent, "ok")
    except Exception as e: print(ent, "fail", e)
