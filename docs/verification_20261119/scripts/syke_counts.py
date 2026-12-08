import requests, itertools, json
from concurrent.futures import ThreadPoolExecutor
B = "https://rajapinnat.ymparisto.fi/api/vesla/2.0/odata/"
Z = {'ALA': (19.0, 59.7, 21.2, 60.6), 'TKU': (21.0, 59.7, 23.0, 60.9)}
def cnt(job):
    z, y, var = job; a, b, c, d = Z[z]
    if var == 'SDT':
        ent, pre, code = 'YmpHavainto', 'Naytteenotto/', "YmpSuure/SuureKoodi eq 'SDT'"
    else:
        ent, pre, code = 'VedenlTulos', 'VedenlNayte/Naytteenotto/', f"Maaritys/SuureKoodi eq '{var}'"
    f = (f"{code} and {pre}Aika ge datetime'{y}-01-01T00:00:00' and {pre}Aika lt datetime'{y+1}-01-01T00:00:00' and "
         f"{pre}Paikka/YmpTyyppi_Id ge 31 and {pre}Paikka/YmpTyyppi_Id le 33 and "
         f"{pre}Paikka/KoordErLong ge {a}M and {pre}Paikka/KoordErLong le {c}M and {pre}Paikka/KoordErLat ge {b}M and {pre}Paikka/KoordErLat le {d}M")
    try:
        r = requests.get(B + ent, params={"$filter": f, "$inlinecount": "allpages", "$top": 0}, headers={"Accept": "application/json"}, timeout=600)
        r.raise_for_status(); return job, int(r.json()["odata.count"])
    except Exception as e:
        return job, f"ERR {str(e)[:80]}"
jobs = list(itertools.product(Z, range(2021, 2026), ['CP', 'TURB', 'SAL', 'SDT']))
res = {}
with ThreadPoolExecutor(6) as ex:
    for job, n in ex.map(cnt, jobs): res['|'.join(map(str, job))] = n
json.dump(res, open('syke/marine_counts.json', 'w'), indent=1)
for z in Z:
    print(z); print('var  ' + ' '.join(str(y) for y in range(2021, 2026)))
    for v in ['CP', 'TURB', 'SAL', 'SDT']: print(v.ljust(5), ' '.join(str(res[f'{z}|{y}|{v}']).rjust(4) for y in range(2021, 2026)))
