import numpy as np, pandas as pd
from spatial_lib import ZONES, INV, T, sea, d_land
rng = np.random.default_rng(42); rows = []
bins = [(0, 100), (100, 300), (300, 1000), (1000, 5000), (5000, 1e9)]
for z in ['STO', 'ALA', 'TKU']:
    a, b, c, d = ZONES[z]
    c0, r1 = INV * (a, b); c1, r0 = INV * (c, d)
    r0, r1, c0, c1 = int(round(r0)), int(round(r1)), int(round(c0)), int(round(c1))
    for lo, hi in bins:
        rr, cc = np.where(sea[r0:r1, c0:c1] & (d_land[r0:r1, c0:c1] > lo) & (d_land[r0:r1, c0:c1] <= hi))
        k = rng.choice(len(rr), 50, replace=False)
        for i in k:
            lon, lat = T * (cc[i] + c0 + .5, rr[i] + r0 + .5)
            rows.append(dict(zone=z, kind='random', stratum=f'{lo}-{int(hi) if hi < 1e8 else "inf"}m', lon=round(lon, 5), lat=round(lat, 5), dist_coast_m=round(float(d_land[rr[i]+r0, cc[i]+c0]))))
sy = pd.read_csv('syke/site_classification.csv')
for z in ['ALA', 'TKU']:
    s = sy[sy[f'in_poly_{z}'] & sy.marine_by_type]
    rows += [dict(zone=z, kind='insitu_SYKE', stratum='station', lon=r.lon, lat=r.lat, dist_coast_m=r.dist_to_coast_m, station=str(r.Paikka_Id)) for r in s.itertuples()]
sh = pd.read_csv('shark/visit_classification.csv'); sh = sh[(sh['filter'] == 'counties') & sh.in_poly_STO].drop_duplicates('station_name')
rows += [dict(zone='STO', kind='insitu_SHARK', stratum='station', lon=r.lon, lat=r.lat, dist_coast_m=r.dist_to_coast_m, station=r.station_name) for r in sh.itertuples()]
p = pd.DataFrame(rows); p['pid'] = range(len(p)); p.to_csv('gee/pilot_points.csv', index=False)
print(p.groupby(['zone', 'kind']).size())
