import pandas as pd, numpy as np
from spatial_lib import classify
out = []
for name in ['counties', 'basins']:
    d = pd.read_csv(f'shark/stations_{name}_2021_2025.tsv', sep='\t', dtype=str)
    d['filter'] = name; out.append(d)
d = pd.concat(out); print('rows', len(d), 'cols', list(d.columns))
d['lat'] = d.sample_latitude_dd.astype(float); d['lon'] = d.sample_longitude_dd.astype(float)
d['year'] = d.visit_date.str[:4].astype(int)
vis = d.drop_duplicates(['filter', 'station_name', 'visit_date', 'lat', 'lon']).copy()
vis = pd.concat([vis.reset_index(drop=True), classify(vis.lon, vis.lat).drop(columns=['lon', 'lat'])], axis=1)
vis.to_csv('shark/visit_classification.csv', index=False)
print('\nvisits per filter/year'); print(pd.crosstab([vis['filter']], vis.year))
print('\nmask class by filter'); print(pd.crosstab(vis['filter'], vis.mask_class))
for name, z in [('counties', 'STO'), ('basins', 'ALA')]:
    v = vis[vis['filter'] == name]
    t = pd.DataFrame({'visits': v.groupby('year').size(), 'in_box': v[v[f'in_box_{z}']].groupby('year').size(),
                      'in_polygon': v[v[f'in_poly_{z}']].groupby('year').size(),
                      'stations_in_polygon': v[v[f'in_poly_{z}']].groupby('year').station_name.nunique()}).fillna(0).astype(int)
    print(f'\n{name} -> zone {z}'); print(t)
    ob = v[~v[f'in_box_{z}']]
    print('  outside box, lon/lat range:', ob.lon.min(), ob.lon.max(), ob.lat.min(), ob.lat.max(), 'n', len(ob))
    print('  in other zones:', {k: int(ob[f'in_poly_{k}'].sum()) for k in ['STO', 'ALA', 'TKU']})
bad = vis[vis.mask_class.isin(['land', 'other_water', 'outside_mask'])]
print('\nvisits on land/other water:', len(bad)); print(bad.groupby(['station_name', 'mask_class']).agg(n=('year', 'size'), lon=('lon', 'first'), lat=('lat', 'first'), d=('dist_to_sea_m', 'max')).sort_values('n', ascending=False).head(20).to_string())
s = vis[vis.in_poly_STO & (vis['filter'] == 'counties')]
print('\nSTO polygon visits: dist to coast quantiles', s.dist_to_coast_m.quantile([.1, .25, .5, .75, .9]).round().to_dict())
pc = d[d['filter'] == 'counties']; pc = pc.merge(vis[['filter', 'station_name', 'visit_date', 'in_poly_STO']].drop_duplicates(['station_name','visit_date']), on=['filter', 'station_name', 'visit_date'])
key = pc[pc.in_poly_STO & pc.parameter.isin(['Chlorophyll-a bottle', 'Secchi depth', 'Turbidity', 'Salinity CTD', 'Salinity bottle', 'Chlorophyll-a'])]
print('\nSTO polygon station-visits with parameter, per year'); print(pd.crosstab(key.parameter, key.year.astype(int) if 'year' in key else key.visit_date.str[:4]))
