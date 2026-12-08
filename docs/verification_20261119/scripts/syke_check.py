import json, pandas as pd, numpy as np
from spatial_lib import classify
ev = pd.DataFrame(json.load(open('syke/events.json')))
st = pd.DataFrame(json.load(open('syke/sites.json')))
st['lat'] = st.KoordErLat.astype(float); st['lon'] = st.KoordErLong.astype(float)
types = {x['YmpTyyppi_Id']: x['NimiEng'] for x in json.load(open('syke/YmpTyyppi.json'))}
st['site_type'] = st.YmpTyyppi_Id.map(types)
st['marine_by_type'] = st.YmpTyyppi_Id.isin([31, 32, 33])
st = pd.concat([st.reset_index(drop=True), classify(st.lon, st.lat).drop(columns=['lon', 'lat'])], axis=1)
ev['year'] = ev.Aika.str[:4].astype(int)
ev['ev_has_own_coords'] = ev.KoordErLat.notna()
e = ev.merge(st, on='Paikka_Id', how='left', suffixes=('_ev', ''))
st.to_csv('syke/site_classification.csv', index=False); e.to_csv('syke/event_classification.csv', index=False)
print('events', len(e), 'with own event coords', int(e.ev_has_own_coords.sum()))
print('\nSites: SYKE type vs mask class'); print(pd.crosstab(st.site_type, st.mask_class, margins=True))
for z in ['STO', 'ALA', 'TKU']:
    b = e[e[f'in_box_{z}']]
    t = pd.DataFrame({'box_events': b.groupby('year').size(),
                      'marine_type_events': b[b.marine_by_type].groupby('year').size(),
                      'in_polygon_events': b[b[f'in_poly_{z}']].groupby('year').size(),
                      'marine_and_in_polygon': b[b.marine_by_type & b[f'in_poly_{z}']].groupby('year').size(),
                      'polygon_sites': b[b[f'in_poly_{z}'] & b.marine_by_type].groupby('year').Paikka_Id.nunique()}).fillna(0).astype(int)
    print(f'\n{z}'); print(t)
m = st[st.marine_by_type]
print('\nMarine-typed sites by mask class:'); print(m.mask_class.value_counts())
print(m[m.mask_class.isin(['land', 'other_water'])][['Paikka_Id', 'Nimi', 'site_type', 'lon', 'lat', 'dist_to_sea_m', 'mask_class']].sort_values('dist_to_sea_m').to_string())
nm = st[~st.marine_by_type & (st.mask_class == 'sea')]
print('\nNon-marine-typed sites located on connected sea:', len(nm)); print(nm[['Nimi', 'site_type', 'lon', 'lat']].head(15).to_string())
print('\nDistance to coast (m) of marine sites on sea, quantiles:', m[m.mask_class == 'sea'].dist_to_coast_m.quantile([.1, .25, .5, .75, .9]).round(0).to_dict())
