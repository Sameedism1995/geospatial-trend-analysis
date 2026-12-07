import json, glob, pandas as pd, numpy as np
P = pd.read_csv('gee/pilot_points.csv')
rows, meta = [], []
for f in glob.glob('gee/pilot_m/*.json'):
    d = json.load(open(f)); meta.append(dict(zone=d['zone'], year=d['year'], month=d['month'], n_scenes=d['n_scenes'], n_days=d['n_days']))
    for r in d['rows']: rows.append(dict(r, zone=d['zone'], year=d['year'], month=d['month']))
x = pd.DataFrame(rows).merge(P[['pid', 'kind', 'stratum', 'dist_coast_m']], on='pid')
M = pd.DataFrame(meta)
x['grp'] = np.where(x.kind == 'random', x.stratum, 'in-situ stations')
x.to_csv('gee/pilot_point_months.csv', index=False)
order = ['0-100m', '100-300m', '300-1000m', '1000-5000m', '5000-infm', 'in-situ stations']
# 1 clear-water days per point-year by distance stratum
a = x.groupby(['zone', 'grp', 'pid', 'year'])[['obs', 'water', 'cloud', 'ice', 'landlike', 'other']].sum().reset_index()
t1 = a.groupby(['zone', 'grp']).agg(clear_days_median=('water', 'median'), clear_days_p10=('water', lambda s: s.quantile(.1)),
                                    obs_days=('obs', 'median'), cloud_pct=('cloud', 'sum'), obs_sum=('obs', 'sum'), land_pct=('landlike', 'sum'), ice_pct=('ice', 'sum'))
for c in ['cloud_pct', 'land_pct', 'ice_pct']: t1[c] = (100 * t1[c] / t1.obs_sum).round(1)
t1 = t1.drop(columns='obs_sum').reindex(order, level=1)
# 2 per year (all random points + stations)
t2 = a.groupby(['zone', 'grp', 'year']).water.median().unstack('year').reindex(order, level=1)
# 3 seasonal: median clear days per point-month, by month (offshore >1 km random points and stations)
s = x[x.grp.isin(['1000-5000m', '5000-infm'])]
t3 = s.groupby(['zone', 'month']).water.median().unstack('month')
t3b = x[x.grp == 'in-situ stations'].groupby(['zone', 'month']).water.mean().round(1).unstack('month')
# share of point-months with >=1 clear observation
x['has'] = x.water > 0
t4 = x[x.grp.isin(['1000-5000m', '5000-infm', 'in-situ stations'])].groupby(['zone', 'month']).has.mean().mul(100).round(0).unstack('month')
pd.set_option('display.width', 250)
print('scenes/days per zone-year'); print(M.groupby(['zone', 'year'])[['n_scenes', 'n_days']].sum().unstack('year'))
print('\nT1 per point-year: clear-water days (median, p10), observed days, % of observed days cloud/landlike/ice'); print(t1)
print('\nT2 median clear-water days per point by year'); print(t2)
print('\nT3 median clear-water days per point-month, offshore (>1 km) random points'); print(t3)
print('\nT3b mean clear-water days per station-month'); print(t3b)
print('\nT4 % of point-months with >=1 clear-water observation (offshore + stations)'); print(t4)
for n, t in [('t1', t1), ('t2', t2), ('t3', t3), ('t3b', t3b), ('t4', t4)]: t.to_csv(f'gee/pilot_{n}.csv')
