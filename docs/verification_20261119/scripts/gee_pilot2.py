import ee, pandas as pd, json, pathlib, itertools, time, sys
from concurrent.futures import ThreadPoolExecutor
ee.Initialize(project='clawd-bot-485923')
P = pd.read_csv('gee/pilot_points.csv'); out = pathlib.Path('gee/pilot_m'); out.mkdir(exist_ok=True)
RECT = {'STO': (17.6, 58.7, 19.6, 59.9), 'ALA': (19.0, 59.7, 21.2, 60.6), 'TKU': (21.0, 59.7, 23.0, 60.9)}
MET = {'water': [6], 'cloud': [3, 8, 9, 10], 'ice': [11], 'landlike': [4, 5], 'other': [1, 2, 7]}
FC = {z: ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {'pid': int(r.pid)}) for r in P[P.zone == z].itertuples()]) for z in RECT}
def job(zym):
    z, y, m = zym; f = out / f'{z}_{y}_{m:02d}.json'
    if f.exists(): return None
    start = ee.Date.fromYMD(y, m, 1)
    col = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(FC[z].geometry())
           .filterDate(start, start.advance(1, 'month')).select('SCL')
           .map(lambda im: im.set('day', im.date().format('YYYY-MM-dd'))))
    days = col.aggregate_array('day').distinct()
    daily = ee.ImageCollection(days.map(lambda d: col.filter(ee.Filter.eq('day', d)).mosaic()))
    bands = [daily.map(lambda i: i.gt(0)).sum().unmask(0).rename('obs')]
    for k, cls in MET.items():
        bands.append(daily.map(lambda i, cls=cls: i.remap(cls, [1]*len(cls), 0)).sum().unmask(0).rename(k))
    stack = ee.Image.cat(bands).toInt16()
    for t in range(4):
        try:
            res = ee.Dictionary({'n_scenes': col.size(), 'n_days': days.size(),
                                 'rows': stack.reduceRegions(FC[z], ee.Reducer.first(), scale=20).toList(2000).map(lambda ft: ee.Feature(ft).toDictionary())}).getInfo()
            json.dump(dict(zone=z, year=y, month=m, **res), open(f, 'w')); return None
        except Exception as e:
            err = e; time.sleep(15 * (t + 1))
    return f'{f} FAILED {str(err)[:150]}'
jobs = list(itertools.product(RECT, range(2021, 2026), range(1, 13)))
if len(sys.argv) > 1: jobs = jobs[:1]
with ThreadPoolExecutor(6) as ex:
    for m in ex.map(job, jobs):
        if m: print(m, flush=True)
print('done', len(list(out.glob('*.json'))), 'of', len(jobs))
