import ee, requests, pathlib, itertools
from concurrent.futures import ThreadPoolExecutor
ee.Initialize(project='clawd-bot-485923')
out = pathlib.Path('gee/mask'); out.mkdir(parents=True, exist_ok=True)
wc = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map')
frac = wc.eq(80).unmask(1).multiply(100).toUint8()
dx, dy = 0.001, 0.0005
x0, y0, nx, ny, sx, sy = 17.3, 58.6, 8, 4, 0.75, 0.625     # 17.3-23.3 E, 58.6-61.1 N
def job(ij):
    i, j = ij
    f = out / f't_{i}_{j}.tif'
    if f.exists(): return f'{f} cached'
    xa, ya = x0 + i*sx, y0 + j*sy
    url = frac.reduceResolution(ee.Reducer.mean(), maxPixels=256).getDownloadURL(dict(
        region=ee.Geometry.Rectangle([xa, ya, xa+sx, ya+sy], 'EPSG:4326', False), crs='EPSG:4326', crsTransform=[dx, 0, xa, 0, -dy, ya+sy],
        dimensions=f'{round(sx/dx)}x{round(sy/dy)}', format='GEO_TIFF'))
    for k in range(3):
        try:
            r = requests.get(url, timeout=900); r.raise_for_status(); f.write_bytes(r.content); return f'{f} {len(r.content)}'
        except Exception as e:
            err = e
    return f'{f} FAILED {err}'
with ThreadPoolExecutor(4) as ex:
    for m in ex.map(job, itertools.product(range(nx), range(ny))): print(m, flush=True)
