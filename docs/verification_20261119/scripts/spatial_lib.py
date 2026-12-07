import numpy as np, rasterio, geopandas as gpd, pandas as pd
from scipy import ndimage
from shapely.geometry import shape, box
from rasterio import features
ZONES = {'STO': (17.6, 58.7, 19.6, 59.9), 'ALA': (19.0, 59.7, 21.2, 60.6), 'TKU': (21.0, 59.7, 23.0, 60.9), 'AOI': (17.5, 58.7, 23.0, 61.0)}
src = rasterio.open('gee/water_frac.tif'); T = src.transform; INV = ~T
lab = np.load('gee/lab.npy'); sea = lab == 1; water = lab > 0
PX_M = (0.001 * 111320 * np.cos(np.radians(59.9)), 0.0005 * 111320)   # (x, y) metres per pixel
d_sea = ndimage.distance_transform_edt(~sea, sampling=(PX_M[1], PX_M[0]))      # land/other -> nearest sea
d_water = ndimage.distance_transform_edt(~water, sampling=(PX_M[1], PX_M[0]))
d_land = ndimage.distance_transform_edt(sea, sampling=(PX_M[1], PX_M[0]))      # sea -> nearest non-sea (coast)
def classify(lon, lat):
    lon = np.asarray(lon, float); lat = np.asarray(lat, float)
    c, r = INV * (lon, lat); c = np.floor(c).astype(int); r = np.floor(r).astype(int)
    ok = (r >= 0) & (r < sea.shape[0]) & (c >= 0) & (c < sea.shape[1])
    out = pd.DataFrame({'lon': lon, 'lat': lat})
    rr, cc = np.where(ok, r, 0), np.where(ok, c, 0)
    out['dist_to_sea_m'] = np.where(ok, d_sea[rr, cc], np.nan)
    out['dist_to_water_m'] = np.where(ok, d_water[rr, cc], np.nan)
    out['dist_to_coast_m'] = np.where(ok & sea[rr, cc], d_land[rr, cc], 0)
    cls = np.select([~ok, out.dist_to_sea_m == 0, out.dist_to_sea_m <= 112, out.dist_to_water_m <= 112],
                    ['outside_mask', 'sea', 'sea_edge_<=110m', 'other_water'], 'land')
    out['mask_class'] = cls
    for z, (a, b, cmax, d) in ZONES.items():
        out[f'in_box_{z}'] = (lon >= a) & (lon <= cmax) & (lat >= b) & (lat <= d)
        out[f'in_poly_{z}'] = out[f'in_box_{z}'] & np.isin(cls, ['sea', 'sea_edge_<=110m'])
    return out
def zone_polygons():
    rows = []
    for z, (a, b, c, d) in ZONES.items():
        m = np.zeros(sea.shape, bool)
        c0, r1 = INV * (a, b); c1, r0 = INV * (c, d)
        r0, r1, c0, c1 = int(round(r0)), int(round(r1)), int(round(c0)), int(round(c1))
        m[r0:r1, c0:c1] = sea[r0:r1, c0:c1]
        geoms = [shape(g) for g, v in features.shapes(m.astype('uint8'), mask=m, transform=T) if v == 1]
        g = gpd.GeoSeries(geoms, crs=4326).union_all()
        area = gpd.GeoSeries([g], crs=4326).to_crs(3035).area.iloc[0] / 1e6
        barea = gpd.GeoSeries([box(a, b, c, d)], crs=4326).to_crs(3035).area.iloc[0] / 1e6
        rows.append(dict(zone_id=z, version='v0-draft', definition=f'bbox {a}-{c}E {b}-{d}N ∩ WorldCover-2021 connected sea (≥50% water @ ~55 m)',
                         sea_area_km2=round(area, 1), bbox_area_km2=round(barea, 1), geometry=g))
    return gpd.GeoDataFrame(rows, crs=4326)
