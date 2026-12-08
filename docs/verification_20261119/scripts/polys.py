import numpy as np, pandas as pd
from spatial_lib import zone_polygons, ZONES, INV, sea, d_land, PX_M
gdf = zone_polygons(); gdf.to_file('aoi_v0_draft.gpkg', driver='GPKG')
print(gdf.drop(columns='geometry').to_string())
rows = []
for z, (a, b, c, d) in ZONES.items():
    c0, r1 = INV * (a, b); c1, r0 = INV * (c, d)
    r0, r1, c0, c1 = int(round(r0)), int(round(r1)), int(round(c0)), int(round(c1))
    s = sea[r0:r1, c0:c1]; dl = d_land[r0:r1, c0:c1][s]
    lat = np.linspace(d, b, r1 - r0)[:, None] * np.ones((1, c1 - c0)); w = np.cos(np.radians(lat))[s]   # area weight
    row = {'zone': z}
    for t in [100, 300, 600, 900, 2000, 5000]: row[f'>{t}m'] = round(100 * w[dl > t].sum() / w.sum(), 1)
    rows.append(row)
print('\n% of zone sea area farther than X from any land pixel (WorldCover ~55 m):'); print(pd.DataFrame(rows).to_string(index=False))
