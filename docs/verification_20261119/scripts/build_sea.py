import numpy as np, rasterio, glob
from rasterio.merge import merge
from scipy import ndimage
srcs = [rasterio.open(f) for f in sorted(glob.glob('gee/mask/t_*.tif'))]
arr, tr = merge(srcs); frac = arr[0]
prof = srcs[0].profile; prof.update(height=frac.shape[0], width=frac.shape[1], transform=tr, count=1, dtype='uint8', compress='deflate')
water = frac >= 50
lab, n = ndimage.label(water, structure=np.ones((3,3)))
inv = ~tr
def comp(lon, lat):
    c, r = inv * (lon, lat); return lab[int(r), int(c)]
seeds = {'open Baltic 19.5E 58.8N': (19.5, 58.8), 'Aland Sea 19.5E 60.1N': (19.5, 60.1), 'Archipelago Sea 21.7E 60.25N': (21.7, 60.25),
         'Malaren 17.45E 59.45N': (17.45, 59.45), 'Malaren 17.9E 59.38N': (17.9, 59.38)}
for k, v in seeds.items(): print(k, comp(*v))
sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n+1))
print('components', n, 'largest px', np.sort(sizes)[-5:])
np.save('gee/lab.npy', lab); np.save('gee/frac.npy', frac)
with rasterio.open('gee/water_frac.tif', 'w', **prof) as d: d.write(frac, 1)
print('transform', tr, 'shape', frac.shape)
