#!/usr/bin/env python3
"""Invents sea-ice concentration obs where the background has no ice (a stress test of the
displacement analysis).

Usage: make_invented_obs.py <var.yaml> <real obs (IODA)> <out (IODA)> [--lon 40 200]
           [--lat-min 65] [--band-cells 12] [--value 0.9] [--every 3] [--map map.png]

The band: ocean cells of the region (longitude range, north of --lat-min) whose background
concentration is below 0.15, within --band-cells cells (4-neighbour distance) of a cell at 0.15 or
more. One obs every --every cells in i and j, of value --value, ObsError 0.1, PreQC 0, at the
window centre. The output holds the real obs (those in band cells removed) and the invented ones,
with MetaData/invented = 1 for the invented obs and 0 for the real ones: make_var_case.py then
exempts the invented obs from the Background Check.
"""
import argparse
import datetime as dt

import netCDF4
import numpy as np
import yaml

p = argparse.ArgumentParser()
p.add_argument("var_yaml")
p.add_argument("real")
p.add_argument("out")
p.add_argument("--lon", type=float, nargs=2, default=[40.0, 200.0])
p.add_argument("--lat-min", type=float, default=65.0)
p.add_argument("--band-cells", type=int, default=12)
p.add_argument("--value", type=float, default=0.9)
p.add_argument("--every", type=int, default=3)
p.add_argument("--map")
a = p.parse_args()

cf = yaml.safe_load(open(a.var_yaml))["cost function"]
geom = cf["geometry"]
bio = cf["background"]["io"]
with netCDF4.Dataset(geom["ocean_hgrid"]) as g:
    lon = np.asarray(g["x"][1::2, 1::2])
    lat = np.asarray(g["y"][1::2, 1::2])
with netCDF4.Dataset(geom["ocean_topog"]) as g:
    ocean = np.asarray(g["depth"][:]) > 0.0
with netCDF4.Dataset(f"{bio['datapath']}/{bio['restart_file']}") as f:
    aice = np.asarray(f["aicen"][:], float).sum(axis=0)

# window centre
tw = cf["time window"]
begin = dt.datetime.strptime(tw["begin"], "%Y-%m-%dT%H:%M:%SZ")
hours = int(tw["length"].strip("PTH"))
centre = begin + dt.timedelta(hours=hours / 2)
epoch = int((centre - dt.datetime(1970, 1, 1)).total_seconds())

# the band: distance (cells, 4-neighbour, periodic in i) from the ice
ice = aice >= 0.15
dist = np.where(ice, 0, 10**6)
near = ice.copy()
for k in range(1, a.band_cells + 1):
    near = (near | np.roll(near, 1, axis=1) | np.roll(near, -1, axis=1)
            | np.vstack([near[1:], near[-1:]]) | np.vstack([near[:1], near[:-1]]))
    dist[(dist > k) & near] = k
lo = np.mod(lon, 360.0)
region = (lo >= a.lon[0]) & (lo <= a.lon[1]) & (lat >= a.lat_min) & ocean
band = region & ~ice & (dist >= 1) & (dist <= a.band_cells)
jj, ii = np.mgrid[0:aice.shape[0], 0:aice.shape[1]]
pick = band & (jj % a.every == 0) & (ii % a.every == 0)
j, i = np.nonzero(pick)
n_inv = len(j)

# the real obs, minus those in band cells (nearest cell by lon/lat lookup on a coarse key)
with netCDF4.Dataset(a.real) as f:
    real = {g: {v: np.asarray(f[g][v][:]) for v in f[g].variables} for g in f.groups}
    attrs = {g: {v: {k: f[g][v].getncattr(k) for k in f[g][v].ncattrs()} for v in f[g].variables}
             for g in f.groups}
    gattrs = {k: f.getncattr(k) for k in f.ncattrs()}
rlon = np.mod(real["MetaData"]["longitude"], 360.0)
rlat = real["MetaData"]["latitude"]
# a real obs is "in the band" if it is within half a sampling spacing of a band cell: test with
# the band cells' positions on a 0.1-degree key
key = lambda x, y: np.round(y * 10).astype(np.int64) * 10000 + np.round(x * 10).astype(np.int64)
bk = set(key(lo[band], lat[band]).tolist())
inb = np.array([k in bk for k in key(rlon, rlat).tolist()], dtype=bool)
keep = ~inb
n_real = int(keep.sum())

n = n_real + n_inv
with netCDF4.Dataset(a.out, "w") as f:
    for k, v in gattrs.items():
        f.setncattr(k, v)
    f.createDimension("Location", n)
    f.createVariable("Location", "i4", ("Location",))[:] = np.arange(n)
    inv = {"MetaData": {"latitude": lat[j, i], "longitude": lon[j, i],
                        "dateTime": np.full(n_inv, epoch, dtype=np.int64)},
           "ObsValue": {"seaIceFraction": np.full(n_inv, a.value)},
           "ObsError": {"seaIceFraction": np.full(n_inv, 0.1)},
           "PreQC": {"seaIceFraction": np.zeros(n_inv, dtype=np.int32)}}
    for g, vs in real.items():
        grp = f.createGroup(g)
        for v, x in vs.items():
            fill = attrs[g][v].get("_FillValue")
            var = grp.createVariable(v, x.dtype, ("Location",), fill_value=fill)
            for k, val in attrs[g][v].items():
                if k != "_FillValue":
                    var.setncattr(k, val)
            add = inv.get(g, {}).get(v)
            if add is None:
                add = np.full(n_inv, fill if fill is not None else 0, dtype=x.dtype)
            var[:] = np.concatenate([x[keep], np.asarray(add, dtype=x.dtype)])
    f["MetaData"].createVariable("invented", "i4", ("Location",))[:] = np.concatenate(
        [np.zeros(n_real, np.int32), np.ones(n_inv, np.int32)])

print(f"make_invented_obs: band {int(band.sum())} cells (open water within {a.band_cells} cells "
      f"of the ice, lon {a.lon}, lat >= {a.lat_min}); {n_inv} invented obs of {a.value} at "
      f"{centre:%Y-%m-%dT%H:%MZ}; {n_real} real obs kept ({int(inb.sum())} in the band removed) "
      f"-> {a.out}")

if a.map:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    proj = ccrs.NorthPolarStereo(central_longitude=np.mean(a.lon))
    fig, ax = plt.subplots(1, 2, figsize=(16, 8), subplot_kw={"projection": proj})
    for k, x in enumerate(ax):
        x.set_extent([a.lon[0], a.lon[1], a.lat_min - 1, 90], ccrs.PlateCarree())
        x.add_feature(cfeature.LAND, facecolor="0.75", zorder=3)
        x.contour(lon, lat, np.ma.masked_where(~ocean, aice), levels=[0.15], colors="k",
                  linewidths=0.8, transform=ccrs.PlateCarree(), zorder=2)
    pm = ax[0].pcolormesh(lon, lat, np.ma.masked_where(~ocean, aice), cmap="turbo", vmin=0,
                          vmax=1, transform=ccrs.PlateCarree(), shading="nearest")
    ax[0].contour(lon, lat, band.astype(float), levels=[0.5], colors="m", linewidths=0.8,
                  transform=ccrs.PlateCarree())
    ax[0].set_title("background aice; edge 0.15 black, invented band magenta")
    fig.colorbar(pm, ax=ax[0], shrink=0.7)
    with netCDF4.Dataset(a.out) as f:
        ol, oa = f["MetaData/longitude"][:], f["MetaData/latitude"][:]
        oy, oi = f["ObsValue/seaIceFraction"][:], f["MetaData/invented"][:]
    sel = (np.mod(ol, 360) >= a.lon[0]) & (np.mod(ol, 360) <= a.lon[1]) & (oa >= a.lat_min - 1)
    pm = ax[1].scatter(ol[sel], oa[sel], c=oy[sel], s=np.where(oi[sel] == 1, 6, 1), cmap="turbo",
                       vmin=0, vmax=1, transform=ccrs.PlateCarree())
    ax[1].set_title("obs (real and invented, before QC)")
    fig.colorbar(pm, ax=ax[1], shrink=0.7)
    fig.tight_layout()
    fig.savefig(a.map, dpi=90)
