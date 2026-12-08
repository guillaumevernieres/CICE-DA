#!/usr/bin/env python3
"""Increments of the minimisation (sum over outer loops of increment_<k>.nc), case by case.

Usage: plot_increments.py <case> [<case> ...] --out <prefix> [--hemi north] [--labels ...]
           [--lat-min 55]

Writes:
  <prefix>_aggregate.png  one row per case: sum over categories of the area, ice volume and snow
                          volume increments (m of ice / snow per grid cell)
  <prefix>_category.png   ice volume increment per category, one row per case

The increment files are those of the outer loops (`online diagnostics: write increment`): what B
(and K, when it is in B) produced, before any repair. Colour limits are symmetric, from the 99.5th
percentile of |increment| over all cases, so the rows share a scale. Background edge
(aice 0.15) in black.
"""
import argparse
import glob
import os

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
import netCDF4
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("cases", nargs="+")
p.add_argument("--out", required=True)
p.add_argument("--hemi", default="north", choices=["north", "south"])
p.add_argument("--labels", nargs="+")
p.add_argument("--lat-min", type=float, default=55.0)
a = p.parse_args()
labels = a.labels or a.cases

cf = yaml.safe_load(open(os.path.join(a.cases[0], "var.yaml")))["cost function"]
geom, bio = cf["geometry"], cf["background"]["io"]
with netCDF4.Dataset(geom["ocean_hgrid"]) as g:
    lon = np.asarray(g["x"][1::2, 1::2])
    lat = np.asarray(g["y"][1::2, 1::2])
with netCDF4.Dataset(geom["ocean_topog"]) as g:
    land = np.asarray(g["depth"][:]) <= 0.0
with netCDF4.Dataset(os.path.join(bio["datapath"], bio["restart_file"])) as f:
    ab = np.asarray(f["aicen"][:], float).sum(axis=0)
hemi = lat >= a.lat_min if a.hemi == "north" else lat <= -a.lat_min


def increment(case, var):
    files = sorted(glob.glob(os.path.join(case, "increment_*.nc")))
    out = 0.0
    for path in files:
        with netCDF4.Dataset(path) as f:
            out = out + np.asarray(f[var][:], float)
    return out


inc = {c: {v: increment(c, v) for v in ("aicen", "vicen", "vsnon")} for c in a.cases}
proj = ccrs.NorthPolarStereo() if a.hemi == "north" else ccrs.SouthPolarStereo()
ext = [-180, 180, a.lat_min - 1, 90] if a.hemi == "north" else [-180, 180, -90, -a.lat_min + 1]


def lim(fields):
    x = np.concatenate([np.abs(f[hemi & ~land]).ravel() for f in fields])
    v = float(np.percentile(x[x > 0], 99.5)) if (x > 0).any() else 1.0
    return v


def draw(ax, field, vmax, title, unit, fig):
    ax.set_extent(ext, ccrs.PlateCarree())
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "50m"), facecolor="0.75",
                   edgecolor="0.3", linewidth=0.4, zorder=3)
    pm = ax.pcolormesh(lon, lat, np.ma.masked_where(land | ~hemi, field), cmap="seismic",
                       vmin=-vmax, vmax=vmax, transform=ccrs.PlateCarree(), shading="nearest",
                       zorder=1)
    ax.contour(lon, lat, np.ma.masked_where(~hemi, ab), levels=[0.15], colors="k",
               linewidths=0.6, transform=ccrs.PlateCarree(), zorder=2)
    ax.gridlines(linewidth=0.3, color="0.5")
    sel = hemi & ~land
    ax.set_title(f"{title}\nrms {np.sqrt(np.mean(field[sel] ** 2)):.2e}, "
                 f"sum {np.sum(field[sel]):.3g}", fontsize=9)
    fig.colorbar(pm, ax=ax, shrink=0.75, pad=0.02, label=unit)


# aggregate
cols = [("aicen", "area", "-"), ("vicen", "ice volume", "m"), ("vsnon", "snow volume", "m")]
fig, axs = plt.subplots(len(a.cases), 3, figsize=(18, 5.6 * len(a.cases)),
                        subplot_kw={"projection": proj}, squeeze=False)
for j, (v, name, unit) in enumerate(cols):
    vmax = lim([inc[c][v].sum(axis=0) for c in a.cases])
    for i, c in enumerate(a.cases):
        draw(axs[i, j], inc[c][v].sum(axis=0), vmax, f"{labels[i]}: {name} increment", unit, fig)
fig.suptitle(f"{a.hemi}: increments summed over categories and outer loops, before repair "
             "(background edge black)", fontsize=12)
fig.tight_layout()
fig.savefig(f"{a.out}_aggregate.png", dpi=100)
print(f"{a.out}_aggregate.png")
plt.close(fig)

# per category, ice volume
ncat = inc[a.cases[0]]["vicen"].shape[0]
fig, axs = plt.subplots(len(a.cases), ncat, figsize=(5 * ncat, 4.8 * len(a.cases)),
                        subplot_kw={"projection": proj}, squeeze=False)
for n in range(ncat):
    vmax = lim([inc[c]["vicen"][n] for c in a.cases])
    for i, c in enumerate(a.cases):
        draw(axs[i, n], inc[c]["vicen"][n], vmax, f"{labels[i]}: cat {n + 1} ice volume", "m",
             fig)
fig.suptitle(f"{a.hemi}: ice volume increment per category, summed over outer loops, before "
             "repair", fontsize=12)
fig.tight_layout()
fig.savefig(f"{a.out}_category.png", dpi=90)
print(f"{a.out}_category.png")
