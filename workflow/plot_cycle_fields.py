#!/usr/bin/env python3
"""Analysis and increment maps of one cycle of the cycled sea-ice DA.

Usage: plot_cycle_fields.py <cycle dir> [--out <dir>] [--lat-min 50]

From <cycle dir>/var: the background (var.yaml's cost function background io), the analysis
(analysis.nc, after the model's repair) and their difference, the analysis increment at the
window start. One figure per hemisphere, <out>/fields_<north|south>.png (default <out>:
<cycle dir>/../figures/<cycle>), with three columns: sea-ice concentration (aice, the sum of
aicen), and CICE's ice and snow volumes per unit area (vice, vsno: the sums of vicen, vsnon, m;
the grid-cell mean thicknesses, not the thicknesses of the ice, vice/aice),
and two rows: the analysis (turbo) and the increment (seismic, symmetric limits from the 99.5th
percentile of its magnitude). The analysis ice edge (0.15) is black in both rows, the background's
grey in the increment row. Titles give the hemispheric extent, volume and their increments.
"""
import argparse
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
p.add_argument("cycle_dir")
p.add_argument("--out")
p.add_argument("--lat-min", type=float, default=50.0)
a = p.parse_args()
cdir = os.path.abspath(a.cycle_dir)
cycle = os.path.basename(cdir)
case = os.path.join(cdir, "var")
out = a.out or os.path.join(os.path.dirname(cdir), "figures", cycle)
os.makedirs(out, exist_ok=True)

cf = yaml.safe_load(open(os.path.join(case, "var.yaml")))["cost function"]
geom, bio = cf["geometry"], cf["background"]["io"]
with netCDF4.Dataset(geom["ocean_hgrid"]) as g:
    lon = np.asarray(g["x"][1::2, 1::2])
    lat = np.asarray(g["y"][1::2, 1::2])
    area = np.asarray(g["area"][:])
area = area[0::2, 0::2] + area[1::2, 0::2] + area[0::2, 1::2] + area[1::2, 1::2]
with netCDF4.Dataset(geom["ocean_topog"]) as g:
    land = np.asarray(g["depth"][:]) <= 0.0


def fields(path):
    with netCDF4.Dataset(path) as f:
        return {v: np.asarray(f[v][:], float).sum(axis=0) for v in ("aicen", "vicen", "vsnon")}


bkg = fields(os.path.join(bio["datapath"], bio["restart_file"]))
ana = fields(os.path.join(case, "analysis.nc"))
inc = {v: ana[v] - bkg[v] for v in ana}

cols = [("aicen", "aice (concentration)", "-", (0.0, 1.0)),
        ("vicen", "vice (ice volume per unit area)", "m", (0.0, 4.0)),
        ("vsnon", "vsno (snow volume per unit area)", "m", (0.0, 0.5))]
land_feature = cfeature.NaturalEarthFeature("physical", "land", "50m")

for hemi in ("north", "south"):
    sel = (lat >= a.lat_min) if hemi == "north" else (lat <= -a.lat_min)
    ocean = sel & ~land
    proj = ccrs.NorthPolarStereo() if hemi == "north" else ccrs.SouthPolarStereo()
    ext = [-180, 180, a.lat_min, 90] if hemi == "north" else [-180, 180, -90, -a.lat_min]
    fig, axs = plt.subplots(2, 3, figsize=(17, 11), subplot_kw={"projection": proj})
    for j, (v, name, unit, (lo, hi)) in enumerate(cols):
        x = np.abs(inc[v][ocean])
        vmax = float(np.percentile(x[x > 0], 99.5)) if (x > 0).any() else 1.0
        for i, (fld, cmap, vmin, vmx) in enumerate([(ana[v], "turbo", lo, hi),
                                                    (inc[v], "seismic", -vmax, vmax)]):
            ax = axs[i, j]
            ax.set_extent(ext, ccrs.PlateCarree())
            ax.add_feature(land_feature, facecolor="0.75", edgecolor="0.3", linewidth=0.4,
                           zorder=3)
            show = np.ma.masked_where(~ocean | ((fld == 0.0) if i == 0 else False), fld)
            pm = ax.pcolormesh(lon, lat, show, cmap=cmap, vmin=vmin, vmax=vmx,
                               transform=ccrs.PlateCarree(), shading="nearest", zorder=1)
            ax.contour(lon, lat, np.ma.masked_where(~sel, ana["aicen"]), levels=[0.15],
                       colors="k", linewidths=0.6, transform=ccrs.PlateCarree(), zorder=2)
            if i == 1:
                ax.contour(lon, lat, np.ma.masked_where(~sel, bkg["aicen"]), levels=[0.15],
                           colors="0.5", linewidths=0.6, transform=ccrs.PlateCarree(),
                           zorder=2)
            ax.gridlines(linewidth=0.3, color="0.5")
            fig.colorbar(pm, ax=ax, shrink=0.75, pad=0.02, label=unit)
            if v == "aicen":
                ext15 = lambda f: float(np.sum(area[ocean & (f >= 0.15)])) * 1e-12
                tot = (f"extent {ext15(ana[v]):.3f} 10^6 km2" if i == 0 else
                       f"extent {ext15(ana[v]) - ext15(bkg[v]):+.4f} 10^6 km2")
            else:
                vol = lambda f: float(np.sum((area * f)[ocean])) * 1e-12
                tot = (f"volume {vol(ana[v]):.3f} 10^3 km3" if i == 0 else
                       f"volume {vol(inc[v]):+.4f} 10^3 km3")
            what = "analysis" if i == 0 else "increment (analysis - background)"
            ax.set_title(f"{name}: {what}\n{tot}", fontsize=10)
    fig.suptitle(f"cycle {cycle}, {hemi}: analysis at the window start "
                 f"({cf['background']['date']}); analysis edge black, background edge grey",
                 fontsize=12)
    fig.tight_layout()
    path = os.path.join(out, f"fields_{hemi}.png")
    fig.savefig(path, dpi=90)
    plt.close(fig)
    print(path)
