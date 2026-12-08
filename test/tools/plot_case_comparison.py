#!/usr/bin/env python3
"""Background, the two analyses and the obs side by side, over a region.

Usage: plot_case_comparison.py <displacement case> <reference case> --out <png>
           [--hemi north] [--lon 40 200] [--lat-min 65]
           [--files analysis.nc analysis_displaced.nc] [--labels reference "displaced analysis"]

--files: the analysis file of the reference case and of the other case (e.g. analysis.nc twice to
compare two cases without displacement); --labels: their panel titles.

Panels (polar stereographic, turbo, aice 0-1):
  obs                the obs that passed QC at the final evaluation (invented obs, if any, drawn
                     larger and outlined)
  background         aice of the background restart
  reference          aice of the reference's analysis.nc
  displacement       aice of the displacement case's analysis_displaced.nc
Every panel: the background edge (aice 0.15) in black; the analysis panels also their own edge in
magenta. Titles: O-A rms of each analysis at the obs of the region (final evaluation).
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
p.add_argument("disp")
p.add_argument("ref")
p.add_argument("--out", required=True)
p.add_argument("--hemi", default="north", choices=["north", "south"])
p.add_argument("--lon", type=float, nargs=2, default=[40.0, 200.0])
p.add_argument("--lat-min", type=float, default=65.0)
p.add_argument("--files", nargs=2, default=["analysis.nc", "analysis_displaced.nc"])
p.add_argument("--labels", nargs=2, default=["reference analysis", "displaced analysis"])
a = p.parse_args()

cf = yaml.safe_load(open(os.path.join(a.disp, "var.yaml")))["cost function"]
geom, bio = cf["geometry"], cf["background"]["io"]
with netCDF4.Dataset(geom["ocean_hgrid"]) as g:
    lon = np.asarray(g["x"][1::2, 1::2])
    lat = np.asarray(g["y"][1::2, 1::2])
with netCDF4.Dataset(geom["ocean_topog"]) as g:
    land = np.asarray(g["depth"][:]) <= 0.0


def aice(path):
    with netCDF4.Dataset(path) as f:
        return np.asarray(f["aicen"][:], float).sum(axis=0)


ab = aice(os.path.join(bio["datapath"], bio["restart_file"]))
ar = aice(os.path.join(a.ref, a.files[0]))
ad = aice(os.path.join(a.disp, a.files[1]))


def obs(case):
    """lon, lat, y, invented, O-A at the final evaluation, for the obs that passed its QC."""
    out = []
    for path in sorted(glob.glob(os.path.join(case, "out", f"*{a.hemi}*.nc"))):
        with netCDF4.Dataset(path) as f:
            k = max(int(g[4:]) for g in f.groups if g.startswith("hofx") and g[4:].isdigit())
            qc = f[f"EffectiveQC{k}/seaIceFraction"][:] if f"EffectiveQC{k}" in f.groups else \
                f["EffectiveQC0/seaIceFraction"][:]
            ok = np.isin(qc, (0, 1))
            y = f["ObsValue/seaIceFraction"][:].filled(np.nan)
            inv = (np.asarray(f["MetaData/invented"][:]) == 1 if "invented" in f["MetaData"].variables
                   else np.zeros(y.shape, bool))
            out.append((np.asarray(f["MetaData/longitude"][:])[ok],
                        np.asarray(f["MetaData/latitude"][:])[ok], y[ok], inv[ok],
                        (y - f[f"hofx{k}/seaIceFraction"][:].filled(np.nan))[ok]))
    return [np.concatenate(c) for c in zip(*out)]


def in_region(lo, la):
    lo = np.mod(lo, 360.0)
    return (lo >= a.lon[0]) & (lo <= a.lon[1]) & ((la >= a.lat_min) if a.hemi == "north"
                                                    else (la <= -a.lat_min))


olo, ola, oy, oinv, oma_d = obs(a.disp)
_, _, _, _, oma_r = obs(a.ref)  # same obs and QC flags are not guaranteed: report each case's own
rlo, rla, _, rinv, _ = obs(a.ref)
sel_d, sel_r = in_region(olo, ola), in_region(rlo, rla)


def rms(x):
    return float(np.sqrt(np.nanmean(x ** 2))) if x.size else float("nan")


def stats(oma, inv, sel):
    s = f"O-A rms {rms(oma[sel]):.3f}"
    if inv[sel].any():
        s += f" (real {rms(oma[sel & ~inv]):.3f}, invented {rms(oma[sel & inv]):.3f})"
    return s


reg = in_region(lon, lat) & ~land
proj = (ccrs.NorthPolarStereo(central_longitude=float(np.mean(a.lon))) if a.hemi == "north"
        else ccrs.SouthPolarStereo(central_longitude=float(np.mean(a.lon))))
ext = [a.lon[0], a.lon[1], a.lat_min - 1, 90] if a.hemi == "north" else \
    [a.lon[0], a.lon[1], -90, -a.lat_min + 1]
fig, axs = plt.subplots(2, 2, figsize=(16, 13), subplot_kw={"projection": proj})
panels = [("obs (QC passed, final evaluation)", None),
          ("background", ab),
          (f"{a.labels[0]}: {stats(oma_r, rinv, sel_r)}", ar),
          (f"{a.labels[1]}: {stats(oma_d, oinv, sel_d)}", ad)]
for ax, (title, v) in zip(axs.ravel(), panels):
    ax.set_extent(ext, ccrs.PlateCarree())
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "50m"), facecolor="0.75",
                   edgecolor="0.3", linewidth=0.4, zorder=3)
    if v is None:
        s = sel_d
        pm = ax.scatter(olo[s & ~oinv], ola[s & ~oinv], c=oy[s & ~oinv], s=3, cmap="turbo",
                        vmin=0, vmax=1, transform=ccrs.PlateCarree(), zorder=2)
        if (s & oinv).any():
            ax.scatter(olo[s & oinv], ola[s & oinv], c=oy[s & oinv], s=14, cmap="turbo", vmin=0,
                       vmax=1, edgecolors="k", linewidths=0.4, transform=ccrs.PlateCarree(),
                       zorder=2)
            title += f": {int((s & ~oinv).sum())} real (small), {int((s & oinv).sum())} invented " \
                     "(large, outlined)"
    else:
        pm = ax.pcolormesh(lon, lat, np.ma.masked_where(land, v), cmap="turbo", vmin=0, vmax=1,
                           transform=ccrs.PlateCarree(), shading="nearest", zorder=1)
        if v is not ab:
            ax.contour(lon, lat, np.ma.masked_where(~reg, v), levels=[0.15], colors="m",
                       linewidths=0.9, transform=ccrs.PlateCarree(), zorder=2)
    ax.contour(lon, lat, np.ma.masked_where(~reg, ab), levels=[0.15], colors="k",
               linewidths=0.9, transform=ccrs.PlateCarree(), zorder=2)
    ax.gridlines(linewidth=0.3, color="0.5")
    ax.set_title(title, fontsize=10)
    fig.colorbar(pm, ax=ax, shrink=0.75, pad=0.02, label="aice")
fig.suptitle(f"{a.hemi}, lon {a.lon[0]:g}-{a.lon[1]:g}: edges aice 0.15, background black, "
             "analysis magenta", fontsize=12)
fig.tight_layout()
fig.savefig(a.out, dpi=110)
print(a.out)
