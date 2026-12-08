#!/usr/bin/env python3
"""Zooms on the ice edge where a displacement analysis advanced it.

Usage: plot_displacement_zoom.py <displacement case> <reference case> --out <dir>
           [--regions 2] [--radius-km 300]

New ice: cells outside the background's ice edge (aice < 0.15) and inside the displaced
analysis' (analysis_displaced.nc, aice >= 0.15). (Cells with no ice at all in the background get
mostly traces, below 0.01.) The regions, per hemisphere, are the windows (radius --radius-km) with the
most new-ice cells, at least two radii apart. Per region (one row, local stereographic projection):
  obs            the AMSR3 concentrations that passed QC (turbo)
  background     aice (turbo)
  reference      aice of the reference's analysis.nc (turbo)
  displaced      aice of analysis_displaced.nc (turbo)
  difference     displaced minus background aice (seismic), with the displacement d (arrows, 5 times
                 their length)
Edges (aice 0.15): background black, displaced magenta; new-ice cells outlined in green on the
displaced panel. Writes zoom_<hemi>.png and zoom_regions.json (per region: centre, new-ice
cells, their mean aice, and their mean qice001 against the donors' range).
"""
import argparse
import glob
import json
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
p.add_argument("--regions", type=int, default=2)
p.add_argument("--radius-km", type=float, default=300.0)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

cf = yaml.safe_load(open(os.path.join(a.disp, "var.yaml")))["cost function"]
bio = cf["background"]["io"]
geom = cf["geometry"]
with netCDF4.Dataset(geom["ocean_hgrid"]) as g:
    lon = np.asarray(g["x"][1::2, 1::2])
    lat = np.asarray(g["y"][1::2, 1::2])
    clon = np.asarray(g["x"][0::2, 0::2])
    clat = np.asarray(g["y"][0::2, 0::2])
with netCDF4.Dataset(geom["ocean_topog"]) as g:
    land = np.asarray(g["depth"][:]) <= 0.0


def aice(path, q=False):
    with netCDF4.Dataset(path) as f:
        an = np.asarray(f["aicen"][:], float)
        return (an.sum(0), an, np.asarray(f["qice001"][:], float)) if q else an.sum(0)


ab, abn, qb = aice(os.path.join(bio["datapath"], bio["restart_file"]), True)
ar = aice(os.path.join(a.ref, "analysis.nc"))
ad, adn, qd = aice(os.path.join(a.disp, "analysis_displaced.nc"), True)
D = None
for path in sorted(glob.glob(os.path.join(a.disp, "increment_*.nc"))):
    with netCDF4.Dataset(path) as f:
        x = np.stack([np.asarray(f["dx"][:], float), np.asarray(f["dy"][:], float)])
    D = x if D is None else D + x
new = (ab < 0.15) & (ad >= 0.15) & ~land

# obs (the displacement case's output files: the same obs)
obs = {}
for hemi in ("north", "south"):
    lo, la, y = [], [], []
    for path in sorted(glob.glob(os.path.join(a.disp, "out", f"*{hemi}*.nc"))):
        with netCDF4.Dataset(path) as f:
            k = max(int(g[11:]) for g in f.groups if g.startswith("EffectiveQC"))
            qc = f[f"EffectiveQC{k}/seaIceFraction"][:]  # the final evaluation's QC
            ok = np.isin(qc, (0, 1))
            lo.append(np.asarray(f["MetaData/longitude"][:])[ok])
            la.append(np.asarray(f["MetaData/latitude"][:])[ok])
            y.append(np.asarray(f["ObsValue/seaIceFraction"][:])[ok])
    if lo:
        obs[hemi] = (np.concatenate(lo), np.concatenate(la), np.concatenate(y))


def xyz(lo, la):
    lo, la = np.deg2rad(lo), np.deg2rad(la)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


R = 6371.0
P = xyz(lon, lat)
report = []
for hemi, hm in (("north", lat > 0), ("south", lat < 0)):
    cand = np.argwhere(new & hm)
    if len(cand) == 0:
        continue
    pts = P[cand[:, 0], cand[:, 1]]
    centres = []
    used = np.zeros(len(cand), bool)
    for _ in range(a.regions):
        best, bestn = None, 0
        for k in np.flatnonzero(~used)[::max(1, len(cand) // 400)]:
            dist = R * np.arccos(np.clip(pts @ pts[k], -1, 1))
            n = int(((dist < a.radius_km) & ~used).sum())
            if n > bestn:
                best, bestn = k, n
        if best is None:
            break
        dist = R * np.arccos(np.clip(pts @ pts[best], -1, 1))
        used |= dist < 2 * a.radius_km
        centres.append(tuple(cand[best]))
    if not centres:
        continue

    fig = plt.figure(figsize=(25, 5.2 * len(centres)))
    for r, (j0, i0) in enumerate(centres):
        lon0, lat0 = float(lon[j0, i0]), float(lat[j0, i0])
        proj = ccrs.Stereographic(central_latitude=lat0, central_longitude=lon0)
        ext = [-a.radius_km * 1e3, a.radius_km * 1e3] * 2
        xy = proj.transform_points(ccrs.PlateCarree(), clon, clat)
        cxy = proj.transform_points(ccrs.PlateCarree(), lon, lat)
        win = (np.abs(cxy[..., 0]) < 1.2 * ext[1]) & (np.abs(cxy[..., 1]) < 1.2 * ext[1])
        nw = new & win
        # tracers of the new ice against the donors (background cells with ice in the window)
        donors = (abn[0] > 0) & win
        qn = qd[0][nw & (abn[0] <= 0) & (adn[0] > 0)]  # category 1 empty in the background
        rep = {"hemisphere": hemi, "centre (lon, lat)": [lon0, lat0],
               "new-ice cells": int(nw.sum()),
               "mean aice of the new-ice cells": float(ad[nw].mean()),
               "mean background aice of the new-ice cells": float(ab[nw].mean()),
               "category 1 qice001 where category 1 was empty: mean": float(qn.mean()) if qn.size else None,
               "category 1 qice001 of the background ice in the window: range":
                   [float(qb[0][donors].min()), float(qb[0][donors].max())]
                   if donors.any() else None,
               "largest |d| in the window (km)":
                   float(np.hypot(D[0], D[1])[win].max() / 1e3)}
        report.append(rep)
        panels = [("obs", None, "turbo", (0, 1)), ("background", ab, "turbo", (0, 1)),
                  ("reference analysis", ar, "turbo", (0, 1)),
                  ("displaced analysis", ad, "turbo", (0, 1)),
                  ("displaced - background, d", ad - ab, "seismic", (-0.5, 0.5))]
        for c, (title, v, cmap, (vmin, vmax)) in enumerate(panels):
            ax = fig.add_subplot(len(centres), 5, 5 * r + c + 1, projection=proj)
            ax.set_extent(ext, crs=proj)
            ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "50m"),
                           facecolor="0.75", edgecolor="0.3", linewidth=0.4, zorder=3)
            if v is None:
                lo, la, y = obs[hemi]
                pm = ax.scatter(lo, la, c=y, s=6, cmap=cmap, vmin=vmin, vmax=vmax,
                                transform=ccrs.PlateCarree(), zorder=2)
            else:
                pm = ax.pcolormesh(xy[..., 0], xy[..., 1], np.ma.masked_where(land, v),
                                   cmap=cmap, vmin=vmin, vmax=vmax, transform=proj,
                                   shading="flat", zorder=1)
            ax.contour(cxy[..., 0], cxy[..., 1], np.ma.masked_where(land | ~win, ab),
                       levels=[0.15], colors="k", linewidths=1.0, transform=proj, zorder=2)
            ax.contour(cxy[..., 0], cxy[..., 1], np.ma.masked_where(land | ~win, ad),
                       levels=[0.15], colors="m", linewidths=1.0, transform=proj, zorder=2)
            if c == 3:
                ax.contour(cxy[..., 0], cxy[..., 1], np.where(win, nw, 0).astype(float),
                           levels=[0.5], colors="lime", linewidths=0.8, transform=proj,
                           zorder=2)
            if c == 4:
                st = 2
                sel = win[::st, ::st] & (np.hypot(D[0], D[1])[::st, ::st] > 100.0)
                ax.quiver(lon[::st, ::st][sel], lat[::st, ::st][sel],
                          D[0][::st, ::st][sel], D[1][::st, ::st][sel],
                          transform=ccrs.PlateCarree(), angles="xy", scale_units="xy",
                          scale=0.2, width=0.003, zorder=4)  # 5 times their length
            ax.set_title(title if c else f"obs ({lon0:.1f}, {lat0:.1f})")
            fig.colorbar(pm, ax=ax, shrink=0.8, orientation="horizontal", pad=0.03)
    fig.suptitle(f"{hemi}: the ice edge advanced by the displacement (edges aice 0.15: "
                 "background black, displaced magenta; new-ice cells green; arrows d, 5 times their length)")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, f"zoom_{hemi}.png"), dpi=110)
    plt.close(fig)

json.dump(report, open(os.path.join(a.out, "zoom_regions.json"), "w"), indent=1)
print(json.dumps(report, indent=1))
