#!/usr/bin/env python3
"""Ice concentration of every restart of a long forecast, one polar map per restart.

Usage: plot_daily_aice.py <grid history file> <outdir> <label=restart> [<label=restart> ...]

Writes <outdir>/daily_aice_arctic.png and daily_aice_antarctic.png (turbo, 0-1; land grey;
magenta line: aice = 0.15 of the first restart, to show how the edge moves), and one frame per
restart, <outdir>/frames/aice_NN.png (Arctic and Antarctic side by side, all the same size, for
an animation, e.g. convert -delay 60 -loop 0 frames/aice_*.png aice.gif).
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import netCDF4
import numpy as np
from scipy.spatial import cKDTree

gridfile, outdir = sys.argv[1:3]
runs = [x.split("=", 1) for x in sys.argv[3:]]
os.makedirs(outdir, exist_ok=True)
with netCDF4.Dataset(gridfile) as d:
    lat = d["TLAT"][:].astype(float).filled(0.0)
    lon = d["TLON"][:].astype(float).filled(0.0)
    tmask = d["tmask"][:].astype(float).filled(0.0) > 0.5

NPIX = 460
HEMI = {"N": (60.0, "arctic", "Arctic"), "S": (-55.0, "antarctic", "Antarctic")}
xyz = lambda la, lo: np.stack([np.cos(np.radians(la)) * np.cos(np.radians(lo)),
                               np.cos(np.radians(la)) * np.sin(np.radians(lo)),
                               np.sin(np.radians(la))], -1)
pick = {}
for h, (edge, _, _) in HEMI.items():
    sgn = 1 if h == "N" else -1
    sel = np.flatnonzero(((sgn * lat) > abs(edge) - 3).ravel())
    tree = cKDTree(xyz(lat.ravel()[sel], lon.ravel()[sel]))
    R = 2 * np.tan(np.radians(90 - abs(edge)) / 2)
    g = np.linspace(-R, R, NPIX)
    X, Y = np.meshgrid(g, g)
    plat = sgn * (90 - np.degrees(2 * np.arctan(np.hypot(X, Y) / 2)))
    plon = np.degrees(np.arctan2(sgn * Y, X))
    dist, idx = tree.query(xyz(plat, plon).reshape(-1, 3))
    ok = (dist < np.radians(0.35)) & (np.hypot(X, Y).ravel() <= R)
    pick[h] = (sel[idx], ok)


def raster(field, h):
    cells, ok = pick[h]
    img = np.full(ok.size, np.nan)
    img[ok] = field.ravel()[cells[ok]]
    return img.reshape(NPIX, NPIX)


with netCDF4.Dataset(gridfile) as d:
    tarea = d["tarea"][:].astype(float).filled(0.0)
aice = []
print("label                     extent N / S (1e6 km2)   area N / S (1e6 km2)")
for label, path in runs:
    with netCDF4.Dataset(path) as d:
        a = np.asarray(d["aicen"][:], float).sum(0)
    aice.append((label, a))
    ext = [tarea[tmask & s & (a >= 0.15)].sum() / 1e12 for s in (lat > 0, lat < 0)]
    are = [(a * tarea)[tmask & s].sum() / 1e12 for s in (lat > 0, lat < 0)]
    print(f"{label:24s}  {ext[0]:6.3f} / {ext[1]:6.3f}        {are[0]:6.3f} / {are[1]:6.3f}")

ncol = 5
nrow = -(-len(aice) // ncol)
cm = plt.get_cmap("turbo").copy()
cm.set_bad((0, 0, 0, 0))
land = mcolors.ListedColormap(["#8a8a80"])
for h, (_, fname, hname) in HEMI.items():
    landimg = raster(np.where(tmask, np.nan, 1.0), h)
    edge0 = raster(np.where(tmask, aice[0][1], np.nan), h)
    fig, ax = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 4.2 * nrow + 0.6))
    ax = np.atleast_2d(ax)
    for k, a in enumerate(ax.ravel()):
        a.set_xticks([])
        a.set_yticks([])
        if k >= len(aice):
            a.axis("off")
            continue
        label, f = aice[k]
        a.imshow(landimg, origin="lower", cmap=land, interpolation="nearest")
        im = a.imshow(raster(np.where(tmask & (f > 0), f, np.nan), h), origin="lower", cmap=cm,
                      vmin=0, vmax=1, interpolation="nearest")
        a.contour(edge0, levels=[0.15], colors="magenta", linewidths=1.0)
        a.set_title(label, fontsize=10)
    fig.colorbar(im, ax=ax.ravel().tolist(), shrink=0.6, label="ice concentration")
    fig.suptitle(f"{hname}: ice concentration each day (magenta: aice = 0.15 at the start)",
                 fontsize=12)
    fig.savefig(os.path.join(outdir, f"daily_aice_{fname}.png"), dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(os.path.join(outdir, f"daily_aice_{fname}.png"))


# one frame per restart, both hemispheres, fixed size (no tight bounding box) so frames align
fdir = os.path.join(outdir, "frames")
os.makedirs(fdir, exist_ok=True)
landimg = {h: raster(np.where(tmask, np.nan, 1.0), h) for h in HEMI}
edge0 = {h: raster(np.where(tmask, aice[0][1], np.nan), h) for h in HEMI}
for k, (label, f) in enumerate(aice):
    fig, ax = plt.subplots(1, 2, figsize=(12, 6.2))
    fig.subplots_adjust(left=0.02, right=0.88, bottom=0.03, top=0.88, wspace=0.05)
    for a, h in zip(ax, HEMI):
        a.imshow(landimg[h], origin="lower", cmap=land, interpolation="nearest")
        im = a.imshow(raster(np.where(tmask & (f > 0), f, np.nan), h), origin="lower", cmap=cm,
                      vmin=0, vmax=1, interpolation="nearest")
        a.contour(edge0[h], levels=[0.15], colors="magenta", linewidths=1.0)
        a.set_xticks([])
        a.set_yticks([])
        a.set_title(HEMI[h][2], fontsize=12)
    cax = fig.add_axes([0.90, 0.12, 0.02, 0.68])
    fig.colorbar(im, cax=cax, label="ice concentration")
    fig.suptitle(f"Ice concentration, {label}   (magenta: aice = 0.15 at the start)",
                 fontsize=13)
    fig.savefig(os.path.join(fdir, f"aice_{k:02d}.png"), dpi=110)
    plt.close(fig)
print(f"{len(aice)} frames in {fdir}")
