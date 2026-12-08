#!/usr/bin/env python3
"""Animation of ice concentration in the analytic-forcing forecasts (M6).

Usage: animate_forecast.py <rundir> <grid history file> <initial restart> <out.gif>
                           [--model mevp] [--cice gfs]

One frame per restart (every 6 h on the clock, and the start): this model, CICE and their
difference, Arctic and Antarctic, on polar projections.
"""
import argparse
import datetime as dt
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

p = argparse.ArgumentParser()
p.add_argument("rundir")
p.add_argument("gridfile")
p.add_argument("initial")
p.add_argument("out")
p.add_argument("--model", default="mevp")
p.add_argument("--cice", default="gfs")
a = p.parse_args()

with netCDF4.Dataset(a.gridfile) as d:
    lat = d["TLAT"][:].astype(float).filled(0.0)
    lon = d["TLON"][:].astype(float).filled(0.0)
    tmask = d["tmask"][:].astype(float).filled(0.0) > 0.5


def aice(path):
    with netCDF4.Dataset(path) as d:
        return np.asarray(d["aicen"][:].sum(0), float)


stamps = sorted(re.search(r"(\d{4}-\d\d-\d\d-\d{5})\.nc$", f).group(1)
                for f in glob.glob(os.path.join(a.rundir, f"cice_{a.cice}/restart/iced.*.nc")))
when = lambda s: dt.datetime.strptime(s[:10], "%Y-%m-%d") + dt.timedelta(seconds=int(s[11:]))
a0 = aice(a.initial)
t0 = when(stamps[0]) - dt.timedelta(hours=3)
frames = [(t0, a0, a0)] + [(when(s), aice(os.path.join(a.rundir, f"analytic_{a.model}.{s}.nc")),
                            aice(os.path.join(a.rundir, f"cice_{a.cice}/restart/iced.{s}.nc")))
                           for s in stamps]

from scipy.spatial import cKDTree

# Nearest-cell raster on a polar stereographic image of each hemisphere (crisper than scatter
# points once the GIF palette is applied). Land and pixels far from any ocean cell are blank.
NPIX = 420
HEMI = {"N": 55.0, "S": -52.0}
xyz = lambda la, lo: np.stack([np.cos(np.radians(la)) * np.cos(np.radians(lo)),
                               np.cos(np.radians(la)) * np.sin(np.radians(lo)),
                               np.sin(np.radians(la))], -1)
pick = {}
for h, edge in HEMI.items():
    sgn = 1 if h == "N" else -1
    sel = np.flatnonzero(((sgn * lat) > abs(edge) - 3) & tmask)
    tree = cKDTree(xyz(lat.ravel()[sel], lon.ravel()[sel]))
    R = 2 * np.tan(np.radians(90 - abs(edge)) / 2)
    g = np.linspace(-R, R, NPIX)
    X, Y = np.meshgrid(g, g)
    plat = sgn * (90 - np.degrees(2 * np.arctan(np.hypot(X, Y) / 2)))
    plon = np.degrees(np.arctan2(sgn * Y, X))
    dist, idx = tree.query(xyz(plat, plon).reshape(-1, 3))
    ok = (dist < np.radians(0.3)) & (np.hypot(X, Y).ravel() <= R)
    pick[h] = (sel[idx], ok)


def raster(field, h):
    cells, ok = pick[h]
    img = np.full(ok.size, np.nan)
    img[ok] = field.ravel()[cells[ok]]
    return img.reshape(NPIX, NPIX)


names = {"mevp": "this model, mEVP", "freedrift": "this model, free drift",
         "mevp_mpdata": "this model, mEVP + MPDATA"}
cols = [(names.get(a.model, a.model), "turbo", 0, 1),
        (f"CICE {a.cice.upper() if a.cice == 'gfs' else a.cice}", "turbo", 0, 1),
        ("difference (model - CICE)", "seismic", -0.1, 0.1)]
fig, ax = plt.subplots(2, 3, figsize=(13, 8.6))
ims = {}
for r, h in enumerate(HEMI):
    for c, (title, cmap, lo, hi) in enumerate(cols):
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad("0.55")
        im = ax[r, c].imshow(np.zeros((NPIX, NPIX)), origin="lower", cmap=cm, vmin=lo, vmax=hi,
                             interpolation="nearest")
        ax[r, c].set_xticks([])
        ax[r, c].set_yticks([])
        ax[r, c].set_title(f"{title}, {'Arctic' if h == 'N' else 'Antarctic'}", fontsize=10)
        fig.colorbar(im, ax=ax[r, c], shrink=0.75, label="aice" if c < 2 else "aice difference")
        ims[h, c] = im
sup = fig.suptitle("", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.95))


def draw(i):
    t, m, ref = frames[i]
    diff = np.where((m > 0.01) | (ref > 0.01), m - ref, 0.0)
    for h in HEMI:
        for c, v in enumerate((m, ref, diff)):
            ims[h, c].set_data(raster(v, h))
    lead = (t - t0).total_seconds() / 3600
    sup.set_text(f"Ice concentration, analytic forcing: {t:%Y-%m-%d %H}Z (+{lead:.0f} h)")
    return list(ims.values()) + [sup]


anim = FuncAnimation(fig, draw, frames=len(frames), blit=False)
anim.save(a.out, writer=PillowWriter(fps=1.5), dpi=90)
print(a.out)
