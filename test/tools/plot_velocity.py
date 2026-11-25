#!/usr/bin/env python3
"""Ice velocity of a cycle replay against CICE at +9 h: speed and drift arrows of CICE and of the
model, and the magnitude of their vector difference, Arctic and Antarctic.

Usage: plot_velocity.py <comroot> <cycle YYYYMMDDHH> <rundir> <config> <out.png>
"""
import datetime as dt
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4
import numpy as np

comroot, cycle, rundir, cfg, out = sys.argv[1:6]
cyc = dt.datetime.strptime(cycle, "%Y%m%d%H")
hh = cyc.strftime("%H")
t = cyc + dt.timedelta(hours=9)
hist = os.path.join(comroot, f"gdas.{cyc:%Y%m%d}", hh, "model/ice/history",
                    f"gdas.t{hh}z.inst.f009.nc")
with netCDF4.Dataset(hist) as d:
    uc = np.ma.filled(d["uvel_h"][0].astype(float), np.nan)
    vc = np.ma.filled(d["vvel_h"][0].astype(float), np.nan)
    lat = d["ULAT"][:].astype(float)
    lon = d["ULON"][:].astype(float)
    angle = d["ANGLE"][:].astype(float)
with netCDF4.Dataset(os.path.join(rundir, f"{cycle}_{cfg}.{t:%Y-%m-%d}-{t.hour * 3600:05d}.nc")) as d:
    um, vm, mask = d["uvel"][:], d["vvel"][:], d["iceumask"][:] > 0.5


def east_north(u, v):
    return u * np.cos(angle) - v * np.sin(angle), u * np.sin(angle) + v * np.cos(angle)


def project(hemi, sel, e, n):
    """Polar view: x, y of the points and the display components of (east, north)."""
    rho = 90 - np.abs(lat[sel])
    th = np.radians(lon[sel]) * (1 if hemi == "N" else -1)
    x, y = rho * np.cos(th), rho * np.sin(th)
    if hemi == "N":   # north points to the pole, east counter-clockwise
        vx = -e[sel] * np.sin(th) - n[sel] * np.cos(th)
        vy = e[sel] * np.cos(th) - n[sel] * np.sin(th)
    else:             # north points away from the pole, east clockwise
        vx = e[sel] * np.sin(th) + n[sel] * np.cos(th)
        vy = -e[sel] * np.cos(th) + n[sel] * np.sin(th)
    return x, y, vx, vy


ec, nc = east_north(uc, vc)
em, nm = east_north(um, vm)
fig, axes = plt.subplots(2, 3, figsize=(16, 10.5))
for r, hemi in enumerate(("N", "S")):
    sel = mask & np.isfinite(uc) & (np.abs(uc) + np.abs(vc) > 0) & ((lat > 0) if hemi == "N" else (lat < 0))
    every = np.zeros(sel.shape, bool)
    every[::12, ::12] = True
    for k, (name, e, n) in enumerate((("CICE", ec, nc), (cfg, em, nm))):
        ax = axes[r, k]
        x, y, vx, vy = project(hemi, sel, e, n)
        sp = np.hypot(vx, vy)
        sc = ax.scatter(x, y, c=sp, s=0.08, cmap="viridis", vmin=0, vmax=0.4, rasterized=True)
        xa, ya, ua, va = project(hemi, sel & every, e, n)
        ax.quiver(xa, ya, ua, va, scale=6, width=0.0018, color="white", alpha=0.85)
        ax.set_title(f"{name} ice velocity, {t:%Y-%m-%d %HZ} ({hemi})")
        fig.colorbar(sc, ax=ax, shrink=0.75, label="speed (m/s)")
    ax = axes[r, 2]
    x, y, _, _ = project(hemi, sel, em - ec, nm - nc)
    diff = np.hypot(em - ec, nm - nc)[sel]
    sc = ax.scatter(x, y, c=diff, s=0.08, cmap="magma_r", vmin=0, vmax=0.1, rasterized=True)
    ax.set_title(f"|{cfg} − CICE|, RMS {np.sqrt((diff ** 2).mean()):.3f} m/s")
    fig.colorbar(sc, ax=ax, shrink=0.75, label="m/s")
for ax in axes.flat:
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle(f"Cycle {cycle}: {cfg} replay from {cyc + dt.timedelta(hours=3):%Y-%m-%d %HZ}, "
             f"6 h of model time")
fig.tight_layout()
fig.savefig(out, dpi=90)
print(out)
