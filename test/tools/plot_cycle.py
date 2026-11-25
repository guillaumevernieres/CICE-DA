#!/usr/bin/env python3
"""Figure of a cycle replay at +9 h against the CICE history: concentration differences
(model - CICE) for each configuration and hemisphere, and ice speed model vs CICE.

Usage: plot_cycle.py <comroot> <cycle YYYYMMDDHH> <rundir> <configs,...> <out.png>
"""
import datetime as dt
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4
import numpy as np

comroot, cycle, rundir, configs, out = sys.argv[1:6]
configs = configs.split(",")
cyc = dt.datetime.strptime(cycle, "%Y%m%d%H")
hh = cyc.strftime("%H")
cdir = os.path.join(comroot, f"gdas.{cyc:%Y%m%d}", hh)
t = cyc + dt.timedelta(hours=9)
t0 = cyc + dt.timedelta(hours=3)

with netCDF4.Dataset(os.path.join(cdir, "model/ice/history", f"gdas.t{hh}z.inst.f009.nc")) as d:
    aice_c = np.ma.filled(d["aice_h"][0].astype(float), np.nan)
    u_c = np.ma.filled(d["uvel_h"][0].astype(float), np.nan)
    v_c = np.ma.filled(d["vvel_h"][0].astype(float), np.nan)
    lat = d["TLAT"][:].astype(float)
    lon = d["TLON"][:].astype(float)


def model(cfg):
    if cfg == "persistence":
        path = os.path.join(cdir, "model/ice/restart", f"{t0:%Y%m%d.%H%M%S}.cice_model.res.nc")
    else:
        path = os.path.join(rundir, f"{cycle}_{cfg}.{t:%Y-%m-%d}-{t.hour * 3600:05d}.nc")
    with netCDF4.Dataset(path) as d:
        return d["aicen"][:].sum(0), d["uvel"][:], d["vvel"][:], d["iceumask"][:]


def polar(ax, field, hemi, cmap, vmin, vmax, sel):
    s = (lat > 40) if hemi == "N" else (lat < -40)
    s &= sel & np.isfinite(field)
    rho = 90 - np.abs(lat[s])
    ang = np.radians(lon[s]) * (1 if hemi == "N" else -1)
    sc = ax.scatter(rho * np.cos(ang), rho * np.sin(ang), c=field[s], s=0.05, cmap=cmap,
                    vmin=vmin, vmax=vmax, rasterized=True)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    return sc


cols = ["persistence"] + configs
fig, axes = plt.subplots(2, len(cols) + 2, figsize=(4.2 * (len(cols) + 2), 8.5))
for r, hemi in enumerate(("N", "S")):
    ice = (aice_c > 0.01)
    sc = polar(axes[r, 0], aice_c, hemi, "Blues_r", 0, 1, ice | (aice_c >= 0))
    axes[r, 0].set_title(f"CICE aice {t:%Y-%m-%d %HZ} ({hemi})")
    fig.colorbar(sc, ax=axes[r, 0], shrink=0.7)
    for k, cfg in enumerate(cols):
        a, u, v, m = model(cfg)
        diff = a - aice_c
        sc = polar(axes[r, k + 1], diff, hemi, "RdBu_r", -0.3, 0.3, ice | (a > 0.01))
        rms = np.sqrt(np.nanmean(diff[(ice | (a > 0.01)) & ((lat > 0) == (hemi == "N"))] ** 2))
        axes[r, k + 1].set_title(f"{cfg} − CICE, RMS {rms:.3f}")
        fig.colorbar(sc, ax=axes[r, k + 1], shrink=0.7)
    # speeds of the last configuration
    a, u, v, m = model(cols[-1])
    sel = (m > 0.5) & np.isfinite(u_c) & ((lat > 0) == (hemi == "N"))
    ax = axes[r, -1]
    ax.plot(np.hypot(u_c[sel], v_c[sel]), np.hypot(u[sel], v[sel]), ",", alpha=0.3)
    lim = max(0.5, float(np.nanpercentile(np.hypot(u_c[sel], v_c[sel]), 99.5)))
    ax.plot([0, lim], [0, lim], "k--", lw=0.8)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("CICE speed (m/s)")
    ax.set_ylabel(f"{cols[-1]} speed (m/s)")
    ax.set_title(f"ice speed, {hemi}")
fig.suptitle(f"Cycle {cycle}: replay from {t0:%Y-%m-%d %HZ}, +6 h of model time")
fig.tight_layout()
fig.savefig(out, dpi=90)
print(out)
