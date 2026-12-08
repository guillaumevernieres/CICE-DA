#!/usr/bin/env python3
"""Figures of the analytic-forcing forecasts (M6).

Usage: plot_forecast.py <rundir> <grid history file> <outdir>

  forecast_scores.png   compare_forecast.py statistics against lead time, by hemisphere
  forecast_totals.png   ice extent and volume of every run against lead time
  forecast_maps.png     concentration differences and ice speed at the end of the forecast
  forecast_forcing.png  the analytic forcing in the middle of the forecast (polar maps)
"""
import datetime as dt
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4
import numpy as np

rundir, gridfile, outdir = sys.argv[1:4]
os.makedirs(outdir, exist_ok=True)
res = json.load(open(os.path.join(rundir, "compare.json")))
with netCDF4.Dataset(gridfile) as d:
    lat = d["TLAT"][:].astype(float).filled(0.0)
    lon = d["TLON"][:].astype(float).filled(0.0)
    tmask = d["tmask"][:].astype(float).filled(0.0) > 0.5

times = [dt.datetime.strptime(s[:10], "%Y-%m-%d") + dt.timedelta(seconds=int(s[11:]))
         for s in res["times"]]
t0 = None
for line in open(os.path.join(rundir, "analytic_mevp.yaml")):
    if line.strip().startswith("date:") and t0 is None:
        t0 = dt.datetime.strptime(line.split()[1], "%Y-%m-%dT%H:%M:%SZ")
lead = np.array([(t - t0).total_seconds() / 3600.0 for t in times])

PAIRS = {"columns-thermo": ("columns vs CICE thermo", "C2", "-"),
         "mevp-matched": ("mEVP vs CICE matched", "C0", "-"),
         "mevp-gfs": ("mEVP vs CICE GFS", "C1", "-"),
         "mevp_mpdata-gfs": ("mEVP + MPDATA vs CICE GFS", "C4", "-"),
         "freedrift-gfs": ("free drift vs CICE GFS", "C3", "-"),
         "matched-gfs": ("CICE matched vs CICE GFS", "k", "--"),
         "persistence-gfs": ("persistence vs CICE GFS", "0.6", ":")}


def series(pair, hemi, *keys):
    out = []
    for r in res["pairs"][pair]:
        x = r[hemi] if r else None
        for k in keys:
            x = x.get(k) if isinstance(x, dict) else None
        out.append(np.nan if x is None else x)
    return np.array(out, dtype=float)


metrics = [("aice RMS", ("aice", "rms")), ("hi RMS (m)", ("hi", "rms")),
           ("hs RMS (m)", ("hs", "rms")), ("ice-edge displacement (km)", ("edge", "displacement_km")),
           ("velocity RMS difference (m/s)", ("velocity", "rms_vector_diff")),
           ("velocity correlation", ("velocity", "corr"))]
fig, ax = plt.subplots(2, len(metrics), figsize=(4 * len(metrics), 7.5), sharex=True)
for r, hemi in enumerate(("north", "south")):
    for c, (title, keys) in enumerate(metrics):
        for pair, (label, color, ls) in PAIRS.items():
            if pair not in res["pairs"]:
                continue
            y = series(pair, hemi, *keys)
            if np.all(np.isnan(y)):
                continue
            ax[r, c].plot(lead, y, ls, color=color, marker="o", ms=3, label=label)
        ax[r, c].set_title(f"{title}, {hemi}", fontsize=10)
        ax[r, c].grid(alpha=0.3)
        if r == 1:
            ax[r, c].set_xlabel("lead (h)")
ax[0, 0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(outdir, "forecast_scores.png"), dpi=90)

RUNS = {"persistence": ("0.6", ":"), "thermo": ("C2", "--"), "columns": ("C2", "-"),
        "gfs": ("C1", "--"), "matched": ("C0", "--"), "mevp": ("C0", "-"),
        "freedrift": ("C3", "-"), "mevp_mpdata": ("C4", "-")}
fig, ax = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True)
for r, hemi in enumerate(("north", "south")):
    for c, (k, title) in enumerate((("extent", "extent (1e6 km2)"), ("ice_volume", "ice volume (km3)"),
                                    ("snow_volume", "snow volume (km3)"))):
        for run, (color, ls) in RUNS.items():
            if run not in res["totals"]:
                continue
            y = np.array([x[hemi][k] if x else np.nan for x in res["totals"][run]])
            if np.all(np.isnan(y)):
                continue
            label = {"persistence": "persistence", "thermo": "CICE thermo", "gfs": "CICE GFS",
                     "matched": "CICE matched", "mevp_mpdata": "model mevp + MPDATA"}.get(run, "model " + run)
            ax[r, c].plot(lead, y, ls, color=color, marker="o", ms=3, label=label)
        ax[r, c].set_title(f"{title}, {hemi}", fontsize=10)
        ax[r, c].grid(alpha=0.3)
        if r == 1:
            ax[r, c].set_xlabel("lead (h)")
ax[0, 0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(outdir, "forecast_totals.png"), dpi=90)


def polar(ax, field, hemi, cmap, vmin, vmax, sel, title):
    s = ((lat > 45) if hemi == "N" else (lat < -50)) & sel & np.isfinite(field)
    rho = 90 - np.abs(lat[s])
    ang = np.radians(lon[s]) * (1 if hemi == "N" else -1)
    sc = ax.scatter(rho * np.cos(ang), rho * np.sin(ang), c=field[s], s=0.05, cmap=cmap,
                    vmin=vmin, vmax=vmax, rasterized=True)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)
    plt.colorbar(sc, ax=ax, shrink=0.7)


def fields(path):
    with netCDF4.Dataset(path) as d:
        a = d["aicen"][:].sum(0)
        return {"aice": np.asarray(a, float), "hi": np.asarray(d["vicen"][:].sum(0), float),
                "speed": np.hypot(d["uvel"][:], d["vvel"][:]),
                "umask": d["iceumask"][:] > 0.5}


st = res["times"][-1]
f = {"gfs": fields(os.path.join(rundir, "cice_gfs/restart", f"iced.{st}.nc")),
     "matched": fields(os.path.join(rundir, "cice_matched/restart", f"iced.{st}.nc")),
     "mevp": fields(os.path.join(rundir, f"analytic_mevp.{st}.nc")),
     "freedrift": fields(os.path.join(rundir, f"analytic_freedrift.{st}.nc"))}
cols = [("CICE GFS aice", f["gfs"]["aice"], "turbo", 0, 1, None),
        ("mEVP - CICE matched, aice", f["mevp"]["aice"] - f["matched"]["aice"], "seismic", -0.1, 0.1, None),
        ("mEVP - CICE GFS, aice", f["mevp"]["aice"] - f["gfs"]["aice"], "seismic", -0.1, 0.1, None),
        ("CICE matched - GFS, aice", f["matched"]["aice"] - f["gfs"]["aice"], "seismic", -0.1, 0.1, None),
        ("CICE GFS speed (m/s)", f["gfs"]["speed"], "turbo", 0, 0.5, "gfs"),
        ("mEVP speed (m/s)", f["mevp"]["speed"], "turbo", 0, 0.5, "mevp")]
mp = os.path.join(rundir, f"analytic_mevp_mpdata.{st}.nc")
if os.path.exists(mp):
    f["mevp_mpdata"] = fields(mp)
    cols.insert(3, ("mEVP + MPDATA - CICE GFS, aice", f["mevp_mpdata"]["aice"] - f["gfs"]["aice"],
                    "seismic", -0.1, 0.1, None))
fig, ax = plt.subplots(2, len(cols), figsize=(4.2 * len(cols), 8.5))
ice = (f["gfs"]["aice"] > 0.01) | (f["mevp"]["aice"] > 0.01)
for r, hemi in enumerate(("N", "S")):
    for c, (title, v, cmap, lo, hi_, um) in enumerate(cols):
        sel = f[um]["umask"] if um else (ice & tmask)
        polar(ax[r, c], v, hemi, cmap, lo, hi_, sel, f"{title}\n+{lead[-1]:.0f} h, {hemi}H")
fig.tight_layout()
fig.savefig(os.path.join(outdir, "forecast_maps.png"), dpi=90)

# forcing in the middle of the forecast
tm = t0 + dt.timedelta(hours=3 * int(lead[-1] / 6))
with netCDF4.Dataset(os.path.join(rundir, "forcing", "model",
                                  f"analytic.{tm:%Y-%m-%d}-{tm.hour * 3600:05d}.nc")) as d:
    F = {k: np.asarray(d[k][0], float) for k in ("Tair", "uatm", "vatm", "fsw", "flw", "fprecip", "uocn", "vocn")}
cols = [("Tair (C)", F["Tair"] - 273.15, "coolwarm", -25, 5),
        ("wind speed (m/s)", np.hypot(F["uatm"], F["vatm"]), "turbo", 0, 20),
        ("fsw, 3-h mean (W/m2)", F["fsw"], "turbo", 0, 600),
        ("flw (W/m2)", F["flw"], "turbo", 150, 320),
        ("precipitation (mm/day)", F["fprecip"] * 86400, "turbo", 0, 8),
        ("ocean current (m/s)", np.hypot(F["uocn"], F["vocn"]), "turbo", 0, 0.1)]
fig, ax = plt.subplots(2, len(cols), figsize=(4.2 * len(cols), 8.5))
for r, hemi in enumerate(("N", "S")):
    for c, (title, v, cmap, lo, hi_) in enumerate(cols):
        polar(ax[r, c], v, hemi, cmap, lo, hi_, tmask, f"{title}\n{tm:%m-%d %H}Z, {hemi}H")
fig.tight_layout()
fig.savefig(os.path.join(outdir, "forecast_forcing.png"), dpi=90)
print(outdir)
