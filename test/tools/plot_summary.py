#!/usr/bin/env python3
"""Summary figures of the validation: scorecard of the GFS-cycle replays, timing, and the
test-grid evidence (mEVP convergence, M1 columns against icedrv, rotation across the fold).

Usage: plot_summary.py <rundir> <build_test_dir> <outdir>
"""
import glob
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4
import numpy as np

rundir, testdir, outdir = sys.argv[1:4]
os.makedirs(outdir, exist_ok=True)
cycles = ["2026042518", "2026050318", "2026050812", "2026051212"]
configs = ["persistence", "columns", "freedrift", "mevp"]
colors = {"persistence": "#9e9e9e", "columns": "#4c78a8", "freedrift": "#f58518",
          "mevp": "#54a24b"}

# ------------------------------------------------------------------------------- scorecard
data = [json.load(open(os.path.join(rundir, f"{c}_compare.json"))) for c in cycles]
metrics = [("aice", "rms", "aice RMS difference"), ("hi", "rms", "hi RMS difference (m)"),
           ("Tsfc", "rms", "Tsfc RMS difference (K)"),
           ("velocity", "rms_vector_diff", "velocity RMS difference (m/s)"),
           ("edge", "displacement_km", "ice-edge displacement (km)")]
fig, axes = plt.subplots(2, len(metrics), figsize=(4 * len(metrics), 7.5))
for r, hemi in enumerate(("north", "south")):
    for k, (q, key, label) in enumerate(metrics):
        ax = axes[r, k]
        for j, cfg in enumerate(configs):
            vals = []
            for lead in ("+6h", "+9h"):
                x = [d["leads"][lead][cfg][hemi][q].get(key, np.nan) for d in data]
                vals.append((np.nanmean(x), np.nanmin(x), np.nanmax(x)))
            pos = np.arange(2) + (j - 1.5) * 0.2
            mean = np.array([v[0] for v in vals])
            err = np.array([[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]])
            ax.bar(pos, mean, 0.2, color=colors[cfg], label=cfg, yerr=err, capsize=2)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["+6 h", "+9 h"])
        ax.set_title(f"{label}\n{hemi}", fontsize=10)
axes[0, 0].legend(fontsize=8)
fig.suptitle("Replays of 4 GFS cycles against CICE: mean over cycles (bars: min–max)")
fig.tight_layout()
fig.savefig(os.path.join(outdir, "scorecard.png"), dpi=90)

# ------------------------------------------------------------------------------- timing
def step_seconds(log):
    m = re.search(r"OOPS_STATS icemodel::IceModel::step\s+:\s+([0-9.]+)", open(log).read())
    return float(m.group(1)) / 1000.0 if m else np.nan


fig, axes = plt.subplots(1, 2, figsize=(11, 4))
tasks = [24, 48, 96]
st = [step_seconds(os.path.join(rundir, f"2026050318_mevp_np{n}.log")) for n in tasks]
wall = []
for n in tasks:
    m = re.search(rf"np {n} ([0-9.]+) s wall", open(os.path.join(rundir, "timing.log")).read())
    wall.append(float(m.group(1)) if m else np.nan)
axes[0].plot(tasks, wall, "o-", label="total wall time")
axes[0].plot(tasks, st, "s-", label="model steps")
axes[0].set_xlabel("MPI tasks")
axes[0].set_ylabel("seconds for a 6-h replay")
axes[0].set_xticks(tasks)
axes[0].legend()
axes[0].set_title("mEVP (N = 120), cycle 2026-05-03 18Z, one node\n96 tasks share cores")
cfgs = ["columns", "freedrift", "mevp", "mevp_n1000"]
vals = [step_seconds(os.path.join(rundir, f"2026050318_{c}.log")) for c in cfgs]
axes[1].bar(cfgs, vals, color=["#4c78a8", "#f58518", "#54a24b", "#2e7d32"])
axes[1].set_ylabel("model steps, 6 h (s), 48 tasks")
axes[1].set_title("Cost by configuration\n(two runs sharing the node)")
fig.tight_layout()
fig.savefig(os.path.join(outdir, "timing.png"), dpi=90)

# ------------------------------------------------------------------------------- mEVP convergence
out = os.path.join(testdir, "output")


def uv(path):
    with netCDF4.Dataset(path) as d:
        return d["uvel"][:], d["vvel"][:]


def maxdiff(a, b):
    ua, va = uv(a)
    ub, vb = uv(b)
    return float(np.max(np.hypot(ua - ub, va - vb)))


pairs = {30: [(250, os.path.join(out, "icemodel_m4_mevp_n250.2021-01-01-03600.nc"),
               os.path.join(out, "icemodel_m4_mevp_n500.2021-01-01-03600.nc")),
              (500, os.path.join(out, "mevp_a30_n500.2021-01-01-03600.nc"),
               os.path.join(out, "mevp_a30_n1000.2021-01-01-03600.nc"))],
         100: [(1000, os.path.join(out, "mevp_a100_n1000.2021-01-01-03600.nc"),
                os.path.join(out, "mevp_a100_n2000.2021-01-01-03600.nc"))],
         300: [(120, os.path.join(out, "mevp_a300_n120.2021-01-01-03600.nc"),
                os.path.join(out, "mevp_a300_n240.2021-01-01-03600.nc")),
               (1000, os.path.join(out, "mevp_a300_n1000.2021-01-01-03600.nc"),
                os.path.join(out, "mevp_a300_n2000.2021-01-01-03600.nc"))]}
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for alpha, pts in pairs.items():
    ns = [p[0] for p in pts if os.path.exists(p[1]) and os.path.exists(p[2])]
    ds = [maxdiff(p[1], p[2]) for p in pts if os.path.exists(p[1]) and os.path.exists(p[2])]
    ax.semilogy(ns, ds, "o-", label=f"α = β = {alpha}")
    nn = np.linspace(100, 2000, 50)
    ax.semilogy(nn, ds[0] * ((1 - 1 / alpha) ** (nn - ns[0])), ":", color=ax.lines[-1].get_color())
ax.set_ylim(1e-10, 1.0)
ax.axhline(1e-4, color="k", lw=0.8, ls="--")
ax.text(1500, 1.3e-4, "plan: 1e-4 m/s", fontsize=8)
ax.set_xlabel("mEVP iterations N")
ax.set_ylabel("max |u(N) − u(2N)| after 1 h (m/s)")
ax.set_title("mEVP convergence on the test grid\n(dotted: (1 − 1/α)^N decay)")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(outdir, "mevp_convergence.png"), dpi=90)

# ------------------------------------------------------------------------------- M1 columns
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for r, season in enumerate(("winter", "summer")):
    case = os.path.join(testdir, f"m1_{season}")
    ref = glob.glob(os.path.join(case, "restart", "iced.*.nc"))[0]
    with netCDF4.Dataset(os.path.join(case, "iced_in.nc")) as d0, netCDF4.Dataset(ref) as dr, \
            netCDF4.Dataset(os.path.join(case, "icemodel_out.nc")) as dm:
        cols = np.arange(1, d0.dimensions["ni"].size + 1)
        for k, (v, label, scale) in enumerate((("vicen", "change of ice volume (cm)", 100.0),
                                               ("aicen", "change of ice area", 1.0),
                                               ("vsnon", "change of snow volume (cm)", 100.0))):
            ax = axes[r, k]
            x0 = d0[v][:].sum(0)
            ax.bar(cols - 0.2, scale * (dr[v][:].sum(0) - x0), 0.4, label="icedrv", color="#bbbbbb")
            ax.bar(cols + 0.2, scale * (dm[v][:].sum(0) - x0), 0.4, label="icemodel",
                   color="#4c78a8")
            ax.axhline(0, color="k", lw=0.5)
            ax.set_title(f"{season}: {label}, 9 h", fontsize=10)
            ax.set_xlabel("column")
            d = float(np.max(np.abs(dm[v][:] - dr[v][:])))
            ax.text(0.02, 0.92, f"max |icemodel − icedrv| = {d:g}", transform=ax.transAxes,
                    fontsize=8)
axes[0, 0].legend(fontsize=8)
fig.suptitle("M1: 20 columns (column 4 is icedrv's land column), same input, 108 steps of 300 s")
fig.tight_layout()
fig.savefig(os.path.join(outdir, "m1_columns.png"), dpi=90)

# ------------------------------------------------------------------------------- rotation
gs = netCDF4.Dataset(os.path.join(testdir, "data/mom6/soca_gridspec.72x35x25.nc"))
lat, lon, wet = gs["lat"][0], gs["lon"][0], gs["mask2d"][0]


def xyz(lo, la):
    lo, la = np.radians(lo), np.radians(la)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


c = xyz(170.0, 72.0)
dist = 6371.229 * np.arccos(np.clip((xyz(lon, lat) * c[:, None, None]).sum(0), -1, 1))
a0 = np.where(wet > 0.5, 0.05 + 0.85 * np.exp(-(dist / 1200.0) ** 2), np.nan)
with netCDF4.Dataset(os.path.join(out, "icemodel_m3_rotation_np1.nc")) as d:
    a1 = np.where(wet > 0.5, d["aicen"][0], np.nan)
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
for ax, a, title in ((axes[0], a0, "initial"), (axes[1], a1, "after 1100 steps (3.8 days)")):
    s = lat > 30
    rho = 90 - lat[s]
    th = np.radians(lon[s])
    sc = ax.scatter(rho * np.cos(th), rho * np.sin(th), c=a[s], s=120, marker="s",
                    cmap="Blues_r", vmin=0, vmax=0.9)
    f = (np.arange(lat.shape[0])[:, None] == lat.shape[0] - 1) & np.ones_like(lat, bool)
    ax.plot(((90 - lat) * np.cos(np.radians(lon)))[f], ((90 - lat) * np.sin(np.radians(lon)))[f],
            "r.", ms=3, label="fold row")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"aice, {title}")
    fig.colorbar(sc, ax=ax, shrink=0.8)
axes[0].legend(loc="lower left", fontsize=8)
js = json.load(open(os.path.join(out, "icemodel_m3_rotation_np12.json")))
fig.suptitle("Solid-body rotation across the tripole fold (test grid, north of 30N): "
             f"area change {js['area_rel_change']:.1e}, seam ratio {js['seam_ratio']:.2f}")
fig.tight_layout()
fig.savefig(os.path.join(outdir, "rotation.png"), dpi=90)
print("figures in", outdir)
