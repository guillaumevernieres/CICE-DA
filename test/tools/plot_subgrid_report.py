#!/usr/bin/env python3
"""Figures of the grid, decomposition and load balance (M8) and of the full-physics comparison
with CICE (M6/M7), for the report page.

Usage: plot_subgrid_report.py <grid history file> <initial restart> <decomposition prefix>
                              <full-grid log> <subgrid log> <run48 dir> <outdir>

  grid.png           the tripolar grid: index space and the northern fold
  decomposition.png  task of every cell, i-JEDI ocean decomposition vs ice subgrid
  load.png           cells and ice cells per task, both decompositions
  timing.png         phase times (max and mean over tasks), 48-h MPDATA forecast
  maps_aice.png      concentration at +48 h: this model, CICE, difference (symmetric log scale)
  maps_hi.png        same for ice thickness
  scores.png         differences against lead time
  totals.png         extent and volume against lead time
"""
import glob
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import netCDF4
import numpy as np
from scipy.spatial import cKDTree

gridfile, restart0, prefix, logfull, logsub, rundir, outdir = sys.argv[1:8]
os.makedirs(outdir, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.dpi": 110})

with netCDF4.Dataset(gridfile) as d:
    lat = d["TLAT"][:].astype(float).filled(0.0)
    lon = d["TLON"][:].astype(float).filled(0.0)
    tmask = d["tmask"][:].astype(float).filled(0.0) > 0.5
nj, ni = lat.shape
with netCDF4.Dataset(restart0) as d:
    aice0 = np.asarray(d["aicen"][:], float).sum(0)


def save(fig, name):
    fig.savefig(os.path.join(outdir, name), dpi=110, bbox_inches="tight")
    plt.close(fig)


# --- polar rasters (nearest cell on a polar stereographic image) ---------------------------
NPIX = 520
HEMI = {"N": 52.0, "S": -50.0}
xyz = lambda la, lo: np.stack([np.cos(np.radians(la)) * np.cos(np.radians(lo)),
                               np.cos(np.radians(la)) * np.sin(np.radians(lo)),
                               np.sin(np.radians(la))], -1)
pick = {}
for h, edge in HEMI.items():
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


def raster(field, h, mask=None):
    cells, ok = pick[h]
    f = np.where(tmask if mask is None else mask, field, np.nan).ravel()
    img = np.full(ok.size, np.nan)
    img[ok] = f[cells[ok]]
    return img.reshape(NPIX, NPIX)


def land_img(h):
    cells, ok = pick[h]
    img = np.full(ok.size, np.nan)
    img[ok] = np.where(tmask.ravel()[cells[ok]], np.nan, 1.0)
    return img.reshape(NPIX, NPIX)


LAND = mcolors.ListedColormap(["#8a8a80"])


def polar(ax, field, h, cmap, norm, title, mask=None, contour=None):
    cm = plt.get_cmap(cmap).copy() if isinstance(cmap, str) else cmap
    cm.set_bad((0, 0, 0, 0))
    ax.imshow(land_img(h), origin="lower", cmap=LAND, interpolation="nearest")
    im = ax.imshow(raster(field, h, mask), origin="lower", cmap=cm, norm=norm,
                   interpolation="nearest")
    if contour is not None:
        ax.contour(raster(contour, h), levels=[0.15], colors="k", linewidths=0.6)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)
    return im


# --- 1. grid ---------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
ax[0].imshow(np.where(tmask, lat, np.nan), origin="lower", cmap="turbo", aspect="auto",
             interpolation="nearest")
ax[0].set_title(f"Index space: {ni} × {nj} T cells, colour = latitude")
ax[0].set_xlabel("i")
ax[0].set_ylabel("j")
ax[0].axhline(nj - 1, color="k", lw=0.8, ls="--")
ax[0].text(ni * 0.02, nj - 30, "fold row j = nj − 1", fontsize=8)
# northern grid lines on a polar stereographic plane
sgn = 1
R = 2 * np.tan(np.radians(90 - 55) / 2)
rho = 2 * np.tan(np.radians(90 - lat) / 2)
X, Y = rho * np.cos(np.radians(lon)), rho * np.sin(np.radians(lon))
ax[1].imshow(land_img("N"), origin="lower", cmap=LAND, interpolation="nearest",
             extent=(-2 * np.tan(np.radians(19)), 2 * np.tan(np.radians(19)),
                     -2 * np.tan(np.radians(19)), 2 * np.tan(np.radians(19))))
north = lat > 50
for i in range(0, ni, 40):
    s = north[:, i]
    ax[1].plot(X[s, i], Y[s, i], color="#1f5fa8", lw=0.5)
for j in range(0, nj, 20):
    s = north[j, :]
    if s.any():
        ax[1].plot(X[j, s], Y[j, s], color="#c0392b", lw=0.5)
ax[1].plot(X[nj - 1, :], Y[nj - 1, :], color="k", lw=1.4)
ax[1].set_xlim(-R, R)
ax[1].set_ylim(-R, R)
ax[1].set_aspect("equal")
ax[1].set_xticks([])
ax[1].set_yticks([])
ax[1].set_title("North of 55° N: every 40th i line (blue), every 20th j line (red), fold (black)")
save(fig, "grid.png")

# --- 2. decomposition ------------------------------------------------------------------------
def partition(name):
    part = np.full(ni * nj, -1)
    files = glob.glob(f"{prefix}.{name}.*.txt")
    for f in files:
        r = int(f.split(".")[-2])
        g = np.loadtxt(f, dtype=np.int64, ndmin=1)
        part[g - 1] = r
    return part.reshape(nj, ni), len(files)


pfull, ntask = partition("full")
psub, _ = partition("subgrid")
rng = np.random.default_rng(3)
perm = rng.permutation(ntask)
colors = plt.get_cmap("turbo")(np.linspace(0.04, 0.96, ntask))[perm]
TASKS = mcolors.ListedColormap(colors)
tnorm = mcolors.BoundaryNorm(np.arange(-0.5, ntask), ntask)


def pmask(p):
    return np.where(p >= 0, p, np.nan)


fig, ax = plt.subplots(2, 3, figsize=(14, 9.2), gridspec_kw={"width_ratios": [1.5, 1, 1]})
for r, (p, label) in enumerate([(pfull, "i-JEDI decomposition (ocean)"),
                                (psub, "ice subgrid, fringe 8")]):
    a = ax[r, 0]
    a.imshow(np.where(tmask, 0.0, np.nan), origin="lower", aspect="auto",
             cmap=mcolors.ListedColormap(["#e6e6e0"]), interpolation="nearest")
    a.imshow(pmask(p), origin="lower", aspect="auto", cmap=TASKS, norm=tnorm,
             interpolation="nearest")
    a.contour(aice0, levels=[0.15], colors="k", linewidths=0.5)
    a.set_title(f"{label}: index space")
    a.set_xlabel("i")
    a.set_ylabel("j")
    for c, h in enumerate(("N", "S")):
        out = np.where(tmask & (p < 0), 0.0, np.nan)
        b = ax[r, c + 1]
        b.imshow(raster(out, h), origin="lower",
                 cmap=mcolors.ListedColormap(["#e6e6e0"]), interpolation="nearest")
        polar(b, pmask(p), h, TASKS, tnorm, f"{label}, {'Arctic' if h == 'N' else 'Antarctic'}",
              mask=tmask & (p >= 0), contour=aice0)
fig.suptitle(f"Task of every cell, {ntask} tasks (colours shuffled); black: aice = 0.15 at "
             "the start; grey: ocean outside the subgrid", y=0.995)
fig.tight_layout()
save(fig, "decomposition.png")

# --- 3. load per task ------------------------------------------------------------------------
ice = aice0 > 0
rows = []
for p in (pfull, psub):
    cells = np.bincount(p[(p >= 0) & tmask], minlength=ntask)
    icec = np.bincount(p[(p >= 0) & ice], minlength=ntask)
    rows.append((cells, icec))
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
x = np.arange(ntask)
for a, (cells, icec), title in zip(ax, rows, ("i-JEDI decomposition", "ice subgrid")):
    a.bar(x, cells, color="#c9d3df", width=0.8, label="ocean cells")
    a.bar(x, icec, color="#1f5fa8", width=0.8, label="cells with ice")
    a.set_title(f"{title}: ice cells per task, min {icec.min()}, max {icec.max()}")
    a.set_xlabel("task")
    a.grid(axis="y", alpha=0.3)
ax[0].set_ylabel("cells")
ax[0].legend(frameon=False)
fig.tight_layout()
save(fig, "load.png")
load = {"full": {"cells": [int(rows[0][0].min()), int(rows[0][0].max())],
                 "ice": [int(rows[0][1].min()), int(rows[0][1].max())]},
        "sub": {"cells": [int(rows[1][0].min()), int(rows[1][0].max())],
                "ice": [int(rows[1][1].min()), int(rows[1][1].max())]},
        "ntask": ntask}

# --- 4. timing -------------------------------------------------------------------------------
def timing(path):
    t, on = {}, False
    for line in open(path):
        if "IceModel timing" in line:
            on = True
            continue
        if on:
            m = re.match(r"\s*([a-z<>\-: ]+?)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", line)
            if m:
                t[m.group(1).strip()] = tuple(float(m.group(k)) for k in (2, 3, 4))
            elif t and not line.strip().startswith("phase"):
                break
    wall = [float(l.split()[0]) for l in open(path) if l.strip().endswith("s wall")]
    steps = [float(m.group(1)) / 1000 for m in
             (re.search(r"OOPS_STATS icemodel::IceModel::step\s+:\s+([\d.]+)", l)
              for l in open(path)) if m]
    return t, (wall[-1] if wall else None), (steps[0] if steps else None)


tf, wallf, stepf = timing(logfull)
ts, walls, steps_ = timing(logsub)
phases = ["thermodynamics", "radiation", "ridging", "dynamics", "transport", "forcing",
          "columns <-> state", "subgrid copies"]
fig, ax = plt.subplots(figsize=(10, 4))
y = np.arange(len(phases))
for k, (t, col, lab, off) in enumerate([(tf, "#9aa7b5", "i-JEDI decomposition", -0.2),
                                        (ts, "#1f5fa8", "ice subgrid", 0.2)]):
    mx = [t.get(p, (0, 0, 0))[2] for p in phases]
    mn = [t.get(p, (0, 0, 0))[1] for p in phases]
    ax.barh(y + off, mx, height=0.36, color=col, label=f"{lab}: max over tasks")
    ax.plot(mn, y + off, "|", color="k", ms=11, mew=2,
            label="mean over tasks" if k == 1 else None)
ax.set_yticks(y)
ax.set_yticklabels(phases)
ax.invert_yaxis()
ax.set_xlabel("seconds, 48-h forecast (mEVP + MPDATA, 48 tasks × 2 threads)")
ax.grid(axis="x", alpha=0.3)
ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
save(fig, "timing.png")
timing_out = {"full": {"wall": wallf, "steps": stepf, "phases": tf},
              "sub": {"wall": walls, "steps": steps_, "phases": ts}}

# --- 5. maps at +48 h, full physics ----------------------------------------------------------
res = json.load(open(os.path.join(rundir, "compare.json")))
st = res["times"][-1]


def fields(path):
    with netCDF4.Dataset(path) as d:
        return {"aice": np.asarray(d["aicen"][:], float).sum(0),
                "hi": np.asarray(d["vicen"][:], float).sum(0)}


mod = fields(os.path.join(rundir, f"analytic_mevp_mpdata.{st}.nc"))
cic = fields(os.path.join(rundir, "cice_gfs/restart", f"iced.{st}.nc"))
for var, unit, vmax, lin, dmax in [("aice", "", 1.0, 1e-3, 0.3), ("hi", " (m)", 4.0, 1e-3, 1.0)]:
    fig, ax = plt.subplots(2, 3, figsize=(14, 9.4))
    both = (mod["aice"] > 0) | (cic["aice"] > 0)
    for r, h in enumerate(("N", "S")):
        hn = "Arctic" if h == "N" else "Antarctic"
        norm = mcolors.Normalize(0, vmax)
        im = polar(ax[r, 0], mod[var], h, "turbo", norm, f"this model (mEVP + MPDATA), {hn}",
                   mask=tmask & both)
        fig.colorbar(im, ax=ax[r, 0], shrink=0.75, label=var + unit)
        im = polar(ax[r, 1], cic[var], h, "turbo", norm, f"CICE GFS (EVP + remap), {hn}",
                   mask=tmask & both)
        fig.colorbar(im, ax=ax[r, 1], shrink=0.75, label=var + unit)
        dn = mcolors.SymLogNorm(linthresh=lin, vmin=-dmax, vmax=dmax, base=10)
        im = polar(ax[r, 2], mod[var] - cic[var], h, "seismic", dn,
                   f"model − CICE, {hn} (log scale)", mask=tmask & both, contour=cic["aice"])
        ticks = [t for t in (-1, -0.1, -0.01, -0.001, 0, 0.001, 0.01, 0.1, 1) if abs(t) <= dmax]
        cb = fig.colorbar(im, ax=ax[r, 2], shrink=0.75, ticks=ticks,
                          label=f"{var} difference{unit}")
        cb.ax.set_yticklabels([f"{t:g}" for t in ticks])
    fig.suptitle(f"{var} at +48 h ({st[:10]} {int(st[11:]) // 3600:02d}Z); black line in the "
                 "difference: CICE aice = 0.15", y=0.995)
    fig.tight_layout()
    save(fig, f"maps_{var}.png")

# distribution of the differences by concentration band (pack vs MIZ)
bands = [(0.0, 0.15, "aice < 0.15"), (0.15, 0.8, "MIZ 0.15–0.8"), (0.8, 1.01, "pack > 0.8")]
dist = {}
for var in ("aice", "hi"):
    d = mod[var] - cic[var]
    for h, sel_h in (("north", lat > 0), ("south", lat < 0)):
        for lo, hi_, lab in bands:
            s = tmask & sel_h & (cic["aice"] >= lo) & (cic["aice"] < hi_) & (
                (mod["aice"] > 0) | (cic["aice"] > 0))
            x = np.abs(d[s])
            dist.setdefault(var, {}).setdefault(h, []).append(
                {"band": lab, "n": int(s.sum()), "median": float(np.median(x)) if x.size else 0,
                 "p90": float(np.percentile(x, 90)) if x.size else 0,
                 "rms": float(np.sqrt((x * x).mean())) if x.size else 0})

# --- 6. scores and totals --------------------------------------------------------------------
lead = np.array([(int(s[8:10]) - 3) * 24 + int(s[11:]) / 3600 - 21 for s in res["times"]])
PAIRS = {"mevp_mpdata-gfs": ("this model, mEVP + MPDATA", "#1f5fa8", "-"),
         "mevp-gfs": ("this model, mEVP + upwind", "#e67e22", "-"),
         "matched-gfs": ("CICE revised EVP + upwind (CICE vs CICE)", "#555555", "--")}
metrics = [("aice RMS", ("aice", "rms")), ("hi RMS (m)", ("hi", "rms")),
           ("ice-edge displacement (km)", ("edge", "displacement_km")),
           ("velocity RMS difference (m/s)", ("velocity", "rms_vector_diff"))]
fig, ax = plt.subplots(2, 4, figsize=(15, 6.4), sharex=True)
for r, hemi in enumerate(("north", "south")):
    for c, (title, keys) in enumerate(metrics):
        for pair, (label, col, ls) in PAIRS.items():
            y = []
            for rr in res["pairs"][pair]:
                v = rr[hemi] if rr else None
                for k in keys:
                    v = v.get(k) if isinstance(v, dict) else None
                y.append(np.nan if v is None else v)
            ax[r, c].plot(lead, y, ls, color=col, lw=2, marker="o", ms=4, label=label)
        ax[r, c].set_title(f"{title}, {'Arctic' if hemi == 'north' else 'Antarctic'}")
        ax[r, c].grid(alpha=0.3)
        ax[r, c].set_ylim(bottom=0)
        if r == 1:
            ax[r, c].set_xlabel("lead (h)")
ax[0, 0].legend(frameon=False, fontsize=8)
fig.suptitle("Difference from CICE GFS, full physics", y=0.995)
fig.tight_layout()
save(fig, "scores.png")

RUNS = {"mevp_mpdata": ("this model, mEVP + MPDATA", "#1f5fa8", "-"),
        "mevp": ("this model, mEVP + upwind", "#e67e22", "-"),
        "gfs": ("CICE GFS", "k", "--")}
fig, ax = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
for r, hemi in enumerate(("north", "south")):
    for c, (key, title) in enumerate((("extent", "extent (10⁶ km²)"),
                                      ("ice_volume", "ice volume (km³)"))):
        for run, (label, col, ls) in RUNS.items():
            y = [t[hemi][key] if t else np.nan for t in res["totals"][run]]
            ax[r, c].plot(lead, y, ls, color=col, lw=2, marker="o", ms=4, label=label)
        ax[r, c].set_title(f"{title}, {'Arctic' if hemi == 'north' else 'Antarctic'}")
        ax[r, c].grid(alpha=0.3)
        if r == 1:
            ax[r, c].set_xlabel("lead (h)")
ax[0, 0].legend(frameon=False, fontsize=8)
fig.tight_layout()
save(fig, "totals.png")

final = {p: res["pairs"][p][-1] for p in PAIRS}
json.dump({"load": load, "timing": timing_out, "dist": dist, "final": final,
           "grid": {"ni": ni, "nj": nj, "ocean": int(tmask.sum()),
                    "full_nodes": int((pfull >= 0).sum()), "sub_nodes": int((psub >= 0).sum()),
                    "ice0": int((aice0 > 0).sum())}},
          open(os.path.join(outdir, "report.json"), "w"), indent=1)
print("done")
