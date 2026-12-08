#!/usr/bin/env python3
"""Figures and numbers of one outer loop of two ice_var.x cases that share the background:
the background, the innovations, both increments and analyses, the inner-loop convergence and the
fit to the observations. Made for comparing 4D-Var with the Icepack TL against 4D-Var with the
transport-only TL after outer loop 1, without running more outer loops.

Usage: plot_outer_loop_report.py <case> <reference case> --hgrid ocean_hgrid.nc --out <dir>
           [--outer 0] [--labels L1 L2] [--fc <dir> [<label>] ...] [--more <case> <label> ...] [--title TEXT]

<case>/increment_<outer>.nc is the minimizer's increment (aicen, vicen, vsnon), var.log the log,
out/*.nc the obs output (hofx0, ombg, EffectiveQC0, i.e. O-B of the first outer loop). For the
reference, hofx<outer+1> of its obs files is H of the model run from its analysis (O-A). --fc: an
ice_var.x run whose background is <case>'s analysis; its hofx0 gives <case>'s O-A.

Writes to <dir>: background.png, omb_maps.png, increments.png, analysis_{north,south}.png, categories_{north,south}.png, thickness.png,
convergence.png, innovations.png, summary.json. Colours: turbo for fields, seismic for
differences.
"""
import argparse
import datetime as dt
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs  # noqa: E402
import cartopy.feature as cfeature  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import netCDF4  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("case")
p.add_argument("ref")
p.add_argument("--hgrid", required=True)
p.add_argument("--out", required=True)
p.add_argument("--outer", type=int, default=0)
p.add_argument("--labels", nargs=2, default=None)
p.add_argument("--fc", nargs="+", action="append", default=[], metavar="DIR [LABEL]",
               help="ice_var.x runs from an analysis (O-A from their hofx0); the first is the "
                    "case's analysis, the others need a label")
p.add_argument("--more", nargs=2, action="append", default=[], metavar=("CASE", "LABEL"),
               help="another case of the same background (e.g. 3D-FGAT): its O-A (hofx<outer+1>) "
                    "is added to the fit per hour")
p.add_argument("--title", default="")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
lab, rlab = a.labels or [os.path.basename(a.case.rstrip("/")), os.path.basename(a.ref.rstrip("/"))]
pre = f"{a.title}: " if a.title else ""
VARS = ("aicen", "vicen", "vsnon")


def read(path):
    with netCDF4.Dataset(path) as f:
        return {v: np.asarray(f[v][:], float) for v in VARS}


conf = yaml.safe_load(open(os.path.join(a.case, "var.yaml")))
bio = conf["cost function"]["background"]["io"]
bkg = read(os.path.join(bio["datapath"], bio["restart_file"]))
t0 = dt.datetime.fromisoformat(conf["cost function"]["time window"]["begin"].replace("Z", "+00:00"))
inc = {lab: read(os.path.join(a.case, f"increment_{a.outer}.nc")),
       rlab: read(os.path.join(a.ref, f"increment_{a.outer}.nc"))}
with netCDF4.Dataset(a.hgrid) as g:
    lon = np.asarray(g["x"][1::2, 1::2])
    lat = np.asarray(g["y"][1::2, 1::2])
    clon = np.asarray(g["x"][0::2, 0::2])
    clat = np.asarray(g["y"][0::2, 0::2])
    ar = np.asarray(g["area"][:])
    cell = ar[0::2, 0::2] + ar[1::2, 0::2] + ar[0::2, 1::2] + ar[1::2, 1::2]

ab = bkg["aicen"].sum(0)
vb = bkg["vicen"].sum(0)
sb = bkg["vsnon"].sum(0)


def thick(v, area, amin=0.01):
    return np.where(area > amin, v / np.maximum(area, amin), np.nan)


def analysis(d):
    # the analysis before the model's repair, areas clipped to [0, 1] for display
    an = {v: bkg[v] + d[v] for v in VARS}
    return np.clip(an["aicen"].sum(0), 0, 1), np.maximum(an["vicen"], 0).sum(0)


HEMIS = (("north", ccrs.NorthPolarStereo(), lat > 40, [-180, 180, 55, 90]),
         ("south", ccrs.SouthPolarStereo(), lat < -40, [-180, 180, -90, -52]))
proj_xy = {h: (pr.transform_points(ccrs.PlateCarree(), clon, clat),
               pr.transform_points(ccrs.PlateCarree(), lon, lat)) for h, pr, _, _ in HEMIS}


def mapax(fig, nr, nc, i, hemi):
    h, pr, sel, ext = next(x for x in HEMIS if x[0] == hemi)
    ax = fig.add_subplot(nr, nc, i, projection=pr)
    ax.set_extent(ext, ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor="0.8", zorder=3)
    ax.coastlines(lw=0.3, zorder=4)
    return ax, pr, sel


def gridmap(fig, nr, nc, i, hemi, x, title, cmap, vmin, vmax, edge=True):
    ax, pr, sel = mapax(fig, nr, nc, i, hemi)
    xy, cxy = proj_xy[hemi]
    pm = ax.pcolormesh(xy[..., 0], xy[..., 1], np.where(sel, x, np.nan), cmap=cmap, vmin=vmin,
                       vmax=vmax, transform=pr, rasterized=True, zorder=1)
    if edge:
        ax.contour(cxy[..., 0], cxy[..., 1], np.where(sel, ab, np.nan), levels=[0.15], colors="k",
                   linewidths=0.6, transform=pr, zorder=2)
    ax.set_title(title, fontsize=9)
    fig.colorbar(pm, ax=ax, shrink=0.75, orientation="horizontal", pad=0.03)


def sym(x, sel, q=99.5):
    r = np.abs(x[sel & np.isfinite(x)])
    r = r[r > 0]
    return float(np.percentile(r, q)) if r.size else 1e-3


summary = {"labels": [lab, rlab], "outer": a.outer}

# ---- background
fig = plt.figure(figsize=(13, 9))
for r, (hemi, _, sel, _) in enumerate(HEMIS):
    gridmap(fig, 2, 3, 3 * r + 1, hemi, ab, f"{hemi}: background aice", "turbo", 0, 1)
    gridmap(fig, 2, 3, 3 * r + 2, hemi, thick(vb, ab), f"{hemi}: background ice thickness (m)",
            "turbo", 0, 3)
    gridmap(fig, 2, 3, 3 * r + 3, hemi, thick(sb, ab), f"{hemi}: background snow depth (m)",
            "turbo", 0, 0.4)
fig.suptitle(f"{pre}background at {t0:%Y-%m-%d %HZ} (black: aice 0.15)")
fig.savefig(os.path.join(a.out, "background.png"), dpi=80)
plt.close(fig)


# ---- observations
def obs(case, group_hx, qc_group="EffectiveQC0"):
    out = {}
    for hemi in ("north", "south"):
        parts = {k: [] for k in ("lon", "lat", "t", "ob", "hx", "qc", "pass")}
        for ip, fn in enumerate(sorted(glob.glob(os.path.join(case, "out", f"*_{hemi}_*.nc")))):
            with netCDF4.Dataset(fn) as f:
                if group_hx not in f.groups:
                    return None
                parts["lon"].append(np.asarray(f["MetaData"]["longitude"][:], float))
                parts["lat"].append(np.asarray(f["MetaData"]["latitude"][:], float))
                parts["t"].append(np.asarray(f["MetaData"]["dateTime"][:], float))
                parts["ob"].append(np.asarray(f["ObsValue"]["seaIceFraction"][:], float))
                parts["hx"].append(np.asarray(f[group_hx]["seaIceFraction"][:], float))
                parts["qc"].append(np.asarray(f[qc_group]["seaIceFraction"][:]))
                parts["pass"].append(np.full(len(f["MetaData"]["dateTime"][:]), ip))
        d = {k: np.concatenate(v) for k, v in parts.items()}
        ok = d["qc"] == 0
        d = {k: v[ok] for k, v in d.items()}
        d["hour"] = ((d["t"] - t0.timestamp()) // 3600).astype(int)
        out[hemi] = d
    return out


ob_b = obs(a.case, "hofx0")
fig = plt.figure(figsize=(13, 9))
for r, (hemi, pr, _, ext) in enumerate(HEMIS):
    d = ob_b[hemi]
    omb = d["ob"] - d["hx"]
    s = float(np.percentile(np.abs(omb), 99))
    for c, (x, t, cm, lo, hi) in enumerate(((d["ob"], "AMSR3 sea-ice fraction", "turbo", 0, 1),
                                           (d["hx"], "H(x_b)", "turbo", 0, 1),
                                           (omb, "O-B", "seismic", -s, s))):
        ax, pr, _ = mapax(fig, 2, 3, 3 * r + c + 1, hemi)
        o = np.argsort(np.abs(x)) if c == 2 else slice(None)
        sc = ax.scatter(d["lon"][o], d["lat"][o], c=x[o], s=0.6, cmap=cm, vmin=lo, vmax=hi,
                        transform=ccrs.PlateCarree(), rasterized=True, zorder=1)
        ax.set_title(f"{hemi}: {t}, all passes (n {d['ob'].size})", fontsize=9)
        fig.colorbar(sc, ax=ax, shrink=0.75, orientation="horizontal", pad=0.03)
fig.suptitle(f"{pre}observations and background departures, 24-h window (passed QC)")
fig.savefig(os.path.join(a.out, "omb_maps.png"), dpi=80)
plt.close(fig)

# ---- increments
fields = (("total aice", lambda d: d["aicen"].sum(0)),
          ("total ice volume (m)", lambda d: d["vicen"].sum(0)),
          ("total snow volume (m)", lambda d: d["vsnon"].sum(0)))
fig = plt.figure(figsize=(21, 9))
for r, (hemi, _, sel, _) in enumerate(HEMIS):
    di, dr = inc[lab]["aicen"].sum(0), inc[rlab]["aicen"].sum(0)
    s = sym(di, sel)
    gridmap(fig, 2, 5, 5 * r + 1, hemi, dr, f"{hemi}: {rlab}\nincrement, total aice", "seismic",
            -s, s)
    gridmap(fig, 2, 5, 5 * r + 2, hemi, di, f"{hemi}: {lab}\nincrement, total aice", "seismic",
            -s, s)
    gridmap(fig, 2, 5, 5 * r + 3, hemi, di - dr, f"{hemi}: {lab} - {rlab}\ntotal aice",
            "seismic", -s / 4, s / 4)
    for c, (t, fn) in enumerate(fields[1:]):
        x = fn(inc[lab])
        s2 = sym(x, sel)
        gridmap(fig, 2, 5, 5 * r + 4 + c, hemi, x, f"{hemi}: {lab}\nincrement, {t}", "seismic",
                -s2, s2)
fig.suptitle(f"{pre}increments of outer loop {a.outer + 1} at the window start (the minimizer's, "
             "before the repair; difference at 1/4 of the scale)")
fig.savefig(os.path.join(a.out, "increments.png"), dpi=75)
plt.close(fig)

for name, d in inc.items():
    for hemi, sel in (("north", lat > 0), ("south", lat < 0)):
        summary.setdefault("change", {}).setdefault(name, {})[hemi] = {
            "area_km2": float(np.sum(d["aicen"].sum(0)[sel] * cell[sel]) / 1e6),
            "volume_km3": float(np.sum(d["vicen"].sum(0)[sel] * cell[sel]) / 1e9),
            "snow_km3": float(np.sum(d["vsnon"].sum(0)[sel] * cell[sel]) / 1e9)}
    summary.setdefault("rms", {})[name] = {
        v: [float(np.sqrt(np.mean(d[v][k][bkg["aicen"].sum(0) > 0] ** 2)))
            for k in range(d[v].shape[0])] for v in VARS}
x, y = inc[lab]["aicen"].sum(0).ravel(), inc[rlab]["aicen"].sum(0).ravel()
k = (x != 0) | (y != 0)
summary["total_aice_increment"] = {"corr": float(np.corrcoef(x[k], y[k])[0, 1]),
                                   f"rms {lab}": float(x[k].std()),
                                   f"rms {rlab}": float(y[k].std()),
                                   "rms difference": float((x[k] - y[k]).std())}

# ---- per-category area increments: the --more cases (e.g. 3D-FGAT), the reference, the case, and
# the differences reference - first --more case and case - reference; one figure per hemisphere
more_inc = [(name, read(os.path.join(case, f"increment_{a.outer}.nc"))) for case, name in a.more
            if os.path.exists(os.path.join(case, f"increment_{a.outer}.nc"))]
cols_ = more_inc + [(rlab, inc[rlab]), (lab, inc[lab])]
diffs = ([(f"{rlab} - {more_inc[0][0]}", inc[rlab], more_inc[0][1])] if more_inc else []) + \
    [(f"{lab} - {rlab}", inc[lab], inc[rlab])]
ncat_ = bkg["aicen"].shape[0]
nco = len(cols_) + len(diffs)
for hemi, _, sel, _ in HEMIS:
    fig = plt.figure(figsize=(3.4 * nco, 3.5 * ncat_ + 0.6))
    for k in range(ncat_):
        s = sym(inc[rlab]["aicen"][k], sel)
        for c, (name, d) in enumerate(cols_):
            gridmap(fig, ncat_, nco, k * nco + c + 1, hemi, d["aicen"][k],
                    f"{name}\ncategory {k + 1}", "seismic", -s, s)
        for c, (name, d1, d2) in enumerate(diffs):
            f = 5 if c == len(diffs) - 1 else 1  # the case - reference difference is small
            gridmap(fig, ncat_, nco, k * nco + len(cols_) + c + 1, hemi,
                    d1["aicen"][k] - d2["aicen"][k],
                    f"{name}\ncategory {k + 1}" + (f" (scale / {f})" if f > 1 else ""),
                    "seismic", -s / f, s / f)
    fig.suptitle(f"{pre}area increment per category, outer loop {a.outer + 1}, {hemi}ern "
                 "hemisphere (same scale across a row, last column 5x finer; black: background ice edge)")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(os.path.join(a.out, f"categories_{hemi}.png"), dpi=70)
    plt.close(fig)

# ---- background and analyses, one figure per hemisphere: rows aice, ice thickness, snow depth
# (cell means over the ice: v / aice, vs / aice where aice > 0.01); first column the background,
# then analysis - background of every run (background + its increment, before the repair; the
# areas clipped to [0, 1], volumes to >= 0). With volumes unchanged (FGAT, transport-only TL)
# the thickness change comes from the area increment alone: -h da / (a + da).
runs_ = cols_  # the --more cases, the reference, the case


def state(d):
    aa = np.clip((bkg["aicen"] + d["aicen"]).sum(0), 0, 1)
    va = np.maximum(bkg["vicen"] + d["vicen"], 0).sum(0)
    sa = np.maximum(bkg["vsnon"] + d["vsnon"], 0).sum(0)
    return aa, thick(va, aa), thick(sa, aa)


hb, snb = thick(vb, ab), thick(sb, ab)
an_states = {name: state(d) for name, d in runs_}
nco = 1 + len(runs_)
for hemi, _, sel, _ in HEMIS:
    fig = plt.figure(figsize=(3.6 * nco, 11.5))
    rows_ = (("aice", ab, 0, 1, 0, None),
             ("ice thickness (m)", hb, 0, 3, 1, 0.1),
             ("snow depth (m)", snb, 0, 0.4, 2, None))
    for r, (t, b, lo, hi, ix, fixed) in enumerate(rows_):
        gridmap(fig, 3, nco, r * nco + 1, hemi, b, f"background\n{t}", "turbo", lo, hi)
        diffs_ = [an_states[name][ix] - b for name, _ in runs_]
        s = fixed or max(sym(x, sel, 99) for x in diffs_)
        for c, ((name, _), x) in enumerate(zip(runs_, diffs_)):
            gridmap(fig, 3, nco, r * nco + c + 2, hemi, x, f"{name}\nanalysis - background, {t}",
                    "seismic", -s, s)
            ok = sel & np.isfinite(x) & (ab > 0.01)
            summary.setdefault("analysis_change", {}).setdefault(name, {}).setdefault(hemi, {})[
                t] = {"rms": float(np.sqrt(np.mean(x[ok] ** 2))), "mean": float(np.mean(x[ok]))}
    fig.suptitle(f"{pre}background, and analysis - background after outer loop {a.outer + 1}, "
                 f"{hemi}ern hemisphere\n(before the repair; thickness and snow depth are "
                 "v / aice and vs / aice where aice > 0.01; black: background ice edge)")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(a.out, f"analysis_{hemi}.png"), dpi=70)
    plt.close(fig)

# ---- volume increment against h_b da
ncat = bkg["aicen"].shape[0]
fig, axs = plt.subplots(2, ncat, figsize=(3.6 * ncat, 7.2))
for r, name in enumerate((lab, rlab)):
    d = inc[name]
    for c in range(ncat):
        ok = (bkg["aicen"][c] > 1e-3) & (np.abs(d["aicen"][c]) > 1e-6)
        hbk = np.where(bkg["aicen"][c] > 0, bkg["vicen"][c] / np.maximum(bkg["aicen"][c], 1e-12),
                       0)
        xx, yy = (hbk * d["aicen"][c])[ok], d["vicen"][c][ok]
        ax = axs[r, c]
        if xx.size:
            ax.hexbin(xx, yy, gridsize=60, bins="log", cmap="turbo", mincnt=1)
            lim = float(np.percentile(np.abs(xx), 99.5))
            ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            sl = float(np.sum(xx * yy) / np.sum(xx * xx))
            summary.setdefault("dv_vs_hb_da_slope", {}).setdefault(name, []).append(sl)
            ax.set_title(f"{name}, category {c + 1}\nslope {sl:.3g}", fontsize=9)
        ax.set_xlabel("h_b da (m)")
        if c == 0:
            ax.set_ylabel("dv (m)")
fig.suptitle(f"{pre}ice volume increment against h_b da (on the 1:1 line the thickness is kept)")
fig.tight_layout()
fig.savefig(os.path.join(a.out, "thickness.png"), dpi=90)
plt.close(fig)


# ---- inner-loop convergence
def inner(case):
    logs = [f for f in ("var.log", "var.log.outer2_abort", "var.log.outer1_crash")
            if os.path.exists(os.path.join(case, f))]
    txt = open(os.path.join(case, logs[-1] if "icepack" in case else logs[0]),
               errors="replace").read()
    blocks, cur = [], None
    for line in txt.splitlines():
        m = re.search(r"Quadratic cost function: (J  |Jb |JoJc)\s*\((\s*\d+)\s*\) = (\S+)", line)
        n = re.search(r"Norm reduction \((\s*\d+)\s*\) = (\S+)", line)
        if n and int(n.group(1)) == 0 and (cur is None or len(cur["rho"]) > 1):
            cur = {"J": [], "Jb": [], "Jo": [], "rho": []}
            blocks.append(cur)
        if n and cur is not None and (int(n.group(1)) > 0 or not cur["rho"]):
            cur["rho"].append(float(n.group(2)))
        if m and cur is not None:
            cur[{"J  ": "J", "Jb ": "Jb", "JoJc": "Jo"}[m.group(1)]].append(float(m.group(3)))
    blocks = [b for b in blocks if b["J"]]
    return blocks[a.outer] if len(blocks) > a.outer else None


fig, axs = plt.subplots(1, 3, figsize=(15, 4))
cols = plt.get_cmap("turbo")([0.15, 0.85])
for i, (name, case) in enumerate(((lab, a.case), (rlab, a.ref))):
    b = inner(case)
    if b is None:
        continue
    summary.setdefault("inner", {})[name] = b
    it = np.arange(len(b["J"]))
    axs[0].plot(it, b["J"], "-o", color=cols[i], label=f"{name} J")
    axs[1].plot(it, b["Jo"], "-o", color=cols[i], label=f"{name} Jo")
    axs[1].plot(it, b["Jb"], "--s", color=cols[i], label=f"{name} Jb")
    axs[2].semilogy(np.arange(len(b["rho"])), b["rho"], "-o", color=cols[i], label=name)
for ax, t in zip(axs, ("quadratic J", "quadratic Jo and Jb", "gradient norm reduction")):
    ax.set_title(t)
    ax.set_xlabel("inner iteration")
    ax.legend(fontsize=8)
fig.suptitle(f"{pre}DRPCG, outer loop {a.outer + 1} (each J is measured with its own linear "
             "model)")
fig.tight_layout()
fig.savefig(os.path.join(a.out, "convergence.png"), dpi=100)
plt.close(fig)

# ---- fit per hour: O-B, O-A of the reference, O-A of the case if --fc
fits = {"O-B": ob_b}
ob_ra = obs(a.ref, f"hofx{a.outer + 1}", f"EffectiveQC{a.outer + 1}")
if ob_ra:
    fits[f"O-A {rlab}"] = ob_ra
for i, fc in enumerate(a.fc):
    o = obs(fc[0], "hofx0")
    if o:
        fits[f"O-A {lab}" if i == 0 else f"O-A {fc[1]}"] = o
for case, name in a.more:
    o = obs(case, f"hofx{a.outer + 1}", f"EffectiveQC{a.outer + 1}")
    if o:
        fits[f"O-A {name}"] = o
# the runs' QC differ (a run from an analysis redoes the Background Check): compare on the obs that
# every run kept
for hemi in ("north", "south"):
    keys = [set(zip(np.round(f[hemi]["lon"], 4), np.round(f[hemi]["lat"], 4), f[hemi]["t"]))
            for f in fits.values()]
    common = set.intersection(*keys)
    for f in fits.values():
        d = f[hemi]
        k = np.array([x in common for x in zip(np.round(d["lon"], 4), np.round(d["lat"], 4),
                                                d["t"])])
        f[hemi] = dict(d, **{"common": k})
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
cmap = plt.get_cmap("turbo")
for ax, hemi in zip(axs, ("north", "south")):
    for i, (name, ob_) in enumerate(fits.items()):
        d = {k: v[ob_[hemi]["common"]] for k, v in ob_[hemi].items() if k != "common"}
        dep = d["ob"] - d["hx"]
        hrs, cnt = np.unique(d["hour"], return_counts=True)
        hrs = hrs[cnt >= 50]  # hours with a few stray obs (pass edges) are left out
        rms = [float(np.sqrt(np.mean(dep[d["hour"] == h] ** 2))) for h in hrs]
        summary.setdefault("fit", {}).setdefault(name, {})[hemi] = {
            "n": int(dep.size), "rms": float(np.sqrt(np.mean(dep ** 2))),
            "mean": float(dep.mean()), "hours": {str(int(h)): r for h, r in zip(hrs, rms)}}
        col = "k" if name == "O-B" else cmap(0.15 + 0.7 * (i - 1) / max(len(fits) - 2, 1))
        ax.plot(hrs + 0.5, rms, "--o" if name == "O-B" else "-o", color=col, ms=4,
                label=f"{name} (rms {summary['fit'][name][hemi]['rms']:.4f})")
    ax.set_title(f"{hemi}: rms departure per hour (obs every run kept, n {d['ob'].size})")
    ax.set_xlabel("hour of the window")
    ax.legend(fontsize=8)
fig.suptitle(f"{pre}fit to the AMSR3 sea-ice fraction")
fig.tight_layout()
fig.savefig(os.path.join(a.out, "innovations.png"), dpi=100)
plt.close(fig)

# ---- drift: mean departure per pass over the pack (obs and H > 0.15) and over all obs, on the
# obs every run kept
passes = sorted({os.path.basename(f).rsplit("_", 1)[1][:4]
                 for f in glob.glob(os.path.join(a.case, "out", "*_north_*.nc"))})
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, hemi in zip(axs, ("north", "south")):
    for i, (name, ob_) in enumerate(fits.items()):
        d = {k: v[ob_[hemi]["common"]] for k, v in ob_[hemi].items() if k != "common"}
        dep = d["ob"] - d["hx"]
        pack = (d["ob"] > 0.15) & (d["hx"] > 0.15)
        mp = [float(dep[(d["pass"] == k) & pack].mean()) for k in range(len(passes))]
        ma = [float(dep[d["pass"] == k].mean()) for k in range(len(passes))]
        summary.setdefault("drift", {}).setdefault(name, {})[hemi] = {
            "passes": passes, "pack mean": mp, "all mean": ma}
        col = "k" if name == "O-B" else cmap(0.15 + 0.7 * (i - 1) / max(len(fits) - 2, 1))
        ax.plot(range(len(passes)), mp, "--o" if name == "O-B" else "-o", color=col,
                label=f"{name}, pack")
        ax.plot(range(len(passes)), ma, ":", color=col, lw=1)
    ax.axhline(0, color="0.6", lw=0.5)
    ax.set_xticks(range(len(passes)))
    ax.set_xticklabels([f"{p[:2]} {p[2:]}Z" for p in passes])
    ax.set_title(f"{hemi}: mean departure per pass (solid: pack, obs and H > 0.15; dotted: all)",
                 fontsize=9)
    ax.legend(fontsize=7)
fig.suptitle(f"{pre}drift of the mean departure through the window (obs every run kept)")
fig.tight_layout()
fig.savefig(os.path.join(a.out, "drift.png"), dpi=100)
plt.close(fig)

# ---- O-A maps: O-B, O-A of both analyses' runs (each with its own QC), and |O-A| - |O-B| of the
# case on the obs it shares with O-B
if a.fc and f"O-A {lab}" in fits:
    panels = [("O-B", ob_b), (f"O-A {lab}", fits[f"O-A {lab}"])]
    if ob_ra:
        panels.append((f"O-A {rlab}", ob_ra))
    nc_ = len(panels) + 1
    fig = plt.figure(figsize=(4.3 * nc_, 9))
    for r, (hemi, _, _, _) in enumerate(HEMIS):
        for col, (name, ob_) in enumerate(panels):
            d = ob_[hemi]
            x = d["ob"] - d["hx"]
            ax, pr, _ = mapax(fig, 2, nc_, nc_ * r + col + 1, hemi)
            o = np.argsort(np.abs(x))
            sc = ax.scatter(d["lon"][o], d["lat"][o], c=x[o], s=0.6, cmap="seismic", vmin=-0.2,
                            vmax=0.2, transform=ccrs.PlateCarree(), rasterized=True, zorder=1)
            ax.set_title(f"{hemi}: {name}\nrms {np.sqrt(np.mean(x ** 2)):.4f}, "
                         f"mean {x.mean():+.4f}, n {x.size}", fontsize=9)
            fig.colorbar(sc, ax=ax, shrink=0.75, orientation="horizontal", pad=0.03)
        c, b = fits[f"O-A {lab}"][hemi], ob_b[hemi]
        kb = {(round(x, 4), round(y, 4), t): i for i, (x, y, t) in
              enumerate(zip(b["lon"], b["lat"], b["t"]))}
        pairs = [(i, kb[k]) for i, k in enumerate(zip(np.round(c["lon"], 4),
                                                      np.round(c["lat"], 4), c["t"])) if k in kb]
        ic, ib = (np.array(x) for x in zip(*pairs))
        x = np.abs(c["ob"][ic] - c["hx"][ic]) - np.abs(b["ob"][ib] - b["hx"][ib])
        ax, pr, _ = mapax(fig, 2, nc_, nc_ * r + nc_, hemi)
        o = np.argsort(np.abs(x))
        sc = ax.scatter(c["lon"][ic][o], c["lat"][ic][o], c=x[o], s=0.6, cmap="seismic",
                        vmin=-0.1, vmax=0.1, transform=ccrs.PlateCarree(), rasterized=True,
                        zorder=1)
        ax.set_title(f"{hemi}: |O-A| - |O-B|, {lab}\n(blue: closer to the obs; "
                     f"{np.mean(x < 0) * 100:.0f}% of {x.size} obs improved)", fontsize=9)
        fig.colorbar(sc, ax=ax, shrink=0.75, orientation="horizontal", pad=0.03)
    fig.suptitle(f"{pre}departures over the 24-h window, all passes: O-A from the model run "
                 "started at each analysis (outer loop 1)")
    fig.savefig(os.path.join(a.out, "oma_maps.png"), dpi=80)
    plt.close(fig)

# ---- where the two analyses fit differently: |O-A case| - |O-A ref| on the obs both kept, in obs
# space (same obs files, so the same locations); per pass hour
if a.fc and ob_ra and f"O-A {lab}" in fits:
    fig = plt.figure(figsize=(13, 9))
    for r, (hemi, _, _, _) in enumerate(HEMIS):
        c = {k: v for k, v in fits[f"O-A {lab}"][hemi].items() if k != "common"}
        rr = ob_ra[hemi]
        kc = {(round(x, 4), round(y, 4), t): i for i, (x, y, t) in
              enumerate(zip(c["lon"], c["lat"], c["t"]))}
        pairs = [(kc[k], j) for j, k in enumerate(zip(np.round(rr["lon"], 4),
                                                       np.round(rr["lat"], 4), rr["t"])) if k in kc]
        ic, ir = (np.array(x) for x in zip(*pairs))
        dc = np.abs(c["ob"][ic] - c["hx"][ic])
        dr = np.abs(rr["ob"][ir] - rr["hx"][ir])
        dh = c["hx"][ic] - rr["hx"][ir]
        summary.setdefault("fit_common", {})[hemi] = {
            "n": int(ic.size), f"rms {lab}": float(np.sqrt(np.mean(dc ** 2))),
            f"rms {rlab}": float(np.sqrt(np.mean(dr ** 2))),
            "share of the Jo difference from |H(xa) diff| > 0.1":
                float(np.sum((dc ** 2 - dr ** 2)[np.abs(dh) > 0.1]) / np.sum(dc ** 2 - dr ** 2))}
        lo, la = rr["lon"][ir], rr["lat"][ir]
        for col, (x, t, s) in enumerate(((dc - dr, f"|O-A| {lab} - |O-A| {rlab}", 0.1),
                                         (dh, f"H(xa) {lab} - H(xa) {rlab}", 0.1),
                                         (c["ob"][ic] - rr["hx"][ir], f"O-A {rlab}", 0.2))):
            ax, pr, _ = mapax(fig, 2, 3, 3 * r + col + 1, hemi)
            o = np.argsort(np.abs(x))
            sc = ax.scatter(lo[o], la[o], c=x[o], s=0.6, cmap="seismic", vmin=-s, vmax=s,
                            transform=ccrs.PlateCarree(), rasterized=True, zorder=1)
            ax.set_title(f"{hemi}: {t}\n(n {ic.size}, all passes)", fontsize=9)
            fig.colorbar(sc, ax=ax, shrink=0.75, orientation="horizontal", pad=0.03)
    fig.suptitle(f"{pre}where the analyses' runs differ, at the obs both kept (red in the first "
                 f"column: {lab} fits worse)")
    fig.savefig(os.path.join(a.out, "oma_difference.png"), dpi=80)
    plt.close(fig)

json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
print(json.dumps({k: summary[k] for k in ("change", "total_aice_increment", "dv_vs_hb_da_slope",
                                          "fit", "fit_common") if k in summary}, indent=1))
