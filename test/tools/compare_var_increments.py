#!/usr/bin/env python3
"""Compare the window-start increments and the fit to the observations of ice_var.x cases
(make_var_case.py layout), e.g. 4D-Var with the ice TLM against the same case with the identity
linear model (3D-FGAT with the increment at the window start).

Usage: compare_var_increments.py <case> <case> [<case> ...] --hgrid ocean_hgrid.nc --out <dir>
           [--labels L1 L2 ...] [--title TEXT] [--increment minimizer|output]

The last case is the reference: the maps show every case and every other case minus it.
--increment minimizer (the default): the sum of the minimizer's increments of the outer loops,
increment_<k>.nc, before the model's repair; output: an_minus_bg.nc, the repaired analysis minus
the background, the increment the analysis forecast starts from. The background is the restart
named in the first case's var.yaml. Writes to <dir>:
  increments_north.png, increments_south.png: polar maps of the increments of total aice, aice of
      categories 1 and 3, total ice volume and total snow volume (m, grid-cell mean); seismic,
      symmetric limits at the 99.5th percentile of |first case| per column; the background ice
      edge (aice 0.15) in black
  categories.png: rms increment per category of area, ice volume and snow volume, every case
  thickness.png: per case (rows) and category, the ice volume increment against h_b da (h_b the
      background thickness): on the 1:1 line the increment keeps the thickness
  innovations.png: rms O-B and O-A per hour of the window and hemisphere, every case (O-A: H of
      the model run from the analysis, hofx1 of the output obs files, the obs that passed QC)
  summary.json: per case, the rms values, the area and volume change per hemisphere (km2, km3),
      the regression slope of dv on h_b da and the correlation of dv and dvs with da per
      category, the size of the repair (|an_minus_bg - minimizer increment| relative), and the
      rms/mean O-B and O-A per hemisphere and hour
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs  # noqa: E402
import cartopy.feature as cfeature  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import netCDF4  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

VARS = ("aicen", "vicen", "vsnon")

p = argparse.ArgumentParser()
p.add_argument("cases", nargs="+")
p.add_argument("--hgrid", required=True)
p.add_argument("--out", required=True)
p.add_argument("--labels", nargs="+")
p.add_argument("--title", default="")
p.add_argument("--increment", default="minimizer", choices=["minimizer", "output"])
args = p.parse_args()
if len(args.cases) < 2:
    p.error("at least two cases")
labels = args.labels or [os.path.basename(os.path.normpath(c)) for c in args.cases]
if len(labels) != len(args.cases):
    p.error("one label per case")
os.makedirs(args.out, exist_ok=True)


def read(path):
    with netCDF4.Dataset(path) as f:
        return {v: np.asarray(f[v][:], float) for v in VARS}


def minimizer(case):
    files = sorted(glob.glob(os.path.join(case, "increment_*.nc")),
                   key=lambda s: int(s.rsplit("_", 1)[1].split(".")[0]))
    if not files:
        raise SystemExit(f"{case}: no increment_<k>.nc")
    tot = read(files[0])
    for f in files[1:]:
        d = read(f)
        for v in VARS:
            tot[v] += d[v]
    return tot, len(files)


conf = yaml.safe_load(open(os.path.join(args.cases[0], "var.yaml")))
bio = conf["cost function"]["background"]["io"]
with netCDF4.Dataset(os.path.join(bio["datapath"], bio["restart_file"])) as f:
    ab = np.asarray(f["aicen"][:], float)
    vb = np.asarray(f["vicen"][:], float)
inc, repair, nouter = {}, {}, {}
for lab, case in zip(labels, args.cases):
    m, nouter[lab] = minimizer(case)
    o = read(os.path.join(case, "an_minus_bg.nc"))
    inc[lab] = m if args.increment == "minimizer" else o
    repair[lab] = {v: float(np.sqrt(np.sum((o[v] - m[v]) ** 2) / max(np.sum(m[v] ** 2), 1e-300)))
                   for v in VARS}
with netCDF4.Dataset(args.hgrid) as g:
    lon = np.asarray(g["x"][1::2, 1::2])
    lat = np.asarray(g["y"][1::2, 1::2])
    clon = np.asarray(g["x"][0::2, 0::2])
    clat = np.asarray(g["y"][0::2, 0::2])
    area = np.asarray(g["area"][:])
    cell = area[0::2, 0::2] + area[1::2, 0::2] + area[0::2, 1::2] + area[1::2, 1::2]
aice_b = ab.sum(0)
ref = labels[-1]
fields = [("total aice", lambda d: d["aicen"].sum(0), ""),
          ("aice, category 1", lambda d: d["aicen"][0], ""),
          ("aice, category 3", lambda d: d["aicen"][2], ""),
          ("total ice volume", lambda d: d["vicen"].sum(0), " (m)"),
          ("total snow volume", lambda d: d["vsnon"].sum(0), " (m)")]
pre = f"{args.title}: " if args.title else ""

rows = [(lab, (lambda lab: lambda fn: fn(inc[lab]))(lab)) for lab in labels]
rows += [(f"{lab} - {ref}", (lambda lab: lambda fn: fn(inc[lab]) - fn(inc[ref]))(lab))
         for lab in labels[:-1]]
for hemi in ("north", "south"):
    proj = ccrs.NorthPolarStereo() if hemi == "north" else ccrs.SouthPolarStereo()
    sel = lat > 40 if hemi == "north" else lat < -40
    xy = proj.transform_points(ccrs.PlateCarree(), clon, clat)
    cxy = proj.transform_points(ccrs.PlateCarree(), lon, lat)
    fig = plt.figure(figsize=(4.0 * len(fields), 4.0 * len(rows) + 0.8))
    for c, (title, fn, unit) in enumerate(fields):
        r0 = np.abs(fn(inc[labels[0]])[sel])
        s = float(np.percentile(r0[r0 > 0], 99.5)) if (r0 > 0).any() else 1e-3
        for r, (rlab, get) in enumerate(rows):
            ax = fig.add_subplot(len(rows), len(fields), r * len(fields) + c + 1, projection=proj)
            ax.set_extent([-180, 180, 55, 90] if hemi == "north" else [-180, 180, -90, -52],
                          ccrs.PlateCarree())
            ax.add_feature(cfeature.LAND, facecolor="0.8", zorder=3)
            ax.coastlines(lw=0.3, zorder=4)
            x = np.where(sel, get(fn), np.nan)
            pm = ax.pcolormesh(xy[..., 0], xy[..., 1], x, cmap="seismic", vmin=-s, vmax=s,
                               transform=proj, rasterized=True, zorder=1)
            ax.contour(cxy[..., 0], cxy[..., 1], np.where(sel, aice_b, np.nan), levels=[0.15],
                       colors="k", linewidths=0.6, transform=proj, zorder=2)
            ax.set_title(f"{rlab}\n{title}{unit}", fontsize=9)
            fig.colorbar(pm, ax=ax, shrink=0.75, orientation="horizontal", pad=0.03)
    fig.suptitle(f"{pre}window-start increments ({args.increment}), {hemi}ern hemisphere "
                 "(black: background ice edge)", fontsize=12)
    fig.savefig(os.path.join(args.out, f"increments_{hemi}.png"), dpi=80)
    plt.close(fig)

summary = {"labels": labels, "increment": args.increment, "outer loops": nouter,
           "repair": repair, "rms": {}, "change": {}, "dv_vs_hb_da_slope": {},
           "corr_da_dv": {}, "corr_da_dvs": {}, "innovations": {}}
colors = plt.get_cmap("turbo")(np.linspace(0.1, 0.9, len(labels)))
width = 0.8 / len(labels)
fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
for ax, (v, t) in zip(axs, (("aicen", "area"), ("vicen", "ice volume (m)"),
                            ("vsnon", "snow volume (m)"))):
    for i, lab in enumerate(labels):
        x = inc[lab][v]
        mask = aice_b > 0
        rms = [float(np.sqrt(np.mean(x[k][mask] ** 2))) for k in range(x.shape[0])]
        summary["rms"].setdefault(lab, {})[v] = rms
        ax.bar(np.arange(1, len(rms) + 1) + (i - (len(labels) - 1) / 2) * width, rms, width,
               label=lab, color=colors[i])
    ax.set_xlabel("category")
    ax.set_title(f"rms increment, {t} (cells with ice)")
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(args.out, "categories.png"), dpi=110)
plt.close(fig)

for lab in labels:
    for hemi, sel in (("north", lat > 0), ("south", lat < 0)):
        summary["change"].setdefault(lab, {})[hemi] = {
            "area_km2": float(np.sum(inc[lab]["aicen"].sum(0)[sel] * cell[sel]) / 1e6),
            "volume_km3": float(np.sum(inc[lab]["vicen"].sum(0)[sel] * cell[sel]) / 1e9),
            "snow_km3": float(np.sum(inc[lab]["vsnon"].sum(0)[sel] * cell[sel]) / 1e9)}

ncat = ab.shape[0]
fig, axs = plt.subplots(len(labels), ncat, figsize=(3.6 * ncat, 3.6 * len(labels)),
                        squeeze=False)
for r, lab in enumerate(labels):
    d = inc[lab]
    for k in range(ncat):
        ok = (ab[k] > 1e-3) & (np.abs(d["aicen"][k]) > 1e-6)
        hb = np.where(ab[k] > 0, vb[k] / np.maximum(ab[k], 1e-12), 0.0)
        da = d["aicen"][k][ok]
        x = (hb * d["aicen"][k])[ok]
        y = d["vicen"][k][ok]
        z = d["vsnon"][k][ok]
        ax = axs[r, k]
        key = str(k + 1)

        def corr(u, w):
            return float(np.corrcoef(u, w)[0, 1]) if u.size > 2 and np.std(w) > 0 else float("nan")
        summary["corr_da_dv"].setdefault(lab, {})[key] = corr(da, y)
        summary["corr_da_dvs"].setdefault(lab, {})[key] = corr(da, z)
        if x.size:
            ax.hexbin(x, y, gridsize=60, bins="log", cmap="turbo", mincnt=1)
            lim = float(np.percentile(np.abs(np.concatenate([x, y])), 99.5))
            ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            slope = float(np.sum(x * y) / np.sum(x * x)) if np.sum(x * x) > 0 else float("nan")
            summary["dv_vs_hb_da_slope"].setdefault(lab, {})[key] = slope
            ax.set_title(f"{lab}, category {k + 1}\nslope {slope:.2f}, "
                         f"corr(da, dv) {summary['corr_da_dv'][lab][key]:.2f}", fontsize=9)
        ax.set_xlabel("h_b da (m)")
        if k == 0:
            ax.set_ylabel("dv (m)")
fig.suptitle(f"{pre}ice volume increment against h_b da (1:1 keeps the thickness)")
fig.tight_layout()
fig.savefig(os.path.join(args.out, "thickness.png"), dpi=90)
plt.close(fig)

# innovations per hour of the window: O-B (hofx0, the background run) and O-A (hofx1, the run
# from the analysis), the obs that passed QC in the last outer loop
t0 = None
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for i, (lab, case) in enumerate(zip(labels, args.cases)):
    for ax, hemi in zip(axs, ("north", "south")):
        files = sorted(glob.glob(os.path.join(case, "out", f"*_{hemi}.nc"))
                       + glob.glob(os.path.join(case, "out", f"*_{hemi}_*.nc")))
        if not files:
            continue
        parts = {k: [] for k in ("ob", "hb", "ha", "qc", "t")}
        for fn in files:
            with netCDF4.Dataset(fn) as f:
                hx = sorted((g for g in f.groups if g.startswith("hofx") and g[4:].isdigit()),
                            key=lambda g: int(g[4:]))
                qcg = sorted((g for g in f.groups if g.startswith("EffectiveQC")),
                             key=lambda g: int(g[11:]))[-1]
                parts["ob"].append(np.asarray(f["ObsValue"]["seaIceFraction"][:], float))
                parts["hb"].append(np.asarray(f[hx[0]]["seaIceFraction"][:], float))
                parts["ha"].append(np.asarray(f[hx[-1]]["seaIceFraction"][:], float))
                parts["qc"].append(np.asarray(f[qcg]["seaIceFraction"][:]))
                parts["t"].append(np.asarray(f["MetaData"]["dateTime"][:], float))
        ob, hb_, ha, qc, t = (np.concatenate(parts[k]) for k in ("ob", "hb", "ha", "qc", "t"))
        win = conf["cost function"]["time window"]["begin"]
        if t0 is None:
            import datetime as dt
            t0 = dt.datetime.fromisoformat(win.replace("Z", "+00:00")).timestamp()
        ok = qc == 0
        hour = ((t - t0) // 3600).astype(int)
        omb, oma = (ob - hb_)[ok], (ob - ha)[ok]
        hr = hour[ok]
        res = {"all": {"n": int(ok.sum()), "rms_omb": float(np.sqrt(np.mean(omb ** 2))),
                       "rms_oma": float(np.sqrt(np.mean(oma ** 2))),
                       "mean_omb": float(omb.mean()), "mean_oma": float(oma.mean())}}
        hours = np.unique(hr)
        for h in hours:
            s = hr == h
            res[str(int(h))] = {"n": int(s.sum()), "rms_omb": float(np.sqrt(np.mean(omb[s] ** 2))),
                                "rms_oma": float(np.sqrt(np.mean(oma[s] ** 2))),
                                "mean_omb": float(omb[s].mean()), "mean_oma": float(oma[s].mean())}
        summary["innovations"].setdefault(lab, {})[hemi] = res
        if i == 0:
            ax.plot(hours + 0.5, [res[str(int(h))]["rms_omb"] for h in hours], "k--o",
                    label="O-B")
        ax.plot(hours + 0.5, [res[str(int(h))]["rms_oma"] for h in hours], "-o",
                color=colors[i], label=f"O-A, {lab}")
        ax.set_title(f"{hemi}: rms innovation per hour")
        ax.set_xlabel("hour of the window")
        ax.legend(fontsize=8)
fig.suptitle(f"{pre}O-B and O-A (model run from the analysis)")
fig.tight_layout()
fig.savefig(os.path.join(args.out, "innovations.png"), dpi=110)
plt.close(fig)

json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
print(json.dumps({k: summary[k] for k in ("outer loops", "repair", "change", "corr_da_dv",
                                          "dv_vs_hb_da_slope")}, indent=1))
for lab in labels:
    for hemi in ("north", "south"):
        a = summary["innovations"].get(lab, {}).get(hemi, {}).get("all")
        if a:
            print(f"{lab:24s} {hemi}: n {a['n']} rms O-B {a['rms_omb']:.4f} O-A {a['rms_oma']:.4f}")
