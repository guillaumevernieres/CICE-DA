#!/usr/bin/env python3
"""Diagnostics of an ice_var.x 4D-Var case (make_var_case.py layout).

Usage: var_diagnostics.py <case dir> [--hgrid ocean_hgrid.nc] [--figures <dir>] [--json <file>]
                          [--check]

Reads <case>/var.yaml, var.log, out/*.nc (obs-space output), increment.nc (the 4D-Var increment
of aicen, vicen, vsnon at the window start), analysis.nc (after the model's repair) and the
background restart, and reports:
  - the minimization: J, Jb, Jo per inner iteration, the gradient norm reduction, the adjoint
    tests of the run (model, obs operator, online), the nonlinear Jo before and after
  - per obs space and hemisphere: obs used, O-B and O-A (mean, rms); a passive space is
    monitored only (independent check)
  - the increment per category: rms of da, dv, dvs, and the global area and volume change per
    hemisphere (with --hgrid: in km2 and km3)
  - the volume increment the strong-constraint 4D-Var made from concentration obs alone (B is
    univariate): dv against h_b da, h_b the background thickness of the category (dv = h_b da
    keeps the thickness), and the implied thickness change dh = (dv - h_b da) / a_b
  - the repair the model applied to the analysis (StateRepair: bounds, new ice, rebinning)
With the physical balance (TorchBalance outer blocks), --check also asks for the balance's
area-volume relation in the increment: dv correlated with h_b da (corr > 0.7) in every category
with ice.
With --figures (matplotlib, cartopy): polar stereographic maps (cells drawn with pcolormesh,
land, the background ice edge) of the background concentration, the increments of total
concentration and volume, and O-B, O-A of each obs space. With --check (test): the
adjoint tests below 1e-10, the run finished, Jo/n of the assimilated obs reduced by half (and
with a displacement analysis, a nonzero displacement in the last run of the model).
"""
import argparse
import glob
import json
import os
import re
import sys

import netCDF4
import numpy as np
import yaml

p = argparse.ArgumentParser()
p.add_argument("case")
p.add_argument("--hgrid")
p.add_argument("--figures")
p.add_argument("--json")
p.add_argument("--check", action="store_true")
a = p.parse_args()

case = os.path.abspath(a.case)
conf = yaml.safe_load(open(os.path.join(case, "var.yaml")))
cf = conf["cost function"]
bio = cf["background"]["io"]
bkg = os.path.join(bio["datapath"], bio["restart_file"])
passive = {o["obs space"]["name"]: any(f.get("action", {}).get("name") == "passivate"
                                       for f in o.get("obs filters", []))
           for o in cf["observations"]["observers"]}
rep = {"case": case}

# --- log ---------------------------------------------------------------------------------------
log = open(os.path.join(case, "var.log")).read()
fl = r"([-+0-9.eE]+)"
rep["finished"] = "with status = 0" in log
jo = [(m.group(1), float(m.group(2)), int(m.group(3)), float(m.group(4)))
      for m in re.finditer(r"Nonlinear Jo\((\S+)\) = " + fl + r", nobs = (\d+), Jo/n = " + fl,
                           log)]
spaces = list(dict.fromkeys(j[0] for j in jo))
rep["Jo/n"] = {s: [j[3] for j in jo if j[0] == s] for s in spaces}
rep["nobs"] = {s: [j[2] for j in jo if j[0] == s] for s in spaces}
it = [(int(m.group(1)), float(m.group(2)))
      for m in re.finditer(r"Quadratic cost function: J   \((\d+) *\) = " + fl, log)]
rep["J"] = [j for _, j in it]
outer = []
for i, j in it:
    if i == 0:
        outer.append([])
    outer[-1].append(j)
rep["J per outer loop"] = [[round(x, 4) for x in o] for o in outer]
rep["Jb"] = [float(m.group(1)) for m in re.finditer(r"Quadratic cost function: Jb  \(\d+ *\) = "
                                                     + fl, log)]
red = [float(m.group(1)) for m in re.finditer(r"Norm reduction \(\d+ *\) = " + fl, log)]
rep["gradient norm reduction"] = red[-1] if red else None
rep["inner iterations"] = max((i for i, _ in it), default=0)
tests = {}
for name, key in (("model", "M adjoint test"), ("obs", "H adjoint test"),
                  ("online", "G adjoint test")):
    v = [abs(float(m.group(1))) for m in re.finditer(key + r": normalized difference : " + fl,
                                                      log)]
    if v:
        tests[name] = max(v)
rep["adjoint tests (max normalized difference)"] = tests
rp = re.findall(r"IceModel repair of the State at \S+: (.*) \(category values", log)
rep["repair of the analysis"] = rp[-1] if rp else None
rep["repair of the background"] = rp[0] if rp else None
disp = [float(m.group(1)) for m in re.finditer(
    r"IceModel displacement at \S+: largest " + fl + " km", log)]
displacement = cf["model"].get("displacement", {}).get("enabled", False)
if displacement:
    # per run of the model: the background's (0), then each outer loop's and the final one
    rep["largest displacement (km) per model run"] = disp
tl = re.findall(r"IceLinearModel: step \d+ of \d+: .*", log)
rep["linear model steps"] = len(tl)

# --- grid ----------------------------------------------------------------------------------------
lat = lon = area = None
if a.hgrid is None:
    a.hgrid = cf["geometry"]["ocean_hgrid"]
if a.hgrid:
    with netCDF4.Dataset(a.hgrid) as g:
        lon = g["x"][1::2, 1::2]
        lat = g["y"][1::2, 1::2]
        sa = g["area"][:]
        area = sa[0::2, 0::2] + sa[1::2, 0::2] + sa[0::2, 1::2] + sa[1::2, 1::2]

# --- obs space -----------------------------------------------------------------------------------
obs = {}
obsdata = {}
for path in sorted(glob.glob(os.path.join(case, "out", "*.nc"))):
    name = re.sub(r"(_\d{4})?\.nc$", "", os.path.basename(path))
    with netCDF4.Dataset(path) as f:
        y = f["ObsValue/seaIceFraction"][:].filled(np.nan)
        olat = f["MetaData/latitude"][:].filled(np.nan)
        olon = f["MetaData/longitude"][:].filled(np.nan)
        qc0 = f["EffectiveQC0/seaIceFraction"][:]
        qc1 = f["EffectiveQC1/seaIceFraction"][:] if "EffectiveQC1" in f.groups else qc0
        omb = f["ombg/seaIceFraction"][:].filled(np.nan) if "ombg" in f.groups else None
        oma = f["oman/seaIceFraction"][:].filled(np.nan) if "oman" in f.groups else None
    ok = np.isin(qc0, (0, 1)) & np.isin(qc1, (0, 1))
    d = {"passive": passive.get(name, False), "locations": int(len(y)), "used": int(ok.sum())}
    for hemi, m in (("north", olat > 0), ("south", olat < 0)):
        mm = ok & m
        h = {"n": int(mm.sum())}
        for key, x in (("O-B", omb), ("O-A", oma)):
            if x is not None and mm.any():
                h[key] = {"mean": float(np.nanmean(x[mm])),
                          "rms": float(np.sqrt(np.nanmean(x[mm] ** 2)))}
        d[hemi] = h
    obs[name] = d
    obsdata[name] = (olat, olon, omb, oma, ok)
rep["obs"] = obs

# --- increment -----------------------------------------------------------------------------------
b = netCDF4.Dataset(bkg)
incs = sorted(glob.glob(os.path.join(case, "increment_*.nc")),
              key=lambda f: int(re.search(r"_(\d+)\.nc$", f).group(1)))
if not incs:
    incs = [os.path.join(case, "increment.nc")]
inc = {}
for path in incs:  # the analysis increment: the sum over the outer loops
    with netCDF4.Dataset(path) as f:
        for v in ("aicen", "vicen", "vsnon"):
            inc[v] = inc.get(v, 0.0) + f[v][:].astype(float)
rep["outer loops"] = len(incs)
an = netCDF4.Dataset(os.path.join(case, "analysis.nc"))
ab, vb, sb = (b[v][:].astype(float) for v in ("aicen", "vicen", "vsnon"))
da, dv, ds = (inc[v] for v in ("aicen", "vicen", "vsnon"))
aa, va = an["aicen"][:].astype(float), an["vicen"][:].astype(float)
ncat, nj, ni = ab.shape
if area is None:
    area = np.ones((nj, ni))
north = lat > 0 if lat is not None else np.repeat((np.arange(nj) >= nj // 2)[:, None], ni, 1)
unit_a, unit_v = (1e-6, 1e-9) if a.hgrid else (1.0, 1.0)  # km2, km3
cats = []
for k in range(ncat):
    c = {"rms da": float(np.sqrt((da[k] ** 2).mean())), "rms dv": float(np.sqrt((dv[k] ** 2).mean())),
         "rms dvs": float(np.sqrt((ds[k] ** 2).mean()))}
    m = ab[k] > 1e-3
    if m.any() and np.abs(da[k][m]).max() > 0:
        hb = vb[k][m] / ab[k][m]
        x, yv = hb * da[k][m], dv[k][m]
        c["n with ice"] = int(m.sum())
        c["slope dv on h_b da"] = float((x * yv).sum() / max((x * x).sum(), 1e-300))
        c["corr dv, h_b da"] = float(np.corrcoef(x, yv)[0, 1]) if x.std() > 0 and yv.std() > 0 \
            else None
        c["rms dv / rms h_b da"] = float(np.sqrt((yv ** 2).mean() / max((x ** 2).mean(), 1e-300)))
        dh = (yv - x) / ab[k][m]
        c["implied dh (m): rms"] = float(np.sqrt((dh ** 2).mean()))
        c["implied dh (m): mean"] = float(dh.mean())
    new = (ab[k] <= 1e-6) & (da[k] > 0)
    c["cells where da > 0 and no background ice"] = int(new.sum())
    cats.append(c)
rep["increment per category"] = cats
tot = {}
for hemi, m in (("north", north), ("south", ~north)):
    w = area * m
    tot[hemi] = {
        "area increment": float((da.sum(axis=0) * w).sum() * unit_a),
        "volume increment": float((dv.sum(axis=0) * w).sum() * unit_v),
        "snow volume increment": float((ds.sum(axis=0) * w).sum() * unit_v),
        "background area": float((ab.sum(axis=0) * w).sum() * unit_a),
        "background volume": float((vb.sum(axis=0) * w).sum() * unit_v),
        "analysis area (repaired)": float((aa.sum(axis=0) * w).sum() * unit_a),
        "analysis volume (repaired)": float((va.sum(axis=0) * w).sum() * unit_v),
    }
rep["totals" + (" (km2, km3)" if a.hgrid else " (sums of cell values)")] = tot

print(json.dumps(rep, indent=1))
if a.json:
    json.dump(rep, open(a.json, "w"), indent=1)

# --- figures -------------------------------------------------------------------------------------
if a.figures and lat is not None:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(a.figures, exist_ok=True)
    geom = cf["geometry"]
    with netCDF4.Dataset(geom["ocean_hgrid"]) as g:
        clon = g["x"][0::2, 0::2]  # cell corners
        clat = g["y"][0::2, 0::2]
    with netCDF4.Dataset(geom["ocean_topog"]) as g:
        land = g["depth"][:] <= 0.0
    res = "110m" if ni < 400 else "50m"

    def axes(fig, n, i, hemi):
        proj = ccrs.NorthPolarStereo() if hemi == "north" else ccrs.SouthPolarStereo()
        ax = fig.add_subplot(1, n, i, projection=proj)
        ax.set_extent([-180, 180, 50, 90] if hemi == "north" else [-180, 180, -90, -50],
                      ccrs.PlateCarree())
        ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", res),
                       facecolor="0.75", edgecolor="0.3", linewidth=0.4, zorder=3)
        ax.gridlines(linewidth=0.3, color="0.5", alpha=0.5)
        return ax, proj

    def mesh(ax, proj, fld, cmap, vmin, vmax, edge=True):
        # corners projected once, drawn in projection coordinates (no wrapping at the dateline)
        xy = proj.transform_points(ccrs.PlateCarree(), np.asarray(clon), np.asarray(clat))
        v = np.ma.masked_where(land, fld)
        pm = ax.pcolormesh(xy[..., 0], xy[..., 1], v, cmap=cmap, vmin=vmin, vmax=vmax,
                           transform=proj, shading="flat", zorder=1)
        if edge:  # the background ice edge (aice 0.15)
            cxy = proj.transform_points(ccrs.PlateCarree(), np.asarray(lon), np.asarray(lat))
            ax.contour(cxy[..., 0], cxy[..., 1], np.ma.masked_where(land, ab.sum(axis=0)),
                       levels=[0.15], colors="k", linewidths=0.8, transform=proj, zorder=2)
        return pm

    def sym(v, sel):
        x = np.abs(v[sel & ~land])
        x = x[x > 0]
        return float(np.percentile(x, 99)) if x.size else 1.0

    fields = [("background aice", ab.sum(axis=0), "turbo", (0.0, 1.0)),
              ("4D-Var increment of aice", da.sum(axis=0), "seismic", None),
              ("4D-Var increment of ice volume (m)", dv.sum(axis=0), "seismic", None),
              ("analysis - background aice (after repair)", aa.sum(axis=0) - ab.sum(axis=0),
               "seismic", None)]
    for hemi in ("north", "south"):
        sel = lat > 50 if hemi == "north" else lat < -50
        fig = plt.figure(figsize=(5.0 * len(fields), 5.4))
        for i, (title, fld, cmap, rng) in enumerate(fields):
            ax, proj = axes(fig, len(fields), i + 1, hemi)
            if rng is None:
                r = sym(fld, sel)
                rng = (-r, r)
            pm = mesh(ax, proj, fld, cmap, *rng)
            ax.set_title(title, fontsize=10)
            fig.colorbar(pm, ax=ax, shrink=0.75, orientation="horizontal", pad=0.04)
        fig.suptitle(f"4D-Var, {hemi}ern hemisphere (black: background ice edge, aice 0.15)")
        fig.tight_layout()
        fig.savefig(os.path.join(a.figures, f"increment_{hemi}.png"), dpi=130)
        plt.close(fig)
        for name, (olat, olon, omb, oma, ok) in obsdata.items():
            m = ok & ((olat > 50) if hemi == "north" else (olat < -50))
            if not m.any() or omb is None or oma is None:
                continue
            s = float(np.nanpercentile(np.abs(omb[m]), 98)) or 0.1
            fig = plt.figure(figsize=(10.4, 5.6))
            for i, (title, v) in enumerate((("O-B", omb[m]), ("O-A", oma[m]))):
                ax, proj = axes(fig, 2, i + 1, hemi)
                sc = ax.scatter(olon[m], olat[m], c=v, s=4 if m.sum() > 20000 else 30,
                                cmap="seismic", vmin=-s, vmax=s, linewidths=0,
                                transform=ccrs.PlateCarree(), zorder=2)
                ax.set_title(f"{name} {title}: mean {np.nanmean(v):+.3f}, rms "
                             f"{np.sqrt(np.nanmean(v ** 2)):.3f}", fontsize=10)
                fig.colorbar(sc, ax=ax, shrink=0.75, orientation="horizontal", pad=0.04)
            fig.tight_layout()
            fig.savefig(os.path.join(a.figures, f"departures_{name}_{hemi}.png"), dpi=130)
            plt.close(fig)

# --- check (test) --------------------------------------------------------------------------------
if a.check:
    ok = rep["finished"]
    for k, v in tests.items():
        ok &= v < 1e-10
        print(f"var_diagnostics: {k} adjoint test {v:.3g}")
    ok &= set(tests) == {"model", "obs", "online"}
    for s, v in rep["Jo/n"].items():
        if obs.get(s, {}).get("passive"):
            continue
        print(f"var_diagnostics: {s} Jo/n {v[0]:.4g} -> {v[-1]:.4g}")
        ok &= len(v) >= 2 and v[-1] < 0.5 * v[0]
    # an area increment; no volume increment is required: with the transport TL alone (column
    # physics: none) concentration obs give no gradient on the volumes
    ok &= any(c["rms da"] > 0 for c in cats)
    balance = any(b_.get("saber block name") == "TorchBalance"
                  for b_ in cf["background error"].get("saber outer blocks", []))
    if balance:
        # relation A of the balance: area changes at fixed thickness, dv = h_b da (plus the
        # unbalanced volume increment)
        for k, c in enumerate(cats):
            if c.get("n with ice", 0) < 20 or c.get("corr dv, h_b da") is None:
                continue
            print(f"var_diagnostics: category {k + 1}: corr(dv, h_b da) "
                  f"{c['corr dv, h_b da']:.3f}, slope {c['slope dv on h_b da']:.3f}")
            ok &= c["corr dv, h_b da"] > 0.7
    if displacement:
        # the analysis is displaced
        print(f"var_diagnostics: largest displacement per model run (km) {disp}")
        ok &= len(disp) >= 2 and disp[-1] > 0
        # the displaced analysis is written, and differs from the background
        dout = cf["model"]["displacement"]["output"]
        with netCDF4.Dataset(os.path.join(dout["datapath"], dout["restart_file"])) as f:
            ad = f["aicen"][:]
        with netCDF4.Dataset(bkg) as f:
            changed = int((np.abs(ad - f["aicen"][:]).sum(axis=0) > 1e-12).sum())
        print(f"var_diagnostics: the displaced analysis differs from the background at {changed} "
              "cells")
        ok &= changed > 0
    print("OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)
