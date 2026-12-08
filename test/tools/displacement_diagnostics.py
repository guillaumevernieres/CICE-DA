#!/usr/bin/env python3
"""Diagnostics of a displacement analysis (make_var_case.py --displacement) against the same case
without displacement.

Usage: displacement_diagnostics.py <displacement case> <reference case> --out <dir> [--figures]

States compared (aicen, vicen, vsnon and the tracers of category k):
  background      the background restart of the cases' var.yaml
  ref, before     background + the minimizer increments (increment_<k>.nc) of the reference case,
                  before the model's repair (tracers: the background's)
  ref, analysis   the reference's analysis.nc: the state the model starts from (repaired)
  disp, before    the same for the amplitude part of the displacement case
  disp, analysis  analysis_displaced.nc: the state the model starts from (amplitude part repaired,
                  then displaced, then the pack closed by ridging)

Writes <dir>/summary.json:
  - the displacement (sum of the minimizer increments' dx, dy): largest and rms |d| per
    hemisphere where it is above 1 m, and the number of model-run displacements in var.log;
  - per state and hemisphere: total ice area and volume, cells with negative a, v or vs, with
    aice > 1, with a category thickness outside its bounds;
  - new ice per state: categories empty in the background (a = 0) with ice (a > 1e-6), their
    count and how many have no enthalpy (qice001 = 0, the ice of the q = 0 problem);
  - per case: Jo/n of each obs space at every outer loop (var.log), and the final O-A rms per
    hemisphere (H of the final model run: the last hofx<k> of the output obs files, with the QC of
    that evaluation); with invented obs (make_invented_obs.py, MetaData/invented), O-B and O-A of
    the real and of the invented obs as well.
With --figures, per hemisphere (polar stereographic): |d| (turbo, arrows every few cells) and the
analysis-minus-background aice of both cases (seismic), the background ice edge (aice 0.15) in
black and the displaced analysis' in magenta (displacement_<hemi>.png); and the innovations
(innovations_<hemi>.png): O-B, O-A of the reference and O-A of the displacement case at the obs
(seismic, the obs that passed QC), and their histograms.
"""
import argparse
import glob
import json
import os
import re

import netCDF4
import numpy as np
import yaml

p = argparse.ArgumentParser()
p.add_argument("disp")
p.add_argument("ref")
p.add_argument("--out", required=True)
p.add_argument("--figures", action="store_true")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

cf = yaml.safe_load(open(os.path.join(a.disp, "var.yaml")))["cost function"]
bio = cf["background"]["io"]
bkg_path = os.path.join(bio["datapath"], bio["restart_file"])
geom = cf["geometry"]
with netCDF4.Dataset(geom["ocean_hgrid"]) as g:
    lon = np.asarray(g["x"][1::2, 1::2])
    lat = np.asarray(g["y"][1::2, 1::2])
    sa = np.asarray(g["area"][:])
    area = (sa[0::2, 0::2] + sa[1::2, 0::2] + sa[0::2, 1::2] + sa[1::2, 1::2]) / 1e6  # km2
    clon = np.asarray(g["x"][0::2, 0::2])
    clat = np.asarray(g["y"][0::2, 0::2])
with netCDF4.Dataset(geom["ocean_topog"]) as g:
    land = np.asarray(g["depth"][:]) <= 0.0
HEMI = {"north": (lat > 40) & ~land, "south": (lat < -40) & ~land}


def read(path, names=("aicen", "vicen", "vsnon", "qice001", "sice001", "Tsfcn")):
    with netCDF4.Dataset(path) as f:
        return {n: np.asarray(f[n][:], float) for n in names if n in f.variables}


def increments(case, names=("aicen", "vicen", "vsnon")):
    tot = None
    for path in sorted(glob.glob(os.path.join(case, "increment_*.nc"))):
        d = read(path, names)
        tot = d if tot is None else {k: tot[k] + d[k] for k in tot}
    return tot


B = read(bkg_path)
# Icepack's category bounds (kcatbound 0, 5 categories; the last one is open)
HIN = np.array([0.0, 0.6445, 1.3914, 2.4702, 4.5673, 1.0e10])


def poststate(base, inc):
    x = dict(base)
    for k in ("aicen", "vicen", "vsnon"):
        x[k] = base[k] + inc[k]
    return x


states = {
    "background": B,
    "ref, before": poststate(B, increments(a.ref)),
    "ref, analysis": read(os.path.join(a.ref, "analysis.nc")),
    "disp, before": poststate(B, increments(a.disp)),
    "disp, analysis": read(os.path.join(a.disp, "analysis_displaced.nc")),
}

rep = {"background": bkg_path, "states": {}, "new ice": {}}
empty = B["aicen"] <= 0.0
for name, x in states.items():
    A, V, VS = x["aicen"], x["vicen"], x["vsnon"]
    h = np.where(A > 1e-3, V / np.maximum(A, 1e-3), np.nan)
    with np.errstate(invalid="ignore"):
        outside = ((h < HIN[:5, None, None] - 1e-9) | (h > HIN[1:, None, None] + 1e-9)).any(0)
    s = {}
    for hemi, m in HEMI.items():
        s[hemi] = {
            "area (1e6 km2)": float((A.sum(0) * area)[m].sum() / 1e6),
            "volume (km3)": float((V.sum(0) * area)[m].sum() / 1e3),
            "negative a, v or vs (cells)": int((((A < -1e-12) | (V < -1e-12) | (VS < -1e-12))
                                                 .any(0) & m).sum()),
            "aice > 1 (cells)": int(((A.sum(0) > 1 + 1e-9) & m).sum()),
            "thickness outside its category (cells)": int((outside & m).sum()),
        }
    rep["states"][name] = s
    if name != "background":
        new = empty & (A > 1e-6)
        noq = new & (x["qice001"] == 0.0)
        rep["new ice"][name] = {
            hemi: {"categories": int((new & m[None]).sum()),
                   "without enthalpy (qice001 = 0)": int((noq & m[None]).sum()),
                   "per category": [int((new[k] & m).sum()) for k in range(new.shape[0])]}
            for hemi, m in HEMI.items()}

# --- the displacement --------------------------------------------------------------------------
D = increments(a.disp, ("dx", "dy"))
dmag = np.hypot(D["dx"], D["dy"]) / 1e3  # km
rep["displacement (km)"] = {
    hemi: {"largest": float(dmag[m].max()),
           "rms where > 1 m": float(np.sqrt(np.mean(dmag[m & (dmag > 1e-3)] ** 2)))
           if (m & (dmag > 1e-3)).any() else 0.0}
    for hemi, m in HEMI.items()}


# --- the logs and the obs ----------------------------------------------------------------------
def last_eval(f):
    """The index of the last H(x) of an output obs file (hofx0 the background, then one per
    outer loop; the last: the final evaluation)."""
    return max(int(g[4:]) for g in f.groups if re.fullmatch(r"hofx\d+", g))


def eval_qc(f, k):
    g = f"EffectiveQC{k}" if f"EffectiveQC{k}" in f.groups else "EffectiveQC0"
    return f[f"{g}/seaIceFraction"][:]


def runlog(case):
    log = open(os.path.join(case, "var.log")).read()
    fl = r"([-+0-9.eE]+)"
    jo = {}
    for m in re.finditer(r"Nonlinear Jo\((\S+)\) = " + fl + r", nobs = (\d+), Jo/n = " + fl, log):
        jo.setdefault(m.group(1), []).append(float(m.group(4)))
    disp = [float(m.group(1)) for m in re.finditer(
        r"IceModel displacement at \S+: largest " + fl + " km", log)]
    r = {"finished": "with status = 0" in log, "Jo/n per evaluation": jo}
    if disp:
        r["largest displacement per model run (km)"] = disp
    oma = {}
    for path in sorted(glob.glob(os.path.join(case, "out", "*.nc"))):
        name = re.sub(r"(_\d{4})?\.nc$", "", os.path.basename(path))
        with netCDF4.Dataset(path) as f:
            y = f["ObsValue/seaIceFraction"][:].filled(np.nan)
            k = last_eval(f)
            ok = np.isin(eval_qc(f, k), (0, 1))
            subsets = {"": np.ones_like(ok)}
            if "invented" in f["MetaData"].variables:
                inv = np.asarray(f["MetaData/invented"][:]) == 1
                subsets = {"": np.ones_like(ok), "real ": ~inv, "invented ": inv}
            for g, key in (("hofx0", "O-B"), (f"hofx{k}", "O-A")):
                hx = f[f"{g}/seaIceFraction"][:].filled(np.nan)
                for sname, sel in subsets.items():
                    d = (y - hx)[ok & sel]
                    if d.size == 0:
                        continue
                    oma.setdefault(name, {})[sname + key] = {
                        "rms": float(np.sqrt(np.nanmean(d ** 2))),
                        "mean": float(np.nanmean(d)), "n": int(np.isfinite(d).sum())}
    r["departures"] = oma
    return r


rep["disp case"] = runlog(a.disp)
rep["ref case"] = runlog(a.ref)
json.dump(rep, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
print(json.dumps(rep, indent=1))

# --- figures -------------------------------------------------------------------------------------
if a.figures:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ab = B["aicen"].sum(0)
    fields = [
        ("|d| (km)", dmag, "turbo", None),
        ("aice: ref analysis - background", states["ref, analysis"]["aicen"].sum(0) - ab,
         "seismic", "sym"),
        ("aice: displaced analysis - background", states["disp, analysis"]["aicen"].sum(0) - ab,
         "seismic", "sym"),
    ]
    adisp = states["disp, analysis"]["aicen"].sum(0)
    for hemi, m in HEMI.items():
        proj = ccrs.NorthPolarStereo() if hemi == "north" else ccrs.SouthPolarStereo()
        fig = plt.figure(figsize=(18, 6.5))
        xy = proj.transform_points(ccrs.PlateCarree(), clon, clat)
        cxy = proj.transform_points(ccrs.PlateCarree(), lon, lat)
        lim = None
        for i, (title, v, cmap, mode) in enumerate(fields):
            ax = fig.add_subplot(1, 3, i + 1, projection=proj)
            ax.set_extent([-180, 180, 50, 90] if hemi == "north" else [-180, 180, -90, -50],
                          ccrs.PlateCarree())
            ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "50m"),
                           facecolor="0.75", edgecolor="0.3", linewidth=0.4, zorder=3)
            if mode == "sym":
                if lim is None:
                    x = np.abs(v[m])
                    x = x[x > 0]
                    lim = float(np.percentile(x, 99)) if x.size else 1.0
                vmin, vmax = -lim, lim
            else:
                vmin, vmax = 0.0, max(float(v[m].max()), 1e-6)
            pm = ax.pcolormesh(xy[..., 0], xy[..., 1], np.ma.masked_where(land, v), cmap=cmap,
                               vmin=vmin, vmax=vmax, transform=proj, shading="flat", zorder=1)
            ax.contour(cxy[..., 0], cxy[..., 1], np.ma.masked_where(land, ab), levels=[0.15],
                       colors="k", linewidths=0.7, transform=proj, zorder=2)
            ax.contour(cxy[..., 0], cxy[..., 1], np.ma.masked_where(land, adisp), levels=[0.15],
                       colors="m", linewidths=0.7, transform=proj, zorder=2)
            if i == 0:
                st = 8
                u = D["dx"][::st, ::st] / 1e3
                w = D["dy"][::st, ::st] / 1e3
                big = np.hypot(u, w) > 0.05 * vmax
                ax.quiver(lon[::st, ::st][big], lat[::st, ::st][big], u[big], w[big],
                          transform=ccrs.PlateCarree(), angles="xy", scale_units="inches",
                          scale=max(vmax, 1e-6) * 2, width=0.002, zorder=4)
            ax.set_title(title)
            fig.colorbar(pm, ax=ax, shrink=0.75, orientation="horizontal", pad=0.04)
        fig.suptitle(f"displacement analysis, {hemi}: background edge black, displaced analysis "
                     "edge magenta (aice 0.15)")
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"displacement_{hemi}.png"), dpi=130)
        plt.close(fig)

    # --- innovations -----------------------------------------------------------------------------
    def departures(case, hemi):
        out = {}
        for path in sorted(glob.glob(os.path.join(case, "out", f"*{hemi}*.nc"))):
            with netCDF4.Dataset(path) as f:
                y = f["ObsValue/seaIceFraction"][:].filled(np.nan)
                k = last_eval(f)
                ok = np.isin(eval_qc(f, k), (0, 1))
                out["lon"] = np.asarray(f["MetaData/longitude"][:])[ok]
                out["lat"] = np.asarray(f["MetaData/latitude"][:])[ok]
                out["hofx0"] = (y - f["hofx0/seaIceFraction"][:].filled(np.nan))[ok]
                out["final"] = (y - f[f"hofx{k}/seaIceFraction"][:].filled(np.nan))[ok]
        return out

    for hemi in HEMI:
        r, d = departures(a.ref, hemi), departures(a.disp, hemi)
        if not r:
            continue
        proj = ccrs.NorthPolarStereo() if hemi == "north" else ccrs.SouthPolarStereo()
        panels = [("O-B", r["hofx0"]), ("O-A reference (FGAT)", r["final"]),
                  ("O-A displacement", d["final"])]
        lim = float(np.nanpercentile(np.abs(r["hofx0"]), 99))
        fig = plt.figure(figsize=(22, 6.5))
        for i, (title, v) in enumerate(panels):
            ax = fig.add_subplot(1, 4, i + 1, projection=proj)
            ax.set_extent([-180, 180, 50, 90] if hemi == "north" else [-180, 180, -90, -50],
                          ccrs.PlateCarree())
            ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "50m"),
                           facecolor="0.75", edgecolor="0.3", linewidth=0.4, zorder=3)
            lo, la = (r["lon"], r["lat"]) if i < 2 else (d["lon"], d["lat"])
            order = np.argsort(np.abs(v))  # the largest on top
            sc = ax.scatter(lo[order], la[order], c=v[order], s=1.5, cmap="seismic", vmin=-lim,
                            vmax=lim, transform=ccrs.PlateCarree(), zorder=2)
            ax.set_title(f"{title}: rms {np.sqrt(np.nanmean(v ** 2)):.4f}, "
                         f"mean {np.nanmean(v):+.4f}")
            fig.colorbar(sc, ax=ax, shrink=0.75, orientation="horizontal", pad=0.04)
        ax = fig.add_subplot(1, 4, 4)
        bins = np.linspace(-lim, lim, 81)
        for (title, v), c in zip(panels, ("0.4", "tab:blue", "tab:red")):
            ax.hist(v, bins=bins, histtype="step", color=c, label=title, log=True)
        ax.set_xlabel("obs - model (concentration)")
        ax.set_ylabel("obs")
        ax.legend()
        ax.set_title(f"{len(r['hofx0'])} obs")
        fig.suptitle(f"AMSR3 concentration innovations, {hemi}")
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"innovations_{hemi}.png"), dpi=130)
        plt.close(fig)
