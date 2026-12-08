#!/usr/bin/env python
"""Maps of balance_diagnostics.py's output (run with the gdas-marine-viz venv, cartopy).

  plot_balance_diagnostics.py <diag dir> --hgrid ocean_hgrid.nc --bkg <cice restart>
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs  # noqa: E402
import cartopy.feature as cfeature  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import netCDF4  # noqa: E402
import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("diag")
ap.add_argument("--hgrid", required=True)
ap.add_argument("--bkg", required=True)
a = ap.parse_args()
D = netCDF4.Dataset(os.path.join(a.diag, "diagnostics.nc"))
S = json.load(open(os.path.join(a.diag, "summary.json")))
with netCDF4.Dataset(a.hgrid) as g:
    lon, lat = np.asarray(g["x"][1::2, 1::2]), np.asarray(g["y"][1::2, 1::2])
    clon, clat = np.asarray(g["x"][0::2, 0::2]), np.asarray(g["y"][0::2, 0::2])
with netCDF4.Dataset(a.bkg) as f:
    ab = np.asarray(f["aicen"][:], float).sum(0)

HEMIS = (("north", ccrs.NorthPolarStereo(), lat > 40, [-180, 180, 55, 90]),
         ("south", ccrs.SouthPolarStereo(), lat < -40, [-180, 180, -90, -52]))
XY = {h: (pr.transform_points(ccrs.PlateCarree(), clon, clat),
          pr.transform_points(ccrs.PlateCarree(), lon, lat)) for h, pr, _, _ in HEMIS}


def var(name):
    key = (name.replace("(", "_").replace(")", "").replace(", ", "__").replace("[", "_")
           .replace("]", ""))
    return np.asarray(D[key][:], float)


def gridmap(fig, nr, nc, i, hemi, x, title, cmap, vmin, vmax):
    h, pr, sel, ext = next(t for t in HEMIS if t[0] == hemi)
    ax = fig.add_subplot(nr, nc, i, projection=pr)
    ax.set_extent(ext, ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor="0.8", zorder=3)
    ax.coastlines(lw=0.3, zorder=4)
    xy, cxy = XY[hemi]
    pm = ax.pcolormesh(xy[..., 0], xy[..., 1], np.where(sel, x, np.nan), cmap=cmap, vmin=vmin,
                       vmax=vmax, transform=pr, rasterized=True, zorder=1)
    ax.contour(cxy[..., 0], cxy[..., 1], np.where(sel, ab, np.nan), levels=[0.15], colors="k",
               linewidths=0.5, transform=pr, zorder=2)
    ax.set_title(title, fontsize=8)
    fig.colorbar(pm, ax=ax, shrink=0.75, orientation="horizontal", pad=0.03)


def sym(*xs, q=99.0):
    r = np.concatenate([np.abs(x[np.isfinite(x)]).ravel() for x in xs])
    r = r[r > 0]
    return float(np.percentile(r, q)) if r.size else 1e-6


# ---- implied correlations
cl = ["corr(aice, vice)", "corr(vice, vsno)", "corr(sea_ice_category2_volume, "
      "sea_ice_category2_surface_temperature)", "corr(sea_ice_category2_surface_temperature, "
      "sea_ice_category2_enthalpy[1])", "corr(aice, sst)", "corr(vice, sss)"]
short = ["aice, vice", "vice, vsno", "v2, Tsfc2", "Tsfc2, q2 (layer 1)", "aice, SST", "vice, SSS"]
fig = plt.figure(figsize=(3.2 * len(cl), 7))
for r, (hemi, _, _, _) in enumerate(HEMIS):
    for c, (name, lab) in enumerate(zip(cl, short)):
        gridmap(fig, 2, len(cl), r * len(cl) + c + 1, hemi, var(name), f"{hemi}: corr({lab})",
                "seismic", -1, 1)
fig.suptitle("Correlations implied by B = K S S K^T (none with K = I); black: aice 0.15")
fig.savefig(os.path.join(a.diag, "correlations.png"), dpi=80)
plt.close(fig)

# ---- single-observation responses
cols = [("daice", "aice"), ("dhi", "ice thickness (m)"), ("dhs", "snow depth (m)"),
        ("dtsfc", "Tsfc (K)"), ("dqice_MJm3", "q ice (MJ/m3)"), ("dsst", "SST (K)"),
        ("dsss", "SSS (psu)")]
units = {"concentration": "per unit innovation", "freeboard_lidar": "per m of lidar freeboard",
         "freeboard_ku": "per m of Ku-radar freeboard", "sst": "per K of SST",
         "sss": "per psu of SSS"}
for kind, u in units.items():
    fig = plt.figure(figsize=(3.0 * len(cols), 13))
    for r, (hemi, bal) in enumerate([(h, b) for h, _, _, _ in HEMIS for b in ("I", "K")]):
        for c, (k, lab) in enumerate(cols):
            x = var(f"resp_{kind}_{bal}_{k}")
            vm = sym(var(f"resp_{kind}_I_{k}"), var(f"resp_{kind}_K_{k}"))
            gridmap(fig, 4, len(cols), r * len(cols) + c + 1, hemi, x,
                    f"{hemi}, K={bal}: d{lab}", "seismic", -vm, vm)
    fig.suptitle(f"Single-observation response B H^T / (H B H^T + R) at every point, {kind} "
                 f"({u}); K = I: no balance")
    fig.savefig(os.path.join(a.diag, f"single_obs_{kind}.png"), dpi=70)
    plt.close(fig)

# ---- outer-1 increment, unbalanced and balanced
cols = [("daice", "aice"), ("dhi", "ice thickness (m)"), ("dhs", "snow depth (m)"),
        ("dtsfc", "Tsfc (K)"), ("dqice_MJm3", "q ice (MJ/m3)"), ("dsst", "SST (K)"),
        ("dsss", "SSS (psu)")]
fixed = {"dhi": 0.1, "dhs": 0.03}
fig = plt.figure(figsize=(3.0 * len(cols), 13))
for r, (hemi, tag) in enumerate([(h, t) for h, _, _, _ in HEMIS
                                 for t in ("unbalanced", "balanced")]):
    for c, (k, lab) in enumerate(cols):
        x = var(f"outer1_{tag}_{k}")
        vm = fixed.get(k) or sym(var(f"outer1_unbalanced_{k}"), var(f"outer1_balanced_{k}"))
        gridmap(fig, 4, len(cols), r * len(cols) + c + 1, hemi, x, f"{hemi}, {tag}: d{lab}",
                "seismic", -vm, vm)
sl = S["outer1_dv_vs_hda_slope"]
fig.suptitle("Outer-1 increment of the Icepack-TL 4D-Var (its a, v, vs) and K applied to it; "
             f"dV/(h dA) on the pack: unbalanced N {sl['unbalanced']['north']:.3f} "
             f"S {sl['unbalanced']['south']:.3f}, balanced N {sl['balanced']['north']:.3f} "
             f"S {sl['balanced']['south']:.3f}")
fig.savefig(os.path.join(a.diag, "outer1_increment.png"), dpi=70)
plt.close(fig)

# ---- smallest singular value of S^-1 K S, and det K
fig = plt.figure(figsize=(10, 10))
x = var("K_smallest_singular_value")
d = var("K_determinant")
for i, (hemi, _, _, _) in enumerate(HEMIS):
    gridmap(fig, 2, 2, i + 1, hemi, x, f"{hemi}: smallest singular value of S^-1 K S", "turbo",
            0, 1.0)
    gridmap(fig, 2, 2, i + 3, hemi, d, f"{hemi}: det K (1 without F1, F2)", "turbo", 0, 1)
fig.savefig(os.path.join(a.diag, "K_singular_value.png"), dpi=80)
plt.close(fig)
print("figures in", a.diag)
