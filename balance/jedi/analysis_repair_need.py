#!/usr/bin/env python
"""Bound violations of bkg + sum of the minimizer increments (increment_<k>.nc) of ice_var.x runs,
before any repair, and the size of the thermodynamic increments. Polar (|lat| > 40) ocean cells.

  analysis_repair_need.py <bkg restart> <hgrid> <run dir> [<run dir> ...] --out summary.json
"""
import argparse
import glob
import json
import os
import sys

import netCDF4
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from icebalance.constants import HIN_MAX, HI_MIN  # noqa: E402
from icebalance.physics import PHYSICS as ph  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("bkg")
ap.add_argument("hgrid")
ap.add_argument("runs", nargs="+")
ap.add_argument("--out", required=True)
a = ap.parse_args()
with netCDF4.Dataset(a.hgrid) as g:
    lat = np.asarray(g["y"][1::2, 1::2])
    ar = np.asarray(g["area"][:])
    area = (ar[0::2, 0::2] + ar[1::2, 0::2] + ar[0::2, 1::2] + ar[1::2, 1::2]) / 1e6
TH = ["Tsfcn", "qsno001"] + [f"qice00{k}" for k in range(1, 8)] + [f"sice00{k}" for k in range(1, 8)]


def read(path, names=("aicen", "vicen", "vsnon") + tuple(TH)):
    with netCDF4.Dataset(path) as f:
        return {n: np.asarray(f[n][:], float) for n in names if n in f.variables}


B = read(a.bkg)
pol = np.abs(lat) > 40
out = {}
for run in a.runs:
    incs = sorted(glob.glob(os.path.join(run, "increment_*.nc")))
    D = None
    for p in incs:
        d = read(p)
        D = d if D is None else {k: D[k] + d[k] for k in D}
    X = {k: B[k] + D[k] for k in B}
    A, V, VS = X["aicen"], X["vicen"], X["vsnon"]
    r = {}

    def add(name, m):
        m = m & pol
        r[name] = {"count": int(m.sum()), "area_km2": float(area[m].sum())}

    add("negative a (cells)", (A < -1e-12).any(0))
    add("negative v (cells)", (V < -1e-12).any(0))
    add("negative vs (cells)", (VS < -1e-12).any(0))
    add("aice > 1", A.sum(0) > 1 + 1e-9)
    h = np.where(A > 1e-3, V / np.maximum(A, 1e-3), np.nan)
    lo = np.array(HIN_MAX[:5])[:, None, None]
    hi = np.array(HIN_MAX[1:6])[:, None, None]
    add("h outside its category (cells)", ((h < lo) | (h > hi)).any(0))
    add("h < hi_min (cells)", (h < HI_MIN).any(0))
    add("Tsfc > 0 (cells)", ((X["Tsfcn"] > 0) & (A > 1e-3)).any(0))
    qm = np.zeros(A.shape, bool)
    for k in range(1, 8):
        qmelt = ph.melting_enthalpy(torch.tensor(X[f"sice00{k}"])).numpy()
        qm |= (X[f"qice00{k}"] > qmelt) & (A > 1e-3)
    add("q > q_melt (cells)", qm.any(0))
    # thermodynamic increments where the background has ice in the category
    ice = B["aicen"] > 1e-3
    th = {}
    for k in ("Tsfcn", "qice001", "qice004", "qice007", "qsno001", "sice001"):
        x = D[k][ice & pol[None]]
        th[k] = {"rms": float(np.sqrt(np.mean(x ** 2))), "mean": float(x.mean())}
    # thickness and snow-depth change of the aggregate, pack (aice_b > 0.15)
    Ab, Vb, VSb = B["aicen"].sum(0), B["vicen"].sum(0), B["vsnon"].sum(0)
    Aa, Va, VSa = A.sum(0), V.sum(0), VS.sum(0)
    pk = pol & (Ab > 0.15) & (Aa > 0.15)
    dh = Va[pk] / Aa[pk] - Vb[pk] / Ab[pk]
    dhs = VSa[pk] / Aa[pk] - VSb[pk] / Ab[pk]
    agg = {}
    for hemi, s in (("north", lat[pk] > 0), ("south", lat[pk] < 0)):
        agg[hemi] = {"dh_rms": float(np.sqrt(np.mean(dh[s] ** 2))), "dh_mean": float(dh[s].mean()),
                     "dhs_rms": float(np.sqrt(np.mean(dhs[s] ** 2))), "dhs_mean": float(dhs[s].mean()),
                     "dV_km3": float(np.sum(((Va - Vb) * area)[pol & ((lat > 0) == (hemi == "north"))]) / 1e3)}
    out[os.path.basename(os.path.normpath(run))] = {"repair need": r, "thermo increments": th,
                                                    "aggregate": agg, "n_increments": len(incs)}
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps(out, indent=1))
