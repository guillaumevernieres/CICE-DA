#!/usr/bin/env python3
"""Compare the analytic-forcing forecasts of this model with standalone CICE (M6).

Usage: compare_forecast.py <rundir> <grid history file> <initial restart> <out.json>

<rundir> holds this model's restarts (analytic_<config>.YYYY-MM-DD-SSSSS.nc) and the CICE runs
(cice_<variant>/restart/iced.YYYY-MM-DD-SSSSS.nc). At every time both have, by hemisphere:
  - for each pair (model, reference): aice, hi, hs bias and RMS over the cells where either has
    ice (aice > 0.01), Tsfc RMS where both have aice > 0.15, ice-edge displacement at 0.15
    (IIEE / reference edge length), velocity RMS difference and correlation on the U points
    where both solve the momentum equation;
  - for each run, and for persistence (the initial restart): total area, extent, ice and snow
    volume.
Pairs: columns-thermo (column physics), mevp-matched (same algorithms), mevp-gfs,
mevp_mpdata-gfs (mEVP with MPDATA transport against CICE's EVP and remapping), mevp_mpdata-mevp,
freedrift-gfs, matched-gfs (CICE against CICE: the size of the EVP/remap choice) and
persistence-gfs.
"""
import glob
import json
import os
import re
import sys

import numpy as np

from cice_stats import edge, grid, restart, stats, totals, velocity

rundir, gridfile, initial, out = sys.argv[1:5]
g = grid(gridfile)
nh = g["lat"] > 0.0
regions = {"north": nh, "south": ~nh}

RUNS = {"columns": "analytic_columns.{}.nc", "freedrift": "analytic_freedrift.{}.nc",
        "mevp": "analytic_mevp.{}.nc", "mevp_mpdata": "analytic_mevp_mpdata.{}.nc",
        "gfs": "cice_gfs/restart/iced.{}.nc",
        "matched": "cice_matched/restart/iced.{}.nc", "thermo": "cice_thermo/restart/iced.{}.nc"}
PAIRS = [("columns", "thermo"), ("mevp", "matched"), ("mevp", "gfs"), ("mevp_mpdata", "gfs"),
         ("mevp_mpdata", "mevp"), ("freedrift", "gfs"),
         ("matched", "gfs"), ("persistence", "gfs"), ("persistence", "thermo")]

stamps = sorted({re.search(r"(\d{4}-\d\d-\d\d-\d{5})\.nc$", f).group(1)
                 for f in glob.glob(os.path.join(rundir, "cice_*/restart/iced.*.nc"))})
init = restart(initial)
results = {"times": [], "pairs": {f"{a}-{b}": [] for a, b in PAIRS},
           "totals": {r: [] for r in ["persistence"] + list(RUNS)}}
for st in stamps:
    fields = {"persistence": init}
    for r, pat in RUNS.items():
        path = os.path.join(rundir, pat.format(st))
        if os.path.exists(path):
            fields[r] = restart(path)
    results["times"].append(st)
    for r in results["totals"]:
        results["totals"][r].append({rn: totals(fields[r], g, reg) for rn, reg in regions.items()}
                                    if r in fields else None)
    for a, b in PAIRS:
        if a not in fields or b not in fields:
            results["pairs"][f"{a}-{b}"].append(None)
            continue
        m, ref = fields[a], fields[b]
        res = {}
        for rn, reg in regions.items():
            either = reg & g["tmask"] & ((m["aice"] > 0.01) | (ref["aice"] > 0.01))
            both = reg & (m["aice"] > 0.15) & (ref["aice"] > 0.15)
            res[rn] = {"aice": stats(m["aice"], ref["aice"], either),
                       "hi": stats(m["hi"], ref["hi"], either),
                       "hs": stats(m["hs"], ref["hs"], either),
                       "Tsfc": stats(m["Tsfc"], ref["Tsfc"], both),
                       "edge": edge(m["aice"], ref["aice"], g, reg),
                       "velocity": velocity(m, ref, g, reg)}
        results["pairs"][f"{a}-{b}"].append(res)

with open(out, "w") as f:
    json.dump(results, f, indent=1)

for pair, series in results["pairs"].items():
    for st, res in zip(results["times"], series):
        if res is None:
            continue
        for rn in ("north", "south"):
            x = res[rn]
            v = x["velocity"]
            print(f"{pair:20s} {st} {rn:5s} aice rms {x['aice'].get('rms', np.nan):.4f} "
                  f"bias {x['aice'].get('bias', np.nan):+.4f} | hi rms {x['hi'].get('rms', np.nan):.4f} "
                  f"| hs rms {x['hs'].get('rms', np.nan):.4f} | Tsfc rms {x['Tsfc'].get('rms', np.nan):.3f} "
                  f"| edge {x['edge']['displacement_km']:.1f} km | u rms {v.get('rms_vector_diff', np.nan):.3f} "
                  f"corr {v.get('corr', np.nan):.2f}")
