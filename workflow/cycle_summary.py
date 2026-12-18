#!/usr/bin/env python3
"""One line per cycle: Jo/n per outer loop and O-B / O-A rms per obs space.

Usage: cycle_summary.py <cycle> <var case dir>

Jo/n from the Nonlinear Jo lines of var.log (first: the background, last: the final
evaluation); O-B from hofx0, O-A from the last hofx<k> of out/*.nc, both at the obs that passed
the last evaluation's QC.
"""
import glob
import os
import re
import sys

import netCDF4
import numpy as np

cycle, case = sys.argv[1], sys.argv[2]
log = open(os.path.join(case, "var.log")).read()
jon = {}
for m in re.finditer(r"Nonlinear Jo\((\S+)\) = \S+, nobs = \d+, Jo/n = ([-+0-9.eE]+)", log):
    jon.setdefault(m.group(1), []).append(float(m.group(2)))
parts = [cycle]
for path in sorted(glob.glob(os.path.join(case, "out", "*.nc"))):
    name = os.path.splitext(os.path.basename(path))[0]
    with netCDF4.Dataset(path) as f:
        k = max(int(g[4:]) for g in f.groups if re.fullmatch(r"hofx\d+", g))
        qg = f"EffectiveQC{k}" if f"EffectiveQC{k}" in f.groups else "EffectiveQC0"
        ok = np.isin(f[f"{qg}/seaIceFraction"][:], (0, 1))
        y = f["ObsValue/seaIceFraction"][:].filled(np.nan)
        omb = (y - f["hofx0/seaIceFraction"][:].filled(np.nan))[ok]
        oma = (y - f[f"hofx{k}/seaIceFraction"][:].filled(np.nan))[ok]
    rms = lambda x: float(np.sqrt(np.nanmean(x ** 2))) if x.size else float("nan")
    j = jon.get(name, [])
    parts.append(f"{name}: n {int(ok.sum())}, O-B {rms(omb):.4f}, O-A {rms(oma):.4f}, "
                 f"Jo/n {' '.join(f'{v:.3f}' for v in j)}")
print(" | ".join(parts))
