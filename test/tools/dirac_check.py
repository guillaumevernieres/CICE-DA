#!/usr/bin/env python3
"""Check of the Dirac test of a displacement analysis' B (make_var_case.py --displacement,
ice_var.x errortoolbox dirac.yaml): in dirac_out.nc,
  - the eastward displacement (dx) peaks at sigma_d^2 (the correlation is normalised: 1 at the
    Dirac point, to the normalisation's sampling error); with a diffusion group for the
    displacement it spreads beyond the Dirac point, with the identity it is nonzero at the Dirac
    points only;
  - the area of category 1 (identity correlation, --correlation identity) is nonzero at one cell
    only: the ice controls' B is unchanged by the displacement's group.

Usage: dirac_check.py <case> [--tolerance 0.1]
"""
import argparse
import os
import sys

import netCDF4
import numpy as np
import yaml

p = argparse.ArgumentParser()
p.add_argument("case")
p.add_argument("--tolerance", type=float, default=0.1)
a = p.parse_args()

conf = yaml.safe_load(open(os.path.join(a.case, "dirac.yaml")))
pts = conf["dirac"]["variable"]
with netCDF4.Dataset(os.path.join(a.case, "stddev.nc")) as f:
    sd = float(np.max(f["sigma_dx"][:]))
with netCDF4.Dataset(os.path.join(a.case, "dirac_out.nc")) as f:
    dx = np.asarray(f["dx"][:], float)
    dy = np.asarray(f["dy"][:], float)
    a1 = np.asarray(f["aicen"][0], float)
ok = True
peak = dx.max() / sd**2
wide = int((dx > 0.1 * dx.max()).sum())
print(f"dirac_check: dx peak / sigma_d^2 = {peak:.3f}, {wide} cells above 10% of the peak; "
      f"dy peak / sigma_d^2 = {dy.max() / sd**2:.3f}")
if pts.count("sea_ice_eastward_displacement") == 1:
    ok &= abs(peak - 1.0) < a.tolerance
else:  # overlapping responses may add up
    ok &= peak > 1.0 - a.tolerance
groups = conf["background error"]["saber central block"].get("calibration", {}).get("groups", [])
groups += conf["background error"]["saber central block"].get("read", {}).get("groups", [])
correlated = any("sea_ice_eastward_displacement" in g.get("variables", []) for g in groups)
if correlated:
    ok &= wide > 1  # beyond the Dirac point (the test grid is coarse: 5 degrees)
else:
    n = int((dx != 0).sum())
    print(f"dirac_check: dx nonzero at {n} cell(s) (identity correlation)")
    ok &= n == pts.count("sea_ice_eastward_displacement")
if "sea_ice_category1_area_fraction" in pts:
    n1 = int((a1 != 0).sum())
    print(f"dirac_check: category 1 area nonzero at {n1} cell(s)")
    ok &= n1 == 1
print("OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
