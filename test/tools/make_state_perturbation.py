#!/usr/bin/env python3
"""A perturbed state of a CICE restart, for the linear-model tests (ice_tlm_test.x and
ice_representer.x with perturbation is a state: true).

Usage: make_state_perturbation.py <restart> <out.nc> [--v 1.2] [--vs 1.5] [--dT -0.5] [--dS 0.5]
                                  [--min-area 1e-4]

In every category with an area of at least --min-area, at fixed area:
  ice volume vicen times --v, snow volume vsnon times --vs (the snow enthalpy per volume kept);
  every ice layer's temperature T + dT and salinity S + dS (S kept positive), converted back to
  the enthalpy with Icepack's mushy q(T, S) (mushy.py).
The perturbation is deterministic and touches only what the transport-only TL carries without a
response in the area: the column physics TL is what must turn it into area changes.
"""
import argparse
import shutil

import netCDF4
import numpy as np

from mushy import enthalpy_mush, temperature_mush


def main():
    p = argparse.ArgumentParser()
    p.add_argument("restart")
    p.add_argument("out")
    p.add_argument("--v", type=float, default=1.2)
    p.add_argument("--vs", type=float, default=1.5)
    p.add_argument("--dT", type=float, default=-0.5)
    p.add_argument("--dS", type=float, default=0.5)
    p.add_argument("--min-area", type=float, default=1.0e-4)
    a = p.parse_args()

    shutil.copyfile(a.restart, a.out)
    with netCDF4.Dataset(a.out, "r+") as ds:
        an = np.asarray(ds["aicen"][:], float)
        ice = an >= a.min_area
        for name, f in (("vicen", a.v), ("vsnon", a.vs)):
            x = np.asarray(ds[name][:], float)
            ds[name][:] = np.where(ice, x * f, x)
        nilyr = len([v for v in ds.variables if v.startswith("qice")])
        for k in range(1, nilyr + 1):
            q = np.asarray(ds[f"qice{k:03d}"][:], float)
            s = np.asarray(ds[f"sice{k:03d}"][:], float)
            T = temperature_mush(q, s)
            s1 = np.maximum(s + a.dS, 0.0)
            q1 = enthalpy_mush(np.minimum(T + a.dT, 0.0), s1)
            ds[f"qice{k:03d}"][:] = np.where(ice, q1, q)
            ds[f"sice{k:03d}"][:] = np.where(ice, s1, s)
        print(f"make_state_perturbation: {int(ice.sum())} category cells perturbed "
              f"(v x {a.v}, vs x {a.vs}, T {a.dT:+} K, S {a.dS:+} ppt)")


if __name__ == "__main__":
    main()
