#!/usr/bin/env python3
"""Compare two NetCDF files variable by variable.

Usage: compare_restarts.py <a.nc> <b.nc> [--tol T] [--vars v1,v2,...] [--exclude v1,...]
                           [--where-ice v1,...] [--json summary.json]

--where-ice: these variables are compared only where there is ice (aicen > 0 in a or b; per
category for a category field), e.g. the forcing kept in the restart and the surface temperature
of empty categories, which a run on the ice subgrid leaves unchanged outside it.

With --tol 0 (default) every common variable must be bit-identical. Otherwise the largest
absolute difference, relative to the largest magnitude of the variable, must be <= T.
Exit status 0 when the files agree.
"""
import argparse
import json
import sys

import netCDF4
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--tol", type=float, default=0.0)
    p.add_argument("--atol", type=float, default=-1.0,
                   help="absolute tolerance instead of the relative one")
    p.add_argument("--vars", default="")
    p.add_argument("--exclude", default="")
    p.add_argument("--where-ice", default="")
    p.add_argument("--json", default="")
    args = p.parse_args()

    with netCDF4.Dataset(args.a) as da, netCDF4.Dataset(args.b) as db:
        names = [v for v in da.variables if v in db.variables]
        if args.vars:
            names = [v for v in args.vars.split(",") if v in names]
        if args.exclude:
            names = [v for v in names if v not in args.exclude.split(",")]
        where = [v for v in args.where_ice.split(",") if v]
        ice = icen = None
        if where:
            icen = (np.asarray(da["aicen"][:]) > 0) | (np.asarray(db["aicen"][:]) > 0)
            ice = icen.any(axis=0)
        worst = 0.0
        report = {}
        failed = []
        for v in names:
            a = np.asarray(da[v][:], dtype=np.float64)
            b = np.asarray(db[v][:], dtype=np.float64)
            if a.shape != b.shape:
                failed.append(v)
                print(f"{v}: shapes differ {a.shape} {b.shape}")
                continue
            d = np.abs(a - b)
            if v in where:
                # per category for a category field, else where any category has ice
                m = icen if d.shape == icen.shape else np.broadcast_to(ice, d.shape)
                d = np.where(m, d, 0.0)
            dmax = float(np.nanmax(d)) if d.size else 0.0
            scale = float(np.nanmax(np.abs(a))) if a.size else 0.0
            rel = dmax / scale if scale > 0 else dmax
            report[v] = {"max_abs_diff": dmax, "rel": rel, "n_diff": int((d > 0).sum())}
            if args.atol >= 0.0:
                ok = dmax <= args.atol
            else:
                ok = (dmax == 0.0) if args.tol == 0.0 else (rel <= args.tol)
            if not ok:
                failed.append(v)
            worst = max(worst, rel)
            print(f"{v:14s} max|diff| {dmax:.3e}  relative {rel:.3e}  differing points "
                  f"{report[v]['n_diff']}{'' if ok else '  <-- FAILED'}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=1)
    print(f"{len(names)} variables compared, {len(failed)} failed, worst relative {worst:.3e}")
    sys.exit(1 if failed or not names else 0)


if __name__ == "__main__":
    main()
