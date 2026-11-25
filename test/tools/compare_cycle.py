#!/usr/bin/env python3
"""Compare ice-model replays of a GFS cycle with the cycle's CICE history (M2-M5).

Usage: compare_cycle.py <comroot> <cycle YYYYMMDDHH> <rundir> <configs,...> <out.json>

For each lead time (+6 h and +9 h from the cycle, i.e. 3 h and 6 h into the replay) and each
configuration (columns, freedrift, mevp, ...), and for persistence (the initial restart),
statistics against the CICE history of the same cycle, by hemisphere:
  aice, hi (ice volume per cell area), hs (snow), Tsfc (where both have aice > 0.15):
      bias and RMS difference over the cells where either has ice (aice > 0.01); for the
      columns-only replay also over the slow cells (|u_CICE| < 2 cm/s), as in the plan
  ice edge (aice = 0.15): integrated ice-edge error (IIEE, km^2) and the mean edge displacement
      IIEE / edge length (km)
  velocity (U points, where both models solve the momentum equation): RMS difference and
      correlation of the components, mean speeds
"""
import datetime as dt
import json
import os
import sys

import netCDF4
import numpy as np

comroot, cycle, rundir, configs, out = sys.argv[1:6]
configs = configs.split(",")
cyc = dt.datetime.strptime(cycle, "%Y%m%d%H")
hh = cyc.strftime("%H")
cdir = os.path.join(comroot, f"gdas.{cyc:%Y%m%d}", hh)
t0 = cyc + dt.timedelta(hours=3)


def hist(lead):
    with netCDF4.Dataset(os.path.join(cdir, "model/ice/history", f"gdas.t{hh}z.inst.f{lead:03d}.nc")) as d:
        g = {v: np.ma.filled(d[v][0].astype(np.float64), np.nan)
             for v in ("aice_h", "hi_h", "hs_h", "Tsfc_h", "uvel_h", "vvel_h")}
        g["lat"] = d["TLAT"][:].astype(np.float64)
        g["tarea"] = d["tarea"][:].astype(np.float64)
        g["tmask"] = d["tmask"][:].astype(np.float64)
        g["umask"] = d["umask"][:].astype(np.float64)
    return g


def restart(path):
    with netCDF4.Dataset(path) as d:
        a = d["aicen"][:].astype(np.float64)
        ts = d["Tsfcn"][:].astype(np.float64)
        r = {"aice": a.sum(0), "hi": d["vicen"][:].sum(0), "hs": d["vsnon"][:].sum(0),
             "uvel": d["uvel"][:].astype(np.float64), "vvel": d["vvel"][:].astype(np.float64),
             "iceumask": d["iceumask"][:].astype(np.float64)}
        with np.errstate(invalid="ignore", divide="ignore"):
            r["Tsfc"] = np.where(r["aice"] > 0, (a * ts).sum(0) / r["aice"], np.nan)
    return r


def stats(m, h, sel):
    d = m[sel] - h[sel]
    d = d[np.isfinite(d)]
    if d.size == 0:
        return {"n": 0}
    return {"n": int(d.size), "bias": float(d.mean()), "rms": float(np.sqrt((d * d).mean()))}


def edge(m, h, g, region):
    a, b = m["aice"] > 0.15, h["aice_h"] > 0.15
    ok = region & (g["tmask"] > 0.5)
    iiee = float(g["tarea"][ok & (a ^ b)].sum()) / 1e6
    # edge length: cell faces between ice and no ice in the CICE field, times sqrt(area)
    e = np.zeros_like(b)
    e[:, :-1] |= b[:, :-1] ^ b[:, 1:]
    e[:-1, :] |= b[:-1, :] ^ b[1:, :]
    length = float(np.sqrt(g["tarea"][ok & e]).sum()) / 1e3
    return {"iiee_km2": iiee, "edge_km": length,
            "displacement_km": iiee / length if length > 0 else float("nan")}


def velocity(m, h, g, region):
    sel = region & (m["iceumask"] > 0.5) & (g["umask"] > 0.5) & np.isfinite(h["uvel_h"]) \
        & (np.abs(h["uvel_h"]) + np.abs(h["vvel_h"]) > 0)
    if sel.sum() < 2:
        return {"n": int(sel.sum())}
    um, vm, uc, vc = m["uvel"][sel], m["vvel"][sel], h["uvel_h"][sel], h["vvel_h"][sel]
    rms = float(np.sqrt(((um - uc) ** 2 + (vm - vc) ** 2).mean()))
    corr = float(np.corrcoef(np.concatenate([um, vm]), np.concatenate([uc, vc]))[0, 1])
    return {"n": int(sel.sum()), "rms_vector_diff": rms, "corr": corr,
            "mean_speed_model": float(np.hypot(um, vm).mean()),
            "mean_speed_cice": float(np.hypot(uc, vc).mean())}


results = {"cycle": cycle, "start": t0.isoformat(), "leads": {}}
init = restart(os.path.join(cdir, "model/ice/restart", f"{t0:%Y%m%d.%H%M%S}.cice_model.res.nc"))
for lead in (6, 9):
    t = cyc + dt.timedelta(hours=lead)
    h = hist(lead)
    nh = h["lat"] > 0.0
    regions = {"north": nh, "south": ~nh}
    ice = (h["aice_h"] > 0.01)
    slow = np.hypot(np.nan_to_num(h["uvel_h"]), np.nan_to_num(h["vvel_h"])) < 0.02
    res = {}
    for cfg in ["persistence"] + configs:
        if cfg == "persistence":
            m = init
        else:
            path = os.path.join(rundir, f"{cycle}_{cfg}.{t:%Y-%m-%d}-{t.hour * 3600:05d}.nc")
            if not os.path.exists(path):
                continue
            m = restart(path)
        r = {}
        for rn, reg in regions.items():
            either = reg & (ice | (m["aice"] > 0.01)) & (h["tmask"] > 0.5)
            both = reg & (h["aice_h"] > 0.15) & (m["aice"] > 0.15)
            rr = {"aice": stats(m["aice"], h["aice_h"], either),
                  "hi": stats(m["hi"], h["hi_h"], either),
                  "hs": stats(m["hs"], h["hs_h"], either),
                  "Tsfc": stats(m["Tsfc"], h["Tsfc_h"], both),
                  "aice_slow": stats(m["aice"], h["aice_h"], either & slow),
                  "hi_slow": stats(m["hi"], h["hi_h"], either & slow),
                  "edge": edge(m, h, h, reg),
                  "velocity": velocity(m, h, h, reg)}
            r[rn] = rr
        res[cfg] = r
    results["leads"][f"+{lead}h"] = res

with open(out, "w") as f:
    json.dump(results, f, indent=1)

# short table
for lead, res in results["leads"].items():
    print(f"cycle {cycle} {lead}")
    for cfg, r in res.items():
        for rn in ("north", "south"):
            x = r[rn]
            v = x["velocity"]
            print(f"  {cfg:12s} {rn:5s} aice rms {x['aice'].get('rms', np.nan):.4f} "
                  f"bias {x['aice'].get('bias', np.nan):+.4f} | hi rms {x['hi'].get('rms', np.nan):.4f} "
                  f"| hs rms {x['hs'].get('rms', np.nan):.4f} | Tsfc rms {x['Tsfc'].get('rms', np.nan):.3f} "
                  f"| edge {x['edge']['displacement_km']:.1f} km | u rms {v.get('rms_vector_diff', np.nan):.3f} "
                  f"corr {v.get('corr', np.nan):.2f}")
