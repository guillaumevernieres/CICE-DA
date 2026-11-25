#!/usr/bin/env python3
"""ice_forecast.x configuration for a GFS cycle on the 1/4-degree MOM6 grid (M2-M5).

Usage: make_cycle_yaml.py <comroot> <cycle YYYYMMDDHH> <config> <outdir> <layout x,y>
                          [--fix <mom6 fix dir>] [--mevp-iterations N] [--alpha A]

config: columns (no dynamics, no transport), freedrift, mevp.

The forecast replays the cycle's own CICE run: it starts from the CICE restart at cycle + 3 h
(model/ice/restart of the cycle), is forced by the cycle's 3-hourly history at + 3, + 6 and + 9 h
(the history at the start of the run, "ic", has CICE's default forcing values, not the
coupler's), and writes restarts at + 6 h and + 9 h, to compare with the history at those times.
"""
import argparse
import datetime as dt
import os

p = argparse.ArgumentParser()
p.add_argument("comroot")
p.add_argument("cycle")
p.add_argument("config", choices=["columns", "freedrift", "mevp"])
p.add_argument("outdir")
p.add_argument("layout")
p.add_argument("--fix", default="/scratch3/NCEPDEV/da/Guillaume.Vernieres/sandboxes/gw-ijedi/fix/mom6/025")
p.add_argument("--mevp-iterations", type=int, default=120)
p.add_argument("--alpha", type=float, default=300.0)
p.add_argument("--tag", default="")
a = p.parse_args()

cyc = dt.datetime.strptime(a.cycle, "%Y%m%d%H")
day, hh = cyc.strftime("%Y%m%d"), cyc.strftime("%H")
cdir = os.path.join(a.comroot, f"gdas.{day}", hh)
t0 = cyc + dt.timedelta(hours=3)
stamp = t0.strftime("%Y%m%d.%H%M%S")
lx, ly = a.layout.split(",")
name = f"{a.cycle}_{a.config}{a.tag}"
iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")

rheology = {"columns": "none", "freedrift": "free drift", "mevp": "mevp"}[a.config]
transport = "none" if a.config == "columns" else "upwind"
files = "\n".join(
    f"    - date: {iso(cyc + dt.timedelta(hours=h))}\n      file: gdas.t{hh}z.inst.f{h:03d}.nc"
    for h in (3, 6, 9))

yaml = f"""# {name}: replay of the CICE run of cycle {a.cycle} from {iso(t0)} ({a.config})
geometry:
  geometry_type: mom6
  ocean_hgrid: {a.fix}/ocean_hgrid.nc
  ocean_topog: {a.fix}/ocean_topog.nc
  vertical geometry from: {cdir}/model/ocean/restart/{stamp}.MOM.res.nc
  has northern fold: true
  coarsen factor: 1
  MOM_input:
    NIGLOBAL: 1440
    NJGLOBAL: 1080
    NZ: 75
    LAYOUT: [{lx}, {ly}]
    MINIMUM_DEPTH: 9.5
check mesh: true
initial condition:
  date: {iso(t0)}
  io:
    filetype: cice
    datapath: {cdir}/model/ice/restart
    restart_file: {stamp}.cice_model.res.nc
model:
  tstep: PT1H
  icepack:
    dt: 300
    namelist: {cdir}/conf/ufs.ice_in
  dynamics:
    rheology: {rheology}
    mevp: {{iterations: {a.mevp_iterations}, alpha: {a.alpha}, beta: {a.alpha}}}
  transport: {transport}
  forcing:
    datapath: {cdir}/model/ice/history
    files:
{files}
forecast length: PT6H
budget file: {a.outdir}/{name}.budget.json
output:
  frequency: PT3H
  io:
    filetype: cice
    datapath: {a.outdir}
    restart_file: {name}.%Y-%m-%d-%s.nc
"""
os.makedirs(a.outdir, exist_ok=True)
path = os.path.join(a.outdir, f"{name}.yaml")
with open(path, "w") as f:
    f.write(yaml)
print(path)
