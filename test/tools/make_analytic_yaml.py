#!/usr/bin/env python3
"""ice_forecast.x configuration for the analytic-forcing forecasts on the 1/4-degree grid (M6).

Usage: make_analytic_yaml.py <comroot> <cycle YYYYMMDDHH> <forcing dir> <config> <outdir>
                             <layout x,y> [--hours 48] [--fix <mom6 fix dir>]
                             [--mevp-iterations N] [--alpha A] [--transport upwind|mpdata]
                             [--output-hours N] [--subgrid FRINGE] [--name NAME]
                             [--restart <restart file> --start <ISO date>]

config: columns (no dynamics, no transport), freedrift, mevp.

The forecast starts from the cycle's CICE restart at cycle + 3 h, like standalone CICE
(test/tools/cice/make_cice_ice_in.py), and is forced by the files of make_analytic_forcing.py
with standalone CICE's JRA55 conventions. Restarts are written at the times standalone CICE
writes them (dumpfreq = 'h', dumpfreq_n = 6: on the clock at 00, 06, 12, 18 Z) and at the end.
With --output-hours N other than 6, restarts are written every N hours from the start instead
(N = 24: once a day), and at the end. --subgrid runs the model on the ice subgrid with that
fringe. --restart continues a forecast from one of its restarts (valid at --start); the
geometry still comes from the cycle.
"""
import argparse
import datetime as dt
import os

p = argparse.ArgumentParser()
p.add_argument("comroot")
p.add_argument("cycle")
p.add_argument("forcing")
p.add_argument("config", choices=["columns", "freedrift", "mevp"])
p.add_argument("outdir")
p.add_argument("layout")
p.add_argument("--hours", type=int, default=48)
p.add_argument("--fix", default="/scratch3/NCEPDEV/da/Guillaume.Vernieres/sandboxes/gw-ijedi/fix/mom6/025")
p.add_argument("--mevp-iterations", type=int, default=120)
p.add_argument("--alpha", type=float, default=300.0)
p.add_argument("--transport", choices=["upwind", "mpdata"], default="upwind",
               help="advection of the freedrift and mevp configs")
p.add_argument("--output-hours", type=int, default=6)
p.add_argument("--subgrid", type=int, default=0, help="fringe of the ice subgrid (0: off)")
p.add_argument("--name", default="", help="run name (default analytic_<config>[_mpdata])")
p.add_argument("--restart", default="", help="initial restart (default: the cycle's)")
p.add_argument("--start", default="", help="valid time of --restart, e.g. 2026-05-17T21:00:00Z")
a = p.parse_args()

cyc = dt.datetime.strptime(a.cycle, "%Y%m%d%H")
day, hh = cyc.strftime("%Y%m%d"), cyc.strftime("%H")
cdir = os.path.join(a.comroot, f"gdas.{day}", hh)
t0 = cyc + dt.timedelta(hours=3)
stamp = t0.strftime("%Y%m%d.%H%M%S")
ic_dir, ic_file = f"{cdir}/model/ice/restart", f"{stamp}.cice_model.res.nc"
if a.restart:
    if not a.start:
        raise SystemExit("--restart needs --start")
    ic_dir, ic_file = os.path.dirname(os.path.abspath(a.restart)), os.path.basename(a.restart)
t_ic = dt.datetime.strptime(a.start, "%Y-%m-%dT%H:%M:%SZ") if a.restart else t0
lx, ly = a.layout.split(",")
name = a.name or (f"analytic_{a.config}"
                  + ("_mpdata" if a.transport == "mpdata" and a.config != "columns" else ""))
iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
first = ((6 - t0.hour % 6) % 6 or 6) if a.output_hours == 6 else a.output_hours
subgrid = f"  subgrid: {{enabled: true, fringe: {a.subgrid}}}\n" if a.subgrid > 0 else ""

rheology = {"columns": "none", "freedrift": "free drift", "mevp": "mevp"}[a.config]
transport = "none" if a.config == "columns" else a.transport
fields = open(os.path.join(a.forcing, "analytic_fields.yaml")).read()
fields = "".join("    " + line if line.strip() else line for line in fields.splitlines(True))

yaml = f"""# {name}: {a.hours}-h forecast from {iso(t_ic)} with analytic forcing ({a.config})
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
  date: {iso(t_ic)}
  io:
    filetype: cice
    datapath: {ic_dir}
    restart_file: {ic_file}
model:
  tstep: PT1H
  icepack:
    dt: 300
    namelist: {cdir}/conf/ufs.ice_in
  dynamics:
    rheology: {rheology}
    mevp: {{iterations: {a.mevp_iterations}, alpha: {a.alpha}, beta: {a.alpha}}}
    tilt: geostrophic
  transport: {transport}
{subgrid}  atmosphere:
    convention: cice standalone
    zlvl: 10.0
    hold: [fsw, flw, fprecip]
    cap Tair over ice: true
    sst at freezing: true
    forcing at step end: true
  forcing:
{fields}forecast length: PT{a.hours}H
budget file: {a.outdir}/{name}.budget.json
output:
  first: PT{first}H
  frequency: PT{a.output_hours}H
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
