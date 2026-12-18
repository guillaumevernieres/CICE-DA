#!/usr/bin/env python3
"""Stage one cycle of the cycled sea-ice DA: background, forcing, obs and the model yamls.

Usage: stage_cycle.py <cycle YYYYMMDDHH> <expdir> <src comroot> --sdate YYYYMMDDHH
           [--obs-types icec_amsr2_north icec_amsr2_south] [--layout 16,12]
           [--mevp-iterations 120] [--subgrid-fringe 12] [--fix <mom6 fix dir>]

Cycle c has the window [c-3h, c+3h] (centred on c, as the ops cycles). In <expdir>/<c>/:
  background.yaml  ice_forecast.x configuration from the background at c-3h (the base of
                   make_var_case.py): the previous cycle's forecast <expdir>/<c-6h>/fcst/, or, for
                   the first cycle (--sdate), the source's restart gdas.<c-6h>/model/ice/restart
                   The var writes the next background, fcst/<c+3h>.cice_model.res.nc: its final
                   evaluation runs the model from the analysis across the window
  forcing/         links d<YYYYMMDD>_<HH>.nc to the source's 3-hourly ice history: cycle c-6h's
                   inst.f003/f006/f009 (c-3h, c, c+3h), as the replays of make_cycle_yaml.py
  obs/             copies of the source's obs/gdas.t<HH>z.<type>.nc of cycle c
Prints the background path. Fails, naming the file, when an input is missing.
"""
import argparse
import datetime as dt
import os
import shutil
import sys

p = argparse.ArgumentParser()
p.add_argument("cycle")
p.add_argument("expdir")
p.add_argument("comroot")
p.add_argument("--sdate", required=True)
p.add_argument("--obs-types", nargs="+", default=["icec_amsr2_north", "icec_amsr2_south"])
p.add_argument("--layout", default="16,12")
p.add_argument("--mevp-iterations", type=int, default=120)
p.add_argument("--subgrid-fringe", type=int, default=12)
p.add_argument("--fix", default="/scratch3/NCEPDEV/da/Guillaume.Vernieres/sandboxes/gw-ijedi/fix/mom6/025")
a = p.parse_args()

H = dt.timedelta(hours=1)
c = dt.datetime.strptime(a.cycle, "%Y%m%d%H")
prev = c - 6 * H
t0, t1 = c - 3 * H, c + 3 * H
iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
stamp = lambda t: t.strftime("%Y%m%d.%H%M%S")
com = lambda t: os.path.join(a.comroot, f"gdas.{t:%Y%m%d}", f"{t:%H}")
cdir = os.path.join(os.path.abspath(a.expdir), a.cycle)
missing = []


def need(path):
    if not os.path.exists(path):
        missing.append(path)
    return path


# --- background at c-3h --------------------------------------------------------------------------
bname = f"{stamp(t0)}.cice_model.res.nc"
own = os.path.join(os.path.abspath(a.expdir), f"{prev:%Y%m%d%H}", "fcst", bname)
if os.path.exists(own):
    bkg = own
elif a.cycle == a.sdate:
    bkg = need(os.path.join(com(prev), "model", "ice", "restart", bname))
else:
    sys.exit(f"stage_cycle: no background for {a.cycle}: {own} is missing (the previous cycle "
             "failed or did not run); only the first cycle (--sdate) starts from the source")
ice_in = need(os.path.join(com(prev), "conf", "ufs.ice_in"))
mom = need(os.path.join(com(prev), "model", "ocean", "restart", f"{stamp(t0)}.MOM.res.nc"))

# --- forcing: 3-hourly ice history -----------------------------------------------------------------
forcing = {t0: (prev, 3), c: (prev, 6), t1: (prev, 9)}
fdir = os.path.join(cdir, "forcing")
os.makedirs(fdir, exist_ok=True)
for t, (cyc, fh) in forcing.items():
    src = need(os.path.join(com(cyc), "model", "ice", "history",
                            f"gdas.t{cyc:%H}z.inst.f{fh:03d}.nc"))
    link = os.path.join(fdir, f"d{t:%Y%m%d_%H}.nc")
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(src, link)

# --- obs -----------------------------------------------------------------------------------------
odir = os.path.join(cdir, "obs")
os.makedirs(odir, exist_ok=True)
obs = []
for typ in a.obs_types:
    src = need(os.path.join(com(c), "obs", f"gdas.t{c:%H}z.{typ}.nc"))
    if os.path.exists(src):
        shutil.copy(src, odir)
        obs.append((typ.replace("icec_", ""), os.path.join(odir, os.path.basename(src))))

if missing:
    sys.exit("stage_cycle: missing inputs for " + a.cycle + ":\n  " + "\n  ".join(missing))

# --- yamls ---------------------------------------------------------------------------------------
lx, ly = a.layout.split(",")
files = "\n".join(f"    - date: {iso(t)}\n      file: d{t:%Y%m%d_%H}.nc" for t in sorted(forcing))


def forecast_yaml(ic_dir, ic_file, outdir, title):
    return f"""# {title}
geometry:
  geometry_type: mom6
  ocean_hgrid: {a.fix}/ocean_hgrid.nc
  ocean_topog: {a.fix}/ocean_topog.nc
  vertical geometry from: {mom}
  has northern fold: true
  coarsen factor: 1
  MOM_input:
    NIGLOBAL: 1440
    NJGLOBAL: 1080
    NZ: 75
    LAYOUT: [{lx}, {ly}]
    MINIMUM_DEPTH: 9.5
initial condition:
  date: {iso(t0)}
  io:
    filetype: cice
    datapath: {ic_dir}
    restart_file: {ic_file}
model:
  tstep: PT1H
  icepack:
    dt: 300
    namelist: {ice_in}
  dynamics:
    rheology: mevp
    mevp: {{iterations: {a.mevp_iterations}, alpha: 300.0, beta: 300.0}}
  transport: upwind
  repair initial state: {{enabled: true}}
  subgrid: {{enabled: true, fringe: {a.subgrid_fringe}}}
  forcing:
    datapath: {fdir}
    files:
{files}
forecast length: PT6H
budget file: {outdir}/budget.json
output:
  frequency: PT6H
  io:
    filetype: cice
    datapath: {outdir}
    restart_file: {stamp(t1)}.cice_model.res.nc
"""


with open(os.path.join(cdir, "background.yaml"), "w") as f:
    f.write(forecast_yaml(os.path.dirname(bkg), os.path.basename(bkg),
                          os.path.join(cdir, "bkg_fcst"),
                          f"cycle {a.cycle}: background at {iso(t0)} ({bkg})"))
with open(os.path.join(cdir, "obs.txt"), "w") as f:
    f.write("".join(f"{n}={p}\n" for n, p in obs))
print(bkg)
