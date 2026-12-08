#!/usr/bin/env python3
"""ice_forecast.x configuration for a multi-day run off a cycled coupled UFS experiment.

Usage: make_spinup_yaml.py <comroot> <start cycle YYYYMMDDHH> <end cycle YYYYMMDDHH> <variant>
                           <outdir> <layout x,y> [--fix <mom6 fix dir>] [--output PT24H]

The run starts from the CICE restart of the start cycle (written at cycle + 3 h) and ends at
end cycle + 3 h (where the experiment has its next restart, to compare with). It is forced by
the cycles' own 3-hourly CICE history, one record per available file:
  - start cycle: f003 (the start time, and the coupler's values, not the "ic" defaults)
  - every cycle C in between: f006 (C + 6 h). Cycles that kept only f006 (rt-spinup.1) give
    a 6-hourly forcing; f003 and f009 are used too when present.
  - end cycle: f003 (the end time)
Successive cycles are separate forecasts: the forcing jumps at each window boundary.

variant (frzmlt sampling, the open-water freezing potential is intermittent):
  interp  frzmlt linear in time between records, like every other field
  hold    frzmlt from the previous record

Other initial conditions (--ic <CICE restart> --ic-time YYYYMMDDHH): the run starts at
--ic-time instead. Where the experiment has no history at that time (rt-spinup.1 before its
first f006), the first record is used back to the start (--backfill, at most 6 h): the forcing
is constant until that record. --conf-cycle names the cycle whose conf/ufs.ice_in and MOM6
restart (vertical geometry) to use when the start cycle has none.

Outputs: CICE restarts every --output (on the clock, first at the next 00Z) and at the end.
"""
import argparse
import datetime as dt
import os

p = argparse.ArgumentParser()
p.add_argument("comroot")
p.add_argument("start")
p.add_argument("end")
p.add_argument("variant", choices=["interp", "hold"])
p.add_argument("outdir")
p.add_argument("layout")
p.add_argument("--fix", default="/scratch3/NCEPDEV/da/Guillaume.Vernieres/sandboxes/gw-ijedi/fix/mom6/025")
p.add_argument("--output", type=int, default=24, help="hours between restarts")
p.add_argument("--mevp-iterations", type=int, default=120)
p.add_argument("--alpha", type=float, default=300.0)
p.add_argument("--ic", help="CICE restart to start from (default: the start cycle's)")
p.add_argument("--ic-time", help="valid time of --ic, YYYYMMDDHH")
p.add_argument("--conf-cycle", help="cycle with conf/ufs.ice_in and the MOM6 restart")
p.add_argument("--backfill", action="store_true",
               help="use the first record back to the start (no history at the start)")
p.add_argument("--name", help="run name (default: spinup_<start>_<end>_<variant>)")
a = p.parse_args()
a.outdir = os.path.abspath(a.outdir)

c0 = dt.datetime.strptime(a.start, "%Y%m%d%H")
c1 = dt.datetime.strptime(a.end, "%Y%m%d%H")
t0, t1 = c0 + dt.timedelta(hours=3), c1 + dt.timedelta(hours=3)
if a.ic:
    if not a.ic_time:
        raise SystemExit("make_spinup_yaml.py: --ic needs --ic-time")
    t0 = dt.datetime.strptime(a.ic_time, "%Y%m%d%H")
iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
cdir = lambda c: os.path.join(f"gdas.{c:%Y%m%d}", f"{c:%H}")


def history(c, h):
    rel = os.path.join(cdir(c), "model", "ice", "history", f"gdas.t{c:%H}z.inst.f{h:03d}.nc")
    return rel if os.path.isfile(os.path.join(a.comroot, rel)) else None


records = {}
c = c0
while c <= c1:
    for h in (3, 6, 9):
        t = c + dt.timedelta(hours=h)
        if t0 <= t <= t1 and t not in records:
            f = history(c, h)
            if f:
                records[t] = f
    c += dt.timedelta(hours=6)
backfilled = None
if t0 not in records and a.backfill and records:
    tf = min(records)
    if tf - t0 > dt.timedelta(hours=6):
        raise SystemExit(f"make_spinup_yaml.py: first record {iso(tf)} too late to backfill")
    records[t0] = records[tf]
    backfilled = tf
for t in (t0, t1):
    if t not in records:
        raise SystemExit(f"make_spinup_yaml.py: no CICE history at {iso(t)}")
gaps = [b - a_ for a_, b in zip(sorted(records), sorted(records)[1:])]
if max(gaps) > dt.timedelta(hours=6):
    raise SystemExit(f"make_spinup_yaml.py: forcing gap of {max(gaps)}")

files = "\n".join(f"    - date: {iso(t)}\n      file: {records[t]}" for t in sorted(records))
start = os.path.join(a.comroot, cdir(c0))
conf = os.path.join(a.comroot, cdir(dt.datetime.strptime(a.conf_cycle, "%Y%m%d%H"))) \
    if a.conf_cycle else start
cstamp = (dt.datetime.strptime(a.conf_cycle, "%Y%m%d%H") + dt.timedelta(hours=3)
          if a.conf_cycle else t0).strftime("%Y%m%d.%H%M%S")
stamp = t0.strftime("%Y%m%d.%H%M%S")
icdir, icfile = (os.path.split(os.path.abspath(a.ic)) if a.ic
                 else (f"{start}/model/ice/restart", f"{stamp}.cice_model.res.nc"))
lx, ly = a.layout.split(",")
name = a.name or f"spinup_{a.start}_{a.end}_{a.variant}"
hold = "[frzmlt]" if a.variant == "hold" else "[]"
first = (24 - t0.hour) % 24 or 24
length = int((t1 - t0).total_seconds() // 3600)

yaml = f"""# {name}: {iso(t0)} to {iso(t1)} off {a.comroot}
# initial condition: {icdir}/{icfile}
# forcing: {len(records)} CICE history records, frzmlt {a.variant}{'' if not backfilled else f'; constant from {iso(t0)} to {iso(backfilled)} (backfilled)'}
geometry:
  geometry_type: mom6
  ocean_hgrid: {a.fix}/ocean_hgrid.nc
  ocean_topog: {a.fix}/ocean_topog.nc
  vertical geometry from: {conf}/model/ocean/restart/{cstamp}.MOM.res.nc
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
    datapath: {icdir}
    restart_file: {icfile}
model:
  tstep: PT1H
  icepack:
    dt: 300
    namelist: {conf}/conf/ufs.ice_in
  dynamics:
    rheology: mevp
    mevp: {{iterations: {a.mevp_iterations}, alpha: {a.alpha}, beta: {a.alpha}}}
  transport: upwind
  atmosphere:
    hold: {hold}
  forcing:
    datapath: {a.comroot}
    files:
{files}
forecast length: PT{length}H
budget file: {a.outdir}/{name}.budget.json
output:
  first: PT{first}H
  frequency: PT{a.output}H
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
