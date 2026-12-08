#!/usr/bin/env python3
"""Standalone CICE run directory for the analytic-forcing forecasts (M6).

Usage: make_cice_ice_in.py <ufs.ice_in> <restart> <forcing dir> <rundir> <variant>
                           [--hours 48] [--nprocs 48] [--fix <cice fix dir>]

variant: gfs      the GFS run's ice_in (EVP, ndte = 120, remap)
         matched  this model's algorithms: revised EVP (mEVP, arlx = brlx = 300, ndte = 120)
                  and upwind advection
         thermo   no dynamics and no transport (kdyn = 0, ktransport = -1)

The physics comes from the cycle's ice_in unchanged. What changes is what the coupler did in the
GFS: the run continues from <restart> (runtype 'continue', pointer file), the forcing is read
from the files of make_analytic_forcing.py (JRA55 format, grid-frame winds; ocean 'ncar' file,
no mixed layer, so sst stays at freezing and frzmlt = 0), the sea-surface tilt is geostrophic,
restarts are written every 6 h and the history every 3 h (netCDF, no PIO).
"""
import argparse
import os
import re

p = argparse.ArgumentParser()
p.add_argument("ice_in")
p.add_argument("restart")
p.add_argument("forcing")
p.add_argument("rundir")
p.add_argument("variant", choices=["gfs", "matched", "thermo"])
p.add_argument("--hours", type=int, default=48)
p.add_argument("--nprocs", type=int, default=48)
p.add_argument("--fix", default="/scratch3/NCEPDEV/da/Guillaume.Vernieres/sandboxes/gw-ijedi/fix/cice/025")
a = p.parse_args()

text = open(a.ice_in).read()
forcing = os.path.abspath(a.forcing)
dt = 300
if not re.search(r"^\s*dt\s*=\s*300\s*$", text, re.M):
    raise SystemExit("expected dt = 300 in " + a.ice_in)

q = lambda s: f"'{s}'"
settings = {
    "setup_nml": {
        "npt": a.hours * 3600 // dt, "runtype": q("continue"), "use_restart_time": ".true.",
        "restart_format": q("cdf2"), "history_format": q("cdf2"), "restart_dir": q("./restart/"),
        "restart_file": q("iced"), "pointer_file": q("./ice.restart_file"),
        "dumpfreq": q("h"), "dumpfreq_n": 6, "dump_last": ".true.",
        "history_dir": q("./history/"), "incond_dir": q("./history/"), "diagfreq": 12,
        "histfreq_n": "0, 0, 3, 0, 1", "history_precision": 8,
    },
    "grid_nml": {"grid_file": q(f"{a.fix}/grid_cice_NEMS_mx025.nc"),
                 "kmt_file": q(f"{a.fix}/kmtu_cice_NEMS_mx025.nc")},
    "dynamics_nml": {"ssh_stress": q("geostrophic")},
    "forcing_nml": {
        "atm_data_format": q("nc"), "atm_data_type": q("JRA55"),
        "atm_data_dir": q(f"{forcing}/tx1"), "atm_data_version": q(""),
        "rotate_wind": ".false.", "precip_units": q("mks"), "fyear_init": 2026, "ycycle": 1,
        "ocn_data_format": q("nc"), "ocn_data_type": q("ncar"), "ocn_data_dir": q(forcing),
        "oceanmixed_file": q("ocean_analytic.nc"), "oceanmixed_ice": ".false.",
        "restore_ocn": ".false.", "restore_ice": ".false.", "bgc_data_type": q("default"),
        "ice_data_type": q("default"), "ice_data_conc": q("default"),
        "ice_data_dist": q("default"),
    },
    "domain_nml": {"nprocs": a.nprocs, "block_size_x": 1440 // (a.nprocs // 2),
                   "block_size_y": 540, "processor_shape": q("slenderX2"),
                   "distribution_type": q("cartesian")},
    "icefields_nml": {"f_snow": q("mdh1x"), "f_rain": q("mdh1x")},
}
if a.variant == "matched":
    settings["dynamics_nml"].update({"revised_evp": ".true.", "advection": q("upwind"),
                                     "arlx": 300.0, "brlx": 300.0, "ndte": 120})
elif a.variant == "thermo":
    # kdyn = 0 alone would still transport the ice with the restart's velocities
    settings["dynamics_nml"].update({"kdyn": 0, "ktransport": -1})
if 1440 % (a.nprocs // 2) or a.nprocs % 2:
    raise SystemExit("nprocs must be even and nprocs/2 must divide 1440")


def set_key(text, group, key, value):
    m = re.search(rf"^&{group}\b.*?^/", text, re.M | re.S)
    if not m:
        raise SystemExit(f"no &{group} in {a.ice_in}")
    block = m.group(0)
    line = f"    {key:<20s}= {value}"
    pat = re.compile(rf"^\s*{re.escape(key)}\s*=.*$", re.M | re.I)
    if pat.search(block):
        block = pat.sub(line, block, count=1)
    else:
        block = block[:-1] + line + "\n/"
    return text[:m.start()] + block + text[m.end():]


for group, kv in settings.items():
    for k, v in kv.items():
        text = set_key(text, group, k, v)

os.makedirs(os.path.join(a.rundir, "restart"), exist_ok=True)
os.makedirs(os.path.join(a.rundir, "history"), exist_ok=True)
with open(os.path.join(a.rundir, "ice_in"), "w") as f:
    f.write(text)
with open(os.path.join(a.rundir, "ice.restart_file"), "w") as f:
    f.write(os.path.abspath(a.restart) + "\n")
print(os.path.join(a.rundir, "ice_in"))
