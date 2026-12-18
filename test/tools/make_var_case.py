#!/usr/bin/env python3
"""A 4D-Var case for ice_var.x from an ice_forecast.x configuration.

Usage: make_var_case.py <forecast yaml> <outdir> [options]

Takes the geometry, initial condition (the background) and model of the forecast yaml and writes
in <outdir>:
  stddev.nc     background error standard deviations, CICE restart layout (a copy of the
                background restart with aicen, vicen, vsnon replaced by sigma), parametric from the
                background (not from any cycled DA statistics):
                  sigma(aicen_k) = sa * aicen_k / aice          where aice > 0.01
                  sigma(aicen_1) = margin                        where aice <= 0.01 and the ocean
                                                                 may freeze (frzmlt > 0 or
                                                                 sst < Tf + margin-dt; sst, sss
                                                                 from --mom-restart if given,
                                                                 Tf = -0.054 sss), within
                                                                 margin-cells of the ice
                  sigma(vicen_k) = sv * vicen_k, sigma(vsnon_k) = ss * vsnon_k
  analysis.nc   a copy of the background restart: the analysis is written into it (io "cice
                gather"), so the variables that are not State fields keep the background's values.
                It is the analysis after the model's repair (`repair initial state`: bounds,
                volume and tracers of new ice, StateRepair.h), the state the forecast starts from
  increment_<k>.nc  the minimizer's increment of aicen, vicen, vsnon of outer loop k at the
                analysis time (4D-Var: the window start, 3D-FGAT: the midpoint), before the
                repair; the analysis increment is their sum (with --repair-first-guess, the
                first guess of each outer loop is repaired, so it is not)
  an_minus_bg.nc  oops' output increment: the analysis minus the background, both as the model
                started from them (after the repair: on a background with categories outside
                their thickness range it includes their rebinning), CICE restart layout (the other variables are the background's)
  calib.yaml    ice_var.x errortoolbox: the diffusion calibration (horizontal, Gaussian scale)
  var.yaml      ice_var.x var: strong-constraint 4D-Var (or 3D-FGAT with --cost-type), model IceModel, linear model IceTLM,
                control variables aicen, vicen, vsnon of every category, univariate
                B = Sigma C Sigma (saber diffusion, StdDev), sea-ice concentration obs through
                the Identity operator on sea_ice_area_fraction (VADER recipe
                SeaIceAreaFraction_A). Outputs: the analysis at the window start
                (analysis.nc), the
                obs-space departures (out/*.nc).
  --output-restart path: the CICE restart at the window end, written by every run of the model
                (model["output restart"]); the last is the final evaluation's, the forecast from
                the analysis: the next cycle's background
  obs/          with --synthetic: sea-ice concentration obs drawn from the background (IODA)

Obs: --obs name=path (assimilated) or --obs name=path:passive (monitored only).
"""
import argparse
import datetime as dt
import os
import shutil
import sys

import netCDF4
import numpy as np
import yaml

p = argparse.ArgumentParser()
p.add_argument("forecast_yaml")
p.add_argument("outdir")
p.add_argument("--window", default="PT6H")
p.add_argument("--obs", action="append", default=[], help="name=path[:passive]")
p.add_argument("--synthetic", help="ocean_hgrid.nc: synthetic obs on the test grid")
p.add_argument("--obs-from", help="with --synthetic: a CICE restart (e.g. the background forecast at "
               "the window end) whose concentration plus --obs-bias, at the window end, are the "
               "obs (instead of the background's plus 0.15 sin(lon), spread over the window)")
p.add_argument("--obs-bias", type=float, default=0.0)
p.add_argument("--length-scale", type=float, default=50.0e3, help="Gaussian sigma (m)")
p.add_argument("--sa", type=float, default=0.15)
p.add_argument("--sv", type=float, default=0.2)
p.add_argument("--ss", type=float, default=0.2)
p.add_argument("--margin", type=float, default=0.1)
p.add_argument("--margin-dt", type=float, default=0.5, help="sst < Tf + dT (K)")
p.add_argument("--margin-cells", type=int, default=10,
               help="the freezing margin is within this many cells of the ice")
p.add_argument("--mom-restart", help="MOM.res.nc: the top-level Temp and Salt for the freezing "
               "margin when the ice restart has no sst/frzmlt")
p.add_argument("--column-physics", default="none", choices=["none"],
               help="IceTLM's column physics TL (none: the transport TL only)")
p.add_argument("--ninner", type=int, nargs="+", default=[20],
               help="inner iterations, one value for every outer loop or one per outer loop")
p.add_argument("--nouter", type=int, default=1,
               help="outer loops: each reruns the model from the current analysis and builds the "
               "linear model (IceTLM: a new trajectory) about it")
p.add_argument("--thinning-km", type=float, default=25.0)
p.add_argument("--min-abs-lat", type=float, default=40.0)
p.add_argument("--transport")
p.add_argument("--subgrid-fringe", type=int)
p.add_argument("--layout", help="x,y: MOM_input LAYOUT")
p.add_argument("--tests", action="store_true", help="online TL/adjoint tests")
p.add_argument("--correlation", default="diffusion", choices=["diffusion", "identity"],
               help="B's correlation: diffusion (Gaussian, --length-scale), or identity (SABER's ID "
               "central block: B = the StdDev variances, no spatial correlation)")
p.add_argument("--diffusion-in-run", action="store_true",
               help="calibrate the diffusion inside the var run instead of reading the file of "
               "calib.yaml")
p.add_argument("--linear-model", default="ice", choices=["ice", "identity"],
               help="4D-Var's linear model: IceTLM, or oops' Identity (a 3D-FGAT whose increment "
               "is at the window start and whose analysis is evaluated with the model run from it)")
p.add_argument("--cost-type", default="4D-Var", choices=["4D-Var", "3D-FGAT"],
               help="3D-FGAT: H(x) along the background trajectory, the increment at the window "
               "midpoint without a linear model (identity), O-A of the background trajectory plus "
               "the increment at the obs times")
p.add_argument("--displacement", type=float, metavar="SIGMA_KM",
               help="displacement analysis: the ice displaced by the State's displacement at the "
               "start of the first model step (model.displacement), with these as control "
               "variables of standard deviation SIGMA_KM (km); with --linear-model identity, "
               "IceTLM with identity steps (the TL of the displacement at step 0)")
p.add_argument("--repair-first-guess", action="store_true",
               help="also repair the outer-loop first guess (the State the increment is added to), "
                    "so outer loops 2+ and Jb use the state the model starts from")
p.add_argument("--no-jb-evaluation", action="store_true",
               help="skip oops' nonlinear Jb (cost function \"jb evaluation: false\"): it needs B^-1, "
               "10 GMRESR iterations of B per evaluation that do not converge with the balance "
               "and only print a diagnostic; the minimisation does not use it")
p.add_argument("--output-restart", help="the CICE restart at the window end (the forecast from the "
               "analysis by the final evaluation): model[\"output restart\"]")
p.add_argument("--balance", action="store_true",
               help="the physical balance of balance/ (ice-only TorchBalance blocks, exported into "
               "<outdir>/emulators; needs a Python with torch, and ice_var.x run with the Torch "
               "build of SABER): all 35 ice controls per category set (a, v, vs, Ts, q, S, qs) "
               "and B = K Sigma C Sigma^T K^T")
p.add_argument("--balance-config", help="with --balance: overrides of balance/config.yaml")
p.add_argument("--displacement-length-scale", type=float, default=0.0,
               help="with --displacement: the Gaussian sigma (m) of the displacement's correlation "
               "(a diffusion group of its own; the ice controls keep --correlation); 0, the "
               "default: the identity")
a = p.parse_args()

fc = yaml.safe_load(open(a.forecast_yaml))
out = os.path.abspath(a.outdir)
os.makedirs(os.path.join(out, "out"), exist_ok=True)

geom = fc["geometry"]
geom.setdefault("sea ice categories", 5)
geom.setdefault("sea ice layers", 7)
geom.setdefault("snow layers", 1)
if a.layout:
    geom["MOM_input"]["LAYOUT"] = [int(v) for v in a.layout.split(",")]
ncat, nilyr, nslyr = geom["sea ice categories"], geom["sea ice layers"], geom["snow layers"]
ic = fc["initial condition"]
if isinstance(ic["date"], dt.datetime):
    t0 = ic["date"].replace(tzinfo=None)
else:
    t0 = dt.datetime.strptime(str(ic["date"]), "%Y-%m-%dT%H:%M:%SZ")
hours = int(a.window[2:-1])
t1 = t0 + dt.timedelta(hours=hours)
iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
bkg = os.path.join(ic["io"]["datapath"], ic["io"]["restart_file"])

model = dict(fc["model"])
model["restart"] = {"datapath": ic["io"]["datapath"], "restart_file": ic["io"]["restart_file"]}
# the analysis must be a state Icepack can step: bounds, volume and tracers of new ice
model["repair initial state"] = {"enabled": True}
if a.repair_first_guess:
    model["repair initial state"]["first guess"] = True
if a.transport:
    model["transport"] = a.transport
if a.subgrid_fringe:
    model["subgrid"] = {"enabled": True, "fringe": a.subgrid_fringe}
disp_vars = ["sea_ice_eastward_displacement", "sea_ice_northward_displacement"]
disp_io = {"sea_ice_eastward_displacement": "sigma_dx", "sea_ice_northward_displacement": "sigma_dy"}
disp_out = {"sea_ice_eastward_displacement": "dx", "sea_ice_northward_displacement": "dy"}
if a.displacement is not None:
    # the displaced analysis at t0, written by every run of the model (the last: the final
    # evaluation's)
    shutil.copy(bkg, os.path.join(out, "analysis_displaced.nc"))
    model["displacement"] = {"enabled": True, "output": {
        "datapath": out, "restart_file": "analysis_displaced.nc"}}

if a.output_restart:
    orst = os.path.abspath(a.output_restart)
    model["output restart"] = {"datapath": os.path.dirname(orst),
                               "restart_file": os.path.basename(orst), "date": iso(t1)}

cat = lambda q, k: f"sea_ice_category{k}_{q}"
snow = lambda q, k: f"sea_ice_snow_category{k}_{q}"
state_vars, control_vars = [], []
for k in range(1, ncat + 1):
    state_vars += [cat("area_fraction", k), cat("volume", k), snow("volume", k),
                   cat("surface_temperature", k), cat("pond_area_fraction", k),
                   cat("pond_depth", k), cat("pond_lid_thickness", k), cat("enthalpy", k),
                   cat("ice_salinity", k), snow("enthalpy", k)]
    control_vars += [cat("area_fraction", k), cat("volume", k), snow("volume", k)]
    if a.balance:
        control_vars += [cat("surface_temperature", k), cat("enthalpy", k),
                         cat("ice_salinity", k), snow("enthalpy", k)]
if a.displacement is not None:
    # absent from the restarts: the cice io reads them as 0
    state_vars += disp_vars
    control_vars += disp_vars

# --- standard deviations and the analysis file -------------------------------------------------
shutil.copy(bkg, os.path.join(out, "analysis.nc"))
for name in ["an_minus_bg.nc"] + [f"increment_{k}.nc" for k in range(a.nouter)]:
    shutil.copy(bkg, os.path.join(out, name))
    with netCDF4.Dataset(os.path.join(out, name), "a") as f:
        for v in ("aicen", "vicen", "vsnon"):
            f[v][:] = 0.0
        if a.displacement is not None:
            # the displacement increment (m), written through field io names
            for v in disp_out.values():
                f.createVariable(v, "f8", ("nj", "ni"))[:] = 0.0
shutil.copy(bkg, os.path.join(out, "stddev.nc"))
with netCDF4.Dataset(os.path.join(out, "stddev.nc"), "a") as f:
    an = f["aicen"][:].astype(float)
    vn = f["vicen"][:].astype(float)
    sn = f["vsnon"][:].astype(float)
    aice = an.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        sa = np.where(aice > 0.01, a.sa * an / np.maximum(aice, 1e-12), 0.0)
    freeze = np.zeros_like(aice, dtype=bool)
    if "frzmlt" in f.variables:
        freeze |= f["frzmlt"][:] > 0
    if "sst" in f.variables:
        freeze |= f["sst"][:] < -1.8 + a.margin_dt
    if a.mom_restart:
        with netCDF4.Dataset(a.mom_restart) as m:
            sst = np.ma.filled(m["Temp"][0, 0], 99.0)
            sss = np.ma.filled(m["Salt"][0, 0], 35.0)
        freeze |= sst < -0.054 * sss + a.margin_dt
    near = aice > 0.01
    for _ in range(a.margin_cells):  # dilation (periodic in i; the fold is ignored)
        near = (near | np.roll(near, 1, axis=1) | np.roll(near, -1, axis=1)
                | np.vstack([near[1:], near[-1:]]) | np.vstack([near[:1], near[:-1]]))
    margin = (aice <= 0.01) & freeze & near
    sa[0][margin] = a.margin
    f["aicen"][:] = sa
    if a.displacement is not None:
        tm = f["tmask"][:] > 0.5 if "tmask" in f.variables else np.ones_like(aice, dtype=bool)
        for name in disp_io.values():
            f.createVariable(name, "f8", ("nj", "ni"))[:] = np.where(tm, a.displacement * 1e3, 0.0)
    f["vicen"][:] = a.sv * vn
    f["vsnon"][:] = a.ss * sn
    if a.balance:
        # the thermodynamic controls, where the background category has ice: Tsfc 1 K; ice
        # enthalpy the change of a 0.5 K change of the layer temperature at fixed salinity (mushy
        # q(T, S)); salinity 0.5 ppt; snow enthalpy rhos cp_ice 0.5 K where there is snow
        from mushy import enthalpy_mush, temperature_mush
        ice = an > 0
        f["Tsfcn"][:] = np.where(ice, 1.0, 0.0)
        for k in range(1, nilyr + 1):
            q = np.asarray(f[f"qice{k:03d}"][:], float)
            s_ = np.asarray(f[f"sice{k:03d}"][:], float)
            with np.errstate(invalid="ignore", divide="ignore"):
                tk = temperature_mush(q, s_)
                dq = np.abs(enthalpy_mush(np.minimum(tk + 0.25, 0.0), s_)
                            - enthalpy_mush(tk - 0.25, s_))
            f[f"qice{k:03d}"][:] = np.where(ice & np.isfinite(dq), dq, 0.0)
            f[f"sice{k:03d}"][:] = np.where(ice, 0.5, 0.0)
        f["qsno001"][:] = np.where(ice & (sn > 0), 330.0 * 2106.0 * 0.5, 0.0)
    print(f"stddev: aicen sigma > 0 at {int((sa.sum(axis=0) > 0).sum())} cells "
          f"({int(margin.sum())} freezing margin), mean {sa[sa > 0].mean():.3f}")

# --- synthetic obs (test grid) -----------------------------------------------------------------
obs = []
for o in a.obs:
    name, rest = o.split("=", 1)
    passive = rest.endswith(":passive")
    obs.append((name, rest[:-len(":passive")] if passive else rest, passive))
if a.synthetic:
    os.makedirs(os.path.join(out, "obs"), exist_ok=True)
    with netCDF4.Dataset(a.synthetic) as g:
        lon = g["x"][1::2, 1::2]
        lat = g["y"][1::2, 1::2]
    with netCDF4.Dataset(a.obs_from or bkg) as f:
        aice = f["aicen"][:].sum(axis=0)
    j, i = np.nonzero(aice > 0.05)
    rng = np.random.default_rng(1)
    n = len(j)
    if a.obs_from:
        # all at the window end: the given state plus a bias
        secs = np.full(n, hours * 3600, dtype=np.int64)
        yo = np.clip(aice[j, i] + a.obs_bias, 0.0, 1.0)
    else:
        secs = rng.uniform(0, hours * 3600 - 1, n).astype(np.int64)
        # a smooth departure: the obs see less ice in the west of the grid and more in the east
        yo = np.clip(aice[j, i] + 0.15 * np.sin(np.deg2rad(lon[j, i])) + a.obs_bias, 0.0, 1.0)
    path = os.path.join(out, "obs", "icec_synthetic.nc")
    epoch = int((t0 - dt.datetime(1970, 1, 1)).total_seconds())
    with netCDF4.Dataset(path, "w") as f:
        f.createDimension("Location", n)
        f.createVariable("Location", "i4", ("Location",))[:] = np.arange(n)
        md = f.createGroup("MetaData")
        md.createVariable("latitude", "f4", ("Location",))[:] = lat[j, i]
        md.createVariable("longitude", "f4", ("Location",))[:] = lon[j, i]
        v = md.createVariable("dateTime", "i8", ("Location",))
        v.units = "seconds since 1970-01-01T00:00:00Z"
        v[:] = epoch + secs
        f.createGroup("ObsValue").createVariable("seaIceFraction", "f4", ("Location",))[:] = yo
        f.createGroup("ObsError").createVariable("seaIceFraction", "f4", ("Location",))[:] = 0.1
        f.createGroup("PreQC").createVariable("seaIceFraction", "i4", ("Location",))[:] = 0
    print(f"synthetic obs: {n} at {path}")
    obs.append(("icec_synthetic", path, False))

# --- yaml ----------------------------------------------------------------------------------------
diffusion_files = os.path.join(out, "diffusion_hz_ice")
disp_files = os.path.join(out, "diffusion_hz_disp")
ice_controls = [v for v in control_vars if v not in disp_vars]
# the diffusion groups: the ice controls (unless their correlation is the identity: a variable in
# no group passes through the diffusion block unchanged) and the displacement
ice_group = {"horizontal": {"fixed value": a.length_scale, "as gaussian": True}}
disp_group = {"variables": disp_vars,
              "horizontal": {"fixed value": a.displacement_length_scale, "as gaussian": True}}
calib_groups, read_groups, run_groups = [], [], []
if a.correlation == "diffusion":
    calib_groups.append(dict(ice_group, write={"filepath": diffusion_files}))
    read_groups.append({"variables": ice_controls, "horizontal": {"filepath": diffusion_files}})
    run_groups.append(dict(ice_group, variables=ice_controls))
if a.displacement is not None and a.displacement_length_scale > 0:
    if calib_groups:
        calib_groups[0]["variables"] = ice_controls
    calib_groups.append(dict(disp_group, write={"filepath": disp_files}))
    read_groups.append({"variables": disp_vars, "horizontal": {"filepath": disp_files}})
    run_groups.append(disp_group)
if not calib_groups:  # nothing to calibrate (the identity): the ice group, unused
    calib_groups.append(dict(ice_group, write={"filepath": diffusion_files}))
inc_io = {"field io names": disp_out} if a.displacement is not None else {}
calib = {
    "geometry": geom,
    "background": {"date": iso(t0), "state variables": control_vars,
                   "io": dict(ic["io"])},
    "background error": {
        "covariance model": "SABER",
        "saber central block": {
            "saber block name": "diffusion",
            "calibration": {
                "normalization": {"iterations": 1000},
                "groups": calib_groups,
            },
        },
    },
}

cookbook = {"vader custom cookbook": {"sea_ice_area_fraction": ["SeaIceAreaFraction_A"]}}

def observer(name, path, passive):
    f = [{"filter": "Bounds Check", "filter variables": [{"name": "seaIceFraction"}],
          "minvalue": 0.0, "maxvalue": 1.0}]
    if a.min_abs_lat > 0:  # polar obs only: reject |latitude| < min abs lat
        f.append({"filter": "Perform Action", "filter variables": [{"name": "seaIceFraction"}],
                  "where": [{"variable": {"name": "MetaData/latitude"},
                             "minvalue": -a.min_abs_lat, "maxvalue": a.min_abs_lat}],
                  "action": {"name": "reject"}})
    if a.thinning_km > 0:
        f.append({"filter": "Gaussian Thinning", "horizontal_mesh": a.thinning_km})
    bgcheck = {"filter": "Background Check", "filter variables": [{"name": "seaIceFraction"}],
               "threshold": 3.0}
    with netCDF4.Dataset(path) as f_obs:
        if "MetaData" in f_obs.groups and "invented" in f_obs["MetaData"].variables:
            # invented obs (make_invented_obs.py) are far from the background on purpose: exempt
            bgcheck["where"] = [{"variable": {"name": "MetaData/invented"}, "maxvalue": 0}]
    f.append(bgcheck)
    if passive:
        f.append({"filter": "Perform Action", "filter variables": [{"name": "seaIceFraction"}],
                  "action": {"name": "passivate"}})
    return {
        "obs space": {
            "name": name,
            "obsdatain": {"engine": {"type": "H5File", "obsfile": path}},
            "obsdataout": {"engine": {"type": "H5File",
                                      "obsfile": os.path.join(out, "out", f"{name}.nc")}},
            "simulated variables": ["seaIceFraction"],
        },
        "obs operator": {"name": "Identity",
                         "observation alias file": os.path.join(out, "obsop_name_map.yml")},
        "obs error": {"covariance model": "diagonal"},
        "get values": {"variable change": cookbook},
        "obs filters": f,
    }


with open(os.path.join(out, "obsop_name_map.yml"), "w") as fh:
    fh.write("variable maps:\n  - name: seaIceFraction\n    alias: sea_ice_area_fraction\n")

lmc = {"column physics": a.column_physics}
lm = {"name": "IceTLM", "model": model, "window length": a.window, "linear model": lmc}
if len(a.ninner) not in (1, a.nouter):
    raise SystemExit("--ninner: one value, or one per outer loop")
ninner = a.ninner * a.nouter if len(a.ninner) == 1 else a.ninner
if a.linear_model == "identity" and a.displacement is not None:
    lmc["steps"] = "identity"
elif a.linear_model == "identity":
    lm = {"name": "Identity", "tstep": model["tstep"]}
fgat = a.cost_type == "3D-FGAT"
tan = t0 + dt.timedelta(hours=hours / 2) if fgat else t0  # analysis time
var = {
    "cost function": {
        "cost type": a.cost_type,
        **({"jb evaluation": False} if a.no_jb_evaluation else {}),
        "time window": {"begin": iso(t0), "length": a.window},
        "geometry": geom,
        "model": dict(model, name="IceModel"),
        "analysis variables": control_vars,
        "background": {"date": iso(t0), "state variables": state_vars, "io": dict(ic["io"])},
        "background error": {
            "covariance model": "SABER",
            "saber central block": {
                "saber block name": "ID",
            } if not read_groups else {
                "saber block name": "diffusion",
                "read": {"groups": read_groups},
            } if not a.diffusion_in_run else {
                "saber block name": "diffusion",
                "calibration": {"normalization": {"iterations": 1000}, "groups": run_groups},
            },
            "saber outer blocks": [{
                "saber block name": "StdDev",  # SABER: the first listed is the innermost
                "read": {"model file": {
                    "date": iso(t0), "state variables": control_vars,
                    "io": dict({"filetype": "cice", "datapath": out, "restart_file": "stddev.nc"},
                               **({"field io names": disp_io} if a.displacement is not None
                                  else {}))}},
            }],
        },
        "observations": {
            "get values": {"variable change": cookbook},
            "observers": [observer(n, pth, pas) for n, pth, pas in obs],
        },
    },
    "variational": {
        "minimizer": {"algorithm": "DRPCG"},
        "iterations": [{
            "geometry": geom,
            "ninner": ninner[k],
            "gradient norm reduction": 1.0e-3,
            "linear model": lm,
            "get values": {"variable change": cookbook},
            "diagnostics": {"departures": "ombg"},
            # the minimizer's increment of outer loop k, from that loop's first guess (oops'
            # output increment is the repaired analysis minus the repaired background,
            # an_minus_bg.nc); the analysis increment is their sum
            "online diagnostics": {"write increment": True, "increment": {"state component": {
                "io": dict({"filetype": "cice gather", "datapath": out,
                            "restart_file": f"increment_{k}.nc"}, **inc_io)}}},
        } for k in range(a.nouter)],
    },
    "output": {
        "increment": [
            {"times": [iso(tan)],
             "io": dict({"filetype": "cice gather", "datapath": out,
                         "restart_file": "an_minus_bg.nc"}, **inc_io)},
        ],
        "analysis": [
            {"times": [iso(tan)],
             "io": {"filetype": "cice gather", "datapath": out, "restart_file": "analysis.nc"}},
        ],
    },
}
if a.balance:
    # K: the ice-only TorchBalance blocks, outside StdDev (B = K Sigma C Sigma^T K^T)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                                    "balance", "scripts"))
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                                    "balance"))
    try:
        from write_ice_balance_ts import export
    except ImportError as e:
        raise SystemExit(f"--balance needs a Python with torch (the mlvb venv): {e}")
    blocks, _ = export(os.path.join(out, "emulators"), a.balance_config, ocean=False)
    with open(os.path.join(out, "emulators", "torchbalance_blocks.yaml")) as fh:
        tb = yaml.safe_load(fh)["saber outer blocks"]
    var["cost function"]["background error"]["saber outer blocks"] += tb
    print(f"balance: {len(tb)} TorchBalance blocks, "
          f"{sum(len(b.emulators) for b in blocks)} emulators in {out}/emulators")
if fgat:
    var["cost function"]["fgat final evaluation"] = True
    for it in var["variational"]["iterations"]:
        del it["linear model"]
if a.tests:
    # adjoint tests only: oops' TL approximation and Taylor tests run the nonlinear model from
    # x + dx with dx a random draw of B, i.e. negative areas and aice > 1, and Icepack aborts
    for it in var["variational"]["iterations"]:
        it["online diagnostics"].update({
            "adj tlm test": not fgat, "adj obs test": True, "online adj test": True})

class NoAliasDumper(yaml.SafeDumper):
    def ignore_aliases(self, data):
        return True


def plain(x):
    """dates as ISO strings (eckit reads no YAML tags)"""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [plain(v) for v in x]
    if isinstance(x, dt.datetime):
        return iso(x.replace(tzinfo=None))
    return x


docs = [("calib.yaml", calib), ("var.yaml", var)]
if a.displacement is not None:
    # Dirac test of B (ice_var.x errortoolbox dirac.yaml): the eastward displacement at an ice edge
    # point of each hemisphere, the northward one at the first, and the area of category 1 there
    # (identity correlation: a single point, unless --correlation diffusion)
    with netCDF4.Dataset(geom["ocean_hgrid"]) as g:
        glon = g["x"][1::2, 1::2]
        glat = g["y"][1::2, 1::2]
    with netCDF4.Dataset(bkg) as f:
        aice = f["aicen"][:].sum(axis=0)
    pts = []
    for hemi in (glat > 0, glat < 0):
        j, i = np.nonzero(hemi & (aice > 0.3) & (aice < 0.7))
        if len(j):
            k = len(j) // 2
            pts.append((float(glon[j[k], i[k]]), float(glat[j[k], i[k]])))
    dvar = [("sea_ice_eastward_displacement", p_) for p_ in pts]
    if pts:
        dvar += [("sea_ice_northward_displacement", pts[0]),
                 ("sea_ice_category1_area_fraction", pts[0])]
    shutil.copy(bkg, os.path.join(out, "dirac_out.nc"))
    with netCDF4.Dataset(os.path.join(out, "dirac_out.nc"), "a") as f:
        for v in ("aicen", "vicen", "vsnon"):
            f[v][:] = 0.0
        for v in disp_out.values():
            f.createVariable(v, "f8", ("nj", "ni"))[:] = 0.0
    dirac = {"lon": [q[1][0] for q in dvar], "lat": [q[1][1] for q in dvar],
             "level": [1] * len(dvar), "variable": [q[0] for q in dvar]}
    docs.append(("dirac.yaml", {
        "geometry": geom,
        "background": {"date": iso(t0), "state variables": control_vars, "io": dict(ic["io"])},
        "background error": var["cost function"]["background error"],
        "increment variables": control_vars,
        "dirac": dirac,
        "diagnostic points": dirac,
        "output dirac": {"io": dict({"filetype": "cice gather", "datapath": out,
                                     "restart_file": "dirac_out.nc"}, **inc_io)},
    }))
    print("dirac points: " + ", ".join(f"{v} ({lo:.2f}, {la:.2f})" for v, (lo, la) in dvar))

for name, doc in docs:
    with open(os.path.join(out, name), "w") as fh:
        fh.write(f"# ice_var.x {'var' if name == 'var.yaml' else 'errortoolbox'}: "
                 f"{os.path.basename(a.forecast_yaml)}, window {iso(t0)} + {a.window}\n")
        yaml.dump(plain(doc), fh, Dumper=NoAliasDumper, sort_keys=False,
                  default_flow_style=None, width=100)
    print(os.path.join(out, name))
