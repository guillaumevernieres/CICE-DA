#!/usr/bin/env python3
"""M1 column case: the same columns, namelist and forcing for icedrv and icemodel_columns.x.

Usage: make_column_case.py <ice_in> <icepack_in template> <outdir> <season> <nsteps> <dt>

Writes to <outdir>:
  iced_in.nc   icedrv NetCDF restart with 21 columns (column 4 is icedrv's land column):
               pack, marginal ice zone, thin ice, new ice, melting ice with ponds, and mixed
               variants, at icedrv's positions; shortwave and snowfall of the season's default
               forcing (icedrv keeps the restart's values with default forcing)
  icepack_in   icedrv namelist: the GFS ice_in physics, prescribed ocean, default forcing of the
               season, conservation checks on, restart at the end
  ice_in       the GFS ice_in with conserv_check = .true. (for icemodel_columns.x)
"""
import os
import re
import sys

import f90nml
import netCDF4
import numpy as np

NCAT, NILYR, NSLYR, NX = 5, 7, 1, 21
RHOI, RHOS, RHOW = 917.0, 330.0, 1026.0
CP_ICE, CP_OCN, LFRESH = 2106.0, 4218.0, 3.34e5
MU = 0.054
HMID = np.array([0.3, 1.0, 1.9, 3.4, 6.0])


def enthalpy_ice(t, s):
    sbr = np.maximum(-t / MU, 1.0e-6)
    phi = np.clip(s / sbr, 0.0, 1.0)
    return phi * (CP_OCN * RHOW - CP_ICE * RHOI) * t + RHOI * CP_ICE * t - (1 - phi) * RHOI * LFRESH


def enthalpy_snow(t):
    return -RHOS * (LFRESH - CP_ICE * t)


def columns(season):
    """(aicen, hin, hsn, tsfc, ttop, ponds) of every column."""
    rng = np.random.default_rng(20261125)
    cols = []
    warm = season == "summer"
    for i in range(NX):
        if i == 3:  # icedrv's land column
            cols.append(None)
            continue
        kind = ["pack", "pack", "pack", None, "miz", "miz", "miz", "thin", "thin", "thin",
                "new", "new", "new", "melt", "melt", "melt", "pack", "miz", "thin", "melt",
                "new"][i]
        if kind == "pack":
            a = np.array([0.05, 0.15, 0.35, 0.3, 0.12]) * rng.uniform(0.95, 1.0)
            hs = rng.uniform(0.1, 0.4)
        elif kind == "miz":
            a = np.array([0.2, 0.15, 0.1, 0.05, 0.0]) * rng.uniform(0.6, 1.2)
            hs = rng.uniform(0.02, 0.1)
        elif kind == "thin":
            a = np.array([0.85, 0.05, 0.0, 0.0, 0.0]) * rng.uniform(0.9, 1.05)
            hs = rng.uniform(0.0, 0.03)
        elif kind == "new":
            a = np.array([0.05, 0.0, 0.0, 0.0, 0.0]) * rng.uniform(0.5, 1.5)
            hs = 0.0
        else:  # melt: warm ice near its melting point, ponds
            a = np.array([0.1, 0.3, 0.3, 0.15, 0.05]) * rng.uniform(0.8, 1.0)
            hs = rng.uniform(0.0, 0.05)
        h = HMID * rng.uniform(0.85, 1.15, NCAT)
        if kind == "thin":
            h[0] = rng.uniform(0.15, 0.4)
        if kind == "new":
            h[0] = rng.uniform(0.03, 0.08)
        ttop = rng.uniform(-3.0, -1.0) if (warm or kind == "melt") else rng.uniform(-20.0, -6.0)
        tsfc = ttop - (1.0 if hs > 0 else 0.0) * (0.0 if warm else rng.uniform(1.0, 5.0))
        ponds = kind == "melt" or (warm and kind == "pack")
        cols.append((a, h, hs, tsfc, ttop, ponds))
    return cols


def write_restart(path, season):
    sss = 34.0
    tf = -MU * sss
    cols = columns(season)
    f = {}
    shp = (NCAT, NX)
    for v in ("aicen", "vicen", "vsnon", "Tsfcn", "iage", "alvl", "vlvl", "apnd", "hpnd", "ipnd",
              "dhsn", "ffracn"):
        f[v] = np.zeros(shp)
    for k in range(NILYR):
        f[f"qice{k+1:03d}"] = np.zeros(shp)
        f[f"sice{k+1:03d}"] = np.zeros(shp)
    for k in range(NSLYR):
        f[f"qsno{k+1:03d}"] = np.zeros(shp)
    f["Tsfcn"][:] = tf
    for i, c in enumerate(cols):
        if c is None:
            continue
        a, h, hs, tsfc, ttop, ponds = c
        for n in range(NCAT):
            if a[n] <= 0.0:
                continue
            f["aicen"][n, i] = a[n]
            f["vicen"][n, i] = a[n] * h[n]
            f["vsnon"][n, i] = a[n] * hs
            f["Tsfcn"][n, i] = tsfc
            f["iage"][n, i] = 86400.0 * (30.0 + 50.0 * n)
            f["alvl"][n, i] = 0.9 - 0.1 * n
            f["vlvl"][n, i] = 0.85 - 0.1 * n
            if ponds:
                f["apnd"][n, i] = 0.2
                f["hpnd"][n, i] = 0.05
            for k in range(NILYR):
                z = (k + 0.5) / NILYR
                t = ttop + (tf - ttop) * z
                s = 2.0 + 4.0 * z
                f[f"sice{k+1:03d}"][n, i] = s
                f[f"qice{k+1:03d}"][n, i] = enthalpy_ice(t, s)
            for k in range(NSLYR):
                f[f"qsno{k+1:03d}"][n, i] = enthalpy_snow(min(tsfc, -0.5)) if hs > 0 else 0.0
    sw = 50.0 if season == "summer" else 0.0
    with netCDF4.Dataset(path, "w") as ds:
        ds.istep1 = np.int32(0)
        ds.time = 0.0
        ds.time_forc = 0.0
        ds.createDimension("ni", NX)
        ds.createDimension("ncat", NCAT)
        for v, x in f.items():
            ds.createVariable(v, "f8", ("ncat", "ni"))[:] = x
        for v, x in (("scale_factor", 0.0), ("swvdr", sw), ("swvdf", sw), ("swidr", sw),
                     ("swidf", sw), ("fsnow", 0.0), ("sst", -1.8), ("frzmlt", 0.0)):
            ds.createVariable(v, "f8", ("ni",))[:] = np.full(NX, x)


def namelists(ice_in, template, outdir, season, nsteps, dt):
    gfs = f90nml.read(ice_in)
    nml = f90nml.read(template)

    def gfs_value(group, key):
        g = gfs.get(group, {})
        return g.get(key) if key in g else None

    # physics of the GFS run, group by group, for every key the icedrv namelist has
    for group in ("grid_nml", "tracer_nml", "thermo_nml", "dynamics_nml", "shortwave_nml",
                  "ponds_nml", "snow_nml", "forcing_nml"):
        if group not in nml:
            continue
        for key in list(nml[group].keys()):
            v = gfs_value(group, key)
            if v is not None:
                nml[group][key] = v
    # CICE defaults where the icedrv template differs and ice_in is silent (icepack_bridge.F90)
    cice_defaults = {"thermo_nml": {"tliquidus_max": 0.0, "hi_min": 0.01, "ksno": 0.3,
                                    "floediam": 300.0, "hfrazilmin": 0.05},
                     "shortwave_nml": {"sw_frac": 0.9, "sw_dtemp": 0.02},
                     "forcing_nml": {"atmiter_conv": 0.0, "calc_dragio": False,
                                     "congel_freeze": "two-step",
                                     "saltflux_option": "constant", "ice_ref_salinity": 4.0}}
    for group, kv in cice_defaults.items():
        for key, v in kv.items():
            if group in nml and key in nml[group] and gfs_value(group, key) is None:
                nml[group][key] = v
    s = nml["setup_nml"]
    s.update({"year_init": 2015, "istep0": 0, "dt": float(dt), "npt": int(nsteps),
              "ice_ic": "iced_in.nc", "restart": True, "restart_dir": "./restart/",
              "restart_format": "nc", "dumpfreq": "y", "dump_last": True, "diagfreq": 100000,
              "history_format": "none", "conserv_check": True, "use_leap_years": False})
    fo = nml["forcing_nml"]
    fo.update({"atm_data_type": "default", "ocn_data_type": "default",
               "bgc_data_type": "default", "default_season": season,
               "oceanmixed_ice": False, "restore_ocn": False})
    nml.write(os.path.join(outdir, "icepack_in"), force=True)

    # ice_in of the model: the GFS one, conservation checks on
    text = open(ice_in).read()
    text = re.sub(r"(&setup_nml\s*\n)", r"\1    conserv_check       = .true.\n", text, count=1)
    with open(os.path.join(outdir, "ice_in"), "w") as f:
        f.write(text)


def main():
    if len(sys.argv) != 7:
        print(__doc__)
        sys.exit(1)
    ice_in, template, outdir, season, nsteps, dt = sys.argv[1:]
    os.makedirs(os.path.join(outdir, "restart"), exist_ok=True)
    write_restart(os.path.join(outdir, "iced_in.nc"), season)
    namelists(ice_in, template, outdir, season, nsteps, dt)
    print(f"column case ({season}) in {outdir}")


if __name__ == "__main__":
    main()
