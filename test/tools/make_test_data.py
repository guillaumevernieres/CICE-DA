#!/usr/bin/env python3
"""Test data of the ice model on the i-JEDI MOM6 test grid (72 x 35, tripolar fold).

Usage: make_test_data.py <ijedi_generated_mom6_dir> <output_dir> [minimum_depth]

From the files that i-JEDI's gen_mom6_testdata.py writes (ocean_topog.nc, cice6_restart.nc),
writes to <output_dir>:
  cice_restart.nc   a complete CICE restart (2021-01-01 00Z): the State fields with a
                    physically consistent ice (categories inside the CICE ITD bounds, mushy
                    enthalpies of a linear temperature profile), and the variables that are not
                    i-JEDI State fields: uvel, vvel (U points, zero on land U points, tripole
                    right half = -left half), stressp/stressm/stress12_1..4, iceumask, iage,
                    alvl, vlvl, dhs, ffrac, scale_factor, coszen, swvdr/swvdf/swidr/swidf,
                    strocnxT, strocnyT, fsnow
  hist.<YYYY-mm-dd-sssss>.nc   CICE-like 3-hourly instantaneous history forcing (_h variables,
                    CICE units) at 00, 03, ..., 12Z
"""
import os
import sys

import netCDF4
import numpy as np

NCAT, NILYR, NSLYR = 5, 7, 1
HBOUNDS = np.array([0.0, 0.6445, 1.3914, 2.4702, 4.5673, 9.3334])  # CICE kcatbound = 0
HCAT = np.array([0.35, 1.0, 1.9, 3.4, 6.0])
WCAT = np.array([0.15, 0.25, 0.3, 0.2, 0.1])
RHOI, RHOS, RHOW = 917.0, 330.0, 1026.0
CP_ICE, CP_OCN, LFRESH = 2106.0, 4218.0, 3.34e5
MU = 0.054


def wet_mask(topog, min_depth):
    with netCDF4.Dataset(topog) as ds:
        if "wet" in ds.variables:
            return (ds["wet"][:] > 0.5).astype(np.float64)
        return (ds["depth"][:] > min_depth).astype(np.float64)


def fold_partner(i, ni):
    return ni - 1 - i


def t_neighbours(j, i, ni, nj):
    """The four T points around U(j, i): (j, i), (j, i+1), (j+1, i), (j+1, i+1), tripole fold."""
    pts = []
    for dj, di in ((0, 0), (0, 1), (1, 0), (1, 1)):
        jj, ii = j + dj, (i + di) % ni
        if jj == nj:
            jj, ii = nj - 1, fold_partner(ii, ni)
        pts.append((jj, ii))
    return pts


def u_mask(wet):
    nj, ni = wet.shape
    um = np.zeros_like(wet)
    for j in range(nj):
        for i in range(ni):
            if j == nj - 1 and (i == ni // 2 - 1 or i == ni - 1):
                continue  # fold seam points map onto themselves
            um[j, i] = float(all(wet[p] > 0.5 for p in t_neighbours(j, i, ni, nj)))
    return um


def fold_vector(field):
    """Right half of the fold row = - left twin (CICE tripole U points); seam points zero."""
    nj, ni = field.shape
    j = nj - 1
    for i in range(ni):
        if i == ni // 2 - 1 or i == ni - 1:
            field[j, i] = 0.0
        elif 2 * (i + 1) >= ni:
            field[j, i] = -field[j, ni - 2 - i]
    return field


def fold_scalar(field):
    nj, ni = field.shape
    j = nj - 1
    for i in range(ni):
        if i == ni // 2 - 1 or i == ni - 1:
            field[j, i] = 0.0
        elif 2 * (i + 1) >= ni:
            field[j, i] = field[j, ni - 2 - i]
    return field


def enthalpy_ice(t, s):
    """Mushy-layer enthalpy (J/m^3) of ice at temperature t (C) and bulk salinity s (ppt),
    linear liquidus T_l = -mu S_br."""
    sbr = np.maximum(-t / MU, 1.0e-6)
    phi = np.clip(s / sbr, 0.0, 1.0)
    return phi * (CP_OCN * RHOW - CP_ICE * RHOI) * t + RHOI * CP_ICE * t - (1.0 - phi) * RHOI * LFRESH


def enthalpy_snow(t):
    return -RHOS * (LFRESH - CP_ICE * t)


def write_restart(src, out, wet, lat, lon):
    nj, ni = wet.shape
    with netCDF4.Dataset(src) as ds:
        aice = np.clip(ds["aicen"][:].sum(axis=0), 0.0, 1.0) * wet
    aice = np.where(aice > 0.05, aice, 0.0)
    arctic = lat > 0.0
    tsfc = np.where(arctic, -18.0, -3.0)
    sss = 34.0
    tf = -MU * sss
    hsnow = np.where(arctic, 0.25, 0.08)

    with netCDF4.Dataset(out, "w", format="NETCDF4") as ds:
        ds.title = "CICE restart (synthetic test data, ice model tests)"
        ds.source = "make_test_data.py"
        ds.istep1 = 0
        ds.myear, ds.mmonth, ds.mday, ds.msec = 2021, 1, 1, 0
        ds.createDimension("ni", ni)
        ds.createDimension("nj", nj)
        ds.createDimension("ncat", NCAT)

        def var(name, dims, value):
            v = ds.createVariable(name, "f8", dims)
            v[:] = value

        cat3 = ("ncat", "nj", "ni")
        aicen = WCAT[:, None, None] * aice[None]
        vicen = aicen * HCAT[:, None, None] * np.where(arctic, 1.0, 0.6)[None]
        vsnon = aicen * hsnow[None]
        ice = (aicen > 0.0).astype(np.float64)
        var("aicen", cat3, aicen)
        var("vicen", cat3, vicen)
        var("vsnon", cat3, vsnon)
        var("Tsfcn", cat3, np.where(ice > 0, tsfc[None], tf))
        var("iage", cat3, 86400.0 * 100.0 * ice)
        var("alvl", cat3, 0.9 * ice)
        var("vlvl", cat3, 0.85 * ice)
        var("apnd", cat3, np.where(arctic[None], 0.0, 0.05) * ice)
        var("hpnd", cat3, np.where(arctic[None], 0.0, 0.03) * ice)
        var("ipnd", cat3, 0.0 * ice)
        var("dhs", cat3, 0.0 * ice)
        var("ffrac", cat3, 0.0 * ice)
        for k in range(1, NILYR + 1):
            z = (k - 0.5) / NILYR
            # temperature linear from the snow-ice interface to the freezing point at the base
            t_top = np.where(arctic, -12.0, -2.5)
            t = t_top + (tf - t_top) * z
            s = 2.0 + 4.0 * z
            var(f"sice{k:03d}", cat3, s * ice)
            var(f"qice{k:03d}", cat3, enthalpy_ice(t, s)[None] * ice)
        for k in range(1, NSLYR + 1):
            t = np.where(arctic, -15.0, -2.8)
            var(f"qsno{k:03d}", cat3, enthalpy_snow(t)[None] * (vsnon > 0))

        um = u_mask(wet)
        # ice velocity: an eddy-like field, only where the four T cells have ice
        aiu = np.zeros_like(aice)
        for j in range(nj):
            for i in range(ni):
                aiu[j, i] = np.mean([aice[p] for p in t_neighbours(j, i, ni, nj)])
        iceu = um * (aiu > 0.15)
        jj, ii = np.meshgrid(np.arange(nj), np.arange(ni), indexing="ij")
        uvel = 0.10 * np.sin(2 * np.pi * ii / 24.0) * np.cos(np.pi * jj / 12.0) * iceu
        vvel = -0.08 * np.cos(2 * np.pi * ii / 18.0) * np.sin(np.pi * jj / 10.0) * iceu
        var("uvel", ("nj", "ni"), fold_vector(uvel))
        var("vvel", ("nj", "ni"), fold_vector(vvel))
        var("iceumask", ("nj", "ni"), fold_scalar(iceu.copy()))
        tice = (aice > 0).astype(np.float64)
        for name, scale in (("stressp", -2.0e3), ("stressm", 5.0e2), ("stress12", 2.0e2)):
            for c in range(1, 5):
                var(f"{name}_{c}", ("nj", "ni"),
                    scale * (1.0 + 0.1 * c) * np.cos(2 * np.pi * ii / 36.0) * tice)
        var("scale_factor", ("nj", "ni"), 50.0 * tice)
        var("coszen", ("nj", "ni"), np.clip(np.cos(np.radians(lat - (-23.0))), 0, 1))
        for name, frac in (("swvdr", 0.28), ("swvdf", 0.24), ("swidr", 0.31), ("swidf", 0.17)):
            var(name, ("nj", "ni"), frac * np.where(arctic, 0.0, 400.0) * wet)
        var("strocnxT", ("nj", "ni"), 0.01 * tice)
        var("strocnyT", ("nj", "ni"), -0.01 * tice)
        var("fsnow", ("nj", "ni"), 1.0e-6 * wet)
        var("sst", ("nj", "ni"), np.where(aice > 0, tf, 2.0) * wet)
        var("frzmlt", ("nj", "ni"), 0.0 * wet)
    return aice, um


def write_forcing(outdir, wet, lat, lon, aice):
    """3-hourly CICE-like history: instantaneous _h fields, CICE history units."""
    nj, ni = wet.shape
    fill = np.float32(1.0e30)
    arctic = lat > 0.0
    for h in range(0, 31, 3):  # 0 to 30 h: 24-h windows (4D-Var) and their spin-up margin
        sec = (h % 24) * 3600
        name = os.path.join(outdir, f"hist.2021-01-{1 + h // 24:02d}-{sec:05d}.nc")
        phase = 2 * np.pi * h / 24.0
        with netCDF4.Dataset(name, "w", format="NETCDF4") as ds:
            ds.createDimension("time", None)
            ds.createDimension("nj", nj)
            ds.createDimension("ni", ni)
            t = ds.createVariable("time", "f8", ("time",))
            t.units = "days since 2021-01-01 00:00:00"
            t[0] = h / 24.0

            def var(vname, value, units):
                v = ds.createVariable(vname, "f4", ("time", "nj", "ni"), fill_value=fill)
                v.units = units
                v[0] = np.where(wet > 0.5, value, fill).astype(np.float32)

            var("aice_h", aice, "1")
            var("Tair_h", np.where(arctic, -25.0, -1.5) + 2.0 * np.sin(phase + np.radians(lon)), "C")
            var("Qref_h", aice * np.where(arctic, 0.5, 3.0), "g/kg")
            var("uatm_h", 6.0 * np.cos(np.radians(lat)) + 2.0 * np.sin(phase), "m/s")
            var("vatm_h", 4.0 * np.sin(np.radians(2 * lon)) * np.cos(phase), "m/s")
            sw = np.where(arctic, 0.0, 300.0 * max(0.0, np.cos(phase - np.pi)))
            var("fswdn_h", sw + 0.0 * lat, "W/m^2")
            var("flwdn_h", np.where(arctic, 180.0, 280.0) + 0.0 * lat, "W/m^2")
            var("snow_ai_h", aice * 0.2, "cm/day")
            var("rain_ai_h", aice * np.where(arctic, 0.0, 0.1), "cm/day")
            var("sst_h", np.where(aice > 0, -MU * 34.0, 1.0) + 0.0 * lat, "C")
            var("sss_h", 34.0 + 0.0 * lat, "ppt")
            var("frzmlt_h", np.where(arctic, 20.0, -30.0) * (aice > 0), "W/m^2")
            var("uocn_h", 0.05 * np.sin(np.radians(3 * lon)) * (aice > 0), "m/s")
            var("vocn_h", 0.05 * np.cos(np.radians(2 * lon)) * (aice > 0), "m/s")


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    src, out = sys.argv[1], sys.argv[2]
    min_depth = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
    os.makedirs(out, exist_ok=True)
    wet = wet_mask(os.path.join(src, "ocean_topog.nc"), min_depth)
    with netCDF4.Dataset(os.path.join(src, "soca_gridspec.72x35x25.nc")) as gs:
        lat = gs["lat"][0].data
        lon = gs["lon"][0].data
    aice, um = write_restart(os.path.join(src, "cice6_restart.nc"),
                             os.path.join(out, "cice_restart.nc"), wet, lat, lon)
    write_forcing(out, wet, lat, lon, aice)
    print(f"wet T points {int(wet.sum())}, wet U points {int(um.sum())}, "
          f"ice T points {int((aice > 0).sum())}")


if __name__ == "__main__":
    main()
