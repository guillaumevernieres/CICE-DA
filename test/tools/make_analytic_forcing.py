#!/usr/bin/env python3
"""Analytic but realistic forcing on the 1/4-degree CICE/MOM6 grid, for ice_forecast.x and for
standalone CICE (M6).

Usage: make_analytic_forcing.py <grid file> <outdir> [--start 2026-05-03T21:00:00Z] [--hours 48]
                                [--storm-train] [--seasonal] [--model-only] [--plot out.png]

--storm-train  after the 5 storms of the first two days, a new cyclone every 60 h in each of their
               regions, on jittered copies of their tracks (fixed seed), for long forecasts
--seasonal     the air temperature drifts with the date: +0.15 K/day in the northern hemisphere
               (spring warming), -0.10 K/day in the southern (onset of winter)
--model-only   write only the files of ice_forecast.x (no CICE atmosphere and ocean files)
Without these options the output is that of the M6 48-h case.

<grid file>: a CICE history file on the grid (TLAT, TLON, ANGLET, tmask), e.g. the GFS
history gdas.tHHz.inst.f006.nc.

Every field is defined at the T points, east/north vectors are turned to the grid (i, j) frame
with CICE's prepare_forcing formula and ANGLET, and the same float32 arrays are written for both
models:
  <outdir>/tx1/8XDAILY/JRA55_03hr_forcing_<year>.nc   CICE, atm_data_type = 'JRA55',
      atm_data_dir = <outdir>/tx1 (JRA55_files needs gx1, gx3 or tx1 in the path),
      rotate_wind = .false., precip_units = 'mks'. One record per 3 h of the year
      (record = 8*yday - 7 + hour/3): netCDF-4 with one chunk per record, and only the records
      of the run are written.
  <outdir>/ocean_analytic.nc   CICE, ocn_data_type = 'ncar' (12 identical months)
  <outdir>/model/analytic.YYYY-MM-DD-SSSSS.nc   ice_forecast.x, one record per file
      (ForcingReaderMOM6, fields in analytic_fields.yaml printed at the end)

JRA55 convention, kept in both models: states (Tair, Qa, winds) are instantaneous at the record
time and interpolated in time; fluxes (fsw, flw, precipitation) are means over the 3 hours
after the record time and held. The model is run with atmosphere: {convention: cice standalone,
hold: [fsw, flw, fprecip], cap Tair over ice: true, sst at freezing: true}.

The fields (early May):
  Tair   zonal profile per hemisphere (0 C at 66 N to -12 C at the pole; 0 C at 58 S to -25 C
         at 75 S), 1.5 K diurnal cycle, +4 K in the warm sector of each storm
  Qa     85 % of saturation over ice/water at Tair
  flw    (0.70 + 0.25 cloud) sigma Tair^4
  fsw    1361 W/m^2 x cos(zenith) x 0.75 x (1 - 0.6 cloud), true solar geometry
  winds  Beaufort High (77 N, 150 W) and SH westerlies/polar easterlies, plus moving cyclones
         (Gaussian-pressure vortices, 20 degree inflow): 2 in the Arctic, 3 around 60 S
  precip 0.5 mm/day + up to 8 mm/day ahead of each storm; cloud 0.3 + 0.6 in the storms
  ocean  Beaufort Gyre, Transpolar Drift, ACC, Weddell and Ross gyres, Antarctic coastal
         current (T points, grid frame); sss = 34, sst at freezing, frzmlt = 0
"""
import argparse
import datetime as dt
import os

import netCDF4
import numpy as np

RE = 6371.0e3           # Earth radius (m)
SIGMA = 5.67e-8
S0 = 1361.0
TFFRESH = 273.15
DEG = np.pi / 180.0

p = argparse.ArgumentParser()
p.add_argument("grid")
p.add_argument("outdir")
p.add_argument("--start", default="2026-05-03T21:00:00Z")
p.add_argument("--hours", type=int, default=48)
p.add_argument("--plot", default="")
p.add_argument("--storm-train", action="store_true")
p.add_argument("--seasonal", action="store_true")
p.add_argument("--model-only", action="store_true")
p.add_argument("--skip-existing", action="store_true",
               help="keep the model files already in <outdir>/model (extending a forcing)")
p.add_argument("--part", default="0/1",
               help="k/n: compute only the records k, k + n, ... (run n of these in parallel, "
                    "with --model-only; each writes the same analytic_fields.yaml)")
a = p.parse_args()

t0 = dt.datetime.strptime(a.start, "%Y-%m-%dT%H:%M:%SZ")
if t0.hour % 3 or t0.minute or t0.second:
    raise SystemExit("start must be on a 3-hour boundary")
nrec = a.hours // 3 + 2          # records t0 .. t0 + hours + 3 h (CICE reads one ahead)
times = [t0 + dt.timedelta(hours=3 * k) for k in range(nrec)]

with netCDF4.Dataset(a.grid) as g:
    lat = g["TLAT"][:].astype(np.float64).filled(0.0)
    lon = g["TLON"][:].astype(np.float64).filled(0.0)
    angle = g["ANGLET"][:].astype(np.float64).filled(0.0)
    tmask = g["tmask"][:].astype(np.float64).filled(0.0) > 0.5
nj, ni = lat.shape
phi, lam = lat * DEG, lon * DEG


# --------------------------------------------------------------------------------------------
# geometry on the sphere
def dist_bearing(lat0, lon0):
    """Great-circle distance (m) from every point to (lat0, lon0) and the bearing (rad,
    clockwise from north) from every point towards it."""
    p0, l0 = lat0 * DEG, lon0 * DEG
    dl = l0 - lam
    c = np.clip(np.sin(phi) * np.sin(p0) + np.cos(phi) * np.cos(p0) * np.cos(dl), -1.0, 1.0)
    d = RE * np.arccos(c)
    b = np.arctan2(np.sin(dl) * np.cos(p0),
                   np.cos(phi) * np.sin(p0) - np.sin(phi) * np.cos(p0) * np.cos(dl))
    return d, b


def vortex(lat0, lon0, vmax, radius, cyclonic, inflow_deg):
    """East/north velocity of a Gaussian-pressure vortex: V(r) = vmax (r/R) exp((1 - (r/R)^2)/2),
    cyclonic or anticyclonic for the hemisphere of the centre, with a cross-isobar angle towards
    the centre (cyclone) or away from it (anticyclone)."""
    d, b = dist_bearing(lat0, lon0)
    x = d / radius
    v = vmax * x * np.exp(0.5 * (1.0 - x * x))
    ie, in_ = np.sin(b), np.cos(b)              # unit vector towards the centre
    # counterclockwise tangent seen from above: k x outward, with k x (e, n) = (-n, e) and
    # outward = (-ie, -in_)
    te, tn = in_, -ie
    sense = 1.0 if (lat0 > 0) == cyclonic else -1.0   # NH cyclone and SH anticyclone: CCW
    al = inflow_deg * DEG
    s = 1.0 if cyclonic else -1.0                # inflow for cyclones, outflow for anticyclones
    ue = v * (sense * np.cos(al) * te + s * np.sin(al) * ie)
    vn = v * (sense * np.cos(al) * tn + s * np.sin(al) * in_)
    return ue, vn


def gaussian(lat0, lon0, radius):
    d, _ = dist_bearing(lat0, lon0)
    return np.exp(-(d / radius) ** 2)


def offset(lat0, lon0, dist, bearing_deg):
    """Point at a distance (m) and bearing from (lat0, lon0)."""
    p0, l0, br, dd = lat0 * DEG, lon0 * DEG, bearing_deg * DEG, dist / RE
    p1 = np.arcsin(np.sin(p0) * np.cos(dd) + np.cos(p0) * np.sin(dd) * np.cos(br))
    l1 = l0 + np.arctan2(np.sin(br) * np.sin(dd) * np.cos(p0), np.cos(dd) - np.sin(p0) * np.sin(p1))
    return p1 / DEG, l1 / DEG


def to_grid(ue, vn):
    """East/north to the grid frame, as CICE's prepare_forcing does with ANGLET."""
    return (ue * np.cos(angle) + vn * np.sin(angle), vn * np.cos(angle) - ue * np.sin(angle))


# --------------------------------------------------------------------------------------------
# storms: start position, velocity (deg/h), vmax (m/s), radius (m), peak time (h), width (h)
STORMS = [
    # Arctic: Barents -> Kara, Beaufort crossing towards the Canadian Archipelago
    dict(lat=72.0, lon=20.0, dlat=0.06, dlon=1.15, vmax=15.0, radius=500e3, peak=18.0, width=24.0),
    dict(lat=70.0, lon=-170.0, dlat=0.20, dlon=1.00, vmax=14.0, radius=600e3, peak=36.0, width=24.0),
    # Southern Ocean, eastward around 60 S
    dict(lat=-62.0, lon=0.0, dlat=0.0, dlon=0.78, vmax=18.0, radius=600e3, peak=12.0, width=30.0),
    dict(lat=-60.0, lon=120.0, dlat=-0.03, dlon=0.80, vmax=18.0, radius=600e3, peak=24.0, width=30.0),
    dict(lat=-64.0, lon=-120.0, dlat=0.02, dlon=0.70, vmax=16.0, radius=550e3, peak=36.0, width=30.0),
]


# storm train: a new storm every TRAIN_PERIOD hours in each region of the storms above, on a
# copy of its track shifted in time (positions relative to tref, the time the copy is at the
# start position), jittered by up to 3 degrees of latitude, 15 of longitude, 20 % in speed and
# strength
TRAIN_PERIOD = 60.0
# The storms are drawn in blocks of TRAIN_BLOCK hours (one random sequence, block after block),
# so a longer forcing keeps the storms of a shorter one: the 60-day forcing has the storms of the
# 15-day one, and a run can be continued from a restart with the longer forcing.
TRAIN_BLOCK = 360.0
if a.storm_train:
    rng = np.random.default_rng(2026)
    templates = list(STORMS)
    nexts = [1] * len(templates)
    horizon = min(a.hours, TRAIN_BLOCK)
    while True:
        for i, s0 in enumerate(templates):
            k = nexts[i]
            while s0["peak"] + k * TRAIN_PERIOD <= horizon + 2.0 * s0["width"]:
                f, v = rng.uniform(0.8, 1.2, 2)
                STORMS.append(dict(s0, lat=s0["lat"] + rng.uniform(-3.0, 3.0),
                                   lon=s0["lon"] + rng.uniform(-15.0, 15.0), dlat=f * s0["dlat"],
                                   dlon=f * s0["dlon"], vmax=v * s0["vmax"],
                                   peak=s0["peak"] + k * TRAIN_PERIOD, tref=k * TRAIN_PERIOD,
                                   train=True))
                k += 1
            nexts[i] = k
        if horizon >= a.hours:
            break
        horizon = min(a.hours, horizon + TRAIN_BLOCK)

# seasonal drift of the air temperature (K/day), --seasonal
TREND_NH, TREND_SH = 0.15, -0.10


def active(th):
    """The storms at hours th: the M6 storms always (bit-identical output without
    --storm-train), the train's only within 3 widths of their peak."""
    return [s for s in STORMS
            if not s.get("train") or abs(th - s["peak"]) < 3.0 * s["width"]]


def storm_state(s, th):
    amp = np.exp(-((th - s["peak"]) / s["width"]) ** 2)
    tr = th - s.get("tref", 0.0)
    return s["lat"] + s["dlat"] * tr, s["lon"] + s["dlon"] * tr, amp


def heading(s):
    """Bearing of the storm's motion (deg)."""
    return np.degrees(np.arctan2(s["dlon"] * np.cos(s["lat"] * DEG), s["dlat"]))


def clouds_precip(th):
    """Cloud fraction and precipitation (mm/day) at hours th since the start."""
    c = np.full(lat.shape, 0.3)
    pr = np.full(lat.shape, 0.5)
    for s in active(th):
        la, lo, amp = storm_state(s, th)
        pla, plo = offset(la, lo, 0.4 * s["radius"], heading(s))
        g = amp * gaussian(pla, plo, 0.8 * s["radius"])
        c += 0.6 * amp * gaussian(la, lo, 1.2 * s["radius"])
        pr += 8.0 * g
    return np.clip(c, 0.0, 1.0), pr


def tair(t, th):
    nh = np.where(lat >= 66.0, TFFRESH - 12.0 * (lat - 66.0) / 24.0, TFFRESH + 0.5 * (66.0 - lat))
    sh = np.where(lat <= -58.0, TFFRESH - 25.0 * (-58.0 - lat) / 17.0,
                  TFFRESH + 0.5 * (lat + 58.0))
    base = np.where(lat >= 0.0, nh, sh)
    # diurnal cycle, warmest at 14 local solar time
    hours = t.hour + t.minute / 60.0
    hloc = hours + lon / 15.0
    base = base + 1.5 * np.cos(2.0 * np.pi * (hloc - 14.0) / 24.0)
    if a.seasonal:
        base = base + np.where(lat >= 0.0, TREND_NH, TREND_SH) * th / 24.0
    for s in active(th):
        la, lo, amp = storm_state(s, th)
        wla, wlo = offset(la, lo, 0.8 * s["radius"], heading(s))
        base = base + 4.0 * amp * gaussian(wla, wlo, s["radius"])
    return base


def qsat(T):
    """Saturation specific humidity (kg/kg) over ice below 0 C, over water above, 1013 hPa."""
    tc = T - TFFRESH
    e = np.where(tc < 0.0, 611.2 * np.exp(21.875 * tc / (tc + 265.5)),
                 611.2 * np.exp(17.67 * tc / (tc + 243.5)))
    return 0.622 * e / (101325.0 - 0.378 * e)


def winds(th):
    ue = np.zeros(lat.shape)
    vn = np.zeros(lat.shape)
    # Beaufort High
    u, v = vortex(77.0, -150.0, 6.0, 900e3, cyclonic=False, inflow_deg=20.0)
    ue += u
    vn += v
    # NH mid-latitude westerlies, SH westerly jet, Antarctic easterlies and offshore drift
    ue += 4.0 * np.exp(-((lat - 55.0) / 10.0) ** 2)
    ue += 10.0 * np.exp(-((lat + 52.0) / 8.0) ** 2) - 5.0 * np.exp(-((lat + 68.0) / 5.0) ** 2)
    vn += 2.0 * np.exp(-((lat + 70.0) / 4.0) ** 2)
    for s in active(th):
        la, lo, amp = storm_state(s, th)
        u, v = vortex(la, lo, amp * s["vmax"], s["radius"], cyclonic=True, inflow_deg=20.0)
        ue += u
        vn += v
    return ue, vn


def shortwave(t, cloud):
    doy = t.timetuple().tm_yday + (t.hour + t.minute / 60.0) / 24.0
    decl = 23.44 * DEG * np.sin(2.0 * np.pi * (284.0 + doy) / 365.0)
    hour_angle = ((t.hour + t.minute / 60.0) - 12.0) * 15.0 * DEG + lam
    cosz = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(hour_angle)
    return S0 * np.maximum(cosz, 0.0) * 0.75 * (1.0 - 0.6 * cloud)


def ocean():
    ue = np.zeros(lat.shape)
    vn = np.zeros(lat.shape)
    # Beaufort Gyre (anticyclonic)
    u, v = vortex(75.0, -145.0, 0.06, 400e3, cyclonic=False, inflow_deg=0.0)
    ue += u
    vn += v
    # Transpolar Drift: a 0.05 m/s jet along the 170 E - 10 W meridian, towards Fram Strait,
    # in polar stereographic coordinates
    rho = 2.0 * RE * np.tan(0.5 * (90.0 * DEG - phi))
    d = np.array([np.cos(-10.0 * DEG), np.sin(-10.0 * DEG)])
    across = rho * np.sin(lam + 10.0 * DEG)
    w = 0.05 * np.exp(-(across / 350e3) ** 2) * np.exp(-(rho / 1500e3) ** 4) * (lat > 60.0)
    east = (-np.sin(lam), np.cos(lam))
    north = (-np.cos(lam), -np.sin(lam))
    ue += w * (d[0] * east[0] + d[1] * east[1])
    vn += w * (d[0] * north[0] + d[1] * north[1])
    # ACC, Antarctic coastal current, Weddell and Ross gyres (cyclonic: clockwise in the SH)
    ue += 0.10 * np.exp(-((lat + 55.0) / 6.0) ** 2) - 0.05 * np.exp(-((lat + 68.0) / 2.5) ** 2)
    for la, lo, vm, r in ((-63.0, -30.0, 0.05, 500e3), (-70.0, -160.0, 0.04, 400e3)):
        u, v = vortex(la, lo, vm, r, cyclonic=True, inflow_deg=0.0)
        ue += u
        vn += v
    return ue, vn


# --------------------------------------------------------------------------------------------
def record(t):
    """All atmosphere fields of the record at t (float32, grid frame, masked)."""
    th = (t - t0).total_seconds() / 3600.0
    T = tair(t, th)
    ue, vn = winds(th)
    ug, vg = to_grid(ue, vn)
    # fluxes: means over [t, t + 3 h], sampled every 10 minutes (midpoints)
    fsw = np.zeros(lat.shape)
    flw = np.zeros(lat.shape)
    pr = np.zeros(lat.shape)
    ns = 18
    for k in range(ns):
        ts = t + dt.timedelta(minutes=10 * k + 5)
        ths = th + (10 * k + 5) / 60.0
        c, p_ = clouds_precip(ths)
        Ts = tair(ts, ths)
        fsw += shortwave(ts, c) / ns
        flw += (0.70 + 0.25 * c) * SIGMA * Ts ** 4 / ns
        pr += p_ / ns
    f = {"Tair": T, "Qa": 0.85 * qsat(T), "uatm": ug, "vatm": vg, "fsw": fsw, "flw": flw,
         "fprecip": pr / 86400.0}
    return {k: np.where(tmask, v, 0.0).astype(np.float32) for k, v in f.items()}


JRA = {"Tair": "airtmp", "Qa": "spchmd", "uatm": "wndewd", "vatm": "wndnwd", "fsw": "glbrad",
       "flw": "dlwsfc", "fprecip": "ttlpcp"}

os.makedirs(os.path.join(a.outdir, "tx1", "8XDAILY"), exist_ok=True) if not a.model_only else None
os.makedirs(os.path.join(a.outdir, "model"), exist_ok=True)
years = {t.year for t in times}
if len(years) != 1:
    raise SystemExit("the run must stay within one year")
year = years.pop()
ndays = 366 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 365

jpath = os.path.join(a.outdir, "tx1", "8XDAILY", f"JRA55_03hr_forcing_{year}.nc")
if a.model_only:
    jpath = os.path.join(a.outdir, "jra_unused.nc")   # in memory only (diskless), never written
jra = netCDF4.Dataset(jpath, "w", format="NETCDF4", diskless=a.model_only)
jra.createDimension("time", None)
jra.createDimension("nj", nj)
jra.createDimension("ni", ni)
jt = jra.createVariable("time", "f8", ("time",))
jt.units = f"days since {year}-01-01 00:00:00"
jvars = {}
for name, jname in JRA.items():
    jvars[name] = jra.createVariable(jname, "f4", ("time", "nj", "ni"), chunksizes=(1, nj, ni),
                                     zlib=False)
jra.description = ("Analytic forcing (ice-model M6, make_analytic_forcing.py). Winds in the "
                   "grid frame (rotate_wind = .false.). Only the records of the run are written.")

ocn_ue, ocn_vn = ocean()
uocn, vocn = to_grid(ocn_ue, ocn_vn)
uocn = np.where(tmask, uocn, 0.0).astype(np.float32)
vocn = np.where(tmask, vocn, 0.0).astype(np.float32)
sss = np.where(tmask, 34.0, 0.0).astype(np.float32)

model_files = []
first_rec = None
part, nparts = (int(x) for x in a.part.split("/"))
if nparts > 1 and not a.model_only:
    raise SystemExit("--part needs --model-only (the CICE file is written by one process)")
for irec, t in enumerate(times):
    yday = t.timetuple().tm_yday
    rec = 8 * yday - 7 + t.hour // 3          # JRA55_data, 1-based
    first_rec = first_rec or rec
    stamp = f"{t:%Y-%m-%d}-{t.hour * 3600 + t.minute * 60:05d}"
    if irec % nparts != part or (a.skip_existing and os.path.exists(
            os.path.join(a.outdir, "model", f"analytic.{stamp}.nc"))):
        model_files.append((t, f"analytic.{stamp}.nc"))
        continue
    f = record(t)
    if not a.model_only:
        for name in JRA:
            jvars[name][rec - 1] = f[name]
        jt[rec - 1] = (rec - 1) / 8.0
    mpath = os.path.join(a.outdir, "model", f"analytic.{stamp}.nc")
    with netCDF4.Dataset(mpath, "w", format="NETCDF4") as m:
        m.createDimension("time", None)
        m.createDimension("nj", nj)
        m.createDimension("ni", ni)
        tv = m.createVariable("time", "f8", ("time",))
        tv.units = f"days since {t0:%Y-%m-%d %H:%M:%S}"
        tv[0] = (t - t0).total_seconds() / 86400.0
        for name, v in list(f.items()) + [("uocn", uocn), ("vocn", vocn), ("sss", sss)]:
            var = m.createVariable(name, "f4", ("time", "nj", "ni"))
            var[0] = v
    model_files.append((t, os.path.basename(mpath)))
    print(f"{t:%Y-%m-%dT%H}Z record {rec}: Tair {f['Tair'][tmask].min():.1f}..{f['Tair'][tmask].max():.1f} K, "
          f"wind max {np.hypot(f['uatm'], f['vatm']).max():.1f} m/s, fsw max {f['fsw'].max():.0f}, "
          f"precip max {f['fprecip'].max() * 86400:.1f} mm/day", flush=True)
jra.close()
if 8 * ndays < first_rec + nrec - 1:
    raise SystemExit("records beyond the end of the year")

# CICE ocean (ocn_data_type = 'ncar'): 12 identical months, T points, grid frame
opath = os.path.join(a.outdir, "ocean_analytic.nc")
for o in ([] if a.model_only else [netCDF4.Dataset(opath, "w", format="NETCDF4")]):
    o.createDimension("time", 12)
    o.createDimension("nj", nj)
    o.createDimension("ni", ni)
    Tf = sss / (-18.48 + 0.01848 * sss)   # Icepack mushy liquidus (only read without a restart)
    fields = {"T": np.where(tmask, Tf, 0.0), "S": sss, "hblt": np.where(tmask, 20.0, 0.0),
              "U": uocn, "V": vocn, "dhdx": 0.0 * sss, "dhdy": 0.0 * sss, "qdp": 0.0 * sss}
    for name, v in fields.items():
        var = o.createVariable(name, "f4", ("time", "nj", "ni"))
        for mth in range(12):
            var[mth] = v.astype(np.float32)
    o.close()

# ForcingReaderMOM6 configuration for the model files
yml = os.path.join(a.outdir, "analytic_fields.yaml")
with open(yml, "w") as y:
    y.write(f"datapath: {os.path.abspath(os.path.join(a.outdir, 'model'))}\nfiles:\n")
    for t, f in model_files:
        y.write(f"- date: {t:%Y-%m-%dT%H:%M:%SZ}\n  file: {f}\n")
    y.write("fields:\n")
    for name in ("Tair", "Qa", "uatm", "vatm", "fsw", "flw", "fprecip", "uocn", "vocn", "sss"):
        y.write(f"  {name}: {{variable: {name}}}\n")
if not a.model_only:
    print(jpath)
    print(opath)
print(yml)
print(f"{len(STORMS)} storms")

if a.plot and part == 0:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = len(times) // 2
    f = record(times[k])
    fig, ax = plt.subplots(2, 4, figsize=(18, 8))
    for row, hemi in enumerate((lat > 45.0, lat < -45.0)):
        jj, ii = np.where(hemi)
        sl = (slice(jj.min(), jj.max() + 1), slice(ii.min(), ii.max() + 1))
        for col, (name, v) in enumerate((("Tair (K)", f["Tair"]), ("fsw (W/m2)", f["fsw"]),
                                         ("precip (mm/day)", f["fprecip"] * 86400),
                                         ("wind speed (m/s)", np.hypot(f["uatm"], f["vatm"])))):
            im = ax[row, col].pcolormesh(np.ma.masked_where(~tmask[sl], v[sl]), shading="auto")
            fig.colorbar(im, ax=ax[row, col])
            ax[row, col].set_title(f"{name} {times[k]:%m-%d %H}Z")
    fig.tight_layout()
    fig.savefig(a.plot, dpi=80)
    print(a.plot)
