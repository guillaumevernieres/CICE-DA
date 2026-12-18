#!/usr/bin/env python3
"""Sea-ice concentration innovations of the cycled DA, outer loop by outer loop, against cp07.

Usage: plot_innovations.py <expdir> <cp07 comroot> [--out <dir>] [--hemis north south]
           [--bin-hours 2]

For every cycle <expdir>/<YYYYMMDDHH>/var/out/*<hemi>*.nc, the innovation of evaluation k is
y - hofx<k>: k = 0 is O-B (the background), k = 1 .. nouter-1 the outer-loop trajectories, the
last (the final evaluation, from the analysis) O-A. cp07 (gdas.<day>/<HH>/analysis/ocean/diags/
icec_amsr2_<hemi>.nc of the same cycle): its ombg and oman. Both are computed at the same obs:
those that passed both experiments' final QC (EffectiveQC == 0; the obs files are the same, matched
by location and time). The table also gives cp07 at all the obs it used.

Writes in <out> (default <expdir>/figures):
  innovations_timeseries.png  rms and mean of the innovations, and the number of obs, in time
                              bins of --bin-hours within each 6-h window [c-3h, c+3h] (by obs
                              time, plotted at the bin centres), one column per hemisphere, one
                              line per evaluation, cp07's O-B and O-A in black
  innovations_hist.png        their distributions over all cycles (log counts)
and prints the table.
"""
import argparse
import datetime as dt
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import netCDF4  # noqa: E402
import numpy as np  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("expdir")
p.add_argument("comroot")
p.add_argument("--out")
p.add_argument("--hemis", nargs="+", default=["north", "south"])
p.add_argument("--bin-hours", type=float, default=2.0, help="time bins within the window")
a = p.parse_args()
out = a.out or os.path.join(a.expdir, "figures")
os.makedirs(out, exist_ok=True)
V = "seaIceFraction"


def read(path, groups, qc):
    """(location keys, QC mask, y - hofx of each group at every location)."""
    with netCDF4.Dataset(path) as f:
        keys = np.rec.fromarrays([np.round(f["MetaData/latitude"][:].astype(float), 4),
                                  np.round(f["MetaData/longitude"][:].astype(float) % 360, 4),
                                  f["MetaData/dateTime"][:].astype(np.int64)])
        ok = f[f"{qc}/{V}"][:].filled(-1) == 0
        y = f[f"ObsValue/{V}"][:].filled(np.nan)
        res = []
        for g in groups:
            if g.startswith("hofx"):
                d = y - f[f"{g}/{V}"][:].filled(np.nan)
            else:  # ombg, oman
                d = f[f"{g}/{V}"][:].filled(np.nan)
            res.append(d)
    return keys, ok, res


cycles = sorted(c for c in os.listdir(a.expdir)
                if re.fullmatch(r"\d{10}", c) and glob.glob(os.path.join(a.expdir, c, "var",
                                                                         "out", "*.nc")))
if not cycles:
    raise SystemExit(f"no cycle with var/out/*.nc in {a.expdir}")
ours, cp07, cp07all = {}, {}, {}  # (hemi, cycle) -> list of innovation arrays
otime = {}  # (hemi, cycle) -> obs times (s since 1970) of ours and cp07
nev = 0
for c in cycles:
    for h in a.hemis:
        fs = glob.glob(os.path.join(a.expdir, c, "var", "out", f"*{h}*.nc"))
        if fs:
            with netCDF4.Dataset(fs[0]) as f:
                k = max(int(g[4:]) for g in f.groups if re.fullmatch(r"hofx\d+", g))
            nev = max(nev, k + 1)
            ko, oko, do = read(fs[0], [f"hofx{i}" for i in range(k + 1)], f"EffectiveQC{k}")
        cp = os.path.join(a.comroot, f"gdas.{c[:8]}", c[8:], "analysis", "ocean", "diags",
                          f"icec_amsr2_{h}.nc")
        if os.path.exists(cp):
            kc, okc, dc = read(cp, ["ombg", "oman"], "EffectiveQC1")
            cp07all[h, c] = [d[okc & np.isfinite(d)] for d in dc]
        if not fs:
            continue
        common = oko & np.all([np.isfinite(d) for d in do], axis=0)
        if os.path.exists(cp):
            # cp07's QC at our obs, matched by location and time
            pos = {kk: i for i, kk in enumerate(kc.tolist())}
            idx = np.array([pos.get(kk, -1) for kk in ko.tolist()])
            has = idx >= 0
            okm = np.zeros_like(common)
            okm[has] = okc[idx[has]] & np.all([np.isfinite(d[idx[has]]) for d in dc], axis=0)
            common &= okm
            cp07[h, c] = [d[idx[common]] for d in dc]
        ours[h, c] = [d[common] for d in do]
        otime[h, c] = ko.f2[common]

rms = lambda x: float(np.sqrt(np.mean(x ** 2))) if x.size else np.nan
mean = lambda x: float(np.mean(x)) if x.size else np.nan
labels = ["O-B" if i == 0 else ("O-A (final)" if i == nev - 1 else f"outer loop {i}")
          for i in range(nev)]
colors = plt.cm.turbo(np.linspace(0.1, 0.9, nev))
times = [dt.datetime.strptime(c, "%Y%m%d%H") for c in cycles]

# --- table ---
for h in a.hemis:
    print(f"{h}: cycle, n, rms ({', '.join(labels)}) | cp07 at the same obs: rms (O-B, O-A) "
          "| cp07 at all its obs: n, rms (O-B, O-A)")
    for c in cycles:
        o = ours.get((h, c))
        s = (f"  {c}  n {o[0].size:6d}  " + " ".join(f"{rms(x):.4f}" for x in o)) if o else \
            f"  {c}  (none)"
        q = cp07.get((h, c))
        if q:
            s += f" | {rms(q[0]):.4f} {rms(q[1]):.4f}"
        q = cp07all.get((h, c))
        if q:
            s += f" | n {q[0].size:6d}  {rms(q[0]):.4f} {rms(q[1]):.4f}"
        print(s)

# --- time series, in time bins of each window ---
epoch = dt.datetime(1970, 1, 1)
nb = int(round(6.0 / a.bin_hours))
bw = dt.timedelta(hours=a.bin_hours)
centres, edges = [], []  # one per (cycle, bin), in time order
for c, t in zip(cycles, times):
    w0 = t - dt.timedelta(hours=3)
    for b in range(nb):
        lo = w0 + b * bw
        centres.append(lo + bw / 2)
        edges.append((c, (lo - epoch).total_seconds(), (lo + bw - epoch).total_seconds(),
                      b == nb - 1))


def binned(src, h, i, stat):
    v = []
    for c, lo, hi, last in edges:
        if (h, c) not in src or i >= len(src[h, c]):
            v.append(np.nan)
            continue
        tt = otime[h, c]
        sel = (tt >= lo) & ((tt < hi) | (last & (tt == hi)))  # the window end in the last bin
        v.append(stat(src[h, c][i][sel]))
    return v


count = lambda x: float(x.size) if x.size else np.nan
fig, ax = plt.subplots(3, len(a.hemis), figsize=(6.5 * len(a.hemis), 9), sharex=True,
                       squeeze=False, gridspec_kw={"height_ratios": [3, 3, 1.5]})
for j, h in enumerate(a.hemis):
    for r, (stat, name) in enumerate([(rms, "rms"), (mean, "mean")]):
        x = ax[r, j]
        for i in range(nev):
            x.plot(centres, binned(ours, h, i, stat), "o-", color=colors[i], label=labels[i])
        for i, (ls, lab) in enumerate([("--", "cp07 O-B"), (":", "cp07 O-A")]):
            x.plot(centres, binned(cp07, h, i, stat), "s" + ls, color="k", mfc="none",
                   label=lab)
        if r == 1:
            x.axhline(0.0, color="0.6", lw=0.8)
        x.set_ylabel(f"{name} of y - H(x)")
    ax[2, j].bar(centres, binned(ours, h, 0, count), width=bw * 0.8, color="0.6")
    ax[2, j].set_ylabel("n obs")
    for r in range(3):
        for c, t in zip(cycles, times):  # window boundaries
            ax[r, j].axvline(t - dt.timedelta(hours=3), color="0.8", lw=0.8, zorder=0)
        ax[r, j].grid(alpha=0.3)
    ax[0, j].set_title(f"AMSR2 sea-ice concentration, {h}")
    ax[2, j].set_xlim(times[0] - dt.timedelta(hours=3.5), times[-1] + dt.timedelta(hours=3.5))
    ax[2, j].xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=10))
    ax[2, j].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %HZ"))
    for t in ax[2, j].get_xticklabels():
        t.set_rotation(30)
ax[0, -1].legend(fontsize=8, loc="best")
fig.suptitle(f"{os.path.basename(os.path.normpath(a.expdir))}: innovations per outer loop vs cp07 "
             f"at the same obs, {a.bin_hours:g}-h bins ({cycles[0]}-{cycles[-1]}, "
             f"{len(cycles)} cycles)")
fig.tight_layout()
fig.savefig(os.path.join(out, "innovations_timeseries.png"), dpi=130)

# --- distributions ---
fig, ax = plt.subplots(1, len(a.hemis), figsize=(6.5 * len(a.hemis), 4.5), squeeze=False)
bins = np.linspace(-0.5, 0.5, 51)
for j, h in enumerate(a.hemis):
    x = ax[0, j]
    for i in range(nev):
        d = [ours[h, c][i] for c in cycles if (h, c) in ours and i < len(ours[h, c])]
        if d:
            d = np.concatenate(d)
            x.hist(d, bins, histtype="step", color=colors[i],
                   label=f"{labels[i]} (rms {rms(d):.3f})")
    for i, (ls, lab) in enumerate([("--", "cp07 O-B"), (":", "cp07 O-A")]):
        d = [cp07[h, c][i] for c in cycles if (h, c) in cp07]
        if d:
            d = np.concatenate(d)
            x.hist(d, bins, histtype="step", color="k", ls=ls, label=f"{lab} (rms {rms(d):.3f})")
    x.set_yscale("log")
    x.set_xlabel("y - H(x)")
    x.set_title(f"AMSR2 sea-ice concentration, {h}")
    x.legend(fontsize=8)
    x.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(out, "innovations_hist.png"), dpi=130)
print("figures in", out)
