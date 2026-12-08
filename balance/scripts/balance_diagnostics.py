#!/usr/bin/env python
"""Diagnostics of the physical balance K on a real background, through the exported TorchScript
emulators as SABER uses them (saber_mimic). The central block is ID, so B = K S S K^T is
column-local and everything below is exact (no sampling):

 1. implied correlations of B (category and ice-ocean pairs), against K = I (no correlation);
 2. single-observation responses at every node at once, B H^T / (H B H^T + R), for a
    concentration, a lidar and a Ku-radar freeboard, an SST and an SSS observation;
 3. K applied to the outer-1 increment of the Icepack-TL 4D-Var (its a, v, vs);
 4. the repair need of bkg + increment (bound violations, no repair applied);
 5. the smallest singular value of K per column.

Writes <out>/diagnostics.nc (2-D maps) and <out>/summary.json.
"""
import argparse
import json
import os
import sys
import time

import netCDF4
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from icebalance import blocks as bl  # noqa: E402
from icebalance import names as nm  # noqa: E402
from icebalance import ncio  # noqa: E402
from icebalance.constants import HIN_MAX, HI_MIN, RHOI, RHOS, RHOW  # noqa: E402
from icebalance.physics import PHYSICS as ph  # noqa: E402
from icebalance.saber_mimic import TorchBalanceMimic  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--bkg", required=True, help="CICE restart of the background")
ap.add_argument("--mom", required=True, help="MOM6 restart of the background")
ap.add_argument("--hgrid", required=True)
ap.add_argument("--topog", required=True)
ap.add_argument("--stddev", required=True, help="restart-format standard deviations")
ap.add_argument("--increment", required=True, help="restart-format increment (a, v, vs used)")
ap.add_argument("--emulators", required=True, help="dir of exported .ts + yaml")
ap.add_argument("--config", default=None)
ap.add_argument("--sigma-sst", type=float, default=0.5)
ap.add_argument("--sigma-sss", type=float, default=0.1)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
t0 = time.time()


def log(*x):
    print(f"[{time.time() - t0:7.1f}s]", *x, flush=True)


p = bl.load_params(a.config)
ncat, nilyr = p["ncat"], p["nilyr"]
cats = range(1, ncat + 1)

# ---------------------------------------------------------------- background, nodes
grid = ncio.Grid(a.hgrid, a.topog)
bkg = ncio.read_cice(a.bkg, grid, ncat, nilyr)
bkg.update(ncio.read_mom6_surface(a.mom, grid))
A0 = sum(bkg[nm.a(n)][:, 0] for n in cats)
d0 = bkg[nm.SST][:, 0] - ph.freezing_temperature(bkg[nm.SSS][:, 0])
keep = ((A0 > 0) | (d0 < 2.0)).numpy()
grid.subset(keep)
bkg = {k: v[torch.from_numpy(keep)] for k, v in bkg.items()}
log(f"{grid.nnodes} nodes (ice, or water within 2 K of freezing, |lat| >= 40)")

sig = ncio.read_cice(a.stddev, grid, ncat, nilyr)
sig[nm.SST] = torch.full((grid.nnodes, 1), a.sigma_sst, dtype=torch.float64)
sig[nm.SSS] = torch.full((grid.nnodes, 1), a.sigma_sss, dtype=torch.float64)
sig[nm.SSH] = torch.zeros(grid.nnodes, 1, dtype=torch.float64)

# ---------------------------------------------------------------- operators
blocks = bl.layout(p, ocean=True)
for b in blocks:
    for e in b.emulators:
        e.path = os.path.join(a.emulators, f"{b.name}__{e.tag}.ts")
K = TorchBalanceMimic(blocks, bkg, use_files=True)
log(f"{len(blocks)} blocks, {sum(len(b.emulators) for b in blocks)} emulators loaded")

controls = [(k, lv) for k in bkg for lv in range(bkg[k].shape[1]) if k != nm.SSH]
zeros = lambda: {k: torch.zeros_like(v) for k, v in bkg.items()}  # noqa: E731

A = sum(bkg[nm.a(n)][:, 0] for n in cats)
V = sum(bkg[nm.v(n)][:, 0] for n in cats)
VS = sum(bkg[nm.vs(n)][:, 0] for n in cats)
hbar = torch.where(A > 0.01, V / torch.clamp(A, min=0.01), torch.zeros_like(A))
hsbar = torch.where(A > 0.01, VS / torch.clamp(A, min=0.01), torch.zeros_like(A))
lat = grid.nodes(grid.lat)
pack = (A > 0.15).numpy()
south = lat < 0

maps = {}


def put(name, x, units="", long=""):
    maps[name] = (grid.map(np.asarray(x, float)), units, long)


# ---------------------------------------------------------------- 1. implied correlations
# B = K S^2 K^T, with S diagonal: probe every control l with sigma_l e_l
pairs = [(nm.a(n), nm.v(n)) for n in cats] + [(nm.v(n), nm.vs(n)) for n in cats] \
    + [(nm.v(n), nm.ts(n)) for n in cats] + [(nm.ts(n), (nm.q(n), 0)) for n in cats] \
    + [(nm.a(n), nm.ts(n)) for n in cats]
agg = {"aice": lambda d: sum(d[nm.a(n)][:, 0] for n in cats),
       "vice": lambda d: sum(d[nm.v(n)][:, 0] for n in cats),
       "vsno": lambda d: sum(d[nm.vs(n)][:, 0] for n in cats),
       "sst": lambda d: d[nm.SST][:, 0], "sss": lambda d: d[nm.SSS][:, 0]}
agg_pairs = [("aice", "vice"), ("aice", "sst"), ("vice", "sss"), ("aice", "sss"),
             ("vice", "vsno")]


def field(d, f):
    return d[f[0]][:, f[1]] if isinstance(f, tuple) else d[f][:, 0]


keys = sorted({f if isinstance(f, str) else f for pr in pairs for f in pr}, key=str)
var = {str(f): torch.zeros(grid.nnodes, dtype=torch.float64) for f in keys}
cov = {pr: torch.zeros(grid.nnodes, dtype=torch.float64) for pr in pairs}
avar = {k: torch.zeros(grid.nnodes, dtype=torch.float64) for k in agg}
acov = {pr: torch.zeros(grid.nnodes, dtype=torch.float64) for pr in agg_pairs}
# K per node on a subset, for the singular values
kmask = (A > 0.01)
kidx = torch.nonzero(kmask).squeeze(1)
outs = [(k, lv) for k, lv in controls]
Kcols = torch.zeros(kidx.numel(), len(outs), len(controls), dtype=torch.float32)
for j, (k, lv) in enumerate(controls):
    e = zeros()
    e[k][:, lv] = 1.0
    ke = K.multiply(e)
    Kcols[:, :, j] = torch.stack([ke[o][kidx, ol] for o, ol in outs], dim=1).to(torch.float32)
    s = sig[k][:, lv]
    for f in keys:
        var[str(f)] += (s * field(ke, f)) ** 2
    for pr in pairs:
        cov[pr] += s * s * field(ke, pr[0]) * field(ke, pr[1])
    av = {n_: fn(ke) for n_, fn in agg.items()}
    for n_ in agg:
        avar[n_] += (s * av[n_]) ** 2
    for pr in acov:
        acov[pr] += s * s * av[pr[0]] * av[pr[1]]
log("implied covariances done")


def corr(c, v1, v2):
    den = torch.sqrt(v1 * v2)
    return torch.where(den > 0, c / torch.clamp(den, min=1e-300), torch.full_like(c, float("nan")))


summary = {"nodes": grid.nnodes, "params": {k: v for k, v in p.items()}}
summary["correlation_median_pack"] = {}
for pr in pairs:
    c = corr(cov[pr], var[str(pr[0])], var[str(pr[1])])
    lab = f"corr({pr[0] if isinstance(pr[0], str) else pr[0][0] + '[1]'}, " \
          f"{pr[1] if isinstance(pr[1], str) else pr[1][0] + '[1]'})"
    put(lab, c, "", lab)
    ok = pack & np.isfinite(c.numpy())
    summary["correlation_median_pack"][lab] = {
        h: float(np.median(c.numpy()[ok & m])) if (ok & m).any() else None
        for h, m in (("north", ~south), ("south", south))}
for pr in agg_pairs:
    c = corr(acov[pr], avar[pr[0]], avar[pr[1]])
    put(f"corr({pr[0]}, {pr[1]})", c)
    ok = np.isfinite(c.numpy()) & (np.abs(c.numpy()) > 0)
    summary["correlation_median_pack"][f"corr({pr[0]}, {pr[1]})"] = {
        h: float(np.median(c.numpy()[ok & m])) if (ok & m).any() else None
        for h, m in (("north", ~south), ("south", south))}

# ---------------------------------------------------------------- 5. singular values of K
# in control-space units: S^-1 K S (S = sigma, 1 where sigma = 0), so that the enthalpies
# (J/m3) and areas are comparable; and det K (1 for the triangular steps, F2 is not)
sc = torch.stack([torch.where(sig[k][kidx, lv] > 0, sig[k][kidx, lv],
                              torch.ones_like(sig[k][kidx, lv])) for k, lv in controls], dim=1)
smin = torch.full((grid.nnodes,), float("nan"), dtype=torch.float64)
kdet = torch.full((grid.nnodes,), float("nan"), dtype=torch.float64)
for i0 in range(0, kidx.numel(), 4096):
    Kc = Kcols[i0:i0 + 4096].to(torch.float64)
    s_ = sc[i0:i0 + 4096]
    Kn = Kc * s_[:, None, :] / s_[:, :, None]
    smin[kidx[i0:i0 + 4096]] = torch.linalg.svdvals(Kn)[:, -1]
    kdet[kidx[i0:i0 + 4096]] = torch.linalg.det(Kc)
put("K_smallest_singular_value", smin)
put("K_determinant", kdet)
summary["K_smallest_singular_value"] = {"min": float(np.nanmin(smin.numpy())),
                                        "p01": float(np.nanpercentile(smin.numpy(), 1)),
                                        "median": float(np.nanmedian(smin.numpy()))}
summary["K_determinant"] = {"min": float(np.nanmin(kdet.numpy())),
                            "p01": float(np.nanpercentile(kdet.numpy(), 1)),
                            "median": float(np.nanmedian(kdet.numpy())),
                            "max": float(np.nanmax(kdet.numpy()))}
del Kcols
log("singular values done")


# ---------------------------------------------------------------- 2. single-obs responses
def H_adj(kind):
    u = zeros()
    if kind == "concentration":
        for n in cats:
            u[nm.a(n)][:, 0] = 1.0
    elif kind.startswith("freeboard"):
        alpha = (RHOW - RHOI) / RHOW
        beta = (RHOW - RHOS) / RHOW if kind == "freeboard_lidar" else -RHOS / RHOW
        g = (A >= 0.15).to(torch.float64) / torch.clamp(A, min=0.15)
        for n in cats:
            u[nm.v(n)][:, 0] = alpha * g
            u[nm.vs(n)][:, 0] = beta * g
            u[nm.a(n)][:, 0] = -(alpha * hbar + beta * hsbar) * g
    elif kind == "sst":
        u[nm.SST][:, 0] = 1.0
    elif kind == "sss":
        u[nm.SSS][:, 0] = 1.0
    return u


def Happly(kind, d):
    u = H_adj(kind)
    return sum((u[k] * d[k]).sum(1) for k in u)


R = {"concentration": 0.1 ** 2, "freeboard_lidar": 0.05 ** 2, "freeboard_ku": 0.05 ** 2,
     "sst": 0.3 ** 2, "sss": 0.2 ** 2}


def response(kind, balanced):
    u = H_adj(kind)
    w = K.multiply_ad(u) if balanced else u
    w = {k: sig[k] ** 2 * w[k] for k in w}
    z = K.multiply(w) if balanced else w
    hbh = Happly(kind, z)
    gain = 1.0 / (hbh + R[kind])
    return {k: z[k] * gain[:, None] for k in z}, hbh


def aggregates(d):
    dA = sum(d[nm.a(n)][:, 0] for n in cats)
    dV = sum(d[nm.v(n)][:, 0] for n in cats)
    dVS = sum(d[nm.vs(n)][:, 0] for n in cats)
    ok = A > 0.15
    inv = torch.where(ok, 1 / torch.clamp(A, min=0.15), torch.full_like(A, float("nan")))
    dts = sum(bkg[nm.a(n)][:, 0] * d[nm.ts(n)][:, 0] for n in cats) * inv
    vq = sum(bkg[nm.v(n)][:, 0] for n in cats)
    dq = sum(bkg[nm.v(n)][:, 0] * d[nm.q(n)].mean(1) for n in cats) / torch.clamp(vq, min=1e-6)
    dq = torch.where(vq > 1e-3, dq, torch.full_like(dq, float("nan")))
    return {"daice": dA, "dhi": (dV - hbar * dA) * inv, "dhs": (dVS - hsbar * dA) * inv,
            "dvice": dV, "dtsfc": dts, "dqice_MJm3": dq / 1e6,
            "dsst": d[nm.SST][:, 0], "dsss": d[nm.SSS][:, 0]}


summary["single_obs"] = {}
responses = {}
for kind in R:
    for balanced in (False, True):
        resp, hbh = response(kind, balanced)
        tag = f"{kind}_{'K' if balanced else 'I'}"
        responses[tag] = resp
        ag = aggregates(resp)
        for k, v in ag.items():
            put(f"resp_{tag}_{k}", v)
        sel = (pack if kind != "sst" and kind != "sss" else np.ones_like(pack))
        summary["single_obs"][tag] = {
            k: {h: float(np.nanmedian(v.numpy()[sel & m])) if (sel & m).any() else None
                for h, m in (("north", ~south), ("south", south))} for k, v in ag.items()}
log("single-obs responses done")


# ---------------------------------------------------------------- 3, 4. outer-1 increment, repair
inc = ncio.read_cice(a.increment, grid, ncat, nilyr)
dx_u = zeros()
for n in cats:
    for f in (nm.a(n), nm.v(n), nm.vs(n)):
        dx_u[f] = inc[f].clone()
dx_b = K.multiply(dx_u)
for tag, d in (("unbalanced", dx_u), ("balanced", dx_b)):
    for k, v in aggregates(d).items():
        put(f"outer1_{tag}_{k}", v)


def slope(d):
    dA = sum(d[nm.a(n)][:, 0] for n in cats).numpy()
    dV = sum(d[nm.v(n)][:, 0] for n in cats).numpy()
    x = hbar.numpy() * dA
    out = {}
    for h, m in (("north", ~south), ("south", south)):
        s = pack & m & (np.abs(dA) > 1e-3)
        out[h] = float(np.sum(x[s] * dV[s]) / np.sum(x[s] * x[s])) if s.any() else None
    return out


summary["outer1_dv_vs_hda_slope"] = {"unbalanced": slope(dx_u), "balanced": slope(dx_b)}


def itd_mix(d):
    """sum_n h_n da_n / (hbar sum da): the slope a thickness-preserving balance gives exactly"""
    dA = sum(d[nm.a(n)][:, 0] for n in cats).numpy()
    num = sum(ph.thickness(bkg[nm.v(n)][:, 0], bkg[nm.a(n)][:, 0], p["a_min"]) * d[nm.a(n)][:, 0]
              for n in cats).numpy()
    x = hbar.numpy() * dA
    out = {}
    for h, m in (("north", ~south), ("south", south)):
        s = pack & m & (np.abs(dA) > 1e-3)
        out[h] = float(np.sum(x[s] * num[s]) / np.sum(x[s] * x[s])) if s.any() else None
    return out


summary["outer1_dv_vs_hda_slope"]["thickness-preserving expectation"] = itd_mix(dx_u)


def repair_need(d):
    """Bound violations of bkg + d, counted (categories or nodes) and as ice area (km2)."""
    cell = torch.tensor(grid.nodes(grid.area), dtype=torch.float64) / 1e6
    x = {k: bkg[k] + d[k] for k in bkg}
    out = {}

    def add(name, cond, weight=None):
        cond = cond.to(torch.float64)
        w = cell if weight is None else cell * weight
        out[name] = {"count": int(cond.sum()), "area_km2": float((cond * w).sum())}

    for f, lab in ((nm.a, "a"), (nm.v, "v"), (nm.vs, "vs")):
        neg = sum((x[f(n)][:, 0] < -1e-12).to(torch.float64) for n in cats)
        add(f"negative {lab} (nodes)", neg > 0)
        for n in cats:
            m = x[f(n)][:, 0] < -1e-12
            out.setdefault(f"negative {lab} per category", {})[n] = {
                "count": int(m.sum()),
                "of which empty in the background": int((m & (bkg[nm.a(n)][:, 0] < p["a_min"])).sum())}
    At = sum(x[nm.a(n)][:, 0] for n in cats)
    add("aice > 1", At > 1 + 1e-9, torch.clamp(At - 1, min=0))
    out_b = torch.zeros(grid.nnodes, dtype=torch.float64)
    thin = torch.zeros(grid.nnodes, dtype=torch.float64)
    moved = torch.zeros(grid.nnodes, dtype=torch.float64)
    qmelt = torch.zeros(grid.nnodes, dtype=torch.float64)
    warm = torch.zeros(grid.nnodes, dtype=torch.float64)
    for n in cats:
        an, vn = x[nm.a(n)][:, 0], x[nm.v(n)][:, 0]
        has = an > p["a_min"]
        h = torch.where(has, vn / torch.clamp(an, min=p["a_min"]), torch.zeros_like(an))
        lo, hi = HIN_MAX[n - 1], (HIN_MAX[n] if n < ncat else 1e9)
        o = has & ((h < lo) | (h > hi))
        out_b += o.to(torch.float64)
        moved += torch.where(o, an, torch.zeros_like(an))
        thin += (has & (h < HI_MIN)).to(torch.float64)
        qm = ph.melting_enthalpy(x[nm.s(n)])
        qmelt += (has[:, None] & (x[nm.q(n)] > qm)).any(1).to(torch.float64)
        warm += (has & (x[nm.ts(n)][:, 0] > 0)).to(torch.float64)
    add("thickness outside its category (categories)", out_b > 0, moved)
    add("h < hi_min (categories)", thin > 0)
    add("q > q_melt (categories)", qmelt > 0)
    add("Tsfc > 0 (categories)", warm > 0)
    tf = ph.freezing_temperature(x[nm.SSS][:, 0])
    add("SST < Tf(SSS) - 0.01 (supercooled)", x[nm.SST][:, 0] < tf - 0.01)
    add("SST > Tf + 1 K under ice (aice > 0.15)", (x[nm.SST][:, 0] > tf + 1.0) & (At > 0.15))
    out["rebin area moved (km2)"] = float((moved * cell).sum())
    return out


summary["repair_need"] = {"outer1 increment, unbalanced": repair_need(dx_u),
                          "outer1 increment, balanced": repair_need(dx_b)}
for kind, inn in (("concentration", 0.1), ("concentration", -0.1), ("freeboard_lidar", 0.05),
                  ("freeboard_ku", 0.05)):
    for bal in ("I", "K"):
        r = responses[f"{kind}_{bal}"]
        summary["repair_need"][f"{kind} innovation {inn:+g}, K={bal}"] = repair_need(
            {k: inn * v for k, v in r.items()})
log("outer-1 and repair need done")

# ---------------------------------------------------------------- write
with netCDF4.Dataset(os.path.join(a.out, "diagnostics.nc"), "w") as f:
    f.createDimension("y", grid.shape[0])
    f.createDimension("x", grid.shape[1])
    for name, (x, units, long) in maps.items():
        v = f.createVariable(name.replace("(", "_").replace(")", "").replace(", ", "__")
                             .replace("[", "_").replace("]", ""), "f4", ("y", "x"), zlib=True,
                             fill_value=np.float32(np.nan))
        v[:] = x.astype(np.float32)
        v.long_name = long or name
        v.units = units
with open(os.path.join(a.out, "summary.json"), "w") as f:
    json.dump(summary, f, indent=1, default=str)
log("written", a.out)
