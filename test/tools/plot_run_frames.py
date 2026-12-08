#!/usr/bin/env python3
"""Frames of a long run as it goes: ice concentration, ice volume and snow depth, polar maps.

Usage: plot_run_frames.py <grid history file> <outdir> <initial restart> <restart glob>
                          [--watch <slurm job id>] [--label <title>]

One frame per restart (the initial condition first), Arctic and Antarctic, 3 rows:
  aice                     ice concentration (turbo, 0-1)
  sum(vicen)               ice volume per unit area, m (turbo, 0-4)
  sum(vsnon) / aice        snow depth on the ice, m (turbo, 0-0.5; where aice > 0.01)
Magenta line: aice = 0.15 of the initial condition. Frames are <outdir>/frame_<YYYY-MM-DD-sssss>.png
and <outdir>/run.gif. With --watch, polls every 2 minutes for new restarts until the job leaves
the queue; frames already made are skipped.
"""
import argparse
import glob
import os
import re
import subprocess
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import netCDF4
import numpy as np
from scipy.spatial import cKDTree

p = argparse.ArgumentParser()
p.add_argument("gridfile")
p.add_argument("outdir")
p.add_argument("initial")
p.add_argument("pattern")
p.add_argument("--watch")
p.add_argument("--label", default="")
a = p.parse_args()
os.makedirs(a.outdir, exist_ok=True)

with netCDF4.Dataset(a.gridfile) as d:
    lat = d["TLAT"][:].astype(float).filled(0.0)
    lon = d["TLON"][:].astype(float).filled(0.0)
    tmask = d["tmask"][:].astype(float).filled(0.0) > 0.5

NPIX = 400
HEMI = {"N": (60.0, "Arctic"), "S": (-55.0, "Antarctic")}
xyz = lambda la, lo: np.stack([np.cos(np.radians(la)) * np.cos(np.radians(lo)),
                               np.cos(np.radians(la)) * np.sin(np.radians(lo)),
                               np.sin(np.radians(la))], -1)
pick = {}
for h, (edge, _) in HEMI.items():
    sgn = 1 if h == "N" else -1
    sel = np.flatnonzero(((sgn * lat) > abs(edge) - 3).ravel())
    tree = cKDTree(xyz(lat.ravel()[sel], lon.ravel()[sel]))
    R = 2 * np.tan(np.radians(90 - abs(edge)) / 2)
    g = np.linspace(-R, R, NPIX)
    X, Y = np.meshgrid(g, g)
    plat = sgn * (90 - np.degrees(2 * np.arctan(np.hypot(X, Y) / 2)))
    plon = np.degrees(np.arctan2(sgn * Y, X))
    dist, idx = tree.query(xyz(plat, plon).reshape(-1, 3))
    ok = (dist < np.radians(0.35)) & (np.hypot(X, Y).ravel() <= R)
    pick[h] = (sel[idx], ok)


def raster(field, h):
    cells, ok = pick[h]
    img = np.full(ok.size, np.nan)
    img[ok] = field.ravel()[cells[ok]]
    return img.reshape(NPIX, NPIX)


def fields(path):
    with netCDF4.Dataset(path) as d:
        ai = np.asarray(d["aicen"][:], float).sum(0)
        vi = np.asarray(d["vicen"][:], float).sum(0)
        vs = np.asarray(d["vsnon"][:], float).sum(0)
    hs = np.where(ai > 0.01, vs / np.maximum(ai, 1e-12), np.nan)
    return ai, vi, hs


cm = plt.get_cmap("turbo").copy()
cm.set_bad((0, 0, 0, 0))
land = mcolors.ListedColormap(["#8a8a80"])
landimg = {h: raster(np.where(tmask, np.nan, 1.0), h) for h in HEMI}
a0 = fields(a.initial)[0]
edge0 = {h: raster(np.where(tmask, a0, np.nan), h) for h in HEMI}
ROWS = [("ice concentration", 0, 1, 0), ("ice volume (m)", 0, 4, 1), ("snow depth (m)", 0, 0.5, 2)]


def frame(path, stamp):
    out = os.path.join(a.outdir, f"frame_{stamp}.png")
    if os.path.exists(out):
        return False
    f = fields(path)
    fig, ax = plt.subplots(3, 2, figsize=(9.5, 13.5))
    fig.subplots_adjust(left=0.02, right=0.84, bottom=0.02, top=0.93, wspace=0.04, hspace=0.08)
    for r, (name, lo, hi, k) in enumerate(ROWS):
        for c, h in enumerate(HEMI):
            x = ax[r, c]
            x.imshow(landimg[h], origin="lower", cmap=land, interpolation="nearest")
            show = np.where(tmask & (f[0] > 0), f[k], np.nan)
            im = x.imshow(raster(show, h), origin="lower", cmap=cm, vmin=lo, vmax=hi,
                          interpolation="nearest")
            x.contour(edge0[h], levels=[0.15], colors="magenta", linewidths=0.8)
            x.set_xticks([])
            x.set_yticks([])
            if r == 0:
                x.set_title(HEMI[h][1], fontsize=12)
        pos = ax[r, 1].get_position()
        cax = fig.add_axes([0.86, pos.y0 + 0.01, 0.018, pos.height - 0.02])
        fig.colorbar(im, cax=cax, label=name)
    fig.suptitle(f"{a.label}  {stamp}\n(magenta: aice = 0.15 at the start)", fontsize=12)
    fig.savefig(out, dpi=90)
    plt.close(fig)
    print(out, flush=True)
    return True


def stamp_of(path):
    m = re.search(r"(\d{4}-\d{2}-\d{2}-\d{5})\.nc$", path)
    return m.group(1) if m else None


def gif():
    frames = sorted(glob.glob(os.path.join(a.outdir, "frame_*.png")))
    if len(frames) > 1:
        from PIL import Image
        imgs = [Image.open(f).convert("RGB") for f in frames]
        imgs[0].save(os.path.join(a.outdir, "run.gif"), save_all=True, append_images=imgs[1:],
                     duration=500, loop=0)


def running():
    if not a.watch:
        return False
    q = subprocess.run(["squeue", "-h", "-j", a.watch], capture_output=True, text=True)
    return bool(q.stdout.strip())


frame(a.initial, "0-initial")
while True:
    alive = running()
    new = False
    for path in sorted(glob.glob(a.pattern)):
        s = stamp_of(path)
        # a restart is complete once the next one exists or the job has ended
        if s and (not alive or path != sorted(glob.glob(a.pattern))[-1]):
            new |= frame(path, s)
    if new:
        gif()
    if not alive:
        break
    time.sleep(120)
gif()
print("plot_run_frames.py: done", flush=True)
