#!/usr/bin/env python3
"""Figures of an ice_representer.x run: g = M' e, the adjoint sensitivity of one final value.

Usage: plot_representer.py <run dir> <figdir> [--ni 1440 --nj 1080] [--half 10]

The run directory holds fields.txt, nodes.<task>.i8, x0/xend/g/mg.<task>.f8 and impulse.json.
g is the gradient of the impulse's final value with respect to the initial state, in the
model's variables. The temperature and salinity parts are shown in (T, S) coordinates, with
Icepack's mushy relation q(T, S) at the initial state:
    dJ/dT|S = dJ/dq dq/dT,   dJ/dS|T = dJ/ds + dJ/dq dq/dS.
To put unlike variables on one scale, the bar charts show |g| times a typical perturbation of
each variable (provisional amplitudes: 10% of a, v, vs; 0.5 K for
Tsfc, layer T and snow T; 0.5 ppt for S): the change of the final value that a typical
perturbation of that initial variable makes through the TL. This is a common unit, not a B.

  maps.png      g times a typical perturbation around the impulse cell (+-half cells), per
                variable (rows: area, ice volume, snow volume, Tsfc, all-layer T, all-layer S) and
                category (columns); below 1e-8 of the largest value: blank
  budget.png    |g| x typical perturbation, per variable and category: at the impulse cell and
                summed over the other cells
  profiles.png  dJ/dT and dJ/dS per layer and category at the impulse cell
  trajectory.png  the impulse cell's category areas and volumes at the start and the end
  ic_state.png  the initial state around the impulse cell: total and category-1 area, thickness,
                snow depth, layer-mean T
  ic_column.png the impulse cell's initial column: category areas and thicknesses, T and S
                profiles
  ic_increment.png  the raw increment at t0 (g, B = I) of category 1 in each variable's units,
                and M g (its image at the end)
"""
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mushy import RHOS, CP_ICE, enthalpy_mush, temperature_mush  # noqa: E402

AMP = {"a_rel": 0.10, "v_rel": 0.10, "vs_rel": 0.10, "T": 0.5, "S": 0.5}


def read(d, ni, nj):
    fields = [(l.split()[0], int(l.split()[1])) for l in open(os.path.join(d, "fields.txt"))]
    ntask = len(glob.glob(os.path.join(d, "nodes.*.i8")))
    nodes = [np.fromfile(os.path.join(d, f"nodes.{r}.i8"), np.int64) for r in range(ntask)]
    g = np.concatenate(nodes) - 1
    jj, ii = g // ni, g % ni
    nlev = sum(n for _, n in fields)
    out = {}
    for name in ("x0", "xend", "g", "mg"):
        parts = [np.fromfile(os.path.join(d, f"{name}.{r}.f8"), np.float64).reshape(nlev, len(nodes[r]))
                 for r in range(ntask)]
        x = np.concatenate(parts, axis=1)
        dd, l0 = {}, 0
        for f, n in fields:
            dd[f] = x[l0:l0 + n]
            l0 += n
        out[name] = dd
    return out, ii, jj


def grid(v, ii, jj, ni, nj):
    a = np.full((nj, ni), np.nan)
    a[jj, ii] = v
    return a


def compare(runs, figdir):
    """compare.png: the budget totals over the categories, per variable, at the impulse cell and
    elsewhere, for several runs (impulses and fit variants)"""
    B = {lab: json.load(open(os.path.join(fd, "budget.json"))) for lab, fd in runs}
    names = [n for n in next(iter(B.values())) if isinstance(next(iter(B.values()))[n], dict)]
    cmap = plt.get_cmap("turbo")
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.5), constrained_layout=True)
    w = 0.8 / len(B)
    for ax, where in zip(axs, ("cell", "others")):
        for r, (lab, b) in enumerate(B.items()):
            y = [sum(c[where] for c in b[n].values()) for n in names]
            ax.bar(np.arange(len(names)) + (r - (len(B) - 1) / 2) * w, y, w,
                   color=cmap(0.1 + 0.8 * r / max(len(B) - 1, 1)), label=lab)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names)
        ax.set_yscale("symlog", linthresh=1e-6)
        ax.grid(axis="y", alpha=0.3)
        ax.set_title("at the impulse cell" if where == "cell" else "summed over all other cells")
    axs[0].set_ylabel("|g| × typical perturbation, all categories")
    axs[0].legend(fontsize=8)
    fig.suptitle("Change of the final thin-ice area from a typical initial perturbation of each "
                 "variable: impulse cells and fits compared")
    fig.savefig(os.path.join(figdir, "compare.png"), dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("figdir")
    ap.add_argument("--ni", type=int, default=1440)
    ap.add_argument("--nj", type=int, default=1080)
    ap.add_argument("--half", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.figdir, exist_ok=True)
    if not os.path.exists(os.path.join(a.run, "impulse.json")):
        # a run with several impulses and fits: one figure set per subdirectory, and a comparison
        subs = sorted(d for d in os.listdir(a.run)
                      if os.path.exists(os.path.join(a.run, d, "impulse.json")))
        runs = []
        for d in subs:
            sys.argv = [sys.argv[0], os.path.join(a.run, d), os.path.join(a.figdir, d),
                        "--ni", str(a.ni), "--nj", str(a.nj), "--half", str(a.half)]
            main()
            runs.append((d, os.path.join(a.figdir, d)))
        compare(runs, a.figdir)
        return
    imp = json.load(open(os.path.join(a.run, "impulse.json")))
    D, ii, jj = read(a.run, a.ni, a.nj)
    x0, g = D["x0"], D["g"]
    ncat = x0["aicen"].shape[0]
    nl = x0["qice"].shape[0] // ncat
    ci, cj = int(imp["i"]), int(imp["j"])
    cell = np.flatnonzero((ii == ci) & (jj == cj))[0]

    # (T, S) coordinates: dJ/dT = gq qT, dJ/dS = gs + gq qS, at the initial state
    q, s = x0["qice"].reshape(ncat, nl, -1), x0["sice"].reshape(ncat, nl, -1)
    with np.errstate(all="ignore"):
        T = temperature_mush(q, s)
        qT = (enthalpy_mush(T + 1e-3, s) - enthalpy_mush(T - 1e-3, s)) / 2e-3
        hs = np.minimum(1e-3, 0.5 * s)
        qS = np.where(hs > 0, (enthalpy_mush(T, s + hs) - enthalpy_mush(T, s - hs)) / (2 * np.maximum(hs, 1e-30)), 0.0)
    gq, gs = g["qice"].reshape(ncat, nl, -1), g["sice"].reshape(ncat, nl, -1)
    has = (x0["aicen"] > 0)[:, None, :] & np.isfinite(qT)
    dT = np.where(has, gq * qT, 0.0)          # dJ/dT per layer
    dS = np.where(has, gs + gq * qS, 0.0)     # dJ/dS per layer
    # snow: dJ/dTsno = dJ/dqsno rhos cp_ice
    dTs = g["qsno"] * RHOS * CP_ICE

    # every row: the change of the final value from a typical perturbation of the variable
    # (10% of a, v, vs; +0.5 K of Tsfc; +0.5 K and +0.5 ppt over all layers), signed
    a0_, v0_, vs0_ = x0["aicen"], x0["vicen"], x0["vsnon"]
    rows = [("aicen", g["aicen"] * AMP["a_rel"] * a0_, "10% of a"),
            ("vicen", g["vicen"] * AMP["v_rel"] * v0_, "10% of v"),
            ("vsnon", g["vsnon"] * AMP["vs_rel"] * vs0_, "10% of vs"),
            ("Tsfcn", g["Tsfcn"] * AMP["T"], "+0.5 K Tsfc"),
            ("T", dT.sum(1) * AMP["T"], "+0.5 K, all layers"),
            ("S", dS.sum(1) * AMP["S"], "+0.5 ppt, all layers")]
    h = a.half
    js = slice(max(cj - h, 0), min(cj + h + 1, a.nj))
    iw = np.arange(ci - h, ci + h + 1) % a.ni
    fig, axs = plt.subplots(len(rows), ncat, figsize=(3.0 * ncat, 2.7 * len(rows)),
                            constrained_layout=True, squeeze=False)
    gmax = max(np.nanmax(np.abs(v)) for _, v, _ in rows)
    for r, (name, v, lab) in enumerate(rows):
        panels = [grid(v[k], ii, jj, a.ni, a.nj)[js][:, iw] for k in range(ncat)]
        # negligible: below 1e-8 of the largest change in the figure
        panels = [np.where(np.abs(p) < 1e-8 * gmax, 0.0, p) for p in panels]
        vmax = max(np.nanmax(np.abs(p)) for p in panels)
        vmax = vmax if vmax > 0 else gmax
        for k in range(ncat):
            ax = axs[r, k]
            im = ax.imshow(panels[k], origin="lower", cmap="seismic", vmin=-vmax, vmax=vmax,
                           extent=(-h - 0.5, h + 0.5, js.start - cj - 0.5, js.stop - cj - 0.5))
            ax.plot(0, 0, marker="s", ms=7, mfc="none", mec="k", mew=1.2)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"category {k + 1}", fontsize=10)
            if k == 0:
                ax.set_ylabel(lab, fontsize=10)
        fig.colorbar(im, ax=axs[r, :], shrink=0.85, pad=0.01)
    fig.suptitle(f"Change of the final {imp['variable']} of category {imp['category']} at the marked "
                 f"cell ({imp['lat']:.2f}N, {imp['lon']:.2f}E) after {imp['steps']} h, from a typical "
                 f"initial perturbation of each variable (rows), g = M'e times the perturbation; ±{h} "
                 f"cells (i, j); fit: {imp.get('fit', 'default')}", fontsize=10)
    fig.savefig(os.path.join(a.figdir, "maps.png"), dpi=100)
    plt.close(fig)

    # budget: |g| x typical perturbation
    a0, v0, vs0 = x0["aicen"], x0["vicen"], x0["vsnon"]
    contrib = {
        "area": np.abs(g["aicen"]) * AMP["a_rel"] * a0,
        "ice volume": np.abs(g["vicen"]) * AMP["v_rel"] * v0,
        "snow volume": np.abs(g["vsnon"]) * AMP["vs_rel"] * vs0,
        "Tsfc": np.abs(g["Tsfcn"]) * AMP["T"] * (a0 > 0),
        "layer T": np.abs(dT).sum(1) * AMP["T"],
        "layer S": np.abs(dS).sum(1) * AMP["S"],
        "snow T": np.abs(dTs).reshape(ncat, -1, dTs.shape[-1]).sum(1) * AMP["T"],
    }
    names = list(contrib)
    others = np.ones(len(ii), bool)
    others[cell] = False
    cmap = plt.get_cmap("turbo")
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.3), constrained_layout=True)
    for ax, (title, sel) in zip(axs, (("at the impulse cell", np.eye(1, len(ii), cell, dtype=bool)[0]),
                                      ("summed over all other cells", others))):
        w = 0.8 / ncat
        for k in range(ncat):
            y = [contrib[n][k][sel].sum() for n in names]
            ax.bar(np.arange(len(names)) + (k - (ncat - 1) / 2) * w, y, w,
                   color=cmap(0.1 + 0.8 * k / max(ncat - 1, 1)), label=f"category {k + 1}")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names)
        ax.set_yscale("symlog", linthresh=1e-5)
        ax.grid(axis="y", alpha=0.3)
        ax.set_title(title)
    axs[0].set_ylabel("|g| × typical perturbation\n(change of the final value)")
    axs[0].legend(fontsize=8)
    fig.suptitle("How multivariate: the change of the final thin-ice area that a typical initial"
                 " perturbation of each variable makes (provisional amplitudes; not a B)")
    fig.savefig(os.path.join(a.figdir, "budget.png"), dpi=100)
    plt.close(fig)

    # vertical profiles at the impulse cell
    z = np.arange(nl)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True, sharey=True)
    for k in range(ncat):
        if a0[k, cell] <= 0:
            continue
        col = cmap(0.1 + 0.8 * k / max(ncat - 1, 1))
        axs[0].plot(dT[k, :, cell], z, "-o", color=col, ms=4, label=f"category {k + 1}")
        axs[1].plot(dS[k, :, cell], z, "-o", color=col, ms=4)
    for ax, t in zip(axs, ("∂J/∂T per layer (1/K)", "∂J/∂S per layer (1/ppt)")):
        ax.axvline(0, color="k", lw=0.6)
        ax.set_title(t)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("layer (0 = top)")
    axs[0].invert_yaxis()
    axs[0].legend(fontsize=8)
    fig.suptitle("Vertical structure of g at the impulse cell")
    fig.savefig(os.path.join(a.figdir, "profiles.png"), dpi=100)
    plt.close(fig)

    # the impulse cell's trajectory
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    k = np.arange(1, ncat + 1)
    for ax, f, t in ((axs[0], "aicen", "category area"), (axs[1], "vicen", "category ice volume (m)")):
        ax.bar(k - 0.2, D["x0"][f][:, cell], 0.4, color="#457b9d", label="start")
        ax.bar(k + 0.2, D["xend"][f][:, cell], 0.4, color="#e76f51", label="end")
        ax.set_xticks(k)
        ax.set_xlabel("category")
        ax.set_title(t)
        ax.grid(axis="y", alpha=0.3)
    axs[0].legend()
    fig.suptitle("The impulse cell's trajectory")
    fig.savefig(os.path.join(a.figdir, "trajectory.png"), dpi=100)
    plt.close(fig)

    # the initial conditions: the state at t0 around the impulse cell, and the raw increment
    # g = M'e at t0 in each variable's own units (B = I), category by category
    tot0 = x0["aicen"].sum(0)
    with np.errstate(all="ignore"):
        h1 = np.where(x0["aicen"][0] > 1e-6, x0["vicen"][0] / x0["aicen"][0], np.nan)
        hs1 = np.where(x0["aicen"][0] > 1e-6, x0["vsnon"][0] / x0["aicen"][0], np.nan)
    Tm = np.where(x0["aicen"] > 0, T.mean(1), np.nan)      # layer-mean T per category
    st_rows = [(tot0, "total area", "turbo", None), (x0["aicen"][0], "category-1 area", "turbo", None),
               (h1, "category-1 thickness (m)", "turbo", None), (hs1, "category-1 snow depth (m)", "turbo", None),
               (Tm[0], "category-1 layer-mean T (°C)", "turbo", None)]
    fig, axs = plt.subplots(1, len(st_rows), figsize=(3.3 * len(st_rows), 3.3), constrained_layout=True)
    for ax, (v, lab, cm, _) in zip(axs, st_rows):
        p = grid(v, ii, jj, a.ni, a.nj)[js][:, iw]
        im = ax.imshow(p, origin="lower", cmap=cm,
                       extent=(-h - 0.5, h + 0.5, js.start - cj - 0.5, js.stop - cj - 0.5))
        ax.plot(0, 0, marker="s", ms=7, mfc="none", mec="k", mew=1.2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(lab, fontsize=9)
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(f"Initial state (t0) around the impulse cell ({imp['lat']:.2f}N, {imp['lon']:.2f}E), ±{h} cells")
    fig.savefig(os.path.join(a.figdir, "ic_state.png"), dpi=100)
    plt.close(fig)

    # the cell's initial column: category areas and thicknesses, T and S profiles
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    kk = np.arange(1, ncat + 1)
    with np.errstate(all="ignore"):
        hk = np.where(x0["aicen"][:, cell] > 0, x0["vicen"][:, cell] / x0["aicen"][:, cell], 0)
    axs[0].bar(kk, x0["aicen"][:, cell], color="#457b9d")
    ax2 = axs[0].twinx()
    ax2.plot(kk, hk, "o-", color="#e76f51")
    axs[0].set_xlabel("category")
    axs[0].set_ylabel("area (bars)")
    ax2.set_ylabel("thickness, m (line)")
    for k in range(ncat):
        if x0["aicen"][k, cell] <= 1e-3:
            continue
        col = cmap(0.1 + 0.8 * k / max(ncat - 1, 1))
        axs[1].plot(T[k, :, cell], z, "-o", ms=3, color=col, label=f"category {k + 1}")
        axs[2].plot(s[k, :, cell], z, "-o", ms=3, color=col)
    for ax, t in ((axs[1], "layer T (°C)"), (axs[2], "layer S (ppt)")):
        ax.invert_yaxis()
        ax.grid(alpha=0.3)
        ax.set_title(t)
    axs[1].set_ylabel("layer (0 = top)")
    axs[1].legend(fontsize=7)
    axs[0].set_title("categories (t0)")
    fig.suptitle("The impulse cell's initial column")
    fig.savefig(os.path.join(a.figdir, "ic_column.png"), dpi=100)
    plt.close(fig)

    # the raw increment at t0, category 1 (all other categories are zero), and its image at t_end
    raw = [(g["aicen"][0], "δa (per unit impulse)"), (g["vicen"][0], "δv (1/m)"),
           (g["vsnon"][0], "δvs (1/m)"), (g["Tsfcn"][0], "δTsfc (1/K)"),
           (dT[0].mean(0), "layer-mean ∂J/∂T (1/K)"), (dS[0].mean(0), "layer-mean ∂J/∂S (1/ppt)"),
           (D["mg"]["aicen"][0], "M g: δa at t_end")]
    fig, axs = plt.subplots(1, len(raw), figsize=(3.1 * len(raw), 3.3), constrained_layout=True)
    for ax, (v, lab) in zip(axs, raw):
        p = grid(v, ii, jj, a.ni, a.nj)[js][:, iw]
        vmax = np.nanmax(np.abs(p))
        p = np.where(np.abs(p) < 1e-8 * max(vmax, 1e-300), 0.0, p)
        vmax = vmax if vmax > 0 else 1.0
        im = ax.imshow(p, origin="lower", cmap="seismic", vmin=-vmax, vmax=vmax,
                       extent=(-h - 0.5, h + 0.5, js.start - cj - 0.5, js.stop - cj - 0.5))
        ax.plot(0, 0, marker="s", ms=7, mfc="none", mec="k", mew=1.2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(lab, fontsize=9)
        fig.colorbar(im, ax=ax, shrink=0.8, format="%.1e")
    fig.suptitle("The increment at the initial time, g = M'e (B = I), category 1, in each variable's own"
                 " units; last panel: its image at the end of the window")
    fig.savefig(os.path.join(a.figdir, "ic_increment.png"), dpi=100)
    plt.close(fig)

    # numbers for the report
    summary = {n: {f"cat{k + 1}": {"cell": float(contrib[n][k][cell]),
                                   "others": float(contrib[n][k][others].sum())}
                   for k in range(ncat)} for n in names}
    spread = np.abs(g["aicen"]).sum(0)
    summary["cells with |dJ/da| > 1% of the impulse cell's"] = int((spread > 0.01 * spread[cell]).sum())
    json.dump(summary, open(os.path.join(a.figdir, "budget.json"), "w"), indent=1)
    print("figures in", a.figdir)


if __name__ == "__main__":
    main()
