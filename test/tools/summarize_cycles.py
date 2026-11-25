#!/usr/bin/env python3
"""Markdown tables from the compare_cycle.py summaries of several cycles.

Usage: summarize_cycles.py <compare1.json> [<compare2.json> ...]

Per configuration (persistence, columns, freedrift, mevp, ...), lead and hemisphere: the mean
over the cycles of the aice, hi, hs and Tsfc RMS differences with CICE, the ice-edge displacement,
and the velocity RMS difference and correlation (cycles with data only).
"""
import json
import sys
from collections import defaultdict

import numpy as np

rows = defaultdict(lambda: defaultdict(list))
for path in sys.argv[1:]:
    r = json.load(open(path))
    for lead, res in r["leads"].items():
        for cfg, x in res.items():
            for hemi in ("north", "south"):
                y = x[hemi]
                key = (cfg, lead, hemi)
                for q in ("aice", "hi", "hs", "Tsfc", "aice_slow", "hi_slow"):
                    if "rms" in y[q]:
                        rows[key][q].append(y[q]["rms"])
                        rows[key][q + "_bias"].append(y[q]["bias"])
                rows[key]["edge"].append(y["edge"]["displacement_km"])
                v = y["velocity"]
                if "rms_vector_diff" in v:
                    rows[key]["u_rms"].append(v["rms_vector_diff"])
                    rows[key]["u_corr"].append(v["corr"])
                    rows[key]["speed_model"].append(v["mean_speed_model"])
                    rows[key]["speed_cice"].append(v["mean_speed_cice"])


def m(key, q, fmt):
    x = rows[key][q]
    return format(float(np.mean(x)), fmt) if x else "–"


order = ["persistence", "columns", "freedrift", "mevp"]
cfgs = sorted({k[0] for k in rows}, key=lambda c: order.index(c) if c in order else 99)
for hemi in ("north", "south"):
    print(f"\n**{hemi.capitalize()}ern hemisphere** (mean over {len(sys.argv) - 1} cycles)\n")
    print("| config | lead | aice RMS | aice bias | hi RMS (m) | hs RMS (m) | Tsfc RMS (K) | "
          "aice RMS, slow cells | edge displ. (km) | u RMS diff (m/s) | u corr | "
          "mean speed model / CICE (m/s) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for cfg in cfgs:
        for lead in ("+6h", "+9h"):
            k = (cfg, lead, hemi)
            if k not in rows:
                continue
            speeds = (f"{m(k, 'speed_model', '.3f')} / {m(k, 'speed_cice', '.3f')}"
                      if rows[k]["speed_model"] else "–")
            print(f"| {cfg} | {lead} | {m(k, 'aice', '.4f')} | {m(k, 'aice_bias', '+.4f')} | "
                  f"{m(k, 'hi', '.4f')} | {m(k, 'hs', '.4f')} | {m(k, 'Tsfc', '.2f')} | "
                  f"{m(k, 'aice_slow', '.4f')} | {m(k, 'edge', '.1f')} | {m(k, 'u_rms', '.3f')} | "
                  f"{m(k, 'u_corr', '.2f')} | {speeds} |")
