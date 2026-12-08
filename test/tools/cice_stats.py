"""Statistics of CICE restarts on the 1/4-degree grid, shared by compare_cycle.py (against the
CICE history) and compare_forecast.py (restart against restart)."""
import netCDF4
import numpy as np


def restart(path):
    """Ice area, ice and snow volume per cell area, mean Tsfc and U-point velocity of a restart."""
    with netCDF4.Dataset(path) as d:
        a = d["aicen"][:].astype(np.float64)
        ts = d["Tsfcn"][:].astype(np.float64)
        r = {"aice": a.sum(0), "hi": d["vicen"][:].sum(0), "hs": d["vsnon"][:].sum(0),
             "uvel": d["uvel"][:].astype(np.float64), "vvel": d["vvel"][:].astype(np.float64),
             "iceumask": d["iceumask"][:].astype(np.float64)}
        with np.errstate(invalid="ignore", divide="ignore"):
            r["Tsfc"] = np.where(r["aice"] > 0, (a * ts).sum(0) / r["aice"], np.nan)
    return r


def stats(m, h, sel):
    """Bias and RMS of m - h over sel."""
    d = m[sel] - h[sel]
    d = d[np.isfinite(d)]
    if d.size == 0:
        return {"n": 0}
    return {"n": int(d.size), "bias": float(d.mean()), "rms": float(np.sqrt((d * d).mean()))}


def grid(path):
    """Latitude, cell areas and masks from a CICE history file on the grid."""
    with netCDF4.Dataset(path) as d:
        return {"lat": d["TLAT"][:].astype(np.float64).filled(0.0),
                "tarea": d["tarea"][:].astype(np.float64).filled(0.0),
                "tmask": d["tmask"][:].astype(np.float64).filled(0.0) > 0.5,
                "umask": d["umask"][:].astype(np.float64).filled(0.0) > 0.5}


def edge(a, b, g, region):
    """Integrated ice-edge error (km^2) between two aice fields at 0.15, and the mean
    displacement IIEE / length of b's edge (km)."""
    ea, eb = a > 0.15, b > 0.15
    ok = region & g["tmask"]
    iiee = float(g["tarea"][ok & (ea ^ eb)].sum()) / 1e6
    e = np.zeros_like(eb)
    e[:, :-1] |= eb[:, :-1] ^ eb[:, 1:]
    e[:-1, :] |= eb[:-1, :] ^ eb[1:, :]
    length = float(np.sqrt(g["tarea"][ok & e]).sum()) / 1e3
    return {"iiee_km2": iiee, "edge_km": length,
            "displacement_km": iiee / length if length > 0 else float("nan")}


def velocity(m, r, g, region):
    """Velocity of m against r on the U points where both solve the momentum equation."""
    sel = region & g["umask"] & (m["iceumask"] > 0.5) & (r["iceumask"] > 0.5)
    if sel.sum() < 2:
        return {"n": int(sel.sum())}
    um, vm, ur, vr = m["uvel"][sel], m["vvel"][sel], r["uvel"][sel], r["vvel"][sel]
    return {"n": int(sel.sum()),
            "rms_vector_diff": float(np.sqrt(((um - ur) ** 2 + (vm - vr) ** 2).mean())),
            "corr": float(np.corrcoef(np.concatenate([um, vm]), np.concatenate([ur, vr]))[0, 1]),
            "mean_speed_model": float(np.hypot(um, vm).mean()),
            "mean_speed_ref": float(np.hypot(ur, vr).mean())}


def totals(m, g, region):
    """Ice area, extent (aice > 0.15) in 1e6 km^2 and ice and snow volume in km^3."""
    ok = region & g["tmask"]
    ta = g["tarea"][ok]
    return {"area": float((m["aice"][ok] * ta).sum()) / 1e12,
            "extent": float(ta[m["aice"][ok] > 0.15].sum()) / 1e12,
            "ice_volume": float((m["hi"][ok] * ta).sum()) / 1e9,
            "snow_volume": float((m["hs"][ok] * ta).sum()) / 1e9}
