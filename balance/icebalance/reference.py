"""The balance as a chain of steps in float64, the ground truth of the tests. Each step reads the
increment balanced by the steps before it. The thermodynamic steps (C, D, E, H3) are the
forward-mode derivatives (torch.func.jvp) of their closed nonlinear forms, so they check the
hand-written gains of physics.py independently. A, B, F2, H1, H2, H2b, H4 are linear in the
increment by construction and are written in operator form.

K(bkg, dx) -> balanced dx. Fields are dicts name -> float64 tensor [nnodes, nlevels].
"""
import torch
from torch.func import jvp

from . import names as nm
from .physics import PHYSICS as ph
from .constants import CP_ICE, HIN_MAX, HI_MIN, KICE, KSNO, RHOI, RHOS, RHOW


def _col(d, name, lev=0):
    return d[name][:, lev]


def K(bkg, dx, p, ocean=True):
    ncat, nilyr = p["ncat"], p["nilyr"]
    amin = p["a_min"]
    tf = float(ph.freezing_temperature(torch.tensor([float(p["sss_ice"])],
                                                    dtype=torch.float64))[0])
    dx = {k: v.clone() for k, v in dx.items()}
    cats = range(1, ncat + 1)
    a = {n: _col(bkg, nm.a(n)) for n in cats}
    v = {n: _col(bkg, nm.v(n)) for n in cats}
    vs = {n: _col(bkg, nm.vs(n)) for n in cats}
    h = {n: ph.thickness(v[n], a[n], amin) for n in cats}
    hs = {n: ph.thickness(vs[n], a[n], amin) for n in cats}
    pres = {n: (a[n] >= amin).to(torch.float64) for n in cats}

    athick = p["a_thick"]

    def dthick(n):
        inv = torch.where(a[n] >= athick, 1.0 / torch.clamp(a[n], min=athick),
                          torch.zeros_like(a[n]))
        da = _col(dx, nm.a(n))
        return ((_col(dx, nm.v(n)) - h[n] * da) * inv, (_col(dx, nm.vs(n)) - hs[n] * da) * inv)

    # ---- A, B (read the unbalanced increment)
    du = {n: (_col(dx, nm.a(n)).clone(), _col(dx, nm.v(n)).clone()) for n in cats}
    for n in cats:
        da, dv = du[n]
        if p["A"]:
            w = torch.clamp(a[n] / amin, 0.0, 1.0)
            hraw = torch.where(a[n] > 1e-11, v[n] / torch.clamp(a[n], min=1e-11), 0 * a[n])
            hsraw = torch.where(a[n] > 1e-11, vs[n] / torch.clamp(a[n], min=1e-11), 0 * a[n])
            dx[nm.v(n)][:, 0] += (w * hraw + (1 - w) * p["h_ref"][n - 1]) * da
            dx[nm.vs(n)][:, 0] += w * hsraw * da
        if p["B"]:
            hsmax = h[n] * (RHOW - RHOI) / RHOS
            x = torch.where(hsmax > 0, hs[n] / torch.clamp(hsmax, min=1e-11), 0 * hsmax)
            phi = torch.clamp((x - p["f_flood"]) / (1 - p["f_flood"]), 0, 1) * pres[n]
            dx[nm.vs(n)][:, 0] += (RHOW - RHOI) / RHOS * phi * dv

    # ---- F1: pack closure (ridging) of the net area increment
    if p.get("F1", False):
        ca, cv, cvs = ph.ridging([a[n] for n in cats], [v[n] for n in cats], [vs[n] for n in cats],
                                 HIN_MAX, amin, p["f1_a0_ref"], p["f1_w_max"], p["mu_rdg"],
                                 p["astar"], p["maxraft"], p["fsnowrdg"])
        dA = sum(_col(dx, nm.a(n)) for n in cats).clone()
        for n in cats:
            dx[nm.a(n)][:, 0] += ca[n - 1] * dA
            dx[nm.v(n)][:, 0] += cv[n - 1] * dA
            dx[nm.vs(n)][:, 0] += cvs[n - 1] * dA

    # ---- F2: boundary fluxes from the thickness changes
    if p["F2"]:
        gbar, clo, chi, hsT = ph.itd_boundaries([a[n] for n in cats], [v[n] for n in cats],
                                                [vs[n] for n in cats], HIN_MAX, amin)
        gbar = ph.itd_limit(gbar, clo, chi, [a[n] for n in cats], [v[n] for n in cats], HIN_MAX,
                            amin, athick, p["f2_lam_max"], p["f2_into_empty"])
        dh = {n: dthick(n)[0] for n in cats}
        upd = {n: [0.0, 0.0, 0.0] for n in cats}
        for b in range(1, ncat):
            T = gbar[b - 1] * (clo[b - 1] * dh[b] + chi[b - 1] * dh[b + 1])
            for n, sgn in ((b, -1.0), (b + 1, 1.0)):
                upd[n][0] = upd[n][0] + sgn * T
                upd[n][1] = upd[n][1] + sgn * HIN_MAX[b] * T
                upd[n][2] = upd[n][2] + sgn * hsT[b - 1] * T
        for n in cats:
            dx[nm.a(n)][:, 0] += upd[n][0]
            dx[nm.v(n)][:, 0] += upd[n][1]
            dx[nm.vs(n)][:, 0] += upd[n][2]

    # ---- C: closed-form surface energy balance with a linearised atmospheric flux
    if p["C"]:
        for n in cats:
            Tsb = _col(bkg, nm.ts(n))
            beta = ph.surface_beta(Tsb, p["beta_turb"])
            rmin = p["h_r_min"] / KICE

            Rb = h[n] / KICE + hs[n] / KSNO
            Rbf = torch.clamp(Rb, min=rmin)

            def ts_of(hh, hss):
                # thermal resistance floored at the background (thin ice keeps a finite gain)
                R = Rbf + (hh / KICE + hss / KSNO - Rb)
                F0 = -(tf - Tsb) / Rbf
                return (F0 + beta * Tsb + tf / R) / (beta + 1.0 / R)

            dhn, dhsn = dthick(n)
            _, dts = jvp(ts_of, (h[n], hs[n]), (dhn, dhsn))
            gate = ((Tsb < p["ts_gate"]) & (h[n] >= HI_MIN)).to(torch.float64) * pres[n]
            dx[nm.ts(n)][:, 0] += gate * dts

    # ---- D (snow), D and E (layers), H2b
    for n in cats:
        Tsb = _col(bkg, nm.ts(n))
        dhn, dhsn = dthick(n)
        dts = _col(dx, nm.ts(n))
        gate = ((Tsb < p["ts_gate"]) & (h[n] >= HI_MIN)).to(torch.float64) * pres[n]
        rmin = p["h_r_min"] / KICE

        Rb = h[n] / KICE + hs[n] / KSNO
        Rbf = torch.clamp(Rb, min=rmin)

        def rho_of(hh, hss):
            R = Rbf + (hh / KICE + hss / KSNO - Rb)
            return (hss / KSNO) / R

        if p["D"]:
            def tsm(T, hh, hss):
                return T + 0.5 * (tf - T) * rho_of(hh, hss)
            _, dtsm = jvp(tsm, (Tsb, h[n], hs[n]), (dts, dhn, dhsn))
            sgate = gate * (hs[n] >= p["hs_min"]).to(torch.float64)
            dx[nm.qs(n)][:, 0] += RHOS * CP_ICE * sgate * dtsm
        for k in range(1, nilyr + 1):
            x = (k - 0.5) / nilyr
            qb, sb = bkg[nm.q(n)][:, k - 1], bkg[nm.s(n)][:, k - 1]
            Tk = ph.temperature_mush(qb, sb)

            def tk_of(T, hh, hss):
                tsi = T + (tf - T) * rho_of(hh, hss)
                return (1 - x) * tsi + x * tf

            dq = torch.zeros_like(qb)
            if p["D"]:
                _, dT = jvp(tk_of, (Tsb, h[n], hs[n]), (dts, dhn, dhsn))
                _, dqT = jvp(lambda T: ph.enthalpy_mush(T, sb), (Tk,), (dT * gate,))
                dq = dq + dqT
            if p["E"]:
                dS = dx[nm.s(n)][:, k - 1]
                _, dqS = jvp(lambda S: ph.enthalpy_mush(Tk, S), (sb,), (dS * pres[n],))
                dq = dq + dqS
            dx[nm.q(n)][:, k - 1] += dq
    if ocean and p["H2b"]:
        for n in cats:
            dS = dx[nm.s(n)].sum(1)
            dx[nm.SSS][:, 0] += -(RHOI / RHOW) * v[n] / nilyr * dS / p["h_mix"] * pres[n]

    # ---- ocean surface: H1, H2, H4 (read the balanced ice), then H3
    if ocean:
        sst, sss = _col(bkg, nm.SST), _col(bkg, nm.SSS)
        d = sst - ph.freezing_temperature(sss)
        A = sum(a[n] for n in cats)
        dA = sum(_col(dx, nm.a(n)) for n in cats)
        dV = sum(_col(dx, nm.v(n)) for n in cats)
        dVS = sum(_col(dx, nm.vs(n)) for n in cats)
        dsst = torch.zeros_like(sst)
        dsss = torch.zeros_like(sss)
        if p["H1"]:
            # SST -> Tf as the cover fills; below sst_freeze_tol H3 holds SST on Tf instead. The
            # denominator floor h1_da_ref keeps an area increment of that size from cooling past Tf
            gate = ((d > p["sst_freeze_tol"]) & (d < p["dt_miz"]) & (A < p["a_full"])).to(torch.float64)
            gain = torch.clamp(-d / torch.clamp(1 - A, min=p["h1_da_ref"]), min=-p["h1_gain_max"],
                               max=0)
            dsst = dsst + gate * gain * dA
        if p["H2"]:
            # the mixed layer's salinity after freezing dV of ice of salinity s_ice_ref
            def s_ml(V):
                return ((RHOW * p["h_mix"] * sss - RHOI * V * p["s_ice_ref"])
                        / (RHOW * p["h_mix"] - RHOI * V))
            _, ds = jvp(s_ml, (torch.zeros_like(sss),), (dV,))
            dsss = dsss + (d < p["dt_miz"]).to(torch.float64) * ds
        dx[nm.SST][:, 0] += dsst
        dx[nm.SSS][:, 0] += dsss
        if p["H4"] and nm.SSH in dx:
            dx[nm.SSH][:, 0] += -(RHOI * dV + RHOS * dVS) / RHOW
        if p["H3"]:
            gate = ((A >= p["a_pack"]) & (d < p["sst_freeze_tol"])).to(torch.float64)
            _, dtf = jvp(ph.freezing_temperature, (sss,), (_col(dx, nm.SSS),))
            dx[nm.SST][:, 0] += gate * dtf
    return dx
