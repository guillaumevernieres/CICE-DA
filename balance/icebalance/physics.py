"""Background-dependent gains of the balance, as methods of a TorchScript-compatible module
(TorchScript does not close over global constants, so Icepack's constants are attributes).
The inputs are float64 tensors of shape [nnodes]. Each method is the linearisation of a
closed-form physical relation; reference.py differentiates the closed forms independently
(autograd) for the tests.
"""
from typing import List, Tuple

import math
import torch
import torch.nn as nn

from . import constants as cst

CONSTANTS = ['AZ1P', 'AZ2P', 'BZ1P', 'BZ2P', 'AZ1', 'AZ2', 'BZ1', 'BZ2', 'CP_ICE', 'CP_OCN', 'EMISSIVITY', 'KICE', 'KSNO', 'LFRESH', 'PUNY', 'RHOI', 'RHOS', 'RHOW', 'SB', 'STEFAN', 'TB', 'TFFRESH']


class IcePhysics(nn.Module):
    AZ1P: float
    AZ2P: float
    BZ1P: float
    BZ2P: float
    AZ1: float
    AZ2: float
    BZ1: float
    BZ2: float
    CP_ICE: float
    CP_OCN: float
    EMISSIVITY: float
    KICE: float
    KSNO: float
    LFRESH: float
    PUNY: float
    RHOI: float
    RHOS: float
    RHOW: float
    SB: float
    STEFAN: float
    TB: float
    TFFRESH: float
    FLOOD_RATIO: float

    def __init__(self):
        super().__init__()
        for c in CONSTANTS:
            setattr(self, c, float(getattr(cst, c)))
        self.FLOOD_RATIO = (cst.RHOW - cst.RHOI) / cst.RHOS

    # ---------------------------------------------------------------- mushy thermodynamics
    def liquidus_brine_salinity(self, T: torch.Tensor) -> torch.Tensor:
        hi = T > self.TB
        s = torch.where(hi, (T + self.BZ1 / self.AZ1) / (T / 1000.0 + (1.0 + self.BZ1P) / self.AZ1),
                        (T + self.BZ2 / self.AZ2) / (T / 1000.0 + (1.0 + self.BZ2P) / self.AZ2))
        return torch.where(T <= 0.0, s, torch.zeros_like(s))


    def freezing_temperature(self, S: torch.Tensor) -> torch.Tensor:
        """Icepack's mushy liquidus temperature of brine (tfrz_option 'mushy'), S < self.SB."""
        s = torch.clamp(S, 0.0, self.SB)
        return s / (self.AZ1 * (1.0 - s / 1000.0))


    def dtf_ds(self, S: torch.Tensor) -> torch.Tensor:
        s = torch.clamp(S, 0.0, self.SB)
        return 1.0 / (self.AZ1 * (1.0 - s / 1000.0) ** 2)


    def enthalpy_mush(self, T: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        sbr = self.liquidus_brine_salinity(T)
        phi = S / torch.maximum(sbr, S)
        phi = torch.where(torch.isfinite(phi), phi, torch.ones_like(phi))
        return (phi * (self.CP_OCN * self.RHOW - self.CP_ICE * self.RHOI) * T + self.RHOI * self.CP_ICE * T
                - (1.0 - phi) * self.RHOI * self.LFRESH)


    def melting_enthalpy(self, S: torch.Tensor) -> torch.Tensor:
        F1, G1, H1 = (-1000.0 * self.CP_OCN * self.RHOW) / self.AZ1, -1000.0, (-self.BZ1 * self.CP_OCN * self.RHOW) / self.AZ1
        F2, G2, H2 = (-1000.0 * self.CP_OCN * self.RHOW) / self.AZ2, -1000.0, (-self.BZ2 * self.CP_OCN * self.RHOW) / self.AZ2
        return torch.where(S < self.SB, F1 * S / (G1 + S) + H1, F2 * S / (G2 + S) + H2)


    def temperature_mush(self, q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        dc = self.RHOW * self.CP_OCN - self.RHOI * self.CP_ICE
        AS1, AC1 = self.AZ1P * dc, self.RHOI * self.CP_ICE * self.AZ1
        BS1, BQ1 = (1.0 + self.BZ1P) * dc + self.RHOI * self.LFRESH * self.AZ1P, -self.AZ1
        BC1 = self.RHOI * self.CP_ICE * self.BZ1 - self.RHOI * self.LFRESH * self.AZ1
        CS1, CQ1, CC1 = self.RHOI * self.LFRESH * (1.0 + self.BZ1P), -self.BZ1, -self.RHOI * self.LFRESH * self.BZ1
        AS2, AC2 = self.AZ2P * dc, self.RHOI * self.CP_ICE * self.AZ2
        BS2, BQ2 = (1.0 + self.BZ2P) * dc + self.RHOI * self.LFRESH * self.AZ2P, -self.AZ2
        BC2 = self.RHOI * self.CP_ICE * self.BZ2 - self.RHOI * self.LFRESH * self.AZ2
        CS2, CQ2, CC2 = self.RHOI * self.LFRESH * (1.0 + self.BZ2P), -self.BZ2, -self.RHOI * self.LFRESH * self.BZ2
        D = (((1.0 + self.AZ1P * self.TB + self.BZ1P) / (self.AZ1 * self.TB + self.BZ1))
             * ((self.CP_OCN * self.RHOW - self.CP_ICE * self.RHOI) * self.TB + self.LFRESH * self.RHOI))
        E = self.CP_ICE * self.RHOI * self.TB - self.LFRESH * self.RHOI
        melt = q > self.melting_enthalpy(s)
        high = q > D * s + E
        A = torch.where(high, AS1 * s + AC1, AS2 * s + AC2)
        B = torch.where(high, BS1 * s + BQ1 * q + BC1, BS2 * s + BQ2 * q + BC2)
        C = torch.where(high, CS1 * s + CQ1 * q + CC1, CS2 * s + CQ2 * q + CC2)
        T = (-B + torch.sqrt(torch.clamp(B * B - 4.0 * A * C, min=self.PUNY))) / (2.0 * A)
        return torch.where(melt, q / (self.CP_OCN * self.RHOW), T)


    def dq_dT(self, T: torch.Tensor, S: torch.Tensor, eps: float = 1.0e-3) -> torch.Tensor:
        return (self.enthalpy_mush(T + eps, S) - self.enthalpy_mush(T - eps, S)) / (2.0 * eps)


    def dq_dS(self, T: torch.Tensor, S: torch.Tensor, eps: float = 1.0e-3) -> torch.Tensor:
        lo = torch.clamp(S - eps, min=0.0)
        hi = S + eps
        return (self.enthalpy_mush(T, hi) - self.enthalpy_mush(T, lo)) / (hi - lo)


    # ---------------------------------------------------------------- thickness and gates
    def present(self, a: torch.Tensor, a_min: float) -> torch.Tensor:
        return (a >= a_min).to(a.dtype)


    def thickness(self, v: torch.Tensor, a: torch.Tensor, a_min: float) -> torch.Tensor:
        """v / a where the category has area, 0 elsewhere."""
        return torch.where(a >= a_min, v / torch.clamp(a, min=a_min), torch.zeros_like(a))


    def area_thickness(self, v: torch.Tensor, a: torch.Tensor, a_min: float,
                       h_ref: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """A: thickness and snow weight given to an area increment. Above a_min the category's own
        thickness; below it the blend w h + (1 - w) h_ref, w = a / a_min, so that area added to an
        empty category comes with h_ref of ice and no snow."""
        w = torch.clamp(a / a_min, 0.0, 1.0)
        h = v / torch.clamp(a, min=self.PUNY)
        h = torch.where(a > self.PUNY, h, torch.zeros_like(h))
        return w * h + (1.0 - w) * h_ref, w


    def flood_weight(self, a: torch.Tensor, v: torch.Tensor, vs: torch.Tensor, a_min: float,
                     f_flood: float) -> torch.Tensor:
        """B: 0 below f_flood hs_max, 1 at the flooding limit hs_max = h (rhow - rhoi) / rhos."""
        h = self.thickness(v, a, a_min)
        hs = self.thickness(vs, a, a_min)
        hsmax = h * (self.RHOW - self.RHOI) / self.RHOS
        x = torch.where(hsmax > 0.0, hs / torch.clamp(hsmax, min=self.PUNY), torch.zeros_like(hs))
        return torch.clamp((x - f_flood) / (1.0 - f_flood), 0.0, 1.0) * self.present(a, a_min)



    # ---------------------------------------------------------------- C, D: conduction
    def resistance(self, h: torch.Tensor, hs: torch.Tensor) -> torch.Tensor:
        return h / self.KICE + hs / self.KSNO


    def surface_beta(self, Ts: torch.Tensor, beta_turb: float) -> torch.Tensor:
        """-d(net atmospheric flux)/dTs: longwave emission plus a turbulent coefficient."""
        T = Ts + self.TFFRESH
        return 4.0 * self.EMISSIVITY * self.STEFAN * T * T * T + beta_turb


    def ts_gain(self, Ts: torch.Tensor, h: torch.Tensor, hs: torch.Tensor, Tf: float, beta_turb: float,
                h_r_min: float) -> torch.Tensor:
        """C: dTs/dR at a surface energy balance F_atm(Ts) + (Tf - Ts) / R = 0, with
        dF_atm/dTs = -beta: dTs/dR = -(Tf - Ts) / (R (beta R + 1)). R is floored at h_r_min / kice."""
        R = torch.clamp(self.resistance(h, hs), min=h_r_min / self.KICE)
        beta = self.surface_beta(Ts, beta_turb)
        return -(Tf - Ts) / (R * (beta * R + 1.0))


    def snow_fraction(self, h: torch.Tensor, hs: torch.Tensor, h_r_min: float
                      ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """rho = (hs / ksno) / R, the fraction of the temperature drop across the snow, and its
        derivatives in h and hs. Returns rho, drho/dh, drho/dhs, R."""
        R = torch.clamp(self.resistance(h, hs), min=h_r_min / self.KICE)
        rho = (hs / self.KSNO) / R
        drho_dh = -rho / (R * self.KICE)
        drho_dhs = (1.0 - rho) / (self.KSNO * R)
        return rho, drho_dh, drho_dhs, R


    def layer_temperature_gains(self, Ts: torch.Tensor, h: torch.Tensor, hs: torch.Tensor, Tf: float,
                                x: float, h_r_min: float
                                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """D: the ice layer at relative depth x (0 top, 1 bottom) of a linear conduction profile,
        T_x = (1 - x) T_si + x Tf with the snow-ice interface T_si = Ts + (Tf - Ts) rho.
        Returns dT_x/dTs, dT_x/dh, dT_x/dhs."""
        rho, drho_dh, drho_dhs, _ = self.snow_fraction(h, hs, h_r_min)
        dTs = (1.0 - x) * (1.0 - rho)
        dh = (1.0 - x) * (Tf - Ts) * drho_dh
        dhs = (1.0 - x) * (Tf - Ts) * drho_dhs
        return dTs, dh, dhs


    def snow_temperature_gains(self, Ts: torch.Tensor, h: torch.Tensor, hs: torch.Tensor, Tf: float,
                               h_r_min: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """D (snow): the middle of the snow layer, T_sm = Ts + (Tf - Ts) rho / 2.
        Returns dT_sm/dTs, dT_sm/dh, dT_sm/dhs."""
        rho, drho_dh, drho_dhs, _ = self.snow_fraction(h, hs, h_r_min)
        return 1.0 - 0.5 * rho, 0.5 * (Tf - Ts) * drho_dh, 0.5 * (Tf - Ts) * drho_dhs


    # ---------------------------------------------------------------- F2: linear ITD
    def fit_line(self, a: torch.Tensor, h: torch.Tensor, hbL: torch.Tensor, hbR: torch.Tensor,
                 a_min: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Icepack's fit_line (icepack_therm_itd): g(h) = g0 + g1 (h - hL) on [hL, hR]."""
        ok = (a >= a_min) & ((hbR - hbL) > self.PUNY)
        h13 = (2.0 * hbL + hbR) / 3.0
        h23 = (hbL + 2.0 * hbR) / 3.0
        hR = torch.where(h < h13, 3.0 * h - 2.0 * hbL, hbR)
        hL = torch.where(h > h23, 3.0 * h - 2.0 * hbR, hbL)
        dhr = 1.0 / torch.clamp(hR - hL, min=self.PUNY)
        wk1 = 6.0 * a * dhr
        wk2 = (h - hL) * dhr
        g0 = wk1 * (2.0 / 3.0 - wk2)
        g1 = 2.0 * dhr * wk1 * (wk2 - 0.5)
        z = torch.zeros_like(a)
        return (torch.where(ok, g0, z), torch.where(ok, g1, z), torch.where(ok, hL, z),
                torch.where(ok, hR, z))


    def g_at(self, g0: torch.Tensor, g1: torch.Tensor, hL: torch.Tensor, hR: torch.Tensor,
             x: float) -> torch.Tensor:
        tol = 1.0e-9
        inside = (x >= hL - tol) & (x <= hR + tol) & (hR > hL)
        return torch.where(inside, torch.clamp(g0 + g1 * (x - hL), min=0.0), torch.zeros_like(g0))


    def itd_boundaries(self, a: List[torch.Tensor], v: List[torch.Tensor], vs: List[torch.Tensor],
                       hin_max: List[float], a_min: float
                       ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor],
                                  List[torch.Tensor]]:
        """F2, linearised linear_itd. For each boundary n = 1..ncat-1 between categories n and n+1
        (0-based lists, entry n-1), the area moved from n to n+1 is T_n = gbar_n dH_n, with the
        boundary displacement dH_n = clo_n dh_n + chi_n dh_{n+1} (Icepack's interpolation of the
        thickness changes at hin_max(n)) and gbar_n the mean of g_n and g_{n+1} at hin_max(n)
        (centred, a linear operator has no growth direction). hsT_n is the snow depth carried.
        Returns gbar, clo, chi, hsT."""
        ncat = len(a)
        h = [self.thickness(v[n], a[n], a_min) for n in range(ncat)]
        hs = [self.thickness(vs[n], a[n], a_min) for n in range(ncat)]
        pres = [a[n] >= a_min for n in range(ncat)]
        g0s: List[torch.Tensor] = []
        g1s: List[torch.Tensor] = []
        hLs: List[torch.Tensor] = []
        hRs: List[torch.Tensor] = []
        for n in range(ncat):
            hbL = torch.full_like(a[n], hin_max[n])
            if n < ncat - 1:
                hbR = torch.full_like(a[n], hin_max[n + 1])
            else:
                hbR = torch.maximum(3.0 * h[n] - 2.0 * hbL, hbL)
            g0, g1, hL, hR = self.fit_line(a[n], h[n], hbL, hbR, a_min)
            g0s.append(g0)
            g1s.append(g1)
            hLs.append(hL)
            hRs.append(hR)
        gbar: List[torch.Tensor] = []
        clo: List[torch.Tensor] = []
        chi: List[torch.Tensor] = []
        hsT: List[torch.Tensor] = []
        for n in range(ncat - 1):
            H = hin_max[n + 1]
            gU = self.g_at(g0s[n], g1s[n], hLs[n], hRs[n], H)
            gD = self.g_at(g0s[n + 1], g1s[n + 1], hLs[n + 1], hRs[n + 1], H)
            gbar.append(0.5 * (gU + gD))
            both = pres[n] & pres[n + 1] & ((h[n + 1] - h[n]) > self.PUNY)
            s = (H - h[n]) / torch.clamp(h[n + 1] - h[n], min=self.PUNY)
            one = torch.ones_like(s)
            zero = torch.zeros_like(s)
            c_lo = torch.where(both, 1.0 - s, torch.where(pres[n] & ~pres[n + 1], one, zero))
            c_hi = torch.where(both, s, torch.where(pres[n + 1] & ~pres[n], one, zero))
            clo.append(c_lo)
            chi.append(c_hi)
            hsT.append(torch.where(both, 0.5 * (hs[n] + hs[n + 1]), hs[n] + hs[n + 1]))
        return gbar, clo, chi, hsT

    def itd_limit(self, gbar: List[torch.Tensor], clo: List[torch.Tensor], chi: List[torch.Tensor],
                  a: List[torch.Tensor], v: List[torch.Tensor], hin_max: List[float],
                  a_min: float, a_thick: float, lam_max: float, into_empty: bool
                  ) -> List[torch.Tensor]:
        """Limits F2's boundary densities. A transfer of area at the bound H (dv = H da) reads, through
        dh = (dv - h da)/a, as a thickness change of both neighbours, so F2 maps it to itself times
        (1 - lam), lam = gbar (clo (H - h_lo)/a_lo + chi (h_hi - H)/a_hi). lam = 1 is the remap's
        own gauge (ice at H relabelled), lam > 1 flips its sign (det K < 0). gbar is scaled so that
        lam <= lam_max. With into_empty false, no flux across a bound with an empty side (a linear
        flux there moves area out of the empty category for one sign)."""
        out: List[torch.Tensor] = []
        for n in range(len(gbar)):
            H = hin_max[n + 1]
            h0 = self.thickness(v[n], a[n], a_min)
            h1 = self.thickness(v[n + 1], a[n + 1], a_min)
            i0 = torch.where(a[n] >= a_thick, 1.0 / torch.clamp(a[n], min=a_thick),
                             torch.zeros_like(a[n]))
            i1 = torch.where(a[n + 1] >= a_thick, 1.0 / torch.clamp(a[n + 1], min=a_thick),
                             torch.zeros_like(a[n + 1]))
            lam = gbar[n] * (clo[n] * torch.abs(H - h0) * i0 + chi[n] * torch.abs(h1 - H) * i1)
            # the transfers at the neighbouring bounds also read as thickness changes of these two
            # categories (off-diagonal of I + W^T U); adding them (Gershgorin) keeps every
            # eigenvalue's real part >= 1 - lam_max, so det K > 0
            nb = len(gbar)
            if n >= 1:
                lam = lam + gbar[n] * clo[n] * torch.abs(h0 - hin_max[n]) * i0
            if n + 1 <= nb - 1:
                lam = lam + gbar[n] * chi[n] * torch.abs(h1 - hin_max[n + 2]) * i1
            g = gbar[n] * torch.clamp(lam_max / torch.clamp(lam, min=self.PUNY), max=1.0)
            if not into_empty:
                both = (a[n] >= a_min) & (a[n + 1] >= a_min)
                g = torch.where(both, g, torch.zeros_like(g))
            out.append(g)
        return out

    def ridging(self, a: List[torch.Tensor], v: List[torch.Tensor], vs: List[torch.Tensor],
                hin_max: List[float], a_min: float, a0_ref: float, w_max: float, mu_rdg: float,
                astar: float, maxraft: float, fsnowrdg: float
                ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        """F1, the pack closure: Icepack's ridging (krdg_partic = 1, krdg_redist = 1) linearised in
        the net area increment dA = sum_n da_n. In a closed pack (open water a0 -> 0) a fraction
        w = w_max clamp(1 - a0/a0_ref, 0, 1) of dA is removed by ridging. The gross ridging R
        (area participating) gives a net ice-area loss R sum_n ap_n (1 - 1/krdg_n) = w dA. Category
        n loses R ap_n of area with its volume and snow; that ice becomes R ap_n / krdg_n of ridges,
        distributed over the categories with Icepack's exponential farea / fvol (volume conserved;
        snow kept for a fraction fsnowrdg). Returns the gains ca, cv, cvs: dx_n += c_n dA."""
        ncat = len(a)
        A = a[0] * 0.0
        for n in range(ncat):
            A = A + a[n]
        a0 = torch.clamp(1.0 - A, min=0.0)
        w = w_max * torch.clamp(1.0 - a0 / a0_ref, 0.0, 1.0)
        # participation (Icepack ridge_itd, krdg_partic = 1)
        G: List[torch.Tensor] = [torch.zeros_like(A), torch.where(a0 > self.PUNY, a0, torch.zeros_like(A))]
        for n in range(ncat):
            G.append(G[n + 1] + torch.where(a[n] > self.PUNY, a[n], torch.zeros_like(A)))
        tot = G[ncat + 1]
        inv = torch.where(tot > 0.0, 1.0 / torch.clamp(tot, min=self.PUNY), torch.zeros_like(tot))
        xtmp = 1.0 / (1.0 - math.exp(-1.0 / astar))
        E: List[torch.Tensor] = []
        for n in range(ncat + 2):
            E.append(torch.exp(-G[n] * inv / astar) * xtmp)
        ap: List[torch.Tensor] = []
        h: List[torch.Tensor] = []
        hs: List[torch.Tensor] = []
        hrmin: List[torch.Tensor] = []
        hexp: List[torch.Tensor] = []
        krdg: List[torch.Tensor] = []
        aksum = torch.zeros_like(A)
        for n in range(ncat):
            pres = a[n] >= a_min
            ap.append(torch.where(pres, E[n + 1] - E[n + 2], torch.zeros_like(A)))
            hn = torch.where(pres, v[n] / torch.clamp(a[n], min=a_min), torch.zeros_like(A))
            h.append(hn)
            hs.append(torch.where(pres, vs[n] / torch.clamp(a[n], min=a_min), torch.zeros_like(A)))
            hc = torch.clamp(hn, min=self.PUNY)
            hrmin.append(torch.minimum(2.0 * hc, hc + maxraft))
            hexp.append(mu_rdg * torch.sqrt(hc))
            krdg.append((hrmin[n] + hexp[n]) / hc)
            aksum = aksum + ap[n] * (1.0 - 1.0 / krdg[n])
        ok = (aksum > 1.0e-6) & (tot > 0.0)
        r = torch.where(ok, w / torch.clamp(aksum, min=1.0e-6), torch.zeros_like(A))
        ca: List[torch.Tensor] = []
        cv: List[torch.Tensor] = []
        cvs: List[torch.Tensor] = []
        for m in range(ncat):
            ca.append(-ap[m] * r)
            cv.append(-ap[m] * h[m] * r)
            cvs.append(-ap[m] * hs[m] * r)
        for n in range(ncat):
            for m in range(ncat):
                hL = torch.clamp(hrmin[n], min=hin_max[m])
                eL = torch.exp(-(hL - hrmin[n]) / hexp[n])
                if m < ncat - 1:
                    hR = torch.full_like(A, hin_max[m + 1])
                    eR = torch.exp(-torch.clamp(hR - hrmin[n], min=0.0) / hexp[n])
                    below = hrmin[n] < hin_max[m + 1]
                    farea = torch.where(below, eL - eR, torch.zeros_like(A))
                    fvol = torch.where(below, ((hL + hexp[n]) * eL - (hR + hexp[n]) * eR)
                                       / (hrmin[n] + hexp[n]), torch.zeros_like(A))
                else:
                    farea = eL
                    fvol = (hL + hexp[n]) * eL / (hrmin[n] + hexp[n])
                ca[m] = ca[m] + r * ap[n] / krdg[n] * farea
                cv[m] = cv[m] + r * ap[n] * h[n] * fvol
                cvs[m] = cvs[m] + r * fsnowrdg * ap[n] * hs[n] * fvol
        return ca, cv, cvs


PHYSICS = IcePhysics()
