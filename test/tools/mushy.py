"""Icepack's mushy-layer thermodynamics (ktherm = 2) in numpy: the liquidus, the enthalpy
q(T, S), its inverse T(q, S) and the melting enthalpy, as in icepack_mushy_physics.F90, and the
category bounds of kcatbound = 0 (icepack_init_itd)."""
import numpy as np

# Icepack constants and the mushy-layer liquidus (icepack_mushy_physics.F90)
RHOI, RHOS, RHOW, CP_ICE, CP_OCN, LFRESH, PUNY = 917.0, 330.0, 1026.0, 2106.0, 4218.0, 3.34e5, 1e-11
AZ1, BZ1, AZ2, BZ2 = -18.48, 0.0, -10.3085, 62.4
AZ1P, BZ1P, AZ2P, BZ2P = AZ1 / 1000, BZ1 / 1000, AZ2 / 1000, BZ2 / 1000
TB, SB = -7.6362968855167352, 123.66702800276086


def liquidus_brine_salinity(T):
    hi = T > TB
    s = np.where(hi, (T + BZ1 / AZ1) / (T / 1000 + (1 + BZ1P) / AZ1),
                 (T + BZ2 / AZ2) / (T / 1000 + (1 + BZ2P) / AZ2))
    return np.where(T <= 0, s, 0.0)


def enthalpy_mush(T, S):
    sbr = liquidus_brine_salinity(T)
    phi = S / np.maximum(sbr, S)
    return phi * (CP_OCN * RHOW - CP_ICE * RHOI) * T + RHOI * CP_ICE * T - (1 - phi) * RHOI * LFRESH


def melting_enthalpy(S):
    """Enthalpy above which the layer is all liquid (q0 of icepack_mushy_temperature_mush)."""
    F1, G1, H1 = (-1000 * CP_OCN * RHOW) / AZ1, -1000.0, (-BZ1 * CP_OCN * RHOW) / AZ1
    F2, G2, H2 = (-1000 * CP_OCN * RHOW) / AZ2, -1000.0, (-BZ2 * CP_OCN * RHOW) / AZ2
    return np.where(S < SB, F1 * S / (G1 + S) + H1, F2 * S / (G2 + S) + H2)


def category_bounds(ncat):
    """hin_max of Icepack's kcatbound = 0 (icepack_init_itd)."""
    cc1, cc2, cc3 = 3.0 / ncat, 15.0 * 3.0 / ncat, 3.0
    hb = [0.0]
    for n in range(1, ncat + 1):
        x1 = (n - 1) / ncat
        hb.append(hb[-1] + cc1 + cc2 * (1.0 + np.tanh(cc3 * (x1 - 1.0))))
    hb[-1] = 999.0
    return np.array(hb)


def temperature_mush(q, s):
    dc = RHOW * CP_OCN - RHOI * CP_ICE
    AS1, AC1 = AZ1P * dc, RHOI * CP_ICE * AZ1
    BS1, BQ1 = (1 + BZ1P) * dc + RHOI * LFRESH * AZ1P, -AZ1
    BC1 = RHOI * CP_ICE * BZ1 - RHOI * LFRESH * AZ1
    CS1, CQ1, CC1 = RHOI * LFRESH * (1 + BZ1P), -BZ1, -RHOI * LFRESH * BZ1
    AS2, AC2 = AZ2P * dc, RHOI * CP_ICE * AZ2
    BS2, BQ2 = (1 + BZ2P) * dc + RHOI * LFRESH * AZ2P, -AZ2
    BC2 = RHOI * CP_ICE * BZ2 - RHOI * LFRESH * AZ2
    CS2, CQ2, CC2 = RHOI * LFRESH * (1 + BZ2P), -BZ2, -RHOI * LFRESH * BZ2
    D = ((1 + AZ1P * TB + BZ1P) / (AZ1 * TB + BZ1)) * ((CP_OCN * RHOW - CP_ICE * RHOI) * TB
                                                     + LFRESH * RHOI)
    E = CP_ICE * RHOI * TB - LFRESH * RHOI
    melt = q > melting_enthalpy(s)
    high = q > D * s + E
    A = np.where(high, AS1 * s + AC1, AS2 * s + AC2)
    B = np.where(high, BS1 * s + BQ1 * q + BC1, BS2 * s + BQ2 * q + BC2)
    C = np.where(high, CS1 * s + CQ1 * q + CC1, CS2 * s + CQ2 * q + CC2)
    with np.errstate(invalid="ignore", divide="ignore"):
        T = (-B + np.sqrt(np.maximum(B * B - 4 * A * C, PUNY))) / (2 * A)
    return np.where(melt, q / (CP_OCN * RHOW), T)
