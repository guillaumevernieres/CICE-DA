"""Icepack constants and options of the UFS configuration (ufs.ice_in), and the default
parameters of the balance.

Physical constants are Icepack's (icepack_parameters.F90, icepack_mushy_physics.F90), the
category bounds are kcatbound = 0 for ncat = 5 (icepack_init_itd, as test/tools/mushy.py).
"""
import numpy as np

# Icepack physical constants
RHOI = 917.0          # ice density (kg/m3)
RHOS = 330.0          # snow density (kg/m3)
RHOW = 1026.0         # sea water density (kg/m3)
CP_ICE = 2106.0       # specific heat of fresh ice (J/kg/K)
CP_OCN = 4218.0       # specific heat of sea water (J/kg/K)
LFRESH = 3.34e5       # latent heat of melting of fresh ice (J/kg)
KICE = 2.03           # fresh ice conductivity (W/m/K)
KSNO = 0.30           # snow conductivity (W/m/K)
STEFAN = 5.670374e-8  # Stefan-Boltzmann (W/m2/K4)
EMISSIVITY = 0.985    # Icepack emissivity of snow and ice
TFFRESH = 273.15
PUNY = 1.0e-11

# mushy-layer liquidus (icepack_mushy_physics.F90)
AZ1, BZ1, AZ2, BZ2 = -18.48, 0.0, -10.3085, 62.4
AZ1P, BZ1P, AZ2P, BZ2P = AZ1 / 1000.0, BZ1 / 1000.0, AZ2 / 1000.0, BZ2 / 1000.0
TB, SB = -7.6362968855167352, 123.66702800276086

# UFS Icepack configuration (ufs.ice_in): ncat 5, nilyr 7, nslyr 1, ktherm 2, kitd 1,
# kcatbound 0, tfrz_option 'mushy', hi_min (Icepack default)
NCAT = 5
NILYR = 7
HI_MIN = 0.01


def category_bounds(ncat=NCAT):
    """hin_max of Icepack's kcatbound = 0 (icepack_init_itd)."""
    cc1, cc2, cc3 = 3.0 / ncat, 15.0 * 3.0 / ncat, 3.0
    hb = [0.0]
    for n in range(1, ncat + 1):
        x1 = (n - 1) / ncat
        hb.append(hb[-1] + cc1 + cc2 * (1.0 + np.tanh(cc3 * (x1 - 1.0))))
    hb[-1] = 999.0
    return [float(x) for x in hb]


HIN_MAX = category_bounds()


def default_h_ref():
    """Thickness given to area added in an empty category: new ice (0.1 m) in category 1, the
    middle of the category above, and 1 m above the lower bound in the last one."""
    hb = HIN_MAX
    return [0.1] + [0.5 * (hb[n] + hb[n + 1]) for n in range(1, NCAT - 1)] + [hb[NCAT - 1] + 1.0]


# Default parameters of the balance (all set from physics or Icepack, none fitted)
DEFAULTS = {
    # switches
    "A": True, "B": True, "F1": False, "F2": True, "C": True, "D": True, "E": True,
    "H1": True, "H2": True, "H2b": False, "H3": True, "H4": False,
    # gates
    "a_min": 1.0e-3,        # categories with less area are 'empty'
    "a_thick": 1.0e-2,      # categories with less area have no thickness change (F2, C, D)
    "hs_min": 1.0e-3,       # snow thinner than this has no snow temperature
    "ts_gate": -0.5,        # surface temperature above which the ice is taken as melting (C)
    # A
    "h_ref": default_h_ref(),
    # B
    "f_flood": 0.9,         # flooding gate: hs >= f_flood * hs_max
    # C, D
    "beta_turb": 8.0,       # turbulent part of d(net atmospheric flux)/dTs (W/m2/K)
    "h_r_min": 0.1,         # thermal resistance floor, as ice thickness (m)
    "sss_ice": 34.0,        # salinity of the ice-ocean interface for Tf when SSS is not a field
    # H
    "dt_miz": 1.0,          # H1 and H2 act where SST - Tf < dt_miz (K)
    "a_full": 0.98,         # H1 is off above this ice cover
    "h1_gain_max": 10.0,    # |dSST/daice| cap (K)
    "h_mix": 30.0,          # depth over which brine and melt water are mixed (m)
    "s_ice_ref": 4.0,       # ice salinity of the ice-ocean salt flux (ice_ref_salinity, ppt)
    "a_pack": 0.5,          # H3 acts under a pack with more cover than this
    "sst_freeze_tol": 0.2,  # and SST - Tf below this (K); H1 acts above it
    "h1_da_ref": 0.1,       # H1 denominator floor: an area increment this large cools at most to Tf
    # F2
    "f2_lam_max": 0.9,      # cap on a bound transfer's self-cancellation (1 = remap gauge, >1 flips)
    "f2_into_empty": False, # flux across a bound with an empty side (one sign gives negative area)
    # F1 (Icepack ridging; UFS ice_in: krdg_partic = 1, krdg_redist = 1, mu_rdg = 3)
    "f1_a0_ref": 0.05,      # the closure acts fully below this open-water fraction
    "f1_w_max": 0.9,        # at most this fraction of a net area increment is ridged (det K > 0)
    "mu_rdg": 3.0,
    "astar": 0.05,          # Icepack participation e-folding
    "maxraft": 1.0,         # Icepack: hrmin = min(2 h, h + maxraft)
    "fsnowrdg": 0.5,        # Icepack: snow fraction that survives ridging
}
