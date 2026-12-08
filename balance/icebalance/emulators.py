"""Surface emulators of SABER's TorchBalance for the sea-ice (and ice-ocean) balance.

One TorchScript module per (block, output variable): the C++ (TorchBalanceSurfaceEmulator.cc)
reads the attributes input_names / input_levels / output_names / output_levels, packs the
background inputs at their levels into a float32 [nnodes, ninputs] tensor, calls
jac_physical(inputs, mask) and takes, for each name of the yaml's "jacobian wrt", the column of
[nnodes, 1, ninputs] at that name's input index. Background-only inputs get zero columns.

kind (the relation, see README.md):
  A_v      v_n   <- a_n                     A
  AB_vs    vs_n  <- a_n, v_n                A, B
  F1_a     a_n   <- a of all categories     F1
  F1_v     v_n   <- a                       F1
  F1_vs    vs_n  <- a                       F1
  F2_a     a_n   <- a, v of all categories  F2
  F2_v     v_n   <- a, v                    F2
  F2_vs    vs_n  <- a, v                    F2
  C_ts     Ts_n  <- a_n, v_n, vs_n          C
  D_qs     qs_n  <- Ts_n, a_n, v_n, vs_n    D (snow)
  DE_q     q_n(k) <- Ts_n, a_n, v_n, vs_n, S_n(k)   D, E
  H2b_sss  SSS   <- S_m(k)                  H2b
  H1_sst   SST   <- a_m                     H1
  H2_sss   SSS   <- v_m                     H2
  H3_sst   SST   <- SSS                     H3
  H4_ssh   SSH   <- v_m, vs_m               H4
Gains are computed in float64 and returned as float32.
"""
from typing import Dict, List

import torch
import torch.nn as nn

from .constants import HI_MIN
from .physics import IcePhysics


class IceBalanceEmulator(nn.Module):
    input_names: List[str]
    input_levels: List[int]
    output_names: List[str]
    output_levels: List[int]
    kind: str
    cat: int
    layer: int
    ncat: int
    nilyr: int
    a_names: List[str]
    v_names: List[str]
    vs_names: List[str]
    ts_names: List[str]
    q_names: List[str]
    s_names: List[str]
    qs_names: List[str]
    sst_name: str
    sss_name: str
    hin_max: List[float]
    h_ref: List[float]
    a_min: float
    a_thick: float
    hs_min: float
    ts_gate: float
    f_flood: float
    beta_turb: float
    h_r_min: float
    tf_ice: float
    dt_miz: float
    a_full: float
    h1_gain_max: float
    h_mix: float
    s_ice_ref: float
    a_pack: float
    sst_freeze_tol: float
    f2_lam_max: float
    h1_da_ref: float
    f2_into_empty: bool
    f1_a0_ref: float
    f1_w_max: float
    mu_rdg: float
    astar: float
    maxraft: float
    fsnowrdg: float
    use_A: bool
    use_B: bool
    use_D: bool
    use_E: bool
    mask_var_name: str
    hi_min: float

    def __init__(self, kind: str, cat: int, layer: int, input_names: List[str],
                 input_levels: List[int], output_name: str, output_level: int,
                 names: Dict[str, List[str]], params: Dict, hin_max: List[float]):
        super().__init__()
        self.ph = IcePhysics()
        self.hi_min = float(HI_MIN)
        self.kind = kind
        self.cat = int(cat)
        self.layer = int(layer)
        self.input_names = list(input_names)
        self.input_levels = [int(x) for x in input_levels]
        if len(set(self.input_names)) != len(self.input_names):
            raise ValueError(f"{kind}: input names must be unique (SABER matches by name)")
        self.output_names = [output_name]
        self.output_levels = [int(output_level)]
        self.a_names = names["a"]
        self.v_names = names["v"]
        self.vs_names = names["vs"]
        self.ts_names = names["ts"]
        self.q_names = names["q"]
        self.s_names = names["s"]
        self.qs_names = names["qs"]
        self.sst_name = names["sst"][0]
        self.sss_name = names["sss"][0]
        self.ncat = len(self.a_names)
        self.nilyr = int(params["nilyr"])
        self.hin_max = [float(x) for x in hin_max]
        self.h_ref = [float(x) for x in params["h_ref"]]
        for key in ("a_min", "a_thick", "hs_min", "ts_gate", "f_flood", "beta_turb", "h_r_min", "dt_miz",
                    "a_full", "h1_gain_max", "h_mix", "s_ice_ref", "a_pack", "sst_freeze_tol",
                    "f2_lam_max", "h1_da_ref", "f1_a0_ref", "f1_w_max", "mu_rdg", "astar",
                    "maxraft", "fsnowrdg"):
            setattr(self, key, float(params[key]))
        self.tf_ice = float(self.ph.freezing_temperature(
            torch.tensor([float(params["sss_ice"])], dtype=torch.float64))[0])
        self.f2_into_empty = bool(params["f2_into_empty"])
        self.use_A = bool(params["A"])
        self.use_B = bool(params["B"])
        self.use_D = bool(params["D"])
        self.use_E = bool(params["E"])
        self.mask_var_name = ""

    # ------------------------------------------------------------------ relations
    def _thick(self, f: Dict[str, torch.Tensor], m: int) -> List[torch.Tensor]:
        a = f[self.a_names[m]]
        h = self.ph.thickness(f[self.v_names[m]], a, self.a_min)
        hs = self.ph.thickness(f[self.vs_names[m]], a, self.a_min)
        inv_a = torch.where(a >= self.a_thick, 1.0 / torch.clamp(a, min=self.a_thick),
                            torch.zeros_like(a))
        return [a, h, hs, inv_a]

    def _gains(self, f: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        J: Dict[str, torch.Tensor] = {}
        m = self.cat - 1
        k = self.kind
        if k == "A_v":
            if self.use_A:
                ht, w = self.ph.area_thickness(f[self.v_names[m]], f[self.a_names[m]], self.a_min,
                                          self.h_ref[m])
                J[self.a_names[m]] = ht
        elif k == "AB_vs":
            if self.use_A:
                hst, w = self.ph.area_thickness(f[self.vs_names[m]], f[self.a_names[m]], self.a_min,
                                           0.0)
                J[self.a_names[m]] = hst
            if self.use_B:
                J[self.v_names[m]] = self.ph.FLOOD_RATIO * self.ph.flood_weight(
                    f[self.a_names[m]], f[self.v_names[m]], f[self.vs_names[m]], self.a_min,
                    self.f_flood)
        elif k == "F1_a" or k == "F1_v" or k == "F1_vs":
            A = [f[self.a_names[j]] for j in range(self.ncat)]
            V = [f[self.v_names[j]] for j in range(self.ncat)]
            VS = [f[self.vs_names[j]] for j in range(self.ncat)]
            ca, cv, cvs = self.ph.ridging(A, V, VS, self.hin_max, self.a_min, self.f1_a0_ref,
                                          self.f1_w_max, self.mu_rdg, self.astar, self.maxraft,
                                          self.fsnowrdg)
            c = ca[m]
            if k == "F1_v":
                c = cv[m]
            elif k == "F1_vs":
                c = cvs[m]
            for j in range(self.ncat):
                J[self.a_names[j]] = c
        elif k == "F2_a" or k == "F2_v" or k == "F2_vs":
            A = [f[self.a_names[j]] for j in range(self.ncat)]
            V = [f[self.v_names[j]] for j in range(self.ncat)]
            VS = [f[self.vs_names[j]] for j in range(self.ncat)]
            gbar, clo, chi, hsT = self.ph.itd_boundaries(A, V, VS, self.hin_max, self.a_min)
            gbar = self.ph.itd_limit(gbar, clo, chi, A, V, self.hin_max, self.a_min, self.a_thick,
                                     self.f2_lam_max, self.f2_into_empty)
            # dx_m = sum_b sign_b * carried_b * T_b, T_b = gbar_b (clo_b dh_b + chi_b dh_{b+1})
            coef: Dict[int, torch.Tensor] = {}
            for b in range(self.ncat - 1):
                sign = 0.0
                if b == m:
                    sign = -1.0
                elif b == m - 1:
                    sign = 1.0
                if sign != 0.0:
                    carried = torch.ones_like(gbar[b])
                    if k == "F2_v":
                        carried = carried * self.hin_max[b + 1]
                    elif k == "F2_vs":
                        carried = hsT[b]
                    t = sign * carried * gbar[b]
                    if b in coef:
                        coef[b] = coef[b] + t * clo[b]
                    else:
                        coef[b] = t * clo[b]
                    if b + 1 in coef:
                        coef[b + 1] = coef[b + 1] + t * chi[b]
                    else:
                        coef[b + 1] = t * chi[b]
            for j, c in coef.items():
                a, h, hs, inv_a = self._thick(f, j)
                J[self.v_names[j]] = c * inv_a
                J[self.a_names[j]] = -c * h * inv_a
        elif k == "C_ts":
            a, h, hs, inv_a = self._thick(f, m)
            Ts = f[self.ts_names[m]]
            gate = ((Ts < self.ts_gate) & (h >= self.hi_min)).to(a.dtype) * inv_a
            G = self.ph.ts_gain(Ts, h, hs, self.tf_ice, self.beta_turb, self.h_r_min) * gate
            J[self.v_names[m]] = G / self.ph.KICE
            J[self.vs_names[m]] = G / self.ph.KSNO
            J[self.a_names[m]] = -(G * h / self.ph.KICE + G * hs / self.ph.KSNO)
        elif k == "D_qs":
            a, h, hs, inv_a = self._thick(f, m)
            Ts = f[self.ts_names[m]]
            gate = ((Ts < self.ts_gate) & (h >= self.hi_min) & (hs >= self.hs_min)
                    & (a >= self.a_min)).to(a.dtype)
            dts, dh, dhs = self.ph.snow_temperature_gains(Ts, h, hs, self.tf_ice, self.h_r_min)
            c = self.ph.RHOS * self.ph.CP_ICE * gate
            J[self.ts_names[m]] = c * dts
            J[self.v_names[m]] = c * dh * inv_a
            J[self.vs_names[m]] = c * dhs * inv_a
            J[self.a_names[m]] = -c * (dh * h + dhs * hs) * inv_a
        elif k == "DE_q":
            a, h, hs, inv_a = self._thick(f, m)
            Ts = f[self.ts_names[m]]
            qk = f[self.q_names[m]]
            sk = f[self.s_names[m]]
            Tk = self.ph.temperature_mush(qk, sk)
            pres = (a >= self.a_min).to(a.dtype)
            gate = ((Ts < self.ts_gate) & (h >= self.hi_min)).to(a.dtype) * pres
            if not self.use_D:
                gate = gate * 0.0
            x = (self.layer - 0.5) / self.nilyr
            dts, dh, dhs = self.ph.layer_temperature_gains(Ts, h, hs, self.tf_ice, x, self.h_r_min)
            c = self.ph.dq_dT(Tk, sk) * gate
            J[self.ts_names[m]] = c * dts
            J[self.v_names[m]] = c * dh * inv_a
            J[self.vs_names[m]] = c * dhs * inv_a
            J[self.a_names[m]] = -c * (dh * h + dhs * hs) * inv_a
            if self.use_E:
                J[self.s_names[m]] = self.ph.dq_dS(Tk, sk) * pres
        elif k == "H2b_sss":
            for j in range(self.ncat):
                a = f[self.a_names[j]]
                pres = (a >= self.a_min).to(a.dtype)
                J[self.s_names[j]] = (-(self.ph.RHOI / self.ph.RHOW) * f[self.v_names[j]] / self.nilyr
                                      / self.h_mix * pres)
        elif k == "H1_sst" or k == "H2_sss" or k == "H3_sst":
            sst = f[self.sst_name]
            sss = f[self.sss_name]
            d = sst - self.ph.freezing_temperature(sss)
            if k == "H1_sst":
                A = torch.zeros_like(sst)
                for j in range(self.ncat):
                    A = A + f[self.a_names[j]]
                gate = ((d > self.sst_freeze_tol) & (d < self.dt_miz)
                        & (A < self.a_full)).to(sst.dtype)
                gain = torch.clamp(-d / torch.clamp(1.0 - A, min=self.h1_da_ref),
                                   min=-self.h1_gain_max,
                                   max=0.0) * gate
                for j in range(self.ncat):
                    J[self.a_names[j]] = gain
            elif k == "H2_sss":
                gate = (d < self.dt_miz).to(sst.dtype)
                gain = (self.ph.RHOI / self.ph.RHOW) * (sss - self.s_ice_ref) / self.h_mix * gate
                for j in range(self.ncat):
                    J[self.v_names[j]] = gain
            else:
                A = torch.zeros_like(sst)
                for j in range(self.ncat):
                    A = A + f[self.a_names[j]]
                gate = ((A >= self.a_pack) & (d < self.sst_freeze_tol)).to(sst.dtype)
                J[self.sss_name] = self.ph.dtf_ds(sss) * gate
        elif k == "H4_ssh":
            for j in range(self.ncat):
                ref = f[self.v_names[j]]
                J[self.v_names[j]] = torch.full_like(ref, -self.ph.RHOI / self.ph.RHOW)
                J[self.vs_names[j]] = torch.full_like(ref, -self.ph.RHOS / self.ph.RHOW)
        return J

    # ------------------------------------------------------------------ SABER interface
    @torch.jit.export
    def jac_physical(self, inputs: torch.Tensor, mask_var: torch.Tensor) -> torch.Tensor:
        x = inputs.to(torch.float64)
        f: Dict[str, torch.Tensor] = {}
        for i, name in enumerate(self.input_names):
            f[name] = x[:, i]
        gains = self._gains(f)
        jac = torch.zeros(x.shape[0], len(self.input_names), dtype=torch.float64)
        for i, name in enumerate(self.input_names):
            if name in gains:
                jac[:, i] = gains[name]
        jac = torch.where(torch.isfinite(jac), jac, torch.zeros_like(jac))
        return jac.unsqueeze(1).to(torch.float32)

    def forward(self, inputs: torch.Tensor, mask_var: torch.Tensor) -> torch.Tensor:
        return self.jac_physical(inputs, mask_var)
