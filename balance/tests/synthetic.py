"""Synthetic columns that visit every regime of the balance: empty and nearly empty
categories, thin ice, flooded snow, melting surfaces, open water near freezing, the marginal ice
zone and the pack."""
import torch

from icebalance import names as nm
from icebalance.physics import PHYSICS as ph
from icebalance.constants import HIN_MAX, KICE, KSNO, NCAT, NILYR, RHOI, RHOS, RHOW, TB


def background(nnodes=400, seed=0, ncat=NCAT, nilyr=NILYR, tf=None):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g, dtype=torch.float64)  # noqa: E731
    a = r(nnodes, ncat)
    a = torch.where(r(nnodes, ncat) < 0.2, torch.zeros_like(a), a)           # empty
    a = torch.where(r(nnodes, ncat) < 0.05, 5e-4 * torch.ones_like(a), a)    # below a_min
    tot = a.sum(1, keepdim=True)
    scale = torch.where(tot > 0, (0.3 + 0.7 * r(nnodes, 1)) / torch.clamp(tot, min=1e-12), 0 * tot)
    a = a * scale
    lo = torch.tensor(HIN_MAX[:ncat], dtype=torch.float64)
    hi = torch.tensor(HIN_MAX[1:ncat] + [HIN_MAX[ncat - 1] + 3.0], dtype=torch.float64)
    h = lo + (0.05 + 0.9 * r(nnodes, ncat)) * (hi - lo)
    h[:, 0] = torch.clamp(h[:, 0], min=0.02)
    hsmax = h * (RHOW - RHOI) / RHOS
    hs = hsmax * 1.05 * r(nnodes, ncat)
    hs = torch.where(r(nnodes, ncat) < 0.15, torch.zeros_like(hs), hs)
    ts = -30.0 * r(nnodes, ncat)
    ts = torch.where(r(nnodes, ncat) < 0.15, -0.1 * r(nnodes, ncat), ts)    # melting
    tfv = -1.9 if tf is None else tf
    bkg = {}
    for n in range(1, ncat + 1):
        j = n - 1
        bkg[nm.a(n)] = a[:, j:j + 1].clone()
        bkg[nm.v(n)] = (a[:, j] * h[:, j])[:, None]
        bkg[nm.vs(n)] = (a[:, j] * hs[:, j])[:, None]
        bkg[nm.ts(n)] = ts[:, j:j + 1].clone()
        R = h[:, j] / KICE + hs[:, j] / KSNO
        rho = (hs[:, j] / KSNO) / R
        tsi = ts[:, j] + (tfv - ts[:, j]) * rho
        x = (torch.arange(1, nilyr + 1, dtype=torch.float64) - 0.5) / nilyr
        T = (1 - x)[None, :] * tsi[:, None] + x[None, :] * tfv + 0.3 * (r(nnodes, nilyr) - 0.5)
        S = 2.0 + 8.0 * r(nnodes, nilyr)
        T = torch.minimum(T, ph.freezing_temperature(S) - 0.1)   # mushy, not fully liquid
        T = torch.where((T - TB).abs() < 0.05, T - 0.1, T)        # off the liquidus kink
        bkg[nm.s(n)] = S
        bkg[nm.q(n)] = ph.enthalpy_mush(T, S)
        tsm = ts[:, j] + 0.5 * (tfv - ts[:, j]) * rho
        bkg[nm.qs(n)] = (-RHOS * (3.34e5 - 2106.0 * tsm))[:, None]
    sss = 30.0 + 5.0 * r(nnodes)
    d = -0.1 + 2.1 * r(nnodes)
    bkg[nm.SSS] = sss[:, None]
    bkg[nm.SST] = (ph.freezing_temperature(sss) + d)[:, None]
    bkg[nm.SSH] = torch.zeros(nnodes, 1, dtype=torch.float64)
    return bkg


def increment(bkg, seed=1, scale=None):
    g = torch.Generator().manual_seed(seed)
    scale = scale or {}
    out = {}
    for k, v in bkg.items():
        s = scale.get(k, None)
        if s is None:
            s = 0.05 * (v.abs().mean() + 1e-3)
        out[k] = s * torch.randn(v.shape, generator=g, dtype=torch.float64)
    return out


def dot(x, y):
    return sum(float((x[k] * y[k]).sum()) for k in x)
