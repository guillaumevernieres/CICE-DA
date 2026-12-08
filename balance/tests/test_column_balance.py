"""Tests of the sea-ice / ice-ocean physical balance: the exported TorchScript emulators used
the way SABER uses them (saber_mimic) against the chained reference, the adjoint, the block
order, and each relation against finite differences of its nonlinear form (with the numpy port of
Icepack's mushy thermodynamics in test/tools/mushy.py where it applies)."""
import numpy as np
import pytest
import torch

import mushy
from icebalance import blocks as bl
from icebalance import names as nm
from icebalance import reference
from icebalance.constants import HIN_MAX, KICE, KSNO, RHOI, RHOS, RHOW, TB
from icebalance.physics import PHYSICS as ph
from icebalance.saber_mimic import TorchBalanceMimic
from synthetic import background, dot, increment
from write_ice_balance_ts import export  # noqa: E402  (scripts/ on the path below)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    out = tmp_path_factory.mktemp("emulators")
    blocks, p = export(str(out))
    bkg = background()
    return blocks, p, bkg


def scripted(p, ocean=True, **over):
    q = dict(p)
    q.update(over)
    blocks = bl.build_modules(bl.layout(q, ocean=ocean), q)
    for b in blocks:
        for e in b.emulators:
            e.module = torch.jit.script(e.module)
    return blocks, q


def rel(x, y):
    return max(float((x[k] - y[k]).abs().max()) / (float(y[k].abs().max()) + 1e-30)
               for k in x)


# ---------------------------------------------------------------- SABER contract
def test_files_match_reference(setup):
    blocks, p, bkg = setup
    dx = increment(bkg)
    y = TorchBalanceMimic(blocks, bkg, use_files=True).multiply(dx)
    yr = reference.K(bkg, dx, p)
    for k in y:
        change = float((yr[k] - dx[k]).abs().max())
        err = float((y[k] - yr[k]).abs().max())
        if k.startswith("sea_ice_category") and k.endswith("_enthalpy"):
            # dq/dT by centred differences (emulator) and by autograd (reference) differ at the
            # kink of the mushy liquidus (T = TB): leave out the layers within 0.01 K of it
            n = int(k.split("category")[1].split("_")[0])
            T = ph.temperature_mush(bkg[k], bkg[nm.s(n)])
            far = (T - TB).abs() > 0.01
            change = float(((yr[k] - dx[k]) * far).abs().max())
            err = float(((y[k] - yr[k]) * far).abs().max())
            assert err <= 1e-3 * change + 1e-12, (k, err, change)
        else:
            assert err <= 1e-4 * change + 1e-9 * float(dx[k].abs().max()) + 1e-12, (k, err, change)


def test_adjoint(setup):
    blocks, p, bkg = setup
    m = TorchBalanceMimic(blocks, bkg, use_files=True)
    x, y = increment(bkg, seed=2), increment(bkg, seed=3)
    lhs, rhs = dot(m.multiply(x), y), dot(x, m.multiply_ad(y))
    assert abs(lhs - rhs) <= 1e-12 * abs(lhs)


def test_adjoint_against_reference(setup):
    """<K_ref x, y> = <x, K_mimic^T y>: the mimic's adjoint is the transpose of the reference."""
    blocks, p, bkg = setup
    m = TorchBalanceMimic(blocks, bkg, use_files=True)
    for seed in (4, 9, 11):
        x, y = increment(bkg, seed=seed), increment(bkg, seed=seed + 1)
        lhs, rhs = dot(reference.K(bkg, x, p), y), dot(x, m.multiply_ad(y))
        assert abs(lhs - rhs) <= 1e-5 * abs(lhs)


def test_block_order_matters(setup):
    blocks, p, bkg = setup
    dx = increment(bkg, seed=6)
    yr = reference.K(bkg, dx, p)
    m = TorchBalanceMimic(list(reversed(blocks)), bkg, use_files=True)
    assert rel(m.multiply(dx), yr) > 1e-2   # the yaml order is not arbitrary


def test_identity_when_off(setup):
    _, p, bkg = setup
    off = {k: False for k in ("A", "B", "F1", "F2", "C", "D", "E", "H1", "H2", "H2b", "H3", "H4")}
    blocks, _ = scripted(p, **off)
    assert blocks == []
    dx = increment(bkg, seed=7)
    assert rel(reference.K(bkg, dx, dict(p, **off)), dx) == 0.0


def test_ice_only_layout(setup):
    _, p, _ = setup
    blocks = bl.layout(p, ocean=False)
    for b in blocks:
        for e in b.emulators:
            assert e.output[0] not in (nm.SST, nm.SSS, nm.SSH)
            assert not {nm.SST, nm.SSS} & set(e.wrt)


def test_melting_and_empty_columns_have_no_thermo_response(setup):
    blocks, p, bkg = setup
    warm = {k: v.clone() for k, v in bkg.items()}
    for n in range(1, p["ncat"] + 1):
        warm[nm.ts(n)][:] = -0.1
    dx = increment(bkg, seed=8)
    y = TorchBalanceMimic(blocks, warm, use_files=True).multiply(dx)
    for n in range(1, p["ncat"] + 1):
        assert torch.equal(y[nm.ts(n)], dx[nm.ts(n)])
        assert torch.equal(y[nm.qs(n)], dx[nm.qs(n)])
    empty = {k: v.clone() for k, v in bkg.items()}
    for n in range(1, p["ncat"] + 1):
        for f in (nm.a(n), nm.v(n), nm.vs(n)):
            empty[f][:] = 0.0
    y = TorchBalanceMimic(blocks, empty, use_files=True).multiply(dx)
    for n in range(1, p["ncat"] + 1):
        for f in (nm.ts(n), nm.q(n), nm.qs(n)):
            assert torch.equal(y[f], dx[f])
        # A: area added to an empty category comes with h_ref of ice and no snow
        dv = y[nm.v(n)] - dx[nm.v(n)]
        assert torch.allclose(dv, p["h_ref"][n - 1] * dx[nm.a(n)], rtol=1e-6, atol=1e-12)


# ---------------------------------------------------------------- relations vs nonlinear forms
def t64(*x):
    return [torch.tensor(np.atleast_1d(v), dtype=torch.float64) for v in x]


def test_A_thickness_preserved(setup):
    _, p, bkg = setup
    dx = {k: torch.zeros_like(v) for k, v in bkg.items()}
    for n in range(1, p["ncat"] + 1):
        dx[nm.a(n)][:] = 1e-3
    y = reference.K(bkg, dx, dict(p, F1=False, F2=False, C=False, D=False, E=False))
    for n in range(1, p["ncat"] + 1):
        a, v = bkg[nm.a(n)], bkg[nm.v(n)]
        ok = a[:, 0] >= p["a_min"]
        h0 = v[ok] / a[ok]
        h1 = (v[ok] + y[nm.v(n)][ok]) / (a[ok] + y[nm.a(n)][ok])
        assert torch.allclose(h0, h1, rtol=1e-12)


def test_B_flooding_and_ku_freeboard():
    a, h = t64(0.9, 1.2)
    hsmax = h * (RHOW - RHOI) / RHOS
    w = ph.flood_weight(a, a * h, a * hsmax, 1e-3, 0.9)
    assert float(w) == 1.0
    r = ph.FLOOD_RATIO
    # hs_max(h + e) - hs_max(h) = r e
    e = 1e-3
    assert abs(((h + e) * (RHOW - RHOI) / RHOS - hsmax) / e - r) < 1e-10
    # UFO SeaIceFreeboard: Ku radar freeboard alpha h + beta hs is unchanged along flooding
    alpha, beta_ku = (RHOW - RHOI) / RHOW, -RHOS / RHOW
    assert abs(alpha + beta_ku * r) < 1e-12


def test_C_surface_energy_balance_newton():
    """Nonlinear SEB: F_in - eps sigma T^4 - beta_t (Ts - Ta) + (Tf - Ts)/R = 0."""
    Ts0, h, hs, Tf, bt = -15.0, 1.2, 0.25, -1.9, 8.0
    eps, sig = 0.985, 5.670374e-8
    Ta = -16.0

    def resid(Ts, h):
        R = h / KICE + hs / KSNO
        return Fin - eps * sig * (Ts + 273.15) ** 4 - bt * (Ts - Ta) + (Tf - Ts) / R

    R0 = h / KICE + hs / KSNO
    Fin = eps * sig * (Ts0 + 273.15) ** 4 + bt * (Ts0 - Ta) - (Tf - Ts0) / R0

    def solve(h):
        T = Ts0
        for _ in range(50):
            f = resid(T, h)
            df = -4 * eps * sig * (T + 273.15) ** 3 - bt - 1.0 / (h / KICE + hs / KSNO)
            T -= f / df
        return T

    e = 1e-4
    fd = (solve(h + e) - solve(h - e)) / (2 * e)
    gain = float(ph.ts_gain(*t64(Ts0, h, hs), Tf, bt, 0.1)) / KICE
    assert abs(gain - fd) <= 1e-4 * abs(fd)
    assert gain < 0  # thicker ice, colder surface


def test_D_layer_enthalpy_against_numpy_mushy():
    Ts, h, hs, Tf, S = -12.0, 1.0, 0.2, -1.9, 6.0
    x = (3 - 0.5) / 7

    def Tk(Ts, h, hs):
        R = h / KICE + hs / KSNO
        rho = (hs / KSNO) / R
        tsi = Ts + (Tf - Ts) * rho
        return (1 - x) * tsi + x * Tf

    dts, dh, dhs = [float(g) for g in ph.layer_temperature_gains(*t64(Ts, h, hs), Tf, x, 0.1)]
    e = 1e-5
    for g, fd in ((dts, (Tk(Ts + e, h, hs) - Tk(Ts - e, h, hs)) / (2 * e)),
                  (dh, (Tk(Ts, h + e, hs) - Tk(Ts, h - e, hs)) / (2 * e)),
                  (dhs, (Tk(Ts, h, hs + e) - Tk(Ts, h, hs - e)) / (2 * e))):
        assert abs(g - fd) <= 1e-6 * max(abs(fd), 1e-6)
    T0 = Tk(Ts, h, hs)
    dq = float(ph.dq_dT(*t64(T0, S)))
    fd = (mushy.enthalpy_mush(T0 + e, S) - mushy.enthalpy_mush(T0 - e, S)) / (2 * e)
    assert abs(dq - fd) <= 1e-5 * abs(fd)
    # temperature_mush inverts enthalpy_mush (torch vs numpy)
    q0 = mushy.enthalpy_mush(T0, S)
    assert abs(float(ph.temperature_mush(*t64(q0, S))) - T0) < 1e-6


def test_E_salinity_at_fixed_temperature():
    T, S = -5.0, 6.0
    e = 1e-5
    fd = (mushy.enthalpy_mush(T, S + e) - mushy.enthalpy_mush(T, S - e)) / (2 * e)
    assert abs(float(ph.dq_dS(*t64(T, S))) - fd) <= 1e-5 * abs(fd)


def test_H_ocean_relations():
    p = bl.load_params()
    # H3: the liquidus, against numpy's brine salinity (inverted by bisection)
    S = 33.5
    lo, hi = -3.0, 0.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if mushy.liquidus_brine_salinity(mid) < S else (mid, hi)
    assert abs(float(ph.freezing_temperature(*t64(S))) - 0.5 * (lo + hi)) < 1e-8
    e = 1e-5
    fd = (float(ph.freezing_temperature(*t64(S + e))) - float(ph.freezing_temperature(*t64(S - e)))) / (2 * e)
    assert abs(float(ph.dtf_ds(*t64(S))) - fd) < 1e-7
    # H2: salt conservation of the mixed layer when ice of salinity s_ice forms
    H, s_ice, sss = p["h_mix"], p["s_ice_ref"], 33.0

    def sml(V):
        return (RHOW * H * sss - RHOI * V * s_ice) / (RHOW * H - RHOI * V)

    fd = (sml(e) - sml(-e)) / (2 * e)
    assert abs(RHOI / RHOW * (sss - s_ice) / H - fd) < 1e-9
    # H1: SST goes linearly to Tf as the ice cover goes to 1
    A0, d = 0.4, 0.6

    def sst(A):
        return (1 - A) / (1 - A0) * d

    fd = (sst(A0 + e) - sst(A0 - e)) / (2 * e)
    assert abs(-d / (1 - A0) - fd) < 1e-9


def test_F2_against_nonlinear_remap():
    """Area moved across the boundaries by Icepack's remap of a perturbed thickness (numpy,
    linear_itd without the puny cut-offs), centred difference against the linear flux."""
    a = np.array([0.20, 0.30, 0.25, 0.10, 0.05])
    hb = HIN_MAX
    h = np.array([0.40, 1.00, 1.90, 3.30, 5.20])
    dh = np.array([0.30, 0.20, -0.10, 0.25, 0.10])

    def fit(a, hice, hbL, hbR):
        hL, hR = hbL, hbR
        if hice < (2 * hL + hR) / 3:
            hR = 3 * hice - 2 * hL
        elif hice > (hL + 2 * hR) / 3:
            hL = 3 * hice - 2 * hR
        dhr = 1 / (hR - hL)
        wk1, wk2 = 6 * a * dhr, (hice - hL) * dhr
        return wk1 * (2 / 3 - wk2), 2 * dhr * wk1 * (wk2 - 0.5), hL, hR

    def transfers(eps):
        hin, hn = h, h + eps * dh
        hbn = [0.0]
        for n in range(4):
            slope = (eps * dh[n + 1] - eps * dh[n]) / (hin[n + 1] - hin[n])
            hbn.append(hb[n + 1] + eps * dh[n] + slope * (hb[n + 1] - hin[n]))
        hbn.append(max(3 * hn[4] - 2 * hbn[4], hbn[4]))
        g = [fit(a[n], hn[n], hbn[n], hbn[n + 1]) for n in range(5)]
        out = []
        for n in range(4):
            if hbn[n + 1] > hb[n + 1]:
                g0, g1, hL, hR = g[n]
                lo, up = max(hb[n + 1], hL) - hL, min(hbn[n + 1], hR) - hL
                sgn = 1.0
            else:
                g0, g1, hL, hR = g[n + 1]
                lo, up = 0.0, min(hb[n + 1], hR) - hL
                sgn = -1.0
            out.append(sgn * (g1 * 0.5 * (up ** 2 - lo ** 2) + g0 * (up - lo)) if up > lo else 0.0)
        return np.array(out)

    e = 1e-6
    fd = (transfers(e) - transfers(-e)) / (2 * e)
    A = [torch.tensor([x], dtype=torch.float64) for x in a]
    V = [torch.tensor([x * y], dtype=torch.float64) for x, y in zip(a, h)]
    VS = [torch.zeros(1, dtype=torch.float64) for _ in a]
    gbar, clo, chi, _ = ph.itd_boundaries(A, V, VS, HIN_MAX, 1e-3)
    lin = np.array([float(gbar[b] * (clo[b] * dh[b] + chi[b] * dh[b + 1])) for b in range(4)])
    assert np.allclose(lin, fd, rtol=1e-4, atol=1e-9), (lin, fd)


def _ridge_numpy(a, h, hs, w_dA, mu_rdg=3.0, astar=0.05, maxraft=1.0, fsnowrdg=0.5):
    """Icepack ridge_itd (krdg_partic = 1, krdg_redist = 1) for one column, numpy, with the gross
    ridging set so that the net ice-area loss is w_dA. Returns the changes of a, v, vs."""
    ncat = len(a)
    a0 = max(1.0 - a.sum(), 0.0)
    G = [0.0, a0 if a0 > 1e-11 else 0.0]
    for n in range(ncat):
        G.append(G[-1] + (a[n] if a[n] > 1e-11 else 0.0))
    G = np.array(G) / G[-1]
    E = np.exp(-G / astar) / (1 - np.exp(-1 / astar))
    ap = E[1:-1] - E[2:]
    hrmin = np.minimum(2 * h, h + maxraft)
    hexp = mu_rdg * np.sqrt(h)
    krdg = (hrmin + hexp) / h
    R = w_dA / np.sum(ap * (1 - 1 / krdg))
    da, dv, dvs = -R * ap, -R * ap * h, -R * ap * hs
    hb = HIN_MAX
    for n in range(ncat):
        ar2, vr, vsr = R * ap[n] / krdg[n], R * ap[n] * h[n], R * ap[n] * hs[n]
        for nr in range(ncat):
            hi1, he = hrmin[n], hexp[n]
            if nr < ncat - 1:
                if hi1 >= hb[nr + 1]:
                    fa = fv = 0.0
                else:
                    hL, hR = max(hi1, hb[nr]), hb[nr + 1]
                    eL, eR = np.exp(-(hL - hi1) / he), np.exp(-(hR - hi1) / he)
                    fa, fv = eL - eR, ((hL + he) * eL - (hR + he) * eR) / (hi1 + he)
            else:
                hL = max(hi1, hb[nr])
                eL = np.exp(-(hL - hi1) / he)
                fa, fv = eL, (hL + he) * eL / (hi1 + he)
            da[nr] += fa * ar2
            dv[nr] += fv * vr
            dvs[nr] += fv * vsr * fsnowrdg
    return da, dv, dvs


def test_F1_against_icepack_ridging(setup):
    """The ridging block alone (everything else off) against a numpy port of Icepack's ridge_itd,
    on closed-pack columns; ice volume is conserved and the net area change is -w dA."""
    _, p, _ = setup
    off = {k: False for k in ("A", "B", "F2", "C", "D", "E", "H1", "H2", "H2b", "H3", "H4")}
    blocks, q = scripted(p, ocean=False, F1=True, **off)
    assert [b.name for b in blocks] == ["ice_ridging"]
    a = np.array([[0.10, 0.25, 0.30, 0.20, 0.14], [0.02, 0.40, 0.30, 0.20, 0.07],
                  [0.30, 0.30, 0.20, 0.10, 0.05], [0.0, 0.5, 0.3, 0.1, 0.07]])
    h = np.array([[0.4, 1.0, 1.9, 3.3, 5.2], [0.3, 1.2, 2.0, 3.0, 6.0],
                  [0.2, 0.9, 1.8, 3.5, 4.8], [0.5, 1.1, 2.2, 3.9, 5.5]])
    hs = 0.1 * h
    bkg = {}
    for n in range(1, 6):
        bkg[nm.a(n)] = torch.tensor(a[:, n - 1:n])
        bkg[nm.v(n)] = torch.tensor((a * h)[:, n - 1:n])
        bkg[nm.vs(n)] = torch.tensor((a * hs)[:, n - 1:n])
    dx = {k: torch.zeros_like(x) for k, x in bkg.items()}
    dA = np.array([0.01, -0.02, 0.03, 0.01])
    for n in range(1, 6):
        dx[nm.a(n)][:, 0] = torch.tensor(dA / 5)
    y = TorchBalanceMimic(blocks, bkg, use_files=False).multiply(dx)
    for i in range(a.shape[0]):
        a0 = max(1 - a[i].sum(), 0.0)
        w = q["f1_w_max"] * min(max(1 - a0 / q["f1_a0_ref"], 0.0), 1.0)
        hh = np.where(a[i] > 0, h[i], 1.0)
        ra, rv, rvs = _ridge_numpy(a[i], hh, hs[i], w * dA[i])
        ra, rv, rvs = ra * (a[i] > 0), rv * (a[i] > 0), rvs * (a[i] > 0)
        ya = np.array([float(y[nm.a(n)][i, 0] - dx[nm.a(n)][i, 0]) for n in range(1, 6)])
        yv = np.array([float(y[nm.v(n)][i, 0]) for n in range(1, 6)])
        yvs = np.array([float(y[nm.vs(n)][i, 0]) for n in range(1, 6)])
        assert np.allclose(ya, ra, rtol=1e-5, atol=1e-7), (i, ya, ra)
        assert np.allclose(yv, rv, rtol=1e-5, atol=1e-7), (i, yv, rv)
        assert np.allclose(yvs, rvs, rtol=1e-5, atol=1e-7), (i, yvs, rvs)
        # float32 Jacobians: relative tolerances
        assert abs(yv.sum()) < 1e-5 * np.abs(yv).sum()                # volume conserved
        assert abs(ya.sum() + w * dA[i]) < 1e-5 * abs(w * dA[i]) + 1e-7      # net area removed
    assert float(y[nm.a(1)][0, 0] - dx[nm.a(1)][0, 0]) < 0            # thin ice ridges away


def test_F1_in_chain(setup):
    """F1 is off by default: with it on, the full chain still matches the reference and its
    adjoint is the transpose."""
    _, p, bkg = setup
    blocks, q = scripted(p, F1=True)
    m = TorchBalanceMimic(blocks, bkg, use_files=False)
    x, y = increment(bkg, seed=5), increment(bkg, seed=6)
    yr = reference.K(bkg, x, q)
    ym = m.multiply(x)
    for k in ("a", "v", "vs"):
        for n in range(1, q["ncat"] + 1):
            name = getattr(nm, k)(n)
            change = float((yr[name] - x[name]).abs().max())
            assert float((ym[name] - yr[name]).abs().max()) <= 1e-4 * change + 1e-9, name
    lhs, rhs = dot(reference.K(bkg, x, q), y), dot(x, m.multiply_ad(y))
    assert abs(lhs - rhs) <= 1e-5 * abs(lhs)
