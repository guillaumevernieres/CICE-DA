"""K as one TorchBalance instance (single.py): one emulator per row, each the composite Jacobian
with respect to the unbalanced controls, equals the chain of blocks.layout()."""
import pytest
import torch

import synthetic as syn
from icebalance import blocks as bl
from icebalance import single
from icebalance.saber_mimic import SingleBlockMimic, TorchBalanceMimic


@pytest.fixture(scope="module")
def setup():
    p = bl.load_params()
    rows = single.build_rows(p)
    surf, cols = single.group_columns(rows, p)
    bkg = syn.background(200, seed=4)
    chain = TorchBalanceMimic(bl.build_modules(bl.layout(p), p), bkg)
    return p, rows, surf, cols, bkg, chain


def _worst(y1, y2, dx):
    w = 0.0
    for k in y1:
        s = (y1[k] - dx[k]).abs().max().item()
        if s > 0:
            w = max(w, (y1[k] - y2[k]).abs().max().item() / s)
        else:
            assert (y2[k] - dx[k]).abs().max().item() == 0.0, k
    return w


def test_rows(setup):
    p, rows, surf, cols, _, _ = setup
    assert len(rows) == 5 * 3 + 5 + 5 + 5 * p["nilyr"] + 2
    assert len(surf) == 27 and len(cols) == 5
    for c in cols:   # the layer column reads Ts, a, vi, vs (broadcast) and S (diagonal)
        assert any("salinity" in w for w in c["wrt"])
        assert any("surface_temperature" in w for w in c["wrt"])


def test_single_rows_equal_chain(setup):
    _, rows, _, _, bkg, chain = setup
    dx = syn.increment(bkg)
    assert _worst(chain.multiply(dx), SingleBlockMimic(rows, bkg).multiply(dx), dx) < 1e-5


def test_layer_columns_equal_chain(setup):
    _, _, surf, cols, bkg, chain = setup
    dx = syn.increment(bkg, seed=2)
    y = SingleBlockMimic(surf, bkg, columns=cols).multiply(dx)
    assert _worst(chain.multiply(dx), y, dx) < 1e-5


def test_single_adjoint(setup):
    _, _, surf, cols, bkg, _ = setup
    m = SingleBlockMimic(surf, bkg, columns=cols)
    dx, dy = syn.increment(bkg, seed=5), syn.increment(bkg, seed=6)
    lhs, rhs = syn.dot(m.multiply(dx), dy), syn.dot(dx, m.multiply_ad(dy))
    assert abs(lhs - rhs) <= 1e-10 * abs(lhs)


def test_scripted_files(setup, tmp_path):
    import write_ice_balance_ts as w
    p, _, _, _, bkg, chain = setup
    surf, cols, _ = w.export_single(str(tmp_path))
    dx = syn.increment(bkg, seed=7)
    y = SingleBlockMimic(surf, bkg, use_files=True, columns=cols).multiply(dx)
    assert _worst(chain.multiply(dx), y, dx) < 1e-5
