"""The chain of TorchBalance outer blocks and the emulators in each.

SABER's OuterBlockChain applies the outer blocks of the yaml list from the last (innermost, next
to StdDev) to the first in the forward direction, and in list order in the adjoint, so
K = K_first ... K_last. Inside a block every Jacobian reads the increment as it entered the block
(TorchBalance::multiply works on a copy), one emulator writes one output variable at one level.
"""
import os
from dataclasses import dataclass, field
from typing import List, Tuple

import yaml

from . import names as nm
from .constants import DEFAULTS, HIN_MAX, NCAT, NILYR


def load_params(path=None, **over):
    p = dict(DEFAULTS)
    p["nilyr"] = NILYR
    p["ncat"] = NCAT
    if path:
        with open(path) as f:
            p.update(yaml.safe_load(f) or {})
    p.update(over)
    return p


@dataclass
class Emulator:
    kind: str
    cat: int
    layer: int
    inputs: List[Tuple[str, int]]   # (name, level) of every background input, unique names
    output: Tuple[str, int]
    wrt: List[str]
    path: str = ""
    module: object = None

    @property
    def tag(self):
        lvl = f"_l{self.output[1] + 1}" if self.output[1] else ""
        return f"{self.output[0]}{lvl}"


@dataclass
class Block:
    name: str
    emulators: List[Emulator] = field(default_factory=list)

    def active_variables(self):
        out = []
        for e in self.emulators:
            for v in [e.output[0]] + e.wrt:
                if v not in out:
                    out.append(v)
        return out


def name_lists(ncat):
    return {"a": [nm.a(n) for n in range(1, ncat + 1)], "v": [nm.v(n) for n in range(1, ncat + 1)],
            "vs": [nm.vs(n) for n in range(1, ncat + 1)],
            "ts": [nm.ts(n) for n in range(1, ncat + 1)],
            "q": [nm.q(n) for n in range(1, ncat + 1)], "s": [nm.s(n) for n in range(1, ncat + 1)],
            "qs": [nm.qs(n) for n in range(1, ncat + 1)], "sst": [nm.SST], "sss": [nm.SSS]}


def layout(p, ocean=True):
    """Blocks in SABER's yaml order, which is the order K applies them in: OuterBlockChain builds
    the chain from the last-listed (outermost) block inward and its forward multiply applies the
    first-listed block first. So the list starts with A/B and ends with the ocean, and StdDev
    goes before all of them (innermost, next to the central block): B = K S C S^T K^T with
    K = K_last ... K_first."""
    ncat, nilyr = p["ncat"], p["nilyr"]
    cats = range(1, ncat + 1)
    A = [(nm.a(n), 0) for n in cats]
    V = [(nm.v(n), 0) for n in cats]
    VS = [(nm.vs(n), 0) for n in cats]
    ocn = [(nm.SST, 0), (nm.SSS, 0)]
    blocks = []

    if ocean and p["H3"]:
        blocks.append(Block("ocean_freezing", [
            Emulator("H3_sst", 0, 0, A + ocn, (nm.SST, 0), [nm.SSS])]))
    if ocean and (p["H1"] or p["H2"] or p["H4"]):
        b = Block("ocean_surface")
        if p["H1"]:
            b.emulators.append(Emulator("H1_sst", 0, 0, A + ocn, (nm.SST, 0), [x for x, _ in A]))
        if p["H2"]:
            b.emulators.append(Emulator("H2_sss", 0, 0, V + ocn, (nm.SSS, 0), [x for x, _ in V]))
        if p["H4"]:
            b.emulators.append(Emulator("H4_ssh", 0, 0, V + VS, (nm.SSH, 0),
                                        [x for x, _ in V + VS]))
        blocks.append(b)
    if p["D"] or p["E"] or (ocean and p["H2b"]):
        for k in range(nilyr, 0, -1):
            b = Block(f"ice_layer_{k}")
            if p["D"] or p["E"]:
                for n in cats:
                    wrt = []
                    if p["D"]:
                        wrt += [nm.ts(n), nm.a(n), nm.v(n), nm.vs(n)]
                    if p["E"]:
                        wrt += [nm.s(n)]
                    b.emulators.append(Emulator(
                        "DE_q", n, k, [(nm.a(n), 0), (nm.v(n), 0), (nm.vs(n), 0), (nm.ts(n), 0),
                                       (nm.q(n), k - 1), (nm.s(n), k - 1)], (nm.q(n), k - 1), wrt))
            if ocean and p["H2b"]:
                b.emulators.append(Emulator(
                    "H2b_sss", 0, k, A + V + [(nm.s(n), k - 1) for n in cats], (nm.SSS, 0),
                    [nm.s(n) for n in cats]))
            blocks.append(b)
    if p["D"]:
        blocks.append(Block("ice_snow", [
            Emulator("D_qs", n, 0, [(nm.a(n), 0), (nm.v(n), 0), (nm.vs(n), 0), (nm.ts(n), 0)],
                     (nm.qs(n), 0), [nm.ts(n), nm.a(n), nm.v(n), nm.vs(n)]) for n in cats]))
    if p["C"]:
        blocks.append(Block("ice_surface", [
            Emulator("C_ts", n, 0, [(nm.a(n), 0), (nm.v(n), 0), (nm.vs(n), 0), (nm.ts(n), 0)],
                     (nm.ts(n), 0), [nm.a(n), nm.v(n), nm.vs(n)]) for n in cats]))
    if p["F2"]:
        b = Block("ice_itd")
        for n in cats:
            nb = [j for j in (n - 1, n, n + 1) if 1 <= j <= ncat]
            wrt = [nm.a(j) for j in nb] + [nm.v(j) for j in nb]
            for kind, out in (("F2_a", nm.a(n)), ("F2_v", nm.v(n)), ("F2_vs", nm.vs(n))):
                b.emulators.append(Emulator(kind, n, 0, A + V + VS, (out, 0), list(wrt)))
        blocks.append(b)
    if p["F1"]:
        b = Block("ice_ridging")
        for n in cats:
            for kind, out in (("F1_a", nm.a(n)), ("F1_v", nm.v(n)), ("F1_vs", nm.vs(n))):
                b.emulators.append(Emulator(kind, n, 0, A + V + VS, (out, 0), [x for x, _ in A]))
        blocks.append(b)
    if p["A"] or p["B"]:
        b = Block("ice_area_volume")
        for n in cats:
            if p["A"]:
                b.emulators.append(Emulator("A_v", n, 0, [(nm.a(n), 0), (nm.v(n), 0)],
                                            (nm.v(n), 0), [nm.a(n)]))
            wrt = ([nm.a(n)] if p["A"] else []) + ([nm.v(n)] if p["B"] else [])
            b.emulators.append(Emulator("AB_vs", n, 0,
                                        [(nm.a(n), 0), (nm.v(n), 0), (nm.vs(n), 0)],
                                        (nm.vs(n), 0), wrt))
        blocks.append(b)
    return blocks[::-1]   # built outermost-first above; SABER lists the first-applied first


def build_modules(blocks, p):
    """Instantiate the (unscripted) emulator modules."""
    from .emulators import IceBalanceEmulator
    names = name_lists(p["ncat"])
    for b in blocks:
        for e in b.emulators:
            e.module = IceBalanceEmulator(e.kind, e.cat, e.layer, [x for x, _ in e.inputs],
                                          [lv for _, lv in e.inputs], e.output[0], e.output[1],
                                          names, p, HIN_MAX)
    return blocks


def write_yaml(blocks, path, stddev_conf=None):
    """The SABER outer blocks: StdDev (innermost), then the TorchBalance blocks in the order
    they are applied."""
    out = [stddev_conf] if stddev_conf is not None else []
    for b in blocks:
        out.append({"saber block name": "TorchBalance",
                    "active variables": b.active_variables(),
                    "surface emulators": [{"name": e.output[0], "path": os.path.abspath(e.path),
                                           "jacobian wrt": list(e.wrt)} for e in b.emulators]})
    with open(path, "w") as f:
        f.write("# TorchBalance outer blocks of the sea-ice / ice-ocean physical balance, in the\n"
                "# order SABER applies them (first listed = innermost, applied first after the\n"
                "# central block and StdDev). Put StdDev before them.\n")
        yaml.safe_dump({"saber outer blocks": out}, f, sort_keys=False, width=100)
