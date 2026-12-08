#!/usr/bin/env python
"""Export the TorchScript emulators of the sea-ice / ice-ocean balance (one file per block and
output variable) and the matching SABER outer-block yaml.

  python scripts/write_ice_balance_ts.py --out emulators [--config config.yaml] [--ice-only]
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from icebalance import blocks as bl  # noqa: E402


def export(out, config=None, ocean=True, stddev=None, **over):
    p = bl.load_params(config, **over)
    blocks = bl.build_modules(bl.layout(p, ocean=ocean), p)
    os.makedirs(out, exist_ok=True)
    for b in blocks:
        for e in b.emulators:
            e.path = os.path.join(out, f"{b.name}__{e.tag}.ts")
            torch.jit.script(e.module).save(e.path)
    bl.write_yaml(blocks, os.path.join(out, "torchbalance_blocks.yaml"), stddev)
    return blocks, p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--ice-only", action="store_true", help="no ocean blocks (ice_var.x)")
    a = ap.parse_args()
    blocks, _ = export(a.out, a.config, ocean=not a.ice_only)
    n = sum(len(b.emulators) for b in blocks)
    print(f"{len(blocks)} TorchBalance blocks, {n} emulators -> {a.out}")
    for b in blocks:
        print(f"  {b.name:18s} {len(b.emulators):3d}: "
              + ", ".join(sorted({e.kind for e in b.emulators})))
