#!/usr/bin/env python
"""Export the TorchScript emulators of the sea-ice / ice-ocean balance (one file per block and
output variable) and the matching SABER outer-block yaml.

  python scripts/write_ice_balance_ts.py --out emulators [--config config.yaml] [--ice-only]
  python scripts/write_ice_balance_ts.py --single --out <dir>   # one TorchBalance instance:
      one file per row of K (icebalance/single.py) and the surface-emulator yaml fragment
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from icebalance import blocks as bl  # noqa: E402
from icebalance import single  # noqa: E402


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


def export_single(out, config=None, ocean=True, **over):
    p = bl.load_params(config, **over)
    rows, columns = single.group_columns(single.build_rows(p, ocean=ocean), p)
    os.makedirs(out, exist_ok=True)
    for r in rows:
        r["path"] = os.path.join(out, f"k_row__{single.tag(r['output'])}.ts")
        torch.jit.script(r["module"]).save(r["path"])
    for c in columns:
        c["path"] = os.path.join(out, f"k_col__{c['output'][0]}.ts")
        torch.jit.script(c["module"]).save(c["path"])
    single.write_fragment(rows, os.path.join(out, "torchbalance_k_ice.yaml"), columns)
    return rows, columns, p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--ice-only", action="store_true", help="no ocean blocks (ice_var.x)")
    ap.add_argument("--single", action="store_true", help="one TorchBalance instance, a row per file")
    a = ap.parse_args()
    if a.single:
        rows, columns, _ = export_single(a.out, a.config, ocean=not a.ice_only)
        print(f"one TorchBalance instance: {len(rows)} surface rows, {len(columns)} vertical "
              f"(layer) rows -> {a.out}")
        sys.exit(0)
    blocks, _ = export(a.out, a.config, ocean=not a.ice_only)
    n = sum(len(b.emulators) for b in blocks)
    print(f"{len(blocks)} TorchBalance blocks, {n} emulators -> {a.out}")
    for b in blocks:
        print(f"  {b.name:18s} {len(b.emulators):3d}: "
              + ", ".join(sorted({e.kind for e in b.emulators})))
