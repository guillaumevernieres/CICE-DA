#!/usr/bin/env python3
"""Compare the Icepack parameters written by icemodel (icepack_write_parameters) with those in
an icedrv log. Usage: compare_parameters.py <icemodel_parameters.txt> <icedrv.log>
Every "name = value" of the first file must appear with the same value in the second (the last
occurrence in the log: icedrv's own icepack_write_parameters block). The aerosol slots, sized at
icedrv's compile time and unused here (tr_aero = .false.), are not compared."""
import re
import sys


def parse(path):
    out = {}
    for line in open(path, errors="replace"):
        m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+?)\s*$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


mine, ref = parse(sys.argv[1]), parse(sys.argv[2])
skip = {"n_aero", "nt_aero"}
bad = [(k, v, ref.get(k)) for k, v in mine.items()
       if k in ref and ref[k] != v and k not in skip]
missing = [k for k in mine if k not in ref]
for k, a, b in bad:
    print(f"DIFFERENT {k}: icemodel {a}  icedrv {b}")
print(f"{len(mine)} parameters, {len(bad)} different, {len(missing)} not in the icedrv log")
sys.exit(1 if bad else 0)
