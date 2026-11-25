#!/usr/bin/env python3
"""Check values of a JSON summary. Usage: check_json.py <file.json> <check> [<check> ...]
A check is "key<=value", "key>=value" or "|key|<=value"; nested keys with dots (final.area)."""
import json
import re
import sys

data = json.load(open(sys.argv[1]))


def get(key):
    x = data
    for k in key.split("."):
        x = x[k]
    return float(x)


failed = 0
for check in sys.argv[2:]:
    m = re.match(r"^(\|)?([A-Za-z0-9_.]+)(\|)?(<=|>=)(.+)$", check)
    key, op, ref = m.group(2), m.group(4), float(m.group(5))
    x = abs(get(key)) if m.group(1) else get(key)
    ok = x <= ref if op == "<=" else x >= ref
    print(f"{check:40s} value {x:.6e}  {'ok' if ok else 'FAILED'}")
    failed += 0 if ok else 1
sys.exit(1 if failed else 0)
