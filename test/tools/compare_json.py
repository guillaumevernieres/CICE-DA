#!/usr/bin/env python3
"""Compare a value of two JSON summaries. Usage: compare_json.py <a.json> <b.json> <check> ...
A check is "key<=r" (a.key <= r * b.key) or "key>=r" (a.key >= r * b.key)."""
import json
import re
import sys

a = json.load(open(sys.argv[1]))
b = json.load(open(sys.argv[2]))
failed = 0
for check in sys.argv[3:]:
    m = re.match(r"^([A-Za-z0-9_]+)(<=|>=)(.+)$", check)
    key, op, r = m.group(1), m.group(2), float(m.group(3))
    x, y = float(a[key]), float(b[key])
    ok = x <= r * y if op == "<=" else x >= r * y
    print(f"{key}: {x:.6e} vs {y:.6e} (ratio {x / y:.4f}), {op} {r}: {'ok' if ok else 'FAILED'}")
    failed += 0 if ok else 1
sys.exit(1 if failed else 0)
