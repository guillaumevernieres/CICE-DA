#!/usr/bin/env python3
"""Relative changes of the budgets in a driver budget file, appended to it as "change".
Usage: budget_change.py <budget.json>"""
import json
import sys

b = json.load(open(sys.argv[1]))
b["change"] = {k: (b["final"][k] - b["initial"][k]) / b["initial"][k]
               for k in ("area", "ice_volume", "snow_volume", "salt", "enthalpy")
               if b["initial"][k] != 0}
json.dump(b, open(sys.argv[1], "w"), indent=1)
print(json.dumps(b["change"], indent=1))
