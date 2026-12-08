#!/usr/bin/env python
"""3D-FGAT with the physical balance: the var_24h/fgat case (same window, obs, model, Identity
linear model, 3 outer x 10 inner), with all 35 ice controls (a, v, vs, Ts, q, S, qs per category)
and B = K Sigma Sigma^T K^T, K = the ice-only TorchBalance blocks.

  make_fgat_balance.py <new run dir> [--config overrides.yaml]
"""
import argparse
import os
import shutil
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
from write_ice_balance_ts import export  # noqa: E402

V24 = "/scratch3/NCEPDEV/da/Guillaume.Vernieres/runs/ice-sensitivity/var_24h"
ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--config", default=None)
a = ap.parse_args()
run = os.path.abspath(a.run)
os.makedirs(os.path.join(run, "out"), exist_ok=True)

txt = open(os.path.join(V24, "fgat", "var.yaml")).read().replace(f"{V24}/fgat", run)
conf = yaml.safe_load(txt)
grad = yaml.safe_load(open(os.path.join(V24, "gradient_all", "var.yaml")))
cf = conf["cost function"]
cf["analysis variables"] = list(grad["cost function"]["analysis variables"])
stddev = grad["cost function"]["background error"]["saber outer blocks"][-1]
assert stddev["saber block name"] == "StdDev"

blocks, p = export(os.path.join(run, "emulators"), a.config, ocean=False)
tb = yaml.safe_load(open(os.path.join(run, "emulators", "torchbalance_blocks.yaml")))
outer = [stddev] + tb["saber outer blocks"]   # SABER: first listed = innermost
cf["background error"] = {"covariance model": "SABER",
                          "saber central block": {"saber block name": "ID"},
                          "saber outer blocks": outer}
with open(os.path.join(run, "var.yaml"), "w") as f:
    f.write("# 3D-FGAT of var_24h/fgat with the physical balance K (balance/), all ice controls\n")
    yaml.safe_dump(conf, f, sort_keys=False, width=110)
shutil.copy(os.path.join(V24, "fgat", "obsop_name_map.yml"), run)
print(f"{run}/var.yaml: StdDev + {len(outer) - 1} TorchBalance blocks, "
      f"{len(cf['analysis variables'])} analysis variables")
