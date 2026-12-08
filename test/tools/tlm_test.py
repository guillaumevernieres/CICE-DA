#!/usr/bin/env python3
"""Tests of the linear model (IceLinearModel) on the test grid.

  tlm_test.py setup <forecast yaml> <dir>
      <dir>/pert.nc: make_state_perturbation.py of the forecast's initial condition;
      <dir>/tlm.yaml: ice_tlm_test.x over 4 h on the forecast's geometry, initial condition and
      model, with that perturbed state (perturbation is a state: true) and the i-JEDI adapter,
      transport TL only (column physics: none); <dir>/tlm_icepack.yaml: the same with Icepack's
      column physics TL (column physics: icepack);
      <dir>/representer.yaml: ice_representer.x, M'e of the category-1 area at the end of 4 h.
  tlm_test.py check <dir> [name]
      <name>.json (tlm): no failure (adjoint, gradient and adapter adjoint tests), and the TL against the
      nonlinear model (full, and with frozen velocities) explains at least persistence's
      fraction of the area, volumes, Tsfcn, sice and qsno at the end of the window.
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def linear_model(physics):
    return f"linear model:\n  column physics: {physics}\n"


def setup(fc_yaml, d):
    os.makedirs(d, exist_ok=True)
    s = open(fc_yaml).read()
    m = re.search(r"\n  io:\n(?:    .*\n)*?    datapath: (.*)\n    restart_file: (.*)\n", s)
    ic = os.path.join(m.group(1).strip(), m.group(2).strip())
    subprocess.run([sys.executable, os.path.join(HERE, "make_state_perturbation.py"), ic,
                    os.path.join(d, "pert.nc")], check=True)
    head = s[:s.index("\nforecast length:")] + "\nwindow length: PT4H\n"
    for name, physics in (("tlm", "none"), ("tlm_icepack", "icepack")):
        open(os.path.join(d, f"{name}.yaml"), "w").write(head + linear_model(physics) + f"""perturbation:
  io:
    filetype: cice
    datapath: {d}
    restart_file: pert.nc
perturbation is a state: true
repair members: true
jedi adapter: true
output: {d}/{name}.json
""")
    base = head + linear_model("none")
    open(os.path.join(d, "representer.yaml"), "w").write(base + f"""impulse:
  variable: aicen
  category: 1
output directory: {d}/representer
""")


def check(d, name="tlm"):
    js = json.load(open(os.path.join(d, f"{name}.json")))
    ok = js["failures"] == 0
    print(f"{name}: adjoint test {js['adjoint test']:.3g}, gradient test {js['gradient test'][-1]},"
          f" i-JEDI adapter adjoint test {js['adapter adjoint test']:.3g}")
    for target in ("nonlinear", "nonlinear frozen velocities"):
        for f in ("aicen", "vicen", "vsnon", "Tsfcn", "sice", "qsno"):
            tl, pers = js[target][f]
            print(f"{name}: {target}: {f} explained, TL {tl:.3f}, persistence {pers:.3f}")
            ok &= tl >= pers - 0.01
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1] == "setup":
        setup(sys.argv[2], sys.argv[3])
        sys.exit(0)
    if sys.argv[1] == "check":
        sys.exit(check(*sys.argv[2:4]))
    sys.exit(f"tlm_test.py: unknown command {sys.argv[1]}")
