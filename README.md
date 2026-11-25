# ice-model

A CICE-like sea-ice forecast model on the i-JEDI MOM6 geometry:

- **Column physics:** Icepack, unmodified, as a library (`external/icepack`, pinned at
  43ead56380bf11ecad66f165dcd736ed0c278763). It runs on every wet point of the i-JEDI MOM6
  unstructured mesh.
- **Momentum, rheology and transport:** this repository's own code, following CICE's equations
  and parameters but not its code. Velocities are on CICE's B grid. The rheology is free drift or
  mEVP, the transport is first-order upwind, and ridging is driven by the model's strain rates.
- **I/O:** reads and writes CICE restarts. The forcing comes from the 3-hourly CICE history files.
- **Interface:** `icemodel::IceModel` has the interface of `ijedi::Model`.

The plan is in the design document. Progress and results are in `docs/validation.md`, and what
is needed from i-JEDI is in `docs/ijedi-wishlist.md`.

## Layout

```text
src/core/    no oops, no i-JEDI: mesh, state, Icepack bridge, forcing, dynamics, transport,
             stepper, diagnostics
src/ijedi/   i-JEDI adapters: mesh from GeometryMOM6, State mapping, CICE restart I/O,
             history forcing reader, IceModel (+ oops::Parameters)
src/mains/   ice_forecast.x
test/        core unit tests, driver tests on the i-JEDI test grid, tools
docs/        validation log, i-JEDI wishlist
```

## Build

```bash
git submodule update --init
./build.sh [build_dir]       # IJEDI_BUILD=<i-JEDI bundle build>, NJOBS=<make -j>
cd build && ctest            # inside a compute allocation
```

## Run

```bash
mpiexec -n <LAYOUT[0]*LAYOUT[1]> build/bin/ice_forecast.x config.yaml
```

See `test/testinput/forecast.yaml.in` for a complete configuration.

## Grid conventions

- **U points:** U(i, j) is the NE corner of T(i, j), the quad whose SW node is (i, j). It is
  stored on node (i, j), so a U field is a node field: same layout as the restart, and its halo
  exchange is the node halo exchange.
- **Tripole fold:** the right half of the fold row is minus its left twin. Seam points are zero.
- **Frame:** velocities are in the grid (i, j) frame, as in the restart.
