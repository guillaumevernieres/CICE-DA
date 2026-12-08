# ice-model

A CICE-like sea-ice forecast model on the i-JEDI MOM6 geometry:

- **Column physics:** Icepack, unmodified, as a library (`external/icepack`, pinned at
  43ead56380bf11ecad66f165dcd736ed0c278763). It runs on every wet point of the i-JEDI MOM6
  unstructured mesh that has ice or can freeze; the others skip the Icepack calls, with the same
  result.
- **Momentum, rheology and transport:** this repository's own code, following CICE's equations
  and parameters but not its code. Velocities are on CICE's B grid. The rheology is free drift or
  mEVP, the transport is first-order upwind or MPDATA (`transport: mpdata`), and ridging is
  driven by the model's strain rates.
- **I/O:** reads and writes CICE restarts. The forcing comes from the 3-hourly CICE history files.
- **Interface:** `icemodel::IceModel` has the interface of `ijedi::Model`.

The plan is in the design document. Progress and results are in `docs/validation.md`, and what
is needed from i-JEDI is in `docs/ijedi-wishlist.md`.

## Layout

```text
src/core/    no oops, no i-JEDI: IceStepper (the model step) and IceConfig (its settings)
  grid/        mesh on the MOM6 grid, subgrid decomposition, node redistribution
  state/       prognostic state, diagnostics
  column/      Icepack columns and the Fortran bridge
  forcing/     forcing records, subgrid forcing
  dynamics/    dynamics step, free drift, mEVP rheology, strain rates
  transport/   upwind and MPDATA transport
  tangent/     upwind TL/AD
  util/        calendar, namelist parser, timers
src/ijedi/   i-JEDI adapters: mesh from GeometryMOM6, State mapping, CICE restart I/O,
             history forcing reader, IceModel (+ oops::Parameters)
src/mains/   ice_forecast.x, ice_tlm_test.x, ice_representer.x, ice_var.x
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
export OMP_NUM_THREADS=2 I_MPI_PIN_DOMAIN=omp   # the loops over columns and cells are threaded
mpiexec -n <LAYOUT[0]*LAYOUT[1]> build/bin/ice_forecast.x config.yaml
```

At the end of the run the log has the wall time of each phase of the step (min, mean and max
over the tasks).

The model can run on an ice subgrid, which is about 3 times faster on the 1/4° grid:

```yaml
model:
  subgrid: {enabled: true, fringe: 8, freezing margin: 1.0}
```

At initialize it keeps the cells with ice, the open ocean that may freeze (frzmlt > 0, or sst
within `freezing margin` K of freezing), and `fringe` ocean cells around them. It spreads them
evenly over the tasks. The other cells keep their values, and the restarts are on the full grid.
The log warns if ice comes within 3 cells of the subgrid's edge (the fringe must be more than 3
cells; widen it) or if the ocean gives freezing potential outside the subgrid. See
docs/validation.md, M8.

See `test/testinput/forecast.yaml.in` for a complete configuration.

### Linear model (tangent linear and adjoint)

`IceLinearModel` (`src/ijedi`) is the split linearization over a window: per model step the
transport TL with the trajectory's velocities (`UpwindTL`), then the column physics TL. The column
physics TL is `column physics: none` (the transport TL alone) or `icepack`: the TL and adjoint of
Icepack's column physics on the trajectory's branches, from a tape recorded with the trajectory.
So far the vertical thermodynamics of each category (`thermo_vertical`, mushy, stage 2),
`add_new_ice` and `lateral_melt` (stage 1), see `docs/validation.md`; `linear_itd` and ridging
are still the identity. `IceTlm` gives it the
interface of `ijedi::LinearModel` (see `docs/ijedi-wishlist.md`, #7). `ice_tlm_test.x` runs the
trajectory and the tests:

```yaml
window length: PT6H
linear model:
  column physics: none
perturbation: {io: {...}}       # optional: the TL against the nonlinear model
perturbation is a state: true   # optional: d = the (repaired) state minus the initial condition
check hours: [1, 6, 24]         # optional: regime scores (pack, edge; north, south) at these hours
jedi adapter: true              # optional: IceTlm on ijedi::Increments
output: tlm.json
```

plus `geometry`, `initial condition` and `model` as for `ice_forecast.x`.
`test/tools/make_state_perturbation.py` makes a perturbed state of a restart (more ice and snow
volume, colder and saltier ice) and `test/tools/tlm_test.py` the test-grid case.
`ice_representer.x` computes the adjoint sensitivity Mᵀe of an impulse at the end of a window
(`impulses: [{variable: aicen, category: 1, select: area|speed}]`), and
`test/tools/plot_representer.py` draws it.

### 4D-Var (oops, i-JEDI)

`ice_var.x var|hofx|errortoolbox <yaml>` runs oops' applications on `ijedi::Traits`, as i-JEDI's
`ijedi.x`, with the ice model added to oops' factories of those Traits (nothing in i-JEDI is
changed, `src/ijedi/OopsIceModel.h`):
- `model: {name: IceModel, ...}` (the nonlinear model) and `linear model: {name: IceTLM, model:
  ..., linear model: ..., window length: ...}` (IceTlm);
- the VADER recipe `SeaIceAreaFraction_A` (sea_ice_area_fraction = Σ aicen) for concentration
  obs, through `vader custom cookbook` and the Identity operator;
- the io `cice gather`: the cice io with the restart writer of this repository (wishlist #1).

The control variables can be a subset of the State (e.g. aicen, vicen, vsnon): IceTlm carries
the other variables in a hidden increment over the window. Since oops runs the model several
times (outer loop, final evaluation), `IceModel::initialize` restarts the model from the State
it is given each time. `model: {repair initial state: {enabled: true}}` makes an analysis one
Icepack can step (bounds, volume and tracers of new ice, categories moved to the category of
their thickness: `src/core/state/StateRepair.h`).

`test/tools/make_var_case.py <forecast yaml> <dir> --obs name=file[:passive] ...` writes a case
(B: univariate diffusion and parametric standard deviations; calibration and 4D-Var yaml; the
analysis and increment files), and `test/tools/var_diagnostics.py <dir>` its diagnostics
(departures, minimization, adjoint tests, increments, figures). `runs/var/20261015_18` is the
first cycle (docs/validation.md, "4D-Var: first cycle").

## Grid conventions

- **U points:** U(i, j) is the NE corner of T(i, j), the quad whose SW node is (i, j). It is
  stored on node (i, j), so a U field is a node field: same layout as the restart, and its halo
  exchange is the node halo exchange.
- **Tripole fold:** the right half of the fold row is minus its left twin. Seam points are zero.
- **Frame:** velocities are in the grid (i, j) frame, as in the restart.
