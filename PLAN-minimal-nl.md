# Minimal nonlinear-forecast branch of ice-model, run by i-JEDI's forecast application

## Context
`main` (7dd76ed) mixes the nonlinear sea-ice model with the DA work: TL/AD of Icepack and of the transport, IceTlm, 4D-Var, displacement, balance, the State += hook and many case/plot tools. The aim is a clean, minimal branch that only runs the nonlinear model. Later it will be run by **oops::Forecast<ijedi::Traits>** through i-JEDI's model factory (i-JEDI `origin/feature/model-factory`, 712f7a1). The DA pieces will be added back one at a time later (todo list below).

Findings that shape the plan:
- The i-JEDI `develop` branch, and so `feature/model-factory`, **already has the #9 fix upstream**: compact gidx, the GHOST flag, and the node field `ijedi_grid_index` with `ijedi::gridIndex(fs)` in `Io/utils/GridIndex.h`. So i-JEDI needs no local change. The only adaptation is on the ice-model side: `IceMeshFromGeometry` uses `mom6.activeFlatIndex()`, which only exists in the local ww3 i-JEDI.
- #8 (displacement metadata) and #11 (State post-increment hook) are no longer needed. #7 (no model registration) is solved by the model factory.
- `IceModel` already has the `oops::interface::Model<Traits, IMPL>` interface: ctor(Geometry, Config), initialize, step(State, ModelAuxControl), finalize, timeResolution, variables, print.
- oops' StateWriter writes only the State, so a new ice io (`cice restart`) writes the complete restart (decision below).
- A standalone i-JEDI build recipe that runs against the gdas.cd dependencies already exists: `ice-model/ijedi-indexed-io-build/build.sbatch` with `drop_missing_includes.cmake` and `shim_include/`.

## Decisions (agreed)
- Branch from `main` and strip the DA code. Keep mEVP, MPDATA, the ice subgrid and the initial-state repair (without the first-guess hook).
- Port main's uncommitted forecast changes: the restart writer where task 0 writes every block, and the `writeFullRestart` logic. Leave out `output restart` at finalize and `make_var_case.py`.
- Restarts go through an ice io `cice restart`, registered in i-JEDI's io factory.
- Keep the M1 icedrv test, the mesh check, the rotation tests, the unit tests and the 1/4-degree cycle tools.

## Step 1: i-JEDI worktree and build
- `git -C ice-model/i-jedi worktree add ../../ijedi-model-factory -b feature/model-factory origin/feature/model-factory`, which gives `/scratch3/NCEPDEV/da/Guillaume.Vernieres/sandboxes/ijedi-model-factory`. It needs no source change.
- Build dir `sandboxes/ijedi-model-factory-build`: copy `build.sbatch`, `drop_missing_includes.cmake` and `shim_include/` from `ijedi-indexed-io-build`, point `SRC` at the new worktree, and `sbatch --parsable`.
- Check: run its `ijedi_forecast_mom6_persistence` ctest with sbatch.

## Step 2: ice-model worktree
`git worktree add ../ice-model-nl -b minimal-nl main`, which gives `/scratch3/NCEPDEV/da/Guillaume.Vernieres/sandboxes/ice-model-nl`, then `git submodule update --init` (external/icepack). Apply the uncommitted CiceRestartWriter change from main's working tree (`git diff main -- src/ijedi/CiceRestartWriter.*` applied as a patch).

## Step 3: remove the DA code
- **Delete**: `balance/`, `docs/ice-balance-new-ice-and-displacement.md`, `src/core/column/icepack_tl*.F90`, `src/core/tangent/`, `src/core/transport/Displacement.*`, `src/ijedi/{IceLinearModel,IceTlm,OopsIceModel,SeaIceAreaFraction,IoCiceGather}.*`, `src/mains/{ice_tlm_test,ice_representer,ice_var}.cc`, `test/core/test_icepack_tl*.cc`, `test/mains/icemodel_transport_tl.cc`, `test/testinput/transport_tl.yaml.in`, and every test/tool that only serves TL, var or balance.
- **Icepack unmodified again**: [external/CMakeLists.txt](external/CMakeLists.txt) goes back to the plain glob, like 5e31c02: no `icepack_expose`, no hooks file. In [icepack_bridge.F90](src/core/column/icepack_bridge.F90), drop the `icemodel_icepack_tl` use, the `tl_*` calls, `icb_tl_nl_column` and the linear_itd test entry. Replace `therm2_column` with the `icepack_step_therm2` call from `git show 5e31c02:src/core/icepack_bridge.F90`. M1 against icedrv proves the results do not change.
- **IceStepper** ([IceStepper.h](src/core/IceStepper.h)/.cc): drop `Part`, `VelocityMode` record/replay, `record_`, `recordedVelocities`, `recordDynamics/replayDynamics`. Also drop `Upwind::displace` and the transport `record` argument if nothing else uses them.
- **IceModel** ([IceModel.h](src/ijedi/IceModel.h)/.cc): drop displacement (`dmap_`, `displacer_`, `displace`, `firstStep_`), the post-increment hook (`hookSet_`, `repairFieldSet`), and `workState/restartWork/stepWork/setVelocityMode/stepper/config` (they only served ice_tlm_test). Keep `repair()` at initialize.
- **IceModelParameters**: drop `displacement` and `repair.first guess`. Add the keys that move here from the driver: `check mesh` (bool, checked at initialize) and `budget file` (JSON written at finalize, plus the `Log::test` budget line). `restart` becomes required, because the model no longer sees the initial condition.
- **CMake**: [CMakeLists.txt](CMakeLists.txt) stops finding ioda, ufo, saber and mgbflib. [src/CMakeLists.txt](src/CMakeLists.txt) drops the removed sources and executables.

## Step 4: run through oops::Forecast and the model factory
- `src/ijedi/IceMeshFromGeometry.cc`: replace `&mom6.activeFlatIndex()` with the flat index taken from `ijedi::gridIndex(geom.functionSpace())` (node field `ijedi_grid_index`). Adapt the `IceMesh` argument if it expects one value per active point rather than per node. `IceMesh` and `NodeRedistribution` keep the flat index internally, as they do today.
- New `src/ijedi/IoCiceRestart.{h,cc}`, which replaces IoCiceGather. It derives from `ijedi::IoCICE`, so reads stay IoCICE's. Its parameters are IoCICEParameters plus `template` (default: the model's `restart` file). On write:
  - takes the running IceModel from a small registry: IceModel registers `this` in its ctor and unregisters in its dtor;
  - builds the file name from `restart_file` and the model's valid time with `formatTime` (e.g. `iced.%Y-%m-%d-%s.nc`);
  - rank 0 copies the template, then a barrier;
  - `CiceRestartWriter` writes the State fields, then `IceModel::writeRestart(io)` writes the model's own variables. This is main's uncommitted `writeFullRestart` moved here.
- New `src/ijedi/RegisterIceModel.{h,cc}`: `registerIceModel()` adds `oops::ModelMaker<ijedi::Traits, oops::interface::Model<ijedi::Traits, IceModel>>("IceModel")` and `ijedi::IoMaker<IoCiceRestart>("cice restart")`.
- `src/mains/ice_forecast.cc` shrinks to about 15 lines: `oops::Run`, `registerIceModel()`, `oops::Forecast<ijedi::Traits>`.
- [test/testinput/forecast.yaml.in](test/testinput/forecast.yaml.in), oops Forecast layout:
  - `model: {name: IceModel, tstep, ..., restart: {datapath, restart_file}, check mesh, budget file}`;
  - an explicit `initial condition.state variables` list (the StateMapper names);
  - `output: {frequency: @LENGTH@, io: {filetype: cice restart, datapath: @OUT@, restart_file: @NAME@.%Y-%m-%d-%s.nc}}`;
  - drop `write initial` (PostTimer writes at t0 by default; M0 relies on that with length PT0S).
  - Update the rotation YAMLs and `make_cycle_yaml.py` the same way.
- `env/ursa.intel.sh` and [build.sh](build.sh): use the gdas.cd modules (`GDAS/ursa.intel`) and the gdas.cd build-tree dependencies plus `IJEDI_BUILD=sandboxes/ijedi-model-factory-build`, with `drop_missing_includes.cmake` copied into `cmake/` and passed as `CMAKE_PROJECT_INCLUDE`.

## Step 5: tests, tools, docs
- **ctests kept**:
  - unit: namelist_calendar, forcing;
  - M1 icedrv (columns, summer and winter);
  - test data setup;
  - M0 round trip (1 and 6 tasks);
  - M1 grid decomposition;
  - M3 conservation, decomposition and rotation;
  - M4 mEVP;
  - M7 MPDATA and zonal accuracy;
  - M8 subgrid;
  - restart continuation, renamed from `icemodel_tl_restart_continuation` because it is a nonlinear test;
  - `icemodel_mesh_check.x` and `icemodel_rotation.x`. Port both to the gridIndex numbering.
- **test/tools kept**: the scripts these tests call, plus the cycle set (`make_cycle_yaml`, `compare_cycle`, `summarize_cycles`, `plot_cycle`) and the scripts they import. Delete the rest (a grep of the kept CMake and scripts decides).
- **Docs**:
  - README: build, run and the YAML layout;
  - `docs/validation.md`: keep M0–M8 and cut the DA sections;
  - `docs/ijedi-wishlist.md`: #7 and #9 are resolved upstream or on model-factory; drop #8, #10, #11; keep #1–#5.
  - New `docs/todo.md` with the reintroduction order, taken from main@7dd76ed:
    1. Icepack column TL/AD (icepack_expose, hooks, `icepack_tl*`, bridge recording)
    2. transport TL/AD (UpwindTL)
    3. IceTlm/IceLinearModel through a LinearModel factory
    4. displacement and its TL/AD
    5. ice var app, then the first-guess repair hook
    6. balance

## Verification (everything runs through sbatch; no MPI on the login node)
1. i-JEDI: `ijedi_forecast_mom6_persistence` passes.
2. ice-model: configure and `make -j 8` on the login node, then the full `ctest` in one sbatch job (`--ntasks=12` for the 12-task tests, `--time` about 30 min on debug).
   - M1 icedrv stays bit for bit (this checks the step_therm2 revert).
   - M0 restarts are bit-identical to the input (this checks the `cice restart` io).
   - The decomposition tests stay bit-identical across task counts.
3. Regression against main: run a 9-hour full-model test (mEVP, MPDATA, subgrid) with main's build and with the new branch, then `compare_restarts.py`. Expect identical restarts; any difference (e.g. from the different dependency stack) is reported and explained.
4. Changes stay uncommitted in the worktree for your review. I commit on `minimal-nl` only after you say so, and with no AI attribution.
