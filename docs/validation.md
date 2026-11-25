# Validation log

One entry per milestone. The tests named here are in `test/CMakeLists.txt` and run with
`ctest` in the build directory. They need compute-node resources: on Ursa, run ctest inside an
allocation.

## M0: skeleton, build, restart round trip

**Build.** The model builds with ecbuild against the i-JEDI bundle build
`ww3/i-jedi/build-2.2.0` (spack-stack 2.2.0, oneAPI 2025.3, atlas 0.46). Icepack
`columnphysics/` is compiled unmodified from the submodule at 43ead563. `./build.sh` does both
steps.

**Test.** `icemodel_m0_roundtrip_np{1,6}` reads the test restart (`cice_restart.nc` on the i-JEDI
72 × 35 tripolar test grid) and writes it back after a zero-length run. The check is
`icemodel_m0_roundtrip_np{1,6}_check`.

**Result: bit-identical on 1 and 6 tasks.** All 53 restart variables match: the 50 State fields
through the cice io, and uvel, vvel, iceumask, the 12 stress corners, iage, alvl, vlvl, dhs,
ffrac, scale_factor, coszen, the four shortwave bands, strocnxT, strocnyT and fsnow.

**Facts checked in the source:**
- `mist::ModelAuxControl(const mist::Geometry &, const eckit::Configuration &)` does nothing.
  `norm()` returns 0.
- `ijedi::State` time accessors come from `mist::Fields`: `validTime()` and
  `updateTime(const util::Duration &)`. The state constructor reads `date:` and
  `state variables:`.
- Mesh (`check mesh: true`):
  - Every quad is where (i, j) arithmetic puts it. That includes the 32 fold quads, whose SW node
    is (i, nj−1) and whose NE and NW nodes are (ni−2−i, nj−1) and (ni−1−i, nj−1).
  - `build_halo(mesh, 1)` gives 43–82 halo quads per task on 6 tasks. None of them are on the
    fold, because the fold row (56 wet nodes) belongs to one task.
  - Every owned wet node has its 8 neighbours, the nodes of its 4 corner U points and, for its
    own U point, the 4 surrounding T cells.
- Restart variables (GFS restart `20260503.210000.cice_model.res.nc`, 64-bit-offset NetCDF,
  ni = 1440, nj = 1080, ncat = 5):
  - U points: uvel, vvel, iceumask.
  - T-cell corners: stressp_1..4, stressm_1..4, stress12_1..4.
  - Per category: aicen, vicen, vsnon, Tsfcn, iage, alvl, vlvl, apnd, hpnd, ipnd, dhs, ffrac,
    sice001..007, qice001..007, qsno001.
  - 2-D: coszen, scale_factor, swvdr, swvdf, swidr, swidf, strocnxT, strocnyT, fsnow.
- `grid_ice = 'B'` in the GFS `ice_in`, so velocities are on the B grid. This settles the open
  item in the plan.

**Known issue in i-JEDI:** the cice io's write fails in this build (wishlist #1). Restarts are
written by `CiceRestartWriter`.

## M1: Icepack columns, no dynamics

**Comparison with icedrv.** The reference driver is built from the same Icepack commit, unmodified
(`configuration/driver`, `icedrv_ref.x`, NXGLOB = 21), with the same compiler flags. Both models
run the same case:
- **Columns:** 21, at icedrv's positions; column 4 is icedrv's land column. There are 20 wet
  columns: 4 pack, 4 marginal ice zone, 4 thin ice, 4 new ice and 4 melting ice with ponds,
  with mushy enthalpies of linear temperature profiles inside the CICE thickness bounds
  (`test/tools/make_column_case.py`).
- **Physics:** the GFS `ice_in`, with `conserv_check = .true.` in both models.
- **Forcing:** icedrv's default forcing for winter and for summer (summer includes shortwave),
  with a prescribed ocean (`oceanmixed_ice = .false.`).
- **Run:** 108 steps of 300 s (9 h), starting 2015-01-01 00Z.

Tests: `icemodel_m1_{winter,summer}_{case,icedrv,icemodel,parameters,compare}`.

**Results:**
- **Parameters:** identical. All 379 lines of `icepack_write_parameters`, the tracer flags, sizes
  and indices are the same in both models. The only exceptions are the unused aerosol slots,
  which are sized at icedrv's compile time.
- **State after 9 h: bit-identical** in both seasons, for every restart variable: aicen, vicen,
  vsnon, Tsfcn, iage, alvl, vlvl, apnd, hpnd, ipnd, dhsn, ffracn, qice/sice 1–7, qsno,
  scale_factor and the shortwave bands. The required tolerance was 1e-12 relative; the measured
  difference is 0.
- **The columns change, so the match is not trivial:**
  - Winter: thin ice grows by up to 3 cm, Tsfc changes by up to 20 K, and ponds freeze over.
  - Summer: new ice melts (aice 0.072 → 0.067), and ponds and snow change.
- **Budgets:** Icepack's own energy, water and salt conservation checks (`conserv_check`) run
  every step in both models and never fail.

**Grid run.** `icemodel_m1_grid_np{1,6}`: columns only on the i-JEDI test grid, with 3-hourly
CICE-like history forcing (`hist.*.nc`) for 9 h. The two restarts are bit-identical
(`icemodel_m1_grid_decomposition`). The global budgets differ only in the last digits, from the
order of the sums across tasks.

**Note:** the column driver (`icemodel_columns.x`) is started with `mpiexec -n 1`. Started
without a launcher, Intel MPI's singleton start sometimes ends with SIGPIPE on Ursa.
