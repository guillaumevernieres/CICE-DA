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
