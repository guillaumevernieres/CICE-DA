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
  - Winter: thin ice grows by up to 3 cm, and Tsfc changes by up to 20 K.
  - Summer: new ice melts (aice 0.072 → 0.067), and ponds and snow change.
- **Budgets:** Icepack's own energy, water and salt conservation checks (`conserv_check`) run
  every step in both models and never fail.

**Grid run.** `icemodel_m1_grid_np{1,6}`: columns only on the i-JEDI test grid, with 3-hourly
CICE-like history forcing (`hist.*.nc`) for 9 h. The two restarts are bit-identical
(`icemodel_m1_grid_decomposition`). The global budgets differ only in the last digits, from the
order of the sums across tasks.

**Note:** the column driver (`icemodel_columns.x`) is started with `mpiexec -n 1`. Started
without a launcher, Intel MPI's singleton start sometimes ends with SIGPIPE on Ursa.

## M3: free drift, transport, ridging (test grid)

**Implementation:**
- **Neighbours.** Node neighbours, U-point corners and the four T cells around a U point come
  from (i, j) arithmetic on the nodes' global indices, with the tripole fold applied (`IceMesh`).
  No atlas connectivity is built and the geometry's mesh is not touched. The mesh's quads are
  used only to check that layout.
- **U points.** A U point is stored on the SW node of its quad, so its halo exchange is the
  geometry's node halo exchange.
- **Free drift.** Air stress (Icepack's `strairxT`, T→U area mean), water drag with turning angle
  (cosw = 1, sinw = 0 as in CICE), Coriolis and geostrophic tilt. The solve is implicit in the
  drag and the Coriolis force, with 8 Picard iterations on |u_ocn − u|.
- **Transport.** Upwind on the T–T faces; the face velocity is the mean of the face's two corner
  U points. Each cell computes all four of its faces from its own corners, so a face's flux is
  bit-for-bit opposite in the two cells, including across the fold. Substeps keep each cell's
  outflow at or below 0.9 of its content, using a global maximum.
- **Ridging.** `icepack_step_ridge`, with rdg_conv = −min(div, 0) and
  rdg_shear = ½(Δ − |div|) from the model's strain rates.

**Tests:**

| Test | What | Result |
|---|---|---|
| `icemodel_m3_conservation` | 9 h on 6 tasks, free drift + transport only: no thermodynamics, and no ridging (ridging sends part of the snow on ridged ice to the ocean) | relative changes: area 1.3e-15, ice volume 1.2e-15, snow volume −1.5e-15, salt −1.3e-14, enthalpy 2.6e-15. Minimum aicen, vicen and vsnon are 0. |
| `icemodel_m3_full_np{1,2,6,12}` + `_decomposition_np*` | full model (thermodynamics, free drift, transport, ridging) for 9 h | restarts **bit-identical** on 1, 2, 6 and 12 tasks. On 12 tasks the fold row is split over 3 tasks. |
| `icemodel_m3_rotation_np{1,12}` + checks | solid-body rotation at 10 m/s for 1100 steps (3.8 days). Its axis is at the longitude of a tripole pole, so over the pole the flow crosses the fold at right angles. The ice blob starts at 170E, 72N. | area, ice volume, snow volume and salt conserved to ≤ 1.6e-15. min aicen 5.5e-8. A tracer with a uniform mixing ratio stays uniform to 3e-14. In open ocean the largest jump between fold neighbours is 0.096, against 0.079 between ordinary neighbours near the fold (seam ratio 1.2: no seam). 1 and 12 tasks are bit-identical. |

## M4: mEVP (test grid)

**Implementation.** The stresses are stressp, stressm and stress12 at the four corners of each
T cell, as in the CICE restart, and they carry over between steps.
- **Strain rates** use one-sided differences along the faces through each corner, with the
  curvilinear metric terms.
- **Stress divergence** is the exact adjoint of the strain rates: the gradient of the discrete
  deformation work with corner quadrature, the variational form of Hunke and Dukowicz.
- **Rheology:** elliptical yield curve with e = 2, Hibler capping with Δmin = 1e-11 s⁻¹,
  replacement pressure, and Icepack's strength (kstrength = 1, Rothrock, Cf = 17).
- **Iteration:** a fixed number N; α, β and N are set in the YAML.

**Tests:**
- **Convergence (`icemodel_m4_mevp_convergence`):** with α = β = 30, N = 250 and 2N = 500 give
  velocities that differ by at most 1.4e-5 m/s after 1 h (accept: < 1e-4).
- **The iteration converges to a VP solution that does not depend on α:**
  - α = 30 with N = 500 and N = 1000 differ by 6e-9 m/s.
  - α = 100 with N = 1000 and N = 2000 differ by 3e-6 m/s.
  - α = 30 with N = 1000 and α = 100 with N = 2000 differ by 2.6e-10 m/s.
  - The iteration error decays like (1 − 1/α)^N. With the plan's α = β = 300, N = 120 and
    N = 240 still differ by 2.5 cm/s, and N = 1000 and N = 2000 by 2e-3 m/s.
  - So the plan's default (α = β = 300, N = 120) is far from converged. On the 1/4° grid α must
    stay large enough for stability, so convergence needs N of several α. To be decided with
    the real-grid runs (M4 below).
- **Decomposition (`icemodel_m4_decomposition`):** the full model with mEVP for 9 h is
  bit-identical on 1 and 12 tasks.
- **Bounds (`icemodel_m4_bounds`):** after 9 h the largest speed is 0.145 m/s, no aicen, vicen or
  vsnon is negative, and the largest aice is ≤ 1 + 1e-6.
