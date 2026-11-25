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

## M2–M5: replays of four GFS cycles on the 1/4° grid

**Setup** (`test/tools/make_cycle_yaml.py`, `compare_cycle.py`, `summarize_cycles.py`):
- **Run:** experiment `cp07.torchbalance.0`, cycles 2026-04-25 18Z, 05-03 18Z, 05-08 12Z and
  05-12 12Z.
- **Geometry:** the 1440 × 1080 MOM6 grid (`fix/mom6/025`, MINIMUM_DEPTH 9.5). Vertical geometry
  from the cycle's MOM6 restart. 48 tasks (LAYOUT 8 × 6).
- **Physics:** the cycle's own `ice_in`.
- **Each replay restarts the cycle's own CICE run at cycle + 3 h** from its restart, is forced by
  that run's 3-hourly history at + 3, + 6 and + 9 h, and is compared with that run's history at
  + 6 h and + 9 h. The forecasts are therefore 6 h long, not 9 h:
  - The history written at the start of the run (`gdas.tHHz.ic.nc`) holds CICE's default forcing
    values (Tair 253, fswdn 0, uatm 5, Qref 0), not the coupler's.
  - There is no history before + 3 h, and the cycle's restart is at + 3 h.
- **Configurations:** columns (no dynamics, no transport), freedrift, mevp (α = β = 300,
  N = 120, the plan's defaults). Persistence (the + 3 h restart) is the baseline.
- **Statistics** are over the cells where either model has ice (aice > 0.01); Tsfc uses only
  the cells where both have aice > 0.15:
  - "slow cells": |u_CICE| < 2 cm/s.
  - Edge displacement: IIEE at aice = 0.15 divided by the edge length.
  - Velocity: on the U points where both models solve the momentum equation.

**Forcing assumptions** (fields the history does not have; plan item "report back"):
- **Humidity:** Qa = Qref_h / aice_h. This is the 2-m humidity over ice, not the
  lowest-level humidity. Where aice_h < 0.05, 90 % of saturation at Tair is used.
- **Atmosphere:** potT and rhoa use the CICE NUOPC cap formulas with pbot = 101325 Pa.
  zlvl = 10 m.
- **Shortwave:** fswdn split 0.28 / 0.24 / 0.31 / 0.17 into the four bands.
- **Precipitation:** snow and rain are snow_ai_h / aice_h and rain_ai_h / aice_h, converted
  from cm/day; they are undefined without ice.
- **Tilt:** none in the history, so the geostrophic tilt is used. The run itself has
  ssh_stress = 'coupled'.

**Results, mean over the 4 cycles** (`runs/summary.md`):


**Northern hemisphere** (mean over 4 cycles)

| config | lead | aice RMS | aice bias | hi RMS (m) | hs RMS (m) | Tsfc RMS (K) | aice RMS, slow cells | edge displ. (km) | u RMS diff (m/s) | u corr | mean speed model / CICE (m/s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| persistence | +6h | 0.0101 | +0.0002 | 0.0113 | 0.0015 | 2.38 | 0.0086 | 0.4 | 0.037 | 0.96 | 0.098 / 0.101 |
| persistence | +9h | 0.0190 | +0.0005 | 0.0216 | 0.0029 | 4.05 | 0.0159 | 0.7 | 0.063 | 0.88 | 0.098 / 0.104 |
| columns | +6h | 0.0098 | +0.0002 | 0.0113 | 0.0014 | 0.75 | 0.0087 | 0.4 | 0.037 | 0.96 | 0.098 / 0.101 |
| columns | +9h | 0.0181 | +0.0004 | 0.0215 | 0.0026 | 0.80 | 0.0155 | 0.7 | 0.063 | 0.88 | 0.098 / 0.104 |
| freedrift | +6h | 0.0112 | -0.0026 | 0.0211 | 0.0016 | 0.77 | 0.0189 | 0.1 | 0.052 | 0.93 | 0.124 / 0.101 |
| freedrift | +9h | 0.0215 | -0.0055 | 0.0429 | 0.0031 | 0.87 | 0.0366 | 0.3 | 0.054 | 0.93 | 0.127 / 0.104 |
| mevp | +6h | 0.0037 | -0.0002 | 0.0046 | 0.0008 | 0.75 | 0.0031 | 0.1 | 0.019 | 0.99 | 0.099 / 0.101 |
| mevp | +9h | 0.0064 | -0.0004 | 0.0090 | 0.0013 | 0.81 | 0.0053 | 0.3 | 0.025 | 0.98 | 0.103 / 0.104 |

**Southern hemisphere** (mean over 4 cycles)

| config | lead | aice RMS | aice bias | hi RMS (m) | hs RMS (m) | Tsfc RMS (K) | aice RMS, slow cells | edge displ. (km) | u RMS diff (m/s) | u corr | mean speed model / CICE (m/s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| persistence | +6h | 0.0195 | -0.0011 | 0.0190 | 0.0015 | 2.19 | 0.0170 | 1.4 | 0.081 | 0.93 | 0.170 / 0.170 |
| persistence | +9h | 0.0351 | -0.0019 | 0.0352 | 0.0029 | 3.49 | 0.0283 | 2.8 | 0.132 | 0.80 | 0.169 / 0.172 |
| columns | +6h | 0.0167 | +0.0001 | 0.0189 | 0.0013 | 1.16 | 0.0179 | 1.4 | 0.081 | 0.93 | 0.170 / 0.170 |
| columns | +9h | 0.0290 | -0.0000 | 0.0349 | 0.0024 | 1.18 | 0.0281 | 2.5 | 0.132 | 0.80 | 0.169 / 0.172 |
| freedrift | +6h | 0.0119 | -0.0029 | 0.0141 | 0.0011 | 1.18 | 0.0204 | 0.7 | 0.048 | 0.98 | 0.189 / 0.172 |
| freedrift | +9h | 0.0205 | -0.0057 | 0.0291 | 0.0019 | 1.21 | 0.0363 | 1.1 | 0.048 | 0.98 | 0.191 / 0.174 |
| mevp | +6h | 0.0078 | -0.0007 | 0.0089 | 0.0007 | 1.18 | 0.0052 | 0.7 | 0.021 | 0.99 | 0.175 / 0.172 |
| mevp | +9h | 0.0115 | -0.0013 | 0.0183 | 0.0011 | 1.21 | 0.0078 | 1.1 | 0.025 | 0.99 | 0.177 / 0.174 |

Figures are not kept in the repository. `test/tools/make_figures.sh <comroot> runs build/test`
writes them to `runs/figures/`:
- `plot_cycle.py`: one map per cycle.
- `plot_velocity.py`: velocity maps.
- `plot_summary.py`: the scorecard, mEVP convergence, the M1 columns, the fold rotation and the
  timing.

All of them are on one page: https://claude.ai/artifact/1fu58RFtiL77zrkGJYcK2V (private until
shared).

**M2 (columns only):**
- The thermodynamics matches CICE's surface: the Tsfc RMS difference drops from 2.4 to 4.0 K
  for persistence to 0.75–0.80 K in the Arctic and about 1.2 K in the Antarctic.
- The aice, hi and hs biases are within ±0.0005.
- The aice RMS on slow cells is close to persistence (0.016 at + 9 h north). Most of the
  remaining difference is dynamics: ridging and transport of the neighbours.
- There is no sign of a large forcing or namelist mismatch. The remaining Tsfc difference is
  consistent with the approximations above (Qa, potT, zlvl, shortwave bands). The Antarctic
  difference is larger, where the 2-m humidity over ice is a poorer proxy.

**M3 (free drift):**
- The ice moves about 20 % faster than in CICE (0.124 against 0.101 m/s north), as expected
  without internal stress.
- Ice converges: aice bias −0.006 at + 9 h, and hi RMS twice persistence's.
- The ice edge is closer to CICE's than persistence (0.3 against 0.7 km north, 1.1 against
  2.8 km south), because the marginal ice zone is close to free drift.

**M4 (mEVP):**
- Velocity RMS difference with CICE is 1.9–2.5 cm/s and the correlation 0.98–0.99 in both
  hemispheres. Mean speeds match CICE to within 3 %.
- aice RMS drops to 0.004–0.006 north and 0.008–0.011 south, about 3 times better than
  persistence. hi RMS drops to 0.005–0.017 m.
- Ice-edge displacement is 0.1–0.3 km north and 0.7–1.1 km south.
- No runaway velocities: the largest speed after 6 h (1.05–1.34 m/s, isolated points) is no
  larger than the largest speed in the initial CICE restart (1.04–1.64 m/s), except +0.014 m/s on
  05-03. The speed scatter (figure) has no outliers at the coast or the fold.
- **N sensitivity, cycle 05-03:** N = 1000 instead of 120 changes the velocities by 1.25 cm/s
  RMS (at most 0.29 m/s at a point). It brings the velocity RMS difference with CICE from 2.3 to 1.9 cm/s north and
  from 2.2 to 1.6 cm/s south at + 9 h, and aice is nearly unchanged. N = 120 with α = 300 is
  far from the VP solution (M4 test grid), but the forecast difference is small at these lead
  times.

**Known differences from CICE and likely causes:**
- **Rheology:** CICE runs standard EVP (kdyn = 1, revised_evp = .false., ndte = 120) with its
  own elastic damping. This model runs mEVP (design decision). This is the most likely source of
  the remaining 2 cm/s velocity difference.
- **Advection:** CICE uses incremental remapping (`advection = 'remap'`), this model first-order
  upwind (design decision). Upwind is more diffusive at the ice edge and in thickness.
- **Grid metrics:** corner positions, HTN/HTE and the U-cell area are reconstructed from the T
  points (wishlist #4), not read from CICE's grid file.
- **Forcing approximations,** listed above. Tilt: geostrophic, not the coupled sea-surface
  slope.
- **Ocean–ice stress for the thermodynamics:** strocnxT is a plain average of the four corner
  stresses, not CICE's area-weighted average.

**Not done:** comparison with next-window AMSR2 concentration and ICESat-2 freeboard through
the prototype's observation operators. Those operators belong to the data-assimilation system
and are not callable from this repository; it needs the analysis setup.

**Wall time.** 6-h replay of cycle 2026-05-03 18Z with mEVP (α = 300, N = 120), alone on one
Ursa node, inside a 96-CPU allocation (24 tasks × 4 CPUs):

| tasks | total wall (s) | model steps, 6 h (s) | estimate for a 9-h forecast, steps only (s) |
|---|---|---|---|
| 24 | 235 | 171 | 257 |
| 48 | 214 | 121 | 181 |
| 96 | 297 | 172 | 258 |

- From 24 to 48 tasks the steps run 1.4 times faster.
- 96 tasks is slower than 48. The allocation's 96 CPUs are most likely 48 cores with two
  hardware threads each, so 96 tasks share cores. A whole-node or multi-node allocation is
  needed to measure scaling beyond 48 tasks.
- Of the remaining ~90 s, initialisation is about 1.3–2.5 s. The rest is geometry
  construction, restart reads, and copying the 2-GB restart before each write.
- Columns-only replays take 59 s for the steps, free drift 73 s, and mEVP with N = 1000 508 s
  (48 tasks, with another run sharing the node).

**ctest:** 54 of 54 tests pass (`build/ctest_final.log`).
