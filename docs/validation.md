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

## M6: 48-h forecasts with analytic forcing, against standalone CICE

The M2–M5 replays stop at + 9 h and use the coupler's forcing with approximations. Here both
models run 48 h from the same restart with **exactly the same forcing**. The forcing is analytic
but realistic and is written to files that both models read. This is a study, not a ctest.

**Setup.**
- Start: 2026-05-03 21Z from the CICE restart of cycle 2026-05-03 18Z (cp07.torchbalance.0),
  1/4° tripole grid. dt = 300 s, 48 tasks for every run, restarts every 6 h on the clock
  (00, 06, 12, 18Z) and at + 48 h.
- Reference: standalone CICE6 built from the UFS source (CICE def9c53), with its own Icepack
  4954a6f. CICE does not compile with this repository's Icepack pin (43ead56, 25 commits older:
  it lacks `tr_pond_sealvl_out`), so the two column physics are not bit-identical here. The
  newer commits add the sea-level pond scheme, pond diagnostics, a `zap_small_areas` change and
  the Tsnice diagnostic fix. Build: `test/tools/cice/setup_cice.sh` (writes
  `build-cice/VERSIONS`).
- Runs: `test/tools/run_analytic.sh <comroot> 2026050318 runs/analytic/run48 48`.

| this model | CICE | what the pair measures |
|---|---|---|
| columns (no dynamics, no transport) | thermo (`kdyn = 0`, `ktransport = -1`) | column physics on the full grid |
| mevp (α = β = 300, N = 120, upwind) | matched (`revised_evp`, `arlx = brlx = 300`, `ndte = 120`, `advection = 'upwind'`) | same algorithms: grid and implementation |
| mevp | gfs (the cycle's `ice_in`: EVP, `ndte = 120`, remap) | this model against the operational configuration |
| free drift | gfs | how much the rheology matters |
| — | matched vs gfs | the size of the EVP/remap vs mEVP/upwind choice inside CICE |

`kdyn = 0` alone still advects the ice with the restart's velocities, hence `ktransport = -1`.

**Forcing** (`test/tools/make_analytic_forcing.py`, synoptic case):
- Tair: zonal early-May profiles per hemisphere, a 1.5 K diurnal cycle, +4 K in the storms'
  warm sectors. Qa = 0.85 qsat(Tair). flw = (0.70 + 0.25 cloud) σ Tair⁴.
- fsw from the solar zenith angle, transmissivity 0.75, cloud attenuation (1 − 0.6 cloud).
- Winds: Beaufort High, Southern Ocean westerly jet and polar easterlies, and five moving
  cyclones (two in the Arctic, three along 60° S) with 20° inflow.
- Precipitation: 0.5 mm/day plus up to 8 mm/day in the storms.
- Ocean, steady: Beaufort Gyre, Transpolar Drift, ACC, Weddell and Ross gyres, Antarctic coastal
  current. sss = 34, sst at freezing, frzmlt = 0 (standalone CICE with
  `oceanmixed_ice = .false.`). Tilt: geostrophic in both.
- Files: JRA55 format for CICE (`tx1/8XDAILY/JRA55_03hr_forcing_2026.nc`, grid-frame winds,
  `rotate_wind = .false.`), an `ncar` ocean file, and one file per 3-h record for this model.

**CICE standalone conventions matched in this model** (`atmosphere:` block, new options):
- `hold: [fsw, flw, fprecip]`: JRA55 fluxes are 3-h means held over the interval, states are
  interpolated.
- `convention: cice standalone`: potT = Tair, rhoa = 1.3.
- `fprecip` split into rain and snow at Tffresh.
- `cap Tair over ice`: Tair ≤ Tffresh + 0.1 where aice > 0.1.
- `sst at freezing`: sst = Tf(sss).
- `forcing at step end`: standalone CICE advances its clock before reading the forcing, so the
  step [t, t + dt] sees the forcing at t + dt.
- `output: first:` lines the model's restarts up with CICE's clock-aligned dumps.

**Gate.** In 6-h runs, the forcing in CICE's history (Tair, winds, fsw, flw, snow, sst,
ocean currents, frzmlt) equals the generated fields exactly.

**Scorecard** (`compare_forecast.py`; aice, hi, hs RMS where either has aice > 0.01; velocity
on the U points where both solve the momentum equation):

| pair | lead | aice RMS N / S | hi RMS (m) N / S | hs RMS (m) N / S | edge (km) N / S | u RMS (m/s) N / S | u corr N / S |
|---|---|---|---|---|---|---|---|
| columns – thermo | +3 h | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0001 / 0.0000 | 0.0 / 0.0 | — | — |
| columns – thermo | +48 h | 0.0005 / 0.0000 | 0.0003 / 0.0000 | 0.0011 / 0.0000 | 0.0 / 0.0 | — | — |
| mevp – matched | +3 h | 0.0010 / 0.0007 | 0.0013 / 0.0007 | 0.0002 / 0.0001 | 0.0 / 0.0 | 0.005 / 0.002 | 1.00 / 1.00 |
| mevp – matched | +27 h | 0.0086 / 0.0054 | 0.0090 / 0.0055 | 0.0011 / 0.0005 | 0.3 / 0.0 | 0.008 / 0.003 | 0.99 / 1.00 |
| mevp – matched | +48 h | 0.0157 / 0.0098 | 0.0167 / 0.0097 | 0.0022 / 0.0009 | 0.4 / 0.0 | 0.009 / 0.004 | 0.99 / 1.00 |
| mevp – gfs | +48 h | 0.0196 / 0.0234 | 0.0248 / 0.0389 | 0.0031 / 0.0024 | 0.6 / 2.7 | 0.012 / 0.007 | 0.98 / 1.00 |
| free drift – gfs | +48 h | 0.0588 / 0.0471 | 0.1135 / 0.1066 | 0.0092 / 0.0055 | 0.6 / 2.5 | 0.038 / 0.028 | 0.88 / 0.97 |
| CICE matched – gfs | +48 h | 0.0123 / 0.0214 | 0.0199 / 0.0380 | 0.0028 / 0.0022 | 0.5 / 2.7 | 0.008 / 0.005 | 0.99 / 1.00 |
| persistence – gfs | +48 h | 0.0625 / 0.1266 | 0.0737 / 0.1447 | 0.0115 / 0.0111 | 1.9 / 9.6 | 0.190 / 0.196 | −0.04 / 0.32 |
| persistence – thermo | +48 h | 0.0039 / 0.0021 | 0.0249 / 0.0433 | 0.0087 / 0.0026 | 0.1 / 0.0 | — | — |

Tsfc RMS, columns – thermo: 0.08–0.18 K north, ≤ 0.001 K south (persistence: 7.9 / 9.1 K at
+ 48 h).

**Totals at + 48 h** (north / south; persistence = the initial state):

| run | area (10⁶ km²) | extent (10⁶ km²) | ice volume (km³) | snow volume (km³) |
|---|---|---|---|---|
| persistence | 11.756 / 7.663 | 12.281 / 8.136 | 16065.8 / 4720.0 | 1472.4 / 668.5 |
| columns | 11.746 / 7.661 | 12.277 / 8.136 | 16323.4 / 5047.7 | 1486.5 / 687.4 |
| CICE thermo | 11.746 / 7.661 | 12.277 / 8.136 | 16323.3 / 5047.7 | 1485.1 / 687.4 |
| mevp | 11.713 / 7.607 | 12.335 / 8.260 | 16323.1 / 5045.6 | 1483.2 / 685.7 |
| CICE matched | 11.712 / 7.606 | 12.355 / 8.260 | 16323.0 / 5045.5 | 1481.7 / 685.7 |
| CICE gfs | 11.709 / 7.603 | 12.325 / 8.181 | 16323.2 / 5046.2 | 1481.0 / 685.4 |
| free drift | 11.556 / 7.522 | 12.326 / 8.242 | 16320.8 / 5043.8 | 1471.0 / 681.3 |

**Findings:**
- **Column physics:** in the south the two models are the same to the printed precision for
  48 h. In the north the difference grows slowly (aice 5e-4, hs 1.1 mm, Tsfc 0.1–0.2 K at
  + 48 h), one order of magnitude below the 48-h change. Likely causes: the Icepack version
  (ponds, `zap_small_areas`), and strocnxT, which this model keeps from the restart while CICE
  sets it to zero when `kdyn = 0`.
- **Same algorithms (mevp – matched):** velocities agree to 2–5 mm/s at + 3 h, with correlation
  1.00. The concentration and thickness differences grow almost linearly, to 0.016 / 0.010 in
  aice at + 48 h. In the south this is half of what the EVP/remap choice makes inside CICE
  (matched – gfs). In the north it exceeds it after about + 33 h. The largest Arctic
  differences are single cells along coasts and small islands: Franz Josef Land and Novaya
  Zemlya (up to 0.9 in aice) on the Barents storm's track, then Hudson Bay, Foxe Basin and
  Baffin Bay. Candidates: the grid metrics reconstructed from the T points (wishlist #4) and
  the land boundary treatment at U points. The southern pair, with few islands, stays close.
- **Against the operational CICE (mevp – gfs):** the model is about as far from CICE GFS as
  CICE matched is (aice 0.020 / 0.023 against 0.012 / 0.021, edge 0.6 / 2.7 km against
  0.5 / 2.7 km). Most of that distance is the choice of mEVP and upwind, not the
  implementation. Upwind gives a wider southern extent than remap (8.26 against
  8.18 × 10⁶ km²) in both models.
- **Rheology matters:** free drift is 2 to 5 times further from CICE GFS than mEVP in aice and hi.
  It ends with 0.15 × 10⁶ km² less Arctic ice area than CICE GFS.
- **Persistence** is 3 to 5 times further from CICE GFS than mEVP is in aice, and 15 to 30
  times further in velocity.

**Wall time** (48 h, 48 tasks, two runs sharing a 96-CPU allocation):

| columns | CICE thermo | free drift | CICE matched | mevp | CICE gfs |
|---|---|---|---|---|---|
| 1669 s | 1648 s | 2099 s | 2365 s | 3101 s | 3211 s |

**Figures:** `test/tools/plot_forecast.py runs/analytic/run48 <grid history file> <outdir>`
(also run by `make_figures.sh` when `runs/analytic/run48/compare.json` exists):
`forecast_scores.png`, `forecast_totals.png`, `forecast_maps.png`, `forecast_forcing.png`.
`test/tools/animate_forecast.py <rundir> <grid history file> <initial restart> <out.gif>`
animates the concentration of this model (mEVP) and CICE GFS, one frame per restart.

## M7: performance, and MPDATA transport

**Where the time goes.** Each model step's phases are now timed. `IceModel::finalize` logs a
table of min, mean and max over the tasks (`src/core/util/Timers.h`). Profile of a 3-h forecast of
the M6 case (mEVP, upwind), 1/4° grid, 48 tasks, 1 thread, steps only:

| phase | min (s) | mean (s) | max (s) |
|---|---|---|---|
| thermodynamics | 0.26 | 3.72 | 14.57 |
| radiation | 0.31 | 2.32 | 9.88 |
| dynamics (with the wait for the slowest task) | 12.09 | 30.91 | 36.86 |
| transport (upwind) | 3.29 | 3.68 | 4.13 |
| steps, total | | 44.9 | |

The wall time is set by the tasks that hold the most ice. The column physics (Icepack
thermodynamics and delta-Eddington radiation) costs 25 s on the iciest task and less than 1 s
on ice-free tasks. Every other task waits for the iciest one at the next halo exchange, which
appears as "dynamics". i-JEDI's decomposition gives each task the same number of ocean cells,
not the same amount of ice.

**Changes (all bit-identical to before, checked on restarts at +3 h and by the ctests):**
- **Columns without ice skip Icepack** (`icepack: skip empty columns`, default true). Applies
  to thermodynamics when frzmlt ≤ 0, strength, ridging, and radiation. The bridge sets what
  Icepack would have set: scale_factor = 1, the clean-up's tracers of empty categories
  (Tsfcn = Tf), the zenith angle, and zero albedos and absorbed shortwave. CICE itself runs
  Icepack on every ocean point; it skips ice-free cells only in dynamics and transport. The mean
  time of the column physics drops (thermodynamics 2.26 → 1.80 s, ridging 0.81 → 0.35 s with
  2 threads), but the iciest task does the same work, so the wall time does not change.
- **Fewer halo exchanges.** The substeps read and write owned nodes only. The state halo is
  exchanged once per model step instead of three times per substep. Transport exchanges its
  conserved quantities, and dynamics exchanges its inputs. mEVP computes the stresses of the halo
  cells around its U points itself, so each iteration has one exchange (both velocity
  components in one field) instead of three. If a halo cell lacks a corner, it falls back to
  exchanging the corner forces. Upwind skips empty categories, and its tracer bookkeeping no
  longer looks up a map in the inner loop.
- **OpenMP.** The loops over columns and cells were already threaded. With 2 threads per task
  (96 cores), the step time halves.

| 3-h steps (s) | before | after |
|---|---|---|
| 48 tasks × 1 thread | 47.3 | 44.9 |
| 48 tasks × 2 threads | 25.4 | 23.9 |
| 24 tasks × 4 threads | | 25.1 |
| 96 tasks × 1 thread | | 26.1 |

The next real gain is load balance: a decomposition that gives the ice-covered regions more
tasks. M8 does this inside the model, without changing i-JEDI.

**MPDATA** (`transport: mpdata`, `src/core/transport/Mpdata.{h,cc}`):
- **Scheme:** an upwind pass, then one corrective pass with the antidiffusive pseudo-velocity,
  including the cross terms (Smolarkiewicz 1984). The correction is non-oscillatory through
  flux-corrected limiting (Smolarkiewicz and Grabowski 1990). It uses the same T-T faces as
  upwind.
- **Hierarchy:** the quantities are transported so that every ratio stays bounded, as CICE's
  remapping keeps thickness and tracers bounded:
  - Each category's area is advected by the velocity.
  - Ice and snow volume are carried as thickness and snow depth on the area. Each tracer is
    carried as a mixing ratio on its parent, which is its base times its strata (enthalpy on
    ice volume, pond depth on pond area, and so on).
  - A ratio takes an upwind pass with the parent's total mass flux, then its own limited
    corrective pass in density form.
  - The parents' limiter also keeps every cell's outflow below its content, so the children's
    upwind pass is a convex combination.
- **Exactness:** every face flux is computed bit for bit identically by both cells of the face,
  across the fold as well. Totals are conserved to round-off, and the result does not depend
  on the decomposition.
- **Tests:** ctests `icemodel_m7_*`, 72 of 72 pass:
  - 9-h conservation of area, ice and snow volume, salt and enthalpy, to 1e-14.
  - mEVP with MPDATA: bit-identical restarts on 1 and 12 tasks, and positive area and volumes.
  - Rotation across the fold: conservation, positivity, salinity uniform to 7e-13, no seam,
    bit-identical on 1 and 12 tasks.
  - Accuracy: a blob carried along 58° S on the 5° test grid. MPDATA keeps a peak of 0.71
    against upwind's 0.55 (exact 0.88), and its L2 error is 0.31 against 0.43.

**M6 case with MPDATA** (mEVP, 48 h, against CICE GFS: EVP and remapping):

| | aice RMS N / S | hi RMS (m) N / S | hs RMS (m) N / S | edge (km) N / S | extent S (10⁶ km²) |
|---|---|---|---|---|---|
| mEVP + upwind | 0.0196 / 0.0234 | 0.0248 / 0.0389 | 0.0031 / 0.0024 | 0.6 / 2.7 | 8.260 |
| mEVP + MPDATA | 0.0186 / 0.0182 | 0.0240 / 0.0275 | 0.0027 / 0.0016 | 0.5 / 1.0 | 8.196 |
| CICE matched (revised EVP + upwind) | 0.0123 / 0.0214 | 0.0199 / 0.0380 | 0.0028 / 0.0022 | 0.5 / 2.7 | 8.260 |
| CICE GFS | | | | | 8.181 |

- **Antarctic:** MPDATA removes most of the ice-edge spreading that upwind adds. Edge
  displacement drops from 2.7 to 1.0 km and extent from 8.260 to 8.196 × 10⁶ km² (CICE:
  8.181). The thickness RMS drops by 30%. The model with MPDATA is now closer to CICE GFS than
  CICE itself is when switched to upwind.
- **Arctic:** the gain is small. The remaining Arctic difference comes from the coastal cells
  identified in M6, not from advection.
- **Cost:** MPDATA costs about 10 times upwind's transport time, and this is the price of the
  hierarchy: 4 generations, 3 exchanges each. With 48 tasks × 2 threads, the 48-h forecast ran
  in 1032 s, of which transport was 287 s. For comparison, CICE's remapping took 371 s of a
  3208-s run.

Figures: `forecast_scores.png` has the MPDATA curves, `forecast_maps.png` a MPDATA – CICE GFS
column, and `animate_forecast.py ... --model mevp_mpdata` writes the concentration animation.

## M8: ice subgrid

**Why.** i-JEDI decomposes the ocean, not the ice: every task gets the same number of ocean
cells. In the 48-h MPDATA run of M7, thermodynamics took 119 s on the iciest task against a mean
of 31 s, and radiation 92 s against 19 s. The other tasks spent that time waiting in the halo
exchanges.

**What** (`subgrid: {enabled: true, fringe: 8, freezing margin: 1.0}`, off by default):
- **Cells:** at initialize, the model keeps the seed cells and the ocean cells within `fringe`
  cells of them (4-neighbour distance, periodic in i, across the fold). The seeds are the cells
  with ice, plus open ocean that may freeze: frzmlt > 0 in the first forcing record, or
  sst − Tf(sss) below `freezing margin`, unless the forcing sets sst to Tf. It also keeps the
  land cells next to those, so that U-point positions, face lengths and U-cell areas are those
  of the full grid. A cell outside the subgrid is absent and acts as land.
- **Decomposition and mesh** (`src/core/grid/IceSubgrid.{h,cc}`): built the way i-JEDI builds its
  MOM6 function space (`GeometryMOM6::buildJediFunctionSpace`). That means atlas
  `equal_regions` over the subgrid points, ghosts from the 8 neighbours and the fold seam,
  quads of four active corners plus the fold quads, MeshBuilder and a halo of 1. `IceMesh`
  works on it unchanged.
- **Copies** (`src/core/grid/NodeRedistribution.{h,cc}`): fields are copied between the i-JEDI
  function space and the subgrid by global index, with no interpolation. The send and receive
  lists are set up once through a rendezvous on the global index, so no task holds a global
  array; each copy is then one `allToAllv` and a halo exchange.
  - Before each step, the State fields go to the subgrid; after it, they come back. Cells
    outside the subgrid keep their values.
  - Velocities, stresses and the radiation fields stay on the subgrid. They are copied back for
    the restart.
  - Forcing is read on the full grid and copied to the subgrid (`SubgridForcing`).
- **Checks in the log:**
  - Each step warns if there is ice within 3 cells (8-neighbour distance) of the ocean left out
    of the subgrid. That is the reach of the stencils (8 neighbours, corner velocities,
    MPDATA's two upwind cells): ice there sees the subgrid's edge as a coast, so the fringe
    should be widened. The fringe must be more than 3 cells. (A first version checked only the
    outermost ring of the fringe and missed ice 2–3 cells in: see "TL phase 0" below.)
  - It also warns if the ocean gives freezing potential (frzmlt > 0) outside the subgrid,
    since no new ice forms there.
  - The subgrid is built once. Rebuilding it during a forecast is not implemented.

**Exactness.** Inside the subgrid, the result is the full-grid result, bit for bit. Columns are
local, and transport and mEVP do not depend on the decomposition. Outside it, a restart differs
in fields that carry no ice: the surface temperature of empty categories (Icepack resets it to
Tf(sss) every step on the full grid) and the forcing kept in the restart (scale_factor, coszen,
sw*, strocn*T, fsnow), which keep their initial values. `compare_restarts.py --where-ice`
compares those fields only where there is ice, per category for a category field.
- **ctests `icemodel_m8_*`, test grid, fringe 6 (3 before the edge-zone rule):**
  - mEVP + MPDATA on 1 and 12 tasks and free drift + upwind on 6 tasks: same restart as the
    M7 and M3 runs on the full grid.
  - Subgrid on 1 vs 12 tasks: bit-identical.
- **1/4° grid, analytic M6 case:** restarts after 3 h (upwind and MPDATA) and after 9 h and 48 h
  (MPDATA) are identical to the full-grid runs.

**Size and timing** (M6 case, 1/4° grid, 48 tasks × 2 threads, fringe 8). The subgrid has
316,042 cells out of 969,446 ocean cells: 252,233 with ice and the fringe. Each task gets
6584–6585 cells. No warnings were raised in 48 h.

| | full grid | subgrid |
|---|---|---|
| 3-h steps, mEVP + upwind | 23.9 s | 8.4 s |
| 3-h steps, mEVP + MPDATA | 41.4 s | 14.2 s |
| 48 h, MPDATA: model steps | 673 s | 243 s |
| 48 h, MPDATA: wall time | 1032 s | 635 s |
| 48 h: thermodynamics, max over tasks | 119 s | 41 s |
| 48 h: radiation, max over tasks | 92 s | 33 s |
| 48 h: transport | 287 s | 103 s |

The model steps are 2.8 times faster. The 48-h wall time is now mostly the nine restart writes
(about 40 s each, 2 GB on the full grid through i-JEDI's io), which the subgrid does not change.
That is the next item: fewer or faster writes. Thermodynamics is still uneven (min 14 s, max
41 s) because fringe cells cost almost nothing. A partition weighted by ice would even it out.

## TL phase 0: exact continuation, subgrid edge

The tangent-linear work compares perturbed runs with a trajectory, so a run started from a saved
state must continue exactly as the trajectory does.

- **Continuation is exact.** 4 h, restart, 5 h equals 9 h bit for bit at every cell with ice
  (test grid, all 53 restart fields): mEVP + upwind and mEVP + MPDATA on the full grid, MPDATA on
  the subgrid rebuilt at the restart. ctest `icemodel_tl_restart_continuation` (6 tasks,
  fringe 6). With the subgrid, 330–360 values of ice-free cells differ (radiation and snowfall
  fields, Tsfcn of empty categories) because the rebuilt subgrid covers other cells;
  `--where-ice` leaves them out.
- **The 1/4° restart mismatch came from the subgrid edge.** Restarting the 15-day run at 05-15
  21Z for 24 h differed from the original run in 26 cells, by at most 5e-15 in concentration,
  all in the Bellingshausen Sea at 1–5 cells from the original run's subgrid edge. Thin ice had
  drifted to 2–3 cells from it (44 cells over the subgrid), where the stencils reach past the
  edge, but not onto the outermost ring that the warning checked. The restarted run rebuilt its
  subgrid around that ice, so for it the same cells were well inside.
- **Fix** (`IceSubgrid::edgeZone`, `kEdgeReach = 3`): the warning covers every cell within 3
  cells of the ocean left out; the fringe must be more than 3. The 15- and 60-day runs had ice
  in the edge zone about a day before the old warning fired; the effect stayed at round-off.

## TL phase 3: transport TL and adjoint (frozen velocities)

**`UpwindTL`** (`src/core/tangent/UpwindTL.{h,cc}`) is the TL of `Upwind::step` with the velocities
fixed. Fixed velocities fix the faces, the upwind cells and the substeps, so each substep is
linear in the conserved quantities Q. One call is A = F' U_n … U_1 C':
- **C'** linearizes the conversion to Q at the state before the call (tracer times its base and
  strata, by the product rule).
- **U_s** is one upwind substep, after a halo exchange of dQ.
- **F'** linearizes the division back at the state after the call.

The adjoint runs the transposes in reverse. Halo contributions go back to their owners through
`IceMesh::adjointHaloExchange` (atlas `adjointHaloExchange`, then a zero halo). The trajectory
of a call is the nonlinear upwind step itself (`linearize`), with the velocities recorded by the
control (`IceStepper::recordedVelocities`).

**Trace categories.** The exact derivative of a tracer, dtr = (dQ − tr dw) / w, is huge where
the trajectory has a trace of ice: an inflow from a full neighbour changes the trace's tracer
completely.
- On the test grid, random increments gave qice increments of 1e27 in categories of area 1e-22,
  which the upwind scheme leaks into empty neighbours.
- So the TL treats a category as empty below an area of 1e-4, and a tracer as empty below a
  weight (base times strata) of 1e-8 (`setEmptyThresholds`). There it sets the tracer increment
  to 0, except Tsfcn, which keeps its increment as the nonlinear model keeps its value.
- The largest TL increments then become physical, e.g. qice 3e8 J/m³ in a category of area 0.002.

**Tests** (`icemodel_tl_transport_np{1,6,12}`, `icemodel_transport_tl.x`). The rotation across
the fold on the test grid: 20 calls of 20 000 s with up to 3 substeps, two categories (the second
empty outside a blob), and the tracers Tsfcn, qice, sice, qsno and the pond chain alvl → apnd →
hpnd.
- **Dot-product test:** 2e-14 to 3e-13. dy is drawn with the inverse amplitudes, so that every
  field counts. It is run for the exact derivative and for the TL with the empty thresholds.
- **Finite differences:** the exact derivative (thresholds off) matches central differences of
  the nonlinear upwind (ε = 1e-4, increments proportional to the state) to 1.4e-10 relative, in
  every field.
- **Decomposition:** A dx has the same sums of squares on 1, 6 and 12 tasks (to 1e-9).

**1/4°, day 34** (experiment `transport tl` of `ice_perturb.x`, since removed). x ± d (the provisional-table
perturbation) transported with the control's velocities by the model's own transport (MPDATA,
the dynamics part), by the nonlinear upwind, and by the TL.

| +6 h | aicen | vicen | vsnon | Tsfcn | qice | sice | qsno |
|---|---|---|---|---|---|---|---|
| variance of D that is change (1 − persistence) | 0.26% | 0.10% | 0.11% | 0.18% | 0.45% | 0.18% | 0.35% |
| that change explained by the TL (vs MPDATA) | 0.53 | 0.42 | 0.76 | 0.90 | 0.74 | 0.10 | 0.63 |
| that change explained by the nonlinear upwind | 0.53 | 0.42 | 0.76 | 0.91 | 0.88 | 0.55 | 0.95 |

- **Transport is a small part of the step.** Over 6 h it moves the ice a small fraction of a
  25-km cell, so a perturbation's change is 0.1–0.5% of its variance.
- **The TL equals the nonlinear upwind for the area, volumes and Tsfc.** What it misses of the
  MPDATA change is the difference between the schemes.
- **Tracers:** the TL loses some of the nonlinear upwind's skill on the change (sice 0.10
  against 0.55). This comes from the trace categories it treats as empty, and is at most 0.16%
  of the variance.
- **Unperturbed tracers:** iage, alvl and vlvl follow the nonlinear upwind (0.96–0.99), but the
  upwind and MPDATA differ there. Ponds with weights below 1e-8 are treated as empty.
- **Error and cost:** the TL's total error against the model's transport is 0.02–0.16% of the
  variance at +6 h, against 10–60% for the column physics. TL 0.11 s and adjoint 0.13 s per
  model hour on one node. The adjoint test at 1/4° gives 1.5e-14.

**Phase 3 outcome.** The upwind TL and adjoint with frozen velocities is exact, cheap, and
accurate enough. An MPDATA TL is not needed: the transport error is two orders of magnitude
below the column physics'.

## TL phase 4: the linear model

**`IceLinearModel`** (`src/ijedi/IceLinearModel.{h,cc}`): the TL of a window is the product
over the model steps of M_k = L_k A_k, and its adjoint the product of A_k' L_k' in reverse.
- **A_k** is the transport TL over the step's substeps, with the velocities recorded by the
  trajectory. It recomputes its upwind trajectory from the step's start state (0.1 s per hour
  at 1/4°) instead of storing 12 states per hour.
- **L_k** is the column physics TL: `column physics: none` (the identity) until the TL and
  adjoint of Icepack's column physics exist.
- **Kept per step:** the start state.

**Tests** (ctests `icemodel_tlm*`, test grid, 4 h; the perturbation is a state with 1.2 × the ice
volume, 1.5 × the snow volume, ice 0.5 K colder and 0.5 ppt saltier, `make_state_perturbation.py`):
- dot-product test of the window;
- gradient test of the incremental cost ½|M dx − b|²_W, where (J(dx + a h) − J(dx)) / (a
  <grad, h>) tends to 1 linearly;
- the TL against the nonlinear model at least as good as persistence in area, volumes, Tsfcn,
  sice and qsno;
- the i-JEDI adapter's dot-product test on `ijedi::Increment`, with the right valid times.

**i-JEDI.** `IceTlm` has the interface of `ijedi::LinearModel` on `ijedi::Increment`. i-JEDI
has no registration point for it (wishlist #7).

## Column physics TL from perturbed runs: tried and dropped

From phase 1 to the first 24-h 4D-Var (2026-10 to 2026-12), L_k was fitted to the column
physics instead of derived from it: column Jacobians regressed on antithetic pairs of perturbed
column-physics runs about the transported state (per category blocks, then complete column
sensitivities with forcing inputs), and later a hand linearization of a simplified physics.
The code, tools and results are on the local branch `archive/ensemble-tlm`. Why it was dropped:
- **A regression averages across Icepack's switches** (melt onset, new ice, ridging, the
  category boundaries). Each hour's fit had a few amplifying columns, and over the steps they
  compounded: at 1/4° the block and full Jacobians reached 37 × the rms of the nonlinear response
  after 24 h, with coverage, norm and category-area caps only delaying it.
- **What stayed stable carried no coupling.** The transport TL alone explained 0.67 of the
  24-h response of the total area to an analysis increment, and the simplified physics 0.75.
  Both have ∂a/∂(v, vs, T, S, Tsfc) = 0, so the adjoint gives no gradient on anything but the
  area.
- **24-h 4D-Var, AMSR3 2026-10-21 (1/4°, same B; Jo, Jb, J):** 3D-FGAT 13052, 11090, 24142;
  transport-only TL 13169, 6801, 19970; simplified physics 13254, 6541, 19794. O − A was the same
  in both hemispheres for the three, and the 4D-Var increments of volume, temperature and
  salinity were nil: a univariate 4D-Var does not beat 3D-FGAT.

Next (stage 1 below): the TL and adjoint of Icepack's own column physics, routine by routine (lateral melt and
new ice, mushy thermodynamics, linear remapping, ridging), on the trajectory's branches, with
radiation and ponds held at the trajectory, and the surface temperature, ice and snow enthalpy
and ice salinity as control variables.

## Icepack column physics TL, stage 1: new ice and lateral melt

`column physics: icepack` (`src/core/column/icepack_tl.F90`, `src/core/tangent/ColumnPhysicsTL`).
- **Bridge.** `icepack_step_therm2` is run as its parts (`linear_itd`, `add_new_ice`,
  `lateral_melt`, `cleanup_itd`), from a copy of `icepack_therm_itd.F90` whose only change is
  that the three routines are public. M1 is still bit for bit against icedrv, and the 24-h
  transport-only 4D-Var gives the same J (19970.120841).
- **Tape.** The trajectory reruns each model step's column physics from the transported state
  and records, per 300-s substep and column with frzmlt > 0 or rside > 0, the state that enters
  `add_new_ice`. At 1/4° (192 tasks) that adds 11 s to the 20-s trajectory and 1.6 s to the 2-s
  TL of 24 h.
- **Linearized:** `add_new_ice` (frazil area and volume, Tsfc, enthalpy and salinity of
  category 1, the surplus spread over the categories and the remapping of their profiles) and
  `lateral_melt` (a, v, vs times 1 − rside). frzmlt, sss, Tf and rside are held; everything else
  is still the identity.
- **Two departures from the exact derivative**, both exact only within a range far smaller than
  an analysis increment:
  - the new-ice area is held at the trajectory. Where the frazil is thicker than hfrazilmin
    (capped or not) it fills all the open water, d(ai0new)/d(aice0) = 1: in the pack, with
    open water of about 1e-4, the exact TL closed any open water an increment made within one
    substep, where the model refills about vi0/hfrazilmin (≈ 1e-3) per substep. Area explained in
    the northern pack fell from 0.996 to 0.559 at 1 h and from 0.848 to 0.402 at 6 h;
  - the tracers mixed by the new ice keep the trajectory's weights (dT' = A1/An dT, dq' = V1/Vn
    dq). The exact terms (T1 − T')dA1/An grow as 1/An in categories that are almost empty before
    the new ice: Tsfcn explained went from −62 (transport only) to −17531 for a v/vs/T/S
    perturbation.
  The exact linearization stays available (`icb_tl_set_exact(1)`) and is what the unit test
  checks against Icepack.
- **Unit test** `icemodel_core_icepack_tl` (single columns, 7 cases covering every branch):
  exact TL against the central difference of Icepack's own `add_new_ice` + `lateral_melt` to
  2e-9 or better; adjoint tests of both forms below 5e-14; the default equal to the exact TL for
  increments of the tracers alone.
- **1/4°, 24 h, from 2026-10-21 09Z** (`runs/ice-sensitivity/var_24h/tlcheck`): adjoint test
  8e-15, gradient test 0.99999966 at 1e-7.
  - FGAT analysis increment: the area and volume scores are those of the transport TL to three
    digits (pack north 0.996, 0.848, −0.279 at 1, 6, 24 h); the tracers are closer to the
    nonlinear model (explained Tsfcn −412 against −443, qice −2368 against −3381, sice −3294
    against −5367; persistence −0.13, −265, −37).
  - v × 1.2, vs × 1.5, T − 0.5 K, S + 0.5 ppt at fixed area: still no area response (explained
    0.0 everywhere). That coupling comes with the vertical thermodynamics and `linear_itd`.
  - The tracer scores of both TLs are far below persistence: the transport TL of the tracers
    near the edge, before any column physics.
- **Test grid, 4 h** (`icemodel_tlm_icepack_check`): sice explained 0.254 against 0.266 for the
  transport TL and 0.276 for persistence, 0.012 short of the test's tolerance: the TL dilutes the
  salinity increment of category 1 by the new ice, and the model's gravity drainage, still the
  identity in the TL, does the rest. The test fails until stage 2.

## Adjoint sensitivity M'e

`ice_representer.x` sends an impulse e on one variable of one cell at the end of a window back
through the linear model's adjoint: g = Mᵀe at the initial time. That is the gradient of the
final value with respect to the initial state, the shape of a 4D-Var increment with B = I (no B
is used). It writes g, M g and the trajectory, and checks the window's dot-product test and
⟨M g, e⟩ = |g|². `plot_representer.py` draws g times a typical perturbation of each variable,
which is the change of the final value in the observation's units. ctest `icemodel_representer`
(test grid, 4 h).

## Variational analysis with the complete physical balance (test grid)

ctests `icemodel_var_balance` and `icemodel_var_balance_disp`: the `icemodel_var` case (4 h,
4D-Var with IceTLM, synthetic concentration obs) with all 35 ice controls (a, v, vs, Ts, q, S, qs
per category) and B = K Σ C Σᵀ Kᵀ. K is the 11 ice-only TorchBalance blocks of `balance/` (A–E,
F2), C the diffusion (300 km). The second test adds the displacement (σ 50 km, identity
correlation).
- `make_var_case.py --balance` exports the emulators into the case and sets σ of the
  thermodynamic controls: Ts 1 K, q the change for 0.5 K, S 0.5 ppt, qs ρs cᵢ 0.5 K.
- ice_var.x runs with the Torch build of SABER (`balance/jedi/build-saber-torch`) first on
  `LD_LIBRARY_PATH`. The tests exist only when that library, libtorch and a Python with torch are
  found (`ICEMODEL_SABER_TORCH_LIB`, `ICEMODEL_TORCH_LIB`, `ICEMODEL_BALANCE_PYTHON`).
- Results (2026-12-07):
  - model, obs and online adjoint tests 6e-15 to 4e-16;
  - Jo/n 0.483 → 0.063 (0.060 with the displacement), the same as without the balance;
  - corr(dv, h_b da) = 1.000 and slope 1.000 in all 5 categories. Without the balance, dv = 0.
  - With concentration obs only, the thickness carried by the increment is 0 (relation A), so C
    and D give Ts and q increments of round-off size (Ts 1e-7 K). The thermodynamic part of K
    needs thickness information (freeboard) to be exercised.
