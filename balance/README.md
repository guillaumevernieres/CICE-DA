# Physical balance for sea-ice and ice–ocean B (SABER TorchBalance)

This directory builds the multivariate balance operator K of B = K Σ C Σᵀ Kᵀ for the controls
used in the ice-model 4D-Var. Development happens here; the code will later move to
saber-pytorch.

The controls, per category n = 1…5:

- area aₙ;
- ice volume vₙ;
- snow volume vsₙ;
- surface temperature Tsₙ;
- ice enthalpy qₙ (7 layers);
- ice salinity Sₙ (7 layers);
- snow enthalpy qsₙ;

and, for the coupled DA, the top level of the ocean: SST and SSS, plus SSH behind a switch.

**K is physics only.** Every relation is analytic, from Icepack's constants, mushy
thermodynamics, hydrostatics, salt conservation, the mushy freezing point, and Icepack's
linear ITD. Nothing is trained. "Emulator" is only SABER's name for the TorchScript container.

**K should not rely on post-processing.** It sends increments in directions that keep
bkg + δx physical to first order, so the model's StateRepair has less to fix. What repair is
still needed is measured: see the repair-need metric of the diagnostics.

## Relations

Notation:

- K = I + L, linearised about the background, local to each column.
- h = v/a, hs = vs/a.
- δh = (δv − h δa)/a: the thickness change carried by an increment. It is 0 below
  `a_thick`.

**Ice**

| | Coupling | Relation | Gate |
|---|---|---|---|
| A | aₙ → vₙ, vsₙ | δv += h̃ δa, δvs += w hs δa: area changes at fixed thickness. Area added to an empty category gets h_ref (0.1 m in cat 1, mid-category above) and no snow; h̃ = w h + (1−w) h_ref, w = a/a_min | — |
| B | vₙ → vsₙ | δvs += r φ δv, r = (ρw−ρi)/ρs: snow load at the flooding limit hs_max = h(ρw−ρi)/ρs (snow-ice). φ goes from 0 at f_flood·hs_max to 1 at hs_max | a ≥ a_min |
| F1 | Σδa → a, v, vs of all categories | Pack closure, Icepack's ridging linearised (krdg_partic = 1, krdg_redist = 1, mu_rdg = 3). In a closed pack a fraction w of the net area increment is ridged away: category n loses R apₙ of area (participation apₙ, astar = 0.05) with its volume and snow. That ice becomes R apₙ/krdgₙ of ridges, spread over the categories by Icepack's exponential farea/fvol. Volume is conserved; snow keeps fsnowrdg = 0.5. R is set so that the net area loss is w Σδa. w = f1_w_max · clamp(1 − a₀/f1_a0_ref, 0, 1), with a₀ the open water. Being linear, it also stops a net area loss (opening) of a closed pack. **Off by default** (see Diagnostics) | a₀ < f1_a0_ref |
| F2 | δhₙ, δhₙ₊₁ → aₙ, aₙ₊₁ (and v, vs) | Icepack's linear_itd, linearised. At each bound Hₙ, the area T = ḡ δH moves from n to n+1, with volume Hₙ T and snow hs T. δH = (1−s) δhₙ + s δhₙ₊₁ is Icepack's interpolation. ḡ = ½(gₙ(Hₙ) + gₙ₊₁(Hₙ)) comes from fit_line on the background (centred, because a linear K has no growth direction). This keeps thickness increments in their categories instead of leaving the rebin to the repair. **Limits:** (1) no flux across a bound with an empty side (`f2_into_empty`): for one sign it takes area out of the empty category. (2) A transfer at the bound reads, through δh, as a thickness change of both neighbours, so F2 maps it to (1 − λ) times itself; λ = 1 is the remap's own gauge (ice at H relabelled) and λ > 1 flips the sign (det K < 0). ḡ is scaled so that λ plus the coupling to the neighbouring bounds stays ≤ `f2_lam_max` = 0.9, which keeps det K > 0 | both sides a ≥ a_min |
| C | δh, δhs → Tsₙ | Surface energy balance F_atm(Ts) + (Tf−Ts)/R = 0, R = h/kᵢ + hs/kₛ, with dF_atm/dTs = −β = −(4εσT³ + β_turb). So δTs = −(Tf−Ts)/(R(βR+1)) · (δh/kᵢ + δhs/kₛ): thicker ice or snow gives a colder surface. R is floored at h_r_min/kᵢ | Ts < ts_gate, h ≥ hi_min, a ≥ a_thick |
| D | Ts, δh, δhs → qₙ(k), qsₙ | Linear conduction profile. Snow–ice interface T_si = Ts + (Tf−Ts)ρ, ρ = (hs/kₛ)/R. Layer k sits at x = (k−½)/7: T_k = (1−x) T_si + x Tf. Then δq_k = ∂q/∂T(T_kᵇ, S_kᵇ) δT_k (mushy enthalpy, at the background's own layer temperature), and δqs = ρs cᵢ δT at the snow mid-depth | as C (snow: hs ≥ hs_min) |
| E | Sₙ(k) → qₙ(k) | A salinity change at fixed temperature: δq_k += ∂q/∂S(T_kᵇ, S_kᵇ) δS_k | a ≥ a_min |

**Ice–ocean** (surface level only; spreading with depth is left to the ocean part of B)

| | Coupling | Relation | Gate |
|---|---|---|---|
| H1 | Σδa → SST | Ice can only sit on water at the freezing point, SST ≈ Tf + (1−A)(T_ow − Tf). So δSST = −(SST − Tf)/max(1 − A, h1_da_ref) Σδa. The floor h1_da_ref = 0.1 keeps an area increment of that size from cooling the water below Tf | sst_freeze_tol < SST−Tf < dt_miz (below, H3 holds SST on Tf), A < a_full, gain capped |
| H2 | Σδv → SSS | Salt conservation, brine rejection: δSSS = ρi (SSS − S_ice,ref)/(ρw H_mix) Σδv. S_ice,ref = 4 is the UFS ice_ref_salinity of the salt flux | SST−Tf < dt_miz |
| H2b | δSₙ(k) → SSS | Salt conservation of the ice salinity: δSSS = −ρi Σ (vₙ/7) δSₙ(k)/(ρw H_mix). **Off by default:** with saltflux_option 'constant' the coupled model does not pass the ice's own salinity to the ocean | a ≥ a_min |
| H3 | δSSS → δSST | Under the pack, SST follows the freezing point of SSS: δSST = dTf/dS δSSS | A ≥ a_pack, SST−Tf < sst_freeze_tol |
| H4 | δv, δvs → SSH | Ice load: δη = −(ρi δV + ρs δVS)/ρw. **Off** until it is confirmed that the UFS passes the ice mass to MOM6 | — |

Tf is Icepack's mushy liquidus (tfrz_option 'mushy'), −1.905 °C at 34 psu. saber-pytorch's
`SurfaceIceConcentrationEmulator` uses tf0 + tf_s_linear S + tf_s_pow S^1.5 without the S²
term, which gives −1.53 °C at 34 psu. The two need reconciling when the code moves.

Left out:

- the aggregate-preserving category split;
- empirical salinity–thickness relations;
- ponds;
- velocities.

## SABER contract: existing surface emulators, several TorchBalance blocks

**Inside one TorchBalance block:**

- `δout += J δin`, where every J reads the increment as it entered the block.
- One emulator per output variable, at one level.
- The Jacobian fields are named `d{out}_div_d{in}`.

**Across blocks:** `saber outer blocks` may list several TorchBalance blocks. `OuterBlockChain`
builds the chain from the last-listed block (the outermost, next to the model) inward, and its
forward `multiply` applies the **first-listed block first** (`OuterBlockChain.cc`:
`for (jb = size-1; jb >= 0; --jb) push_back`, then `rbegin` in `applyOuterBlocks`). So StdDev is
listed first (innermost, next to the central block), then the balance blocks in the order they
apply, and B = K Σ C Σᵀ Kᵀ with K = K_last ⋯ K_first. Each block reads the output of the blocks
listed before it. The layered relations (D, E, H2b) take one block per ice layer.

| block (yaml order) | writes ← reads | relations |
|---|---|---|
| StdDev | | |
| ice_area_volume | vₙ ← aₙ; vsₙ ← aₙ, vₙ | A, B |
| ice_ridging (off by default) | aₙ, vₙ, vsₙ ← a of all categories | F1 |
| ice_itd | aₙ, vₙ, vsₙ ← a, v of n−1…n+1 | F2 |
| ice_surface | Tsₙ ← aₙ, vₙ, vsₙ | C |
| ice_snow | qsₙ ← Tsₙ, aₙ, vₙ, vsₙ | D |
| ice_layer_1 … ice_layer_7 | qₙ(k) ← Tsₙ, aₙ, vₙ, vsₙ, Sₙ(k); (SSS ← S(k)) | D, E, (H2b) |
| ocean_surface | SST ← a; SSS ← v; (SSH ← v, vs) | H1, H2, (H4) |
| ocean_freezing | SST ← SSS | H3 |

Checked in JEDI: `ice_var.x errortoolbox` with a dirac on category-2 area at three pack points
gives the same B columns as the offline operator (a, v, vs, Ts, q, qs, all printed digits).

**Each TorchScript module** (`icebalance/emulators.py`, one per block and output) provides:

- the attributes `input_names`, `input_levels`, `output_names`, `output_levels`;
- `jac_physical(inputs [nnodes, ninputs] float32, mask) -> [nnodes, 1, ninputs]`. The C++
  takes the column of each `jacobian wrt` name. The gains are computed in float64.

The ice-only layout (`--ice-only`, for ice_var.x) drops the ocean blocks.

## Files

- `icebalance/constants.py`: Icepack constants, UFS options and the default parameters.
- `icebalance/physics.py`: the gains (a TorchScript-compatible module). This includes the mushy
  thermodynamics ported from `test/tools/mushy.py`.
- `icebalance/emulators.py`, `icebalance/blocks.py`: the TorchScript modules, the block
  layout, and the SABER yaml.
- `icebalance/reference.py`: the chained steps in float64, the ground truth of the tests. It
  uses the forward-mode derivatives of the closed forms for C, D, E and H3.
- `icebalance/saber_mimic.py`: a Python copy of TorchBalance's multiply/multiplyAD and of the
  block ordering, run on the exported `.ts` files.
- `icebalance/ncio.py`: reads the CICE and MOM6 restarts into node fields.
- `scripts/write_ice_balance_ts.py`: exports the `.ts` files and
  `emulators/torchbalance_blocks.yaml`.
- `scripts/balance_diagnostics.py`, `scripts/run_diagnostics.sh` (sbatch; optional
  parameter-override yaml as second argument, `EMU=` for the emulator directory),
  `scripts/plot_balance_diagnostics.py` (gdas-marine-viz venv).
- `tests/`: `pytest tests` (mlvb venv; small synthetic columns, fine on a login node).

## Running

```bash
PY=/scratch3/NCEPDEV/da/Guillaume.Vernieres/venvs/mlvb/bin/python
$PY -m pytest -q balance/tests
$PY balance/scripts/write_ice_balance_ts.py --out balance/emulators      # add --ice-only for ice_var.x
cd <run dir> && sbatch --parsable balance/scripts/run_diagnostics.sh <run dir>
/scratch3/NCEPDEV/da/Guillaume.Vernieres/venvs/gdas-marine-viz/bin/python \
  balance/scripts/plot_balance_diagnostics.py <run dir> --hgrid <ocean_hgrid.nc> --bkg <cice restart>
```

## Diagnostics on the 2026-10-21 09Z background

Run directory: `/scratch3/NCEPDEV/da/Guillaume.Vernieres/runs/ice-sensitivity/balance`
(`summary.json`, `diagnostics.nc`, figures, defaults; earlier versions in `v1/`, `v2/`; F1 on in
`f1/`). σ of the ice
controls from `var_24h/gradient_all/stddev.nc`; SST and SSS σ are placeholders (0.5 K, 0.1 psu).

- The outer-1 increment's dV/(h̄ dA) on the pack goes from 3e-4 to 0.52 N / 0.62 S. That is
  exactly the thickness-preserving value for this increment: its area goes mostly to the thin
  categories.
- Repair need of the balanced outer-1 increment: no thickness outside its category (2629
  without K), no h < hi_min (80). The negative areas left (3923) are the raw increment's (3922),
  mostly category 1 empty in the background: a one-sided bound that a linear K cannot hold.
- The F2 limits took the negative areas of the balanced increments down by 2–5× and det K from
  [−22, 42] to (0, 1]. The H1 changes took the supercooling of a +0.1 concentration increment from
  about 50k nodes to 0.

- **F1 (switch on with `F1: true`)** on top of the above: a +0.1 concentration increment in the
  northern pack shrinks from 0.58 to 0.02 (the pack is closed), and the outer-1 aice > 1 count
  halves (17093 → 8204). But being linear it also "un-ridges" a closed pack under a negative
  area increment, taking area and volume from sparse thick categories: negative areas double
  for a −0.1 concentration increment (15k → 31k). Freeboard innovations then use the area
  controls as a ridging knob, and the 10% that is not ridged (w ≤ 0.9) pushes aice > 1 at 63k
  nodes (2k without F1). det K stays > 0 (min 4e-4). Off until the one-sided bounds are
  handled (state-dependent σ); runs in `f1/`.

## In JEDI (`jedi/`)

- `build_saber_torch.sbatch`: SABER (the i-jedi bundle's develop, which has TorchBalance) with
  Torch, against `ww3/i-jedi/build-2.2.0`, into `jedi/build-saber-torch`. ice_var.x is not
  rebuilt: `run_fgat_balance.sh` puts that libsaber.so and libtorch first on `LD_LIBRARY_PATH`.
- `make_fgat_balance.py <run dir>`: the `var_24h/fgat` 3D-FGAT with all 35 ice controls and
  B = K Σ C Σᵀ Kᵀ (ice-only blocks, σ from `gradient_all/stddev.nc`). The output files
  (`increment_<k>.nc`, `an_minus_bg.nc`, `analysis.nc`) must exist before the run (copies of the
  background restart), as for `make_var_case.py`.

## Future work

- **Ice where the background has none.** Category 1 already has σ_a = 0.1 in a band of open
  water at the edge (54k cells, median SST − Tf = 0), and A gives the new area h_ref = 0.1 m of ice.
  But C, D, E are off in empty categories and those hold Tsfc = 0, q = 0, S = 0, so the new ice is
  far above its melting enthalpy. A linear K cannot set an intensive tracer from zero. Options:
  (1) put new-ice tracers (Ts = Tf, S_new, q(Tf, S_new)) into the empty categories of the
  background before the minimisation (preferred; the analysis is not post-processed);
  (2) energy controls (q·v) instead of q.
- **State-dependent σ**: σ_a → 0 where a one-sided bound is active (empty categories, a
  decrease in a category that is nearly empty), and σ_a in open water tied to SST − Tf.
- Running the ocean blocks in JEDI: that needs a coupled ice+ocean application (ice_var.x has
  no ocean state). The ice-only balance runs in ice_var.x (see `jedi/`).
- The freeboard variable change in ice_var.x.
- Moving the code to saber-pytorch, and reconciling the freezing point with its
  `SurfaceIceConcentrationEmulator`.
