# New ice, ice removal and displacement in the sea-ice analysis: where the debate stands

Status: discussion only, nothing implemented. Last updated 2026-12-06.

## The problem

The balanced 3D-FGAT run (`var_24h/fgat_balance`: AMSR3, 2026-10-21 09Z, 3 outer loops) gives
per-category increments that are consistent to first order. In outer loop 1, H_c K = H_c, and
dv ≈ h_b·da in every category (slope 1.00). Three things are still wrong in bkg + δx:

- **New ice without tracers.** 494 category-1 cells get area and volume where the background has
  none. A gives them h_ref, but their tracers stay at the background's Tsfc = q = S = 0.
- **Overshoot below zero.** About 4.7k negative a. The balance now also makes v and vs negative at
  the same cells: 4572 and 3095.
- **Overshoot above one.** 16.7k cells with Σa > 1.

Today GDASApp `PostProcessIce` fixes these after the minimisation, with case logic:
ICE2NOICE / NOICE2ICE, `seedNewIce`, rebin, freeboard. **The point of this development is to do a
better job in the minimisation and to stop relying on that kind of fixing.** Whatever we do must
be implementable in i-jedi/GDASApp/JEDI.

## Options rejected, and why

| Option | Why not |
|---|---|
| Extend `PostProcessIce` with a per-category mode (seed new-ice tracers, clip a/v/vs together, selective rebin) | Portable, but it adds more fixing logic to the restart post-processing: exactly what we want to get away from. |
| Seed new-ice tracers in the empty categories of the background before the minimisation (i-jedi state read, or a GDASApp pre-processing step) | A hack: it changes the background to make up for what the analysis cannot do. |
| More outer loops | `fgat_balance` already ran 3, and the 494 q = 0 cells and the negatives are still there. Each outer loop adds a linear correction. In an empty category q stays 0 and the C/D gates are shut (Ts = 0). σ_q there is ~0, so observations cannot pull q. Bounds are not differentiable, so Gauss-Newton never sees them. |
| Displacement inside K, as a TorchBalance non-local emulator (δx = −∇x_b·d) | Linear: about one edge cell per outer loop and no bound guarantee. With intensive tracers, a cell filled a fraction f = d/Δx gets q ≈ f·q_nb instead of q_nb: the ice is above its melting enthalpy. Nearest-neighbour interpolation for q and S does not help, because it is a step function of d, so its derivative, and the increment, is 0. Getting q right would need extensive analysis variables (v·q, v·S, …) with a conversion at I/O, plus a rewrite of the balance blocks: too much complexity. |
| Semi-Lagrangian warp x_b(r − d) | It only had a home inside K, where it is linearised (see the row above). The ice-model transport gives the finite warp, with its TL, already. |

## Decision: displacement with the ice-model's transport and its TL

New ice comes from **displacing the ice**, not from seeding or repair. This is a Lagrangian view:
the ice columns at the grid points are moved to better fit the concentration observations
(concentration only for now). Most ice-edge errors are position errors. A displacement moves whole
columns: every category's area, volume, snow and tracers together. Ice arrives in open water and
leaves elsewhere as real columns.

The displacement uses the ice-model's horizontal transport, with velocity d/τ over a pseudo-time
τ, and its tangent linear. The Icepack linearisation is not needed for this.

The TorchBalance balance (A–E, F2, H) stays as it is, for the amplitude part of the increment.

### What the ice-model already provides

- `Upwind` (`src/core/transport/Upwind.{h,cc}`) transports the **conserved** quantities a, v, vs,
  a·Ts, v·q, v·S and vs·qs, then divides back. So:
  - a cell that receives ice gets q = q_nb, S = S_nb, Ts = Ts_nb **exactly**;
  - the transport is monotone and conservative, and moves the edge over several cells;
  - the state stays in the native variables (q, S, Ts). No extensive analysis variables, no
    conversion at I/O, no rewrite of the balance blocks.
- `UpwindTL` (`src/core/tangent/UpwindTL.{h,cc}`) is the TL and adjoint with frozen velocities.
  It already linearises the conversion to and from the conserved quantities, including the hard
  cases: empty categories (`emptyArea` 1e-4, `emptyWeight` 1e-8), trace leaks, and the halo
  adjoint.
- The ice-model runs on the atlas unstructured function space, so the tripolar fold plays no role.

### What is new

1. **TL/AD with respect to the velocity (the displacement).** `UpwindTL` freezes the velocities,
   so the derivative with respect to d has to be added.
   - The upwind flux is not differentiable at u = 0, which is where every outer loop 1 starts.
   - Proposal: a centred derivative at u = 0. Outer loop 1's TL is then −∇·(Q d) on the conserved
     quantities.
   - From outer loop 2 on, the nonlinear warp at the current d is exact, and the TL uses the actual
     upwind directions.
2. **d as a control.**
   - Preferred: dx, dy as increment variables of the ice state, with σ_d and their correlation from
     SABER (long length scales, ~100–300 km; σ_d of tens of km). No ModelAuxCovariance to write.
   - Alternative: oops `ModelAuxControl`, which needs its own covariance.
   - The concentration observations constrain d only where ∇a ≠ 0 (near the edge). Along the edge
     d is unconstrained (the aperture problem), so the prior keeps it near 0.
3. **Where the warp happens:** in the model's first step, consuming d (then reset to 0), and the
   same in the TLM and adjoint.
4. **Writing the analysis.** oops writes x_b + δx at t0, before the model step, so the written
   analysis would not be warped. Either the cice restart writer applies W(x, d), or the warped
   state at t0 is taken from the model output. **This is the main plumbing question.**
5. **Cost:** about max|d|/Δx substeps (~5–10), once per TL/AD call, at t0 only.

### Known limits

- It cannot create ice away from existing ice (polynyas, freeze-up in open water). That still
  needs an amplitude increment.
  - In October much of the edge advance is freezing. The displacement represents it by pushing
    out the edge columns, which are mostly thin young ice.
- Displacement and amplitude can explain the same innovation; B decides the split.
- The transport is conservative, so a converging d can push Σa above 1. The column physics step
  that follows (ridging) handles that as the model normally does. A displacement-only
  configuration (see below) would not.
- The amplitude part of the analysis still has the one-sided bound issues (a < 0, Σa > 1).

## Related: TorchBalance linearises about x_b instead of the first guess (bug)

- In each outer loop, oops rebuilds B from both x_b and the first guess fg
  (`CostJb3D::linearize`, unless the outer-loop update of B is turned off). SABER's
  `ErrorCovariance` passes both to every block.
- TorchBalance (`feature/torch-non-loncal-gdas`, `TorchBalance.cc`) builds its Jacobians and
  non-local background tensors from `xb` only. From outer loop 2 on, the balance is linearised
  about the wrong state.
- Fix: build them from `fg`. Outer loop 1 is unchanged, since fg = x_b there.

## Window length

The tests so far use 24-hour windows, but **the operational window is 6 hours**.
- The model's own area↔thickness link within the window is even weaker than in the 24-h test, so
  more of the multivariate structure has to come from B (the balance).
- A 6-h 3D-FGAT with the ice-model is cheap.
- Fewer observations per window (partial AMSR3 swath coverage in 6 h), so d is constrained only
  under the swaths; its correlation carries it elsewhere.
- Per-cycle edge errors are smaller. Errors that persist from cycle to cycle are corrected one
  cycle at a time.

## Open questions for the next round

- What "3DVar" means operationally.
  - If it is FGAT with a pseudo-model (backgrounds read at the observation times), the ice-model
    does not run. The displacement would then need a displacement-only model configuration:
    dynamics and column physics off, a single step at t0.
- How the warped analysis gets written (item 4 above).
- dx/dy or ψ/χ (ψ moves the edge sideways at constant area; χ opens and closes the pack).
- The correlation model and σ for d.
- An offline check on the AMSR3 case: how much of the concentration O−B a displacement explains,
  and the typical |d|.
- The one-sided bounds of the amplitude part (state-dependent σ, bounded controls).
