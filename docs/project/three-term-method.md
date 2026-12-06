# The three-term single-stage method: its pieces and settings

The free-boundary single stage of {doc}`/howto/free-boundary-three-terms` is a
set of pieces, each a documented setting: `vmex.ThreeTermsConfig` for the free
boundary (the model's rows) and `vmex.ThreeTermsMethod` for the single stage
(how a trial is fitted, polished and differentiated, and how far SLSQP steps).
The defaults are the settings of the runs from a tokamak start at 8 x 8 modes,
with the tangential hold as the labelling. This page lists the pieces, where
they live and their defaults.

## Pieces

| # | Piece | Where, and its setting (default) |
|---|---|---|
| 1 | Three-term model: interface rows, Levenberg-Marquardt fit, label rows (`flat_arc`, `equal_arc`, `anchored`, `equal_arc_follow`), exact block factorizations for the tangent and adjoint solves | `freeboundary_three_terms.ThreeTermsModel` |
| 2 | Trial start: the anchor's exact first-order prediction (`response @ dr` + `mixed @ dx`; the mixed term moves the start only, never the anchor's boundary), then the anchor's boundary | `ThreeTermsMethod.exact_starts` (on) |
| 2b | Trial equilibria seeded from the anchor's certified state | `ThreeTermsMethod.trial_near_seed` (on) |
| 3 | Hybrid polish: LSQR rounds on exact Jacobian products, the last exact Jacobian as preconditioner, Krylov stop 1e-2, 150 rounds, finishing fits on the trials' rule, rows under the polish's own field | `ThreeTermsMethod.polish="hybrid"`, `hybrid_*` |
| 3b | Boundary-error gate: 1e-3 for the seed, 1e-2 for the trials, 2 rounds | `ThreeTermsMethod.seed_gate`, `trial_gate`, `gate_rounds` |
| 3c | Cold fit in Levenberg-Marquardt rounds, one fresh Jacobian each | `ThreeTermsMethod.cold_fit="lm_rounds"` |
| 4 | Exact implicit gradient: curvature on the weak subspace (tau 0.3, at most 128 directions, ESS-relative probe step 1e-4), predicted-state probes, reused every 5 points; a non-finite gradient never reaches SLSQP | `freeboundary_three_terms_gradient`; `ThreeTermsMethod.gradient="exact"`, `curvature_*`, `predicted_probes` |
| 5 | Valley noise on `\|H\|`, from the fit's measured distance to its root | `ThreeTermsMethod.noise_from_fit` (on) |
| 6 | Tangential hold: `flat_arc` label rows at weight 3e-2 on the fit's flat directions of normal share below 0.1, set at the seed and again at every accepted point | `ThreeTermsConfig.labelling="flat_arc"`, `label_weight` (3e-2), `label_normal_share` (0.1) |
| 7 | Normal-subspace gauge: normal-displacement unknowns about the seed's own fit, the reference moved to the fit at every accepted point; optional re-labels to the gauge-free root every `relabel_every` accepted steps | `ThreeTermsConfig.labelling="normal_subspace"` (alias `"hard"`); `freeboundary_normal_subspace`; `ThreeTermsMethod.relabel_*` |
| 8 | Step control: trust box (doubles within 25 % of the prediction, halves outside a factor 2, floor 1e-2, cap 0.25), shaping phase (violation 0.1, box 3), constraint-model test at 0.1 of max(row scale, row noise) | `freeboundary_three_terms_steps.TrustRegion`; `ThreeTermsMethod.trust_*`, `shaping`, `merit`, `merit_relative` |
| 8b | A rejected candidate SLSQP accepts ends that SLSQP run as a rejected trial (restarted from the accepted point) | `ThreeTermsFreeBoundaryProblem.accept_x` |
| 9 | Trial solves: force tolerance 1e-10 (the Newton certification of each solve sets its accuracy) | the campaign driver's `SOLVE_FTOL` |
| 9b | Certification reuses the same boundary's factorization within 1e-2, and a nearby boundary's | `ThreeTermsMethod.refine_reuse` (1e-2), `refine_reuse_across` (on) → `implicit.set_refinement_reuse` |
| 9c | Hot restart: the boundary's m = 0 change moves every surface and the axis | `hot_restart_m0="shift"` of the model's implicit config |
| 9d | Implicit solves: block-adjoint refinement to the certificate, large block systems for memory, chunked right-hand sides, row cotangents a few at a time | `implicit`, the problem's coordinate map |
| 10 | The campaign driver: its coil files and decks, its Mercier rows (s >= 0.2), with the run-time settings as flags (`--labelling`, `--label-weight`, `--label-normal-share`, `--method`, `--trust-max`, `--shaping`, `--relabel-every`) | `examples/optimization/single_stage_free_boundary_optimization_three_term.py`, `examples/data/ESSOS_coils_*.json`, `input.qiw7x_beta2p5`, `input.rotating_ellipse_nfp2` |
| 11 | Tools: gradient check against trials, evaluation benchmark, trial log against the linear model, step-size map of the model error | `tools/three_terms/gradient_check.py`, `eval_bench.py`, `trial_log.py`, `edgemap.py` |

`ThreeTermsMethod.gauss_newton()` keeps the earlier method (Gauss-Newton polish and
gradient, SciPy's cold fit, no step control); the problem tests written for it run it.

## Settings of the standalone solve and of the single stage

`ThreeTermsConfig` holds the model's settings (`model_options()`) and the
standalone solve's (`solve_options()`: `start`, `ftol`, `jacobian_ftol`,
`max_nfev`, `max_residual`). `vj.solve_free_boundary_three_terms` and the
free-boundary solvers' `three_terms=` read both. The single-stage problem reads
the model's only; its trials' fits take `boundary_ftol`, `boundary_max_nfev`
and `boundary_max_residual` (pass `boundary_max_residual=config.max_residual`
to cap the trials as the standalone solve's `success` is).

Progress lines go through `emit` (`vmex.core.printing.emit_flushed` by
default), as elsewhere in VMEX: `verbose=True` on the standalone solve, and
`ThreeTermsMethod(verbose=True)` with `emit=` of `from_loss` / `from_coils` on
the single stage. Their prefixes (`[trial]`, `[polish]`, `[gradient]`,
`[trust]`, `[cold fit]`, `[normal_subspace] ...`) are stable: the tools in
`tools/three_terms/` and scripts that read run logs parse them.

## Alternatives that were tried and are off

Each was tried while the method was developed and is not part of it.

- Other polishes: Newton and trust-region polishes with the measured curvature, Anderson acceleration, L-BFGS,
  value-gated, adaptive (inexact Newton), ladder, partial and split (frozen virtual casing) Jacobians, Broyden
  updates of the polish Jacobian, a lazy polish, Gauss-Newton rounds on batched exact Jacobians, and a
  boundary-error-gated Gauss-Newton polish (replaced by the hybrid polish).
- The matrix-free gradient (block-preconditioned CG / GMRES, recycled GMRES, low-rank Jacobian updates).
- Pinning the flattest Hessian directions, escaping saddles of the fit cost, an adaptive trial gate, following the
  free boundary in sub-steps (slower, most sub-steps failed), re-anchoring, a box noise floor and stopping rule,
  SLSQP restarts on overshooting proposals, move-limited SLSQP, a trust-region SQP (trust-constr), and a ramp of
  the vacuum-iota floor.
- An equal-arc relabelling map for the normal-subspace gauge (not representable at these resolutions) and the
  subspace choices `tangent` / `full` of the curvature.

## Choices left to the user

- Gauge: the tangential hold (`labelling="flat_arc"`, the default) or the normal-subspace gauge
  (`labelling="normal_subspace"`, with `ThreeTermsMethod.relabel_every`).
- Step control: `ThreeTermsMethod`'s defaults are the tokamak-start runs' settings; the QA, QH, QI-W7X, X-point and
  pwO cases ran with a box cap of 0.04 and no shaping phase, which `--trust-max 0.04 --shaping none` of the
  campaign driver restores.
